# RFC 0001: Phase 1 — `lob-core` L3 Matching Engine & `lob-ring` Lock-Free SPSC

- **Status:** Implemented; hardening pass pending review
- **Owner:** Senior Software Engineer - (LOB Engine, Systems)
- **Reviewers:** Principal Engineer - (Rust), Tech Lead - (LOB Engine)
- **Target Box:** Linux x86_64, 8-core Intel Xeon (48 KiB L1d / 2 MiB L2 per core, 320 MiB L3, 64B cache lines / 128B L2 spatial prefetch pair), `rustc 1.85.1`
- **Scope:** Subsystem interface contracts, memory layout, concurrency proof surface, and zero-alloc benchmark bar for `lob-core` and `lob-ring`.

---

## 1. `lob-core` Interface Contract & Memory Layout

`lob-core` is a deterministic, single-writer, `#![forbid(unsafe_code)]` L3 matching engine. Hot-path memory is pre-warmed at initialization for zero-allocation steady-state execution, with seamless cold-path page growth when resting orders exceed pre-warmed capacity.

### 1.1 Fixed-Point Domain Types (`#[repr(transparent)]`)
- `Price(i64)`: Signed integer ticks (`Price::INVALID = i64::MIN`). Tick scale lives in instrument metadata; no floating-point math on the hot path.
- `Qty(u64)`: Unsigned base units (`0` invalid for resting orders).
- `OrderId(u64)` (`0` reserved as empty sentinel), `TraderId(u32)`, `Timestamp(u64)`.
- `#[repr(u8)]` enums: `Side { Bid = 0, Ask = 1 }`, `TimeInForce { Gtc, Ioc, Fok, PostOnly }`, `StpMode { None, CancelNewest, CancelOldest, CancelBoth }`.

### 1.2 Paged Growable Slab Arena (`OrderSlab`)
- **Paged Chunk Storage (`#![forbid(unsafe_code)]`):**
  - Backed by `pages: Vec<Box<[OrderSlot]>>` with power-of-two page geometry: `PAGE_SHIFT: u32 = 14`, `PAGE_SIZE: usize = 1 << PAGE_SHIFT` (`16,384` slots × 64B = **1 MiB per page**), `PAGE_MASK: usize = PAGE_SIZE - 1`.
  - Each page is allocated directly on the heap via `vec![OrderSlot::EMPTY; PAGE_SIZE].into_boxed_slice()` (avoiding 1 MiB stack temporaries in debug builds and requiring zero `unsafe`).
  - **Stable `u32` Indexing:** Handle `SlabIndex(u32)` with sentinel `SlabIndex::NONE = SlabIndex(u32::MAX)` (4 bytes, no `Option` discriminant overhead). Addressing uses bit operations: `page = (idx.0 as usize) >> PAGE_SHIFT` and `offset = (idx.0 as usize) & PAGE_MASK`. Appending a new page never relocates existing pages, so every `SlabIndex` remains permanently stable for the lifetime of the book.
- **`CapacityPolicy`:**
  - `CapacityPolicy::Growable { initial_capacity: usize }` *(default)*: Pre-warms `ceil(initial_capacity / PAGE_SIZE).max(1)` pages at startup. When `free_head == SlabIndex::NONE`, allocates and links a new 1 MiB page on demand (cold path), bounded only by the `u32::MAX` sentinel (`max_slots = (u32::MAX as usize) & !PAGE_MASK`).
  - `CapacityPolicy::Fixed(usize)`: Pre-warms `ceil(max_orders / PAGE_SIZE)` pages at startup (`max_orders < u32::MAX` validated at construction), never allocates additional pages, and returns `Err(RejectReason::BookFull)` once `len == max_orders`.
- **`OrderSlot` layout (`#[repr(C, align(64))]`, exact 64 bytes — 1 cache line):**
  - `order_id: OrderId` (8B) | `price: Price` (8B) | `qty: Qty` (8B) | `timestamp: Timestamp` (8B)
  - `trader_id: TraderId` (4B) | `prev: SlabIndex` (4B) | `next: SlabIndex` (4B) | `level_idx: u32` (4B, dense index or `u32::MAX` for deep fallback)
  - `side: Side` (1B) | `tif: TimeInForce` (1B) | `stp: StpMode` (1B) | `flags: u8` (1B, bit 0 = occupied) | `_pad: [u8; 12]` (12B)
  - Compile-time layout assertions:
    - `const _: () = assert!(size_of::<OrderSlot>() == 64 && align_of::<OrderSlot>() == 64);`
    - `const _: () = assert!(PAGE_SIZE.is_power_of_two() && PAGE_SIZE == (1 << PAGE_SHIFT));`
    - `const _: () = assert!(size_of::<PriceLevel>() == 32);`
    - `const _: () = assert!(size_of::<IndexEntry>() == 16);`
- **Intrusive Free-List & Page Linking:**
  - Unoccupied slots (`flags == 0`) reuse `next: SlabIndex` to form a singly-linked free-list headed by `free_head: SlabIndex`. Using a flat struct instead of an `enum` avoids tag bloat beyond 64B and requires zero `unsafe`.
  - When a new page `p` (base index `base = p * PAGE_SIZE`, active length `page_len`, capped on the final page of `Fixed`) is allocated, its slots are chained in ascending order (`slot[i].next = SlabIndex(base + i + 1)` for `i < page_len - 1`, last slot pointing to the previous `free_head`) and `free_head` is set to `SlabIndex(base)`. Sequential allocations therefore walk forward linearly through each 1 MiB page for optimal prefetcher locality.

### 1.3 Price-Level Ladder & Intrusive FIFO Queue
- **`PriceLevel` layout (`#[repr(C)]`, exact 32 bytes — 2 levels per cache line):**
  - `total_qty: Qty` (8B, exact sum of the level; see the overflow rule in 1.5) | `price: Price` (8B) | `head: SlabIndex` (4B) | `tail: SlabIndex` (4B) | `order_count: u32` (4B) | `_pad: u32` (4B).
  - Each level maintains an intrusive doubly-linked FIFO queue via `OrderSlot::{prev, next}` (O(1) append, pop-head, and arbitrary-order cancel).
- **Dense Near-Touch Ladder + 2-Level Hierarchical Bitset (per side):**
  - Contiguous `Box<[PriceLevel]>` of `N = 4096` ticks anchored at `base_price: Price` (128 KiB per side — fits comfortably inside the 2 MiB per-core L2 cache). Dense offset is computed with `i64::checked_sub` (or `i128`) to prevent signed overflow on extreme prices.
  - Occupancy tracked by a 2-level bitset: `leaf: [u64; 64]` (512B, 1 bit/tick) + `summary: u64` (8B, bit `k` set iff `leaf[k] != 0`).
  - Best Bid = `63 - summary.leading_zeros()` then `63 - leaf[w].leading_zeros()` (2 `lzcnt` instructions, O(1)).
  - Best Ask = `summary.trailing_zeros()` then `leaf[w].trailing_zeros()` (2 `tzcnt` instructions, O(1)).
- **Deep Fallback + O(1) BBO Guard:**
  - Prices outside `[base_price, base_price + N)` spill into `BTreeMap<Price, PriceLevel>` (cold path).
  - Because a deep bid *above* `base_price + N - 1` or a deep ask *below* `base_price` beats the entire dense window, each side tracks an O(1) guard (`deep_better_count: u32`). BBO stays zero-`BTreeMap`-touch whenever `deep_better_count == 0` and the dense window is non-empty, and consults `BTreeMap` only when `deep_better_count > 0` or the dense window is empty. Window recentering is an explicit cold maintenance operation.

### 1.4 Growable Order-ID Lookup Table (`OrderIndex`)
- Flat open-addressed table (`Box<[IndexEntry]>`, power-of-two `capacity >= 2` at <= 50% max load factor, linear probing with wrap-safe `(idx.wrapping_sub(home)) & mask` backward-shift deletion so tombstones never accumulate).
- **Pre-Warming & Coordinated Growth (No Hidden Ceiling):**
  - Initialized to `capacity = (2 * initial_capacity).next_power_of_two().max(2)` (under `Fixed(max_orders)`, sized once to `(2 * max_orders).next_power_of_two().max(2)` and never reallocated).
  - While active resting orders remain within pre-warmed capacity, `OrderIndex` performs **zero** heap allocations.
  - Under `CapacityPolicy::Growable`, whenever an insert would push `len + 1 > capacity / 2` (load factor > 50%), `OrderIndex` automatically grows on the cold path: allocates a new `Box<[IndexEntry]>` of `capacity * 2` (checked against overflow), updates `mask` and `shift = 64 - new_capacity.trailing_zeros()`, and rehashes all occupied entries from the old slice.
- `IndexEntry` (`#[repr(C)]`, 16 bytes — 4 per cache line): `{ order_id: OrderId, slot: SlabIndex, _pad: u32 }`.
- Hash: 64-bit Fibonacci multiply-shift (`id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift`) — single `imul` + `shr`, zero SipHash overhead on internal IDs (`capacity >= 2` guarantees `shift < 64`).

### 1.5 L3 Matching Semantics & Public API
- **Canonical Error Contract:** `pub fn process(&mut self, cmd: Command, sink: &mut impl EventSink) -> Result<(), RejectReason>`.
  - Returning `Err(RejectReason)` guarantees **zero state mutation and zero events emitted to `sink`**.
  - Caller owns the event buffer (`EventSink`); pre-allocated for the largest command, it never allocates. The book itself still can: when it grows under `Growable`, and for price levels outside the dense window.
  - All checks run before the first mutation and the first event, so a command that has emitted an event can no longer fail.
- **`BookFull` Atomicity (`Fixed`):** Room is checked up front, and only for an order that does not cross. A crossing `GTC` order rests a remainder only after emptying every crossing level, which frees at least one slot and index entry for it, so it needs no check and cannot trade first and fail later. `IOC` and `FOK` never rest. `Modify` keeps its slot and index entry and never returns `BookFull`.
- **Level Quantity Overflow:** A level's `total_qty` is a `u64`, and a `Qty` can be as large as `u64::MAX`, so overflow is possible in principle. It is checked with `checked_add` before mutating, and the command fails with `InvalidQty`. Totals never wrap or saturate, and cannot underflow.
- **`EventSink` Contract:** `on_event(&mut self, event: Event)` is infallible: it returns nothing and cannot veto a command that is already being carried out. A bounded sink that is full must drop the event (and count that, if the caller cares); the book stays correct and only the report has a gap. A command emits at most one event per resting order it trades with or cancels, plus two. Sinks must not panic; a book whose sink has panicked mid-command must be discarded.
- **Commands:** `Add(NewOrder)`, `Cancel { order_id }`, `Modify { order_id, new_price, new_qty, timestamp }`.
- **Events:** `Accepted`, `Trade { maker_id, taker_id, price, qty, aggressor_side }`, `Canceled { order_id, remaining_qty, reason }`, `Modified { order_id, new_price, new_qty, lost_priority }`. (No `Event::Rejected` variant in `lob-core`; outer replay loggers can record `Err(RejectReason)` directly without double-handling.)
- **`RejectReason` variants:** `InvalidOrderId`, `DuplicateOrderId`, `InvalidPrice`, `InvalidQty`, `OrderNotFound`, `BookFull` *(applies only under `CapacityPolicy::Fixed` or theoretical `u32::MAX` exhaustion)*, `PostOnlyWouldCross`, `FokInsufficientLiquidity`.
- **Time-in-Force:**
  - `GTC`: Sweep crossing levels in price-time FIFO order; rest remainder.
  - `IOC`: Sweep available crossing liquidity; cancel unfilled remainder immediately.
  - `FOK`: Read-only pre-scan across crossing levels before mutating state:
    - Under `StpMode::CancelNewest` or `CancelBoth`, encountering a same-trader resting order **halts** the scan immediately (if accumulated executable qty < order qty, return `Err(RejectReason::FokInsufficientLiquidity)` with zero fills/mutations).
    - Under `StpMode::CancelOldest`, same-trader makers are skipped during the pre-scan and canceled only once FOK is confirmed executable.
  - `PostOnly`: Return `Err(RejectReason::PostOnlyWouldCross)` if `price` crosses or locks opposite BBO; otherwise rest.
- **`Modify` Edge Cases & Priority Rules:**
  - `new_qty == 0`: Return `Err(RejectReason::InvalidQty)` (never silently aliased to `Cancel`).
  - No-op (`new_price == old_price && new_qty == old_qty`): Preserves priority, no book mutation, emits `Event::Modified { ..., lost_priority: false }`.
  - Same price and `new_qty < old_qty`: In-place update, **preserves** FIFO queue priority (`lost_priority: false`).
  - `new_qty > old_qty` or `new_price != old_price`: **Loses** priority (`lost_priority: true`). If the resting order was `PostOnly` and `new_price` crosses or locks opposite BBO, return `Err(RejectReason::PostOnlyWouldCross)` leaving the original resting order untouched; otherwise unlink and re-insert at tail of target level (or match using the order's stored `StpMode` if crossing).
- **Self-Trade Prevention (STP):** Evaluated whenever `maker.trader_id == taker.trader_id`:
  - `None`: Allow match.
  - `CancelNewest`: Cancel incoming aggressor remainder, stop matching.
  - `CancelOldest`: Cancel resting maker, continue matching.
  - `CancelBoth`: Cancel resting maker and aggressor remainder, stop matching.

### 1.6 `BookState` vs. `MatchingEngine`
`OrderBook` is one storage with two roles. `MatchingEngine` and `BookState` are type aliases of it that name them; a book should be used in one role.

- **`MatchingEngine`:** `process(Command)` as in 1.5. Input is a *request*; the engine decides what trades. For simulated order entry.
- **`BookState`:** Input is what a venue *reports*. It is applied exactly as reported: never matched, no `Trade` events, and never refused because the book becomes locked or crossed, which is legitimate around halts and auctions.

| Operation | Effect | Errors, in the order checked |
|---|---|---|
| `insert(&NewOrder)` | Rests at the tail of its level, whatever its time in force | `InvalidOrderId`, `InvalidPrice`, `InvalidQty` (zero), `DuplicateOrderId`, `InvalidQty` (level overflow), `BookFull` |
| `reduce(id, by) -> left` | In place, priority kept; removes the order if nothing is left | `InvalidOrderId`, `InvalidQty` (zero), `OrderNotFound`, `InvalidQty` (more than is open) |
| `remove(id) -> NewOrder` | Removes | `InvalidOrderId`, `OrderNotFound` |
| `replace(id, new_id, price, qty, timestamp) -> NewOrder` | One step; new id, tail of the target level; side, owner, TIF and STP kept | `InvalidOrderId`, `InvalidPrice`, `InvalidQty` (zero), `OrderNotFound`, `DuplicateOrderId`, `InvalidQty` (level overflow); never `BookFull` |

- On `Err` nothing has changed.
- `apply_delta(Command, sink)` is the counterpart of `process` for command streams: `Add` is `insert`, `Cancel` is `remove`, a `Modify` to the same price and no higher quantity is an in-place reduction, and any other `Modify` is a `replace` under the same id. It emits exactly one `Accepted`, `Canceled` or `Modified`.
- `is_locked()` (best bid = best ask) and `is_crossed()` (best bid > best ask) are the explicit signals. `process` alone never makes either true.
- `process` on a crossed book is well-defined and keeps the error contract, but not recommended. A crossing order can then have a level of its own at its limit price, so the overflow check covers crossing orders too.

*Why one type instead of two:* every query, the simulator, and the strategy context work on `OrderBook` in either role, and a tape's role is only known at run time. The cost is that the compiler does not stop a caller from mixing roles.

---

## 2. `lob-ring` Lock-Free SPSC Contract

`lob-ring` is a bounded, lock-free Single-Producer Single-Consumer ring buffer decoupling feed ingress from the single-writer matching core (and core from downstream sinks). All `unsafe` in Phase 1 is isolated here.

### 2.1 Layout & Ownership
- Power-of-two capacity `C >= 2` (enforced at construction; index via `pos & (C - 1)`).
- `#[repr(align(128))] struct CachePadded<T>(T);` isolates hot atomics onto separate 128B pairs on x86_64 Xeon (matching `crossbeam-utils` to prevent L2 spatial-prefetcher false sharing between adjacent 64B cache lines).
- Private `RingInner<T>` (shared via `Arc`), backed by a tiny `sync` shim (`#[cfg(loom)]`) from day 1 so `loom` swaps `AtomicUsize` cleanly:
  - `buffer: Box<[UnsafeCell<MaybeUninit<T>>]>` (fixed allocation at startup).
  - `head: CachePadded<AtomicUsize>` — monotonically wrapping write cursor (Producer writes, Consumer reads).
  - `tail: CachePadded<AtomicUsize>` — monotonically wrapping read cursor (Consumer writes, Producer reads).
- Split endpoints: `pub fn channel<T>(capacity: usize) -> (Producer<T>, Consumer<T>)`.
  - `Producer<T>` caches `cached_tail: usize`; `Consumer<T>` caches `cached_head: usize` to avoid cross-core cache-line bounces on every op.
  - Both implement `Send` where `T: Send` (required because `Drop for RingInner<T>` drops remaining items on whichever thread drops the last `Arc`), and are explicitly **`!Sync`** (`PhantomData<Cell<()>>`) to enforce SPSC at compile time.

### 2.2 Exact Memory Orderings
- **`try_push(&mut self, val: T) -> Result<(), T>`:**
  1. `let head = inner.head.load(Ordering::Relaxed);` (sole writer).
  2. If `head.wrapping_sub(self.cached_tail) == cap`, refresh `self.cached_tail = inner.tail.load(Ordering::Acquire)`. If still full, return `Err(val)`.
  3. Write `(*inner.buffer[head & mask].get()).write(val);`.
  4. `inner.head.store(head.wrapping_add(1), Ordering::Release);` (synchronizes-with Consumer's `Acquire` load of `head`).
- **`try_pop(&mut self) -> Option<T>`:**
  1. `let tail = inner.tail.load(Ordering::Relaxed);` (sole writer).
  2. If `self.cached_head == tail`, refresh `self.cached_head = inner.head.load(Ordering::Acquire)`. If still empty, return `None`.
  3. Read `let val = (*inner.buffer[tail & mask].get()).assume_init_read();`.
  4. `inner.tail.store(tail.wrapping_add(1), Ordering::Release);` (synchronizes-with Producer's `Acquire` load of `tail`).
- **Unwind-safe batch helpers:** `push_slice(&mut self, src: &[T]) -> usize` (for `T: Copy`) and `pop_slice(&mut self, dst: &mut [MaybeUninit<T>]) -> usize` perform one `Release` store per batch; any iterator-based batch API must use a drop guard so a mid-batch panic cannot desync `head`/`tail`.

### 2.3 `unsafe` Invariants & Proof Surface
1. **Disjoint Ownership:** Producer exclusively mutates slots in `[head, tail + C)`; Consumer exclusively reads slots in `[tail, head)`. Since `head.wrapping_sub(tail) <= C`, the ranges never intersect.
2. **Initialization:** Every slot in `[tail, head)` is initialized; every slot outside is uninitialized.
3. **Happens-Before:** Producer's `Release` on `head` guarantees slot initialization is visible before Consumer's `assume_init_read`; Consumer's `Release` on `tail` guarantees the read completes before Producer overwrites the slot.
4. **Drop Safety:** `Drop for RingInner<T>` runs only after both `Producer` and `Consumer` drop (last `Arc` ref), reading `*self.head.0.get_mut()` and `*self.tail.0.get_mut()` with proven exclusive access and dropping all remaining initialized slots in `[tail, head)`.
5. **Verification Gate:** `Miri` (with `-Zmiri-preemption-rate=0.5`), `loom` exhaustive concurrency tests at `C in {2, 4}`, and a 2-thread pinned stress test verifying 100M sequential messages with zero loss/reordering.

---

## 3. Zero-Alloc Benchmark Bar

### 3.1 Allocation-Counting & Growth CI Gates
- **Hot-Path Zero-Alloc Gate (`tests/zero_alloc.rs`, `harness = false`):**
  - Wrap `std::alloc::System` in a global `CountingAlloc` (`AtomicUsize` for `allocs` and `reallocs`), run single-threaded so Rust's test harness cannot allocate on background threads and flake the counter.
  - Pre-warm `OrderBook` (above peak resting orders, verified under both `CapacityPolicy::Growable` and `CapacityPolicy::Fixed`) and `lob_ring::channel`, run a 10k-event warmup, then execute 1,000,000 mixed near-touch L3 events (`Add`, `Cancel`, `Modify`, crossing `Trade`, `IOC`, `FOK`, `PostOnly`, `STP`).
  - **Assertion:** `allocs == 0 && reallocs == 0` over the entire near-touch hot-path loop. *(Scope note: cold-path deep `BTreeMap` insertions and cold-path growth beyond pre-warmed capacity allocate on demand.)*
- **Seamless Growth Correctness Gate (`tests/slab_growth.rs`):**
  - Construct `OrderBook` with `CapacityPolicy::Growable { initial_capacity: PAGE_SIZE }` (1 page = 16,384 slots) and drive resting orders past `3 * PAGE_SIZE` (> 50k concurrent resting orders), interleaving cancels, priority-preserving/priority-losing modifies, and crossing sweeps across page boundaries and multiple `OrderIndex` 2x rehashes.
  - **Assertions:** zero `BookFull` rejects, zero lost orders, intact FIFO priority order at every price level, exact `OrderIndex` lookups, and matching BBO/level `total_qty` invariants.

### 3.2 Criterion Microbenchmarks
- `benches/core_micro.rs`: resting `Add`, `Cancel` (head / mid / tail of FIFO), `Modify` (qty-down in-place vs. price/qty-up re-insert), crossing `Trade` (1-level and 5-level sweep), BBO lookup.
- `benches/ring_micro.rs`: 2-thread pinned SPSC single-item ping-pong latency and batch-64 throughput (M ops/sec).

### 3.3 HdrHistogram Replay Targets (Release + LTO + `target-cpu=native` on this Xeon Box)
- **Methodology:** Measure unpaced max throughput **without** per-event `Instant::now()` (which adds ~15–25 ns/event against an 80 ns p50 budget). Measure 2-thread end-to-end latency at paced arrival rates (50% and 80% of max throughput) to avoid coordinated omission and ring-saturation queueing skew.

| Workload (1M synthetic near-touch L3 events) | Throughput Floor (unpaced) | p50 (paced) | p99 (paced) | p99.9 (paced) |
|---|---|---|---|---|
| Single-thread `lob-core` replay | >= 8M ops/s | <= 80 ns | <= 250 ns | <= 1.5 us |
| 2-thread `Producer -> lob-ring -> OrderBook` | >= 5M ops/s | <= 200 ns | <= 800 ns | <= 5.0 us |

*(Measured baselines on this box will be recorded in the Phase 1 PR alongside Criterion deltas.)*

---

## 4. Plain-English Walkthrough (No Black-Box Work)

### The Problem
A Level 3 (order-by-order) matching engine has to process millions of order additions, cancellations, modifications, and trades per second with predictable tail latency. If you build it with standard library containers (`HashMap`, `BTreeMap`, `VecDeque`, `Box`/`Arc`, and `Mutex`), every order bounces around random heap addresses, triggers allocator pauses, and stalls CPU cores fighting over locks. Even if average latency looks fine, p99 and p99.9 latency blow up.

### Key Design Tradeoffs & Why We Chose Them
1. **Paged growable slab arena (`u32` indices) + auto-scaling `OrderIndex` instead of a fixed-cap array or `Box`/`Arc`:**
   - *What changed:* Instead of one fixed array that rejects orders once full, `OrderSlab` stores orders in 1 MiB pages (`16,384` × 64-byte slots per page) and defaults to `CapacityPolicy::Growable` (with optional `CapacityPolicy::Fixed` for strict memory-budget callers).
   - *Why `u32` indices stay stable:* Each `SlabIndex` splits cleanly via bit shift and mask (`page = idx >> 14`, `offset = idx & 0x3FFF`). Appending a new page never moves existing pages, so every intrusive FIFO `prev`/`next` link and `OrderIndex` entry stays permanently valid in **100% safe Rust**.
   - *No hidden ceiling in `OrderIndex`:* The order-ID lookup table pre-allocates to `>= 2 × initial_capacity` and automatically doubles and rehashes on the cold path if active orders ever push load factor past 50%.
   - *Tradeoff & zero-alloc guarantee:* Every slot lookup pays one extra pointer hop through the tiny `pages` directory (only a few 8-byte pointers, which stay hot in L1 cache), and crossing pre-warmed capacity triggers a rare cold-path allocation. As long as the book is pre-warmed above peak resting orders, the `CountingAlloc` zero-alloc CI gate remains strictly green (`allocs == 0 && reallocs == 0`).
2. **Dense near-touch price ladder + 2-level bitset + O(1) BBO deep-book guard:**
   - *Why:* Almost all market activity happens within a few hundred ticks of the best bid and ask. Storing 4,096 ticks in a flat array (128 KiB, fitting inside L2 cache) plus a tiny bitset lets the CPU find the best price in two bit-scan instructions (`lzcnt`/`tzcnt`) with zero pointer chasing. Rare deep-book orders spill into a `BTreeMap` fallback, and a single integer counter (`deep_better_count`) ensures we never return a stale BBO if the market jumps past the window edge before recentering.
   - *Tradeoff:* Slightly more bookkeeping when orders fall outside the dense window or when recentering the window.
3. **Single-writer core + 128B-padded lock-free SPSC ring instead of `Mutex`/`RwLock`:**
   - *Why:* Locks serialize threads through the OS kernel and bounce cache lines between cores. Running the matching engine on one dedicated thread fed by a lock-free SPSC ring gives deterministic execution and zero lock contention. Spacing `head` and `tail` 128 bytes apart defeats Intel Xeon's L2 spatial prefetcher (which fetches 64B line pairs), eliminating hidden core-to-core cache bouncing.
   - *Tradeoff:* All `unsafe` Rust is concentrated in `lob-ring`, so we gate it with `Miri`, `loom`, and 100M-message stress tests rather than spreading `unsafe` across the matching logic.
4. **Canonical `Result` errors & strict `FOK` + `STP` pre-scan:**
   - *Why:* Returning `Err(RejectReason)` guarantees zero state mutation and zero events emitted—callers never have to guess whether a rejected order partially changed the book. For Fill-or-Kill orders, if your own resting order sits at the top of the book and your self-trade rule says "cancel incoming," the pre-scan must halt right there instead of skipping over your own order to count liquidity behind it; otherwise FOK could falsely think it can fill and end up partially filling.
5. **Flat open-addressed order-ID table & separated throughput vs. paced latency benchmarks:**
   - *Why:* Open addressing with backward-shift deletion avoids tombstone buildup, and a multiply-shift hash avoids SipHash overhead while scaling automatically via 2x cold-path rehash when needed. Separating unpaced throughput from paced latency prevents per-event clock calls (~15–25 ns) from distorting 80 ns measurements and avoids measuring queue buildup instead of true ring + matching latency.
