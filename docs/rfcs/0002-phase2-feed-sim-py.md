# RFC 0002: Phase 2 — `lob-feed`, `lob-sim`, & `lob-py` (ITCH 5.0, Backtester, Zero-Copy PyO3)

- **Status:** Implemented; hardening pass pending review
- **Date:** 2026-12-28 (Dated-Cut Phase 2 Scope)
- **Owners:** Senior Software Engineer - (LOB Engine, Systems) (`lob-feed`, `lob-sim` event loop/latency) & Senior Software Engineer - (LOB Engine, Quant/PyO3) (`lob-sim` fill/features, `lob-py` FFI & Python package)
- **Reviewers:** Principal Engineer - (Rust), Principal Engineer - (Python), Tech Lead - (LOB Engine)
- **Target Box & Tooling:** Linux x86_64 (8-core Intel Xeon), Rust workspace (`lob-core` + `lob-ring` Phase 1), `uv` + `maturin` targeting Python 3.11–3.13

---

## 0. Dated-Cut Scope Gate (What's In / What's Out / Done Criteria)

### What's In (Phase 2)
- **`lob-feed`:** Zero-copy NASDAQ ITCH 5.0 binary parser (`S, R, A, F, E, C, X, D, U`), offline `ItchNormalizer`, compact versioned `.lob` binary tape (v2) + owned and `mmap` readers, and deterministic `SyntheticFeed` L3 generator.
- **`lob-core` (additive only):** One zero-alloc read helper `OrderBook::l2_snapshot_into(&self, side: Side, out: &mut [L2Level]) -> usize` (fills up to `out.len()`, no redundant `depth` param). The hardening pass adds the non-matching `BookState` operations (RFC 0001 §1.6). No breaking changes to Phase 1 APIs.
- **`lob-sim`:** Deterministic discrete event-time `SimEngine`, pluggable `LatencyModel` (`Fixed`, `LogNormal`, `Empirical`), exact L3 sequence-tracked `QueueTracker` / `ShadowBook` (`ExactL3Fifo` default, plus `Conservative` and `ProRata`), Rust `Strategy` trait (`NoOpStrategy`, `FixedSpreadMarketMaker` for parity verification), and vectorized microstructure features (BBO, spread, midprice, microprice, multi-level OFI, L2 depth imbalance).
- **`lob-py` & `python/lob_engine/`:** Thin PyO3 (`0.24`/`0.25` aligned with `numpy` + `pyo3-arrow` + `arrow-array` for native Python 3.13 support) + `maturin` extension (`lob_engine._core`) with GIL release (`py.allow_threads`), single-owner `Arc<RecordBatch>` zero-copy Arrow PyCapsule (`__arrow_c_array__` + `__arrow_c_stream__`) and read-only (`writeable = False`) NumPy views, typed `.pyi` stubs + `py.typed`, clean Python exception hierarchy, and pytest parity/zero-copy/GC/GIL-release tests.

### What's Out (Deferred to Phase 3 / Later)
- Statistical alpha strategies (multi-level OFI linear/ridge models, latency-sensitivity research) and MATH 405 / STAT 420 statistical evaluation toolkits (`lob_engine/alpha/`, `lob_engine/eval/` stay empty stubs in Phase 2).
- Databento DBN/MBO parser, multi-symbol portfolio simulation, and live exchange connectivity.
- Per-tick Python strategy callbacks on the hot path.
- Bloomberg Studies Rust+JS/WASM or WebSocket replay bridge.

### Done Criteria (Hard Gate Before Phase 2 Sign-Off)
1. All Rust workspace tests (`RUSTFLAGS="-D warnings" cargo test --workspace`), `cargo fmt --all --check`, and `cargo clippy --workspace --all-targets -- -D warnings` pass cleanly (without requiring system `libpython`).
2. ITCH 5.0 golden fixtures + `proptest` malformed-packet fuzzing (zero panics), `.lob` round-trip/corruption tests, and `CountingAlloc` zero-alloc gate (500k `MmapTapeReader -> OrderBook` and `SimEngine` events, `allocs == 0 && reallocs == 0`) all pass.
3. Throughput floors met on this box: ITCH -> `.lob` >= 10M msgs/s, `mmap` `.lob` -> `lob-core` >= 8M msgs/s, `lob-sim` no-op >= 5M events/s, single-thread replay + 5-level feature extraction >= 2M events/s.
4. `uv sync` + `maturin` editable/wheel build, `mypy`/`stubtest` against `_core.pyi`, and `uv run pytest` pass across parity, zero-copy + `del res; gc.collect()` lifetime safety, and GIL-release concurrency tests, with pure FFI export overhead < 1 ms on a 1M-row `RecordBatch` (< 50 us on an empty batch).
5. Code review and plain-English walkthrough completed before merging.

---

## 1. `lob-feed` Contract (`lob-feed` -> `lob-core` / `lob-ring`)

### 1.1 NASDAQ ITCH 5.0 Parser (`#![forbid(unsafe_code)]`)
- **Framing & Zero-Copy Decoding:** Parses SoupBinTCP / MoldUDP64 length-prefixed frames (`u16` BE length + payload) directly over `&[u8]` slices via `from_be_bytes` with zero heap allocations. 48-bit ITCH nanosecond timestamps (`[u8; 6]`) decode into `lob_core::Timestamp(u64)`.
- **In-Scope Message Types:**
  - `S` (12B, System Event): session markers (`O`/`S`/`Q`/`M`/`E`/`C`).
  - `R` (39B, Stock Directory): maps `stock_locate: u16` -> 8-byte ASCII ticker for O(1) symbol filtering backed by a compact `[u64; 1024]` bitset (8 KiB, avoiding a 64 KiB stack array).
  - `A` (36B, Add Order) & `F` (40B, Add Order w/ MPID): `order_ref: u64`, `side: 'B'|'S'`, `shares: u32`, `price4: u32` (ITCH `$0.0001` fixed-point -> `Price(i64::from(price4) / tick_divisor)`, validating `tick_divisor >= 1` at construction).
  - `E` (31B, Order Executed) & `C` (36B, Order Executed w/ Price): passive resting execution of `executed_shares: u32` (plus execution price / printable flag on `C`).
  - `X` (23B, Order Cancel): partial reduction by `canceled_shares: u32`.
  - `D` (19B, Order Delete): full cancel of `order_ref`.
  - `U` (35B, Order Replace): `orig_order_ref: u64` -> `new_order_ref: u64`, `shares: u32`, `price4: u32`.
  - All other valid ITCH 5.0 message types are skipped cleanly by frame length and counted in `ParseStats::skipped`.
- **ITCH -> `lob-core::Command` Normalization (`ItchNormalizer`):**
  - During offline ITCH -> `.lob` conversion, `ItchNormalizer` tracks `order_ref -> (Side, Price, Qty)` so:
    - `A`/`F` -> `Command::Add(NewOrder { order_id, trader_id: TraderId(0), tif: Gtc, stp: None, ... })`.
    - `D` -> `Command::Cancel { order_id }`.
    - `X`, `E`, `C` -> `Command::Modify { new_qty: rem - delta }` (preserving FIFO priority) when `delta < rem`, or `Command::Cancel` when `delta >= rem` (`E`/`C` also emit an optional `TradeMark` tape record for replay analytics).
    - `U` (rebinds `orig_order_ref` -> `new_order_ref`, losing time priority) -> `Command::Cancel { order_id: orig }`, marked as replaced, + `Command::Add { order_id: new, ... }`.
    - Unknown `order_ref`s on `X`/`E`/`C`/`D`/`U` are skipped cleanly and counted in `ParseStats::unknown_order_ref` (never panicking or emitting zero-qty modifies).
  - Downstream replay into `lob-core` is completely stateless.
  - The commands are *venue deltas*: reports of what happened, to be recorded with `OrderBook::apply_delta` and never matched (RFC 0001 §1.6). A bid that rests above an ask on the venue rests there in the replay too.
  - `U` stays two records with the same timestamp and nothing between them. The replacement is validated before either is written, so a replay cannot lose the original without getting the replacement. The cancel carries the mark `AUX_REPLACED` (§1.2), and consumers apply the pair as one change (§2.1).
- **One Security per Tape:** A tape describes one book.
  - `symbol = Some(..)`: orders of all other securities are filtered out. If the input ends without a Stock Directory entry for the symbol, conversion fails with `ConvertError::SymbolNotFound` rather than producing an empty tape.
  - `symbol = None`: locks onto the first security seen, by Stock Directory entry or, if an order message comes first, by its `stock_locate`. The first message about another one fails with `ParseError::MultipleSymbols { first, second }`, carrying locate codes and tickers as far as known. A further locate code to which the directory gives the same ticker is the same security. The tape's header gets the ticker from the directory only; without an entry it stays empty, even if the orders name one.
  - Every ticker given for the kept security is compared with the first one known, be it configured, from the directory or from an `A`/`F`, before any state changes. A contradiction under the same locate code fails with `ParseError::MultipleSymbols`, or `ParseError::SymbolMismatch { expected, found }` if a symbol is configured. Blank tickers in `A`/`F` are accepted. `E`, `C`, `X`, `D` and `U` carry no ticker and go by their locate code alone.
  - A full exchange session lists every security in its directory, so it always needs an explicit symbol.
  - On any error the output has no valid header. The Python binding writes to a temporary file that is renamed only on success and deleted otherwise, so an existing output stays as it was.

### 1.2 Compact `.lob` Binary Tape (v2) + Readers
- **Versioned 64-byte Header (little-endian):**
  - `magic: [u8; 8]` (`b"LOBTAPE\0"`), `version: u16` (`2`), `flags: u16`, `record_size: u32` (`48`), `record_count: u64`, `tick_size_nanos: u64`, `symbol: [u8; 8]`, `seed: u64` (`0` for real feeds), `_reserved: [u8; 16]`.
  - `flags` bit 0 (`FLAG_VENUE_DELTAS`) says what the commands mean (`TapeFlow`). Set: venue deltas, to be recorded without matching; `convert_itch_to_tape` sets it. Clear: orders, to be matched; synthetic tapes contain aggressive orders whose trades only come about by matching. The other bits are reserved.
  - **Version 1 is refused** with `TapeError::UnsupportedVersion(1)` (`TapeFormatError` in Python), whose message says to convert or generate the tape again. Its layout was the same, but the flag did not exist, so tapes converted from ITCH look like orders and would be matched, counting trades twice. Nothing in the file tells the two kinds apart. *Tradeoff:* synthetic v1 tapes would have been read correctly, and there is no switch to vouch for one; since any tape can be reproduced from its source or seed, an explicit override is not worth another way to get it wrong.
  - The header is completed last, and `record_count` last of all, after everything else has been flushed. Until then it is an impossible value that every reader refuses, also if the count itself is only written in part. *Limits:* a generic `Write + Seek` cannot take back what it has passed on, so if the final flush or seek reports an error, the output can be valid all the same; and no `fsync` orders the writes in case the machine crashes. Whoever needs all or nothing writes to a temporary file and renames it, as the Python binding does.
- **Fixed-Size 48-byte `LobRecord` (little-endian, 8B-aligned, `const _: () = assert!(size_of::<LobRecord>() == 48)`):**
  - `timestamp_ns: u64` (8B) | `order_id: u64` (8B) | `price_ticks: i64` (8B) | `qty: u64` (8B) | `trader_id: u32` (4B) | `kind: u8` (`Add=0, Cancel=1, Modify=2, TradeMark=3, SystemEvent=4`) | `side: u8` | `tif: u8` | `stp: u8` | `aux_flags: u8` | `_pad: [u8; 7]`.
  - `aux_flags` depends on the kind: bit 0 of a `TradeMark` is `AUX_PRINTABLE`, bit 0 of a `Cancel` is `AUX_REPLACED`, a `SystemEvent` has its code there. Other bits are reserved and ignored.
  - 4 records pack cleanly into 3 cache lines (192B) and convert directly to `lob_core::Command` with zero allocations.
- **`TradeMark` Contract:** An execution (`E`, `C`) is two consecutive records: the `TradeMark`, then the `Modify` or `Cancel` that takes the executed shares out of the book. When the mark is read, the book still contains them. The second record is not another trade; executions are counted by their marks only. Tapes written with `ItchConfig::trade_marks = false` have the reductions only: replays of them report no executions, and backtests take executions for cancels, so resting orders fill only when an opposite quote reaches them. Nothing in the header says so. The Python binding always writes marks.
- **Replacement Contract:** A `Cancel` with `AUX_REPLACED` is followed at once by the `Add` of the new order, with the same timestamp and on the same side. It decodes to `TapeEvent::Replaced`. The mark is needed because an unrelated cancel and add can be neighbours with the same timestamp, too; those stay two changes. `TapeIter`, `get` and the ring feeder still deliver records one by one. A mark without its `Add` fails a replay with `TapeError::UnpairedReplacement`. On a tape of orders the mark has no meaning.
- **Readers:**
  - `OwnedTapeReader::open` (safe, the default) reads the whole file into memory. Later truncation or modification of the file has no effect on it; a change *during* `open` may go unnoticed, but the bytes in memory always match their own header in length. It costs memory for the whole tape. It takes regular files only, checks the header against the file's length before allocating (fallibly) for the records, and never reads more than that length.
  - `MmapTapeReader::open` is an `unsafe fn`. The caller promises that the contents and length of the file do not change, by any process, until the reader is dropped; breaking that is undefined behaviour or `SIGBUS`. No code can check it, hence `unsafe`. The benchmarks and allocation gates share one helper (`lob_bench::temp_tape`) that creates the file exclusively in a new directory only the user can enter, closes it, maps it, and removes both, also after an error or a panic.
  - `memmap2::Mmap::map` inside it is the sole `unsafe` call in `lob-feed`, isolated in `mmap.rs`.
  - Both have the same interface.
  - Header magic, `version == 2`, `record_size == 48`, and `record_count.checked_mul(48).and_then(|n| n.checked_add(64)) == Some(file_len)` are validated with checked arithmetic at open so corrupted headers cannot wrap `u64`.
  - Records decode via safe `from_le_bytes` slice reads (no raw struct casts, no UB from unaligned bytes or invalid enum discriminants; compiles to plain `mov` loads on x86_64).
  - Exposes `len()`, `get(idx)`, zero-alloc `Iterator<Item = Result<TapeEvent, TapeError>>`, and a `lob_ring::Producer<Command>` feeder helper.

### 1.3 Seeded Synthetic L3 Generator (`SyntheticFeed`)
- Deterministic seeded PRNG keyed by `SyntheticConfig { seed, base_price, spread_ticks, target_resting, p_add, p_cancel, p_modify, p_cross, count }` (no ambient randomness).
- Maintains a pre-allocated active-order pool so generated cancels and modifies always target live resting orders. Implements `Iterator<Item = LobRecord>` for both direct streaming and `.lob` tape generation.

---

## 2. `lob-sim` Event Loop, Latency, Queue-Position Fills & Features

### 2.1 Deterministic Event-Time Loop & Latency Model (`SimEngine`)
- Single-threaded, zero-alloc hot path merging two streams ordered by `(event_time_ns: u64, seq: u64)` (deterministic tie-break: market events before strategy commands at equal timestamps, configurable):
  1. **Market stream:** `TapeEvent`s from a tape or `SyntheticFeed`. `MarketSource::flow()` tells whether they are recorded or matched: tapes answer from their header and `SyntheticFeed` is order flow. The method has no default, and decoded events are wrapped with `Events::orders` or `Events::venue_deltas`, because the wrong choice yields plausible nonsense rather than an error.
  2. **Delayed strategy queues:** Pre-warmed min-heaps for inbound market observations (`exchange -> strategy` with `feed_latency`) and outbound strategy orders (`strategy -> exchange` with `order_latency`), enforcing per-link FIFO monotonicity via overflow-safe `arrival_ts = sim_clock.saturating_add(latency.sample(&mut rng)).max(last_arrival_ts)`.
- **Replacements:** On venue deltas, a marked cancel and its add are read together and applied with `OrderBook::replace`: one step of the engine, one update of the exchange's and the delayed book, one evaluation of quote-driven fills, one notification, one feature row. If the book refuses it, both halves are refused. They still count as two in `event_count` and `rejected_commands`, which count records.
- **Allocation:** `SimEngine::step` allocates only when a buffer exceeds both its initial room and its own high-water mark. The rustdoc of `SimEngine` lists all of them. Configurable: resting historical orders, strategy orders, messages in flight, log entries. Fixed: 1024 book events per market event, 1024 fills per market event or arriving order, 1024 price levels per walk, 64 actions per callback. Levels outside the dense window always allocate. *Tradeoff:* the fixed ones are not derived from the capacity, since the true bound is one event per resting order, which would reserve hundreds of megabytes at the largest capacity for a sweep of the whole book.
- **Visibility with `feed_latency > 0`:** The strategy sees a second, delayed `OrderBook`, to which each command is applied `feed_latency` after the exchange's book, in the same way (recorded or matched). Everything in `SimContext`, including position and open orders, is as old as that. The exchange-current book is never exposed to the strategy; its orders are matched against it on arrival. With zero feed latency both are the same book.
- **Pluggable `LatencyModel` Trait (Zero-Alloc, Seeded):**
  - `FixedLatency(u64)`: constant nanoseconds.
  - `LogNormalLatency { mu: f64, sigma: f64, min_ns: u64, max_ns: u64 }`: clamped seeded Box-Muller draw.
  - `EmpiricalLatency { samples_ns: Box<[u64]> }`: uniform draw over pre-loaded measured nanosecond samples.

### 2.2 Realistic FIFO Queue-Position Fill Model (`QueueTracker` / `ShadowBook`)
- **Design Choice:** Replay historical L3 flow into a `lob_core::OrderBook` that contains nothing else (in its `BookState` role for venue deltas, its `MatchingEngine` role for order flow) and isolate strategy orders in a deterministic `ShadowBook` / `QueueTracker` (assigned synthetic `OrderId`s and isolated `TraderId`). Directly injecting aggressive strategy orders into the live historical book would consume real historical liquidity and cause later historical `Cancel`/`Modify` tape events to fail with `OrderNotFound`, diverging the book.
- **Pre-Warmed Per-Order Metadata:** Because Phase 1's `Event::Canceled` does not carry `(side, price)` and `Event::Modified` reports `new_qty` rather than `delta`, `QueueTracker` maintains a pre-warmed per-order map of `OrderId -> (Side, Price, Qty, order_seq)` (keeping `lob-core`'s lean Phase 1 event format untouched). This enables O(1) resolution of:
  - **Passive resting limit orders:** On arrival at `(side, price)` at `strat_seq`, initialize `qty_ahead = level_total_qty`.
    - Trades at `price` decrement `qty_ahead` first; residual trade volume fills `open_qty`.
    - Price-through (opposite best crosses `price`) fills remaining `open_qty` immediately at `price`.
    - `Event::Canceled`: look up `(side, price, old_qty, order_seq)` and if `order_seq < strat_seq`, decrement `qty_ahead` by `remaining_qty`.
    - `Event::Modified { lost_priority: false, new_qty }`: compute `delta = old_qty - new_qty` and decrement `qty_ahead` if `order_seq < strat_seq`.
    - `Event::Modified { lost_priority: true, new_price, new_qty }`: decrement `qty_ahead` on the *old* `(side, old_price)` level by `old_qty` if `order_seq < strat_seq`, then update `order_seq` to the new monotonic sequence at `(side, new_price)`.
    - **Locked or crossed historical book:** orders there evidently do not trade, as in a halt or before an auction, so neither does the strategy. Opposite quotes do not fill resting strategy orders, and arriving ones take nothing: `GTC` and `PostOnly` rest, `IOC` is canceled, `FOK` is refused with `FokInsufficientLiquidity`. Otherwise canceling and resending would earn fills that waiting does not. Once the book is normal again, quotes that still reach the resting orders fill them, at the limit price of these. Reported executions count at any time.
    - Modes: `FillModel::ExactL3Fifo` (default), plus `FillModel::Conservative` (ignores ahead cancels; shrinks only on trades) and `FillModel::ProRata` (for L2-only feeds).
  - **Counting each execution once:** Matched executions arrive as `Event::Trade`. Reported ones arrive as a `TradeMark`, handed to `QueueTracker::trade_mark` *before* the associated reduction, while the book still contains the shares. The mark moves the queue and yields the fills, and is kept as the single *pending* execution. The next `Modify` or `Cancel` that takes quantity from the same order clears it, and only what exceeds the executed quantity counts as canceled. A strategy order that arrives between the two (possible with `TieBreak::StrategyFirst`) does not count the executed shares as ahead of it and cannot take them either. There is one pending slot, so a mark must be followed by its reduction before the next mark, as `ItchNormalizer` guarantees.
  - **Aggressive / crossing orders (GTC crossing leg, IOC, FOK):** Matched at `t_submit + order_latency_ns` against current `OrderBook` resting levels with deterministic price-time sweep and temporary synthetic depletion tracking so consecutive strategy orders cannot double-fill the same resting liquidity before the next book update.

### 2.3 Rust-Side `Strategy` Trait & Coarse-Grained Batch Execution
- Python never registers per-tick callbacks on the hot path. All simulation loops run end-to-end in Rust:
  ```rust
  pub trait Strategy {
      fn on_book_update(&mut self, ctx: &SimContext<'_>, actions: &mut ActionBuffer);
      fn on_fill(&mut self, fill: &FillEvent, ctx: &SimContext<'_>, actions: &mut ActionBuffer) {}
      fn on_reject(&mut self, order_id: OrderId, reason: RejectReason, ctx: &SimContext<'_>) {}
  }
  ```
- `SimContext` exposes read-only `timestamp`, `&OrderBook`, top-K snapshot, position, cash, and open strategy orders; `ActionBuffer` reuses a pre-allocated `Vec<StrategyAction>`.
- Coarse-grained entrypoints: `replay_tape(tape, config)`, `extract_features(tape, config)`, `run_backtest(tape, strategy, config)`.
- Phase 2 ships only minimal built-in Rust strategies (`NoOpStrategy`, `FixedSpreadMarketMaker`) for verification and parity tests.

### 2.4 Vectorized Microstructure Features
- Sampled on every book-changing event (`sample_interval_ns == 0`) or on a fixed nanosecond grid (`sample_interval_ns > 0`). One-sided/empty books emit `NaN` for derived floats, Arrow null validity bits for Arrow columns, and `Price::INVALID` (`PRICE_INVALID` exported in `lob_engine._core`) for raw tick arrays.
- **Columns:**
  - Clock & BBO: `timestamp_ns: i64`, `bid_px: i64`, `bid_qty: u64`, `ask_px: i64`, `ask_qty: u64` (integer ticks; `tick_size` in schema metadata).
  - Spread & Midprice: `spread_ticks = ask_px - bid_px` (`i64`, 0 when locked and negative when crossed; such rows are kept), `midprice = 0.5 * (bid_px + ask_px)` (`f64`).
  - Microprice: `(P1_b * Q1_a + P1_a * Q1_b) / (Q1_b + Q1_a)` (`f64`).
  - Multi-level OFI (`k = 1..K`, default `K = 5`): Cont-Kukanov-Stoikov generalized level-k order flow imbalance, stored in Arrow as a contiguous `FixedSizeListArray` of width `K` (and/or `ofi_l1..ofi_lK` columns) so 2D `[T, K]` NumPy reshape is also zero-copy.
  - L2 Depth Imbalance: `imbalance_l1` and cumulative `imbalance_lk` in `[-1, 1]`.
- Uses new zero-alloc `OrderBook::l2_snapshot_into(&self, side: Side, out: &mut [L2Level]) -> usize` in `lob-core`.

---

## 3. `lob-py` Zero-Copy PyO3 / NumPy / Arrow FFI & Python Package (`uv` + `maturin`, Python 3.11–3.13)

### 3.1 FFI Version Matrix, GIL Release, & Single-Owner Zero-Copy Buffers
- **Aligned FFI Versions:** Bump workspace `pyo3` from `0.22` to an aligned Python 3.13-native release (`pyo3 = "0.24"` or `"0.25"`, matching `numpy`, `pyo3-arrow`, `arrow-array`, and `arrow-schema`; note `py.allow_threads` is renamed to `py.detach` on `0.26+`). Keep `pyo3`, `numpy`, and `pyo3-arrow` as `optional = true` in `crates/lob-py/Cargo.toml`, enabled exclusively by `extension-module = ["pyo3/extension-module", "dep:numpy", "dep:pyo3-arrow"]` so plain `cargo test --workspace` stays `libpython`-free.
- **GIL Release:** Every batch entrypoint extracts and validates Python arguments (no `Bound<'py, _>` handles enter the closure), releases the GIL via `py.allow_threads(|| ...)` across `Send` Rust types (`OwnedTapeReader`, `OrderBook`, `SimEngine`), and re-acquires the GIL only to wrap the finished `Arc<RecordBatch>`.
- **Single-Owner Buffer Model (`Arc<RecordBatch>` Source of Truth):**
  - Each result `#[pyclass]` stores its completed columnar output once as an `Arc<arrow_array::RecordBatch>`.
  - **Arrow PyCapsule Export:** Exposes **both** `__arrow_c_array__` and `__arrow_c_stream__` via `pyo3-arrow`, cloning the cheap `Arc`-backed `RecordBatch` so repeated `pyarrow.table(res)` / `polars.from_arrow(res)` calls work zero-copy without exhausting the object; lifetime is governed by Arrow's C Data Interface `release` callback.
  - **Read-Only Zero-Copy NumPy Views:** `.as_numpy()` returns **read-only** (`arr.flags.writeable == False`, `C_CONTIGUOUS`) NumPy views borrowing the `RecordBatch`'s underlying `arrow_buffer::Buffer`s, with a Python capsule holding the `Arc` set as `arr.base`. Marking shared views read-only is mandatory for memory soundness so Python cannot mutate immutable Arrow buffers behind Rust/PyArrow/Polars's back.

### 3.2 Python API Surface, Typing, Errors & Packaging
- **Native module (`lob_engine._core`):**
  - `PRICE_INVALID: int` (exact sentinel matching `lob_core::Price::INVALID`)
  - `version() -> str`
  - `convert_itch_to_tape(itch_path, out_path, *, symbol=None, tick_divisor=1) -> ParseStats`
  - `generate_synthetic_tape(out_path, *, seed, count, base_price=100_000, ...) -> None`
  - `replay_tape(path, *, base_price=None, capacity=None) -> ReplayResult`
  - `extract_features(path, *, depth=5, sample_interval_ns=0, base_price=None) -> FeatureResult`
  - `run_backtest(path, *, strategy="noop", strategy_params=None, feed_latency_ns=0, order_latency_ns=0, fill_model="exact_l3_fifo", seed=0) -> BacktestResult`
- All path arguments accept `os.PathLike[str] | str` (via `PathBuf`).
- Input files, tapes and ITCH alike, must be regular files and are read into memory instead of mapped. The paths are the user's, and the binding cannot promise that no other process changes the files, so a mapping would let safe Python code cause undefined behaviour. The price is memory for the whole input during the call. A read is bounded by the file's length when it is opened, so growing files, pipes and devices cannot exhaust the memory; there is no configurable limit below that, and a file that cannot be allocated for raises `MemoryError`. *Tradeoff:* ITCH input is not converted incrementally, which would bound memory further but needs a streaming framer.
- Result `#[pyclass]` objects (`ReplayResult`, `FeatureResult`, `BacktestResult`) expose `__arrow_c_array__`, `__arrow_c_stream__`, `.as_numpy()`, and scalar summary fields (`flow`, `event_count`, `fill_count`, `final_pnl_ticks`, `max_drawdown_ticks`, `elapsed_ns`), plus thin Python helpers `.to_pyarrow()` / `.to_polars()`.
- **Typing & Packaging:** Strict `python/lob_engine/_core.pyi` (using `Literal[...]` for `strategy`/`fill_model` and `TypedDict` for `strategy_params`) + `py.typed` (PEP 561). `pyproject.toml` declares `numpy>=1.26` (NumPy 2.x ABI compatible) in `[project] dependencies` (since `rust-numpy` imports NumPy's C-API at runtime), `pyarrow`/`polars` as optional extras, and `pyarrow`/`polars`/`mypy` in `[dependency-groups] dev`. Remove `pythonpath = ["python"]` from `[tool.pytest.ini_options]` once `maturin` editable install is active so `pytest` never shadows `_core.*.so`.
- **Exceptions:** Standard `ValueError` for invalid arguments (e.g., `depth <= 0`, unknown `fill_model`), and domain hierarchy rooted at `LobEngineError(Exception)` -> `FeedParseError` (including several securities without a `symbol`, contradicting tickers under one locate code, and a `symbol` that is not listed), `TapeFormatError` (including tapes of version 1), `SimulationError`. Individual order rejections during `run_backtest` are recorded as simulation events in the output log, not raised as exceptions (no panics crossing FFI).

---

## 4. Verification & Benchmark Gates

- **Systems / Feed / Sim (Rust):**
  - ITCH 5.0 golden-fixture round-trip tests (`S, R, A, F, E, C, X, D, U` + skipped types + unknown `order_ref`s) and `proptest` malformed/truncated-packet fuzzing (0 panics).
  - `.lob` tape round-trip + corrupted header (`checked_mul`/`checked_add` overflow), truncation, and invalid-discriminant rejection tests; deterministic `SyntheticFeed` replay check.
  - `CountingAlloc` (`harness = false`) zero-alloc gate: `allocs == 0 && reallocs == 0` over 500k `MmapTapeReader -> OrderBook` and pre-warmed `SimEngine` + `QueueTracker` steps after warmup.
  - Throughput floors (Release + LTO + `target-cpu=native`): ITCH -> `.lob` **>= 10M msgs/s**, `mmap` `.lob` -> `lob-core` **>= 8M msgs/s**, `lob-sim` no-op **>= 5M events/s**, single-thread replay + 5-level feature extraction **>= 2M events/s**.
- **Quant / PyO3 / Python:**
  - `pytest` parity suite validating `extract_features` and `run_backtest` against independent naive Python reference implementations (exact on integers/fills/PnL, `rtol=1e-12, atol=1e-12` on floats; empty/one-sided books, priority-preserving vs. priority-losing modifies, latency lookahead prevention).
  - Zero-copy + lifetime/GC test on the **same** result object: asserts `arr.flags.c_contiguous`, `arr.flags.writeable is False`, `arr.base is not None`, matching buffer addresses across `arr.__array_interface__["data"][0]` and `pa.table(res)[col].buffers()[1].address` (and `pl.from_arrow(res)`), followed by `del res; gc.collect()` and summing/reading both NumPy and Arrow/Polars views to rule out use-after-free.
  - GIL-release concurrency test on a ~50–100 ms Rust replay verifying a background Python thread increments *during* the Rust execution window.
  - `mypy` / `stubtest` check against `_core.pyi`.
  - Pure FFI export overhead (wrapping an already-computed 1M-row `RecordBatch` into Python + `pa.table` / `pl.from_arrow` / `.as_numpy()`): **< 1 ms** (empty batch round-trip **< 50 us**).

---

## 5. Plain-English Walkthrough (No Black-Box Work)

### The Problem
Phase 1 gave us a fast, verified L3 matching engine (`lob-core`) and lock-free ring buffer (`lob-ring`), but they only speak in-memory Rust structs. To backtest strategies on real exchange data and analyze results in Python, we need three layers: (1) a feed parser for NASDAQ ITCH 5.0 market data, (2) a backtest simulator that models realistic latency and queue position without corrupting historical market state, and (3) a Python bridge that hands millions of rows of features and fills to NumPy, PyArrow, and Polars without slowing down or copying gigabytes of RAM.

### Key Design Tradeoffs & Why We Chose Them
1. **Normalize ITCH 5.0 once into a compact 48-byte `.lob` binary tape:** Raw ITCH uses variable-length big-endian messages and passive-only deltas (e.g., Replace changes the order ID, Cancel only states delta shares), forcing stateful tracking on every pass. Converting once offline into fixed 48-byte little-endian records makes every backtest a fast, stateless sequential scan.
2. **Owned reads by default, `mmap` for those who can vouch for the file, and safe `from_le_bytes` decoding:** Reading a tape into memory is safe whatever happens to the file. `memmap2` lets the OS page multi-gigabyte tapes straight from disk with zero extra copies, but only the caller can know that nobody changes the file meanwhile, so opening one is `unsafe`. In both cases, decoding each 48-byte slice safely with `from_le_bytes` avoids undefined behavior on alignment or corrupted bytes and still compiles to plain CPU loads.
3. **Shadow `QueueTracker` instead of injecting strategy orders into the historical `OrderBook`:** If a simulated strategy aggressively buys resting historical liquidity out of the real book, later historical `Cancel`/`Modify` events for those orders would fail and corrupt the replay. Keeping a small pre-warmed lookup table in `lob-sim`'s shadow tracker lets us model exact FIFO queue position and ahead-of-you cancellations without bloating `lob-core`'s lean Phase 1 events or altering historical book state.
4. **Coarse-grained GIL-free batch calls instead of per-tick Python callbacks:** Calling back into Python on every market event pays Python's interpreter and GIL overhead millions of times. Running the full simulation loop inside Rust while releasing the GIL (`py.allow_threads`) keeps throughput in the millions of events per second and lets other Python threads run freely.
5. **Single-owner `Arc<RecordBatch>` with zero-copy Arrow PyCapsules + read-only NumPy views:** Rust builds one immutable, reference-counted Arrow `RecordBatch` while the GIL is released. Both PyArrow/Polars (via Arrow's C Data Interface `release` callback) and NumPy (via a read-only view whose `base` keeps the Rust owner alive) point straight at the exact same bytes in RAM—giving microsecond handoffs on million-row batches with zero copies and zero risk of Python mutating shared Arrow memory or causing use-after-free bugs.
