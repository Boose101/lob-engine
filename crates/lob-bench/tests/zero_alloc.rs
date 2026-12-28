//! Zero-allocation CI gate (RFC 0001 section 3.1).
//!
//! Streams 1,000,000 mixed near-touch events through `lob_ring` into a
//! pre-warmed `OrderBook` and requires that not a single heap allocation or
//! reallocation happens, under both capacity policies.
//!
//! Built with `harness = false`: `main` is the only thread, so every counted
//! allocation belongs to the code under test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use lob_bench::workload::{new_book, Tally, Workload, MAX_RESTING};
use lob_core::{
    CapacityPolicy, Command, Event, NewOrder, OrderBook, OrderId, Price, Qty, Side, StpMode,
    TimeInForce, Timestamp, TraderId, LADDER_TICKS,
};
use lob_ring::{Consumer, Producer};

const SEED: u64 = 0x5EED;
const WARMUP: usize = 10_000;
const MEASURED: usize = 1_000_000;
const RING_CAPACITY: usize = 1024;
/// Commands queued in the ring before the book drains it.
const BURST: usize = 64;

/// The system allocator, counting calls. `alloc_zeroed` counts as an alloc.
struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static REALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every method forwards its arguments unchanged to `System`, which
// upholds the `GlobalAlloc` contract; updating a counter does not allocate.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY: the caller upholds the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY: the caller upholds the contract of `alloc_zeroed`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        REALLOCS.fetch_add(1, Relaxed);
        // SAFETY: the caller upholds the contract of `realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds the contract of `dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

/// Runs `f` and returns how many `(allocs, reallocs)` it performed.
fn count_allocations(f: impl FnOnce()) -> (usize, usize) {
    ALLOCS.store(0, Relaxed);
    REALLOCS.store(0, Relaxed);
    f();
    (ALLOCS.load(Relaxed), REALLOCS.load(Relaxed))
}

/// The pipeline under test, with all of its storage allocated.
struct Pipeline {
    tx: Producer<Command>,
    rx: Consumer<Command>,
    book: OrderBook,
    events: Vec<Event>,
}

impl Pipeline {
    fn replay(&mut self, commands: &[Command]) -> Tally {
        let mut tally = Tally::default();
        for burst in commands.chunks(BURST) {
            // Alternate between the two push APIs, so that both are gated.
            let (batch, singles) = burst.split_at(burst.len() / 2);
            assert_eq!(self.tx.push_slice(batch), batch.len());
            for &command in singles {
                assert!(self.tx.try_push(command).is_ok());
            }
            while let Some(command) = self.rx.try_pop() {
                self.events.clear();
                let result = self.book.process(command, &mut self.events);
                tally.observe(&command, result, &self.events);
            }
        }
        tally
    }
}

fn main() {
    check_counter_counts();

    let workload = Workload::generate(SEED, WARMUP, MEASURED);
    workload.tally.assert_covers_everything();
    println!(
        "workload: {MEASURED} events, peak resting {}, {:?}",
        workload.peak_resting, workload.tally
    );

    // Pre-warmed above the peak, with Fixed as tight as "above" permits.
    assert!(workload.peak_resting <= MAX_RESTING);
    gate(
        CapacityPolicy::Growable {
            initial_capacity: MAX_RESTING + 1,
        },
        &workload,
    );
    gate(CapacityPolicy::Fixed(MAX_RESTING + 1), &workload);
    println!("zero_alloc: ok");
}

/// A gate that cannot fail proves nothing: check that the counters move, both
/// for a plain `Vec` and for an allocation made inside `lob_core`.
fn check_counter_counts() {
    let vec = count_allocations(|| {
        let mut vec: Vec<u64> = black_box(Vec::with_capacity(4));
        vec.extend_from_slice(black_box(&[0; 4]));
        vec.reserve_exact(1024);
        black_box(&vec);
    });
    assert_eq!(vec, (1, 1), "the counting allocator does not count");

    // Outside the dense window, levels live in a `BTreeMap`.
    let mut book = new_book(CapacityPolicy::default());
    let mut events = Vec::with_capacity(4);
    let deep = Command::Add(NewOrder {
        order_id: OrderId(1),
        trader_id: TraderId(1),
        side: Side::Ask,
        price: Price(10 * LADDER_TICKS as i64),
        qty: Qty(1),
        tif: TimeInForce::Gtc,
        stp: StpMode::None,
        timestamp: Timestamp(0),
    });
    let (allocs, _) = count_allocations(|| book.process(deep, &mut events).expect("valid order"));
    assert!(allocs > 0, "a deep-book insert went uncounted");
    println!("sanity: Vec counted as {vec:?}, deep-book insert as {allocs} alloc(s)");
}

fn gate(policy: CapacityPolicy, workload: &Workload) {
    let (tx, rx) = lob_ring::channel(RING_CAPACITY);
    let mut pipeline = Pipeline {
        tx,
        rx,
        book: new_book(policy),
        events: Vec::with_capacity(workload.max_events),
    };
    pipeline.replay(&workload.warmup);

    let mut tally = Tally::default();
    let (allocs, reallocs) = count_allocations(|| tally = pipeline.replay(&workload.measured));

    println!("{policy:?}: allocs={allocs} reallocs={reallocs}");
    assert_eq!(tally, workload.tally, "{policy:?}: replay diverged");
    assert_eq!(pipeline.book.order_count(), workload.final_resting);
    assert!(
        allocs == 0 && reallocs == 0,
        "{policy:?}: hot path allocated: allocs={allocs} reallocs={reallocs}"
    );
}
