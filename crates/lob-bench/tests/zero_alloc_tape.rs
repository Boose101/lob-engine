//! Zero-allocation gate for tape replay (RFC 0002 section 4).
//!
//! After a warm-up, 500,000 events decoded from a memory-mapped tape and applied
//! to a pre-warmed `OrderBook` must not allocate or reallocate at all, under
//! both capacity policies.
//!
//! Built with `harness = false`: `main` is the only thread, so every counted
//! allocation belongs to the code under test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use lob_bench::workload::{new_book, Tally};
use lob_core::{
    CapacityPolicy, Command, Event, NewOrder, OrderBook, OrderId, Price, Qty, Side, StpMode,
    TimeInForce, Timestamp, TraderId, LADDER_TICKS,
};
use lob_feed::{
    MmapTapeReader, SyntheticConfig, SyntheticFeed, TapeError, TapeEvent, TapeMeta, TapeWriter,
};

const SEED: u64 = 0x5EED;
const WARMUP: usize = 50_000;
const MEASURED: usize = 500_000;
/// Above the most events one command can emit: aggressive orders have at most
/// 100 units, so they meet at most 100 makers.
const MAX_EVENTS: usize = 128;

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

/// Removes the file when dropped, so that a panic does not leave it behind.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        // It does not exist if creating it is what failed.
        let _ = std::fs::remove_file(&self.0);
    }
}

fn main() {
    check_counter_counts();

    let config = SyntheticConfig {
        seed: SEED,
        count: (WARMUP + MEASURED) as u64,
        ..SyntheticConfig::default()
    };
    let mut feed = SyntheticFeed::new(config).expect("valid configuration");
    let tape = map_tape(&mut feed);
    assert_eq!(tape.len(), WARMUP + MEASURED);

    // The feed never has more than twice its target resting.
    let capacity = 2 * config.target_resting + 1;
    gate(
        CapacityPolicy::Growable {
            initial_capacity: capacity,
        },
        &tape,
        &feed,
    );
    gate(CapacityPolicy::Fixed(capacity), &tape, &feed);
    println!("zero_alloc_tape: ok");
}

/// Writes everything `feed` generates to a temporary file and maps it. The file
/// is gone when this returns; the mapping outlives the directory entry.
fn map_tape(feed: &mut SyntheticFeed) -> MmapTapeReader {
    let name = format!("lob-bench-zero-alloc-tape-{}.lob", std::process::id());
    let file = TempFile(std::env::temp_dir().join(name));
    let meta = TapeMeta {
        seed: SEED,
        ..TapeMeta::default()
    };
    let mut writer = TapeWriter::create(&file.0, meta).expect("writable directory");
    for record in feed {
        writer.write_record(&record).expect("disk has room");
    }
    drop(writer.finish().expect("disk has room"));
    let tape = MmapTapeReader::open(&file.0).expect("tape was just written");
    std::fs::remove_file(&file.0).expect("file exists");
    tape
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

/// Applies up to `limit` events to `book`. Returns how many there were, and what
/// they did.
fn replay(
    tape: &mut impl Iterator<Item = Result<TapeEvent, TapeError>>,
    limit: usize,
    book: &mut OrderBook,
    events: &mut Vec<Event>,
) -> (usize, Tally) {
    let (mut replayed, mut tally) = (0, Tally::default());
    for event in tape.take(limit) {
        if let TapeEvent::Command { command, .. } = event.expect("valid tape") {
            events.clear();
            let result = book.process(command, events);
            tally.observe(&command, result, events);
        }
        replayed += 1;
    }
    (replayed, tally)
}

/// `feed` is the exhausted generator of `tape`; its book is the expected result.
fn gate(policy: CapacityPolicy, tape: &MmapTapeReader, feed: &SyntheticFeed) {
    let window = Price(feed.config().base_price.0 - LADDER_TICKS as i64 / 2);
    let mut book = OrderBook::with_base_price(policy, window).expect("valid capacity");
    let mut events = Vec::with_capacity(MAX_EVENTS);
    let mut iter = tape.iter();
    let (replayed, warmup) = replay(&mut iter, WARMUP, &mut book, &mut events);
    assert_eq!((replayed, warmup.other_rejects), (WARMUP, 0));

    let (mut replayed, mut tally) = (0, Tally::default());
    let (allocs, reallocs) = count_allocations(|| {
        (replayed, tally) = replay(&mut iter, MEASURED, &mut book, &mut events);
    });

    println!("{policy:?}: allocs={allocs} reallocs={reallocs} in {replayed} events; {tally:?}");
    assert_eq!(replayed, MEASURED, "{policy:?}: tape is too short");
    let rejects = tally.fok_rejects + tally.post_only_rejects + tally.other_rejects;
    assert_eq!(rejects, 0, "{policy:?}: unexpected rejects");
    let expected = [
        tally.accepted,
        tally.trades,
        tally.user_cancels,
        tally.modifies_kept,
        tally.modifies_lost,
    ];
    assert!(expected.iter().all(|&n| n > 0), "missing outcome");
    assert!(book.order_count() > 0, "{policy:?}: the book is empty");
    let state = |book: &OrderBook| (book.order_count(), book.best_bid(), book.best_ask());
    assert_eq!(state(&book), state(feed.book()), "{policy:?}: diverged");
    assert!(
        allocs == 0 && reallocs == 0,
        "{policy:?}: hot path allocated: allocs={allocs} reallocs={reallocs}"
    );
}
