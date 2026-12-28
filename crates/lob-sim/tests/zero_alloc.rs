//! Zero-allocation gate for the simulator (RFC 0002 section 4).
//!
//! After a warm-up, 500,000 steps of `SimEngine` over a memory-mapped tape, with a quoting strategy and
//! latency on both links must not allocate or reallocate at all.
//!
//! Built with `harness = false`: `main` is the only thread, so every counted
//! allocation belongs to the code under test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use lob_feed::{MmapTapeReader, SyntheticConfig, SyntheticFeed, TapeMeta, TapeWriter};
use lob_sim::{
    FillModel, FixedLatency, FixedSpreadMarketMaker, LatencyModel, LogNormalLatency,
    MarketMakerParams, SimConfig, SimEngine,
};

const WARMUP: usize = 50_000;
const MEASURED: usize = 500_000;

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

fn gate(
    name: &str,
    tape: &MmapTapeReader,
    feed: impl LatencyModel,
    orders: impl LatencyModel,
    fill_model: FillModel,
) {
    let params = MarketMakerParams {
        post_only: false,
        ..MarketMakerParams::default()
    };
    let strategy = FixedSpreadMarketMaker::new(params).expect("valid parameters");
    let config = SimConfig {
        fill_model,
        log_capacity: 2 * (WARMUP + MEASURED),
        ..SimConfig::default()
    };
    let mut engine =
        SimEngine::new(tape.iter(), strategy, feed, orders, &config).expect("valid configuration");
    let mut steps = |n| {
        for _ in 0..n {
            assert!(engine.step().expect("valid tape"), "tape is too short");
        }
    };
    steps(WARMUP);
    let counts = count_allocations(|| steps(MEASURED));
    let summary = engine.summary();
    println!("{name}: {counts:?} (allocs, reallocs) in {MEASURED} steps; {summary:?}");
    assert!(summary.fill_count > 1_000, "the workload hardly trades");
    assert!(engine.log_len() <= config.log_capacity);
    assert_eq!(counts, (0, 0), "{name}: the hot path allocates");
}

fn main() {
    // A gate that cannot fail proves nothing.
    let counted = count_allocations(|| {
        let mut vec: Vec<u64> = black_box(Vec::with_capacity(4));
        vec.extend_from_slice(black_box(&[0; 4]));
        vec.reserve_exact(1024);
        black_box(&vec);
    });
    assert_eq!(counted, (1, 1), "the counting allocator does not count");

    let config = SyntheticConfig {
        seed: 0x5EED,
        spread_ticks: 6,
        count: (WARMUP + MEASURED) as u64,
        ..SyntheticConfig::default()
    };
    let feed = SyntheticFeed::new(config).expect("valid configuration");
    let path = std::env::temp_dir().join(format!("lob-sim-zero-alloc-{}.lob", std::process::id()));
    let mut writer = TapeWriter::create(&path, TapeMeta::default()).expect("writable directory");
    for record in feed {
        writer.write_record(&record).expect("disk has room");
    }
    drop(writer.finish().expect("disk has room"));
    let tape = MmapTapeReader::open(&path).expect("tape was just written");
    // The mapping outlives the directory entry.
    std::fs::remove_file(&path).expect("file exists");

    let jitter = LogNormalLatency {
        mu: 9.0,
        sigma: 0.8,
        min_ns: 1_000,
        max_ns: 100_000,
    };
    let none = FixedLatency(0);
    gate("no latency", &tape, none, none, FillModel::ExactL3Fifo);
    gate("latency", &tape, jitter, jitter, FillModel::ExactL3Fifo);
    gate("conservative", &tape, none, jitter, FillModel::Conservative);
    gate("pro rata", &tape, none, jitter, FillModel::ProRata);
    println!("zero_alloc: ok");
}
