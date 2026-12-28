//! Throughput floors of the simulator (RFC 0002 section 4).
//!
//! Replays a synthetic tape from a memory-mapped file and prints the median of
//! several runs next to the RFC's floor. Exits with 1 if a floor is missed. The
//! floors are meant for a native release build:
//!
//! ```sh
//! RUSTFLAGS="-C target-cpu=native" cargo run --release -p lob-bench --bin sim_bench
//! ```

use std::process::ExitCode;
use std::time::Instant;

use lob_feed::{MmapTapeReader, SyntheticConfig, SyntheticFeed, TapeMeta, TapeWriter};
use lob_sim::{
    extract_features, replay_tape, run_backtest, BacktestConfig, FeatureConfig, FixedLatency,
    FixedSpreadMarketMaker, MarketMakerParams, NoOpStrategy, ReplayConfig,
};

const EVENTS: u64 = 5_000_000;
const RUNS: usize = 7;

/// Runs `f` and returns whether its median throughput reaches `floor`, given in
/// millions of events per second.
fn measure(name: &str, floor: Option<f64>, mut f: impl FnMut() -> u64) -> bool {
    let mut rates: Vec<f64> = (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            let events = f();
            events as f64 / start.elapsed().as_secs_f64() / 1e6
        })
        .collect();
    rates.sort_unstable_by(f64::total_cmp);
    let (low, median, high) = (rates[0], rates[RUNS / 2], rates[RUNS - 1]);
    let passed = floor.is_none_or(|floor| median >= floor);
    let verdict = match floor {
        Some(floor) if passed => format!(">= {floor} PASS"),
        Some(floor) => format!(">= {floor} FAIL"),
        None => String::new(),
    };
    println!("{name:<40}{median:>8.2} M/s  ({low:.2} to {high:.2})  {verdict}");
    passed
}

fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let config = SyntheticConfig {
        seed: 0x5EED,
        count: EVENTS,
        ..SyntheticConfig::default()
    };
    let path = std::env::temp_dir().join(format!("lob-sim-bench-{}.lob", std::process::id()));
    let mut writer = TapeWriter::create(&path, TapeMeta::default())?;
    for record in SyntheticFeed::new(config)? {
        writer.write_record(&record)?;
    }
    drop(writer.finish()?);
    let reader = MmapTapeReader::open(&path)?;
    // The mapping outlives the directory entry.
    std::fs::remove_file(&path)?;
    let tape = reader.view();

    println!("{EVENTS} events, median of {RUNS} runs (lowest to highest)");
    let noop = |latency| {
        let latency = FixedLatency(latency);
        let report = run_backtest(
            tape,
            NoOpStrategy,
            latency,
            latency,
            &BacktestConfig::default(),
        );
        report.expect("valid tape").summary.event_count
    };
    let mut passed = true;
    passed &= measure("backtest, no-op", Some(5.0), || noop(0));
    measure("backtest, no-op, 10 us latency", None, || noop(10_000));
    measure("backtest, market maker, 10 us latency", None, || {
        let maker = FixedSpreadMarketMaker::new(MarketMakerParams::default());
        let latency = FixedLatency(10_000);
        let report = run_backtest(
            tape,
            maker.expect("valid parameters"),
            latency,
            latency,
            &BacktestConfig::default(),
        );
        report.expect("valid tape").summary.event_count
    });
    measure("replay", None, || {
        let report = replay_tape(tape, &ReplayConfig::default());
        report.expect("valid tape").event_count
    });
    passed &= measure("replay + 5-level features", Some(2.0), || {
        let report = extract_features(tape, &FeatureConfig::default());
        report.expect("valid tape").event_count
    });
    let grid = FeatureConfig {
        sample_interval_ns: 100_000,
        ..FeatureConfig::default()
    };
    measure("replay + 5-level features, 100 us grid", None, || {
        let report = extract_features(tape, &grid);
        report.expect("valid tape").event_count
    });
    Ok(if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
