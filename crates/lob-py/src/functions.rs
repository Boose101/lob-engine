//! The batch functions.
//!
//! They all have the same shape: convert and check the arguments, run the job
//! on plain Rust data without the GIL, wrap the result.
//!
//! Input files are read into memory, not mapped. The paths come from the user,
//! and nothing here can promise that no other process modifies or truncates the
//! file meanwhile, which with a mapping would be undefined behaviour. The price is
//! memory for the whole file while the function runs.
//!
//! Only regular files are read, and no more of them than their length when they are
//! opened, so a pipe, a device or a file that keeps growing cannot use up the
//! memory. There is no other limit: a file that does not fit raises MemoryError.

use std::path::PathBuf;
use std::time::Instant;

use lob_core::Price;
use lob_feed::{
    ItchConfig, OwnedTapeReader, Symbol, SyntheticConfig, SyntheticFeed, TapeMeta, TapeWriter,
};
use lob_sim::{
    BacktestConfig, BacktestReport, FeatureConfig, FillModel, FixedLatency, FixedSpreadMarketMaker,
    MarketMakerParams, NoOpStrategy, ReplayConfig, SimConfig, MAX_CAPACITY, MAX_DEPTH,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::args::{int, optional_int, Narrow, Params};
use crate::errors::JobError;
use crate::output::replace_file;
use crate::results::{BacktestResult, FeatureResult, ParseStats, ReplayResult};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(convert_itch_to_tape, m)?)?;
    m.add_function(wrap_pyfunction!(generate_synthetic_tape, m)?)?;
    m.add_function(wrap_pyfunction!(replay_tape, m)?)?;
    m.add_function(wrap_pyfunction!(extract_features, m)?)?;
    m.add_function(wrap_pyfunction!(run_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(_bench_make_result, m)?)
}

fn nanos_since(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn price(value: Option<i128>, name: &str) -> PyResult<Option<Price>> {
    let price = value.map(|value| value.to(name)).transpose()?.map(Price);
    if price == Some(Price::INVALID) {
        return Err(PyValueError::new_err(format!(
            "{name} must not be PRICE_INVALID"
        )));
    }
    Ok(price)
}

/// Convert a file of length-prefixed NASDAQ ITCH 5.0 messages to a .lob tape.
///
/// Only orders of the ticker `symbol` are kept. If it is None, the input must be
/// about a single security; a second one raises FeedParseError, since a tape
/// describes one book. So does a `symbol` that the input does not list, and an
/// order whose own ticker contradicts the one its locate code stands for.
/// `tick_divisor` is the tick size in units of $0.0001. The whole input is read
/// into memory; it must be a regular file. `out_path` is replaced once the conversion has succeeded, and left
/// alone if it fails.
#[pyfunction]
#[pyo3(signature = (itch_path, out_path, *, symbol=None, tick_divisor=1))]
fn convert_itch_to_tape(
    py: Python<'_>,
    itch_path: PathBuf,
    out_path: PathBuf,
    symbol: Option<&str>,
    #[pyo3(from_py_with = int)] tick_divisor: i128,
) -> PyResult<ParseStats> {
    let symbol = symbol
        .map(Symbol::new)
        .transpose()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let config = ItchConfig {
        symbol,
        tick_divisor: tick_divisor.within("tick_divisor", 1, u32::MAX)?,
        ..ItchConfig::default()
    };
    let stats = py.allow_threads(move || -> Result<_, JobError> {
        let itch = lob_feed::read_regular_file(itch_path)?;
        replace_file(&out_path, |out| {
            Ok(lob_feed::convert_itch_to_tape(&itch, &config, out)?)
        })
    })?;
    Ok(ParseStats(stats))
}

/// Write a tape of random but reproducible order flow.
///
/// Prices are centred on `base_price` with a spread of at least `spread_ticks`.
/// About `target_resting` orders rest at any time. The `p_*` arguments are the
/// relative weights of new passive orders, cancels, modifies and aggressive
/// orders. `tick_size_nanos` is only recorded in the tape's header.
#[pyfunction]
#[pyo3(signature = (
    out_path, *, seed, count, base_price=100_000, spread_ticks=2,
    target_resting=1_000, p_add=0.45, p_cancel=0.35, p_modify=0.15, p_cross=0.05,
    tick_size_nanos=10_000_000
))]
#[allow(clippy::too_many_arguments)] // Keyword-only in Python.
fn generate_synthetic_tape(
    py: Python<'_>,
    out_path: PathBuf,
    #[pyo3(from_py_with = int)] seed: i128,
    #[pyo3(from_py_with = int)] count: i128,
    #[pyo3(from_py_with = int)] base_price: i128,
    #[pyo3(from_py_with = int)] spread_ticks: i128,
    #[pyo3(from_py_with = int)] target_resting: i128,
    p_add: f64,
    p_cancel: f64,
    p_modify: f64,
    p_cross: f64,
    #[pyo3(from_py_with = int)] tick_size_nanos: i128,
) -> PyResult<()> {
    let config = SyntheticConfig {
        seed: seed.to("seed")?,
        base_price: Price(base_price.to("base_price")?),
        spread_ticks: spread_ticks.to("spread_ticks")?,
        target_resting: target_resting.to("target_resting")?,
        p_add,
        p_cancel,
        p_modify,
        p_cross,
        count: count.to("count")?,
    };
    let meta = TapeMeta {
        tick_size_nanos: tick_size_nanos.to("tick_size_nanos")?,
        seed: config.seed,
        ..TapeMeta::default()
    };
    py.allow_threads(move || -> Result<(), JobError> {
        let feed = SyntheticFeed::new(config)?;
        replace_file(&out_path, |out| {
            let mut writer = TapeWriter::new(out, meta)?;
            for record in feed {
                writer.write_record(&record)?;
            }
            writer.finish()?;
            Ok(())
        })
    })?;
    Ok(())
}

/// Replay a tape through the order book and return its executions.
///
/// A tape converted from ITCH says what happened at the exchange. It is recorded
/// without matching, so the executions are those on the tape, and the book may be
/// locked or crossed at times. The orders on a synthetic tape are matched. The
/// result's `flow` tells which it was.
///
/// Tapes written before version 2 of the format raise TapeFormatError, as they do
/// not say which of the two they need. Convert or generate them again.
///
/// `base_price` is a price near the market, around which the fast part of the
/// book is centred, and `capacity` the number of resting orders to allocate for
/// up front. Both only affect speed.
#[pyfunction]
#[pyo3(signature = (path, *, base_price=None, capacity=None))]
fn replay_tape(
    py: Python<'_>,
    path: PathBuf,
    #[pyo3(from_py_with = optional_int)] base_price: Option<i128>,
    #[pyo3(from_py_with = optional_int)] capacity: Option<i128>,
) -> PyResult<ReplayResult> {
    let mut config = ReplayConfig {
        base_price: price(base_price, "base_price")?,
        ..ReplayConfig::default()
    };
    if let Some(capacity) = capacity {
        config.capacity = capacity.within("capacity", 1, MAX_CAPACITY)?;
    }
    let (report, elapsed_ns) = py.allow_threads(move || -> Result<_, JobError> {
        let start = Instant::now();
        let reader = OwnedTapeReader::open(path)?;
        let report = lob_sim::replay_tape(reader.view(), &config)?;
        Ok((report, nanos_since(start)))
    })?;
    Ok(ReplayResult::new(report, elapsed_ns))
}

/// Replay a tape and sample microstructure features of the book.
///
/// There is a row after every event that changed the book, or with
/// `sample_interval_ns` > 0 one at every multiple of it. `depth` is the number of
/// levels K in the `ofi` and `imbalance_lk` columns, at most 256. `base_price` is
/// a price near the market and only affects speed. `spread_ticks` is 0 or negative
/// while the exchange reported a locked or crossed book.
#[pyfunction]
#[pyo3(signature = (path, *, depth=5, sample_interval_ns=0, base_price=None))]
fn extract_features(
    py: Python<'_>,
    path: PathBuf,
    #[pyo3(from_py_with = int)] depth: i128,
    #[pyo3(from_py_with = int)] sample_interval_ns: i128,
    #[pyo3(from_py_with = optional_int)] base_price: Option<i128>,
) -> PyResult<FeatureResult> {
    let config = FeatureConfig {
        depth: depth.within("depth", 1, MAX_DEPTH)?,
        sample_interval_ns: sample_interval_ns.to("sample_interval_ns")?,
        base_price: price(base_price, "base_price")?,
        level_columns: false,
    };
    let (report, elapsed_ns) = py.allow_threads(move || -> Result<_, JobError> {
        let start = Instant::now();
        let reader = OwnedTapeReader::open(path)?;
        let report = lob_sim::extract_features(reader.view(), &config)?;
        Ok((report, nanos_since(start)))
    })?;
    Ok(FeatureResult::new(report, elapsed_ns))
}

/// A checked choice of strategy.
#[derive(Clone)]
enum StrategyChoice {
    NoOp,
    MarketMaker(FixedSpreadMarketMaker),
}

impl StrategyChoice {
    fn parse(name: &str, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        match name {
            "noop" => {
                Params::new(params, name, &[])?;
                Ok(Self::NoOp)
            }
            "fixed_spread_mm" => {
                let known = &["half_spread_ticks", "qty", "max_position", "post_only"];
                let given = Params::new(params, name, known)?;
                let mut params = MarketMakerParams::default();
                given.int("half_spread_ticks", &mut params.half_spread_ticks)?;
                given.int("qty", &mut params.qty)?;
                given.int("max_position", &mut params.max_position)?;
                given.bool("post_only", &mut params.post_only)?;
                let maker = FixedSpreadMarketMaker::new(params).map_err(JobError::from)?;
                Ok(Self::MarketMaker(maker))
            }
            _ => Err(PyValueError::new_err(format!(
                "unknown strategy '{name}'; expected 'noop' or 'fixed_spread_mm'"
            ))),
        }
    }
}

/// Simulate a strategy on a tape and return the log of its orders.
///
/// What happens at the exchange reaches the strategy after `feed_latency_ns`,
/// and its orders reach the exchange after `order_latency_ns`. With feed latency
/// the strategy decides by a delayed book, while its orders are matched against
/// the exchange's current one. While that is locked or crossed, they take nothing
/// and are not filled by quotes. `fill_model` decides when resting orders trade: "exact_l3_fifo" tracks the queue order by
/// order, "conservative" ignores cancels ahead of the strategy, "pro_rata"
/// shares every trade out. `seed` drives random latency; with the fixed
/// latencies available here, it has no effect.
///
/// Refused orders are logged as rows, not raised.
#[pyfunction]
#[pyo3(signature = (
    path, *, strategy="noop", strategy_params=None, feed_latency_ns=0,
    order_latency_ns=0, fill_model="exact_l3_fifo", seed=0
))]
#[allow(clippy::too_many_arguments)] // Keyword-only in Python.
fn run_backtest(
    py: Python<'_>,
    path: PathBuf,
    strategy: &str,
    strategy_params: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with = int)] feed_latency_ns: i128,
    #[pyo3(from_py_with = int)] order_latency_ns: i128,
    fill_model: &str,
    #[pyo3(from_py_with = int)] seed: i128,
) -> PyResult<BacktestResult> {
    let strategy = StrategyChoice::parse(strategy, strategy_params)?;
    let feed = FixedLatency(feed_latency_ns.to("feed_latency_ns")?);
    let orders = FixedLatency(order_latency_ns.to("order_latency_ns")?);
    let fill_model = match fill_model {
        "exact_l3_fifo" => FillModel::ExactL3Fifo,
        "conservative" => FillModel::Conservative,
        "pro_rata" => FillModel::ProRata,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown fill_model '{fill_model}'; expected 'exact_l3_fifo', 'conservative' \
                 or 'pro_rata'"
            )))
        }
    };
    let config = BacktestConfig {
        base_price: None,
        sim: SimConfig {
            fill_model,
            seed: seed.to("seed")?,
            ..SimConfig::default()
        },
    };
    let (report, elapsed_ns) = py.allow_threads(move || -> Result<_, JobError> {
        let start = Instant::now();
        let reader = OwnedTapeReader::open(path)?;
        let tape = reader.view();
        let report: BacktestReport = match strategy {
            StrategyChoice::NoOp => {
                lob_sim::run_backtest(tape, NoOpStrategy, feed, orders, &config)?
            }
            StrategyChoice::MarketMaker(maker) => {
                lob_sim::run_backtest(tape, maker, feed, orders, &config)?
            }
        };
        Ok((report, nanos_since(start)))
    })?;
    Ok(BacktestResult::new(report, elapsed_ns))
}

/// Benchmark helper: a FeatureResult with `rows` rows of made-up numbers and the
/// columns of `extract_features`. It exists to time the export of a result
/// apart from computing it, and is not part of the public API.
#[pyfunction]
fn _bench_make_result(
    py: Python<'_>,
    #[pyo3(from_py_with = int)] rows: i128,
) -> PyResult<FeatureResult> {
    let rows = rows.within("rows", 0, 100_000_000)?;
    py.allow_threads(move || FeatureResult::made_up(rows))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
