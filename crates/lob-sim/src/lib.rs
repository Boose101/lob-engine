//! Event-time backtester and microstructure features (RFC 0002, section 2).
//!
//! * [`SimEngine`]: discrete event loop that replays a [`MarketSource`] and a
//!   [`Strategy`] against each other, with latency in both directions.
//! * [`QueueTracker`]: fills strategy orders by their place in the historical
//!   queues, without ever touching the historical book.
//! * [`run_backtest`], [`replay_tape`], [`extract_features`]: whole-tape entry
//!   points that return Arrow record batches.
//!
//! ```
//! use lob_feed::{SyntheticConfig, SyntheticFeed};
//! use lob_sim::{FixedLatency, FixedSpreadMarketMaker, MarketMakerParams, SimConfig, SimEngine};
//!
//! let feed = SyntheticFeed::new(SyntheticConfig { count: 5_000, ..Default::default() })?;
//! let maker = FixedSpreadMarketMaker::new(MarketMakerParams::default())?;
//! let latency = FixedLatency(1_000);
//! let mut engine = SimEngine::new(feed, maker, latency, latency, &SimConfig::default())?;
//! engine.run()?;
//! assert_eq!(engine.summary().event_count, 5_000);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod batch;
mod engine;
mod error;
mod features;
mod latency;
mod order_map;
mod queue;
mod replay;
mod rng;
mod source;
mod strategy;

pub use batch::{EventKind, SCHEMA_TICK_SIZE, SCHEMA_TICK_SIZE_NANOS};
pub use engine::{
    run_backtest, BacktestConfig, BacktestReport, BacktestSummary, SimConfig, SimEngine, TieBreak,
};
pub use error::SimError;
pub use features::{extract_features, FeatureConfig, FeatureReport, MAX_DEPTH, MAX_GRID_ROWS};
pub use latency::{EmpiricalLatency, FixedLatency, LatencyModel, LogNormalLatency};
pub use queue::{FillModel, Liquidity, Placement, QueueFill, QueueTracker, ShadowOrder};
pub use replay::{replay_tape, suggest_base_price, ReplayConfig, ReplayReport, MAX_CAPACITY};
pub use rng::SimRng;
pub use source::{Events, MarketSource};
pub use strategy::{
    ActionBuffer, FillEvent, FixedSpreadMarketMaker, MarketMakerParams, NoOpStrategy, OpenOrder,
    SimContext, Strategy, StrategyAction, StrategyOrder, STRATEGY_ID_BASE,
};
