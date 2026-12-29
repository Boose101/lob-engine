//! Plain replay of a tape, and what all replays share.

use std::sync::Arc;

use arrow_array::{RecordBatch, UInt64Array};
use arrow_buffer::NullBufferBuilder;
use lob_core::{CapacityError, CapacityPolicy, Event, OrderBook, Price, LADDER_TICKS};
use lob_feed::tape::KIND_ADD;
use lob_feed::{TapeFlow, TapeView};

use crate::batch::{metadata, BatchBuilder};
use crate::error::SimError;
use crate::source::{ClockedSource, MarketEvent};

/// Resting orders pre-warmed for unless configured otherwise.
pub(crate) const DEFAULT_CAPACITY: usize = 1 << 14;
/// Largest number of resting orders that can be pre-warmed for.
pub const MAX_CAPACITY: usize = 1 << 24;

/// How much of a tape [`suggest_base_price`] looks at.
const SCANNED_RECORDS: usize = 1 << 16;
const SCANNED_ADDS: usize = 1024;

/// Settings of [`replay_tape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayConfig {
    /// Price around which the book's dense window is centred. `None` picks one
    /// with [`suggest_base_price`]. It affects speed, not results.
    pub base_price: Option<Price>,
    /// Resting orders to pre-warm for, in `1..=`[`MAX_CAPACITY`]. The book grows
    /// beyond it on demand.
    pub capacity: usize,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self {
            base_price: None,
            capacity: DEFAULT_CAPACITY,
        }
    }
}

/// Result of [`replay_tape`].
#[derive(Debug, Clone)]
pub struct ReplayReport {
    /// One row per execution: a trade mark, or on a tape of orders also a match
    /// in the book.
    pub batch: Arc<RecordBatch>,
    /// Whether the tape's commands were matched or recorded.
    pub flow: TapeFlow,
    /// Records replayed.
    pub event_count: u64,
    /// Commands the book refused.
    pub rejected_commands: u64,
    /// Rows in `batch`.
    pub fill_count: u64,
    /// Orders resting at the end.
    pub resting_orders: u64,
    /// Best bid at the end.
    pub best_bid: Option<Price>,
    /// Best ask at the end.
    pub best_ask: Option<Price>,
}

pub(crate) fn check_capacity(capacity: usize) -> Result<(), SimError> {
    if (1..=MAX_CAPACITY).contains(&capacity) {
        Ok(())
    } else {
        Err(SimError::InvalidConfig("capacity must be in 1..=16777216"))
    }
}

/// A book whose dense window is centred on `centre`.
pub(crate) fn new_book(policy: CapacityPolicy, centre: Price) -> Result<OrderBook, CapacityError> {
    let start = centre.0.saturating_sub(LADDER_TICKS as i64 / 2);
    OrderBook::with_base_price(policy, Price(start))
}

/// The median price of the first orders on the tape, or 0 if there are none.
///
/// The median ignores the stub quotes far from the market with which real
/// sessions tend to begin.
#[must_use]
pub fn suggest_base_price(tape: &TapeView<'_>) -> Price {
    let mut prices: Vec<i64> = (0..tape.len().min(SCANNED_RECORDS))
        .filter_map(|idx| tape.record(idx))
        .filter(|record| record.kind == KIND_ADD)
        .map(|record| record.price_ticks)
        .take(SCANNED_ADDS)
        .collect();
    prices.sort_unstable();
    Price(prices.get(prices.len() / 2).copied().unwrap_or(0))
}

/// Replays a tape through an [`OrderBook`] and collects the executions.
///
/// What a command does depends on the [`TapeFlow`] in the
/// tape's header. Venue deltas are recorded without matching, so the executions
/// are exactly the tape's trade marks, and the book may be locked or crossed in
/// between or at the end. If the tape was written without trade marks, there are
/// no executions. Orders are matched, and the matches are executions.
///
/// # Errors
/// [`SimError::InvalidConfig`], or the first problem with the tape's records.
pub fn replay_tape(tape: TapeView<'_>, config: &ReplayConfig) -> Result<ReplayReport, SimError> {
    check_capacity(config.capacity)?;
    let policy = CapacityPolicy::Growable {
        initial_capacity: config.capacity,
    };
    let centre = config
        .base_price
        .unwrap_or_else(|| suggest_base_price(&tape));
    let mut book = new_book(policy, centre)?;
    let mut events = Vec::with_capacity(1024);
    let flow = tape.flow();
    let mut source = ClockedSource::new(tape.iter());
    let (mut event_count, mut rejected_commands) = (0, 0);

    let mut timestamps = Vec::new();
    let mut makers = Vec::new();
    let mut takers = Vec::new();
    let mut taker_known = NullBufferBuilder::new(0);
    let mut prices = Vec::new();
    let mut quantities = Vec::new();
    let mut aggressors = Vec::new();
    let mut add_row = |now: u64, maker: u64, taker: Option<u64>, price: Price, qty, aggressor| {
        timestamps.push(now as i64);
        makers.push(maker);
        takers.push(taker.unwrap_or(0));
        taker_known.append(taker.is_some());
        prices.push(price.0);
        quantities.push(qty);
        aggressors.push(aggressor as u8);
    };

    while let Some((now, event)) = source.next()? {
        event_count += event.records();
        match event {
            MarketEvent::Update(update) => {
                events.clear();
                if update.apply(&mut book, flow, &mut events).is_err() {
                    rejected_commands += update.records();
                }
                for event in &events {
                    if let Event::Trade {
                        maker_id,
                        taker_id,
                        price,
                        qty,
                        aggressor_side,
                    } = *event
                    {
                        let taker = Some(taker_id.0);
                        add_row(now, maker_id.0, taker, price, qty.0, aggressor_side);
                    }
                }
            }
            MarketEvent::TradeMark(mark) => {
                let aggressor = mark.maker_side.opposite();
                add_row(
                    now,
                    mark.order_id.0,
                    None,
                    mark.price,
                    mark.qty.0,
                    aggressor,
                );
            }
            MarketEvent::SystemEvent => {}
        }
    }

    let fill_count = timestamps.len() as u64;
    let mut batch = BatchBuilder::default();
    batch.i64("timestamp_ns", timestamps);
    batch.u64("maker_order_id", makers);
    let takers = UInt64Array::new(takers.into(), taker_known.finish());
    batch.push("taker_order_id", true, Arc::new(takers));
    batch.i64("price", prices);
    batch.u64("qty", quantities);
    batch.u8("aggressor_side", aggressors);
    Ok(ReplayReport {
        batch: batch.finish(metadata(&tape.header().meta()))?,
        flow,
        event_count,
        rejected_commands,
        fill_count,
        resting_orders: book.order_count() as u64,
        best_bid: book.best_bid(),
        best_ask: book.best_ask(),
    })
}
