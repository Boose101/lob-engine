//! Microstructure features (RFC 0002 §2.4).

use std::sync::Arc;

use arrow_array::{FixedSizeListArray, Float64Array, RecordBatch};
use arrow_buffer::{NullBuffer, NullBufferBuilder};
use arrow_schema::{DataType, Field};
use lob_core::{CapacityPolicy, L2Level, OrderBook, Price, Qty, Side};
use lob_feed::{TapeFlow, TapeView};

use crate::batch::{metadata, reserved, BatchBuilder};
use crate::engine::{changes_book, is_unchanged_modify};
use crate::error::SimError;
use crate::replay::{new_book, suggest_base_price, DEFAULT_CAPACITY};
use crate::source::{ClockedSource, MarketEvent, Update};

/// Largest number of levels per side.
pub const MAX_DEPTH: usize = 256;
/// Largest number of rows on a time grid. Sampling every event is only limited
/// by the length of the tape.
pub const MAX_GRID_ROWS: usize = 50_000_000;

/// Settings of [`extract_features`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureConfig {
    /// Number of levels K of the order flow and depth imbalances, in
    /// `1..=`[`MAX_DEPTH`].
    pub depth: usize,
    /// 0 for a row after every event that changes the book. Otherwise the
    /// distance of the sampling times, which are its multiples.
    pub sample_interval_ns: u64,
    /// Price around which the book's dense window is centred. `None` picks one
    /// with [`suggest_base_price`]. It affects speed, not results.
    pub base_price: Option<Price>,
    /// Whether to add the order flow imbalances a second time as separate
    /// columns `ofi_l1` to `ofi_lK`.
    pub level_columns: bool,
}

impl Default for FeatureConfig {
    /// Five levels, every event.
    fn default() -> Self {
        Self {
            depth: 5,
            sample_interval_ns: 0,
            base_price: None,
            level_columns: false,
        }
    }
}

/// Result of [`extract_features`].
#[derive(Debug, Clone)]
pub struct FeatureReport {
    /// One row per sample.
    pub batch: Arc<RecordBatch>,
    /// Whether the tape's commands were matched or recorded.
    pub flow: TapeFlow,
    /// Records replayed.
    pub event_count: u64,
    /// Commands the book refused.
    pub rejected_commands: u64,
}

/// A missing bid level is treated as an infinitely low bid for nothing, a
/// missing ask level as an infinitely high ask.
const NO_BID: L2Level = L2Level {
    price: Price(i64::MIN),
    qty: Qty(0),
    order_count: 0,
};
const NO_ASK: L2Level = L2Level {
    price: Price(i64::MAX),
    qty: Qty(0),
    order_count: 0,
};

/// The top K levels of both sides, padded with [`NO_BID`] and [`NO_ASK`].
struct Top {
    bids: Vec<L2Level>,
    asks: Vec<L2Level>,
}

impl Top {
    fn empty(depth: usize) -> Self {
        Self {
            bids: vec![NO_BID; depth],
            asks: vec![NO_ASK; depth],
        }
    }

    #[inline]
    fn read(&mut self, book: &OrderBook) {
        let bids = book.l2_snapshot_into(Side::Bid, &mut self.bids);
        self.bids[bids..].fill(NO_BID);
        let asks = book.l2_snapshot_into(Side::Ask, &mut self.asks);
        self.asks[asks..].fill(NO_ASK);
    }
}

/// Order flow imbalance of one level between two states of the book (Cont,
/// Kukanov and Stoikov): demand that joined the bid minus demand that left it,
/// and the reverse for the ask.
#[inline]
fn order_flow(old: (&L2Level, &L2Level), new: (&L2Level, &L2Level)) -> f64 {
    let ((old_bid, old_ask), (bid, ask)) = (old, new);
    let mut flow = 0.0;
    if bid.price >= old_bid.price {
        flow += bid.qty.0 as f64;
    }
    if bid.price <= old_bid.price {
        flow -= old_bid.qty.0 as f64;
    }
    if ask.price <= old_ask.price {
        flow -= ask.qty.0 as f64;
    }
    if ask.price >= old_ask.price {
        flow += old_ask.qty.0 as f64;
    }
    flow
}

/// `(bid - ask) / (bid + ask)`.
#[inline]
fn imbalance(bid: u128, ask: u128) -> f64 {
    (bid as f64 - ask as f64) / (bid + ask) as f64
}

struct Extractor {
    current: Top,
    previous: Top,
    /// Order flow per level since the last row.
    flow: Vec<f64>,
    interval: u64,
    /// Time of the next row on the grid; `None` before the first event, or
    /// after the end of time.
    next_sample: Option<u64>,
    started: bool,

    timestamp: Vec<i64>,
    bid_px: Vec<i64>,
    bid_qty: Vec<u64>,
    ask_px: Vec<i64>,
    ask_qty: Vec<u64>,
    spread: Vec<i64>,
    midprice: Vec<f64>,
    microprice: Vec<f64>,
    /// Row by row.
    ofi: Vec<f64>,
    imbalance_l1: Vec<f64>,
    imbalance_lk: Vec<f64>,
    has_bid: NullBufferBuilder,
    has_ask: NullBufferBuilder,
    has_both: NullBufferBuilder,
}

impl Extractor {
    fn new(depth: usize, interval: u64, rows: usize) -> Result<Self, SimError> {
        let values = rows.checked_mul(depth).ok_or(SimError::OutOfMemory)?;
        Ok(Self {
            current: Top::empty(depth),
            previous: Top::empty(depth),
            flow: vec![0.0; depth],
            interval,
            next_sample: None,
            started: false,
            timestamp: reserved(rows)?,
            bid_px: reserved(rows)?,
            bid_qty: reserved(rows)?,
            ask_px: reserved(rows)?,
            ask_qty: reserved(rows)?,
            spread: reserved(rows)?,
            midprice: reserved(rows)?,
            microprice: reserved(rows)?,
            ofi: reserved(values)?,
            imbalance_l1: reserved(rows)?,
            imbalance_lk: reserved(rows)?,
            has_bid: NullBufferBuilder::new(rows),
            has_ask: NullBufferBuilder::new(rows),
            has_both: NullBufferBuilder::new(rows),
        })
    }

    /// Time has come to `now`: writes the grid rows before it, which can no
    /// longer change.
    #[inline]
    fn advance(&mut self, now: u64) -> Result<(), SimError> {
        if self.interval == 0 {
            return Ok(());
        }
        if !self.started {
            self.started = true;
            self.next_sample = now.div_ceil(self.interval).checked_mul(self.interval);
        }
        let Some(first) = self.next_sample.filter(|&at| at < now) else {
            return Ok(());
        };
        // Checked before writing, so that a gap in a tape with a fine grid fails
        // at once instead of filling the memory first.
        let missing = (now - first).div_ceil(self.interval);
        if missing > (MAX_GRID_ROWS - self.timestamp.len()) as u64 {
            return Err(SimError::TooManyRows {
                limit: MAX_GRID_ROWS,
            });
        }
        while let Some(at) = self.next_sample.filter(|&at| at < now) {
            self.write_row(at);
            self.next_sample = at.checked_add(self.interval);
        }
        Ok(())
    }

    /// The book changed at `now`.
    #[inline]
    fn update(&mut self, now: u64, book: &OrderBook) {
        std::mem::swap(&mut self.current, &mut self.previous);
        self.current.read(book);
        let old = self.previous.bids.iter().zip(&self.previous.asks);
        let new = self.current.bids.iter().zip(&self.current.asks);
        for ((flow, old), new) in self.flow.iter_mut().zip(old).zip(new) {
            *flow += order_flow(old, new);
        }
        if self.interval == 0 {
            self.write_row(now);
        }
    }

    #[inline]
    fn write_row(&mut self, at: u64) {
        let (bid, ask) = (self.current.bids[0], self.current.asks[0]);
        let (has_bid, has_ask) = (bid.qty.0 > 0, ask.qty.0 > 0);
        let or_invalid = |exists, price: Price| if exists { price } else { Price::INVALID };
        self.timestamp.push(at as i64);
        self.bid_px.push(or_invalid(has_bid, bid.price).0);
        self.bid_qty.push(bid.qty.0);
        self.ask_px.push(or_invalid(has_ask, ask.price).0);
        self.ask_qty.push(ask.qty.0);
        self.has_bid.append(has_bid);
        self.has_ask.append(has_ask);
        self.has_both.append(has_bid && has_ask);
        if has_bid && has_ask {
            let (bid_px, ask_px) = (bid.price.0 as f64, ask.price.0 as f64);
            let (bid_qty, ask_qty) = (bid.qty.0 as f64, ask.qty.0 as f64);
            self.spread.push(ask.price.0.saturating_sub(bid.price.0));
            self.midprice.push(0.5 * (bid_px + ask_px));
            self.microprice
                .push((bid_px * ask_qty + ask_px * bid_qty) / (bid_qty + ask_qty));
            self.ofi.extend_from_slice(&self.flow);
            let total = |levels: &[L2Level]| levels.iter().map(|l| u128::from(l.qty.0)).sum();
            self.imbalance_l1
                .push(imbalance(bid.qty.0.into(), ask.qty.0.into()));
            self.imbalance_lk.push(imbalance(
                total(&self.current.bids),
                total(&self.current.asks),
            ));
        } else {
            self.spread.push(Price::INVALID.0);
            self.midprice.push(f64::NAN);
            self.microprice.push(f64::NAN);
            self.ofi
                .extend(std::iter::repeat_n(f64::NAN, self.flow.len()));
            self.imbalance_l1.push(f64::NAN);
            self.imbalance_lk.push(f64::NAN);
        }
        self.flow.fill(0.0);
    }

    /// `end` is the time of the last event.
    fn finish(
        mut self,
        end: u64,
        level_columns: bool,
        metadata: std::collections::HashMap<String, String>,
    ) -> Result<Arc<RecordBatch>, SimError> {
        if let Some(at) = self.next_sample.filter(|&at| at <= end) {
            self.write_row(at);
        }
        let two_sided = self.has_both.finish();
        let depth = self.flow.len();
        let levels: Vec<Vec<f64>> = if level_columns {
            (0..depth)
                .map(|k| self.ofi.iter().skip(k).step_by(depth).copied().collect())
                .collect()
        } else {
            Vec::new()
        };
        // Nulls are per row, not per value, so that the values stay one plain
        // block of T x K numbers.
        let ofi = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float64, false)),
            depth as i32,
            Arc::new(Float64Array::from(self.ofi)),
            two_sided.clone(),
        )?;

        let mut batch = BatchBuilder::default();
        let derived = |batch: &mut BatchBuilder, name: &str, values: Vec<f64>| {
            let nulls: Option<NullBuffer> = two_sided.clone();
            batch.push(
                name,
                true,
                Arc::new(Float64Array::new(values.into(), nulls)),
            );
        };
        batch.i64("timestamp_ns", self.timestamp);
        batch.ticks("bid_px", self.bid_px, self.has_bid.finish());
        batch.u64("bid_qty", self.bid_qty);
        batch.ticks("ask_px", self.ask_px, self.has_ask.finish());
        batch.u64("ask_qty", self.ask_qty);
        batch.ticks("spread_ticks", self.spread, two_sided.clone());
        derived(&mut batch, "midprice", self.midprice);
        derived(&mut batch, "microprice", self.microprice);
        batch.push("ofi", true, Arc::new(ofi));
        for (k, values) in (1..).zip(levels) {
            derived(&mut batch, &format!("ofi_l{k}"), values);
        }
        derived(&mut batch, "imbalance_l1", self.imbalance_l1);
        derived(&mut batch, "imbalance_lk", self.imbalance_lk);
        batch.finish(metadata)
    }
}

/// Replays a tape and samples features of the book.
///
/// | Column | Type | Meaning |
/// |---|---|---|
/// | `timestamp_ns` | `i64` | time of the event or grid point |
/// | `bid_px`, `ask_px` | `i64` | best prices in ticks |
/// | `bid_qty`, `ask_qty` | `u64` | quantities there, 0 if there is no price |
/// | `spread_ticks` | `i64` | `ask_px - bid_px`; 0 if locked, negative if crossed |
/// | `midprice` | `f64` | `(bid_px + ask_px) / 2` |
/// | `microprice` | `f64` | `(bid_px * ask_qty + ask_px * bid_qty) / (bid_qty + ask_qty)` |
/// | `ofi` | `[f64; K]` | order flow imbalance per level since the previous row |
/// | `imbalance_l1` | `f64` | `(bid_qty - ask_qty) / (bid_qty + ask_qty)` |
/// | `imbalance_lk` | `f64` | the same for the sums over K levels |
///
/// A price is null where its side is empty; the value behind the null is
/// [`Price::INVALID`]. In rows where either side is empty, the spread is null
/// too, and so are all `f64` columns, `ofi` as a whole; the values behind those
/// nulls are NaN.
///
/// On a tape of venue deltas the book is recorded as reported, without matching,
/// and can be locked or crossed for a while. Such rows are kept, and all formulas
/// apply unchanged; filter on `spread_ticks > 0` to leave them out. An order and
/// its replacement ([`TapeEvent::Replaced`](lob_feed::TapeEvent::Replaced)) are a
/// single change, with one row and one contribution to the order flow.
///
/// Order flow is measured level by level, not price by price. It adds up over
/// all events between two rows. A level that does not exist counts as a price
/// beyond all others with quantity 0, so orders appearing on or vanishing from
/// an empty level count in full.
///
/// A row on the time grid shows the book after all events up to and including
/// its time. The grid covers the time from the first event to the last. Events
/// that are refused or have no effect on the book do not produce rows when
/// sampling every event.
///
/// # Errors
/// [`SimError::InvalidConfig`], [`SimError::TooManyRows`],
/// [`SimError::OutOfMemory`] or the first problem with the tape's records.
pub fn extract_features(
    tape: TapeView<'_>,
    config: &FeatureConfig,
) -> Result<FeatureReport, SimError> {
    if !(1..=MAX_DEPTH).contains(&config.depth) {
        return Err(SimError::InvalidConfig("depth must be in 1..=256"));
    }
    let policy = CapacityPolicy::Growable {
        initial_capacity: DEFAULT_CAPACITY,
    };
    let centre = config
        .base_price
        .unwrap_or_else(|| suggest_base_price(&tape));
    let mut book = new_book(policy, centre)?;
    let rows = if config.sample_interval_ns == 0 {
        tape.len()
    } else {
        0
    };
    let mut extractor = Extractor::new(config.depth, config.sample_interval_ns, rows)?;
    let mut events = Vec::with_capacity(1024);
    let flow = tape.flow();
    let mut source = ClockedSource::new(tape.iter());
    let (mut event_count, mut rejected_commands, mut end) = (0, 0, 0);
    while let Some((now, event)) = source.next()? {
        event_count += event.records();
        end = now;
        extractor.advance(now)?;
        let MarketEvent::Update(update) = event else {
            continue;
        };
        if !apply(
            &mut book,
            flow,
            &update,
            &mut events,
            &mut rejected_commands,
        ) {
            continue;
        }
        extractor.update(now, &book);
    }
    Ok(FeatureReport {
        batch: extractor.finish(end, config.level_columns, metadata(&tape.header().meta()))?,
        flow,
        event_count,
        rejected_commands,
    })
}

/// Applies an update and returns whether the book changed.
#[inline]
fn apply(
    book: &mut OrderBook,
    flow: TapeFlow,
    update: &Update,
    events: &mut Vec<lob_core::Event>,
    rejected: &mut u64,
) -> bool {
    let unchanged = is_unchanged_modify(book, update);
    events.clear();
    if update.apply(book, flow, events).is_err() {
        *rejected += update.records();
        return false;
    }
    changes_book(events, unchanged)
}

#[cfg(test)]
mod tests;
