//! Arrow output shared by the entry points.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, UInt64Array, UInt8Array};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, FieldRef, Schema};
use lob_core::{OrderId, Price, RejectReason, Side};
use lob_feed::TapeMeta;

use crate::error::SimError;
use crate::queue::Liquidity;

/// Schema metadata key: size of one tick in 10⁻⁹ of the currency, or 0 if the
/// tape does not say.
pub const SCHEMA_TICK_SIZE_NANOS: &str = "tick_size_nanos";
/// Schema metadata key: size of one tick as a decimal number. Absent if the
/// tape does not say.
pub const SCHEMA_TICK_SIZE: &str = "tick_size";

/// Codes of the `kind` column of a backtest's event log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EventKind {
    /// The exchange accepted an order.
    Accepted = 0,
    /// An order traded.
    Fill = 1,
    /// An order, or its unfilled remainder, was canceled.
    Canceled = 2,
    /// An order or a cancel was refused.
    Rejected = 3,
}

/// Value of the `side` column where the side is unknown (and null).
const NO_SIDE: u8 = u8::MAX;

/// Code of the `reject_reason` column; 0 means there is none.
fn reason_code(reason: RejectReason) -> u8 {
    match reason {
        RejectReason::InvalidOrderId => 1,
        RejectReason::DuplicateOrderId => 2,
        RejectReason::InvalidPrice => 3,
        RejectReason::InvalidQty => 4,
        RejectReason::OrderNotFound => 5,
        RejectReason::BookFull => 6,
        RejectReason::PostOnlyWouldCross => 7,
        RejectReason::FokInsufficientLiquidity => 8,
    }
}

/// `nanos` as a decimal number of units, without trailing zeros.
fn decimal(nanos: u64) -> String {
    let (whole, fraction) = (nanos / 1_000_000_000, nanos % 1_000_000_000);
    if fraction == 0 {
        return whole.to_string();
    }
    let digits = format!("{fraction:09}");
    format!("{whole}.{}", digits.trim_end_matches('0'))
}

/// Metadata describing the tape.
pub(crate) fn metadata(meta: &TapeMeta) -> HashMap<String, String> {
    let mut out = HashMap::from([(
        SCHEMA_TICK_SIZE_NANOS.to_owned(),
        meta.tick_size_nanos.to_string(),
    )]);
    if meta.tick_size_nanos > 0 {
        out.insert(SCHEMA_TICK_SIZE.to_owned(), decimal(meta.tick_size_nanos));
    }
    let symbol = meta.symbol.to_string();
    if !symbol.is_empty() {
        out.insert("symbol".to_owned(), symbol);
    }
    out
}

/// An empty vector with room for `len` elements.
pub(crate) fn reserved<T>(len: usize) -> Result<Vec<T>, SimError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| SimError::OutOfMemory)?;
    Ok(out)
}

/// Assembles a record batch column by column.
#[derive(Default)]
pub(crate) struct BatchBuilder {
    fields: Vec<FieldRef>,
    columns: Vec<ArrayRef>,
}

impl BatchBuilder {
    pub(crate) fn push(&mut self, name: &str, nullable: bool, column: ArrayRef) {
        let field = Field::new(name, column.data_type().clone(), nullable);
        debug_assert!(!matches!(column.data_type(), DataType::Null));
        self.fields.push(Arc::new(field));
        self.columns.push(column);
    }

    pub(crate) fn i64(&mut self, name: &str, values: Vec<i64>) {
        self.push(name, false, Arc::new(Int64Array::from(values)));
    }

    pub(crate) fn u64(&mut self, name: &str, values: Vec<u64>) {
        self.push(name, false, Arc::new(UInt64Array::from(values)));
    }

    pub(crate) fn u8(&mut self, name: &str, values: Vec<u8>) {
        self.push(name, false, Arc::new(UInt8Array::from(values)));
    }

    /// A column of ticks that holds [`Price::INVALID`] wherever it is null.
    pub(crate) fn ticks(&mut self, name: &str, values: Vec<i64>, nulls: Option<NullBuffer>) {
        self.push(name, true, Arc::new(Int64Array::new(values.into(), nulls)));
    }

    pub(crate) fn finish(
        self,
        metadata: HashMap<String, String>,
    ) -> Result<Arc<RecordBatch>, SimError> {
        let schema = Schema::new_with_metadata(self.fields, metadata);
        Ok(Arc::new(RecordBatch::try_new(
            Arc::new(schema),
            self.columns,
        )?))
    }
}

/// One line of a backtest's event log.
pub(crate) struct LogEntry {
    pub(crate) timestamp: u64,
    pub(crate) submitted: u64,
    pub(crate) kind: EventKind,
    pub(crate) order_id: OrderId,
    /// `None` if the message named an order the exchange does not know.
    pub(crate) order: Option<(Side, Price)>,
    pub(crate) qty: u64,
    pub(crate) liquidity: Option<Liquidity>,
    pub(crate) reason: Option<RejectReason>,
    pub(crate) position: i64,
    pub(crate) cash: i64,
}

/// Everything that happened to the strategy's orders, by column.
pub(crate) struct EventLog {
    timestamp: Vec<i64>,
    submitted: Vec<i64>,
    kind: Vec<u8>,
    order_id: Vec<u64>,
    side: Vec<u8>,
    price: Vec<i64>,
    /// Whether `side` and `price` are valid. Not a `NullBufferBuilder`, which
    /// would allocate at the first null.
    order_known: Vec<bool>,
    qty: Vec<u64>,
    liquidity: Vec<u8>,
    reason: Vec<u8>,
    position: Vec<i64>,
    cash: Vec<i64>,
}

impl EventLog {
    /// With room for `capacity` entries before anything is reallocated.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            timestamp: Vec::with_capacity(capacity),
            submitted: Vec::with_capacity(capacity),
            kind: Vec::with_capacity(capacity),
            order_id: Vec::with_capacity(capacity),
            side: Vec::with_capacity(capacity),
            price: Vec::with_capacity(capacity),
            order_known: Vec::with_capacity(capacity),
            qty: Vec::with_capacity(capacity),
            liquidity: Vec::with_capacity(capacity),
            reason: Vec::with_capacity(capacity),
            position: Vec::with_capacity(capacity),
            cash: Vec::with_capacity(capacity),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.kind.len()
    }

    /// Timestamps must fit in an `i64`, which the simulation clock guarantees.
    pub(crate) fn push(&mut self, entry: &LogEntry) {
        self.timestamp.push(entry.timestamp as i64);
        self.submitted.push(entry.submitted as i64);
        self.kind.push(entry.kind as u8);
        self.order_id.push(entry.order_id.0);
        let (side, price) = entry
            .order
            .map_or((NO_SIDE, Price::INVALID), |(side, price)| {
                (side as u8, price)
            });
        self.side.push(side);
        self.price.push(price.0);
        self.order_known.push(entry.order.is_some());
        self.qty.push(entry.qty);
        self.liquidity.push(entry.liquidity.map_or(0, |l| l as u8));
        self.reason.push(entry.reason.map_or(0, reason_code));
        self.position.push(entry.position);
        self.cash.push(entry.cash);
    }

    pub(crate) fn into_batch(
        self,
        metadata: HashMap<String, String>,
    ) -> Result<Arc<RecordBatch>, SimError> {
        let known = Some(NullBuffer::from(self.order_known)).filter(|n| n.null_count() > 0);
        let mut batch = BatchBuilder::default();
        batch.i64("timestamp_ns", self.timestamp);
        batch.i64("submitted_ns", self.submitted);
        batch.u8("kind", self.kind);
        batch.u64("order_id", self.order_id);
        let side = UInt8Array::new(self.side.into(), known.clone());
        batch.push("side", true, Arc::new(side));
        batch.ticks("price", self.price, known);
        batch.u64("qty", self.qty);
        batch.u8("liquidity", self.liquidity);
        batch.u8("reject_reason", self.reason);
        batch.i64("position", self.position);
        batch.i64("cash_ticks", self.cash);
        batch.finish(metadata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals() {
        for (nanos, expected) in [
            (10_000_000, "0.01"),
            (100_000, "0.0001"),
            (1_000_000_000, "1"),
            (2_500_000_000, "2.5"),
            (1, "0.000000001"),
        ] {
            assert_eq!(decimal(nanos), expected);
        }
    }
}
