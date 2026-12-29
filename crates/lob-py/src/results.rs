//! Result objects and the zero-copy views of their tables.
//!
//! Every table is one immutable [`RecordBatch`] behind an [`Arc`]. Arrow
//! consumers and NumPy arrays get pointers into it, each keeping it alive on its
//! own, so they may outlive the result object.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{ArrowPrimitiveType, Float64Type, Int64Type, UInt64Type, UInt8Type};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float64Array, Int64Array, RecordBatch, StructArray,
    UInt64Array,
};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use lob_feed::TapeFlow;
use lob_sim::{BacktestReport, BacktestSummary, FeatureReport, ReplayReport};
use numpy::ndarray::{ArrayView, Dimension, IntoDimension};
use numpy::{Element, PyArray, PyArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyTuple};
use pyo3_arrow::ffi::{to_array_pycapsules, to_stream_pycapsule, ArrayIterator};

use crate::errors::SimulationError;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ParseStats>()?;
    m.add_class::<ReplayResult>()?;
    m.add_class::<FeatureResult>()?;
    m.add_class::<BacktestResult>()
}

/// The table of a result.
struct Table(Arc<RecordBatch>);

impl Table {
    /// The batch as a struct array, sharing its buffers, and its field, which
    /// carries the schema's metadata.
    fn export(&self) -> (Arc<Field>, ArrayRef) {
        let schema = self.0.schema();
        let field = Field::new_struct("", schema.fields().clone(), false)
            .with_metadata(schema.metadata().clone());
        let array = StructArray::from(self.0.as_ref().clone());
        (Arc::new(field), Arc::new(array))
    }

    fn arrow_c_array<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let (field, array) = self.export();
        Ok(to_array_pycapsules(py, field, &array, requested_schema)?)
    }

    fn arrow_c_stream<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let (field, array) = self.export();
        let reader = ArrayIterator::new(std::iter::once(Ok(array)), field);
        Ok(to_stream_pycapsule(py, Box::new(reader), requested_schema)?)
    }

    fn as_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        // All arrays share one capsule, which holds one reference to the batch.
        let owner = PyCapsule::new(py, Arc::clone(&self.0), None)?.into_any();
        let out = PyDict::new(py);
        for (field, column) in self.0.schema().fields().iter().zip(self.0.columns()) {
            out.set_item(field.name(), numpy_view(column, &owner)?)?;
        }
        Ok(out)
    }

    /// `pyarrow.table(result)` and the like.
    fn convert<'py>(
        result: Bound<'py, PyAny>,
        module: &str,
        function: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let module = result.py().import(module)?;
        module.call_method1(function, (result,))
    }
}

/// A read-only NumPy array over the values of `column`, which must belong to the
/// batch that `owner` keeps alive.
fn numpy_view<'py>(column: &ArrayRef, owner: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    match column.data_type() {
        DataType::Int64 => primitive_view::<Int64Type>(column, owner),
        DataType::UInt64 => primitive_view::<UInt64Type>(column, owner),
        DataType::UInt8 => primitive_view::<UInt8Type>(column, owner),
        DataType::Float64 => primitive_view::<Float64Type>(column, owner),
        DataType::FixedSizeList(item, width) if *item.data_type() == DataType::Float64 => {
            // Nulls of the list are not visible here, only the NaNs behind them.
            let list = column.as_fixed_size_list();
            let values = list.values().as_primitive::<Float64Type>().values();
            view(values, (list.len(), *width as usize), owner)
        }
        other => Err(PyTypeError::new_err(format!(
            "no NumPy view for columns of type {other}"
        ))),
    }
}

fn primitive_view<'py, T>(
    column: &ArrayRef,
    owner: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>>
where
    T: ArrowPrimitiveType,
    T::Native: Element,
{
    let values = column.as_primitive::<T>().values();
    view(values, values.len(), owner)
}

/// `values` must live in the batch that `owner` keeps alive.
fn view<'py, T: Element, D: Dimension>(
    values: &[T],
    shape: impl IntoDimension<Dim = D>,
    owner: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let values = ArrayView::from_shape(shape.into_dimension(), values)
        .map_err(|error| SimulationError::new_err(error.to_string()))?;
    // SAFETY: `values` borrows from an Arrow buffer of the batch. `owner`, which
    // becomes the array's base object, holds an `Arc` of that batch, and nothing
    // ever reallocates or mutates a batch's buffers.
    let array = unsafe { PyArray::borrow_from_array(&values, owner.clone()) };
    // Other views share this memory, so Python must not write to it. NumPy does
    // not allow the flag to be set again, because a capsule is not a writable
    // buffer.
    let array = array.try_readwrite()?.make_nonwriteable();
    Ok(array.as_any().clone())
}

/// The name of a flow in Python.
fn flow_name(flow: TapeFlow) -> &'static str {
    match flow {
        TapeFlow::Orders => "orders",
        TapeFlow::VenueDeltas => "venue_deltas",
    }
}

/// The methods all results have in common. PyO3 allows a single `#[pymethods]`
/// block per class, so the class's own methods are passed in.
macro_rules! result_methods {
    ($class:ident { $($own:tt)* }) => {
        #[pymethods]
        impl $class {
            $($own)*

            /// What the commands on the tape were: "orders", which have been
            /// matched, or "venue_deltas", which have been recorded as they are.
            #[getter]
            fn flow(&self) -> &'static str {
                flow_name(self.flow)
            }

            /// Number of rows of the table.
            fn __len__(&self) -> usize {
                self.table.0.num_rows()
            }

            /// Export the table as a pair of Arrow C schema and array capsules.
            #[pyo3(signature = (requested_schema=None))]
            fn __arrow_c_array__<'py>(
                &self,
                py: Python<'py>,
                requested_schema: Option<Bound<'py, PyCapsule>>,
            ) -> PyResult<Bound<'py, PyTuple>> {
                self.table.arrow_c_array(py, requested_schema)
            }

            /// Export the table as an Arrow C stream capsule with one batch.
            #[pyo3(signature = (requested_schema=None))]
            fn __arrow_c_stream__<'py>(
                &self,
                py: Python<'py>,
                requested_schema: Option<Bound<'py, PyCapsule>>,
            ) -> PyResult<Bound<'py, PyCapsule>> {
                self.table.arrow_c_stream(py, requested_schema)
            }

            /// Return the columns as read-only NumPy arrays, without copying.
            ///
            /// The arrays keep the memory alive on their own. NumPy knows no
            /// nulls: null prices and spreads read as PRICE_INVALID, null floats
            /// as NaN. A list column is one array of shape (rows, width).
            fn as_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                self.table.as_numpy(py)
            }

            /// Return the table as a pyarrow.Table, without copying.
            fn to_pyarrow<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
                Table::convert(slf.into_any(), "pyarrow", "table")
            }

            /// Return the table as a polars.DataFrame, without copying.
            ///
            /// polars.from_arrow would return a Series of structs instead.
            fn to_polars<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
                Table::convert(slf.into_any(), "polars", "DataFrame")
            }
        }
    };
}

/// Executions of a replayed tape, and the state of the book at its end.
#[pyclass(frozen, module = "lob_engine._core")]
pub(crate) struct ReplayResult {
    table: Table,
    flow: TapeFlow,
    report: ReplayReport,
    elapsed_ns: u64,
}

impl ReplayResult {
    pub(crate) fn new(report: ReplayReport, elapsed_ns: u64) -> Self {
        Self {
            table: Table(Arc::clone(&report.batch)),
            flow: report.flow,
            report,
            elapsed_ns,
        }
    }
}

result_methods!(ReplayResult {
    /// Number of tape events replayed.
    #[getter]
    fn event_count(&self) -> u64 {
        self.report.event_count
    }

    /// Number of executions, which is also the number of rows.
    #[getter]
    fn fill_count(&self) -> u64 {
        self.report.fill_count
    }

    /// Number of commands on the tape that the book refused.
    #[getter]
    fn rejected_commands(&self) -> u64 {
        self.report.rejected_commands
    }

    /// Number of orders resting at the end.
    #[getter]
    fn resting_orders(&self) -> u64 {
        self.report.resting_orders
    }

    /// Best bid at the end in ticks, or None.
    #[getter]
    fn best_bid(&self) -> Option<i64> {
        self.report.best_bid.map(|price| price.0)
    }

    /// Best ask at the end in ticks, or None.
    #[getter]
    fn best_ask(&self) -> Option<i64> {
        self.report.best_ask.map(|price| price.0)
    }

    /// Wall-clock time of the native run in nanoseconds.
    #[getter]
    fn elapsed_ns(&self) -> u64 {
        self.elapsed_ns
    }

    fn __repr__(&self) -> String {
        format!(
            "ReplayResult(event_count={}, fill_count={}, resting_orders={})",
            self.report.event_count, self.report.fill_count, self.report.resting_orders
        )
    }
});

/// Microstructure features sampled from a replayed tape.
#[pyclass(frozen, module = "lob_engine._core")]
pub(crate) struct FeatureResult {
    table: Table,
    flow: TapeFlow,
    event_count: u64,
    rejected_commands: u64,
    elapsed_ns: u64,
}

impl FeatureResult {
    pub(crate) fn new(report: FeatureReport, elapsed_ns: u64) -> Self {
        Self {
            table: Table(report.batch),
            flow: report.flow,
            event_count: report.event_count,
            rejected_commands: report.rejected_commands,
            elapsed_ns,
        }
    }

    /// See `_bench_make_result`.
    pub(crate) fn made_up(rows: usize) -> Result<Self, ArrowError> {
        const DEPTH: usize = 5;
        let floats = |n: usize| Float64Array::from_iter_values((0..n).map(|i| i as f64));
        let item = Arc::new(Field::new("item", DataType::Float64, false));
        let ofi =
            FixedSizeListArray::try_new(item, DEPTH as i32, Arc::new(floats(rows * DEPTH)), None)?;
        let columns: Vec<(&str, ArrayRef)> = ["timestamp_ns", "bid_px", "ask_px", "spread_ticks"]
            .into_iter()
            .map(|name| {
                let values = Int64Array::from_iter_values(0..rows as i64);
                (name, Arc::new(values) as ArrayRef)
            })
            .chain(["bid_qty", "ask_qty"].into_iter().map(|name| {
                let values = UInt64Array::from_iter_values(0..rows as u64);
                (name, Arc::new(values) as ArrayRef)
            }))
            .chain(
                ["midprice", "microprice", "imbalance_l1", "imbalance_lk"]
                    .into_iter()
                    .map(|name| (name, Arc::new(floats(rows)) as ArrayRef)),
            )
            .chain([("ofi", Arc::new(ofi) as ArrayRef)])
            .collect();
        let fields: Vec<Field> = columns
            .iter()
            .map(|(name, column)| Field::new(*name, column.data_type().clone(), false))
            .collect();
        let columns = columns.into_iter().map(|(_, column)| column).collect();
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?;
        Ok(Self {
            table: Table(Arc::new(batch)),
            flow: TapeFlow::Orders,
            event_count: rows as u64,
            rejected_commands: 0,
            elapsed_ns: 0,
        })
    }
}

result_methods!(FeatureResult {
    /// Number of tape events replayed.
    #[getter]
    fn event_count(&self) -> u64 {
        self.event_count
    }

    /// Number of commands on the tape that the book refused.
    #[getter]
    fn rejected_commands(&self) -> u64 {
        self.rejected_commands
    }

    /// Wall-clock time of the native run in nanoseconds.
    #[getter]
    fn elapsed_ns(&self) -> u64 {
        self.elapsed_ns
    }

    fn __repr__(&self) -> String {
        format!(
            "FeatureResult(rows={}, event_count={})",
            self.table.0.num_rows(),
            self.event_count
        )
    }
});

/// Log of a strategy's orders, and how it fared.
#[pyclass(frozen, module = "lob_engine._core")]
pub(crate) struct BacktestResult {
    table: Table,
    flow: TapeFlow,
    summary: BacktestSummary,
    elapsed_ns: u64,
}

impl BacktestResult {
    pub(crate) fn new(report: BacktestReport, elapsed_ns: u64) -> Self {
        Self {
            table: Table(report.batch),
            flow: report.flow,
            summary: report.summary,
            elapsed_ns,
        }
    }
}

result_methods!(BacktestResult {
    /// Number of tape events replayed.
    #[getter]
    fn event_count(&self) -> u64 {
        self.summary.event_count
    }

    /// Number of commands on the tape that the book refused.
    #[getter]
    fn rejected_commands(&self) -> u64 {
        self.summary.rejected_commands
    }

    /// Number of strategy orders that reached the exchange.
    #[getter]
    fn order_count(&self) -> u64 {
        self.summary.order_count
    }

    /// Number of executions of strategy orders.
    #[getter]
    fn fill_count(&self) -> u64 {
        self.summary.fill_count
    }

    /// Number of strategy orders and cancels that were refused.
    #[getter]
    fn reject_count(&self) -> u64 {
        self.summary.reject_count
    }

    /// Position at the end.
    #[getter]
    fn final_position(&self) -> i64 {
        self.summary.final_position
    }

    /// Cash at the end, in ticks times quantity.
    #[getter]
    fn final_cash_ticks(&self) -> i64 {
        self.summary.final_cash_ticks
    }

    /// Cash plus the position at the last midprice, in ticks times quantity.
    #[getter]
    fn final_pnl_ticks(&self) -> f64 {
        self.summary.final_pnl_ticks
    }

    /// Largest drop of the PnL below its running maximum, which starts at 0.
    #[getter]
    fn max_drawdown_ticks(&self) -> f64 {
        self.summary.max_drawdown_ticks
    }

    /// Wall-clock time of the native run in nanoseconds.
    #[getter]
    fn elapsed_ns(&self) -> u64 {
        self.elapsed_ns
    }

    fn __repr__(&self) -> String {
        format!(
            "BacktestResult(event_count={}, fill_count={}, final_pnl_ticks={:?}, \
             max_drawdown_ticks={:?})",
            self.summary.event_count,
            self.summary.fill_count,
            self.summary.final_pnl_ticks,
            self.summary.max_drawdown_ticks
        )
    }
});

/// Counters of an ITCH conversion.
#[pyclass(frozen, module = "lob_engine._core")]
pub(crate) struct ParseStats(pub(crate) lob_feed::ParseStats);

#[pymethods]
impl ParseStats {
    /// Messages read.
    #[getter]
    fn messages(&self) -> u64 {
        self.0.messages
    }

    /// Valid messages of a type that does not affect the book.
    #[getter]
    fn skipped(&self) -> u64 {
        self.0.skipped
    }

    /// Order messages for a security that was not selected.
    #[getter]
    fn filtered(&self) -> u64 {
        self.0.filtered
    }

    /// Messages about an order that was not live.
    #[getter]
    fn unknown_order_ref(&self) -> u64 {
        self.0.unknown_order_ref
    }

    /// Stock Directory messages that selected a security; 0 if the ticker was
    /// not found.
    #[getter]
    fn directory_matches(&self) -> u64 {
        self.0.directory_matches
    }

    /// Book commands written.
    #[getter]
    fn commands(&self) -> u64 {
        self.0.commands
    }

    /// Trade marks written.
    #[getter]
    fn trade_marks(&self) -> u64 {
        self.0.trade_marks
    }

    /// System events written.
    #[getter]
    fn system_events(&self) -> u64 {
        self.0.system_events
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}
