//! Errors of a whole run.

use std::fmt;

use lob_core::CapacityError;
use lob_feed::TapeError;

/// Why a replay, feature extraction or backtest failed.
///
/// Refused orders are not errors: they are counted, or logged as events.
#[derive(Debug)]
#[non_exhaustive]
pub enum SimError {
    /// A tape record is invalid.
    Tape {
        /// Index of the record.
        index: u64,
        /// What is wrong with it.
        error: TapeError,
    },
    /// The book cannot be created with the requested capacity.
    Capacity(CapacityError),
    /// A setting is out of range.
    InvalidConfig(&'static str),
    /// A timestamp does not fit in the signed 64-bit output column.
    TimestampOutOfRange(u64),
    /// Position, cash or a quantity left the signed 64-bit range.
    Overflow,
    /// The sampling grid is too fine for the time the tape spans.
    TooManyRows {
        /// The largest accepted number of rows.
        limit: usize,
    },
    /// There is not enough memory for the output.
    OutOfMemory,
    /// The output columns do not form a record batch.
    Arrow(arrow_schema::ArrowError),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tape { index, error } => write!(f, "tape record {index}: {error}"),
            Self::Capacity(error) => error.fmt(f),
            Self::InvalidConfig(what) => f.write_str(what),
            Self::TimestampOutOfRange(ts) => write!(f, "timestamp {ts} does not fit in 63 bits"),
            Self::Overflow => f.write_str("position, cash or quantity does not fit in 64 bits"),
            Self::TooManyRows { limit } => write!(
                f,
                "sample interval yields more than {limit} rows for this tape"
            ),
            Self::OutOfMemory => f.write_str("not enough memory for the output"),
            Self::Arrow(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SimError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tape { error, .. } => Some(error),
            Self::Capacity(error) => Some(error),
            Self::Arrow(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CapacityError> for SimError {
    fn from(error: CapacityError) -> Self {
        Self::Capacity(error)
    }
}

impl From<arrow_schema::ArrowError> for SimError {
    fn from(error: arrow_schema::ArrowError) -> Self {
        Self::Arrow(error)
    }
}
