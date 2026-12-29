//! The exception hierarchy and the mapping of Rust errors onto it.

use std::io::ErrorKind;

use lob_feed::{ConvertError, SyntheticConfigError, TapeError};
use lob_sim::SimError;
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyMemoryError, PyValueError};
use pyo3::prelude::*;

create_exception!(
    lob_engine._core,
    LobEngineError,
    PyException,
    "Base class of the errors specific to lob_engine."
);
create_exception!(
    lob_engine._core,
    FeedParseError,
    LobEngineError,
    "The input of a conversion is not valid ITCH 5.0, or not about one security."
);
create_exception!(
    lob_engine._core,
    TapeFormatError,
    LobEngineError,
    "A file is not a valid .lob tape."
);
create_exception!(
    lob_engine._core,
    SimulationError,
    LobEngineError,
    "A replay, feature extraction or backtest could not be completed."
);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("LobEngineError", py.get_type::<LobEngineError>())?;
    m.add("FeedParseError", py.get_type::<FeedParseError>())?;
    m.add("TapeFormatError", py.get_type::<TapeFormatError>())?;
    m.add("SimulationError", py.get_type::<SimulationError>())
}

/// Error of a batch job, still without Python, so that it can leave a section
/// that runs without the GIL.
pub(crate) enum JobError {
    Tape(TapeError),
    Convert(ConvertError),
    Synthetic(SyntheticConfigError),
    Sim(SimError),
}

impl From<TapeError> for JobError {
    fn from(error: TapeError) -> Self {
        Self::Tape(error)
    }
}

impl From<std::io::Error> for JobError {
    fn from(error: std::io::Error) -> Self {
        Self::Tape(TapeError::Io(error))
    }
}

impl From<ConvertError> for JobError {
    fn from(error: ConvertError) -> Self {
        Self::Convert(error)
    }
}

impl From<SyntheticConfigError> for JobError {
    fn from(error: SyntheticConfigError) -> Self {
        Self::Synthetic(error)
    }
}

impl From<SimError> for JobError {
    fn from(error: SimError) -> Self {
        Self::Sim(error)
    }
}

fn tape_error(error: TapeError) -> PyErr {
    match error {
        TapeError::Io(error) if error.kind() == ErrorKind::OutOfMemory => {
            PyMemoryError::new_err("not enough memory for the input file")
        }
        // Becomes FileNotFoundError, PermissionError and so on.
        TapeError::Io(error) => error.into(),
        error => TapeFormatError::new_err(error.to_string()),
    }
}

impl From<JobError> for PyErr {
    fn from(error: JobError) -> Self {
        match error {
            JobError::Tape(error) | JobError::Convert(ConvertError::Tape(error)) => {
                tape_error(error)
            }
            JobError::Convert(ConvertError::Config(error)) => {
                PyValueError::new_err(error.to_string())
            }
            JobError::Convert(
                error @ (ConvertError::Parse { .. } | ConvertError::SymbolNotFound(_)),
            ) => FeedParseError::new_err(error.to_string()),
            JobError::Synthetic(error) => PyValueError::new_err(error.to_string()),
            JobError::Sim(error) => match error {
                SimError::Tape { .. } => TapeFormatError::new_err(error.to_string()),
                SimError::InvalidConfig(_) | SimError::Capacity(_) => {
                    PyValueError::new_err(error.to_string())
                }
                SimError::OutOfMemory => PyMemoryError::new_err(error.to_string()),
                _ => SimulationError::new_err(error.to_string()),
            },
        }
    }
}
