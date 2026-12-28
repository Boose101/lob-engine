//! Argument conversion.

use std::fmt::Display;

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Extracts an integer argument that will be checked against its range later.
///
/// Extracting `u64` and the like directly would raise `OverflowError` for a
/// negative argument; the API promises `ValueError`. For use as `from_py_with`.
pub(crate) fn int(value: &Bound<'_, PyAny>) -> PyResult<i128> {
    value.extract().map_err(|error| {
        if error.is_instance_of::<PyOverflowError>(value.py()) {
            PyValueError::new_err("integer argument is out of range")
        } else {
            error
        }
    })
}

/// Like [`int`], but accepts `None`.
pub(crate) fn optional_int(value: &Bound<'_, PyAny>) -> PyResult<Option<i128>> {
    if value.is_none() {
        Ok(None)
    } else {
        int(value).map(Some)
    }
}

/// Range checks for integer arguments.
pub(crate) trait Narrow {
    /// Converts to `T`, blaming `name` if the value does not fit.
    fn to<T: TryFrom<i128>>(self, name: &str) -> PyResult<T>;

    /// Converts to `T`, which must be in `min..=max`.
    fn within<T>(self, name: &str, min: T, max: T) -> PyResult<T>
    where
        T: TryFrom<i128> + PartialOrd + Display;
}

impl Narrow for i128 {
    fn to<T: TryFrom<i128>>(self, name: &str) -> PyResult<T> {
        T::try_from(self)
            .map_err(|_| PyValueError::new_err(format!("{name} is out of range: {self}")))
    }

    fn within<T>(self, name: &str, min: T, max: T) -> PyResult<T>
    where
        T: TryFrom<i128> + PartialOrd + Display,
    {
        T::try_from(self)
            .ok()
            .filter(|value| (&min..=&max).contains(&value))
            .ok_or_else(|| {
                PyValueError::new_err(format!("{name} must be in {min}..={max}, got {self}"))
            })
    }
}

/// Reads optional entries of a dict and refuses all others.
pub(crate) struct Params<'a, 'py> {
    dict: Option<&'a Bound<'py, PyDict>>,
    known: &'static [&'static str],
}

impl<'a, 'py> Params<'a, 'py> {
    /// Checks that `dict` has no keys but the `known` ones.
    pub(crate) fn new(
        dict: Option<&'a Bound<'py, PyDict>>,
        strategy: &str,
        known: &'static [&'static str],
    ) -> PyResult<Self> {
        for key in dict.into_iter().flat_map(|dict| dict.keys()) {
            let is_known = key
                .extract::<String>()
                .is_ok_and(|key| known.contains(&key.as_str()));
            if !is_known {
                return Err(PyValueError::new_err(format!(
                    "unknown parameter {} for strategy '{strategy}'; expected one of {known:?}",
                    key.repr()?
                )));
            }
        }
        Ok(Self { dict, known })
    }

    /// The value of `key`, if present.
    fn get(&self, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        debug_assert!(self.known.contains(&key));
        Ok(self.dict.map(|d| d.get_item(key)).transpose()?.flatten())
    }

    /// Overwrites `target` with the integer `key`, if present.
    pub(crate) fn int<T: TryFrom<i128>>(&self, key: &str, target: &mut T) -> PyResult<()> {
        if let Some(value) = self.get(key)? {
            *target = int(&value)?.to(key)?;
        }
        Ok(())
    }

    /// Overwrites `target` with the truth value `key`, if present.
    pub(crate) fn bool(&self, key: &str, target: &mut bool) -> PyResult<()> {
        if let Some(value) = self.get(key)? {
            *target = value.extract()?;
        }
        Ok(())
    }
}
