//! Python bindings, compiled to the `lob_engine._core` extension module.
//!
//! Only version metadata is exposed for now. Keep `python/lob_engine/_core.pyi`
//! in sync with the functions registered here.
//!
//! The bindings are compiled only when the optional `pyo3` dependency is on,
//! which the `extension-module` feature does. Default builds are plain Rust, so
//! `cargo test --workspace` links on machines without libpython.

#[cfg(feature = "pyo3")]
use pyo3::prelude::*;

/// Returns the version of the compiled engine.
#[cfg_attr(feature = "pyo3", pyfunction)]
#[must_use]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Native core of the `lob_engine` package.
#[cfg(feature = "pyo3")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", version())?;
    m.add_function(wrap_pyfunction!(version, m)?)
}

#[cfg(test)]
mod tests {
    // Calls the plain Rust function, so no Python interpreter is started.
    #[test]
    fn smoke_version() {
        assert_eq!(super::version(), env!("CARGO_PKG_VERSION"));
    }
}
