//! Python bindings, compiled to the `lob_engine._core` extension module (RFC
//! 0002, section 3).
//!
//! Every function runs its whole job in Rust with the GIL released. Tables come
//! back as Arrow record batches that Python libraries read in place. Keep
//! `python/lob_engine/_core.pyi` in sync with what is registered here.
//!
//! The bindings are compiled only with the `extension-module` feature. Default
//! builds are plain Rust, so `cargo test --workspace` links on machines without
//! libpython.

#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

#[cfg(feature = "extension-module")]
mod args;
#[cfg(feature = "extension-module")]
mod errors;
#[cfg(feature = "extension-module")]
mod functions;
#[cfg(feature = "extension-module")]
mod output;
#[cfg(feature = "extension-module")]
mod results;

#[cfg(feature = "extension-module")]
use pyo3::prelude::*;

/// Returns the version of the compiled engine.
#[cfg_attr(feature = "extension-module", pyfunction)]
#[must_use]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Native core of the `lob_engine` package.
#[cfg(feature = "extension-module")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", version())?;
    m.add("PRICE_INVALID", lob_core::Price::INVALID.0)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    errors::register(m)?;
    results::register(m)?;
    functions::register(m)
}

#[cfg(test)]
mod tests {
    // Calls the plain Rust function, so no Python interpreter is started.
    #[test]
    fn smoke_version() {
        assert_eq!(super::version(), env!("CARGO_PKG_VERSION"));
    }
}
