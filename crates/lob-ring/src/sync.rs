//! Synchronization shim: `std` primitives normally, `loom` ones under
//! `--cfg loom`, so the model checker exercises the exact shipping code paths.
//!
//! `loom`'s `UnsafeCell` only exposes closure-based access (it tracks when each
//! access starts and ends), so the `std` side mirrors that API. The wrappers
//! are `#[inline(always)]` and compile away.

#[cfg(loom)]
pub(crate) use loom::{
    cell::UnsafeCell,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

#[cfg(not(loom))]
pub(crate) use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

/// `std::cell::UnsafeCell` with `loom`'s closure-based access API.
#[cfg(not(loom))]
#[repr(transparent)]
pub(crate) struct UnsafeCell<T>(std::cell::UnsafeCell<T>);

#[cfg(not(loom))]
impl<T> UnsafeCell<T> {
    #[inline(always)]
    pub(crate) fn new(value: T) -> Self {
        Self(std::cell::UnsafeCell::new(value))
    }

    /// Calls `f` with a pointer for shared (read) access.
    #[inline(always)]
    pub(crate) fn with<R>(&self, f: impl FnOnce(*const T) -> R) -> R {
        f(self.0.get())
    }

    /// Calls `f` with a pointer for exclusive (write) access.
    #[inline(always)]
    pub(crate) fn with_mut<R>(&self, f: impl FnOnce(*mut T) -> R) -> R {
        f(self.0.get())
    }
}

/// Reads an atomic through exclusive access, without an atomic operation.
#[cfg(not(loom))]
#[inline(always)]
pub(crate) fn read_exclusive(atomic: &mut AtomicUsize) -> usize {
    *atomic.get_mut()
}

/// Reads an atomic through exclusive access; `loom` verifies the exclusivity.
#[cfg(loom)]
pub(crate) fn read_exclusive(atomic: &mut AtomicUsize) -> usize {
    atomic.with_mut(|value| *value)
}
