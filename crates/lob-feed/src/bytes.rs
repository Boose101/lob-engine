//! Fixed-size reads from byte slices.

#![forbid(unsafe_code)]

/// The `N` bytes starting at `at`.
///
/// # Panics
/// If they are out of bounds; callers check the length of `bytes` first.
#[inline(always)]
pub(crate) fn array<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    let mut out = [0; N];
    out.copy_from_slice(&bytes[at..at + N]);
    out
}
