//! Memory-mapped tapes. The only `unsafe` code of the crate is in here.

#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

use std::fmt;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::tape::{TapeError, TapeEvent, TapeHeader, TapeIter, TapeView, HEADER_SIZE};

/// A tape file mapped into memory.
///
/// # The file must not change
///
/// While a reader exists, nothing may truncate or modify the file, in this or
/// any other process. The operating system does not prevent it, and it is
/// undefined behaviour: reads can see changing data, or the process can be
/// killed by `SIGBUS`. To update a tape that may be in use, write a new file
/// and rename it over the old one.
pub struct MmapTapeReader {
    map: Mmap,
    header: TapeHeader,
}

impl MmapTapeReader {
    /// Maps the file at `path` and validates its header and length.
    ///
    /// # Errors
    /// [`TapeError::Io`], or as for [`TapeView::from_bytes`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, TapeError> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len < HEADER_SIZE as u64 {
            return Err(TapeError::TruncatedHeader { len: len as usize });
        }
        // SAFETY: the mapping is read-only and made from a read-only handle, so
        // nothing in this crate can write through it, and `Mmap` keeps it alive
        // for as long as slices borrow from it. What cannot be enforced is that
        // the file stays immutable: concurrent modification or truncation would
        // be undefined behaviour (or SIGBUS) for the `&[u8]` handed out. Callers
        // must rule that out, as the type's documentation demands.
        let map = unsafe { Mmap::map(&file)? };
        // Uses the length of the mapping itself, not the earlier `len`.
        let header = TapeHeader::of_tape(&map)?;
        Ok(Self { map, header })
    }

    /// The tape as a borrowed view.
    #[inline]
    #[must_use]
    pub fn view(&self) -> TapeView<'_> {
        TapeView::from_validated(self.header, &self.map)
    }

    /// The tape's header.
    #[must_use]
    pub fn header(&self) -> &TapeHeader {
        &self.header
    }

    /// Number of records.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.view().len()
    }

    /// Whether there are no records.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.view().is_empty()
    }

    /// The event at `idx`, or `None` past the end.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<Result<TapeEvent, TapeError>> {
        self.view().get(idx)
    }

    /// All events in order, without allocating.
    #[inline]
    #[must_use]
    pub fn iter(&self) -> TapeIter<'_> {
        self.view().iter()
    }
}

impl<'a> IntoIterator for &'a MmapTapeReader {
    type Item = Result<TapeEvent, TapeError>;
    type IntoIter = TapeIter<'a>;

    fn into_iter(self) -> TapeIter<'a> {
        self.iter()
    }
}

impl fmt::Debug for MmapTapeReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmapTapeReader")
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}
