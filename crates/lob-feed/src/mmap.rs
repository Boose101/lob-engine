//! Memory-mapped tapes. The only `unsafe` code of the crate is in here.

#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

use std::fmt;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::tape::{TapeError, TapeEvent, TapeHeader, TapeIter, TapeView, HEADER_SIZE};

/// A tape file mapped into memory.
///
/// Nothing is copied, and pages are loaded as they are read. In exchange, the
/// file must not change while a reader exists, which only the caller can know;
/// see [`open`](Self::open). For files that others may touch, use
/// [`OwnedTapeReader`](crate::OwnedTapeReader).
pub struct MmapTapeReader {
    map: Mmap,
    header: TapeHeader,
}

impl MmapTapeReader {
    /// Maps the file at `path` and validates its header and length.
    ///
    /// # Safety
    /// From this call until the reader is dropped, the contents and the length
    /// of the file at `path` must not change. Nothing may write to, truncate or
    /// extend it: not this process, no other process, and through no other path
    /// or link to the same file. Neither the reader nor the operating system
    /// enforces that, and validating the header does not help.
    ///
    /// Breaking this is undefined behaviour, since safe code holds `&[u8]` into
    /// the mapping: the data can change while it is being read, and access to
    /// pages beyond a new end of the file kills the process with `SIGBUS`.
    ///
    /// Unlinking the file, or renaming another file over it, is fine: the
    /// mapping keeps the old contents. That is how to update a tape that may be
    /// in use.
    ///
    /// # Errors
    /// [`TapeError::Io`], or as for [`TapeView::from_bytes`].
    pub unsafe fn open(path: impl AsRef<Path>) -> Result<Self, TapeError> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len < HEADER_SIZE as u64 {
            return Err(TapeError::TruncatedHeader { len: len as usize });
        }
        // SAFETY: the caller guarantees that the file does not change for as
        // long as the reader exists, which owns the mapping and lends it out
        // only for as long as it is borrowed itself. The mapping is read-only,
        // so nothing can write to the file through it either.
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
