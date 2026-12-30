//! Tapes read into memory.

#![forbid(unsafe_code)]

use std::fmt;
use std::fs::File;
use std::io::{self, ErrorKind, Read};
use std::path::Path;

use crate::tape::{TapeError, TapeEvent, TapeHeader, TapeIter, TapeView, HEADER_SIZE};

/// Opens a regular file and returns it with its current length.
fn open_regular(path: &Path) -> io::Result<(File, u64)> {
    let check = |metadata: std::fs::Metadata| {
        if metadata.is_file() {
            Ok(metadata.len())
        } else if metadata.is_dir() {
            let what = "is a directory, not a regular file";
            Err(io::Error::new(ErrorKind::IsADirectory, what))
        } else {
            let what = "not a regular file";
            Err(io::Error::new(ErrorKind::InvalidInput, what))
        }
    };
    // Before opening, since opening a pipe waits for its other end. And again
    // afterwards, since only the open file is sure to be the one that is read.
    check(std::fs::metadata(path)?)?;
    let file = File::open(path)?;
    let len = check(file.metadata()?)?;
    Ok((file, len))
}

/// Appends up to `len` bytes of `reader`, allocating for exactly that many.
fn read_bounded<R: Read>(reader: R, len: u64, out: &mut Vec<u8>) -> io::Result<()> {
    let room = usize::try_from(len).map_err(|_| ErrorKind::OutOfMemory)?;
    out.try_reserve_exact(room)
        .map_err(|_| ErrorKind::OutOfMemory)?;
    reader.take(len).read_to_end(out)?;
    Ok(())
}

/// Reads the first `len` bytes of `reader`, which must have that many.
fn read_exact_len<R: Read>(reader: R, len: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    read_bounded(reader, len, &mut bytes)?;
    if (bytes.len() as u64) < len {
        let what = "file became shorter while it was read";
        return Err(io::Error::new(ErrorKind::UnexpectedEof, what));
    }
    Ok(bytes)
}

/// Reads a regular file into memory, as [`std::fs::read`] does for any file, but
/// never more than the length it has when it is opened.
///
/// That bounds the memory by the size of the file, not by a constant: there is no
/// limit besides what can be allocated. What is appended to the file meanwhile is
/// left out.
///
/// # Errors
/// Those of opening and reading. [`ErrorKind::IsADirectory`] or
/// [`ErrorKind::InvalidInput`] if it is not a regular file: a device or a pipe need
/// not ever end. [`ErrorKind::OutOfMemory`] if there is not enough memory, before
/// anything is read, and [`ErrorKind::UnexpectedEof`] if the file became shorter.
pub fn read_regular_file(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let (file, len) = open_regular(path.as_ref())?;
    read_exact_len(file, len)
}

/// A tape file read into memory: the default way to open a tape.
///
/// It owns a copy, so whatever happens to the file after
/// [`open`](Self::open) has returned has no effect. The price is memory for the
/// whole file and the time to copy it. If the file is known not to change,
/// [`MmapTapeReader`](crate::MmapTapeReader) avoids both.
///
/// A file that is modified *during* `open` can yield a mixture of old and new
/// records. That is safe, but the tape may make no sense, and it need not be
/// noticed. All that is guaranteed is that the bytes in memory are as many as the
/// header among them says.
pub struct OwnedTapeReader {
    bytes: Vec<u8>,
    header: TapeHeader,
}

impl OwnedTapeReader {
    /// Reads the file at `path` and validates its header and length.
    ///
    /// The header is checked against the length of the file before memory for
    /// the records is allocated, and no more than that length is read.
    ///
    /// # Errors
    /// [`TapeError::Io`], also if this is not a regular file
    /// ([`ErrorKind::IsADirectory`], [`ErrorKind::InvalidInput`]) or if there is not
    /// enough memory ([`ErrorKind::OutOfMemory`]), or as for
    /// [`TapeView::from_bytes`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, TapeError> {
        let (mut file, len) = open_regular(path.as_ref())?;
        if len < HEADER_SIZE as u64 {
            return Err(TapeError::TruncatedHeader { len: len as usize });
        }
        let mut header = [0; HEADER_SIZE];
        file.read_exact(&mut header)?;
        TapeHeader::from_bytes(&header)?.check_len(len)?;

        let room = usize::try_from(len).map_err(|_| io::Error::from(ErrorKind::OutOfMemory))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(room)
            .map_err(|_| io::Error::from(ErrorKind::OutOfMemory))?;
        bytes.extend_from_slice(&header);
        read_bounded(file, len - HEADER_SIZE as u64, &mut bytes)?;
        // Again, now for what was really read.
        Self::from_bytes(bytes)
    }

    /// Takes over a tape that is already in memory. A `Vec` or a boxed slice is
    /// kept as it is, not copied.
    ///
    /// # Errors
    /// As for [`TapeView::from_bytes`].
    pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Result<Self, TapeError> {
        let bytes = bytes.into();
        let header = TapeHeader::of_tape(&bytes)?;
        Ok(Self { bytes, header })
    }

    /// The tape as a borrowed view.
    #[inline]
    #[must_use]
    pub fn view(&self) -> TapeView<'_> {
        TapeView::from_validated(self.header, &self.bytes)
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

impl<'a> IntoIterator for &'a OwnedTapeReader {
    type Item = Result<TapeEvent, TapeError>;
    type IntoIter = TapeIter<'a>;

    fn into_iter(self) -> TapeIter<'a> {
        self.iter()
    }
}

impl fmt::Debug for OwnedTapeReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedTapeReader")
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_bytes_are_an_error() {
        for len in [5, 100] {
            let error = read_exact_len(&b"tape"[..], len).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
            assert_eq!(error.to_string(), "file became shorter while it was read");
        }
    }

    #[test]
    fn exactly_the_expected_bytes_are_read() {
        assert_eq!(read_exact_len(&b"tape"[..], 4).unwrap(), b"tape");
        assert_eq!(read_exact_len(&b""[..], 0).unwrap(), b"");
        // What was appended in the meantime is left out.
        assert_eq!(read_exact_len(&b"tape and more"[..], 4).unwrap(), b"tape");
    }
}
