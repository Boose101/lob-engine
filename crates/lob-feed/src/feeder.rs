//! Tape to ring buffer.

#![forbid(unsafe_code)]

use lob_core::Command;
use lob_ring::Producer;

use crate::tape::{TapeError, TapeView};

/// Pushes the commands of a tape into a ring, remembering how far it got.
///
/// Trade marks and system events are passed over.
///
/// ```
/// # use lob_feed::{tape::TapeHeader, TapeFeeder, TapeMeta, TapeView};
/// # let bytes = TapeHeader::new(TapeMeta::default(), 0).to_bytes();
/// # let tape = TapeView::from_bytes(&bytes)?;
/// # let (mut tx, _rx) = lob_ring::channel(8);
/// let mut feeder = TapeFeeder::new(tape);
/// while !feeder.is_done() {
///     if feeder.feed(&mut tx)? == 0 {
///         std::thread::yield_now(); // Ring full: how to wait is up to you.
///     }
/// }
/// # Ok::<(), lob_feed::TapeError>(())
/// ```
#[derive(Debug, Clone)]
pub struct TapeFeeder<'a> {
    tape: TapeView<'a>,
    position: usize,
}

impl<'a> TapeFeeder<'a> {
    /// Starts at the first record. For a mapped tape, pass
    /// [`MmapTapeReader::view`](crate::MmapTapeReader::view).
    #[must_use]
    pub fn new(tape: TapeView<'a>) -> Self {
        Self { tape, position: 0 }
    }

    /// Pushes commands until the tape ends or the ring is full, and returns how
    /// many were pushed.
    ///
    /// Never waits, spins or drops a command: when the ring is full it returns
    /// at once, and the next call resumes with the command that did not fit. A
    /// ring whose consumer is gone stays full forever, so callers that wait for
    /// room need their own way to notice that.
    ///
    /// # Errors
    /// The error of an invalid record. Everything before it has been pushed,
    /// [`position`](Self::position) is its index, and further calls return the
    /// same error.
    pub fn feed(&mut self, ring: &mut Producer<Command>) -> Result<usize, TapeError> {
        let mut pushed = 0;
        while let Some(event) = self.tape.get(self.position) {
            if let Some(command) = event?.command() {
                if ring.try_push(command).is_err() {
                    break;
                }
                pushed += 1;
            }
            self.position += 1;
        }
        Ok(pushed)
    }

    /// Index of the next record to look at.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Whether the whole tape has been fed.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.position == self.tape.len()
    }
}
