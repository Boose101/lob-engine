//! Where market events come from.

use lob_feed::{SyntheticFeed, TapeError, TapeEvent, TapeIter};

use crate::error::SimError;

/// A stream of historical market events, in order.
///
/// Implemented for the iterators of
/// [`TapeView`](lob_feed::TapeView::iter) and
/// [`MmapTapeReader`](lob_feed::MmapTapeReader::iter), for [`SyntheticFeed`],
/// and through [`Events`] for any iterator of events.
pub trait MarketSource {
    /// The next event, or `None` at the end.
    fn next_event(&mut self) -> Option<Result<TapeEvent, TapeError>>;
}

impl MarketSource for TapeIter<'_> {
    #[inline]
    fn next_event(&mut self) -> Option<Result<TapeEvent, TapeError>> {
        self.next()
    }
}

impl MarketSource for SyntheticFeed {
    #[inline]
    fn next_event(&mut self) -> Option<Result<TapeEvent, TapeError>> {
        self.next().map(|record| record.event())
    }
}

/// Adapts an iterator of decoded events.
#[derive(Debug, Clone)]
pub struct Events<I>(pub I);

impl<I: Iterator<Item = TapeEvent>> MarketSource for Events<I> {
    #[inline]
    fn next_event(&mut self) -> Option<Result<TapeEvent, TapeError>> {
        self.0.next().map(Ok)
    }
}

/// Reads a source and gives every event its time on the simulation clock.
///
/// The clock never runs backwards: an event stamped earlier than its
/// predecessor happens at the predecessor's time.
pub(crate) struct ClockedSource<M> {
    source: M,
    read: u64,
    clock: u64,
}

impl<M: MarketSource> ClockedSource<M> {
    pub(crate) fn new(source: M) -> Self {
        Self {
            source,
            read: 0,
            clock: 0,
        }
    }

    #[inline]
    pub(crate) fn next(&mut self) -> Result<Option<(u64, TapeEvent)>, SimError> {
        let Some(event) = self.source.next_event() else {
            return Ok(None);
        };
        let event = event.map_err(|error| SimError::Tape {
            index: self.read,
            error,
        })?;
        let time = event.timestamp().0;
        if i64::try_from(time).is_err() {
            return Err(SimError::TimestampOutOfRange(time));
        }
        self.read += 1;
        self.clock = self.clock.max(time);
        Ok(Some((self.clock, event)))
    }
}
