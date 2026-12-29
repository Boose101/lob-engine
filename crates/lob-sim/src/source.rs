//! Where market events come from.

use lob_core::{
    CancelReason, Command, Event, EventSink, NewOrder, OrderBook, OrderId, RejectReason, Timestamp,
};
use lob_feed::{SyntheticFeed, TapeError, TapeEvent, TapeFlow, TapeIter, TradeMark};

use crate::error::SimError;

/// A stream of historical market events, in order.
///
/// Implemented for the iterators of
/// [`TapeView`](lob_feed::TapeView::iter),
/// [`OwnedTapeReader`](lob_feed::OwnedTapeReader::iter) and
/// [`MmapTapeReader`](lob_feed::MmapTapeReader::iter), for [`SyntheticFeed`],
/// and through [`Events`] for any iterator of events.
///
/// In a stream of [`TapeFlow::VenueDeltas`], a [`TapeEvent::Replaced`] must be
/// followed by the `Add` of the replacement, at the same time. The two are applied
/// as one change.
pub trait MarketSource {
    /// Whether the commands are to be recorded as they are, or matched first.
    /// Must always return the same.
    ///
    /// There is no default, because the wrong answer yields plausible nonsense:
    /// matching a venue's reports counts trades twice, and recording orders lets
    /// aggressive ones rest.
    fn flow(&self) -> TapeFlow;

    /// The next event, or `None` at the end.
    fn next_event(&mut self) -> Option<Result<TapeEvent, TapeError>>;
}

impl MarketSource for TapeIter<'_> {
    /// As recorded in the tape's header.
    fn flow(&self) -> TapeFlow {
        TapeIter::flow(self)
    }

    #[inline]
    fn next_event(&mut self) -> Option<Result<TapeEvent, TapeError>> {
        self.next()
    }
}

impl MarketSource for SyntheticFeed {
    /// The feed consists of orders, some of which are meant to trade.
    fn flow(&self) -> TapeFlow {
        TapeFlow::Orders
    }

    #[inline]
    fn next_event(&mut self) -> Option<Result<TapeEvent, TapeError>> {
        self.next().map(|record| record.event())
    }
}

/// Adapts an iterator of decoded events. The iterator does not know what its
/// commands mean, so the constructor has to say it.
#[derive(Debug, Clone)]
pub struct Events<I> {
    events: I,
    flow: TapeFlow,
}

impl<I: Iterator<Item = TapeEvent>> Events<I> {
    /// Orders, to be matched: [`TapeFlow::Orders`].
    pub fn orders(events: impl IntoIterator<IntoIter = I>) -> Self {
        Self::new(events, TapeFlow::Orders)
    }

    /// A venue's reports, to be recorded: [`TapeFlow::VenueDeltas`].
    pub fn venue_deltas(events: impl IntoIterator<IntoIter = I>) -> Self {
        Self::new(events, TapeFlow::VenueDeltas)
    }

    /// Events whose flow is only known at run time.
    pub fn new(events: impl IntoIterator<IntoIter = I>, flow: TapeFlow) -> Self {
        Self {
            events: events.into_iter(),
            flow,
        }
    }
}

impl<I: Iterator<Item = TapeEvent>> MarketSource for Events<I> {
    fn flow(&self) -> TapeFlow {
        self.flow
    }

    #[inline]
    fn next_event(&mut self) -> Option<Result<TapeEvent, TapeError>> {
        self.events.next().map(Ok)
    }
}

/// One change of the historical book, as far as anybody can observe it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Update {
    /// A single record.
    Command(Command),
    /// Two records: the order is replaced by `new`. Only in venue deltas.
    Replace { old: OrderId, new: NewOrder },
}

impl Update {
    /// Number of records, and of commands, that this is made of.
    #[inline]
    pub(crate) fn records(&self) -> u64 {
        match self {
            Self::Command(_) => 1,
            Self::Replace { .. } => 2,
        }
    }

    /// Changes the historical book, matching only if the flow consists of orders.
    ///
    /// A replacement is carried out in one step or, on `Err`, not at all. It
    /// keeps the side of the old order, so it is refused as
    /// [`RejectReason::OrderNotFound`] if there is no such order on that side.
    #[inline]
    pub(crate) fn apply(
        &self,
        book: &mut OrderBook,
        flow: TapeFlow,
        sink: &mut impl EventSink,
    ) -> Result<(), RejectReason> {
        match (*self, flow) {
            (Self::Command(command), TapeFlow::Orders) => book.process(command, sink),
            (Self::Command(command), TapeFlow::VenueDeltas) => book.apply_delta(command, sink),
            (Self::Replace { old, new }, _) => {
                if book.order(old).is_some_and(|order| order.side != new.side) {
                    return Err(RejectReason::OrderNotFound);
                }
                let left = book.replace(old, new.order_id, new.price, new.qty, new.timestamp)?;
                sink.on_event(Event::Canceled {
                    order_id: old,
                    remaining_qty: left.qty,
                    reason: CancelReason::User,
                });
                sink.on_event(Event::Accepted {
                    order_id: new.order_id,
                });
                Ok(())
            }
        }
    }
}

/// What a source has to say, with replacements put together.
#[derive(Debug, Clone, Copy)]
pub(crate) enum MarketEvent {
    Update(Update),
    TradeMark(TradeMark),
    SystemEvent,
}

impl MarketEvent {
    /// Number of records that this is made of.
    #[inline]
    pub(crate) fn records(&self) -> u64 {
        match self {
            Self::Update(update) => update.records(),
            Self::TradeMark(_) | Self::SystemEvent => 1,
        }
    }
}

/// Reads a source, puts replacements together, and gives every event its time on
/// the simulation clock.
///
/// The clock never runs backwards: an event stamped earlier than its
/// predecessor happens at the predecessor's time.
pub(crate) struct ClockedSource<M> {
    source: M,
    flow: TapeFlow,
    read: u64,
    clock: u64,
}

impl<M: MarketSource> ClockedSource<M> {
    pub(crate) fn new(source: M) -> Self {
        Self {
            flow: source.flow(),
            source,
            read: 0,
            clock: 0,
        }
    }

    pub(crate) fn flow(&self) -> TapeFlow {
        self.flow
    }

    #[inline]
    pub(crate) fn next(&mut self) -> Result<Option<(u64, MarketEvent)>, SimError> {
        let Some((now, event)) = self.next_record()? else {
            return Ok(None);
        };
        let event = match event {
            TapeEvent::Command { command, .. } => MarketEvent::Update(Update::Command(command)),
            TapeEvent::Replaced {
                timestamp,
                order_id,
            } => MarketEvent::Update(match self.flow {
                TapeFlow::VenueDeltas => self.replacement(timestamp, order_id)?,
                // Orders are matched one by one.
                TapeFlow::Orders => Update::Command(Command::Cancel { order_id }),
            }),
            TapeEvent::TradeMark(mark) => MarketEvent::TradeMark(mark),
            TapeEvent::SystemEvent { .. } => MarketEvent::SystemEvent,
        };
        Ok(Some((now, event)))
    }

    /// Reads the second half of a replacement of `old`.
    fn replacement(&mut self, at: Timestamp, old: OrderId) -> Result<Update, SimError> {
        let index = self.read - 1;
        match self.next_record()? {
            Some((
                _,
                TapeEvent::Command {
                    timestamp,
                    command: Command::Add(new),
                },
            )) if timestamp == at => Ok(Update::Replace { old, new }),
            _ => Err(SimError::Tape {
                index,
                error: TapeError::UnpairedReplacement,
            }),
        }
    }

    #[inline]
    fn next_record(&mut self) -> Result<Option<(u64, TapeEvent)>, SimError> {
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
