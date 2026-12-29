//! Commands, events and errors exchanged with [`OrderBook`](crate::OrderBook)
//! (RFC 0001 §1.5).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::types::{OrderId, Price, Qty, Side, StpMode, TimeInForce, Timestamp, TraderId};

/// A limit order.
///
/// Also returned by the book's read accessors to describe a resting order, in
/// which case `qty` is the quantity still open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NewOrder {
    /// Unique among resting orders; must not be `0`.
    pub order_id: OrderId,
    /// Owner, used for self-trade prevention.
    pub trader_id: TraderId,
    /// Buy or sell.
    pub side: Side,
    /// Limit price; anything but [`Price::INVALID`].
    pub price: Price,
    /// Quantity; must not be `0`.
    pub qty: Qty,
    /// Time in force.
    pub tif: TimeInForce,
    /// Self-trade prevention mode used whenever this order is the taker.
    pub stp: StpMode,
    /// Caller-supplied timestamp, stored but not used for priority.
    pub timestamp: Timestamp,
}

/// Input to [`OrderBook::process`](crate::OrderBook::process), and in its
/// non-matching reading to [`OrderBook::apply_delta`](crate::OrderBook::apply_delta).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Command {
    /// Submit a new order.
    Add(NewOrder),
    /// Remove a resting order.
    Cancel {
        /// Order to remove.
        order_id: OrderId,
    },
    /// Change the price and/or open quantity of a resting order. See
    /// [`OrderBook::process`](crate::OrderBook::process) for priority rules.
    Modify {
        /// Order to change.
        order_id: OrderId,
        /// New limit price.
        new_price: Price,
        /// New *open* quantity (not the original order size).
        new_qty: Qty,
        /// Stored on the order only if it loses priority.
        timestamp: Timestamp,
    },
}

/// Why an order, or its remainder, left the book without trading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CancelReason {
    /// Explicit [`Command::Cancel`].
    User,
    /// Unfilled remainder of an [`TimeInForce::Ioc`] order.
    IocRemainder,
    /// Self-trade prevention removed a maker or an incoming remainder.
    SelfTrade,
}

/// Output of a successful command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Event {
    /// A new order passed validation. Always the first event of its command.
    Accepted {
        /// The accepted order.
        order_id: OrderId,
    },
    /// Two orders matched, at the maker's price.
    Trade {
        /// Resting order.
        maker_id: OrderId,
        /// Incoming order.
        taker_id: OrderId,
        /// Execution price (the maker's).
        price: Price,
        /// Executed quantity.
        qty: Qty,
        /// Side of the taker.
        aggressor_side: Side,
    },
    /// An order left the book, or an incoming remainder was discarded.
    Canceled {
        /// The canceled order.
        order_id: OrderId,
        /// Open quantity at the time of cancellation; never zero.
        remaining_qty: Qty,
        /// Cause.
        reason: CancelReason,
    },
    /// A resting order was modified. Always the first event of its command.
    Modified {
        /// The modified order.
        order_id: OrderId,
        /// Requested price.
        new_price: Price,
        /// Requested open quantity, before any resulting trades.
        new_qty: Qty,
        /// Whether the order gave up its place in the queue.
        lost_priority: bool,
    },
}

/// Why a command was refused. A refused command changed nothing and emitted
/// no events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RejectReason {
    /// Order id `0` is reserved.
    InvalidOrderId,
    /// An order with this id is already resting.
    DuplicateOrderId,
    /// The price is [`Price::INVALID`].
    InvalidPrice,
    /// The quantity is zero, or resting it would overflow the `u64` total of
    /// its price level, or a reported reduction exceeds the open quantity.
    InvalidQty,
    /// No resting order has this id.
    OrderNotFound,
    /// The order would rest but the book has no room for it.
    BookFull,
    /// A post-only order would cross or lock the opposite best price.
    PostOnlyWouldCross,
    /// A fill-or-kill order cannot be filled completely.
    FokInsufficientLiquidity,
}

impl fmt::Display for RejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidOrderId => "order id 0 is reserved",
            Self::DuplicateOrderId => "order id is already resting",
            Self::InvalidPrice => "invalid price",
            Self::InvalidQty => "quantity is zero or out of range",
            Self::OrderNotFound => "order not found",
            Self::BookFull => "book is full",
            Self::PostOnlyWouldCross => "post-only order would cross or lock the book",
            Self::FokInsufficientLiquidity => "insufficient liquidity for fill-or-kill order",
        })
    }
}

impl std::error::Error for RejectReason {}

/// Receives events in the order they happen.
///
/// The caller owns the buffer, so reporting events allocates only if the sink
/// does. A `Vec` does not as long as it has room for the events of one command
/// (see below for how many) and is cleared in between. The book itself is another
/// matter: it can allocate when it grows under [`CapacityPolicy::Growable`], and
/// for price levels outside its [dense window](crate::OrderBook#dense-window).
///
/// # Delivery cannot fail
///
/// [`on_event`](Self::on_event) returns nothing, and the book does not ask
/// whether the event was kept. By the time it is called the command has passed
/// every check and will be carried out completely, so there is nothing left that
/// a sink could veto.
///
/// A sink of limited size that is full must therefore deal with the event by
/// itself: drop it, and remember that it did so if the caller needs to know. The
/// book is correct either way; only the report has a gap. To never get there,
/// drain the sink between commands and size it for the largest one. A command
/// emits at most one event per resting order it trades with or cancels, plus
/// two.
///
/// A sink must not panic. Some events are emitted while the book is being
/// changed, so a book whose sink has panicked must be discarded.
pub trait EventSink {
    /// Called once per event.
    fn on_event(&mut self, event: Event);
}

impl EventSink for Vec<Event> {
    fn on_event(&mut self, event: Event) {
        self.push(event);
    }
}

/// How the book provisions storage for resting orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CapacityPolicy {
    /// Pre-warm room for `initial_capacity` orders and grow on demand.
    Growable {
        /// Resting orders to pre-warm for; rounded up to at least one page.
        initial_capacity: usize,
    },
    /// Allocate once for exactly this many resting orders and never grow.
    /// Must be in `1..u32::MAX`.
    Fixed(usize),
}

impl Default for CapacityPolicy {
    /// [`CapacityPolicy::Growable`], pre-warmed with one page.
    fn default() -> Self {
        Self::Growable {
            initial_capacity: crate::PAGE_SIZE,
        }
    }
}

/// Why a [`CapacityPolicy`] cannot be honoured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CapacityError {
    /// `Fixed(0)`: a book that can never hold an order.
    Zero,
    /// More orders than `u32` slot handles (or `usize`) can address.
    TooLarge,
}

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Zero => "fixed capacity must be at least 1",
            Self::TooLarge => "capacity exceeds the addressable number of orders",
        })
    }
}

impl std::error::Error for CapacityError {}
