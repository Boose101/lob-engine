//! Deterministic L3 limit order book and the domain types shared by every
//! `lob-engine` crate.
//!
//! [`OrderBook`] plays two roles, named by two aliases:
//!
//! * [`MatchingEngine`]: [`OrderBook::process`] applies one [`Command`] at a
//!   time, matching orders that cross, and reports [`Event`]s to a caller-owned
//!   [`EventSink`]. For simulated order entry.
//! * [`BookState`]: [`OrderBook::insert`], [`reduce`](OrderBook::reduce),
//!   [`remove`](OrderBook::remove) and [`replace`](OrderBook::replace) apply what
//!   a venue reports, without ever matching. For historical data.
//!
//! The design is specified in RFC 0001
//! (`docs/rfcs/0001-phase1-core-and-ring.md`, section 1).
//!
//! ```
//! use lob_core::*;
//!
//! let order = |id, side, price, qty| {
//!     Command::Add(NewOrder {
//!         order_id: OrderId(id),
//!         trader_id: TraderId(id as u32),
//!         side,
//!         price: Price(price),
//!         qty: Qty(qty),
//!         tif: TimeInForce::Gtc,
//!         stp: StpMode::None,
//!         timestamp: Timestamp(0),
//!     })
//! };
//! let mut book = OrderBook::new();
//! let mut events = Vec::new();
//! book.process(order(1, Side::Ask, 100, 5), &mut events)?;
//! book.process(order(2, Side::Bid, 101, 8), &mut events)?;
//! assert_eq!(
//!     events[2],
//!     Event::Trade {
//!         maker_id: OrderId(1),
//!         taker_id: OrderId(2),
//!         price: Price(100),
//!         qty: Qty(5),
//!         aggressor_side: Side::Bid,
//!     }
//! );
//! assert_eq!(book.best_bid(), Some(Price(101)));
//! # Ok::<(), RejectReason>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod api;
mod book;
mod index;
mod ladder;
mod slab;
mod types;

pub use api::{
    CancelReason, CapacityError, CapacityPolicy, Command, Event, EventSink, NewOrder, RejectReason,
};
pub use book::{L2Level, OrderBook};
/// An [`OrderBook`] that takes orders and matches them, through
/// [`process`](OrderBook::process).
///
/// Only a name for the role; the type is the same.
pub type MatchingEngine = OrderBook;

/// An [`OrderBook`] that mirrors a venue's book, through
/// [`insert`](OrderBook::insert), [`reduce`](OrderBook::reduce),
/// [`remove`](OrderBook::remove), [`replace`](OrderBook::replace) and
/// [`apply_delta`](OrderBook::apply_delta).
///
/// Only a name for the role; the type is the same.
pub type BookState = OrderBook;

pub use ladder::LADDER_TICKS;
pub use slab::PAGE_SIZE;
pub use types::{OrderId, Price, Qty, Side, StpMode, TimeInForce, Timestamp, TraderId};

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn smoke_core_types() {
        assert!(Price(-1) < Price(1));
        assert!(Qty(1) < Qty(2));
        assert_ne!(OrderId(1), OrderId(2));
        assert_eq!(Side::Bid.opposite(), Side::Ask);
        assert_eq!(Side::Ask.opposite(), Side::Bid);
        assert_eq!((Side::Bid as u8, Side::Ask as u8), (0, 1));
    }

    #[test]
    fn public_types_support_serde() {
        fn check<T: serde::Serialize + serde::de::DeserializeOwned>() {}
        check::<(Price, Qty, OrderId, TraderId, Timestamp)>();
        check::<(Side, TimeInForce, StpMode)>();
        check::<(Command, Event, RejectReason, L2Level)>();
    }

    proptest! {
        #[test]
        fn price_order_matches_inner_order(a: i64, b: i64) {
            prop_assert_eq!(Price(a).cmp(&Price(b)), a.cmp(&b));
        }
    }
}
