//! Fixed-point domain types (RFC 0001 §1.1).

use serde::{Deserialize, Serialize};

/// Signed price in integer ticks.
///
/// Every value except [`Price::INVALID`] is a legal order price, including
/// zero and negative ticks (spreads, rates and some energy contracts trade
/// there). The tick scale lives in instrument metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Price(pub i64);

impl Price {
    /// Sentinel that never denotes a real price.
    pub const INVALID: Self = Self(i64::MIN);
}

/// Unsigned order quantity in base units. Zero is invalid for an order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Qty(pub u64);

/// Identifier of an individual (L3) order. `0` is reserved as an empty sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct OrderId(pub u64);

/// Identifier of the order's owner, compared for self-trade prevention.
///
/// No value is special: two orders with trader id `0` are the same trader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct TraderId(pub u32);

/// Caller-supplied timestamp. The book stores it but never orders by it:
/// time priority is the order in which commands are processed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Timestamp(pub u64);

/// Side of the book an order rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Side {
    /// Buy side.
    Bid = 0,
    /// Sell side.
    Ask = 1,
}

impl Side {
    /// Returns the other side of the book.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Bid => Self::Ask,
            Self::Ask => Self::Bid,
        }
    }
}

/// How long an order stays live, and whether it may take liquidity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TimeInForce {
    /// Good-til-canceled: match what crosses, rest the remainder.
    Gtc,
    /// Immediate-or-cancel: match what crosses, cancel the remainder.
    Ioc,
    /// Fill-or-kill: fill completely at once, or reject with no effect.
    Fok,
    /// Rest only: reject if the price crosses or locks the opposite best.
    PostOnly,
}

/// Self-trade prevention, applied when maker and taker share a [`TraderId`].
/// The incoming (taker) order's mode always decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum StpMode {
    /// Allow the self-trade.
    None,
    /// Cancel the incoming remainder and stop matching.
    CancelNewest,
    /// Cancel the resting maker and keep matching.
    CancelOldest,
    /// Cancel both the resting maker and the incoming remainder, then stop.
    CancelBoth,
}
