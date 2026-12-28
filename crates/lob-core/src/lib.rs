//! Core domain types shared by every `lob-engine` crate.
//!
//! Phase 1 baseline: value types only. The L3 order book and its matching
//! logic are deliberately absent until RFC 0001
//! (`docs/rfcs/0001-phase1-core-and-ring.md`) is approved.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Signed price, expressed as an integer so comparisons are exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Price(pub i64);

/// Unsigned order quantity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Qty(pub u64);

/// Identifier of an individual (L3) order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OrderId(pub u64);

/// Side of the book an order rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Side {
    Bid,
    Ask,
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
    }

    proptest! {
        #[test]
        fn price_order_matches_inner_order(a: i64, b: i64) {
            prop_assert_eq!(Price(a).cmp(&Price(b)), a.cmp(&b));
        }
    }
}
