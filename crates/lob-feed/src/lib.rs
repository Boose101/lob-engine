//! Placeholder for market data feeds.
//!
//! Planned sources are a synthetic L3 generator and NASDAQ TotalView-ITCH 5.0
//! replay. Neither generation nor parsing is implemented yet.

#![forbid(unsafe_code)]

use lob_core::{OrderId, Price, Qty, Side};

/// Planned origin of a feed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedSource {
    /// Generated L3 order flow.
    SyntheticL3,
    /// Replay of a recorded NASDAQ ITCH 5.0 session.
    Itch50Replay,
}

/// Placeholder L3 "add order" record; the full event model is still to come.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddOrder {
    pub id: OrderId,
    pub side: Side,
    pub price: Price,
    pub qty: Qty,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_feed_types() {
        let order = AddOrder {
            id: OrderId(1),
            side: Side::Bid,
            price: Price(10_000),
            qty: Qty(5),
        };
        assert_eq!(order.side.opposite(), Side::Ask);
        assert_ne!(FeedSource::SyntheticL3, FeedSource::Itch50Replay);
    }
}
