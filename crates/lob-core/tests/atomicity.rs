//! A command either fails before its first effect or is carried out completely,
//! whether the book is full, a level overflows or the sink stops listening.

use lob_core::*;
use Side::{Ask, Bid};
use TimeInForce::{Fok, Gtc, Ioc, PostOnly};

fn order(id: u64, side: Side, price: i64, qty: u64) -> NewOrder {
    NewOrder {
        order_id: OrderId(id),
        trader_id: TraderId(id as u32),
        side,
        price: Price(price),
        qty: Qty(qty),
        tif: Gtc,
        stp: StpMode::None,
        timestamp: Timestamp(id),
    }
}

/// Bid 1 at 99, asks 2 (qty 5) and 3 (qty 5) at 101 and 102: no room is left.
fn full_book() -> MatchingEngine {
    let mut book = MatchingEngine::with_capacity_policy(CapacityPolicy::Fixed(3)).unwrap();
    for order in [
        order(1, Bid, 99, 5),
        order(2, Ask, 101, 5),
        order(3, Ask, 102, 5),
    ] {
        book.process(Command::Add(order), &mut Vec::new()).unwrap();
    }
    book
}

fn contents(book: &OrderBook) -> Vec<NewOrder> {
    let side = |side| {
        let levels = book.l2_snapshot(side, usize::MAX);
        let orders = levels.iter().flat_map(|l| book.orders_at(side, l.price));
        orders.collect::<Vec<_>>()
    };
    [side(Bid), side(Ask)].concat()
}

fn ids(book: &OrderBook) -> Vec<u64> {
    contents(book).iter().map(|o| o.order_id.0).collect()
}

/// Total traded, if the command was accepted.
fn process(book: &mut OrderBook, command: Command) -> Result<u64, RejectReason> {
    let before = contents(book);
    let mut events = Vec::new();
    let result = book.process(command, &mut events);
    if result.is_err() {
        assert_eq!((contents(book), events.len()), (before, 0));
    }
    let traded = events.iter().map(|event| match event {
        Event::Trade { qty, .. } => qty.0,
        _ => 0,
    });
    result.map(|()| traded.sum())
}

fn add(book: &mut OrderBook, tif: TimeInForce, order: NewOrder) -> Result<u64, RejectReason> {
    process(book, Command::Add(NewOrder { tif, ..order }))
}

#[test]
fn resting_orders_are_refused_by_a_full_book() {
    let mut book = full_book();
    for tif in [Gtc, PostOnly] {
        let result = add(&mut book, tif, order(4, Bid, 100, 1));
        assert_eq!(result, Err(RejectReason::BookFull));
    }
}

#[test]
fn a_sweep_makes_room_for_its_own_remainder() {
    // One maker is gone, and its place is taken at once.
    let mut book = full_book();
    assert_eq!(add(&mut book, Gtc, order(4, Bid, 101, 8)), Ok(5));
    assert_eq!(ids(&book), [4, 1, 3]);
    assert_eq!(book.order(OrderId(4)).unwrap().qty, Qty(3));
    // The book is as full as before.
    let result = add(&mut book, Gtc, order(5, Bid, 100, 1));
    assert_eq!(result, Err(RejectReason::BookFull));

    // Two makers are gone: one place is left over.
    let mut book = full_book();
    assert_eq!(add(&mut book, Gtc, order(4, Bid, 102, 11)), Ok(10));
    assert_eq!(ids(&book), [4, 1]);
    assert_eq!(add(&mut book, Gtc, order(5, Ask, 103, 1)), Ok(0));
}

#[test]
fn room_made_by_self_trade_prevention_counts() {
    let mut book = full_book();
    let own = NewOrder {
        trader_id: TraderId(2),
        stp: StpMode::CancelOldest,
        ..order(4, Bid, 101, 8)
    };
    assert_eq!(add(&mut book, Gtc, own), Ok(0));
    assert_eq!(ids(&book), [4, 1, 3]);
}

#[test]
fn orders_that_do_not_rest_need_no_room() {
    // Filled completely, leaving the maker in place.
    let mut book = full_book();
    assert_eq!(add(&mut book, Gtc, order(4, Bid, 101, 4)), Ok(4));
    assert_eq!(ids(&book), [1, 2, 3]);
    // Remainder canceled.
    let mut book = full_book();
    assert_eq!(add(&mut book, Ioc, order(4, Bid, 101, 8)), Ok(5));
    assert_eq!(ids(&book), [1, 3]);
    // Nothing to trade with.
    let mut book = full_book();
    assert_eq!(add(&mut book, Ioc, order(4, Bid, 100, 8)), Ok(0));
    assert_eq!(ids(&book), [1, 2, 3]);
    // All or nothing.
    let killed = Err(RejectReason::FokInsufficientLiquidity);
    assert_eq!(add(&mut book, Fok, order(4, Bid, 102, 11)), killed);
    assert_eq!(add(&mut book, Fok, order(4, Bid, 102, 10)), Ok(10));
    assert_eq!(ids(&book), [1]);
}

#[test]
fn modify_never_needs_room() {
    for (price, qty, traded) in [
        (99, 9, 0),
        (98, 5, 0),
        (101, 4, 4),
        (101, 8, 5),
        (102, 99, 10),
    ] {
        let mut book = full_book();
        let modify = Command::Modify {
            order_id: OrderId(1),
            new_price: Price(price),
            new_qty: Qty(qty),
            timestamp: Timestamp(9),
        };
        assert_eq!(process(&mut book, modify), Ok(traded));
        let left = book.order(OrderId(1)).map_or(0, |o| o.qty.0);
        assert_eq!(left, qty - traded);
    }
}

#[test]
fn level_totals_are_exact_up_to_the_limit() {
    let mut book = MatchingEngine::new();
    let max = u64::MAX;
    assert_eq!(add(&mut book, Gtc, order(1, Bid, 100, max - 1)), Ok(0));
    let overflow = Err(RejectReason::InvalidQty);
    assert_eq!(add(&mut book, Gtc, order(2, Bid, 100, 2)), overflow);
    assert_eq!(add(&mut book, Gtc, order(2, Bid, 100, 1)), Ok(0));
    assert_eq!(book.l2_snapshot(Bid, 1)[0].qty, Qty(max));
    // One more level at the limit: the sum over levels is nobody's business.
    assert_eq!(add(&mut book, Gtc, order(3, Bid, 99, max)), Ok(0));
    assert_eq!(add(&mut book, Ioc, order(4, Ask, 99, max)), Ok(max));
    assert_eq!(contents(&book), [order(3, Bid, 99, max)]);
}

/// Keeps the first `room` events and counts the others.
struct Bounded {
    kept: Vec<Event>,
    room: usize,
    dropped: usize,
}

impl EventSink for Bounded {
    fn on_event(&mut self, event: Event) {
        if self.kept.len() < self.room {
            self.kept.push(event);
        } else {
            self.dropped += 1;
        }
    }
}

#[test]
fn a_full_sink_loses_events_but_not_effects() {
    let sweep = Command::Add(order(4, Bid, 102, 11));
    let mut complete = Vec::new();
    let mut expected = full_book();
    expected.process(sweep, &mut complete).unwrap();
    // Accepted and one trade per maker.
    assert_eq!(complete.len(), 3);
    for room in 0..=complete.len() {
        let mut sink = Bounded {
            kept: Vec::new(),
            room,
            dropped: 0,
        };
        let mut book = full_book();
        assert_eq!(book.process(sweep, &mut sink), Ok(()));
        assert_eq!(contents(&book), contents(&expected));
        assert_eq!(sink.kept, complete[..room]);
        assert_eq!(sink.dropped, complete.len() - room);
    }
}
