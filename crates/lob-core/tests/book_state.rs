//! Venue deltas: applied as reported, never matched. Public API only.

use lob_core::*;
use Side::{Ask, Bid};

fn order(id: u64, side: Side, price: i64, qty: u64) -> NewOrder {
    NewOrder {
        order_id: OrderId(id),
        trader_id: TraderId(0),
        side,
        price: Price(price),
        qty: Qty(qty),
        tif: TimeInForce::Gtc,
        stp: StpMode::None,
        timestamp: Timestamp(id),
    }
}

fn state(orders: &[NewOrder]) -> BookState {
    let mut book = BookState::new();
    for order in orders {
        book.insert(order).unwrap();
    }
    book
}

/// Full L3 contents, best level first and oldest order first.
fn contents(book: &OrderBook) -> Vec<NewOrder> {
    let side = |side| {
        let levels = book.l2_snapshot(side, usize::MAX);
        let orders = levels.iter().flat_map(|l| book.orders_at(side, l.price));
        orders.collect::<Vec<_>>()
    };
    [side(Bid), side(Ask)].concat()
}

fn replace(
    book: &mut BookState,
    old: u64,
    new: u64,
    price: i64,
    qty: u64,
) -> Result<NewOrder, RejectReason> {
    let (old, new) = (OrderId(old), OrderId(new));
    book.replace(old, new, Price(price), Qty(qty), Timestamp(99))
}

#[test]
fn bid_above_a_resting_ask_rests() {
    let mut book = state(&[order(1, Ask, 100, 5)]);
    assert!(!book.is_crossed() && !book.is_locked());
    book.insert(&order(2, Bid, 101, 8)).unwrap();
    assert!(book.is_crossed() && !book.is_locked());
    assert_eq!(
        contents(&book),
        [order(2, Bid, 101, 8), order(1, Ask, 100, 5)]
    );

    assert_eq!(book.remove(OrderId(1)), Ok(order(1, Ask, 100, 5)));
    assert!(!book.is_crossed());
    assert_eq!(contents(&book), [order(2, Bid, 101, 8)]);
}

#[test]
fn locked_is_not_crossed() {
    let mut book = state(&[order(1, Bid, 100, 5), order(2, Ask, 100, 5)]);
    assert!(book.is_locked() && !book.is_crossed());
    assert_eq!(book.reduce(OrderId(2), Qty(5)), Ok(Qty(0)));
    assert!(!book.is_locked());
    assert_eq!(contents(&book), [order(1, Bid, 100, 5)]);
}

#[test]
fn time_in_force_does_not_matter() {
    for tif in [
        TimeInForce::Gtc,
        TimeInForce::Ioc,
        TimeInForce::Fok,
        TimeInForce::PostOnly,
    ] {
        let mut book = state(&[order(1, Ask, 100, 5)]);
        let crossing = NewOrder {
            tif,
            ..order(2, Bid, 100, 5)
        };
        let mut events = Vec::new();
        book.apply_delta(Command::Add(crossing), &mut events)
            .unwrap();
        let order_id = OrderId(2);
        assert_eq!(events, [Event::Accepted { order_id }]);
        assert_eq!(book.order(order_id), Some(crossing));
    }
}

#[test]
fn reducing_keeps_the_place_in_the_queue() {
    let mut book = state(&[order(1, Bid, 100, 5), order(2, Bid, 100, 5)]);
    assert_eq!(book.reduce(OrderId(1), Qty(2)), Ok(Qty(3)));
    assert_eq!(
        contents(&book),
        [order(1, Bid, 100, 3), order(2, Bid, 100, 5)]
    );
    assert_eq!(book.l2_snapshot(Bid, 1)[0].qty, Qty(8));
}

#[test]
fn replacing_loses_the_place_in_the_queue() {
    let mut book = state(&[order(1, Bid, 100, 5), order(2, Bid, 100, 5)]);
    assert_eq!(replace(&mut book, 1, 3, 100, 5), Ok(order(1, Bid, 100, 5)));
    let ids: Vec<_> = contents(&book).iter().map(|o| o.order_id.0).collect();
    assert_eq!(ids, [2, 3]);
    assert_eq!(book.order(OrderId(1)), None);
    // Also under its own id.
    replace(&mut book, 2, 2, 100, 5).unwrap();
    let ids: Vec<_> = contents(&book).iter().map(|o| o.order_id.0).collect();
    assert_eq!(ids, [3, 2]);
}

#[test]
fn replacing_into_through_and_out_of_a_crossed_state() {
    let mut book = state(&[order(1, Bid, 99, 5), order(2, Ask, 101, 7)]);
    replace(&mut book, 1, 3, 102, 6).unwrap();
    assert!(book.is_crossed());
    replace(&mut book, 3, 4, 103, 6).unwrap();
    assert!(book.is_crossed());
    replace(&mut book, 4, 5, 101, 6).unwrap();
    assert!(book.is_locked());
    replace(&mut book, 5, 6, 100, 6).unwrap();
    assert!(!book.is_locked() && !book.is_crossed());
    let bid = NewOrder {
        timestamp: Timestamp(99),
        ..order(6, Bid, 100, 6)
    };
    assert_eq!(contents(&book), [bid, order(2, Ask, 101, 7)]);
}

#[test]
fn failures_change_nothing() {
    use RejectReason::*;
    let max = u64::MAX;
    let mut book = BookState::with_capacity_policy(CapacityPolicy::Fixed(3)).unwrap();
    for order in [
        order(1, Bid, 101, 5),
        order(2, Ask, 100, 5),
        order(3, Bid, 99, max),
    ] {
        book.insert(&order).unwrap();
    }
    let before = contents(&book);

    for (new, reason) in [
        (order(0, Bid, 1, 1), InvalidOrderId),
        (order(4, Bid, i64::MIN, 1), InvalidPrice),
        (order(4, Bid, 1, 0), InvalidQty),
        (order(1, Bid, 1, 1), DuplicateOrderId),
        (order(4, Bid, 99, 1), InvalidQty), // The level overflows.
        (order(4, Bid, 98, 1), BookFull),
    ] {
        assert_eq!(book.insert(&new), Err(reason));
        let mut events = Vec::new();
        let result = book.apply_delta(Command::Add(new), &mut events);
        assert_eq!((result, events.len()), (Err(reason), 0));
    }
    for (id, by, reason) in [
        (0, 1, InvalidOrderId),
        (1, 0, InvalidQty),
        (4, 1, OrderNotFound),
        (1, 6, InvalidQty),
        (1, max, InvalidQty),
    ] {
        assert_eq!(book.reduce(OrderId(id), Qty(by)), Err(reason));
    }
    for (id, reason) in [(0, InvalidOrderId), (4, OrderNotFound)] {
        assert_eq!(book.remove(OrderId(id)), Err(reason));
    }
    for (old, new, price, qty, reason) in [
        (0, 4, 1, 1, InvalidOrderId),
        (1, 0, 1, 1, InvalidOrderId),
        (1, 4, i64::MIN, 1, InvalidPrice),
        (1, 4, 1, 0, InvalidQty),
        (4, 5, 1, 1, OrderNotFound),
        (1, 2, 1, 1, DuplicateOrderId),
        (1, 4, 99, 1, InvalidQty), // The level overflows.
    ] {
        assert_eq!(replace(&mut book, old, new, price, qty), Err(reason));
    }
    assert_eq!(contents(&book), before);

    // A replacement needs no room, and the old quantity makes room in the level.
    replace(&mut book, 3, 4, 99, max).unwrap();
    replace(&mut book, 1, 5, 98, 1).unwrap();
    assert_eq!(book.order_count(), 3);
}

/// The two roles on one book are not recommended, but well-defined.
#[test]
fn matching_on_a_crossed_book_checks_the_level_total_first() {
    let mut book = state(&[order(1, Bid, 105, u64::MAX), order(2, Ask, 100, 5)]);
    let before = contents(&book);
    let mut events = Vec::new();
    // 5 would trade and 5 rest at 105, where there is no room.
    let result = book.process(Command::Add(order(3, Bid, 105, 10)), &mut events);
    assert_eq!(result, Err(RejectReason::InvalidQty));
    book.insert(&order(4, Bid, 90, 1)).unwrap();
    let modify = Command::Modify {
        order_id: OrderId(4),
        new_price: Price(105),
        new_qty: Qty(10),
        timestamp: Timestamp(0),
    };
    let result = book.process(modify, &mut events);
    assert_eq!(result, Err(RejectReason::InvalidQty));
    book.remove(OrderId(4)).unwrap();
    assert_eq!((contents(&book), events.len()), (before, 0));
}
