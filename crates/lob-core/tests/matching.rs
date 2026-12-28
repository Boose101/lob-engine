//! Scenario tests for matching semantics, through the public API only.

use lob_core::*;
use Side::{Ask, Bid};
use StpMode::{CancelBoth, CancelNewest, CancelOldest};
use TimeInForce::{Fok, Gtc, Ioc, PostOnly};

const NO_STP: StpMode = StpMode::None;

/// An order from a trader of its own (trader id = order id), GTC, no STP.
fn order(id: u64, side: Side, price: i64, qty: u64) -> NewOrder {
    NewOrder {
        order_id: OrderId(id),
        trader_id: TraderId(id as u32),
        side,
        price: Price(price),
        qty: Qty(qty),
        tif: Gtc,
        stp: NO_STP,
        timestamp: Timestamp(id),
    }
}

fn modify(id: u64, price: i64, qty: u64) -> Command {
    Command::Modify {
        order_id: OrderId(id),
        new_price: Price(price),
        new_qty: Qty(qty),
        timestamp: Timestamp(1000 + id),
    }
}

fn cancel(id: u64) -> Command {
    Command::Cancel {
        order_id: OrderId(id),
    }
}

fn accepted(id: u64) -> Event {
    Event::Accepted {
        order_id: OrderId(id),
    }
}

fn trade(maker: u64, taker: u64, price: i64, qty: u64, aggressor_side: Side) -> Event {
    Event::Trade {
        maker_id: OrderId(maker),
        taker_id: OrderId(taker),
        price: Price(price),
        qty: Qty(qty),
        aggressor_side,
    }
}

fn canceled(id: u64, remaining: u64, reason: CancelReason) -> Event {
    Event::Canceled {
        order_id: OrderId(id),
        remaining_qty: Qty(remaining),
        reason,
    }
}

fn modified(id: u64, price: i64, qty: u64, lost_priority: bool) -> Event {
    Event::Modified {
        order_id: OrderId(id),
        new_price: Price(price),
        new_qty: Qty(qty),
        lost_priority,
    }
}

/// Full L3 contents, best level first and oldest order first.
fn snapshot(book: &OrderBook) -> [Vec<NewOrder>; 2] {
    [Bid, Ask].map(|side| {
        let levels = book.l2_snapshot(side, usize::MAX);
        let orders = levels.iter().flat_map(|l| book.orders_at(side, l.price));
        orders.collect()
    })
}

fn ids(book: &OrderBook, side: Side) -> Vec<u64> {
    let orders = &snapshot(book)[side as usize];
    orders.iter().map(|o| o.order_id.0).collect()
}

/// Runs a command that must succeed and returns its events.
fn ok(book: &mut OrderBook, cmd: Command) -> Vec<Event> {
    let mut events = Vec::new();
    assert_eq!(book.process(cmd, &mut events), Ok(()));
    events
}

/// Runs a command that must be rejected without any effect.
#[track_caller]
fn rejected(book: &mut OrderBook, cmd: Command, reason: RejectReason) {
    let before = (snapshot(book), book.order_count(), book.capacity());
    let mut events = Vec::new();
    assert_eq!(book.process(cmd, &mut events), Err(reason));
    assert_eq!(events, []);
    let after = (snapshot(book), book.order_count(), book.capacity());
    assert_eq!(after, before);
}

/// A book holding the given orders, none of which may cross.
fn book_with(orders: &[NewOrder]) -> OrderBook {
    let mut book = OrderBook::new();
    for &o in orders {
        assert_eq!(
            ok(&mut book, Command::Add(o)),
            [accepted(o.order_id.0)],
            "setup orders must rest"
        );
    }
    book
}

#[test]
fn empty_book() {
    let book = OrderBook::default();
    assert_eq!((book.best_bid(), book.best_ask()), (None, None));
    assert_eq!((book.order_count(), book.capacity()), (0, PAGE_SIZE));
    assert_eq!(book.l2_snapshot(Bid, 5), []);
    assert_eq!(book.order(OrderId(0)), None);
    assert_eq!(book.order(OrderId(1)), None);
    assert_eq!(book.orders_at(Ask, Price::INVALID).count(), 0);
}

#[test]
fn invalid_commands_are_rejected() {
    let mut book = book_with(&[order(1, Bid, 100, 5)]);
    let book = &mut book;
    let add = Command::Add;
    rejected(book, add(order(0, Bid, 1, 1)), RejectReason::InvalidOrderId);
    rejected(
        book,
        add(order(2, Bid, i64::MIN, 1)),
        RejectReason::InvalidPrice,
    );
    rejected(book, add(order(2, Bid, 1, 0)), RejectReason::InvalidQty);
    rejected(
        book,
        add(order(1, Ask, 200, 1)),
        RejectReason::DuplicateOrderId,
    );
    rejected(book, cancel(0), RejectReason::InvalidOrderId);
    rejected(book, cancel(2), RejectReason::OrderNotFound);
    rejected(book, modify(0, 1, 1), RejectReason::InvalidOrderId);
    rejected(book, modify(2, 1, 1), RejectReason::OrderNotFound);
    rejected(book, modify(1, i64::MIN, 1), RejectReason::InvalidPrice);
    rejected(book, modify(1, 100, 0), RejectReason::InvalidQty);
}

#[test]
fn ids_can_be_reused_once_no_longer_resting() {
    let mut book = book_with(&[order(1, Bid, 100, 5)]);
    ok(&mut book, cancel(1));
    ok(&mut book, Command::Add(order(1, Ask, 100, 5)));
    assert_eq!(ids(&book, Ask), [1]);
}

#[test]
fn negative_and_zero_prices_are_ordinary_prices() {
    let mut book = book_with(&[order(1, Bid, -5, 1), order(2, Ask, 0, 1)]);
    assert_eq!(book.best_bid(), Some(Price(-5)));
    assert_eq!(book.best_ask(), Some(Price(0)));
    let events = ok(&mut book, Command::Add(order(3, Ask, -7, 1)));
    assert_eq!(events, [accepted(3), trade(1, 3, -5, 1, Ask)]);
}

#[test]
fn gtc_sweeps_in_price_time_order_and_rests_the_remainder() {
    let mut book = book_with(&[
        order(1, Ask, 102, 5),
        order(2, Ask, 101, 5),
        order(3, Ask, 101, 5),
        order(4, Ask, 104, 5),
    ]);
    let events = ok(&mut book, Command::Add(order(5, Bid, 103, 20)));
    assert_eq!(
        events,
        [
            accepted(5),
            trade(2, 5, 101, 5, Bid),
            trade(3, 5, 101, 5, Bid),
            trade(1, 5, 102, 5, Bid),
        ]
    );
    assert_eq!(book.order(OrderId(5)).unwrap().qty, Qty(5));
    assert_eq!(book.best_bid(), Some(Price(103)));
    assert_eq!(book.best_ask(), Some(Price(104)));
}

#[test]
fn partially_filled_maker_keeps_its_place() {
    let mut book = book_with(&[order(1, Bid, 100, 10), order(2, Bid, 100, 10)]);
    ok(&mut book, Command::Add(order(3, Ask, 100, 4)));
    assert_eq!(ids(&book, Bid), [1, 2]);
    let level = L2Level {
        price: Price(100),
        qty: Qty(16),
        order_count: 2,
    };
    assert_eq!(book.l2_snapshot(Bid, 1), [level]);
    let events = ok(&mut book, Command::Add(order(4, Ask, 100, 7)));
    assert_eq!(
        events,
        [
            accepted(4),
            trade(1, 4, 100, 6, Ask),
            trade(2, 4, 100, 1, Ask)
        ]
    );
}

#[test]
fn cancel_from_head_middle_and_tail() {
    for (victim, left) in [(1, [2, 3]), (2, [1, 3]), (3, [1, 2])] {
        let mut book = book_with(&[1, 2, 3].map(|id| order(id, Ask, 100, id)));
        let events = ok(&mut book, cancel(victim));
        assert_eq!(events, [canceled(victim, victim, CancelReason::User)]);
        assert_eq!(ids(&book, Ask), left);
        assert_eq!(book.l2_snapshot(Ask, 1)[0].qty, Qty(6 - victim));
        ok(&mut book, Command::Add(order(9, Ask, 100, 1)));
        assert_eq!(ids(&book, Ask), [left[0], left[1], 9]);
    }
}

#[test]
fn ioc_cancels_its_remainder() {
    let mut book = book_with(&[order(1, Ask, 100, 5), order(2, Ask, 102, 5)]);
    let ioc = |id, price, qty| {
        Command::Add(NewOrder {
            tif: Ioc,
            ..order(id, Bid, price, qty)
        })
    };
    assert_eq!(
        ok(&mut book, ioc(3, 99, 5)),
        [accepted(3), canceled(3, 5, CancelReason::IocRemainder)]
    );
    assert_eq!(
        ok(&mut book, ioc(4, 101, 8)),
        [
            accepted(4),
            trade(1, 4, 100, 5, Bid),
            canceled(4, 3, CancelReason::IocRemainder)
        ]
    );
    assert_eq!(
        ok(&mut book, ioc(5, 102, 5)),
        [accepted(5), trade(2, 5, 102, 5, Bid)]
    );
    assert_eq!(book.order_count(), 0);
}

fn fok(id: u64, trader: u32, price: i64, qty: u64, stp: StpMode) -> Command {
    Command::Add(NewOrder {
        trader_id: TraderId(trader),
        tif: Fok,
        stp,
        ..order(id, Bid, price, qty)
    })
}

#[test]
fn fok_fills_completely_or_not_at_all() {
    let mut book = book_with(&[order(1, Ask, 100, 5), order(2, Ask, 101, 5)]);
    let short = RejectReason::FokInsufficientLiquidity;
    rejected(&mut book, fok(9, 9, 101, 11, NO_STP), short);
    rejected(&mut book, fok(9, 9, 100, 6, NO_STP), short);
    rejected(&mut book, fok(9, 9, 99, 1, NO_STP), short);
    assert_eq!(
        ok(&mut book, fok(9, 9, 101, 10, NO_STP)),
        [
            accepted(9),
            trade(1, 9, 100, 5, Bid),
            trade(2, 9, 101, 5, Bid)
        ]
    );
}

/// Own order (id 2) sits between two foreign ones.
fn sandwiched() -> OrderBook {
    book_with(&[
        order(1, Ask, 100, 5),
        order(2, Ask, 100, 5),
        order(3, Ask, 101, 5),
    ])
}

#[test]
fn fok_halts_at_own_order_when_the_incoming_would_be_canceled() {
    for stp in [CancelNewest, CancelBoth] {
        let mut book = sandwiched();
        let short = RejectReason::FokInsufficientLiquidity;
        rejected(&mut book, fok(9, 2, 101, 6, stp), short);
        // Enough liquidity ahead of the own order, which then stays put.
        assert_eq!(
            ok(&mut book, fok(9, 2, 101, 5, stp)),
            [accepted(9), trade(1, 9, 100, 5, Bid)]
        );
        assert_eq!(ids(&book, Ask), [2, 3]);
    }
}

#[test]
fn fok_cancel_oldest_skips_own_orders_and_cancels_them_only_if_executable() {
    let mut book = sandwiched();
    let short = RejectReason::FokInsufficientLiquidity;
    rejected(&mut book, fok(9, 2, 101, 11, CancelOldest), short);
    assert_eq!(
        ok(&mut book, fok(9, 2, 101, 10, CancelOldest)),
        [
            accepted(9),
            trade(1, 9, 100, 5, Bid),
            canceled(2, 5, CancelReason::SelfTrade),
            trade(3, 9, 101, 5, Bid),
        ]
    );
    // Own orders behind the last fill are not reached.
    let mut book = sandwiched();
    ok(&mut book, fok(9, 2, 101, 5, CancelOldest));
    assert_eq!(ids(&book, Ask), [2, 3]);
}

#[test]
fn fok_without_stp_counts_own_orders() {
    let events = ok(&mut sandwiched(), fok(9, 2, 101, 15, NO_STP));
    assert_eq!(events.len(), 4);
}

#[test]
fn fok_counts_liquidity_beyond_u64() {
    let half = u64::MAX / 2 + 1;
    let mut book = book_with(&[order(1, Ask, 100, half), order(2, Ask, 101, half)]);
    ok(&mut book, fok(9, 9, 101, u64::MAX, NO_STP));
    assert_eq!(book.order(OrderId(2)).unwrap().qty, Qty(1));
}

#[test]
fn post_only_rejects_crossing_and_locking_prices() {
    let mut book = book_with(&[order(1, Bid, 98, 1), order(2, Ask, 100, 1)]);
    let post = |side, price| {
        Command::Add(NewOrder {
            tif: PostOnly,
            ..order(3, side, price, 1)
        })
    };
    let reason = RejectReason::PostOnlyWouldCross;
    for (side, price) in [(Bid, 100), (Bid, 101), (Ask, 98), (Ask, 97)] {
        rejected(&mut book, post(side, price), reason);
    }
    assert_eq!(ok(&mut book, post(Bid, 99)), [accepted(3)]);
    assert_eq!(book.best_bid(), Some(Price(99)));
}

#[test]
fn stp_modes_for_a_resting_taker() {
    let take = |book: &mut OrderBook, stp| {
        ok(
            book,
            Command::Add(NewOrder {
                trader_id: TraderId(2),
                stp,
                ..order(9, Bid, 101, 20)
            }),
        )
    };
    let first = [accepted(9), trade(1, 9, 100, 5, Bid)];
    let own = CancelReason::SelfTrade;
    let cases = [
        (
            NO_STP,
            vec![trade(2, 9, 100, 5, Bid), trade(3, 9, 101, 5, Bid)],
            vec![9],
            vec![],
        ),
        (CancelNewest, vec![canceled(9, 15, own)], vec![], vec![2, 3]),
        (
            CancelOldest,
            vec![canceled(2, 5, own), trade(3, 9, 101, 5, Bid)],
            vec![9],
            vec![],
        ),
        (
            CancelBoth,
            vec![canceled(2, 5, own), canceled(9, 15, own)],
            vec![],
            vec![3],
        ),
    ];
    for (stp, rest, bids, asks) in cases {
        let mut book = sandwiched();
        assert_eq!(take(&mut book, stp), [&first[..], &rest].concat());
        assert_eq!((ids(&book, Bid), ids(&book, Ask)), (bids, asks));
    }
}

#[test]
fn the_takers_stp_mode_decides() {
    let own = |id, side, stp| NewOrder {
        trader_id: TraderId(7),
        stp,
        ..order(id, side, 100, 5)
    };
    let mut book = book_with(&[own(1, Ask, CancelBoth)]);
    let events = ok(&mut book, Command::Add(own(2, Bid, NO_STP)));
    assert_eq!(events, [accepted(2), trade(1, 2, 100, 5, Bid)]);
}

#[test]
fn ioc_stopped_by_stp_is_canceled_once() {
    let mut book = sandwiched();
    let taker = NewOrder {
        trader_id: TraderId(2),
        tif: Ioc,
        stp: CancelNewest,
        ..order(9, Bid, 101, 7)
    };
    let events = ok(&mut book, Command::Add(taker));
    assert_eq!(events[2..], [canceled(9, 2, CancelReason::SelfTrade)]);
}

#[test]
fn modify_that_keeps_priority() {
    let mut book = book_with(&[order(1, Bid, 100, 5), order(2, Bid, 100, 5)]);
    let before = snapshot(&book);
    assert_eq!(
        ok(&mut book, modify(1, 100, 5)),
        [modified(1, 100, 5, false)]
    );
    assert_eq!(snapshot(&book), before);

    assert_eq!(
        ok(&mut book, modify(1, 100, 2)),
        [modified(1, 100, 2, false)]
    );
    assert_eq!(ids(&book, Bid), [1, 2]);
    let changed = book.order(OrderId(1)).unwrap();
    assert_eq!((changed.qty, changed.timestamp), (Qty(2), Timestamp(1)));
    assert_eq!(book.l2_snapshot(Bid, 1)[0].qty, Qty(7));
}

#[test]
fn modify_that_loses_priority() {
    let mut book = book_with(&[
        order(1, Bid, 100, 5),
        order(2, Bid, 100, 5),
        order(3, Bid, 99, 5),
    ]);
    assert_eq!(
        ok(&mut book, modify(1, 100, 6)),
        [modified(1, 100, 6, true)]
    );
    assert_eq!(ids(&book, Bid), [2, 1, 3]);
    assert_eq!(
        book.order(OrderId(1)).unwrap().timestamp,
        Timestamp(1000 + 1)
    );
    // A price change loses priority even when the quantity shrinks.
    assert_eq!(ok(&mut book, modify(2, 99, 1)), [modified(2, 99, 1, true)]);
    assert_eq!(ids(&book, Bid), [1, 3, 2]);
}

#[test]
fn modify_into_the_market_matches_and_rests_the_remainder() {
    let mut book = book_with(&[order(1, Bid, 98, 8), order(2, Ask, 100, 5)]);
    assert_eq!(
        ok(&mut book, modify(1, 100, 8)),
        [modified(1, 100, 8, true), trade(2, 1, 100, 5, Bid)]
    );
    assert_eq!(book.order(OrderId(1)).unwrap().qty, Qty(3));
    assert_eq!((book.best_bid(), book.best_ask()), (Some(Price(100)), None));

    ok(&mut book, Command::Add(order(3, Ask, 105, 9)));
    ok(&mut book, modify(1, 105, 9));
    assert_eq!(book.order_count(), 0);
}

#[test]
fn modify_uses_the_stored_stp_mode() {
    let own = CancelReason::SelfTrade;
    for (stp, rest, left) in [
        (CancelNewest, vec![canceled(1, 8, own)], vec![2]),
        (CancelOldest, vec![canceled(2, 5, own)], vec![1]),
        (
            CancelBoth,
            vec![canceled(2, 5, own), canceled(1, 8, own)],
            vec![],
        ),
    ] {
        let mut book = book_with(&[
            NewOrder {
                stp,
                ..order(1, Bid, 98, 8)
            },
            NewOrder {
                trader_id: TraderId(1),
                ..order(2, Ask, 100, 5)
            },
        ]);
        let events = ok(&mut book, modify(1, 100, 8));
        assert_eq!(events, [vec![modified(1, 100, 8, true)], rest].concat());
        assert_eq!([ids(&book, Bid), ids(&book, Ask)].concat(), left);
    }
}

#[test]
fn modify_post_only_never_takes() {
    let post = NewOrder {
        tif: PostOnly,
        ..order(1, Bid, 98, 5)
    };
    let mut book = book_with(&[post, order(2, Bid, 98, 5), order(3, Ask, 100, 5)]);
    for price in [100, 101] {
        rejected(
            &mut book,
            modify(1, price, 5),
            RejectReason::PostOnlyWouldCross,
        );
    }
    ok(&mut book, modify(1, 99, 5));
    assert_eq!(ids(&book, Bid), [1, 2]);
}

#[test]
fn level_total_overflow_is_rejected_up_front() {
    let mut book = book_with(&[order(1, Bid, 100, u64::MAX - 1), order(2, Bid, 99, 1)]);
    let reason = RejectReason::InvalidQty;
    rejected(&mut book, Command::Add(order(3, Bid, 100, 2)), reason);
    rejected(&mut book, modify(2, 100, 2), reason);
    ok(&mut book, modify(2, 100, 1));
    rejected(&mut book, modify(2, 100, 2), reason);
    // The order's own old quantity does not count against it.
    ok(&mut book, cancel(2));
    ok(&mut book, modify(1, 100, u64::MAX));
}

#[test]
fn deep_orders_better_than_the_window_set_the_bbo() {
    let far = 1_000_000;
    let mut book = book_with(&[
        order(1, Bid, 10, 1),
        order(2, Bid, 4096, 1),
        order(3, Ask, far, 1),
    ]);
    assert_eq!(book.best_bid(), Some(Price(4096)));
    assert_eq!(book.best_ask(), Some(Price(far)));
    ok(&mut book, cancel(2));
    assert_eq!(book.best_bid(), Some(Price(10)));

    let mut book = book_with(&[
        order(1, Ask, 10, 1),
        order(2, Ask, -1, 1),
        order(3, Ask, 4096, 1),
    ]);
    assert_eq!(book.best_ask(), Some(Price(-1)));
    let events = ok(&mut book, Command::Add(order(4, Bid, i64::MAX, 3)));
    assert_eq!(
        events[1..],
        [
            trade(2, 4, -1, 1, Bid),
            trade(1, 4, 10, 1, Bid),
            trade(3, 4, 4096, 1, Bid),
        ]
    );
}

#[test]
fn recentering_changes_nothing_but_the_window() {
    let prices = [i64::MIN + 1, -4096, -1, 0, 7, 4095, 4096, 9000, i64::MAX];
    for side in [Bid, Ask] {
        let mut orders = Vec::new();
        for (i, &price) in prices.iter().enumerate() {
            let id = 2 * i as u64;
            orders.extend([order(id + 1, side, price, 3), order(id + 2, side, price, 4)]);
        }
        let mut book = book_with(&orders);
        let before = snapshot(&book);
        for base in [
            i64::MAX,
            i64::MIN,
            4096,
            i64::MAX - 4095,
            -4096,
            1,
            i64::MIN + 1,
            0,
            0,
        ] {
            book.recenter(Price(base));
            assert_eq!(book.base_price(), Price(base));
            assert_eq!(snapshot(&book), before);
            // Links and level handles still work after the move.
            for (id, price) in prices.iter().enumerate() {
                let id = 2 * id as u64 + 1;
                ok(&mut book, cancel(id));
                ok(&mut book, Command::Add(order(id, side, *price, 3)));
                ok(&mut book, cancel(id + 1));
                ok(&mut book, Command::Add(order(id + 1, side, *price, 4)));
            }
            assert_eq!(snapshot(&book), before);
        }
    }
}

#[test]
fn l2_snapshot_is_best_first_and_respects_depth() {
    let book = book_with(&[
        order(1, Bid, 5, 1),
        order(2, Bid, 5000, 2),
        order(3, Bid, -5, 3),
        order(4, Bid, 5, 4),
    ]);
    let level = |price, qty, order_count| L2Level {
        price: Price(price),
        qty: Qty(qty),
        order_count,
    };
    let all = [level(5000, 2, 1), level(5, 5, 2), level(-5, 3, 1)];
    assert_eq!(book.l2_snapshot(Bid, 10), all);
    assert_eq!(book.l2_snapshot(Bid, 2), all[..2]);
    assert_eq!(book.l2_snapshot(Bid, 0), []);
}

#[test]
fn full_book_rejects_only_orders_that_would_rest() {
    let mut book = OrderBook::with_capacity_policy(CapacityPolicy::Fixed(2)).unwrap();
    assert_eq!(book.capacity(), 2);
    ok(&mut book, Command::Add(order(1, Bid, 98, 5)));
    ok(&mut book, Command::Add(order(2, Ask, 100, 5)));

    let full = RejectReason::BookFull;
    rejected(&mut book, Command::Add(order(3, Bid, 99, 1)), full);
    let post = NewOrder {
        tif: PostOnly,
        ..order(3, Bid, 99, 1)
    };
    rejected(&mut book, Command::Add(post), full);

    // Fully filled, discarded, or modified orders need no room.
    ok(&mut book, Command::Add(order(3, Bid, 100, 1)));
    let ioc = NewOrder {
        tif: Ioc,
        ..order(3, Bid, 99, 1)
    };
    ok(&mut book, Command::Add(ioc));
    ok(&mut book, modify(1, 97, 9));
    // A remainder rests in the room freed by the maker it consumed.
    ok(&mut book, Command::Add(order(4, Bid, 100, 9)));
    assert_eq!(ids(&book, Bid), [4, 1]);
    rejected(&mut book, Command::Add(order(5, Ask, 101, 1)), full);
    ok(&mut book, cancel(1));
    ok(&mut book, Command::Add(order(5, Ask, 101, 1)));
}

#[test]
fn unusable_capacities_fail_construction() {
    let new = |policy| OrderBook::with_capacity_policy(policy).err();
    assert_eq!(new(CapacityPolicy::Fixed(0)), Some(CapacityError::Zero));
    let too_large = Some(CapacityError::TooLarge);
    assert_eq!(new(CapacityPolicy::Fixed(u32::MAX as usize)), too_large);
    let initial_capacity = usize::MAX;
    assert_eq!(
        new(CapacityPolicy::Growable { initial_capacity }),
        too_large
    );
}

#[test]
fn modify_same_price_qty_increase_rejects_level_total_overflow() {
    let mut book = OrderBook::new();
    let mut events = Vec::new();
    let o1 = NewOrder {
        order_id: OrderId(1),
        trader_id: TraderId(1),
        side: Side::Bid,
        price: Price(100),
        qty: Qty(u64::MAX - 10),
        tif: TimeInForce::Gtc,
        stp: StpMode::None,
        timestamp: Timestamp(1),
    };
    let o2 = NewOrder {
        order_id: OrderId(2),
        trader_id: TraderId(2),
        side: Side::Bid,
        price: Price(100),
        qty: Qty(5),
        tif: TimeInForce::Gtc,
        stp: StpMode::None,
        timestamp: Timestamp(2),
    };
    book.process(Command::Add(o1), &mut events).unwrap();
    book.process(Command::Add(o2), &mut events).unwrap();
    events.clear();

    // Increasing o2 from 5 to 11 would push level total_qty to u64::MAX + 1.
    let res = book.process(
        Command::Modify {
            order_id: OrderId(2),
            new_price: Price(100),
            new_qty: Qty(11),
            timestamp: Timestamp(3),
        },
        &mut events,
    );
    assert_eq!(res, Err(RejectReason::InvalidQty));
    assert!(events.is_empty());
    assert_eq!(book.order(OrderId(2)).unwrap().qty, Qty(5));

    // Increasing o2 from 5 to 10 hits u64::MAX exactly and succeeds.
    book.process(
        Command::Modify {
            order_id: OrderId(2),
            new_price: Price(100),
            new_qty: Qty(10),
            timestamp: Timestamp(4),
        },
        &mut events,
    )
    .unwrap();
    assert_eq!(book.order(OrderId(2)).unwrap().qty, Qty(10));
}
