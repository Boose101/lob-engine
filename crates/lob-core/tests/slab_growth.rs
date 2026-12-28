//! Growth past the pre-warmed capacity (RFC 0001 §3.1).

use std::collections::{BTreeMap, VecDeque};

use lob_core::*;

const LEVELS: u64 = 40;

fn order(id: u64, qty: u64) -> NewOrder {
    // Even ids bid at 60..100, odd ids ask at 101..141.
    let step = (id / 2 % LEVELS) as i64;
    let (side, price) = if id % 2 == 0 {
        (Side::Bid, 99 - step)
    } else {
        (Side::Ask, 101 + step)
    };
    NewOrder {
        order_id: OrderId(id),
        trader_id: TraderId(1),
        side,
        price: Price(price),
        qty: Qty(qty),
        tif: TimeInForce::Gtc,
        stp: StpMode::None,
        timestamp: Timestamp(id),
    }
}

type Queues = BTreeMap<(Side, Price), VecDeque<(OrderId, u64)>>;

fn assert_matches(book: &OrderBook, queues: &Queues) {
    let mut count = 0;
    for side in [Side::Bid, Side::Ask] {
        let levels = book.l2_snapshot(side, usize::MAX);
        let mut prices: Vec<_> = queues
            .iter()
            .filter(|((s, _), q)| *s == side && !q.is_empty())
            .map(|((_, p), _)| *p)
            .collect();
        if side == Side::Bid {
            prices.reverse();
        }
        assert_eq!(levels.iter().map(|l| l.price).collect::<Vec<_>>(), prices);
        for level in levels {
            let expected = &queues[&(side, level.price)];
            let actual: VecDeque<_> = book
                .orders_at(side, level.price)
                .map(|o| (o.order_id, o.qty.0))
                .collect();
            assert_eq!(&actual, expected);
            assert_eq!(level.order_count as usize, expected.len());
            assert_eq!(level.qty.0, expected.iter().map(|(_, q)| q).sum::<u64>());
            for &(id, qty) in expected {
                assert_eq!(book.order(id).unwrap().qty, Qty(qty));
            }
            count += expected.len();
        }
    }
    assert_eq!(book.order_count(), count);
}

/// Grows from one page to more than three with cancels, both kinds of modify
/// and sweeps interleaved, comparing every queue along the way.
#[test]
fn grows_past_three_pages_without_losing_order_or_priority() {
    let mut book = OrderBook::with_capacity_policy(CapacityPolicy::Growable {
        initial_capacity: PAGE_SIZE,
    })
    .unwrap();
    let mut queues = Queues::new();
    let mut events = Vec::new();
    let mut id = 2;
    while book.order_count() <= 3 * PAGE_SIZE + 1000 {
        let new = order(id, 10);
        let key = (new.side, new.price);
        book.process(Command::Add(new), &mut events).unwrap();
        queues.entry(key).or_default().push_back((new.order_id, 10));

        // Touch an older order of the same queue, wherever it lives by now.
        let queue = queues.get_mut(&key).unwrap();
        let at = (id as usize * 7919) % queue.len();
        let (old_id, old_qty) = queue[at];
        match id % 11 {
            0 => {
                let cmd = Command::Cancel { order_id: old_id };
                book.process(cmd, &mut events).unwrap();
                queue.remove(at);
            }
            up_or_down @ (1 | 2) if old_qty > 1 => {
                let new_qty = if up_or_down == 1 {
                    old_qty - 1
                } else {
                    old_qty + 1
                };
                let cmd = Command::Modify {
                    order_id: old_id,
                    new_price: key.1,
                    new_qty: Qty(new_qty),
                    timestamp: Timestamp(id),
                };
                book.process(cmd, &mut events).unwrap();
                if up_or_down == 1 {
                    queue[at].1 = new_qty;
                } else {
                    queue.remove(at);
                    queue.push_back((old_id, new_qty));
                }
            }
            _ => {}
        }

        if id % 1000 == 0 {
            // Sweep a few hundred lots off the best ask or bid.
            let side = [Side::Bid, Side::Ask][(id / 1000 % 2) as usize];
            let limit = [Price(i64::MAX), Price(i64::MIN + 1)][side as usize];
            let taker = NewOrder {
                order_id: OrderId(1),
                side,
                price: limit,
                tif: TimeInForce::Fok,
                ..order(1, 333)
            };
            events.clear();
            book.process(Command::Add(taker), &mut events).unwrap();
            let mut trades = events[1..].iter();
            let mut left = 333;
            while left > 0 {
                let makers = queues
                    .iter_mut()
                    .filter(|((s, _), q)| *s != side && !q.is_empty());
                let ((_, price), queue) = match side {
                    Side::Bid => makers.min_by_key(|((_, p), _)| *p).unwrap(),
                    Side::Ask => makers.max_by_key(|((_, p), _)| *p).unwrap(),
                };
                let (maker_id, maker_qty) = queue[0];
                let fill = left.min(maker_qty);
                let expected = Event::Trade {
                    maker_id,
                    taker_id: OrderId(1),
                    price: *price,
                    qty: Qty(fill),
                    aggressor_side: side,
                };
                assert_eq!(trades.next(), Some(&expected));
                left -= fill;
                queue[0].1 -= fill;
                if queue[0].1 == 0 {
                    queue.pop_front();
                }
            }
            assert_eq!(trades.next(), None);
        }
        if id % 10_000 == 0 {
            assert_matches(&book, &queues);
        }
        events.clear();
        id += 1;
    }
    assert_eq!(book.capacity(), 4 * PAGE_SIZE);
    assert_matches(&book, &queues);

    // Drain everything; freed slots are reused rather than grown again.
    for queue in queues.values() {
        for &(order_id, _) in queue {
            book.process(Command::Cancel { order_id }, &mut events)
                .unwrap();
        }
    }
    assert_eq!(book.order_count(), 0);
    assert_eq!((book.best_bid(), book.best_ask()), (None, None));
    for id in 2..2 + 4 * PAGE_SIZE as u64 {
        book.process(Command::Add(order(id, 1)), &mut events)
            .unwrap();
    }
    assert_eq!(book.capacity(), 4 * PAGE_SIZE);
}

/// `Fixed` stops at exactly its limit, even in the middle of a second page.
#[test]
fn fixed_book_never_grows() {
    let max = PAGE_SIZE + 5;
    let mut book = OrderBook::with_capacity_policy(CapacityPolicy::Fixed(max)).unwrap();
    let mut events = Vec::new();
    for id in 2..2 + max as u64 {
        book.process(Command::Add(order(id, 1)), &mut events)
            .unwrap();
    }
    events.clear();
    let extra = Command::Add(order(max as u64 + 2, 1));
    assert_eq!(
        book.process(extra, &mut events),
        Err(RejectReason::BookFull)
    );
    assert_eq!(events, []);
    assert_eq!((book.order_count(), book.capacity()), (max, max));

    let order_id = OrderId(2);
    book.process(Command::Cancel { order_id }, &mut events)
        .unwrap();
    assert_eq!(book.process(extra, &mut events), Ok(()));
}
