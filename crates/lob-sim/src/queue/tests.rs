use super::*;
use crate::SimRng;
use lob_core::{NewOrder, StpMode, Timestamp, TraderId};
use lob_feed::{SyntheticConfig, SyntheticFeed};
use std::collections::HashSet;

const BID: Side = Side::Bid;
const ASK: Side = Side::Ask;

/// A historical book, the tracker watching it, and the fills so far.
struct Market {
    book: OrderBook,
    tracker: QueueTracker,
    fills: Vec<QueueFill>,
}

impl Market {
    fn new(model: FillModel) -> Self {
        Self {
            book: OrderBook::new(),
            tracker: QueueTracker::new(model, 64, 8),
            fills: Vec::new(),
        }
    }

    fn command(&mut self, command: Command) {
        let mut events = Vec::new();
        self.book.process(command, &mut events).unwrap();
        self.tracker
            .apply(&command, &events, &self.book, &mut self.fills);
    }

    fn historical(&mut self, id: u64, side: Side, price: i64, qty: u64, tif: TimeInForce) {
        self.command(Command::Add(NewOrder {
            order_id: OrderId(id),
            trader_id: TraderId(0),
            side,
            price: Price(price),
            qty: Qty(qty),
            tif,
            stp: StpMode::None,
            timestamp: Timestamp(0),
        }));
    }

    fn add(&mut self, id: u64, side: Side, price: i64, qty: u64) {
        self.historical(id, side, price, qty, TimeInForce::Gtc);
    }

    /// A historical trade: an immediate-or-cancel order.
    fn take(&mut self, side: Side, price: i64, qty: u64) {
        self.historical(999, side, price, qty, TimeInForce::Ioc);
    }

    fn cancel(&mut self, id: u64) {
        self.command(Command::Cancel {
            order_id: OrderId(id),
        });
    }

    fn modify(&mut self, id: u64, price: i64, qty: u64) {
        self.command(Command::Modify {
            order_id: OrderId(id),
            new_price: Price(price),
            new_qty: Qty(qty),
            timestamp: Timestamp(0),
        });
    }

    fn submit(
        &mut self,
        id: u64,
        side: Side,
        price: i64,
        qty: u64,
        tif: TimeInForce,
    ) -> Result<Placement, RejectReason> {
        let order = StrategyOrder {
            order_id: OrderId(id),
            side,
            price: Price(price),
            qty: Qty(qty),
            tif,
        };
        self.tracker.submit(&order, 0, &self.book, &mut self.fills)
    }

    fn rest(&mut self, id: u64, side: Side, price: i64, qty: u64) {
        let placement = self.submit(id, side, price, qty, TimeInForce::PostOnly);
        assert_eq!(placement.map(|p| p.resting), Ok(qty));
    }

    fn ahead(&self, side: Side) -> Vec<u64> {
        self.tracker
            .resting(side)
            .iter()
            .map(|o| o.qty_ahead)
            .collect()
    }

    /// Takes the fills so far as `(order, price, qty, remaining)`.
    fn take_fills(&mut self) -> Vec<(u64, i64, u64, u64)> {
        self.fills
            .drain(..)
            .map(|f| (f.order_id.0, f.price.0, f.qty, f.remaining))
            .collect()
    }
}

/// Bids of 10 and 20 at 100, then the strategy's order 1 for 5, then a bid of 7.
fn queued(model: FillModel) -> Market {
    let mut market = Market::new(model);
    market.add(11, BID, 100, 10);
    market.add(12, BID, 100, 20);
    market.rest(1, BID, 100, 5);
    market.add(13, BID, 100, 7);
    assert_eq!(market.ahead(BID), [30]);
    market
}

#[test]
fn trades_consume_the_queue_ahead_first() {
    let mut market = queued(FillModel::ExactL3Fifo);
    market.take(ASK, 100, 28);
    assert_eq!(market.ahead(BID), [2]);
    assert!(market.fills.is_empty());
    market.take(ASK, 100, 5);
    assert_eq!(market.take_fills(), [(1, 100, 3, 2)]);
    market.take(ASK, 100, 4);
    assert_eq!(market.take_fills(), [(1, 100, 2, 0)]);
    assert!(!market.tracker.has_resting());
}

#[test]
fn one_trade_can_span_the_queue_and_the_order() {
    let mut market = queued(FillModel::ExactL3Fifo);
    market.take(ASK, 100, 32);
    assert_eq!(market.take_fills(), [(1, 100, 2, 3)]);
}

#[test]
fn cancels_ahead_shorten_the_queue_and_cancels_behind_do_not() {
    let mut market = queued(FillModel::ExactL3Fifo);
    market.cancel(13);
    assert_eq!(market.ahead(BID), [30]);
    market.cancel(11);
    assert_eq!(market.ahead(BID), [20]);
    market.cancel(12);
    assert_eq!(market.ahead(BID), [0]);
    assert!(market.fills.is_empty());
}

#[test]
fn modify_that_keeps_priority_shortens_the_queue_by_the_difference() {
    let mut market = queued(FillModel::ExactL3Fifo);
    market.modify(12, 100, 15);
    assert_eq!(market.ahead(BID), [25]);
    market.modify(13, 100, 1);
    assert_eq!(market.ahead(BID), [25]);
}

#[test]
fn modify_that_loses_priority_leaves_the_queue_ahead() {
    // A higher quantity sends the order to the back of the same level...
    let mut market = queued(FillModel::ExactL3Fifo);
    market.modify(11, 100, 50);
    assert_eq!(market.ahead(BID), [20]);
    // ... where it no longer counts, whatever it does next.
    market.modify(11, 100, 1);
    market.cancel(11);
    assert_eq!(market.ahead(BID), [20]);
    // Another price has the same effect, and so has coming back.
    market.modify(12, 99, 20);
    assert_eq!(market.ahead(BID), [0]);
    market.modify(12, 100, 20);
    assert_eq!(market.ahead(BID), [0]);
}

#[test]
fn conservative_ignores_everything_but_trades() {
    let mut market = queued(FillModel::Conservative);
    market.cancel(11);
    market.modify(12, 100, 5);
    assert_eq!(market.ahead(BID), [30]);
    // The exact model would fill here: only 5 units are really ahead.
    market.take(ASK, 100, 10);
    assert_eq!(market.ahead(BID), [20]);
    assert!(market.fills.is_empty());
    // A trade at a worse price proves that the level is gone.
    market.add(14, BID, 99, 50);
    market.take(ASK, 99, 6);
    assert_eq!(market.take_fills(), [(1, 100, 4, 1)]);
}

#[test]
fn pro_rata_shares_every_trade() {
    let mut market = Market::new(FillModel::ProRata);
    market.add(11, BID, 100, 60);
    market.rest(1, BID, 100, 30);
    market.rest(2, BID, 100, 10);
    // 60 historical + 40 of the strategy: 30% and 10% of the volume.
    market.take(ASK, 100, 50);
    assert_eq!(market.take_fills(), [(1, 100, 15, 15), (2, 100, 5, 5)]);
    // Rounds down: 1 * 15 / 30.
    market.take(ASK, 100, 1);
    assert!(market.fills.is_empty());
}

#[test]
fn trading_through_fills_better_priced_orders_first() {
    let mut market = Market::new(FillModel::ExactL3Fifo);
    market.add(11, BID, 98, 50);
    market.add(12, ASK, 105, 1);
    market.rest(1, BID, 98, 5);
    market.rest(2, BID, 100, 5);
    market.rest(3, BID, 99, 5);
    // 5 go to order 2, 2 to order 3, nothing to order 1.
    market.take(ASK, 98, 7);
    assert_eq!(market.take_fills(), [(2, 100, 5, 0), (3, 99, 2, 3)]);
    assert_eq!(market.ahead(BID), [0, 43]);
}

#[test]
fn volume_is_not_given_out_twice_within_a_level() {
    let mut market = Market::new(FillModel::ExactL3Fifo);
    market.add(11, BID, 100, 10);
    market.rest(1, BID, 100, 5);
    market.rest(2, BID, 100, 5);
    market.add(12, BID, 100, 100);
    market.take(ASK, 100, 17);
    assert_eq!(market.take_fills(), [(1, 100, 5, 0), (2, 100, 2, 3)]);
}

#[test]
fn opposite_quote_reaching_the_price_fills_the_rest() {
    for (price, filled) in [(101, false), (100, true), (99, true)] {
        let mut market = Market::new(FillModel::ExactL3Fifo);
        market.rest(1, BID, 100, 50);
        market.add(11, ASK, price, 1);
        let expected: &[_] = if filled { &[(1, 100, 50, 0)] } else { &[] };
        assert_eq!(market.take_fills(), expected, "ask at {price}");
    }
    let mut market = Market::new(FillModel::ExactL3Fifo);
    market.rest(1, ASK, 100, 50);
    market.add(11, BID, 103, 1);
    assert_eq!(market.take_fills(), [(1, 100, 50, 0)]);
}

fn three_asks() -> Market {
    let mut market = Market::new(FillModel::ExactL3Fifo);
    market.add(11, ASK, 101, 5);
    market.add(12, ASK, 101, 5);
    market.add(13, ASK, 102, 10);
    market.add(14, ASK, 105, 10);
    market
}

#[test]
fn aggressive_orders_deplete_what_they_take() {
    let mut market = three_asks();
    let ioc = TimeInForce::Ioc;
    market.submit(1, BID, 102, 12, ioc).unwrap();
    assert_eq!(market.take_fills(), [(1, 101, 10, 2), (1, 102, 2, 0)]);
    // The book is unchanged, but only 8 at 102 are left to take.
    assert_eq!(market.book.l2_snapshot(ASK, 1)[0].qty, Qty(10));
    let placement = market.submit(2, BID, 102, 12, ioc).unwrap();
    assert_eq!(market.take_fills(), [(2, 102, 8, 4)]);
    assert_eq!(placement.canceled, 4);
    // Still taken after unrelated updates.
    market.add(15, BID, 90, 1);
    assert_eq!(market.submit(3, BID, 102, 1, ioc).unwrap().canceled, 1);
    // New orders can be taken, and orders that lost their place are new.
    market.add(16, ASK, 102, 3);
    market.modify(11, 101, 6);
    market.submit(4, BID, 102, 100, ioc).unwrap();
    assert_eq!(market.take_fills(), [(4, 101, 6, 94), (4, 102, 3, 91)]);
}

#[test]
fn crossing_gtc_rests_its_remainder_without_filling_again() {
    let mut market = three_asks();
    let placement = market.submit(1, BID, 101, 15, TimeInForce::Gtc).unwrap();
    assert_eq!(placement.resting, 5);
    assert_eq!(market.take_fills(), [(1, 101, 10, 5)]);
    // The asks at 101 are still in the historical book, but used up.
    market.add(15, ASK, 104, 1);
    assert!(market.fills.is_empty());
    // A new ask there is real.
    market.add(16, ASK, 101, 1);
    assert_eq!(market.take_fills(), [(1, 101, 5, 0)]);
}

#[test]
fn fill_or_kill_and_post_only_respect_depletion() {
    let mut market = three_asks();
    let fok = |market: &mut Market, id, qty| market.submit(id, BID, 102, qty, TimeInForce::Fok);
    let killed = Err(RejectReason::FokInsufficientLiquidity);
    assert_eq!(fok(&mut market, 1, 21), killed);
    assert!(market.fills.is_empty());
    fok(&mut market, 2, 15).unwrap();
    assert_eq!(market.take_fills(), [(2, 101, 10, 5), (2, 102, 5, 0)]);
    assert_eq!(fok(&mut market, 3, 6), killed);

    let post = TimeInForce::PostOnly;
    let crossed = Err(RejectReason::PostOnlyWouldCross);
    assert_eq!(market.submit(4, BID, 102, 1, post), crossed);
    // Everything at 101 is taken.
    assert!(market.submit(5, BID, 101, 1, post).is_ok());
}

#[test]
fn sweeps_reach_any_depth() {
    let mut market = Market::new(FillModel::ExactL3Fifo);
    let levels = 3 * WARM_LEVELS as u64;
    for i in 0..levels {
        market.add(1000 + i, ASK, 10 + i as i64, 2);
    }
    let all = 2 * levels;
    let limit = i64::MAX;
    assert!(market
        .submit(1, BID, limit, all + 1, TimeInForce::Fok)
        .is_err());
    market.submit(2, BID, limit, all, TimeInForce::Fok).unwrap();
    assert_eq!(market.fills.len(), levels as usize);
    assert_eq!(market.fills.iter().map(|f| f.qty).sum::<u64>(), all);
}

#[test]
fn invalid_orders_are_refused() {
    let mut market = Market::new(FillModel::ExactL3Fifo);
    let gtc = TimeInForce::Gtc;
    for (id, price, qty, reason) in [
        (0, 1, 1, RejectReason::InvalidOrderId),
        (1, i64::MIN, 1, RejectReason::InvalidPrice),
        (1, 1, 0, RejectReason::InvalidQty),
        (1, 1, 1 << 63, RejectReason::InvalidQty),
    ] {
        assert_eq!(market.submit(id, BID, price, qty, gtc), Err(reason));
    }
    market.rest(1, BID, 1, 1);
    assert_eq!(
        market.submit(1, BID, 1, 1, gtc),
        Err(RejectReason::DuplicateOrderId)
    );
    assert!(market.tracker.cancel(OrderId(1)).is_some());
    assert!(market.tracker.cancel(OrderId(1)).is_none());
}

fn mark(id: u64, price: i64, qty: u64) -> TradeMark {
    TradeMark {
        timestamp: Timestamp(0),
        order_id: OrderId(id),
        maker_side: BID,
        price: Price(price),
        qty: Qty(qty),
        printable: true,
    }
}

#[test]
fn trade_marks_count_once() {
    for model in [FillModel::ExactL3Fifo, FillModel::Conservative] {
        let mut market = queued(model);
        // Executed at another price than the order's: its own queue shrinks.
        for (id, price, qty) in [(11, 100, 4), (11, 99, 6), (12, 100, 20)] {
            let before = market.ahead(BID)[0];
            market
                .tracker
                .trade_mark(&mark(id, price, qty), &market.book, &mut market.fills);
            assert_eq!(market.ahead(BID), [before - qty]);
            let left = market.book.order(OrderId(id)).unwrap().qty.0 - qty;
            if left > 0 {
                market.modify(id, 100, left);
            } else {
                market.cancel(id);
            }
            assert_eq!(market.ahead(BID), [before - qty]);
        }
        assert!(market.fills.is_empty());
        market
            .tracker
            .trade_mark(&mark(13, 100, 3), &market.book, &mut market.fills);
        assert_eq!(market.take_fills(), [(1, 100, 3, 2)]);
    }
}

#[test]
fn order_arriving_between_a_mark_and_its_command() {
    let mut market = Market::new(FillModel::ExactL3Fifo);
    market.add(11, BID, 100, 10);
    market
        .tracker
        .trade_mark(&mark(11, 100, 4), &market.book, &mut market.fills);
    market.rest(1, BID, 100, 5);
    assert_eq!(market.ahead(BID), [6]);
    market.modify(11, 100, 6);
    assert_eq!(market.ahead(BID), [6]);
    market.cancel(11);
    assert_eq!(market.ahead(BID), [0]);
}

#[test]
fn executed_shares_are_not_on_offer() {
    let mut market = Market::new(FillModel::ExactL3Fifo);
    market.add(11, BID, 100, 10);
    market.add(12, BID, 99, 5);
    let ioc = TimeInForce::Ioc;
    market.submit(1, ASK, 100, 3, ioc).unwrap();
    assert_eq!(market.take_fills(), [(1, 100, 3, 0)]);
    let (tracker, fills) = (&mut market.tracker, &mut market.fills);
    tracker.trade_mark(&mark(11, 100, 5), &market.book, fills);
    // 10 less the 3 taken and the 5 executed.
    let fok = TimeInForce::Fok;
    let killed = Err(RejectReason::FokInsufficientLiquidity);
    assert_eq!(market.submit(2, ASK, 100, 3, fok), killed);
    let placement = market.submit(3, ASK, 100, 4, ioc).unwrap();
    assert_eq!(placement.canceled, 2);
    assert_eq!(market.take_fills(), [(3, 100, 2, 2)]);
    // Nothing is left at 100, so an offer there locks nothing.
    market.rest(4, ASK, 100, 1);
    let locks = Err(RejectReason::PostOnlyWouldCross);
    assert_eq!(market.submit(5, ASK, 99, 1, TimeInForce::PostOnly), locks);
    // An unrelated command does not put the shares back on offer...
    market.add(13, ASK, 120, 1);
    assert!(market.fills.is_empty());
    // ... and neither does the reduction: 5 remain, all of them taken.
    market.modify(11, 100, 5);
    assert!(market.fills.is_empty());
    market.add(14, BID, 100, 1);
    assert_eq!(market.take_fills(), [(4, 100, 1, 0)]);
}

/// The one walk over the makers against the plain way: one order after the
/// other, each taking what the ones before have left.
#[test]
fn one_unlock_releases_many_orders_in_order() {
    const ORDERS: u64 = 20_000;
    let mut rng = SimRng::new(3);
    for side in [BID, ASK] {
        let sign = if side == BID { 1 } else { -1 };
        let mut market = Market::new(FillModel::ExactL3Fifo);
        let mut events = Vec::new();
        let mut report = |market: &mut Market, command: Command| {
            events.clear();
            market.book.apply_delta(command, &mut events).unwrap();
            let (tracker, fills) = (&mut market.tracker, &mut market.fills);
            tracker.apply(&command, &events, &market.book, fills);
        };
        let order = |id, side, price, qty| {
            Command::Add(NewOrder {
                order_id: OrderId(id),
                trader_id: TraderId(0),
                side,
                price: Price(price),
                qty: Qty(qty),
                tif: TimeInForce::Gtc,
                stp: StpMode::None,
                timestamp: Timestamp(0),
            })
        };
        // Our orders at 40 prices, then a book that is locked at a price worse than
        // all of them, with makers at 60 prices.
        let mut expected = Vec::new();
        for id in 1..=ORDERS {
            let price = 1_000 + sign * rng.below(40) as i64;
            let qty = 1 + rng.below(5);
            let tif = TimeInForce::Gtc;
            market.submit(id, side, price, qty, tif).unwrap();
            expected.push((id, price, qty));
        }
        let locker = 1_000_000;
        let lock = 1_000 - sign * 20;
        report(&mut market, order(locker, side, lock, 1));
        report(&mut market, order(3_000_000, side.opposite(), lock, 7));
        for maker in 0..600 {
            let price = 1_000 + sign * (rng.below(60) as i64 - 20);
            let qty = 1 + rng.below(200);
            let command = order(2_000_000 + maker, side.opposite(), price, qty);
            report(&mut market, command);
        }
        assert!(market.book.is_locked() && market.fills.is_empty());

        // By price, then by arrival.
        expected.sort_by_key(|&(id, price, _)| (-sign * price, id));
        let makers: Vec<_> = market
            .book
            .l2_snapshot(side.opposite(), 1_000)
            .iter()
            .flat_map(|level| market.book.orders_at(side.opposite(), level.price))
            .collect();
        let mut taken = vec![0; makers.len()];
        for &(_, limit, mut wanted) in &expected {
            for (maker, taken) in makers.iter().zip(&mut taken) {
                if !is_marketable(side, Price(limit), maker.price) {
                    break;
                }
                let take = wanted.min(maker.qty.0 - *taken);
                *taken += take;
                wanted -= take;
            }
        }
        let some = taken.iter().zip(&makers);
        assert!(some.clone().any(|(&t, m)| t == m.qty.0) && some.clone().any(|(&t, _)| t == 0));

        let order_id = OrderId(locker);
        report(&mut market, Command::Cancel { order_id });
        let filled: Vec<_> = expected.iter().map(|&(i, p, q)| (i, p, q, 0)).collect();
        assert_eq!(market.take_fills(), filled);
        assert!(!market.tracker.has_resting());
        for (maker, &taken) in makers.iter().zip(&taken) {
            let depleted = market.tracker.orders.get(maker.order_id).unwrap().depleted;
            assert_eq!(depleted, taken, "{maker:?}");
        }
        let depleted = taken.iter().filter(|&&t| t > 0).count();
        assert_eq!(market.tracker.depleted_orders, depleted);
    }
}

/// Random flow with probe orders: the quantity ahead must always be that of the
/// historical orders that were there first and have not lost their place.
#[test]
fn quantity_ahead_matches_the_book() {
    let config = SyntheticConfig {
        seed: 77,
        target_resting: 200,
        count: 60_000,
        ..SyntheticConfig::default()
    };
    let mut rng = SimRng::new(5);
    let mut market = Market::new(FillModel::ExactL3Fifo);
    market.book.recenter(Price(98_000));
    let mut ahead: Vec<(OrderId, HashSet<OrderId>)> = Vec::new();
    let (mut checks, mut fills) = (0, 0);
    let mut next_id = 1 << 63;
    for record in SyntheticFeed::new(config).unwrap() {
        let command = record.event().unwrap().command().unwrap();
        let mut events = Vec::new();
        market.book.process(command, &mut events).unwrap();
        if let Event::Modified {
            order_id,
            lost_priority: true,
            ..
        } = events[0]
        {
            for (_, orders) in &mut ahead {
                orders.remove(&order_id);
            }
        }
        market
            .tracker
            .apply(&command, &events, &market.book, &mut market.fills);
        fills += market.fills.len();
        market.fills.clear();

        let side = if rng.below(2) == 0 { BID } else { ASK };
        // Otherwise all probes end up deep in the book, where nothing trades.
        if rng.below(50) == 0 {
            if let Some(order) = market.tracker.resting(side).last().copied() {
                market.tracker.cancel(order.order_id);
            }
        }
        let count = market.tracker.resting(BID).len() + market.tracker.resting(ASK).len();
        if count < 6 {
            let levels = market.book.l2_snapshot(side, 4);
            if !levels.is_empty() {
                let price = levels[rng.below(levels.len() as u64) as usize].price;
                next_id += 1;
                let there = market.book.orders_at(side, price).map(|o| o.order_id);
                ahead.push((OrderId(next_id), there.collect()));
                market.rest(next_id, side, price.0, 1 + rng.below(50));
            }
        }
        for side in [BID, ASK] {
            for order in market.tracker.resting(side) {
                let (_, orders) = ahead.iter().find(|(id, _)| *id == order.order_id).unwrap();
                let expected: u64 = market
                    .book
                    .orders_at(side, order.price)
                    .filter(|o| orders.contains(&o.order_id))
                    .map(|o| o.qty.0)
                    .sum();
                assert_eq!(order.qty_ahead, expected);
                checks += 1;
            }
        }
        if ahead.len() > 100 {
            let live: HashSet<_> = [BID, ASK]
                .iter()
                .flat_map(|&s| market.tracker.resting(s).iter().map(|o| o.order_id))
                .collect();
            ahead.retain(|(id, _)| live.contains(id));
        }
    }
    assert!(checks > 100_000 && fills > 500, "{checks} {fills}");
    // The tracker's map mirrors the book.
    assert_eq!(market.tracker.orders.len(), market.book.order_count());
}
