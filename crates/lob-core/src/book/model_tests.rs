//! Property tests against a deliberately naive reference book.

use proptest::prelude::*;

use super::*;
use crate::types::TraderId;

/// Reference book: resting orders in one `Vec`, in priority order within each
/// price. Commands run on a copy that is thrown away on rejection, so capacity
/// and overflow are judged on the *final* state rather than predicted up front
/// like the real book does.
#[derive(Clone)]
struct Model {
    resting: Vec<NewOrder>,
    capacity: usize,
}

impl Model {
    fn process(&mut self, cmd: Command) -> Result<Vec<Event>, RejectReason> {
        let mut next = self.clone();
        let mut events = Vec::new();
        next.apply(cmd, &mut events)?;
        for o in &next.resting {
            let same = next.resting.iter();
            let same = same.filter(|p| (p.side, p.price) == (o.side, o.price));
            if same.map(|p| u128::from(p.qty.0)).sum::<u128>() > u128::from(u64::MAX) {
                return Err(RejectReason::InvalidQty);
            }
        }
        if next.resting.len() > next.capacity {
            return Err(RejectReason::BookFull);
        }
        *self = next;
        Ok(events)
    }

    fn apply(&mut self, cmd: Command, events: &mut Vec<Event>) -> Result<(), RejectReason> {
        let (id, price, qty) = match cmd {
            Command::Add(o) => (o.order_id, o.price, o.qty),
            Command::Cancel { order_id } => (order_id, Price(0), Qty(1)),
            Command::Modify {
                order_id,
                new_price,
                new_qty,
                ..
            } => (order_id, new_price, new_qty),
        };
        if id == OrderId(0) {
            return Err(RejectReason::InvalidOrderId);
        }
        if price == Price::INVALID {
            return Err(RejectReason::InvalidPrice);
        }
        if qty == Qty(0) {
            return Err(RejectReason::InvalidQty);
        }
        let found = self.resting.iter().position(|o| o.order_id == id);
        match cmd {
            Command::Add(order) => {
                if found.is_some() {
                    return Err(RejectReason::DuplicateOrderId);
                }
                events.push(Event::Accepted { order_id: id });
                self.take(order, events)
            }
            Command::Cancel { .. } => {
                let at = found.ok_or(RejectReason::OrderNotFound)?;
                self.cancel(at, CancelReason::User, events);
                Ok(())
            }
            Command::Modify { timestamp, .. } => {
                let at = found.ok_or(RejectReason::OrderNotFound)?;
                let keeps = price == self.resting[at].price && qty <= self.resting[at].qty;
                events.push(Event::Modified {
                    order_id: id,
                    new_price: price,
                    new_qty: qty,
                    lost_priority: !keeps,
                });
                if keeps {
                    self.resting[at].qty = qty;
                    return Ok(());
                }
                let old = self.resting.remove(at);
                self.take(
                    NewOrder {
                        price,
                        qty,
                        timestamp,
                        ..old
                    },
                    events,
                )
            }
        }
    }

    fn cancel(&mut self, at: usize, reason: CancelReason, events: &mut Vec<Event>) {
        let gone = self.resting.remove(at);
        events.push(Event::Canceled {
            order_id: gone.order_id,
            remaining_qty: gone.qty,
            reason,
        });
    }

    /// Position of the best crossing maker; the first of equals is the oldest.
    fn best_maker(&self, taker: &NewOrder) -> Option<usize> {
        let sign = |p: Price| match taker.side {
            Side::Bid => i128::from(p.0),
            Side::Ask => -i128::from(p.0),
        };
        let makers = self.resting.iter().enumerate();
        makers
            .filter(|(_, m)| m.side != taker.side && sign(m.price) <= sign(taker.price))
            .min_by_key(|(_, m)| sign(m.price))
            .map(|(at, _)| at)
    }

    fn take(&mut self, mut taker: NewOrder, events: &mut Vec<Event>) -> Result<(), RejectReason> {
        if taker.tif == TimeInForce::PostOnly && self.best_maker(&taker).is_some() {
            return Err(RejectReason::PostOnlyWouldCross);
        }
        let mut discard = (taker.tif == TimeInForce::Ioc).then_some(CancelReason::IocRemainder);
        while taker.qty.0 > 0 {
            let Some(at) = self.best_maker(&taker) else {
                break;
            };
            let maker = self.resting[at];
            if maker.trader_id == taker.trader_id && taker.stp != StpMode::None {
                if matches!(taker.stp, StpMode::CancelOldest | StpMode::CancelBoth) {
                    self.cancel(at, CancelReason::SelfTrade, events);
                }
                if matches!(taker.stp, StpMode::CancelNewest | StpMode::CancelBoth) {
                    discard = Some(CancelReason::SelfTrade);
                    break;
                }
                continue;
            }
            let fill = maker.qty.min(taker.qty);
            events.push(Event::Trade {
                maker_id: maker.order_id,
                taker_id: taker.order_id,
                price: maker.price,
                qty: fill,
                aggressor_side: taker.side,
            });
            taker.qty.0 -= fill.0;
            self.resting[at].qty.0 -= fill.0;
            if self.resting[at].qty.0 == 0 {
                self.resting.remove(at);
            }
        }
        if taker.qty.0 == 0 {
            return Ok(());
        }
        // The copy is discarded, so a killed order leaves no trace.
        if taker.tif == TimeInForce::Fok {
            return Err(RejectReason::FokInsufficientLiquidity);
        }
        match discard {
            Some(reason) => events.push(Event::Canceled {
                order_id: taker.order_id,
                remaining_qty: taker.qty,
                reason,
            }),
            None => self.resting.push(taker),
        }
        Ok(())
    }

    /// Orders of one side in matching order.
    fn queue(&self, side: Side) -> Vec<NewOrder> {
        let mut orders = self.resting.to_vec();
        orders.retain(|o| o.side == side);
        orders.sort_by_key(|o| match side {
            Side::Bid => -i128::from(o.price.0),
            Side::Ask => i128::from(o.price.0),
        });
        orders
    }
}

/// Orders of one side of the real book in matching order.
fn book_queue(book: &OrderBook, side: Side) -> Vec<NewOrder> {
    let levels = book.l2_snapshot(side, usize::MAX);
    let orders = levels.iter().flat_map(|l| book.orders_at(side, l.price));
    orders.collect()
}

#[derive(Debug, Clone)]
enum Op {
    Process(Command),
    Recenter(Price),
}

/// Prices that collide often: a tight cluster inside the window, both window
/// edges, far-away deep prices, and the ends of the `i64` range.
fn price() -> impl Strategy<Value = Price> {
    prop_oneof![
        8 => 98i64..=103,
        2 => -2i64..=2,
        2 => 4093i64..=4098,
        1 => prop::sample::select(vec![-50_000, 50_000]),
        1 => prop::sample::select(vec![i64::MIN + 1, i64::MIN + 2, i64::MAX - 1, i64::MAX]),
    ]
    .prop_map(Price)
}

fn base() -> impl Strategy<Value = Price> {
    prop_oneof![
        3 => 90i64..110,
        2 => -4000i64..10,
        1 => prop::sample::select(vec![i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX, 50_000]),
    ]
    .prop_map(Price)
}

fn qty() -> impl Strategy<Value = Qty> {
    prop_oneof![40 => 1u64..=20, 1 => Just(0), 1 => u64::MAX - 20..=u64::MAX].prop_map(Qty)
}

fn command() -> impl Strategy<Value = Command> {
    use StpMode::*;
    use TimeInForce::*;
    let id = || (0u64..=30).prop_map(OrderId);
    let any_price = || prop_oneof![40 => price(), 1 => Just(Price::INVALID)];
    let ts = || any::<u64>().prop_map(Timestamp);
    let side = prop::sample::select(vec![Side::Bid, Side::Ask]);
    let tif = prop::sample::select(vec![Gtc, Gtc, Gtc, Ioc, Fok, PostOnly]);
    let stp = prop::sample::select(vec![None, CancelNewest, CancelOldest, CancelBoth]);
    let trader = (0u32..3).prop_map(TraderId);
    let add = (id(), trader, side, any_price(), qty(), tif, stp, ts()).prop_map(
        |(order_id, trader_id, side, price, qty, tif, stp, timestamp)| {
            Command::Add(NewOrder {
                order_id,
                trader_id,
                side,
                price,
                qty,
                tif,
                stp,
                timestamp,
            })
        },
    );
    let modify =
        (id(), any_price(), qty(), ts()).prop_map(|(order_id, new_price, new_qty, timestamp)| {
            Command::Modify {
                order_id,
                new_price,
                new_qty,
                timestamp,
            }
        });
    prop_oneof![
        6 => add,
        1 => id().prop_map(|order_id| Command::Cancel { order_id }),
        3 => modify,
    ]
}

fn ops() -> impl Strategy<Value = Vec<Op>> {
    let op = prop_oneof![
        20 => command().prop_map(Op::Process),
        1 => base().prop_map(Op::Recenter),
    ];
    prop::collection::vec(op, 1..150)
}

fn policy() -> impl Strategy<Value = CapacityPolicy> {
    prop_oneof![
        (1usize..12).prop_map(CapacityPolicy::Fixed),
        (0usize..4).prop_map(|initial_capacity| CapacityPolicy::Growable { initial_capacity }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1500))]

    /// Same results, same events and same L3 state after every single command;
    /// rejected commands change and emit nothing.
    #[test]
    fn matches_reference_model(policy in policy(), base in base(), ops in ops()) {
        let mut book = OrderBook::with_base_price(policy, base).unwrap();
        let capacity = match policy {
            CapacityPolicy::Fixed(max) => max,
            CapacityPolicy::Growable { .. } => usize::MAX,
        };
        let mut model = Model { resting: Vec::new(), capacity };
        let mut events = Vec::new();
        for op in ops {
            match op {
                Op::Recenter(base) => {
                    book.recenter(base);
                    prop_assert_eq!(book.base_price(), base);
                    book.check();
                }
                Op::Process(cmd) => {
                    events.clear();
                    let result = book.process(cmd, &mut events);
                    let expected = model.process(cmd);
                    prop_assert_eq!(result, expected.as_ref().map(|_| ()).map_err(|&e| e));
                    prop_assert_eq!(&events, &expected.unwrap_or_default());
                }
            }
            for side in [Side::Bid, Side::Ask] {
                prop_assert_eq!(book_queue(&book, side), model.queue(side));
            }
            if let (Some(bid), Some(ask)) = (book.best_bid(), book.best_ask()) {
                prop_assert!(bid < ask);
            }
        }
        book.check();
    }

    /// Every unit that enters the book is traded, canceled or still resting:
    /// `added + modified delta == 2 * traded + canceled + resting`.
    #[test]
    fn volume_is_conserved(ops in ops()) {
        let mut book = OrderBook::new();
        let mut events = Vec::new();
        let (mut entered, mut traded, mut canceled) = (0i128, 0i128, 0i128);
        for op in ops {
            let Op::Process(cmd) = op else { continue };
            let delta = match cmd {
                Command::Add(order) => i128::from(order.qty.0),
                Command::Cancel { .. } => 0,
                Command::Modify { order_id, new_qty, .. } => {
                    let old = book.order(order_id).map_or(0, |o| o.qty.0);
                    i128::from(new_qty.0) - i128::from(old)
                }
            };
            events.clear();
            if book.process(cmd, &mut events).is_ok() {
                entered += delta;
            }
            for event in &events {
                match *event {
                    Event::Trade { qty, .. } => traded += i128::from(qty.0),
                    Event::Canceled { remaining_qty, .. } => canceled += i128::from(remaining_qty.0),
                    _ => {}
                }
            }
            let sides = [Side::Bid, Side::Ask];
            let levels = sides.iter().flat_map(|&s| book.l2_snapshot(s, usize::MAX));
            let resting: i128 = levels.map(|l| i128::from(l.qty.0)).sum();
            prop_assert_eq!(entered, 2 * traded + canceled + resting);
        }
    }
}

/// The deep fallback is consulted exactly when the guard requires it.
#[test]
fn deep_better_guard_tracks_levels_not_orders() {
    let mut book = OrderBook::new();
    let mut events = Vec::new();
    let bid = |id, price| {
        Command::Add(NewOrder {
            order_id: OrderId(id),
            trader_id: TraderId(0),
            side: Side::Bid,
            price: Price(price),
            qty: Qty(1),
            tif: TimeInForce::Gtc,
            stp: StpMode::None,
            timestamp: Timestamp(0),
        })
    };
    for (id, price) in [(1, 10), (2, 4096), (3, 4096), (4, 9999), (5, -1)] {
        book.process(bid(id, price), &mut events).unwrap();
        book.check();
    }
    for (id, best) in [(2, 9999), (4, 4096), (3, 10), (1, -1)] {
        let order_id = OrderId(id);
        book.process(Command::Cancel { order_id }, &mut events)
            .unwrap();
        assert_eq!(book.best_bid(), Some(Price(best)));
        book.check();
    }
}
