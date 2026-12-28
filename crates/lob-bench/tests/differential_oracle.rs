//! Differential fuzzing of `lob_core::OrderBook` against a naive L3 oracle.
//!
//! The oracle is written from RFC 0001 section 1.5 and the documented contract
//! of `OrderBook::process`, using nothing but standard collections. Seeded
//! random operations run against both; after every single one, the result, the
//! emitted events and the entire observable state must agree.
//!
//! A failure is shrunk and reported with its seed. To replay one seed, or to
//! fuzz for longer:
//!
//! ```sh
//! ORACLE_SEED=17 cargo test -p lob-bench --test differential_oracle
//! ORACLE_STEPS=200000 cargo test --release -p lob-bench --test differential_oracle
//! ```

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};

use lob_bench::rng::XorShift;
use lob_core::{
    CancelReason, CapacityPolicy, Command, Event, L2Level, NewOrder, OrderBook, OrderId, Price,
    Qty, RejectReason, Side, StpMode, TimeInForce, Timestamp, TraderId, LADDER_TICKS, PAGE_SIZE,
};

// ---------------------------------------------------------------------------
// Oracle
// ---------------------------------------------------------------------------

type Levels = BTreeMap<Price, VecDeque<NewOrder>>;

/// The reference book. A level exists iff its queue is non-empty.
#[derive(Default)]
struct Oracle {
    bids: Levels,
    asks: Levels,
    /// Where each resting order is queued.
    location: HashMap<OrderId, (Side, Price)>,
    /// Most orders that may rest, if limited.
    capacity: Option<usize>,
}

/// One maker an incoming order would run into, and what would happen to it.
enum Step {
    Fill { maker: NewOrder, qty: u64 },
    CancelMaker { maker: NewOrder },
}

/// Everything an incoming order would do to the opposite side. Working it out
/// first, without touching the book, is what makes rejections side-effect free.
struct Plan {
    steps: Vec<Step>,
    /// Quantity left once matching ends.
    remaining: u64,
    /// Self-trade prevention ended matching and cancels the remainder.
    stopped_by_stp: bool,
}

impl Oracle {
    fn new(capacity: Option<usize>) -> Self {
        Self {
            capacity,
            ..Self::default()
        }
    }

    fn levels(&self, side: Side) -> &Levels {
        match side {
            Side::Bid => &self.bids,
            Side::Ask => &self.asks,
        }
    }

    fn levels_mut(&mut self, side: Side) -> &mut Levels {
        match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        }
    }

    /// Levels of one side, best price first.
    fn best_first(
        &self,
        side: Side,
    ) -> Box<dyn Iterator<Item = (&Price, &VecDeque<NewOrder>)> + '_> {
        match side {
            Side::Bid => Box::new(self.bids.iter().rev()),
            Side::Ask => Box::new(self.asks.iter()),
        }
    }

    fn best(&self, side: Side) -> Option<Price> {
        self.best_first(side).next().map(|(price, _)| *price)
    }

    fn order(&self, id: OrderId) -> Option<NewOrder> {
        let (side, price) = self.location.get(&id)?;
        let queue = &self.levels(*side)[price];
        Some(*queue.iter().find(|order| order.order_id == id).unwrap())
    }

    fn process(&mut self, command: Command) -> Result<Vec<Event>, RejectReason> {
        match command {
            Command::Add(order) => self.add(order),
            Command::Cancel { order_id } => {
                if order_id == OrderId(0) {
                    return Err(RejectReason::InvalidOrderId);
                }
                let order = self.order(order_id).ok_or(RejectReason::OrderNotFound)?;
                self.remove(order_id);
                Ok(vec![canceled(&order, order.qty.0, CancelReason::User)])
            }
            Command::Modify {
                order_id,
                new_price,
                new_qty,
                timestamp,
            } => self.modify(order_id, new_price, new_qty, timestamp),
        }
    }

    fn add(&mut self, order: NewOrder) -> Result<Vec<Event>, RejectReason> {
        check_fields(order.order_id, order.price, order.qty)?;
        if self.location.contains_key(&order.order_id) {
            return Err(RejectReason::DuplicateOrderId);
        }
        if order.tif == TimeInForce::PostOnly && self.would_cross(order.side, order.price) {
            return Err(RejectReason::PostOnlyWouldCross);
        }
        let plan = self.plan(&order);
        if order.tif == TimeInForce::Fok && plan.remaining > 0 {
            return Err(RejectReason::FokInsufficientLiquidity);
        }
        let rests = plan.remaining > 0 && !plan.stopped_by_stp && order.tif != TimeInForce::Ioc;
        if rests {
            self.check_level_total(&order, plan.remaining)?;
            let makers_gone = plan
                .steps
                .iter()
                .filter(|step| match step {
                    Step::Fill { maker, qty } => *qty == maker.qty.0,
                    Step::CancelMaker { .. } => true,
                })
                .count();
            let resting = self.location.len() - makers_gone + 1;
            if self.capacity.is_some_and(|capacity| resting > capacity) {
                return Err(RejectReason::BookFull);
            }
        }

        let mut events = vec![Event::Accepted {
            order_id: order.order_id,
        }];
        self.execute(&order, &plan, &mut events);
        if rests {
            self.rest(NewOrder {
                qty: Qty(plan.remaining),
                ..order
            });
        } else if plan.remaining > 0 {
            let reason = if plan.stopped_by_stp {
                CancelReason::SelfTrade
            } else {
                CancelReason::IocRemainder
            };
            events.push(canceled(&order, plan.remaining, reason));
        }
        Ok(events)
    }

    fn modify(
        &mut self,
        order_id: OrderId,
        new_price: Price,
        new_qty: Qty,
        timestamp: Timestamp,
    ) -> Result<Vec<Event>, RejectReason> {
        check_fields(order_id, new_price, new_qty)?;
        let old = self.order(order_id).ok_or(RejectReason::OrderNotFound)?;
        let lost_priority = new_price != old.price || new_qty > old.qty;
        let mut events = vec![Event::Modified {
            order_id,
            new_price,
            new_qty,
            lost_priority,
        }];
        if !lost_priority {
            let queue = self.levels_mut(old.side).get_mut(&old.price).unwrap();
            let resting = queue.iter_mut().find(|order| order.order_id == order_id);
            resting.unwrap().qty = new_qty;
            return Ok(events);
        }

        if old.tif == TimeInForce::PostOnly && self.would_cross(old.side, new_price) {
            return Err(RejectReason::PostOnlyWouldCross);
        }
        let incoming = NewOrder {
            price: new_price,
            qty: new_qty,
            timestamp,
            ..old
        };
        let plan = self.plan(&incoming);
        let rests = plan.remaining > 0 && !plan.stopped_by_stp;
        if rests {
            self.check_level_total(&incoming, plan.remaining)?;
        }
        self.remove(order_id);
        self.execute(&incoming, &plan, &mut events);
        if rests {
            self.rest(NewOrder {
                qty: Qty(plan.remaining),
                ..incoming
            });
        } else if plan.remaining > 0 {
            events.push(canceled(&incoming, plan.remaining, CancelReason::SelfTrade));
        }
        Ok(events)
    }

    fn would_cross(&self, side: Side, price: Price) -> bool {
        self.best(side.opposite())
            .is_some_and(|best| reaches(side, price, best))
    }

    fn plan(&self, taker: &NewOrder) -> Plan {
        let mut plan = Plan {
            steps: Vec::new(),
            remaining: taker.qty.0,
            stopped_by_stp: false,
        };
        let makers = self
            .best_first(taker.side.opposite())
            .take_while(|(price, _)| reaches(taker.side, taker.price, **price))
            .flat_map(|(_, queue)| queue);
        for &maker in makers {
            if plan.remaining == 0 {
                break;
            }
            if maker.trader_id == taker.trader_id {
                match taker.stp {
                    StpMode::None => {}
                    StpMode::CancelNewest => {
                        plan.stopped_by_stp = true;
                        break;
                    }
                    StpMode::CancelOldest => {
                        plan.steps.push(Step::CancelMaker { maker });
                        continue;
                    }
                    StpMode::CancelBoth => {
                        plan.steps.push(Step::CancelMaker { maker });
                        plan.stopped_by_stp = true;
                        break;
                    }
                }
            }
            let qty = plan.remaining.min(maker.qty.0);
            plan.steps.push(Step::Fill { maker, qty });
            plan.remaining -= qty;
        }
        plan
    }

    fn execute(&mut self, taker: &NewOrder, plan: &Plan, events: &mut Vec<Event>) {
        for step in &plan.steps {
            match step {
                Step::Fill { maker, qty } => {
                    if *qty == maker.qty.0 {
                        self.remove(maker.order_id);
                    } else {
                        let queue = self.levels_mut(maker.side).get_mut(&maker.price).unwrap();
                        queue.front_mut().unwrap().qty.0 -= qty;
                    }
                    events.push(Event::Trade {
                        maker_id: maker.order_id,
                        taker_id: taker.order_id,
                        price: maker.price,
                        qty: Qty(*qty),
                        aggressor_side: taker.side,
                    });
                }
                Step::CancelMaker { maker } => {
                    self.remove(maker.order_id);
                    events.push(canceled(maker, maker.qty.0, CancelReason::SelfTrade));
                }
            }
        }
    }

    /// A level's total must fit in `u64` once `order` has joined it (and, if it
    /// is being modified, left its old place).
    fn check_level_total(&self, order: &NewOrder, qty: u64) -> Result<(), RejectReason> {
        let queue = self.levels(order.side).get(&order.price);
        let others = queue
            .into_iter()
            .flatten()
            .filter(|other| other.order_id != order.order_id)
            .map(|other| u128::from(other.qty.0))
            .sum::<u128>();
        if others + u128::from(qty) > u128::from(u64::MAX) {
            return Err(RejectReason::InvalidQty);
        }
        Ok(())
    }

    fn rest(&mut self, order: NewOrder) {
        self.location
            .insert(order.order_id, (order.side, order.price));
        self.levels_mut(order.side)
            .entry(order.price)
            .or_default()
            .push_back(order);
    }

    fn remove(&mut self, id: OrderId) {
        let (side, price) = self.location.remove(&id).unwrap();
        let levels = self.levels_mut(side);
        let queue = levels.get_mut(&price).unwrap();
        queue.retain(|order| order.order_id != id);
        if queue.is_empty() {
            levels.remove(&price);
        }
    }
}

fn check_fields(id: OrderId, price: Price, qty: Qty) -> Result<(), RejectReason> {
    if id == OrderId(0) {
        return Err(RejectReason::InvalidOrderId);
    }
    if price == Price::INVALID {
        return Err(RejectReason::InvalidPrice);
    }
    if qty == Qty(0) {
        return Err(RejectReason::InvalidQty);
    }
    Ok(())
}

/// Whether an order on `side` limited to `limit` accepts trading at `price`.
fn reaches(side: Side, limit: Price, price: Price) -> bool {
    match side {
        Side::Bid => price <= limit,
        Side::Ask => price >= limit,
    }
}

fn canceled(order: &NewOrder, remaining: u64, reason: CancelReason) -> Event {
    Event::Canceled {
        order_id: order.order_id,
        remaining_qty: Qty(remaining),
        reason,
    }
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum Op {
    Process(Command),
    Recenter(Price),
}

/// Where the generated prices lie.
#[derive(Debug, Clone, Copy)]
enum Prices {
    /// Within a few ticks of the mid.
    NearTouch,
    /// Mostly near the mid, but often around the edges of the dense window,
    /// thousands of ticks outside of it, or at the limits of `i64`.
    DeepBook,
}

const TICKS: i64 = LADDER_TICKS as i64;
/// First price of the dense window. The market sits in the middle of it.
const BASE: i64 = 100_000;
const MID: i64 = BASE + TICKS / 2;
/// Ids are drawn from `0..=MAX_ID` regardless of which orders are resting. That
/// yields plenty of duplicate, unknown and reused ids, and since no operation
/// depends on an earlier one, any subset of a failing sequence can be replayed.
const MAX_ID: u64 = 120;

fn random_price(rng: &mut XorShift, prices: Prices) -> Price {
    if rng.one_in(100) {
        return Price::INVALID;
    }
    let near = MID + rng.between(-6, 6);
    Price(match prices {
        Prices::NearTouch => near,
        Prices::DeepBook => match rng.below(10) {
            0..=4 => near,
            5 | 6 => rng.pick(&[BASE, BASE + TICKS]) + rng.between(-2, 2),
            7 | 8 => MID + rng.between(-3 * TICKS, 3 * TICKS),
            _ => rng.pick(&[i64::MIN + 1, i64::MIN + 2, -1, 0, i64::MAX - 1, i64::MAX]),
        },
    })
}

fn random_qty(rng: &mut XorShift) -> Qty {
    Qty(match rng.below(100) {
        0 => 0,
        // Big enough to overflow a level's total.
        1 => u64::MAX - rng.below(3),
        2 => u64::MAX / 2,
        // Big enough to sweep several levels.
        3..=12 => rng.below(150) + 1,
        _ => rng.below(12) + 1,
    })
}

fn random_op(rng: &mut XorShift, prices: Prices, step: usize) -> Op {
    if rng.one_in(150) {
        return Op::Recenter(Price(match rng.below(8) {
            // Back to normal, so that the dense window stays the common case.
            0..=2 => BASE,
            // The market straddles an edge of the window.
            3 | 4 => MID + rng.between(-8, 8) - rng.pick(&[0, TICKS]),
            5 => rng.pick(&[
                i64::MIN,
                i64::MIN + 1,
                i64::MAX - TICKS,
                i64::MAX - 5,
                i64::MAX,
            ]),
            // The market is usually outside of the window altogether.
            _ => MID + rng.between(-3 * TICKS, 3 * TICKS),
        }));
    }
    // Id 0 comes up about once in 120 draws, which is what we want.
    let order_id = OrderId(rng.below(MAX_ID + 1));
    let timestamp = Timestamp(step as u64);
    Op::Process(match rng.below(100) {
        0..=59 => Command::Add(NewOrder {
            order_id,
            // Few traders, so that self-trades are common.
            trader_id: TraderId(rng.below(4) as u32),
            side: rng.pick(&[Side::Bid, Side::Ask]),
            price: random_price(rng, prices),
            qty: random_qty(rng),
            tif: rng.pick(&[
                TimeInForce::Gtc,
                TimeInForce::Gtc,
                TimeInForce::Gtc,
                TimeInForce::PostOnly,
                TimeInForce::PostOnly,
                TimeInForce::Ioc,
                TimeInForce::Fok,
            ]),
            stp: rng.pick(&[
                StpMode::None,
                StpMode::CancelNewest,
                StpMode::CancelOldest,
                StpMode::CancelBoth,
            ]),
            timestamp,
        }),
        60..=74 => Command::Cancel { order_id },
        _ => Command::Modify {
            order_id,
            new_price: random_price(rng, prices),
            new_qty: random_qty(rng),
            timestamp,
        },
    })
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

/// How often each interesting situation came up, to prove it was tested.
#[derive(Default)]
struct Coverage(BTreeMap<String, u64>);

impl Coverage {
    fn hit(&mut self, what: impl Into<String>) {
        *self.0.entry(what.into()).or_default() += 1;
    }

    fn observe(
        &mut self,
        book: &OrderBook,
        command: Command,
        result: &Result<Vec<Event>, RejectReason>,
    ) {
        let name = match command {
            Command::Add(order) => format!("{:?}", order.tif),
            Command::Cancel { .. } => "Cancel".into(),
            Command::Modify { .. } => "Modify".into(),
        };
        match result {
            Err(reason) => self.hit(format!("{name}: {reason:?}")),
            Ok(events) => {
                self.hit(format!("{name}: ok"));
                for event in events {
                    match (event, command) {
                        (Event::Trade { .. }, _) => self.hit(format!("{name}: trade")),
                        (
                            Event::Canceled {
                                reason: CancelReason::SelfTrade,
                                ..
                            },
                            Command::Add(order),
                        ) => self.hit(format!("{name}: {:?}", order.stp)),
                        (Event::Canceled { reason, .. }, _) => {
                            self.hit(format!("{name}: {reason:?}"));
                        }
                        (Event::Modified { lost_priority, .. }, _) => {
                            self.hit(format!("{name}: lost_priority={lost_priority}"));
                        }
                        (Event::Accepted { .. }, _) => {}
                    }
                }
            }
        }
        // A best price outside the dense window, on either side of it.
        let base = i128::from(book.base_price().0);
        let window = base..base + i128::from(TICKS);
        for (side, best) in [("bid", book.best_bid()), ("ask", book.best_ask())] {
            if let Some(Price(best)) = best {
                if !window.contains(&i128::from(best)) {
                    let place = if i128::from(best) < base {
                        "below"
                    } else {
                        "above"
                    };
                    self.hit(format!("best {side} {place} window"));
                }
            }
        }
    }

    fn assert_hit(&self, expected: &[&str]) {
        for what in expected {
            assert!(
                self.0.contains_key(*what),
                "never tested: {what}\n{:#?}",
                self.0
            );
        }
    }
}

/// Fails with a description of the first difference, if any.
macro_rules! same {
    ($book:expr, $oracle:expr, $($what:tt)+) => {{
        let (book, oracle) = ($book, $oracle);
        if book != oracle {
            return Err(format!("{}\n    book: {book:?}\n  oracle: {oracle:?}", format!($($what)+)));
        }
    }};
}

/// Compares everything observable about the two books.
fn compare_state(book: &OrderBook, oracle: &Oracle, max_id: u64) -> Result<(), String> {
    same!(book.best_bid(), oracle.best(Side::Bid), "best_bid");
    same!(book.best_ask(), oracle.best(Side::Ask), "best_ask");
    same!(book.order_count(), oracle.location.len(), "order_count");
    for side in [Side::Bid, Side::Ask] {
        let levels: Vec<L2Level> = oracle
            .best_first(side)
            .map(|(&price, queue)| L2Level {
                price,
                qty: Qty(queue.iter().map(|order| order.qty.0).sum()),
                order_count: queue.len() as u32,
            })
            .collect();
        same!(
            book.l2_snapshot(side, usize::MAX),
            levels,
            "l2_snapshot({side:?})"
        );
        for (&price, queue) in oracle.levels(side) {
            let fifo: VecDeque<NewOrder> = book.orders_at(side, price).collect();
            same!(&fifo, queue, "orders_at({side:?}, {price:?})");
        }
    }
    // Look every id up, so that departed orders are seen to be gone.
    let mut resting = HashMap::new();
    for queue in oracle.bids.values().chain(oracle.asks.values()) {
        resting.extend(queue.iter().map(|order| (order.order_id, *order)));
    }
    for id in (0..=max_id).map(OrderId) {
        same!(book.order(id), resting.get(&id).copied(), "order({id:?})");
    }
    Ok(())
}

/// The book under test and the oracle, fed the same commands.
struct Pair {
    book: OrderBook,
    oracle: Oracle,
    events: Vec<Event>,
}

impl Pair {
    fn new(policy: CapacityPolicy, oracle_capacity: Option<usize>) -> Self {
        Self {
            book: OrderBook::with_base_price(policy, Price(BASE)).unwrap(),
            oracle: Oracle::new(oracle_capacity),
            events: Vec::new(),
        }
    }

    /// Runs one command on both and compares its direct output.
    fn process(&mut self, command: Command) -> Result<Result<Vec<Event>, RejectReason>, String> {
        self.events.clear();
        let actual = self.book.process(command, &mut self.events);
        let expected = self.oracle.process(command);
        same!(
            actual,
            expected.as_ref().map(|_| ()).map_err(|e| *e),
            "result"
        );
        let expected_events = expected.as_deref().unwrap_or_default();
        same!(self.events.as_slice(), expected_events, "events");
        Ok(expected)
    }

    fn apply(&mut self, op: Op, coverage: &mut Coverage) -> Result<(), String> {
        match op {
            Op::Process(command) => {
                let result = self.process(command)?;
                coverage.observe(&self.book, command, &result);
            }
            Op::Recenter(base) => {
                self.book.recenter(base);
                same!(self.book.base_price(), base, "base_price");
                coverage.hit("Recenter");
            }
        }
        compare_state(&self.book, &self.oracle, MAX_ID)
    }
}

/// How to set up both books. The capacities are equal except in the test that
/// checks that a difference is noticed.
#[derive(Debug, Clone, Copy)]
struct Setup {
    policy: CapacityPolicy,
    oracle_capacity: Option<usize>,
}

impl Setup {
    fn new(policy: CapacityPolicy) -> Self {
        let oracle_capacity = match policy {
            CapacityPolicy::Fixed(capacity) => Some(capacity),
            CapacityPolicy::Growable { .. } => None,
        };
        Self {
            policy,
            oracle_capacity,
        }
    }
}

/// Runs `ops`, returning the index of the first diverging one and what differed.
/// A panic in the book counts as a divergence.
fn run(setup: Setup, ops: &[Op], coverage: &mut Coverage) -> Result<(), (usize, String)> {
    let mut pair = Pair::new(setup.policy, setup.oracle_capacity);
    for (step, &op) in ops.iter().enumerate() {
        match catch_unwind(AssertUnwindSafe(|| pair.apply(op, coverage))) {
            Ok(outcome) => outcome.map_err(|difference| (step, difference))?,
            Err(panic) => {
                let message = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(ToString::to_string))
                    .unwrap_or_default();
                return Err((step, format!("panicked: {message}")));
            }
        }
    }
    Ok(())
}

/// Drops operations, in ever smaller chunks, for as long as the rest still
/// fails. The result fails, and removing any one operation makes it pass.
fn shrink(setup: Setup, mut ops: Vec<Op>) -> (Vec<Op>, String) {
    let fails = |ops: &[Op]| run(setup, ops, &mut Coverage::default()).err();
    let (step, mut difference) = fails(&ops).expect("only failing sequences are shrunk");
    ops.truncate(step + 1);
    let mut chunk = ops.len().div_ceil(2);
    loop {
        let mut removed_any = false;
        let mut start = 0;
        while start < ops.len() {
            let mut candidate = ops.clone();
            candidate.drain(start..(start + chunk).min(ops.len()));
            if let Some((step, why)) = fails(&candidate) {
                candidate.truncate(step + 1);
                (ops, difference) = (candidate, why);
                removed_any = true;
            } else {
                start += chunk;
            }
        }
        if chunk > 1 {
            chunk = chunk.div_ceil(2);
        } else if !removed_any {
            return (ops, difference);
        }
    }
}

fn env_number(name: &str) -> Option<u64> {
    let value = std::env::var(name).ok()?;
    Some(
        value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a number")),
    )
}

/// Fuzzes with several seeds and checks that nothing in `expected` was missed.
fn fuzz(policy: CapacityPolicy, prices: Prices, expected: &[&str]) {
    let steps = env_number("ORACLE_STEPS").unwrap_or(8_000) as usize;
    let only_seed = env_number("ORACLE_SEED");
    let seeds = only_seed.map_or(1..=8, |seed| seed..=seed);
    let setup = Setup::new(policy);
    let mut coverage = Coverage::default();
    for seed in seeds {
        let mut rng = XorShift::new(seed);
        let ops: Vec<Op> = (0..steps)
            .map(|step| random_op(&mut rng, prices, step))
            .collect();
        if let Err((step, difference)) = run(setup, &ops, &mut coverage) {
            println!(
                "ORACLE_SEED={seed} ({setup:?}, {prices:?}) diverged at step {step}: {difference}"
            );
            println!("shrinking...");
            let (minimal, difference) = shrink(setup, ops);
            panic!(
                "book and oracle diverge: ORACLE_SEED={seed}, {setup:?}, {prices:?}, step {step}\n\
                 minimal reproduction, base price {BASE}: {minimal:#?}\n{difference}"
            );
        }
    }
    if only_seed.is_none() {
        coverage.assert_hit(COMMON);
        coverage.assert_hit(expected);
    }
}

/// Situations every fuzzing configuration has to reach.
const COMMON: &[&str] = &[
    "Gtc: ok",
    "Gtc: trade",
    "Gtc: InvalidOrderId",
    "Gtc: DuplicateOrderId",
    "Gtc: InvalidPrice",
    "Gtc: InvalidQty",
    "Gtc: CancelNewest",
    "Gtc: CancelOldest",
    "Gtc: CancelBoth",
    "Ioc: trade",
    "Ioc: IocRemainder",
    "Ioc: CancelNewest",
    "Ioc: CancelOldest",
    "Ioc: CancelBoth",
    "Fok: trade",
    "Fok: CancelOldest",
    "Fok: FokInsufficientLiquidity",
    "PostOnly: ok",
    "PostOnly: PostOnlyWouldCross",
    "Cancel: User",
    "Cancel: InvalidOrderId",
    "Cancel: OrderNotFound",
    "Modify: lost_priority=false",
    "Modify: lost_priority=true",
    "Modify: trade",
    "Modify: SelfTrade",
    "Modify: InvalidOrderId",
    "Modify: InvalidPrice",
    "Modify: InvalidQty",
    "Modify: OrderNotFound",
    "Modify: PostOnlyWouldCross",
    "Recenter",
    "best bid below window",
    "best bid above window",
    "best ask below window",
    "best ask above window",
];

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Starts with a minimal `OrderIndex`, so that it has to grow along the way.
const GROWABLE: CapacityPolicy = CapacityPolicy::Growable {
    initial_capacity: 1,
};
/// Small enough to be full much of the time.
const FIXED: CapacityPolicy = CapacityPolicy::Fixed(12);

#[test]
fn growable_near_touch() {
    fuzz(GROWABLE, Prices::NearTouch, &[]);
}

#[test]
fn growable_deep_book() {
    fuzz(GROWABLE, Prices::DeepBook, &[]);
}

#[test]
fn fixed_near_touch() {
    fuzz(
        FIXED,
        Prices::NearTouch,
        &["Gtc: BookFull", "PostOnly: BookFull"],
    );
}

#[test]
fn fixed_deep_book() {
    fuzz(
        FIXED,
        Prices::DeepBook,
        &["Gtc: BookFull", "PostOnly: BookFull"],
    );
}

/// More resting orders than fit in two slab pages. The full comparison is too
/// slow to run every time on a book this size, so each command is checked by
/// its output and BBO, and the entire state every few thousand commands.
#[test]
fn growable_across_pages() {
    const SEED: u64 = 99;
    let target = 2 * PAGE_SIZE + 1000;
    let mut rng = XorShift::new(SEED);
    let mut pair = Pair::new(CapacityPolicy::default(), None);
    let mut next_id = 1;
    let mut step = 0;
    while pair.book.order_count() < target {
        step += 1;
        let fresh = rng.below(10) < 8;
        let order_id = OrderId(if fresh {
            next_id
        } else {
            rng.below(next_id) + 1
        });
        next_id += u64::from(fresh);
        let side = rng.pick(&[Side::Bid, Side::Ask]);
        // Overlapping by a tick, so that some orders cross. The spread over
        // hundreds of levels keeps the oracle's queues short.
        let offset = rng.between(-1, 1500);
        let price = Price(if side == Side::Bid {
            MID - offset
        } else {
            MID + offset
        });
        let qty = Qty(rng.below(20) + 1);
        let command = if fresh {
            Command::Add(NewOrder {
                order_id,
                trader_id: TraderId(rng.below(50) as u32),
                side,
                price,
                qty,
                tif: TimeInForce::Gtc,
                stp: StpMode::CancelOldest,
                timestamp: Timestamp(step),
            })
        } else if rng.one_in(2) {
            Command::Cancel { order_id }
        } else {
            Command::Modify {
                order_id,
                new_price: price,
                new_qty: qty,
                timestamp: Timestamp(step),
            }
        };
        let check = |pair: &mut Pair| {
            // Rejected or not, both agreed.
            let _ = pair.process(command)?;
            same!(
                pair.book.best_bid(),
                pair.oracle.best(Side::Bid),
                "best_bid"
            );
            same!(
                pair.book.best_ask(),
                pair.oracle.best(Side::Ask),
                "best_ask"
            );
            if step % 8192 == 0 || pair.book.order_count() == target {
                compare_state(&pair.book, &pair.oracle, next_id)?;
            }
            Ok(())
        };
        if let Err(difference) = check(&mut pair) {
            panic!("seed {SEED}, step {step}, {command:?}: {difference}");
        }
    }
    assert!(pair.book.capacity() > 2 * PAGE_SIZE);
}

/// The harness itself must notice and shrink a difference: here the oracle has
/// room for one order more than the book.
#[test]
fn divergence_is_detected_and_shrunk() {
    let setup = Setup {
        policy: CapacityPolicy::Fixed(3),
        oracle_capacity: Some(4),
    };
    let mut rng = XorShift::new(1);
    let ops: Vec<Op> = (0..500)
        .map(|step| random_op(&mut rng, Prices::NearTouch, step))
        .collect();
    let (minimal, difference) = shrink(setup, ops);
    assert!(difference.starts_with("result"), "{difference}");
    assert!(difference.contains("BookFull"), "{difference}");
    // Three orders fill the book, the fourth is refused.
    assert_eq!(minimal.len(), 4, "{minimal:#?}");
}
