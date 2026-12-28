//! Synthetic near-touch L3 order flow (RFC 0001 section 3).
//!
//! A [`Workload`] is generated up front, so replaying it costs nothing but the
//! engine under test. The generator runs a book of its own to aim cancels,
//! modifies and aggressive orders at orders that are really resting.

use lob_core::{
    CancelReason, CapacityPolicy, Command, Event, NewOrder, OrderBook, OrderId, Price, Qty,
    RejectReason, Side, StpMode, TimeInForce, Timestamp, TraderId, LADDER_TICKS,
};

use crate::rng::XorShift;

/// The generator keeps the number of resting orders at or below this.
pub const MAX_RESTING: usize = 4096;

/// The market starts in the middle of the dense window `[0, LADDER_TICKS)`...
const MID_START: i64 = LADDER_TICKS as i64 / 2;
/// ...and drifts at most this far. Orders rest close enough to the mid that all
/// of them stay inside the window.
const MAX_DRIFT: i64 = 1024;
const TRADERS: u64 = 64;

/// What the generator meant a command to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum Kind {
    PassiveGtc,
    PostOnly,
    Cancel,
    ModifyDown,
    ModifyUp,
    ModifyPrice,
    CrossingGtc,
    Ioc,
    Fok,
    SelfTrade,
}

/// Relative frequencies, in percent.
const MIX: [(Kind, u64); 10] = [
    (Kind::PassiveGtc, 38),
    (Kind::PostOnly, 8),
    (Kind::Cancel, 36),
    (Kind::ModifyDown, 4),
    (Kind::ModifyUp, 2),
    (Kind::ModifyPrice, 4),
    (Kind::CrossingGtc, 3),
    (Kind::Ioc, 2),
    (Kind::Fok, 2),
    (Kind::SelfTrade, 1),
];

/// Outcome counts of a replay. Equal tallies mean equal behavior in aggregate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tally {
    /// Orders accepted.
    pub accepted: u64,
    /// Trades.
    pub trades: u64,
    /// Orders canceled by a `Cancel` command.
    pub user_cancels: u64,
    /// Discarded IOC remainders.
    pub ioc_cancels: u64,
    /// Makers and remainders removed by self-trade prevention.
    pub stp_cancels: u64,
    /// Modifies that kept priority.
    pub modifies_kept: u64,
    /// Modifies that lost priority.
    pub modifies_lost: u64,
    /// Fill-or-kill orders that filled.
    pub fok_fills: u64,
    /// Fill-or-kill orders rejected for lack of liquidity.
    pub fok_rejects: u64,
    /// Post-only orders rejected because they would cross.
    pub post_only_rejects: u64,
    /// Any other rejection. The generator never causes one.
    pub other_rejects: u64,
}

impl Tally {
    /// Accounts for one processed command and the events it emitted.
    pub fn observe(
        &mut self,
        command: &Command,
        result: Result<(), RejectReason>,
        events: &[Event],
    ) {
        match result {
            Ok(()) => {
                if matches!(command, Command::Add(order) if order.tif == TimeInForce::Fok) {
                    self.fok_fills += 1;
                }
            }
            Err(RejectReason::FokInsufficientLiquidity) => self.fok_rejects += 1,
            Err(RejectReason::PostOnlyWouldCross) => self.post_only_rejects += 1,
            Err(_) => self.other_rejects += 1,
        }
        for event in events {
            *match event {
                Event::Accepted { .. } => &mut self.accepted,
                Event::Trade { .. } => &mut self.trades,
                Event::Canceled { reason, .. } => match reason {
                    CancelReason::User => &mut self.user_cancels,
                    CancelReason::IocRemainder => &mut self.ioc_cancels,
                    CancelReason::SelfTrade => &mut self.stp_cancels,
                },
                Event::Modified { lost_priority, .. } => {
                    if *lost_priority {
                        &mut self.modifies_lost
                    } else {
                        &mut self.modifies_kept
                    }
                }
            } += 1;
        }
    }

    /// Panics unless every kind of outcome occurred and nothing unexpected did.
    pub fn assert_covers_everything(&self) {
        let Self {
            accepted,
            trades,
            user_cancels,
            ioc_cancels,
            stp_cancels,
            modifies_kept,
            modifies_lost,
            fok_fills,
            fok_rejects,
            post_only_rejects,
            other_rejects,
        } = *self;
        let expected = [
            accepted,
            trades,
            user_cancels,
            ioc_cancels,
            stp_cancels,
            modifies_kept,
            modifies_lost,
            fok_fills,
            fok_rejects,
            post_only_rejects,
        ];
        assert!(expected.iter().all(|&n| n > 0), "missing outcome: {self:?}");
        assert_eq!(other_rejects, 0, "unexpected reject: {self:?}");
    }
}

/// A pre-generated command stream for a book whose dense window starts at 0.
#[derive(Debug, Clone)]
pub struct Workload {
    /// Commands that bring the book to its steady state.
    pub warmup: Vec<Command>,
    /// Commands to measure.
    pub measured: Vec<Command>,
    /// Outcomes of `measured`.
    pub tally: Tally,
    /// Most orders resting at once, warmup included.
    pub peak_resting: usize,
    /// Orders resting at the end.
    pub final_resting: usize,
    /// Most events emitted by a single command.
    pub max_events: usize,
}

impl Workload {
    /// Generates `warmup + measured` commands from `seed`.
    #[must_use]
    pub fn generate(seed: u64, warmup: usize, measured: usize) -> Self {
        let mut generator = Generator {
            rng: XorShift::new(seed),
            book: new_book(CapacityPolicy::Fixed(MAX_RESTING)),
            candidates: Vec::new(),
            next_id: 1,
            mid: MID_START,
        };
        let mut events = Vec::new();
        let mut tally = Tally::default();
        let (mut peak_resting, mut max_events) = (0, 0);
        let mut commands = Vec::with_capacity(warmup + measured);
        for i in 0..warmup + measured {
            let command = generator.next_command();
            events.clear();
            let result = generator.book.process(command, &mut events);
            if i >= warmup {
                tally.observe(&command, result, &events);
            }
            peak_resting = peak_resting.max(generator.book.order_count());
            max_events = max_events.max(events.len());
            commands.push(command);
        }
        Self {
            measured: commands.split_off(warmup),
            warmup: commands,
            tally,
            peak_resting,
            final_resting: generator.book.order_count(),
            max_events,
        }
    }
}

/// An empty book with its dense window where [`Workload`] expects it.
#[must_use]
pub fn new_book(policy: CapacityPolicy) -> OrderBook {
    OrderBook::with_base_price(policy, Price(0)).expect("valid capacity")
}

struct Generator {
    rng: XorShift,
    book: OrderBook,
    /// Every resting order, plus orders that have left the book since.
    candidates: Vec<OrderId>,
    next_id: u64,
    mid: i64,
}

impl Generator {
    fn next_command(&mut self) -> Command {
        if self.rng.one_in(64) {
            let step = self.rng.pick(&[-1, 1]);
            self.mid = (self.mid + step).clamp(MID_START - MAX_DRIFT, MID_START + MAX_DRIFT);
        }
        let resting = self.book.order_count();
        let kind = match self.pick_kind() {
            _ if resting >= MAX_RESTING => Kind::Cancel,
            Kind::Cancel if resting < MAX_RESTING * 3 / 4 => Kind::PassiveGtc,
            kind => kind,
        };
        match kind {
            Kind::PassiveGtc => self.passive(TimeInForce::Gtc),
            Kind::PostOnly => self.passive(TimeInForce::PostOnly),
            Kind::CrossingGtc | Kind::Ioc | Kind::Fok | Kind::SelfTrade => self.aggressive(kind),
            Kind::Cancel | Kind::ModifyDown | Kind::ModifyUp | Kind::ModifyPrice => {
                match self.random_resting() {
                    Some(order) => self.amend(kind, &order),
                    None => self.passive(TimeInForce::Gtc),
                }
            }
        }
    }

    fn pick_kind(&mut self) -> Kind {
        let mut roll = self.rng.below(MIX.iter().map(|(_, weight)| weight).sum());
        for (kind, weight) in MIX {
            if roll < weight {
                return kind;
            }
            roll -= weight;
        }
        unreachable!("the roll is below the total weight")
    }

    /// An order a few ticks behind the mid, more likely near than far.
    fn passive(&mut self, tif: TimeInForce) -> Command {
        let side = self.rng.pick(&[Side::Bid, Side::Ask]);
        let price = self.passive_price(side);
        let qty = self.rng.between(1, 100) as u64;
        self.add(side, price, qty, tif, None, StpMode::None)
    }

    fn passive_price(&mut self, side: Side) -> i64 {
        let distance = 1 + self.rng.between(0, 31).min(self.rng.between(0, 31));
        match side {
            Side::Bid => self.mid - distance,
            Side::Ask => self.mid + distance,
        }
    }

    /// An order meant to take liquidity.
    fn aggressive(&mut self, kind: Kind) -> Command {
        let side = self.rng.pick(&[Side::Bid, Side::Ask]);
        let best = match side {
            Side::Bid => self.book.best_ask(),
            Side::Ask => self.book.best_bid(),
        };
        let Some(Price(best)) = best else {
            return self.passive(TimeInForce::Gtc);
        };
        let through = if side == Side::Bid { 4 } else { -4 };
        let qty = self.rng.between(1, 200) as u64;
        match kind {
            // Limited to the touch, so that large orders leave a remainder.
            Kind::Ioc => self.add(side, best, qty * 4, TimeInForce::Ioc, None, StpMode::None),
            Kind::Fok => {
                let qty = if self.rng.one_in(4) { 1_000_000 } else { qty };
                let limit = best + through;
                self.add(side, limit, qty, TimeInForce::Fok, None, StpMode::None)
            }
            // Same trader as the first maker it will meet.
            Kind::SelfTrade => {
                let maker = self.book.orders_at(side.opposite(), Price(best)).next();
                let trader = maker.map(|maker| maker.trader_id);
                let stp = self.rng.pick(&[
                    StpMode::CancelNewest,
                    StpMode::CancelOldest,
                    StpMode::CancelBoth,
                ]);
                let tif = self.rng.pick(&[TimeInForce::Gtc, TimeInForce::Ioc]);
                self.add(side, best + through, qty, tif, trader, stp)
            }
            _ => {
                let limit = best + through;
                self.add(side, limit, qty, TimeInForce::Gtc, None, StpMode::None)
            }
        }
    }

    fn amend(&mut self, kind: Kind, order: &NewOrder) -> Command {
        let (order_id, Price(price), Qty(qty)) = (order.order_id, order.price, order.qty);
        let (new_price, new_qty) = match kind {
            Kind::Cancel => return Command::Cancel { order_id },
            Kind::ModifyDown => (price, (qty / 2).max(1)),
            Kind::ModifyUp => (price, qty + self.rng.between(1, 50) as u64),
            _ => (self.passive_price(order.side), qty),
        };
        Command::Modify {
            order_id,
            new_price: Price(new_price),
            new_qty: Qty(new_qty),
            timestamp: Timestamp(self.next_id),
        }
    }

    fn add(
        &mut self,
        side: Side,
        price: i64,
        qty: u64,
        tif: TimeInForce,
        trader: Option<TraderId>,
        stp: StpMode,
    ) -> Command {
        let order_id = OrderId(self.next_id);
        self.next_id += 1;
        self.candidates.push(order_id);
        Command::Add(NewOrder {
            order_id,
            trader_id: trader.unwrap_or_else(|| TraderId(self.rng.below(TRADERS) as u32)),
            side,
            price: Price(price),
            qty: Qty(qty),
            tif,
            stp,
            timestamp: Timestamp(order_id.0),
        })
    }

    /// A uniformly random resting order. Forgets departed orders it runs into.
    fn random_resting(&mut self) -> Option<NewOrder> {
        while !self.candidates.is_empty() {
            let at = self.rng.below(self.candidates.len() as u64) as usize;
            if let Some(order) = self.book.order(self.candidates[at]) {
                return Some(order);
            }
            self.candidates.swap_remove(at);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workload_is_deterministic_bounded_and_in_window() {
        let workload = Workload::generate(7, 10_000, 50_000);
        let again = Workload::generate(7, 10_000, 50_000);
        assert_eq!(workload.measured, again.measured);
        assert_eq!(
            (workload.warmup.len(), workload.measured.len()),
            (10_000, 50_000)
        );
        assert!(workload.peak_resting <= MAX_RESTING);
        workload.tally.assert_covers_everything();
        for command in workload.warmup.iter().chain(&workload.measured) {
            let price = match command {
                Command::Add(order) => order.price,
                Command::Modify { new_price, .. } => *new_price,
                Command::Cancel { .. } => continue,
            };
            assert!((0..LADDER_TICKS as i64).contains(&price.0));
        }
    }
}
