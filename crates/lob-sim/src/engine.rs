//! The event loop (RFC 0002 §2.1, §2.3).

use std::sync::Arc;

use arrow_array::RecordBatch;
use lob_core::{
    CapacityPolicy, Command, Event, EventSink, L2Level, OrderBook, OrderId, Price, Qty,
    RejectReason, Side,
};
use lob_feed::{TapeFlow, TapeView};

use crate::batch::{metadata, EventKind, EventLog, LogEntry};
use crate::error::SimError;
use crate::latency::{Due, LatencyModel, Link};
use crate::queue::{FillModel, QueueFill, QueueTracker};
use crate::replay::{check_capacity, new_book, suggest_base_price, DEFAULT_CAPACITY};
use crate::rng::SimRng;
use crate::source::{ClockedSource, MarketEvent, MarketSource, Update};
use crate::strategy::{
    ActionBuffer, FillEvent, OpenOrder, SimContext, Strategy, StrategyAction, StrategyOrder,
};

/// Events per market event that fit in the engine's buffer at first.
const EVENTS_CAPACITY: usize = 1024;
/// Fills per market event or arriving order that fit at first.
const FILLS_CAPACITY: usize = 1024;
/// Actions per callback that fit at first.
const ACTIONS_CAPACITY: usize = 64;

/// What happens first when the market and the strategy act at the same time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TieBreak {
    /// Every market event of that time.
    #[default]
    MarketFirst,
    /// Every strategy message due at that time.
    StrategyFirst,
}

/// Settings of a [`SimEngine`]. The capacities only avoid allocations; all but
/// the depth are exceeded freely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimConfig {
    /// Price around which the book's dense window is centred.
    pub base_price: Price,
    /// Resting historical orders to pre-warm for.
    pub capacity: usize,
    /// Levels per side in [`SimContext::bids`] and [`SimContext::asks`].
    pub depth: usize,
    /// How resting strategy orders get filled.
    pub fill_model: FillModel,
    /// Order of simultaneous events.
    pub tie_break: TieBreak,
    /// Seed of the latency models.
    pub seed: u64,
    /// Messages in flight per direction to pre-warm for.
    pub in_flight: usize,
    /// Open strategy orders to pre-warm for.
    pub open_orders: usize,
    /// Event log entries to pre-warm for.
    pub log_capacity: usize,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            base_price: Price(100_000),
            capacity: DEFAULT_CAPACITY,
            depth: 5,
            fill_model: FillModel::default(),
            tie_break: TieBreak::default(),
            seed: 0,
            in_flight: 1024,
            open_orders: 64,
            log_capacity: 1024,
        }
    }
}

/// Headline numbers of a run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BacktestSummary {
    /// Market events replayed, including trade marks and system events. A
    /// replacement counts as the two records it is made of.
    pub event_count: u64,
    /// Historical commands the book refused.
    pub rejected_commands: u64,
    /// Strategy orders that reached the exchange.
    pub order_count: u64,
    /// Simulated executions.
    pub fill_count: u64,
    /// Strategy orders and cancels refused by the exchange.
    pub reject_count: u64,
    /// Final position.
    pub final_position: i64,
    /// Final cash in ticks times quantity.
    pub final_cash_ticks: i64,
    /// Final cash plus the position valued at the last midprice, in ticks times
    /// quantity.
    pub final_pnl_ticks: f64,
    /// Largest drop of that value below its running maximum, which starts at 0.
    pub max_drawdown_ticks: f64,
}

/// What happened to an order, on its way to the strategy.
#[derive(Clone, Copy)]
enum Report {
    Accepted { order_id: OrderId },
    Fill(FillEvent),
    Canceled { order_id: OrderId },
    Rejected(OrderId, RejectReason),
}

/// A message on the feed link.
#[derive(Clone, Copy)]
enum Observation {
    /// An update that changed the exchange's book. If `notify` is not set,
    /// reports about its consequences and then a `BookUpdate` follow.
    Market {
        update: Update,
        notify: bool,
    },
    BookUpdate,
    Report(Report),
}

/// The strategy's money, in units of half a tick so that midprices are exact.
#[derive(Default)]
struct Account {
    position: i128,
    cash: i128,
    /// Twice the price at which the position is valued.
    twice_mark: i128,
    marked: bool,
    peak: i128,
    drawdown: i128,
}

impl Account {
    fn trade(&mut self, side: Side, price: Price, qty: u64) {
        let (qty, price) = (i128::from(qty), i128::from(price.0));
        let signed = match side {
            Side::Bid => qty,
            Side::Ask => -qty,
        };
        self.position += signed;
        self.cash -= signed * price;
        if !self.marked {
            // No midprice so far; use the trade itself.
            self.twice_mark = 2 * price;
        }
    }

    fn twice_value(&self) -> i128 {
        // Saturates only for positions valued beyond the range of the output.
        self.position
            .saturating_mul(self.twice_mark)
            .saturating_add(self.cash.saturating_mul(2))
    }

    /// Values the position at the current midprice, or at the last one if the
    /// book is not two-sided.
    fn revalue(&mut self, book: &OrderBook) {
        if let (Some(bid), Some(ask)) = (book.best_bid(), book.best_ask()) {
            self.twice_mark = i128::from(bid.0) + i128::from(ask.0);
            self.marked = true;
        }
        let value = self.twice_value();
        self.peak = self.peak.max(value);
        self.drawdown = self.drawdown.max(self.peak.saturating_sub(value));
    }
}

/// What the strategy knows, apart from the book.
struct StrategyView {
    position: i64,
    cash: i128,
    open_orders: Vec<OpenOrder>,
    bids: Vec<L2Level>,
    asks: Vec<L2Level>,
    depth: [usize; 2],
}

impl StrategyView {
    #[inline]
    fn refresh(&mut self, book: &OrderBook) {
        self.depth = [
            book.l2_snapshot_into(Side::Bid, &mut self.bids),
            book.l2_snapshot_into(Side::Ask, &mut self.asks),
        ];
    }

    #[inline]
    fn context<'a>(&'a self, timestamp: u64, book: &'a OrderBook) -> SimContext<'a> {
        SimContext {
            timestamp,
            book,
            bids: &self.bids[..self.depth[0]],
            asks: &self.asks[..self.depth[1]],
            position: self.position,
            cash: self.cash,
            open_orders: &self.open_orders,
        }
    }

    fn remove(&mut self, order_id: OrderId) {
        self.open_orders.retain(|order| order.order_id != order_id);
    }

    fn learn(&mut self, report: &Report) {
        match *report {
            Report::Accepted { order_id } => {
                let mut orders = self.open_orders.iter_mut();
                if let Some(order) = orders.find(|order| order.order_id == order_id) {
                    order.acknowledged = true;
                }
            }
            Report::Fill(fill) => {
                let qty = i64::try_from(fill.qty.0).unwrap_or(i64::MAX);
                let value = i128::from(fill.price.0) * i128::from(fill.qty.0);
                match fill.side {
                    Side::Bid => {
                        self.position = self.position.saturating_add(qty);
                        self.cash -= value;
                    }
                    Side::Ask => {
                        self.position = self.position.saturating_sub(qty);
                        self.cash += value;
                    }
                }
                if fill.remaining.0 == 0 {
                    self.remove(fill.order_id);
                } else {
                    let mut orders = self.open_orders.iter_mut();
                    if let Some(order) = orders.find(|order| order.order_id == fill.order_id) {
                        order.open_qty = fill.remaining;
                    }
                }
            }
            Report::Canceled { order_id } | Report::Rejected(order_id, _) => self.remove(order_id),
        }
    }
}

struct Discard;

impl EventSink for Discard {
    fn on_event(&mut self, _: Event) {}
}

/// Whether an accepted command changed what rests in the book. `unchanged_modify`
/// tells that it was a modify to the order's current price and quantity.
#[inline]
pub(crate) fn changes_book(events: &[Event], unchanged_modify: bool) -> bool {
    // An immediate-or-cancel order that found nothing. Only matching does that.
    let missed = matches!(events, [Event::Accepted { order_id }, Event::Canceled { order_id: canceled, .. }]
        if order_id == canceled);
    !(missed || unchanged_modify)
}

/// Whether `update` is a modify that asks for what is already there. Must be
/// evaluated before it is applied.
#[inline]
pub(crate) fn is_unchanged_modify(book: &OrderBook, update: &Update) -> bool {
    match *update {
        Update::Command(Command::Modify {
            order_id,
            new_price,
            new_qty,
            ..
        }) => book
            .order(order_id)
            .is_some_and(|order| order.price == new_price && order.qty == new_qty),
        _ => false,
    }
}

/// Deterministic simulation of one strategy against one historical event stream.
///
/// There are three places: the exchange, with the historical book and the
/// [`QueueTracker`]; the strategy; and two links between them. The feed link
/// carries book changes and order reports to the strategy, the order link
/// carries orders and cancels back. Each link delays messages by its own
/// [`LatencyModel`] and keeps them in order.
///
/// The historical book only ever contains historical orders. If the source is a
/// venue's report ([`TapeFlow::VenueDeltas`]), it is recorded without matching,
/// at the exchange and in the strategy's view alike, so the book can be locked or
/// crossed for a while. If it is order flow, it is matched. The strategy's own
/// orders are matched against the book by the [`QueueTracker`] in either case,
/// except while the book is locked or crossed.
///
/// An order that the venue replaces by another
/// ([`TapeEvent::Replaced`](lob_feed::TapeEvent::Replaced)) is one update of both
/// books and one notification. Nothing can happen in between.
///
/// Things happen in order of time. Simultaneous market and strategy events are
/// ordered by [`TieBreak`], simultaneous strategy messages by when they were
/// sent. The simulation ends with the last market event: messages still in
/// flight then are lost.
///
/// With feed latency, the strategy sees a second book that lags behind the
/// exchange's, so nothing from the future leaks into its decisions. That holds
/// for everything in [`SimContext`]. The exchange's own [`book`](Self::book) is
/// what arriving orders are matched against.
///
/// # Allocation
///
/// All buffers are allocated up front, grow on demand and never shrink.
/// [`step`](Self::step) does not allocate as long as none of these exceeds both
/// its initial room and its own maximum so far:
///
/// | Buffer | Initial room |
/// |---|---|
/// | historical orders resting at once | [`capacity`](SimConfig::capacity) |
/// | price levels outside the book's dense window | none: each one may allocate |
/// | book events per market event | 1024. Recording emits at most 2, matching one per maker taken and two more |
/// | fills per market event or arriving order | 1024. One per resting strategy order and price traded, or per level that an arriving order takes |
/// | price levels walked at once to match strategy orders | 1024 |
/// | actions per callback of the strategy | 64 |
/// | strategy orders resting per side | [`open_orders`](SimConfig::open_orders) |
/// | strategy orders open, in flight included | twice `open_orders` |
/// | messages in flight per link | [`in_flight`](SimConfig::in_flight) |
/// | log entries in total | [`log_capacity`](SimConfig::log_capacity) |
///
/// The strategy's and the source's own allocations come on top. A quiet warm-up
/// proves nothing about a later burst: the first sweep through more than a
/// thousand orders still grows a buffer, once.
pub struct SimEngine<M, S, F, O> {
    source: ClockedSource<M>,
    flow: TapeFlow,
    /// The next market event and its time.
    next: Option<(u64, MarketEvent)>,
    /// Time of the last market event so far.
    clock: u64,
    market_first: bool,

    book: OrderBook,
    events: Vec<Event>,
    tracker: QueueTracker,
    fills: Vec<QueueFill>,
    account: Account,
    log: EventLog,
    summary: BacktestSummary,

    feed: Link<F, Observation>,
    orders: Link<O, (u64, StrategyAction)>,
    /// Creation order of messages, shared by both links.
    seq: u64,

    strategy: S,
    actions: ActionBuffer,
    view: StrategyView,
    /// The book as the strategy sees it; `None` without feed latency.
    delayed_book: Option<OrderBook>,
}

impl<M, S, F, O> SimEngine<M, S, F, O>
where
    M: MarketSource,
    S: Strategy,
    F: LatencyModel,
    O: LatencyModel,
{
    /// Sets up a run and reads the first market event.
    ///
    /// # Errors
    /// [`SimError::InvalidConfig`], [`SimError::Capacity`], or those of
    /// [`step`](Self::step).
    pub fn new(
        source: M,
        strategy: S,
        feed_latency: F,
        order_latency: O,
        config: &SimConfig,
    ) -> Result<Self, SimError> {
        check_capacity(config.capacity)?;
        if config.depth == 0 || config.depth > crate::MAX_DEPTH {
            return Err(SimError::InvalidConfig("depth must be in 1..=256"));
        }
        let policy = CapacityPolicy::Growable {
            initial_capacity: config.capacity,
        };
        // Independent streams, so that one link's traffic does not change the
        // delays of the other.
        let mut seeds = SimRng::new(config.seed);
        let feed = Link::new(
            feed_latency,
            SimRng::new(seeds.next_u64()),
            config.in_flight,
        );
        let orders = Link::new(
            order_latency,
            SimRng::new(seeds.next_u64()),
            config.in_flight,
        );
        let delayed_book = if feed.is_zero() {
            None
        } else {
            Some(new_book(policy, config.base_price)?)
        };
        let no_level = L2Level {
            price: Price::INVALID,
            qty: Qty(0),
            order_count: 0,
        };
        let source = ClockedSource::new(source);
        let mut engine = Self {
            flow: source.flow(),
            source,
            next: None,
            clock: 0,
            market_first: config.tie_break == TieBreak::MarketFirst,
            book: new_book(policy, config.base_price)?,
            events: Vec::with_capacity(EVENTS_CAPACITY),
            tracker: QueueTracker::new(config.fill_model, config.capacity, config.open_orders),
            fills: Vec::with_capacity(FILLS_CAPACITY),
            account: Account::default(),
            log: EventLog::with_capacity(config.log_capacity),
            summary: BacktestSummary::default(),
            feed,
            orders,
            seq: 0,
            strategy,
            actions: ActionBuffer::with_capacity(ACTIONS_CAPACITY),
            view: StrategyView {
                position: 0,
                cash: 0,
                // Orders in flight count as open, hence twice the room.
                open_orders: Vec::with_capacity(2 * config.open_orders),
                bids: vec![no_level; config.depth],
                asks: vec![no_level; config.depth],
                depth: [0; 2],
            },
            delayed_book,
        };
        engine.next = engine.source.next()?;
        Ok(engine)
    }

    /// Runs to the end.
    ///
    /// # Errors
    /// As for [`step`](Self::step).
    pub fn run(&mut self) -> Result<(), SimError> {
        while self.step()? {}
        Ok(())
    }

    /// Lets the next thing happen, be it a market event or the arrival of a
    /// message. Returns `false`, doing nothing, at the end.
    ///
    /// # Errors
    /// [`SimError::Tape`] or [`SimError::TimestampOutOfRange`] for the market
    /// event after the current one, and [`SimError::Overflow`]. The simulation
    /// cannot be continued then.
    #[inline]
    pub fn step(&mut self) -> Result<bool, SimError> {
        let feed_due = self.feed.next_due();
        let order_due = self.orders.next_due();
        if let Some((time, event)) = self.next {
            let market_is_next = |due: Option<Due>| {
                due.is_none_or(|(at, _)| time < at || (time == at && self.market_first))
            };
            if market_is_next(feed_due) && market_is_next(order_due) {
                self.clock = time;
                self.next = self.source.next()?;
                self.market_event(time, event)?;
                return Ok(true);
            }
        }
        // At least one of the two is due, unless this is the end.
        let feed_first = match (feed_due, order_due) {
            (Some(feed), Some(order)) => feed < order,
            (feed, _) => feed.is_some(),
        };
        let Some((time, _)) = (if feed_first { feed_due } else { order_due }) else {
            return Ok(false);
        };
        if self.next.is_none() && time > self.clock {
            return Ok(false);
        }
        if feed_first {
            if let Some(observation) = self.feed.receive() {
                self.observe(time, observation);
            }
        } else if let Some((submitted, action)) = self.orders.receive() {
            self.arrive(time, submitted, action)?;
        }
        Ok(true)
    }

    /// The headline numbers so far.
    #[must_use]
    pub fn summary(&self) -> BacktestSummary {
        BacktestSummary {
            // Checked whenever they change.
            final_position: self.account.position as i64,
            final_cash_ticks: self.account.cash as i64,
            final_pnl_ticks: self.account.twice_value() as f64 / 2.0,
            max_drawdown_ticks: self.account.drawdown as f64 / 2.0,
            ..self.summary
        }
    }

    /// The historical book as it is at the exchange.
    #[must_use]
    pub fn book(&self) -> &OrderBook {
        &self.book
    }

    /// The strategy's orders resting at the exchange.
    #[must_use]
    pub fn tracker(&self) -> &QueueTracker {
        &self.tracker
    }

    /// The strategy.
    #[must_use]
    pub fn strategy(&self) -> &S {
        &self.strategy
    }

    /// Entries in the event log so far.
    #[must_use]
    pub fn log_len(&self) -> usize {
        self.log.len()
    }

    /// Ends the run and returns the event log as a record batch.
    ///
    /// # Errors
    /// [`SimError::Arrow`], which would be a bug.
    pub fn into_batch(self, meta: &lob_feed::TapeMeta) -> Result<Arc<RecordBatch>, SimError> {
        self.log.into_batch(metadata(meta))
    }

    fn market_event(&mut self, now: u64, event: MarketEvent) -> Result<(), SimError> {
        self.summary.event_count += event.records();
        self.fills.clear();
        let update = match event {
            MarketEvent::Update(update) => update,
            MarketEvent::TradeMark(mark) => {
                self.tracker.trade_mark(&mark, &self.book, &mut self.fills);
                if !self.fills.is_empty() {
                    self.settle(now)?;
                    self.report_fills(now);
                }
                return Ok(());
            }
            MarketEvent::SystemEvent => return Ok(()),
        };
        let unchanged = is_unchanged_modify(&self.book, &update);
        self.events.clear();
        let applied = update.apply(&mut self.book, self.flow, &mut self.events);
        if applied.is_err() {
            self.summary.rejected_commands += update.records();
            return Ok(());
        }
        match &update {
            Update::Command(command) => {
                self.tracker
                    .apply(command, &self.events, &self.book, &mut self.fills);
            }
            Update::Replace { old, new } => {
                self.tracker.replace(*old, new, &self.book, &mut self.fills);
            }
        }
        self.settle(now)?;
        if !changes_book(&self.events, unchanged) {
            return Ok(());
        }

        // Reports come before the callback, so that the strategy already knows
        // about its fills when it reacts to the update.
        let notify = self.fills.is_empty();
        if self.delayed_book.is_some() {
            self.publish(now, Observation::Market { update, notify });
        } else {
            self.view.refresh(&self.book);
            if notify {
                self.observe(now, Observation::BookUpdate);
            }
        }
        if !notify {
            self.report_fills(now);
            self.publish(now, Observation::BookUpdate);
        }
        Ok(())
    }

    /// A strategy message reaches the exchange.
    fn arrive(&mut self, now: u64, submitted: u64, action: StrategyAction) -> Result<(), SimError> {
        self.fills.clear();
        match action {
            StrategyAction::Submit(order) => self.order_arrives(now, submitted, &order),
            StrategyAction::Cancel { order_id } => {
                if let Some(order) = self.tracker.cancel(order_id) {
                    let what = Some((order.side, order.price));
                    self.record(now, submitted, order_id, what, Ok(order.open_qty));
                    self.publish(now, Observation::Report(Report::Canceled { order_id }));
                } else {
                    let reason = RejectReason::OrderNotFound;
                    self.record(now, submitted, order_id, None, Err((reason, 0)));
                    self.publish(now, Observation::Report(Report::Rejected(order_id, reason)));
                }
                Ok(())
            }
        }
    }

    fn order_arrives(
        &mut self,
        now: u64,
        submitted: u64,
        order: &StrategyOrder,
    ) -> Result<(), SimError> {
        let order_id = order.order_id;
        let what = Some((order.side, order.price));
        self.summary.order_count += 1;
        let placement = self
            .tracker
            .submit(order, submitted, &self.book, &mut self.fills);
        let placement = match placement {
            Ok(placement) => placement,
            Err(reason) => {
                self.record(now, submitted, order_id, what, Err((reason, order.qty.0)));
                self.publish(now, Observation::Report(Report::Rejected(order_id, reason)));
                return Ok(());
            }
        };
        self.log.push(&LogEntry {
            timestamp: now,
            submitted,
            kind: EventKind::Accepted,
            order_id,
            order: what,
            qty: order.qty.0,
            liquidity: None,
            reason: None,
            position: self.account.position as i64,
            cash: self.account.cash as i64,
        });
        self.publish(now, Observation::Report(Report::Accepted { order_id }));
        if !self.fills.is_empty() {
            self.settle(now)?;
            self.report_fills(now);
        }
        if placement.canceled > 0 {
            self.record(now, submitted, order_id, what, Ok(placement.canceled));
            self.publish(now, Observation::Report(Report::Canceled { order_id }));
        }
        Ok(())
    }

    /// Logs the end of an order: `Ok` for a cancel, with the canceled quantity,
    /// `Err` for a refusal, with the refused quantity.
    fn record(
        &mut self,
        now: u64,
        submitted: u64,
        order_id: OrderId,
        order: Option<(Side, Price)>,
        outcome: Result<u64, (RejectReason, u64)>,
    ) {
        let (kind, reason, qty) = match outcome {
            Ok(qty) => (EventKind::Canceled, None, qty),
            Err((reason, qty)) => (EventKind::Rejected, Some(reason), qty),
        };
        self.summary.reject_count += u64::from(reason.is_some());
        self.log.push(&LogEntry {
            timestamp: now,
            submitted,
            kind,
            order_id,
            order,
            qty,
            liquidity: None,
            reason,
            position: self.account.position as i64,
            cash: self.account.cash as i64,
        });
    }

    /// Books and logs the current fills, then values the account.
    fn settle(&mut self, now: u64) -> Result<(), SimError> {
        for fill in &self.fills {
            self.account.trade(fill.side, fill.price, fill.qty);
            let narrow = |value| i64::try_from(value).map_err(|_| SimError::Overflow);
            self.log.push(&LogEntry {
                timestamp: now,
                submitted: fill.submitted_ns,
                kind: EventKind::Fill,
                order_id: fill.order_id,
                order: Some((fill.side, fill.price)),
                qty: fill.qty,
                liquidity: Some(fill.liquidity),
                reason: None,
                position: narrow(self.account.position)?,
                cash: narrow(self.account.cash)?,
            });
        }
        self.summary.fill_count += self.fills.len() as u64;
        self.account.revalue(&self.book);
        Ok(())
    }

    /// Tells the strategy about the current fills.
    fn report_fills(&mut self, now: u64) {
        // Taken out because without latency the strategy reacts right away. Its
        // orders are only sent, so nothing refills the buffer meanwhile.
        let fills = std::mem::take(&mut self.fills);
        for fill in &fills {
            let event = FillEvent {
                timestamp: now,
                order_id: fill.order_id,
                side: fill.side,
                price: fill.price,
                qty: Qty(fill.qty),
                remaining: Qty(fill.remaining),
                liquidity: fill.liquidity,
            };
            self.publish(now, Observation::Report(Report::Fill(event)));
        }
        self.fills = fills;
    }

    /// Sends something to the strategy.
    #[inline]
    fn publish(&mut self, now: u64, observation: Observation) {
        if self.delayed_book.is_none() {
            self.observe(now, observation);
        } else {
            self.seq += 1;
            self.feed.send(now, self.seq, observation);
        }
    }

    /// Something reaches the strategy.
    #[inline]
    fn observe(&mut self, now: u64, observation: Observation) {
        let mut notify = matches!(observation, Observation::BookUpdate);
        if let Observation::Market {
            update,
            notify: at_once,
        } = observation
        {
            if let Some(book) = &mut self.delayed_book {
                // Accepted by the exchange's book, so also by its replica.
                let applied = update.apply(book, self.flow, &mut Discard);
                debug_assert!(applied.is_ok(), "the delayed book diverged: {applied:?}");
                self.view.refresh(book);
            }
            notify = at_once;
        }
        if let Observation::Report(report) = &observation {
            self.view.learn(report);
        }
        let book = self.delayed_book.as_ref().unwrap_or(&self.book);
        let ctx = self.view.context(now, book);
        if notify {
            self.strategy.on_book_update(&ctx, &mut self.actions);
        }
        match observation {
            Observation::Report(Report::Fill(fill)) => {
                self.strategy.on_fill(&fill, &ctx, &mut self.actions);
            }
            Observation::Report(Report::Rejected(order_id, reason)) => {
                self.strategy.on_reject(order_id, reason, &ctx);
            }
            _ => {}
        }
        if !self.actions.actions.is_empty() {
            self.dispatch(now);
        }
    }

    /// Sends the collected actions to the exchange.
    fn dispatch(&mut self, now: u64) {
        for action in self.actions.actions.drain(..) {
            if let StrategyAction::Submit(order) = action {
                self.view.open_orders.push(OpenOrder {
                    order_id: order.order_id,
                    side: order.side,
                    price: order.price,
                    open_qty: order.qty,
                    acknowledged: false,
                });
            }
            self.seq += 1;
            self.orders.send(now, self.seq, (now, action));
        }
    }
}

/// Settings of [`run_backtest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BacktestConfig {
    /// Price around which the book's dense window is centred. `None` picks one
    /// with [`suggest_base_price`].
    pub base_price: Option<Price>,
    /// Everything else. Its `base_price` is ignored.
    pub sim: SimConfig,
}

/// Result of [`run_backtest`].
#[derive(Debug, Clone)]
pub struct BacktestReport {
    /// The event log: one row per accepted order, fill, cancel and refusal.
    pub batch: Arc<RecordBatch>,
    /// Whether the tape's commands were matched or recorded.
    pub flow: TapeFlow,
    /// Headline numbers.
    pub summary: BacktestSummary,
}

/// Runs a strategy over a whole tape.
///
/// On a tape of venue deltas that was written without trade marks, executions
/// cannot be told from cancels. Resting strategy orders then only fill when an
/// opposite quote reaches them, and queues appear to shrink by cancels.
///
/// # Errors
/// As for [`SimEngine::new`] and [`SimEngine::step`].
pub fn run_backtest(
    tape: TapeView<'_>,
    strategy: impl Strategy,
    feed_latency: impl LatencyModel,
    order_latency: impl LatencyModel,
    config: &BacktestConfig,
) -> Result<BacktestReport, SimError> {
    let sim = SimConfig {
        base_price: config
            .base_price
            .unwrap_or_else(|| suggest_base_price(&tape)),
        ..config.sim
    };
    let mut engine = SimEngine::new(tape.iter(), strategy, feed_latency, order_latency, &sim)?;
    engine.run()?;
    Ok(BacktestReport {
        flow: tape.flow(),
        summary: engine.summary(),
        batch: engine.into_batch(&tape.header().meta())?,
    })
}
