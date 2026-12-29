//! Fills by queue position, next to an untouched historical book (RFC 0002
//! §2.2).
//!
//! Strategy orders never enter the [`OrderBook`]. If they did, they could take
//! liquidity that later historical cancels and modifies refer to, and the
//! replay would diverge. The [`QueueTracker`] watches the book's events instead
//! and works out what would have happened to the strategy's orders.

use std::ops::ControlFlow;

use lob_core::{
    Command, Event, L2Level, NewOrder, OrderBook, OrderId, Price, Qty, RejectReason, Side,
    TimeInForce,
};
use lob_feed::TradeMark;

use crate::order_map::{OrderMap, Tracked};
use crate::strategy::StrategyOrder;

/// Levels looked at first when walking a side of the book. Doubled as needed.
const FIRST_LEVELS: usize = 8;
/// Levels that can be walked without allocating.
const WARM_LEVELS: usize = 1024;

const NO_LEVEL: L2Level = L2Level {
    price: Price::INVALID,
    qty: Qty(0),
    order_count: 0,
};

/// How historical trades and cancels move a resting strategy order forward.
///
/// Under every model, trades at a price worse than the order's, and opposite
/// quotes that reach its price, fill it regardless of the queue. The latter does
/// not apply while the historical book is locked or crossed, see
/// [`QueueTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FillModel {
    /// Trades, and cancels of orders known to be ahead, shorten the queue.
    #[default]
    ExactL3Fifo,
    /// Only trades shorten the queue.
    Conservative,
    /// No queue: every trade at the order's price fills it in proportion to its
    /// share of the level, rounded down. For feeds without individual orders.
    ProRata,
}

/// Whether a fill provided or took liquidity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Liquidity {
    /// The strategy's order was resting.
    Maker = 1,
    /// The strategy's order was incoming.
    Taker = 2,
}

/// A strategy order resting beside the historical book.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowOrder {
    /// The strategy's order id.
    pub order_id: OrderId,
    /// Buy or sell.
    pub side: Side,
    /// Limit price.
    pub price: Price,
    /// Quantity not filled yet.
    pub open_qty: u64,
    /// Historical quantity at `price` that trades first. Not maintained under
    /// [`FillModel::ProRata`].
    pub qty_ahead: u64,
    /// Place among all orders, historical ones included; smaller is earlier.
    pub seq: u64,
    /// When the strategy sent the order.
    pub submitted_ns: u64,
}

/// A simulated execution of a strategy order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueFill {
    /// The strategy's order id.
    pub order_id: OrderId,
    /// Side of the strategy's order.
    pub side: Side,
    /// Execution price.
    pub price: Price,
    /// Executed quantity.
    pub qty: u64,
    /// Quantity of the order still open afterwards.
    pub remaining: u64,
    /// Whether the order was resting or incoming.
    pub liquidity: Liquidity,
    /// When the strategy sent the order.
    pub submitted_ns: u64,
}

/// What became of the part of an order that was not filled on arrival.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Placement {
    /// Quantity now resting.
    pub resting: u64,
    /// Quantity discarded because the order was immediate-or-cancel.
    pub canceled: u64,
}

/// The incoming order of a historical command, while its events are applied.
#[derive(Clone, Copy)]
struct Incoming {
    order_id: OrderId,
    side: Side,
    price: Price,
    qty: u64,
}

impl From<&NewOrder> for Incoming {
    fn from(order: &NewOrder) -> Self {
        Self {
            order_id: order.order_id,
            side: order.side,
            price: order.price,
            qty: order.qty.0,
        }
    }
}

/// An execution announced by a [`TradeMark`]. The command that takes the shares
/// out of the book follows, and must not be mistaken for a cancel. Until then the
/// book still shows them, but nobody can take them any more.
///
/// Set by the mark and cleared by the next command that takes quantity away from
/// the same order or its place. There is one slot, because a tape has nothing
/// between a mark and its command; another mark overwrites it.
#[derive(Clone, Copy)]
struct Pending {
    order_id: OrderId,
    side: Side,
    price: Price,
    qty: u64,
}

/// Tracks the queue position of the strategy's resting orders and matches its
/// incoming ones.
///
/// Feed it every command the book accepted, in order and starting from an empty
/// book, no matter whether the book matched it
/// ([`process`](OrderBook::process)) or recorded it
/// ([`apply_delta`](OrderBook::apply_delta)). A venue's replacement of an order
/// goes to [`replace`](Self::replace) instead.
///
/// It allocates only to hold more orders than [`new`](Self::new) was told, or to
/// walk more than 1024 price levels at once, and keeps the room from then on. The
/// fills go to the caller's vector.
///
/// Strategy orders see historical liquidity but do not move it. What they take
/// stays marked on the historical order it came from for as long as that order
/// keeps its place, so nothing can be bought twice. Strategy orders do not trade
/// with each other.
///
/// # Executions
///
/// A historical execution reaches the tracker in one of two ways, and is counted
/// once either way. If the book matched it, it is a [`Event::Trade`] among the
/// events of the command. If the venue reported it, it is a [`TradeMark`],
/// passed to [`trade_mark`](Self::trade_mark) *before* the command that takes the
/// executed shares out of the book. The mark moves the queue and yields the
/// fills. The tracker then remembers it, so that the reduction or cancel that
/// follows for the same order does not move the queue again; only what goes
/// beyond the executed quantity counts as canceled. A strategy order that arrives
/// between the two can no longer take the executed shares, although the book still
/// shows them, nor does it queue behind them.
///
/// # Locked and crossed books
///
/// While the historical book is locked or crossed, orders at prices that should
/// trade evidently do not, as in a halt or before an auction. The strategy cannot
/// do better:
///
/// * Quotes that reach a resting strategy order do not fill it.
/// * An arriving strategy order takes nothing. The time in force decides as if
///   the opposite side were empty: good-til-canceled and post-only orders rest,
///   immediate-or-cancel is canceled, fill-or-kill is refused with
///   [`RejectReason::FokInsufficientLiquidity`].
///
/// Quotes that are still there once the book is no longer locked or crossed fill
/// the orders resting by then, at the limit price of these. Reported executions
/// count at any time.
///
/// # Limits
///
/// Fills come from volume that did trade historically, or from quotes that rest
/// in the book. What an immediate-or-cancel order on the tape failed to get is
/// not offered to the strategy, although it might have traded with it.
pub struct QueueTracker {
    model: FillModel,
    orders: OrderMap,
    /// Indexed by `Side as usize`; best price first, then earliest.
    shadow: [Vec<ShadowOrder>; 2],
    pending: Option<Pending>,
    next_seq: u64,
    /// Number of historical orders with `depleted > 0`.
    depleted_orders: usize,
    levels: Vec<L2Level>,
}

impl QueueTracker {
    /// Creates a tracker with room for this many historical and strategy
    /// orders; both grow on demand.
    #[must_use]
    pub fn new(model: FillModel, book_orders: usize, strategy_orders: usize) -> Self {
        Self {
            model,
            orders: OrderMap::with_capacity(book_orders),
            shadow: [(); 2].map(|()| Vec::with_capacity(strategy_orders)),
            pending: None,
            next_seq: 0,
            depleted_orders: 0,
            levels: vec![NO_LEVEL; WARM_LEVELS],
        }
    }

    /// The strategy's resting orders on one side: best price first, then in
    /// order of arrival.
    #[must_use]
    pub fn resting(&self, side: Side) -> &[ShadowOrder] {
        &self.shadow[side as usize]
    }

    /// Whether the strategy has any resting order.
    #[inline]
    #[must_use]
    pub fn has_resting(&self) -> bool {
        !(self.shadow[0].is_empty() && self.shadow[1].is_empty())
    }

    /// Follows a command that `book` has accepted, given the events it emitted.
    /// Appends the resulting fills to `fills`.
    pub fn apply(
        &mut self,
        command: &Command,
        events: &[Event],
        book: &OrderBook,
        fills: &mut Vec<QueueFill>,
    ) {
        let mut incoming = match *command {
            Command::Add(order) => Some(Incoming::from(&order)),
            Command::Cancel { .. } | Command::Modify { .. } => None,
        };
        // Trades at one price are handled together: `(maker side, price, qty)`.
        let mut traded: Option<(Side, Price, u64)> = None;
        for event in events {
            match *event {
                Event::Accepted { .. } => {}
                Event::Trade {
                    maker_id,
                    price,
                    qty,
                    aggressor_side,
                    ..
                } => {
                    self.reduce(maker_id, qty.0);
                    if let Some(taker) = &mut incoming {
                        taker.qty = taker.qty.saturating_sub(qty.0);
                    }
                    match &mut traded {
                        Some((_, at, total)) if *at == price => {
                            *total = total.saturating_add(qty.0);
                        }
                        _ => {
                            self.flush_trades(traded.take(), book, fills);
                            traded = Some((aggressor_side.opposite(), price, qty.0));
                        }
                    }
                }
                Event::Canceled { order_id, .. } => {
                    self.flush_trades(traded.take(), book, fills);
                    if incoming.is_some_and(|taker| taker.order_id == order_id) {
                        incoming = None;
                    } else if let Some(old) = self.forget(order_id) {
                        self.leave_queue(order_id, &old, old.qty);
                    }
                }
                Event::Modified {
                    order_id,
                    new_price,
                    new_qty,
                    lost_priority: true,
                } => {
                    if let Some(old) = self.forget(order_id) {
                        self.leave_queue(order_id, &old, old.qty);
                        incoming = Some(Incoming {
                            order_id,
                            side: old.side,
                            price: new_price,
                            qty: new_qty.0,
                        });
                    }
                }
                Event::Modified {
                    order_id, new_qty, ..
                } => {
                    if let Some(&old) = self.orders.get(order_id) {
                        let less = old.qty.saturating_sub(new_qty.0);
                        self.reduce(order_id, less);
                        self.leave_queue(order_id, &old, less);
                    }
                }
            }
        }
        self.flush_trades(traded, book, fills);
        // Neither filled nor canceled: it rests, whatever its time in force.
        if let Some(order) = incoming.filter(|order| order.qty > 0) {
            self.join_queue(&order);
        }
        self.fill_crossed(book, fills);
    }

    /// Follows the replacement of the order `old` by `new`, which `book` has
    /// carried out in one step, as with [`OrderBook::replace`]. Appends the
    /// resulting fills to `fills`.
    ///
    /// The queue moves as for a cancel followed by an add. But quotes are only
    /// compared with the strategy's orders once, so the state in between, which
    /// never existed, fills nothing.
    pub fn replace(
        &mut self,
        old: OrderId,
        new: &NewOrder,
        book: &OrderBook,
        fills: &mut Vec<QueueFill>,
    ) {
        if let Some(gone) = self.forget(old) {
            self.leave_queue(old, &gone, gone.qty);
        }
        self.join_queue(&Incoming::from(new));
        self.fill_crossed(book, fills);
    }

    /// Follows an execution that the tape reports apart from the command that
    /// changes the book. Must be called before that command is applied.
    ///
    /// The execution belongs to the queue the order rests in, even if it
    /// happened at another price.
    pub fn trade_mark(&mut self, mark: &TradeMark, book: &OrderBook, fills: &mut Vec<QueueFill>) {
        let (side, price) = self
            .orders
            .get(mark.order_id)
            .map_or((mark.maker_side, mark.price), |o| (o.side, o.price));
        // The book still contains the executed quantity.
        self.consume(side, price, mark.qty.0, 0, book, fills);
        self.pending = Some(Pending {
            order_id: mark.order_id,
            side,
            price,
            qty: mark.qty.0,
        });
    }

    /// Processes an order arriving from the strategy: takes what it can, then
    /// rests or discards the remainder. Appends one fill per price level.
    ///
    /// While `book` is locked or crossed it takes nothing, see
    /// [above](Self#locked-and-crossed-books).
    ///
    /// # Errors
    /// The reason the exchange would refuse the order, in which case nothing has
    /// changed.
    pub fn submit(
        &mut self,
        order: &StrategyOrder,
        submitted_ns: u64,
        book: &OrderBook,
        fills: &mut Vec<QueueFill>,
    ) -> Result<Placement, RejectReason> {
        if order.order_id.0 == 0 {
            return Err(RejectReason::InvalidOrderId);
        }
        if order.price == Price::INVALID {
            return Err(RejectReason::InvalidPrice);
        }
        if order.qty.0 == 0 || i64::try_from(order.qty.0).is_err() {
            return Err(RejectReason::InvalidQty);
        }
        if self.find(order.order_id).is_some() {
            return Err(RejectReason::DuplicateOrderId);
        }
        match order.tif {
            TimeInForce::PostOnly if self.available(order, 1, book) => {
                return Err(RejectReason::PostOnlyWouldCross)
            }
            TimeInForce::Fok if !self.available(order, order.qty.0, book) => {
                return Err(RejectReason::FokInsufficientLiquidity)
            }
            _ => {}
        }

        let remaining = self.take_liquidity(
            order.side,
            order.price,
            order.qty.0,
            book,
            |price, qty, remaining| {
                fills.push(QueueFill {
                    order_id: order.order_id,
                    side: order.side,
                    price,
                    qty,
                    remaining,
                    liquidity: Liquidity::Taker,
                    submitted_ns,
                });
            },
        );
        if remaining == 0 {
            return Ok(Placement::default());
        }
        if matches!(order.tif, TimeInForce::Ioc | TimeInForce::Fok) {
            return Ok(Placement {
                resting: 0,
                canceled: remaining,
            });
        }
        let executed = self
            .pending
            .filter(|p| p.side == order.side && p.price == order.price)
            .map_or(0, |p| p.qty);
        let resting = ShadowOrder {
            order_id: order.order_id,
            side: order.side,
            price: order.price,
            open_qty: remaining,
            qty_ahead: level_total(book, order.side, order.price).saturating_sub(executed),
            seq: self.take_seq(),
            submitted_ns,
        };
        let queue = &mut self.shadow[order.side as usize];
        let at = queue.partition_point(|o| !is_better(order.side, order.price, o.price));
        queue.insert(at, resting);
        Ok(Placement {
            resting: remaining,
            canceled: 0,
        })
    }

    /// Removes a resting strategy order, or returns `None` if there is none with
    /// this id.
    pub fn cancel(&mut self, order_id: OrderId) -> Option<ShadowOrder> {
        let (side, at) = self.find(order_id)?;
        Some(self.shadow[side].remove(at))
    }

    fn find(&self, order_id: OrderId) -> Option<(usize, usize)> {
        self.shadow.iter().enumerate().find_map(|(side, queue)| {
            let at = queue.iter().position(|o| o.order_id == order_id)?;
            Some((side, at))
        })
    }

    fn take_seq(&mut self) -> u64 {
        self.next_seq += 1;
        self.next_seq
    }

    /// Adds a historical order at the back of its queue.
    #[inline]
    fn join_queue(&mut self, order: &Incoming) {
        // A mark about an earlier order with this id says nothing about this one.
        self.pending = self.pending.filter(|p| p.order_id != order.order_id);
        let seq = self.take_seq();
        self.orders.insert(
            order.order_id,
            Tracked {
                price: order.price,
                qty: order.qty,
                seq,
                depleted: 0,
                side: order.side,
            },
        );
    }

    /// Removes a historical order that left the book or lost its place.
    #[inline]
    fn forget(&mut self, order_id: OrderId) -> Option<Tracked> {
        let old = self.orders.remove(order_id)?;
        self.depleted_orders -= usize::from(old.depleted > 0);
        Some(old)
    }

    /// Takes `by` off a historical order that keeps its place.
    #[inline]
    fn reduce(&mut self, order_id: OrderId, by: u64) {
        let Some(order) = self.orders.get_mut(order_id) else {
            return;
        };
        if by >= order.qty {
            self.forget(order_id);
        } else {
            order.qty -= by;
            order.depleted = order.depleted.min(order.qty);
        }
    }

    /// `qty` of a historical order left the queue described by `old`. Unless it
    /// was executed, strategy orders behind it move up.
    fn leave_queue(&mut self, order_id: OrderId, old: &Tracked, qty: u64) {
        let mut canceled = qty;
        if let Some(pending) = self.pending.filter(|p| p.order_id == order_id) {
            // The trade mark has already been accounted for.
            canceled = qty.saturating_sub(pending.qty);
            self.pending = None;
        }
        if canceled == 0 || self.model != FillModel::ExactL3Fifo {
            return;
        }
        let queue = &mut self.shadow[old.side as usize];
        let from = queue.partition_point(|o| is_better(old.side, o.price, old.price));
        for order in &mut queue[from..] {
            if order.price != old.price {
                break;
            }
            if old.seq < order.seq {
                order.qty_ahead = order.qty_ahead.saturating_sub(canceled);
            }
        }
    }

    fn flush_trades(
        &mut self,
        traded: Option<(Side, Price, u64)>,
        book: &OrderBook,
        fills: &mut Vec<QueueFill>,
    ) {
        if let Some((side, price, qty)) = traded {
            // The book has already lost the traded quantity.
            self.consume(side, price, qty, qty, book, fills);
        }
    }

    /// `volume` traded against the historical orders at `price`: gives strategy
    /// orders the part they would have got. `gone` is what of it is no longer
    /// in the book.
    fn consume(
        &mut self,
        side: Side,
        price: Price,
        volume: u64,
        gone: u64,
        book: &OrderBook,
        fills: &mut Vec<QueueFill>,
    ) {
        let queue = &mut self.shadow[side as usize];
        if queue
            .first()
            .is_none_or(|o| is_better(side, price, o.price))
        {
            return;
        }
        // Volume the strategy has diverted from the historical orders.
        let mut taken = 0;
        let mut pro_rata = None;
        let siblings: u128 = match self.model {
            FillModel::ProRata => queue
                .iter()
                .filter(|o| o.price == price)
                .map(|o| u128::from(o.open_qty))
                .sum(),
            FillModel::ExactL3Fifo | FillModel::Conservative => 0,
        };
        for order in queue.iter_mut() {
            if is_better(side, price, order.price) {
                break;
            }
            let available = if order.price != price {
                // A better price than the one that traded: nobody is ahead.
                order.qty_ahead = 0;
                volume - taken
            } else if self.model == FillModel::ProRata {
                let (volume, level) = *pro_rata.get_or_insert_with(|| {
                    let level = level_total(book, side, price).saturating_add(gone);
                    (volume - taken, u128::from(level) + siblings)
                });
                share(volume, order.open_qty, level)
            } else {
                let ahead = order.qty_ahead.min(volume);
                order.qty_ahead -= ahead;
                (volume - ahead).saturating_sub(taken)
            };
            let qty = order.open_qty.min(available);
            if qty > 0 {
                taken += qty;
                order.open_qty -= qty;
                fills.push(maker_fill(order, qty));
            }
        }
        queue.retain(|order| order.open_qty > 0);
    }

    /// Fills resting orders whose price the opposite side has reached, unless the
    /// historical book is locked or crossed. The book does not know that somebody
    /// was waiting there.
    #[inline]
    fn fill_crossed(&mut self, book: &OrderBook, fills: &mut Vec<QueueFill>) {
        if self.has_resting() && !is_stuck(book) {
            self.fill_reached(book, fills);
        }
    }

    fn fill_reached(&mut self, book: &OrderBook, fills: &mut Vec<QueueFill>) {
        for side in [Side::Bid, Side::Ask] {
            if self.shadow[side as usize].is_empty() {
                continue;
            }
            // Fixed for all orders: each one fills completely, however little
            // is on offer.
            let Some(best) = self.best_available(side.opposite(), book) else {
                continue;
            };
            let queue = &self.shadow[side as usize];
            let reached = queue.partition_point(|o| is_marketable(side, o.price, best));
            if reached == 0 {
                continue;
            }
            for order in &queue[..reached] {
                let filled = ShadowOrder {
                    open_qty: 0,
                    ..*order
                };
                fills.push(maker_fill(&filled, order.open_qty));
            }
            self.deplete_for(side, reached, book);
            self.shadow[side as usize].drain(..reached);
        }
    }

    /// Marks as taken what the first `count` resting orders of `side` take, one
    /// after the other and each within its limit.
    ///
    /// They come in order of descending priority, so none has a wider limit than
    /// the one before. Whatever an order leaves behind, because it is satisfied or
    /// because of its limit, is therefore the best that the next one can hope for,
    /// and a single walk over the makers serves them all.
    fn deplete_for(&mut self, side: Side, count: usize, book: &OrderBook) {
        let (orders, depleted_orders) = (&mut self.orders, &mut self.depleted_orders);
        let pending = self.pending;
        let mut takers = self.shadow[side as usize][..count]
            .iter()
            .map(|o| (o.price, o.open_qty));
        let Some((mut limit, mut wanted)) = takers.next() else {
            return;
        };
        let makers = side.opposite();
        for_each_level(book, makers, &mut self.levels, |level| {
            if !is_marketable(side, limit, level.price) {
                return ControlFlow::Break(());
            }
            for maker in book.orders_at(makers, level.price) {
                let Some(tracked) = orders.get_mut(maker.order_id) else {
                    continue;
                };
                let mut left = on_offer(tracked, pending, maker.order_id, tracked.qty);
                while left > 0 {
                    let take = left.min(wanted);
                    *depleted_orders += usize::from(tracked.depleted == 0);
                    tracked.depleted += take;
                    left -= take;
                    wanted -= take;
                    if wanted == 0 {
                        let Some(next) = takers.next() else {
                            return ControlFlow::Break(());
                        };
                        (limit, wanted) = next;
                        if !is_marketable(side, limit, level.price) {
                            return ControlFlow::Break(());
                        }
                    }
                }
            }
            ControlFlow::Continue(())
        });
    }

    /// Best price on `side` with liquidity that is still there for the strategy.
    #[inline]
    fn best_available(&mut self, side: Side, book: &OrderBook) -> Option<Price> {
        if self.depleted_orders == 0 && self.pending.is_none() {
            return match side {
                Side::Bid => book.best_bid(),
                Side::Ask => book.best_ask(),
            };
        }
        let (orders, pending) = (&self.orders, self.pending);
        let mut best = None;
        for_each_level(book, side, &mut self.levels, |level| {
            let mut makers = book.orders_at(side, level.price);
            if makers.any(|maker| untaken(orders, pending, maker.order_id, maker.qty) > 0) {
                best = Some(level.price);
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        });
        best
    }

    /// Whether at least `needed` can be taken within the order's limit.
    fn available(&mut self, order: &StrategyOrder, needed: u64, book: &OrderBook) -> bool {
        if is_stuck(book) {
            return false;
        }
        let (orders, pending) = (&self.orders, self.pending);
        let makers = order.side.opposite();
        let mut missing = needed;
        for_each_level(book, makers, &mut self.levels, |level| {
            if !is_marketable(order.side, order.price, level.price) {
                return ControlFlow::Break(());
            }
            for maker in book.orders_at(makers, level.price) {
                missing =
                    missing.saturating_sub(untaken(orders, pending, maker.order_id, maker.qty));
                if missing == 0 {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        });
        missing == 0
    }

    /// Takes up to `qty` from the side opposite to `side`, in price-time order
    /// and within `limit`, and marks it as taken. Calls `on_level(price, qty,
    /// remaining)` per level that contributed. Returns what is left: everything,
    /// while the book is locked or crossed.
    fn take_liquidity(
        &mut self,
        side: Side,
        limit: Price,
        qty: u64,
        book: &OrderBook,
        mut on_level: impl FnMut(Price, u64, u64),
    ) -> u64 {
        if is_stuck(book) {
            return qty;
        }
        let (orders, depleted_orders) = (&mut self.orders, &mut self.depleted_orders);
        let pending = self.pending;
        let makers = side.opposite();
        let mut remaining = qty;
        for_each_level(book, makers, &mut self.levels, |level| {
            if !is_marketable(side, limit, level.price) {
                return ControlFlow::Break(());
            }
            let before = remaining;
            for maker in book.orders_at(makers, level.price) {
                let Some(tracked) = orders.get_mut(maker.order_id) else {
                    continue;
                };
                let take = remaining.min(on_offer(tracked, pending, maker.order_id, tracked.qty));
                if take > 0 {
                    *depleted_orders += usize::from(tracked.depleted == 0);
                    tracked.depleted += take;
                    remaining -= take;
                }
                if remaining == 0 {
                    break;
                }
            }
            if remaining < before {
                on_level(level.price, before - remaining, remaining);
            }
            if remaining == 0 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        remaining
    }
}

/// `order` must already have been reduced by `qty`.
fn maker_fill(order: &ShadowOrder, qty: u64) -> QueueFill {
    QueueFill {
        order_id: order.order_id,
        side: order.side,
        price: order.price,
        qty,
        remaining: order.open_qty,
        liquidity: Liquidity::Maker,
        submitted_ns: order.submitted_ns,
    }
}

/// Part of `volume` that goes to `open` units out of the `level` units resting
/// at the price, strategy orders included.
fn share(volume: u64, open: u64, level: u128) -> u64 {
    let share = u128::from(volume) * u128::from(open) / level.max(1);
    u64::try_from(share).unwrap_or(u64::MAX)
}

/// Whether the historical book is in a state in which nothing trades by itself.
#[inline]
fn is_stuck(book: &OrderBook) -> bool {
    book.is_locked() || book.is_crossed()
}

/// What the strategy can take of `qty` units of a historical order: neither what
/// it has taken already, nor what a trade mark has announced as executed.
#[inline]
fn on_offer(order: &Tracked, pending: Option<Pending>, order_id: OrderId, qty: u64) -> u64 {
    let executed = pending
        .filter(|p| p.order_id == order_id)
        .map_or(0, |p| p.qty);
    qty.saturating_sub(order.depleted).saturating_sub(executed)
}

/// As [`on_offer`], for an order still to be looked up.
fn untaken(orders: &OrderMap, pending: Option<Pending>, order_id: OrderId, qty: Qty) -> u64 {
    orders
        .get(order_id)
        .map_or(qty.0, |order| on_offer(order, pending, order_id, qty.0))
}

fn level_total(book: &OrderBook, side: Side, price: Price) -> u64 {
    book.orders_at(side, price).map(|order| order.qty.0).sum()
}

/// Calls `f` for the levels of one side, best first. `buffer` must not be
/// empty; it is enlarged if the walk gets past its end.
fn for_each_level(
    book: &OrderBook,
    side: Side,
    buffer: &mut Vec<L2Level>,
    mut f: impl FnMut(&L2Level) -> ControlFlow<()>,
) {
    let mut done = 0;
    let mut len = FIRST_LEVELS;
    loop {
        if buffer.len() < len {
            buffer.resize(len, NO_LEVEL);
        }
        let written = book.l2_snapshot_into(side, &mut buffer[..len]);
        for level in &buffer[done..written] {
            if f(level).is_break() {
                return;
            }
        }
        if written < len {
            return;
        }
        done = written;
        len *= 2;
    }
}

/// Whether `a` has priority over `b` for orders resting on `side`.
#[inline]
fn is_better(side: Side, a: Price, b: Price) -> bool {
    match side {
        Side::Bid => a > b,
        Side::Ask => a < b,
    }
}

/// Whether an order on `side` limited to `limit` may trade at `price`.
#[inline]
fn is_marketable(side: Side, limit: Price, price: Price) -> bool {
    !is_better(side, price, limit)
}

#[cfg(test)]
mod tests;
