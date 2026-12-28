//! Fills by queue position, next to an untouched historical book (RFC 0002
//! §2.2).
//!
//! Strategy orders never enter the [`OrderBook`]. If they did, they could take
//! liquidity that later historical cancels and modifies refer to, and the
//! replay would diverge. The [`QueueTracker`] watches the book's events instead
//! and works out what would have happened to the strategy's orders.

use std::ops::ControlFlow;

use lob_core::{
    Command, Event, L2Level, OrderBook, OrderId, Price, Qty, RejectReason, Side, TimeInForce,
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
/// quotes that reach its price, fill it regardless of the queue.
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
    /// Whether a remainder joins the book.
    rests: bool,
}

/// An execution announced by a [`TradeMark`]. The command that takes the shares
/// out of the book follows, and must not be mistaken for a cancel.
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
/// book. Once warmed up it does not allocate, except to walk more than 1024
/// price levels at once.
///
/// Strategy orders see historical liquidity but do not move it. What they take
/// stays marked on the historical order it came from for as long as that order
/// keeps its place, so nothing can be bought twice. Strategy orders do not trade
/// with each other.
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
            Command::Add(order) => Some(Incoming {
                order_id: order.order_id,
                side: order.side,
                price: order.price,
                qty: order.qty.0,
                rests: matches!(order.tif, TimeInForce::Gtc | TimeInForce::PostOnly),
            }),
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
                            rests: true,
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
        if let Some(order) = incoming.filter(|order| order.rests && order.qty > 0) {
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
        if self.has_resting() {
            self.fill_crossed(book, fills);
        }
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

    /// Fills resting orders whose price the opposite side has reached. The
    /// historical book does not know that somebody was waiting there.
    fn fill_crossed(&mut self, book: &OrderBook, fills: &mut Vec<QueueFill>) {
        for side in [Side::Bid, Side::Ask] {
            if self.shadow[side as usize].is_empty() {
                continue;
            }
            // Fixed for all orders: each one fills completely, however little
            // is on offer.
            let Some(best) = self.best_available(side.opposite(), book) else {
                continue;
            };
            while let Some(&order) = self.shadow[side as usize].first() {
                if !is_marketable(side, order.price, best) {
                    break;
                }
                self.shadow[side as usize].remove(0);
                let filled = ShadowOrder {
                    open_qty: 0,
                    ..order
                };
                fills.push(maker_fill(&filled, order.open_qty));
                self.take_liquidity(side, order.price, order.open_qty, book, |_, _, _| {});
            }
        }
    }

    /// Best price on `side` with liquidity the strategy has not taken yet.
    #[inline]
    fn best_available(&mut self, side: Side, book: &OrderBook) -> Option<Price> {
        if self.depleted_orders == 0 {
            return match side {
                Side::Bid => book.best_bid(),
                Side::Ask => book.best_ask(),
            };
        }
        let orders = &self.orders;
        let mut best = None;
        for_each_level(book, side, &mut self.levels, |level| {
            let mut makers = book.orders_at(side, level.price);
            if makers.any(|maker| untaken(orders, maker.order_id, maker.qty) > 0) {
                best = Some(level.price);
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        });
        best
    }

    /// Whether at least `needed` can be taken within the order's limit.
    fn available(&mut self, order: &StrategyOrder, needed: u64, book: &OrderBook) -> bool {
        let orders = &self.orders;
        let makers = order.side.opposite();
        let mut missing = needed;
        for_each_level(book, makers, &mut self.levels, |level| {
            if !is_marketable(order.side, order.price, level.price) {
                return ControlFlow::Break(());
            }
            for maker in book.orders_at(makers, level.price) {
                missing = missing.saturating_sub(untaken(orders, maker.order_id, maker.qty));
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
    /// remaining)` per level that contributed. Returns what is left.
    fn take_liquidity(
        &mut self,
        side: Side,
        limit: Price,
        qty: u64,
        book: &OrderBook,
        mut on_level: impl FnMut(Price, u64, u64),
    ) -> u64 {
        let (orders, depleted_orders) = (&mut self.orders, &mut self.depleted_orders);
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
                let take = remaining.min(tracked.qty.saturating_sub(tracked.depleted));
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

/// Quantity of a historical order that the strategy has not taken.
fn untaken(orders: &OrderMap, order_id: OrderId, qty: Qty) -> u64 {
    let depleted = orders.get(order_id).map_or(0, |order| order.depleted);
    qty.0.saturating_sub(depleted)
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
