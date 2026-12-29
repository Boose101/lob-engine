//! Order book storage and the matching engine (RFC 0001 §1.5). The operations
//! that apply venue deltas without matching are in [`state`].

use std::fmt;
use std::ops::ControlFlow;

use serde::{Deserialize, Serialize};

use crate::api::{
    CancelReason, CapacityError, CapacityPolicy, Command, Event, EventSink, NewOrder, RejectReason,
};
use crate::index::OrderIndex;
use crate::ladder::{BookSide, PriceLevel};
use crate::slab::{OrderSlab, SlabIndex};
use crate::types::{OrderId, Price, Qty, Side, StpMode, TimeInForce, Timestamp};

#[cfg(test)]
mod model_tests;
mod state;

/// Aggregated view of one price level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct L2Level {
    /// Price of the level.
    pub price: Price,
    /// Sum of the open quantities resting there.
    pub qty: Qty,
    /// Number of orders resting there.
    pub order_count: u32,
}

impl From<&PriceLevel> for L2Level {
    fn from(level: &PriceLevel) -> Self {
        Self {
            price: level.price,
            qty: level.total_qty,
            order_count: level.order_count,
        }
    }
}

/// Deterministic, single-writer, price-time priority limit order book.
///
/// # Two roles
///
/// The same storage serves two purposes, which differ in who decides what
/// trades:
///
/// * **Matching engine** ([`MatchingEngine`](crate::MatchingEngine)):
///   [`process`](Self::process) takes *requests* and decides itself. Crossing
///   orders trade, so it never leaves an uncrossed book locked or crossed.
/// * **Book state** ([`BookState`](crate::BookState)):
///   [`insert`](Self::insert), [`reduce`](Self::reduce),
///   [`remove`](Self::remove), [`replace`](Self::replace) and
///   [`apply_delta`](Self::apply_delta) record what a venue *reports* to have
///   happened. They never match, and accept states that are
///   [locked](Self::is_locked) or [crossed](Self::is_crossed), as they occur
///   around halts and auctions.
///
/// Use one role per book. Feeding a venue's messages to `process` would trade
/// orders that did not trade, and later messages about them would fail. Mixing
/// is memory-safe and keeps every guarantee about errors, but a crossed book
/// stays crossed until something takes or removes the orders responsible.
///
/// # Quantities
///
/// The total of a price level is a `u64`. Every operation that would add to a
/// level checks the new total first and fails with
/// [`RejectReason::InvalidQty`], changing nothing, if it overflows. Totals never
/// wrap or saturate, and cannot underflow, because they are always the exact sum
/// of the orders in the level.
///
/// # Dense window
///
/// Prices in the [`LADDER_TICKS`](crate::LADDER_TICKS) ticks starting at
/// [`base_price`](Self::base_price) are served from a dense ladder. All other
/// prices work identically but go through an ordered map that may allocate, so
/// anchor the window around the market with
/// [`with_base_price`](Self::with_base_price) or [`recenter`](Self::recenter).
/// The book never moves the window by itself.
pub struct OrderBook {
    /// Indexed by `Side as usize`.
    sides: [BookSide; 2],
    slab: OrderSlab,
    index: OrderIndex,
}

/// What [`OrderBook::sweep`] left of the incoming order.
struct Sweep {
    remaining: u64,
    /// Self-trade prevention requires canceling the remainder.
    stopped_by_stp: bool,
}

impl OrderBook {
    /// Creates a growable book with one pre-warmed page and base price 0.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity_policy(CapacityPolicy::default()).expect("default capacity is valid")
    }

    /// Creates a book with base price 0.
    ///
    /// # Errors
    /// [`CapacityError`] if the policy is `Fixed(0)` or asks for more orders
    /// than can be addressed.
    pub fn with_capacity_policy(policy: CapacityPolicy) -> Result<Self, CapacityError> {
        Self::with_base_price(policy, Price(0))
    }

    /// Creates a book whose dense window starts at `base_price`.
    ///
    /// # Errors
    /// As for [`with_capacity_policy`](Self::with_capacity_policy).
    pub fn with_base_price(
        policy: CapacityPolicy,
        base_price: Price,
    ) -> Result<Self, CapacityError> {
        Ok(Self {
            slab: OrderSlab::new(policy)?,
            index: OrderIndex::new(policy)?,
            sides: [Side::Bid, Side::Ask].map(|side| BookSide::new(side, base_price)),
        })
    }

    /// Applies one command, reporting its effects to `sink` as they happen.
    ///
    /// # Add
    ///
    /// Emits `Accepted`, then a `Trade` per fill, then `Canceled` if a
    /// remainder is discarded. A remainder that rests emits nothing further.
    ///
    /// * `Gtc` matches every crossing level in price-time order and rests the
    ///   remainder.
    /// * `Ioc` cancels the remainder ([`CancelReason::IocRemainder`]).
    /// * `Fok` is rejected unless it can fill completely. Under `CancelNewest`
    ///   and `CancelBoth` only liquidity ahead of the trader's own first order
    ///   counts; under `CancelOldest` own orders are skipped, and those reached
    ///   before the fill completes are canceled.
    /// * `PostOnly` is rejected if its price crosses or locks the opposite best,
    ///   whoever owns the orders there.
    ///
    /// # Cancel
    ///
    /// Emits `Canceled` with [`CancelReason::User`].
    ///
    /// # Modify
    ///
    /// `new_qty` replaces the *open* quantity. Emits `Modified` first.
    ///
    /// * Same price, same or lower quantity: applied in place. Queue position
    ///   and stored timestamp are kept.
    /// * Higher quantity or different price: priority is lost and the new
    ///   timestamp is stored. A `PostOnly` order whose new price would cross or
    ///   lock is rejected and stays as it was. Otherwise the order leaves its
    ///   queue and behaves like an incoming order with its stored `StpMode`: it
    ///   matches if it crosses, and the remainder joins the tail of the target
    ///   level. (`Ioc` and `Fok` no longer mean anything once an order rests, so
    ///   a remainder is discarded only by self-trade prevention.)
    ///
    /// # Self-trade prevention
    ///
    /// When the incoming order meets a maker of the same trader, no `Trade` is
    /// emitted for the pair. Each canceled order yields one `Canceled` with
    /// [`CancelReason::SelfTrade`]: the maker first, then the incoming
    /// remainder. Own orders behind the point where the incoming order is
    /// filled are not touched.
    ///
    /// # Errors
    ///
    /// On `Err` the book is unchanged and nothing was emitted. Checks run in
    /// this order: id `0`, price, quantity, then duplicate or unknown id, then
    /// `PostOnlyWouldCross` or `FokInsufficientLiquidity`, then `InvalidQty` if
    /// a level's total quantity would overflow `u64`, then `BookFull`. The last
    /// two apply only to orders that would rest: a full book still accepts
    /// orders that take liquidity, and lets them rest a remainder, for which
    /// they have made room themselves. A `Modify` keeps the room it has and is
    /// never refused with `BookFull`. (In a book that venue deltas have left
    /// crossed, the overflow check covers crossing orders too, at their full
    /// quantity.)
    ///
    /// Everything is checked before the first change, so a command that has
    /// emitted an event cannot fail any more.
    pub fn process(&mut self, cmd: Command, sink: &mut impl EventSink) -> Result<(), RejectReason> {
        match cmd {
            Command::Add(order) => self.add(&order, sink),
            Command::Cancel { order_id } => self.cancel(order_id, sink),
            Command::Modify {
                order_id,
                new_price,
                new_qty,
                timestamp,
            } => self.modify(order_id, new_price, new_qty, timestamp, sink),
        }
    }

    fn add(&mut self, order: &NewOrder, sink: &mut impl EventSink) -> Result<(), RejectReason> {
        validate(order.order_id, order.price, order.qty)?;
        if self.index.get(order.order_id).is_some() {
            return Err(RejectReason::DuplicateOrderId);
        }
        let crosses = self.crosses(order.side, order.price);
        match order.tif {
            TimeInForce::PostOnly if crosses => return Err(RejectReason::PostOnlyWouldCross),
            TimeInForce::Fok if !self.can_fill(order) => {
                return Err(RejectReason::FokInsufficientLiquidity)
            }
            TimeInForce::Gtc | TimeInForce::PostOnly => {
                // Matters to a crossing order only if venue deltas have left the
                // book crossed. Otherwise its own side has no level there.
                self.check_level_total(order.side, order.price, 0, order.qty)?;
                // Room is needed only if nothing crosses. An order that crosses
                // rests a remainder only after emptying every crossing level,
                // which frees at least one slot and index entry.
                if !crosses && !(self.slab.reserve_one() && self.index.reserve_one()) {
                    return Err(RejectReason::BookFull);
                }
            }
            _ => {}
        }

        // Nothing below can fail.
        sink.on_event(Event::Accepted {
            order_id: order.order_id,
        });
        let sweep = self.sweep(order, sink);
        if sweep.remaining == 0 {
            return Ok(());
        }
        if sweep.stopped_by_stp || order.tif == TimeInForce::Ioc {
            sink.on_event(Event::Canceled {
                order_id: order.order_id,
                remaining_qty: Qty(sweep.remaining),
                reason: if sweep.stopped_by_stp {
                    CancelReason::SelfTrade
                } else {
                    CancelReason::IocRemainder
                },
            });
            return Ok(());
        }
        let idx = self.slab.insert(&NewOrder {
            qty: Qty(sweep.remaining),
            ..*order
        });
        self.index.insert(order.order_id, idx);
        self.sides[order.side as usize].push_back(&mut self.slab, idx);
        Ok(())
    }

    fn cancel(&mut self, id: OrderId, sink: &mut impl EventSink) -> Result<(), RejectReason> {
        if id.0 == 0 {
            return Err(RejectReason::InvalidOrderId);
        }
        let idx = self.index.get(id).ok_or(RejectReason::OrderNotFound)?;
        self.cancel_resting(idx, CancelReason::User, sink);
        Ok(())
    }

    fn modify(
        &mut self,
        order_id: OrderId,
        new_price: Price,
        new_qty: Qty,
        timestamp: Timestamp,
        sink: &mut impl EventSink,
    ) -> Result<(), RejectReason> {
        validate(order_id, new_price, new_qty)?;
        let idx = self
            .index
            .get(order_id)
            .ok_or(RejectReason::OrderNotFound)?;
        let old = self.slab.get(idx).to_order();
        let modified = |lost_priority| Event::Modified {
            order_id,
            new_price,
            new_qty,
            lost_priority,
        };

        if new_price == old.price && new_qty <= old.qty {
            if new_qty < old.qty {
                let by = old.qty.0 - new_qty.0;
                self.sides[old.side as usize].reduce(&mut self.slab, idx, by);
            }
            sink.on_event(modified(false));
            return Ok(());
        }

        if old.tif == TimeInForce::PostOnly && self.crosses(old.side, new_price) {
            return Err(RejectReason::PostOnlyWouldCross);
        }
        // As in `add`, this can only fail for a crossing order if the book was
        // crossed before.
        let leaving = if new_price == old.price { old.qty.0 } else { 0 };
        self.check_level_total(old.side, new_price, leaving, new_qty)?;

        // Nothing below can fail: the order keeps its slot and index entry.
        sink.on_event(modified(true));
        let side = old.side as usize;
        self.sides[side].unlink(&mut self.slab, idx);
        let incoming = NewOrder {
            price: new_price,
            qty: new_qty,
            timestamp,
            ..old
        };
        let sweep = self.sweep(&incoming, sink);
        if sweep.remaining == 0 || sweep.stopped_by_stp {
            self.release(idx, order_id);
            if sweep.remaining > 0 {
                sink.on_event(Event::Canceled {
                    order_id,
                    remaining_qty: Qty(sweep.remaining),
                    reason: CancelReason::SelfTrade,
                });
            }
            return Ok(());
        }
        let slot = self.slab.get_mut(idx);
        slot.price = new_price;
        slot.qty = Qty(sweep.remaining);
        slot.timestamp = timestamp;
        self.sides[side].push_back(&mut self.slab, idx);
        Ok(())
    }

    /// Matches `taker` against the opposite side until it is filled, nothing
    /// crosses any more, or self-trade prevention stops it.
    fn sweep(&mut self, taker: &NewOrder, sink: &mut impl EventSink) -> Sweep {
        let makers = taker.side.opposite() as usize;
        let mut remaining = taker.qty.0;
        while remaining > 0 {
            let idx = match self.sides[makers].best_level() {
                Some(level) if is_marketable(taker.side, taker.price, level.price) => level.head,
                _ => break,
            };
            let maker = self.slab.get(idx);
            if maker.trader_id == taker.trader_id && taker.stp != StpMode::None {
                if taker.stp != StpMode::CancelNewest {
                    self.cancel_resting(idx, CancelReason::SelfTrade, sink);
                }
                if taker.stp != StpMode::CancelOldest {
                    return Sweep {
                        remaining,
                        stopped_by_stp: true,
                    };
                }
                continue;
            }
            let (maker_id, maker_qty) = (maker.order_id, maker.qty.0);
            let fill = remaining.min(maker_qty);
            let trade = Event::Trade {
                maker_id,
                taker_id: taker.order_id,
                price: maker.price,
                qty: Qty(fill),
                aggressor_side: taker.side,
            };
            if fill == maker_qty {
                self.sides[makers].unlink(&mut self.slab, idx);
                self.release(idx, maker_id);
            } else {
                self.sides[makers].reduce(&mut self.slab, idx, fill);
            }
            remaining -= fill;
            sink.on_event(trade);
        }
        Sweep {
            remaining,
            stopped_by_stp: false,
        }
    }

    /// Read-only check that a fill-or-kill order would fill completely.
    fn can_fill(&self, order: &NewOrder) -> bool {
        let mut needed = order.qty.0;
        let _ = self.sides[order.side.opposite() as usize].try_for_each_level(|level| {
            if !is_marketable(order.side, order.price, level.price) {
                return ControlFlow::Break(());
            }
            if order.stp == StpMode::None {
                needed = needed.saturating_sub(level.total_qty.0);
            } else {
                for maker in self.queue(level.head) {
                    if maker.trader_id != order.trader_id {
                        needed = needed.saturating_sub(maker.qty.0);
                    } else if order.stp != StpMode::CancelOldest {
                        return ControlFlow::Break(());
                    }
                    if needed == 0 {
                        break;
                    }
                }
            }
            if needed == 0 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        needed == 0
    }

    /// Whether an order at `price` would cross or lock the opposite best.
    fn crosses(&self, side: Side, price: Price) -> bool {
        self.sides[side.opposite() as usize]
            .best_level()
            .is_some_and(|best| is_marketable(side, price, best.price))
    }

    /// Checks that a level's total still fits in `u64` once `leaving` is taken
    /// off and `joining` added.
    fn check_level_total(
        &self,
        side: Side,
        price: Price,
        leaving: u64,
        joining: Qty,
    ) -> Result<(), RejectReason> {
        let total = self.sides[side as usize]
            .level(price)
            .map_or(0, |level| level.total_qty.0);
        match (total - leaving).checked_add(joining.0) {
            Some(_) => Ok(()),
            None => Err(RejectReason::InvalidQty),
        }
    }

    /// Removes a resting order and reports it.
    fn cancel_resting(&mut self, idx: SlabIndex, reason: CancelReason, sink: &mut impl EventSink) {
        let order = self.slab.get(idx).to_order();
        self.sides[order.side as usize].unlink(&mut self.slab, idx);
        self.release(idx, order.order_id);
        sink.on_event(Event::Canceled {
            order_id: order.order_id,
            remaining_qty: order.qty,
            reason,
        });
    }

    /// Frees the slot and index entry of an unlinked order.
    fn release(&mut self, idx: SlabIndex, id: OrderId) {
        self.index.remove(id);
        self.slab.remove(idx);
    }

    /// Orders of a queue, front to back.
    fn queue(&self, head: SlabIndex) -> impl Iterator<Item = NewOrder> + '_ {
        let mut at = head;
        std::iter::from_fn(move || {
            if at == SlabIndex::NONE {
                return None;
            }
            let slot = self.slab.get(at);
            at = slot.next;
            Some(slot.to_order())
        })
    }

    /// Moves the dense window to start at `new_base_price`.
    ///
    /// Purely a performance operation: orders, priorities and every query
    /// except [`base_price`](Self::base_price) are unaffected. Any base is
    /// accepted; a window reaching past `i64::MAX` is cut short. Cost is
    /// proportional to the orders and levels in the old and new windows plus
    /// the deep levels, and it may allocate, so call it off the hot path.
    #[cold]
    pub fn recenter(&mut self, new_base_price: Price) {
        for side in &mut self.sides {
            side.recenter(&mut self.slab, new_base_price);
        }
    }

    /// First price of the dense window.
    #[must_use]
    pub fn base_price(&self) -> Price {
        self.sides[0].base_price()
    }

    /// Highest resting bid price.
    #[must_use]
    pub fn best_bid(&self) -> Option<Price> {
        self.best(Side::Bid)
    }

    /// Lowest resting ask price.
    #[must_use]
    pub fn best_ask(&self) -> Option<Price> {
        self.best(Side::Ask)
    }

    fn best(&self, side: Side) -> Option<Price> {
        self.sides[side as usize].best_level().map(|l| l.price)
    }

    /// Number of resting orders.
    #[must_use]
    pub fn order_count(&self) -> usize {
        self.slab.len()
    }

    /// Resting orders the slab can hold without allocating. Under `Fixed` this
    /// is the hard limit; under `Growable` it rises as pages are added.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slab.capacity()
    }

    /// Up to `depth` levels of one side, best first. Allocates the result.
    #[must_use]
    pub fn l2_snapshot(&self, side: Side, depth: usize) -> Vec<L2Level> {
        let mut levels = Vec::new();
        let _ = self.sides[side as usize].try_for_each_level(|level| {
            if levels.len() == depth {
                return ControlFlow::Break(());
            }
            levels.push(L2Level::from(level));
            ControlFlow::Continue(())
        });
        levels
    }

    /// Writes the best levels of one side to the front of `out`, best first,
    /// and returns how many were written. Never allocates.
    ///
    /// Equivalent to [`l2_snapshot`](Self::l2_snapshot) with a depth of
    /// `out.len()`. If the side has fewer levels than that, the rest of `out`
    /// is left untouched.
    #[must_use = "only the returned number of leading elements is meaningful"]
    pub fn l2_snapshot_into(&self, side: Side, out: &mut [L2Level]) -> usize {
        let mut written = 0;
        let _ = self.sides[side as usize].try_for_each_level(|level| {
            let Some(slot) = out.get_mut(written) else {
                return ControlFlow::Break(());
            };
            *slot = L2Level::from(level);
            written += 1;
            ControlFlow::Continue(())
        });
        written
    }

    /// The resting order with this id; `qty` is its open quantity.
    #[must_use]
    pub fn order(&self, order_id: OrderId) -> Option<NewOrder> {
        if order_id.0 == 0 {
            return None;
        }
        let idx = self.index.get(order_id)?;
        Some(self.slab.get(idx).to_order())
    }

    /// Orders resting at one price, in time priority.
    pub fn orders_at(&self, side: Side, price: Price) -> impl Iterator<Item = NewOrder> + '_ {
        let level = self.sides[side as usize].level(price);
        self.queue(level.map_or(SlabIndex::NONE, |l| l.head))
    }

    /// Asserts every internal invariant, and that the book is not crossed.
    #[cfg(test)]
    fn check(&self) {
        self.check_structure();
        assert!(!self.is_locked() && !self.is_crossed(), "{self:?}");
    }

    /// Asserts every invariant that also holds for locked and crossed books.
    #[cfg(test)]
    fn check_structure(&self) {
        self.slab.check();
        self.index.check();
        let orders: usize = self.sides.iter().map(|side| side.check(&self.slab)).sum();
        assert_eq!(orders, self.slab.len());
        assert_eq!(orders, self.index.len());
        for side in [Side::Bid, Side::Ask] {
            for level in self.l2_snapshot(side, usize::MAX) {
                for order in self.orders_at(side, level.price) {
                    assert_eq!(self.order(order.order_id), Some(order));
                }
            }
        }
    }
}

impl Default for OrderBook {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for OrderBook {
    /// A summary; the full storage is megabytes of mostly empty slots.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OrderBook")
            .field("best_bid", &self.best_bid())
            .field("best_ask", &self.best_ask())
            .field("order_count", &self.order_count())
            .field("capacity", &self.capacity())
            .field("base_price", &self.base_price())
            .finish()
    }
}

/// Field checks shared by `Add` and `Modify`.
fn validate(id: OrderId, price: Price, qty: Qty) -> Result<(), RejectReason> {
    if id.0 == 0 {
        Err(RejectReason::InvalidOrderId)
    } else if price == Price::INVALID {
        Err(RejectReason::InvalidPrice)
    } else if qty.0 == 0 {
        Err(RejectReason::InvalidQty)
    } else {
        Ok(())
    }
}

/// Whether a taker limited to `limit` may trade at `maker_price`.
#[inline]
fn is_marketable(taker_side: Side, limit: Price, maker_price: Price) -> bool {
    match taker_side {
        Side::Bid => limit >= maker_price,
        Side::Ask => limit <= maker_price,
    }
}

#[cfg(test)]
mod review_regression_tests {
    use super::*;
    use crate::TraderId;

    #[test]
    fn fixed_power_of_two_book_full_does_not_grow_index() {
        let mut book = OrderBook::with_capacity_policy(CapacityPolicy::Fixed(4)).unwrap();
        let initial_index_cap = book.index.table_len();
        let mut events = Vec::new();
        for id in 1..=4u64 {
            let order = NewOrder {
                order_id: OrderId(id),
                trader_id: TraderId(1),
                side: Side::Bid,
                price: Price(100),
                qty: Qty(10),
                tif: TimeInForce::Gtc,
                stp: StpMode::None,
                timestamp: Timestamp(id),
            };
            book.process(Command::Add(order), &mut events).unwrap();
        }
        assert_eq!(book.index.table_len(), initial_index_cap);

        let rejected = NewOrder {
            order_id: OrderId(5),
            trader_id: TraderId(1),
            side: Side::Bid,
            price: Price(100),
            qty: Qty(10),
            tif: TimeInForce::Gtc,
            stp: StpMode::None,
            timestamp: Timestamp(5),
        };
        events.clear();
        assert_eq!(
            book.process(Command::Add(rejected), &mut events),
            Err(RejectReason::BookFull)
        );
        assert!(events.is_empty());
        assert_eq!(book.index.table_len(), initial_index_cap);
    }
}

#[cfg(test)]
mod l2_snapshot_into_tests {
    use super::*;
    use crate::{TraderId, LADDER_TICKS};

    const STALE: L2Level = L2Level {
        price: Price::INVALID,
        qty: Qty(u64::MAX),
        order_count: u32::MAX,
    };

    /// A book based at 0 with one order per `(side, price, qty)`.
    fn book(orders: &[(Side, i64, u64)]) -> OrderBook {
        let mut book = OrderBook::new();
        for (id, &(side, price, qty)) in (1..).zip(orders) {
            let order = NewOrder {
                order_id: OrderId(id),
                trader_id: TraderId(1),
                side,
                price: Price(price),
                qty: Qty(qty),
                tif: TimeInForce::PostOnly,
                stp: StpMode::None,
                timestamp: Timestamp(id),
            };
            book.process(Command::Add(order), &mut Vec::new()).unwrap();
        }
        book.check();
        book
    }

    /// Compares both sides with `l2_snapshot` for one buffer length.
    fn assert_parity(book: &OrderBook, len: usize) {
        for side in [Side::Bid, Side::Ask] {
            let expected = book.l2_snapshot(side, len);
            let mut out = vec![STALE; len];
            let written = book.l2_snapshot_into(side, &mut out);
            assert_eq!(out[..written], expected, "{side:?}, len {len}");
            assert!(out[written..].iter().all(|level| *level == STALE));
        }
    }

    fn three_levels_a_side() -> OrderBook {
        book(&[
            (Side::Bid, 99, 5),
            (Side::Bid, 97, 7),
            (Side::Bid, 99, 6),
            (Side::Bid, 20, 1),
            (Side::Ask, 101, 2),
            (Side::Ask, 300, 3),
            (Side::Ask, 102, 4),
            (Side::Ask, 102, 9),
        ])
    }

    #[test]
    fn empty_book_writes_nothing() {
        let book = OrderBook::new();
        assert_eq!(book.l2_snapshot_into(Side::Bid, &mut [STALE; 4]), 0);
        assert_parity(&book, 4);
        assert_parity(&book, 0);
    }

    #[test]
    fn fewer_levels_than_the_buffer() {
        let book = three_levels_a_side();
        assert_eq!(book.l2_snapshot_into(Side::Bid, &mut [STALE; 8]), 3);
        assert_parity(&book, 8);
    }

    #[test]
    fn exact_fit() {
        let book = three_levels_a_side();
        let mut out = [STALE; 3];
        assert_eq!(book.l2_snapshot_into(Side::Bid, &mut out), 3);
        let level = |price, qty, order_count| L2Level {
            price: Price(price),
            qty: Qty(qty),
            order_count,
        };
        assert_eq!(out, [level(99, 11, 2), level(97, 7, 1), level(20, 1, 1)]);
        assert_parity(&book, 3);
    }

    #[test]
    fn zero_length_buffer() {
        let book = three_levels_a_side();
        assert_eq!(book.l2_snapshot_into(Side::Ask, &mut []), 0);
        assert_parity(&book, 0);
    }

    #[test]
    fn truncates_to_the_buffer() {
        let book = three_levels_a_side();
        assert_eq!(book.l2_snapshot_into(Side::Ask, &mut [STALE; 2]), 2);
        assert_parity(&book, 1);
        assert_parity(&book, 2);
    }

    #[test]
    fn dense_and_deep_levels_on_both_sides() {
        let top = LADDER_TICKS as i64;
        // Deep bids below the window, deep asks above it.
        let mut straddling = book(&[
            (Side::Bid, 10, 1),
            (Side::Bid, 5, 2),
            (Side::Bid, -1, 3),
            (Side::Bid, -500, 4),
            (Side::Ask, 11, 5),
            (Side::Ask, top - 1, 6),
            (Side::Ask, top, 7),
            (Side::Ask, top + 900, 8),
        ]);
        for len in 0..=6 {
            assert_parity(&straddling, len);
        }
        // Moving the window makes deep levels the best ones on either side.
        for base in [-top, -500, 6, 11, top, 10 * top] {
            straddling.recenter(Price(base));
            for len in 0..=6 {
                assert_parity(&straddling, len);
            }
        }
    }
}
