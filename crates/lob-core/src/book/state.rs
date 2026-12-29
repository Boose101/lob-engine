//! Venue deltas, applied exactly as reported (RFC 0001 §1.6).

use super::{validate, OrderBook};
use crate::api::{CancelReason, Command, Event, EventSink, NewOrder, RejectReason};
use crate::types::{OrderId, Price, Qty, Timestamp};

/// Book state: mirrors a venue without matching.
///
/// These operations never trade, and never fail because the book would become
/// locked or crossed. Watch [`is_locked`](Self::is_locked) and
/// [`is_crossed`](Self::is_crossed) for that. On `Err` nothing has changed.
impl OrderBook {
    /// Rests an order that the venue reports as resting, at the back of the
    /// queue at its price.
    ///
    /// Its time in force and self-trade prevention mode are stored but have no
    /// effect: that the order rests is a fact.
    ///
    /// # Errors
    /// Checked in this order: [`RejectReason::InvalidOrderId`] for id 0,
    /// [`InvalidPrice`](RejectReason::InvalidPrice) for [`Price::INVALID`],
    /// [`InvalidQty`](RejectReason::InvalidQty) for quantity 0,
    /// [`DuplicateOrderId`](RejectReason::DuplicateOrderId) if the id is
    /// resting, `InvalidQty` if the level's total would overflow, and
    /// [`BookFull`](RejectReason::BookFull).
    pub fn insert(&mut self, order: &NewOrder) -> Result<(), RejectReason> {
        validate(order.order_id, order.price, order.qty)?;
        if self.index.get(order.order_id).is_some() {
            return Err(RejectReason::DuplicateOrderId);
        }
        self.check_level_total(order.side, order.price, 0, order.qty)?;
        if !(self.slab.reserve_one() && self.index.reserve_one()) {
            return Err(RejectReason::BookFull);
        }
        let idx = self.slab.insert(order);
        self.index.insert(order.order_id, idx);
        self.sides[order.side as usize].push_back(&mut self.slab, idx);
        Ok(())
    }

    /// Takes `by` off an order, be it executed or canceled, and returns what is
    /// left. The order keeps its place in the queue. If nothing is left, it is
    /// removed.
    ///
    /// # Errors
    /// [`RejectReason::InvalidOrderId`] for id 0,
    /// [`InvalidQty`](RejectReason::InvalidQty) if `by` is 0,
    /// [`OrderNotFound`](RejectReason::OrderNotFound), or `InvalidQty` if `by`
    /// exceeds the open quantity, checked in this order.
    pub fn reduce(&mut self, order_id: OrderId, by: Qty) -> Result<Qty, RejectReason> {
        if order_id.0 == 0 {
            return Err(RejectReason::InvalidOrderId);
        }
        if by.0 == 0 {
            return Err(RejectReason::InvalidQty);
        }
        let idx = self
            .index
            .get(order_id)
            .ok_or(RejectReason::OrderNotFound)?;
        let slot = self.slab.get(idx);
        let (side, open) = (slot.side as usize, slot.qty.0);
        let left = open.checked_sub(by.0).ok_or(RejectReason::InvalidQty)?;
        if left == 0 {
            self.sides[side].unlink(&mut self.slab, idx);
            self.release(idx, order_id);
        } else {
            self.sides[side].reduce(&mut self.slab, idx, by.0);
        }
        Ok(Qty(left))
    }

    /// Removes an order and returns it as it was.
    ///
    /// # Errors
    /// [`RejectReason::InvalidOrderId`] for id 0, or
    /// [`OrderNotFound`](RejectReason::OrderNotFound).
    pub fn remove(&mut self, order_id: OrderId) -> Result<NewOrder, RejectReason> {
        if order_id.0 == 0 {
            return Err(RejectReason::InvalidOrderId);
        }
        let idx = self
            .index
            .get(order_id)
            .ok_or(RejectReason::OrderNotFound)?;
        let order = self.slab.get(idx).to_order();
        self.sides[order.side as usize].unlink(&mut self.slab, idx);
        self.release(idx, order_id);
        Ok(order)
    }

    /// Replaces an order by one with a new id, price and quantity, in a single
    /// step, and returns the old one.
    ///
    /// The new order goes to the back of its queue, even if the price is the
    /// same. It keeps the side, owner, time in force and self-trade prevention
    /// mode. `new_id` may equal `order_id`.
    ///
    /// # Errors
    /// Checked in this order: [`RejectReason::InvalidOrderId`] if either id is 0,
    /// [`InvalidPrice`](RejectReason::InvalidPrice),
    /// [`InvalidQty`](RejectReason::InvalidQty) for quantity 0,
    /// [`OrderNotFound`](RejectReason::OrderNotFound) for the old id,
    /// [`DuplicateOrderId`](RejectReason::DuplicateOrderId) if another order
    /// has the new one, and `InvalidQty` if the level's total would overflow
    /// once the old order has left. The old order is still in place then. Never
    /// [`BookFull`](RejectReason::BookFull), since the new order takes over the
    /// room of the old one.
    pub fn replace(
        &mut self,
        order_id: OrderId,
        new_id: OrderId,
        new_price: Price,
        new_qty: Qty,
        timestamp: Timestamp,
    ) -> Result<NewOrder, RejectReason> {
        if order_id.0 == 0 {
            return Err(RejectReason::InvalidOrderId);
        }
        validate(new_id, new_price, new_qty)?;
        let idx = self
            .index
            .get(order_id)
            .ok_or(RejectReason::OrderNotFound)?;
        if new_id != order_id && self.index.get(new_id).is_some() {
            return Err(RejectReason::DuplicateOrderId);
        }
        let old = self.slab.get(idx).to_order();
        let leaving = if new_price == old.price { old.qty.0 } else { 0 };
        self.check_level_total(old.side, new_price, leaving, new_qty)?;

        // Nothing below can fail: the order keeps its slot, and its index entry
        // makes room for the new one.
        let side = old.side as usize;
        self.sides[side].unlink(&mut self.slab, idx);
        if new_id != order_id {
            self.index.remove(order_id);
            self.index.insert(new_id, idx);
        }
        let slot = self.slab.get_mut(idx);
        slot.order_id = new_id;
        slot.price = new_price;
        slot.qty = new_qty;
        slot.timestamp = timestamp;
        self.sides[side].push_back(&mut self.slab, idx);
        Ok(old)
    }

    /// Applies a command as a venue's report instead of a request: the
    /// counterpart of [`process`](Self::process) that never matches.
    ///
    /// | Command | Effect | Event |
    /// |---|---|---|
    /// | `Add` | [`insert`](Self::insert), whatever the time in force | `Accepted` |
    /// | `Cancel` | [`remove`](Self::remove) | `Canceled` by the user |
    /// | `Modify`, same price, same or lower quantity | [`reduce`](Self::reduce) to it | `Modified`, priority kept |
    /// | any other `Modify` | [`replace`](Self::replace) under the same id | `Modified`, priority lost |
    ///
    /// Emits exactly that one event, never a `Trade`.
    ///
    /// # Errors
    /// Those of the operation. On `Err` the book is unchanged and nothing was
    /// emitted.
    pub fn apply_delta(
        &mut self,
        delta: Command,
        sink: &mut impl EventSink,
    ) -> Result<(), RejectReason> {
        let event = match delta {
            Command::Add(order) => {
                self.insert(&order)?;
                Event::Accepted {
                    order_id: order.order_id,
                }
            }
            Command::Cancel { order_id } => Event::Canceled {
                order_id,
                remaining_qty: self.remove(order_id)?.qty,
                reason: CancelReason::User,
            },
            Command::Modify {
                order_id,
                new_price,
                new_qty,
                timestamp,
            } => {
                validate(order_id, new_price, new_qty)?;
                let idx = self
                    .index
                    .get(order_id)
                    .ok_or(RejectReason::OrderNotFound)?;
                let slot = self.slab.get(idx);
                let (side, price, open) = (slot.side as usize, slot.price, slot.qty.0);
                let lost_priority = new_price != price || new_qty.0 > open;
                if lost_priority {
                    self.replace(order_id, order_id, new_price, new_qty, timestamp)?;
                } else if new_qty.0 < open {
                    self.sides[side].reduce(&mut self.slab, idx, open - new_qty.0);
                }
                Event::Modified {
                    order_id,
                    new_price,
                    new_qty,
                    lost_priority,
                }
            }
        };
        sink.on_event(event);
        Ok(())
    }

    /// Whether the best bid equals the best ask. Never the case unless venue
    /// deltas say so.
    #[inline]
    #[must_use]
    pub fn is_locked(&self) -> bool {
        matches!((self.best_bid(), self.best_ask()), (Some(bid), Some(ask)) if bid == ask)
    }

    /// Whether the best bid is higher than the best ask. Never the case unless
    /// venue deltas say so. A locked book is not crossed.
    #[inline]
    #[must_use]
    pub fn is_crossed(&self) -> bool {
        matches!((self.best_bid(), self.best_ask()), (Some(bid), Some(ask)) if bid > ask)
    }
}
