//! Pre-warmed lookup table of the historical resting orders.

use lob_core::{OrderId, Price, Side};

/// What the queue tracker remembers about a historical order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Tracked {
    pub(crate) price: Price,
    pub(crate) qty: u64,
    /// When the order got its place in the queue; smaller is earlier.
    pub(crate) seq: u64,
    /// Part of `qty` that strategy orders have already taken.
    pub(crate) depleted: u64,
    pub(crate) side: Side,
}

/// Id 0 marks an empty slot. The book refuses that id, so it never gets here.
#[derive(Clone, Copy)]
struct Slot {
    id: u64,
    value: Tracked,
}

const EMPTY: Slot = Slot {
    id: 0,
    value: Tracked {
        price: Price::INVALID,
        qty: 0,
        seq: 0,
        depleted: 0,
        side: Side::Bid,
    },
};

/// Linear-probing hash table at no more than 50% load. Removal shifts later
/// slots back, so there are no tombstones.
pub(crate) struct OrderMap {
    slots: Box<[Slot]>,
    mask: usize,
    shift: u32,
    len: usize,
}

impl OrderMap {
    /// Room for `orders` orders before the table has to grow.
    pub(crate) fn with_capacity(orders: usize) -> Self {
        Self::with_slots(orders.saturating_mul(2).max(2).next_power_of_two())
    }

    fn with_slots(slots: usize) -> Self {
        Self {
            slots: vec![EMPTY; slots].into_boxed_slice(),
            mask: slots - 1,
            shift: 64 - slots.trailing_zeros(),
            len: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn home(&self, id: u64) -> usize {
        (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    /// Position of `id`, or of the empty slot where it belongs.
    #[inline]
    fn probe(&self, id: u64) -> usize {
        let mut at = self.home(id);
        while self.slots[at].id != 0 && self.slots[at].id != id {
            at = (at + 1) & self.mask;
        }
        at
    }

    #[inline]
    pub(crate) fn get(&self, id: OrderId) -> Option<&Tracked> {
        let slot = &self.slots[self.probe(id.0)];
        (slot.id != 0).then_some(&slot.value)
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, id: OrderId) -> Option<&mut Tracked> {
        let at = self.probe(id.0);
        let slot = &mut self.slots[at];
        (slot.id != 0).then_some(&mut slot.value)
    }

    /// Adds an order, or replaces the one with the same id.
    #[inline]
    pub(crate) fn insert(&mut self, id: OrderId, value: Tracked) {
        debug_assert_ne!(id.0, 0);
        if self.len >= self.slots.len() / 2 {
            self.grow();
        }
        let at = self.probe(id.0);
        self.len += usize::from(self.slots[at].id == 0);
        self.slots[at] = Slot { id: id.0, value };
    }

    #[cold]
    fn grow(&mut self) {
        let mut bigger = Self::with_slots(self.slots.len() * 2);
        for slot in self.slots.iter().filter(|slot| slot.id != 0) {
            let at = bigger.probe(slot.id);
            bigger.slots[at] = *slot;
        }
        bigger.len = self.len;
        *self = bigger;
    }

    #[inline]
    pub(crate) fn remove(&mut self, id: OrderId) -> Option<Tracked> {
        let mut hole = self.probe(id.0);
        if self.slots[hole].id == 0 {
            return None;
        }
        let removed = self.slots[hole].value;
        let mut at = hole;
        loop {
            at = (at + 1) & self.mask;
            let id = self.slots[at].id;
            if id == 0 {
                break;
            }
            // Move it back unless its home lies cyclically in (hole, at].
            let displacement = at.wrapping_sub(self.home(id)) & self.mask;
            if displacement >= at.wrapping_sub(hole) & self.mask {
                self.slots[hole] = self.slots[at];
                hole = at;
            }
        }
        self.slots[hole] = EMPTY;
        self.len -= 1;
        Some(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimRng;
    use std::collections::HashMap;

    #[test]
    fn behaves_like_a_hash_map() {
        let mut rng = SimRng::new(11);
        let mut map = OrderMap::with_capacity(4);
        let mut model = HashMap::new();
        for seq in 0..200_000 {
            // Few distinct ids, so that every operation finds hits and misses.
            let id = OrderId(1 + rng.below(700));
            if rng.below(2) == 0 {
                let value = Tracked { seq, ..EMPTY.value };
                map.insert(id, value);
                model.insert(id, value);
            } else {
                assert_eq!(map.remove(id), model.remove(&id));
            }
            let probe = OrderId(1 + rng.below(700));
            assert_eq!(map.get(probe), model.get(&probe));
            assert_eq!(map.len(), model.len());
        }
    }
}
