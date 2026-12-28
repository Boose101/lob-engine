//! Open-addressed order-id lookup table (RFC 0001 §1.4).

use std::mem::size_of;

use crate::api::{CapacityError, CapacityPolicy};
use crate::slab::SlabIndex;
use crate::types::OrderId;

const _: () = assert!(size_of::<IndexEntry>() == 16);

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct IndexEntry {
    /// `OrderId(0)` marks an empty entry.
    order_id: OrderId,
    slot: SlabIndex,
    _pad: u32,
}

impl IndexEntry {
    const EMPTY: Self = Self {
        order_id: OrderId(0),
        slot: SlabIndex::NONE,
        _pad: 0,
    };

    fn is_empty(&self) -> bool {
        self.order_id.0 == 0
    }
}

/// Linear-probing hash table at no more than 50% load. Deletion shifts later
/// entries back, so there are no tombstones.
///
/// `OrderId(0)` must never be passed in.
pub(crate) struct OrderIndex {
    entries: Box<[IndexEntry]>,
    mask: usize,
    shift: u32,
    len: usize,
}

impl OrderIndex {
    /// Sizes the table for the policy's (initial) capacity. A `Fixed` table
    /// is big enough for its maximum and therefore never grows.
    pub(crate) fn new(policy: CapacityPolicy) -> Result<Self, CapacityError> {
        let (CapacityPolicy::Fixed(orders)
        | CapacityPolicy::Growable {
            initial_capacity: orders,
        }) = policy;
        let capacity = orders
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)
            .ok_or(CapacityError::TooLarge)?
            .max(2);
        Ok(Self::with_table_size(capacity))
    }

    #[cfg(test)]
    pub(crate) fn table_len(&self) -> usize {
        self.entries.len()
    }

    fn with_table_size(capacity: usize) -> Self {
        debug_assert!(capacity.is_power_of_two() && capacity >= 2);
        Self {
            entries: vec![IndexEntry::EMPTY; capacity].into_boxed_slice(),
            mask: capacity - 1,
            shift: 64 - capacity.trailing_zeros(),
            len: 0,
        }
    }

    #[inline]
    fn home(&self, id: OrderId) -> usize {
        (id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    /// Position of `id`, or of the empty entry where it would be inserted.
    #[inline]
    fn probe(&self, id: OrderId) -> usize {
        debug_assert_ne!(id.0, 0);
        let mut at = self.home(id);
        while !self.entries[at].is_empty() && self.entries[at].order_id != id {
            at = (at + 1) & self.mask;
        }
        at
    }

    #[inline]
    pub(crate) fn get(&self, id: OrderId) -> Option<SlabIndex> {
        let entry = &self.entries[self.probe(id)];
        (!entry.is_empty()).then_some(entry.slot)
    }

    /// Makes sure one more entry fits within 50% load, doubling the table if
    /// needed. Returns `false`, changing nothing, if the size would overflow.
    pub(crate) fn reserve_one(&mut self) -> bool {
        self.len < self.entries.len() / 2 || self.grow()
    }

    #[cold]
    fn grow(&mut self) -> bool {
        let Some(capacity) = self.entries.len().checked_mul(2) else {
            return false;
        };
        let mut bigger = Self::with_table_size(capacity);
        for entry in self.entries.iter().filter(|e| !e.is_empty()) {
            let at = bigger.probe(entry.order_id);
            bigger.entries[at] = *entry;
        }
        bigger.len = self.len;
        *self = bigger;
        true
    }

    /// Inserts an id that is not present.
    ///
    /// # Panics
    /// If the table cannot grow; callers establish room before mutating the
    /// book.
    pub(crate) fn insert(&mut self, id: OrderId, slot: SlabIndex) {
        assert!(self.reserve_one(), "index entry must be available");
        let at = self.probe(id);
        debug_assert!(self.entries[at].is_empty());
        self.entries[at] = IndexEntry {
            order_id: id,
            slot,
            _pad: 0,
        };
        self.len += 1;
    }

    /// Removes `id` if present, closing the gap by backward shifting.
    pub(crate) fn remove(&mut self, id: OrderId) {
        let mut hole = self.probe(id);
        if self.entries[hole].is_empty() {
            return;
        }
        let mut at = hole;
        loop {
            at = (at + 1) & self.mask;
            let entry = self.entries[at];
            if entry.is_empty() {
                break;
            }
            // Move the entry unless its home lies cyclically in (hole, at].
            let from_home = at.wrapping_sub(self.home(entry.order_id)) & self.mask;
            if from_home >= at.wrapping_sub(hole) & self.mask {
                self.entries[hole] = entry;
                hole = at;
            }
        }
        self.entries[hole] = IndexEntry::EMPTY;
        self.len -= 1;
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Asserts the load bound and that every stored entry is reachable.
    #[cfg(test)]
    pub(crate) fn check(&self) {
        let live = self.entries.iter().filter(|e| !e.is_empty());
        assert_eq!(live.clone().count(), self.len);
        assert!(self.len <= self.entries.len() / 2);
        for entry in live {
            assert_eq!(self.get(entry.order_id), Some(entry.slot));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use proptest::prelude::*;

    use super::*;

    fn growable(initial_capacity: usize) -> OrderIndex {
        OrderIndex::new(CapacityPolicy::Growable { initial_capacity }).unwrap()
    }

    #[test]
    fn initial_table_sizes() {
        for (orders, size) in [(0, 2), (1, 2), (2, 4), (3, 8), (4, 8), (1000, 2048)] {
            assert_eq!(growable(orders).entries.len(), size);
        }
        let huge = CapacityPolicy::Growable {
            initial_capacity: usize::MAX,
        };
        assert_eq!(OrderIndex::new(huge).err(), Some(CapacityError::TooLarge));
    }

    #[test]
    fn fixed_table_never_grows() {
        for max in [1, 2, 3, 5, 100] {
            let mut index = OrderIndex::new(CapacityPolicy::Fixed(max)).unwrap();
            let size = index.entries.len();
            for id in 1..=max as u64 {
                index.insert(OrderId(id), SlabIndex(id as u32));
            }
            assert_eq!(index.entries.len(), size);
            index.check();
        }
    }

    /// Clusters that wrap past the end of the table survive any deletion.
    #[test]
    fn backward_shift_handles_wrapped_clusters() {
        let table = growable(8);
        let last = table.entries.len() - 1;
        let homed = |home: usize| {
            (1..)
                .map(OrderId)
                .filter(|&id| table.home(id) == home)
                .take(3)
                .collect::<Vec<_>>()
        };
        let ids = [homed(last), homed(0)].concat();
        for &victim in &ids {
            let mut index = growable(8);
            for &id in &ids {
                index.insert(id, SlabIndex(id.0 as u32));
            }
            index.remove(victim);
            index.check();
            for &id in &ids {
                assert_eq!(index.get(id).is_some(), id != victim);
            }
        }
    }

    proptest! {
        #[test]
        fn behaves_like_a_hash_map(ops in prop::collection::vec((any::<bool>(), 1u64..64), 0..400)) {
            let mut index = growable(0);
            let mut model = HashMap::new();
            for (n, (insert, id)) in ops.into_iter().enumerate() {
                // Exercise large ids as well as dense ones.
                let id = if id % 2 == 0 { OrderId(id) } else { OrderId(u64::MAX - id) };
                if insert && !model.contains_key(&id) {
                    index.insert(id, SlabIndex(n as u32));
                    model.insert(id, n as u32);
                } else if !insert {
                    index.remove(id);
                    model.remove(&id);
                }
                index.check();
                prop_assert_eq!(index.len(), model.len());
                for (&id, &slot) in &model {
                    prop_assert_eq!(index.get(id), Some(SlabIndex(slot)));
                }
            }
        }
    }
}
