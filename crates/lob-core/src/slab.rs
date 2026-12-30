//! Paged slab arena for resting orders (RFC 0001 §1.2).

use std::mem::{align_of, size_of};

use crate::api::{CapacityError, CapacityPolicy, NewOrder};
use crate::types::{OrderId, Price, Qty, Side, StpMode, TimeInForce, Timestamp, TraderId};

pub(crate) const PAGE_SHIFT: u32 = 14;
/// Order slots per slab page. A page is 1 MiB; storage grows one page at a time.
pub const PAGE_SIZE: usize = 16_384;
const PAGE_MASK: usize = PAGE_SIZE - 1;
/// Most slots a growable slab may hold: whole pages below the `u32` sentinel.
const MAX_SLOTS: usize = (u32::MAX as usize) & !PAGE_MASK;

const _: () = assert!(size_of::<OrderSlot>() == 64 && align_of::<OrderSlot>() == 64);
const _: () = assert!(PAGE_SIZE.is_power_of_two() && PAGE_SIZE == (1 << PAGE_SHIFT));

/// Stable handle to a slot. Pages never move, so handles never go stale while
/// the order is live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct SlabIndex(pub(crate) u32);

impl SlabIndex {
    pub(crate) const NONE: Self = Self(u32::MAX);
}

/// `OrderSlot::level_idx` of an order resting outside the dense window.
pub(crate) const DEEP_LEVEL: u32 = u32::MAX;

const OCCUPIED: u8 = 1;

/// One resting order, or a free-list node when the occupied flag is clear.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
pub(crate) struct OrderSlot {
    pub(crate) order_id: OrderId,
    pub(crate) price: Price,
    pub(crate) qty: Qty,
    pub(crate) timestamp: Timestamp,
    pub(crate) trader_id: TraderId,
    pub(crate) prev: SlabIndex,
    /// Next order in the FIFO, or next free slot when unoccupied.
    pub(crate) next: SlabIndex,
    /// Dense ladder index, or [`DEEP_LEVEL`].
    pub(crate) level_idx: u32,
    pub(crate) side: Side,
    pub(crate) tif: TimeInForce,
    pub(crate) stp: StpMode,
    /// Bit 0: occupied.
    pub(crate) flags: u8,
    _pad: [u8; 12],
}

impl OrderSlot {
    pub(crate) const EMPTY: Self = Self {
        order_id: OrderId(0),
        price: Price::INVALID,
        qty: Qty(0),
        timestamp: Timestamp(0),
        trader_id: TraderId(0),
        prev: SlabIndex::NONE,
        next: SlabIndex::NONE,
        level_idx: DEEP_LEVEL,
        side: Side::Bid,
        tif: TimeInForce::Gtc,
        stp: StpMode::None,
        flags: 0,
        _pad: [0; 12],
    };

    /// An occupied, not yet linked slot for `order`.
    fn occupied(order: &NewOrder) -> Self {
        Self {
            order_id: order.order_id,
            price: order.price,
            qty: order.qty,
            timestamp: order.timestamp,
            trader_id: order.trader_id,
            side: order.side,
            tif: order.tif,
            stp: order.stp,
            flags: OCCUPIED,
            ..Self::EMPTY
        }
    }

    pub(crate) fn is_occupied(&self) -> bool {
        self.flags & OCCUPIED != 0
    }

    pub(crate) fn to_order(self) -> NewOrder {
        NewOrder {
            order_id: self.order_id,
            trader_id: self.trader_id,
            side: self.side,
            price: self.price,
            qty: self.qty,
            tif: self.tif,
            stp: self.stp,
            timestamp: self.timestamp,
        }
    }
}

/// Paged arena with an intrusive free list threaded through `OrderSlot::next`.
pub(crate) struct OrderSlab {
    // Thin 8-byte page pointers; the array length lets LLVM drop the bounds
    // check on the masked in-page offset.
    pages: Vec<Box<[OrderSlot; PAGE_SIZE]>>,
    free_head: SlabIndex,
    len: usize,
    /// Slots linked so far (free or occupied).
    capacity: usize,
    /// Slots that may ever be linked. Equals `capacity` under `Fixed`.
    limit: usize,
}

impl OrderSlab {
    pub(crate) fn new(policy: CapacityPolicy) -> Result<Self, CapacityError> {
        let (prewarm, limit) = match policy {
            // Rejecting zero keeps every page non-empty, so `page_len - 1`
            // in `add_page` cannot underflow.
            CapacityPolicy::Fixed(0) => return Err(CapacityError::Zero),
            CapacityPolicy::Fixed(max) if max >= u32::MAX as usize => {
                return Err(CapacityError::TooLarge)
            }
            CapacityPolicy::Fixed(max) => (max, max),
            CapacityPolicy::Growable { initial_capacity } if initial_capacity > MAX_SLOTS => {
                return Err(CapacityError::TooLarge)
            }
            CapacityPolicy::Growable { initial_capacity } => (initial_capacity.max(1), MAX_SLOTS),
        };
        let page_count = prewarm.div_ceil(PAGE_SIZE);
        let mut slab = Self {
            pages: Vec::with_capacity(page_count),
            free_head: SlabIndex::NONE,
            len: 0,
            capacity: 0,
            limit,
        };
        for _ in 0..page_count {
            slab.add_page();
        }
        Ok(slab)
    }

    /// Allocates a page and pushes its slots, in ascending order, onto the
    /// front of the free list. The final page of a `Fixed` slab links only the
    /// slots within the limit.
    #[cold]
    fn add_page(&mut self) {
        let base = self.pages.len() * PAGE_SIZE;
        let page_len = PAGE_SIZE.min(self.limit - base);
        // Built on the heap: no 1 MiB stack temporary, even in debug builds.
        let mut page: Box<[OrderSlot; PAGE_SIZE]> = vec![OrderSlot::EMPTY; PAGE_SIZE]
            .into_boxed_slice()
            .try_into()
            .ok()
            .unwrap();
        for (i, slot) in page[..page_len - 1].iter_mut().enumerate() {
            slot.next = SlabIndex((base + i + 1) as u32);
        }
        page[page_len - 1].next = self.free_head;
        self.free_head = SlabIndex(base as u32);
        self.capacity += page_len;
        self.pages.push(page);
    }

    /// Makes sure the next [`insert`](Self::insert) succeeds, growing by a page
    /// if allowed. Returns `false`, changing nothing, if the slab is full.
    pub(crate) fn reserve_one(&mut self) -> bool {
        if self.free_head == SlabIndex::NONE {
            if self.capacity == self.limit {
                return false;
            }
            self.add_page();
        }
        true
    }

    /// Stores `order` in a free slot.
    ///
    /// # Panics
    /// If the slab is full; callers establish room before mutating the book.
    pub(crate) fn insert(&mut self, order: &NewOrder) -> SlabIndex {
        assert!(self.reserve_one(), "slot must be available");
        let idx = self.free_head;
        let slot = self.get_mut(idx);
        let next_free = slot.next;
        *slot = OrderSlot::occupied(order);
        self.free_head = next_free;
        self.len += 1;
        idx
    }

    /// Returns an already unlinked slot to the free list.
    pub(crate) fn remove(&mut self, idx: SlabIndex) {
        let next = self.free_head;
        let slot = self.get_mut(idx);
        debug_assert!(slot.is_occupied());
        *slot = OrderSlot {
            next,
            ..OrderSlot::EMPTY
        };
        self.free_head = idx;
        self.len -= 1;
    }

    #[inline]
    pub(crate) fn get(&self, idx: SlabIndex) -> &OrderSlot {
        let i = idx.0 as usize;
        &self.pages[i >> PAGE_SHIFT][i & PAGE_MASK]
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, idx: SlabIndex) -> &mut OrderSlot {
        let i = idx.0 as usize;
        &mut self.pages[i >> PAGE_SHIFT][i & PAGE_MASK]
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Asserts that the free list holds exactly the unoccupied linked slots.
    #[cfg(test)]
    pub(crate) fn check(&self) {
        let mut free = 0;
        let mut at = self.free_head;
        while at != SlabIndex::NONE {
            assert!((at.0 as usize) < self.capacity);
            assert!(!self.get(at).is_occupied());
            free += 1;
            assert!(free <= self.capacity, "free list cycle");
            at = self.get(at).next;
        }
        let occupied = self.pages.iter().flat_map(|p| p.iter());
        assert_eq!(occupied.filter(|s| s.is_occupied()).count(), self.len);
        assert_eq!(free + self.len, self.capacity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(id: u64) -> NewOrder {
        OrderSlot {
            order_id: OrderId(id),
            ..OrderSlot::EMPTY
        }
        .to_order()
    }

    #[test]
    fn slots_are_handed_out_in_ascending_order_and_reused_lifo() {
        let mut slab = OrderSlab::new(CapacityPolicy::Fixed(3)).unwrap();
        assert_eq!(slab.insert(&order(1)), SlabIndex(0));
        assert_eq!(slab.insert(&order(2)), SlabIndex(1));
        slab.remove(SlabIndex(0));
        slab.check();
        assert_eq!(slab.insert(&order(3)), SlabIndex(0));
        assert_eq!(slab.insert(&order(4)), SlabIndex(2));
        assert!(!slab.reserve_one());
        slab.check();
    }

    #[test]
    fn fixed_caps_the_final_page() {
        for max in [1, PAGE_SIZE - 1, PAGE_SIZE, PAGE_SIZE + 1, 2 * PAGE_SIZE] {
            let mut slab = OrderSlab::new(CapacityPolicy::Fixed(max)).unwrap();
            assert_eq!(slab.pages.len(), max.div_ceil(PAGE_SIZE));
            assert_eq!(slab.capacity(), max);
            slab.check();
            for id in 1..=max {
                assert!(slab.reserve_one());
                slab.insert(&order(id as u64));
            }
            assert!(!slab.reserve_one());
            assert_eq!(slab.pages.len(), max.div_ceil(PAGE_SIZE));
            slab.check();
        }
    }

    #[test]
    fn growable_prewarms_whole_pages_and_grows_without_moving_slots() {
        for (initial, pages) in [(0, 1), (1, 1), (PAGE_SIZE, 1), (PAGE_SIZE + 1, 2)] {
            let policy = CapacityPolicy::Growable {
                initial_capacity: initial,
            };
            assert_eq!(OrderSlab::new(policy).unwrap().pages.len(), pages);
        }
        let mut slab = OrderSlab::new(CapacityPolicy::default()).unwrap();
        let handles: Vec<_> = (1..=2 * PAGE_SIZE as u64 + 1)
            .map(|id| (id, slab.insert(&order(id))))
            .collect();
        assert_eq!(slab.capacity(), 3 * PAGE_SIZE);
        for (id, idx) in handles {
            assert_eq!(slab.get(idx).order_id, OrderId(id));
        }
        slab.check();
    }

    #[test]
    fn impossible_capacities_are_rejected() {
        let new = |policy| OrderSlab::new(policy).err();
        assert_eq!(new(CapacityPolicy::Fixed(0)), Some(CapacityError::Zero));
        for policy in [
            CapacityPolicy::Fixed(u32::MAX as usize),
            CapacityPolicy::Fixed(usize::MAX),
            CapacityPolicy::Growable {
                initial_capacity: MAX_SLOTS + 1,
            },
        ] {
            assert_eq!(new(policy), Some(CapacityError::TooLarge));
        }
    }

    #[test]
    fn max_slots_is_every_whole_page_below_the_sentinel() {
        assert_eq!(MAX_SLOTS, 4_294_950_912);
        assert_eq!(MAX_SLOTS % PAGE_SIZE, 0);
        // One more page would include the sentinel.
        let next = std::hint::black_box(MAX_SLOTS) as u64 + PAGE_SIZE as u64;
        assert!(next > u64::from(u32::MAX));
    }
}
