//! One side of the book: dense price ladder, occupancy bitset and deep
//! fallback (RFC 0001 §1.3).

use std::collections::BTreeMap;
use std::mem::size_of;
use std::ops::ControlFlow;

use crate::slab::{OrderSlab, SlabIndex, DEEP_LEVEL};
use crate::types::{Price, Qty, Side};

/// Number of consecutive ticks, starting at the book's base price, held in the
/// dense ladder. Prices outside that window use the slower deep fallback.
pub const LADDER_TICKS: usize = 4096;
const LEAF_WORDS: usize = LADDER_TICKS / 64;

const _: () = assert!(LEAF_WORDS == 64);
const _: () = assert!(size_of::<PriceLevel>() == 32);

/// FIFO queue of the orders resting at one price.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct PriceLevel {
    pub(crate) total_qty: Qty,
    pub(crate) price: Price,
    pub(crate) head: SlabIndex,
    pub(crate) tail: SlabIndex,
    pub(crate) order_count: u32,
    _pad: u32,
}

impl PriceLevel {
    const EMPTY: Self = Self::at(Price::INVALID);

    const fn at(price: Price) -> Self {
        Self {
            total_qty: Qty(0),
            price,
            head: SlabIndex::NONE,
            tail: SlabIndex::NONE,
            order_count: 0,
            _pad: 0,
        }
    }
}

/// Two-level occupancy bitset over the dense ladder.
struct Bitset {
    leaf: [u64; LEAF_WORDS],
    /// Bit `k` is set iff `leaf[k] != 0`.
    summary: u64,
}

impl Bitset {
    const EMPTY: Self = Self {
        leaf: [0; LEAF_WORDS],
        summary: 0,
    };

    fn set(&mut self, i: usize) {
        self.leaf[i >> 6] |= 1 << (i & 63);
        self.summary |= 1 << (i >> 6);
    }

    fn clear(&mut self, i: usize) {
        self.leaf[i >> 6] &= !(1 << (i & 63));
        if self.leaf[i >> 6] == 0 {
            self.summary &= !(1 << (i >> 6));
        }
    }

    fn first(&self) -> Option<usize> {
        self.lowest_in(self.summary)
    }

    fn last(&self) -> Option<usize> {
        self.highest_in(self.summary)
    }

    /// Lowest set bit above `i`.
    fn next_above(&self, i: usize) -> Option<usize> {
        let (word, bit) = (i >> 6, i & 63);
        // Two shifts, because shifting by 64 is not allowed.
        let rest = self.leaf[word] & ((!0 << bit) << 1);
        if rest != 0 {
            return Some((word << 6) | rest.trailing_zeros() as usize);
        }
        self.lowest_in(self.summary & ((!0 << word) << 1))
    }

    /// Highest set bit below `i`.
    fn next_below(&self, i: usize) -> Option<usize> {
        let (word, bit) = (i >> 6, i & 63);
        let rest = self.leaf[word] & ((1 << bit) - 1);
        if rest != 0 {
            return Some((word << 6) | (63 - rest.leading_zeros() as usize));
        }
        self.highest_in(self.summary & ((1 << word) - 1))
    }

    #[inline]
    fn lowest_in(&self, words: u64) -> Option<usize> {
        (words != 0).then(|| {
            let word = words.trailing_zeros() as usize;
            (word << 6) | self.leaf[word].trailing_zeros() as usize
        })
    }

    #[inline]
    fn highest_in(&self, words: u64) -> Option<usize> {
        (words != 0).then(|| {
            let word = 63 - words.leading_zeros() as usize;
            (word << 6) | (63 - self.leaf[word].leading_zeros() as usize)
        })
    }
}

/// All resting orders of one side, by price level.
pub(crate) struct BookSide {
    side: Side,
    base_price: Price,
    dense: Box<[PriceLevel]>,
    occupied: Bitset,
    /// Levels outside the dense window. Never holds an in-window price.
    deep: BTreeMap<Price, PriceLevel>,
    /// Deep levels that beat every price in the dense window.
    deep_better_count: u32,
}

impl BookSide {
    pub(crate) fn new(side: Side, base_price: Price) -> Self {
        Self {
            side,
            base_price,
            dense: vec![PriceLevel::EMPTY; LADDER_TICKS].into_boxed_slice(),
            occupied: Bitset::EMPTY,
            deep: BTreeMap::new(),
            deep_better_count: 0,
        }
    }

    pub(crate) fn base_price(&self) -> Price {
        self.base_price
    }

    /// Dense index of `price`, or `None` if it lies outside the window. A
    /// window reaching past `i64::MAX` is simply cut short there.
    #[inline]
    fn dense_offset(&self, price: Price) -> Option<usize> {
        let offset = price.0.checked_sub(self.base_price.0)?;
        usize::try_from(offset).ok().filter(|&o| o < LADDER_TICKS)
    }

    /// Whether an out-of-window price beats the whole window.
    fn is_deep_better(&self, price: Price) -> bool {
        match self.side {
            Side::Bid => price > self.base_price,
            Side::Ask => price < self.base_price,
        }
    }

    /// Best-priced level. Touches the `BTreeMap` only if a deep level beats the
    /// window or the window is empty.
    #[inline]
    pub(crate) fn best_level(&self) -> Option<&PriceLevel> {
        if self.deep_better_count == 0 {
            let best = match self.side {
                Side::Bid => self.occupied.last(),
                Side::Ask => self.occupied.first(),
            };
            if let Some(i) = best {
                return Some(&self.dense[i]);
            }
        }
        self.best_deep_level()
    }

    #[cold]
    fn best_deep_level(&self) -> Option<&PriceLevel> {
        let best = match self.side {
            Side::Bid => self.deep.last_key_value(),
            Side::Ask => self.deep.first_key_value(),
        };
        best.map(|(_, level)| level)
    }

    /// The level at `price`, if any order rests there.
    pub(crate) fn level(&self, price: Price) -> Option<&PriceLevel> {
        match self.dense_offset(price) {
            Some(i) => Some(&self.dense[i]).filter(|level| level.order_count > 0),
            None => self.deep.get(&price),
        }
    }

    /// Visits occupied levels from best to worst until `visit` breaks.
    pub(crate) fn try_for_each_level(
        &self,
        mut visit: impl FnMut(&PriceLevel) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        let base = self.base_price;
        match self.side {
            Side::Bid => {
                if self.deep_better_count > 0 {
                    let mut better = self.deep.range(base..).rev();
                    better.try_for_each(|(_, level)| visit(level))?;
                }
                let mut at = self.occupied.last();
                while let Some(i) = at {
                    visit(&self.dense[i])?;
                    at = self.occupied.next_below(i);
                }
                let mut worse = self.deep.range(..base).rev();
                worse.try_for_each(|(_, level)| visit(level))
            }
            Side::Ask => {
                if self.deep_better_count > 0 {
                    let mut better = self.deep.range(..base);
                    better.try_for_each(|(_, level)| visit(level))?;
                }
                let mut at = self.occupied.first();
                while let Some(i) = at {
                    visit(&self.dense[i])?;
                    at = self.occupied.next_above(i);
                }
                let mut worse = self.deep.range(base..);
                worse.try_for_each(|(_, level)| visit(level))
            }
        }
    }

    /// Appends the slot to the queue at its `price`, creating the level if
    /// needed.
    ///
    /// # Panics
    /// If the level total overflows; callers check that before mutating.
    pub(crate) fn push_back(&mut self, slab: &mut OrderSlab, idx: SlabIndex) {
        let (price, qty) = {
            let slot = slab.get(idx);
            (slot.price, slot.qty)
        };
        let (level, level_idx) = match self.dense_offset(price) {
            Some(i) => {
                let level = &mut self.dense[i];
                if level.order_count == 0 {
                    level.price = price;
                    self.occupied.set(i);
                }
                (level, i as u32)
            }
            None => {
                let better = self.is_deep_better(price);
                let count = &mut self.deep_better_count;
                let level = self.deep.entry(price).or_insert_with(|| {
                    *count += u32::from(better);
                    PriceLevel::at(price)
                });
                (level, DEEP_LEVEL)
            }
        };
        let total = level.total_qty.0.checked_add(qty.0);
        level.total_qty = Qty(total.expect("level total checked before mutation"));
        level.order_count += 1;
        let prev = std::mem::replace(&mut level.tail, idx);
        if prev == SlabIndex::NONE {
            level.head = idx;
        } else {
            slab.get_mut(prev).next = idx;
        }
        let slot = slab.get_mut(idx);
        slot.prev = prev;
        slot.next = SlabIndex::NONE;
        slot.level_idx = level_idx;
    }

    /// Unlinks the slot from its queue, dropping the level if it empties. The
    /// slot itself stays allocated.
    pub(crate) fn unlink(&mut self, slab: &mut OrderSlab, idx: SlabIndex) {
        let slot = *slab.get(idx);
        if slot.prev != SlabIndex::NONE {
            slab.get_mut(slot.prev).next = slot.next;
        }
        if slot.next != SlabIndex::NONE {
            slab.get_mut(slot.next).prev = slot.prev;
        }
        let level = self.linked_level_mut(slot.level_idx, slot.price);
        if slot.prev == SlabIndex::NONE {
            level.head = slot.next;
        }
        if slot.next == SlabIndex::NONE {
            level.tail = slot.prev;
        }
        level.total_qty.0 -= slot.qty.0;
        level.order_count -= 1;
        if level.order_count > 0 {
            return;
        }
        if slot.level_idx == DEEP_LEVEL {
            self.deep.remove(&slot.price);
            self.deep_better_count -= u32::from(self.is_deep_better(slot.price));
        } else {
            *level = PriceLevel::EMPTY;
            self.occupied.clear(slot.level_idx as usize);
        }
    }

    /// Takes `by` off a linked order's open quantity, keeping its place in the
    /// queue. `by` must be less than the open quantity.
    pub(crate) fn reduce(&mut self, slab: &mut OrderSlab, idx: SlabIndex, by: u64) {
        let slot = slab.get_mut(idx);
        debug_assert!(by < slot.qty.0);
        slot.qty.0 -= by;
        self.linked_level_mut(slot.level_idx, slot.price)
            .total_qty
            .0 -= by;
    }

    /// The level a linked order belongs to.
    #[inline]
    fn linked_level_mut(&mut self, level_idx: u32, price: Price) -> &mut PriceLevel {
        if level_idx == DEEP_LEVEL {
            self.deep.get_mut(&price).expect("linked level exists")
        } else {
            &mut self.dense[level_idx as usize]
        }
    }

    /// Moves the dense window to start at `new_base`, moving levels in and out
    /// of the deep fallback and recomputing the guard. Queues are untouched.
    #[cold]
    pub(crate) fn recenter(&mut self, slab: &mut OrderSlab, new_base: Price) {
        if new_base == self.base_price {
            return;
        }
        // Everything dense changes index, so lift it all out first.
        let mut moving = Vec::new();
        while let Some(i) = self.occupied.first() {
            moving.push(std::mem::replace(&mut self.dense[i], PriceLevel::EMPTY));
            self.occupied.clear(i);
        }
        self.base_price = new_base;
        let window_end = Price(new_base.0.saturating_add(LADDER_TICKS as i64 - 1));
        let entering = self.deep.range(new_base..=window_end);
        let entering: Vec<Price> = entering.map(|(&price, _)| price).collect();
        moving.extend(entering.iter().filter_map(|price| self.deep.remove(price)));

        for level in moving {
            let level_idx = match self.dense_offset(level.price) {
                Some(i) => {
                    self.dense[i] = level;
                    self.occupied.set(i);
                    i as u32
                }
                None => {
                    self.deep.insert(level.price, level);
                    DEEP_LEVEL
                }
            };
            let mut at = level.head;
            while at != SlabIndex::NONE {
                let slot = slab.get_mut(at);
                slot.level_idx = level_idx;
                at = slot.next;
            }
        }
        let better = self.deep.keys().filter(|&&p| self.is_deep_better(p));
        self.deep_better_count = better.count() as u32;
    }

    /// Asserts every structural invariant; returns the number of orders.
    #[cfg(test)]
    pub(crate) fn check(&self, slab: &OrderSlab) -> usize {
        let bit = |i: usize| self.occupied.leaf[i >> 6] >> (i & 63) & 1 == 1;
        for (i, level) in self.dense.iter().enumerate() {
            assert_eq!(bit(i), level.order_count > 0);
            assert_eq!(level.order_count > 0, level.head != SlabIndex::NONE);
            if bit(i) {
                assert_eq!(self.dense_offset(level.price), Some(i));
            }
        }
        for (k, word) in self.occupied.leaf.iter().enumerate() {
            assert_eq!(self.occupied.summary >> k & 1 == 1, *word != 0);
        }
        for (&price, level) in &self.deep {
            assert_eq!(price, level.price);
            assert_eq!(self.dense_offset(price), None);
            assert!(level.order_count > 0);
        }
        let better = self.deep.keys().filter(|&&p| self.is_deep_better(p));
        assert_eq!(better.count(), self.deep_better_count as usize);

        let mut orders = 0;
        let mut previous: Option<Price> = None;
        let _ = self.try_for_each_level(|level| {
            match previous {
                None => assert_eq!(self.best_level().unwrap().price, level.price),
                Some(p) if self.side == Side::Bid => assert!(level.price < p),
                Some(p) => assert!(level.price > p),
            }
            previous = Some(level.price);
            let (mut total, mut count) = (0u64, 0);
            let (mut prev, mut at) = (SlabIndex::NONE, level.head);
            while at != SlabIndex::NONE {
                let slot = slab.get(at);
                assert!(slot.is_occupied() && slot.qty.0 > 0);
                assert_eq!((slot.side, slot.price), (self.side, level.price));
                assert_eq!(slot.prev, prev);
                let expected = self
                    .dense_offset(slot.price)
                    .map_or(DEEP_LEVEL, |i| i as u32);
                assert_eq!(slot.level_idx, expected);
                total = total.checked_add(slot.qty.0).unwrap();
                count += 1;
                (prev, at) = (at, slot.next);
            }
            assert_eq!(level.tail, prev);
            assert_eq!((level.total_qty.0, level.order_count), (total, count));
            orders += count as usize;
            ControlFlow::Continue(())
        });
        orders
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn bitset_behaves_like_an_ordered_set(
            ops in prop::collection::vec((any::<bool>(), 0..LADDER_TICKS), 1..200),
            probes in prop::collection::vec(0..LADDER_TICKS, 20),
        ) {
            let mut bits = Bitset::EMPTY;
            let mut model = BTreeSet::new();
            for (insert, i) in ops {
                if insert {
                    bits.set(i);
                    model.insert(i);
                } else {
                    bits.clear(i);
                    model.remove(&i);
                }
                prop_assert_eq!(bits.first(), model.first().copied());
                prop_assert_eq!(bits.last(), model.last().copied());
            }
            for i in probes.into_iter().chain([0, 63, 64, LADDER_TICKS - 1]) {
                prop_assert_eq!(bits.next_above(i), model.range(i + 1..).next().copied());
                prop_assert_eq!(bits.next_below(i), model.range(..i).next_back().copied());
            }
        }
    }

    #[test]
    fn dense_offset_survives_extreme_prices() {
        for base in [i64::MIN, i64::MIN + 1, -1, 0, i64::MAX - 10, i64::MAX] {
            let side = BookSide::new(Side::Bid, Price(base));
            for price in [i64::MIN, i64::MIN + 1, -1, 0, 4095, 4096, i64::MAX] {
                let distance = i128::from(price) - i128::from(base);
                let expected = usize::try_from(distance).ok().filter(|&d| d < LADDER_TICKS);
                assert_eq!(side.dense_offset(Price(price)), expected);
            }
        }
    }
}
