//! Bounded, lock-free single-producer single-consumer (SPSC) ring buffer.
//!
//! Implements section 2 of RFC 0001 (`docs/rfcs/0001-phase1-core-and-ring.md`).
//! All `unsafe` code in Phase 1 lives in this crate; the `SAFETY` comments refer
//! to the numbered invariants of RFC 0001 section 2.3:
//!
//! 1. **Disjoint ownership:** the producer only writes slots in
//!    `[head, tail + C)`, the consumer only reads slots in `[tail, head)`, and
//!    `head - tail <= C`, so the two ranges never share a slot.
//! 2. **Initialization:** exactly the slots in `[tail, head)` are initialized.
//! 3. **Happens-before:** each `Release` store of a cursor pairs with the other
//!    endpoint's `Acquire` load of it, ordering the slot accesses around it.
//! 4. **Drop safety:** the ring is dropped once, after both endpoints are gone.
//!
//! Cursors increase monotonically and wrap at `usize::MAX`. Since the capacity
//! `C` is a power of two, it divides `2^usize::BITS`, so `cursor & (C - 1)` and
//! wrapping differences stay correct across the overflow.
//!
//! # Example
//!
//! ```
//! let (mut tx, mut rx) = lob_ring::channel::<u64>(4);
//!
//! let producer = std::thread::spawn(move || {
//!     for i in 0..100 {
//!         let mut item = i;
//!         while let Err(rejected) = tx.try_push(item) {
//!             item = rejected; // Ring full: we get the value back.
//!             std::thread::yield_now();
//!         }
//!     }
//! });
//!
//! for expected in 0..100 {
//!     let got = loop {
//!         match rx.try_pop() {
//!             Some(item) => break item,
//!             None => std::thread::yield_now(),
//!         }
//!     };
//!     assert_eq!(got, expected);
//! }
//! producer.join().unwrap();
//! assert_eq!(rx.try_pop(), None);
//! ```

#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]
#![warn(missing_docs)]

mod sync;
// loom primitives panic outside `loom::model`, so these only run on `std`.
#[cfg(all(test, not(loom)))]
mod tests;

use std::{cell::Cell, marker::PhantomData, mem::MaybeUninit};

use sync::{Arc, AtomicUsize, Ordering, UnsafeCell};

/// Gives `T` its own 128-byte block: two 64-byte cache lines, because the L2
/// spatial prefetcher on x86_64 pulls lines in pairs.
#[repr(align(128))]
struct CachePadded<T>(T);

type Slot<T> = UnsafeCell<MaybeUninit<T>>;

/// State shared by the two endpoints.
struct RingInner<T> {
    /// Fixed allocation of `C` slots, `C` a power of two and at least 2.
    buffer: Box<[Slot<T>]>,
    /// Write cursor: stored by the producer, loaded by the consumer.
    head: CachePadded<AtomicUsize>,
    /// Read cursor: stored by the consumer, loaded by the producer.
    tail: CachePadded<AtomicUsize>,
}

// SAFETY: sharing `RingInner<T>` lets one producer and one consumer thread reach
// the slots through `&self`. Their accesses are disjoint (RFC 2.3 #1) and ordered
// by the Release/Acquire cursor pairs (RFC 2.3 #3), so there are no data races.
// Values only ever move between threads, never being accessed from two at once,
// so `T: Send` suffices and `T: Sync` is not needed.
unsafe impl<T: Send> Sync for RingInner<T> {}

impl<T> RingInner<T> {
    #[inline]
    fn capacity(&self) -> usize {
        self.buffer.len()
    }

    /// The slot that `cursor` maps to.
    #[inline]
    fn slot(&self, cursor: usize) -> &Slot<T> {
        &self.buffer[cursor & (self.capacity() - 1)]
    }

    /// The `count <= C` slots starting at `cursor`, as two contiguous segments.
    /// The second one is empty unless the range crosses the end of the buffer.
    #[inline]
    fn segments(&self, cursor: usize, count: usize) -> (&[Slot<T>], &[Slot<T>]) {
        let start = cursor & (self.capacity() - 1);
        let first = count.min(self.capacity() - start);
        (
            &self.buffer[start..start + first],
            &self.buffer[..count - first],
        )
    }

    /// Number of queued elements. The calling endpoint owns one of the cursors,
    /// so only the other one can be stale.
    #[inline]
    fn len(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }
}

impl<T> Drop for RingInner<T> {
    fn drop(&mut self) {
        let head = sync::read_exclusive(&mut self.head.0);
        let tail = sync::read_exclusive(&mut self.tail.0);
        for offset in 0..head.wrapping_sub(tail) {
            self.slot(tail.wrapping_add(offset)).with_mut(|slot| {
                // SAFETY: `&mut self` proves both endpoints are gone (RFC 2.3 #4)
                // and the cursor is in `[tail, head)`, so the slot is initialized
                // (RFC 2.3 #2). Each cursor is visited once, so nothing is dropped
                // twice; if a `T::drop` panics, the remaining elements just leak.
                unsafe { (*slot).assume_init_drop() }
            });
        }
    }
}

/// Creates a ring holding up to `capacity` elements and returns its endpoints.
///
/// The buffer is allocated here; no later operation allocates. Elements still
/// queued when both endpoints are gone are dropped with the ring.
///
/// # Panics
///
/// Panics if `capacity` is less than 2 or not a power of two.
///
/// ```should_panic
/// let _ = lob_ring::channel::<u64>(3);
/// ```
#[must_use]
pub fn channel<T>(capacity: usize) -> (Producer<T>, Consumer<T>) {
    channel_at(capacity, 0)
}

/// [`channel`] with both cursors starting at `start`, so that tests can reach
/// the cursor overflow at `usize::MAX`.
fn channel_at<T>(capacity: usize, start: usize) -> (Producer<T>, Consumer<T>) {
    assert!(
        capacity >= 2 && capacity.is_power_of_two(),
        "lob-ring capacity must be a power of two and at least 2, got {capacity}"
    );
    let inner = Arc::new(RingInner {
        buffer: (0..capacity)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect(),
        head: CachePadded(AtomicUsize::new(start)),
        tail: CachePadded(AtomicUsize::new(start)),
    });
    (
        Producer {
            inner: Arc::clone(&inner),
            cached_tail: start,
            _not_sync: PhantomData,
        },
        Consumer {
            inner,
            cached_head: start,
            _not_sync: PhantomData,
        },
    )
}

/// The writing end of a ring created by [`channel`].
///
/// It can be moved to another thread if `T: Send`:
///
/// ```
/// fn assert_send<T: Send>() {}
/// assert_send::<lob_ring::Producer<u64>>();
/// ```
///
/// but never shared between threads, which enforces a single producer:
///
/// ```compile_fail,E0277
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<lob_ring::Producer<u64>>();
/// ```
///
/// and it stays on its thread if `T` is not `Send`:
///
/// ```compile_fail,E0277
/// fn assert_send<T: Send>() {}
/// assert_send::<lob_ring::Producer<std::rc::Rc<u64>>>();
/// ```
pub struct Producer<T> {
    inner: Arc<RingInner<T>>,
    /// Last observed `tail`. It may lag behind, which only underestimates the
    /// free space, and saves a cross-core cache miss on most pushes.
    cached_tail: usize,
    /// `Cell` is `Send` but not `Sync`.
    _not_sync: PhantomData<Cell<()>>,
}

impl<T> Producer<T> {
    /// Appends `val`, or gives it back as `Err(val)` if the ring is full.
    #[inline]
    pub fn try_push(&mut self, val: T) -> Result<(), T> {
        let inner = &*self.inner;
        // Relaxed: this endpoint is the only writer of `head`.
        let head = inner.head.0.load(Ordering::Relaxed);
        if head.wrapping_sub(self.cached_tail) == inner.capacity() {
            self.cached_tail = inner.tail.0.load(Ordering::Acquire);
            if head.wrapping_sub(self.cached_tail) == inner.capacity() {
                return Err(val);
            }
        }
        inner.slot(head).with_mut(|slot| {
            // SAFETY: `head - tail < C`, so the slot at `head` belongs to the
            // producer (RFC 2.3 #1) and holds no live value to overwrite (#2).
            // The Acquire load of `tail` ordered the consumer's last read of this
            // slot before this write (#3).
            unsafe { (*slot).write(val) };
        });
        // Release: publishes the slot write to the consumer.
        inner.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Appends as many leading elements of `src` as fit and returns how many.
    ///
    /// The batch becomes visible to the consumer all at once.
    #[inline]
    pub fn push_slice(&mut self, src: &[T]) -> usize
    where
        T: Copy,
    {
        let inner = &*self.inner;
        // Relaxed: this endpoint is the only writer of `head`.
        let head = inner.head.0.load(Ordering::Relaxed);
        let mut free = inner.capacity() - head.wrapping_sub(self.cached_tail);
        if free < src.len() {
            self.cached_tail = inner.tail.0.load(Ordering::Acquire);
            free = inner.capacity() - head.wrapping_sub(self.cached_tail);
        }
        let count = free.min(src.len());
        if count == 0 {
            return 0;
        }

        let (first, second) = inner.segments(head, count);
        let (src_first, src_second) = src[..count].split_at(first.len());
        for (slots, values) in [(first, src_first), (second, src_second)] {
            // Compiles to a `memcpy` per segment under std.
            for (slot, value) in slots.iter().zip(values) {
                slot.with_mut(|slot| {
                    // SAFETY: the cursor is in `[head, head + count)` with
                    // `count <= C - (head - tail)`, so the slot belongs to the
                    // producer (RFC 2.3 #1) and holds no live value (#2). The
                    // Acquire load of `tail` ordered the consumer's last read of
                    // it before this write (#3).
                    unsafe { (*slot).write(*value) };
                });
            }
        }
        // Release: publishes every slot write of the batch. Nothing above can
        // unwind once writing has started, and `head` had not moved yet anyway.
        inner
            .head
            .0
            .store(head.wrapping_add(count), Ordering::Release);
        count
    }

    /// Maximum number of elements the ring can hold.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Number of queued elements. The consumer may be removing some right now,
    /// so this is an upper bound.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the ring is empty. Once true, it stays true until the next push.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the ring is full. The consumer may free a slot at any time.
    #[inline]
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.len() == self.capacity()
    }
}

/// The reading end of a ring created by [`channel`].
///
/// It can be moved to another thread if `T: Send`:
///
/// ```
/// fn assert_send<T: Send>() {}
/// assert_send::<lob_ring::Consumer<u64>>();
/// ```
///
/// but never shared between threads, which enforces a single consumer:
///
/// ```compile_fail,E0277
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<lob_ring::Consumer<u64>>();
/// ```
///
/// and it stays on its thread if `T` is not `Send`:
///
/// ```compile_fail,E0277
/// fn assert_send<T: Send>() {}
/// assert_send::<lob_ring::Consumer<std::rc::Rc<u64>>>();
/// ```
pub struct Consumer<T> {
    inner: Arc<RingInner<T>>,
    /// Last observed `head`. It may lag behind, which only underestimates the
    /// available elements, and saves a cross-core cache miss on most pops.
    cached_head: usize,
    /// `Cell` is `Send` but not `Sync`.
    _not_sync: PhantomData<Cell<()>>,
}

impl<T> Consumer<T> {
    /// Removes and returns the oldest element, or `None` if the ring is empty.
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        let inner = &*self.inner;
        // Relaxed: this endpoint is the only writer of `tail`.
        let tail = inner.tail.0.load(Ordering::Relaxed);
        if self.cached_head == tail {
            self.cached_head = inner.head.0.load(Ordering::Acquire);
            if self.cached_head == tail {
                return None;
            }
        }
        let val = inner.slot(tail).with(|slot| {
            // SAFETY: `tail < head`, so the slot at `tail` belongs to the consumer
            // (RFC 2.3 #1) and is initialized (#2); the Acquire load of `head`
            // made that write visible (#3). Advancing `tail` below gives the slot
            // up, so the value is moved out exactly once.
            unsafe { (*slot).assume_init_read() }
        });
        // Release: the read above completes before the producer reuses the slot.
        inner.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(val)
    }

    /// Moves up to `dst.len()` of the oldest elements into the front of `dst`,
    /// in order, and returns how many.
    ///
    /// If this returns `n`, then `dst[..n]` is initialized and the caller owns
    /// those elements: `MaybeUninit` will not drop them. The rest of `dst` is
    /// left untouched. Any value previously in `dst[..n]` is overwritten without
    /// being dropped.
    ///
    /// ```
    /// use std::mem::MaybeUninit;
    ///
    /// let (mut tx, mut rx) = lob_ring::channel::<u64>(8);
    /// assert_eq!(tx.push_slice(&[1, 2, 3]), 3);
    ///
    /// let mut buf = [const { MaybeUninit::uninit() }; 8];
    /// let n = rx.pop_slice(&mut buf);
    /// // SAFETY: `pop_slice` initialized the first `n` elements.
    /// let items: Vec<u64> = buf[..n].iter().map(|x| unsafe { x.assume_init_read() }).collect();
    /// assert_eq!(items, [1, 2, 3]);
    /// ```
    #[inline]
    #[must_use = "the count says how many elements of `dst` the caller now owns"]
    pub fn pop_slice(&mut self, dst: &mut [MaybeUninit<T>]) -> usize {
        let inner = &*self.inner;
        // Relaxed: this endpoint is the only writer of `tail`.
        let tail = inner.tail.0.load(Ordering::Relaxed);
        let mut available = self.cached_head.wrapping_sub(tail);
        if available < dst.len() {
            self.cached_head = inner.head.0.load(Ordering::Acquire);
            available = self.cached_head.wrapping_sub(tail);
        }
        let count = available.min(dst.len());
        if count == 0 {
            return 0;
        }

        let (first, second) = inner.segments(tail, count);
        let (dst_first, dst_second) = dst[..count].split_at_mut(first.len());
        for (slots, outputs) in [(first, dst_first), (second, dst_second)] {
            // Compiles to a `memcpy` per segment under std.
            for (slot, output) in slots.iter().zip(outputs) {
                slot.with(|slot| {
                    // SAFETY: the cursor is in `[tail, tail + count)` with
                    // `count <= head - tail`, so the slot belongs to the consumer
                    // (RFC 2.3 #1) and is initialized (#2); the Acquire load of
                    // `head` made that write visible (#3). Advancing `tail` below
                    // gives the slots up, so each value is moved out exactly once.
                    output.write(unsafe { (*slot).assume_init_read() });
                });
            }
        }
        // Release: all reads complete before the producer reuses the slots.
        // Nothing can unwind between the first read and this store (moves run no
        // user code), so no element can end up owned by both `dst` and the ring.
        inner
            .tail
            .0
            .store(tail.wrapping_add(count), Ordering::Release);
        count
    }

    /// Maximum number of elements the ring can hold.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Number of queued elements. The producer may be adding some right now, so
    /// this is a lower bound.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the ring is empty. The producer may add an element at any time.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the ring is full. Once true, it stays true until the next pop.
    #[inline]
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.len() == self.capacity()
    }
}
