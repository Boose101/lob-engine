//! Single-threaded unit tests plus a short two-thread smoke test. Exhaustive
//! interleavings are covered by `tests/loom_spsc.rs`.

use std::{cell::RefCell, mem::MaybeUninit, rc::Rc, thread};

use super::*;

/// Records how many times each tracked id has been dropped.
#[derive(Clone, Default)]
struct DropLog(Rc<RefCell<Vec<u32>>>);

impl DropLog {
    /// Creates the next value; ids are assigned 0, 1, 2, ...
    fn track(&self) -> Tracked {
        let mut drops = self.0.borrow_mut();
        drops.push(0);
        Tracked {
            id: drops.len() - 1,
            log: self.clone(),
        }
    }

    fn drops(&self) -> Vec<u32> {
        self.0.borrow().clone()
    }

    #[track_caller]
    fn assert_all_dropped_once(&self, expected_count: usize) {
        assert_eq!(self.drops(), vec![1; expected_count]);
    }
}

struct Tracked {
    id: usize,
    log: DropLog,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.log.0.borrow_mut()[self.id] += 1;
    }
}

fn push_tracked(tx: &mut Producer<Tracked>, log: &DropLog, count: usize) {
    for _ in 0..count {
        assert!(tx.try_push(log.track()).is_ok());
    }
}

fn uninit_buf<T>(len: usize) -> Vec<MaybeUninit<T>> {
    (0..len).map(|_| MaybeUninit::uninit()).collect()
}

/// Pops up to `max` elements with one `pop_slice` call.
fn pop_batch<T>(rx: &mut Consumer<T>, max: usize) -> Vec<T> {
    let mut buf = uninit_buf(max);
    let count = rx.pop_slice(&mut buf);
    buf.truncate(count);
    buf.into_iter()
        // SAFETY: `pop_slice` initialized the first `count` elements, and each is
        // moved out once.
        .map(|item| unsafe { item.assume_init() })
        .collect()
}

#[test]
fn endpoints_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<Producer<u64>>();
    assert_send::<Consumer<u64>>();
    // `T: Send` is enough, `T: Sync` is not required.
    assert_send::<Producer<Cell<u64>>>();
    assert_send::<Consumer<Cell<u64>>>();
}

#[test]
fn cursors_and_buffer_do_not_share_a_128_byte_block() {
    use std::mem::{align_of, offset_of};
    assert_eq!(align_of::<CachePadded<AtomicUsize>>(), 128);
    let blocks = [
        offset_of!(RingInner<u64>, buffer) / 128,
        offset_of!(RingInner<u64>, head) / 128,
        offset_of!(RingInner<u64>, tail) / 128,
    ];
    assert_ne!(blocks[0], blocks[1]);
    assert_ne!(blocks[0], blocks[2]);
    assert_ne!(blocks[1], blocks[2]);
}

#[test]
#[should_panic(expected = "must be a power of two and at least 2, got 0")]
fn capacity_zero_panics() {
    let _ = channel::<u64>(0);
}

#[test]
#[should_panic(expected = "must be a power of two and at least 2, got 1")]
fn capacity_one_panics() {
    let _ = channel::<u64>(1);
}

#[test]
#[should_panic(expected = "must be a power of two and at least 2, got 3")]
fn capacity_three_panics() {
    let _ = channel::<u64>(3);
}

#[test]
#[should_panic(expected = "must be a power of two and at least 2, got 1048577")]
fn capacity_large_non_power_of_two_panics() {
    let _ = channel::<u64>((1 << 20) + 1);
}

#[test]
fn valid_capacities_are_accepted() {
    for capacity in [2, 4, 1024] {
        let (tx, rx) = channel::<u64>(capacity);
        assert_eq!(tx.capacity(), capacity);
        assert_eq!(rx.capacity(), capacity);
    }
}

#[test]
fn full_and_empty_boundaries() {
    let (mut tx, mut rx) = channel(4);
    assert!(tx.is_empty() && rx.is_empty());
    assert_eq!(rx.try_pop(), None);

    for i in 0..4 {
        assert!(!tx.is_full() && !rx.is_full());
        assert_eq!(tx.try_push(i), Ok(()));
        assert_eq!((tx.len(), rx.len()), (i + 1, i + 1));
    }
    assert!(tx.is_full() && rx.is_full());
    assert_eq!(tx.try_push(99), Err(99));

    // One pop frees exactly one slot.
    assert_eq!(rx.try_pop(), Some(0));
    assert_eq!(tx.try_push(4), Ok(()));
    assert_eq!(tx.try_push(99), Err(99));

    for i in 1..5 {
        assert_eq!(rx.try_pop(), Some(i));
    }
    assert_eq!(rx.try_pop(), None);
    assert!(tx.is_empty() && rx.is_empty());
}

#[test]
fn single_items_wrap_around_the_ring() {
    let (mut tx, mut rx) = channel(4);
    let mut next = 0u64;
    let mut expected = 0u64;
    for _ in 0..50 {
        for _ in 0..3 {
            assert_eq!(tx.try_push(next), Ok(()));
            next += 1;
        }
        for _ in 0..3 {
            assert_eq!(rx.try_pop(), Some(expected));
            expected += 1;
        }
    }
}

#[test]
fn zero_sized_elements_are_counted() {
    let (mut tx, mut rx) = channel(2);
    assert_eq!(tx.push_slice(&[(), (), ()]), 2);
    assert_eq!(tx.try_push(()), Err(()));
    assert_eq!(pop_batch(&mut rx, 5).len(), 2);
    assert_eq!(rx.try_pop(), None);
}

#[test]
fn batches_are_limited_by_space_data_and_request() {
    let (mut tx, mut rx) = channel(8);
    assert_eq!(tx.push_slice(&[]), 0);
    assert_eq!(rx.pop_slice(&mut []), 0);
    assert_eq!(pop_batch(&mut rx, 4), []);

    assert_eq!(tx.push_slice(&[0, 1, 2, 3, 4]), 5);
    assert_eq!(tx.push_slice(&[5, 6, 7, 8, 9]), 3); // Limited by space.
    assert_eq!(tx.push_slice(&[99]), 0);

    assert_eq!(pop_batch(&mut rx, 3), [0, 1, 2]); // Limited by the request.
    assert_eq!(pop_batch(&mut rx, 100), [3, 4, 5, 6, 7]); // Limited by data.
    assert_eq!(pop_batch(&mut rx, 1), []);
}

#[test]
fn pop_slice_leaves_the_rest_of_dst_untouched() {
    let (mut tx, mut rx) = channel(4);
    assert_eq!(tx.push_slice(&[1u64, 2]), 2);
    let mut buf = [MaybeUninit::new(77u64); 4];
    assert_eq!(rx.pop_slice(&mut buf), 2);
    // SAFETY: every element was initialized above.
    assert_eq!(buf.map(|x| unsafe { x.assume_init() }), [1, 2, 77, 77]);
}

/// Every batch size at every start offset, so all segment splits are covered,
/// including with the cursors overflowing `usize`.
#[test]
fn batches_wrap_around_the_ring_end() {
    for base in [0, usize::MAX - 7] {
        for offset in 0..8 {
            for count in 1..=8 {
                let (mut tx, mut rx) = channel_at(8, base.wrapping_add(offset));
                let items: Vec<usize> = (100..100 + count).collect();
                assert_eq!(tx.push_slice(&items), count);
                assert_eq!(rx.len(), count);
                assert_eq!(pop_batch(&mut rx, 8), items);
                assert!(rx.is_empty());
            }
        }
    }
}

#[test]
fn batch_and_single_operations_interleave() {
    let (mut tx, mut rx) = channel(4);
    assert_eq!(tx.try_push(0), Ok(()));
    assert_eq!(tx.push_slice(&[1, 2]), 2);
    assert_eq!(rx.try_pop(), Some(0));
    assert_eq!(tx.push_slice(&[3, 4, 5]), 2);
    assert_eq!(pop_batch(&mut rx, 3), [1, 2, 3]);
    assert_eq!(rx.try_pop(), Some(4));
    assert_eq!(rx.try_pop(), None);
}

#[test]
fn cursor_overflow_keeps_order_and_boundaries() {
    let (mut tx, mut rx) = channel_at(4, usize::MAX - 1);
    for round in 0..3 {
        for i in 0..4 {
            assert_eq!(tx.try_push(round * 10 + i), Ok(()));
        }
        assert!(tx.is_full());
        assert_eq!(tx.try_push(99), Err(99));
        for i in 0..4 {
            assert_eq!(rx.try_pop(), Some(round * 10 + i));
        }
        assert!(rx.is_empty());
        assert_eq!(rx.try_pop(), None);
    }
    assert_eq!(rx.inner.tail.0.load(Ordering::Relaxed), 10);
}

#[test]
fn dropping_an_empty_ring_drops_nothing() {
    drop(channel::<Tracked>(4));

    let log = DropLog::default();
    let (mut tx, mut rx) = channel(4);
    push_tracked(&mut tx, &log, 2);
    drop((rx.try_pop(), rx.try_pop()));
    log.assert_all_dropped_once(2);
    drop((tx, rx));
    log.assert_all_dropped_once(2);
}

#[test]
fn dropping_the_ring_drops_queued_elements_once() {
    // Partially full, then full.
    for count in [3, 4] {
        for producer_first in [true, false] {
            let log = DropLog::default();
            let (mut tx, rx) = channel(4);
            push_tracked(&mut tx, &log, count);
            // Elements outlive whichever endpoint is dropped first.
            if producer_first {
                drop(tx);
                assert_eq!(log.drops(), vec![0; count]);
                drop(rx);
            } else {
                drop(rx);
                assert_eq!(log.drops(), vec![0; count]);
                drop(tx);
            }
            log.assert_all_dropped_once(count);
        }
    }
}

#[test]
fn dropping_a_wrapped_ring_drops_queued_elements_once() {
    // Slot-index wraparound, then cursor overflow as well.
    for start in [0, usize::MAX - 3] {
        let log = DropLog::default();
        let (mut tx, mut rx) = channel_at(4, start);
        push_tracked(&mut tx, &log, 3);
        for id in 0..3 {
            assert_eq!(rx.try_pop().map(|item| item.id), Some(id));
        }
        push_tracked(&mut tx, &log, 3); // Occupies slots 3, 0 and 1.
        assert_eq!(log.drops(), [1, 1, 1, 0, 0, 0]);
        drop((tx, rx));
        log.assert_all_dropped_once(6);
    }
}

#[test]
fn rejected_push_returns_ownership_to_the_caller() {
    let log = DropLog::default();
    let (mut tx, rx) = channel(2);
    push_tracked(&mut tx, &log, 2);
    let rejected = tx.try_push(log.track()).expect_err("ring is full");
    assert_eq!(rejected.id, 2);
    assert_eq!(log.drops(), [0, 0, 0]);
    drop(rejected);
    assert_eq!(log.drops(), [0, 0, 1]);
    drop((tx, rx));
    log.assert_all_dropped_once(3);
}

#[test]
fn pop_slice_moves_non_copy_elements_out_once() {
    let log = DropLog::default();
    let (mut tx, mut rx) = channel(4);
    push_tracked(&mut tx, &log, 3);
    drop(pop_batch(&mut rx, 3));
    log.assert_all_dropped_once(3);

    push_tracked(&mut tx, &log, 4); // Slots 3, 0, 1, 2: the batch wraps.
    let popped = pop_batch(&mut rx, 3);
    assert_eq!(popped.iter().map(|x| x.id).collect::<Vec<_>>(), [3, 4, 5]);
    assert_eq!(log.drops(), [1, 1, 1, 0, 0, 0, 0]);

    // The ring drops only what is still queued.
    drop((tx, rx));
    assert_eq!(log.drops(), [1, 1, 1, 0, 0, 0, 1]);
    drop(popped);
    log.assert_all_dropped_once(7);
}

/// Heap-allocated elements across real threads, mixing single and batch pops.
#[test]
fn two_threads_transfer_boxed_values_in_order() {
    const COUNT: usize = 20_000;
    let (mut tx, mut rx) = channel(64);
    thread::scope(|scope| {
        scope.spawn(move || {
            for i in 0..COUNT {
                let mut item = Box::new(i);
                while let Err(rejected) = tx.try_push(item) {
                    item = rejected;
                    thread::yield_now();
                }
            }
        });
        let mut received = Vec::with_capacity(COUNT);
        while received.len() < COUNT {
            let before = received.len();
            received.extend(rx.try_pop());
            received.extend(pop_batch(&mut rx, 7));
            if received.len() == before {
                thread::yield_now();
            }
        }
        assert!(received.into_iter().map(|x| *x).eq(0..COUNT));
        assert!(rx.try_pop().is_none());
    });
}
