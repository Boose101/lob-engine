//! Exhaustive interleaving checks of the ring (RFC 0001 section 2.3 #5).
//!
//! ```sh
//! RUSTFLAGS="--cfg loom -D warnings" cargo test -p lob-ring --test loom_spsc --release
//! ```
//!
//! loom also tracks every slot access, so a missing happens-before edge fails
//! the model even when the values come out right.
//!
//! loom only remembers the latest access to each atomic when it decides which
//! schedules to try. Each endpoint loads its own cursor right before storing it,
//! which hides the peer's earlier load, so loom would skip schedules here. Models
//! without blocking loops (which yield) therefore call [`SchedulePoint::reach`]
//! before each operation and assert that the interesting outcomes occurred.
#![cfg(loom)]

use std::{
    collections::BTreeSet,
    mem::MaybeUninit,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use lob_ring::{channel, Consumer, Producer};
use loom::thread;

/// Makes loom try both orders of any two `reach` calls on different threads.
#[derive(Clone)]
struct SchedulePoint(loom::sync::Arc<loom::sync::atomic::AtomicUsize>);

impl SchedulePoint {
    fn new() -> Self {
        Self(loom::sync::Arc::new(loom::sync::atomic::AtomicUsize::new(
            0,
        )))
    }

    /// Relaxed, so it adds no happens-before edge that could mask a ring bug.
    fn reach(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

/// Outcomes seen across all the executions of a model.
type Outcomes<T> = Arc<Mutex<BTreeSet<T>>>;

fn push_blocking<T>(tx: &mut Producer<T>, mut item: T) {
    while let Err(rejected) = tx.try_push(item) {
        item = rejected;
        thread::yield_now();
    }
}

fn pop_blocking<T>(rx: &mut Consumer<T>) -> T {
    loop {
        match rx.try_pop() {
            Some(item) => return item,
            None => thread::yield_now(),
        }
    }
}

/// One `pop_slice` call for up to `max` elements.
fn pop_batch<T>(rx: &mut Consumer<T>, max: usize) -> Vec<T> {
    let mut buf: Vec<MaybeUninit<T>> = (0..max).map(|_| MaybeUninit::uninit()).collect();
    let count = rx.pop_slice(&mut buf);
    buf.truncate(count);
    buf.into_iter()
        // SAFETY: `pop_slice` initialized the first `count` elements, and each is
        // moved out once.
        .map(|item| unsafe { item.assume_init() })
        .collect()
}

/// Advances both cursors by `count`, so later batches cross the ring end.
fn advance(tx: &mut Producer<usize>, rx: &mut Consumer<usize>, count: usize) {
    for i in 0..count {
        assert_eq!(tx.try_push(i), Ok(()));
        assert_eq!(rx.try_pop(), Some(i));
    }
}

/// Queues `prefill` elements, then transfers the rest of `count > capacity` one by
/// one, so slots get reused. The prefill skips schedules that cannot conflict.
fn check_single_items(capacity: usize, prefill: usize, count: usize) {
    loom::model(move || {
        let (mut tx, mut rx) = channel(capacity);
        for i in 0..prefill {
            assert_eq!(tx.try_push(i), Ok(()));
        }
        let producer = thread::spawn(move || {
            for i in prefill..count {
                push_blocking(&mut tx, i);
            }
        });
        for i in 0..count {
            assert_eq!(pop_blocking(&mut rx), i);
        }
        producer.join().unwrap();
        assert_eq!(rx.try_pop(), None);
    });
}

#[test]
fn single_items_capacity_2() {
    check_single_items(2, 0, 3);
}

#[test]
fn single_items_capacity_4() {
    check_single_items(4, 3, 5);
}

/// Transfers `count` elements in batches of `batch`, starting at slot `offset`.
fn check_batches(capacity: usize, offset: usize, count: usize, batch: usize) {
    loom::model(move || {
        let (mut tx, mut rx) = channel(capacity);
        advance(&mut tx, &mut rx, offset);
        let producer = thread::spawn(move || {
            let items: Vec<usize> = (0..count).collect();
            let mut sent = 0;
            while sent < count {
                let end = count.min(sent + batch);
                match tx.push_slice(&items[sent..end]) {
                    0 => thread::yield_now(),
                    pushed => sent += pushed,
                }
            }
        });
        let mut received = Vec::new();
        while received.len() < count {
            let items = pop_batch(&mut rx, batch);
            if items.is_empty() {
                thread::yield_now();
            }
            received.extend(items);
        }
        producer.join().unwrap();
        assert!(received.into_iter().eq(0..count));
        assert_eq!(rx.try_pop(), None);
    });
}

#[test]
fn batches_capacity_2() {
    check_batches(2, 1, 5, 2);
}

#[test]
fn batches_capacity_4() {
    check_batches(4, 3, 7, 3);
}

/// Non-blocking use: two pushes race with two pops on a ring already holding
/// `prefill` elements. Any prefix may be accepted and any prefix of that seen, but
/// never reordered, invented or lost. Also covers the length helpers racing.
///
/// `expected` lists every possible (elements accepted, elements popped while
/// racing), to prove that the model reaches the boundary cases.
fn check_racing_attempts(capacity: usize, prefill: usize, expected: &[(usize, usize)]) {
    let outcomes: Outcomes<(usize, usize)> = Outcomes::default();
    let seen = Arc::clone(&outcomes);
    loom::model(move || {
        let point = SchedulePoint::new();
        let (mut tx, mut rx) = channel(capacity);
        for i in 0..prefill {
            assert_eq!(tx.try_push(i), Ok(()));
        }
        let producer = {
            let point = point.clone();
            thread::spawn(move || {
                let mut accepted = prefill;
                for _ in 0..2 {
                    point.reach();
                    let visible = tx.len();
                    assert!(visible <= capacity);
                    let pushed = tx.try_push(accepted).is_ok();
                    // The producer's `len` is an upper bound.
                    assert!(pushed || visible == capacity);
                    accepted += usize::from(pushed);
                }
                accepted
            })
        };
        let mut received = Vec::new();
        for _ in 0..2 {
            point.reach();
            let visible = rx.len();
            assert!(visible <= capacity);
            let item = rx.try_pop();
            // The consumer's `len` is a lower bound.
            assert!(item.is_some() || visible == 0);
            received.extend(item);
        }
        let popped_while_racing = received.len();
        let accepted = producer.join().unwrap();
        received.extend(std::iter::from_fn(|| rx.try_pop()));
        assert!(received.into_iter().eq(0..accepted));
        seen.lock().unwrap().insert((accepted, popped_while_racing));
    });
    let expected: BTreeSet<_> = expected.iter().copied().collect();
    assert_eq!(*outcomes.lock().unwrap(), expected);
}

/// The second push may find the ring full, and the second pop may find it empty.
/// Both can happen at once: neither endpoint has to see the other's latest store.
#[test]
fn racing_attempts_capacity_2() {
    check_racing_attempts(2, 1, &[(2, 1), (2, 2), (3, 1), (3, 2)]);
}

#[test]
fn racing_attempts_capacity_4_nearly_full() {
    check_racing_attempts(4, 3, &[(4, 2), (5, 2)]);
}

#[test]
fn racing_attempts_capacity_4_nearly_empty() {
    check_racing_attempts(4, 1, &[(3, 1), (3, 2)]);
}

struct CountDrop(Arc<AtomicUsize>);

impl Drop for CountDrop {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

/// Both endpoints are dropped concurrently with elements still queued: whichever
/// thread frees the ring must drop each remaining element exactly once.
fn check_concurrent_drop(capacity: usize) {
    let outcomes: Outcomes<usize> = Outcomes::default();
    let seen = Arc::clone(&outcomes);
    loom::model(move || {
        // A std counter: bookkeeping that loom should not explore.
        let drops = Arc::new(AtomicUsize::new(0));
        let point = SchedulePoint::new();
        let (mut tx, mut rx) = channel(capacity);
        let producer = {
            let (drops, point) = (Arc::clone(&drops), point.clone());
            thread::spawn(move || {
                for _ in 0..capacity {
                    point.reach();
                    assert!(tx.try_push(CountDrop(Arc::clone(&drops))).is_ok());
                }
                point.reach();
            })
        };
        point.reach();
        let single = rx.try_pop();
        point.reach();
        let batch = pop_batch(&mut rx, 1);
        point.reach();
        drop(rx);
        let popped = usize::from(single.is_some()) + batch.len();
        drop((single, batch));
        producer.join().unwrap();
        assert_eq!(drops.load(Ordering::Relaxed), capacity);
        seen.lock().unwrap().insert(popped);
    });
    assert_eq!(*outcomes.lock().unwrap(), BTreeSet::from([0, 1, 2]));
}

#[test]
fn concurrent_drop_capacity_2() {
    check_concurrent_drop(2);
}

#[test]
fn concurrent_drop_capacity_4() {
    check_concurrent_drop(4);
}
