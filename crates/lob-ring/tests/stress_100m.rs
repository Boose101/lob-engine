//! Pinned two-thread stress test (RFC 0001 section 2.3 #5): 100M sequential
//! messages with zero loss or reordering.
//!
//! ```sh
//! cargo test -p lob-ring --release --test stress_100m -- --ignored --nocapture
//! ```
#![cfg(not(loom))]

use std::{
    hint,
    sync::{
        atomic::{AtomicBool, Ordering},
        Barrier,
    },
    thread,
    time::Instant,
};

const MESSAGES: u64 = 100_000_000;
const CAPACITY: usize = 1024;

/// Raises the flag if its thread panics, so that the peer stops spinning and the
/// test fails instead of hanging.
struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

fn spin(abort: &AtomicBool) {
    assert!(!abort.load(Ordering::Relaxed), "peer thread panicked");
    hint::spin_loop();
}

#[test]
#[ignore = "long-running: run in release mode with --ignored"]
fn stress_100m_pinned() {
    let cores = core_affinity::get_core_ids().expect("cannot list CPU cores");
    let [.., producer_core, consumer_core] = cores[..] else {
        panic!("needs 2 cores to pin to, found {}", cores.len());
    };

    let (mut tx, mut rx) = lob_ring::channel::<u64>(CAPACITY);
    let abort = &AtomicBool::new(false);
    // Start together, once both threads have been pinned.
    let pinned = &Barrier::new(2);

    let elapsed = thread::scope(|scope| {
        scope.spawn(move || {
            let _guard = AbortOnPanic(abort);
            let ok = core_affinity::set_for_current(producer_core);
            pinned.wait();
            assert!(ok, "cannot pin producer to core {}", producer_core.id);
            for i in 0..MESSAGES {
                while tx.try_push(i).is_err() {
                    spin(abort);
                }
            }
        });
        let consumer = scope.spawn(move || {
            let _guard = AbortOnPanic(abort);
            let ok = core_affinity::set_for_current(consumer_core);
            pinned.wait();
            assert!(ok, "cannot pin consumer to core {}", consumer_core.id);
            let start = Instant::now();
            for expected in 0..MESSAGES {
                let got = loop {
                    match rx.try_pop() {
                        Some(item) => break item,
                        None => spin(abort),
                    }
                };
                assert_eq!(got, expected, "message lost, duplicated or reordered");
            }
            let elapsed = start.elapsed();
            assert_eq!(rx.try_pop(), None, "unexpected extra message");
            elapsed
        });
        consumer.join().expect("consumer panicked")
    });

    println!(
        "{MESSAGES} messages, capacity {CAPACITY}, cores {} -> {}: {elapsed:.3?}, {:.1} M ops/sec",
        producer_core.id,
        consumer_core.id,
        MESSAGES as f64 / elapsed.as_secs_f64() / 1e6,
    );
}
