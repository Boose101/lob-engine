//! Two-thread microbenchmarks of `lob_ring` (RFC 0001 section 3.2).
//!
//! Both threads are pinned to their own core and poll without `spin_loop`
//! hints: a `PAUSE` costs more than the hand-over being measured.

use std::hint::black_box;
use std::mem::MaybeUninit;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use core_affinity::CoreId;
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use lob_bench::affinity::{core_pair, pin};
use lob_ring::{channel, Consumer, Producer};

const CAPACITY: usize = 1024;
const BATCH: usize = 64;
/// Untimed iterations that warm both cores up after the threads have started.
const WARMUP: u64 = 2_000;

fn push(tx: &mut Producer<u64>, value: u64) {
    while tx.try_push(value).is_err() {}
}

fn pop(rx: &mut Consumer<u64>) -> u64 {
    loop {
        if let Some(value) = rx.try_pop() {
            return value;
        }
    }
}

/// Runs `local` and `remote` on their own pinned threads, connected by a ring in
/// each direction, and returns the duration measured by `local`.
fn on_two_cores(
    (local_core, remote_core): (CoreId, CoreId),
    local: impl FnOnce(Producer<u64>, Consumer<u64>) -> Duration + Send,
    remote: impl FnOnce(Producer<u64>, Consumer<u64>) + Send,
) -> Duration {
    let (request_tx, request_rx) = channel(CAPACITY);
    let (reply_tx, reply_rx) = channel(CAPACITY);
    let start = &Barrier::new(2);
    thread::scope(|scope| {
        scope.spawn(move || {
            pin(remote_core);
            start.wait();
            remote(reply_tx, request_rx);
        });
        let local = scope.spawn(move || {
            pin(local_core);
            start.wait();
            local(request_tx, reply_rx)
        });
        local.join().expect("measuring thread panicked")
    })
}

/// One item there and one back: the reported time is a full round trip, i.e.
/// two one-way hand-overs.
fn ping_pong(c: &mut Criterion) {
    let cores = core_pair();
    c.bench_function("ring/ping_pong_round_trip", |b| {
        b.iter_custom(|iters| {
            on_two_cores(
                cores,
                |mut tx, mut rx| {
                    let mut round_trips = |count| {
                        for i in 0..count {
                            push(&mut tx, i);
                            assert_eq!(pop(&mut rx), i);
                        }
                    };
                    round_trips(WARMUP);
                    let start = Instant::now();
                    round_trips(iters);
                    start.elapsed()
                },
                |mut tx, mut rx| {
                    for _ in 0..WARMUP + iters {
                        let value = pop(&mut rx);
                        push(&mut tx, value);
                    }
                },
            )
        });
    });
}

/// One-way streaming with `push_slice` and `pop_slice`. An iteration is one
/// batch of 64 items; the clock stops once the consumer has received them all.
fn batch_throughput(c: &mut Criterion) {
    let cores = core_pair();
    let mut group = c.benchmark_group("ring");
    group.throughput(Throughput::Elements(BATCH as u64));
    group.bench_function("batch_64_throughput", |b| {
        b.iter_custom(|iters| {
            on_two_cores(
                cores,
                |mut tx, mut rx| {
                    let items: [u64; BATCH] = std::array::from_fn(|i| i as u64);
                    let mut stream = |batches| {
                        for _ in 0..batches {
                            let mut rest = black_box(&items[..]);
                            while !rest.is_empty() {
                                rest = &rest[tx.push_slice(rest)..];
                            }
                        }
                        // Wait for the consumer's receipt.
                        pop(&mut rx)
                    };
                    stream(WARMUP);
                    let start = Instant::now();
                    stream(iters);
                    start.elapsed()
                },
                |mut tx, mut rx| {
                    let mut buffer = [const { MaybeUninit::<u64>::uninit() }; BATCH];
                    for batches in [WARMUP, iters] {
                        let mut missing = batches * BATCH as u64;
                        while missing > 0 {
                            let received = rx.pop_slice(&mut buffer);
                            black_box(&buffer[..received]);
                            missing -= received as u64;
                        }
                        push(&mut tx, batches);
                    }
                },
            )
        });
    });
    group.finish();
}

criterion_group!(benches, ping_pong, batch_throughput);
criterion_main!(benches);
