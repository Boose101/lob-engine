//! Microbenchmarks of `lob_core::OrderBook` (RFC 0001 section 3.2).
//!
//! A single book operation takes tens of nanoseconds, about as long as reading
//! the clock. Every iteration therefore times a batch of [`BATCH`] operations
//! and `Throughput::Elements` reports the per-operation rate: divide the
//! printed time by the batch size to get the cost of one operation.
//!
//! `iter_batched` rebuilds the book before each batch, outside the measurement.
//! It is the same book object each time, so its memory is as warm as it would
//! be in steady state.

use std::cell::RefCell;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use lob_core::{
    CapacityPolicy, Command, Event, NewOrder, OrderBook, OrderId, Price, Qty, Side, StpMode,
    TimeInForce, Timestamp, TraderId, LADDER_TICKS,
};

/// Operations per timed batch.
const BATCH: usize = 512;
/// Best ask of the seeded books, in the middle of the dense window.
const TOUCH: i64 = LADDER_TICKS as i64 / 2;
const QTY: u64 = 100;

/// Makers use trader 0 and takers trader 1, so self-trades never arise.
fn limit(id: u64, side: Side, price: i64, qty: u64) -> Command {
    Command::Add(NewOrder {
        order_id: OrderId(id),
        trader_id: TraderId((side == Side::Bid).into()),
        side,
        price: Price(price),
        qty: Qty(qty),
        tif: TimeInForce::Gtc,
        stp: StpMode::None,
        timestamp: Timestamp(id),
    })
}

/// `levels` ask levels of `depth` orders each, with ids counting up from 1. The
/// orders arrive interleaved across levels, as they would in a real market.
fn asks(levels: u64, depth: u64) -> Vec<Command> {
    (0..levels * depth)
        .map(|i| limit(i + 1, Side::Ask, TOUCH + (i % levels) as i64, QTY))
        .collect()
}

/// Id of the order at `position` in the queue of `level` in a book of [`asks`].
fn id_at(levels: u64, level: u64, position: u64) -> OrderId {
    OrderId(position * levels + level + 1)
}

/// Benchmarks `ops` on a book holding `seed`. Each operation must emit exactly
/// `events_per_op` events, which guards against measuring the wrong thing.
fn bench_ops(
    c: &mut Criterion,
    name: &str,
    seed: &[Command],
    ops: &[Command],
    events_per_op: usize,
) {
    let policy = CapacityPolicy::default();
    let mut book = OrderBook::with_base_price(policy, Price(0)).expect("valid capacity");
    let mut events: Vec<Event> = Vec::with_capacity(64);

    let max_id = seed
        .iter()
        .chain(ops)
        .filter_map(|command| match command {
            Command::Add(order) => Some(order.order_id.0),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let reset = |book: &mut OrderBook, events: &mut Vec<Event>| {
        for id in 1..=max_id {
            // Orders that are already gone are rejected, which is fine.
            let _ = book.process(
                Command::Cancel {
                    order_id: OrderId(id),
                },
                events,
            );
            events.clear();
        }
        assert_eq!(book.order_count(), 0);
        for &command in seed {
            book.process(command, events).expect("valid seed order");
            events.clear();
        }
    };

    reset(&mut book, &mut events);
    for &op in ops {
        book.process(op, &mut events).expect("valid operation");
        assert_eq!(events.len(), events_per_op, "{name}: {op:?} -> {events:?}");
        events.clear();
    }

    // Setup and routine both need the book, though never at the same time.
    let state = RefCell::new((book, events));
    let mut group = c.benchmark_group("core");
    group.throughput(Throughput::Elements(ops.len() as u64));
    group.bench_function(name, |b| {
        b.iter_batched(
            || {
                let (book, events) = &mut *state.borrow_mut();
                reset(book, events);
            },
            |()| {
                let (book, events) = &mut *state.borrow_mut();
                for op in ops {
                    events.clear();
                    let _ = black_box(book.process(black_box(*op), events));
                    black_box(events.as_slice());
                }
            },
            // Setup must run right before every batch, not several times ahead.
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

fn add(c: &mut Criterion) {
    let seed = asks(64, 8);
    let first_id = seed.len() as u64 + 1;
    let ops: Vec<Command> = (0..BATCH as u64)
        .map(|i| limit(first_id + i, Side::Ask, TOUCH + (i % 64) as i64, QTY))
        .collect();
    bench_ops(c, "add_resting", &seed, &ops, 1);
}

fn cancel(c: &mut Criterion) {
    // Removing 8 of 24 orders per level never exhausts a queue, so each victim
    // really is at the head, in the middle, or at the tail when its turn comes.
    const LEVELS: u64 = 64;
    const DEPTH: u64 = 24;
    const PER_LEVEL: u64 = BATCH as u64 / LEVELS;
    const MID: u64 = (DEPTH - PER_LEVEL) / 2;
    let seed = asks(LEVELS, DEPTH);
    let positions = [
        ("cancel_head", std::array::from_fn(|k| k as u64)),
        ("cancel_mid", std::array::from_fn(|k| MID + k as u64)),
        ("cancel_tail", std::array::from_fn(|k| DEPTH - 1 - k as u64)),
    ];
    for (name, positions) in positions {
        let positions: [u64; PER_LEVEL as usize] = positions;
        let ops: Vec<Command> = positions
            .into_iter()
            .flat_map(|position| (0..LEVELS).map(move |level| id_at(LEVELS, level, position)))
            .map(|order_id| Command::Cancel { order_id })
            .collect();
        bench_ops(c, name, &seed, &ops, 1);
    }
}

fn modify(c: &mut Criterion) {
    const LEVELS: u64 = 64;
    let seed = asks(LEVELS, BATCH as u64 / LEVELS);
    let variants = [
        ("modify_qty_down_in_place", 0, QTY - 1),
        ("modify_qty_up_requeue", 0, QTY + 1),
        ("modify_price_requeue", 1, QTY),
    ];
    for (name, price_change, new_qty) in variants {
        let ops: Vec<Command> = (0..BATCH as u64)
            .map(|i| Command::Modify {
                order_id: OrderId(i + 1),
                new_price: Price(TOUCH + (i % LEVELS) as i64 + price_change),
                new_qty: Qty(new_qty),
                timestamp: Timestamp(i),
            })
            .collect();
        bench_ops(c, name, &seed, &ops, 1);
    }
}

/// Takers that consume whole levels of one order each, so every fill also
/// empties a level and moves the best price.
fn trade(c: &mut Criterion) {
    for (name, levels_per_taker) in [("trade_1_level", 1), ("trade_5_levels", 5)] {
        let takers = BATCH as u64 / levels_per_taker;
        let levels = takers * levels_per_taker;
        let seed = asks(levels, 1);
        let ops: Vec<Command> = (0..takers)
            .map(|i| {
                let last_level = (i + 1) * levels_per_taker - 1;
                let price = TOUCH + last_level as i64;
                limit(levels + 1 + i, Side::Bid, price, QTY * levels_per_taker)
            })
            .collect();
        // `Accepted`, then one `Trade` per level.
        bench_ops(c, name, &seed, &ops, 1 + levels_per_taker as usize);
    }
}

fn bbo(c: &mut Criterion) {
    let mut book = OrderBook::new();
    let mut events = Vec::new();
    let bids = (0..64).map(|i| limit(1000 + i, Side::Bid, TOUCH - 1 - i as i64, QTY));
    for command in asks(64, 8).into_iter().chain(bids) {
        book.process(command, &mut events).expect("valid order");
    }
    assert_eq!(book.best_bid(), Some(Price(TOUCH - 1)));
    assert_eq!(book.best_ask(), Some(Price(TOUCH)));
    c.bench_function("core/bbo_lookup", |b| {
        b.iter(|| {
            let book = black_box(&book);
            (book.best_bid(), book.best_ask())
        });
    });
}

criterion_group!(benches, add, cancel, modify, trade, bbo);
criterion_main!(benches);
