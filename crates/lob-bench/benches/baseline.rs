//! Baseline microbenchmarks.
//!
//! These exercise the harness, not the engine: they establish the measurement
//! floor against which real book and ring benchmarks can later be compared.

use std::hint::black_box;
use std::time::Instant;

use criterion::{criterion_group, criterion_main, Criterion};
use lob_bench::latency_histogram;
use lob_core::Price;

/// Criterion baseline: construct and compare two prices.
fn price_compare(c: &mut Criterion) {
    c.bench_function("price_compare", |b| {
        b.iter(|| Price(black_box(10_000)) < Price(black_box(10_001)));
    });
}

/// HdrHistogram baseline: per-operation latency, including `Instant` overhead.
fn price_compare_latency(_: &mut Criterion) {
    const SAMPLES: u64 = 10_000;

    let mut histogram = latency_histogram();
    for _ in 0..SAMPLES {
        let start = Instant::now();
        black_box(Price(black_box(10_000)) < Price(black_box(10_001)));
        let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        histogram.record(nanos).expect("histogram auto-resizes");
    }
    println!(
        "price_compare latency (ns, incl. timer): n={} p50={} p99={} p99.9={} max={}",
        histogram.len(),
        histogram.value_at_quantile(0.50),
        histogram.value_at_quantile(0.99),
        histogram.value_at_quantile(0.999),
        histogram.max(),
    );
}

criterion_group!(benches, price_compare, price_compare_latency);
criterion_main!(benches);
