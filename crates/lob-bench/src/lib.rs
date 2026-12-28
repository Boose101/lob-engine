//! Shared helpers for the `lob-engine` benchmarks.
//!
//! Criterion measures throughput and mean cost; HdrHistogram captures the tail
//! of the latency distribution. The benchmarks themselves live in `benches/`.

#![forbid(unsafe_code)]

use hdrhistogram::Histogram;

/// Significant decimal digits kept by latency histograms.
pub const SIGNIFICANT_DIGITS: u8 = 3;

/// Creates an auto-resizing histogram for latencies in nanoseconds.
#[must_use]
pub fn latency_histogram() -> Histogram<u64> {
    Histogram::new(SIGNIFICANT_DIGITS).expect("SIGNIFICANT_DIGITS is within 0..=5")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_hdrhistogram() {
        let mut histogram = Histogram::<u64>::new(3).expect("3 significant digits is valid");
        for value in [10, 20, 1_000] {
            histogram.record(value).expect("histogram auto-resizes");
        }
        assert_eq!(histogram.len(), 3);
        assert_eq!(histogram.max(), 1_000);
    }

    #[test]
    fn smoke_latency_histogram_starts_empty() {
        assert!(latency_histogram().is_empty());
    }
}
