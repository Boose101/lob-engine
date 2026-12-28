//! Latency models and the delayed links built on them (RFC 0002 §2.1).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::rng::SimRng;

/// Draws the delay of one message, in nanoseconds. Must not allocate.
pub trait LatencyModel {
    /// The next delay.
    fn sample(&self, rng: &mut SimRng) -> u64;

    /// Whether every delay is 0. The engine then skips the queue for that link,
    /// which is faster and gives the same results.
    fn is_zero(&self) -> bool {
        false
    }
}

/// The same delay for every message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FixedLatency(pub u64);

impl LatencyModel for FixedLatency {
    #[inline]
    fn sample(&self, _: &mut SimRng) -> u64 {
        self.0
    }

    fn is_zero(&self) -> bool {
        self.0 == 0
    }
}

/// Delays of `exp(mu + sigma * z)` nanoseconds, `z` standard normal, clamped to
/// `min_ns..=max_ns`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogNormalLatency {
    /// Mean of the logarithm.
    pub mu: f64,
    /// Standard deviation of the logarithm.
    pub sigma: f64,
    /// Smallest delay.
    pub min_ns: u64,
    /// Largest delay. It wins if it is below `min_ns`.
    pub max_ns: u64,
}

impl LatencyModel for LogNormalLatency {
    #[inline]
    fn sample(&self, rng: &mut SimRng) -> u64 {
        // Box-Muller. The second variate is dropped to keep the model
        // stateless; `1 - unit()` is in (0, 1], so the logarithm is finite.
        let radius = (-2.0 * (1.0 - rng.unit()).ln()).sqrt();
        let z = radius * (std::f64::consts::TAU * rng.unit()).cos();
        // A float-to-int cast saturates, and maps NaN to 0.
        let ns = (self.mu + self.sigma * z).exp() as u64;
        ns.max(self.min_ns).min(self.max_ns)
    }
}

/// Uniform draws from measured delays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmpiricalLatency {
    /// The measurements. With none, every delay is 0.
    pub samples_ns: Box<[u64]>,
}

impl LatencyModel for EmpiricalLatency {
    #[inline]
    fn sample(&self, rng: &mut SimRng) -> u64 {
        let at = rng.below(self.samples_ns.len() as u64) as usize;
        self.samples_ns.get(at).copied().unwrap_or(0)
    }
}

/// When something happens: first by time, then by order of creation.
pub(crate) type Due = (u64, u64);

struct Scheduled<T> {
    due: Due,
    payload: T,
}

// Reversed, because `BinaryHeap` is a max-heap.
impl<T> Ord for Scheduled<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        other.due.cmp(&self.due)
    }
}

impl<T> PartialOrd for Scheduled<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> PartialEq for Scheduled<T> {
    fn eq(&self, other: &Self) -> bool {
        self.due == other.due
    }
}

impl<T> Eq for Scheduled<T> {}

/// A one-way connection: messages arrive late, but never overtake each other.
pub(crate) struct Link<L, T> {
    model: L,
    rng: SimRng,
    last_arrival: u64,
    in_flight: BinaryHeap<Scheduled<T>>,
}

impl<L: LatencyModel, T> Link<L, T> {
    pub(crate) fn new(model: L, rng: SimRng, capacity: usize) -> Self {
        Self {
            model,
            rng,
            last_arrival: 0,
            in_flight: BinaryHeap::with_capacity(capacity),
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.model.is_zero()
    }

    /// Sends a message at `now` and returns its arrival time.
    #[inline]
    pub(crate) fn send(&mut self, now: u64, seq: u64, payload: T) -> u64 {
        let arrival = now
            .saturating_add(self.model.sample(&mut self.rng))
            .max(self.last_arrival);
        self.last_arrival = arrival;
        self.in_flight.push(Scheduled {
            due: (arrival, seq),
            payload,
        });
        arrival
    }

    /// When the next message arrives.
    #[inline]
    pub(crate) fn next_due(&self) -> Option<Due> {
        self.in_flight.peek().map(|next| next.due)
    }

    /// Takes the next message.
    #[inline]
    pub(crate) fn receive(&mut self) -> Option<T> {
        self.in_flight.pop().map(|next| next.payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG_NORMAL: LogNormalLatency = LogNormalLatency {
        mu: 7.0,
        sigma: 1.5,
        min_ns: 200,
        max_ns: 50_000,
    };

    fn draws(model: &impl LatencyModel, seed: u64, n: usize) -> Vec<u64> {
        let mut rng = SimRng::new(seed);
        (0..n).map(|_| model.sample(&mut rng)).collect()
    }

    #[test]
    fn fixed_is_constant() {
        assert_eq!(draws(&FixedLatency(42), 1, 3), [42; 3]);
        assert!(FixedLatency(0).is_zero());
        assert!(!FixedLatency(1).is_zero());
    }

    #[test]
    fn log_normal_is_clamped_seeded_and_centred() {
        let a = draws(&LOG_NORMAL, 3, 100_000);
        assert_eq!(a, draws(&LOG_NORMAL, 3, 100_000));
        assert_ne!(a, draws(&LOG_NORMAL, 4, 100_000));
        assert_eq!(a.iter().min(), Some(&200));
        assert_eq!(a.iter().max(), Some(&50_000));
        // The median of a log-normal is exp(mu); clamping does not move it.
        let mut sorted = a;
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2] as f64;
        assert!((median / 7.0f64.exp() - 1.0).abs() < 0.03, "{median}");
    }

    #[test]
    fn degenerate_parameters_do_not_panic() {
        let bad = LogNormalLatency {
            mu: f64::NAN,
            sigma: f64::INFINITY,
            min_ns: 10,
            max_ns: 5,
        };
        assert_eq!(draws(&bad, 0, 2), [5, 5]);
        let none = EmpiricalLatency {
            samples_ns: Box::new([]),
        };
        assert_eq!(draws(&none, 0, 2), [0, 0]);
    }

    #[test]
    fn empirical_draws_every_sample_and_nothing_else() {
        let model = EmpiricalLatency {
            samples_ns: Box::new([5, 9, 13]),
        };
        let mut seen = draws(&model, 0, 1_000);
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen, [5, 9, 13]);
    }

    #[test]
    fn links_are_fifo_and_never_early() {
        let mut link = Link::new(LOG_NORMAL, SimRng::new(9), 16);
        let mut last = 0;
        for seq in 0..10_000 {
            let now = seq * 100;
            let arrival = link.send(now, seq, seq);
            assert!(arrival >= last && arrival >= now + LOG_NORMAL.min_ns);
            last = arrival;
        }
        let received: Vec<u64> = std::iter::from_fn(|| link.receive()).collect();
        assert!(received.iter().copied().eq(0..10_000));
    }

    #[test]
    fn arrival_saturates_instead_of_wrapping() {
        let mut link = Link::new(FixedLatency(u64::MAX), SimRng::new(0), 1);
        assert_eq!(link.send(5, 0, ()), u64::MAX);
    }

    #[test]
    fn messages_are_ordered_by_time_then_sequence() {
        let mut link = Link::new(FixedLatency(0), SimRng::new(0), 4);
        link.send(7, 3, "b");
        link.send(7, 1, "a");
        link.send(8, 0, "c");
        assert_eq!(link.next_due(), Some((7, 1)));
        let received: Vec<_> = std::iter::from_fn(|| link.receive()).collect();
        assert_eq!(received, ["a", "b", "c"]);
    }
}
