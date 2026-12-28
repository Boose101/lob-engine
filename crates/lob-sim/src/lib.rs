//! Placeholder for the simulation driver.
//!
//! It will eventually replay feed events through the book and model fills.
//! For now it only holds a configuration stub.

#![forbid(unsafe_code)]

use lob_core::Price;

/// Placeholder simulation settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimConfig {
    /// Seed for reproducible runs.
    pub seed: u64,
    /// Price around which synthetic flow starts.
    pub initial_price: Price,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_sim_config() {
        let config = SimConfig {
            seed: 42,
            initial_price: Price(10_000),
        };
        assert_eq!(config.seed, 42);
        assert_eq!(config.initial_price, Price(10_000));
    }
}
