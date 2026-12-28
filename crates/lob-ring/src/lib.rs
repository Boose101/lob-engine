//! Placeholder for the single-producer, single-consumer (SPSC) ring buffer.
//!
//! No ring logic lives here yet: the memory layout, atomic orderings and API
//! await approval of RFC 0001 (`docs/rfcs/0001-phase1-core-and-ring.md`).

/// Implementation status of this crate.
pub const STATUS: &str = "awaiting RFC 0001";

#[cfg(test)]
mod tests {
    #[test]
    fn smoke_ring_is_still_a_placeholder() {
        assert_eq!(super::STATUS, "awaiting RFC 0001");
    }
}
