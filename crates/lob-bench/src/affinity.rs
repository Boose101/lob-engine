//! Pinning benchmark threads to CPU cores.

use core_affinity::CoreId;

/// Environment variable overriding the cores to pin to, e.g. `2,3`.
pub const CORES_VAR: &str = "LOB_BENCH_CORES";

/// Two distinct cores for a producer and a consumer: those named by
/// [`CORES_VAR`], else the last two available ones (core 0 tends to serve
/// interrupts).
///
/// Verifies on a scratch thread that pinning works, so that later calls to
/// [`pin`] do not fail while a peer thread is already spinning.
///
/// # Panics
/// If two distinct cores are not available or cannot be pinned to.
#[must_use]
pub fn core_pair() -> (CoreId, CoreId) {
    let available = core_affinity::get_core_ids().expect("cannot list CPU cores");
    let pair = match std::env::var(CORES_VAR) {
        Ok(list) => {
            let ids: Vec<usize> = list
                .split(',')
                .map(|id| id.trim().parse().expect("core ids must be integers"))
                .collect();
            let [first, second] = ids[..] else {
                panic!("{CORES_VAR} must name exactly two cores, got {list:?}");
            };
            (CoreId { id: first }, CoreId { id: second })
        }
        Err(_) => match available[..] {
            [.., first, second] => (first, second),
            _ => panic!("needs 2 cores to pin to, found {}", available.len()),
        },
    };
    assert_ne!(pair.0, pair.1, "the two cores must be distinct");
    for core in [pair.0, pair.1] {
        assert!(available.contains(&core), "core {} unavailable", core.id);
        std::thread::spawn(move || pin(core))
            .join()
            .expect("pinning works");
    }
    pair
}

/// Pins the calling thread to `core`.
///
/// # Panics
/// If the OS refuses.
pub fn pin(core: CoreId) {
    assert!(
        core_affinity::set_for_current(core),
        "cannot pin to core {}",
        core.id
    );
}
