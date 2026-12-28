//! Determinism and validity of the synthetic feed.

use lob_core::*;
use lob_feed::tape::{KIND_ADD, KIND_CANCEL, KIND_MODIFY};
use lob_feed::*;
use proptest::prelude::*;

fn config(seed: u64, count: u64) -> SyntheticConfig {
    SyntheticConfig {
        seed,
        target_resting: 200,
        count,
        ..SyntheticConfig::default()
    }
}

fn bytes(config: SyntheticConfig) -> Vec<u8> {
    let feed = SyntheticFeed::new(config).unwrap();
    feed.flat_map(|record| record.to_bytes()).collect()
}

/// Replays a feed into a fresh book, checking every promise it makes.
fn replay(config: SyntheticConfig) -> OrderBook {
    let mut book = OrderBook::new();
    let mut events = Vec::new();
    let mut clock = 0;
    let mut feed = SyntheticFeed::new(config).unwrap();
    let mut count = 0;
    while let Some(record) = feed.next() {
        count += 1;
        assert!(record.timestamp_ns > clock);
        clock = record.timestamp_ns;
        let command = record.event().unwrap().command().unwrap();
        let aggressive = match command {
            Command::Add(order) => {
                assert!(order.price.0 > 0 && order.qty.0 > 0);
                order.tif == TimeInForce::Ioc
            }
            Command::Cancel { order_id } => {
                assert!(book.order(order_id).is_some());
                false
            }
            Command::Modify {
                order_id,
                new_price,
                new_qty,
                ..
            } => {
                assert!(book.order(order_id).is_some());
                assert!(new_price.0 > 0 && new_qty.0 > 0);
                false
            }
        };
        events.clear();
        book.process(command, &mut events).unwrap();
        let traded = events.iter().any(|e| matches!(e, Event::Trade { .. }));
        assert_eq!(traded, aggressive);
        if let (Some(bid), Some(ask)) = (book.best_bid(), book.best_ask()) {
            assert!(ask.0 - bid.0 >= i64::from(config.spread_ticks));
        }
        assert_eq!(book.order_count(), feed.book().order_count());
    }
    assert_eq!(count, config.count);
    for side in [Side::Bid, Side::Ask] {
        let expected = feed.book().l2_snapshot(side, usize::MAX);
        assert_eq!(book.l2_snapshot(side, usize::MAX), expected);
    }
    book
}

#[test]
fn same_seed_same_bytes() {
    assert_eq!(bytes(config(7, 50_000)), bytes(config(7, 50_000)));
    assert_ne!(bytes(config(7, 100)), bytes(config(8, 100)));
    // A longer run extends a shorter one.
    let long = bytes(config(7, 5_000));
    assert!(long.starts_with(&bytes(config(7, 1_000))));
}

/// Pins the output across versions and platforms (FNV-1a of the records).
#[test]
fn output_is_pinned() {
    let hash = bytes(config(42, 10_000))
        .into_iter()
        .fold(0xCBF2_9CE4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
        });
    assert_eq!(hash, PINNED, "got {hash:#018x}");
}

const PINNED: u64 = 0xC9F5_B247_426D_9593;

#[test]
fn replays_without_rejects_and_hovers_around_the_target() {
    let config = config(1, 100_000);
    let book = replay(config);
    assert!((100..=400).contains(&book.order_count()));

    let mut kinds = [0u32; 3];
    let mut aggressive = 0;
    for record in SyntheticFeed::new(config).unwrap() {
        kinds[usize::from(record.kind)] += 1;
        aggressive += u32::from(record.tif == TimeInForce::Ioc as u8);
    }
    for kind in [KIND_ADD, KIND_CANCEL, KIND_MODIFY] {
        assert!(kinds[usize::from(kind)] > 10_000, "{kinds:?}");
    }
    assert!(aggressive > 3_000, "{aggressive}");
}

#[test]
fn count_is_exact() {
    let mut feed = SyntheticFeed::new(config(1, 3)).unwrap();
    assert_eq!(feed.size_hint(), (3, Some(3)));
    assert_eq!(feed.by_ref().count(), 3);
    assert_eq!(feed.next(), None);
    assert_eq!(SyntheticFeed::new(config(1, 0)).unwrap().next(), None);
}

#[test]
fn invalid_configurations_are_refused() {
    use SyntheticConfigError::*;
    let error = |change: fn(&mut SyntheticConfig)| {
        let mut config = config(1, 1);
        change(&mut config);
        SyntheticFeed::new(config).unwrap_err()
    };
    assert_eq!(error(|c| c.spread_ticks = 0), ZeroSpread);
    for change in [
        (|c| c.base_price = Price(0)) as fn(&mut SyntheticConfig),
        |c| c.base_price = Price(1),
        |c| c.base_price = Price::INVALID,
        |c| c.base_price = Price(i64::MAX - 65),
    ] {
        assert_eq!(error(change), BasePriceOutOfRange);
    }
    assert_eq!(error(|c| c.target_resting = 0), TargetRestingOutOfRange);
    assert_eq!(
        error(|c| c.target_resting = SyntheticConfig::MAX_TARGET_RESTING + 1),
        TargetRestingOutOfRange
    );
    for change in [
        (|c| c.p_add = f64::NAN) as fn(&mut SyntheticConfig),
        |c| c.p_cancel = -0.1,
        |c| c.p_modify = 1.1,
        |c| (c.p_add, c.p_cancel, c.p_modify, c.p_cross) = (0.0, 0.0, 0.0, 0.0),
    ] {
        assert_eq!(error(change), InvalidWeights);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn any_valid_configuration_replays_cleanly(
        seed: u64,
        spread_ticks in 1u32..50,
        above in 1i64..200,
        target_resting in 1usize..50,
        weights in prop::array::uniform4(prop_oneof![Just(0.0), 0.0..=1.0]),
    ) {
        prop_assume!(weights.iter().sum::<f64>() > 0.0);
        let [p_add, p_cancel, p_modify, p_cross] = weights;
        replay(SyntheticConfig {
            seed,
            base_price: Price(i64::from(spread_ticks / 2) + above),
            spread_ticks,
            target_resting,
            p_add,
            p_cancel,
            p_modify,
            p_cross,
            count: 2_000,
        });
    }
}
