use super::*;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type, UInt64Type};
use arrow_array::Array;
use lob_core::{Command, NewOrder, OrderId, StpMode, TimeInForce, Timestamp, TraderId};
use lob_feed::{TapeEvent, TapeMeta, TapeWriter};
use std::io::Cursor;

const BID: Side = Side::Bid;
const ASK: Side = Side::Ask;

fn add(ts: u64, id: u64, side: Side, price: i64, qty: u64) -> TapeEvent {
    TapeEvent::Command {
        timestamp: Timestamp(ts),
        command: Command::Add(NewOrder {
            order_id: OrderId(id),
            trader_id: TraderId(0),
            side,
            price: Price(price),
            qty: Qty(qty),
            tif: TimeInForce::Gtc,
            stp: StpMode::None,
            timestamp: Timestamp(ts),
        }),
    }
}

fn cancel(ts: u64, id: u64) -> TapeEvent {
    TapeEvent::Command {
        timestamp: Timestamp(ts),
        command: Command::Cancel {
            order_id: OrderId(id),
        },
    }
}

fn features(events: &[TapeEvent], config: &FeatureConfig) -> RecordBatch {
    let meta = TapeMeta {
        tick_size_nanos: 10_000_000,
        ..TapeMeta::default()
    };
    let mut writer = TapeWriter::new(Cursor::new(Vec::new()), meta).unwrap();
    for &event in events {
        writer.write_event(event).unwrap();
    }
    let bytes = writer.finish().unwrap().into_inner();
    let report = extract_features(TapeView::from_bytes(&bytes).unwrap(), config).unwrap();
    assert_eq!(report.event_count, events.len() as u64);
    report.batch.as_ref().clone()
}

fn i64s(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Int64Type>().iter().collect()
}

fn f64s(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Float64Type>().iter().collect()
}

/// The values of `ofi`, those behind nulls included.
fn ofi(batch: &RecordBatch) -> (Vec<f64>, Vec<bool>) {
    let list = batch.column_by_name("ofi").unwrap().as_fixed_size_list();
    let values = list.values().as_primitive::<Float64Type>().values();
    let valid = (0..list.len()).map(|i| list.is_valid(i)).collect();
    (values.to_vec(), valid)
}

fn depth(depth: usize) -> FeatureConfig {
    FeatureConfig {
        depth,
        ..FeatureConfig::default()
    }
}

#[test]
fn formulas_and_nulls() {
    let events = [
        add(10, 1, BID, 100, 30),
        add(20, 2, ASK, 103, 10),
        add(30, 3, BID, 101, 5),
        add(40, 4, ASK, 104, 25),
        cancel(50, 3),
        cancel(60, 2),
        cancel(70, 4),
    ];
    let batch = features(&events, &depth(2));
    let ts: Vec<_> = (1..=7).map(|i| Some(i * 10)).collect();
    assert_eq!(i64s(&batch, "timestamp_ns"), ts);
    let bids = [100, 100, 101, 101, 100, 100, 100].map(Some);
    assert_eq!(i64s(&batch, "bid_px"), bids);
    let asks = [
        None,
        Some(103),
        Some(103),
        Some(103),
        Some(103),
        Some(104),
        None,
    ];
    assert_eq!(i64s(&batch, "ask_px"), asks);
    let spreads = [None, Some(3), Some(2), Some(2), Some(3), Some(4), None];
    assert_eq!(i64s(&batch, "spread_ticks"), spreads);
    let mids = f64s(&batch, "midprice");
    assert_eq!(mids[1..6], [101.5, 102.0, 102.0, 101.5, 102.0].map(Some));
    assert_eq!((mids[0], mids[6]), (None, None));
    // Row 3: 5 at 101, 10 at 103.
    let micro = f64s(&batch, "microprice")[2].unwrap();
    assert!((micro - (101.0 * 10.0 + 103.0 * 5.0) / 15.0).abs() < 1e-12);
    assert_eq!(f64s(&batch, "imbalance_l1")[2], Some(-5.0 / 15.0));
    // Row 4: bids 5 + 30, asks 10 + 25.
    assert_eq!(f64s(&batch, "imbalance_lk")[3], Some(0.0));

    let (flow, valid) = ofi(&batch);
    assert_eq!(valid, [false, true, true, true, true, true, false]);
    let rows: Vec<&[f64]> = flow.chunks(2).collect();
    assert!(rows[0].iter().chain(rows[6]).all(|v| v.is_nan()));
    assert_eq!(rows[1], [-10.0, 0.0]); // First ask appears.
    assert_eq!(rows[2], [5.0, 30.0]); // Better bid; the old best is now second.
    assert_eq!(rows[3], [0.0, -25.0]); // Second ask appears.
    assert_eq!(rows[4], [-5.0, -30.0]); // Best bid gone.
    assert_eq!(rows[5], [10.0, 25.0]); // Best ask gone, second moves up.

    // Behind the nulls.
    let ask_px = batch.column_by_name("ask_px").unwrap();
    assert_eq!(
        ask_px.as_primitive::<Int64Type>().values()[0],
        Price::INVALID.0
    );
    let mid = batch.column_by_name("midprice").unwrap();
    assert!(mid.as_primitive::<Float64Type>().values()[0].is_nan());
    let ask_qty = batch.column_by_name("ask_qty").unwrap();
    assert_eq!(ask_qty.as_primitive::<UInt64Type>().values()[0], 0);
    assert_eq!(batch.schema().metadata()["tick_size"], "0.01");
}

#[test]
fn grid_shows_the_book_at_each_time_and_sums_the_flow() {
    let config = FeatureConfig {
        sample_interval_ns: 10,
        ..depth(1)
    };
    let events = [
        add(12, 1, BID, 100, 1),
        add(13, 2, ASK, 102, 1),
        add(20, 3, BID, 100, 4), // Exactly on the grid: belongs to that row.
        add(21, 4, BID, 100, 8),
        add(22, 5, ASK, 102, 2),
        cancel(45, 1),
        cancel(50, 3),
    ];
    let batch = features(&events, &config);
    assert_eq!(i64s(&batch, "timestamp_ns"), [20, 30, 40, 50].map(Some));
    let bid_qty = batch.column_by_name("bid_qty").unwrap();
    let bid_qty = bid_qty.as_primitive::<UInt64Type>().values();
    assert_eq!(bid_qty[..], [5, 13, 13, 8]);
    assert_eq!(ofi(&batch).0, [4.0, 6.0, 0.0, -5.0]);
}

#[test]
fn events_without_effect_make_no_rows() {
    let modify = |ts, id, price, qty| TapeEvent::Command {
        timestamp: Timestamp(ts),
        command: Command::Modify {
            order_id: OrderId(id),
            new_price: Price(price),
            new_qty: Qty(qty),
            timestamp: Timestamp(ts),
        },
    };
    let TapeEvent::Command {
        command: Command::Add(order),
        ..
    } = add(4, 9, BID, 101, 3)
    else {
        unreachable!()
    };
    let missed = TapeEvent::Command {
        timestamp: Timestamp(4),
        command: Command::Add(NewOrder {
            tif: TimeInForce::Ioc,
            ..order
        }),
    };
    let events = [
        add(1, 1, BID, 100, 5),
        cancel(2, 77),
        modify(3, 1, 100, 5),
        missed,
        modify(5, 1, 100, 4),
    ];
    let batch = features(&events, &depth(1));
    assert_eq!(i64s(&batch, "timestamp_ns"), [1, 5].map(Some));
}

#[test]
fn level_columns_repeat_the_list() {
    let events = [
        add(1, 1, BID, 100, 5),
        add(2, 2, ASK, 101, 6),
        add(3, 3, ASK, 102, 7),
    ];
    let config = FeatureConfig {
        level_columns: true,
        ..depth(2)
    };
    let batch = features(&events, &config);
    assert_eq!(f64s(&batch, "ofi_l1"), [None, Some(-6.0), Some(0.0)]);
    assert_eq!(f64s(&batch, "ofi_l2"), [None, Some(0.0), Some(-7.0)]);
}

#[test]
fn bad_settings_and_runaway_grids_are_errors() {
    let bytes = |events: &[TapeEvent]| {
        let mut writer = TapeWriter::new(Cursor::new(Vec::new()), TapeMeta::default()).unwrap();
        for &event in events {
            writer.write_event(event).unwrap();
        }
        writer.finish().unwrap().into_inner()
    };
    let run = |events: &[TapeEvent], config| {
        extract_features(TapeView::from_bytes(&bytes(events)).unwrap(), &config)
    };
    for bad in [0, MAX_DEPTH + 1] {
        assert!(matches!(
            run(&[], depth(bad)),
            Err(SimError::InvalidConfig(_))
        ));
    }
    assert_eq!(run(&[], depth(3)).unwrap().batch.num_rows(), 0);
    let gap = [add(0, 1, BID, 1, 1), add(1 << 40, 2, BID, 1, 1)];
    let nanosecond = FeatureConfig {
        sample_interval_ns: 1,
        ..depth(1)
    };
    let result = run(&gap, nanosecond);
    assert!(matches!(result, Err(SimError::TooManyRows { .. })));
    let far = 1 << 63;
    let late = [add(far, 1, BID, 1, 1)];
    let result = run(&late, depth(1));
    assert!(matches!(result, Err(SimError::TimestampOutOfRange(ts)) if ts == far));
}
