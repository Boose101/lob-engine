//! `SimEngine` end to end: event order, latency, accounting, determinism.

use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt8Type};
use arrow_array::{Array, RecordBatch};
use lob_core::*;
use lob_feed::*;
use lob_sim::*;

const BID: Side = Side::Bid;
const ASK: Side = Side::Ask;

fn at(ts: u64, command: Command) -> TapeEvent {
    TapeEvent::Command {
        timestamp: Timestamp(ts),
        command,
    }
}

fn add(ts: u64, id: u64, side: Side, price: i64, qty: u64) -> TapeEvent {
    at(
        ts,
        Command::Add(NewOrder {
            order_id: OrderId(id),
            trader_id: TraderId(0),
            side,
            price: Price(price),
            qty: Qty(qty),
            tif: TimeInForce::Gtc,
            stp: StpMode::None,
            timestamp: Timestamp(ts),
        }),
    )
}

/// One callback: its time, the best ask then visible, and the known position.
type Seen = (&'static str, u64, Option<Price>, i64);

/// Sends one order at the first update that shows both sides, and takes notes.
struct Probe {
    order: Option<(Side, i64, u64, TimeInForce)>,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Strategy for Probe {
    fn on_book_update(&mut self, ctx: &SimContext<'_>, actions: &mut ActionBuffer) {
        assert_eq!(ctx.asks.first().map(|l| l.price), ctx.book.best_ask());
        self.note("book", ctx);
        if !ctx.bids.is_empty() && !ctx.asks.is_empty() {
            if let Some((side, price, qty, tif)) = self.order.take() {
                actions.submit(side, Price(price), Qty(qty), tif);
            }
        }
    }

    fn on_fill(&mut self, _: &FillEvent, ctx: &SimContext<'_>, _: &mut ActionBuffer) {
        self.note("fill", ctx);
    }

    fn on_reject(&mut self, _: OrderId, _: RejectReason, ctx: &SimContext<'_>) {
        self.note("reject", ctx);
    }
}

impl Probe {
    fn note(&self, what: &'static str, ctx: &SimContext<'_>) {
        let entry = (what, ctx.timestamp, ctx.book.best_ask(), ctx.position);
        self.seen.lock().unwrap().push(entry);
    }
}

fn probe(
    events: &[TapeEvent],
    order: (Side, i64, u64, TimeInForce),
    latency: (u64, u64),
    tie_break: TieBreak,
) -> (Vec<Seen>, BacktestSummary, RecordBatch) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let strategy = Probe {
        order: Some(order),
        seen: Arc::clone(&seen),
    };
    let config = SimConfig {
        base_price: Price(100),
        tie_break,
        ..SimConfig::default()
    };
    let source = Events::venue_deltas(events.iter().copied());
    let (feed, orders) = (FixedLatency(latency.0), FixedLatency(latency.1));
    let mut engine = SimEngine::new(source, strategy, feed, orders, &config).unwrap();
    engine.run().unwrap();
    let summary = engine.summary();
    let batch = engine.into_batch(&TapeMeta::default()).unwrap();
    let seen = seen.lock().unwrap().clone();
    (seen, summary, batch.as_ref().clone())
}

fn i64s(batch: &RecordBatch, name: &str) -> Vec<i64> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Int64Type>().values().to_vec()
}

fn u8s(batch: &RecordBatch, name: &str) -> Vec<u8> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<UInt8Type>().values().to_vec()
}

fn moving_market() -> [TapeEvent; 5] {
    [
        add(100, 1, BID, 99, 10),
        add(200, 2, ASK, 101, 10),
        at(
            250,
            Command::Cancel {
                order_id: OrderId(2),
            },
        ),
        add(260, 3, ASK, 105, 10),
        add(1_000, 4, BID, 98, 1),
    ]
}

#[test]
fn strategy_sees_the_past_and_trades_in_the_future() {
    let order = (BID, 110, 4, TimeInForce::Ioc);
    let run = |latency| probe(&moving_market(), order, latency, TieBreak::MarketFirst);

    // Without latency it gets the 101 it reacted to.
    let (_, summary, batch) = run((0, 0));
    assert_eq!(i64s(&batch, "price"), [110, 101]);
    assert_eq!(summary.final_cash_ticks, -404);

    // The order needs 100 ns, and by then the market has moved.
    let (_, _, batch) = run((0, 100));
    assert_eq!(i64s(&batch, "price"), [110, 105]);
    assert_eq!(i64s(&batch, "timestamp_ns"), [300, 300]);
    assert_eq!(i64s(&batch, "submitted_ns"), [200, 200]);

    // So it has if the news needs 100 ns, during which the strategy still
    // believes in the old price.
    let (seen, _, batch) = run((100, 0));
    assert_eq!(i64s(&batch, "price"), [110, 105]);
    assert_eq!(i64s(&batch, "timestamp_ns"), [300, 300]);
    let expected = [
        ("book", 200, None, 0),
        ("book", 300, Some(Price(101)), 0),
        ("book", 350, None, 0),
        ("book", 360, Some(Price(105)), 0),
        ("fill", 400, Some(Price(105)), 4),
    ];
    assert_eq!(seen, expected);
}

#[test]
fn ties_go_to_the_market_unless_configured_otherwise() {
    // The order arrives at 250, when the ask it wants is canceled.
    let order = (BID, 101, 4, TimeInForce::Ioc);
    let run = |tie| probe(&moving_market(), order, (0, 50), tie).1.fill_count;
    assert_eq!(run(TieBreak::MarketFirst), 0);
    assert_eq!(run(TieBreak::StrategyFirst), 1);
}

#[test]
fn messages_in_flight_at_the_end_are_lost() {
    let order = (BID, 110, 4, TimeInForce::Ioc);
    let run = |latency| probe(&moving_market(), order, latency, TieBreak::MarketFirst).1;
    assert_eq!(run((0, 800)).order_count, 1);
    assert_eq!(run((0, 801)).order_count, 0);
}

#[test]
fn account_is_marked_to_the_midprice() {
    let events = [
        add(1, 1, BID, 99, 10),
        add(2, 2, ASK, 101, 10),
        add(3, 3, BID, 100, 1), // Mid 100.5.
        at(
            4,
            Command::Cancel {
                order_id: OrderId(3),
            },
        ),
        at(
            5,
            Command::Cancel {
                order_id: OrderId(1),
            },
        ), // No mid: keeps 100.
        add(6, 4, BID, 100, 1),
    ];
    let order = (BID, 101, 3, TimeInForce::Gtc);
    let (_, summary, batch) = probe(&events, order, (0, 0), TieBreak::MarketFirst);
    assert_eq!(summary.final_position, 3);
    assert_eq!(summary.final_cash_ticks, -303);
    assert_eq!(summary.final_pnl_ticks, 3.0 * 100.5 - 303.0);
    assert_eq!(summary.max_drawdown_ticks, 3.0);
    assert_eq!(i64s(&batch, "position"), [0, 3]);
    assert_eq!(u8s(&batch, "liquidity"), [0, Liquidity::Taker as u8]);
}

#[test]
fn refused_orders_are_logged() {
    let order = (BID, 101, 4, TimeInForce::PostOnly);
    let (seen, summary, batch) = probe(&moving_market(), order, (0, 0), TieBreak::MarketFirst);
    assert_eq!((summary.reject_count, summary.fill_count), (1, 0));
    assert_eq!(u8s(&batch, "kind"), [EventKind::Rejected as u8]);
    assert_eq!(u8s(&batch, "reject_reason"), [7]);
    assert!(seen.contains(&("reject", 200, Some(Price(101)), 0)));
}

fn config(seed: u64) -> SyntheticConfig {
    SyntheticConfig {
        seed,
        spread_ticks: 6,
        target_resting: 300,
        count: 40_000,
        ..SyntheticConfig::default()
    }
}

fn make_market<F: LatencyModel, O: LatencyModel>(
    feed: F,
    orders: O,
    seed: u64,
) -> (BacktestSummary, RecordBatch) {
    let source = SyntheticFeed::new(config(1)).unwrap();
    let params = MarketMakerParams {
        half_spread_ticks: 1,
        post_only: false,
        ..MarketMakerParams::default()
    };
    let strategy = FixedSpreadMarketMaker::new(params).unwrap();
    let sim = SimConfig {
        seed,
        ..SimConfig::default()
    };
    let mut engine = SimEngine::new(source, strategy, feed, orders, &sim).unwrap();
    engine.run().unwrap();
    let summary = engine.summary();
    let batch = engine.into_batch(&TapeMeta::default()).unwrap();
    (summary, batch.as_ref().clone())
}

#[test]
fn runs_are_determined_by_the_seed() {
    let log_normal = LogNormalLatency {
        mu: 7.0,
        sigma: 1.0,
        min_ns: 100,
        max_ns: 100_000,
    };
    let empirical = || EmpiricalLatency {
        samples_ns: Box::new([300, 900, 5_000]),
    };
    let first = make_market(log_normal, empirical(), 1);
    assert!(first.0.fill_count > 100, "{:?}", first.0);
    assert_eq!(first, make_market(log_normal, empirical(), 1));
    assert_ne!(first.1, make_market(log_normal, empirical(), 2).1);
}

/// The engine bypasses the feed queue for `FixedLatency(0)`. A model that also
/// draws nothing but zeros, without saying so, must give the same run.
#[test]
fn zero_latency_shortcut_changes_nothing() {
    let zeros = EmpiricalLatency {
        samples_ns: Box::new([0]),
    };
    assert!(!zeros.is_zero());
    let direct = make_market(FixedLatency(0), FixedLatency(500), 0);
    assert_eq!(direct, make_market(zeros.clone(), FixedLatency(500), 0));
    let direct = make_market(FixedLatency(0), FixedLatency(0), 0);
    assert_eq!(direct, make_market(zeros.clone(), zeros, 0));
}

/// The same orders come to the same, whichever way they reach the engine.
#[test]
fn synthetic_orders_behave_the_same_from_every_source() {
    fn run(source: impl MarketSource) -> (BacktestSummary, RecordBatch, [Option<Price>; 2], usize) {
        assert_eq!(source.flow(), TapeFlow::Orders);
        let params = MarketMakerParams {
            post_only: false,
            ..MarketMakerParams::default()
        };
        let maker = FixedSpreadMarketMaker::new(params).unwrap();
        let latency = FixedLatency(300);
        let mut engine =
            SimEngine::new(source, maker, latency, latency, &SimConfig::default()).unwrap();
        engine.run().unwrap();
        let (summary, book) = (engine.summary(), engine.book());
        let (best, resting) = ([book.best_bid(), book.best_ask()], book.order_count());
        let batch = engine.into_batch(&TapeMeta::default()).unwrap();
        (summary, batch.as_ref().clone(), best, resting)
    }
    let feed = || SyntheticFeed::new(config(3)).unwrap();
    let mut writer =
        TapeWriter::new(std::io::Cursor::new(Vec::new()), TapeMeta::default()).unwrap();
    for record in feed() {
        writer.write_record(&record).unwrap();
    }
    let bytes = writer.finish().unwrap().into_inner();

    let direct = run(feed());
    assert!(direct.0.fill_count > 100 && direct.0.rejected_commands == 0);
    assert!(direct.2[0] < direct.2[1], "matching leaves no crossed book");
    assert_eq!(run(TapeView::from_bytes(&bytes).unwrap().iter()), direct);
    let events = feed().map(|record| record.event().unwrap());
    assert_eq!(run(Events::orders(events)), direct);

    // Declaring them to be reports is a different matter.
    let events = feed().map(|record| record.event().unwrap());
    assert_eq!(Events::venue_deltas(events).flow(), TapeFlow::VenueDeltas);
}

/// The log alone must reproduce position and cash, and time never runs back.
#[test]
fn log_is_consistent() {
    let (summary, batch) = make_market(FixedLatency(700), FixedLatency(1_100), 0);
    let column = |name: &str| i64s(&batch, name);
    let (times, sent) = (column("timestamp_ns"), column("submitted_ns"));
    assert!(times.windows(2).all(|w| w[0] <= w[1]));
    let (kinds, sides) = (u8s(&batch, "kind"), u8s(&batch, "side"));
    let prices = column("price");
    let qty = batch.column_by_name("qty").unwrap();
    let qty = qty
        .as_primitive::<arrow_array::types::UInt64Type>()
        .values();
    let (mut position, mut cash) = (0, 0);
    for row in 0..batch.num_rows() {
        assert!(times[row] >= sent[row] + 1_100);
        if kinds[row] == EventKind::Fill as u8 {
            let signed = qty[row] as i64 * if sides[row] == 0 { 1 } else { -1 };
            position += signed;
            cash -= signed * prices[row];
        }
        assert_eq!(column_at(&batch, "position", row), position);
        assert_eq!(column_at(&batch, "cash_ticks", row), cash);
    }
    assert_eq!(summary.final_position, position);
    assert_eq!(summary.final_cash_ticks, cash);
    // The feed itself never sees the strategy: nothing it does is refused.
    assert_eq!(summary.rejected_commands, 0);
}

fn column_at(batch: &RecordBatch, name: &str, row: usize) -> i64 {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Int64Type>().value(row)
}

#[test]
fn invalid_records_stop_the_run_with_their_index() {
    let mut writer =
        TapeWriter::new(std::io::Cursor::new(Vec::new()), TapeMeta::default()).unwrap();
    writer.write_event(add(1, 1, BID, 5, 5)).unwrap();
    let mut bad = LobRecord::default();
    bad.kind = 9;
    writer.write_record(&bad).unwrap();
    let bytes = writer.finish().unwrap().into_inner();
    let tape = TapeView::from_bytes(&bytes).unwrap();
    let is_expected = |error| {
        matches!(
            error,
            SimError::Tape {
                index: 1,
                error: TapeError::InvalidKind(9)
            }
        )
    };
    let zero = FixedLatency(0);
    let backtest = run_backtest(tape, NoOpStrategy, zero, zero, &BacktestConfig::default());
    assert!(is_expected(backtest.unwrap_err()));
    assert!(is_expected(
        replay_tape(tape, &ReplayConfig::default()).unwrap_err()
    ));
    assert!(is_expected(
        extract_features(tape, &FeatureConfig::default()).unwrap_err()
    ));
}

#[test]
fn replay_lists_trades_and_trade_marks() {
    let mut writer =
        TapeWriter::new(std::io::Cursor::new(Vec::new()), TapeMeta::default()).unwrap();
    let mark = TradeMark {
        timestamp: Timestamp(3),
        order_id: OrderId(1),
        maker_side: BID,
        price: Price(100),
        qty: Qty(2),
        printable: true,
    };
    for event in [
        add(1, 1, BID, 100, 5),
        add(2, 2, ASK, 100, 1),
        TapeEvent::TradeMark(mark),
        add(4, 1, BID, 100, 5), // Duplicate id.
    ] {
        writer.write_event(event).unwrap();
    }
    let bytes = writer.finish().unwrap().into_inner();
    let tape = TapeView::from_bytes(&bytes).unwrap();
    let report = replay_tape(tape, &ReplayConfig::default()).unwrap();
    assert_eq!((report.event_count, report.rejected_commands), (4, 1));
    assert_eq!((report.fill_count, report.resting_orders), (2, 1));
    assert_eq!(i64s(&report.batch, "timestamp_ns"), [2, 3]);
    assert_eq!(u8s(&report.batch, "aggressor_side"), [1, 1]);
    assert_eq!(
        report
            .batch
            .column_by_name("taker_order_id")
            .unwrap()
            .null_count(),
        1
    );
    assert_eq!(report.best_bid, Some(Price(100)));
}
