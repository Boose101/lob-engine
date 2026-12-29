//! Replay of what a venue reported: nothing is matched, so locked and crossed
//! books neither trade nor lose orders.

mod common;

use std::collections::BTreeMap;
use std::io::Cursor;
use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type, UInt8Type};
use arrow_array::{Array, RecordBatch};
use common::{execution, venue_reports};
use lob_core::*;
use lob_feed::tape::FLAG_VENUE_DELTAS;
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

fn cancel(ts: u64, id: u64) -> TapeEvent {
    let order_id = OrderId(id);
    at(ts, Command::Cancel { order_id })
}

/// The replacement of an order: to be followed by the new one.
fn replaced(ts: u64, id: u64) -> TapeEvent {
    TapeEvent::Replaced {
        timestamp: Timestamp(ts),
        order_id: OrderId(id),
    }
}

fn modify(ts: u64, id: u64, price: i64, qty: u64) -> TapeEvent {
    at(
        ts,
        Command::Modify {
            order_id: OrderId(id),
            new_price: Price(price),
            new_qty: Qty(qty),
            timestamp: Timestamp(ts),
        },
    )
}

fn mark(ts: u64, id: u64, maker_side: Side, price: i64, qty: u64) -> TapeEvent {
    let mark = execution(Timestamp(ts), OrderId(id), maker_side, Price(price), qty);
    TapeEvent::TradeMark(mark)
}

fn tape(events: &[TapeEvent], flags: u16) -> Vec<u8> {
    let meta = TapeMeta {
        flags,
        ..TapeMeta::default()
    };
    let mut writer = TapeWriter::new(Cursor::new(Vec::new()), meta).unwrap();
    for &event in events {
        writer.write_event(event).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn venue_tape(events: &[TapeEvent]) -> Vec<u8> {
    tape(events, FLAG_VENUE_DELTAS)
}

fn replay(bytes: &[u8]) -> ReplayReport {
    replay_tape(
        TapeView::from_bytes(bytes).unwrap(),
        &ReplayConfig::default(),
    )
    .unwrap()
}

fn features(bytes: &[u8], config: &FeatureConfig) -> FeatureReport {
    extract_features(TapeView::from_bytes(bytes).unwrap(), config).unwrap()
}

fn i64s(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Int64Type>().iter().collect()
}

fn u64s(batch: &RecordBatch, name: &str) -> Vec<u64> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<UInt64Type>().values().to_vec()
}

fn u8s(batch: &RecordBatch, name: &str) -> Vec<u8> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<UInt8Type>().values().to_vec()
}

/// A bid above the resting ask, which is then deleted.
fn crossed() -> [TapeEvent; 4] {
    [
        add(10, 1, ASK, 100, 5),
        add(20, 2, BID, 101, 8),
        add(30, 3, ASK, 105, 4),
        cancel(40, 1),
    ]
}

#[test]
fn a_crossed_sequence_replays_as_reported() {
    let report = replay(&venue_tape(&crossed()));
    assert_eq!((report.fill_count, report.rejected_commands), (0, 0));
    assert_eq!(report.batch.num_rows(), 0);
    assert_eq!(report.resting_orders, 2);
    let best = (report.best_bid, report.best_ask);
    assert_eq!(best, (Some(Price(101)), Some(Price(105))));

    // The same commands as orders trade, and the cancel comes too late. This is
    // what must not happen to a venue's reports.
    let report = replay(&tape(&crossed(), 0));
    assert_eq!((report.fill_count, report.rejected_commands), (1, 1));
}

#[test]
fn a_locked_book_stays_locked() {
    let events = [add(1, 1, BID, 100, 5), add(2, 2, ASK, 100, 7)];
    let report = replay(&venue_tape(&events));
    assert_eq!((report.fill_count, report.rejected_commands), (0, 0));
    assert_eq!(report.resting_orders, 2);
    assert_eq!(report.best_bid, report.best_ask);
}

#[test]
fn executions_come_from_trade_marks_only() {
    // An auction: the book is crossed, then both sides are executed at 101.
    let events = [
        add(1, 1, ASK, 100, 5),
        add(2, 2, BID, 102, 8),
        mark(3, 1, ASK, 101, 5),
        cancel(3, 1),
        mark(3, 2, BID, 101, 5),
        modify(3, 2, 102, 3),
        add(4, 3, ASK, 103, 1),
    ];
    let report = replay(&venue_tape(&events));
    assert_eq!((report.fill_count, report.rejected_commands), (2, 0));
    assert_eq!(u64s(&report.batch, "maker_order_id"), [1, 2]);
    assert_eq!(i64s(&report.batch, "price"), [Some(101); 2]);
    assert_eq!(u64s(&report.batch, "qty"), [5, 5]);
    let takers = report.batch.column_by_name("taker_order_id").unwrap();
    assert_eq!(takers.null_count(), 2);
    assert_eq!(report.resting_orders, 2);
}

/// Length-prefixed ITCH messages of one security.
fn itch(messages: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, (msg_type, fields)) in messages.iter().enumerate() {
        out.extend((11 + fields.len() as u16).to_be_bytes());
        out.push(*msg_type);
        out.extend([0, 7, 0, 0]);
        out.extend(&(10 * (i as u64 + 1)).to_be_bytes()[2..]);
        out.extend(fields);
    }
    out
}

fn itch_add(id: u64, side: u8, shares: u32, price: u32) -> (u8, Vec<u8>) {
    let (id, shares, price) = (id.to_be_bytes(), shares.to_be_bytes(), price.to_be_bytes());
    let fields: [&[u8]; 5] = [&id, &[side], &shares, b"ACME    ", &price];
    (b'A', fields.concat())
}

fn itch_replace(old: u64, new: u64, shares: u32, price: u32) -> (u8, Vec<u8>) {
    let (old, new) = (old.to_be_bytes(), new.to_be_bytes());
    let (shares, price) = (shares.to_be_bytes(), price.to_be_bytes());
    (b'U', [&old[..], &new, &shares, &price].concat())
}

#[test]
fn itch_replaces_across_a_crossed_state() {
    let session = itch(&[
        itch_add(1, b'B', 10, 99),
        itch_add(2, b'S', 10, 101),
        itch_replace(1, 3, 10, 102), // Crosses.
        itch_replace(2, 4, 10, 102), // Locks.
        itch_replace(3, 5, 20, 103), // Crosses again.
        itch_replace(5, 6, 20, 100), // Back to normal.
        (b'D', 4u64.to_be_bytes().to_vec()),
    ]);
    let mut out = Cursor::new(Vec::new());
    let stats = convert_itch_to_tape(&session, &ItchConfig::default(), &mut out).unwrap();
    assert_eq!((stats.commands, stats.unknown_order_ref), (11, 0));
    let bytes = out.into_inner();
    let view = TapeView::from_bytes(&bytes).unwrap();
    assert_eq!(view.flow(), TapeFlow::VenueDeltas);

    let report = replay(&bytes);
    assert_eq!((report.fill_count, report.rejected_commands), (0, 0));
    assert_eq!((report.resting_orders, report.best_ask), (1, None));
    assert_eq!(report.best_bid, Some(Price(100)));

    let batch = features(&bytes, &FeatureConfig::default()).batch;
    let spreads = i64s(&batch, "spread_ticks");
    // One row per message: a replaced order never leaves a gap behind.
    let expected = [None, Some(2), Some(-1), Some(0), Some(-1), Some(2), None];
    assert_eq!(spreads, expected);
}

#[test]
fn features_of_a_crossed_book() {
    let report = features(&venue_tape(&crossed()), &FeatureConfig::default());
    assert_eq!((report.event_count, report.rejected_commands), (4, 0));
    let batch = &report.batch;
    let time = [10, 20, 30, 40].map(Some);
    assert_eq!(i64s(batch, "timestamp_ns"), time);
    let bid = [None, Some(101), Some(101), Some(101)];
    assert_eq!(i64s(batch, "bid_px"), bid);
    assert_eq!(u64s(batch, "bid_qty"), [0, 8, 8, 8]);
    assert_eq!(i64s(batch, "ask_px"), [100, 100, 100, 105].map(Some));
    assert_eq!(u64s(batch, "ask_qty"), [5, 5, 5, 4]);
    let spread = [None, Some(-1), Some(-1), Some(4)];
    assert_eq!(i64s(batch, "spread_ticks"), spread);
}

/// What the strategy saw: time, best bid, best ask.
type Seen = (u64, Option<Price>, Option<Price>);

/// Sends the given orders at the first update and takes notes of the book.
struct Probe {
    orders: Vec<(Side, i64, u64, TimeInForce)>,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Strategy for Probe {
    fn on_book_update(&mut self, ctx: &SimContext<'_>, actions: &mut ActionBuffer) {
        let entry = (ctx.timestamp, ctx.book.best_bid(), ctx.book.best_ask());
        self.seen.lock().unwrap().push(entry);
        for (side, price, qty, tif) in self.orders.drain(..) {
            actions.submit(side, Price(price), Qty(qty), tif);
        }
    }
}

fn backtest(
    events: &[TapeEvent],
    orders: &[(Side, i64, u64, TimeInForce)],
    feed_latency: u64,
) -> (BacktestReport, Vec<Seen>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let strategy = Probe {
        orders: orders.to_vec(),
        seen: Arc::clone(&seen),
    };
    let bytes = venue_tape(events);
    let report = run_backtest(
        TapeView::from_bytes(&bytes).unwrap(),
        strategy,
        FixedLatency(feed_latency),
        FixedLatency(0),
        &BacktestConfig::default(),
    );
    let seen = seen.lock().unwrap().clone();
    (report.unwrap(), seen)
}

#[test]
fn both_books_of_a_backtest_follow_a_crossed_tape() {
    let mut events = crossed().to_vec();
    events.push(add(100, 4, BID, 50, 1));
    let price = |price| Some(Price(price));
    for latency in [0, 5] {
        let (report, seen) = backtest(&events, &[], latency);
        let summary = report.summary;
        assert_eq!((summary.event_count, summary.rejected_commands), (5, 0));
        assert_eq!((summary.fill_count, report.batch.num_rows()), (0, 0));
        // The delayed book is crossed in the same way, only later.
        let expected = [
            (10 + latency, None, price(100)),
            (20 + latency, price(101), price(100)),
            (30 + latency, price(101), price(100)),
            (40 + latency, price(101), price(105)),
        ];
        assert_eq!(seen[..4], expected);
    }
}

#[test]
fn a_crossed_book_fills_no_resting_strategy_order_until_it_is_over() {
    let events = [
        add(10, 1, BID, 101, 5),
        add(20, 2, ASK, 100, 5), // Reaches our bid, but not even order 1 trades.
        add(30, 3, ASK, 104, 5),
        cancel(40, 1), // Now somebody would trade at 100, and that is us.
        add(50, 4, BID, 90, 5),
    ];
    let order = (BID, 100, 3, TimeInForce::PostOnly);
    let (report, _) = backtest(&events, &[order], 0);
    let batch = &report.batch;
    let kinds = [EventKind::Accepted as u8, EventKind::Fill as u8];
    assert_eq!(u8s(batch, "kind"), kinds);
    assert_eq!(i64s(batch, "timestamp_ns"), [Some(10), Some(40)]);
    assert_eq!(i64s(batch, "price"), [Some(100); 2]);
    assert_eq!(report.summary.rejected_commands, 0);
}

#[test]
fn reported_executions_fill_strategy_orders_once() {
    let events = [
        add(10, 1, BID, 100, 10),
        add(20, 2, BID, 100, 10), // Behind us.
        mark(30, 1, BID, 100, 10),
        cancel(30, 1),
        mark(40, 2, BID, 100, 4), // 4 of our 6.
        modify(40, 2, 100, 6),
        cancel(50, 2), // Not a trade.
    ];
    let order = (BID, 100, 6, TimeInForce::PostOnly);
    let (report, _) = backtest(&events, &[order], 0);
    assert_eq!(report.summary.fill_count, 1);
    assert_eq!(report.summary.final_position, 4);
    assert_eq!(report.summary.rejected_commands, 0);
}

#[test]
fn incoming_strategy_orders_are_matched() {
    let order = (BID, 100, 3, TimeInForce::Ioc);
    let (report, _) = backtest(&crossed(), &[order], 0);
    assert_eq!(report.summary.fill_count, 1);
    // What it took was only marked: the historical cancel still succeeds.
    assert_eq!(report.summary.rejected_commands, 0);
}

/// Sends one order at a given time, at once if the book changes then.
struct SendAt {
    time: u64,
    order: Option<(Side, i64, u64, TimeInForce)>,
}

impl Strategy for SendAt {
    fn on_book_update(&mut self, ctx: &SimContext<'_>, actions: &mut ActionBuffer) {
        if ctx.timestamp == self.time {
            if let Some((side, price, qty, tif)) = self.order.take() {
                actions.submit(side, Price(price), Qty(qty), tif);
            }
        }
    }
}

/// A line of the log: time, kind, price, quantity.
type Logged = (i64, u8, i64, u64);

/// Backtests a single order. Returns its log, and
/// the reasons of refusals.
fn send_at(
    events: &[TapeEvent],
    time: u64,
    order: (Side, i64, u64, TimeInForce),
) -> (Vec<Logged>, Vec<u8>) {
    let bytes = venue_tape(events);
    let order = Some(order);
    let report = run_backtest(
        TapeView::from_bytes(&bytes).unwrap(),
        SendAt { time, order },
        FixedLatency(0),
        FixedLatency(0),
        &BacktestConfig::default(),
    )
    .unwrap();
    assert_eq!(report.summary.rejected_commands, 0);
    assert_eq!(report.flow, TapeFlow::VenueDeltas);
    let batch = &report.batch;
    let (times, prices) = (i64s(batch, "timestamp_ns"), i64s(batch, "price"));
    let (kinds, quantities) = (u8s(batch, "kind"), u64s(batch, "qty"));
    let rows = (0..batch.num_rows())
        .map(|i| {
            (
                times[i].unwrap(),
                kinds[i],
                prices[i].unwrap(),
                quantities[i],
            )
        })
        .collect();
    (rows, u8s(batch, "reject_reason"))
}

const ACCEPTED: u8 = EventKind::Accepted as u8;
const FILL: u8 = EventKind::Fill as u8;
const CANCELED: u8 = EventKind::Canceled as u8;
const REJECTED: u8 = EventKind::Rejected as u8;

#[test]
fn arriving_strategy_orders_take_nothing_from_a_locked_or_crossed_book() {
    for bid in [101, 100] {
        // Locked or crossed at t=20 and 30, normal from 40 on with an ask of 105.
        let mut events = crossed();
        events[1] = add(20, 2, BID, bid, 8);
        for time in [20, 30] {
            let send = |tif| send_at(&events, time, (BID, 103, 3, tif));
            let t = time as i64;
            let ioc = [(t, ACCEPTED, 103, 3), (t, CANCELED, 103, 3)];
            assert_eq!(send(TimeInForce::Ioc).0, ioc);
            // 8: insufficient liquidity.
            let fok = (vec![(t, REJECTED, 103, 3)], vec![8]);
            assert_eq!(send(TimeInForce::Fok), fok);
            // They rest. When the ask of 100 leaves, no ask within 103 is left.
            for tif in [TimeInForce::Gtc, TimeInForce::PostOnly] {
                assert_eq!(send(tif).0, [(t, ACCEPTED, 103, 3)]);
            }
            // A limit that reaches the ask still there afterwards.
            let order = (BID, 106, 3, TimeInForce::Gtc);
            let filled = [(t, ACCEPTED, 106, 3), (40, FILL, 106, 3)];
            assert_eq!(send_at(&events, time, order).0, filled);
            // The other side.
            let order = (ASK, 99, 3, TimeInForce::Ioc);
            let missed = [(t, ACCEPTED, 99, 3), (t, CANCELED, 99, 3)];
            assert_eq!(send_at(&events, time, order).0, missed);
        }
        // Back to normal.
        let order = (BID, 105, 3, TimeInForce::Ioc);
        let taken = [(40, ACCEPTED, 105, 3), (40, FILL, 105, 3)];
        assert_eq!(send_at(&events, 40, order).0, taken);
    }
}

#[test]
fn a_replacement_that_keeps_the_book_crossed_fills_nothing() {
    let with = |leave: TapeEvent| {
        [
            add(10, 1, BID, 101, 5),
            add(20, 2, ASK, 100, 5), // Crosses, and reaches our bid at 100.
            leave,
            add(30, 3, BID, 101, 7), // Still crossed.
            cancel(40, 3),           // Now it is our turn.
        ]
    };
    let order = (BID, 100, 3, TimeInForce::PostOnly);
    let filled_at = |events: &[TapeEvent]| {
        let (report, seen) = backtest(events, &[order], 0);
        assert_eq!(report.summary.rejected_commands, 0);
        assert_eq!(report.summary.event_count, 5);
        assert_eq!(report.summary.fill_count, 1);
        let times: Vec<_> = seen.iter().map(|entry| entry.0).collect();
        (i64s(&report.batch, "timestamp_ns")[1], times)
    };
    assert_eq!(
        filled_at(&with(replaced(30, 1))),
        (Some(40), vec![10, 20, 30, 40])
    );
    // A cancel that is only followed by an unrelated add is an event of its own.
    assert_eq!(
        filled_at(&with(cancel(30, 1))),
        (Some(30), vec![10, 20, 30, 30, 40])
    );
}

#[test]
fn a_replacement_is_one_update_for_everybody() {
    let events = [
        add(10, 1, BID, 100, 10),
        add(20, 2, ASK, 103, 4),
        replaced(30, 1),
        add(30, 3, BID, 101, 6),
        replaced(40, 3), // The same id again.
        add(40, 3, BID, 102, 6),
    ];
    let bytes = venue_tape(&events);
    let report = replay(&bytes);
    assert_eq!((report.event_count, report.rejected_commands), (6, 0));
    assert_eq!((report.resting_orders, report.fill_count), (2, 0));

    let report = features(&bytes, &FeatureConfig::default());
    assert_eq!(report.event_count, 6);
    let times = [10, 20, 30, 40].map(Some);
    assert_eq!(i64s(&report.batch, "timestamp_ns"), times);
    let bids = [100, 100, 101, 102].map(Some);
    assert_eq!(i64s(&report.batch, "bid_px"), bids);

    let price = |price| Some(Price(price));
    for latency in [0, 5] {
        let mut longer = events.to_vec();
        longer.push(add(100, 9, BID, 1, 1));
        let (report, seen) = backtest(&longer, &[], latency);
        assert_eq!(report.summary.event_count, 7);
        let expected = [
            (10 + latency, price(100), None),
            (20 + latency, price(100), price(103)),
            (30 + latency, price(101), price(103)),
            (40 + latency, price(102), price(103)),
        ];
        assert_eq!(seen[..4], expected);
    }
}

#[test]
fn a_refused_replacement_changes_nothing() {
    for new in [
        add(30, 2, BID, 99, 1),  // The id is taken.
        add(30, 3, ASK, 105, 1), // A replacement does not change sides.
        add(30, 3, BID, 99, 0),
    ] {
        let events = [
            add(10, 1, BID, 100, 5),
            add(20, 2, BID, 98, 5),
            replaced(30, 1),
            new,
        ];
        let report = replay(&venue_tape(&events));
        assert_eq!((report.event_count, report.rejected_commands), (4, 2));
        assert_eq!((report.resting_orders, report.best_ask), (2, None));
        assert_eq!(report.best_bid, Some(Price(100)));
    }
}

#[test]
fn a_replacement_needs_its_other_half() {
    let first = add(10, 1, BID, 100, 5);
    for rest in [
        vec![],
        vec![add(31, 2, BID, 100, 5)], // Later.
        vec![cancel(30, 1)],
        vec![replaced(30, 1), add(30, 2, BID, 100, 5)],
    ] {
        let mut events = vec![first, replaced(30, 1)];
        events.extend(rest);
        let bytes = venue_tape(&events);
        let view = TapeView::from_bytes(&bytes).unwrap();
        let unpaired = |error| {
            let expected = TapeError::UnpairedReplacement;
            matches!(error, SimError::Tape { index: 1, error }
                if error.to_string() == expected.to_string())
        };
        assert!(unpaired(
            replay_tape(view, &ReplayConfig::default()).unwrap_err()
        ));
        assert!(unpaired(
            extract_features(view, &FeatureConfig::default()).unwrap_err()
        ));
        let none = FixedLatency(0);
        let config = BacktestConfig::default();
        let result = run_backtest(view, NoOpStrategy, none, none, &config);
        assert!(unpaired(result.unwrap_err()));
        // Orders are matched one by one, so the mark means nothing there.
        assert_eq!(replay(&tape(&events, 0)).event_count, events.len() as u64);
    }
}

#[test]
fn executed_shares_cannot_be_taken_between_the_mark_and_the_reduction() {
    /// Sells what it has just bought.
    struct Flip {
        quoted: bool,
        tif: TimeInForce,
    }
    impl Strategy for Flip {
        fn on_book_update(&mut self, _: &SimContext<'_>, actions: &mut ActionBuffer) {
            if !std::mem::replace(&mut self.quoted, true) {
                actions.submit(BID, Price(100), Qty(4), TimeInForce::PostOnly);
            }
        }
        fn on_fill(&mut self, fill: &FillEvent, _: &SimContext<'_>, actions: &mut ActionBuffer) {
            if fill.side == BID {
                actions.submit(ASK, Price(100), Qty(4), self.tif);
            }
        }
    }
    let run = |open: u64, tie_break, tif| {
        let left = open - 10;
        let events = [
            add(10, 1, ASK, 110, 1),
            add(20, 2, BID, 100, open), // Behind our bid.
            mark(30, 2, BID, 100, 10),
            if left == 0 {
                cancel(30, 2)
            } else {
                modify(30, 2, 100, left)
            },
            add(40, 3, BID, 90, 1),
        ];
        let source = Events::venue_deltas(events);
        let strategy = Flip { quoted: false, tif };
        let config = SimConfig {
            tie_break,
            ..SimConfig::default()
        };
        let none = FixedLatency(0);
        let mut engine = SimEngine::new(source, strategy, none, none, &config).unwrap();
        engine.run().unwrap();
        assert_eq!(engine.summary().rejected_commands, 0);
        (engine.summary().fill_count, engine.summary().final_position)
    };
    for tie_break in [TieBreak::MarketFirst, TieBreak::StrategyFirst] {
        for tif in [TimeInForce::Ioc, TimeInForce::Fok, TimeInForce::Gtc] {
            // All 10 shares were executed: nobody is left to sell to.
            assert_eq!(run(10, tie_break, tif), (1, 4), "{tie_break:?} {tif:?}");
            // 5 more were not.
            assert_eq!(run(15, tie_break, tif), (2, 0), "{tie_break:?} {tif:?}");
        }
    }
}

/// Matching order flow, and recording what a venue would have reported about
/// it, must come to the same executions and the same books.
#[test]
fn reports_about_order_flow_replay_like_the_order_flow() {
    for seed in 0..4 {
        let config = SyntheticConfig {
            seed,
            target_resting: 200,
            count: 20_000,
            ..SyntheticConfig::default()
        };
        let feed = SyntheticFeed::new(config).unwrap();
        let orders: Vec<_> = feed.map(|record| record.event().unwrap()).collect();
        let mut reports = Vec::new();
        venue_reports(orders.iter().copied(), Price(98_000), |e| reports.push(e));
        let replacements = |e: &&TapeEvent| matches!(e, TapeEvent::Replaced { .. });
        assert!(reports.iter().filter(replacements).count() > 100);
        let (orders, reports) = (tape(&orders, 0), venue_tape(&reports));

        let (matched, recorded) = (replay(&orders), replay(&reports));
        assert_eq!(recorded.rejected_commands, 0);
        assert!(matched.fill_count > 500);
        for column in [
            "timestamp_ns",
            "maker_order_id",
            "price",
            "qty",
            "aggressor_side",
        ] {
            let of = |report: &ReplayReport| report.batch.column_by_name(column).unwrap().clone();
            assert_eq!(&of(&matched), &of(&recorded), "{column}");
        }
        assert_eq!(matched.resting_orders, recorded.resting_orders);
        assert_eq!(matched.best_bid, recorded.best_bid);
        assert_eq!(matched.best_ask, recorded.best_ask);

        // The number of events differs, but not the book at any time. (The order
        // flow imbalance does depend on the steps in between.)
        let grid = FeatureConfig {
            sample_interval_ns: 10_000,
            ..FeatureConfig::default()
        };
        let (matched, recorded) = (features(&orders, &grid), features(&reports, &grid));
        assert_eq!(recorded.rejected_commands, 0);
        let rows = matched.batch.num_rows().min(recorded.batch.num_rows());
        assert!(rows > 100);
        for column in ["timestamp_ns", "bid_px", "bid_qty", "ask_px", "ask_qty"] {
            let of = |report: &FeatureReport| {
                let batch = report.batch.slice(0, rows);
                batch.column_by_name(column).unwrap().clone()
            };
            assert_eq!(&of(&matched), &of(&recorded), "{column}");
        }
    }
}

/// Random reports whose sides overlap, so that the book is crossed most of the
/// time, against a map of orders.
#[test]
fn random_crossed_tapes_lose_nothing() {
    let mut rng = SimRng::new(9);
    for _ in 0..50 {
        let mut live: BTreeMap<u64, (Side, i64, u64)> = BTreeMap::new();
        let (mut events, mut executions, mut crossed) = (Vec::new(), 0, 0);
        for step in 1..=1_000 {
            let some_live = live.keys().copied().nth(rng.below(20) as usize);
            match (rng.below(6), some_live) {
                (0, Some(id)) => {
                    live.remove(&id);
                    events.push(cancel(step, id));
                }
                (kind @ 1..=2, Some(id)) => {
                    let (side, price, qty) = live[&id];
                    let taken = 1 + rng.below(qty);
                    if kind == 1 {
                        executions += 1;
                        events.push(mark(step, id, side, price, taken));
                    }
                    if taken == qty {
                        live.remove(&id);
                        events.push(cancel(step, id));
                    } else {
                        live.insert(id, (side, price, qty - taken));
                        events.push(modify(step, id, price, qty - taken));
                    }
                }
                (3, Some(id)) => {
                    // Replaced under a new id.
                    let (side, ..) = live.remove(&id).unwrap();
                    let new = (side, 95 + rng.below(10) as i64, 1 + rng.below(20));
                    live.insert(step, new);
                    // Reported as one change or as two.
                    let marked = step % 2 == 0;
                    events.push(if marked { replaced } else { cancel }(step, id));
                    events.push(add(step, step, new.0, new.1, new.2));
                }
                _ => {
                    let side = if rng.below(2) == 0 { BID } else { ASK };
                    let new = (side, 95 + rng.below(10) as i64, 1 + rng.below(20));
                    live.insert(step, new);
                    events.push(add(step, step, new.0, new.1, new.2));
                }
            }
            let prices = |side| live.values().filter(move |o| o.0 == side).map(|o| o.1);
            let best = (prices(BID).max(), prices(ASK).min());
            crossed += u32::from(matches!(best, (Some(bid), Some(ask)) if bid > ask));
        }
        assert!(crossed > 500 && executions > 50);

        let bytes = venue_tape(&events);
        let report = replay(&bytes);
        assert_eq!(report.rejected_commands, 0);
        assert_eq!(report.fill_count, executions);
        assert_eq!(report.resting_orders, live.len() as u64);
        let prices = |side| live.values().filter(move |o| o.0 == side).map(|o| o.1);
        assert_eq!(report.best_bid.map(|p| p.0), prices(BID).max());
        assert_eq!(report.best_ask.map(|p| p.0), prices(ASK).min());
        let extracted = features(&bytes, &FeatureConfig::default());
        assert_eq!(extracted.rejected_commands, 0);
        for latency in [0, 3] {
            let maker = FixedSpreadMarketMaker::new(MarketMakerParams::default()).unwrap();
            let latency = FixedLatency(latency);
            let view = TapeView::from_bytes(&bytes).unwrap();
            let config = BacktestConfig::default();
            let report = run_backtest(view, maker, latency, latency, &config).unwrap();
            assert_eq!(report.summary.rejected_commands, 0);
        }
    }
}
