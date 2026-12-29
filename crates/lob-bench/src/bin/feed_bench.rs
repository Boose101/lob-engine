//! Throughput floors of the feed (RFC 0002 section 4).
//!
//! Converts a synthetic ITCH 5.0 session to a tape in memory, and replays a
//! memory-mapped synthetic tape into an `OrderBook`. The converted session, a tape
//! of venue deltas, is replayed as well, but there is no floor for that. Prints every run and the
//! median next to the RFC's floor. Exits with 1 if a floor is missed. The floors
//! are meant for a native release build:
//!
//! ```sh
//! RUSTFLAGS="-C target-cpu=native" cargo run --release -p lob-bench --bin feed_bench
//! ```

use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::io::Cursor;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use lob_bench::rng::XorShift;
use lob_bench::temp_tape::map_new_tape;
use lob_core::{CapacityPolicy, Command, Event, OrderBook, Price, LADDER_TICKS};
use lob_feed::{
    convert_itch_to_tape, Frames, ItchConfig, Symbol, SyntheticConfig, SyntheticFeed, TapeError,
    TapeEvent, TapeFlow, TapeIter, TapeMeta, TapeView,
};

const SEED: u64 = 0x5EED;
const RUNS: usize = 7;
/// Millions of ITCH messages per second.
const CONVERT_FLOOR: f64 = 10.0;
/// Millions of tape records per second.
const REPLAY_FLOOR: f64 = 8.0;

/// Order messages in the ITCH session, besides the session markers.
const ITCH_ORDER_MESSAGES: usize = 2_000_000;
/// Most orders live at once in the ITCH session. It hovers just below.
const ITCH_MAX_LIVE: usize = 10_000;
const TAPE_RECORDS: u64 = 5_000_000;

const LOCATE: u16 = 42;
const TICKER: [u8; 8] = *b"AAPL    ";
/// One cent, in ITCH price units of $0.0001.
const TICK: u32 = 100;
/// Bids rest below this price in ticks and asks above it, so none ever cross.
const MID_TICKS: i64 = 15_000;
const DEPTH_TICKS: i64 = 64;
/// 09:30 in nanoseconds since midnight.
const OPEN_NS: u64 = 34_200_000_000_000;
/// Every message type the session contains.
const TYPES: [u8; 9] = *b"SRAFECXDU";

fn main() -> Result<ExitCode, Box<dyn Error>> {
    print_machine()?;
    println!("median of {RUNS} runs, in millions per second");
    let convert = bench_convert()?;
    let replay = bench_replay()?;
    Ok(if convert && replay {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn print_machine() -> std::io::Result<()> {
    let cpuinfo = fs::read_to_string("/proc/cpuinfo")?;
    let model = cpuinfo
        .lines()
        .find(|line| line.starts_with("model name"))
        .and_then(|line| line.split_once(':'))
        .map_or("unknown", |(_, model)| model.trim());
    println!("cpu: {model}");
    println!("load: {}", fs::read_to_string("/proc/loadavg")?.trim());
    Ok(())
}

/// Calls `run`, which returns how much it processed and how long that took, and
/// returns whether the median throughput reaches `floor`, if there is one.
fn measure(name: &str, floor: Option<f64>, mut run: impl FnMut() -> (u64, Duration)) -> bool {
    let mut rates = [(); RUNS].map(|()| {
        let (count, elapsed) = run();
        count as f64 / elapsed.as_secs_f64() / 1e6
    });
    let runs = rates.map(|rate| format!("{rate:.2}")).join(" ");
    rates.sort_unstable_by(f64::total_cmp);
    let (worst, median, best) = (rates[0], rates[RUNS / 2], rates[RUNS - 1]);
    let passed = floor.is_none_or(|floor| median >= floor);
    let verdict = match floor {
        Some(floor) if passed => format!(" >= {floor} PASS"),
        Some(floor) => format!(" >= {floor} FAIL"),
        None => String::new(),
    };
    println!("{name}");
    println!("  runs: {runs}");
    println!("  worst {worst:.2}, best {best:.2}, median {median:.2}{verdict}");
    passed
}

/// ITCH messages in memory to a tape in memory.
fn bench_convert() -> Result<bool, Box<dyn Error>> {
    let session = Session::generate();
    let itch = session.bytes.as_slice();
    let mut counts = [0u64; TYPES.len()];
    for payload in Frames::new(itch) {
        let msg_type = payload?[0];
        let at = TYPES.iter().position(|&t| t == msg_type);
        counts[at.expect("only these types are generated")] += 1;
    }
    let messages: u64 = counts.iter().sum();
    print!("\nITCH session: {messages} messages, {} bytes;", itch.len());
    for (msg_type, count) in TYPES.iter().zip(counts) {
        assert!(count > 0, "a message type is missing");
        print!(" {}={count}", char::from(*msg_type));
    }
    println!();

    let config = ItchConfig {
        symbol: Some(Symbol(TICKER)),
        tick_divisor: TICK,
        ..ItchConfig::default()
    };
    // An untimed run sizes the sink and touches its pages. The timed ones
    // overwrite it, so they measure neither. The normalizer is created by the
    // conversion itself, so growing its order table is part of the result.
    let mut sink = Vec::new();
    let stats = convert_itch_to_tape(itch, &config, Cursor::new(&mut sink))?;
    println!("{stats:?}");
    assert_eq!(stats.messages, messages);
    assert_eq!((stats.unknown_order_ref, stats.filtered), (0, 0));
    let records = stats.commands + stats.trade_marks + stats.system_events;
    check_converted(&sink, records, session.live.len())?;

    let passed = measure("ITCH -> .lob, in memory", Some(CONVERT_FLOOR), || {
        sink.clear();
        let start = Instant::now();
        let out = Cursor::new(&mut sink);
        let run = convert_itch_to_tape(black_box(itch), &config, out).expect("valid session");
        black_box(sink.as_slice());
        let elapsed = start.elapsed();
        assert_eq!(run, stats);
        (run.messages, elapsed)
    });
    check_converted(&sink, records, session.live.len())?;

    let view = TapeView::from_bytes(&sink)?;
    let mut events = Vec::with_capacity(16);
    measure("venue deltas -> OrderBook, in memory", None, || {
        let mut book = new_book(2 * ITCH_MAX_LIVE, Price(MID_TICKS));
        let start = Instant::now();
        let replay = replay(black_box(view).iter(), &mut book, &mut events);
        black_box(&book);
        let elapsed = start.elapsed();
        let replay = replay.expect("valid tape");
        assert_eq!((replay.records, replay.rejects), (records, 0));
        (replay.records, elapsed)
    });
    Ok(passed)
}

/// Checks that `tape` replays without rejects and leaves the orders that are
/// still live in the session.
fn check_converted(tape: &[u8], records: u64, live: usize) -> Result<(), TapeError> {
    let view = TapeView::from_bytes(tape)?;
    assert_eq!(view.len() as u64, records);
    let mut book = new_book(2 * ITCH_MAX_LIVE, Price(MID_TICKS));
    let replay = replay(view.iter(), &mut book, &mut Vec::new())?;
    assert_eq!((replay.records, replay.rejects), (records, 0));
    assert_eq!(book.order_count(), live);
    Ok(())
}

/// Memory-mapped tape to book.
fn bench_replay() -> Result<bool, Box<dyn Error>> {
    let config = SyntheticConfig {
        seed: SEED,
        count: TAPE_RECORDS,
        ..SyntheticConfig::default()
    };
    let meta = TapeMeta {
        seed: config.seed,
        ..TapeMeta::default()
    };
    let feed = SyntheticFeed::new(config)?;
    let reader = map_new_tape(meta, |writer| {
        for record in feed {
            writer.write_record(&record)?;
        }
        Ok(())
    })?;

    println!("\nsynthetic tape: {} records", reader.len());
    let mut events = Vec::with_capacity(1024);
    let mut last = None;
    let passed = measure("mmap .lob -> OrderBook", Some(REPLAY_FLOOR), || {
        // The tape starts from an empty book: replayed into a used one, its adds
        // would collide with the orders left over. So every run gets a new book,
        // allocated up front for more orders than the feed ever has resting.
        let mut book = new_book(2 * config.target_resting + 1, config.base_price);
        let start = Instant::now();
        let replay = replay(black_box(&reader).iter(), &mut book, &mut events);
        black_box(&book);
        let elapsed = start.elapsed();
        let replay = replay.expect("valid tape");
        assert_eq!(replay.records, TAPE_RECORDS);
        assert!(book.order_count() > 0);
        last = Some((replay, book.order_count()));
        (replay.records, elapsed)
    });
    let (replay, resting) = last.expect("there was a run");
    println!("  {replay:?}, {resting} orders resting at the end");
    assert_eq!(replay.rejects, 0, "the synthetic feed is never rejected");
    Ok(passed)
}

/// A book for `capacity` orders with its dense window centred on `centre`.
fn new_book(capacity: usize, centre: Price) -> OrderBook {
    let policy = CapacityPolicy::Growable {
        initial_capacity: capacity,
    };
    let window = Price(centre.0 - LADDER_TICKS as i64 / 2);
    OrderBook::with_base_price(policy, window).expect("valid capacity")
}

/// Totals of one replay.
#[derive(Debug, Clone, Copy, Default)]
struct Replay {
    records: u64,
    rejects: u64,
    /// Events emitted by the book.
    events: u64,
}

fn replay(
    tape: TapeIter<'_>,
    book: &mut OrderBook,
    events: &mut Vec<Event>,
) -> Result<Replay, TapeError> {
    let flow = tape.flow();
    let mut totals = Replay::default();
    let mut replaced = None;
    for event in tape {
        totals.records += 1;
        let event = event?;
        if let (TapeEvent::Replaced { order_id, .. }, TapeFlow::VenueDeltas) = (event, flow) {
            replaced = Some(order_id);
            continue;
        }
        let Some(command) = event.command() else {
            continue;
        };
        events.clear();
        let result = match (flow, replaced.take(), command) {
            (TapeFlow::Orders, ..) => book.process(command, events),
            (TapeFlow::VenueDeltas, Some(old), Command::Add(new)) => book
                .replace(old, new.order_id, new.price, new.qty, new.timestamp)
                .map(|_| ()),
            (TapeFlow::VenueDeltas, Some(_), _) => return Err(TapeError::UnpairedReplacement),
            (TapeFlow::VenueDeltas, None, _) => book.apply_delta(command, events),
        };
        totals.rejects += u64::from(result.is_err());
        totals.events += events.len() as u64;
    }
    Ok(totals)
}

#[derive(Clone, Copy)]
struct LiveOrder {
    order_ref: u64,
    side: u8,
    shares: u32,
}

/// Generator of a length-prefixed ITCH session about a single security. Every
/// message refers to an order that is live at that point.
struct Session {
    bytes: Vec<u8>,
    rng: XorShift,
    live: Vec<LiveOrder>,
    last_ref: u64,
    match_number: u64,
    clock: u64,
}

impl Session {
    fn generate() -> Self {
        let mut session = Self {
            // No message is longer than 40 bytes plus its prefix.
            bytes: Vec::with_capacity(42 * (ITCH_ORDER_MESSAGES + 8)),
            rng: XorShift::new(SEED),
            live: Vec::with_capacity(ITCH_MAX_LIVE),
            last_ref: 0,
            match_number: 0,
            clock: OPEN_NS,
        };
        session.directory();
        session.system(b'O');
        session.system(b'Q');
        for _ in 0..ITCH_ORDER_MESSAGES {
            session.order_message();
        }
        session.system(b'M');
        session.system(b'C');
        session
    }

    /// Appends a frame: length, the 11 bytes common to all types, `fields`.
    fn message(&mut self, msg_type: u8, locate: u16, fields: &[&[u8]]) {
        self.clock += 1 + self.rng.below(1_000);
        let len = 11 + fields.iter().map(|field| field.len()).sum::<usize>();
        self.bytes.extend((len as u16).to_be_bytes());
        self.bytes.push(msg_type);
        self.bytes.extend(locate.to_be_bytes());
        // Tracking number.
        self.bytes.extend([0; 2]);
        self.bytes.extend(&self.clock.to_be_bytes()[2..]);
        for field in fields {
            self.bytes.extend_from_slice(field);
        }
    }

    fn system(&mut self, code: u8) {
        self.message(b'S', 0, &[&[code]]);
    }

    fn directory(&mut self) {
        let round_lot = 100u32.to_be_bytes();
        let rest = b"NCZ PNN1N\0\0\0\0N";
        self.message(b'R', LOCATE, &[&TICKER, b"QN", &round_lot, rest]);
    }

    /// Mostly adds and deletes, as in a real session.
    fn order_message(&mut self) {
        let roll = self.rng.below(100);
        if self.live.len() < ITCH_MAX_LIVE / 2 {
            return self.add();
        }
        match roll {
            0..=43 if self.live.len() < ITCH_MAX_LIVE => self.add(),
            0..=77 => self.delete(),
            78..=87 => self.replace(),
            88..=93 => self.reduce(b'E'),
            94..=95 => self.reduce(b'C'),
            _ => self.reduce(b'X'),
        }
    }

    /// A price that cannot cross; more likely near the middle.
    fn price4(&mut self, side: u8) -> [u8; 4] {
        let depth = self.rng.between(1, DEPTH_TICKS);
        let depth = depth.min(self.rng.between(1, DEPTH_TICKS));
        let ticks = match side {
            b'B' => MID_TICKS - depth,
            _ => MID_TICKS + depth,
        };
        (ticks as u32 * TICK).to_be_bytes()
    }

    fn new_order(&mut self, side: u8) -> LiveOrder {
        self.last_ref += 1 + self.rng.below(8);
        LiveOrder {
            order_ref: self.last_ref,
            side,
            shares: self.rng.between(1, 500) as u32,
        }
    }

    /// `A`, or `F` for one order in ten.
    fn add(&mut self) {
        let side = self.rng.pick(b"BS");
        let order = self.new_order(side);
        let price4 = self.price4(side);
        let (order_ref, shares) = (order.order_ref.to_be_bytes(), order.shares.to_be_bytes());
        let fields: [&[u8]; 5] = [&order_ref, &[side], &shares, &TICKER, &price4];
        if self.rng.one_in(10) {
            let [a, b, c, d, e] = fields;
            self.message(b'F', LOCATE, &[a, b, c, d, e, b"GSCO"]);
        } else {
            self.message(b'A', LOCATE, &fields);
        }
        self.live.push(order);
    }

    fn random_live(&mut self) -> usize {
        self.rng.below(self.live.len() as u64) as usize
    }

    fn delete(&mut self) {
        let at = self.random_live();
        let order = self.live.swap_remove(at);
        self.message(b'D', LOCATE, &[&order.order_ref.to_be_bytes()]);
    }

    fn replace(&mut self) {
        let at = self.random_live();
        let old = self.live[at];
        let new = self.new_order(old.side);
        let price4 = self.price4(old.side);
        let refs = [old.order_ref, new.order_ref].map(u64::to_be_bytes);
        let shares = new.shares.to_be_bytes();
        self.message(b'U', LOCATE, &[&refs[0], &refs[1], &shares, &price4]);
        self.live[at] = new;
    }

    /// `E`, `C` or `X`: one in four takes all shares, the others leave some.
    fn reduce(&mut self, msg_type: u8) {
        let at = self.random_live();
        let LiveOrder {
            order_ref,
            side,
            shares: open,
        } = self.live[at];
        let shares = if open == 1 || self.rng.one_in(4) {
            self.live.swap_remove(at);
            open
        } else {
            let part = self.rng.between(1, i64::from(open) - 1) as u32;
            self.live[at].shares -= part;
            part
        };
        let (order_ref, shares) = (order_ref.to_be_bytes(), shares.to_be_bytes());
        if msg_type == b'X' {
            return self.message(b'X', LOCATE, &[&order_ref, &shares]);
        }
        self.match_number += 1;
        let match_number = self.match_number.to_be_bytes();
        if msg_type == b'E' {
            self.message(b'E', LOCATE, &[&order_ref, &shares, &match_number]);
        } else {
            let printable = self.rng.pick(b"YN");
            let price4 = self.price4(side);
            let fields: [&[u8]; 5] = [&order_ref, &shares, &match_number, &[printable], &price4];
            self.message(b'C', LOCATE, &fields);
        }
    }
}
