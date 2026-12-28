//! Pinned-core replay harness (RFC 0001 section 3.3).
//!
//! ```sh
//! RUSTFLAGS="-C target-cpu=native" cargo run --release -p lob-bench --bin replay_bench
//! ```
//!
//! Replays 1M synthetic near-touch L3 events through a single-threaded book and
//! through `producer -> lob_ring -> book` on two pinned cores:
//!
//! 1. **Unpaced**, for maximum throughput. The clock is read only at the start
//!    and at the end.
//! 2. **Paced** at 50% and 80% of that throughput, for latency. Event `i` is due
//!    at `start + i * interval`, and its latency runs from that instant until
//!    `OrderBook::process` has returned. If the pipeline stalls, the events that
//!    became due in the meantime are charged for the wait, so there is no
//!    coordinated omission.
//!
//! Latencies include reading the clock. Nothing is subtracted.

use std::hint::black_box;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use core_affinity::CoreId;
use hdrhistogram::Histogram;
use lob_bench::affinity::{core_pair, pin, CORES_VAR};
use lob_bench::latency_histogram;
use lob_bench::workload::{new_book, Workload, MAX_RESTING};
use lob_core::{CapacityPolicy, Command, Event, OrderBook};
use lob_ring::{channel, Consumer, Producer};

const SEED: u64 = 0x5EED;
const WARMUP: usize = 100_000;
const EVENTS: usize = 1_000_000;
/// Repetitions of every measurement.
const RUNS: usize = 7;
/// Room for several milliseconds of backlog, while still fitting in L2.
const RING_CAPACITY: usize = 16 * 1024;
/// Time between the end of the warmup and the first paced event.
const LEAD_IN: Duration = Duration::from_millis(1);
const LOADS: [f64; 2] = [0.5, 0.8];

/// Acceptance bar of RFC 0001 section 3.3.
struct Floors {
    ops_per_sec: f64,
    p50: u64,
    p99: u64,
    p999: u64,
}

const SINGLE_THREAD: Floors = Floors {
    ops_per_sec: 8e6,
    p50: 80,
    p99: 250,
    p999: 1_500,
};
const TWO_THREADS: Floors = Floors {
    ops_per_sec: 5e6,
    p50: 200,
    p99: 800,
    p999: 5_000,
};

fn main() {
    // A thread that dies would leave its peer spinning forever.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default_hook(info);
        std::process::exit(101);
    }));

    let cores = core_pair();
    let core_times = [cores.0, cores.1].map(core_time);
    let clock = Clock::calibrate();
    // This process slept in between, so whatever ran belongs to others.
    let background = [cores.0, cores.1].map(core_time);
    let background: Vec<String> = core_times
        .iter()
        .zip(&background)
        .map(|(before, after)| busy_percent(*before, *after))
        .collect();
    let parallelism = thread::available_parallelism().map_or(0, usize::from);
    println!(
        "cpu: {}, available parallelism {parallelism}",
        cpu_model().as_deref().unwrap_or("unknown model")
    );
    println!(
        "pinned cores: producer {}, book {} (override with {CORES_VAR}=a,b)",
        cores.0.id, cores.1.id
    );
    println!(
        "used by other processes: producer core {}, book core {}; anything but 0% ruins the tail",
        background[0], background[1]
    );
    println!(
        "clock: {:.3} ticks/ns, {:.1} ns per read (included in latencies)",
        clock.ticks_per_ns,
        clock.read_cost_ns()
    );

    let workload = Workload::generate(SEED, WARMUP, EVENTS);
    workload.tally.assert_covers_everything();
    println!(
        "workload: {EVENTS} events after {WARMUP} warmup, seed {SEED:#x}, peak resting {}\n  {:?}",
        workload.peak_resting, workload.tally
    );

    let replay = Replay {
        workload: &workload,
        clock: &clock,
        cores,
    };
    let mut all_passed = true;
    all_passed &= replay.report(
        "single-thread lob-core",
        Topology::SingleThread,
        &SINGLE_THREAD,
    );
    all_passed &= replay.report(
        "2-thread producer -> lob-ring -> OrderBook",
        Topology::TwoThreads,
        &TWO_THREADS,
    );
    println!(
        "\noverall: {}",
        if all_passed {
            "PASS, every RFC 0001 section 3.3 floor is met"
        } else {
            "FAIL, at least one RFC 0001 section 3.3 floor is missed"
        }
    );
}

// ---------------------------------------------------------------------------
// Clock
// ---------------------------------------------------------------------------

/// Reads a monotonic tick counter that is consistent across cores.
///
/// `RDTSCP` rather than `Instant`, which costs noticeably more on virtual
/// machines. It waits for all earlier instructions to execute, so work cannot
/// drift past the end of its own measurement.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn ticks() -> u64 {
    let mut aux = 0;
    // SAFETY: every x86_64 CPU this project targets has RDTSCP, and `aux` is
    // valid for writes.
    unsafe { std::arch::x86_64::__rdtscp(&mut aux) }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn ticks() -> u64 {
    use std::sync::OnceLock;
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

struct Clock {
    ticks_per_ns: f64,
}

impl Clock {
    fn calibrate() -> Self {
        let (start, start_ticks) = (Instant::now(), ticks());
        thread::sleep(Duration::from_millis(200));
        let (elapsed, end_ticks) = (start.elapsed(), ticks());
        Self {
            ticks_per_ns: (end_ticks - start_ticks) as f64 / elapsed.as_nanos() as f64,
        }
    }

    fn read_cost_ns(&self) -> f64 {
        const READS: u32 = 1_000_000;
        let start = ticks();
        for _ in 0..READS {
            black_box(ticks());
        }
        (ticks() - start) as f64 / self.ticks_per_ns / f64::from(READS)
    }

    fn to_ns(&self, ticks: u64) -> u64 {
        (ticks as f64 / self.ticks_per_ns).round() as u64
    }
}

/// Due times of evenly spaced events.
#[derive(Clone, Copy)]
struct Schedule {
    start: u64,
    /// Ticks between events, as a fixed-point number with 20 fractional bits.
    interval: u64,
}

impl Schedule {
    fn starting_soon(clock: &Clock, ops_per_sec: f64) -> Self {
        let interval_ticks = 1e9 / ops_per_sec * clock.ticks_per_ns;
        let lead_in = LEAD_IN.as_nanos() as f64 * clock.ticks_per_ns;
        Self {
            start: ticks() + lead_in as u64,
            interval: (interval_ticks * f64::from(1 << 20)) as u64,
        }
    }

    #[inline(always)]
    fn due(&self, i: usize) -> u64 {
        self.start + ((i as u64 * self.interval) >> 20)
    }
}

// ---------------------------------------------------------------------------
// Replay
// ---------------------------------------------------------------------------

/// What travels through the ring.
#[derive(Clone, Copy)]
struct Message {
    command: Command,
    /// When the event was due, in ticks. Unused by unpaced replays.
    due: u64,
}

/// The matching side: a pre-warmed book and its reusable event buffer.
struct Engine {
    book: OrderBook,
    events: Vec<Event>,
}

impl Engine {
    fn new(workload: &Workload) -> Self {
        Self {
            book: new_book(CapacityPolicy::Growable {
                initial_capacity: MAX_RESTING,
            }),
            events: Vec::with_capacity(workload.max_events),
        }
    }

    #[inline(always)]
    fn process(&mut self, command: Command) {
        self.events.clear();
        let _ = black_box(self.book.process(command, &mut self.events));
        black_box(self.events.as_slice());
    }
}

#[derive(Clone, Copy)]
enum Topology {
    SingleThread,
    TwoThreads,
}

/// Raw latencies of one paced run, in ticks.
struct PacedRun {
    /// Recorded into a histogram only after the run: a sequential store disturbs
    /// the caches and the schedule less than a histogram update would.
    latencies: Vec<u64>,
    /// From the first due time to the last completion.
    elapsed: u64,
    /// Events the producer could not push at the first attempt.
    ring_full: usize,
}

#[derive(Clone, Copy)]
struct Replay<'a> {
    workload: &'a Workload,
    clock: &'a Clock,
    cores: (CoreId, CoreId),
}

impl Replay<'_> {
    /// Seconds taken to process all events back to back.
    fn unpaced(&self, topology: Topology) -> f64 {
        let elapsed = match topology {
            Topology::SingleThread => self.on_book_core(|engine| {
                let start = Instant::now();
                for &command in &self.workload.measured {
                    engine.process(command);
                }
                start.elapsed()
            }),
            Topology::TwoThreads => {
                let ((), elapsed) = self.on_both_cores(
                    |tx| {
                        for &command in &self.workload.measured {
                            push(tx, Message { command, due: 0 });
                        }
                    },
                    |engine, rx| {
                        let start = Instant::now();
                        for _ in 0..EVENTS {
                            engine.process(pop(rx).command);
                        }
                        start.elapsed()
                    },
                );
                elapsed
            }
        };
        elapsed.as_secs_f64()
    }

    fn paced(&self, topology: Topology, ops_per_sec: f64) -> PacedRun {
        // Filled with a nonzero value to fault the pages in ahead of time.
        let mut latencies = vec![u64::MAX; EVENTS];
        match topology {
            Topology::SingleThread => self.on_book_core(move |engine| {
                let schedule = Schedule::starting_soon(self.clock, ops_per_sec);
                let mut now = ticks();
                let events = self.workload.measured.iter().zip(&mut latencies);
                for (i, (&command, latency)) in events.enumerate() {
                    let due = schedule.due(i);
                    while now < due {
                        now = ticks();
                    }
                    engine.process(command);
                    // Doubles as the arrival check of the next event.
                    now = ticks();
                    *latency = now - due;
                }
                PacedRun {
                    latencies,
                    elapsed: now - schedule.start,
                    ring_full: 0,
                }
            }),
            Topology::TwoThreads => {
                let ((start, ring_full), (latencies, end)) = self.on_both_cores(
                    |tx| {
                        let schedule = Schedule::starting_soon(self.clock, ops_per_sec);
                        let mut ring_full = 0;
                        for (i, &command) in self.workload.measured.iter().enumerate() {
                            let due = schedule.due(i);
                            while ticks() < due {}
                            let message = Message { command, due };
                            if let Err(message) = tx.try_push(message) {
                                ring_full += 1;
                                push(tx, message);
                            }
                        }
                        (schedule.start, ring_full)
                    },
                    move |engine, rx| {
                        let mut now = 0;
                        for latency in &mut latencies {
                            let Message { command, due } = pop(rx);
                            engine.process(command);
                            now = ticks();
                            // Saturating, should the cores' counters be a few
                            // ticks apart.
                            *latency = now.saturating_sub(due);
                        }
                        (latencies, now)
                    },
                );
                PacedRun {
                    latencies,
                    elapsed: end - start,
                    ring_full,
                }
            }
        }
    }

    /// Runs `measure` with a warmed-up engine on the pinned book core.
    fn on_book_core<R: Send>(&self, measure: impl FnOnce(&mut Engine) -> R + Send) -> R {
        thread::scope(|scope| {
            let book = scope.spawn(|| {
                pin(self.cores.1);
                let mut engine = Engine::new(self.workload);
                for &command in &self.workload.warmup {
                    engine.process(command);
                }
                let result = measure(&mut engine);
                assert_eq!(engine.book.order_count(), self.workload.final_resting);
                result
            });
            book.join().expect("book thread panicked")
        })
    }

    /// Runs `produce` and `consume` on their pinned cores, connected by a ring.
    /// Before they start together, the warmup has gone through the same ring.
    fn on_both_cores<P: Send, C: Send>(
        &self,
        produce: impl FnOnce(&mut Producer<Message>) -> P + Send,
        consume: impl FnOnce(&mut Engine, &mut Consumer<Message>) -> C + Send,
    ) -> (P, C) {
        let (mut tx, mut rx) = channel(RING_CAPACITY);
        let warm = &Barrier::new(2);
        thread::scope(|scope| {
            let producer = scope.spawn(move || {
                pin(self.cores.0);
                for &command in &self.workload.warmup {
                    push(&mut tx, Message { command, due: 0 });
                }
                warm.wait();
                produce(&mut tx)
            });
            let book = scope.spawn(move || {
                pin(self.cores.1);
                let mut engine = Engine::new(self.workload);
                for _ in 0..WARMUP {
                    engine.process(pop(&mut rx).command);
                }
                warm.wait();
                let result = consume(&mut engine, &mut rx);
                assert_eq!(engine.book.order_count(), self.workload.final_resting);
                result
            });
            let produced = producer.join().expect("producer thread panicked");
            (produced, book.join().expect("book thread panicked"))
        })
    }

    /// Measures one topology and prints it next to its floors. Returns whether
    /// all of them are met.
    fn report(&self, title: &str, topology: Topology, floors: &Floors) -> bool {
        println!("\n== {title} ==");
        let mut rates: Vec<f64> = (0..RUNS)
            .map(|_| EVENTS as f64 / self.unpaced(topology))
            .collect();
        rates.sort_by(f64::total_cmp);
        let (median, best) = (rates[RUNS / 2], rates[RUNS - 1]);
        let mut passed = median >= floors.ops_per_sec;
        println!(
            "unpaced, {RUNS} runs: median {:.2} M ops/s, best {:.2}, worst {:.2} | floor {:.1} on the median: {}",
            median / 1e6,
            best / 1e6,
            rates[0] / 1e6,
            floors.ops_per_sec / 1e6,
            verdict(passed),
        );

        println!("paced latency in ns, {RUNS} runs per load");
        println!(
            "{:<22}{:>11}{:>11}{:>11}{:>11}{:>11}{:>11}",
            "", "p50", "p90", "p99", "p99.9", "p99.99", "max"
        );
        for load in LOADS {
            let target = median * load;
            let mut pooled = latency_histogram();
            let mut per_run = Vec::with_capacity(RUNS);
            let (mut achieved, mut ring_full) = (0.0, 0);
            for _ in 0..RUNS {
                let run = self.paced(topology, target);
                let mut histogram = latency_histogram();
                for &latency in &run.latencies {
                    let ns = self.clock.to_ns(latency);
                    histogram.record(ns).expect("histogram auto-resizes");
                }
                pooled.add(&histogram).expect("histogram auto-resizes");
                per_run.push(histogram);
                let seconds = run.elapsed as f64 / self.clock.ticks_per_ns / 1e9;
                achieved += EVENTS as f64 / seconds / RUNS as f64;
                ring_full += run.ring_full;
            }

            println!(
                "{:.0}% load: offered {:.2} M/s, achieved {:.2} M/s, ring-full events {ring_full}",
                load * 100.0,
                target / 1e6,
                achieved / 1e6,
            );
            if achieved < 0.99 * target {
                println!(
                    "  SATURATED: the clock read that timing needs per event does not fit into this \
                     interval, so the backlog grows until the end and the latencies measure that"
                );
            }
            let row = |label: &str, value: &dyn Fn(f64) -> u64| {
                println!(
                    "{label:<22}{:>11}{:>11}{:>11}{:>11}{:>11}{:>11}",
                    value(0.5),
                    value(0.9),
                    value(0.99),
                    value(0.999),
                    value(0.9999),
                    value(1.0),
                );
            };
            row("  all runs pooled", &|q| pooled.value_at_quantile(q));
            row("  median of the runs", &|q| nth_run(&per_run, q, RUNS / 2));
            row("  best of the runs", &|q| nth_run(&per_run, q, 0));
            // The verdict is on the pooled samples: no run gets discarded.
            let checks = [(0.5, floors.p50), (0.99, floors.p99), (0.999, floors.p999)]
                .map(|(q, floor)| (pooled.value_at_quantile(q) <= floor, floor));
            passed &= checks.iter().all(|(ok, _)| *ok);
            let [p50, p99, p999] = checks.map(|(ok, floor)| format!("<={floor} {}", verdict(ok)));
            println!("  RFC bar, on pooled: p50 {p50}, p99 {p99}, p99.9 {p999}");
        }
        passed
    }
}

/// The `n`-th smallest value of quantile `q` among the runs.
fn nth_run(runs: &[Histogram<u64>], q: f64, n: usize) -> u64 {
    let mut values: Vec<u64> = runs.iter().map(|run| run.value_at_quantile(q)).collect();
    values.sort_unstable();
    values[n]
}

/// Polls without a `spin_loop` hint: on a dedicated core, `PAUSE` would only
/// delay noticing the next message.
#[inline(always)]
fn pop(rx: &mut Consumer<Message>) -> Message {
    loop {
        if let Some(message) = rx.try_pop() {
            return message;
        }
    }
}

#[inline(always)]
fn push(tx: &mut Producer<Message>, mut message: Message) {
    while let Err(rejected) = tx.try_push(message) {
        message = rejected;
    }
}

fn verdict(passed: bool) -> &'static str {
    if passed {
        "PASS"
    } else {
        "FAIL"
    }
}

fn cpu_model() -> Option<String> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = info.lines().find(|line| line.starts_with("model name"))?;
    Some(line.split_once(':')?.1.trim().to_owned())
}

/// Jiffies `core` has spent `(busy, in total)` since boot.
fn core_time(core: CoreId) -> Option<(u64, u64)> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    let name = format!("cpu{}", core.id);
    let fields = stat
        .lines()
        .map(str::split_whitespace)
        .find_map(|mut fields| (fields.next()? == name).then_some(fields))?;
    // user, nice, system, idle, iowait, irq, softirq, steal
    let times: Vec<u64> = fields.take(8).flat_map(str::parse).collect();
    let total = times.iter().sum();
    Some((total - times.get(3)? - times.get(4)?, total))
}

fn busy_percent(before: Option<(u64, u64)>, after: Option<(u64, u64)>) -> String {
    match (before, after) {
        (Some(before), Some(after)) if after.1 > before.1 => {
            format!("{}%", 100 * (after.0 - before.0) / (after.1 - before.1))
        }
        _ => "unknown".to_owned(),
    }
}
