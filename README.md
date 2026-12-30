# lob-engine

Limit order book engine with a Rust core and Python research tooling.

The design is documented in `docs/rfcs`: RFC 0001 covers the order book and the
ring buffer, RFC 0002 the feeds, the simulator and the Python bindings.

## Layout

| Path | Purpose |
| --- | --- |
| `crates/lob-core` | Domain types and the L3 order book |
| `crates/lob-ring` | SPSC ring buffer |
| `crates/lob-feed` | NASDAQ ITCH 5.0 parser, `.lob` tapes and synthetic L3 flow |
| `crates/lob-sim` | Event-time backtester, queue-position fills and features |
| `crates/lob-bench` | Criterion and HdrHistogram benchmarks |
| `crates/lob-py` | PyO3 bindings, built as `lob_engine._core` |
| `python/lob_engine` | Python package (`alpha`, `eval`) |
| `tests` | Python tests |
| `benchmarks` | Python benchmarks |
| `docs/rfcs` | Design documents |

## Development

```sh
cargo test --workspace
cargo bench --package lob-bench --bench baseline

uv sync          # builds the extension and installs dev dependencies
uv run maturin develop --release   # rebuilds it after changes to Rust code
uv run pytest
uv run mypy python/lob_engine
```

Throughput of the simulator, against the floors of RFC 0002:

```sh
RUSTFLAGS="-C target-cpu=native" cargo run --release -p lob-bench --bin sim_bench
```

Cost of walk-forward runs by number of rows (RFC 0003 section 1.7). By default, every
block is fitted from scratch, so with an expanding window, time and copying grow
quadratically; with a rolling window, the solver work and the copying grow
linearly for a fixed window and block size, apart from the searches described in
section 1.7. The benchmark compares both
with incremental fits of the built-in linear models (`incremental=True`), whose time
ordinarily grows linearly. These are experimental and have known defects (section
1.9). The default path shares the same rank and tie rules, so on near-singular
data it is reproducible but not yet guaranteed right. Linear cost of expanding
runs is pending until they are fixed and the default:

```sh
uv run python benchmarks/walk_forward_scaling.py
```

## Mutation gate (Rust)

`scripts/gate_mutants.sh` runs cargo-mutants on `lob-core` and `lob-feed` and checks
every outcome (RFC 0004). It needs cargo and rustc 1.85.1, cargo-mutants 27.1.0, Python
3.11 or newer and close to an hour. The script sets `PATH=/usr/bin:/bin`, so cargo and
rustc 1.85.1 must be on that path; an installation only in `~/.cargo/bin` is not found.
The output directory must be new or empty, outside the checkout, and not under `/tmp`,
`/var/tmp` or `/dev/shm`. A live run needs `--stamp-id` with the 64-hex id of the build
stamp it is evidence for:

```sh
scripts/gate_mutants.sh --rust --out ../gate-output --stamp-id STAMP_ID
python3 scripts/test_gate_mutants_rust.py   # tests of the gate itself
```

It exits with 0 if the gate passes, 1 if it fails and 2 if the setup or the results
are unusable. `gate-rust-report.json` in the output directory has the details.
`--from-results DIR` checks earlier results again, for diagnosis only.

A surviving mutant needs a test that catches it. If no test can, because the mutant
behaves the same or differs only in a way that is not worth pinning, accept it:

1. Copy its entry from `unexplained_entries` in the report to a `[[survivor]]` table in
   `ci/mutants/accepted-survivors.toml`.
2. Add a `reason` that says why it is equivalent, or which difference is accepted.
   A survivor that changes observable behavior but is accepted after review goes in a
   `[[reviewed_exemptions]]` table instead. The gate checks it like an accepted survivor
   and reports it separately.
3. Have the entry reviewed, and run the gate again.

An entry holds only while its function stays the same. After a change to the function,
review the entry again and take over the new fingerprint or count that the gate prints.

Mutants that appear, disappear or change their outcome compared with
`ci/mutants/rust-baseline-manifest.json` need a recorded review as well, even if a missed
one is now caught. Copy the entry from `unreviewed_population_changes` in the report to a
`[[mutant]]` table in `ci/mutants/rust-reviewed-population.toml`, add a `reason`, and have
it reviewed. This does not accept a survivor or a timeout: that still needs its own entry.
Changes of outcome are only known after the run; the others are checked before it.

For a renamed function:

1. Record each mutant with the old name as `removed` and each with the new name as `added`.
   Once all the old ones are recorded, the gate no longer expects the old function.
2. A new mutant that does not compile needs `change = "added-unviable"` instead of
   `"added"`. The check before the run cannot tell and suggests `"added"`; the report
   after the run names the right one.
3. Move the entries of the function in the other lists of `ci/mutants` to the new name,
   with the new `mutation` text and `fingerprint`.

## Python

```python
import lob_engine as le

le.generate_synthetic_tape("demo.lob", seed=1, count=1_000_000, spread_ticks=4)
features = le.extract_features("demo.lob", depth=5)
features.as_numpy()["ofi"]      # read-only array of shape (rows, 5), not copied
features.to_polars()            # or to_pyarrow(), or pyarrow.table(features)

run = le.run_backtest(
    "demo.lob",
    strategy="fixed_spread_mm",
    strategy_params={"half_spread_ticks": 1, "qty": 10},
    feed_latency_ns=5_000,
    order_latency_ns=5_000,
)
run.final_pnl_ticks, run.fill_count
```

To replay NASDAQ data, convert it to a tape once:

```python
le.convert_itch_to_tape("day.itch", "aapl.lob", symbol="AAPL", tick_divisor=100)
trades = le.replay_tape("aapl.lob")
```

A tape describes one security. `symbol` may be left out only if the input is about
a single one; otherwise the conversion fails with `FeedParseError`. It also does if
two tickers appear under the same locate code. Converted tapes
say what happened at the exchange and are replayed without matching, so the book
can be locked or crossed at times, with a `spread_ticks` of 0 or below. During such
times a backtest does not let the strategy trade against the quotes: arriving
orders rest, or are canceled or refused if they may not. The `flow` of a result
says how its tape was replayed, `"venue_deltas"` or `"orders"`.

This distinction came with version 2 of the tape format. Tapes of version 1 are
refused with `TapeFormatError`: convert them again from ITCH, or generate them again.

The Python functions read their input files, which must be regular files, into
memory. In Rust,
`OwnedTapeReader` does the same, and `MmapTapeReader` maps a tape instead; its
`open` is `unsafe`, because the file must not change while it is mapped.

Plain `cargo` builds do not need Python: the PyO3 bindings in `lob-py` are
compiled only with the `extension-module` feature, which maturin enables. To
check them from cargo, run:

```sh
cargo check --package lob-py --features extension-module
```
