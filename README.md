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
block is fitted from scratch, so with an expanding window, the solver work and the
copying grow quadratically; with a rolling window, the solver work and the copying grow
linearly for a fixed window and block size, apart from the searches described in section
1.7. The benchmark compares both with incremental fits of the built-in linear models
(`incremental=True`), whose solver work ordinarily grows linearly. `incremental=True` is
opt-in and EXPERIMENTAL, with no agreement guarantee with fits from scratch. Both paths
apply the rank and penalty rules of RFC 0004, and incremental fits read all rows again
if the rules flag a case near one of their limits. Rounding of many updates can still
add up to a different result. Linear cost of expanding runs stays pending while fits
from scratch are the default:

```sh
uv run python benchmarks/walk_forward_scaling.py
```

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
