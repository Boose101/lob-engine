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

Plain `cargo` builds do not need Python: the PyO3 bindings in `lob-py` are
compiled only with the `extension-module` feature, which maturin enables. To
check them from cargo, run:

```sh
cargo check --package lob-py --features extension-module
```
