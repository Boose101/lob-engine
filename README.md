# lob-engine

Limit order book engine with a Rust core and Python research tooling.

**Status: Phase 1 baseline.** This is a compiling skeleton. The L3 order book
(`lob-core`) and SPSC ring buffer (`lob-ring`) are not implemented; both await
approval of RFC 0001 (`docs/rfcs/0001-phase1-core-and-ring.md`).

## Layout

| Path | Purpose |
| --- | --- |
| `crates/lob-core` | Domain types (`Price`, `Qty`, `OrderId`, `Side`); later the order book |
| `crates/lob-ring` | SPSC ring buffer (placeholder) |
| `crates/lob-feed` | Synthetic L3 and NASDAQ ITCH 5.0 replay (placeholder) |
| `crates/lob-sim` | Simulation driver (placeholder) |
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
uv run pytest
```

Plain `cargo` builds do not need Python: the PyO3 bindings in `lob-py` are
compiled only with the `extension-module` feature, which maturin enables. To
check them from cargo, run:

```sh
cargo check --package lob-py --features extension-module
```
