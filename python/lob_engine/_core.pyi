"""Type stubs for the Rust extension (crates/lob-py)."""

import os
from typing import Any, Final, Literal, TypeAlias, TypedDict, final, type_check_only

import numpy as np
import numpy.typing as npt
import polars as pl
import pyarrow as pa
from typing_extensions import CapsuleType

__all__ = [
    "__version__",
    "PRICE_INVALID",
    "version",
    "LobEngineError",
    "FeedParseError",
    "TapeFormatError",
    "SimulationError",
    "ParseStats",
    "ReplayResult",
    "FeatureResult",
    "BacktestResult",
    "convert_itch_to_tape",
    "generate_synthetic_tape",
    "replay_tape",
    "extract_features",
    "run_backtest",
    "_bench_make_result",
]

__version__: str
PRICE_INVALID: Final[int]

_Path: TypeAlias = str | os.PathLike[str]
_Strategy: TypeAlias = Literal["noop", "fixed_spread_mm"]
_Flow: TypeAlias = Literal["orders", "venue_deltas"]
_FillModel: TypeAlias = Literal["exact_l3_fifo", "conservative", "pro_rata"]

@type_check_only
class _MarketMakerParams(TypedDict, total=False):
    half_spread_ticks: int
    qty: int
    max_position: int
    post_only: bool

class LobEngineError(Exception): ...
class FeedParseError(LobEngineError): ...
class TapeFormatError(LobEngineError): ...
class SimulationError(LobEngineError): ...

# What the result classes have in common; they do not really have a base class.
@type_check_only
class _Result:
    @property
    def flow(self) -> _Flow: ...
    @property
    def event_count(self) -> int: ...
    @property
    def rejected_commands(self) -> int: ...
    @property
    def elapsed_ns(self) -> int: ...
    def __len__(self) -> int: ...
    def __arrow_c_array__(
        self, requested_schema: CapsuleType | None = None
    ) -> tuple[CapsuleType, CapsuleType]: ...
    def __arrow_c_stream__(
        self, requested_schema: CapsuleType | None = None
    ) -> CapsuleType: ...
    def as_numpy(self) -> dict[str, npt.NDArray[Any]]: ...
    def to_pyarrow(self) -> pa.Table: ...
    def to_polars(self) -> pl.DataFrame: ...

@final
class ReplayResult(_Result):
    @property
    def fill_count(self) -> int: ...
    @property
    def resting_orders(self) -> int: ...
    @property
    def best_bid(self) -> int | None: ...
    @property
    def best_ask(self) -> int | None: ...

@final
class FeatureResult(_Result): ...

@final
class BacktestResult(_Result):
    @property
    def order_count(self) -> int: ...
    @property
    def fill_count(self) -> int: ...
    @property
    def reject_count(self) -> int: ...
    @property
    def final_position(self) -> int: ...
    @property
    def final_cash_ticks(self) -> int: ...
    @property
    def final_pnl_ticks(self) -> float: ...
    @property
    def max_drawdown_ticks(self) -> float: ...

@final
class ParseStats:
    @property
    def messages(self) -> int: ...
    @property
    def skipped(self) -> int: ...
    @property
    def filtered(self) -> int: ...
    @property
    def unknown_order_ref(self) -> int: ...
    @property
    def directory_matches(self) -> int: ...
    @property
    def commands(self) -> int: ...
    @property
    def trade_marks(self) -> int: ...
    @property
    def system_events(self) -> int: ...

def version() -> str: ...
def convert_itch_to_tape(
    itch_path: _Path,
    out_path: _Path,
    *,
    symbol: str | None = None,
    tick_divisor: int = 1,
) -> ParseStats: ...
def generate_synthetic_tape(
    out_path: _Path,
    *,
    seed: int,
    count: int,
    base_price: int = 100_000,
    spread_ticks: int = 2,
    target_resting: int = 1_000,
    p_add: float = 0.45,
    p_cancel: float = 0.35,
    p_modify: float = 0.15,
    p_cross: float = 0.05,
    tick_size_nanos: int = 10_000_000,
) -> None: ...
def replay_tape(
    path: _Path, *, base_price: int | None = None, capacity: int | None = None
) -> ReplayResult: ...
def extract_features(
    path: _Path,
    *,
    depth: int = 5,
    sample_interval_ns: int = 0,
    base_price: int | None = None,
) -> FeatureResult: ...
def run_backtest(
    path: _Path,
    *,
    strategy: _Strategy = "noop",
    strategy_params: _MarketMakerParams | None = None,
    feed_latency_ns: int = 0,
    order_latency_ns: int = 0,
    fill_model: _FillModel = "exact_l3_fifo",
    seed: int = 0,
) -> BacktestResult: ...
def _bench_make_result(rows: int) -> FeatureResult: ...
