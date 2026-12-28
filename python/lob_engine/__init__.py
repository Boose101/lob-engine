"""Python interface to the lob-engine limit order book.

The functions run entirely in Rust, without the GIL. Their results hold a table
that converts to NumPy (``as_numpy``), PyArrow (``to_pyarrow``) and Polars
(``to_polars``) without copying.

The compiled extension is optional at import time, so pure-Python parts stay
usable in a source checkout where it has not been built.
"""

from ._codes import EventKind, Liquidity, RejectReason, Side

# Only a missing extension is tolerated; one that is present but fails to load
# raises an ImportError that should surface.
try:
    from ._core import (
        PRICE_INVALID,
        BacktestResult,
        FeatureResult,
        FeedParseError,
        LobEngineError,
        ParseStats,
        ReplayResult,
        SimulationError,
        TapeFormatError,
        __version__,
        convert_itch_to_tape,
        extract_features,
        generate_synthetic_tape,
        replay_tape,
        run_backtest,
        version,
    )
except ModuleNotFoundError as error:
    if error.name != f"{__name__}._core":
        raise
    __version__ = "0.0.0+unbuilt"

__all__ = [
    "PRICE_INVALID",
    "BacktestResult",
    "EventKind",
    "FeatureResult",
    "FeedParseError",
    "Liquidity",
    "LobEngineError",
    "ParseStats",
    "RejectReason",
    "ReplayResult",
    "Side",
    "SimulationError",
    "TapeFormatError",
    "__version__",
    "convert_itch_to_tape",
    "extract_features",
    "generate_synthetic_tape",
    "replay_tape",
    "run_backtest",
    "version",
]
