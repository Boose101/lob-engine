"""From the feature table to model inputs (RFC 0003 section 1.2)."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from .._validation import IntLike, check_array, check_int, check_name
from .types import AlphaDataset, FeatureMatrix, FeatureSpec


MAX_DEPTH = 256
"""Most levels `lob_engine.extract_features` can extract."""


class FeatureTable(Protocol):
    """What the builders need of a `lob_engine.FeatureResult`.

    If there is also a method `to_pyarrow`, tick size and symbol are read from
    the metadata of its schema.
    """

    def as_numpy(self) -> Mapping[str, npt.NDArray[Any]]:
        """The columns documented for `lob_engine.extract_features`.

        Used are `timestamp_ns`, `bid_px`, `ask_px` and `spread_ticks` (int64),
        `imbalance_l1` and `imbalance_lk` (float64), all of shape (T,), and `ofi`
        (float64) of shape (T, K) with 1 <= K <= 256; for a target also its price
        (float64). Others are ignored.
        """
        ...


class _Source:
    """The columns of a feature table and the choice of features from them."""

    def __init__(self, features: FeatureTable, depth: IntLike | None):
        self._table = features.as_numpy()
        if not isinstance(self._table, Mapping):
            raise ValueError("as_numpy() must return a mapping of columns")
        self.columns: dict[str, npt.NDArray[Any]] = {}
        self.rows = len(self._load("ofi", np.float64, ndim=2))
        for name in ("timestamp_ns", "bid_px", "ask_px", "spread_ticks"):
            self._load(name, np.int64)
        for name in ("imbalance_l1", "imbalance_lk"):
            self._load(name, np.float64)
        self.extracted = self.columns["ofi"].shape[1]
        if not 1 <= self.extracted <= MAX_DEPTH:
            raise ValueError(
                f"column ofi must have 1 to {MAX_DEPTH} levels, not {self.extracted}"
            )
        # Checked on all rows, since the ones dropped later could hide an error.
        times = self.columns["timestamp_ns"]
        if (times[1:] < times[:-1]).any():
            raise ValueError("column timestamp_ns must not decrease")
        self.depth = (
            self.extracted
            if depth is None
            else check_int("depth", depth, 1, self.extracted)
        )
        self.names = (
            *(f"ofi_l{level}" for level in range(1, self.depth + 1)),
            "imbalance_l1",
            "imbalance_lk",
            "spread_ticks",
        )

    def _load(
        self, name: str, dtype: type[np.generic], ndim: int = 1
    ) -> npt.NDArray[Any]:
        if name not in self._table:
            raise ValueError(f"the feature table has no column {name}")
        column = self._table[name]
        check_array(f"column {name}", column, dtype, ndim)
        column = np.asarray(column)
        if name != "ofi" and len(column) != self.rows:
            raise ValueError(f"column {name} has {len(column)} rows, ofi {self.rows}")
        self.columns[name] = column
        return column

    def price(self, target: str) -> npt.NDArray[np.float64]:
        """The price column of a target, which only labels may use."""
        return self._load(target, np.float64)

    def check_grid(self, interval: int | None) -> None:
        """Raises ValueError if rows are not on the time grid they should be on."""
        times = self.columns["timestamp_ns"]
        if not interval or not self.rows:
            return
        # Times do not decrease, so a difference that wraps around is negative.
        if int(times[0]) % interval or (times[1:] - times[:-1] != interval).any():
            raise ValueError(
                f"timestamps are not consecutive multiples of {interval}, as "
                "sample_interval_ns says"
            )

    def two_sided(self) -> npt.NDArray[np.bool_]:
        """Rows with a price on both sides."""
        # Imported here because the package also loads without the extension.
        from lob_engine import PRICE_INVALID

        valid = np.ones(self.rows, dtype=np.bool_)
        for name in ("bid_px", "ask_px", "spread_ticks"):
            valid &= self.columns[name] != PRICE_INVALID
        return valid

    def finite(self) -> npt.NDArray[np.bool_]:
        """Rows whose selected features are all finite."""
        valid = np.isfinite(self.columns["imbalance_l1"])
        valid &= np.isfinite(self.columns["imbalance_lk"])
        for level in range(self.depth):
            valid &= np.isfinite(self.columns["ofi"][:, level])
        return valid

    def matrix(self, kept: npt.NDArray[np.intp]) -> npt.NDArray[np.float64]:
        """The features of the given rows, filled in column by column."""
        X = np.empty((len(kept), len(self.names)), dtype=np.float64)
        if not len(kept):
            return X
        for level in range(self.depth):
            X[:, level] = self.columns["ofi"][kept, level]
        for place, name in enumerate(self.names[self.depth :], self.depth):
            X[:, place] = self.columns[name][kept]
        return X


def _recorded(features: FeatureTable) -> Mapping[bytes, bytes]:
    """Metadata of the table's Arrow schema, if there is any."""
    to_pyarrow = getattr(features, "to_pyarrow", None)
    if to_pyarrow is None:
        return {}
    # Only PyArrow itself may be missing or broken. What goes wrong afterwards is
    # an error of the table and should surface.
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return {}
    metadata: Mapping[bytes, bytes] | None = to_pyarrow().schema.metadata
    return metadata or {}


def _spec(
    features: FeatureTable,
    source: _Source,
    tick_size_nanos: IntLike | None,
    symbol: str | None,
    **known: Any,
) -> FeatureSpec:
    """The spec of the table, which must agree with the sampling claimed for it."""
    known |= {"tick_size_nanos": tick_size_nanos, "symbol": symbol}
    spec = FeatureSpec(
        extracted_depth=source.extracted, selected_depth=source.depth, **known
    )
    source.check_grid(spec.sample_interval_ns)
    if tick_size_nanos is not None and symbol is not None:
        return spec
    # What the caller has given is not even looked at.
    metadata = _recorded(features)
    recorded: dict[str, Any] = {}
    if tick_size_nanos is None:  # A tape without a tick size says 0.
        recorded["tick_size_nanos"] = int(metadata.get(b"tick_size_nanos", 0)) or None
    if symbol is None:
        recorded["symbol"] = metadata.get(b"symbol", b"").decode() or None
    return replace(spec, **recorded)


def build_feature_matrix(
    features: FeatureTable,
    *,
    depth: IntLike | None = None,
    tick_size_nanos: IntLike | None = None,
    symbol: str | None = None,
    sample_interval_ns: IntLike | None = None,
    source_id: str | None = None,
) -> FeatureMatrix:
    """The rows a model can score at the moment they appear.

    Keeps every row whose book has both sides and whose features are finite,
    which depends on nothing but the row itself. The columns of X are those of
    `build_alpha_dataset`, and so are the arguments.
    """
    source = _Source(features, depth)
    spec = _spec(
        features,
        source,
        tick_size_nanos,
        symbol,
        sample_interval_ns=sample_interval_ns,
        source_id=source_id,
    )
    kept = np.flatnonzero(source.two_sided() & source.finite())
    return FeatureMatrix(
        X=source.matrix(kept),
        timestamps_ns=source.columns["timestamp_ns"][kept],
        source_indices=kept.astype(np.int64, copy=False),
        feature_names=source.names,
        spec=spec,
    )


def build_alpha_dataset(
    features: FeatureTable,
    *,
    horizon_steps: IntLike = 1,
    target: Literal["midprice", "microprice"] = "midprice",
    depth: IntLike | None = None,
    tick_size_nanos: IntLike | None = None,
    symbol: str | None = None,
    sample_interval_ns: IntLike | None = None,
    source_id: str | None = None,
) -> AlphaDataset:
    """Pairs the features of each row with the price change that follows it.

    The columns of X are ``ofi_l1`` to ``ofi_lK``, ``imbalance_l1``,
    ``imbalance_lk`` and ``spread_ticks``. `depth` keeps only the first levels
    of the order flow imbalance; ``imbalance_lk`` still covers all K levels the
    features were extracted with.

    The target is ``price[i + horizon_steps] - price[i]`` in ticks, counted in
    rows of the feature table before any are dropped. The rows are those of
    `build_feature_matrix` whose label is available: the price is finite there
    and `horizon_steps` rows later, where the book has both sides again. That
    is only known in hindsight, so these rows serve to fit and to score a model,
    not to decide when to trade. The result can be empty.

    The other arguments describe the table and end up in the spec. Tick size and
    symbol are read from the table if they are not given, which needs PyArrow.
    `sample_interval_ns` is the argument `extract_features` was called with; if
    positive, the timestamps must be on that grid. `source_id` is any name that
    tells this table from others.

    Raises ValueError for invalid arguments or columns, and if the difference of
    two finite prices is too large for a float.
    """
    horizon = check_int("horizon_steps", horizon_steps, 1)
    # From here on a plain string, which cannot mean two different columns.
    price_name = check_name("target", target)
    if price_name not in ("midprice", "microprice"):
        raise ValueError(f"target must be 'midprice' or 'microprice', not {price_name!r}")
    source = _Source(features, depth)
    price = source.price(price_name)
    timestamps = source.columns["timestamp_ns"]
    spec = _spec(
        features,
        source,
        tick_size_nanos,
        symbol,
        target=price_name,
        horizon_steps=horizon,
        sample_interval_ns=sample_interval_ns,
        source_id=source_id,
    )

    # No row has a label if the horizon reaches past the table. Capping it then
    # changes nothing, but keeps index arithmetic in range for any integer.
    ahead = min(horizon, len(price))
    if ahead == len(price):
        kept = np.empty(0, dtype=np.intp)
    else:
        priced = source.two_sided() & np.isfinite(price)
        usable = priced[:-ahead] & priced[ahead:]
        usable &= source.finite()[:-ahead]
        kept = np.flatnonzero(usable)
    label_ends = kept + ahead
    with np.errstate(over="ignore"):  # The constructor refuses infinities.
        y = price[label_ends] - price[kept]
    return AlphaDataset(
        X=source.matrix(kept),
        y=y,
        timestamps_ns=timestamps[kept],
        source_indices=kept.astype(np.int64, copy=False),
        label_end_indices=label_ends.astype(np.int64, copy=False),
        label_end_timestamps_ns=timestamps[label_ends],
        feature_names=source.names,
        spec=spec,
    )
