"""Data contracts of the evaluation layer (RFC 0003 section 2).

Every type here is immutable: attributes cannot be reassigned, arrays are private
copies in read-only memory, and numbers and strings are stored as plain Python
objects.
"""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from types import MappingProxyType
from typing import Any, Protocol, final, runtime_checkable

import numpy as np
import numpy.typing as npt

from .._validation import (
    Immutable,
    array_fields,
    check_float,
    check_int,
    check_mapping,
    check_name,
)


@final
@array_fields(returns=(np.float64, 1), timestamps_ns=(np.int64, 1))
@dataclass(frozen=True, slots=True, eq=False)
class ReturnSeries(Immutable):
    """Returns of a strategy, one per period. Compares by identity."""

    returns: npt.NDArray[np.float64]
    """Shape (n,) with n >= 1, finite."""
    timestamps_ns: npt.NDArray[np.int64]
    """Ends of the periods, shape (n,), strictly increasing."""
    periods_per_year: float
    """Factor for annualizing, finite and positive."""

    def __post_init__(self) -> None:
        returns, timestamps = self.returns, self.timestamps_ns
        if len(returns) != len(timestamps):
            raise ValueError(
                "returns and timestamps_ns must have equal lengths, not "
                f"{len(returns)} and {len(timestamps)}"
            )
        if not len(returns):
            raise ValueError("returns must not be empty")
        if not np.isfinite(returns).all():
            raise ValueError("returns must be finite")
        if (timestamps[1:] <= timestamps[:-1]).any():
            raise ValueError("timestamps_ns must be strictly increasing")
        periods_per_year = check_float("periods_per_year", self.periods_per_year)
        if not (math.isfinite(periods_per_year) and periods_per_year > 0):
            raise ValueError("periods_per_year must be finite and positive")
        object.__setattr__(self, "periods_per_year", periods_per_year)

    def __len__(self) -> int:
        return len(self.returns)


@final
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SharpeStats(Immutable):
    """A Sharpe ratio and how far to trust it.

    NaN in any float means "undefined or not computed", so that an evaluator
    never has to invent a number. Since that is a value like any other here, two
    objects with NaN in the same places are equal.
    """

    sharpe: float
    """Annualized. NaN if the returns do not vary or are too few."""
    std_error: float
    """Standard error of `sharpe`, on the same scale; not negative."""
    t_stat: float
    p_value: float
    probabilistic_sharpe: float
    """Probability that the true ratio exceeds the benchmark."""
    deflated_sharpe: float
    """The same, corrected for having picked the best of `n_trials`."""
    n_obs: int
    n_trials: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_obs", check_int("n_obs", self.n_obs, 1))
        object.__setattr__(self, "n_trials", check_int("n_trials", self.n_trials, 1))
        probabilities = ("p_value", "probabilistic_sharpe", "deflated_sharpe")
        for name in ("sharpe", "std_error", "t_stat", *probabilities):
            object.__setattr__(self, name, check_float(name, getattr(self, name)))
        for name in ("sharpe", "std_error", "t_stat"):
            if math.isinf(getattr(self, name)):
                raise ValueError(f"{name} must be finite or NaN")
        # Comparisons with NaN are false, which lets it pass.
        if self.std_error < 0:
            raise ValueError("std_error must not be negative")
        for name in probabilities:
            value = getattr(self, name)
            if value < 0 or value > 1:
                raise ValueError(f"{name} must be in [0, 1] or NaN, not {value}")

    def _key(self) -> tuple[float | None, ...]:
        values = (getattr(self, field.name) for field in fields(self))
        return tuple(None if value != value else value for value in values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SharpeStats):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class BootstrapCI(Immutable):
    """A bootstrap confidence interval and what is needed to reproduce it.

    The estimate may lie outside the interval, which happens with skewed
    statistics.
    """

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    """Strictly between 0 and 1, for example 0.95."""
    n_resamples: int
    block_length: int
    """Expected length of a block, in periods."""
    seed: int

    def __post_init__(self) -> None:
        for name in ("estimate", "lower", "upper", "confidence_level"):
            number = check_float(name, getattr(self, name))
            if not math.isfinite(number):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, number)
        if self.lower > self.upper:
            raise ValueError("lower must not exceed upper")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be strictly between 0 and 1")
        for name, minimum in (("n_resamples", 1), ("block_length", 1), ("seed", 0)):
            count = check_int(name, getattr(self, name), minimum)
            object.__setattr__(self, name, count)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class EvalReport(Immutable):
    """Everything an evaluation found out about one series of returns.

    Provisional: Checkpoint 3 may add fields or split it (RFC 0003 section 2.1).
    """

    name: str
    sharpe_stats: SharpeStats
    bootstrap_cis: Mapping[str, BootstrapCI] = field(default_factory=dict)
    """Intervals by name of the statistic; a read-only copy."""
    metrics: Mapping[str, float] = field(default_factory=dict)
    """Further finite figures by name; a read-only copy."""

    __hash__ = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", check_name("name", self.name))
        if not isinstance(self.sharpe_stats, SharpeStats):
            raise ValueError(f"sharpe_stats must be SharpeStats, not {self.sharpe_stats!r}")
        intervals = check_mapping("bootstrap_cis", self.bootstrap_cis)
        for key, interval in intervals.items():
            if not isinstance(interval, BootstrapCI):
                raise ValueError(f"bootstrap_cis[{key!r}] must be a BootstrapCI")
        metrics = {
            key: check_float(f"metrics[{key!r}]", value)
            for key, value in check_mapping("metrics", self.metrics).items()
        }
        if not all(map(math.isfinite, metrics.values())):
            raise ValueError("metrics must be finite")
        object.__setattr__(self, "bootstrap_cis", MappingProxyType(intervals))
        object.__setattr__(self, "metrics", MappingProxyType(metrics))

    def to_dict(self) -> dict[str, Any]:
        """The fields as plain dicts.

        `dataclasses.asdict` cannot copy the read-only mappings.
        """
        return {
            "name": self.name,
            "sharpe_stats": asdict(self.sharpe_stats),
            "bootstrap_cis": {key: asdict(ci) for key, ci in self.bootstrap_cis.items()},
            "metrics": dict(self.metrics),
        }


@runtime_checkable
class Evaluator(Protocol):
    """Turns returns into a report. Implementations need not inherit from this.

    Provisional, like `EvalReport`.
    """

    def evaluate(self, returns: ReturnSeries) -> EvalReport: ...
