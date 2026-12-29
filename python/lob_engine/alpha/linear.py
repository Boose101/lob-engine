"""Linear regression by QR and SVD (RFC 0003 section 1.6).

Neither forms ``X'X``, which would square the condition number. All models work on
standardized columns. They predict with these, and also report coefficients in
original units.
"""

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, Self, TypeAlias, final

import numpy as np
import numpy.typing as npt

from .._validation import (
    Immutable,
    array_fields,
    check_float,
    check_int,
    check_name,
    check_plain_array,
)
from .types import (
    AlphaDataset,
    FeatureMatrix,
    FeatureSpec,
    SignalResult,
    check_feature_names,
    check_same_features,
    count_known,
)

_Floats = npt.NDArray[np.float64]

Penalties: TypeAlias = Sequence[float] | npt.NDArray[np.floating[Any] | np.integer[Any]]
"""Candidates in order: a sequence of numbers, or an array with one dimension."""

_CONSTANT = 1e-12
"""Range of a constant column, relative to its largest absolute value."""
_TIE = 1e-12
"""Relative difference up to which mean squared errors count as equal."""
_BLOCK = 16_384
"""Rows that are standardized and reduced at a time."""
_EPS = float(np.finfo(np.float64).eps)
_MAX_EXPONENT = int(np.finfo(np.float64).maxexp)
"""Of a finite float, as `math.frexp` gives it."""
_TINY = float(np.finfo(np.float64).tiny)
"""Smallest number with full precision."""
_LEAST = math.ulp(0.0)
"""Smallest number above 0. Below `_TINY`, all are multiples of it."""
_SMALL_TARGET = 2.0**-900
"""Targets that are all below this are multiplied by `_TARGET_UNIT` to be solved."""
_TARGET_UNIT = 2.0**1000
"""A power of 2, so that nothing but the exponent changes."""
_SAME = 64 * _EPS
"""Relative difference that rounding explains between two forms of a parameter."""


# Results


@final
@array_fields(
    coefficients=(np.float64, 1),
    centres=(np.float64, 1),
    scales=(np.float64, 1),
    weights=(np.float64, 1),
    singular_values=(np.float64, 1),
)
@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class LinearFit(Immutable):
    """A fitted linear model: ``level + (X - centres) @ coefficients``.

    That is how predictions are computed. ``intercept + X @ coefficients`` is the
    same in exact arithmetic, but loses digits if a feature is large compared to
    its variation.

    ``weights / scales`` are the coefficients once more. Either of the two can be
    too small for a float when the other is not, so predictions use whichever of
    them is precise. Only if both are below 2.3e-308 do predictions lose digits, and
    the whole relationship if both are 0.
    """

    intercept: float
    coefficients: npt.NDArray[np.float64]
    """In original units, shape (p,); 0 for columns that were constant. Also 0 if
    below the range of a float; `weights` can still have the relationship then."""
    level: float
    """Prediction for a row that equals `centres`."""
    centres: npt.NDArray[np.float64]
    """Training mean of each column, up to rounding; 0 for constant columns."""
    scales: npt.NDArray[np.float64]
    """Training standard deviation of each column; 1 for constant columns."""
    weights: npt.NDArray[np.float64]
    """Coefficients of the standardized columns, shape (p,). Also 0 if below the
    range of a float; `coefficients` can still have the relationship then."""
    penalty: float
    """Of the ridge regression; 0 for ordinary least squares."""
    singular_values: npt.NDArray[np.float64]
    """Of the standardized training matrix, shape (p,), largest first. Constant
    columns and repetitions of a column add an exact 0 each."""
    rank: int
    """Number of singular values that do not count as zero."""
    feature_names: tuple[str, ...]
    spec: FeatureSpec
    """Of the training data, including target and horizon."""
    n_obs: int
    """Number of training rows."""

    def __post_init__(self) -> None:
        columns = len(self.coefficients)
        names = check_feature_names(self.feature_names, columns, self.spec)
        object.__setattr__(self, "feature_names", names)
        if self.spec.target is None:
            raise ValueError("the spec of a LinearFit needs a target and a horizon")
        for name in ("intercept", "level"):
            number = check_float(name, getattr(self, name))
            if not math.isfinite(number):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, number)
        for name in ("coefficients", "centres", "scales", "weights", "singular_values"):
            values = getattr(self, name)
            if len(values) != columns:
                raise ValueError(f"{len(values)} {name} for {columns} columns")
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite")
        if (self.scales <= 0).any():
            raise ValueError("scales must be positive")
        object.__setattr__(self, "penalty", _check_penalty("penalty", self.penalty))
        values = self.singular_values
        if (values < 0).any():
            raise ValueError("singular_values must not be negative")
        if (values[1:] > values[:-1]).any():
            raise ValueError("singular_values must not increase")
        positive = int((values > 0).sum())
        object.__setattr__(self, "rank", check_int("rank", self.rank, 0, positive))
        if not self.rank and (self.weights.any() or self.coefficients.any()):
            raise ValueError("weights and coefficients must be 0 if the rank is 0")
        object.__setattr__(self, "n_obs", check_int("n_obs", self.n_obs, columns + 1))
        self._check_units()

    def _check_units(self) -> None:
        """Raises ValueError unless both sets of parameters are the same model."""
        parameters = zip(
            self.coefficients.tolist(), self.weights.tolist(), self.scales.tolist()
        )
        if not all(_same_slope(*numbers) for numbers in parameters):
            raise ValueError("coefficients must be weights / scales")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            shifts = _times_slope(
                self.centres, self.coefficients, self.weights, self.scales
            )
        parts = np.array([self.level, *(-shifts).tolist(), -self.intercept])
        # In units of the largest one, so that neither sum can overflow.
        largest = _largest(parts)
        if not math.isfinite(largest):
            raise ValueError("coefficients * centres must be finite")
        if largest:
            exponent = math.frexp(largest)[1]
            parts = np.ldexp(parts, -exponent)
            rounding = float(np.ldexp(len(parts) * _LEAST, -exponent))
            allowed = 1e-12 * float(np.abs(parts).sum()) + rounding
            if abs(float(parts.sum())) > allowed:
                raise ValueError(
                    "intercept must be level - sum(coefficients * centres)"
                )


def _same_slope(coefficient: float, weight: float, scale: float) -> bool:
    """Whether the first is ``weight / scale``, but for rounding.

    Each of the two is off by a few eps of itself, and by up to half of `_LEAST`
    where it is that small. Products and quotients keep their exponent apart, so
    that none of them can overflow or vanish.
    """
    if not coefficient and not weight:
        return True
    of_coefficient, one = math.frexp(coefficient)
    of_weight, two = math.frexp(weight)
    of_scale, three = math.frexp(scale)
    with np.errstate(over="ignore", under="ignore"):
        if not weight:
            # It vanished, which takes a product of at most half the least number.
            units = np.ldexp(abs(of_coefficient) * of_scale, one + three + 1074)
            return bool(units <= 0.5 * (1 + _SAME))
        if not coefficient:
            units = np.ldexp(abs(of_weight) / of_scale, two - three + 1074)
            return bool(units <= 0.5 * (1 + _SAME))
        ratio = np.ldexp(of_coefficient * of_scale / of_weight, one + three - two)
        # Whether numbers that round to these two can have a ratio of 1.
        first, second = 0.5 * (_LEAST / abs(coefficient)), 0.5 * (_LEAST / abs(weight))
        return bool(
            ratio * (1 - first) <= (1 + second) * (1 + _SAME)
            and ratio * (1 + first) >= (1 - second) * (1 - _SAME)
        )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class PenaltySelection(Immutable):
    """The penalty chosen on a validation tail, and what all candidates scored."""

    penalty: float
    """The largest of those whose mean squared error is within 1e-12 relative of
    the smallest, which is a rule about the squared ratio of two root errors."""
    errors: Mapping[float, float]
    """*Root* mean squared error (RMSE) on the tail by candidate, in the order they
    were given; stored as a read-only copy. 0 stands for no error at all: a positive
    one is reported as at least 5e-324, the smallest positive float.

    Errors below about 4e-308 have fewer digits than others. `penalty` was chosen
    before they were rounded, so it only has to be possible given that each of them
    is off by up to 5e-324."""

    __hash__ = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.errors, Mapping):
            raise ValueError(f"errors must be a mapping, not {self.errors!r}")
        errors = {}
        for candidate, value in self.errors.items():
            error = check_float("error", value)
            if not 0 <= error < math.inf:
                raise ValueError(f"errors must be finite and non-negative, not {error}")
            errors[_check_penalty("candidate", candidate)] = error
        penalty = _check_penalty("penalty", self.penalty)
        if penalty not in errors:
            raise ValueError(f"penalty {penalty} is not one of the candidates")
        if not _can_be_best(penalty, errors):
            raise ValueError(f"penalty {penalty} does not have the smallest error")
        object.__setattr__(self, "penalty", penalty)
        object.__setattr__(self, "errors", MappingProxyType(errors))


_Parts: TypeAlias = tuple[int, float]
"""A number that may be out of the range of a float: exponent and mantissa, as in
``mantissa * 2**exponent``. The mantissa is at least 0.5, so that positive numbers
are in order; or it is 0."""


def _best_penalty(errors: Mapping[float, _Parts]) -> float:
    """The largest penalty whose squared error ties with the smallest one."""
    exact = [penalty for penalty, (_, mantissa) in errors.items() if not mantissa]
    if exact:
        return max(exact)
    power, smallest = min(errors.values())
    # Squares of ratios, since those of the errors can overflow or vanish.
    return max(
        penalty
        for penalty, (exponent, mantissa) in errors.items()
        if exponent - power <= 1
        and math.ldexp(mantissa / smallest, exponent - power) ** 2 <= 1 + _TIE
    )


def _can_be_best(penalty: float, errors: Mapping[float, float]) -> bool:
    """Whether the penalty wins by errors that round to the given ones."""
    smallest = min(errors.values())
    if not smallest or smallest >= 2 * _TINY:
        # Nothing was lost by rounding the smallest ones.
        parts = {p: math.frexp(error)[::-1] for p, error in errors.items()}
        return penalty == _best_penalty(parts)
    # In units of the least number, of which each may be off by one.
    units = {p: error / _LEAST for p, error in errors.items()}
    least, tie = min(units.values()), math.sqrt(1 + _TIE)
    if units[penalty] - 1 > tie * (least + 1):
        return False
    return not any(
        other > penalty and size + 1 <= tie * (least - 1) for other, size in units.items()
    )


# Arguments


def _check_penalty(name: str, value: Any) -> float:
    number = check_float(name, value)
    if not 0 <= number < math.inf:
        raise ValueError(f"{name} must be finite and at least 0, not {number}")
    return number + 0.0  # Turns -0.0 into 0.0.


def _check_penalties(values: Any) -> tuple[float, ...]:
    # Sets and mappings have no order that means anything, generators may not end.
    if isinstance(values, np.ndarray):
        check_plain_array("penalties", values)
        ordered = values.ndim == 1
    else:
        ordered = isinstance(values, Sequence)
        ordered &= not isinstance(values, str | bytes | bytearray | memoryview)
    if not ordered:
        raise ValueError(f"penalties must be a sequence of numbers, not {values!r}")
    candidates = tuple(_check_penalty("penalty", value) for value in values)
    if not candidates:
        raise ValueError("penalties must have at least one candidate")
    if len(set(candidates)) != len(candidates):
        raise ValueError("penalties must be distinct")
    return candidates


def _check_rcond(value: Any) -> float | None:
    if value is None:
        return None
    number = check_float("rcond", value)
    if not 0 <= number < 1:
        raise ValueError(f"rcond must be at least 0 and below 1, not {number}")
    return number


def _check_dataset(dataset: object) -> AlphaDataset:
    if not isinstance(dataset, AlphaDataset):
        raise ValueError(f"models are fitted to an AlphaDataset, not {dataset!r}")
    return dataset


# Solving


def _check_row_count(rows: int, columns: int) -> None:
    if rows < columns + 1:
        raise ValueError(
            f"{columns} features and an intercept need at least {columns + 1} "
            f"training rows, not {rows}"
        )


class _Standardization:
    """How the first `rows` rows of a dataset are standardized.

    Used are the columns that vary, each once. A constant one carries no
    information beside the intercept and gets the weight 0. Columns that repeat
    another one exactly are merged with it: k copies of z are ``sqrt(k) z`` in a
    rotated basis, whose weight they then share equally. That is the solution of
    smallest norm whatever the cutoff for singular values, and the ridge one.

    Means are in two parts, of which the second is what rounding has left of the
    first. It matters for a large offset.

    The target is in units of ``1 / y_unit``, which is not 1 only for tiny targets:
    their mean and all that is solved with them would have few digits otherwise.
    """

    mean: _Floats
    rest: _Floats
    scale: _Floats
    y_mean: float
    y_rest: float
    y_unit: float

    def __init__(
        self,
        dataset: AlphaDataset,
        rcond: float | None,
        rows: int,
        largest: _Floats,
        varies: npt.NDArray[np.bool_],
        first: npt.NDArray[np.intp],
    ):
        """`first` has the number of the first column that equals each column."""
        self._dataset, self._rcond, self._rows = dataset, rcond, rows
        self._columns = len(largest)
        self._varies = varies
        self.used = np.unique(first[varies])
        self._places = np.searchsorted(self.used, first[varies])
        copies = np.bincount(self._places, minlength=len(self.used))
        self.stretch: _Floats = np.sqrt(copies)
        self._largest = largest[self.used]

    def set(
        self,
        mean: _Floats,
        rest: _Floats,
        scale: _Floats,
        y_mean: float,
        y_rest: float,
        y_unit: float = 1.0,
    ) -> None:
        """Means and standard deviations of the used columns, and the mean of
        ``y * y_unit``."""
        self.mean, self.rest, self.scale = mean, rest, scale
        self.y_mean, self.y_rest, self.y_unit = y_mean, y_rest, y_unit

    @property
    def rows(self) -> int:
        return self._rows

    def solver_noise(self, singular_values: _Floats) -> float:
        """Size of a singular value that rounding in the solver can explain."""
        if not len(singular_values):
            return 0.0
        return _EPS * max(self._rows, self._columns) * float(singular_values[0])

    def cutoffs(self, singular_values: _Floats, Vt: _Floats) -> _Floats:
        """What each singular value, largest first, has to exceed to count."""
        if self._rcond is not None:
            largest = singular_values[0] if len(singular_values) else 0.0
            return np.full(len(singular_values), self._rcond * largest)
        # Values are stored to within a rounding error, which centring makes large
        # compared to what is left. This is its size, in units of eps.
        noise = self._largest / self.scale * self.stretch
        # A direction v has the singular value |Zv|. Errors of Z change it by up to
        # sqrt(n) * eps * sum(|v_j| * noise_j).
        data = _EPS * math.sqrt(self._rows) * (np.abs(Vt) @ noise)
        cutoffs: _Floats = np.maximum(self.solver_noise(singular_values), data)
        return cutoffs

    def fit(
        self,
        solution: _Floats,
        divisor: float,
        singular_values: _Floats,
        rank: int,
        penalty: float,
    ) -> LinearFit:
        """The result, from ``solution / divisor``, the weights of the used columns.

        They are not divided beforehand, because the quotient can be too small for
        a float when the coefficients are not. Nor is the unit of the target taken
        out beforehand.
        """
        columns, places, varies = self._columns, self._places, self._varies
        weights, coefficients = np.zeros(columns), np.zeros(columns)
        centres, scales, rest = np.zeros(columns), np.ones(columns), np.zeros(columns)
        centres[varies], scales[varies] = self.mean[places], self.scale[places]
        rest[varies] = self.rest[places]
        shared = (solution / self.stretch)[places]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            unit = self.y_unit
            weights[varies] = _quotient(shared, divisor, unit)
            coefficients[varies] = _quotient(shared, divisor, unit, scales[varies])
            # `centres` lack what rounding has left of the mean.
            slopes = coefficients, weights, scales
            level = (self.y_mean + self.y_rest) / unit
            level -= float(_times_slope(rest, *slopes).sum())
            intercept = level - float(_times_slope(centres, *slopes).sum())
        finite = np.isfinite(coefficients).all() and np.isfinite(weights).all()
        if not (finite and math.isfinite(level) and math.isfinite(intercept)):
            raise ValueError("the coefficients are too large for a float")
        padded = np.zeros(columns)
        padded[: len(singular_values)] = singular_values
        return LinearFit(
            intercept=intercept,
            coefficients=coefficients,
            level=level,
            centres=centres,
            scales=scales,
            weights=weights,
            penalty=penalty,
            singular_values=padded,
            rank=rank,
            feature_names=self._dataset.feature_names,
            spec=self._dataset.spec,
            n_obs=self._rows,
        )


def _standardize(
    dataset: AlphaDataset, rcond: float | None, rows: int
) -> _Standardization:
    """Computes everything from the rows themselves."""
    X = dataset.X[:rows]
    # Values near the limits of a float overflow to infinity, or to NaN from
    # there. That is an error of its own below, so no warnings are needed.
    with np.errstate(over="ignore", invalid="ignore"):
        low, high = X.min(axis=0), X.max(axis=0)
        largest, varies = _size_and_variation(low, high)
        first = np.arange(X.shape[1])
        first[varies] = np.flatnonzero(varies)[:1]
        _split_unequal(first, X)
        data = _Standardization(dataset, rcond, rows, largest, varies, first)
        size = len(data.used)
        means, rests, scales = np.zeros(size), np.zeros(size), np.ones(size)
        scratch = np.empty(rows)
        for place, column in enumerate(data.used):
            means[place], rests[place] = _centre(X[:, column], scratch)
            # Scaled in two steps, so that no square can overflow or vanish.
            peak = _largest(scratch)
            scratch /= peak
            deviation = math.sqrt(np.square(scratch, out=scratch).mean())
            # The product vanishes if the peak is one of the least numbers.
            scales[place] = peak * deviation or peak
        y = dataset.y[:rows]
        y_unit = _TARGET_UNIT if _largest(y) < _SMALL_TARGET else 1.0
        y_mean, y_rest = _centre(np.multiply(y, y_unit, out=scratch), scratch)
        finite = math.isfinite(_largest(scratch))
    if not (finite and np.isfinite(scales).all()):
        raise ValueError("the training data are too large to be standardized")
    data.set(means, rests, scales, y_mean, y_rest, y_unit)
    return data


def _reduce(dataset: AlphaDataset, data: _Standardization) -> tuple[_Floats, _Floats]:
    """R and Q'y of ``Z = QR``, with Z the standardized matrix.

    Goes through the rows block by block and keeps only R, so neither Z nor Q
    ever exists as a whole. y is an additional column: what the reflections
    make of it is Q'y.
    """
    X, y, width = dataset.X, dataset.y, len(data.used) + 1
    size = max(_BLOCK, width)
    # Each block is stacked below the R of the rows before it.
    stack = np.empty((width + min(size, data.rows), width))
    above = 0
    for start in range(0, data.rows, size):
        rows = slice(start, min(start + size, data.rows))
        below = above + rows.stop - rows.start
        Z = stack[above:below]
        np.take(X[rows], data.used, axis=1, out=Z[:, :-1], mode="clip")
        Z[:, :-1] -= data.mean
        Z[:, :-1] -= data.rest
        Z[:, :-1] /= data.scale
        Z[:, :-1] *= data.stretch
        np.multiply(y[rows], data.y_unit, out=Z[:, -1])
        Z[:, -1] -= data.y_mean
        Z[:, -1] -= data.y_rest
        R = np.linalg.qr(stack[:below], mode="r")
        above = len(R)
        stack[:above] = R
    return _split_target(stack[:width])


def _split_target(R: _Floats) -> tuple[_Floats, _Floats]:
    """Separates R and Q'y, given the triangle of a matrix whose last column is y."""
    size = R.shape[1] - 1
    return R[:size, :size].copy(), R[:size, -1].copy()


def _size_and_variation(
    low: _Floats, high: _Floats
) -> tuple[_Floats, npt.NDArray[np.bool_]]:
    """Largest absolute value of each column, and whether it is not constant."""
    largest = np.maximum(np.abs(low), np.abs(high))
    return largest, high - low > _CONSTANT * largest


def _split_unequal(first: npt.NDArray[np.intp], X: _Floats) -> None:
    """Updates `first`, the first equal column of each column, by the rows of X.

    Columns that were equal so far are grouped by their exact values in one block
    of rows after the other. So each value is looked at once, however many columns
    there are, and not at all once a column differs from all others.
    """
    leaders: dict[int, list[int]] = {}
    for column, leader in enumerate(first.tolist()):
        leaders.setdefault(leader, []).append(column)
    groups = list(leaders.values())
    start, size = 0, 64
    while start < len(X) and (groups := [group for group in groups if len(group) > 1]):
        block = X[start : start + size]
        start, size = start + size, min(4 * size, max(_BLOCK, 64))
        parts: list[list[int]] = []
        for group in groups:
            same: dict[bytes, list[int]] = {}
            for column in group:
                # Adding 0 turns -0.0 into 0.0, which it is equal to.
                values = (block[:, column] + 0.0).tobytes()
                same.setdefault(values, []).append(column)
            for part in same.values():
                first[part] = part[0]
            parts.extend(same.values())
        groups = parts


def _centre(values: _Floats, out: _Floats) -> tuple[float, float]:
    """Writes the values without their mean to `out`; returns the mean in two parts."""
    mean = float(values.mean())
    np.subtract(values, mean, out=out)
    # What rounding has left of the mean, which matters for a large offset.
    rest = float(out.mean())
    out -= rest
    return mean, rest


def _largest(values: _Floats) -> float:
    """The largest absolute value, without an array for all of them."""
    low, high = np.min(values), np.max(values)
    return max(float(high), -float(low))


def _quotient(values: _Floats, *divisors: float | _Floats) -> _Floats:
    """``values / divisors[0] / ...``, rounded to the range of a float only once."""
    mantissa, exponent = np.frexp(values)
    for divisor in divisors:
        part, power = np.frexp(divisor)
        mantissa = mantissa / part
        exponent = exponent - power
    result: _Floats = np.ldexp(mantissa, exponent)
    return result


def _slope_is_precise(coefficient: Any, weight: Any) -> Any:
    """Whether to use a coefficient, and not the weight and the scale.

    The one that is not too small for all of its digits, or the one with more."""
    return np.abs(coefficient) >= np.minimum(np.abs(weight), _TINY)


def _times_slope(
    values: _Floats, coefficients: _Floats, weights: _Floats, scales: _Floats
) -> _Floats:
    """``values * coefficients``, or ``values * weights / scales`` where the
    coefficient is too small for a float but the product may not be."""
    result: _Floats = np.where(
        _slope_is_precise(coefficients, weights),
        values * coefficients,
        _scaled_product(values, weights, scales),
    )
    return result


def _scaled_product(
    values: _Floats, weight: float | _Floats, scale: float | _Floats, power: int = 0
) -> _Floats:
    """``values * weight / scale * 2**power``, in which only the result can overflow
    or vanish."""
    mantissa, exponent = np.frexp(values)
    of_weight, one = np.frexp(weight)
    of_scale, two = np.frexp(scale)
    result: _Floats = np.ldexp(
        mantissa * (of_weight / of_scale), exponent + (one - two + power)
    )
    return result


class _Decomposition:
    """``Z = QR`` and ``R = U S V'``, which solve for any number of penalties.

    Z has the singular values and V of R. They are computed once, so the rank and
    every solution follow from the same numbers.
    """

    def __init__(self, data: _Standardization, R: _Floats, target: _Floats):
        self._data, self._R, self._target = data, R, target
        U, self._values, self._Vt = np.linalg.svd(R)
        self._projected = U.T @ target
        self._cutoffs = data.cutoffs(self._values, self._Vt)
        self._counted = self._values > self._cutoffs
        self._rank = int(self._counted.sum())

    def is_sensitive(self) -> bool:
        """Whether another way to round could give another result: another rank, or
        noticeably different weights in a direction that hardly varies."""
        noise = self._data.solver_noise(self._values)
        near = np.abs(self._values - self._cutoffs) <= noise / 2
        # The largest one comes first.
        weak = self._counted & (self._values < _WEAK * self._values[:1])
        return bool((near | weak).any())

    def ridge(self, penalty: float) -> LinearFit:
        """The ridge solution; the minimum-norm least squares one for penalty 0."""
        # Singular values that count as zero are left out for every penalty. An
        # exact zero contributes nothing, whereas its rounding error would be
        # blown up by a tiny penalty.
        values, rows = self._values[self._counted], self._data.rows
        # s / (s^2 + n * penalty), with a large penalty taken out as a divisor so
        # that its product with n cannot overflow. Neither can a square vanish.
        divisor = max(penalty, 1.0)
        with np.errstate(over="ignore", invalid="ignore"):
            shrunk = 1 / (values / divisor + rows * (penalty / divisor) / values)
            solution = self._Vt[self._counted].T @ (
                shrunk * self._projected[self._counted]
            )
        return self._fit(solution, divisor, penalty)

    def least_squares(self) -> LinearFit:
        """The solution of ``R b = Q'y``, or of smallest norm if there are several."""
        R, target = self._R, self._target
        if self._rank < len(R):
            return self.ridge(0.0)
        solution = np.zeros(len(R))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for row in reversed(range(len(R))):
                known = R[row, row + 1 :] @ solution[row + 1 :]
                solution[row] = (target[row] - known) / R[row, row]
        return self._fit(solution, 1.0, 0.0)

    def _fit(self, solution: _Floats, divisor: float, penalty: float) -> LinearFit:
        return self._data.fit(solution, divisor, self._values, self._rank, penalty)


def _decompose(
    dataset: AlphaDataset, rcond: float | None, rows: int
) -> _Decomposition:
    """Of the first `rows` rows, all of which are read."""
    _check_row_count(rows, len(dataset.feature_names))
    data = _standardize(dataset, rcond, rows)
    return _Decomposition(data, *_reduce(dataset, data))


def _predict(fit: LinearFit, X: _Floats, out: _Floats, scratch: _Floats) -> None:
    """Writes one prediction per row of X to `out`; `scratch` has the same shape.

    Adds up column by column instead of calling a matrix product, whose rounding
    can depend on the number of rows. So a row always gets the very same value.
    """
    out[:] = fit.level
    parameters = zip(
        *(values.tolist() for values in (fit.centres, fit.scales, fit.weights)),
        fit.coefficients.tolist(),
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for column, (centre, scale, weight, coefficient) in enumerate(parameters):
            if not weight and not coefficient:
                continue
            values, precise = X[:, column], _slope_is_precise(coefficient, weight)
            # Next to a smaller centre, no difference can round to infinity.
            if precise and abs(centre) < 2.0**970:
                np.subtract(values, centre, out=scratch)
                scratch *= coefficient
            else:
                # Halved, which costs nothing but digits far below the centre's.
                power = int(abs(centre) >= 2.0**970)
                np.subtract(
                    np.ldexp(values, -power), math.ldexp(centre, -power), out=scratch
                )
                if precise:
                    weight, scale = coefficient, 1.0
                scratch[:] = _scaled_product(scratch, weight, scale, power)
            out += scratch
    if not np.isfinite(out).all():
        raise ValueError("a prediction, or a term of it, is too large for a float")


def _root_mean_square(values: _Floats) -> _Parts:
    """Of at least one finite value; overwrites them. Never out of range."""
    largest = _largest(values)
    if not largest:
        return 0, 0.0
    # Divided by a power of 2, which is exact.
    exponent = math.frexp(largest)[1]
    np.ldexp(values, -exponent, out=values)
    root = math.sqrt(np.square(values, out=values).mean())
    mantissa, shift = math.frexp(min(root, math.ldexp(largest, -exponent)))
    return exponent + shift, mantissa


def _root_mean_square_difference(
    one: _Floats, other: _Floats, scratch: _Floats
) -> _Parts:
    """Of ``one - other``, whose terms may be too large for a float; the values
    themselves are finite. Overwrites `other` and `scratch`."""
    with np.errstate(over="ignore"):
        np.subtract(one, other, out=scratch)
    if math.isfinite(_largest(scratch)):
        return _root_mean_square(scratch)
    # Halves of two floats have a difference that is one. What halving takes from
    # the least numbers is nothing next to the term that was too large.
    np.multiply(one, 0.5, out=scratch)
    other *= 0.5
    scratch -= other
    exponent, mantissa = _root_mean_square(scratch)
    return exponent + 1, mantissa


def _reported(error: _Parts) -> float:
    """The error as a float, which is 0 only if it is exactly 0."""
    exponent, mantissa = error
    return max(math.ldexp(mantissa, exponent), _LEAST) if mantissa else 0.0


def select_penalty(
    dataset: AlphaDataset,
    penalties: Penalties,
    *,
    validation_size: int,
    embargo: int = 0,
    rcond: float | None = None,
) -> PenaltySelection:
    """Chooses the penalty that predicts the end of the dataset best.

    The last `validation_size` rows are the validation tail. Every candidate is
    fitted to the rows whose label was known when the tail began: it ends more than
    `embargo` source rows before the tail, and at an earlier timestamp. Candidates
    are scored by their mean squared error on the tail. The smallest error wins; of
    those within 1e-12 relative of it, the largest penalty.

    The `errors` of the result are *root* mean squared errors (RMSE), in the unit of
    the target. The rule is the same for them: a candidate ties if the square of the
    ratio of its RMSE to the smallest one is at most ``1 + 1e-12``. They are compared
    before they are rounded to floats, so that tiny ones cannot tie by vanishing.

    `penalties` is a sequence of numbers or a one-dimensional array.

    Raises ValueError for invalid arguments, and if there are too few rows to fit
    or to validate.
    """
    _check_dataset(dataset)
    candidates = _check_penalties(penalties)
    size = check_int("validation_size", validation_size, 1)
    gap = check_int("embargo", embargo, 0)
    cutoff = _check_rcond(rcond)
    return _select(
        dataset,
        len(dataset),
        candidates,
        size,
        gap,
        lambda known: _decompose(dataset, cutoff, known),
    )


def _select(
    dataset: AlphaDataset,
    rows: int,
    candidates: tuple[float, ...],
    size: int,
    gap: int,
    decompose: Callable[[int], _Decomposition],
) -> PenaltySelection:
    """`select_penalty` for the first `rows` rows. No later one has any influence:
    their labels end after the tail begins, so they never count as known."""
    if size >= rows:
        raise ValueError(f"a validation tail of {size} rows leaves none of {rows} to fit")
    tail = rows - size
    known = count_known(
        dataset, int(dataset.source_indices[tail]), int(dataset.timestamps_ns[tail]), gap
    )
    needed = len(dataset.feature_names) + 1
    if known < needed:
        raise ValueError(
            f"only {known} rows have a label that was known before the validation "
            f"tail; fitting needs {needed}"
        )
    decomposition = decompose(known)
    X, y = dataset.X[tail:rows], dataset.y[tail:rows]
    predictions, scratch = np.empty(size), np.empty(size)
    errors = {}
    for penalty in candidates:
        _predict(decomposition.ridge(penalty), X, predictions, scratch)
        exponent, mantissa = _root_mean_square_difference(y, predictions, scratch)
        if exponent > _MAX_EXPONENT:
            raise ValueError(f"the validation error of penalty {penalty} is not finite")
        errors[penalty] = exponent, mantissa
    return PenaltySelection(
        penalty=_best_penalty(errors),
        errors={penalty: _reported(error) for penalty, error in errors.items()},
    )


# Expanding windows


_LARGE = 2.0**900
"""Beyond this, or below its inverse, rows are not reduced in their own units."""
_WEAK = 1e-6
"""Ratio of singular values below which expanding fits read all rows again. The
rounding of a solver counts for up to about ``eps / ratio`` in predictions."""


class _RunningTriangle:
    """The leading rows of a dataset, reduced to numbers that new rows can update.

    These are R of the *centred* columns and y in their own units, the means, the
    extremes, and which columns are equal. Two sets of m and n rows with means
    a and b are centred about their common mean by one more row, since

        C'C = A'A + B'B + m n / (m + n) (b - a)'(b - a)

    where A, B and C are centred. So the R of C is that of ``[A; B; the row]``, and
    A can be replaced by its own R. No raw value is ever squared or added up, so an
    offset costs no digits. Dividing columns of R by standard deviations, which are
    the norms of these columns, gives the R of the standardized rows.

    EXPERIMENTAL, with the defects that `ExpandingFits` states.
    """

    def __init__(self, dataset: AlphaDataset):
        width = len(dataset.feature_names) + 1
        self._dataset = dataset
        self.rows = 0
        self._R = np.empty((0, width))
        self._mean, self._rest = np.zeros(width), np.zeros(width)
        self._low, self._high = np.full(width, math.inf), np.full(width, -math.inf)
        self._first = np.zeros(width - 1, dtype=np.intp)

    def update(self, rows: int) -> None:
        """Adds the rows up to `rows`. None of the later ones is read."""
        while self.rows < rows:
            stop = min(self.rows + _BLOCK, rows)
            part = slice(self.rows, stop)
            self._add(self._dataset.X[part], self._dataset.y[part])
            self.rows = stop

    def _add(self, X: _Floats, y: _Floats) -> None:
        above, new = len(self._R), len(X)
        # Contiguous columns, whose sums NumPy adds up pairwise.
        stack = np.empty((above + 1 + new, len(self._mean)), order="F")
        stack[:above] = self._R
        block = stack[above + 1 :]
        block[:, :-1], block[:, -1] = X, y
        np.minimum(self._low, block.min(axis=0), out=self._low)
        np.maximum(self._high, block.max(axis=0), out=self._high)
        _split_unequal(self._first, X)
        if not self._in_range(upper_only=True):
            return  # Never again: the extremes only grow.
        mean = block.mean(axis=0)
        block -= mean
        rest = block.mean(axis=0)
        block -= rest
        if not self.rows:
            # So that the difference is 0, and nothing of the rest is rounded away.
            self._mean, self._rest = mean, rest
        difference = (mean - self._mean) + (rest - self._rest)
        total = self.rows + new
        stack[above] = difference * math.sqrt(self.rows / total * new)
        self._R = np.linalg.qr(stack, mode="r")
        # The sum of both parts, and exactly what is left of it after rounding.
        change = self._rest + difference * (new / total)
        moved = self._mean + change
        back = moved - self._mean
        self._rest = (self._mean - (moved - back)) + (change - back)
        self._mean = moved

    def _in_range(self, upper_only: bool = False) -> bool:
        largest = np.maximum(np.abs(self._low), np.abs(self._high))
        fine = largest <= _LARGE
        if not upper_only:
            fine &= (largest >= 1 / _LARGE) | (largest == 0)
        return bool(fine.all())

    def target_mean(self) -> float | None:
        """Of y, or None if it cannot be told from this state."""
        if not self._in_range():
            return None
        mean = float(self._mean[-1] + self._rest[-1])
        return min(max(mean, float(self._low[-1])), float(self._high[-1]))

    def decompose(self, rcond: float | None) -> _Decomposition | None:
        """Of all rows so far; None if only the rows themselves can tell."""
        if not self._in_range():
            return None
        largest, varies = _size_and_variation(self._low[:-1], self._high[:-1])
        data = _Standardization(
            self._dataset, rcond, self.rows, largest, varies, self._first
        )
        used = data.used
        M = np.empty((len(self._R), len(used) + 1))
        M[:, :-1], M[:, -1] = self._R[:, used], self._R[:, -1]
        # As in `_standardize`: no square can overflow or vanish.
        peak = np.abs(M[:, :-1]).max(axis=0)
        if not peak.all():
            return None
        M[:, :-1] /= peak
        deviation = np.sqrt(np.square(M[:, :-1]).sum(axis=0) / self.rows)
        M[:, :-1] /= deviation
        M[:, :-1] *= data.stretch
        data.set(
            self._mean[used],
            self._rest[used],
            peak * deviation,
            float(self._mean[-1]),
            float(self._rest[-1]),
        )
        # A selection of the columns of a triangle is not one itself.
        R = np.linalg.qr(M, mode="r")
        decomposition = _Decomposition(data, *_split_target(R))
        return None if decomposition.is_sensitive() else decomposition


class ExpandingFits:
    """Fits built-in models to more and more leading rows of one dataset.

    EXPERIMENTAL, and off by default in `run_walk_forward`. Every row is reduced once
    for the fits, and once more for the selections of penalties, whose rows end
    earlier. A model is meant to get the same result as from `fit` with these rows
    alone, up to rounding. Two defects are known (RFC 0003 section 1.9):

    - rank mismatch with repeated singular values: their singular vectors are
      arbitrary, and with them the default cutoffs, so another rank can result;
    - penalty selection at the rounding noise floor: if the validation errors of the
      candidates are nothing but rounding, another penalty can win.

    Either can change predictions completely, and neither is noticed. All rows are
    read again, as by `fit`, in the cases that are recognized:

    - if values are above 2^900 or, in a whole column, below 2^-900;
    - if rounding could decide whether a singular value counts as zero, that is if
      it is within ``eps * max(n, p) / 2`` times the largest one of its cutoff;
    - if a singular value that counts is below 1e-6 times the largest one;
    - if there are fewer rows than in a fit before.
    """

    def __init__(self, dataset: AlphaDataset):
        self._dataset = dataset
        self._whole = _RunningTriangle(dataset)
        self._known = _RunningTriangle(dataset)
        self.rereads = 0
        """How many times all rows had to be read again."""

    def fit(self, model: "_LinearModel", rows: int) -> None:
        """Fits the model to the first `rows` rows, without copying them."""
        model._result = model._solve_expanding(self, rows)

    def target_mean(self, rows: int) -> float | None:
        """Mean target of the rows of the last fit; None if it is not known."""
        return self._whole.target_mean() if self._whole.rows == rows else None

    def decompose(self, rcond: float | None, rows: int) -> _Decomposition:
        return self._decompose(self._whole, rcond, rows)

    def select(
        self,
        rows: int,
        candidates: tuple[float, ...],
        size: int,
        gap: int,
        rcond: float | None,
    ) -> PenaltySelection:
        return _select(
            self._dataset,
            rows,
            candidates,
            size,
            gap,
            lambda known: self._decompose(self._known, rcond, known),
        )

    def _decompose(
        self, state: _RunningTriangle, rcond: float | None, rows: int
    ) -> _Decomposition:
        _check_row_count(rows, len(self._dataset.feature_names))
        if rows >= state.rows:
            state.update(rows)
            decomposition = state.decompose(rcond)
            if decomposition is not None:
                return decomposition
        self.rereads += 1
        return _decompose(self._dataset, rcond, rows)


# Models


class _LinearModel:
    """What the models share: everything but how the coefficients are found.

    `fit` replaces the result instead of changing it. A deep copy has a fit of its
    own, with its own arrays and spec; what else a model holds are plain numbers,
    strings and tuples of them, which cannot change.
    """

    _name: str
    _result: LinearFit | None = None

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        twin = copy.copy(self)
        if self._result is not None:
            # The constructor copies the arrays. Copying only the fit would share
            # their bytes.
            spec = copy.deepcopy(self._result.spec, memo)
            twin._result = replace(self._result, spec=spec)
        return twin

    def _solve(self, dataset: AlphaDataset) -> LinearFit:
        raise NotImplementedError

    def _solve_expanding(self, fits: ExpandingFits, rows: int) -> LinearFit:
        raise NotImplementedError

    @property
    def result(self) -> LinearFit:
        """The current fit; RuntimeError if there is none."""
        if self._result is None:
            raise RuntimeError("the model has not been fitted")
        return self._result

    def fit(self, dataset: AlphaDataset) -> Self:
        """Fits the model to all rows and returns it.

        Raises ValueError unless there are more rows than features. A fit that
        fails leaves the previous one as it was.
        """
        self._result = self._solve(_check_dataset(dataset))
        return self

    def predict(self, features: FeatureMatrix) -> SignalResult:
        """Predicts every row from that row and the fit alone.

        Raises RuntimeError before the first fit, and ValueError unless the
        features are those of the training data, in the same order.
        """
        fit = self.result
        if not isinstance(features, FeatureMatrix):
            raise ValueError(f"models predict a FeatureMatrix, not {features!r}")
        check_same_features(
            features.feature_names, features.spec, fit.feature_names, fit.spec
        )
        predictions = np.empty(len(features))
        _predict(fit, features.X, predictions, np.empty(len(features)))
        return SignalResult(
            predictions=predictions,
            timestamps_ns=features.timestamps_ns,
            source_indices=features.source_indices,
            spec=features.spec,
            model_name=self._name,
            metadata={"penalty": fit.penalty, "rank": fit.rank, "n_obs": fit.n_obs},
        )


@final
class OlsModel(_LinearModel):
    """Ordinary least squares.

    Both solvers reduce the standardized data to a triangle by QR. Then ``"qr"``
    substitutes backwards, while ``"svd"`` uses singular values.

    Singular values at or below `rcond` times the largest count as zero. The default
    is ``eps * max(n, p)``, and more for combinations of columns that vary little
    compared to their values: what is left of these may be rounding errors. If any
    singular value counts as zero, both solvers return the solution with the
    smallest norm in standardized units. Columns that are equal always share their
    weight equally, even with ``rcond=0``.
    """

    _name = "ols"

    def __init__(
        self, *, solver: Literal["qr", "svd"] = "qr", rcond: float | None = None
    ):
        self._solver = check_name("solver", solver)
        if self._solver not in ("qr", "svd"):
            raise ValueError(f"solver must be 'qr' or 'svd', not {solver!r}")
        self._rcond = _check_rcond(rcond)

    def _solve(self, dataset: AlphaDataset) -> LinearFit:
        return self._finish(_decompose(dataset, self._rcond, len(dataset)))

    def _solve_expanding(self, fits: ExpandingFits, rows: int) -> LinearFit:
        return self._finish(fits.decompose(self._rcond, rows))

    def _finish(self, decomposition: _Decomposition) -> LinearFit:
        if self._solver == "svd":
            return decomposition.ridge(0.0)
        return decomposition.least_squares()


@final
class RidgeModel(_LinearModel):
    """Least squares with a penalty on the weights of the standardized columns.

    Minimizes ``mean((y - b0 - Z b)^2) + penalty * sum(b^2)``. The mean keeps a
    penalty comparable between training sets of different size.
    """

    _name = "ridge"

    def __init__(self, *, penalty: float, rcond: float | None = None):
        self._penalty = _check_penalty("penalty", penalty)
        self._rcond = _check_rcond(rcond)

    def _solve(self, dataset: AlphaDataset) -> LinearFit:
        return _decompose(dataset, self._rcond, len(dataset)).ridge(self._penalty)

    def _solve_expanding(self, fits: ExpandingFits, rows: int) -> LinearFit:
        return fits.decompose(self._rcond, rows).ridge(self._penalty)


@final
class SelectedRidgeModel(_LinearModel):
    """Ridge regression that chooses its penalty within the training data.

    `fit` calls `select_penalty` and then fits the winner to all training rows.
    The choice is in ``result.penalty`` and in the metadata of predictions.
    """

    _name = "selected_ridge"

    def __init__(
        self,
        *,
        penalties: Penalties,
        validation_size: int,
        embargo: int = 0,
        rcond: float | None = None,
    ):
        self._penalties = _check_penalties(penalties)
        self._validation_size = check_int("validation_size", validation_size, 1)
        self._embargo = check_int("embargo", embargo, 0)
        self._rcond = _check_rcond(rcond)

    def _solve(self, dataset: AlphaDataset) -> LinearFit:
        selection = select_penalty(
            dataset,
            self._penalties,
            validation_size=self._validation_size,
            embargo=self._embargo,
            rcond=self._rcond,
        )
        decomposition = _decompose(dataset, self._rcond, len(dataset))
        return decomposition.ridge(selection.penalty)

    def _solve_expanding(self, fits: ExpandingFits, rows: int) -> LinearFit:
        selection = fits.select(
            rows, self._penalties, self._validation_size, self._embargo, self._rcond
        )
        return fits.decompose(self._rcond, rows).ridge(selection.penalty)
