"""Linear regression by QR and SVD (RFC 0003 section 1.6).

Neither forms ``X'X``, which would square the condition number. All models work on
standardized columns. They predict with these, and also report coefficients in
original units.

Known limitation: take a column and the same one plus 1e6, no penalty, and an explicit
`rcond` below what rounding leaves of their difference. The condition number is then about
6e10, and no float64 solver meets the limits of RFC 0004 for weights and for the
objective. The rank and predictions are within its tolerance table, but the weights of
these two columns mean nothing. The default `rcond` drops the difference. See RFC 0004,
appendix J9.
"""

import copy
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Self, TypeAlias, final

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
_TIE_FACTOR = math.sqrt(1 + _TIE)
"""The same for their roots, as a factor."""
_FLOOR = 8
"""Root mean squared errors up to this many units of rounding count as equal. A unit
is ``sqrt(p + 1) * eps`` times the root mean square of the targets."""
_WIDTH = 4
"""By how many units of rounding a validation error may be off."""
_TURN = 4
"""The bound for the angle between what two reductions of the same rows drop, in units of
``eps * max(n, p)`` times the largest singular value over the gap at the cutoff."""
_WEIGHT_TOLERANCE = 1e-10
"""Relative difference of weights that is allowed for well-conditioned columns."""
_BLOCK = 16_384
"""Rows that are standardized and reduced at a time."""
_EPS = float(np.finfo(np.float64).eps)
_MAX_EXPONENT = int(np.finfo(np.float64).maxexp)
"""Of a finite float, as `math.frexp` gives it."""
_TINY = float(np.finfo(np.float64).tiny)
"""Smallest number with full precision."""
_LEAST = math.ulp(0.0)
"""Smallest number above 0. Below `_TINY`, all are multiples of it."""
_VANISHING = Fraction(1, 2**1200)
"""Below every positive error and noise floor, before they are rounded to floats."""
_PIECE = 512
"""Rows that are gathered at a time where they are read in another order."""
_SMALL = 2.0**-900
"""Columns and targets that are all below this are multiplied by `_SMALL_UNIT` before
anything is computed. Their means and deviations would lose digits otherwise."""
_SMALL_UNIT = 2.0**1000
"""A power of 2, so that nothing but the exponent changes."""
_HUGE = 2.0**900
"""Values above this are added up in units of `_HUGE_UNIT`."""
_HUGE_UNIT = 2.0**64
"""More than there can be rows, so that no sum of so many floats overflows."""
_MOST_ROWS = 2**63 - 1
"""More than any array can have."""
_NO_EXPONENT = -(2**13)
"""Stands for that of 0: far below those of all products of three floats."""
_CANCELLED = 26
"""How many binary digits of a leverage may cancel. Beyond that, a selection of penalties
is ambiguous.

This compares two root sums of squares over the validation tail: that of the entries of
``V'z / S``, and that of the same entries if all terms they are sums of are taken
absolute. Rounding is off by at most about ``(p + 8) * eps / 2`` times the latter. So up
to a quotient of ``2^26``, the leverage is right to ``(p + 8) * 2^-27``, which is at least
20 significant bits for up to 120 columns. The factor 4 of the width needs far fewer.

It is no less than that because terms also cancel without any large values: next to a
weak direction, a row along a strong one gives a quotient of up to ``sqrt(p)`` times the
condition number. Up to ``1 / _WEAK``, about 2^20, that must not count as doubt."""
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
    """Training standard deviation of each column; 1 for constant columns. One below
    2.3e-308 is rounded to fewer digits than were used to fit, and is at least
    5e-324. That one stands for deviations from ``sqrt(n_obs - 1) / n_obs`` times as much,
    which is the smallest there is for so many floats that are not all equal."""
    weights: npt.NDArray[np.float64]
    """Coefficients of the standardized columns, shape (p,). Also 0 if below the
    range of a float; `coefficients` can still have the relationship then."""
    penalty: float
    """Of the ridge regression; 0 for ordinary least squares."""
    singular_values: npt.NDArray[np.float64]
    """Of the standardized training matrix, shape (p,), largest first. Constant
    columns and repetitions of a column add an exact 0 each."""
    rank: int
    """Number of independent directions whose weights were fitted. With an explicit
    `rcond`, that is how many of the `singular_values` are above the cutoff. By
    default, it is decided on columns in units of their rounding errors, see
    `OlsModel`, so it can be smaller than the number of singular values that look
    large enough by themselves."""
    feature_names: tuple[str, ...]
    spec: FeatureSpec
    """Of the training data, including target and horizon."""
    n_obs: int
    """Number of training rows, below 2^63."""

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
        rows = check_int("n_obs", self.n_obs, columns + 1, _MOST_ROWS)
        object.__setattr__(self, "n_obs", rows)
        self._check_units()

    def _check_units(self) -> None:
        """Raises ValueError unless both sets of parameters are the same model."""
        parameters = zip(
            self.coefficients.tolist(), self.weights.tolist(), self.scales.tolist()
        )
        if not all(_same_slope(*numbers, self.n_obs) for numbers in parameters):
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
            with np.errstate(under="ignore"):
                parts = np.ldexp(parts, -exponent)
                rounding = float(np.ldexp(len(parts) * _LEAST, -exponent))
            allowed = 1e-12 * float(np.abs(parts).sum()) + rounding
            if abs(float(parts.sum())) > allowed:
                raise ValueError(
                    "intercept must be level - sum(coefficients * centres)"
                )


def _same_slope(coefficient: float, weight: float, scale: float, rows: int) -> bool:
    """Whether the first is ``weight / scale``, but for rounding.

    A fit rounds three numbers independently: a weight w, a deviation d, and ``w / d``.
    So this is whether there are a w and a d that round to the given ones and whose
    quotient does too. Each is off by a few eps of itself, and by up to half of `_LEAST`
    where it is that small, also if it has vanished.

    The least scale stands for smaller deviations too, but not for any. All floats are
    multiples of `_LEAST`, and n whole numbers that are not all equal have a variance of
    at least ``(n - 1) / n^2``, namely if a single one differs by 1. So d is at least
    ``sqrt(n - 1) / n`` times `_LEAST`.

    Products and quotients keep their exponent apart, so that none of them can overflow
    or vanish.
    """
    if not coefficient and not weight:
        return True
    of_coefficient, one = math.frexp(coefficient)
    of_weight, two = math.frexp(weight)
    of_scale, three = math.frexp(scale)
    # The numbers that round to this scale, relative to it.
    above = 1 + 0.5 * (_LEAST / scale)
    below = 2 - above if scale > _LEAST else math.sqrt(rows - 1) / rows
    with np.errstate(over="ignore", under="ignore"):
        if not weight:
            # It vanished, which takes a product of at most half the least number.
            least = abs(of_coefficient) * (1 - 0.5 * (_LEAST / abs(coefficient)))
            units = np.ldexp(least * (of_scale * below), one + three + 1074)
            return bool(units <= 0.5 * (1 + _SAME))
        if not coefficient:
            least = abs(of_weight) * (1 - 0.5 * (_LEAST / abs(weight)))
            units = np.ldexp(least / (of_scale * above), two - three + 1074)
            return bool(units <= 0.5 * (1 + _SAME))
        ratio = np.ldexp(of_coefficient * of_scale / of_weight, one + three - two)
        # Whether numbers that round to these two can have a ratio of 1.
        first, second = 0.5 * (_LEAST / abs(coefficient)), 0.5 * (_LEAST / abs(weight))
        return bool(
            ratio * below * (1 - first) <= (1 + second) * (1 + _SAME)
            and ratio * above * (1 + first) >= (1 - second) * (1 - _SAME)
        )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class PenaltySelection(Immutable):
    """The penalty chosen on a validation tail, and what all candidates scored.

    A candidate ties with the smallest error if its own is at most
    ``max(smallest * sqrt(1 + 1e-12), noise_floor)``. The largest penalty that ties is
    chosen. The numbers here are rounded to floats, but the choice was made before
    that. So `penalty` only has to be possible: there have to be errors and a floor
    that round to the given ones and by which this rule selects it.
    """

    _added_fields: ClassVar[Mapping[str, object]] = MappingProxyType({"noise_floor": 0.0})

    penalty: float
    """The largest of those that tie with the smallest error."""
    errors: Mapping[float, float]
    """*Root* mean squared error (RMSE) on the tail by candidate, in the order they
    were given; stored as a read-only copy. 0 stands for no error at all: a positive
    one is reported as at least 5e-324, the smallest positive float. Errors below
    about 4e-308 have fewer digits than others."""
    noise_floor: float = 0.0
    """Errors up to this are treated as rounding and all tie, in the unit of
    `errors`. A positive one is reported as at least 5e-324. 0 means that no floor is
    known, or that all targets were 0: then only errors within the relative tolerance
    tie."""

    __hash__ = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.errors, Mapping):
            raise ValueError(f"errors must be a mapping, not {self.errors!r}")
        errors = {}
        for candidate, value in self.errors.items():
            error = check_float("error", value)
            if not 0 <= error < math.inf:
                raise ValueError(f"errors must be finite and non-negative, not {error}")
            number = _check_penalty("candidate", candidate)
            # Different integers can be the same float.
            if number in errors:
                raise ValueError("candidates must be distinct")
            errors[number] = error
        penalty = _check_penalty("penalty", self.penalty)
        if penalty not in errors:
            raise ValueError(f"penalty {penalty} is not one of the candidates")
        floor = _check_penalty("noise_floor", self.noise_floor)
        if not _can_be_best(penalty, errors, floor):
            raise ValueError(f"penalty {penalty} does not have the smallest error")
        object.__setattr__(self, "penalty", penalty)
        object.__setattr__(self, "errors", MappingProxyType(errors))
        object.__setattr__(self, "noise_floor", floor)


_Parts: TypeAlias = tuple[int, float]
"""A number that may be out of the range of a float: exponent and mantissa, as in
``mantissa * 2**exponent``. The mantissa is at least 0.5, so that positive numbers
are in order; or it is 0."""
_ZERO: _Parts = (0, 0.0)


def _exact(number: _Parts) -> Fraction:
    exponent, mantissa = number
    return Fraction(mantissa) * Fraction(2) ** exponent


def _best_penalty(errors: Mapping[float, _Parts], floor: _Parts = _ZERO) -> float:
    """The largest penalty whose error ties with the smallest one.

    Errors up to the floor tie as well. An exact 0 is one of them, and nothing more.
    """
    exact = {penalty: _exact(error) for penalty, error in errors.items()}
    limit = max(min(exact.values()) * Fraction(_TIE_FACTOR), _exact(floor))
    return max(penalty for penalty, error in exact.items() if error <= limit)


def _is_ambiguous(
    errors: Mapping[float, _Parts], winner: float, floor: _Parts, width: Fraction
) -> bool:
    """Whether another penalty than the winner could win if each error were off by up
    to `width`, independently of the others.

    That is so if the winner can drop out of the tie, or if a larger penalty can join
    it. One that drops out does so next to the lowest error of another candidate, and
    one that joins does so next to the highest errors of all others. What is ambiguous
    for a width is so for every larger one.
    """
    if len(errors) == 1:
        return False
    exact, least = {key: _exact(error) for key, error in errors.items()}, _exact(floor)
    low = {penalty: max(error - width, Fraction(0)) for penalty, error in exact.items()}
    high = {penalty: error + width for penalty, error in exact.items()}
    factor = Fraction(_TIE_FACTOR)
    lowest = min(error for penalty, error in low.items() if penalty != winner)
    if high[winner] > max(factor * lowest, least):
        return True
    # The candidate itself need not be left out here: if its highest error is the
    # smallest one, its lowest is below those of all others anyway.
    limit = max(factor * min(high.values()), least)
    return any(low[penalty] <= limit for penalty in errors if penalty > winner)


def _rounded_from(value: float) -> tuple[Fraction, Fraction]:
    """The least and the largest number that a reported one can stand for.

    That is half the distance to the next float on either side, which differs at
    powers of 2. Only 0 stands for 0, so the least positive float stands for all that
    is smaller too.
    """
    exact = Fraction(value)
    if not value:
        return exact, exact
    above = exact + Fraction(math.ulp(value)) / 2
    if value == _LEAST:
        return _VANISHING, above
    return (exact + Fraction(math.nextafter(value, 0.0))) / 2, above


def _can_be_best(penalty: float, errors: Mapping[float, float], floor: float) -> bool:
    """Whether the penalty wins by some errors and a floor that round to the given
    ones.

    The best case for it is its own least error, and the largest errors of all larger
    penalties, which must not tie. The limit of ties can then be anything between its
    values for the least and the largest errors of the smaller penalties and floors. It
    has to be somewhere from the penalty's own error to below those of larger ones.
    """
    factor = Fraction(_TIE_FACTOR)
    ranges = {other: _rounded_from(error) for other, error in errors.items()}
    own = ranges[penalty][0]
    smaller = [ends for other, ends in ranges.items() if other < penalty]
    larger = [high for other, (_, high) in ranges.items() if other > penalty]
    least, most = (
        max(factor * min([own, *(ends[side] for ends in smaller)]), limit)
        for side, limit in enumerate(_rounded_from(floor))
    )
    return own <= most and all(max(own, least) < high for high in larger)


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
    their mean and all that is solved with them would have few digits otherwise. The
    same holds for each used column and its number in `units`. Means, deviations and
    largest values are in these units.
    """

    units: _Floats
    mean: _Floats
    rest: _Floats
    scale: _Floats
    y_mean: float
    y_rest: float
    y_unit: float
    order: npt.NDArray[np.intp] | None = None
    """In which the rows are read, see `_order_of_rows`; None for the order in time."""
    _y_size: _Parts | None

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
        # Sorted once, so that the columns of each place are next to each other.
        columns = np.flatnonzero(varies)[np.argsort(self._places, kind="stable")]
        ends = np.cumsum(copies)
        self._merged = tuple(
            (place, columns[ends[place] - copies[place] : ends[place]])
            for place in np.flatnonzero(copies > 1).tolist()
        )
        """Of each used column that stands for several: its place, and their numbers."""

    def set(
        self,
        mean: _Floats,
        rest: _Floats,
        scale: _Floats,
        y_mean: float,
        y_rest: float,
        y_unit: float = 1.0,
        y_size: _Parts | None = None,
        units: _Floats | None = None,
    ) -> None:
        """Means and standard deviations of the used columns times `units`, the mean of
        ``y * y_unit``, and the root mean square of y if it is known already."""
        self.units = np.ones(len(self.used)) if units is None else units
        self._largest = self._largest * self.units
        self.mean, self.rest, self.scale = mean, rest, scale
        self.y_mean, self.y_rest, self.y_unit = y_mean, y_rest, y_unit
        self._y_size = y_size

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def columns(self) -> int:
        """Of the dataset, not only those that are used."""
        return self._columns

    @property
    def rcond(self) -> float | None:
        return self._rcond

    def places(self, start: int, stop: int) -> npt.NDArray[np.intp]:
        """Where the rows are that are read as number `start` to `stop`."""
        return np.arange(start, stop) if self.order is None else self.order[start:stop]

    @property
    def y_size(self) -> _Parts:
        """Root mean square of the targets as they are, neither centred nor in the
        unit of `y_mean`. Only selections of penalties need it, so the targets are
        not read for it before."""
        if self._y_size is None:
            total, scratch = _ZERO, np.empty(min(_BLOCK, self._rows))
            for start in range(0, self._rows, _BLOCK):
                stop = min(start + _BLOCK, self._rows)
                y = self._dataset.y[self.places(start, stop)]
                total = _add_squares(total, y, scratch[: len(y)])
            self._y_size = _root_of_mean(total, self._rows)
        return self._y_size

    def solver_noise(self, singular_values: _Floats) -> float:
        """Size of a singular value that rounding in the solver can explain."""
        if not len(singular_values):
            return 0.0
        return _EPS * max(self._rows, self._columns) * float(singular_values[0])

    def standardize_rows(
        self, X: _Floats, rows: npt.NDArray[np.intp], out: _Floats
    ) -> None:
        """Writes the used columns of the rows with the given numbers to `out`, in
        standardized units. No others are gathered, and each in small pieces, so there
        is no copy of them but `out`."""
        used = self.used.tolist()
        for start in range(0, len(rows), _PIECE):
            piece = rows[start : start + _PIECE]
            into = out[start : start + _PIECE]
            for place, column in enumerate(used):
                into[:, place] = X[piece, column]
        self._scale(out)

    def _scale(self, out: _Floats) -> None:
        self._centre(out)
        out /= self.scale
        out *= self.stretch

    def _centre(self, out: _Floats) -> None:
        out *= self.units
        out += 0.0  # Turns -0.0 into 0.0: reflections look at the sign of a zero.
        out -= self.mean
        out -= self.rest

    def standardize_new(
        self, X: _Floats, out: _Floats, sizes: _Floats
    ) -> npt.NDArray[np.intp]:
        """Writes the used columns of all rows of X to `out`, in standardized units. These
        rows are not among those of the fit, so columns that were equal need not be. Each
        has an equal share of the merged weight, so the merged value is their sum, divided
        by `stretch` instead of multiplied.

        `sizes` gets the same from the absolute values of all columns. It is larger than
        the absolute value of `out` where merged columns cancel, and tells by how much.

        Returns a power of 2 for each column, at most 0, by which both still have to be
        multiplied. Without it, small values could vanish when they are divided.
        """
        np.take(X, self.used, axis=1, out=out, mode="clip")
        self._centre(out)
        np.abs(out, out=sizes)
        summed, factors = [], self.stretch.copy()
        for place, columns in self._merged:
            differs = np.zeros(len(X), dtype=np.bool_)
            for column in columns[1:]:
                differs |= X[:, column] != X[:, columns[0]]
            if not differs.any():
                continue
            summed.append((place, ~differs, differs))
            factors[place] = 1.0
            total, size = np.zeros(len(X)), np.zeros(len(X))
            for column in columns:
                values = X[:, column] * self.units[place]
                values -= self.mean[place]
                values -= self.rest[place]
                total += values
                size += np.abs(values, out=values)
            out[differs, place] = total[differs]
            sizes[differs, place] = size[differs]
        # Differences of floats never vanish, but their quotients can.
        powers = _exponents(sizes) - np.frexp(self.scale)[1]
        powers = np.minimum(powers, 0)
        for result in (out, sizes):
            if powers.any():
                np.ldexp(result, -powers, out=result)
            result /= self.scale
            result *= factors
            for place, equal, differs in summed:
                column, stretch = result[:, place], self.stretch[place]
                np.multiply(column, stretch, out=column, where=equal)
                np.divide(column, stretch, out=column, where=differs)
        return powers

    def error_noise(self) -> _Parts:
        """Size of a validation error that rounding can explain: one eps of the
        targets for each column and the intercept, which add up like noise."""
        return _multiplied(self.y_size, math.sqrt(self._columns + 1) * _EPS)

    def noise_scales(self, singular_values: _Floats) -> _Floats:
        """What rounding can do to each used column, in units of eps, given the
        singular values of all of them, largest first.

        Values are stored to within a rounding error, which centring makes large
        compared to what is left: this is `noise`. A direction v has the singular
        value |Zv|, which such errors change by up to sqrt(n) * eps *
        sum(|v_j| * noise_j). That is at most eps times the norm of v in these
        scales, thanks to the root of p. The solver adds errors to all columns alike.
        """
        noise = self._largest / self.scale * self.stretch
        data = math.sqrt(self._columns) * math.sqrt(self._rows) * noise
        solver = max(self._rows, self._columns) * singular_values[:1]
        scales: _Floats = np.maximum(data, solver)
        return scales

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
        units = np.ones(columns)
        units[varies] = self.units[places]
        tiny = np.flatnonzero(units != 1)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            centres[varies] = self.mean[places]
            centres /= units
            # Including what rounding to the range of a float has taken, in `units`.
            rest[varies] = self.mean[places] - centres[varies] * units[varies]
            rest[varies] += self.rest[places]
            deviations = self.scale[places]
            scales[varies] = np.maximum(deviations / units[varies], _LEAST)
            shared = (solution / self.stretch)[places]
            unit = self.y_unit
            weights[varies] = _quotient(shared, divisor, unit)
            divisors: list[float | _Floats] = [divisor, unit, deviations]
            if len(tiny):
                divisors.append(1 / units[varies])
            coefficients[varies] = _quotient(shared, *divisors)
            # `centres` lack what rounding has left of the mean.
            slopes = coefficients, weights, scales
            level = (self.y_mean + self.y_rest) / unit
            lacking = _times_slope(rest, *slopes)
            if len(tiny):
                # Next to a tiny deviation, the coefficient is never the one that
                # vanished.
                lacking[tiny] = _scaled_product(
                    rest[tiny], coefficients[tiny], units[tiny]
                )
            level -= float(lacking.sum())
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
    dataset: AlphaDataset, rcond: float | None, rows: int, _canonical: bool = True
) -> _Standardization:
    """Computes everything from the rows themselves, in an order of their own.

    Raises ValueError if one of them is not finite, which no `AlphaDataset` allows:
    NaN has no place in an order, and would look like a constant column.
    """
    X, y = dataset.X[:rows], dataset.y[:rows]
    # Values near the limits of a float overflow to infinity, or to NaN from
    # there. That is an error of its own below, so no warnings are needed. Squares that
    # vanish next to larger ones do no harm.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # Both pass NaN on, so there is no need to look for it separately.
        low, high = X.min(axis=0), X.max(axis=0)
        largest, varies = _size_and_variation(low, high)
        if not (np.isfinite(largest).all() and math.isfinite(_largest(y))):
            raise ValueError("the training data must be finite, without NaN")
        first = np.arange(X.shape[1])
        first[varies] = np.flatnonzero(varies)[:1]
        _split_unequal(first, X)
        data = _Standardization(dataset, rcond, rows, largest, varies, first)
        order = _order_of_rows(X, y) if _canonical else np.arange(rows)
        data.order = order
        size = len(data.used)
        means, rests, scales = np.zeros(size), np.zeros(size), np.ones(size)
        units = np.where(largest[data.used] < _SMALL, _SMALL_UNIT, 1.0)
        scratch = np.empty(rows)
        for place, column in enumerate(data.used):
            # In pieces: gathering all of a column at once would copy it first.
            for start in range(0, rows, _PIECE):
                piece = order[start : start + _PIECE]
                scratch[start : start + _PIECE] = X[piece, column]
            scratch *= units[place]
            # No need to turn -0.0 into 0.0 here: with a number other than 0 among them,
            # the signs of zeros change neither a sum nor a square.
            means[place], rests[place] = _centre(scratch)
            # Scaled in two steps, so that no square can overflow or vanish.
            peak = _largest(scratch)
            scratch /= peak
            scales[place] = peak * math.sqrt(np.square(scratch, out=scratch).mean())
        y_unit = _SMALL_UNIT if _largest(y) < _SMALL else 1.0
        np.take(y, order, out=scratch, mode="clip")
        scratch *= y_unit
        # The same holds here. If all targets are zeros, both parts of the mean add up to
        # 0.0, whatever the signs.
        y_mean, y_rest = _centre(scratch)
        finite = math.isfinite(_largest(scratch))
    if not (finite and np.isfinite(scales).all()):
        raise ValueError("the training data are too large to be standardized")
    data.set(means, rests, scales, y_mean, y_rest, y_unit, units=units)
    return data


def _reduce(dataset: AlphaDataset, data: _Standardization) -> tuple[_Floats, _Floats]:
    """R and Q'y of ``Z = QR``, with Z the standardized matrix.

    Goes through the rows block by block and keeps only R, so neither Z nor Q
    ever exists as a whole. y is an additional column: what the reflections
    make of it is Q'y. A block has the columns that are used and no others, and the QR
    needs up to two more arrays of its size.

    The rounding errors of R depend on the order of the rows. With nearly collinear
    columns and large residuals, they can change validation errors by far more than
    the width that RFC 0004 allows for. So the rows come in `_order_of_rows`.
    """
    X, y, width = dataset.X, dataset.y, len(data.used) + 1
    size = max(_BLOCK, width)
    # Each block is stacked below the R of the rows before it.
    stack = np.empty((width + min(size, data.rows), width))
    above = 0
    for start in range(0, data.rows, size):
        stop = min(start + size, data.rows)
        rows, below = data.places(start, stop), above + stop - start
        Z = stack[above:below]
        data.standardize_rows(X, rows, Z[:, :-1])
        np.multiply(y[rows], data.y_unit, out=Z[:, -1])
        Z[:, -1] += 0.0
        Z[:, -1] -= data.y_mean
        Z[:, -1] -= data.y_rest
        R = np.linalg.qr(stack[:below], mode="r")
        above = len(R)
        stack[:above] = R
    return _split_target(stack[:width])


def _row_keys(X: _Floats, y: _Floats) -> npt.NDArray[np.uint64]:
    """A number for each row that depends on its values only. Different rows have
    different ones, but for coincidences of 64 bits."""
    keys = np.zeros(len(X), dtype=np.uint64)
    factor, half, part = (np.uint64(n) for n in (0x9E3779B97F4A7C15, 32, 29))
    for start in range(0, len(X), _BLOCK):
        rows = slice(start, start + _BLOCK)
        key = keys[rows]
        for values in (y[rows], *X[rows].T):
            # Adding 0 turns -0.0 into 0.0, which it is equal to.
            key ^= (values + 0.0).view(np.uint64)
            # Round numbers differ in their upper bits only, which are moved down
            # before the product moves them up again.
            key ^= key >> half
            key *= factor
            key ^= key >> part
    return keys


def _order_of_rows(X: _Floats, y: _Floats) -> npt.NDArray[np.intp]:
    """An order that depends on the values of the rows, and not on the order they have.
    All of them have to be finite.

    This canonical order is the mechanism behind the invariance that RFC 0004 asks for
    (Done 1): "bit-identical on the named golden and property-test data families, and
    within the RFC tolerance table for all other inputs, with ambiguous cases forcing a
    full refit". `OlsModel` says what that means. Rows that differ in the sign of a zero
    only have an arbitrary order, so -0.0 has to be turned into 0.0 where they are read.

    For a fixed number of columns, it takes ``O(n log n)``. The work space is the
    index array that is returned, one key per row, and a few columns of one block of
    rows; if keys collide, also a second index array and what `numpy.lexsort` needs for
    one column at a time. The rows themselves are never copied.
    """
    keys = _row_keys(X, y)
    # Not stable: rows with the same values can be exchanged.
    order = np.argsort(keys)
    for start in range(0, len(order), _BLOCK):
        rows = order[start : start + _BLOCK + 1]
        block = keys[rows]
        tied = np.flatnonzero(block[1:] == block[:-1])
        if not len(tied):
            continue
        one, other = rows[tied], rows[tied + 1]
        # One column at a time, so that no rows are copied.
        columns = (X[:, column] for column in range(X.shape[1]))
        if any(
            (values[one] != values[other]).any()
            for values in itertools.chain((y,), columns)
        ):
            # Different rows with the same key hardly ever exist. If there are any, all
            # rows are sorted by their values instead, among which both zeros are equal.
            return np.lexsort((*X.T, y))
    return order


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


def _centre(values: _Floats) -> tuple[float, float]:
    """Takes the mean out of the values; returns it in two parts."""
    mean = _mean(values)
    values -= mean
    # What rounding has left of the mean, which matters for a large offset.
    rest = _mean(values)
    values -= rest
    return mean, rest


def _mean(values: _Floats) -> float:
    """The mean, also if a sum of some of the values would overflow. So whether there
    is a result does not depend on their order."""
    if not _largest(values) > _HUGE:
        return float(values.mean())
    # Divided by a power of 2, which is exact but for numbers that are nothing next to
    # the largest one.
    return float((values / _HUGE_UNIT).mean()) * _HUGE_UNIT


def _largest(values: _Floats) -> float:
    """The largest absolute value, without an array for all of them."""
    low, high = np.min(values), np.max(values)
    return max(float(high), -float(low))


def _exponents(values: _Floats) -> npt.NDArray[np.intp]:
    """Of the largest value in each column, as `math.frexp` gives it; `_NO_EXPONENT` for
    a column of zeros. None may be negative."""
    peaks = values.max(axis=0)
    return np.where(peaks == 0, _NO_EXPONENT, np.frexp(peaks)[1]).astype(np.intp)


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


def _decompose_triangle(R: _Floats) -> tuple[_Floats, _Floats, _Floats]:
    """U, the singular values and V' of the standardized columns."""
    U, values, Vt = np.linalg.svd(R)
    return U, values, Vt


def _decompose_scaled(
    R: _Floats, scales: _Floats
) -> tuple[_Floats, _Floats, _Floats]:
    """U, the singular values and V' of R with each column divided by its scale."""
    U, values, Vt = np.linalg.svd(R / scales)
    return U, values, Vt


def _refine_dropped(
    basis: _Floats, R: _Floats, scales: _Floats, U: _Floats, values: _Floats, Vt: _Floats
) -> _Floats:
    """The basis of what is dropped, in standardized units, without the rounding
    errors that very different scales have magnified.

    U, values and Vt are those of the scaled columns that count. A singular vector is
    precise to about eps, but dividing it by its scales makes the errors next to a
    small scale large compared to the entries next to a large one. In exact
    arithmetic, R times a dropped direction is orthogonal to U. What is left there
    tells which part of the directions that count has to be taken out.

    This and the second `_complement` that follows it cost ``O(p^3)`` once per
    decomposition that drops a direction, whatever the number of rows.
    """
    part = (U.T @ (R @ basis)) / values[:, None]
    refined: _Floats = basis - (Vt.T / scales[:, None]) @ part
    return refined


def _complement(dropped: _Floats) -> tuple[_Floats, _Floats]:
    """Orthonormal bases of the span of the given columns, and of all that is
    orthogonal to them.

    A complete QR by Householder reflections continues the first to one of the whole
    space, however different the sizes of the entries are.
    """
    Q = np.linalg.qr(dropped, mode="complete")[0]
    count = dropped.shape[1]
    return Q[:, :count], Q[:, count:]


def _decompose_retained(
    R: _Floats, W: _Floats
) -> tuple[_Floats, _Floats, _Floats]:
    """U, the singular values and V' of R within the span of W."""
    U, values, Vt = np.linalg.svd(R @ W, full_matrices=False)
    return U, values, Vt


class _Decomposition:
    """``Z = QR`` and ``R W = U S V'``, which solve for any number of penalties.

    W is an orthonormal basis of the weights that count, the identity if all do. The
    rank and every solution follow from the same W, so they cannot disagree.

    By default, W comes from R with its columns divided by their `noise_scales`. A
    singular value of that matrix counts if it is above eps. These values do not
    depend on the order of the rows but for rounding, not even if some are equal and
    their singular vectors arbitrary. The scaled matrix decides only which directions
    are dropped. Solving with it would minimize the norm of the scaled weights, so
    the solution is found in standardized units within W.

    That takes one SVD if all directions count, and one more by default to find that
    out. If some of R are dropped by default, but not all, a third one is of R W, and
    there are two complete QR decompositions: one of what is dropped, and one more
    after `_refine_dropped`. If all are dropped, there is only the first of these QRs.
    All of them are of matrices with at most p rows and columns. Constant columns and
    repetitions of a column are not in R, so they do not count as dropped here.

    With an explicit `rcond`, singular values of R itself count if they are above
    `rcond` times the largest one, and W has their right singular vectors.
    """

    ambiguous_rank: bool
    """Whether rounding could decide the rank: a singular value is next to the cutoff
    of the rule in force."""
    ambiguous_penalty: bool = False
    """Whether rounding could decide which penalty was selected with this
    decomposition."""

    def __init__(self, data: _Standardization, R: _Floats, target: _Floats):
        self._data, self._R, self._target = data, R, target
        U, self._values, Vt = _decompose_triangle(R)
        spread = 1.0
        if data.rcond is None:
            scales = data.noise_scales(self._values)
            left, decisive, right = _decompose_scaled(R, scales)
            cutoff, band = _EPS, _EPS / 2
        else:
            decisive = self._values
            cutoff = data.rcond * float(decisive[:1].sum())
            band = data.solver_noise(decisive) / 2
        self.ambiguous_rank = bool((np.abs(decisive - cutoff) <= band).any())
        self._rank = rank = int((decisive > cutoff).sum())
        if data.rcond is not None or rank == len(R):
            # R W has the singular values of R that count, and the same vectors. The
            # values are sorted, so those that count come first.
            self._retained, self._basis = self._values[:rank], Vt[:rank].T
            self._projected = (U.T @ target)[:rank]
        else:
            spread = float(scales.max() / scales.min())
            basis, W = _complement(right[rank:].T / scales[:, None])
            self._basis = W
            self._retained, self._projected = np.zeros(0), np.zeros(0)
            if rank:
                parts = left[:, :rank], decisive[:rank], right[:rank]
                _, W = _complement(_refine_dropped(basis, R, scales, *parts))
                U, self._retained, Vt = _decompose_retained(R, W)
                self._basis, self._projected = W @ Vt.T, U.T @ target
        self._uncertain_basis = self._can_turn(decisive, spread)

    def _can_turn(self, values: _Floats, spread: float) -> bool:
        """Whether another way to reduce the rows could retain noticeably different
        directions, although as many: those on both sides of the cutoff are too close.

        `values` are the singular values that decide the rank, of a matrix A. The
        solver may be off by ``e = eps * max(n, p) * s_1`` in A, of which the band
        around an explicit cutoff is half. Two reductions then differ by up to 2 e. By
        Wedin's theorem, the angle between what they retain has a sine of at most
        ``2 e / (gap - 2 e)``, with ``gap = s_r - s_(r + 1)``. That is at most
        ``4 e / gap`` if the gap is at least 4 e. For a smaller one, the latter is above 1
        and far beyond the tolerance anyway. So the constant is 4.

        By default, A is R with its columns divided by their scales. Householder
        reflections are off by as much relative to every single column, so the same
        holds for A. Going back to standardized units magnifies a small angle by up to
        `spread`, the ratio of the largest to the smallest scale.

        Such an angle moves weights by as much relative to their size, and in addition
        by as much of what the target has along the dropped directions. The bound must
        not exceed the tolerance for well-conditioned columns. It is made of ratios of
        singular values only: neither the units of the features nor the target, and so
        not its unit either, have any influence. It does not cover a target that is
        almost entirely along what is dropped, whose weights are tiny in comparison.
        """
        rank = self._rank
        if not 0 < rank < len(values):
            return False
        gap = float(values[rank - 1] / values[0] - values[rank] / values[0])
        size = max(self._data.rows, self._data.columns)
        return not _TURN * _EPS * size * spread <= _WEIGHT_TOLERANCE * gap

    def is_sensitive(self) -> bool:
        """Whether the rows themselves have to tell, because a rule flags this result:
        rounding could decide the rank, or which directions it stands for; or a
        direction that counts hardly varies, so that its weight is imprecise.

        That is not all that can make two ways to reduce the rows differ. In
        particular, rounding of many updates can add up to more than any of these
        rules allows for.
        """
        if self.ambiguous_rank or self._uncertain_basis:
            return True
        values = self._retained
        return bool(len(values) and values[-1] < _WEAK * values[0])

    def ridge(self, penalty: float) -> LinearFit:
        """The ridge solution; the minimum-norm least squares one for penalty 0."""
        # Directions that do not count are left out for every penalty. An exact
        # zero contributes nothing, whereas its rounding error would be
        # blown up by a tiny penalty.
        values, rows = self._retained, self._data.rows
        # s / (s^2 + n * penalty), with a large penalty taken out as a divisor so
        # that its product with n cannot overflow. Neither can a square vanish.
        divisor = max(penalty, 1.0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            shrunk = 1 / (values / divisor + rows * (penalty / divisor) / values)
            solution = self._basis @ (shrunk * self._projected)
        return self._fit(solution, divisor, penalty)

    def least_squares(self) -> LinearFit:
        """The solution of ``R b = Q'y``, or of smallest norm if there are several."""
        R, target = self._R, self._target
        if self._rank < len(R):
            return self.ridge(0.0)
        solution = np.zeros(len(R))
        with np.errstate(all="ignore"):
            for row in reversed(range(len(R))):
                known = R[row, row + 1 :] @ solution[row + 1 :]
                solution[row] = (target[row] - known) / R[row, row]
        return self._fit(solution, 1.0, 0.0)

    def error_noise(self) -> _Parts:
        """Size of a validation error that rounding can explain."""
        return self._data.error_noise()

    def error_width(self, X: _Floats) -> Fraction | None:
        """By how much rounding can change the validation error of any penalty on the
        given rows; None if that is not finite, or if too many digits of it cancel, see
        `_CANCELLED`. Reads no other rows than these.

        With z a standardized row, S and V those of the directions that count, w the
        weights without a penalty, and y the targets of the fit, it is 4 eps times the
        larger of

        - ``sqrt(p + 1) * rms(y)``, for the rounding of the predictions;
        - ``L * max(s_1 |w|, |y|)``, for an error of w, with L the root mean square of
          ``|S^-1 V'z|`` over the rows.
        """
        data, values = self._data, self._retained
        noise = _exact(self.error_noise())
        if not len(values):
            return _WIDTH * noise
        with np.errstate(all="ignore"):
            leverage = self._leverage(X)
            # In a unit of its own, so that the quotients stay in range.
            exponent = math.frexp(_largest(self._projected))[1]
            weights = np.ldexp(self._projected, -exponent) / values
            power, length = _add_squares(_ZERO, weights, np.empty(len(values)))
        if not (math.isfinite(leverage[1]) and math.isfinite(length)):
            return None
        size = _exact(_root_of_mean((power + 2 * exponent, length), 1))
        size *= Fraction(float(values[0])) / Fraction(data.y_unit)
        targets = _exact(_multiplied(data.y_size, math.sqrt(data.rows)))
        weighed = _exact(_root_of_mean(leverage, len(X))) * max(size, targets)
        return _WIDTH * max(noise, Fraction(_EPS) * weighed)

    def _leverage(self, X: _Floats) -> _Parts:
        """Sum of ``|S^-1 V'z|^2`` over the rows z; not finite if z is not, or if large
        terms cancel and leave too few digits.

        That can happen within a sum of merged columns and between columns. Both are
        added up as usual, and once more with all terms taken absolute, which bounds the
        rounding errors of the first sum.

        If all terms are small, both are computed in units of a power of 2 near the
        largest term. So a term can vanish only next to a much larger one, and a sum of 0
        with terms that are not is never taken for a row of zeros.
        """
        directions = self._basis / self._retained
        reach = _exponents(np.abs(directions).T)
        size, total, terms = min(_BLOCK, len(X)), _ZERO, _ZERO
        Z = np.empty((size, len(directions)))
        sizes = np.empty_like(Z)
        products = np.empty((size, directions.shape[1]))
        scaled = np.empty_like(directions)
        for start in range(0, len(X), size):
            rows = X[start : start + size]
            count = len(rows)
            product = products[:count]
            powers = self._data.standardize_new(rows, Z[:count], sizes[:count])
            unit = min(int((_exponents(sizes[:count]) + powers + reach).max()), 0)
            if unit < _NO_EXPONENT / 2:
                continue  # All terms are 0.
            np.ldexp(directions, (powers - unit)[:, None], out=scaled)
            np.matmul(Z[:count], scaled, out=product)
            total = _add_squares(total, product, product, unit)
            np.abs(scaled, out=scaled)
            np.matmul(sizes[:count], scaled, out=product)
            terms = _add_squares(terms, product, product, unit)
        return (0, math.nan) if _cancels(terms, total) else total

    def _fit(self, solution: _Floats, divisor: float, penalty: float) -> LinearFit:
        return self._data.fit(solution, divisor, self._values, self._rank, penalty)


def _decompose(
    dataset: AlphaDataset, rcond: float | None, rows: int, _canonical: bool = True
) -> _Decomposition:
    """Of the first `rows` rows, all of which are read."""
    _check_row_count(rows, len(dataset.feature_names))
    # What vanishes is nothing next to what it is added to, or a result that is too
    # small for a float. Neither is an error, whatever NumPy is told to do about it.
    with np.errstate(under="ignore"):
        data = _standardize(dataset, rcond, rows, _canonical)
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


def _multiplied(number: _Parts, factor: float) -> _Parts:
    """The product with a float that is neither huge nor tiny."""
    exponent, mantissa = number
    if not mantissa:
        return _ZERO
    product, shift = math.frexp(mantissa * factor)
    return exponent + shift, product


def _add_squares(
    total: _Parts, values: _Floats, scratch: _Floats, shift: int = 0
) -> _Parts:
    """The total and the sum of squares of at least one value times ``2**shift``, never
    out of range; `scratch` has the shape of the values and may be the same array.

    The mantissa is not finite if one of the values is not.
    """
    largest = _largest(values)
    if not math.isfinite(largest) or not math.isfinite(total[1]):
        return 0, math.nan
    if not largest:
        return total
    # Divided by a power of 2, which is exact. What vanishes next to the largest one
    # is nothing in the sum, whatever NumPy is told to do about it.
    exponent = math.frexp(largest)[1]
    with np.errstate(under="ignore"):
        np.ldexp(values, -exponent, out=scratch)
        added = float(np.square(scratch, out=scratch).sum())
    exponent += shift
    power, mantissa = total
    if not mantissa:
        power = 2 * exponent
    unit = max(power, 2 * exponent)
    added = math.ldexp(added, 2 * exponent - unit)
    mantissa, carry = math.frexp(math.ldexp(mantissa, power - unit) + added)
    return unit + carry, mantissa


def _cancels(terms: _Parts, total: _Parts) -> bool:
    """Whether more than `_CANCELLED` binary digits are lost, given the sums of squares
    with all terms taken absolute and as they are. True if one is not finite."""
    if not (math.isfinite(terms[1]) and math.isfinite(total[1])):
        return True
    return _exact(terms) > _exact(total) * Fraction(2) ** (2 * _CANCELLED)


def _root_of_mean(total: _Parts, count: int) -> _Parts:
    """Root mean square of so many values, given the sum of their squares."""
    exponent, mantissa = total
    # Only an even exponent can be halved.
    odd = exponent % 2
    root, shift = math.frexp(math.sqrt(math.ldexp(mantissa, odd) / count))
    return ((exponent - odd) // 2 + shift, root) if root else _ZERO


def _root_mean_square(values: _Floats) -> _Parts:
    """Of at least one finite value; overwrites them. Never out of range."""
    largest = _largest(values)
    if not largest:
        return 0, 0.0
    # Divided by a power of 2, which is exact.
    exponent = math.frexp(largest)[1]
    with np.errstate(under="ignore"):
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
    with np.errstate(under="ignore"):
        np.multiply(one, 0.5, out=scratch)
        other *= 0.5
    scratch -= other
    exponent, mantissa = _root_mean_square(scratch)
    return exponent + 1, mantissa


def _reported(error: _Parts) -> float:
    """An error or a noise floor as a float, which is 0 only if it is exactly 0."""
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
    are scored by their *root* mean squared error (RMSE) on the tail, in the unit of
    the target. The largest penalty wins that ties with the smallest error, which are
    those with an error of at most ``max(smallest * sqrt(1 + 1e-12), noise_floor)``.
    They are compared before they are rounded to floats, so that tiny ones cannot tie
    by vanishing.

    The noise floor is ``8 * sqrt(p + 1) * eps * rms(y)`` for p features, with y the
    targets of the rows that the candidates were fitted to. Errors up to it are
    treated as if they could not be told apart from rounding: they all tie, an error of
    exactly 0 included. That is a rule for choosing, not a statement about each error,
    which can have a part that is no rounding. The targets are taken as they are, not
    centred, since this is what their rounding is relative to. Adding a constant to
    all of them can therefore raise the floor above real differences, and with it the
    penalty.

    The order of the rows that the candidates are fitted to is covered by Done 1 of RFC
    0004: "bit-identical on the named golden and property-test data families, and within
    the RFC tolerance table for all other inputs, with ambiguous cases forcing a full
    refit". Bit-identical means the same selection, bit for bit, regardless of the order
    of these rows, in the same environment (machine, BLAS kernel, NumPy and OpenBLAS
    version); across environments, results are held to the tolerance table. Appendix B
    of the RFC names the families. The mechanism is a canonical
    order: the candidates are fitted to the rows in an order that is derived from their
    values. This function always reads all rows, so the refit concerns incremental fits
    only (``incremental=True`` of `run_walk_forward`). These are EXPERIMENTAL, with no
    agreement guarantee with fits from scratch.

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
    )[0]


def _select(
    dataset: AlphaDataset,
    rows: int,
    candidates: tuple[float, ...],
    size: int,
    gap: int,
    decompose: Callable[[int], _Decomposition],
) -> tuple[PenaltySelection, _Decomposition]:
    """`select_penalty` for the first `rows` rows. No later one has any influence:
    their labels end after the tail begins, so they never count as known.

    Also returns the decomposition, whose `ambiguous_penalty` is set.
    """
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
    floor = _multiplied(decomposition.error_noise(), _FLOOR)
    winner = _best_penalty(errors, floor)
    selection = PenaltySelection(
        penalty=winner,
        errors={penalty: _reported(error) for penalty, error in errors.items()},
        noise_floor=_reported(floor),
    )
    # A single candidate needs no width.
    if len(errors) > 1:
        width = decomposition.error_width(X)
        decomposition.ambiguous_penalty = width is None or _is_ambiguous(
            errors, winner, floor, width
        )
    return selection, decomposition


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

    For selections of penalties, the squares of the targets are added up as well, but
    in units that keep them in range, and only to tell the size of rounding errors.

    If adding rows fails, everything stays as it was before the first of them, also
    if some blocks have been added by then.

    EXPERIMENTAL, with no agreement guarantee with fits from scratch, as `ExpandingFits`
    states.
    """

    def __init__(self, dataset: AlphaDataset, selects: bool = False):
        """`selects` is whether penalties are to be selected."""
        width = len(dataset.feature_names) + 1
        self._dataset, self._selects = dataset, selects
        self.rows = 0
        self._R = np.empty((0, width))
        self._mean, self._rest = np.zeros(width), np.zeros(width)
        self._low, self._high = np.full(width, math.inf), np.full(width, -math.inf)
        self._first = np.zeros(width - 1, dtype=np.intp)
        self._squares = _ZERO

    def update(self, rows: int) -> None:
        """Adds the rows up to `rows`. None of the later ones is read."""
        before = self.state()
        try:
            # Tiny values that vanish are no error here either.
            with np.errstate(under="ignore"):
                while self.rows < rows:
                    stop = min(self.rows + _BLOCK, rows)
                    part = slice(self.rows, stop)
                    self._add(self._dataset.X[part], self._dataset.y[part])
                    self.rows = stop
        except BaseException:
            self.restore(before)
            raise

    def state(self) -> dict[str, Any]:
        """All there is to know, for `restore`. Arrays are replaced and never changed,
        so there is nothing to copy."""
        return dict(vars(self))

    def restore(self, state: dict[str, Any]) -> None:
        vars(self).update(state)

    def _add(self, X: _Floats, y: _Floats) -> None:
        above, new = len(self._R), len(X)
        # Contiguous columns, whose sums NumPy adds up pairwise.
        stack = np.empty((above + 1 + new, len(self._mean)), order="F")
        stack[:above] = self._R
        block = stack[above + 1 :]
        block[:, :-1], block[:, -1] = X, y
        low = np.minimum(self._low, block.min(axis=0))
        high = np.maximum(self._high, block.max(axis=0))
        if not self._in_range(low, high, upper_only=True):
            self._low, self._high = low, high
            return  # Never again: the extremes only grow.
        first = self._first.copy()
        _split_unequal(first, X)
        squares = self._squares
        if self._selects:
            squares = _add_squares(squares, y, np.empty(new))
        mean = block.mean(axis=0)
        block -= mean
        rest = block.mean(axis=0)
        block -= rest
        # Without rows before, the difference is 0, and nothing of the rest is rounded
        # away.
        old_mean, old_rest = (self._mean, self._rest) if self.rows else (mean, rest)
        difference = (mean - old_mean) + (rest - old_rest)
        total = self.rows + new
        stack[above] = difference * math.sqrt(self.rows / total * new)
        R = np.linalg.qr(stack, mode="r")
        # The sum of both parts, and exactly what is left of it after rounding.
        change = old_rest + difference * (new / total)
        moved = old_mean + change
        back = moved - old_mean
        # Only now, when nothing can fail any more.
        self._rest = (old_mean - (moved - back)) + (change - back)
        self._mean, self._R, self._squares = moved, R, squares
        self._low, self._high, self._first = low, high, first

    @staticmethod
    def _in_range(low: _Floats, high: _Floats, upper_only: bool = False) -> bool:
        largest = np.maximum(np.abs(low), np.abs(high))
        fine = largest <= _LARGE
        if not upper_only:
            fine &= (largest >= 1 / _LARGE) | (largest == 0)
        return bool(fine.all())

    def target_mean(self) -> float | None:
        """Of y, or None if it cannot be told from this state."""
        if not self._in_range(self._low, self._high):
            return None
        mean = float(self._mean[-1] + self._rest[-1])
        return min(max(mean, float(self._low[-1])), float(self._high[-1]))

    def decompose(self, rcond: float | None) -> _Decomposition | None:
        """Of all rows so far; None if only the rows themselves can tell."""
        with np.errstate(under="ignore"):
            return self._decompose(rcond)

    def _decompose(self, rcond: float | None) -> _Decomposition | None:
        if not self._in_range(self._low, self._high):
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
            y_size=_root_of_mean(self._squares, self.rows) if self._selects else None,
        )
        # A selection of the columns of a triangle is not one itself.
        R = np.linalg.qr(M, mode="r")
        decomposition = _Decomposition(data, *_split_target(R))
        return None if decomposition.is_sensitive() else decomposition


class ExpandingFits:
    """Fits built-in models to more and more leading rows of one dataset.

    EXPERIMENTAL, with no agreement guarantee with fits from scratch, and off by
    default: `run_walk_forward` uses it for ``incremental=True`` only. Every row is
    reduced once for the fits, and once more for the selections of penalties, whose rows
    end earlier. Both paths, this one and `fit`, apply the rules of RFC 0004 for the
    rank and for penalties. If these flag a case near one of their limits, or if a
    reduction row by row would lose digits, all rows are read again, as by `fit`:

    - if values are above 2^900 or, in a whole column, below 2^-900;
    - if rounding could decide the rank: by default, if a singular value of the
      columns in units of their rounding errors is within ``eps / 2`` of its cutoff
      eps; with an explicit `rcond`, if a singular value is within
      ``eps * max(n, p) / 2`` times the largest one of its cutoff;
    - if some directions are dropped, and the singular values on both sides of the
      cutoff are so close that rounding could turn one towards the other by more than
      1e-10. The bound for that is ``4 * eps * max(n, p)`` times the largest one over
      their difference, so with many rows it is exceeded whenever some directions of
      the columns that vary, each taken once, are dropped and others are not;
    - if a singular value within the directions that count is below 1e-6 times the
      largest one;
    - for a selection of penalties, if validation errors that are off by as much as
      the rounding of one reduction can explain could select another one, or if that
      cannot be told because large values in the validation tail cancel;
    - if there are fewer rows than in a fit before.

    These rules look at the reduced rows as they are. Rounding of many updates can add
    up to more than they allow for, and then the rank, the penalty or the weights can
    differ from those of `fit` without all rows being read again. The rule for
    validation errors does not see residuals either, which matter for nearly collinear
    columns. Rows are reduced in the order they have, unlike by `fit`.

    A fit that fails leaves everything as it was before it.
    """

    def __init__(self, dataset: AlphaDataset):
        self._dataset = dataset
        self._whole = _RunningTriangle(dataset)
        self._known = _RunningTriangle(dataset, selects=True)
        self.rereads = 0
        """How many times all rows had to be read again."""

    def fit(self, model: "_LinearModel", rows: int) -> None:
        """Fits the model to the first `rows` rows, without copying them.

        If that fails, the model and what is known of the rows stay as they were.
        """
        states = [(each, each.state()) for each in (self._whole, self._known)]
        rereads = self.rereads
        try:
            model._result = model._solve_expanding(self, rows)
        except BaseException:
            for each, state in states:
                each.restore(state)
            self.rereads = rereads
            raise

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
        arguments = self._dataset, rows, candidates, size, gap
        before = self.rereads
        selection, decomposition = _select(
            *arguments, lambda known: self._decompose(self._known, rcond, known)
        )
        if decomposition.ambiguous_penalty and self.rereads == before:
            self.rereads += 1
            selection, _ = _select(
                *arguments, lambda known: _decompose(self._dataset, rcond, known)
            )
        return selection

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

    Singular values at or below `rcond` times the largest count as zero. By default,
    a combination of columns counts as zero if it varies by no more than a bound for
    rounding: that of the solver, which is about ``eps * max(n, p)`` times the largest
    singular value, or that of the data, which is large for columns that vary little
    compared to their values. The latter bound has a factor ``sqrt(p)``, and p has all
    columns, constant ones included. So it can also drop combinations that vary by a few
    times more than rounding explains, and adding columns without any information can
    lower the rank.

    This is decided by the singular values of the columns in units of these errors.
    Unless one of them is right at the cutoff, the way in which the rows are reduced has
    no influence on the *rank*. Weights can still differ by more than usual if values on
    both sides of the cutoff are close. If any direction counts as zero, both solvers
    return the solution with the smallest norm in standardized units. Columns that are
    equal always share their weight equally, even with ``rcond=0``.

    The order of the training rows is covered by Done 1 of RFC 0004: "bit-identical on
    the named golden and property-test data families, and within the RFC tolerance table
    for all other inputs, with ambiguous cases forcing a full refit". Bit-identical means
    the same fit, bit for bit, regardless of the order of the training rows, in the same
    environment (machine, BLAS kernel, NumPy and OpenBLAS version); across environments,
    results are held to the tolerance table. It is about
    fits from scratch, of all linear models, and `select_penalty`. For `select_penalty`
    and `SelectedRidgeModel` it is about the rows the candidates are fitted to: the
    validation tail is the last rows and is not reordered. Appendix B of the RFC
    names the families. The mechanism is a canonical order: `fit` reads the rows in an
    order that is derived from their values. It always reads all of them. Incremental fits
    (``incremental=True`` of `run_walk_forward`) reduce rows in time order, and refit
    from all rows in ambiguous cases. They are EXPERIMENTAL, with no agreement guarantee
    with fits from scratch.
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
