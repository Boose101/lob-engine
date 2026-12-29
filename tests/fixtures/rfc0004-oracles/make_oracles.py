"""Writes oracles.json: solutions that RFC 0004 asks for, computed independently.

RFC 0004, appendix D ("Independent checks") and G7. Nothing here uses the package,
and nothing calls a linear algebra library either: columns are centred exactly in
rational arithmetic, least squares problems are solved by Householder reflections in
plain floats with exactly rounded sums, and singular values, which only serve to
check the expected ranks, come from Jacobi rotations. So the file has the same bits
whatever BLAS kernel is in use.

The solutions minimize ``mean((y - b0 - Z b)^2) + penalty * sum(b^2)``, with Z the
standardized columns, over the weights b that are orthogonal to the directions that
do not count. Which these are follows from how a fixture was built. No decomposition
finds them. With penalty 0 that is the solution of smallest norm.

    uv run --no-sync python tests/fixtures/rfc0004-oracles/make_oracles.py [--out FILE]
"""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

ORACLES = Path(__file__).with_name("oracles.json")
SEED = 20261229
EPS = float(np.finfo(np.float64).eps)
HELD_OUT = 8
"""Rows to predict, after those to train on."""
CLEAR = 2.5
"""Factor by which singular values are at least away from their cutoff. A value is
ambiguous by the default rule from half to one and a half times the cutoff."""


# Data


@dataclass
class Case:
    """One fit: its arguments and the directions that must not count."""

    penalty: float = 0.0
    rcond: float | None = None
    dropped: list = field(default_factory=list)
    """Combinations of columns, each with its unit. In "raw" units, the combination
    of the columns themselves is constant but for rounding. In "standard" ones, it is
    a combination of standardized columns."""


@dataclass
class Fixture:
    about: str
    rows: int
    X: np.ndarray
    """The rows to train on and `HELD_OUT` more."""
    y: np.ndarray
    offsets: list
    """What was added to each column."""
    cases: list


def raw(*numbers):
    return "raw", [float(number) for number in numbers]


def standard(*numbers):
    return "standard", [float(number) for number in numbers]


def generator(number):
    return np.random.default_rng([SEED, 1, number])


def mixture(rng, columns, slopes, noise=0.5, offset=0.0):
    """A target that depends on all columns, without any matrix product."""
    y = rng.normal(size=len(columns[0])) * noise
    for column, slope in zip(columns, slopes, strict=True):
        y = y + column * slope
    return y + offset


def walsh(rng, rows):
    """Four orthogonal columns of -1 and 1 in random order, then rows of others."""
    numbers = rng.permutation(rows)
    signs = [1.0 - 2 * (numbers >> bit & 1) for bit in range(4)]
    return [np.r_[column, rng.normal(size=HELD_OUT)] for column in signs]


def ridge_unequal_offsets():
    rng, rows = generator(1), 60
    base = [rng.normal(size=rows + HELD_OUT) for _ in range(4)]
    offsets, scales = [0.0, 1e3, -1e5, 1e7], [1.0, 0.01, 10.0, 1e3]
    X = np.column_stack([c * s + o for c, s, o in zip(base, scales, offsets)])
    y = mixture(rng, base, (1.0, -2.0, 0.5, 1.5), offset=50.0)
    cases = [Case(penalty) for penalty in (1e-6, 0.01, 1.0, 100.0)]
    return Fixture("independent columns", rows, X, y, offsets, cases)


def ridge_correlated():
    rng, rows = generator(2), 80
    common = rng.normal(size=rows + HELD_OUT)
    base = [common + rng.normal(size=rows + HELD_OUT) * 0.05 for _ in range(5)]
    offsets = [1e4, 0.0, -1e2, 1e6, 3.0]
    X = np.column_stack([c + o for c, o in zip(base, offsets)])
    y = mixture(rng, base, (3.0, -2.0, 1.0, 0.0, -1.0), offset=-20.0)
    cases = [Case(penalty) for penalty in (1e-6, 1e-3, 0.1, 10.0)]
    return Fixture("columns with a large common part", rows, X, y, offsets, cases)


def offset_collinear():
    rng, rows = generator(3), 64
    x, z = rng.normal(size=(2, rows + HELD_OUT))
    offsets = [0.0, 1e5, 10.0]
    X = np.column_stack([x, x + 1e5, z + 10])
    y = mixture(rng, (x, z), (2.0, -1.0), offset=5.0)
    dropped = [raw(1, -1, 0)]
    cases = [
        Case(dropped=dropped),
        Case(rcond=1e-8, dropped=dropped),
        Case(penalty=0.1, dropped=dropped),
    ]
    return Fixture("a column and the same one plus 1e5", rows, X, y, offsets, cases)


def exactly_collinear():
    rng, rows = generator(4), 50
    one, two, three = rng.integers(-9, 10, size=(3, rows + HELD_OUT)).astype(float)
    X = np.column_stack([one, two, one + 2 * two, three])
    y = mixture(rng, (one, two, three), (0.3, -0.2, 0.1), offset=1.0)
    dropped = [raw(1, 2, -1, 0)]
    cases = [
        Case(dropped=dropped),
        Case(rcond=1e-8, dropped=dropped),
        Case(penalty=0.05, dropped=dropped),
    ]
    return Fixture("integers, x3 = x1 + 2 x2", rows, X, y, [0.0] * 4, cases)


def exact_duplicates():
    rng, rows = generator(5), 40
    x, z = rng.normal(size=(2, rows + HELD_OUT))
    X = np.column_stack([x, z, x, x, z])
    y = mixture(rng, (x, z), (1.0, 2.0), offset=-3.0)
    dropped = [raw(1, 0, -1, 0, 0), raw(1, 0, 0, -1, 0), raw(0, 1, 0, 0, -1)]
    cases = [
        Case(dropped=dropped),
        Case(rcond=0.0, dropped=dropped),
        Case(rcond=1e-8, dropped=dropped),
        Case(penalty=0.5, dropped=dropped),
    ]
    return Fixture("one column three times, one twice", rows, X, y, [0.0] * 5, cases)


def constant_columns():
    rng, rows = generator(6), 40
    x, z = rng.normal(size=(2, rows + HELD_OUT))
    one = np.ones(rows + HELD_OUT)
    X = np.column_stack([one * 0, x + 100, one * 1e6, z, one * 0.1])
    y = mixture(rng, (x, z), (1.0, -1.0), offset=7.0)
    cases = [Case(), Case(rcond=0.0), Case(rcond=1e-8), Case(penalty=0.5)]
    offsets = [0.0, 100.0, 1e6, 0.0, 0.1]
    return Fixture("three constant columns", rows, X, y, offsets, cases)


def rank_zero():
    rng, rows = generator(7), 30
    one = np.ones(rows + HELD_OUT)
    X = np.column_stack([one * 0, one * -3, one * 1e9])
    y = mixture(rng, (one,), (4.0,))
    cases = [Case(), Case(rcond=0.0), Case(rcond=0.5), Case(penalty=1.0)]
    return Fixture("only constant columns", rows, X, y, [0.0, -3.0, 1e9], cases)


def dropped_by_rcond():
    """Two pairs of columns. The standardized ones of a pair have a correlation, and
    are orthogonal to the other pair, so the singular vectors of each pair are its
    sum and its difference, whatever the correlation."""
    rng, rows = generator(8), 64
    a, b, c, e = walsh(rng, rows)
    X = np.column_stack([a, a + b / 1024, 4 * c, 4 * (c + e / 16) + 8])
    y = mixture(rng, (a, b, c, e), (1.0, 0.8, -0.5, 0.6), offset=2.0)
    small, large = standard(1, -1, 0, 0), standard(0, 0, 1, -1)
    cases = [
        Case(),
        Case(rcond=1e-5),
        Case(rcond=1e-2, dropped=[small]),
        Case(rcond=0.2, dropped=[small, large]),
        Case(penalty=1e-4, rcond=1e-2, dropped=[small]),
        Case(penalty=0.1, rcond=0.2, dropped=[small, large]),
    ]
    about = "pairs whose differences are small, but not rounding"
    return Fixture(about, rows, X, y, [0.0, 0.0, 0.0, 8.0], cases)


def dropped_by_default():
    """As before, with an offset that makes the difference of the first pair as
    small as the last digit of its values. It is exact there, but does not count."""
    rng, rows = generator(9), 64
    a, b, c, e = walsh(rng, rows)
    # Few digits, so that the held-out rows do not lose any to the offset.
    a, b = np.round(a * 16) / 16, np.round(b)
    offset = 2.0**30
    X = np.column_stack([a + offset, a + offset + b * 2.0**-22, c, c + e / 64])
    y = mixture(rng, (a, b, c, e), (1.0, 0.8, -0.5, 0.6), offset=2.0)
    dropped = [standard(1, -1, 0, 0)]
    cases = [
        Case(dropped=dropped),
        Case(penalty=1e-3, dropped=dropped),
        Case(rcond=1e-5, dropped=dropped),
        Case(rcond=1e-12),
    ]
    about = "a pair whose difference is the last digit of an offset of 2^30"
    return Fixture(about, rows, X, y, [offset, offset, 0.0, 0.0], cases)


def everything_at_once():
    rng, rows = generator(10), 90
    x, z, w = rng.normal(size=(3, rows + HELD_OUT))
    one = np.ones(rows + HELD_OUT)
    X = np.column_stack([x, z, one * 5, x + 1e6, z, w * 100 - 1e4])
    y = mixture(rng, (x, z, w), (1.0, -2.0, 0.5), offset=1e3)
    dropped = [raw(1, 0, 0, -1, 0, 0), raw(0, 1, 0, 0, -1, 0)]
    cases = [
        Case(dropped=dropped),
        Case(rcond=1e-7, dropped=dropped),
        Case(penalty=0.2, dropped=dropped),
    ]
    about = "a constant, a repeated and an offset-collinear column"
    return Fixture(about, rows, X, y, [0.0, 0.0, 5.0, 1e6, 0.0, -1e4], cases)


FIXTURES = {
    make.__name__: make
    for make in (
        ridge_unequal_offsets,
        ridge_correlated,
        offset_collinear,
        exactly_collinear,
        exact_duplicates,
        constant_columns,
        rank_zero,
        dropped_by_rcond,
        dropped_by_default,
        everything_at_once,
    )
}


# Reproducers of RFC 0003 section 1.9


HIGH_2 = {
    "original": {"denominator": 4096, "factor": 1.0},
    "perturbed": {"denominator": 4096, "factor": 1 + 2.328e-10},
    "denominator_4095": {"denominator": 4095, "factor": 1.0},
}


def high_2(denominator, factor):
    """The 128 training rows with repeated singular values. The factor applies to
    the clean pair only: next to 1e12, it would be lost."""
    numbers = np.random.default_rng(0).permutation(128)
    a, b, c, e = (1.0 - 2 * (numbers >> bit & 1) for bit in range(4))
    X = np.column_stack(
        [1e12 + a, 1e12 + a + b / denominator, c, c + e / denominator * factor]
    )
    return X, b + e


@dataclass
class Selection:
    x: np.ndarray
    y: np.ndarray
    fitted: int
    """Leading rows that the candidates are fitted to."""
    training: int
    """All training rows, of which the last ones are the validation tail."""
    horizon: int
    penalties: tuple
    validation_size: int = 10


def tail_at_the_mean(feature_offset=0.0, target_offset=0.0):
    rng = np.random.default_rng(3)
    x = rng.normal(size=128)
    y = x + rng.normal(size=128)
    # The tail is at the means of the rows as they are stored.
    x, y = x + feature_offset, y + target_offset
    x[-10:], y[-10:] = x[:98].mean(), y[:98].mean()
    ones = np.ones(21)
    x, y = np.r_[x, ones + feature_offset], np.r_[y, ones + target_offset]
    return Selection(x, y, 98, 128, 20, (0.0, 100.0))


def tail_of_zeros(feature_offset=0.0, target_offset=0.0):
    x = np.random.default_rng(1).normal(size=50)
    x = np.r_[x, -x, 0.0, np.zeros(10), 1.0, 2.0]
    return Selection(x + feature_offset, x + target_offset, 100, 111, 1, (0.0, 1.0))


HIGH_3 = {make.__name__: make for make in (tail_at_the_mean, tail_of_zeros)}
FEATURE_OFFSETS = (1e4, 1e6)
TARGET_OFFSETS = (0.0, 1e4)


# Linear algebra. A matrix is a list of its columns.


def dot(one, other):
    return math.fsum(a * b for a, b in zip(one, other, strict=True))


def norm(values):
    return math.sqrt(dot(values, values))


def reflect(columns, count):
    """Householder QR of the first `count` columns, applied to all of them.

    Returns the transformed columns and the reflections.
    """
    columns, reflections = [list(column) for column in columns], []
    for step in range(count):
        v = columns[step][step:]
        size = math.copysign(norm(v), v[0])
        if not size:
            raise ValueError("the columns are not independent")
        v[0] += size
        v = [0.0] * step + v
        reflections.append((v, dot(v, v)))
        columns[step:] = [apply(reflections[-1], c) for c in columns[step:]]
    return columns, reflections


def apply(reflection, column):
    v, square = reflection
    factor = 2 * dot(v, column) / square
    return [a - factor * b for a, b in zip(column, v, strict=True)]


def least_squares(columns, target):
    """The x for which ``columns x`` is closest to the target."""
    count = len(columns)
    *R, transformed = reflect([*columns, target], count)[0]
    x = [0.0] * count
    for row in reversed(range(count)):
        known = math.fsum(R[k][row] * x[k] for k in range(row + 1, count))
        x[row] = (transformed[row] - known) / R[row][row]
    return x


def orthogonal_complement(vectors, size):
    """Orthonormal columns that are orthogonal to the given independent vectors."""
    reflections = reflect(vectors, len(vectors))[1]
    basis = []
    for number in range(len(vectors), size):
        column = [float(row == number) for row in range(size)]
        for reflection in reversed(reflections):
            column = apply(reflection, column)
        basis.append(column)
    return basis


def times(columns, x):
    """The product of a matrix and a vector."""
    return [math.fsum(a * b for a, b in zip(row, x)) for row in zip(*columns)]


def singular_values(columns):
    """By one-sided Jacobi rotations, largest first."""
    columns = [list(column) for column in columns]
    for _ in range(60):
        rotated = False
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                one, two = columns[i], columns[j]
                a, b, c = dot(one, one), dot(two, two), dot(one, two)
                if abs(c) <= EPS * math.sqrt(a * b):
                    continue
                rotated = True
                zeta = (b - a) / (2 * c)
                t = math.copysign(1 / (abs(zeta) + math.hypot(1, zeta)), zeta)
                cosine = 1 / math.hypot(1, t)
                sine = cosine * t
                columns[i] = [cosine * x - sine * z for x, z in zip(one, two)]
                columns[j] = [sine * x + cosine * z for x, z in zip(one, two)]
        if not rotated:
            return sorted(map(norm, columns), reverse=True)
    raise ArithmeticError("the rotations did not converge")


# Solutions


class Standardized:
    """Columns without their means, in units of their standard deviations.

    Differences to the exact mean are rounded only once, so no offset costs digits.
    """

    def __init__(self, X, y):
        columns = [[Fraction(v) for v in column] for column in np.transpose(X).tolist()]
        self.rows, self.columns = len(y), len(columns)
        self.varying = [
            place for place, values in enumerate(columns) if len(set(values)) > 1
        ]
        self.raw = [columns[place] for place in self.varying]
        self.means = [sum(columns[place]) / self.rows for place in self.varying]
        self.scales, self.Z = [], []
        for place, mean in zip(self.varying, self.means):
            centred = [float(value - mean) for value in columns[place]]
            self.scales.append(norm(centred) / math.sqrt(self.rows))
            self.Z.append([value / self.scales[-1] for value in centred])
        self.largest = [float(max(map(abs, columns[place]))) for place in self.varying]
        targets = [Fraction(value) for value in y.tolist()]
        self.level = sum(targets) / self.rows
        self.target = [float(value - self.level) for value in targets]

    def direction(self, unit, numbers):
        """A dropped direction as a combination of the varying columns of Z."""
        numbers = [numbers[place] for place in self.varying]
        if unit == "raw":
            return [n * scale for n, scale in zip(numbers, self.scales)]
        return numbers

    def solve(self, basis, penalty):
        """Weights in the span of the basis, one for each varying column.

        The rows of a multiple of the identity below those of Z turn the penalty
        into squared residuals.
        """
        if not basis:
            return [0.0] * len(self.varying)
        columns, target = [times(self.Z, vector) for vector in basis], self.target
        if penalty:
            root = math.sqrt(self.rows * penalty)
            for number, column in enumerate(columns):
                column += [root * (row == number) for row in range(len(basis))]
            target = target + [0.0] * len(basis)
        return times(basis, least_squares(columns, target))

    def predict(self, weights, X):
        predictions = []
        for row in X.tolist():
            terms = [
                float(Fraction(row[place]) - mean) / scale * weight
                for place, mean, scale, weight in zip(
                    self.varying, self.means, self.scales, weights
                )
            ]
            predictions.append(math.fsum([float(self.level), *terms]))
        return predictions

    def padded(self, values, default=0.0):
        """One value for every column, with the default for constant ones."""
        result = [default] * self.columns
        for place, value in zip(self.varying, values):
            result[place] = value
        return result

    def equal_columns(self):
        """Groups of varying columns that are equal as they are given. Others can be
        equal once they are standardized, such as multiples, but are not merged."""
        merged = {}
        for place, column in enumerate(self.raw):
            merged.setdefault(tuple(column), []).append(place)
        return list(merged.values())

    def expected_rank(self, rcond):
        """The rank by the rules of RFC 0004, and how clear it is: the factors by
        which the smallest value that counts is above its cutoff, and the largest
        one that does not is below. None if there is no such value or cutoff."""
        merged = self.equal_columns()
        if not merged:
            return 0, None, None
        places = [same[0] for same in merged]
        stretch = [math.sqrt(len(same)) for same in merged]
        Z = [[v * s for v in self.Z[place]] for place, s in zip(places, stretch)]
        values = singular_values(Z)
        size = max(self.rows, self.columns)
        if rcond is None:
            root = math.sqrt(self.columns) * math.sqrt(self.rows)
            scales = [
                max(root * self.largest[p] / self.scales[p] * s, size * values[0])
                for p, s in zip(places, stretch)
            ]
            Z = [[v / d for v in column] for column, d in zip(Z, scales)]
            values, cutoff = singular_values(Z), EPS
        else:
            cutoff = rcond * values[0]
            # Outside the band in which rounding could decide.
            band = EPS * size * values[0] / 2
            assert all(abs(value - cutoff) > 2 * band for value in values)
        counted = [value for value in values if value > cutoff]
        others = [value for value in values if value <= cutoff]
        above = min(counted) / cutoff if counted and cutoff else None
        below = cutoff / max(others) if others and max(others) else None
        assert all(factor is None or factor >= CLEAR for factor in (above, below))
        return len(counted), above, below


def tolerance(kappa, weights, predictions, target):
    """The table of RFC 0004, appendix C."""
    largest_weight = max(map(abs, weights), default=0.0) or 1.0
    largest = max(map(abs, predictions)) or norm(target) / math.sqrt(len(target))
    square = linear = 0.0
    if kappa > 1e3:
        square, linear = 64 * EPS * kappa**2, 64 * EPS * kappa
    return {
        "weights": {
            "rtol": min(max(1e-10, square), 1e-6),
            "atol": min(max(1e-12, square), 1e-6) * largest_weight,
        },
        "predictions": {
            "rtol": min(max(1e-10, linear), 1e-3),
            "atol": min(max(1e-12, linear), 1e-3) * largest,
        },
    }


def solve_case(fixture, data, case):
    size = len(data.varying)
    dropped = [data.direction(*vector) for vector in case.dropped]
    basis = orthogonal_complement(dropped, size)
    rank, above, below = data.expected_rank(case.rcond)
    assert rank == len(basis)
    weights = data.solve(basis, case.penalty)
    predictions = data.predict(weights, fixture.X[fixture.rows :])
    retained = singular_values([times(data.Z, vector) for vector in basis])
    kappa = retained[0] / retained[-1] if retained else 1.0
    return {
        "penalty": case.penalty,
        "rcond": case.rcond,
        "rank": rank,
        "counted_above_cutoff": above,
        "dropped_below_cutoff": below,
        "dropped": [{"unit": unit, "columns": v} for unit, v in case.dropped],
        "kappa": kappa,
        "weights": data.padded(weights),
        "coefficients": data.padded(
            [weight / scale for weight, scale in zip(weights, data.scales)]
        ),
        "predictions": predictions,
        "tolerance": tolerance(kappa, weights, predictions, fixture.y.tolist()),
    }


def solve_fixture(name):
    fixture = FIXTURES[name]()
    rows = fixture.rows
    data = Standardized(fixture.X[:rows], fixture.y[:rows])
    return {
        "about": fixture.about,
        "seed": [SEED, 1, list(FIXTURES).index(name) + 1],
        "shape": [rows, fixture.X.shape[1]],
        "held_out": HELD_OUT,
        "offsets": fixture.offsets,
        "sha256": digest(fixture.X, fixture.y),
        "method": "augmented least squares by Householder reflections within the "
        "directions that count by construction, after exact centring",
        "level": float(data.level),
        "scales": data.padded(data.scales, 1.0),
        "cases": [solve_case(fixture, data, case) for case in fixture.cases],
    }


# Expected ranks and penalties of the reproducers


def solve_high_2(name):
    X, y = high_2(**HIGH_2[name])
    rank, above, below = Standardized(X, y).expected_rank(None)
    # The pair with the offset has one direction, the clean pair has two.
    assert rank == 3
    return {
        **HIGH_2[name],
        "seed": 0,
        "shape": list(X.shape),
        "offsets": [1e12, 1e12, 0.0, 0.0],
        "sha256": digest(X, y),
        "method": "rank by construction, confirmed by Jacobi rotations",
        "rcond": None,
        "rank": rank,
        "counted_above_cutoff": above,
        "dropped_below_cutoff": below,
    }


def exact_error(x, y, penalty, tail_x, tail_y):
    """Root mean squared error on the tail, exact until the root is taken."""
    x, y, tail_x, tail_y = (
        [Fraction(value) for value in values.tolist()] for values in (x, y, tail_x, tail_y)
    )
    centre, level = sum(x) / len(x), sum(y) / len(y)
    covariance = sum((a - centre) * (b - level) for a, b in zip(x, y))
    slope = covariance / sum((a - centre) ** 2 for a in x) / (1 + Fraction(penalty))
    squares = [(b - level - slope * (a - centre)) ** 2 for a, b in zip(tail_x, tail_y)]
    return math.sqrt(sum(squares) / len(squares))


def choose(errors, floor):
    """The tie rule of RFC 0004."""
    limit = max(min(errors.values()) * math.sqrt(1 + 1e-12), floor)
    return max(penalty for penalty, error in errors.items() if error <= limit)


def is_ambiguous(errors, floor, width):
    """Whether errors that are off by up to the width could select another one."""
    winner, factor = choose(errors, floor), math.sqrt(1 + 1e-12)
    low = {penalty: max(error - width, 0.0) for penalty, error in errors.items()}
    high = {penalty: error + width for penalty, error in errors.items()}
    others = [penalty for penalty in errors if penalty != winner]
    if any(high[winner] > max(factor * low[other], floor) for other in others):
        return True
    return any(
        low[k] <= max(factor * min(high[j] for j in errors if j != k), floor)
        for k in others
        if k > winner
    )


def solve_high_3(name, feature_offset, target_offset):
    case = HIGH_3[name](feature_offset, target_offset)
    fitted = slice(0, case.fitted)
    tail = slice(case.training - case.validation_size, case.training)
    x, y = case.x[fitted], case.y[fitted]
    data = Standardized(x[:, None], y)
    errors, exact, weights = {}, {}, {}
    for penalty in case.penalties:
        weights[penalty] = data.solve([[1.0]], penalty)
        predictions = data.predict(weights[penalty], case.x[tail, None])
        residuals = [a - b for a, b in zip(case.y[tail].tolist(), predictions)]
        errors[penalty] = norm(residuals) / math.sqrt(len(residuals))
        exact[penalty] = exact_error(x, y, penalty, case.x[tail], case.y[tail])
    size = norm(y.tolist())
    noise = math.sqrt(2) * EPS * size / math.sqrt(case.fitted)
    floor = 8 * noise
    # With a single column, the singular value is the norm of Z.
    singular = norm(data.Z[0])
    z = [
        float(Fraction(value) - data.means[0]) / data.scales[0]
        for value in case.x[tail].tolist()
    ]
    leverage = norm(z) / math.sqrt(len(z)) / singular
    width = 4 * max(noise, EPS * leverage * max(singular * abs(weights[0.0][0]), size))
    penalty = choose(errors, floor)
    assert penalty == choose(exact, floor)
    return {
        "reproducer": name,
        "feature_offset": feature_offset,
        "target_offset": target_offset,
        "seed": {"tail_at_the_mean": 3, "tail_of_zeros": 1}[name],
        "shape": [len(case.x), 1],
        "sha256": digest(case.x, case.y),
        "fitted_rows": case.fitted,
        "training_rows": case.training,
        "validation_size": case.validation_size,
        "horizon": case.horizon,
        "penalties": list(case.penalties),
        "method": "augmented least squares for each penalty, root mean squared error "
        "on the tail, and the tie rule; confirmed in rational arithmetic",
        "errors": list(errors.values()),
        "exact_errors": list(exact.values()),
        "noise_floor": floor,
        "width": width,
        "ambiguous": is_ambiguous(errors, floor, width),
        "expected_penalty": penalty,
        "tolerance": "exact",
    }


def digest(*arrays):
    """SHA-256 of the values, in the order of rows."""
    total = hashlib.sha256()
    for values in arrays:
        total.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
    return total.hexdigest()


def make_oracles():
    offsets = [(0.0, 0.0)]
    offsets += [(one, two) for one in FEATURE_OFFSETS for two in TARGET_OFFSETS]
    return {
        "metadata": {
            "description": "Independent solutions for RFC 0004, appendix D and G7",
            "seed": SEED,
            "numpy": np.__version__,
            "objective": "mean((y - b0 - Z b)^2) + penalty * sum(b^2)",
            "arithmetic": "float64 with exactly rounded sums; centring is exact",
        },
        "solutions": {name: solve_fixture(name) for name in FIXTURES},
        "high_2": {name: solve_high_2(name) for name in HIGH_2},
        "high_3": [solve_high_3(name, *pair) for name in HIGH_3 for pair in offsets],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ORACLES)
    out = parser.parse_args().out
    out.write_text(json.dumps(make_oracles(), allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
