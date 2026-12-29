"""The rule for the penalty of RFC 0004: the noise floor, ties, and when rounding could
still decide."""

import copy
import dataclasses
import functools
import itertools
import math
import pickle
from fractions import Fraction

import numpy as np
import pytest

import test_phase3_alpha as alpha_tests
from lob_engine.alpha import (
    CausalSchedule,
    OlsModel,
    PenaltySelection,
    SelectedRidgeModel,
    linear,
    run_walk_forward,
    select_penalty,
)
from test_phase3_alpha import make_data, noisy_data, replace_fields, watch
from test_rfc0004_fixtures import (
    FOLDER,
    GOLDEN,
    HIGH_3,
    bits_of_selection,
    make_golden,
    make_oracles,
)
from test_rfc0004_rank import LAYER_2

EPS = 2.0**-52
LEAST = math.ulp(0.0)
TINY = 2.0**-1022
CLEAR_GRID = tuple(np.logspace(-6, 3, 20).tolist())
PATHS = ("from scratch", "incremental")


def select_on(path, data, rows, grid, size, stops=(), rcond=None):
    """The selection for the first rows, whether it is ambiguous, and how often the
    incremental path read all rows again."""
    fits = linear.ExpandingFits(data)
    with pytest.MonkeyPatch.context() as patch:
        selections, _ = watch(patch)
        if path == "from scratch":
            part = data.take(slice(0, rows))
            select_penalty(part, grid, validation_size=size, rcond=rcond)
        else:
            for stop in stops:
                fits.select(stop, grid, size, 0, rcond)
            before = fits.rereads
            fits.select(rows, grid, size, 0, rcond)
            fits.rereads -= before
    return *selections[-1], fits.rereads


def select_as_given(data, rows, grid, size):
    """From scratch, but with the rows in the order they have; also the decomposition."""
    return linear._select(
        data,
        rows,
        grid,
        size,
        0,
        lambda known: linear._decompose(data, None, known, _canonical=False),
    )


# The reproducers


def reproducer(entry):
    case = make_oracles.HIGH_3[entry["reproducer"]](
        entry["feature_offset"], entry["target_offset"]
    )
    return case, make_data(case.x[:, None], case.y, horizon=case.horizon)


def entry_id(entry):
    offsets = entry["feature_offset"], entry["target_offset"]
    return "{}-{:g}-{:g}".format(entry["reproducer"], *offsets)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("entry", HIGH_3, ids=entry_id)
def test_penalties_at_the_noise_floor(entry, path):
    case, data = reproducer(entry)
    rows, size = case.training, case.validation_size
    selection, ambiguous, rereads = select_on(
        path, data, rows, case.penalties, size, stops=(rows - 30, rows - 9)
    )
    assert selection.penalty == entry["expected_penalty"]
    assert ambiguous is False and rereads == 0
    assert selection.noise_floor == pytest.approx(entry["noise_floor"], rel=1e-14, abs=0)
    if not entry["feature_offset"]:
        # With an offset, the tail is not quite at the mean, which the errors show.
        assert max(selection.errors.values()) <= selection.noise_floor


@pytest.mark.parametrize("entry", HIGH_3, ids=entry_id)
def test_the_width_of_the_reproducers(entry):
    case, data = reproducer(entry)
    decomposition = linear._decompose(data, None, case.fitted)
    tail = data.X[case.training - case.validation_size : case.training]
    width = decomposition.error_width(tail)
    assert float(width) == pytest.approx(entry["width"], rel=1e-9, abs=0)
    # It leaves the errors within the floor, which is 8 of these.
    noise = linear._exact(decomposition.error_noise())
    assert 4 * noise <= width < 4.01 * noise


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("entry", HIGH_3, ids=entry_id)
def test_the_penalty_does_not_depend_on_the_order_of_the_rows(entry, path):
    """From scratch, also if the rows are reduced in the orders given. These differ in
    their last bits, while the canonical order gives the same bits for all."""
    case, _ = reproducer(entry)
    bits = set()
    for seed in range(100):
        order = np.arange(len(case.x))
        np.random.default_rng(seed).shuffle(order[: case.fitted])
        data = make_data(case.x[order, None], case.y[order], horizon=case.horizon)
        rows, size = case.training, case.validation_size
        selection, ambiguous, rereads = select_on(
            path, data, rows, case.penalties, size, stops=(rows - 30,)
        )
        assert selection.penalty == entry["expected_penalty"]
        assert not ambiguous and not rereads
        if path == "from scratch":
            bits.add(bits_of_selection(data, rows, case.penalties, size))
            selection, decomposition = select_as_given(data, rows, case.penalties, size)
            assert selection.penalty == entry["expected_penalty"]
            assert not decomposition.ambiguous_penalty
    assert len(bits) == (path == "from scratch")


# Both paths in runs


def assert_runs_agree(data, make, schedule):
    one, other = (
        run_walk_forward(make, data.features, data, schedule, incremental=incremental)
        for incremental in (True, False)
    )
    fitted = 0
    for ours, theirs in zip(one.folds, other.folds, strict=True):
        assert (ours.model is None) == (theirs.model is None)
        if ours.model is not None:
            fitted += 1
            a, b = ours.model.result, theirs.model.result
            assert (a.penalty, a.rank, a.n_obs) == (b.penalty, b.rank, b.n_obs)
    return fitted


@pytest.mark.parametrize("name", ["tail at the mean", "tail of zeros"])
def test_every_fold_of_the_reproducers_agrees(name):
    X, y, horizon, make, schedule = alpha_tests.DEGENERATE[name][0]()
    data = make_data(X, y, horizon=horizon, sample_interval_ns=10)
    assert assert_runs_agree(data, make, CausalSchedule(**schedule)) >= 1
    # Shorter blocks, so that tails in all places are used.
    schedule |= {"first_test": 60, "test_size": 7, "min_train_size": 34}
    assert assert_runs_agree(data, make, CausalSchedule(**schedule)) >= 7


@pytest.mark.parametrize("number", range(20))
def test_every_fold_of_the_golden_set_agrees(number):
    rows, X, y = make_golden.make_arrays(number)
    data = make_golden.make_dataset(X, y)
    grids = make_golden.penalty_grids(GOLDEN["metadata"]["penalty_grids"])
    schedule = CausalSchedule(
        first_test=rows // 2, test_size=rows // 12, min_train_size=50
    )
    for grid in grids.values():
        options = {"penalties": grid, "validation_size": rows // 10}
        make = lambda: SelectedRidgeModel(**options)  # noqa: B023, E731
        assert assert_runs_agree(data, make, schedule) >= 6


# The rule


def in_parts(errors):
    return {penalty: math.frexp(error)[::-1] for penalty, error in errors.items()}


def choose(errors, floor=0.0):
    return linear._best_penalty(in_parts(errors), math.frexp(floor)[::-1])


def ambiguous(errors, floor, width):
    winner, limit = choose(errors, floor), math.frexp(floor)[::-1]
    return linear._is_ambiguous(in_parts(errors), winner, limit, Fraction(width))


@pytest.mark.parametrize("unit", [2.0**-1000, 1.0, 2.0**1000])
def test_the_floor(unit):
    above = math.nextafter(3.0, 4)
    for errors, winner in (
        ((0.0, 3.0), 1),
        ((3.0, 0.0), 1),
        ((0.0, above), 0),
        ((above, 0.0), 1),
        ((2.0, 3.0, above), 1),
        ((3.5, 4.0), 0),
        ((3.5, 3.5), 1),
        ((0.0, 0.0), 1),
    ):
        errors = {float(n): error * unit for n, error in enumerate(errors)}
        assert choose(errors, 3 * unit) == winner
        assert PenaltySelection(penalty=winner, errors=errors, noise_floor=3 * unit)


def test_relative_ties_to_the_last_bit():
    for smallest in (1.0, 1.3, math.nextafter(2.0, 0), 2.0):
        limit = Fraction(smallest) * Fraction(math.sqrt(1 + 1e-12))
        # The largest float within the limit, and the next one.
        ties = float(limit)
        if Fraction(ties) > limit:
            ties = math.nextafter(ties, 0)
        differs = math.nextafter(ties, 3)
        for unit in (2.0**-900, 1.0, 2.0**900):
            assert choose({0.0: smallest * unit, 1.0: ties * unit}) == 1
            assert choose({0.0: smallest * unit, 1.0: differs * unit}) == 0


def test_exact_zeros_and_numbers_out_of_range():
    assert choose({0.0: 0.0, 1.0: LEAST}) == 0 and choose({0.0: LEAST, 1.0: 0.0}) == 1
    assert choose({0.0: 0.0, 1.0: LEAST}, LEAST) == 1
    # As exponents and mantissas, far beyond the floats.
    tiny, huge = (-5000, 0.5), (5000, 0.5)
    assert linear._best_penalty({0.0: tiny, 1.0: (-5000, 0.6)}) == 0
    assert linear._best_penalty({0.0: tiny, 1.0: (-5000, 0.6)}, (-4999, 0.5)) == 1
    assert linear._best_penalty({0.0: tiny, 1.0: huge}) == 0
    assert linear._best_penalty({0.0: linear._ZERO, 1.0: tiny}) == 0


def test_a_width_with_mixed_ends():
    """In units of the floor's rounding: errors 10 and 11, half-width 4, floor 8.

    The winner is 0. The larger penalty joins it if its error is 7 to 8, or if both
    are close, and only an independent choice of both ends shows that."""
    errors = {0.0: 10.0, 1.0: 11.0}
    assert choose(errors, 8) == 0 and ambiguous(errors, 8, 4)
    # Neither end of both at a time shows it.
    assert choose({0.0: 6.0, 1.0: 7.0}, 5) == choose({0.0: 14.0, 1.0: 15.0}, 5) == 0
    assert ambiguous(errors, 5, 4)
    assert not ambiguous(errors, 5, 0.4) and not ambiguous({0.0: 10.0, 1.0: 20.0}, 5, 4)
    # Up to the floor, a width is harmless as long as nothing can leave it.
    assert not ambiguous({0.0: 3.0, 1.0: 4.0}, 8, 4)
    assert ambiguous({0.0: 3.0, 1.0: 4.5}, 8, 4)


def test_ambiguity_at_the_ends_of_the_range():
    assert not ambiguous({0.0: 0.0, 1.0: 0.0}, 0, 0)
    assert not ambiguous({0.0: LEAST, 1.0: 3 * LEAST}, 0, 0)
    assert ambiguous({0.0: LEAST, 1.0: 3 * LEAST}, 0, LEAST)
    assert ambiguous({0.0: 0.0, 1.0: LEAST}, 0, Fraction(LEAST) / 2)
    assert not ambiguous({0.0: 0.0, 1.0: 1.7e308}, 0, 1e307)
    # The upper end is beyond a float, but not beyond exact numbers.
    assert not ambiguous({0.0: 1e300, 1.0: 1.7e308}, 0, 5e307)
    for width in (0, 1e300):
        assert not ambiguous({3.0: 1.0}, 0, width)


def corners_differ(errors, floor, width):
    """By trying all combinations of the ends of the intervals."""
    ends = [(max(error - width, 0.0), error + width) for error in errors.values()]
    winner = make_oracles.choose(errors, floor)
    return any(
        make_oracles.choose(dict(zip(errors, corner)), floor) != winner
        for corner in itertools.product(*ends)
    )


@pytest.mark.parametrize("count", range(1, 6))
def test_ambiguity_is_what_all_corners_say(count):
    rng, outcomes = np.random.default_rng(count), []
    # Exact in floats, and next to 4, the relative tolerance is 2.2 of these.
    step = 2.0**-40
    for number in range(4_000):
        # Small numbers, so that many ends coincide. Some differ by about the
        # tolerance of relative ties.
        errors = rng.integers(0, 12, count) / 2.0
        if number % 2:
            errors = 4 + rng.integers(-3, 4, count) * step
        grid = rng.permutation(count).astype(float)
        errors = dict(zip(grid.tolist(), errors.tolist()))
        floor = float(rng.integers(0, 10)) / 2
        width = float(rng.integers(0, 6)) / 2 * (step if number % 2 else 1)
        expected = corners_differ(errors, floor, width)
        assert ambiguous(errors, floor, width) == expected
        assert make_oracles.is_ambiguous(errors, floor, width) == expected
        outcomes.append(expected)
    share = np.mean(outcomes)
    assert (share == 0) if count == 1 else (0.05 < share < 0.95)


# Floor and width of data


@pytest.mark.parametrize("scale", [1e-320, 1e-300, 1.0, 1e150, 1e300])
@pytest.mark.parametrize("sizes", [(50,), (1, 49), (7, 20, 23)])
def test_sums_of_squares_in_any_range(scale, sizes):
    values = np.random.default_rng(0).normal(size=50) * scale
    values[:3] *= 1e-3
    total, start = linear._ZERO, 0
    for size in sizes:
        part = values[start : start + size]
        total, start = linear._add_squares(total, part, np.empty(size)), start + size
    exact = sum(Fraction(value) ** 2 for value in values.tolist())
    assert float(linear._exact(total) / exact) == pytest.approx(1, abs=1e-14)
    root = linear._exact(linear._root_of_mean(total, 50))
    assert float(root**2 * 50 / exact) == pytest.approx(1, abs=1e-14)


def test_sums_of_squares_of_very_different_numbers():
    total = linear._ZERO
    for value in (0.0, 1e-320, 1e300, 0.0, 1e-320):
        total = linear._add_squares(total, np.array([value]), np.empty(1))
    assert linear._reported(linear._root_of_mean(total, 1)) == pytest.approx(1e300)
    assert linear._root_of_mean(linear._ZERO, 3) == linear._ZERO
    for value in (math.inf, math.nan):
        assert not math.isfinite(
            linear._add_squares(total, np.array([1.0, value]), np.empty(2))[1]
        )


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("scale", [1e-310, 1e-200, 1.0, 1e200])
def test_the_floor_comes_from_the_rows_before_the_tail(scale, path):
    data = noisy_data(rows=90)
    y = (data.y + 3) * scale
    y[70:] *= 50
    selection, _, _ = select_on(
        path, replace_fields(data, y=y), 90, alpha_tests.GRID, 20, stops=(60, 75)
    )
    # The label of row 69 is only known when the tail begins, at row 70.
    exact = sum(Fraction(value) ** 2 for value in y[:69].tolist()) / 69
    exact *= 64 * 5 * Fraction(EPS) ** 2
    if scale == 1e-310:
        # It would be 0 as a float, but it is not 0.
        assert exact < Fraction(LEAST) ** 2 / 4 and selection.noise_floor == LEAST
        return
    assert float(Fraction(selection.noise_floor) ** 2 / exact) == pytest.approx(1)


def test_targets_of_zero_have_no_floor():
    data = replace_fields(noisy_data(), y=np.zeros(60))
    for path in PATHS:
        selection, ambiguous, _ = select_on(path, data, 60, (0.0, 1.0), 10)
        assert selection.noise_floor == 0 and selection.penalty == 1 and not ambiguous


def width_by_definition(X, y, tail, rcond):
    """G1, from the SVD of the standardized matrix with the weak directions left out.
    No columns are constant or equal."""
    rows, columns = X.shape
    mean, scale = X.mean(axis=0), X.std(axis=0)
    U, s, Vt = np.linalg.svd((X - mean) / scale, full_matrices=False)
    kept = s > (rcond or 0) * s[0]
    U, s, Vt = U[:, kept], s[kept], Vt[kept]
    leverage = np.linalg.norm((tail - mean) / scale @ Vt.T / s) / math.sqrt(len(tail))
    weights = np.linalg.norm(U.T @ (y - y.mean()) / s)
    noise = math.sqrt(columns + 1) * math.sqrt(np.mean(y**2))
    return 4 * EPS * max(noise, leverage * max(s[0] * weights, np.linalg.norm(y)))


@pytest.mark.parametrize("block", [7, linear._BLOCK])
@pytest.mark.parametrize("rcond", [None, 0.8])
@pytest.mark.parametrize("stretch", [0.1, 1.0, 30.0, 1e6])
def test_the_width_by_its_definition(monkeypatch, stretch, rcond, block):
    data = noisy_data(rows=90, scales=[1, 1e-6, 1e5, 3])
    X, y = data.X.copy(), data.y
    X[70:] = X[:70].mean(axis=0) + stretch * (X[70:] - X[:70].mean(axis=0))
    data = replace_fields(data, X=X)
    decomposition = linear._decompose(data, rcond, 69)
    assert (decomposition._rank < 4) == (rcond is not None)
    monkeypatch.setattr(linear, "_BLOCK", block)
    width = float(decomposition.error_width(X[70:]))
    expected = width_by_definition(X[:69], y[:69], X[70:], rcond)
    assert width == pytest.approx(expected, rel=1e-9, abs=0)
    alone = 4 * float(linear._exact(decomposition.error_noise()))
    # The part of the leverage decides far from the rows that were fitted.
    assert width >= alone and (width > 4 * alone) == (stretch >= 30)


def test_the_leverage_of_columns_that_are_equal_only_before_the_tail():
    """The merged value of a row is the mean of the equal columns times the root of
    their number, as in a prediction."""
    rng = np.random.default_rng(0)
    x, other, noise = rng.normal(size=(3, 60))
    y = x + other + noise
    for change in ((0.0, 1e3), (1e3, -1e3)):
        X = np.column_stack([x, x, other])
        X[50:, :2] += change
        decomposition = linear._decompose(make_data(X, y), None, 49)
        tail = (X[50:] - X[:49].mean(axis=0)) / X[:49].std(axis=0)
        merged = np.column_stack([tail[:, :2].sum(axis=1) / math.sqrt(2), tail[:, 2]])
        s, V = decomposition._retained, decomposition._basis
        found = float(linear._exact(decomposition._leverage(X[50:])))
        assert found == pytest.approx(np.sum((merged @ V / s) ** 2), rel=1e-9)


def cancelling_columns(tail, sign=1.0):
    """Four columns that are equal in the rows that are fitted, but not in the tail, and
    a target that makes the errors of two tiny penalties nearly tie."""
    x = np.tile([-1.0, 1.0], 4)
    X = np.vstack([np.repeat(x[:, None], 4, axis=1), np.zeros(4), tail])
    return make_data(sign * X, np.r_[x, 0, 64])


CANCELLED = 26
"""The bound for binary digits that cancel: that of `linear._CANCELLED` and of RFC 0004,
appendix J7, where the reasons are. Not taken from there, so that a change of it shows."""


def cancelling_groups():
    """The same with a group of three columns and a fourth one, which is opposite."""
    x = np.tile([-1.0, 1.0], 4)
    X = np.vstack([np.column_stack([x, -x, x, x]), np.zeros(4)])
    large = 2.0**65
    return make_data(np.vstack([X, [large, large, 32, 464]]), np.r_[x, 0, 124])


LARGE_THAT_CANCEL = {
    "in a group": (
        lambda: cancelling_columns([2.0**65, -(2.0**65), 128, 128]),
        (0.0, 2e-15),
    ),
    "with another column": (cancelling_groups, (0.0, 2.5e-15)),
}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", list(LARGE_THAT_CANCEL))
def test_large_values_that_cancel_do_not_hide_an_ambiguity(name, path):
    """The reproducers: the leverage was 0, so nothing was read again, and the paths
    chose different penalties."""
    make, grid = LARGE_THAT_CANCEL[name]
    data = make()
    selection, flag, rereads = select_on(path, data, 10, grid, 1)
    assert flag and rereads == (path == "incremental")
    assert selection == select_penalty(data, grid, validation_size=1)
    assert linear._decompose(data, None, 8).error_width(data.X[9:]) is None


def test_the_width_with_some_cancellation():
    """By hand: merged, the row is (128 + 128) / sqrt(4), and the only singular value
    is sqrt(4 * 8)."""
    data = cancelling_columns([2.0**20, -(2.0**20), 128, 128])
    width = linear._decompose(data, None, 8).error_width(data.X[9:])
    expected = 4 * EPS * math.sqrt(128**2 / 32 * 8)
    assert float(width) == pytest.approx(expected, rel=1e-12, abs=0)


HALF = 2.0**CANCELLED
AROUND_THE_BOUND = {
    # The quotients are exactly 2^26 - 1, 2^26 and 2^26 + 1.
    "one below": ((HALF, 2 - HALF), False),
    "at the bound": ((HALF + 1, 1 - HALF), False),
    "one above": ((HALF + 2, -HALF), True),
    # One binary digit less and more.
    "half": ((HALF / 2 + 1, 1 - HALF / 2), False),
    "double": ((2 * HALF + 1, 1 - 2 * HALF), True),
    "nothing left": ((HALF, -HALF), True),
}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("unit", [2.0**-300, 1.0, 2.0**300])
@pytest.mark.parametrize("name", list(AROUND_THE_BOUND))
def test_the_bound_for_cancellation(name, unit, path):
    """Two equal columns, whose tail has the sum 2 and larger absolute values. The
    penalties are far from a tie, so nothing else can be ambiguous."""
    tail, flagged = AROUND_THE_BOUND[name]
    if sum(tail):
        assert sum(tail) == 2 and (sum(map(abs, tail)) > 2 * HALF) == flagged
    x = np.tile([-1.0, 1.0], 4)
    X = np.vstack([np.column_stack([x, x]), np.zeros(2), tail])
    data = make_data(X * unit, np.r_[x, 0, 1])
    selection, flag, rereads = select_on(path, data, 10, (0.0, 1.0), 1, stops=(9,))
    # If the sum is 0, all penalties predict the same.
    assert selection.penalty == (0 if sum(tail) else 1)
    assert flag == flagged and rereads == (flagged and path == "incremental")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("power, flagged", [(-1, False), (1, True)])
def test_the_bound_for_cancellation_between_columns(power, flagged, path):
    """Opposite columns, which are not merged. Their directions are rounded, so this is
    one binary digit away from the bound."""
    x = np.tile([-1.0, 1.0], 4)
    large = 2.0 ** (CANCELLED + power)
    X = np.vstack([np.column_stack([x, -x]), np.zeros(2), [large + 1, large - 1]])
    data = make_data(X, np.r_[x, 0, 1])
    selection, flag, rereads = select_on(path, data, 10, (0.0, 1.0), 1, stops=(9,))
    assert selection.penalty == 0
    assert flag == flagged and rereads == (flagged and path == "incremental")


def test_the_quotient_at_the_bound():
    """To the last bit, for sums of squares of any size."""
    square, up, down = 4.0**CANCELLED, math.nextafter(1, 2), math.nextafter(1, 0)
    for exponent in (-5000, 0, 5000):
        total = (exponent, 0.5)
        for factor, cancels in ((down, False), (1.0, False), (up, True)):
            mantissa, power = math.frexp(0.5 * square * factor)
            assert linear._cancels((exponent + power, mantissa), total) == cancels
    zero = linear._ZERO
    assert not linear._cancels(zero, zero) and linear._cancels((-5000, 0.5), zero)
    for value in (math.nan, math.inf):
        assert linear._cancels((0, value), (0, 0.5))
        assert linear._cancels((0, 0.5), (0, value))


@pytest.mark.parametrize("exponent", [0, 10, 24, 30, 40, 65, 300, 900, 1021])
@pytest.mark.parametrize("small", [1e-9, 1.0, 128.0])
def test_the_leverage_is_precise_or_ambiguous(small, exponent):
    """In every order of the columns, against rational arithmetic."""
    large = 2.0**exponent
    for tail in itertools.permutations([large, -large, small, small / 2]):
        data = cancelling_columns(tail)
        leverage = linear._decompose(data, None, 8)._leverage(data.X[9:])
        total, size = (sum(map(Fraction, each)) for each in (tail, map(abs, tail)))
        if size > total * 2**CANCELLED:
            assert math.isnan(leverage[1])
        else:
            found = float(linear._exact(leverage) / (total**2 / 128))
            assert found == pytest.approx(1, rel=2.0**-20, abs=0)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("scale", [1.0, 2.0**40, 2.0**850])
@pytest.mark.parametrize("other", [1, -1])
def test_least_numbers_that_cancel_are_ambiguous(other, scale, path):
    """The reproducer: products of the absolute values vanished too, so it looked like a
    row of zeros. With a larger scale, their quotients do before that."""
    x = np.tile([-1.0, 1.0], 4)
    tail = np.array([LEAST, -LEAST * other])
    X = np.vstack([np.column_stack([x, x * other]) * scale, np.zeros(2), tail])
    data = make_data(X, np.r_[x, 0, 1])
    decomposition = linear._decompose(data, None, 8)
    assert math.isnan(decomposition._leverage(data.X[9:])[1])
    assert decomposition.error_width(data.X[9:]) is None
    selection, flag, rereads = select_on(path, data, 10, (0.0, 1.0), 1)
    assert selection.penalty == 1
    assert flag and rereads == (path == "incremental")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("scale", [1.0, 2.0**40, 2.0**850])
@pytest.mark.parametrize("tail", [(1, 1), (1, 0), (3, -1), (0, -5)])
def test_least_numbers_that_do_not_cancel_are_not_ambiguous(tail, scale, path):
    """All products are below the least number, but none of their digits is lost."""
    x = np.tile([-1.0, 1.0], 4)
    X = np.vstack([np.column_stack([x, x]) * scale, np.zeros(2), np.array(tail) * LEAST])
    data = make_data(X, np.r_[x, 0, 1])
    leverage = linear._decompose(data, None, 8)._leverage(data.X[9:])
    # By hand: merged, the row is sum / sqrt(2), and the singular value sqrt(2 * 8).
    expected = (Fraction(sum(tail)) * Fraction(LEAST) / Fraction(scale)) ** 2 / 32
    found = float(linear._exact(leverage) / expected)
    assert found == pytest.approx(1, rel=1e-14, abs=0)
    _, flag, rereads = select_on(path, data, 10, (0.0, 1.0), 1)
    assert not flag and rereads == 0


@pytest.mark.parametrize("small", [LEAST, 2.0**-600, 1.0])
def test_small_terms_count_next_to_a_column_that_does_not(small):
    """Two groups and a row of zeros. The largest value is in a direction that an
    explicit cutoff drops, so it must not decide the unit of the others."""
    a, b = np.tile([-1.0, 1.0], 8), np.repeat([-1.0, 1.0], 8)
    for other, flagged in ((-small, True), (small, False)):
        X = np.vstack([np.column_stack([a, a, b]), [small, other, 1e300], np.zeros(3)])
        data = make_data(X, np.r_[a, 0, 1])
        # The singular values are sqrt(2 * 16) and sqrt(16).
        decomposition = linear._decompose(data, 0.8, 16)
        assert decomposition._basis.tolist() in ([[1], [0]], [[-1], [0]])
        leverage = decomposition._leverage(data.X[16:])
        assert math.isnan(leverage[1]) == flagged
        if not flagged:
            found = float(linear._exact(leverage) / (Fraction(small) ** 2 / 16))
            assert found == pytest.approx(1, rel=1e-14, abs=0)


def test_a_tail_of_zeros_does_not_cancel():
    data = cancelling_columns([0.0] * 4)
    assert linear._decompose(data, None, 8)._leverage(data.X[9:]) == linear._ZERO


@pytest.mark.parametrize("path", PATHS)
def test_weak_directions_are_no_cancellation(path):
    """The tail is along the strong direction, so the terms of the weak one cancel by
    about the condition number, which is just below that of a reread."""
    x, other = np.random.default_rng(0).normal(size=(2, 60))
    X = np.column_stack([x, x + 3e-6 * other])
    X[50:] = X[:49].mean(axis=0) + 3 * X[:49].std(axis=0)
    data = make_data(X, x + 0.1 * other)
    fitted = linear._decompose(data, None, 49)
    assert 2e5 < fitted._retained[0] / fitted._retained[-1] < 1e6
    assert fitted.error_width(data.X[50:]) is not None
    _, _, rereads = select_on(path, data, 60, (0.0, 1e3), 10, stops=(55,))
    assert rereads == 0


@pytest.mark.parametrize("large, flagged", [(1e6, False), (1e18, True)])
def test_the_leverage_with_means_and_several_rows(large, flagged):
    """Means and scales that are not exact, two groups of columns, and rows of which
    only some differ."""
    rng = np.random.default_rng(0)
    x, z, other, noise = rng.normal(size=(4, 60)) * [[1], [1e-3], [1], [1]] + 0.1
    X = np.column_stack([x, z, x, other, z, x])
    X[52:56, 0] += large
    X[52:56, 2] -= large
    X[55:, 4] += 7
    data = make_data(X, x + other + noise)
    decomposition = linear._decompose(data, None, 49)
    leverage = decomposition._leverage(X[50:])
    assert math.isnan(leverage[1]) == flagged
    if flagged:
        return
    exact = make_oracles.Standardized(X[:49], data.y[:49])
    merged = []
    for row in X[50:].tolist():
        merged.append([])
        for group in ([0, 2, 5], [1, 4], [3]):
            total = sum(Fraction(row[column]) - exact.means[column] for column in group)
            merged[-1].append(float(total) / exact.scales[group[0]] / len(group) ** 0.5)
    s, V = decomposition._retained, decomposition._basis
    expected = np.sum((np.array(merged) @ V / s) ** 2)
    assert float(linear._exact(leverage)) == pytest.approx(expected, rel=1e-9, abs=0)


@pytest.mark.parametrize("path", PATHS)
def test_a_leverage_out_of_range_is_ambiguous(path):
    """The sum of the merged columns is beyond a float."""
    for tail in ([1.7e308] * 4, [1.7e308, 1.7e308, -1.0, 0.0]):
        data = cancelling_columns(tail)
        assert linear._decompose(data, None, 8).error_width(data.X[9:]) is None
    data = cancelling_columns([1e308, 1e308, 0.0, 0.0])
    y = data.y.copy()
    y[:8] *= 1e-10
    selection, flag, rereads = select_on(path, replace_fields(data, y=y), 10, (0, 1), 1)
    assert flag and rereads == (path == "incremental")
    assert all(map(math.isfinite, selection.errors.values()))


def test_the_width_with_weights_larger_than_the_targets():
    """Nearly collinear columns, and a target along what is left of them."""
    x, other, noise = np.random.default_rng(0).normal(size=(3, 60))
    X, y = np.column_stack([x, x + 1e-3 * other]), other + 0.1 * noise
    data = make_data(X, y)
    decomposition = linear._decompose(data, None, 49)
    width = float(decomposition.error_width(X[50:]))
    assert width == pytest.approx(
        width_by_definition(X[:49], y[:49], X[50:], None), rel=1e-9, abs=0
    )
    # Hundreds of times what the size of the targets alone would give.
    s, tail = decomposition._retained, (X[50:] - X[:49].mean(axis=0)) / X[:49].std(axis=0)
    leverage = np.linalg.norm(tail @ decomposition._basis / s) / math.sqrt(10)
    assert width > 100 * 4 * EPS * leverage * np.linalg.norm(y[:49])


@pytest.mark.parametrize("scale", [1e-320, 1e-300, 1e300])
def test_the_width_grows_with_the_unit_of_the_target(scale):
    data = noisy_data(rows=60)
    tail = 40 * data.X[50:]
    plain = linear._decompose(data, None, 49).error_width(tail)
    scaled = replace_fields(data, y=data.y * scale)
    width = linear._decompose(scaled, None, 49).error_width(tail)
    # The smallest targets have three digits only.
    allowed = 0.01 if scale < 1e-308 else 1e-9
    assert float(width / Fraction(scale) / plain) == pytest.approx(1, rel=allowed)


def test_a_width_without_directions():
    data = make_data(np.ones((30, 2)), noisy_data(rows=30).y)
    decomposition = linear._decompose(data, None, 19)
    noise = linear._exact(decomposition.error_noise())
    assert decomposition._rank == 0
    assert decomposition.error_width(data.X[20:]) == 4 * noise
    assert noise > 0
    selection, ambiguous, rereads = select_on("incremental", data, 30, (0.0, 1.0), 10)
    assert selection.penalty == 1 and not ambiguous and not rereads


def test_a_width_that_is_not_finite(monkeypatch):
    """The selection still succeeds, as an ambiguous one."""
    x, other, noise = np.random.default_rng(0).normal(size=(3, 40))
    data = make_data(np.column_stack([x, other * 1e-300]), x + noise)
    tail = data.X[30:].copy()
    decomposition = linear._decompose(data, None, 29)
    assert decomposition.error_width(tail) is not None
    # Divided by a deviation of about 1e-300, this is beyond a float.
    tail[:, 1] = 1e9
    assert decomposition.error_width(tail) is None

    monkeypatch.setattr(linear._Decomposition, "error_width", lambda *_: None)
    data = noisy_data()
    scratch = select_penalty(data, (0.0, 1.0), validation_size=10)
    selection, flag, rereads = select_on("incremental", data, 60, (0.0, 1.0), 10)
    assert flag and rereads == 1 and selection == scratch
    # A single candidate has nothing to be confused with.
    assert select_on("incremental", data, 60, (1.0,), 10)[1:] == (False, 0)


def test_only_the_tail_is_read_for_the_width(monkeypatch):
    monkeypatch.setattr(linear, "_BLOCK", 16)
    data, read = noisy_data(rows=200), []
    fits = linear.ExpandingFits(data)
    fits.select(150, CLEAR_GRID, 50, 0, None)
    standardize = linear._Standardization.standardize_new

    def note(self, X, out, sizes):
        assert out.shape[0] <= 16
        read.append(X)
        return standardize(self, X, out, sizes)

    monkeypatch.setattr(linear._Standardization, "standardize_new", note)
    fits.select(200, CLEAR_GRID, 50, 0, None)
    # Once for all 20 candidates.
    np.testing.assert_array_equal(np.concatenate(read), data.X[150:200])
    # And not at all for a single one, which needs no width.
    read.clear()
    fits.select(200, (1.0,), 50, 0, None)
    assert not read
    assert fits.rereads == 0


# When rows are read again


def right_at_the_limit():
    """The larger penalty has an error at the limit of relative ties, up to less than
    rounding could change it."""
    data = noisy_data()
    slopes = linear._decompose(data, None, 60).ridge(0.0).coefficients
    y = data.y.copy()
    y[40:] = 3 * (data.X[40:] - data.X.mean(axis=0)) @ slopes
    data = replace_fields(data, y=y)
    low, high = select_penalty(data, (0.0, 1e-6), validation_size=20).errors.values()
    return data, 1e-12 * 1e-6 / ((high / low) ** 2 - 1)


def test_an_ambiguous_selection_reads_all_rows_again():
    data, penalty = right_at_the_limit()
    for factor, expected in ((1, True), (0.9, False), (1.1, False)):
        grid = (0.0, factor * penalty)
        scratch, flag, _ = select_on("from scratch", data, 60, grid, 20)
        assert flag == expected
        selection, flag, rereads = select_on("incremental", data, 60, grid, 20, (50,))
        assert flag == expected and rereads == expected
        assert selection.penalty == scratch.penalty
        if expected:
            assert selection == scratch
        else:
            assert scratch.penalty == (grid[1] if factor < 1 else 0)


def test_a_selection_is_read_again_only_once():
    """If the rank is in doubt as well, the rows have been read already."""
    data, penalty = right_at_the_limit()
    # Twice a column, plus another: collinear up to rounding.
    X = np.column_stack([data.X, 2 * data.X[:, 0] + data.X[:, 1]])
    data = replace_fields(
        data, X=X, feature_names=(*data.feature_names, "sum"), spec=data.spec
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(linear, "_is_ambiguous", lambda *_: True)
        selection, flag, rereads = select_on(
            "incremental", data, 60, (0.0, penalty), 20, rcond=0
        )
    assert flag and rereads == 1
    options = {"validation_size": 20, "rcond": 0}
    assert selection == select_penalty(data, (0.0, penalty), **options)


def ordinary_data(rng):
    rows, columns = int(rng.integers(60, 400)), int(rng.integers(1, 9))
    X = rng.normal(size=(rows, columns)) + rng.normal(size=columns)
    signal = X @ rng.normal(size=columns)
    return make_data(X, signal + rng.choice([0.3, 1, 3]) * rng.normal(size=rows))


def test_clear_winners_read_nothing_again():
    rng = np.random.default_rng(0)
    for _ in range(50):
        data = ordinary_data(rng)
        rows = len(data)
        _, flag, rereads = select_on(
            "incremental", data, rows, CLEAR_GRID, rows // 5, (rows * 3 // 4,)
        )
        assert not flag and not rereads


def test_few_ordinary_selections_are_ambiguous():
    rng, flags, read = np.random.default_rng(20261229), [], []
    grids = (CLEAR_GRID, alpha_tests.GRID, (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0))
    for number in range(1_000):
        data = ordinary_data(rng)
        grid, rows = grids[number % 3], len(data)
        selection, flag, rereads = select_on("incremental", data, rows, grid, rows // 5)
        assert rereads == flag
        scratch, expected, _ = select_on("from scratch", data, rows, grid, rows // 5)
        assert scratch.penalty == selection.penalty and flag == expected
        flags.append(flag), read.append(rereads)
    assert len(flags) == 1_000 and np.mean(flags) == np.mean(read) <= 0.02


# How far the paths are apart


def many_rows():
    """The last target is right at the limit of relative ties, on another side of it
    for each path if rows are added one by one."""
    data = noisy_data(5_002, 2, 1)
    y = data.y.copy()
    y[-1] = -3.9181568642383677
    return make_data(data.X, y), (0.0, 1.0)


def test_the_choice_from_scratch_with_many_rows():
    data, grid = many_rows()
    selection, flag, rereads = select_on("from scratch", data, 5_002, grid, 1)
    # Rounding of a single reduction does not reach as far as the limit.
    assert selection.penalty == 0 and not flag and rereads == 0


@LAYER_2
def test_many_small_updates_add_up_to_no_other_choice():
    """Row by row, rounding of the triangle adds up."""
    data, grid = many_rows()
    expected = select_penalty(data, grid, validation_size=1).penalty
    fits = linear.ExpandingFits(data)
    for rows in range(4, 5_001):
        fits._known.update(rows)
    assert fits.select(5_002, grid, 1, 0, None).penalty == expected


NEARLY_COLLINEAR = {38: "-0x1.fa6d9f6157bc0p-3", 13: "0x1.7c227b26cae0ap-3"}
"""Last targets of the tail by seed, at the limit of relative ties."""


def nearly_collinear_run(seed):
    a, b, noise = np.random.default_rng(seed).normal(size=(3, 201))
    X, y = np.column_stack([a, a + 1e-4 * b]), a + noise
    y[-1] = float.fromhex(NEARLY_COLLINEAR[seed])
    data = make_data(np.r_[X, X[:2]], np.r_[y, y[:2]], sample_interval_ns=10)
    make = lambda: SelectedRidgeModel(penalties=(0.0, 1.0), validation_size=1)  # noqa: E731
    return data, make, CausalSchedule(first_test=102, test_size=100, min_train_size=50)


@pytest.mark.parametrize("seed, penalties", [(38, [1, 1]), (13, [0, 1])])
def test_runs_from_scratch_with_nearly_collinear_columns(seed, penalties):
    data, make, schedule = nearly_collinear_run(seed)
    folds = run_walk_forward(make, data.features, data, schedule).folds
    assert [fold.n_train for fold in folds] == [101, 201]
    assert [fold.model.result.penalty for fold in folds] == penalties
    assert [fold.model.result.rank for fold in folds] == [2, 2]


@LAYER_2
@pytest.mark.parametrize("seed", list(NEARLY_COLLINEAR))
def test_residuals_count_for_nearly_collinear_columns(seed):
    data, make, schedule = nearly_collinear_run(seed)
    assert_runs_agree(data, make, schedule)
    one, other = (
        run_walk_forward(make, data.features, data, schedule, incremental=incremental)
        for incremental in (True, False)
    )
    np.testing.assert_allclose(
        one.folds[-1].signal.predictions, other.folds[-1].signal.predictions, rtol=1e-10
    )


def large_residuals():
    """Two nearly collinear columns, and a target of which nothing is along what they
    differ by, so that rounding moves the error without a penalty by far more than the
    width. The last target makes both candidates nearly tie."""
    a, b, noise = np.random.default_rng(0).normal(size=(3, 201))
    X, y = np.column_stack([a, a + 1e-5 * b]), a + noise
    Z = np.column_stack([a, b, np.ones(201)])[:199]
    y[:199] -= Z @ np.linalg.lstsq(Z, noise[:199], rcond=None)[0]
    y[-1] = float.fromhex("-0x1.1a0cdb75a1b28p-1")
    return X, y


def in_another_order(X, y, seed):
    """With the rows that the candidates are fitted to in a random order."""
    order = np.r_[np.random.default_rng(seed).permutation(199), 199, 200]
    return make_data(X[order], y[order])


def test_large_residuals_do_not_make_the_order_of_the_rows_count():
    X, y = large_residuals()
    grid, expected = (0.0, 1.0), None
    for seed in range(200):
        data = in_another_order(X, y, seed)
        selection, decomposition = linear._select(
            data, 201, grid, 1, 0, lambda n: linear._decompose(data, None, n)
        )
        assert not decomposition.ambiguous_rank and not decomposition.ambiguous_penalty
        assert selection == select_penalty(data, grid, validation_size=1)
        assert selection.penalty == 1
        # Not only the winner, but every bit.
        bits = bits_of_selection(data, 201, grid, 1)
        expected = expected or bits
        assert bits == expected


def test_large_residuals_would_make_the_order_of_the_rows_count():
    """If they were read in the order they have, errors would differ by far more than
    the width, which says nothing about residuals."""
    X, y = large_residuals()
    errors = []
    for seed in range(50):
        data = in_another_order(X, y, seed)
        errors.append(select_as_given(data, 201, (0.0, 1.0), 1)[0].errors[0.0])
    width = float(linear._decompose(data, None, 199).error_width(X[200:]))
    assert max(errors) - min(errors) > 100 * width


@pytest.mark.parametrize("target", [None, "0x1.783e3374e496ep+0"])
def test_exchanged_zeros_do_not_choose_the_penalty(target):
    """Two rows that differ in the sign of zeros only, in columns whose mean is exactly
    0, and nearly collinear columns with large residuals."""
    m = 10
    for seed in range(1 if target else 20):
        rng = np.random.default_rng(seed)
        a, b, _ = np.round(rng.normal(size=(3, m)) * 2**20) / 2**20
        A, B = np.r_[a, -a, 0, 0], np.r_[b, -b, 0, 0]
        X = np.c_[A, A + 2**-17 * B] + 0.0
        X[-1] = -0.0
        noise = rng.normal(size=2 * m)
        G = np.c_[A, B, np.ones(2 * m + 2)][:-2]
        noise -= G @ np.linalg.lstsq(G, noise, rcond=None)[0]
        y = A + np.r_[noise, 0, 0] + 0.7
        y[-2:] = 0
        # One row whose label is not known yet, and the tail.
        X = np.r_[X, [[1, 1], [1, 1 + 2**-17]]]
        y = np.r_[y, 0, float.fromhex(target) if target else 1.5]
        swapped = np.r_[:20, 21, 20, 22, 23]
        one, other = (
            bits_of_selection(make_data(X[order], y[order]), 24, (0.0, 1.0), 1)
            for order in (np.arange(24), swapped)
        )
        # In every bit, not only the winner.
        assert one == other


@LAYER_2
def test_large_residuals_on_the_incremental_path():
    """It reduces the rows in the order in which they come, here one by one."""
    X, y = large_residuals()
    expected = select_penalty(make_data(X, y), (0.0, 1.0), validation_size=1).penalty
    for seed in range(50):
        fits = linear.ExpandingFits(in_another_order(X, y, seed))
        for rows in range(5, 200):
            fits._known.update(rows)
        assert fits.select(201, (0.0, 1.0), 1, 0, None).penalty == expected


def errors_on(decomposition, X, y, grid):
    predictions, scratch = np.empty(len(X)), np.empty(len(X))
    for penalty in grid:
        linear._predict(decomposition.ridge(penalty), X, predictions, scratch)
        error = linear._root_mean_square_difference(y, predictions.copy(), scratch)
        yield linear._exact(error)


def nearly_collinear(rng, rows, distance):
    x, other, noise = rng.normal(size=(3, rows))
    return np.column_stack([x, x + distance * other]), x + noise


def orthogonal_to_the_weak_direction(rng, rows, distance):
    """As good as nothing of the target along what the columns differ by, so that the
    residuals are all that rounding can bring in."""
    X, y = nearly_collinear(rng, rows, distance)
    Z = np.column_stack([np.ones(rows), X[:, 0], (X[:, 1] - X[:, 0]) / distance])
    return X, X[:, 0] + y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def off_the_plane(rng, rows, distance):
    """Exactly collinear, but for the tail."""
    x, other, noise = np.round(rng.normal(size=(3, rows)) * 256) / 256
    X = np.column_stack([x, 2 * x, other])
    X[-10:, 1] = rng.normal(size=10) / distance**0.5
    return X, x + other + noise


def equal_but_for_the_tail(rng, rows, distance):
    X, y = nearly_collinear(rng, rows, distance)
    X[:-10, 1] = X[:-10, 0]
    X[-10:, 1] = rng.normal(size=10) / distance**0.5
    return X, y


@functools.cache
def shares_of_the_width(make, distance):
    """What the errors of each candidate on both paths differ by, but for the rounding
    of the errors themselves, relative to the width; whether the rows were added in few
    steps or in many. Also the condition numbers."""
    grid, shares, kappas = (0.0, 1e-10, 1e-6, 1e-3, 1.0), [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        rows = int(rng.integers(60, 300))
        X, y = make(rng, rows, distance)
        data, known = make_data(X, y), rows - 10
        reference = linear._decompose(data, None, known)
        expected = list(errors_on(reference, X[known:], y[known:], grid))
        kappas.append(reference._retained[0] / reference._retained[-1])
        for steps in (1, 2, known - 5):
            state = linear._RunningTriangle(data, selects=True)
            for stop in np.linspace(5, known, steps + 1).astype(int).tolist():
                state.update(stop)
            fitted = state.decompose(None)
            if fitted is None:
                continue  # All rows are read again.
            width = fitted.error_width(X[known:])
            errors = errors_on(fitted, X[known:], y[known:], grid)
            for ours, theirs in zip(errors, expected, strict=True):
                apart = abs(ours - theirs) - Fraction(4 * EPS) * theirs
                shares.append(float(apart / width))
    return shares, kappas


TOWARDS_COLLINEAR = [
    pytest.param(make, distance, id=f"{make.__name__}-{distance}")
    for make in (
        nearly_collinear,
        orthogonal_to_the_weak_direction,
        off_the_plane,
        equal_but_for_the_tail,
    )
    for distance in (1e-3, 1e-4, 1e-5, 3e-6)
]


@pytest.mark.parametrize("make, distance", TOWARDS_COLLINEAR)
def test_the_width_is_compared_where_it_matters(make, distance):
    """What the next test compares, and not whether the paths agree."""
    shares, kappas = shares_of_the_width(make, distance)
    assert len(kappas) == 40 and len(shares) >= 100
    if make in (nearly_collinear, orthogonal_to_the_weak_direction):
        assert 1 / distance < min(kappas) and max(kappas) < 1e6
    assert max(shares) > 1e-3, "the width should not be far too large"


@LAYER_2
@pytest.mark.parametrize("make, distance", TOWARDS_COLLINEAR)
def test_the_width_bounds_what_the_paths_differ_by(make, distance):
    assert max(shares_of_the_width(make, distance)[0]) <= 1


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("unit", [1.0, 1e-300])
@pytest.mark.parametrize("make", [OlsModel, lambda: OlsModel(solver="svd", rcond=1e-9)])
def test_targets_of_very_different_sizes(make, unit, path):
    """What vanishes in a sum of squares is no reason to fail, even if NumPy is told
    to raise an error."""
    y = np.array([1.0, 1e-200, 1, 2, 3, 4, 5, 6]) * unit
    data = make_data(np.arange(8.0)[:, None], y)
    expected, model = make().fit(data), make()
    selected = select_penalty(data, (0.0, 1.0), validation_size=2)
    with np.errstate(all="raise"):
        fits = linear.ExpandingFits(data)
        if path == "from scratch":
            model.fit(data)
            again = select_penalty(data, (0.0, 1.0), validation_size=2)
        else:
            for rows in (4, 8):
                fits.fit(model, rows)
            again = fits.select(8, (0.0, 1.0), 2, 0, None)
    alpha_tests.assert_close_fits(model, expected, data.features)
    assert again.penalty == selected.penalty
    assert again.noise_floor == pytest.approx(selected.noise_floor, rel=1e-14, abs=0)


def test_only_selections_look_at_the_size_of_the_target(monkeypatch):
    data, calls, add = noisy_data(rows=90), [], linear._add_squares
    monkeypatch.setattr(linear, "_add_squares", lambda *a: (calls.append(a), add(*a))[1])
    fits = linear.ExpandingFits(data)
    OlsModel().fit(data)
    for rows in (40, 90):
        fits.fit(OlsModel(), rows)
    assert not calls
    fits.select(90, (0.0, 1.0), 10, 0, None)
    assert calls and fits.rereads == 0


# A failed update


def snapshot(state):
    return copy.deepcopy(vars(state) | {"_dataset": None})


@pytest.mark.parametrize("start", [0, 5, 30])
@pytest.mark.parametrize("failing", [1, 2, 3])
def test_a_failure_in_any_block_undoes_all_of_them(monkeypatch, start, failing):
    monkeypatch.setattr(linear, "_BLOCK", 20)
    data = noisy_data(rows=90)
    fits, fresh = linear.ExpandingFits(data), linear.ExpandingFits(data)
    states = fits._known, fits._whole
    for state in (*states, fresh._known, fresh._whole):
        state.update(start)
    before, qr = [snapshot(state) for state in states], np.linalg.qr
    for state, old in zip(states, before):
        calls = []

        def fail(*args, **kwargs):
            calls.append(args)
            if len(calls) == failing:
                raise np.linalg.LinAlgError("no convergence")
            return qr(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(np.linalg, "qr", fail)
            with pytest.raises(np.linalg.LinAlgError):
                state.update(start + 41)
        assert len(calls) == failing
        np.testing.assert_equal(snapshot(state), old)
    # Fewer rows than some of the blocks had, then more.
    for rows in (start + 12, 90):
        models = [
            SelectedRidgeModel(penalties=alpha_tests.GRID, validation_size=5)
            for _ in range(2)
        ]
        fits.fit(models[0], rows), fresh.fit(models[1], rows)
        alpha_tests.assert_same_bits(models[0].result, models[1].result)
    assert fits.rereads == fresh.rereads == 0


@pytest.mark.parametrize("stage", list(alpha_tests.STAGES))
def test_a_failure_after_the_selection_undoes_it_too(monkeypatch, stage):
    data = alpha_tests.deficient_data(rows=90)
    model = SelectedRidgeModel(penalties=alpha_tests.GRID, validation_size=10)
    fits = linear.ExpandingFits(data)
    fits.fit(model, 40)
    states = fits._known, fits._whole
    before, result = [snapshot(state) for state in states], model.result
    with monkeypatch.context() as patch:
        # The second decomposition is that of the winner's final fit.
        alpha_tests.fail_at(patch, stage, 2)
        with pytest.raises(np.linalg.LinAlgError):
            fits.fit(model, 80)
    assert model.result is result
    for state, old in zip(states, before):
        np.testing.assert_equal(snapshot(state), old)
    # A prefix between both needs no other rows.
    fits.fit(model, 60)
    fresh = SelectedRidgeModel(penalties=alpha_tests.GRID, validation_size=10)
    part = data.take(slice(0, 60))
    alpha_tests.assert_close_fits(model, fresh.fit(part), part.features)
    assert fits.rereads == 0


@pytest.mark.parametrize("failing", [2, 4], ids=["selection", "final fit"])
def test_a_failure_while_reading_all_rows_again_is_not_counted(monkeypatch, failing):
    """Each fit has two decompositions for the selection and two for the final fit, of
    which the second one is of the rows themselves."""
    data = alpha_tests.deficient_data(rows=90, offset=1e5)
    make = lambda: SelectedRidgeModel(  # noqa: E731
        penalties=alpha_tests.GRID, validation_size=10
    )
    fits, model = linear.ExpandingFits(data), make()
    fits.fit(model, 40)
    states = fits._known, fits._whole
    before, result = [snapshot(state) for state in states], model.result
    assert fits.rereads == 2
    with monkeypatch.context() as patch:
        alpha_tests.fail_at(patch, "original decomposition", failing)
        with pytest.raises(np.linalg.LinAlgError):
            fits.fit(model, 80)
    assert model.result is result and fits.rereads == 2
    for state, old in zip(states, before):
        np.testing.assert_equal(snapshot(state), old)
    fits.fit(model, 80)
    assert fits.rereads == 4
    alpha_tests.assert_same_bits(model.result, make().fit(data.take(slice(0, 80))).result)


def test_a_failed_update_leaves_no_trace(monkeypatch):
    X, y = noisy_data(rows=80).X.copy(), noisy_data(rows=80).y * 1.0
    # Things that only rows from 45 on tell: extremes, unequal and varying columns.
    X[:, 1], X[:, 3] = X[:, 0], 1
    X[55:, 1], X[55:, 3], y[55:] = 100, 2, 1e4
    data = make_data(X, y)
    fits = linear.ExpandingFits(data)
    model = SelectedRidgeModel(penalties=alpha_tests.GRID, validation_size=10)
    fits.fit(model, 40)
    states = fits._known, fits._whole
    before = [snapshot(state) for state in states]
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("no convergence")

        patch.setattr(np.linalg, "qr", fail)
        for state in states:
            with pytest.raises(np.linalg.LinAlgError):
                state.update(80)
    for state, old in zip(states, before):
        np.testing.assert_equal(snapshot(state), old)
    # Rows between those before the failure and those of the failed update.
    for rows in (50, 80):
        part = data.take(slice(0, rows))
        fits.fit(model, rows)
        fresh = SelectedRidgeModel(penalties=alpha_tests.GRID, validation_size=10)
        alpha_tests.assert_close_fits(model, fresh.fit(part), part.features)
    assert fits.rereads == 0


# The least targets


@pytest.mark.parametrize("solver", ["qr", "svd"])
def test_fits_to_the_least_numbers_are_accepted(solver):
    """A weight that was rounded to the least number itself can belong to a
    coefficient that was rounded to 0."""
    zeros = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        x, y = np.round(rng.normal(size=(2, 30)))
        fit = OlsModel(solver=solver).fit(make_data(x[:, None], y * LEAST)).result
        zeros += bool(fit.weights[0]) and not fit.coefficients[0]
    assert zeros > 0


def test_how_much_of_a_vanished_parameter_rounding_explains():
    same = functools.partial(linear._same_slope, rows=30)
    # The weight stands for 0.5 to 1.5 of the least number, and 0 for up to 0.5 of it.
    assert same(0.0, LEAST, 1.3) and same(0.0, -LEAST, 1.0)
    assert not same(0.0, LEAST, 0.99) and same(0.0, 2 * LEAST, 3.0)
    assert not same(0.0, 2 * LEAST, 2.9)
    assert same(LEAST, 0.0, 1 / 1.3) and same(LEAST, 0.0, 1.0)
    assert not same(LEAST, 0.0, 1.01) and not same(2 * LEAST, 0.0, 0.34)
    # Next to ordinary numbers, half of the least one is nothing.
    assert not same(0.0, 1.0, 1.0) and not same(1.0, 0.0, 1.0)


# The result


@pytest.mark.parametrize("floor", [-1, -LEAST, math.nan, math.inf, "1", None, True])
def test_invalid_floors(floor):
    with pytest.raises(ValueError, match="noise_floor"):
        PenaltySelection(penalty=0, errors={0: 1.0}, noise_floor=floor)


def test_candidates_that_are_the_same_float():
    """The second one would replace the error of the first, and 1 would win."""
    with pytest.raises(ValueError, match="distinct"):
        PenaltySelection(penalty=1, errors={2**53: 0, 2**53 + 1: 2, 1: 1})
    # The next integer that is a float of its own.
    selection = PenaltySelection(penalty=2**53, errors={2**53: 0, 2**53 + 2: 2, 1: 1})
    assert dict(selection.errors) == {2.0**53: 0, 2.0**53 + 2: 2, 1.0: 1}
    assert pickle.loads(pickle.dumps(selection)) == selection


def test_the_floor_is_a_field_like_the_others():
    selection = select_penalty(noisy_data(), alpha_tests.GRID, validation_size=10)
    assert selection.noise_floor > 0
    twins = [
        copy.copy(selection),
        copy.deepcopy(selection),
        *(pickle.loads(pickle.dumps(selection, p)) for p in range(2, 6)),
    ]
    for twin in [selection, *twins]:
        assert twin == selection and twin.noise_floor == selection.noise_floor
        alpha_tests.assert_frozen(twin)
    assert replace_fields(selection, noise_floor=0) != selection
    plain = PenaltySelection(penalty=0, errors={0: 1.0})
    assert plain.noise_floor == 0
    negative = PenaltySelection(penalty=0, errors={0: 1.0}, noise_floor=-0.0)
    assert math.copysign(1, negative.noise_floor) == 1
    stored = PenaltySelection(penalty=0, errors={0: 1.0}, noise_floor=np.float32(2))
    assert type(stored.noise_floor) is float


FACTOR = 1 + 2252 * EPS
"""The limit of relative ties, as a float."""


@pytest.mark.parametrize(
    ("errors", "floor", "possible"),
    [
        # Exact zeros, which only stand for themselves.
        ((0.0, 0.0), 0.0, {1}),
        ((0.0, LEAST), 0.0, {0}),
        ((LEAST, 0.0), 0.0, {1}),
        ((0.0, 1.0), 0.5, {0}),
        ((0.0, 1.0), 1.0, {0, 1}),
        ((0.0, 1.0), 2.0, {1}),
        # The least positive float: any error up to 1.5 of it, and any floor.
        ((LEAST, LEAST), 0.0, {0, 1}),
        ((0.0, LEAST), LEAST, {0, 1}),
        ((LEAST, 2 * LEAST), 0.0, {0, 1}),
        ((LEAST, 3 * LEAST), 0.0, {0}),
        ((LEAST, 3 * LEAST), LEAST, {0}),
        ((LEAST, 3 * LEAST), 2 * LEAST, {0, 1}),
        ((LEAST, 3 * LEAST), 4 * LEAST, {1}),
        ((0.0, 5 * LEAST), LEAST, {0}),
        # Below full precision, by half of the least float on either side.
        ((1000 * LEAST, 1001 * LEAST), 0.0, {0, 1}),
        ((1000 * LEAST, 1002 * LEAST), 0.0, {0}),
        ((1001 * LEAST, 1000 * LEAST), 0.0, {1}),
        ((TINY, TINY - LEAST), 0.0, {1}),
        ((TINY, TINY), 0.0, {1}),
        ((TINY / 2**12, TINY / 2**12 + LEAST), 0.0, {0, 1}),
        ((TINY / 2**12, TINY / 2**12 * (1 + 2.0**-39)), 0.0, {0}),
        # Ordinary values, where half a spacing hardly matters.
        ((1.0, 1.0), 0.0, {1}),
        ((1.0, FACTOR), 0.0, {0, 1}),
        ((1.0, FACTOR - 2 * EPS), 0.0, {1}),
        ((1.0, FACTOR + 2 * EPS), 0.0, {0}),
        ((1.0, 2.0), 0.0, {0}),
        ((1.0, 2.0), 3.0, {1}),
        ((1.0, 2.0), 1.5, {0}),
        ((3.0, 2.0, 1.0), 2.5, {2}),
        ((1.0, 2.0, 3.0), 2.5, {1}),
        ((1e300, 1.7e308), 0.0, {0}),
        ((1.7976931348623157e308, 1.7976931348623157e308), 0.0, {1}),
    ],
)
def test_which_choices_are_possible(errors, floor, possible):
    errors = {float(number): error for number, error in enumerate(errors)}
    for penalty in errors:
        fields = {"penalty": penalty, "errors": errors, "noise_floor": floor}
        if penalty in possible:
            selection = PenaltySelection(**fields)
            assert pickle.loads(pickle.dumps(selection)) == selection
        else:
            with pytest.raises(ValueError, match="smallest error"):
                PenaltySelection(**fields)


def test_what_reported_numbers_stand_for():
    unit = Fraction(LEAST)
    assert linear._rounded_from(0.0) == (0, 0)
    assert linear._rounded_from(2 * LEAST) == (unit * 3 / 2, unit * 5 / 2)
    low, high = linear._rounded_from(LEAST)
    assert 0 < low < unit / 2**60 and high == unit * 3 / 2
    # The spacing halves below a power of 2.
    assert linear._rounded_from(1.0) == (1 - Fraction(EPS) / 4, 1 + Fraction(EPS) / 2)
    assert linear._rounded_from(1.5) == tuple(
        Fraction(1.5) + Fraction(sign * EPS) / 2 for sign in (-1, 1)
    )
    top = 1.7976931348623157e308
    assert sum(linear._rounded_from(top)) == 2 * Fraction(top)


def test_possible_choices_are_those_of_some_numbers():
    """Compares with trying many numbers that round to the given ones, in units of
    the least positive float."""
    points = {0: (0.0,), 1: (1e-6, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)}
    points |= {n: tuple(n + step / 4 for step in range(-2, 3)) for n in (2, 3)}
    outcomes = set()
    for *errors, floor in itertools.product(range(4), repeat=3):
        found = set()
        for *exact, limit in itertools.product(*(points[n] for n in (*errors, floor))):
            found.add(make_oracles.choose(dict(enumerate(exact)), limit))
        given = {float(n): error * LEAST for n, error in enumerate(errors)}
        allowed = {n for n in given if linear._can_be_best(n, given, floor * LEAST)}
        assert allowed == found, (errors, floor)
        outcomes.add(len(found))
    assert outcomes == {1, 2}


def test_every_result_is_accepted():
    """Whatever errors and floor are before they are rounded."""
    rng, lost = np.random.default_rng(0), 0
    for number in range(4_000):
        count = int(rng.integers(1, 6))
        # Around the least float, around full precision, or ordinary.
        power = int(rng.choice([-1078, -1074, -1070, -1023, 0]))
        spread = 1e-12 if number % 3 else 0.5
        mantissas = 0.5 + rng.uniform(0, spread, count) * rng.integers(0, 2, count)
        errors = {
            float(n): (power + int(rng.integers(0, 2)) * (number % 2), float(m))
            for n, m in enumerate(mantissas)
        }
        if number % 7 == 0:
            errors[0.0] = linear._ZERO
        floor = (power + int(rng.integers(-3, 3)), float(rng.uniform(0.5, 1)))
        floor = floor if number % 5 else linear._ZERO
        selection = PenaltySelection(
            penalty=linear._best_penalty(errors, floor),
            errors={p: linear._reported(error) for p, error in errors.items()},
            noise_floor=linear._reported(floor),
        )
        assert (selection.noise_floor > 0) == (floor[1] > 0)
        lost += selection.penalty != linear._best_penalty(
            in_parts(selection.errors), math.frexp(selection.noise_floor)[::-1]
        )
    assert lost > 50, "rounding should change some choices"


def test_results_for_the_least_numbers_are_accepted():
    rng, grid = np.random.default_rng(1), (0.0, 1e-9, 0.01, 0.1, 1.0, 10.0)
    for _ in range(400):
        x = np.concatenate([[-1.0, 1, 1, -1, 0], rng.integers(-3, 4, 9) / 2])
        unit = LEAST * 2.0 ** rng.integers(0, 56)
        y = np.concatenate([x[:4], [0], np.round(3 * x[5:])]) * unit
        data = make_data(x[:, None], y)
        selection = select_penalty(data, grid, validation_size=9)
        assert selection.noise_floor >= LEAST
        assert pickle.loads(pickle.dumps(selection)) == selection


# Pickles


BASELINE = FOLDER / "penalty_selection_45f1fcf.pkl"


def test_selections_of_the_baseline_can_be_loaded():
    stored = pickle.loads(BASELINE.read_bytes())
    assert {name: len(each) for name, each in stored.items()} == {
        "ordinary": 40,
        "subnormal": 80,
        "relative tie": 40,
    }
    # The field did not exist, so these did not store it.
    assert b"noise_floor" not in BASELINE.read_bytes()
    for selection in itertools.chain(*stored.values()):
        assert type(selection) is PenaltySelection and selection.noise_floor == 0.0
        alpha_tests.assert_frozen(selection)
        fields = {f.name: getattr(selection, f.name) for f in dataclasses.fields(selection)}
        for twin in (
            PenaltySelection(**fields),
            copy.copy(selection),
            copy.deepcopy(selection),
            pickle.loads(pickle.dumps(selection)),
        ):
            assert twin == selection and twin.noise_floor == 0.0
        assert b"noise_floor" in pickle.dumps(selection)
    subnormal = stored["subnormal"]
    assert any(0 < min(each.errors.values()) < TINY for each in subnormal)
    # Pairs of neighbouring penalties, of which one ties and the next one does not.
    limits = stored["relative tie"]
    for ties, differs in zip(limits[::2], limits[1::2]):
        assert ties.penalty == max(ties.errors) and differs.penalty == 0
        assert max(differs.errors) == math.nextafter(ties.penalty, 1)


def test_old_pickles_are_still_checked():
    rebuild, (cls, values) = PenaltySelection(
        penalty=0, errors={0: 1.0, 1: 2.0}
    ).__reduce__()
    del values["noise_floor"]
    assert rebuild(cls, dict(values)).noise_floor == 0.0
    with pytest.raises(ValueError, match="smallest error"):
        rebuild(cls, values | {"penalty": 1.0})


@pytest.mark.parametrize("name", list(alpha_tests.every_result()))
def test_only_the_floor_may_be_missing(name):
    """Every other field of every type is needed."""
    result = alpha_tests.every_result()[name]
    rebuild, (cls, values) = result.__reduce__()
    assert ("_added_fields" in vars(cls)) == (cls is PenaltySelection)
    for field in values:
        if (cls, field) == (PenaltySelection, "noise_floor"):
            continue
        rest = {key: value for key, value in values.items() if key != field}
        with pytest.raises((AttributeError, TypeError, ValueError)):
            rebuild(cls, rest)
