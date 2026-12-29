"""Linear models and the causal walk-forward runner."""

import copy
import dataclasses
import gc
import importlib.util
import inspect
import itertools
import math
import pickle
import re
import threading
import tracemalloc
import warnings
import weakref
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

import lob_engine
import reference as ref
from conftest import random_records
from lob_engine import PRICE_INVALID
from lob_engine.alpha import (
    AlphaDataset,
    AlphaModel,
    CausalSchedule,
    FeatureMatrix,
    FeatureSpec,
    FoldResult,
    LinearFit,
    OlsModel,
    PenaltySelection,
    RidgeModel,
    SelectedRidgeModel,
    SignalResult,
    WalkForwardResult,
    build_alpha_dataset,
    build_feature_matrix,
    linear,
    run_walk_forward,
    select_penalty,
    walk_forward,
)
from lob_engine.alpha.types import check_same_features

NAN, INF = math.nan, math.inf
STEP = 500
"""Distance of rows on the time grids, in ns."""


LEAST = 5e-324
"""The smallest positive float."""


# Data


def make_data(X, y, horizon=1, rows=None, times=None, label_times=None, **about):
    """A dataset with any X and y. By default, row i is known at 10 i."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    rows = np.arange(len(X)) if rows is None else np.asarray(rows)
    names = ("ofi_l1", *(f"x{column}" for column in range(2, X.shape[1] + 1)))
    known = {"extracted_depth": 1, "selected_depth": 1, "target": "midprice"}
    return AlphaDataset(
        X=X,
        y=y,
        timestamps_ns=rows * 10 if times is None else np.asarray(times),
        source_indices=rows,
        label_end_indices=rows + horizon,
        label_end_timestamps_ns=(
            (rows + horizon) * 10 if label_times is None else np.asarray(label_times)
        ),
        feature_names=names,
        spec=FeatureSpec(**(known | {"horizon_steps": horizon} | about)),
    )


def noisy_data(rows=60, columns=4, seed=0, scales=None, **about):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, columns)) + rng.normal(size=columns)
    X *= np.ones(columns) if scales is None else scales
    y = X @ (rng.normal(size=columns) / X.std(axis=0)) + rng.normal(size=rows) + 0.5
    return make_data(X, y, **about)


def replace_fields(instance, **changes):
    fields = {f.name: getattr(instance, f.name) for f in dataclasses.fields(instance)}
    return type(instance)(**(fields | changes))


class Table:
    """Stands in for a FeatureResult, with columns a test can choose."""

    def __init__(self, columns):
        self.columns = columns

    def as_numpy(self):
        return dict(self.columns)


def grid_columns(rows=400, levels=2, seed=0):
    """A time grid whose prices follow the first level of order flow."""
    rng = np.random.default_rng(seed)
    ofi = rng.normal(size=(rows, levels))
    moves = np.round(ofi[:, 0] + rng.normal(size=rows))
    bid = 10_000 + np.concatenate([[0], np.cumsum(moves[:-1])]).astype(np.int64)
    spread = rng.integers(1, 4, rows)
    columns = {
        "timestamp_ns": np.arange(rows, dtype=np.int64) * STEP,
        "bid_px": bid,
        "ask_px": bid + spread,
        "spread_ticks": spread,
        "midprice": bid + spread / 2,
        "ofi": ofi,
        "imbalance_l1": rng.uniform(-1, 1, rows),
        "imbalance_lk": rng.uniform(-1, 1, rows),
    }
    drop_side(columns, rng.random(rows) < 0.05)
    return columns


def drop_side(columns, rows):
    for name in ("bid_px", "spread_ticks"):
        columns[name][rows] = PRICE_INVALID
    columns["midprice"][rows] = NAN


def inputs(table, horizon=3, interval=STEP, source_id="t", **about):
    about |= {"sample_interval_ns": interval, "source_id": source_id}
    return (
        build_feature_matrix(table, **about),
        build_alpha_dataset(table, horizon_steps=horizon, **about),
    )


@pytest.fixture(scope="module")
def replace_records():
    """Flow with Replaces, whose two halves share a timestamp."""
    records = random_records(3, 3_000, replacements=True)
    assert any(r.aux == ref.REPLACED and r.kind == ref.CANCEL for r in records)
    times = [r.ts for r in records]
    assert len(set(times)) < len(times)
    return records


@pytest.fixture(scope="module")
def replace_table(replace_records, tmp_path_factory):
    path = ref.write_tape(tmp_path_factory.mktemp("t") / "r.lob", replace_records)
    return lob_engine.extract_features(path, depth=2, sample_interval_ns=STEP)


@pytest.fixture(params=["columns", "replace tape"])
def table(request):
    if request.param == "columns":
        return Table(grid_columns())
    return request.getfixturevalue("replace_table")


SCHEDULE = {"first_test": 100, "test_size": 40, "min_train_size": 30}


def assert_same_bits(one, other):
    """Two fits agree in every bit."""
    for name in ("coefficients", "centres", "scales", "weights", "singular_values"):
        assert getattr(one, name).tobytes() == getattr(other, name).tobytes()
    for name in ("intercept", "level", "penalty", "rank", "n_obs"):
        assert getattr(one, name) == getattr(other, name)


# References


def exact_solution(X, y, penalty=0.0):
    """Intercept and coefficients, computed exactly and then rounded."""
    intercept, slopes = exact_parameters(X, y, penalty)
    return float(intercept), np.array([float(b) for b in slopes])


def exact_parameters(X, y, penalty=0.0):
    """Intercept and coefficients in rational arithmetic, from the optimality
    conditions of the ridge problem: there, the condition number is no concern.

    A weight of a standardized column is the coefficient times the standard
    deviation, so the penalty on the coefficient is ``penalty * variance``.
    """
    n, p = X.shape
    X = [[Fraction(value) for value in row] for row in X.tolist()]
    y = [Fraction(value) for value in y.tolist()]
    centre = [sum(row[j] for row in X) / n for j in range(p)]
    level = sum(y) / n
    Z = [[row[j] - centre[j] for j in range(p)] for row in X]
    system = [
        [sum(row[i] * row[j] for row in Z) for j in range(p)]
        + [sum(row[i] * (value - level) for row, value in zip(Z, y))]
        for i in range(p)
    ]
    for i in range(p):
        system[i][i] *= 1 + Fraction(penalty)
    for i in range(p):
        pivot = next(k for k in range(i, p) if system[k][i])
        system[i], system[pivot] = system[pivot], system[i]
        system[i] = [value / system[i][i] for value in system[i]]
        for k in range(p):
            if k != i:
                factor = system[k][i]
                system[k] = [a - factor * b for a, b in zip(system[k], system[i])]
    slopes = [row[-1] for row in system]
    return level - sum(b * c for b, c in zip(slopes, centre)), slopes


def exact_predictions(data, X, penalty=0.0):
    """Predictions for the rows of X as fractions, without any rounding."""
    intercept, slopes = exact_parameters(data.X, data.y, penalty)
    return [
        intercept + sum(b * Fraction(x) for b, x in zip(slopes, row)) for row in X.tolist()
    ]


def exact_root_mean_square(values):
    """Of fractions; rounded only where nothing can overflow or vanish."""
    largest = max(abs(value) for value in values)
    if not largest:
        return 0.0
    mean = sum((value / largest) ** 2 for value in values) / len(values)
    return float(largest * Fraction(math.sqrt(mean)))


def objective(data, intercept, coefficients, penalty):
    residuals = data.y - intercept - data.X @ coefficients
    weights = coefficients * data.X.std(axis=0)
    return np.mean(residuals**2) + penalty * np.sum(weights**2)


def standardized(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


# Least squares


SCALES = [np.ones(4), np.array([1e-6, 1.0, 1e3, 1e8])]


@pytest.mark.parametrize("scales", SCALES, ids=["equal", "mixed"])
@pytest.mark.parametrize("solver", ["qr", "svd"])
def test_ols_matches_the_exact_solution(solver, scales):
    data = noisy_data(rows=25, scales=scales)
    fit = OlsModel(solver=solver).fit(data).result
    intercept, coefficients = exact_solution(data.X, data.y)
    np.testing.assert_allclose(fit.coefficients, coefficients, rtol=1e-12)
    assert fit.intercept == pytest.approx(intercept, rel=1e-12)
    assert fit.rank == 4 and fit.penalty == 0 and fit.n_obs == 25
    assert fit.feature_names == data.feature_names and fit.spec == data.spec
    expected = np.linalg.svd(standardized(data.X), compute_uv=False)
    np.testing.assert_allclose(fit.singular_values, expected, rtol=1e-12)


@pytest.mark.parametrize("scales", SCALES, ids=["equal", "mixed"])
@pytest.mark.parametrize("penalty", [0, 1e-8, 0.01, 1, 1e6])
def test_ridge_matches_the_exact_solution(penalty, scales):
    data = noisy_data(rows=25, scales=scales)
    fit = RidgeModel(penalty=penalty).fit(data).result
    intercept, coefficients = exact_solution(data.X, data.y, penalty)
    np.testing.assert_allclose(fit.coefficients, coefficients, rtol=1e-11)
    assert fit.intercept == pytest.approx(intercept, rel=1e-11)
    assert fit.penalty == penalty and type(fit.penalty) is float


@pytest.mark.parametrize("penalty", [0.01, 1.0])
def test_ridge_minimizes_its_objective(penalty):
    data = noisy_data()
    fit = RidgeModel(penalty=penalty).fit(data).result
    best = objective(data, fit.intercept, fit.coefficients, penalty)
    rng = np.random.default_rng(1)
    for _ in range(50):
        shift, *slopes = rng.normal(scale=1e-3, size=5)
        nearby = fit.intercept + shift, fit.coefficients + slopes
        assert objective(data, *nearby, penalty) > best


def test_the_ridge_formula():
    data = noisy_data()
    U, s, Vt = np.linalg.svd(standardized(data.X), full_matrices=False)
    weights = Vt.T @ (s / (s**2 + len(data) * 0.3) * (U.T @ data.y))
    fit = RidgeModel(penalty=0.3).fit(data).result
    np.testing.assert_allclose(
        fit.coefficients * data.X.std(axis=0), weights, rtol=1e-12
    )


def test_penalty_zero_and_enormous_penalties():
    data = noisy_data()
    free = RidgeModel(penalty=0).fit(data).result
    ols = OlsModel(solver="svd").fit(data).result
    assert_same_bits(free, ols)
    sizes = [np.abs(free.coefficients).max()]
    for penalty in (1.0, 1e10, 1.7e308):
        fit = RidgeModel(penalty=penalty).fit(data).result
        sizes.append(np.abs(fit.coefficients).max())
    # The intercept is not penalized, so predictions shrink to the mean.
    assert sizes == sorted(sizes, reverse=True) and sizes[-1] < 1e-300
    assert fit.intercept == pytest.approx(data.y.mean(), rel=1e-14)


def test_a_penalty_means_the_same_for_any_number_of_rows():
    data = noisy_data()
    twice = make_data(np.tile(data.X, (2, 1)), np.tile(data.y, 2))
    one, two = (RidgeModel(penalty=0.2).fit(part).result for part in (data, twice))
    np.testing.assert_allclose(one.coefficients, two.coefficients, rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-9, 1e9])
def test_units_do_not_matter(scale):
    data = noisy_data()
    rescaled = replace_fields(data, X=data.X * scale)
    for model in (OlsModel(), RidgeModel(penalty=0.1)):
        old, new = (copy.copy(model).fit(part).result for part in (data, rescaled))
        np.testing.assert_allclose(new.coefficients * scale, old.coefficients, rtol=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_solvers_agree_on_correlated_columns(seed):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(500, 6)))
    V, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    X = U * np.logspace(0, -3.99, 6) @ V.T
    assert 5e3 < np.linalg.cond(X) <= 1e4
    truth = rng.uniform(1, 2, 6) * rng.choice([-1, 1], 6)

    noisy = make_data(X, X @ truth + 0.7 + rng.normal(size=500) * 1e-3)
    qr, svd = (OlsModel(solver=solver).fit(noisy).result for solver in ("qr", "svd"))
    np.testing.assert_allclose(qr.coefficients, svd.coefficients, rtol=1e-10)
    assert qr.intercept == pytest.approx(svd.intercept, rel=1e-10)
    assert (qr.coefficients != svd.coefficients).any(), "should be two algorithms"

    clean = make_data(X, X @ truth + 0.7)
    for solver in ("qr", "svd"):
        fit = OlsModel(solver=solver).fit(clean).result
        np.testing.assert_allclose(fit.coefficients, truth, rtol=1e-10)
        assert fit.intercept == pytest.approx(0.7, rel=1e-10)


def test_large_offsets():
    rng = np.random.default_rng(0)
    X = rng.integers(-50, 50, size=(200, 3)) + np.array([1e9, 0, -1e6])
    data = make_data(X, X[:, 0] - 1e9 + 2 * X[:, 1])
    fit = OlsModel().fit(data).result
    np.testing.assert_allclose(fit.coefficients, [1, 2, 0], atol=1e-13)


def test_extreme_units():
    data = noisy_data()
    for scale in (1e-200, 1e200):
        fit = OlsModel().fit(replace_fields(data, X=data.X * scale)).result
        assert fit.rank == 4 and np.isfinite(fit.coefficients).all()
    # One value is so far from the mean that their difference is beyond a float.
    far = data.X.copy()
    far[:, 0] = 1.7e308
    far[0, 0] = -1.7e308
    for X in (far, data.X * 1e-310):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="too large"):
                OlsModel().fit(replace_fields(data, X=X))
    # The sum of these is beyond a float, but nothing in the result is.
    unit = 2.0 ** (1023 - math.frexp(np.abs(data.X).max())[1])
    expected = OlsModel().fit(data).result
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = OlsModel().fit(replace_fields(data, X=data.X * unit)).result
    np.testing.assert_allclose(fit.weights, expected.weights, rtol=1e-12)
    np.testing.assert_allclose(fit.centres / unit, expected.centres, rtol=1e-12)


# Rank


MODELS = {
    "qr": OlsModel,
    "svd": lambda: OlsModel(solver="svd"),
    "ridge 0": lambda: RidgeModel(penalty=0),
    "ridge": lambda: RidgeModel(penalty=0.1),
}


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_depth_one_shares_the_weight(make):
    columns = grid_columns(levels=1)
    columns["imbalance_lk"] = columns["imbalance_l1"].copy()
    features, data = inputs(Table(columns))
    fit = make().fit(data).result
    assert fit.feature_names == ("ofi_l1", "imbalance_l1", "imbalance_lk", "spread_ticks")
    assert fit.rank == 3 and fit.singular_values.shape == (4,)
    first, second = fit.coefficients[1:3]
    assert first == pytest.approx(second, rel=1e-10) and first != 0

    # As much as the column would get alone. A shared weight is penalized half.
    alone = make_data(data.X[:, [0, 1, 3]], data.y)
    if fit.penalty == 0:
        single = OlsModel().fit(alone).result
        assert first + second == pytest.approx(single.coefficients[1], rel=1e-10)
        np.testing.assert_allclose(
            make().fit(data).predict(features).predictions,
            single.intercept + features.X[:, [0, 1, 3]] @ single.coefficients,
            rtol=1e-9,
        )


def test_depth_one_from_a_tape(replace_records, tmp_path):
    path = ref.write_tape(tmp_path / "t.lob", replace_records)
    table = lob_engine.extract_features(path, depth=1, sample_interval_ns=STEP)
    _, data = inputs(table)
    np.testing.assert_array_equal(data.X[:, 1], data.X[:, 2])
    fit = OlsModel().fit(data).result
    assert fit.rank == 3
    assert fit.coefficients[1] == pytest.approx(fit.coefficients[2], rel=1e-10)


@pytest.mark.parametrize("solver", ["qr", "svd"])
def test_minimum_norm_in_standardized_units(solver):
    data = noisy_data(columns=5, scales=np.array([1, 10, 0.1, 5, 1]))
    X = data.X.copy()
    X[:, 4] = 2 * X[:, 0] - 0.3 * X[:, 1] + 7
    fit = OlsModel(solver=solver).fit(replace_fields(data, X=X)).result
    assert fit.rank == 4 and fit.singular_values[-1] < 1e-12 * fit.singular_values[0]
    expected = np.linalg.pinv(standardized(X), rcond=1e-10) @ data.y / X.std(axis=0)
    np.testing.assert_allclose(fit.coefficients, expected, rtol=1e-10)


def test_rcond_decides_the_rank():
    data = noisy_data()
    s = OlsModel().fit(data).result.singular_values
    # Just at the last singular value, which then counts as zero.
    at = float(s[-1] / s[0])
    for make in (OlsModel, lambda **k: OlsModel(solver="svd", **k)):
        assert make(rcond=at * (1 - 1e-9)).fit(data).result.rank == 4
        assert make(rcond=at * (1 + 1e-9)).fit(data).result.rank == 3
    one, two = (OlsModel(solver=s, rcond=at * 1.01).fit(data).result for s in ("qr", "svd"))
    np.testing.assert_allclose(one.coefficients, two.coefficients, rtol=1e-10)
    # A direction that counts as zero does so for ridge as well.
    tiny = RidgeModel(penalty=1e-30, rcond=at * 1.01).fit(data).result
    np.testing.assert_allclose(tiny.coefficients, two.coefficients, rtol=1e-10)


@pytest.mark.parametrize("value", [0.0, 3.0, 0.1, -1e9])
@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_constant_column(make, value):
    data = noisy_data()
    X = data.X.copy()
    X[:, 1] = value
    fit = make().fit(replace_fields(data, X=X)).result
    others = make().fit(make_data(np.delete(X, 1, axis=1), data.y)).result
    assert fit.coefficients[1] == 0 and fit.rank == 3 and fit.singular_values[-1] == 0
    np.testing.assert_allclose(
        np.delete(fit.coefficients, 1), others.coefficients, rtol=1e-12
    )
    assert fit.intercept == pytest.approx(others.intercept, rel=1e-12)


@pytest.mark.parametrize(("wiggle", "constant"), [(0.9e-12, True), (2e-12, False)])
def test_nearly_constant_column(wiggle, constant):
    data = noisy_data()
    X = data.X.copy()
    X[:, 1] = -1000
    X[7, 1] = -1000 * (1 - wiggle)
    fit = OlsModel().fit(replace_fields(data, X=X)).result
    assert (fit.coefficients[1] == 0) == constant and fit.rank == 4 - constant


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_all_columns_constant(make):
    data = make_data(np.full((8, 3), 0.1), np.arange(8.0))
    model = make().fit(data)
    fit = model.result
    assert fit.rank == 0 and fit.intercept == 3.5
    assert fit.coefficients.tolist() == fit.singular_values.tolist() == [0, 0, 0]
    assert model.predict(data.features).predictions.tolist() == [3.5] * 8


def test_constant_target():
    data = replace_fields(noisy_data(), y=np.full(60, 2.0))
    for make in MODELS.values():
        fit = make().fit(data).result
        assert fit.intercept == 2 and not fit.coefficients.any()


# Choosing the penalty


GRID = (0.0, 0.01, 0.1, 1.0, 10.0)


def reference_selection(data, penalties, validation_size, embargo):
    """The definition, with one separate fit per candidate, in exact arithmetic."""
    tail = len(data) - validation_size
    # Python integers: near the end of an int64, adding the embargo would overflow.
    ends, end_times = data.label_end_indices.tolist(), data.label_end_timestamps_ns.tolist()
    start, time = data.source_indices.tolist()[tail], data.timestamps_ns.tolist()[tail]
    fitted = [
        i for i in range(len(data)) if ends[i] + embargo < start and end_times[i] < time
    ]
    part, rest = data.take(np.array(fitted)), data.take(slice(tail, None))
    errors = {}
    for penalty in penalties:
        predictions = exact_predictions(part, rest.X, penalty)
        errors[penalty] = exact_root_mean_square(
            [Fraction(y) - p for y, p in zip(rest.y.tolist(), predictions)]
        )
    return errors


@pytest.mark.parametrize(("horizon", "embargo"), [(1, 0), (4, 0), (4, 7)])
def test_selection_matches_the_definition(horizon, embargo):
    rng = np.random.default_rng(3)
    rows = np.sort(rng.choice(120, 60, replace=False))
    plain = noisy_data()
    data = make_data(plain.X, plain.y, horizon=horizon, rows=rows)
    selection = select_penalty(data, GRID, validation_size=15, embargo=embargo)
    expected = reference_selection(data, GRID, 15, embargo)
    assert list(selection.errors) == list(GRID)
    assert dict(selection.errors) == pytest.approx(expected, rel=1e-10)
    assert selection.penalty == min(expected, key=expected.get)


def test_selected_ridge_is_fitted_again_on_all_rows():
    data = noisy_data()
    options = {"validation_size": 20, "embargo": 2}
    model = SelectedRidgeModel(penalties=GRID, **options).fit(data)
    choice = select_penalty(data, GRID, **options).penalty
    assert model.result.penalty == choice and model.result.n_obs == 60
    assert_same_bits(model.result, RidgeModel(penalty=choice).fit(data).result)
    signal = model.predict(data.features)
    assert signal.metadata["penalty"] == choice and signal.model_name == "selected_ridge"


@pytest.mark.parametrize("embargo", [0, 5])
def test_selection_ignores_labels_that_reach_into_the_tail(embargo):
    data = noisy_data(horizon=3)
    # The tail starts at row 40, so row 36 - embargo is the last one to learn from.
    last = 36 - embargo
    before = select_penalty(data, GRID, validation_size=20, embargo=embargo)
    X, y = data.X.copy(), data.y.copy()
    X[last + 1 : 40] += 1e3
    y[last + 1 : 40] -= 1e6
    changed = replace_fields(data, X=X, y=y)
    after = select_penalty(changed, GRID, validation_size=20, embargo=embargo)
    assert after == before
    y[last] += 1
    changed = replace_fields(data, y=y)
    assert select_penalty(changed, GRID, validation_size=20, embargo=embargo) != before


def test_ties_go_to_the_largest_penalty():
    # Nothing to learn, so every penalty predicts the same.
    data = replace_fields(noisy_data(), y=np.full(60, 0.5))
    for grid in (GRID, GRID[::-1], (1.0, 10.0, 0.0)):
        selection = select_penalty(data, grid, validation_size=10)
        assert selection.penalty == 10 and set(selection.errors.values()) == {0.0}


@pytest.mark.parametrize(("distance", "winner"), [(1e-14, 1), (1e-9, 0)])
def test_only_errors_within_the_tolerance_are_ties(distance, winner):
    # The slopes of the tail are steeper than the fitted ones. Shrinking these
    # makes the error grow, by as little as the penalty is small.
    data = noisy_data()
    y = data.y.copy()
    slopes = OlsModel().fit(data).result.coefficients
    y[40:] = 3 * (data.X[40:] - data.X.mean(axis=0)) @ slopes
    data = replace_fields(data, y=y)
    selection = select_penalty(data, (0.0, distance), validation_size=20)
    low, high = selection.errors.values()
    assert distance < 1e-12 or low < high, "the smaller penalty should be better"
    assert (high <= low * (1 + 1e-12)) == bool(winner)
    assert selection.penalty == (0.0, distance)[winner]


@pytest.mark.parametrize(
    "penalties",
    [
        *((), None, 1.0, "1", (1, 1.0), (0.0, -0.0), (-1,), (NAN,), (INF,), (True,)),
        # Without an order, or without an end.
        *({0.0, 1.0}, frozenset({1.0}), {0.0: 1, 1.0: 2}, {0.0: 1}.keys(), b"12"),
        *(itertools.count(), iter([0.0, 1.0]), (p for p in (0.0, 1.0)), map(float, "12")),
        *(np.ones((1, 1)), np.array(1.0), np.ma.array([0.0, 1.0])),
    ],
)
def test_invalid_candidates(penalties):
    with pytest.raises(ValueError):
        select_penalty(noisy_data(), penalties, validation_size=10)
    with pytest.raises(ValueError):
        SelectedRidgeModel(penalties=penalties, validation_size=10)


@pytest.mark.parametrize("grid", [list(GRID), np.array(GRID), range(3)], ids=type)
def test_ordered_candidates_keep_their_order(grid):
    selection = select_penalty(noisy_data(), grid, validation_size=10)
    assert list(selection.errors) == [float(value) for value in grid]
    assert {type(value) for value in selection.errors} == {float}


@pytest.mark.parametrize("option", ["validation_size", "embargo"])
@pytest.mark.parametrize("value", [-1, 1.0, True, None])
def test_invalid_selection_options(option, value):
    options = {"validation_size": 10} | {option: value}
    with pytest.raises(ValueError):
        select_penalty(noisy_data(), GRID, **options)
    with pytest.raises(ValueError):
        SelectedRidgeModel(penalties=GRID, **options)


def test_too_few_rows_to_select():
    data = noisy_data(rows=20)
    # Rows 0 to 4 are needed to fit 4 columns, and row 5 is purged.
    select_penalty(data, GRID, validation_size=14)
    for options in (
        {"validation_size": 0},
        {"validation_size": 15},
        {"validation_size": 20},
        {"validation_size": 10**30},
        {"validation_size": 14, "embargo": 1},
        {"validation_size": 1, "embargo": 2**63 - 1},
        {"validation_size": 1, "embargo": 10**30},
    ):
        with pytest.raises(ValueError):
            select_penalty(data, GRID, **options)


# Fitting and predicting


ALL_MODELS = MODELS | {
    "selected": lambda: SelectedRidgeModel(penalties=GRID, validation_size=10)
}
every_model = pytest.mark.parametrize("make", ALL_MODELS.values(), ids=ALL_MODELS)


@every_model
def test_models_keep_the_protocol(make):
    model, data = make(), noisy_data(source_id="here")
    assert isinstance(model, AlphaModel)
    assert model.fit(data) is model
    signal = model.predict(data.features)
    fit = model.result
    np.testing.assert_allclose(
        signal.predictions, fit.intercept + data.X @ fit.coefficients, rtol=1e-10
    )
    np.testing.assert_array_equal(signal.source_indices, data.source_indices)
    np.testing.assert_array_equal(signal.timestamps_ns, data.timestamps_ns)
    assert signal.spec == data.features.spec
    assert signal.metadata == {"penalty": fit.penalty, "rank": 4, "n_obs": 60}


@every_model
def test_predict_before_fit(make):
    model = make()
    with pytest.raises(RuntimeError):
        model.predict(noisy_data().features)
    with pytest.raises(RuntimeError):
        model.result


@every_model
def test_no_rows_to_predict(make):
    data = noisy_data()
    signal = make().fit(data).predict(data.features.take(slice(0, 0)))
    assert signal.predictions.shape == (0,) and signal.predictions.dtype == np.float64


@every_model
def test_every_row_is_predicted_on_its_own(make):
    data = noisy_data(rows=200)
    model = make().fit(data)
    whole = model.predict(data.features).predictions
    for size in (1, 2, 7, 64, 199):
        part = model.predict(data.features.take(slice(0, size))).predictions
        assert part.tobytes() == whole[:size].tobytes()
    scattered = np.array([3, 50, 51, 180])
    some = model.predict(data.features.take(scattered)).predictions
    assert some.tobytes() == whole[scattered].tobytes()


@every_model
def test_fits_are_deterministic(make):
    data = noisy_data()
    fits = [make().fit(pickle.loads(pickle.dumps(data))).result for _ in range(5)]
    for fit in fits[1:]:
        assert_same_bits(fit, fits[0])


@every_model
def test_too_few_training_rows(make):
    data = noisy_data()
    for rows in (0, 1, 4):
        with pytest.raises(ValueError):
            make().fit(data.take(slice(0, rows)))


def test_fewest_training_rows():
    data = noisy_data().take(slice(0, 5))
    model = OlsModel().fit(data)
    np.testing.assert_allclose(model.predict(data.features).predictions, data.y, atol=1e-10)


def renamed(features, names):
    return replace_fields(features, feature_names=names)


def test_features_must_be_those_of_the_training_data():
    data = noisy_data()
    model, features = OlsModel().fit(data), data.features
    for names, message in (
        (("ofi_l1", "x2", "x4", "x3"), "reordered"),
        (("ofi_l1", "x2", "x3", "z"), r"missing \['x4'\], extra \['z'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            model.predict(renamed(features, names))
    fewer = replace_fields(
        features, X=features.X[:, :3], feature_names=features.feature_names[:3]
    )
    with pytest.raises(ValueError, match=r"missing \['x4'\], extra \[\]"):
        model.predict(fewer)
    more = replace_fields(
        features, X=data.X[:, [0, 1, 2, 3, 3]], feature_names=(*data.feature_names, "x5")
    )
    with pytest.raises(ValueError, match=r"missing \[\], extra \['x5'\]"):
        model.predict(more)


@pytest.mark.parametrize(
    ("name", "value", "other"),
    [
        ("tick_size_nanos", 5, 6),
        ("symbol", "A", "B"),
        ("sample_interval_ns", 10, 20),
        ("sample_interval_ns", 0, 20),
        ("extracted_depth", 2, 3),
    ],
)
def test_specs_must_not_contradict(name, value, other):
    data = noisy_data(**{name: value})
    model = OlsModel().fit(data)
    features = data.features
    model.predict(features)
    changed = dataclasses.replace(features.spec, **{name: other})
    with pytest.raises(ValueError, match=name):
        model.predict(replace_fields(features, spec=changed))
    if name != "extracted_depth":
        unknown = dataclasses.replace(features.spec, **{name: None})
        model.predict(replace_fields(features, spec=unknown))
        OlsModel().fit(noisy_data()).predict(features)


def test_another_table_can_be_predicted():
    model = OlsModel().fit(noisy_data(source_id="monday"))
    signal = model.predict(noisy_data(source_id="tuesday").features)
    assert signal.spec.source_id == "tuesday"


def test_models_take_only_their_own_kind_of_data():
    data = noisy_data()
    with pytest.raises(ValueError):
        OlsModel().fit(data).predict(data)
    with pytest.raises(ValueError):
        OlsModel().fit(data.features)
    with pytest.raises(ValueError):
        select_penalty(data.features, GRID, validation_size=5)


def test_predictions_beyond_a_float():
    data = noisy_data()
    model = OlsModel().fit(data)
    huge = replace_fields(data.features, X=np.full((60, 4), 1.7e308) * [1, -1, 1, -1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="too large"):
            model.predict(huge)


@every_model
def test_a_failed_fit_changes_nothing(make):
    data = noisy_data()
    model = make().fit(data)
    before = model.result
    huge = replace_fields(data, y=np.tile([1.7e308, -1.7e308], 30))
    for bad in (data.take(slice(0, 3)), huge):
        with pytest.raises(ValueError):
            model.fit(bad)
        assert model.result is before
    other = noisy_data(seed=5)
    assert_same_bits(model.fit(other).result, make().fit(other).result)


STAGES = {
    "original decomposition": (linear, "_decompose_triangle"),
    "scaled rank decomposition": (linear, "_decompose_scaled"),
    "complement": (linear, "_complement"),
    "retained decomposition": (linear, "_decompose_retained"),
    "solution": (linear._Decomposition, "ridge"),
}
"""The steps of a fit, each of which is one function."""


def fail_at(patch, stage, failing):
    """Makes a stage fail within the decomposition of this number, from 1 on, and
    returns the list of decompositions so far."""
    begun = []
    start = linear._Decomposition.__init__

    def count(self, *args):
        begun.append(self)
        start(self, *args)

    owner, name = STAGES[stage]
    step = getattr(owner, name)

    def fail(*args):
        if len(begun) == failing:
            raise np.linalg.LinAlgError("no convergence")
        return step(*args)

    patch.setattr(linear._Decomposition, "__init__", count)
    patch.setattr(owner, name, fail)
    return begun


def deficient_data(seed=0, rows=60, offset=100):
    """With a direction to drop, so that a fit goes through all stages. With a large
    offset, incremental fits read all rows again."""
    data = noisy_data(rows=rows, seed=seed)
    return make_data(np.column_stack([data.X, data.X[:, 0] + offset]), data.y)


@pytest.mark.parametrize("stage", list(STAGES))
@pytest.mark.parametrize("failing", [1, 2], ids=["selection", "final refit"])
def test_failure_in_the_last_step_of_a_fit(monkeypatch, failing, stage):
    model = SelectedRidgeModel(penalties=GRID, validation_size=10).fit(deficient_data())
    before, other = model.result, deficient_data(seed=1)
    selected = []
    select = linear.select_penalty

    def spy(*args, **kwargs):
        selected.append(select(*args, **kwargs))
        return selected[-1]

    monkeypatch.setattr(linear, "select_penalty", spy)
    with monkeypatch.context() as patch:
        begun = fail_at(patch, stage, failing)
        with pytest.raises(np.linalg.LinAlgError):
            model.fit(other)
        assert len(begun) == failing and len(selected) == failing - 1
    assert model.result is before
    # One decomposition selects among all candidates, and one more fits the winner.
    with monkeypatch.context() as patch:
        begun = fail_at(patch, stage, failing=0)
        assert model.fit(other).result is not before and len(begun) == 2
    fresh = SelectedRidgeModel(penalties=GRID, validation_size=10).fit(other)
    assert_same_bits(model.result, fresh.result)


@pytest.mark.parametrize("stage", [*STAGES, "update"])
@pytest.mark.parametrize("failing", [1, 2], ids=["selection", "final refit"])
def test_failure_in_the_last_step_of_an_incremental_fit(monkeypatch, failing, stage):
    """The rows that were added stay valid, or are added again."""
    data = deficient_data(rows=90)
    make = lambda: SelectedRidgeModel(penalties=GRID, validation_size=10)  # noqa: E731
    fits, fresh = linear.ExpandingFits(data), linear.ExpandingFits(data)
    model, expected = make(), make()
    for each, fitted in ((fits, model), (fresh, expected)):
        each.fit(fitted, 40)
    before = model.result
    with monkeypatch.context() as patch:
        if stage == "update":
            state = fits._known if failing == 1 else fits._whole

            def fail(*args, **kwargs):
                raise np.linalg.LinAlgError("no convergence")

            def update(rows):
                patch.setattr(np.linalg, "qr", fail)
                linear._RunningTriangle.update(state, rows)

            patch.setattr(state, "update", update)
        else:
            fail_at(patch, stage, failing)
        with pytest.raises(np.linalg.LinAlgError):
            fits.fit(model, 60)
    assert model.result is before
    # The same number of rows again, then more.
    for rows in (60, 90):
        fits.fit(model, rows)
        fresh.fit(expected, rows)
        assert_same_bits(model.result, expected.result)
        assert fits.target_mean(rows) == fresh.target_mean(rows)
        assert_close_fits(model, make().fit(data.take(slice(0, rows))), data.features)
    assert fits.rereads == fresh.rereads == 0


@pytest.mark.parametrize(
    "make",
    [
        lambda: OlsModel(solver="lu"),
        lambda: OlsModel(solver=None),
        lambda: OlsModel(rcond=-1e-9),
        lambda: OlsModel(rcond=1.0),
        lambda: OlsModel(rcond=NAN),
        lambda: OlsModel(rcond="0"),
        lambda: RidgeModel(penalty=-1e-9),
        lambda: RidgeModel(penalty=NAN),
        lambda: RidgeModel(penalty=INF),
        lambda: RidgeModel(penalty=None),
        lambda: RidgeModel(penalty=True),
        lambda: RidgeModel(penalty=1, rcond=INF),
        lambda: SelectedRidgeModel(penalties=GRID, validation_size=5, rcond=2),
    ],
)
def test_invalid_model_arguments(make):
    with pytest.raises(ValueError):
        make()


def test_inputs_are_neither_changed_nor_kept():
    data = noisy_data(rows=2_000)
    before = data.X.tobytes(), data.y.tobytes()
    model = SelectedRidgeModel(penalties=GRID, validation_size=100).fit(data)
    assert (data.X.tobytes(), data.y.tobytes()) == before
    # The whole state: a few numbers per column, not per row.
    assert len(pickle.dumps(model)) < 2_000


# The runner


class Recorder:
    """Passes everything on to a model and remembers what it was given."""

    def __init__(self, model):
        self.model = model
        self.train = self.block = None

    def fit(self, dataset):
        self.train = dataset
        self.model.fit(dataset)
        return self

    def predict(self, features):
        self.block = features
        return self.model.predict(features)


def recorded(make=OlsModel):
    return lambda: Recorder(make())


def expected_training_rows(data, row, time, schedule):
    """Row by row, straight from the definition."""
    rows = [
        i
        for i in range(len(data))
        if int(data.label_end_indices[i]) + schedule.embargo < row
        and data.label_end_timestamps_ns[i] < time
    ]
    if schedule.mode == "rolling":
        rows = rows[-(schedule.train_size or schedule.min_train_size) :]
    return rows


@pytest.mark.parametrize("embargo", [0, 11])
@pytest.mark.parametrize(
    "window", [{}, {"mode": "rolling"}, {"mode": "rolling", "train_size": 75}]
)
def test_blocks_and_training_rows(table, window, embargo):
    features, data = inputs(table)
    schedule = CausalSchedule(**SCHEDULE, embargo=embargo, **window)
    result = run_walk_forward(recorded(), features, data, schedule)
    starts = range(100, len(features), 40)
    assert len(result.folds) == len(starts) > 5
    assert len(features) - len(data) > 5, "some rows should have no label"
    assert (len(features) - 100) % 40, "the last block should be shorter"
    for number, (start, fold) in enumerate(zip(starts, result.folds)):
        block = features.take(slice(start, start + 40))
        rows = expected_training_rows(
            data, block.source_indices[0], block.timestamps_ns[0], schedule
        )
        assert fold.fold == number and fold.n_train == len(rows) >= 30
        train, given = fold.model.train, fold.model.block
        np.testing.assert_array_equal(train.source_indices, data.source_indices[rows])
        np.testing.assert_array_equal(train.y, data.y[rows])
        assert fold.train_mean == pytest.approx(np.mean(data.y[rows]), rel=1e-12)
        # Every row is predicted, by a model that sees no label.
        assert type(given) is FeatureMatrix and given.spec == features.spec
        np.testing.assert_array_equal(given.X, block.X)
        np.testing.assert_array_equal(fold.signal.source_indices, block.source_indices)
        expected = OlsModel().fit(train).predict(block)
        np.testing.assert_array_equal(fold.signal.predictions, expected.predictions)
    predicted = np.concatenate([f.signal.source_indices for f in result.folds])
    np.testing.assert_array_equal(predicted, features.source_indices[100:])
    assert not np.isin(predicted, data.source_indices).all()


def test_what_the_result_says(table):
    features, data = inputs(table, horizon=3)
    schedule = CausalSchedule(**SCHEDULE)
    result = run_walk_forward(OlsModel, features, data, schedule)
    assert (result.target, result.horizon_steps, result.source_id) == ("midprice", 3, "t")
    assert result.feature_names == features.feature_names
    assert result.spec == features.spec and result.schedule == schedule


def test_scores_can_be_computed_from_the_result(table):
    """Labels are joined afterwards, by source rows."""
    features, data = inputs(table)
    result = run_walk_forward(OlsModel, features, data, CausalSchedule(**SCHEDULE))
    scored = 0
    for fold in result.folds:
        _, ours, theirs = np.intersect1d(
            fold.signal.source_indices, data.source_indices, return_indices=True
        )
        errors = data.y[theirs] - fold.signal.predictions[ours]
        assert np.isfinite(errors).all() and math.isfinite(fold.train_mean)
        scored += len(errors)
    assert scored == (data.source_indices >= features.source_indices[100]).sum()


def test_slices_do_not_give_access_to_other_rows():
    features, data = inputs(Table(grid_columns()))
    result = run_walk_forward(recorded(), features, data, CausalSchedule(**SCHEDULE))
    for fold in result.folds:
        for part in (fold.model.train, fold.model.block, fold.signal):
            for field in dataclasses.fields(part):
                array = getattr(part, field.name)
                if isinstance(array, np.ndarray):
                    size, base = array.nbytes, array
                    while isinstance(base, np.ndarray):
                        base = base.base
                    assert type(base) is bytes and len(base) == size


@pytest.mark.parametrize(
    "make",
    [OlsModel, lambda: SelectedRidgeModel(penalties=GRID, validation_size=10, embargo=2)],
    ids=["ols", "selected"],
)
def test_a_test_block_does_not_change_its_own_model(table, make):
    features, data = inputs(table)
    schedule = CausalSchedule(**SCHEDULE)
    base = run_walk_forward(make, features, data, schedule)
    number = 2
    rows = base.folds[number].signal.source_indices
    rng = np.random.default_rng(0)

    def disturbed(part):
        X, inside = part.X.copy(), np.isin(part.source_indices, rows)
        X[inside] = rng.normal(size=(inside.sum(), X.shape[1])) * 100
        return X

    inside = np.isin(data.source_indices, rows)
    changes = {}
    changes["y"] = np.where(inside, 1e3 * rng.normal(size=len(data)), data.y)
    # Both have the same features in the rows they share, or the runner refuses.
    changed = disturbed(features)
    places = np.searchsorted(features.source_indices, data.source_indices)
    np.testing.assert_array_equal(features.source_indices[places], data.source_indices)
    changes["X"] = changed[places]
    assert (changes["X"][inside] != data.X[inside]).all()
    np.testing.assert_array_equal(changes["X"][~inside], data.X[~inside])
    after = run_walk_forward(
        make, replace_fields(features, X=changed), replace_fields(data, **changes), schedule
    )
    for old, new in zip(base.folds[: number + 1], after.folds):
        assert_same_bits(old.model.result, new.model.result)
        assert old.train_mean == new.train_mean and old.n_train == new.n_train
    old, new = base.folds[number + 1], after.folds[number + 1]
    assert (old.model.result.coefficients != new.model.result.coefficients).any()


# Prefixes


def assert_same_prefix(one, other, common):
    """Results of tables whose first `common` source rows agree."""
    compared = 0
    for old, new in zip(one.folds, other.folds):
        old_rows, new_rows = old.signal.source_indices, new.signal.source_indices
        if min(old_rows[0], new_rows[0]) >= common:
            break
        compared += 1
        assert old_rows[0] == new_rows[0]
        assert old.signal.timestamps_ns[0] == new.signal.timestamps_ns[0]
        assert old.n_train == new.n_train
        np.testing.assert_equal(old.train_mean, new.train_mean)
        assert (old.model is None) == (new.model is None)
        if old.model is not None:
            assert old.model.train.X.tobytes() == new.model.train.X.tobytes()
            for name in ("y", "source_indices", "label_end_indices"):
                np.testing.assert_array_equal(
                    getattr(old.model.train, name), getattr(new.model.train, name)
                )
            if isinstance(old.model.model, OlsModel | SelectedRidgeModel):
                assert_same_bits(old.model.model.result, new.model.model.result)
        shared = int((old_rows < common).sum())
        assert old_rows[:shared].tolist() == new_rows[new_rows < common].tolist()
        a, b = old.signal.predictions[:shared], new.signal.predictions[:shared]
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        close = np.abs(a - b) <= np.maximum(1e-12, 1e-12 * np.abs(a))
        assert (close | np.isnan(a)).all(), "predictions of common rows differ"
        size = one.schedule.test_size
        if shared == len(old_rows) == size:  # Wholly inside the common part.
            assert old_rows[-1] == new_rows[-1]
    assert compared > 3
    return compared


def tables_with_a_common_part():
    """The same grid up to row 290, then other values and other one-sided rows."""
    one, other = grid_columns(), grid_columns(seed=1)
    for name, column in one.items():
        other[name][:290] = column[:290]
    drop_side(other, np.arange(295, 390, 3))
    return Table(one), Table(other), 290


def tapes_with_a_common_part(records, folder):
    """Two Replace-style tapes that part ways in the middle."""
    middle = len(records) // 2
    while records[middle].ts == records[middle - 1].ts:
        middle += 1
    start = records[middle].ts
    later = [
        r._replace(ts=r.ts + start, order_id=r.order_id + 1_000_000)
        for r in random_records(8, 1_500, replacements=True)
    ]
    tables = [
        lob_engine.extract_features(
            ref.write_tape(folder / f"{name}.lob", tape), depth=2, sample_interval_ns=STEP
        )
        for name, tape in (("one", records), ("other", records[:middle] + later))
    ]
    # Rows before the first event that differs.
    times = tables[0].as_numpy()["timestamp_ns"]
    return *tables, int((times < start).sum())


@pytest.fixture(params=["columns", "replace tapes"])
def split_tables(request, replace_records, tmp_path):
    if request.param == "columns":
        one, other, common = tables_with_a_common_part()
    else:
        one, other, common = tapes_with_a_common_part(replace_records, tmp_path)
    a, b = one.as_numpy(), other.as_numpy()
    for name in ("timestamp_ns", "ofi", "midprice", "bid_px"):
        np.testing.assert_array_equal(a[name][:common], b[name][:common])
    size = min(len(a["bid_px"]), len(b["bid_px"]))
    gone_a, gone_b = (np.isnan(c["midprice"][common:size]) for c in (a, b))
    assert (gone_a != gone_b).any(), "other rows should be one-sided later"
    return one, other, common


def run_both(make, split_tables, **changes):
    one, other, common = split_tables
    schedule = CausalSchedule(**(SCHEDULE | {"test_size": 37} | changes))
    results = [run_walk_forward(recorded(make), *inputs(t), schedule) for t in (one, other)]
    return *results, common


@pytest.mark.parametrize(
    "changes",
    [{}, {"embargo": 9}, {"mode": "rolling", "train_size": 50}, {"min_train_size": 120}],
)
@pytest.mark.parametrize("name", ["qr", "selected"])
def test_the_future_does_not_change_the_past(split_tables, name, changes):
    assert_same_prefix(*run_both(ALL_MODELS[name], split_tables, **changes))


class CentredOnTheBlock:
    """Breaks the rule: subtracts the mean of the block, which is not known yet."""

    def __init__(self):
        self.model = OlsModel()

    def fit(self, dataset):
        self.model.fit(dataset)
        return self

    def predict(self, features):
        signal = self.model.predict(features)
        centred = signal.predictions - signal.predictions.mean()
        return replace_fields(signal, predictions=centred)


def test_a_model_that_looks_ahead_is_found(split_tables):
    results = run_both(CentredOnTheBlock, split_tables)
    with pytest.raises(AssertionError, match="predictions of common rows differ"):
        assert_same_prefix(*results)


# Edges of the schedule


def tiny_inputs(rows=30, horizon=1, times=None, columns=1, interval=10):
    """Every row is causal; all but the last ones have a label."""
    times = np.arange(rows) * 10 if times is None else np.asarray(times)
    X = np.random.default_rng(0).normal(size=(rows, columns))
    n = rows - horizon
    data = make_data(
        X[:n],
        X[:n, 0],
        horizon=horizon,
        times=times[:n],
        label_times=times[horizon:],
        sample_interval_ns=interval,
    )
    features = FeatureMatrix(
        X=X,
        timestamps_ns=times,
        source_indices=np.arange(rows),
        feature_names=data.feature_names,
        spec=data.features.spec,
    )
    return features, data


def sizes(result):
    return [(fold.n_train, len(fold.signal.predictions)) for fold in result.folds]


def run_tiny(source=None, make=OlsModel, incremental=False, **schedule):
    options = {"first_test": 10, "test_size": 8, "min_train_size": 5} | schedule
    return run_walk_forward(
        make,
        *(source or tiny_inputs()),
        CausalSchedule(**options),
        incremental=incremental,
    )


def test_windows():
    # A label that ends at the first row of a block is not known before it.
    assert sizes(run_tiny()) == [(9, 8), (17, 8), (25, 4)]
    assert sizes(run_tiny(embargo=3)) == [(6, 8), (14, 8), (22, 4)]
    assert sizes(run_tiny(tiny_inputs(horizon=4))) == [(6, 8), (14, 8), (22, 4)]
    assert sizes(run_tiny(mode="rolling")) == [(5, 8), (5, 8), (5, 4)]
    assert sizes(run_tiny(mode="rolling", train_size=15)) == [(9, 8), (15, 8), (15, 4)]
    assert sizes(run_tiny(first_test=29)) == [(28, 1)]
    assert sizes(run_tiny(first_test=14, test_size=16)) == [(13, 16)]
    assert sizes(run_tiny(test_size=10**30)) == [(9, 20)]


def test_labels_known_at_the_time_of_the_block_are_left_out():
    # Rows 7 to 12 share a timestamp, so labels ending at row 7 to 9 are only
    # known at the very time the block begins at row 10. No time grid is like that.
    times = np.arange(30) * 10
    times[7:13] = 70
    with pytest.raises(ValueError, match="not on a time grid"):
        run_tiny(tiny_inputs(times=times))
    source = tiny_inputs(times=times, interval=None)
    with pytest.warns(UserWarning, match="unknown"):
        result = run_tiny(source, recorded())
    train = result.folds[0].model.train
    assert result.folds[0].n_train == 6
    assert train.label_end_indices.tolist() == [1, 2, 3, 4, 5, 6]
    assert (train.label_end_timestamps_ns < 70).all()
    # Both cutoffs apply; they do not add up.
    with pytest.warns(UserWarning, match="unknown"):
        assert sizes(run_tiny(source, embargo=3))[0] == (6, 8)
        assert sizes(run_tiny(source, embargo=4))[0] == (5, 8)


def test_blocks_without_enough_training_rows():
    calls = []

    def make():
        calls.append(Recorder(OlsModel()))
        return calls[-1]

    result = run_tiny(make=make, first_test=0, min_train_size=10)
    assert sizes(result) == [(0, 8), (7, 8), (15, 8), (23, 6)]
    assert len(calls) == 2, "no model is needed for a skipped block"
    for fold in result.folds[:2]:
        assert fold.model is None and math.isnan(fold.train_mean)
        assert np.isnan(fold.signal.predictions).all()
        assert fold.signal.spec == result.spec and fold.signal.model_name == "skipped"
    for fold in result.folds[2:]:
        assert np.isfinite(fold.signal.predictions).all()
    rows = np.concatenate([fold.signal.source_indices for fold in result.folds])
    assert rows.tolist() == list(range(30))


@pytest.mark.parametrize("embargo", [2**63 - 1, 2**64, 10**30])
def test_enormous_embargo(embargo):
    result = run_tiny(embargo=embargo)
    assert all(fold.model is None and fold.n_train == 0 for fold in result.folds)


def test_rows_at_the_end_of_the_integers():
    top = 2**63 - 40
    features, data = tiny_inputs()
    features = replace_fields(features, source_indices=np.arange(30) + top)
    data = replace_fields(
        data, source_indices=np.arange(29) + top, label_end_indices=np.arange(1, 30) + top
    )
    result = run_tiny((features, data), embargo=3)
    assert sizes(result) == [(6, 8), (14, 8), (22, 4)]


def test_an_empty_dataset():
    features, data = tiny_inputs()
    result = run_tiny((features, data.take(slice(0, 0))))
    assert sizes(result) == [(0, 8), (0, 8), (0, 4)]


@pytest.mark.parametrize("first_test", [30, 10**30])
def test_no_row_to_test(first_test):
    with pytest.raises(ValueError, match="no row to test"):
        run_tiny(first_test=first_test)


@pytest.mark.parametrize(
    "change",
    [
        {"first_test": -1},
        {"first_test": 1.0},
        {"test_size": 0},
        {"min_train_size": 0},
        {"min_train_size": True},
        {"embargo": -1},
        {"mode": "sliding"},
        {"mode": None},
        {"train_size": 50},
        {"mode": "rolling", "train_size": 29},
        {"mode": "rolling", "train_size": 40.0},
    ],
)
def test_invalid_schedule(change):
    with pytest.raises(ValueError):
        CausalSchedule(**(SCHEDULE | change))


def test_schedule_stores_python_integers():
    schedule = CausalSchedule(
        first_test=np.int8(100), test_size=np.uint8(5), min_train_size=np.int64(3)
    )
    assert schedule == CausalSchedule(first_test=100, test_size=5, min_train_size=3)
    assert all(
        type(getattr(schedule, name)) is int
        for name in ("first_test", "test_size", "min_train_size")
    )


# What the runner refuses


def respecified(part, **changes):
    return replace_fields(part, spec=dataclasses.replace(part.spec, **changes))


def test_sources_must_be_the_same():
    features, data = tiny_inputs()
    for ours, theirs in (("a", "b"), ("a", None), (None, "a")):
        pair = respecified(features, source_id=ours), respecified(data, source_id=theirs)
        with pytest.raises(ValueError, match="sources"):
            run_tiny(pair)
    pair = respecified(features, source_id="a"), respecified(data, source_id="a")
    assert run_tiny(pair).source_id == "a"
    assert run_tiny().source_id is None


@pytest.mark.parametrize(
    ("name", "value", "other"),
    [
        ("tick_size_nanos", 1, 2),
        ("symbol", "A", "B"),
        ("sample_interval_ns", 10, 20),
        ("extracted_depth", 1, 2),
    ],
)
def test_runner_compares_specs(name, value, other):
    features, data = tiny_inputs()
    features = respecified(features, **{name: value})
    with pytest.raises(ValueError, match=name):
        run_tiny((features, respecified(data, **{name: other})))
    if name != "extracted_depth":
        result = run_tiny((features, respecified(data, **{name: None})))
        assert getattr(result.spec, name) == value


def test_runner_compares_feature_names():
    features, data = tiny_inputs(columns=3)
    swapped = renamed(features, ("ofi_l1", "x3", "x2"))
    with pytest.raises(ValueError, match="reordered"):
        run_tiny((swapped, data))


def test_rows_must_have_the_same_times():
    features, data = tiny_inputs()
    later = replace_fields(features, timestamps_ns=features.timestamps_ns + 1)
    with pytest.raises(ValueError, match="different times"):
        run_tiny((later, data))
    # Rows that only one of them has cannot be compared.
    assert len(run_tiny((features.take(slice(0, 20)), data)).folds) == 2


def test_event_tables_are_refused():
    features, data = tiny_inputs()
    for ours, theirs in ((0, 0), (0, None), (None, 0)):
        pair = (
            respecified(features, sample_interval_ns=ours),
            respecified(data, sample_interval_ns=theirs),
        )
        with pytest.raises(ValueError, match="time grid"):
            run_tiny(pair)


def test_warns_only_if_the_interval_is_unknown():
    features, data = tiny_inputs()
    unknown = [respecified(part, sample_interval_ns=None) for part in (features, data)]
    with pytest.warns(UserWarning, match="sample_interval_ns is unknown") as caught:
        run_walk_forward(
            OlsModel, *unknown, CausalSchedule(first_test=10, test_size=8, min_train_size=5)
        )
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for pair in ((features, data), (unknown[0], data), (features, unknown[1])):
            run_tiny(pair)


@pytest.mark.parametrize("unaware", [0, 1], ids=["features", "dataset"])
def test_an_interval_stated_once_holds_for_both(unaware):
    times = np.arange(30) * 10 + (np.arange(30) > 15) * 10
    pair = list(tiny_inputs(times=times))
    pair[unaware] = respecified(pair[unaware], sample_interval_ns=None)
    with pytest.raises(ValueError, match="not on a time grid"):
        run_tiny(pair)


def test_models_must_not_be_used_twice():
    model = OlsModel()
    with pytest.raises(ValueError, match="new instance"):
        run_tiny(make=lambda: model)
    # Not only that of the last block.
    models = [OlsModel(), OlsModel()]
    turns = iter([0, 1, 0])
    with pytest.raises(ValueError, match="new instance"):
        run_tiny(make=lambda: models[next(turns)])


class Custom:
    """Predicts zero; `change` spoils the signal."""

    def __init__(self, change):
        self.change = change

    def fit(self, dataset):
        return self

    def predict(self, features):
        fields = {
            "predictions": np.zeros(len(features)),
            "timestamps_ns": features.timestamps_ns,
            "source_indices": features.source_indices,
            "spec": features.spec,
            "model_name": "custom",
        }
        return SignalResult(**(fields | self.change(features)))


@pytest.mark.parametrize(
    "change",
    [
        lambda f: {"source_indices": f.source_indices + 1},
        lambda f: {"timestamps_ns": f.timestamps_ns + 1},
        lambda f: {"spec": dataclasses.replace(f.spec, source_id="other")},
        lambda f: {"spec": dataclasses.replace(f.spec, target="x", horizon_steps=1)},
        lambda f: {
            "predictions": np.zeros(len(f) - 1),
            "timestamps_ns": f.timestamps_ns[1:],
            "source_indices": f.source_indices[1:],
        },
    ],
)
def test_signals_must_match_the_block(change):
    assert len(run_tiny(make=lambda: Custom(lambda f: {})).folds) == 3
    with pytest.raises(ValueError):
        run_tiny(make=lambda: Custom(change))


def test_a_custom_model_may_abstain():
    def some(features):
        return {"predictions": np.where(features.X[:, 0] > 0, 1.0, NAN)}

    result = run_tiny(make=lambda: Custom(some))
    assert any(np.isnan(fold.signal.predictions).any() for fold in result.folds)
    assert all(fold.model is not None for fold in result.folds)


def test_models_that_break_the_protocol():
    class NoResult(Custom):
        def predict(self, features):
            return np.zeros(len(features))

    class NoSelf(Custom):
        def fit(self, dataset):
            return None

    class Another(Custom):
        def fit(self, dataset):
            return Custom(self.change)

    for make, message in (
        (NoResult, "must return a SignalResult"),
        (NoSelf, "fit must return the model itself"),
        (Another, "fit must return the model itself"),
    ):
        with pytest.raises(ValueError, match=message):
            run_tiny(make=lambda: make(lambda f: {}))
    # A class has fit and predict, but is no model.
    for kind in (OlsModel, Custom):
        with pytest.raises(ValueError, match="make_model must return a model"):
            run_tiny(make=lambda: kind)
    with pytest.raises(ValueError, match="make_model"):
        run_tiny(make=object)
    with pytest.raises(ValueError, match="make_model"):
        run_tiny(make=OlsModel())


def test_errors_of_a_model_surface():
    with pytest.raises(ValueError, match="training rows"):
        run_tiny(tiny_inputs(columns=8), min_train_size=5, first_test=7)


def test_arguments_of_the_wrong_kind():
    features, data = tiny_inputs()
    schedule = CausalSchedule(first_test=10, test_size=8, min_train_size=5)
    for wrong in (
        (data, data, schedule),
        (features, features, schedule),
        (features, data, {}),
    ):
        with pytest.raises(ValueError):
            run_walk_forward(OlsModel, *wrong)


def test_runs_are_deterministic_and_leave_their_inputs_alone(table):
    features, data = inputs(table)
    before = features.X.tobytes(), data.X.tobytes(), data.y.tobytes()
    schedule = CausalSchedule(**SCHEDULE)
    make = ALL_MODELS["selected"]
    one, two = (run_walk_forward(make, features, data, schedule) for _ in range(2))
    assert (features.X.tobytes(), data.X.tobytes(), data.y.tobytes()) == before
    for old, new in zip(one.folds, two.folds, strict=True):
        assert_same_bits(old.model.result, new.model.result)
        assert old.signal.predictions.tobytes() == new.signal.predictions.tobytes()
        assert old.signal.metadata["penalty"] == old.model.result.penalty in GRID


def test_a_result_does_not_keep_its_inputs():
    gc.collect()
    before = {id(o) for o in gc.get_objects() if type(o) in (AlphaDataset, FeatureMatrix)}
    result = run_tiny()
    gc.collect()
    kept = [
        o
        for o in gc.get_objects()
        if type(o) in (AlphaDataset, FeatureMatrix) and id(o) not in before
    ]
    assert result.folds and not kept


# Result types


def every_result():
    data = noisy_data()
    run = run_tiny(first_test=0)
    return {
        "fit": RidgeModel(penalty=0.1).fit(data).result,
        "selection": select_penalty(data, GRID, validation_size=10),
        "schedule": CausalSchedule(**SCHEDULE, mode="rolling", train_size=40),
        "skipped fold": run.folds[0],
        "fold": run.folds[-1],
        "run": run,
    }


def assert_equal(old, new):
    assert type(old) is type(new)
    if isinstance(old, np.ndarray):
        np.testing.assert_array_equal(old, new)
    elif isinstance(old, tuple):
        assert len(old) == len(new)
        for one, other in zip(old, new):
            assert_equal(one, other)
    elif dataclasses.is_dataclass(old):
        for field in dataclasses.fields(old):
            assert_equal(getattr(old, field.name), getattr(new, field.name))
    elif isinstance(old, OlsModel):
        assert_equal(old.result, new.result)
    else:
        np.testing.assert_equal(old, new)


def assert_frozen(instance):
    for field in dataclasses.fields(instance):
        value = getattr(instance, field.name)
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, field.name, value)
        if isinstance(value, MappingProxyType):
            with pytest.raises(TypeError):
                value[0.0] = 1.0
        while isinstance(value, np.ndarray):
            with pytest.raises(ValueError):
                value[...] = 0
            with pytest.raises(ValueError):
                value.setflags(write=True)
            value = value.base
            assert isinstance(value, np.ndarray | bytes)


@pytest.mark.parametrize(
    "duplicate",
    [lambda x: x, copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))],
    ids=["original", "copy", "deepcopy", "pickle"],
)
@pytest.mark.parametrize("name", list(every_result()))
def test_results_are_immutable(name, duplicate):
    original = every_result()[name]
    twin = duplicate(original)
    assert_equal(original, twin)
    assert_frozen(twin)
    assert type(twin).__final__


def test_results_copy_what_they_are_given():
    errors = {0.0: 1.0, 1.0: 2.0}
    selection = PenaltySelection(penalty=0, errors=errors)
    errors[0.0] = 5.0
    assert selection.errors == {0.0: 1.0, 1.0: 2.0}
    with pytest.raises(TypeError):
        hash(selection)
    fit = every_result()["fit"]
    for name in ("coefficients", "centres", "scales", "weights", "singular_values"):
        # Has to agree with the other fields, so these are the values it had.
        values = getattr(fit, name).copy()
        expected = values.tolist()
        twin = replace_fields(fit, **{name: values})
        values[:] = 2
        assert getattr(twin, name).tolist() == expected != values.tolist()


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("fit", {"intercept": NAN}),
        ("fit", {"coefficients": np.array([0, 0, 0, INF])}),
        ("fit", {"coefficients": np.zeros(3)}),
        ("fit", {"coefficients": [0.0] * 4}),
        ("fit", {"singular_values": np.zeros(3)}),
        ("fit", {"singular_values": np.array([1.0, 2.0, 0, 0])}),
        ("fit", {"singular_values": np.array([1.0, 0, 0, -1])}),
        ("fit", {"penalty": -1}),
        ("fit", {"rank": 5}),
        ("fit", {"rank": 0}),
        ("fit", {"rank": 4, "singular_values": np.zeros(4)}),
        ("fit", {"rank": 2, "singular_values": np.array([1.0, 0, 0, 0])}),
        ("fit", {"level": INF}),
        ("fit", {"level": 1e3}),
        ("fit", {"intercept": 1e3}),
        ("fit", {"coefficients": np.ones(4)}),
        ("fit", {"weights": np.ones(4)}),
        ("fit", {"weights": np.ones(3)}),
        ("fit", {"centres": np.full(4, NAN)}),
        ("fit", {"centres": np.full(4, 1e6)}),
        ("fit", {"scales": np.zeros(4)}),
        ("fit", {"scales": np.full(4, 7.0)}),
        ("fit", {"n_obs": 4}),
        ("fit", {"feature_names": ("ofi_l1", "b", "c")}),
        ("fit", {"spec": FeatureSpec(extracted_depth=1, selected_depth=1)}),
        ("selection", {"penalty": 0.5}),
        ("selection", {"penalty": 0, "errors": {0.0: 99.0, 1.0: 1.0}}),
        ("selection", {"penalty": 0, "errors": {0.0: 1.0, 1.0: 1.0}}),
        ("selection", {"penalty": 0, "errors": {0.0: 1e-200, 1.0: 0.0}}),
        ("selection", {"errors": {}}),
        ("selection", {"errors": [1.0]}),
        ("selection", {"errors": {0.0: NAN}}),
        ("fold", {"fold": -1}),
        ("fold", {"model": None}),
        ("fold", {"model": "ols"}),
        ("fold", {"train_mean": NAN}),
        ("fold", {"n_train": 0}),
        ("fold", {"n_train": 24}),
        ("fold", {"model": OlsModel()}),
        ("fold", {"model": OlsModel}),
        ("fold", {"signal": None}),
        ("skipped fold", {"train_mean": 0.0}),
        ("skipped fold", {"model": OlsModel()}),
        ("run", {"folds": ()}),
        ("run", {"folds": None}),
        ("run", {"folds": (1,)}),
        ("run", {"target": ""}),
        ("run", {"horizon_steps": 0}),
        ("run", {"horizon_steps": 2}),
        ("run", {"target": "microprice"}),
        ("run", {"source_id": "other"}),
        ("run", {"feature_names": ("x",)}),
        ("run", {"feature_names": 1}),
        ("run", {"spec": None}),
        ("run", {"schedule": None}),
        ("run", {"schedule": CausalSchedule(first_test=0, test_size=7, min_train_size=5)}),
        ("run", {"schedule": CausalSchedule(first_test=0, test_size=8, min_train_size=20)}),
    ],
)
def test_invalid_results(name, change):
    with pytest.raises(ValueError):
        replace_fields(every_result()[name], **change)


def test_folds_must_be_in_order():
    run = run_tiny()
    folds = run.folds
    replace_fields(run, folds=list(folds[:2]))
    for wrong in (folds[1:], folds[::-1], (folds[0], replace_fields(folds[0], fold=1))):
        with pytest.raises(ValueError):
            replace_fields(run, folds=wrong)


def test_types_of_a_run():
    run = run_tiny()
    assert type(run) is WalkForwardResult and type(run.folds) is tuple
    assert all(type(fold) is FoldResult for fold in run.folds)
    assert all(type(fold.model.result) is LinearFit for fold in run.folds)


def test_contradictions_between_the_parts_of_a_run():
    run = run_tiny(mode="rolling", first_test=10)
    n_train = [fold.n_train for fold in run.folds]
    assert n_train == [5, 5, 5]
    custom = run_tiny(make=lambda: Custom(lambda f: {}))

    def with_rows(result, number, rows, **changes):
        folds = list(result.folds)
        folds[number] = replace_fields(folds[number], n_train=rows)
        return replace_fields(result, folds=folds, **changes)

    # As many rows as can be known: the block begins at row 10, the horizon is 1.
    with_rows(custom, 0, 9)
    for wrong in (10, 1_000_000):
        with pytest.raises(ValueError, match="training rows"):
            with_rows(custom, 0, wrong)
    with pytest.raises(ValueError, match="training rows"):
        with_rows(custom, 1, 8)  # Fewer than for the block before it.
    window = dataclasses.replace(custom.schedule, mode="rolling", train_size=6)
    with pytest.raises(ValueError, match="training rows"):
        replace_fields(custom, schedule=window)
    embargo = dataclasses.replace(custom.schedule, embargo=1)
    with pytest.raises(ValueError, match="training rows"):
        replace_fields(custom, schedule=embargo)
    with pytest.raises(ValueError, match="scheduled row"):
        replace_fields(custom, schedule=dataclasses.replace(custom.schedule, first_test=11))


def test_the_spec_of_a_result_is_that_of_its_signals():
    run = run_tiny()
    labelled = dataclasses.replace(run.spec, target="midprice", horizon_steps=1)
    with pytest.raises(ValueError, match="must not have a target"):
        replace_fields(run, spec=labelled)
    with pytest.raises(ValueError, match="another spec"):
        replace_fields(run, spec=dataclasses.replace(run.spec, tick_size_nanos=7))


# Models in a result


@pytest.mark.parametrize("name", list(ALL_MODELS))
def test_fitting_again_does_not_change_a_result(name):
    made = []

    def make():
        made.append(ALL_MODELS[name]())
        return made[-1]

    source = tiny_inputs(rows=60, columns=2)
    result = run_tiny(source, make, first_test=30, min_train_size=20)
    before = pickle.dumps([fold.model.result for fold in result.folds])
    predictions = [fold.signal.predictions.tobytes() for fold in result.folds]
    other = noisy_data(columns=2)
    for fold, model in zip(result.folds, made, strict=True):
        assert_same_bits(fold.model.result, model.result)
        # Through the result, and through a reference the factory has kept.
        for path in (fold.model, model):
            assert path.fit(other).result.n_obs == 60
        fold.model._result = None
    assert pickle.dumps([fold.model.result for fold in result.folds]) == before
    for fold, old in zip(result.folds, predictions):
        assert fold.model.result.n_obs == fold.n_train < 60
        # Here, source rows are the row numbers of the features.
        block = source[0].take(fold.signal.source_indices)
        assert fold.model.predict(block).predictions.tobytes() == old


class Average:
    """A custom model with a state that is changed in place."""

    def __init__(self):
        self.state = {"mean": np.zeros(1), "rows": []}

    def fit(self, dataset):
        self.state["mean"][0] = dataset.y.mean()
        self.state["rows"].append(len(dataset))
        return self

    def predict(self, features):
        predictions = np.full(len(features), self.state["mean"][0])
        return Custom(lambda f: {"predictions": predictions}).predict(features)


def test_custom_models_are_detached():
    made = []

    def make():
        made.append(Average())
        return made[-1]

    result = run_tiny(make=make)
    other = noisy_data(columns=1)
    for fold, model in zip(result.folds, made, strict=True):
        for path in (fold.model, model):
            path.fit(other)
            path.state["rows"].clear()
        assert fold.model.state["rows"] == [fold.n_train]
        assert fold.model.state["mean"][0] == fold.train_mean
        assert (fold.signal.predictions == fold.train_mean).all()
        twin = pickle.loads(pickle.dumps(fold))
        twin.model.fit(other)
        assert twin.model.state["rows"] == [fold.n_train]


def test_models_that_cannot_be_detached():
    class Locked(Average):
        def __init__(self):
            super().__init__()
            self.lock = threading.Lock()

    class Shared(Average):
        def __deepcopy__(self, memo):
            return self

    class Changed(Average):
        def __deepcopy__(self, memo):
            return Average()

    for make in (Locked, Shared, Changed):
        with pytest.raises(ValueError, match="copy.deepcopy"):
            run_tiny(make=make)


# Numbers far from 1


def assert_exact_predictions(model, data, X, penalty=0.0, rtol=1e-12):
    """Compares with rational arithmetic, relative to the largest prediction."""
    features = replace_fields(data.features.take(slice(0, len(X))), X=X)
    predictions = model.predict(features).predictions
    expected = np.array([float(p) for p in exact_predictions(data, X, penalty)])
    assert expected.any()
    np.testing.assert_allclose(
        predictions, expected, rtol=0, atol=rtol * np.abs(expected).max()
    )


ZERO_MODELS = {name: MODELS[name] for name in ("qr", "svd", "ridge 0")}


@pytest.mark.parametrize("make", ZERO_MODELS.values(), ids=ZERO_MODELS)
@pytest.mark.parametrize("offset", [0, 1e6, 1e12, -3e12])
def test_offsets_do_not_disturb_predictions(make, offset):
    x = np.array([0.0, 1, 2, 4, 6])
    data = make_data((offset + x)[:, None], x / 3)
    assert_exact_predictions(make().fit(data), data, data.X, rtol=1e-14)
    ramp = make_data((offset + np.arange(6.0))[:, None], 0.1 * np.arange(6))
    predictions = make().fit(ramp).predict(ramp.features).predictions
    np.testing.assert_allclose(predictions, 0.1 * np.arange(6), rtol=0, atol=1e-15)


@pytest.mark.parametrize("penalty", [0.01, 1.0])
def test_offsets_with_a_penalty(penalty):
    # The mean of the columns is not a float, so centring once leaves a rest.
    rng = np.random.default_rng(2)
    X = rng.integers(-9, 9, size=(21, 2)) + np.array([1e13, -3e12])
    data = make_data(X, rng.normal(size=21))
    model = RidgeModel(penalty=penalty).fit(data)
    assert_exact_predictions(model, data, X, penalty, rtol=1e-13)
    _, coefficients = exact_solution(X, data.y, penalty)
    np.testing.assert_allclose(model.result.coefficients, coefficients, rtol=1e-13)


def test_a_target_with_an_offset():
    data = noisy_data(rows=25, columns=2)
    y = np.round(data.y * 64) + 1e13
    data = replace_fields(data, y=y)
    _, coefficients = exact_solution(data.X, y, 0.5)
    fit = RidgeModel(penalty=0.5).fit(data).result
    np.testing.assert_allclose(fit.coefficients, coefficients, rtol=1e-13)


def test_selection_with_offsets():
    data = noisy_data(columns=2)
    # Multiples of 1/16, so that adding the offset is exact.
    X = np.round(data.X * 16) / 16
    y = X @ [1.0, -2.0]
    plain, moved = (make_data(X + offset, y) for offset in (0, 1e11))
    options = {"validation_size": 15}
    one, two = (select_penalty(part, (0.0, 1e-9), **options) for part in (plain, moved))
    assert one.penalty == two.penalty == 0
    assert max(one.errors[0.0], two.errors[0.0]) < 1e-13
    expected = reference_selection(moved, two.errors, 15, 0)
    assert dict(two.errors) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("make", ZERO_MODELS.values(), ids=ZERO_MODELS)
@pytest.mark.parametrize("offset", [0.0, 2.5])
def test_coefficients_too_small_for_a_float(make, offset):
    x = np.arange(6.0) - 2.5 + offset
    data = make_data((x * 1e200)[:, None], x * 1e-150)
    model = make().fit(data)
    # The coefficient of 1e-350 is lost, but not the relationship.
    assert model.result.coefficients.tolist() == [0] and model.result.weights[0] > 1e-150
    assert_exact_predictions(model, data, data.X)
    assert abs(model.result.intercept) < 1e-160


@pytest.mark.parametrize(
    ("x_scale", "y_scale", "penalty"),
    [
        (1e-200, 1.0, 1e308),
        (1e-200, 1e150, 1e308),
        (1e-300, 1e-5, 1.7e308),
        (1e100, 1e280, 1e300),
        (1.0, 1e300, 1e308),
        (1e-150, 1e-150, 1e-30),
        (1.0, 1.0, 1 - 2**-53),
        (1.0, 1.0, 1 + 2**-52),
    ],
)
def test_ridge_at_extreme_scales(x_scale, y_scale, penalty):
    x = np.array([-1.0, 1, -1, 1, 3, 0.5])
    z = np.array([2.0, 1, 0, 1, -1, 4])
    y = (x - z) * y_scale
    data = make_data(np.column_stack([x, z]) * x_scale, y)
    model = RidgeModel(penalty=penalty).fit(data)
    _, coefficients = exact_solution(data.X, y, penalty)
    assert coefficients.all() and np.isfinite(coefficients).all()
    np.testing.assert_allclose(model.result.coefficients, coefficients, rtol=1e-12)
    assert_exact_predictions(model, data, data.X, penalty)


def test_an_enormous_penalty_by_hand():
    # Standardized, x is itself: b = 1e150 / (1 + 1e308), and 1e-200 is the unit.
    x = np.array([-1.0, 1, -1, 1])
    data = make_data((x * 1e-200)[:, None], x * 1e150)
    fit = RidgeModel(penalty=1e308).fit(data).result
    assert fit.coefficients[0] == pytest.approx(1e42, rel=1e-13)


def test_shrinking_is_smooth_over_the_whole_range():
    data = noisy_data()
    size = [
        np.abs(RidgeModel(penalty=10.0**power).fit(data).result.coefficients).max()
        for power in range(-20, 309, 4)
    ]
    assert size == sorted(size, reverse=True) and size[-1] > 0
    # Far beyond the singular values, the weights are inverse to the penalty.
    for one, other in itertools.pairwise(size[20:]):
        assert one / other == pytest.approx(1e4, rel=1e-10)


@pytest.mark.parametrize("scale", [1e-300, 1e-180, 1e-170, 1.0, 1e160, 1e290])
def test_selection_does_not_depend_on_the_unit_of_the_target(scale):
    x = np.arange(6.0) - 2.5
    data = make_data(x[:, None], x * scale)
    for grid in ((0.0, 10.0), (0.0, 1.0), (10.0, 0.0)):
        selection = select_penalty(data, grid, validation_size=2)
        assert selection.penalty == 0
        worse = selection.errors[max(grid)]
        assert worse == pytest.approx(
            reference_selection(data, grid, 2, 0)[max(grid)], rel=1e-12, abs=0
        )
        assert selection.errors[0.0] < 1e-14 * worse

    noisy = noisy_data()
    plain = select_penalty(noisy, GRID, validation_size=15)
    rescaled = replace_fields(noisy, y=noisy.y * scale)
    scaled = select_penalty(rescaled, GRID, validation_size=15)
    assert scaled.penalty == plain.penalty
    for penalty, error in plain.errors.items():
        assert scaled.errors[penalty] == pytest.approx(error * scale, rel=1e-11, abs=0)


@pytest.mark.parametrize(("ratio", "winner"), [(1 + 0.9e-12, 1.0), (1 + 1.1e-12, 0.0)])
@pytest.mark.parametrize("unit", [1e-200, 1.0, 1e200])
def test_the_tolerance_of_ties(ratio, winner, unit):
    # The ratio is one of squares.
    errors = {0.0: unit, 1.0: unit * math.sqrt(ratio)}
    PenaltySelection(penalty=winner, errors=errors)
    with pytest.raises(ValueError, match="smallest error"):
        PenaltySelection(penalty=1 - winner, errors=errors)


@pytest.mark.parametrize(("excess", "winner"), [(0.5e-12, 1), (2e-12, 0)])
def test_the_tolerance_of_ties_from_data(excess, winner):
    # As above: the error grows in proportion to a small penalty.
    data = noisy_data()
    y = data.y.copy()
    slopes = OlsModel().fit(data).result.coefficients
    y[40:] = 3 * (data.X[40:] - data.X.mean(axis=0)) @ slopes
    data = replace_fields(data, y=y)
    low, high = select_penalty(data, (0.0, 1e-6), validation_size=20).errors.values()
    penalty = excess * 1e-6 / ((high / low) ** 2 - 1)
    selection = select_penalty(data, (0.0, penalty), validation_size=20)
    assert selection.penalty == (0.0, penalty)[winner]


@pytest.mark.parametrize("values", [[1.7e308] * 9, [-1.7e308] * 3, [1.7e308, 1.5e308]])
def test_training_means_near_the_largest_float(values):
    y = np.resize(np.array(values), 29)
    features, data = tiny_inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = run_tiny(
            (features, replace_fields(data, y=y)), lambda: Custom(lambda f: {})
        )
    for fold in result.folds:
        exact = sum(Fraction(v) for v in y[: fold.n_train].tolist()) / fold.n_train
        assert fold.train_mean == pytest.approx(float(exact), rel=1e-14)
    assert walk_forward._mean(np.full(7, np.finfo(float).max)) == np.finfo(float).max


# Cutoffs for singular values


EPS = 2.0**-52


@pytest.mark.parametrize("make", [OlsModel, lambda **k: OlsModel(solver="svd", **k)])
def test_a_singular_value_at_the_cutoff_counts_as_zero(make):
    exact = 0
    for seed in range(20):
        data = noisy_data(seed=seed)
        full = make(rcond=0).fit(data).result
        s = full.singular_values
        at = float(s[-1] / s[0])
        fit = make(rcond=at).fit(data).result
        # Whatever rounding makes of the product, rank and solution agree.
        if at * s[0] == s[-1]:
            exact += 1
            assert fit.rank == 3
        X = standardized(data.X)
        U, values, Vt = np.linalg.svd(X, full_matrices=False)
        kept = slice(0, fit.rank)
        expected = Vt[kept].T @ (U.T[kept] @ data.y / values[kept])
        np.testing.assert_allclose(fit.weights, expected, rtol=1e-10)
        assert fit.rank == (4 if s[-1] > at * s[0] else 3)
    assert exact > 5, "the boundary itself should be hit"


def nearly_equal_columns(distance, offset=0.0, rows=400):
    rng = np.random.default_rng(4)
    x, other = rng.normal(size=(2, rows))
    X = np.column_stack([x, x + offset + distance * other])
    return make_data(X, x + rng.normal(size=rows))


def last_ratio(data):
    s = OlsModel(rcond=0).fit(data).result.singular_values
    return s[-1] / s[0]


@pytest.mark.parametrize("solver", ["qr", "svd"])
def test_the_default_cutoff(solver):
    # max(n, p) * eps, in which n decides here; found by scaling the distance.
    cutoff = 400 * EPS
    unit = 1e-6 / last_ratio(nearly_equal_columns(1e-6))
    for factor, rank in ((0.5, 1), (2, 2)):
        data = nearly_equal_columns(factor * cutoff * unit)
        assert last_ratio(data) == pytest.approx(factor * cutoff, rel=0.05, abs=0)
        assert OlsModel(solver=solver).fit(data).result.rank == rank


@pytest.mark.parametrize("offset", [0, 1e3, 1e5, 1e8, -1e10])
@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_collinear_columns_with_an_offset(make, offset):
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(2, 500))
    y = x - z + rng.normal(size=500)
    fit = make().fit(make_data(np.column_stack([x, x + offset, z]), y)).result
    assert fit.rank == 2
    assert fit.coefficients[0] == pytest.approx(fit.coefficients[1], rel=1e-5)
    plain = make().fit(make_data(np.column_stack([x, x, z]), y)).result
    np.testing.assert_allclose(fit.coefficients, plain.coefficients, rtol=1e-5)


@pytest.mark.parametrize("solver", ["qr", "svd"])
def test_the_cutoff_follows_the_offset(solver):
    # In direction (1, -1) / sqrt(2), errors of eps * 1e6 count in one column.
    data = nearly_equal_columns(1e-4, offset=1e6)
    ratio = np.abs(data.X).max(axis=0) / data.X.std(axis=0)
    s = OlsModel(rcond=0).fit(data).result.singular_values
    cutoff = EPS * math.sqrt(400) * ratio.sum() / math.sqrt(2)
    unit = 1e-4 / s[-1]
    for factor, rank in ((0.4, 1), (2.5, 2)):
        near = nearly_equal_columns(factor * cutoff * unit, offset=1e6)
        assert OlsModel(solver=solver).fit(near).result.rank == rank
        # An explicit cutoff is taken as it is.
        assert OlsModel(solver=solver, rcond=1e-15).fit(near).result.rank == 2


def test_an_offset_only_affects_its_own_column():
    data = nearly_equal_columns(1e-9)
    X = np.column_stack([data.X, 1e10 + np.random.default_rng(1).normal(size=400)])
    assert OlsModel().fit(make_data(X, data.y)).result.rank == 3


@pytest.mark.parametrize("rcond", [None, 0, 1e-300])
@pytest.mark.parametrize("make", [
    OlsModel,
    lambda **k: OlsModel(solver="svd", **k),
    lambda **k: RidgeModel(penalty=0, **k),
    lambda **k: RidgeModel(penalty=1e-30, **k),
    lambda **k: RidgeModel(penalty=0.3, **k),
])  # fmt: skip
def test_equal_columns_share_their_weight_for_any_cutoff(make, rcond):
    ramp = np.arange(6.0)
    fit = make(rcond=rcond).fit(make_data(np.column_stack([ramp, ramp]), ramp**2)).result
    assert fit.rank == 1 and fit.singular_values[1] == 0
    if fit.penalty < 0.1:
        np.testing.assert_allclose(fit.coefficients, [2.5, 2.5], rtol=1e-14)

    # Three of one and two of another, with an offset, a constant and a free one.
    a, b, c = np.random.default_rng(0).normal(size=(3, 30))
    b = b + 1e7
    X = np.column_stack([a, b, a, np.full(30, 5.0), c, b, a])
    data = make_data(X, a - 2 * b + c)
    fit = make(rcond=rcond).fit(data).result
    assert fit.rank == 3 and (fit.singular_values[3:] == 0).all()
    assert fit.coefficients[0] == fit.coefficients[2] == fit.coefficients[6] != 0
    assert fit.coefficients[1] == fit.coefficients[5] != 0 and fit.coefficients[3] == 0
    # Reference on the distinct columns only, each stretched by the root of its
    # number of copies, which is well conditioned on every kernel. Solving the
    # normal equations of all six columns instead lost digits on some of them.
    copies = np.array([3.0, 2.0, 1.0])
    merged = standardized(np.column_stack([a, b, c])) * np.sqrt(copies)
    centred = data.y - data.y.mean()
    if fit.penalty:
        merged = np.vstack([merged, np.sqrt(30 * fit.penalty) * np.eye(3)])
        centred = np.r_[centred, np.zeros(3)]
    beta = np.linalg.lstsq(merged, centred, rcond=None)[0] / np.sqrt(copies)
    expected = beta[[0, 1, 0, 2, 1, 0]]
    np.testing.assert_allclose(np.delete(fit.weights, 3), expected, rtol=1e-10)
    Z = standardized(np.delete(X, 3, axis=1))
    s = np.linalg.svd(Z, compute_uv=False)
    np.testing.assert_allclose(fit.singular_values[:3], s[:3], rtol=1e-7)


# Cutoffs in the selection


def test_selection_uses_the_cutoff_everywhere():
    data = noisy_data()
    options = {"validation_size": 15}
    s = OlsModel().fit(data.take(slice(0, 44))).result.singular_values
    rcond = float(s[-1] / s[0]) * 1.2
    kept = OlsModel(rcond=rcond).fit(data.take(slice(0, 44)))
    assert kept.result.rank == 3, "the cutoff should remove a direction"

    # Validation: every candidate is scored with that direction left out.
    selection = select_penalty(data, GRID, rcond=rcond, **options)
    plain = select_penalty(data, GRID, **options)
    tail = data.take(slice(45, None))
    for penalty in GRID:
        model = RidgeModel(penalty=penalty, rcond=rcond).fit(data.take(slice(0, 44)))
        residuals = tail.y - model.predict(tail.features).predictions
        error = math.sqrt(np.mean(residuals**2))
        assert selection.errors[penalty] == pytest.approx(error, rel=1e-13)
        assert abs(plain.errors[penalty] - error) > 1e-6 * error


def test_a_selecting_model_passes_its_cutoff_on(monkeypatch):
    data = noisy_data()
    s = OlsModel().fit(data).result.singular_values
    rcond = float(s[-1] / s[0]) * 1.2
    choices = []
    select = linear.select_penalty

    def spy(*args, **kwargs):
        choices.append(select(*args, **kwargs))
        return choices[-1]

    monkeypatch.setattr(linear, "select_penalty", spy)
    model = SelectedRidgeModel(penalties=GRID, validation_size=15, rcond=rcond).fit(data)
    expected = select(data, GRID, validation_size=15, rcond=rcond)
    assert choices == [expected] != [select(data, GRID, validation_size=15)]
    assert model.result.rank == 3
    refit = RidgeModel(penalty=expected.penalty, rcond=rcond).fit(data)
    assert_same_bits(model.result, refit.result)


# Labels and times in the selection


def test_selection_near_the_end_of_the_integers():
    plain = noisy_data(columns=2)
    top = 2**63 - 70
    data = replace_fields(
        plain,
        source_indices=np.arange(60) + top,
        label_end_indices=np.arange(1, 61) + top,
    )
    for embargo in (0, 9, 20):
        one, two = (
            select_penalty(part, GRID, validation_size=15, embargo=embargo)
            for part in (plain, data)
        )
        assert one == two
        expected = reference_selection(data, GRID, 15, embargo)
        assert dict(two.errors) == pytest.approx(expected, rel=1e-10)


def repeated_times():
    """Rows 25 to 31 share a timestamp, so a tail from row 30 begins at that of
    the labels of rows 24 to 28."""
    times = np.arange(61) * 10
    times[25:32] = 250
    plain = noisy_data(columns=2)
    return make_data(plain.X, plain.y, times=times[:60], label_times=times[1:])


@pytest.mark.parametrize("embargo", [0, 3, 8])
def test_selection_ignores_labels_known_when_the_tail_begins(embargo):
    data = repeated_times()
    options = {"validation_size": 30, "embargo": embargo}
    before = select_penalty(data, GRID, **options)
    expected = reference_selection(data, GRID, 30, embargo)
    assert dict(before.errors) == pytest.approx(expected, rel=1e-10)
    # The last row to learn from: its label ends at row 24, at an earlier time.
    last = min(23, 28 - embargo)
    y = data.y.copy()
    y[last + 1 : 30] += 1e6
    assert select_penalty(replace_fields(data, y=y), GRID, **options) == before
    y[last] += 1
    assert select_penalty(replace_fields(data, y=y), GRID, **options) != before


def test_selection_by_time_in_a_small_case():
    def errors(target):
        data = make_data(
            np.arange(5.0)[:, None],
            [0, 1, target, 3, 4],
            times=[0, 1, 2, 3, 3],
            label_times=[1, 2, 3, 3, 4],
        )
        return select_penalty(data, (0.0, 1.0), validation_size=1)

    # Only the labels of rows 0 and 1 end before time 3.
    assert errors(2) == errors(100)
    assert errors(2).penalty == 0 and errors(2).errors[1.0] == pytest.approx(1.75)


def test_selection_by_time_within_a_run():
    features, plain = tiny_inputs(rows=60, columns=2, interval=None)
    times = np.arange(60) * 10
    times[25:32] = 250
    features = replace_fields(features, timestamps_ns=times)
    data = replace_fields(
        plain, timestamps_ns=times[:59], label_end_timestamps_ns=times[1:]
    )
    seen = []

    def make():
        seen.append(SelectedRidgeModel(penalties=GRID, validation_size=20))
        return seen[-1]

    y = data.y + np.random.default_rng(0).normal(size=59)
    y[24:30] += 1e6

    def choices(target):
        with pytest.warns(UserWarning, match="unknown"):
            run_tiny(
                (features, replace_fields(data, y=target)), make, first_test=51, test_size=9
            )
        part = replace_fields(data, y=target).take(slice(0, 50))
        assert seen[-1].result.n_obs == 50
        return select_penalty(part, GRID, validation_size=20)

    first = choices(y)
    assert seen[-1].result.penalty == first.penalty
    y[24:30] -= 2e6
    assert choices(y) == first and seen[-1].result.penalty == first.penalty


# Reduction in blocks


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
@pytest.mark.parametrize("block", [1, 7, 24, 25])
def test_blocks_of_rows_do_not_change_a_fit(monkeypatch, make, block):
    data = noisy_data(rows=25, scales=SCALES[1])
    whole = make().fit(data).result
    monkeypatch.setattr(linear, "_BLOCK", block)
    fit = make().fit(data).result
    _, coefficients = exact_solution(data.X, data.y, fit.penalty)
    np.testing.assert_allclose(fit.coefficients, coefficients, rtol=1e-11)
    np.testing.assert_allclose(fit.singular_values, whole.singular_values, rtol=1e-12)


def test_more_rows_than_a_block():
    rows = 2 * linear._BLOCK + 5
    data = noisy_data(rows=rows)
    design = np.column_stack([np.ones(rows), data.X])
    expected = np.linalg.lstsq(design, data.y, rcond=None)[0]
    for solver in ("qr", "svd"):
        fit = OlsModel(solver=solver).fit(data).result
        np.testing.assert_allclose([fit.intercept, *fit.coefficients], expected, rtol=1e-10)


@every_model
def test_fitting_needs_little_memory(make):
    data = noisy_data(rows=200_000, columns=8)
    make().fit(noisy_data())
    tracemalloc.start()
    try:
        # The limits below mean nothing unless arrays of NumPy are traced.
        known = np.ones(100_000)
        assert 1 <= tracemalloc.get_traced_memory()[1] / known.nbytes < 1.1
        del known
        tracemalloc.reset_peak()
        model = make().fit(data)
        fitting = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        features = data.features
        model.predict(features)
        predicting = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # A few columns and blocks, instead of several copies of the matrix.
    assert fitting < 0.5 * data.X.nbytes
    assert predicting < 0.7 * data.X.nbytes


# One table


def test_features_must_have_the_same_values(monkeypatch):
    features, data = tiny_inputs(columns=3)
    with pytest.raises(ValueError, match="different values"):
        run_tiny((features, replace_fields(data, X=-50 * data.X + 3)))
    monkeypatch.setattr(walk_forward, "_COMPARED", 7)
    for row in (0, 6, 7, 20, 28):
        X = data.X.copy()
        X[row, 1] = np.nextafter(X[row, 1], 9)
        changed = replace_fields(data, X=X)
        with pytest.raises(ValueError, match="different values"):
            run_tiny((features, changed))
        # Without that row in the features, there is nothing to compare.
        others = np.delete(np.arange(30), row)
        run_tiny((features.take(others), changed))
    run_tiny((features, data.take(np.arange(1, 29, 3))))


@pytest.mark.parametrize(
    "times",
    [
        np.arange(30) * 10 + 5,
        np.arange(30) * 20,
        np.arange(30) * 10 + (np.arange(30) > 15) * 10,
        np.where(np.arange(30) == 29, 280, np.arange(30) * 10),
        np.full(30, 40),
    ],
    ids=["shifted", "coarser", "gap", "repeated end", "constant"],
)
def test_times_must_be_on_the_declared_grid(times):
    with pytest.raises(ValueError, match="not on a time grid"):
        run_tiny(tiny_inputs(times=times))
    with pytest.warns(UserWarning, match="unknown"):
        run_tiny(tiny_inputs(times=times, interval=None), lambda: Custom(lambda f: {}))


def test_both_inputs_must_be_on_the_same_grid():
    features, data = tiny_inputs()
    # Without common rows, each is on a grid of its own and no times contradict.
    early, late = features.take(slice(0, 20)), data.take(slice(22, None))
    run_tiny((early, late))
    late = replace_fields(
        late,
        timestamps_ns=late.timestamps_ns + 50,
        label_end_timestamps_ns=late.label_end_timestamps_ns + 50,
    )
    with pytest.raises(ValueError, match="not on a time grid"):
        run_tiny((early, late))


def test_grids_with_dropped_rows_and_extreme_times():
    features, data = tiny_inputs()
    fewer = features.take(np.arange(0, 30, 2)), data.take(np.arange(0, 29, 3))
    run_tiny(fewer, first_test=14)
    # Any multiple of the interval can be the first time, also a negative one.
    for start in (-150, 70, 2**63 - 298 - (2**63 - 298) % 10):
        run_tiny(tiny_inputs(times=np.arange(30) * 10 + start))
    wide = np.array([-(2**62), 2**62])
    assert walk_forward._grid_origin(np.array([0, 2]), wide, 2**62) == -(2**62)
    assert walk_forward._grid_origin(np.array([0, 1]), wide, 2**63) is None
    assert walk_forward._grid_origin(np.array([0, 1]), wide, 2**62) is None
    with pytest.raises(ValueError, match="time grid"):
        run_tiny(tiny_inputs(interval=10**30))


@pytest.mark.parametrize("interval", [10, None])
def test_label_ends_must_have_the_times_of_the_features(interval):
    features, data = tiny_inputs(interval=interval)
    ends = data.label_end_timestamps_ns.copy()
    ends[-1] = 281  # Row 29 is at 290, and has no label that could tell.
    with pytest.raises(ValueError, match="different times: a label end"):
        run_tiny((features, replace_fields(data, label_end_timestamps_ns=ends)))
    # A gap in the dataset hides the row where the label of row 10 ends.
    sparse = data.take(np.array([*range(11), *range(15, 29)]))
    for time, row in ((105, 10), (139, 10)):
        ends = sparse.label_end_timestamps_ns.copy()
        assert ends[row] == 110
        ends[row] = time
        with pytest.raises(ValueError, match="different times: a label end"):
            run_tiny((features, replace_fields(sparse, label_end_timestamps_ns=ends)))
    # Nor may it be on the wrong side of the rows next to it.
    around = features.take(np.delete(np.arange(30), 11))
    ends[10] = 125
    with pytest.raises(ValueError, match="different times: a label end"):
        run_tiny((around, replace_fields(sparse, label_end_timestamps_ns=ends)))


def test_names_are_compared_in_order():
    names = tuple(f"x{number}" for number in range(2_000))
    spec = noisy_data().spec
    with pytest.raises(ValueError, match="reordered"):
        check_same_features(names[::-1], spec, names, spec)
    with pytest.raises(ValueError, match=r"missing \['x3', 'x7'\], extra \['b', 'a'\]"):
        others = ("b", *(name for name in names if name not in ("x3", "x7")), "a")
        check_same_features(others, spec, names, spec)


# Access to the models of a result


def every_way_to_a_model(fold):
    """Whatever the public side of a fold and of its class gives when asked."""
    descriptor = FoldResult.model
    yield fold.model
    yield getattr(fold, "model")
    for owner in (descriptor, type(descriptor)):
        for name in dir(owner):
            member = getattr(owner, name)
            yield member
            if not callable(member) or name in ("__class__", "__init_subclass__"):
                continue
            for arguments in ((), (fold,), (fold, FoldResult), (descriptor, fold)):
                try:
                    yield member(*arguments)
                except (TypeError, AttributeError, ValueError):
                    pass
    yield from (value for value in vars(FoldResult).values())


@pytest.mark.parametrize("make", [OlsModel, lambda: Average()], ids=["ols", "custom"])
def test_no_public_way_leads_to_the_stored_model(make):
    fold = run_tiny(make=make).folds[0]
    kept = walk_forward._stored_model(fold)
    before, models = pickle.dumps(kept), 0
    for found in every_way_to_a_model(fold):
        assert found is not kept
        if isinstance(found, AlphaModel) and not isinstance(found, type):
            models += 1
            found.fit(noisy_data(columns=1))
    assert models > 3, "the descriptor should have returned copies"
    assert not hasattr(FoldResult.model, "stored")
    assert not hasattr(FoldResult.model, "__dict__")
    assert walk_forward._stored_model(fold) is kept and pickle.dumps(kept) == before


FIT_ARRAYS = ("coefficients", "centres", "scales", "weights", "singular_values")


def contents(fold):
    """All that a fold says, in bytes and plain values."""
    fit, signal = fold.model.result, fold.signal
    again = fold.model.predict(tiny_inputs(columns=2)[0].take(slice(10, 18)))
    return (
        [getattr(fit, name).tobytes() for name in FIT_ARRAYS],
        [fit.intercept, fit.level, fit.penalty, fit.rank, fit.n_obs, fit.feature_names],
        repr(fit.spec),
        again.predictions.tobytes(),
        signal.predictions.tobytes(),
        dict(signal.metadata),
        [fold.fold, fold.train_mean, fold.n_train],
    )


def overwrite(model):
    """Changes all of a fitted model that Python lets one change, even by force."""
    fit = model.result
    for name in FIT_ARRAYS:
        before = getattr(fit, name)
        getattr(LinearFit, name).__set__(fit, before + 7)
        assert (getattr(fit, name) != before).all(), "this should have worked"
    for name in ("intercept", "level", "penalty", "rank", "n_obs"):
        object.__setattr__(fit, name, 99)
    object.__setattr__(fit, "feature_names", ("a", "b"))
    object.__setattr__(fit.spec, "horizon_steps", 77)
    model.fit(noisy_data(columns=2))


def use_public_members(field, fit):
    """Calls whatever an array field offers under a public name, to write to `fit`."""
    for name in (name for name in dir(field) if not name.startswith("_")):
        for value in (fit.centres, LinearFit, fit):
            for arguments in ((fit, value), (fit,), (value,)):
                try:
                    getattr(field, name)(*arguments)
                except (TypeError, AttributeError, ValueError):
                    pass


@pytest.mark.parametrize("incremental", [False, True], ids=["from scratch", "incremental"])
@pytest.mark.parametrize(
    "make",
    [
        OlsModel,
        lambda: RidgeModel(penalty=0.1),
        lambda: SelectedRidgeModel(penalties=(0.0, 0.1), validation_size=3),
    ],
    ids=["ols", "ridge", "selected"],
)
def test_a_past_fold_cannot_be_changed(make, incremental):
    returned = []

    def factory():
        returned.append(make())
        return returned[-1]

    run = run_tiny(tiny_inputs(columns=2), factory, incremental)
    before = [contents(fold) for fold in run.folds]
    assert len(returned) == len(run.folds) == 3

    def unchanged():
        return [contents(fold) for fold in run.folds] == before

    for fold in run.folds:
        # A model that was read, refitted and overwritten.
        fold.model.fit(noisy_data(columns=2))
        overwrite(fold.model)
        assert unchanged()
        # The descriptor of the model.
        overwrite(FoldResult.model.__get__(fold, FoldResult))
        with pytest.raises(dataclasses.FrozenInstanceError):
            FoldResult.model.__set__(fold, make().fit(noisy_data(columns=2)))
        assert unchanged()
        # The descriptors of the arrays, on the class.
        fit = fold.model.result
        for name in FIT_ARRAYS:
            use_public_members(getattr(LinearFit, name), fit)
        # The old public names must be gone, so these calls must raise.
        with pytest.raises(AttributeError):
            LinearFit.coefficients.install(fit, LinearFit.centres.stored(fit))
        assert unchanged()
        assert fit.coefficients.tobytes() == contents(fold)[0][0]
    # Instances the factory has kept.
    for model in returned:
        overwrite(model)
    assert unchanged()
    # Duplicates of the results, and of a model or a fit read from them.
    for duplicate in (
        copy.copy,
        copy.deepcopy,
        lambda part: pickle.loads(pickle.dumps(part)),
        dataclasses.replace,
        replace_fields,
    ):
        twin = duplicate(run)
        for fold in [*twin.folds, *(duplicate(fold) for fold in run.folds)]:
            overwrite(fold.model)
        for fold in run.folds:
            model = fold.model
            model._result = duplicate(model.result)
            overwrite(model)
            overwrite(copy.deepcopy(fold.model))
        assert unchanged()


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_deep_copies_of_a_model_share_nothing_that_was_fitted(make):
    model = make().fit(noisy_data())
    twin = copy.deepcopy(model)
    assert_same_bits(model.result, twin.result)
    assert twin.result is not model.result and twin.result.spec == model.result.spec
    assert twin.result.spec is not model.result.spec
    for name in FIT_ARRAYS:
        one, other = getattr(model.result, name), getattr(twin.result, name)
        assert not np.shares_memory(one, other)
        with pytest.raises(ValueError):
            other.setflags(write=True)
    unfitted = copy.deepcopy(make())
    with pytest.raises(RuntimeError):
        unfitted.result


def test_array_fields_offer_no_public_members():
    checked = 0
    for kind in (FeatureMatrix, AlphaDataset, SignalResult, LinearFit):
        for name in (field.name for field in dataclasses.fields(kind)):
            field = getattr(kind, name)
            if type(field).__name__ == "_ArrayField":
                assert not [name for name in dir(field) if not name.startswith("_")]
                checked += 1
    assert checked == 3 + 6 + 3 + 5


def test_the_model_of_a_fold_cannot_be_replaced():
    fold = run_tiny().folds[0]
    other = OlsModel().fit(noisy_data(columns=1))
    for change in (
        lambda: setattr(fold, "model", other),
        lambda: object.__setattr__(fold, "model", other),
        lambda: FoldResult.model.__set__(fold, other),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            change()
    with pytest.raises(AttributeError):
        object.__delattr__(fold, "model")
    assert fold.model.result.n_obs == 9


@pytest.mark.parametrize(
    "duplicate",
    [
        copy.copy,
        copy.deepcopy,
        lambda fold: pickle.loads(pickle.dumps(fold)),
        lambda fold: dataclasses.replace(fold),
        replace_fields,
    ],
    ids=["copy", "deepcopy", "pickle", "replace", "constructor"],
)
def test_duplicates_of_a_fold_have_models_of_their_own(duplicate):
    fold = run_tiny().folds[0]
    before = pickle.dumps(fold.model.result)
    twin = duplicate(fold)
    kept = {id(walk_forward._stored_model(one)) for one in (fold, twin)}
    assert len(kept) == 2
    for one in (twin, fold):
        one.model.fit(noisy_data(columns=1))
    for one in (twin, fold):
        assert pickle.dumps(one.model.result) == before


def test_what_the_runner_cannot_notice_about_copies():
    """Both are obligations of custom models, as the documentation says."""

    class Forgets(Average):
        def __deepcopy__(self, memo):
            return type(self)()

    fold = run_tiny(make=Forgets).folds[0]
    assert fold.model.state["rows"] == [] and fold.n_train == 9
    assert (fold.signal.predictions == fold.train_mean).all()

    def sharing():
        rows = []

        class Shares(Average):
            def fit(self, dataset):
                rows.append(len(dataset))
                return super().fit(dataset)

            def seen(self):
                return list(rows)

        return Shares

    fold = run_tiny(make=sharing()).folds[0]
    assert fold.model.seen() == [9, 17, 25], "a closure is not copied"
    # What is in the instance is independent all the same.
    assert fold.model.state["rows"] == [9]


@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt, SystemExit])
def test_errors_that_are_not_about_the_model_pass_through(error):
    class Fails(Average):
        def __deepcopy__(self, memo):
            raise error

    with pytest.raises(error):
        run_tiny(make=Fails)


def test_the_runner_does_not_keep_models_alive():
    alive, most = [], []

    class Hoards(Average):
        def __init__(self):
            super().__init__()
            gc.collect()
            most.append(sum(reference() is not None for reference in alive))
            alive.append(weakref.ref(self))

        def fit(self, dataset):
            self.data = dataset
            return super().fit(dataset)

        def __deepcopy__(self, memo):
            twin = copy.copy(self)
            twin.data, twin.state = None, copy.deepcopy(self.state)
            return twin

    result = run_tiny(make=Hoards, test_size=2)
    assert len(result.folds) == 10 == len(most)
    # At most the one of the block before, which may still be on its way out.
    assert max(most) <= 1


def test_models_without_weak_references():
    class Slotted:
        __slots__ = ("mean",)

        def fit(self, dataset):
            self.mean = dataset.y.mean()
            return self

        def predict(self, features):
            return Custom(lambda f: {}).predict(features)

    with pytest.raises(TypeError):
        weakref.ref(Slotted())
    assert len(run_tiny(make=Slotted).folds) == 3
    models = [Slotted(), Slotted()]
    turns = iter([0, 1, 0])
    with pytest.raises(ValueError, match="new instance"):
        run_tiny(make=lambda: models[next(turns)])


def test_signals_must_be_those_of_the_model():
    run = run_tiny(first_test=0)
    skipped, fold = run.folds[0], run.folds[-1]
    about = dict(fold.signal.metadata)
    assert about == {"penalty": 0.0, "rank": 1, "n_obs": 23}

    def with_signal(part, **changes):
        return replace_fields(part, signal=replace_fields(part.signal, **changes))

    with_signal(fold, metadata=about)
    for change in ({"n_obs": 1_000_000}, {"penalty": 1.0}, {"rank": 0}, {"more": 1}):
        with pytest.raises(ValueError, match="metadata"):
            with_signal(fold, metadata=about | change)
    for name in ("ridge", "skipped"):
        with pytest.raises(ValueError, match="must be named ols"):
            with_signal(fold, model_name=name)
    with pytest.raises(ValueError, match="metadata"):
        with_signal(fold, metadata={})
    assert skipped.model is None and skipped.signal.model_name == "skipped"
    with pytest.raises(ValueError, match="skipped"):
        with_signal(skipped, model_name="ols")
    # What a custom model says about itself is its own affair.
    custom = run_tiny(make=lambda: Custom(lambda f: {})).folds[0]
    with_signal(custom, metadata={"n_obs": 5}, model_name="any")


def test_folds_must_follow_each_other_in_time():
    run = run_tiny(make=lambda: Custom(lambda f: {}))
    last = int(run.folds[0].signal.timestamps_ns[-1])

    def second_block_from(time):
        fold = run.folds[1]
        times = np.maximum(fold.signal.timestamps_ns[0] * 0 + time, 0) + np.arange(8)
        moved = replace_fields(fold, signal=replace_fields(fold.signal, timestamps_ns=times))
        return replace_fields(run, folds=(run.folds[0], moved, run.folds[2]))

    second_block_from(last)  # Rows can share a timestamp.
    with pytest.raises(ValueError, match="follow each other in time"):
        second_block_from(last - 1)


# Predictions out of the scale of the training data


def predict_rows(model, data, rows):
    X = np.array(rows, dtype=float).reshape(-1, len(data.feature_names))
    features = data.features.take(slice(0, len(X)))
    return model.predict(replace_fields(features, X=X)).predictions


SIGNS = np.array([-1.0, 1, -1, 1])


@pytest.mark.parametrize("target", [1e-100, 1e-50])
def test_weights_too_small_for_a_float(target):
    data = make_data((SIGNS * 1e-200)[:, None], SIGNS * target)
    model = RidgeModel(penalty=1e308).fit(data)
    # The weight is target / 1e308, and the coefficient that by 1e-200.
    assert model.result.weights.tolist() == [0]
    expected = target * 1e-108
    assert model.result.coefficients[0] / expected == pytest.approx(1, rel=1e-13)
    predictions = predict_rows(model, data, [1.0, -1.0, 1e100, 0.0])
    np.testing.assert_allclose(
        predictions / expected, [1, -1, 1e100, 0], rtol=1e-13, atol=0
    )
    # Next to a column of the usual kind, which must not hide it.
    X = np.column_stack([SIGNS * 1e-200, [1.0, 1, -1, -1]])
    both = RidgeModel(penalty=1e308).fit(make_data(X, SIGNS * target))
    np.testing.assert_allclose(
        predict_rows(both, make_data(X, SIGNS), [1.0, 0.0]) / expected, 1, rtol=1e-13
    )


def test_rank_zero_means_that_there_is_no_relationship():
    data = make_data((SIGNS * 1e-200)[:, None], SIGNS * 1e-100)
    fit = RidgeModel(penalty=1e308).fit(data).result
    assert fit.weights.tolist() == [0] and fit.coefficients[0] > 0
    nothing = {"rank": 0, "singular_values": np.zeros(1)}
    with pytest.raises(ValueError, match="rank is 0"):
        replace_fields(fit, **nothing)
    replace_fields(fit, **nothing, coefficients=np.zeros(1))


@pytest.mark.parametrize("target", [LEAST, 2 * LEAST, -3 * LEAST, 1e-310, 1e-300, 1e-270])
@pytest.mark.parametrize("penalty", [None, 0, 1.0])
def test_targets_among_the_least_numbers(target, penalty):
    data = make_data((SIGNS * 1e-200)[:, None], SIGNS * target)
    if penalty is None:
        models = [OlsModel(), OlsModel(solver="svd")]
    else:
        models = [RidgeModel(penalty=penalty)]
    slope = float(Fraction(target) / Fraction(1e-200) / (1 + Fraction(penalty or 0)))
    for model in models:
        fit = model.fit(data).result
        assert fit.coefficients[0] / slope == pytest.approx(1, rel=1e-13)
        # Far from the training data, where nothing is lost.
        predictions = predict_rows(model, data, [1.0, -1e100])
        np.testing.assert_allclose(predictions / slope, [1, -1e100], rtol=1e-13, atol=0)


def test_tiny_targets_with_an_offset_and_several_columns():
    ordinary = noisy_data(rows=25)
    y = np.round(ordinary.y * 1000)
    one = OlsModel().fit(make_data(ordinary.X, y)).result
    two = OlsModel().fit(make_data(ordinary.X * 1e-200, y * LEAST)).result
    expected = np.ldexp(one.coefficients * 1e200, -1074)
    np.testing.assert_allclose(two.coefficients / expected, 1, rtol=1e-12)
    assert abs(two.level - y.mean() * LEAST) <= LEAST


@pytest.mark.parametrize(
    ("scale", "inputs_"),
    [
        (1e200, [1e-150, -1e-150, 1e200, 1e300]),
        (1e-200, [1e150, -1e150, 1e-200, 1e-300]),
        (1e290, [5e-324, 1e-300]),
        (1e-290, [1e300, -1e300]),
    ],
)
@pytest.mark.parametrize("solver", ["qr", "svd"])
def test_inputs_far_from_the_training_data(scale, inputs_, solver):
    data = make_data((SIGNS * scale)[:, None], SIGNS * scale)
    model = OlsModel(solver=solver).fit(data)
    predictions = predict_rows(model, data, inputs_)
    np.testing.assert_allclose(
        predictions / np.array(inputs_), 1, rtol=1e-14, atol=0
    )


def test_a_coefficient_too_small_for_a_float_far_from_the_training_data():
    # The coefficient is 1e-350: 0 as a float, and only the weight is left.
    data = make_data((SIGNS * 1e200)[:, None], SIGNS * 1e-150)
    model = OlsModel().fit(data)
    assert model.result.coefficients.tolist() == [0]
    predictions = predict_rows(model, data, [1e300, -1e100, 1e30])
    np.testing.assert_allclose(
        predictions / [1e-50, -1e-250, 1e-320], 1, rtol=1e-3, atol=0
    )
    np.testing.assert_allclose(predictions[:2] / [1e-50, -1e-250], 1, rtol=1e-13)


def test_differences_beyond_a_float():
    # x - centre overflows, though not its product with the coefficient.
    data = make_data((1e307 + SIGNS * 1e306)[:, None], SIGNS)
    model = OlsModel().fit(data)
    low = predict_rows(model, data, [-1.79e308])[0]
    assert low == pytest.approx(-189, rel=1e-13)


# The parameters of a fit


def one_column_fit(**changes):
    fit = OlsModel().fit(noisy_data(columns=1)).result
    plain = {"level": 0.0, "intercept": 0.0, "centres": np.zeros(1)}
    arrays = {name: np.array([value]) for name, value in changes.items()}
    return replace_fields(fit, **(plain | arrays))


@pytest.mark.parametrize(
    ("weights", "scales", "coefficients", "fine"),
    [
        (0.0, 1e-310, 42.0, False),
        (1e300, 1e-100, 0.0, False),
        (1e300, 1e-100, 1e308, False),
        (0.0, 1.0, 1e-300, False),
        (1e-300, 1.0, 0.0, False),
        (1.0, 1.0, -1.0, False),
        (0.0, 1e200, 0.0, True),
        # One of them vanished: 1e-408 and 1e-350 are 0 as floats.
        (0.0, 1e-200, 1e-208, True),
        (0.0, 1e-200, 1e-120, False),
        (1e-150, 1e200, 0.0, True),
        (1e-120, 1e200, 0.0, False),
        # One of them has lost most of its digits.
        (5e-324, 1e-200, 4e-124, True),
        (5e-324, 1e-200, 4e-123, False),
        (4e-124, 1e200, 5e-324, True),
        (4e-123, 1e200, 5e-324, False),
        # All digits: rounding explains a few eps.
        (3.0, 7.0, 3 / 7, True),
        (3.0, 7.0, math.nextafter(3 / 7, 1), True),
        (3.0, 7.0, 3 / 7 * (1 + 1e-12), False),
        (3e-200, 7e90, 3 / 7 * 1e-290, True),
        (3e-200, 7e90, 3 / 7 * 1e-290 * (1 + 1e-12), False),
    ],
)
def test_coefficients_must_be_those_of_the_weights(weights, scales, coefficients, fine):
    values = {"weights": weights, "scales": scales, "coefficients": coefficients}
    if fine:
        one_column_fit(**values)
    else:
        with pytest.raises(ValueError, match="weights / scales"):
            one_column_fit(**values)


def test_the_intercept_must_be_that_of_the_level():
    fit = OlsModel().fit(noisy_data()).result
    size = abs(fit.level) + float(np.abs(fit.coefficients * fit.centres).sum())
    for change, fine in ((1e-15, True), (1e-11, False), (1e-3, False)):
        for name in ("intercept", "level"):
            moved = {name: getattr(fit, name) + change * size}
            if fine:
                replace_fields(fit, **moved)
            else:
                with pytest.raises(ValueError, match="intercept must be"):
                    replace_fields(fit, **moved)
    # The products of these overflow, and so would the sum of their sizes.
    one = {"weights": np.ones(1), "scales": np.ones(1), "coefficients": np.ones(1)}
    base = OlsModel().fit(noisy_data(columns=1)).result
    big = {"centres": np.array([1.5e308]), "level": 1.5e308}
    replace_fields(base, **one, **big, intercept=0.0)
    with pytest.raises(ValueError, match="intercept must be"):
        replace_fields(base, **one, **big, intercept=1e300)
    steep = {name: 10 * value for name, value in one.items() if name != "scales"}
    with pytest.raises(ValueError, match="finite"):
        replace_fields(base, **one | steep, **big, intercept=0.0)


def test_fits_at_any_scale_are_consistent():
    rng = np.random.default_rng(0)
    fitted = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(400):
            powers = rng.uniform(-290, 290, 4)
            X = rng.normal(size=(9, 2)) * 10 ** powers[:2]
            data = make_data(X, rng.normal(size=9) * 10 ** powers[2])
            model = RidgeModel(penalty=10 ** abs(powers[3]))
            try:
                fit = model.fit(data).result
            except ValueError as error:
                assert "too large" in str(error)
                continue
            fitted += 1
            _, exact = exact_parameters(data.X, data.y, fit.penalty)
            for column, slope in enumerate(exact):
                # Where the product with this input is an ordinary number.
                size = math.log10(abs(slope.numerator)) - math.log10(slope.denominator)
                x = 10.0 ** min(max(-size, -300), 300)
                if max(abs(fit.weights[column]), abs(fit.coefficients[column])) < 2.3e-308:
                    continue  # Neither form has all digits, which is documented.
                row = np.zeros(2)
                row[column] = x
                at_zero = float(predict_rows(model, data, [0.0, 0.0])[0])
                change = float(predict_rows(model, data, row)[0]) - at_zero
                expected = float(slope * Fraction(x))
                assert abs(change - expected) <= 1e-9 * (abs(expected) + abs(at_zero))
    assert fitted > 200


def test_the_scale_of_the_least_numbers():
    # The standard deviation, a third of the least number, is 0 as a float.
    x = np.zeros(9)
    x[4] = 5e-324
    fit = OlsModel().fit(make_data(x[:, None], x * 1e20)).result
    assert fit.scales.tolist() == [5e-324] and fit.rank == 1
    assert fit.weights[0] > 0 and fit.coefficients[0] > 1e19


def test_the_mean_of_the_target_is_exact():
    # Without the second centring, the level is off in its last digit now and then.
    rng = np.random.default_rng(0)
    for _ in range(200):
        rows = int(rng.integers(5, 60))
        y = 1e13 + rng.normal(size=rows)
        fit = OlsModel().fit(make_data(np.ones((rows, 1)), y)).result
        assert fit.level == float(sum(Fraction(v) for v in y.tolist()) / rows)


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_the_noise_of_opposite_directions_does_not_cancel(make):
    """The sign of a singular vector is arbitrary, and its parts have both signs."""
    for seed in range(60):
        x, noise = np.random.default_rng(seed).normal(size=(2, 200))
        for X in ([x, x + 1e6], [-x, 1e6 - x], [x, 1e6 - x]):
            data = make_data(np.column_stack(X), x + noise)
            assert make().fit(data).result.rank == 1, seed


# Equal columns


def first_equal(X):
    """The definition: the first column with the same values, pair by pair."""
    columns = range(X.shape[1])
    return [next(j for j in columns if (X[:, j] == X[:, i]).all()) for i in columns]


@pytest.mark.parametrize("block", [1, 100, linear._BLOCK])
def test_equal_columns_are_found_among_similar_ones(monkeypatch, block):
    monkeypatch.setattr(linear, "_BLOCK", block)
    rng = np.random.default_rng(0)
    for rows in (1, 63, 64, 65, 700):
        # Minimum, maximum and first value are the same for nearly all.
        X = rng.integers(0, 2, size=(rows, 30)).astype(float)
        X[0] = 0
        X[:, 7], X[:, 20], X[:, 29] = X[:, 3], X[:, 3], X[:, 11]
        X[:, 25] = X[:, 3]
        X[-1, 25] = 5  # Differs in the very last row.
        X[:, 8] = np.where(X[:, 3] == 0, -0.0, X[:, 3])  # Equal, but not in bits.
        found = np.zeros(30, dtype=np.intp)
        linear._split_unequal(found, X)
        assert found.tolist() == first_equal(X)


def test_ties_across_a_power_of_two():
    below = math.nextafter(1.0, 0)
    errors = {0.0: math.frexp(below)[::-1], 1.0: math.frexp(1.0)[::-1]}
    assert errors[0.0][0] + 1 == errors[1.0][0]
    assert linear._best_penalty(errors) == 1
    assert linear._best_penalty(errors | {1.0: math.frexp(1 + 1e-11)[::-1]}) == 0


def test_equal_columns_do_not_need_all_pairs(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(20_000, 60)).astype(float)
    X[0], X[:, 59] = 0, X[:, 0]
    read = []

    class Counted(np.ndarray):
        def __getitem__(self, key):
            part = super().__getitem__(key)
            if isinstance(key, tuple):
                read.append(part.size)
            return part

    found = np.zeros(60, dtype=np.intp)
    linear._split_unequal(found, X.view(Counted))
    assert found.tolist() == [*range(59), 0]
    # One pass over the pair, and little more than the first rows of the others.
    assert sum(read) < 2 * 20_000 + 60 * 1_000


# Errors too small or too large for a float


def far_off(x, y, tail=4):
    """Rows that follow y = x, and a validation tail with one far from that line."""
    x = np.r_[np.tile([-1.0, 1], 2), np.zeros(20), x, np.zeros(tail - 1)]
    target = x.copy()
    target[24] = y
    return make_data(x[:, None], target, horizon=20)


def test_validation_errors_whose_terms_are_too_large():
    # The one difference is 2e308, but the root of the mean of 4 squares is 1e308.
    for x in (1e308, -1e308):
        selection = select_penalty(far_off(x, -x), (0.0,), validation_size=4)
        assert selection.errors[0.0] == pytest.approx(1e308, rel=1e-13)
    # The penalty 1 halves the prediction, and so has the smaller error.
    selection = select_penalty(far_off(1e308, -1e308), (0.0, 1.0), validation_size=4)
    assert selection.penalty == 1
    assert selection.errors[1.0] == pytest.approx(0.75e308, rel=1e-13)
    # Here the root is out of range as well.
    with pytest.raises(ValueError, match="penalty 0.0 is not finite"):
        select_penalty(far_off(1e308, -1e308, tail=1), (0.0,), validation_size=1)


@pytest.mark.parametrize("grid", [(0, 10), (10, 0)])
def test_no_error_has_no_precedence_over_rounding(grid):
    x = np.array([-1.0, 1, 0, LEAST, 0, 0, 0, 0, 0])
    selection = select_penalty(make_data(x[:, None], x), grid, validation_size=6)
    # The other error is 5e-324 / sqrt(6), less than half of the least number. It is
    # positive, but far below what rounding can do to targets of 1.
    assert selection.penalty == 10 and dict(selection.errors) == {0: 0, 10: LEAST}
    assert pickle.loads(pickle.dumps(selection)) == selection
    with pytest.raises(ValueError, match="smallest error"):
        replace_fields(selection, penalty=0)
    # Without a floor, only 0 ties with 0.
    replace_fields(selection, penalty=0, noise_floor=0)
    with pytest.raises(ValueError, match="smallest error"):
        replace_fields(selection, noise_floor=0)


def test_choices_among_the_least_numbers():
    """Compares with exact errors, given the predictions."""
    rng, grid, rounded = np.random.default_rng(0), (0.0, 0.01, 0.1, 1.0, 10.0), 0
    for _ in range(300):
        x = np.concatenate([[-1.0, 1, 1, -1, 0], rng.integers(-3, 4, 9) / 2])
        unit = LEAST * 2.0 ** rng.integers(0, 12)
        y = np.concatenate([x[:4], [0], np.round(3 * x[5:])]) * unit
        data = make_data(x[:, None], y)
        selection = select_penalty(data, grid, validation_size=9)
        part, tail = data.take(slice(0, 4)), data.take(slice(5, None))
        squares = {}
        for penalty in grid:
            model = RidgeModel(penalty=penalty).fit(part)
            predictions = model.predict(tail.features).predictions.tolist()
            pairs = zip(tail.y.tolist(), predictions)
            squares[penalty] = sum((Fraction(a) - Fraction(b)) ** 2 for a, b in pairs)
            assert (selection.errors[penalty] == 0) == (squares[penalty] == 0)
        limit = min(squares.values()) * (1 + Fraction(1, 10**12))
        assert selection.penalty == max(p for p, e in squares.items() if e <= limit)
        rounded += len(set(selection.errors.values())) < len(set(squares.values()))
    assert rounded, "some different errors should be reported as equal"


@pytest.mark.parametrize(
    ("errors", "possible"),
    [
        ({0.0: 0.0, 1.0: LEAST}, {0.0}),
        ({0.0: LEAST, 1.0: LEAST}, {0.0, 1.0}),
        ({0.0: LEAST, 1.0: 10 * LEAST}, {0.0}),
        ({0.0: 10 * LEAST, 1.0: LEAST}, {1.0}),
        ({0.0: 1e-310, 1.0: 1.1e-310}, {0.0}),
        ({0.0: 2e-308, 1.0: 2e-308}, {1.0}),
        ({0.0: 1e-300, 1.0: 1e-300}, {1.0}),
        ({0.0: LEAST, 1.0: 1e300}, {0.0}),
    ],
)
def test_reported_errors_must_allow_the_choice(errors, possible):
    for penalty in errors:
        if penalty in possible:
            PenaltySelection(penalty=penalty, errors=errors)
        else:
            with pytest.raises(ValueError, match="smallest error"):
                PenaltySelection(penalty=penalty, errors=errors)


# Expanding windows: the experimental incremental fits, against those from scratch


def disturbed_inputs(kind, rng, rows):
    """Data with one difficulty each; the target depends on all columns."""
    X = rng.normal(size=(rows, 5))
    late = np.arange(rows) >= rows // 2
    if kind == "scaled":
        X *= 10.0 ** rng.uniform(-8, 8, 5)
    elif kind == "correlated":
        rotation = np.linalg.qr(rng.normal(size=(5, 5)))[0]
        X = X * np.logspace(0, -3, 5) @ rotation.T
    elif kind == "offsets":
        X = np.round(X * 1000) + np.array([1e12, -1e12, 1e6, 0, 1e9])
    elif kind == "collinear":
        X[:, 4] = 2 * X[:, 0] - 0.3 * X[:, 1] + 7
    elif kind == "collinear offset":
        X[:, 4] = X[:, 0] + 1e6
    elif kind == "equal":
        X[:, 3] = X[:, 1]
    elif kind == "equal at first":
        X[:, 3] = np.where(late, X[:, 3], X[:, 1])
    elif kind == "constant":
        X[:, 2] = 0.1
    elif kind == "constant at first":
        X[~late, 2] = 0.1
    elif kind == "extreme":
        X *= np.array([1e200, 1e-200, 1, 1e100, 1e-100])
    elif kind == "random walk":
        X = np.cumsum(X, axis=0)
    elif kind == "discrete":
        X = rng.integers(0, 2, size=(rows, 5)).astype(float)
    Z = X - X.mean(axis=0)
    size = np.abs(Z).max(axis=0)
    Z = np.divide(Z, size, out=np.zeros_like(Z), where=size > 0)
    return X, Z @ rng.normal(size=5) + 0.3 * rng.normal(size=rows) + rng.normal()


KINDS = (
    "plain", "scaled", "correlated", "offsets", "collinear", "collinear offset",
    "equal", "equal at first", "constant", "constant at first", "extreme",
    "random walk", "discrete",
)  # fmt: skip


def assert_close_fits(one, other, features, rtol=1e-10):
    """Two models agree up to rounding, relative to their largest numbers."""
    a, b = one.result, other.result
    assert (a.rank, a.penalty, a.n_obs) == (b.rank, b.penalty, b.n_obs)
    assert a.feature_names == b.feature_names and a.spec == b.spec
    for x, y in (
        (a.weights, b.weights),
        (a.coefficients * b.scales, b.weights),
        (a.singular_values, b.singular_values),
        (one.predict(features).predictions, other.predict(features).predictions),
    ):
        np.testing.assert_allclose(x, y, rtol=0, atol=rtol * np.abs(y).max())
    np.testing.assert_allclose(a.scales, b.scales, rtol=rtol)
    assert (np.abs(a.centres - b.centres) <= 1e-13 * (np.abs(b.centres) + b.scales)).all()
    # Exact statements stay exact.
    np.testing.assert_array_equal(a.coefficients == 0, b.coefficients == 0)
    np.testing.assert_array_equal(a.singular_values == 0, b.singular_values == 0)


EXPANDING = ALL_MODELS | {
    "selected": lambda: SelectedRidgeModel(penalties=GRID, validation_size=20, embargo=2)
}


@pytest.mark.parametrize("kind", KINDS)
def test_incremental_fits_are_those_from_scratch(kind):
    for seed in range(8):
        rng = np.random.default_rng(seed)
        rows = int(rng.integers(120, 300))
        data = make_data(*disturbed_inputs(kind, rng, rows))
        stops = np.unique([*rng.integers(35, rows, 5), rows]).tolist()
        for make in EXPANDING.values():
            fits = linear.ExpandingFits(data)
            for stop in stops:
                part, model = data.take(slice(0, stop)), make()
                fits.fit(model, stop)
                assert_close_fits(model, make().fit(part), part.features)
                assert fits.target_mean(stop) == pytest.approx(part.y.mean(), abs=1e-14)
            # A dropped direction next to a large offset is not certain enough.
            assert fits.rereads == 0 or kind == "collinear offset"


@pytest.mark.parametrize("block", [1, 3, 50])
def test_incremental_fits_in_small_blocks(monkeypatch, block):
    monkeypatch.setattr(linear, "_BLOCK", block)
    data = noisy_data(rows=90)
    fits = linear.ExpandingFits(data)
    for stop in (5, 6, 7, 30, 30, 90):
        model = OlsModel()
        fits.fit(model, stop)
        part = data.take(slice(0, stop))
        assert_close_fits(model, OlsModel().fit(part), part.features)
    assert fits.rereads == 0
    with pytest.raises(ValueError, match="training rows"):
        linear.ExpandingFits(data).fit(OlsModel(), 4)


def test_incremental_ridge_matches_the_exact_solution():
    data = noisy_data(rows=25, scales=SCALES[1])
    fits = linear.ExpandingFits(data)
    for stop in (9, 16, 25):
        for penalty in (0, 0.01, 1e6):
            model = RidgeModel(penalty=penalty)
            fits.fit(model, stop)
            intercept, slopes = exact_solution(data.X[:stop], data.y[:stop], penalty)
            np.testing.assert_allclose(model.result.coefficients, slopes, rtol=1e-11)
            assert model.result.intercept == pytest.approx(intercept, rel=1e-11)


def test_when_all_rows_are_read_again():
    rng = np.random.default_rng(0)
    plain, noise = rng.normal(size=(2, 200))

    def reread(X, make=OlsModel, y=plain + noise, stops=(100, 200)):
        data = make_data(np.column_stack(X), y)
        fits = linear.ExpandingFits(data)
        for stop in stops:
            model, part = make(), data.take(slice(0, stop))
            before = fits.rereads
            fits.fit(model, stop)
            if fits.rereads > before:
                # Then it is the very same computation.
                assert_same_bits(model.result, make().fit(part).result)
        return fits.rereads

    other = rng.normal(size=200)
    assert reread([plain, other]) == 0
    # Out of range, in a column or in the target.
    for scale in (1e280, 1e-280):
        assert reread([plain * scale, other]) == 2
        assert reread([plain, other], y=(plain + noise) * scale) == 2
    # A column that is only small at first, and one that becomes too large.
    late = np.arange(200) >= 100
    assert reread([np.where(late, plain, plain * 1e-280), other]) == 1
    assert reread([np.where(late, plain * 1e280, plain), other]) == 1
    # The rounding of the solver would decide, but not with the default cutoff.
    ramp = [plain, other, plain + other]
    assert reread(ramp, lambda: OlsModel(rcond=0)) == 2 and reread(ramp) == 0
    # A direction that counts, but hardly varies.
    assert reread([plain, plain + 1e-7 * other]) == 2
    assert reread([plain, plain + 1e-5 * other]) == 0
    # Fewer rows than before.
    assert reread([plain, other], stops=(200, 100, 200)) == 1


def test_the_cutoff_may_be_at_a_singular_value():
    """Rounding decides then, so such fits have to be those from scratch."""
    for seed in range(60):
        data = noisy_data(columns=3, seed=seed)
        values = OlsModel().fit(data).result.singular_values
        for value in values[1:]:
            rcond = float(value / values[0])
            fits, model = linear.ExpandingFits(data), OlsModel(rcond=rcond)
            for stop in (30, 60):
                fits.fit(model, stop)
            assert_same_bits(model.result, OlsModel(rcond=rcond).fit(data).result)
            assert fits.rereads == 1


def test_the_running_mean_stays_within_the_targets():
    data = noisy_data()
    fits = linear.ExpandingFits(data)
    fits.fit(OlsModel(), 60)
    for change, limit in ((1e3, data.y.max()), (-1e3, data.y.min())):
        fits._whole._mean[-1] += change
        assert fits.target_mean(60) == limit
        fits._whole._mean[-1] -= change


def test_every_row_is_reduced_once(monkeypatch):
    added, reread = [], []
    whole = linear._decompose
    monkeypatch.setattr(linear, "_decompose", lambda *a: (reread.append(a), whole(*a))[1])
    add = linear._RunningTriangle._add
    monkeypatch.setattr(
        linear._RunningTriangle, "_add", lambda s, X, y: (added.append(len(X)), add(s, X, y))
    )
    source = tiny_inputs(rows=600, columns=3)
    result = run_tiny(source, incremental=True, test_size=10, first_test=50)
    assert len(result.folds) == 55 and sum(added) == result.folds[-1].n_train
    added.clear()
    make = lambda: SelectedRidgeModel(penalties=GRID, validation_size=15, embargo=2)  # noqa: E731
    result = run_tiny(source, make, incremental=True, test_size=10, first_test=50)
    # Once for the fits, and once for the selections without tail and embargo.
    last = result.folds[-1].n_train
    assert sum(added) == last + last - 15 - 2 - 1
    assert not reread, "no fit should have gone through the past again"
    run_tiny(source, test_size=10, first_test=50)
    assert len(reread) == 55, "fits from scratch are counted"


def compare_runs(one, other):
    for ours, theirs in zip(one.folds, other.folds, strict=True):
        assert ours.n_train == theirs.n_train
        a, b = ours.signal, theirs.signal
        assert a.model_name == b.model_name and a.metadata == b.metadata
        np.testing.assert_array_equal(a.source_indices, b.source_indices)
        assert (ours.model is None) == (theirs.model is None)
        if ours.model is None:
            assert np.isnan(a.predictions).all() and np.isnan(b.predictions).all()
            continue
        assert ours.train_mean == pytest.approx(theirs.train_mean, rel=1e-12, abs=1e-14)
        size = np.abs(b.predictions).max()
        np.testing.assert_allclose(a.predictions, b.predictions, rtol=0, atol=1e-10 * size)
        np.testing.assert_allclose(
            ours.model.result.weights,
            theirs.model.result.weights,
            rtol=0,
            atol=1e-10 * np.abs(theirs.model.result.weights).max(),
        )


@pytest.mark.parametrize("name", list(EXPANDING))
@pytest.mark.parametrize("changes", [{}, {"embargo": 9}, {"min_train_size": 150}])
def test_runs_are_the_same_with_and_without_incremental_fits(table, name, changes):
    schedule = CausalSchedule(**(SCHEDULE | {"test_size": 23} | changes))
    one, other = (
        run_walk_forward(EXPANDING[name], *inputs(table), schedule, incremental=choice)
        for choice in (True, False)
    )
    compare_runs(one, other)
    assert any(fold.model is None for fold in one.folds) == ("min_train_size" in changes)


def test_different_models_can_share_a_run():
    source = tiny_inputs(rows=120, columns=3)
    makes = [
        OlsModel,
        lambda: EXPANDING["selected"](),
        Average,
        lambda: RidgeModel(penalty=0.1),
        lambda: SelectedRidgeModel(penalties=GRID, validation_size=30),
        lambda: SelectedRidgeModel(penalties=GRID, validation_size=10),
    ]

    def run(incremental):
        turns = itertools.cycle(makes)
        return run_walk_forward(
            lambda: next(turns)(),
            *source,
            CausalSchedule(first_test=50, test_size=10, min_train_size=20),
            incremental=incremental,
        )

    one, other = run(True), run(False)
    kinds = [type(fold.model) for fold in one.folds]
    assert kinds[:3] == [OlsModel, SelectedRidgeModel, Average]
    for ours, theirs in zip(one.folds, other.folds, strict=True):
        np.testing.assert_allclose(
            ours.signal.predictions, theirs.signal.predictions, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("incremental", [False, True], ids=["from scratch", "incremental"])
@pytest.mark.parametrize("name", ["qr", "ridge", "selected"])
def test_the_future_does_not_change_built_in_fits(split_tables, name, incremental):
    one, other, common = split_tables
    schedule = CausalSchedule(**(SCHEDULE | {"test_size": 37}))
    runs = [
        run_walk_forward(EXPANDING[name], *inputs(t), schedule, incremental=incremental)
        for t in (one, other)
    ]
    compared = 0
    for old, new in zip(*(run.folds for run in runs)):
        if min(old.signal.source_indices[0], new.signal.source_indices[0]) >= common:
            break
        compared += 1
        assert_same_bits(old.model.result, new.model.result)
        assert old.train_mean == new.train_mean and old.n_train == new.n_train
    assert compared > 3


def test_later_rows_are_not_read_by_incremental_fits():
    data = noisy_data(rows=200)
    X, y = data.X.copy(), data.y.copy()
    X[120:], y[120:] = 1e6 * X[120:] + 3, -1e9
    fits = [linear.ExpandingFits(part) for part in (data, replace_fields(data, X=X, y=y))]
    for stop in (60, 90, 120):
        for make in EXPANDING.values():
            one, other = make(), make()
            fits[0].fit(one, stop)
            fits[1].fit(other, stop)
            assert_same_bits(one.result, other.result)


def test_who_gets_incremental_fits(monkeypatch):
    fitted = []
    fit = linear.ExpandingFits.fit
    monkeypatch.setattr(
        linear.ExpandingFits, "fit", lambda s, m, n: (fitted.append(type(m)), fit(s, m, n))
    )
    source, schedule = tiny_inputs(), {"first_test": 10, "test_size": 8, "min_train_size": 5}
    run_tiny(incremental=True)
    assert fitted == [OlsModel] * 3
    fitted.clear()
    run_tiny(incremental=True, mode="rolling")
    run_tiny(incremental=True, make=Average)
    run_tiny(incremental=True, make=recorded())
    run_walk_forward(OlsModel, *source, CausalSchedule(**schedule), incremental=False)
    # Not by default either.
    run_walk_forward(OlsModel, *source, CausalSchedule(**schedule))
    assert not fitted
    assert inspect.signature(run_walk_forward).parameters["incremental"].default is False
    for wrong in (None, 1, "yes"):
        with pytest.raises(ValueError, match="incremental"):
            run_walk_forward(
                OlsModel, *source, CausalSchedule(**schedule), incremental=wrong
            )


# Degenerate data (RFC 0003 section 1.9), on which the rules of RFC 0004 make both paths
# agree: nothing but rounding used to decide the rank or the penalty there


def repeated_singular_values():
    """Two pairs of equal singular values, the smaller one at the default cutoff."""
    numbers = np.random.default_rng(0).permutation(128)
    # Orthogonal columns of -1 and 1: the Walsh functions 1, 2, 4 and 8.
    a, b, c, e = (1.0 - 2 * (numbers >> bit & 1) for bit in range(4))
    X = np.column_stack([1e12 + a, 1e12 + a + b / 4096, c, c + e / 4096])
    y = b + e
    schedule = {"first_test": 77, "test_size": 71, "min_train_size": 10}
    return np.r_[X, X[:21]], np.r_[y, y[:21]], 20, OlsModel, schedule


def tail_at_the_mean():
    """The tail is at the means of the rows before it, so all penalties predict it
    equally well, and rounding decides."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=128)
    y = x + rng.normal(size=128)
    x[-10:], y[-10:] = x[:98].mean(), y[:98].mean()
    x, y = np.r_[x, np.ones(21)], np.r_[y, np.ones(21)]
    make = lambda: SelectedRidgeModel(penalties=(0, 100), validation_size=10)  # noqa: E731
    schedule = {"first_test": 80, "test_size": 68, "min_train_size": 10}
    return x[:, None], y, 20, make, schedule


def tail_of_zeros():
    """The same with a mean of 0 and no noise."""
    x = np.random.default_rng(1).normal(size=50)
    x = np.r_[x, -x, 0.0, np.zeros(10), 1.0, 2.0]
    make = lambda: SelectedRidgeModel(penalties=(0, 1), validation_size=10)  # noqa: E731
    schedule = {"first_test": 61, "test_size": 51, "min_train_size": 20}
    return x[:, None], x, 1, make, schedule


DEGENERATE = {
    "repeated singular values": (repeated_singular_values, 128),
    "tail at the mean": (tail_at_the_mean, 128),
    "tail of zeros": (tail_of_zeros, 111),
}


def last_fold_and_reference(case, incremental):
    X, y, horizon, make, schedule = case()
    data = make_data(X, y, horizon=horizon, sample_interval_ns=10)
    fold = run_walk_forward(
        make, data.features, data, CausalSchedule(**schedule), incremental=incremental
    ).folds[-1]
    return fold, make().fit(data.take(slice(0, fold.n_train))), data


@pytest.mark.parametrize("name", list(DEGENERATE))
def test_the_default_equals_a_fit_of_its_own_even_there(name):
    case, rows = DEGENERATE[name]
    fold, reference, _ = last_fold_and_reference(case, incremental=False)
    assert_same_bits(fold.model.result, reference.result)
    assert fold.n_train == rows


def assert_same_as_from_scratch(name):
    fold, reference, data = last_fold_and_reference(DEGENERATE[name][0], incremental=True)
    ours, theirs = fold.model.result, reference.result
    assert (ours.rank, ours.penalty) == (theirs.rank, theirs.penalty)
    rows = data.features.take(fold.signal.source_indices)
    expected = reference.predict(rows).predictions
    np.testing.assert_allclose(fold.signal.predictions, expected, rtol=1e-9, atol=0)
    return ours


def watch(monkeypatch):
    """Two lists that fill up: the selections, each with whether it was ambiguous, and
    the numbers of rows of the decompositions that read all of them."""
    selections, read = [], []
    select, decompose = linear._select, linear._decompose

    def note_selection(*args):
        selection, decomposition = select(*args)
        selections.append((selection, decomposition.ambiguous_penalty))
        return selection, decomposition

    def note_rows(dataset, rcond, rows):
        read.append(rows)
        return decompose(dataset, rcond, rows)

    monkeypatch.setattr(linear, "_select", note_selection)
    monkeypatch.setattr(linear, "_decompose", note_rows)
    return selections, read


def test_repeated_singular_values_have_one_rank_on_both_paths():
    assert assert_same_as_from_scratch("repeated singular values").rank == 3


@pytest.mark.parametrize(
    ("name", "penalty"), [("tail at the mean", 100), ("tail of zeros", 1)]
)
def test_penalties_at_the_noise_floor_are_the_same_on_both_paths(
    monkeypatch, name, penalty
):
    assert assert_same_as_from_scratch(name).penalty == penalty
    selections, read = watch(monkeypatch)
    X, y, horizon, make, schedule = DEGENERATE[name][0]()
    data = make_data(X, y, horizon=horizon, sample_interval_ns=10)
    for incremental in (True, False):
        selections.clear(), read.clear()
        run = run_walk_forward(
            make,
            data.features,
            data,
            CausalSchedule(**schedule),
            incremental=incremental,
        )
        assert run.folds[-1].model.result.penalty == penalty
        selection, ambiguous = selections[-1]
        assert selection.penalty == penalty and ambiguous is False
        assert max(selection.errors.values()) <= selection.noise_floor
        # From scratch, every fold reads its rows for the selection and for the fit.
        assert len(read) == (0 if incremental else 2 * len(selections))


# The benchmark


@pytest.fixture(scope="module")
def benchmark():
    path = Path(__file__).parents[1] / "benchmarks/walk_forward_scaling.py"
    spec = importlib.util.spec_from_file_location("walk_forward_scaling", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_benchmark_runs(benchmark, capsys):
    benchmark.main(["--rows", "1000", "--block", "100", "--features", "2"])
    lines = capsys.readouterr().out.splitlines()
    assert "payload MB" in lines[1] and "peak MB" in lines[1]
    assert len(lines) == 2 + 2 * 3 * 3


@pytest.mark.parametrize(
    "arguments",
    [
        ["--rows", "40000"],
        ["--rows", "0"],
        ["--features", "0"],
        ["--block", "0"],
        ["--block", "100", "--features", "9"],
    ],
)
def test_the_benchmark_refuses_what_it_cannot_run(benchmark, arguments, capsys):
    with pytest.raises(SystemExit):
        benchmark.parse_options(arguments)
    assert "must be at least" in capsys.readouterr().err


def test_the_payload_counts_fitted_blocks_only(benchmark):
    result = run_tiny(first_test=0, min_train_size=10)
    assert [fold.n_train for fold in result.folds] == [0, 7, 15, 23]
    assert benchmark.payload(result, False, 1) == (15 + 23) * (8 + 40)
    assert benchmark.payload(result, True, 2) == 2 * 23 * 16


# Documentation


def test_the_example_of_the_rfc_runs(tmp_path, monkeypatch, capsys):
    rfc = Path(__file__).parents[1] / "docs/rfcs/0003-phase3-research-layer.md"
    section = rfc.read_text(encoding="utf-8").split("### 1.8 Example (Checkpoint 2)")[1]
    match = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    monkeypatch.chdir(tmp_path)
    exec(compile(match[1], "example", "exec"), {})
    assert len(capsys.readouterr().out.splitlines()) >= 3
