"""The rule for the rank of RFC 0004, and the solution within what it retains."""

import dataclasses
import functools
import itertools
import math
import pickle
import tracemalloc
from fractions import Fraction

import numpy as np
import pytest

import test_phase3_alpha as alpha_tests
from lob_engine._validation import build_trusted, freeze
from lob_engine.alpha import (
    OlsModel,
    RidgeModel,
    SelectedRidgeModel,
    linear,
    run_walk_forward,
    select_penalty,
)
from test_phase3_alpha import make_data
from test_rfc0004_fixtures import SOLUTIONS, make_oracles

EPS = 2.0**-52
LEAST = math.ulp(0.0)
PATHS = ("from scratch", "incremental")
LAYER_2 = pytest.mark.xfail(
    strict=False,
    # Anything else is a defect of its own.
    raises=AssertionError,
    reason="RFC 0004 Done 2: incremental agreement under accumulated rounding is Layer 2",
)


def fit_on(path, make, data, rows, stops=()):
    """A model fitted to the first rows, and how often the last fit read all rows
    again. The incremental path fits models to fewer rows before."""
    model = make()
    if path == "from scratch":
        return model.fit(data.take(slice(0, rows))), 0
    fits = linear.ExpandingFits(data)
    for stop in stops:
        fits.fit(make(), stop)
    before = fits.rereads
    fits.fit(model, rows)
    return model, fits.rereads - before


def decompose(data, rcond=None):
    return linear._decompose(data, rcond, len(data))


def as_given(data, rcond=None):
    """From scratch, but with the rows in the order they have."""
    return linear._decompose(data, rcond, len(data), _canonical=False)


def independent_condition(X, y, combinations):
    """Ratio of the largest to the smallest singular value of the standardized columns,
    without the given combinations of raw ones. Nothing of it is from the package."""
    data = make_oracles.Standardized(X, y)
    dropped = [data.direction("raw", vector) for vector in combinations]
    basis = make_oracles.orthogonal_complement(dropped, X.shape[1])
    values = make_oracles.singular_values(
        [make_oracles.times(data.Z, vector) for vector in basis]
    )
    return values[0] / values[-1]


def assert_within_table(model, features, kappa, weights, predictions, target):
    """The tolerances of RFC 0004, appendix C, as they are."""
    allowed = make_oracles.tolerance(kappa, weights, predictions, target.tolist())
    np.testing.assert_allclose(model.result.weights, weights, **allowed["weights"])
    ours = model.predict(features).predictions
    np.testing.assert_allclose(ours, predictions, **allowed["predictions"])


# Repeated singular values


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", list(make_oracles.HIGH_2))
def test_the_rank_does_not_depend_on_the_order_of_the_rows(name, path):
    """From scratch, the rows are reduced in the orders given. Their canonical order
    would make a single case of all of these, whatever the rule for the rank."""
    X, y = make_oracles.high_2(**make_oracles.HIGH_2[name])
    exact = make_oracles.Standardized(X, y)
    dropped = [exact.direction("raw", (1, -1, 0, 0))]
    weights = exact.solve(make_oracles.orthogonal_complement(dropped, 4), 0)
    predictions = np.array(exact.predict(weights, X))
    # Without the direction that is dropped: the pair with the offset has the same
    # differences, but for its rounding errors.
    kappa = independent_condition(X, y, [(1, -1, 0, 0)])
    # Of the clean pair: columns c and c + e / 4096 differ by little.
    assert kappa == pytest.approx(2 * 4096, rel=1e-3)
    spread, triangles = 0.0, set()
    for seed in range(200):
        order = np.random.default_rng(seed).permutation(128)
        data = make_data(X[order], y[order])
        if path == "from scratch":
            fitted, model, rereads = as_given(data), OlsModel(), 0
            triangles.add(fitted._R.tobytes())
            model._result = fitted.least_squares()
        else:
            model, rereads = fit_on(path, OlsModel, data, 128, stops=(57, 100))
        # The condition number is too large to be certain of the dropped direction.
        assert model.result.rank == 3 and rereads == (path == "incremental")
        assert_within_table(model, data.features, kappa, weights, predictions[order], y)
        spread = max(spread, np.abs(model.result.weights - weights).max())
    # Far less than the table allows for such a condition number.
    assert spread <= 1e-9 * np.abs(weights).max()
    assert path == "incremental" or len(triangles) > 100, "the orders should matter"


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("name", list(make_oracles.HIGH_2))
def test_the_rank_of_repeated_singular_values_in_a_run(name, incremental):
    X, y = make_oracles.high_2(**make_oracles.HIGH_2[name])

    def case():
        *_, horizon, make, schedule = alpha_tests.repeated_singular_values()
        return np.r_[X, X[:21]], np.r_[y, y[:21]], horizon, make, schedule

    fold, reference, _ = alpha_tests.last_fold_and_reference(case, incremental)
    assert fold.n_train == 128
    assert fold.model.result.rank == reference.result.rank == 3


# The complement


def orthonormal(rng, size):
    return np.linalg.qr(rng.normal(size=(size, size)))[0]


@pytest.mark.parametrize(
    "scales", [np.ones(6), np.logspace(0, 13, 6)], ids=["equal", "unequal"]
)
@pytest.mark.parametrize("rank", range(6))
def test_the_complement_is_orthogonal_to_what_is_dropped(rank, scales):
    size = len(scales)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        dropped = orthonormal(rng, size)[:, rank:] / rng.permutation(scales)[:, None]
        span, W = linear._complement(dropped)
        assert span.shape == (size, size - rank) and W.shape == (size, rank)
        allowed = 100 * size * EPS
        np.testing.assert_allclose(W.T @ W, np.eye(rank), rtol=0, atol=allowed)
        # Relative to the size of each column, which is stricter than absolute.
        dropped = dropped / np.linalg.norm(dropped, axis=0)
        assert np.abs(W.T @ dropped).max(initial=0) <= allowed
        np.testing.assert_allclose(span @ (span.T @ dropped), dropped, rtol=0, atol=allowed)


def merged_and_dropped(offset):
    """Seven columns, of which one is constant and two are equal, so that five are
    distinct and usable. Two combinations of these are constant: x - offset and
    x + offset have the same differences, and one column is the sum of two."""
    x, z, u = np.round(np.random.default_rng(3).normal(size=(3, 128)) * 1024) / 1024
    X = np.column_stack([x - offset, z, x + offset, np.ones(128), z, u, u + z])
    y = x - z + u / 2 + np.random.default_rng(4).normal(size=128)
    dropped = [(1, 0, -1, 0, 0), (0, 1, 0, 1, -1)]
    return X, y, np.array(dropped, dtype=float).T


@pytest.mark.parametrize("offset", [0.5, 1e6, 1e12])
def test_what_counts_with_merged_columns_and_unequal_noise(offset):
    X, y, dropped = merged_and_dropped(offset)
    data = make_data(X, y)
    fitted = decompose(data)
    basis = fitted._basis
    assert fitted._rank == 3 and basis.shape == (5, 3)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), rtol=0, atol=700 * EPS)
    # In standardized units, with the pair of equal columns merged into one.
    dropped = dropped * X[:, [0, 1, 2, 5, 6]].std(axis=0)[:, None]
    dropped[1] /= math.sqrt(2)
    dropped /= np.linalg.norm(dropped, axis=0)
    assert np.abs(basis.T @ dropped).max() <= 1e-11
    noise = linear._standardize(data, None, 128).noise_scales(fitted._values)
    assert offset < 1e6 or noise.max() > 1e3 * noise.min()


def test_the_noise_scales():
    """By their definition: p has all columns, and k equal ones count as one that is
    longer by the root of k."""
    X, y, _ = merged_and_dropped(1e6)
    data = make_data(X, y)
    fitted = decompose(data)
    distinct = X[:, [0, 1, 2, 5, 6]]
    noise = np.abs(distinct).max(axis=0) / distinct.std(axis=0)
    noise[1] *= math.sqrt(2)
    scales = linear._standardize(data, None, 128).noise_scales(fitted._values)
    expected = np.maximum(math.sqrt(7 * 128) * noise, 128 * fitted._values[0])
    np.testing.assert_allclose(scales, expected, rtol=1e-9)
    assert (scales > 128 * fitted._values[0]).tolist() == [True, False, True, False, False]
    # Without the solver's part, the others show their own noise.
    alone = linear._standardize(data, None, 128).noise_scales(np.zeros(5))
    np.testing.assert_allclose(alone, math.sqrt(7 * 128) * noise, rtol=1e-9)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("penalty", [0, 0.1])
@pytest.mark.parametrize("offset", [0.0, 1e3, 1e6, 1e9, 1e12])
def test_unequal_noise_costs_no_digits(offset, penalty, path):
    """Dividing singular vectors by very different scales magnifies their rounding
    errors, which must not reach the weights."""
    make = (lambda: RidgeModel(penalty=penalty)) if penalty else OlsModel
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x, z, u = np.round(rng.normal(size=(3, 80)) * 1024) / 1024
        X = np.column_stack([x + offset, x - offset, z, 2 * z, u, 3 * u + z])
        y = x - z + u / 2 + rng.normal(size=80)
        exact = make_oracles.Standardized(X, y)
        combinations = [(1, -1, 0, 0, 0, 0), (0, 0, 2, -1, 0, 0), (0, 0, 1, 0, 3, -1)]
        if not offset:
            # The first two are equal, which is the same direction to drop.
            assert (X[:, 0] == X[:, 1]).all()
        dropped = [exact.direction("raw", vector) for vector in combinations]
        weights = exact.solve(make_oracles.orthogonal_complement(dropped, 6), penalty)
        model, rereads = fit_on(path, make, make_data(X, y), 80, stops=(30, 50))
        assert model.result.rank == 3
        assert rereads == (path == "incremental" and offset >= 1e6)
        size = np.abs(weights).max()
        np.testing.assert_allclose(
            model.result.weights, weights, rtol=1e-10, atol=1e-12 * size
        )


def without_refinement(data, penalty):
    """Weights by the same rule for what is dropped, but with the singular vectors of
    the scaled columns as they are."""
    fitted = decompose(data)
    scales = fitted._data.noise_scales(fitted._values)
    _, scaled, right = np.linalg.svd(fitted._R / scales)
    rank = int((scaled > EPS).sum())
    dropped = right[rank:].T / scales[:, None]
    W = np.linalg.qr(dropped, mode="complete")[0][:, len(scales) - rank :]
    U, s, Vt = np.linalg.svd(fitted._R @ W, full_matrices=False)
    shrunk = 1 / (s + len(data) * penalty / s)
    return W @ (Vt.T @ (shrunk * (U.T @ fitted._target)))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("penalty", [0, 0.1])
@pytest.mark.parametrize("offset", [1e9, 1e10, 1e11, 1e12])
def test_large_offsets_need_the_refinement(offset, penalty, path):
    """Weights and predictions are those of an independent solution, of smallest norm
    within what the construction of the data retains. Without the refinement, weights
    would be off by far more, so these data do depend on it."""
    make = (lambda: RidgeModel(penalty=penalty)) if penalty else OlsModel
    x, z, u, noise = np.random.default_rng(7).normal(size=(4, 80))
    x, z, u = (np.round(values * 1024) / 1024 for values in (x, z, u))
    X = np.column_stack([x + offset, x - offset, z, 2 * z, u, 3 * u + z])
    y = x - z + u / 2 + noise
    exact = make_oracles.Standardized(X, y)
    combinations = [(1, -1, 0, 0, 0, 0), (0, 0, 2, -1, 0, 0), (0, 0, 1, 0, 3, -1)]
    dropped = [exact.direction("raw", vector) for vector in combinations]
    weights = exact.solve(make_oracles.orthogonal_complement(dropped, 6), penalty)
    predictions, data = np.array(exact.predict(weights, X)), make_data(X, y)
    kappa = independent_condition(X, y, combinations)
    assert kappa < 10
    allowed = make_oracles.tolerance(kappa, weights, predictions, y.tolist())
    model, rereads = fit_on(path, make, data, 80, stops=(30, 50))
    # The scales of the columns are too unequal for what the triangle alone can tell.
    assert model.result.rank == 3 and rereads == (path == "incremental")
    ours = model.predict(data.features).predictions
    np.testing.assert_allclose(model.result.weights, weights, **allowed["weights"])
    np.testing.assert_allclose(ours, predictions, **allowed["predictions"])
    error = np.abs(model.result.weights - weights).max()
    plain = np.abs(without_refinement(data, penalty) - weights).max()
    assert plain > 1000 * max(error, EPS * np.abs(weights).max())


@pytest.mark.parametrize("solver", ["qr", "svd"])
def test_nothing_counts_if_all_of_it_can_be_rounding(solver):
    data = alpha_tests.noisy_data()
    scaling = linear._standardize(data, None, 60)
    parts = linear._reduce(data, scaling)
    scaling._largest = scaling.scale * 1e17
    fitted = linear._Decomposition(scaling, *parts)
    assert fitted._basis.shape == (4, 0) and not fitted.is_sensitive()
    fit = fitted.ridge(0.0) if solver == "svd" else fitted.least_squares()
    assert fit.rank == 0 and not fit.weights.any() and not fit.coefficients.any()
    assert fit.intercept == fit.level == pytest.approx(data.y.mean(), rel=1e-14)
    # These are still those of the standardized columns.
    assert (fit.singular_values > 1).all()


def related_columns(rng, rank, offset, rows=96):
    """Six columns with 6 - rank linear relations that hold exactly, and vectors that
    span these relations in the units of the columns."""
    free = np.round(rng.normal(size=(rows, rank)) * 256) / 256
    X = np.zeros((rows, 6))
    # Equal columns would be merged.
    while len(np.unique(X, axis=1).T) < 6:
        mix = rng.integers(-2, 3, size=(6 - rank, rank))
        mix[np.arange(6 - rank), rng.integers(0, rank, 6 - rank)] += 5
        X = np.column_stack([free, free @ mix.T])
    relations = np.vstack([mix.T, -np.eye(6 - rank)])
    order = rng.permutation(6)
    # Offsets make the noise scales as unequal as they get.
    X = X[:, order] + np.where(np.arange(6) % 2, 0.0, offset)
    return X, relations[order]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("offset", [0.0, 1e3, 1e6, 1e9])
@pytest.mark.parametrize("rank", range(1, 6))
def test_the_solved_complement_is_orthogonal_to_what_is_dropped(
    monkeypatch, rank, offset, path
):
    """The basis that is really solved in, after the refinement, against directions
    that follow from the construction of the data and an independent decomposition."""
    used, decompose_retained = [], linear._decompose_retained

    def note(R, W):
        used.append(W)
        return decompose_retained(R, W)

    monkeypatch.setattr(linear, "_decompose_retained", note)
    for seed in range(10):
        rng = np.random.default_rng([seed, rank])
        X, relations = related_columns(rng, rank, offset)
        data = make_data(X, rng.normal(size=96))
        used.clear()
        if path == "from scratch":
            fitted = decompose(data)
        else:
            fits = linear.ExpandingFits(data)
            fits._whole.update(50)
            fitted = fits.decompose(None, 96)
            assert fits.rereads == (offset >= 1e6)
        # That of the triangle as well, also if all rows were read again after it.
        assert len(used) == 1 + (path == "incremental" and offset >= 1e6)
        assert fitted._rank == rank
        allowed = 100 * 6 * EPS
        exact = make_oracles.Standardized(X, data.y)
        for W in used:
            assert W.shape == (6, rank)
            np.testing.assert_allclose(W.T @ W, np.eye(rank), rtol=0, atol=allowed)
            for relation in relations.T:
                direction = np.array(exact.direction("raw", relation))
                size = np.linalg.norm(direction)
                assert np.abs(W.T @ direction).max() <= allowed * size
        # The directions that the scaled values drop span the same space.
        values = fitted._values
        scales = fitted._data.noise_scales(values)
        _, scaled, right = np.linalg.svd(fitted._R / scales)
        assert (scaled > EPS).sum() == rank
        span = np.linalg.qr(relations * np.array(exact.scales)[:, None])[0]
        dropped = right[rank:].T / scales[:, None]
        dropped /= np.linalg.norm(dropped, axis=0)
        # These are not refined, so their errors have grown with the unequal scales.
        grown = 100 * 6 * EPS * scales.max() / scales.min()
        assert np.abs(dropped - span @ (span.T @ dropped)).max() <= grown


# Independent solutions


def oracle_cases():
    for name, entry in SOLUTIONS.items():
        for number, case in enumerate(entry["cases"]):
            solvers = ("ridge",) if case["penalty"] else ("qr", "svd", "ridge")
            for solver in solvers:
                yield pytest.param(name, case, solver, id=f"{name}-{number}-{solver}")


READ_AGAIN = {
    ("dropped_by_default", 1e-12),
    ("dropped_by_default", None),
    ("offset_collinear", None),
    ("everything_at_once", None),
}
"""Where all rows are read again: in the first case, a weak direction counts. In the
others, one is dropped next to large offsets, so that it is not certain enough."""


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name, case, solver", list(oracle_cases()))
def test_fits_match_the_independent_solutions(name, case, solver, path):
    fixture = make_oracles.FIXTURES[name]()
    rows, penalty, rcond = fixture.rows, case["penalty"], case["rcond"]
    data = make_data(fixture.X, fixture.y)
    if solver == "ridge":
        make = lambda: RidgeModel(penalty=penalty, rcond=rcond)  # noqa: E731
    else:
        make = lambda: OlsModel(solver=solver, rcond=rcond)  # noqa: E731
    model, rereads = fit_on(path, make, data, rows, stops=(rows // 2, rows - 3))
    # Otherwise, this would be the other path once more.
    assert rereads == (path == "incremental" and (name, rcond) in READ_AGAIN)
    fit, held_out = model.result, data.take(slice(rows, None))
    assert (fit.rank, fit.penalty, fit.n_obs) == (case["rank"], penalty, rows)
    predictions = model.predict(held_out.features).predictions
    for ours, key in ((fit.weights, "weights"), (predictions, "predictions")):
        np.testing.assert_allclose(ours, case[key], **case["tolerance"][key])
    values = decompose(data.take(slice(0, rows)), rcond)._retained
    kappa = values[0] / values[-1] if len(values) else 1.0
    assert kappa == pytest.approx(case["kappa"], rel=1e-7)


def test_reported_singular_values_are_those_of_all_columns():
    fixture = make_oracles.FIXTURES["dropped_by_default"]()
    data = make_data(fixture.X, fixture.y).take(slice(0, fixture.rows))
    fit = OlsModel().fit(data).result
    values = fit.singular_values
    everything = OlsModel(rcond=0).fit(data).result
    assert values.tobytes() == everything.singular_values.tobytes()
    # The solver could tell the last one from 0, but it is within the data's rounding.
    assert values[-1] > 1e3 * EPS * fixture.rows * values[0]
    assert (fit.rank, everything.rank) == (3, 4)


# Explicit cutoffs


RCONDS = (0.0, 1e-300, 1e-12, 1e-8, 1e-4, 1e-2, 0.1, 0.3, 0.6, 0.99)


def in_ordinary_units(X):
    """Columns of extreme size times a power of 2, which changes no weight and no
    prediction, so that squares of their values are in the range of a float."""
    exponents = np.frexp(np.abs(X).max(axis=0))[1]
    return np.ldexp(X, np.where(np.abs(exponents) > 300, -exponents, 0))


class BySingularValues:
    """Fits by the elementwise rule on the singular values of all columns, as at
    45f1fcf, with nothing from the package: columns are centred in rational arithmetic,
    and the whole matrix is decomposed instead of a triangle."""

    def __init__(self, X, y):
        self.X, self.shape = in_ordinary_units(X), X.shape
        self.exact = make_oracles.Standardized(self.X, y)
        self.groups = self.exact.equal_columns()
        self.stretch = [math.sqrt(len(group)) for group in self.groups]
        self.Z, self.target = np.transpose(self.exact.Z), np.array(self.exact.target)
        merged = self.Z[:, [group[0] for group in self.groups]] * self.stretch
        self.parts = np.linalg.svd(merged, full_matrices=False)

    def solve(self, rcond, penalty):
        """Rank, condition number, weights and predictions, and whether rounding could
        decide the rank."""
        (U, s, Vt), rows = self.parts, len(self.X)
        counts = s > rcond * s[0]
        band = EPS * max(self.shape) * s[0] / 2
        shrunk = 1 / (s[counts] + rows * penalty / s[counts])
        solution = Vt[counts].T @ (shrunk * (U.T @ self.target)[counts])
        weights = np.zeros(len(self.exact.varying))
        for group, weight, stretch in zip(self.groups, solution, self.stretch):
            weights[group] = weight / stretch
        kappa = s[0] / s[counts][-1] if counts.any() else 1.0
        predictions = np.array(self.exact.predict(weights.tolist(), self.X))
        padded = np.array(self.exact.padded(weights.tolist()))
        ambiguous = (np.abs(s - rcond * s[0]) <= band).any()
        return counts.sum(), kappa, padded, predictions, ambiguous

    def objective(self, weights, penalty):
        weights = weights[self.exact.varying]
        residuals = self.target - self.Z @ weights
        return np.mean(residuals**2) + penalty * np.sum(weights**2)


NO_DIGITS = 1.0
"""If 64 eps kappa^2 is above this, the table's limits for weights and objective are
beyond what least squares in float64 can reach."""


def assert_objective(reference, model, weights, predictions, penalty):
    """Where weights may be off by more, the objective may not."""
    ours, best = (
        reference.objective(each, penalty) for each in (model.result.weights, weights)
    )
    size = np.abs(predictions).max()
    assert ours <= best * (1 + 1e-10) + 1e-12 * size**2


@pytest.mark.parametrize("kind", alpha_tests.KINDS)
def test_explicit_cutoffs_are_taken_as_they_are(kind):
    clear, without_digits = 0, 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        data = make_data(*alpha_tests.disturbed_inputs(kind, rng, 90))
        reference = BySingularValues(data.X, data.y)
        ranks = {path: [] for path in PATHS}
        for rcond, penalty in itertools.product(RCONDS, (0, 0.01)):
            rank, kappa, weights, predictions, ambiguous = reference.solve(rcond, penalty)
            assert decompose(data, rcond).ambiguous_rank == ambiguous
            make = lambda: RidgeModel(penalty=penalty, rcond=rcond)  # noqa: B023, E731
            fitted = []
            for path in PATHS:
                model, rereads = fit_on(path, make, data, 90, stops=(40,))
                assert model.result.rank == rank
                ranks[path].append(rank)
                fitted.append(model)
                if ambiguous:
                    assert rereads == (path == "incremental")
            if ambiguous:
                continue
            clear += 1
            allowed = make_oracles.tolerance(kappa, weights, predictions, data.y.tolist())
            capped = 64 * EPS * kappa**2 > 1e-6
            for model in fitted:
                if penalty == 0 and 64 * EPS * kappa**2 > NO_DIGITS:
                    # The carve-out of RFC 0004, appendix J9, see
                    # `test_rank_predictions_and_path_agreement_for_a_column_plus_1e6`.
                    without_digits += 1
                    ours = model.predict(data.features).predictions
                    np.testing.assert_allclose(ours, predictions, **allowed["predictions"])
                    continue
                assert_within_table(
                    model, data.features, kappa, weights, predictions, data.y
                )
                if capped:
                    assert_objective(reference, model, weights, predictions, penalty)
            # Between the paths, the table holds without exception.
            scratch, incremental = fitted
            assert_within_table(
                incremental,
                data.features,
                kappa,
                scratch.result.weights,
                scratch.predict(data.features).predictions,
                data.y,
            )
        for path in PATHS:
            assert ranks[path] == sorted(ranks[path], reverse=True)
            assert len(set(ranks[path])) > 1
    assert clear >= 50
    assert (without_digits > 0) == (kind == "collinear offset")


@functools.cache
def collinear_offset(seed):
    rng = np.random.default_rng(seed)
    data = make_data(*alpha_tests.disturbed_inputs("collinear offset", rng, 90))
    return data, BySingularValues(data.X, data.y)


WITHOUT_DIGITS = list(itertools.product(range(4), (0.0, 1e-300, 1e-12)))
"""Seeds and cutoffs for which the test above leaves out weights and objective."""


def test_the_cases_without_any_digits():
    """That these are all of them, so that none is left out of both tests."""
    found = []
    for seed, rcond in itertools.product(range(4), RCONDS):
        _, kappa, _, _, ambiguous = collinear_offset(seed)[1].solve(rcond, 0)
        if not ambiguous and 64 * EPS * kappa**2 > NO_DIGITS:
            found.append((seed, rcond))
    assert found == WITHOUT_DIGITS


@pytest.mark.parametrize("seed, rcond", WITHOUT_DIGITS)
def test_rank_predictions_and_path_agreement_for_a_column_plus_1e6(seed, rcond):
    """RFC 0004, appendix J9: a column and the same one plus 1e6, no penalty, and a cutoff
    below what rounding leaves of their difference. Rank and predictions are those of the
    independent solution. Only for this family, weights and the objective are not compared
    with it, see `test_weights_without_any_digits`."""
    data, reference = collinear_offset(seed)
    rank, kappa, weights, predictions, ambiguous = reference.solve(rcond, 0)
    assert rank == 5 and not ambiguous
    allowed = make_oracles.tolerance(kappa, weights, predictions, data.y.tolist())
    make, fitted = functools.partial(RidgeModel, penalty=0, rcond=rcond), []
    for path in PATHS:
        model, rereads = fit_on(path, make, data, 90, stops=(40,))
        assert model.result.rank == rank
        # A direction this weak is never left to the updates.
        assert rereads == (path == "incremental")
        ours = model.predict(data.features).predictions
        np.testing.assert_allclose(ours, predictions, **allowed["predictions"])
        fitted.append(model)
    # Between the paths, all of the table holds, with weights and the objective.
    scratch, incremental = fitted
    weights = scratch.result.weights
    predictions = scratch.predict(data.features).predictions
    assert_within_table(incremental, data.features, kappa, weights, predictions, data.y)
    assert_objective(reference, incremental, weights, predictions, 0)


def exact_least_squares(X, y):
    """Standardized weights in rational arithmetic, for independent columns."""
    exact = make_oracles.Standardized(X, y)
    columns = [
        [value - mean for value in column] for column, mean in zip(exact.raw, exact.means)
    ]
    target = [Fraction(value) - exact.level for value in y.tolist()]
    rows = [
        [sum(a * b for a, b in zip(one, other)) for other in (*columns, target)]
        for one in columns
    ]
    for place, pivot in enumerate(rows):
        for other in rows:
            if other is not pivot:
                factor = other[place] / pivot[place]
                other[:] = [a - factor * b for a, b in zip(other, pivot)]
    return np.array(
        [
            float(row[-1] / row[place] * Fraction(scale))
            for place, (row, scale) in enumerate(zip(rows, exact.scales))
        ]
    )


def test_weights_without_any_digits():
    """Why the test above does not compare weights and the objective: a column and
    the same one plus 1e6, of whose difference only rounding is left, and a cutoff below
    it. The independent solution of the fixtures is further from the exact one than the
    table allows for as well."""
    off, worse = [], []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        X, y = alpha_tests.disturbed_inputs("collinear offset", rng, 90)
        weights, exact = exact_least_squares(X, y), make_oracles.Standardized(X, y)
        assert independent_condition(X, y, []) > 1e10
        independent = np.array(exact.solve(np.eye(5).tolist(), 0))
        off.append(np.abs(independent - weights).max() / np.abs(weights).max())
        reference = BySingularValues(X, y)
        ours, best = (reference.objective(each, 0) for each in (independent, weights))
        size = np.abs(exact.predict(weights.tolist(), X)).max()
        worse.append(ours > best * (1 + 1e-10) + 1e-12 * size**2)
    assert max(off) > 1e-6 and any(worse)


# Ambiguous ranks


@pytest.mark.parametrize("factor", [0.35, 0.65, 0.85, 1.15, 1.35, 1.65])
def test_a_rank_near_the_default_cutoff_is_ambiguous(factor):
    """The scaled singular value is this factor times eps."""
    near = alpha_tests.nearly_equal_columns
    unit = 1e-6 / alpha_tests.last_ratio(near(1e-6))
    data = near(factor * 400 * EPS * unit)
    fitted = decompose(data)
    assert fitted.ambiguous_rank == (0.5 < factor < 1.5)
    assert fitted._rank == (2 if factor > 1 else 1)
    # A direction this small is weak if it counts, so that is read again as well.
    assert fitted.is_sensitive() == (factor > 0.5)
    model, rereads = fit_on("incremental", OlsModel, data, 400, stops=(200,))
    reference = OlsModel().fit(data)
    assert rereads == (factor > 0.5) and model.result.rank == reference.result.rank
    if rereads:
        alpha_tests.assert_same_bits(model.result, reference.result)


def test_a_rank_at_an_explicit_cutoff_is_ambiguous():
    data = alpha_tests.noisy_data()
    values = decompose(data)._values
    ratio = float(values[-1] / values[0])
    band = 60 * EPS / 2
    for sign in (-1, 1):
        far = decompose(data, ratio + sign * 3 * band)
        assert not far.ambiguous_rank and not far.is_sensitive()
        for distance, ambiguous in ((0, True), (0.8, True), (1.2, False)):
            fitted = decompose(data, ratio + sign * distance * band)
            assert fitted.ambiguous_rank == fitted.is_sensitive() == ambiguous
    # Exactly collinear columns, whose rounding residue counts for 0.
    ramp = make_data(np.column_stack([data.X, data.X[:, 0] + data.X[:, 1]]), data.y)
    assert decompose(ramp, 0.0).ambiguous_rank
    assert not decompose(ramp).ambiguous_rank and not decompose(ramp).is_sensitive()


def next_to_the_band():
    rng = np.random.default_rng(144)
    return make_data(rng.normal(size=(4, 2)), rng.normal(size=4)), 0.9301503830624361


def test_the_rows_next_to_the_band_are_in_it():
    data, rcond = next_to_the_band()
    fitted = decompose(data, rcond)
    assert fitted.ambiguous_rank and fitted._rank == 2


@LAYER_2
def test_an_explicit_cutoff_next_to_the_band():
    """The rows themselves are in the band and the triangle is not, and their ranks
    differ."""
    data, rcond = next_to_the_band()
    make = lambda: OlsModel(rcond=rcond)  # noqa: E731
    model, _ = fit_on("incremental", make, data, 4, stops=(3,))
    alpha_tests.assert_same_bits(model.result, make().fit(data).result)


@functools.cache
def around_the_band(kind):
    """Pairs of decompositions on both paths with the cutoff all around the edge of the
    band: both ranks, whether the one from scratch is ambiguous, and the rereads."""
    found = []
    for seed in range(1_500):
        rng = np.random.default_rng([seed, 5])
        columns = int(rng.integers(2, 6))
        rows = int(rng.integers(columns + 2, 40 if kind == "explicit" else 200))
        X, rcond = rng.normal(size=(rows, columns)), None
        if kind == "explicit":
            values = decompose(make_data(X, X[:, 0]))._values
            band = rows / 2 + rng.uniform(-10, 60)
            chosen = values[rng.integers(0, columns)] / values[0]
            rcond = float(chosen + rng.choice([-1, 1]) * band * EPS)
            if not 0 <= rcond < 1:
                continue
        else:
            # The difference of two columns is about as large as its cutoff.
            offset = 2.0 ** rng.integers(0, 34)
            step = EPS * max(offset, math.sqrt(rows / columns)) * math.sqrt(2 * columns)
            X[:, 1] = X[:, 0] + X[:, 1] * step * rng.uniform(0.3, 1.7)
            X[:, :2] += offset
        data = make_data(X, rng.normal(size=rows))
        reference = decompose(data, rcond)
        fits = linear.ExpandingFits(data)
        for stop in np.unique(rng.integers(1, rows, 4)).tolist():
            fits._whole.update(stop)
        fitted = fits.decompose(rcond, rows)
        found.append(
            (fitted._rank, reference._rank, reference.ambiguous_rank, fits.rereads)
        )
    return found


@pytest.mark.parametrize("kind", ["explicit", "default"])
def test_cases_around_the_band_are_on_both_sides_of_it(kind):
    """What the next test compares, and not whether the paths agree."""
    found = around_the_band(kind)
    assert len(found) > 1_000
    _, _, ambiguous, rereads = zip(*found)
    assert 0 < sum(ambiguous) < len(found) and 0 < sum(rereads) < len(found)
    # After a reread, nothing is left of the path.
    assert all(ours == theirs for ours, theirs, _, reread in found if reread)


@LAYER_2
@pytest.mark.parametrize("kind", ["explicit", "default"])
def test_whatever_is_ambiguous_is_read_again(kind):
    """Both paths either call a rank clear and agree on it, or the incremental one
    reads all rows."""
    for ours, theirs, ambiguous, rereads in around_the_band(kind):
        assert ours == theirs
        assert rereads or not ambiguous


def nearly_equal_values(gap):
    """Two orthogonal columns whose singular values differ by the gap, and a cutoff
    between them."""
    rng = np.random.default_rng(2)
    x, z = np.linalg.qr(np.c_[np.ones(128), rng.normal(size=(128, 2))])[0].T[1:]
    return make_data(np.c_[x, z + gap * x], x), 1 - gap / 2


@pytest.mark.parametrize("solver", ["qr", "svd"])
def test_a_cutoff_between_nearly_equal_values_is_read_again(solver):
    """The rank is clear, but not which direction it is."""
    data, rcond = nearly_equal_values(1e-10)
    make = lambda: OlsModel(solver=solver, rcond=rcond)  # noqa: E731
    reference = make().fit(data).result
    assert not decompose(data, rcond).ambiguous_rank and reference.rank == 1
    model, rereads = fit_on("incremental", make, data, 128, stops=(47,))
    assert rereads == 1
    alpha_tests.assert_same_bits(model.result, reference)


@pytest.mark.parametrize("gap", [1e-9, 1e-7, 1e-5, 1e-3, 0.1])
def test_what_is_retained_is_certain_or_read_again(gap):
    data, rcond = nearly_equal_values(gap)
    make = lambda: OlsModel(rcond=rcond)  # noqa: E731
    reference = make().fit(data)
    predictions = reference.predict(data.features).predictions
    for stop in (5, 47, 90, 127):
        model, rereads = fit_on("incremental", make, data, 128, stops=(stop,))
        assert rereads == (gap <= 1e-3)
        # A single direction counts, so the condition number is 1.
        assert_within_table(
            model, data.features, 1.0, reference.result.weights, predictions, data.y
        )


UNITS = (1e-300, 1e-200, 1.0, 1e200)


def reread_in_units(X, y, rcond, rows):
    """Whether the triangle is called certain with the target in each of the units,
    after checking that a fit goes by that."""
    found = []
    for unit in UNITS:
        data = make_data(X, y * unit)
        fits = linear.ExpandingFits(data)
        for stop in (47, rows):
            fits._whole.update(stop)
        # Without the limits of the range, which are another reason.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(linear, "_LARGE", 2.0**1020)
            found.append(fits._whole.decompose(rcond) is None)
        make = lambda: OlsModel(rcond=rcond)  # noqa: E731
        model, rereads = fit_on("incremental", make, data, rows, stops=(47,))
        assert rereads == (found[-1] or unit == 1e-300)
        if rereads:
            alpha_tests.assert_same_bits(model.result, make().fit(data).result)
    return found


def test_the_unit_of_the_target_does_not_decide_what_is_read_again():
    """Neither does its direction: only singular values do."""
    data, rcond = nearly_equal_values(1e-3)
    x, z = data.X.T
    z = z / np.linalg.norm(z)
    for y in (
        x,
        1e-10 * (x + z) + (x - z),
        1e-8 * (x + z) + (x - z),
        x - z + 1e-6 * x,
    ):
        assert reread_in_units(data.X, y, rcond, 128) == [True] * 4
    data, rcond = nearly_equal_values(1e-10)
    assert reread_in_units(data.X, data.y, rcond, 128) == [True] * 4
    data, rcond = nearly_equal_values(0.1)
    assert reread_in_units(data.X, data.y, rcond, 128) == [False] * 4
    # By default as well.
    data = scaled_neighbours()
    assert reread_in_units(data.X, data.y, None, 200) == [True] * 4
    data = alpha_tests.deficient_data(rows=200)
    assert decompose(data)._rank == 4
    assert reread_in_units(data.X, data.y, None, 200) == [False] * 4


def test_the_bound_for_how_far_directions_turn():
    """4 eps max(n, p) s_1 / gap, times the ratio of the scales, against 1e-10."""
    data, _ = nearly_equal_values(0.1)
    fitted = decompose(data, 0.5)
    fitted._rank = 1
    for gap, spread in ((1e-3, 1.0), (0.5, 1e3), (1e-7, 1.0)):
        limit = 1e-10 * gap / (4 * EPS * 128 * spread)
        for largest in (1e-300, 1.0, 1e300):
            for factor in (0.99, 1.01):
                # The first gap is that of the limit for this spread, up to 1 %.
                values = largest * np.array([1.0, 1 - gap])
                turned = fitted._can_turn(values, spread * limit * factor)
                assert turned == (factor > 1)
    # Equal values, and nothing on one side of the cutoff.
    assert fitted._can_turn(np.array([1.0, 1.0]), 1.0)
    for rank in (0, 2):
        fitted._rank = rank
        assert not fitted._can_turn(np.array([1.0, 1.0]), 1.0)


def along_what_is_dropped():
    data, rcond = nearly_equal_values(0.1)
    x, z = data.X.T
    z = z / np.linalg.norm(z)
    return make_data(data.X, 1e-10 * (x + z) + (x - z)), rcond


def test_the_weights_of_a_target_along_what_is_dropped():
    data, rcond = along_what_is_dropped()
    fitted = decompose(data, rcond)
    assert fitted._rank == 1 and not fitted.is_sensitive()
    # Tiny, compared to what the smallest turn brings in.
    assert 0 < np.abs(fitted.ridge(0.0).weights).max() < 1e-10 * data.y.std()


@LAYER_2
def test_a_target_along_what_is_dropped():
    data, rcond = along_what_is_dropped()
    make = lambda: OlsModel(rcond=rcond)  # noqa: E731
    reference = make().fit(data)
    predictions = reference.predict(data.features).predictions
    model, _ = fit_on("incremental", make, data, 128, stops=(47,))
    assert_within_table(
        model, data.features, 1.0, reference.result.weights, predictions, data.y
    )


def scaled_neighbours():
    """By default, too, directions can be close on both sides of the cutoff: two pairs
    of columns next to a large offset, which differ by little, and a clean column that
    makes the scales unequal."""
    rng, rows, offset = np.random.default_rng(1), 200, 2.0**40
    X, unit = np.round(rng.normal(size=(rows, 5)) * 64) / 64, offset * EPS
    X[:, 1] = X[:, 0] + np.round(rng.normal(size=rows)) * unit
    X[:, 3] = X[:, 2] + np.round(rng.normal(size=rows) * 9) * unit
    X[:, :4] += offset
    return make_data(X, X[:, 4] + rng.normal(size=rows))


def test_close_directions_next_to_the_default_cutoff():
    data = scaled_neighbours()
    fitted = decompose(data)
    _, scaled, _ = np.linalg.svd(fitted._R / fitted._data.noise_scales(fitted._values))
    assert fitted._rank == 4 and not fitted.ambiguous_rank
    # Both are of the size of the cutoff.
    assert 0.05 * EPS < scaled[4] < EPS / 2 and 1.5 * EPS < scaled[3] < 10 * EPS
    model, rereads = fit_on("incremental", OlsModel, data, 200, stops=(60, 130))
    reference = OlsModel().fit(data).result
    assert rereads == 1
    alpha_tests.assert_same_bits(model.result, reference)
    # Without that, the weights of some reductions would be off by far more than
    # rounding, although the condition number is below 1e3.
    assert fitted._retained[0] < 1e3 * fitted._retained[-1]
    largest, off = np.abs(reference.weights).max(), []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(linear._Decomposition, "is_sensitive", lambda self: False)
        for stop in range(10, 200, 3):
            model, rereads = fit_on("incremental", OlsModel, data, 200, stops=(stop,))
            assert rereads == 0 and model.result.rank == 4
            off.append(np.abs(model.result.weights - reference.weights).max() / largest)
    assert max(off) > 1e-10


def test_a_cutoff_that_rounds_to_the_largest_value():
    data, rcond = alpha_tests.noisy_data(), math.nextafter(1.0, 0)
    fit = OlsModel(rcond=rcond).fit(data).result
    model, rereads = fit_on("incremental", lambda: OlsModel(rcond=rcond), data, 60)
    assert rereads == 1 and fit.rank in (0, 1)
    alpha_tests.assert_same_bits(model.result, fit)
    # Whether it does depends on the value, so make sure of it here.
    for columns in (1, 4):
        data = alpha_tests.noisy_data(columns=columns)
        scaling = linear._standardize(data, rcond, 60)
        parts = linear._reduce(data, scaling)
        scaling._rcond = 1.0
        fitted = linear._Decomposition(scaling, *parts)
        assert fitted._rank == 0 and fitted.is_sensitive()
        assert not fitted.ridge(0.0).weights.any()


def test_only_directions_that_count_can_be_weak():
    rng = np.random.default_rng(0)
    x, other = rng.normal(size=(2, 200))
    for distance, weak in ((1e-5, False), (1e-7, True)):
        data = make_data(np.column_stack([x, x + distance * other]), x + other)
        fitted = decompose(data)
        assert fitted._rank == 2 and not fitted.ambiguous_rank
        assert fitted.is_sensitive() == weak
    # The same distance next to an offset that explains it: dropped, so not weak.
    data = make_data(np.column_stack([x, x + 1e-7 * other]) + 1e10, x + other)
    fitted = decompose(data)
    assert fitted._rank == 1 and not fitted.is_sensitive()


@pytest.mark.parametrize("factor", [0.99, 1.01])
def test_the_ratio_below_which_a_direction_is_weak(factor):
    """1e-6, by an independent calculation of the singular values."""
    x, other = np.random.default_rng(0).normal(size=(2, 200))
    pair = lambda distance: np.column_stack([x, x + distance * other])  # noqa: E731
    # The ratio is proportional to the distance.
    unit = 1e-5 * independent_condition(pair(1e-5), x, [])
    X, y = pair(factor * 1e-6 * unit), x + other
    assert independent_condition(X, y, []) * factor == pytest.approx(1e6, rel=1e-3)
    data = make_data(X, y)
    fitted = decompose(data)
    assert fitted._rank == 2 and not fitted.ambiguous_rank
    assert fitted.is_sensitive() == (factor < 1)
    _, rereads = fit_on("incremental", OlsModel, data, 200, stops=(100,))
    assert rereads == (factor < 1)


# The order of the rows


def shuffled(data, seed):
    order = np.random.default_rng(seed).permutation(len(data))
    return make_data(data.X[order], data.y[order])


ANY_ORDER = {
    "qr": OlsModel,
    "svd": lambda: OlsModel(solver="svd"),
    "every direction": lambda: OlsModel(rcond=0),
    "ridge": lambda: RidgeModel(penalty=0.1),
}


@pytest.mark.parametrize("block", [16, linear._BLOCK])
@pytest.mark.parametrize("kind", alpha_tests.KINDS)
def test_fits_have_the_same_bits_in_any_order(monkeypatch, kind, block):
    monkeypatch.setattr(linear, "_BLOCK", block)
    X, y = alpha_tests.disturbed_inputs(kind, np.random.default_rng(0), 90)
    data = make_data(X, y)
    for make in ANY_ORDER.values():
        expected = make().fit(data).result
        for seed in range(5):
            alpha_tests.assert_same_bits(
                make().fit(shuffled(data, seed)).result, expected
            )


def with_ties(rows=200):
    """Many equal rows, and columns and targets that take three values, of which 0 has
    a random sign. The mean of every column and of the targets is exactly 0."""
    rng = np.random.default_rng(0)
    half = rng.integers(-1, 2, (rows // 2, 4)) * 1.0
    values = np.r_[half, -half]
    values[values == 0] = np.where(rng.random((values == 0).sum()) < 0.5, 0.0, -0.0)
    return values[:, :3], values[:, 3]


def exchanged_zeros():
    """Two rows that differ in the sign of a zero, which come first in the order."""
    rng = np.random.default_rng(1)
    X = np.vstack((np.zeros((2, 2)), rng.integers(-5, 6, (6, 2))))
    X[-1] = -X[2:-1].sum(axis=0)
    X[1, 0] = -0.0
    return X, np.r_[0.0, 0.0, rng.normal(size=6)]


def with_duplicates(X, y):
    return np.r_[X, X[:5]], np.r_[y, y[:5]]


BIT_IDENTICAL = {
    "ties": with_ties,
    "exchanged zeros": exchanged_zeros,
    "target of zeros": lambda: (exchanged_zeros()[0], np.zeros(8)),
    "duplicates": lambda: with_duplicates(*exchanged_zeros()),
    **{
        f"high 2 {name}": functools.partial(
            lambda **given: with_duplicates(*make_oracles.high_2(**given)), **arguments
        )
        for name, arguments in make_oracles.HIGH_2.items()
    },
}


@pytest.mark.parametrize("keys", ["by value", "all equal"])
@pytest.mark.parametrize("name", list(BIT_IDENTICAL))
def test_permutations_and_signs_of_zeros_change_no_bit(monkeypatch, name, keys):
    if keys == "all equal":
        monkeypatch.setattr(linear, "_row_keys", lambda X, y: np.zeros(len(X), np.uint64))
    X, y = BIT_IDENTICAL[name]()
    for make in ANY_ORDER.values():
        expected = make().fit(make_data(X, y)).result
        for seed in range(20):
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(X))
            A, b = X[order], y[order]
            for values in (A, b):
                zeros = values == 0
                values[zeros] = np.where(rng.random(zeros.sum()) < 0.5, 0.0, -0.0)
            if seed == 0:
                b[b == 0] = -0.0
            fit = make().fit(make_data(A, b)).result
            alpha_tests.assert_same_bits(fit, expected)
            # Even zeros have the same sign.
            for number in ("level", "intercept"):
                assert getattr(fit, number).hex() == getattr(expected, number).hex()


def test_the_sign_of_zeros_would_matter(monkeypatch):
    """What the test above relies on: one of its cases, without turning -0.0 into 0.0."""
    X, y = exchanged_zeros()
    swapped = np.r_[1, 0, 2:8]

    def scale(self, out):
        out -= self.mean
        out -= self.rest
        out /= self.scale
        out *= self.stretch

    monkeypatch.setattr(linear._Standardization, "_scale", scale)
    one, other = (
        decompose(make_data(X[order], y[order]))._R for order in (np.arange(8), swapped)
    )
    assert one.tobytes() != other.tobytes()


@pytest.mark.parametrize("keys", ["by value", "all equal", "of the target"])
def test_the_order_of_the_rows_depends_on_their_values(monkeypatch, keys):
    """Also with many equal rows, both zeros, and different rows with the same key."""
    if keys == "all equal":
        monkeypatch.setattr(linear, "_row_keys", lambda X, y: np.zeros(len(X), np.uint64))
    elif keys == "of the target":
        monkeypatch.setattr(linear, "_row_keys", lambda X, y: (y + 9).astype(np.uint64))
    monkeypatch.setattr(linear, "_BLOCK", 16)
    X, y = with_ties()
    rows = np.column_stack([X, y])
    # Equal but for the signs of zeros, which are left to the reader of the rows.
    expected = (rows[linear._order_of_rows(X, y)] + 0.0).tobytes()
    assert len(np.unique(rows, axis=0)) < 82
    for seed in range(20):
        mixed = rows[np.random.default_rng(seed).permutation(200)]
        order = linear._order_of_rows(mixed[:, :3], mixed[:, 3])
        assert sorted(order.tolist()) == list(range(200))
        assert (mixed[order] + 0.0).tobytes() == expected


@pytest.mark.parametrize("place", [0, 15, 16, 17, 38])
def test_a_collision_anywhere_is_found(monkeypatch, place):
    """Two different rows with one key, also on both sides of the end of a block."""
    monkeypatch.setattr(linear, "_BLOCK", 16)
    x = np.arange(40.0)
    keys = lambda X, y: (X[:, 0] - (X[:, 0] > place)).astype(np.uint64)  # noqa: E731
    monkeypatch.setattr(linear, "_row_keys", keys)
    for seed in range(20):
        mixed = np.random.default_rng(seed).permutation(x)
        order = linear._order_of_rows(mixed[:, None], np.zeros(40))
        np.testing.assert_array_equal(mixed[order], x)


def test_any_number_of_collisions_takes_one_sort(monkeypatch):
    """So there is no work for each of them: all rows are sorted once."""
    sorts, lexsort, argsort = [], np.lexsort, np.argsort
    monkeypatch.setattr(np, "lexsort", lambda k: (sorts.append("values"), lexsort(k))[1])
    monkeypatch.setattr(np, "argsort", lambda k: (sorts.append("keys"), argsort(k))[1])
    X, y = np.random.default_rng(0).normal(size=(2, 1000))
    linear._order_of_rows(X[:, None], y)
    assert sorts == ["keys"]
    sorts.clear()
    # 500 different keys, two rows each.
    pairs = lambda X, y: np.arange(1000, dtype=np.uint64) // 2  # noqa: E731
    monkeypatch.setattr(linear, "_row_keys", pairs)
    order = linear._order_of_rows(X[:, None], y)
    assert sorts == ["keys", "values"]
    np.testing.assert_array_equal(y[order], np.sort(y))


@pytest.mark.parametrize("keys", ["by value", "all equal"])
@pytest.mark.parametrize("rows", ["different", "equal"])
def test_the_order_takes_no_copy_of_the_rows(monkeypatch, rows, keys):
    monkeypatch.setattr(linear, "_BLOCK", 1000)
    if keys == "all equal":
        monkeypatch.setattr(linear, "_row_keys", lambda X, y: np.zeros(len(X), np.uint64))
    X = np.ones((50_000, 32))
    if rows == "different":
        X[:, 5] = np.random.default_rng(0).normal(size=len(X))
    y = np.zeros(len(X))
    tracemalloc.start()
    try:
        linear._order_of_rows(X, y)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # The order itself has one number per row, and is traced.
    assert y.nbytes <= peak < 6 * y.nbytes < X.nbytes / 5


def peak_memory(call):
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("copies", [linear._BLOCK, 4, 1])
def test_the_order_of_one_block_takes_no_copy_of_it(copies):
    """With the block size that is in use, and as many tied rows as there can be."""
    rows = np.random.default_rng(0).normal(size=(linear._BLOCK // copies, 64))
    X = np.repeat(rows, copies, axis=0)
    y = np.zeros(len(X))
    assert peak_memory(lambda: linear._order_of_rows(X, y)) < X.nbytes / 5


@pytest.mark.parametrize("others", ["constant", "equal"])
def test_a_fit_gathers_only_the_columns_it_uses(others):
    """Of 64 columns one is used, so that a copy of all would show."""
    x, y = np.random.default_rng(0).normal(size=(2, linear._BLOCK))
    X = np.repeat(x[:, None], 64, axis=1)
    if others == "constant":
        X[:, 1:] = 1.0
    data = make_data(X, y)
    assert decompose(data)._R.shape == (1, 1)
    assert peak_memory(lambda: decompose(data)) < X.nbytes / 5


@pytest.mark.parametrize("others", ["constant", "equal"])
@pytest.mark.parametrize("rows", [300, 511, 512, 513, 1024, 1025])
def test_a_small_fit_gathers_only_the_columns_it_uses(rows, others):
    """On both sides of the size of a piece. Of 256 columns one is used."""
    x, y = np.random.default_rng(0).normal(size=(2, rows))
    X = np.repeat(x[:, None], 256, axis=1)
    if others == "constant":
        X[:, 1:] = 1.0
    data = make_data(X, y)
    scaling = linear._standardize(data, None, rows)
    assert len(scaling.used) == 1
    assert peak_memory(lambda: linear._reduce(data, scaling)) < X.nbytes / 20


@pytest.mark.parametrize("rows", [300, 511, 512, 513, 1024, 1025])
@pytest.mark.parametrize("used", [1, 100, 256])
def test_rows_are_gathered_without_a_copy(rows, used):
    """Not even if all columns are used: they go where they are needed."""
    X, y = np.ones((rows, 256)), np.arange(rows) * 1.0
    X[:, 256 - used :] = np.random.default_rng(0).normal(size=(rows, used))
    data = make_data(np.vstack([X, X[:1]]), np.r_[y, 0])
    scaling = linear._standardize(data, None, rows + 1)
    order, out = np.random.default_rng(1).permutation(rows), np.empty((rows, used))
    peak = peak_memory(lambda: scaling.standardize_rows(data.X, order, out))
    # NumPy has buffers of 8192 numbers, whatever the size of the arrays.
    assert peak < X.nbytes / 20 + 2 * 8192 * 8
    expected = data.X[np.ix_(order, scaling.used)] * scaling.units + 0.0
    expected = (expected - scaling.mean - scaling.rest) / scaling.scale * scaling.stretch
    assert out.tobytes() == expected.tobytes()


def test_the_columns_of_each_group():
    """Against comparing each column with each place."""
    for seed in range(50):
        rng = np.random.default_rng(seed)
        kinds = rng.integers(0, 6, size=12)
        values = rng.normal(size=(20, 6))
        values[:, 0] = 1.0
        data = make_data(values[:, kinds], rng.normal(size=20))
        scaling = linear._standardize(data, None, 20)
        leaders = [np.flatnonzero(kinds == kind)[0] for kind in set(kinds) - {0}]
        assert scaling.used.tolist() == sorted(leaders)
        expected = [
            (place, np.flatnonzero(kinds == kinds[column]).tolist())
            for place, column in enumerate(sorted(leaders))
        ]
        found = [(place, columns.tolist()) for place, columns in scaling._merged]
        assert found == [group for group in expected if len(group[1]) > 1]


class ReadColumns:
    """A matrix that knows which of its columns were read."""

    def __init__(self, X):
        self.X, self.shape, self.read = X, X.shape, []

    def __getitem__(self, key):
        self.read.append(key[1])
        return self.X[key]


def test_columns_are_compared_only_as_far_as_needed(monkeypatch):
    """None without equal keys, and none after the first difference."""
    X, y = np.random.default_rng(0).normal(size=(40, 5)), np.zeros(40)
    X[:, :2] = 1.0
    monkeypatch.setattr(linear, "_row_keys", lambda X, y: np.arange(40, dtype=np.uint64))
    columns = ReadColumns(X)
    np.testing.assert_array_equal(linear._order_of_rows(columns, y), np.arange(40))
    assert columns.read == []
    monkeypatch.setattr(linear, "_row_keys", lambda X, y: np.zeros(40, dtype=np.uint64))
    monkeypatch.setattr(np, "lexsort", lambda keys: "sorted")
    monkeypatch.setattr(ReadColumns, "T", property(lambda self: self.X.T), raising=False)
    assert linear._order_of_rows(columns, y) == "sorted"
    assert columns.read == [0, 1, 2]


def test_only_columns_in_another_unit_are_corrected(monkeypatch):
    """Of all columns, those next to the smallest floats."""
    sizes, scaled_product = [], linear._scaled_product

    def counted(values, *others):
        sizes.append(len(values))
        return scaled_product(values, *others)

    monkeypatch.setattr(linear, "_scaled_product", counted)
    data = alpha_tests.noisy_data()
    OlsModel().fit(data)
    everywhere = len(sizes)
    assert set(sizes) == {4}
    X = data.X * [1, 2.0**-1000, 1, 1]
    sizes.clear()
    OlsModel().fit(make_data(X, data.y * 2.0**-100))
    assert sorted(sizes) == [1] + everywhere * [4]


def test_standardizing_takes_two_columns():
    """The order and one column of data, or the keys while the order is found. NumPy
    must not copy a column, which is not contiguous, before gathering from it."""
    rows = 8 * linear._BLOCK
    data = make_data(np.random.default_rng(0).normal(size=(rows, 4)), np.arange(rows) * 1.0)
    order = np.random.default_rng(1).permutation(rows)
    with pytest.MonkeyPatch.context() as patch:
        # That of the values takes blocks as well.
        patch.setattr(linear, "_order_of_rows", lambda X, y: order)
        peak = peak_memory(lambda: linear._standardize(data, None, rows))
    assert data.y.nbytes < peak < 1.5 * data.y.nbytes


@pytest.mark.parametrize("piece", [1, 7, 90, 1000])
def test_the_size_of_a_piece_changes_no_bit(monkeypatch, piece):
    data = alpha_tests.noisy_data(rows=90)
    expected = OlsModel().fit(data).result
    monkeypatch.setattr(linear, "_PIECE", piece)
    alpha_tests.assert_same_bits(OlsModel().fit(data).result, expected)


@pytest.mark.parametrize("place", ["X", "y"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_rows_that_are_not_finite_never_reach_the_order(monkeypatch, value, place):
    """No dataset can be made of them. If one is there anyway, a fit refuses it."""
    data = alpha_tests.noisy_data()
    parts = {"X": data.X.copy(), "y": data.y.copy()}
    parts[place][7] = value
    with pytest.raises(ValueError, match=f"{place} must be finite"):
        make_data(**parts)
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(data)}
    fields |= parts
    for name, values in fields.items():
        if isinstance(values, np.ndarray):
            fields[name] = freeze(values)
    broken = build_trusted(type(data), **fields)
    assert not np.isfinite(getattr(broken, place)).all()
    monkeypatch.setattr(linear, "_order_of_rows", lambda X, y: pytest.fail("sorted"))
    for make in ANY_ORDER.values():
        with pytest.raises(ValueError, match="must be finite, without NaN"):
            make().fit(broken)
    with pytest.raises(ValueError, match="must be finite, without NaN"):
        select_penalty(broken, (0.0, 1.0), validation_size=5)


WINDOWS = {
    "expanding": {},
    "rolling": {"mode": "rolling", "train_size": 75},
}


@pytest.mark.parametrize("embargo", [0, 11])
@pytest.mark.parametrize("window", list(WINDOWS))
def test_the_order_of_the_rows_stays_within_a_fit(monkeypatch, window, embargo):
    """Splits, embargo, validation tails and the order of predictions are those without
    it, and a fit puts no other rows in order than its own."""
    features, data = alpha_tests.inputs(alpha_tests.Table(alpha_tests.grid_columns()))
    schedule = alpha_tests.CausalSchedule(
        **alpha_tests.SCHEDULE, embargo=embargo, **WINDOWS[window]
    )
    make = lambda: SelectedRidgeModel(  # noqa: E731
        penalties=(0.0, 0.1), validation_size=10, embargo=embargo
    )
    calls, order_of_rows = [], linear._order_of_rows

    def ordered(X, y):
        order = order_of_rows(X, y)
        calls.append((X.copy(), y.copy(), order))
        return order

    monkeypatch.setattr(linear, "_order_of_rows", ordered)
    run = run_walk_forward(make, features, data, schedule)
    monkeypatch.setattr(linear, "_order_of_rows", lambda X, y: np.arange(len(X)))
    plain = run_walk_forward(make, features, data, schedule)

    assert len(run.folds) == len(plain.folds) > 5 and len(calls) == 2 * len(run.folds)
    for number, (fold, other) in enumerate(zip(run.folds, plain.folds)):
        block = features.take(slice(100 + 40 * number, 140 + 40 * number))
        rows = alpha_tests.expected_training_rows(
            data, block.source_indices[0], block.timestamps_ns[0], schedule
        )
        # The candidates are fitted to what was known before the tail within these.
        first = data.source_indices[rows[-10]]
        known = [i for i in rows if data.label_end_indices[i] + embargo < first]
        for (X, y, order), expected in zip(calls[2 * number :], (known, rows)):
            np.testing.assert_array_equal(X, data.X[expected])
            np.testing.assert_array_equal(y, data.y[expected])
            np.testing.assert_array_equal(np.sort(order), np.arange(len(expected)))
            assert (np.diff(order) < 0).any(), "the order should not be that in time"
        assert fold.n_train == other.n_train == len(rows)
        assert fold.train_mean == other.train_mean
        for signal in (fold.signal, other.signal):
            np.testing.assert_array_equal(signal.source_indices, block.source_indices)
            np.testing.assert_array_equal(signal.timestamps_ns, block.timestamps_ns)
        assert fold.model.result.penalty == other.model.result.penalty
        np.testing.assert_allclose(
            fold.signal.predictions, other.signal.predictions, rtol=1e-10, atol=1e-12
        )


def test_different_rows_have_different_keys():
    """Round numbers, which differ in few bits, and in every place of the row."""
    grid = np.arange(-20.0, 20)
    rows = np.stack(np.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
    for scale in (1.0, 2.0**-1074, 2.0**1000, 0.1):
        keys = linear._row_keys(rows[:, :2] * scale, rows[:, 2] * scale)
        assert len(np.unique(keys)) == len(rows)


@pytest.mark.parametrize("order", [[1, -1, 1, -1], [1, 1, -1, -1], [-1, -1, 1, 1]])
def test_the_largest_floats_in_any_order(order):
    """Some of their partial sums are beyond a float."""
    signs = np.repeat(order, 25)
    # The norm of all targets has to be a float, but not that of a column.
    for x, y in ((signs * 1e308, signs), (signs, signs * 1e307)):
        fit = OlsModel().fit(make_data(x[:, None], y)).result
        assert fit.rank == 1
        assert abs(fit.centres[0]) <= 100 * EPS * np.abs(x).max()
        assert abs(fit.level) <= 100 * EPS * np.abs(y).max()
        assert fit.weights[0] == pytest.approx(np.abs(y[0]), rel=1e-14)


# Underflow


TINY_ROWS = np.array([[1, 1, 1e-300], [-1, -1, 0], [0, 0, 1], [0, 0, -1], [0, 1e-300, 0]])


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("make", list(ANY_ORDER.values()), ids=list(ANY_ORDER))
@pytest.mark.parametrize("unit", [1.0, 1e-300, 1e-320])
def test_what_vanishes_is_no_error(unit, make, path):
    """Even if NumPy is told to raise one: next to a dropped direction, and for tiny
    columns and targets."""
    rng = np.random.default_rng(0)
    plain = rng.normal(size=(60, 2)) * [1, 1e-300]
    for X, y in ((TINY_ROWS, np.arange(5.0)), (plain, rng.normal(size=60))):
        data = make_data(X, y * unit)
        rows = len(X)
        expected, _ = fit_on(path, make, data, rows, stops=(rows - 1,))
        with np.errstate(all="raise"):
            model, _ = fit_on(path, make, data, rows, stops=(rows - 1,))
            model.predict(data.features)
        alpha_tests.assert_same_bits(model.result, expected.result)


@pytest.mark.parametrize("incremental", [False, True])
def test_runs_with_tiny_targets_raise_no_error(incremental):
    data = alpha_tests.noisy_data(sample_interval_ns=10)
    data = alpha_tests.replace_fields(data, y=data.y * 1e-310)
    schedule = alpha_tests.CausalSchedule(first_test=40, test_size=10, min_train_size=30)
    make = lambda: SelectedRidgeModel(penalties=(0.0, 1.0), validation_size=8)  # noqa: E731
    with np.errstate(all="raise"):
        run = run_walk_forward(
            make, data.features, data, schedule, incremental=incremental
        )
    assert [fold.n_train for fold in run.folds] == [39, 49]
    assert all(0 < abs(fold.train_mean) < 1e-308 for fold in run.folds)


# Columns next to the smallest floats


def lattice(rng, rows, columns, largest):
    """Small whole numbers, of which all are in the range of the least floats."""
    return rng.integers(-largest, largest + 1, (rows, columns)).astype(float)


TINY_COLUMNS = {
    "two values": (lambda rng: np.tile([0.0, 1.0], 20)[:, None], []),
    "one value differs": (lambda rng: np.eye(40)[:, :1], []),
    "complementary": (
        lambda rng: np.column_stack([np.tile([0.0, 1.0], 20), np.tile([1.0, 0.0], 20)]),
        [(1, 1)],
    ),
    "few values": (lambda rng: lattice(rng, 40, 3, 2), []),
    "with an offset": (lambda rng: lattice(rng, 40, 3, 2) + [1000, 0, -77], []),
    "more values": (lambda rng: lattice(rng, 40, 3, 10_000), []),
    "collinear": (
        lambda rng: lattice(rng, 40, 2, 5) @ [[1, 0, 1], [0, 1, 2]] + [0, 9, 0],
        [(1, 2, -1)],
    ),
}
"""Columns in units of the least float, and their combinations that are constant."""


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("penalty", [None, 0.0, 0.3])
@pytest.mark.parametrize("name", list(TINY_COLUMNS))
def test_columns_of_the_least_numbers(name, penalty, path):
    """Means and deviations are below the least number or have few digits, but weights
    do not depend on the unit. The independent solution is that for units of 1."""
    make_columns, combinations = TINY_COLUMNS[name]
    make = OlsModel if penalty is None else lambda: RidgeModel(penalty=penalty)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        whole = make_columns(rng)
        # Small enough for coefficients in the range of a float.
        y = (whole @ rng.normal(size=whole.shape[1]) + rng.normal(size=40)) * 1e-25
        data = make_data(whole * LEAST, y)
        assert (data.X / LEAST == whole).all()
        exact = make_oracles.Standardized(whole, y * 1e25)
        dropped = [exact.direction("raw", vector) for vector in combinations]
        basis = make_oracles.orthogonal_complement(dropped, whole.shape[1])
        weights = np.array(exact.solve(basis, penalty or 0)) * 1e-25
        exact.level *= Fraction(1e-25)
        predictions = np.array(exact.predict(weights.tolist(), whole))
        kappa = independent_condition(whole, y * 1e25, combinations)
        model, rereads = fit_on(path, make, data, 40, stops=(20, 30))
        fit = model.result
        assert fit.rank == len(basis) and rereads == (path == "incremental")
        assert_within_table(model, data.features, kappa, weights, predictions, y)
        slopes = [
            float(Fraction(weight) / Fraction(scale) / Fraction(LEAST))
            for weight, scale in zip(weights.tolist(), exact.scales)
        ]
        size = np.abs(slopes).max()
        np.testing.assert_allclose(
            fit.coefficients, slopes, rtol=1e-10, atol=1e-12 * size
        )
        # These are rounded to the numbers that there are.
        for ours, scale in zip(fit.scales.tolist(), exact.scales):
            assert ours == max(round(scale), 1) * LEAST
        for ours, mean in zip(fit.centres.tolist(), exact.means):
            assert abs(Fraction(ours) / Fraction(LEAST) - mean) <= Fraction(1, 2)
        assert pickle.loads(pickle.dumps(model)).result.scales.tobytes() == (
            fit.scales.tobytes()
        )


@pytest.mark.parametrize("path", PATHS)
def test_the_smallest_slope_of_the_least_numbers(path):
    """The reproducer: the slope was half of what it is, or the rank was 2."""
    x = np.array([0.0, LEAST] * 4)
    for X, slopes in ((x[:, None], [1e300]), (np.c_[x, LEAST - x], [5e299, -5e299])):
        data = make_data(X, x * 1e300)
        model, _ = fit_on(path, OlsModel, data, 8, stops=(5,))
        fit = model.result
        assert fit.rank == 1
        np.testing.assert_allclose(fit.coefficients, slopes, rtol=1e-14)
        expected = 0.0 if X.shape[1] == 1 else x[1] * 5e299
        assert fit.intercept == pytest.approx(expected, rel=1e-14, abs=1e-38)
        predictions = model.predict(data.features).predictions
        np.testing.assert_allclose(predictions, data.y, rtol=1e-14, atol=1e-38)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("exponent", [-1060, -1000, -903, -897])
def test_the_unit_of_a_column_changes_no_weight(exponent, path):
    """On both sides of 2^-900, next to a column of ordinary size."""
    rng = np.random.default_rng(3)
    X = np.round(rng.normal(size=(60, 2)) * 64) / 16
    y = X[:, 0] - X[:, 1] + rng.normal(size=60)
    y *= 1e-30
    expected = OlsModel().fit(make_data(X, y)).result
    scaled = X * [2.0**exponent, 1]
    assert (np.ldexp(scaled[:, 0], -exponent) == X[:, 0]).all()
    model, _ = fit_on(path, OlsModel, make_data(scaled, y), 60, stops=(30,))
    np.testing.assert_allclose(model.result.weights, expected.weights, rtol=1e-13)
    predictions = model.predict(make_data(scaled, y).features).predictions
    np.testing.assert_allclose(
        predictions, expected.level + (X - expected.centres) @ expected.coefficients,
        rtol=1e-11, atol=1e-42,
    )  # fmt: skip


def test_a_scale_stands_for_all_that_round_to_it():
    same = linear._same_slope
    # 3 units stand for 2.5 to 3.5 of them.
    for factor, fine in ((2.49, False), (2.51, True), (3.49, True), (3.51, False)):
        assert same(1e-20 / (factor * LEAST), 1e-20, 3 * LEAST, 8) == fine
    # The least one also stands for less, down to the least deviation of so many rows,
    # but not for more than 1.5.
    for rows in (2, 3, 8, 1000, 10**6):
        least = math.sqrt(rows - 1) / rows
        for factor, fine in (
            (least * (1 - 1e-12), False),
            (least, True),
            (1.49, True),
            (1.51, False),
        ):
            slope = float(Fraction(1e-20) / (Fraction(factor) * Fraction(LEAST)))
            assert same(slope, 1e-20, LEAST, rows) == fine
    # Next to an ordinary scale, this is nothing.
    assert not same(1.0, 1.0 + 1e-12, 1.0, 8)


def test_a_weight_that_vanished_next_to_the_least_scale():
    """It was at most half the least float, for a deviation of at least sqrt(7) / 8."""
    most = 0.5 / (math.sqrt(7) / 8)
    for sign in (-1, 1):
        assert linear._same_slope(sign * most * (1 - 1e-12), 0.0, LEAST, 8)
        assert not linear._same_slope(sign * most * (1 + 1e-12), 0.0, LEAST, 8)
    # With more rows, there are smaller deviations.
    assert linear._same_slope(2 * most, 0.0, LEAST, 100)


def test_the_least_deviation_by_trying_all_columns():
    """Of small whole numbers that are not all equal, in units of the least float."""
    for rows in (2, 3, 4, 5):
        variances = {
            Fraction(sum(n * n for n in x), rows) - Fraction(sum(x), rows) ** 2
            for x in itertools.product(range(4), repeat=rows)
        }
        assert min(variances - {0}) == Fraction(rows - 1, rows**2)


@pytest.mark.parametrize("rows", [2, 3, 8, 1000])
def test_fits_with_the_least_deviation_and_none_beyond(rows):
    """One value differs, so the deviation is the least there is."""
    x = np.zeros(rows)
    x[rows // 2] = LEAST
    for unit in (1e300, 1e10, 1.0, 0.7):
        # The last of these have targets that are least floats themselves.
        y = x * unit if unit > 1 else np.round(x / LEAST) * LEAST
        fit = OlsModel().fit(make_data(x[:, None], y)).result
        assert fit.scales[0] == LEAST and fit.rank == 1
        assert fit.coefficients[0] == pytest.approx(max(unit, 1), rel=1e-13)
        dataclasses.replace(fit)
    fit = OlsModel().fit(make_data(x[:, None], x * 1e300)).result
    changes = [
        {"weights": np.zeros(1)},
        {"weights": np.array([1e-300])},
        {"weights": fit.weights * (1 - 1e-12)},
        {"coefficients": np.array([1e308])},
        {"coefficients": fit.coefficients * (1 + 1e-12)},
    ]
    for change in changes:
        with pytest.raises(ValueError, match="weights / scales"):
            dataclasses.replace(fit, **change)


def test_more_rows_than_there_can_be():
    """The reproducer: the least deviation of so many rows raised OverflowError."""
    x = np.zeros(8)
    x[4] = LEAST
    fit = OlsModel().fit(make_data(x[:, None], x * 1e300)).result
    assert fit.scales[0] == LEAST
    assert dataclasses.replace(fit, n_obs=2**63 - 1).n_obs == 2**63 - 1
    for rows in (2**63, 10**309, 10**400):
        with pytest.raises(ValueError, match="n_obs must be at most"):
            dataclasses.replace(fit, n_obs=rows)
