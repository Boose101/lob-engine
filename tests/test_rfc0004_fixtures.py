"""The committed fixtures of RFC 0004: complete, consistent and reproducible.

`golden.json` has what the models returned at the baseline commit, and
`oracles.json` has solutions that were computed without the package. Here, the
models are only compared with the golden values, and with themselves for other orders
of the golden rows.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

import lob_engine
import test_phase3_alpha as alpha_tests
from lob_engine.alpha import linear, select_penalty

FOLDER = Path(__file__).parent / "fixtures" / "rfc0004-oracles"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


make_golden = load_script("make_golden")
make_oracles = load_script("make_oracles")
GOLDEN = json.loads((FOLDER / "golden.json").read_text())
ORACLES = json.loads((FOLDER / "oracles.json").read_text())
SOLUTIONS, HIGH_2, HIGH_3 = (ORACLES[key] for key in ("solutions", "high_2", "high_3"))


# Golden values


def test_the_golden_metadata():
    about = GOLDEN["metadata"]
    assert about["commit"] == "45f1fcf" and about["seed"] == 20261229
    assert about["numpy"] and about["openblas_kernel"] and about["blas_threads"] == 1
    assert about["sources_sha256"] == make_golden.SOURCES
    grids = about["penalty_grids"]
    assert 0 in grids["with_zero"]
    np.testing.assert_allclose(grids["logspace_20"], np.logspace(-6, 3, 20), rtol=1e-14)


def test_the_golden_datasets_cover_the_ranges():
    entries = GOLDEN["datasets"]
    assert [entry["number"] for entry in entries] == list(range(20))
    rows, columns = ([entry[key] for entry in entries] for key in ("rows", "columns"))
    assert min(rows) == 200 and max(rows) == 2_000
    assert min(columns) == 2 and max(columns) == 16
    assert all(1 <= entry["kappa"] <= 1e3 for entry in entries)


@pytest.mark.parametrize("entry", GOLDEN["datasets"], ids=lambda e: str(e["number"]))
def test_golden_values(entry):
    """The data have the same bits, and the models still give the same results."""
    rows, X, y = make_golden.make_arrays(entry["number"])
    assert X.shape == (rows + 1 + make_golden.HELD_OUT, entry["columns"])
    assert rows == entry["rows"] and make_golden.digest(X, y) == entry["sha256"]
    grids = make_golden.penalty_grids(GOLDEN["metadata"]["penalty_grids"])
    results = make_golden.run_dataset(entry["number"], grids)["results"]
    assert results.keys() == entry["results"].keys()
    tolerance = GOLDEN["metadata"]["tolerance"]
    for name, paths in entry["results"].items():
        assert paths.keys() == {"from_scratch", "incremental"}
        for path, expected in paths.items():
            ours = results[name][path]
            assert (ours["rank"], ours["penalty"]) == (
                expected["rank"],
                expected["penalty"],
            )
            assert len(expected["weights"]) == len(expected["coefficients"])
            assert len(expected["weights"]) == entry["columns"]
            assert len(expected["predictions"]) == make_golden.HELD_OUT
            # Coefficients are weights in other units, and so have their tolerance.
            for key in ("weights", "predictions", "coefficients"):
                allowed = tolerance["weights" if key == "coefficients" else key]
                largest = np.abs(expected[key]).max()
                np.testing.assert_allclose(
                    ours[key],
                    expected[key],
                    rtol=allowed["rtol"],
                    atol=allowed["atol_of_largest"] * largest,
                )
            # The intercept is a prediction, for features of 0.
            allowed = tolerance["predictions"]
            size = max(abs(expected["intercept"]), np.abs(expected["predictions"]).max())
            assert ours["intercept"] == pytest.approx(
                expected["intercept"], rel=allowed["rtol"], abs=allowed["rtol"] * size
            )


def in_another_order(X, y, count, seed):
    """The first `count` rows in a random order, then the others. Zeros among the
    former get the other sign for seed 0."""
    order = np.arange(len(X))
    order[:count] = np.random.default_rng(seed).permutation(count)
    X, y = X[order], y[order]
    if seed == 0:
        for values in (X[:count], y[:count]):
            values[values == 0] *= -1.0
    return make_golden.make_dataset(X, y)


def bits_of_fit(model, data, rows, features):
    """All numbers of a fit to the first rows, and what it predicts."""
    fit = model.fit(data.take(slice(0, rows))).result
    arrays = (fit.weights, fit.coefficients, fit.centres, fit.scales, fit.singular_values)
    numbers = [fit.intercept, fit.level, fit.penalty]
    values = (*arrays, np.array(numbers), model.predict(features).predictions)
    return fit.rank, *(value.tobytes() for value in values)


def bits_of_selection(data, rows, grid, size):
    """All numbers of a selection, and whether its rank or penalty is ambiguous."""
    selection, decomposition = linear._select(
        data, rows, grid, size, 0, lambda known: linear._decompose(data, None, known)
    )
    public = select_penalty(data.take(slice(0, rows)), grid, validation_size=size)
    flags = decomposition.ambiguous_rank, decomposition.ambiguous_penalty
    numbers = (
        [one.penalty, one.noise_floor, *one.errors, *one.errors.values()]
        for one in (selection, public)
    )
    return flags, *(np.array(values).tobytes() for values in numbers)


@pytest.mark.parametrize("entry", GOLDEN["datasets"], ids=lambda e: str(e["number"]))
def test_golden_datasets_have_the_same_bits_in_any_order(entry):
    """From scratch, whatever the BLAS kernel: nothing here is a stored result. These
    data have no zeros so far, whose signs are exchanged too if there are any."""
    rows, X, y = make_golden.make_arrays(entry["number"])
    size = entry["validation_size"]
    # Rows whose label is known before the validation tail. Only these are in another
    # order if there is a selection, because the tail consists of the last rows.
    known = rows - size - 1
    grids = make_golden.penalty_grids(GOLDEN["metadata"]["penalty_grids"])
    models = make_golden.make_models(rows, grids)
    features = make_golden.make_dataset(X, y).features

    def results(all_rows, known_rows):
        """With the rows of a fit, and of a selection, in the orders given."""
        found = {
            name: bits_of_fit(
                make(),
                known_rows if name.startswith("selected") else all_rows,
                rows,
                features,
            )
            for name, make in models.items()
        }
        for rcond in (None, make_golden.RCOND):
            decomposition = linear._decompose(all_rows, rcond, rows)
            found[f"ambiguous rank, {rcond}"] = decomposition.ambiguous_rank
        for name, grid in grids.items():
            found[f"selection {name}"] = bits_of_selection(known_rows, rows, grid, size)
        return found

    def triangle(data):
        """If the rows are reduced in the order they have."""
        return linear._decompose(data, None, rows, _canonical=False)._R.tobytes()

    given = make_golden.make_dataset(X, y)
    expected, triangles = results(given, given), {triangle(given)}
    for seed in range(3):
        all_rows, known_rows = (
            in_another_order(X, y, count, seed) for count in (rows, known)
        )
        assert results(all_rows, known_rows) == expected
        triangles.add(triangle(all_rows))
    assert len(triangles) > 1, "the orders should matter"


def baseline_package(folder):
    """The sources of the baseline commit, with the extension that is in use. Skips the
    test if the history does not have that commit, as in a shallow clone."""
    root, archive = Path(__file__).parents[1], folder / "baseline.tar"
    command = ["git", "archive", "-o", archive, make_golden.BASELINE, "python"]
    try:
        run = subprocess.run(command, cwd=root, capture_output=True)
    except FileNotFoundError:
        pytest.skip("git is not installed")
    if run.returncode:
        pytest.skip("the baseline commit is not in the history")
    with tarfile.open(archive) as files:
        files.extractall(folder, filter="data")
    package = folder / "python" / "lob_engine"
    shutil.copy(lob_engine._core.__file__, package)
    return package


def test_golden_values_have_the_same_bits(tmp_path):
    """With the code, the NumPy and the BLAS kernel that they were made with."""
    about = GOLDEN["metadata"]
    if (np.__version__, make_golden.blas_kernel()) != (
        about["numpy"],
        about["openblas_kernel"],
    ):
        pytest.skip("made with another NumPy or BLAS kernel")
    package, path = baseline_package(tmp_path), tmp_path / "golden.json"
    assert make_golden.is_baseline(package) and not make_golden.is_baseline()
    subprocess.run(
        [sys.executable, FOLDER / "make_golden.py", "--out", path],
        env=os.environ | {"OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(package.parent)},
        check=True,
    )
    assert path.read_bytes() == (FOLDER / "golden.json").read_bytes()


def test_the_hashes_cover_all_that_the_models_use(tmp_path):
    """Each source that is changed or missing makes it another version."""
    package = baseline_package(tmp_path)
    used = {f"alpha/{path.name}" for path in (package / "alpha").glob("*.py")}
    assert set(make_golden.SOURCES) == used | {"_validation.py"}
    for name in make_golden.SOURCES:
        source = package / name
        text = source.read_bytes()
        assert make_golden.is_baseline(package)
        source.write_bytes(text + b"#")
        assert not make_golden.is_baseline(package)
        source.unlink()
        assert not make_golden.is_baseline(package)
        source.write_bytes(text)


def test_golden_values_are_only_made_from_the_baseline(monkeypatch, tmp_path):
    path = tmp_path / "golden.json"
    monkeypatch.setattr(sys, "argv", ["make_golden.py", "--out", str(path)])
    monkeypatch.setitem(make_golden.SOURCES, "alpha/linear.py", "0" * 64)
    with pytest.raises(SystemExit, match="45f1fcf"):
        make_golden.main()
    assert not path.exists()


# Independent solutions


def test_the_oracles_have_the_same_bits():
    """On every BLAS kernel, because none is used."""
    again = make_oracles.make_oracles()
    again["metadata"]["numpy"] = ORACLES["metadata"]["numpy"]
    # As text, which tells -0.0 from 0.0.
    assert json.dumps(again) == json.dumps(ORACLES)


def test_the_oracles_do_not_use_the_package():
    text = (FOLDER / "make_oracles.py").read_text()
    assert "lob_engine" not in text and "linalg" not in text


def test_the_oracles_merge_equal_columns_and_no_others():
    """Multiples of a column are the same once they are standardized, but they are not
    the same column, and the models do not merge them either."""
    x, z = np.random.default_rng(0).integers(-9, 10, size=(2, 40)).astype(float)
    data = make_oracles.Standardized(np.column_stack([x, 2 * x, z, x, 0 * x, z]), z)
    assert data.Z[0] == data.Z[1] == data.Z[3]
    # Numbers of the varying columns, of which there are five.
    assert data.equal_columns() == [[0, 3], [1], [2, 4]]
    assert data.expected_rank(None)[0] == 2
    signed = make_oracles.Standardized(np.array([[0.0, -0.0], [1, 1], [2, 2]]), z[:3])
    assert signed.equal_columns() == [[0, 1]]


@pytest.mark.parametrize("name", list(SOLUTIONS))
def test_solutions_are_complete(name):
    entry, fixture = SOLUTIONS[name], make_oracles.FIXTURES[name]()
    rows, columns = entry["shape"]
    assert fixture.X.shape == (rows + entry["held_out"], columns)
    assert make_oracles.digest(fixture.X, fixture.y) == entry["sha256"]
    assert entry["seed"] and entry["method"] and len(entry["offsets"]) == columns
    varying = np.ptp(fixture.X[:rows], axis=0) > 0
    for case in entry["cases"]:
        assert len(case["weights"]) == len(case["coefficients"]) == columns
        assert len(case["predictions"]) == entry["held_out"]
        assert case["rank"] == varying.sum() - len(case["dropped"])
        assert not np.array(case["weights"])[~varying].any()
        assert case["kappa"] >= 1
        for key in ("weights", "predictions"):
            allowed = case["tolerance"][key]
            assert 0 < allowed["rtol"] <= 1e-3 and allowed["atol"] > 0


@pytest.mark.parametrize("name", list(SOLUTIONS))
def test_solutions_are_optimal(name):
    """Within the directions that count, the gradient of the objective is 0, and the
    weights have no part in the others."""
    entry, fixture = SOLUTIONS[name], make_oracles.FIXTURES[name]()
    rows = entry["shape"][0]
    X, y = fixture.X[:rows], fixture.y[:rows]
    scales = np.array(entry["scales"])
    Z = (X - X.mean(axis=0)) / scales
    Z -= Z.mean(axis=0)
    Z[:, np.ptp(X, axis=0) == 0] = 0
    for case in entry["cases"]:
        weights = np.array(case["weights"])
        size = max(np.linalg.norm(weights), np.linalg.norm(y - y.mean()) / rows**0.5)
        gradient = Z.T @ (y - y.mean() - Z @ weights) / rows - case["penalty"] * weights
        dropped = [
            np.array(vector["columns"]) * (scales if vector["unit"] == "raw" else 1)
            for vector in case["dropped"]
        ]
        if dropped:
            basis = np.linalg.qr(np.transpose(dropped))[0]
            assert np.abs(basis.T @ weights).max() <= 1e-12 * size
            gradient -= basis @ (basis.T @ gradient)
        # An error of the weights counts by up to the number of columns, plus the
        # penalty.
        allowed = 1e-11 * size * (len(weights) + case["penalty"])
        assert np.abs(gradient).max() <= allowed


def test_the_rank_of_repeated_singular_values():
    X, y = alpha_tests.repeated_singular_values()[:2]
    ours = make_oracles.high_2(**make_oracles.HIGH_2["original"])
    assert ours[0].tobytes() == X[:128].tobytes() and ours[1].tobytes() == y[:128].tobytes()
    assert set(HIGH_2) == {"original", "perturbed", "denominator_4095"}
    assert len({entry["sha256"] for entry in HIGH_2.values()}) == 3
    for entry in HIGH_2.values():
        assert entry["shape"] == [128, 4] and entry["rank"] == 3


@pytest.mark.parametrize("name, penalty", [("tail_at_the_mean", 100), ("tail_of_zeros", 1)])
def test_the_penalties_at_the_noise_floor(name, penalty):
    X, y, horizon = getattr(alpha_tests, name)()[:3]
    plain = make_oracles.HIGH_3[name]()
    assert plain.x.tobytes() == X[:, 0].tobytes() and plain.y.tobytes() == y.tobytes()
    assert plain.horizon == horizon
    entries = [entry for entry in HIGH_3 if entry["reproducer"] == name]
    offsets = {(entry["feature_offset"], entry["target_offset"]) for entry in entries}
    assert offsets == {(0, 0), (1e4, 0), (1e4, 1e4), (1e6, 0), (1e6, 1e4)}
    for entry in entries:
        assert entry["expected_penalty"] == penalty and not entry["ambiguous"]
        # The candidates are fitted to the rows whose label is known before the tail.
        tail = entry["training_rows"] - entry["validation_size"]
        assert entry["fitted_rows"] == tail - entry["horizon"]
