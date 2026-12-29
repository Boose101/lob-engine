"""Writes golden.json: what the models returned at the baseline commit.

RFC 0004, appendix B (Done 1) and G7. The 20 datasets are well-conditioned, so the
rules for the rank and the penalty that RFC 0004 introduces must not change them.

The data are not stored, only their seeds and hashes. The results come from the
baseline code. So this script refuses to run with any other version of it, as that
would replace the golden values by those of the code they are there to check. That
takes a copy of the old sources, with the built extension module in it:

    git archive 45f1fcf python | tar -x -C COPY
    cp python/lob_engine/_core*.so COPY/python/lob_engine
    PYTHONPATH=COPY/python OPENBLAS_NUM_THREADS=1 uv run --no-sync python \\
        tests/fixtures/rfc0004-oracles/make_golden.py [--out FILE]
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import lob_engine.alpha
from lob_engine.alpha import (
    AlphaDataset,
    CausalSchedule,
    FeatureSpec,
    OlsModel,
    RidgeModel,
    SelectedRidgeModel,
    run_walk_forward,
    select_penalty,
)

GOLDEN = Path(__file__).with_name("golden.json")
SEED = 20261229
DATASETS = 20
HELD_OUT = 12
"""Rows that the last fold predicts."""
RCOND = 1e-10
"""The explicit cutoff, far below all singular values here."""
LARGEST_KAPPA = 1e3
"""Up to which the tolerance table of RFC 0004 calls a matrix well-conditioned."""

BASELINE = "45f1fcf"
SOURCES = {
    "_validation.py": "41367d5c8a55bd3ac66b050d2bb37df28bbd341cb243bc1e97b8d4920507063f",
    "alpha/__init__.py": "01a7d02bcce6beb3a99ee26876f8c64527e567db3867cdf2f27af83858d13c77",
    "alpha/dataset.py": "ef84b5b8a95c6d154694b09694e33df474e15a016fd55bbe4cc27d8dba5768fd",
    "alpha/linear.py": "5f631368ea36efc63e905cfb953f8704e642d3a1fb2fcbcd1e6c75d636cdffdc",
    "alpha/types.py": "c7aa8a9b0afb1fbf0e937dab643cb50def2434bbe625f3741d79b0d749d3db2c",
    "alpha/walk_forward.py": "ae3c43b2db1a45e31ffd36a957278456ffe4514472f18969073f6d5836a70160",
}
"""SHA-256 of the files in `lob_engine` that the models consist of, at the baseline
commit. That is all of `alpha`, and what validates, stores and pickles the results."""

GRID_WITH_ZERO = (0.0, 1e-4, 1e-2, 1.0, 100.0)


def is_baseline(folder=None):
    """Whether the models are those of the baseline commit; by default, those that are
    imported, otherwise the ones in a folder of the package."""
    folder = folder or Path(lob_engine.alpha.__file__).parents[1]
    return all(
        (folder / name).is_file()
        and hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
        for name, digest in SOURCES.items()
    )


def blas_kernel():
    """Name of the OpenBLAS kernel that a process like this one uses."""
    run = subprocess.run(
        [sys.executable, "-c", "import numpy"],
        env=os.environ | {"OPENBLAS_VERBOSE": "2"},
        capture_output=True,
        text=True,
        check=True,
    )
    names = [
        line.removeprefix("Core:").strip()
        for line in (run.stdout + run.stderr).splitlines()
        if line.startswith("Core:")
    ]
    return names[0] if names else "unknown"


def digest(*arrays):
    """SHA-256 of the values, in the order of rows."""
    total = hashlib.sha256()
    for values in arrays:
        total.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
    return total.hexdigest()


def make_arrays(number):
    """Rows to train on, X and y. X and y have one row that is left out because its
    label is not known in time, and the held-out rows after it.

    Only elementwise operations, so that no BLAS kernel has an influence.
    """
    rng = np.random.default_rng([SEED, number])
    rows, columns = int(rng.integers(200, 2_001)), int(rng.integers(2, 17))
    if number < 2:
        # Both ends of both ranges.
        rows, columns = ((200, 16), (2_000, 2))[number]
    total = rows + 1 + HELD_OUT
    # A common part correlates the columns, more in some datasets than in others.
    common = rng.normal(size=total) * rng.uniform(0, 8)
    signs = rng.choice([-1.0, 1.0], size=columns)
    standard = rng.normal(size=(total, columns)) + common[:, None] * signs
    slopes = rng.normal(size=columns)
    y = rng.normal(size=total) * rng.uniform(0.5, 4) + rng.normal() * 3
    for column in range(columns):
        y += standard[:, column] * slopes[column]
    scales = 2.0 ** rng.integers(-10, 11, size=columns)
    X = (standard + rng.normal(size=columns) * 100) * scales
    return rows, X, y


def make_dataset(X, y):
    rows = np.arange(len(X))
    return AlphaDataset(
        X=X,
        y=y,
        timestamps_ns=rows * 10,
        source_indices=rows,
        label_end_indices=rows + 1,
        label_end_timestamps_ns=(rows + 1) * 10,
        feature_names=("ofi_l1", *(f"x{n}" for n in range(2, X.shape[1] + 1))),
        spec=FeatureSpec(
            extracted_depth=1,
            selected_depth=1,
            target="midprice",
            horizon_steps=1,
            sample_interval_ns=10,
        ),
    )


def penalty_grids(stored=None):
    """The grids of selected ridge. The last digit of a power can depend on the
    processor, so tests take the grids from the golden file."""
    if stored is not None:
        return {name: tuple(grid) for name, grid in stored.items()}
    return {
        "with_zero": GRID_WITH_ZERO,
        "logspace_20": tuple(np.logspace(-6, 3, 20).tolist()),
    }


def make_models(rows, grids):
    """Functions that return a new model, by name."""
    size = rows // 10
    models = {
        "ols_qr": lambda: OlsModel(solver="qr"),
        "ols_svd": lambda: OlsModel(solver="svd"),
        "ols_qr_rcond": lambda: OlsModel(solver="qr", rcond=RCOND),
        "ols_svd_rcond": lambda: OlsModel(solver="svd", rcond=RCOND),
        "ridge_0.01": lambda: RidgeModel(penalty=0.01),
        "ridge_1": lambda: RidgeModel(penalty=1.0),
    }
    for name, grid in grids.items():
        models[f"selected_{name}"] = lambda grid=grid: SelectedRidgeModel(
            penalties=grid, validation_size=size
        )
    return models


def last_fold(make_model, data, rows, incremental):
    """The last of three folds, which trains on `rows` rows."""
    size, start = rows // 4, rows + 1
    schedule = CausalSchedule(
        first_test=start - 2 * size, test_size=size, min_train_size=1
    )
    run = run_walk_forward(
        make_model, data.features, data, schedule, incremental=incremental
    )
    fold = run.folds[-1]
    assert len(run.folds) == 3 and fold.n_train == rows
    return fold


def describe(fold):
    """What is recorded of a fold, and the ratio of its singular values."""
    fit, singular = fold.model.result, fold.model.result.singular_values
    return {
        "rank": fit.rank,
        "penalty": fit.penalty,
        "intercept": fit.intercept,
        "weights": fit.weights.tolist(),
        "coefficients": fit.coefficients.tolist(),
        "predictions": fold.signal.predictions.tolist(),
    }, float(singular[0] / singular[-1])


def run_dataset(number, grids):
    """Everything that is recorded of one dataset."""
    rows, X, y = make_arrays(number)
    data, kappa, results = make_dataset(X, y), 0.0, {}
    for name, make_model in make_models(rows, grids).items():
        results[name] = {}
        for path, incremental in (("from_scratch", False), ("incremental", True)):
            fold = last_fold(make_model, data, rows, incremental)
            results[name][path], ratio = describe(fold)
            kappa = max(kappa, ratio)
    return {
        "number": number,
        "seed": [SEED, number],
        "rows": rows,
        "columns": X.shape[1],
        "validation_size": rows // 10,
        "kappa": kappa,
        "sha256": digest(X, y),
        "results": results,
    }


def check_selections(entry, grids):
    """The winners must also win by the tie rule of RFC 0004, or the golden values
    would forbid what it asks for."""
    rows, X, y = make_arrays(entry["number"])
    data, size = make_dataset(X, y).take(slice(0, rows)), entry["validation_size"]
    known = y[: rows - size - 1]
    unit = math.sqrt(X.shape[1] + 1) * np.finfo(float).eps
    floor = 8 * unit * math.sqrt(np.square(known).mean())
    for name, grid in grids.items():
        errors = select_penalty(data, grid, validation_size=size).errors
        limit = max(min(errors.values()) * math.sqrt(1 + 1e-12), floor)
        winner = max(penalty for penalty, error in errors.items() if error <= limit)
        assert winner == entry["results"][f"selected_{name}"]["from_scratch"]["penalty"]


def make_golden():
    grids = penalty_grids()
    entries = [run_dataset(number, grids) for number in range(DATASETS)]
    for entry in entries:
        assert entry["kappa"] <= LARGEST_KAPPA
        for paths in entry["results"].values():
            assert {fold["rank"] for fold in paths.values()} == {entry["columns"]}
            assert len({fold["penalty"] for fold in paths.values()}) == 1
        check_selections(entry, grids)
    about = {
        "description": "Last folds of walk-forward runs on well-conditioned data",
        "commit": BASELINE,
        "sources_sha256": SOURCES,
        "seed": SEED,
        "numpy": np.__version__,
        "openblas_kernel": blas_kernel(),
        "blas_threads": 1,
        "rcond": RCOND,
        "penalty_grids": grids,
        "held_out": HELD_OUT,
        "tolerance": {
            "rank": "exact",
            "penalty": "exact",
            "weights": {"rtol": 1e-10, "atol_of_largest": 1e-12},
            "predictions": {"rtol": 1e-10, "atol_of_largest": 1e-12},
        },
    }
    return {"metadata": about, "datasets": entries}


def write(content, path):
    """One line for the metadata and one for each dataset."""
    line = lambda value: json.dumps(value, allow_nan=False, separators=(",", ":"))  # noqa: E731
    datasets = ",\n".join(line(entry) for entry in content["datasets"])
    path.write_text(
        f'{{"metadata":{line(content["metadata"])},\n"datasets":[\n{datasets}\n]}}\n'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=GOLDEN)
    out = parser.parse_args().out
    if not is_baseline():
        sys.exit(f"golden values can only be made with the models of {BASELINE}")
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        sys.exit("set OPENBLAS_NUM_THREADS=1: threads can change the last digits")
    write(make_golden(), out)


if __name__ == "__main__":
    main()
