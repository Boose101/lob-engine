"""How the cost of a walk-forward run grows with the number of rows.

    uv run python benchmarks/walk_forward_scaling.py [--rows 200000] [--features 8]
                                                     [--block 5000]

Runs a quarter, a half and all of `--rows`, with blocks of a fixed size, and three
kinds of runs: an expanding window with incremental fits, which are experimental and
have to be asked for (RFC 0003 section 1.9); the same window fitted from scratch for
every block, which is the default; and a rolling window. For each it prints:

- seconds: time of the run, measured without tracing.
- payload MB: size of the training data the fits had to go through. It is calculated,
  not measured, over the blocks that were fitted. From scratch, every fit gets a copy
  of its training rows, which is `n_train * (8 * features + 40)` bytes. Incremental
  fits copy a row only into a buffer, `8 * (features + 1)` bytes, once per run and once
  more to select a penalty (an upper bound, since those rows end earlier).
- peak MB: peak traced allocations above the input baseline, in a second run with
  tracemalloc. That covers Python and the arrays of NumPy, but not the workspace of
  LAPACK or what the allocator holds in reserve, so it is not the memory of the process.

The data are random numbers.
"""

import argparse
import time
import tracemalloc
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import numpy as np

from lob_engine.alpha import (
    AlphaDataset,
    AlphaModel,
    CausalSchedule,
    FeatureMatrix,
    FeatureSpec,
    OlsModel,
    SelectedRidgeModel,
    WalkForwardResult,
    run_walk_forward,
)

HORIZON = 20
STEP = 1_000


class Window(NamedTuple):
    mode: Literal["expanding", "rolling"]
    incremental: bool


WINDOWS = {
    "incremental": Window("expanding", True),
    "from scratch": Window("expanding", False),
    "rolling": Window("rolling", False),
}


def make_inputs(rows: int, columns: int) -> tuple[FeatureMatrix, AlphaDataset]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(rows, columns))
    y = X[:, 0] + rng.normal(size=rows)
    numbers = np.arange(rows)
    data = AlphaDataset(
        X=X,
        y=y,
        timestamps_ns=numbers * STEP,
        source_indices=numbers,
        label_end_indices=numbers + HORIZON,
        label_end_timestamps_ns=(numbers + HORIZON) * STEP,
        feature_names=("ofi_l1", *(f"x{column}" for column in range(1, columns))),
        spec=FeatureSpec(
            extracted_depth=1,
            selected_depth=1,
            target="midprice",
            horizon_steps=HORIZON,
            sample_interval_ns=STEP,
        ),
    )
    return data.features, data


def parse_options(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cost of walk-forward runs")
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--features", type=int, default=8)
    parser.add_argument("--block", type=int, default=5_000)
    options = parser.parse_args(arguments)
    if options.features < 1:
        parser.error("--features must be at least 1")
    # Half of the first training set has to be enough to fit all features.
    smallest = 2 * (options.features + 2 * HORIZON + 2)
    if options.block < smallest:
        parser.error(f"--block must be at least {smallest} for these features")
    # The smallest run has a quarter of the rows and tests from row 2 * block on.
    if options.rows // 4 <= 2 * options.block:
        needed = 4 * (2 * options.block + 1)
        parser.error(f"--rows must be at least {needed} for blocks of {options.block}")
    return options


def payload(result: WalkForwardResult, incremental: bool, passes: int) -> int:
    """Calculated bytes of training data; see above. Skipped blocks have none."""
    fitted = [fold.n_train for fold in result.folds if fold.model is not None]
    columns = len(result.feature_names)
    if incremental:
        return passes * max(fitted, default=0) * 8 * (columns + 1)
    return sum(fitted) * (8 * columns + 40)


def main(arguments: Sequence[str] | None = None) -> None:
    options = parse_options(arguments)
    block, columns = options.block, options.features
    models: dict[str, tuple[Callable[[], AlphaModel], int]] = {
        "ols": (OlsModel, 1),
        "selected_ridge": (
            lambda: SelectedRidgeModel(
                penalties=(0.0, 0.01, 0.1, 1.0),
                validation_size=block // 2,
                embargo=HORIZON,
            ),
            2,
        ),
    }
    print(f"{columns} features, blocks of {block} rows, rolling window of {4 * block}")
    header = ("model", "fits", "rows", "blocks", "seconds", "payload MB", "peak MB")
    print("{:15}{:13}{:>9}{:>8}{:>9}{:>12}{:>9}".format(*header))
    for name, (make, passes) in models.items():
        for fits, (mode, incremental) in WINDOWS.items():
            for rows in (options.rows // 4, options.rows // 2, options.rows):
                inputs = make_inputs(rows, columns)
                schedule = CausalSchedule(
                    first_test=2 * block,
                    test_size=block,
                    min_train_size=block,
                    mode=mode,
                    train_size=4 * block if mode == "rolling" else None,
                )
                started = time.perf_counter()
                result = run_walk_forward(
                    make, *inputs, schedule, incremental=incremental
                )
                seconds = time.perf_counter() - started
                # A second run, because tracing slows it down.
                tracemalloc.start()
                run_walk_forward(make, *inputs, schedule, incremental=incremental)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                size = payload(result, incremental, passes)
                print(
                    f"{name:15}{fits:13}{rows:9}{len(result.folds):8}{seconds:9.2f}"
                    f"{size / 1e6:12.1f}{peak / 1e6:9.1f}"
                )


if __name__ == "__main__":
    main()
