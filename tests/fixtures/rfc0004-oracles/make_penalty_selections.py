"""Writes penalty_selection_45f1fcf.pkl: selections pickled at the baseline commit.

RFC 0004, appendix G2. At that commit, `PenaltySelection` had no `noise_floor`. The
file has results of its `select_penalty`: ordinary ones, some whose errors are next to
the least positive float, and pairs right at the limit of relative ties.

They have to come from the baseline code, so this script refuses to run with any
other. That takes a copy of these sources, with the built extension module in it:

    git archive 45f1fcf python | tar -x -C COPY
    cp python/lob_engine/_core*.so COPY/python/lob_engine
    PYTHONPATH=COPY/python OPENBLAS_NUM_THREADS=1 uv run --no-sync python \\
        tests/fixtures/rfc0004-oracles/make_penalty_selections.py [--out FILE]
"""

import argparse
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from make_golden import is_baseline

from lob_engine.alpha import AlphaDataset, FeatureSpec, select_penalty

SELECTIONS = Path(__file__).with_name("penalty_selection_45f1fcf.pkl")
SEED = 20261229
GRID = (0.0, 1e-9, 1e-3, 0.1, 1.0, 10.0)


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
            extracted_depth=1, selected_depth=1, target="midprice", horizon_steps=1
        ),
    )


def ordinary(rng):
    rows, columns = int(rng.integers(30, 80)), int(rng.integers(1, 5))
    X = rng.normal(size=(rows, columns))
    y = X @ rng.normal(size=columns) + rng.normal(size=rows)
    return select_penalty(make_dataset(X, y), GRID, validation_size=10)


def subnormal(rng):
    x = np.concatenate([[-1.0, 1, 1, -1, 0], rng.integers(-3, 4, 9) / 2])
    unit = math.ulp(0.0) * 2.0 ** rng.integers(0, 12)
    y = np.concatenate([x[:4], [0], np.round(3 * x[5:])]) * unit
    return select_penalty(make_dataset(x[:, None], y), GRID, validation_size=9)


def at_the_limit(rng):
    """The largest penalty that still ties with 0, and the next float.

    The tail has a steeper slope than the rows before it, so the error grows with the
    penalty."""
    x = rng.normal(size=60)
    y = x + rng.normal(size=60)
    y[40:] = 5 * x[40:]
    data = make_dataset(x[:, None], y)

    def select(penalty):
        return select_penalty(data, (0.0, penalty), validation_size=20)

    ties, differs = 1e-15, 1e-6
    assert select(ties).penalty and not select(differs).penalty
    while (middle := (ties + differs) / 2) not in (ties, differs):
        if select(middle).penalty:
            ties = middle
        else:
            differs = middle
    return select(ties), select(differs)


def make_selections():
    rng = np.random.default_rng(SEED)
    return {
        "ordinary": [ordinary(rng) for _ in range(40)],
        "subnormal": [subnormal(rng) for _ in range(80)],
        "relative tie": [each for _ in range(20) for each in at_the_limit(rng)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=SELECTIONS)
    out = parser.parse_args().out
    if not is_baseline():
        sys.exit("the selections have to be made with the sources of commit 45f1fcf")
    out.write_bytes(pickle.dumps(make_selections(), protocol=4))


if __name__ == "__main__":
    main()
