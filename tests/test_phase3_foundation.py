"""Contracts of the research layer: datasets, splits, models and reports."""

import copy
import dataclasses
import gc
import math
import pickle
import subprocess
import sys
import tracemalloc
import warnings
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

import lob_engine
import reference as ref
from conftest import random_records
from lob_engine import PRICE_INVALID
from lob_engine._validation import StoredArray, build_trusted, stored_array
from lob_engine.alpha import (
    AlphaDataset,
    AlphaModel,
    FeatureMatrix,
    FeatureSpec,
    SignalResult,
    SplitIndices,
    WalkForwardSplit,
    build_alpha_dataset,
    build_feature_matrix,
)
from lob_engine.eval import BootstrapCI, EvalReport, Evaluator, ReturnSeries, SharpeStats

NAN, INF = math.nan, math.inf


class Table:
    """Stands in for a FeatureResult, with columns a test can choose."""

    def __init__(self, columns):
        self.columns = columns
        for column in columns.values():
            column.setflags(write=False)

    def as_numpy(self):
        return dict(self.columns)


def pickled(instance):
    return pickle.loads(pickle.dumps(instance))


def make_columns(rows=12, levels=3):
    """A two-sided book with different numbers in every cell."""
    rng = np.random.default_rng(0)
    bid = 1_000 + rng.integers(-5, 5, rows)
    spread = rng.integers(1, 4, rows)
    return {
        "timestamp_ns": np.arange(rows, dtype=np.int64) * 10,
        "bid_px": bid,
        "ask_px": bid + spread,
        "spread_ticks": spread,
        "midprice": bid + spread / 2,
        "microprice": bid + spread * rng.random(rows),
        "ofi": rng.normal(size=(rows, levels)),
        "imbalance_l1": rng.uniform(-1, 1, rows),
        "imbalance_lk": rng.uniform(-1, 1, rows),
    }


def expected_dataset(columns, horizon, target, depth):
    """Row by row, straight from the definition: (original row, x, y)."""
    out = []
    price = columns[target]
    for i in range(len(price) - horizon):
        x = [
            *columns["ofi"][i, :depth],
            columns["imbalance_l1"][i],
            columns["imbalance_lk"][i],
            float(columns["spread_ticks"][i]),
        ]
        ends = (i, i + horizon)
        ticks = [
            columns[name][j] for name in ("bid_px", "ask_px", "spread_ticks") for j in ends
        ]
        prices = [price[j] for j in ends]
        if PRICE_INVALID not in ticks and all(map(math.isfinite, [*x, *prices])):
            out.append((i, x, prices[1] - prices[0]))
    return out


def assert_dataset_matches(features, horizon, target="midprice", depth=None):
    columns = features.as_numpy()
    levels = depth or columns["ofi"].shape[1]
    data = build_alpha_dataset(
        features, horizon_steps=horizon, target=target, depth=depth
    )
    rows = expected_dataset(columns, horizon, target, levels)
    kept = [i for i, _, _ in rows]
    np.testing.assert_array_equal(data.X, [x for _, x, _ in rows])
    np.testing.assert_array_equal(data.y, [y for _, _, y in rows])
    np.testing.assert_array_equal(data.timestamps_ns, columns["timestamp_ns"][kept])
    ends = [i + horizon for i in kept]
    assert data.source_indices.tolist() == kept
    assert data.label_end_indices.tolist() == ends
    np.testing.assert_array_equal(
        data.label_end_timestamps_ns, columns["timestamp_ns"][ends]
    )
    assert data.feature_names == (
        *(f"ofi_l{k + 1}" for k in range(levels)),
        "imbalance_l1",
        "imbalance_lk",
        "spread_ticks",
    )
    assert data.horizon_steps == horizon
    assert data.spec.target == target and data.spec.horizon_steps == horizon
    assert data.spec.extracted_depth == columns["ofi"].shape[1]
    assert data.spec.selected_depth == levels

    # Whether a row can be scored depends on that row alone.
    matrix = build_feature_matrix(features, depth=depth)
    present = [
        i
        for i in range(len(columns["bid_px"]))
        if PRICE_INVALID not in (columns["bid_px"][i], columns["ask_px"][i])
        and columns["spread_ticks"][i] != PRICE_INVALID
        and np.isfinite(columns["ofi"][i, :levels]).all()
        and math.isfinite(columns["imbalance_l1"][i] + columns["imbalance_lk"][i])
    ]
    assert matrix.source_indices.tolist() == present
    assert set(kept) <= set(present)
    both = matrix.take(np.flatnonzero(np.isin(matrix.source_indices, kept)))
    np.testing.assert_array_equal(both.X, data.X)
    np.testing.assert_array_equal(both.timestamps_ns, data.timestamps_ns)
    assert both.feature_names == data.feature_names
    assert both.spec == data.features.spec
    return kept


# Datasets


@pytest.mark.parametrize("target", ["midprice", "microprice"])
@pytest.mark.parametrize("horizon", [1, 5])
def test_dataset_from_a_synthetic_tape(tmp_path, horizon, target):
    path = tmp_path / "t.lob"
    lob_engine.generate_synthetic_tape(path, seed=7, count=3_000, target_resting=150)
    features = lob_engine.extract_features(path, depth=4)
    before = {name: array.copy() for name, array in features.as_numpy().items()}
    one_sided = np.isnan(before["midprice"])
    assert one_sided[0], "the tape should start one-sided"

    for depth in (None, 1, 4):
        kept = assert_dataset_matches(features, horizon, target, depth)
        assert len(kept) > 2_000
        assert not one_sided[kept].any()
        assert max(kept) == len(features) - horizon - 1

    for name, array in features.as_numpy().items():
        assert array.flags.writeable is False
        np.testing.assert_array_equal(array, before[name], err_msg=name)


def test_dataset_from_books_that_run_empty(tmp_path):
    path = ref.write_tape(tmp_path / "t.lob", random_records(1, 1_500))
    features = lob_engine.extract_features(path, depth=3)
    kept = assert_dataset_matches(features, 5)
    gaps = np.diff(kept)
    assert len(kept) > 100 and gaps.max() > 1, "rows should be missing in the middle"


@pytest.mark.parametrize("horizon", [1, 5])
def test_no_lookahead(horizon):
    columns = make_columns(rows=30)
    base = build_alpha_dataset(Table(columns), horizon_steps=horizon)
    assert len(base) == 30 - horizon
    row = 14
    changed = {name: array.copy() for name, array in columns.items()}
    for name, array in changed.items():
        if name != "timestamp_ns":
            array[row] += 1

    after = build_alpha_dataset(Table(changed), horizon_steps=horizon)
    # Features see the change in its own row only, targets in the row itself and
    # the one that looks exactly `horizon` ahead.
    assert np.flatnonzero((after.X != base.X).any(axis=1)).tolist() == [row]
    assert np.flatnonzero(after.y != base.y).tolist() == [row - horizon, row]


@pytest.mark.parametrize(
    ("column", "value", "is_price"),
    [
        ("bid_px", PRICE_INVALID, True),
        ("ask_px", PRICE_INVALID, True),
        ("spread_ticks", PRICE_INVALID, True),
        ("midprice", NAN, True),
        ("midprice", INF, True),
        ("ofi", NAN, False),
        ("imbalance_l1", NAN, False),
        ("imbalance_lk", -INF, False),
    ],
)
def test_masking(column, value, is_price):
    columns = make_columns(rows=12)
    if column == "ofi":
        columns["ofi"][6, 1] = value
    else:
        columns[column][6] = value
    # A missing price also takes away the target of the row that looks at it.
    dropped = {4, 6} if is_price else {6}
    data = build_alpha_dataset(Table(columns), horizon_steps=2)
    kept = [i for i in range(10) if i not in dropped]
    np.testing.assert_array_equal(data.timestamps_ns, columns["timestamp_ns"][kept])
    price = columns["midprice"]
    np.testing.assert_array_equal(data.y, [price[i + 2] - price[i] for i in kept])
    assert assert_dataset_matches(Table(columns), 2) == kept


def test_default_target():
    table = Table(make_columns())
    data, mid, micro = (
        build_alpha_dataset(table, **target)
        for target in ({}, {"target": "midprice"}, {"target": "microprice"})
    )
    assert data.spec == mid.spec and data.spec.target == "midprice"
    np.testing.assert_array_equal(data.y, mid.y)
    assert micro.spec.target == "microprice" and (micro.y != mid.y).any()


def test_unused_levels_do_not_mask():
    columns = make_columns(rows=12)
    columns["ofi"][6, 2] = NAN
    assert len(build_alpha_dataset(Table(columns), depth=2)) == 11
    assert len(build_alpha_dataset(Table(columns), depth=3)) == 10


@pytest.mark.parametrize("rows", [0, 1, 5])
@pytest.mark.parametrize(
    "horizon", [5, np.uint8(200), np.int8(127), np.uint64(2**64 - 1), 2**63 - 1, 10**30]
)
def test_table_not_longer_than_the_horizon(rows, horizon):
    data = build_alpha_dataset(Table(make_columns(rows)), horizon_steps=horizon)
    assert data.X.shape == (0, 6) and len(data) == 0
    assert data.horizon_steps == int(horizon) and type(data.horizon_steps) is int


@pytest.mark.parametrize("kind", [np.int8, np.uint8, np.uint64])
def test_builder_takes_numpy_integers(kind):
    table = Table(make_columns(rows=200))
    data = build_alpha_dataset(table, horizon_steps=kind(3), depth=kind(2))
    same = build_alpha_dataset(table, horizon_steps=3, depth=2)
    assert len(data) == 197 and data.feature_names == same.feature_names
    np.testing.assert_array_equal(data.X, same.X)
    np.testing.assert_array_equal(data.y, same.y)


@pytest.mark.parametrize(
    "arguments",
    [
        {"horizon_steps": 0},
        {"horizon_steps": -1},
        {"horizon_steps": 1.5},
        {"horizon_steps": True},
        {"target": "bid_px"},
        {"target": np.array("midprice")},
        {"horizon_steps": np.array(1)},
        {"horizon_steps": np.timedelta64(1, "ns")},
        {"horizon_steps": np.timedelta64(1, "D")},
        {"depth": 0},
        {"depth": 4},
        {"depth": 1.0},
    ],
)
def test_invalid_builder_arguments(arguments):
    with pytest.raises(ValueError):
        build_alpha_dataset(Table(make_columns(levels=3)), **arguments)


def dataset_fields(n=4, horizon=1):
    return {
        "X": np.arange(2.0 * n).reshape(n, 2),
        "y": np.arange(float(n)),
        "timestamps_ns": np.arange(n),
        "source_indices": np.arange(n),
        "label_end_indices": np.arange(n) + int(horizon),
        "label_end_timestamps_ns": np.arange(n) + int(horizon),
        "feature_names": ("ofi_l1", "b"),
        "spec": FeatureSpec(
            extracted_depth=1, selected_depth=1, target="midprice", horizon_steps=horizon
        ),
    }


def matrix_fields(n=4):
    fields = dataset_fields(n)
    names = ("X", "timestamps_ns", "source_indices", "feature_names")
    return {name: fields[name] for name in names} | {
        "spec": FeatureSpec(extracted_depth=1, selected_depth=1)
    }


def signal_fields(n=2):
    return {
        "predictions": np.zeros(n),
        "timestamps_ns": np.arange(n),
        "source_indices": np.arange(n),
        "spec": FeatureSpec(extracted_depth=1, selected_depth=1),
        "model_name": "ridge",
    }


def assert_frozen(instance):
    """Neither attributes nor arrays can be changed."""
    for field in dataclasses.fields(instance):
        value = getattr(instance, field.name)
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, field.name, value)
        if isinstance(value, np.ndarray):
            before = value.copy()
            # Neither the array nor anything it is a view of gives way.
            while isinstance(value, np.ndarray):
                with pytest.raises(ValueError):
                    value[0] = 0
                with pytest.raises(ValueError):
                    value.setflags(write=True)
                value = value.base
            assert isinstance(value, bytes)
            # Shape and dtype can be changed, but only of the caller's object.
            for name, change in (("shape", (1, before.size)), ("dtype", np.int32)):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    try:
                        setattr(getattr(instance, field.name), name, change)
                    except (AttributeError, TypeError, ValueError):
                        pass  # Newer versions of NumPy may refuse.
                after = getattr(instance, field.name)
                assert after.dtype == before.dtype and after.shape == before.shape
                np.testing.assert_array_equal(after, before)


def test_dataset_is_immutable():
    fields = dataset_fields()
    data = AlphaDataset(**fields)
    assert_frozen(data)
    fields["X"][:] = -1
    fields["y"][:] = -1
    assert data.X[0].tolist() == [0, 1] and data.y.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "change",
    [
        {"X": np.zeros(4)},
        {"X": np.zeros((4, 2), dtype=np.float32)},
        {"X": np.zeros((3, 2))},
        {"X": np.full((4, 2), NAN)},
        {"X": [[0.0, 1.0]] * 4},
        {"X": np.zeros((4, 0)), "feature_names": ()},
        {"source_indices": np.array([0, 1, 1, 2])},
        {"source_indices": np.array([-1, 0, 1, 2])},
        {"source_indices": np.arange(3)},
        {"source_indices": np.arange(4) + 2},
        {"label_end_indices": np.arange(4)},
        {"label_end_indices": np.array([1, 2, 3, -(2**63)])},
        {"label_end_indices": np.arange(1, 4)},
        {"label_end_timestamps_ns": np.array([1, 2, 3])},
        {"label_end_timestamps_ns": np.array([1, 3, 2, 4])},
        {"label_end_timestamps_ns": np.array([1, 1, 1, 4])},
        {"spec": None},
        {"spec": FeatureSpec(extracted_depth=1, selected_depth=1)},
        {"y": np.zeros((4, 1))},
        {"y": np.zeros(4, dtype=np.int64)},
        {"y": np.array([0, 1, 2, INF])},
        {"timestamps_ns": np.arange(5)},
        {"timestamps_ns": np.arange(4.0)},
        {"timestamps_ns": np.array([0, 2, 1, 3])},
        {"feature_names": ("ofi_l1",)},
        {"feature_names": ("ofi_l1", "ofi_l1")},
        {"feature_names": ("a", "b")},
        {"feature_names": ("ofi_l1", "ofi_l2")},
        {"feature_names": ("ofi_l", "ofi_l1x")},
        {"feature_names": "ab"},
        {"feature_names": ("ofi_l1", "")},
        {"feature_names": ("ofi_l1", 1)},
        {"feature_names": ("ofi_l1", ["b"])},
        {"feature_names": 2},
    ],
)
def test_invalid_dataset(change):
    with pytest.raises(ValueError):
        AlphaDataset(**(dataset_fields() | change))


def test_arrays_of_any_memory_layout():
    X = np.arange(12.0).reshape(3, 4)
    fields = dataset_fields(4) | {"feature_names": ("ofi_l1", "b", "c")}
    np.testing.assert_array_equal(AlphaDataset(**(fields | {"X": X.T})).X, X.T)
    y = np.arange(8.0)[::-2]
    np.testing.assert_array_equal(AlphaDataset(**(fields | {"X": X.T, "y": y})).y, y)


@pytest.mark.parametrize(
    ("label_ends", "valid"),
    [
        # Rows 0, 1, 4 and 6 are known at 0, 10, 40 and 60; labels end at rows
        # 2, 3, 6 and 8.
        ([20, 30, 60, 80], True),
        ([10, 10, 60, 60], True),
        ([40, 40, 60, 99], True),
        ([9, 30, 60, 80], False),
        ([41, 41, 60, 80], False),
        ([20, 41, 60, 80], False),
        ([20, 30, 59, 80], False),
        ([20, 30, 61, 80], False),
        ([20, 30, 60, 59], False),
    ],
)
def test_label_ends_agree_with_rows(label_ends, valid):
    rows = np.array([0, 1, 4, 6])
    fields = dataset_fields(4, horizon=2) | {
        "timestamps_ns": rows * 10,
        "source_indices": rows,
        "label_end_indices": rows + 2,
        "label_end_timestamps_ns": np.array(label_ends),
    }
    if valid:
        AlphaDataset(**fields)
    else:
        with pytest.raises(ValueError, match="label ends at|not decrease"):
            AlphaDataset(**fields)


def test_label_ends_in_the_wrong_order():
    # No row lies between the ends of the first labels, so only their own order
    # shows that something is wrong.
    rows = np.array([0, 1, 2, 13, 14])
    fields = dataset_fields(5, horizon=10) | {
        "timestamps_ns": np.array([0, 0, 0, 50, 50]),
        "source_indices": rows,
        "label_end_indices": rows + 10,
    }
    for ends, message in (
        ([50, 1, 1, 60, 60], "must not decrease"),
        ([1, 1, 1, 60], "4 rows for 5"),
        ([1, 1, 1, 60, 60, 60], "6 rows for 5"),
    ):
        with pytest.raises(ValueError, match=message):
            AlphaDataset(**(fields | {"label_end_timestamps_ns": np.array(ends)}))
    AlphaDataset(**(fields | {"label_end_timestamps_ns": np.array([1, 1, 50, 60, 60])}))


def test_label_ends_of_random_tables():
    rng = np.random.default_rng(5)
    refused = 0
    for _ in range(200):
        columns = make_columns(rows=60)
        columns["timestamp_ns"] = np.sort(rng.integers(0, 40, 60))
        columns["bid_px"][rng.random(60) < 0.2] = PRICE_INVALID
        horizon = int(rng.integers(1, 6))
        data = build_alpha_dataset(Table(columns), horizon_steps=horizon)
        part = data.take(np.flatnonzero(rng.random(len(data)) < 0.7))
        # The reference: every row that is mentioned twice or in between.
        for shift in (-1, 1):
            ends = part.label_end_timestamps_ns + shift
            seen = [*zip(part.source_indices.tolist(), part.timestamps_ns.tolist())]
            seen += zip(part.label_end_indices.tolist(), ends.tolist())
            consistent = all(
                a[1] == b[1] if a[0] == b[0] else a[1] <= b[1]
                for a, b in zip(sorted(seen), sorted(seen)[1:])
            )
            fields = {f.name: getattr(part, f.name) for f in dataclasses.fields(part)}
            fields["label_end_timestamps_ns"] = ends
            if consistent:
                AlphaDataset(**fields)
            else:
                refused += 1
                with pytest.raises(ValueError):
                    AlphaDataset(**fields)
    assert refused > 100


def test_timestamps_of_a_dataset_may_repeat():
    ties = {
        "timestamps_ns": np.array([1, 1, 2, 2]),
        "label_end_timestamps_ns": np.array([1, 2, 2, 2]),
    }
    assert len(AlphaDataset(**(dataset_fields() | ties))) == 4


@pytest.mark.parametrize(
    "change",
    [
        {"X": np.zeros((3, 2))},
        {"X": np.full((4, 2), INF)},
        {"timestamps_ns": np.array([0, 2, 1, 3])},
        {"source_indices": np.array([0, 2, 1, 3])},
        {"feature_names": ("ofi_l1",)},
        {"spec": dataset_fields()["spec"]},
        {"spec": "ofi"},
    ],
)
def test_invalid_feature_matrix(change):
    assert_frozen(FeatureMatrix(**matrix_fields()))
    with pytest.raises(ValueError):
        FeatureMatrix(**(matrix_fields() | change))


@pytest.mark.parametrize(
    "change",
    [
        {"extracted_depth": 0},
        {"selected_depth": 0},
        {"selected_depth": 4},
        {"selected_depth": np.timedelta64(1, "ns")},
        {"target": None},
        {"target": ""},
        {"horizon_steps": None},
        {"horizon_steps": 0},
        {"horizon_steps": 1.0},
        {"tick_size_nanos": 0},
        {"symbol": ""},
        {"symbol": 5},
    ],
)
def test_invalid_feature_spec(change):
    with pytest.raises(ValueError):
        FeatureSpec(**(SPEC | change))


SPEC = {
    "extracted_depth": 3,
    "selected_depth": 2,
    "target": "midprice",
    "horizon_steps": 5,
    "tick_size_nanos": 10,
    "symbol": "ABC",
}


# What identifies rows and data


def test_rows_without_a_label_can_be_scored():
    columns = make_columns(rows=12)
    columns["bid_px"][6] = PRICE_INVALID
    table = Table(columns)
    matrix = build_feature_matrix(table)
    data = build_alpha_dataset(table, horizon_steps=2)
    assert matrix.source_indices.tolist() == [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    # Row 4 looks at the one-sided row 6, rows 10 and 11 past the end.
    assert data.source_indices.tolist() == [0, 1, 2, 3, 5, 7, 8, 9]


@pytest.mark.parametrize("row", [0, 5, 11])
def test_feature_matrix_does_not_depend_on_the_future(row):
    columns = make_columns(rows=12)
    before = build_feature_matrix(Table(columns))
    changed = {name: array.copy() for name, array in columns.items()}
    for name in ("bid_px", "ask_px", "spread_ticks"):
        changed[name][row + 1 :] = PRICE_INVALID
    after = build_feature_matrix(Table(changed))
    assert after.source_indices.tolist() == list(range(row + 1))
    np.testing.assert_array_equal(after.X, before.X[: row + 1])


def test_features_of_a_dataset():
    data = AlphaDataset(**dataset_fields())
    matrix = data.features
    assert isinstance(matrix, FeatureMatrix) and not hasattr(matrix, "y")
    assert matrix.spec == FeatureSpec(extracted_depth=1, selected_depth=1)
    assert matrix.feature_names == data.feature_names
    for name in ("X", "timestamps_ns", "source_indices"):
        np.testing.assert_array_equal(getattr(matrix, name), getattr(data, name))
        # The memory shared holds these very rows and nothing else.
        assert getattr(matrix, name).base is getattr(data, name).base
        assert getattr(matrix, name).base == getattr(data, name).tobytes()
        assert getattr(matrix, name).base is not data.y.base
    assert_frozen(matrix)


@pytest.mark.parametrize(
    "rows",
    [
        slice(2, 5),
        slice(None),
        slice(None, None, 3),
        slice(-3, 100),
        slice(4, 4),
        np.array([0, 3, 9]),
        np.array([1, 9], dtype=np.uint8),
        np.array([], dtype=np.int64),
    ],
)
def test_take(rows):
    data = build_alpha_dataset(Table(make_columns(rows=12)), horizon_steps=2)
    for whole in (data, data.features):
        part = whole.take(rows)
        assert type(part) is type(whole)
        assert part.spec == whole.spec and part.feature_names == whole.feature_names
        for field in dataclasses.fields(whole):
            values = getattr(whole, field.name)
            if isinstance(values, np.ndarray):
                np.testing.assert_array_equal(getattr(part, field.name), values[rows])
        assert_frozen(whole.take(slice(1, 3)))


@pytest.mark.parametrize(
    "rows",
    [
        np.array([0, 10]),
        np.array([-1, 0]),
        np.array([1, 0]),
        np.array([1, 1]),
        np.array([0, 2, 1, 3]),
        np.array([0, 0, 2]),
        np.array([0, 2, 2**63], dtype=np.uint64),
        np.array([0.0]),
        np.array([[0]]),
        np.array([True] * 10),
        np.array([1], dtype="m8[ns]"),
        np.ma.array([0, 1], mask=[0, 1]),
        np.array([2**64 - 1], dtype=np.uint64),
        [0, 1],
        3,
        slice(None, None, -1),
        slice(0, 5, 0),
        slice(0.5),
        slice(True),
        slice(False, 5),
        slice(0, 5, True),
        slice(np.array(1), 5),
        slice(np.timedelta64(1, "ns"), 5),
        slice("a"),
    ],
)
def test_invalid_take(rows):
    data = build_alpha_dataset(Table(make_columns(rows=12)), horizon_steps=2)
    for whole in (data, data.features):
        with pytest.raises(ValueError):
            whole.take(rows)


@pytest.mark.parametrize(
    "rows",
    [
        slice(2, 7),
        slice(-8, np.int8(-3)),
        slice(None),
        slice(3, 1),
        slice(100, 200),
        np.arange(2, 7),
        np.array([4], dtype=np.uint8),
        np.array([], dtype=np.int64),
    ],
)
def test_taking_adjacent_rows_isolates_them(rows):
    data = build_alpha_dataset(Table(make_columns(rows=12)), horizon_steps=2)
    for whole in (data, data.features):
        part = whole.take(rows)
        again = part.take(slice(1, None))
        for name in array_fields_of(whole):
            values = getattr(whole, name)
            for subset, expected in ((part, values[rows]), (again, values[rows][1:])):
                stored = getattr(subset, name).base
                assert type(stored) is bytes and stored == expected.tobytes()
                assert not np.shares_memory(getattr(subset, name), values)
            np.testing.assert_array_equal(getattr(part, name), values[rows])
            np.testing.assert_array_equal(getattr(again, name), values[rows][1:])
        if len(part):
            assert_frozen(part)
        # Nor does the rest come along with a pickle.
        twin = pickled(part)
        for name in array_fields_of(whole):
            assert len(getattr(twin, name).base) == getattr(part, name).nbytes
            np.testing.assert_array_equal(getattr(twin, name), getattr(part, name))


def test_held_out_rows_cannot_be_reached():
    data = AlphaDataset(**dataset_fields(50, horizon=5))
    (fold,) = WalkForwardSplit(n_splits=1, test_size=10, min_train_size=5).split(data)
    train = data.take(fold.train_slice)
    for part in (train, train.features):
        for name in array_fields_of(part):
            values, whole = getattr(part, name), getattr(data, name)
            reachable = np.frombuffer(values.base, dtype=values.dtype)
            np.testing.assert_array_equal(reachable, whole[fold.train_slice].ravel())


def test_taking_scattered_rows_copies():
    data = build_alpha_dataset(Table(make_columns(rows=12)), horizon_steps=2)
    for rows in (np.array([0, 2, 3]), slice(None, None, 2)):
        part = data.take(rows)
        for name in array_fields_of(data):
            values = getattr(data, name)
            assert not np.shares_memory(getattr(part, name), values)
            np.testing.assert_array_equal(getattr(part, name), values[rows])
        assert_frozen(part)


def test_memory_of_taking_rows():
    data = build_alpha_dataset(Table(make_columns(rows=50_000)))
    size = sum(getattr(data, name).nbytes for name in array_fields_of(data))
    adjacent, scattered = np.arange(1, 49_000), np.arange(0, len(data), 2)
    _, (kept, peak) = traced_peak(lambda: data.take(slice(1, 49_000)))
    assert peak < kept + 10_000 and kept < size
    _, (_, peak) = traced_peak(lambda: data.take(adjacent))
    assert peak < size + 2 * len(adjacent)
    # The result, and at most one more copy of its largest array.
    part, (_, peak) = traced_peak(lambda: data.take(scattered))
    assert peak < size / 2 + part.X.nbytes + 10_000


def test_taking_from_nothing():
    data = build_alpha_dataset(Table(make_columns(rows=1)))
    assert len(data.take(slice(None))) == len(data.take(np.array([], dtype=int))) == 0
    with pytest.raises(ValueError, match="no rows to select"):
        data.take(np.array([0]))


def test_spec_records_the_instrument(tmp_path):
    path = tmp_path / "t.lob"
    lob_engine.generate_synthetic_tape(path, seed=1, count=500, tick_size_nanos=123)
    features = lob_engine.extract_features(path, depth=4)
    data = build_alpha_dataset(features, horizon_steps=3, target="midprice", depth=2)
    assert data.spec == FeatureSpec(
        extracted_depth=4,
        selected_depth=2,
        target="midprice",
        horizon_steps=3,
        tick_size_nanos=123,
    )


@pytest.mark.parametrize(
    ("metadata", "tick_size", "symbol"),
    [
        ({b"tick_size_nanos": b"10", b"symbol": b"ABC"}, 10, "ABC"),
        ({b"tick_size_nanos": b"0"}, None, None),
        (None, None, None),
    ],
)
def test_instrument_is_optional(metadata, tick_size, symbol):
    class Described(Table):
        def to_pyarrow(self):
            return SimpleNamespace(schema=SimpleNamespace(metadata=metadata))

    table = Described(make_columns())
    spec = build_feature_matrix(table).spec
    assert (spec.tick_size_nanos, spec.symbol) == (tick_size, symbol)
    # What the caller says comes first.
    spec = build_feature_matrix(table, tick_size_nanos=np.int64(7)).spec
    assert (spec.tick_size_nanos, spec.symbol) == (7, symbol)
    spec = build_alpha_dataset(table, symbol="XYZ").spec
    assert (spec.tick_size_nanos, spec.symbol) == (tick_size, "XYZ")
    assert build_feature_matrix(Table(make_columns())).spec.symbol is None


def test_spec_without_pyarrow(tape, monkeypatch):
    features = lob_engine.extract_features(tape)
    given = {"tick_size_nanos": 10_000_000, "symbol": "ABC"}
    assert build_feature_matrix(features).spec.tick_size_nanos == 10_000_000
    expected = build_feature_matrix(features, **given).spec
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    assert build_feature_matrix(features).spec.tick_size_nanos is None
    assert build_feature_matrix(features, **given).spec == expected


def test_errors_of_the_table_surface():
    class Broken(Table):
        def to_pyarrow(self):
            raise ImportError("not about PyArrow")

    with pytest.raises(ImportError, match="not about"):
        build_feature_matrix(Broken(make_columns()))
    given = {"tick_size_nanos": 1, "symbol": "ABC"}
    assert build_feature_matrix(Broken(make_columns()), **given).spec.symbol == "ABC"


def test_spec_records_what_the_caller_says():
    table = Table(make_columns())
    given = {"sample_interval_ns": np.int64(10), "source_id": "2026-12-28/ABC"}
    data = build_alpha_dataset(table, **given)
    matrix = build_feature_matrix(table, **given)
    assert data.spec.sample_interval_ns == 10
    assert data.spec.source_id == "2026-12-28/ABC"
    assert data.features.spec == matrix.spec
    signal = MeanModel().fit(data).predict(matrix)
    assert signal.spec == matrix.spec
    # Every event is something else than unknown.
    assert build_feature_matrix(table, sample_interval_ns=0).spec.sample_interval_ns == 0
    assert build_feature_matrix(table).spec.sample_interval_ns is None
    for build in (build_alpha_dataset, build_feature_matrix):
        for wrong in (
            {"sample_interval_ns": -1},
            {"sample_interval_ns": 1.0},
            {"source_id": ""},
            {"source_id": 5},
            {"tick_size_nanos": 0},
            {"tick_size_nanos": True},
            {"tick_size_nanos": 1.5},
            {"tick_size_nanos": np.timedelta64(1, "ns")},
            {"symbol": ""},
        ):
            with pytest.raises(ValueError):
                build(table, **wrong)


# Columns of the feature table

USED = {
    "timestamp_ns",
    "bid_px",
    "ask_px",
    "spread_ticks",
    "ofi",
    "imbalance_l1",
    "imbalance_lk",
}


@pytest.mark.parametrize("name", sorted(USED | {"midprice", "microprice"}))
def test_malformed_columns(name):
    columns = make_columns()
    values = columns[name]
    wrong_types = {np.dtype(kind) for kind in ("f4", "i4", "u8", "f8", "i8", "m8[ns]")}
    malformed = [
        np.ma.array(values, mask=np.zeros(values.shape, dtype=bool)),
        values.tolist(),
        values[:-1],
        values[..., None],
        *(values.astype(dtype) for dtype in wrong_types - {values.dtype}),
    ]
    tables = [columns | {name: wrong} for wrong in malformed]
    tables.append({key: columns[key] for key in columns if key != name})
    tables = [SimpleNamespace(as_numpy=lambda table=table: table) for table in tables]
    for table in tables:
        for target in ("midprice", "microprice"):
            if name in USED or name == target:
                with pytest.raises(ValueError, match=name):
                    build_alpha_dataset(table, target=target)
            else:
                build_alpha_dataset(table, target=target)
        # Inference never looks at the prices targets are made of.
        if name in USED:
            with pytest.raises(ValueError, match=name):
                build_feature_matrix(table)
        else:
            assert len(build_feature_matrix(table)) == 12


def test_malformed_tables():
    with pytest.raises(ValueError, match="1 to 256 levels"):
        build_feature_matrix(Table(make_columns(levels=0)))
    with pytest.raises(ValueError, match="1 to 256 levels"):
        build_feature_matrix(Table(make_columns(levels=257)))
    assert build_feature_matrix(Table(make_columns(levels=256))).X.shape == (12, 259)
    with pytest.raises(ValueError, match="mapping"):
        build_feature_matrix(SimpleNamespace(as_numpy=lambda: [1]))


@pytest.mark.parametrize("hidden_by", ["nan", "one-sided", "horizon", None])
def test_source_rows_out_of_order(hidden_by):
    columns = make_columns()
    columns["timestamp_ns"][5] = 1_000
    horizon = 1
    if hidden_by == "nan":
        columns["ofi"][5] = NAN
    elif hidden_by == "one-sided":
        columns["bid_px"][5] = PRICE_INVALID
    elif hidden_by == "horizon":
        horizon = 100
    table = Table(columns)
    with pytest.raises(ValueError, match="timestamp_ns must not decrease"):
        build_alpha_dataset(table, horizon_steps=horizon)
    with pytest.raises(ValueError, match="timestamp_ns must not decrease"):
        build_feature_matrix(table)


def test_source_times_at_the_ends_of_the_range():
    columns = make_columns(rows=3)
    columns["timestamp_ns"][:] = [-(2**63), 0, 2**63 - 1]
    assert len(build_feature_matrix(Table(columns))) == 3
    with pytest.raises(ValueError, match="multiples"):
        build_feature_matrix(Table(columns), sample_interval_ns=1)
    columns = make_columns(rows=3)
    columns["timestamp_ns"][:] = [2**63 - 1, 0, -(2**63)]
    with pytest.raises(ValueError, match="must not decrease"):
        build_feature_matrix(Table(columns))


def test_grid_is_checked(tmp_path):
    path = tmp_path / "t.lob"
    lob_engine.generate_synthetic_tape(path, seed=7, count=2_000)
    grid = lob_engine.extract_features(path, sample_interval_ns=1_000)
    events = lob_engine.extract_features(path)
    for build in (build_alpha_dataset, build_feature_matrix):
        assert build(grid, sample_interval_ns=1_000).spec.sample_interval_ns == 1_000
        for table, interval in ((events, 1_000), (events, 1), (grid, 500), (grid, 2_000)):
            with pytest.raises(ValueError, match="consecutive multiples"):
                build(table, sample_interval_ns=interval)
        # Neither every event nor an unknown interval is a claim about times.
        for table in (events, grid):
            assert build(table, sample_interval_ns=0).spec.sample_interval_ns == 0
            assert build(table).spec.sample_interval_ns is None


@pytest.mark.parametrize(
    ("times", "interval", "valid"),
    [
        ([20, 30, 40], 10, True),
        ([-10, 0, 10], 10, True),
        ([25, 35, 45], 10, False),
        ([20, 30, 50], 10, False),
        ([20, 20, 30], 10, False),
        ([20], 10, True),
        ([20], 15, False),
        ([20], 2**70, False),
        ([0, 10], 2**70, False),
        ([], 10, True),
    ],
)
def test_grids(times, interval, valid):
    columns = make_columns(rows=len(times))
    columns["timestamp_ns"] = np.array(times, dtype=np.int64)
    # The grid concerns all rows, not only those that are kept.
    columns["bid_px"][-1:] = PRICE_INVALID
    if valid:
        build_feature_matrix(Table(columns), sample_interval_ns=interval)
    else:
        with pytest.raises(ValueError, match="multiples"):
            build_feature_matrix(Table(columns), sample_interval_ns=interval)


@pytest.mark.parametrize(
    "wrong",
    [{"tick_size_nanos": 0}, {"symbol": ""}, {"source_id": 5}, {"sample_interval_ns": 7}],
)
def test_descriptions_are_checked_first(wrong, monkeypatch):
    def fail(*_):
        raise AssertionError("too late")

    source = sys.modules["lob_engine.alpha.dataset"]._Source
    for name in ("two_sided", "finite", "matrix"):
        monkeypatch.setattr(source, name, fail)
    for build in (build_alpha_dataset, build_feature_matrix):
        with pytest.raises(ValueError):
            build(Table(make_columns()), **wrong)


def test_metadata_that_is_not_used_can_be_malformed():
    class Described(Table):
        def to_pyarrow(self):
            return SimpleNamespace(schema=SimpleNamespace(metadata=self.metadata))

    table = Described(make_columns())
    table.metadata = {b"tick_size_nanos": b"?", b"symbol": b"ABC"}
    spec = build_feature_matrix(table, tick_size_nanos=5).spec
    assert (spec.tick_size_nanos, spec.symbol) == (5, "ABC")
    with pytest.raises(ValueError):
        build_feature_matrix(table, symbol="XYZ")
    table.metadata = {b"tick_size_nanos": b"5", b"symbol": b"\xff"}
    spec = build_feature_matrix(table, symbol="XYZ").spec
    assert (spec.tick_size_nanos, spec.symbol) == (5, "XYZ")


def test_memory_mapped_columns(tmp_path):
    columns = make_columns()
    mapped = np.memmap(tmp_path / "ofi", dtype=np.float64, mode="w+", shape=(12, 3))
    mapped[:] = columns["ofi"]
    data = build_alpha_dataset(Table(columns | {"ofi": mapped}))
    np.testing.assert_array_equal(data.X, build_alpha_dataset(Table(columns)).X)


def test_target_that_pretends_to_be_another():
    class Disguised(str):
        def __hash__(self):
            return hash("microprice")

        def __eq__(self, other):
            return other == "microprice"

    table = Table(make_columns())
    data = build_alpha_dataset(table, target=Disguised("midprice"))
    assert type(data.spec.target) is str and data.spec.target == "midprice"
    np.testing.assert_array_equal(
        data.y, build_alpha_dataset(table, target="midprice").y
    )


def test_prices_too_far_apart():
    columns = make_columns()
    columns["midprice"][:2] = [-1.7e308, 1.7e308]
    with pytest.raises(ValueError, match="y must be finite"):
        build_alpha_dataset(Table(columns))


def test_datasets_outlive_the_feature_table(tmp_path):
    path = tmp_path / "t.lob"
    lob_engine.generate_synthetic_tape(path, seed=7, count=3_000, target_resting=150)
    features = lob_engine.extract_features(path)
    columns = features.as_numpy()
    built = [build_alpha_dataset(features, horizon_steps=5), build_feature_matrix(features)]
    arrays = {
        (index, field.name): getattr(item, field.name)
        for index, item in enumerate(built)
        for field in dataclasses.fields(item)
        if isinstance(getattr(item, field.name), np.ndarray)
    }
    assert len(arrays) == 9
    for array in arrays.values():
        assert not any(np.shares_memory(array, column) for column in columns.values())
    copies = {key: array.copy() for key, array in arrays.items()}
    del features, columns, arrays, array
    gc.collect()
    junk = [np.full(3_000, 0x5A5A5A5A5A5A5A5A) for _ in range(50)]
    for (index, name), values in copies.items():
        np.testing.assert_array_equal(getattr(built[index], name), values)
    del junk


def traced_peak(function):
    gc.collect()
    tracemalloc.start()
    try:
        result = function()
        return result, tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()


def test_memory_of_the_builder():
    rows, levels = 100_000, 20
    columns = make_columns(rows, levels)
    full, (_, peak) = traced_peak(lambda: build_alpha_dataset(Table(columns)))
    # The matrix, its immutable copy, a byte per cell to check that it is finite,
    # and about 14 columns.
    assert peak < (2 + 1 / 8) * full.X.nbytes + 120 * rows
    # Rows that are dropped cost no matrix.
    columns = {name: array.copy() for name, array in columns.items()}
    columns["bid_px"][100:] = PRICE_INVALID
    few, (_, peak) = traced_peak(lambda: build_alpha_dataset(Table(columns)))
    assert len(few) == 99
    assert peak < 10 * rows < full.X.nbytes / 10
    # If the horizon is out of reach, only the order of the rows is checked, which
    # takes a byte for each.
    _, (_, peak) = traced_peak(
        lambda: build_alpha_dataset(Table(columns), horizon_steps=rows)
    )
    assert peak < 1.1 * rows


# Splits


def assert_folds_are_sound(folds, rows, splitter, gap):
    assert [fold.fold for fold in folds] == list(range(splitter.n_splits))
    for fold in folds:
        assert fold.train.dtype == fold.test.dtype == np.int64
        assert (np.diff(fold.train) > 0).all() and (np.diff(fold.test) > 0).all()
        assert not set(fold.train) & set(fold.test)
        assert fold.train.min() >= 0
        assert fold.train.max() + gap < fold.test.min()
        assert len(fold.train) >= splitter.min_train_size
        assert len(fold.test) == splitter.test_size
    tested = np.concatenate([fold.test for fold in folds])
    first = rows - splitter.n_splits * splitter.test_size
    assert tested.tolist() == list(range(first, rows))


@pytest.mark.parametrize("mode", ["expanding", "rolling"])
@pytest.mark.parametrize(("purge", "embargo"), [(0, 0), (5, 0), (0, 3), (4, 7)])
def test_walk_forward_invariants(mode, purge, embargo):
    splitter = WalkForwardSplit(
        n_splits=4, test_size=10, min_train_size=20, purge=purge, embargo=embargo, mode=mode
    )
    folds = splitter.split(100)
    assert_folds_are_sound(folds, 100, splitter, purge + embargo)
    for fold, again in zip(folds, splitter.split(100), strict=True):
        np.testing.assert_array_equal(fold.train, again.train)
        np.testing.assert_array_equal(fold.test, again.test)


def bounds(folds):
    return [(f.train[0], f.train[-1], f.test[0], f.test[-1]) for f in folds]


def test_expanding_windows():
    splitter = WalkForwardSplit(
        n_splits=3, test_size=10, min_train_size=5, purge=2, embargo=1
    )
    assert bounds(splitter.split(50)) == [
        (0, 16, 20, 29),
        (0, 26, 30, 39),
        (0, 36, 40, 49),
    ]


def test_rolling_windows():
    settings = {"n_splits": 3, "test_size": 10, "min_train_size": 5, "mode": "rolling"}
    assert bounds(WalkForwardSplit(**settings, purge=3).split(50)) == [
        (12, 16, 20, 29),
        (22, 26, 30, 39),
        (32, 36, 40, 49),
    ]
    # The first window is cut short by the start of the data.
    assert bounds(WalkForwardSplit(**settings, purge=3, train_size=20).split(50)) == [
        (0, 16, 20, 29),
        (7, 26, 30, 39),
        (17, 36, 40, 49),
    ]


def test_purge_defaults_to_the_horizon():
    data = AlphaDataset(**dataset_fields(50, horizon=5))
    settings = {"n_splits": 2, "test_size": 10, "min_train_size": 5}
    default, explicit = WalkForwardSplit(**settings), WalkForwardSplit(**settings, purge=7)
    assert_folds_are_sound(default.split(data), 50, default, 5)
    assert bounds(default.split(data)) == [(0, 24, 30, 39), (0, 34, 40, 49)]
    assert bounds(explicit.split(data))[0] == (0, 22, 30, 39)


def test_number_of_rows_needs_a_purge():
    data = AlphaDataset(**dataset_fields(50, horizon=5))
    settings = {"n_splits": 2, "test_size": 10, "min_train_size": 5}
    with pytest.raises(ValueError, match="set purge"):
        WalkForwardSplit(**settings).split(len(data))
    assert bounds(WalkForwardSplit(**settings, purge=0).split(50))[0] == (0, 29, 30, 39)


@pytest.mark.parametrize("rows", [2**60, 2**63 - 1, 2**63, 2**63 + 1, np.uint64(2**64 - 1)])
def test_number_of_rows_beyond_all_memory(rows):
    splitter = WalkForwardSplit(n_splits=1, test_size=1, min_train_size=1, purge=0)
    with pytest.raises(ValueError, match="at most"):
        splitter.split(rows)
    # The largest number allowed gets as far as the check of the fold sizes.
    large = dataclasses.replace(splitter, test_size=2**63 + 1)
    with pytest.raises(ValueError, match="folds need"):
        large.split(2**60 - 1)


def test_folds_share_their_memory():
    def split(folds):
        splitter = WalkForwardSplit(
            n_splits=folds, test_size=1, min_train_size=1, purge=0
        )
        return splitter.split(folds + 1)

    folds, (kept, peak) = traced_peak(lambda: split(20_000))
    # Separate arrays would take 1.6 GB.
    assert kept < 20_000 * 1_000 and peak < 2 * kept
    _, (half, _) = traced_peak(lambda: split(10_000))
    assert 1.8 < kept / half < 2.2
    data = folds[0].test.base
    assert isinstance(data, bytes) and len(data) == 8 * 20_001
    assert all(f.train.base is data and f.test.base is data for f in folds)
    assert folds[-1].train.tolist() == list(range(20_000))
    assert folds[-1].test.tolist() == [20_000]
    assert_frozen(folds[1])


def test_folds_share_their_memory_after_copying():
    def split(folds):
        splitter = WalkForwardSplit(
            n_splits=folds, test_size=1, min_train_size=1, purge=0
        )
        return splitter.split(folds + 1)

    original = split(4_000)
    for duplicate in (pickled, copy.deepcopy):
        folds, (kept, peak) = traced_peak(lambda: duplicate(original))
        # Separate arrays would take 64 MB.
        assert kept < 4_000 * 1_000 and peak < 4_000 * 2_000
        data = folds[0].train.base
        assert all(f.train.base is data and f.test.base is data for f in folds)
        assert folds[-1].train.tolist() == list(range(4_000))
        assert_frozen(folds[1])
    sizes = [len(pickle.dumps(split(folds))) for folds in (2_000, 4_000)]
    assert 1.8 < sizes[1] / sizes[0] < 2.2


@pytest.mark.parametrize("duplicate", [pickled, copy.deepcopy])
def test_work_of_copying_folds(duplicate, monkeypatch):
    """Row numbers are made once, and no fold has its own looked through."""
    types, validation = (
        sys.modules[f"lob_engine.{name}"] for name in ("alpha.types", "_validation")
    )
    work = {"made": 0, "scanned": 0}
    make, scan = np.arange, types.check_increasing

    def counted_arange(*args, **kwargs):
        numbers = make(*args, **kwargs)
        work["made"] += len(numbers)
        return numbers

    def counted_scan(name, rows):
        work["scanned"] += len(rows)
        scan(name, rows)

    def copied(folds):
        original = WalkForwardSplit(
            n_splits=folds, test_size=1, min_train_size=1, purge=0
        ).split(folds + 1)
        with monkeypatch.context() as patch:
            patch.setattr(validation.np, "arange", counted_arange)
            patch.setattr(types, "check_increasing", counted_scan)
            work.update(made=0, scanned=0)
            twins = duplicate(original)
        for fold, twin in zip(original[:: folds // 5], twins[:: folds // 5]):
            np.testing.assert_array_equal(twin.train, fold.train)
            np.testing.assert_array_equal(twin.test, fold.test)
            assert twin.fold == fold.fold
        return dict(work)

    for folds in (500, 1_000, 2_000):
        assert copied(folds) == {"made": folds + 1, "scanned": 0}

    # Folds from elsewhere are still looked through in full.
    single = SplitIndices(train=np.array([0, 1, 2]), test=np.array([4, 5]), fold=0)
    with monkeypatch.context() as patch:
        patch.setattr(types, "check_increasing", counted_scan)
        work["scanned"] = 0
        duplicate(single)
    assert work["scanned"] == 5


def test_pickled_folds_are_validated():
    splitter = WalkForwardSplit(n_splits=1, test_size=2, min_train_size=1, purge=3)
    (fold,) = splitter.split(10)
    rebuild, (train, test, number) = fold.__reduce__()
    assert (train[1:], test[1:], number) == ((0, 5), (8, 10), 0)
    assert rebuild(train, test, number).train.tolist() == [0, 1, 2, 3, 4]
    block = train[0]
    for arguments in [
        ((block, -1, 5), test, 0),
        ((block, 0, 6), test, 0),
        ((block, 3, 3), test, 0),
        ((block, 4, 2), test, 0),
        ((block, 0.0, 5), test, 0),
        (train, (test[0], 7, 10), 0),
        (train, (test[0], 8, 11), 0),
        (test, train, 0),
        (train, (block, 4, 5), 0),
        (train, test, -1),
    ]:
        with pytest.raises(ValueError):
            rebuild(*arguments)
    rebuild, (kind, values) = SplitIndices(
        train=np.array([0, 2]), test=np.array([3]), fold=0
    ).__reduce__()
    with pytest.raises(ValueError):
        rebuild(kind, values | {"train": StoredArray(np.array([2, 0]).tobytes(), (2,))})


def test_memory_of_a_short_window_in_a_long_history():
    splitter = WalkForwardSplit(
        n_splits=3, test_size=2, min_train_size=4, purge=1, mode="rolling"
    )
    rows = 2**50
    folds, (_, peak) = traced_peak(lambda: splitter.split(rows))
    assert peak < 20_000
    assert bounds(folds) == [
        (rows - 11 + 2 * fold, rows - 8 + 2 * fold, start, start + 1)
        for fold, start in enumerate(range(rows - 6, rows, 2))
    ]
    data = folds[0].train.base
    assert len(data) == 8 * 11
    assert all(f.train.base is data and f.test.base is data for f in folds)


@pytest.mark.parametrize("mode", ["expanding", "rolling"])
def test_memory_does_not_cover_the_gap(mode):
    gap = 1_000_000
    splitter = WalkForwardSplit(
        n_splits=3, test_size=2, min_train_size=4, purge=gap, mode=mode
    )
    folds, (_, peak) = traced_peak(lambda: splitter.split(gap + 10))
    assert peak < 20_000
    first = (0, 1, 2) if mode == "expanding" else (0, 2, 4)
    assert bounds(folds) == [
        (0 if mode == "expanding" else first[fold], 3 + 2 * fold, start, start + 1)
        for fold, start in enumerate(range(gap + 4, gap + 10, 2))
    ]
    # One buffer for training, one for testing.
    assert len({id(fold.train.base) for fold in folds}) == 1
    assert len({id(fold.test.base) for fold in folds}) == 1
    assert len(folds[0].train.base) == 8 * 8 and len(folds[0].test.base) == 8 * 6


def test_folds_as_slices():
    data = AlphaDataset(**dataset_fields(50, horizon=5))
    splitter = WalkForwardSplit(n_splits=2, test_size=10, min_train_size=5)
    for fold in splitter.split(data):
        rows = np.arange(50)
        np.testing.assert_array_equal(rows[fold.train_slice], fold.train)
        np.testing.assert_array_equal(rows[fold.test_slice], fold.test)
        part = data.take(fold.train_slice)
        np.testing.assert_array_equal(part.X, data.take(fold.train).X)
        assert part.X.base == data.X[fold.train_slice].tobytes()
    gaps = SplitIndices(train=np.array([0, 2]), test=np.array([3, 5]), fold=0)
    for name in ("train_slice", "test_slice"):
        with pytest.raises(ValueError, match="has gaps"):
            getattr(gaps, name)


def tied_dataset(stamps, horizon):
    """A dataset of rows with the given timestamps."""
    stamps = np.array(stamps)
    n = len(stamps) - horizon
    return AlphaDataset(
        **dataset_fields(n, horizon)
        | {"timestamps_ns": stamps[:n], "label_end_timestamps_ns": stamps[horizon:]}
    )


@pytest.mark.parametrize("mode", ["expanding", "rolling"])
def test_separate_timestamps(mode):
    # Rows 5 to 8 share a timestamp, and the first test row is number 8.
    data = tied_dataset([0, 1, 2, 3, 4, 5, 5, 5, 5, 6, 7], horizon=1)
    settings = {"n_splits": 1, "test_size": 2, "min_train_size": 3, "mode": mode}
    (tied,) = WalkForwardSplit(**settings, separate_timestamps=False).split(data)
    assert tied.train[-1] == 6
    assert data.label_end_timestamps_ns[6] == data.timestamps_ns[8]
    (apart,) = WalkForwardSplit(**settings, separate_timestamps=True).split(data)
    assert apart.train.tolist() == ([0, 1, 2, 3] if mode == "expanding" else [1, 2, 3])
    assert apart.test.tolist() == tied.test.tolist()
    assert data.label_end_timestamps_ns[3] < data.timestamps_ns[8]
    # This is what happens unless it is refused.
    (default,) = WalkForwardSplit(**settings).split(data)
    assert bounds([default]) == bounds([apart])


def test_separate_timestamps_and_embargo():
    # The cutoffs are at row 4 by time and at row 7 - embargo by rows.
    data = tied_dataset([0, 1, 2, 3, 4, 5, 5, 5, 5, 6, 7], horizon=1)
    settings = {"n_splits": 1, "test_size": 2, "min_train_size": 1}
    ends = [
        WalkForwardSplit(**settings, embargo=embargo).split(data)[0].train[-1]
        for embargo in range(6)
    ]
    assert ends == [3, 3, 3, 3, 2, 1]


def test_separate_timestamps_of_a_number_of_rows():
    settings = {"n_splits": 2, "test_size": 5, "min_train_size": 5, "purge": 2}
    default, off, on = (
        WalkForwardSplit(**settings, **separate)
        for separate in (
            {},
            {"separate_timestamps": False},
            {"separate_timestamps": True},
        )
    )
    assert default.separate_timestamps is None
    assert bounds(default.split(30)) == bounds(off.split(30)) == [
        (0, 17, 20, 24),
        (0, 22, 25, 29),
    ]
    with pytest.raises(ValueError, match="needs a dataset"):
        on.split(30)


def test_separate_timestamps_on_random_ties():
    rng = np.random.default_rng(3)
    moved = 0
    for _ in range(50):
        data = tied_dataset(np.sort(rng.integers(0, 60, 200)), horizon=4)
        settings = {"n_splits": 5, "test_size": 15, "min_train_size": 10, "embargo": 1}
        splitter = WalkForwardSplit(**settings)
        by_rows = WalkForwardSplit(**settings, separate_timestamps=False)
        folds = splitter.split(data)
        assert_folds_are_sound(folds, len(data), splitter, 5)
        for fold, plain in zip(folds, by_rows.split(data), strict=True):
            ends, start = data.label_end_timestamps_ns, data.timestamps_ns[fold.test[0]]
            assert ends[fold.train].max() < start
            # No more rows are left out than necessary.
            last = fold.train[-1]
            assert last == plain.train[-1] or ends[last + 1] >= start
            moved += last < plain.train[-1]
    assert moved > 10


def test_separate_timestamps_can_fail():
    settings = {"n_splits": 1, "test_size": 2, "min_train_size": 3}
    splitter = WalkForwardSplit(**settings, separate_timestamps=True, purge=1)
    with pytest.raises(ValueError, match="known before"):
        splitter.split(tied_dataset([0, 1, 5, 5, 5, 5, 5, 5, 5, 6], horizon=1))
    with pytest.raises(ValueError, match="needs a dataset"):
        splitter.split(100)


def test_replaced_order(tmp_path):
    """One message that moves an order gives two rows with the same timestamp."""
    path = ref.write_tape(
        tmp_path / "t.lob",
        [
            ref.add(1, 1, ref.BID, 100, 5),
            ref.add(2, 2, ref.ASK, 102, 5),
            ref.add(3, 3, ref.BID, 98, 7),
            ref.cancel(5, 1),
            ref.add(5, 4, ref.BID, 101, 5),
            ref.add(6, 5, ref.ASK, 103, 5),
        ],
    )
    features = lob_engine.extract_features(path, depth=1)
    data = build_alpha_dataset(features, target="midprice")
    # The book with its best bid at 98 never existed between two messages, but
    # both its row and a target looking at it are there.
    assert features.as_numpy()["bid_px"].tolist()[2:] == [100, 98, 101, 101]
    assert data.timestamps_ns.tolist() == [2, 3, 5, 5]
    assert data.y.tolist() == [0.0, -1.0, 1.5, 0.0]
    # On a time grid only the state after the message appears.
    grid = lob_engine.extract_features(path, depth=1, sample_interval_ns=1)
    assert 98 not in grid.as_numpy()["bid_px"]
    assert build_alpha_dataset(grid, target="midprice").y.tolist() == [0, 0, 0.5, 0]


@pytest.mark.parametrize("embargo", [0, 10])
def test_purge_below_the_horizon(embargo):
    data = AlphaDataset(**dataset_fields(50, horizon=5))
    settings = {"n_splits": 2, "test_size": 10, "min_train_size": 5, "embargo": embargo}
    for purge in (0, 4, np.uint8(4)):
        splitter = WalkForwardSplit(**settings, purge=purge)
        with pytest.raises(ValueError, match="below the label horizon"):
            splitter.split(data)
        # Without a dataset there is no horizon to compare with.
        assert_folds_are_sound(splitter.split(50), 50, splitter, int(purge) + embargo)
    assert len(WalkForwardSplit(**settings, purge=5).split(data)) == 2


@pytest.mark.parametrize("mode", ["expanding", "rolling"])
@pytest.mark.parametrize(
    ("purge", "embargo"),
    [
        (np.uint8(255), np.uint8(1)),
        (np.uint8(200), np.uint8(100)),
        (np.int8(127), np.int8(127)),
        (np.int16(200), np.uint8(255)),
        (np.uint64(150), np.int64(150)),
    ],
)
def test_gaps_do_not_overflow(mode, purge, embargo):
    splitter = WalkForwardSplit(
        n_splits=np.int8(2),
        test_size=np.int8(100),
        min_train_size=np.uint8(1),
        purge=purge,
        embargo=embargo,
        mode=mode,
    )
    gap = int(purge) + int(embargo)
    assert gap > 250
    needed = 1 + gap + 200
    for rows in (needed, np.int16(needed), np.uint16(needed)):
        assert_folds_are_sound(splitter.split(rows), needed, splitter, gap)
    for rows in (10, np.uint8(202), np.uint16(needed - 1)):
        with pytest.raises(ValueError, match=f"need {needed} rows"):
            splitter.split(rows)


@pytest.mark.parametrize("purge", [np.uint64(2**64 - 1), np.int64(2**63 - 1), 10**30])
def test_enormous_gaps(purge):
    splitter = WalkForwardSplit(
        n_splits=1, test_size=2, min_train_size=1, purge=purge, embargo=np.uint8(1)
    )
    with pytest.raises(ValueError, match="need"):
        splitter.split(10)


def test_horizon_of_a_dataset_does_not_overflow():
    data = AlphaDataset(**dataset_fields(300, horizon=np.uint8(255)))
    splitter = WalkForwardSplit(
        n_splits=1, test_size=2, min_train_size=1, embargo=np.uint8(1)
    )
    assert_folds_are_sound(splitter.split(data), 300, splitter, 256)


def test_integers_are_stored_as_python_integers():
    names = ["n_splits", "test_size", "min_train_size", "purge", "embargo", "train_size"]
    splitter = WalkForwardSplit(**{name: np.uint8(3) for name in names}, mode="rolling")
    split = SplitIndices(train=np.array([0]), test=np.array([1]), fold=np.uint8(3))
    data = AlphaDataset(**dataset_fields(horizon=np.uint8(3)))
    interval = BootstrapCI(
        **(INTERVAL | dict.fromkeys(["n_resamples", "block_length", "seed"], np.uint8(3)))
    )
    stats = SharpeStats(**(SHARPE | {"n_obs": np.uint8(3), "n_trials": np.uint8(3)}))
    spec = FeatureSpec(
        extracted_depth=np.uint8(3), selected_depth=np.uint8(3), tick_size_nanos=np.uint8(3)
    )
    stored = [getattr(splitter, name) for name in names]
    stored += [spec.extracted_depth, spec.selected_depth, spec.tick_size_nanos]
    stored += [split.fold, data.horizon_steps, stats.n_obs, stats.n_trials]
    stored += [interval.n_resamples, interval.block_length, interval.seed]
    assert all(type(value) is int and value == 3 for value in stored)


def test_purging_covers_targets_across_dropped_rows(tmp_path):
    path = ref.write_tape(tmp_path / "t.lob", random_records(1, 1_500))
    features = lob_engine.extract_features(path, depth=3)
    kept = np.array(assert_dataset_matches(features, 5))
    data = build_alpha_dataset(features, horizon_steps=5)
    splitter = WalkForwardSplit(n_splits=5, test_size=20, min_train_size=20)
    for fold in splitter.split(data):
        # In rows of the feature table, the last training target is known before
        # the first test row.
        assert kept[fold.train].max() + 5 < kept[fold.test].min()


def test_shortest_possible_data():
    splitter = WalkForwardSplit(
        n_splits=3, test_size=4, min_train_size=5, purge=2, embargo=1
    )
    folds = splitter.split(20)
    assert_folds_are_sound(folds, 20, splitter, 3)
    assert len(folds[0].train) == 5
    for rows in (19, 3, 0):
        with pytest.raises(ValueError, match="need 20 rows"):
            splitter.split(rows)
    with pytest.raises(ValueError):
        splitter.split(-1)


@pytest.mark.parametrize(
    "change",
    [
        {"n_splits": 0},
        {"n_splits": 2.0},
        {"test_size": 0},
        {"min_train_size": 0},
        {"purge": -1},
        {"embargo": -1},
        {"embargo": None},
        {"mode": "sliding"},
        {"mode": np.array("rolling")},
        {"purge": np.array(3)},
        {"purge": np.int8(-1)},
        {"n_splits": np.timedelta64(2, "ns")},
        {"n_splits": np.timedelta64(2, "D")},
        {"embargo": np.datetime64(2, "ns")},
        {"separate_timestamps": 1},
        {"train_size": 10},
        {"mode": "rolling", "train_size": 4},
        {"mode": "rolling", "train_size": 0},
    ],
)
def test_invalid_splitter(change):
    with pytest.raises(ValueError):
        WalkForwardSplit(**({"n_splits": 2, "test_size": 5, "min_train_size": 5} | change))


def test_split_indices():
    split = SplitIndices(train=np.array([0, 2]), test=np.array([3, 4]), fold=0)
    assert_frozen(split)
    for train, test, fold in [
        ([0, 3], [3, 4], 0),
        ([5, 6], [3, 4], 0),
        ([1, 0], [3, 4], 0),
        ([0, 1], [3, 3], 0),
        ([-1, 0], [3, 4], 0),
        ([0, 1], [3, 4], -1),
    ]:
        with pytest.raises(ValueError):
            SplitIndices(train=np.array(train), test=np.array(test), fold=fold)
    with pytest.raises(ValueError):
        SplitIndices(train=np.array([], dtype=np.int64), test=np.array([1]), fold=0)


# Models


class MeanModel:
    """Predicts the average target it was trained on."""

    def __init__(self):
        self.mean = NAN

    def fit(self, dataset):
        self.mean = float(dataset.y.mean())
        return self

    def predict(self, features):
        return SignalResult(
            predictions=self.mean + features.X[:, 0],
            timestamps_ns=features.timestamps_ns,
            source_indices=features.source_indices,
            spec=features.spec,
            model_name="mean",
            metadata={"mean": self.mean},
        )


def test_model_protocol():
    model = MeanModel()
    assert isinstance(model, AlphaModel)
    assert not isinstance(object(), AlphaModel)
    data = AlphaDataset(**dataset_fields())
    signal = model.fit(data).predict(data.features)
    assert signal.predictions.tolist() == [1.5, 3.5, 5.5, 7.5]
    np.testing.assert_array_equal(signal.timestamps_ns, data.timestamps_ns)


def test_predictions_do_not_depend_on_labels():
    columns = make_columns(rows=12)
    table = Table(columns)
    model = MeanModel().fit(build_alpha_dataset(table, horizon_steps=3))
    signal = model.predict(build_feature_matrix(table))
    # The newest rows have no label yet, and are scored nevertheless.
    assert signal.source_indices.tolist() == list(range(12))
    # Predictions can be put back into the feature table.
    np.testing.assert_array_equal(
        signal.predictions, model.mean + columns["ofi"][signal.source_indices, 0]
    )
    fields = dataset_fields()
    one, other = (AlphaDataset(**(fields | {"y": y})) for y in (np.zeros(4), np.ones(4)))
    np.testing.assert_array_equal(
        model.predict(one.features).predictions, model.predict(other.features).predictions
    )


def test_signal_result():
    metadata = {"alpha": 0.5}
    signal = SignalResult(**signal_fields(), metadata=metadata)
    assert_frozen(signal)
    metadata["alpha"] = 1.0
    assert signal.metadata == {"alpha": 0.5}
    with pytest.raises(TypeError):
        signal.metadata["alpha"] = 1.0
    with pytest.raises(TypeError):
        hash(signal)
    missing = SignalResult(**(signal_fields() | {"predictions": np.array([1.0, NAN])}))
    assert math.isnan(missing.predictions[1])
    for change in [
        {"predictions": np.zeros(3)},
        {"predictions": np.zeros((2, 1))},
        {"predictions": np.zeros(2, dtype=np.float32)},
        {"predictions": np.array([0.0, INF])},
        {"predictions": np.array([-INF, 0.0])},
        {"timestamps_ns": np.arange(3)},
        {"timestamps_ns": np.array([1, 0])},
        {"source_indices": np.arange(3)},
        {"source_indices": np.array([1, 1])},
        {"source_indices": np.array([-1, 1])},
        {"spec": None},
        {"spec": dataset_fields()["spec"]},
        {"model_name": ""},
        {"model_name": 42},
        {"model_name": ["ridge"]},
    ]:
        with pytest.raises(ValueError):
            SignalResult(**(signal_fields() | change))


def test_spec_of_a_signal_has_no_target():
    signal = SignalResult(**signal_fields())
    assert pickled(signal).spec == signal.spec
    rebuild, (kind, values) = signal.__reduce__()
    assert rebuild(kind, values).spec == signal.spec
    with pytest.raises(ValueError, match="must not have a target"):
        rebuild(kind, values | {"spec": dataset_fields()["spec"]})


def test_metadata_is_stored_as_python_scalars():
    metadata = {
        "solver": np.str_("svd"),
        "rank": np.int8(3),
        "alpha": np.float32(0.5),
        "loss": NAN,
    }
    stored = SignalResult(**signal_fields(), metadata=metadata).metadata
    assert [type(value) for value in stored.values()] == [str, int, float, float]
    assert stored["solver"] == "svd" and stored["rank"] == 3 and stored["alpha"] == 0.5


@pytest.mark.parametrize(
    "metadata",
    [
        {"a": [1]},
        {"a": {}},
        {"a": None},
        {"a": True},
        {"a": 1j},
        {"a": np.array(1.0)},
        {"a": np.timedelta64(1, "ns")},
        {"a": np.timedelta64(1, "D")},
        {"a": np.datetime64(1, "ns")},
        {"a": np.True_},
        *(
            {"a": number}
            for number in (np.finfo(np.longdouble).max, np.finfo(np.longdouble).min)
            if np.finfo(np.longdouble).max > np.finfo(np.float64).max
        ),
        {"": 1},
        {1: 1},
        [("a", 1)],
        None,
    ],
)
def test_invalid_metadata(metadata):
    with pytest.raises(ValueError):
        SignalResult(**signal_fields(), metadata=metadata)


# Evaluation


RETURNS = {
    "returns": np.array([0.1, -0.2, 0.0]),
    "timestamps_ns": np.array([1, 2, 5]),
    "periods_per_year": 252.0,
}
SHARPE = {
    "sharpe": 1.5,
    "std_error": 0.5,
    "t_stat": 3.0,
    "p_value": 0.0027,
    "probabilistic_sharpe": 0.99,
    "deflated_sharpe": 0.8,
    "n_obs": 250,
    "n_trials": 10,
}
INTERVAL = {
    "estimate": 1.5,
    "lower": 0.4,
    "upper": 2.6,
    "confidence_level": 0.95,
    "n_resamples": 1_000,
    "block_length": 20,
    "seed": 0,
}


@pytest.mark.parametrize(
    ("kind", "valid", "change"),
    [
        (ReturnSeries, RETURNS, change)
        for change in [
            {"returns": np.zeros(2)},
            {"returns": np.zeros(3, dtype=np.int64)},
            {"returns": np.array([0.0, NAN, 0.0])},
            {"returns": np.array([0.0, INF, 0.0])},
            {"returns": np.zeros(0), "timestamps_ns": np.zeros(0, dtype=np.int64)},
            {"timestamps_ns": np.array([1, 2, 2])},
            {"timestamps_ns": np.array([1, 3, 2])},
            {"periods_per_year": 0.0},
            {"periods_per_year": -1.0},
            {"periods_per_year": INF},
            {"periods_per_year": NAN},
            {"periods_per_year": np.array(252.0)},
            {"periods_per_year": "252"},
            {"periods_per_year": True},
            {"periods_per_year": None},
            {"periods_per_year": 10**400},
            {"periods_per_year": np.timedelta64(252, "ns")},
            {"periods_per_year": np.timedelta64(252, "D")},
        ]
    ]
    + [
        (SharpeStats, SHARPE, change)
        for change in [
            {"sharpe": INF},
            {"std_error": -0.1},
            {"std_error": INF},
            {"t_stat": -INF},
            {"p_value": 1.1},
            {"p_value": -0.1},
            {"probabilistic_sharpe": 1.1},
            {"deflated_sharpe": -0.1},
            {"n_obs": 0},
            {"n_obs": 10.0},
            {"n_trials": 0},
            *({name: np.array(0.5)} for name in SHARPE),
            *({name: "0.5"} for name in SHARPE),
            *({name: np.timedelta64(1, "ns")} for name in SHARPE),
        ]
    ]
    + [
        (BootstrapCI, INTERVAL, change)
        for change in [
            {"lower": 3.0},
            {"lower": NAN},
            {"upper": INF},
            {"estimate": NAN},
            {"confidence_level": 0.0},
            {"confidence_level": 1.0},
            {"confidence_level": NAN},
            {"n_resamples": 0},
            {"block_length": 0},
            {"seed": -1},
            *({name: np.array(1.0)} for name in INTERVAL),
            *({name: None} for name in INTERVAL),
        ]
    ],
)
def test_invalid_evaluation_types(kind, valid, change):
    kind(**valid)
    with pytest.raises(ValueError):
        kind(**(valid | change))


def test_evaluation_types_are_immutable():
    source = RETURNS | {"returns": RETURNS["returns"].copy()}
    series = ReturnSeries(**source)
    source["returns"][0] = 9
    assert series.returns[0] == 0.1 and len(series) == 3
    for instance in (series, SharpeStats(**SHARPE), BootstrapCI(**INTERVAL)):
        assert_frozen(instance)


def test_statistics_not_computed_are_nan():
    names = [name for name, value in SHARPE.items() if type(value) is float]
    undefined = SHARPE | dict.fromkeys(names, NAN) | {"n_obs": 1}
    stats = SharpeStats(**undefined)
    assert all(math.isnan(getattr(stats, name)) for name in names)
    report = EvalReport(name="flat", sharpe_stats=stats)
    # Every NaN is another object, which must not matter.
    again = SharpeStats(**(undefined | {name: float("nan") for name in names}))
    assert stats == again and hash(stats) == hash(again)
    assert report == EvalReport(name="flat", sharpe_stats=again)
    assert stats != SharpeStats(**(undefined | {"sharpe": 0.0}))
    assert stats != SharpeStats(**(undefined | {"n_obs": 2}))
    assert stats != "stats"


def test_floats_are_stored_as_python_floats():
    series = ReturnSeries(**(RETURNS | {"periods_per_year": np.int64(252)}))
    assert type(series.periods_per_year) is float and series.periods_per_year == 252
    for kind, valid in ((SharpeStats, SHARPE), (BootstrapCI, INTERVAL)):
        names = [name for name, value in valid.items() if type(value) is float]
        instance = kind(**(valid | {name: np.float32(0.5) for name in names}))
        for name in names:
            assert type(getattr(instance, name)) is float, name


@pytest.mark.parametrize(
    "change",
    [
        {"name": ""},
        {"name": 42},
        {"name": ["ofi"]},
        {"sharpe_stats": None},
        {"sharpe_stats": SHARPE},
        {"metrics": {"a": [1.0]}},
        {"metrics": {"a": np.array(1.0)}},
        {"metrics": {"a": "1"}},
        {"metrics": {"a": True}},
        {"metrics": {"a": NAN}},
        {"metrics": {"a": INF}},
        {"metrics": {"": 1.0}},
        {"metrics": {1: 1.0}},
        {"metrics": None},
        {"bootstrap_cis": {"a": INTERVAL}},
        {"bootstrap_cis": {"a": [1]}},
        {"bootstrap_cis": {"": BootstrapCI(**INTERVAL)}},
        {"bootstrap_cis": [BootstrapCI(**INTERVAL)]},
    ],
)
def test_invalid_report(change):
    with pytest.raises(ValueError):
        EvalReport(**({"name": "ofi", "sharpe_stats": SharpeStats(**SHARPE)} | change))


def test_eval_report():
    stats, interval = SharpeStats(**SHARPE), BootstrapCI(**INTERVAL)
    intervals, metrics = {"sharpe": interval}, {"max_drawdown": -3.0}
    report = EvalReport(
        name="ofi", sharpe_stats=stats, bootstrap_cis=intervals, metrics=metrics
    )
    assert_frozen(report)
    intervals.clear()
    metrics.clear()
    assert report.bootstrap_cis == {"sharpe": interval}
    assert report.metrics == {"max_drawdown": -3.0}
    with pytest.raises(TypeError):
        report.metrics["max_drawdown"] = 0.0
    with pytest.raises(TypeError):
        report.bootstrap_cis["sharpe"] = interval
    assert EvalReport(name="ofi", sharpe_stats=stats).bootstrap_cis == {}
    counted = EvalReport(name="ofi", sharpe_stats=stats, metrics={"fills": np.int64(3)})
    assert type(counted.metrics["fills"]) is float


# All domain types


def every_type():
    spec = FeatureSpec(**SPEC)
    interval, stats = BootstrapCI(**INTERVAL), SharpeStats(**(SHARPE | {"t_stat": NAN}))
    return [
        spec,
        AlphaDataset(**dataset_fields()),
        FeatureMatrix(**matrix_fields()),
        AlphaDataset(**dataset_fields()).features,
        SignalResult(**signal_fields(), metadata={"alpha": 0.5}),
        SplitIndices(train=np.array([0, 2]), test=np.array([3]), fold=1),
        WalkForwardSplit(n_splits=2, test_size=5, min_train_size=5, purge=0).split(20)[1],
        WalkForwardSplit(n_splits=2, test_size=5, min_train_size=5, embargo=1),
        ReturnSeries(**RETURNS),
        interval,
        stats,
        EvalReport(
            name="ofi",
            sharpe_stats=stats,
            bootstrap_cis={"sharpe": interval},
            metrics={"max_drawdown": -3.0},
        ),
    ]


@pytest.mark.parametrize("duplicate", [pickled, copy.deepcopy, copy.copy])
@pytest.mark.parametrize("index", range(len(every_type())))
def test_copies_are_as_immutable(index, duplicate):
    original = every_type()[index]
    twin = duplicate(original)
    assert type(twin) is type(original) and twin is not original
    assert_frozen(twin)
    for field in dataclasses.fields(original):
        old, new = getattr(original, field.name), getattr(twin, field.name)
        assert type(new) is type(old)
        if isinstance(old, np.ndarray):
            np.testing.assert_array_equal(new, old)
        elif isinstance(old, MappingProxyType):
            assert new == old and new is not old
        else:
            assert new == old or math.isnan(old) and math.isnan(new)


def test_pickles_are_validated():
    rebuild, (kind, values) = AlphaDataset(**dataset_fields()).__reduce__()
    for y in (
        StoredArray(bytes(24), (3,)),
        StoredArray(np.full(4, NAN).tobytes(), (4,)),
        StoredArray(bytearray(32), (4,)),
    ):
        with pytest.raises(ValueError):
            rebuild(kind, values | {"y": y})


def test_internal_storage_is_not_an_argument():
    checked = 0
    for instance in every_type():
        fields = {f.name: getattr(instance, f.name) for f in dataclasses.fields(instance)}
        for name in array_fields_of(instance):
            stored = stored_array(instance, name)
            for data in (stored.data, bytearray(stored.data)):
                with pytest.raises(ValueError, match="plain array"):
                    type(instance)(**(fields | {name: stored._replace(data=data)}))
            size = getattr(instance, name).nbytes
            for change in [
                {"data": bytearray(stored.data)},
                {"data": memoryview(stored.data)},
                {"data": np.frombuffer(stored.data)},
                {"data": stored.data[: stored.offset + size - 1]},
                {"shape": (*stored.shape, 1)},
                {"shape": (-1, *stored.shape[1:])},
                {"shape": (stored.shape[0] + 1000, *stored.shape[1:])},
                {"shape": (1.0, *stored.shape[1:])},
                {"shape": list(stored.shape)},
                {"offset": -8},
                {"offset": stored.offset + 1},
                {"offset": len(stored.data)},
                {"offset": 0.0},
            ]:
                with pytest.raises(ValueError):
                    build_trusted(type(instance), **{name: stored._replace(**change)})
            with pytest.raises(TypeError):
                build_trusted(type(instance), **{name: getattr(instance, name)})
            checked += 1
    assert checked == 21


def test_plain_dictionaries():
    signal = SignalResult(**signal_fields(), metadata={"alpha": 0.5})
    plain = signal.to_dict()
    assert list(plain) == [field.name for field in dataclasses.fields(signal)]
    assert type(plain["metadata"]) is dict and plain["metadata"] == {"alpha": 0.5}
    assert plain["spec"] == dataclasses.asdict(signal.spec)
    np.testing.assert_array_equal(plain["predictions"], signal.predictions)

    interval, stats = BootstrapCI(**INTERVAL), SharpeStats(**SHARPE)
    report = EvalReport(
        name="ofi", sharpe_stats=stats, bootstrap_cis={"a": interval}, metrics={"b": 1}
    )
    assert report.to_dict() == {
        "name": "ofi",
        "sharpe_stats": SHARPE,
        "bootstrap_cis": {"a": INTERVAL},
        "metrics": {"b": 1.0},
    }


def test_types_are_final():
    for instance in every_type():
        assert type(instance).__final__


def test_types_with_mappings_cannot_be_hashed():
    for instance in every_type():
        if any(
            isinstance(getattr(instance, field.name), MappingProxyType)
            for field in dataclasses.fields(instance)
        ):
            assert type(instance).__hash__ is None
        else:
            hash(instance)


def array_fields_of(instance):
    names = [field.name for field in dataclasses.fields(instance)]
    return [n for n in names if isinstance(getattr(instance, n), np.ndarray)]


@pytest.mark.parametrize("subclass", [np.ma.MaskedArray, np.matrix, np.recarray])
def test_array_subclasses_are_refused(subclass):
    checked = 0
    for instance in every_type():
        fields = {f.name: getattr(instance, f.name) for f in dataclasses.fields(instance)}
        for name in array_fields_of(instance):
            values = fields[name]
            if subclass is np.ma.MaskedArray:
                mask = np.zeros(values.shape, dtype=bool)
                mask.flat[0] = True
                values = np.ma.array(values, mask=mask)
            else:
                values = values.copy().view(subclass)
            with pytest.raises(ValueError, match="plain array"):
                type(instance)(**(fields | {name: values}))
            checked += 1
    assert checked == 6 + 2 * 3 + 3 + 2 * 2 + 2


def test_memory_mapped_arrays_are_accepted(tmp_path):
    mapped = np.memmap(tmp_path / "y", dtype=np.float64, mode="w+", shape=4)
    data = AlphaDataset(**(dataset_fields() | {"y": mapped}))
    mapped[:] = 1
    assert data.y.tolist() == [0] * 4


def test_memory_mapped_arrays_cannot_supply_their_own_storage(tmp_path):
    mapped = np.memmap(tmp_path / "r", dtype=np.float64, mode="w+", shape=2)
    storage = bytearray(16)
    mapped.tobytes = lambda *_: storage
    series = ReturnSeries(mapped, np.arange(2), 252.0)
    storage[:] = b"\x01" * 16
    assert series.returns.tolist() == [0, 0] and type(series.returns.base) is bytes
    assert_frozen(series)


def test_infinite_metadata_is_kept():
    for value in (INF, -INF, np.float32(INF), np.longdouble(-INF)):
        signal = SignalResult(**signal_fields(), metadata={"a": value})
        assert signal.metadata["a"] == value


def test_evaluator_protocol():
    class Dummy:
        def evaluate(self, returns):
            stats = SharpeStats(**(SHARPE | {"n_obs": len(returns)}))
            return EvalReport(name="dummy", sharpe_stats=stats)

    assert isinstance(Dummy(), Evaluator)
    assert not isinstance(object(), Evaluator)
    assert Dummy().evaluate(ReturnSeries(**RETURNS)).sharpe_stats.n_obs == 3


# Packaging


@pytest.mark.parametrize("name", ["alpha", "eval"])
def test_import_without_extras_or_extension(name):
    code = (
        "import sys\n"
        "for name in ('polars', 'pyarrow', 'lob_engine._core'):\n"
        "    sys.modules[name] = None\n"
        f"import lob_engine.{name} as package\n"
        "assert all(hasattr(package, name) for name in package.__all__)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
