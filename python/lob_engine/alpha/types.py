"""Data contracts of the alpha layer (RFC 0003 section 1).

Every type here is immutable: attributes cannot be reassigned, arrays are private
copies in read-only memory, and numbers and strings are stored as plain Python
objects. Types that hold arrays compare by identity.
"""

import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, Protocol, Self, final, runtime_checkable

import numpy as np
import numpy.typing as npt

from .._validation import (
    MAX_ROWS,
    Immutable,
    IntLike,
    RowBlock,
    StoredArray,
    array_fields,
    build_trusted,
    check_increasing,
    check_int,
    check_mapping,
    check_name,
    check_rows,
    check_scalar,
    stored_array,
    take_rows,
)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class FeatureSpec(Immutable):
    """Where the numbers of a dataset come from. None stands for "unknown"."""

    extracted_depth: int
    """Levels K the features were extracted with; ``imbalance_lk`` covers them."""
    selected_depth: int
    """Levels D whose order flow imbalance is used, at most K."""
    target: str | None = None
    """Price whose change is the target; None without labels."""
    horizon_steps: int | None = None
    """Rows of the feature table from a row to its label; None without labels."""
    tick_size_nanos: int | None = None
    """Size of a tick in billionths of the currency."""
    symbol: str | None = None
    sample_interval_ns: int | None = None
    """Distance of rows on a time grid, or 0 for a row after every event."""
    source_id: str | None = None
    """Name the caller gave to the feature table. Row numbers are only unique
    within one table."""

    def __post_init__(self) -> None:
        extracted = check_int("extracted_depth", self.extracted_depth, 1)
        selected = check_int("selected_depth", self.selected_depth, 1, extracted)
        object.__setattr__(self, "extracted_depth", extracted)
        object.__setattr__(self, "selected_depth", selected)
        if (self.target is None) != (self.horizon_steps is None):
            raise ValueError("target and horizon_steps go together")
        minimums = {"horizon_steps": 1, "tick_size_nanos": 1, "sample_interval_ns": 0}
        for name, minimum in minimums.items():
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, check_int(name, value, minimum))
        for name in ("target", "symbol", "source_id"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, check_name(name, value))


def check_feature_names(names: object, columns: int, spec: object) -> tuple[str, ...]:
    """Returns the names of so many columns, which must agree with the spec."""
    if not isinstance(names, (tuple, list)):
        raise ValueError("feature_names must be a tuple of names")
    names = tuple(check_name("feature name", name) for name in names)
    if not names or len(names) != columns:
        raise ValueError(f"{len(names)} feature_names for {columns} columns")
    if len(set(names)) != len(names):
        raise ValueError("feature_names must be unique")
    if not isinstance(spec, FeatureSpec):
        raise ValueError(f"spec must be a FeatureSpec, not {spec!r}")
    levels = sum(re.fullmatch("ofi_l[0-9]+", name) is not None for name in names)
    if levels != spec.selected_depth:
        raise ValueError(
            f"{levels} features ofi_l* for a selected_depth of {spec.selected_depth}"
        )
    return names


def _check_features(
    X: npt.NDArray[np.float64], names: object, spec: object
) -> tuple[str, ...]:
    """Checks what datasets with and without labels share; returns the names."""
    names = check_feature_names(names, X.shape[1], spec)
    if not np.isfinite(X).all():
        raise ValueError("X must be finite")
    return names


def check_same_features(
    names: tuple[str, ...],
    spec: FeatureSpec,
    expected_names: tuple[str, ...],
    expected_spec: FeatureSpec,
) -> None:
    """Raises ValueError unless both descriptions can be of the same features.

    None is compatible with any value. Not compared are target and horizon, which
    only labels have, and `source_id`, since other tables have the same features.
    """
    if names != expected_names:
        given, wanted = set(names), set(expected_names)
        missing = [name for name in expected_names if name not in given]
        extra = [name for name in names if name not in wanted]
        difference = "reordered"
        if missing or extra:
            difference = f"missing {missing}, extra {extra}"
        raise ValueError(f"features differ from those of the training data: {difference}")
    for name in (
        "extracted_depth",
        "selected_depth",
        "tick_size_nanos",
        "symbol",
        "sample_interval_ns",
    ):
        value, expected = getattr(spec, name), getattr(expected_spec, name)
        if value is not None and expected is not None and value != expected:
            raise ValueError(
                f"{name} is {value!r}, but {expected!r} for the training data"
            )


@final
@array_fields(X=(np.float64, 2), timestamps_ns=(np.int64, 1), source_indices=(np.int64, 1))
@dataclass(frozen=True, slots=True, eq=False)
class FeatureMatrix(Immutable):
    """Features without labels: all that a model may see when it predicts.

    Rows are in time order. Several rows may share a timestamp, so only
    `source_indices` identifies a row.
    """

    X: npt.NDArray[np.float64]
    """Shape (n, p), finite."""
    timestamps_ns: npt.NDArray[np.int64]
    """Time at which each row was known, shape (n,), non-decreasing."""
    source_indices: npt.NDArray[np.int64]
    """Row numbers in the feature table, shape (n,), strictly increasing."""
    feature_names: tuple[str, ...]
    """Unique names of the p columns of X."""
    spec: FeatureSpec
    """Has neither target nor horizon."""

    def __post_init__(self) -> None:
        names = _check_features(self.X, self.feature_names, self.spec)
        object.__setattr__(self, "feature_names", names)
        check_rows(self.timestamps_ns, self.source_indices)
        if len(self.X) != len(self):
            raise ValueError(f"X has {len(self.X)} rows for {len(self)} timestamps")
        if self.spec.target is not None:
            raise ValueError("the spec of a FeatureMatrix must not have a target")

    def __len__(self) -> int:
        return len(self.timestamps_ns)

    def take(self, rows: slice | npt.NDArray[np.integer]) -> "FeatureMatrix":
        """The given rows: a slice, or an array of strictly increasing numbers.

        They are copied into memory of their own, out of which the other rows
        cannot be reached.
        """
        return take_rows(self, rows, len(self))


@final
@array_fields(
    X=(np.float64, 2),
    y=(np.float64, 1),
    timestamps_ns=(np.int64, 1),
    source_indices=(np.int64, 1),
    label_end_indices=(np.int64, 1),
    label_end_timestamps_ns=(np.int64, 1),
)
@dataclass(frozen=True, slots=True, eq=False)
class AlphaDataset(Immutable):
    """Features and the price changes that followed them.

    Rows are in time order, as in `FeatureMatrix`. They are only those whose
    label is available, which is not known until the label ends.
    """

    X: npt.NDArray[np.float64]
    """Features, shape (n, p), finite."""
    y: npt.NDArray[np.float64]
    """Targets, shape (n,), finite."""
    timestamps_ns: npt.NDArray[np.int64]
    """Time at which each feature row was known, shape (n,), non-decreasing."""
    source_indices: npt.NDArray[np.int64]
    """Row numbers in the feature table, shape (n,), strictly increasing."""
    label_end_indices: npt.NDArray[np.int64]
    """Row of the feature table each target looks at: source row plus horizon."""
    label_end_timestamps_ns: npt.NDArray[np.int64]
    """Time at which each target was known, shape (n,), non-decreasing."""
    feature_names: tuple[str, ...]
    """Unique names of the p columns of X."""
    spec: FeatureSpec
    """Has a target and a horizon."""

    def __post_init__(self) -> None:
        names = _check_features(self.X, self.feature_names, self.spec)
        object.__setattr__(self, "feature_names", names)
        for name in ("X", "y", "source_indices", "label_end_indices"):
            if len(getattr(self, name)) != len(self):
                raise ValueError(
                    f"{name} has {len(getattr(self, name))} rows for {len(self)} timestamps"
                )
        check_rows(self.timestamps_ns, self.source_indices)
        if not np.isfinite(self.y).all():
            raise ValueError("y must be finite")
        if self.spec.horizon_steps is None:
            raise ValueError("the spec of an AlphaDataset needs a target and a horizon")
        check_increasing("label_end_indices", self.label_end_indices)
        # Neither side is negative, so the difference cannot overflow.
        distance = self.label_end_indices - self.source_indices
        if (distance != self.spec.horizon_steps).any():
            raise ValueError("label_end_indices must be source_indices plus the horizon")
        label_ends = self.label_end_timestamps_ns
        if len(label_ends) != len(self):
            raise ValueError(
                f"label_end_timestamps_ns has {len(label_ends)} rows for "
                f"{len(self)} timestamps"
            )
        if (label_ends[1:] < label_ends[:-1]).any():
            raise ValueError("label_end_timestamps_ns must not decrease")
        _check_clock(self)

    def __len__(self) -> int:
        return len(self.timestamps_ns)

    @property
    def horizon_steps(self) -> int:
        """How many rows of the feature table each target looks ahead."""
        horizon = self.spec.horizon_steps
        assert horizon is not None, "checked by the constructor"
        return horizon

    @property
    def features(self) -> FeatureMatrix:
        """The same rows without labels.

        Shares the memory of X, times and source rows, which holds these rows
        only; labels are stored elsewhere.
        """
        arrays = ("X", "timestamps_ns", "source_indices")
        return build_trusted(
            FeatureMatrix,
            **{name: stored_array(self, name) for name in arrays},
            feature_names=self.feature_names,
            spec=replace(self.spec, target=None, horizon_steps=None),
        )

    def take(self, rows: slice | npt.NDArray[np.integer]) -> "AlphaDataset":
        """The given rows: a slice, or an array of strictly increasing numbers.

        They are copied into memory of their own, out of which the other rows
        cannot be reached.
        """
        return take_rows(self, rows, len(self))


def _check_clock(dataset: AlphaDataset) -> None:
    """Raises ValueError if rows and label ends disagree about the time."""
    wrong = clock_contradiction(
        dataset.source_indices,
        dataset.timestamps_ns,
        dataset.label_end_indices,
        dataset.label_end_timestamps_ns,
    )
    if wrong:
        raise ValueError(f"a label ends at {wrong} its end")


def clock_contradiction(
    rows: npt.NDArray[np.int64],
    times: npt.NDArray[np.int64],
    others: npt.NDArray[np.int64],
    other_times: npt.NDArray[np.int64],
) -> str | None:
    """How `others` contradict the times of `rows`, or None if they do not.

    Both are rows of the same feature table, where a later row is never earlier.
    So the time of another row lies between those of the known rows around it, and
    if it is a known row itself, both are that row and leave one possible time.
    """
    # The last known row up to each of the others, if any.
    before = np.searchsorted(rows, others, side="right") - 1
    known = before >= 0
    if (other_times[known] < times[before[known]]).any():
        return "an earlier time than a row before"
    # The first known row from each of the others on, if any.
    after = np.searchsorted(rows, others, side="left")
    known = after < len(rows)
    if (other_times[known] > times[after[known]]).any():
        return "a later time than a row after"
    return None


def count_known(dataset: AlphaDataset, row: int, time: int, embargo: int) -> int:
    """Number of leading rows whose label was known when a source row appeared.

    Their labels end more than `embargo` source rows before `row`, and at a
    timestamp before `time`. Rows can share a timestamp, so neither implies the
    other.
    """
    # In Python integers, which cannot overflow. Labels never end before row 1.
    limit = max(0, row - embargo)
    return min(
        int(np.searchsorted(dataset.label_end_indices, limit, side="left")),
        int(np.searchsorted(dataset.label_end_timestamps_ns, time, side="left")),
    )


@final
@array_fields(
    predictions=(np.float64, 1), timestamps_ns=(np.int64, 1), source_indices=(np.int64, 1)
)
@dataclass(frozen=True, slots=True, eq=False)
class SignalResult(Immutable):
    """Predictions of a model, one per row of the features it was given."""

    predictions: npt.NDArray[np.float64]
    """NaN stands for "no prediction"; infinities are refused."""
    timestamps_ns: npt.NDArray[np.int64]
    """Copied from the features, non-decreasing."""
    source_indices: npt.NDArray[np.int64]
    """Copied from the features, to join predictions with other tables."""
    spec: FeatureSpec
    """Copied from the features, so it has neither target nor horizon. Its
    `source_id` tells which table is meant."""
    model_name: str
    metadata: Mapping[str, str | float | int] = field(default_factory=dict)
    """Strings and real numbers by non-empty name; stored as a read-only copy."""

    __hash__ = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        check_rows(self.timestamps_ns, self.source_indices)
        predictions = self.predictions
        if len(predictions) != len(self.timestamps_ns):
            raise ValueError(
                f"{len(predictions)} predictions for {len(self.timestamps_ns)} timestamps"
            )
        if np.isinf(predictions).any():
            raise ValueError("predictions must be finite, or NaN for no prediction")
        if not isinstance(self.spec, FeatureSpec):
            raise ValueError(f"spec must be a FeatureSpec, not {self.spec!r}")
        if self.spec.target is not None or self.spec.horizon_steps is not None:
            raise ValueError("the spec of a SignalResult must not have a target")
        metadata = {
            key: check_scalar(f"metadata[{key!r}]", value)
            for key, value in check_mapping("metadata", self.metadata).items()
        }
        object.__setattr__(self, "model_name", check_name("model_name", self.model_name))
        object.__setattr__(self, "metadata", MappingProxyType(metadata))

    def to_dict(self) -> dict[str, Any]:
        """The fields as plain dicts and (read-only) arrays.

        `dataclasses.asdict` cannot copy the read-only mapping.
        """
        return {
            "predictions": self.predictions,
            "timestamps_ns": self.timestamps_ns,
            "source_indices": self.source_indices,
            "spec": asdict(self.spec),
            "model_name": self.model_name,
            "metadata": dict(self.metadata),
        }


@final
@array_fields(train=(np.int64, 1), test=(np.int64, 1))
@dataclass(frozen=True, slots=True, eq=False)
class SplitIndices(Immutable):
    """Row numbers of one fold; all training rows precede all test rows.

    They count the rows of the dataset that was split, not of the feature table.
    """

    train: npt.NDArray[np.int64]
    test: npt.NDArray[np.int64]
    fold: int
    """Number of the fold, from 0."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "fold", check_int("fold", self.fold, 0))
        for name in ("train", "test"):
            rows = getattr(self, name)
            if not len(rows):
                raise ValueError(f"{name} must not be empty")
            check_increasing(name, rows)
        if self.train[-1] >= self.test[0]:
            raise ValueError("train must end before test begins")

    def __reduce__(self) -> tuple[Any, ...]:
        train, test = stored_array(self, "train"), stored_array(self, "test")
        if train.block is None or test.block is None:
            return Immutable.__reduce__(self)
        # A fold of a splitter: ranges of blocks that it shares with others.
        ranges = (
            (stored.block, slice_.start, slice_.stop)
            for stored, slice_ in ((train, self.train_slice), (test, self.test_slice))
        )
        return _rebuild_fold, (*ranges, self.fold)

    @property
    def train_slice(self) -> slice:
        """`train` as slice(start, stop); ValueError if it has gaps."""
        return _as_slice("train", self.train)

    @property
    def test_slice(self) -> slice:
        """`test` as slice(start, stop); ValueError if it has gaps."""
        return _as_slice("test", self.test)


def _rebuild_fold(
    train: tuple[RowBlock, int, int], test: tuple[RowBlock, int, int], fold: int
) -> SplitIndices:
    """A fold made of ranges of row numbers, checked in constant time."""
    if train[2] > test[1]:
        raise ValueError("train must end before test begins")
    return build_trusted(
        SplitIndices,
        train=train[0].rows(*train[1:]),
        test=test[0].rows(*test[1:]),
        fold=check_int("fold", fold, 0),
    )


def _as_slice(name: str, rows: npt.NDArray[np.int64]) -> slice:
    start, stop = int(rows[0]), int(rows[-1]) + 1
    if stop - start != len(rows):
        raise ValueError(f"{name} has gaps, so it is not a slice")
    return slice(start, stop)


@runtime_checkable
class AlphaModel(Protocol):
    """What a model has to offer. Implementations need not inherit from this.

    `run_walk_forward` also needs `copy.deepcopy` to return a model that predicts the
    same and shares no state that changes, because results keep such copies
    (`FoldResult`). Both are obligations of the model: only its type is checked.
    """

    def fit(self, dataset: AlphaDataset) -> Self:
        """Learns from `dataset` and returns the model itself."""
        ...

    def predict(self, features: FeatureMatrix) -> SignalResult:
        """Predicts every row of `features`, which carry no labels."""
        ...


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class WalkForwardSplit(Immutable):
    """Splits a time series into folds that train on the past only.

    The test blocks have `test_size` rows each, follow each other without gaps
    and end at the last row. Before each block, at least `purge + embargo` rows
    are left out of training, so that in every fold
    ``max(train) + purge + embargo < min(test)``.
    """

    n_splits: int
    test_size: int
    min_train_size: int
    """Fewest training rows acceptable in any fold."""
    purge: int | None = None
    """Rows whose targets could overlap the test block. None means the horizon
    of the dataset; an explicit value must not be below it. Purged are rows of
    the dataset, which is more than necessary where rows have been dropped."""
    embargo: int = 0
    """Further rows left out, against serial correlation."""
    mode: Literal["expanding", "rolling"] = "expanding"
    """Whether to train on the whole past or on the most recent part."""
    train_size: int | None = None
    """Longest training window in rolling mode, by default `min_train_size`.
    Early folds may have fewer rows, but never less than `min_train_size`."""
    separate_timestamps: bool | None = None
    """Whether to leave out more rows until every training label was known at an
    earlier timestamp than the first test row. Otherwise the two can be equal,
    because rows can share a timestamp. None means yes for a dataset, and no for
    a mere number of rows, which has no timestamps. Training ends at whichever cutoff comes
    first, this one or `purge + embargo` rows; they do not add up."""

    def __post_init__(self) -> None:
        minimums = {"n_splits": 1, "test_size": 1, "min_train_size": 1, "embargo": 0}
        if self.purge is not None:
            minimums["purge"] = 0
        for name, minimum in minimums.items():
            number = check_int(name, getattr(self, name), minimum)
            object.__setattr__(self, name, number)
        mode = check_name("mode", self.mode)
        if mode not in ("expanding", "rolling"):
            raise ValueError(f"mode must be 'expanding' or 'rolling', not {mode!r}")
        object.__setattr__(self, "mode", mode)
        if self.train_size is not None:
            if mode != "rolling":
                raise ValueError("train_size only applies to rolling mode")
            window = check_int("train_size", self.train_size, self.min_train_size)
            object.__setattr__(self, "train_size", window)
        if not isinstance(self.separate_timestamps, (bool, type(None))):
            raise ValueError("separate_timestamps must be True, False or None")

    def split(self, data: AlphaDataset | IntLike) -> tuple[SplitIndices, ...]:
        """Returns the folds, oldest first, for a dataset or a number of rows.

        The horizon behind a mere number of rows is unknown, so that needs an
        explicit `purge`, whose choice is up to the caller. Raises ValueError if
        `purge` is missing or below the horizon of the dataset, or if there are
        too few rows for all folds. The folds share memory, which covers only
        rows that are in one of them.
        """
        dataset = data if isinstance(data, AlphaDataset) else None
        if dataset is not None:
            rows, horizon = len(dataset), dataset.horizon_steps
        else:
            rows, horizon = check_int("number of rows", data, 0, MAX_ROWS), 0
            if self.purge is None:
                raise ValueError("a number of rows has no horizon: set purge explicitly")
            if self.separate_timestamps:
                raise ValueError("separate_timestamps needs a dataset")
        purge = horizon if self.purge is None else self.purge
        if purge < horizon:
            raise ValueError(
                f"purge of {purge} is below the label horizon, which is {horizon} "
                "rows of the original feature table"
            )
        gap = purge + self.embargo
        first_test = rows - self.n_splits * self.test_size
        if first_test - gap < self.min_train_size:
            needed = self.min_train_size + gap + self.n_splits * self.test_size
            raise ValueError(f"{self.n_splits} folds need {needed} rows, not {rows}")

        bounds = []
        for fold in range(self.n_splits):
            test_start = first_test + fold * self.test_size
            train_end = test_start - gap
            if dataset is not None and self.separate_timestamps is not False:
                train_end = min(train_end, _labels_known_before(dataset, test_start))
                if train_end < self.min_train_size:
                    raise ValueError(
                        f"fold {fold} has only {train_end} training rows with labels "
                        "known before its first test timestamp"
                    )
            train_start = 0
            if self.mode == "rolling":
                train_start = max(0, train_end - (self.train_size or self.min_train_size))
            bounds.append((train_start, train_end, test_start))

        numbers = _RowNumbers(
            block
            for train_start, train_end, test_start in bounds
            for block in (
                (train_start, train_end),
                (test_start, test_start + self.test_size),
            )
        )
        return tuple(
            build_trusted(
                SplitIndices,
                train=numbers.block(train_start, train_end),
                test=numbers.block(test_start, test_start + self.test_size),
                fold=fold,
            )
            for fold, (train_start, train_end, test_start) in enumerate(bounds)
        )


class _RowNumbers:
    """Storage for ranges of row numbers; those that overlap or touch share it."""

    def __init__(self, blocks: Iterable[tuple[int, int]]):
        merged: list[tuple[int, int]] = []
        for start, stop in sorted(blocks):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
            else:
                merged.append((start, stop))
        self._starts = [start for start, _ in merged]
        self._blocks = [RowBlock(start, stop) for start, stop in merged]

    def block(self, start: int, stop: int) -> StoredArray:
        return self._blocks[bisect_right(self._starts, start) - 1].rows(start, stop)


def _labels_known_before(dataset: AlphaDataset, row: int) -> int:
    """Number of leading rows whose label ends at a timestamp before that of `row`."""
    start = dataset.timestamps_ns[row]
    return int(np.searchsorted(dataset.label_end_timestamps_ns, start, side="left"))
