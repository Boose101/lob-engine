"""Walk-forward runs that do what could have been done at the time (RFC 0003
section 1.7)."""

import copy
import math
import warnings
import weakref
from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass
from typing import Any, Literal, final

import numpy as np
import numpy.typing as npt

from .._validation import Immutable, check_float, check_int, check_name
from .linear import (
    ExpandingFits,
    LinearFit,
    OlsModel,
    RidgeModel,
    SelectedRidgeModel,
)
from .types import (
    AlphaDataset,
    AlphaModel,
    FeatureMatrix,
    FeatureSpec,
    SignalResult,
    check_feature_names,
    check_same_features,
    clock_contradiction,
    count_known,
)

_COMPARED = 65_536
"""Rows of features that are compared at a time."""
_SKIPPED = "skipped"
"""Model name of a signal without predictions, because there was no model."""


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CausalSchedule(Immutable):
    """When to train and what to predict, in rows of a causal `FeatureMatrix`.

    Test blocks are counted from the first row, so that rows which come later
    cannot move them. `WalkForwardSplit` counts labelled rows from the end.
    """

    first_test: int
    """Row at which the first test block begins, from 0."""
    test_size: int
    """Rows of a block; the last one may be shorter."""
    min_train_size: int
    """Fewest labelled rows to train on. A block for which fewer are known gets no
    predictions, but stays where it is."""
    embargo: int = 0
    """Source rows left out between the end of the last training label and the
    block, against serial correlation."""
    mode: Literal["expanding", "rolling"] = "expanding"
    """Whether to train on the whole past or on the most recent part."""
    train_size: int | None = None
    """Longest training window in rolling mode, by default `min_train_size`."""

    def __post_init__(self) -> None:
        minimums = {"first_test": 0, "test_size": 1, "min_train_size": 1, "embargo": 0}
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

    @property
    def window(self) -> int | None:
        """Most labelled rows to train on; None if there is no limit."""
        if self.mode == "expanding":
            return None
        return self.train_size or self.min_train_size


class _DetachedModel:
    """Replaces the slot `model` of `FoldResult`, so that nobody else can change it.

    The model is copied when it is stored and again at every access. So neither the
    instance that was fitted nor one read from the result is the one kept there. It
    is stored once and not replaced. This object has no way to the stored model but
    `__get__`, which copies; the slot itself is private to this module.
    """

    __slots__ = ()

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        return _detached(_stored_model(instance))

    def __set__(self, instance: Any, model: object) -> None:
        try:
            _stored_model(instance)
        except AttributeError:
            _model_slot.__set__(instance, _detached(model))
        else:
            raise FrozenInstanceError("the model of a fold cannot be replaced")


def _detached(model: object) -> object:
    """An independent copy of a model; None stays None."""
    if model is None:
        return None
    if isinstance(model, type) or not isinstance(model, AlphaModel):
        raise ValueError(f"model must be an instance with fit and predict: {model!r}")
    try:
        twin = copy.deepcopy(model)
    except MemoryError:
        raise  # Says nothing about the model.
    except Exception as error:
        raise ValueError(f"a model must support copy.deepcopy: {model!r}") from error
    if twin is model or type(twin) is not type(model):
        raise ValueError(f"copy.deepcopy must return another model like {model!r}")
    return twin


def _stored_model(fold: "FoldResult") -> AlphaModel | None:
    """The model itself, only for checks that do not hand it on."""
    model: AlphaModel | None = _model_slot.__get__(fold)
    return model


def _linear_fit(model: object) -> LinearFit | None:
    """The fit of a model of this package; None for custom models."""
    if not isinstance(model, OlsModel | RidgeModel | SelectedRidgeModel):
        return None
    try:
        return model.result
    except RuntimeError:
        raise ValueError("the model of a fold must have been fitted") from None


@final
@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class FoldResult(Immutable):
    """One test block: the model trained before it and its predictions.

    A block is skipped if too few labelled rows were known when it began. Its
    `model` is then None, `train_mean` and all predictions are NaN, and `n_train`
    says how many rows there were.
    """

    fold: int
    """Number of the block, from 0."""
    model: AlphaModel | None
    """As it was after predicting the block. Every access returns a new independent
    copy, so fitting it again does not change the result, and neither does fitting
    the instance the copy was made of. For a custom model, this is as true as its
    `copy.deepcopy` makes it (`run_walk_forward`)."""
    signal: SignalResult
    """One prediction for every causal row of the block, labelled or not. Its name
    is ``skipped`` if there is no model."""
    train_mean: float
    """Average target of the training rows: the forecast to beat."""
    n_train: int
    """Labelled rows known before the block, within the training window. The model
    was trained on them, unless the block was skipped."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "fold", check_int("fold", self.fold, 0))
        if not isinstance(self.signal, SignalResult) or not len(self.signal.predictions):
            raise ValueError("signal must be a SignalResult with at least one row")
        train_mean = check_float("train_mean", self.train_mean)
        object.__setattr__(self, "train_mean", train_mean)
        model = _stored_model(self)
        skipped = model is None
        n_train = check_int("n_train", self.n_train, 0 if skipped else 1)
        object.__setattr__(self, "n_train", n_train)
        if skipped:
            if not (math.isnan(train_mean) and np.isnan(self.signal.predictions).all()):
                raise ValueError("without a model, train_mean and predictions must be NaN")
            if self.signal.model_name != _SKIPPED:
                raise ValueError(f"the signal of a skipped block must be named {_SKIPPED}")
        elif not math.isfinite(train_mean):
            raise ValueError("train_mean must be finite if there is a model")
        fit = _linear_fit(model)
        if fit is None:
            return
        assert isinstance(model, OlsModel | RidgeModel | SelectedRidgeModel)
        if self.signal.model_name != model._name:
            raise ValueError(
                f"the signal of this model must be named {model._name}, not "
                f"{self.signal.model_name}"
            )
        if fit.n_obs != n_train:
            raise ValueError(f"model was fitted to {fit.n_obs} rows, not {n_train}")
        about = {"penalty": fit.penalty, "rank": fit.rank, "n_obs": fit.n_obs}
        if self.signal.metadata != about:
            raise ValueError(
                f"the metadata of the signal must be those of the model, {about}, not "
                f"{dict(self.signal.metadata)}"
            )


# Out of reach from here on: the class now has the descriptor in its place.
_model_slot: Any = vars(FoldResult)["model"]
setattr(FoldResult, "model", _DetachedModel())


@final
@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class WalkForwardResult(Immutable):
    """The blocks of a run, and what their predictions are about."""

    folds: tuple[FoldResult, ...]
    """In time order, at least one."""
    target: str
    """What the models were trained to predict, from the spec of the dataset."""
    horizon_steps: int
    source_id: str | None
    """Name of the feature table; None if the caller gave none."""
    feature_names: tuple[str, ...]
    spec: FeatureSpec
    """Of the causal features and of every signal, so without a target."""
    schedule: CausalSchedule

    def __post_init__(self) -> None:
        if not isinstance(self.schedule, CausalSchedule):
            raise ValueError(f"schedule must be a CausalSchedule, not {self.schedule!r}")
        object.__setattr__(self, "target", check_name("target", self.target))
        horizon = check_int("horizon_steps", self.horizon_steps, 1)
        object.__setattr__(self, "horizon_steps", horizon)
        if not isinstance(self.feature_names, (tuple, list)):
            raise ValueError("feature_names must be a tuple of names")
        names = check_feature_names(
            self.feature_names, len(self.feature_names), self.spec
        )
        object.__setattr__(self, "feature_names", names)
        if self.spec.target is not None:
            raise ValueError("the spec of a WalkForwardResult must not have a target")
        if self.source_id != self.spec.source_id:
            raise ValueError("source_id must be that of the spec")
        object.__setattr__(self, "source_id", self.spec.source_id)
        if not isinstance(self.folds, (tuple, list)) or not self.folds:
            raise ValueError("folds must be a tuple of at least one FoldResult")
        object.__setattr__(self, "folds", tuple(self.folds))
        self._check_folds()

    def _check_folds(self) -> None:
        schedule, window = self.schedule, self.schedule.window
        last_row, last_time, last_train = -1, None, 0
        for number, fold in enumerate(self.folds):
            if not isinstance(fold, FoldResult) or fold.fold != number:
                raise ValueError("folds must be FoldResults numbered from 0")
            if fold.signal.spec != self.spec:
                raise ValueError(f"the signal of fold {number} has another spec")
            size, full = len(fold.signal.predictions), schedule.test_size
            if size > full or size < full and number < len(self.folds) - 1:
                raise ValueError(f"fold {number} has {size} rows, not {full}")
            model = _stored_model(fold)
            if (model is None) != (fold.n_train < schedule.min_train_size):
                raise ValueError(
                    f"fold {number} must have a model if and only if there are at "
                    f"least {schedule.min_train_size} training rows"
                )
            rows, times = fold.signal.source_indices, fold.signal.timestamps_ns
            if rows[0] <= last_row or last_time is not None and times[0] < last_time:
                raise ValueError("folds must follow each other in time")
            first = int(rows[0])
            if first < schedule.first_test + number * full:
                raise ValueError(f"fold {number} begins before its scheduled row")
            # Every training row is another source row, whose label had to end
            # before the block. What was known once stays known.
            most = max(0, first - schedule.embargo - self.horizon_steps)
            if window is not None:
                most = min(most, window)
            if not last_train <= fold.n_train <= most:
                raise ValueError(
                    f"fold {number} cannot have {fold.n_train} training rows, only "
                    f"{last_train} to {most}"
                )
            self._check_fit(number, _linear_fit(model))
            last_row, last_time, last_train = int(rows[-1]), int(times[-1]), fold.n_train

    def _check_fit(self, number: int, fit: LinearFit | None) -> None:
        if fit is None:
            return
        about = fit.spec.target, fit.spec.horizon_steps, fit.feature_names
        if about != (self.target, self.horizon_steps, self.feature_names):
            raise ValueError(
                f"the model of fold {number} has another target, horizon or features"
            )


def run_walk_forward(
    make_model: Callable[[], AlphaModel],
    features: FeatureMatrix,
    dataset: AlphaDataset,
    schedule: CausalSchedule,
    *,
    incremental: bool = False,
) -> WalkForwardResult:
    """Predicts block after block, each with a new model trained on its past.

    `features` are all rows that could be acted on and determine the blocks.
    `dataset` has the labelled rows of the same feature table. Before each block, a
    model is trained on the labels that were known: they end more than `embargo`
    source rows before its first row, and at an earlier timestamp. It then predicts
    all rows of the block, whether or not they have a label.

    `make_model` has to return a new instance every time and is not called for
    blocks without enough training rows. Errors of a model are passed on. A model
    receives a block as a whole; that it predicts each row from this row alone is
    its own obligation.

    The result has copies of the models (`FoldResult.model`). So `copy.deepcopy` of a
    custom model must work, and it is an obligation of the model that the copy keeps
    what was fitted and shares no state that changes. Only failures and copies of
    another type are noticed. Copies also keep whatever training data a model keeps.

    Every block is fitted from scratch to a copy of its training rows. Over a run,
    that work and copying is quadratic in the number of rows for an expanding window
    and linear for a rolling one.

    ``incremental=True`` is EXPERIMENTAL. With an expanding window, it fits the
    built-in models by adding only the new rows to what is known of the earlier ones.
    Each training row is then ordinarily reduced once per run (twice for
    `SelectedRidgeModel`), so that the work of the solver grows linearly; where
    rounding is seen to matter, all rows are read again (RFC 0003 section 1.7). The
    results are meant to be those of a new fit up to rounding, but two defects are
    known, which can change predictions without a warning: rank mismatch with repeated
    singular values, and penalty selection at the rounding noise floor (section 1.9).
    Rolling windows and custom models are always fitted from scratch. The default
    path shares the rule for the rank and the tie rule for the penalty with the
    incremental one, so on near-singular data it is reproducible but not yet
    guaranteed right (section 1.9).

    Each access to `FoldResult.model` returns a new deep copy, which is cheap for
    the built-in models but not for a model that keeps its training data, so read it
    once and keep the copy.

    Raises ValueError if `features` and `dataset` do not belong together, if they
    are not on the time grid of `sample_interval_ns`, if there is no row to test, or
    if a model breaks its contract. Warns if the sampling interval is unknown.
    """
    if not callable(make_model):
        raise ValueError("make_model must be a function that returns a new model")
    if not isinstance(features, FeatureMatrix):
        raise ValueError(f"features must be a FeatureMatrix, not {features!r}")
    if not isinstance(dataset, AlphaDataset):
        raise ValueError(f"dataset must be an AlphaDataset, not {dataset!r}")
    if not isinstance(schedule, CausalSchedule):
        raise ValueError(f"schedule must be a CausalSchedule, not {schedule!r}")
    if not isinstance(incremental, bool):
        raise ValueError(f"incremental must be True or False, not {incremental!r}")
    _check_same_table(features, dataset)
    intervals = {features.spec.sample_interval_ns, dataset.spec.sample_interval_ns}
    if 0 in intervals:
        raise ValueError(
            "rows after every event (sample_interval_ns=0) can show books that never "
            "existed between two messages: extract the features on a time grid"
        )
    if intervals == {None}:
        warnings.warn(
            "sample_interval_ns is unknown: the features should be on a time grid",
            stacklevel=2,
        )
    else:
        _check_grid(features, dataset, max(i for i in intervals if i is not None))
    if schedule.first_test >= len(features):
        raise ValueError(
            f"no row to test: first_test is {schedule.first_test}, but there are "
            f"{len(features)} rows"
        )

    seen = _SeenModels()

    def new_model() -> AlphaModel:
        model = make_model()
        # A class has the methods of its instances, but is not a model.
        if isinstance(model, type) or not isinstance(model, AlphaModel):
            raise ValueError(f"make_model must return a model, not {model!r}")
        if not seen.add(model):
            raise ValueError("make_model must return a new instance every time")
        return model

    fits = ExpandingFits(dataset) if incremental and schedule.window is None else None
    starts = range(schedule.first_test, len(features), schedule.test_size)
    folds = tuple(
        _run_block(fold, start, new_model, features, dataset, schedule, fits)
        for fold, start in enumerate(starts)
    )
    target = dataset.spec.target
    assert target is not None, "checked by the dataset"
    return WalkForwardResult(
        folds=folds,
        target=target,
        horizon_steps=dataset.horizon_steps,
        source_id=features.spec.source_id,
        feature_names=features.feature_names,
        spec=features.spec,
        schedule=schedule,
    )


class _SeenModels:
    """Which models a factory has returned, without keeping them alive.

    A model that was deleted cannot come back, so its id may be used again. Objects
    without support for weak references, such as those of classes with `__slots__`
    but no `__weakref__`, are kept until the end of the run.
    """

    def __init__(self) -> None:
        self._models: dict[int, Callable[[], object]] = {}

    def add(self, model: object) -> bool:
        """Remembers a model; returns False if it was there already."""
        known = self._models.get(id(model))
        if known is not None and known() is model:
            return False
        try:
            self._models[id(model)] = weakref.ref(model)
        except TypeError:
            self._models[id(model)] = lambda: model
        return True


def _check_same_table(features: FeatureMatrix, dataset: AlphaDataset) -> None:
    """Raises ValueError if the two cannot come from the same feature table."""
    source, labelled = features.spec.source_id, dataset.spec.source_id
    if source != labelled:
        raise ValueError(
            f"features and dataset have different sources: {source!r} and {labelled!r}"
        )
    check_same_features(
        features.feature_names, features.spec, dataset.feature_names, dataset.spec
    )
    # A name is taken on trust, but a row has only one time and one set of values.
    # Label ends are rows as well, often ones without a label of their own.
    rows, times = features.source_indices, features.timestamps_ns
    for what, others, other_times in (
        ("a labelled row", dataset.source_indices, dataset.timestamps_ns),
        ("a label end", dataset.label_end_indices, dataset.label_end_timestamps_ns),
    ):
        wrong = clock_contradiction(rows, times, others, other_times)
        if wrong:
            raise ValueError(
                f"features and dataset give different times: {what} has {wrong} it"
            )
    ours, theirs = features.X, dataset.X
    for start in range(0, len(dataset), _COMPARED):
        part = dataset.source_indices[start : start + _COMPARED]
        places = np.searchsorted(rows, part)
        shared = np.flatnonzero(places < len(rows))
        shared = shared[rows[places[shared]] == part[shared]]
        if (ours[places[shared]] != theirs[start + shared]).any():
            raise ValueError("features and dataset give different values for a row")


def _check_grid(features: FeatureMatrix, dataset: AlphaDataset, interval: int) -> None:
    """Raises ValueError unless all times are those of rows on one time grid.

    There, the first row of the table is at a multiple of the interval, and every
    further one an interval later.
    """
    origins = set()
    for rows, times in (
        (features.source_indices, features.timestamps_ns),
        (dataset.source_indices, dataset.timestamps_ns),
        (dataset.label_end_indices, dataset.label_end_timestamps_ns),
    ):
        if len(rows):
            origins.add(_grid_origin(rows, times, interval))
    if len(origins) > 1 or None in origins:
        raise ValueError(
            f"timestamps are not on a time grid with one row every {interval} ns, as "
            "sample_interval_ns says"
        )


def _grid_origin(
    rows: npt.NDArray[np.int64], times: npt.NDArray[np.int64], interval: int
) -> int | None:
    """Time of source row 0 on the grid of these rows; None if there is no grid."""
    # The ends in Python integers. If they fit, so does everything in between.
    first, last = int(times[0]), int(times[-1])
    distance = (int(rows[-1]) - int(rows[0])) * interval
    if first % interval or last - first != distance:
        return None
    # Unsigned, because the distance of two times can exceed a signed integer.
    steps = (rows - rows[0]).astype(np.uint64)
    if distance and (
        (times.astype(np.uint64) - times[:1].astype(np.uint64))
        != steps * np.uint64(interval)
    ).any():
        return None
    return first - int(rows[0]) * interval


def _training_rows(
    dataset: AlphaDataset, row: int, time: int, schedule: CausalSchedule
) -> slice:
    """Rows whose label was known when the source row `row` appeared at `time`."""
    stop = count_known(dataset, row, time, schedule.embargo)
    window = schedule.window
    return slice(0 if window is None else max(0, stop - window), stop)


def _mean(values: npt.NDArray[np.float64]) -> float:
    """The mean of finite values, which is finite even if their sum is not."""
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(values.mean())
        if not math.isfinite(mean):
            mean = float((values / len(values)).sum())
    # Rounding must not take it beyond the values, and so out of range.
    low, high = np.min(values), np.max(values)
    return min(max(mean, float(low)), float(high))


def _run_block(
    fold: int,
    start: int,
    new_model: Callable[[], AlphaModel],
    features: FeatureMatrix,
    dataset: AlphaDataset,
    schedule: CausalSchedule,
    fits: ExpandingFits | None,
) -> FoldResult:
    # Copies: neither set of rows gives access to any other.
    block = features.take(slice(start, start + schedule.test_size))
    known = _training_rows(
        dataset, int(block.source_indices[0]), int(block.timestamps_ns[0]), schedule
    )
    n_train = known.stop - known.start
    if n_train < schedule.min_train_size:
        signal = SignalResult(
            predictions=np.full(len(block), math.nan),
            timestamps_ns=block.timestamps_ns,
            source_indices=block.source_indices,
            spec=block.spec,
            model_name=_SKIPPED,
        )
        return FoldResult(
            fold=fold, model=None, signal=signal, train_mean=math.nan, n_train=n_train
        )
    model = new_model()
    train_mean: float | None = None
    if fits is not None and type(model) in (OlsModel, RidgeModel, SelectedRidgeModel):
        assert isinstance(model, OlsModel | RidgeModel | SelectedRidgeModel)
        fits.fit(model, n_train)
        train_mean = fits.target_mean(n_train)
    else:
        if model.fit(dataset.take(known)) is not model:
            raise ValueError("fit must return the model itself")
    if train_mean is None:
        train_mean = _mean(dataset.y[known])
    signal = model.predict(block)
    _check_signal(signal, block)
    return FoldResult(
        fold=fold,
        model=model,
        signal=signal,
        train_mean=train_mean,
        n_train=n_train,
    )


def _check_signal(signal: object, block: FeatureMatrix) -> None:
    """Raises ValueError unless a model has predicted exactly the rows it was given."""
    if not isinstance(signal, SignalResult):
        raise ValueError(f"predict must return a SignalResult, not {signal!r}")
    for name in ("source_indices", "timestamps_ns"):
        if not np.array_equal(getattr(signal, name), getattr(block, name)):
            raise ValueError(f"{name} of a signal must be those of the features")
    if signal.spec != block.spec:
        raise ValueError("the spec of a signal must be that of the features")
