"""Alpha research: supervised datasets, time-series splits, linear models and the
causal walk-forward runner."""

from .dataset import FeatureTable, build_alpha_dataset, build_feature_matrix
from .linear import (
    LinearFit,
    OlsModel,
    PenaltySelection,
    RidgeModel,
    SelectedRidgeModel,
    select_penalty,
)
from .types import (
    AlphaDataset,
    AlphaModel,
    FeatureMatrix,
    FeatureSpec,
    SignalResult,
    SplitIndices,
    WalkForwardSplit,
)
from .walk_forward import (
    CausalSchedule,
    FoldResult,
    WalkForwardResult,
    run_walk_forward,
)

__all__ = [
    "AlphaDataset",
    "AlphaModel",
    "CausalSchedule",
    "FeatureMatrix",
    "FeatureSpec",
    "FeatureTable",
    "FoldResult",
    "LinearFit",
    "OlsModel",
    "PenaltySelection",
    "RidgeModel",
    "SelectedRidgeModel",
    "SignalResult",
    "SplitIndices",
    "WalkForwardResult",
    "WalkForwardSplit",
    "build_alpha_dataset",
    "build_feature_matrix",
    "run_walk_forward",
    "select_penalty",
]
