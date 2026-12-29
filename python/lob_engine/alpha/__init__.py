"""Alpha research: supervised datasets, time-series splits and model contracts."""

from .dataset import FeatureTable, build_alpha_dataset, build_feature_matrix
from .types import (
    AlphaDataset,
    AlphaModel,
    FeatureMatrix,
    FeatureSpec,
    SignalResult,
    SplitIndices,
    WalkForwardSplit,
)

__all__ = [
    "AlphaDataset",
    "AlphaModel",
    "FeatureMatrix",
    "FeatureSpec",
    "FeatureTable",
    "SignalResult",
    "SplitIndices",
    "WalkForwardSplit",
    "build_alpha_dataset",
    "build_feature_matrix",
]
