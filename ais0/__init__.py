"""AIS-0 -- ground-truth synthesis (P1.1); see ais0.observation (P1.2)
ais0.temporal (P1.3), and ais0.hierarchical (P1.4) for the observation,
temporal-noise, and hierarchical speaker-baseline layers.
ais0.adaptation (P1.5) adds baseline adaptation and multiple timescales.
ais0.missingness (P1.6) adds missingness mechanisms, partial-observation
likelihoods, quality-dependent covariance and information accounting.
ais0.changepoint (P1.7) adds sequential change-point detection and
likelihood-ratio testing.
ais0.events (P1.8) adds vocal-event persistence, onset/offset detection
and boundary uncertainty.
"""
from ._version import __version__
from .config import (
    DEFAULT_FEATURE_DIM,
    ChannelSpec,
    DriftSpec,
    EventSpec,
    ExperimentConfig,
    MissingSpec,
    StepSpec,
)
from .generator import GroundTruth, SyntheticDataset, SyntheticGenerator
from .validation import (
    EVENT_SHAPES,
    METADATA_SCHEMA_VERSION,
    RECORD_SCHEMA_VERSION,
    ConfigError,
    validate_config,
)

__all__ = [
    "__version__", "DEFAULT_FEATURE_DIM",
    "ExperimentConfig", "EventSpec", "ChannelSpec", "StepSpec", "DriftSpec", "MissingSpec",
    "SyntheticGenerator", "SyntheticDataset", "GroundTruth",
    "ConfigError", "validate_config", "EVENT_SHAPES",
    "RECORD_SCHEMA_VERSION", "METADATA_SCHEMA_VERSION",
]
