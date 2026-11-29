"""AIS-0 P1.5 -- Baseline Adaptation and Multiple Timescales.

Layered on P1.1-P1.4 without modifying their audited library files.
Oracle gating is an upper-bound experiment, never an estimator input.
"""
from ._numerics import (
    ar1_variance_inflation,
    correlation_matrix,
    effective_sample_size_ar1,
    ewma_lambda,
    gls_mean_and_variance,
    ou_phi,
)
from .anchor import AnchorTracker, CandidateEvent, CandidateManager
from .gates import (
    AdaptationGate,
    HuberInfluenceGate,
    NullGate,
    OracleGate,
    PersistenceGate,
    ProductGate,
    ResidualGate,
    UncertaintyGate,
)
from .model import (
    AdaptationConfig,
    AdaptationDataset,
    AdaptationGroundTruth,
    generate_adaptation_dataset,
)
from .trackers import (
    BaselineTracker,
    CorrelationAwareTracker,
    EMABaselineTracker,
    KalmanBaselineTracker,
    RobustEMATracker,
    TrackerUpdate,
    scalar_kalman_step,
)
from .diagnostics import (
    adaptation_delay,
    anchor_tracker_divergence,
    baseline_error,
    event_contamination,
    promotion_metrics,
    recovery_time,
    run_p15_experiments,
)
from .visualize import plot_p15_diagnostics

__all__ = [
    "ewma_lambda", "ou_phi", "ar1_variance_inflation", "effective_sample_size_ar1",
    "correlation_matrix", "gls_mean_and_variance",
    "AdaptationConfig", "AdaptationDataset", "AdaptationGroundTruth",
    "generate_adaptation_dataset",
    "AdaptationGate", "NullGate", "ResidualGate", "HuberInfluenceGate",
    "UncertaintyGate", "PersistenceGate", "ProductGate", "OracleGate",
    "BaselineTracker", "TrackerUpdate", "EMABaselineTracker", "RobustEMATracker",
    "KalmanBaselineTracker", "CorrelationAwareTracker", "scalar_kalman_step",
    "AnchorTracker", "CandidateManager", "CandidateEvent",
    "baseline_error", "event_contamination", "recovery_time", "adaptation_delay",
    "promotion_metrics", "anchor_tracker_divergence", "run_p15_experiments",
    "plot_p15_diagnostics",
]
