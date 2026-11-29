"""AIS-0 P1.4 -- Speaker Baseline Estimation and Hierarchical Modelling."""
from ._numerics import (
    CovarianceError,
    RegularizationInfo,
    check_positive_definite,
    check_psd,
    cholesky_logdet,
    condition_number_spd,
    ensure_spd_with_report,
    locked_copy,
    logdet_spd,
    mahalanobis_sq,
    require_symmetric,
    solve_spd,
)
from .baseline import (
    SpeakerBaselineEstimator,
    SpeakerPosteriorEstimate,
    naive_pooled_variance_over_n,
    scalar_shrinkage_posterior,
    scalar_shrinkage_weight,
    session_mean_variance_given_speaker,
)
from .diagnostics import (
    HierarchicalDiagnostics,
    run_p14_experiments,
)
from .model import (
    HierarchicalConfig,
    HierarchicalDataset,
    SpeakerSessionData,
    generate_hierarchical_dataset,
)
from .variance import (
    RobustHierarchicalEstimator,
    VarianceComponentEstimator,
    VarianceFitResult,
)
from .visualize import plot_p14_diagnostics

__all__ = [
    "CovarianceError",
    "RegularizationInfo",
    "check_positive_definite",
    "check_psd",
    "cholesky_logdet",
    "condition_number_spd",
    "ensure_spd_with_report",
    "locked_copy",
    "logdet_spd",
    "mahalanobis_sq",
    "require_symmetric",
    "solve_spd",
    "HierarchicalConfig",
    "SpeakerSessionData",
    "HierarchicalDataset",
    "generate_hierarchical_dataset",
    "VarianceFitResult",
    "VarianceComponentEstimator",
    "RobustHierarchicalEstimator",
    "SpeakerPosteriorEstimate",
    "SpeakerBaselineEstimator",
    "session_mean_variance_given_speaker",
    "naive_pooled_variance_over_n",
    "scalar_shrinkage_weight",
    "scalar_shrinkage_posterior",
    "HierarchicalDiagnostics",
    "run_p14_experiments",
    "plot_p14_diagnostics",
]
