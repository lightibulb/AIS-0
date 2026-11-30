"""AIS-0 P1.6 -- Missingness, Unreliable Observations & Uncertainty Propagation.

Layered on P1.1-P1.5 without modifying their audited library files.
Missingness != measurement noise != unreliability; these remain distinct here.
Mechanism parameters are ground truth for evaluators, never estimator inputs.
"""
from .mechanisms import (
    logistic,
    mar_quality_mask,
    mcar_mask,
    mnar_clip_mask,
    mnar_soft_mask,
)
from .likelihood import (
    MarginalLikelihoodResult,
    marginal_gaussian_loglikelihood,
    marginal_gaussian_logpdf,
    scalar_ar1_observed_log_likelihood,
    scalar_ar1_observed_log_likelihood_dense,
)
from .quality import quality_to_covariance, sample_quality
from .information import (
    gaussian_observation_information,
    information_loss_ratio,
    information_trace,
)
from .diagnostics import (
    coverage_fraction,
    estimation_summary,
    mean_impute,
    missingness_summary,
    run_p16_experiments,
    truncated_normal_mean_mle,
    zero_impute,
)
from .visualize import plot_p16_diagnostics

__all__ = [
    "logistic", "mcar_mask", "mar_quality_mask", "mnar_clip_mask", "mnar_soft_mask",
    "MarginalLikelihoodResult", "marginal_gaussian_logpdf",
    "marginal_gaussian_loglikelihood", "scalar_ar1_observed_log_likelihood",
    "scalar_ar1_observed_log_likelihood_dense",
    "quality_to_covariance", "sample_quality",
    "gaussian_observation_information", "information_trace", "information_loss_ratio",
    "estimation_summary", "coverage_fraction", "missingness_summary",
    "zero_impute", "mean_impute", "truncated_normal_mean_mle",
    "run_p16_experiments", "plot_p16_diagnostics",
]
