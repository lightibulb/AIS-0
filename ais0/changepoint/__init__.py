"""AIS-0 P1.7 -- Change-Point Detection & Sequential Likelihood Testing.

Layered on P1.1-P1.6 without modifying their audited library files.
Detects STATISTICAL changes only; never attributes physical cause.
A likelihood ratio is not a posterior probability.
"""
from .predictive import (
    gaussian_logpdf,
    gaussian_mean_shift_increment,
    gaussian_mean_shift_increment_hetero,
    ar1_observed_conditional_logliks,
    ar1_mean_shift_increment,
    mvn_logpdf,
    mv_mean_shift_increment,
)
from .likelihood import iid_gaussian_loglik, sequential_llr, cumsum_llr
from .cusum import CUSUM, run_cusum_mean_shift
from .glr import glr_mean_shift_trajectory, glr_variance_change_trajectory
from .bayesian import BayesianOnlineChangePoint
from .calibration import sprt_boundaries, spirt_boundaries, calibrate_max_stat_threshold
from .evaluation import wilson_ci, DetectionSummary, summarize_detections
from .diagnostics import (CALIBRATION_SEED_BASE, MAX_EVAL_SEED_OFFSET,
                          run_p17_experiments)
from .visualize import plot_p17_diagnostics

__all__ = [
    "gaussian_logpdf", "gaussian_mean_shift_increment",
    "gaussian_mean_shift_increment_hetero", "ar1_observed_conditional_logliks",
    "ar1_mean_shift_increment", "mvn_logpdf", "mv_mean_shift_increment",
    "iid_gaussian_loglik", "sequential_llr", "cumsum_llr",
    "CUSUM", "run_cusum_mean_shift",
    "glr_mean_shift_trajectory", "glr_variance_change_trajectory",
    "BayesianOnlineChangePoint",
    "sprt_boundaries", "sprt_boundaries", "spirt_boundaries", "calibrate_max_stat_threshold",
    "wilson_ci", "DetectionSummary", "summarize_detections",
    "run_p17_experiments", "plot_p17_diagnostics",
    "CALIBRATION_SEED_BASE", "MAX_EVAL_SEED_OFFSET",
]
