"""Tests for identifiability diagnostics, effective information, calibration, and robustness."""
import numpy as np

from ais0.hierarchical import (
    HierarchicalConfig,
    HierarchicalDiagnostics,
    RobustHierarchicalEstimator,
    VarianceComponentEstimator,
    generate_hierarchical_dataset,
)


def test_identifiability_detects_single_session_confounding():
    cfg = HierarchicalConfig(
        feature_dim=1, n_speakers=10, sessions_per_speaker=1, obs_per_session=10, seed=19,
    )
    ds = generate_hierarchical_dataset(cfg)
    rep = HierarchicalDiagnostics.identifiability_report(ds)
    assert rep["status"]["within_session_W"] == "non_identifiable"


def test_effective_information_vs_raw_frames():
    cfg = HierarchicalConfig(
        feature_dim=1, between_speaker_cov=[[1.0]], within_session_cov=[[0.5]], residual_cov=[[1.0]],
        n_speakers=2, sessions_per_speaker=2, obs_per_session=[[2, 100], [10, 10]], seed=23,
    )
    ds = generate_hierarchical_dataset(cfg)
    eff = HierarchicalDiagnostics.effective_information_summary(ds, [[1.0]], [[0.5]], [[1.0]])
    sp0, sp1 = eff["speakers"][0], eff["speakers"][1]
    assert sp0["raw_frames"] > sp1["raw_frames"]
    # Speaker 0 has only 2 observations in session 0; session 1 has 100 obs capped at variance ~W=0.5
    assert sp0["equiv_independent_sessions"] < 2.0


def test_posterior_calibration_near_nominal():
    cfg = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.4]], residual_cov=[[0.4]],
        n_speakers=30, sessions_per_speaker=5, obs_per_session=10, seed=401,
    )
    cal = HierarchicalDiagnostics.posterior_calibration(cfg, level=0.90, n_replications=50)
    assert 0.80 <= cal["mean_coverage"] <= 0.98


def test_robust_estimator_handles_heavy_tail_outliers():
    cfg = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.4]], residual_cov=[[0.4]],
        n_speakers=30, sessions_per_speaker=5, obs_per_session=8,
        heavy_tail_df=3.0, outlier_session_prob=0.15, outlier_session_scale=8.0,
        seed=501,
    )
    ds = generate_hierarchical_dataset(cfg)
    reml = VarianceComponentEstimator(method="reml").fit(ds)
    rob = RobustHierarchicalEstimator(nu=3.5).fit(ds)
    assert np.isfinite(rob.population_mean[0])
    assert abs(float(rob.population_mean[0])) <= abs(float(reml.population_mean[0])) + 0.5
