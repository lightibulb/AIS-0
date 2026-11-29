"""Tests for variance-component estimation, ICCs, and boundary/PSD behavior."""
import numpy as np
import pytest

from ais0.hierarchical import (
    CovarianceError,
    HierarchicalConfig,
    HierarchicalDiagnostics,
    VarianceComponentEstimator,
    ensure_spd_with_report,
    generate_hierarchical_dataset,
)


def test_population_and_variance_recovery_reml():
    cfg = HierarchicalConfig(
        feature_dim=1,
        population_mean=[3.0],
        between_speaker_cov=[[1.5]],
        within_session_cov=[[0.6]],
        residual_cov=[[0.4]],
        n_speakers=80,
        sessions_per_speaker=6,
        obs_per_session=12,
        seed=301,
    )
    ds = generate_hierarchical_dataset(cfg)
    fit = VarianceComponentEstimator(method="reml").fit(ds)
    assert fit.converged
    assert abs(float(fit.population_mean[0]) - 3.0) < 0.25
    assert abs(float(fit.between_speaker_cov[0, 0]) - 1.5) < 0.45
    assert abs(float(fit.within_session_cov[0, 0]) - 0.6) < 0.25
    assert abs(float(fit.residual_cov[0, 0]) - 0.4) < 0.15


def test_icc_distinction_session_vs_observation():
    icc = HierarchicalDiagnostics.calculate_icc([[2.0]], [[1.0]], [[3.0]])
    assert icc["scalar_icc_session"] == pytest.approx(2.0 / 3.0)
    assert icc["scalar_icc_observation"] == pytest.approx(2.0 / 6.0)
    assert icc["scalar_icc_session"] != icc["scalar_icc_observation"]


def test_boundary_and_psd_regularization_reported():
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(CovarianceError):
        ensure_spd_with_report(singular, allow_regularize=False)
    reg_mat, info = ensure_spd_with_report(singular, name="B_test", allow_regularize=True)
    assert info.applied is True
    assert float(np.min(np.linalg.eigvalsh(reg_mat))) > 0.0


def test_zero_variance_component_pipeline():
    from ais0.hierarchical import SpeakerBaselineEstimator
    cfg = HierarchicalConfig(feature_dim=1, between_speaker_cov=[[1.0]],
                             within_session_cov=[[0.0]], residual_cov=[[0.5]],
                             n_speakers=4, sessions_per_speaker=2, obs_per_session=5, seed=7)
    ds = generate_hierarchical_dataset(cfg)
    est = SpeakerBaselineEstimator.fit_population(ds.true_population_mean, ds.true_B,
                                                  ds.true_W, ds.true_R, covariance_source="known")
    pe = est.estimate_speaker(ds.speakers[0])
    assert np.all(np.isfinite(pe.posterior_mean))
    assert float(pe.posterior_cov[0, 0]) <= float(ds.true_B[0, 0]) + 1e-6


def test_partial_rows_reported_not_silent():
    from ais0.hierarchical import HierarchicalDataset, SpeakerSessionData
    y = np.array([[1.0, np.nan], [np.nan, 2.0], [3.0, 4.0]])
    m = np.isfinite(y)
    sp = SpeakerSessionData("s", [y], [m])
    ds = HierarchicalDataset([sp], feature_dim=2)
    fit = VarianceComponentEstimator(method="mom").fit(ds)
    assert any("partial_rows_dropped" in n for n in fit.notes)


def test_em_ll_history_monotone_ml():
    cfg = HierarchicalConfig(feature_dim=1, population_mean=[1.0],
                             between_speaker_cov=[[1.0]], within_session_cov=[[0.5]],
                             residual_cov=[[0.5]], n_speakers=12, sessions_per_speaker=3,
                             obs_per_session=6, seed=13)
    ds = generate_hierarchical_dataset(cfg)
    fit = VarianceComponentEstimator(method="ml", max_iter=60).fit(ds)
    hist = np.asarray(fit.ll_history)
    assert np.all(np.diff(hist) >= -1e-6)


def test_ar1_option_guards():
    with pytest.raises(ValueError):
        HierarchicalConfig(ar1_Q=np.eye(1))
    with pytest.raises(ValueError):
        HierarchicalConfig(ar1_phi=0.5, ar1_A=np.eye(1) * 0.5)
    with pytest.raises(ValueError):
        HierarchicalConfig(ar1_phi=0.5, heavy_tail_df=3.0)
    with pytest.raises(ValueError):
        HierarchicalConfig(ar1_phi=0.5, residual_cov=[[1.0, 0.3], [0.3, 1.0]], feature_dim=2)


def test_effective_information_vector_trace():
    cfg = HierarchicalConfig(feature_dim=2, n_speakers=1, sessions_per_speaker=1,
                             obs_per_session=10, seed=3)
    ds = generate_hierarchical_dataset(cfg)
    eff = HierarchicalDiagnostics.effective_information_summary(ds, [1.0, 1.0], [0.5, 0.5], [1.0, 1.0])
    sp = eff["speakers"][0]
    assert sp["equiv_independent_sessions"] == pytest.approx(1.0 / (1.0 + 2.0 / 10.0), rel=1e-9)
