"""Tests for Bayesian posterior mean/covariance, shrinkage equivalence, session & AR(1) GLS."""
import numpy as np
import pytest

from ais0.hierarchical import (
    HierarchicalConfig,
    SpeakerBaselineEstimator,
    generate_hierarchical_dataset,
    naive_pooled_variance_over_n,
    scalar_shrinkage_posterior,
    session_mean_variance_given_speaker,
)


def test_session_mean_variance_distinction():
    W, R, n = 0.8, 1.2, 10
    v_cond = session_mean_variance_given_speaker(W, R, n)
    v_naive = naive_pooled_variance_over_n(W, R, n)
    assert v_cond == pytest.approx(0.8 + 0.12)
    assert v_naive == pytest.approx((0.8 + 1.2) / 10.0)
    assert v_cond != pytest.approx(v_naive)


def test_scalar_shrinkage_equivalence_and_posterior():
    mu, B, y_bar, V_s = 1.5, 2.0, 3.5, 0.5
    m_s, P_s, lam = scalar_shrinkage_posterior(mu, B, y_bar, V_s)
    expected_P = 1.0 / (1.0 / B + 1.0 / V_s)
    expected_m = expected_P * (mu / B + y_bar / V_s)
    assert lam == pytest.approx(2.0 / 2.5)
    assert P_s == pytest.approx(expected_P)
    assert m_s == pytest.approx(expected_m)


def test_multivariate_posterior_and_credible_interval():
    B = np.array([[1.0, 0.3], [0.3, 0.8]])
    W = np.array([[0.4, 0.0], [0.0, 0.4]])
    R = np.array([[0.5, 0.0], [0.0, 0.5]])
    est = SpeakerBaselineEstimator.fit_population([0.0, 0.0], B, W, R, covariance_source="known")
    cfg = HierarchicalConfig(
        feature_dim=2, population_mean=[0.0, 0.0], between_speaker_cov=B,
        within_session_cov=W, residual_cov=R, n_speakers=2, sessions_per_speaker=3, obs_per_session=5, seed=77,
    )
    ds = generate_hierarchical_dataset(cfg)
    pe = est.estimate_speaker(ds.speakers[0])
    assert pe.posterior_mean.shape == (2,)
    assert pe.posterior_cov.shape == (2, 2)
    assert np.all(np.linalg.eigvalsh(pe.posterior_cov) > 0.0)
    lo, hi = est.credible_interval(ds.speakers[0], level=0.95)
    assert np.all(lo < pe.posterior_mean) and np.all(pe.posterior_mean < hi)


def test_ar1_correlated_observations_increase_posterior_variance():
    cfg = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.2]], residual_cov=[[1.0]],
        n_speakers=1, sessions_per_speaker=1, obs_per_session=50, ar1_phi=0.85, seed=55,
    )
    ds = generate_hierarchical_dataset(cfg)
    sp = ds.speakers[0]
    b_iid = SpeakerBaselineEstimator.fit_population(0.0, 1.0, 0.2, 1.0, covariance_source="known", ar1_phi=None)
    b_ar1 = SpeakerBaselineEstimator.fit_population(0.0, 1.0, 0.2, 1.0, covariance_source="known", ar1_phi=0.85)
    assert float(b_ar1.posterior_covariance(sp)[0, 0]) > float(b_iid.posterior_covariance(sp)[0, 0])
