"""Correlation-aware adaptation: exact GLS references, P1.3 integration."""
import numpy as np
import pytest

from ais0.adaptation import (
    AdaptationConfig,
    CorrelationAwareTracker,
    EMABaselineTracker,
    ar1_variance_inflation,
    correlation_matrix,
    effective_sample_size_ar1,
    generate_adaptation_dataset,
    gls_mean_and_variance,
)
from ais0.temporal import ScalarAR1


def test_inflation_matches_p13_effective_sample_size():
    for phi in (0.0, 0.6, -0.5, 0.9):
        n = 50
        m = ScalarAR1(phi=phi, stationary_variance=1.0)
        assert effective_sample_size_ar1(phi, n) == pytest.approx(
            m.effective_sample_size(n, "finite"), rel=1e-12)


def test_gls_phi_zero_is_sample_mean_and_R_over_n():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m, v = gls_mean_and_variance(y, np.eye(4) * 0.5)
    assert m == pytest.approx(2.5, abs=1e-12)
    assert v == pytest.approx(0.5 / 4.0, abs=1e-12)


def test_gls_ar1_closed_form_variance():
    for phi in (0.7, -0.5):
        n, R = 30, 1.0
        times = np.arange(n, dtype=float)
        Sigma = R * correlation_matrix(times, phi, 1.0)
        y = np.zeros(n)
        _, v = gls_mean_and_variance(y, Sigma)
        expect = R * (1 + phi) / (n * (1 - phi) + 2 * phi)
        assert v == pytest.approx(expect, rel=1e-10)
        sample_mean_var = R / n * ar1_variance_inflation(phi, n)
        assert v < sample_mean_var


def test_irregular_ou_embedding_and_negative_phi_rejection():
    times = np.array([0.0, 1.0, 4.0, 9.0])
    phi = 0.6
    tau = -1.0 / np.log(phi)
    Sigma = correlation_matrix(times, phi, 1.0)
    assert Sigma[0, 2] == pytest.approx(np.exp(-4.0 / tau), rel=1e-12)
    assert np.allclose(Sigma, Sigma.T)
    with pytest.raises(ValueError):
        correlation_matrix(times, -0.5, 1.0)
    reg = np.arange(4, dtype=float)
    S = correlation_matrix(reg, -0.5, 1.0)
    assert S[0, 1] == pytest.approx(-0.5)


def test_wrapper_commit_latency_and_phi_zero_block_mean():
    inner = EMABaselineTracker([0.0], 1000.0)
    wrap = CorrelationAwareTracker(inner, block_duration=5.0, correlation_phi=0.0)
    xs = np.arange(6, dtype=float)
    for t in range(5):
        assert wrap.update([xs[t]], float(t), measurement_cov=[[1.0]]) is None
    assert float(inner.posterior_mean()[0]) == 0.0
    wrap.update([xs[5]], 5.0, measurement_cov=[[1.0]])
    info = wrap.last_block_info
    assert info["n"] == 6
    assert info["block_var_diag"][0] == pytest.approx(1.0 / 6.0, rel=1e-10)
    lam = 1.0 - np.exp(-5.0 / 1000.0)
    assert float(inner.posterior_mean()[0]) == pytest.approx(lam * xs.mean(), rel=1e-10)


def test_wrapper_positive_phi_reports_reduced_effective_information():
    inner = EMABaselineTracker([1.0], 15.0)
    wrap = CorrelationAwareTracker(inner, block_duration=20.0, correlation_phi=0.8)
    rng = np.random.default_rng(0)
    for t in range(40):
        wrap.update([1.0 + rng.normal()], float(t), measurement_cov=[[1.0]])
    info = wrap.last_block_info
    assert info["n_eff_equiv"][0] < info["n"]
    assert info["block_var_diag"][0] > 1.0 / info["n"]


def test_aware_beats_naive_under_positive_correlation():
    def mse(aware, seed):
        total, count = 0.0, 0
        for r in range(20):
            ds = generate_adaptation_dataset(AdaptationConfig(
                duration=1200, seed=seed + r, b0=[1.0], b_mean=[1.0],
                b_stationary_cov=[[0.0]], measurement_cov=[[1.0]], ar1_phi=0.8))
            inner = EMABaselineTracker([1.0], 15.0)
            tr = CorrelationAwareTracker(inner, block_duration=20.0,
                                         correlation_phi=0.8) if aware else inner
            v = ds.get_observations_view()
            for t in range(1200):
                tr.update(v["observations"][t], float(t),
                          measurement_cov=v["measurement_covariances"][t],
                          valid_mask=v["valid_mask"][t])
                if t >= 300:
                    total += (float(inner.posterior_mean()[0]) - 1.0) ** 2
                    count += 1
        return total / count
    assert mse(True, 500) < mse(False, 500)
