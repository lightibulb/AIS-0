"""Innovation diagnostics: ACF, covariance, normality summary."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from ais0.temporal import (
    ScalarAR1, MultivariateAR1, innovation_autocorrelation,
    innovation_covariance, innovation_summary,
)


def test_acf_zero_signal():
    e = np.zeros(100)
    acf = innovation_autocorrelation(e)
    assert np.all(acf == 0)


def test_acf_short_series_guarded():
    assert innovation_autocorrelation(np.zeros(0)).shape == (0,)
    assert innovation_autocorrelation(np.zeros(1)).shape == (0,)
    assert innovation_autocorrelation(np.zeros((0, 2))).shape == (2, 0)
    assert innovation_autocorrelation(np.zeros((1, 2))).shape == (2, 0)


def test_acf_recovers_known_signal():
    rng = np.random.default_rng(73)
    phi = 0.5
    T = 20000
    x = np.empty(T)
    x[0] = rng.normal()
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.normal()
    acf = innovation_autocorrelation(x, max_lag=3)
    assert acf.shape == (3,)
    for k in (1, 2, 3):
        assert abs(acf[k - 1] - phi ** k) < 0.02


def test_innovation_covariance_recovers_q():
    phi = 0.6
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(79)
    all_e = np.concatenate([m.innovations(m.sample(1000, rng)) for _ in range(20)])
    cov = innovation_covariance(all_e)
    assert cov.shape == (1, 1)
    assert abs(cov[0, 0] - m.innovation_variance) < 0.05


def test_innovation_summary_shape():
    A = np.diag([0.5, 0.3])
    Q = np.diag([1.0, 2.0])
    m = MultivariateAR1(A, Q)
    rng = np.random.default_rng(83)
    e = m.innovations(m.sample(2000, rng))
    s = innovation_summary(e)
    assert s["n"] == 1999
    assert s["d"] == 2
    assert len(s["mean"]) == 2
    assert np.array(s["covariance"]).shape == (2, 2)
    assert len(s["acf_lag1"]) == 2
    for v in s["acf_lag1"]:
        assert abs(v) < 0.1


def test_gaussian_innovations_have_near_zero_skew_kurtosis():
    m = ScalarAR1(phi=0.5, stationary_variance=1.0)
    rng = np.random.default_rng(89)
    all_e = np.concatenate([m.innovations(m.sample(1000, rng)) for _ in range(50)])
    s = innovation_summary(all_e)
    assert abs(s["skewness"][0]) < 0.1
    assert abs(s["kurtosis_excess"][0]) < 0.2
