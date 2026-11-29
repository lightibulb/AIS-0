"""The 10 controlled observation-model experiments, with confounds controlled."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.observation import (
    CovarianceError, GaussianObservation, HeteroscedasticGaussianObservation,
    SaturationObservation, StudentTObservation, additive_H,
)


def test_exp1_gaussian_baseline():
    rng = np.random.default_rng(101)
    R = np.array([[1.0, 0.3], [0.3, 0.5]])
    model = GaussianObservation(additive_H(2), R)
    z = rng.normal(size=(5000, 8))
    resid = model.sample(z, rng) - model.predict_mean(z)
    assert np.allclose(resid.mean(axis=0), 0.0, atol=0.05)
    assert np.allclose(np.cov(resid.T), R, atol=0.1)


def test_exp2_heavy_tail_contamination():
    """Unmatched-scale version, kept for continuity; see the matched test too."""
    rng = np.random.default_rng(102)
    t_model = StudentTObservation(additive_H(1), np.eye(1), nu=3.0)
    g_model = GaussianObservation(additive_H(1), np.eye(1))
    z = np.zeros((200, 4))
    y = t_model.sample(z, rng)
    y_extreme = y.copy()
    y_extreme[0, 0] += 20.0
    g_drop = g_model.log_likelihood(y, z) - g_model.log_likelihood(y_extreme, z)
    t_drop = t_model.log_likelihood(y, z) - t_model.log_likelihood(y_extreme, z)
    assert g_drop > t_drop


def test_exp3_heteroscedasticity():
    rng = np.random.default_rng(103)
    T = 5000
    q = np.linspace(0.0, 2.0, T)
    model = HeteroscedasticGaussianObservation(additive_H(1), q, "linear",
                                               R0=np.eye(1) * 0.2,
                                               alpha_diag=np.array([0.5]))
    y = model.sample(np.zeros((T, 4)), rng)
    edges = np.linspace(0.0, 2.0, 5)
    for i in range(4):
        mask = (q >= edges[i]) & (q < edges[i + 1])
        if mask.sum() < 100:
            continue
        emp = np.var(y[mask, 0])
        mid = 0.5 * (edges[i] + edges[i + 1])
        theo = 0.2 + 0.5 * mid
        assert abs(emp - theo) < 0.1 * theo + 0.05


def test_exp4_correlated_feature_noise():
    rng = np.random.default_rng(104)
    for rho in (0.6, -0.6):
        model = GaussianObservation(additive_H(2), np.array([[1.0, rho], [rho, 1.0]]))
        z = rng.normal(size=(5000, 8))
        resid = model.sample(z, rng) - model.predict_mean(z)
        assert abs(float(np.corrcoef(resid.T)[0, 1]) - rho) < 0.1


def test_exp5_nonlinear_vs_linear_misspecification():
    rng = np.random.default_rng(105)
    H, R = additive_H(1), np.eye(1) * 0.05
    true_model, wrong_model = SaturationObservation(H, R), GaussianObservation(H, R)
    z = rng.normal(scale=1.5, size=(300, 4))
    y = true_model.sample(z, rng)
    assert true_model.log_likelihood(y, z) > wrong_model.log_likelihood(y, z)


def test_exp6_student_t_under_gaussian_model():
    rng = np.random.default_rng(106)
    t_true = StudentTObservation(additive_H(1), np.eye(1), nu=3.0)
    g_wrong = GaussianObservation(additive_H(1), np.eye(1))
    z = np.zeros((500, 4))
    y = t_true.sample(z, rng)
    assert t_true.log_likelihood(y, z) > g_wrong.log_likelihood(y, z)


def test_exp7_feature_scale_imbalance():
    """Standardised residuals differ across dims; Mahalanobis itself is
    scale-invariant under a correctly specified R. Do NOT auto-normalise."""
    model = GaussianObservation(additive_H(2), np.diag([1.0, 1e6]))
    z = np.zeros((1, 8))
    lp0 = model.log_prob(np.array([[1.0, 0.0]]), z)[0]
    lp1 = model.log_prob(np.array([[0.0, 1.0]]), z)[0]
    assert lp0 < lp1
    assert (lp1 - lp0) > 0.4


def test_exp8_covariance_degeneracy():
    """B1/M11: pin the contract instead of accepting either outcome."""
    H = additive_H(2)
    with pytest.raises(CovarianceError):
        GaussianObservation(H, np.array([[1.0, 1.0], [1.0, 1.0]]))
    with pytest.raises(CovarianceError, match="ill-conditioned|not positive definite"):
        GaussianObservation(H, np.array([[1.0, 1.0 - 1e-15], [1.0 - 1e-15, 1.0]]))


def test_exp9_measurement_reliability():
    rng = np.random.default_rng(109)
    R = np.eye(1) * 0.5
    model = GaussianObservation(additive_H(1), R)
    z = rng.normal(size=(5000, 4))
    y = model.sample(z, rng)
    coverage = np.mean(np.abs(y[:, 0] - model.predict_mean(z)[:, 0]) < 2.0 * np.sqrt(R[0, 0]))
    assert 0.93 < coverage < 0.97


def test_exp10_model_comparison_held_out():
    rng = np.random.default_rng(110)
    H = additive_H(1)
    true_model = GaussianObservation(H, np.array([[0.5]]))
    wrong_model = GaussianObservation(H, np.array([[1.5]]))
    z_test = rng.normal(size=(500, 4))
    y_test = true_model.sample(z_test, rng)
    assert true_model.log_likelihood(y_test, z_test) > wrong_model.log_likelihood(y_test, z_test)


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    if not __debug__:
        print("ERROR: -O disables assertions")
        sys.exit(2)
    fails = 0
    for t in TESTS:
        try:
            t()
            print("PASS  {}".format(t.__name__))
        except Exception as e:
            print("FAIL  {}: {}".format(t.__name__, e))
            fails += 1
    sys.exit(0 if fails == 0 else 1)
