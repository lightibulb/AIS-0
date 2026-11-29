import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.observation import HeteroscedasticGaussianObservation, additive_H


def test_variance_at_tracks_linear_model():
    d, T = 2, 10
    q = np.linspace(0.0, 1.0, T)
    R0 = np.eye(d) * 0.5
    alpha_diag = np.array([1.0, 2.0])
    model = HeteroscedasticGaussianObservation(additive_H(d), q, "linear",
                                               R0=R0, alpha_diag=alpha_diag)
    for t in range(T):
        assert np.allclose(model.variance_at(t), np.diag(R0) + q[t] * alpha_diag)


def test_variance_at_tracks_loglinear_model():
    q = np.linspace(0.0, 2.0, 8)
    sigma_min, a, b = np.array([0.1]), np.array([0.0]), np.array([1.0])
    model = HeteroscedasticGaussianObservation(additive_H(1), q, "loglinear",
                                               sigma_min=sigma_min, a=a, b=b)
    for t in range(8):
        assert np.allclose(model.variance_at(t), sigma_min ** 2 + np.exp(a + b * q[t]))


def test_empirical_variance_changes_with_q():
    rng = np.random.default_rng(31)
    T = 5000
    q = np.linspace(0.0, 3.0, T)
    model = HeteroscedasticGaussianObservation(additive_H(1), q, "linear",
                                               R0=np.eye(1) * 0.1,
                                               alpha_diag=np.array([1.0]))
    y = model.sample(np.zeros((T, 4)), rng)
    assert np.var(y[q > 2.5, 0]) > np.var(y[q < 0.5, 0]) * 3.0


def test_invalid_q_rejected():
    with pytest.raises(ValueError):
        HeteroscedasticGaussianObservation(additive_H(2), np.array([-1.0, 0.0]), "linear",
                                           R0=np.eye(2), alpha_diag=np.ones(2))


def test_invalid_alpha_rejected():
    with pytest.raises(ValueError):
        HeteroscedasticGaussianObservation(additive_H(2), np.zeros(5), "linear",
                                           R0=np.eye(2), alpha_diag=np.array([1.0, -0.1]))


def test_log_prob_matches_independent_reference_nondiagonal_R0():
    """B1: the reference must use the FULL R_t, not just its diagonal."""
    rng = np.random.default_rng(32)
    d, T = 2, 5
    q = np.linspace(0.1, 1.0, T)
    R0 = np.array([[0.5, 0.15], [0.15, 0.7]])
    alpha_diag = np.array([0.2, 0.3])
    model = HeteroscedasticGaussianObservation(additive_H(d), q, "linear",
                                               R0=R0, alpha_diag=alpha_diag)
    z = rng.normal(size=(T, 4 * d))
    y = rng.normal(size=(T, d))
    got = model.log_prob(y, z)
    mean = model.predict_mean(z)
    for t in range(T):
        R_t = R0 + np.diag(q[t] * alpha_diag)     # off-diagonals retained
        diff = y[t] - mean[t]
        expected = -0.5 * (d * np.log(2 * np.pi) + np.log(np.linalg.det(R_t))
                           + diff @ np.linalg.inv(R_t) @ diff)
        assert abs(got[t] - expected) < 1e-10


def test_sampling_reproducible():
    model = HeteroscedasticGaussianObservation(additive_H(2), np.array([0.5, 1.0, 1.5]),
                                               "linear", R0=np.eye(2), alpha_diag=np.ones(2))
    z = np.zeros((3, 8))
    assert np.array_equal(model.sample(z, np.random.default_rng(4)),
                          model.sample(z, np.random.default_rng(4)))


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
