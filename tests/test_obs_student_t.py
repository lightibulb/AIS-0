import os
import sys
from math import lgamma

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.observation import StudentTObservation, additive_H


def _reference_student_t_logpdf(y, mean, R, nu):
    """Independent reference using matrix inverse. R is the SCALE matrix."""
    d = len(y)
    diff = y - mean
    d2 = float(diff @ np.linalg.inv(R) @ diff)
    return (lgamma((nu + d) / 2.0) - lgamma(nu / 2.0)
            - 0.5 * d * np.log(nu * np.pi) - 0.5 * float(np.log(np.linalg.det(R)))
            - 0.5 * (nu + d) * np.log1p(d2 / nu))


def test_log_prob_matches_reference():
    rng = np.random.default_rng(21)
    d = 3
    A = rng.normal(size=(d, d))
    R = A @ A.T + 0.5 * np.eye(d)
    model = StudentTObservation(additive_H(d), R, 5.0)
    z = rng.normal(size=(4, 4 * d))
    y = rng.normal(size=(4, d))
    got = model.log_prob(y, z)
    mean = model.predict_mean(z)
    expected = np.array([_reference_student_t_logpdf(y[i], mean[i], R, 5.0) for i in range(4)])
    assert np.allclose(got, expected, atol=1e-10)


def test_scale_vs_covariance_parameterization():
    R = np.eye(2) * 3.0
    model = StudentTObservation(additive_H(2), R, 5.0)
    cov = model.covariance_eps()
    assert np.allclose(cov, (5.0 / 3.0) * R)
    assert not np.allclose(cov, R)


def test_covariance_undefined_for_small_nu():
    model = StudentTObservation(additive_H(1), np.eye(1), 1.5)
    assert model.has_mean is True and model.has_covariance is False
    with pytest.raises(ValueError):
        model.covariance_eps()


def test_invalid_nu_rejected():
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            StudentTObservation(additive_H(1), np.eye(1), bad)


def test_tail_heavier_than_gaussian_robust_scale():
    """nu=6 (finite kurtosis) + robust scale, not the infinite-kurtosis nu=4 SD."""
    rng = np.random.default_rng(22)
    model = StudentTObservation(additive_H(1), np.eye(1), nu=6.0)
    resid = model.sample(np.zeros((40000, 4)), rng)[:, 0]
    mad = np.median(np.abs(resid - np.median(resid)))
    sigma = 1.4826 * mad                      # robust scale estimate
    tail_frac = np.mean(np.abs(resid) > 5.0 * sigma)
    assert tail_frac > 1e-4                   # Gaussian beyond 5 sigma is ~5.7e-7


def test_log_likelihood_sum():
    rng = np.random.default_rng(23)
    model = StudentTObservation(additive_H(2), np.eye(2), 5.0)
    z = rng.normal(size=(5, 8))
    y = rng.normal(size=(5, 2))
    assert abs(model.log_likelihood(y, z) - np.sum(model.log_prob(y, z))) < 1e-12


def test_sampling_reproducible():
    model = StudentTObservation(additive_H(2), np.eye(2), 4.0)
    z = np.zeros((10, 8))
    assert np.array_equal(model.sample(z, np.random.default_rng(3)),
                          model.sample(z, np.random.default_rng(3)))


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
