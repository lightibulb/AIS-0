import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.observation import CovarianceError, GaussianObservation, additive_H


def _mean_stack(T, d, seed=0):
    return np.random.default_rng(seed).normal(size=(T, 4 * d))


def test_additive_H_shape_and_values():
    H = additive_H(2)
    assert H.shape == (2, 8)
    z = np.array([1.0, 2.0, 10.0, 20.0, 100.0, 200.0, 1000.0, 2000.0])
    assert np.allclose(H @ z, [1111.0, 2222.0])


def test_additive_H_subset_output_dims():
    H = additive_H(3, output_dims=[0, 2])
    z = np.zeros(12)
    z[0] = 1.0
    z[6] = 2.0
    z[9] = 3.0
    assert np.allclose(H @ z, [6.0, 0.0])


def test_predict_mean_matches_manual_linear():
    d = 2
    m = GaussianObservation(additive_H(d), np.eye(d) * 0.5)
    z = _mean_stack(7, d, seed=3)
    manual = z[:, 0:d] + z[:, d:2 * d] + z[:, 2 * d:3 * d] + z[:, 3 * d:4 * d]
    assert np.allclose(m.predict_mean(z), manual)


def test_predict_mean_shape_check():
    m = GaussianObservation(additive_H(2), np.eye(2))
    with pytest.raises(ValueError):
        m.predict_mean(np.zeros((5, 3)))


def test_empirical_mean_matches_theoretical():
    rng = np.random.default_rng(11)
    d, T = 3, 5000
    R = np.diag([0.5, 1.0, 2.0])
    model = GaussianObservation(additive_H(d), R)
    z = rng.normal(size=(T, 4 * d))
    y = model.sample(z, rng)
    se = np.sqrt(np.diag(R) / T)
    assert np.allclose(y.mean(axis=0), model.predict_mean(z).mean(axis=0),
                       atol=5 * float(np.max(se)))


def test_empirical_cov_matches_theoretical():
    rng = np.random.default_rng(12)
    R = np.array([[1.0, 0.3], [0.3, 0.7]])
    model = GaussianObservation(additive_H(2), R)
    z = rng.normal(size=(5000, 8))
    resid = model.sample(z, rng) - model.predict_mean(z)
    emp = np.cov(resid.T)
    assert np.allclose(emp, R, atol=0.1)
    assert abs(emp[0, 1] - R[0, 1]) < 0.08


def test_log_prob_matches_independent_reference():
    rng = np.random.default_rng(13)
    d = 3
    A = rng.normal(size=(d, d))
    R = A @ A.T + 0.5 * np.eye(d)
    model = GaussianObservation(additive_H(d), R)
    z = rng.normal(size=(4, 4 * d))
    y = rng.normal(size=(4, d))
    got = model.log_prob(y, z)
    mean = model.predict_mean(z)
    Rinv, logdet = np.linalg.inv(R), np.log(np.linalg.det(R))
    expected = np.array([-0.5 * (d * np.log(2 * np.pi) + logdet
                                 + (y[i] - mean[i]) @ Rinv @ (y[i] - mean[i]))
                         for i in range(4)])
    assert np.allclose(got, expected, atol=1e-10)


def test_log_likelihood_sums():
    rng = np.random.default_rng(14)
    model = GaussianObservation(additive_H(2), np.eye(2))
    z = rng.normal(size=(5, 8))
    y = rng.normal(size=(5, 2))
    assert abs(model.log_likelihood(y, z) - np.sum(model.log_prob(y, z))) < 1e-12


def test_seed_reproducibility():
    model = GaussianObservation(additive_H(2), np.eye(2) * 0.3)
    z = _mean_stack(10, 2, seed=1)
    assert np.array_equal(model.sample(z, np.random.default_rng(7)),
                          model.sample(z, np.random.default_rng(7)))


def test_covariance_y_without_P_z_is_R():
    R = np.array([[2.0, 0.1], [0.1, 1.0]])
    assert np.allclose(GaussianObservation(additive_H(2), R).covariance_y(), R)


def test_covariance_y_with_P_z_adds_H_Pz_HT():
    d = 2
    model = GaussianObservation(additive_H(d), np.eye(d) * 0.5)
    assert np.allclose(model.covariance_y(P_z=np.eye(4 * d) * 0.1), 0.9 * np.eye(d))


def test_invalid_covariance_rejected():
    with pytest.raises(CovarianceError):
        GaussianObservation(additive_H(2), np.zeros((2, 2)))


def test_nonfinite_H_rejected():
    H = additive_H(2)
    H[0, 0] = np.nan
    with pytest.raises(ValueError):
        GaussianObservation(H, np.eye(2))


def test_log_prob_extreme_values_are_finite():
    model = GaussianObservation(additive_H(1), np.eye(1))
    assert np.isfinite(model.log_prob(np.array([[100.0]]), np.zeros((1, 4)))).all()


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
