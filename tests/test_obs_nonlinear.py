import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.observation import (
    ExponentialObservation, SaturationObservation, additive_H,
)


def test_tanh_matches_manual():
    d = 2
    model = SaturationObservation(additive_H(d), np.eye(d))
    rng = np.random.default_rng(41)
    z = rng.normal(size=(5, 4 * d))
    mean = model.predict_mean(z)
    manual = np.tanh(model.H @ z.T).T
    assert np.allclose(mean, manual)
    assert np.all(np.abs(mean) < 1.0 + 1e-12)


def test_tanh_saturates_large_inputs():
    d = 1
    model = SaturationObservation(additive_H(d), np.eye(d))
    z = np.zeros((3, 4 * d))
    z[0, 0] = 100.0
    z[1, 0] = -100.0
    mean = model.predict_mean(z)
    assert abs(mean[0, 0] - 1.0) < 1e-10
    assert abs(mean[1, 0] + 1.0) < 1e-10


def test_tanh_log_prob_uses_tanh_mean():
    rng = np.random.default_rng(42)
    d = 2
    R = np.eye(d) * 0.2
    model = SaturationObservation(additive_H(d), R)
    z = rng.normal(size=(3, 4 * d))
    y = rng.normal(size=(3, d))
    lp = model.log_prob(y, z)
    mean = model.predict_mean(z)
    Rinv = np.linalg.inv(R)
    logdet = np.log(np.linalg.det(R))
    for t in range(3):
        expected = -0.5 * (d * np.log(2 * np.pi) + logdet
                           + (y[t] - mean[t]) @ Rinv @ (y[t] - mean[t]))
        assert abs(lp[t] - expected) < 1e-10


def test_exp_matches_manual():
    d = 1
    model = ExponentialObservation(additive_H(d), np.eye(d))
    z = np.array([[0.5, 0.0, 0.0, 0.0]])
    mean = model.predict_mean(z)
    assert abs(mean[0, 0] - np.exp(0.5)) < 1e-12


def test_exp_overflow_rejected():
    d = 1
    model = ExponentialObservation(additive_H(d), np.eye(d), max_log=10.0)
    z = np.array([[20.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        model.predict_mean(z)


def test_exp_sampling_reproducible():
    model = ExponentialObservation(additive_H(2), np.eye(2))
    z = np.zeros((5, 8))
    a = model.sample(z, np.random.default_rng(5))
    b = model.sample(z, np.random.default_rng(5))
    assert np.array_equal(a, b)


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
