import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.observation import (
    CovarianceError, check_psd, check_positive_definite,
)
from ais0.observation._numerics import (
    batched_cholesky, batched_logdet, batched_mahalanobis_sq,
    cholesky_logdet, mahalanobis_sq,
)


def test_positive_definite_accepts_valid():
    R = np.array([[2.0, 0.3], [0.3, 1.0]])
    out = check_positive_definite(R)
    assert np.array_equal(out, R)


def test_positive_definite_rejects_singular():
    R = np.array([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(CovarianceError):
        check_positive_definite(R)


def test_positive_definite_rejects_non_symmetric():
    R = np.array([[1.0, 0.9], [0.1, 1.0]])
    with pytest.raises(CovarianceError):
        check_positive_definite(R)


def test_positive_definite_rejects_negative_eigenvalue():
    R = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(CovarianceError):
        check_positive_definite(R)


def test_positive_definite_rejects_non_finite():
    R = np.array([[1.0, 0.0], [0.0, np.nan]])
    with pytest.raises(CovarianceError):
        check_positive_definite(R)


def test_psd_accepts_singular():
    R = np.array([[1.0, 1.0], [1.0, 1.0]])
    out = check_psd(R)
    assert np.array_equal(out, R)


def test_mahalanobis_matches_direct_formula():
    rng = np.random.default_rng(0)
    d = 4
    A = rng.normal(size=(d, d))
    R = A @ A.T + 0.5 * np.eye(d)
    L, logdet = cholesky_logdet(R)
    r = rng.normal(size=d)
    expected = float(r @ np.linalg.solve(R, r))
    got = mahalanobis_sq(r, L)
    assert abs(got - expected) < 1e-10
    expected_logdet = float(np.log(np.linalg.det(R)))
    assert abs(logdet - expected_logdet) < 1e-10


def test_mahalanobis_batched_matches_loop():
    rng = np.random.default_rng(1)
    T, d = 5, 3
    A = rng.normal(size=(d, d))
    R = A @ A.T + np.eye(d)
    L, _ = cholesky_logdet(R)
    R_batch = np.tile(R, (T, 1, 1))
    L_batch = batched_cholesky(R_batch)
    assert np.allclose(L_batch[0], L)
    r = rng.normal(size=(T, d))
    got = batched_mahalanobis_sq(r, L_batch)
    for i in range(T):
        assert abs(got[i] - mahalanobis_sq(r[i], L)) < 1e-10


def test_batched_logdet_matches_loop():
    rng = np.random.default_rng(2)
    T, d = 4, 3
    Rs = []
    for _ in range(T):
        A = rng.normal(size=(d, d))
        Rs.append(A @ A.T + np.eye(d))
    R_batch = np.stack(Rs, axis=0)
    L = batched_cholesky(R_batch)
    logdet_batch = batched_logdet(L)
    for i in range(T):
        assert abs(logdet_batch[i] - 2.0 * np.sum(np.log(np.diag(L[i])))) < 1e-10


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
