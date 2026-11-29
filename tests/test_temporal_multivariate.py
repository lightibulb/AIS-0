"""Multivariate AR(1): Lyapunov, joint covariance, sampling, likelihood."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.temporal import MultivariateAR1, lyapunov_solve, require_stable


def test_stability_rejects_unstable():
    with pytest.raises(ValueError):
        require_stable(np.array([[1.0, 0.0], [0.0, 0.5]]))
    with pytest.raises(ValueError):
        require_stable(np.array([[1.1, 0.0], [0.0, 0.5]]))


def test_stability_accepts_stable():
    A = np.array([[0.5, 0.1], [0.0, 0.3]])
    assert np.array_equal(require_stable(A), A)


def test_lyapunov_diagonal_matches_scalar():
    a1, a2 = 0.5, 0.3
    q1, q2 = 1.0, 2.0
    A = np.diag([a1, a2])
    Q = np.diag([q1, q2])
    P = lyapunov_solve(A, Q)
    assert P[0, 0] == pytest.approx(q1 / (1 - a1 * a1))
    assert P[1, 1] == pytest.approx(q2 / (1 - a2 * a2))
    assert P[0, 1] == pytest.approx(0.0, abs=1e-12)


def test_lyapunov_satisfies_equation():
    A = np.array([[0.5, 0.2], [-0.1, 0.4]])
    Q = np.array([[1.0, 0.1], [0.1, 0.5]])
    P = lyapunov_solve(A, Q)
    residual = P - A @ P @ A.T - Q
    assert np.allclose(residual, 0.0, atol=1e-10)


def test_lyapunov_iterative_agreement():
    """Independent check: P = sum_{k=0}^inf A^k Q (A^k)^T."""
    A = np.array([[0.6, 0.1], [0.0, 0.3]])
    Q = np.array([[1.0, 0.2], [0.2, 0.8]])
    P_exact = lyapunov_solve(A, Q)
    P_iter = np.zeros_like(Q)
    Ak = np.eye(2)
    for _ in range(500):
        P_iter += Ak @ Q @ Ak.T
        Ak = Ak @ A
    assert np.allclose(P_exact, P_iter, atol=1e-10)


def test_multivariate_stationary_covariance():
    A = np.array([[0.5, 0.1], [0.1, 0.3]])
    Q = np.array([[1.0, 0.2], [0.2, 0.8]])
    m = MultivariateAR1(A, Q)
    assert np.allclose(m.P, A @ m.P @ A.T + Q, atol=1e-10)


def test_sampling_recovers_P():
    A = np.array([[0.5, 0.1], [0.1, 0.3]])
    Q = np.array([[1.0, 0.2], [0.2, 0.8]])
    m = MultivariateAR1(A, Q)
    rng = np.random.default_rng(31)
    x = m.sample(100000, rng, init="stationary")[100:]
    assert np.allclose(np.cov(x.T, ddof=1), m.P, atol=0.05)


def test_cross_time_covariance_orientation():
    """Cov(n_{t+k}, n_t) = A^k P for k>=0; Cov(n_t, n_{t+k}) = P (A^k)^T."""
    A = np.array([[0.5, 0.2], [0.0, 0.4]])
    Q = np.array([[1.0, 0.1], [0.1, 0.5]])
    m = MultivariateAR1(A, Q)
    rng = np.random.default_rng(37)
    x = m.sample(50000, rng, init="stationary")[100:]
    for k in (1, 2, 3):
        emp_forward = np.cov(x[k:].T, x[:-k].T, ddof=1)[:2, 2:]
        emp_backward = np.cov(x[:-k].T, x[k:].T, ddof=1)[:2, 2:]
        A_k = np.linalg.matrix_power(A, k)
        assert np.allclose(emp_forward, A_k @ m.P, atol=0.08)
        assert np.allclose(emp_backward, m.P @ A_k.T, atol=0.08)


def test_joint_covariance_symmetric_psd():
    A = np.array([[0.5, 0.1], [0.1, 0.3]])
    Q = np.array([[1.0, 0.2], [0.2, 0.8]])
    m = MultivariateAR1(A, Q)
    Sigma = m.joint_covariance(8)
    assert Sigma.shape == (16, 16)
    assert np.allclose(Sigma, Sigma.T)
    assert np.linalg.eigvalsh(Sigma).min() > -1e-9
    for i in range(8):
        for j in range(8):
            if i == j:
                assert np.allclose(Sigma[i*2:(i+1)*2, i*2:(i+1)*2], m.P)
            elif i > j:
                Ak = np.linalg.matrix_power(A, i - j)
                assert np.allclose(Sigma[i*2:(i+1)*2, j*2:(j+1)*2], Ak @ m.P)


def test_likelihood_factorizes():
    A = np.array([[0.5, 0.1], [0.0, 0.3]])
    Q = np.array([[1.0, 0.2], [0.2, 0.5]])
    m = MultivariateAR1(A, Q)
    rng = np.random.default_rng(41)
    x = m.sample(15, rng)
    total = m.log_likelihood(x)
    parts = m.log_likelihood_initial_only(x) + m.log_likelihood_conditional_only(x)
    assert total == pytest.approx(parts, abs=1e-10)


def test_innovations_white():
    A = np.array([[0.5, 0.1], [0.1, 0.3]])
    Q = np.array([[1.0, 0.2], [0.2, 0.8]])
    m = MultivariateAR1(A, Q)
    rng = np.random.default_rng(43)
    all_e = np.concatenate([m.innovations(m.sample(500, rng)) for _ in range(20)])
    assert abs(all_e.mean(axis=0)).max() < 0.05
    assert np.allclose(np.cov(all_e.T, ddof=1), m.Q, atol=0.1)
    for j in range(2):
        for k in (1, 2):
            ac = np.corrcoef(all_e[:-k, j], all_e[k:, j])[0, 1]
            assert abs(ac) < 0.05


def test_effective_sample_size_along_depends_on_direction():
    A = np.diag([0.9, 0.1])
    Q = np.diag([1.0, 1.0])
    m = MultivariateAR1(A, Q)
    n_eff_1 = m.effective_sample_size_along([1.0, 0.0], 1000)
    n_eff_2 = m.effective_sample_size_along([0.0, 1.0], 1000)
    assert n_eff_1 < n_eff_2
