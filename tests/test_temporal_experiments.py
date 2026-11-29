"""The 12 controlled experiments from the P1.3 spec."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.temporal import ScalarAR1, MultivariateAR1


def test_exp1_phi_zero_is_iid():
    m = ScalarAR1(phi=0.0, innovation_variance=1.0)
    rng = np.random.default_rng(101)
    x = m.sample(100000, rng)
    assert abs(x.var(ddof=1) - 1.0) < 0.02
    ac1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    assert abs(ac1) < 0.02


def test_exp2_positive_autocorrelation():
    for phi in (0.3, 0.6, 0.9):
        m = ScalarAR1(phi=phi, stationary_variance=1.0)
        rng = np.random.default_rng(int(phi * 1000) + 1)
        x = m.sample(100000, rng)
        for k in (1, 2, 3):
            emp = float(np.corrcoef(x[:-k], x[k:])[0, 1])
            assert abs(emp - phi ** k) < 0.02


def test_exp3_negative_autocorrelation():
    for phi in (-0.3, -0.6, -0.9):
        m = ScalarAR1(phi=phi, stationary_variance=1.0)
        rng = np.random.default_rng(int(-phi * 1000) + 2)
        x = m.sample(100000, rng)
        for k in (1, 2, 3):
            emp = float(np.corrcoef(x[:-k], x[k:])[0, 1])
            assert abs(emp - phi ** k) < 0.02


def test_exp4_stationary_init():
    phi = 0.7
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(105)
    xs = np.stack([m.sample(500, rng) for _ in range(200)])
    assert abs(xs[:, 0].var(ddof=1) - 1.0) < 0.15
    assert abs(xs.mean() - 0.0) < 0.05


def test_exp5_zero_init_converges():
    phi = 0.9
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(109)
    xs = np.stack([m.sample(200, rng, init="zero") for _ in range(500)])
    v0 = float(xs[:, 0].var())
    v10 = float(xs[:, 10].var(ddof=1))
    v190 = float(xs[:, 190].var(ddof=1))
    assert v0 == 0.0
    assert 0.7 < v10 < 1.0
    assert 0.9 < v190 < 1.1


def test_exp6_multivariate_covariance():
    A = np.array([[0.5, 0.1], [0.1, 0.3]])
    Q = np.array([[1.0, 0.2], [0.2, 0.8]])
    m = MultivariateAR1(A, Q)
    rng = np.random.default_rng(113)
    x = m.sample(80000, rng, init="stationary")[100:]
    assert np.allclose(np.cov(x.T, ddof=1), m.P, atol=0.05)
    for k in (1, 2):
        Ak = np.linalg.matrix_power(A, k)
        emp = np.cov(x[k:].T, x[:-k].T, ddof=1)[:2, 2:]
        assert np.allclose(emp, Ak @ m.P, atol=0.08)


def test_exp7_innovation_recovery():
    A = np.array([[0.5, 0.1], [0.0, 0.4]])
    Q = np.array([[1.0, 0.2], [0.2, 0.5]])
    m = MultivariateAR1(A, Q)
    rng = np.random.default_rng(127)
    n = m.sample(200, rng)
    e_recovered = m.innovations(n)
    for t in range(1, 200):
        manual = n[t] - A @ n[t - 1]
        assert np.allclose(e_recovered[t - 1], manual, atol=1e-12)


def test_exp8_joint_equals_factorized():
    m = ScalarAR1(phi=0.6, stationary_variance=1.0)
    rng = np.random.default_rng(131)
    n = m.sample(200, rng)
    assert m.log_likelihood(n) == pytest.approx(
        m.log_likelihood_initial_only(n) + m.log_likelihood_conditional_only(n),
        abs=1e-12)


def test_exp9_wrong_independence_assumption():
    """Using an iid Gaussian in place of AR(1) understates uncertainty."""
    phi = 0.8
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    T = 1000
    n_eff = m.effective_sample_size(T, "finite")
    var_true = 1.0 / n_eff
    var_iid = 1.0 / T
    assert var_true > 4 * var_iid


def test_exp10_wrong_phi_degrades_likelihood():
    """True model wins on its own data. Identifiability of the correct model;
    not a claim about direction under arbitrary misspecification."""
    m_true = ScalarAR1(phi=0.7, stationary_variance=1.0)
    m_wrong = ScalarAR1(phi=0.2, stationary_variance=1.0)
    rng = np.random.default_rng(137)
    n = m_true.sample(1000, rng)
    assert m_true.log_likelihood(n) > m_wrong.log_likelihood(n)


def test_exp11_q_vs_p_misuse_detectable():
    """Using P instead of Q in conditional likelihood is numerically wrong."""
    phi = 0.7
    m = ScalarAR1(phi=phi, innovation_variance=1.0)
    rng = np.random.default_rng(139)
    n = m.sample(500, rng)
    e = n[1:] - phi * n[:-1]
    ll_correct = m.log_likelihood_conditional_only(n)
    p = m.stationary_variance
    ll_naive = float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(p) + e * e / p))
    assert abs(ll_correct - ll_naive) > 1.0


def test_exp12_long_sequence_numerical_stability():
    phi = 0.95
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(149)
    n = m.sample(50000, rng)
    ll = m.log_likelihood(n)
    assert np.isfinite(ll)
    assert ll < 0.0
