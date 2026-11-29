"""Scalar AR(1): recurrence, variance, likelihood, ACF, N_eff."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.temporal import ScalarAR1


def test_phi_zero_reduces_to_iid():
    m = ScalarAR1(phi=0.0, innovation_variance=1.0)
    assert m.stationary_variance == pytest.approx(1.0)
    rng = np.random.default_rng(11)
    x = m.sample(50000, rng)
    assert abs(x.mean()) < 0.02
    assert abs(x.var(ddof=1) - 1.0) < 0.03
    ac1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    assert abs(ac1) < 0.02


def test_stationary_variance_from_innovation():
    for phi, q in [(0.3, 2.0), (0.7, 1.0), (-0.5, 4.0)]:
        m = ScalarAR1(phi=phi, innovation_variance=q)
        assert m.stationary_variance == pytest.approx(q / (1.0 - phi * phi))


def test_innovation_variance_from_stationary():
    for phi, s2 in [(0.3, 2.0), (0.7, 1.0), (-0.5, 4.0)]:
        m = ScalarAR1(phi=phi, stationary_variance=s2)
        assert m.innovation_variance == pytest.approx(s2 * (1.0 - phi * phi))


def test_exactly_one_variance_required():
    with pytest.raises(ValueError):
        ScalarAR1(phi=0.5)
    with pytest.raises(ValueError):
        ScalarAR1(phi=0.5, innovation_variance=1.0, stationary_variance=1.0)


def test_unstable_phi_rejected():
    for bad in (1.0, -1.0, 1.5, -2.0):
        with pytest.raises(ValueError):
            ScalarAR1(phi=bad, innovation_variance=1.0)


def test_phi_must_be_finite():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ScalarAR1(phi=bad, innovation_variance=1.0)


def test_nonpositive_variance_rejected():
    with pytest.raises(ValueError):
        ScalarAR1(phi=0.5, innovation_variance=0.0)
    with pytest.raises(ValueError):
        ScalarAR1(phi=0.5, innovation_variance=-1.0)
    with pytest.raises(ValueError):
        ScalarAR1(phi=0.5, stationary_variance=0.0)


def test_sample_stationary_covariance():
    phi = 0.6
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(7)
    x = m.sample(200000, rng)
    assert abs(x.var(ddof=1) - 1.0) < 0.02
    for k in (1, 2, 3, 5):
        emp = float(np.corrcoef(x[:-k], x[k:])[0, 1])
        assert abs(emp - phi ** k) < 0.02, "ACF({}) mismatch".format(k)


def test_sample_negative_phi_alternates():
    phi = -0.6
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(9)
    x = m.sample(200000, rng)
    for k in (1, 2, 3):
        emp = float(np.corrcoef(x[:-k], x[k:])[0, 1])
        assert abs(emp - phi ** k) < 0.02
    assert np.corrcoef(x[:-1], x[1:])[0, 1] < 0.0
    assert np.corrcoef(x[:-2], x[2:])[0, 1] > 0.0


def test_zero_init_transient():
    phi = 0.9
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(3)
    xs = np.stack([m.sample(40, rng, init="zero") for _ in range(500)])
    v0 = xs[:, 0].var(ddof=1)
    v1 = xs[:, 1].var(ddof=1)
    v30 = xs[:, 30].var(ddof=1)
    assert v0 == 0.0
    assert v1 == pytest.approx(m.innovation_variance, rel=0.15)
    assert v30 == pytest.approx(m.stationary_variance, rel=0.15)


def test_joint_covariance_toeplitz():
    phi = 0.5
    s2 = 2.0
    m = ScalarAR1(phi=phi, stationary_variance=s2)
    Sigma = m.joint_covariance(6)
    assert Sigma.shape == (6, 6)
    for i in range(6):
        for j in range(6):
            expected = s2 * phi ** abs(i - j)
            assert Sigma[i, j] == pytest.approx(expected)


def test_joint_covariance_symmetric_psd():
    m = ScalarAR1(phi=0.9, stationary_variance=1.0)
    Sigma = m.joint_covariance(20)
    assert np.allclose(Sigma, Sigma.T)
    assert np.linalg.eigvalsh(Sigma).min() > -1e-9


def test_log_likelihood_matches_closed_form():
    """Independent reference: closed-form density of N(0, Sigma)."""
    from math import log, pi
    phi, s2 = 0.5, 1.0
    m = ScalarAR1(phi=phi, stationary_variance=s2)
    rng = np.random.default_rng(13)
    n = m.sample(20, rng)
    got = m.log_likelihood(n)
    Sigma = m.joint_covariance(20)
    sign, logdet = np.linalg.slogdet(Sigma)
    assert sign > 0
    expected = -0.5 * (20 * log(2 * pi) + logdet + n @ np.linalg.solve(Sigma, n))
    assert got == pytest.approx(float(expected), abs=1e-9)


def test_log_likelihood_factorizes():
    m = ScalarAR1(phi=0.4, stationary_variance=2.0)
    rng = np.random.default_rng(17)
    n = m.sample(15, rng)
    total = m.log_likelihood(n)
    parts = m.log_likelihood_initial_only(n) + m.log_likelihood_conditional_only(n)
    assert total == pytest.approx(parts, abs=1e-12)


def test_innovations_match_recurrence():
    phi = 0.6
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(19)
    n = m.sample(100, rng)
    e = m.innovations(n)
    assert e.shape == (99,)
    for t in range(1, 100):
        assert e[t - 1] == pytest.approx(n[t] - phi * n[t - 1])


def test_innovations_are_white():
    phi = 0.7
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(23)
    all_e = np.concatenate([m.innovations(m.sample(1000, rng)) for _ in range(20)])
    ac1 = np.corrcoef(all_e[:-1], all_e[1:])[0, 1]
    assert abs(ac1) < 0.02
    assert abs(all_e.mean()) < 0.02


def test_effective_sample_size_asymptotic():
    m = ScalarAR1(phi=0.5, stationary_variance=1.0)
    assert m.effective_sample_size(1000, method="asymptotic") == pytest.approx(1000 / 3.0, rel=1e-12)


def test_effective_sample_size_finite_converges():
    m = ScalarAR1(phi=0.5, stationary_variance=1.0)
    for N in (100, 1000, 10000):
        a = m.effective_sample_size(N, "asymptotic")
        f = m.effective_sample_size(N, "finite")
        assert abs(a - f) < 3.0 / (1.0 - 0.5)


def test_effective_sample_size_empirical():
    phi = 0.6
    T = 500
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    rng = np.random.default_rng(29)
    means = np.array([m.sample(T, rng).mean() for _ in range(800)])
    n_eff_emp = m.effective_sample_size_empirical(means, T)
    n_eff_theory = m.effective_sample_size(T, "finite")
    assert abs(n_eff_emp - n_eff_theory) / n_eff_theory < 0.15
