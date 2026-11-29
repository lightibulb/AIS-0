"""Joint vs conditional likelihood, incorrect-model experiments."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0.temporal import ScalarAR1, MultivariateAR1


def test_joint_equals_factorized_scalar():
    m = ScalarAR1(phi=0.5, stationary_variance=1.0)
    rng = np.random.default_rng(47)
    n = m.sample(30, rng)
    total = m.log_likelihood(n)
    parts = m.log_likelihood_initial_only(n) + m.log_likelihood_conditional_only(n)
    assert total == pytest.approx(parts, abs=1e-12)


def test_joint_equals_factorized_multivariate():
    A = np.array([[0.5, 0.1], [0.0, 0.4]])
    Q = np.array([[1.0, 0.2], [0.2, 0.5]])
    m = MultivariateAR1(A, Q)
    rng = np.random.default_rng(53)
    x = m.sample(20, rng)
    total = m.log_likelihood(x)
    parts = m.log_likelihood_initial_only(x) + m.log_likelihood_conditional_only(x)
    assert total == pytest.approx(parts, abs=1e-10)


def test_independent_model_understates_uncertainty():
    """When phi > 0, treating data as iid underestimates uncertainty of the mean."""
    phi = 0.8
    T = 500
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    var_true = m.stationary_variance / m.effective_sample_size(T, "finite")
    var_naive = m.stationary_variance / T
    assert var_true > var_naive * 3


def test_q_vs_p_substitution_wrong():
    """Using P (stationary var) instead of Q (innovation var) in conditional
    likelihood distorts the result. We do not claim a universal direction;
    we verify the two are numerically different on representative data."""
    phi = 0.7
    m = ScalarAR1(phi=phi, innovation_variance=1.0)
    rng = np.random.default_rng(61)
    n = m.sample(200, rng)
    correct_cond = m.log_likelihood_conditional_only(n)
    e = n[1:] - phi * n[:-1]
    p = m.stationary_variance
    naive_cond = float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(p) + e * e / p))
    assert abs(correct_cond - naive_cond) > 1.0


def test_wrong_phi_degrades_innovations():
    """True phi=0.6; fitting phi=0.1 leaves strong lag-1 ACF in innovations."""
    true_phi = 0.6
    m_true = ScalarAR1(phi=true_phi, stationary_variance=1.0)
    m_wrong = ScalarAR1(phi=0.1, stationary_variance=1.0)
    rng = np.random.default_rng(67)
    n = m_true.sample(50000, rng)
    e_wrong = m_wrong.innovations(n)
    ac1 = np.corrcoef(e_wrong[:-1], e_wrong[1:])[0, 1]
    assert ac1 > 0.3


def test_wrong_phi_lower_likelihood():
    """The true model wins on data it generated. Identifiability of the correct
    model; not a claim about direction under arbitrary misspecification."""
    m_true = ScalarAR1(phi=0.6, stationary_variance=1.0)
    m_wrong = ScalarAR1(phi=0.1, stationary_variance=1.0)
    rng = np.random.default_rng(71)
    n = m_true.sample(500, rng)
    ll_true = m_true.log_likelihood(n)
    ll_wrong = m_wrong.log_likelihood(n)
    assert ll_true > ll_wrong
