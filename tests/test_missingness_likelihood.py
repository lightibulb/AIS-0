"""Marginal likelihood correctness against INDEPENDENT references."""
import numpy as np
import pytest

from ais0.missingness import (
    marginal_gaussian_loglikelihood,
    marginal_gaussian_logpdf,
    scalar_ar1_observed_log_likelihood,
    scalar_ar1_observed_log_likelihood_dense,
)
from ais0.temporal import ScalarAR1


def _ref_logpdf(y, mu, S):
    """Independent reference: slogdet + solve (different path from cholesky)."""
    k = y.size
    sign, logdet = np.linalg.slogdet(S)
    assert sign > 0
    r = y - mu
    d2 = float(r @ np.linalg.solve(S, r))
    return -0.5 * (k * np.log(2 * np.pi) + logdet + d2)


def test_full_row_matches_independent_reference():
    mu = np.array([0.5, -1.0])
    S = np.array([[2.0, 0.4], [0.4, 1.0]])
    y = np.array([1.3, -0.7])
    got = marginal_gaussian_logpdf(y, mu, S, np.array([True, True]))
    assert got == pytest.approx(_ref_logpdf(y, mu, S), abs=1e-10)


def test_partial_row_is_1d_marginal():
    mu = np.array([0.5, -1.0])
    S = np.array([[2.0, 0.4], [0.4, 1.0]])
    y = np.array([1.3, -0.7])
    got = marginal_gaussian_logpdf(y, mu, S, np.array([True, False]))
    expect = -0.5 * (np.log(2 * np.pi) + np.log(2.0) + (1.3 - 0.5) ** 2 / 2.0)
    assert got == pytest.approx(expect, abs=1e-12)


def test_empty_subset_contributes_zero():
    assert marginal_gaussian_logpdf([np.nan], [0.0], [[1.0]], [False]) == 0.0


def test_stack_sums_rows_and_counts_empty():
    Y = np.array([[0.1, 0.2], [np.nan, np.nan], [-0.3, 0.4]])
    M = np.array([[True, True], [False, False], [True, False]])
    mu = np.zeros(2)
    S = np.array([[1.0, 0.2], [0.2, 0.5]])
    res = marginal_gaussian_loglikelihood(Y, mu, S, M)
    assert res.n_empty_rows == 1 and res.n_observed_cells == 3
    expect = (marginal_gaussian_logpdf(Y[0], mu, S, M[0])
              + marginal_gaussian_logpdf(Y[2], mu, S, M[2]))
    assert res.log_likelihood == pytest.approx(expect, abs=1e-12)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        marginal_gaussian_logpdf([1.0], [0.0], [[1.0]], np.array([1.0]))
    with pytest.raises(ValueError):
        marginal_gaussian_logpdf([np.nan], [0.0], [[1.0]], np.array([True]))
    with pytest.raises(ValueError):
        marginal_gaussian_loglikelihood(np.zeros((3, 2)), np.zeros(2), np.eye(2),
                                        np.ones((3, 1), dtype=bool))
    with pytest.raises(Exception):
        marginal_gaussian_logpdf([1.0, 1.0], [0.0, 0.0],
                                 np.array([[1.0, 1.0], [1.0, 1.0]]),
                                 np.array([True, True]))


def test_ar1_factorised_matches_dense_and_full_joint():
    rng = np.random.default_rng(11)
    proc = ScalarAR1(phi=0.6, stationary_variance=1.5)
    y = proc.sample(120, rng)
    mask = np.ones(120, dtype=bool)
    mask[30:50] = False
    mask[80:85] = False
    fact = scalar_ar1_observed_log_likelihood(y, mask, 0.6, 1.5)["log_likelihood"]
    dense = scalar_ar1_observed_log_likelihood_dense(y, mask, 0.6, 1.5)
    assert fact == pytest.approx(dense, abs=1e-8)
    full = scalar_ar1_observed_log_likelihood(y, np.ones(120, dtype=bool), 0.6, 1.5)
    assert full["log_likelihood"] == pytest.approx(proc.log_likelihood(y), abs=1e-8)


def test_ar1_gap_structure_reported():
    y = np.array([1.0, 1.0, 1.0])
    mask = np.array([True, False, True])
    out = scalar_ar1_observed_log_likelihood(y, mask, 0.5, 1.0)
    assert out["n_gaps"] == 1 and out["max_gap"] == 2 and out["n_observed"] == 2
    empty = scalar_ar1_observed_log_likelihood(y, np.zeros(3, dtype=bool), 0.5, 1.0)
    assert empty["log_likelihood"] == 0.0 and empty["n_observed"] == 0
