"""Partial-observation (marginal) likelihoods for P1.6.

Core rule: with observed subset O_t the likelihood uses the MARGINAL
  y_{t,O} ~ N(mu_O, Sigma_{O,O})
-- never zero/mean imputation, never the full-covariance determinant.
Empty observation subsets contribute exactly 0 log-likelihood (no information)
and are counted, never treated as evidence for or against any hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ais0.observation._numerics import (
    check_positive_definite,
    cholesky_logdet,
    mahalanobis_sq,
)

__all__ = [
    "MarginalLikelihoodResult",
    "marginal_gaussian_logpdf",
    "marginal_gaussian_loglikelihood",
    "scalar_ar1_observed_log_likelihood",
    "scalar_ar1_observed_log_likelihood_dense",
]


@dataclass(frozen=True)
class MarginalLikelihoodResult:
    log_likelihood: float
    n_rows: int
    n_empty_rows: int
    n_observed_cells: int


def _validate_observed(y, mask):
    y = np.asarray(y, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_:
        raise ValueError("mask must have boolean dtype (float masks are rejected)")
    if m.shape != y.shape:
        raise ValueError(f"mask shape {m.shape} != y shape {y.shape}")
    bad = m & ~np.isfinite(y)
    if np.any(bad):
        raise ValueError(
            "non-finite values at indices marked observed: "
            f"{np.flatnonzero(bad).tolist()[:10]}")
    return y, m


def marginal_gaussian_logpdf(y, mean, cov, valid_mask) -> float:
    """log N(y_O; mean_O, cov_{O,O}) for a single row. Empty O -> 0.0."""
    y, m = _validate_observed(y, valid_mask)
    mean = np.asarray(mean, dtype=float).ravel()
    if not np.all(np.isfinite(mean)):
        raise ValueError("mean must be finite")
    cov = np.asarray(cov, dtype=float)
    d = y.size
    if mean.shape != (d,):
        raise ValueError(f"mean shape {mean.shape} != ({d},)")
    if cov.shape != (d, d):
        raise ValueError(f"cov shape {cov.shape} != ({d}, {d})")
    obs = np.flatnonzero(m)
    if obs.size == 0:
        return 0.0
    S = check_positive_definite(cov[np.ix_(obs, obs)])
    L, logdet = cholesky_logdet(S)
    r = y[obs] - mean[obs]
    d2 = mahalanobis_sq(r, L)
    return float(-0.5 * (obs.size * np.log(2.0 * np.pi) + logdet + d2))


def marginal_gaussian_loglikelihood(Y, mean, cov, valid_mask) -> MarginalLikelihoodResult:
    """Sum of per-row marginal log-likelihoods (rows conditionally independent).
    mean: (d,) or (T, d). cov: (d, d) or (T, d, d). Empty rows contribute 0."""
    Y = np.asarray(Y, dtype=float)
    M = np.asarray(valid_mask)
    if Y.ndim != 2:
        raise ValueError("Y must be 2-D (T, d)")
    if M.dtype != np.bool_ or M.shape != Y.shape:
        raise ValueError("valid_mask must be boolean with shape (T, d)")
    T, d = Y.shape
    mean = np.asarray(mean, dtype=float)
    if not np.all(np.isfinite(mean)):
        raise ValueError("mean must be finite")
    if mean.ndim == 1:
        if mean.shape != (d,):
            raise ValueError("mean shape mismatch")
        MU = np.tile(mean, (T, 1))
    elif mean.shape == (T, d):
        MU = mean
    else:
        raise ValueError("mean must be (d,) or (T, d)")
    cov = np.asarray(cov, dtype=float)
    if cov.ndim == 2:
        if cov.shape != (d, d):
            raise ValueError("cov shape mismatch")
        cov2, cov3 = cov, None
    elif cov.ndim == 3 and cov.shape == (T, d, d):
        cov2, cov3 = None, cov
    else:
        raise ValueError("cov must be (d, d) or (T, d, d)")
    ll, n_empty, n_cells = 0.0, 0, 0
    for t in range(T):
        k = int(M[t].sum())
        n_cells += k
        if k == 0:
            n_empty += 1
            continue
        S_full = cov2 if cov3 is None else cov3[t]
        ll += marginal_gaussian_logpdf(Y[t], MU[t], S_full, M[t])
    return MarginalLikelihoodResult(float(ll), T, n_empty, n_cells)


def scalar_ar1_observed_log_likelihood(y, valid_mask, phi: float,
                                       stationary_variance: float) -> dict:
    """EXACT joint log-density of the observed entries of a stationary scalar
    AR(1) under an arbitrary missing pattern, via the Markov factorisation
        p(y_O) = p(y_t1) * prod_i p(y_ti | y_t{i-1})
    with lag-Delta conditional N(phi^Delta * prev, s2 * (1 - phi^{2 Delta})).
    O(k); equivalent to subsetting the dense joint covariance. Missing entries
    are marginalised, never imputed; entries across a gap remain dependent."""
    y, m = _validate_observed(y, valid_mask)
    phi = float(phi)
    s2 = float(stationary_variance)
    if not np.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError(f"|phi| < 1 required, got {phi}")
    if not np.isfinite(s2) or s2 <= 0.0:
        raise ValueError("stationary_variance must be finite and > 0")
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return {"log_likelihood": 0.0, "n_observed": 0, "n_gaps": 0, "max_gap": 0}
    v = y[idx]
    c = -0.5 * np.log(2.0 * np.pi)
    ll = c - 0.5 * (np.log(s2) + v[0] * v[0] / s2)
    n_gaps = 0
    max_gap = 0
    for i in range(1, idx.size):
        delta = int(idx[i] - idx[i - 1])
        if delta > 1:
            n_gaps += 1
            max_gap = max(max_gap, delta)
        phi_d = phi ** delta
        cond_var = s2 * (1.0 - phi_d * phi_d)
        r = v[i] - phi_d * v[i - 1]
        ll += c - 0.5 * (np.log(cond_var) + r * r / cond_var)
    return {"log_likelihood": float(ll), "n_observed": int(idx.size),
            "n_gaps": n_gaps, "max_gap": max_gap}


def scalar_ar1_observed_log_likelihood_dense(y, valid_mask, phi: float,
                                             stationary_variance: float) -> float:
    """O(T^2) dense reference: subset the P1.3 joint covariance. For
    cross-validation of the factorised implementation at small T."""
    from ais0.temporal import ScalarAR1
    y, m = _validate_observed(y, valid_mask)
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return 0.0
    proc = ScalarAR1(phi=float(phi), stationary_variance=float(stationary_variance))
    Sigma = proc.joint_covariance(y.size)[np.ix_(idx, idx)]
    S = check_positive_definite(Sigma, max_cond=None)
    L, logdet = cholesky_logdet(S)
    v = y[idx]
    d2 = mahalanobis_sq(v, L)
    return float(-0.5 * (idx.size * np.log(2.0 * np.pi) + logdet + d2))
