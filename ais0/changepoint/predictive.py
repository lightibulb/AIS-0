"""Predictive (conditional) observation models for sequential change detection.

A sequential test compares p1(y_t | F_{t-1}) against p0(y_t | F_{t-1}).  When
observations are temporally correlated these MUST be conditional densities
(P1.3 factorisation); multiplying marginal densities as if rows were
independent double-counts evidence (see experiment E13).

Conventions inherited from P1.3/P1.6 (unchanged):
  * Scalar AR(1): n_t = phi*n_{t-1} + eta_t, eta_t ~ N(0, Q).  Q is INNOVATION
    variance, P = Q/(1-phi^2) is the STATIONARY variance.  Models here are
    parameterised by the stationary variance P; the conditional variance at
    lag d is P*(1-phi^{2d}).
  * Missing entries carry zero information (log-likelihood increment 0),
    matching the P1.6 empty-subset rule.
"""
from __future__ import annotations

import numpy as np

from ais0.observation._numerics import (
    check_positive_definite,
    cholesky_logdet,
    mahalanobis_sq,
)

__all__ = [
    "gaussian_logpdf",
    "gaussian_mean_shift_increment",
    "gaussian_mean_shift_increment_hetero",
    "ar1_observed_conditional_logliks",
    "ar1_mean_shift_increment",
    "mvn_logpdf",
    "mv_mean_shift_increment",
]


def gaussian_logpdf(y, mean, var) -> float:
    """log N(y; mean, var) for a scalar. var must be > 0."""
    var = float(var)
    if var <= 0.0 or not np.isfinite(var):
        raise ValueError("var must be finite and > 0")
    y = float(y)
    if not np.isfinite(y):
        raise ValueError("y must be finite")
    return float(-0.5 * (np.log(2.0 * np.pi) + np.log(var) + (y - mean) ** 2 / var))


def gaussian_mean_shift_increment(y, mu0, mu1, var) -> float:
    """log p1/p0 for H0: N(mu0,var) vs H1: N(mu1,var), known var.

    ell = (mu1-mu0)/var * (y - (mu1+mu0)/2).
    Under H0, E[ell] = -(mu1-mu0)^2/(2 var) < 0 (drifts down);
    under H1, E[ell] = +(mu1-mu0)^2/(2 var) > 0.  The sign of the drift is the
    ground-truth check for the CUSUM direction.
    """
    y, mu0, mu1, var = float(y), float(mu0), float(mu1), float(var)
    if var <= 0.0:
        raise ValueError("var must be > 0")
    return (mu1 - mu0) / var * (y - 0.5 * (mu1 + mu0))


def gaussian_mean_shift_increment_hetero(y, mu0, mu1, var_t) -> float:
    """Known-variance increment with an observation-specific variance var_t."""
    return gaussian_mean_shift_increment(y, mu0, mu1, var_t)


def ar1_observed_conditional_logliks(residual, mask, phi, stat_var):
    """Per-observed-entry conditional log-densities of a zero-mean AR(1).

    Uses the exact lag-aware factorisation (same as P1.6):
      first observed entry       ~ N(0, P)
      entry at lag d after prev  ~ N(phi^d * prev, P*(1-phi^{2d}))
    Returns (idx, ll) where idx are observed positions and ll the log-pdfs.
    Summing ll equals scalar_ar1_observed_log_likelihood (tested).
    """
    r = np.asarray(residual, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_:
        raise ValueError("mask must be boolean")
    if m.shape != r.shape:
        raise ValueError("mask/residual shape mismatch")
    if not np.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError("|phi| < 1 required")
    if stat_var <= 0.0:
        raise ValueError("stat_var must be > 0")
    bad = m & ~np.isfinite(r)
    if np.any(bad):
        raise ValueError("non-finite residual at observed positions")
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return idx, np.zeros(0)
    vals = r[idx]
    c = -0.5 * np.log(2.0 * np.pi)
    ll = np.empty(idx.size)
    ll[0] = c - 0.5 * (np.log(stat_var) + vals[0] ** 2 / stat_var)
    for i in range(1, idx.size):
        d = int(idx[i] - idx[i - 1])
        pd = phi ** d
        cv = stat_var * (1.0 - pd * pd)
        ll[i] = c - 0.5 * (np.log(cv) + (vals[i] - pd * vals[i - 1]) ** 2 / cv)
    return idx, ll


def ar1_mean_shift_increment(y, mask, mu0, mu1, phi, stat_var):
    """Total conditional LLR for a mean shift mu0->mu1 on AR(1) noise.

    The conditional variance is identical under H0 and H1 (same phi, P), so it
    cancels; only the conditional means differ.  Returns a scalar sum over the
    observed entries (0 if none).
    """
    y = np.asarray(y, dtype=float).ravel()
    idx0, ll0 = ar1_observed_conditional_logliks(y - mu0, mask, phi, stat_var)
    idx1, ll1 = ar1_observed_conditional_logliks(y - mu1, mask, phi, stat_var)
    if idx0.size == 0:
        return 0.0
    return float(np.sum(ll1 - ll0))


def mvn_logpdf(y, mean, cov) -> float:
    """log N(y; mean, cov) for a d-vector, Cholesky-based (no explicit inv)."""
    y = np.asarray(y, dtype=float).ravel()
    mean = np.asarray(mean, dtype=float).ravel()
    cov = check_positive_definite(np.asarray(cov, dtype=float))
    if y.shape != mean.shape or cov.shape != (y.size, y.size):
        raise ValueError("shape mismatch in mvn_logpdf")
    L, logdet = cholesky_logdet(cov)
    d2 = mahalanobis_sq(y - mean, L)
    return float(-0.5 * (y.size * np.log(2.0 * np.pi) + logdet + d2))


def mv_mean_shift_increment(y, mu0, delta, cov) -> float:
    """log p1/p0 for a known-direction multivariate mean shift mu1 = mu0+delta."""
    y = np.asarray(y, dtype=float).ravel()
    mu0 = np.asarray(mu0, dtype=float).ravel()
    delta = np.asarray(delta, dtype=float).ravel()
    cov = check_positive_definite(np.asarray(cov, dtype=float))
    Sinv = np.linalg.inv(cov)
    return float(delta @ Sinv @ (y - mu0 - 0.5 * delta))
