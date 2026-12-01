"""Predictive (conditional) observation models for sequential change detection.

A sequential test compares p1(y_t | F_{t-1}) against p0(y_t | F_{t-1}). When
observations are temporally correlated these MUST be conditional densities
(P1.3 factorisation); multiplying marginal densities as if rows were
independent double-counts evidence (experiment E13).

Conventions inherited from P1.3/P1.6 (unchanged):
* Scalar AR(1): n_t = phi*n_{t-1} + eta_t, eta_t ~ N(0, Q). Q is INNOVATION
  variance, P = Q/(1-phi^2) is STATIONARY variance. Models here take P; the
  conditional variance at lag d is P*(1-phi^{2d}).
* Missing entries carry zero information (log-likelihood increment 0).

Audit M12/M15: Cholesky solve only (no explicit matrix inverse); every
location/scale input is validated for finiteness before use.
"""
from __future__ import annotations

import numpy as np

from ais0.hierarchical._numerics import solve_spd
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


def _finite(name, *vals):
    for v in vals:
        if not np.isfinite(float(v)):
            raise ValueError(f"{name} must be finite")


def gaussian_logpdf(y, mean, var) -> float:
    """log N(y; mean, var) for a scalar. var must be finite and > 0."""
    var = float(var)
    if not np.isfinite(var) or var <= 0.0:
        raise ValueError("var must be finite and > 0")
    _finite("y and mean", y, mean)
    y, mean = float(y), float(mean)
    return float(-0.5 * (np.log(2.0 * np.pi) + np.log(var) + (y - mean) ** 2 / var))


def gaussian_mean_shift_increment(y, mu0, mu1, var) -> float:
    """log p1/p0 for H0: N(mu0,var) vs H1: N(mu1,var), known var.

    ell = (mu1-mu0)/var * (y - (mu1+mu0)/2).
    Under H0, E[ell] = -(mu1-mu0)^2/(2 var) < 0; under H1 it is > 0.
    """
    y, mu0, mu1, var = float(y), float(mu0), float(mu1), float(var)
    if not np.isfinite(var) or var <= 0.0:
        raise ValueError("var must be finite and > 0")
    _finite("y, mu0, mu1", y, mu0, mu1)
    return (mu1 - mu0) / var * (y - 0.5 * (mu1 + mu0))


def gaussian_mean_shift_increment_hetero(y, mu0, mu1, var_t) -> float:
    """Known-variance increment with an observation-specific variance var_t."""
    return gaussian_mean_shift_increment(y, mu0, mu1, var_t)


def ar1_observed_conditional_logliks(residual, mask, phi, stat_var):
    """Per-observed-entry conditional log-densities of a zero-mean AR(1).

    first observed entry      ~ N(0, P)
    entry at lag d after prev ~ N(phi^d * prev, P*(1-phi^{2d}))
    Summing the result equals scalar_ar1_observed_log_likelihood (tested).
    """
    r = np.asarray(residual, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_:
        raise ValueError("mask must be boolean")
    if m.shape != r.shape:
        raise ValueError("mask/residual shape mismatch")
    phi, stat_var = float(phi), float(stat_var)
    if not np.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError("|phi| < 1 required")
    if not np.isfinite(stat_var) or stat_var <= 0.0:
        raise ValueError("stat_var must be finite and > 0")
    if np.any(m & ~np.isfinite(r)):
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
    """Total conditional LLR for a mean shift mu0->mu1 on AR(1) noise."""
    y = np.asarray(y, dtype=float).ravel()
    idx0, ll0 = ar1_observed_conditional_logliks(y - mu0, mask, phi, stat_var)
    _, ll1 = ar1_observed_conditional_logliks(y - mu1, mask, phi, stat_var)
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
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(mean)):
        raise ValueError("y and mean must be finite")
    L, logdet = cholesky_logdet(cov)
    d2 = mahalanobis_sq(y - mean, L)
    return float(-0.5 * (y.size * np.log(2.0 * np.pi) + logdet + d2))


def mv_mean_shift_increment(y, mu0, delta, cov) -> float:
    """log p1/p0 for a known-direction multivariate mean shift mu1 = mu0+delta.

    Cholesky solve (audit M12): delta^T cov^-1 (y - mu0 - delta/2).
    """
    y = np.asarray(y, dtype=float).ravel()
    mu0 = np.asarray(mu0, dtype=float).ravel()
    delta = np.asarray(delta, dtype=float).ravel()
    cov = check_positive_definite(np.asarray(cov, dtype=float))
    if not (y.shape == mu0.shape == delta.shape) or cov.shape != (y.size, y.size):
        raise ValueError("shape mismatch in mv_mean_shift_increment")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(mu0))
            and np.all(np.isfinite(delta))):
        raise ValueError("y, mu0 and delta must be finite")
    return float(delta @ solve_spd(cov, y - mu0 - 0.5 * delta))
