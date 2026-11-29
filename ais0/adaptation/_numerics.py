"""Numerical helpers for P1.5 adaptation.

Reuses the audited P1.2 covariance utilities (no duplication). Adds time-aware
EMA coefficients, OU discretisation, AR(1) effective information (P1.3
semantics), correlation matrices for regular/irregular sampling, and exact
block GLS. Nothing here silently repairs invalid input.
"""
from __future__ import annotations

import numpy as np

from ais0.observation._numerics import (
    CovarianceError,
    check_positive_definite,
    check_psd,
    locked_copy,
    require_symmetric,
)
from ais0.hierarchical._numerics import solve_spd

__all__ = [
    "CovarianceError", "check_positive_definite", "check_psd", "locked_copy",
    "require_symmetric", "solve_spd",
    "ewma_lambda", "ou_phi", "ar1_variance_inflation",
    "effective_sample_size_ar1", "correlation_matrix", "gls_mean_and_variance",
]


def _check_dt_T(dt: float, T: float) -> None:
    dt, T = float(dt), float(T)
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError(f"dt must be finite and >= 0, got {dt}")
    if not np.isfinite(T) or T <= 0.0:
        raise ValueError(f"timescale must be finite and > 0, got {T}")


def ewma_lambda(dt: float, timescale: float) -> float:
    """lambda(dt) = 1 - exp(-dt/T). Exact hold-discretisation of db/dt=-(b-x)/T."""
    _check_dt_T(dt, timescale)
    return float(1.0 - np.exp(-float(dt) / float(timescale)))


def ou_phi(dt: float, timescale: float) -> float:
    """phi(dt) = exp(-dt/T_b) in (0, 1]. Mean-reverting, NOT a random walk."""
    _check_dt_T(dt, timescale)
    return float(np.exp(-float(dt) / float(timescale)))


def ar1_variance_inflation(phi: float, n: int) -> float:
    """Var(mean of n stationary AR(1) samples) = (R/n) * inflation(phi, n).

    inflation = 1 + 2 sum_{k=1..n-1} (1 - k/n) phi^k   (P1.3 finite-sample form).
    """
    phi = float(phi)
    n = int(n)
    if not np.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError(f"phi must satisfy |phi| < 1, got {phi}")
    if n <= 0:
        raise ValueError("n must be positive")
    if n == 1:
        return 1.0
    k = np.arange(1, n, dtype=float)
    factor = 1.0 + 2.0 * float(np.sum((1.0 - k / n) * phi ** k))
    if factor <= 0.0:
        raise CovarianceError("non-positive variance inflation factor")
    return float(factor)


def effective_sample_size_ar1(phi: float, n: int) -> float:
    """n_eff = n / inflation(phi, n). Correlated rows are not independent evidence."""
    return float(int(n)) / ar1_variance_inflation(phi, n)


def correlation_matrix(times, phi: float, nominal_dt: float) -> np.ndarray:
    """Stationary AR(1)/OU correlation for samples at `times`.

    phi == 0 : identity (independent).
    phi > 0  : continuous-time OU embedding rho(dt)=exp(-|dt|/tau),
               tau = -nominal_dt/ln(phi). Exact for IRREGULAR timestamps.
    phi < 0  : discrete AR(1) rho=phi^|i-j|; requires REGULAR sampling
               (negative phi has no continuous-time OU embedding).
    """
    t = np.asarray(times, dtype=float).ravel()
    phi, nominal_dt = float(phi), float(nominal_dt)
    if t.size == 0 or not np.all(np.isfinite(t)):
        raise ValueError("times must be non-empty and finite")
    if not np.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError(f"|phi| < 1 required, got {phi}")
    if not np.isfinite(nominal_dt) or nominal_dt <= 0.0:
        raise ValueError("nominal_dt must be positive")
    n = t.size
    if phi == 0.0:
        return np.eye(n)
    if phi > 0.0:
        tau = -nominal_dt / np.log(phi)
        return np.exp(-np.abs(t[:, None] - t[None, :]) / tau)
    gaps = np.diff(t)
    if not np.allclose(gaps, nominal_dt, rtol=1e-6, atol=1e-9):
        raise ValueError(
            "negative AR(1) correlation requires regular sampling; "
            "irregular gaps are not embeddable in continuous time")
    lag = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    return phi ** lag


def gls_mean_and_variance(y, Sigma) -> tuple:
    """Exact GLS mean of a correlated block and its variance.

    mean = (1' Sigma^-1 y)/(1' Sigma^-1 1);  var = 1/(1' Sigma^-1 1).
    For stationary AR(1) on a regular grid this equals
    R(1+phi)/(n(1-phi)+2phi)  <=  Var(sample mean) = R/n_eff.
    """
    y = np.asarray(y, dtype=float).ravel()
    S = check_positive_definite(np.asarray(Sigma, dtype=float), max_cond=None)
    if S.shape[0] != y.size or y.size == 0:
        raise ValueError("y/Sigma shape mismatch or empty block")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite entries")
    ones = np.ones(y.size)
    Sinv1 = solve_spd(S, ones)
    denom = float(ones @ Sinv1)
    if denom <= 0.0:
        raise CovarianceError("non-positive GLS information")
    mean = float(ones @ solve_spd(S, y)) / denom
    return mean, 1.0 / denom
