"""Sequential log-likelihood-ratio accumulation (stable, causal, mask-aware).

S_t = sum_{i<=t} ell_i is computed online. Missing observations contribute
ell_i = 0 (no information), never a fabricated value. A likelihood ratio is NOT
a posterior probability; do not calibrate S_t as one.

Validation policy (audit H4): parameters are validated BEFORE the empty-subset
short circuit, and non-finite values at OBSERVED positions raise instead of
silently propagating NaN -- identical to the P1.6 marginal-likelihood rule.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["iid_gaussian_loglik", "sequential_llr", "cumsum_llr"]


def iid_gaussian_loglik(y, mask, mu, var) -> float:
    """Sum of iid N(mu,var) log-pdfs over observed entries (0 if none)."""
    y = np.asarray(y, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.shape != y.shape:
        raise ValueError("mask must be boolean with y's shape")
    var = float(var)
    if not np.isfinite(var) or var <= 0.0:
        raise ValueError("var must be finite and > 0")
    mu = float(mu)
    if not np.isfinite(mu):
        raise ValueError("mu must be finite")
    obs = y[m]
    if obs.size == 0:
        return 0.0
    if not np.all(np.isfinite(obs)):
        bad = np.flatnonzero(m & ~np.isfinite(y)).tolist()[:10]
        raise ValueError(f"non-finite values at observed positions: {bad}")
    return float(np.sum(-0.5 * (np.log(2.0 * np.pi) + np.log(var) + (obs - mu) ** 2 / var)))


def sequential_llr(y, mask, increment_fn: Callable[[int], float]) -> np.ndarray:
    """Per-step LLR increments ell_t in time order (causal).

    increment_fn(t) must return the increment at time t given information up to
    and including t.  Missing entries are forced to 0 regardless of increment_fn.
    """
    y = np.asarray(y, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.shape != y.shape:
        raise ValueError("mask must be boolean with y's shape")
    ell = np.zeros(y.size)
    for t in range(y.size):
        if not m[t]:
            continue
        val = float(increment_fn(t))
        if not np.isfinite(val):
            raise ValueError("non-finite likelihood increment at t={}".format(t))
        ell[t] = val
    return ell


def cumsum_llr(ell: np.ndarray) -> np.ndarray:
    """Cumulative log-likelihood ratio S_t = sum_{i<=t} ell_i."""
    return np.cumsum(np.asarray(ell, dtype=float))
