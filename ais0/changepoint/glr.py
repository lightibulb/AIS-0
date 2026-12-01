"""Generalized likelihood-ratio detectors for unknown post-change parameters.

A GLR maximises the likelihood ratio over candidate change points (and possibly
unknown parameters). It is NOT calibrated like a simple-hypothesis LR: the
maximisation inflates the statistic, so thresholds must be set by simulation.

Reference statistics (iid Gaussian, known variance, known pre-change mean mu0),
computed causally with a bounded window for cost control:
  mean shift      : Lambda = n * (ybar - mu0)^2 / (2 var)
  variance change : u = (RSS/n)/var ; Lambda = (n/2)(u - 1 - log u)  (>= 0)

Audit M13: min_seg / max_window / var / mu0 are validated and non-finite values
at OBSERVED positions raise instead of silently poisoning the statistic.
Complexity: O(T * max_window) per sequence.
"""
from __future__ import annotations

import numpy as np

__all__ = ["glr_mean_shift_trajectory", "glr_variance_change_trajectory"]


def _prepare(y, mask, mu0, var, min_seg, max_window):
    y = np.asarray(y, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.shape != y.shape:
        raise ValueError("mask must be boolean with y's shape")
    if np.any(m & ~np.isfinite(y)):
        raise ValueError("non-finite value at an observed position")
    var, mu0 = float(var), float(mu0)
    if not np.isfinite(var) or var <= 0.0:
        raise ValueError("var must be finite and > 0")
    if not np.isfinite(mu0):
        raise ValueError("mu0 must be finite")
    if int(min_seg) < 1:
        raise ValueError("min_seg must be >= 1")
    if int(max_window) < 1:
        raise ValueError("max_window must be >= 1")
    return y, m, mu0, var, int(min_seg), int(max_window)


def _prefix(arr, mask):
    vals = np.where(mask, arr, 0.0)
    cnt = mask.astype(float)
    return (np.concatenate([[0.0], np.cumsum(vals)]),
            np.concatenate([[0.0], np.cumsum(cnt)]))


def glr_mean_shift_trajectory(y, mask, mu0, var, min_seg=2, max_window=80):
    """Causal G_t = max over candidate starts of the mean-shift GLR. Returns (T,)."""
    y, m, mu0, var, min_seg, max_window = _prepare(y, mask, mu0, var, min_seg, max_window)
    cs, cc = _prefix(y, m)
    G = np.zeros(y.size)
    for t in range(y.size):
        best = 0.0
        for s in range(max(0, t - max_window + 1), t + 1):
            n = cc[t + 1] - cc[s]
            if n < min_seg:
                continue
            ybar = (cs[t + 1] - cs[s]) / n
            lam = n * (ybar - mu0) ** 2 / (2.0 * var)
            if lam > best:
                best = lam
        G[t] = best
    return G


def glr_variance_change_trajectory(y, mask, mu0, var0, min_seg=2, max_window=80):
    """Causal G_t for an unknown-direction variance change (mean known)."""
    y, m, mu0, var0, min_seg, max_window = _prepare(y, mask, mu0, var0, min_seg, max_window)
    sq, cc = _prefix((y - mu0) ** 2, m)
    G = np.zeros(y.size)
    for t in range(y.size):
        best = 0.0
        for s in range(max(0, t - max_window + 1), t + 1):
            n = cc[t + 1] - cc[s]
            if n < min_seg:
                continue
            sig1 = (sq[t + 1] - sq[s]) / n
            if sig1 <= 0.0:
                continue
            u = sig1 / var0
            lam = 0.5 * n * (u - 1.0 - np.log(u))
            if lam > best:
                best = lam
        G[t] = best
    return G
