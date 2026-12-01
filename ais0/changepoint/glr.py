"""Generalized likelihood-ratio detectors for unknown post-change parameters.

A GLR maximises the likelihood ratio over candidate change points (and possibly
unknown parameters). It is NOT calibrated like a simple-hypothesis LR: the
maximisation inflates the statistic, so thresholds must be set by simulation.

Implemented reference statistics (iid Gaussian, known variance var, known pre-
change mean mu0), computed causally with a bounded window for cost control:

  mean shift (unknown direction & magnitude), segment (s, t]:
      Lambda = n * (ybar - mu0)^2 / (2 var)
  variance change (unknown direction), mean known mu0, segment (s, t]:
      u = (RSS/n)/var ;  Lambda = (n/2) * (u - 1 - log u)   (>= 0)

Complexity: O(T * max_window) per sequence.
"""
from __future__ import annotations

import numpy as np

__all__ = ["glr_mean_shift_trajectory", "glr_variance_change_trajectory"]


def _prefix(arr, mask):
    vals = np.where(mask, arr, 0.0)
    cnt = mask.astype(float)
    return np.concatenate([[0.0], np.cumsum(vals)]), np.concatenate([[0.0], np.cumsum(cnt)])


def glr_mean_shift_trajectory(y, mask, mu0, var, min_seg=2, max_window=80):
    """Causal G_t = max over candidate starts of the mean-shift GLR. Returns (T,)."""
    y = np.asarray(y, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.shape != y.shape:
        raise ValueError("mask must be boolean with y's shape")
    if var <= 0.0:
        raise ValueError("var must be > 0")
    T = y.size
    cs, cc = _prefix(y, m)
    G = np.zeros(T)
    for t in range(T):
        best = 0.0
        lo = max(0, t - max_window + 1)
        for s in range(lo, t + 1):
            n = cc[t + 1] - cc[s]
            if n < min_seg:
                continue
            seg_sum = cs[t + 1] - cs[s]
            ybar = seg_sum / n
            lam = n * (ybar - mu0) ** 2 / (2.0 * var)
            if lam > best:
                best = lam
        G[t] = best
    return G


def glr_variance_change_trajectory(y, mask, mu0, var0, min_seg=2, max_window=80):
    """Causal G_t for an unknown-direction variance change (mean known)."""
    y = np.asarray(y, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.shape != y.shape:
        raise ValueError("mask must be boolean with y's shape")
    if var0 <= 0.0:
        raise ValueError("var0 must be > 0")
    T = y.size
    sq, cc = _prefix((y - mu0) ** 2, m)
    G = np.zeros(T)
    for t in range(T):
        best = 0.0
        lo = max(0, t - max_window + 1)
        for s in range(lo, t + 1):
            n = cc[t + 1] - cc[s]
            if n < min_seg:
                continue
            rss = sq[t + 1] - sq[s]
            sig1 = rss / n
            if sig1 <= 0.0:
                continue
            u = sig1 / var0
            lam = 0.5 * n * (u - 1.0 - np.log(u))
            if lam > best:
                best = lam
        G[t] = best
    return G
