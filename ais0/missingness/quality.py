"""Observation quality -> measurement covariance (P1.6).

Unreliable != missing: a low-quality observation EXISTS with elevated noise
covariance; q_t = 0 does NOT mean missing. The mapping R(q) is an experimental
parameterisation, not a universal law, and a quality score is not automatically
a calibrated probability. Feature dimensions need not deteriorate equally
(general R_extra is allowed).
"""
from __future__ import annotations

import numpy as np

from ais0.observation._numerics import check_positive_definite, check_psd

__all__ = ["quality_to_covariance", "sample_quality"]


def quality_to_covariance(q, R_min, R_extra):
    """R(q) = R_min + (1 - q) * R_extra.

    q scalar -> (d, d); q (T,) -> (T, d, d). Requires q in [0, 1],
    R_min positive definite, R_extra PSD."""
    Rmin = check_positive_definite(np.asarray(R_min, dtype=float))
    Rextra = check_psd(np.asarray(R_extra, dtype=float))
    if Rmin.shape != Rextra.shape:
        raise ValueError("R_min and R_extra shape mismatch")
    q_arr = np.asarray(q, dtype=float)
    if q_arr.ndim == 0:
        qq = float(q_arr)
        if not np.isfinite(qq) or not 0.0 <= qq <= 1.0:
            raise ValueError(f"q must lie in [0, 1], got {qq}")
        return Rmin + (1.0 - qq) * Rextra
    if q_arr.ndim != 1 or q_arr.size == 0 or not np.all(np.isfinite(q_arr)):
        raise ValueError("q must be a scalar or a finite non-empty 1-D array")
    if np.any((q_arr < 0.0) | (q_arr > 1.0)):
        raise ValueError("q entries must lie in [0, 1]")
    w = (1.0 - q_arr)[:, None, None]
    return Rmin[None, :, :] + w * Rextra[None, :, :]


def sample_quality(T: int, rng, alpha: float = 2.0, beta: float = 2.0) -> np.ndarray:
    """Draw qualities in (0, 1): q_t ~ Beta(alpha, beta)."""
    if int(T) <= 0:
        raise ValueError("T must be positive")
    if float(alpha) <= 0.0 or float(beta) <= 0.0:
        raise ValueError("alpha and beta must be > 0")
    return rng.beta(float(alpha), float(beta), size=int(T))
