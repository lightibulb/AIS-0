"""Information accounting: observation COUNT is not information (P1.6).

For a linear-Gaussian observation y = H x + eps, eps ~ N(0, R), known R, and
observed feature subset O, the per-observation Fisher information about x is
    I = H_O^T R_{O,O}^{-1} H_O .
Assumptions: known covariance, linear H, Gaussian noise, conditional
independence of rows. Temporal dependence changes how such terms accumulate:
use P1.3 effective sample sizes rather than raw counts.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ais0.hierarchical._numerics import solve_spd
from ais0.observation._numerics import check_positive_definite

__all__ = ["gaussian_observation_information", "information_trace",
           "information_loss_ratio"]


def gaussian_observation_information(H, R, observed_dims: Optional[Sequence[int]] = None) -> np.ndarray:
    """I = H_O^T R_{O,O}^{-1} H_O via Cholesky solve (no explicit inverse).
    Empty observed subset -> zero information matrix."""
    H = np.asarray(H, dtype=float)
    R = check_positive_definite(np.asarray(R, dtype=float))
    if H.ndim != 2 or H.shape[0] != R.shape[0]:
        raise ValueError("H must be 2-D with H.shape[0] == R.shape[0]")
    if observed_dims is None:
        H_O, S = H, R
    else:
        obs = np.asarray(sorted(int(j) for j in observed_dims), dtype=int)
        if obs.size == 0:
            return np.zeros((H.shape[1], H.shape[1]))
        if obs.min() < 0 or obs.max() >= H.shape[0]:
            raise ValueError("observed_dims out of range")
        H_O = H[obs, :]
        S = R[np.ix_(obs, obs)]
    return H_O.T @ solve_spd(S, H_O)


def information_trace(H, R, observed_dims=None) -> float:
    """Trace of the per-observation information matrix."""
    return float(np.trace(gaussian_observation_information(H, R, observed_dims)))


def information_loss_ratio(info_full, info_partial) -> float:
    """1 - trace(partial)/trace(full): 0 = no loss, 1 = total loss."""
    tf = float(np.trace(np.asarray(info_full, dtype=float)))
    tp = float(np.trace(np.asarray(info_partial, dtype=float)))
    if tf <= 0.0:
        raise ValueError("full information trace must be positive")
    if tp < 0.0 or tp > tf + 1e-10 * tf:
        raise ValueError("partial information cannot exceed full information")
    return float(1.0 - tp / tf)
