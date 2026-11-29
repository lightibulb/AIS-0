"""Numerical linear algebra and covariance validation helpers for P1.4."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ais0.observation._numerics import (
    CovarianceError,
    check_positive_definite,
    check_psd,
    cholesky_logdet,
    locked_copy,
    mahalanobis_sq,
    require_symmetric,
)

__all__ = [
    "CovarianceError",
    "RegularizationInfo",
    "check_positive_definite",
    "check_psd",
    "cholesky_logdet",
    "locked_copy",
    "mahalanobis_sq",
    "require_symmetric",
    "condition_number_spd",
    "ensure_spd_with_report",
    "solve_spd",
    "logdet_spd",
]


@dataclass(frozen=True)
class RegularizationInfo:
    """Explicit record of numerical conditioning and any diagonal jitter applied."""

    applied: bool
    jitter: float
    min_eig_raw: float
    max_eig_raw: float
    cond_raw: float
    reason: str


def condition_number_spd(M: np.ndarray) -> Tuple[float, float, float]:
    """Return (min_eig, max_eig, cond) from symmetric eigenvalues."""
    S = require_symmetric(M, rtol=1e-10)
    eig = np.linalg.eigvalsh(S)
    lo = float(eig[0])
    hi = float(eig[-1])
    if lo <= 0.0:
        cond = float("inf")
    else:
        cond = hi / lo
    return lo, hi, cond


def ensure_spd_with_report(
    M: np.ndarray,
    *,
    name: str = "covariance",
    min_jitter: float = 1e-10,
    max_cond: Optional[float] = 1e12,
    allow_regularize: bool = True,
) -> Tuple[np.ndarray, RegularizationInfo]:
    """Validate or minimally regularize a symmetric covariance matrix with full reporting.

    Never silently clips negative variances without recording RegularizationInfo.
    If allow_regularize is False, delegates strictly to check_positive_definite.
    """
    S = require_symmetric(M, rtol=1e-10)
    eig = np.linalg.eigvalsh(S)
    lo = float(eig[0])
    hi = float(eig[-1])
    cond_raw = float(hi / lo) if lo > 0.0 else float("inf")

    if not allow_regularize:
        validated = check_positive_definite(S, max_cond=max_cond)
        info = RegularizationInfo(
            applied=False,
            jitter=0.0,
            min_eig_raw=lo,
            max_eig_raw=hi,
            cond_raw=cond_raw,
            reason="strict_spd_no_regularization",
        )
        return validated, info

    needs_jitter = (lo <= 0.0) or (max_cond is not None and np.isfinite(cond_raw) and cond_raw > max_cond) or (not np.isfinite(cond_raw))
    if not needs_jitter:
        info = RegularizationInfo(
            applied=False,
            jitter=0.0,
            min_eig_raw=lo,
            max_eig_raw=hi,
            cond_raw=cond_raw,
            reason="already_spd_within_conditioning",
        )
        return 0.5 * (S + S.T), info

    scale = max(abs(hi), abs(lo), 1.0)
    jitter = max(float(min_jitter), 1e-12 * scale)
    if lo <= 0.0:
        jitter = max(jitter, (-lo) + 1e-10 * scale)
    if max_cond is not None and np.isfinite(max_cond) and max_cond > 1.0:
        target_lo = max(hi / float(max_cond), 1e-12 * scale)
        if target_lo > lo:
            jitter = max(jitter, (target_lo - lo) + 1e-12 * scale)

    d = S.shape[0]
    for _ in range(25):
        cand = 0.5 * (S + S.T) + jitter * np.eye(d)
        try:
            np.linalg.cholesky(cand)
            c_eig = np.linalg.eigvalsh(cand)
            c_cond = float(c_eig[-1] / c_eig[0])
            if max_cond is None or not np.isfinite(max_cond) or c_cond <= max_cond:
                reason = "non_positive_eigenvalue" if lo <= 0.0 else "ill_conditioned"
                info = RegularizationInfo(
                    applied=True,
                    jitter=float(jitter),
                    min_eig_raw=lo,
                    max_eig_raw=hi,
                    cond_raw=cond_raw,
                    reason=f"{name}:{reason}",
                )
                return cand, info
        except np.linalg.LinAlgError:
            pass
        jitter *= 10.0

    raise CovarianceError(f"{name}: failed to regularize matrix even with jitter={jitter:.3e}")


def solve_spd(A: np.ndarray, B_rhs: np.ndarray) -> np.ndarray:
    """Solve A X = B_rhs for SPD matrix A using Cholesky decomposition."""
    S = require_symmetric(A, rtol=1e-10)
    L = np.linalg.cholesky(S)
    Y = np.linalg.solve(L, B_rhs)
    return np.linalg.solve(L.T, Y)


def logdet_spd(A: np.ndarray) -> float:
    """Compute log|A| for SPD matrix A via Cholesky."""
    _, ld = cholesky_logdet(A)
    return ld
