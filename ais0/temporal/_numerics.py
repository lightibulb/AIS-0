"""Numerical helpers for P1.3 temporal noise.

Reuses P1.2's validated covariance utilities (no duplication). Adds the
stability test and the exact discrete-Lyapunov solver.
"""
import numpy as np

from ais0.observation._numerics import (
    CovarianceError,
    check_positive_definite,
    cholesky_logdet,
    locked_copy,
    mahalanobis_sq,
)

__all__ = [
    "CovarianceError", "check_positive_definite", "cholesky_logdet",
    "locked_copy", "mahalanobis_sq", "require_stable", "lyapunov_solve",
]


def require_stable(A, name="A"):
    """Require spectral radius rho(A) < 1. Returns A unchanged."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("{}: expected square matrix, got shape {}".format(name, A.shape))
    if A.size == 0:
        raise ValueError("{}: empty matrix".format(name))
    if not np.all(np.isfinite(A)):
        raise ValueError("{}: contains non-finite entries".format(name))
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    if not np.isfinite(rho):
        raise ValueError("{}: spectral radius is not finite".format(name))
    if rho >= 1.0:
        raise ValueError(
            "{}: unstable transition matrix; spectral radius {:.6f} "
            "must be < 1 for stationarity".format(name, rho))
    return A


def lyapunov_solve(A, Q):
    """Exact P solving  P = A P A^T + Q  via Kronecker vectorization.

    Uses  vec(A P A^T) = (A (x) A) vec(P)  =>  vec(P) = (I - A(x)A)^-1 vec(Q).
    Complexity O(d^6). Fine for d <= 20. Iterative solver for larger d.
    Requires stable A and PD Q.
    """
    A = require_stable(A)
    Q = check_positive_definite(Q, max_cond=None)
    d = A.shape[0]
    if Q.shape != (d, d):
        raise ValueError("Q shape {} incompatible with A shape {}".format(Q.shape, A.shape))
    M = np.eye(d * d) - np.kron(A, A)
    try:
        P_vec = np.linalg.solve(M, Q.ravel(order="F"))
    except np.linalg.LinAlgError as exc:
        raise CovarianceError(
            "Lyapunov system singular; A is at or beyond the stability boundary") from exc
    P = P_vec.reshape((d, d), order="F")
    return 0.5 * (P + P.T)
