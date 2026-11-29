"""Numerical helpers for observation models.

Nothing here silently repairs invalid input. Tolerances are RELATIVE to matrix
scale (A4). Ill-conditioning is an explicit, separately named policy
(``max_cond``) and is reported as such, never as singularity.
"""
import warnings

import numpy as np

MAX_EXP_ARG = 700.0  # shared overflow policy for exp() in this layer (B3)


class CovarianceError(ValueError):
    """Raised for invalid covariance or scale matrices."""


def as_index(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("{}: expected an integer, got boolean".format(name))
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise ValueError("{}: expected an integer, got {}".format(name, type(value).__name__))


def locked_copy(a, name="array", ndim=None):
    """Owned, finite, write-locked float copy. Prevents post-hoc model mutation."""
    arr = np.array(a, dtype=float, copy=True)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError("{}: expected {}-D, got shape {}".format(name, ndim, arr.shape))
    if not np.all(np.isfinite(arr)):
        raise ValueError("{}: contains non-finite entries".format(name))
    arr.flags.writeable = False
    return arr


def _square(R):
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise CovarianceError("expected square matrix, got shape {}".format(R.shape))
    if R.shape[0] == 0:
        raise CovarianceError("matrix must be non-empty (got 0x0)")
    return R


def require_symmetric(R, rtol=1e-12):
    """Validate symmetry with a scale-relative tolerance. Never repairs R.

    Asymmetry within rtol*max|R| is tolerated. NumPy's cholesky/eigvalsh
    then read the LOWER triangle, so within tolerance the lower triangle
    is authoritative; lower rtol if you need exact symmetry.
    """
    R = _square(R)
    if not np.all(np.isfinite(R)):
        raise CovarianceError("matrix contains non-finite entries")
    scale = float(np.max(np.abs(R)))
    asym = float(np.max(np.abs(R - R.T)))
    tol = rtol * scale
    if asym > tol:
        raise CovarianceError(
            "matrix is not symmetric (max asymmetry {:.3e} > tolerance {:.3e})".format(asym, tol))
    return R


def symmetrize(R, rtol=1e-12):
    """Deprecated alias for require_symmetric (A5: the name promised a repair)."""
    return require_symmetric(R, rtol=rtol)


def check_positive_definite(R, max_cond=1e12, rtol=1e-12, tol=None):
    """Require symmetric PD. ``max_cond`` is a conditioning policy, not a PD test."""
    if tol is not None:
        warnings.warn(
            "check_positive_definite(tol=...) is deprecated: it now sets "
            "max_cond = 1/tol (a conditioning policy). Use max_cond= or rtol=.",
            DeprecationWarning, stacklevel=2)
        max_cond = 1.0 / float(tol)
    R = require_symmetric(R, rtol=rtol)
    try:
        np.linalg.cholesky(R)
    except np.linalg.LinAlgError as exc:
        eig = np.linalg.eigvalsh(R)
        raise CovarianceError(
            "matrix is not positive definite (eigenvalues: {})".format(eig.tolist())) from exc
    eig = np.linalg.eigvalsh(R)
    lo, hi = float(eig[0]), float(eig[-1])
    if lo <= 0.0:
        raise CovarianceError(
            "matrix is not positive definite (min eigenvalue {:.3e})".format(lo))
    cond = hi / lo
    if max_cond is not None and cond > float(max_cond):
        raise CovarianceError(
            "matrix is ill-conditioned (cond {:.3e} > max_cond {:.3e}); "
            "rescale features or raise max_cond explicitly".format(cond, float(max_cond)))
    return R


def check_psd(R, rtol=1e-12, tol=None):
    """Require symmetric PSD (finite, non-empty, relative tolerance)."""
    if tol is not None:
        warnings.warn(
            "check_psd(tol=...) is deprecated; use rtol= (same semantics).",
            DeprecationWarning, stacklevel=2)
        rtol = float(tol)
    R = require_symmetric(R)
    scale = float(np.max(np.abs(R)))
    lo = float(np.linalg.eigvalsh(R)[0])
    if lo < -rtol * scale:
        raise CovarianceError(
            "matrix is not positive semidefinite (min eigenvalue {:.3e})".format(lo))
    return R


def cholesky_logdet(R):
    """(L, log|R|) with R = L L^T. R must already be validated PD."""
    L = np.linalg.cholesky(R)
    return L, 2.0 * float(np.sum(np.log(np.diag(L))))


def mahalanobis_sq(r, L):
    """||L^{-1} r||^2 = r^T R^{-1} r for r of shape (d,) or (T, d)."""
    r = np.asarray(r, dtype=float)
    L = np.asarray(L, dtype=float)
    d = L.shape[0]
    if r.ndim == 1:
        if r.shape[0] != d:
            raise ValueError("r shape {} incompatible with L ({}, {})".format(r.shape, d, d))
        w = np.linalg.solve(L, r)
        return float(w @ w)
    if r.ndim == 2:
        if r.shape[1] != d:
            raise ValueError("r shape {} incompatible with L ({}, {})".format(r.shape, d, d))
        w = np.linalg.solve(L, r.T)
        return np.sum(w * w, axis=0)
    raise ValueError("r must be 1-D or 2-D, got ndim={}".format(r.ndim))


def batched_cholesky(R):
    return np.linalg.cholesky(R)


def batched_logdet(L):
    return 2.0 * np.sum(np.log(np.diagonal(L, axis1=-2, axis2=-1)), axis=-1)


def batched_mahalanobis_sq(r, L):
    # [..., None] keeps NumPy>=2 solve() broadcasting unambiguous.
    w = np.linalg.solve(L, r[..., None]).squeeze(-1)
    return np.sum(w * w, axis=-1)
