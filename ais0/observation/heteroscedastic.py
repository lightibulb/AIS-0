"""Heteroscedastic Gaussian observation: R_t varies with a supplied covariate q_t.

Variance models
---------------
"linear"    : R_t = R0 + diag(q_t * alpha_diag)
              R0 PD, alpha >= 0, q >= 0  =>  R_t PD for all t (Weyl).
              PRESERVES R0's off-diagonals: covariances stay fixed while
              variances grow, so CORRELATIONS DECAY as q increases.
"loglinear" : R_t = diag(sigma_min^2 + exp(a + b * q_t))
              DIAGONAL ONLY -- cross-feature correlation is forced to zero.
              Switching between the two models therefore changes correlation
              structure as well as variance; do not compare them as if only
              the variance differed (B2).

Alignment (B4): the number of latent rows must equal len(q) exactly. Use
``window(start, stop)`` to build an explicitly aligned sub-model.
"""
import hashlib

import numpy as np

from ._numerics import (
    MAX_EXP_ARG, CovarianceError, as_index, batched_cholesky, batched_logdet,
    batched_mahalanobis_sq, check_positive_definite, locked_copy,
)
from .base import ObservationModel


def _q2d(q):
    return q[:, None] if q.ndim == 1 else q


class HeteroscedasticGaussianObservation(ObservationModel):
    """y_t = H z_t + eps_t, eps_t ~ N(0, R_t); independent across t given q."""

    row_local = False        # depends on row POSITION via q_t

    def __init__(self, H, q, model="linear", R0=None, alpha_diag=None,
                 sigma_min=None, a=None, b=None):
        H = locked_copy(H, "H", ndim=2)
        if H.shape[0] == 0 or H.shape[1] == 0:
            raise ValueError("H must be non-empty")
        d = H.shape[0]
        self.H = H
        self.d_obs = d
        self.d_latent = H.shape[1]

        q = locked_copy(q, "q")
        if q.ndim == 1:
            if q.size == 0:
                raise ValueError("q must be non-empty")
        elif q.ndim == 2:
            if q.shape[0] == 0 or q.shape[1] != d:
                raise ValueError("2-D q must have shape (T, {}) with T>0, got {}".format(d, q.shape))
        else:
            raise ValueError("q must be 1-D or 2-D")
        if np.any(q < 0):
            raise ValueError("q must be non-negative")
        self.q = q
        self.T_q = int(q.shape[0])

        if model == "linear":
            if R0 is None or alpha_diag is None:
                raise ValueError("linear model requires R0 and alpha_diag")
            R0 = np.asarray(R0, dtype=float)
            if R0.shape != (d, d):
                raise ValueError("R0 shape must be ({}, {})".format(d, d))
            alpha = locked_copy(alpha_diag, "alpha_diag", ndim=1)
            if alpha.shape != (d,):
                raise ValueError("alpha_diag shape must be ({},)".format(d))
            if np.any(alpha < 0):
                raise ValueError("alpha_diag must be non-negative")
            self.R0 = locked_copy(check_positive_definite(R0), "R0")
            self.alpha_diag = alpha
            self.sigma_min = self.a = self.b = None
        elif model == "loglinear":
            if sigma_min is None or a is None or b is None:
                raise ValueError("loglinear model requires sigma_min, a, b")
            sm = locked_copy(sigma_min, "sigma_min", ndim=1)
            aa = locked_copy(a, "a", ndim=1)
            bb = locked_copy(b, "b", ndim=1)
            for name, arr in (("sigma_min", sm), ("a", aa), ("b", bb)):
                if arr.shape != (d,):
                    raise ValueError("{} shape must be ({},)".format(name, d))
            if np.any(sm <= 0):
                raise ValueError("sigma_min must be > 0")
            self.sigma_min, self.a, self.b = sm, aa, bb
            self.R0 = self.alpha_diag = None
            self._check_exp_range(self.q)          # B3: fail fast, not silently inf
        else:
            raise ValueError("unknown variance model {!r}".format(model))
        self.model = model

    def _check_exp_range(self, q):
        z = self.a[None, :] + self.b[None, :] * _q2d(q)
        zmax = float(np.max(z))
        if zmax > MAX_EXP_ARG:
            raise CovarianceError(
                "loglinear variance overflow: max(a + b*q) = {:.3f} exceeds {:.1f}; "
                "rescale q or reduce a/b".format(zmax, MAX_EXP_ARG))

    @property
    def preserves_correlations(self):
        """True for 'linear' (keeps R0 off-diagonals), False for 'loglinear'."""
        return self.model == "linear"

    def _R_at(self, q_slice):
        q_slice = np.atleast_1d(np.asarray(q_slice, dtype=float))
        T = q_slice.shape[0]
        idx = np.arange(self.d_obs)
        if self.model == "linear":
            R = np.tile(self.R0, (T, 1, 1))
            diag_add = _q2d(q_slice) * self.alpha_diag[None, :]
            R[:, idx, idx] += diag_add
            return R
        self._check_exp_range(q_slice)
        var = self.sigma_min[None, :] ** 2 + np.exp(
            self.a[None, :] + self.b[None, :] * _q2d(q_slice))
        R = np.zeros((T, self.d_obs, self.d_obs))
        R[:, idx, idx] = var
        return R

    def window(self, start, stop):
        """Explicitly aligned sub-model on rows [start, stop) (B4)."""
        start, stop = as_index(start, "start"), as_index(stop, "stop")
        if not 0 <= start < stop <= self.T_q:
            raise ValueError("window must satisfy 0 <= start < stop <= {}".format(self.T_q))
        q = self.q[start:stop]
        if self.model == "linear":
            return HeteroscedasticGaussianObservation(
                self.H, q, "linear", R0=self.R0, alpha_diag=self.alpha_diag)
        return HeteroscedasticGaussianObservation(
            self.H, q, "loglinear", sigma_min=self.sigma_min, a=self.a, b=self.b)

    def predict_mean(self, latent_stack):
        z = np.asarray(latent_stack, dtype=float)
        if z.ndim != 2 or z.shape[1] != self.d_latent:
            raise ValueError("latent_stack must be (T, {})".format(self.d_latent))
        if z.shape[0] != self.T_q:
            raise ValueError(
                "row/q misalignment: q has {} timesteps, latent_stack has {}. "
                "Use window(start, stop) for an explicit sub-range.".format(self.T_q, z.shape[0]))
        return z @ self.H.T

    def sample(self, latent_stack, rng):
        mean = self.predict_mean(latent_stack)
        L = batched_cholesky(self._R_at(self.q))
        w = rng.standard_normal((mean.shape[0], self.d_obs))
        return mean + np.einsum("tij,tj->ti", L, w)   # no summation over t

    def log_prob(self, y, latent_stack):
        y = np.asarray(y, dtype=float)
        mean = self.predict_mean(latent_stack)
        if y.shape != mean.shape:
            raise ValueError("y shape mismatch")
        L = batched_cholesky(self._R_at(self.q))
        d2 = batched_mahalanobis_sq(y - mean, L)
        return -0.5 * (self.d_obs * np.log(2.0 * np.pi) + batched_logdet(L) + d2)

    def covariance_at(self, t):
        """Full R_t at a single timestep (public, bounds-checked) (B6)."""
        t = as_index(t, "t")
        if not 0 <= t < self.T_q:
            raise ValueError("t={} out of range [0, {})".format(t, self.T_q))
        return self._R_at(self.q[t:t + 1])[0].copy()

    def covariances(self):
        """(T, d, d) stack of R_t."""
        return self._R_at(self.q)

    def variance_at(self, t):
        """diag(R_t) at a single timestep."""
        return np.diag(self.covariance_at(t))

    def covariance_eps(self):
        raise ValueError("Cov(eps_t) is time-varying; use covariance_at(t) or covariances()")

    def covariance_y(self, P_z=None):
        raise ValueError("Cov(y_t) is time-varying; use covariance_at(t) and add H P_z H^T")

    def describe(self):
        return {
            "model": "HeteroscedasticGaussianObservation", "variance_model": self.model,
            "d_obs": self.d_obs, "d_latent": self.d_latent, "H": self.H.tolist(),
            "T_q": self.T_q,
            "q_sha256": hashlib.sha256(
                np.ascontiguousarray(self.q, dtype=float).tobytes()).hexdigest(),
            "q_min": float(np.min(self.q)), "q_max": float(np.max(self.q)),
            "R0": None if self.R0 is None else self.R0.tolist(),
            "alpha_diag": None if self.alpha_diag is None else self.alpha_diag.tolist(),
            "sigma_min": None if self.sigma_min is None else self.sigma_min.tolist(),
            "a": None if self.a is None else self.a.tolist(),
            "b": None if self.b is None else self.b.tolist(),
        }
