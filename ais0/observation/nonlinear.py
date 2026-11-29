"""Nonlinear observation models: y_t = f(H z_t) + Gaussian noise.

Cov(y_t | z_t) = R, but Cov(y_t) != H P_z H^T + R: linear covariance propagation
is INVALID for nonlinear f. Use Monte Carlo instead.
"""
import numpy as np

from ._numerics import (
    MAX_EXP_ARG, check_positive_definite, cholesky_logdet, locked_copy, mahalanobis_sq,
)
from .base import ObservationModel


class _NonlinearGaussianBase(ObservationModel):
    row_local = True

    def __init__(self, H, R):
        H = locked_copy(H, "H", ndim=2)
        if H.shape[0] == 0 or H.shape[1] == 0:
            raise ValueError("H must be non-empty")
        R = check_positive_definite(R)
        if R.shape != (H.shape[0], H.shape[0]):
            raise ValueError("R shape incompatible with H")
        self.H = H
        self.R = locked_copy(R, "R")
        self.d_obs = H.shape[0]
        self.d_latent = H.shape[1]
        L, logdet = cholesky_logdet(self.R)
        self._L = locked_copy(L, "L")
        self._logdet = logdet

    def _apply(self, hz):
        raise NotImplementedError

    def predict_mean(self, latent_stack):
        z = np.asarray(latent_stack, dtype=float)
        if z.ndim != 2 or z.shape[1] != self.d_latent:
            raise ValueError("latent_stack must be (T, {})".format(self.d_latent))
        return self._apply(z @ self.H.T)

    def sample(self, latent_stack, rng):
        mean = self.predict_mean(latent_stack)
        w = rng.standard_normal((mean.shape[0], self.d_obs))
        return mean + w @ self._L.T

    def log_prob(self, y, latent_stack):
        y = np.asarray(y, dtype=float)
        mean = self.predict_mean(latent_stack)
        if y.shape != mean.shape:
            raise ValueError("y shape mismatch")
        d2 = mahalanobis_sq(y - mean, self._L)
        return -0.5 * (self.d_obs * np.log(2.0 * np.pi) + self._logdet) - 0.5 * d2

    def covariance_eps(self):
        return self.R.copy()

    def covariance_y(self, P_z=None):
        if P_z is None:
            return self.R.copy()
        raise ValueError(
            "linear covariance propagation is invalid for nonlinear h; "
            "estimate Cov(y) by Monte Carlo")

    def describe(self):
        return {"model": type(self).__name__, "d_obs": self.d_obs,
                "d_latent": self.d_latent, "H": self.H.tolist(), "R": self.R.tolist()}


class SaturationObservation(_NonlinearGaussianBase):
    """y_t = tanh(H z_t) + eps_t. Bounded mean; saturating (many-to-one) tails."""

    def _apply(self, hz):
        return np.tanh(hz)


class ExponentialObservation(_NonlinearGaussianBase):
    """y_t = exp(H z_t) + eps_t.

    The mean is positive in exact arithmetic; in float64 it underflows to 0.0
    for H z below about -745. Overflow is rejected explicitly at max_log.
    """

    def __init__(self, H, R, max_log=700.0):
        super().__init__(H, R)
        if isinstance(max_log, (bool, np.bool_)):
            raise ValueError("max_log must be a finite number")
        max_log = float(max_log)
        if not np.isfinite(max_log) or max_log > MAX_EXP_ARG:
            raise ValueError(
                "max_log must be finite and <= {:.1f}, got {}".format(MAX_EXP_ARG, max_log))
        self.max_log = max_log

    def _apply(self, hz):
        if np.any(hz > self.max_log):
            raise ValueError(
                "exponential mean overflow: max(H z) = {:.2f} exceeds max_log={:.2f}".format(
                    float(np.max(hz)), self.max_log))
        return np.exp(hz)

    def describe(self):
        d = super().describe()
        d["max_log"] = self.max_log
        return d
