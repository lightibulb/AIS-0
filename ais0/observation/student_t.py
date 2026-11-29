"""Student-t observation: y_t = H z_t + eps_t, eps_t ~ t_nu(0, R).

R IS THE SCALE MATRIX, NOT THE COVARIANCE.
  * density / sampler use R (scale)
  * Cov(eps) = nu/(nu-2) * R, and exists only for nu > 2
  * E[eps] exists only for nu > 1; for nu <= 1, H z is the LOCATION, not a mean
"""
import warnings
from math import lgamma

import numpy as np

from ._numerics import (
    check_positive_definite, check_psd, cholesky_logdet, locked_copy, mahalanobis_sq,
)
from .base import ObservationModel


class StudentTObservation(ObservationModel):
    """Multivariate Student-t with SCALE matrix R and degrees of freedom nu."""

    row_local = True

    def __init__(self, H, R, nu):
        H = locked_copy(H, "H", ndim=2)
        if H.shape[0] == 0 or H.shape[1] == 0:
            raise ValueError("H must be non-empty, got shape {}".format(H.shape))
        R = check_positive_definite(R)
        if R.shape != (H.shape[0], H.shape[0]):
            raise ValueError("R shape incompatible with H")
        if isinstance(nu, (bool, np.bool_)):
            raise ValueError("nu must be a positive real number, got boolean")
        nu = float(nu)
        if not np.isfinite(nu) or nu <= 0:
            raise ValueError("nu must be finite and positive, got {}".format(nu))
        self.H = H
        self.R = locked_copy(R, "R")
        self.nu = nu
        self.d_obs = H.shape[0]
        self.d_latent = H.shape[1]
        L, logdet = cholesky_logdet(self.R)
        self._L = locked_copy(L, "L")
        self._logdet = logdet
        if nu <= 1.0:
            warnings.warn(
                "nu={} <= 1: the mean does not exist. predict_mean() returns the "
                "LOCATION parameter (use predict_location()).".format(nu),
                UserWarning, stacklevel=2)

    @property
    def has_mean(self):
        return self.nu > 1.0

    @property
    def has_covariance(self):
        return self.nu > 2.0

    def predict_location(self, latent_stack):
        """Location parameter H z (defined for every nu > 0)."""
        z = np.asarray(latent_stack, dtype=float)
        if z.ndim != 2 or z.shape[1] != self.d_latent:
            raise ValueError("latent_stack must be (T, {})".format(self.d_latent))
        return z @ self.H.T

    def predict_mean(self, latent_stack):
        """E[y_t | z_t] = H z, valid only for nu > 1 (else it is the location)."""
        return self.predict_location(latent_stack)

    def sample(self, latent_stack, rng):
        mean = self.predict_location(latent_stack)
        T = mean.shape[0]
        w = rng.standard_normal((T, self.d_obs))
        gauss = w @ self._L.T                       # N(0, R) with R = SCALE
        chi2 = rng.chisquare(self.nu, size=T)       # ONE draw per timestep,
        return mean + gauss / np.sqrt(chi2 / self.nu)[:, None]   # shared across dims

    def log_prob(self, y, latent_stack):
        y = np.asarray(y, dtype=float)
        mean = self.predict_location(latent_stack)
        if y.shape != mean.shape:
            raise ValueError("y shape mismatch")
        d2 = mahalanobis_sq(y - mean, self._L)      # uses SCALE, not covariance
        nu, d = self.nu, self.d_obs
        log_norm = (lgamma((nu + d) / 2.0) - lgamma(nu / 2.0)
                    - 0.5 * d * np.log(nu * np.pi) - 0.5 * self._logdet)
        return log_norm - 0.5 * (nu + d) * np.log1p(d2 / nu)

    def covariance_eps(self):
        """Cov(eps) = nu/(nu-2) * R for nu > 2; raises otherwise."""
        if self.nu <= 2.0:
            raise ValueError("Cov(eps) is undefined for nu={} (requires nu > 2)".format(self.nu))
        return (self.nu / (self.nu - 2.0)) * self.R

    def covariance_y(self, P_z=None):
        """Cov(y_t) = Cov(eps) [+ H P_z H^T]. Requires nu > 2.

        Note: the marginal of y is NOT Student-t when z is random; only its
        first two moments are given here.
        """
        cov = self.covariance_eps()
        if P_z is None:
            return cov
        P = np.asarray(P_z, dtype=float)
        if P.shape != (self.d_latent, self.d_latent):
            raise ValueError("P_z shape mismatch")
        P = check_psd(P)
        return self.H @ P @ self.H.T + cov

    def describe(self):
        return {"model": "StudentTObservation", "nu": self.nu, "d_obs": self.d_obs,
                "d_latent": self.d_latent, "H": self.H.tolist(),
                "R_scale": self.R.tolist()}
