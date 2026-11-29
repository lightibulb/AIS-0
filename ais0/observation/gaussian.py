"""Gaussian observation: y_t = H z_t + eps_t, eps_t ~ N(0, R).

R is the measurement-noise COVARIANCE (for Student-t it is a SCALE matrix).
"""
import numpy as np

from ._numerics import (
    as_index, check_positive_definite, check_psd, cholesky_logdet,
    locked_copy, mahalanobis_sq,
)
from .base import ObservationModel


def additive_H(d, output_dims=None):
    """(len(output_dims) or d, 4d) additive projection of [theta, b, u, c]."""
    d = as_index(d, "d")
    if d <= 0:
        raise ValueError("d must be positive, got {}".format(d))
    if output_dims is None:
        dims = list(range(d))
    else:
        dims = [as_index(j, "output_dims") for j in output_dims]
        if not dims:
            raise ValueError("output_dims must be non-empty")
        if len(set(dims)) != len(dims):
            raise ValueError("output_dims contains duplicates: {}".format(dims))
        for j in dims:
            if not 0 <= j < d:
                raise ValueError("output_dims entry {} out of range [0, {})".format(j, d))
    H = np.zeros((len(dims), 4 * d))
    for i, j in enumerate(dims):
        for k in range(4):
            H[i, k * d + j] = 1.0
    return H


class GaussianObservation(ObservationModel):
    """y_t = H z_t + eps_t, eps_t ~ N(0, R).

    Cov(y_t | z_t) = R.  Cov(y_t) = H P_z H^T + R when z_t ~ N(mu, P_z) and the
    noise is independent of z_t. Parameters are copied and write-locked.
    """

    row_local = True

    def __init__(self, H, R):
        H = locked_copy(H, "H", ndim=2)
        if H.shape[0] == 0 or H.shape[1] == 0:
            raise ValueError("H must be non-empty, got shape {}".format(H.shape))
        R = check_positive_definite(R)
        if R.shape != (H.shape[0], H.shape[0]):
            raise ValueError("R shape {} incompatible with H shape {}".format(R.shape, H.shape))
        self.H = H
        self.R = locked_copy(R, "R")
        self.d_obs = H.shape[0]
        self.d_latent = H.shape[1]
        L, logdet = cholesky_logdet(self.R)
        self._L = locked_copy(L, "L")
        self._logdet = logdet

    def predict_mean(self, latent_stack):
        z = np.asarray(latent_stack, dtype=float)
        if z.ndim != 2 or z.shape[1] != self.d_latent:
            raise ValueError("latent_stack must be (T, {}), got {}".format(self.d_latent, z.shape))
        return z @ self.H.T

    def sample(self, latent_stack, rng):
        mean = self.predict_mean(latent_stack)
        w = rng.standard_normal((mean.shape[0], self.d_obs))
        return mean + w @ self._L.T          # i.i.d. across t; mixes features only

    def log_prob(self, y, latent_stack):
        y = np.asarray(y, dtype=float)
        mean = self.predict_mean(latent_stack)
        if y.shape != mean.shape:
            raise ValueError("y shape {} incompatible with mean shape {}".format(y.shape, mean.shape))
        d2 = mahalanobis_sq(y - mean, self._L)
        return -0.5 * (self.d_obs * np.log(2.0 * np.pi) + self._logdet) - 0.5 * d2

    def covariance_eps(self):
        """Cov(eps_t) = R (Gaussian: scale IS covariance)."""
        return self.R.copy()

    def covariance_y(self, P_z=None):
        """Cov(y_t). P_z=None -> fixed z (returns R). Else H P_z H^T + R.

        Assumes noise independent of z; cross terms are NOT modelled here.
        """
        if P_z is None:
            return self.R.copy()
        P = np.asarray(P_z, dtype=float)
        if P.shape != (self.d_latent, self.d_latent):
            raise ValueError("P_z shape mismatch")
        P = check_psd(P)                    # B5: symmetry / finiteness / PSD
        return self.H @ P @ self.H.T + self.R

    def describe(self):
        return {"model": "GaussianObservation", "d_obs": self.d_obs,
                "d_latent": self.d_latent, "H": self.H.tolist(), "R": self.R.tolist()}
