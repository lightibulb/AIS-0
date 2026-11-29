"""P1.3 <-> P1.2 bridge: linear Gaussian observation with AR(1) noise.

y_t = H z_t + n_t where n_t is a stationary AR(1) process.

DIFFERS FROM P1.2 GaussianObservation:
  * log_prob returns a JOINT scalar, not a per-row array.
    Temporal correlation makes rows dependent; per-row log_prob would be
    meaningless.
  * log_likelihood does NOT decompose as sum_t log_prob_t.
  * row_mask is NOT supported. Dropping rows from a correlated sequence
    changes the process; proper missing-data handling requires Kalman
    filtering (a Kalman filter remains deferred; P1.4 marginalises exactly via dense covariance for hierarchical session means).

Does not modify any P1.1 or P1.2 class. latent_stack remains oracle-only.
"""
import numpy as np

from ais0.observation._numerics import locked_copy

from .multivariate import MultivariateAR1
from .scalar import ScalarAR1


class AR1GaussianObservation:
    """y_t = H z_t + n_t, n_t stationary AR(1). Linear h only."""

    def __init__(self, H, noise):
        H = locked_copy(H, "H", ndim=2)
        if H.shape[0] == 0 or H.shape[1] == 0:
            raise ValueError("H must be non-empty")
        self.H = H
        self.d_obs = H.shape[0]
        self.d_latent = H.shape[1]
        if isinstance(noise, ScalarAR1):
            A = noise.phi * np.eye(self.d_obs)
            Q = noise.innovation_variance * np.eye(self.d_obs)
            self._noise = MultivariateAR1(A, Q)
            self._scalar_noise = noise
        elif isinstance(noise, MultivariateAR1):
            if noise.d != self.d_obs:
                raise ValueError(
                    "noise dim {} incompatible with H rows {}".format(noise.d, self.d_obs))
            self._noise = noise
            self._scalar_noise = None
        else:
            raise TypeError(
                "noise must be ScalarAR1 or MultivariateAR1, got {}".format(
                    type(noise).__name__))

    @property
    def noise(self):
        return self._noise

    @property
    def stationary_covariance(self):
        return self._noise.P.copy()

    @property
    def innovation_covariance(self):
        return self._noise.Q.copy()

    def predict_mean(self, latent_stack):
        z = np.asarray(latent_stack, dtype=float)
        if z.ndim != 2 or z.shape[1] != self.d_latent:
            raise ValueError("latent_stack must be (T, {})".format(self.d_latent))
        return z @ self.H.T

    def sample(self, latent_stack, rng, init="stationary"):
        mean = self.predict_mean(latent_stack)
        T = mean.shape[0]
        return mean + self._noise.sample(T, rng, init=init)

    def residuals(self, y, latent_stack):
        """Recovered noise n_t = y_t - (H z_t)_t. Shape (T, d_obs)."""
        return np.asarray(y, dtype=float) - self.predict_mean(latent_stack)

    def log_prob(self, y, latent_stack):
        """JOINT log-density of the residual AR(1) process (scalar)."""
        resid = self.residuals(y, latent_stack)
        if resid.shape[0] == 0:
            raise ValueError("y must have at least one row")
        return self._noise.log_likelihood(resid)

    def log_likelihood(self, y, latent_stack):
        y = np.asarray(y, dtype=float)
        z = np.asarray(latent_stack, dtype=float)
        if y.ndim != 2 or z.ndim != 2 or y.shape[0] != z.shape[0]:
            raise ValueError("y and latent_stack must be 2-D with matching rows")
        if not np.all(np.isfinite(y)):
            raise ValueError(
                "non-finite values in y; AR(1) missing-data handling is "
                "not implemented here (P1.4 provides exact dense marginalisation for hierarchical sessions)")
        return self.log_prob(y, z)

    def describe(self):
        return {"model": "AR1GaussianObservation",
                "d_obs": self.d_obs, "d_latent": self.d_latent,
                "H": self.H.tolist(), "noise": self._noise.describe()}
