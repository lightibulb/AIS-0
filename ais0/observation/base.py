"""Observation-model interface.

TEMPORAL CONTRACT (C5): every model here treats timesteps as CONDITIONALLY
INDEPENDENT given the latents (and given q for heteroscedastic models).
``log_likelihood`` is a plain sum of per-timestep terms and is valid ONLY under
that assumption. There is no AR / temporal-correlation structure in P1.2;
that arrives in P1.3.
"""
import numpy as np


class ObservationModel:
    """y_t = h(z_t) + noise_t.

    ``row_local`` is False when a model depends on row POSITION (heteroscedastic
    q_t). Such models must be evaluated on the full row set so that q stays
    aligned; row-local models may be safely subset (C2).
    """

    row_local = True
    d_obs = None
    d_latent = None

    def predict_mean(self, latent_stack):
        raise NotImplementedError

    def sample(self, latent_stack, rng):
        raise NotImplementedError

    def log_prob(self, y, latent_stack):
        raise NotImplementedError

    def covariance_eps(self):
        """Cov(eps_t). For Student-t this is nu/(nu-2) * SCALE, not the scale."""
        raise NotImplementedError

    def covariance_y(self, P_z=None):
        """Cov(y_t). P_z=None means z_t fixed; otherwise z_t ~ N(mu, P_z)."""
        raise NotImplementedError

    def describe(self):
        """JSON-safe parameter dict, used for provenance fingerprints (C4)."""
        raise NotImplementedError

    def log_likelihood(self, y, latent_stack, row_mask=None):
        """Sum of per-timestep log_prob under CONDITIONAL INDEPENDENCE across t.

        row_mask must be a genuine boolean (T,) array. Rows that are not fully
        observed must be excluded here (P1.6 will handle partial masks). An
        empty selection is an error, not a likelihood of 0.0.
        """
        y = np.asarray(y, dtype=float)
        z = np.asarray(latent_stack, dtype=float)
        if y.ndim != 2 or z.ndim != 2 or y.shape[0] != z.shape[0]:
            raise ValueError("y and latent_stack must be 2-D with matching row counts")
        if row_mask is None:
            lp = self.log_prob(y, z)
            if not np.all(np.isfinite(lp)):
                raise ValueError(
                    "non-finite log_prob; exclude invalid rows via row_mask "
                    "(see ais0.observation.fully_observed)")
            return float(np.sum(lp))
        mask = np.asarray(row_mask)
        if mask.dtype != np.bool_:
            raise ValueError("row_mask must have boolean dtype, got {}".format(mask.dtype))
        if mask.shape != (y.shape[0],):
            raise ValueError(
                "row_mask shape {} incompatible with {} rows".format(mask.shape, y.shape[0]))
        if not mask.any():
            raise ValueError("row_mask selects no rows; likelihood is undefined")
        if self.row_local:
            lp = self.log_prob(y[mask], z[mask])   # masked rows never evaluated
        else:
            lp = self.log_prob(y, z)[mask]         # keep q alignment
        if not np.all(np.isfinite(lp)):
            raise ValueError("non-finite log_prob on selected rows")
        return float(np.sum(lp))
