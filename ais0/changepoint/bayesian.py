"""Limited Bayesian online change-point comparator (NOT a full framework).

Normal-Normal conjugate BOCPD with a constant geometric hazard. Observations
are iid N(segment_mean, obs_var) with a N(prior_mean, prior_var) prior on each
segment's mean. The posterior over run length yields P(change at current step).

The prior and hazard are ASSUMPTIONS, not objective evidence: the posterior
change probability depends on them. This comparator exists to contrast
posterior-probability decisions with CUSUM/GLR likelihood-ratio decisions.
"""
from __future__ import annotations

from typing import List

import numpy as np

__all__ = ["BayesianOnlineChangePoint"]


class BayesianOnlineChangePoint:
    def __init__(self, obs_var, prior_mean, prior_var, hazard):
        for v in (obs_var, prior_var):
            if not np.isfinite(v) or v <= 0.0:
                raise ValueError("obs_var and prior_var must be finite and > 0")
        if not np.isfinite(prior_mean):
            raise ValueError("prior_mean must be finite")
        if not (0.0 < float(hazard) < 1.0):
            raise ValueError("hazard must be in (0, 1)")
        self.obs_var = float(obs_var)
        self.m0 = float(prior_mean)
        self.v0 = float(prior_var)
        self.H = float(hazard)
        self.reset()

    def reset(self):
        self.n = np.array([0])          # observation count per run length
        self.s = np.array([0.0])        # sum per run length
        self.log_pi = np.array([0.0])   # log run-length distribution
        self.cp_prob: List[float] = []

    def update(self, y) -> float:
        """Incorporate one observation; return P(changepoint at this step)."""
        y = float(y)
        nv = self.n.astype(float)
        post_var = 1.0 / (1.0 / self.v0 + nv / self.obs_var)
        post_mean = post_var * (self.m0 / self.v0 + self.s / self.obs_var)
        pred_var = post_var + self.obs_var
        lpred = -0.5 * np.log(2.0 * np.pi * pred_var) - 0.5 * (y - post_mean) ** 2 / pred_var
        log_growth = self.log_pi + np.log(1.0 - self.H) + lpred
        log_cp = np.logaddexp.reduce(self.log_pi + np.log(self.H) + lpred)
        new_log_pi = np.concatenate([[log_cp], log_growth])
        new_log_pi -= np.logaddexp.reduce(new_log_pi)
        self.log_pi = new_log_pi
        self.n = np.concatenate([[0], self.n + 1])
        self.s = np.concatenate([[0.0], self.s + y])
        cp = float(np.exp(new_log_pi[0]))
        self.cp_prob.append(cp)
        return cp

    def first_alarm(self, threshold: float = 0.5):
        """First time the changepoint probability exceeds threshold, or None."""
        for t, p in enumerate(self.cp_prob):
            if p > threshold:
                return t
        return None
