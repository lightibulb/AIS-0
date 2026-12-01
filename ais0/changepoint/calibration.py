"""Threshold selection. Simple-hypothesis SPRT boundaries are analytic but rely
on iid simple hypotheses; CUSUM/GLR thresholds must be calibrated by Monte Carlo
on data SEPARATE from the final evaluation set. Never choose a threshold on the
evaluation data or for visual appeal.
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

__all__ = ["spirt_boundaries", "calibrate_max_stat_threshold"]


def spirt_boundaries(alpha: float, beta: float) -> Tuple[float, float]:
    """Wald SPRT log boundaries (upper, lower) for target Type I/II errors.

    Valid under: two SIMPLE hypotheses, iid observations, and stopping exactly
    at the boundaries. NOT valid for GLR searches, repeated change-point
    scanning, heuristic scores, or misspecified models.
    """
    for p in (alpha, beta):
        if not (0.0 < float(p) < 1.0):
            raise ValueError("alpha and beta must be in (0, 1)")
    upper = float(np.log((1.0 - beta) / alpha))
    lower = float(np.log(beta / (1.0 - alpha)))
    return upper, lower


def calibrate_max_stat_threshold(sim_max_stat: Callable[[np.random.Generator], float],
                                 n_sims: int, target_fa: float, seed: int) -> Tuple[float, List[float]]:
    """Monte-Carlo threshold so P(max statistic > h | null) ~= target_fa.

    sim_max_stat(rng) runs ONE null simulation and returns the max statistic over
    the monitoring horizon. Returns (threshold, maxima). Uses its own seed stream;
    the caller must use a DISJOINT seed range for evaluation.
    """
    if int(n_sims) <= 0:
        raise ValueError("n_sims must be positive")
    if not (0.0 < float(target_fa) < 1.0):
        raise ValueError("target_fa must be in (0, 1)")
    maxima = [sim_max_stat(np.random.default_rng(seed + i)) for i in range(int(n_sims))]
    thr = float(np.quantile(maxima, 1.0 - float(target_fa)))
    return thr, maxima
