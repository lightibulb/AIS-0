"""Threshold selection. Simple-hypothesis SPRT boundaries are analytic but rely
on iid simple hypotheses; CUSUM/GLR thresholds must be calibrated by Monte Carlo
on data SEPARATE from the final evaluation set.

Audit L: the canonical name is ``sprt_boundaries`` (Sequential Probability Ratio
Test). ``spirt_boundaries`` is kept as a deprecated alias for compatibility.
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

__all__ = ["sprt_boundaries", "spirt_boundaries", "calibrate_max_stat_threshold"]


def sprt_boundaries(alpha: float, beta: float) -> Tuple[float, float]:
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


spirt_boundaries = sprt_boundaries  # deprecated misspelling, kept for compatibility


def calibrate_max_stat_threshold(sim_max_stat: Callable[[np.random.Generator], float],
                                 n_sims: int, target_fa: float, seed: int) -> Tuple[float, List[float]]:
    """Monte-Carlo threshold so P(max statistic > h | null) ~= target_fa.

    sim_max_stat(rng) runs ONE null simulation and returns the max statistic over
    the monitoring horizon. Returns (threshold, maxima). The caller MUST use a
    seed range DISJOINT from evaluation; run_p17_experiments reserves a dedicated
    calibration base and a test pins the separation.
    """
    if int(n_sims) <= 0:
        raise ValueError("n_sims must be positive")
    if not (0.0 < float(target_fa) < 1.0):
        raise ValueError("target_fa must be in (0, 1)")
    maxima = [sim_max_stat(np.random.default_rng(seed + i)) for i in range(int(n_sims))]
    thr = float(np.quantile(maxima, 1.0 - float(target_fa)))
    return thr, maxima
