"""Detection-performance metrics. False-alarm probability, ARL0, detection
probability and delay are DISTINCT quantities and are never conflated."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from typing import List, Optional

import numpy as np

__all__ = ["wilson_ci", "DetectionSummary", "summarize_detections"]


def wilson_ci(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


@dataclass
class DetectionSummary:
    n_sims: int = 0
    n_null: int = 0
    n_change: int = 0
    n_false_alarm: int = 0
    n_prechange_false_alarm: int = 0
    n_detect: int = 0
    n_missed: int = 0
    fa_prob: float = 0.0
    fa_ci: tuple = (0.0, 0.0)
    detect_prob: float = 0.0
    detect_ci: tuple = (0.0, 0.0)
    mean_delay: Optional[float] = None
    median_delay: Optional[float] = None
    arl0: Optional[float] = None
    delays: List[float] = field(default_factory=list)


def summarize_detections(first_alarms, change_times, horizon) -> DetectionSummary:
    """first_alarms[i] = first alarm time (0-based) or None.
    change_times[i] = true change time, or None for a pure-null sequence.
    horizon = end of the monitoring window (exclusive)."""
    out = DetectionSummary()
    out.n_sims = len(first_alarms)
    null_alarms = []
    delays = []
    for fa, tau in zip(first_alarms, change_times):
        if fa is not None and fa >= horizon:
            fa = None
        if tau is None:
            out.n_null += 1
            if fa is not None:
                out.n_false_alarm += 1
                null_alarms.append(fa)
        else:
            out.n_change += 1
            if fa is None:
                out.n_missed += 1
            elif fa < tau:
                out.n_prechange_false_alarm += 1
                out.n_missed += 1
            else:
                out.n_detect += 1
                delays.append(float(fa - tau))
    out.delays = delays
    if out.n_null:
        out.fa_prob = out.n_false_alarm / out.n_null
        out.fa_ci = wilson_ci(out.n_false_alarm, out.n_null)
        out.arl0 = float(np.mean(null_alarms)) if null_alarms else None
    if out.n_change:
        out.detect_prob = out.n_detect / out.n_change
        out.detect_ci = wilson_ci(out.n_detect, out.n_change)
        if delays:
            out.mean_delay = float(np.mean(delays))
            out.median_delay = float(np.median(delays))
    return out
