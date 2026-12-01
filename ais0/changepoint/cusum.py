"""One- and two-sided CUSUM on a log-likelihood-ratio increment.

G_t^+ = max(0, G_{t-1}^+ + ell_t);  alarm up   when G_t^+ > h.
G_t^- = max(0, G_{t-1}^- - ell_t);  alarm down when G_t^- > h (two_sided).

ell_t should be built for a POSITIVE reference shift (mu1 > mu0); G^+ then
catches positive shifts and G^- catches negative ones. A conventional CUSUM
with a chosen reference value is a likelihood-ratio CUSUM only when ell_t is a
genuine log-likelihood ratio; score-based variants are heuristics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .predictive import gaussian_mean_shift_increment

__all__ = ["CUSUM", "run_cusum_mean_shift"]


@dataclass
class CUSUM:
    """Online CUSUM accumulator. Causal; ``alarms`` indices are 0-BASED."""
    threshold: float
    two_sided: bool = True
    reset_on_alarm: bool = True
    g_pos: float = 0.0
    g_neg: float = 0.0
    n: int = 0
    alarms: List[Tuple[int, str]] = field(default_factory=list)

    def __post_init__(self):
        if not np.isfinite(self.threshold) or self.threshold <= 0.0:
            raise ValueError("threshold must be finite and > 0")

    def reset(self):
        self.g_pos = 0.0
        self.g_neg = 0.0
        self.n = 0
        self.alarms = []

    def update(self, ell: float, ell_down: Optional[float] = None) -> Tuple[bool, bool]:
        """Advance one step. Returns (alarm_up, alarm_down).

        ell drives G^+; ell_down drives G^-. When ell_down is None it defaults
        to -ell, which is valid only for CENTRED scores. For genuine
        log-likelihood-ratio increments built for a positive reference shift,
        the caller must pass the slack-corrected down increment
        (-ell - (mu1-mu0)^2/var): without that slack term G^- has positive
        drift under H0 and alarms spuriously.
        """
        ell = float(ell)
        ell_dn = -ell if ell_down is None else float(ell_down)
        if not np.isfinite(ell) or not np.isfinite(ell_dn):
            raise ValueError("non-finite increment")
        self.n += 1
        self.g_pos = max(0.0, self.g_pos + ell)
        up = self.g_pos > self.threshold
        down = False
        if self.two_sided:
            self.g_neg = max(0.0, self.g_neg + ell_dn)
            down = self.g_neg > self.threshold
        if up:
            self.alarms.append((self.n - 1, "up"))
        if down:
            self.alarms.append((self.n - 1, "down"))
        if (up or down) and self.reset_on_alarm:
            self.g_pos = 0.0
            self.g_neg = 0.0
        return up, down


def run_cusum_mean_shift(y, mask, mu0, mu1, var, threshold, two_sided=True):
    """Run a known-variance Gaussian mean-shift CUSUM causally over a stream.

    Returns (cusum, trajectory_gpos, trajectory_gneg, first_alarm) where
    first_alarm is the 0-based time of the first alarm or None.
    """
    y = np.asarray(y, dtype=float).ravel()
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.shape != y.shape:
        raise ValueError("mask must be boolean with y's shape")
    cus = CUSUM(threshold=threshold, two_sided=two_sided, reset_on_alarm=False)
    gp = np.zeros(y.size)
    gn = np.zeros(y.size)
    first: Optional[int] = None
    slack = (mu1 - mu0) ** 2 / var
    for t in range(y.size):
        if not m[t]:
            up, down = cus.update(0.0, 0.0)
        else:
            ell = gaussian_mean_shift_increment(y[t], mu0, mu1, var)
            up, down = cus.update(ell, -ell - slack)
        gp[t] = cus.g_pos
        gn[t] = cus.g_neg
        if (up or down) and first is None:
            first = t
    return cus, gp, gn, first
