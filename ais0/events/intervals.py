"""Event-interval representation and matching (P1.8).

Half-open convention throughout: an event E = [on, off) is ACTIVE for
on <= t < off. Onset is INCLUDED, offset EXCLUDED -- identical to the P1.1
ground-truth record convention, so estimated and true intervals compare
directly. Zero/negative duration is rejected, never silently coerced.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np

__all__ = ["EventInterval", "overlap", "iou", "match_events", "intervals_to_mask",
           "times_to_index_intervals"]


@dataclass(frozen=True)
class EventInterval:
    onset: float
    offset: float
    label: Optional[str] = None

    def __post_init__(self):
        if not (np.isfinite(self.onset) and np.isfinite(self.offset)):
            raise ValueError("onset and offset must be finite")
        if self.offset <= self.onset:
            raise ValueError(
                f"event must have positive duration; got [{self.onset}, {self.offset})")

    @property
    def duration(self) -> float:
        return self.offset - self.onset


def overlap(a_on, a_off, b_on, b_off) -> float:
    """Length of the intersection of two half-open intervals (>= 0)."""
    return float(max(0.0, min(a_off, b_off) - max(a_on, b_on)))


def iou(a_on, a_off, b_on, b_off) -> float:
    """Intersection-over-union of two half-open intervals."""
    inter = overlap(a_on, a_off, b_on, b_off)
    union = (a_off - a_on) + (b_off - b_on) - inter
    return float(inter / union) if union > 0 else 0.0


def match_events(true_ivs: Sequence[Tuple[float, float]],
                 pred_ivs: Sequence[Tuple[float, float]],
                 iou_threshold: float = 0.3):
    """Greedy maximum-IoU one-to-one matching.

    Returns (matches, unmatched_true, unmatched_pred) where matches is a list of
    (true_idx, pred_idx, iou). Each true and each predicted interval is used at
    most once, so one prediction can never be counted against several truths.
    """
    if not (0.0 < float(iou_threshold) <= 1.0):
        raise ValueError("iou_threshold must be in (0, 1]")
    pairs = []
    for i, (a, b) in enumerate(true_ivs):
        for j, (c, d) in enumerate(pred_ivs):
            v = iou(a, b, c, d)
            if v >= iou_threshold:
                pairs.append((v, i, j))
    pairs.sort(key=lambda x: -x[0])
    used_t, used_p, matches = set(), set(), []
    for v, i, j in pairs:
        if i in used_t or j in used_p:
            continue
        used_t.add(i)
        used_p.add(j)
        matches.append((i, j, v))
    unmatched_true = [i for i in range(len(true_ivs)) if i not in used_t]
    unmatched_pred = [j for j in range(len(pred_ivs)) if j not in used_p]
    return matches, unmatched_true, unmatched_pred


def intervals_to_mask(intervals: Sequence[Tuple[float, float]], T: int) -> np.ndarray:
    """Boolean frame-level activity mask over indices [0, T)."""
    T = int(T)
    mask = np.zeros(T, dtype=bool)
    for on, off in intervals:
        i0 = int(np.clip(round(on), 0, T))
        i1 = int(np.clip(round(off), 0, T))
        mask[i0:i1] = True
    return mask


def times_to_index_intervals(intervals, times):
    """Map half-open TIME intervals onto sample indices of a (possibly irregular)
    grid: i0 = first index with times[i] >= on, i1 = first index with times[i]
    >= off. Keeps evaluation in ONE domain while the detector runs on elapsed
    time (F3). Sub-gap intervals map to zero length and are dropped, never
    silently coerced.
    """
    t = np.asarray(times, dtype=float).ravel()
    if t.size == 0 or not np.all(np.isfinite(t)) or np.any(np.diff(t) < 0):
        raise ValueError("times must be non-empty, finite and non-decreasing")
    out = []
    for on, off in intervals:
        i0 = int(np.searchsorted(t, float(on), side="left"))
        i1 = int(np.searchsorted(t, float(off), side="left"))
        if i1 > i0:
            out.append((i0, i1))
    return out
