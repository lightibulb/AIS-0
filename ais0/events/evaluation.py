"""Event-segmentation evaluation metrics (P1.8).

Distinct quantities are never conflated: candidates vs confirmed events,
event-level vs frame-level scores, signed vs absolute boundary errors.

Audit F2: ``fragmentation`` counts predictions touching each true event
(splits); ``merge`` counts EXCESS true events covered by one prediction
(sum max(0, k-1)). These are different functionals -- the original code made
both the same overlap-edge count, so merging was unobservable.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .intervals import match_events

__all__ = ["evaluate_segmentation", "candidate_vs_confirmed"]


def _overlaps(a, b, c, d) -> bool:
    return max(0.0, min(b, d) - max(a, c)) > 0


def evaluate_segmentation(true_ivs: Sequence[Tuple[float, float]],
                          pred_ivs: Sequence[Tuple[float, float]],
                          T: int, iou_threshold: float = 0.3) -> Dict[str, float]:
    """Frame/event metrics plus the two distinct structural counts."""
    true_ivs = [tuple(x) for x in true_ivs]
    pred_ivs = [tuple(x) for x in pred_ivs]
    matches, unmatched_true, unmatched_pred = match_events(
        true_ivs, pred_ivs, iou_threshold=iou_threshold)
    tp = len(matches)
    fn = len(unmatched_true)
    fp = len(unmatched_pred)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    onset_signed: List[float] = []
    offset_signed: List[float] = []
    for m in matches:  # each match is (true_idx, pred_idx, iou)
        ti, pi = m[0], m[1]
        onset_signed.append(pred_ivs[pi][0] - true_ivs[ti][0])
        offset_signed.append(pred_ivs[pi][1] - true_ivs[ti][1])
    mean_onset_err = float(np.mean(onset_signed)) if onset_signed else float("nan")
    mean_offset_err = float(np.mean(offset_signed)) if offset_signed else float("nan")
    mae_onset = float(np.mean(np.abs(onset_signed))) if onset_signed else float("nan")
    mae_offset = float(np.mean(np.abs(offset_signed))) if offset_signed else float("nan")

    frag = 0
    for (a, b) in true_ivs:
        frag += sum(1 for (c, d) in pred_ivs if _overlaps(a, b, c, d))
    merge = 0
    for (c, d) in pred_ivs:
        k = sum(1 for (a, b) in true_ivs if _overlaps(a, b, c, d))
        merge += max(0, k - 1)

    return {
        "precision": precision, "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "fn": fn,
        "mean_onset_err": mean_onset_err, "mean_offset_err": mean_offset_err,
        "mae_onset": mae_onset, "mae_offset": mae_offset,
        "fragmentation": frag, "merge": merge,
        "n_true": len(true_ivs), "n_pred": len(pred_ivs),
    }


def candidate_vs_confirmed(candidate_onsets: Sequence[float],
                           confirmed_events: Sequence[Tuple[float, float]],
                           true_ivs: Sequence[Tuple[float, float]],
                           tolerance: float) -> Dict[str, float]:
    """Separate candidate alarms from confirmed events (never conflated)."""
    n_cand = len(candidate_onsets)
    n_conf = len(confirmed_events)
    cand_near_true = 0
    for c in candidate_onsets:
        if any(abs(c - a) <= tolerance for (a, _) in true_ivs):
            cand_near_true += 1
    return {
        "n_candidates": n_cand,
        "n_confirmed": n_conf,
        "candidates_near_true": cand_near_true,
        "false_candidates": n_cand - cand_near_true,
    }
