"""Event-segmentation evaluation metrics (P1.8).

Distinct quantities are never conflated: candidates vs confirmed events,
event-level vs frame-level scores, signed vs absolute boundary errors.
"""
from __future__ import annotations
from typing import Dict, List, Sequence, Tuple
import numpy as np
from .intervals import intervals_to_mask, match_events

__all__ = ["evaluate_segmentation", "candidate_vs_confirmed"]


def evaluate_segmentation(true_ivs: Sequence[Tuple[float, float]],
                          pred_ivs: Sequence[Tuple[float, float]],
                          T: int, iou_threshold: float = 0.3) -> Dict[str, float]:
    matches, unmatched_t, unmatched_p = match_events(true_ivs, pred_ivs, iou_threshold)
    tp = len(matches)
    fp = len(pred_ivs) - tp
    fn = len(true_ivs) - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    tm = intervals_to_mask(true_ivs, T)
    pm = intervals_to_mask(pred_ivs, T)
    ftp = int(np.sum(tm & pm))
    ffp = int(np.sum(~tm & pm))
    ffn = int(np.sum(tm & ~pm))
    fp_prec = ftp / (ftp + ffp) if (ftp + ffp) else 0.0
    fp_rec = ftp / (ftp + ffn) if (ftp + ffn) else 0.0
    fp_f1 = 2 * fp_prec * fp_rec / (fp_prec + fp_rec) if (fp_prec + fp_rec) else 0.0

    onset_errs: List[float] = []
    offset_errs: List[float] = []
    ious: List[float] = []
    for i, j, v in matches:
        onset_errs.append(float(pred_ivs[j][0] - true_ivs[i][0]))
        offset_errs.append(float(pred_ivs[j][1] - true_ivs[i][1]))
        ious.append(v)

    # fragmentation: predicted intervals touching each true interval
    # fragmentation: predicted intervals touching each true event (splits).
    # merge: EXCESS true events covered by one prediction (F2). A pred spanning
    # k truths contributes k-1; disjoint preds contribute 0. These are DIFFERENT
    # functionals (both were previously the same overlap-edge count).
    # fragmentation: predicted intervals touching each true event (splits).
    # merge: EXCESS true events covered by one prediction (F2). A pred spanning
    # k truths contributes k-1; disjoint preds contribute 0. These are DIFFERENT
    # functionals (both were previously the same overlap-edge count).
    frag = 0
    for (a, b) in true_ivs:
        frag += sum(1 for (c, d) in pred_ivs
                    if max(0.0, min(b, d) - max(a, c)) > 0)
    merge = 0
    for (c, d) in pred_ivs:
        k = sum(1 for (a, b) in true_ivs
                if max(0.0, min(b, d) - max(a, c)) > 0)
        merge += max(0, k - 1)
        merge += max(0, k - 1)

    return {
        "n_true": len(true_ivs), "n_pred": len(pred_ivs),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "frame_precision": fp_prec, "frame_recall": fp_rec, "frame_f1": fp_f1,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "mean_onset_err": float(np.mean(onset_errs)) if onset_errs else float("nan"),
        "mae_onset": float(np.mean(np.abs(onset_errs))) if onset_errs else float("nan"),
        "mean_offset_err": float(np.mean(offset_errs)) if offset_errs else float("nan"),
        "mae_offset": float(np.mean(np.abs(offset_errs))) if offset_errs else float("nan"),
        "fragmentation": frag, "merge": merge,
    }


def candidate_vs_confirmed(candidate_onsets, confirmed_events, true_ivs,
                           tolerance) -> Dict[str, float]:
    """Separate candidate alarms from confirmed events (never conflated)."""
    n_cand = len(candidate_onsets)
    n_conf = len(confirmed_events)
    cand_near_true = 0
    for c in candidate_onsets:
        if any(abs(c - a) <= tolerance for (a, _) in true_ivs):
            cand_near_true += 1
    return {"n_candidates": n_cand, "n_confirmed": n_conf,
            "candidates_near_true": cand_near_true,
            "false_candidates": n_cand - cand_near_true}
