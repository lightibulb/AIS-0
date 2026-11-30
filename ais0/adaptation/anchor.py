"""Anchor + fast tracker + probationary candidate baseline (kept distinct).

Anchor: conservative reference (slow), prevents gradual adaptation from erasing
persistent deviations before investigation. Fast tracker: follows ordinary
variation, gated. Candidate: separate probationary mean; promotion is an
external bounded mean shift, NOT a Bayesian update.

Candidate significance is measured against the FROZEN anchor-at-creation
(anchor0): the live anchor may itself drift during probation, and comparing
against it would let the evidence "dissipate" precisely because the anchor
absorbed the shift. The anchor should additionally be conservatively gated.

Statistical limits: no finite probation guarantees correct classification.
Events longer than probation can false-promote; weak/brief shifts are missed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from ._numerics import correlation_matrix, locked_copy
from .trackers import BaselineTracker

__all__ = ["CandidateEvent", "CandidateManager", "AnchorTracker"]


@dataclass(frozen=True)
class CandidateEvent:
    kind: str                 # "created" | "promoted" | "rejected"
    t: float
    t_created: float
    mean: Optional[np.ndarray]
    n_obs: int
    n_eff: float
    elapsed: float
    reason: str


class CandidateManager:
    def __init__(self, *, trigger_z=3.0, probation_time=50.0, min_effective_info=15.0,
                 persistence_fraction=0.8, max_probation_time=200.0,
                 correlation_phi=0.0, nominal_dt=1.0):
        self.trigger_z = float(trigger_z)
        self.probation_time = float(probation_time)
        self.min_effective_info = float(min_effective_info)
        self.persistence_fraction = float(persistence_fraction)
        self.max_probation_time = float(max_probation_time)
        self.phi = float(correlation_phi)
        self.nominal_dt = float(nominal_dt)
        if min(self.trigger_z, self.probation_time, self.min_effective_info,
               self.max_probation_time, self.nominal_dt) <= 0.0:
            raise ValueError("trigger/probation/info/max_probation/nominal_dt must be > 0")
        if not 0.0 < self.persistence_fraction <= 1.0:
            raise ValueError("persistence_fraction must be in (0,1]")
        if self.max_probation_time < self.probation_time:
            raise ValueError("max_probation_time must be >= probation_time")
        if abs(self.phi) >= 1.0:
            raise ValueError("|correlation_phi| < 1 required")
        self.history: List[CandidateEvent] = []
        self._active: Optional[Dict[str, Any]] = None

    def candidate_mean(self) -> Optional[np.ndarray]:
        if self._active is None:
            return None
        return self._mean_locked()

    def _mean_locked(self):
        a = self._active
        cnt = a["cnt"]
        mean = np.where(cnt > 0, a["sum"] / np.maximum(cnt, 1), a["anchor0"])
        return locked_copy(mean, "candidate_mean")

    def reset(self):
        self._active = None

    def observe(self, t, x, anchor_mean, anchor_cov, measurement_cov,
                valid_mask=None) -> Optional[CandidateEvent]:
        x = np.asarray(x, dtype=float).ravel()
        a_mean = np.asarray(anchor_mean, dtype=float).ravel()
        d = x.size
        m = np.ones(d, dtype=bool) if valid_mask is None else \
            np.asarray(valid_mask, dtype=bool).ravel()
        eff = m & np.isfinite(x)
        if not np.any(eff):
            return None
        R = np.asarray(measurement_cov, dtype=float)
        P = np.zeros((d, d)) if anchor_cov is None else np.asarray(anchor_cov, dtype=float)
        s = np.sqrt(np.diag(P) + np.diag(R))
        z = np.where(eff, (x - a_mean) / s, 0.0)
        t = float(t)
        if self._active is None:
            if float(np.max(np.abs(z))) < self.trigger_z:
                return None
            jstar = int(np.argmax(np.abs(z)))
            self._active = {
                "t0": t, "anchor0": a_mean.copy(), "jstar": jstar,
                "sign0": 1.0 if z[jstar] >= 0 else -1.0,
                "sum": np.where(eff, x, 0.0), "cnt": eff.astype(float),
                "n": 1, "same": 1, "scored": 1, "scored_times": [t],
            }
            ev = CandidateEvent("created", t, t, self._mean_locked(), 1, 1.0, 0.0,
                                "trigger_exceeded")
            self.history.append(ev)
            return ev
        a = self._active
        a["sum"] += np.where(eff, x, 0.0)
        a["cnt"] += eff.astype(float)
        a["n"] += 1
        j = a["jstar"]
        if eff[j]:
            a["scored"] += 1
            a["scored_times"].append(t)
            if (1.0 if (x[j] - a["anchor0"][j]) >= 0 else -1.0) == a["sign0"]:
                a["same"] += 1
        elapsed = t - a["t0"]
        # For an arithmetic mean, n_eff = n^2 / sum(C), using only informative
        # timestamps. correlation_matrix handles irregular positive-phi OU gaps.
        scored_times = np.asarray(a["scored_times"], dtype=float)
        corr = correlation_matrix(scored_times, self.phi, self.nominal_dt)
        n_eff = float(scored_times.size ** 2 / np.sum(corr))
        cand = self._mean_locked()
        frac = a["same"] / a["scored"] if a["scored"] else 0.0
        # Significance vs the FROZEN reference at detection time (see module doc).
        z_cand = float(np.max(np.abs(cand - a["anchor0"]) / s))
        if (elapsed >= self.probation_time and n_eff >= self.min_effective_info
                and frac >= self.persistence_fraction and z_cand >= self.trigger_z):
            ev = CandidateEvent("promoted", t, a["t0"], cand, a["n"], n_eff, elapsed,
                                "probation_satisfied")
            self.history.append(ev)
            self._active = None
            return ev
        if elapsed >= self.max_probation_time:
            reason = "shift_dissipated" if z_cand < self.trigger_z else "max_probation_expired"
            ev = CandidateEvent("rejected", t, a["t0"], cand, a["n"], n_eff, elapsed, reason)
            self.history.append(ev)
            self._active = None
            return ev
        return None


class AnchorTracker:
    """Composition of a slow anchor, a fast tracker and an optional candidate
    manager. The three representations are never merged."""

    def __init__(self, anchor: BaselineTracker, fast: BaselineTracker, *,
                 gate_anchor=None, gate_fast=None, candidate_manager=None,
                 max_promotion_step=None):
        if anchor is fast:
            raise ValueError("anchor and fast tracker must be distinct objects")
        self.anchor = anchor
        self.fast = fast
        self.gate_anchor = gate_anchor
        self.gate_fast = gate_fast
        self.manager = candidate_manager
        self.max_promotion_step = None if max_promotion_step is None else float(max_promotion_step)
        if self.max_promotion_step is not None and self.max_promotion_step <= 0.0:
            raise ValueError("max_promotion_step must be > 0")
        self.promotions: List[Dict[str, Any]] = []

    def _gate_weight(self, gate, tracker, x, t, R, eff):
        if gate is None:
            return 1.0
        m_pred, P_pred = tracker.prediction_at(t)
        S = R if P_pred is None else P_pred + R
        r = np.where(eff, x - m_pred, 0.0)
        return float(gate.weight(r, S, R))

    def update(self, x, t, *, measurement_cov=None, valid_mask=None) -> Dict[str, Any]:
        x = np.asarray(x, dtype=float).ravel()
        d = x.size
        R = np.eye(d) if measurement_cov is None else np.asarray(measurement_cov, dtype=float)
        m = np.ones(d, dtype=bool) if valid_mask is None else \
            np.asarray(valid_mask, dtype=bool).ravel()
        eff = m & np.isfinite(x)
        t = float(t)
        a_pred, a_cov = self.anchor.prediction_at(t)
        g_fast = self._gate_weight(self.gate_fast, self.fast, x, t, R, eff)
        g_anchor = self._gate_weight(self.gate_anchor, self.anchor, x, t, R, eff)
        fast_res = self.fast.update(x, t, measurement_cov=R, valid_mask=m, gate_weight=g_fast)
        anchor_res = self.anchor.update(x, t, measurement_cov=R, valid_mask=m,
                                        gate_weight=g_anchor)
        event = None
        if self.manager is not None:
            event = self.manager.observe(t, x, a_pred, a_cov, R, m)
            if event is not None and event.kind == "promoted":
                delta = event.mean - self.anchor.posterior_mean()
                norm = float(np.linalg.norm(delta))
                capped = False
                if self.max_promotion_step is not None and norm > self.max_promotion_step:
                    delta *= self.max_promotion_step / norm
                    capped = True
                self.anchor.apply_shift(delta)
                self.promotions.append({"t": t, "delta_norm": float(np.linalg.norm(delta)),
                                        "capped": capped})
        return {"t": t, "anchor_mean": self.anchor.posterior_mean(),
                "fast_mean": self.fast.posterior_mean(),
                "divergence": float(np.linalg.norm(self.anchor.posterior_mean()
                                                   - self.fast.posterior_mean())),
                "g_fast": g_fast, "g_anchor": g_anchor, "candidate_event": event,
                "anchor_updated": anchor_res.updated, "fast_updated": fast_res.updated}

    def compare_tracks(self) -> Dict[str, Any]:
        a = self.anchor.posterior_mean()
        f = self.fast.posterior_mean()
        return {"anchor_mean": a, "fast_mean": f,
                "divergence_l2": float(np.linalg.norm(a - f)),
                "divergence_per_dim": np.abs(a - f).tolist()}

    def candidate_baseline(self):
        return None if self.manager is None else self.manager.candidate_mean()
