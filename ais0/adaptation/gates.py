"""Adaptation gates: weights g in [0,1] for the update b <- b + g*K*r.

NONE of the realistic gates is a validated ordinary-vs-event classifier.
They are controlled heuristics studied in P1.5; residual gating in particular
must NOT be described as reliable event detection. OracleGate is ORACLE-ONLY
(upper-bound reference) and is queried by time index, never wired into an
estimator's residual path.

Multivariate convention: one scalar gate per observation, using the maximum
per-dimension standardised residual (conservative; per-dim gating deferred).
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

__all__ = ["AdaptationGate", "NullGate", "ResidualGate", "HuberInfluenceGate",
           "UncertaintyGate", "PersistenceGate", "ProductGate", "OracleGate"]


def _standardized_residuals(residual, innovation_cov) -> np.ndarray:
    r = np.asarray(residual, dtype=float).ravel()
    S = np.asarray(innovation_cov, dtype=float)
    if S.ndim == 0:
        S = S.reshape((1, 1))
    diag = np.diag(S) if S.ndim == 2 else S.ravel()
    if diag.shape[0] != r.size or np.any(diag <= 0.0):
        raise ValueError("innovation covariance diagonal must be positive and match residual")
    return r / np.sqrt(diag)


def _max_z(residual, innovation_cov) -> float:
    z = _standardized_residuals(residual, innovation_cov)
    return float(np.max(np.abs(z))) if z.size else 0.0


class AdaptationGate:
    def weight(self, residual, innovation_cov, measurement_cov=None) -> float:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        raise NotImplementedError


class NullGate(AdaptationGate):
    """Ungated adaptation (g=1). Reference condition, not a safety mechanism."""
    def weight(self, residual, innovation_cov, measurement_cov=None) -> float:
        return 1.0

    def describe(self):
        return {"gate": "NullGate"}


class ResidualGate(AdaptationGate):
    """g=1 for |z|<=k; g=exp(-( |z|-k )^2/2) beyond. Heuristic, NOT a classifier."""
    def __init__(self, k: float = 3.0):
        self.k = float(k)
        if not np.isfinite(self.k) or self.k <= 0.0:
            raise ValueError("k must be finite and > 0")

    def weight(self, residual, innovation_cov, measurement_cov=None) -> float:
        z = _max_z(residual, innovation_cov)
        return 1.0 if z <= self.k else float(np.exp(-0.5 * (z - self.k) ** 2))

    def describe(self):
        return {"gate": "ResidualGate", "k": self.k}


class HuberInfluenceGate(AdaptationGate):
    """g=min(1, k/|z|): using this gate in an EMA yields exactly Huber psi."""
    def __init__(self, k: float = 1.5):
        self.k = float(k)
        if not np.isfinite(self.k) or self.k <= 0.0:
            raise ValueError("k must be finite and > 0")

    def weight(self, residual, innovation_cov, measurement_cov=None) -> float:
        z = _max_z(residual, innovation_cov)
        return 1.0 if z <= self.k else float(self.k / z)

    def describe(self):
        return {"gate": "HuberInfluenceGate", "k": self.k}


class UncertaintyGate(AdaptationGate):
    """Reliability weight g = ref/(ref + mean diag(R_meas)). Not event detection."""
    def __init__(self, reference_variance: float):
        self.ref = float(reference_variance)
        if not np.isfinite(self.ref) or self.ref <= 0.0:
            raise ValueError("reference_variance must be finite and > 0")

    def weight(self, residual, innovation_cov, measurement_cov=None) -> float:
        R = np.asarray(innovation_cov if measurement_cov is None else measurement_cov,
                       dtype=float)
        v = float(np.mean(np.diag(R))) if R.ndim == 2 else float(R)
        if v < 0.0:
            raise ValueError("measurement variance must be non-negative")
        return float(self.ref / (self.ref + v))

    def describe(self):
        return {"gate": "UncertaintyGate", "reference_variance": self.ref}


class PersistenceGate(AdaptationGate):
    """Delayed-commit gating: large residuals only pass after `required`
    consecutive same-sign large residuals. Ordinary residuals pass immediately
    and reset the streak. Delays adaptation to sudden shifts by design."""
    def __init__(self, k: float = 3.0, required: int = 5):
        self.k = float(k)
        self.required = int(required)
        if self.k <= 0.0 or self.required <= 0:
            raise ValueError("k must be > 0 and required a positive integer")
        self.reset()

    def reset(self):
        self._streak = 0
        self._sign = 0.0

    def weight(self, residual, innovation_cov, measurement_cov=None) -> float:
        r = np.asarray(residual, dtype=float).ravel()
        z = _standardized_residuals(r, innovation_cov)
        if (float(np.max(np.abs(z))) if z.size else 0.0) <= self.k:
            self.reset()
            return 1.0
        # Raw residual magnitudes are not comparable across feature variances.
        j = int(np.argmax(np.abs(z)))
        sign = 1.0 if r[j] >= 0.0 else -1.0
        self._streak = self._streak + 1 if sign == self._sign else 1
        self._sign = sign
        return float(min(1.0, self._streak / self.required))

    def describe(self):
        return {"gate": "PersistenceGate", "k": self.k, "required": self.required}


class ProductGate(AdaptationGate):
    """Combine independent concerns (e.g. reliability x residual) by product."""
    def __init__(self, *gates: AdaptationGate):
        if not gates:
            raise ValueError("ProductGate needs at least one gate")
        self.gates = gates

    def weight(self, residual, innovation_cov, measurement_cov=None) -> float:
        g = 1.0
        for gate in self.gates:
            g *= gate.weight(residual, innovation_cov, measurement_cov)
        return float(g)

    def describe(self):
        return {"gate": "ProductGate", "parts": [g.describe() for g in self.gates]}


class OracleGate(AdaptationGate):
    """ORACLE ONLY: perfect ordinary/event labels from synthetic ground truth.

    Upper-bound reference for experiments. Queried via weight_at(index); the
    residual API deliberately raises so truth can never leak into an estimator.
    """
    def __init__(self, ordinary_mask):
        m = np.asarray(ordinary_mask)
        if m.ndim != 1 or m.dtype != np.bool_:
            raise ValueError("ordinary_mask must be a boolean 1-D array")
        self._mask = m.copy()
        self._mask.flags.writeable = False

    def weight_at(self, index: int) -> float:
        i = int(index)
        if not 0 <= i < self._mask.size:
            raise ValueError("index out of range")
        return 1.0 if self._mask[i] else 0.0

    def weight(self, residual, innovation_cov, measurement_cov=None) -> float:
        raise RuntimeError(
            "OracleGate is oracle-only: query weight_at(index) in the experiment "
            "harness; never wire ground truth into an estimator")

    def describe(self):
        return {"gate": "OracleGate", "oracle": True, "n": int(self._mask.size)}
