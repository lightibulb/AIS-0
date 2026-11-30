"""Missingness mechanisms for P1.6: MCAR / MAR / MNAR mask generators.

These functions GENERATE masks. The mechanism type and its parameters are
ground truth for the experiment evaluator only; estimators receive the mask
(and possibly an observed quality score), never the mechanism.

Missingness != measurement noise != unreliability. Keep them separate.

Rubin's taxonomy:
  MCAR: P(M | Y, Z) = P(M)
  MAR : P(M | Y, Z) = P(M | Y_obs, Z_obs)
  MNAR: P(M | Y, Z) depends on unobserved values even given observed data.

MNAR mechanisms are NOT identifiable from observed data alone; simulating one
specific mechanism does not make MNAR generally recoverable (see exp E20).
"""
from __future__ import annotations

from typing import Tuple, Union

import numpy as np

__all__ = ["logistic", "mcar_mask", "mar_quality_mask", "mnar_clip_mask", "mnar_soft_mask"]

_MAX_EXP_ARG = 30.0


def logistic(x):
    """Numerically guarded standard logistic function."""
    x = np.clip(np.asarray(x, dtype=float), -_MAX_EXP_ARG, _MAX_EXP_ARG)
    return 1.0 / (1.0 + np.exp(-x))


def _check_rate(rate: float, name: str = "rate") -> float:
    rate = float(rate)
    if not np.isfinite(rate) or not 0.0 <= rate < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {rate}")
    return rate


def mcar_mask(shape: Union[int, Tuple[int, ...]], rate: float, rng) -> np.ndarray:
    """Boolean OBSERVED mask; each cell missing independently with prob `rate`.
    Independent of all data by construction => MCAR. True = observed."""
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(int(s) for s in shape)
    if not shape or any(s <= 0 for s in shape):
        raise ValueError("shape entries must be positive")
    rate = _check_rate(rate)
    return rng.random(shape) >= rate


def mar_quality_mask(quality, threshold: float, sensitivity: float,
                     feature_dim: int, rng) -> np.ndarray:
    """MAR mask: P(row t missing) = logistic(sensitivity * (threshold - q_t)).

    Depends only on the OBSERVED quality q_t, never on unobserved values, so
    the mechanism is MAR. Per-dimension draws are conditionally independent
    given q. Returns (T, d) boolean observed mask."""
    q = np.asarray(quality, dtype=float)
    if q.ndim != 1 or q.size == 0 or not np.all(np.isfinite(q)):
        raise ValueError("quality must be a finite non-empty 1-D array")
    if not np.all((q >= 0.0) & (q <= 1.0)):
        raise ValueError("quality must lie in [0, 1]")
    d = int(feature_dim)
    if d <= 0:
        raise ValueError("feature_dim must be positive")
    threshold = float(threshold)
    sensitivity = float(sensitivity)
    if not np.isfinite(threshold) or not np.isfinite(sensitivity) or sensitivity < 0.0:
        raise ValueError("threshold finite; sensitivity finite and >= 0")
    p_miss = logistic(sensitivity * (threshold - q))
    return rng.random((q.size, d)) >= p_miss[:, None]


def mnar_clip_mask(y, clip_threshold: float) -> np.ndarray:
    """MNAR hard clipping: observed iff |y| <= threshold (deterministic).
    Missingness depends on the value itself => MNAR. Operates on the COMPLETE
    (pre-missingness) signal, which only the generator knows."""
    y = np.asarray(y, dtype=float)
    if y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("y must be non-empty and finite")
    c = float(clip_threshold)
    if not np.isfinite(c) or c <= 0.0:
        raise ValueError("clip_threshold must be finite and > 0")
    return np.abs(y) <= c


def mnar_soft_mask(y, threshold: float, steepness: float, rng) -> np.ndarray:
    """MNAR soft clipping: P(missing) = logistic(steepness * (|y| - threshold))."""
    y = np.asarray(y, dtype=float)
    if y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("y must be non-empty and finite")
    threshold = float(threshold)
    steepness = float(steepness)
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be finite and > 0")
    if not np.isfinite(steepness) or steepness < 0.0:
        raise ValueError("steepness must be finite and >= 0")
    p_miss = logistic(steepness * (np.abs(y) - threshold))
    return rng.random(y.shape) >= p_miss
