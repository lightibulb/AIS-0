"""Synthetic event streams for P1.8. Ground truth is generated HERE and is only
ever used for evaluation -- the segmenter receives observations and masks only.
"""
from __future__ import annotations
from typing import Dict, List, Sequence, Tuple
import numpy as np

__all__ = ["shape_weights", "simulate_event_stream", "make_evidence"]


def shape_weights(shape: str, n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=float)
    if shape == "rect":
        return np.ones(n, dtype=float)
    if shape == "ramp":
        return (np.arange(n, dtype=float) + 1.0) / float(n)
    if shape == "triangle":
        i = np.arange(n, dtype=float)
        c = (n - 1) / 2.0
        w = 1.0 - np.abs(i - c) / (c + 1.0)
        return w / w.max()
    raise ValueError(f"unknown shape {shape!r}")


def simulate_event_stream(seed: int, T: int = 200, dt: float = 1.0,
                          events: Sequence[Dict] = (), noise: str = "iid",
                          sigma: float = 1.0, phi: float = 0.0, mu0: float = 0.0,
                          missing: Sequence[Tuple[int, int]] = (),
                          irregular: bool = False) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    T = int(T)
    if irregular:
        inc = rng.uniform(0.5, 1.5, size=T)
        times = np.concatenate(([0.0], np.cumsum(inc)))[:T] * float(dt)
    else:
        times = np.arange(T, dtype=float) * float(dt)

    sig = np.full(T, float(mu0))
    true_ivs: List[Tuple[int, int]] = []
    for ev in events:
        on = int(ev["on"])
        off = int(ev["off"])
        amp = float(ev.get("amp", 4.0))
        shape = ev.get("shape", "rect")
        if off <= on:
            continue
        true_ivs.append((on, off))
        sig[on:off] += amp * shape_weights(shape, off - on)

    if noise == "iid":
        n = rng.normal(0.0, sigma, size=T)
    elif noise == "ar1":
        n = np.empty(T)
        n[0] = rng.normal(0.0, sigma)
        eta_sd = sigma * np.sqrt(max(0.0, 1.0 - phi * phi))
        for t in range(1, T):
            n[t] = phi * n[t - 1] + rng.normal(0.0, eta_sd)
    elif noise == "heavy":
        df = 4.0
        n = rng.standard_t(df, size=T) * sigma * np.sqrt((df - 2.0) / df)
    else:
        raise ValueError(f"unknown noise {noise!r}")

    y = sig + n
    mask = np.ones(T, dtype=bool)
    for (a, b) in missing:
        mask[int(a):int(b)] = False
    y = np.where(mask, y, np.nan)
    if irregular:
        t_end = float(times[-1] + float(dt))
        tiv = [(float(times[a]), float(times[b]) if b < T else t_end)
               for (a, b) in true_ivs]
    else:
        tiv = [(float(a) * float(dt), float(b) * float(dt)) for (a, b) in true_ivs]
    return {"times": times, "y": y, "mask": mask,
            "true_intervals": true_ivs, "true_intervals_time": tiv,
            "signal": sig}


def make_evidence(y, mask, method="absz", mu0=0.0, sigma=1.0, phi=0.0) -> np.ndarray:
    """Scalar event-evidence per sample. Missing samples get evidence 0 and are
    flagged unobserved; the segmenter never treats them as support or offset.

    F5: the AR(1) arm is LAG-AWARE across gaps (same factorisation as P1.6/P1.7):
    after a missing stretch of Delta samples the innovation is
    (r_t - phi^Delta r_prev) / (sigma sqrt(1 - phi^{2 Delta})), so it is finite at
    every observed sample and a NaN can never leak past a gap. Non-finite values
    at observed positions raise.
    """
    y = np.asarray(y, dtype=float).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()
    if y.shape != mask.shape:
        raise ValueError("y/mask shape mismatch")
    mu0, sigma, phi = float(mu0), float(sigma), float(phi)
    if not np.isfinite(mu0):
        raise ValueError("mu0 must be finite")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be finite and > 0")
    if not np.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError("|phi| < 1 required")
    if np.any(mask & ~np.isfinite(y)):
        raise ValueError("non-finite value at an observed position")
    r = y - mu0
    if method == "absz":
        ev = np.abs(r / sigma)
    elif method == "ar1":
        ev = np.zeros_like(r)
        idx = np.flatnonzero(mask)
        for k in range(idx.size):
            t = int(idx[k])
            if k == 0:
                ev[t] = abs(r[t] / sigma)
            else:
                d = t - int(idx[k - 1])
                pd = phi ** d
                sd = sigma * np.sqrt(max(1e-12, 1.0 - pd * pd))
                ev[t] = abs((r[t] - pd * r[int(idx[k - 1])]) / sd)
    else:
        raise ValueError(f"unknown evidence method {method!r}")
    return np.where(mask, ev, 0.0)


# audit F5 override: lag-aware AR(1) evidence + finiteness guards (redefines the
# original make_evidence; the later definition wins at import time).
def make_evidence(y, mask, method="absz", mu0=0.0, sigma=1.0, phi=0.0):  # noqa: F811
    """Scalar event-evidence per sample. Missing samples get evidence 0 and are
    flagged unobserved; the segmenter never treats them as support or offset.

    The AR(1) arm is LAG-AWARE across gaps (same factorisation as P1.6/P1.7):
    after a missing stretch of Delta samples the innovation is
    (r_t - phi^Delta r_prev) / (sigma sqrt(1 - phi^{2 Delta})), so it is finite
    at every observed sample and a NaN can never leak past a gap. Non-finite
    values at observed positions raise.
    """
    y = np.asarray(y, dtype=float).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()
    if y.shape != mask.shape:
        raise ValueError("y/mask shape mismatch")
    mu0, sigma, phi = float(mu0), float(sigma), float(phi)
    if not np.isfinite(mu0):
        raise ValueError("mu0 must be finite")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be finite and > 0")
    if not np.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError("|phi| < 1 required")
    if np.any(mask & ~np.isfinite(y)):
        raise ValueError("non-finite value at an observed position")
    r = y - mu0
    if method == "absz":
        ev = np.abs(r / sigma)
    elif method == "ar1":
        ev = np.zeros_like(r)
        idx = np.flatnonzero(mask)
        for k in range(idx.size):
            tt = int(idx[k])
            if k == 0:
                ev[tt] = abs(r[tt] / sigma)
            else:
                d = tt - int(idx[k - 1])
                pd = phi ** d
                sd = sigma * np.sqrt(max(1e-12, 1.0 - pd * pd))
                ev[tt] = abs((r[tt] - pd * r[int(idx[k - 1])]) / sd)
    else:
        raise ValueError(f"unknown evidence method {method!r}")
    return np.where(mask, ev, 0.0)
