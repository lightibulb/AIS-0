"""Strict, centralised validation (H2). No import of ais0.config (no cycle).

Configs are mutable, so construction-time validation is not enough:
``generate()`` re-runs :func:`validate_config` on its private deep copy.

Interval policy (C1): empty intervals and specs anchored at T are legal but
produce no signal; they are kept in the records and flagged realized=False.
Error names carry list indices (L4), e.g. ``events[3].amplitude``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

EVENT_SHAPES = ("rect", "ramp", "triangle")
RECORD_SCHEMA_VERSION = 2
METADATA_SCHEMA_VERSION = 2


class ConfigError(ValueError):
    """Invalid configuration. Subclass of ValueError for compatibility."""


def as_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError("{}: expected an integer, got boolean {!r}".format(name, value))
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            raise ConfigError("{}: expected a finite integer, got {!r}".format(name, value))
        if not f.is_integer():
            raise ConfigError("{}: expected an integer, got non-integral {!r}".format(name, value))
        return int(f)
    raise ConfigError("{}: expected an integer, got {}".format(name, type(value).__name__))


def as_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError("{}: expected a real number, got boolean {!r}".format(name, value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            raise ConfigError("{}: must be finite, got {!r}".format(name, value))
        return f
    raise ConfigError("{}: expected a real number, got {}".format(name, type(value).__name__))


def require_sequence(value: Any, name: str) -> List[Any]:
    if isinstance(value, (str, bytes)) or value is None:
        raise ConfigError("{}: expected a list/tuple, got {!r}".format(name, value))
    if not isinstance(value, (list, tuple)):
        raise ConfigError("{}: expected a list/tuple, got {}".format(name, type(value).__name__))
    return list(value)


def as_float_vector(value: Any, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)) or value is None:
        raise ConfigError("{}: expected a numeric sequence, got {!r}".format(name, value))
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ConfigError("{}: not a numeric sequence ({})".format(name, exc)) from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ConfigError("{}: expected a non-empty 1-D sequence, got shape {}".format(name, arr.shape))
    if not np.all(np.isfinite(arr)):
        bad = np.flatnonzero(~np.isfinite(arr)).tolist()
        raise ConfigError("{}: non-finite entries at indices {}".format(name, bad))
    return arr


def finite_vector(value: Any, d: int, name: str) -> np.ndarray:
    arr = as_float_vector(value, name)
    if arr.shape != (d,):
        raise ConfigError("{}: must have shape ({},), got {}".format(name, d, arr.shape))
    return arr


def as_int_pair(value: Any, name: str) -> Tuple[int, int]:
    seq = require_sequence(value, name)
    if len(seq) != 2:
        raise ConfigError("{}: expected a pair, got {} element(s)".format(name, len(seq)))
    return as_int(seq[0], name + "[0]"), as_int(seq[1], name + "[1]")


def check_interval(t0: int, t1: int, T: int, name: str) -> None:
    if t0 < 0 or t1 < 0:
        raise ConfigError("{}: negative index ({} {})".format(name, t0, t1))
    if t0 > t1:
        raise ConfigError("{}: start {} > end {}".format(name, t0, t1))
    if t1 > T:
        raise ConfigError("{}: end {} exceeds duration {}".format(name, t1, T))


def validate_shape(shape: Any, name: str) -> str:
    if not isinstance(shape, str) or shape not in EVENT_SHAPES:
        raise ConfigError("{}: unknown event shape {!r}; expected one of {}".format(name, shape, EVENT_SHAPES))
    return shape


def _attrs(obj: Any, attrs: Tuple[str, ...], name: str) -> None:
    if obj is None:
        raise ConfigError("{}: must not be None".format(name))
    for a in attrs:
        if not hasattr(obj, a):
            raise ConfigError("{}: missing attribute '{}'".format(name, a))


def validate_missing(missing: Any, T: int, d: int, name: str) -> None:
    _attrs(missing, ("intervals", "samples", "elements"), name)
    for i, iv in enumerate(require_sequence(missing.intervals, name + ".intervals")):
        nm = "{}.intervals[{}]".format(name, i)
        t0, t1 = as_int_pair(iv, nm)
        check_interval(t0, t1, T, nm)
    for i, s in enumerate(require_sequence(missing.samples, name + ".samples")):
        nm = "{}.samples[{}]".format(name, i)
        t = as_int(s, nm)
        if not 0 <= t < T:
            raise ConfigError("{}: sample index {} out of range [0, {})".format(nm, t, T))
    for i, el in enumerate(require_sequence(missing.elements, name + ".elements")):
        nm = "{}.elements[{}]".format(name, i)
        t, dim = as_int_pair(el, nm)
        if not 0 <= t < T:
            raise ConfigError("{}: time index {} out of range [0, {})".format(nm, t, T))
        if not 0 <= dim < d:
            raise ConfigError("{}: dim index {} out of range [0, {})".format(nm, dim, d))


def validate_config(cfg: Any) -> Dict[str, Any]:
    _attrs(cfg, ("duration", "feature_dim", "dt", "seed", "noise_sigma", "identity_value",
                 "baseline_value", "step", "drift", "events", "channel_changes", "missing"), "config")
    T = as_int(cfg.duration, "duration")
    if T <= 0:
        raise ConfigError("duration must be positive, got {}".format(T))
    d = as_int(cfg.feature_dim, "feature_dim")
    if d <= 0:
        raise ConfigError("feature_dim must be positive, got {}".format(d))
    dt = as_float(cfg.dt, "dt")
    if dt <= 0:
        raise ConfigError("dt must be positive, got {}".format(dt))
    sigma = as_float(cfg.noise_sigma, "noise_sigma")
    if sigma < 0:
        raise ConfigError("noise_sigma must be non-negative, got {}".format(sigma))
    seed = as_int(cfg.seed, "seed")
    if seed < 0:
        raise ConfigError("seed must be non-negative, got {}".format(seed))
    if cfg.identity_value is not None:
        finite_vector(cfg.identity_value, d, "identity_value")
    if cfg.baseline_value is not None:
        finite_vector(cfg.baseline_value, d, "baseline_value")
    if cfg.step is not None:
        _attrs(cfg.step, ("t_step", "magnitude", "t_restore"), "step")
        t0 = as_int(cfg.step.t_step, "step.t_step")
        t1 = as_int(cfg.step.t_restore, "step.t_restore") if cfg.step.t_restore is not None else T
        check_interval(t0, t1, T, "step")
        finite_vector(cfg.step.magnitude, d, "step.magnitude")
    if cfg.drift is not None:
        _attrs(cfg.drift, ("t_onset", "rate", "t_stop"), "drift")
        t0 = as_int(cfg.drift.t_onset, "drift.t_onset")
        t1 = as_int(cfg.drift.t_stop, "drift.t_stop") if cfg.drift.t_stop is not None else T
        check_interval(t0, t1, T, "drift")
        finite_vector(cfg.drift.rate, d, "drift.rate")
    for i, ev in enumerate(require_sequence(cfg.events, "events")):
        nm = "events[{}]".format(i)
        _attrs(ev, ("t_on", "t_off", "amplitude", "shape"), nm)
        check_interval(as_int(ev.t_on, nm + ".t_on"), as_int(ev.t_off, nm + ".t_off"), T, nm)
        finite_vector(ev.amplitude, d, nm + ".amplitude")
        validate_shape(ev.shape, nm + ".shape")
    for i, ch in enumerate(require_sequence(cfg.channel_changes, "channel_changes")):
        nm = "channel_changes[{}]".format(i)
        _attrs(ch, ("t_change", "offset", "t_restore"), nm)
        t0 = as_int(ch.t_change, nm + ".t_change")
        t1 = as_int(ch.t_restore, nm + ".t_restore") if ch.t_restore is not None else T
        check_interval(t0, t1, T, nm)
        finite_vector(ch.offset, d, nm + ".offset")
    validate_missing(cfg.missing, T, d, "missing")
    return {"T": T, "d": d, "dt": dt, "sigma": sigma, "seed": seed}
