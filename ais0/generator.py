"""AIS-0 P1.1 synthetic data generator.

Order: validate -> theta -> b0/step/drift -> u -> c -> epsilon -> combine -> mask.
Ground truth is built FIRST; observations derive from it. All arrays are
write-locked and get_observations() returns fresh copies (H4).

Record schema v2 (C1/C2/H3): every record carries t_on, t_off, dimensions
(non-zero dims only), realized, t_first_active, t_last_active (exclusive) and
peak_magnitude, computed from the component's OWN contribution so overlapping
events cannot contaminate each other's labels.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from .config import (
    DEFAULT_FEATURE_DIM,
    ChannelSpec,
    DriftSpec,
    EventSpec,
    ExperimentConfig,
    MissingSpec,
    StepSpec,
)
from .provenance import config_fingerprint, version_info
from .validation import (
    EVENT_SHAPES,
    METADATA_SCHEMA_VERSION,
    RECORD_SCHEMA_VERSION,
    ConfigError,
    as_int,
    check_interval,
    finite_vector,
    validate_config,
    validate_shape,
)


def _readonly(a):
    """Owned, write-locked copy. Caller's array is never mutated."""
    arr = np.array(a, copy=True)
    arr.flags.writeable = False
    return arr


def _shape_weights(shape: str, n: int) -> np.ndarray:
    """Peak-normalised, strictly positive weights (H1). max(w)==1, min(w)>0."""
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
    raise ConfigError("unknown event shape: {!r}; expected one of {}".format(shape, EVENT_SHAPES))


def _make_record(kind, t_on, t_off, contrib, payload_key, payload,
                 extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if contrib.shape[0]:
        nz_rows = np.flatnonzero(np.any(contrib != 0.0, axis=1))
        nz_cols = np.flatnonzero(np.any(contrib != 0.0, axis=0))
        peak = np.max(np.abs(contrib), axis=0)
    else:
        nz_rows = np.zeros(0, dtype=int)
        nz_cols = np.zeros(0, dtype=int)
        peak = np.zeros(contrib.shape[1], dtype=float)
    realized = bool(nz_rows.size and nz_cols.size)
    rec: Dict[str, Any] = {
        "type": kind,
        "t_on": int(t_on),
        "t_off": int(t_off),
        "dimensions": [int(x) for x in nz_cols],
        "realized": realized,
        "t_first_active": int(t_on + nz_rows[0]) if realized else None,
        "t_last_active": int(t_on + nz_rows[-1] + 1) if realized else None,
        "peak_magnitude": [float(x) for x in peak],
        payload_key: [float(x) for x in payload],
    }
    if extra:
        rec.update(extra)
    return rec


@dataclass
class GroundTruth:
    """Latent decomposition + schema-v2 records (read-only)."""
    theta: np.ndarray
    b: np.ndarray
    u: np.ndarray
    c: np.ndarray
    epsilon: np.ndarray
    y_pre_mask: np.ndarray
    events: List[Dict[str, Any]]
    channel_events: List[Dict[str, Any]]
    step_events: List[Dict[str, Any]]
    drift_events: List[Dict[str, Any]]

    def __post_init__(self):
        for name in ("theta", "b", "u", "c", "epsilon", "y_pre_mask"):
            setattr(self, name, _readonly(getattr(self, name)))

    def all_records(self) -> List[Dict[str, Any]]:
        return self.events + self.step_events + self.drift_events + self.channel_events


@dataclass
class SyntheticDataset:
    """Immutable dataset. ``metadata`` is public; ``provenance`` is not (H4)."""
    timestamps: np.ndarray
    observations: np.ndarray
    valid_mask: np.ndarray
    ground_truth: GroundTruth
    metadata: Dict[str, Any]
    provenance: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.timestamps = _readonly(self.timestamps)
        self.observations = _readonly(self.observations)
        self.valid_mask = _readonly(self.valid_mask)
        self._check_invariants()

    def _check_invariants(self) -> None:
        T, d = self.observations.shape
        if self.timestamps.shape != (T,):
            raise ValueError("timestamps shape mismatch")
        if self.valid_mask.shape != (T, d) or self.valid_mask.dtype != np.bool_:
            raise ValueError("valid_mask must be a bool array of shape (T, d)")
        for name in ("theta", "b", "u", "c", "epsilon", "y_pre_mask"):
            arr = getattr(self.ground_truth, name)
            if arr.shape != (T, d):
                raise ValueError("ground_truth.{} shape mismatch".format(name))
            if not np.all(np.isfinite(arr)):
                raise ValueError("ground_truth.{} contains non-finite values".format(name))
        if not np.array_equal(np.isnan(self.observations), ~self.valid_mask):
            raise ValueError("NaN pattern does not match ~valid_mask")

    def validate(self) -> bool:
        """Full self-audit; raises ValueError (works under -O)."""
        self._check_invariants()
        gt = self.ground_truth
        if not np.allclose(gt.theta + gt.b + gt.u + gt.c + gt.epsilon, gt.y_pre_mask):
            raise ValueError("observation equation violated")
        m = self.valid_mask
        if not np.allclose(self.observations[m], gt.y_pre_mask[m]):
            raise ValueError("observations disagree with ground truth on valid cells")
        T, d = self.observations.shape
        for rec in gt.all_records():
            if not 0 <= rec["t_on"] <= rec["t_off"] <= T:
                raise ValueError("record span out of range: {}".format(rec))
            if rec["realized"]:
                a, b = rec["t_first_active"], rec["t_last_active"]
                if not rec["t_on"] <= a < b <= rec["t_off"]:
                    raise ValueError("record realised support inconsistent: {}".format(rec))
                if not rec["dimensions"]:
                    raise ValueError("realised record has no active dimensions")
            else:
                if rec["t_first_active"] is not None or rec["t_last_active"] is not None:
                    raise ValueError("unrealised record carries active indices")
                if rec["dimensions"]:
                    raise ValueError("unrealised record claims active dimensions")
            if any(not 0 <= k < d for k in rec["dimensions"]):
                raise ValueError("record dimension out of range")
        return True

    def get_observations(self) -> Dict[str, np.ndarray]:
        """Estimator view: copies, write-locked, no ground truth."""
        out: Dict[str, np.ndarray] = {}
        for key in ("timestamps", "observations", "valid_mask"):
            arr = np.array(getattr(self, key), copy=True)
            arr.flags.writeable = False
            out[key] = arr
        return out


class SyntheticGenerator:
    @staticmethod
    def generate(config: ExperimentConfig) -> SyntheticDataset:
        if not isinstance(config, ExperimentConfig):
            raise ConfigError("generate() expects an ExperimentConfig, got {}".format(
                type(config).__name__))
        cfg = config.copy()                 # C3
        norm = validate_config(cfg)         # H2 (re-validation after copy)
        T, d = norm["T"], norm["d"]
        dt, sigma, seed = norm["dt"], norm["sigma"], norm["seed"]
        rng = np.random.default_rng(seed)

        theta0 = (np.zeros(d) if cfg.identity_value is None
                  else finite_vector(cfg.identity_value, d, "identity_value"))
        theta = np.tile(theta0, (T, 1))
        b0 = (np.zeros(d) if cfg.baseline_value is None
              else finite_vector(cfg.baseline_value, d, "baseline_value"))

        step_records: List[Dict[str, Any]] = []
        step_delta = np.zeros((T, d))
        if cfg.step is not None:
            sp = cfg.step
            mag = finite_vector(sp.magnitude, d, "step.magnitude")
            t_on = as_int(sp.t_step, "step.t_step")
            t_off = as_int(sp.t_restore, "step.t_restore") if sp.t_restore is not None else T
            check_interval(t_on, t_off, T, "step")
            contrib = np.tile(mag, (t_off - t_on, 1))
            step_delta[t_on:t_off] += contrib
            step_records.append(_make_record("behavioural_step", t_on, t_off, contrib,
                                             "magnitude", mag))

        drift_records: List[Dict[str, Any]] = []
        drift_delta = np.zeros((T, d))
        if cfg.drift is not None:
            dr = cfg.drift
            rate = finite_vector(dr.rate, d, "drift.rate")
            t_on = as_int(dr.t_onset, "drift.t_onset")
            frozen = dr.t_stop is not None
            t_stop = as_int(dr.t_stop, "drift.t_stop") if frozen else T
            check_interval(t_on, t_stop, T, "drift")
            cap = max(0, t_stop - 1 - t_on)                       # L3 vectorised
            steps = np.minimum(np.arange(t_on, T, dtype=float) - t_on, float(cap))
            drift_delta[t_on:T] = steps[:, None] * (rate * dt)[None, :]
            drift_records.append(_make_record(
                "behavioural_drift", t_on, T, drift_delta[t_on:T], "rate", rate,
                extra={"t_freeze": t_stop if frozen else None, "dt": dt,
                       "final_magnitude": drift_delta[-1].tolist()}))

        b = np.tile(b0, (T, 1)) + step_delta + drift_delta

        u = np.zeros((T, d))
        event_records: List[Dict[str, Any]] = []
        for i, ev in enumerate(cfg.events):
            nm = "events[{}]".format(i)
            t_on, t_off = as_int(ev.t_on, nm + ".t_on"), as_int(ev.t_off, nm + ".t_off")
            check_interval(t_on, t_off, T, nm)
            amp = finite_vector(ev.amplitude, d, nm + ".amplitude")
            shape = validate_shape(ev.shape, nm + ".shape")
            contrib = _shape_weights(shape, t_off - t_on)[:, None] * amp[None, :]
            u[t_on:t_off] += contrib
            event_records.append(_make_record("temporary_event", t_on, t_off, contrib,
                                              "amplitude", amp, extra={"shape": shape}))

        c = np.zeros((T, d))
        channel_records: List[Dict[str, Any]] = []
        for i, ch in enumerate(cfg.channel_changes):
            nm = "channel_changes[{}]".format(i)
            off = finite_vector(ch.offset, d, nm + ".offset")
            t_on = as_int(ch.t_change, nm + ".t_change")
            t_off = as_int(ch.t_restore, nm + ".t_restore") if ch.t_restore is not None else T
            check_interval(t_on, t_off, T, nm)
            contrib = np.tile(off, (t_off - t_on, 1))
            c[t_on:t_off] += contrib
            channel_records.append(_make_record("channel_change", t_on, t_off, contrib,
                                                "offset", off))

        epsilon = np.zeros((T, d)) if sigma == 0.0 else rng.normal(0.0, sigma, size=(T, d))
        y_pre_mask = theta + b + u + c + epsilon

        valid_mask = np.ones((T, d), dtype=bool)
        for (t0, t1) in cfg.missing.intervals:
            valid_mask[t0:t1, :] = False
        for t in cfg.missing.samples:
            valid_mask[t, :] = False
        for (t, dim) in cfg.missing.elements:
            valid_mask[t, dim] = False

        y_observed = np.where(valid_mask, y_pre_mask, np.nan)
        timestamps = np.arange(T, dtype=float) * dt

        gt = GroundTruth(theta=theta, b=b, u=u, c=c, epsilon=epsilon, y_pre_mask=y_pre_mask,
                         events=event_records, channel_events=channel_records,
                         step_events=step_records, drift_events=drift_records)

        fingerprint = config_fingerprint(cfg)
        versions = version_info()
        meta = {
            "schema_version": METADATA_SCHEMA_VERSION,
            "record_schema_version": RECORD_SCHEMA_VERSION,
            "seed": seed, "duration": T, "dt": dt, "feature_dim": d, "noise_sigma": sigma,
            "missing_fraction": float(np.mean(~valid_mask)),
            "config_hash": fingerprint,
            "bit_generator": type(rng.bit_generator).__name__,
            "versions": versions,
        }
        prov = {"config": cfg, "config_hash": fingerprint, "versions": versions,
                "generated_utc": datetime.now(timezone.utc).isoformat()}
        return SyntheticDataset(timestamps=timestamps, observations=y_observed,
                                valid_mask=valid_mask, ground_truth=gt,
                                metadata=meta, provenance=prov)

    # ---- convenience entrypoints (L2: one dim policy, iterables materialised)
    @staticmethod
    def generate_stable(duration=200, dt=1.0, feature_dim=None, seed=0,
                        identity_value=None, baseline_value=None, noise_sigma=0.0):
        cfg = ExperimentConfig(
            duration=duration, dt=dt,
            feature_dim=DEFAULT_FEATURE_DIM if feature_dim is None else feature_dim,
            seed=seed, noise_sigma=noise_sigma,
            identity_value=identity_value, baseline_value=baseline_value)
        return SyntheticGenerator.generate(cfg)

    @staticmethod
    def generate_step(t_step, magnitude, t_restore=None, duration=200, dt=1.0,
                      feature_dim=None, seed=0, identity_value=None,
                      baseline_value=None, noise_sigma=0.0):
        mag = list(magnitude)
        d = feature_dim if feature_dim is not None else (len(mag) or DEFAULT_FEATURE_DIM)
        cfg = ExperimentConfig(
            duration=duration, dt=dt, feature_dim=d, seed=seed, noise_sigma=noise_sigma,
            identity_value=identity_value, baseline_value=baseline_value,
            step=StepSpec(t_step=t_step, magnitude=mag, t_restore=t_restore))
        return SyntheticGenerator.generate(cfg)

    @staticmethod
    def generate_drift(t_onset, rate, t_stop=None, duration=200, dt=1.0,
                       feature_dim=None, seed=0, identity_value=None,
                       baseline_value=None, noise_sigma=0.0):
        r = list(rate)
        d = feature_dim if feature_dim is not None else (len(r) or DEFAULT_FEATURE_DIM)
        cfg = ExperimentConfig(
            duration=duration, dt=dt, feature_dim=d, seed=seed, noise_sigma=noise_sigma,
            identity_value=identity_value, baseline_value=baseline_value,
            drift=DriftSpec(t_onset=t_onset, rate=r, t_stop=t_stop))
        return SyntheticGenerator.generate(cfg)

    @staticmethod
    def generate_temporary_event(events: List[EventSpec], duration=200, dt=1.0,
                                 feature_dim=None, seed=0, identity_value=None,
                                 baseline_value=None, noise_sigma=0.0):
        evs = list(events)
        if feature_dim is None:
            feature_dim = len(evs[0].amplitude) if evs else DEFAULT_FEATURE_DIM
        cfg = ExperimentConfig(
            duration=duration, dt=dt, feature_dim=feature_dim, seed=seed,
            noise_sigma=noise_sigma, identity_value=identity_value,
            baseline_value=baseline_value, events=evs)
        return SyntheticGenerator.generate(cfg)

    @staticmethod
    def generate_channel_change(channel_changes: List[ChannelSpec], duration=200, dt=1.0,
                                feature_dim=None, seed=0, identity_value=None,
                                baseline_value=None, noise_sigma=0.0):
        chs = list(channel_changes)
        if feature_dim is None:
            feature_dim = len(chs[0].offset) if chs else DEFAULT_FEATURE_DIM
        cfg = ExperimentConfig(
            duration=duration, dt=dt, feature_dim=feature_dim, seed=seed,
            noise_sigma=noise_sigma, identity_value=identity_value,
            baseline_value=baseline_value, channel_changes=chs)
        return SyntheticGenerator.generate(cfg)

    @staticmethod
    def generate_missingness(missing: MissingSpec, duration=200, dt=1.0, feature_dim=None,
                             seed=0, identity_value=None, baseline_value=None,
                             noise_sigma=0.0):
        cfg = ExperimentConfig(
            duration=duration, dt=dt,
            feature_dim=DEFAULT_FEATURE_DIM if feature_dim is None else feature_dim,
            seed=seed, noise_sigma=noise_sigma, identity_value=identity_value,
            baseline_value=baseline_value, missing=missing)
        return SyntheticGenerator.generate(cfg)

    @staticmethod
    def generate_combined(config: ExperimentConfig) -> SyntheticDataset:
        """Pure alias for generate() (L1). No extra semantics; kept for API compatibility."""
        return SyntheticGenerator.generate(config)
