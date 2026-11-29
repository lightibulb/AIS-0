"""P1.5 generative model: multiple timescales + controlled contamination.

    y_t = theta_t + b_t + u_t + c_t + n_t

theta : random walk, increment cov Q_theta * dt (very slow; may be exactly 0).
b     : OU (mean-reverting, stationary cov W, timescale T_b) OR random walk;
        plus optional deterministic StepSpec shift / DriftSpec ramp.
u     : temporary events (P1.1 EventSpec, peak-normalised shapes).
c     : channel steps (P1.1 ChannelSpec) + optional channel DriftSpec.
n     : iid N(0,R) or stationary AR(1) with STATIONARY cov R (P1.3 semantics;
        transition phi*I so full cross-feature R is valid, Q=(1-phi^2)R).

Missingness (P1.1 MissingSpec) is applied LAST; invalid cells are NaN.
Ground truth is ORACLE-ONLY. get_observations_view() exposes sensor data only.
This is a research decomposition, NOT an identifiability claim.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ais0.config import ChannelSpec, DriftSpec, EventSpec, MissingSpec, StepSpec
from ais0.generator import _make_record, _shape_weights
from ais0.observation._numerics import check_positive_definite, check_psd
from ais0.provenance import config_fingerprint, version_info
from ais0.validation import as_float, as_int, check_interval, finite_vector

__all__ = ["AdaptationConfig", "AdaptationGroundTruth", "AdaptationDataset",
           "generate_adaptation_dataset"]


def _lock(a, dtype=float):
    arr = np.array(a, dtype=dtype, copy=True)
    arr.flags.writeable = False
    return arr


def _as_matrix(val, d, name, *, psd=False):
    arr = np.asarray(val, dtype=float)
    if arr.ndim == 0:
        if d != 1:
            raise ValueError(f"{name}: scalar provided for d={d}")
        arr = arr.reshape((1, 1))
    elif arr.ndim == 1:
        if arr.shape != (d,):
            raise ValueError(f"{name}: vector must have shape ({d},)")
        arr = np.diag(arr)
    if arr.shape != (d, d):
        raise ValueError(f"{name}: expected ({d},{d}), got {arr.shape}")
    return check_psd(arr) if psd else check_positive_definite(arr)


def _psd_factor(M):
    """Cholesky factor for sampling; exact zero matrix -> zero factor (no jitter drift)."""
    M = np.asarray(M, dtype=float)
    if not np.any(M):
        return np.zeros_like(M)
    jitter = 1e-15 * max(1.0, float(np.max(np.abs(M))))
    return np.linalg.cholesky(M + jitter * np.eye(M.shape[0]))


def _vec(val, d, name, default):
    if val is None:
        return np.asarray(default, dtype=float).reshape((d,)).copy()
    return finite_vector(val, d, name).copy()


@dataclass
class AdaptationConfig:
    duration: int = 600
    dt: float = 1.0
    feature_dim: int = 1
    seed: int = 20261129
    theta0: Optional[Sequence[float]] = None
    theta_process_cov_rate: Optional[Any] = None      # PSD, per unit time
    b0: Optional[Sequence[float]] = None
    b_model: str = "ou"                               # "ou" | "random_walk"
    b_mean: Optional[Sequence[float]] = None          # mu_b (OU reversion level)
    b_timescale: float = 200.0
    b_stationary_cov: Optional[Any] = None            # OU stationary W (PSD)
    b_process_cov_rate: Optional[Any] = None          # RW rate (PSD, per time)
    baseline_step: Optional[StepSpec] = None
    baseline_drift: Optional[DriftSpec] = None
    events: List[EventSpec] = field(default_factory=list)
    channel_changes: List[ChannelSpec] = field(default_factory=list)
    channel_drift: Optional[DriftSpec] = None
    measurement_cov: Optional[Any] = None             # stationary R (PD)
    ar1_phi: Optional[float] = None
    high_variance_intervals: List[Tuple[int, int, float]] = field(default_factory=list)
    missing: MissingSpec = field(default_factory=MissingSpec)

    def __post_init__(self):
        self.duration = as_int(self.duration, "duration")
        self.feature_dim = as_int(self.feature_dim, "feature_dim")
        self.seed = as_int(self.seed, "seed")
        self.dt = as_float(self.dt, "dt")
        if self.duration <= 0 or self.feature_dim <= 0:
            raise ValueError("duration and feature_dim must be positive")
        if self.dt <= 0.0 or self.seed < 0:
            raise ValueError("dt must be > 0 and seed >= 0")
        if self.b_model not in ("ou", "random_walk"):
            raise ValueError(f"b_model must be 'ou' or 'random_walk', got {self.b_model!r}")
        self.b_timescale = as_float(self.b_timescale, "b_timescale")
        if self.b_timescale <= 0.0:
            raise ValueError("b_timescale must be > 0")
        if self.ar1_phi is not None:
            phi = as_float(self.ar1_phi, "ar1_phi")
            if abs(phi) >= 1.0:
                raise ValueError(f"ar1_phi must satisfy |phi| < 1, got {phi}")
            self.ar1_phi = phi
        if not isinstance(self.missing, MissingSpec):
            raise ValueError("missing must be a MissingSpec")
        for spec, nm in ((self.baseline_step, "baseline_step"),
                         (self.baseline_drift, "baseline_drift"),
                         (self.channel_drift, "channel_drift")):
            if spec is not None and not isinstance(
                    spec, StepSpec if nm == "baseline_step" else DriftSpec):
                raise ValueError(f"{nm} has wrong spec type")
        self.events = list(self.events)
        self.channel_changes = list(self.channel_changes)
        hv = []
        for i, item in enumerate(self.high_variance_intervals):
            if len(item) != 3:
                raise ValueError(f"high_variance_intervals[{i}] must be (t0,t1,factor)")
            a, b = as_int(item[0], f"hv[{i}].t0"), as_int(item[1], f"hv[{i}].t1")
            f = as_float(item[2], f"hv[{i}].factor")
            check_interval(a, b, self.duration, f"hv[{i}]")
            if f <= 0.0:
                raise ValueError(f"hv[{i}].factor must be > 0")
            hv.append((a, b, f))
        self.high_variance_intervals = hv
        if self.ar1_phi is not None and hv:
            raise ValueError(
                "high_variance_intervals with AR(1) noise breaks stationarity; "
                "use iid noise for heteroscedastic segments (P1.6 handles the general case)")

    def normalized_params(self):
        d = self.feature_dim
        theta0 = _vec(self.theta0, d, "theta0", np.zeros(d))
        mu_b = _vec(self.b_mean, d, "b_mean", np.zeros(d))
        b0 = _vec(self.b0, d, "b0", mu_b)
        Qth = np.zeros((d, d)) if self.theta_process_cov_rate is None else \
            _as_matrix(self.theta_process_cov_rate, d, "theta_process_cov_rate", psd=True)
        W = 0.1 * np.eye(d) if self.b_stationary_cov is None else \
            _as_matrix(self.b_stationary_cov, d, "b_stationary_cov", psd=True)
        Qb = 0.01 * np.eye(d) if self.b_process_cov_rate is None else \
            _as_matrix(self.b_process_cov_rate, d, "b_process_cov_rate", psd=True)
        R = 0.25 * np.eye(d) if self.measurement_cov is None else \
            _as_matrix(self.measurement_cov, d, "measurement_cov")
        return theta0, Qth, b0, mu_b, W, Qb, R


@dataclass
class AdaptationGroundTruth:
    theta: np.ndarray
    b: np.ndarray
    u: np.ndarray
    c: np.ndarray
    noise: np.ndarray
    y_pre_mask: np.ndarray
    ordinary_mask: np.ndarray          # ORACLE ONLY: no event and no channel active
    records: List[Dict[str, Any]]

    def __post_init__(self):
        for nm in ("theta", "b", "u", "c", "noise", "y_pre_mask"):
            setattr(self, nm, _lock(getattr(self, nm)))
        self.ordinary_mask = _lock(self.ordinary_mask, dtype=bool)


@dataclass
class AdaptationDataset:
    timestamps: np.ndarray
    observations: np.ndarray
    valid_mask: np.ndarray
    measurement_covariances: np.ndarray   # (T,d,d) public sensor metadata
    feature_dim: int
    metadata: Dict[str, Any]
    ground_truth: AdaptationGroundTruth

    def __post_init__(self):
        self.timestamps = _lock(self.timestamps)
        self.observations = _lock(self.observations)
        self.valid_mask = _lock(self.valid_mask, dtype=bool)
        self.measurement_covariances = _lock(self.measurement_covariances)
        self._check()

    def _check(self):
        T, d = self.observations.shape
        if self.timestamps.shape != (T,) or self.valid_mask.shape != (T, d):
            raise ValueError("shape mismatch")
        if self.measurement_covariances.shape != (T, d, d):
            raise ValueError("measurement_covariances shape mismatch")
        if not np.array_equal(np.isnan(self.observations), ~self.valid_mask):
            raise ValueError("NaN pattern does not match ~valid_mask")

    def validate(self) -> bool:
        self._check()
        gt = self.ground_truth
        if not np.allclose(gt.theta + gt.b + gt.u + gt.c + gt.noise, gt.y_pre_mask):
            raise ValueError("observation equation violated")
        m = self.valid_mask
        if not np.allclose(self.observations[m], gt.y_pre_mask[m]):
            raise ValueError("observations disagree with ground truth")
        return True

    def get_observations_view(self) -> Dict[str, np.ndarray]:
        """Estimator view: fresh write-locked copies, NO ground truth."""
        return {
            "timestamps": _lock(self.timestamps),
            "observations": _lock(self.observations),
            "valid_mask": _lock(self.valid_mask, dtype=bool),
            "measurement_covariances": _lock(self.measurement_covariances),
        }


def _drift_contrib(drift: DriftSpec, T, d, dt, name):
    rate = finite_vector(drift.rate, d, name + ".rate")
    t_on = as_int(drift.t_onset, name + ".t_onset")
    t_stop = as_int(drift.t_stop, name + ".t_stop") if drift.t_stop is not None else T
    check_interval(t_on, t_stop, T, name)
    cap = max(0, t_stop - 1 - t_on)
    steps = np.minimum(np.arange(t_on, T, dtype=float) - t_on, float(cap))
    contrib = steps[:, None] * (rate * dt)[None, :]
    rec = _make_record("behavioural_drift", t_on, T, contrib, "rate", rate,
                       extra={"t_freeze": t_stop if drift.t_stop is not None else None,
                              "dt": dt,
                              "final_magnitude": (contrib[-1].tolist()
                                                  if contrib.shape[0] else [0.0] * d)})
    return t_on, contrib, rec


def generate_adaptation_dataset(config: Optional[AdaptationConfig] = None) -> AdaptationDataset:
    cfg = copy.deepcopy(AdaptationConfig() if config is None else config)
    theta0, Qth, b0, mu_b, W, Qb, R = cfg.normalized_params()
    T, d, dt = cfg.duration, cfg.feature_dim, cfg.dt
    rng = np.random.default_rng(int(cfg.seed))

    Lth = _psd_factor(Qth)
    theta = np.empty((T, d))
    theta[0] = theta0
    for t in range(1, T):
        theta[t] = theta[t - 1] + np.sqrt(dt) * (Lth @ rng.standard_normal(d))

    b = np.empty((T, d))
    b[0] = b0
    if cfg.b_model == "ou":
        phi = float(np.exp(-dt / cfg.b_timescale))
        Lw = _psd_factor(W)
        scale = float(np.sqrt(max(0.0, 1.0 - phi * phi)))
        for t in range(1, T):
            b[t] = mu_b + phi * (b[t - 1] - mu_b) + scale * (Lw @ rng.standard_normal(d))
    else:
        Lq = _psd_factor(Qb)
        for t in range(1, T):
            b[t] = b[t - 1] + np.sqrt(dt) * (Lq @ rng.standard_normal(d))

    records: List[Dict[str, Any]] = []
    if cfg.baseline_step is not None:
        sp = cfg.baseline_step
        mag = finite_vector(sp.magnitude, d, "baseline_step.magnitude")
        a = as_int(sp.t_step, "baseline_step.t_step")
        z = as_int(sp.t_restore, "baseline_step.t_restore") if sp.t_restore is not None else T
        check_interval(a, z, T, "baseline_step")
        contrib = np.tile(mag, (z - a, 1))
        b[a:z] += contrib
        records.append(_make_record("behavioural_step", a, z, contrib, "magnitude", mag))
    if cfg.baseline_drift is not None:
        a, contrib, rec = _drift_contrib(cfg.baseline_drift, T, d, dt, "baseline_drift")
        b[a:T] += contrib
        records.append(rec)

    u = np.zeros((T, d))
    for i, ev in enumerate(cfg.events):
        nm = f"events[{i}]"
        a, z = as_int(ev.t_on, nm + ".t_on"), as_int(ev.t_off, nm + ".t_off")
        check_interval(a, z, T, nm)
        amp = finite_vector(ev.amplitude, d, nm + ".amplitude")
        contrib = _shape_weights(ev.shape, z - a)[:, None] * amp[None, :]
        u[a:z] += contrib
        records.append(_make_record("temporary_event", a, z, contrib, "amplitude", amp,
                                    extra={"shape": ev.shape}))

    c = np.zeros((T, d))
    for i, ch in enumerate(cfg.channel_changes):
        nm = f"channel_changes[{i}]"
        off = finite_vector(ch.offset, d, nm + ".offset")
        a = as_int(ch.t_change, nm + ".t_change")
        z = as_int(ch.t_restore, nm + ".t_restore") if ch.t_restore is not None else T
        check_interval(a, z, T, nm)
        contrib = np.tile(off, (z - a, 1))
        c[a:z] += contrib
        records.append(_make_record("channel_change", a, z, contrib, "offset", off))
    if cfg.channel_drift is not None:
        a, contrib, rec = _drift_contrib(cfg.channel_drift, T, d, dt, "channel_drift")
        c[a:T] += contrib
        rec = dict(rec)
        rec["type"] = "channel_drift"
        records.append(rec)

    if cfg.ar1_phi is not None:
        from ais0.temporal import MultivariateAR1
        phi = float(cfg.ar1_phi)
        proc = MultivariateAR1(phi * np.eye(d), (1.0 - phi * phi) * R)
        noise = proc.sample(T, rng, init="stationary")
    else:
        LR = np.linalg.cholesky(R)
        noise = rng.standard_normal((T, d)) @ LR.T
    R_t = np.tile(R, (T, 1, 1))
    for (a, z, f) in cfg.high_variance_intervals:
        noise[a:z] *= np.sqrt(f)
        R_t[a:z] = R * f

    y_pre = theta + b + u + c + noise
    mask = np.ones((T, d), dtype=bool)
    for (a, z) in cfg.missing.intervals:
        mask[a:z, :] = False
    for t in cfg.missing.samples:
        mask[t, :] = False
    for (t, j) in cfg.missing.elements:
        mask[t, j] = False
    obs = np.where(mask, y_pre, np.nan)
    ordinary = np.all(u == 0.0, axis=1) & np.all(c == 0.0, axis=1)

    gt = AdaptationGroundTruth(theta, b, u, c, noise, y_pre, ordinary, records)
    meta = {
        "schema_version": "p15-1", "phase": "P1.5", "is_synthetic": True,
        "seed": int(cfg.seed), "duration": T, "dt": dt, "feature_dim": d,
        "b_model": cfg.b_model, "ar1_phi": cfg.ar1_phi,
        "config_hash": config_fingerprint(cfg), "versions": version_info(),
    }
    return AdaptationDataset(np.arange(T, dtype=float) * dt, obs, mask, R_t, d, meta, gt)
