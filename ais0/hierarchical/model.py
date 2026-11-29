"""Hierarchical Gaussian generative model, dataset container, and synthetic generator.

Covariance conventions (P1.4 audit):
* ``residual_cov`` R is the STATIONARY marginal residual covariance in every
  noise path. For ``ar1_A`` the innovation covariance is derived as
  Q = R - A R A^T (validated PD). ``ar1_Q`` is an explicit innovation override
  and REQUIRES ``ar1_A``; the effective stationary covariance then differs from
  the requested R and is recorded as ``true_R`` / metadata.
* ``ar1_phi`` requires a diagonal R (use ``ar1_A = phi*I`` for correlated
  features). ``ar1_phi`` and ``ar1_A`` are mutually exclusive.
* ``heavy_tail_df`` combined with any AR(1) option is rejected: per-timestep
  t-scaling destroys the AR(1) correlation structure.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ais0.provenance import config_fingerprint, version_info

from ._numerics import (
    check_positive_definite,
    check_psd,
    locked_copy,
)

__all__ = [
    "HierarchicalConfig",
    "SpeakerSessionData",
    "HierarchicalDataset",
    "generate_hierarchical_dataset",
]


def _lock(a, dtype=float):
    arr = np.array(a, dtype=dtype, copy=True)
    arr.flags.writeable = False
    return arr


def _as_cov_matrix(val: Any, d: int, name: str, *, allow_psd: bool = False) -> np.ndarray:
    arr = np.asarray(val, dtype=float)
    if arr.ndim == 0:
        if d != 1:
            raise ValueError(f"{name}: scalar provided for d={d}")
        arr = arr.reshape((1, 1))
    elif arr.ndim == 1:
        if arr.shape != (d,):
            raise ValueError(f"{name}: 1-D vector must have shape ({d},), got {arr.shape}")
        arr = np.diag(arr)
    if arr.shape != (d, d):
        raise ValueError(f"{name}: expected shape ({d}, {d}), got {arr.shape}")
    if allow_psd:
        return locked_copy(check_psd(arr), name)
    return locked_copy(check_positive_definite(arr), name)


def _offdiag_significant(M: np.ndarray) -> bool:
    scale = float(np.max(np.abs(M))) if M.size else 0.0
    off = M - np.diag(np.diag(M))
    return bool(np.max(np.abs(off)) > 1e-12 * max(scale, 1e-300)) if M.size else False


@dataclass
class HierarchicalConfig:
    """Configuration for a hierarchical speaker-baseline model/experiment.

    y_{sji} = mu + a_s + w_{sj} + eps_{sji}, mutually independent levels.
    ``obs_per_session`` may be an int, a flat list (per-speaker when len==S,
    else per-session when len==J_s), or a nested list [s][j]. When S == J_s a
    flat list is interpreted as per-speaker (documented precedence).
    """

    feature_dim: int = 1
    population_mean: Optional[Sequence[float]] = None
    between_speaker_cov: Optional[Any] = None
    within_session_cov: Optional[Any] = None
    residual_cov: Optional[Any] = None
    covariance_structure: str = "full"
    n_speakers: int = 30
    sessions_per_speaker: Any = 5
    obs_per_session: Any = 10
    ar1_phi: Optional[float] = None
    ar1_A: Optional[np.ndarray] = None
    ar1_Q: Optional[np.ndarray] = None
    missing_rate: float = 0.0
    heavy_tail_df: Optional[float] = None
    outlier_session_prob: float = 0.0
    outlier_session_scale: float = 5.0
    seed: int = 20261128

    def __post_init__(self) -> None:
        if isinstance(self.feature_dim, (bool, np.bool_)):
            raise ValueError("feature_dim must be an integer, got boolean")
        self.feature_dim = int(self.feature_dim)
        if self.feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {self.feature_dim}")
        if isinstance(self.n_speakers, (bool, np.bool_)):
            raise ValueError("n_speakers must be an integer, got boolean")
        self.n_speakers = int(self.n_speakers)
        if self.n_speakers <= 0:
            raise ValueError(f"n_speakers must be positive, got {self.n_speakers}")
        if self.covariance_structure not in ("full", "diagonal"):
            raise ValueError(
                f"covariance_structure must be 'full' or 'diagonal', got {self.covariance_structure!r}"
            )
        if not (0.0 <= float(self.missing_rate) < 1.0):
            raise ValueError(f"missing_rate must be in [0, 1), got {self.missing_rate}")
        if self.heavy_tail_df is not None and float(self.heavy_tail_df) <= 0.0:
            raise ValueError(f"heavy_tail_df must be > 0, got {self.heavy_tail_df}")
        if not (0.0 <= float(self.outlier_session_prob) <= 1.0):
            raise ValueError(f"outlier_session_prob must be in [0, 1], got {self.outlier_session_prob}")
        if float(self.outlier_session_scale) <= 0.0:
            raise ValueError(f"outlier_session_scale must be > 0, got {self.outlier_session_scale}")
        self._validate_ar1()
        if (self.ar1_phi is not None and self.residual_cov is not None
                and self.covariance_structure == "full"):
            _R = _as_cov_matrix(self.residual_cov, self.feature_dim, "residual_cov")
            if _offdiag_significant(_R):
                raise ValueError(
                    "ar1_phi requires a diagonal residual_cov; use ar1_A = phi*I"
                )

    def _validate_ar1(self) -> None:
        from ais0.temporal import require_stable

        has_ar1 = (self.ar1_phi is not None) or (self.ar1_A is not None) or (self.ar1_Q is not None)
        if has_ar1 and self.heavy_tail_df is not None:
            raise ValueError(
                "heavy_tail_df cannot be combined with AR(1) noise: independent "
                "per-timestep t-scaling destroys the AR(1) correlation structure."
            )
        if self.ar1_phi is not None and self.ar1_A is not None:
            raise ValueError("ar1_phi and ar1_A are mutually exclusive; pass only one")
        if self.ar1_Q is not None and self.ar1_A is None:
            raise ValueError("ar1_Q requires ar1_A (no implicit default transition matrix)")
        if self.ar1_phi is not None:
            phi = float(self.ar1_phi)
            if not np.isfinite(phi) or abs(phi) >= 1.0:
                raise ValueError(f"ar1_phi must be finite with |phi| < 1, got {phi}")
        if self.ar1_A is not None:
            A = np.asarray(self.ar1_A, dtype=float)
            if A.shape != (self.feature_dim, self.feature_dim):
                raise ValueError(f"ar1_A shape {A.shape} != ({self.feature_dim}, {self.feature_dim})")
            require_stable(A, name="ar1_A")
        if self.ar1_Q is not None:
            Q = np.asarray(self.ar1_Q, dtype=float)
            if Q.shape != (self.feature_dim, self.feature_dim):
                raise ValueError(f"ar1_Q shape {Q.shape} != ({self.feature_dim}, {self.feature_dim})")
            check_positive_definite(Q)

    def normalized_params(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return validated (mu, B, W, R); B and W may be PSD (zero components)."""
        d = self.feature_dim
        if self.population_mean is None:
            mu = np.zeros(d, dtype=float)
        else:
            mu = np.asarray(self.population_mean, dtype=float).reshape((d,))
        if not np.all(np.isfinite(mu)):
            raise ValueError("population_mean must be finite")
        B_raw = np.eye(d, dtype=float) if self.between_speaker_cov is None else self.between_speaker_cov
        W_raw = 0.5 * np.eye(d, dtype=float) if self.within_session_cov is None else self.within_session_cov
        R_raw = 0.5 * np.eye(d, dtype=float) if self.residual_cov is None else self.residual_cov
        B = _as_cov_matrix(B_raw, d, "between_speaker_cov", allow_psd=True)
        W = _as_cov_matrix(W_raw, d, "within_session_cov", allow_psd=True)
        R = _as_cov_matrix(R_raw, d, "residual_cov", allow_psd=False)
        if self.covariance_structure == "diagonal":
            B = locked_copy(np.diag(np.diag(B)), "B_diag")
            W = locked_copy(np.diag(np.diag(W)), "W_diag")
            R = locked_copy(np.diag(np.diag(R)), "R_diag")
        if self.ar1_phi is not None and _offdiag_significant(R):
            raise ValueError(
                "ar1_phi requires a diagonal residual_cov (per-dimension independent "
                "AR(1)); use ar1_A = phi*I for correlated features."
            )
        return locked_copy(mu, "mu"), B, W, R


@dataclass
class SpeakerSessionData:
    """Observations and masks for a single speaker across sessions."""

    speaker_id: str
    sessions: List[np.ndarray]
    valid_masks: List[np.ndarray]
    obs_covariances: Optional[List[np.ndarray]] = None
    true_baseline: Optional[np.ndarray] = None
    true_speaker_effect: Optional[np.ndarray] = None
    true_session_effects: Optional[List[np.ndarray]] = None
    outlier_sessions: Optional[List[bool]] = None

    def total_observations(self) -> int:
        return sum(int(s.shape[0]) for s in self.sessions)

    def n_sessions(self) -> int:
        return len(self.sessions)


@dataclass
class HierarchicalDataset:
    """Container for hierarchical speaker-session observations and ground truth."""

    speakers: List[SpeakerSessionData]
    feature_dim: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    true_population_mean: Optional[np.ndarray] = None
    true_B: Optional[np.ndarray] = None
    true_W: Optional[np.ndarray] = None
    true_R: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.feature_dim = int(self.feature_dim)
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        for sp in self.speakers:
            for idx, (y_sj, m_sj) in enumerate(zip(sp.sessions, sp.valid_masks)):
                y_arr = np.asarray(y_sj, dtype=float)
                m_arr = np.asarray(m_sj, dtype=bool)
                if y_arr.ndim != 2 or y_arr.shape[1] != self.feature_dim:
                    raise ValueError(
                        f"speaker {sp.speaker_id} session {idx}: expected shape (*, {self.feature_dim}), got {y_arr.shape}"
                    )
                if m_arr.shape != y_arr.shape:
                    raise ValueError(
                        f"speaker {sp.speaker_id} session {idx}: valid_mask shape {m_arr.shape} != y shape {y_arr.shape}"
                    )
            sp.sessions = [_lock(s) for s in sp.sessions]
            sp.valid_masks = [_lock(m, dtype=bool) for m in sp.valid_masks]
            if sp.true_baseline is not None:
                sp.true_baseline = _lock(sp.true_baseline)
            if sp.true_speaker_effect is not None:
                sp.true_speaker_effect = _lock(sp.true_speaker_effect)
            if sp.true_session_effects is not None:
                sp.true_session_effects = [_lock(w) for w in sp.true_session_effects]
        for name in ("true_population_mean", "true_B", "true_W", "true_R"):
            val = getattr(self, name)
            if val is not None:
                setattr(self, name, _lock(val))

    @property
    def n_speakers(self) -> int:
        return len(self.speakers)

    def get_observations_view(self) -> List[Dict[str, Any]]:
        """Defensive read-only copies of speaker/session observations and masks."""
        view: List[Dict[str, Any]] = []
        for sp in self.speakers:
            view.append(
                {
                    "speaker_id": sp.speaker_id,
                    "sessions": [_lock(s) for s in sp.sessions],
                    "valid_masks": [_lock(m, dtype=bool) for m in sp.valid_masks],
                }
            )
        return view


def _resolve_session_counts(cfg: HierarchicalConfig) -> Tuple[List[int], List[List[int]]]:
    S = cfg.n_speakers
    if isinstance(cfg.sessions_per_speaker, int):
        j_counts = [int(cfg.sessions_per_speaker)] * S
    else:
        j_counts = [int(x) for x in cfg.sessions_per_speaker]
    if len(j_counts) != S:
        raise ValueError(f"sessions_per_speaker length {len(j_counts)} != n_speakers {S}")
    for s_idx, j_cnt in enumerate(j_counts):
        if j_cnt <= 0:
            raise ValueError(f"speaker {s_idx} has non-positive session count {j_cnt}")
    n_grid: List[List[int]] = []
    for s_idx, j_cnt in enumerate(j_counts):
        if isinstance(cfg.obs_per_session, int):
            row_n = [int(cfg.obs_per_session)] * j_cnt
        elif (
            isinstance(cfg.obs_per_session, (list, tuple))
            and len(cfg.obs_per_session) == S
            and isinstance(cfg.obs_per_session[s_idx], (list, tuple))
        ):
            row_n = [int(x) for x in cfg.obs_per_session[s_idx]]
            if len(row_n) != j_cnt:
                raise ValueError(f"obs_per_session[{s_idx}] length {len(row_n)} != {j_cnt}")
        else:
            flat = [int(x) for x in cfg.obs_per_session]
            if len(flat) == S:
                row_n = [flat[s_idx]] * j_cnt
            elif len(flat) == j_cnt:
                row_n = flat
            else:
                raise ValueError(f"incompatible obs_per_session specification for speaker {s_idx}")
        for n_val in row_n:
            if n_val <= 0:
                raise ValueError(f"obs_per_session must be positive, got {n_val}")
        n_grid.append(row_n)
    return j_counts, n_grid


def _resolve_ar1_process(d, R, ar1_phi, ar1_A, ar1_Q):
    """Return (MultivariateAR1, stationary_P) or None. R is stationary unless Q overrides."""
    from ais0.temporal import MultivariateAR1, lyapunov_solve, require_stable

    if ar1_A is None and ar1_Q is None:
        return None
    if ar1_Q is not None and ar1_A is None:
        raise ValueError("ar1_Q requires ar1_A")
    if ar1_phi is not None and ar1_A is not None:
        raise ValueError("ar1_phi and ar1_A are mutually exclusive")
    A_mat = np.asarray(ar1_A, dtype=float) if ar1_A is not None else np.eye(d) * float(ar1_phi)
    require_stable(A_mat, name="ar1_A")
    if ar1_Q is not None:
        Q_mat = check_positive_definite(np.asarray(ar1_Q, dtype=float))
        P = lyapunov_solve(A_mat, Q_mat)
    else:
        P = R
        Q_mat = R - A_mat @ R @ A_mat.T
        Q_mat = check_positive_definite(0.5 * (Q_mat + Q_mat.T))
    return MultivariateAR1(A_mat, Q_mat), P


def _sample_noise_session(n_obs, d, R, rng, *, ar1_phi=None, ar1_A=None, ar1_Q=None,
                          heavy_tail_df=None):
    """Sample observation-level noise eps_{sji} of shape (n_obs, d)."""
    resolved = _resolve_ar1_process(d, R, ar1_phi, ar1_A, ar1_Q)
    if resolved is not None:
        proc, _ = resolved
        return proc.sample(n_obs, rng, init="stationary")
    if ar1_phi is not None:
        from ais0.temporal import ScalarAR1

        cols = []
        for j in range(d):
            s_proc = ScalarAR1(phi=float(ar1_phi), stationary_variance=float(R[j, j]))
            cols.append(s_proc.sample(n_obs, rng, init="stationary"))
        return np.column_stack(cols)
    L_R = np.linalg.cholesky(R)
    eps = rng.standard_normal((n_obs, d)) @ L_R.T
    if heavy_tail_df is not None:
        nu = float(heavy_tail_df)
        chi2 = rng.chisquare(nu, size=(n_obs, 1))
        eps = eps * np.sqrt(nu / chi2)
    return eps


def generate_hierarchical_dataset(config: Optional[HierarchicalConfig] = None) -> HierarchicalDataset:
    """Generate a synthetic hierarchical dataset (deep-copies caller config)."""
    cfg = copy.deepcopy(HierarchicalConfig() if config is None else config)
    mu, B, W, R = cfg.normalized_params()
    d = cfg.feature_dim
    rng = np.random.default_rng(int(cfg.seed))
    j_counts, n_grid = _resolve_session_counts(cfg)
    L_B = np.linalg.cholesky(B + 1e-15 * np.eye(d))
    L_W = np.linalg.cholesky(W + 1e-15 * np.eye(d))

    resolved = _resolve_ar1_process(d, R, cfg.ar1_phi, cfg.ar1_A, cfg.ar1_Q)
    R_effective = resolved[1] if resolved is not None else R

    speakers: List[SpeakerSessionData] = []
    for s_idx in range(cfg.n_speakers):
        a_s = L_B @ rng.standard_normal(d)
        theta_s = mu + a_s
        sess_list: List[np.ndarray] = []
        mask_list: List[np.ndarray] = []
        w_true_list: List[np.ndarray] = []
        outlier_flags: List[bool] = []
        for j_idx in range(j_counts[s_idx]):
            n_obs = n_grid[s_idx][j_idx]
            w_sj = L_W @ rng.standard_normal(d)
            is_outlier = bool(cfg.outlier_session_prob > 0.0 and rng.random() < float(cfg.outlier_session_prob))
            if is_outlier:
                w_sj = w_sj * float(cfg.outlier_session_scale)
            eps_sji = _sample_noise_session(
                n_obs, d, R, rng,
                ar1_phi=cfg.ar1_phi, ar1_A=cfg.ar1_A, ar1_Q=cfg.ar1_Q,
                heavy_tail_df=cfg.heavy_tail_df,
            )
            y_full = theta_s[None, :] + w_sj[None, :] + eps_sji
            if cfg.missing_rate > 0.0:
                valid = rng.random((n_obs, d)) >= float(cfg.missing_rate)
                if not np.any(valid):
                    valid[0, 0] = True
            else:
                valid = np.ones((n_obs, d), dtype=bool)
            sess_list.append(np.where(valid, y_full, np.nan))
            mask_list.append(valid)
            w_true_list.append(w_sj)
            outlier_flags.append(is_outlier)
        speakers.append(
            SpeakerSessionData(
                speaker_id=f"spk_{s_idx:03d}",
                sessions=sess_list,
                valid_masks=mask_list,
                true_baseline=theta_s,
                true_speaker_effect=a_s,
                true_session_effects=w_true_list,
                outlier_sessions=outlier_flags,
            )
        )
    meta: Dict[str, Any] = {
        "phase": "P1.4",
        "is_synthetic": True,
        "seed": int(cfg.seed),
        "feature_dim": d,
        "n_speakers": cfg.n_speakers,
        "covariance_structure": cfg.covariance_structure,
        "config_hash": config_fingerprint(cfg),
        "versions": version_info(),
        "assumptions": {
            "random_effects_mutually_independent": True,
            "session_and_residual_separated": True,
            "ar1_temporal_noise": cfg.ar1_phi is not None or cfg.ar1_A is not None,
            "ar1_Q_override": cfg.ar1_Q is not None,
            "residual_cov_is_stationary": True,
            "heavy_tail_df": cfg.heavy_tail_df,
            "outlier_session_prob": float(cfg.outlier_session_prob),
            "outlier_session_scale": float(cfg.outlier_session_scale),
        },
    }
    return HierarchicalDataset(
        speakers=speakers,
        feature_dim=d,
        metadata=meta,
        true_population_mean=mu,
        true_B=B,
        true_W=W,
        true_R=R_effective,
    )
