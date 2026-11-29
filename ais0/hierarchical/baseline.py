"""Bayesian speaker-baseline estimation, shrinkage, session handling, and AR(1) GLS.

Covariance contract: R is the STATIONARY residual covariance. B and W may be
PSD (zero components); they are minimally regularized with a recorded
RegularizationInfo. Missing dimensions are filled with the prior mean at a
scale-aware huge variance (documented approximation, recorded in notes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from ._numerics import (
    RegularizationInfo,
    check_positive_definite,
    check_psd,
    ensure_spd_with_report,
    locked_copy,
    require_symmetric,
    solve_spd,
)
from .model import SpeakerSessionData, _offdiag_significant, _resolve_ar1_process

__all__ = [
    "SpeakerPosteriorEstimate",
    "SpeakerBaselineEstimator",
    "session_mean_variance_given_speaker",
    "naive_pooled_variance_over_n",
    "scalar_shrinkage_weight",
    "scalar_shrinkage_posterior",
]


def session_mean_variance_given_speaker(W: float, R: float, n_sj: int) -> float:
    """Var(y_bar_{sj} | a_s) = W + R / n_{sj}."""
    if int(n_sj) <= 0:
        raise ValueError("n_sj must be positive")
    if float(W) < 0.0 or float(R) < 0.0:
        raise ValueError("W and R must be non-negative")
    return float(W) + float(R) / float(n_sj)


def naive_pooled_variance_over_n(W: float, R: float, n_sj: int) -> float:
    """Common misconception reference: (W + R) / n_{sj} (wrong when W > 0, n > 1)."""
    if int(n_sj) <= 0:
        raise ValueError("n_sj must be positive")
    if float(W) < 0.0 or float(R) < 0.0:
        raise ValueError("W and R must be non-negative")
    return (float(W) + float(R)) / float(n_sj)


def scalar_shrinkage_weight(B: float, V_s: float) -> float:
    """lambda_s = B / (B + V_s)."""
    B_f, V_f = float(B), float(V_s)
    if B_f < 0.0 or V_f <= 0.0:
        raise ValueError(f"invalid variances for shrinkage weight: B={B_f}, V_s={V_f}")
    return B_f / (B_f + V_f)


def scalar_shrinkage_posterior(mu: float, B: float, y_bar_s: float, V_s: float) -> Tuple[float, float, float]:
    """Reference scalar posterior mean m_s, variance P_s, weight lambda_s."""
    lam = scalar_shrinkage_weight(B, V_s)
    m_s = float(mu) + lam * (float(y_bar_s) - float(mu))
    P_s = 0.0 if B == 0.0 else 1.0 / (1.0 / float(B) + 1.0 / float(V_s))
    return float(m_s), float(P_s), float(lam)


@dataclass
class SpeakerPosteriorEstimate:
    """Posterior estimate for theta_s = mu + a_s."""

    speaker_id: str
    posterior_mean: np.ndarray
    posterior_cov: np.ndarray
    shrinkage_matrix: np.ndarray
    aggregate_mean: np.ndarray
    aggregate_cov: np.ndarray
    covariance_source: str
    estimator_mode: str
    notes: Tuple[str, ...] = ()


class SpeakerBaselineEstimator:
    """Bayesian estimator for theta_s = mu + a_s with explicit covariance provenance."""

    def __init__(
        self,
        population_mean: Any,
        between_speaker_cov: Any,
        within_session_cov: Any,
        residual_cov: Any,
        *,
        covariance_source: str = "known",
        ar1_phi: Optional[float] = None,
        ar1_A: Optional[np.ndarray] = None,
        ar1_Q: Optional[np.ndarray] = None,
    ) -> None:
        if covariance_source not in ("known", "estimated", "approximated"):
            raise ValueError(
                f"covariance_source must be 'known', 'estimated', or 'approximated', got {covariance_source!r}"
            )
        self.covariance_source = covariance_source
        mu_arr = np.asarray(population_mean, dtype=float)
        if mu_arr.ndim == 0:
            mu_arr = mu_arr.reshape((1,))
        if mu_arr.ndim != 1 or mu_arr.size == 0 or not np.all(np.isfinite(mu_arr)):
            raise ValueError("population_mean must be a finite 1-D vector")
        d = mu_arr.shape[0]
        self.d = d
        self.mu = locked_copy(mu_arr, "population_mean")
        self.regularization_records = {}
        self._init_notes: List[str] = []

        def _prep(val, nm, allow_zero):
            arr = np.asarray(val, dtype=float)
            if arr.ndim == 0 and d == 1:
                arr = arr.reshape((1, 1))
            elif arr.ndim == 1 and arr.shape == (d,):
                arr = np.diag(arr)
            if arr.shape != (d, d):
                raise ValueError(f"{nm}: expected shape ({d}, {d}), got {arr.shape}")
            if allow_zero:
                validated, info = ensure_spd_with_report(
                    check_psd(arr), name=nm, min_jitter=1e-12, max_cond=None
                )
                self.regularization_records[nm] = info
                if info.applied:
                    self._init_notes.append(f"{nm}_regularized_to_spd")
                return locked_copy(validated, nm)
            return locked_copy(check_positive_definite(arr), nm)

        self.B = _prep(between_speaker_cov, "between_speaker_cov", True)
        self.W = _prep(within_session_cov, "within_session_cov", True)
        self.R = _prep(residual_cov, "residual_cov", False)

        if ar1_phi is not None and ar1_A is not None:
            raise ValueError("ar1_phi and ar1_A are mutually exclusive")
        if ar1_Q is not None and ar1_A is None:
            raise ValueError("ar1_Q requires ar1_A (no implicit default transition)")
        if ar1_phi is not None:
            phi = float(ar1_phi)
            if not np.isfinite(phi) or abs(phi) >= 1.0:
                raise ValueError(f"ar1_phi must satisfy |phi| < 1, got {phi}")
            if _offdiag_significant(self.R):
                raise ValueError("ar1_phi requires diagonal residual_cov; use ar1_A = phi*I")
        self.ar1_phi = None if ar1_phi is None else float(ar1_phi)
        self.ar1_A = None if ar1_A is None else np.asarray(ar1_A, dtype=float)
        self.ar1_Q = None if ar1_Q is None else np.asarray(ar1_Q, dtype=float)
        self.use_ar1 = (self.ar1_phi is not None) or (self.ar1_A is not None)
        self._ar1 = _resolve_ar1_process(d, self.R, self.ar1_phi, self.ar1_A, self.ar1_Q)
        self._v_missing = 1e12 * max(
            1.0, float(np.max(np.diag(self.R))), float(np.max(np.diag(self.B)))
        )
        self._sigma_cache = {}

    @classmethod
    def fit_population(cls, population_mean, between_speaker_cov, within_session_cov,
                       residual_cov, *, covariance_source="known", ar1_phi=None,
                       ar1_A=None, ar1_Q=None) -> "SpeakerBaselineEstimator":
        return cls(population_mean, between_speaker_cov, within_session_cov, residual_cov,
                   covariance_source=covariance_source, ar1_phi=ar1_phi, ar1_A=ar1_A, ar1_Q=ar1_Q)

    def _scalar_sigma(self, j: int, T: int) -> np.ndarray:
        from ais0.temporal import ScalarAR1

        key = ("scalar", j, T)
        if key not in self._sigma_cache:
            proc = ScalarAR1(phi=float(self.ar1_phi), stationary_variance=float(self.R[j, j]))
            self._sigma_cache[key] = proc.joint_covariance(T)
        return self._sigma_cache[key]

    def _matrix_sigma(self, T: int) -> np.ndarray:
        key = ("matrix", T)
        if key not in self._sigma_cache:
            self._sigma_cache[key] = self._ar1[0].joint_covariance(T)
        return self._sigma_cache[key]

    def _session_gls_or_mean(self, y_sj, m_sj) -> Tuple[np.ndarray, np.ndarray, str, List[str]]:
        y = np.asarray(y_sj, dtype=float)
        m = np.asarray(m_sj, dtype=bool)
        d = self.d
        notes: List[str] = []
        full_valid = np.all(m, axis=1) & np.all(np.isfinite(y), axis=1)

        if not self.use_ar1:
            if np.any(full_valid):
                rows = y[full_valid]
                return np.mean(rows, axis=0), self.R / float(rows.shape[0]), "iid_session_mean", notes
            est = np.zeros(d)
            cov_diag = np.zeros(d)
            for j in range(d):
                col = m[:, j] & np.isfinite(y[:, j])
                cnt = int(np.sum(col))
                if cnt == 0:
                    est[j] = self.mu[j]
                    cov_diag[j] = self._v_missing
                    notes.append("missing_dim_prior_fill")
                else:
                    est[j] = float(np.mean(y[col, j]))
                    cov_diag[j] = float(self.R[j, j]) / float(cnt)
            notes.append("partial_dim_mean_diagonal_cov_approx")
            return est, np.diag(cov_diag), "partial_dim_mean", notes

        if self._ar1 is not None:
            T_len = y.shape[0]
            obs_idx = np.flatnonzero(full_valid)
            if obs_idx.size == 0:
                return self.mu.copy(), self._v_missing * np.eye(d), "ar1_no_valid_rows", ["ar1_no_valid_rows"]
            Sigma_full = self._matrix_sigma(T_len)
            sel = np.concatenate([np.arange(int(t) * d, (int(t) + 1) * d) for t in obs_idx])
            Sigma_obs = Sigma_full[np.ix_(sel, sel)]
            k = int(obs_idx.size)
            y_vec = y[obs_idx].reshape(-1)
            X = np.tile(np.eye(d), (k, 1))
            Xt_Sinv = X.T @ solve_spd(Sigma_obs, np.eye(k * d))
            cov_gls = solve_spd(Xt_Sinv @ X, np.eye(d))
            mean_gls = cov_gls @ (Xt_Sinv @ y_vec)
            return mean_gls, require_symmetric(0.5 * (cov_gls + cov_gls.T), rtol=1e-8), "ar1_multivariate_gls", notes

        T_len = y.shape[0]
        est_vec = np.zeros(d)
        var_diag = np.zeros(d)
        for j in range(d):
            sub = np.flatnonzero(m[:, j] & np.isfinite(y[:, j]))
            if sub.size == 0:
                est_vec[j] = self.mu[j]
                var_diag[j] = self._v_missing
                notes.append("missing_dim_prior_fill")
                continue
            S_sub = self._scalar_sigma(j, T_len)[np.ix_(sub, sub)]
            ones = np.ones(sub.size)
            Sinv_1 = solve_spd(S_sub, ones)
            denom = float(ones @ Sinv_1)
            est_vec[j] = float(ones @ solve_spd(S_sub, y[sub, j])) / denom
            var_diag[j] = 1.0 / denom
        return est_vec, np.diag(var_diag), "ar1_scalar_gls", notes

    def estimate_speaker(self, speaker_data: SpeakerSessionData) -> SpeakerPosteriorEstimate:
        d = self.d
        B_inv = solve_spd(self.B, np.eye(d))
        prec_theta = B_inv.copy()
        rhs_theta = B_inv @ self.mu
        modes: List[str] = []
        notes: List[str] = list(self._init_notes)
        n_sess = 0
        for y_sj, m_sj in zip(speaker_data.sessions, speaker_data.valid_masks):
            y_bar, V_obs, mode, snotes = self._session_gls_or_mean(y_sj, m_sj)
            modes.append(mode)
            notes.extend(snotes)
            V_sj = require_symmetric(self.W + V_obs, rtol=1e-8)
            prec_sj = solve_spd(V_sj, np.eye(d))
            prec_theta += prec_sj
            rhs_theta += prec_sj @ y_bar
            n_sess += 1
        P_s = require_symmetric(solve_spd(prec_theta, np.eye(d)), rtol=1e-8)
        m_s = P_s @ rhs_theta

        obs_prec = 0.5 * ((prec_theta - B_inv) + (prec_theta - B_inv).T)
        if n_sess == 0:
            V_s = self.B.copy()
            y_bar_s = self.mu.copy()
            notes.append("prior_only")
        else:
            eig, U = np.linalg.eigh(obs_prec)
            floor = 1e-12 * max(float(eig[-1]), 1e-300)
            if float(eig[0]) <= floor:
                notes.append("aggregate_eigenfloor_applied")
            eig = np.maximum(eig, floor)
            V_s = (U * (1.0 / eig)) @ U.T
            V_s = 0.5 * (V_s + V_s.T)
            y_bar_s = V_s @ (rhs_theta - B_inv @ self.mu)
        shrink_mat = self.B @ solve_spd(self.B + V_s, np.eye(d))
        if self.regularization_records and any(
            isinstance(r, RegularizationInfo) and r.applied for r in self.regularization_records.values()
        ):
            modes.append("cov_regularized")
        return SpeakerPosteriorEstimate(
            speaker_id=speaker_data.speaker_id,
            posterior_mean=locked_copy(m_s, "posterior_mean"),
            posterior_cov=locked_copy(P_s, "posterior_cov"),
            shrinkage_matrix=locked_copy(shrink_mat, "shrinkage_matrix"),
            aggregate_mean=locked_copy(y_bar_s, "aggregate_mean"),
            aggregate_cov=locked_copy(V_s, "aggregate_cov"),
            covariance_source=self.covariance_source,
            estimator_mode="+".join(sorted(set(modes))) if modes else "prior_only",
            notes=tuple(sorted(set(notes))),
        )

    def posterior_mean(self, speaker_data):
        return self.estimate_speaker(speaker_data).posterior_mean

    def posterior_covariance(self, speaker_data):
        return self.estimate_speaker(speaker_data).posterior_cov

    def credible_interval(self, speaker_data, level: float = 0.95):
        if not (0.0 < float(level) < 1.0):
            raise ValueError(f"credible interval level must be in (0, 1), got {level}")
        z = _norm_ppf(0.5 * (1.0 + float(level)))
        est = self.estimate_speaker(speaker_data)
        sd = np.sqrt(np.maximum(np.diag(est.posterior_cov), 0.0))
        return est.posterior_mean - z * sd, est.posterior_mean + z * sd


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam, ~1.15e-9)."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    dd = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
          3.754408661907416e00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = np.sqrt(-2.0 * np.log(p))
        return float(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((dd[0]*q+dd[1])*q+dd[2])*q+dd[3])*q+1.0)
    if p > phigh:
        q = np.sqrt(-2.0 * np.log(1.0 - p))
        return float(-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((dd[0]*q+dd[1])*q+dd[2])*q+dd[3])*q+1.0))
    q = p - 0.5
    r = q * q
    return float((((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0))
