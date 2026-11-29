"""Variance-component estimation (MoM, exact-EM ML, exact-EM REML) and a robust
speaker-level IRLS approximation.

Likelihood contract: ``log_likelihood`` is the FULL-data marginal Gaussian
log-likelihood (session means + within-session residual scatter). For
``method='reml'`` it is the restricted log-likelihood
l_R = l_full - 0.5*log|X^T Sigma^-1 X| (constant offset omitted), obtained by
EM with a flat prior on mu. ``ll_history`` records the objective per iteration
and is non-decreasing for exact EM.

Missing data: only fully observed rows enter the fit; partially observed rows
and empty sessions are counted and reported in ``notes`` (never silently).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ._numerics import (
    CovarianceError,
    RegularizationInfo,
    ensure_spd_with_report,
    locked_copy,
    solve_spd,
)
from .model import HierarchicalDataset

__all__ = ["VarianceFitResult", "VarianceComponentEstimator", "RobustHierarchicalEstimator"]


@dataclass
class VarianceFitResult:
    """Fitted parameters with convergence, boundary, and regularization diagnostics."""

    method: str
    covariance_structure: str
    population_mean: np.ndarray
    between_speaker_cov: np.ndarray
    within_session_cov: np.ndarray
    residual_cov: np.ndarray
    converged: bool
    n_iter: int
    log_likelihood: float
    boundary_flags: List[str] = field(default_factory=list)
    regularization_records: Dict[str, RegularizationInfo] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    ll_history: List[float] = field(default_factory=list)


def _complete_rows(y_sj, m_sj) -> np.ndarray:
    """Rows where EVERY dimension is valid and finite (honest contract)."""
    y = np.asarray(y_sj, dtype=float)
    m = np.asarray(m_sj, dtype=bool)
    good = np.all(m, axis=1) & np.all(np.isfinite(y), axis=1)
    return y[good]


def _row_counts(y_sj, m_sj) -> Tuple[int, int]:
    """(complete_rows, partial_rows)."""
    finite = np.asarray(m_sj, dtype=bool) & np.isfinite(np.asarray(y_sj, dtype=float))
    n_all = int(np.sum(np.all(finite, axis=1)))
    n_any = int(np.sum(np.any(finite, axis=1)))
    return n_all, n_any - n_all


class VarianceComponentEstimator:
    """Estimate (mu, B, W, R) under the hierarchical Gaussian model.

    'mom'  : ANOVA-style moment equations (approximate for unbalanced designs).
    'ml'   : exact EM on the full-data marginal likelihood.
    'reml' : exact EM with a flat prior on mu (restricted likelihood).
    """

    def __init__(self, method="reml", covariance_structure="full", max_iter=150,
                 tol=1e-7, min_component_var=1e-8, allow_regularize=True) -> None:
        method_l = method.lower()
        if method_l not in ("mom", "ml", "reml"):
            raise ValueError(f"unknown estimation method {method!r}; expected 'mom', 'ml', or 'reml'")
        if covariance_structure not in ("full", "diagonal"):
            raise ValueError(f"unknown covariance_structure {covariance_structure!r}")
        if int(max_iter) <= 0:
            raise ValueError("max_iter must be positive")
        if float(tol) <= 0.0:
            raise ValueError("tol must be positive")
        self.method = method_l
        self.covariance_structure = covariance_structure
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.min_component_var = float(min_component_var)
        self.allow_regularize = bool(allow_regularize)
        self.result_: Optional[VarianceFitResult] = None

    def _apply_structure(self, M):
        S = 0.5 * (np.asarray(M, dtype=float) + np.asarray(M, dtype=float).T)
        return np.diag(np.diag(S)) if self.covariance_structure == "diagonal" else S

    def _collect(self, dataset):
        """Per-speaker [(n_j, ybar_j, S_j)], plus partial/empty counters."""
        speakers = []
        partial = empty = 0
        for sp in dataset.speakers:
            stats = []
            for y_sj, m_sj in zip(sp.sessions, sp.valid_masks):
                n_all, n_part = _row_counts(y_sj, m_sj)
                partial += n_part
                rows = _complete_rows(y_sj, m_sj)
                if rows.shape[0] == 0:
                    empty += 1
                    continue
                ybar = rows.mean(axis=0)
                diff = rows - ybar
                stats.append((int(rows.shape[0]), ybar, diff.T @ diff))
            speakers.append(stats)
        return speakers, partial, empty

    def _mom_initial(self, dataset):
        d = dataset.feature_dim
        flags: List[str] = []
        sp_means, sp_counts, within_sq = [], [], []
        within_dof = 0
        all_obs = []
        sess_means_by_sp, sess_counts_by_sp = [], []
        for stats in self._collect(dataset)[0]:
            if not stats:
                continue
            s_means = [s[1] for s in stats]
            s_counts = [s[0] for s in stats]
            sess_means_by_sp.append(s_means)
            sess_counts_by_sp.append(s_counts)
            for n_j, ybar, S_j in stats:
                all_obs.append(np.tile(ybar, (n_j, 1)))
                if n_j > 1:
                    within_sq.append(S_j)
                    within_dof += n_j - 1
            sp_means.append(np.mean(np.stack(s_means), axis=0))
            sp_counts.append(s_counts)
        if not all_obs:
            raise ValueError("dataset contains no valid observations")
        mu_hat = np.mean(np.vstack(all_obs), axis=0)
        if within_dof > 0:
            R_hat = sum(within_sq) / float(within_dof)
        else:
            flags.append("R_unidentifiable_no_within_session_replicates")
            R_hat = 0.25 * np.eye(d)
        sess_diffs, sess_dof, mean_inv_n = [], 0, []
        for s_means, s_counts in zip(sess_means_by_sp, sess_counts_by_sp):
            J_s = len(s_means)
            sp_mean = np.mean(np.stack(s_means), axis=0)
            mean_inv_n.append(float(np.mean([1.0 / n for n in s_counts])))
            if J_s > 1:
                for m_vec in s_means:
                    dv = (m_vec - sp_mean)[:, None]
                    sess_diffs.append(dv @ dv.T)
                sess_dof += J_s - 1
        if sess_dof > 0:
            MS_session = sum(sess_diffs) / float(sess_dof)
            W_raw = MS_session - (float(np.mean(mean_inv_n)) if mean_inv_n else 1.0) * R_hat
        else:
            flags.append("W_unidentifiable_single_session_per_speaker")
            W_raw = 0.25 * np.eye(d)
        W_hat = self._apply_structure(W_raw)
        if float(np.min(np.linalg.eigvalsh(W_hat))) <= self.min_component_var:
            flags.append("W_near_zero_or_nonpositive_raw_estimate")
        if len(sp_means) > 1:
            sp_mat = np.stack(sp_means)
            centered = sp_mat - sp_mat.mean(axis=0, keepdims=True)
            MS_spk = (centered.T @ centered) / float(len(sp_means) - 1)
            avg_inv_J = float(np.mean([1.0 / len(sm) for sm in sess_means_by_sp]))
            avg_inv_Jn = float(np.mean([
                np.mean([1.0 / (len(sc) * n) for n in sc]) for sc in sess_counts_by_sp
            ]))
            B_raw = MS_spk - avg_inv_J * W_hat - avg_inv_Jn * R_hat
        else:
            flags.append("B_unidentifiable_single_speaker")
            B_raw = 0.5 * np.eye(d)
        B_hat = self._apply_structure(B_raw)
        if float(np.min(np.linalg.eigvalsh(B_hat))) <= self.min_component_var:
            flags.append("B_near_zero_or_nonpositive_raw_estimate")
        return mu_hat, B_hat, self._apply_structure(R_hat), W_hat, flags

    def _ll(self, dataset_stats, mu, B, W, R, reml: bool):
        """Full-data marginal ll (+ REML correction). Returns (ll, logdet_XtSinvX)."""
        d = len(mu)
        Rinv = solve_spd(R, np.eye(d))
        logdetR = 2.0 * float(np.sum(np.log(np.diag(np.linalg.cholesky(R)))))
        ll = 0.0
        XtSinvX = np.zeros((d, d))
        for stats in dataset_stats:
            if not stats:
                continue
            J = len(stats)
            Sigma = np.zeros((J * d, J * d))
            resid = np.zeros(J * d)
            for j, (n_j, ybar, S_j) in enumerate(stats):
                sl = slice(j * d, (j + 1) * d)
                resid[sl] = ybar - mu
                for k in range(J):
                    slk = slice(k * d, (k + 1) * d)
                    blk = B.copy()
                    if j == k:
                        blk = blk + W + R / float(n_j)
                    Sigma[sl, slk] = blk
                if n_j > 1:
                    ll += -0.5 * ((n_j - 1) * (d * np.log(2.0 * np.pi) + logdetR)
                                  + float(np.trace(Rinv @ S_j)))
            Sigma = 0.5 * (Sigma + Sigma.T)
            try:
                L = np.linalg.cholesky(Sigma)
            except np.linalg.LinAlgError as exc:
                raise CovarianceError("session-mean covariance not SPD during likelihood eval") from exc
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            sol = solve_spd(Sigma, resid)
            ll += -0.5 * (J * d * np.log(2.0 * np.pi) + logdet + float(resid @ sol))
            if reml:
                Xbar = np.tile(np.eye(d), (J, 1))
                XtSinvX += Xbar.T @ solve_spd(Sigma, Xbar)
        ld = 0.0
        if reml:
            ld = 2.0 * float(np.sum(np.log(np.diag(np.linalg.cholesky(0.5 * (XtSinvX + XtSinvX.T))))))
        return float(ll), ld

    def fit(self, dataset: HierarchicalDataset) -> VarianceFitResult:
        if not isinstance(dataset, HierarchicalDataset):
            raise TypeError("fit() expects a HierarchicalDataset")
        if dataset.feature_dim <= 0 or not dataset.speakers:
            raise ValueError("dataset must have positive feature_dim and at least one speaker")
        stats, n_partial, n_empty = self._collect(dataset)
        mu0, B0, R0, W0, flags = self._mom_initial(dataset)
        reg: Dict[str, RegularizationInfo] = {}
        B_cur, reg["B"] = ensure_spd_with_report(B0, name="B", min_jitter=self.min_component_var,
                                                 allow_regularize=self.allow_regularize)
        W_cur, reg["W"] = ensure_spd_with_report(W0, name="W", min_jitter=self.min_component_var,
                                                 allow_regularize=self.allow_regularize)
        R_cur, reg["R"] = ensure_spd_with_report(R0, name="R", min_jitter=self.min_component_var,
                                                 allow_regularize=self.allow_regularize)
        mu_cur = mu0.copy()
        notes: List[str] = []
        if n_partial:
            notes.append(f"partial_rows_dropped_from_variance_fit={n_partial}")
        if n_empty:
            notes.append(f"sessions_without_complete_rows_dropped={n_empty}")
        reml = self.method == "reml"
        if self.method == "mom":
            notes.append("closed-form ANOVA-style MoM; unbalanced designs use approximate corrections")
            ll, _ld = self._ll(stats, mu_cur, B_cur, W_cur, R_cur, reml=False)
            res = VarianceFitResult("mom", self.covariance_structure,
                                    locked_copy(mu_cur, "mu"), locked_copy(B_cur, "B"),
                                    locked_copy(W_cur, "W"), locked_copy(R_cur, "R"),
                                    True, 1, ll, flags, reg, notes, [ll])
            self.result_ = res
            return res
        notes.append("exact EM; reml uses flat prior on mu" if reml else "exact EM on full-data marginal likelihood")
        d = dataset.feature_dim
        S_count = len(dataset.speakers)
        N_sess = sum(len(s) for s in stats)
        N_obs = sum(n for s in stats for (n, _, _) in s)
        ll_prev, ld = self._ll(stats, mu_cur, B_cur, W_cur, R_cur, reml)
        ll_cur = ll_prev - 0.5 * ld
        history = [ll_cur]
        converged = False
        n_iter = 0
        I_d = np.eye(d)
        for it in range(1, self.max_iter + 1):
            n_iter = it
            B_inv = solve_spd(B_cur, I_d)
            W_inv = solve_spd(W_cur, I_d)
            R_inv = solve_spd(R_cur, I_d)
            per_sp = []
            Lam_mu = np.zeros((d, d))
            num_mu = np.zeros(d)
            for s_stats in stats:
                if not s_stats:
                    per_sp.append(None)
                    continue
                Q_s = np.zeros((d, d))
                rhs = np.zeros(d)
                P_js = []
                for n_j, ybar, _ in s_stats:
                    V_j = W_cur + R_cur / float(n_j)
                    P_j = solve_spd(V_j, I_d)
                    P_js.append(P_j)
                    Q_s += P_j
                    rhs += P_j @ ybar
                Vbar = solve_spd(Q_s, I_d)
                ybarbar = Vbar @ rhs
                Ppost = solve_spd(B_inv + Q_s, I_d)
                per_sp.append((Q_s, Vbar, ybarbar, Ppost, P_js))
                if reml:
                    M_inv = solve_spd(B_cur + Vbar, I_d)
                    Lam_mu += M_inv
                    num_mu += M_inv @ ybarbar
            if reml:
                cov_mu = solve_spd(Lam_mu, I_d)
                mu_next = cov_mu @ num_mu
            else:
                cov_mu = np.zeros((d, d))
                mu_next = mu_cur
            acc_B = np.zeros((d, d))
            acc_W = np.zeros((d, d))
            acc_R = np.zeros((d, d))
            mu_num = np.zeros(d)
            mu_den = 0.0
            for s_stats, pack in zip(stats, per_sp):
                if pack is None:
                    continue
                Q_s, Vbar, ybarbar, Ppost, P_js = pack
                if reml:
                    G = B_cur @ solve_spd(B_cur + Vbar, I_d)
                    m_a = G @ (ybarbar - mu_next)
                    cov_a = Ppost + G @ cov_mu @ G.T
                    cov_mu_a = Ppost + (I_d - G) @ cov_mu @ (I_d - G).T
                else:
                    rhs_a = np.zeros(d)
                    for (n_j, ybar, _), P_j in zip(s_stats, P_js):
                        rhs_a += P_j @ (ybar - mu_cur)
                    m_a = Ppost @ rhs_a
                    cov_a = Ppost
                    cov_mu_a = Ppost
                acc_B += np.outer(m_a, m_a) + cov_a
                mu_used = mu_next if reml else mu_cur
                for (n_j, ybar, S_j), P_j in zip(s_stats, P_js):
                    C_j = solve_spd(W_inv + float(n_j) * R_inv, I_d)
                    K_j = C_j @ (float(n_j) * R_inv)
                    r = ybar - mu_used - m_a
                    m_w = K_j @ r
                    acc_W += np.outer(m_w, m_w) + C_j + K_j @ cov_mu_a @ K_j.T
                    e = (I_d - K_j) @ r
                    acc_R += S_j + float(n_j) * (np.outer(e, e) + (I_d - K_j) @ cov_mu_a @ (I_d - K_j).T + C_j)
                    if not reml:
                        mu_num += float(n_j) * (ybar - m_a - m_w)
                        mu_den += float(n_j)
            if not reml:
                mu_next = mu_num / max(mu_den, 1.0)
            B_raw = self._apply_structure(acc_B / float(max(S_count, 1)))
            W_raw = self._apply_structure(acc_W / float(max(N_sess, 1)))
            R_raw = self._apply_structure(acc_R / float(max(N_obs, 1)))
            B_next, rB = ensure_spd_with_report(B_raw, name="B", min_jitter=self.min_component_var,
                                                allow_regularize=self.allow_regularize)
            W_next, rW = ensure_spd_with_report(W_raw, name="W", min_jitter=self.min_component_var,
                                                allow_regularize=self.allow_regularize)
            R_next, rR = ensure_spd_with_report(R_raw, name="R", min_jitter=self.min_component_var,
                                                allow_regularize=self.allow_regularize)
            reg = {"B": rB, "W": rW, "R": rR}
            ll_full, ld = self._ll(stats, mu_next, B_next, W_next, R_next, reml)
            ll_next = ll_full - 0.5 * ld
            history.append(ll_next)
            delta = max(float(np.linalg.norm(mu_next - mu_cur)),
                        float(np.linalg.norm(B_next - B_cur, ord="fro")),
                        float(np.linalg.norm(W_next - W_cur, ord="fro")),
                        float(np.linalg.norm(R_next - R_cur, ord="fro")))
            mu_cur, B_cur, W_cur, R_cur = mu_next, B_next, W_next, R_next
            if delta < self.tol and abs(ll_next - ll_cur) < self.tol:
                converged = True
                ll_cur = ll_next
                break
            ll_cur = ll_next
        for nm, arr in (("B", B_cur), ("W", W_cur), ("R", R_cur)):
            if float(np.min(np.linalg.eigvalsh(arr))) <= 10.0 * self.min_component_var:
                flags.append(f"{nm}_near_zero_at_fit")
        res = VarianceFitResult(self.method, self.covariance_structure,
                                locked_copy(mu_cur, "mu"), locked_copy(B_cur, "B"),
                                locked_copy(W_cur, "W"), locked_copy(R_cur, "R"),
                                converged, n_iter, float(ll_cur), flags, reg, notes, history)
        self.result_ = res
        return res


class RobustHierarchicalEstimator:
    """IRLS/Student-t approximation that downweights outlying SPEAKER-level means.

    W and R are frozen from a Gaussian REML initialization; observation-level
    outliers are NOT downweighted (documented limitation). Not a Gaussian MLE.
    """

    def __init__(self, nu=4.0, max_iter=80, tol=1e-6) -> None:
        if float(nu) <= 2.0:
            raise ValueError("nu must be > 2.0 for finite second moments")
        self.nu = float(nu)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, dataset: HierarchicalDataset) -> VarianceFitResult:
        init = VarianceComponentEstimator(method="reml", max_iter=50).fit(dataset)
        d = dataset.feature_dim
        mu = init.population_mean.copy()
        B = init.between_speaker_cov.copy()
        W = init.within_session_cov.copy()
        R = init.residual_cov.copy()
        I_d = np.eye(d)
        B, rB = ensure_spd_with_report(B, name="B_robust_init")
        sp_summaries = []
        for sp in dataset.speakers:
            stats = []
            for y_sj, m_sj in zip(sp.sessions, sp.valid_masks):
                rows = _complete_rows(y_sj, m_sj)
                if rows.shape[0]:
                    stats.append((int(rows.shape[0]), rows.mean(axis=0)))
            if not stats:
                continue
            Q = np.zeros((d, d))
            rhs = np.zeros(d)
            for n_j, ybar in stats:
                P_j = solve_spd(W + R / float(n_j), I_d)
                Q += P_j
                rhs += P_j @ ybar
            Vbar = solve_spd(Q, I_d)
            sp_summaries.append((Vbar, Vbar @ rhs))
        converged = False
        n_iter = 0
        for it in range(1, self.max_iter + 1):
            n_iter = it
            weights, means = [], []
            for Vbar, ybar in sp_summaries:
                V_marg, _ = ensure_spd_with_report(B + Vbar, name="V_marg")
                diff = ybar - mu
                d2 = float(diff @ solve_spd(V_marg, diff))
                weights.append((self.nu + d) / (self.nu + max(d2, 0.0)))
                means.append(ybar)
            if not means:
                break
            w = np.asarray(weights)
            S_arr = np.stack(means)
            mu_next = np.sum(w[:, None] * S_arr, axis=0) / np.sum(w)
            centered = S_arr - mu_next
            B_raw = (centered.T @ (w[:, None] * centered)) / max(float(np.sum(w)) - 1.0, 1.0)
            B_next, rB = ensure_spd_with_report(B_raw, name="B_robust")
            delta = float(np.linalg.norm(mu_next - mu)) + float(np.linalg.norm(B_next - B, ord="fro"))
            mu, B = mu_next, B_next
            if delta < self.tol:
                converged = True
                break
        reg = {"B": rB,
               "W": init.regularization_records.get("W", RegularizationInfo(False, 0.0, 0.0, 0.0, 0.0, "from_reml")),
               "R": init.regularization_records.get("R", RegularizationInfo(False, 0.0, 0.0, 0.0, 0.0, "from_reml"))}
        return VarianceFitResult(
            method=f"robust_student_t(nu={self.nu})", covariance_structure="full",
            population_mean=locked_copy(mu, "mu_robust"),
            between_speaker_cov=locked_copy(B, "B_robust"),
            within_session_cov=locked_copy(W, "W_robust"),
            residual_cov=locked_copy(R, "R_robust"),
            converged=converged, n_iter=n_iter, log_likelihood=float("nan"),
            boundary_flags=list(init.boundary_flags), regularization_records=reg,
            notes=["APPROXIMATED/ROBUST: downweights speaker-level means only; W,R frozen from Gaussian REML init; not a Gaussian MLE"],
        )
