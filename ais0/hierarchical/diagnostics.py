"""ICCs, effective information, identifiability reports, calibration, and P1.4 experiments."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np

from ._numerics import condition_number_spd, require_symmetric
from .baseline import SpeakerBaselineEstimator
from .model import HierarchicalConfig, HierarchicalDataset, SpeakerSessionData, generate_hierarchical_dataset
from .variance import RobustHierarchicalEstimator, VarianceComponentEstimator

__all__ = [
    "HierarchicalDiagnostics",
    "run_p14_experiments",
]


def _trace_of(x, d):
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        return float(a)
    if a.ndim == 1:
        return float(np.sum(a))
    return float(np.trace(a))


class HierarchicalDiagnostics:
    """Diagnostic suite for hierarchical speaker baseline models."""

    @staticmethod
    def calculate_icc(
        B: Any,
        W: Any,
        R: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Calculate session-level ICC = B/(B+W) and observation-level ICC = B/(B+W+R).

        For d > 1, reports per-dimension arrays and trace summaries while explicitly
        noting that a single scalar ICC is not sufficient when covariance matrices
        are anisotropic or correlated across features.
        """
        B_arr = np.asarray(B, dtype=float)
        W_arr = np.asarray(W, dtype=float)
        if B_arr.ndim == 0:
            B_arr = B_arr.reshape((1, 1))
        if W_arr.ndim == 0:
            W_arr = W_arr.reshape((1, 1))
        if B_arr.ndim == 1:
            B_arr = np.diag(B_arr)
        if W_arr.ndim == 1:
            W_arr = np.diag(W_arr)

        d = B_arr.shape[0]
        b_diag = np.maximum(np.diag(B_arr), 0.0)
        w_diag = np.maximum(np.diag(W_arr), 0.0)
        denom_sess = b_diag + w_diag
        icc_session_per_dim = np.where(denom_sess > 0.0, b_diag / np.maximum(denom_sess, 1e-30), 0.0)
        tr_B = max(float(np.trace(B_arr)), 0.0)
        tr_W = max(float(np.trace(W_arr)), 0.0)
        icc_session_trace = tr_B / max(tr_B + tr_W, 1e-30)

        out: Dict[str, Any] = {
            "d": d,
            "icc_session_per_dim": icc_session_per_dim.tolist(),
            "icc_session_trace": float(icc_session_trace),
            "scalar_icc_session": float(icc_session_per_dim[0]) if d == 1 else None,
            "multivariate_note": (
                "Single scalar ICC is insufficient for d > 1; inspect per-dimension and trace metrics."
                if d > 1
                else "Scalar model: exact classical one-way variance-component formula."
            ),
        }

        if R is not None:
            R_arr = np.asarray(R, dtype=float)
            if R_arr.ndim == 0:
                R_arr = R_arr.reshape((1, 1))
            elif R_arr.ndim == 1:
                R_arr = np.diag(R_arr)
            r_diag = np.maximum(np.diag(R_arr), 0.0)
            denom_obs = b_diag + w_diag + r_diag
            icc_obs_per_dim = np.where(denom_obs > 0.0, b_diag / np.maximum(denom_obs, 1e-30), 0.0)
            tr_R = max(float(np.trace(R_arr)), 0.0)
            icc_obs_trace = tr_B / max(tr_B + tr_W + tr_R, 1e-30)
            out["icc_observation_per_dim"] = icc_obs_per_dim.tolist()
            out["icc_observation_trace"] = float(icc_obs_trace)
            out["scalar_icc_observation"] = float(icc_obs_per_dim[0]) if d == 1 else None

        return out

    @staticmethod
    def effective_information_summary(
        dataset: HierarchicalDataset,
        B: Any,
        W: Any,
        R: Any,
        ar1_phi: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Quantify raw observation/frame count vs effective independent information per speaker.

        The reference "fully informative" session has variance = W (session effect only,
        no observation noise).  Equivalent independent session count = total_precision * W
        so that a single perfect session yields exactly 1.0, and extra observations within
        a session contribute diminishing returns bounded by W + R/n → W.
        """
        B_tr = max(_trace_of(B, dataset.feature_dim), 1e-12)
        W_tr = max(_trace_of(W, dataset.feature_dim), 1e-12)
        R_tr = max(_trace_of(R, dataset.feature_dim), 1e-12)

        per_speaker: List[Dict[str, Any]] = []
        for sp in dataset.speakers:
            raw_frames = 0
            eff_session_prec = 0.0
            n_sess = len(sp.sessions)
            for y_sj, m_sj in zip(sp.sessions, sp.valid_masks):
                rows = y_sj[np.all(m_sj, axis=1) & np.all(np.isfinite(y_sj), axis=1)] if y_sj.size else np.zeros((0, dataset.feature_dim))
                n_k = int(rows.shape[0])
                raw_frames += n_k
                if n_k <= 0:
                    continue
                if ar1_phi is not None and abs(float(ar1_phi)) >= 1.0:
                    raise ValueError(f"ar1_phi must satisfy |phi| < 1, got {ar1_phi}")
                if ar1_phi is not None:
                    phi = float(ar1_phi)
                    k_idx = np.arange(1, n_k)
                    denom_factor = 1.0 + 2.0 * float(np.sum((1.0 - k_idx / float(n_k)) * (phi ** k_idx)))
                    n_eff_k = float(n_k) / max(denom_factor, 1e-6)
                else:
                    n_eff_k = float(n_k)
                var_k = W_tr + R_tr / max(n_eff_k, 1e-9)
                eff_session_prec += 1.0 / var_k

            # FIX: reference "perfect session" variance is W (not W+R), so a single
            # fully informative session = 1.0 equivalent independent session.
            equiv_sessions = eff_session_prec * W_tr
            per_speaker.append(
                {
                    "speaker_id": sp.speaker_id,
                    "n_sessions": n_sess,
                    "raw_frames": raw_frames,
                    "equiv_independent_sessions": float(equiv_sessions),
                    "posterior_precision_gain_vs_prior": float(eff_session_prec * B_tr),
                }
            )
        return {"speakers": per_speaker}

    @staticmethod
    def identifiability_report(dataset: HierarchicalDataset) -> Dict[str, Any]:
        """Diagnose identifiability and confounding of (mu, B, W, R) under the dataset design."""
        n_speakers = len(dataset.speakers)
        session_counts = [len(sp.sessions) for sp in dataset.speakers]
        obs_counts = [
            int(np.sum(np.all(m_sj, axis=1)))
            for sp in dataset.speakers
            for m_sj in sp.valid_masks
        ]
        max_sessions = max(session_counts) if session_counts else 0
        min_sessions = min(session_counts) if session_counts else 0
        max_obs_per_sess = max(obs_counts) if obs_counts else 0

        findings: List[str] = []
        status_B = "identifiable"
        status_W = "identifiable"
        status_R = "identifiable"

        if n_speakers < 3:
            status_B = "non_identifiable" if n_speakers < 2 else "weakly_identifiable"
            findings.append(f"Small speaker count (S={n_speakers}): between-speaker covariance B is {status_B}.")

        if max_sessions <= 1:
            status_W = "non_identifiable"
            findings.append("At most 1 session per speaker (J<=1): speaker effect a_s and session effect w_{sj} are confounded.")
        elif min_sessions == 1:
            status_W = "weakly_identifiable"
            findings.append("Some speakers have only 1 session; session variance W is weakly constrained on those speakers.")

        if max_obs_per_sess <= 1:
            status_R = "non_identifiable"
            findings.append("At most 1 observation per session (n_{sj}<=1): within-session residual R is confounded with session/speaker terms.")

        total_sess = sum(session_counts)
        design_rank = min(n_speakers, total_sess)
        if not findings:
            findings.append("Design supports separation of population mean, between-speaker B, within-session W, and residual R.")

        return {
            "n_speakers": n_speakers,
            "total_sessions": total_sess,
            "session_counts_per_speaker": session_counts,
            "max_obs_per_session": max_obs_per_sess,
            "design_rank_bound": int(design_rank),
            "status": {
                "population_mean": "identifiable" if total_sess > 0 else "non_identifiable",
                "between_speaker_B": status_B,
                "within_session_W": status_W,
                "residual_R": status_R,
            },
            "findings": findings,
        }

    @staticmethod
    def covariance_diagnostics(M: Any, name: str = "cov") -> Dict[str, Any]:
        """Report symmetry, eigenvalues, condition number, and rank."""
        S = require_symmetric(M, rtol=1e-10)
        lo, hi, cond = condition_number_spd(S)
        eig = np.linalg.eigvalsh(S)
        tol = max(1e-12 * max(abs(hi), 1.0), 1e-15)
        rank = int(np.sum(eig > tol))
        return {
            "name": name,
            "shape": list(S.shape),
            "min_eig": float(lo),
            "max_eig": float(hi),
            "cond": float(cond),
            "numerical_rank": rank,
            "is_positive_definite": bool(lo > 0.0 and np.isfinite(cond)),
        }

    @staticmethod
    def posterior_calibration(
        config: HierarchicalConfig,
        level: float = 0.90,
        n_replications: int = 80,
    ) -> Dict[str, Any]:
        """Evaluate empirical coverage of nominal credible intervals across synthetic replications."""
        coverages_per_rep: List[float] = []
        for rep in range(int(n_replications)):
            rep_cfg = replace(config, seed=int(config.seed) + rep * 1009)
            ds = generate_hierarchical_dataset(rep_cfg)
            est = SpeakerBaselineEstimator.fit_population(
                ds.true_population_mean,
                ds.true_B,
                ds.true_W,
                ds.true_R,
                covariance_source="known",
                ar1_phi=config.ar1_phi,
                ar1_A=config.ar1_A,
                ar1_Q=config.ar1_Q,
            )
            hits: List[bool] = []
            for sp in ds.speakers:
                lo, hi = est.credible_interval(sp, level=level)
                assert sp.true_baseline is not None
                in_ci = (sp.true_baseline >= lo) & (sp.true_baseline <= hi)
                hits.extend([bool(v) for v in in_ci])
            coverages_per_rep.append(float(np.mean(hits)))

        cov_arr = np.asarray(coverages_per_rep, dtype=float)
        return {
            "nominal_level": float(level),
            "n_replications": int(n_replications),
            "mean_coverage": float(np.mean(cov_arr)),
            "std_coverage_across_replications": float(np.std(cov_arr, ddof=1)) if len(cov_arr) > 1 else 0.0,
            "interpretation_note": (
                "Reports repeated-simulation coverage when evaluated against true theta_s; "
                "distinguish model-assumed posterior credible coverage from frequentist repetition coverage."
            ),
        }


def run_p14_experiments(seed: int = 20261128) -> Dict[str, Any]:
    """Run all 12 controlled P1.4 experiments and return structured metrics."""
    results: Dict[str, Any] = {"seed": int(seed), "is_synthetic": True}

    # Exp 1: Known scalar hierarchy
    cfg1 = HierarchicalConfig(
        feature_dim=1, population_mean=[2.5], between_speaker_cov=[[1.2]],
        within_session_cov=[[0.6]], residual_cov=[[0.4]],
        n_speakers=60, sessions_per_speaker=6, obs_per_session=12, seed=seed + 1,
    )
    ds1 = generate_hierarchical_dataset(cfg1)
    fit1 = VarianceComponentEstimator(method="reml").fit(ds1)
    results["exp1_known_scalar_hierarchy"] = {
        "mu_err": float(np.linalg.norm(fit1.population_mean - ds1.true_population_mean)),
        "B_frob_err": float(np.linalg.norm(fit1.between_speaker_cov - ds1.true_B, ord="fro")),
        "W_frob_err": float(np.linalg.norm(fit1.within_session_cov - ds1.true_W, ord="fro")),
        "R_frob_err": float(np.linalg.norm(fit1.residual_cov - ds1.true_R, ord="fro")),
        "converged": fit1.converged,
    }

    # Exp 2: Posterior shrinkage vs raw speaker means
    cfg2 = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[0.5]],
        within_session_cov=[[0.8]], residual_cov=[[1.0]],
        n_speakers=50, sessions_per_speaker=2, obs_per_session=3, seed=seed + 2,
    )
    ds2 = generate_hierarchical_dataset(cfg2)
    base2 = SpeakerBaselineEstimator.fit_population(
        ds2.true_population_mean, ds2.true_B, ds2.true_W, ds2.true_R, covariance_source="known"
    )
    raw_errs, post_errs, post_vars = [], [], []
    for sp in ds2.speakers:
        all_y = np.concatenate([y[np.all(m, axis=1)] for y, m in zip(sp.sessions, sp.valid_masks)], axis=0)
        raw_mean = float(np.mean(all_y[:, 0]))
        pe = base2.estimate_speaker(sp)
        raw_errs.append((raw_mean - float(sp.true_baseline[0])) ** 2)
        post_errs.append((float(pe.posterior_mean[0]) - float(sp.true_baseline[0])) ** 2)
        post_vars.append(float(pe.posterior_cov[0, 0]))
    results["exp2_posterior_shrinkage"] = {
        "raw_mse": float(np.mean(raw_errs)),
        "posterior_mse": float(np.mean(post_errs)),
        "mean_posterior_var": float(np.mean(post_vars)),
    }

    # Exp 3: Repeated observations within one session (shared session effect does not average away)
    var_by_n: Dict[str, float] = {}
    for n_obs in (1, 5, 25, 200):
        c3 = HierarchicalConfig(
            feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
            within_session_cov=[[0.8]], residual_cov=[[1.0]],
            n_speakers=1, sessions_per_speaker=1, obs_per_session=n_obs, seed=seed + 3,
        )
        ds3 = generate_hierarchical_dataset(c3)
        b3 = SpeakerBaselineEstimator.fit_population(0.0, 1.0, 0.8, 1.0, covariance_source="known")
        var_by_n[str(n_obs)] = float(b3.posterior_covariance(ds3.speakers[0])[0, 0])
    results["exp3_repeated_obs_one_session"] = {
        "posterior_var_by_obs_count": var_by_n,
        "floor_bounded_by_W_plus_B": var_by_n["200"] > 0.35,
    }

    # Exp 4: Independent session accumulation
    var_by_j: Dict[str, float] = {}
    for j_cnt in (1, 2, 5, 15):
        c4 = HierarchicalConfig(
            feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
            within_session_cov=[[0.6]], residual_cov=[[0.5]],
            n_speakers=1, sessions_per_speaker=j_cnt, obs_per_session=8, seed=seed + 4,
        )
        ds4 = generate_hierarchical_dataset(c4)
        b4 = SpeakerBaselineEstimator.fit_population(0.0, 1.0, 0.6, 0.5, covariance_source="known")
        var_by_j[str(j_cnt)] = float(b4.posterior_covariance(ds4.speakers[0])[0, 0])
    results["exp4_independent_session_accumulation"] = {
        "posterior_var_by_session_count": var_by_j,
        "monotone_decrease": var_by_j["1"] > var_by_j["5"] > var_by_j["15"],
    }

    # Exp 5: Unequal session lengths
    c5 = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.4]], residual_cov=[[2.0]],
        n_speakers=10, sessions_per_speaker=2, obs_per_session=[[1, 50]] * 10, seed=seed + 5,
    )
    ds5 = generate_hierarchical_dataset(c5)
    b5 = SpeakerBaselineEstimator.fit_population(0.0, 1.0, 0.4, 2.0, covariance_source="known")
    s_short = SpeakerSessionData("short", [ds5.speakers[0].sessions[0]], [ds5.speakers[0].valid_masks[0]])
    s_long = SpeakerSessionData("long", [ds5.speakers[0].sessions[1]], [ds5.speakers[0].valid_masks[1]])
    results["exp5_unequal_session_lengths"] = {
        "var_n1_session": float(b5.posterior_covariance(s_short)[0, 0]),
        "var_n50_session": float(b5.posterior_covariance(s_long)[0, 0]),
    }

    # Exp 6: Correlated observation noise (AR(1))
    c6 = HierarchicalConfig(
        feature_dim=1, population_mean=[1.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.3]], residual_cov=[[1.0]],
        n_speakers=30, sessions_per_speaker=3, obs_per_session=40,
        ar1_phi=0.85, seed=seed + 6,
    )
    ds6 = generate_hierarchical_dataset(c6)
    b_iid = SpeakerBaselineEstimator.fit_population(1.0, 1.0, 0.3, 1.0, covariance_source="known", ar1_phi=None)
    b_ar1 = SpeakerBaselineEstimator.fit_population(1.0, 1.0, 0.3, 1.0, covariance_source="known", ar1_phi=0.85)
    results["exp6_correlated_ar1_noise"] = {
        "iid_assumed_post_var": float(b_iid.posterior_covariance(ds6.speakers[0])[0, 0]),
        "ar1_aware_post_var": float(b_ar1.posterior_covariance(ds6.speakers[0])[0, 0]),
    }

    # Exp 7: Variance-component recovery across sample sizes
    rec_summary: Dict[str, Any] = {}
    for n_spk in (5, 20, 60):
        c7 = HierarchicalConfig(
            feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.5]],
            within_session_cov=[[0.5]], residual_cov=[[0.5]],
            n_speakers=n_spk, sessions_per_speaker=4, obs_per_session=10, seed=seed + 70 + n_spk,
        )
        ds7 = generate_hierarchical_dataset(c7)
        f7 = VarianceComponentEstimator(method="reml").fit(ds7)
        rec_summary[str(n_spk)] = {
            "B_err": float(abs(f7.between_speaker_cov[0, 0] - 1.5)),
            "W_err": float(abs(f7.within_session_cov[0, 0] - 0.5)),
            "R_err": float(abs(f7.residual_cov[0, 0] - 0.5)),
            "boundary_flags": f7.boundary_flags,
        }
    results["exp7_variance_recovery_by_sample_size"] = rec_summary

    # Exp 8: Identifiability failure (1 session per speaker)
    c8 = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.8]], residual_cov=[[0.4]],
        n_speakers=20, sessions_per_speaker=1, obs_per_session=10, seed=seed + 8,
    )
    ds8 = generate_hierarchical_dataset(c8)
    rep8 = HierarchicalDiagnostics.identifiability_report(ds8)
    results["exp8_identifiability_failure"] = rep8

    # Exp 9: Feature covariance (correlated d=2 features)
    B_corr = np.array([[1.2, 0.7], [0.7, 0.9]])
    c9 = HierarchicalConfig(
        feature_dim=2, population_mean=[0.0, 0.0], between_speaker_cov=B_corr,
        within_session_cov=[[0.4, 0.1], [0.1, 0.4]], residual_cov=[[0.3, 0.05], [0.05, 0.3]],
        n_speakers=50, sessions_per_speaker=5, obs_per_session=10, seed=seed + 9,
    )
    ds9 = generate_hierarchical_dataset(c9)
    f9_full = VarianceComponentEstimator(method="reml", covariance_structure="full").fit(ds9)
    f9_diag = VarianceComponentEstimator(method="reml", covariance_structure="diagonal").fit(ds9)
    results["exp9_feature_covariance"] = {
        "B_frob_err_full": float(np.linalg.norm(f9_full.between_speaker_cov - B_corr, ord="fro")),
        "B_frob_err_diag": float(np.linalg.norm(f9_diag.between_speaker_cov - B_corr, ord="fro")),
    }

    # Exp 10: Model misspecification (heavy-tail Student-t + outlier sessions)
    c10 = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.4]], residual_cov=[[0.4]],
        n_speakers=30, sessions_per_speaker=5, obs_per_session=8,
        heavy_tail_df=3.0, outlier_session_prob=0.15, outlier_session_scale=6.0,
        seed=seed + 10,
    )
    ds10 = generate_hierarchical_dataset(c10)
    f10_reml = VarianceComponentEstimator(method="reml").fit(ds10)
    f10_rob = RobustHierarchicalEstimator(nu=3.5).fit(ds10)
    results["exp10_model_misspecification"] = {
        "reml_mu_err": float(abs(f10_reml.population_mean[0] - 0.0)),
        "robust_mu_err": float(abs(f10_rob.population_mean[0] - 0.0)),
        "reml_B_err": float(abs(f10_reml.between_speaker_cov[0, 0] - 1.0)),
        "robust_B_err": float(abs(f10_rob.between_speaker_cov[0, 0] - 1.0)),
    }

    # Exp 11: Posterior calibration
    c11 = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.5]], residual_cov=[[0.5]],
        n_speakers=25, sessions_per_speaker=4, obs_per_session=10, seed=seed + 11,
    )
    results["exp11_posterior_calibration"] = HierarchicalDiagnostics.posterior_calibration(
        c11, level=0.90, n_replications=60
    )

    # Exp 12: Population shift (frozen prior from source population applied to shifted target population)
    c12_src = HierarchicalConfig(
        feature_dim=1, population_mean=[0.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.5]], residual_cov=[[0.5]],
        n_speakers=40, sessions_per_speaker=4, obs_per_session=10, seed=seed + 12,
    )
    c12_tgt = HierarchicalConfig(
        feature_dim=1, population_mean=[4.0], between_speaker_cov=[[1.0]],
        within_session_cov=[[0.5]], residual_cov=[[0.5]],
        n_speakers=20, sessions_per_speaker=2, obs_per_session=4, seed=seed + 112,
    )
    ds12_tgt = generate_hierarchical_dataset(c12_tgt)
    mu_src, B_src, W_src, R_src = c12_src.normalized_params()
    b12_stale_prior = SpeakerBaselineEstimator.fit_population(
        mu_src, B_src, W_src, R_src, covariance_source="approximated"
    )
    b12_matched_prior = SpeakerBaselineEstimator.fit_population(
        4.0, 1.0, 0.5, 0.5, covariance_source="known"
    )
    errs_stale = [
        abs(float(b12_stale_prior.posterior_mean(sp)[0]) - float(sp.true_baseline[0]))
        for sp in ds12_tgt.speakers
    ]
    errs_matched = [
        abs(float(b12_matched_prior.posterior_mean(sp)[0]) - float(sp.true_baseline[0]))
        for sp in ds12_tgt.speakers
    ]
    results["exp12_population_shift"] = {
        "mae_with_unshifted_prior": float(np.mean(errs_stale)),
        "mae_with_shifted_prior": float(np.mean(errs_matched)),
    }

    return results
