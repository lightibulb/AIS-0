"""Synthetic diagnostic plots for P1.4 (clearly labeled as synthetic)."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .baseline import SpeakerBaselineEstimator
from .diagnostics import HierarchicalDiagnostics, run_p14_experiments
from .model import HierarchicalConfig, generate_hierarchical_dataset
from .variance import VarianceComponentEstimator


def plot_p14_diagnostics(save_path: Optional[str] = None, show: bool = False, seed: int = 20261128, experiments=None):
    """Generate multi-panel synthetic diagnostic figure for P1.4."""
    try:
        import matplotlib

        if show:
            import matplotlib.pyplot as plt

            fig = plt.figure(figsize=(14, 12))
        else:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            fig = Figure(figsize=(14, 12))
            FigureCanvasAgg(fig)
    except ImportError:
        print("matplotlib not available; skipping P1.4 plot")
        return None

    axes = fig.subplots(3, 2)

    cfg = HierarchicalConfig(
        feature_dim=1,
        population_mean=[1.0],
        between_speaker_cov=[[1.2]],
        within_session_cov=[[0.6]],
        residual_cov=[[0.5]],
        n_speakers=25,
        sessions_per_speaker=4,
        obs_per_session=10,
        seed=seed,
    )
    ds = generate_hierarchical_dataset(cfg)
    estimator = SpeakerBaselineEstimator.fit_population(1.0, 1.2, 0.6, 0.5, covariance_source="known")

    # (0, 0) Population baselines & raw vs posterior speaker estimates
    true_b = np.array([float(sp.true_baseline[0]) for sp in ds.speakers])
    raw_b = np.array([
        float(np.mean(np.concatenate([y[np.all(m, axis=1)] for y, m in zip(sp.sessions, sp.valid_masks)], axis=0)[:, 0]))
        for sp in ds.speakers
    ])
    post_b = np.array([float(estimator.posterior_mean(sp)[0]) for sp in ds.speakers])
    idx = np.arange(len(true_b))
    axes[0, 0].plot(idx, true_b, "ko-", ms=4, label="true theta_s [SYNTHETIC]")
    axes[0, 0].plot(idx, raw_b, "x--", ms=4, alpha=0.7, label="raw mean")
    axes[0, 0].plot(idx, post_b, "s-", ms=4, alpha=0.85, label="posterior m_s")
    axes[0, 0].set_title("Speaker Baselines & Shrinkage [SYNTHETIC]")
    axes[0, 0].legend(fontsize=7)

    # (0, 1) Within-speaker vs between-speaker spread
    sess_means_all = []
    for sp in ds.speakers[:8]:
        s_m = [float(np.mean(y[np.all(m, axis=1), 0])) for y, m in zip(sp.sessions, sp.valid_masks)]
        sess_means_all.append(s_m)
    for s_i, sm in enumerate(sess_means_all):
        axes[0, 1].scatter([s_i] * len(sm), sm, s=18)
    axes[0, 1].set_title("Session Means Across First 8 Speakers [SYNTHETIC]")
    axes[0, 1].set_xlabel("speaker index")

    # (1, 0) Posterior uncertainty vs independent session count
    j_vals = [1, 2, 4, 8, 16]
    post_sd = []
    for j_c in j_vals:
        c_j = HierarchicalConfig(
            feature_dim=1, population_mean=[1.0], between_speaker_cov=[[1.2]],
            within_session_cov=[[0.6]], residual_cov=[[0.5]],
            n_speakers=1, sessions_per_speaker=j_c, obs_per_session=10, seed=seed + j_c,
        )
        d_j = generate_hierarchical_dataset(c_j)
        p_cov = estimator.posterior_covariance(d_j.speakers[0])[0, 0]
        post_sd.append(float(np.sqrt(max(p_cov, 0.0))))
    axes[1, 0].plot(j_vals, post_sd, "o-")
    axes[1, 0].set_title("Posterior SD vs Sessions J [SYNTHETIC]")
    axes[1, 0].set_xlabel("sessions per speaker")

    # (1, 1) Estimated vs true variance components & ICC recovery
    fit_reml = VarianceComponentEstimator(method="reml").fit(ds)
    icc_true = HierarchicalDiagnostics.calculate_icc([[1.2]], [[0.6]], [[0.5]])["icc_session_trace"]
    icc_est = HierarchicalDiagnostics.calculate_icc(
        fit_reml.between_speaker_cov, fit_reml.within_session_cov, fit_reml.residual_cov
    )["icc_session_trace"]
    labels = ["B", "W", "R", "ICC_sess"]
    true_vals = [1.2, 0.6, 0.5, icc_true]
    est_vals = [
        float(fit_reml.between_speaker_cov[0, 0]),
        float(fit_reml.within_session_cov[0, 0]),
        float(fit_reml.residual_cov[0, 0]),
        float(icc_est),
    ]
    x_pos = np.arange(len(labels))
    axes[1, 1].bar(x_pos - 0.17, true_vals, width=0.34, label="true")
    axes[1, 1].bar(x_pos + 0.17, est_vals, width=0.34, label="REML est")
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_title("Variance Components & ICC Recovery [SYNTHETIC]")
    axes[1, 1].legend(fontsize=7)

    # (2, 0) Credible-interval coverage across replications
    exp_res = experiments if experiments is not None else run_p14_experiments(seed=seed)
    cal = exp_res["exp11_posterior_calibration"]
    axes[2, 0].bar(["nominal", "empirical_mean"], [cal["nominal_level"], cal["mean_coverage"]])
    axes[2, 0].set_ylim(0.0, 1.05)
    axes[2, 0].set_title("Credible Interval Coverage [SYNTHETIC]")

    # (2, 1) Identifiability summary (session counts & conditioning)
    id_rep = exp_res["exp8_identifiability_failure"]
    cov_diag = HierarchicalDiagnostics.covariance_diagnostics(fit_reml.between_speaker_cov, "B_hat")
    txt = (
        f"SYNTHETIC DATA ONLY\n"
        f"Exp8 status (J=1): {id_rep['status']['within_session_W']}\n"
        f"B_hat cond: {cov_diag['cond']:.2f}\n"
        f"Exp6 AR(1) var: {exp_res['exp6_correlated_ar1_noise']['ar1_aware_post_var']:.4f} "
        f"vs i.i.d.: {exp_res['exp6_correlated_ar1_noise']['iid_assumed_post_var']:.4f}"
    )
    axes[2, 1].axis("off")
    axes[2, 1].text(0.05, 0.5, txt, fontsize=9, va="center")
    axes[2, 1].set_title("Identifiability & Temporal Diagnostics [SYNTHETIC]")

    fig.suptitle("AIS-0 P1.4 Hierarchical Speaker Baseline Diagnostics (SYNTHETIC)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=100)
        print(f"saved plot -> {save_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    if not show:
        try:
            import matplotlib.pyplot as plt

            plt.close(fig)
        except Exception:
            pass
    return fig
