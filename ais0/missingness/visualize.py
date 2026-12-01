"""Synthetic diagnostic plots for P1.6 (clearly labelled; truth vs observed)."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .diagnostics import mean_impute, zero_impute
from .likelihood import marginal_gaussian_loglikelihood
from .mechanisms import mar_quality_mask, mcar_mask, mnar_clip_mask
from .quality import quality_to_covariance, sample_quality


def plot_p16_diagnostics(save_path: Optional[str] = None, show: bool = False,
                         seed: int = 20261130, experiments=None):
    try:
        import matplotlib
        if show:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(16, 16))
        else:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            fig = Figure(figsize=(16, 16))
            FigureCanvasAgg(fig)
    except ImportError:
        print("matplotlib not available; skipping P1.6 plot")
        return None
    axes = fig.subplots(4, 3)
    rng = np.random.default_rng(int(seed))

    # (0,0) complete vs partially observed trajectory
    T = 300
    t = np.arange(T, dtype=float)
    truth = np.sin(t / 20.0)
    y = truth + 0.3 * rng.standard_normal(T)
    m = mcar_mask((T,), 0.35, rng)
    axes[0, 0].plot(t, truth, "k-", label="ground truth")
    axes[0, 0].plot(t, np.where(m, y, np.nan), ".", ms=3, color="C0", label="observed")
    axes[0, 0].set_title("Complete vs partially observed [SYNTHETIC]")
    axes[0, 0].legend(fontsize=7)

    # (0,1) MCAR / MAR / MNAR mask strips (black = missing)
    Tm = 300
    ym = np.sin(np.arange(Tm) / 12.0) + 0.5 * rng.standard_normal(Tm)
    q_lin = np.linspace(0.05, 0.95, Tm)
    strips = np.stack([
        ~mcar_mask((Tm,), 0.35, rng),
        ~mar_quality_mask(q_lin, 0.5, 4.0, 1, rng)[:, 0],
        ~mnar_clip_mask(ym, 1.0),
    ]).astype(float)
    axes[0, 1].imshow(strips, aspect="auto", cmap="gray_r", interpolation="nearest")
    axes[0, 1].set_yticks([0, 1, 2])
    axes[0, 1].set_yticklabels(["MCAR", "MAR(q)", "MNAR clip"])
    axes[0, 1].set_title("Missingness mechanisms [SYNTHETIC]")

    # (0,2) feature-wise missingness heatmap
    rates = [0.05, 0.15, 0.3, 0.45, 0.6, 0.75]
    Hm = np.stack([~mcar_mask((200,), p, rng) for p in rates]).astype(float)
    axes[0, 2].imshow(Hm, aspect="auto", cmap="gray_r", interpolation="nearest")
    axes[0, 2].set_ylabel("missing-rate scenario")
    axes[0, 2].set_title("Feature-wise missing heatmap [SYNTHETIC]")

    # (1,0) quality vs measurement variance
    qg = np.linspace(0.0, 1.0, 50)
    Rt = quality_to_covariance(qg, [[0.25]], [[2.0]])[:, 0, 0]
    axes[1, 0].plot(qg, Rt, "C3-", label="R(q)")
    qs = sample_quality(300, rng)
    axes[1, 0].scatter(qs, (np.sqrt(0.25 + (1 - qs) * 2.0) * rng.standard_normal(300)) ** 2,
                       s=6, alpha=0.5, label="realised eps^2")
    axes[1, 0].set_xlabel("quality q")
    axes[1, 0].set_ylabel("variance / squared residual")
    axes[1, 0].legend(fontsize=7)
    axes[1, 0].set_title("Quality vs variance [SYNTHETIC]")

    # (1,1) information retention vs missingness rate
    ps = np.linspace(0.0, 0.9, 19)
    axes[1, 1].plot(ps, 1.0 - ps, "k-", label="analytic (1-p)")
    if experiments is not None and "exp5_featurewise_missingness" in experiments:
        e5 = experiments["exp5_featurewise_missingness"]
        axes[1, 1].plot(e5["rates"], e5["info_ratio_mean"], "o", label="E5 empirical")
    axes[1, 1].set_xlabel("missing rate")
    axes[1, 1].set_ylabel("info retention")
    axes[1, 1].legend(fontsize=7)
    axes[1, 1].set_title("Information vs missingness [SYNTHETIC]")

    # (1,2)+(2,0) posterior variance during and after a gap
    from ais0.adaptation import KalmanBaselineTracker
    trg = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                measurement_cov=[[0.25]])
    Pt = []
    tt = np.arange(240, dtype=float)
    for i in tt:
        if 80 <= i < 160:
            trg.update([np.nan], float(i), valid_mask=[False])
        else:
            trg.update([1.0 + 0.5 * rng.standard_normal()], float(i))
        Pt.append(float(trg.posterior_covariance()[0, 0]))
    axes[1, 2].plot(tt, Pt, "C4-")
    axes[1, 2].axvspan(80, 160, color="grey", alpha=0.25, label="gap")
    axes[1, 2].set_title("Uncertainty during gap [SYNTHETIC]")
    axes[1, 2].legend(fontsize=7)
    axes[2, 0].plot(tt[150:], Pt[150:], "C2-")
    axes[2, 0].axvline(160, color="k", ls=":", lw=1)
    axes[2, 0].set_title("Recovery after resumption [SYNTHETIC]")

    # (2,1) correct marginal likelihood vs imputation
    Tq = 200
    mu_q = np.array([1.0, -0.5])
    Sq = np.array([[1.0, 0.5], [0.5, 1.0]])
    Lq = np.linalg.cholesky(Sq)
    Yq = rng.standard_normal((Tq, 2)) @ Lq.T + mu_q
    Mq = mcar_mask((Tq, 2), 0.35, rng)
    allm = np.ones((Tq, 2), dtype=bool)
    ll_correct = marginal_gaussian_loglikelihood(Yq, mu_q, Sq, Mq).log_likelihood
    ll_zero = marginal_gaussian_loglikelihood(zero_impute(Yq, Mq), mu_q, Sq, allm).log_likelihood
    ll_mean = marginal_gaussian_loglikelihood(mean_impute(Yq, Mq), mu_q, Sq, allm).log_likelihood
    axes[2, 1].bar(["marginal", "zero-imp", "mean-imp"], [ll_correct, ll_zero, ll_mean])
    axes[2, 1].set_title("Log-likelihood: correct vs imputation [SYNTHETIC]")

    # (2,2) naive-mean bias by mechanism
    Tb = 4000
    yb = 1.0 + rng.standard_normal(Tb)
    m_mcar = mcar_mask((Tb,), 0.3, rng)
    qb = np.clip(0.5 + 0.4 * rng.standard_normal(Tb), 0.01, 0.99)
    m_mar = mar_quality_mask(qb, 0.5, 3.0, 1, rng)[:, 0]
    m_mnar = mnar_clip_mask(yb, 2.0)
    biases = [float(yb[m_mcar].mean()) - 1.0,
              float(yb[m_mar].mean()) - 1.0,
              float(yb[m_mnar].mean()) - 1.0]
    axes[2, 2].bar(["MCAR", "MAR", "MNAR"], biases)
    axes[2, 2].axhline(0, color="k", lw=0.5)
    axes[2, 2].set_title("Naive-mean bias by mechanism [SYNTHETIC]")

    # (3,0) effective information vs phi
    from ais0.temporal import ScalarAR1
    phis = np.linspace(0.0, 0.95, 20)
    neff = [ScalarAR1(phi=float(p), stationary_variance=1.0).effective_sample_size(500, "finite") / 500.0
            for p in phis]
    axes[3, 0].plot(phis, neff, "C0-")
    axes[3, 0].set_xlabel("phi")
    axes[3, 0].set_ylabel("N_eff / N")
    axes[3, 0].set_title("Correlated counts overstate info [SYNTHETIC]")

    # (3,1) AR(1) with missing interval
    Ta = 300
    ya = ScalarAR1(phi=0.7, stationary_variance=1.0).sample(Ta, rng)
    ma = np.ones(Ta, dtype=bool)
    ma[120:180] = False
    axes[3, 1].plot(np.arange(Ta)[ma], ya[ma], ".", ms=3, color="C1", label="observed")
    axes[3, 1].axvspan(120, 180, color="grey", alpha=0.25, label="missing")
    axes[3, 1].legend(fontsize=7)
    axes[3, 1].set_title("AR(1) with missing interval [SYNTHETIC]")

    # (3,2) combined missingness + heteroscedasticity
    Tc = 300
    qc = sample_quality(Tc, rng)
    Rc = quality_to_covariance(qc, [[0.25]], [[2.0]])[:, 0, 0]
    mc = mcar_mask((Tc,), 0.25, rng)
    axes[3, 2].plot(np.arange(Tc), Rc, "C3-", label="R(q)")
    for start in np.flatnonzero(~mc):
        axes[3, 2].axvline(float(start), color="grey", alpha=0.15, lw=1)
    axes[3, 2].legend(fontsize=7)
    axes[3, 2].set_title("Combined missingness + quality [SYNTHETIC]")

    fig.suptitle("AIS-0 P1.6 Missingness & Reliability Diagnostics (SYNTHETIC DATA ONLY)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=100)
        print(f"saved plot -> {save_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig
