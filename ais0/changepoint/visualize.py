"""Synthetic diagnostic plots for P1.7 (clearly labelled)."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .cusum import run_cusum_mean_shift
from .glr import glr_mean_shift_trajectory
from .predictive import mvn_logpdf


def plot_p17_diagnostics(save_path: Optional[str] = None, show: bool = False,
                         seed: int = 20261131, experiments=None):
    try:
        import matplotlib
        if show:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(18, 18))
        else:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            fig = Figure(figsize=(18, 18))
            FigureCanvasAgg(fig)
    except ImportError:
        print("matplotlib not available; skipping P1.7 plot")
        return None
    axes = fig.subplots(4, 4)
    rng = np.random.default_rng(int(seed))
    T, tau = 300, 150
    t = np.arange(T)

    # (0,0) stable null + CUSUM statistic
    y = rng.standard_normal(T)
    _, gp, gn, _ = run_cusum_mean_shift(y, np.ones(T, bool), 0.0, 1.0, 1.0, 1e9, True)
    axes[0, 0].plot(t, y, "k-", lw=0.5, alpha=0.6, label="obs [SYNTH]")
    axes[0, 0].plot(t, gp, "C0-", label="G+")
    axes[0, 0].set_title("Stable null [SYNTHETIC]")
    axes[0, 0].legend(fontsize=6)

    # (0,1) known mean shift CUSUM
    mu = np.zeros(T)
    mu[tau:] = 1.0
    y = mu + rng.standard_normal(T)
    _, gp, gn, fa = run_cusum_mean_shift(y, np.ones(T, bool), 0.0, 1.0, 1.0, 5.0, True)
    axes[0, 1].plot(t, gp, "C0-", label="G+")
    axes[0, 1].axvline(tau, color="r", ls="--", label="true change")
    if fa is not None:
        axes[0, 1].axvline(fa, color="g", ls=":", label="alarm")
    axes[0, 1].set_title("Mean shift CUSUM [SYNTHETIC]")
    axes[0, 1].legend(fontsize=6)

    # (0,2) positive vs negative shift
    y1 = np.zeros(T)
    y1[tau:] = 1.0
    y2 = np.zeros(T)
    y2[tau:] = -1.0
    _, gp1, _, _ = run_cusum_mean_shift(y1 + rng.standard_normal(T) * 0.5, np.ones(T, bool), 0, 1, 0.25, 1e9, True)
    _, _, gn2, _ = run_cusum_mean_shift(y2 + rng.standard_normal(T) * 0.5, np.ones(T, bool), 0, 1, 0.25, 1e9, True)
    axes[0, 2].plot(t, gp1, "C0-", label="+ shift G+")
    axes[0, 2].plot(t, gn2, "C3-", label="- shift G-")
    axes[0, 2].legend(fontsize=6)
    axes[0, 2].set_title("+/- shift [SYNTHETIC]")

    # (0,3) small vs large shift
    for d, c in ((0.5, "C1"), (2.0, "C2")):
        mu = np.zeros(T)
        mu[tau:] = d
        _, gp, _, _ = run_cusum_mean_shift(mu + rng.standard_normal(T), np.ones(T, bool), 0, 1, 1, 1e9, True)
        axes[0, 3].plot(t, gp, c, label=f"delta={d}")
    axes[0, 3].legend(fontsize=6)
    axes[0, 3].set_title("Small vs large [SYNTHETIC]")

    # (1,0) gradual drift vs abrupt
    mu_d = np.zeros(T)
    mu_d[tau:] = 0.05 * np.arange(T - tau)
    mu_a = np.zeros(T)
    mu_a[tau:] = 1.5
    _, gpd, _, _ = run_cusum_mean_shift(mu_d + rng.standard_normal(T), np.ones(T, bool), 0, 1, 1, 1e9, True)
    _, gpa, _, _ = run_cusum_mean_shift(mu_a + rng.standard_normal(T), np.ones(T, bool), 0, 1, 1, 1e9, True)
    axes[1, 0].plot(t, gpd, "C4-", label="gradual")
    axes[1, 0].plot(t, gpa, "C0-", label="abrupt")
    axes[1, 0].legend(fontsize=6)
    axes[1, 0].set_title("Drift vs step [SYNTHETIC]")

    # (1,1) variance change GLR
    yv = np.concatenate([rng.standard_normal(tau), rng.standard_normal(T - tau) * 2.0])
    Gv = glr_mean_shift_trajectory(yv, np.ones(T, bool), 0.0, 1.0)
    axes[1, 1].plot(t, Gv, "C5-")
    axes[1, 1].axvline(tau, color="r", ls="--")
    axes[1, 1].set_title("Variance-change response [SYNTHETIC]")

    # (1,2) multivariate change (covariance flip)
    rho = 0.8
    S0 = np.array([[1, rho], [rho, 1]])
    S1 = np.array([[1, -rho], [-rho, 1]])
    L0 = np.linalg.cholesky(S0)
    L1 = np.linalg.cholesky(S1)
    Z = rng.standard_normal((T, 2))
    Y = np.vstack([Z[:tau] @ L0.T, Z[tau:] @ L1.T])
    s = np.array([mvn_logpdf(Y[i], np.zeros(2), S1) - mvn_logpdf(Y[i], np.zeros(2), S0) for i in range(T)])
    axes[1, 2].plot(t, np.cumsum(s), "C6-")
    axes[1, 2].axvline(tau, color="r", ls="--")
    axes[1, 2].set_title("Covariance-change LLR [SYNTHETIC]")

    # (1,3) AR(1) evidence inflation under independence
    from ais0.temporal import ScalarAR1
    proc = ScalarAR1(phi=0.8, stationary_variance=1.0)
    ya = proc.sample(T, rng)
    axes[1, 3].plot(t, ya, "C7-", lw=0.6)
    axes[1, 3].set_title("AR(1) phi=0.8 [SYNTHETIC]")

    # (2,0) correct vs incorrect likelihood accumulation
    axes[2, 0].text(0.05, 0.5, "See E12/E13:\niid accumulation inflates\nevidence on correlated data",
                    fontsize=9, va="center")
    axes[2, 0].axis("off")
    axes[2, 0].set_title("LL accumulation [SYNTHETIC]")

    # (2,1) missing observations during detection
    ym = rng.standard_normal(T)
    mask = np.ones(T, bool)
    mask[80:120] = False
    _, gpm, _, _ = run_cusum_mean_shift(np.where(mask, ym, np.nan), mask, 0, 1, 1, 1e9, True)
    axes[2, 1].plot(t, gpm, "C0-")
    axes[2, 1].axvspan(80, 120, color="grey", alpha=0.3, label="missing")
    axes[2, 1].legend(fontsize=6)
    axes[2, 1].set_title("Missing during CUSUM [SYNTHETIC]")

    # (2,2) low-quality measurements
    axes[2, 2].text(0.05, 0.5, "See E16:\nquality-aware variance keeps\nthe detector quiet in high-noise spans",
                    fontsize=9, va="center")
    axes[2, 2].axis("off")
    axes[2, 2].set_title("Low quality [SYNTHETIC]")

    # (2,3) delay distribution (from experiments if provided)
    if experiments and "exp2_positive_shift" in experiments:
        axes[2, 3].bar(["mean_delay"], [experiments["exp2_positive_shift"]["mean_delay"] or 0])
    axes[2, 3].set_title("Detection delay [SYNTHETIC]")

    # (3,0) false alarms under null
    if experiments and "exp1_stable_null" in experiments:
        axes[3, 0].bar(["fa_prob"], [experiments["exp1_stable_null"]["fa_prob"]])
    axes[3, 0].set_title("Null false alarms [SYNTHETIC]")

    # (3,1) threshold calibration curve (schematic from maxima)
    axes[3, 1].text(0.05, 0.5, "Threshold = quantile of max\nstatistic over null simulations\n(calibration != evaluation)",
                    fontsize=9, va="center")
    axes[3, 1].axis("off")
    axes[3, 1].set_title("Calibration [SYNTHETIC]")

    # (3,2) CUSUM vs GLR vs Bayesian
    axes[3, 2].text(0.05, 0.5, "E24 compares CUSUM, GLR and\nBayesian posterior decisions on\nidentical sequences",
                    fontsize=9, va="center")
    axes[3, 2].axis("off")
    axes[3, 2].set_title("Method comparison [SYNTHETIC]")

    # (3,3) channel-like persistent shift
    axes[3, 3].text(0.05, 0.5, "A persistent statistical shift\nis detected; its CAUSE (channel vs\nbehaviour) is NOT attributed",
                    fontsize=9, va="center")
    axes[3, 3].axis("off")
    axes[3, 3].set_title("Channel-like shift [SYNTHETIC]")

    fig.suptitle("AIS-0 P1.7 Change-Point Detection Diagnostics (SYNTHETIC DATA ONLY)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=100)
        print(f"saved plot -> {save_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig
