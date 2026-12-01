"""Synthetic diagnostic plots for P1.7 (every panel carries data).

Audit M4: the variance panel uses the VARIANCE GLR, not the mean GLR.
Audit M5: the five former prose stubs now plot actual experiment results.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .cusum import run_cusum_mean_shift
from .diagnostics import run_p17_experiments
from .glr import glr_variance_change_trajectory
from .predictive import mvn_logpdf

__all__ = ["plot_p17_diagnostics"]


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
    T = 300
    tau = 150
    t = np.arange(T)
    ex = experiments if experiments is not None else run_p17_experiments(seed=seed, n_reps=5)

    y = rng.standard_normal(T)
    _, gp, _, _ = run_cusum_mean_shift(y, np.ones(T, bool), 0.0, 1.0, 1.0, 1e9, True)
    axes[0, 0].plot(t, y, "k-", lw=0.5, alpha=0.6, label="obs [SYNTH]")
    axes[0, 0].plot(t, gp, "C0-", label="G+")
    axes[0, 0].set_title("Stable null [SYNTHETIC]")
    axes[0, 0].legend(fontsize=6)

    mu = np.zeros(T)
    mu[tau:] = 1.0
    _, gp, _, fa = run_cusum_mean_shift(mu + rng.standard_normal(T), np.ones(T, bool),
                                        0.0, 1.0, 1.0, 5.0, True)
    axes[0, 1].plot(t, gp, "C0-", label="G+")
    axes[0, 1].axvline(tau, color="r", ls="--", label="true change")
    if fa is not None:
        axes[0, 1].axvline(fa, color="g", ls=":", label="alarm")
    axes[0, 1].set_title("Mean shift CUSUM [SYNTHETIC]")
    axes[0, 1].legend(fontsize=6)

    y1 = np.zeros(T)
    y1[tau:] = 1.0
    y2 = np.zeros(T)
    y2[tau:] = -1.0
    _, gp1, _, _ = run_cusum_mean_shift(y1 + rng.standard_normal(T) * 0.5,
                                        np.ones(T, bool), 0, 1, 0.25, 1e9, True)
    _, _, gn2, _ = run_cusum_mean_shift(y2 + rng.standard_normal(T) * 0.5,
                                        np.ones(T, bool), 0, 1, 0.25, 1e9, True)
    axes[0, 2].plot(t, gp1, "C0-", label="+ shift G+")
    axes[0, 2].plot(t, gn2, "C3-", label="- shift G-")
    axes[0, 2].legend(fontsize=6)
    axes[0, 2].set_title("+/- shift [SYNTHETIC]")

    for d, c in ((0.5, "C1"), (2.0, "C2")):
        m = np.zeros(T)
        m[tau:] = d
        _, g, _, _ = run_cusum_mean_shift(m + rng.standard_normal(T), np.ones(T, bool),
                                          0, 1, 1, 1e9, True)
        axes[0, 3].plot(t, g, c, label=f"delta={d}")
    axes[0, 3].legend(fontsize=6)
    axes[0, 3].set_title("Small vs large [SYNTHETIC]")

    md = np.zeros(T)
    md[tau:] = 0.05 * np.arange(T - tau)
    ma = np.zeros(T)
    ma[tau:] = 1.5
    _, gpd, _, _ = run_cusum_mean_shift(md + rng.standard_normal(T), np.ones(T, bool),
                                        0, 1, 1, 1e9, True)
    _, gpa, _, _ = run_cusum_mean_shift(ma + rng.standard_normal(T), np.ones(T, bool),
                                        0, 1, 1, 1e9, True)
    axes[1, 0].plot(t, gpd, "C4-", label="gradual")
    axes[1, 0].plot(t, gpa, "C0-", label="abrupt")
    axes[1, 0].legend(fontsize=6)
    axes[1, 0].set_title("Drift vs step [SYNTHETIC]")

    yv = np.concatenate([rng.standard_normal(tau), rng.standard_normal(T - tau) * 2.0])
    Gv = glr_variance_change_trajectory(yv, np.ones(T, bool), 0.0, 1.0)
    axes[1, 1].plot(t, Gv, "C5-", label="variance GLR")
    axes[1, 1].axvline(tau, color="r", ls="--", label="true change")
    axes[1, 1].legend(fontsize=6)
    axes[1, 1].set_title("Variance-change GLR [SYNTHETIC]")

    rho = 0.8
    S0 = np.array([[1, rho], [rho, 1]])
    S1 = np.array([[1, -rho], [-rho, 1]])
    Z = rng.standard_normal((T, 2))
    Y = np.vstack([Z[:tau] @ np.linalg.cholesky(S0).T,
                   Z[tau:] @ np.linalg.cholesky(S1).T])
    s = np.array([mvn_logpdf(Y[i], np.zeros(2), S1) - mvn_logpdf(Y[i], np.zeros(2), S0)
                  for i in range(T)])
    axes[1, 2].plot(t, np.cumsum(s), "C6-")
    axes[1, 2].axvline(tau, color="r", ls="--")
    axes[1, 2].set_title("Covariance-change LLR [SYNTHETIC]")

    from ais0.temporal import ScalarAR1
    axes[1, 3].plot(t, ScalarAR1(phi=0.8, stationary_variance=1.0).sample(T, rng),
                    "C7-", lw=0.6)
    axes[1, 3].set_title("AR(1) phi=0.8 [SYNTHETIC]")

    e13 = ex.get("exp13_independence_misuse", {})
    axes[2, 0].bar(["conditional", "iid (wrong)"],
                   [e13.get("mean_abs_S_cond", 0.0), e13.get("mean_abs_S_iid", 0.0)],
                   color=["C0", "C3"])
    axes[2, 0].set_ylabel("mean |S| under null")
    axes[2, 0].set_title("Evidence inflation [SYNTHETIC]")

    ym = rng.standard_normal(T)
    mask = np.ones(T, bool)
    mask[80:120] = False
    _, gpm, _, _ = run_cusum_mean_shift(np.where(mask, ym, np.nan), mask, 0, 1, 1, 1e9, True)
    axes[2, 1].plot(t, gpm, "C0-")
    axes[2, 1].axvspan(80, 120, color="grey", alpha=0.3, label="missing")
    axes[2, 1].legend(fontsize=6)
    axes[2, 1].set_title("Missing during CUSUM [SYNTHETIC]")

    e16 = ex.get("exp16_low_quality", {})
    axes[2, 2].bar(["quality-aware", "quality-ignoring"],
                   [e16.get("fa_quality_aware", 0.0), e16.get("fa_quality_ignoring", 0.0)],
                   color=["C2", "C3"])
    axes[2, 2].set_ylim(0.0, 1.05)
    axes[2, 2].set_ylabel("false-alarm probability (null)")
    axes[2, 2].set_title("Low quality: FA [SYNTHETIC]")

    d2 = ex.get("exp2_positive_shift", {}).get("mean_delay")
    axes[2, 3].bar(["mean delay"], [d2 if d2 is not None else 0.0], color="C0")
    if d2 is not None:
        axes[2, 3].set_title("Detection delay [SYNTHETIC]")
    else:
        axes[2, 3].set_title("Detection delay: NO DETECTION [SYNTHETIC]")

    e1 = ex.get("exp1_stable_null", {})
    ci = e1.get("fa_ci", [0.0, 0.0])
    p = e1.get("fa_prob", 0.0)
    axes[3, 0].bar(["fa_prob"], [p],
                   yerr=[[max(0.0, p - ci[0])], [max(0.0, ci[1] - p)]],
                   capsize=6, color="C0")
    axes[3, 0].set_ylim(0.0, max(0.2, ci[1] + 0.02))
    axes[3, 0].set_title("Null false alarms (95% CI) [SYNTHETIC]")

    e23 = ex.get("exp23_calibration_eval_split", {})
    axes[3, 1].bar(["calibrated h", "h/2"],
                   [e23.get("fa_at_calibrated", 0.0), e23.get("fa_at_half_threshold", 0.0)],
                   color=["C2", "C3"])
    axes[3, 1].axhline(0.05, color="k", ls="--", lw=1, label="target 0.05")
    axes[3, 1].set_ylim(0.0, 1.05)
    axes[3, 1].legend(fontsize=6)
    axes[3, 1].set_title("Calibration != evaluation [SYNTHETIC]")

    e24 = ex.get("exp24_method_comparison", {})
    names = ["cusum", "glr", "bayes"]
    axes[3, 2].bar(names, [e24.get(k, {}).get("detect", 0.0) for k in names],
                   color=["C0", "C1", "C4"])
    axes[3, 2].set_ylim(0.0, 1.05)
    axes[3, 2].set_ylabel("detection probability")
    axes[3, 2].set_title("Method comparison (calibrated) [SYNTHETIC]")

    e18 = ex.get("exp18_channel_like_shift", {})
    axes[3, 3].bar(["observations identical", "alarm identical"],
                   [float(e18.get("observations_identical", False)),
                    float(e18.get("first_alarm_identical", False))], color="C5")
    axes[3, 3].set_ylim(0.0, 1.2)
    axes[3, 3].set_title("Channel vs behaviour: NOT attributable [SYNTHETIC]")

    fig.suptitle("AIS-0 P1.7 Change-Point Detection Diagnostics (SYNTHETIC DATA ONLY)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=100)
        print(f"saved plot -> {save_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig
