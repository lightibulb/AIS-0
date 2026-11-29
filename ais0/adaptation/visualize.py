"""Synthetic diagnostic plots for P1.5 (clearly labelled; truth vs estimate)."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .anchor import AnchorTracker, CandidateManager
from .diagnostics import _run_anchor, _run_tracker
from .gates import HuberInfluenceGate, ResidualGate
from .model import AdaptationConfig, generate_adaptation_dataset
from .trackers import CorrelationAwareTracker, EMABaselineTracker, KalmanBaselineTracker
from ais0.config import ChannelSpec, DriftSpec, EventSpec, MissingSpec, StepSpec


def _cfg(**kw):
    base = dict(duration=700, feature_dim=1, b0=[1.0], b_mean=[1.0],
                b_stationary_cov=[[0.0]], measurement_cov=[[0.25]])
    base.update(kw)
    return AdaptationConfig(**base)


def plot_p15_diagnostics(save_path: Optional[str] = None, show: bool = False,
                         seed: int = 20261129, experiments=None):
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
        print("matplotlib not available; skipping P1.5 plot")
        return None
    axes = fig.subplots(4, 3)
    s = int(seed)

    # (0,0) true baseline vs fast tracker vs slow anchor
    ds = generate_adaptation_dataset(_cfg(seed=s + 1, baseline_step=StepSpec(300, [2.0]),
                                          events=[EventSpec(500, 540, [3.0])]))
    at = AnchorTracker(KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[1e-4]],
                                             measurement_cov=[[0.25]]),
                       EMABaselineTracker([1.0], 20.0), gate_anchor=HuberInfluenceGate(1.0))
    r = _run_anchor(at, ds)
    t = ds.timestamps
    axes[0, 0].plot(t, ds.ground_truth.b[:, 0], "k-", label="true b [SYNTHETIC]")
    axes[0, 0].plot(t, r["fast"][:, 0], "C1--", alpha=0.8, label="fast tracker (est)")
    axes[0, 0].plot(t, r["anchor"][:, 0], "C0-", alpha=0.8, label="slow anchor (est)")
    axes[0, 0].set_title("Truth vs fast vs anchor [SYNTHETIC]")
    axes[0, 0].legend(fontsize=7)

    # (0,1) event contamination and recovery
    ds = generate_adaptation_dataset(_cfg(seed=s + 2, events=[EventSpec(300, 340, [3.0])]))
    ung = _run_tracker(EMABaselineTracker([1.0], 30.0), ds)
    gat = _run_tracker(EMABaselineTracker([1.0], 30.0), ds, gate=ResidualGate(2.5))
    axes[0, 1].plot(t, ds.ground_truth.b[:, 0], "k-", label="true b")
    axes[0, 1].plot(t, ung["means"][:, 0], "C3-", label="ungated (est)")
    axes[0, 1].plot(t, gat["means"][:, 0], "C2-", label="residual-gated (est)")
    axes[0, 1].axvspan(300, 340, color="red", alpha=0.15, label="temporary event")
    axes[0, 1].set_title("Contamination & recovery [SYNTHETIC]")
    axes[0, 1].legend(fontsize=7)

    # (0,2) gradual drift under different methods
    ds = generate_adaptation_dataset(_cfg(seed=s + 3, baseline_drift=DriftSpec(100, [0.01])))
    axes[0, 2].plot(t, ds.ground_truth.b[:, 0], "k-", label="true b")
    for T, c in ((20.0, "C1"), (200.0, "C3")):
        run = _run_tracker(EMABaselineTracker([1.0], T), ds)
        axes[0, 2].plot(t, run["means"][:, 0], c + "--", label=f"EMA T={T:g} (est)")
    rw = _run_tracker(KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.05]],
                                            measurement_cov=[[0.25]]), ds)
    ou = _run_tracker(KalmanBaselineTracker([1.0], [[0.25]], transition="ou", timescale=200.0,
                                            stationary_cov=[[0.5]], reversion_level=[1.0],
                                            measurement_cov=[[0.25]]), ds)
    axes[0, 2].plot(t, rw["means"][:, 0], "C0-", label="Kalman RW (est)")
    axes[0, 2].plot(t, ou["means"][:, 0], "C4-", label="OU (est)")
    axes[0, 2].set_title("Gradual drift: methods [SYNTHETIC]")
    axes[0, 2].legend(fontsize=7)

    # (1,0) sudden shift and adaptation delay
    ds = generate_adaptation_dataset(_cfg(seed=s + 4, baseline_step=StepSpec(300, [2.0])))
    axes[1, 0].plot(t, ds.ground_truth.b[:, 0], "k-", label="true b")
    for T, c in ((30.0, "C1"), (150.0, "C3")):
        run = _run_tracker(EMABaselineTracker([1.0], T), ds)
        axes[1, 0].plot(t, run["means"][:, 0], c + "--", label=f"EMA T={T:g} (est)")
    axes[1, 0].axvline(300, color="k", ls=":", lw=1)
    axes[1, 0].set_title("Sudden persistent shift [SYNTHETIC]")
    axes[1, 0].legend(fontsize=7)

    # (1,1) anchor-to-tracker divergence
    axes[1, 1].plot(t, r["divergence"], "C5-")
    axes[1, 1].set_title("Anchor-to-tracker divergence [SYNTHETIC]")
    axes[1, 1].set_xlabel("time")

    # (1,2) candidate probation and promotion
    ds = generate_adaptation_dataset(_cfg(seed=s + 5, baseline_step=StepSpec(300, [2.0])))
    at = AnchorTracker(KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[1e-4]],
                                             measurement_cov=[[0.25]]),
                       EMABaselineTracker([1.0], 20.0),
                       gate_anchor=HuberInfluenceGate(1.0),
                       candidate_manager=CandidateManager(probation_time=60.0,
                                                          min_effective_info=20.0),
                       max_promotion_step=1.0)
    r2 = _run_anchor(at, ds)
    axes[1, 2].plot(t, ds.ground_truth.b[:, 0], "k-", label="true b")
    axes[1, 2].plot(t, r2["anchor"][:, 0], "C0-", label="anchor (est)")
    for ev in at.manager.history:
        axes[1, 2].axvline(ev.t, color="C2" if ev.kind == "promoted" else "C3",
                           ls="--", lw=1)
    axes[1, 2].set_title("Candidate probation / promotion [SYNTHETIC]")
    axes[1, 2].legend(fontsize=7)

    # (2,0) correlated noise: naive vs correlation-aware
    ds = generate_adaptation_dataset(_cfg(duration=700, seed=s + 6,
                                          measurement_cov=[[1.0]], ar1_phi=0.8))
    inner_n = EMABaselineTracker([1.0], 15.0)
    inner_a = EMABaselineTracker([1.0], 15.0)
    wrap = CorrelationAwareTracker(inner_a, block_duration=20.0, correlation_phi=0.8)
    v = ds.get_observations_view()
    mn, ma = np.empty(700), np.empty(700)
    for i in range(700):
        inner_n.update(v["observations"][i], float(i),
                       measurement_cov=v["measurement_covariances"][i],
                       valid_mask=v["valid_mask"][i])
        wrap.update(v["observations"][i], float(i),
                    measurement_cov=v["measurement_covariances"][i],
                    valid_mask=v["valid_mask"][i])
        mn[i], ma[i] = inner_n.posterior_mean()[0], inner_a.posterior_mean()[0]
    axes[2, 0].plot(t, ds.ground_truth.b[:, 0], "k-", label="true b")
    axes[2, 0].plot(t, mn, "C3-", alpha=0.8, label="naive EMA (est)")
    axes[2, 0].plot(t, ma, "C0-", alpha=0.8, label="block-GLS aware (est)")
    axes[2, 0].set_title("AR(1) noise: naive vs aware [SYNTHETIC]")
    axes[2, 0].legend(fontsize=7)

    # (2,1) missing observations
    ds = generate_adaptation_dataset(_cfg(seed=s + 7,
                                          missing=MissingSpec(intervals=[(300, 420)])))
    kal = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                measurement_cov=[[0.25]])
    run = _run_tracker(kal, ds)
    axes[2, 1].plot(t, ds.ground_truth.b[:, 0], "k-", label="true b")
    axes[2, 1].plot(t, run["means"][:, 0], "C0-", label="Kalman (est)")
    axes[2, 1].axvspan(300, 420, color="grey", alpha=0.25, label="missing rows")
    axes[2, 1].set_title("Missing observations [SYNTHETIC]")
    axes[2, 1].legend(fontsize=7)

    # (2,2) channel change vs genuine baseline change
    ds_ch = generate_adaptation_dataset(_cfg(seed=s + 8,
                                             channel_changes=[ChannelSpec(300, [2.0])]))
    ds_b = generate_adaptation_dataset(_cfg(seed=s + 8, baseline_step=StepSpec(300, [2.0])))
    rc = _run_tracker(EMABaselineTracker([1.0], 30.0), ds_ch)
    rb = _run_tracker(EMABaselineTracker([1.0], 30.0), ds_b)
    axes[2, 2].plot(t, ds_ch.ground_truth.b[:, 0], "k-", label="true b (both)")
    axes[2, 2].plot(t, rc["means"][:, 0], "C3--", label="channel shift (est)")
    axes[2, 2].plot(t, rb["means"][:, 0], "C0--", label="behaviour shift (est)")
    axes[2, 2].set_title("Channel vs behaviour: NON-IDENTIFIABLE [SYNTHETIC]")
    axes[2, 2].legend(fontsize=7)

    # (3,0) posterior uncertainty over time
    axes[3, 0].plot(t, run["cov_trace"], "C4-")
    axes[3, 0].set_title("Posterior variance (missing gap grows P) [SYNTHETIC]")
    axes[3, 0].set_xlabel("time")

    # (3,1) timescale trade-off
    if experiments is not None and "exp13_timescale_sensitivity" in experiments:
        tab = experiments["exp13_timescale_sensitivity"]
        xs = [v["shift_delay"] for v in tab.values() if v["shift_delay"] is not None]
        ys = [v["event_contamination"] for v in tab.values() if v["shift_delay"] is not None]
        axes[3, 1].plot(xs, ys, "o-")
        for k, v in tab.items():
            if v["shift_delay"] is not None:
                axes[3, 1].annotate(f"T={k}", (v["shift_delay"], v["event_contamination"]))
    axes[3, 1].set_xlabel("adaptation delay (responsiveness)")
    axes[3, 1].set_ylabel("event contamination (stability)")
    axes[3, 1].set_title("Timescale trade-off [SYNTHETIC]")

    # (3,2) long-run stability
    ds = generate_adaptation_dataset(_cfg(duration=5000, seed=s + 9))
    kal = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[1e-4]],
                                measurement_cov=[[0.25]])
    run = _run_tracker(kal, ds)
    tt = ds.timestamps
    axes[3, 2].plot(tt, run["means"][:, 0], "C0-", label="Kalman mean (est)")
    axes[3, 2].plot(tt, ds.ground_truth.b[:, 0], "k--", label="true b")
    ax2 = axes[3, 2].twinx()
    ax2.plot(tt, run["cov_trace"], "C4-", alpha=0.6, label="P trace")
    axes[3, 2].set_title("Long-run stability [SYNTHETIC]")
    axes[3, 2].legend(fontsize=7, loc="upper left")

    fig.suptitle("AIS-0 P1.5 Baseline Adaptation Diagnostics (SYNTHETIC DATA ONLY)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=100)
        print(f"saved plot -> {save_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig
