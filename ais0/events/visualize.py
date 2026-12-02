"""Synthetic diagnostic plots for P1.8 (truth vs estimate, clearly labelled)."""
from __future__ import annotations
import os
from typing import Optional
import numpy as np
from .segmenter import EventSegmenter, EventSegmenterConfig, EventState
from .hmm import TwoStateHMM
from .simulate import simulate_event_stream, make_evidence

__all__ = ["plot_p18_diagnostics"]


def plot_p18_diagnostics(save_path: Optional[str] = None, show: bool = False,
                         seed: int = 20261201, experiments=None):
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
        print("matplotlib not available; skipping P1.8 plot")
        return None
    axes = fig.subplots(4, 4)
    cfg = EventSegmenterConfig()
    T = 200

    def _run(events, missing=(), noise="iid", phi=0.0, method="absz"):
        s = simulate_event_stream(seed, T=T, events=events, noise=noise, phi=phi,
                                  missing=missing)
        ev = make_evidence(s["y"], s["mask"], method, phi=phi)
        seg = EventSegmenter(cfg)
        seg.run(s["times"], ev, s["mask"])
        return s, ev, seg

    # (0,0) truth vs estimated interval
    s, ev, seg = _run([{"on": 60, "off": 120, "amp": 4.0}])
    ax = axes[0, 0]
    ax.plot(s["times"], s["y"], "k-", lw=0.6, alpha=0.6, label="obs [SYNTH]")
    for (a, b) in s["true_intervals"]:
        ax.axvspan(a, b, color="green", alpha=0.15, label="true event")
    for e in seg.events:
        ax.axvspan(e.estimated_onset, e.estimated_offset or T, color="red",
                   alpha=0.15, label="estimated")
    ax.set_title("Truth vs estimated [SYNTHETIC]")
    ax.legend(fontsize=6)

    # (0,1) candidate vs confirmed onset
    ax = axes[0, 1]
    ax.plot(s["times"], ev, "C0-", lw=0.7, label="evidence")
    ax.axhline(cfg.h_on, color="r", ls="--", label="h_on")
    ax.axhline(cfg.h_off, color="orange", ls="--", label="h_off")
    for c in seg.candidate_onsets:
        ax.axvline(c, color="gray", ls=":", lw=1)
    for e in seg.events:
        ax.axvline(e.confirmation_time, color="green", lw=1)
    ax.set_title("Candidate vs confirmed onset [SYNTHETIC]")
    ax.legend(fontsize=6)

    # (0,2) state trajectory
    ax = axes[0, 2]
    code = {EventState.INACTIVE: 0, EventState.CANDIDATE: 1, EventState.ACTIVE: 2,
            EventState.ENDING: 3, EventState.UNCERTAIN: 4}
    ax.step(s["times"], [code[x] for x in seg.states], where="post")
    ax.set_yticks(range(5))
    ax.set_yticklabels(["INACT", "CAND", "ACTIVE", "ENDING", "UNC"], fontsize=6)
    ax.set_title("State machine [SYNTHETIC]")

    # (0,3) short transient rejected
    s2, ev2, seg2 = _run([{"on": 80, "off": 82, "amp": 4.0}])
    ax = axes[0, 3]
    ax.plot(s2["times"], ev2, "C0-", lw=0.7)
    ax.axhline(cfg.h_on, color="r", ls="--")
    ax.set_title(f"Transient rejected (conf={len(seg2.events)}) [SYNTH]")

    # (1,0) brief dip bridged
    s3, ev3, seg3 = _run([{"on": 50, "off": 140, "amp": 4.0}])
    ev3b = ev3.copy()
    ev3b[90:93] = 0.2
    seg3b = EventSegmenter(cfg)
    seg3b.run(s3["times"], ev3b, s3["mask"])
    ax = axes[1, 0]
    ax.plot(s3["times"], ev3b, "C0-", lw=0.7)
    ax.set_title(f"Dip bridged (#events={len(seg3b.events)}) [SYNTH]")

    # (1,1) two events, long gap
    s4, ev4, seg4 = _run([{"on": 30, "off": 60, "amp": 4.0},
                          {"on": 110, "off": 140, "amp": 4.0}])
    ax = axes[1, 1]
    ax.plot(s4["times"], ev4, "C0-", lw=0.7)
    ax.set_title(f"Two events (#={len(seg4.events)}) [SYNTH]")

    # (1,2) missing during event -> uncertain
    s5, ev5, seg5 = _run([{"on": 50, "off": 150, "amp": 4.0}], missing=[(80, 120)])
    ax = axes[1, 2]
    ax.plot(s5["times"], np.where(s5["mask"], s5["y"], np.nan), "k-", lw=0.6)
    ax.axvspan(80, 120, color="grey", alpha=0.3, label="missing")
    ax.set_title("Missing during event [SYNTH]")
    ax.legend(fontsize=6)

    # (1,3) irregular sampling
    s6 = simulate_event_stream(seed, T=T, events=[{"on": 60, "off": 120, "amp": 4.0}],
                               irregular=True)
    ev6 = make_evidence(s6["y"], s6["mask"], "absz")
    seg6 = EventSegmenter(cfg)
    seg6.run(s6["times"], ev6, s6["mask"])
    ax = axes[1, 3]
    ax.plot(s6["times"], ev6, "C0-", lw=0.7)
    ax.set_title("Irregular timestamps [SYNTH]")

    # (2,0) gradual onset
    s7, ev7, seg7 = _run([{"on": 60, "off": 130, "amp": 4.0, "shape": "ramp"}])
    ax = axes[2, 0]
    ax.plot(s7["times"], ev7, "C0-", lw=0.7)
    ax.axvline(60, color="green", ls="--", label="true onset")
    if seg7.events:
        ax.axvline(seg7.events[0].estimated_onset, color="red", ls=":", label="est")
    ax.set_title("Gradual onset [SYNTH]")
    ax.legend(fontsize=6)

    # (2,1) HMM smoothing
    hmm = TwoStateHMM(mu0=0.0, mu1=4.0, sigma=1.0)
    s8, _, _ = _run([{"on": 60, "off": 120, "amp": 4.0}])
    y8 = np.where(s8["mask"], s8["y"], 0.0)
    fp = hmm.filter_probs(y8, s8["mask"])[:, 1]
    sp = hmm.smooth_probs(y8, s8["mask"])[:, 1]
    ax = axes[2, 1]
    ax.plot(s8["times"], fp, label="online filter")
    ax.plot(s8["times"], sp, label="retrospective")
    ax.axvspan(60, 120, color="green", alpha=0.1)
    ax.set_title("Online vs smoothed P(event) [SYNTH]")
    ax.legend(fontsize=6)

    # (2,2) persistent shift = censored
    s9 = simulate_event_stream(seed, T=T)
    s9["y"][100:] += 4.0
    ev9 = make_evidence(s9["y"], s9["mask"], "absz")
    seg9 = EventSegmenter(cfg)
    seg9.run(s9["times"], ev9, s9["mask"])
    ax = axes[2, 2]
    ax.plot(s9["times"], ev9, "C0-", lw=0.7)
    ax.set_title("Persistent shift (no offset) [SYNTH]")

    # (2,3) heavy-tail null false events
    s10 = simulate_event_stream(seed, T=T, noise="heavy")
    ev10 = make_evidence(s10["y"], s10["mask"], "absz")
    seg10 = EventSegmenter(cfg)
    seg10.run(s10["times"], ev10, s10["mask"])
    ax = axes[2, 3]
    ax.plot(s10["times"], ev10, "C0-", lw=0.7)
    ax.set_title(f"Heavy-tail null (#conf={len(seg10.events)}) [SYNTH]")

    # (3,0) null false candidates
    s11, ev11, seg11 = _run([])
    ax = axes[3, 0]
    ax.plot(s11["times"], ev11, "C0-", lw=0.7)
    ax.axhline(cfg.h_on, color="r", ls="--")
    ax.set_title(f"Null: cand={len(seg11.candidate_onsets)} [SYNTH]")

    # (3,1) baseline adaptation interaction
    ax = axes[3, 1]
    if experiments and "exp22_baseline_contamination" in experiments:
        e = experiments["exp22_baseline_contamination"]
        ax.bar(["free", "event-gated"], [e["free_adapt_final_bias"],
                                          e["event_gated_final_bias"]])
    ax.set_title("Baseline bias after long event [SYNTH]")

    # (3,2) hysteresis sensitivity
    ax = axes[3, 2]
    if experiments and "exp27_hysteresis_sensitivity" in experiments:
        tab = experiments["exp27_hysteresis_sensitivity"]
        xs = list(tab.keys())
        ax.bar(xs, [tab[x]["f1"] for x in xs])
    ax.set_title("Hysteresis sensitivity [SYNTH]")

    # (3,3) gap-bridging sensitivity
    ax = axes[3, 3]
    if experiments and "exp28_gap_bridging_sensitivity" in experiments:
        tab = experiments["exp28_gap_bridging_sensitivity"]
        xs = list(tab.keys())
        ax.bar(xs, [tab[x]["merge"] for x in xs])
    ax.set_title("Gap-bridging merge rate [SYNTH]")

    fig.suptitle("AIS-0 P1.8 Event Persistence Diagnostics (SYNTHETIC DATA ONLY)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=100)
        print(f"saved plot -> {save_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig
