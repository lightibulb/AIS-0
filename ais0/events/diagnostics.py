"""P1.8 experiments E1-E30. Ground truth drives EVALUATION only; the segmenter
and the HMM receive observations and masks, never event labels or future data.
"""
from __future__ import annotations
import time
from typing import Any, Dict
import numpy as np
from .segmenter import EventSegmenter, EventSegmenterConfig
from .hmm import TwoStateHMM
from .simulate import simulate_event_stream, make_evidence
from .evaluation import evaluate_segmentation, candidate_vs_confirmed
from .intervals import times_to_index_intervals

__all__ = ["run_p18_experiments", "DEFAULT_CONFIG"]

DEFAULT_CONFIG = EventSegmenterConfig(h_on=2.5, h_off=1.0, min_confirm_dur=3.0,
                                      max_gap=5.0, uncertain_gap=6.0, max_candidate_dur=60.0)


def _segment(times, y, mask, cfg, method="absz", mu0=0.0, sigma=1.0, phi=0.0):
    ev = make_evidence(y, mask, method, mu0, sigma, phi)
    seg = EventSegmenter(cfg)
    seg.run(times, ev, mask)
    return seg


def _pred_ivs(seg):
    return [(e.estimated_onset, e.estimated_offset) for e in seg.events
            if e.estimated_offset is not None]


def _mean_dicts(ds):
    out = {}
    for k in ds[0]:
        vals = [d[k] for d in ds if np.isfinite(d.get(k, np.nan))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def run_p18_experiments(seed: int = 20261201, n_reps: int = 8) -> Dict[str, Any]:
    results: Dict[str, Any] = {"seed": int(seed), "is_synthetic": True}
    timings: Dict[str, float] = {}

    def record(name, payload, t0):
        results[name] = payload
        timings[name] = time.perf_counter() - t0

    T, dt, sigma, amp = 200, 1.0, 1.0, 4.0
    cfg = DEFAULT_CONFIG

    # E1 stable null: candidates may appear, confirmed events must be rare ----
    t0 = time.perf_counter()
    n_conf = n_cand = 0
    for r in range(n_reps):
        s = simulate_event_stream(seed + r, T=T, dt=dt, sigma=sigma)
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        n_conf += len(_pred_ivs(seg))
        n_cand += len(seg.candidate_onsets)
    record("exp1_stable_null", {"false_confirmed_per_seq": n_conf / n_reps,
                                "candidates_per_seq": n_cand / n_reps,
                                "n_reps": n_reps}, t0)

    # E2 abrupt event ---------------------------------------------------------
    t0 = time.perf_counter()
    rows = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 100 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 60, "off": 120, "amp": amp}])
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
    m = _mean_dicts(rows)
    record("exp2_abrupt_event", {"recall": m["recall"], "f1": m["f1"],
                                 "mae_onset": m["mae_onset"],
                                 "mae_offset": m["mae_offset"]}, t0)

    # E3 gradual onset --------------------------------------------------------
    t0 = time.perf_counter()
    rows = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 200 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 60, "off": 130, "amp": amp,
                                           "shape": "ramp"}])
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
    m = _mean_dicts(rows)
    record("exp3_gradual_onset", {"recall": m["recall"],
                                  "mean_onset_err": m["mean_onset_err"],
                                  "note": "estimated onset is retrospective and "
                                          "typically later than the ramp start"}, t0)

    # E4 gradual offset -------------------------------------------------------
    t0 = time.perf_counter()
    rows = []
    for r in range(n_reps):
        ev_on = 60
        ev_off = 130
        s = simulate_event_stream(seed + 300 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": ev_on, "off": ev_off, "amp": amp}])
        ramp_len = 20
        for k in range(ramp_len):
            idx = ev_off - ramp_len + k
            if 0 <= idx < T:
                s["signal"][idx] = 0.0
                s["y"][idx] = s["y"][idx] - amp * (1.0 - k / ramp_len)
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
    m = _mean_dicts(rows)
    record("exp4_gradual_offset", {"recall": m["recall"],
                                   "mean_offset_err": m["mean_offset_err"]}, t0)

    # E5 short transient (may be suppressed by persistence) -------------------
        # ---------- E5: short transients are suppressed by persistence ----------
    t0 = time.perf_counter()
    cfg5 = EventSegmenterConfig(h_on=2.5, h_off=1.0, min_confirm_dur=3.0,
                                max_gap=5.0, uncertain_gap=6.0)
    rec5 = {}
    for dur in (2, 4, 8):
        confirmed = 0
        for r in range(n_reps):
            rng = np.random.default_rng(seed + 5000 + dur * 100 + r)
            T5 = 120
            ev5 = np.full(T5, 0.2)
            on5 = 50
            ev5[on5:on5 + dur] = 4.0 + 0.1 * rng.standard_normal(dur)
            seg5 = EventSegmenter(cfg5)
            seg5.run(np.arange(T5, dtype=float), ev5, np.ones(T5, dtype=bool))
            if any(e.confirmation_time is not None for e in seg5.events):
                confirmed += 1
        rec5["recall_dur%d" % dur] = confirmed / n_reps
    rec5["note"] = ("persistence (min_confirm_dur) deliberately suppresses "
                    "sub-duration transients; dur=2 cannot confirm")
    record("exp5_short_transient", rec5, t0)

    # E6 long persistent event ------------------------------------------------
    t0 = time.perf_counter()
    rows = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 500 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 40, "off": 170, "amp": amp}])
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
    m = _mean_dicts(rows)
    record("exp6_long_event", {"recall": m["recall"], "fragmentation": m["fragmentation"]}, t0)

    # E7 brief dips inside an event are bridged, not split ---------------------
    t0 = time.perf_counter()
    frags = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 600 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 50, "off": 140, "amp": amp}])
        for idx in range(90, 93):
            s["y"][idx] = 0.0
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        frags.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T)["fragmentation"])
    record("exp7_brief_dips", {"mean_fragmentation": float(np.mean(frags)),
                               "note": "1.0 means one predicted event, i.e. dips bridged"}, t0)

    # E8/E9 two events separated by short vs long gap --------------------------
    t0 = time.perf_counter()
    # Use more reps for these multi-event scenarios to stabilize recall estimates
    reps_gap = max(n_reps * 3, 24)
    
    def _two(gap):
        rows = []
        for r in range(reps_gap):
            # Use distinct seed offsets to ensure independent streams
            stream_seed = seed + 700 + r * 100 + int(gap)
            s = simulate_event_stream(stream_seed, T=T, dt=dt, sigma=sigma,
                                      events=[{"on": 40, "off": 70, "amp": amp},
                                              {"on": 70 + gap, "off": 100 + gap,
                                               "amp": amp}])
            seg = _segment(s["times"], s["y"], s["mask"], cfg)
            rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
        return _mean_dicts(rows)
    e8 = _two(3)
    e9 = _two(40)
    record("exp8_short_gap_two_events", {"recall": e8["recall"], "merge": e8["merge"]}, t0)
    record("exp9_long_gap_two_events", {"recall": e9["recall"], "merge": e9["merge"]}, t0)

    # E10 multiple closely spaced events --------------------------------------
    t0 = time.perf_counter()
    rows = []
    for r in range(n_reps):
        evs = [{"on": 30 + 25 * k, "off": 42 + 25 * k, "amp": amp} for k in range(5)]
        s = simulate_event_stream(seed + 800 + r, T=T, dt=dt, sigma=sigma, events=evs)
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
    m = _mean_dicts(rows)
    record("exp10_closely_spaced", {"recall": m["recall"], "precision": m["precision"]}, t0)

    # E11 overlapping events (representation limit) ---------------------------
    t0 = time.perf_counter()
    rows = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 900 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 50, "off": 110, "amp": amp},
                                          {"on": 70, "off": 130, "amp": amp * 0.5}])
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
    m = _mean_dicts(rows)
    record("exp11_overlapping", {"n_true": m["n_true"], "n_pred": m["n_pred"],
                                 "note": "single-active-state segmenter cannot emit "
                                         "two overlapping intervals; overlap is a "
                                         "documented representation limit"}, t0)

    # E12 event with missing observations -------------------------------------
    t0 = time.perf_counter()
    recalls, uncertain_flags = [], []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 1000 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 60, "off": 130, "amp": amp}],
                                  missing=[(85, 100)])
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        met = evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T)
        recalls.append(met["recall"])
        uncertain_flags.append(any(e.uncertain for e in seg.events))
    record("exp12_missing_observations", {"recall": float(np.mean(recalls)),
                                          "frac_uncertain": float(np.mean(uncertain_flags)),
                                          "note": "missing neither confirms nor cancels"}, t0)

    # E13 low-quality measurements -------------------------------------------
    t0 = time.perf_counter()
    rows = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1100 + r)
        s = simulate_event_stream(seed + 1100 + r, T=T, dt=dt, sigma=1.0,
                                  events=[{"on": 60, "off": 120, "amp": amp}])
        q = rng.uniform(0.3, 1.0, size=T)
        s["y"] = s["signal"] + rng.normal(0.0, 1.0 / np.sqrt(q), size=T)
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
    m = _mean_dicts(rows)
    record("exp13_low_quality", {"recall": m["recall"], "f1": m["f1"]}, t0)

    # E14 AR(1) noise: level statistic vs innovation attenuation ----------------
    # A rectangular event is a LEVEL shift. The one-step AR(1) innovation of a
    # plateau is delta*(1-phi) + eta_t, so the body is attenuated by (1-phi)=0.2
    # and becomes invisible to a per-step threshold. Detection uses the
    # level-aware statistic (|y-mu0|/sigma_stationary); the innovation arm is
    # run only to EXECUTABLY document the attenuation (spec sec.10).
    t0 = time.perf_counter()
    reps_14 = max(n_reps, 16)
    level_rows, innov_rows = [], []
    for r in range(reps_14):
        st = simulate_event_stream(seed + 1200 + r * 100, T=T, dt=dt, sigma=sigma,
                                   phi=0.8, noise="ar1",
                                   events=[{"on": 60, "off": 120, "amp": amp}])
        seg_lvl = _segment(st["times"], st["y"], st["mask"], cfg, method="absz")
        level_rows.append(evaluate_segmentation(st["true_intervals"],
                                                _pred_ivs(seg_lvl), T))
        seg_inv = _segment(st["times"], st["y"], st["mask"], cfg,
                           method="ar1", phi=0.8)
        innov_rows.append(evaluate_segmentation(st["true_intervals"],
                                                _pred_ivs(seg_inv), T))
    ml = _mean_dicts(level_rows)
    mi = _mean_dicts(innov_rows)
    record("exp14_ar1_noise", {
        "recall": ml["recall"], "f1": ml["f1"],
        "innovation_recall": mi["recall"], "innovation_f1": mi["f1"],
        "attenuation_factor": float(1.0 - 0.8), "n_reps": reps_14,
        "note": ("level statistic detects the plateau; AR(1) innovations attenuate "
                 "it by (1-phi)=0.2 so the innovation arm misses it -- documented, "
                 "not concealed"),
    }, t0)

    # E15 multivariate correlated noise --------------------------------------
    t0 = time.perf_counter()
    recalls = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1300 + r)
        C = np.array([[1.0, 0.8], [0.8, 1.0]])
        L = np.linalg.cholesky(C)
        n2 = rng.standard_normal((T, 2)) @ L.T
        sig = np.zeros(T)
        sig[60:120] = amp
        y2 = np.stack([sig, np.zeros(T)], axis=1) + n2
        mask = np.ones(T, dtype=bool)
        ev = np.max(np.abs(y2), axis=1)
        seg = EventSegmenter(cfg)
        seg.run(np.arange(T, dtype=float), ev, mask)
        recalls.append(evaluate_segmentation([(60, 120)], _pred_ivs(seg), T)["recall"])
    record("exp15_multivariate_noise", {"recall": float(np.mean(recalls))}, t0)

    # E16 irregular sampling: duration-aware persistence (F3) ------------------
    t0 = time.perf_counter()
    recs16 = []
    for r in range(n_reps):
        s16 = simulate_event_stream(seed + 1400 + r, T=T, dt=dt, sigma=sigma,
                                    events=[{"on": 60, "off": 120, "amp": amp}],
                                    irregular=True)
        ev16 = make_evidence(s16["y"], s16["mask"], "absz")
        seg16 = EventSegmenter(DEFAULT_CONFIG)
        seg16.run(s16["times"], ev16, s16["mask"])
        last16 = float(s16["times"][-1])
        pred16 = [(float(e.estimated_onset),
                   float(e.estimated_offset) if e.estimated_offset is not None else last16)
                  for e in seg16.events]
        pred16_idx = times_to_index_intervals(pred16, s16["times"])
        recs16.append(evaluate_segmentation(s16["true_intervals"], pred16_idx, T))
    def _avg16(key):
        return float(np.mean([x[key] for x in recs16])) if recs16 else 0.0
    record("exp16_irregular_sampling", {
        "recall": _avg16("recall"), "f1": _avg16("f1"),
        "note": "persistence ran on elapsed time; predictions mapped onto the "
                "sampling grid before evaluation (F3)"}, t0)

    # E17 prolonged gap during an event ---------------------------------------
    t0 = time.perf_counter()
    recalls, uncertain = [], []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 1500 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 50, "off": 150, "amp": amp}],
                                  missing=[(80, 120)])
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        recalls.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T)["recall"])
        uncertain.append(any(e.uncertain for e in seg.events))
    record("exp17_prolonged_gap", {"recall": float(np.mean(recalls)),
                                   "frac_uncertain": float(np.mean(uncertain)),
                                   "note": "a long gap must not be read as offset"}, t0)

    # E18/E19 false candidates vs persistence rejection -----------------------
    t0 = time.perf_counter()
    cvc_null = {"n_candidates": 0, "n_confirmed": 0, "false_candidates": 0}
    for r in range(n_reps):
        s = simulate_event_stream(seed + 1600 + r, T=T, dt=dt, sigma=sigma)
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        d = candidate_vs_confirmed(seg.candidate_onsets, _pred_ivs(seg), [], tolerance=5)
        for k in cvc_null:
            cvc_null[k] += d[k]
    brief_conf = 0
    for r in range(n_reps):
        s = simulate_event_stream(seed + 1700 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 80, "off": 82, "amp": amp}])
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        brief_conf += len(_pred_ivs(seg))
    record("exp18_false_candidates", {"null_candidates": cvc_null["n_candidates"] / n_reps,
                                      "null_confirmed": cvc_null["n_confirmed"] / n_reps}, t0)
    record("exp19_brief_false_change", {"confirmed_per_seq": brief_conf / n_reps,
                                        "note": "persistence rejects sub-duration blips"}, t0)

    # E20 gradual drift is not an event ---------------------------------------
    t0 = time.perf_counter()
    conf = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 1800 + r, T=T, dt=dt, sigma=sigma)
        drift = np.linspace(0.0, 1.5, T)
        s["y"] = s["y"] + drift
        s["signal"] = s["signal"] + drift
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        conf.append(len(_pred_ivs(seg)))
    record("exp20_gradual_drift", {"confirmed_per_seq": float(np.mean(conf)),
                                   "note": "slow drift stays under h_on"}, t0)

    # E21 persistent channel-like shift ---------------------------------------
    t0 = time.perf_counter()
    censored = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 1900 + r, T=T, dt=dt, sigma=sigma)
        s["y"][100:] += 4.0
        s["signal"][100:] += 4.0
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        censored.append(any(e.censored for e in seg.events))
    record("exp21_channel_shift", {"censored_event_frac": float(np.mean(censored)),
                                   "note": "a permanent change never confirms an offset; "
                                           "statistical change != bounded event"}, t0)

    # E22 baseline adaptation interaction (CAUSAL online gating, F6) ----------
    t0 = time.perf_counter()
    from ais0.adaptation import EMABaselineTracker
    free_err, gated_err = [], []
    for r in range(n_reps):
        s22 = simulate_event_stream(seed + 2000 + r, T=T, dt=dt, sigma=sigma,
                                    events=[{"on": 60, "off": 150, "amp": amp}])
        ev22 = make_evidence(s22["y"], s22["mask"], "absz")
        seg22 = EventSegmenter(DEFAULT_CONFIG)
        tr_free = EMABaselineTracker([0.0], 30.0)
        tr_gated = EMABaselineTracker([0.0], 30.0)
        for tt in range(T):
            obs = bool(s22["mask"][tt])
            seg22.step(float(tt), float(ev22[tt]), obs)
            x = [float(s22["y"][tt])] if obs else [np.nan]
            # A missing sample advances the EMA clock without moving the mean
            # (valid_mask=[False]); else the next real sample sees a huge dt.
            tr_free.update(x, float(tt), valid_mask=[obs])
            tr_gated.update(x, float(tt), valid_mask=[obs and not seg22.has_open_event])
        free_err.append(abs(float(tr_free.posterior_mean()[0])))
        gated_err.append(abs(float(tr_gated.posterior_mean()[0])))
    record("exp22_baseline_contamination", {
        "free_adapt_final_bias": float(np.mean(free_err)),
        "event_gated_final_bias": float(np.mean(gated_err)),
        "gating": "online_state",
        "note": "gating uses the segmenter's LIVE confirmed-event state at each t "
                "(causal, no finalized intervals); confirmation latency leaks a few "
                "onset samples into the gated baseline. Missing samples advance the "
                "EMA clock without updating the mean.",
    }, t0)

    # E23 intermittent evidence -----------------------------------------------
    t0 = time.perf_counter()
    recalls = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 2100 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 60, "off": 140, "amp": amp}])
        idx = np.arange(70, 130, 10)
        s["y"][idx] = 0.0
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        recalls.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T)["recall"])
    record("exp23_intermittent_evidence", {"recall": float(np.mean(recalls))}, t0)

    # E24 duration misspecification (geometric HMM) ----------------------------
    t0 = time.perf_counter()
    hmm = TwoStateHMM(mu0=0.0, mu1=amp, sigma=sigma, p_on=0.05, p_off=0.15)
    rows = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 2200 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 60, "off": 120, "amp": amp}])
        y = np.where(s["mask"], s["y"], 0.0)
        sp = hmm.smooth_probs(y, s["mask"])[:, 1]
        ivs = TwoStateHMM.prob_intervals(sp, 0.5)
        rows.append(evaluate_segmentation(s["true_intervals"], ivs, T))
    m = _mean_dicts(rows)
    record("exp24_duration_misspec", {"recall": m["recall"], "f1": m["f1"],
                                      "note": "geometric duration is an assumption, "
                                              "not a law"}, t0)

    # E25 boundary uncertainty from smoothing ---------------------------------
    t0 = time.perf_counter()
    widths = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 2300 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 60, "off": 120, "amp": amp}])
        y = np.where(s["mask"], s["y"], 0.0)
        sp = hmm.smooth_probs(y, s["mask"])[:, 1]
        band = np.flatnonzero((sp > 0.2) & (sp < 0.8))
        widths.append(float(band.size))
    record("exp25_boundary_uncertainty", {"mean_transition_band_frames": float(np.mean(widths)),
                                          "note": "0.2<P<0.8 frames are boundary-uncertain"}, t0)

    # E26 online vs retrospective onset ---------------------------------------
    t0 = time.perf_counter()
    online_err, smooth_err = [], []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 2400 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 60, "off": 120, "amp": amp}])
        y = np.where(s["mask"], s["y"], 0.0)
        fp = hmm.filter_probs(y, s["mask"])[:, 1]
        sp = hmm.smooth_probs(y, s["mask"])[:, 1]
        fi = TwoStateHMM.prob_intervals(fp, 0.5)
        si = TwoStateHMM.prob_intervals(sp, 0.5)
        if fi:
            online_err.append(abs(fi[0][0] - 60))
        if si:
            smooth_err.append(abs(si[0][0] - 60))
    record("exp26_online_vs_retrospective", {
        "online_mean_onset_err": float(np.mean(online_err)) if online_err else float("nan"),
        "smooth_mean_onset_err": float(np.mean(smooth_err)) if smooth_err else float("nan"),
        "note": "smoothing uses future data; it is not a causal online result"}, t0)

    # E27 hysteresis sensitivity ----------------------------------------------
    t0 = time.perf_counter()
    tab = {}
    for h_off in (0.5, 1.0, 1.8):
        c2 = EventSegmenterConfig(h_on=2.5, h_off=h_off, min_confirm_dur=3.0,
                                  max_gap=5.0, uncertain_gap=6.0)
        rows = []
        for r in range(n_reps):
            s = simulate_event_stream(seed + 2500 + r, T=T, dt=dt, sigma=sigma,
                                      events=[{"on": 60, "off": 120, "amp": amp}])
            seg = _segment(s["times"], s["y"], s["mask"], c2)
            rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
        m = _mean_dicts(rows)
        tab[f"h_off={h_off}"] = {"f1": m["f1"], "mae_offset": m["mae_offset"]}
    record("exp27_hysteresis_sensitivity", tab, t0)

    # E28 gap-bridging sensitivity --------------------------------------------
    t0 = time.perf_counter()
    tab = {}
    for mg in (1.0, 5.0, 20.0):
        c2 = EventSegmenterConfig(h_on=2.5, h_off=1.0, min_confirm_dur=3.0,
                                  max_gap=mg, uncertain_gap=max(6.0, mg))
        rows = []
        for r in range(n_reps):
            s = simulate_event_stream(seed + 2600 + r, T=T, dt=dt, sigma=sigma,
                                      events=[{"on": 40, "off": 70, "amp": amp},
                                              {"on": 80, "off": 110, "amp": amp}])
            seg = _segment(s["times"], s["y"], s["mask"], c2)
            rows.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T))
        m = _mean_dicts(rows)
        tab[f"max_gap={mg}"] = {"merge": m["merge"], "f1": m["f1"]}
    record("exp28_gap_bridging_sensitivity", tab, t0)

    # E29 missingness + uncertainty combined ----------------------------------
    t0 = time.perf_counter()
    recalls, uncertain = [], []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 2700 + r, T=T, dt=dt, sigma=sigma,
                                  events=[{"on": 50, "off": 150, "amp": amp}],
                                  missing=[(70, 80), (100, 115)])
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        recalls.append(evaluate_segmentation(s["true_intervals"], _pred_ivs(seg), T)["recall"])
        uncertain.append(any(e.uncertain for e in seg.events))
    record("exp29_missing_uncertainty", {"recall": float(np.mean(recalls)),
                                         "frac_uncertain": float(np.mean(uncertain))}, t0)

    # E30 heavy-tailed null (misspecified Gaussian evidence) ------------------
    t0 = time.perf_counter()
    conf = []
    for r in range(n_reps):
        s = simulate_event_stream(seed + 2800 + r, T=T, dt=dt, sigma=sigma, noise="heavy")
        seg = _segment(s["times"], s["y"], s["mask"], cfg)
        conf.append(len(_pred_ivs(seg)))
    record("exp30_heavy_tail_null", {"confirmed_per_seq": float(np.mean(conf)),
                                     "note": "heavy tails inflate false events under a "
                                             "Gaussian evidence assumption"}, t0)

    results["runtime_seconds"] = timings
    return results
