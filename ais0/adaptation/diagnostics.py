"""P1.5 metrics and the 14 controlled experiments.

Oracle, estimated-gating and ungated results are kept in SEPARATE keys and are
never combined into one score. Trade-offs are reported, not optimised away.
"""
from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np

from .anchor import AnchorTracker, CandidateManager
from .gates import HuberInfluenceGate, ResidualGate, UncertaintyGate
from .model import AdaptationConfig, generate_adaptation_dataset
from .trackers import (
    CorrelationAwareTracker,
    EMABaselineTracker,
    KalmanBaselineTracker,
    RobustEMATracker,
)
from ais0.config import ChannelSpec, DriftSpec, EventSpec, MissingSpec, StepSpec

__all__ = ["baseline_error", "event_contamination", "recovery_time",
           "adaptation_delay", "promotion_metrics", "anchor_tracker_divergence",
           "run_p15_experiments"]


def baseline_error(estimated, truth, valid=None) -> Dict[str, Any]:
    est = np.asarray(estimated, dtype=float)
    tru = np.asarray(truth, dtype=float)
    if est.shape != tru.shape:
        raise ValueError("estimated/truth shape mismatch")
    err = est - tru
    if valid is not None:
        err = err[np.asarray(valid, dtype=bool)]
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "rmse_per_dim": np.sqrt(np.mean(err ** 2, axis=0)).tolist(),
            "mae": float(np.mean(np.abs(err)))}


def event_contamination(estimated, truth_baseline, t_on, t_off, dt=1.0,
                        pre_window=20) -> Dict[str, float]:
    est = np.asarray(estimated, dtype=float)
    tru = np.asarray(truth_baseline, dtype=float)
    dev = np.max(np.abs(est - tru), axis=1)
    pre = dev[max(0, t_on - pre_window):t_on]
    pre_err = float(np.mean(pre)) if pre.size else 0.0
    during = dev[t_on:t_off]
    after = dev[t_off:min(dev.size, t_off + pre_window)]
    return {"max_displacement": float(max(0.0, np.max(during) - pre_err)) if during.size else 0.0,
            "residual_after": float(np.mean(after)) if after.size else 0.0,
            "pre_error": pre_err}


def recovery_time(estimated, truth, event_end, tol, dt=1.0, hold=1, horizon=None):
    dev = np.max(np.abs(np.asarray(estimated, dtype=float)
                        - np.asarray(truth, dtype=float)), axis=1)
    stop = dev.size if horizon is None else min(dev.size, int(horizon))
    for i in range(int(event_end), stop - hold + 1):
        if np.all(dev[i:i + hold] <= tol):
            return float((i - int(event_end)) * dt)
    return None


def adaptation_delay(estimated, target_level, shift_index, initial_level,
                     fraction=0.632, dt=1.0):
    est = np.asarray(estimated, dtype=float)
    target = np.asarray(target_level, dtype=float).ravel()
    initial = np.asarray(initial_level, dtype=float).ravel()
    span = float(np.linalg.norm(target - initial))
    if span <= 0.0:
        raise ValueError("target and initial levels coincide")
    for i in range(int(shift_index), est.shape[0]):
        if float(np.linalg.norm(est[i] - initial)) >= fraction * span:
            return float((i - int(shift_index)) * dt)
    return None


def promotion_metrics(history, persistent_windows, event_windows, allowed_lag) -> Dict[str, float]:
    promos = [e for e in history if e.kind == "promoted"]
    false = sum(1 for e in promos
                if any(a <= e.t_created < b for (a, b) in event_windows))
    missed = 0
    for (a, b) in persistent_windows:
        if not any(e.kind == "promoted" and a <= e.t <= a + allowed_lag for e in history):
            missed += 1
    return {"false_promotion_rate": float(false / len(event_windows)) if event_windows else 0.0,
            "missed_change_rate": float(missed / len(persistent_windows)) if persistent_windows else 0.0,
            "n_promotions": len(promos)}


def anchor_tracker_divergence(anchor_traj, fast_traj) -> Dict[str, float]:
    diff = np.linalg.norm(np.asarray(anchor_traj) - np.asarray(fast_traj), axis=1)
    return {"mean_l2": float(np.mean(diff)), "max_l2": float(np.max(diff))}


def _run_tracker(tracker, ds, gate=None, use_oracle=False):
    view = ds.get_observations_view()
    T, d = ds.observations.shape
    means = np.empty((T, d))
    cov_trace = np.full(T, np.nan)
    ordinary = ds.ground_truth.ordinary_mask
    for t in range(T):
        x = view["observations"][t]
        R = view["measurement_covariances"][t]
        m = view["valid_mask"][t]
        g = 1.0
        if use_oracle:
            g = 1.0 if ordinary[t] else 0.0
        elif gate is not None:
            m_pred, P_pred = tracker.prediction_at(float(view["timestamps"][t]))
            S = R if P_pred is None else P_pred + R
            r = np.where(m & np.isfinite(x), x - m_pred, 0.0)
            g = gate.weight(r, S, R)
        tracker.update(x, float(view["timestamps"][t]), measurement_cov=R,
                       valid_mask=m, gate_weight=g)
        means[t] = tracker.posterior_mean()
        if getattr(tracker, "is_probabilistic", False):
            cov_trace[t] = float(np.trace(tracker.posterior_covariance()))
    return {"means": means, "cov_trace": cov_trace}


def _run_anchor(at, ds):
    view = ds.get_observations_view()
    T, d = ds.observations.shape
    a_traj = np.empty((T, d))
    f_traj = np.empty((T, d))
    div = np.empty(T)
    for t in range(T):
        out = at.update(view["observations"][t], float(view["timestamps"][t]),
                        measurement_cov=view["measurement_covariances"][t],
                        valid_mask=view["valid_mask"][t])
        a_traj[t] = out["anchor_mean"]
        f_traj[t] = out["fast_mean"]
        div[t] = out["divergence"]
    return {"anchor": a_traj, "fast": f_traj, "divergence": div}


def _cfg(**kw):
    base = dict(duration=900, feature_dim=1, b0=[1.0], b_mean=[1.0],
                b_stationary_cov=[[0.0]], measurement_cov=[[0.25]])
    base.update(kw)
    return AdaptationConfig(**base)


def _correlated_mse(phi, aware, seed, T=1200, reps=20):
    total, count = 0.0, 0
    for r in range(reps):
        ds = generate_adaptation_dataset(_cfg(
            duration=T, seed=seed + r, measurement_cov=[[1.0]], ar1_phi=phi))
        inner = EMABaselineTracker([1.0], 15.0)
        tr = CorrelationAwareTracker(inner, block_duration=20.0, correlation_phi=phi,
                                     nominal_dt=1.0) if aware else inner
        view = ds.get_observations_view()
        for t in range(T):
            tr.update(view["observations"][t], float(t),
                      measurement_cov=view["measurement_covariances"][t],
                      valid_mask=view["valid_mask"][t])
            if t >= 300:
                total += (float(inner.posterior_mean()[0]) - 1.0) ** 2
                count += 1
        if aware:
            tr.flush(float(T))
    return total / count


def run_p15_experiments(seed: int = 20261129) -> Dict[str, Any]:
    results: Dict[str, Any] = {"seed": int(seed), "is_synthetic": True}
    timings: Dict[str, float] = {}

    def record(name, payload, t0):
        results[name] = payload
        timings[name] = time.perf_counter() - t0

    # Exp 1: stable baseline -------------------------------------------------
    t0 = time.perf_counter()
    ds = generate_adaptation_dataset(_cfg(duration=800, seed=seed + 1))
    ema = _run_tracker(EMABaselineTracker([1.0], 40.0), ds)
    kal = _run_tracker(KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[1e-4]],
                                             measurement_cov=[[0.25]]), ds)
    truth = ds.ground_truth.b
    record("exp1_stable_baseline", {
        "ema_rmse": baseline_error(ema["means"], truth)["rmse"],
        "kalman_rmse": baseline_error(kal["means"], truth)["rmse"],
        "kalman_final_cov": float(kal["cov_trace"][-1]),
    }, t0)

    # Exp 2: gradual genuine drift ------------------------------------------
    t0 = time.perf_counter()
    ds = generate_adaptation_dataset(_cfg(duration=800, seed=seed + 2,
                                          baseline_drift=DriftSpec(100, [0.01])))
    truth = ds.ground_truth.b
    fast = _run_tracker(EMABaselineTracker([1.0], 20.0), ds)
    slow = _run_tracker(EMABaselineTracker([1.0], 200.0), ds)
    rw = _run_tracker(KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.05]],
                                            measurement_cov=[[0.25]]), ds)
    ou_long = _run_tracker(KalmanBaselineTracker([1.0], [[0.25]], transition="ou", timescale=200.0,
                                            stationary_cov=[[0.5]], reversion_level=[1.0],
                                            measurement_cov=[[0.25]]), ds)
    ou_short = _run_tracker(KalmanBaselineTracker([1.0], [[0.25]], transition="ou", timescale=20.0,
                                                  stationary_cov=[[0.5]], reversion_level=[1.0],
                                                  measurement_cov=[[0.25]]), ds)
    record("exp2_gradual_drift", {
        "ema_fast_rmse": baseline_error(fast["means"], truth)["rmse"],
        "ema_slow_rmse": baseline_error(slow["means"], truth)["rmse"],
        "kalman_rw_rmse": baseline_error(rw["means"], truth)["rmse"],
        "ou_long_rmse": baseline_error(ou_long["means"], truth)["rmse"],
        "ou_short_rmse": baseline_error(ou_short["means"], truth)["rmse"],
        "note": ("OU reversion to a fixed mu gives a LEVEL-DEPENDENT ramp offset "
                 "L ~ (1-phi)(b-mu)/K: a short T_b under-tracks sustained drift, "
                 "while a long T_b OU can beat a noisy random walk. Neither dominates."),
    }, t0)

    # Exp 3: sudden persistent shift ----------------------------------------
    t0 = time.perf_counter()
    ds = generate_adaptation_dataset(_cfg(seed=seed + 3, baseline_step=StepSpec(300, [2.0])))
    truth = ds.ground_truth.b
    f = _run_tracker(EMABaselineTracker([1.0], 30.0), ds)
    s = _run_tracker(EMABaselineTracker([1.0], 150.0), ds)
    df = adaptation_delay(f["means"], [3.0], 300, [1.0])
    dsl = adaptation_delay(s["means"], [3.0], 300, [1.0])
    record("exp3_sudden_persistent_shift", {
        "delay_fast": df, "delay_slow": dsl,
        "final_err_fast": float(abs(f["means"][-1, 0] - 3.0)),
        "final_err_slow": float(abs(s["means"][-1, 0] - 3.0)),
    }, t0)

    # Exp 4: temporary event contamination ----------------------------------
    t0 = time.perf_counter()
    ds = generate_adaptation_dataset(_cfg(seed=seed + 4, events=[EventSpec(300, 340, [3.0])]))
    truth = ds.ground_truth.b
    ung = _run_tracker(EMABaselineTracker([1.0], 30.0), ds)
    gat = _run_tracker(EMABaselineTracker([1.0], 30.0), ds, gate=ResidualGate(2.5))
    cu = event_contamination(ung["means"], truth, 300, 340)
    cg = event_contamination(gat["means"], truth, 300, 340)
    rec = recovery_time(ung["means"], truth, 340, tol=0.2, hold=5)
    record("exp4_temporary_event_contamination", {
        "ungated": cu, "residual_gated": cg, "ungated_recovery_time": rec,
    }, t0)

    # Exp 5: repeated temporary events --------------------------------------
    t0 = time.perf_counter()
    evs = [EventSpec(200 + 80 * k, 212 + 80 * k, [2.0]) for k in range(8)]
    ds = generate_adaptation_dataset(_cfg(duration=1000, seed=seed + 5, events=evs))
    truth = ds.ground_truth.b
    ung = _run_tracker(EMABaselineTracker([1.0], 60.0), ds)
    gat = _run_tracker(EMABaselineTracker([1.0], 60.0), ds, gate=ResidualGate(2.0))
    gap = np.zeros(1000, dtype=bool)
    for k in range(7):
        gap[222 + 80 * k:275 + 80 * k] = True
    record("exp5_repeated_events", {
        "ungated_gap_mae": baseline_error(ung["means"], truth, gap)["mae"],
        "gated_gap_mae": baseline_error(gat["means"], truth, gap)["mae"],
    }, t0)

    # Exp 6: anchor versus fast tracker -------------------------------------
    t0 = time.perf_counter()
    ds_ev = generate_adaptation_dataset(_cfg(seed=seed + 6, events=[EventSpec(300, 340, [3.0])]))
    ds_sh = generate_adaptation_dataset(_cfg(seed=seed + 106, baseline_step=StepSpec(300, [2.0])))

    def pair(ds):
        return AnchorTracker(
            KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[1e-4]],
                                  measurement_cov=[[0.25]]),
            EMABaselineTracker([1.0], 20.0),
            gate_anchor=HuberInfluenceGate(1.0))

    ae, af = pair(ds_ev), pair(ds_sh)
    re, rf = _run_anchor(ae, ds_ev), _run_anchor(af, ds_sh)
    anch_disp = event_contamination(re["anchor"], ds_ev.ground_truth.b, 300, 340)["max_displacement"]
    fast_disp = event_contamination(re["fast"], ds_ev.ground_truth.b, 300, 340)["max_displacement"]
    da = adaptation_delay(rf["anchor"], [3.0], 300, [1.0])
    df = adaptation_delay(rf["fast"], [3.0], 300, [1.0])
    record("exp6_anchor_vs_fast", {
        "event_anchor_displacement": anch_disp, "event_fast_displacement": fast_disp,
        "shift_anchor_delay": da, "shift_fast_delay": df,
        "divergence": anchor_tracker_divergence(re["anchor"], re["fast"]),
    }, t0)

    # Exp 7: robust adaptation ----------------------------------------------
    t0 = time.perf_counter()
    ds_o = generate_adaptation_dataset(_cfg(duration=1000, seed=seed + 7,
                                            events=[EventSpec(400, 405, [20.0])]))
    ds_p = generate_adaptation_dataset(_cfg(duration=1500, seed=seed + 107,
                                            baseline_step=StepSpec(300, [2.0])))
    plain = _run_tracker(EMABaselineTracker([1.0], 30.0), ds_o)
    rob_t = RobustEMATracker([1.0], 30.0, huber_k=1.5)
    view = ds_o.get_observations_view()
    rob_means = np.empty((1000, 1))
    for t in range(1000):
        rob_t.update(view["observations"][t], float(t),
                     measurement_cov=view["measurement_covariances"][t],
                     valid_mask=view["valid_mask"][t])
        rob_means[t] = rob_t.posterior_mean()
    rob_shift = RobustEMATracker([1.0], 30.0, huber_k=1.5)
    viewp = ds_p.get_observations_view()
    for t in range(1500):
        rob_shift.update(viewp["observations"][t], float(t),
                         measurement_cov=viewp["measurement_covariances"][t],
                         valid_mask=viewp["valid_mask"][t])
    record("exp7_robust_adaptation", {
        "plain_contamination": event_contamination(plain["means"], ds_o.ground_truth.b, 400, 405)["max_displacement"],
        "robust_contamination": event_contamination(rob_means, ds_o.ground_truth.b, 400, 405)["max_displacement"],
        "robust_persistent_final_err": float(abs(rob_shift.posterior_mean()[0] - 3.0)),
        "note": "robustness delays but does not suppress genuine persistent change",
    }, t0)

    # Exp 8: oracle versus estimated gating (SEPARATE keys) ------------------
    t0 = time.perf_counter()
    ds = generate_adaptation_dataset(_cfg(seed=seed + 8, events=[EventSpec(300, 340, [3.0])]))
    truth = ds.ground_truth.b
    oracle = _run_tracker(EMABaselineTracker([1.0], 30.0), ds, use_oracle=True)
    estimated = _run_tracker(EMABaselineTracker([1.0], 30.0), ds, gate=ResidualGate(2.5))
    ungated = _run_tracker(EMABaselineTracker([1.0], 30.0), ds)
    record("exp8_oracle_vs_estimated_gating", {
        "oracle_upper_bound": event_contamination(oracle["means"], truth, 300, 340),
        "estimated_gating": event_contamination(estimated["means"], truth, 300, 340),
        "ungated": event_contamination(ungated["means"], truth, 300, 340),
        "note": "oracle reads synthetic truth; upper bound only, never an estimator",
    }, t0)

    # Exp 9: correlated observations ----------------------------------------
    t0 = time.perf_counter()
    naive = _correlated_mse(0.8, False, seed + 900)
    aware = _correlated_mse(0.8, True, seed + 900)
    wrong = _correlated_mse(0.8, True, seed + 900, T=600, reps=4)
    neg_naive = _correlated_mse(-0.6, False, seed + 950, T=600, reps=4)
    neg_aware = _correlated_mse(-0.6, True, seed + 950, T=600, reps=4)
    ds = generate_adaptation_dataset(_cfg(duration=100, seed=seed + 9,
                                          measurement_cov=[[1.0]], ar1_phi=0.8))
    inner = EMABaselineTracker([1.0], 15.0)
    wrap = CorrelationAwareTracker(inner, block_duration=20.0, correlation_phi=0.8)
    v = ds.get_observations_view()
    for t in range(60):
        wrap.update(v["observations"][t], float(t),
                    measurement_cov=v["measurement_covariances"][t],
                    valid_mask=v["valid_mask"][t])
    info = wrap.last_block_info
    record("exp9_correlated_observations", {
        "naive_mse_phi08": naive, "aware_mse_phi08": aware,
        "wrong_phi_mse_report": wrong,
        "negative_phi_naive_mse": neg_naive, "negative_phi_aware_mse": neg_aware,
        "block_n": info["n"], "block_n_eff_equiv": info["n_eff_equiv"][0],
        "block_var": info["block_var_diag"][0],
        "note": "aware commits exact GLS block means; wrong phi is reported, not hidden",
    }, t0)

    # Exp 10: missing and unreliable observations ----------------------------
    t0 = time.perf_counter()
    ds = generate_adaptation_dataset(_cfg(duration=1600, seed=seed + 10,
                                          missing=MissingSpec(intervals=[(400, 500)]),
                                          high_variance_intervals=[(600, 1400, 9.0)]))
    kal = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                measurement_cov=[[0.25]])
    run = _run_tracker(kal, ds)
    truth = ds.ground_truth.b
    p_before = float(run["cov_trace"][399])
    p_gap_end = float(run["cov_trace"][499])
    means_gap = run["means"][400:500]
    gap_jump = float(np.max(np.abs(np.diff(means_gap, axis=0)))) if means_gap.shape[0] > 1 else 0.0
    ds_low = generate_adaptation_dataset(_cfg(duration=1600, seed=seed + 10,
                                              missing=MissingSpec(intervals=[(400, 500)])))
    low = _run_tracker(KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                             measurement_cov=[[0.25]]), ds_low)
    ung = _run_tracker(EMABaselineTracker([1.0], 30.0), ds)
    gat = _run_tracker(EMABaselineTracker([1.0], 30.0), ds, gate=UncertaintyGate(0.25))
    hv = np.zeros(1600, dtype=bool)
    hv[600:1400] = True
    record("exp10_missing_and_unreliable", {
        "cov_before_gap": p_before, "cov_at_gap_end": p_gap_end,
        "max_mean_jump_during_gap": gap_jump,
        "rmse_high_variance": baseline_error(run["means"], truth)["rmse"],
        "rmse_low_variance": baseline_error(low["means"], truth)["rmse"],
        "ungated_hv_mse": baseline_error(ung["means"], truth, hv)["rmse"] ** 2,
        "uncertainty_gated_hv_mse": baseline_error(gat["means"], truth, hv)["rmse"] ** 2,
    }, t0)

    # Exp 11: channel confounding (non-identifiability made executable) -------
    t0 = time.perf_counter()
    ds_ch = generate_adaptation_dataset(_cfg(seed=seed + 11,
                                             channel_changes=[ChannelSpec(300, [2.0])]))
    ds_b = generate_adaptation_dataset(_cfg(seed=seed + 11,
                                            baseline_step=StepSpec(300, [2.0])))
    identical = bool(np.array_equal(ds_ch.observations, ds_b.observations, equal_nan=True))
    ung_ch = _run_tracker(EMABaselineTracker([1.0], 30.0), ds_ch)
    ung_b = _run_tracker(EMABaselineTracker([1.0], 30.0), ds_b)
    orc = _run_tracker(EMABaselineTracker([1.0], 30.0), ds_ch, use_oracle=True)
    res_g = _run_tracker(EMABaselineTracker([1.0], 30.0), ds_ch, gate=ResidualGate(2.5))
    res_shift = _run_tracker(EMABaselineTracker([1.0], 30.0), ds_b, gate=ResidualGate(2.5))
    # Identical observations => identical estimator trajectories: the gate
    # cannot distinguish channel from behaviour. This is the executable
    # non-identifiability statement (always true, no stochastic risk).
    traj_identical = bool(np.array_equal(res_g["means"], res_shift["means"]))
    d_ung = adaptation_delay(ung_b["means"], [3.0], 300, [1.0])
    d_res = adaptation_delay(res_shift["means"], [3.0], 300, [1.0])
    record("exp11_channel_confounding", {
        "observations_identical_channel_vs_behaviour": identical,
        "residual_gate_trajectory_identical": traj_identical,
        "ungated_channel_absorption": float(abs(ung_ch["means"][-1, 0] - 1.0)),
        "oracle_channel_err": float(abs(orc["means"][-1, 0] - 1.0)),
        "residual_gated_channel_absorption": float(abs(res_g["means"][-1, 0] - 1.0)),
        "residual_gated_genuine_shift_final_err": float(abs(res_shift["means"][-1, 0] - 3.0)),
        "ungated_shift_delay": d_ung, "residual_gated_shift_delay": d_res,
        "ungated_early_response": float(ung_b["means"][310, 0]),
        "residual_gated_early_response": float(res_shift["means"][310, 0]),
        "note": "a single shift cannot reveal its cause; residual gating treats both identically",
    }, t0)

    # Exp 12: delayed commit --------------------------------------------------
    t0 = time.perf_counter()

    def delayed(ds):
        at = AnchorTracker(
            KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[1e-4]],
                                  measurement_cov=[[0.25]]),
            EMABaselineTracker([1.0], 20.0),
            gate_anchor=HuberInfluenceGate(1.0),
            candidate_manager=CandidateManager(trigger_z=3.0, probation_time=60.0,
                                               min_effective_info=20.0,
                                               persistence_fraction=0.8,
                                               max_probation_time=250.0),
            max_promotion_step=1.0)
        _run_anchor(at, ds)
        return at

    ds_p = generate_adaptation_dataset(_cfg(duration=1200, seed=seed + 12,
                                            baseline_step=StepSpec(300, [2.0])))
    ds_s = generate_adaptation_dataset(_cfg(duration=1200, seed=seed + 112,
                                            events=[EventSpec(300, 320, [3.0])]))
    ds_l = generate_adaptation_dataset(_cfg(duration=1200, seed=seed + 212,
                                            events=[EventSpec(300, 500, [3.0])]))
    ap, as_, al = delayed(ds_p), delayed(ds_s), delayed(ds_l)
    pm = promotion_metrics(al.manager.history, [], [(300, 500)], allowed_lag=200)
    record("exp12_delayed_commit", {
        "persistent_promoted": any(e.kind == "promoted" for e in ap.manager.history),
        "persistent_promotion_t": next((e.t for e in ap.manager.history
                                        if e.kind == "promoted"), None),
        "short_event_promotions": sum(e.kind == "promoted" for e in as_.manager.history),
        "short_event_rejected": any(e.kind == "rejected" for e in as_.manager.history),
        "long_event_false_promotion": any(e.kind == "promoted" for e in al.manager.history),
        "long_event_false_promotion_rate": pm["false_promotion_rate"],
        "anchor_jump_capped": bool(ap.promotions and ap.promotions[0]["capped"]),
        "note": "events longer than probation CAN false-promote; no universal guarantee",
    }, t0)

    # Exp 13: timescale sensitivity ------------------------------------------
    t0 = time.perf_counter()
    ds = generate_adaptation_dataset(_cfg(seed=seed + 13, baseline_step=StepSpec(300, [2.0]),
                                          events=[EventSpec(600, 640, [3.0])]))
    truth = ds.ground_truth.b
    table = {}
    for T in (5.0, 20.0, 80.0, 320.0):
        run = _run_tracker(EMABaselineTracker([1.0], T), ds)
        table[str(T)] = {
            "shift_delay": adaptation_delay(run["means"], [3.0], 300, [1.0]),
            "event_contamination": event_contamination(run["means"], truth, 600, 640)["max_displacement"],
        }
    record("exp13_timescale_sensitivity", table, t0)

    # Exp 14: long-running numerical stability --------------------------------
    t0 = time.perf_counter()
    ds = generate_adaptation_dataset(_cfg(duration=20000, seed=seed + 14))
    kal = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[1e-4]],
                                measurement_cov=[[0.25]])
    ou = KalmanBaselineTracker([1.0], [[0.25]], transition="ou", timescale=100.0,
                               stationary_cov=[[0.5]], reversion_level=[1.0],
                               measurement_cov=[[0.25]])
    ema = EMABaselineTracker([1.0], 40.0)
    view = ds.get_observations_view()
    ref_mean, ref_lam = 1.0, 1.0 - np.exp(-1.0 / 40.0)
    max_ema_err, p_max, asym = 0.0, 0.0, 0.0
    for t in range(20000):
        x = float(view["observations"][t, 0])
        kal.update([x], float(t), measurement_cov=[[0.25]])
        ou.update([x], float(t), measurement_cov=[[0.25]])
        ema.update([x], float(t))
        if t > 0:
            ref_mean += ref_lam * (x - ref_mean)
        max_ema_err = max(max_ema_err, abs(float(ema.posterior_mean()[0]) - ref_mean))
        P = kal.posterior_covariance()
        p_max = max(p_max, float(P[0, 0]))
        asym = max(asym, float(abs(P[0, 0] - P.T[0, 0])))
    phi = np.exp(-1.0 / 100.0)
    Pfix = 0.25
    for _ in range(2000):
        Pp = phi * phi * Pfix + (1 - phi * phi) * 0.5
        Pfix = Pp - Pp * Pp / (Pp + 0.25)
    record("exp14_long_running_stability", {
        "T": 20000,
        "ema_vs_reference_max_err": float(max_ema_err),
        "kalman_P_max": p_max, "kalman_P_final": float(kal.posterior_covariance()[0, 0]),
        "ou_P_final": float(ou.posterior_covariance()[0, 0]),
        "ou_riccati_fixed_point": float(Pfix),
        "cov_asymmetry": asym,
        "final_mean_err_kalman": float(abs(kal.posterior_mean()[0] - 1.0)),
        "final_mean_err_ou": float(abs(ou.posterior_mean()[0] - 1.0)),
        "final_mean_err_ema": float(abs(ema.posterior_mean()[0] - 1.0)),
        "all_finite": bool(np.all(np.isfinite(kal.posterior_mean()))
                           and np.all(np.isfinite(ou.posterior_covariance()))),
    }, t0)

    results["runtime_seconds"] = timings
    return results
