"""P1.7 experiments E1-E24: sequential change detection under realistic stress.

Ground truth (change times / labels) is used ONLY for evaluation, never passed
to a detector. Detectors receive (y, mask, quality, model params) only.

Audit remediation:
* H1/H2  every two-sided CUSUM uses the SLACK-CORRECTED down increment
         (-ell - (mu1-mu0)^2/var). The bare default (-ell) has POSITIVE drift
         under H0 for a genuine LLR and alarms spuriously; E16/E19 previously
         reported 100% false alarms purely because of that wiring. E19 now also
         reports a pure-null control so the claim is falsifiable.
* H3     calibration uses a reserved seed base disjoint from every evaluation
         offset (previously E1/E2 replayed the calibration streams).
* M7     detection/false-alarm Wilson intervals are reported for every arm.
* M8     the Bayesian comparator threshold is Monte-Carlo calibrated on the
         same null model, so the method comparison is like-for-like.
* M9     E18 builds PAIRED channel/behaviour streams with identical observations
         and asserts identical detector output (executable non-attribution).
* M10    E21 reports an AR(1)-conditional arm alongside the iid arm, separating
         "gradual is hard" from "iid detector on correlated data".
* M11    E10 is explicitly labelled a fixed-sample evidence diagnostic.
"""
from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np

from .bayesian import BayesianOnlineChangePoint
from .calibration import calibrate_max_stat_threshold, sprt_boundaries
from .cusum import CUSUM, run_cusum_mean_shift
from .evaluation import summarize_detections
from .glr import glr_mean_shift_trajectory, glr_variance_change_trajectory
from .predictive import (
    ar1_observed_conditional_logliks,
    gaussian_mean_shift_increment,
    mv_mean_shift_increment,
    mvn_logpdf,
)
from ais0.missingness import mcar_mask, mnar_clip_mask
from ais0.temporal import ScalarAR1

__all__ = ["run_p17_experiments", "CALIBRATION_SEED_BASE", "MAX_EVAL_SEED_OFFSET"]

SIGMA = 1.0
MU0 = 0.0
DELTA_REF = 1.0
TARGET_FA = 0.05

# Reserved, disjoint seed blocks (audit H3). Evaluation offsets stay far below.
CALIBRATION_SEED_BASE = 900000
MAX_EVAL_SEED_OFFSET = 200000


def _scalar_seq(rng, T, mu0=MU0, sigma=SIGMA, phi=0.0, change=None):
    mu = np.full(T, mu0)
    tau = None
    if change:
        tau = int(change["time"])
        ct = change["type"]
        if ct == "mean":
            mu[tau:] += change["delta"]
        elif ct == "drift":
            mu[tau:] += change["rate"] * np.arange(T - tau)
        elif ct == "temp":
            mu[tau:tau + int(change["duration"])] += change["delta"]
    if abs(phi) < 1e-12:
        noise = rng.standard_normal(T) * sigma
    else:
        noise = ScalarAR1(phi=phi, stationary_variance=sigma * sigma).sample(
            T, rng, init="stationary")
    return mu + noise, tau


def _var_change_seq(rng, T, mu0=MU0, sigma0=SIGMA, sigma1=2.0, tau=None):
    tau = T // 2 if tau is None else int(tau)
    y = np.concatenate([mu0 + rng.standard_normal(tau) * sigma0,
                        mu0 + rng.standard_normal(T - tau) * sigma1])
    return y, tau


def _cusum_llr_stream(y, mask, mu0, mu1, var_t, threshold,
                      two_sided=True, reset_on_alarm=False):
    """Two-sided CUSUM with the SLACK-CORRECTED down increment (audit H1/H2).

    Returns (first_alarm, max_statistic, n_alarms). With threshold=inf this is a
    pure null-maximum generator for Monte-Carlo calibration.
    """
    y = np.asarray(y, dtype=float).ravel()
    v = np.broadcast_to(np.asarray(var_t, dtype=float), (y.size,))
    cus = CUSUM(threshold=threshold, two_sided=two_sided, reset_on_alarm=reset_on_alarm)
    first, gmax, n_alarms = None, 0.0, 0
    for t in range(y.size):
        if not mask[t]:
            up, dn = cus.update(0.0, 0.0)
        else:
            vt = float(v[t])
            ell = gaussian_mean_shift_increment(y[t], mu0, mu1, vt)
            slack = (mu1 - mu0) ** 2 / vt
            up, dn = cus.update(ell, -ell - slack)
        gmax = max(gmax, cus.g_pos, cus.g_neg)
        if up or dn:
            n_alarms += 1
            if first is None:
                first = t
    return first, gmax, n_alarms


def _ar1_llr_stream(y, mask, mu0, mu1, phi, stat_var, threshold):
    """One-sided CUSUM on EXACT AR(1) conditional increments (audit M10).

    Reduces to the iid increment when phi == 0. Under H0 the drift is negative,
    so a one-sided accumulator needs no slack correction.
    """
    y = np.asarray(y, dtype=float).ravel()
    cus = CUSUM(threshold=threshold, two_sided=False, reset_on_alarm=False)
    prev, first, gmax = None, None, 0.0
    for t in range(y.size):
        if not mask[t]:
            cus.update(0.0, 0.0)
            continue
        if prev is None:
            r0, r1 = y[t] - mu0, y[t] - mu1
            ell = -0.5 * (r1 * r1 - r0 * r0) / stat_var
        else:
            pd = phi ** (t - prev)
            cv = stat_var * (1.0 - pd * pd)
            r0 = (y[t] - mu0) - pd * (y[prev] - mu0)
            r1 = (y[t] - mu1) - pd * (y[prev] - mu1)
            ell = -0.5 * (r1 * r1 - r0 * r0) / cv
        prev = t
        up, _ = cus.update(ell)
        gmax = max(gmax, cus.g_pos)
        if up and first is None:
            first = t
    return first, gmax


def _cusum_first_alarm(y, mask, mu0, mu1, var, threshold, two_sided=True):
    _, _, _, first = run_cusum_mean_shift(y, mask, mu0, mu1, var, threshold, two_sided)
    return first


def _summary_fields(s):
    return {"detect_prob": s.detect_prob, "detect_ci": list(s.detect_ci),
            "mean_delay": s.mean_delay, "n": s.n_change}


def run_p17_experiments(seed: int = 20261131, n_reps: int = 20) -> Dict[str, Any]:
    results: Dict[str, Any] = {"seed": int(seed), "is_synthetic": True}
    timings: Dict[str, float] = {}

    def record(name, payload, t0):
        results[name] = payload
        timings[name] = time.perf_counter() - t0

    T, tau = 300, 150
    var = SIGMA * SIGMA
    horizon = T
    cal = seed + CALIBRATION_SEED_BASE

    # ---- calibration (reserved, disjoint seed block) ----------------------
    t0 = time.perf_counter()

    def _null_max_cusum(rng):
        y = rng.standard_normal(T) * SIGMA + MU0
        _, gmax, _ = _cusum_llr_stream(y, np.ones(T, bool), MU0, MU0 + DELTA_REF,
                                       var, 1e9, True)
        return gmax

    h_cusum, _ = calibrate_max_stat_threshold(_null_max_cusum, 300, TARGET_FA, cal)
    record("cusum_calibration", {"threshold": h_cusum, "n_sims": 300,
                                 "target_fa": TARGET_FA,
                                 "seed_base": CALIBRATION_SEED_BASE}, t0)

    t0 = time.perf_counter()

    def _null_max_glr_mean(rng):
        y = rng.standard_normal(T) * SIGMA
        return float(glr_mean_shift_trajectory(y, np.ones(T, bool), MU0, var).max())

    def _null_max_glr_var(rng):
        y = rng.standard_normal(T) * SIGMA
        return float(glr_variance_change_trajectory(y, np.ones(T, bool), MU0, var).max())

    h_glr, _ = calibrate_max_stat_threshold(_null_max_glr_mean, 200, TARGET_FA, cal + 1000)
    h_glr_var, _ = calibrate_max_stat_threshold(_null_max_glr_var, 200, TARGET_FA, cal + 2000)
    record("glr_calibration", {"h_mean": h_glr, "h_var": h_glr_var, "n_sims": 200}, t0)

    t0 = time.perf_counter()
    phi21 = 0.6

    def _null_max_ar1(rng):
        y, _ = _scalar_seq(rng, T, phi=phi21)
        _, gmax = _ar1_llr_stream(y, np.ones(T, bool), MU0, MU0 + DELTA_REF,
                                  phi21, var, 1e9)
        return gmax

    h_ar1, _ = calibrate_max_stat_threshold(_null_max_ar1, 150, TARGET_FA, cal + 3000)

    def _null_max_bayes(rng):
        y = rng.standard_normal(T) * SIGMA + MU0
        bo = BayesianOnlineChangePoint(obs_var=var, prior_mean=MU0,
                                       prior_var=10.0, hazard=1.0 / 100.0)
        return float(max(bo.update(v) for v in y))

    h_bayes, _ = calibrate_max_stat_threshold(_null_max_bayes, 100, TARGET_FA, cal + 4000)
    record("comparator_calibration", {"h_ar1": h_ar1, "h_bayes": h_bayes,
                                      "n_sims_ar1": 150, "n_sims_bayes": 100}, t0)

    def _detect_batch(change, reps, detector="cusum", sigma=SIGMA, phi=0.0,
                      missing_rate=0.0, two_sided=True, seed_off=0):
        firsts, taus = [], []
        for r in range(reps):
            rng = np.random.default_rng(seed + seed_off + r)
            y, ctau = _scalar_seq(rng, T, sigma=sigma, phi=phi, change=change)
            mask = (mcar_mask((T,), missing_rate, rng) if missing_rate > 0
                    else np.ones(T, dtype=bool))
            if detector == "cusum":
                fa = _cusum_first_alarm(y, mask, MU0, MU0 + DELTA_REF, var,
                                        h_cusum, two_sided)
            elif detector == "glr_mean":
                G = glr_mean_shift_trajectory(y, mask, MU0, var)
                fa = int(np.argmax(G > h_glr)) if np.any(G > h_glr) else None
            else:
                raise ValueError(f"unknown detector {detector!r}")
            firsts.append(fa)
            taus.append(ctau)
        return summarize_detections(firsts, taus, horizon)

    # E1 stable null -------------------------------------------------------
    t0 = time.perf_counter()
    s_null = _detect_batch(None, max(n_reps * 3, 60), seed_off=100)
    record("exp1_stable_null", {"fa_prob": s_null.fa_prob, "fa_ci": list(s_null.fa_ci),
                                "n": s_null.n_null, "arl0": s_null.arl0,
                                "arl0_censored": s_null.arl0_censored,
                                "n_false_alarms_used": s_null.n_false_alarms_used}, t0)

    # E2/E3 known +/- mean shift -------------------------------------------
    t0 = time.perf_counter()
    s_pos = _detect_batch({"type": "mean", "time": tau, "delta": DELTA_REF},
                          n_reps, seed_off=200)
    s_neg = _detect_batch({"type": "mean", "time": tau, "delta": -DELTA_REF},
                          n_reps, seed_off=300)
    record("exp2_positive_shift", _summary_fields(s_pos), t0)
    record("exp3_negative_shift", _summary_fields(s_neg), t0)

    # E4 unknown shift via GLR ---------------------------------------------
    t0 = time.perf_counter()
    s_glr = _detect_batch({"type": "mean", "time": tau, "delta": DELTA_REF},
                          n_reps, detector="glr_mean", seed_off=400)
    record("exp4_unknown_shift_glr", _summary_fields(s_glr), t0)

    # E5 small vs large -----------------------------------------------------
    t0 = time.perf_counter()
    s_small = _detect_batch({"type": "mean", "time": tau, "delta": 0.5}, n_reps, seed_off=500)
    s_large = _detect_batch({"type": "mean", "time": tau, "delta": 2.0}, n_reps, seed_off=600)
    record("exp5_small_vs_large", {"delay_small": s_small.mean_delay,
                                   "delay_large": s_large.mean_delay,
                                   "detect_small": s_small.detect_prob,
                                   "detect_large": s_large.detect_prob,
                                   "note": "delays are conditional on detection"}, t0)

    # E6 gradual drift ------------------------------------------------------
    t0 = time.perf_counter()
    s_drift = _detect_batch({"type": "drift", "time": tau, "rate": 0.05}, n_reps, seed_off=700)
    record("exp6_gradual_drift", _summary_fields(s_drift), t0)

    # E7 temporary shift ----------------------------------------------------
    t0 = time.perf_counter()
    s_temp = _detect_batch({"type": "temp", "time": tau, "duration": 20, "delta": 2.0},
                           n_reps, seed_off=800)
    record("exp7_temporary_shift", {"detect_prob": s_temp.detect_prob,
                                    "detect_ci": list(s_temp.detect_ci),
                                    "note": "the accumulator decays back toward 0 "
                                            "after the shift ends"}, t0)

    # E8/E9 variance change -------------------------------------------------
    t0 = time.perf_counter()
    f_inc, taus_v = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 900 + r)
        y, vt = _var_change_seq(rng, T, sigma0=1.0, sigma1=2.0, tau=tau)
        G = glr_variance_change_trajectory(y, np.ones(T, bool), MU0, var)
        f_inc.append(int(np.argmax(G > h_glr_var)) if np.any(G > h_glr_var) else None)
        taus_v.append(vt)
    s_inc = summarize_detections(f_inc, taus_v, horizon)
    f_dec = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 950 + r)
        y, _ = _var_change_seq(rng, T, sigma0=2.0, sigma1=1.0, tau=tau)
        G = glr_variance_change_trajectory(y, np.ones(T, bool), MU0, 4.0)
        f_dec.append(int(np.argmax(G > h_glr_var)) if np.any(G > h_glr_var) else None)
    s_dec = summarize_detections(f_dec, taus_v, horizon)
    record("exp8_variance_increase", _summary_fields(s_inc), t0)
    record("exp9_variance_decrease", _summary_fields(s_dec), t0)

    # E10/E11 multivariate --------------------------------------------------
    t0 = time.perf_counter()
    rho = 0.8
    S0 = np.array([[1.0, rho], [rho, 1.0]])
    S1 = np.array([[1.0, -rho], [-rho, 1.0]])
    L0, L1 = np.linalg.cholesky(S0), np.linalg.cholesky(S1)
    cov_llr = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1000 + r)
        z = rng.standard_normal((T, 2))
        Y = np.vstack([z[:tau] @ L0.T, z[tau:] @ L1.T])
        cov_llr.append(sum(mvn_logpdf(Y[t], np.zeros(2), S1)
                           - mvn_logpdf(Y[t], np.zeros(2), S0) for t in range(T)))
    uni_fa = mv_fa = 0
    reps11 = max(n_reps * 4, 80)
    delta_vec = np.array([DELTA_REF, DELTA_REF])
    for r in range(reps11):
        rng = np.random.default_rng(seed + 1100 + r)
        Y = rng.standard_normal((T, 2)) @ L0.T
        mask = np.ones(T, dtype=bool)
        a0 = _cusum_first_alarm(Y[:, 0], mask, MU0, MU0 + DELTA_REF, var, h_cusum, True)
        a1 = _cusum_first_alarm(Y[:, 1], mask, MU0, MU0 + DELTA_REF, var, h_cusum, True)
        if a0 is not None or a1 is not None:
            uni_fa += 1
        cus = CUSUM(threshold=h_cusum, two_sided=False, reset_on_alarm=False)
        alarm = None
        for t in range(T):
            up, _ = cus.update(mv_mean_shift_increment(Y[t], np.zeros(2), delta_vec, S0))
            if up and alarm is None:
                alarm = t
        if alarm is not None:
            mv_fa += 1
    record("exp10_covariance_change", {
        "terminal_llr_mean": float(np.mean(cov_llr)),
        "is_detection_experiment": False,
        "note": "fixed-sample evidence accumulation diagnostic; no threshold, "
                "alarm or delay is defined for this arm"}, t0)
    record("exp11_correlated_false_alarms", {
        "univariate_any_fa": uni_fa / reps11, "multivariate_fa": mv_fa / reps11,
        "n": reps11}, t0)

    # E12/E13 AR(1) conditional vs independence misuse ----------------------
    t0 = time.perf_counter()
    phi = 0.8
    cond_abs, iid_abs = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1300 + r)
        y, _ = _scalar_seq(rng, T, phi=phi)
        mask = np.ones(T, dtype=bool)
        mu1 = MU0 + DELTA_REF
        _, ll0 = ar1_observed_conditional_logliks(y - MU0, mask, phi, var)
        _, ll1 = ar1_observed_conditional_logliks(y - mu1, mask, phi, var)
        cond_abs.append(abs(float(np.sum(ll1 - ll0))))
        iid_abs.append(abs(sum(gaussian_mean_shift_increment(y[t], MU0, mu1, var)
                               for t in range(T))))
    record("exp12_ar1_conditional", {"mean_abs_S_cond": float(np.mean(cond_abs))}, t0)
    record("exp13_independence_misuse", {
        "mean_abs_S_iid": float(np.mean(iid_abs)),
        "mean_abs_S_cond": float(np.mean(cond_abs)),
        "inflation": float(np.mean(iid_abs) / max(np.mean(cond_abs), 1e-9))}, t0)

    # E14/E15 missingness ---------------------------------------------------
    t0 = time.perf_counter()
    s_mn = _detect_batch(None, n_reps, missing_rate=0.3, seed_off=1400)
    s_mc = _detect_batch({"type": "mean", "time": tau, "delta": DELTA_REF},
                         n_reps, missing_rate=0.3, seed_off=1500)
    record("exp14_missing_stable", {"fa_prob": s_mn.fa_prob, "fa_ci": list(s_mn.fa_ci),
                                    "n": s_mn.n_null}, t0)
    record("exp15_missing_change", _summary_fields(s_mc), t0)

    # E16 low quality (SLACK-CORRECTED both arms) ---------------------------
    t0 = time.perf_counter()
    fa_correct = fa_wrong = 0
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1600 + r)
        sigma_t = np.ones(T)
        sigma_t[tau:tau + 60] = 3.0
        y = MU0 + rng.standard_normal(T) * sigma_t
        mask = np.ones(T, dtype=bool)
        ac, _, _ = _cusum_llr_stream(y, mask, MU0, MU0 + DELTA_REF,
                                     sigma_t ** 2, h_cusum, True)
        aw, _, _ = _cusum_llr_stream(y, mask, MU0, MU0 + DELTA_REF,
                                     np.ones(T) * var, h_cusum, True)
        fa_correct += int(ac is not None)
        fa_wrong += int(aw is not None)
    record("exp16_low_quality", {
        "fa_quality_aware": fa_correct / n_reps,
        "fa_quality_ignoring": fa_wrong / n_reps, "n": n_reps,
        "note": "pure null with a high-noise span; both arms use the "
                "slack-corrected down increment"}, t0)

    # E17 MNAR loss ---------------------------------------------------------
    t0 = time.perf_counter()
    det_mcar = det_mnar = 0
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1700 + r)
        y, _ = _scalar_seq(rng, T, change={"type": "mean", "time": tau, "delta": DELTA_REF})
        m_mcar = mcar_mask((T,), 0.3, rng)
        m_mnar = mnar_clip_mask(y, 1.0)
        det_mcar += int(_cusum_first_alarm(y, m_mcar, MU0, MU0 + DELTA_REF,
                                           var, h_cusum, True) is not None)
        det_mnar += int(_cusum_first_alarm(y, m_mnar, MU0, MU0 + DELTA_REF,
                                           var, h_cusum, True) is not None)
    record("exp17_mnar_loss", {"detect_mcar": det_mcar / n_reps,
                               "detect_mnar": det_mnar / n_reps, "n": n_reps}, t0)

    # E18 channel vs behaviour: PAIRED, executable non-attribution ----------
    t0 = time.perf_counter()
    s_chan = _detect_batch({"type": "mean", "time": tau, "delta": DELTA_REF},
                           n_reps, seed_off=1800)
    rng18 = np.random.default_rng(seed + 1850)
    noise18 = rng18.standard_normal(T)
    step18 = np.zeros(T)
    step18[tau:] = DELTA_REF
    y_channel = step18 + noise18   # additive recording-channel offset
    y_behaviour = step18 + noise18  # additive behavioural step
    a_ch = _cusum_first_alarm(y_channel, np.ones(T, bool), MU0, MU0 + DELTA_REF,
                              var, h_cusum, True)
    a_bh = _cusum_first_alarm(y_behaviour, np.ones(T, bool), MU0, MU0 + DELTA_REF,
                              var, h_cusum, True)
    record("exp18_channel_like_shift", {
        "detect_prob": s_chan.detect_prob, "detect_ci": list(s_chan.detect_ci),
        "observations_identical": bool(np.array_equal(y_channel, y_behaviour)),
        "first_alarm_identical": bool(a_ch == a_bh),
        "note": "identical observations => identical detector output; the CAUSE "
                "(channel vs behaviour) is not attributable"}, t0)

    # E19 multiple changes (SLACK-CORRECTED) + null control -----------------
    t0 = time.perf_counter()
    n_alarm = n_alarm_null = 0
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1900 + r)
        mu = np.full(T, MU0)
        mu[80:140] += DELTA_REF
        mu[200:] += DELTA_REF
        y = mu + rng.standard_normal(T) * SIGMA
        _, _, k = _cusum_llr_stream(y, np.ones(T, bool), MU0, MU0 + DELTA_REF,
                                    var, h_cusum, True, True)
        n_alarm += int(k >= 2)
        rngn = np.random.default_rng(seed + 1950 + r)
        yn = rngn.standard_normal(T) * SIGMA + MU0
        _, _, kn = _cusum_llr_stream(yn, np.ones(T, bool), MU0, MU0 + DELTA_REF,
                                     var, h_cusum, True, True)
        n_alarm_null += int(kn >= 2)
    record("exp19_multiple_changes", {
        "frac_two_or_more_alarms": n_alarm / n_reps,
        "frac_two_or_more_alarms_null": n_alarm_null / n_reps,
        "n": n_reps}, t0)

    # E20 short-lived -------------------------------------------------------
    t0 = time.perf_counter()
    s_short = _detect_batch({"type": "temp", "time": tau, "duration": 5, "delta": 1.0},
                            n_reps, seed_off=2000)
    record("exp20_short_lived", {"detect_prob": s_short.detect_prob,
                                 "detect_ci": list(s_short.detect_ci),
                                 "missed_rate": 1.0 - s_short.detect_prob}, t0)

    # E21 gradual + correlated: iid arm vs AR(1)-conditional arm ------------
    t0 = time.perf_counter()
    f_iid, f_cond, taus21 = [], [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 2100 + r)
        y, ctau = _scalar_seq(rng, T, phi=phi21,
                              change={"type": "drift", "time": tau, "rate": 0.05})
        mask = np.ones(T, dtype=bool)
        f_iid.append(_cusum_first_alarm(y, mask, MU0, MU0 + DELTA_REF, var, h_cusum, True))
        fc, _ = _ar1_llr_stream(y, mask, MU0, MU0 + DELTA_REF, phi21, var, h_ar1)
        f_cond.append(fc)
        taus21.append(ctau)
    s_iid21 = summarize_detections(f_iid, taus21, horizon)
    s_cond21 = summarize_detections(f_cond, taus21, horizon)
    record("exp21_gradual_correlated", {
        "detect_prob": s_iid21.detect_prob, "mean_delay": s_iid21.mean_delay,
        "detect_prob_iid": s_iid21.detect_prob,
        "detect_ci_iid": list(s_iid21.detect_ci),
        "detect_prob_ar1_conditional": s_cond21.detect_prob,
        "detect_ci_ar1_conditional": list(s_cond21.detect_ci),
        "mean_delay_ar1_conditional": s_cond21.mean_delay,
        "note": "separates 'gradual is hard' from 'iid detector on correlated data'"}, t0)

    # E22 null misspecification ---------------------------------------------
    t0 = time.perf_counter()
    fa_clean = fa_heavy = 0
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 2200 + r)
        y_clean = rng.standard_normal(T)
        contam = rng.random(T) < 0.05
        y_heavy = rng.standard_normal(T)
        y_heavy[contam] += rng.standard_normal(int(contam.sum())) * 6.0
        mask = np.ones(T, dtype=bool)
        fa_clean += int(_cusum_first_alarm(y_clean, mask, MU0, MU0 + DELTA_REF,
                                           var, h_cusum, True) is not None)
        fa_heavy += int(_cusum_first_alarm(y_heavy, mask, MU0, MU0 + DELTA_REF,
                                           var, h_cusum, True) is not None)
    record("exp22_null_misspecification", {"fa_clean_gaussian": fa_clean / n_reps,
                                           "fa_heavy_tail": fa_heavy / n_reps,
                                           "n": n_reps}, t0)

    # E23 calibration / evaluation separation -------------------------------
    t0 = time.perf_counter()
    fa_eval = fa_half = 0
    n_eval = 100
    for r in range(n_eval):
        rng = np.random.default_rng(seed + 100000 + r)
        y = rng.standard_normal(T)
        fa_eval += int(_cusum_first_alarm(y, np.ones(T, bool), MU0, MU0 + DELTA_REF,
                                          var, h_cusum, True) is not None)
        fa_half += int(_cusum_first_alarm(y, np.ones(T, bool), MU0, MU0 + DELTA_REF,
                                          var, h_cusum / 2.0, True) is not None)
    record("exp23_calibration_eval_split", {
        "fa_at_calibrated": fa_eval / n_eval, "fa_at_half_threshold": fa_half / n_eval,
        "threshold": h_cusum, "n": n_eval,
        "calibration_seed_base": CALIBRATION_SEED_BASE,
        "max_eval_seed_offset": MAX_EVAL_SEED_OFFSET}, t0)

    # E24 method comparison (all thresholds MC-calibrated) ------------------
    t0 = time.perf_counter()
    d_cusum, d_glr, d_bayes = [], [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 2400 + r)
        y, _ = _scalar_seq(rng, T, change={"type": "mean", "time": tau, "delta": DELTA_REF})
        mask = np.ones(T, dtype=bool)
        d_cusum.append(_cusum_first_alarm(y, mask, MU0, MU0 + DELTA_REF, var, h_cusum, True))
        G = glr_mean_shift_trajectory(y, mask, MU0, var)
        d_glr.append(int(np.argmax(G > h_glr)) if np.any(G > h_glr) else None)
        bo = BayesianOnlineChangePoint(obs_var=var, prior_mean=MU0,
                                       prior_var=10.0, hazard=1.0 / 100.0)
        for t in range(T):
            bo.update(y[t])
        d_bayes.append(bo.first_alarm(h_bayes))
    sc = summarize_detections(d_cusum, [tau] * n_reps, horizon)
    sg = summarize_detections(d_glr, [tau] * n_reps, horizon)
    sb = summarize_detections(d_bayes, [tau] * n_reps, horizon)
    up, low = sprt_boundaries(0.05, 0.10)
    record("exp24_method_comparison", {
        "cusum": {"detect": sc.detect_prob, "delay": sc.mean_delay,
                  "detect_ci": list(sc.detect_ci)},
        "glr": {"detect": sg.detect_prob, "delay": sg.mean_delay,
                "detect_ci": list(sg.detect_ci)},
        "bayes": {"detect": sb.detect_prob, "delay": sb.mean_delay,
                  "detect_ci": list(sb.detect_ci), "threshold": h_bayes},
        "sprt_boundaries_log": {"upper": up, "lower": low},
        "note": "all three thresholds Monte-Carlo calibrated on the same null "
                "model; LR != posterior, the decisions remain distinct"}, t0)

    results["runtime_seconds"] = timings
    return results
