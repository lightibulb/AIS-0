"""P1.7 experiments E1-E24: sequential change detection under realistic stress.

Ground truth (change times / labels) is used ONLY for evaluation, never passed
to a detector. Detectors receive (y, mask, quality, model params) only.
"""
from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np

from .bayesian import BayesianOnlineChangePoint
from .calibration import calibrate_max_stat_threshold, spirt_boundaries
from .cusum import CUSUM, run_cusum_mean_shift
from .evaluation import summarize_detections
from .glr import glr_mean_shift_trajectory, glr_variance_change_trajectory
from .predictive import (
    ar1_observed_conditional_logliks,
    gaussian_mean_shift_increment,
    gaussian_mean_shift_increment_hetero,
    mv_mean_shift_increment,
)
from ais0.missingness import mcar_mask, mnar_clip_mask
from ais0.temporal import ScalarAR1

__all__ = ["run_p17_experiments"]

SIGMA = 1.0
MU0 = 0.0
DELTA_REF = 1.0          # CUSUM design shift, in sigma units
TARGET_FA = 0.05


def _scalar_seq(rng, T, mu0=MU0, sigma=SIGMA, phi=0.0, change=None):
    """Generate a scalar stream; returns (y, tau). change is a dict or None."""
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
        proc = ScalarAR1(phi=phi, stationary_variance=sigma * sigma)
        noise = proc.sample(T, rng, init="stationary")
    return mu + noise, tau


def _var_change_seq(rng, T, mu0=MU0, sigma0=SIGMA, sigma1=2.0, tau=None):
    tau = T // 2 if tau is None else int(tau)
    y = np.concatenate([mu0 + rng.standard_normal(tau) * sigma0,
                        mu0 + rng.standard_normal(T - tau) * sigma1])
    return y, tau


def _cusum_first_alarm(y, mask, mu0, mu1, var, threshold, two_sided=True):
    _, _, _, first = run_cusum_mean_shift(y, mask, mu0, mu1, var, threshold, two_sided)
    return first


def run_p17_experiments(seed: int = 20261131, n_reps: int = 20) -> Dict[str, Any]:
    results: Dict[str, Any] = {"seed": int(seed), "is_synthetic": True}
    timings: Dict[str, float] = {}

    def record(name, payload, t0):
        results[name] = payload
        timings[name] = time.perf_counter() - t0

    T, tau = 300, 150
    var = SIGMA * SIGMA
    horizon = T

    # ---- calibrate the CUSUM threshold once on pure-null streams ----------
    t0 = time.perf_counter()

    def _null_max_cusum(rng):
        y = rng.standard_normal(T) * SIGMA + MU0
        mask = np.ones(T, dtype=bool)
        _, gp, gn, _ = run_cusum_mean_shift(y, mask, MU0, MU0 + DELTA_REF, var,
                                            threshold=1e9, two_sided=True)
        return float(max(gp.max(), gn.max()))

    h_cusum, null_maxima = calibrate_max_stat_threshold(
        _null_max_cusum, n_sims=300, target_fa=TARGET_FA, seed=seed)
    record("cusum_calibration", {"threshold": h_cusum, "n_sims": 300,
                                 "target_fa": TARGET_FA}, t0)

    def _detect_batch(change, reps, detector="cusum", sigma=SIGMA, phi=0.0,
                      missing_rate=0.0, two_sided=True, seed_off=0):
        firsts, taus = [], []
        for r in range(reps):
            rng = np.random.default_rng(seed + seed_off + r)
            y, ctau = _scalar_seq(rng, T, sigma=sigma, phi=phi, change=change)
            mask = mcar_mask((T,), missing_rate, rng) if missing_rate > 0 else np.ones(T, dtype=bool)
            if detector == "cusum":
                fa = _cusum_first_alarm(y, mask, MU0, MU0 + DELTA_REF, var,
                                        h_cusum, two_sided)
            elif detector == "glr_mean":
                G = glr_mean_shift_trajectory(y, mask, MU0, var)
                fa = int(np.argmax(G > h_glr)) if np.any(G > h_glr) else None
            elif detector == "glr_var":
                G = glr_variance_change_trajectory(y, mask, MU0, var)
                fa = int(np.argmax(G > h_glr_var)) if np.any(G > h_glr_var) else None
            firsts.append(fa)
            taus.append(ctau)
        return summarize_detections(firsts, taus, horizon)

    # calibrate GLR thresholds on null too
    def _null_max_glr_mean(rng):
        y = rng.standard_normal(T) * SIGMA
        return float(glr_mean_shift_trajectory(y, np.ones(T, bool), MU0, var).max())

    def _null_max_glr_var(rng):
        y = rng.standard_normal(T) * SIGMA
        return float(glr_variance_change_trajectory(y, np.ones(T, bool), MU0, var).max())

    h_glr, _ = calibrate_max_stat_threshold(_null_max_glr_mean, 200, TARGET_FA, seed + 7777)
    h_glr_var, _ = calibrate_max_stat_threshold(_null_max_glr_var, 200, TARGET_FA, seed + 8888)

    # E1 stable null stays quiet -------------------------------------------
    t0 = time.perf_counter()
    s_null = _detect_batch(None, max(n_reps * 3, 60), detector="cusum", seed_off=100)
    record("exp1_stable_null", {"fa_prob": s_null.fa_prob, "fa_ci": s_null.fa_ci,
                                 "n": s_null.n_null}, t0)

    # E2/E3 known +/- mean shift ------------------------------------------
    t0 = time.perf_counter()
    s_pos = _detect_batch({"type": "mean", "time": tau, "delta": DELTA_REF},
                          n_reps, detector="cusum", seed_off=200)
    s_neg = _detect_batch({"type": "mean", "time": tau, "delta": -DELTA_REF},
                          n_reps, detector="cusum", seed_off=300)
    record("exp2_positive_shift", {"detect_prob": s_pos.detect_prob,
                                    "mean_delay": s_pos.mean_delay}, t0)
    record("exp3_negative_shift", {"detect_prob": s_neg.detect_prob,
                                    "mean_delay": s_neg.mean_delay}, t0)

    # E4 unknown shift via GLR --------------------------------------------
    t0 = time.perf_counter()
    s_glr = _detect_batch({"type": "mean", "time": tau, "delta": DELTA_REF},
                          n_reps, detector="glr_mean", seed_off=400)
    record("exp4_unknown_shift_glr", {"detect_prob": s_glr.detect_prob,
                                       "mean_delay": s_glr.mean_delay}, t0)

    # E5 small vs large shift delay ---------------------------------------
    t0 = time.perf_counter()
    s_small = _detect_batch({"type": "mean", "time": tau, "delta": 0.5},
                            n_reps, detector="cusum", seed_off=500)
    s_large = _detect_batch({"type": "mean", "time": tau, "delta": 2.0},
                            n_reps, detector="cusum", seed_off=600)
    record("exp5_small_vs_large", {"delay_small": s_small.mean_delay,
                                    "delay_large": s_large.mean_delay,
                                    "detect_small": s_small.detect_prob,
                                    "detect_large": s_large.detect_prob}, t0)

    # E6 gradual drift ------------------------------------------------------
    t0 = time.perf_counter()
    s_drift = _detect_batch({"type": "drift", "time": tau, "rate": 0.05},
                            n_reps, detector="cusum", seed_off=700)
    record("exp6_gradual_drift", {"detect_prob": s_drift.detect_prob,
                                   "mean_delay": s_drift.mean_delay}, t0)

    # E7 temporary shift (evidence reversal) --------------------------------
    t0 = time.perf_counter()
    s_temp = _detect_batch({"type": "temp", "time": tau, "duration": 20, "delta": 2.0},
                           n_reps, detector="cusum", seed_off=800)
    record("exp7_temporary_shift", {"detect_prob": s_temp.detect_prob,
                                     "note": "CUSUM resets toward 0 after the shift ends"}, t0)

    # E8/E9 variance change via variance GLR -------------------------------
    t0 = time.perf_counter()
    firsts_inc, firsts_dec, taus_v = [], [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 900 + r)
        y, vt = _var_change_seq(rng, T, sigma0=1.0, sigma1=2.0, tau=tau)
        G = glr_variance_change_trajectory(y, np.ones(T, bool), MU0, var)
        firsts_inc.append(int(np.argmax(G > h_glr_var)) if np.any(G > h_glr_var) else None)
        taus_v.append(vt)
    s_inc = summarize_detections(firsts_inc, taus_v, horizon)
    firsts_dec = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 950 + r)
        y, vt = _var_change_seq(rng, T, sigma0=2.0, sigma1=1.0, tau=tau)
        G = glr_variance_change_trajectory(y, np.ones(T, bool), MU0, 4.0)
        firsts_dec.append(int(np.argmax(G > h_glr_var)) if np.any(G > h_glr_var) else None)
    s_dec = summarize_detections(firsts_dec, taus_v, horizon)
    record("exp8_variance_increase", {"detect_prob": s_inc.detect_prob}, t0)
    record("exp9_variance_decrease", {"detect_prob": s_dec.detect_prob}, t0)

    # E10/E11 multivariate: covariance change + correlated-feature alarms ---
    t0 = time.perf_counter()
    from ais0.missingness import marginal_gaussian_loglikelihood  # noqa: F401
    rho = 0.8
    S0 = np.array([[1.0, rho], [rho, 1.0]])
    S1 = np.array([[1.0, -rho], [-rho, 1.0]])   # covariance structure flips
    cov_llr = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1000 + r)
        L0 = np.linalg.cholesky(S0)
        L1 = np.linalg.cholesky(S1)
        z = rng.standard_normal((T, 2))
        Y = np.vstack([z[:tau] @ L0.T, z[tau:] @ L1.T])
        from .predictive import mvn_logpdf
        s = 0.0
        for t in range(T):
            s += mvn_logpdf(Y[t], np.zeros(2), S1) - mvn_logpdf(Y[t], np.zeros(2), S0)
        cov_llr.append(s)
    # E11: independent univariate detectors over-alarm on correlated null
    uni_fa, mv_fa = 0, 0
    reps11 = max(n_reps * 4, 80)
    for r in range(reps11):
        rng = np.random.default_rng(seed + 1100 + r)
        L0 = np.linalg.cholesky(S0)
        Y = rng.standard_normal((T, 2)) @ L0.T
        mask = np.ones(T, dtype=bool)
        a0 = _cusum_first_alarm(Y[:, 0], mask, MU0, MU0 + DELTA_REF, var, h_cusum, True)
        a1 = _cusum_first_alarm(Y[:, 1], mask, MU0, MU0 + DELTA_REF, var, h_cusum, True)
        if a0 is not None or a1 is not None:
            uni_fa += 1
        delta_vec = np.array([DELTA_REF, DELTA_REF])
        cus = CUSUM(threshold=h_cusum, two_sided=False, reset_on_alarm=False)
        alarm = None
        for t in range(T):
            ell = mv_mean_shift_increment(Y[t], np.zeros(2), delta_vec, S0)
            up, _ = cus.update(ell)
            if up and alarm is None:
                alarm = t
        if alarm is not None:
            mv_fa += 1
    record("exp10_covariance_change", {"terminal_llr_mean": float(np.mean(cov_llr))}, t0)
    record("exp11_correlated_false_alarms", {
        "univariate_any_fa": uni_fa / reps11, "multivariate_fa": mv_fa / reps11}, t0)

    # E12/E13 AR(1): conditional vs independence misuse ---------------------
    t0 = time.perf_counter()
    phi = 0.8
    cond_abs, iid_abs = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1300 + r)
        y, _ = _scalar_seq(rng, T, phi=phi)
        mask = np.ones(T, dtype=bool)
        mu1 = MU0 + DELTA_REF
        # conditional increments
        idx, ll0 = ar1_observed_conditional_logliks(y - MU0, mask, phi, var)
        _, ll1 = ar1_observed_conditional_logliks(y - mu1, mask, phi, var)
        S_cond = float(np.sum(ll1 - ll0))
        # naive iid increments (WRONG for correlated data)
        ell_iid = np.array([gaussian_mean_shift_increment(y[t], MU0, mu1, var) for t in range(T)])
        S_iid = float(ell_iid.sum())
        cond_abs.append(abs(S_cond))
        iid_abs.append(abs(S_iid))
    record("exp12_ar1_conditional", {"mean_abs_S_cond": float(np.mean(cond_abs))}, t0)
    record("exp13_independence_misuse", {
        "mean_abs_S_iid": float(np.mean(iid_abs)),
        "mean_abs_S_cond": float(np.mean(cond_abs)),
        "inflation": float(np.mean(iid_abs) / max(np.mean(cond_abs), 1e-9))}, t0)

    # E14/E15 missingness around null and change ----------------------------
    t0 = time.perf_counter()
    s_miss_null = _detect_batch(None, n_reps, detector="cusum", missing_rate=0.3, seed_off=1400)
    s_miss_change = _detect_batch({"type": "mean", "time": tau, "delta": DELTA_REF},
                                  n_reps, detector="cusum", missing_rate=0.3, seed_off=1500)
    record("exp14_missing_stable", {"fa_prob": s_miss_null.fa_prob}, t0)
    record("exp15_missing_change", {"detect_prob": s_miss_change.detect_prob,
                                     "mean_delay": s_miss_change.mean_delay}, t0)

    # E16 low-quality / heteroscedastic -------------------------------------
    t0 = time.perf_counter()
    fa_correct, fa_wrong = 0, 0
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1600 + r)
        sigma_t = np.ones(T)
        sigma_t[tau:tau + 60] = 3.0         # high-noise (low quality) interval, NO mean change
        y = MU0 + rng.standard_normal(T) * sigma_t
        mask = np.ones(T, dtype=bool)
        # correct: use per-observation variance
        cus_c = CUSUM(threshold=h_cusum, two_sided=True, reset_on_alarm=False)
        cus_w = CUSUM(threshold=h_cusum, two_sided=True, reset_on_alarm=False)
        ac = aw = None
        for t in range(T):
            ell_c = gaussian_mean_shift_increment_hetero(y[t], MU0, MU0 + DELTA_REF, sigma_t[t] ** 2)
            ell_w = gaussian_mean_shift_increment(y[t], MU0, MU0 + DELTA_REF, var)  # assumes var=1
            up_c, dn_c = cus_c.update(ell_c)
            up_w, dn_w = cus_w.update(ell_w)
            if (up_c or dn_c) and ac is None:
                ac = t
            if (up_w or dn_w) and aw is None:
                aw = t
        if ac is not None:
            fa_correct += 1
        if aw is not None:
            fa_wrong += 1
    record("exp16_low_quality", {"fa_quality_aware": fa_correct / n_reps,
                                  "fa_quality_ignoring": fa_wrong / n_reps}, t0)

    # E17 MNAR observation loss hides a shift --------------------------------
    t0 = time.perf_counter()
    det_mcar, det_mnar = 0, 0
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1700 + r)
        y, ctau = _scalar_seq(rng, T, change={"type": "mean", "time": tau, "delta": DELTA_REF})
        m_mcar = mcar_mask((T,), 0.3, rng)
        m_mnar = mnar_clip_mask(y, 1.0)     # MNAR: large values are preferentially lost
        if _cusum_first_alarm(y, m_mcar, MU0, MU0 + DELTA_REF, var, h_cusum, True) is not None:
            det_mcar += 1
        if _cusum_first_alarm(y, m_mnar, MU0, MU0 + DELTA_REF, var, h_cusum, True) is not None:
            det_mnar += 1
    record("exp17_mnar_loss", {"detect_mcar": det_mcar / n_reps,
                                "detect_mnar": det_mnar / n_reps}, t0)

    # E18 channel-like persistent shift (statistical, not causal) -----------
    t0 = time.perf_counter()
    s_chan = _detect_batch({"type": "mean", "time": tau, "delta": DELTA_REF},
                           n_reps, detector="cusum", seed_off=1800)
    record("exp18_channel_like_shift", {
        "detect_prob": s_chan.detect_prob,
        "note": "detected as a statistical change; cause NOT attributed"}, t0)

    # E19 multiple changes --------------------------------------------------
    t0 = time.perf_counter()
    n_alarm = 0
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1900 + r)
        mu = np.full(T, MU0)
        mu[80:140] += DELTA_REF
        mu[200:] += DELTA_REF
        y = mu + rng.standard_normal(T) * SIGMA
        mask = np.ones(T, dtype=bool)
        cus = CUSUM(threshold=h_cusum, two_sided=True, reset_on_alarm=True)
        alarms = 0
        for t in range(T):
            ell = gaussian_mean_shift_increment(y[t], MU0, MU0 + DELTA_REF, var)
            up, dn = cus.update(ell)
            if up or dn:
                alarms += 1
        if alarms >= 2:
            n_alarm += 1
    record("exp19_multiple_changes", {"frac_two_or_more_alarms": n_alarm / n_reps}, t0)

    # E20 short-lived change is hard ----------------------------------------
    t0 = time.perf_counter()
    s_short = _detect_batch({"type": "temp", "time": tau, "duration": 5, "delta": 1.0},
                            n_reps, detector="cusum", seed_off=2000)
    record("exp20_short_lived", {"detect_prob": s_short.detect_prob,
                                  "missed_rate": 1.0 - s_short.detect_prob}, t0)

    # E21 gradual change under temporal correlation -------------------------
    t0 = time.perf_counter()
    s_grad_ar = _detect_batch({"type": "drift", "time": tau, "rate": 0.05},
                              n_reps, detector="cusum", phi=0.6, seed_off=2100)
    record("exp21_gradual_correlated", {"detect_prob": s_grad_ar.detect_prob,
                                         "mean_delay": s_grad_ar.mean_delay}, t0)

    # E22 model misspecification under the null (heavy-tailed data) ---------
    t0 = time.perf_counter()
    fa_clean, fa_heavy = 0, 0
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 2200 + r)
        y_clean = rng.standard_normal(T)
        contam = rng.random(T) < 0.05
        y_heavy = rng.standard_normal(T)
        y_heavy[contam] += rng.standard_normal(int(contam.sum())) * 6.0
        mask = np.ones(T, dtype=bool)
        if _cusum_first_alarm(y_clean, mask, MU0, MU0 + DELTA_REF, var, h_cusum, True) is not None:
            fa_clean += 1
        if _cusum_first_alarm(y_heavy, mask, MU0, MU0 + DELTA_REF, var, h_cusum, True) is not None:
            fa_heavy += 1
    record("exp22_null_misspecification", {"fa_clean_gaussian": fa_clean / n_reps,
                                            "fa_heavy_tail": fa_heavy / n_reps}, t0)

    # E23 calibration/evaluation separation --------------------------------
    t0 = time.perf_counter()
    fa_eval = 0
    n_eval = 100
    for r in range(n_eval):
        rng = np.random.default_rng(seed + 100000 + r)   # DISJOINT from calibration
        y = rng.standard_normal(T)
        if _cusum_first_alarm(y, np.ones(T, bool), MU0, MU0 + DELTA_REF, var,
                              h_cusum, True) is not None:
            fa_eval += 1
    fa_at_half = 0
    for r in range(n_eval):
        rng = np.random.default_rng(seed + 100000 + r)
        y = rng.standard_normal(T)
        if _cusum_first_alarm(y, np.ones(T, bool), MU0, MU0 + DELTA_REF, var,
                              h_cusum / 2.0, True) is not None:
            fa_at_half += 1
    record("exp23_calibration_eval_split", {
        "fa_at_calibrated": fa_eval / n_eval, "fa_at_half_threshold": fa_at_half / n_eval,
        "threshold": h_cusum}, t0)

    # E24 CUSUM vs GLR vs Bayesian -----------------------------------------
    t0 = time.perf_counter()
    d_cusum, d_glr, d_bayes = [], [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 2400 + r)
        y, ctau = _scalar_seq(rng, T, change={"type": "mean", "time": tau, "delta": DELTA_REF})
        mask = np.ones(T, dtype=bool)
        d_cusum.append(_cusum_first_alarm(y, mask, MU0, MU0 + DELTA_REF, var, h_cusum, True))
        G = glr_mean_shift_trajectory(y, mask, MU0, var)
        d_glr.append(int(np.argmax(G > h_glr)) if np.any(G > h_glr) else None)
        bo = BayesianOnlineChangePoint(obs_var=var, prior_mean=MU0, prior_var=10.0, hazard=1.0 / 100.0)
        for t in range(T):
            bo.update(y[t])
        d_bayes.append(bo.first_alarm(0.5))
    sc = summarize_detections(d_cusum, [tau] * n_reps, horizon)
    sg = summarize_detections(d_glr, [tau] * n_reps, horizon)
    sb = summarize_detections(d_bayes, [tau] * n_reps, horizon)
    up, low = spirt_boundaries(0.05, 0.10)
    record("exp24_method_comparison", {
        "cusum": {"detect": sc.detect_prob, "delay": sc.mean_delay},
        "glr": {"detect": sg.detect_prob, "delay": sg.mean_delay},
        "bayes": {"detect": sb.detect_prob, "delay": sb.mean_delay},
        "sprt_boundaries_log": {"upper": up, "lower": low}}, t0)

    results["runtime_seconds"] = timings
    return results
