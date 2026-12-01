"""P1.6 metrics, adversarial references, and the 20 controlled experiments.

Generation is separate from evaluation. Ground truth and mechanism parameters
are used only by the evaluator, never passed to estimator APIs. Oracle-assisted
corrections are explicitly labeled where used. Adversarial imputation helpers
exist ONLY to demonstrate and measure failure modes.
"""
from __future__ import annotations

import time
from math import erfc, exp, pi, sqrt
from typing import Any, Dict

import numpy as np

from .information import gaussian_observation_information
from .likelihood import (
    marginal_gaussian_loglikelihood,
    scalar_ar1_observed_log_likelihood,
    scalar_ar1_observed_log_likelihood_dense,
)
from .mechanisms import mar_quality_mask, mcar_mask, mnar_clip_mask
from .quality import quality_to_covariance, sample_quality

__all__ = ["estimation_summary", "coverage_fraction", "missingness_summary",
           "zero_impute", "mean_impute", "truncated_normal_mean_mle",
           "run_p16_experiments"]

Z_90 = 1.6448536269514722  # two-sided 90% normal quantile


def estimation_summary(estimates, truth) -> Dict[str, Any]:
    est = np.asarray(estimates, dtype=float)
    tru = np.asarray(truth, dtype=float)
    if est.shape != tru.shape:
        raise ValueError("estimates/truth shape mismatch")
    err = est - tru
    return {"bias": float(np.mean(err)),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))),
            "n": int(est.size)}


def coverage_fraction(center, sd, truth, z: float = Z_90) -> float:
    c = np.asarray(center, dtype=float)
    s = np.asarray(sd, dtype=float)
    t = np.asarray(truth, dtype=float)
    if c.shape != t.shape or s.shape not in ((), c.shape):
        raise ValueError("coverage input shape mismatch")
    if np.any(s < 0):
        raise ValueError("sd must be non-negative")
    return float(np.mean(np.abs(t - c) <= z * s))


def missingness_summary(valid_mask) -> Dict[str, Any]:
    m = np.asarray(valid_mask)
    if m.dtype != np.bool_ or m.ndim != 2:
        raise ValueError("valid_mask must be a 2-D boolean array")
    T, d = m.shape
    full_missing = ~np.any(m, axis=1)
    runs, cur = [], 0
    for flag in full_missing:
        if flag:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return {"T": T, "d": d,
            "missing_rate": float(1.0 - m.mean()),
            "per_dim_missing_rate": (1.0 - m.mean(axis=0)).tolist(),
            "n_fully_missing_rows": int(full_missing.sum()),
            "max_consecutive_fully_missing": int(max(runs)) if runs else 0,
            "n_fully_missing_intervals": len(runs)}


def zero_impute(Y, valid_mask) -> np.ndarray:
    """ADVERSARIAL REFERENCE ONLY: replace missing cells with 0.0. Wrong by
    design (fabricated measurements); exists to measure the failure."""
    Y = np.asarray(Y, dtype=float)
    m = np.asarray(valid_mask)
    if m.dtype != np.bool_ or m.shape != Y.shape:
        raise ValueError("mask must be boolean with Y's shape")
    return np.where(m, Y, 0.0)


def mean_impute(Y, valid_mask) -> np.ndarray:
    """ADVERSARIAL REFERENCE ONLY: replace missing cells with the observed
    column mean (0.0 if a column is entirely missing). Wrong by design:
    imputed values carry no uncertainty and deflate variance."""
    Y = np.asarray(Y, dtype=float)
    m = np.asarray(valid_mask)
    if m.dtype != np.bool_ or m.shape != Y.shape:
        raise ValueError("mask must be boolean with Y's shape")
    out = np.where(m, Y, 0.0)
    for j in range(Y.shape[1]):
        col = m[:, j]
        if col.any():
            out[~col, j] = float(np.mean(Y[col, j]))
    return out


def _phi(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def _Phi(x: float) -> float:
    return 0.5 * erfc(-x / sqrt(2.0))


def truncated_normal_mean_mle(values, clip: float, sigma: float = 1.0) -> float:
    """MLE of mu for N(mu, sigma^2) two-sided truncated to [-clip, clip], with
    clip and sigma ASSUMED KNOWN. Recovery under MNAR clipping is possible only
    under exactly this added assumption (exp E20); without it the problem is
    not identifiable. Score is strictly decreasing in mu; bisection is safe."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 0:
        raise ValueError("no observed values")
    if not np.all(np.isfinite(v)):
        raise ValueError("non-finite values")
    c = float(clip)
    s = float(sigma)
    if c <= 0.0 or s <= 0.0:
        raise ValueError("clip and sigma must be > 0")
    if np.any(np.abs(v) > c + 1e-9):
        raise ValueError("values outside the clipping bounds")
    k = v.size
    total = float(v.sum())
    ybar = total / k

    def score(mu: float) -> float:
        a = (c - mu) / s
        b = (-c - mu) / s
        A = _Phi(a) - _Phi(b)
        return (total - k * mu) / (s * s) + (k / s) * (_phi(a) - _phi(b)) / A

    lo, hi = ybar - 10.0 * s, c
    flo, fhi = score(lo), score(hi)
    if flo <= 0.0:
        return lo
    if fhi >= 0.0:
        return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if score(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_p16_experiments(seed: int = 20261130, n_reps: int = 8) -> Dict[str, Any]:
    """Run the 20 controlled P1.6 experiments (E1-E20) and return metrics."""
    results: Dict[str, Any] = {"seed": int(seed), "is_synthetic": True,
                               "n_reps_default": int(n_reps)}
    timings: Dict[str, float] = {}

    def record(name, payload, t0):
        results[name] = payload
        timings[name] = time.perf_counter() - t0

    # ---------- E1: complete observations as reference ----------
    t0 = time.perf_counter()
    T1, mu1 = 1000, np.array([1.0, -0.5])
    S1 = np.array([[1.0, 0.3], [0.3, 1.0]])
    L1 = np.linalg.cholesky(S1)
    rms, lls = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1000 + r)
        Y = rng.standard_normal((T1, 2)) @ L1.T + mu1
        res = marginal_gaussian_loglikelihood(Y, mu1, S1, np.ones((T1, 2), dtype=bool))
        rms.append(float(np.linalg.norm(Y.mean(axis=0) - mu1)))
        lls.append(res.log_likelihood)
    record("exp1_complete_reference", {
        "mean_rmse": float(np.mean(rms)), "std_rmse": float(np.std(rms, ddof=1)),
        "mean_ll": float(np.mean(lls)), "T": T1, "n_reps": n_reps}, t0)

    # ---------- E2: MCAR with increasing missingness ----------
    t0 = time.perf_counter()
    rates = [0.0, 0.15, 0.3, 0.45, 0.6]
    bias_m, bias_z, n_obs = {}, {}, {}
    for p in rates:
        bm, bz, no = [], [], []
        for r in range(n_reps):
            rng = np.random.default_rng(seed + 2000 + r)
            y = 1.0 + rng.standard_normal((2000, 1))
            mask = mcar_mask((2000, 1), p, rng)
            obs = y[mask]
            bm.append(float(obs.mean()) - 1.0)
            bz.append(float(zero_impute(y, mask).mean()) - 1.0)
            no.append(int(obs.size))
        bias_m[str(p)] = float(np.mean(bm))
        bias_z[str(p)] = float(np.mean(bz))
        n_obs[str(p)] = float(np.mean(no))
    record("exp2_mcar_increasing_missingness", {
        "rates": rates, "bias_marginal": bias_m, "bias_zero_impute": bias_z,
        "n_obs_mean": n_obs, "n_reps": n_reps,
        "note": "marginal inference stays unbiased under MCAR; zero-imputation bias = -rate*mu"}, t0)

    # ---------- E3: MAR dependent on observed quality ----------
    t0 = time.perf_counter()
    T3 = 3000
    naive_b, corr_b, strata = [], [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 3000 + r)
        eps1 = rng.standard_normal(T3)
        eta = rng.standard_normal(T3)
        u = rng.standard_normal(T3)
        q = np.clip(0.5 + 0.4 * eps1 + 0.2 * u, 0.01, 0.99)
        y0 = 1.0 + 0.8 * eps1 + 0.6 * eta
        mask = mar_quality_mask(q, 0.5, 3.0, 1, rng)[:, 0]
        naive_b.append(float(y0[mask].mean()) - 1.0)
        filled = np.where(mask, y0, 1.0 + 0.8 * eps1)  # oracle-assisted, labeled
        corr_b.append(float(filled.mean()) - 1.0)
        tert = np.quantile(q, [1.0 / 3.0, 2.0 / 3.0])
        lo = q <= tert[0]
        mid = (q > tert[0]) & (q <= tert[1])
        hi = q > tert[1]
        strata.append([float((~mask[g]).mean()) for g in (lo, mid, hi)])
    record("exp3_mar_quality", {
        "bias_naive_mean": float(np.mean(naive_b)),
        "bias_oracle_corrected_mean": float(np.mean(corr_b)),
        "strata_missing_rates_mean": np.mean(np.array(strata), axis=0).tolist(),
        "n_reps": n_reps,
        "note": "missingness depends only on observed q (MAR); correction uses generative coefficients and is oracle-assisted"}, t0)

    # ---------- E4: MNAR dependent on latent values ----------
    t0 = time.perf_counter()
    biases, mrate = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 4000 + r)
        y = 1.0 + rng.standard_normal(5000)
        mask = mnar_clip_mask(y, 2.0)
        biases.append(float(y[mask].mean()) - 1.0)
        mrate.append(float(1.0 - mask.mean()))
    record("exp4_mnar_clipping", {
        "bias_naive_mean": float(np.mean(biases)),
        "missing_rate_mean": float(np.mean(mrate)), "n_reps": n_reps,
        "note": "missingness depends on the value itself (MNAR); the mechanism is not identifiable from observed data alone"}, t0)

    # ---------- E5: random feature-wise missingness ----------
    t0 = time.perf_counter()
    rates5, T5, d5 = [0.1, 0.3, 0.5, 0.7], 3000, 4
    emp, info_ratio, info_trace, n_obs_list = [], [], [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 5000 + r)
        Y = rng.standard_normal((T5, d5))
        masks = np.stack([mcar_mask((T5,), p, rng) for p in rates5], axis=1)
        emp.append((1.0 - masks.mean(axis=0)).tolist())
        ir, it, no = [], [], []
        for j in range(d5):
            n_obs_j = int(masks[:, j].sum())
            info = gaussian_observation_information(np.eye(d5), np.eye(d5), observed_dims=[j])
            it.append(float(np.trace(info)) * n_obs_j)
            no.append(n_obs_j)
            ir.append(float(np.trace(info)) * n_obs_j / T5)
        info_ratio.append(ir)
        info_trace.append(it)
        n_obs_list.append(no)
    record("exp5_featurewise_missingness", {
        "rates": rates5,
        "emp_missing_rate_mean": np.mean(np.array(emp), axis=0).tolist(),
        "info_ratio_mean": np.mean(np.array(info_ratio), axis=0).tolist(),
        "info_trace_equals_n_obs": bool(np.allclose(
            np.mean(np.array(info_trace), axis=0), np.mean(np.array(n_obs_list), axis=0)))}, t0)

    # ---------- E6: entire missing time steps ----------
    t0 = time.perf_counter()
    from ais0.adaptation import KalmanBaselineTracker
    tr = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                               measurement_cov=[[0.25]])
    tr.update([1.0], 0.0)
    p_before = float(tr.posterior_covariance()[0, 0])
    res = tr.update([np.nan], 1.0, valid_mask=[False])
    p_after = float(tr.posterior_covariance()[0, 0])
    Y6 = np.array([[0.5], [np.nan], [-0.2]])
    M6 = np.array([[True], [False], [True]])
    lr = marginal_gaussian_loglikelihood(Y6, [0.0], [[1.0]], M6)
    record("exp6_fully_missing_steps", {
        "n_updates_during_missing": int(res.updated),
        "cov_before": p_before, "cov_after": p_after,
        "cov_grew": bool(p_after > p_before),
        "mean_unchanged": float(tr.posterior_mean()[0]),
        "n_empty_rows": lr.n_empty_rows}, t0)

    # ---------- E7: consecutive observation gaps ----------
    t0 = time.perf_counter()
    gaps = [5, 20, 60]
    P_start = None
    P_ends = []
    for G in gaps:
        trg = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                    measurement_cov=[[0.25]])
        trg.update([1.0], 0.0)
        if P_start is None:
            P_start = float(trg.posterior_covariance()[0, 0])
        trg.update([np.nan], float(G), valid_mask=[False])
        P_ends.append(float(trg.posterior_covariance()[0, 0]))
    record("exp7_consecutive_gaps", {"gap_lengths": gaps, "P_start": P_start,
                                     "P_end": P_ends}, t0)

    # ---------- E8: irregular observation intervals ----------
    t0 = time.perf_counter()
    ts = [0.0, 1.0, 3.0, 7.0, 15.0]
    tri = KalmanBaselineTracker([0.0], [[0.25]], process_cov_rate=[[0.01]],
                                measurement_cov=[[0.25]])
    ref_m, ref_P, ref_t, max_err = 0.0, 0.25, 0.0, 0.0
    for t in ts:
        tri.update([1.0], t)
        dt = t - ref_t
        Pp = ref_P + 0.01 * dt
        K = Pp / (Pp + 0.25)
        ref_m = ref_m + K * (1.0 - ref_m)
        ref_P = Pp - K * Pp
        ref_t = t
        max_err = max(max_err, abs(float(tri.posterior_mean()[0]) - ref_m),
                      abs(float(tri.posterior_covariance()[0, 0]) - ref_P))
    record("exp8_irregular_intervals", {"times": ts, "max_abs_err": float(max_err)}, t0)

    # ---------- E9: heteroscedastic measurements ----------
    t0 = time.perf_counter()
    n9 = 200
    gls_e, unw_e = [], []
    var9 = np.array([0.25] * (n9 // 2) + [4.0] * (n9 // 2))
    w9 = 1.0 / var9
    wsum = float(w9.sum())
    for r in range(n_reps * 2):
        rng = np.random.default_rng(seed + 9000 + r)
        y = rng.normal(0.0, np.sqrt(var9))
        gls_e.append(float((w9 * y).sum() / wsum) ** 2)
        unw_e.append(float(y.mean()) ** 2)
    record("exp9_heteroscedastic", {"gls_mse": float(np.mean(gls_e)),
                                    "unweighted_mse": float(np.mean(unw_e)),
                                    "n_obs": n9, "n_reps": n_reps * 2}, t0)

    # ---------- E10: correlated features with partial observations ----------
    t0 = time.perf_counter()
    T10 = 6000
    S10 = np.array([[1.0, 0.8], [0.8, 1.0]])
    L10 = np.linalg.cholesky(S10)
    diffs = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 10000 + r)
        Y = rng.standard_normal((T10, 2)) @ L10.T
        mask = np.ones((T10, 2), dtype=bool)
        mask[T10 // 2:, 1] = False
        ll_full = marginal_gaussian_loglikelihood(Y, np.zeros(2), S10, mask).log_likelihood
        ll_diag = marginal_gaussian_loglikelihood(Y, np.zeros(2), np.eye(2), mask).log_likelihood
        diffs.append(ll_full - ll_diag)
    I_full = gaussian_observation_information(np.eye(2), S10)
    I_part = gaussian_observation_information(np.eye(2), S10, observed_dims=[0])
    record("exp10_correlated_features_partial", {
        "ll_full_minus_diag_mean": float(np.mean(diffs)),
        "info_full_trace": float(np.trace(I_full)),
        "info_partial_trace": float(np.trace(I_part)), "T": T10}, t0)

    # ---------- E11: AR(1) noise with missing measurements ----------
    t0 = time.perf_counter()
    from ais0.temporal import ScalarAR1
    T11, phi11 = 400, 0.7
    adiff, ldiff = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 11000 + r)
        proc = ScalarAR1(phi=phi11, stationary_variance=1.0)
        y = proc.sample(T11, rng)
        mask = np.ones(T11, dtype=bool)
        mask[150:250] = False
        fact = scalar_ar1_observed_log_likelihood(y, mask, phi11, 1.0)
        dense = scalar_ar1_observed_log_likelihood_dense(y, mask, phi11, 1.0)
        v = y[mask].reshape(-1, 1)
        iid = marginal_gaussian_loglikelihood(v, [0.0], [[1.0]],
                                              np.ones((v.shape[0], 1), dtype=bool))
        adiff.append(abs(fact["log_likelihood"] - dense))
        ldiff.append(fact["log_likelihood"] - iid.log_likelihood)
    record("exp11_ar1_missing", {
        "factorised_vs_dense_max_abs": float(np.max(adiff)),
        "ll_factorised_minus_iid_mean": float(np.mean(ldiff)),
        "T": T11, "phi": phi11}, t0)

    # ---------- E12: missingness plus low quality ----------
    t0 = time.perf_counter()
    T12 = 2000
    P_comb, P_perf, info_ratios = [], [], []
    cal_sq = np.zeros(10)
    cal_R = np.zeros(10)
    err_c, err_p = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 12000 + r)
        row_mask = mcar_mask((T12,), 0.2, rng)
        q = sample_quality(T12, rng)
        R_t = quality_to_covariance(q, [[0.25]], [[2.0]])
        y = 1.0 + np.sqrt(R_t[:, 0, 0]) * rng.standard_normal(T12)
        tr_c = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                     measurement_cov=[[0.25]])
        tr_p = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                     measurement_cov=[[0.25]])
        info_acc = 0.0
        for t in range(T12):
            tr_p.update([y[t]], float(t), measurement_cov=[[0.25]])
            if row_mask[t]:
                tr_c.update([y[t]], float(t), measurement_cov=R_t[t])
                info_acc += 1.0 / float(R_t[t, 0, 0])
                b = min(int(q[t] * 10), 9)
                cal_sq[b] += float((y[t] - 1.0) ** 2)
                cal_R[b] += float(R_t[t, 0, 0])
        P_comb.append(float(tr_c.posterior_covariance()[0, 0]))
        P_perf.append(float(tr_p.posterior_covariance()[0, 0]))
        err_c.append(abs(float(tr_c.posterior_mean()[0]) - 1.0))
        err_p.append(abs(float(tr_p.posterior_mean()[0]) - 1.0))
        info_ratios.append(info_acc / (T12 / 0.25))
    record("exp12_missing_plus_low_quality", {
        "P_final_combined": float(np.mean(P_comb)),
        "P_final_perfect": float(np.mean(P_perf)),
        "info_ratio": float(np.mean(info_ratios)), "n_reps": n_reps,
        "mae_combined": float(np.mean(err_c)),
        "mae_perfect": float(np.mean(err_p)),
        "residual_calibration_ratio": float(
            np.sum(cal_sq) / max(float(np.sum(cal_R)), 1e-12)),
        "note": "observations are DRAWN from R(q); ratio ~1 means the realised "
                "residual variance matches the declared covariance"}, t0)

    # ---------- E13: incorrect zero imputation (adversarial) ----------
    t0 = time.perf_counter()
    T13 = 400
    errs_c, errs_z = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 13000 + r)
        y = 1.0 + 0.5 * rng.standard_normal(T13)
        mask = np.ones(T13, dtype=bool)
        mask[100:200] = False
        tr_c = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.001]],
                                     measurement_cov=[[0.25]])
        tr_z = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.001]],
                                     measurement_cov=[[0.25]])
        mc = mz = 1.0
        for t in range(T13):
            tr_c.update([y[t]], float(t), valid_mask=[mask[t]])
            tr_z.update([y[t] if mask[t] else 0.0], float(t))
            if t == 199:
                mc = float(tr_c.posterior_mean()[0])
                mz = float(tr_z.posterior_mean()[0])
        errs_c.append(abs(mc - 1.0))
        errs_z.append(abs(mz - 1.0))
    record("exp13_zero_imputation", {
        "correct_mean_err": float(np.mean(errs_c)),
        "zero_impute_mean_err": float(np.mean(errs_z)), "n_reps": n_reps,
        "note": "zero-filling fabricates measurements during gaps"}, t0)

    # ---------- E14: incorrect mean imputation (adversarial) ----------
    t0 = time.perf_counter()
    ratios = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 14000 + r)
        y = rng.standard_normal((2000, 1))
        mask = mcar_mask((2000, 1), 0.3, rng)
        ratios.append(float(np.var(mean_impute(y, mask), ddof=1)))
    record("exp14_mean_imputation", {
        "variance_ratio_mean": float(np.mean(ratios)), "expected_ratio": 0.7,
        "n_reps": n_reps,
        "note": "mean imputation deflates variance; imputed values carry no uncertainty"}, t0)

    # ---------- E15: ignoring quality-dependent covariance ----------
    t0 = time.perf_counter()
    reps15, n15 = 400, 30
    var15 = np.array([0.25] * 15 + [9.0] * 15)
    wsum15 = float(np.sum(1.0 / var15))
    se_correct = sqrt(1.0 / wsum15)
    se_wrong = sqrt(0.25 / n15)
    hit_c = hit_w = 0
    for r in range(reps15):
        rng = np.random.default_rng(seed + 15000 + r)
        y = rng.normal(0.0, np.sqrt(var15))
        mu_hat = float((y / var15).sum() / wsum15)
        if abs(mu_hat) <= Z_90 * se_correct:
            hit_c += 1
        if abs(mu_hat) <= Z_90 * se_wrong:
            hit_w += 1
    record("exp15_ignoring_quality_coverage", {
        "coverage_correct": hit_c / reps15, "coverage_wrong": hit_w / reps15,
        "nominal": 0.9, "n_reps": reps15}, t0)

    # ---------- E16: baseline estimation under missingness (P1.4) ----------
    t0 = time.perf_counter()
    from ais0.hierarchical import (
        HierarchicalConfig,
        SpeakerBaselineEstimator,
        VarianceComponentEstimator,
        generate_hierarchical_dataset,
    )

    def _hier(missing_rate, s):
        cfg = HierarchicalConfig(feature_dim=2, population_mean=[1.0, 1.0],
                                 between_speaker_cov=[[1.0, 0.0], [0.0, 1.0]],
                                 within_session_cov=[[0.5, 0.0], [0.0, 0.5]],
                                 residual_cov=[[0.5, 0.0], [0.0, 0.5]],
                                 n_speakers=25, sessions_per_speaker=3,
                                 obs_per_session=12, missing_rate=missing_rate, seed=s)
        ds = generate_hierarchical_dataset(cfg)
        est = SpeakerBaselineEstimator.fit_population(
            ds.true_population_mean, ds.true_B, ds.true_W, ds.true_R,
            covariance_source="known")
        pvars = [float(est.estimate_speaker(sp).posterior_cov[0, 0]) for sp in ds.speakers]
        fit = VarianceComponentEstimator(method="reml", max_iter=80).fit(ds)
        return float(np.mean(pvars)), float(abs(fit.population_mean[0] - 1.0)), list(fit.notes)

    _rf = [_hier(0.0, seed + 1600 + 101 * r) for r in range(4)]
    pv_full = float(np.mean([a[0] for a in _rf]))
    me_full = float(np.mean([a[1] for a in _rf]))
    _rm = [_hier(0.35, seed + 1600 + 101 * r) for r in range(4)]
    pv_miss = float(np.mean([a[0] for a in _rm]))
    me_miss = float(np.mean([a[1] for a in _rm]))
    notes_miss = _rm[-1][2]
    record("exp16_hierarchical_missingness", {
        "post_var_full_mean": pv_full, "post_var_missing_mean": pv_miss,
        "inflation": pv_miss / pv_full,
        "mu_err_full": me_full, "mu_err_missing": me_miss,
        "reml_notes": notes_miss}, t0)

    # ---------- E17: baseline adaptation under missingness (P1.5) ----------
    t0 = time.perf_counter()
    from ais0.adaptation import (
        AdaptationConfig,
        EMABaselineTracker,
        generate_adaptation_dataset,
    )
    from ais0.config import EventSpec, MissingSpec
    ds17 = generate_adaptation_dataset(AdaptationConfig(
        duration=1200, feature_dim=1, seed=seed + 1700, b0=[1.0], b_mean=[1.0],
        b_stationary_cov=[[0.0]], measurement_cov=[[0.25]],
        events=[EventSpec(500, 540, [3.0])],
        missing=MissingSpec(intervals=[(200, 300)])))
    view = ds17.get_observations_view()
    trk = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                measurement_cov=[[0.25]])
    ema_ok = EMABaselineTracker([1.0], 30.0)
    ema_zf = EMABaselineTracker([1.0], 30.0)
    n_upd = 0
    cov200 = cov300 = ema_ok_err = ema_zf_err = None
    for t in range(1200):
        x = view["observations"][t]
        m = view["valid_mask"][t]
        R = view["measurement_covariances"][t]
        resk = trk.update(x, float(t), measurement_cov=R, valid_mask=m)
        if 200 <= t < 300 and resk.updated:
            n_upd += 1
        if t == 199:
            cov200 = float(trk.posterior_covariance()[0, 0])
        if t == 299:
            cov300 = float(trk.posterior_covariance()[0, 0])
            ema_ok_err = abs(float(ema_ok.posterior_mean()[0]) - 1.0)
            ema_zf_err = abs(float(ema_zf.posterior_mean()[0]) - 1.0)
        ema_ok.update(x, float(t), measurement_cov=R, valid_mask=m)
        ema_zf.update([0.0 if not bool(m[0]) else float(x[0])], float(t),
                      measurement_cov=R)
    record("exp17_adaptation_missingness", {
        "n_updates_during_gap": n_upd,
        "cov_before_gap": cov200, "cov_after_gap": cov300,
        "correct_mean_err": ema_ok_err, "zerofill_mean_err": ema_zf_err}, t0)

    # ---------- E18: correlated observations treated as independent ----------
    t0 = time.perf_counter()
    reps18, T18, phi18 = 400, 100, 0.8
    proc18 = ScalarAR1(phi=phi18, stationary_variance=1.0)
    n_eff18 = proc18.effective_sample_size(T18, "finite")
    se_eff = sqrt(1.0 / n_eff18)
    se_iid = sqrt(1.0 / T18)
    hit_e = hit_i = 0
    for r in range(reps18):
        rng = np.random.default_rng(seed + 18000 + r)
        x = proc18.sample(T18, rng)
        mm = float(x.mean())
        if abs(mm) <= Z_90 * se_eff:
            hit_e += 1
        if abs(mm) <= Z_90 * se_iid:
            hit_i += 1
    record("exp18_correlated_as_independent", {
        "coverage_eff": hit_e / reps18, "coverage_iid": hit_i / reps18,
        "n_eff": float(n_eff18), "nominal": 0.9, "n_reps": reps18}, t0)

    # ---------- E19: recovery after prolonged gaps ----------
    t0 = time.perf_counter()
    tr19 = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                                 measurement_cov=[[0.25]])
    rng19 = np.random.default_rng(seed + 19000)
    for t in range(200):
        tr19.update([1.0 + 0.5 * rng19.standard_normal()], float(t))
    P_pre = float(tr19.posterior_covariance()[0, 0])
    tr19.update([np.nan], 999.0, valid_mask=[False])
    P_gap = float(tr19.posterior_covariance()[0, 0])
    recovery_k = None
    for i in range(1, 51):
        tr19.update([1.0], 999.0 + i)
        if float(tr19.posterior_covariance()[0, 0]) <= P_pre * 1.1:
            recovery_k = i
            break
    record("exp19_recovery_after_gap", {
        "P_pre": P_pre, "P_gap_end": P_gap, "gap_length": 800,
        "recovery_k": recovery_k}, t0)

    # ---------- E20: MNAR identifiability & misspecification ----------
    t0 = time.perf_counter()
    naive_b, mle_e = [], []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 20000 + r)
        y = 1.0 + rng.standard_normal(5000)
        mask = mnar_clip_mask(y, 2.0)
        v = y[mask]
        naive_b.append(float(v.mean()) - 1.0)
        mle_e.append(truncated_normal_mean_mle(v, clip=2.0, sigma=1.0) - 1.0)
    record("exp20_mnar_identifiability", {
        "naive_bias_mean": float(np.mean(naive_b)),
        "mle_err_mean": float(np.mean(mle_e)),
        "mle_err_abs_max": float(np.max(np.abs(np.array(mle_e)))),
        "note": ("recovery requires the clipping threshold and truncation model as "
                 "ASSUMPTIONS; MNAR is not identifiable from observed data alone")}, t0)

    results["runtime_seconds"] = timings
    return results
