"""End-to-end: all 24 experiments + real leakage guard + demo smoke.

Audit M14: assertions are NON-VACUOUS. `fa_ignoring >= fa_aware` passed while
both were 1.0; the quality-aware arm must now actually stay near nominal.
"""
import inspect
import json
import os
import subprocess
import sys
import tempfile

from ais0.changepoint import (
    CALIBRATION_SEED_BASE,
    MAX_EVAL_SEED_OFFSET,
    run_p17_experiments,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_all_twentyfour_p17_experiments():
    res = run_p17_experiments(seed=20261131, n_reps=20)
    keys = [k for k in res if k.startswith("exp")]
    assert len(keys) == 24
    assert res["exp1_stable_null"]["fa_prob"] <= 0.15
    assert res["exp2_positive_shift"]["detect_prob"] >= 0.6
    assert res["exp3_negative_shift"]["detect_prob"] >= 0.6
    assert res["exp5_small_vs_large"]["delay_large"] < res["exp5_small_vs_large"]["delay_small"]
    e13 = res["exp13_independence_misuse"]
    assert e13["mean_abs_S_iid"] > e13["mean_abs_S_cond"]
    assert res["exp11_correlated_false_alarms"]["univariate_any_fa"] >= \
        res["exp11_correlated_false_alarms"]["multivariate_fa"]
    # H1: non-vacuous. The quality-aware arm must be near nominal, not 1.0.
    e16 = res["exp16_low_quality"]
    assert e16["fa_quality_aware"] <= 0.15
    assert e16["fa_quality_ignoring"] > e16["fa_quality_aware"] + 0.2
    assert res["exp17_mnar_loss"]["detect_mcar"] >= res["exp17_mnar_loss"]["detect_mnar"]
    assert res["exp22_null_misspecification"]["fa_heavy_tail"] >= \
        res["exp22_null_misspecification"]["fa_clean_gaussian"]
    assert res["exp23_calibration_eval_split"]["fa_at_half_threshold"] >= \
        res["exp23_calibration_eval_split"]["fa_at_calibrated"]


def test_multiple_changes_beat_null_control():
    """H2: the >=2-alarm rate must exceed a pure-null control, not be 1.0 by drift."""
    res = run_p17_experiments(seed=20261131, n_reps=20)
    e19 = res["exp19_multiple_changes"]
    assert e19["frac_two_or_more_alarms_null"] <= 0.2
    assert e19["frac_two_or_more_alarms"] > e19["frac_two_or_more_alarms_null"]


def test_channel_shift_is_executably_non_attributable():
    res = run_p17_experiments(seed=20261131, n_reps=5)
    e18 = res["exp18_channel_like_shift"]
    assert e18["observations_identical"] is True
    assert e18["first_alarm_identical"] is True


def test_gradual_correlated_reports_both_arms():
    res = run_p17_experiments(seed=20261131, n_reps=10)
    e21 = res["exp21_gradual_correlated"]
    for k in ("detect_prob_iid", "detect_prob_ar1_conditional"):
        assert 0.0 <= e21[k] <= 1.0
    assert "detect_ci_ar1_conditional" in e21


def test_method_comparison_thresholds_are_calibrated():
    res = run_p17_experiments(seed=20261131, n_reps=10)
    e24 = res["exp24_method_comparison"]
    assert e24["bayes"]["threshold"] > 0.0
    for k in ("cusum", "glr", "bayes"):
        assert 0.0 <= e24[k]["detect"] <= 1.0


def test_calibration_and_evaluation_seed_blocks_are_disjoint():
    assert CALIBRATION_SEED_BASE > MAX_EVAL_SEED_OFFSET


def test_cusum_is_causal_no_future_leakage():
    from ais0.changepoint import CUSUM
    from ais0.changepoint.predictive import gaussian_mean_shift_increment
    import numpy as np
    rng = np.random.default_rng(0)
    y = rng.standard_normal(100)
    c1 = CUSUM(threshold=1e9, two_sided=False, reset_on_alarm=False)
    g_before = []
    for t in range(50):
        c1.update(gaussian_mean_shift_increment(y[t], 0.0, 1.0, 1.0))
        g_before.append(c1.g_pos)
    y2 = y.copy()
    y2[50:] += 100.0
    c2 = CUSUM(threshold=1e9, two_sided=False, reset_on_alarm=False)
    for t in range(50):
        c2.update(gaussian_mean_shift_increment(y2[t], 0.0, 1.0, 1.0))
        assert c2.g_pos == g_before[t]


def test_detectors_do_not_accept_ground_truth():
    """Signature-based guard (the previous substring check was tautological)."""
    from ais0.changepoint import bayesian, cusum, glr, likelihood
    banned = {"change_time", "tau", "ground_truth", "ordinary", "labels", "truth"}
    fns = (cusum.run_cusum_mean_shift, cusum.CUSUM.update,
           glr.glr_mean_shift_trajectory, glr.glr_variance_change_trajectory,
           likelihood.iid_gaussian_loglik, likelihood.sequential_llr,
           bayesian.BayesianOnlineChangePoint.update)
    for fn in fns:
        params = set(inspect.signature(fn).parameters)
        assert not (params & banned), (fn.__qualname__, params & banned)


def test_p17_demo_runs_and_records_provenance():
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "examples", "demo_p17.py"),
             "--outdir", td, "--no-plot"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        path = os.path.join(td, "p17_summary.json")
        assert os.path.isfile(path)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        prov = data["_provenance"]
        assert prov["phase"] == "P1.7" and prov["seed"] == 20261131
        assert len([k for k in data["experiments"] if k.startswith("exp")]) == 24
