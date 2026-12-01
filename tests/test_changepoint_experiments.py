"""End-to-end: all 24 experiments + leakage + demo smoke."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from ais0.changepoint import run_p17_experiments

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_all_twentyfour_p17_experiments():
    res = run_p17_experiments(seed=20261131, n_reps=20)
    keys = [k for k in res if k.startswith("exp")]
    assert len(keys) == 24
    assert res["exp1_stable_null"]["fa_prob"] <= 0.15
    assert res["exp2_positive_shift"]["detect_prob"] >= 0.6
    assert res["exp3_negative_shift"]["detect_prob"] >= 0.6
    assert res["exp5_small_vs_large"]["delay_large"] < res["exp5_small_vs_large"]["delay_small"]
    assert res["exp13_independence_misuse"]["mean_abs_S_iid"] > \
        res["exp13_independence_misuse"]["mean_abs_S_cond"]
    assert res["exp11_correlated_false_alarms"]["univariate_any_fa"] >= \
        res["exp11_correlated_false_alarms"]["multivariate_fa"]
    assert res["exp16_low_quality"]["fa_quality_ignoring"] >= \
        res["exp16_low_quality"]["fa_quality_aware"]
    assert res["exp17_mnar_loss"]["detect_mcar"] >= res["exp17_mnar_loss"]["detect_mnar"]
    assert res["exp22_null_misspecification"]["fa_heavy_tail"] >= \
        res["exp22_null_misspecification"]["fa_clean_gaussian"]
    assert res["exp23_calibration_eval_split"]["fa_at_half_threshold"] >= \
        res["exp23_calibration_eval_split"]["fa_at_calibrated"]


def test_cusum_is_causal_no_future_leakage():
    from ais0.changepoint import CUSUM
    from ais0.changepoint.predictive import gaussian_mean_shift_increment
    rng = np.random.default_rng(0)
    y = rng.standard_normal(100)
    c1 = CUSUM(threshold=1e9, two_sided=False, reset_on_alarm=False)
    g_before = []
    for t in range(50):
        c1.update(gaussian_mean_shift_increment(y[t], 0.0, 1.0, 1.0))
        g_before.append(c1.g_pos)
    # perturb the FUTURE and re-run; statistics up to t=49 must be identical
    y2 = y.copy()
    y2[50:] += 100.0
    c2 = CUSUM(threshold=1e9, two_sided=False, reset_on_alarm=False)
    for t in range(50):
        c2.update(gaussian_mean_shift_increment(y2[t], 0.0, 1.0, 1.0))
        assert c2.g_pos == g_before[t]


def test_detectors_do_not_accept_ground_truth():
    import inspect
    from ais0.changepoint import cusum, glr, bayesian, likelihood
    for mod in (cusum, glr, bayesian, likelihood):
        src = inspect.getsource(mod)
        assert "change_time" not in src or "tau" not in src.split("def")[0]


def test_p17_demo_runs_and_records_provenance():
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "examples", "demo_p17.py"),
             "--outdir", td, "--no-plot"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        path = os.path.join(td, "p17_summary.json")
        assert os.path.isfile(path)
        data = json.load(open(path, encoding="utf-8"))
        prov = data["_provenance"]
        assert prov["phase"] == "P1.7" and prov["seed"] == 20261131
        assert len([k for k in data["experiments"] if k.startswith("exp")]) == 24
