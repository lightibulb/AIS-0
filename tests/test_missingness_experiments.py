"""End-to-end: all 20 P1.6 experiments + demo smoke test."""
import json
import os
import subprocess
import sys
import tempfile

import pytest

from ais0.missingness import run_p16_experiments

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_all_twenty_p16_experiments():
    res = run_p16_experiments(seed=20261130, n_reps=8)
    keys = [k for k in res if k.startswith("exp")]
    assert len(keys) == 20

    assert res["exp1_complete_reference"]["mean_rmse"] < 0.08

    e2 = res["exp2_mcar_increasing_missingness"]
    assert abs(e2["bias_marginal"]["0.6"]) < 0.08
    assert abs(e2["bias_zero_impute"]["0.6"] + 0.6) < 0.08

    e3 = res["exp3_mar_quality"]
    assert e3["bias_naive_mean"] > 0.08
    assert abs(e3["bias_oracle_corrected_mean"]) < 0.08
    assert e3["strata_missing_rates_mean"][0] > e3["strata_missing_rates_mean"][2]

    assert res["exp4_mnar_clipping"]["bias_naive_mean"] < -0.2

    e5 = res["exp5_featurewise_missingness"]
    for rate, emp_r, info_r in zip(e5["rates"], e5["emp_missing_rate_mean"],
                                   e5["info_ratio_mean"]):
        assert abs(emp_r - rate) < 0.03
        assert abs(info_r - (1.0 - rate)) < 0.03
    assert e5["info_trace_equals_n_obs"] is True

    e6 = res["exp6_fully_missing_steps"]
    assert e6["n_updates_during_missing"] == 0
    assert e6["n_empty_rows"] == 1
    assert e6["cov_grew"] is True
    assert e6["mean_unchanged"] == pytest.approx(1.0)

    e7 = res["exp7_consecutive_gaps"]
    for G, Pe in zip(e7["gap_lengths"], e7["P_end"]):
        assert Pe == pytest.approx(e7["P_start"] + 0.01 * G, rel=1e-9)

    assert res["exp8_irregular_intervals"]["max_abs_err"] < 1e-10

    e9 = res["exp9_heteroscedastic"]
    assert e9["gls_mse"] < 0.6 * e9["unweighted_mse"]

    e10 = res["exp10_correlated_features_partial"]
    assert e10["ll_full_minus_diag_mean"] > 100.0
    assert e10["info_partial_trace"] < e10["info_full_trace"]

    e11 = res["exp11_ar1_missing"]
    assert e11["factorised_vs_dense_max_abs"] < 1e-8
    assert e11["ll_factorised_minus_iid_mean"] > 10.0

    e12 = res["exp12_missing_plus_low_quality"]
    assert e12["P_final_combined"] > e12["P_final_perfect"]
    assert e12["info_ratio"] < 1.0
    assert 0.7 <= e12["residual_calibration_ratio"] <= 1.3
    assert e12["mae_combined"] > 0.0 and e12["mae_perfect"] > 0.0

    e13 = res["exp13_zero_imputation"]
    assert e13["zero_impute_mean_err"] > 0.6
    assert e13["correct_mean_err"] < 0.4
    assert e13["zero_impute_mean_err"] > e13["correct_mean_err"] + 0.3

    assert abs(res["exp14_mean_imputation"]["variance_ratio_mean"] - 0.7) < 0.06

    e15 = res["exp15_ignoring_quality_coverage"]
    assert 0.85 <= e15["coverage_correct"] <= 0.95
    assert e15["coverage_wrong"] < e15["coverage_correct"] - 0.08

    e16 = res["exp16_hierarchical_missingness"]
    assert e16["inflation"] > 1.01  # small sample (8 spk); structural claim is >1.0
    assert any(n.startswith("partial_rows_dropped") for n in e16["reml_notes"])

    e17 = res["exp17_adaptation_missingness"]
    assert e17["n_updates_during_gap"] == 0
    assert e17["zerofill_mean_err"] > 0.3
    assert e17["correct_mean_err"] < 0.2
    assert e17["cov_after_gap"] > e17["cov_before_gap"]

    e18 = res["exp18_correlated_as_independent"]
    assert 0.85 <= e18["coverage_eff"] <= 0.95
    assert e18["coverage_iid"] < 0.6

    e19 = res["exp19_recovery_after_gap"]
    assert e19["P_gap_end"] > 50 * e19["P_pre"]
    assert e19["recovery_k"] is not None and 1 <= e19["recovery_k"] <= 15

    e20 = res["exp20_mnar_identifiability"]
    assert e20["naive_bias_mean"] < -0.2
    assert abs(e20["mle_err_mean"]) < 0.1


def test_p16_demo_runs_and_records_provenance():
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "examples", "demo_p16.py"),
             "--outdir", td, "--no-plot"],
            capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        path = os.path.join(td, "p16_summary.json")
        assert os.path.isfile(path)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        prov = data["_provenance"]
        assert prov["phase"] == "P1.6" and prov["seed"] == 20261130
        assert "numpy" in prov["versions"]
        assert prov["model_fingerprints"]
        exp = data["experiments"]
        assert len([k for k in exp if k.startswith("exp")]) == 20
        assert abs(exp["exp20_mnar_identifiability"]["mle_err_mean"]) < 0.1
