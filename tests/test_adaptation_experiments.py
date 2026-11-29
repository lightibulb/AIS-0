"""End-to-end: all 14 experiments + demo smoke test (subprocess, temp outdir)."""
import json
import os
import subprocess
import sys
import tempfile

from ais0.adaptation import run_p15_experiments

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_all_fourteen_p15_experiments():
    res = run_p15_experiments(seed=20261129)
    keys = [k for k in res if k.startswith("exp")]
    assert len(keys) == 14
    assert res["exp1_stable_baseline"]["ema_rmse"] < 0.15
    assert res["exp1_stable_baseline"]["kalman_final_cov"] <= 0.25
    e2 = res["exp2_gradual_drift"]
    assert e2["ema_fast_rmse"] < e2["ema_slow_rmse"]
    assert e2["ou_short_rmse"] > e2["kalman_rw_rmse"]
    assert e2["ou_short_rmse"] > e2["ou_long_rmse"]
    e3 = res["exp3_sudden_persistent_shift"]
    assert e3["delay_fast"] < e3["delay_slow"]
    assert e3["final_err_fast"] < 0.3   # ~4.6 sd of the EMA(T=30) noise sd 0.065
    e4 = res["exp4_temporary_event_contamination"]
    assert e4["residual_gated"]["max_displacement"] < e4["ungated"]["max_displacement"]
    assert e4["ungated_recovery_time"] is not None
    assert res["exp5_repeated_events"]["gated_gap_mae"] < res["exp5_repeated_events"]["ungated_gap_mae"]
    e6 = res["exp6_anchor_vs_fast"]
    assert e6["event_anchor_displacement"] < e6["event_fast_displacement"]
    assert e6["shift_fast_delay"] < e6["shift_anchor_delay"]
    e7 = res["exp7_robust_adaptation"]
    assert e7["robust_contamination"] < e7["plain_contamination"]
    assert e7["robust_persistent_final_err"] < 0.3
    e8 = res["exp8_oracle_vs_estimated_gating"]
    assert e8["oracle_upper_bound"]["max_displacement"] < e8["ungated"]["max_displacement"]
    assert e8["estimated_gating"]["max_displacement"] < e8["ungated"]["max_displacement"]
    e9 = res["exp9_correlated_observations"]
    assert e9["aware_mse_phi08"] < e9["naive_mse_phi08"]
    assert e9["block_n_eff_equiv"] < e9["block_n"]
    e10 = res["exp10_missing_and_unreliable"]
    assert e10["cov_at_gap_end"] > e10["cov_before_gap"]
    assert e10["max_mean_jump_during_gap"] == 0.0
    assert e10["rmse_high_variance"] > e10["rmse_low_variance"]
    assert e10["uncertainty_gated_hv_mse"] < e10["ungated_hv_mse"]
    e11 = res["exp11_channel_confounding"]
    assert e11["observations_identical_channel_vs_behaviour"] is True
    assert e11["residual_gate_trajectory_identical"] is True
    assert e11["ungated_channel_absorption"] > 1.5
    assert e11["oracle_channel_err"] < 0.3
    assert e11["residual_gated_early_response"] < e11["ungated_early_response"]
    e12 = res["exp12_delayed_commit"]
    assert e12["persistent_promoted"] is True
    assert e12["short_event_promotions"] == 0
    assert e12["short_event_rejected"] is True
    assert e12["long_event_false_promotion"] is True
    assert e12["anchor_jump_capped"] is True
    e13 = res["exp13_timescale_sensitivity"]
    assert e13["5.0"]["shift_delay"] < e13["320.0"]["shift_delay"]
    assert e13["5.0"]["event_contamination"] > e13["320.0"]["event_contamination"]
    e14 = res["exp14_long_running_stability"]
    assert e14["ema_vs_reference_max_err"] < 1e-12
    assert e14["all_finite"] is True
    assert e14["kalman_P_max"] < 1.0
    assert abs(e14["ou_P_final"] - e14["ou_riccati_fixed_point"]) < 1e-6
    assert e14["cov_asymmetry"] < 1e-12
    assert e14["final_mean_err_ema"] < 0.25


def test_p15_demo_runs_and_records_provenance():
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "examples", "demo_p15.py"),
             "--outdir", td, "--no-plot"],
            capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        path = os.path.join(td, "p15_summary.json")
        assert os.path.isfile(path)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        prov = data["_provenance"]
        assert prov["phase"] == "P1.5" and prov["seed"] == 20261129
        assert "numpy" in prov["versions"]
        assert prov["model_fingerprints"]
        exp = data["experiments"]
        assert exp["exp12_delayed_commit"]["persistent_promoted"] is True
        assert "oracle_upper_bound" in exp["exp8_oracle_vs_estimated_gating"]
