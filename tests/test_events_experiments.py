"""End-to-end: all 30 experiments + demo smoke test."""
import json
import os
import subprocess
import sys
import tempfile

from ais0.events import run_p18_experiments

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_all_thirty_p18_experiments():
    res = run_p18_experiments(seed=20261201, n_reps=8)
    keys = [k for k in res if k.startswith("exp")]
    assert len(keys) == 30
    assert res["exp1_stable_null"]["false_confirmed_per_seq"] <= 0.25
    assert res["exp2_abrupt_event"]["recall"] >= 0.8
    assert res["exp2_abrupt_event"]["mae_onset"] <= 3.0
    assert res["exp2_abrupt_event"]["mae_offset"] <= 8.0  # F4: was ~28
    e5 = res["exp5_short_transient"]
    assert e5["recall_dur2"] < e5["recall_dur8"]
    assert res["exp6_long_event"]["recall"] >= 0.8
    assert res["exp7_brief_dips"]["mean_fragmentation"] <= 1.2
    assert res["exp9_long_gap_two_events"]["recall"] >= 0.7
    assert res["exp8_short_gap_two_events"]["merge"] > res["exp9_long_gap_two_events"]["merge"]
    assert res["exp10_closely_spaced"]["recall"] >= 0.6
    assert res["exp11_overlapping"]["n_pred"] < res["exp11_overlapping"]["n_true"]
    assert res["exp12_missing_observations"]["recall"] >= 0.7
    e14 = res["exp14_ar1_noise"]
    assert e14["recall"] >= 0.7                      # level arm detects
    assert e14["innovation_recall"] < e14["recall"]  # (1-phi) attenuation
    assert res["exp17_prolonged_gap"]["frac_uncertain"] >= 0.5
    assert res["exp19_brief_false_change"]["confirmed_per_seq"] <= 0.25
    assert res["exp20_gradual_drift"]["confirmed_per_seq"] <= 0.25
    assert res["exp21_channel_shift"]["censored_event_frac"] >= 0.5
    e22 = res["exp22_baseline_contamination"]
    assert e22["gating"] == "online_state"
    assert e22["event_gated_final_bias"] < e22["free_adapt_final_bias"]
    e26 = res["exp26_online_vs_retrospective"]
    assert e26["smooth_mean_onset_err"] <= e26["online_mean_onset_err"] + 1e-9
    e28 = res["exp28_gap_bridging_sensitivity"]
    assert e28["max_gap=20.0"]["merge"] > e28["max_gap=1.0"]["merge"]  # F2: strict
    assert e28["max_gap=1.0"]["merge"] <= 0.25
    assert e28["max_gap=1.0"]["f1"] >= e28["max_gap=20.0"]["f1"]
    assert res["exp30_heavy_tail_null"]["confirmed_per_seq"] >= \
        res["exp1_stable_null"]["false_confirmed_per_seq"]


def test_p18_demo_runs_and_records_provenance():
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "examples", "demo_p18.py"),
             "--outdir", td, "--no-plot"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        path = os.path.join(td, "p18_summary.json")
        assert os.path.isfile(path)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        prov = data["_provenance"]
        assert prov["phase"] == "P1.8" and prov["seed"] == 20261201
        assert len([k for k in data["experiments"] if k.startswith("exp")]) == 30
