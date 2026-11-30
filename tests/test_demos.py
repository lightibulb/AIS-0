"""Smoke-test the P1.1-P1.4 demos end to end (P1.5/P1.6 demo smoke tests
live in test_adaptation_experiments.py / test_missingness_experiments.py).

The demos generate the audit evidence, so a typo in them must fail pytest --
not a late pipeline step. They run as subprocesses into a temp outdir, so the
repository (and therefore the snapshot manifest) is untouched.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _run(script, outdir):
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "examples", script),
         "--outdir", str(outdir)],
        capture_output=True, text=True)


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def test_p11_demo_runs(tmp_path):
    r = _run("demo.py", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "demo complete" in r.stdout


def test_p12_demo_runs_and_records_provenance(tmp_path):
    r = _run("demo_p12.py", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    path = tmp_path / "p12_summary.json"
    assert path.exists()
    data = _load(path)
    prov = data["_provenance"]
    assert prov["seed"] == 20261128
    assert "numpy" in prov["versions"]
    assert prov["model_fingerprints"]
    assert "matched_variance_studentt_drop" in data["exp2_heavy_tail"]
    assert (data["exp6_misspec"]["matched_ll_studentt_true"]
            > data["exp6_misspec"]["matched_ll_gaussian_wrong"])


def test_p13_demo_runs_and_records_provenance(tmp_path):
    r = _run("demo_p13.py", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    path = tmp_path / "p13_summary.json"
    assert path.exists()
    data = _load(path)
    prov = data["_provenance"]
    assert prov["seed"] == 20261128
    assert "numpy" in prov["versions"]
    assert prov["model_fingerprints"], "P1.3 provenance must record model parameters"
    # headline results, pinned
    assert data["exp8_joint_vs_factorized"]["diff"] < 1e-9
    assert data["exp7_recovery_max_err"] <= 1e-12  # BLAS roundoff (~1 ulp), not bit-exact
    assert data["exp11_q_vs_p"]["diff"] > 1.0
    assert data["exp10_wrong_phi"]["ll_true"] > data["exp10_wrong_phi"]["ll_wrong"]
    assert data["exp9_independence_misuse"]["n_eff_true"] < 0.2 * data["exp9_independence_misuse"]["n_eff_naive"]


def test_p14_demo_runs_and_records_provenance(tmp_path):
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "examples", "demo_p14.py"),
         "--outdir", str(tmp_path), "--no-plot"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    path = tmp_path / "p14_summary.json"
    assert path.exists()
    data = _load(path)
    prov = data["_provenance"]
    assert prov["phase"] == "P1.4" and prov["seed"] == 20261128
    assert "numpy" in prov["versions"]
    exp = data["experiments"]
    assert exp["exp8_identifiability_failure"]["status"]["within_session_W"] == "non_identifiable"
    assert exp["exp4_independent_session_accumulation"]["monotone_decrease"] is True
