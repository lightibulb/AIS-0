"""F00/C6/N4/N8: indentation preserved, manifest round-trips, evidence covered."""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _run(script, *args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools", script), *args],
                          capture_output=True, text=True)


def _names(manifest):
    with open(manifest, encoding="utf-8") as fh:
        return [ln.rstrip("\n").split("  ", 1)[1] for ln in fh if ln.strip()]


def test_manifest_roundtrip(tmp_path):
    manifest = str(tmp_path / "MANIFEST.sha256")
    r = _run("make_snapshot.py", "--root", ROOT, "--manifest", manifest)
    assert r.returncode == 0, r.stderr
    v = _run("verify_snapshot.py", "--root", ROOT, "--manifest", manifest)
    assert v.returncode == 0, v.stdout + v.stderr


def test_manifest_excludes_scratch_and_self(tmp_path):
    manifest = str(tmp_path / "MANIFEST.sha256")
    assert _run("make_snapshot.py", "--root", ROOT, "--manifest", manifest).returncode == 0
    names = _names(manifest)
    assert "MANIFEST.sha256" not in names
    assert "AIS-0.txt" not in names
    assert not any(n.endswith(".sh") for n in names)
    assert not any(os.path.basename(n).startswith(".ais0-") for n in names)
    assert not any(n.startswith(".tmp/") for n in names), "scratch .tmp must be excluded"


def test_evidence_json_is_hashed(tmp_path):
    manifest = str(tmp_path / "MANIFEST.sha256")
    assert _run("make_snapshot.py", "--root", ROOT, "--manifest", manifest).returncode == 0
    names = _names(manifest)
    for rel in ("artifacts/p12_summary.json", "artifacts/p13_summary.json", "artifacts/p14_summary.json", "artifacts/p15_summary.json", "artifacts/p16_summary.json", "artifacts/p17_summary.json", "artifacts/p18_summary.json"):
        if os.path.isfile(os.path.join(ROOT, rel)):
            assert rel in names, "{} must be under integrity coverage".format(rel)


def test_text_snapshot_preserves_indentation(tmp_path):
    manifest = str(tmp_path / "MANIFEST.sha256")
    text = str(tmp_path / "snapshot.txt")
    r = _run("make_snapshot.py", "--root", ROOT, "--manifest", manifest, "--text", text)
    assert r.returncode == 0, r.stderr
    with open(text, encoding="utf-8") as fh:
        content = fh.read()
    assert "SHA256: " in content
    assert "    def generate(" in content


def test_strict_detects_unlisted_files(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    manifest = str(tmp_path / "M.sha256")
    assert _run("make_snapshot.py", "--root", str(root), "--manifest", manifest).returncode == 0
    (root / "b.py").write_text("y = 2\n", encoding="utf-8")
    assert _run("verify_snapshot.py", "--root", str(root), "--manifest", manifest).returncode == 0
    r = _run("verify_snapshot.py", "--root", str(root), "--manifest", manifest, "--strict")
    assert r.returncode == 1 and "UNLISTED" in r.stdout
