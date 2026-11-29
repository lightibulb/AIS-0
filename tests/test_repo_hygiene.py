"""Repository hygiene gate.

Every finding below previously escaped to a late pipeline step (or to CI lint)
instead of failing pytest. These checks make that impossible:

  M1/M2  version <-> changelog consistency
  M3/M4  README / P13_README present and not stale
  M6/M8  CI runs the P1.3 runner, demo, -O guard, and wheel import
  N1     requirements-dev.txt agrees with the pyproject dev extra
  N3     no `import a, b` statements (ruff E401) anywhere in the repo
  --     every shipped .py file compiles
"""
import ast
import os
import re

import ais0

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCE_DIRS = ("ais0", "tests", "examples", "tools")
SKIP_DIRS = {"__pycache__", ".venv", "venv", ".tmp", ".git", "dist", "build",
             ".pytest_cache", ".hypothesis", ".mypy_cache", ".ruff_cache"}


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def _py_files():
    out = []
    for top in SOURCE_DIRS:
        base = os.path.join(ROOT, top)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames
                           if d not in SKIP_DIRS and not d.endswith(".egg-info")]
            for name in sorted(filenames):
                if name.endswith(".py"):
                    out.append(os.path.join(dirpath, name))
    return out


def test_version_matches_changelog():
    assert "## {}".format(ais0.__version__) in _read("CHANGELOG.md"), \
        "CHANGELOG has no entry for the current version"


def test_phase_docs_present_and_current():
    for doc in ("P12_README.md", "P13_README.md", "P14_README.md", "P15_README.md"):
        assert os.path.isfile(os.path.join(ROOT, doc))
    readme = _read("README.md")
    assert "P1.3" in readme and "P1.4" in readme and "P1.5" in readme
    assert "ais0/temporal" in readme and "ais0/hierarchical" in readme and "ais0/adaptation" in readme
    assert "P1.3 and later: AR(1)" not in readme
    assert "P1.4 and later: speaker baselines" not in readme
    assert "P1.5 and later: adaptation" not in readme, "adaptation is implemented, not deferred"
    assert "demo_p15.py" in readme
    text = _read("P12_README.md")
    assert "AR(1)/correlated noise (P1.3)" not in text


def test_dev_dependency_lists_agree():
    inner = re.search(r"^dev\s*=\s*\[(.*?)\]", _read("pyproject.toml"), re.M | re.S)
    assert inner, "pyproject dev extra not found"
    def name_of(spec):
        return re.split(r"[<>=!~\[;]", spec)[0].strip().lower()
    extra = {name_of(s) for s in re.findall(r'"([^"]+)"', inner.group(1))}
    listed = set()
    for line in _read("requirements-dev.txt").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        listed.add(name_of(line))
    missing = extra - listed
    assert not missing, "requirements-dev.txt is missing: {}".format(sorted(missing))


def test_ci_covers_every_phase():
    ci = _read(os.path.join(".github", "workflows", "ci.yml"))
    for token in ("tests/test_generator.py", "tests/run_p12_tests.py",
                  "tests/run_p13_tests.py", "tests/run_p14_tests.py",
                  "examples/demo_p12.py", "examples/demo_p13.py", "examples/demo_p14.py",
                  "ais0.temporal", "ais0.hierarchical",
                  "p12_summary.json", "p13_summary.json", "p14_summary.json", "p15_summary.json", "ais0.adaptation", "3.15-dev", "--strict"):
        assert token in ci, "CI does not reference {}".format(token)
    for fn in sorted(os.listdir(os.path.join(ROOT, "tests"))):
        if fn.startswith("run_p") and fn.endswith("_tests.py"):
            assert "tests/" + fn in ci
    for fn in sorted(os.listdir(os.path.join(ROOT, "examples"))):
        if fn.startswith("demo_p") and fn.endswith(".py"):
            assert "examples/" + fn in ci


def test_every_source_file_compiles():
    bad = []
    for path in _py_files():
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        try:
            compile(src, path, "exec")
        except SyntaxError as exc:
            bad.append("{}: {}".format(os.path.relpath(path, ROOT), exc))
    assert not bad, "syntax errors:\n" + "\n".join(bad)


def test_no_multiple_imports_on_one_line():
    """ruff E401. Detected via AST so the gate needs no lint dependency."""
    offenders = []
    for path in _py_files():
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and len(node.names) > 1:
                offenders.append("{}:{} import {}".format(
                    os.path.relpath(path, ROOT), node.lineno,
                    ", ".join(a.name for a in node.names)))
    assert not offenders, "split these imports (E401):\n" + "\n".join(offenders)


def test_subpackages_importable():
    import ais0.observation
    import ais0.temporal
    import ais0.hierarchical
    import ais0.adaptation
    assert hasattr(ais0.temporal, "ScalarAR1")
    assert hasattr(ais0.observation, "GaussianObservation")
    assert hasattr(ais0.hierarchical, "SpeakerBaselineEstimator")
    assert hasattr(ais0.adaptation, "KalmanBaselineTracker")

def test_pyproject_ships_all_subpackages():
    text = _read("pyproject.toml")
    assert 'include = ["ais0*"]' in text or "ais0.temporal" in text


def test_committed_manifest_is_current():
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        manifest = os.path.join(td, "M.sha256")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_snapshot.py"),
                            "--root", ROOT, "--manifest", manifest],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        def parse(path):
            out = {}
            with open(path, encoding="utf-8") as fh:
                for ln in fh:
                    ln = ln.rstrip("\n")
                    if ln:
                        h, rel = ln.split("  ", 1)
                        out[rel] = h
            return out
        committed = parse(os.path.join(ROOT, "MANIFEST.sha256"))
        fresh = parse(manifest)
        assert committed == fresh, "committed MANIFEST.sha256 is stale; regenerate it"
