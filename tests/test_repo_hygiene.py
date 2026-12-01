"""Repository hygiene gate.

Every check below previously escaped to a late pipeline step (or to CI lint)
instead of failing pytest. These gates make that impossible:

M1/M2  version <-> changelog consistency
M3/M4  phase READMEs present and not stale (P1.2 .. P1.6)
M6/M8  CI runs every phase runner, demo, -O guard and wheel import
N1     requirements-dev.txt agrees with the pyproject dev extra
N3     no `import a, b` statements (ruff E401) anywhere in the repo
E2/E4  committed evidence is clean JSON stamped with the CURRENT version
--     every shipped .py file compiles; committed MANIFEST is current
"""
import ast
import json
import math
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
    for doc in ("P12_README.md", "P13_README.md", "P14_README.md",
                "P15_README.md", "P16_README.md"):
        assert os.path.isfile(os.path.join(ROOT, doc)), doc
    readme = _read("README.md")
    for token in ("P1.3", "P1.4", "P1.5", "P1.6"):
        assert token in readme, token
    for pkg in ("ais0/temporal", "ais0/hierarchical", "ais0/adaptation",
                "ais0/missingness", "ais0/changepoint"):
        assert pkg in readme, pkg
    assert "P1.3 and later: AR(1)" not in readme
    assert "P1.4 and later: speaker baselines" not in readme
    assert "P1.5 and later: adaptation" not in readme
    assert "P1.6 and later: missingness" not in readme
    assert "demo_p15.py" in readme and "demo_p16.py" in readme


def test_p12_readme_does_not_defer_implemented_ar1():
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
    for token in ("tests/test_generator.py", "--strict",
                  "ais0.temporal", "ais0.hierarchical",
                  "ais0.adaptation", "ais0.missingness", "3.15-dev",
                  "p12_summary.json", "p13_summary.json", "p14_summary.json",
                  "p15_summary.json", "p16_summary.json"):
        assert token in ci, "CI does not reference {}".format(token)
    for fn in sorted(os.listdir(os.path.join(ROOT, "tests"))):
        if fn.startswith("run_p") and fn.endswith("_tests.py"):
            assert "tests/" + fn in ci, fn
    for fn in sorted(os.listdir(os.path.join(ROOT, "examples"))):
        if fn.startswith("demo_p") and fn.endswith(".py"):
            assert "examples/" + fn in ci, fn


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
    """ruff E401, detected via AST so the gate needs no lint dependency."""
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
    import ais0.missingness
    assert hasattr(ais0.temporal, "ScalarAR1")
    assert hasattr(ais0.observation, "GaussianObservation")
    assert hasattr(ais0.hierarchical, "SpeakerBaselineEstimator")
    assert hasattr(ais0.adaptation, "KalmanBaselineTracker")
    assert hasattr(ais0.missingness, "marginal_gaussian_loglikelihood")


def test_pyproject_ships_all_subpackages():
    assert 'include = ["ais0*"]' in _read("pyproject.toml")


def test_committed_manifest_is_current():
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        manifest = os.path.join(td, "M.sha256")
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "tools", "make_snapshot.py"),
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


def test_committed_evidence_is_wellformed_and_version_aligned():
    """E2/E4: hashes alone cannot detect stale or corrupted evidence content."""
    adir = os.path.join(ROOT, "artifacts")
    names = sorted(n for n in os.listdir(adir)
                   if n.startswith("p1") and n.endswith("_summary.json"))
    assert names, "no committed evidence found"

    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert isinstance(k, str) and k == k.strip(), \
                    "whitespace-padded key at {}: {!r}".format(path, k)
                walk(v, path + "/" + k)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, "{}[{}]".format(path, i))
        elif isinstance(obj, str):
            assert obj == obj.strip(), \
                "whitespace-padded string at {}: {!r}".format(path, obj)
        elif isinstance(obj, float):
            assert math.isfinite(obj), "non-finite float at {}".format(path)

    for name in names:
        with open(os.path.join(adir, name), encoding="utf-8") as fh:
            data = json.load(fh)
        json.dumps(data, allow_nan=False)
        walk(data, name)
        prov = data.get("_provenance")
        assert isinstance(prov, dict), "{}: missing _provenance".format(name)
        versions = prov.get("versions")
        assert isinstance(versions, dict), "{}: missing versions".format(name)
        assert versions.get("ais0") == ais0.__version__, (
            "{} records ais0={!r} but package is {!r}; regenerate evidence".format(
                name, versions.get("ais0"), ais0.__version__))
