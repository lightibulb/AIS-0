"""Repository hygiene gate.

Phase coverage is DERIVED from the committed evidence, so a new phase can never
again slip past this gate (the P1.4-P1.8 audits all found the same
hand-maintained-list lag, now closed at the root via SUBPACKAGE + _phases()).

M1/M2  version <-> changelog consistency
M3/M4  every phase README + README table row present and not stale
M6/M8  CI runs every phase runner, demo, -O guard and wheel import
N1     requirements-dev.txt agrees with the pyproject dev extra
N3     no `import a, b` statements (ruff E401) anywhere in the repo
E2/E4  committed evidence is clean JSON stamped with the CURRENT version
--     every shipped .py file compiles; committed MANIFEST is current
"""
import ast
import importlib
import json
import math
import os
import re

import ais0

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCE_DIRS = ("ais0", "tests", "examples", "tools")
SKIP_DIRS = {"__pycache__", ".venv", "venv", ".tmp", ".git", "dist", "build",
             ".pytest_cache", ".hypothesis", ".mypy_cache", ".ruff_cache"}
SUBPACKAGE = {2: "observation", 3: "temporal", 4: "hierarchical",
              5: "adaptation", 6: "missingness", 7: "changepoint", 8: "events"}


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


def _evidence_names():
    adir = os.path.join(ROOT, "artifacts")
    return sorted(n for n in os.listdir(adir)
                  if re.fullmatch(r"p1\d+_summary\.json", n))


def _phases():
    return sorted(int(re.fullmatch(r"p1(\d+)_summary\.json", n).group(1))
                  for n in _evidence_names())


def test_version_matches_changelog():
    assert "## {}".format(ais0.__version__) in _read("CHANGELOG.md"), \
        "CHANGELOG has no entry for the current version"


def test_phase_docs_present_and_current():
    readme = _read("README.md")
    phases = _phases()
    assert phases, "no committed evidence found"
    for n in phases:
        assert n in SUBPACKAGE, "phase P1.%d has no subpackage mapping; extend SUBPACKAGE" % n
        assert os.path.isfile(os.path.join(ROOT, "P1%d_README.md" % n)), n
        assert "P1.%d" % n in readme, "README missing phase P1.%d" % n
        assert "| P1.%d |" % n in readme, "README table missing row P1.%d" % n
        sub = SUBPACKAGE[n]
        assert "ais0/%s" % sub in readme, sub
        assert "demo_p1%d.py" % n in readme, n
    assert "P1.3 and later: AR(1)" not in readme
    assert "P1.4 and later: speaker baselines" not in readme
    assert "P1.5 and later: adaptation" not in readme
    assert "P1.6 and later: missingness" not in readme
    assert "P1.7 and later: change-point" not in readme
    assert "P1.8 and later: event persistence" not in readme


def test_readme_architecture_block_is_not_stale():
    assert "<!-- pyvisualizer:start -->" not in _read("README.md"), \
        "stale auto-generated architecture block; use the maintained phase map"


def test_p12_readme_does_not_defer_implemented_ar1():
    assert "AR(1)/correlated noise (P1.3)" not in _read("P12_README.md")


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
    for token in ("tests/test_generator.py", "--strict", "3.15-dev"):
        assert token in ci, token
    for n in _phases():
        assert n in SUBPACKAGE, "phase P1.%d has no subpackage mapping; extend SUBPACKAGE" % n
        assert "p1%d_summary.json" % n in ci, n
        assert "ais0.%s" % SUBPACKAGE[n] in ci, n
        assert "tests/run_p1%d_tests.py" % n in ci, n
        assert "examples/demo_p1%d.py" % n in ci, n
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
    for n in _phases():
        assert n in SUBPACKAGE, "phase P1.%d has no subpackage mapping; extend SUBPACKAGE" % n
        assert importlib.import_module("ais0.%s" % SUBPACKAGE[n]) is not None
    import ais0.changepoint
    import ais0.events
    import ais0.hierarchical
    import ais0.missingness
    import ais0.observation
    import ais0.temporal
    assert hasattr(ais0.temporal, "ScalarAR1")
    assert hasattr(ais0.observation, "GaussianObservation")
    assert hasattr(ais0.hierarchical, "SpeakerBaselineEstimator")
    assert hasattr(ais0.missingness, "marginal_gaussian_loglikelihood")
    assert hasattr(ais0.changepoint, "run_cusum_mean_shift")
    assert hasattr(ais0.events, "EventSegmenter")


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

        assert parse(os.path.join(ROOT, "MANIFEST.sha256")) == parse(manifest), \
            "committed MANIFEST.sha256 is stale; regenerate it"


def test_committed_evidence_is_wellformed_and_version_aligned():
    adir = os.path.join(ROOT, "artifacts")
    names = _evidence_names()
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
