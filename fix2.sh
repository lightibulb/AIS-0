#!/usr/bin/env bash
set -euo pipefail
cd "$(pwd)"
PY="${PYTHON:-python3}"

# Resolve a tool as python-module OR standalone binary (Termux: pkg install ruff)
resolve() { # $1=module $2=binary ; echoes command prefix or empty
  if "$PY" -c "import $1" >/dev/null 2>&1; then echo "$PY -m $1";
  elif command -v "$2" >/dev/null 2>&1; then command -v "$2";
  else echo ""; fi
}
RUFF="$(resolve ruff ruff)"
PYTEST="$(resolve pytest pytest)"
MYPY="$(resolve mypy mypy)"
echo ">> python : $PY"
echo ">> ruff   : ${RUFF:-MISSING}"
echo ">> pytest : ${PYTEST:-MISSING}"
if [[ -z "$RUFF" && "${SKIP_RUFF:-0}" != "1" ]]; then
  echo "ruff not found. Install: pkg install ruff   (or: pip install ruff)"; exit 1; fi
if [[ -z "$PYTEST" ]]; then echo "pytest not found. Install: pip install pytest"; exit 1; fi

# ---- 1. Repair first-pass defects (idempotent, asserts before editing) ----
"$PY" - <<'PYFIX'
import re

def read(p):
    with open(p, encoding="utf-8") as f: return f.read()
def write(p, s):
    with open(p, "w", encoding="utf-8") as f: f.write(s)

# (a) diagnostics.py: fix mis-indented ar1_phi guard inserted by pass 1
p = "ais0/hierarchical/diagnostics.py"; lines = read(p).split("\n")
idx = [i for i, l in enumerate(lines) if "abs(float(ar1_phi)) >= 1.0" in l]
assert len(idx) == 1, "phi-guard anchor not found/unique"
i = idx[0]
ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
assert lines[i+1].lstrip().startswith("raise ValueError"), "unexpected guard body"
assert lines[i+2].strip() == "if ar1_phi is not None:", "unexpected guard tail"
lines[i+1] = ind + "    " + lines[i+1].lstrip()   # body of the >=1.0 if
lines[i+2] = ind + lines[i+2].lstrip()            # sibling if at same level
write(p, "\n".join(lines))

# (b) model.py: enforce phi+diagonal-R at CONSTRUCTION (test expects raise there)
p = "ais0/hierarchical/model.py"; t = read(p)
if "_R = _as_cov_matrix(self.residual_cov" not in t:
    anchor = "        self._validate_ar1()\n"
    assert t.count(anchor) == 1
    block = anchor + (
        "        if (self.ar1_phi is not None and self.residual_cov is not None\n"
        "                and self.covariance_structure == \"full\"):\n"
        "            _R = _as_cov_matrix(self.residual_cov, self.feature_dim, \"residual_cov\")\n"
        "            if _offdiag_significant(_R):\n"
        "                raise ValueError(\n"
        "                    \"ar1_phi requires a diagonal residual_cov; use ar1_A = phi*I\"\n"
        "                )\n")
    t = t.replace(anchor, block)
    write(p, t)

# (c) variance.py: avoid any unused-tuple-target lint ambiguity in mom branch
p = "ais0/hierarchical/variance.py"; t = read(p)
t = t.replace("ll, ld = self._ll(stats, mu_cur, B_cur, W_cur, R_cur, reml=False)",
              "ll, _ld = self._ll(stats, mu_cur, B_cur, W_cur, R_cur, reml=False)")
write(p, t)

# (d) hygiene gate: CI uploads dist/evidence/*.json, so match basenames
p = "tests/test_repo_hygiene.py"; t = read(p)
new_fn = '''def test_ci_covers_every_phase():
    ci = _read(os.path.join(".github", "workflows", "ci.yml"))
    for token in ("tests/test_generator.py", "tests/run_p12_tests.py",
                  "tests/run_p13_tests.py", "tests/run_p14_tests.py",
                  "examples/demo_p12.py", "examples/demo_p13.py", "examples/demo_p14.py",
                  "ais0.temporal", "ais0.hierarchical",
                  "p12_summary.json", "p13_summary.json", "p14_summary.json",
                  "--strict"):
        assert token in ci, "CI does not reference {}".format(token)
    for fn in sorted(os.listdir(os.path.join(ROOT, "tests"))):
        if fn.startswith("run_p") and fn.endswith("_tests.py"):
            assert "tests/" + fn in ci, "CI missing runner {}".format(fn)
    for fn in sorted(os.listdir(os.path.join(ROOT, "examples"))):
        if fn.startswith("demo_p") and fn.endswith(".py"):
            assert "examples/" + fn in ci, "CI missing demo {}".format(fn)
'''
t = re.sub(r"^def test_ci_covers_every_phase\(.*?(?=^def |^class |\Z)",
           new_fn + "\n\n", t, count=1, flags=re.M | re.S)
write(p, t)
print("pass-2 repairs applied")
PYFIX

# Retire pass-1 script so it cannot be re-applied (appends were not idempotent)
[[ -f g.sh ]] && mv g.sh g.sh.applied && echo ">> g.sh retired -> g.sh.applied"

# ---- 2. Manifest must be current BEFORE pytest (hygiene gate checks it) ----
"$PY" tools/make_snapshot.py --manifest MANIFEST.sha256

echo ">> compileall (fast syntax gate)"
"$PY" -m compileall -q ais0 tests tools examples

if [[ -n "$RUFF" ]]; then echo ">> ruff"; $RUFF check .; else echo ">> ruff SKIPPED (SKIP_RUFF=1)"; fi
[[ -n "$MYPY" ]] && { echo ">> mypy (advisory)"; $MYPY ais0 || true; }

echo ">> pytest"; $PYTEST tests -q

echo ">> self-contained runners"
"$PY" tests/test_generator.py
"$PY" tests/run_p12_tests.py
"$PY" tests/run_p13_tests.py
"$PY" tests/run_p14_tests.py

echo ">> -O guards (must fail)"
for t in tests/test_generator.py tests/run_p12_tests.py tests/run_p13_tests.py tests/run_p14_tests.py; do
  if "$PY" -O "$t" >/dev/null 2>&1; then echo "FAIL: -O guard missing for $t"; exit 1; fi
done
if "$PY" -O -m pytest tests -q >/dev/null 2>&1; then echo "FAIL: -O guard missing for pytest"; exit 1; fi

echo ">> regenerate committed evidence"
"$PY" examples/demo.py     --outdir artifacts
"$PY" examples/demo_p12.py --outdir artifacts
"$PY" examples/demo_p13.py --outdir artifacts
"$PY" examples/demo_p14.py --outdir artifacts

echo ">> final manifest + strict verify"
"$PY" tools/make_snapshot.py --manifest MANIFEST.sha256
"$PY" tools/verify_snapshot.py --manifest MANIFEST.sha256 --strict

if "$PY" -c "import build" >/dev/null 2>&1; then
  echo ">> wheel smoke"
  "$PY" -m build --wheel
  "$PY" -m pip install --force-reinstall --no-deps dist/*.whl
  (cd /tmp && "$PY" -c "import ais0.observation, ais0.temporal, ais0.hierarchical; print('wheel OK')")
else
  echo ">> wheel smoke skipped ('build' not installed)"
fi

echo; echo "ALL GATES PASSED. Commit everything incl. MANIFEST.sha256:"
echo "  git add -A && git commit -m 'P1.4 audit remediation (v1.4.0)'"
