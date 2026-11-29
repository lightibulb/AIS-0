#!/usr/bin/env bash
set -euo pipefail
cd "$(pwd)"
PY="${PYTHON:-python3}"

"$PY" - <<'PYFIX'
import re

def read(p):
    with open(p, encoding="utf-8") as f: return f.read()
def write(p, s):
    with open(p, "w", encoding="utf-8") as f: f.write(s)

# ---- 1. F841: make exp12's source config actually supply the stale prior ----
p = "ais0/hierarchical/diagnostics.py"; t = read(p)
if "c12_src.normalized_params()" not in t:
    lines = t.split("\n")
    idx = [i for i, l in enumerate(lines)
           if "b12_stale_prior = SpeakerBaselineEstimator.fit_population(" in l]
    assert len(idx) == 1, "exp12 anchor"
    i = idx[0]
    ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    lines.insert(i, ind + "mu_src, B_src, W_src, R_src = c12_src.normalized_params()")
    t = "\n".join(lines)
    old = [l for l in t.split("\n") if 'covariance_source="approximated"' in l]
    assert len(old) == 1, "exp12 prior args"
    ln = old[0]
    ind2 = ln[:len(ln) - len(ln.lstrip())]
    t = t.replace(ln, ind2 + 'mu_src, B_src, W_src, R_src, covariance_source="approximated"')
    write(p, t)

# ---- 2. E702: quote-aware semicolon splitting in the 7 flagged files --------
def split_line(line):
    ind = line[:len(line) - len(line.lstrip())]
    parts, buf, quote = [], [], None
    for ch in line.lstrip():
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch == ";":
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return [ind + s for s in parts if s]

FILES = [
    "examples/demo_p12.py",
    "tests/test_obs_experiments.py",
    "tests/test_obs_gaussian.py",
    "tests/test_obs_hetero.py",
    "tests/test_obs_nonlinear.py",
    "tests/test_obs_p11_integration.py",
    "tests/test_obs_student_t.py",
]
for p in FILES:
    out = []
    for line in read(p).split("\n"):
        pieces = split_line(line) if ";" in line else [line]
        out.extend(pieces if len(pieces) > 1 else [line])
    write(p, "\n".join(out))

# ---- 3. Correct the trace-test expectation (W_tr=1.0, R_tr=2.0 for d=2) -----
p = "tests/test_hierarchical_variance.py"; t = read(p)
t = t.replace("pytest.approx(1.0 / (1.0 + 1.0 / 10.0), rel=1e-9)",
              "pytest.approx(1.0 / (1.0 + 2.0 / 10.0), rel=1e-9)")
write(p, t)
print("pass-3 lint fixes applied")
PYFIX

# Retired script must not sit inside integrity coverage (.applied is not excluded)
if [[ -f g.sh.applied ]]; then
  mv g.sh.applied .ais0-g.sh.applied
  echo ">> g.sh.applied -> .ais0-g.sh.applied (excluded from manifest)"
fi

# Full gate chain: patches (idempotent) -> manifest -> compileall -> ruff ->
# pytest -> runners -> -O guards -> demos -> manifest -> strict verify -> wheel
exec bash fix2.sh
