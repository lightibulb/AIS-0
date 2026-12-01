"""Self-contained runner for all P1.7 tests (auto-discovers test_changepoint_*.py)."""
import importlib
import os
import sys

if not __debug__:
    print("ERROR: assertions are disabled (python -O); refusing to run.")
    sys.exit(2)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
MODULES = sorted(os.path.splitext(f)[0] for f in os.listdir(HERE)
                 if f.startswith("test_changepoint_") and f.endswith(".py"))


def main() -> int:
    failures = total = 0
    for name in MODULES:
        mod = importlib.import_module(name)
        for attr in sorted(dir(mod)):
            if not attr.startswith("test_"):
                continue
            fn = getattr(mod, attr)
            if not callable(fn):
                continue
            total += 1
            try:
                fn()
                print(f"PASS  {name}.{attr}")
            except Exception as exc:
                print(f"FAIL  {name}.{attr}: {exc}")
                failures += 1
    if failures:
        print(f"{failures} of {total} test(s) failed.")
        return 1
    print(f"All {total} P1.7 tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
