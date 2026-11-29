"""Self-contained runner for all P1.3 tests (auto-discovers test_temporal_*.py)."""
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
                 if f.startswith("test_temporal_") and f.endswith(".py"))


def main():
    failures = total = 0
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception as exc:
            print("ERROR importing {}: {}".format(name, exc))
            failures += 1
            continue
        for attr in sorted(dir(mod)):
            if not attr.startswith("test_"):
                continue
            fn = getattr(mod, attr)
            if not callable(fn):
                continue
            total += 1
            try:
                fn()
                print("PASS  {}.{}".format(name, attr))
            except Exception as exc:
                print("FAIL  {}.{}: {}".format(name, attr, exc))
                failures += 1
    if failures:
        print("{} of {} test(s) failed.".format(failures, total))
        return 1
    print("All {} tests passed.".format(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
