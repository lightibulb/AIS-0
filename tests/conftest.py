"""Pytest bootstrap: importable without installation; -O refused (H5)."""
import os
import sys

if not __debug__:
    raise RuntimeError(
        "AIS-0 tests must not run under 'python -O': stripped asserts would make "
        "every test pass vacuously. Re-run without -O.")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
