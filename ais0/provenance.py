"""Deterministic config fingerprint + environment versions (M5).

NumPy does not guarantee Generator stream stability across releases, so an
archived dataset is reproducible only together with the recorded versions.
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import fields, is_dataclass
from typing import Any, Dict

import numpy as np

from ._version import __version__


def _canonical(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _canonical(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    raise TypeError("cannot canonicalise {}".format(type(obj).__name__))


def config_dict(cfg: Any) -> Dict[str, Any]:
    return _canonical(cfg)


def config_fingerprint(cfg: Any) -> str:
    payload = json.dumps(_canonical(cfg), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def version_info() -> Dict[str, str]:
    return {"ais0": __version__, "numpy": np.__version__, "python": platform.python_version()}
