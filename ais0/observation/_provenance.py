"""Model-parameter fingerprints for P1.2 experiment provenance (C4)."""
import hashlib
import json


def model_fingerprint(model):
    payload = json.dumps(model.describe(), sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
