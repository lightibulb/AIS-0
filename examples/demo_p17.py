"""AIS-0 P1.7 demonstration: 24 controlled experiments + synthetic diagnostics."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from ais0.changepoint import plot_p17_diagnostics, run_p17_experiments
from ais0.observation import GaussianObservation, additive_H, model_fingerprint
from ais0.provenance import config_fingerprint, version_info


def main() -> None:
    ap = argparse.ArgumentParser(description="AIS-0 P1.7 change-point detection demo")
    ap.add_argument("--outdir", default="dist/evidence",
                    help="bare runs must not modify committed artifacts/")
    ap.add_argument("--seed", type=int, default=20261131)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    results = run_p17_experiments(seed=args.seed)
    payload = {
        "_provenance": {
            "phase": "P1.7", "is_synthetic": True, "seed": int(args.seed),
            "versions": version_info(),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "model_fingerprints": {
                "gaussian_null": model_fingerprint(
                    GaussianObservation(additive_H(1), np.eye(1))),
                "detector_parameters": config_fingerprint(
                    {"delta_ref": 1.0, "target_fa": 0.05, "two_sided": True}),
            },
        },
        "experiments": results,
    }
    os.makedirs(args.outdir, exist_ok=True)
    summary_path = os.path.join(args.outdir, "p17_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print(f"saved P1.7 summary -> {summary_path}")
    if not args.no_plot:
        plot_p17_diagnostics(save_path=os.path.join(args.outdir, "p17_diagnostics.png"),
                             show=False, seed=args.seed, experiments=results)


if __name__ == "__main__":
    main()
