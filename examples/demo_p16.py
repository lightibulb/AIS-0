"""AIS-0 P1.6 demonstration: 20 controlled experiments + synthetic diagnostics."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from ais0.missingness import plot_p16_diagnostics, run_p16_experiments
from ais0.observation import GaussianObservation, additive_H, model_fingerprint
from ais0.provenance import config_fingerprint, version_info


def main() -> None:
    ap = argparse.ArgumentParser(description="AIS-0 P1.6 missingness & reliability demo")
    ap.add_argument("--outdir", default="dist/evidence",
                    help="bare runs must not modify committed artifacts/")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    results = run_p16_experiments(seed=args.seed)
    payload = {
        "_provenance": {
            "phase": "P1.6",
            "is_synthetic": True,
            "seed": int(args.seed),
            "versions": version_info(),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "model_fingerprints": {
                "marginal_gaussian_d2": model_fingerprint(
                    GaussianObservation(additive_H(2), np.eye(2) * 0.25)),
                "mechanism_parameters": config_fingerprint(
                    {"mcar_rate": 0.3, "mar_threshold": 0.5,
                     "mar_sensitivity": 3.0, "mnar_clip": 2.0}),
            },
        },
        "experiments": results,
    }
    os.makedirs(args.outdir, exist_ok=True)
    summary_path = os.path.join(args.outdir, "p16_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print(f"saved P1.6 summary -> {summary_path}")
    if not args.no_plot:
        plot_p16_diagnostics(
            save_path=os.path.join(args.outdir, "p16_diagnostics.png"),
            show=False, seed=args.seed, experiments=results)


if __name__ == "__main__":
    main()
