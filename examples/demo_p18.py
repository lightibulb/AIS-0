"""AIS-0 P1.8 demonstration: 30 controlled experiments + synthetic diagnostics."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ais0.events import plot_p18_diagnostics, run_p18_experiments
from ais0.provenance import config_fingerprint, version_info


def main() -> None:
    ap = argparse.ArgumentParser(description="AIS-0 P1.8 event persistence demo")
    ap.add_argument("--outdir", default="dist/evidence",
                    help="bare runs must not modify committed artifacts/")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    results = run_p18_experiments(seed=args.seed)
    payload = {
        "_provenance": {
            "phase": "P1.8",
            "is_synthetic": True,
            "seed": int(args.seed),
            "versions": version_info(),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "model_fingerprints": {
                "detector_parameters": config_fingerprint(
                    {"h_on": 2.5, "h_off": 1.0, "min_confirm_dur": 3.0,
                     "max_gap": 5.0, "uncertain_gap": 6.0, "max_candidate_dur": 60.0}),
            },
        },
        "experiments": results,
    }
    os.makedirs(args.outdir, exist_ok=True)
    summary_path = os.path.join(args.outdir, "p18_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print(f"saved P1.8 summary -> {summary_path}")
    if not args.no_plot:
        plot_p18_diagnostics(
            save_path=os.path.join(args.outdir, "p18_diagnostics.png"),
            show=False, seed=args.seed, experiments=results)


if __name__ == "__main__":
    main()
