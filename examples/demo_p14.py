"""AIS-0 P1.4 demonstration: 12 controlled experiments + synthetic diagnostics."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ais0.hierarchical import plot_p14_diagnostics, run_p14_experiments
from ais0.provenance import version_info


def main() -> None:
    ap = argparse.ArgumentParser(description="AIS-0 P1.4 hierarchical speaker baseline demo")
    ap.add_argument("--outdir", default="dist/evidence", help="bare runs must not modify committed artifacts/")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    results = run_p14_experiments(seed=args.seed)
    payload = {
        "_provenance": {
            "phase": "P1.4",
            "is_synthetic": True,
            "seed": int(args.seed),
            "versions": version_info(),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "experiments": results,
    }

    os.makedirs(args.outdir, exist_ok=True)
    summary_path = os.path.join(args.outdir, "p14_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print(f"saved P1.4 summary -> {summary_path}")

    if not args.no_plot:
        plot_p14_diagnostics(
            save_path=os.path.join(args.outdir, "p14_diagnostics.png"),
            show=False,
            seed=args.seed,
            experiments=results,
        )


if __name__ == "__main__":
    main()
