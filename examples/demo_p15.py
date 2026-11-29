"""AIS-0 P1.5 demonstration: 14 controlled experiments + synthetic diagnostics."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ais0.adaptation import (
    EMABaselineTracker,
    KalmanBaselineTracker,
    ResidualGate,
    plot_p15_diagnostics,
    run_p15_experiments,
)
from ais0.observation import model_fingerprint
from ais0.provenance import version_info


def main() -> None:
    ap = argparse.ArgumentParser(description="AIS-0 P1.5 baseline adaptation demo")
    ap.add_argument("--outdir", default="dist/evidence", help="bare runs must not modify committed artifacts/")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    results = run_p15_experiments(seed=args.seed)
    payload = {
        "_provenance": {
            "phase": "P1.5",
            "is_synthetic": True,
            "seed": int(args.seed),
            "versions": version_info(),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "model_fingerprints": {
                "ema_T30": model_fingerprint(EMABaselineTracker([1.0], 30.0)),
                "kalman_rw": model_fingerprint(KalmanBaselineTracker(
                    [1.0], [[0.25]], process_cov_rate=[[1e-4]], measurement_cov=[[0.25]])),
                "residual_gate": model_fingerprint(ResidualGate(2.5)),
            },
        },
        "experiments": results,
    }
    os.makedirs(args.outdir, exist_ok=True)
    summary_path = os.path.join(args.outdir, "p15_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print(f"saved P1.5 summary -> {summary_path}")
    if not args.no_plot:
        plot_p15_diagnostics(
            save_path=os.path.join(args.outdir, "p15_diagnostics.png"),
            show=False, seed=args.seed, experiments=results)


if __name__ == "__main__":
    main()
