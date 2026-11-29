"""AIS-0 P1.1 demonstration: every scenario, invariant checks, diagnostic plots."""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from ais0 import (
    ChannelSpec,
    DriftSpec,
    EventSpec,
    ExperimentConfig,
    MissingSpec,
    StepSpec,
    SyntheticGenerator,
)
from ais0.visualize import plot_dataset


def summarize(name, ds):
    ds.validate()
    gt, mask = ds.ground_truth, ds.valid_mask
    T, d = ds.observations.shape
    if not np.array_equal(np.isnan(ds.observations), ~mask):
        raise RuntimeError("{}: NaN pattern does not match valid_mask".format(name))
    if not np.allclose(ds.observations[mask], gt.y_pre_mask[mask]):
        raise RuntimeError("{}: observations disagree with ground truth".format(name))
    records = gt.all_records()
    realized = sum(1 for r in records if r["realized"])
    print("--- {} ---".format(name))
    print("  T={} d={}".format(T, d))
    print("  records: total={} realized={} unrealized={}".format(
        len(records), realized, len(records) - realized))
    print("  missing cells: {} / {}".format(int(np.sum(~mask)), T * d))
    print("  config_hash: {}".format(ds.metadata["config_hash"][:16]))
    print("  masking + invariants: OK")


def main():
    ap = argparse.ArgumentParser(description="AIS-0 P1.1 demo")
    ap.add_argument("--outdir", default="dist/evidence", help="bare runs must not modify committed artifacts/")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    G = SyntheticGenerator
    common = dict(duration=200, feature_dim=2, seed=args.seed,
                  identity_value=[1.0, -0.5], baseline_value=[2.0, 0.5], noise_sigma=0.1)

    summarize("stable", G.generate_stable(**common))
    summarize("step", G.generate_step(t_step=80, magnitude=[1.5, -0.8], t_restore=150, **common))
    summarize("drift (running)", G.generate_drift(t_onset=50, rate=[0.02, -0.01], **common))
    summarize("drift (frozen at 120)", G.generate_drift(t_onset=50, rate=[0.02, -0.01],
                                                        t_stop=120, **common))
    summarize("temporary events (overlapping)", G.generate_temporary_event(
        events=[EventSpec(30, 60, [1.2, 0.0]), EventSpec(50, 90, [0.0, -0.9])], **common))
    summarize("event shapes (rect/ramp/triangle, n=1 and n=2)", G.generate_temporary_event(
        events=[EventSpec(20, 21, [1.0, 0.0], shape="ramp"),
                EventSpec(40, 42, [0.0, 1.0], shape="triangle"),
                EventSpec(70, 110, [0.8, 0.8], shape="triangle"),
                EventSpec(130, 170, [0.0, 1.0], shape="ramp")], **common))
    summarize("channel changes (multiple, one persistent)", G.generate_channel_change(
        channel_changes=[ChannelSpec(60, [0.8, 0.8], t_restore=110),
                         ChannelSpec(140, [-0.4, 0.4])], **common))
    summarize("missingness (interval + sample + elements)", G.generate_missingness(
        missing=MissingSpec(intervals=[(40, 70)], samples=[150],
                            elements=[(120, 0), (121, 0), (122, 0)]), **common))

    ds_comb = G.generate(ExperimentConfig(
        duration=200, feature_dim=2, seed=args.seed, noise_sigma=0.1,
        identity_value=[1.0, -0.5], baseline_value=[2.0, 0.5],
        step=StepSpec(60, [0.7, 0.0], t_restore=140),
        drift=DriftSpec(40, [0.01, -0.005], t_stop=160),
        events=[EventSpec(30, 50, [0.5, 0.3], shape="triangle"),
                EventSpec(120, 160, [0.0, -0.7], shape="ramp")],
        channel_changes=[ChannelSpec(90, [0.4, 0.4])],
        missing=MissingSpec(intervals=[(70, 85)], elements=[(180, 1)])))
    summarize("combined", ds_comb)

    if not args.no_plot:
        os.makedirs(args.outdir, exist_ok=True)
        plot_dataset(ds_comb, save_path=os.path.join(args.outdir, "combined_plot.png"), show=False)
    print("demo complete")


if __name__ == "__main__":
    main()
