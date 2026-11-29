"""Core P1.1 tests. Run: python3 tests/test_generator.py  or  pytest tests/

Auto-discovering runner (no hand-maintained list) that refuses disabled asserts.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from ais0.config import (
    ChannelSpec,
    DriftSpec,
    EventSpec,
    ExperimentConfig,
    MissingSpec,
    StepSpec,
)
from ais0.generator import SyntheticGenerator


def test_determinism():
    cfg = ExperimentConfig(
        duration=30, feature_dim=2, seed=42, noise_sigma=0.5,
        events=[EventSpec(t_on=5, t_off=10, amplitude=[1.0, -1.0])],
        channel_changes=[ChannelSpec(t_change=15, offset=[0.3, 0.3])],
        missing=MissingSpec(intervals=[(20, 25)]))
    a = SyntheticGenerator.generate(cfg)
    b = SyntheticGenerator.generate(cfg)
    assert np.array_equal(a.observations, b.observations, equal_nan=True)
    assert np.array_equal(a.ground_truth.epsilon, b.ground_truth.epsilon)
    assert np.array_equal(a.valid_mask, b.valid_mask)


def test_seed_independence():
    a = SyntheticGenerator.generate(ExperimentConfig(duration=50, feature_dim=2, seed=1, noise_sigma=1.0))
    b = SyntheticGenerator.generate(ExperimentConfig(duration=50, feature_dim=2, seed=2, noise_sigma=1.0))
    assert not np.allclose(a.ground_truth.epsilon, b.ground_truth.epsilon)


def test_stable_baseline():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=20, feature_dim=2, seed=0, noise_sigma=0.0,
        identity_value=[1.0, 2.0], baseline_value=[3.0, 4.0]))
    assert np.allclose(ds.observations[:, 0], 4.0)
    assert np.allclose(ds.observations[:, 1], 6.0)
    assert np.all(ds.valid_mask)


def test_step_accuracy():
    b = SyntheticGenerator.generate(ExperimentConfig(
        duration=30, feature_dim=2, seed=0, noise_sigma=0.0,
        step=StepSpec(t_step=10, magnitude=[3.0, -2.0]))).ground_truth.b
    assert np.allclose(b[:10], 0.0)
    assert np.allclose(b[10:, 0], 3.0)
    assert np.allclose(b[10:, 1], -2.0)
    b2 = SyntheticGenerator.generate(ExperimentConfig(
        duration=30, feature_dim=1, seed=0, noise_sigma=0.0,
        step=StepSpec(t_step=10, magnitude=[5.0], t_restore=20))).ground_truth.b
    assert np.allclose(b2[:10], 0.0)
    assert np.allclose(b2[10:20], 5.0)
    assert np.allclose(b2[20:], 0.0)


def test_drift_accuracy():
    b = SyntheticGenerator.generate(ExperimentConfig(
        duration=20, feature_dim=1, seed=0, dt=0.5, noise_sigma=0.0,
        drift=DriftSpec(t_onset=5, rate=[2.0], t_stop=None))).ground_truth.b
    assert np.allclose(b[:5], 0.0)
    for t in range(5, 20):
        assert abs(b[t, 0] - 2.0 * 0.5 * (t - 5)) < 1e-12
    b2 = SyntheticGenerator.generate(ExperimentConfig(
        duration=20, feature_dim=1, seed=0, dt=1.0, noise_sigma=0.0,
        drift=DriftSpec(t_onset=5, rate=[1.0], t_stop=10))).ground_truth.b
    assert np.allclose(b2[:5], 0.0)
    for t in range(5, 10):
        assert abs(b2[t, 0] - (t - 5)) < 1e-12
    frozen = b2[9, 0]
    assert abs(frozen - 4.0) < 1e-12
    for t in range(10, 20):
        assert abs(b2[t, 0] - frozen) < 1e-12


def test_event_boundaries():
    u = SyntheticGenerator.generate(ExperimentConfig(
        duration=30, feature_dim=1, seed=0, noise_sigma=0.0,
        events=[EventSpec(t_on=10, t_off=20, amplitude=[5.0])])).ground_truth.u
    assert np.allclose(u[:10], 0.0)
    assert np.allclose(u[10:20], 5.0)
    assert np.allclose(u[20:], 0.0)
    u2 = SyntheticGenerator.generate(ExperimentConfig(
        duration=40, feature_dim=1, seed=0, noise_sigma=0.0,
        events=[EventSpec(t_on=5, t_off=10, amplitude=[1.0]),
                EventSpec(t_on=20, t_off=25, amplitude=[2.0])])).ground_truth.u
    assert np.allclose(u2[5:10], 1.0)
    assert np.allclose(u2[20:25], 2.0)
    assert np.allclose(u2[:5], 0.0)
    assert np.allclose(u2[10:20], 0.0)
    assert np.allclose(u2[25:], 0.0)


def test_channel_isolation():
    gt = SyntheticGenerator.generate(ExperimentConfig(
        duration=30, feature_dim=1, seed=0, noise_sigma=0.0,
        identity_value=[1.0], baseline_value=[2.0],
        channel_changes=[ChannelSpec(t_change=15, offset=[10.0])])).ground_truth
    assert np.allclose(gt.theta, 1.0)
    assert np.allclose(gt.b, 2.0)
    assert np.allclose(gt.u, 0.0)
    assert np.allclose(gt.c[:15], 0.0)
    assert np.allclose(gt.c[15:], 10.0)


def test_missingness():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=20, feature_dim=2, seed=0, noise_sigma=0.0,
        identity_value=[1.0, 2.0],
        missing=MissingSpec(intervals=[(5, 10)], elements=[(15, 0)])))
    assert np.all(ds.valid_mask[:5])
    assert not np.any(ds.valid_mask[5:10])
    assert np.all(ds.valid_mask[10:15])
    assert not ds.valid_mask[15, 0]
    assert ds.valid_mask[15, 1]
    assert np.all(np.isnan(ds.observations[5:10]))
    assert np.isnan(ds.observations[15, 0])
    assert not np.isnan(ds.observations[15, 1])
    assert np.allclose(ds.ground_truth.theta, np.tile([1.0, 2.0], (20, 1)))
    assert np.allclose(ds.ground_truth.y_pre_mask[5:10, 0], 1.0)


def test_combined():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=50, feature_dim=2, seed=42, noise_sigma=0.1,
        identity_value=[1.0, 1.0], baseline_value=[2.0, 2.0],
        step=StepSpec(t_step=20, magnitude=[1.0, 0.0]),
        drift=DriftSpec(t_onset=10, rate=[0.05, 0.0]),
        events=[EventSpec(t_on=5, t_off=10, amplitude=[0.5, -0.5])],
        channel_changes=[ChannelSpec(t_change=30, offset=[0.3, 0.3])],
        missing=MissingSpec(intervals=[(40, 45)])))
    gt = ds.ground_truth
    assert ds.validate()
    for arr in (gt.theta, gt.b, gt.u, gt.c, gt.epsilon):
        assert arr.shape == (50, 2)
    assert abs((gt.b[20, 0] - gt.b[19, 0]) - 1.05) < 1e-9
    assert abs(gt.b[20, 1] - gt.b[19, 1]) < 1e-12
    assert np.allclose(gt.u[:5], 0.0)
    assert np.any(gt.u[5:10] != 0.0)
    assert np.allclose(gt.u[10:], 0.0)
    assert np.allclose(gt.c[:30], 0.0)
    assert np.allclose(gt.c[30:], 0.3)
    assert np.any(gt.epsilon != 0.0)


def test_information_separation():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=30, feature_dim=1, seed=0, noise_sigma=0.0,
        events=[EventSpec(t_on=5, t_off=10, amplitude=[3.0])],
        channel_changes=[ChannelSpec(t_change=15, offset=[1.0])]))
    obs = ds.get_observations()
    assert set(obs.keys()) == {"timestamps", "observations", "valid_mask"}
    for k in obs:
        assert not isinstance(obs[k], dict)
    assert np.all(np.isfinite(obs["observations"]))


def test_shapes_and_validity():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=17, feature_dim=3, seed=0, dt=0.25, noise_sigma=0.2,
        missing=MissingSpec(intervals=[(3, 5)])))
    for arr in (ds.ground_truth.theta, ds.ground_truth.b, ds.ground_truth.u,
                ds.ground_truth.c, ds.ground_truth.epsilon, ds.ground_truth.y_pre_mask,
                ds.observations, ds.valid_mask):
        assert arr.shape == (17, 3)
    assert len(ds.timestamps) == 17
    assert abs(ds.timestamps[1] - ds.timestamps[0] - 0.25) < 1e-12
    assert np.all(np.isfinite(ds.observations[ds.valid_mask]))
    assert np.all(np.isnan(ds.observations[~ds.valid_mask]))
    assert np.all(np.isfinite(ds.ground_truth.y_pre_mask))


def test_boundary_conditions():
    c1 = ExperimentConfig(duration=1, feature_dim=1, seed=0, noise_sigma=0.0,
                          events=[EventSpec(t_on=0, t_off=1, amplitude=[5.0])])
    assert SyntheticGenerator.generate(c1).ground_truth.u[0, 0] == 5.0
    c2 = ExperimentConfig(duration=10, feature_dim=1, seed=0, noise_sigma=0.0,
                          events=[EventSpec(t_on=3, t_off=7, amplitude=[0.0])])
    assert np.allclose(SyntheticGenerator.generate(c2).ground_truth.u, 0.0)
    c3 = ExperimentConfig(duration=10, feature_dim=1, seed=0, noise_sigma=0.0,
                          events=[EventSpec(t_on=9, t_off=10, amplitude=[3.0])])
    u3 = SyntheticGenerator.generate(c3).ground_truth.u
    assert u3[9, 0] == 3.0 and u3[8, 0] == 0.0
    ds4 = SyntheticGenerator.generate(ExperimentConfig(
        duration=10, feature_dim=1, seed=0, noise_sigma=0.0,
        missing=MissingSpec(intervals=[(0, 3), (7, 10)])))
    assert not np.any(ds4.valid_mask[:3])
    assert np.all(ds4.valid_mask[3:7])
    assert not np.any(ds4.valid_mask[7:])
    c5 = ExperimentConfig(duration=5, feature_dim=1, seed=0, noise_sigma=0.0,
                          step=StepSpec(t_step=0, magnitude=[2.0], t_restore=5))
    assert np.allclose(SyntheticGenerator.generate(c5).ground_truth.b[:, 0], 2.0)


def test_observation_channel_matches_ground_truth():
    """The core contract the original suite never asserted."""
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=25, feature_dim=3, seed=7, noise_sigma=0.4,
        identity_value=[1.0, 2.0, 3.0], baseline_value=[0.5, 0.5, 0.5],
        step=StepSpec(t_step=4, magnitude=[1.0, 0.0, -1.0], t_restore=18),
        drift=DriftSpec(t_onset=2, rate=[0.1, 0.0, 0.2], t_stop=12),
        events=[EventSpec(3, 9, [1.0, 2.0, 0.0], shape="triangle"),
                EventSpec(6, 15, [0.0, 1.0, 1.0], shape="ramp")],
        channel_changes=[ChannelSpec(10, [0.2, 0.2, 0.2], t_restore=20)],
        missing=MissingSpec(intervals=[(0, 2)], samples=[24], elements=[(5, 1)])))
    m = ds.valid_mask
    assert np.array_equal(np.isnan(ds.observations), ~m)
    assert np.allclose(ds.observations[m], ds.ground_truth.y_pre_mask[m])
    assert ds.validate()


def _run_all():
    if not __debug__:
        print("ERROR: assertions are disabled (python -O). Re-run without -O.")
        return 2
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS  {}".format(name))
        except AssertionError as exc:
            print("FAIL  {}: {}".format(name, exc))
            failures += 1
        except Exception as exc:
            print("ERROR {}: {}: {}".format(name, type(exc).__name__, exc))
            failures += 1
    if failures:
        print("{} test(s) failed.".format(failures))
        return 1
    print("All {} tests passed.".format(len(tests)))
    return 0


if __name__ == "__main__":
    sys.exit(_run_all())
