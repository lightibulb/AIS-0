"""P1.5 generator: shapes, determinism, masks, records, timescale statistics."""
import numpy as np
import pytest

from ais0.adaptation import AdaptationConfig, generate_adaptation_dataset
from ais0.config import ChannelSpec, DriftSpec, EventSpec, MissingSpec, StepSpec


def test_shapes_nan_pattern_and_validate():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=50, feature_dim=2, seed=1,
        missing=MissingSpec(intervals=[(10, 15)], elements=[(20, 0)])))
    assert ds.observations.shape == (50, 2)
    assert ds.measurement_covariances.shape == (50, 2, 2)
    assert np.array_equal(np.isnan(ds.observations), ~ds.valid_mask)
    assert ds.validate()


def test_determinism_and_config_deep_copy():
    cfg = AdaptationConfig(duration=30, seed=7, events=[EventSpec(5, 10, [1.0])])
    a = generate_adaptation_dataset(cfg)
    b = generate_adaptation_dataset(cfg)
    assert np.array_equal(a.observations, b.observations, equal_nan=True)
    cfg.seed = 999
    cfg.events[0].amplitude[0] = 42.0
    assert a.metadata["seed"] == 7
    assert np.array_equal(a.observations, b.observations, equal_nan=True)


def test_ordinary_mask_excludes_events_and_channel_only():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=60, seed=2, events=[EventSpec(10, 20, [2.0])],
        channel_changes=[ChannelSpec(30, [1.0], t_restore=40)],
        baseline_drift=DriftSpec(5, [0.01])))
    om = ds.ground_truth.ordinary_mask
    assert not np.any(om[10:20]) and not np.any(om[30:40])
    assert np.all(om[45:60])          # legitimate drift stays ordinary
    assert np.all(om[0:5])


def test_zero_amplitude_event_unrealised_record():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=20, events=[EventSpec(5, 10, [0.0])]))
    rec = [r for r in ds.ground_truth.records if r["type"] == "temporary_event"][0]
    assert rec["realized"] is False and rec["dimensions"] == []


def test_ou_stationary_variance_and_rw_growth():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=20000, seed=3, b_model="ou", b_timescale=50.0,
        b_stationary_cov=[[0.5]], b_mean=[0.0], b0=[0.0]))
    assert abs(float(np.var(ds.ground_truth.b[:, 0], ddof=1)) - 0.5) < 0.15
    rw = generate_adaptation_dataset(AdaptationConfig(
        duration=5000, seed=4, b_model="random_walk", b_process_cov_rate=[[0.01]],
        b_mean=[0.0], b0=[0.0]))
    b = rw.ground_truth.b[:, 0]
    assert np.var(b[4000:]) > np.var(b[:500])


def test_theta_random_walk_increment_variance():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=20000, seed=5, theta_process_cov_rate=[[0.01]], dt=1.0))
    inc = np.diff(ds.ground_truth.theta[:, 0])
    assert abs(float(np.var(inc, ddof=1)) - 0.01) < 0.002


def test_ar1_noise_stationary_cov_and_acf():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=20000, seed=6, ar1_phi=0.7, measurement_cov=[[1.0]]))
    n = ds.ground_truth.noise[:, 0]
    assert abs(float(np.var(n, ddof=1)) - 1.0) < 0.08
    assert abs(float(np.corrcoef(n[:-1], n[1:])[0, 1]) - 0.7) < 0.03


def test_high_variance_intervals_scale_noise_and_R():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=14000, seed=8, high_variance_intervals=[(2000, 12000, 9.0)]))
    n = ds.ground_truth.noise[:, 0]
    ratio = np.var(n[2000:12000], ddof=1) / np.var(n[12000:], ddof=1)
    assert abs(float(ratio) - 9.0) < 1.5
    assert ds.measurement_covariances[5000, 0, 0] == pytest.approx(9 * 0.25)


def test_invalid_configs_rejected():
    with pytest.raises(ValueError):
        AdaptationConfig(ar1_phi=1.0)
    with pytest.raises(ValueError):
        AdaptationConfig(b_model="nope")
    with pytest.raises(ValueError):
        AdaptationConfig(dt=0.0)
    with pytest.raises(ValueError):
        AdaptationConfig(ar1_phi=0.5, high_variance_intervals=[(0, 10, 2.0)])


def test_locked_arrays_and_view_separation():
    ds = generate_adaptation_dataset(AdaptationConfig(duration=20, seed=9))
    with pytest.raises(ValueError):
        ds.observations[0, 0] = 1.0
    view = ds.get_observations_view()
    assert set(view) == {"timestamps", "observations", "valid_mask", "measurement_covariances"}
    for k in ("observations", "valid_mask", "timestamps"):
        assert not np.shares_memory(view[k], getattr(ds, k))
    with pytest.raises(ValueError):
        view["observations"][0, 0] = 5.0


def test_step_and_drift_overlay_on_baseline():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=40, seed=10, b_stationary_cov=[[0.0]], b0=[1.0], b_mean=[1.0],
        baseline_step=StepSpec(10, [2.0], t_restore=20),
        baseline_drift=DriftSpec(25, [0.1])))
    b = ds.ground_truth.b[:, 0]
    assert b[5] == pytest.approx(1.0)
    assert b[15] == pytest.approx(3.0)
    assert b[22] == pytest.approx(1.0)
    assert b[30] == pytest.approx(1.0 + 0.1 * 5)
