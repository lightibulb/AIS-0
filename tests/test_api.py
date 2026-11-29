"""L1 / L2: convenience entrypoints, one dim policy, iterable inputs."""
import numpy as np
import pytest

from ais0 import (
    DEFAULT_FEATURE_DIM,
    ChannelSpec,
    EventSpec,
    ExperimentConfig,
    MissingSpec,
    SyntheticGenerator,
)

G = SyntheticGenerator


def test_generate_stable():
    ds = G.generate_stable(duration=6, feature_dim=2, identity_value=[1.0, 2.0])
    assert ds.observations.shape == (6, 2)
    assert np.allclose(ds.observations, [1.0, 2.0])


def test_generate_step_infers_dim():
    ds = G.generate_step(t_step=2, magnitude=[1.0, 2.0], duration=6)
    assert ds.observations.shape == (6, 2)
    assert np.allclose(ds.observations[0], 0.0)
    assert np.allclose(ds.observations[2], [1.0, 2.0])


def test_generate_step_accepts_generator():
    ds = G.generate_step(t_step=1, magnitude=(x for x in [1.0, 2.0]), duration=5)
    assert ds.observations.shape == (5, 2)


def test_generate_drift_infers_dim():
    ds = G.generate_drift(t_onset=1, rate=[1.0, 0.0], duration=5)
    assert ds.observations.shape == (5, 2)
    assert ds.observations[4, 0] == pytest.approx(3.0)


def test_generate_drift_accepts_generator():
    ds = G.generate_drift(t_onset=1, rate=(x for x in [1.0, 2.0]), duration=5)
    assert ds.observations.shape == (5, 2)


def test_generate_temporary_event_accepts_generator():
    evs = [EventSpec(1, 3, [1.0, 2.0])]
    ds = G.generate_temporary_event(events=(e for e in evs), duration=5)
    assert ds.observations.shape == (5, 2)


def test_generate_channel_change_accepts_generator():
    chs = [ChannelSpec(1, [1.0, 2.0])]
    ds = G.generate_channel_change((c for c in chs), duration=5)
    assert ds.observations.shape == (5, 2)


def test_empty_payloads_use_default_dim():
    assert G.generate_temporary_event(events=[], duration=4).observations.shape == (4, DEFAULT_FEATURE_DIM)
    assert G.generate_channel_change([], duration=4).observations.shape == (4, DEFAULT_FEATURE_DIM)
    assert G.generate_stable(duration=4).observations.shape == (4, DEFAULT_FEATURE_DIM)
    assert G.generate_missingness(MissingSpec(intervals=[(1, 3)]),
                                  duration=6).observations.shape == (6, DEFAULT_FEATURE_DIM)


def test_generate_missingness():
    ds = G.generate_missingness(MissingSpec(intervals=[(1, 3)]), duration=6, feature_dim=2)
    assert np.all(np.isnan(ds.observations[1:3]))


def test_generate_combined_is_pure_alias():
    cfg = ExperimentConfig(duration=6, feature_dim=1, seed=3)
    a, b = G.generate_combined(cfg), G.generate(cfg)
    assert np.array_equal(a.observations, b.observations)
    assert a.metadata["config_hash"] == b.metadata["config_hash"]


def test_feature_dim_mismatch_raises():
    with pytest.raises(ValueError):
        G.generate_step(t_step=1, magnitude=[1.0, 2.0], feature_dim=3, duration=5)
