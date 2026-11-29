"""H2 / L4: the validation layer, previously at zero coverage.

Bad cases are FACTORIES: constructing the spec is itself part of what must
raise, so nothing here may be instantiated at import time.
"""
import numpy as np
import pytest

from ais0 import (
    ChannelSpec,
    ConfigError,
    DriftSpec,
    EventSpec,
    ExperimentConfig,
    MissingSpec,
    StepSpec,
    SyntheticGenerator,
)

BASE = dict(duration=10, feature_dim=1)


def _cfg(**override):
    return ExperimentConfig(**{**BASE, **override})


BAD = [
    ("duration_zero", lambda: _cfg(duration=0)),
    ("duration_negative", lambda: _cfg(duration=-5)),
    ("duration_fractional", lambda: _cfg(duration=10.5)),
    ("duration_bool", lambda: _cfg(duration=True)),
    ("duration_string", lambda: _cfg(duration="10")),
    ("feature_dim_zero", lambda: _cfg(feature_dim=0)),
    ("feature_dim_negative", lambda: _cfg(feature_dim=-2)),
    ("feature_dim_fractional", lambda: _cfg(feature_dim=1.5)),
    ("dt_zero", lambda: _cfg(dt=0.0)),
    ("dt_negative", lambda: _cfg(dt=-1.0)),
    ("dt_nan", lambda: _cfg(dt=float("nan"))),
    ("dt_inf", lambda: _cfg(dt=float("inf"))),
    ("sigma_negative", lambda: _cfg(noise_sigma=-1.0)),
    ("sigma_nan", lambda: _cfg(noise_sigma=float("nan"))),
    ("seed_negative", lambda: _cfg(seed=-1)),
    ("seed_fractional", lambda: _cfg(seed=1.5)),
    ("identity_nan", lambda: _cfg(identity_value=[float("nan")])),
    ("identity_inf", lambda: _cfg(identity_value=[float("inf")])),
    ("baseline_nan", lambda: _cfg(baseline_value=[float("nan")])),
    ("identity_dim_mismatch", lambda: _cfg(identity_value=[1.0, 2.0])),
    ("event_negative_onset", lambda: _cfg(events=[EventSpec(-1, 5, [1.0])])),
    ("event_reversed", lambda: _cfg(events=[EventSpec(5, 3, [1.0])])),
    ("event_beyond_horizon", lambda: _cfg(events=[EventSpec(0, 11, [1.0])])),
    ("event_dim_mismatch", lambda: _cfg(events=[EventSpec(0, 5, [1.0, 2.0])])),
    ("event_unknown_shape", lambda: _cfg(events=[EventSpec(0, 5, [1.0], shape="nope")])),
    ("event_nan_amplitude", lambda: _cfg(events=[EventSpec(0, 5, [float("nan")])])),
    ("event_fractional_index", lambda: _cfg(events=[EventSpec(0.5, 5, [1.0])])),
    ("step_beyond_horizon", lambda: _cfg(step=StepSpec(11, [1.0]))),
    ("step_reversed", lambda: _cfg(step=StepSpec(5, [1.0], t_restore=3))),
    ("step_inf_magnitude", lambda: _cfg(step=StepSpec(1, [float("inf")]))),
    ("drift_reversed", lambda: _cfg(drift=DriftSpec(5, [1.0], t_stop=3))),
    ("drift_beyond_horizon", lambda: _cfg(drift=DriftSpec(12, [1.0]))),
    ("channel_negative", lambda: _cfg(channel_changes=[ChannelSpec(-1, [1.0])])),
    ("channel_beyond_horizon",
     lambda: _cfg(channel_changes=[ChannelSpec(2, [1.0], t_restore=11)])),
    ("missing_interval_beyond", lambda: _cfg(missing=MissingSpec(intervals=[(0, 11)]))),
    ("missing_interval_reversed", lambda: _cfg(missing=MissingSpec(intervals=[(5, 3)]))),
    ("missing_sample_out_of_range", lambda: _cfg(missing=MissingSpec(samples=[10]))),
    ("missing_sample_negative", lambda: _cfg(missing=MissingSpec(samples=[-1]))),
    ("missing_element_dim_out_of_range", lambda: _cfg(missing=MissingSpec(elements=[(0, 1)]))),
    ("missing_element_time_out_of_range", lambda: _cfg(missing=MissingSpec(elements=[(10, 0)]))),
    ("missing_element_negative", lambda: _cfg(missing=MissingSpec(elements=[(-1, 0)]))),
]


@pytest.mark.parametrize("factory", [f for _, f in BAD], ids=[n for n, _ in BAD])
def test_invalid_configs_raise(factory):
    with pytest.raises(ValueError):
        SyntheticGenerator.generate(factory())


def test_config_error_is_value_error():
    assert issubclass(ConfigError, ValueError)


def test_error_names_carry_list_index():
    cfg = ExperimentConfig(duration=10, feature_dim=1,
                           events=[EventSpec(0, 2, [1.0]), EventSpec(3, 5, [1.0])])
    cfg.events[1].amplitude = [1.0, 2.0]
    with pytest.raises(ValueError, match=r"events\[1\]\.amplitude"):
        SyntheticGenerator.generate(cfg)


def test_mutation_after_construction_is_recaught():
    cfg = ExperimentConfig(duration=10, feature_dim=1, events=[EventSpec(0, 5, [1.0])])
    cfg.events[0].shape = "bogus"
    with pytest.raises(ValueError):
        SyntheticGenerator.generate(cfg)


def test_duration_shrink_after_construction_is_recaught():
    cfg = ExperimentConfig(duration=10, feature_dim=1, events=[EventSpec(0, 8, [1.0])])
    cfg.duration = 4
    with pytest.raises(ValueError):
        SyntheticGenerator.generate(cfg)


def test_non_config_argument_rejected():
    with pytest.raises(ValueError):
        SyntheticGenerator.generate({"duration": 10})


def test_integral_floats_are_accepted_and_normalised():
    cfg = ExperimentConfig(duration=10.0, feature_dim=1.0, seed=3.0, dt=1.0)
    assert cfg.duration == 10 and isinstance(cfg.duration, int)
    assert SyntheticGenerator.generate(cfg).observations.shape == (10, 1)


def test_numpy_scalars_accepted():
    cfg = ExperimentConfig(duration=np.int64(6), feature_dim=np.int64(2),
                           noise_sigma=np.float64(0.1))
    assert SyntheticGenerator.generate(cfg).observations.shape == (6, 2)


def test_empty_interval_is_legal_but_unrealised():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=10, feature_dim=1, events=[EventSpec(3, 3, [5.0])]))
    assert np.all(ds.ground_truth.u == 0.0)
    assert ds.ground_truth.events[0]["realized"] is False
