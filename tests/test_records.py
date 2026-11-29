"""C1 / C2 / H3 / L3: records must describe the real signal."""
import numpy as np
import pytest

from ais0 import (
    EVENT_SHAPES,
    ChannelSpec,
    DriftSpec,
    EventSpec,
    ExperimentConfig,
    StepSpec,
    SyntheticGenerator,
)

GEN = SyntheticGenerator.generate


def test_ramp_length_one_is_realised():
    ds = GEN(ExperimentConfig(duration=10, feature_dim=1,
                              events=[EventSpec(3, 4, [5.0], shape="ramp")]))
    assert ds.ground_truth.u[3, 0] == 5.0
    rec = ds.ground_truth.events[0]
    assert rec["realized"] is True
    assert rec["t_first_active"] == 3 and rec["t_last_active"] == 4


def test_empty_interval_record_is_unrealised():
    rec = GEN(ExperimentConfig(duration=10, feature_dim=1,
                               events=[EventSpec(3, 3, [5.0])])).ground_truth.events[0]
    assert rec["realized"] is False
    assert rec["dimensions"] == []
    assert rec["t_first_active"] is None and rec["t_last_active"] is None


def test_zero_amplitude_dimension_is_not_labelled():
    ds = GEN(ExperimentConfig(duration=20, feature_dim=2,
                              events=[EventSpec(5, 10, [1.2, 0.0])]))
    assert ds.ground_truth.events[0]["dimensions"] == [0]


def test_step_and_channel_zero_dims_not_labelled():
    ds = GEN(ExperimentConfig(duration=20, feature_dim=2,
                              step=StepSpec(4, [1.0, 0.0]),
                              channel_changes=[ChannelSpec(8, [0.0, 2.0])]))
    assert ds.ground_truth.step_events[0]["dimensions"] == [0]
    assert ds.ground_truth.channel_events[0]["dimensions"] == [1]


def test_step_at_horizon_is_unrealised():
    ds = GEN(ExperimentConfig(duration=10, feature_dim=1, step=StepSpec(10, [1.0])))
    assert np.all(ds.ground_truth.b == 0.0)
    assert ds.ground_truth.step_events[0]["realized"] is False


def test_drift_record_uses_true_support_and_freeze_field():
    ds = GEN(ExperimentConfig(duration=20, feature_dim=1,
                              drift=DriftSpec(5, [1.0], t_stop=10)))
    rec = ds.ground_truth.drift_events[0]
    assert rec["t_on"] == 5 and rec["t_off"] == 20 and rec["t_freeze"] == 10
    assert rec["t_first_active"] == 6 and rec["t_last_active"] == 20
    assert rec["final_magnitude"] == [4.0]
    assert ds.ground_truth.b[19, 0] == 4.0


def test_drift_without_stop_has_no_freeze():
    rec = GEN(ExperimentConfig(duration=12, feature_dim=1,
                               drift=DriftSpec(2, [1.0]))).ground_truth.drift_events[0]
    assert rec["t_freeze"] is None and rec["t_off"] == 12


def test_drift_stopped_at_onset_is_unrealised():
    ds = GEN(ExperimentConfig(duration=12, feature_dim=1,
                              drift=DriftSpec(5, [1.0], t_stop=5)))
    assert np.all(ds.ground_truth.b == 0.0)
    rec = ds.ground_truth.drift_events[0]
    assert rec["realized"] is False and rec["dimensions"] == []


@pytest.mark.parametrize("shape", EVENT_SHAPES)
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8])
def test_record_support_matches_signal(shape, n):
    ds = GEN(ExperimentConfig(duration=n + 10, feature_dim=1,
                              events=[EventSpec(5, 5 + n, [2.0], shape=shape)]))
    rec = ds.ground_truth.events[0]
    support = np.flatnonzero(ds.ground_truth.u[:, 0])
    assert rec["realized"] == (support.size > 0)
    assert rec["t_first_active"] == support[0]
    assert rec["t_last_active"] == support[-1] + 1


def test_overlapping_records_use_own_contribution():
    ds = GEN(ExperimentConfig(duration=30, feature_dim=1,
                              events=[EventSpec(2, 6, [1.0]), EventSpec(4, 24, [1.0])]))
    a, b = ds.ground_truth.events
    assert (a["t_first_active"], a["t_last_active"]) == (2, 6)
    assert (b["t_first_active"], b["t_last_active"]) == (4, 24)


def test_drift_vectorisation_matches_reference_loop():
    def reference(T, t_on, t_stop, rate, dt):
        out = np.zeros((T, len(rate)))
        for t in range(t_on, T):
            if t < t_stop:
                steps = t - t_on
            else:
                steps = max(0, t_stop - 1 - t_on) if t_stop > t_on else 0
            if steps > 0:
                out[t] += np.asarray(rate, dtype=float) * dt * steps
        return out

    T, rate, dt = 12, [0.7, -1.3], 0.25
    for t_on in (0, 3, 11, 12):
        for t_stop in sorted({t_on, min(t_on + 1, T), min(t_on + 4, T), T}):
            ds = GEN(ExperimentConfig(duration=T, feature_dim=2, dt=dt,
                                      drift=DriftSpec(t_on, rate, t_stop=t_stop)))
            assert np.allclose(ds.ground_truth.b, reference(T, t_on, t_stop, rate, dt), atol=1e-12)


def test_all_records_pass_dataset_validate():
    ds = GEN(ExperimentConfig(
        duration=40, feature_dim=3, seed=5, noise_sigma=0.2,
        step=StepSpec(5, [1.0, 0.0, 0.0], t_restore=30),
        drift=DriftSpec(3, [0.1, 0.0, 0.0], t_stop=15),
        events=[EventSpec(0, 1, [1.0, 0.0, 0.0], shape="ramp"),
                EventSpec(10, 12, [0.0, 1.0, 0.0], shape="triangle"),
                EventSpec(20, 20, [0.0, 0.0, 1.0])],
        channel_changes=[ChannelSpec(8, [0.0, 0.0, 0.5])]))
    assert ds.validate()
    assert len(ds.ground_truth.all_records()) == 6
