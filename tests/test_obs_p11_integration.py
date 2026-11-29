import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0 import (
    ChannelSpec, EventSpec, ExperimentConfig, MissingSpec, StepSpec, SyntheticGenerator,
)
from ais0.observation import (
    GaussianObservation, additive_H, fully_observed, latent_stack,
    observation_matrix, true_mean,
)


def _make_dataset():
    return SyntheticGenerator.generate(ExperimentConfig(
        duration=30, feature_dim=2, seed=42, noise_sigma=0.0,
        identity_value=[1.0, 1.0], baseline_value=[2.0, 2.0],
        step=StepSpec(10, [0.5, 0.0]),
        events=[EventSpec(5, 8, [1.0, -1.0])],
        channel_changes=[ChannelSpec(20, [0.2, 0.2])]))


def test_latent_stack_shape_and_layout():
    ds = _make_dataset()
    z = latent_stack(ds)
    d = ds.ground_truth.theta.shape[1]
    assert z.shape == (30, 4 * d)
    assert np.allclose(z[:, 0], ds.ground_truth.theta[:, 0])
    assert np.allclose(z[:, d], ds.ground_truth.b[:, 0])


def test_observation_matrix_matches_additive_H():
    ds = _make_dataset()
    assert np.array_equal(observation_matrix(ds), additive_H(ds.ground_truth.theta.shape[1]))


def test_true_mean_equals_ground_truth_sum():
    ds = _make_dataset()
    gt = ds.ground_truth
    assert np.allclose(true_mean(ds), gt.theta + gt.b + gt.u + gt.c)


def test_observation_model_mean_matches_p11_mean():
    ds = _make_dataset()
    d = ds.ground_truth.theta.shape[1]
    model = GaussianObservation(observation_matrix(ds), np.eye(d))
    assert np.allclose(model.predict_mean(latent_stack(ds)), true_mean(ds))


def test_fully_observed_mask_works():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=10, feature_dim=2, seed=0, missing=MissingSpec(intervals=[(3, 5)])))
    mask = fully_observed(ds)
    assert mask[:3].all() and not mask[3:5].any() and mask[5:].all()


def test_p11_dataset_not_mutated():
    ds = _make_dataset()
    before_obs = ds.observations.copy()
    before_gt = ds.ground_truth.theta.copy()
    d = ds.ground_truth.theta.shape[1]
    model = GaussianObservation(observation_matrix(ds), np.eye(d))
    _ = model.sample(latent_stack(ds), np.random.default_rng(0))
    _ = model.log_prob(ds.observations, latent_stack(ds))
    assert np.array_equal(ds.observations, before_obs, equal_nan=True)
    assert np.array_equal(ds.ground_truth.theta, before_gt)


def test_ground_truth_still_separate_from_observation_view():
    view = _make_dataset().get_observations()
    assert set(view) == {"timestamps", "observations", "valid_mask"}
    for k in view:
        assert not k.startswith("gt_")
        assert k not in ("theta", "b", "u", "c", "epsilon", "y_pre_mask")


def test_p11_generated_observations_still_readonly():
    ds = _make_dataset()
    with pytest.raises(ValueError):
        ds.observations[0, 0] = 999.0


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    if not __debug__:
        print("ERROR: -O disables assertions")
        sys.exit(2)
    fails = 0
    for t in TESTS:
        try:
            t()
            print("PASS  {}".format(t.__name__))
        except Exception as e:
            print("FAIL  {}: {}".format(t.__name__, e))
            fails += 1
    sys.exit(0 if fails == 0 else 1)
