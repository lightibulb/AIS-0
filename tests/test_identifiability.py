"""S1: structural non-identifiability, made executable rather than prose-only.

These equivalences are BY CONSTRUCTION, not bugs. P1.2 metrics must be defined
on identifiable functionals (y_pre_mask, theta+b0, change locations), never on
theta alone or on "channel vs behaviour" attribution.
"""
import numpy as np

from ais0 import ChannelSpec, ExperimentConfig, StepSpec, SyntheticGenerator

GEN = SyntheticGenerator.generate


def test_persistent_channel_equals_permanent_step():
    common = dict(duration=20, feature_dim=2, seed=3, noise_sigma=0.2,
                  identity_value=[1.0, 2.0], baseline_value=[0.5, 0.5])
    a = GEN(ExperimentConfig(step=StepSpec(7, [0.8, 0.8]), **common))
    b = GEN(ExperimentConfig(channel_changes=[ChannelSpec(7, [0.8, 0.8])], **common))
    assert np.array_equal(a.observations, b.observations, equal_nan=True)
    assert np.allclose(a.ground_truth.y_pre_mask, b.ground_truth.y_pre_mask)
    assert not np.allclose(a.ground_truth.b, b.ground_truth.b)


def test_theta_and_baseline_are_confounded():
    a = GEN(ExperimentConfig(duration=10, feature_dim=1,
                             identity_value=[3.0], baseline_value=[1.0]))
    b = GEN(ExperimentConfig(duration=10, feature_dim=1,
                             identity_value=[1.0], baseline_value=[3.0]))
    assert np.array_equal(a.observations, b.observations)
    assert not np.array_equal(a.ground_truth.theta, b.ground_truth.theta)


def test_identifiable_functional_is_y_pre_mask():
    a = GEN(ExperimentConfig(duration=15, feature_dim=1, seed=9, noise_sigma=0.3,
                             identity_value=[2.0], baseline_value=[0.0]))
    b = GEN(ExperimentConfig(duration=15, feature_dim=1, seed=9, noise_sigma=0.3,
                             identity_value=[0.0], baseline_value=[2.0]))
    assert np.allclose(a.ground_truth.y_pre_mask, b.ground_truth.y_pre_mask)
