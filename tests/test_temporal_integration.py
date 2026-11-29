"""P1.3 integration with P1.1 and P1.2 -- no mutation, no regression."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0 import ExperimentConfig, SyntheticGenerator
from ais0.observation import (
    GaussianObservation, additive_H, latent_stack, observation_matrix, true_mean,
)
from ais0.temporal import AR1GaussianObservation, MultivariateAR1, ScalarAR1


def _make_dataset():
    return SyntheticGenerator.generate(ExperimentConfig(
        duration=20, feature_dim=2, seed=42, noise_sigma=0.0,
        identity_value=[1.0, 1.0]))


def test_ar1_wraps_scalar_noise():
    m = AR1GaussianObservation(additive_H(2),
                               ScalarAR1(phi=0.5, stationary_variance=1.0))
    assert m.d_obs == 2
    assert np.allclose(m.stationary_covariance, np.eye(2))
    assert m.innovation_covariance[0, 0] == pytest.approx(0.75)


def test_ar1_rejects_wrong_dim_noise():
    with pytest.raises(ValueError):
        AR1GaussianObservation(
            additive_H(2),
            MultivariateAR1(np.eye(3) * 0.5, np.eye(3)))


def test_ar1_predict_mean_matches_p11():
    ds = _make_dataset()
    m = AR1GaussianObservation(observation_matrix(ds),
                               ScalarAR1(phi=0.5, stationary_variance=0.1))
    z = latent_stack(ds)
    assert np.allclose(m.predict_mean(z), true_mean(ds))


def test_ar1_does_not_mutate_p11():
    ds = _make_dataset()
    before_obs = ds.observations.copy()
    before_theta = ds.ground_truth.theta.copy()
    m = AR1GaussianObservation(observation_matrix(ds),
                               ScalarAR1(phi=0.5, stationary_variance=0.1))
    _ = m.sample(latent_stack(ds), np.random.default_rng(0))
    assert np.array_equal(ds.observations, before_obs, equal_nan=True)
    assert np.array_equal(ds.ground_truth.theta, before_theta)


def test_ar1_log_prob_is_scalar():
    ds = _make_dataset()
    m = AR1GaussianObservation(observation_matrix(ds),
                               ScalarAR1(phi=0.5, stationary_variance=0.1))
    z = latent_stack(ds)
    ll = m.log_prob(ds.observations, z)
    assert isinstance(ll, float)


def test_ar1_rejects_nonfinite_y():
    ds = _make_dataset()
    m = AR1GaussianObservation(observation_matrix(ds),
                               ScalarAR1(phi=0.5, stationary_variance=0.1))
    z = latent_stack(ds)
    y_bad = ds.observations.copy()
    y_bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        m.log_likelihood(y_bad, z)


def test_ar1_does_not_break_p12_gaussian():
    """P1.2 independent-noise GaussianObservation is untouched."""
    ds = _make_dataset()
    m = GaussianObservation(observation_matrix(ds), np.eye(2))
    z = latent_stack(ds)
    lp = m.log_prob(ds.observations, z)
    assert lp.shape == (20,)


def test_ar1_scalar_noise_wrapped_as_multivariate():
    """Scalar noise inside AR1GaussianObservation builds block-diagonal P."""
    s = ScalarAR1(phi=0.6, stationary_variance=2.0)
    m = AR1GaussianObservation(additive_H(3), s)
    P = m.stationary_covariance
    assert P.shape == (3, 3)
    assert np.allclose(P, 2.0 * np.eye(3))
