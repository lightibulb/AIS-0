"""Uncertainty behaviour: no fictitious updates, gap growth, coverage."""
import numpy as np
import pytest

from ais0.missingness import coverage_fraction


def test_no_fictitious_update_and_exact_gap_growth():
    from ais0.adaptation import KalmanBaselineTracker
    tr = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                               measurement_cov=[[0.25]])
    tr.update([1.0], 0.0)
    m0 = tr.posterior_mean().copy()
    P0 = float(tr.posterior_covariance()[0, 0])
    res = tr.update([np.nan], 10.0, valid_mask=[False])
    assert res.updated is False
    assert np.array_equal(tr.posterior_mean(), m0)
    assert float(tr.posterior_covariance()[0, 0]) == pytest.approx(P0 + 0.01 * 10.0,
                                                                   abs=1e-12)


def test_uncertainty_shrinks_when_observations_resume():
    from ais0.adaptation import KalmanBaselineTracker
    tr = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                               measurement_cov=[[0.25]])
    tr.update([1.0], 0.0)
    tr.update([np.nan], 50.0, valid_mask=[False])
    P_gap = float(tr.posterior_covariance()[0, 0])
    prev = P_gap
    for i in range(1, 6):
        tr.update([1.0], 50.0 + i)
        P_now = float(tr.posterior_covariance()[0, 0])
        assert P_now < prev
        prev = P_now
    assert prev < P_gap


def test_predictive_coverage_observed_subset():
    from ais0.observation import GaussianObservation, additive_H
    rng = np.random.default_rng(21)
    Pz = np.eye(4) * 0.2
    model = GaussianObservation(additive_H(1), np.array([[0.5]]))
    cov_y = model.covariance_y(Pz)
    assert cov_y.shape == (1, 1)
    z = rng.standard_normal((6000, 4)) * np.sqrt(0.2)
    y = z.sum(axis=1) + rng.normal(0.0, np.sqrt(0.5), 6000)
    sd = float(np.sqrt(cov_y[0, 0]))
    half_95 = 1.96 * sd
    cov_empirical = float(np.mean(np.abs(y) <= half_95))
    assert 0.93 < cov_empirical < 0.97
    cov_fn = coverage_fraction(np.zeros_like(y), np.full_like(y, sd), y, z=1.96)
    assert cov_fn == pytest.approx(cov_empirical, abs=1e-12)


def test_long_gap_does_not_create_false_confidence():
    from ais0.adaptation import KalmanBaselineTracker
    tr = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                               measurement_cov=[[0.25]])
    tr.update([1.0], 0.0)
    P0 = float(tr.posterior_covariance()[0, 0])
    tr.update([np.nan], 1000.0, valid_mask=[False])
    assert float(tr.posterior_covariance()[0, 0]) > P0 + 9.0
