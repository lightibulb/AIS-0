"""Kalman prediction/update equations, OU discretisation, uncertainty, gating."""
import numpy as np
import pytest

from ais0.adaptation import KalmanBaselineTracker, ou_phi, scalar_kalman_step


def test_scalar_random_walk_reference_equations():
    tr = KalmanBaselineTracker([0.0], [[1.0]], process_cov_rate=[[0.1]],
                               measurement_cov=[[0.5]])
    tr.update([1.0], 1.0)
    Pp = 1.1
    K = Pp / (Pp + 0.5)
    assert float(tr.posterior_mean()[0]) == pytest.approx(K * 1.0, abs=1e-12)
    assert float(tr.posterior_covariance()[0, 0]) == pytest.approx(Pp - K * Pp, abs=1e-12)
    m, P = scalar_kalman_step(0.0, 1.0, 1.0, 0.1, 0.5)
    assert float(tr.posterior_mean()[0]) == pytest.approx(m, abs=1e-12)
    assert float(tr.posterior_covariance()[0, 0]) == pytest.approx(P, abs=1e-12)


def test_gated_update_equals_inflated_R_exact_bayes():
    g = 0.5
    a = KalmanBaselineTracker([0.0], [[1.0]], process_cov_rate=[[0.1]],
                              measurement_cov=[[0.5]])
    a.update([1.0], 1.0, gate_weight=g)
    Pp = 1.1
    R_eff = (0.5 + (1 - g) * Pp) / g
    b = KalmanBaselineTracker([0.0], [[1.0]], process_cov_rate=[[0.1]],
                              measurement_cov=[[R_eff]])
    b.update([1.0], 1.0)
    assert float(a.posterior_mean()[0]) == pytest.approx(float(b.posterior_mean()[0]), abs=1e-10)
    assert float(a.posterior_covariance()[0, 0]) == pytest.approx(
        float(b.posterior_covariance()[0, 0]), abs=1e-10)


def test_multivariate_full_R_matches_direct_formula():
    P0 = np.eye(2) * 0.5
    Q = np.diag([0.1, 0.2])
    R = np.array([[0.5, 0.2], [0.2, 0.4]])
    tr = KalmanBaselineTracker([0.0, 0.0], P0, process_cov_rate=Q, measurement_cov=R)
    tr.update([1.0, -1.0], 1.0)
    Pp = P0 + Q
    S = Pp + R
    K = Pp @ np.linalg.inv(S)
    m = K @ np.array([1.0, -1.0])
    P = Pp - K @ S @ K.T
    assert np.allclose(tr.posterior_mean(), m, atol=1e-10)
    assert np.allclose(tr.posterior_covariance(), P, atol=1e-10)


def test_diagonal_multivariate_equals_independent_scalars():
    R = np.diag([0.5, 0.8])
    Q = np.diag([0.1, 0.2])
    tr = KalmanBaselineTracker([0.0, 0.0], np.eye(2) * 0.5, process_cov_rate=Q,
                               measurement_cov=R)
    s0 = KalmanBaselineTracker([0.0], [[0.5]], process_cov_rate=[[0.1]],
                               measurement_cov=[[0.5]])
    s1 = KalmanBaselineTracker([0.0], [[0.5]], process_cov_rate=[[0.2]],
                               measurement_cov=[[0.8]])
    for t in range(1, 10):
        x = [float(t) * 0.1, -float(t) * 0.05]
        tr.update(x, float(t))
        s0.update([x[0]], float(t))
        s1.update([x[1]], float(t))
    assert np.allclose(tr.posterior_mean(),
                       [s0.posterior_mean()[0], s1.posterior_mean()[0]], atol=1e-10)


def test_ou_discretization_prediction():
    tr = KalmanBaselineTracker([2.0], [[1.0]], transition="ou", timescale=10.0,
                               stationary_cov=[[0.5]], reversion_level=[0.0])
    m, P = tr.prediction_at(5.0)
    phi = np.exp(-0.5)
    assert float(m[0]) == pytest.approx(phi * 2.0, abs=1e-12)
    assert float(P[0, 0]) == pytest.approx(phi ** 2 * 1.0 + (1 - phi ** 2) * 0.5, abs=1e-12)
    assert ou_phi(5.0, 10.0) == pytest.approx(phi, abs=1e-14)
    # prediction_at must not advance the clock
    assert float(tr.posterior_mean()[0]) == 2.0


def test_random_walk_vs_ou_on_ramp():
    rw = KalmanBaselineTracker([0.0], [[0.1]], process_cov_rate=[[0.05]],
                               measurement_cov=[[0.1]])
    ou = KalmanBaselineTracker([0.0], [[0.1]], transition="ou", timescale=50.0,
                               stationary_cov=[[0.5]], reversion_level=[0.0],
                               measurement_cov=[[0.1]])
    for t in range(1, 601):
        x = [0.01 * t]
        rw.update(x, float(t))
        ou.update(x, float(t))
    truth = 6.0
    assert abs(float(rw.posterior_mean()[0]) - truth) < abs(float(ou.posterior_mean()[0]) - truth)


def test_uncertainty_propagation_missing_grows_update_shrinks():
    tr = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                               measurement_cov=[[0.25]])
    tr.update([1.0], 1.0)
    P1 = float(tr.posterior_covariance()[0, 0])
    assert P1 < 0.25
    tr.update([np.nan], 20.0, valid_mask=[False])
    P2 = float(tr.posterior_covariance()[0, 0])
    assert P2 > P1
    assert float(tr.posterior_mean()[0]) == pytest.approx(1.0, abs=0.2)
    tr.update([1.0], 21.0)
    assert float(tr.posterior_covariance()[0, 0]) < P2


def test_covariance_stays_spd_and_symmetric():
    tr = KalmanBaselineTracker([0.0, 0.0], np.eye(2), process_cov_rate=np.eye(2) * 0.05,
                               measurement_cov=np.array([[0.3, 0.1], [0.1, 0.3]]))
    rng = np.random.default_rng(0)
    for t in range(1, 200):
        tr.update(rng.normal(size=2), float(t))
        P = tr.posterior_covariance()
        assert np.allclose(P, P.T, atol=1e-12)
        assert np.linalg.eigvalsh(P).min() > 0.0


def test_invalid_inputs_rejected_and_no_update_on_invalid():
    tr = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                               measurement_cov=[[0.25]])
    with pytest.raises(ValueError):
        tr.update([1.0], -1.0)
    with pytest.raises(ValueError):
        tr.update([1.0], 1.0, gate_weight=-0.1)
    m0 = tr.posterior_mean().copy()
    res = tr.update([np.nan], 1.0)
    assert not res.updated
    assert np.array_equal(tr.posterior_mean(), m0)


def test_apply_shift_moves_mean_not_covariance():
    tr = KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[0.01]],
                               measurement_cov=[[0.25]])
    P0 = tr.posterior_covariance().copy()
    tr.apply_shift([0.5])
    assert float(tr.posterior_mean()[0]) == 1.5
    assert np.array_equal(tr.posterior_covariance(), P0)


def test_partial_dimensions_marginalised_exactly():
    R = np.array([[0.5, 0.2], [0.2, 0.4]])
    full = KalmanBaselineTracker([0.0, 0.0], np.eye(2) * 0.5,
                                 process_cov_rate=np.eye(2) * 0.1, measurement_cov=R)
    part = KalmanBaselineTracker([0.0, 0.0], np.eye(2) * 0.5,
                                 process_cov_rate=np.eye(2) * 0.1, measurement_cov=R)
    full.update([1.0, 2.0], 1.0)
    part.update([1.0, np.nan], 1.0, valid_mask=[True, False])
    Pp = np.eye(2) * 0.6
    S = Pp[0, 0] + R[0, 0]
    K = Pp[:, 0] / S
    m = K * 1.0
    P = Pp - np.outer(K, Pp[0, :])
    assert np.allclose(part.posterior_mean(), m, atol=1e-10)
    assert np.allclose(part.posterior_covariance(), P, atol=1e-10)
    assert not np.allclose(part.posterior_mean(), full.posterior_mean())


def test_max_rate_cap_scales_with_elapsed_time():
    tr = KalmanBaselineTracker([0.0], [[0.25]], process_cov_rate=[[0.01]],
                               measurement_cov=[[0.25]], max_rate=0.1)
    tr.update([100.0], 1.0)
    assert float(tr.posterior_mean()[0]) <= 0.1 + 1e-12
    tr.update([100.0], 3.0)
    assert float(tr.posterior_mean()[0]) <= 0.3 + 1e-9
