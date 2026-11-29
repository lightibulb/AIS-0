"""EMA correctness, time-aware coefficients, irregular sampling, robustness."""
import numpy as np
import pytest

from ais0.adaptation import EMABaselineTracker, RobustEMATracker, ewma_lambda


def test_ema_update_correctness():
    tr = EMABaselineTracker([0.0], 1.0)
    tr.update([5.0], 1.0)
    lam = 1.0 - np.exp(-1.0)
    assert float(tr.posterior_mean()[0]) == pytest.approx(lam * 5.0, abs=1e-12)


def test_time_aware_lambda_formula():
    assert ewma_lambda(2.0, 10.0) == pytest.approx(1.0 - np.exp(-0.2), abs=1e-14)
    assert ewma_lambda(0.0, 10.0) == 0.0
    with pytest.raises(ValueError):
        ewma_lambda(-1.0, 10.0)
    with pytest.raises(ValueError):
        ewma_lambda(1.0, 0.0)


def test_irregular_sampling_semigroup():
    a = EMABaselineTracker([0.0], 5.0)
    a.update([3.0], 1.0)
    a.update([3.0], 4.0)
    b = EMABaselineTracker([0.0], 5.0)
    b.update([3.0], 4.0)
    assert float(a.posterior_mean()[0]) == pytest.approx(float(b.posterior_mean()[0]), abs=1e-12)
    ref = (1 - np.exp(-4.0 / 5.0)) * 3.0
    assert float(a.posterior_mean()[0]) == pytest.approx(ref, abs=1e-12)


def test_zero_dt_no_update_and_backwards_time_rejected():
    tr = EMABaselineTracker([1.0], 5.0)
    tr.update([9.0], 2.0)
    m = tr.posterior_mean().copy()
    tr.update([9.0], 2.0)
    assert np.array_equal(tr.posterior_mean(), m)
    with pytest.raises(ValueError):
        tr.update([1.0], 1.0)


def test_gate_weight_scales_update_and_zero_gate_freezes():
    tr = EMABaselineTracker([0.0], 1.0)
    tr.update([4.0], 1.0, gate_weight=0.5)
    lam = 1.0 - np.exp(-1.0)
    assert float(tr.posterior_mean()[0]) == pytest.approx(0.5 * lam * 4.0, abs=1e-12)
    tr2 = EMABaselineTracker([0.0], 1.0)
    res = tr2.update([4.0], 1.0, gate_weight=0.0)
    assert float(tr2.posterior_mean()[0]) == 0.0
    assert res.gate_weight == 0.0
    with pytest.raises(ValueError):
        tr2.update([1.0], 2.0, gate_weight=1.5)


def test_missing_observation_is_not_zero_and_no_update():
    tr = EMABaselineTracker([1.0, 2.0], 1.0)
    res = tr.update([np.nan, np.nan], 1.0, valid_mask=[False, False])
    assert not res.updated
    assert np.array_equal(tr.posterior_mean(), [1.0, 2.0])
    tr.update([10.0, np.nan], 2.0, valid_mask=[True, False])
    m = tr.posterior_mean()
    assert m[1] == 2.0 and m[0] > 1.0


def test_max_rate_cap():
    tr = EMABaselineTracker([0.0], 1.0, max_rate=0.1)
    tr.update([100.0], 1.0)
    assert float(np.linalg.norm(tr.posterior_mean())) <= 0.1 + 1e-12


def test_robust_huber_influence_exact():
    tr = RobustEMATracker([0.0], 1.0, huber_k=1.5)
    tr.update([10.0], 1.0, measurement_cov=[[1.0]])
    lam = 1.0 - np.exp(-1.0)
    assert float(tr.posterior_mean()[0]) == pytest.approx(lam * 1.5, abs=1e-12)


def test_robust_does_not_suppress_persistent_change():
    tr = RobustEMATracker([0.0], 5.0, huber_k=1.5)
    for t in range(1, 601):
        tr.update([3.0], float(t), measurement_cov=[[0.25]])
    assert abs(float(tr.posterior_mean()[0]) - 3.0) < 0.05


def test_ema_has_no_probabilistic_covariance_and_reproducible():
    tr = EMABaselineTracker([0.0], 3.0)
    with pytest.raises(NotImplementedError):
        tr.posterior_covariance()
    a, b = EMABaselineTracker([1.0], 3.0), EMABaselineTracker([1.0], 3.0)
    for t in range(1, 20):
        x = [float(np.sin(t))]
        a.update(x, float(t))
        b.update(x, float(t))
    assert np.array_equal(a.posterior_mean(), b.posterior_mean())
    a.reset()
    assert float(a.posterior_mean()[0]) == 1.0
