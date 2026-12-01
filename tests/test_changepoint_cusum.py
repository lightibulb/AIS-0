"""CUSUM recursion, initialization, reset, and alarm behaviour."""
import numpy as np
import pytest
from ais0.changepoint import CUSUM, run_cusum_mean_shift


def test_cusum_initial_state():
    c = CUSUM(threshold=5.0)
    assert c.g_pos == 0.0 and c.g_neg == 0.0 and c.n == 0 and c.alarms == []


def test_cusum_recursion_exact():
    c = CUSUM(threshold=100.0, two_sided=False, reset_on_alarm=False)
    for ell in (2.0, -1.0, -3.0, 4.0):
        c.update(ell)
    # g = max(0, ...) walk: 2, 1, 0, 4
    assert c.g_pos == pytest.approx(4.0)


def test_cusum_negative_clips_at_zero():
    c = CUSUM(threshold=100.0, two_sided=False, reset_on_alarm=False)
    c.update(-5.0)
    assert c.g_pos == 0.0


def test_cusum_two_sided_negative_shift():
    c = CUSUM(threshold=3.0, two_sided=True, reset_on_alarm=False)
    up = down = False
    for _ in range(10):
        u, d = c.update(-1.0)   # negative increments drive G-
        up = up or u
        down = down or d
    assert down is True and up is False


def test_cusum_no_alarm_on_small_noise():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(200)
    _, _, _, first = run_cusum_mean_shift(y, np.ones(200, bool), 0.0, 1.0, 1.0, 50.0, True)
    assert first is None


def test_cusum_alarm_on_strong_shift():
    y = np.concatenate([np.zeros(50), np.full(50, 3.0)])
    _, _, _, first = run_cusum_mean_shift(y, np.ones(100, bool), 0.0, 3.0, 1.0, 5.0, True)
    assert first is not None and first >= 50


def test_cusum_missing_step_contributes_zero():
    y = np.array([0.0, np.nan, 5.0])
    mask = np.array([True, False, True])
    _, gp, _, _ = run_cusum_mean_shift(y, mask, 0.0, 1.0, 1.0, 1e9, True)
    assert np.isfinite(gp).all()


def test_cusum_invalid_threshold():
    with pytest.raises(ValueError):
        CUSUM(threshold=0.0)
