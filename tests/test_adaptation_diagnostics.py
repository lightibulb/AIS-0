"""Metric functions on hand-crafted trajectories (analytical references)."""
import numpy as np
import pytest

from ais0.adaptation import (
    CandidateEvent,
    adaptation_delay,
    baseline_error,
    event_contamination,
    promotion_metrics,
    recovery_time,
)


def test_baseline_error_exact():
    est = np.ones((10, 1))
    truth = np.zeros((10, 1))
    out = baseline_error(est, truth)
    assert out["rmse"] == pytest.approx(1.0)
    assert out["mae"] == pytest.approx(1.0)


def test_contamination_exact():
    truth = np.zeros((50, 1))
    est = np.zeros((50, 1))
    est[10:20, 0] = np.linspace(0.1, 1.0, 10)
    out = event_contamination(est, truth, 10, 20, pre_window=10)
    assert out["max_displacement"] == pytest.approx(1.0, abs=1e-12)
    assert out["pre_error"] == 0.0
    assert out["residual_after"] == 0.0


def test_recovery_time_analytical():
    truth = np.zeros((100, 1))
    est = np.zeros((100, 1))
    k = np.arange(80)
    est[20:, 0] = np.exp(-k / 10.0)
    assert recovery_time(est, truth, 20, tol=0.1, hold=1) == 24.0
    assert recovery_time(est, truth, 20, tol=1e-6, hold=1) is None


def test_adaptation_delay_analytical():
    est = np.ones((200, 1))
    k = np.arange(100)
    est[100:, 0] = 1.0 + 2.0 * (1.0 - np.exp(-k / 20.0))
    assert adaptation_delay(est, [3.0], 100, [1.0], fraction=0.5) == 14.0


def test_promotion_metrics_exact():
    hist = [
        CandidateEvent("promoted", 350.0, 300.0, None, 60, 60.0, 50.0, "ok"),
        CandidateEvent("promoted", 700.0, 650.0, None, 60, 60.0, 50.0, "ok"),
        CandidateEvent("rejected", 900.0, 850.0, None, 10, 10.0, 50.0, "brief"),
    ]
    out = promotion_metrics(hist, [(300, 900)], [(600, 680)], allowed_lag=200)
    assert out["false_promotion_rate"] == pytest.approx(1.0)
    assert out["missed_change_rate"] == 0.0
    assert out["n_promotions"] == 2
