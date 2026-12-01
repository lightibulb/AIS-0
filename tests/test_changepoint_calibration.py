"""Calibration: SPRT boundary identities and Monte-Carlo threshold separation."""
import numpy as np
import pytest
from ais0.changepoint import calibrate_max_stat_threshold, spirt_boundaries


def test_sprt_boundary_identities():
    up, low = spirt_boundaries(0.05, 0.10)
    assert up == pytest.approx(np.log(0.9 / 0.05))
    assert low == pytest.approx(np.log(0.1 / 0.95))
    assert up > 0 > low


def test_calibrate_threshold_controls_fa():
    def sim(rng):
        return float(np.max(np.cumsum(rng.standard_normal(200))))
    thr, maxima = calibrate_max_stat_threshold(sim, n_sims=500, target_fa=0.1, seed=0)
    emp_fa = float(np.mean([mx > thr for mx in maxima]))
    assert emp_fa == pytest.approx(0.1, abs=0.05)


def test_invalid_sprt():
    with pytest.raises(ValueError):
        spirt_boundaries(0.0, 0.1)
