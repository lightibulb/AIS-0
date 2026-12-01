"""Evaluation metrics: FA vs detection vs delay are distinct."""
import pytest

from ais0.changepoint import summarize_detections, wilson_ci


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(5, 100)
    assert 0.0 <= lo <= 5 / 100 <= hi <= 1.0


def test_summarize_separates_fa_and_detect():
    # sims: 0 null quiet; 1 detected hit; 2 null with a late false alarm;
    #       3 alarm BEFORE the change (pre-change FA => also a miss); 4 no alarm.
    firsts = [None, 10, 200, 40, None]
    taus = [None, 5, None, 50, 50]
    s = summarize_detections(firsts, taus, horizon=300)
    assert s.n_null == 2 and s.n_change == 3
    assert s.n_false_alarm == 1            # sim 2 is a null sequence that alarmed
    assert s.arl0 == pytest.approx(200.0)
    assert s.fa_prob == pytest.approx(0.5)
    assert s.n_detect == 1                 # sim 1 only
    assert s.mean_delay == pytest.approx(5.0)
    assert s.median_delay == pytest.approx(5.0)
    assert s.detect_prob == pytest.approx(1.0 / 3.0)
    assert s.n_prechange_false_alarm == 1  # sim 3 alarmed at 40 < tau 50
    assert s.n_missed == 2                 # sim 3 (pre-change) + sim 4 (no alarm)
