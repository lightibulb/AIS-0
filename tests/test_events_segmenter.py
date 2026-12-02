"""Hand-constructed state-machine edge cases (deterministic, no RNG)."""
import numpy as np
import pytest

from ais0.events import EventSegmenter, EventSegmenterConfig

CFG = EventSegmenterConfig(h_on=2.5, h_off=1.0, min_confirm_dur=3.0,
                           max_gap=5.0, uncertain_gap=5.0)


def _seg(evidence, observed=None, times=None):
    n = len(evidence)
    times = np.arange(n, dtype=float) if times is None else np.asarray(times, float)
    observed = np.ones(n, dtype=bool) if observed is None else np.asarray(observed, bool)
    seg = EventSegmenter(CFG)
    seg.run(times, np.asarray(evidence, float), observed)
    return seg


def test_no_event_on_low_evidence():
    seg = _seg([0.5] * 30)
    assert seg.events == [] and seg.candidate_onsets == []


def test_brief_blip_is_rejected_not_confirmed():
    ev = [0.5] * 10 + [4.0, 4.0] + [0.5] * 10
    seg = _seg(ev)
    assert seg.events == []
    assert seg.rejected_candidates == 1
    assert seg.candidate_onsets, "a candidate onset must still be recorded"


def test_sustained_event_confirmed_with_retrospective_onset():
    ev = [0.5] * 10 + [4.0] * 20 + [0.5] * 15
    seg = _seg(ev)
    assert len(seg.events) == 1
    e = seg.events[0]
    assert e.estimated_onset == pytest.approx(10.0)
    assert e.confirmation_time > e.estimated_onset
    assert e.estimated_offset == pytest.approx(30.0)
    assert e.offset_confirmation_time > e.estimated_offset
    assert not e.censored


def test_brief_dip_is_bridged_not_split():
    ev = [0.5] * 10 + [4.0] * 10 + [0.5, 0.5] + [4.0] * 10 + [0.5] * 15
    seg = _seg(ev)
    assert len(seg.events) == 1


def test_two_far_events_stay_separate():
    ev = [0.5] * 10 + [4.0] * 6 + [0.5] * 30 + [4.0] * 6 + [0.5] * 10
    seg = _seg(ev)
    assert len(seg.events) == 2


def test_hysteresis_band_holds_state():
    ev = [0.5] * 10 + [4.0] * 6 + [1.5] * 5 + [4.0] * 6 + [0.5] * 15
    seg = _seg(ev)
    assert len(seg.events) == 1  # 1.5 is in [h_off, h_on): no offset, no new onset


def test_missing_neither_confirms_nor_cancels():
    ev = [0.5] * 10 + [4.0] * 30 + [0.5] * 10
    obs = np.ones(50, dtype=bool)
    obs[20:24] = False  # short gap: stays active, not uncertain
    seg = _seg(ev, obs)
    assert len(seg.events) == 1 and not seg.events[0].uncertain


def test_long_missing_marks_uncertain_but_keeps_event():
    ev = [0.5] * 10 + [4.0] * 40 + [0.5] * 10
    obs = np.ones(60, dtype=bool)
    obs[20:30] = False  # 10 missing > uncertain_gap=5
    seg = _seg(ev, obs)
    assert len(seg.events) == 1
    assert seg.events[0].uncertain is True


def test_nonmonotonic_timestamps_raise():
    seg = EventSegmenter(CFG)
    seg.step(0.0, 0.1, True)
    with pytest.raises(ValueError):
        seg.step(-1.0, 0.1, True)


def test_duplicate_timestamps_allowed():
    seg = EventSegmenter(CFG)
    seg.step(1.0, 0.1, True)
    seg.step(1.0, 0.1, True)  # dt = 0 is legal


def test_open_event_is_censored_at_finalize():
    ev = [0.5] * 10 + [4.0] * 20  # never ends
    seg = _seg(ev)
    assert len(seg.events) == 1
    assert seg.events[0].censored is True
