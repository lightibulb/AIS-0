"""Unit regression locks for the P1.8 audit findings (release 1.8.1).

Each test pins ONE mechanism with hand-traced arithmetic under small configs, so
a failure names the contract that broke rather than a magic number.
"""
import numpy as np
import pytest

from ais0.events import (
    EventSegmenter,
    EventSegmenterConfig,
    evaluate_segmentation,
    make_evidence,
)
from ais0.events.intervals import times_to_index_intervals


def test_merge_and_fragmentation_are_distinct():
    # one prediction spanning two truths -> a MERGE (excess coverage = 1)
    merged = evaluate_segmentation([(0, 10), (20, 30)], [(0, 30)], 40)
    # two disjoint predictions -> no merge, but the truths are each covered once
    split = evaluate_segmentation([(0, 10), (20, 30)], [(0, 10), (20, 30)], 40)
    assert merged["merge"] == 1 and merged["fragmentation"] == 2
    assert split["merge"] == 0 and split["fragmentation"] == 2


def test_full_hysteresis_band_pauses_and_never_rescues():
    cfg = EventSegmenterConfig(h_on=3.0, h_off=1.0, min_confirm_dur=1.0,
                               max_gap=4.0, uncertain_gap=10.0, max_candidate_dur=100.0)
    s = np.array([5, 5, 0.5, 0.5, 0.5, 2, 2, 2, 0.5, 0.5, 0.5, 0, 0, 0], dtype=float)
    seg = EventSegmenter(cfg)
    seg.run(np.arange(s.size, dtype=float), s, np.ones(s.size, dtype=bool))
    assert len(seg.events) == 1
    ev = seg.events[0]
    assert ev.censored is False
    assert ev.estimated_onset == 0.0
    assert ev.confirmation_time == 1.0
    assert ev.estimated_offset == 2.0


def test_candidate_timeout_rejects_band_only_evidence():
    # F7d validation requires max_candidate_dur >= min_confirm_dur; a band-only
    # stream accrues NO support, so the candidate times out at t-cand_onset > 3.
    cfg = EventSegmenterConfig(h_on=3.0, h_off=1.0, min_confirm_dur=3.0,
                               max_gap=4.0, uncertain_gap=10.0, max_candidate_dur=3.0)
    s = np.array([4.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0], dtype=float)
    seg = EventSegmenter(cfg)
    seg.run(np.arange(s.size, dtype=float), s, np.ones(s.size, dtype=bool))
    assert seg.events == []
    assert seg.rejected_candidates >= 1


def test_uncertain_candidate_at_finalize_is_counted():
    seg = EventSegmenter(EventSegmenterConfig())
    seg.step(0.0, 5.0, True)
    for tt in range(1, 8):
        seg.step(float(tt), 0.0, False)
    seg.finalize(7.0)
    assert seg.rejected_candidates == 1
    assert seg.events == []


def test_nonfinite_observed_evidence_rejected():
    seg = EventSegmenter(EventSegmenterConfig())
    with pytest.raises(ValueError):
        seg.step(0.0, float("nan"), True)
    with pytest.raises(ValueError):
        seg.step(float("nan"), 1.0, True)


def test_ar1_evidence_finite_after_gap_and_lag_aware():
    y = np.array([1.0, np.nan, 1.2, 1.1])
    mask = np.array([True, False, True, True])
    ev = make_evidence(y, mask, "ar1", phi=0.8)
    assert np.all(np.isfinite(ev)) and ev[1] == 0.0
    pd = 0.8 ** 2
    sd = np.sqrt(1.0 - pd * pd)
    assert ev[2] == pytest.approx(abs((1.2 - pd * 1.0) / sd))
    with pytest.raises(ValueError):
        make_evidence([1.0, np.nan], [True, True], "absz")


def test_irregular_persistence_uses_elapsed_time():
    times = np.array([0.0, 0.4, 0.8, 1.2, 5.0, 6.0])
    seg = EventSegmenter(EventSegmenterConfig())
    seg.run(times, np.full(6, 4.0), np.ones(6, dtype=bool))
    assert seg.events
    assert seg.events[0].estimated_onset == 0.0
    assert seg.events[0].confirmation_time == 5.0


def test_candidate_onset_is_derived_property():
    s = np.array([5, 5, 5, 5, 0, 0, 0, 0], dtype=float)
    seg = EventSegmenter(EventSegmenterConfig())
    seg.run(np.arange(s.size, dtype=float), s, np.ones(s.size, dtype=bool))
    assert seg.events
    assert seg.events[0].candidate_onset == seg.events[0].estimated_onset == 0.0


def test_times_to_index_intervals_maps_grid():
    times = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    assert times_to_index_intervals([(1.0, 6.0)], times) == [(1, 3)]
    assert times_to_index_intervals([(1.1, 1.2)], times) == []


def test_config_validation_rejects_incoherent_params():
    with pytest.raises(ValueError):
        EventSegmenterConfig(h_on=0.0, h_off=-1.0)
    with pytest.raises(ValueError):
        EventSegmenterConfig(max_gap=10.0, uncertain_gap=5.0)
    with pytest.raises(ValueError):
        EventSegmenterConfig(min_confirm_dur=10.0, max_candidate_dur=5.0)
