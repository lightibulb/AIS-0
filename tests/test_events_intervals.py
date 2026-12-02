"""Interval algebra: half-open convention, IoU, matching, zero-duration."""
import pytest

from ais0.events import EventInterval, intervals_to_mask, iou, match_events, overlap


def test_half_open_convention():
    m = intervals_to_mask([(2, 5)], 8)
    assert m.tolist() == [False, False, True, True, True, False, False, False]


def test_zero_duration_rejected():
    with pytest.raises(ValueError):
        EventInterval(3.0, 3.0)
    with pytest.raises(ValueError):
        EventInterval(5.0, 2.0)


def test_touching_intervals_do_not_overlap():
    assert overlap(0, 5, 5, 10) == 0.0
    assert iou(0, 5, 5, 10) == 0.0


def test_iou_values():
    assert iou(0, 10, 0, 10) == pytest.approx(1.0)
    assert iou(0, 10, 5, 15) == pytest.approx(5.0 / 15.0)
    assert iou(0, 4, 6, 10) == 0.0


def test_matching_is_one_to_one():
    true = [(0, 10), (20, 30)]
    pred = [(0, 10), (0, 10)]
    matches, ut, up = match_events(true, pred, iou_threshold=0.3)
    assert len(matches) == 1
    assert ut == [1]
    assert len(up) == 1


def test_matching_requires_threshold():
    matches, ut, up = match_events([(0, 10)], [(8, 20)], iou_threshold=0.5)
    assert matches == []
