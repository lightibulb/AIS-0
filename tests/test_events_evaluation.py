"""Segmentation metrics on known intervals (independent hand-computed values)."""

from ais0.events import candidate_vs_confirmed, evaluate_segmentation


def test_perfect_segmentation():
    m = evaluate_segmentation([(10, 20)], [(10, 20)], T=40)
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0
    assert m["mae_onset"] == 0.0 and m["mae_offset"] == 0.0


def test_missed_and_false_events():
    m = evaluate_segmentation([(10, 20)], [(30, 35)], T=40, iou_threshold=0.1)
    assert m["tp"] == 0 and m["fp"] == 1 and m["fn"] == 1
    assert m["recall"] == 0.0


def test_fragmentation_counted():
    m = evaluate_segmentation([(10, 30)], [(10, 18), (20, 30)], T=40,
                              iou_threshold=0.1)
    assert m["fragmentation"] == 2


def test_candidate_confirmed_separation():
    d = candidate_vs_confirmed([5.0, 50.0], [(4.0, 20.0)], [(5, 20)], tolerance=2)
    assert d["n_candidates"] == 2
    assert d["candidates_near_true"] == 1
    assert d["false_candidates"] == 1
    assert d["n_confirmed"] == 1
