"""GLR candidate handling, min segment, and non-negativity."""
import numpy as np
from ais0.changepoint import glr_mean_shift_trajectory, glr_variance_change_trajectory


def test_glr_zero_on_exact_null_mean():
    y = np.zeros(50)
    G = glr_mean_shift_trajectory(y, np.ones(50, bool), 0.0, 1.0)
    assert np.allclose(G, 0.0)


def test_glr_nonnegative_and_rises_on_shift():
    y = np.concatenate([np.zeros(60), np.full(60, 2.0)])
    G = glr_mean_shift_trajectory(y, np.ones(120, bool), 0.0, 1.0, min_seg=2, max_window=60)
    assert np.all(G >= 0.0)
    assert G[-1] > G[30]


def test_glr_min_segment_respected():
    y = np.array([0.0, 10.0])  # single large point
    G = glr_mean_shift_trajectory(y, np.ones(2, bool), 0.0, 1.0, min_seg=2)
    # with min_seg=2 the segment needs 2 observed points; at t=1 segment [0,1] has mean 5
    assert G[1] >= 0.0


def test_glr_variance_nonnegative():
    y = np.concatenate([np.random.default_rng(0).standard_normal(60),
                        np.random.default_rng(1).standard_normal(60) * 3.0])
    G = glr_variance_change_trajectory(y, np.ones(120, bool), 0.0, 1.0, min_seg=2)
    assert np.all(G >= 0.0)
    assert G.max() > 1.0

def test_min_seg_actually_blocks_short_segments():
    """Audit M14: the old test only asserted G[1] >= 0 (trivially true)."""
    y = np.array([0.0, 10.0])
    m = np.ones(2, bool)
    g2 = glr_mean_shift_trajectory(y, m, 0.0, 1.0, min_seg=2)
    g3 = glr_mean_shift_trajectory(y, m, 0.0, 1.0, min_seg=3)
    assert g2[1] == 25.0          # n=2, ybar=5 -> 2*25/(2*1)
    assert np.allclose(g3, 0.0)   # no segment of length >= 3 exists


def test_glr_rejects_invalid_parameters_and_nonfinite_observed():
    import pytest
    y = np.zeros(4)
    m = np.ones(4, bool)
    for kw in ({"min_seg": 0}, {"max_window": 0}, {"var": 0.0}, {"var": float("nan")}):
        base = dict(min_seg=2, max_window=10, var=1.0)
        base.update(kw)
        with pytest.raises(ValueError):
            glr_mean_shift_trajectory(y, m, 0.0, **base)
    bad = np.array([0.0, np.nan, 0.0, 0.0])
    with pytest.raises(ValueError):
        glr_mean_shift_trajectory(bad, m, 0.0, 1.0)
    masked = m.copy()
    masked[1] = False
    assert np.all(np.isfinite(glr_mean_shift_trajectory(bad, masked, 0.0, 1.0)))
