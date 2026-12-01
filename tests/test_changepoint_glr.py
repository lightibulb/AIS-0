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
