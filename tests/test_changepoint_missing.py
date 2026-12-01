"""Missingness / quality integration with P1.6 semantics."""
import numpy as np
import pytest
from ais0.changepoint import ar1_observed_conditional_logliks, sequential_llr
from ais0.changepoint.predictive import gaussian_mean_shift_increment


def test_missing_entry_gives_zero_increment():
    y = np.array([0.5, np.nan, 0.7])
    mask = np.array([True, False, True])
    ell = sequential_llr(y, mask, lambda t: gaussian_mean_shift_increment(y[t], 0, 1, 1))
    assert ell[1] == 0.0


def test_fully_missing_gives_zero_total():
    mask = np.zeros(2, dtype=bool)
    idx, ll = ar1_observed_conditional_logliks(np.zeros(2), mask, 0.5, 1.0)
    assert idx.size == 0 and ll.sum() == 0.0


def test_partial_nan_at_observed_rejected():
    y = np.array([np.nan, 1.0])
    mask = np.array([True, True])
    with pytest.raises(ValueError):
        ar1_observed_conditional_logliks(y, mask, 0.5, 1.0)
