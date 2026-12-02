"""Probabilistic persistence: filtering vs smoothing, missing data, validation."""
import numpy as np
import pytest

from ais0.events import TwoStateHMM


def _stream(seed=0, T=120, on=40, off=90, amp=4.0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 1.0, T)
    y[on:off] += amp
    return y, on, off


def test_smoothed_probability_tracks_event():
    hmm = TwoStateHMM(mu0=0.0, mu1=4.0, sigma=1.0)
    y, on, off = _stream()
    sp = hmm.smooth_probs(y)[:, 1]
    assert sp[on + 5: off - 5].mean() > 0.9
    assert np.concatenate([sp[:on - 5], sp[off + 5:]]).mean() < 0.1


def test_online_filter_lags_smoother():
    hmm = TwoStateHMM(mu0=0.0, mu1=4.0, sigma=1.0, p_on=0.05, p_off=0.2)
    y, on, off = _stream()
    fp = hmm.filter_probs(y)[:, 1]
    sp = hmm.smooth_probs(y)[:, 1]
    f_on = TwoStateHMM.prob_intervals(fp, 0.5)
    s_on = TwoStateHMM.prob_intervals(sp, 0.5)
    assert f_on and s_on
    assert f_on[0][0] >= s_on[0][0]  # the causal estimate cannot start earlier


def test_missing_does_not_force_a_decision():
    hmm = TwoStateHMM(mu0=0.0, mu1=4.0, sigma=1.0)
    y, on, off = _stream()
    mask = np.ones_like(y, dtype=bool)
    mask[on + 10: on + 20] = False
    sp = hmm.smooth_probs(y, mask)[:, 1]
    assert np.all(np.isfinite(sp))


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        TwoStateHMM(sigma=0.0)
    with pytest.raises(ValueError):
        TwoStateHMM(p_on=1.5)
