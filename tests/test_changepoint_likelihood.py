"""Likelihood correctness against independent references."""
import numpy as np
import pytest
from ais0.changepoint import (
    ar1_observed_conditional_logliks, gaussian_mean_shift_increment,
    iid_gaussian_loglik,
)
from ais0.missingness import scalar_ar1_observed_log_likelihood


def test_gaussian_increment_analytic():
    # log p1/p0 for y, N(mu0,v) vs N(mu1,v)
    y, mu0, mu1, v = 1.3, 0.0, 1.0, 2.0
    expect = -0.5 * ((y - mu1) ** 2 - (y - mu0) ** 2) / v
    assert gaussian_mean_shift_increment(y, mu0, mu1, v) == pytest.approx(expect)


def test_increment_drift_direction():
    rng = np.random.default_rng(0)
    mu0, mu1, v = 0.0, 1.0, 1.0
    y0 = rng.normal(mu0, 1.0, 20000)
    y1 = rng.normal(mu1, 1.0, 20000)
    e0 = np.mean([gaussian_mean_shift_increment(x, mu0, mu1, v) for x in y0])
    e1 = np.mean([gaussian_mean_shift_increment(x, mu0, mu1, v) for x in y1])
    assert e0 < 0 < e1   # down under H0, up under H1


def test_ar1_conditional_matches_p16_factorisation():
    rng = np.random.default_rng(1)
    from ais0.temporal import ScalarAR1
    proc = ScalarAR1(phi=0.6, stationary_variance=1.0)
    y = proc.sample(120, rng)
    mask = np.ones(120, dtype=bool)
    mask[30:50] = False
    idx, ll = ar1_observed_conditional_logliks(y, mask, 0.6, 1.0)
    total = float(ll.sum())
    ref = scalar_ar1_observed_log_likelihood(y, mask, 0.6, 1.0)["log_likelihood"]
    assert total == pytest.approx(ref, abs=1e-8)


def test_iid_loglik_empty_mask_is_zero():
    y = np.array([np.nan, np.nan])
    assert iid_gaussian_loglik(y, np.zeros(2, dtype=bool), 0.0, 1.0) == 0.0


def test_mask_dtype_rejected():
    with pytest.raises(ValueError):
        iid_gaussian_loglik(np.zeros(3), np.ones(3), 0.0, 1.0)  # float mask

def test_iid_loglik_rejects_nonfinite_observed():
    """Audit H4: never silently return NaN."""
    y = np.array([1.0, np.nan])
    m = np.array([True, True])
    with pytest.raises(ValueError):
        iid_gaussian_loglik(y, m, 0.0, 1.0)


def test_iid_loglik_validates_params_before_empty_return():
    m = np.zeros(2, dtype=bool)
    y = np.array([np.nan, np.nan])
    for mu, var in ((0.0, 0.0), (0.0, float("nan")), (float("nan"), 1.0)):
        with pytest.raises(ValueError):
            iid_gaussian_loglik(y, m, mu, var)
