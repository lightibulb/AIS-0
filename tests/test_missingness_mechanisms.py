"""Mask generation: rates, independence structure, reproducibility, validation."""
import numpy as np
import pytest

from ais0.missingness import (
    logistic,
    mar_quality_mask,
    mcar_mask,
    mnar_clip_mask,
    mnar_soft_mask,
)


def test_mcar_rate_and_reproducibility():
    rng = np.random.default_rng(0)
    m = mcar_mask((20000, 1), 0.3, rng)
    assert abs(float(1.0 - m.mean()) - 0.3) < 0.02
    a = mcar_mask((50, 3), 0.4, np.random.default_rng(7))
    b = mcar_mask((50, 3), 0.4, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_mcar_independent_of_values():
    rng = np.random.default_rng(1)
    y = rng.standard_normal((20000, 1))
    m = mcar_mask((20000, 1), 0.5, rng)
    corr = np.corrcoef(y[:, 0], m[:, 0].astype(float))[0, 1]
    assert abs(corr) < 0.02


def test_mar_depends_on_quality_only():
    rng = np.random.default_rng(2)
    T = 30000
    q = rng.random(T)
    y_extra = rng.standard_normal(T)   # unobserved-by-mechanism variable
    m = mar_quality_mask(q, 0.5, 4.0, 1, rng)[:, 0]
    lo = q < 0.25
    hi = q > 0.75
    assert (1 - m[lo].mean()) > (1 - m[hi].mean()) + 0.3
    strat = (q > 0.45) & (q < 0.55)
    corr = np.corrcoef(y_extra[strat], m[strat].astype(float))[0, 1]
    assert abs(corr) < 0.05


def test_mnar_clip_properties():
    rng = np.random.default_rng(3)
    y = rng.standard_normal((20000,))
    m = mnar_clip_mask(y, 1.5)
    assert np.all(np.abs(y[m]) <= 1.5)
    assert np.all(~m[np.abs(y) > 1.5])
    expect = 1.0 - float(np.mean(np.abs(y) <= 1.5))
    assert abs(float(1 - m.mean()) - expect) < 1e-12


def test_mnar_soft_and_logistic():
    rng = np.random.default_rng(4)
    y = rng.standard_normal((10000,))
    m = mnar_soft_mask(y, 1.0, 5.0, rng)
    extreme = np.abs(y) > 2.0
    central = np.abs(y) < 0.2
    assert (1 - m[extreme].mean()) > (1 - m[central].mean()) + 0.3
    assert logistic(0.0) == pytest.approx(0.5)
    assert logistic(1000.0) <= 1.0 and logistic(-1000.0) >= 0.0


def test_mechanism_validation():
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError):
        mcar_mask((10,), 1.0, rng)
    with pytest.raises(ValueError):
        mcar_mask((10,), -0.1, rng)
    with pytest.raises(ValueError):
        mar_quality_mask([1.5], 0.5, 1.0, 1, rng)
    with pytest.raises(ValueError):
        mar_quality_mask([0.5], 0.5, -1.0, 1, rng)
    with pytest.raises(ValueError):
        mnar_clip_mask([np.nan], 1.0)
    with pytest.raises(ValueError):
        mnar_clip_mask([0.5], 0.0)
