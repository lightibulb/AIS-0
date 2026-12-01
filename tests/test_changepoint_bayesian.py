"""Bayesian comparator: posterior is a probability, hazard effect, causality."""
import numpy as np
import pytest
from ais0.changepoint import BayesianOnlineChangePoint


def test_cp_prob_is_a_probability():
    bo = BayesianOnlineChangePoint(obs_var=1.0, prior_mean=0.0, prior_var=10.0, hazard=0.01)
    for x in np.random.default_rng(0).standard_normal(50):
        p = bo.update(x)
        assert 0.0 <= p <= 1.0


def test_change_raises_cp_probability():
    rng = np.random.default_rng(1)
    y = np.concatenate([rng.standard_normal(100), rng.standard_normal(100) + 3.0])
    bo = BayesianOnlineChangePoint(obs_var=1.0, prior_mean=0.0, prior_var=10.0, hazard=0.02)
    pre = max(bo.update(x) for x in y[:80])
    for x in y[80:]:
        bo.update(x)
    post = max(bo.cp_prob[95:130])
    assert post > pre


def test_invalid_hazard():
    with pytest.raises(ValueError):
        BayesianOnlineChangePoint(1.0, 0.0, 10.0, hazard=0.0)
