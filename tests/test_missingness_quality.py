"""Quality -> covariance mapping: endpoints, monotonicity, validation."""
import numpy as np
import pytest

from ais0.missingness import quality_to_covariance, sample_quality


def test_quality_endpoints_and_monotonicity():
    Rmin = np.eye(2) * 0.5
    Rextra = np.eye(2) * 2.0
    assert np.allclose(quality_to_covariance(1.0, Rmin, Rextra), Rmin)
    assert np.allclose(quality_to_covariance(0.0, Rmin, Rextra), Rmin + Rextra)
    ts = np.trace(quality_to_covariance(np.array([0.0, 0.5, 1.0]), Rmin, Rextra),
                  axis1=1, axis2=2)
    assert ts[0] > ts[1] > ts[2]


def test_quality_vector_shapes_and_validation():
    Rt = quality_to_covariance(np.array([0.2, 0.8]), np.eye(2), np.eye(2))
    assert Rt.shape == (2, 2, 2)
    with pytest.raises(ValueError):
        quality_to_covariance(1.5, np.eye(1), np.eye(1))
    with pytest.raises(ValueError):
        quality_to_covariance(0.5, np.zeros((1, 1)), np.eye(1))
    with pytest.raises(ValueError):
        quality_to_covariance(np.array([0.5, np.nan]), np.eye(1), np.eye(1))


def test_sample_quality_bounds():
    q = sample_quality(1000, np.random.default_rng(1))
    assert q.shape == (1000,) and np.all((q > 0) & (q < 1))
    with pytest.raises(ValueError):
        sample_quality(0, np.random.default_rng(1))
