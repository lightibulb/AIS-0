"""Fisher-information accounting for partial observations."""
import numpy as np
import pytest

from ais0.missingness import (
    gaussian_observation_information,
    information_loss_ratio,
    information_trace,
)


def test_information_closed_forms():
    I_full = gaussian_observation_information(np.eye(2), np.eye(2))
    assert np.allclose(I_full, np.eye(2))
    I_part = gaussian_observation_information(np.eye(2), np.eye(2), observed_dims=[0])
    assert np.allclose(I_part, np.diag([1.0, 0.0]))
    R = np.diag([1.0, 4.0])
    assert information_trace(np.eye(2), R) == pytest.approx(1.25)
    assert information_trace(np.eye(2), R, observed_dims=[1]) == pytest.approx(0.25)


def test_information_matches_inverse_reference():
    rng = np.random.default_rng(0)
    H = rng.normal(size=(3, 2))
    A = rng.normal(size=(3, 3))
    R = A @ A.T + np.eye(3)
    got = gaussian_observation_information(H, R, observed_dims=[0, 2])
    H_O = H[[0, 2], :]
    ref = H_O.T @ np.linalg.inv(R[np.ix_([0, 2], [0, 2])]) @ H_O
    assert np.allclose(got, ref, atol=1e-10)


def test_empty_observed_subset_zero_information():
    Z = gaussian_observation_information(np.eye(2), np.eye(2), observed_dims=[])
    assert np.allclose(Z, 0.0)


def test_information_loss_ratio():
    If = gaussian_observation_information(np.eye(2), np.eye(2))
    Ip = gaussian_observation_information(np.eye(2), np.eye(2), observed_dims=[0])
    assert information_loss_ratio(If, Ip) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        information_loss_ratio(Ip, If)

def test_information_rejects_duplicate_and_float_indices():
    """Audit C8: duplicates double-counted information; floats were truncated."""
    H, R = np.eye(2), np.eye(2)
    with pytest.raises(ValueError):
        gaussian_observation_information(H, R, observed_dims=[0, 0])
    with pytest.raises(ValueError):
        gaussian_observation_information(H, R, observed_dims=[0.9])
