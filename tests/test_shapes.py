"""H1: peak-normalised, strictly positive shape grids."""
import numpy as np
import pytest

from ais0 import EVENT_SHAPES, EventSpec, ExperimentConfig, SyntheticGenerator


def _weights(shape, n, amp=3.0):
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=n + 4, feature_dim=1, events=[EventSpec(2, 2 + n, [amp], shape=shape)]))
    return ds.ground_truth.u[2:2 + n, 0]


@pytest.mark.parametrize("shape", EVENT_SHAPES)
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 13])
def test_peak_equals_amplitude_and_support_is_full(shape, n):
    w = _weights(shape, n)
    assert w.size == n
    assert w.max() == pytest.approx(3.0)
    assert np.all(w > 0.0)
    assert np.all(w <= 3.0 + 1e-12)


@pytest.mark.parametrize("n", list(range(1, 13)))
def test_triangle_is_symmetric(n):
    w = _weights("triangle", n)
    assert np.allclose(w, w[::-1])


def test_triangle_small_cases():
    assert np.allclose(_weights("triangle", 1), [3.0])
    assert np.allclose(_weights("triangle", 2), [3.0, 3.0])
    assert np.allclose(_weights("triangle", 3), [1.5, 3.0, 1.5])
    assert np.allclose(_weights("triangle", 4), [1.5, 3.0, 3.0, 1.5])


def test_ramp_is_monotone_and_reaches_peak():
    for n in range(1, 10):
        w = _weights("ramp", n)
        assert w[-1] == pytest.approx(3.0)
        if n > 1:
            assert np.all(np.diff(w) > 0)
    assert np.allclose(_weights("ramp", 1), [3.0])
    assert np.allclose(_weights("ramp", 2), [1.5, 3.0])


def test_rect_is_flat():
    assert np.allclose(_weights("rect", 7), np.full(7, 3.0))


def test_negative_amplitude_peak_magnitude():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=10, feature_dim=1, events=[EventSpec(1, 6, [-4.0], shape="triangle")]))
    assert ds.ground_truth.events[0]["peak_magnitude"] == pytest.approx([4.0])
    assert ds.ground_truth.u.min() == pytest.approx(-4.0)


def test_shapes_superpose():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=10, feature_dim=1,
        events=[EventSpec(2, 6, [1.0], shape="rect"), EventSpec(4, 8, [2.0], shape="rect")]))
    u = ds.ground_truth.u[:, 0]
    assert u[2] == 1.0 and u[4] == 3.0 and u[5] == 3.0 and u[6] == 2.0
