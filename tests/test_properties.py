"""H5: randomised + property-based invariant checking.

The numpy-driven tests ALWAYS run. The hypothesis test is skipped explicitly
when the optional dependency is absent -- a module-level importorskip would
wrongly skip the always-on tests too (N2).
"""
import numpy as np
import pytest

from ais0 import (
    EVENT_SHAPES,
    ChannelSpec,
    DriftSpec,
    EventSpec,
    ExperimentConfig,
    MissingSpec,
    StepSpec,
    SyntheticGenerator,
)

try:
    from hypothesis import HealthCheck, given, settings, strategies as st
    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False


def _assert_contract(ds):
    gt, m = ds.ground_truth, ds.valid_mask
    T, d = ds.observations.shape
    for arr in (gt.theta, gt.b, gt.u, gt.c, gt.epsilon, gt.y_pre_mask,
                ds.observations, ds.valid_mask):
        assert arr.shape == (T, d)
    assert ds.timestamps.shape == (T,)
    assert np.array_equal(np.isnan(ds.observations), ~m)
    assert np.all(np.isfinite(gt.y_pre_mask))
    assert np.allclose(ds.observations[m], gt.y_pre_mask[m])
    assert ds.validate()


def _random_cfg(rng):
    T = int(rng.integers(1, 40))
    d = int(rng.integers(1, 4))

    def span():
        a = int(rng.integers(0, T + 1))
        return a, int(rng.integers(a, T + 1))

    def vec():
        return rng.normal(size=d).tolist()

    s0, s1 = span()
    d0, d1 = span()
    events = []
    for _ in range(int(rng.integers(0, 4))):
        e0, e1 = span()
        events.append(EventSpec(e0, e1, vec(), shape=str(rng.choice(list(EVENT_SHAPES)))))
    channels = []
    for _ in range(int(rng.integers(0, 3))):
        c0, c1 = span()
        channels.append(ChannelSpec(c0, vec(), t_restore=c1))
    return ExperimentConfig(
        duration=T, feature_dim=d, dt=float(rng.uniform(0.05, 3.0)),
        seed=int(rng.integers(0, 2 ** 31 - 1)),
        noise_sigma=float(rng.choice([0.0, 0.1, 0.7])),
        identity_value=vec(), baseline_value=vec(),
        step=StepSpec(s0, vec(), t_restore=s1),
        drift=DriftSpec(d0, vec(), t_stop=d1),
        events=events, channel_changes=channels,
        missing=MissingSpec(
            intervals=[span() for _ in range(int(rng.integers(0, 3)))],
            samples=[int(rng.integers(0, T)) for _ in range(int(rng.integers(0, 3)))],
            elements=[(int(rng.integers(0, T)), int(rng.integers(0, d)))
                      for _ in range(int(rng.integers(0, 4)))]))


def test_randomised_configs_roundtrip():
    rng = np.random.default_rng(20261128)
    for _ in range(80):
        cfg = _random_cfg(rng)
        ds = SyntheticGenerator.generate(cfg)
        _assert_contract(ds)
        again = SyntheticGenerator.generate(cfg)
        assert np.array_equal(ds.observations, again.observations, equal_nan=True)
        assert ds.metadata == again.metadata


def test_randomised_timestamps():
    rng = np.random.default_rng(7)
    for _ in range(25):
        T = int(rng.integers(2, 30))
        dt = float(rng.uniform(0.01, 2.0))
        ds = SyntheticGenerator.generate(ExperimentConfig(duration=T, feature_dim=1, dt=dt))
        assert np.allclose(np.diff(ds.timestamps), dt)
        assert ds.timestamps[0] == 0.0


@pytest.mark.skipif(not _HAS_HYPOTHESIS, reason="hypothesis not installed")
def test_observation_contract_property():
    @settings(max_examples=50, deadline=None,
              suppress_health_check=[HealthCheck.too_slow])
    @given(
        T=st.integers(1, 40),
        d=st.integers(1, 4),
        dt=st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False),
        seed=st.integers(0, 2 ** 31 - 1),
        sigma=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        data=st.data(),
    )
    def check(T, d, dt, seed, sigma, data):
        t0 = data.draw(st.integers(0, T))
        t1 = data.draw(st.integers(t0, T))
        amp = data.draw(st.lists(st.floats(-5, 5, allow_nan=False, allow_infinity=False),
                                 min_size=d, max_size=d))
        shape = data.draw(st.sampled_from(EVENT_SHAPES))
        m0 = data.draw(st.integers(0, T))
        m1 = data.draw(st.integers(m0, T))
        _assert_contract(SyntheticGenerator.generate(ExperimentConfig(
            duration=T, feature_dim=d, dt=dt, seed=seed, noise_sigma=sigma,
            events=[EventSpec(t0, t1, amp, shape=shape)],
            missing=MissingSpec(intervals=[(m0, m1)]))))

    check()
