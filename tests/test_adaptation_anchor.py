"""Anchor/tracker separation, candidate promotion/rejection, no mutation."""
import numpy as np
import pytest

from ais0 import ExperimentConfig, SyntheticGenerator
from ais0.adaptation import (
    AdaptationConfig,
    AnchorTracker,
    CandidateManager,
    EMABaselineTracker,
    HuberInfluenceGate,
    KalmanBaselineTracker,
    generate_adaptation_dataset,
)
from ais0.config import EventSpec, StepSpec
from ais0.hierarchical import HierarchicalConfig, generate_hierarchical_dataset


def _anchor(**mkw):
    return AnchorTracker(
        KalmanBaselineTracker([1.0], [[0.25]], process_cov_rate=[[1e-4]],
                              measurement_cov=[[0.25]]),
        EMABaselineTracker([1.0], 20.0),
        gate_anchor=HuberInfluenceGate(1.0),
        candidate_manager=CandidateManager(**mkw) if mkw else None,
        max_promotion_step=1.0)


def _run(at, ds, stop=None):
    v = ds.get_observations_view()
    T = ds.observations.shape[0] if stop is None else int(stop)
    for t in range(T):
        at.update(v["observations"][t], float(t),
                  measurement_cov=v["measurement_covariances"][t],
                  valid_mask=v["valid_mask"][t])


def test_anchor_and_fast_must_be_distinct():
    tr = EMABaselineTracker([1.0], 20.0)
    with pytest.raises(ValueError):
        AnchorTracker(tr, tr)


def test_anchor_protects_against_event_fast_absorbs():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=700, seed=1, b0=[1.0], b_mean=[1.0], b_stationary_cov=[[0.0]],
        events=[EventSpec(300, 340, [3.0])]))
    at = _anchor()
    _run(at, ds, stop=360)   # compare just AFTER the event, before fast recovery
    cmp = at.compare_tracks()
    assert abs(cmp["fast_mean"][0] - 1.0) > abs(cmp["anchor_mean"][0] - 1.0)
    assert cmp["divergence_l2"] >= 0.0


def test_candidate_promotes_persistent_shift():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=900, seed=2, b0=[1.0], b_mean=[1.0], b_stationary_cov=[[0.0]],
        baseline_step=StepSpec(200, [2.0])))
    at = _anchor(probation_time=50.0, min_effective_info=15.0, max_probation_time=300.0)
    assert at.candidate_baseline() is None
    _run(at, ds)
    promos = [e for e in at.manager.history if e.kind == "promoted"]
    assert len(promos) == 1
    assert promos[0].t >= 250.0
    assert at.promotions[0]["delta_norm"] <= 1.0 + 1e-12


def test_candidate_rejects_short_temporary_event():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=900, seed=3, b0=[1.0], b_mean=[1.0], b_stationary_cov=[[0.0]],
        events=[EventSpec(200, 220, [3.0])]))
    at = _anchor(probation_time=50.0, min_effective_info=15.0, max_probation_time=200.0)
    _run(at, ds)
    assert not any(e.kind == "promoted" for e in at.manager.history)
    assert any(e.kind == "rejected" for e in at.manager.history)


def test_long_event_can_false_promote_documented_limit():
    ds = generate_adaptation_dataset(AdaptationConfig(
        duration=900, seed=4, b0=[1.0], b_mean=[1.0], b_stationary_cov=[[0.0]],
        events=[EventSpec(200, 450, [3.0])]))
    at = _anchor(probation_time=50.0, min_effective_info=15.0, max_probation_time=300.0)
    _run(at, ds)
    assert any(e.kind == "promoted" for e in at.manager.history)


def test_no_mutation_of_p11_and_p14_datasets():
    p11 = SyntheticGenerator.generate(ExperimentConfig(duration=30, feature_dim=1,
                                                       seed=5, noise_sigma=0.1))
    before = p11.observations.copy()
    view = p11.get_observations()
    tr = EMABaselineTracker([0.0], 10.0)
    for t in range(30):
        tr.update(view["observations"][t], float(t), valid_mask=view["valid_mask"][t])
    assert np.array_equal(p11.observations, before, equal_nan=True)
    p14 = generate_hierarchical_dataset(HierarchicalConfig(
        feature_dim=1, n_speakers=3, sessions_per_speaker=2, obs_per_session=10, seed=6))
    sess_before = p14.speakers[0].sessions[0].copy()
    tr2 = EMABaselineTracker([0.0], 10.0)
    y = p14.speakers[0].sessions[0]
    m = p14.speakers[0].valid_masks[0]
    for t in range(y.shape[0]):
        tr2.update(y[t], float(t), valid_mask=m[t])
    assert np.array_equal(p14.speakers[0].sessions[0], sess_before, equal_nan=True)


def test_candidate_effective_info_ignores_missing_trigger_feature():
    manager = CandidateManager(
        probation_time=2.0, min_effective_info=99.0,
        max_probation_time=2.0, correlation_phi=0.8,
    )
    P = np.zeros((2, 2))
    R = np.eye(2)
    created = manager.observe(0.0, [5.0, 0.0], [0.0, 0.0], P, R)
    assert created is not None and created.kind == "created"
    manager.observe(1.0, [np.nan, 1.0], [0.0, 0.0], P, R,
                    valid_mask=[False, True])
    event = manager.observe(3.0, [np.nan, 1.0], [0.0, 0.0], P, R,
                            valid_mask=[False, True])
    assert event is not None and event.kind == "rejected"
    assert event.n_obs == 3
    assert event.n_eff == pytest.approx(1.0)


def test_candidate_effective_info_uses_irregular_informative_times():
    manager = CandidateManager(
        probation_time=2.0, min_effective_info=99.0,
        max_probation_time=2.0, correlation_phi=0.8, nominal_dt=1.0,
    )
    P = np.zeros((1, 1))
    R = np.eye(1)
    manager.observe(0.0, [5.0], [0.0], P, R)
    manager.observe(1.0, [5.0], [0.0], P, R)
    event = manager.observe(4.0, [5.0], [0.0], P, R)
    C = np.array([
        [1.0, 0.8, 0.8 ** 4],
        [0.8, 1.0, 0.8 ** 3],
        [0.8 ** 4, 0.8 ** 3, 1.0],
    ])
    expected_n_eff = 9.0 / np.sum(C)
    assert event is not None and event.kind == "rejected"
    assert event.n_eff == pytest.approx(expected_n_eff, rel=1e-12)


def test_candidate_manager_validation():
    with pytest.raises(ValueError):
        CandidateManager(probation_time=0.0)
    with pytest.raises(ValueError):
        CandidateManager(persistence_fraction=1.5)
    with pytest.raises(ValueError):
        CandidateManager(max_probation_time=10.0, probation_time=50.0)
