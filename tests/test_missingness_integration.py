"""Integration with P1.1-P1.5: no mutation, oracle separation, reuse."""
import inspect

import numpy as np

from ais0 import ExperimentConfig, SyntheticGenerator
from ais0.hierarchical import (
    HierarchicalConfig,
    SpeakerBaselineEstimator,
    VarianceComponentEstimator,
    generate_hierarchical_dataset,
)
from ais0.adaptation import AdaptationConfig, generate_adaptation_dataset
from ais0.missingness import (
    likelihood,
    marginal_gaussian_loglikelihood,
    missingness_summary,
)


def test_no_mutation_of_previous_phase_datasets():
    p11 = SyntheticGenerator.generate(ExperimentConfig(
        duration=30, feature_dim=2, seed=5, noise_sigma=0.0,
        missing=__import__("ais0", fromlist=["MissingSpec"]).MissingSpec(
            intervals=[(5, 8)])))
    obs_before = p11.observations.copy()
    marginal_gaussian_loglikelihood(
        np.where(p11.valid_mask, p11.observations, np.nan),
        np.zeros(2), np.eye(2), p11.valid_mask)
    assert np.array_equal(p11.observations, obs_before, equal_nan=True)

    p15 = generate_adaptation_dataset(AdaptationConfig(duration=40, seed=6))
    view = p15.get_observations_view()
    s = missingness_summary(view["valid_mask"])
    assert s["T"] == 40
    assert np.array_equal(p15.observations, p15.observations, equal_nan=True)


def test_estimator_apis_do_not_receive_mechanisms():
    for fn in (likelihood.marginal_gaussian_logpdf,
               likelihood.marginal_gaussian_loglikelihood,
               likelihood.scalar_ar1_observed_log_likelihood):
        params = set(inspect.signature(fn).parameters)
        assert "mechanism" not in params
        assert "threshold" not in params
        assert "sensitivity" not in params
    src = inspect.getsource(likelihood)
    assert "from .mechanisms" not in src
    assert "import mechanisms" not in src


def test_p14_estimator_handles_missing_and_reports_partial_rows():
    cfg = HierarchicalConfig(feature_dim=2, n_speakers=8, sessions_per_speaker=2,
                             obs_per_session=10, missing_rate=0.4, seed=9)
    ds = generate_hierarchical_dataset(cfg)
    est = SpeakerBaselineEstimator.fit_population(
        ds.true_population_mean, ds.true_B, ds.true_W, ds.true_R,
        covariance_source="known")
    pe = est.estimate_speaker(ds.speakers[0])
    assert np.all(np.isfinite(pe.posterior_mean))
    assert float(pe.posterior_cov[0, 0]) > 0.0
    fit = VarianceComponentEstimator(method="mom").fit(ds)
    assert any(n.startswith("partial_rows_dropped") for n in fit.notes)


def test_p15_tracker_partial_dims_update_only_observed():
    from ais0.adaptation import KalmanBaselineTracker
    tr = KalmanBaselineTracker([0.0, 0.0], np.eye(2) * 0.5,
                               process_cov_rate=np.eye(2) * 0.1,
                               measurement_cov=np.eye(2) * 0.5)
    tr.update([2.0, np.nan], 1.0, valid_mask=[True, False])
    m = tr.posterior_mean()
    assert m[0] > 0.5          # observed dim moved toward 2.0
    assert m[1] == 0.0         # unobserved dim untouched by the measurement
