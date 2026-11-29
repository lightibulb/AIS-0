"""Tests for P1.4 hierarchical model, dataset generation, and reproducibility."""
import numpy as np

from ais0 import ExperimentConfig, SyntheticGenerator
from ais0.hierarchical import (
    HierarchicalConfig,
    generate_hierarchical_dataset,
)


def test_scalar_and_multivariate_generation_shapes():
    c1 = HierarchicalConfig(feature_dim=1, n_speakers=6, sessions_per_speaker=3, obs_per_session=5, seed=11)
    ds1 = generate_hierarchical_dataset(c1)
    assert ds1.n_speakers == 6
    assert ds1.speakers[0].sessions[0].shape == (5, 1)

    c2 = HierarchicalConfig(feature_dim=3, n_speakers=4, sessions_per_speaker=2, obs_per_session=7, seed=12)
    ds2 = generate_hierarchical_dataset(c2)
    assert ds2.feature_dim == 3
    assert ds2.speakers[1].sessions[0].shape == (7, 3)


def test_reproducibility_and_no_mutation_of_p11():
    cfg_p11 = ExperimentConfig(duration=12, feature_dim=2, seed=5, noise_sigma=0.0, identity_value=[1.0, -1.0])
    ds_p11 = SyntheticGenerator.generate(cfg_p11)
    obs_before = ds_p11.observations.copy()

    hc = HierarchicalConfig(feature_dim=2, n_speakers=5, sessions_per_speaker=3, obs_per_session=4, seed=99)
    a = generate_hierarchical_dataset(hc)
    b = generate_hierarchical_dataset(hc)
    assert np.allclose(a.speakers[0].sessions[0], b.speakers[0].sessions[0])
    assert np.array_equal(ds_p11.observations, obs_before, equal_nan=True)


def test_missing_observations_masked_properly():
    hc = HierarchicalConfig(
        feature_dim=2, n_speakers=3, sessions_per_speaker=2, obs_per_session=20,
        missing_rate=0.25, seed=21,
    )
    ds = generate_hierarchical_dataset(hc)
    y0 = ds.speakers[0].sessions[0]
    m0 = ds.speakers[0].valid_masks[0]
    assert np.array_equal(np.isnan(y0), ~m0)
    assert np.any(~m0)
