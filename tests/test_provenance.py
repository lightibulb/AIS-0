"""C3 / H4 / M5: defensive copy, metadata split, locked views, fingerprints."""
import json

import numpy as np
import pytest

from ais0 import EventSpec, ExperimentConfig, SyntheticGenerator
from ais0.provenance import config_fingerprint


def _cfg(**kw):
    base = dict(duration=12, feature_dim=2, seed=1, noise_sigma=0.2,
                identity_value=[1.0, 2.0], events=[EventSpec(2, 6, [1.5, -0.5])])
    base.update(kw)
    return ExperimentConfig(**base)


def test_generate_does_not_alias_caller_config():
    cfg = _cfg()
    ds = SyntheticGenerator.generate(cfg)
    assert ds.provenance["config"] is not cfg
    cfg.seed = 999
    cfg.events[0].amplitude[0] = 42.0
    assert ds.provenance["config"].seed == 1
    assert ds.provenance["config"].events[0].amplitude[0] == 1.5
    assert ds.metadata["seed"] == 1


def test_sweep_provenance_stays_consistent():
    cfg = _cfg()
    runs = []
    for seed in (1, 2, 3):
        cfg.seed = seed
        runs.append(SyntheticGenerator.generate(cfg))
    for seed, ds in zip((1, 2, 3), runs):
        assert ds.metadata["seed"] == seed
        assert ds.provenance["config"].seed == seed
        assert ds.metadata["config_hash"] == ds.provenance["config_hash"]


def test_public_metadata_carries_no_generative_payload():
    ds = SyntheticGenerator.generate(_cfg())
    assert "config" not in ds.metadata
    blob = json.dumps(ds.metadata, sort_keys=True, default=str)
    for token in ("amplitude", "magnitude", "offset", "identity_value",
                  "baseline_value", "rate", "events"):
        assert token not in blob


def test_metadata_is_deterministic_and_versioned():
    a = SyntheticGenerator.generate(_cfg())
    b = SyntheticGenerator.generate(_cfg())
    assert a.metadata == b.metadata
    assert a.metadata["versions"]["numpy"] == np.__version__
    assert a.metadata["record_schema_version"] == 2
    assert a.metadata["bit_generator"]
    assert "generated_utc" in a.provenance


def test_hash_stable_and_sensitive():
    c1, c2 = _cfg(), _cfg()
    assert config_fingerprint(c1) == config_fingerprint(c2)
    c2.events[0].amplitude = [9.0, -0.5]
    assert config_fingerprint(c1) != config_fingerprint(c2)


def test_hash_ignores_int_vs_integral_float_spelling():
    a = ExperimentConfig(duration=10, feature_dim=1, seed=2)
    b = ExperimentConfig(duration=10.0, feature_dim=1.0, seed=2.0)
    assert config_fingerprint(a) == config_fingerprint(b)


def test_observation_view_is_read_only():
    obs = SyntheticGenerator.generate(_cfg()).get_observations()
    with pytest.raises(ValueError):
        obs["observations"][0, 0] = 42.0
    with pytest.raises(ValueError):
        obs["valid_mask"][0, 0] = False
    with pytest.raises(ValueError):
        obs["timestamps"][0] = -1.0


def test_observation_view_is_a_copy():
    ds = SyntheticGenerator.generate(_cfg())
    obs = ds.get_observations()
    for key in ("timestamps", "observations", "valid_mask"):
        assert obs[key].base is None
        assert not np.shares_memory(obs[key], getattr(ds, key))
    assert set(obs) == {"timestamps", "observations", "valid_mask"}


def test_dataset_arrays_are_locked():
    ds = SyntheticGenerator.generate(_cfg())
    with pytest.raises(ValueError):
        ds.observations[0, 0] = 1.0
    with pytest.raises(ValueError):
        ds.valid_mask[0, 0] = False
    with pytest.raises(ValueError):
        ds.ground_truth.y_pre_mask[0, 0] = 1.0


def test_view_values_equal_dataset():
    ds = SyntheticGenerator.generate(_cfg())
    obs = ds.get_observations()
    assert np.array_equal(obs["observations"], ds.observations, equal_nan=True)
    assert np.array_equal(obs["valid_mask"], ds.valid_mask)
