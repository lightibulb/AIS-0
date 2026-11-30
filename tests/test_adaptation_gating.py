"""Gate formulas, bounds, persistence, and oracle information separation."""
import inspect
import json

import numpy as np
import pytest

from ais0.adaptation import (
    EMABaselineTracker,
    HuberInfluenceGate,
    OracleGate,
    PersistenceGate,
    ProductGate,
    ResidualGate,
    UncertaintyGate,
)


def test_weights_in_unit_interval_and_residual_formula():
    gate = ResidualGate(3.0)
    for z in (0.0, 1.0, 3.0, 4.0, 10.0):
        g = gate.weight([z], [[1.0]], [[1.0]])
        assert 0.0 <= g <= 1.0
        expect = 1.0 if z <= 3.0 else float(np.exp(-0.5 * (z - 3.0) ** 2))
        assert g == pytest.approx(expect, abs=1e-12)


def test_huber_gate_formula():
    gate = HuberInfluenceGate(1.5)
    assert gate.weight([0.5], [[1.0]]) == 1.0
    assert gate.weight([6.0], [[1.0]]) == pytest.approx(1.5 / 6.0, abs=1e-12)


def test_uncertainty_gate_formula():
    gate = UncertaintyGate(0.25)
    assert gate.weight([0.0], [[0.25]], [[0.25]]) == pytest.approx(0.5, abs=1e-12)
    assert gate.weight([0.0], [[2.25]], [[2.25]]) == pytest.approx(0.1, abs=1e-12)


def test_persistence_gate_delays_and_resets():
    gate = PersistenceGate(k=2.0, required=3)
    assert gate.weight([5.0], [[1.0]]) == pytest.approx(1 / 3)
    assert gate.weight([5.0], [[1.0]]) == pytest.approx(2 / 3)
    assert gate.weight([5.0], [[1.0]]) == 1.0
    assert gate.weight([-5.0], [[1.0]]) == pytest.approx(1 / 3)   # sign flip resets
    assert gate.weight([0.1], [[1.0]]) == 1.0                     # ordinary resets
    assert gate.weight([5.0], [[1.0]]) == pytest.approx(1 / 3)


def test_persistence_gate_tracks_largest_standardized_dimension():
    gate = PersistenceGate(k=3.0, required=2)
    S = np.diag([100.0, 0.01])
    assert gate.weight([10.0, -2.0], S) == pytest.approx(0.5)
    # The standardized-anomaly dimension flips sign; the streak must restart.
    assert gate.weight([10.0, 2.0], S) == pytest.approx(0.5)
    assert gate.weight([10.0, 2.0], S) == pytest.approx(1.0)


def test_product_gate():
    g = ProductGate(ResidualGate(3.0), UncertaintyGate(0.25))
    expect = ResidualGate(3.0).weight([4.0], [[1.0]], [[0.25]]) * 0.5
    assert g.weight([4.0], [[1.0]], [[0.25]]) == pytest.approx(expect, abs=1e-12)


def test_oracle_information_separation():
    mask = np.array([True, False, True])
    orc = OracleGate(mask)
    assert orc.weight_at(0) == 1.0 and orc.weight_at(1) == 0.0
    with pytest.raises(RuntimeError):
        orc.weight([1.0], [[1.0]])
    assert orc.describe()["oracle"] is True
    for gate in (ResidualGate(), HuberInfluenceGate(), UncertaintyGate(1.0),
                 PersistenceGate()):
        assert "oracle" not in json.dumps(gate.describe())
    sig = inspect.signature(EMABaselineTracker.update)
    assert "ordinary" not in sig.parameters
    assert "ground_truth" not in sig.parameters


def test_gate_validation():
    with pytest.raises(ValueError):
        ResidualGate(0.0)
    with pytest.raises(ValueError):
        OracleGate(np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        PersistenceGate(required=0)
