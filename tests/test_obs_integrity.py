"""Audit remediation tests: A2-A4, B1-B7, C1-C2, parameter locking, packaging.

Plain zero-argument tests so the self-contained P1.2 runner can execute them.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from ais0 import ExperimentConfig, MissingSpec, SyntheticGenerator
from ais0.observation import (
    CovarianceError, ExponentialObservation, GaussianObservation,
    HeteroscedasticGaussianObservation, StudentTObservation, additive_H,
    check_psd, check_positive_definite, fully_observed, latent_stack,
    model_fingerprint, observation_matrix, true_mean,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# --- E1: LOCKS the Student-t scale-vs-covariance distinction empirically -----
def test_student_t_empirical_covariance_is_nu_over_nu_minus_2_times_scale():
    nu, T = 6.0, 200000
    R = np.array([[1.0, 0.3], [0.3, 0.7]])          # SCALE
    m = StudentTObservation(additive_H(2), R, nu)
    y = m.sample(np.zeros((T, 8)), np.random.default_rng(2026))
    emp = np.cov(y.T)
    assert np.allclose(emp, (nu / (nu - 2.0)) * R, atol=0.06)
    assert not np.allclose(emp, R, atol=0.06)   # fails if R were used as covariance


# --- E2: variance-matched control removes the scale/tail confound (B7) -------
def test_outlier_robustness_with_matched_variance():
    nu = 3.0
    Rg = np.eye(1)
    Rt = Rg * (nu - 2.0) / nu                      # same COVARIANCE, different shape
    t = StudentTObservation(additive_H(1), Rt, nu)
    g = GaussianObservation(additive_H(1), Rg)
    assert np.allclose(t.covariance_eps(), g.covariance_y())
    z = np.zeros((200, 4))
    y = t.sample(z, np.random.default_rng(102))
    y_out = y.copy()
    y_out[0, 0] += 20.0
    g_drop = g.log_likelihood(y, z) - g.log_likelihood(y_out, z)
    t_drop = t.log_likelihood(y, z) - t.log_likelihood(y_out, z)
    assert g_drop > t_drop        # attributable to TAILS, not to scale


def test_matched_variance_shape_gap_still_prefers_true_model():
    nu = 3.0
    t = StudentTObservation(additive_H(1), np.eye(1) * (nu - 2.0) / nu, nu)
    g = GaussianObservation(additive_H(1), np.eye(1))
    z = np.zeros((4000, 4))
    y = t.sample(z, np.random.default_rng(106))
    assert t.log_likelihood(y, z) > g.log_likelihood(y, z)


# --- E3: heteroscedasticity must preserve R0 cross-feature covariance --------
def test_linear_variance_model_preserves_offdiagonals():
    R0 = np.array([[0.5, 0.2], [0.2, 0.7]])
    q = np.array([1.0, 2.0])
    alpha = np.array([0.1, 0.1])
    m = HeteroscedasticGaussianObservation(additive_H(2), q, "linear",
                                           R0=R0, alpha_diag=alpha)
    assert m.preserves_correlations is True
    for t in range(2):
        assert np.allclose(m.covariance_at(t), R0 + np.diag(q[t] * alpha))
        assert m.covariance_at(t)[0, 1] == pytest.approx(0.2)


def test_loglinear_variance_model_is_diagonal_only():
    m = HeteroscedasticGaussianObservation(
        additive_H(2), np.array([1.0, 2.0]), "loglinear",
        sigma_min=np.array([0.1, 0.1]), a=np.zeros(2), b=np.ones(2))
    assert m.preserves_correlations is False
    for t in range(2):
        assert m.covariance_at(t)[0, 1] == 0.0


def test_hetero_sampling_reproduces_correlation():
    R0 = np.array([[0.5, 0.3], [0.3, 0.5]])
    m = HeteroscedasticGaussianObservation(additive_H(2), np.zeros(40000), "linear",
                                           R0=R0, alpha_diag=np.zeros(2))
    y = m.sample(np.zeros((40000, 8)), np.random.default_rng(77))
    assert np.allclose(np.cov(y.T), R0, atol=0.03)


# --- E4: permanent guard against P1.3 temporal assumptions leaking in --------
def test_residuals_are_temporally_white():
    T, rng = 20000, np.random.default_rng(5)
    z = np.zeros((T, 4))
    series = []
    g = GaussianObservation(additive_H(1), np.eye(1))
    series.append((g.sample(z, rng) - g.predict_mean(z))[:, 0])
    t = StudentTObservation(additive_H(1), np.eye(1), nu=6.0)
    r = (t.sample(z, rng) - t.predict_mean(z))[:, 0]
    series.append(r / np.sqrt(t.covariance_eps()[0, 0]))
    q = np.linspace(0.1, 2.0, T)
    h = HeteroscedasticGaussianObservation(additive_H(1), q, "linear",
                                           R0=np.eye(1) * 0.2,
                                           alpha_diag=np.array([0.5]))
    r = (h.sample(z, rng) - h.predict_mean(z))[:, 0]
    series.append(r / np.sqrt(np.array([h.variance_at(i)[0] for i in range(T)])))
    for s in series:
        ac1 = np.corrcoef(s[:-1], s[1:])[0, 1]
        assert abs(ac1) < 6.0 / np.sqrt(T)      # ~6 standard errors


# --- E5: row-mask contract, end to end --------------------------------------
def _masked_dataset():
    return SyntheticGenerator.generate(ExperimentConfig(
        duration=10, feature_dim=2, seed=0, noise_sigma=0.0,
        missing=MissingSpec(intervals=[(3, 5)], elements=[(7, 0)])))


def test_row_mask_excludes_nan_rows():
    ds = _masked_dataset()
    m = GaussianObservation(observation_matrix(ds), np.eye(2) * 0.1)
    y, z, mask = ds.observations, latent_stack(ds), fully_observed(ds)
    ll = m.log_likelihood(y, z, row_mask=mask)
    assert np.isfinite(ll)
    assert ll == pytest.approx(np.sum(m.log_prob(y, z)[mask]))


def test_row_mask_rejects_empty_and_non_boolean():
    ds = _masked_dataset()
    m = GaussianObservation(observation_matrix(ds), np.eye(2) * 0.1)
    y, z = ds.observations, latent_stack(ds)
    with pytest.raises(ValueError):
        m.log_likelihood(y, z, row_mask=np.zeros(10, dtype=bool))
    with pytest.raises(ValueError):
        m.log_likelihood(y, z, row_mask=np.full(10, 0.5))
    with pytest.raises(ValueError):
        m.log_likelihood(y, z, row_mask=np.ones(9, dtype=bool))


def test_unmasked_nan_is_rejected_not_silently_nan():
    ds = _masked_dataset()
    m = GaussianObservation(observation_matrix(ds), np.eye(2) * 0.1)
    with pytest.raises(ValueError):
        m.log_likelihood(ds.observations, latent_stack(ds))


def test_masked_row_cannot_abort_exponential_model():
    m = ExponentialObservation(additive_H(1), np.eye(1), max_log=5.0)
    z = np.zeros((4, 4))
    z[0, 0] = 100.0                      # would overflow, but is masked out
    y = np.ones((4, 1))
    mask = np.array([False, True, True, True])
    assert np.isfinite(m.log_likelihood(y, z, row_mask=mask))


def test_hetero_mask_preserves_q_alignment():
    q = np.array([0.0, 1.0, 2.0, 3.0])
    m = HeteroscedasticGaussianObservation(additive_H(1), q, "linear",
                                           R0=np.eye(1) * 0.2,
                                           alpha_diag=np.array([0.5]))
    z = np.zeros((4, 4))
    y = np.full((4, 1), 0.3)
    mask = np.array([True, False, True, False])
    lp = m.log_prob(y, z)
    assert m.log_likelihood(y, z, row_mask=mask) == pytest.approx(lp[0] + lp[2])


# --- E6: composition and non-mutation ---------------------------------------
def test_latent_stack_rejects_noisy_p11_dataset():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=5, feature_dim=1, noise_sigma=0.1))
    with pytest.raises(ValueError):
        latent_stack(ds)
    assert latent_stack(ds, allow_p11_noise=True).shape == (5, 4)


def test_bridge_outputs_do_not_alias_p11():
    ds = SyntheticGenerator.generate(ExperimentConfig(
        duration=6, feature_dim=2, noise_sigma=0.0))
    for f in (latent_stack, true_mean, fully_observed, observation_matrix):
        out = f(ds)
        for name in ("theta", "b", "u", "c", "epsilon", "y_pre_mask"):
            assert not np.shares_memory(out, getattr(ds.ground_truth, name))


# --- parameter aliasing / locking -------------------------------------------
def test_model_parameters_are_copied_and_locked():
    H, R = additive_H(2), np.eye(2)
    m = GaussianObservation(H, R)
    R[0, 0] = 100.0
    H[0, 0] = 99.0
    assert m.R[0, 0] == 1.0 and m.H[0, 0] == 1.0
    with pytest.raises(ValueError):
        m.R[0, 0] = 5.0
    with pytest.raises(ValueError):
        m.H[0, 0] = 5.0


def test_hetero_and_studentt_parameters_are_locked():
    q, R0, alpha = np.array([0.5, 1.0]), np.eye(2), np.ones(2)
    h = HeteroscedasticGaussianObservation(additive_H(2), q, "linear",
                                           R0=R0, alpha_diag=alpha)
    q[0] = 99.0
    alpha[0] = 99.0
    assert h.q[0] == 0.5 and h.alpha_diag[0] == 1.0
    R = np.eye(2)
    t = StudentTObservation(additive_H(2), R, 5.0)
    R[0, 0] = 50.0
    assert t.R[0, 0] == 1.0


# --- validation holes ------------------------------------------------------
def test_additive_H_rejects_invalid_output_dims():
    for bad in ([-1], [2], [0, 0], []):
        with pytest.raises(ValueError):
            additive_H(2, output_dims=bad)
    with pytest.raises(ValueError):
        additive_H(0)


def test_nonfinite_hetero_parameters_rejected():
    for kw in ({"alpha_diag": np.array([np.nan])}, {"alpha_diag": np.array([np.inf])}):
        with pytest.raises(ValueError):
            HeteroscedasticGaussianObservation(additive_H(1), np.zeros(3), "linear",
                                               R0=np.eye(1), **kw)
    for kw in ({"sigma_min": np.array([np.nan])}, {"a": np.array([np.nan])},
                 {"b": np.array([np.inf])}):
        base = {"sigma_min": np.array([0.1]), "a": np.zeros(1), "b": np.ones(1)}
        base.update(kw)
        with pytest.raises(ValueError):
            HeteroscedasticGaussianObservation(additive_H(1), np.zeros(3), "loglinear", **base)


def test_loglinear_overflow_rejected():
    with pytest.raises(ValueError):
        HeteroscedasticGaussianObservation(
            additive_H(1), np.array([1000.0]), "loglinear",
            sigma_min=np.array([0.1]), a=np.zeros(1), b=np.ones(1))


def test_hetero_row_q_misalignment_rejected():
    m = HeteroscedasticGaussianObservation(additive_H(1), np.zeros(5), "linear",
                                           R0=np.eye(1), alpha_diag=np.ones(1))
    with pytest.raises(ValueError):
        m.predict_mean(np.zeros((3, 4)))
    w = m.window(2, 5)
    assert w.T_q == 3
    assert np.allclose(w.covariance_at(0), m.covariance_at(2))
    with pytest.raises(ValueError):
        m.window(3, 3)


def test_variance_at_bounds_checked():
    m = HeteroscedasticGaussianObservation(additive_H(1), np.zeros(3), "linear",
                                           R0=np.eye(1), alpha_diag=np.ones(1))
    with pytest.raises(ValueError):
        m.variance_at(-1)
    with pytest.raises(ValueError):
        m.variance_at(3)


def test_exponential_max_log_validated():
    for bad in (float("nan"), float("inf"), 1e9):
        with pytest.raises(ValueError):
            ExponentialObservation(additive_H(1), np.eye(1), max_log=bad)


def test_covariance_y_validates_P_z():
    m = GaussianObservation(additive_H(2), np.eye(2))
    with pytest.raises(ValueError):
        m.covariance_y(-np.eye(8))
    with pytest.raises(ValueError):
        m.covariance_y(np.full((8, 8), np.nan))


def test_numerics_edge_cases():
    with pytest.raises(CovarianceError):
        check_positive_definite(np.zeros((0, 0)))
    with pytest.raises(CovarianceError):
        check_psd(np.array([[np.nan]]))
    with pytest.raises(CovarianceError):
        check_psd(np.zeros((0, 0)))


def test_ill_conditioning_is_reported_as_such():
    R = np.diag([1e-8, 1e8])
    with pytest.raises(CovarianceError, match="ill-conditioned"):
        check_positive_definite(R)
    assert np.allclose(check_positive_definite(R, max_cond=None), R)


def test_relative_symmetry_tolerance_is_scale_aware():
    """Same ABSOLUTE asymmetry at two scales: a relative tolerance must
    accept it on a large-scale matrix and reject it on a unit-scale one (A4).
    """
    big = np.diag([1.0, 1e6])
    big[0, 1] = 1e-9              # asym / max|R| = 1e-15  -> within rtol
    out = check_positive_definite(big)
    assert out[1, 1] == 1e6
    small = np.diag([1.0, 1.0])
    small[0, 1] = 1e-9            # asym / max|R| = 1e-9   -> exceeds rtol
    with pytest.raises(CovarianceError):
        check_positive_definite(small)


# --- Student-t semantics ---------------------------------------------------
def test_student_t_location_semantics_for_small_nu():
    with pytest.warns(UserWarning):
        m = StudentTObservation(additive_H(1), np.eye(1), 0.5)
    assert m.has_mean is False and m.has_covariance is False
    z = np.zeros((2, 4))
    assert np.allclose(m.predict_location(z), m.predict_mean(z))
    with pytest.raises(ValueError):
        m.covariance_eps()


def test_student_t_covariance_y_parity():
    m = StudentTObservation(additive_H(2), np.eye(2) * 3.0, 5.0)
    assert np.allclose(m.covariance_y(), m.covariance_eps())
    P = np.eye(8) * 0.1
    assert np.allclose(m.covariance_y(P), m.H @ P @ m.H.T + m.covariance_eps())
    g = GaussianObservation(additive_H(2), np.eye(2))
    assert np.allclose(g.covariance_eps(), g.covariance_y())


def test_nonlinear_covariance_y_refuses_linear_propagation():
    from ais0.observation import SaturationObservation
    m = SaturationObservation(additive_H(1), np.eye(1))
    assert np.allclose(m.covariance_y(), np.eye(1))
    with pytest.raises(ValueError):
        m.covariance_y(np.eye(4) * 0.1)


# --- provenance / packaging ------------------------------------------------
def test_model_fingerprint_stable_and_sensitive():
    a = GaussianObservation(additive_H(2), np.eye(2))
    b = GaussianObservation(additive_H(2), np.eye(2))
    c = GaussianObservation(additive_H(2), np.eye(2) * 2.0)
    assert model_fingerprint(a) == model_fingerprint(b)
    assert model_fingerprint(a) != model_fingerprint(c)


def test_pyproject_ships_observation_subpackage():
    with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as fh:
        text = fh.read()
    assert "ais0*" in text or "ais0.observation" in text


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    if not __debug__:
        print("ERROR: -O disables assertions")
        sys.exit(2)
    fails = 0
    for t in TESTS:
        try:
            t()
            print("PASS  {}".format(t.__name__))
        except Exception as e:
            print("FAIL  {}: {}".format(t.__name__, e))
            fails += 1
    sys.exit(0 if fails == 0 else 1)
