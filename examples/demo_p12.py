"""AIS-0 P1.2 demo: 10 controlled experiments + matched-variance controls.

All data is synthetic. The summary records seed, library versions and model
fingerprints so the evidence can be independently regenerated (C4).
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from ais0 import ChannelSpec, EventSpec, ExperimentConfig, StepSpec, SyntheticGenerator
from ais0.observation import (
    CovarianceError, GaussianObservation, HeteroscedasticGaussianObservation,
    SaturationObservation, StudentTObservation, additive_H, fully_observed,
    latent_stack, model_fingerprint, observation_matrix, true_mean,
)
from ais0.provenance import version_info

SEED = 20261128


def _summary(name, **fields):
    print("--- {} ---".format(name))
    for k, v in fields.items():
        print("  {}: {:.4f}".format(k, v) if isinstance(v, float) else "  {}: {}".format(k, v))


def run_experiments(outdir):
    summary = {}
    fingerprints = {}
    rng = np.random.default_rng(SEED)

    # Exp 1: Gaussian baseline
    R = np.array([[1.0, 0.3], [0.3, 0.5]])
    model = GaussianObservation(additive_H(2), R)
    fingerprints["exp1"] = model_fingerprint(model)
    z = rng.normal(size=(3000, 8))
    resid = model.sample(z, rng) - model.predict_mean(z)
    summary["exp1_gaussian_baseline"] = {
        "emp_mean": resid.mean(axis=0).tolist(), "theo_mean": [0.0, 0.0],
        "emp_cov": np.cov(resid.T).tolist(), "theo_cov": R.tolist()}
    _summary("Exp1 Gaussian baseline", mean_err=float(np.max(np.abs(resid.mean(axis=0)))))

    # Exp 2: heavy tail -- unmatched AND variance-matched (B7)
    t_model = StudentTObservation(additive_H(1), np.eye(1), nu=3.0)
    g_model = GaussianObservation(additive_H(1), np.eye(1))
    t_matched = StudentTObservation(additive_H(1), np.eye(1) / 3.0, nu=3.0)
    fingerprints["exp2_t"] = model_fingerprint(t_model)
    fingerprints["exp2_t_matched"] = model_fingerprint(t_matched)
    z = np.zeros((200, 4))
    y = t_model.sample(z, rng)
    y_out = y.copy()
    y_out[0, 0] += 20.0
    g_drop = g_model.log_likelihood(y, z) - g_model.log_likelihood(y_out, z)
    t_drop = t_model.log_likelihood(y, z) - t_model.log_likelihood(y_out, z)
    ym = t_matched.sample(z, rng)
    ym_out = ym.copy()
    ym_out[0, 0] += 20.0
    gm_drop = g_model.log_likelihood(ym, z) - g_model.log_likelihood(ym_out, z)
    tm_drop = t_matched.log_likelihood(ym, z) - t_matched.log_likelihood(ym_out, z)
    summary["exp2_heavy_tail"] = {
        "gaussian_drop": float(g_drop), "studentt_drop": float(t_drop),
        "note": "unmatched: Var(t)=3, Var(g)=1",
        "matched_variance_gaussian_drop": float(gm_drop),
        "matched_variance_studentt_drop": float(tm_drop),
        "matched_cov_equal": bool(np.allclose(t_matched.covariance_eps(),
                                              g_model.covariance_y()))}
    _summary("Exp2 heavy-tail", gaussian_drop=g_drop, studentt_drop=t_drop,
             matched_gaussian_drop=gm_drop, matched_studentt_drop=tm_drop)

    # Exp 3: heteroscedastic
    q = np.linspace(0.0, 2.0, 2000)
    h_model = HeteroscedasticGaussianObservation(additive_H(1), q, "linear",
                                                 R0=np.eye(1) * 0.2,
                                                 alpha_diag=np.array([0.5]))
    fingerprints["exp3"] = model_fingerprint(h_model)
    yh = h_model.sample(np.zeros((2000, 4)), rng)
    summary["exp3_hetero"] = {"var_low_q": float(np.var(yh[q < 0.5])),
                              "var_high_q": float(np.var(yh[q > 1.5]))}
    _summary("Exp3 heteroscedastic", **summary["exp3_hetero"])

    # Exp 4: correlated features
    for rho in (0.6, -0.6):
        m = GaussianObservation(additive_H(2), np.array([[1.0, rho], [rho, 1.0]]))
        zc = rng.normal(size=(4000, 8))
        rc = m.sample(zc, rng) - m.predict_mean(zc)
        emp = float(np.corrcoef(rc.T)[0, 1])
        summary["exp4_rho_{:+.1f}".format(rho)] = {"empirical_rho": emp, "theoretical_rho": rho}
        _summary("Exp4 rho={:+.1f}".format(rho), empirical_rho=emp)

    # Exp 5: nonlinear vs linear
    R5 = np.eye(1) * 0.05
    true5 = SaturationObservation(additive_H(1), R5)
    wrong5 = GaussianObservation(additive_H(1), R5)
    z5 = rng.normal(scale=1.5, size=(500, 4))
    y5 = true5.sample(z5, rng)
    summary["exp5_nonlinear"] = {"ll_true": float(true5.log_likelihood(y5, z5)),
                                 "ll_wrong_linear": float(wrong5.log_likelihood(y5, z5))}
    _summary("Exp5 nonlinear vs linear", **summary["exp5_nonlinear"])

    # Exp 6: misspecification -- unmatched AND variance-matched (B7)
    t6 = StudentTObservation(additive_H(1), np.eye(1), nu=3.0)
    g6 = GaussianObservation(additive_H(1), np.eye(1))
    t6m = StudentTObservation(additive_H(1), np.eye(1) / 3.0, nu=3.0)
    z6 = np.zeros((1000, 4))
    y6 = t6.sample(z6, rng)
    y6m = t6m.sample(z6, rng)
    summary["exp6_misspec"] = {
        "ll_studentt_true": float(t6.log_likelihood(y6, z6)),
        "ll_gaussian_wrong": float(g6.log_likelihood(y6, z6)),
        "matched_ll_studentt_true": float(t6m.log_likelihood(y6m, z6)),
        "matched_ll_gaussian_wrong": float(g6.log_likelihood(y6m, z6))}
    _summary("Exp6 misspecification", **summary["exp6_misspec"])

    # Exp 7: feature-scale imbalance
    m7 = GaussianObservation(additive_H(2), np.diag([1.0, 1e6]))
    z7 = np.zeros((1, 8))
    lp0 = float(m7.log_prob(np.array([[1.0, 0.0]]), z7)[0])
    lp1 = float(m7.log_prob(np.array([[0.0, 1.0]]), z7)[0])
    summary["exp7_scale"] = {"lp_dim0_unit": lp0, "lp_dim1_unit": lp1}
    _summary("Exp7 feature-scale imbalance", lp_dim0_unit=lp0, lp_dim1_unit=lp1)

    # Exp 8: covariance degeneracy (contract pinned)
    try:
        GaussianObservation(additive_H(2), np.array([[1.0, 1.0], [1.0, 1.0]]))
        summary["exp8_degeneracy"] = {"rejected": False}
    except CovarianceError as e:
        summary["exp8_degeneracy"] = {"rejected": True, "msg": str(e)[:120]}
    _summary("Exp8 covariance degeneracy", rejected=summary["exp8_degeneracy"]["rejected"])

    # Exp 9: reliability coverage
    m9 = GaussianObservation(additive_H(1), np.eye(1) * 0.5)
    z9 = rng.normal(size=(5000, 4))
    y9 = m9.sample(z9, rng)
    cov9 = float(np.mean(np.abs(y9[:, 0] - m9.predict_mean(z9)[:, 0]) < 2.0 * np.sqrt(0.5)))
    summary["exp9_reliability"] = {"coverage_2sigma": cov9}
    _summary("Exp9 measurement reliability", coverage_2sigma=cov9)

    # Exp 10: held-out comparison
    true10 = GaussianObservation(additive_H(1), np.array([[0.5]]))
    wrong10 = GaussianObservation(additive_H(1), np.array([[1.5]]))
    z10 = rng.normal(size=(500, 4))
    y10 = true10.sample(z10, rng)
    summary["exp10_comparison"] = {"ll_true": float(true10.log_likelihood(y10, z10)),
                                   "ll_wrong": float(wrong10.log_likelihood(y10, z10))}
    _summary("Exp10 model comparison", **summary["exp10_comparison"])

    # P1.1 integration -- noise_sigma MUST be 0 so R is the only noise model (C1)
    cfg = ExperimentConfig(
        duration=60, feature_dim=2, seed=42, noise_sigma=0.0,
        identity_value=[1.0, 1.0], baseline_value=[2.0, 2.0],
        step=StepSpec(20, [1.0, 0.0]), events=[EventSpec(10, 20, [0.5, -0.5])],
        channel_changes=[ChannelSpec(40, [0.3, 0.3])])
    ds = SyntheticGenerator.generate(cfg)
    mi = GaussianObservation(observation_matrix(ds), np.eye(2) * 0.01)
    err = float(np.max(np.abs(mi.predict_mean(latent_stack(ds)) - true_mean(ds))))
    summary["p11_integration"] = {"max_mean_err": err,
                                  "fully_obs_rows": int(fully_observed(ds).sum())}
    _summary("P1.1 integration", max_mean_err=err)

    summary["_provenance"] = {
        "seed": SEED, "versions": version_info(), "model_fingerprints": fingerprints,
        "p11_config_hash": ds.metadata["config_hash"],
        "generated_utc": datetime.now(timezone.utc).isoformat()}

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, "p12_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
        print("saved summary -> {}".format(path))
        try:
            _plot(ds, outdir)
        except ImportError:
            print("matplotlib not available; skipping plots")


def _plot(ds, outdir):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    d = ds.ground_truth.theta.shape[1]
    fig = Figure(figsize=(10, 8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True)
    t = ds.timestamps
    tm = true_mean(ds)
    for i in range(d):
        axes[0].plot(t, tm[:, i], label="true dim {}".format(i))
    axes[0].set_ylabel("true mean")
    axes[0].legend(loc="upper right", fontsize=8)
    model = GaussianObservation(observation_matrix(ds), np.eye(d) * 0.05)
    z = latent_stack(ds)
    y = model.sample(z, np.random.default_rng(0))
    resid = y - model.predict_mean(z)
    for i in range(d):
        axes[1].plot(t, y[:, i], linestyle="none", marker=".", markersize=3,
                     label="obs dim {}".format(i))
        axes[2].plot(t, resid[:, i], label="resid dim {}".format(i))
    axes[1].set_ylabel("simulated obs")
    axes[2].set_ylabel("residual")
    axes[2].set_xlabel("time (s)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].legend(loc="upper right", fontsize=8)
    fig.suptitle("AIS-0 P1.2 synthetic observation model (seed={})".format(ds.metadata["seed"]))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(outdir, "p12_observations.png")
    fig.savefig(path, dpi=100)
    print("saved plot -> {}".format(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="dist/evidence", help="bare runs must not modify committed artifacts/")
    run_experiments(ap.parse_args().outdir)


if __name__ == "__main__":
    main()
