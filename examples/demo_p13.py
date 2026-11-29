"""AIS-0 P1.3 demo: 12 controlled AR(1) experiments + diagnostics.

All data is synthetic. The summary records seed, library versions and model
parameters so results can be independently regenerated.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from ais0.observation import model_fingerprint
from ais0.provenance import version_info
from ais0.temporal import (
    ScalarAR1, MultivariateAR1, innovation_summary, innovation_autocorrelation,
)

SEED = 20261128


def run_experiments(outdir, plot=True):
    fingerprints = {}
    summary = {"_provenance": {
        "seed": SEED, "versions": version_info(),
        "model_fingerprints": fingerprints,
        "generated_utc": datetime.now(timezone.utc).isoformat()}}
    rng = np.random.default_rng(SEED)

    # Exp 1: phi=0 iid limit
    m = ScalarAR1(phi=0.0, innovation_variance=1.0)
    fingerprints["exp1"] = model_fingerprint(m)
    x = m.sample(50000, rng)
    summary["exp1_phi_zero"] = {
        "emp_var": float(x.var(ddof=1)),
        "theo_var": 1.0,
        "emp_acf1": float(np.corrcoef(x[:-1], x[1:])[0, 1]),
        "theo_acf1": 0.0}

    # Exp 2: positive phi
    summary["exp2_positive_phi"] = {}
    for phi in (0.3, 0.6, 0.9):
        mm = ScalarAR1(phi=phi, stationary_variance=1.0)
        xx = mm.sample(50000, rng)
        summary["exp2_positive_phi"][str(phi)] = {
            "emp_acf1": float(np.corrcoef(xx[:-1], xx[1:])[0, 1]),
            "theo_acf1": phi,
            "emp_acf2": float(np.corrcoef(xx[:-2], xx[2:])[0, 1]),
            "theo_acf2": phi ** 2}

    # Exp 3: negative phi
    summary["exp3_negative_phi"] = {}
    for phi in (-0.3, -0.6, -0.9):
        mm = ScalarAR1(phi=phi, stationary_variance=1.0)
        xx = mm.sample(50000, rng)
        summary["exp3_negative_phi"][str(phi)] = {
            "emp_acf1": float(np.corrcoef(xx[:-1], xx[1:])[0, 1]),
            "theo_acf1": phi,
            "emp_acf2": float(np.corrcoef(xx[:-2], xx[2:])[0, 1]),
            "theo_acf2": phi ** 2}

    # Exp 4: stationary init variance
    mm = ScalarAR1(phi=0.7, stationary_variance=1.0)
    xs = np.stack([mm.sample(500, rng) for _ in range(300)])
    summary["exp4_stationary_init"] = {
        "init_var": float(xs[:, 0].var(ddof=1)),
        "theory": 1.0,
        "long_var": float(xs[:, 400:].flatten().var(ddof=1)),
        "mean": float(xs.mean())}

    # Exp 5: zero init transient
    mm = ScalarAR1(phi=0.9, stationary_variance=1.0)
    xs = np.stack([mm.sample(200, rng, init="zero") for _ in range(500)])
    summary["exp5_zero_init"] = {
        "var_t0": float(xs[:, 0].var()),
        "var_t10": float(xs[:, 10].var(ddof=1)),
        "var_t50": float(xs[:, 50].var(ddof=1)),
        "var_t190": float(xs[:, 190].var(ddof=1)),
        "theory": 1.0}

    # Exp 6: multivariate covariance
    A = np.array([[0.5, 0.1], [0.1, 0.3]])
    Q = np.array([[1.0, 0.2], [0.2, 0.8]])
    mm = MultivariateAR1(A, Q)
    fingerprints["exp6_multivariate"] = model_fingerprint(mm)
    xx = mm.sample(50000, rng, init="stationary")[100:]
    emp_cov = np.cov(xx.T, ddof=1)
    summary["exp6_multivariate"] = {
        "P_theory": mm.P.tolist(),
        "emp_cov": emp_cov.tolist(),
        "max_abs_err": float(np.max(np.abs(emp_cov - mm.P)))}

    # Exp 7: innovation recovery
    nn = mm.sample(1000, rng)
    e_rec = mm.innovations(nn)
    e_manual = np.array([nn[t] - A @ nn[t-1] for t in range(1, 1000)])
    summary["exp7_recovery_max_err"] = float(np.max(np.abs(e_rec - e_manual)))

    # Exp 8: joint == initial + conditional
    m8 = ScalarAR1(phi=0.6, stationary_variance=1.0)
    n8 = m8.sample(200, rng)
    ll_joint = m8.log_likelihood(n8)
    ll_parts = m8.log_likelihood_initial_only(n8) + m8.log_likelihood_conditional_only(n8)
    summary["exp8_joint_vs_factorized"] = {
        "joint": float(ll_joint),
        "factorized": float(ll_parts),
        "diff": float(abs(ll_joint - ll_parts))}

    # Exp 9: wrong independence assumption
    phi9 = 0.8
    m9 = ScalarAR1(phi=phi9, stationary_variance=1.0)
    T9 = 1000
    n_eff = m9.effective_sample_size(T9, "finite")
    summary["exp9_independence_misuse"] = {
        "n_eff_true": float(n_eff),
        "n_eff_naive": float(T9),
        "var_ratio": float(n_eff / T9)}

    # Exp 10: wrong phi
    mt = ScalarAR1(phi=0.7, stationary_variance=1.0)
    mw = ScalarAR1(phi=0.2, stationary_variance=1.0)
    fingerprints["exp10_true"] = model_fingerprint(mt)
    fingerprints["exp10_wrong"] = model_fingerprint(mw)
    n10 = mt.sample(1000, rng)
    summary["exp10_wrong_phi"] = {
        "ll_true": float(mt.log_likelihood(n10)),
        "ll_wrong": float(mw.log_likelihood(n10))}

    # Exp 11: Q vs P misuse
    phi11 = 0.7
    m11 = ScalarAR1(phi=phi11, innovation_variance=1.0)
    fingerprints["exp11"] = model_fingerprint(m11)
    n11 = m11.sample(500, rng)
    e11 = n11[1:] - phi11 * n11[:-1]
    ll_correct = m11.log_likelihood_conditional_only(n11)
    p11 = m11.stationary_variance
    ll_naive = float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(p11) + e11 * e11 / p11))
    summary["exp11_q_vs_p"] = {
        "ll_correct": float(ll_correct),
        "ll_naive": float(ll_naive),
        "diff": float(abs(ll_correct - ll_naive))}

    # Exp 12: long-sequence stability
    m12 = ScalarAR1(phi=0.95, stationary_variance=1.0)
    fingerprints["exp12"] = model_fingerprint(m12)
    n12 = m12.sample(200000, rng)
    summary["exp12_long_sequence"] = {
        "T": 200000,
        "ll": float(m12.log_likelihood(n12)),
        "innov_var_emp": float(np.var(m12.innovations(n12), ddof=1)),
        "innov_var_theory": float(m12.innovation_variance)}

    # Effective sample size at various phi
    summary["effective_sample_size"] = {}
    for phi in (0.0, 0.3, 0.6, 0.9):
        me = ScalarAR1(phi=phi, stationary_variance=1.0)
        summary["effective_sample_size"][str(phi)] = {
            "N=1000_asymptotic": me.effective_sample_size(1000, "asymptotic"),
            "N=1000_finite": me.effective_sample_size(1000, "finite")}

    # Innovation diagnostics
    s = innovation_summary(m12.innovations(n12))
    summary["innovation_diagnostics"] = s

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, "p13_summary.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
        print("saved summary -> {}".format(path))
        if plot:
            try:
                _plot(outdir, SEED)
            except ImportError:
                print("matplotlib not available; skipping plots")
    return summary


def _plot(outdir, seed):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(12, 10))
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2)
    rng = np.random.default_rng(seed)

    # (0,0) Time series at different phi
    T = 300
    t = np.arange(T)
    for phi, label in ((0.0, "phi=0"), (0.6, "phi=0.6"), (0.9, "phi=0.9"), (-0.6, "phi=-0.6")):
        m = ScalarAR1(phi=phi, stationary_variance=1.0)
        axes[0, 0].plot(t, m.sample(T, rng), label=label, alpha=0.7, lw=0.8)
    axes[0, 0].set_title("Sample trajectories")
    axes[0, 0].legend(fontsize=7)

    # (0,1) ACF vs theory
    phi = 0.7
    m = ScalarAR1(phi=phi, stationary_variance=1.0)
    x = m.sample(50000, rng)
    max_lag = 15
    emp = innovation_autocorrelation(x, max_lag=max_lag)
    theory = np.array([phi ** k for k in range(1, max_lag + 1)])
    lags = np.arange(1, max_lag + 1)
    axes[0, 1].stem(lags, emp, label="empirical")
    axes[0, 1].plot(lags, theory, "r-", label="theory")
    axes[0, 1].set_title("ACF: empirical vs theory (phi=0.7)")
    axes[0, 1].legend(fontsize=7)

    # (1,0) Stationary vs zero init
    m = ScalarAR1(phi=0.9, stationary_variance=1.0)
    xs_stat = np.stack([m.sample(100, rng) for _ in range(400)])
    xs_zero = np.stack([m.sample(100, rng, init="zero") for _ in range(400)])
    axes[1, 0].plot(xs_stat.var(axis=0, ddof=1), label="stationary init")
    axes[1, 0].plot(xs_zero.var(axis=0, ddof=1), label="zero init")
    axes[1, 0].axhline(1.0, color="k", ls="--", label="theory")
    axes[1, 0].set_title("Variance vs t (phi=0.9)")
    axes[1, 0].legend(fontsize=7)

    # (1,1) Innovation ACF
    e = m.innovations(m.sample(50000, rng))
    acf = innovation_autocorrelation(e, max_lag=10)
    axes[1, 1].stem(np.arange(1, 11), acf)
    axes[1, 1].set_title("Innovation ACF (should be white)")
    axes[1, 1].axhline(0, color="k", lw=0.5)

    # (2,0) Effective sample size
    phis = np.linspace(0, 0.95, 40)
    N = 1000
    n_eff = [ScalarAR1(phi=p, stationary_variance=1.0).effective_sample_size(N, "finite") for p in phis]
    axes[2, 0].plot(phis, n_eff)
    axes[2, 0].set_title("N_eff vs phi (N=1000)")
    axes[2, 0].set_xlabel("phi")

    # (2,1) Log likelihoods: correct vs wrong phi
    phi_true, phi_wrong = 0.7, 0.2
    mt = ScalarAR1(phi=phi_true, stationary_variance=1.0)
    mw = ScalarAR1(phi=phi_wrong, stationary_variance=1.0)
    ns = [mt.sample(500, rng) for _ in range(200)]
    ll_true = [mt.log_likelihood(n) for n in ns]
    ll_wrong = [mw.log_likelihood(n) for n in ns]
    axes[2, 1].hist(ll_true, alpha=0.5, label="true phi", bins=25)
    axes[2, 1].hist(ll_wrong, alpha=0.5, label="wrong phi", bins=25)
    axes[2, 1].set_title("Log-likelihood distribution")
    axes[2, 1].legend(fontsize=7)

    fig.suptitle("AIS-0 P1.3 AR(1) diagnostics (synthetic)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(outdir, "p13_diagnostics.png")
    fig.savefig(path, dpi=100)
    print("saved plot -> {}".format(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="dist/evidence", help="bare runs must not modify committed artifacts/")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    run_experiments(args.outdir, plot=not args.no_plot)


if __name__ == "__main__":
    main()
