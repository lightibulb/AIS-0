# AIS-0 P1.3 — AR(1) Temporal Noise and Correlated Observations

Layered on P1.1/P1.2 without modifying them. P1.2 assumes timesteps are
conditionally independent; P1.3 relaxes exactly that assumption.

## Layout
- `ais0/temporal/_numerics.py` — `require_stable`, `lyapunov_solve`
- `ais0/temporal/scalar.py` — `ScalarAR1`
- `ais0/temporal/multivariate.py` — `MultivariateAR1`
- `ais0/temporal/diagnostics.py` — innovation ACF / covariance / normality
- `ais0/temporal/_p12_bridge.py` — `AR1GaussianObservation`
- `tests/test_temporal_*.py`, `tests/run_p13_tests.py`
- `examples/demo_p13.py` — 12 controlled experiments + diagnostics

## Model
    n_t = A n_{t-1} + eta_t,   eta_t ~ N(0, Q)
    y_t = H z_t + n_t

## Q versus P — READ THIS FIRST
`Q` is the **innovation** covariance. `P` is the **stationary** covariance and
solves the discrete Lyapunov equation

    P = A P A^T + Q

For the scalar case `P = Q / (1 - phi^2)`. These are different quantities.
`ScalarAR1` therefore requires **exactly one** of `innovation_variance` or
`stationary_variance`; passing both or neither is an error. Using `P` where `Q`
belongs distorts the conditional likelihood (experiment 11 measures the gap).

`lyapunov_solve` uses `vec(A P A^T) = (A ⊗ A) vec(P)`, i.e.
`vec(P) = (I - A⊗A)^{-1} vec(Q)`, with Fortran ordering. Cost is O(d^6); fine for
d <= 20, and an iterative solver is preferable beyond that.

## Stability
`require_stable` demands spectral radius `rho(A) < 1`; `ScalarAR1` demands
`|phi| < 1`. Unstable parameters are **rejected, never clipped**.

## Likelihood: joint, not per-row
The exact joint density factorises as initial × conditional:

    log p(n_1..n_T) = log N(n_1; 0, P) + sum_{t=2..T} log N(n_t - A n_{t-1}; 0, Q)

`log_likelihood` returns that sum; `log_likelihood_initial_only` and
`log_likelihood_conditional_only` expose the two factors, and
`test_joint_equals_factorized_*` pins the identity. The scalar case is also
checked against the closed-form `N(0, Sigma)` density with
`Sigma = joint_covariance(T)`.

**`AR1GaussianObservation.log_prob` returns a JOINT scalar**, not a `(T,)`
array. It is deliberately **not** an `ObservationModel` subclass: temporal
correlation makes per-row log-densities meaningless, and
`log_likelihood != sum_t log_prob_t`.

## Missing data: not supported
`row_mask` is **not** accepted. Dropping rows from a correlated sequence changes
the process. Non-finite `y` is rejected. Proper handling requires marginalisation over missing entries; P1.4's
hierarchical estimator does this by exact dense-covariance GLS. A Kalman
filter remains deferred.

## Effective sample size
Treating correlated data as i.i.d. understates uncertainty:

- asymptotic: `N_eff = T (1 - phi) / (1 + phi)`
- finite:     `N_eff = T / (1 + 2 sum_{k=1..T-1} (1 - k/T) phi^k)`
- directional (multivariate): replace `phi^k` with
  `rho_k = w^T A^k P w / (w^T P w)`
- empirical: `N_eff = stationary_variance / Var(replicate means)`

`effective_sample_size_empirical(sample_means, T)` validates `T` for signature
symmetry; the estimator itself needs only the replicate means.

## Innovation diagnostics: three distinct properties
(a) innovations are i.i.d.
(b) innovations are uncorrelated — weaker than (a)
(c) innovations are approximately Gaussian — independent of (a) and (b)

The ACF test can only test **(b)**. Passing it does not prove (a) or (c).
`innovation_summary` additionally reports skewness and excess kurtosis.

## Composition with P1.1 / P1.2
- Generate P1.1 inputs with `noise_sigma = 0.0`; otherwise measurement noise is
  double-counted. `latent_stack` enforces this.
- `latent_stack`, `true_mean`, `observation_matrix` are **oracle-only**.
- Nothing in P1.3 mutates a P1.1 dataset or a P1.2 model;
  `tests/test_temporal_integration.py` asserts both.
- P1.2's `test_residuals_are_temporally_white` is a permanent guard that no
  P1.3 assumption leaks backwards into the independent-noise models.

## Experiments (`examples/demo_p13.py`)
1 phi=0 i.i.d. limit · 2 positive phi · 3 negative phi · 4 stationary init ·
5 zero-init transient · 6 multivariate covariance · 7 innovation recovery ·
8 joint == factorised · 9 independence misuse · 10 wrong phi ·
11 Q-vs-P misuse · 12 long-sequence stability

`artifacts/p13_summary.json` records the seed, library versions and model
fingerprints, and is covered by `MANIFEST.sha256`.

## Use
    python3 tests/run_p13_tests.py
    pytest tests/
    python3 examples/demo_p13.py --outdir artifacts

## Deferred
Kalman filtering / missing-data likelihoods (P1.5+; P1.4 covers exact dense marginalisation for hierarchical session means); estimating `A`, `Q`, `phi`
from data (P1.9); higher-order ARMA and non-Gaussian innovations.
