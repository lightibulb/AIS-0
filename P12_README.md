# AIS-0 P1.2 — Observation Models and Probabilistic Assumptions

Layered on P1.1 without modifying its library files. P1.1 generates ground
truth; P1.2 defines *how latent states become noisy observations*.

## Model
    y_t = h(z_t) + eps_t,   z_t = [theta_t, b_t, u_t, c_t] ∈ R^{4d}
`h` is `H` (linear) optionally composed with `f ∈ {id, tanh, exp}`.

## Covariance conventions — READ THIS FIRST (A1)

`R` means different things in different models. **Never assume `Cov = R`.**

| model | `R` is | `Cov(eps_t)` | accessor |
|---|---|---|---|
| `GaussianObservation` | covariance | `R` | `covariance_eps()` |
| `StudentTObservation` | **SCALE** | `nu/(nu-2)·R`, `nu>2` only | `covariance_eps()` |
| `HeteroscedasticGaussianObservation` | — | `R_t` (time-varying) | `covariance_at(t)`, `covariances()` |
| `Saturation` / `Exponential` | covariance | `R` | `covariance_eps()` |

- **Fixed latents (P1.1):** `Cov(y_t | z_t) = Cov(eps_t)` — the table above,
  *not* `R` in general.
- **Random latents:** `Cov(y_t) = H P_z H^T + Cov(eps_t)` holds **only for linear
  `h`** and noise independent of `z`. `GaussianObservation.covariance_y(P_z)`
  and `StudentTObservation.covariance_y(P_z)` implement exactly this and validate
  `P_z` (symmetric, finite, PSD). The nonlinear models **refuse** `P_z`:
  linear propagation is invalid there — use Monte Carlo.
- **Student-t location:** `predict_mean()` returns `H z`, which is the mean only
  for `nu > 1`. For `nu <= 1` a `UserWarning` is emitted; use
  `predict_location()`, `has_mean`, `has_covariance`.

## Heteroscedasticity and correlation (B2)
- `linear`: `R_t = R0 + diag(q_t·alpha)`. **Off-diagonals of `R0` are preserved**,
  so covariances stay fixed while variances grow — correlations *decay* with `q`.
- `loglinear`: `R_t = diag(sigma_min² + exp(a + b·q_t))`. **Diagonal only:**
  cross-feature correlation is forced to zero. Comparing the two models
  therefore changes correlation structure as well as variance.
  Check `preserves_correlations` before comparing.

## Row/q alignment (B4)
The latent row count must equal `len(q)` **exactly**. For a sub-range use
`model.window(start, stop)`, which returns an explicitly aligned sub-model.
Silent `q[:T]` truncation is no longer permitted.

## Temporal independence (C5)
All models treat `t` as conditionally independent given the latents (and `q`).
`log_likelihood` is a plain sum and is valid **only** under that assumption.
No AR/temporal structure exists here; that is P1.3.

## Row masks (C2)
`log_likelihood(y, z, row_mask)`:
- `row_mask` must be a genuine **boolean** `(T,)` array (floats are rejected);
- an **empty selection raises** — it is not a likelihood of `0.0`;
- unmasked non-finite `log_prob` raises rather than returning `NaN`;
- row-local models evaluate **only** the selected rows, so a bad row you masked
  out cannot abort the call. Position-dependent models (heteroscedastic) are
  evaluated on the full row set to keep `q` aligned, then subset.
Use `fully_observed(dataset)` for rows where every feature is valid.

## Composition with P1.1 (C1)
P1.1's `noise_sigma` and P1.2's `R` model the **same** physical quantity.
`latent_stack(dataset)` therefore **rejects** datasets generated with
`noise_sigma > 0` (override: `allow_p11_noise=True`, which accepts the
double-counting). Generate P1.1 inputs with `noise_sigma=0.0`.

## Ground-truth separation / oracle-only (C3)
`latent_stack`, `true_mean`, `observation_matrix` read `dataset.ground_truth`.
They are **ORACLE ONLY**: for data generation and oracle scoring. An estimator
must never receive them — scoring a detector with
`log_prob(y, latent_stack(ds))` reads the answer key. Estimators receive only
`(y, H, model_parameters)`; P1.1's `get_observations()` is unchanged and locked.

## Experimental design note (B7)
Comparing a Student-t with scale `R` against a Gaussian with the same `R`
compares **different variances** (`nu/(nu-2)` apart). Experiments 2 and 6
therefore report both the unmatched comparison **and a variance-matched
control** (`R_t = R_g·(nu-2)/nu`), which isolates tail shape from scale.

## Numerical policy (A4)
Symmetry/PSD tolerances are **relative to matrix scale**. Conditioning is a
separate policy, `max_cond` (default `1e12`), reported as *ill-conditioned*,
never as *singular*. Empty matrices and non-finite input are rejected.

## Use
    python3 tests/run_p12_tests.py
    pytest tests/
    python3 examples/demo_p12.py --outdir artifacts

`artifacts/p12_summary.json` records the seed, library versions and model
fingerprints, and is covered by `MANIFEST.sha256` (C4/C6).

## Deferred to P1.3+
AR(1)/correlated noise is IMPLEMENTED in P1.3 (see P13_README.md);
baselines and hierarchy (P1.4); adaptation
(P1.5); missingness/reliability (P1.6); change-points (P1.7); persistence
(P1.8); identifiability (P1.9); calibration/adversarial (P1.10).
