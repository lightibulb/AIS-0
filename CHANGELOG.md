# Changelog
## 1.8.1 — P1.8 audit remediation (all 12 findings F1-F7)
### Fixed
- F1: hygiene SUBPACKAGE maps P1.8 -> events (unmapped future phases fail with a
  message, not KeyError); README table/layout/Use/architecture, pyproject
  description and package docstring cover P1.8.
- F2: `merge` is now excess true-event coverage per prediction (sum max(0,k-1));
  no longer identical to `fragmentation`. E28 assertion is strict; unit tests pin
  the two functionals apart.
- F3: irregular-sampling evaluation maps time-domain predictions onto the sampling
  grid (`times_to_index_intervals`); simulator exposes `true_intervals_time`.
  HMM per-sample (frame-based) transitions documented as a limitation.
- F4: full hysteresis — ENDING->ACTIVE rescue requires s >= h_on; the band pauses
  the offset clock, so post-offset noise no longer drags estimated_offset ~28
  frames late. `last_above_off_time` recorded.
- F5: AR(1) evidence is lag-aware across gaps (phi^Delta, sigma*sqrt(1-phi^{2D}));
  non-finite observed values/evidence/timestamps raise instead of cancelling.
- F6: E22 gating uses the segmenter's LIVE `has_open_event` state (causal);
  confirmation-latency leak documented.
- F7a-d: candidate timeout (`max_candidate_dur`); finalize() rejects pending
  candidates in UNCERTAIN; config validates h_on > 0 and uncertain_gap >= max_gap;
  duplicate E5 comment removed; demo provenance nests detector_parameters under
  model_fingerprints.
### Breaking
- `DetectedEvent.candidate_onset` removed (always equalled estimated_onset).
- ENDING->ACTIVE rescue now requires onset-level evidence (s >= h_on).
- EventSegmenterConfig rejects h_on <= 0 and uncertain_gap < max_gap.
### Notes
- All committed evidence regenerated under 1.8.1; manifest refreshed.

## 1.8.0 — P1.8 vocal-event persistence, onset & offset detection
### Added
- `ais0/events/`: half-open interval algebra + one-to-one IoU matching, an
  explicit causal state machine (INACTIVE/CANDIDATE/ACTIVE/ENDING/UNCERTAIN)
  with hysteresis, time-aware persistence, gap bridging and censored events;
  a two-state HMM giving online filtered vs retrospective smoothed event
  probabilities; event/frame-level evaluation metrics; 30 controlled
  experiments, demo, runner, tests and a 16-panel diagnostic figure.
### Notes
- Change point != event onset and return-to-baseline != confirmed offset are
  enforced by construction and pinned by tests. Missing samples never confirm
  or cancel; they only advance uncertainty. Detectors are strictly causal.

## 1.7.1 — audit remediation: detector wiring, seed separation, evidence
### Fixed
- H1/H2: every two-sided CUSUM now uses the slack-corrected down increment
  (-ell - delta^2/var). E16/E19 previously reported 100% false alarms purely
  because the bare -ell default has POSITIVE drift under H0. E19 adds a pure-null
  control; the tests are no longer vacuous.
- H3: calibration uses a reserved seed base (900000) disjoint from all evaluation
  offsets; E1/E2 previously replayed the calibration streams.
- H4/C7: iid and marginal likelihoods validate parameters before the empty-subset
  short circuit and reject non-finite observed values / means instead of NaN.
- C1: P1.6 E12 now DRAWS observations from R(q); adds MAE and a residual
  calibration ratio. C2: the figure plots real squared residuals, not jitter.
- C8: information accounting rejects duplicate / non-integer observed_dims.
- M4/M5: P1.7 variance panel uses the variance GLR; all 16 panels carry data.
- M6/M7: censored ARL0 + n_false_alarms_used; Wilson CIs on every arm.
- M8/M9/M10/M11: calibrated Bayesian threshold, paired channel/behaviour streams,
  AR(1)-conditional arm for gradual drift, E10 labelled non-detection.
- M12/M13/M15: Cholesky solve instead of inv; GLR parameter validation; finiteness.
- D2/D3/D4: hygiene gate DERIVES phase coverage from committed evidence; README
  table row for P1.7; stale auto-generated architecture block replaced.
- L: sprt_boundaries canonical name; 0-based CUSUM alarm indices; pytest-asyncio
  ini cruft removed; artifacts/*.png re-ignored.
### Deferred (needs new machinery, not a patch)
- Observed-subset predictive covariance API; three remaining adversarial demos;
  truncated-MLE bracket expansion; reps for P1.6 E17/E19.

## 1.7.0 — P1.7 change-point detection & sequential likelihood testing
### Added
- `ais0/changepoint/`: conditional predictive models (iid / AR(1) / multivariate),
  sequential LLR, one/two-sided CUSUM, mean & variance GLR, Bayesian BOCPD
  comparator, Monte-Carlo threshold calibration, FA/ARL0/delay metrics with
  Wilson CIs, 24 controlled experiments, demo, runner, tests, 16-panel plot.
### Notes
- Detects statistical change only; never attributes cause. LR != posterior.
- Conditional likelihoods used for correlated data; independence misuse shown
  to inflate evidence (E13). Calibration/evaluation seed streams are disjoint.

## 1.6.1 — audit remediation pass 1: evidence integrity & truthful metadata
### Fixed
- E2/E4: new hygiene gate `test_committed_evidence_is_wellformed_and_version_aligned`
  rejects whitespace-padded keys/strings, non-finite floats, missing provenance,
  and any artifact whose `versions.ais0` differs from the package version.
  All five committed summaries regenerated under one version/environment.
- D1: corrected the 1.6.0 claim "No changes to audited P1.1-P1.5 library files".
  In fact `ais0/adaptation/anchor.py` (candidate n_eff now uses informative
  timestamps via `correlation_matrix`, ignoring a missing trigger dimension) and
  `ais0/adaptation/gates.py` (`_standardized_residuals`; PersistenceGate sign from
  the standardised argmax dimension) were modified. Both are behaviour-preserving
  for the committed P1.5 experiments (phi=0 => identity correlation; no
  PersistenceGate used there), which the regenerated evidence confirms.
- D2: hygiene gate now pins P1.6 (P16_README, README P1.6/ais0.missingness/
  demo_p16, stale-deferral guard, CI tokens p16_summary.json + ais0.missingness,
  and the ais0.missingness import).
- D3: pyproject description, package docstring, README see-also and examples
  list now include P1.6.

## 1.6.0 — P1.6 missingness, unreliable observations & uncertainty propagation
### Added
- `ais0/missingness/`: MCAR/MAR/MNAR mask generators (mechanism is ground truth
  only), exact partial-observation marginal Gaussian likelihood (observed-subset
  covariance; empty subsets = zero information), exact scalar AR(1) missing-
  observation likelihood via Markov factorisation (+ dense reference),
  quality->covariance mapping (unreliable != missing), Fisher-information
  accounting, uncertainty/gap metrics, adversarial imputation references,
  20 controlled experiments (E1-E20), demo, runner, tests, 12-panel plot.
- `P16_README.md`; CI covers P1.6 runner/demo/-O guard/wheel import/artifact.
### Notes
- P1.4 estimators are consumed unchanged. TWO P1.5 files WERE changed in
  1.6.0 (see 1.6.1 correction below); the original blanket claim was wrong.
  P1.4/P1.5 estimators are
  consumed unchanged (they already marginalise missing dimensions); hygiene,
  snapshot and demo-default gates are extended, never weakened.
- MNAR is simulated, never claimed identifiable; oracle-assisted corrections
  are explicitly labeled.

## 1.5.1 — audit remediation (findings 1-3)
### Changed
- Hygiene gate pins P1.5 coverage: P15_README, README P1.5/ais0.adaptation/demo_p15,
  stale-deferral guard, CI tokens (p15_summary.json, ais0.adaptation, canary), and
  ais0.adaptation import; snapshot gate hashes artifacts/p15_summary.json.
- Demos default --outdir to dist/evidence (gitignored, manifest-excluded): a bare demo
  run can no longer dirty committed evidence; regeneration stays explicit.
- CI matrix documented stable-only; new non-gating future-python canary (3.15-dev,
  continue-on-error) warns early on prerelease interpreters.


## 1.5.0 — P1.5 baseline adaptation & multiple timescales
### Added
- `ais0/adaptation/`: multi-timescale generator (theta RW, b OU/RW, events,
  channel, iid/AR(1) noise), time-aware EMA, Huber robust EMA, exact Kalman
  random-walk/OU trackers, gated updates (exact inflated-R interpretation),
  correlation-aware block-GLS commit wrapper (P1.3), anchor/fast/candidate
  architecture with probationary promotion (frozen-reference significance),
  5 controlled gates (oracle is upper-bound only), metrics, 14 experiments,
  demo, runner, tests, plots.
- `P15_README.md`; CI covers P1.5 runner/demo/-O guard/wheel import/artifact.
### Notes
- No changes to audited P1.1-P1.4 library files. Missing dims marginalised
  exactly; negative AR(1) phi rejected on irregular grids (no OU embedding);
  channel vs behaviour non-identifiability made executable (Exp 11).

## 1.4.0 — P1.4 hierarchical speaker baselines; full audit remediation
### Added
- `ais0/hierarchical/`: generator, Bayesian shrinkage estimator, exact-EM
  ML/REML variance components, robust speaker-level IRLS, diagnostics,
  12 experiments, demo, runner, and tests.
- `tools/verify_snapshot.py --strict` (detects unlisted additive drift).
- CI covers P1.4 runner/demo/-O guard/wheel import/artifact upload; committed
  manifest is verified strictly BEFORE and AFTER evidence regeneration.
### Fixed
- Version/changelog/README/pyproject now describe P1.4 (no stale deferrals).
- `MANIFEST.sha256` is version-controlled and regenerated; demos write to
  `dist/evidence` in CI so committed artifacts are never mutated.
- REML is true restricted-likelihood EM (flat prior on mu); `log_likelihood`
  is the full-data marginal objective; `ll_history` exposes monotonicity.
- Unified AR(1) covariance semantics (R = stationary); `ar1_Q` requires
  `ar1_A`; `ar1_phi` requires diagonal R; heavy-tail + AR(1) rejected.
- PSD B/W accepted by the known-covariance estimator with recorded
  regularization; partial-row drops are reported; robust estimator records
  real regularization info; unused imports / dead code removed (ruff clean).
- Effective-information trace handles vector inputs; calibration uses
  `dataclasses.replace`; plot reuses precomputed experiments.

## 1.3.0 — P1.3 AR(1) temporal noise; audit remediation (M1-M8, N1-N10)

### Added
- `ais0/temporal/`: `ScalarAR1`, `MultivariateAR1`, `require_stable`,
  `lyapunov_solve`, innovation diagnostics, and `AR1GaussianObservation`.
  Q is INNOVATION covariance; P solves `P = A P A^T + Q`. Unstable A rejected.
- `P13_README.md` documenting the Q/P distinction, joint-vs-conditional
  likelihood, the no-`row_mask` contract, and effective sample size.
- `tests/test_temporal_*.py` (scalar, multivariate, likelihood, diagnostics,
  12 experiments, P1.1/P1.2 integration) and `tests/run_p13_tests.py`.
- `examples/demo_p13.py`: 12 controlled experiments + diagnostics plot.
- `tests/test_repo_hygiene.py`: a pytest gate for version/changelog consistency,
  dependency-list agreement, CI coverage, compilation, and E401-class imports.

### Fixed
- M1/M2/M3: version bumped to 1.3.0; changelog and README now describe P1.3;
  AR(1) is no longer listed as deferred.
- M4: `P13_README.md` added.
- M5/C6: P1.3 evidence lives in `artifacts/p13_summary.json` (version-controlled
  and hashed); the `.tmp/` scratch directory is removed and excluded.
- M6/M8: CI runs `run_p13_tests.py`, `demo_p13.py`, the P1.3 `-O` guard, uploads
  `p13_summary.json`, and the wheel test imports `ais0.temporal` as well.
- M7: `tests/test_demos.py` smoke-tests all three demos and asserts P1.3
  provenance and headline results.
- N1: `requirements-dev.txt` restored `hypothesis` (it had drifted out of sync
  with the `pyproject` dev extra, silently disabling property tests).
- N2: `tests/test_properties.py` uses `try/except ImportError` + `skipif` so the
  always-on randomised tests run even when hypothesis is absent.
- N3: six `import os, sys` statements split (E401) — `ruff check .` was failing.
- N4: `.tmp/` added to `.gitignore` and to the snapshot exclusion set.
- N5: `demo_p13` records model fingerprints, matching its docstring claim.
- N6/N7/N10: P12_README, package description and `ais0/__init__` docstrings
  updated for the three-phase scope.
- N9: `log_likelihood_initial_only` / `log_likelihood_conditional_only` now
  apply the same finiteness and shape guards as `log_likelihood`.

## 1.2.0 — P1.2 audit remediation (A1-A5, B1-B7, C1-C6)

### Breaking
- `HeteroscedasticGaussianObservation` requires `len(latent) == len(q)` exactly;
  use `window(start, stop)` for sub-ranges.
- `log_likelihood(row_mask=...)` requires boolean dtype, rejects an empty
  selection, and rejects non-finite `log_prob` instead of returning NaN.
- `latent_stack(dataset)` rejects P1.1 datasets with `noise_sigma > 0`
  (override `allow_p11_noise=True`).
- All model parameters are copied and write-locked.
- `check_positive_definite(R, max_cond=..., rtol=...)`: scale-relative
  tolerances; ill-conditioning reported as such. `check_psd` rejects non-finite
  and empty input.
- `additive_H` validates `d` and `output_dims`.
- `ExponentialObservation.max_log` must be finite and <= 700.

### Added
- `covariance_eps()` / `covariance_y()` on every model; Student-t
  `predict_location()`, `has_mean`, `has_covariance`, `UserWarning` for nu <= 1.
- `covariance_at/covariances/window`, `preserves_correlations`.
- `require_symmetric`, `model_fingerprint`, `describe()`.
- Log-linear overflow guard, finiteness checks, `P_z` validation.
- `tests/test_obs_integrity.py`.

### Changed
- Experiments 2 and 6 report variance-matched controls; exp8 pins its contract;
  the Student-t tail test uses nu=6 with a robust scale.
- `observation_matrix` delegates to `additive_H`.
- Packaging ships subpackages via `packages.find include=["ais0*"]`.

## 1.1.0 — P1.1 full audit remediation (C1-C3, H1-H5, M1-M6, L1-L6, S1, F00)
Record schema v2, config deep-copy, strict validation, locked dataset/views,
peak-normalised shapes, visualiser fixes, packaging/CI, snapshot tooling.
