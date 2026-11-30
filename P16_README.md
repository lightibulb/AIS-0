# AIS-0 P1.6 — Missingness, Unreliable Observations & Uncertainty Propagation

Layered on P1.1–P1.5 without modifying their audited library files.

## The three distinctions (kept separate throughout)
- **Missingness ≠ measurement noise ≠ unreliability.** A missing cell carries NO
  measurement; an unreliable cell carries a measurement with elevated `R_t`.
- **Marginalisation ≠ imputation.** Missing dimensions are integrated out via
  the observed-subset marginal `y_O ~ N(mu_O, Sigma_{O,O})`; zero/mean
  imputation fabricates data and is implemented ONLY as an adversarial
  reference (`zero_impute`, `mean_impute`) to measure the failure.
- **Raw count ≠ information.** Information uses
  `I = H_O^T R_{O,O}^{-1} H_O` and P1.3 `N_eff` for correlated counts.

## Missingness mechanisms (`mechanisms.py`) — ground truth only
- MCAR `mcar_mask`: independent Bernoulli, `P(M|Y,Z)=P(M)`.
- MAR `mar_quality_mask`: `P(miss|q)=logistic(s·(τ−q))` — depends only on the
  OBSERVED quality q.
- MNAR `mnar_clip_mask` / `mnar_soft_mask`: missingness depends on the value
  itself (clipping). MNAR is NOT identifiable from observed data alone;
  simulating one mechanism never makes MNAR generally recoverable (E20).
Estimator APIs never accept mechanism parameters (pinned by tests).

## Likelihoods (`likelihood.py`)
- `marginal_gaussian_logpdf/loglikelihood`: per-row observed-subset marginal,
  Cholesky-based, no explicit inverse; empty subsets contribute exactly 0 and
  are counted (`n_empty_rows`), never treated as evidence; float masks and
  NaN-at-observed cells are rejected.
- `scalar_ar1_observed_log_likelihood`: EXACT for arbitrary missing patterns
  via the Markov factorisation
  `p(y_O) = N(y_t1;0,s2) · prod N(y_ti; phi^Di y_t{i-1}, s2(1-phi^{2Di}))`.
  Entries across a gap remain dependent (`phi^D ≠ 0`); dropping rows and
  assuming i.i.d. miscounts information (E11/E18). The O(T^2) dense reference
  (`..._dense`) cross-validates it and matches P1.3 `ScalarAR1.log_likelihood`
  when nothing is missing.

## Quality (`quality.py`)
`R(q) = R_min + (1-q) R_extra`; `q=0` is NOT missing; the mapping is an
experimental parameterisation, not a universal law; dimensions may deteriorate
unequally (general `R_extra`). A quality score is not automatically calibrated.

## Integration
- P1.4: consumed unchanged. `SpeakerBaselineEstimator` already marginalises
  partial rows (GLS / per-dim means, recorded notes); the variance fit uses
  complete rows only and REPORTS dropped partial rows (E16).
- P1.5: consumed unchanged. Fully-missing rows are predict-only (no fictitious
  update, P grows); partial rows update only observed dimensions (E6/E7/E17).
  Gating architecture is preserved; no gate redesign here.

## Experiments E1–E20 (`run_p16_experiments`)
E1 complete reference · E2 MCAR sweep · E3 MAR quality · E4 MNAR clipping ·
E5 feature-wise rates & Fisher info · E6 fully-missing steps · E7 consecutive
gaps · E8 irregular intervals · E9 heteroscedastic GLS · E10 correlated
features + partial rows · E11 AR(1) missing (factorised vs dense vs i.i.d.) ·
E12 missing + low quality · E13 zero imputation · E14 mean imputation ·
E15 ignoring quality (coverage) · E16 hierarchical under missingness ·
E17 adaptation safety · E18 correlated-as-independent (coverage) ·
E19 recovery after gaps · E20 MNAR identifiability.
All run across multiple seeds (`n_reps`), reporting means/stds/sample sizes.
`artifacts/p16_summary.json` (hashed) records seed, versions, fingerprints.

## Use
    python3 tests/run_p16_tests.py
    pytest tests/
    python3 examples/demo_p16.py --outdir artifacts     # committed evidence
    python3 examples/demo_p16.py                        # default: dist/evidence
Figures: `<outdir>/p16_diagnostics.png` (12 panels, SYNTHETIC-labelled).

## Scientific limitations
- Synthetic mechanisms are not real capture failures; MNAR results depend on
  the simulated clipping model.
- The E20 recovery assumes the threshold and truncation form are KNOWN; without
  that assumption the MNAR mean is not identifiable.
- MAR ignorability holds for likelihood-based inference under a correctly
  specified joint model; naive complete-case/observed-mean estimators can still
  be biased (E3 demonstrates this).
- Coverage statements assume Gaussianity and known covariances.
- Quality→covariance mappings are assumptions requiring independent validation.
- Nothing here validates real audio, emotion, or medical inference.

## Deferred to P1.7+
Change-point detection, sequential evidence accumulation, event persistence,
streaming missing-data pipelines, multivariate AR(1) missing-data filtering
beyond the scalar factorisation, mechanism estimation (selection/pattern-mixture
models), calibration of quality scores.

## Unresolved questions
- Optimal information accounting for mixed MCAR/MAR/MNAR patterns in one stream.
- Finite-sample coverage of GLS intervals under MNAR selection.
- Whether quality scores can be calibrated from residuals without circularity
  when missingness is MNAR.
