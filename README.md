# AIS-0 — Ground-Truth-First Synthetic Data, Observation Models, Temporal Noise, Baselines & Adaptation

Seven layered phases. P1.7 adds sequential change-point detection; no event-persistence/onset detectors yet.

| phase | package | scope |
|---|---|---|
| P1.1 | `ais0/` | latent ground truth + observation channel + missingness |
| P1.2 | `ais0/observation/` | how latents become noisy observations (independent across t) |
| P1.3 | `ais0/temporal/` | AR(1) temporally correlated noise |
| P1.4 | `ais0/hierarchical/` | speaker baselines, variance components, shrinkage, GLS |
| P1.5 | `ais0/adaptation/` | baseline adaptation, timescales, gating, anchor/candidate |
| P1.6 | `ais0/missingness/` | missingness mechanisms, partial likelihoods, quality, information |

See `P12_README.md`, `P13_README.md`, `P14_README.md`, `P15_README.md`, `P16_README.md`, and `P17_README.md` for the phase-specific contracts.

## Layout
- `ais0/config.py` — validated configuration dataclasses
- `ais0/validation.py` — strict validation (`ConfigError`)
- `ais0/provenance.py` — config fingerprint + environment versions
- `ais0/generator.py` — `SyntheticGenerator` / `SyntheticDataset` / `GroundTruth`
- `ais0/visualize.py` — diagnostic plots (matplotlib optional)
- `ais0/observation/` — P1.2 observation models
- `ais0/temporal/` — P1.3 AR(1) noise and innovation diagnostics
- `ais0/hierarchical/` — P1.4 hierarchical speaker-baseline models and estimators
- `ais0/adaptation/` — P1.5 baseline adaptation, multiple timescales, anchor/candidate
- `ais0/missingness/` — P1.6 missingness, unreliable observations, uncertainty propagation
- `ais0/changepoint/` — P1.7 sequential change-point detection (LLR, CUSUM, GLR, Bayesian comparison)
- `tools/` — snapshot writer/verifier with SHA-256 manifest
- `tests/` — pytest suite + per-phase self-contained runners
- `examples/` — `demo.py`, `demo_p12.py`, `demo_p13.py`, `demo_p14.py`, `demo_p15.py`, `demo_p16.py`, `demo_p17.py`

## P1.1 model
For each time index t = 0..T-1:

    y[t] = theta[t] + b[t] + u[t] + c[t] + eps[t]

- theta : identity component — **constant** (no time-varying theta)
- b     : behavioural baseline (baseline + step + drift)
- u     : temporary events
- c     : recording-channel effects
- eps   : optional independent Gaussian measurement noise

Missingness is applied last as an explicit mask. Invalid cells are NaN in
`observations`; `valid_mask` records them. Ground truth is retained in full.

## Conventions
- Half-open intervals `[t_on, t_off)` throughout.
- Drift accrues `rate * dt * (t - t_onset)` and **freezes** at its last active
  value from `t_stop` onward. Because the signal persists, drift records report
  `t_off = T` and expose the freeze point separately as `t_freeze`.
- Event `amplitude` is the **peak** for every shape:
  - `rect`     : constant
  - `ramp`     : `(i+1)/n`, reaching the peak at the final active sample
  - `triangle` : symmetric tent, peak at the centre (two-sample plateau for even n)
  All shapes are strictly positive across the declared window, so a labelled
  interval never contains zero-padding.

## Ground-truth records (schema v2)
Every record carries `t_on`, `t_off`, `dimensions`, `realized`,
`t_first_active`, `t_last_active` (exclusive) and `peak_magnitude`.

- `dimensions` lists **only** dimensions with a non-zero realised contribution.
- `realized=False` marks a declared spec that produced no signal.
  **Evaluation code must filter on `realized`.**
- Records are derived from each component's own contribution, so overlapping
  events never contaminate one another's labels.

## Use

    python3 examples/demo.py     --outdir artifacts
    python3 examples/demo_p12.py --outdir artifacts
    python3 examples/demo_p13.py --outdir artifacts
python3 examples/demo_p14.py --outdir artifacts
python3 examples/demo_p15.py --outdir artifacts
python3 examples/demo_p16.py --outdir artifacts
python3 examples/demo_p17.py --outdir artifacts

    python3 tests/test_generator.py    # P1.1 self-contained runner
    python3 tests/run_p12_tests.py     # P1.2 self-contained runner
    python3 tests/run_p13_tests.py     # P1.3 self-contained runner
python3 tests/run_p14_tests.py     # P1.4 self-contained runner
python3 tests/run_p15_tests.py     # P1.5 self-contained runner
python3 tests/run_p16_tests.py     # P1.6 self-contained runner
python3 tests/run_p17_tests.py     # P1.7 self-contained runner
    pytest tests/                      # full suite
    pip install -e ".[dev]"            # optional install

Do **not** run the tests with `python -O`; the suite refuses to start because
stripped assertions would make it pass vacuously.

## Reproducibility
Generation deep-copies the config, so later caller edits cannot alter an
existing dataset's provenance. `dataset.metadata` records the seed, scalars,
`config_hash` (SHA-256), bit-generator name and library versions. The P1.2-P1.7
demo summaries record seed, versions and model fingerprints.

NumPy does not guarantee `Generator` stream stability across releases: an
archived dataset is reproducible **together with the recorded versions**.

Repository snapshots:

    python tools/make_snapshot.py --manifest MANIFEST.sha256 --text dist/snapshot.txt
    python tools/verify_snapshot.py --manifest MANIFEST.sha256

## Leakage discipline
`get_observations()` returns only `{timestamps, observations, valid_mask}` —
fresh, write-locked copies. Estimators MUST consume only that view.
`dataset.metadata` is public and contains no generative payload.
`dataset.ground_truth`, `dataset.provenance`, and the P1.2/P1.3 bridges
(`latent_stack`, `true_mean`) are **oracle-only**: for data generation and
oracle scoring, never for estimator input.

## Limitations
- Synthetic data does not validate the model on real human voices.
- The additive observation model is a controlled assumption.
- A simulated channel shift is not a real microphone or room response.
- Perfect ground truth is only possible because this is synthetic.
- **Structural non-identifiability.** Even noiseless and fully observed,
  `theta` and `b0` are perfectly confounded (both constant), and a persistent
  channel offset is observationally identical to a permanent behavioural step.
  Metrics scoring those components separately are ill-posed by construction.
  Define evaluation on identifiable functionals (`y_pre_mask`, `theta + b0`,
  change locations). See `tests/test_identifiability.py`.

## Deferred
P1.8 and later: event persistence, onset/offset detection, channel
identifiability, calibration and adversarial testing, DSP, and any real-audio
pipeline. P1.7 implements sequential change-point detection (likelihood-ratio,
CUSUM, GLR, Bayesian comparison); see P17_README.md.
Full multivariate Kalman filtering for AR(1) with missing data remains deferred;
P1.4 marginalises missing rows by exact dense-covariance GLS and P1.6 adds the
exact scalar AR(1) missing-observation likelihood factorisation.

## 🗺️ Architecture

<!-- pyvisualizer:start -->
<!-- This diagram is auto-generated by py-code-visualizer. Do not edit by hand; run `py-code-visualizer readme` to refresh. -->

*150 functions · 299 calls · health F (55/100) — detail: module*

```mermaid
flowchart LR
    g0["anchor"]
    g1["diagnostics"]
    g2["model"]
    g3["trackers"]
    g4["visualize"]
    g5["config"]
    g6["generator"]
    g7["_numerics"]
    g8["baseline"]
    g9["diagnostics"]
    g10["model"]
    g11["variance"]
    g12["visualize"]
    g13["_numerics"]
    g14["base"]
    g15["gaussian"]
    g16["heteroscedastic"]
    g17["nonlinear"]
    g18["student_t"]
    g19["provenance"]
    g20["_p12_bridge"]
    g21["multivariate"]
    g22["scalar"]
    g23["validation"]
    g24["visualize"]
    g25["demo"]
    g26["demo_p12"]
    g27["demo_p13"]
    g28["test_adaptation_anchor"]
    g29["test_adaptation_ema"]
    g30["test_adaptation_gating"]
    g31["test_adaptation_kalman"]
    g32["test_api"]
    g33["test_demos"]
    g34["test_hierarchical_baseline"]
    g35["test_obs_experiments"]
    g36["test_obs_integrity"]
    g37["test_obs_numerics"]
    g38["test_obs_p11_integration"]
    g39["test_obs_student_t"]
    g40["test_properties"]
    g41["test_provenance"]
    g42["test_repo_hygiene"]
    g43["test_shapes"]
    g44["test_snapshot_tools"]
    g45["test_temporal_experiments"]
    g46["test_temporal_integration"]
    g47["test_temporal_likelihood"]
    g48["test_temporal_multivariate"]
    g49["test_temporal_scalar"]
    g50["test_visualize"]
    g0 -.-> g3
    g0 --> g5
    g1 -.-> g0
    g1 --> g2
    g1 --> g3
    g2 --> g6
    g2 --> g19
    g2 --> g21
    g2 --> g23
    g3 --> g5
    g4 --> g1
    g4 --> g2
    g4 --> g3
    g5 --> g23
    g6 -.-> g0
    g6 --> g5
    g6 --> g19
    g6 --> g23
    g7 --> g13
    g8 --> g5
    g8 --> g7
    g9 -.-> g3
    g9 --> g8
    g9 --> g10
    g9 -.-> g11
    g10 -.-> g2
    g10 --> g19
    g10 --> g22
    g11 --> g5
    g11 --> g7
    g12 -.-> g3
    g12 --> g8
    g12 --> g9
    g12 --> g10
    g12 -.-> g11
    g15 --> g5
    g15 --> g13
    g16 --> g13
    g17 --> g13
    g18 --> g13
    g25 --> g6
    g25 --> g24
    g26 --> g5
    g26 --> g6
    g26 --> g14
    g26 --> g15
    g26 --> g16
    g26 --> g18
    g26 --> g19
    g27 --> g19
    g27 --> g21
    g27 --> g22
    g28 -.-> g0
    g28 -.-> g2
    g28 --> g3
    g28 --> g5
    g28 --> g6
    g29 -.-> g0
    g29 --> g3
    g29 --> g5
    g31 --> g3
    g31 --> g5
    g32 --> g6
    g34 --> g8
    g35 --> g5
    g35 --> g14
    g35 --> g18
    g36 --> g5
    g36 --> g6
    g36 --> g14
    g36 --> g15
    g36 --> g16
    g36 --> g18
    g37 --> g13
    g38 --> g5
    g38 --> g6
    g38 --> g15
    g39 --> g18
    g40 --> g6
    g41 -.-> g0
    g41 --> g6
    g43 --> g6
    g45 --> g22
    g46 --> g5
    g46 --> g6
    g46 --> g20
    g47 --> g21
    g47 --> g22
    g48 --> g21
    g49 --> g22
    g50 --> g6
```

<sub>🔒 Deterministic, AST-verified — no code executed. Generated by [py-code-visualizer](https://github.com/haider1998/PyVisualizer).</sub>

<details>
<summary>📍 Jump to source (150 functions)</summary>

- [`ais0.adaptation.anchor.AnchorTracker.update`](ais0/adaptation/anchor.py#L165)
- [`ais0.adaptation.anchor.CandidateManager.observe`](ais0/adaptation/anchor.py#L78)
- [`ais0.adaptation.diagnostics._correlated_mse`](ais0/adaptation/diagnostics.py#L147)
- [`ais0.adaptation.diagnostics._run_anchor`](ais0/adaptation/diagnostics.py#L124)
- [`ais0.adaptation.diagnostics._run_tracker`](ais0/adaptation/diagnostics.py#L98)
- [`ais0.adaptation.diagnostics.run_p15_experiments`](ais0/adaptation/diagnostics.py#L168)
- [`ais0.adaptation.model.AdaptationConfig.normalized_params`](ais0/adaptation/model.py#L140)
- [`ais0.adaptation.model.AdaptationDataset.get_observations_view`](ais0/adaptation/model.py#L209)
- [`ais0.adaptation.model.AdaptationDataset.validate`](ais0/adaptation/model.py#L199)
- [`ais0.adaptation.model._drift_contrib`](ais0/adaptation/model.py#L219)
- [`ais0.adaptation.model.generate_adaptation_dataset`](ais0/adaptation/model.py#L235)
- [`ais0.adaptation.trackers.BaselineTracker.posterior_covariance`](ais0/adaptation/trackers.py#L102)
- [`ais0.adaptation.trackers.BaselineTracker.posterior_mean`](ais0/adaptation/trackers.py#L99)
- [`ais0.adaptation.trackers.CorrelationAwareTracker.flush`](ais0/adaptation/trackers.py#L411)
- [`ais0.adaptation.trackers.CorrelationAwareTracker.update`](ais0/adaptation/trackers.py#L395)
- [`ais0.adaptation.trackers.EMABaselineTracker.update`](ais0/adaptation/trackers.py#L143)
- [`ais0.adaptation.trackers.KalmanBaselineTracker._propagate`](ais0/adaptation/trackers.py#L265)
- [`ais0.adaptation.trackers.KalmanBaselineTracker.posterior_covariance`](ais0/adaptation/trackers.py#L292)
- [`ais0.adaptation.trackers.KalmanBaselineTracker.update`](ais0/adaptation/trackers.py#L295)
- [`ais0.adaptation.trackers._as_mean`](ais0/adaptation/trackers.py#L77)
- [`ais0.adaptation.visualize.plot_p15_diagnostics`](ais0/adaptation/visualize.py#L24)
- [`ais0.config.ExperimentConfig.__post_init__`](ais0/config.py#L150)
- [`ais0.config.ExperimentConfig.copy`](ais0/config.py#L170)
- [`ais0.config._vector`](ais0/config.py#L29)
- [`ais0.generator.SyntheticDataset.get_observations`](ais0/generator.py#L172)
- [`ais0.generator.SyntheticGenerator.generate`](ais0/generator.py#L184)
- [`ais0.generator.SyntheticGenerator.generate_channel_change`](ais0/generator.py#L342)
- [`ais0.generator.SyntheticGenerator.generate_drift`](ais0/generator.py#L317)
- [`ais0.generator.SyntheticGenerator.generate_missingness`](ais0/generator.py#L355)
- [`ais0.generator.SyntheticGenerator.generate_stable`](ais0/generator.py#L295)
- [`ais0.generator.SyntheticGenerator.generate_step`](ais0/generator.py#L305)
- [`ais0.generator.SyntheticGenerator.generate_temporary_event`](ais0/generator.py#L329)
- [`ais0.generator._make_record`](ais0/generator.py#L64)
- [`ais0.hierarchical._numerics.ensure_spd_with_report`](ais0/hierarchical/_numerics.py#L60)
- [`ais0.hierarchical._numerics.solve_spd`](ais0/hierarchical/_numerics.py#L137)
- [`ais0.hierarchical.baseline.SpeakerBaselineEstimator._session_gls_or_mean`](ais0/hierarchical/baseline.py#L180)
- [`ais0.hierarchical.baseline.SpeakerBaselineEstimator.credible_interval`](ais0/hierarchical/baseline.py#L297)
- [`ais0.hierarchical.baseline.SpeakerBaselineEstimator.estimate_speaker`](ais0/hierarchical/baseline.py#L240)
- [`ais0.hierarchical.baseline.SpeakerBaselineEstimator.fit_population`](ais0/hierarchical/baseline.py#L159)
- [`ais0.hierarchical.diagnostics.HierarchicalDiagnostics.posterior_calibration`](ais0/hierarchical/diagnostics.py#L222)
- [`ais0.hierarchical.diagnostics.run_p14_experiments`](ais0/hierarchical/diagnostics.py#L263)
- [`ais0.hierarchical.model._sample_noise_session`](ais0/hierarchical/model.py#L321)
- [`ais0.hierarchical.model.generate_hierarchical_dataset`](ais0/hierarchical/model.py#L345)
- [`ais0.hierarchical.variance.RobustHierarchicalEstimator.fit`](ais0/hierarchical/variance.py#L384)
- [`ais0.hierarchical.variance.VarianceComponentEstimator._collect`](ais0/hierarchical/variance.py#L99)
- [`ais0.hierarchical.variance.VarianceComponentEstimator.fit`](ais0/hierarchical/variance.py#L224)
- [`ais0.hierarchical.visualize.plot_p14_diagnostics`](ais0/hierarchical/visualize.py#L15)
- [`ais0.observation._numerics.batched_cholesky`](ais0/observation/_numerics.py#L138)
- [`ais0.observation._numerics.check_positive_definite`](ais0/observation/_numerics.py#L70)
- [`ais0.observation._numerics.check_psd`](ais0/observation/_numerics.py#L98)
- [`ais0.observation._numerics.cholesky_logdet`](ais0/observation/_numerics.py#L114)
- [`ais0.observation._numerics.locked_copy`](ais0/observation/_numerics.py#L26)
- [`ais0.observation._numerics.mahalanobis_sq`](ais0/observation/_numerics.py#L120)
- [`ais0.observation._numerics.require_symmetric`](ais0/observation/_numerics.py#L46)
- [`ais0.observation.base.ObservationModel.log_likelihood`](ais0/observation/base.py#L45)
- [`ais0.observation.gaussian.GaussianObservation.covariance_y`](ais0/observation/gaussian.py#L84)
- [`ais0.observation.gaussian.GaussianObservation.log_prob`](ais0/observation/gaussian.py#L72)
- [`ais0.observation.gaussian.GaussianObservation.predict_mean`](ais0/observation/gaussian.py#L61)
- [`ais0.observation.gaussian.GaussianObservation.sample`](ais0/observation/gaussian.py#L67)
- [`ais0.observation.heteroscedastic.HeteroscedasticGaussianObservation._R_at`](ais0/observation/heteroscedastic.py#L107)
- [`ais0.observation.heteroscedastic.HeteroscedasticGaussianObservation.covariance_at`](ais0/observation/heteroscedastic.py#L160)
- [`ais0.observation.heteroscedastic.HeteroscedasticGaussianObservation.log_prob`](ais0/observation/heteroscedastic.py#L151)
- [`ais0.observation.heteroscedastic.HeteroscedasticGaussianObservation.predict_mean`](ais0/observation/heteroscedastic.py#L135)
- [`ais0.observation.heteroscedastic.HeteroscedasticGaussianObservation.sample`](ais0/observation/heteroscedastic.py#L145)
- [`ais0.observation.heteroscedastic.HeteroscedasticGaussianObservation.variance_at`](ais0/observation/heteroscedastic.py#L171)
- [`ais0.observation.nonlinear._NonlinearGaussianBase.__init__`](ais0/observation/nonlinear.py#L17)
- [`ais0.observation.nonlinear._NonlinearGaussianBase.predict_mean`](ais0/observation/nonlinear.py#L35)
- [`ais0.observation.student_t.StudentTObservation.covariance_eps`](ais0/observation/student_t.py#L88)
- [`ais0.observation.student_t.StudentTObservation.log_prob`](ais0/observation/student_t.py#L77)
- [`ais0.observation.student_t.StudentTObservation.predict_location`](ais0/observation/student_t.py#L58)
- [`ais0.observation.student_t.StudentTObservation.predict_mean`](ais0/observation/student_t.py#L65)
- [`ais0.observation.student_t.StudentTObservation.sample`](ais0/observation/student_t.py#L69)
- [`ais0.provenance._canonical`](ais0/provenance.py#L19)
- [`ais0.provenance.config_fingerprint`](ais0/provenance.py#L43)
- [`ais0.provenance.version_info`](ais0/provenance.py#L48)
- [`ais0.temporal._p12_bridge.AR1GaussianObservation.log_prob`](ais0/temporal/_p12_bridge.py#L77)
- [`ais0.temporal._p12_bridge.AR1GaussianObservation.sample`](ais0/temporal/_p12_bridge.py#L68)
- [`ais0.temporal.multivariate.MultivariateAR1.innovations`](ais0/temporal/multivariate.py#L143)
- [`ais0.temporal.multivariate.MultivariateAR1.sample`](ais0/temporal/multivariate.py#L52)
- [`ais0.temporal.scalar.ScalarAR1.effective_sample_size`](ais0/temporal/scalar.py#L129)
- [`ais0.temporal.scalar.ScalarAR1.innovations`](ais0/temporal/scalar.py#L123)
- [`ais0.temporal.scalar.ScalarAR1.joint_covariance`](ais0/temporal/scalar.py#L77)
- [`ais0.temporal.scalar.ScalarAR1.log_likelihood`](ais0/temporal/scalar.py#L85)
- [`ais0.temporal.scalar.ScalarAR1.log_likelihood_conditional_only`](ais0/temporal/scalar.py#L113)
- [`ais0.temporal.scalar.ScalarAR1.log_likelihood_initial_only`](ais0/temporal/scalar.py#L102)
- [`ais0.temporal.scalar.ScalarAR1.sample`](ais0/temporal/scalar.py#L50)
- [`ais0.validation.as_int`](ais0/validation.py#L26)
- [`ais0.validation.as_int_pair`](ais0/validation.py#L82)
- [`ais0.validation.check_interval`](ais0/validation.py#L89)
- [`ais0.validation.finite_vector`](ais0/validation.py#L75)
- [`ais0.validation.require_sequence`](ais0/validation.py#L52)
- [`ais0.validation.validate_config`](ais0/validation.py#L132)
- [`ais0.validation.validate_missing`](ais0/validation.py#L112)
- [`ais0.visualize._missing_runs`](ais0/visualize.py#L12)
- [`ais0.visualize._span`](ais0/visualize.py#L31)
- [`ais0.visualize.plot_dataset`](ais0/visualize.py#L53)
- [`demo.main`](examples/demo.py#L41)
- [`demo_p12.run_experiments`](examples/demo_p12.py#L33)
- [`demo_p13._plot`](examples/demo_p13.py#L182)
- [`demo_p13.run_experiments`](examples/demo_p13.py#L25)
- [`test_adaptation_anchor._anchor`](tests/test_adaptation_anchor.py#L19)
- [`test_adaptation_anchor._run`](tests/test_adaptation_anchor.py#L29)
- [`test_adaptation_anchor.test_candidate_promotes_persistent_shift`](tests/test_adaptation_anchor.py#L55)
- [`test_adaptation_anchor.test_no_mutation_of_p11_and_p14_datasets`](tests/test_adaptation_anchor.py#L87)
- [`test_adaptation_ema.test_ema_has_no_probabilistic_covariance_and_reproducible`](tests/test_adaptation_ema.py#L88)
- [`test_adaptation_ema.test_zero_dt_no_update_and_backwards_time_rejected`](tests/test_adaptation_ema.py#L35)
- [`test_adaptation_gating.test_oracle_information_separation`](tests/test_adaptation_gating.py#L56)
- [`test_adaptation_kalman.test_apply_shift_moves_mean_not_covariance`](tests/test_adaptation_kalman.py#L133)
- [`test_adaptation_kalman.test_gated_update_equals_inflated_R_exact_bayes`](tests/test_adaptation_kalman.py#L21)
- [`test_adaptation_kalman.test_invalid_inputs_rejected_and_no_update_on_invalid`](tests/test_adaptation_kalman.py#L120)
- [`test_adaptation_kalman.test_multivariate_full_R_matches_direct_formula`](tests/test_adaptation_kalman.py#L36)
- [`test_adaptation_kalman.test_partial_dimensions_marginalised_exactly`](tests/test_adaptation_kalman.py#L142)
- [`test_adaptation_kalman.test_scalar_random_walk_reference_equations`](tests/test_adaptation_kalman.py#L8)
- [`test_adaptation_kalman.test_uncertainty_propagation_missing_grows_update_shrinks`](tests/test_adaptation_kalman.py#L95)
- [`test_api.test_empty_payloads_use_default_dim`](tests/test_api.py#L58)
- [`test_demos._load`](tests/test_demos.py#L22)
- [`test_demos._run`](tests/test_demos.py#L15)
- [`test_hierarchical_baseline.test_multivariate_posterior_and_credible_interval`](tests/test_hierarchical_baseline.py#L34)
- [`test_obs_experiments.test_exp2_heavy_tail_contamination`](tests/test_obs_experiments.py#L26)
- [`test_obs_integrity._masked_dataset`](tests/test_obs_integrity.py#L113)
- [`test_obs_integrity.test_hetero_row_q_misalignment_rejected`](tests/test_obs_integrity.py#L241)
- [`test_obs_integrity.test_outlier_robustness_with_matched_variance`](tests/test_obs_integrity.py#L36)
- [`test_obs_integrity.test_residuals_are_temporally_white`](tests/test_obs_integrity.py#L92)
- [`test_obs_integrity.test_row_mask_excludes_nan_rows`](tests/test_obs_integrity.py#L119)
- [`test_obs_integrity.test_student_t_covariance_y_parity`](tests/test_obs_integrity.py#L317)
- [`test_obs_integrity.test_student_t_location_semantics_for_small_nu`](tests/test_obs_integrity.py#L307)
- [`test_obs_numerics.test_mahalanobis_batched_matches_loop`](tests/test_obs_numerics.py#L67)
- [`test_obs_p11_integration._make_dataset`](tests/test_obs_p11_integration.py#L18)
- [`test_obs_p11_integration.test_p11_dataset_not_mutated`](tests/test_obs_p11_integration.py#L61)
- [`test_obs_student_t.test_log_prob_matches_reference`](tests/test_obs_student_t.py#L23)
- [`test_properties._random_cfg`](tests/test_properties.py#L41)
- [`test_properties.test_randomised_configs_roundtrip`](tests/test_properties.py#L77)
- [`test_provenance._cfg`](tests/test_provenance.py#L11)
- [`test_provenance.test_observation_view_is_a_copy`](tests/test_provenance.py#L83)
- [`test_provenance.test_observation_view_is_read_only`](tests/test_provenance.py#L73)
- [`test_provenance.test_view_values_equal_dataset`](tests/test_provenance.py#L102)
- [`test_repo_hygiene._read`](tests/test_repo_hygiene.py#L25)
- [`test_shapes._weights`](tests/test_shapes.py#L8)
- [`test_snapshot_tools._run`](tests/test_snapshot_tools.py#L9)
- [`test_temporal_experiments.test_exp8_joint_equals_factorized`](tests/test_temporal_experiments.py#L88)
- [`test_temporal_integration._make_dataset`](tests/test_temporal_integration.py#L16)
- [`test_temporal_integration.test_ar1_does_not_mutate_p11`](tests/test_temporal_integration.py#L45)
- [`test_temporal_integration.test_ar1_rejects_nonfinite_y`](tests/test_temporal_integration.py#L65)
- [`test_temporal_likelihood.test_joint_equals_factorized_multivariate`](tests/test_temporal_likelihood.py#L21)
- [`test_temporal_likelihood.test_joint_equals_factorized_scalar`](tests/test_temporal_likelihood.py#L12)
- [`test_temporal_multivariate.test_likelihood_factorizes`](tests/test_temporal_multivariate.py#L104)
- [`test_temporal_scalar.test_effective_sample_size_empirical`](tests/test_temporal_scalar.py#L176)
- [`test_temporal_scalar.test_log_likelihood_factorizes`](tests/test_temporal_scalar.py#L133)
- [`test_temporal_scalar.test_log_likelihood_matches_closed_form`](tests/test_temporal_scalar.py#L118)
- [`test_visualize._ds`](tests/test_visualize.py#L58)
</details>
<!-- pyvisualizer:end -->
