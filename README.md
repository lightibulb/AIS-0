# AIS-0 — Ground-Truth-First Synthetic Data, Observation Models, Temporal Noise, Baselines & Adaptation

Eight layered phases. P1.8 adds vocal-event persistence, onset and offset detection; no acoustic classification yet.

| phase | package | scope |
|---|---|---|
| P1.1 | `ais0/` | latent ground truth + observation channel + missingness |
| P1.2 | `ais0/observation/` | how latents become noisy observations (independent across t) |
| P1.3 | `ais0/temporal/` | AR(1) temporally correlated noise |
| P1.4 | `ais0/hierarchical/` | speaker baselines, variance components, shrinkage, GLS |
| P1.5 | `ais0/adaptation/` | baseline adaptation, timescales, gating, anchor/candidate |
| P1.6 | `ais0/missingness/` | missingness mechanisms, partial likelihoods, quality, information |
| P1.7 | `ais0/changepoint/` | sequential change-point detection (LLR, CUSUM, GLR, Bayesian) |
| P1.8 | `ais0/events/` | vocal-event persistence, onset/offset, hysteresis, gap bridging |

See `P12_README.md`, `P13_README.md`, `P14_README.md`, `P15_README.md`, `P16_README.md`, `P17_README.md`, `P18_README.md`, and `P18_README.md` for the phase-specific contracts.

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
- `ais0/events/` — P1.8 event persistence, onset/offset detection, boundary uncertainty
- `tools/` — snapshot writer/verifier with SHA-256 manifest
- `tests/` — pytest suite + per-phase self-contained runners
- `examples/` — `demo.py`, `demo_p12.py`, `demo_p13.py`, `demo_p14.py`, `demo_p15.py`, `demo_p16.py`, `demo_p17.py`, `demo_p18.py`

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
python3 examples/demo_p18.py --outdir artifacts

    python3 tests/test_generator.py    # P1.1 self-contained runner
    python3 tests/run_p12_tests.py     # P1.2 self-contained runner
    python3 tests/run_p13_tests.py     # P1.3 self-contained runner
python3 tests/run_p14_tests.py     # P1.4 self-contained runner
python3 tests/run_p15_tests.py     # P1.5 self-contained runner
python3 tests/run_p16_tests.py     # P1.6 self-contained runner
python3 tests/run_p17_tests.py     # P1.7 self-contained runner
python3 tests/run_p18_tests.py     # P1.8 self-contained runner
    pytest tests/                      # full suite
    pip install -e ".[dev]"            # optional install

Do **not** run the tests with `python -O`; the suite refuses to start because
stripped assertions would make it pass vacuously.

## Reproducibility
Generation deep-copies the config, so later caller edits cannot alter an
existing dataset's provenance. `dataset.metadata` records the seed, scalars,
`config_hash` (SHA-256), bit-generator name and library versions. The P1.2-P1.8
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
P1.9 and later: channel identifiability, calibration and adversarial testing,
DSP, and any real-audio pipeline. P1.7 implements sequential change-point
detection (likelihood-ratio, CUSUM, GLR, Bayesian comparison); P1.8 implements
event persistence, onset/offset detection and boundary uncertainty; see
P17_README.md and P18_README.md.
Full multivariate Kalman filtering for AR(1) with missing data remains deferred;
P1.4 marginalises missing rows by exact dense-covariance GLS and P1.6 adds the
exact scalar AR(1) missing-observation likelihood factorisation.

## Architecture (maintained by hand)

| layer | package | depends on |
|---|---|---|
| P1.1 ground truth | `ais0/` | numpy |
| P1.2 observation models | `ais0/observation/` | P1.1 |
| P1.3 temporal noise | `ais0/temporal/` | P1.2 |
| P1.4 hierarchical baselines | `ais0/hierarchical/` | P1.2, P1.3 |
| P1.5 adaptation | `ais0/adaptation/` | P1.1, P1.3, P1.4 |
| P1.6 missingness & reliability | `ais0/missingness/` | P1.2-P1.5 |
| P1.7 change-point detection | `ais0/changepoint/` | P1.3, P1.6 |
| P1.8 event persistence | `ais0/events/` | P1.5, P1.7 |

The previous auto-generated call graph went stale for four consecutive
releases; a hygiene test now forbids re-introducing it. Regenerate a fresh
snapshot with `tools/make_snapshot.py` instead.
