# AIS-0 P1.7 — Change-Point Detection & Sequential Likelihood Testing

Layered on P1.1–P1.6 without modifying their audited library files.

## Scope
P1.7 asks: *when does accumulated evidence justify concluding the statistical
process changed?* It detects **statistical** change only. A detected mean shift
may be vocal behaviour, a channel change, microphone position, interference or
a feature-extraction failure — **change detection is not causal attribution**.

## Core distinctions (kept separate throughout)
- Statistical change ≠ physical cause.
- Likelihood ratio ≠ posterior probability.
- Conditional likelihood ≠ marginal likelihood (critical for correlated data).
- Simple-hypothesis LR ≠ composite GLR (GLR is maximised → not co-calibrated).
- CUSUM ≠ GLR ≠ Bayesian posterior decisions.
- Abrupt change ≠ gradual drift; temporary ≠ persistent.
- Per-observation FA ≠ per-sequence FA ≠ ARL0.

## Models
- Null predictive `p0(y_t|F_{t-1})`, alternative `p1(y_t|F_{t-1})`.
- Scalar AR(1) uses P1.3/P1.6 conventions: stationary variance `P`, lag-Δ
  conditional `N(φ^Δ·prev, P(1−φ^{2Δ}))`. Missing entries contribute 0.
- Known-variance Gaussian mean-shift increment:
  `ℓ = (μ1−μ0)/σ²·(y − (μ1+μ0)/2)`; drifts down under H0, up under H1.
- GLR mean shift `Λ = n(ȳ−μ0)²/(2σ²)`; GLR variance change
  `Λ = (n/2)(u − 1 − log u)`, `u = σ̂²/σ0²` (≥0, two-sided).
- Bayesian comparator: Normal-Normal conjugate BOCPD with geometric hazard.
  The prior/hazard are assumptions, not evidence.

## Calibration
- Wald SPRT boundaries `log((1−β)/α)`, `log(β/(1−α))` — valid only for iid
  simple hypotheses; NOT applied to GLR or heuristic scores.
- CUSUM/GLR thresholds are Monte-Carlo calibrated on null streams using a seed
  range DISJOINT from final evaluation.

## Experiments E1–E24 (`run_p17_experiments`)
Stable null · +/− known shifts · unknown shift (GLR) · small vs large ·
gradual drift · temporary shift · variance up/down · covariance change ·
correlated-feature false alarms · AR(1) conditional vs independence misuse ·
missingness (null & change) · low quality · MNAR loss · channel-like shift ·
multiple changes · short-lived changes · correlated gradual drift · null
misspecification (heavy tails) · calibration/eval split · CUSUM vs GLR vs
Bayesian. All multi-seed; FA/delay reported with Wilson CIs.

## Use
    python3 tests/run_p17_tests.py
    pytest tests/
    python3 examples/demo_p17.py --outdir artifacts     # committed evidence
    python3 examples/demo_p17.py                        # default: dist/evidence

## Limitations
- Synthetic; no real-audio validation. GLR/Bayesian thresholds are not
  universal. A maximised LR has no simple-hypothesis calibration. No universal
  false-alarm guarantee. Detected changes carry no cause. MNAR missingness can
  hide real changes (E17). Heavy-tailed nulls inflate Gaussian-detector FAs (E22).

## Deferred to P1.8+
Vocal-event persistence, onset/offset detection, streaming pipeline, adaptive
baselines, source attribution.
