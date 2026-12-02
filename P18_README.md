# AIS-0 P1.8 — Vocal-Event Persistence, Onset & Offset Detection
Layered on P1.1–P1.7 without modifying their audited library files.
## Scope
P1.7 asks *did the process change?* P1.8 asks *does that change form a
temporally meaningful event?* `change point != event onset` and
`return-to-baseline != confirmed offset` are enforced, not just stated.
## Core distinctions (kept separate throughout)
- Candidate onset vs confirmed onset vs confirmation time.
- Estimated offset vs offset-confirmation time; a delayed confirmation does
not automatically extend the event.
- Temporary evidence weakening vs event termination (hysteresis + gap bridging).
- Missing observation vs normal observation (missing is NEITHER support nor
offset; it only advances the uncertainty clock).
- Online filtering vs retrospective smoothing (the latter uses future data).
## State machine (`segmenter.py`)
`INACTIVE -> CANDIDATE -> ACTIVE -> ENDING -> INACTIVE`, plus `UNCERTAIN`.
Hysteresis: onset needs `s >= h_on`; offset needs `s < h_off` with `h_off<h_on`.
Confirmation needs `min_confirm_dur` of sustained evidence (measured in real
elapsed time, so irregular sampling is honoured). Offset is confirmed only after
evidence stays below `h_off` longer than `max_gap` (shorter dips are bridged). Rescuing an ENDING event requires
onset-level evidence (`s >= h_on`); the hysteresis band pauses the offset clock,
so post-offset noise cannot drag the estimated offset late (F4).
Non-monotonic timestamps raise; duplicate timestamps are legal. A candidate
that never confirms times out after `max_candidate_dur`; `h_on > 0` and
`uncertain_gap >= max_gap` are validated. Non-finite evidence at an observed
sample raises.
## Probabilistic arm (`hmm.py`)
Two-state Gaussian HMM. Forward pass = online `P(ACTIVE|y_{1:t})`;
forward-backward = retrospective `P(ACTIVE|y_{1:T})`. The geometric duration
assumption is documented and stress-tested (E24), not presented as universal.
## Evaluation (`evaluation.py`, `intervals.py`)
Half-open intervals; greedy one-to-one IoU matching; event-level and
frame-level precision/recall/F1; signed AND absolute onset/offset errors;
fragmentation (preds per true event) and merge (excess truths per prediction); candidate alarms kept separate from confirmed events.
## Experiments E1–E30 (`run_p18_experiments`)
Stable null · abrupt/gradual onset & offset · short transient · long event ·
brief dips · short/long gap pairs · closely spaced · overlapping · missing ·
low quality · AR(1) · multivariate · irregular sampling · prolonged gap ·
false candidates · brief false change · drift · channel shift · baseline
contamination · intermittent evidence · duration misspecification · boundary
uncertainty · online-vs-retrospective · hysteresis & gap-bridging sensitivity ·
missingness+uncertainty · heavy-tailed null.
## Use
python3 tests/run_p18_tests.py
pytest tests/
python3 examples/demo_p18.py --outdir artifacts     # committed evidence
python3 examples/demo_p18.py                        # default: dist/evidence
## Limitations
- Single-active-event representation: overlapping ground-truth events cannot be
emitted as two intervals (E11 documents the limit; no silent merging).
- Geometric HMM durations; persistence thresholds are not universally optimal.
- HMM transitions are per SAMPLE (geometric in frames); irregular sampling
  intervals are not modelled by the HMM comparator. The segmenter is the
  elapsed-time-aware arm; E16 maps its predictions onto the sampling grid.
- A persistent channel shift is statistically indistinguishable from an
unbounded event; cause attribution is out of scope.
- Synthetic only: nothing here validates real laughter/crying/shouting.
## Deferred to P1.9+
Channel identifiability, calibration and adversarial testing under real audio,
multi-event/overlap-aware decoding, source attribution.

## Audit remediation notes (1.8.1)
- Full hysteresis (F4): rescuing an ENDING event requires onset-level evidence
  (`s >= h_on`); the band `[h_off, h_on)` pauses the offset clock, so post-offset
  noise cannot drag the estimated offset late. `last_above_off_time` is recorded.
- Candidate lifecycle (F7a/b): a candidate that never confirms times out after
  `max_candidate_dur`; `finalize()` rejects a pending candidate even in UNCERTAIN.
  Config validates `h_on > 0` and `uncertain_gap >= max_gap`.
- Evidence finiteness (F5): non-finite evidence/timestamps at an observed sample
  raise; the AR(1) evidence arm is lag-aware across missing gaps.
- Metrics (F2): `fragmentation` = predictions per true event; `merge` = excess
  true events per prediction. They are distinct functionals.
- Irregular sampling (F3): persistence runs on elapsed time; E16 maps predictions
  onto the sampling grid before evaluation. HMM transitions are per sample
  (geometric in frames) and do not model irregular intervals — the segmenter is
  the elapsed-time-aware arm.
