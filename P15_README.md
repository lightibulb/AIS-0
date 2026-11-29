# AIS-0 P1.5 — Baseline Adaptation and Multiple Timescales

Layered on P1.1–P1.4 without modifying their audited library files.
Research decomposition (NOT an identifiability claim):
`y_t = theta_t + b_t + u_t + c_t + n_t`.

## Timescales
- theta: random walk, increment cov `Q_theta * dt` (very slow; may be 0).
- b: OU `b_t - mu = phi (b_{t-1} - mu) + xi`, `phi = exp(-dt/T_b)`,
  `xi ~ N(0, (1-phi^2) W)` (stationary cov W; P1.3 Q/P discipline), OR random
  walk `b_t = b_{t-1} + w`, `w ~ N(0, Q_rate dt)`. OU is stationary and
  mean-reverting; RW is non-stationary. They are NOT interchangeable: OU
  reversion to a fixed mu gives a LEVEL-DEPENDENT ramp offset
  `L ~ (1-phi)(b-mu)/K` (Exp 2: short T_b under-tracks sustained drift), while
  a long T_b OU can still beat a noisy random walk. Neither dominates uniformly.
- u: temporary events (P1.1 EventSpec shapes); c: channel steps/drift; n: iid or
  stationary AR(1) with transition `phi I` (full cross-feature R is valid,
  `Q = (1-phi^2) R`).

## Methods (state eq / observation eq / assumptions / timescale / failure / uncertainty)
- **EMA** (heuristic): `b <- b + g lambda(dt) (x-b)`, `lambda = 1-exp(-dt/T)`.
  Locally constant baseline; time-aware for irregular dt (semigroup exact).
  Absorbs events; NO covariance (`posterior_covariance` raises). Window ~ 2T/dt.
- **Robust EMA**: Huber `psi(r)=clip(r, +-k sqrt(R_jj))`. Bounded influence,
  NOT suppression: persistent genuine shifts still move at rate lambda*k*s.
- **Kalman RW / OU** (exact for g=1): predict `P <- P + Q_rate dt` (RW) or
  `m <- mu+phi(m-mu)`, `P <- phi^2 P + (1-phi^2) W` (OU); update with valid-dim
  selector H, `S = HPH^T + R`, `K = PH^T S^-1` (Cholesky solve), `m += gKr`,
  `P <- P - g K S K^T`. Missing dims marginalised exactly; no observation ->
  predict only (P grows). Full posterior covariance.
- **Gating = inflated R**: for 0<g<=1 the gated update is EXACT Bayes under
  `R_eff = (R + (1-g) HPH^T)/g` (assumed-density projection of an
  ordinary/outlier mixture). g=0 -> no update. `max_rate` caps reduce effective
  g and are recorded.
- **CorrelationAwareTracker** (P1.3): buffers `block_duration`, commits ONE
  exact GLS block mean per dim with variance from stationary AR(1)/OU
  correlation. Regular-grid AR(1): `Var_GLS = R(1+phi)/(n(1-phi)+2phi) <=
  R/n_eff`. Irregular gaps: `rho(dt)=exp(-|dt|/tau)`, `tau=-dt_nom/ln(phi)`
  (phi>0 only; phi<0 has NO continuous-time embedding and requires regular
  sampling). Trade-off: commit latency = block_duration. Cross-feature block
  correlation is a documented diagonal approximation.

## Anchor / fast / candidate (kept distinct)
Anchor: slow conservative reference (should be gated). Fast: gated behavioural
tracker. Candidate: probationary mean; promote only if elapsed >= probation AND
`n_eff(phi) >= min_info` AND same-sign fraction >= persistence AND still
significant **against the frozen anchor-at-creation** (the live anchor may
drift; comparing against it would let evidence "dissipate"). Bounded anchor
jump (`max_promotion_step`). Promotion is an external evidence-based shift, NOT
a Bayesian update. No finite probation guarantees correct classification: long
events CAN false-promote (Exp 12), weak/brief shifts are missed.

## Gating mechanisms (none is a validated classifier)
1. OracleGate — ORACLE ONLY upper bound, queried by index; residual API raises.
2. ResidualGate — `g=1` for |z|<=k else `exp(-( |z|-k )^2/2)`.
3. HuberInfluenceGate — `g=min(1,k/|z|)`.
4. UncertaintyGate — `g=ref/(ref+mean diag R)` (reliability, not detection).
5. PersistenceGate — large residuals pass only after `required` consecutive
   same-sign large residuals.
Oracle, estimated and ungated results are reported in SEPARATE keys.

## Non-identifiability
A channel step and a behavioural step of equal magnitude/timing give IDENTICAL
observations, and a residual-gated tracker produces IDENTICAL trajectories on
both (asserted in Exp 11). Oracle gating separates them only by reading truth.
No tracker resolves this alone.

## Experiments (examples/demo_p15.py)
1 stable · 2 gradual drift · 3 sudden shift · 4 event contamination ·
5 repeated events · 6 anchor vs fast · 7 robust · 8 oracle vs estimated ·
9 correlated observations · 10 missing/unreliable · 11 channel confounding ·
12 delayed commit · 13 timescale sensitivity · 14 long-run stability.
`artifacts/p15_summary.json` records seed, versions, fingerprints, runtimes and
is covered by MANIFEST.sha256.

## Use
    python3 tests/run_p15_tests.py
    pytest tests/
    python3 examples/demo_p15.py --outdir artifacts

## Scientific limitations
Synthetic drift is not genuine longitudinal vocal change; the additive
decomposition is an experimental assumption; channel/vocal changes may be
non-identifiable; oracle gating is not implementable; robust adaptation can
suppress legitimate change; fast adaptation absorbs events; slow adaptation
lags; no probation guarantees correct classification; parameters need
independent validation on real recordings; a statistical baseline is not a
diagnosis. P1.5 does NOT do emotion recognition, medical inference or anomaly
detection.

## Deferred
- P1.6: full missingness / unreliable-observation framework, heteroscedastic
  correlated blocks, feature-estimator failure modelling.
- P1.7/P1.8: sequential event detection, evidence accumulation, persistence.
- Joint (theta, b) filtering with identifiability constraints; full multivariate
  block GLS; estimating phi/Q from data (P1.9); calibration/adversarial (P1.10).

## Unresolved mathematical questions
- Optimal probation length vs false-promotion/missed-change trade-off under
  correlated evidence (n_eff is a finite-sample approximation here).
- Principled separation of slow theta drift from persistent b shifts without
  oracle labels (structurally confounded in P1.1).
- Continuous-time embedding of negative AR(1) correlation (none exists).
- Moment-matched projection error of the gated (inflated-R) mixture update.
