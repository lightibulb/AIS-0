# AIS-0 P1.4 — Speaker Baseline Estimation and Hierarchical Modelling

Layered on P1.1, P1.2, and P1.3 without modifying their audited library files.

## Scope
- Hierarchical Gaussian model: $y_{sji} = \mu + a_s + w_{sj} + \varepsilon_{sji}$ with $a_s \sim \mathcal{N}(0, B)$, $w_{sj} \sim \mathcal{N}(0, W)$, $\varepsilon_{sji} \sim \mathcal{N}(0, R_{sji})$.
- Variance-component estimation via Method of Moments (`mom`), Maximum Likelihood (`ml`), and Restricted Maximum Likelihood (`reml`), plus an explicitly labeled `RobustHierarchicalEstimator` for heavy-tailed/outlier data.
- Bayesian posterior estimation for $\theta_s = \mu + a_s$, shrinkage representation $m_s = \mu + \Lambda_s(\bar{y}_s - \mu)$, session-mean variance $\operatorname{Var}(\bar{y}_{sj} \mid a_s) = W + R/n_{sj}$, and AR(1) temporal covariance via GLS.
- Diagnostics: session-level ICC $= B/(B+W)$ vs observation-level ICC $= B/(B+W+R)$, multivariate anisotropy notes, effective independent information, identifiability/confounding diagnostics, posterior calibration, and Experiments 1–12.

## Boundaries & Scientific Limitations
- Statistical baseline only under an explicitly defined feature representation and observation model; not a permanent or complete biological speaker identity.
- Does not solve speaker identification or emotion recognition.
- Online adaptation, random walks / OU drift, baseline promotion/quarantine, change-point detection, CUSUM/Shiryaev-Roberts, and IMM/switching state-space models are **not** implemented here (deferred to P1.5+).

## Covariance & missing-data conventions (audit remediation)
- `residual_cov` R is the STATIONARY marginal residual covariance in all paths.
  With `ar1_A`, innovations are derived as Q = R - A R A^T (validated PD).
  `ar1_Q` is an explicit innovation override and REQUIRES `ar1_A`; the effective
  stationary covariance is recorded as `true_R` and in metadata.
- `ar1_phi` requires diagonal R (use `ar1_A = phi*I` for correlated features).
  `ar1_phi` and `ar1_A` are mutually exclusive. Heavy-tail noise combined with
  any AR(1) option is rejected (t-scaling destroys AR(1) correlation).
- B and W may be PSD (zero variance components); the known-covariance estimator
  minimally regularizes them and records `RegularizationInfo` / notes.
- Variance fitting uses fully observed rows only; partial rows and empty
  sessions are counted in `notes` (never silently dropped). The baseline
  estimator handles partial dimensions via a scale-aware prior-mean fill
  (recorded approximation) and AR(1) missing rows via exact GLS marginalisation.
- `method='reml'` is exact EM with a flat prior on mu; `log_likelihood` is the
  restricted objective l_full - 0.5 log|X^T Sigma^-1 X| (constant omitted).
  `ll_history` is non-decreasing for exact EM.
- `RobustHierarchicalEstimator` downweights speaker-level means only; W and R
  are frozen from the Gaussian REML initialization (documented limitation).
