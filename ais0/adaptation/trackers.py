"""Baseline trackers for P1.5.

EMABaselineTracker / RobustEMATracker
    HEURISTIC moving averages. State: b_t = b_{t-1} + g*lambda(dt)*(x_t-b_{t-1})
    (robust: Huber-clipped residual). Observation: x_t = b_t + v_t. Assumptions:
    locally constant baseline, time-aware relaxation. Timescale: T (lambda=1-e^{-dt/T}).
    Failure modes: absorbs temporary events (plain); robust delays genuine large
    shifts. Uncertainty: NONE (posterior_covariance raises); equivalent window ~ 2T/dt.

KalmanBaselineTracker
    EXACT linear-Gaussian filter (g=1). Random walk: b_t=b_{t-1}+w, w~N(0,Q_rate*dt).
    OU: b_t-mu = phi(b_{t-1}-mu)+w, phi=e^{-dt/T_b}, w~N(0,(1-phi^2)W).
    Observation: x_t = H b_t + v, v~N(0,R_t), H selects valid dims (exact
    marginalisation of missing dims). Gated update (0<g<1) is EXACT Bayes under
    inflated R_eff=(R+(1-g)HPH^T)/g (assumed-density projection of an
    ordinary/outlier mixture); g=0 -> predict only. Failure modes: RW variance
    grows without bound; OU reverts to a possibly wrong mu; max_rate cap breaks
    exactness (recorded). Uncertainty: full posterior covariance, information
    update P <- P - g*K S K^T (PSD since K S K^T <= P).

CorrelationAwareTracker
    Block-GLS commit wrapper (P1.3 integration). Buffers block_duration of data,
    commits ONE exact GLS block mean per dimension with variance from the assumed
    stationary AR(1)/OU correlation; missing entries marginalised by subsetting.
    NOT an arbitrary learning-rate cut. Trade-off: commit latency = block_duration.
    Cross-feature correlation within a block is ignored (diagonal approximation,
    documented; full multivariate block GLS deferred).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._numerics import (
    check_positive_definite,
    check_psd,
    correlation_matrix,
    ewma_lambda,
    gls_mean_and_variance,
    locked_copy,
    ou_phi,
    solve_spd,
)

__all__ = ["TrackerUpdate", "BaselineTracker", "EMABaselineTracker",
           "RobustEMATracker", "KalmanBaselineTracker", "CorrelationAwareTracker",
           "scalar_kalman_step"]


def scalar_kalman_step(mean, var, obs, q, r, gate=1.0):
    """Scalar reference: random-walk predict+update. Exact Bayes for gate=1;
    inflated-R interpretation for 0<gate<1. Returns (mean, var)."""
    Pp = float(var) + float(q)
    g = float(gate)
    if not 0.0 <= g <= 1.0:
        raise ValueError("gate must be in [0,1]")
    S = Pp + float(r)
    K = Pp / S
    m = float(mean) + g * K * (float(obs) - float(mean))
    P = Pp - g * K * S * K
    return m, P


@dataclass
class TrackerUpdate:
    t: float
    mean: np.ndarray
    covariance: Optional[np.ndarray]
    innovation: Optional[np.ndarray]
    gate_weight: float
    updated: bool
    notes: Tuple[str, ...] = ()


def _as_mean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        a = a.reshape((1,))
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("mean must be a finite non-empty 1-D vector")
    return a


def _effective_mask(x, valid_mask, d):
    if valid_mask is None:
        m = np.ones(d, dtype=bool)
    else:
        m = np.asarray(valid_mask, dtype=bool).ravel()
        if m.shape != (d,):
            raise ValueError(f"valid_mask shape {m.shape} != ({d},)")
    return m & np.isfinite(x)


class BaselineTracker:
    is_probabilistic = False

    def posterior_mean(self) -> np.ndarray:
        return self._mean.copy()

    def posterior_covariance(self) -> np.ndarray:
        raise NotImplementedError(
            "this tracker is a heuristic moving average, not a probabilistic state "
            "estimator; use KalmanBaselineTracker for posterior covariance")

    def prediction_at(self, t: float):
        """(mean, cov_or_None) predicted at time t WITHOUT advancing the clock."""
        raise NotImplementedError

    def reset(self, mean=None, t0: float = 0.0):
        if mean is not None:
            self._mean = locked_copy(_as_mean(mean), "mean")
        self._t = float(t0)

    def describe(self) -> Dict[str, Any]:
        raise NotImplementedError


class EMABaselineTracker(BaselineTracker):
    """Time-aware exponential moving average (heuristic; no covariance)."""

    def __init__(self, initial_mean, timescale, *, max_rate=None):
        self._mean = locked_copy(_as_mean(initial_mean), "initial_mean")
        self.d = self._mean.size
        self.timescale = float(timescale)
        if not np.isfinite(self.timescale) or self.timescale <= 0.0:
            raise ValueError("timescale must be finite and > 0")
        self.max_rate = None if max_rate is None else float(max_rate)
        if self.max_rate is not None and (not np.isfinite(self.max_rate) or self.max_rate <= 0.0):
            raise ValueError("max_rate must be finite and > 0")
        self._t = 0.0
        self._init_mean = self._mean.copy()

    def prediction_at(self, t: float):
        if float(t) < self._t:
            raise ValueError("time went backwards; EMA requires ordered timestamps")
        return self._mean.copy(), None

    def _increment(self, r, dt, lam, gate, measurement_cov):
        return lam * gate * r

    def update(self, x, t, *, measurement_cov=None, valid_mask=None,
               gate_weight=1.0) -> TrackerUpdate:
        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.d:
            raise ValueError(f"x shape {x.shape} != ({self.d},)")
        t = float(t)
        dt = t - self._t
        if dt < 0.0:
            raise ValueError("time went backwards; EMA requires ordered timestamps")
        g = float(gate_weight)
        if not np.isfinite(g) or not 0.0 <= g <= 1.0:
            raise ValueError("gate_weight must be in [0,1]")
        eff = _effective_mask(x, valid_mask, self.d)
        notes: List[str] = ["heuristic_ema"]
        if not np.any(eff):
            self._t = t
            return TrackerUpdate(t, self._mean.copy(), None, None, g, False,
                                 tuple(notes + ["no_valid_dimensions"]))
        lam = ewma_lambda(dt, self.timescale)
        r = np.where(eff, x - self._mean, 0.0)
        delta = self._increment(r, dt, lam, g, measurement_cov)
        delta = np.where(eff, delta, 0.0)
        if self.max_rate is not None:
            cap = self.max_rate * dt
            norm = float(np.linalg.norm(delta))
            if norm > cap > 0.0 or (norm > 0.0 and cap == 0.0):
                delta *= cap / norm
                notes.append("max_rate_capped")
        self._mean = locked_copy(self._mean + delta, "mean")
        self._t = t
        return TrackerUpdate(t, self._mean.copy(), None, r, g, True, tuple(notes))

    def reset(self, mean=None, t0: float = 0.0):
        super().reset(self._init_mean if mean is None else mean, t0)

    def describe(self):
        return {"model": "EMABaselineTracker", "d": self.d,
                "timescale": self.timescale, "max_rate": self.max_rate,
                "probabilistic": False}


class RobustEMATracker(EMABaselineTracker):
    """Huber-influence EMA: psi(r)=clip(r, +-k*s), s=sqrt(diag(R)) (default s=1).

    Bounded influence, NOT suppression: a persistent genuine shift still moves
    the baseline at rate lambda*k*s per step.
    """

    def __init__(self, initial_mean, timescale, *, huber_k=1.5, max_rate=None):
        super().__init__(initial_mean, timescale, max_rate=max_rate)
        self.huber_k = float(huber_k)
        if not np.isfinite(self.huber_k) or self.huber_k <= 0.0:
            raise ValueError("huber_k must be finite and > 0")

    def _increment(self, r, dt, lam, gate, measurement_cov):
        if measurement_cov is None:
            s = np.ones(self.d)
        else:
            R = np.asarray(measurement_cov, dtype=float)
            s = np.sqrt(np.diag(R)) if R.ndim == 2 else np.sqrt(np.abs(R.ravel()))
        bound = self.huber_k * s
        psi = np.clip(r, -bound, bound)
        return lam * gate * psi

    def describe(self):
        out = super().describe()
        out.update({"model": "RobustEMATracker", "huber_k": self.huber_k})
        return out


class KalmanBaselineTracker(BaselineTracker):
    """Exact linear-Gaussian baseline filter: random walk or OU (see module doc)."""
    is_probabilistic = True

    def __init__(self, initial_mean, initial_cov, *, transition="random_walk",
                 process_cov_rate=None, timescale=None, stationary_cov=None,
                 reversion_level=None, measurement_cov=None, max_rate=None):
        self._mean = locked_copy(_as_mean(initial_mean), "initial_mean")
        self.d = self._mean.size
        d = self.d
        P0 = np.asarray(initial_cov, dtype=float)
        if P0.ndim == 0 and d == 1:
            P0 = P0.reshape((1, 1))
        self._P = locked_copy(check_positive_definite(P0), "initial_cov")
        if transition not in ("random_walk", "ou"):
            raise ValueError(f"transition must be 'random_walk' or 'ou', got {transition!r}")
        self.transition = transition
        self.max_rate = None if max_rate is None else float(max_rate)
        if self.max_rate is not None and self.max_rate <= 0.0:
            raise ValueError("max_rate must be > 0")
        if transition == "random_walk":
            if process_cov_rate is None:
                raise ValueError("random_walk requires process_cov_rate")
            Q = np.asarray(process_cov_rate, dtype=float)
            if Q.ndim == 0 and d == 1:
                Q = Q.reshape((1, 1))
            self.Q_rate = locked_copy(check_psd(Q), "process_cov_rate")
            self.timescale = None
            self.W = None
            self.mu = None
        else:
            if timescale is None or stationary_cov is None:
                raise ValueError("ou requires timescale and stationary_cov")
            self.timescale = float(timescale)
            if self.timescale <= 0.0:
                raise ValueError("timescale must be > 0")
            W = np.asarray(stationary_cov, dtype=float)
            if W.ndim == 0 and d == 1:
                W = W.reshape((1, 1))
            self.W = locked_copy(check_positive_definite(W), "stationary_cov")
            mu = np.zeros(d) if reversion_level is None else _as_mean(reversion_level)
            if mu.size != d:
                raise ValueError("reversion_level dimension mismatch")
            self.mu = locked_copy(mu, "reversion_level")
            self.Q_rate = None
        self._R_default = None if measurement_cov is None else \
            locked_copy(check_positive_definite(np.asarray(measurement_cov, dtype=float)),
                        "measurement_cov")
        self._t = 0.0
        self._init_mean = self._mean.copy()
        self._init_P = self._P.copy()

    def _propagate(self, dt):
        if self.transition == "random_walk":
            return self._mean.copy(), self._P + self.Q_rate * dt
        phi = ou_phi(dt, self.timescale)
        m = self.mu + phi * (self._mean - self.mu)
        P = phi * phi * self._P + (1.0 - phi * phi) * self.W
        return m, 0.5 * (P + P.T)

    def prediction_at(self, t: float):
        dt = float(t) - self._t
        if dt < 0.0:
            raise ValueError("time went backwards")
        if dt == 0.0:
            return self._mean.copy(), self._P.copy()
        return self._propagate(dt)

    def predict(self, t: float) -> np.ndarray:
        dt = float(t) - self._t
        if dt < 0.0:
            raise ValueError("time went backwards")
        if dt > 0.0:
            self._mean, self._P = self._propagate(dt)
            self._mean = locked_copy(self._mean, "mean")
            self._P = locked_copy(self._P, "cov")
        self._t = float(t)
        return self._mean.copy()

    def posterior_covariance(self) -> np.ndarray:
        return self._P.copy()

    def update(self, x, t, *, measurement_cov=None, valid_mask=None,
               gate_weight=1.0) -> TrackerUpdate:
        t = float(t)
        dt = t - self._t                      # capture BEFORE predict advances clock
        self.predict(t)
        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.d:
            raise ValueError(f"x shape {x.shape} != ({self.d},)")
        g = float(gate_weight)
        if not np.isfinite(g) or not 0.0 <= g <= 1.0:
            raise ValueError("gate_weight must be in [0,1]")
        R = measurement_cov if measurement_cov is not None else self._R_default
        if R is None:
            raise ValueError("measurement_cov required (no default supplied)")
        R = check_positive_definite(np.asarray(R, dtype=float))
        eff = _effective_mask(x, valid_mask, self.d)
        notes: List[str] = ["exact_kalman" if g == 1.0 else "gated_inflated_R"]
        if not np.any(eff):
            return TrackerUpdate(self._t, self._mean.copy(), self._P.copy(), None,
                                 g, False, tuple(notes + ["no_valid_dimensions"]))
        if g == 0.0:
            return TrackerUpdate(self._t, self._mean.copy(), self._P.copy(), None,
                                 g, False, tuple(notes + ["gate_zero"]))
        obs = np.flatnonzero(eff)
        P = self._P
        S = P[np.ix_(obs, obs)] + R[np.ix_(obs, obs)]
        S = 0.5 * (S + S.T)
        K = solve_spd(S, P[obs, :]).T          # P[:,obs] S^-1 via Cholesky, no inv
        r = x[obs] - self._mean[obs]
        delta = g * (K @ r)
        g_eff = g
        if self.max_rate is not None and dt > 0.0:
            cap = self.max_rate * dt
            norm = float(np.linalg.norm(delta))
            if norm > cap > 0.0:
                g_eff *= cap / norm
                delta *= cap / norm
                notes.append("max_rate_capped")
        M = K @ S @ K.T
        P_new = P - g_eff * M
        P_new = 0.5 * (P_new + P_new.T)
        self._mean = locked_copy(self._mean + delta, "mean")
        self._P = locked_copy(P_new, "cov")
        r_full = np.zeros(self.d)
        r_full[obs] = r
        return TrackerUpdate(self._t, self._mean.copy(), self._P.copy(), r_full,
                             g, True, tuple(notes))

    def apply_shift(self, delta, *, note="candidate_promotion"):
        """External evidence-based mean shift (promotion). NOT a Bayesian update;
        covariance is left unchanged and the event is recorded by the caller."""
        delta = np.asarray(delta, dtype=float).ravel()
        if delta.size != self.d or not np.all(np.isfinite(delta)):
            raise ValueError("delta must be a finite vector of matching dimension")
        self._mean = locked_copy(self._mean + delta, "mean")

    def reset(self, mean=None, t0: float = 0.0):
        self._mean = locked_copy(self._init_mean if mean is None else _as_mean(mean), "mean")
        self._P = self._init_P.copy()
        self._t = float(t0)

    def describe(self):
        return {"model": "KalmanBaselineTracker", "d": self.d,
                "transition": self.transition, "timescale": self.timescale,
                "max_rate": self.max_rate, "probabilistic": True}


class CorrelationAwareTracker:
    """Block-GLS commit wrapper integrating P1.3 (see module docstring).

    State/observation equations are those of `inner`; this wrapper changes the
    EFFECTIVE observation to one exact GLS block mean with correlation-derived
    variance. Assumption: stationary AR(1)/OU noise, constant R within a block,
    diagonal cross-feature approximation. Failure mode: commit latency; wrong
    phi mis-states block variance (reported, not hidden).
    """

    def __init__(self, inner, *, block_duration, correlation_phi=0.0, nominal_dt=1.0):
        self.inner = inner
        self.block_duration = float(block_duration)
        self.phi = float(correlation_phi)
        self.nominal_dt = float(nominal_dt)
        if self.block_duration <= 0.0 or self.nominal_dt <= 0.0:
            raise ValueError("block_duration and nominal_dt must be > 0")
        if not np.isfinite(self.phi) or abs(self.phi) >= 1.0:
            raise ValueError("|correlation_phi| < 1 required")
        self._buf: List[Tuple[float, np.ndarray, np.ndarray]] = []
        self._R = None
        self._g_min = 1.0
        self.last_block_info: Optional[Dict[str, Any]] = None

    def prediction_at(self, t):
        return self.inner.prediction_at(t)

    def posterior_mean(self):
        return self.inner.posterior_mean()

    def posterior_covariance(self):
        return self.inner.posterior_covariance()

    def update(self, x, t, *, measurement_cov=None, valid_mask=None, gate_weight=1.0):
        x = np.asarray(x, dtype=float).ravel().copy()
        m = np.ones(x.size, dtype=bool) if valid_mask is None else \
            np.asarray(valid_mask, dtype=bool).ravel().copy()
        R = np.eye(x.size) if measurement_cov is None else \
            np.asarray(measurement_cov, dtype=float).copy()
        if self._R is None:
            self._R = R
        elif not np.allclose(R, self._R, rtol=1e-9, atol=1e-12):
            raise ValueError("varying R within a correlation block is not supported (P1.6)")
        self._buf.append((float(t), x, m & np.isfinite(x)))
        self._g_min = min(self._g_min, float(gate_weight))
        if float(t) - self._buf[0][0] >= self.block_duration:
            return self.flush(float(t))
        return None

    def flush(self, t=None):
        if not self._buf:
            return None
        times = np.array([b[0] for b in self._buf])
        t_end = float(times[-1] if t is None else t)
        d = self._buf[0][1].size
        rho = correlation_matrix(times, self.phi, self.nominal_dt)
        mean = np.zeros(d)
        var = np.zeros(d)
        dim_ok = np.zeros(d, dtype=bool)
        Rdiag = np.diag(self._R)
        for j in range(d):
            idx = np.array([i for i, b in enumerate(self._buf) if b[2][j]], dtype=int)
            if idx.size == 0:
                mean[j] = self.inner.posterior_mean()[j]
                var[j] = 1e12 * max(1.0, float(Rdiag[j]))
                continue
            Sigma = float(Rdiag[j]) * rho[np.ix_(idx, idx)]
            y = np.array([self._buf[i][1][j] for i in idx])
            mean[j], var[j] = gls_mean_and_variance(y, Sigma)
            dim_ok[j] = True
        self.last_block_info = {
            "n": len(self._buf), "commit_t": t_end,
            "block_var_diag": var.tolist(),
            "n_eff_equiv": [float(Rdiag[j] / var[j]) if dim_ok[j] else 0.0
                            for j in range(d)],
            "phi_assumed": self.phi,
        }
        res = self.inner.update(mean, t_end, measurement_cov=np.diag(var),
                                valid_mask=dim_ok, gate_weight=self._g_min)
        self._buf = []
        self._R = None
        self._g_min = 1.0
        return res
