"""Innovation and residual diagnostics for AR(1) processes.

Three progressively weaker properties:
  (a) innovations are i.i.d.
  (b) innovations are uncorrelated (weaker than a)
  (c) innovations are approximately Gaussian (independent of a, b)
The ACF test can only test (b). Passing it does NOT prove (a) or (c).
"""
import numpy as np


def _acf_1d(x, max_lag):
    """Sample autocorrelation of a 1-D signal, lags 1..max_lag."""
    T = x.shape[0]
    if T < 2:
        return np.zeros(0)
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float(np.sum(x * x))
    max_lag = min(int(max_lag), T - 1)
    if denom <= 0:
        return np.zeros(max_lag)
    out = np.empty(max_lag)
    for k in range(1, max_lag + 1):
        out[k - 1] = float(np.sum(x[: T - k] * x[k:]) / denom)
    return out


def innovation_autocorrelation(e, max_lag=None):
    """Sample ACF of a 1-D series or per-feature ACF of a 2-D series."""
    e = np.asarray(e, dtype=float)
    if e.ndim == 1:
        if e.shape[0] < 2:
            return np.zeros(0)
        return _acf_1d(e, max_lag if max_lag is not None else e.shape[0] - 1)
    if e.ndim == 2:
        if e.shape[0] < 2:
            return np.zeros((e.shape[1], 0))
        L = max_lag if max_lag is not None else e.shape[0] - 1
        return np.stack([_acf_1d(e[:, j], L) for j in range(e.shape[1])])
    raise ValueError("e must be 1-D or 2-D")


def innovation_covariance(e):
    """Empirical covariance of an innovation sequence."""
    e = np.asarray(e, dtype=float)
    if e.ndim == 1:
        if e.shape[0] < 2:
            raise ValueError("need at least 2 samples")
        return np.array([[float(np.var(e, ddof=1))]])
    if e.shape[0] < 2:
        raise ValueError("need at least 2 rows")
    return np.cov(e.T, ddof=1)


def innovation_summary(e):
    """Mean, covariance, lag-1 ACF, and normality diagnostics."""
    e = np.asarray(e, dtype=float)
    if e.ndim == 1:
        e = e[:, None]
    out = {"n": int(e.shape[0]), "d": int(e.shape[1])}
    out["mean"] = e.mean(axis=0).tolist()
    if e.shape[0] > 1:
        out["covariance"] = innovation_covariance(e).tolist()
        acf = innovation_autocorrelation(e, max_lag=1)
        out["acf_lag1"] = (acf[:, 0] if acf.ndim == 2 else acf).tolist()
    s = e.std(axis=0, ddof=0)
    if np.all(s > 0):
        z = (e - e.mean(axis=0)) / s
        out["skewness"] = (z ** 3).mean(axis=0).tolist()
        out["kurtosis_excess"] = ((z ** 4).mean(axis=0) - 3.0).tolist()
    return out
