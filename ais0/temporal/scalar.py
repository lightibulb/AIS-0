"""Scalar stationary AR(1): n_t = phi*n_{t-1} + eta_t, eta_t ~ N(0, Q).

CRITICAL: Q is INNOVATION variance. Stationary variance is
    sigma_n^2 = Q / (1 - phi^2).
The constructor requires EXACTLY ONE of innovation_variance/stationary_variance.
"""
import numpy as np


class ScalarAR1:
    """Scalar stationary AR(1). See module docstring."""

    def __init__(self, phi, innovation_variance=None, stationary_variance=None):
        if isinstance(phi, (bool, np.bool_)):
            raise ValueError("phi must be a real number, got boolean")
        phi = float(phi)
        if not np.isfinite(phi):
            raise ValueError("phi must be finite, got {}".format(phi))
        if abs(phi) >= 1.0:
            raise ValueError(
                "phi={} violates stationarity |phi| < 1; rejecting rather "
                "than clipping".format(phi))
        if (innovation_variance is None) == (stationary_variance is None):
            raise ValueError(
                "specify EXACTLY ONE of innovation_variance or stationary_variance "
                "(Q vs sigma_n^2 = Q/(1-phi^2) are different quantities)")
        if innovation_variance is not None:
            q = float(innovation_variance)
            if not np.isfinite(q) or q <= 0:
                raise ValueError("innovation_variance must be finite and positive")
            sigma2 = q / (1.0 - phi * phi)
        else:
            sigma2 = float(stationary_variance)
            if not np.isfinite(sigma2) or sigma2 <= 0:
                raise ValueError("stationary_variance must be finite and positive")
            q = sigma2 * (1.0 - phi * phi)
        self.phi = phi
        self.innovation_variance = q
        self.stationary_variance = sigma2

    def __repr__(self):
        return ("ScalarAR1(phi={!r}, innovation_var={!r}, stationary_var={!r})"
                .format(self.phi, self.innovation_variance, self.stationary_variance))

    def describe(self):
        return {"model": "ScalarAR1", "phi": self.phi,
                "innovation_variance": self.innovation_variance,
                "stationary_variance": self.stationary_variance}

    def sample(self, T, rng, init="stationary"):
        T = int(T)
        if T <= 0:
            raise ValueError("T must be positive, got {}".format(T))
        n = np.empty(T)
        if isinstance(init, str):
            if init == "stationary":
                n[0] = rng.normal(0.0, np.sqrt(self.stationary_variance))
            elif init == "zero":
                n[0] = 0.0
            else:
                raise ValueError(
                    "init must be 'stationary', 'zero' or a scalar; got {!r}"
                    .format(init))
        else:
            n[0] = float(init)
        eta = rng.normal(0.0, np.sqrt(self.innovation_variance), size=T - 1)
        for t in range(1, T):
            n[t] = self.phi * n[t - 1] + eta[t - 1]
        return n

    def autocovariance(self, k):
        return self.stationary_variance * (self.phi ** abs(int(k)))

    def autocorrelation(self, k):
        return self.phi ** abs(int(k))

    def joint_covariance(self, T):
        T = int(T)
        if T <= 0:
            raise ValueError("T must be positive")
        i = np.arange(T)
        k = np.abs(i[:, None] - i[None, :])
        return self.stationary_variance * (self.phi ** k)

    def log_likelihood(self, n, init_variance=None):
        n = np.asarray(n, dtype=float).ravel()
        if n.shape[0] == 0:
            raise ValueError("n must be non-empty")
        if not np.all(np.isfinite(n)):
            raise ValueError("n contains non-finite values")
        sigma0_sq = self.stationary_variance if init_variance is None else float(init_variance)
        if sigma0_sq <= 0:
            raise ValueError("init_variance must be positive")
        ll = -0.5 * (np.log(2.0 * np.pi) + np.log(sigma0_sq) + n[0] * n[0] / sigma0_sq)
        if n.shape[0] == 1:
            return float(ll)
        e = n[1:] - self.phi * n[:-1]
        q = self.innovation_variance
        ll += -0.5 * np.sum(np.log(2.0 * np.pi) + np.log(q) + e * e / q)
        return float(ll)

    def log_likelihood_initial_only(self, n, init_variance=None):
        n = np.asarray(n, dtype=float).ravel()
        if n.shape[0] == 0:
            raise ValueError("n must be non-empty")
        if not np.all(np.isfinite(n)):
            raise ValueError("n contains non-finite values")
        sigma0_sq = self.stationary_variance if init_variance is None else float(init_variance)
        if not np.isfinite(sigma0_sq) or sigma0_sq <= 0:
            raise ValueError("init_variance must be finite and positive")
        return float(-0.5 * (np.log(2.0 * np.pi) + np.log(sigma0_sq) + n[0] ** 2 / sigma0_sq))

    def log_likelihood_conditional_only(self, n):
        n = np.asarray(n, dtype=float).ravel()
        if not np.all(np.isfinite(n)):
            raise ValueError("n contains non-finite values")
        if n.shape[0] < 2:
            return 0.0
        e = n[1:] - self.phi * n[:-1]
        q = self.innovation_variance
        return float(-0.5 * np.sum(np.log(2.0 * np.pi) + np.log(q) + e * e / q))

    def innovations(self, n):
        n = np.asarray(n, dtype=float).ravel()
        if n.shape[0] < 2:
            return np.zeros(0)
        return n[1:] - self.phi * n[:-1]

    def effective_sample_size(self, T, method="asymptotic"):
        T = int(T)
        if T <= 0:
            raise ValueError("T must be positive")
        if method == "asymptotic":
            return float(T) * (1.0 - self.phi) / (1.0 + self.phi)
        if method == "finite":
            k = np.arange(1, T)
            rho = self.phi ** k
            w = 1.0 - k / float(T)
            return float(T) / (1.0 + 2.0 * float(np.sum(w * rho)))
        raise ValueError("unknown method {!r}".format(method))

    def effective_sample_size_empirical(self, sample_means, T):
        means = np.asarray(sample_means, dtype=float).ravel()
        if means.shape[0] < 2:
            raise ValueError("need at least 2 replicate means")
        T = int(T)
        if T <= 0:
            raise ValueError("T must be positive")
        var_mean = float(np.var(means, ddof=1))
        if var_mean <= 0:
            raise ValueError("replicate means have zero variance")
        return self.stationary_variance / var_mean
