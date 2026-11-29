"""Multivariate stationary AR(1): n_t = A n_{t-1} + eta_t, eta_t ~ N(0, Q).

Q is INNOVATION covariance; P solves the Lyapunov equation P = A P A^T + Q.
Unstable A (spectral radius >= 1) is rejected.
"""
import numpy as np

from ._numerics import (
    cholesky_logdet, check_positive_definite, locked_copy, lyapunov_solve,
    mahalanobis_sq, require_stable,
)


class MultivariateAR1:
    """Stationary AR(1) in R^d."""

    def __init__(self, A, Q):
        A = locked_copy(A, "A", ndim=2)
        if A.shape[0] != A.shape[1]:
            raise ValueError("A must be square, got shape {}".format(A.shape))
        require_stable(A)
        d = A.shape[0]
        Q = check_positive_definite(Q, max_cond=None)
        if Q.shape != (d, d):
            raise ValueError(
                "Q shape {} incompatible with A shape {}".format(Q.shape, A.shape))
        self.A = A
        self.Q = locked_copy(Q, "Q")
        self.d = d
        P = lyapunov_solve(A, Q)
        P = check_positive_definite(P, max_cond=None)
        self.P = locked_copy(P, "P")
        L_P, logdet_P = cholesky_logdet(self.P)
        L_Q, logdet_Q = cholesky_logdet(self.Q)
        self._L_P = locked_copy(L_P, "L_P")
        self._logdet_P = logdet_P
        self._L_Q = locked_copy(L_Q, "L_Q")
        self._logdet_Q = logdet_Q

    def __repr__(self):
        return "MultivariateAR1(d={}, rho(A)={:.4f})".format(
            self.d, float(np.max(np.abs(np.linalg.eigvals(self.A)))))

    def describe(self):
        return {
            "model": "MultivariateAR1", "d": self.d,
            "A": self.A.tolist(), "Q_innovation": self.Q.tolist(),
            "P_stationary": self.P.tolist(),
            "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(self.A)))),
        }

    def sample(self, T, rng, init="stationary"):
        T = int(T)
        if T <= 0:
            raise ValueError("T must be positive")
        n = np.empty((T, self.d))
        if isinstance(init, str):
            if init == "stationary":
                n[0] = self._L_P @ rng.standard_normal(self.d)
            elif init == "zero":
                n[0] = 0.0
            else:
                raise ValueError("init must be 'stationary', 'zero' or a vector")
        else:
            n0 = np.asarray(init, dtype=float).ravel()
            if n0.shape != (self.d,):
                raise ValueError("init vector must have length {}".format(self.d))
            n[0] = n0
        eta = rng.standard_normal((T - 1, self.d)) @ self._L_Q.T
        for t in range(1, T):
            n[t] = self.A @ n[t - 1] + eta[t - 1]
        return n

    def lag_covariance(self, k):
        k = int(k)
        if k < 0:
            raise ValueError("lag k must be >= 0")
        return np.linalg.matrix_power(self.A, k) @ self.P

    def joint_covariance(self, T):
        T = int(T)
        if T <= 0:
            raise ValueError("T must be positive")
        d = self.d
        Sigma = np.zeros((T * d, T * d))
        powers = [np.eye(d)]
        for _ in range(1, T):
            powers.append(powers[-1] @ self.A)
        for i in range(T):
            for j in range(T):
                blk = slice(i * d, (i + 1) * d), slice(j * d, (j + 1) * d)
                if i == j:
                    Sigma[blk] = self.P
                elif i > j:
                    Sigma[blk] = powers[i - j] @ self.P
                else:
                    Sigma[blk] = self.P @ powers[j - i].T
        return Sigma

    def log_likelihood(self, n):
        n = np.asarray(n, dtype=float)
        if n.ndim != 2 or n.shape[1] != self.d:
            raise ValueError("n must be (T, {}), got {}".format(self.d, n.shape))
        T = n.shape[0]
        if T == 0:
            raise ValueError("n must be non-empty")
        if not np.all(np.isfinite(n)):
            raise ValueError("n contains non-finite values")
        d = self.d
        maha0 = mahalanobis_sq(n[0], self._L_P)
        ll = -0.5 * (d * np.log(2.0 * np.pi) + self._logdet_P + maha0)
        if T == 1:
            return float(ll)
        e = n[1:] - n[:-1] @ self.A.T
        maha = mahalanobis_sq(e, self._L_Q)
        ll += float(-0.5 * np.sum(d * np.log(2.0 * np.pi) + self._logdet_Q + maha))
        return float(ll)

    def _series(self, n):
        """Same guards as log_likelihood, shared by the partial factors (N9)."""
        n = np.asarray(n, dtype=float)
        if n.ndim != 2 or n.shape[1] != self.d:
            raise ValueError("n must be (T, {}), got {}".format(self.d, n.shape))
        if not np.all(np.isfinite(n)):
            raise ValueError("n contains non-finite values")
        return n

    def log_likelihood_initial_only(self, n):
        n = self._series(n)
        if n.shape[0] == 0:
            raise ValueError("n must be non-empty")
        maha0 = mahalanobis_sq(n[0], self._L_P)
        return float(-0.5 * (self.d * np.log(2.0 * np.pi) + self._logdet_P + maha0))

    def log_likelihood_conditional_only(self, n):
        n = self._series(n)
        if n.shape[0] < 2:
            return 0.0
        e = n[1:] - n[:-1] @ self.A.T
        maha = mahalanobis_sq(e, self._L_Q)
        return float(-0.5 * np.sum(self.d * np.log(2.0 * np.pi) + self._logdet_Q + maha))

    def innovations(self, n):
        n = np.asarray(n, dtype=float)
        if n.ndim != 2 or n.shape[1] != self.d:
            raise ValueError("n must be (T, {})".format(self.d))
        if n.shape[0] < 2:
            return np.zeros((0, self.d))
        return n[1:] - n[:-1] @ self.A.T

    def effective_sample_size_along(self, w, T):
        w = np.asarray(w, dtype=float).ravel()
        if w.shape != (self.d,):
            raise ValueError("w must have shape ({},)".format(self.d))
        T = int(T)
        if T <= 0:
            raise ValueError("T must be positive")
        var_w = float(w @ self.P @ w)
        if var_w <= 0:
            raise ValueError("w^T n_t is degenerate (zero variance)")
        power = np.eye(self.d)
        acc = 0.0
        for k in range(1, T):
            power = power @ self.A
            cov_k = float(w @ power @ self.P @ w)
            acc += 2.0 * (1.0 - k / float(T)) * (cov_k / var_w)
        return float(T) / (1.0 + acc)
