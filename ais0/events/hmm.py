"""Two-state hidden Markov event model (P1.8, probabilistic persistence).

States: 0 = ordinary, 1 = event. Emissions are Gaussian with state means mu0/mu1
and shared sigma. The forward pass yields ONLINE filtering probabilities
P(S_t | y_{1:t}); forward-backward yields RETROSPECTIVE smoothing probabilities
P(S_t | y_{1:T}) that use future data and must never be presented as causal.

LIMITATION (documented, tested in E24): the Markov chain implies a GEOMETRIC
event-duration distribution. Real event durations need not be geometric; this
model is a comparator, not a universal duration model.
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np

__all__ = ["TwoStateHMM"]


def _logsumexp(a, axis=None, keepdims=False):
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    out = m_safe + np.log(np.sum(np.exp(a - m_safe), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


class TwoStateHMM:
    def __init__(self, mu0=0.0, mu1=4.0, sigma=1.0, p_on=0.05, p_off=0.2,
                 init_event=0.01):
        for nm, v in (("sigma", sigma), ("p_on", p_on), ("p_off", p_off),
                      ("init_event", init_event)):
            v = float(v)
            if not np.isfinite(v) or v <= 0.0:
                raise ValueError(f"{nm} must be finite and > 0")
        if not (0.0 < float(p_on) < 1.0) or not (0.0 < float(p_off) < 1.0):
            raise ValueError("p_on and p_off must be in (0, 1)")
        if not (0.0 <= float(init_event) < 1.0):
            raise ValueError("init_event must be in [0, 1)")
        self.mu0, self.mu1, self.sigma = float(mu0), float(mu1), float(sigma)
        self.p_on, self.p_off = float(p_on), float(p_off)
        self.init_event = float(init_event)

    def _log_trans(self):
        return np.array([[np.log(1 - self.p_on), np.log(self.p_on)],
                         [np.log(self.p_off), np.log(1 - self.p_off)]])

    def _log_emit(self, y):
        def lg(mu):
            z = (y - mu) / self.sigma
            return -0.5 * np.log(2 * np.pi) - np.log(self.sigma) - 0.5 * z * z
        return np.stack([lg(self.mu0), lg(self.mu1)], axis=1)

    def _forward_alpha(self, y, mask):
        y = np.asarray(y, dtype=float).ravel()
        mask = np.asarray(mask, dtype=bool).ravel()
        T = y.size
        A = self._log_trans()
        E = self._log_emit(y)
        log_alpha = np.empty((T, 2))
        log_init = np.array([np.log(1 - self.init_event), np.log(self.init_event)])
        for t in range(T):
            prev = log_init if t == 0 else _logsumexp(log_alpha[t - 1][:, None] + A, axis=0)
            log_alpha[t] = prev + E[t] if mask[t] else prev
        return log_alpha

    def filter_probs(self, y, mask=None) -> np.ndarray:
        """Online P(S_t | y_{1:t}), shape (T, 2). Column 1 is the event probability."""
        y = np.asarray(y, dtype=float).ravel()
        if mask is None:
            mask = np.ones(y.size, dtype=bool)
        la = self._forward_alpha(y, mask)
        return np.exp(la - _logsumexp(la, axis=1, keepdims=True))

    def smooth_probs(self, y, mask=None) -> np.ndarray:
        """Retrospective P(S_t | y_{1:T}). USES FUTURE DATA (not causal)."""
        y = np.asarray(y, dtype=float).ravel()
        if mask is None:
            mask = np.ones(y.size, dtype=bool)
        mask = np.asarray(mask, dtype=bool).ravel()
        T = y.size
        A = self._log_trans()
        E = self._log_emit(y)
        la = self._forward_alpha(y, mask)
        lb = np.zeros((T, 2))
        for t in range(T - 2, -1, -1):
            nxt = lb[t + 1] + (E[t + 1] if mask[t + 1] else 0.0)
            lb[t] = _logsumexp(A + nxt[None, :], axis=1)
        lg = la + lb
        return np.exp(lg - _logsumexp(lg, axis=1, keepdims=True))

    @staticmethod
    def prob_intervals(event_prob, threshold=0.5) -> List[Tuple[int, int]]:
        """Contiguous index runs where event_prob >= threshold (half-open)."""
        flag = np.asarray(event_prob, dtype=float) >= float(threshold)
        out = []
        if flag.size == 0:
            return out
        padded = np.concatenate(([False], flag, [False]))
        diff = np.diff(padded.astype(int))
        for start in np.flatnonzero(diff == 1):
            end = np.flatnonzero(diff == -1)
            end = end[end > start][0]
            out.append((int(start), int(end)))
        return out
