"""Deterministic, causal event state machine (P1.8).

Legal transitions only:
    INACTIVE --s>=h_on--> CANDIDATE
    CANDIDATE --support>=min_confirm_dur--> ACTIVE      (onset confirmed)
    CANDIDATE --s<h_off--> INACTIVE                     (cancelled)
    CANDIDATE --elapsed>max_candidate_dur--> INACTIVE   (timed out, F7a)
    ACTIVE   --s<h_off--> ENDING
    ENDING   --s>=h_on--> ACTIVE                        (strong rescue, F4)
    ENDING   --h_off<=s<h_on--> ENDING                  (band pauses offset clock)
    ENDING   --below h_off longer than max_gap--> INACTIVE (offset confirmed)
    {CANDIDATE,ACTIVE,ENDING} --missing > uncertain_gap--> UNCERTAIN
    UNCERTAIN --observation resumes--> previous state

Rules enforced here:
* FULL hysteresis (F4): evidence in [h_off, h_on) never starts/confirms/rescues;
  it only holds state, so post-offset noise cannot drag the estimated offset late.
* A missing observation NEVER confirms onset/offset and NEVER resets persistence;
  it only advances the uncertainty clock.
* Durations use elapsed time; the interval spanning a missing sample contributes
  zero support/gap time.
* Non-monotonic/non-finite timestamps raise; duplicate timestamps (dt=0) legal.
  Non-finite evidence at an OBSERVED sample raises (F5): pass observed=False.
* Estimated onset is RETROSPECTIVE; confirmation time is later. Never conflated.
* candidate_onset is a derived property (F7c): one source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

import numpy as np

__all__ = ["EventState", "EventSegmenterConfig", "DetectedEvent", "EventSegmenter"]


class EventState(Enum):
    INACTIVE = "inactive"
    CANDIDATE = "candidate"
    ACTIVE = "active"
    ENDING = "ending"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class EventSegmenterConfig:
    h_on: float = 2.5
    h_off: float = 1.0
    min_confirm_dur: float = 3.0
    max_gap: float = 5.0
    uncertain_gap: float = 6.0
    max_candidate_dur: float = 60.0

    def __post_init__(self):
        for nm in ("h_on", "h_off", "min_confirm_dur", "max_gap",
                   "uncertain_gap", "max_candidate_dur"):
            if not np.isfinite(float(getattr(self, nm))):
                raise ValueError(f"{nm} must be finite")
        if self.h_on <= 0.0:
            raise ValueError("h_on must be > 0 (onset needs positive evidence)")
        if not (self.h_off < self.h_on):
            raise ValueError("hysteresis requires h_off < h_on")
        if self.min_confirm_dur < 0 or self.max_gap < 0 or self.uncertain_gap < 0:
            raise ValueError("durations must be >= 0")
        if self.uncertain_gap < self.max_gap:
            raise ValueError(
                "uncertain_gap must be >= max_gap: a missing stretch shorter than "
                "the offset-confirmation window must not escalate to UNCERTAIN "
                "before an observed gap could confirm an offset")
        if self.max_candidate_dur <= 0 or self.max_candidate_dur < self.min_confirm_dur:
            raise ValueError("max_candidate_dur must be > 0 and >= min_confirm_dur")


@dataclass
class DetectedEvent:
    estimated_onset: float
    confirmation_time: float
    estimated_offset: Optional[float] = None
    offset_confirmation_time: Optional[float] = None
    last_above_off_time: Optional[float] = None
    censored: bool = False
    uncertain: bool = False

    @property
    def candidate_onset(self) -> float:
        """Derived (F7c): the candidate onset IS the estimated onset."""
        return self.estimated_onset

    @property
    def duration(self) -> Optional[float]:
        return None if self.estimated_offset is None else \
            self.estimated_offset - self.estimated_onset


class EventSegmenter:
    def __init__(self, config: EventSegmenterConfig):
        self.cfg = config
        self.state = EventState.INACTIVE
        self._prev_state: Optional[EventState] = None
        self._cand_onset: Optional[float] = None
        self._support = 0.0
        self._active_onset: Optional[float] = None
        self._confirm_time: Optional[float] = None
        self._last_above_off: Optional[float] = None
        self._gap_start: Optional[float] = None
        self._gap_dur = 0.0
        self._missing_dur = 0.0
        self._prev_t: Optional[float] = None
        self._prev_obs = False
        self.uncertain = False
        self.events: List[DetectedEvent] = []
        self.candidate_onsets: List[float] = []
        self.rejected_candidates = 0
        self.states: List[EventState] = []

    @property
    def has_open_event(self) -> bool:
        """True iff an onset is confirmed and not yet emitted. Causal online
        gate for downstream consumers (F6)."""
        return self._active_onset is not None

    def step(self, t, s, observed=True) -> None:
        t = float(t)
        if not np.isfinite(t):
            raise ValueError("timestamp must be finite")
        if self._prev_t is not None and t < self._prev_t:
            raise ValueError(f"non-monotonic timestamp {t} after {self._prev_t}")
        s = float(s)
        if observed and not np.isfinite(s):
            raise ValueError(
                "non-finite evidence at an observed sample; pass observed=False "
                "for missing data")
        dt = 0.0 if self._prev_t is None else t - self._prev_t
        dur = dt if (observed and self._prev_obs) else 0.0
        cfg = self.cfg
        if not observed:
            self._missing_dur += dt
            if self.state in (EventState.CANDIDATE, EventState.ACTIVE,
                              EventState.ENDING):
                if self._missing_dur > cfg.uncertain_gap:
                    self._prev_state = self.state
                    self.state = EventState.UNCERTAIN
                    self.uncertain = True
            self._prev_t = t
            self._prev_obs = False
            self.states.append(self.state)
            return
        self._missing_dur = 0.0
        if self.state is EventState.UNCERTAIN:
            self.state = self._prev_state or EventState.INACTIVE
        self._prev_obs = True
        st = self.state
        if st is EventState.INACTIVE:
            if s >= cfg.h_on:
                self.state = EventState.CANDIDATE
                self._cand_onset = t
                self._support = 0.0
                self.candidate_onsets.append(t)
        elif st is EventState.CANDIDATE:
            if s >= cfg.h_on:
                self._support += dur
            elif s < cfg.h_off:
                self.state = EventState.INACTIVE
                self.rejected_candidates += 1
                self._cand_onset = None
                self._support = 0.0
            if self.state is EventState.CANDIDATE:
                if self._support >= cfg.min_confirm_dur:
                    self.state = EventState.ACTIVE
                    self._active_onset = self._cand_onset
                    self._confirm_time = t
                    self._last_above_off = t
                elif t - self._cand_onset > cfg.max_candidate_dur:
                    self.state = EventState.INACTIVE
                    self.rejected_candidates += 1
                    self._cand_onset = None
                    self._support = 0.0
        elif st is EventState.ACTIVE:
            if s >= cfg.h_off:
                self._last_above_off = t
            else:
                self.state = EventState.ENDING
                self._gap_start = t
                self._gap_dur = 0.0
        elif st is EventState.ENDING:
            if s >= cfg.h_on:
                self.state = EventState.ACTIVE
                self._last_above_off = t
            elif s >= cfg.h_off:
                pass  # hysteresis band: hold ENDING, offset clock paused
            else:
                self._gap_dur += dur
                if self._gap_dur > cfg.max_gap:
                    self._emit(t)
        self._prev_t = t
        self.states.append(self.state)

    def _emit(self, confirm_t: float) -> None:
        self.events.append(DetectedEvent(
            estimated_onset=self._active_onset,
            confirmation_time=self._confirm_time,
            estimated_offset=self._gap_start,
            offset_confirmation_time=confirm_t,
            last_above_off_time=self._last_above_off,
            censored=False, uncertain=self.uncertain))
        self._reset_event()

    def _reset_event(self) -> None:
        self.state = EventState.INACTIVE
        self._prev_state = None
        self._cand_onset = None
        self._support = 0.0
        self._active_onset = None
        self._confirm_time = None
        self._last_above_off = None
        self._gap_start = None
        self._gap_dur = 0.0
        self.uncertain = False

    def run(self, times, evidence, observed=None) -> List[DetectedEvent]:
        times = np.asarray(times, dtype=float).ravel()
        evidence = np.asarray(evidence, dtype=float).ravel()
        n = times.size
        if evidence.size != n:
            raise ValueError("evidence length mismatch")
        if observed is None:
            observed = np.ones(n, dtype=bool)
        observed = np.asarray(observed, dtype=bool).ravel()
        if observed.size != n:
            raise ValueError("observed length mismatch")
        for i in range(n):
            self.step(times[i], evidence[i], bool(observed[i]))
        self.finalize(times[-1] if n else None)
        return self.events

    def finalize(self, last_t: Optional[float] = None) -> None:
        """Close an open event (right-censored) or reject a pending candidate.
        Covers CANDIDATE and UNCERTAIN-with-pending-candidate (F7b)."""
        if self._active_onset is not None:
            off = self._last_above_off if self._last_above_off is not None else \
                (last_t if last_t is not None else self._active_onset)
            self.events.append(DetectedEvent(
                estimated_onset=self._active_onset,
                confirmation_time=self._confirm_time,
                estimated_offset=off,
                offset_confirmation_time=None,
                last_above_off_time=self._last_above_off,
                censored=True, uncertain=self.uncertain))
            self._reset_event()
        elif self._cand_onset is not None:
            self.rejected_candidates += 1
            self._reset_event()
