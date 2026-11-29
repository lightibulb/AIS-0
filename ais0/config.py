"""Configuration dataclasses for AIS-0 P1.1.

Half-open intervals [t_on, t_off) throughout: onset active, offset not.
Units: indices are integer samples; dt is seconds/sample; rate is units/second;
magnitude, amplitude and offset are feature units.

theta is CONSTANT (L6): P1.1 has no time-varying identity component.
Every dataclass validates on construction; generate() re-validates a deep copy.
"""
import copy
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .validation import (
    ConfigError,
    as_float,
    as_float_vector,
    as_int,
    as_int_pair,
    finite_vector,
    require_sequence,
    validate_config,
    validate_shape,
)

DEFAULT_FEATURE_DIM = 3  # L2: one documented fallback for every entrypoint


def _vector(value, name):
    return as_float_vector(value, name).tolist()


@dataclass
class EventSpec:
    """Temporary event on [t_on, t_off). ``amplitude`` is the PEAK for every shape."""
    t_on: int
    t_off: int
    amplitude: List[float]
    shape: str = "rect"

    def __post_init__(self):
        self.t_on = as_int(self.t_on, "EventSpec.t_on")
        self.t_off = as_int(self.t_off, "EventSpec.t_off")
        if self.t_on < 0 or self.t_off < 0:
            raise ConfigError("EventSpec: negative index ({} {})".format(self.t_on, self.t_off))
        if self.t_on > self.t_off:
            raise ConfigError("EventSpec: start {} > end {}".format(self.t_on, self.t_off))
        self.amplitude = _vector(self.amplitude, "EventSpec.amplitude")
        self.shape = validate_shape(self.shape, "EventSpec.shape")


@dataclass
class ChannelSpec:
    """Channel change on [t_change, t_restore). None = persistent."""
    t_change: int
    offset: List[float]
    t_restore: Optional[int] = None

    def __post_init__(self):
        self.t_change = as_int(self.t_change, "ChannelSpec.t_change")
        if self.t_restore is not None:
            self.t_restore = as_int(self.t_restore, "ChannelSpec.t_restore")
        if self.t_change < 0 or (self.t_restore is not None and self.t_restore < 0):
            raise ConfigError("ChannelSpec: negative index")
        if self.t_restore is not None and self.t_change > self.t_restore:
            raise ConfigError("ChannelSpec: start {} > end {}".format(self.t_change, self.t_restore))
        self.offset = _vector(self.offset, "ChannelSpec.offset")


@dataclass
class StepSpec:
    """Behavioural step on [t_step, t_restore). None = persistent."""
    t_step: int
    magnitude: List[float]
    t_restore: Optional[int] = None

    def __post_init__(self):
        self.t_step = as_int(self.t_step, "StepSpec.t_step")
        if self.t_restore is not None:
            self.t_restore = as_int(self.t_restore, "StepSpec.t_restore")
        if self.t_step < 0 or (self.t_restore is not None and self.t_restore < 0):
            raise ConfigError("StepSpec: negative index")
        if self.t_restore is not None and self.t_step > self.t_restore:
            raise ConfigError("StepSpec: start {} > end {}".format(self.t_step, self.t_restore))
        self.magnitude = _vector(self.magnitude, "StepSpec.magnitude")


@dataclass
class DriftSpec:
    """Linear drift rate*dt*(t - t_onset), frozen from t_stop onward.

    H3: the SIGNAL persists past t_stop, so records report t_off = T (true
    support) and expose the freeze point separately as ``t_freeze``.
    """
    t_onset: int
    rate: List[float]
    t_stop: Optional[int] = None

    def __post_init__(self):
        self.t_onset = as_int(self.t_onset, "DriftSpec.t_onset")
        if self.t_stop is not None:
            self.t_stop = as_int(self.t_stop, "DriftSpec.t_stop")
        if self.t_onset < 0 or (self.t_stop is not None and self.t_stop < 0):
            raise ConfigError("DriftSpec: negative index")
        if self.t_stop is not None and self.t_onset > self.t_stop:
            raise ConfigError("DriftSpec: start {} > end {}".format(self.t_onset, self.t_stop))
        self.rate = _vector(self.rate, "DriftSpec.rate")


@dataclass
class MissingSpec:
    """Whole-row intervals, whole-row sample indices, and (t, dim) elements."""
    intervals: List[Tuple[int, int]] = field(default_factory=list)
    samples: List[int] = field(default_factory=list)
    elements: List[Tuple[int, int]] = field(default_factory=list)

    def __post_init__(self):
        self.intervals = [as_int_pair(iv, "MissingSpec.intervals")
                          for iv in require_sequence(self.intervals, "MissingSpec.intervals")]
        self.samples = [as_int(s, "MissingSpec.samples")
                        for s in require_sequence(self.samples, "MissingSpec.samples")]
        self.elements = [as_int_pair(el, "MissingSpec.elements")
                         for el in require_sequence(self.elements, "MissingSpec.elements")]
        for a, b in self.intervals:
            if a < 0 or b < 0 or a > b:
                raise ConfigError("MissingSpec.intervals: bad interval ({} {})".format(a, b))
        for t in self.samples:
            if t < 0:
                raise ConfigError("MissingSpec.samples: negative index {}".format(t))
        for t, dim in self.elements:
            if t < 0 or dim < 0:
                raise ConfigError("MissingSpec.elements: negative index ({} {})".format(t, dim))


@dataclass
class ExperimentConfig:
    duration: int = 200
    dt: float = 1.0
    feature_dim: int = DEFAULT_FEATURE_DIM
    seed: int = 0
    noise_sigma: float = 0.0
    identity_value: Optional[List[float]] = None
    baseline_value: Optional[List[float]] = None
    step: Optional[StepSpec] = None
    drift: Optional[DriftSpec] = None
    events: List[EventSpec] = field(default_factory=list)
    channel_changes: List[ChannelSpec] = field(default_factory=list)
    missing: MissingSpec = field(default_factory=MissingSpec)

    def __post_init__(self):
        self.duration = as_int(self.duration, "duration")
        self.feature_dim = as_int(self.feature_dim, "feature_dim")
        if self.duration <= 0:
            raise ConfigError("duration must be positive, got {}".format(self.duration))
        if self.feature_dim <= 0:
            raise ConfigError("feature_dim must be positive, got {}".format(self.feature_dim))
        self.seed = as_int(self.seed, "seed")
        self.dt = as_float(self.dt, "dt")
        self.noise_sigma = as_float(self.noise_sigma, "noise_sigma")
        if self.identity_value is not None:
            self.identity_value = finite_vector(self.identity_value, self.feature_dim,
                                                "identity_value").tolist()
        if self.baseline_value is not None:
            self.baseline_value = finite_vector(self.baseline_value, self.feature_dim,
                                                "baseline_value").tolist()
        self.events = require_sequence(self.events, "events")
        self.channel_changes = require_sequence(self.channel_changes, "channel_changes")
        validate_config(self)

    def copy(self) -> "ExperimentConfig":
        """Deep copy. generate() calls this so caller edits never leak in (C3)."""
        return copy.deepcopy(self)
