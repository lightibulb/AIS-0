"""AIS-0 P1.8 -- Vocal-Event Persistence, Onset & Offset Detection.
Layered on P1.1-P1.7 without modifying their audited library files.
Change point != event onset; return-to-baseline != confirmed offset.
Ground-truth boundaries are evaluation-only; detectors are strictly causal.
"""
from .intervals import (EventInterval, overlap, iou, match_events,
                        intervals_to_mask, times_to_index_intervals)
from .segmenter import EventState, EventSegmenterConfig, DetectedEvent, EventSegmenter
from .hmm import TwoStateHMM
from .simulate import simulate_event_stream, make_evidence, shape_weights
from .evaluation import evaluate_segmentation, candidate_vs_confirmed
from .diagnostics import run_p18_experiments, DEFAULT_CONFIG
from .visualize import plot_p18_diagnostics

__all__ = [
    "EventInterval", "overlap", "iou", "match_events", "intervals_to_mask",
    "times_to_index_intervals",
    "EventState", "EventSegmenterConfig", "DetectedEvent", "EventSegmenter",
    "TwoStateHMM",
    "simulate_event_stream", "make_evidence", "shape_weights",
    "evaluate_segmentation", "candidate_vs_confirmed",
    "run_p18_experiments", "DEFAULT_CONFIG", "plot_p18_diagnostics",
]
