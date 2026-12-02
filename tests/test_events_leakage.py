"""Ground-truth and future-data separation (structural + behavioural)."""
import inspect

import numpy as np

from ais0.events import EventSegmenter, EventSegmenterConfig


def test_segmenter_api_cannot_receive_labels():
    sig = inspect.signature(EventSegmenter.step)
    for banned in ("truth", "label", "onset", "offset", "ground"):
        assert banned not in sig.parameters
    sig2 = inspect.signature(EventSegmenter.run)
    assert set(sig2.parameters) == {"self", "times", "evidence", "observed"}


def test_online_decision_unaffected_by_future():
    """Perturbing samples at t >= cut must not change any decision that was
    already confirmed before `cut`. A detector that runs longer may find MORE
    events, but the decisions inside the shared unperturbed prefix must be
    identical (that is the actual causality guarantee)."""
    cfg = EventSegmenterConfig()
    t = np.arange(60, dtype=float)
    ev = np.zeros(60)
    ev[10:30] = 4.0
    cut = 40.0

    s1 = EventSegmenter(cfg)
    s1.run(t[:40], ev[:40], np.ones(40, dtype=bool))

    ev2 = ev.copy()
    ev2[40:] = 100.0  # arbitrary future change, only at t >= cut
    s2 = EventSegmenter(cfg)
    s2.run(t, ev2, np.ones(60, dtype=bool))

    confirmed1 = [(e.estimated_onset, e.confirmation_time) for e in s1.events
                  if e.confirmation_time is not None and e.confirmation_time < cut]
    confirmed2 = [(e.estimated_onset, e.confirmation_time) for e in s2.events
                  if e.confirmation_time is not None and e.confirmation_time < cut]
    assert confirmed1 == confirmed2
    assert confirmed1 == [(10.0, 13.0)]


