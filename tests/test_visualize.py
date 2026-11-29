"""M1 / M2 / M3 / M4: visualiser semantics, edges, legends, no global side effects."""
import numpy as np
import pytest

from ais0 import ChannelSpec, EventSpec, ExperimentConfig, StepSpec, SyntheticGenerator
from ais0.visualize import _missing_runs, _span, plot_dataset


class StubAx:
    def __init__(self):
        self.calls = []

    def axvspan(self, x0, x1, **kw):
        self.calls.append((x0, x1, kw))


def test_missing_runs_any_vs_all():
    mask = np.ones((5, 2), dtype=bool)
    mask[1, 0] = False
    assert _missing_runs(mask) == [(1, 2)]
    assert _missing_runs(mask, mode="all") == []
    mask[2, :] = False
    assert _missing_runs(mask) == [(1, 3)]
    assert _missing_runs(mask, mode="all") == [(2, 3)]


def test_missing_runs_boundaries():
    mask = np.ones((4, 1), dtype=bool)
    assert _missing_runs(mask) == []
    mask[:] = False
    assert _missing_runs(mask) == [(0, 4)]
    mask[:] = True
    mask[0, 0] = False
    mask[3, 0] = False
    assert _missing_runs(mask) == [(0, 1), (3, 4)]


def test_missing_runs_rejects_bad_mode():
    with pytest.raises(ValueError):
        _missing_runs(np.ones((3, 2), dtype=bool), mode="nope")


def test_span_extrapolates_past_last_sample():
    t = np.arange(4) * 0.5
    ax = StubAx()
    assert _span(ax, t, 2, 4, "red", "x") == (1.0, 2.0)
    assert len(ax.calls) == 1


def test_span_skips_empty_intervals():
    t = np.arange(4) * 1.0
    ax = StubAx()
    assert _span(ax, t, 3, 3, "red", "x") is None
    assert _span(ax, t, 4, 4, "red", "x") is None
    assert ax.calls == []


def _ds():
    return SyntheticGenerator.generate(ExperimentConfig(
        duration=30, feature_dim=2, seed=4, noise_sigma=0.1,
        step=StepSpec(5, [1.0, 0.0]),
        events=[EventSpec(2, 6, [1.0, 0.0]), EventSpec(10, 14, [0.0, 1.0]),
                EventSpec(18, 22, [1.0, 1.0], shape="triangle")],
        channel_changes=[ChannelSpec(12, [0.5, 0.5])]))


def test_plot_does_not_mutate_global_backend(monkeypatch, tmp_path):
    mpl = pytest.importorskip("matplotlib")

    def boom(*a, **k):
        raise AssertionError("plot_dataset mutated the global matplotlib backend")

    monkeypatch.setattr(mpl, "use", boom)
    before = mpl.get_backend()
    fig = plot_dataset(_ds(), save_path=str(tmp_path / "sub" / "p.png"), show=False)
    assert fig is not None
    assert mpl.get_backend() == before
    assert (tmp_path / "sub" / "p.png").exists()


def test_plot_returns_six_panels():
    pytest.importorskip("matplotlib")
    assert len(plot_dataset(_ds(), show=False).axes) == 6


def test_legend_labels_are_deduplicated():
    pytest.importorskip("matplotlib")
    legend = plot_dataset(_ds(), show=False).axes[5].get_legend()
    assert legend is not None
    labels = [t.get_text() for t in legend.get_texts()]
    assert len(labels) == len(set(labels))
    assert "temporary_event" in labels
