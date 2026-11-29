"""Diagnostic plots. Research aid only; never an estimator input.

M1 docstring matches behaviour (+ mode="all"); M2 edges extrapolate so spans are
not truncated at T; empty spans skipped; M3 legends de-duplicated; M4 no global
backend mutation and the Figure is returned.
"""
import os

import numpy as np


def _missing_runs(valid_mask, mode="any"):
    """Half-open [start, end) row ranges.

    mode="any" (default): rows where AT LEAST ONE dimension is invalid.
    mode="all"          : rows where EVERY dimension is invalid.
    """
    if mode not in ("any", "all"):
        raise ValueError("mode must be 'any' or 'all', got {!r}".format(mode))
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("valid_mask must be 2-D")
    bad = ~np.all(mask, axis=1) if mode == "any" else ~np.any(mask, axis=1)
    if bad.size == 0:
        return []
    padded = np.concatenate(([False], bad, [False])).astype(np.int8)
    diff = np.diff(padded)
    return list(zip(np.flatnonzero(diff == 1).tolist(), np.flatnonzero(diff == -1).tolist()))


def _span(ax, t, i0, i1, color, label, dt=None):
    """Draw [i0, i1) with extrapolated edges. Returns (x0, x1) or None."""
    t = np.asarray(t, dtype=float)
    if t.size == 0 or i1 <= i0:
        return None
    if dt is None:
        dt = float(t[1] - t[0]) if t.size > 1 else 1.0
    x0, x1 = float(t[0] + i0 * dt), float(t[0] + i1 * dt)
    ax.axvspan(x0, x1, color=color, alpha=0.2, label=label)
    return (x0, x1)


def _legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    if not labels:
        return
    by_label = {}
    for h, lab in zip(handles, labels):
        by_label.setdefault(lab, h)
    ax.legend(list(by_label.values()), list(by_label.keys()), **kwargs)


def plot_dataset(dataset, save_path=None, show=True, missing_mode="any"):
    """Six-panel diagnostic. Returns the Figure, or None if matplotlib absent."""
    try:
        import matplotlib
        if show:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(10, 14))
        else:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            fig = Figure(figsize=(10, 14))
            FigureCanvasAgg(fig)
    except ImportError:
        print("matplotlib not available; skipping plot")
        return None

    gt = dataset.ground_truth
    t = np.asarray(dataset.timestamps, dtype=float)
    T, d = dataset.observations.shape
    dt = float(dataset.metadata.get("dt", 1.0))
    axes = fig.subplots(6, 1, sharex=True)

    for panel, (arr, name) in enumerate(((gt.theta, "identity theta"), (gt.b, "baseline b"),
                                         (gt.u, "event u"), (gt.c, "channel c"))):
        for dim in range(d):
            axes[panel].plot(t, arr[:, dim], label="dim {}".format(dim))
        axes[panel].set_ylabel(name)
        _legend(axes[panel], loc="upper right", fontsize=8)

    for dim in range(d):
        axes[4].plot(t, gt.y_pre_mask[:, dim], linestyle="-", alpha=0.5,
                     label="true dim {}".format(dim))
        axes[4].plot(t, dataset.observations[:, dim], linestyle="none", marker=".",
                     markersize=3, label="obs dim {}".format(dim))
    for (i0, i1) in _missing_runs(dataset.valid_mask, mode=missing_mode):
        _span(axes[4], t, i0, i1, "red", "missing", dt=dt)
    axes[4].set_ylabel("observation")
    _legend(axes[4], loc="upper right", fontsize=6, ncol=2)

    axes[5].set_yticks([])
    axes[5].set_ylabel("ground-truth intervals")
    for records, color, label in ((gt.events, "blue", "temporary_event"),
                                  (gt.step_events, "green", "step"),
                                  (gt.drift_events, "purple", "drift"),
                                  (gt.channel_events, "orange", "channel")):
        for rec in records:
            if not rec["realized"]:
                continue
            _span(axes[5], t, rec["t_on"], rec["t_off"], color, label, dt=dt)
    axes[5].set_xlabel("time (s)")
    axes[5].set_xlim(t[0], t[0] + T * dt)
    _legend(axes[5], loc="upper right", fontsize=7, ncol=4)

    fig.suptitle("AIS-0 P1.1 synthetic experiment  (seed={})".format(dataset.metadata.get("seed")))
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=100)
        print("saved plot -> {}".format(save_path))
    if show:
        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)
    return fig
