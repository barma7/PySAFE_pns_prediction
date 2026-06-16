"""Optional plotting helpers."""

from __future__ import annotations

import numpy as np


def safe_plot(pns, dt: float | None = None, ax=None):
    """Plot predicted PNS waveforms using matplotlib."""

    import matplotlib.pyplot as plt

    pns = np.asarray(pns, dtype=np.float64)
    if pns.ndim != 2:
        raise ValueError("pns must be a 2D array")

    if ax is None:
        _, ax = plt.subplots()

    if dt is None:
        ttot = 1.0
        xlabel = "Time [a.u.]"
    else:
        ttot = pns.shape[0] * dt * 1000.0
        xlabel = "Time [ms]"

    t = np.linspace(0.0, ttot, pns.shape[0])
    pnsnorm = np.sqrt(np.sum(pns * pns, axis=1))

    colors = ["r", "g", "b"]
    labels = ["X", "Y", "Z"]
    for index in range(min(3, pns.shape[1])):
        ax.plot(t, pns[:, index], color=colors[index], label=f"{labels[index]} ({np.max(pns[:, index]):.0f}%)")
    ax.plot(t, pnsnorm, "k--", label=f"nrm ({np.max(pnsnorm):.0f}%)")
    ax.axhline(float(np.max(pnsnorm)), color="k", linestyle=":")

    ax.grid(True)
    ax.set_ylim(0.0, 120.0)
    ax.set_xlim(float(np.min(t)), float(np.max(t)))
    ax.set_title(f"Predicted stimulation ({np.max(pnsnorm):.0f}%)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Relative stimulation [%]")
    ax.legend(loc="best")
    return ax
