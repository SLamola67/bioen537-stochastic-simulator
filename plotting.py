"""Plot stochastic trajectories correctly as step functions, not smooth lines."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from gillespie import Trajectory


def plot_trajectory(trajectory: Trajectory, selected_species: tuple[str, ...] | None = None):
    if selected_species is None:
        selected_species = trajectory.species
    fig, ax = plt.subplots(figsize=(9, 4.5))
    # The state remains unchanged after the last firing until the requested end.
    plot_times = np.append(trajectory.times, trajectory.end_time)
    for species in selected_species:
        try:
            column = trajectory.species.index(species)
        except ValueError:
            raise ValueError(f"Unknown species {species!r}") from None
        plot_counts = np.append(trajectory.counts[:, column], trajectory.counts[-1, column])
        ax.step(plot_times, plot_counts, where="post", label=species, linewidth=1.7)
    ax.set(xlabel="Time", ylabel="Molecule count", title="Gillespie direct-method trajectory")
    ax.set_xlim(0, trajectory.end_time)
    ax.grid(alpha=0.25)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if selected_species:
        ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_ensemble(ensemble, selected_species=None, *, overlay_count=0):
    """Plot each selected species mean and its shaded ±1 sample SD band.

    Optional overlay uses full firing-time step trajectories, not interpolated
    smooth lines or a misleading linear connection of grid points.
    """
    if selected_species is None:
        selected_species = ensemble.species
    if not isinstance(overlay_count, int) or overlay_count < 0:
        raise ValueError("overlay_count must be a nonnegative integer")
    if overlay_count > len(ensemble.trajectories):
        raise ValueError(
            f"Only {len(ensemble.trajectories)} raw trajectories were retained; "
            "rerun with larger max_overlay_runs"
        )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for k, species in enumerate(selected_species):
        if species not in ensemble.species:
            raise ValueError(f"Unknown species {species!r}")
        i = ensemble.species.index(species)
        color = colors[k % len(colors)]
        t = ensemble.grid_times
        average = ensemble.mean[:, i]
        sd = ensemble.sd[:, i]
        ax.step(t, average, where="post", linewidth=2, color=color,
                label=f"{species} mean")
        if ensemble.n_runs > 1:
            ax.fill_between(t, average - sd, average + sd, step="post", color=color,
                            alpha=0.20, label=f"{species} ±1 SD")
        for j, trajectory in enumerate(ensemble.trajectories[:overlay_count]):
            times = np.append(trajectory.times, trajectory.end_time)
            counts = np.append(trajectory.counts[:, i], trajectory.counts[-1, i])
            ax.step(times, counts, where="post", linewidth=0.8, color=color,
                    alpha=0.18, label=(f"{species} individual runs" if j == 0 else None))
    ax.set(xlabel="Time", ylabel="Molecule count",
           title=f"Gillespie ensemble (N = {ensemble.n_runs})")
    ax.set_xlim(0, ensemble.end_time)
    ax.grid(alpha=0.25)
    if selected_species:
        ax.legend(loc="best", fontsize="small")
    fig.tight_layout()
    return fig, ax
