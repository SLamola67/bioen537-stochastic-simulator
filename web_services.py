"""UI-independent helper functions for the BIOEN 537 web application.

These functions deliberately reuse the Milestones 1-4 scientific engine.
They do not depend on Streamlit and can be unit-tested in ordinary Python.
"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ensemble import EnsembleResult, regular_time_grid
from gillespie import Trajectory
from model_parser import Model, ModelSyntaxError, parse_model
from plotting import plot_ensemble, plot_trajectory

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
EXAMPLE_FILES = {
    "Birth–death (single species)": "birth_death.txt",
    "Three-reaction pathway": "v2_three_reactions.txt",
    "Sauro's six reactions": "sauro_six_reactions.txt",
    "Timed reset event": "v5_reset_birth_death.txt",
    "State-triggered switch": "state_threshold.txt",
}
MAX_MODEL_CHARS = 100_000
MAX_GRID_SAMPLE_CELLS = 4_000_000  # Guard against excessively large browser workloads.


def get_example(label: str) -> str:
    """Return a complete, editable example model."""
    if label not in EXAMPLE_FILES:
        raise ValueError(f"Unknown example: {label}")
    return (EXAMPLES_DIR / EXAMPLE_FILES[label]).read_text(encoding="utf-8")


def validate_text(text: str) -> Model:
    """Parse user text with a bounded input size and helpful messages."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a reaction model or select an example first.")
    if len(text) > MAX_MODEL_CHARS:
        raise ValueError("The model is too large for this demonstration (maximum 100,000 characters).")
    model = parse_model(text)
    if len(model.species) > 100 or len(model.reactions) > 500:
        raise ValueError("For this web demo use at most 100 species and 500 reactions.")
    return model


def check_ensemble_size(model: Model, end_time: float, grid_spacing: float, n_runs: int) -> int:
    """Validate allocation before running an ensemble; return grid size."""
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or not 1 <= n_runs <= 10_000:
        raise ValueError("The number of trajectories must be between 1 and 10,000.")
    n_grid = len(regular_time_grid(float(end_time), float(grid_spacing)))
    n_cells = n_runs * n_grid * len(model.species)
    if n_cells > MAX_GRID_SAMPLE_CELLS:
        raise ValueError(
            f"This setting would store {n_cells:,} molecule-count values. "
            "Use a wider grid spacing or fewer runs (limit 4,000,000 values)."
        )
    return n_grid


def trajectory_csv(trajectory: Trajectory) -> bytes:
    """Return the original firing-time data, including rows for events, as UTF-8 CSV."""
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["time", *trajectory.species])
    for time, state in zip(trajectory.times, trajectory.counts):
        writer.writerow([format(float(time), ".17g"), *map(int, state)])
    return out.getvalue().encode("utf-8")


def ensemble_csv(ensemble: EnsembleResult) -> bytes:
    """All species, all grid points; N=1 sample SD remains blank."""
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    header = ["time"]
    for name in ensemble.species:
        header.extend([f"{name}_mean", f"{name}_sd"])
    writer.writerow(header)
    for t, means, sds in zip(ensemble.grid_times, ensemble.mean, ensemble.sd):
        row = [format(float(t), ".15g")]
        for mean, sd in zip(means, sds):
            row += [format(float(mean), ".17g"), format(float(sd), ".17g") if math.isfinite(sd) else ""]
        writer.writerow(row)
    return out.getvalue().encode("utf-8")


def figure_png(fig) -> bytes:
    """Serialize and dispose of Matplotlib figure to avoid accumulation on web reruns."""
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=145, bbox_inches="tight", facecolor="white")
        return buf.getvalue()
    finally:
        plt.close(fig)


def single_plot_png(trajectory: Trajectory, selected_species: tuple[str, ...]) -> bytes:
    fig, _ = plot_trajectory(trajectory, selected_species=selected_species)
    return figure_png(fig)


def ensemble_plot_png(ensemble: EnsembleResult, selected_species: tuple[str, ...], overlay: int) -> bytes:
    fig, _ = plot_ensemble(ensemble, selected_species=selected_species, overlay_count=overlay)
    return figure_png(fig)


def model_summary(model: Model) -> dict[str, int]:
    return {"species": len(model.species), "reactions": len(model.reactions),
            "events": len(model.events), "boundary": len(model.boundary_species)}
