"""Ensemble Gillespie simulation and zero-order-hold resampling (BIOEN 537).

The simulation engine remains fully model-independent: any Model produced by
parse_model() may be used. No stochastic-simulation library is called.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable

import numpy as np

from gillespie import Trajectory, simulate
from model_parser import Model


@dataclass(frozen=True)
class EnsembleResult:
    """Summary of N independent simulations at common time points.

    samples[r, j, s] is the integer count for run r, time point j, species s.
    sd uses the *sample* standard deviation, ddof=1, for N >= 2.
    An N=1 ensemble has undefined SD (represented by NaN, not zero).
    final_counts contains the state at the requested end time T, whether or
    not T lies on the common regular grid.
    trajectories contains at most max_overlay_runs full firing histories.
    """
    species: tuple[str, ...]
    grid_times: np.ndarray
    samples: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    final_counts: np.ndarray
    trajectories: tuple[Trajectory, ...]
    n_runs: int
    end_time: float
    grid_spacing: float
    seed: int | None


def regular_time_grid(end_time: float, grid_spacing: float) -> np.ndarray:
    """Return [0, Δt, 2Δt, ...] without an irregular extra endpoint.

    T is included only if it is (to floating-point precision) an integer
    multiple of Δt. For example T=1, Δt=.3 yields [0, .3, .6, .9].
    """
    if not math.isfinite(end_time) or end_time <= 0:
        raise ValueError("end_time must be a positive finite number")
    if not math.isfinite(grid_spacing) or grid_spacing <= 0:
        raise ValueError("grid_spacing must be a positive finite number")
    ratio = end_time / grid_spacing
    if not math.isfinite(ratio):
        raise ValueError("end_time/grid_spacing is too large")
    # Correct only rounding ambiguity when division should be an integer.
    nearest = round(ratio)
    n_steps = int(nearest if math.isclose(ratio, nearest, rel_tol=1e-12, abs_tol=1e-12)
                  else math.floor(ratio))
    if n_steps + 1 > 100_001:
        raise ValueError("Grid contains more than 100,001 points; increase grid_spacing")
    grid = grid_spacing * np.arange(n_steps + 1, dtype=float)
    if n_steps and math.isclose(grid[-1], end_time, rel_tol=1e-12, abs_tol=1e-12):
        # Correct roundoff at a nominally exact endpoint.
        grid[-1] = end_time
    return grid


def sample_on_grid(trajectory: Trajectory, grid_times: np.ndarray) -> np.ndarray:
    """Counts at the last firing at or before each grid time; NEVER interpolate.

    np.searchsorted(..., side='right') selects the most recent event even
    when its time equals the grid time (right-continuous step function).
    """
    grid = np.asarray(grid_times, dtype=float)
    if grid.ndim != 1 or len(grid) == 0:
        raise ValueError("grid_times must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(grid)) or grid[0] < 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("grid_times must be nonnegative, finite and strictly increasing")
    if grid[-1] > trajectory.end_time + 1e-12 * max(1.0, abs(trajectory.end_time)):
        raise ValueError("The grid cannot extend beyond the trajectory end_time")
    indices = np.searchsorted(trajectory.times, grid, side="right") - 1
    if np.any(indices < 0):
        raise ValueError("Grid time precedes the initial simulation time")
    return trajectory.counts[indices, :].copy()


def summarize_samples(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and sample SD over runs (axis 0) for a [N, times, species] array."""
    arr = np.asarray(samples)
    if arr.ndim != 3 or arr.shape[0] < 1:
        raise ValueError("samples must be shaped [N >= 1, time points, species]")
    mean = np.mean(arr, axis=0, dtype=float)
    sd = (np.std(arr, axis=0, ddof=1, dtype=float) if arr.shape[0] > 1
          else np.full(mean.shape, np.nan, dtype=float))
    return mean, sd


def run_ensemble(
    model: Model,
    end_time: float,
    n_runs: int,
    grid_spacing: float,
    seed: int | None = None,
    *,
    max_overlay_runs: int | None = 10,
    max_firings: int = 1_000_000,
    progress: Callable[[int, int], None] | None = None,
) -> EnsembleResult:
    """Run N independent Gillespie simulations and compute gridded statistics.

    SeedSequence.spawn creates an independent reproducible child stream for
    each run, unlike restarting every run with the same seed.

    max_overlay_runs = 0 keeps no raw trajectories, N or None keeps all;
    sampled counts and final counts for EVERY run are always retained.
    """
    if isinstance(n_runs, (bool, np.bool_)) or not isinstance(n_runs, (int, np.integer)) or n_runs < 1:
        raise ValueError("n_runs must be a positive integer")
    if max_overlay_runs is not None and (
        isinstance(max_overlay_runs, (bool, np.bool_)) or
        not isinstance(max_overlay_runs, (int, np.integer)) or max_overlay_runs < 0
    ):
        raise ValueError("max_overlay_runs must be a nonnegative integer or None")
    if seed is not None and (isinstance(seed, (bool, np.bool_)) or
                             not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("seed must be a nonnegative integer or None")

    grid = regular_time_grid(float(end_time), float(grid_spacing))
    n_runs = int(n_runs)
    kept = n_runs if max_overlay_runs is None else min(int(max_overlay_runs), n_runs)
    n_species = len(model.species)
    samples = np.empty((n_runs, len(grid), n_species), dtype=np.int64)
    final_counts = np.empty((n_runs, n_species), dtype=np.int64)
    trajectories: list[Trajectory] = []

    child_seeds = np.random.SeedSequence(seed).spawn(n_runs)
    for i, child in enumerate(child_seeds):
        trajectory = simulate(model, end_time, rng=np.random.default_rng(child),
                              max_firings=max_firings)
        samples[i] = sample_on_grid(trajectory, grid)
        final_counts[i] = trajectory.counts[-1]
        if i < kept:
            trajectories.append(trajectory)
        if progress is not None:
            progress(i + 1, n_runs)

    mean, sd = summarize_samples(samples)
    return EnsembleResult(model.species, grid, samples, mean, sd, final_counts,
                          tuple(trajectories), n_runs, float(end_time),
                          float(grid_spacing), None if seed is None else int(seed))


def save_ensemble_csv(ensemble: EnsembleResult, filename: str | Path) -> Path:
    """CSV columns: time, A_mean, A_sd, B_mean, B_sd, ...

    For N=1 sample SD is undefined: write an empty SD cell, not 0.
    """
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = ["time"]
    for species in ensemble.species:
        header += [f"{species}_mean", f"{species}_sd"]
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for j, t in enumerate(ensemble.grid_times):
            row = [format(float(t), ".15g")]
            for s in range(len(ensemble.species)):
                row.append(format(float(ensemble.mean[j, s]), ".17g"))
                value = ensemble.sd[j, s]
                row.append(format(float(value), ".17g") if np.isfinite(value) else "")
            writer.writerow(row)
    return destination
