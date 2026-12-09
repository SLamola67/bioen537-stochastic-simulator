"""Independent V2 validation using Tellurium / libRoadRunner (optional dependency).

This module does NOT use Tellurium to perform our Gillespie simulations.
It imports Tellurium ONLY as an independent comparator. Tellurium is not
needed for the core simulator, Antimony export, or the unit tests.

We request VARIABLE-TIME Gillespie firings from Tellurium (not a pre-gridded
solution), then use the exact same zero-order-hold sampling routine as our
own engine. Two independent ensembles are compared statistically rather
than insisting on identical stochastic realizations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import math
import warnings

import numpy as np

from antimony_export import export_antimony
from ensemble import EnsembleResult, regular_time_grid, sample_on_grid, summarize_samples
from gillespie import Trajectory
from model_parser import Model


@dataclass(frozen=True)
class TelluriumEnsemble:
    species: tuple[str, ...]
    grid_times: np.ndarray
    samples: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    n_runs: int
    raw_sizes: tuple[int, ...]


@dataclass(frozen=True)
class V2Comparison:
    species: tuple[str, ...]
    grid_times: np.ndarray
    own_mean: np.ndarray
    own_sd: np.ndarray
    reference_mean: np.ndarray
    reference_sd: np.ndarray
    combined_mean_se: np.ndarray
    mean_z: np.ndarray
    sd_diff_ci_low: np.ndarray
    sd_diff_ci_high: np.ndarray
    n_own: int
    n_reference: int

    def coverage_summary(self) -> dict[str, dict[str, float]]:
        """Descriptive pointwise comparisons, not a many-test formal P-value.

        Nearby grid points are statistically correlated. Expect some misses
        outside a nominal 95% band even when the simulators agree.
        """
        summary = {}
        for j, species in enumerate(self.species):
            finite_se = np.isfinite(self.mean_z[:, j]) & (self.combined_mean_se[:, j] > 0)
            good_z = np.abs(self.mean_z[finite_se, j]) <= 1.96
            low, high = self.sd_diff_ci_low[:, j], self.sd_diff_ci_high[:, j]
            have_sd = (self.own_sd[:, j] > 0) | (self.reference_sd[:, j] > 0)
            good_sd = (low[have_sd] <= 0) & (high[have_sd] >= 0)
            summary[species] = {
                "mean_rmse": float(np.sqrt(np.mean((self.own_mean[:, j] - self.reference_mean[:, j]) ** 2))),
                "sd_rmse": float(np.sqrt(np.mean((self.own_sd[:, j] - self.reference_sd[:, j]) ** 2))),
                "mean_95pct_pointwise_coverage": float(np.mean(good_z)) if good_z.size else float("nan"),
                "sd_95pct_bootstrap_coverage": float(np.mean(good_sd)) if good_sd.size else float("nan"),
                "max_abs_mean_z": float(np.max(np.abs(self.mean_z[finite_se, j]))) if np.any(finite_se) else float("nan"),
            }
        return summary


def _check_reference_results(raw: np.ndarray, model: Model, end_time: float) -> Trajectory:
    """Validate RoadRunner variable-step output and convert to integer counts.

    A unit-volume compartment is written by our Antimony exporter, so the
    returned numerical concentration values equal the molecule amounts.
    An out-of-grid firing AFTER T is ignored by zero-order hold; a proposed
    post-T event must never be treated as the state at T.
    """
    rows = np.asarray(raw, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != len(model.species) + 1 or rows.shape[0] < 1:
        raise ValueError("Unexpected Tellurium output shape; expected [firing rows, time + species]")
    times, counts_f = rows[:, 0], rows[:, 1:]
    if not np.all(np.isfinite(rows)) or np.any(np.diff(times) < -1e-12):
        raise ValueError("Tellurium returned nonfinite or decreasing times")
    if not math.isclose(float(times[0]), 0.0, abs_tol=1e-10):
        raise ValueError("Tellurium did not return a time-zero state")
    if not np.allclose(counts_f[0], model.initial_counts, rtol=0, atol=1e-6):
        raise ValueError(
            "Tellurium initial counts disagree with our model. "
            "Check initial amounts, unit compartment volume, and selection order."
        )
    rounded = np.rint(counts_f)
    if np.any(rounded < 0) or not np.allclose(counts_f, rounded, rtol=0, atol=1e-5):
        raise ValueError(
            "Tellurium produced negative/noninteger species values. "
            "Check that it ran the STOCHASTIC integrator and used a unit volume."
        )
    if np.any(rounded > np.iinfo(np.int64).max):
        raise ValueError("Reference molecule count exceeds int64 range")
    # An extra row beyond T may be returned by some variable-step solvers.
    # Do NOT let that new state enter samples at T.
    kept = times <= end_time + 1e-12
    if not np.any(kept):
        raise ValueError("Reference output has no time-zero row before end_time")
    if not np.all(kept):
        warnings.warn("Tellurium returned a firing after T; excluding it from sampling", stacklevel=2)
    return Trajectory(
        species=model.species,
        times=np.asarray(times[kept], dtype=float),
        counts=rounded[kept].astype(np.int64),
        fired_reactions=(),  # Tellurium output does not identify which reaction fired.
        end_time=float(end_time),
    )


def run_tellurium_ensemble(
    model: Model,
    end_time: float,
    n_runs: int,
    grid_spacing: float,
    *,
    seed: int = 1923,
    progress: Callable[[int, int], None] | None = None,
    reference_factory=None,
) -> TelluriumEnsemble:
    """Run independent Tellurium trajectories and regrid each with zero-order hold.

    `reference_factory` is a test seam: normally te.loada; unit tests provide
    a fake RoadRunner to validate adapter/reset/grid behavior without falsely
    claiming scientific equivalence to a real Tellurium installation.
    """
    if not isinstance(n_runs, (int, np.integer)) or isinstance(n_runs, (bool, np.bool_)) or n_runs < 1:
        raise ValueError("n_runs must be a positive integer")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    grid = regular_time_grid(float(end_time), float(grid_spacing))

    if reference_factory is None:
        try:
            import tellurium as te
        except ImportError as exc:
            raise RuntimeError(
                "Tellurium is unavailable in this Python environment. "
                "Run check_tellurium.py in Spyder first. "
                "Do not install packages blindly into the existing environment."
            ) from exc
        reference_factory = te.loada

    # Build model from our exporter, never from the shorthand input.
    reference = reference_factory(export_antimony(model))
    reference.setIntegrator("gillespie")
    reference.integrator.variable_step_size = True
    selections = ["time", *model.species]
    samples = np.empty((int(n_runs), len(grid), len(model.species)), dtype=np.int64)
    raw_sizes = []
    # Independent and reproducible child seeds; avoid seed=0 (some solvers
    # interpret 0 as 'choose a random seed'). Limit to positive signed int32.
    child_seeds = np.random.SeedSequence(int(seed)).spawn(int(n_runs))
    for i, child in enumerate(child_seeds):
        reference.resetToOrigin()
        run_seed = int(child.generate_state(1, dtype=np.uint32)[0] % (2**31 - 2)) + 1
        # Modern RoadRunner takes setSeed(seed, resetModel=True).
        reference.setSeed(run_seed)
        # No `points` parameter -> variable-step firing output, not a grid.
        # This is an independent RoadRunner Gillespie simulation.
        raw = reference.gillespie(0, float(end_time), selections=selections)
        traj = _check_reference_results(raw, model, float(end_time))
        samples[i] = sample_on_grid(traj, grid)
        raw_sizes.append(len(traj.times))
        if progress is not None:
            progress(i + 1, int(n_runs))
    mean, sd = summarize_samples(samples)
    return TelluriumEnsemble(
        species=model.species, grid_times=grid, samples=samples,
        mean=mean, sd=sd, n_runs=int(n_runs), raw_sizes=tuple(raw_sizes)
    )


def bootstrap_sd_difference_intervals(
    own_samples: np.ndarray, reference_samples: np.ndarray,
    *, n_boot: int = 200, seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise nonparametric bootstrap 95% CI of SD(own)-SD(ref).

    Bootstrap the runs *independently* within each program. Time points are
    correlated; the bands represent pointwise Monte Carlo uncertainty, not
    simultaneous confidence bands over the entire trajectory.
    """
    x = np.asarray(own_samples)
    y = np.asarray(reference_samples)
    if x.ndim != 3 or y.ndim != 3 or x.shape[1:] != y.shape[1:]:
        raise ValueError("Expected two ensembles with matching grid and species")
    if x.shape[0] < 2 or y.shape[0] < 2 or n_boot < 20:
        raise ValueError("Bootstrap requires at least two runs and 20 replicates")
    rng = np.random.default_rng(seed)
    differences = np.empty((int(n_boot), *x.shape[1:]), dtype=float)
    for b in range(int(n_boot)):
        xb = x[rng.integers(0, len(x), size=len(x))]
        yb = y[rng.integers(0, len(y), size=len(y))]
        differences[b] = np.std(xb, axis=0, ddof=1) - np.std(yb, axis=0, ddof=1)
    return tuple(np.quantile(differences, [0.025, 0.975], axis=0))


def compare_ensembles(
    own: EnsembleResult, reference: TelluriumEnsemble,
    *, n_boot: int = 200, bootstrap_seed: int = 273,
) -> V2Comparison:
    """Assess Monte Carlo agreement of mean and SD, with appropriate uncertainty."""
    if own.species != reference.species or not np.allclose(own.grid_times, reference.grid_times):
        raise ValueError("Both ensembles must contain the same species and exact time grid")
    if own.n_runs < 2 or reference.n_runs < 2:
        raise ValueError("Comparing SDs needs at least two runs in each ensemble")
    combined_mean_se = np.sqrt(own.sd**2 / own.n_runs + reference.sd**2 / reference.n_runs)
    diff = own.mean - reference.mean
    mean_z = np.zeros_like(diff, dtype=float)
    valid = combined_mean_se > 0
    mean_z[valid] = diff[valid] / combined_mean_se[valid]
    mean_z[(~valid) & (diff != 0)] = np.inf
    low, high = bootstrap_sd_difference_intervals(
        own.samples, reference.samples, n_boot=n_boot, seed=bootstrap_seed
    )
    return V2Comparison(
        own.species, own.grid_times, own.mean, own.sd, reference.mean,
        reference.sd, combined_mean_se, mean_z, low, high,
        own.n_runs, reference.n_runs,
    )


def analytic_v2_mean(grid_times: np.ndarray) -> np.ndarray:
    """Exact mean for examples/v2_three_reactions.txt (A0=B0=0).

    Reactions:  ∅ --2--> A --0.15--> B --0.08--> ∅.
    dE[A]/dt = 2 - 0.15 E[A]; dE[B]/dt = 0.15 E[A] - 0.08 E[B].
    This analytic check is independent of both simulation engines.
    """
    t = np.asarray(grid_times, dtype=float)
    birth, a, b = 2.0, 0.15, 0.08
    a_mean = (birth / a) * (1 - np.exp(-a*t))
    b_mean = birth * ((1 - np.exp(-b*t)) / b -
                      (np.exp(-a*t) - np.exp(-b*t)) / (b-a))
    return np.column_stack((a_mean, b_mean))
