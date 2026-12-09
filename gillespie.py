"""Hand-coded Gillespie direct method for BIOEN 537 (Milestones 1–4)."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import math
from pathlib import Path

import numpy as np

from model_parser import Model


@dataclass(frozen=True)
class EventFiring:
    """Recorded graduate event, including the assignment before and after."""
    name: str
    time: float
    line: int
    target: str
    previous_value: int | float
    new_value: int | float


@dataclass(frozen=True)
class Trajectory:
    species: tuple[str, ...]
    times: np.ndarray               # Includes t=0 and each accepted reaction firing.
    counts: np.ndarray              # One state per recorded time, integers.
    fired_reactions: tuple[str, ...]  # One name per firing (not for the initial row).
    end_time: float                 # Plots extend the final state through this time.
    event_firings: tuple[EventFiring, ...] = ()  # Events add rows; not reactions.


def simulate(
    model: Model,
    end_time: float,
    seed: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    max_firings: int = 1_000_000,
) -> Trajectory:
    """Sample one continuous-time stochastic trajectory.

    At each step, r1 determines the exponentially distributed waiting time:
        tau = -log(r1) / sum(propensities)
    Then r2 selects the next reaction by cumulative propensity.

    A reaction proposed *after* end_time is never executed.
    """
    if not math.isfinite(end_time) or end_time <= 0:
        raise ValueError("end_time must be a positive finite number")
    if not isinstance(max_firings, int) or max_firings <= 0:
        raise ValueError("max_firings must be a positive integer")
    if rng is not None and seed is not None:
        raise ValueError("Pass either a random seed or a Generator, not both")
    generator = np.random.default_rng(seed) if rng is None else rng

    if model.events:
        # The event-aware engine uses the SAME Gillespie direct method but
        # handles scheduled/threshold interventions between firings.
        from events import simulate_with_events
        return simulate_with_events(model, end_time, generator, max_firings=max_firings)

    current = model.initial_counts.copy()
    t = 0.0
    times: list[float] = [0.0]
    states: list[np.ndarray] = [current.copy()]
    fired: list[str] = []

    while True:
        props = model.propensities(current)
        a0 = float(props.sum())
        if not math.isfinite(a0):
            raise ValueError("Total propensity overflowed; model rates/counts are too large")
        if a0 == 0.0:
            break  # No further firings are possible in this event-free milestone.

        r1 = 1.0 - float(generator.random())  # (0, 1], avoids log(0)
        tau = -math.log(r1) / a0
        if t + tau > end_time:
            break
        if len(fired) >= max_firings:
            raise RuntimeError(f"Safety limit of {max_firings:,} reaction firings reached")

        r2 = float(generator.random()) * a0
        selected = int(np.searchsorted(np.cumsum(props), r2, side="right"))
        if selected >= len(model.reactions):
            selected = len(model.reactions) - 1  # Guard only for floating-point roundoff.
        updated = current + model.changes[selected]
        if np.any(updated < 0):
            raise RuntimeError("Negative molecule count after firing; check reaction propensities")

        current = updated
        t += tau
        times.append(t)
        states.append(current.copy())
        fired.append(model.reactions[selected].name)

    return Trajectory(
        species=model.species,
        times=np.asarray(times, dtype=float),
        counts=np.asarray(states, dtype=np.int64),
        fired_reactions=tuple(fired),
        end_time=float(end_time),
    )


def save_trajectory_csv(trajectory: Trajectory, filename: str | Path) -> Path:
    """Save the initial state and each recorded reaction or event state change.

    Event models may have two records with the same time: immediately before
    and immediately after an intervention. Event details live in event_firings.
    """
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", *trajectory.species])
        for time, counts in zip(trajectory.times, trajectory.counts):
            writer.writerow([format(float(time), ".17g"), *map(int, counts)])
    return destination
