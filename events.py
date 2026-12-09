"""Graduate extension: exact one-shot events around Gillespie direct-method steps.

At each state, draw a *candidate* exponential waiting time to the next reaction.
If a scheduled event occurs first, discard that candidate, change the state/rate,
and draw again. This is exact because exponential waiting times are memoryless.
Threshold events are checked immediately after each firing and intervention.

No mutation of the original Model: rates and state are private to each run.
"""
from __future__ import annotations

import math
import numpy as np

from gillespie import Trajectory, EventFiring
from model_parser import Model


def simulate_with_events(
    model: Model,
    end_time: float,
    generator: np.random.Generator,
    *,
    max_firings: int = 1_000_000,
) -> Trajectory:
    """Simulate reactions plus one-time fixed-time/state-threshold events.

    Tie policy: fixed-time events precede a candidate reaction at the same time;
    same-time fixed events execute in their source order. Threshold events are
    processed in source order immediately after a reaction or event. Event rows
    (including null assignments) are included in the trajectory, with duplicate
    timestamps when a trigger immediately follows a reaction.
    """
    state = model.initial_counts.copy()
    rates = dict(model.rate_constants)  # avoid leaking event changes into other runs
    index = {name: j for j, name in enumerate(model.species)}
    t = 0.0
    times = [0.0]
    states = [state.copy()]
    reactions_fired: list[str] = []
    events_fired: list[EventFiring] = []
    already_fired = [False] * len(model.events)
    fixed_indices = sorted(
        (i for i, e in enumerate(model.events) if e.kind == "time"),
        key=lambda i: (model.events[i].threshold, model.events[i].line),
    )

    def apply_event(i: int) -> None:
        event = model.events[i]
        if already_fired[i]:
            return
        target = event.assignment_target
        if event.assignment_is_species:
            j = index[target]
            before = int(state[j])
            after = before if event.assignment_value is None else int(event.assignment_value)
            state[j] = after
        else:
            before = float(rates[target])
            after = before if event.assignment_value is None else float(event.assignment_value)
            rates[target] = after
        already_fired[i] = True
        # Store the state *after* this event, including no-op events, so CSV and
        # plots preserve event times and right-continuous grid sampling works.
        times.append(t)
        states.append(state.copy())
        events_fired.append(EventFiring(event.name, t, event.line, target, before, after))

    def evaluate_state_events() -> None:
        # Recheck after each event: an event that resets a species can make a
        # different event's threshold become true. Each event fires at most once.
        while True:
            ready = next((i for i, event in enumerate(model.events)
                          if event.kind == "state" and not already_fired[i]
                          and int(state[index[event.condition_symbol]]) > event.threshold), None)
            if ready is None:
                return
            apply_event(ready)

    def apply_fixed_events_at_current_time() -> None:
        # Events scheduled at t (including t=0) are applied before SSA firings.
        for i in fixed_indices:
            if not already_fired[i] and model.events[i].threshold <= t:
                apply_event(i)
        evaluate_state_events()

    apply_fixed_events_at_current_time()

    while True:
        props = model.propensities(state, rate_constants=rates)
        total = float(props.sum())
        if not math.isfinite(total):
            raise ValueError("Total propensity overflowed; rates/counts too large")
        if total < 0:
            raise ValueError("Total propensity cannot be negative")

        if total > 0.0:
            r1 = 1.0 - float(generator.random())
            next_reaction = t - math.log(r1) / total
        else:
            next_reaction = math.inf

        next_fixed = min((model.events[i].threshold for i in fixed_indices
                          if not already_fired[i]), default=math.inf)
        if next_fixed <= end_time and next_fixed <= next_reaction:
            # Explicitly discard pending reaction time; no reaction fires.
            t = float(next_fixed)
            apply_fixed_events_at_current_time()
            continue

        if not math.isfinite(next_reaction) or next_reaction > end_time:
            break
        if len(reactions_fired) >= max_firings:
            raise RuntimeError(f"Safety limit of {max_firings:,} reaction firings reached")
        r2 = float(generator.random()) * total
        selected = int(np.searchsorted(np.cumsum(props), r2, side="right"))
        if selected >= len(model.reactions):
            selected = len(model.reactions) - 1  # numeric roundoff safeguard
        new_state = state + model.changes[selected]
        if np.any(new_state < 0):
            raise RuntimeError("Negative molecule count; check reaction propensities")
        state = new_state
        t = next_reaction
        times.append(t)
        states.append(state.copy())
        reactions_fired.append(model.reactions[selected].name)
        evaluate_state_events()

    return Trajectory(
        species=model.species,
        times=np.asarray(times, dtype=float),
        counts=np.asarray(states, dtype=np.int64),
        fired_reactions=tuple(reactions_fired),
        end_time=float(end_time),
        event_firings=tuple(events_fired),
    )
