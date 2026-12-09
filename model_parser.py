"""Restricted Antimony-like parser for BIOEN 537 (Milestone 4).

Translate shorthand mass-action reactions and one-shot graduate events into an
internal model, without calling Tellurium or Antimony.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Mapping

import numpy as np

_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_NUMBER = r"(?:\d+(?:\.\d+)?)(?:[eE][+-]?\d+)?"
_IDENTIFIER_RE = re.compile(rf"^{_IDENTIFIER}$")
_REACTION_RE = re.compile(
    rf"^(?:(?P<name>{_IDENTIFIER})\s*:\s*)?"
    rf"(?P<left>.*?)\s*->\s*(?P<right>.*?)\s*;\s*"
    rf"(?P<rate>{_IDENTIFIER})\s*$"
)
_ASSIGNMENT_RE = re.compile(rf"^(?P<name>{_IDENTIFIER})\s*=\s*(?P<value>\S+)\s*$")
_TERM_RE = re.compile(rf"^(?:(?P<coefficient>\d+)\s+)?(?P<boundary>\$?)(?P<species>{_IDENTIFIER})$")
# The assignment requires single assignments of a number or a no-op self-reference
# (e.g. k1=k1). Arbitrary expressions and conjunctions are not supported.
_EVENT_RE = re.compile(
    rf"^at\s+(?P<condition>{_IDENTIFIER})\s*>\s*(?P<threshold>{_NUMBER})"
    rf"\s*:\s*(?P<target>{_IDENTIFIER})\s*=\s*"
    rf"(?P<value>{_NUMBER}|{_IDENTIFIER})\s*$"
)


class ModelSyntaxError(ValueError):
    """User-facing parser error with the original source line number."""

    def __init__(self, line: int, message: str):
        self.line = line
        self.message = message
        super().__init__(f"Line {line}: {message}")


@dataclass(frozen=True)
class Reaction:
    name: str
    reactants: Mapping[str, int]
    products: Mapping[str, int]
    rate_name: str
    line: int


@dataclass(frozen=True)
class Event:
    """An assignment occurring once at a time threshold or species threshold.

    kind is 'time' or 'state'. For kind='state', condition_symbol is a species.
    assignment_value is float for rate constants and int for molecule counts,
    or None for the allowed no-op self-assignment (e.g. k=k).
    """
    name: str
    kind: str
    condition_symbol: str
    threshold: float
    assignment_target: str
    assignment_value: int | float | None
    assignment_is_species: bool
    line: int


@dataclass(frozen=True)
class Model:
    species: tuple[str, ...]
    initial_counts: np.ndarray
    boundary_species: frozenset[str]
    rate_constants: Mapping[str, float]
    reactions: tuple[Reaction, ...]
    # Rows: reactions; columns: species. Each row is a state increment on a firing.
    changes: np.ndarray
    events: tuple[Event, ...] = ()

    def propensities(
        self, counts: np.ndarray | None = None,
        *,
        rate_constants: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        """Compute exact discrete mass-action propensities for all reactions.

        For 2 A -> ..., the propensity is k*n*(n-1)/2, NOT k*n*n.
        For A + B -> ..., it is k*nA*nB.
        """
        state = self.initial_counts if counts is None else np.asarray(counts)
        if state.shape != (len(self.species),):
            raise ValueError("The counts vector must contain one value per species")
        if np.any(state < 0):
            raise ValueError("Molecule counts cannot be negative")
        indices = {name: i for i, name in enumerate(self.species)}
        rates = self.rate_constants if rate_constants is None else rate_constants
        output = np.empty(len(self.reactions), dtype=float)
        for j, reaction in enumerate(self.reactions):
            k = rates[reaction.rate_name]
            if not math.isfinite(k) or k < 0:
                raise ValueError(f"Invalid current rate constant {reaction.rate_name}: {k}")
            total_reactants = sum(reaction.reactants.values())
            if total_reactants == 0:
                a = k
            elif total_reactants == 1:
                name = next(iter(reaction.reactants))
                a = k * int(state[indices[name]])
            elif len(reaction.reactants) == 1:  # 2 A
                name = next(iter(reaction.reactants))
                n = int(state[indices[name]])
                a = k * n * (n - 1) / 2 if n >= 2 else 0.0
            else:  # A + B, with two distinct species
                name_a, name_b = reaction.reactants
                a = k * int(state[indices[name_a]]) * int(state[indices[name_b]])
            output[j] = a
        return output

    def change_for(self, reaction_name: str) -> np.ndarray:
        """Return the change vector when a named reaction fires."""
        for j, reaction in enumerate(self.reactions):
            if reaction.name == reaction_name:
                return self.changes[j].copy()
        raise KeyError(f"Unknown reaction: {reaction_name}")


def _side_terms(side: str, line_number: int) -> tuple[Counter[str], set[str]]:
    counts: Counter[str] = Counter()
    boundary: set[str] = set()
    if not side.strip():
        return counts, boundary
    for raw_term in side.split("+"):
        term = raw_term.strip()
        m = _TERM_RE.fullmatch(term)
        if m is None:
            raise ModelSyntaxError(
                line_number,
                f"Invalid reaction term {term!r}; expected A, $X, 2 A, or 2 $X",
            )
        n = int(m.group("coefficient") or "1")
        if n <= 0:
            raise ModelSyntaxError(line_number, "Stoichiometric coefficients must be positive integers")
        species = m.group("species")
        counts[species] += n
        if m.group("boundary"):
            boundary.add(species)
    return counts, boundary


def parse_model(source: str) -> Model:
    """Parse a model and give line-specific feedback on malformed input.

    Declarations can appear before or after reactions. Species are distinguished
    from rate constants by how symbols are used in the reaction statements.
    """
    raw_reactions: list[tuple[str | None, Counter[str], Counter[str], str, int]] = []
    assignments: dict[str, tuple[str, int]] = {}
    ordered_species: dict[str, int] = {}
    species_line: dict[str, int] = {}
    rate_line: dict[str, int] = {}
    boundary_species: set[str] = set()
    explicit_names: dict[str, int] = {}
    raw_events: list[tuple[str, str, str, str, int]] = []

    for line_number, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        r = _REACTION_RE.fullmatch(line)
        if r:
            name, rate = r.group("name"), r.group("rate")
            left, boundary_left = _side_terms(r.group("left"), line_number)
            right, boundary_right = _side_terms(r.group("right"), line_number)
            if sum(left.values()) > 2:
                raise ModelSyntaxError(line_number, "Reactions may have at most two reactant molecules")
            if name:
                if name in explicit_names:
                    raise ModelSyntaxError(line_number, f"Duplicate reaction name {name!r}")
                explicit_names[name] = line_number
            for item in list(left) + list(right):
                if item not in ordered_species:
                    ordered_species[item] = len(ordered_species)
                    species_line[item] = line_number
            boundary_species.update(boundary_left | boundary_right)
            rate_line.setdefault(rate, line_number)
            raw_reactions.append((name, left, right, rate, line_number))
            continue
        a = _ASSIGNMENT_RE.fullmatch(line)
        if a:
            name, val = a.group("name"), a.group("value")
            if name in assignments:
                raise ModelSyntaxError(line_number, f"Duplicate assignment to {name!r}")
            if not re.fullmatch(_NUMBER, val):
                raise ModelSyntaxError(line_number, f"Invalid value {val!r} for {name!r}; use a nonnegative number")
            assignments[name] = (val, line_number)
            continue
        if line.startswith("at ") or line.startswith("at\t"):
            e = _EVENT_RE.fullmatch(line)
            if e is None:
                raise ModelSyntaxError(
                    line_number,
                    "Invalid event; use 'at time > 20: A = 0' or 'at A > 150: k1 = 0'",
                )
            raw_events.append((e.group("condition"), e.group("threshold"),
                               e.group("target"), e.group("value"), line_number))
            continue
        raise ModelSyntaxError(line_number, "Unrecognized statement; expected a reaction or a symbol = number assignment")

    if not raw_reactions:
        raise ModelSyntaxError(1, "The model must contain at least one reaction")

    used_rates = set(rate_line)
    used_species = set(ordered_species)
    if "time" in used_species or "time" in used_rates:
        relevant_line = species_line.get("time", rate_line.get("time", 1))
        raise ModelSyntaxError(relevant_line, "The name 'time' is reserved for event conditions")
    overlap = used_rates & used_species
    if overlap:
        name = sorted(overlap)[0]
        raise ModelSyntaxError(rate_line[name], f"Symbol {name!r} is used as both a species and a rate constant")

    for symbol in ordered_species:
        if symbol not in assignments:
            raise ModelSyntaxError(species_line[symbol], f"Missing initial molecule count for species {symbol!r}")
    for symbol in rate_line:
        if symbol not in assignments:
            raise ModelSyntaxError(rate_line[symbol], f"Missing value for rate constant {symbol!r}")
    for symbol, (val, line) in assignments.items():
        if symbol not in used_rates and symbol not in used_species:
            raise ModelSyntaxError(line, f"Assigned symbol {symbol!r} is not used by any reaction")

    species = tuple(ordered_species)
    initial = np.empty(len(species), dtype=np.int64)
    for j, name in enumerate(species):
        value, line = assignments[name]
        if not value.isdigit():
            raise ModelSyntaxError(line, f"Initial molecule count for {name!r} must be a nonnegative integer")
        try:
            initial[j] = int(value)
        except OverflowError:
            raise ModelSyntaxError(line, f"Initial count for {name!r} is too large for this simulator") from None

    rates: dict[str, float] = {}
    for name in rate_line:
        value, line = assignments[name]
        number = float(value)
        if not math.isfinite(number):
            raise ModelSyntaxError(line, f"Rate constant {name!r} must be finite")
        rates[name] = number

    # Auto-generate names without colliding with a name explicitly supplied by the user.
    used_names = set(explicit_names)
    next_auto = 1
    reactions: list[Reaction] = []
    changes = np.zeros((len(raw_reactions), len(species)), dtype=np.int64)
    for j, (provided_name, left, right, rate, line) in enumerate(raw_reactions):
        if provided_name is None:
            while f"J{next_auto}" in used_names:
                next_auto += 1
            provided_name = f"J{next_auto}"
            used_names.add(provided_name)
            next_auto += 1
        reactions.append(Reaction(provided_name, dict(left), dict(right), rate, line))
        for name in species:
            if name not in boundary_species:
                changes[j, ordered_species[name]] = right.get(name, 0) - left.get(name, 0)

    events: list[Event] = []
    for condition, threshold_text, target, value_text, line in raw_events:
        threshold = float(threshold_text)
        if not math.isfinite(threshold):
            raise ModelSyntaxError(line, "Event threshold must be finite")
        kind = "time" if condition == "time" else "state"
        if kind == "state" and condition not in used_species:
            raise ModelSyntaxError(line, f"Event condition must reference a species, not {condition!r}")
        if target not in used_species and target not in used_rates:
            raise ModelSyntaxError(line, f"Unknown event assignment target {target!r}")
        is_species = target in used_species
        if value_text == target:
            # Identity assignments allow the required null-event V4 test.
            value: int | float | None = None
        else:
            if not re.fullmatch(_NUMBER, value_text):
                raise ModelSyntaxError(
                    line,
                    "Event assignments must be numeric or assign a symbol to itself",
                )
            if is_species:
                if not value_text.isdigit():
                    raise ModelSyntaxError(line, "Event species counts must be nonnegative integers")
                value = int(value_text)
                if value > np.iinfo(np.int64).max:
                    raise ModelSyntaxError(line, "Event molecule count exceeds int64 range")
            else:
                value = float(value_text)
                if not math.isfinite(value):
                    raise ModelSyntaxError(line, "Event rate constants must be finite")
        events.append(Event(f"E{len(events) + 1}", kind, condition, threshold,
                            target, value, is_species, line))

    return Model(species, initial, frozenset(boundary_species), rates, tuple(reactions), changes,
                 tuple(events))
