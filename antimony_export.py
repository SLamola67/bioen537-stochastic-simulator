"""Export a parsed BIOEN 537 model as *explicit-kinetics* Antimony.

Why this is needed:
    In our shorthand, ``A -> B; k`` means propensity ``k*A``.
    In actual Antimony, the expression after the semicolon is the kinetic
    law itself: ``A -> B; k`` is *constant*, not first-order mass action.

All kinetic expressions here match Model.propensities() exactly for integer
molecule counts in a compartment of unit volume.

This module does NOT use Tellurium/Antimony to perform its export.
"""
from __future__ import annotations

from pathlib import Path
import math

from model_parser import Model, Reaction


def _fresh_identifier(base: str, used: set[str]) -> str:
    candidate = base
    index = 2
    while candidate in used:
        candidate = f"{base}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _terms(model: Model, terms: dict[str, int] | object) -> str:
    """Format reactants/products using full stoichiometry and $ boundary marks."""
    pieces = []
    for name, coefficient in terms.items():
        prefix = "$" if name in model.boundary_species else ""
        species = f"{prefix}{name}"
        pieces.append(f"{coefficient} {species}" if coefficient != 1 else species)
    return " + ".join(pieces)


def kinetic_law(reaction: Reaction) -> str:
    """Explicit stochastic mass-action kinetic law (zero, first, second order)."""
    k = reaction.rate_name
    reactants = reaction.reactants
    total = sum(reactants.values())
    if total == 0:
        return k
    if total == 1:
        (species,) = reactants
        return f"{k}*{species}"
    if total == 2 and len(reactants) == 1:
        (species,) = reactants
        return f"{k}*{species}*({species}-1)/2"
    if total == 2 and len(reactants) == 2:
        a, b = reactants
        return f"{k}*{a}*{b}"
    raise ValueError("Unsupported reaction order; parser must restrict reactants to <=2")


def export_antimony(model: Model) -> str:
    """Export a model to Antimony with an explicit unit-volume compartment.

    A compartment with size 1 ensures that amount and concentration values
    are numerically identical. This does not imply that the SBML species
    have hasOnlySubstanceUnits=true; the graduate SBML exporter will set
    that flag directly.
    """
    if not isinstance(model, Model):
        raise TypeError("Expected a parsed Model object")
    used = set(model.species) | set(model.rate_constants) | {r.name for r in model.reactions}
    model_name = _fresh_identifier("BIOEN537_Model", used)
    volume_name = _fresh_identifier("BIOEN537_volume", used)
    lines = [
        "# Exported by Steve Lamola's BIOEN 537 simulator.",
        "# Kinetic laws are EXPLICIT; model input uses a shorter mass-action syntax.",
        "# Species amounts are molecule counts; volume = 1 makes numerical",
        "# concentration and amount values identical in this reference model.",
        f"model {model_name}()",
        f"  compartment {volume_name} = 1;",
    ]
    for species in model.species:
        marked = f"${species}" if species in model.boundary_species else species
        lines.append(f"  species {marked} in {volume_name};")
    lines.append("")
    for reaction in model.reactions:
        left, right = _terms(model, reaction.reactants), _terms(model, reaction.products)
        lines.append(
            f"  {reaction.name}: {left} -> {right}; {kinetic_law(reaction)};"
        )
    lines.append("")
    for species, amount in zip(model.species, model.initial_counts):
        lines.append(f"  {species} = {int(amount)};")
    for name, rate in model.rate_constants.items():
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(f"Invalid rate constant {name}: {rate}")
        lines.append(f"  {name} = {format(rate, '.15g')};")
    if model.events:
        lines.extend(["", "  # One-shot events: each has a private flag to prevent retriggering."])
    for event in model.events:
        flag = _fresh_identifier(f"BIOEN537_{event.name}_fired", used)
        label = _fresh_identifier(f"BIOEN537_{event.name}", used)
        condition = (f"time >= {format(event.threshold, '.15g')}" if event.kind == "time"
                     else f"{event.condition_symbol} > {format(event.threshold, '.15g')}")
        assignment = (event.assignment_target if event.assignment_value is None
                      else format(event.assignment_value, '.15g')
                      if isinstance(event.assignment_value, float)
                      else str(event.assignment_value))
        lines.append(f"  {flag} = 0;")
        lines.append(
            f"  {label}: at (({condition}) && ({flag} == 0)), t0=false: "
            f"{event.assignment_target} = {assignment}, {flag} = 1;"
        )
    lines.extend(["end", ""])
    return "\n".join(lines)


def save_antimony(model: Model, filename: str | Path) -> Path:
    """Save exported Antimony text to a UTF-8 file."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(export_antimony(model), encoding="utf-8")
    return path
