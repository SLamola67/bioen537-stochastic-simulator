"""Export BIOEN 537 models DIRECTLY from internal structures using python-libsbml.

Never use Tellurium/Antimony/getSBML() to construct SBML. Species represent
integer molecule amounts: initialAmount + hasOnlySubstanceUnits=true.

Events are one-shot via an internal 'already fired' parameter; standard SBML
triggers alone can retrigger if a species crosses the threshold repeatedly.
"""
from __future__ import annotations

from pathlib import Path
from model_parser import Model
from antimony_export import kinetic_law


def _load_libsbml():
    try:
        import libsbml
    except ImportError as exc:
        raise ImportError(
            "SBML export requires python-libsbml in the SAME Python environment "
            "as Spyder. Run check_libsbml.py first; do not change packages blindly."
        ) from exc
    return libsbml


def _require_success(libsbml, operation_result, description):
    if operation_result != libsbml.LIBSBML_OPERATION_SUCCESS:
        raise ValueError(f"libSBML failed to {description} (status {operation_result})")


def _unique_id(base: str, used: set[str]) -> str:
    value = base
    n = 2
    while value in used:
        value = f"{base}_{n}"
        n += 1
    used.add(value)
    return value


def _ast_number(libsbml, x: float):
    # Use the *parser* for numeric values, avoiding AST integer/real distinctions.
    ast = libsbml.parseL3Formula(format(float(x), ".17g"))
    if ast is None:
        raise ValueError(f"Unable to create libSBML numeric AST for {x!r}")
    return ast


def _ast_symbol(libsbml, symbol: str):
    if symbol == "time":
        return libsbml.ASTNode(libsbml.AST_NAME_TIME)
    node = libsbml.ASTNode(libsbml.AST_NAME)
    _require_success(libsbml, node.setName(symbol), f"name AST symbol {symbol}")
    return node


def _ast_binary(libsbml, kind, lhs, rhs):
    node = libsbml.ASTNode(kind)
    _require_success(libsbml, node.addChild(lhs), "create left AST child")
    _require_success(libsbml, node.addChild(rhs), "create right AST child")
    return node


def export_sbml(model: Model, *, check_consistency: bool = True) -> str:
    """Return SBML Level 3 Version 2 XML built from parsed Model using libSBML.

    For events, internal one-shot flags are exported as SBML parameters set by
    the event at firing. Every loaded model therefore uses one consistent
    internal representation for its solver, Antimony exporter and SBML exporter.

    Consistency check treats libSBML errors/fatal errors as failures; nonfatal
    unit warnings may remain because shorthand input does not specify units.
    """
    if not isinstance(model, Model):
        raise TypeError("Expected a parsed Model")
    libsbml = _load_libsbml()
    document = libsbml.SBMLDocument(3, 2)
    sbml_model = document.createModel()
    _require_success(libsbml, sbml_model.setId("BIOEN537_Model"), "name the SBML model")
    _require_success(libsbml, sbml_model.setName("BIOEN 537 stochastic simulation model"),
                     "set the SBML model name")
    _require_success(libsbml, sbml_model.setSubstanceUnits("item"), "set molecule-count units")
    _require_success(libsbml, sbml_model.setExtentUnits("item"), "set extent units")
    _require_success(libsbml, sbml_model.setTimeUnits("second"), "set time units")

    used_ids = set(model.species) | set(model.rate_constants)
    compartment_id = _unique_id("BIOEN537_cell", used_ids)
    compartment = sbml_model.createCompartment()
    _require_success(libsbml, compartment.setId(compartment_id), "name compartment")
    _require_success(libsbml, compartment.setConstant(True), "set constant compartment")
    _require_success(libsbml, compartment.setSpatialDimensions(3), "set compartment dimension")
    _require_success(libsbml, compartment.setSize(1.0), "set compartment volume")
    _require_success(libsbml, compartment.setUnits("litre"), "set compartment volume units")

    for name, initial_count in zip(model.species, model.initial_counts):
        species = sbml_model.createSpecies()
        _require_success(libsbml, species.setId(name), f"name species {name}")
        _require_success(libsbml, species.setCompartment(compartment_id), f"compartment for {name}")
        _require_success(libsbml, species.setInitialAmount(float(initial_count)),
                         f"set initialAmount for {name}")
        _require_success(libsbml, species.setHasOnlySubstanceUnits(True),
                         f"set hasOnlySubstanceUnits for {name}")
        _require_success(libsbml, species.setSubstanceUnits("item"), f"set item units for {name}")
        _require_success(libsbml, species.setBoundaryCondition(name in model.boundary_species),
                         f"set boundaryCondition for {name}")
        _require_success(libsbml, species.setConstant(False), f"set constant flag for {name}")

    # Parameters are nonconstant if an event can change their values.
    changed_parameters = {e.assignment_target for e in model.events
                          if not e.assignment_is_species}
    for name, rate in model.rate_constants.items():
        parameter = sbml_model.createParameter()
        _require_success(libsbml, parameter.setId(name), f"name parameter {name}")
        _require_success(libsbml, parameter.setValue(float(rate)), f"set parameter {name}")
        _require_success(libsbml, parameter.setConstant(name not in changed_parameters),
                         f"set constant flag for parameter {name}")

    for reaction in model.reactions:
        sbml_reaction = sbml_model.createReaction()
        rid = _unique_id(reaction.name, used_ids)
        _require_success(libsbml, sbml_reaction.setId(rid), f"name reaction {rid}")
        _require_success(libsbml, sbml_reaction.setName(reaction.name), "set original reaction name")
        _require_success(libsbml, sbml_reaction.setReversible(False), "set reaction irreversible")
        # SBML Level 3 Version 2 removed the reaction "fast" attribute.
        # All reactions are implicitly non-fast in L3V2; setFast(False)
        # returns LIBSBML_UNEXPECTED_ATTRIBUTE (-2) with libSBML 5.21.2.
        for is_product, side in ((False, reaction.reactants), (True, reaction.products)):
            for name, stoich in side.items():
                ref = (sbml_reaction.createProduct() if is_product
                       else sbml_reaction.createReactant())
                _require_success(libsbml, ref.setSpecies(name), "name species reference")
                _require_success(libsbml, ref.setStoichiometry(float(stoich)),
                                 "set species-reference stoichiometry")
                _require_success(libsbml, ref.setConstant(True), "set species-reference constant")
        kinetic = sbml_reaction.createKineticLaw()
        formula = kinetic_law(reaction)
        law_ast = libsbml.parseL3Formula(formula)
        if law_ast is None:
            raise ValueError(f"libSBML cannot parse kinetic law {formula!r}")
        _require_success(libsbml, kinetic.setMath(law_ast), "set kinetic-law math")

    for event in model.events:
        gate_id = _unique_id(f"BIOEN537_{event.name}_fired", used_ids)
        gate = sbml_model.createParameter()
        _require_success(libsbml, gate.setId(gate_id), "create one-shot event flag")
        _require_success(libsbml, gate.setValue(0.0), "initialize one-shot flag")
        _require_success(libsbml, gate.setConstant(False), "make one-shot flag mutable")
        _require_success(libsbml, gate.setUnits("dimensionless"), "set one-shot flag units")

        sbml_event = sbml_model.createEvent()
        event_id = _unique_id(f"BIOEN537_{event.name}", used_ids)
        _require_success(libsbml, sbml_event.setId(event_id), "name event")
        _require_success(libsbml, sbml_event.setUseValuesFromTriggerTime(True),
                         "set event-value evaluation time")
        trigger = sbml_event.createTrigger()
        _require_success(libsbml, trigger.setPersistent(True), "set persistent trigger")
        # initialValue=False causes a true state condition at t=0 to fire once.
        _require_success(libsbml, trigger.setInitialValue(False), "set initial trigger state")

        compare = _ast_binary(
            libsbml,
            (libsbml.AST_RELATIONAL_GEQ if event.kind == "time" else libsbml.AST_RELATIONAL_GT),
            _ast_symbol(libsbml, event.condition_symbol),
            _ast_number(libsbml, event.threshold),
        )
        gate_not_fired = _ast_binary(libsbml, libsbml.AST_RELATIONAL_EQ,
                                     _ast_symbol(libsbml, gate_id), _ast_number(libsbml, 0))
        condition = _ast_binary(libsbml, libsbml.AST_LOGICAL_AND,
                                compare, gate_not_fired)
        _require_success(libsbml, trigger.setMath(condition), "set event condition")
        target_assignment = sbml_event.createEventAssignment()
        _require_success(libsbml, target_assignment.setVariable(event.assignment_target),
                         "set event assignment target")
        value_ast = (_ast_symbol(libsbml, event.assignment_target)
                     if event.assignment_value is None
                     else _ast_number(libsbml, event.assignment_value))
        _require_success(libsbml, target_assignment.setMath(value_ast), "set event assignment value")

        flag_assignment = sbml_event.createEventAssignment()
        _require_success(libsbml, flag_assignment.setVariable(gate_id),
                         "set one-shot flag assignment target")
        _require_success(libsbml, flag_assignment.setMath(_ast_number(libsbml, 1.0)),
                         "set one-shot flag to 1")

    if check_consistency:
        document.checkConsistency()
        important = []
        for i in range(document.getNumErrors()):
            error = document.getError(i)
            if error.getSeverity() in (libsbml.LIBSBML_SEV_ERROR, libsbml.LIBSBML_SEV_FATAL):
                important.append(error.getMessage())
        if important:
            raise ValueError("libSBML reports model errors:\n- " + "\n- ".join(important[:10]))
    xml = libsbml.writeSBMLToString(document)
    if not xml:
        raise ValueError("libSBML failed to serialize the SBML document")
    return xml


def save_sbml(model: Model, filename: str | Path, *, check_consistency: bool = True) -> Path:
    """Write directly generated and consistency-checked Level 3 SBML to file."""
    destination = Path(filename)
    text = export_sbml(model, check_consistency=check_consistency)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")
    return destination
