"""Read-only diagnostic: checks dependencies and a tiny genuine simulation.

Can be run in Spyder with F5 or Command Prompt with:
    python preflight_deploy.py
Does NOT start a web server, install anything, or publish files.
"""
from __future__ import annotations
import importlib
import sys
from pathlib import Path


def main() -> int:
    print("BIOEN 537 — Public deployment preflight")
    print("Python:", sys.version.split()[0])
    print("Interpreter:", sys.executable)
    failures=[]
    required=[("numpy", "Numerical engine"), ("matplotlib", "Plots"),
              ("streamlit", "Webpage"), ("libsbml", "SBML Level 3 export")]
    for name, purpose in required:
        try:
            m=importlib.import_module(name)
            print(f"  PASS {name} {getattr(m,'__version__',getattr(m,'LIBSBML_DOTTED_VERSION','installed'))} — {purpose}")
        except Exception as ex:
            failures.append(name)
            print(f"  MISSING {name}: {type(ex).__name__}: {ex}")
    try:
        t=importlib.import_module("tellurium")
        print(f"  OPTIONAL tellurium {getattr(t,'__version__','installed')} — V2 available")
    except Exception:
        print("  OPTIONAL tellurium unavailable — V2 must run locally and be documented")
    try:
        from model_parser import parse_model
        from gillespie import simulate
        from ensemble import run_ensemble
        m=parse_model((Path(__file__).parent/"examples"/"birth_death.txt").read_text(encoding="utf-8"))
        x=simulate(m, 1.0, seed=42)
        y=run_ensemble(m, 2.0, 3, 0.5, seed=42)
        assert len(x.times)>=1 and len(y.grid_times)>0
        print("  PASS end-to-end engine smoke test")
    except Exception as ex:
        failures.append("engine")
        print(f"  FAILED engine smoke test: {type(ex).__name__}: {ex}")
    if failures:
        print("RESULT: INCOMPLETE (fix required packages or simulation errors first)")
        return 1
    print("RESULT: Local preflight passed. This does NOT prove that hosted deployment works.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
