"""Spyder/terminal: inspect environment for the browser interface (no installation)."""
from __future__ import annotations

import importlib
import sys


def main():
    print("\nBIOEN 537 — Milestone 5 browser setup check")
    print("Python:", sys.version.split()[0])
    print("Interpreter:", sys.executable)
    dependencies = [
        ("streamlit", "Streamlit user interface", True),
        ("numpy", "Numerical engine", True),
        ("matplotlib", "Graphics", True),
        ("libsbml", "Graduate SBML export", True),
        ("tellurium", "Independent V2 validation", False),
    ]
    missing_core = []
    for module, purpose, required in dependencies:
        try:
            loaded = importlib.import_module(module)
            version = getattr(loaded, '__version__', None) or getattr(loaded, 'VERSION', '?')
            if module == 'libsbml':
                version = loaded.getLibSBMLDottedVersion()
            print(f"  {module:12s}: OK ({version}) — {purpose}")
        except Exception as exc:
            print(f"  {module:12s}: NOT AVAILABLE ({type(exc).__name__}: {exc})")
            if required:
                missing_core.append(module)
    if 'streamlit' in missing_core:
        print("\nTo install only Streamlit in this interpreter, run in Windows Command Prompt:")
        print(f'  "{sys.executable}" -m pip install "streamlit>=1.44,<2"')
    if missing_core:
        print("\nPlease resolve the missing libraries before launching the full interface.")
    else:
        print("\nCore setup looks ready. To start the web application:")
        print(f'  "{sys.executable}" -m streamlit run app.py')
    print("\nNote: the app must be launched from a terminal, not with Spyder F5.")


if __name__ == '__main__':
    main()
