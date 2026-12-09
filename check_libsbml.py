"""Spyder F5: check libSBML availability, direct export and Tellurium load.

No packages are changed or installed by this script.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_parser import parse_model


def main():
    print("\nBIOEN 537 — Graduate SBML check")
    print("Python executable:", sys.executable)
    try:
        import libsbml
    except ImportError as exc:
        print("python-libsbml: MISSING in this interpreter")
        print("Error:", exc)
        print("If missing, share this output before changing the environment.")
        return
    print("libSBML:", libsbml.getLibSBMLDottedVersion())
    from sbml_export import save_sbml
    samples = [
        ('birth_death.txt', 0),
        ('sauro_six_reactions.txt', 0),
        ('v5_reset_birth_death.txt', 1),
        ('state_threshold.txt', 1),
    ]
    try:
        import tellurium as te
    except ImportError:
        te = None
        print('Tellurium unavailable; only libSBML validation will be checked')
    all_pass = True
    for filename, n_events in samples:
        print('\nChecking model:', filename)
        try:
            model = parse_model((ROOT / 'examples' / filename).read_text())
            path = save_sbml(model, ROOT / 'output' / (filename.removesuffix('.txt') + '.xml'))
            loaded = libsbml.readSBMLFromFile(str(path))
            assert loaded.getLevel() == 3
            assert loaded.getModel().getNumEvents() == n_events
            assert loaded.getModel().getNumReactions() == len(model.reactions)
            assert all(s.getHasOnlySubstanceUnits() for s in loaded.getModel().getListOfSpecies())
            print('  Direct SBML generation, consistency check and reload: PASSED')
            print('  Path:', path)
            print('  Level/Version:', loaded.getLevel(), loaded.getVersion())
            if te is not None:
                rr = te.loadSBMLModel(str(path))
                rr.resetToOrigin()
                rr.setSeed(1234)  # Tellurium 2.2.13.1: setSeed(seed, resetModel=True)
                raw = rr.gillespie(0, 30, selections=['time', *model.species])
                print('  Tellurium loaded model, r.gillespie() output shape:', raw.shape)
        except Exception as exc:
            all_pass = False
            print('  FAILED:', type(exc).__name__, str(exc))
    print('\nOVERALL:', 'ALL CHECKS PASSED' if all_pass else 'INCOMPLETE — share this output')


if __name__ == '__main__':
    main()
