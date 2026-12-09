"""Run this in Spyder with F5 for the all Milestone 1–5 automated unit and UI-smoke tests."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(
        start_dir=str(ROOT / "tests"), top_level_dir=str(ROOT), pattern="test_*.py"
    )
    results = unittest.TextTestRunner(verbosity=2).run(suite)
    if not results.wasSuccessful():
        raise SystemExit("One or more tests failed; please share the console output")
