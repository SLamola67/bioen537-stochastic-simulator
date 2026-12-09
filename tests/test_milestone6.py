"""Distribution checks for the GitHub / Streamlit Cloud package; no network calls."""
from pathlib import Path
import tomllib
import unittest
from model_parser import parse_model
from gillespie import simulate
from ensemble import run_ensemble

ROOT = Path(__file__).resolve().parents[1]


class Milestone6ReleaseTests(unittest.TestCase):
    def test_deploy_files_present_at_repo_root(self):
        for name in ('app.py','requirements.txt','.streamlit/config.toml','DEPLOYMENT_GUIDE.md',
                     'FINAL_REPORT_DRAFT.md','RELEASE_CHECKLIST.md','DEMO_SCRIPT.md',
                     'preflight_deploy.py'):
            with self.subTest(name=name):
                self.assertTrue((ROOT/name).is_file())

    def test_requirements_have_independent_reference_and_fallback(self):
        full=(ROOT/'requirements.txt').read_text(encoding='utf-8')
        core=(ROOT/'requirements-core.txt').read_text(encoding='utf-8')
        for dep in ('streamlit','numpy','matplotlib','python-libsbml'):
            with self.subTest(dep=dep):
                self.assertIn(dep, full)
                self.assertIn(dep, core)
        self.assertIn('tellurium==2.2.13.1',full)
        self.assertNotIn('tellurium==2.2.13.1',core)

    def test_streamlit_config_is_valid_toml(self):
        config=tomllib.loads((ROOT/'.streamlit/config.toml').read_text(encoding='utf-8'))
        self.assertIn('theme',config)

    def test_gitignore_excludes_secrets(self):
        contents=(ROOT/'.gitignore').read_text(encoding='utf-8')
        self.assertIn('.streamlit/secrets.toml', contents)
        self.assertIn('.env', contents)

    def test_release_does_not_depend_on_example_specific_engine(self):
        m=parse_model('J1: X -> Y; k\nX = 4\nY = 0\nk = 1')
        t=simulate(m, 2.0,seed=2026)
        e=run_ensemble(m,2.0,3,0.5,seed=2026)
        self.assertEqual(m.species,('X','Y'))
        self.assertEqual(len(t.species),2)
        self.assertEqual(e.mean.shape[1],2)


if __name__=='__main__':unittest.main()
