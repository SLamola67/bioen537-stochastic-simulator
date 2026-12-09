"""Milestone 3 unit/adapter tests. No Tellurium installation is required.

A fake RoadRunner is ONLY used to test the adapter's procedural behavior.
These tests do not establish statistical agreement with real Tellurium.
"""
from pathlib import Path
import tempfile
import sys
import unittest
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_parser import parse_model
from antimony_export import export_antimony, kinetic_law, save_antimony
from ensemble import run_ensemble
from tellurium_comparison import (
    _check_reference_results, analytic_v2_mean, bootstrap_sd_difference_intervals,
    compare_ensembles, run_tellurium_ensemble, TelluriumEnsemble,
)


class AntimonyExportTests(unittest.TestCase):
    def test_three_reaction_model_explicit_kinetics(self):
        model = parse_model((ROOT / 'examples' / 'v2_three_reactions.txt').read_text())
        a = export_antimony(model)
        self.assertIn('compartment BIOEN537_volume = 1;', a)
        self.assertIn('species A in BIOEN537_volume;', a)
        self.assertIn('species B in BIOEN537_volume;', a)
        self.assertIn('J1:  -> A; k_birth;', a)
        self.assertIn('J2: A -> B; k_convert*A;', a)
        self.assertIn('J3: B -> ; k_remove*B;', a)
        self.assertIn('A = 0;', a)
        self.assertIn('k_convert = 0.15;', a)
        self.assertIn('end', a)
        self.assertNotIn('J2: A -> B; k_convert;', a)

    def test_sauro_all_four_kinetic_cases_and_boundary(self):
        model = parse_model((ROOT / 'examples' / 'sauro_six_reactions.txt').read_text())
        a = export_antimony(model)
        self.assertIn('J1: A + B -> C; k1*A*B;', a)
        self.assertIn('J2: C -> A + B; k2*C;', a)
        self.assertIn('J3: 2 A -> D; k3*A*(A-1)/2;', a)
        self.assertIn('J4:  -> A; k4;', a)
        self.assertIn('J5: D -> ; k5*D;', a)
        self.assertIn('species $X in BIOEN537_volume;', a)
        self.assertIn('J6: $X -> A; k6*X;', a)
        self.assertIn('X = 10;', a)

    def test_multiple_identical_species_in_terms(self):
        model = parse_model('J1: A + A -> 2 B; k\nA = 4\nB = 0\nk = 1')
        a = export_antimony(model)
        self.assertIn('J1: 2 A -> 2 B; k*A*(A-1)/2;', a)

    def test_unlabeled_reaction_and_no_species_on_side(self):
        model = parse_model('-> A; k\nA -> ; d\nA = 1\nk = 2\nd = 0.5')
        a = export_antimony(model)
        self.assertIn('J1:  -> A; k;', a)
        self.assertIn('J2: A -> ; d*A;', a)

    def test_export_avoids_compartment_name_collision(self):
        m = parse_model('BIOEN537_volume -> A; k\nBIOEN537_volume = 1\nA = 0\nk = 1')
        a = export_antimony(m)
        self.assertIn('compartment BIOEN537_volume_2 = 1;', a)
        self.assertIn('species BIOEN537_volume in BIOEN537_volume_2;', a)

    def test_kinetic_expression_numeric_consistency(self):
        model = parse_model((ROOT / 'examples' / 'sauro_six_reactions.txt').read_text())
        symbols = dict(model.rate_constants)
        for sample_A in [0, 1, 2, 10, 100]:
            counts = model.initial_counts.copy()
            counts[0] = sample_A
            calculated = model.propensities(counts)
            values = dict(zip(model.species, map(int, counts)))
            values.update(symbols)
            for j, reaction in enumerate(model.reactions):
                # Only trusted expressions BUILT by our exporter in a closed
                # test namespace; no untrusted model text is evaluated here.
                law = kinetic_law(reaction)
                expression_value = eval(law, {"__builtins__": {}}, values)
                self.assertAlmostEqual(expression_value, calculated[j], places=10)

    def test_save_utf8_export(self):
        model = parse_model('A -> B; k\nA = 3\nB = 0\nk = 0.2')
        with tempfile.TemporaryDirectory() as t:
            target = Path(t) / 'nested' / 'model.ant'
            returned = save_antimony(model, target)
            self.assertEqual(returned, target)
            self.assertEqual(target.read_text(encoding='utf-8'), export_antimony(model))


class FakeIntegrator:
    def __init__(self):
        self.variable_step_size = False


class FakeRoadRunner:
    """Deterministic fixture, solely to exercise interface and grid semantics."""
    def __init__(self):
        self.integrator = FakeIntegrator()
        self.set_integrator_calls = []
        self.reset_count = 0
        self.seeds = []
        self.sim_calls = []

    def setIntegrator(self, name):
        self.set_integrator_calls.append(name)

    def resetToOrigin(self):
        self.reset_count += 1

    def setSeed(self, seed, resetModel=True):
        # Check that the optional second argument is boolean, not a solver name.
        if not isinstance(resetModel, bool):
            raise TypeError("resetModel must be bool")
        self.seeds.append((seed, resetModel))

    def gillespie(self, start, end, *, selections):
        self.sim_calls.append((start, end, tuple(selections)))
        # Note last firing at 1.1 is AFTER requested T=1, so must NOT
        # enter gridded value at T=1.
        return np.array([[0, 0, 0], [0.3, 1, 0], [0.7, 0, 1], [1.1, 8, 8]])


class TelluriumAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = parse_model((ROOT / 'examples' / 'v2_three_reactions.txt').read_text())

    def test_fake_reference_uses_variable_steps_and_same_grid(self):
        rr = FakeRoadRunner()
        def factory(text):
            self.assertIn('k_convert*A', text)
            return rr
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            result = run_tellurium_ensemble(self.model, 1.0, 3, 0.5,
                                            seed=42, reference_factory=factory)
        self.assertEqual(rr.set_integrator_calls, ['gillespie'])
        self.assertTrue(rr.integrator.variable_step_size)
        self.assertEqual(rr.reset_count, 3)
        self.assertEqual(len(rr.seeds), 3)
        self.assertEqual(len({s for s, _ in rr.seeds}), 3)
        self.assertTrue(all(isinstance(reset, bool) and reset for _, reset in rr.seeds))
        self.assertEqual(rr.sim_calls[0], (0, 1.0, ('time', 'A', 'B')))
        np.testing.assert_array_equal(result.grid_times, [0, .5, 1])
        np.testing.assert_array_equal(result.samples[0], [[0, 0], [1, 0], [0, 1]])
        self.assertEqual(result.samples.shape, (3, 3, 2))
        self.assertEqual(result.raw_sizes, (3, 3, 3))

    def test_initial_counts_must_agree(self):
        rows = np.array([[0, 55, 0], [0.2, 54, 1]])
        with self.assertRaisesRegex(ValueError, 'initial counts disagree'):
            _check_reference_results(rows, self.model, 1)

    def test_noninteger_and_negative_rejected(self):
        for counts in [(.4, 0), (-1, 0)]:
            rows = np.array([[0, 0, 0], [.3, counts[0], counts[1]]])
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, 'noninteger'):
                _check_reference_results(rows, self.model, 1)

    def test_decreasing_time_rejected(self):
        rows = np.array([[0, 0, 0], [.5, 1, 0], [.4, 0, 1]])
        with self.assertRaisesRegex(ValueError, 'decreasing'):
            _check_reference_results(rows, self.model, 1)

    def test_bad_seed_or_n_rejected(self):
        for seed in (-1, True):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                run_tellurium_ensemble(self.model, 1, 3, .1, seed=seed, reference_factory=lambda _:FakeRoadRunner())
        with self.assertRaises(ValueError):
            run_tellurium_ensemble(self.model, 1, 0, .1, reference_factory=lambda _:FakeRoadRunner())


class V2StatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = parse_model((ROOT / 'examples' / 'v2_three_reactions.txt').read_text())

    def test_analytical_birth_convert_degrade_model(self):
        t = np.array([0, 1, 5, 60, 1000])
        expected = analytic_v2_mean(t)
        self.assertEqual(expected.shape, (5, 2))
        np.testing.assert_array_equal(expected[0], [0, 0])
        np.testing.assert_allclose(expected[-1], [2/.15, 2/.08], atol=1e-9)
        self.assertTrue(np.all(np.diff(expected, axis=0) >= -1e-10))

    def test_bootstrap_ci_shapes_and_finite(self):
        rng = np.random.default_rng(4)
        x = rng.poisson(5, (20, 4, 2))
        y = rng.poisson(5, (20, 4, 2))
        lo, hi = bootstrap_sd_difference_intervals(x, y, n_boot=40, seed=42)
        self.assertEqual(lo.shape, (4, 2))
        self.assertTrue(np.isfinite(lo).all())
        self.assertTrue(np.all(lo <= hi))

    def test_compare_same_data_has_zero_mean_deviation(self):
        own = run_ensemble(self.model, 3, 5, .5, seed=5)
        ref = TelluriumEnsemble(own.species, own.grid_times, own.samples.copy(),
                                own.mean.copy(), own.sd.copy(), own.n_runs, (4,)*own.n_runs)
        result = compare_ensembles(own, ref, n_boot=40)
        np.testing.assert_array_equal(result.mean_z, 0)
        self.assertEqual(result.species, ('A','B'))
        self.assertTrue(all('mean_rmse' in x for x in result.coverage_summary().values()))

    def test_comparison_requires_two_independent_runs(self):
        own = run_ensemble(self.model, 1, 1, .5, seed=5)
        ref = TelluriumEnsemble(own.species, own.grid_times, own.samples,
                                own.mean, own.sd, own.n_runs, (4,))
        with self.assertRaisesRegex(ValueError, 'at least two'):
            compare_ensembles(own, ref)


if __name__ == '__main__':
    unittest.main()
