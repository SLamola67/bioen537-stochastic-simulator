"""Focused acceptance tests of parser and single-trajectory simulation."""
from pathlib import Path
import sys
import csv
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_parser import ModelSyntaxError, parse_model
from gillespie import simulate, save_trajectory_csv
from plotting import plot_trajectory


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.assignment = (ROOT / "examples" / "sauro_six_reactions.txt").read_text(encoding="utf-8")

    def test_sauro_example_loads(self):
        m = parse_model(self.assignment)
        self.assertEqual(m.species, ("A", "B", "C", "D", "X"))
        self.assertEqual(m.initial_counts.tolist(), [100, 50, 0, 0, 10])
        self.assertEqual(len(m.reactions), 6)
        self.assertEqual(m.boundary_species, frozenset({"X"}))
        np.testing.assert_allclose(m.propensities(), [5, 0, 2.475, 2, 0, 2])

    def test_2a_pair_count(self):
        m = parse_model("2 A -> D; k\nA = 3\nD = 0\nk = 1")
        self.assertEqual(m.propensities()[0], 3)  # Three distinct pairs at A=3.
        self.assertEqual(m.propensities(np.array([1, 0]))[0], 0)

    def test_same_species_twice_is_combined(self):
        m = parse_model("A + A -> D; k\nA = 3\nD = 0\nk = 1")
        self.assertEqual(m.propensities()[0], 3)
        np.testing.assert_array_equal(m.change_for("J1"), [-2, 1])

    def test_boundary_count_does_not_change(self):
        m = parse_model(self.assignment)
        self.assertEqual(m.change_for("J6")[-1], 0)
        self.assertEqual(m.change_for("J6")[0], 1)

    def test_comment_blank_lines_and_auto_name(self):
        m = parse_model("# only a comment\n\nJ1: -> A; k\nA -> ; k\nA = 3\nk = 1")
        self.assertEqual([r.name for r in m.reactions], ["J1", "J2"])

    def test_missing_rate_has_correct_line(self):
        with self.assertRaises(ModelSyntaxError) as context:
            parse_model("J1: A -> B; k1\nA = 10\nB = 0")
        self.assertEqual(context.exception.line, 1)
        self.assertIn("k1", str(context.exception))

    def test_bad_reaction_term_line(self):
        with self.assertRaises(ModelSyntaxError) as context:
            parse_model("A + -> B; k\nA = 1\nB = 0\nk = 1")
        self.assertEqual(context.exception.line, 1)

    def test_unsupported_third_reactant(self):
        with self.assertRaises(ModelSyntaxError) as context:
            parse_model("A + B + C -> D; k\nA=1\nB=1\nC=1\nD=0\nk=1")
        self.assertIn("two reactant", str(context.exception))

    def test_duplicate_assignment(self):
        with self.assertRaises(ModelSyntaxError) as context:
            parse_model("-> A; k\nA=2\nA=3\nk=1")
        self.assertEqual(context.exception.line, 3)

    def test_fractional_species_count_rejected(self):
        with self.assertRaises(ModelSyntaxError) as context:
            parse_model("-> A; k\nA=2.5\nk=1")
        self.assertIn("integer", str(context.exception))

    def test_no_input_rate_expression(self):
        with self.assertRaises(ModelSyntaxError) as context:
            parse_model("A -> B; k*A\nA=1\nB=0\nk=1")
        self.assertEqual(context.exception.line, 1)

    def test_reserved_time_name_rejected(self):
        with self.assertRaises(ModelSyntaxError) as context:
            parse_model("time -> A; k\ntime=1\nA=0\nk=1")
        self.assertIn("reserved", str(context.exception))

    def test_missing_species_count(self):
        with self.assertRaises(ModelSyntaxError) as context:
            parse_model("A -> B; k\nA=1\nk=1")
        self.assertIn("B", str(context.exception))

    def test_boundary_product_is_unchanged(self):
        m = parse_model("A -> $B; k\nA=10\nB=0\nk=1")
        np.testing.assert_array_equal(m.change_for("J1"), [-1, 0])


class GillespieTests(unittest.TestCase):
    def setUp(self):
        self.model = parse_model((ROOT / "examples" / "birth_death.txt").read_text())

    def test_repeated_seed_is_identical(self):
        a = simulate(self.model, 10, seed=123)
        b = simulate(self.model, 10, seed=123)
        np.testing.assert_array_equal(a.times, b.times)
        np.testing.assert_array_equal(a.counts, b.counts)
        self.assertEqual(a.fired_reactions, b.fired_reactions)

    def test_different_seeds_usually_differ(self):
        a = simulate(self.model, 10, seed=123)
        b = simulate(self.model, 10, seed=124)
        self.assertFalse(np.array_equal(a.times, b.times))

    def test_counts_never_negative(self):
        simulation = simulate(self.model, 50, seed=42)
        self.assertTrue((simulation.counts >= 0).all())
        self.assertTrue((np.diff(simulation.times) >= 0).all())
        self.assertLessEqual(simulation.times[-1], 50)

    def test_zero_total_propensity(self):
        m = parse_model("A -> ; k\nA=0\nk=1")
        result = simulate(m, 20, seed=1)
        self.assertEqual(result.times.tolist(), [0])
        self.assertEqual(result.counts.tolist(), [[0]])

    def test_csv_includes_initial_row_and_each_firing(self):
        result = simulate(self.model, 2, seed=123)
        with tempfile.TemporaryDirectory() as d:
            filename = save_trajectory_csv(result, Path(d) / "output.csv")
            with filename.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ["time", "A"])
            self.assertEqual(len(rows), 2 + len(result.fired_reactions))

    def test_plot_extends_to_end_time(self):
        # Respect the existing Spyder/IPython plotting backend.
        import matplotlib.pyplot as plt
        result = simulate(self.model, 2, seed=3)
        fig, ax = plot_trajectory(result)
        self.assertEqual(ax.lines[0].get_drawstyle(), "steps-post")
        self.assertAlmostEqual(float(ax.lines[0].get_xdata()[-1]), 2)
        plt.close(fig)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            simulate(self.model, -1, seed=42)
        with self.assertRaises(ValueError):
            simulate(self.model, 2, seed=42, rng=np.random.default_rng(42))


if __name__ == "__main__":
    unittest.main()
