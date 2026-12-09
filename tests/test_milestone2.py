"""Milestone 2 acceptance tests: zero-order hold, independent ensembles, stats, CSV and plots."""
from pathlib import Path
import csv
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ensemble import (
    regular_time_grid, sample_on_grid, summarize_samples,
    run_ensemble, save_ensemble_csv,
)
from gillespie import Trajectory
from model_parser import parse_model
from plotting import plot_ensemble


class GridTests(unittest.TestCase):
    def test_exact_grid(self):
        np.testing.assert_allclose(regular_time_grid(1, .25), [0, .25, .5, .75, 1])

    def test_nonmultiple_endpoint_is_not_appended(self):
        np.testing.assert_allclose(regular_time_grid(1, .3), [0, .3, .6, .9])

    def test_floating_point_exact_endpoint(self):
        np.testing.assert_allclose(regular_time_grid(.3, .1), [0, .1, .2, .3])

    def test_grid_may_contain_only_zero(self):
        np.testing.assert_array_equal(regular_time_grid(1, 2), [0])

    def test_grid_rejects_invalid_inputs(self):
        for T, dt in [(0, .1), (1, 0), (-1, .2), (float("inf"), 1), (2, float("nan"))]:
            with self.subTest(T=T, dt=dt), self.assertRaises(ValueError):
                regular_time_grid(T, dt)
        with self.assertRaises(ValueError):
            regular_time_grid(100, 0.00001)

    def test_zero_order_hold_at_and_between_firings(self):
        trajectory = Trajectory(
            species=("A", "B"),
            times=np.array([0.0, .4, 1.5, 2.0]),
            counts=np.array([[10, 0], [11, 0], [11, 1], [9, 1]]),
            fired_reactions=("J1", "J2", "J3"), end_time=3.0,
        )
        grid = np.array([0, .3, .4, 1, 1.5, 2, 2.5, 3])
        expected = [[10, 0], [10, 0], [11, 0], [11, 0], [11, 1],
                    [9, 1], [9, 1], [9, 1]]
        np.testing.assert_array_equal(sample_on_grid(trajectory, grid), expected)

    def test_grid_requires_valid_times(self):
        traj = Trajectory(("A",), np.array([0]), np.array([[1]]), (), 1.0)
        for grid in ([], [-1], [0, -1], [0, .2, .1], [0, 2], [0, float("nan")]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                sample_on_grid(traj, np.array(grid))


class StatisticsTests(unittest.TestCase):
    def test_known_means_and_sample_sds(self):
        # N=2, two times, two species: (10,14) gives mean12, SD sqrt(8).
        s = np.array([[[10, 1], [14, 5]], [[14, 3], [10, 9]]])
        mean, sd = summarize_samples(s)
        np.testing.assert_array_equal(mean, [[12, 2], [12, 7]])
        np.testing.assert_allclose(sd, [[np.sqrt(8), np.sqrt(2)],
                                        [np.sqrt(8), np.sqrt(8)]])

    def test_n_one_sample_sd_is_undefined(self):
        mean, sd = summarize_samples(np.array([[[3, 7], [4, 7]]]))
        np.testing.assert_array_equal(mean, [[3, 7], [4, 7]])
        self.assertTrue(np.isnan(sd).all())


class EnsembleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = parse_model((ROOT / "examples" / "birth_death.txt").read_text())

    def test_seed_reproducibility_includes_all_runs(self):
        a = run_ensemble(self.model, 5, 6, .5, seed=45, max_overlay_runs=2)
        b = run_ensemble(self.model, 5, 6, .5, seed=45, max_overlay_runs=2)
        np.testing.assert_array_equal(a.samples, b.samples)
        np.testing.assert_array_equal(a.final_counts, b.final_counts)
        np.testing.assert_array_equal(a.mean, b.mean)
        np.testing.assert_array_equal(a.sd, b.sd)
        self.assertEqual(len(a.trajectories), 2)
        np.testing.assert_array_equal(a.trajectories[1].times, b.trajectories[1].times)

    def test_independent_runs_and_different_master_seeds(self):
        a = run_ensemble(self.model, 20, 6, 1, seed=99)
        b = run_ensemble(self.model, 20, 6, 1, seed=100)
        self.assertFalse(np.array_equal(a.samples[0], a.samples[1]))
        self.assertFalse(np.array_equal(a.samples, b.samples))

    def test_all_initial_counts_and_final_counts(self):
        result = run_ensemble(self.model, 2, 3, .3, seed=7)
        self.assertEqual(result.samples.shape, (3, 7, 1))
        np.testing.assert_array_equal(result.samples[:, 0, 0], [10, 10, 10])
        for i, tr in enumerate(result.trajectories):
            np.testing.assert_array_equal(result.final_counts[i], tr.counts[-1])
        self.assertAlmostEqual(result.grid_times[-1], 1.8)

    def test_n_one_and_no_raw_trajectories(self):
        result = run_ensemble(self.model, 1, 1, .5, seed=1, max_overlay_runs=0)
        self.assertTrue(np.isnan(result.sd).all())
        self.assertEqual(len(result.trajectories), 0)
        np.testing.assert_array_equal(result.mean, result.samples[0])

    def test_generic_multiple_species_model(self):
        model = parse_model((ROOT / "examples" / "sauro_six_reactions.txt").read_text())
        result = run_ensemble(model, 2, 3, .5, seed=42, max_overlay_runs=3)
        self.assertEqual(result.species, ("A", "B", "C", "D", "X"))
        self.assertEqual(result.samples.shape, (3, 5, 5))
        self.assertTrue((result.samples[:, :, -1] == 10).all())
        self.assertTrue((result.samples >= 0).all())

    def test_invalid_ensemble_settings(self):
        for N in (0, -1, 2.4, True):
            with self.subTest(N=N), self.assertRaises(ValueError):
                run_ensemble(self.model, 1, N, .2)
        with self.assertRaises(ValueError):
            run_ensemble(self.model, 1, 2, .2, max_overlay_runs=-1)
        with self.assertRaises(ValueError):
            run_ensemble(self.model, 1, 2, .2, seed=-1)

    def test_progress_callback(self):
        log = []
        run_ensemble(self.model, 1, 3, 1, seed=4, progress=lambda n, N: log.append((n, N)))
        self.assertEqual(log, [(1, 3), (2, 3), (3, 3)])

    def test_gridded_csv_headers_and_missing_sd(self):
        result = run_ensemble(self.model, 1, 1, .3, seed=4)
        with tempfile.TemporaryDirectory() as directory:
            path = save_ensemble_csv(result, Path(directory) / "nested" / "ensemble.csv")
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.reader(file))
        self.assertEqual(rows[0], ["time", "A_mean", "A_sd"])
        self.assertEqual(len(rows), 5)  # Header + 4 grid points (0, .3, .6, .9)
        self.assertEqual(rows[1][2], "")
        self.assertAlmostEqual(float(rows[-1][0]), 0.9)

    def test_plot_mean_band_and_overlay(self):
        # Respect the existing Spyder/IPython plotting backend.
        import matplotlib.pyplot as plt
        result = run_ensemble(self.model, 2, 4, .5, seed=8, max_overlay_runs=2)
        fig, ax = plot_ensemble(result, ("A",), overlay_count=2)
        self.assertEqual(ax.lines[0].get_drawstyle(), "steps-post")
        self.assertEqual(len(ax.lines), 3)  # mean + two overlays
        self.assertGreater(len(ax.collections), 0)  # shaded SD band
        plt.close(fig)
        with self.assertRaises(ValueError):
            plot_ensemble(result, ("B",))
        with self.assertRaises(ValueError):
            plot_ensemble(result, ("A",), overlay_count=3)


if __name__ == "__main__":
    unittest.main()
