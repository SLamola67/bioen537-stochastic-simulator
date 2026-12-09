"""Web feature regression tests (no Streamlit runtime required)."""
from __future__ import annotations

import csv
import io
import math
import unittest

import numpy as np

from ensemble import run_ensemble
from gillespie import simulate
from model_parser import ModelSyntaxError
from web_services import (
    EXAMPLE_FILES, MAX_MODEL_CHARS, check_ensemble_size, ensemble_csv, ensemble_plot_png,
    get_example, model_summary, single_plot_png, trajectory_csv, validate_text,
)
from web_validation import run_v1, run_v3, run_v4, run_v5


class WebServicesTests(unittest.TestCase):
    def test_every_example_parses(self):
        for label in EXAMPLE_FILES:
            with self.subTest(label=label):
                model = validate_text(get_example(label))
                self.assertTrue(model.species)
                self.assertGreater(len(model.reactions), 0)

    def test_bad_model_reports_helpful_error(self):
        with self.assertRaises(ModelSyntaxError) as result:
            validate_text('J1: A -> B; k\nA = 4\nB = 0')
        self.assertIn('Missing value', str(result.exception))
        self.assertIn('Line ', str(result.exception))

    def test_large_empty_input_guard(self):
        with self.assertRaises(ValueError):
            validate_text(' ' * MAX_MODEL_CHARS)
        with self.assertRaises(ValueError):
            validate_text('A' * (MAX_MODEL_CHARS + 1))

    def test_model_summary_counts_events(self):
        model = validate_text(get_example('Timed reset event'))
        summary = model_summary(model)
        self.assertEqual(summary['events'], 1)
        self.assertEqual(summary['reactions'], 2)

    def test_size_guard(self):
        model = validate_text(get_example('Three-reaction pathway'))
        self.assertEqual(check_ensemble_size(model, 2.0, 0.5, 100), 5)
        with self.assertRaises(ValueError):
            check_ensemble_size(model, 2000., 0.01, 10000)
        with self.assertRaises(ValueError):
            check_ensemble_size(model, 2.0, 0.5, 10001)

    def test_single_csv_initial_and_firings(self):
        model = validate_text(get_example('Birth–death (single species)'))
        traj = simulate(model, end_time=10, seed=42)
        rows = list(csv.reader(io.StringIO(trajectory_csv(traj).decode('utf-8'))))
        self.assertEqual(rows[0], ['time', 'A'])
        self.assertEqual(len(rows) - 1, len(traj.times))
        self.assertEqual(rows[1], ['0', '10'])

    def test_single_csv_preserves_event_row(self):
        model = validate_text(get_example('Timed reset event'))
        traj = simulate(model, end_time=21, seed=42)
        rows = list(csv.DictReader(io.StringIO(trajectory_csv(traj).decode('utf-8'))))
        reset_rows = [r for r in rows if float(r['time']) == 20 and int(r['A']) == 0]
        self.assertGreaterEqual(len(reset_rows), 1)
        self.assertTrue(traj.event_firings)
        self.assertEqual(traj.event_firings[0].previous_value,
                         traj.event_firings[0].previous_value)  # field contract used by app

    def test_ensemble_csv_mean_sd_columns_and_noninteger_endpoint(self):
        model = validate_text(get_example('Three-reaction pathway'))
        result = run_ensemble(model, 1.1, 3, 0.5, seed=2, max_overlay_runs=1)
        rows = list(csv.DictReader(io.StringIO(ensemble_csv(result).decode('utf-8'))))
        self.assertEqual(list(rows[0]), ['time','A_mean','A_sd','B_mean','B_sd'])
        self.assertEqual(float(rows[-1]['time']), 1.)
        self.assertEqual(len(result.final_counts), 3)

    def test_one_run_sd_unavailable_not_zero(self):
        model = validate_text(get_example('Birth–death (single species)'))
        result = run_ensemble(model, 1., 1, .5, seed=2, max_overlay_runs=0)
        rows = list(csv.DictReader(io.StringIO(ensemble_csv(result).decode('utf-8'))))
        self.assertEqual(rows[0]['A_sd'], '')

    def test_figures_png_from_actual_engine(self):
        model = validate_text(get_example('Three-reaction pathway'))
        traj = simulate(model, 2., seed=2)
        self.assertTrue(single_plot_png(traj, ('A',)).startswith(b'\x89PNG\r\n\x1a\n'))
        ensemble = run_ensemble(model, 2., 4, 0.5, seed=3, max_overlay_runs=2)
        self.assertTrue(ensemble_plot_png(ensemble, ('A', 'B'), 2).startswith(b'\x89PNG\r\n\x1a\n'))


class WebValidationTests(unittest.TestCase):
    def test_v1_small_preview(self):
        result = run_v1(n_runs=30, seed=11)
        self.assertIn('Variance / mean', result.metrics)
        self.assertTrue(result.plot.startswith(b'\x89PNG'))
        self.assertEqual(len(list(csv.reader(io.StringIO(result.csv_data.decode())))), 31)

    def test_v3_exact_seed(self):
        result = run_v3(seed=78)
        self.assertEqual(result.metrics['Same-seed equality'], 'EXACT')
        self.assertEqual(result.metrics['Different-seed trajectories'], 'DIFFERENT')

    def test_v4_preview(self):
        result = run_v4(n_runs=20, seed=90)
        self.assertIn('Final mean (null events)', result.metrics)
        self.assertIn('baseline_sd', result.csv_data.decode())

    def test_v5_preview_exact_reset(self):
        result = run_v5(n_runs=25, seed=91)
        self.assertEqual(result.metrics['All trajectories A(20)=0'], 'YES')
        self.assertTrue(result.plot.startswith(b'\x89PNG'))


if __name__ == '__main__':
    unittest.main()
