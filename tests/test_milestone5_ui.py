"""Lightweight UI wiring smoke tests with a fake Streamlit API.

These catch errors in the page's control-flow wiring in environments that do
not have Streamlit installed. They are NOT real browser integration tests.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import ModuleType
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1] / 'app.py'


class FakeStreamlit(ModuleType):
    def __init__(self, run_mode='One stochastic trajectory', run_simulation=False, run_validation=False):
        super().__init__('streamlit')
        self.session_state = {}
        self.sidebar = self
        self.run_mode = run_mode
        self.run_simulation = run_simulation
        self.run_validation = run_validation
        self.downloads = []
        self.images = []
        self.messages = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def set_page_config(self, **kwargs):
        pass

    def tabs(self, names):
        return [self for _ in names]

    def columns(self, count):
        return [self for _ in range(count)] if isinstance(count, int) else [self for _ in count]

    def expander(self, *args, **kwargs):
        return self

    def form(self, *args, **kwargs):
        return self

    def spinner(self, *args, **kwargs):
        return self

    def selectbox(self, label, options, **kwargs):
        return list(options)[0]

    def radio(self, label, options, **kwargs):
        return self.run_mode

    def checkbox(self, *args, **kwargs):
        return kwargs.get('value', False)

    def text_area(self, *args, **kwargs):
        return self.session_state[kwargs['key']]

    def number_input(self, *args, **kwargs):
        return kwargs.get('value')

    def multiselect(self, label, options, **kwargs):
        return kwargs.get('default', [])

    def slider(self, *args, **kwargs):
        return kwargs.get('value', 0)

    def file_uploader(self, *args, **kwargs):
        return None

    def button(self, label, *args, **kwargs):
        if label == 'Run selected validation':
            return self.run_validation
        return False

    def form_submit_button(self, *args, **kwargs):
        return self.run_simulation

    def download_button(self, label, data, *args, **kwargs):
        self.downloads.append((label, data))
        return False

    def image(self, image, *args, **kwargs):
        self.images.append(image)

    def progress(self, *args, **kwargs):
        return self

    def empty(self):
        pass

    def __getattr__(self, name):
        if name in {'metric', 'divider', 'title', 'subheader', 'caption', 'markdown', 'write',
                    'code', 'info', 'success', 'warning', 'error', 'table'}:
            def record(*args, **kwargs):
                if name in {'error', 'warning'}:
                    self.messages.append((name, args))
            return record
        raise AttributeError(name)


class UIWiringTests(unittest.TestCase):
    def _run(self, fake):
        with patch.dict(sys.modules, {'streamlit': fake}):
            runpy.run_path(str(APP), run_name='__main__')
        return fake

    def test_initial_page_renders(self):
        result = self._run(FakeStreamlit())
        self.assertFalse(result.messages)
        self.assertTrue(any('Antimony' in name for name, _ in result.downloads))

    def test_single_run_downloads_plot_and_csv(self):
        result = self._run(FakeStreamlit(run_simulation=True))
        self.assertFalse(result.messages)
        self.assertTrue(result.images)
        self.assertTrue(any(data.startswith(b'\x89PNG') for data in result.images))
        self.assertTrue(any(name == 'Download firing-time data (CSV)' for name, _ in result.downloads))

    def test_event_model_runs_and_displays_event(self):
        from web_services import get_example
        fake = FakeStreamlit(run_simulation=True)
        fake.session_state['model_text'] = get_example('Timed reset event')
        result = self._run(fake)
        self.assertFalse(result.messages)
        self.assertTrue(any(name == 'Download firing-time data (CSV)' for name, _ in result.downloads))

    def test_ensemble_downloads_summary(self):
        result = self._run(FakeStreamlit(run_mode='An ensemble of trajectories', run_simulation=True))
        self.assertFalse(result.messages)
        self.assertTrue(any(name == 'Download gridded ensemble statistics (CSV)' for name, _ in result.downloads))
        self.assertTrue(result.images)


if __name__ == '__main__':
    unittest.main()
