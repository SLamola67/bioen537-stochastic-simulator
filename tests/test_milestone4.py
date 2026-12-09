"""Graduate M4 tests: event grammar, exact scheduling, state transitions, SBML API contract.

All these tests run without Tellurium/libSBML. The libSBML adapter test uses a
fake facade to exercise our calls; it is NOT the real SBML validation.
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_parser import ModelSyntaxError, parse_model
from gillespie import simulate, save_trajectory_csv
from ensemble import run_ensemble, sample_on_grid
from antimony_export import export_antimony
from sbml_export import export_sbml, _unique_id
from validate_v5 import theoretical_mean

BIRTH = 'J1: -> A; k\nJ2: A -> ; d\nA=10\nk=2\nd=0.1\n'


class EventParserTests(unittest.TestCase):
    def test_time_and_state_events_parsed(self):
        m = parse_model(BIRTH + 'at time > 20: A=0\nat A > 150: k = 0\n')
        self.assertEqual(len(m.events), 2)
        self.assertEqual(m.events[0].kind, 'time')
        self.assertEqual(m.events[0].threshold, 20)
        self.assertEqual(m.events[0].assignment_target, 'A')
        self.assertEqual(m.events[0].assignment_value, 0)
        self.assertEqual(m.events[1].kind, 'state')
        self.assertEqual(m.events[1].condition_symbol, 'A')
        self.assertEqual(m.events[1].assignment_target, 'k')

    def test_noop_event_accepted(self):
        m = parse_model(BIRTH + 'at time > 5: k = k')
        self.assertIsNone(m.events[0].assignment_value)

    def test_reject_unknown_condition_target(self):
        for expression, text in [
            ('at k > 2: A=0', 'condition'),
            ('at time > 2: Y=2', 'Unknown event assignment target'),
            ('at A > 2: d=k', 'numeric or assign'),
            ('at time > 1: A=2.5', 'nonnegative integers'),
            ('at time > 1: k=1e999', 'finite'),
            ('at time > 1: A=A+1', 'Invalid event'),
        ]:
            with self.subTest(expression=expression), self.assertRaises(ModelSyntaxError) as ex:
                parse_model(BIRTH + expression)
            self.assertIn(text, str(ex.exception))
            self.assertEqual(ex.exception.line, 6)

    def test_reject_malformed_event(self):
        with self.assertRaisesRegex(ModelSyntaxError, 'Line 6'):
            parse_model(BIRTH + 'at time = 2: A=0')


class EventEngineTests(unittest.TestCase):
    def test_reset_at_exact_time_right_continuous_grid(self):
        m = parse_model(BIRTH + 'at time > 2: A=0')
        tr = simulate(m, 5, seed=7)
        self.assertEqual(len(tr.event_firings), 1)
        self.assertEqual(tr.event_firings[0].time, 2)
        self.assertEqual(tr.event_firings[0].new_value, 0)
        self.assertEqual(sample_on_grid(tr, np.array([2.0]))[0,0], 0)
        event_row = np.flatnonzero(tr.times == 2)[-1]
        self.assertEqual(tr.counts[event_row, 0], 0)
        self.assertEqual(len(tr.times), 1 + len(tr.fired_reactions) + len(tr.event_firings))

    def test_fixed_event_fires_when_all_rates_initially_zero(self):
        m = parse_model('-> A; k\nA=0\nk=0\nat time > 2: k=4')
        tr = simulate(m, 4, seed=31)
        self.assertEqual(tr.event_firings[0].time, 2)
        self.assertEqual(tr.event_firings[0].target, 'k')
        self.assertGreater(len(tr.fired_reactions), 0)
        self.assertEqual(m.rate_constants['k'], 0)  # No mutation of source.

    def test_state_event_once_initial_threshold(self):
        m = parse_model('-> A; k\nA=3\nk=2\nat A > 2: k=0')
        tr = simulate(m, 10, seed=11)
        self.assertEqual(len(tr.event_firings), 1)
        self.assertEqual(tr.event_firings[0].time, 0)
        self.assertEqual(len(tr.fired_reactions), 0)
        np.testing.assert_array_equal(sample_on_grid(tr, np.array([0,1,10])), [[3],[3],[3]])

    def test_state_event_first_crossing_and_no_repeat(self):
        m = parse_model('-> A; k\nA=0\nk=5\nat A > 2: k=k')
        tr = simulate(m, 5, seed=10)
        self.assertEqual(len(tr.event_firings), 1)
        self.assertEqual(tr.event_firings[0].previous_value, 5)
        self.assertEqual(tr.event_firings[0].new_value, 5)
        self.assertGreaterEqual(tr.counts[-1,0], 3)

    def test_species_event_can_trigger_second_state_event(self):
        # Initial threshold is false. At t=1 A changes to 5, triggers B rate off.
        m = parse_model('-> A; k\nA=0\nk=2\nat time > 1: A=5\nat A > 4: k=0')
        tr = simulate(m, 3, seed=5)
        self.assertEqual(len(tr.event_firings), 2)
        self.assertEqual([e.time for e in tr.event_firings], [1,1])
        self.assertEqual(tr.counts[-1,0], 5)

    def test_null_event_does_not_change_counts(self):
        m = parse_model(BIRTH + 'at time > 1: k=k')
        tr = simulate(m, 3, seed=4)
        self.assertEqual(tr.event_firings[0].previous_value, tr.event_firings[0].new_value)
        self.assertEqual(tr.event_firings[0].time, 1)

    def test_repeat_simulation_reproducible(self):
        m = parse_model(BIRTH + 'at time > 2: A=0\nat A > 18: d=0.3')
        a, b = simulate(m, 8, seed=12), simulate(m, 8, seed=12)
        np.testing.assert_array_equal(a.times, b.times)
        np.testing.assert_array_equal(a.counts, b.counts)
        self.assertEqual(a.event_firings, b.event_firings)
        self.assertEqual(m.rate_constants['d'], 0.1)
        self.assertEqual(m.initial_counts[0], 10)

    def test_event_model_ensemble_independent_repeatable(self):
        m = parse_model(BIRTH + 'at time > 2: A=0')
        a = run_ensemble(m, 4, 5, .5, seed=33, max_overlay_runs=2)
        b = run_ensemble(m, 4, 5, .5, seed=33, max_overlay_runs=2)
        np.testing.assert_array_equal(a.samples, b.samples)
        self.assertTrue(np.all(a.samples[:,4,0] == 0))

    def test_csv_retains_event_rows(self):
        m = parse_model(BIRTH + 'at time > 1: A=0')
        tr = simulate(m, 2, seed=10)
        with tempfile.TemporaryDirectory() as folder:
            target = save_trajectory_csv(tr, Path(folder)/'trajectory.csv')
            self.assertEqual(len(target.read_text().splitlines()), 2 + len(tr.fired_reactions) + len(tr.event_firings))

    def test_v5_mean_restarted_ode_small_ensemble(self):
        m = parse_model((ROOT / 'examples' / 'v5_reset_birth_death.txt').read_text())
        e = run_ensemble(m, 40, 120, 1, seed=1234, max_overlay_runs=0)
        ix = np.flatnonzero(e.grid_times == 20)[0]
        self.assertTrue(np.all(e.samples[:, ix, 0] == 0))
        exact = theoretical_mean(e.grid_times)
        # Broad tolerance: Monte Carlo sampling, not an exact equality test.
        self.assertLess(np.sqrt(np.mean((e.mean[ix:, 0] - exact[ix:])**2)), 1.5)


class AntimonyEventExportTests(unittest.TestCase):
    def test_one_shot_event_is_exported_not_discarded(self):
        m = parse_model(BIRTH + 'at time > 20: A=0\nat A > 15: k=k')
        text = export_antimony(m)
        self.assertIn('BIOEN537_E1_fired = 0;', text)
        self.assertIn('time >= 20', text)
        self.assertIn('A > 15', text)
        self.assertIn('A = 0, BIOEN537_E1_fired = 1;', text)
        self.assertIn('k = k, BIOEN537_E2_fired = 1;', text)


class FakeNode:
    def __init__(self):
        self.values = {}
        self.children = {}

    def __getattr__(self, key):
        if key == 'setFast':
            # Strict fake: L3V2 removed Reaction.fast. This reproduces the
            # real libSBML 5.21.2 rejection instead of pretending it works.
            raise AssertionError('SBML L3V2 must not call Reaction.setFast')
        if key.startswith('set'):
            def setter(*args):
                self.values[key[3:]] = args[0]
                return 0
            return setter
        if key.startswith('create'):
            def factory(*args):
                node = FakeNode()
                self.children.setdefault(key[6:], []).append(node)
                return node
            return factory
        raise AttributeError(key)

    def addChild(self, node):
        self.children.setdefault('ASTChild', []).append(node)
        return 0


class FakeDocument(FakeNode):
    def __init__(self, level, version):
        super().__init__()
        self.level = level
        self.version = version

    def checkConsistency(self):
        return 0

    def getNumErrors(self):
        return 0


class FakeLibSBML:
    LIBSBML_OPERATION_SUCCESS=0
    LIBSBML_SEV_ERROR=2
    LIBSBML_SEV_FATAL=3
    AST_NAME_TIME=8
    AST_NAME=1
    AST_RELATIONAL_GEQ=42
    AST_RELATIONAL_GT=43
    AST_RELATIONAL_EQ=44
    AST_LOGICAL_AND=45
    last_document = None

    def SBMLDocument(self, level, version):
        self.last_document = FakeDocument(level, version)
        return self.last_document

    def ASTNode(self, kind):
        node = FakeNode()
        node.values['Kind'] = kind
        return node

    def parseL3Formula(self, value):
        node = FakeNode()
        node.values['Formula'] = value
        return node

    def writeSBMLToString(self, document):
        return '<sbml level="3" version="2" />'  # Only checks adapter calls.


class SBMLAdapterTests(unittest.TestCase):
    def test_unique_ids(self):
        used = {'BIOEN537_cell'}
        self.assertEqual(_unique_id('BIOEN537_cell', used), 'BIOEN537_cell_2')

    def test_direct_libsbml_contract_including_events(self):
        fake = FakeLibSBML()
        model = parse_model(BIRTH + 'at time > 20: A=0\nat A > 150: k=0')
        with patch('sbml_export._load_libsbml', return_value=fake):
            xml = export_sbml(model)
        self.assertIn('level="3"', xml)
        doc = fake.last_document
        self.assertEqual((doc.level, doc.version), (3,2))
        sbml_model = doc.children['Model'][0]
        species = sbml_model.children['Species']
        self.assertEqual([x.values['InitialAmount'] for x in species], [10.0])
        self.assertTrue(all(x.values['HasOnlySubstanceUnits'] for x in species))
        parameters = sbml_model.children['Parameter']
        rate_parameter = next(p for p in parameters if p.values['Id'] == 'k')
        self.assertFalse(rate_parameter.values['Constant'])
        reactions = sbml_model.children['Reaction']
        self.assertEqual(len(reactions), 2)
        self.assertEqual(reactions[1].children['KineticLaw'][0].values['Math'].values['Formula'], 'd*A')
        events = sbml_model.children['Event']
        self.assertEqual(len(events), 2)
        self.assertEqual(len(events[0].children['EventAssignment']), 2)  # reset + flag
        self.assertFalse(events[0].children['Trigger'][0].values['InitialValue'])

    def test_l3v2_reaction_does_not_set_removed_fast_attribute(self):
        fake = FakeLibSBML()
        model = parse_model(BIRTH)
        with patch('sbml_export._load_libsbml', return_value=fake):
            export_sbml(model)
        reactions = fake.last_document.children['Model'][0].children['Reaction']
        self.assertEqual(len(reactions), 2)
        self.assertTrue(all(r.values['Reversible'] is False for r in reactions))
        self.assertTrue(all('Fast' not in r.values for r in reactions))

    def test_boundary_and_bimolecular_fields_are_set(self):
        fake = FakeLibSBML()
        model = parse_model((ROOT/'examples'/'sauro_six_reactions.txt').read_text())
        with patch('sbml_export._load_libsbml', return_value=fake):
            export_sbml(model)
        md = fake.last_document.children['Model'][0]
        self.assertEqual(len(md.children['Reaction']), 6)
        sp = md.children['Species'][-1]
        self.assertEqual(sp.values['Id'], 'X')
        self.assertTrue(sp.values['BoundaryCondition'])
        law = md.children['Reaction'][2].children['KineticLaw'][0]
        self.assertEqual(law.values['Math'].values['Formula'], 'k3*A*(A-1)/2')


if __name__=='__main__':
    unittest.main()
