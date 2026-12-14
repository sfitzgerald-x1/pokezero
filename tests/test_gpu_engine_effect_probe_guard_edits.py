"""Guard-witness state edits in the effect probe (D-only mode).

A scenario's "before" applies the same state edit to the simulator battle and the engine state at a decision boundary,
and the two states are compared exactly right after it. These tests check that malformed edits are refused when the
scenario loads, that matching edits keep both engines exact, and that an edit applied to one side only, or written
wrongly on the engine side, refuses the case. The end-to-end tests need node, JAX, a team pool and the simulator
checkout, so they run on a pod (nightly); the load-time checks are pure.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from _showdown_root import requires_showdown, showdown_root
from gpu_engine import effect_probe as probe

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')
HAS_JAX = bool(importlib.util.find_spec('jax'))
POOL = os.environ.get('POKEZERO_GPU_TEAM_POOL')
BASE = ROOT / 'gpu_engine/effect_probes/thunderbolt.json'
# Raichu (side 0) and Blissey (side 1) lead; the edits land at the boundary before the second row.
EDITS = {'1': [{'side': 1, 'physical': 0, 'hp': 200},
               {'side': 0, 'physical': 0, 'stats': {'spe': 300}, 'pp': {'thunderbolt': 3}},
               {'side': 0, 'physical': 0, 'status': 'tox', 'status_counter': 1},
               {'side': 1, 'active': True, 'volatiles': {'confusion': 3}}]}


def scenario_with(before):
    data = json.loads(BASE.read_text())
    data['before'] = before
    return data


def load(data):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'scenario.json'
        path.write_text(json.dumps(data))
        return probe.load_scenario(path)


class GuardEditLoadTests(unittest.TestCase):
    def test_well_formed_edits_load(self):
        self.assertEqual(load(scenario_with(EDITS))['before'], EDITS)

    def test_malformed_edits_are_refused(self):
        bad = {
            'faint written directly': {'1': [{'side': 1, 'physical': 0, 'hp': 0}]},
            'sleep without its counter': {'1': [{'side': 1, 'physical': 0, 'status': 'slp'}]},
            'counter without sleep or toxic': {'1': [{'side': 1, 'physical': 0, 'status': 'par', 'status_counter': 2}]},
            'unknown status': {'1': [{'side': 1, 'physical': 0, 'status': 'burned'}]},
            'move the member lacks': {'1': [{'side': 0, 'physical': 0, 'pp': {'hydropump': 1}}]},
            'unknown stat': {'1': [{'side': 0, 'physical': 0, 'stats': {'hp': 300}}]},
            'unknown key': {'1': [{'side': 0, 'physical': 0, 'hp': 10, 'boosts': {'atk': 1}}]},
            'no edit at all': {'1': [{'side': 0, 'physical': 0}]},
            'bad member': {'1': [{'side': 2, 'physical': 0, 'hp': 10}]},
            'row outside the script': {'9': [{'side': 0, 'physical': 0, 'hp': 10}]},
            'empty edit list': {'1': []},
            'member named twice': {'1': [{'side': 0, 'physical': 0, 'active': True, 'hp': 10}]},
            'active not true': {'1': [{'side': 0, 'active': 1, 'hp': 10}]},
            'unknown volatile': {'1': [{'side': 0, 'active': True, 'volatiles': {'leechseed': True}}]},
            'confusion without turns': {'1': [{'side': 0, 'active': True, 'volatiles': {'confusion': 0}}]},
        }
        for name, before in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                load(scenario_with(before))


class GuardBranchCheckTests(unittest.TestCase):
    """The firing and consequence judgement from the simulator's own record (pure)."""

    @staticmethod
    def snap(pp, active=0, mask=(True, True, True, True), fainted=False):
        mon = dict(moves=['bodyslam', 'tackle', 'scratch', 'headbutt'], pp=list(pp), fainted=fainted)
        other = dict(moves=['tackle'], pp=[56], fainted=False)
        side0 = dict(active=active, mask=list(mask) + [False] * 5, mons=[mon] + [other] * 5)
        side1 = dict(active=0, mask=[True] * 9, mons=[other] * 6)
        return dict(sides=[side0, side1], log_tail=[])

    def record(self, lines, pp_after, engine_pp=None, fainted=True):
        engine = engine_pp if engine_pp is not None else pp_after
        return dict(sim_log=[(1, l) for l in lines],
                    snapshots={0: self.snap([24, 56, 56, 24]), 1: self.snap(pp_after, mask=(False,) * 4, fainted=fainted)},
                    engine_pp={1: [[engine] + [[56, 0, 0, 0]] * 5, [[56, 0, 0, 0]] * 6]})

    def scenario(self, step=1):
        return dict(a2_guard=dict(branch='PRESSURE_FOE_HOLDER', context='-', firing_step=step, side=0, physical=0, move=None),
                    guard_source=dict(require=['^\\|move\\|p1a: Ours\\|Body Slam\\|', '^\\|faint\\|p1a: Ours']))

    LINES = ['|move|p1a: Ours|Body Slam|p2a: Foe', '|faint|p1a: Ours']

    def test_fired_at_the_firing_step_with_a_matching_consequence(self):
        check = probe.guard_branch_check(self.scenario(), self.record(self.LINES, [22, 56, 56, 24]))
        self.assertEqual(check['problems'], [])
        self.assertEqual(check['observed_step'], 1)
        self.assertEqual([s['delta'] for s in check['consequence']['slots']], [-2, 0, 0, 0])   # a payment and three non-deductions

    def test_a_missing_line_is_not_fired(self):
        check = probe.guard_branch_check(self.scenario(), self.record(self.LINES[:1], [22, 56, 56, 24]))
        self.assertEqual(check['problems'][0]['kind'], 'NOT_FIRED')

    def test_firing_at_another_step_refuses(self):
        check = probe.guard_branch_check(self.scenario(step=2), self.record(self.LINES, [22, 56, 56, 24]))
        self.assertIn('FIRED_ELSEWHERE', [p['kind'] for p in check['problems']])

    def test_an_engine_pp_that_differs_from_the_simulator_refuses(self):
        check = probe.guard_branch_check(self.scenario(), self.record(self.LINES, [22, 56, 56, 24], engine_pp=[23, 56, 56, 24]))
        self.assertEqual(check['problems'], [dict(kind='CONSEQUENCE_MISMATCH', slot=0, move='bodyslam', simulator=22, engine=23)])


@requires_showdown()
@unittest.skipUnless(NODE and HAS_JAX and POOL, 'requires node, JAX and POKEZERO_GPU_TEAM_POOL')
class GuardEditRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata, _ = probe.load_pool(POOL, None)
        cls.scenario = load(scenario_with(EDITS))
        cls.sd = probe.Showdown(NODE, showdown_root())
        cls.engine = probe.Engine(cls.metadata, len(probe.enumerate_cases(cls.scenario)))

    @classmethod
    def tearDownClass(cls):
        cls.sd.close()

    def run_probe(self, **kwargs):
        return probe.run_scenario(copy.deepcopy(self.scenario), self.engine, self.sd, self.metadata, **kwargs)

    def test_matching_edits_keep_both_engines_exact(self):
        result = self.run_probe()
        self.assertEqual(result['mode'], probe.GUARD_MODE)
        self.assertTrue(result['expectation_met'], result['status_counts'])
        for record in result['results']:
            self.assertEqual([e['diffs'] for e in record['guard_edits']], [[]])

    def test_an_edit_on_one_side_only_refuses(self):
        for side in ('engine', 'showdown'):
            with self.subTest(applied_to=side):
                result = self.run_probe(guard_apply=(side,))
                self.assertEqual(result['status_counts'], {'GUARD_EDIT_MISMATCH': result['cases']})
                self.assertFalse(result['expectation_met'])

    def test_an_edit_that_leaves_the_engine_different_refuses(self):
        def wrong(state, edits, lanes, vocab):
            # a mapping bug: the engine writes one more HP than the simulator
            state = probe.apply_engine_edits(state, edits, lanes, vocab)
            return state._replace(hp=state.hp.at[:, 1, 0].add(1))
        result = self.run_probe(engine_edit=wrong)
        self.assertEqual(result['status_counts'], {'GUARD_EDIT_MISMATCH': result['cases']})
        fields = {d['field'] for r in result['results'] for d in r['guard_edits'][0]['diffs']}
        self.assertIn('1:0:hp', fields)


if __name__ == '__main__':
    unittest.main()
