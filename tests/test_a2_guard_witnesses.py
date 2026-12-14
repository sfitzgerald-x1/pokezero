"""Shape of the guard_d_only witness scenarios converted from the source-guard fixtures (stdlib only)."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / 'gpu_engine' / 'a2_witnesses' / 'guard'
EDIT_KEYS = {'side', 'physical', 'active', 'hp', 'status', 'status_counter', 'stats', 'pp', 'volatiles'}


class A2GuardWitnessTest(unittest.TestCase):
    def test_guard_scenarios_carry_branch_step_and_edits(self):
        paths = sorted(GUARD.glob('*.json'))
        if not paths:
            self.skipTest('no converted guard scenarios yet')
        for path in paths:
            with self.subTest(path=path.name):
                scenario = json.loads(path.read_text())
                self.assertEqual(scenario['schema'], 'pokezero.effect_probe.scenario.v1')
                guard = scenario['a2_guard']
                self.assertEqual(set(guard), {'branch', 'context', 'firing_step', 'side', 'physical', 'move'})
                self.assertTrue(isinstance(guard['context'], str) and guard['context'])
                # two-context branches carry the suffix; a single-context template keeps its own name (TRACE_PRESSURE)
                suffix = {'pressure': '_PRESSURE', 'plain': '_PLAIN'}.get(guard['context'])
                if suffix:
                    self.assertTrue(path.stem.endswith(suffix), 'the file suffix must agree with the context')
                self.assertTrue(isinstance(guard['firing_step'], int) and 1 <= guard['firing_step'] <= len(scenario['script']))
                self.assertTrue(guard['side'] is None or guard['side'] in (0, 1))
                self.assertTrue(guard['physical'] is None or 0 <= guard['physical'] <= 5)
                self.assertTrue(guard['move'] is None or isinstance(guard['move'], str))
                self.assertFalse((ROOT / 'gpu_engine' / 'a2_witnesses' / path.name).exists(), 'name collides with a2_witnesses/')
                for team in scenario['teams']:
                    self.assertEqual(len(team), 6)
                    self.assertEqual(len({m['species'] for m in team}), 6, 'species repeat on one side')
                for step, edits in scenario.get('before', {}).items():
                    self.assertTrue(0 <= int(step) < len(scenario['script']))
                    for edit in edits:
                        self.assertTrue(set(edit) <= EDIT_KEYS)
                self.assertEqual(scenario['guard_source']['template'], path.stem)


if __name__ == '__main__':
    unittest.main()
