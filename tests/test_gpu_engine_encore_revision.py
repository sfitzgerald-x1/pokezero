"""Encore's count in the protocol worlds follows the world's simulator revision.

At f76228a1 Gen 3 Encore's onStart adds one turn when the target has no move queued (data/moves.ts encore.condition.onStart,
inherited by data/mods/gen4 and gen3); at 24c80eef data/mods/gen4/moves.ts:405-416 overrides onStart without it, so the count
is the roll D = random(3, 7) alone (data/mods/gen3/moves.ts:256-258). Expected values are Showdown's measured counts at each
revision (tests/fixtures/phase_d_held_volatiles/encore_showdown_*.json), not this code's rule.
"""
import ast
import json
from pathlib import Path
import unittest

import jax.numpy as j

from gpu_engine import phase_d_protocol_world as protocol
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from gpu_engine.state import empty_state
from pokezero.belief import SimulatorRevisionError
from pokezero.live_protocol_actor import CHAMPION_SHOWDOWN_REVISION

APRIL, DECEMBER = CHAMPION_SHOWDOWN_REVISION, ENGINE_MECHANICS_REVISION
ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / 'fixtures'
ENCORE = {APRIL: json.loads((FIXTURES / 'phase_d_held_volatiles' / 'encore_showdown_f76228a1.json').read_text()),
          DECEMBER: json.loads((FIXTURES / 'phase_d_held_volatiles' / 'encore_showdown_24c80eef.json').read_text())}
TOLERANCE = 0.10   # pre-stated: each value of a uniform support within 10% of its expected count


class EncoreRevisionTests(unittest.TestCase):
    def assert_uniform(self, counts, support):
        self.assertEqual(sorted(counts), sorted(support))
        expected = sum(counts.values()) / len(support)
        for value, n in counts.items():self.assertLessEqual(abs(n - expected), TOLERANCE * expected, (value, n, expected))

    def test_the_support_is_showdowns_measured_one_at_each_revision(self):
        """For b = 0 and 1 at each revision: the start duration (k = 0) and the remaining count after every k the battles reached
        land exactly on encore_support(k, b, simulator_revision=revision), with flat frequencies."""
        cells = {}
        for revision in (APRIL, DECEMBER):
            cells[revision] = 0
            for b in (0, 1):
                with self.subTest(revision=revision[:8], b=b):
                    table = ENCORE[revision][f'b{b}']
                    self.assertEqual(table['target_moved_first'], 4000 * b)
                    support = lambda k: protocol.encore_support(k, b, simulator_revision=revision)
                    self.assert_uniform({int(v): n for v, n in table['residuals_held'].items()}, support(0))
                    for k, counts in table['remaining_after_k_residuals'].items():
                        self.assert_uniform({int(v): n for v, n in counts.items()}, support(int(k)));cells[revision] += 1
                    self.assertEqual(support(len(table['remaining_after_k_residuals']) + 1), ())
        self.assertEqual(cells, {APRIL: 11, DECEMBER: 10})

    def test_at_december_whether_the_target_had_acted_changes_nothing(self):
        for k in range(8):
            with self.subTest(k=k):
                self.assertEqual(protocol.encore_support(k, 1, simulator_revision=DECEMBER),
                                 protocol.encore_support(k, 0, simulator_revision=DECEMBER))
                self.assertEqual(protocol.encore_support(k, 0, simulator_revision=APRIL),
                                 protocol.encore_support(k, 0, simulator_revision=DECEMBER))
        self.assertEqual(protocol.encore_support(1, 1, simulator_revision=APRIL), (3, 4, 5, 6))
        self.assertEqual(protocol.encore_support(1, 1, simulator_revision=DECEMBER), (2, 3, 4, 5))

    def test_a_missing_or_unregistered_revision_refuses_by_name(self):
        for revision in (None, '0' * 40, DECEMBER.upper()):
            with self.subTest(revision=revision):
                with self.assertRaises(SimulatorRevisionError) as caught:
                    protocol.encore_support(1, 0, simulator_revision=revision)
                self.assertIs(type(caught.exception), SimulatorRevisionError)

    def world(self):
        s = empty_state(1)._replace(active=j.asarray([[0, 2]], j.int32))
        return s._replace(moves=s.moves.at[0, 1, 2].set(j.asarray([11, 12, 13, 0], j.int32)), pp=s.pp.at[0, 1, 2].set(j.asarray([5, 5, 5, 0], j.int32)),
                          last_action_kind=s.last_action_kind.at[0, 1].set(2), last_action_index=s.last_action_index.at[0, 1].set(1),
                          last_move=s.last_move.at[0, 1, 2].set(12), encore_move=s.encore_move.at[0, 1, 2].set(12),
                          encore_counter=s.encore_counter.at[0, 1, 2].set(1))

    def test_the_world_draw_follows_the_worlds_revision(self):
        """An Encore started after the target acted (b = 1), one residual since: the drawn count covers Showdown's measured
        remaining counts at each revision ({3..6} at f76228a1, {2..5} at 24c80eef), flat."""
        s = self.world();encored = protocol._mapped_encores(s)
        for revision in (APRIL, DECEMBER):
            with self.subTest(revision=revision[:8]):
                counts = {}
                for seed in range(4000):
                    out = protocol._write_encores(s, encored, (None, (1, 1)), seed, replacement=False, owner=0, simulator_revision=revision)
                    n = int(out.encore_counter[0, 1, 2]);counts[n] = counts.get(n, 0) + 1
                self.assert_uniform(counts, [int(v) for v in ENCORE[revision]['b1']['remaining_after_k_residuals']['1']])
        with self.assertRaises(SimulatorRevisionError):
            protocol._write_encores(s, encored, (None, (1, 1)), 3, replacement=False, owner=0, simulator_revision=None)
        # No encored active: no count is drawn, so no revision is read.
        self.assertIs(protocol._write_encores(s, (), (None, None), 3, replacement=False, owner=0, simulator_revision=None), s)

    def test_the_protocol_world_draws_at_its_belief_engines_revision(self):
        tree = ast.parse((ROOT / 'gpu_engine/phase_d_protocol_world.py').read_text())
        # materialize_protocol's mapping is map_protocol_world (materialize_protocol calls it and wraps its refusal).
        scope = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'map_protocol_world')
        calls = [n for n in ast.walk(scope) if isinstance(n, ast.Call) and ast.unparse(n.func) == '_write_encores']
        self.assertEqual(len(calls), 1)
        self.assertEqual({k.arg: ast.unparse(k.value) for k in calls[0].keywords}['simulator_revision'],
                         'state.belief_engine.simulator_revision')


if __name__ == '__main__':
    unittest.main()
