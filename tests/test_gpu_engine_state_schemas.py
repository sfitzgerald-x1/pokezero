"""Saved engine-state schemas (finite_gameplay_comparison): explicit committed field lists, and the layout from before
Reflect / Light Screen decoding on closed and suspended turns. Pure numpy over empty_state templates; no engine step."""
import ast
import copy
import unittest
from pathlib import Path

import numpy as np

from gpu_engine import finite_gameplay_comparison as g
from gpu_engine import device_recorded_reencoding as r
from gpu_engine.state import BattleState, empty_state

ROOT = Path(__file__).resolve().parents[1]


def packet(fields, **overrides):
    template = empty_state(1)
    out = {name: np.asarray(getattr(template, name)).tolist() for name in fields}
    out.update(overrides)
    return out


def layout(fields):
    template = empty_state(1)
    return {name: dict(shape=list(np.asarray(getattr(template, name)).shape[1:]), dtype=str(np.asarray(getattr(template, name)).dtype))
            for name in fields}


class StateSchemaTests(unittest.TestCase):
    def test_schemas_are_explicit_lists_not_derived_from_the_current_state(self):
        tree = ast.parse((ROOT / 'gpu_engine/finite_gameplay_comparison.py').read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.endswith('_FIELDS') for t in node.targets):
                self.assertNotIn('BattleState', ast.unparse(node.value), ast.unparse(node))
        self.assertEqual(g.STATE_FIELDS, frozenset(BattleState._fields))   # a new leaf must add a schema by hand
        self.assertEqual(g.PRE_SCREEN_FIELDS, g.STATE_FIELDS - set(g.SCREEN_FIELDS))
        self.assertEqual(len(g.PRE_TRANSFORM_FIELDS), 67)
        self.assertEqual(len(set(g.STATE_SCHEMAS)), 4)

    def test_pre_screen_closed_and_suspended_packets_decode_with_inactive_screens(self):
        fields = g.PRE_SCREEN_FIELDS
        for pending in (False, True):
            p = packet(fields, pending_residual=[pending], shed_skin_draws=[[17, 83]], hp=[[[123] * 6] * 2])
            for lay in (layout(fields), dict(r._state_layout())):
                state = g.decode_state(p, lay)
                self.assertIsInstance(state, BattleState)
                self.assertEqual(state.reflect_turns.tolist(), [[0, 0]])
                self.assertEqual(state.light_screen_turns.tolist(), [[0, 0]])
                self.assertEqual(state.pending_residual.tolist(), [pending])
                self.assertEqual(state.shed_skin_draws.tolist(), [[17, 83]])   # the saved operands are kept, not zeroed
                self.assertEqual(state.hp.tolist(), [[[123] * 6] * 2])
        self.assertFalse(g.missing_saved_cure(fields))
        self.assertTrue(g.missing_saved_cure(g.PRE_CURE_FIELDS))

    def test_current_packets_decode_with_their_screen_timers(self):
        p = packet(g.STATE_FIELDS, reflect_turns=[[3, 0]], light_screen_turns=[[0, 5]])
        state = g.decode_state(p, dict(r._state_layout()))
        self.assertEqual(state.reflect_turns.tolist(), [[3, 0]])
        self.assertEqual(state.light_screen_turns.tolist(), [[0, 5]])

    def test_missing_saved_chance_operands_are_distinct_from_missing_screens(self):
        p = packet(g.PRE_CURE_FIELDS, pending_residual=[True])
        with self.assertRaisesRegex(ValueError, 'legacy suspended state lacks saved Shed Skin draws'):
            g.decode_state(p, layout(g.PRE_CURE_FIELDS))
        closed = g.decode_state(packet(g.PRE_CURE_FIELDS), layout(g.PRE_CURE_FIELDS))
        self.assertEqual(closed.shed_skin_draws.tolist(), [[0, 0]])
        self.assertEqual(closed.reflect_turns.tolist(), [[0, 0]])

    def test_malformed_packets_still_refuse(self):
        lay = dict(r._state_layout())
        cases = []
        missing = packet(g.PRE_SCREEN_FIELDS);del missing['hp'];cases.append(missing)
        one_screen = packet(g.PRE_SCREEN_FIELDS | {'reflect_turns'});cases.append(one_screen)
        extra = packet(g.STATE_FIELDS);extra['unknown_leaf'] = [[0]];cases.append(extra)
        for bad in cases:
            with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                g.decode_state(bad, lay)
        shape = packet(g.STATE_FIELDS);shape['reflect_turns'] = [[0, 0, 0]]
        with self.assertRaisesRegex(ValueError, 'reflect_turns'):
            g.decode_state(shape, lay)
        bad_layout = copy.deepcopy(layout(g.PRE_SCREEN_FIELDS))
        bad_layout.update(layout(g.SCREEN_FIELDS));bad_layout['light_screen_turns']['shape'] = [3]
        with self.assertRaisesRegex(ValueError, 'light_screen_turns'):
            g.decode_state(packet(g.PRE_SCREEN_FIELDS), bad_layout)


class OrdinaryPanelRootTests(unittest.TestCase):
    def test_saved_root_without_screen_fields_batches_with_inactive_screens(self):
        from gpu_engine import ordinary_panel
        template = empty_state(1)
        raw = {name: np.asarray(getattr(template, name))[0].tolist() for name in g.PRE_SCREEN_FIELDS}
        state = ordinary_panel._batched(raw)
        self.assertEqual(np.asarray(state.reflect_turns).tolist(), [[0, 0]])
        self.assertEqual(np.asarray(state.light_screen_turns).tolist(), [[0, 0]])
        current = dict(raw, reflect_turns=[2, 0], light_screen_turns=[0, 4])
        state = ordinary_panel._batched(current)
        self.assertEqual(np.asarray(state.reflect_turns).tolist(), [[2, 0]])
        missing = dict(raw);del missing['hp']
        with self.assertRaises(KeyError):ordinary_panel._batched(missing)


class TableGateSnapshotTests(unittest.TestCase):
    def test_a_snapshot_recorded_before_the_screen_leaves_loads_them_as_zeros_and_nothing_else(self):
        import tempfile
        from collections import namedtuple
        import jax
        from gpu_engine import table_gate
        S = namedtuple('S', 'hp reflect_turns light_screen_turns')
        P = namedtuple('P', 'turn side_screens')
        state = S(np.ones((1, 2), np.int32), np.zeros((1, 2), np.int32), np.zeros((1, 2), np.int32))
        public = P(np.ones((1,), np.int32), np.zeros((1, 2, 2), np.int32))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 's.npz'
            np.savez(path, steps=np.zeros(1, np.int32), requested=np.zeros((1, 2), bool), identity=np.frombuffer(b'{}', np.uint8),
                     **{'0/state.hp': np.full((1, 2), 7, np.int32), '0/public.turn': np.full((1,), 3, np.int32)})
            snap, _ = table_gate.load_snapshot(path, state, public)
            self.assertEqual(snap.states[0].hp.tolist(), [[7, 7]])
            self.assertEqual(snap.states[0].reflect_turns.tolist(), [[0, 0]])
            self.assertEqual(snap.publics[0].side_screens.shape, (1, 2, 2))
            np.savez(path, steps=np.zeros(1, np.int32), requested=np.zeros((1, 2), bool), identity=np.frombuffer(b'{}', np.uint8),
                     **{'0/public.turn': np.full((1,), 3, np.int32)})
            with self.assertRaises(KeyError):table_gate.load_snapshot(path, state, public)

    def test_the_gate_digest_skips_only_all_zero_added_leaves(self):
        from collections import namedtuple
        from gpu_engine import table_gate
        Old = namedtuple('Old', 'hp');New = namedtuple('New', 'hp reflect_turns')
        old = Old(np.array([[3, 4]], np.int32))
        self.assertEqual(table_gate._digest(New(old.hp, np.zeros((1, 2), np.int32))), table_gate._digest(old))
        self.assertNotEqual(table_gate._digest(New(old.hp, np.array([[0, 5]], np.int32))), table_gate._digest(old))
        Other = namedtuple('Other', 'hp mist_turns')        # not on the list: hashed even at zero
        self.assertNotEqual(table_gate._digest(Other(old.hp, np.zeros((1, 2), np.int32))), table_gate._digest(old))

    def test_the_fixture_digest_skips_only_all_zero_added_leaves(self):
        from collections import namedtuple
        from gpu_engine import table_gate
        Old = namedtuple('Old', 'hp');New = namedtuple('New', 'hp reflect_turns');Other = namedtuple('Other', 'hp mist_turns')
        snap = lambda state: table_gate.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2), bool), [state], [Old(np.ones(1, np.int32))])
        hp = np.array([[3, 4]], np.int32)
        base = table_gate.snapshot_digest(snap(Old(hp)))
        self.assertEqual(table_gate.snapshot_digest(snap(New(hp, np.zeros((1, 2), np.int32)))), base)
        self.assertNotEqual(table_gate.snapshot_digest(snap(New(hp, np.array([[1, 0]], np.int32)))), base)
        self.assertNotEqual(table_gate.snapshot_digest(snap(Other(hp, np.zeros((1, 2), np.int32)))), base)


if __name__ == '__main__':
    unittest.main()
