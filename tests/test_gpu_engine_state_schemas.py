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


class TableGateScreenRegistryTests(unittest.TestCase):
    """This branch's added-leaf registry in gpu_engine/table_gate.py (the mechanism is the engine sprint's; its own tests
    are tests/test_table_gate_added_leaves.py): the three screen leaves on real engine trees (BattleState, Trackers)."""

    @staticmethod
    def state(**over):
        base = {f: np.zeros((1, 2), np.int32) for f in BattleState._fields}
        base.update(over)
        return BattleState(**base)

    @staticmethod
    def carry(**over):
        from gpu_engine.engine_device_trackers import Trackers
        base = {f: np.zeros((1, 2), np.int32) for f in Trackers._fields}
        base.update(side_screens=np.zeros((1, 2, 2), np.int32))
        base.update(over)
        return Trackers(**base)

    def snap(self, state=None, carry=None):
        from gpu_engine import table_gate as g
        return g.Snapshot(np.zeros(1, np.int32), np.zeros((1, 1, 2), bool), [state or self.state()], [carry or self.carry()])

    def test_the_registry_spelled_out(self):
        from types import MappingProxyType
        from gpu_engine import table_gate as g
        self.assertIs(type(g.ADDED_LEAVES), MappingProxyType)
        self.assertEqual({k: (v.path, v.shape_suffix, v.dtype, v.fill) for k, v in g.ADDED_LEAVES.items()},
                         {'state.reflect_turns': ('state.reflect_turns', (2,), 'int32', 0),
                          'state.light_screen_turns': ('state.light_screen_turns', (2,), 'int32', 0),
                          'public.side_screens': ('public.side_screens', (2, 2), 'int32', 0)})
        self.assertEqual(g.LEGACY_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v1')
        self.assertEqual(g.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v3')
        self.assertEqual({k: v.omitted_leaves for k, v in g.SNAPSHOT_SCHEMAS.items()},
                         {'pokezero.table_gate.snapshot.v1': ('public.side_screens', 'state.light_screen_turns',
                                                              'state.reflect_turns'),
                          'pokezero.table_gate.snapshot.v3': ()})
        self.assertEqual({k: v.schema_name for k, v in g.TRUSTED_HISTORICAL_FIXTURES.items()},
                         {'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9': 'pokezero.table_gate.snapshot.v1'})

    def test_inactive_screens_keep_the_legacy_digests(self):
        from gpu_engine import table_gate as g
        from gpu_engine.table_gate_world import discrete_snapshot_digest
        old = self.state(reflect_turns=None, light_screen_turns=None)
        self.assertEqual(g._digest(self.state()), g._digest(old))
        snap_old = g.Snapshot(np.zeros(1, np.int32), np.zeros((1, 1, 2), bool), [old], [self.carry(side_screens=None)])
        self.assertEqual(g.snapshot_digest(self.snap()), g.snapshot_digest(snap_old))
        self.assertEqual(discrete_snapshot_digest(self.snap()), discrete_snapshot_digest(snap_old))

    def test_swapped_reflect_and_light_screen_and_a_changed_carry_digest_differently(self):
        from gpu_engine import table_gate as g
        from gpu_engine.table_gate_world import discrete_snapshot_digest
        live, zero = np.array([[4, 0]], np.int32), np.zeros((1, 2), np.int32)
        a, b = self.state(reflect_turns=live, light_screen_turns=zero), self.state(reflect_turns=zero, light_screen_turns=live)
        self.assertNotEqual(g._digest(a), g._digest(b))
        for digest in (g.snapshot_digest, discrete_snapshot_digest):
            self.assertNotEqual(digest(self.snap(a)), digest(self.snap(b)))
            carries = {digest(self.snap(carry=self.carry(side_screens=s))) for s in (
                np.zeros((1, 2, 2), np.int32), np.array([[[0, 3], [0, 0]]], np.int32), np.array([[[3, 0], [0, 0]]], np.int32))}
            self.assertEqual(len(carries), 3)

    def _write(self, path, snap, identity, drop=()):
        import json
        from gpu_engine import table_gate as g
        arrays = dict(steps=snap.steps, requested=snap.requested, identity=np.frombuffer(json.dumps(identity).encode(), np.uint8))
        for k, (s, c) in enumerate(zip(snap.states, snap.publics)):
            for prefix, tree in (('state', s), ('public', c)):
                for key, leaf in g._flat(tree).items():
                    if prefix + key not in drop:arrays[f'{k}/{prefix}{key}'] = np.asarray(leaf)
        np.savez(path, **arrays)

    def test_layouts_load_only_where_independently_expected(self):
        import tempfile
        from gpu_engine import table_gate as g
        live = self.snap(self.state(reflect_turns=np.array([[2, 0]], np.int32)))
        templates = (self.state(), self.carry())
        screens = ('state.reflect_turns', 'state.light_screen_turns', 'public.side_screens')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 's.npz'
            g.save_snapshot(path, live, schema=g.SCHEMA)                       # current, stamped v3
            snap, identity = g.load_snapshot(path, *templates)
            self.assertEqual(identity['snapshot_schema'], g.CURRENT_SNAPSHOT_SCHEMA)
            self.assertEqual(snap.states[0].reflect_turns.tolist(), [[2, 0]])
            for gone in screens:                                               # a deleted live leaf refuses
                self._write(path, live, dict(schema=g.SCHEMA, snapshot_schema=g.CURRENT_SNAPSHOT_SCHEMA), drop=(gone,))
                with self.subTest(gone=gone):
                    with self.assertRaises(g.Refused):g.load_snapshot(path, *templates)
            # a current snapshot with its stamp and every screen leaf deleted does not load as legacy by default, nor
            # does one relabelled v1 or null
            for identity in (dict(schema=g.SCHEMA), dict(schema=g.SCHEMA, snapshot_schema=g.LEGACY_SNAPSHOT_SCHEMA),
                             dict(schema=g.SCHEMA, snapshot_schema=None)):
                self._write(path, live, identity, drop=screens)
                with self.subTest(identity=identity):
                    with self.assertRaises(g.Refused):g.load_snapshot(path, *templates)
                    with self.assertRaises(g.Refused):g.load_snapshot(path, *templates, expected_schema=g.CURRENT_SNAPSHOT_SCHEMA)
            # an old layout loads only when the caller independently expects it: the screens load as their fill
            self._write(path, live, dict(schema=g.SCHEMA), drop=screens)
            snap, _ = g.load_snapshot(path, *templates, expected_schema=g.LEGACY_SNAPSHOT_SCHEMA)
            self.assertEqual(snap.states[0].reflect_turns.tolist(), [[0, 0]])
            self.assertEqual(snap.publics[0].side_screens.tolist(), [[[0, 0], [0, 0]]])
            self._write(path, live, dict(schema=g.SCHEMA), drop=screens[1:])   # a partial old layout refuses
            with self.assertRaises(g.Refused):g.load_snapshot(path, *templates, expected_schema=g.LEGACY_SNAPSHOT_SCHEMA)

    def test_the_current_layout_is_the_registered_one_not_the_templates(self):
        """The reviewer's counterexample on these optional fields: a current-stamped snapshot with its screen arrays
        deleted, loaded against templates whose screen fields are None, refuses; and save_snapshot refuses to stamp
        the current layout over states or carries without the screen leaves."""
        import tempfile
        from gpu_engine import table_gate as g
        live = self.snap(self.state(reflect_turns=np.array([[2, 0]], np.int32)))
        screens = ('state.reflect_turns', 'state.light_screen_turns', 'public.side_screens')
        bare_state = self.state(reflect_turns=None, light_screen_turns=None)
        bare_carry = self.carry(side_screens=None)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 's.npz'
            self._write(path, live, dict(schema=g.SCHEMA, snapshot_schema=g.CURRENT_SNAPSHOT_SCHEMA), drop=screens)
            for templates in ((bare_state, bare_carry), (bare_state, self.carry()), (self.state(), bare_carry)):
                with self.subTest(state_none=templates[0] is bare_state, carry_none=templates[1] is bare_carry):
                    with self.assertRaises(g.Refused):g.load_snapshot(path, *templates)
                    with self.assertRaises(g.Refused):
                        g.load_snapshot(path, *templates, expected_schema=g.CURRENT_SNAPSHOT_SCHEMA)
            for state, carry in ((bare_state, bare_carry), (bare_state, self.carry()), (self.state(), bare_carry)):
                snap = g.Snapshot(np.zeros(1, np.int32), np.zeros((1, 1, 2), bool), [state], [carry])
                with self.subTest(save_state_none=state is bare_state, save_carry_none=carry is bare_carry):
                    with self.assertRaises(g.Refused):g.save_snapshot(Path(d) / 'out.npz', snap, schema=g.SCHEMA)
                    self.assertFalse((Path(d) / 'out.npz').exists())


if __name__ == '__main__':
    unittest.main()
