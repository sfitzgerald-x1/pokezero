"""Gen 3 batch W11 storage generation: the two Lock-On leaves, after W10's three. Nothing here was run by its author.

- gpu_engine/finite_gameplay_comparison.py: STATE_SCHEMAS holds the W10-complete layout PRE_LOCK_ON_FIELDS at index 1
  (newest first); every older layout decodes with the empty pair (counter 0, target -1) through no_lock_on, which refuses
  a historical LOCK_ON volatile bit by name (LOCK_ON_HISTORICAL_REFUSAL); a layout carrying only one leaf refuses;
- gpu_engine/ordinary_panel._batched: the same rule for a saved root (both or neither; only beside W10's restriction
  leaves; the historical bit refuses);
- gpu_engine/table_gate.py: the two leaves registered in ADDED_LEAVES; v9 (W10 complete) is historical and omits exactly
  them; v10 is current; load_snapshot fills them for a historical stamp and refuses a historical LOCK_ON volatile bit;
- gpu_engine/future_state.py: both leaves classified; the empty pair maps, a live pair and a partial layout refuse.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))
LOCK_ON_FIELDS = ('lock_on_counter', 'lock_on_target')
RESTRICTION_FIELDS = ('taunt_counter', 'disable_counter', 'disable_move')
LOCK_ON_BIT = 8192


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ComparisonGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import finite_gameplay_comparison as fgc
        from gpu_engine.state import BattleState, empty_state
        cls.fgc, cls.State, cls.empty = fgc, BattleState, staticmethod(empty_state)

    def packet(self, fields=None):
        s = self.empty(1, seed=11)
        values = {k: np.asarray(v) for k, v in s._asdict().items()}
        names = set(values) if fields is None else set(fields)
        packet = {k: values[k] for k in names}
        layout = {k: {'shape': list(values[k].shape[1:]), 'dtype': str(values[k].dtype)} for k in values}
        return packet, layout

    def test_generations_newest_first(self):
        f = self.fgc
        self.assertEqual(f.LOCK_ON_FIELDS, LOCK_ON_FIELDS)
        self.assertEqual(f.STATE_FIELDS, frozenset(self.State._fields))
        self.assertEqual(f.STATE_SCHEMAS[0], f.STATE_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[1], f.PRE_CALLER_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[2], f.PRE_BOUNCE_ACCURACY_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[3], f.PRE_COPY_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[4], f.PRE_LAST_ITEM_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[5], f.PRE_CRIT_THIRD_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[6], f.PRE_HELD_EXTRA_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[7], f.PRE_PARTY_ORDER_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[8], f.PRE_LOCK_ON_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[9], f.PRE_RESTRICTION_FIELDS)
        self.assertEqual(f.PRE_LOCK_ON_FIELDS, f.PRE_PARTY_ORDER_FIELDS - frozenset(LOCK_ON_FIELDS))
        self.assertEqual(f.PRE_LOCK_ON_FIELDS, f.PRE_RESTRICTION_FIELDS | frozenset(RESTRICTION_FIELDS))
        self.assertEqual(len(f.STATE_SCHEMAS), len(set(f.STATE_SCHEMAS)))

    def test_current_round_trip(self):
        packet, layout = self.packet()
        packet['lock_on_counter'] = packet['lock_on_counter'].copy();packet['lock_on_counter'][0, 0, 0] = 2
        packet['lock_on_target'] = packet['lock_on_target'].copy();packet['lock_on_target'][0, 0, 0] = 4
        packet['volatile'] = packet['volatile'].copy();packet['volatile'][0, 0, 0] = LOCK_ON_BIT
        state = self.fgc.decode_state(packet, layout)
        for name in self.State._fields:
            with self.subTest(field=name):
                np.testing.assert_array_equal(np.asarray(getattr(state, name)), packet[name])

    def test_every_older_layout_gains_the_empty_pair(self):
        f = self.fgc
        for fields in (f.PRE_LOCK_ON_FIELDS, f.PRE_RESTRICTION_FIELDS, f.PRE_MULTIHIT_FIELDS, f.PRE_RESIDUAL_TIES_FIELDS,
                       f.PRE_RANDOM_POWER_FIELDS, f.PRE_SIDE_CONDITION_FIELDS):
            with self.subTest(layout=len(fields)):
                packet, layout = self.packet(fields)
                state = f.decode_state(packet, layout, installations=f.FRESH_CONSTRUCTION)
                np.testing.assert_array_equal(np.asarray(state.lock_on_counter), np.zeros((1, 2, 6), np.int32))
                np.testing.assert_array_equal(np.asarray(state.lock_on_target), np.full((1, 2, 6), -1, np.int32))
                self.assertEqual(np.asarray(state.lock_on_target).dtype, np.dtype('int32'))

    def test_a_historical_lock_on_bit_refuses(self):
        f = self.fgc
        for fields in (f.PRE_LOCK_ON_FIELDS, f.PRE_RESTRICTION_FIELDS):
            with self.subTest(layout=len(fields)):
                packet, layout = self.packet(fields)
                packet['volatile'] = packet['volatile'].copy();packet['volatile'][0, 1, 2] = LOCK_ON_BIT
                with self.assertRaisesRegex(ValueError, 'historical LOCK_ON volatile'):
                    f.decode_state(packet, layout)
        self.assertIn('historical LOCK_ON volatile', f.LOCK_ON_HISTORICAL_REFUSAL)

    def test_partial_layouts_and_wrong_shapes_refuse(self):
        f = self.fgc
        for leaf in LOCK_ON_FIELDS:
            with self.subTest(only=leaf):
                packet, layout = self.packet(f.PRE_LOCK_ON_FIELDS | {leaf})
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    f.decode_state(packet, layout)
        packet, layout = self.packet(f.PRE_RESTRICTION_FIELDS | frozenset(LOCK_ON_FIELDS))      # W11's without W10's
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            f.decode_state(packet, layout)
        packet, layout = self.packet()
        layout['lock_on_target'] = {'shape': [2, 5], 'dtype': 'int32'}
        with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: lock_on_target'):
            f.decode_state(packet, layout)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OrdinaryPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import ordinary_panel
        from gpu_engine.state import empty_state
        cls.batched = staticmethod(ordinary_panel._batched)
        cls.empty = staticmethod(empty_state)

    def raw(self, drop=()):
        s = self.empty(1, seed=12)
        return {k: np.asarray(v)[0].tolist() for k, v in s._asdict().items() if k not in drop}

    def test_current_and_w10_roots(self):
        from gpu_engine import finite_gameplay_comparison as g
        raw = self.raw()
        raw['lock_on_counter'][1][0] = 1;raw['lock_on_target'][1][0] = 0;raw['volatile'][1][0] = LOCK_ON_BIT
        state = self.batched(raw)
        self.assertEqual(np.asarray(state.lock_on_counter)[0].tolist(), raw['lock_on_counter'])
        self.assertEqual(np.asarray(state.lock_on_target)[0].tolist(), raw['lock_on_target'])
        later = (g.W17_FIELDS + g.HELD_EXTRA_FIELDS + g.CRIT_THIRD_FIELDS
                 + g.LAST_ITEM_FIELDS + g.COPY_FIELDS + g.BOUNCE_ACCURACY_FIELDS + g.CALLER_FIELDS)
        older = self.batched(self.raw(drop=LOCK_ON_FIELDS + later), installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(np.asarray(older.lock_on_counter)[0].tolist(), [[0] * 6] * 2)
        self.assertEqual(np.asarray(older.lock_on_target)[0].tolist(), [[-1] * 6] * 2)

    def test_refusals(self):
        from gpu_engine import finite_gameplay_comparison as g
        later = (g.W17_FIELDS + g.HELD_EXTRA_FIELDS + g.CRIT_THIRD_FIELDS
                 + g.LAST_ITEM_FIELDS + g.COPY_FIELDS + g.BOUNCE_ACCURACY_FIELDS + g.CALLER_FIELDS)
        with self.assertRaisesRegex(ValueError, 'partial Lock-On layout'):
            self.batched(self.raw(drop=('lock_on_target',) + later))
        with self.assertRaisesRegex(ValueError, 'Lock-On leaves on a layout from before W10'):
            self.batched(self.raw(drop=RESTRICTION_FIELDS + later))
        raw = self.raw(drop=LOCK_ON_FIELDS + later);raw['volatile'][0][0] = LOCK_ON_BIT
        with self.assertRaisesRegex(ValueError, 'historical LOCK_ON volatile'):
            self.batched(raw, installations=g.FRESH_CONSTRUCTION)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableGateGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import table_gate
        from gpu_engine.state import empty_state
        cls.tg, cls.empty = table_gate, staticmethod(empty_state)

    def test_registry_and_schemas(self):
        tg = self.tg
        self.assertEqual(tg.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        self.assertEqual(tg.V16_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v16')
        self.assertEqual(tg.V15_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v15')
        self.assertEqual(tg.V14_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v14')
        self.assertEqual(tg.V13_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v13')
        self.assertEqual(tg.V12_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v12')
        self.assertEqual(tg.V11_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v11')
        self.assertEqual(tg.V10_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v10')
        self.assertEqual(tg.V9_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v9')
        self.assertEqual(tg.V8_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v8')
        counter, target = (tg.get_added_leaf('state.' + n) for n in LOCK_ON_FIELDS)
        self.assertEqual((counter.shape_suffix, counter.dtype, counter.fill), ((2, 6), 'int32', 0))
        self.assertEqual((target.shape_suffix, target.dtype, target.fill), ((2, 6), 'int32', -1))
        w26 = ('state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
               'state.last_attacked_move', 'state.last_attacker', 'state.last_used_move', 'state.last_used_type',
               'state.metronome_draws', 'state.mimic_restore', 'state.pp_ups',
               'state.prev_attacked_move', 'state.prev_attacker')
        self.assertEqual(tg.get_snapshot_schema(tg.V9_SNAPSHOT_SCHEMA).omitted_leaves,
                         tuple(sorted(('state.crit_third_draws', 'state.fury_cutter_mult', 'state.fury_cutter_turns',
                                       'state.held_extra_draws', 'state.last_item', 'state.lock_on_counter', 'state.lock_on_target',
                                       'state.party_order', 'state.quick_claw_draw') + w26)))
        self.assertEqual(tg.get_snapshot_schema(tg.V10_SNAPSHOT_SCHEMA).omitted_leaves,
                         tuple(sorted(('state.crit_third_draws', 'state.fury_cutter_mult', 'state.fury_cutter_turns',
                                       'state.held_extra_draws', 'state.last_item', 'state.party_order', 'state.quick_claw_draw') + w26)))
        self.assertEqual(tg.get_snapshot_schema(tg.V11_SNAPSHOT_SCHEMA).omitted_leaves,
                         tuple(sorted(('state.crit_third_draws', 'state.held_extra_draws', 'state.last_item', 'state.quick_claw_draw') + w26)))
        self.assertEqual(tg.get_snapshot_schema(tg.V12_SNAPSHOT_SCHEMA).omitted_leaves,
                         tuple(sorted(('state.crit_third_draws', 'state.last_item') + w26)))
        self.assertEqual(tg.get_snapshot_schema(tg.V13_SNAPSHOT_SCHEMA).omitted_leaves,
                         tuple(sorted(('state.last_item',) + w26)))
        self.assertEqual(tg.get_snapshot_schema(tg.V14_SNAPSHOT_SCHEMA).omitted_leaves, w26)
        self.assertEqual(tg.get_snapshot_schema(tg.CURRENT_SNAPSHOT_SCHEMA).omitted_leaves, ())
        for name in (tg.LEGACY_SNAPSHOT_SCHEMA, tg.V2_SNAPSHOT_SCHEMA, tg.V3_SNAPSHOT_SCHEMA, tg.V4_SNAPSHOT_SCHEMA,
                     tg.V5_SNAPSHOT_SCHEMA, tg.V6_SNAPSHOT_SCHEMA, tg.V7_SNAPSHOT_SCHEMA, tg.V8_SNAPSHOT_SCHEMA):
            omitted = tg.get_snapshot_schema(name).omitted_leaves
            self.assertLessEqual({'state.lock_on_counter', 'state.lock_on_target'}, set(omitted))
            self.assertEqual(list(omitted), sorted(omitted))

    def snapshot(self):
        s = self.empty(1, seed=13)
        public = {'x': np.zeros((1, 2), np.int32)}
        return self.tg.Snapshot(np.asarray([0], np.int32), np.zeros((1, 1, 2), bool), [s], [public]), s, public

    def historical(self, folder, schema, dropped, *, bit):
        """A current save rewritten as a historical file: `dropped` removed, the stamp `schema`, optionally a LOCK_ON bit."""
        snap, s, public = self.snapshot()
        path = Path(folder) / 'current.npz'
        self.tg.save_snapshot(path, snap)
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        for leaf in dropped:
            del arrays[f'0/state.{leaf}']
        identity = json.loads(arrays['identity'].tobytes())
        identity['snapshot_schema'] = schema
        arrays['identity'] = np.frombuffer(json.dumps(identity, sort_keys=True).encode(), np.uint8)
        if bit:
            volatile = arrays['0/state.volatile'].copy();volatile[0, 0, 0] = LOCK_ON_BIT
            arrays['0/state.volatile'] = volatile
        out = Path(folder) / 'historical.npz'
        with open(out, 'wb') as stream:
            np.savez_compressed(stream, **arrays)
        return out, s, public

    def test_historical_v9_and_v8_fill_the_empty_pair_and_refuse_a_live_bit(self):
        later = ('fury_cutter_mult', 'fury_cutter_turns', 'party_order', 'quick_claw_draw', 'held_extra_draws', 'crit_third_draws', 'last_item',
                 'mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws', 'bounce_accuracy_draws',
                 'last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker', 'caller_pick_draws', 'metronome_draws')
        for schema, dropped in ((self.tg.V9_SNAPSHOT_SCHEMA, LOCK_ON_FIELDS + later),
                                (self.tg.V8_SNAPSHOT_SCHEMA, RESTRICTION_FIELDS + LOCK_ON_FIELDS + later)):
            with self.subTest(schema=schema), tempfile.TemporaryDirectory() as folder:
                path, s, public = self.historical(folder, schema, dropped, bit=False)
                snap, _ = self.tg.load_snapshot(path, s, public, expected_schema=schema)
                np.testing.assert_array_equal(np.asarray(snap.states[0].lock_on_counter), 0)
                np.testing.assert_array_equal(np.asarray(snap.states[0].lock_on_target), -1)
                for name in RESTRICTION_FIELDS:
                    np.testing.assert_array_equal(np.asarray(getattr(snap.states[0], name)), 0)
                # The current default refuses the historical stamp (no silent downgrade).
                with self.assertRaises(self.tg.Refused):
                    self.tg.load_snapshot(path, s, public)
                path, s, public = self.historical(folder, schema, dropped, bit=True)
                with self.assertRaisesRegex(self.tg.Refused, 'LOCK_ON volatile bit'):
                    self.tg.load_snapshot(path, s, public, expected_schema=schema)

    def test_current_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            snap, s, public = self.snapshot()
            path = Path(folder) / 'current.npz'
            self.tg.save_snapshot(path, snap)
            back, identity = self.tg.load_snapshot(path, s, public)
            self.assertEqual(identity['snapshot_schema'], self.tg.CURRENT_SNAPSHOT_SCHEMA)
            np.testing.assert_array_equal(np.asarray(back.states[0].lock_on_target), -1)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FutureStateTests(unittest.TestCase):
    """future_state classifies both leaves; the mapper's checks are reached through native_input_from_jax with the
    authored native stand-in (tests/test_gpu_engine_future_state.FAKE), as tests/test_gpu_engine_gen3_w04.py does."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import future_state
        from gpu_engine.state import BattleState
        cls.mapping, cls.State = future_state, BattleState

    def test_classification(self):
        m = self.mapping
        self.assertEqual(m.LOCK_ON_FIELDS, LOCK_ON_FIELDS)
        self.assertEqual(set(m.FIELD_POLICY), set(self.State._fields))
        self.assertEqual(set(m.NATIVE_PATHS), set(self.State._fields))
        for leaf in LOCK_ON_FIELDS:
            self.assertEqual(m.SHAPES[leaf], (2, 6))

    def test_live_invalid_and_partial_pairs_refuse(self):
        import test_gpu_engine_gen3_w11 as w11
        from test_gpu_engine_future_state import FAKE, fixture
        harness = type('H', (w11.StepHarness, unittest.TestCase), {'runTest': lambda self: None})
        harness.setUpClass()
        h = harness()
        state = h.build([(w11.SPLASH, {}), (w11.SPLASH, w11.LOCK(0, 0, counter=1)),
                         (w11.SPLASH, {'lock_on_counter': [((0, 0), 1)]})])
        live = self.mapping.native_input_from_jax(state, 1, h.meta, module=FAKE)
        self.assertIsInstance(live, self.mapping.Refused)
        codes = {g.code for g in live.gaps}
        self.assertTrue(codes & {'LOCK_ON_UNREPRESENTED', 'UNMAPPED_VOLATILE_BITS'}, codes)
        bad = self.mapping.native_input_from_jax(state, 2, h.meta, module=FAKE)
        self.assertIsInstance(bad, self.mapping.Refused)
        self.assertIn('INVALID_LOCK_ON_LEAVES', {g.code for g in bad.gaps})
        data, meta = fixture()
        data.pop('lock_on_target')
        partial = self.mapping.native_input_from_jax(data, None, meta, module=FAKE)
        self.assertIsInstance(partial, self.mapping.Refused)
        self.assertIn('PARTIAL_LOCK_ON_LAYOUT', {g.code for g in partial.gaps})


if __name__ == '__main__':
    unittest.main()
