"""Gen 3 batch W16 (refitted at the wave-4 integration): the storage generation for state.stockpile_layers.

W16 appends stockpile_layers ([B,2,6] int32, each in [0, 3]) after W05's multihit_draws (index 84; W09 and W14, integrated
before it in wave 4, add no leaf). Saved storage made before W16 lacks it. The storage readers must:
- decode the complete W05 layout (wave 2's complete layout, the one before W16) and every older recognised layout with
  every layer zero (exact: no engine before W16 dispatched Stockpile, the leaf's only writer);
- pass a current layout (the leaf included) through unchanged, and round-trip it;
- refuse a PARTIAL layout: the leaf on any older layout (a generation that never had it), or the current layout missing
  an earlier leaf; refuse a layer outside [0, 3] and a malformed layout spec for the leaf;
- register the leaf in table_gate (v4 becomes a historical schema omitting exactly it; v5 is current) and classify it in
  future_state (a nonzero layer has no native correspondence and is refused by name).

The field lists are fixed historical generations written out locally (tests/test_gpu_engine_gen3_w04_storage.py's
literal pre-W04 order plus each later batch's named leaves), never "today's tree minus one leaf".

Nothing in this file has been run by its author.
"""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu_engine import device_recorded_reencoding as r  # noqa: E402
from gpu_engine import finite_gameplay_comparison as g  # noqa: E402
from gpu_engine import ordinary_panel  # noqa: E402
from gpu_engine.state import BattleState  # noqa: E402
import test_gpu_engine_gen3_w04_storage as w04  # noqa: E402

W05 = ('multihit_draws',)
W08 = ('future_counter', 'future_move', 'future_damage', 'future_source', 'delayed_accuracy_draws')
W12 = ('active_move_actions',)
W16 = ('stockpile_layers',)
CURRENT = frozenset(BattleState._fields)
W13_COMPLETE = w04.W03B_COMPLETE | frozenset(w04.W13)   # the complete W13 layout (= the complete layout before W05)
W05_COMPLETE = W13_COMPLETE | frozenset(W05)            # the complete W05 layout (= the complete layout before W08)
W08_COMPLETE = W05_COMPLETE | frozenset(W08)            # the complete W08 layout (= the complete layout before W12)
W12_COMPLETE = W08_COMPLETE | frozenset(W12)            # the complete W12 layout (= the complete layout before W16)
W03B_COMPLETE = w04.W03B_COMPLETE
PRE_W04 = w04.PRE_W04
LIVE = [[[0, 1, 2, 3, 0, 0], [3, 0, 0, 0, 0, 1]]]          # one saved [1,2,6] layer block
TIES = [[1, 0, 1, 0, 0, 0, 0, 0]]
HITS = [[[7, 15] + [0] * 18, [3] + [0] * 19]]              # one saved [1,2,20] multihit bank, inside its column bounds

packet, layout, root = w04.packet, w04.layout, w04.root


def assert_zero_layers(case, state):
    value = np.asarray(state.stockpile_layers)
    case.assertEqual((value.shape, value.dtype, int(value.sum())), ((1, 2, 6), np.dtype('int32'), 0))


class SchemaDeclarationTests(unittest.TestCase):
    def test_the_generation_is_declared_newest_first(self):
        self.assertEqual(g.STOCKPILE_FIELDS, W16)
        self.assertEqual(g.STATE_FIELDS, CURRENT)
        self.assertEqual(g.PRE_STOCKPILE_FIELDS, W12_COMPLETE)
        self.assertEqual(g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS, W08_COMPLETE)
        self.assertEqual(g.PRE_FUTURE_ATTACK_FIELDS, W05_COMPLETE)
        self.assertEqual(g.PRE_MULTIHIT_FIELDS, W13_COMPLETE)
        self.assertEqual(g.PRE_RESIDUAL_TIES_FIELDS, W03B_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[:17], (CURRENT, g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS,
                                                g.PRE_COPY_FIELDS, g.PRE_LAST_ITEM_FIELDS, g.PRE_CRIT_THIRD_FIELDS,
                                                g.PRE_HELD_EXTRA_FIELDS, g.PRE_PARTY_ORDER_FIELDS, g.PRE_LOCK_ON_FIELDS,
                                                g.PRE_RESTRICTION_FIELDS, g.PRE_ITEM_PICK_FIELDS, g.PRE_LOCK_FIELDS,
                                                W12_COMPLETE, W08_COMPLETE, W05_COMPLETE, W13_COMPLETE, W03B_COMPLETE))
        self.assertEqual(g.PRE_LOCK_FIELDS - W12_COMPLETE, frozenset(W16))
        self.assertEqual(len(set(g.STATE_SCHEMAS)), len(g.STATE_SCHEMAS))

    def test_only_the_current_layout_carries_the_leaf(self):
        carriers = [schema for schema in g.STATE_SCHEMAS if 'stockpile_layers' in schema]
        self.assertEqual(carriers, [CURRENT, g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS, g.PRE_COPY_FIELDS,
                                    g.PRE_LAST_ITEM_FIELDS, g.PRE_CRIT_THIRD_FIELDS, g.PRE_HELD_EXTRA_FIELDS,
                                    g.PRE_PARTY_ORDER_FIELDS, g.PRE_LOCK_ON_FIELDS, g.PRE_RESTRICTION_FIELDS,
                                    g.PRE_ITEM_PICK_FIELDS, g.PRE_LOCK_FIELDS])
        # A partial layout: the leaf added to any historical generation older than W12 is not a schema,
        # nor is W16's complete layout without an earlier batch's copy it must follow.
        for schema in g.STATE_SCHEMAS[13:]:
            with self.subTest(fields=len(schema)):
                self.assertNotIn(schema | frozenset(W16), g.STATE_SCHEMAS)
        self.assertEqual(W12_COMPLETE | frozenset(W16), g.PRE_LOCK_FIELDS)
        for earlier in (W12, W08, W05, w04.W13, w04.W03B):
            with self.subTest(missing=earlier):
                self.assertNotIn(CURRENT - frozenset(earlier), g.STATE_SCHEMAS)


class DecodeTests(unittest.TestCase):
    def test_the_complete_w05_layout_decodes_with_zero_layers(self):
        p = packet(W05_COMPLETE, hp=[[[123] * 6] * 2], pending_residual=[True], residual_tie_draws=TIES,
                   multihit_draws=HITS)
        for lay in (layout(W05_COMPLETE), dict(r._state_layout())):
            with self.subTest(layout=len(lay)):
                with patch.object(g, 'restore_state', wraps=g.restore_state) as restore:
                    state = g.decode_state(p, lay, installations=g.FRESH_CONSTRUCTION)
                self.assertEqual(restore.call_count, 1)
                assert_zero_layers(self, state)
                for name in W05_COMPLETE:   # every stored leaf, the saved W13 and W05 copies included, is kept literally
                    self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)

    def test_older_layouts_also_decode_with_zero_layers(self):
        for fields in (W13_COMPLETE, W03B_COMPLETE, g.PRE_RANDOM_POWER_FIELDS, g.PRE_SIDE_CONDITION_FIELDS,
                       g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS):
            with self.subTest(fields=len(fields)):
                assert_zero_layers(self, g.decode_state(packet(fields), layout(fields),
                                                        installations=g.FRESH_CONSTRUCTION))

    def test_restore_state_fills_only_the_layers_on_the_w05_layout(self):
        values, old = g._state_values(packet(W05_COMPLETE, pending_residual=[True], residual_tie_draws=TIES,
                                             multihit_draws=HITS), layout(W05_COMPLETE))
        self.assertTrue(old)
        state = g.restore_state(values, installations=g.FRESH_CONSTRUCTION)
        assert_zero_layers(self, state)
        self.assertEqual(np.asarray(state.residual_tie_draws).tolist(), TIES)
        self.assertEqual(np.asarray(state.multihit_draws).tolist(), HITS)

    def test_a_current_root_round_trips_without_restoration(self):
        p = packet(CURRENT, hp=[[[77] * 6] * 2], pending_residual=[True], stockpile_layers=LIVE, residual_tie_draws=TIES,
                   multihit_draws=HITS)
        with patch.object(g, 'restore_state', side_effect=AssertionError('current layout restored')):
            state = g.decode_state(p, dict(r._state_layout()))
        for name in CURRENT:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)
        self.assertEqual(np.asarray(state.stockpile_layers).dtype, np.dtype('int32'))
        # Round trip: the decoded state re-encodes to the same packet.
        again = {name: np.asarray(getattr(state, name)).tolist() for name in CURRENT}
        self.assertEqual(again, p)

    def test_the_leaf_on_an_older_layout_is_refused(self):
        lay = dict(r._state_layout())
        for fields in (W08_COMPLETE, W05_COMPLETE, W13_COMPLETE, W03B_COMPLETE, PRE_W04, g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS):
            with self.subTest(fields=len(fields)):
                p = packet(fields | frozenset(W16), stockpile_layers=LIVE)
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(p, lay)
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(p, layout(fields | frozenset(W16)))

    def test_the_current_layout_missing_an_earlier_copy_is_refused(self):
        lay = dict(r._state_layout())
        for missing in (W12, W08, W05, w04.W13, w04.W03B):
            with self.subTest(missing=missing):
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(packet(CURRENT - frozenset(missing), stockpile_layers=LIVE), lay)

    def test_restore_state_refuses_the_current_layout_and_the_leaf_on_an_old_one(self):
        values, _ = g._state_values(packet(CURRENT), layout(CURRENT))
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.restore_state(values)
        for fields in (W13_COMPLETE, W03B_COMPLETE):
            values, _ = g._state_values(packet(fields), layout(fields))
            with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                g.restore_state(dict(values, stockpile_layers=np.zeros((1, 2, 6), np.int32)))

    def test_a_layer_outside_its_domain_is_refused(self):
        lay = dict(r._state_layout())
        for bad in (4, -1):
            with self.subTest(layer=bad):
                block = copy.deepcopy(LIVE);block[0][1][5] = bad
                with self.assertRaisesRegex(ValueError, 'state value outside its domain: stockpile_layers'):
                    g.decode_state(packet(CURRENT, stockpile_layers=block), lay)

    def test_a_malformed_layout_spec_for_the_leaf_is_refused(self):
        for key, value in (('dtype', 'bool'), ('shape', [2])):
            with self.subTest(**{key: value}):
                bad = copy.deepcopy(layout(CURRENT));bad['stockpile_layers'][key] = value
                with self.assertRaisesRegex(ValueError, 'stockpile_layers'):
                    g.decode_state(packet(W05_COMPLETE), bad)

    def test_a_wrong_shape_leaf_on_a_current_layout_refuses(self):
        with self.assertRaisesRegex(ValueError, 'stockpile_layers'):
            g.decode_state(packet(CURRENT, stockpile_layers=[[0, 0]]), dict(r._state_layout()))


class OrdinaryPanelTests(unittest.TestCase):
    def test_older_roots_batch_with_zero_layers(self):
        for fields in (W12_COMPLETE, W08_COMPLETE, W05_COMPLETE, W13_COMPLETE, W03B_COMPLETE, PRE_W04, g.PRE_SUSPENSION_FIELDS):
            with self.subTest(fields=len(fields)):
                assert_zero_layers(self, ordinary_panel._batched(root(fields), installations=g.FRESH_CONSTRUCTION))

    def test_a_current_root_round_trips(self):
        raw = root(CURRENT, stockpile_layers=LIVE[0], residual_tie_draws=TIES[0], multihit_draws=HITS[0])
        state = ordinary_panel._batched(raw)
        value = np.asarray(state.stockpile_layers)
        self.assertEqual((value.dtype, value.tolist()), (np.dtype('int32'), LIVE))
        for name in CURRENT:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), [raw[name]], name)

    def test_the_leaf_on_a_root_before_w12_is_refused(self):
        for fields in (W08_COMPLETE, W05_COMPLETE, W13_COMPLETE, W03B_COMPLETE, PRE_W04, g.PRE_SUSPENSION_FIELDS):
            with self.subTest(fields=len(fields)):
                raw = root(fields | frozenset(W16), stockpile_layers=LIVE[0])
                with self.assertRaisesRegex(ValueError, 'stockpile layers on a layout from before W12: refused'):
                    ordinary_panel._batched(raw)

    def test_a_layer_outside_its_domain_is_refused(self):
        block = copy.deepcopy(LIVE[0]);block[0][0] = 4
        with self.assertRaisesRegex(ValueError, r'stockpile layers outside \[0, 3\]: refused'):
            ordinary_panel._batched(root(CURRENT, stockpile_layers=block))


class TableGateRegistryTests(unittest.TestCase):
    def test_the_leaf_is_registered_and_v5_becomes_historical(self):
        from gpu_engine import table_gate as tg
        spec = tg.ADDED_LEAVES['state.stockpile_layers']
        self.assertEqual((spec.path, tuple(spec.shape_suffix), spec.dtype, spec.fill),
                         ('state.stockpile_layers', (2, 6), 'int32', 0))
        self.assertEqual(tg.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        self.assertEqual(tg.V5_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v5')
        self.assertEqual(tg.V4_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v4')
        self.assertIn('state.stockpile_layers', tg.SNAPSHOT_SCHEMAS[tg.V5_SNAPSHOT_SCHEMA].omitted_leaves)
        self.assertNotIn('state.stockpile_layers', tg.SNAPSHOT_SCHEMAS[tg.V6_SNAPSHOT_SCHEMA].omitted_leaves)
        self.assertIn('state.stockpile_layers', tg.SNAPSHOT_SCHEMAS[tg.V4_SNAPSHOT_SCHEMA].omitted_leaves)
        self.assertIn('state.stockpile_layers', tg.SNAPSHOT_SCHEMAS[tg.V3_SNAPSHOT_SCHEMA].omitted_leaves)
        self.assertEqual(tuple(tg.SNAPSHOT_SCHEMAS[tg.CURRENT_SNAPSHOT_SCHEMA].omitted_leaves), ())
        for name in (tg.LEGACY_SNAPSHOT_SCHEMA, tg.V2_SNAPSHOT_SCHEMA):
            with self.subTest(schema=name):
                omitted = tuple(tg.SNAPSHOT_SCHEMAS[name].omitted_leaves)
                self.assertIn('state.stockpile_layers', omitted)
                self.assertEqual(omitted, tuple(sorted(omitted)))


class FutureStateClassificationTests(unittest.TestCase):
    def test_policy_path_and_shape(self):
        from gpu_engine import future_state as fs
        self.assertEqual(fs.STOCKPILE_FIELD, 'stockpile_layers')
        self.assertIn('Refuse any nonzero layer', fs.FIELD_POLICY['stockpile_layers'])
        self.assertTrue(fs.NATIVE_PATHS['stockpile_layers'][0].startswith('UNRESOLVED'))
        self.assertEqual(fs.SHAPES['stockpile_layers'], (2, 6))
        self.assertIn('stockpile_layers', set(BattleState._fields) & set(fs.FIELD_POLICY) & set(fs.NATIVE_PATHS))


if __name__ == '__main__':
    unittest.main()
