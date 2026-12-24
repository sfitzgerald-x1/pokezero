"""Gen 3 batch W26 (M13), PROVISIONAL: storage generations, registries and the conditioned key.

- finite_gameplay_comparison: the complete W05 layout (PRE_COPY_FIELDS) is a historical generation that decodes with
  no_copy_leaves (mimic_restore -1, last_used / conversion_type copy 0 exact; pp_ups 0 an INACTIVE fill with no reader);
  every older complete layout (W13, W03b, W04, before W04) decodes too; a current root round-trips; a partial W26 layout,
  or the W26 leaves on an older layout, refuse;
- ordinary_panel._batched: the same rules for an unbatched root;
- table_gate: the five leaves are registered added leaves, omitted by the historical snapshot schemas;
- conditioned_future: the saved conversion_type bank is validated (MISSING_ / INVALID_SAVED_CONVERSION_TYPE_BLOCK) and
  is a REQUIRED keyword-only `saved_conversion_type` of _complete_key; distinct values give distinct keys;
- the stream's carriers: SUSPENSION_FIELDS, phase_d_tail.SAVED_OPERANDS, pending_chance._Residual, the capsule
  validators (device_rollout_truth, device_recorded_reencoding, device_selfplay_profile, v5_depth1_provider,
  v5_hypothetical_batch) and the v2e_regress integrity counter.
"""
import copy
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import test_gpu_engine_gen3_w04_storage as w04  # noqa: E402

HAS_JAX = bool(importlib.util.find_spec('jax'))
W26 = ('mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws')
W13 = ('residual_tie_draws',)
W05 = ('multihit_draws',)
packet, layout, root = w04.packet, w04.layout, w04.root


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SchemaTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from gpu_engine import finite_gameplay_comparison as g
        from gpu_engine.state import BattleState
        self.g, self.current = g, frozenset(BattleState._fields)
        self.w13_complete = w04.W03B_COMPLETE | frozenset(W13)
        self.w05_complete = self.w13_complete | frozenset(W05)
        self.w24_complete = g.PRE_COPY_FIELDS
        self._no_consumed = np.zeros(1, bool)
        self._no_items = SimpleNamespace(consumed=self._no_consumed, i2_heal=np.zeros(1, np.int32),
                                         i2_flavour=np.zeros(1, np.int32))

    def test_generations(self):
        g = self.g
        self.assertEqual(g.COPY_FIELDS, W26)
        self.assertEqual(g.STATE_FIELDS, self.current)
        self.assertEqual(g.PRE_COPY_FIELDS, self.w24_complete)
        self.assertEqual(len(g.PRE_COPY_FIELDS), 115)
        self.assertEqual(g.STATE_SCHEMAS[:4], (self.current, g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS, self.w24_complete))
        self.assertEqual(len(set(g.STATE_SCHEMAS)), len(g.STATE_SCHEMAS))
        carriers = [schema for schema in g.STATE_SCHEMAS if 'mimic_restore' in schema]
        self.assertEqual(carriers, [self.current, g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS])
        for schema in g.STATE_SCHEMAS[3:]:
            with self.subTest(fields=len(schema)):
                for name in W26:
                    self.assertNotIn(schema | {name}, g.STATE_SCHEMAS)

    def test_the_w05_layout_decodes_with_no_copy_leaves(self):
        g = self.g
        bank = np.zeros((1, 2, 20), int);bank[0, 0, 0] = 7;bank[0, 1, 19] = 3
        ties = [[1, 0, 1, 0, 0, 0, 0, 1]]
        p = packet(self.w05_complete, pending_residual=[True], residual_tie_draws=ties, multihit_draws=bank.tolist())
        for lay in (layout(self.w05_complete), layout(self.current)):
            with self.subTest(layout=len(lay)):
                state = g.decode_state(p, lay, installations=g.FRESH_CONSTRUCTION, consumed=self._no_consumed)
                self.assertEqual(np.asarray(state.mimic_restore).tolist(), [[[[-1] * 4] * 6] * 2])
                self.assertEqual(np.asarray(state.mimic_restore).dtype, np.int8)
                for name in ('pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws'):
                    self.assertFalse(np.asarray(getattr(state, name)).any(), name)
                self.assertEqual(np.asarray(state.residual_tie_draws).tolist(), ties)
                self.assertEqual(np.asarray(state.multihit_draws).tolist(), bank.tolist())

    def test_every_older_complete_layout_also_gains_the_leaves(self):
        for name, fields in (('w24', self.w24_complete), ('w13', self.w13_complete), ('w03b', w04.W03B_COMPLETE),
                             ('w04', w04.W04_COMPLETE), ('pre-w04', self.g.PRE_SIDE_CONDITION_FIELDS)):
            with self.subTest(generation=name):
                state = self.g.decode_state(packet(fields), layout(fields),
                                            installations=self.g.FRESH_CONSTRUCTION, consumed=self._no_consumed)
                self.assertTrue((np.asarray(state.mimic_restore) == -1).all())
                self.assertFalse(np.asarray(state.multihit_draws).any())
                self.assertFalse(np.asarray(state.conversion_type_draws).any())

    def test_current_root_round_trips(self):
        g = self.g
        restore = np.full((1, 2, 6, 4), -1, np.int8);restore[0, 0, 0, 1] = 9
        p = packet(self.current, mimic_restore=restore.tolist(), pp_ups=np.full((1, 2, 6, 4), 3).tolist(),
                   last_used_move=[[[4] + [0] * 5, [0] * 6]], last_used_type=[[[4] + [0] * 5, [0] * 6]],
                   conversion_type_draws=[[5, 12252239]], pending_residual=[True])
        state = g.decode_state(p, layout(self.current))
        for name in W26:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), np.asarray(p[name]).tolist(), name)

    def test_partial_and_misplaced_layouts_refuse(self):
        g = self.g
        for fields in (self.current - {'pp_ups'}, self.w24_complete | {'mimic_restore'},
                       self.current - frozenset(W05), g.PRE_RESIDUAL_TIES_FIELDS | frozenset(W26)):
            with self.subTest(fields=sorted(set(self.current) ^ set(fields))):
                with self.assertRaises(ValueError):
                    g.decode_state(packet(fields), layout(fields))
        bad = copy.deepcopy(layout(self.current))
        bad['mimic_restore']['dtype'] = 'int32'
        with self.assertRaisesRegex(ValueError, 'mimic_restore'):
            g.decode_state(packet(self.current), bad)

    def test_ordinary_panel(self):
        from gpu_engine import ordinary_panel
        for fields in (self.w24_complete, self.w05_complete, self.w13_complete):
            state = ordinary_panel._batched(root(fields), installations=self.g.FRESH_CONSTRUCTION,
                                            i2_table=self._no_items)
            self.assertTrue((np.asarray(state.mimic_restore) == -1).all())
            self.assertEqual(np.asarray(state.mimic_restore).dtype, np.int8)
        state = ordinary_panel._batched(root(self.current, conversion_type_draws=[5, 6]))
        self.assertEqual(np.asarray(state.conversion_type_draws).tolist(), [[5, 6]])
        with self.assertRaisesRegex(ValueError, 'partial copy/conversion layout'):
            ordinary_panel._batched(root(self.g.PRE_BOUNCE_ACCURACY_FIELDS - {'pp_ups'}))
        with self.assertRaisesRegex(ValueError, 'copy/conversion leaves on a layout from before W24'):
            ordinary_panel._batched(root(self.w13_complete | frozenset(W26)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RegistryTests(unittest.TestCase):
    PATHS = ('state.conversion_type_draws', 'state.last_used_move', 'state.last_used_type', 'state.mimic_restore',
             'state.pp_ups')

    def test_table_gate_added_leaves(self):
        from gpu_engine import table_gate as G
        want = {'state.mimic_restore': ((2, 6, 4), 'int8', -1), 'state.pp_ups': ((2, 6, 4), 'int8', 0),
                'state.last_used_move': ((2, 6), 'int32', 0), 'state.last_used_type': ((2, 6), 'int8', 0),
                'state.conversion_type_draws': ((2,), 'int32', 0)}
        for path, (suffix, dtype, fill) in want.items():
            with self.subTest(leaf=path):
                self.assertEqual(G.ADDED_LEAVES[path], G.make_added_leaf(path, suffix, dtype, fill))
                for schema in (G.LEGACY_SNAPSHOT_SCHEMA, G.V2_SNAPSHOT_SCHEMA, G.V3_SNAPSHOT_SCHEMA,
                               G.V4_SNAPSHOT_SCHEMA, G.V13_SNAPSHOT_SCHEMA, G.V14_SNAPSHOT_SCHEMA):
                    self.assertIn(path, G.SNAPSHOT_SCHEMAS[schema].omitted_leaves)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[G.CURRENT_SNAPSHOT_SCHEMA].omitted_leaves, ())

    def test_snapshot_v14_is_historical_and_v15_current(self):
        # VERDICT-WRITE-AHEAD-RULINGS-2 item 3: a complete layout that a later batch extends stays as a historical
        # generation that omits exactly the later leaves; the new complete layout is a distinct current version. v14 is
        # the complete Wave 10 (W24) layout; v13 omits W24's leaf as well.
        from gpu_engine import table_gate as G
        self.assertEqual(G.V13_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v13')
        self.assertEqual(G.V14_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v14')
        w25 = ('state.caller_pick_draws', 'state.last_attacked_move', 'state.last_attacker',
               'state.metronome_draws', 'state.prev_attacked_move', 'state.prev_attacker')
        self.assertEqual(G.V15_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v15')
        self.assertEqual(G.V16_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v16')
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        self.assertEqual(G.SNAPSHOT_SCHEMAS[G.V14_SNAPSHOT_SCHEMA].omitted_leaves,
                         tuple(sorted((*self.PATHS, 'state.bounce_accuracy_draws', *w25))))
        self.assertEqual(set(G.SNAPSHOT_SCHEMAS[G.V13_SNAPSHOT_SCHEMA].omitted_leaves),
                         set(self.PATHS) | {'state.last_item', 'state.bounce_accuracy_draws', *w25})
        self.assertEqual(tuple(G.SNAPSHOT_SCHEMAS)[-5:], (
            G.V13_SNAPSHOT_SCHEMA, G.V14_SNAPSHOT_SCHEMA, G.V15_SNAPSHOT_SCHEMA, G.V16_SNAPSHOT_SCHEMA, G.CURRENT_SNAPSHOT_SCHEMA))
        # A v14-stamped snapshot is a historical downgrade under the default (current) expectation.
        with self.assertRaises(G.Refused) as caught:
            G.resolve_snapshot_schema({'snapshot_schema': G.V14_SNAPSHOT_SCHEMA})
        self.assertIn('historical downgrade refused', str(caught.exception))
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': G.V14_SNAPSHOT_SCHEMA},
                                                   expected_schema=G.V14_SNAPSHOT_SCHEMA),
                         G.SNAPSHOT_SCHEMAS[G.V14_SNAPSHOT_SCHEMA])

    def test_suspension_carriers(self):
        from gpu_engine import engine_baton_pass_callbacks as cb, pending_chance, phase_d_tail
        self.assertEqual(cb.SUSPENSION_FIELDS[-5:],
                         ('crit_third_draws', 'conversion_type_draws', 'bounce_accuracy_draws',
                          'caller_pick_draws', 'metronome_draws'))
        for leaf in ('mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type'):
            self.assertNotIn(leaf, cb.SUSPENSION_FIELDS)        # member leaves, never Baton-copied
        self.assertEqual(phase_d_tail.SAVED_OPERANDS[-4:],
                         (('conversion_type_draws', 'conversion_type'), ('bounce_accuracy_draws', 'bounce_accuracy'),
                          ('caller_pick_draws', 'caller_pick'), ('metronome_draws', 'metronome')))
        self.assertEqual(pending_chance._Residual._fields[-5:],
                         ('crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))

    def test_capsule_validators(self):
        from gpu_engine import device_rollout_truth as drt, v5_depth1_provider as p
        self.assertIn('conversion_type', drt.OPTIONAL_CAPSULE_FIELDS)
        self.assertIn('conversion_type', p.KEY_DERIVED_CHANCE)
        self.assertEqual(p.grid_chance_shapes()['conversion_type'], (1, 2))

    def test_v2e_regress_counter(self):
        from gpu_engine import v2e_regress
        self.assertEqual(v2e_regress.INTEGRITY_COUNTERS[-3:],
                         ('conversion_type_integrity_failures', 'bounce_accuracy_integrity_failures',
                          'caller_integrity_failures'))
        self.assertEqual((v2e_regress.CONVERSION_TYPE_SALT, v2e_regress.CONVERSION_TYPE_BOUND), (4472135, 12252240))
        counts = dict(changed_but_uninvolved=0, changed_involved_unexpected_fields=0,
                      **{name: 0 for name in v2e_regress.INTEGRITY_COUNTERS})
        self.assertEqual(v2e_regress.run_failures(dict(counts, conversion_type_integrity_failures=2)), 2)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class CapsuleDecodeTests(unittest.TestCase):
    def test_recorded_and_rollout_capsules(self):
        from gpu_engine import device_recorded_reencoding as r, device_rollout_truth as drt
        base = dict(draws=np.zeros((1, 2, 12), np.int32), phazing=np.zeros((1, 2), np.int32),
                    secondary=np.zeros((1, 2), np.int32), sleep_talk=np.zeros((1, 2), np.int32),
                    entry_ties=np.zeros((1, 2), np.int32), initial_tie=np.zeros((1,), np.int32))
        good = dict(base, conversion_type=np.asarray([[0, 12252239]], np.int32))
        self.assertEqual(np.asarray(drt.chance_capsule(good)['conversion_type']).tolist(), [[0, 12252239]])
        self.assertNotIn('conversion_type', drt.chance_capsule(base))
        for bad in (np.asarray([[0, 12252240]], np.int32), np.asarray([[0, 0, 0]], np.int32)):
            with self.subTest(bad=bad.tolist()), self.assertRaisesRegex(ValueError, 'conversion_type'):
                drt.chance_capsule(dict(base, conversion_type=bad))
        decoded = r.decode_chance({k: v.tolist() for k, v in good.items()})
        self.assertEqual(np.asarray(decoded.conversion_type).tolist(), [[0, 12252239]])
        self.assertIsNone(r.decode_chance({k: v.tolist() for k, v in base.items()}).conversion_type)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ConditionedKeyTests(unittest.TestCase):
    def test_saved_bank_validation(self):
        from gpu_engine import conditioned_future as cf
        self.assertEqual(cf.SAVED_CONVERSION_TYPE, 'conversion_type_draws')
        self.assertEqual(cf._saved_conversion_type({}), (0, 0))
        self.assertEqual(cf._saved_conversion_type({'pending_residual': True, cf.SAVED_CONVERSION_TYPE: [5, 6]}), (5, 6))
        with self.assertRaisesRegex(ValueError, 'MISSING_SAVED_CONVERSION_TYPE_BLOCK'):
            cf._saved_conversion_type({'pending_residual': True})
        for bad in ([0], [0, 0, 0], [[0, 0]], [12252240, 0], [-1, 0], [0.0, 0], [True, 0]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'INVALID_SAVED_CONVERSION_TYPE_BLOCK'):
                cf._saved_conversion_type({'pending_residual': True, cf.SAVED_CONVERSION_TYPE: bad})

    def test_complete_key_requires_the_keyword(self):
        from gpu_engine import conditioned_future as cf, future_state as mapping
        order = tuple((f'{mapping.PARTY_ORDER_FIELD}[{s}][{i}]', i) for s in range(2) for i in range(6))
        physical = mapping.CanonicalFuture(key=order, certificate=None)
        args = (physical, (), cf._NO_BLOCK, (0, 0), (0, 0))
        saved = dict(saved_residual_ties=(0,) * 8, saved_multihit=((0,) * 20,) * 2,
                     saved_delayed_accuracy=(0, 0), saved_lock_fatigue=(0, 0), saved_item_pick=(0, 0),
                     saved_quick_claw=-1, saved_held_extra=((0,) * 15,) * 2,
                     saved_crit_third=((0,) * 6,) * 2, last_item=(0, 0), saved_bounce_accuracy=(0, 0))
        with self.assertRaises(TypeError):
            cf._complete_key(*args, **saved)                                          # missing
        a = cf._complete_key(*args, **saved, saved_conversion_type=(0, 0))
        b = cf._complete_key(*args, **saved, saved_conversion_type=(0, 1))
        self.assertNotEqual(a.key, b.key)
        self.assertTrue(any('conversion_type_draws' in str(item) for item in b.key))
        with self.assertRaises(ValueError):
            cf._complete_key(*args, **saved, saved_conversion_type=(0,))


if __name__ == '__main__':
    unittest.main()
