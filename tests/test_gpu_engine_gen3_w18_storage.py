"""Gen 3 batch W18 (G8 binding text): storage, registration and replay of the saved crit_third copy.

W18 appends crit_third_draws ([B,2,6] int32, the one saved suspended-turn copy of ChanceInputs.crit_third, zero when the
turn is not suspended) to BattleState after W05's multihit_draws (wave-9 integration on Waves 1 and 2). The complete W05
layout (84 fields) becomes a historical generation beside the complete W13 layout (83). Readers decode every recognised
older layout with the copy zero (exact: no admitted pool before W18 reached crit ratio 4, and the FOCUS_ENERGY bit 9 was
never set), refuse an older layout that carries a FOCUS_ENERGY bit (the copy would be needed and is absent), pass the
current layout through unchanged, and refuse the copy on a layout that never had it or a partial copy.

Also: the conditioned-future key's required keyword, the bank validator, the native refusal, registries (finite_law,
ordinary_law, future_state, engine_baton_pass_callbacks, table_gate), mirrors and adapters.
"""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))

W05 = ('multihit_draws',)
W21 = ('quick_claw_draw', 'held_extra_draws')
W18 = ('crit_third_draws',)
FOCUS_ENERGY = 1 << 9
SAVED = [[[0, 1, 2, 0, 1, 2], [2, 2, 1, 1, 0, 0]]]
ZERO = [[[0] * 6] * 2]
NO_MULTIHIT = ((0,) * 20,) * 2


def generations(w04, g):
    """(complete W13 layout, complete W05 layout, complete W21 layout): fixed historical generations."""
    w13 = w04.W03B_COMPLETE | frozenset(w04.W13)
    return w13, w13 | frozenset(W05), g.PRE_CRIT_THIRD_FIELDS


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StateSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import device_recorded_reencoding as r, finite_gameplay_comparison as g
        from gpu_engine.state import BattleState
        import test_gpu_engine_gen3_w04_storage as w04
        cls.r, cls.g, cls.w04 = r, g, w04
        cls.CURRENT = frozenset(BattleState._fields)
        cls.W13_COMPLETE, cls.W05_COMPLETE, cls.W21_COMPLETE = generations(w04, g)
        cls.fields = BattleState._fields

    def test_the_leaf_is_appended_after_w21(self):
        k = self.fields.index('held_extra_draws')
        self.assertEqual(self.fields[k - 1], 'quick_claw_draw')
        self.assertEqual(self.fields[k + 1:k + 2], W18)
        self.assertEqual(self.g.CRIT_THIRD_FIELDS, W18)
        self.assertEqual(self.g.PRE_CRIT_THIRD_FIELDS, self.W21_COMPLETE)
        self.assertEqual(self.g.STATE_FIELDS, self.CURRENT)
        self.assertEqual(self.W21_COMPLETE | frozenset(W18), self.g.PRE_LAST_ITEM_FIELDS)
        self.assertEqual(self.g.STATE_SCHEMAS[:6], (self.CURRENT, self.g.PRE_CALLER_FIELDS,
                                                    self.g.PRE_BOUNCE_ACCURACY_FIELDS, self.g.PRE_COPY_FIELDS,
                                                    self.g.PRE_LAST_ITEM_FIELDS, self.W21_COMPLETE))
        for schema in self.g.STATE_SCHEMAS[5:]:
            with self.subTest(fields=len(schema)):
                self.assertNotIn('crit_third_draws', schema)
                self.assertNotIn(schema | frozenset(W18), self.g.STATE_SCHEMAS[5:])

    def test_w21_w05_and_w13_roots_decode_with_a_zero_copy(self):
        for complete in (self.W21_COMPLETE, self.W05_COMPLETE, self.W13_COMPLETE):
            p = self.w04.packet(complete, pending_residual=[True], residual_tie_draws=[[1, 0, 1, 0, 0, 0, 0, 0]])
            kw = {} if 'party_order' in complete else dict(installations=self.g.FRESH_CONSTRUCTION)
            for lay in (self.w04.layout(complete), dict(self.r._state_layout())):
                with self.subTest(fields=len(complete), layout=len(lay)):
                    state = self.g.decode_state(p, lay, **kw)
                    value = np.asarray(state.crit_third_draws)
                    self.assertEqual((value.shape, value.dtype, value.tolist()), ((1, 2, 6), np.dtype('int32'), ZERO))
                    for name in complete:
                        self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)

    def test_every_older_layout_decodes_with_a_zero_copy(self):
        for fields in self.g.STATE_SCHEMAS[6:]:
            with self.subTest(fields=len(fields)):
                p, lay = self.w04.packet(fields), self.w04.layout(fields)
                if fields == self.g.PRE_TRANSFORM_FIELDS:      # the four-column effect generation
                    p['effect_draws'] = [[row[:4] for row in p['effect_draws'][0]]]
                    lay['effect_draws']['shape'] = [2, 4]
                kw = {} if 'party_order' in fields else dict(installations=self.g.FRESH_CONSTRUCTION)
                state = self.g.decode_state(p, lay, **kw)
                self.assertEqual(np.asarray(state.crit_third_draws).tolist(), ZERO)

    def test_a_historical_focus_energy_bit_refuses(self):
        for fields in (self.W21_COMPLETE, self.W05_COMPLETE, self.W13_COMPLETE, self.w04.W03B_COMPLETE):
            with self.subTest(fields=len(fields)):
                volatile = np.zeros((1, 2, 6), np.uint32);volatile[0, 1, 0] = FOCUS_ENERGY
                p = self.w04.packet(fields, volatile=volatile.tolist())
                kw = {} if 'party_order' in fields else dict(installations=self.g.FRESH_CONSTRUCTION)
                with self.assertRaisesRegex(ValueError, 'FOCUS_ENERGY without a saved crit_third copy'):
                    self.g.decode_state(p, self.w04.layout(fields), **kw)

    def test_historical_party_order_layouts_validate_permutation(self):
        from gpu_engine.party_order import PartyOrderError
        for fields in (self.g.PRE_LAST_ITEM_FIELDS, self.g.PRE_CRIT_THIRD_FIELDS, self.g.PRE_HELD_EXTRA_FIELDS):
            lay = self.w04.layout(fields)
            for label, bad_order in (
                ('duplicate', [[[0, 0, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]]),
                ('active_mismatch', [[[1, 0, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]]),
            ):
                with self.subTest(fields=len(fields), case=label):
                    p = self.w04.packet(fields, party_order=bad_order)
                    with self.assertRaises(PartyOrderError):
                        self.g.decode_state(p, lay)

    def test_a_current_root_round_trips_literally(self):
        from unittest.mock import patch
        volatile = np.zeros((1, 2, 6), np.uint32);volatile[0, 1, 0] = FOCUS_ENERGY      # lawful beside its copy
        p = self.w04.packet(self.CURRENT, pending_residual=[True], crit_third_draws=SAVED, volatile=volatile.tolist())
        with patch.object(self.g, 'restore_state', side_effect=AssertionError('current layout restored')):
            state = self.g.decode_state(p, dict(self.r._state_layout()))
        self.assertEqual(np.asarray(state.crit_third_draws).tolist(), SAVED)
        self.assertEqual(np.asarray(state.crit_third_draws).dtype, np.dtype('int32'))
        self.assertEqual(np.asarray(state.volatile).tolist(), volatile.tolist())

    def test_partial_or_misplaced_copies_refuse(self):
        lay = dict(self.r._state_layout())
        for fields in (self.W13_COMPLETE, self.w04.W03B_COMPLETE, self.w04.PRE_W04):
            with self.subTest(fields=len(fields)):
                p = self.w04.packet(fields | frozenset(W18), crit_third_draws=SAVED)
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    self.g.decode_state(p, lay)
        p = self.w04.packet(self.CURRENT, crit_third_draws=[[[0] * 6]])           # one row only
        with self.assertRaisesRegex(ValueError, 'crit_third_draws'):
            self.g.decode_state(p, lay)
        for complete in (self.W05_COMPLETE, self.W13_COMPLETE):
            bad = copy.deepcopy(self.w04.layout(self.CURRENT))
            bad['crit_third_draws']['dtype'] = 'bool'
            with self.subTest(layout_spec=len(complete)), self.assertRaisesRegex(ValueError, 'crit_third_draws'):
                self.g.decode_state(self.w04.packet(complete), bad)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OrdinaryPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import finite_gameplay_comparison as g, ordinary_panel
        from gpu_engine.state import BattleState
        import test_gpu_engine_gen3_w04_storage as w04
        cls.g, cls.panel, cls.w04 = g, ordinary_panel, w04
        cls.CURRENT = frozenset(BattleState._fields)
        cls.W13_COMPLETE, cls.W05_COMPLETE, cls.W21_COMPLETE = generations(w04, g)

    def test_old_roots_batch_with_a_zero_copy(self):
        for fields in (self.W21_COMPLETE, self.W05_COMPLETE, self.W13_COMPLETE):
            with self.subTest(fields=len(fields)):
                kw = {} if 'party_order' in fields else dict(installations=self.g.FRESH_CONSTRUCTION)
                state = self.panel._batched(self.w04.root(fields), **kw)
                self.assertEqual(np.asarray(state.crit_third_draws).tolist(), ZERO)

    def test_current_root_round_trips(self):
        state = self.panel._batched(self.w04.root(self.CURRENT, crit_third_draws=SAVED[0]))
        self.assertEqual(np.asarray(state.crit_third_draws).tolist(), SAVED)

    def test_copy_on_a_pre_w21_root_refuses(self):
        for fields in (self.W05_COMPLETE, self.W13_COMPLETE, self.w04.W03B_COMPLETE):
            with self.subTest(fields=len(fields)):
                raw = self.w04.root(fields | frozenset(W18), crit_third_draws=SAVED[0])
                with self.assertRaisesRegex(ValueError, 'crit_third copy on a layout from before W21: refused'):
                    self.panel._batched(raw)

    def test_historical_focus_energy_bit_refuses(self):
        for fields in (self.W21_COMPLETE, self.W05_COMPLETE, self.W13_COMPLETE):
            with self.subTest(fields=len(fields)):
                raw = self.w04.root(fields)
                raw['volatile'][0][0] = FOCUS_ENERGY
                kw = {} if 'party_order' in fields else dict(installations=self.g.FRESH_CONSTRUCTION)
                with self.assertRaisesRegex(ValueError, 'FOCUS_ENERGY without a saved crit_third copy'):
                    self.panel._batched(raw, **kw)


class ConditionedFutureTests(unittest.TestCase):
    def test_validator(self):
        from gpu_engine import conditioned_future as cf
        self.assertEqual(cf._saved_crit_third({}), ((0,) * 6,) * 2)
        self.assertEqual(cf._saved_crit_third({'pending_residual': True, cf.SAVED_CRIT_THIRD: SAVED[0]}),
                         tuple(tuple(r) for r in SAVED[0]))
        with self.assertRaisesRegex(ValueError, 'MISSING_SAVED_CRIT_THIRD_BLOCK'):
            cf._saved_crit_third({'pending_residual': True})
        for bad in ([[0] * 6], [[0] * 5] * 2, [[0] * 7] * 2, [[3] + [0] * 5, [0] * 6], [[-1] + [0] * 5, [0] * 6],
                    [[True] + [0] * 5, [0] * 6], [[0.0] * 6] * 2, [0] * 12, 0):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'INVALID_SAVED_CRIT_THIRD_BLOCK'):
                cf._saved_crit_third({'pending_residual': True, cf.SAVED_CRIT_THIRD: bad})

    def test_complete_key_requires_every_keyword(self):
        from gpu_engine import conditioned_future as cf, future_state as mapping
        physical = mapping.CanonicalFuture(
            key=tuple((f'party_order[{s}][{k}]', k) for s in range(2) for k in range(6)), certificate=None)
        args = (physical, (), cf._NO_BLOCK, (0, 0), (0, 0))
        older = dict(saved_residual_ties=(0,) * 8, saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0),
                     saved_lock_fatigue=(0, 0), saved_item_pick=(0, 0), saved_quick_claw=-1,
                     saved_held_extra=((0,) * 15,) * 2, last_item=(0, 0), saved_conversion_type=(0, 0),
                     saved_bounce_accuracy=(0, 0))
        with self.assertRaises(TypeError):
            cf._complete_key(*args, **older)                                      # crit_third missing: no default
        with self.assertRaises(TypeError):
            cf._complete_key(*args, cf._NO_CRIT_THIRD, **older)                   # positional
        with self.assertRaises(TypeError):                                        # W05's keyword is still required
            cf._complete_key(*args, **{k: v for k, v in older.items() if k != 'saved_multihit'},
                             saved_crit_third=cf._NO_CRIT_THIRD)
        a = cf._complete_key(*args, **older, saved_crit_third=cf._NO_CRIT_THIRD)
        b = cf._complete_key(*args, **older, saved_crit_third=((0,) * 6, (0,) * 5 + (2,)))
        self.assertNotEqual(a.key, b.key)
        self.assertIn(('saved.crit_third_draws[1][5]', 2), b.key)
        with self.assertRaises(ValueError):
            cf._complete_key(*args, **older, saved_crit_third=((0,) * 6,))       # partial bank
        self.assertNotIn(cf.SAVED_CRIT_THIRD, cf.CAPSULE_FIELDS)                  # the native wire is unchanged


class RegistryTests(unittest.TestCase):
    def test_finite_law_coordinates(self):
        from gpu_engine import finite_law
        names = [n for n, _ in finite_law.COORDINATES]
        want = [f'crit_third.{s}.{h}' for s in range(2) for h in range(1, 7)]
        self.assertEqual(list(finite_law.CRIT_THIRD_COORDINATES), want)
        self.assertEqual({dict(finite_law.COORDINATES)[name] for name in want}, {3})
        at = names.index('held_extra.1.14') + 1                                   # directly after W21's held_extra
        self.assertEqual(names[at:at + 12], want)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_ordinary_law_registration(self):
        from gpu_engine import ordinary_law
        self.assertEqual(ordinary_law.JAX_ONLY_CHANCE[-6:],
                         ('held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertEqual(ordinary_law.CRIT_THIRD_REFUSAL, 'ORDINARY_NATIVE_CRIT_THIRD_CONSUMER')
        self.assertEqual(len(ordinary_law.CRIT_THIRD_BANK), 12)
        self.assertEqual(ordinary_law.CRIT_THIRD_BANK[0], ('crit_third_draws.0.0', 'crit_third.0.1', 3))
        self.assertEqual(ordinary_law.CRIT_THIRD_BANK[-1], ('crit_third_draws.1.5', 'crit_third.1.6', 3))
        self.assertEqual(ordinary_law.BANK[-16:-4], ordinary_law.CRIT_THIRD_BANK)   # after W21's bank, before W26/W27's
        self.assertFalse([c for _, c, _ in ordinary_law.NATIVE_BANK if c.startswith('crit_third.')])

    def test_suspension_fields(self):
        source = (ROOT / 'gpu_engine' / 'engine_baton_pass_callbacks.py').read_text(encoding='utf-8')
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'SUSPENSION_FIELDS' for t in n.targets))
        fields = ast.literal_eval(node.value)
        self.assertEqual(tuple(fields[-6:]),
                         ('held_extra_draws', 'crit_third_draws', 'conversion_type_draws', 'bounce_accuracy_draws',
                          'caller_pick_draws', 'metronome_draws'))
        self.assertIn("(2,6)if name=='crit_third_draws'", source)

    def test_future_state_field(self):
        from gpu_engine import future_state
        self.assertEqual(future_state.CRIT_THIRD_FIELD, 'crit_third_draws')
        self.assertEqual(future_state.SHAPES['crit_third_draws'], (2, 6))

    def test_table_gate_generation(self):
        from gpu_engine import table_gate
        w26 = ('state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
               'state.last_attacked_move', 'state.last_attacker', 'state.last_used_move', 'state.last_used_type',
               'state.metronome_draws', 'state.mimic_restore', 'state.pp_ups',
               'state.prev_attacked_move', 'state.prev_attacker')
        self.assertEqual(table_gate.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        self.assertEqual(table_gate.V16_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v16')
        self.assertEqual(table_gate.V15_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v15')
        self.assertEqual(table_gate.V14_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v14')
        self.assertEqual(table_gate.V13_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v13')
        self.assertEqual(table_gate.V12_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v12')
        self.assertEqual(table_gate.SNAPSHOT_SCHEMAS[table_gate.V12_SNAPSHOT_SCHEMA].omitted_leaves,
                         tuple(sorted(('state.crit_third_draws', 'state.last_item') + w26)))
        self.assertEqual(table_gate.SNAPSHOT_SCHEMAS[table_gate.V13_SNAPSHOT_SCHEMA].omitted_leaves,
                         tuple(sorted(('state.last_item',) + w26)))
        self.assertIn('state.crit_third_draws', table_gate.ADDED_LEAVES)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_pending_tail_operands(self):
        from gpu_engine import pending_chance, phase_d_tail
        self.assertEqual(phase_d_tail.SAVED_OPERANDS[-5], ('crit_third_draws', 'crit_third'))
        self.assertEqual(pending_chance._Residual._fields[-5], 'crit_third')

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_capsule_readers_accept_the_optional_stream(self):
        from gpu_engine import device_rollout_truth, v5_depth1_provider, v2e_diff
        self.assertIn('crit_third', device_rollout_truth.OPTIONAL_CAPSULE_FIELDS)
        self.assertIn('crit_third', v5_depth1_provider.KEY_DERIVED_CHANCE)
        self.assertEqual(v2e_diff.CUDA_CHANCE_DEFERRED[-5:], ('crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))     # registered CUDA gaps

    def test_simulator_adapter_and_probe(self):
        from gpu_engine import effect_probe as ep
        hooks = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')
        self.assertIn("unknown('CRIT_THIRD_STREAM_ABSENT'", hooks)
        self.assertIn("'crit_third:'+s+':'+(hit-1)", hooks)
        self.assertNotIn('5/16', hooks.replace('There is no 5/16 stand-in', ''))
        self.assertEqual(ep.BOUNDS['crit_third'], 3)
        self.assertEqual(np.shape(ep.DEFAULT_TAPE['crit_third']), (2, 6))
        ep._check_value('crit_third.1.5', 2)
        for field, value in (('crit_third.2.0', 0), ('crit_third.0.6', 0), ('crit_third.0.0', 3), ('crit_third.0', 0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ep._check_value(field, value)
        tape = copy.deepcopy(ep.DEFAULT_TAPE)
        ep._set(tape, 'crit_third.1.2', 0)
        self.assertEqual(tape['crit_third'][1], [1, 1, 0, 1, 1, 1])

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_move_proof_tape_declares_the_stream(self):
        from gpu_engine import move_proof as mp
        self.assertEqual(mp.APPENDED_TAPE_STREAMS[-1], 'crit_third')
        self.assertEqual(mp.DRAWN_AFTER_BANKS, ('crit_third',))                # so W05's seeded bank keeps its values
        self.assertIn('focusenergy', mp.VOLATILE_MAP)
        self.assertIsNone(mp._crit_threshold(dict(category='Physical', damage=None, ohko=False, critRatio=4)))
        self.assertEqual(mp._crit_threshold(dict(category='Physical', damage=None, ohko=False, critRatio=2)), 2)


class PlannerTests(unittest.TestCase):
    def test_both_planners_replace_the_old_refusal(self):
        for module in ('chance_consumers', 'phase_d_chance'):
            text = (ROOT / 'gpu_engine' / f'{module}.py').read_text(encoding='utf-8')
            with self.subTest(module=module):
                self.assertIn('CRIT_RATIO_UNREPRESENTABLE', text)                 # replaced, not deleted
                self.assertIn('def _crit_ratios(', text)
                self.assertIn('def _crit_cuts(', text)
                self.assertNotIn('def _stick(', text)

    def test_conditional_law_refusal_is_named(self):
        from gpu_engine import conditional_law
        self.assertEqual(conditional_law.SAVED_CRIT_THIRD_QUEUED_RATIO_FOUR, 'SAVED_CRIT_THIRD_QUEUED_RATIO_FOUR')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RegressMirrorTests(unittest.TestCase):
    """v2e_regress restates the crit_third law independently. The mixed suspended / live batch itself is covered at the
    step level in tests/test_gpu_engine_gen3_w18.py (SuspendedRatioFourTests, MixedSuspendedStreamsTests)."""

    def test_v2e_regress_restates_the_same_law(self):
        import jax
        from gpu_engine import critical, v2e_regress
        from gpu_engine.state import empty_state
        state = empty_state(2, seed=7)
        split = jax.vmap(lambda k: jax.random.split(k, 2))(state.keys)[:, 1]
        fresh = jax.vmap(lambda k: jax.random.randint(jax.random.fold_in(k, v2e_regress.CRIT_THIRD_SALT), (2, 6), 0, 3))(split)
        self.assertEqual(tuple(fresh.shape), (2, 2, 6))
        np.testing.assert_array_equal(np.asarray(fresh), np.asarray(critical.crit_third_chance(split)))


if __name__ == '__main__':
    unittest.main()
