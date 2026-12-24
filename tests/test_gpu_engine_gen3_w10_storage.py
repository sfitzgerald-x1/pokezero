"""Gen 3 batch W10 (M08: Taunt, Torment, Disable, Imprison, Spite, Grudge) storage. Nothing here was run by its author.

W10 appends three [B,2,6] int32 leaves after wave 6's 103 fields: taunt_counter, disable_counter, disable_move (the
recorded canonical id, 0 = none). The `disabled` slot mask becomes DERIVED from disable_move (P11). W11's two Lock-On
leaves follow, so W10's complete 106-field layout is itself a historical generation. Under test:
- gpu_engine/future_state.py: decode of the three leaves (FIELD_POLICY / NATIVE_PATHS / SHAPES), the round trip of a
  state whose leaves are zero, and the named refusals PARTIAL_RESTRICTION_LAYOUT, INVALID_RESTRICTION_LEAF,
  RESTRICTION_UNREPRESENTED and UNDERIVED_DISABLED_SLOT; bits 20-22 keep the existing UNMAPPED_VOLATILE_BITS refusal;
- gpu_engine/finite_gameplay_comparison.py: the W10 storage generation (PRE_RESTRICTION_FIELDS, RESTRICTION_FIELDS,
  restored_restrictions);
- gpu_engine/table_gate.py: the registered leaves and the snapshot generations v8 (before W10) and v9 (W10 complete);
- gpu_engine/ordinary_panel.py: _batched's W10 layout gate.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HAS_JAX = bool(importlib.util.find_spec('jax'))
W10 = ('taunt_counter', 'disable_counter', 'disable_move')
W11 = ('lock_on_counter', 'lock_on_target')
TORMENT, IMPRISON, GRUDGE = 1 << 20, 1 << 21, 1 << 22


class FutureStateTests(unittest.TestCase):
    """future_state on host records (test_gpu_engine_future_state.fixture and its FAKE native module; no JAX)."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import future_state
        from test_gpu_engine_future_state import FAKE, fixture
        cls.f, cls.FAKE, cls.fixture = future_state, FAKE, staticmethod(fixture)

    def codes(self, data, meta):
        out = self.f.native_input_from_jax(data, None, meta, module=self.FAKE)
        return out, {g.code for g in getattr(out, 'gaps', ())}

    def test_declarations(self):
        f = self.f
        self.assertEqual(f.RESTRICTION_FIELDS, W10)
        for name in W10:
            self.assertEqual(f.SHAPES[name], (2, 6), name)
            self.assertIn(name, f.FIELD_POLICY, name)
            self.assertIn(name, f.NATIVE_PATHS, name)
        self.assertEqual(f.RESTRICTION_MAX, {'taunt_counter': 2, 'disable_counter': 6})
        # Bits 20-22 are not native volatiles: the existing UNMAPPED_VOLATILE_BITS gap refuses them.
        for bit in (TORMENT, IMPRISON, GRUDGE):
            self.assertNotIn(bit, f.VOLATILES)

    def test_zero_leaves_round_trip(self):
        data, meta = self.fixture()
        for name in W10:
            self.assertEqual(data[name], [[0] * 6, [0] * 6], name)
        native, codes = self.codes(data, meta)
        self.assertIsInstance(native, self.f.NativeInput, codes)
        inactive = dict(native.certificate.inactive_addresses)
        for name in W10:
            self.assertEqual(inactive[name], ((0,) * 6,) * 2, name)   # the certificate holds frozen (tuple) leaves
        left = self.f.canonical_jax_future(data, None, meta, certificate=native.certificate)
        right = self.f.canonical_native_future(native.state, native.certificate)
        self.assertEqual(left.key, right.key)

    def test_historical_state_without_the_leaves_maps(self):
        """The complete wave-2 record (neither W10's nor W11's leaves)."""
        data, meta = self.fixture()
        for name in W10 + W11:
            data.pop(name)
        native, codes = self.codes(data, meta)
        self.assertIsInstance(native, self.f.NativeInput, codes)

    def test_partial_layout_refuses(self):
        for missing in W10:
            with self.subTest(missing=missing):
                data, meta = self.fixture()
                data.pop(missing)
                out, codes = self.codes(data, meta)
                self.assertIsInstance(out, self.f.Refused)
                self.assertIn('PARTIAL_RESTRICTION_LAYOUT', codes)

    def test_nonzero_and_invalid_values_refuse_by_name(self):
        for name, value, code in (('taunt_counter', 1, 'RESTRICTION_UNREPRESENTED'),
                                  ('disable_counter', 3, 'RESTRICTION_UNREPRESENTED'),
                                  ('disable_move', 1, 'RESTRICTION_UNREPRESENTED'),
                                  ('taunt_counter', 3, 'INVALID_RESTRICTION_LEAF'),
                                  ('disable_counter', 7, 'INVALID_RESTRICTION_LEAF'),
                                  ('disable_move', -1, 'INVALID_RESTRICTION_LEAF'),
                                  ('taunt_counter', True, 'INVALID_RESTRICTION_LEAF')):
            with self.subTest(name=name, value=value):
                data, meta = self.fixture()
                data[name][1][2] = value
                out, codes = self.codes(data, meta)
                self.assertIsInstance(out, self.f.Refused)
                self.assertIn(code, codes)

    def test_underived_disabled_slot_refuses(self):
        data, meta = self.fixture()
        data['disabled'][0][0][1] = True                 # a disabled slot with disable_move 0 (P11)
        out, codes = self.codes(data, meta)
        self.assertIsInstance(out, self.f.Refused)
        self.assertIn('UNDERIVED_DISABLED_SLOT', codes)

    def test_restriction_bits_keep_the_unmapped_refusal(self):
        for bit in (TORMENT, IMPRISON, GRUDGE):
            with self.subTest(bit=bit):
                data, meta = self.fixture()
                data['volatile'][1][0] = bit
                out, codes = self.codes(data, meta)
                self.assertIsInstance(out, self.f.Refused)
                self.assertIn('UNMAPPED_VOLATILE_BITS', codes)


class GameplayStorageTests(unittest.TestCase):
    def test_generation_constants(self):
        from gpu_engine import finite_gameplay_comparison as g
        self.assertEqual(g.RESTRICTION_FIELDS, W10)
        self.assertEqual(g.PRE_RESTRICTION_FIELDS, g.PRE_ITEM_PICK_FIELDS | frozenset(g.ITEM_PICK_FIELDS))
        # W10's complete layout is the generation before W11's, which is before W17's, before W21's, before W18's.
        self.assertEqual(g.PRE_LOCK_ON_FIELDS, g.PRE_RESTRICTION_FIELDS | frozenset(W10))
        self.assertEqual(g.PRE_PARTY_ORDER_FIELDS, g.PRE_LOCK_ON_FIELDS | frozenset(W11))
        self.assertEqual(g.PRE_HELD_EXTRA_FIELDS, g.PRE_PARTY_ORDER_FIELDS | frozenset(g.W17_FIELDS))
        self.assertEqual(g.PRE_CRIT_THIRD_FIELDS, g.PRE_HELD_EXTRA_FIELDS | frozenset(g.HELD_EXTRA_FIELDS))
        self.assertEqual(g.PRE_LAST_ITEM_FIELDS, g.PRE_CRIT_THIRD_FIELDS | frozenset(g.CRIT_THIRD_FIELDS))
        self.assertEqual(g.PRE_COPY_FIELDS, g.PRE_LAST_ITEM_FIELDS | frozenset(g.LAST_ITEM_FIELDS))
        self.assertEqual(g.PRE_BOUNCE_ACCURACY_FIELDS, g.PRE_COPY_FIELDS | frozenset(g.COPY_FIELDS))
        self.assertEqual(g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS | frozenset(g.BOUNCE_ACCURACY_FIELDS))
        self.assertEqual(g.STATE_FIELDS, g.PRE_CALLER_FIELDS | frozenset(g.CALLER_FIELDS))
        self.assertEqual(g.STATE_SCHEMAS[8:10], (g.PRE_LOCK_ON_FIELDS, g.PRE_RESTRICTION_FIELDS))
        self.assertEqual(g.RESTRICTION_BITS, TORMENT | IMPRISON | GRUDGE)

    def test_restored_restrictions_zero_fill_and_refusals(self):
        import numpy as np
        from gpu_engine import finite_gameplay_comparison as g
        quiet = {'disabled': np.zeros((1, 2, 6, 4), bool), 'volatile': np.zeros((1, 2, 6), np.uint32)}
        out = g.restored_restrictions(quiet)
        self.assertEqual(sorted(out), sorted(W10))
        for name in W10:
            self.assertEqual((out[name].shape, out[name].dtype, out[name].any()), ((1, 2, 6), np.dtype('int32'), False))
        disabled = dict(quiet, disabled=quiet['disabled'].copy());disabled['disabled'][0, 1, 3, 2] = True
        with self.assertRaisesRegex(ValueError, 'historical disabled slot'):
            g.restored_restrictions(disabled)
        for bit in (TORMENT, IMPRISON, GRUDGE):
            volatile = dict(quiet, volatile=quiet['volatile'].copy());volatile['volatile'][0, 0, 4] = bit
            with self.subTest(bit=bit), self.assertRaisesRegex(ValueError, 'torment/imprison/grudge'):
                g.restored_restrictions(volatile)


class TableGateTests(unittest.TestCase):
    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_leaves_and_generations(self):
        from gpu_engine import table_gate as G
        w10, w11 = ({f'state.{name}' for name in names} for names in (W10, W11))
        w17 = {'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.party_order'}
        w21 = {'state.quick_claw_draw', 'state.held_extra_draws'}
        w18 = {'state.crit_third_draws'}
        w24 = {'state.last_item'}
        w26 = {'state.mimic_restore', 'state.pp_ups', 'state.last_used_move', 'state.last_used_type', 'state.conversion_type_draws'}
        w27 = {'state.bounce_accuracy_draws'}
        w25 = {'state.last_attacked_move', 'state.last_attacker', 'state.prev_attacked_move', 'state.prev_attacker',
               'state.caller_pick_draws', 'state.metronome_draws'}
        for name in W10:
            spec = G.get_added_leaf(f'state.{name}')
            self.assertEqual((spec.shape_suffix, spec.dtype, spec.fill), ((2, 6), 'int32', 0), name)
        self.assertEqual(G.V8_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v8')
        self.assertEqual(G.V9_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v9')
        self.assertEqual(G.V10_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v10')
        self.assertEqual(G.V11_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v11')
        self.assertEqual(G.V12_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v12')
        self.assertEqual(G.V13_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v13')
        self.assertEqual(G.V14_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v14')
        self.assertEqual(G.V15_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v15')
        self.assertEqual(G.V16_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v16')
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        # v8 is wave 6 complete; v9 W10; v10 wave 7; v11 W17; v12 W21; v13 W18; v14 W24; v15 W26; v16 W27; v17 W25 (current).
        self.assertEqual(G.get_snapshot_schema(G.V8_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w10 | w11 | w17 | w21 | w18 | w24 | w26 | w27 | w25)))
        self.assertEqual(G.get_snapshot_schema(G.V9_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w11 | w17 | w21 | w18 | w24 | w26 | w27 | w25)))
        self.assertEqual(G.get_snapshot_schema(G.V10_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w17 | w21 | w18 | w24 | w26 | w27 | w25)))
        self.assertEqual(G.get_snapshot_schema(G.V11_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w21 | w18 | w24 | w26 | w27 | w25)))
        self.assertEqual(G.get_snapshot_schema(G.V12_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w18 | w24 | w26 | w27 | w25)))
        self.assertEqual(G.get_snapshot_schema(G.V13_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w24 | w26 | w27 | w25)))
        self.assertEqual(G.get_snapshot_schema(G.V14_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w26 | w27 | w25)))
        self.assertEqual(G.get_snapshot_schema(G.V15_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w27 | w25)))
        self.assertEqual(G.get_snapshot_schema(G.V16_SNAPSHOT_SCHEMA).omitted_leaves, tuple(sorted(w25)))
        self.assertEqual(G.get_snapshot_schema(G.CURRENT_SNAPSHOT_SCHEMA).omitted_leaves, ())
        for older in (G.LEGACY_SNAPSHOT_SCHEMA, G.V2_SNAPSHOT_SCHEMA, G.V3_SNAPSHOT_SCHEMA, G.V4_SNAPSHOT_SCHEMA,
                      G.V5_SNAPSHOT_SCHEMA, G.V6_SNAPSHOT_SCHEMA, G.V7_SNAPSHOT_SCHEMA):
            self.assertLessEqual(w10, set(G.get_snapshot_schema(older).omitted_leaves), older)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_historical_snapshot_needing_a_real_value_refuses(self):
        from types import SimpleNamespace
        import numpy as np
        from gpu_engine import table_gate as G
        omitted = frozenset(f'state.{name}' for name in W10)
        quiet = SimpleNamespace(disabled=np.zeros((1, 2, 6, 4), bool), volatile=np.zeros((1, 2, 6), np.uint32))
        G._refuse_unrepresentable_restrictions(quiet, omitted, 0)                    # control: zero-fill is exact
        G._refuse_unrepresentable_restrictions(
            SimpleNamespace(disabled=np.ones((1, 2, 6, 4), bool), volatile=quiet.volatile), frozenset(), 0)  # current
        with self.assertRaisesRegex(G.Refused, 'disabled slot'):
            G._refuse_unrepresentable_restrictions(
                SimpleNamespace(disabled=np.ones((1, 2, 6, 4), bool), volatile=quiet.volatile), omitted, 3)
        with self.assertRaisesRegex(G.Refused, 'torment/imprison/grudge'):
            G._refuse_unrepresentable_restrictions(
                SimpleNamespace(disabled=quiet.disabled, volatile=np.full((1, 2, 6), GRUDGE, np.uint32)), omitted, 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OrdinaryPanelTests(unittest.TestCase):
    def raw(self, drop=(), **overrides):
        import numpy as np
        from gpu_engine.state import empty_state
        d = {k: np.asarray(v)[0].tolist() for k, v in empty_state(1, seed=7)._asdict().items() if k not in drop}
        d.update(overrides)
        return d

    def test_current_root_keeps_its_leaves(self):
        import numpy as np
        from gpu_engine import ordinary_panel
        move = [[0] * 6, [3, 0, 0, 0, 0, 0]]
        disabled = [[[False] * 4 for _ in range(6)] for _ in range(2)];disabled[1][0][1] = True
        state = ordinary_panel._batched(self.raw(disable_move=move, disable_counter=[[0] * 6, [2, 0, 0, 0, 0, 0]],
                                                 disabled=disabled))
        self.assertEqual(np.asarray(state.disable_move).tolist(), [move])
        self.assertEqual(np.asarray(state.disable_move).dtype, np.int32)

    def test_wave2_root_zero_fills_and_partial_refuses(self):
        import numpy as np
        from gpu_engine import finite_gameplay_comparison as g, ordinary_panel
        later = (g.W17_FIELDS + g.HELD_EXTRA_FIELDS + g.CRIT_THIRD_FIELDS
                 + g.LAST_ITEM_FIELDS + g.COPY_FIELDS + g.BOUNCE_ACCURACY_FIELDS + g.CALLER_FIELDS)
        state = ordinary_panel._batched(self.raw(drop=W10 + W11 + later), installations=g.FRESH_CONSTRUCTION)
        for name in W10:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), [[[0] * 6] * 2], name)
        with self.assertRaisesRegex(ValueError, 'partial restriction layout'):
            ordinary_panel._batched(self.raw(drop=('taunt_counter',)))
        with self.assertRaisesRegex(ValueError, 'delayed-attack leaves on a layout from before W05'):
            ordinary_panel._batched(self.raw(drop=('multihit_draws',) + W11 + later))
        with self.assertRaisesRegex(ValueError, 'restriction leaves on a layout from before W19'):
            ordinary_panel._batched(self.raw(drop=('nature', 'item_pick_draws') + W11 + later))
        volatile = [[0] * 6, [TORMENT, 0, 0, 0, 0, 0]]
        with self.assertRaisesRegex(ValueError, 'torment/imprison/grudge'):
            ordinary_panel._batched(self.raw(drop=W10 + W11 + later, volatile=volatile),
                                    installations=g.FRESH_CONSTRUCTION)


if __name__ == '__main__':
    unittest.main()
