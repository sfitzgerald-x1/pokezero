"""Gen 3 batch W03b amendment: saved-state compatibility for the saved random_power copy.

W03b appends random_power_draws ([B,2] int32, the one saved suspended-turn copy of ChanceInputs.random_power, zero when
the turn is not suspended) to BattleState, after W04's four side-condition counters. Saved storage made before W03b lacks
it. The three storage readers (finite_gameplay_comparison.decode_state / restore_state, ordinary_panel._batched and
finite_stream_comparison_saved.compare_saved) must:
- decode every recognised pre-W03b layout with the copy zero (exact: no engine before W03b dispatched Psywave, the copy's
  only reader, so no saved turn could queue one);
- pass a current layout (the copy included) through unchanged;
- refuse a root that carries the copy on an older layout (the leaf with a schema that never had it).

The field lists are written out locally (CURRENT from BattleState, the W03b and W04 leaves by name), not read from the
module under test, so that before this amendment the current-layout case fails for the reason it addresses: the module's
STATE_FIELDS lacked random_power_draws, so a current packet matched no accepted schema.

Gen 3 wave 2 (W05) appends multihit_draws after W13's residual_tie_draws. The complete W13 layout (83 fields) becomes
a fixed historical generation, and it carries the copy too; the W05 layout (84 fields) is that plus multihit_draws. Gen 3
wave 3 appends W08's five leaves (89) and W12's action count (90); wave 4 (W16) appends stockpile_layers (91); wave 5
(W06) appends its ten M03 lock leaves (101); wave 6 (W19) appends nature and item_pick_draws (103); wave 7 appends
W10's three restriction leaves (106) and W11's Lock-On pair (108); W17 appends the two Fury Cutter leaves and
party_order (111); W21 appends quick_claw_draw and held_extra_draws (113); W18 (wave 9) appends crit_third_draws (114);
W24 (wave 10) appends last_item (115); W26 (wave 11) appends its five copy/conversion leaves (120); W27 (wave 12)
appends bounce_accuracy_draws (121); and W25 (wave 13) appends six caller leaves (127 fields, current), so every
historical decode before W17 states its proven fresh construction.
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
from gpu_engine import finite_stream_comparison_saved as saved  # noqa: E402
from gpu_engine import ordinary_panel  # noqa: E402
from gpu_engine.state import BattleState  # noqa: E402
import test_gpu_engine_gen3_w04_storage as w04  # noqa: E402

W03B = ('random_power_draws',)
W04 = ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter')
W13 = ('residual_tie_draws',)
W05 = ('multihit_draws',)
W08 = ('future_counter', 'future_move', 'future_damage', 'future_source', 'delayed_accuracy_draws')
W12 = ('active_move_actions',)
W16 = ('stockpile_layers',)
W19 = ('nature', 'item_pick_draws')
W17 = ('fury_cutter_mult', 'fury_cutter_turns', 'party_order')
W21 = ('quick_claw_draw', 'held_extra_draws')
W18 = ('crit_third_draws',)
W24 = ('last_item',)
W26 = ('mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws')
W27 = ('bounce_accuracy_draws',)
CURRENT = frozenset(BattleState._fields)
# Fixed historical generations (wave-1 round-2 verdict, inherited guard omissions), never "today's tree minus one leaf":
# the complete pre-W04 layout is the literal field list pinned in tests/test_gpu_engine_gen3_w04_storage.py
# (PRE_W04_ORDER, written out from the pre-W04 tree); each later generation adds exactly its named leaves.
PRE_W04 = w04.PRE_W04                                # the complete layout before W04
PRE_W03B = PRE_W04 | frozenset(W04)                  # the complete W04 layout (= the complete layout before W03b)
W03B_COMPLETE = PRE_W03B | frozenset(W03B)           # the complete W03b layout (= the complete layout before W13)
W13_COMPLETE = W03B_COMPLETE | frozenset(W13)        # the complete W13 layout (= the complete layout before W05)
W05_COMPLETE = W13_COMPLETE | frozenset(W05)         # the complete W05 layout (= the complete layout before W08)
W08_COMPLETE = W05_COMPLETE | frozenset(W08)         # the complete W08 layout (= the complete layout before W12)
W12_COMPLETE = W08_COMPLETE | frozenset(W12)         # the complete W12 layout (= the complete layout before W16)
W16_COMPLETE = W12_COMPLETE | frozenset(W16)         # the complete Wave 4 layout (= the complete layout before W06)
W06 = w04.W06                                        # Gen 3 batch W06's ten lock leaves
W06_COMPLETE = W16_COMPLETE | frozenset(W06)         # the complete Wave 5 layout (= the complete layout before W19)
W19_COMPLETE = W06_COMPLETE | frozenset(W19)         # the complete Wave 6 layout (= the complete layout before W10)
W10 = ('taunt_counter', 'disable_counter', 'disable_move')
W11 = ('lock_on_counter', 'lock_on_target')
W10_COMPLETE = W19_COMPLETE | frozenset(W10)         # the complete W10 layout (= the complete layout before W11)
W11_COMPLETE = W10_COMPLETE | frozenset(W11)         # the complete Wave 7 layout (= the complete layout before W17)
W17_COMPLETE = W11_COMPLETE | frozenset(W17)         # the complete W17 layout (= the complete layout before W21)
W21_COMPLETE = W17_COMPLETE | frozenset(W21)         # the complete W21 layout (= the complete layout before W18)
W18_COMPLETE = W21_COMPLETE | frozenset(W18)         # the complete W18 layout (= the complete layout before W24)
W24_COMPLETE = W18_COMPLETE | frozenset(W24)         # the complete W24 layout (= the complete layout before W26)
W26_COMPLETE = W24_COMPLETE | frozenset(W26)         # the complete W26 layout (= the complete layout before W27)
W27_COMPLETE = W26_COMPLETE | frozenset(W27)         # the complete W27 layout (= the complete layout before W25)
W25 = ('last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker', 'caller_pick_draws', 'metronome_draws')
assert w04.W04 == W04 and w04.W03B == W03B and w04.W13 == W13 and w04.W05 == W05
assert w04.W04_COMPLETE == PRE_W03B and w04.W03B_COMPLETE == W03B_COMPLETE
assert w04.W13_COMPLETE == W13_COMPLETE and w04.W05_COMPLETE == W05_COMPLETE
LIVE_W04 = {'reflect_counter': [[5, 0]], 'light_screen_counter': [[0, 3]], 'safeguard_counter': [[1, 4]],
            'mist_counter': [[2, 2]]}
SAVED = [[1234, 30299]]

packet, layout, root = w04.packet, w04.layout, w04.root


def assert_zero_copy(case, state):
    value = np.asarray(state.random_power_draws)
    case.assertEqual((value.shape, value.dtype, value.tolist()), ((1, 2), np.dtype('int32'), [[0, 0]]))


class SchemaDeclarationTests(unittest.TestCase):
    def test_pre_and_current_schemas_are_declared(self):
        self.assertEqual(g.RANDOM_POWER_FIELDS, W03B)
        self.assertTrue(set(W03B) <= CURRENT)
        self.assertEqual(g.STATE_FIELDS, CURRENT)
        self.assertEqual(g.PRE_RANDOM_POWER_FIELDS, PRE_W03B)
        self.assertEqual(g.PRE_RESIDUAL_TIES_FIELDS, W03B_COMPLETE)
        self.assertEqual(g.PRE_SIDE_CONDITION_FIELDS, PRE_W04)
        self.assertEqual(g.MULTIHIT_FIELDS, W05)
        self.assertEqual(g.PRE_MULTIHIT_FIELDS, W13_COMPLETE)
        self.assertEqual((g.FUTURE_ATTACK_FIELDS, g.ACTIVE_MOVE_ACTIONS_FIELDS, g.STOCKPILE_FIELDS, g.LOCK_FIELDS,
                          g.ITEM_PICK_FIELDS, g.RESTRICTION_FIELDS, g.LOCK_ON_FIELDS, g.W17_FIELDS, g.HELD_EXTRA_FIELDS,
                          g.CRIT_THIRD_FIELDS, g.LAST_ITEM_FIELDS, g.COPY_FIELDS, g.BOUNCE_ACCURACY_FIELDS,
                          g.CALLER_FIELDS),
                         (W08, W12, W16, W06, W19, W10, W11, W17, W21, W18, W24, W26, W27, W25))
        self.assertEqual((g.PRE_FUTURE_ATTACK_FIELDS, g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS, g.PRE_STOCKPILE_FIELDS,
                          g.PRE_LOCK_FIELDS, g.PRE_ITEM_PICK_FIELDS, g.PRE_RESTRICTION_FIELDS, g.PRE_LOCK_ON_FIELDS,
                          g.PRE_PARTY_ORDER_FIELDS, g.PRE_HELD_EXTRA_FIELDS, g.PRE_CRIT_THIRD_FIELDS,
                          g.PRE_LAST_ITEM_FIELDS, g.PRE_COPY_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS,
                          g.PRE_CALLER_FIELDS),
                         (W05_COMPLETE, W08_COMPLETE, W12_COMPLETE, W16_COMPLETE, W06_COMPLETE, W19_COMPLETE,
                          W10_COMPLETE, W11_COMPLETE, W17_COMPLETE, W21_COMPLETE, W18_COMPLETE, W24_COMPLETE,
                          W26_COMPLETE, W27_COMPLETE))
        # Newest first: current (W25), W27, W26, W24, W18, W21, W17, W11, W10, W19, W06, W16, W12, W08, W05, W13, W03b, W04 and pre-W04.
        self.assertEqual(g.STATE_SCHEMAS[:19], (CURRENT, W27_COMPLETE, W26_COMPLETE, W24_COMPLETE, W18_COMPLETE,
                                                W21_COMPLETE, W17_COMPLETE, W11_COMPLETE, W10_COMPLETE, W19_COMPLETE,
                                                W06_COMPLETE, W16_COMPLETE, W12_COMPLETE, W08_COMPLETE, W05_COMPLETE,
                                                W13_COMPLETE, W03B_COMPLETE, PRE_W03B, PRE_W04))
        # The complete W03b layout is a genuine historical generation, distinct from the current one (W13 appended
        # its saved residual_ties copy after it), so it cannot stand in for "current".
        self.assertNotEqual(W03B_COMPLETE, CURRENT)
        self.assertTrue(W03B_COMPLETE | frozenset(W13) <= CURRENT)
        self.assertNotIn('residual_tie_draws', W03B_COMPLETE)
        # The complete W13 layout is likewise a historical generation: W05 appended its saved multihit copy after it.
        self.assertNotEqual(W13_COMPLETE, CURRENT)
        self.assertEqual(W13_COMPLETE | frozenset(W05) | frozenset(W08) | frozenset(W12) | frozenset(W16) | frozenset(W06) | frozenset(W19) | frozenset(W10) | frozenset(W11) | frozenset(W17) | frozenset(W21) | frozenset(W18) | frozenset(W24) | frozenset(W26) | frozenset(W27) | frozenset(W25), CURRENT)
        self.assertEqual(W27_COMPLETE | frozenset(W25), CURRENT)

    def test_the_complete_w13_layout_is_a_historical_generation_without_the_multihit_copy(self):
        """W05's saved multihit copy is carried by the W05 layout and the wave-3..wave-13 layouts after it."""
        self.assertEqual((len(W13_COMPLETE), len(W05_COMPLETE), len(W08_COMPLETE), len(W12_COMPLETE), len(W16_COMPLETE),
                          len(W06_COMPLETE), len(W19_COMPLETE), len(W10_COMPLETE), len(W11_COMPLETE), len(W17_COMPLETE),
                          len(W21_COMPLETE), len(W18_COMPLETE), len(W24_COMPLETE), len(W26_COMPLETE), len(W27_COMPLETE),
                          len(CURRENT)),
                         (83, 84, 89, 90, 91, 101, 103, 106, 108, 111, 113, 114, 115, 120, 121, 127))
        self.assertEqual(BattleState._fields[83:], W05 + W08 + W12 + W16 + W06 + W19 + W10 + W11 + W17 + W21 + W18 + W24 + W26 + W27 + W25)
        self.assertEqual(W05_COMPLETE - frozenset(W05), W13_COMPLETE)
        self.assertEqual(CURRENT - frozenset(W25), W27_COMPLETE)
        self.assertNotIn('multihit_draws', W13_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[15], W13_COMPLETE)
        carriers = [schema for schema in g.STATE_SCHEMAS if 'multihit_draws' in schema]
        self.assertEqual(carriers, [CURRENT, W27_COMPLETE, W26_COMPLETE, W24_COMPLETE, W18_COMPLETE, W21_COMPLETE,
                                    W17_COMPLETE, W11_COMPLETE, W10_COMPLETE, W19_COMPLETE, W06_COMPLETE, W16_COMPLETE,
                                    W12_COMPLETE, W08_COMPLETE, W05_COMPLETE])
        self.assertEqual([schema for schema in g.STATE_SCHEMAS if W27[0] in schema], [CURRENT, W27_COMPLETE])
        # W25's six leaves are carried by the current layout only, all or none.
        for schema in g.STATE_SCHEMAS[1:]:
            with self.subTest(fields=len(schema)):
                self.assertFalse(schema & frozenset(W25))
        for name in W25:
            self.assertNotIn(CURRENT - {name}, g.STATE_SCHEMAS)
            self.assertNotIn(W27_COMPLETE | {name}, g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[2:]:
            with self.subTest(w25_on_older=len(schema)):
                self.assertNotIn(schema | frozenset(W25), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[15:]:
            with self.subTest(fields=len(schema)):
                self.assertNotIn('multihit_draws', schema)
        for schema in g.STATE_SCHEMAS[3:]:
            with self.subTest(w27_on_older=len(schema)):
                self.assertNotIn(schema | frozenset(W27), g.STATE_SCHEMAS)
        for leaf in W21:
            self.assertEqual([schema for schema in g.STATE_SCHEMAS if leaf in schema],
                             [CURRENT, W27_COMPLETE, W26_COMPLETE, W24_COMPLETE, W18_COMPLETE, W21_COMPLETE])
            self.assertNotIn(CURRENT - {leaf}, g.STATE_SCHEMAS)      # both or none
        # The multihit copy on any generation older than the complete W13 layout is not a registered schema (only the
        # complete W13 layout plus the copy, which is the complete W05 layout, is).
        for schema in g.STATE_SCHEMAS[16:]:
            with self.subTest(fields=len(schema)):
                self.assertNotIn(schema | frozenset(W05), g.STATE_SCHEMAS)
        # W05's copy on the complete W03b layout without W13's copy (a skipped generation) is not a schema either.
        self.assertNotIn(W03B_COMPLETE | frozenset(W05), g.STATE_SCHEMAS)
        # W19's leaves on the complete W13 or W03b layout without W05's copy (a skipped generation) are not a schema.
        self.assertNotIn(W13_COMPLETE | frozenset(W19), g.STATE_SCHEMAS)
        self.assertNotIn(W03B_COMPLETE | frozenset(W19), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(W18_COMPLETE) + 1:]:
            with self.subTest(w24_on_older=len(schema)):
                self.assertNotIn(schema | frozenset(W24), g.STATE_SCHEMAS)

    def test_the_complete_w12_layout_is_a_historical_generation_without_the_stockpile_layers(self):
        """Gen 3 wave 4 (W16): stockpile_layers is carried by the wave-4 and later layouts only; on any generation older
        than the complete W12 layout (a skipped generation) it is no schema."""
        self.assertEqual(g.STOCKPILE_FIELDS, W16)
        self.assertEqual(g.STATE_SCHEMAS[12], W12_COMPLETE)
        self.assertEqual([schema for schema in g.STATE_SCHEMAS if 'stockpile_layers' in schema],
                         [CURRENT, W27_COMPLETE, W26_COMPLETE, W24_COMPLETE, W18_COMPLETE, W21_COMPLETE, W17_COMPLETE,
                          W11_COMPLETE, W10_COMPLETE, W19_COMPLETE, W06_COMPLETE, W16_COMPLETE])
        for schema in g.STATE_SCHEMAS[13:]:
            with self.subTest(fields=len(schema)):
                self.assertNotIn(schema | frozenset(W16), g.STATE_SCHEMAS)

    def test_the_complete_w24_layout_is_a_historical_generation_without_the_w26_leaves(self):
        """Gen 3 batch W26: its five leaves are carried from the complete W26 layout on, all or none."""
        self.assertEqual(len(W26_COMPLETE), 120)
        self.assertEqual(BattleState._fields[115:120], W26)
        self.assertEqual(W26_COMPLETE - frozenset(W26), W24_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[3], W24_COMPLETE)
        for schema in g.STATE_SCHEMAS[3:]:
            with self.subTest(fields=len(schema)):
                self.assertFalse(set(W26) & schema)
        # Never on a skipped generation, and never partially.
        for schema in g.STATE_SCHEMAS[4:]:
            with self.subTest(skipped=len(schema)):
                self.assertNotIn(schema | frozenset(W26), g.STATE_SCHEMAS)
        for name in W26:
            with self.subTest(leaf=name):
                self.assertNotIn(CURRENT - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(W26_COMPLETE - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(W24_COMPLETE | {name}, g.STATE_SCHEMAS)

    def test_no_older_schema_carries_the_copy(self):
        """Exactly the generations from W03b on carry the copy: current (W25) and W27, W26, W24, W18, W21, W17, W11, W10,
        W19, W06, W16, W12, W08, W05, W13 and W03b. Every generation before W03b lacks it."""
        carriers = [schema for schema in g.STATE_SCHEMAS if 'random_power_draws' in schema]
        self.assertEqual(carriers, [CURRENT, W27_COMPLETE, W26_COMPLETE, W24_COMPLETE, W18_COMPLETE, W21_COMPLETE,
                                    W17_COMPLETE, W11_COMPLETE, W10_COMPLETE, W19_COMPLETE, W06_COMPLETE, W16_COMPLETE,
                                    W12_COMPLETE, W08_COMPLETE, W05_COMPLETE, W13_COMPLETE, W03B_COMPLETE])
        for schema in g.STATE_SCHEMAS:
            with self.subTest(fields=len(schema)):
                self.assertEqual('random_power_draws' in schema, W03B_COMPLETE <= schema)
        older = g.STATE_SCHEMAS[17:]
        # Every schema older than the complete W03b layout lacks the copy.
        for schema in older:
            with self.subTest(fields=len(schema)):
                self.assertNotIn('random_power_draws', schema)
        # The copy added to the complete W04 layout is, by construction, the complete W03b layout: the oldest
        # registered schema allowed to carry it. (It is STATE_SCHEMAS[16], so it is excluded from the check below, not
        # exempted from it.)
        self.assertEqual(older[0], PRE_W03B)
        self.assertEqual(PRE_W03B | frozenset(W03B), W03B_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[16], W03B_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[15], W13_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[14], W05_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[13], W08_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[12], W12_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[11], W16_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[10], W06_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[9], W19_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[8], W10_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[7], W11_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[6], W17_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[5], W21_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[4], W18_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[3], W24_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[2], W26_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[1], W27_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[0], CURRENT)
        # Every schema older than the complete W04 layout, given the copy, is not a registered schema, so the readers'
        # schema gate (finite_gameplay_comparison._state_values: `fields not in STATE_SCHEMAS`) refuses it, not decodes.
        before_w04 = older[1:]
        self.assertTrue(before_w04)
        for schema in before_w04:
            with self.subTest(fields=len(schema)):
                self.assertNotIn(schema | frozenset(W03B), g.STATE_SCHEMAS)
                # ... nor with W13's later copy added as well.
                self.assertNotIn(schema | frozenset(W03B) | frozenset(W13), g.STATE_SCHEMAS)
                # ... nor with every later leaf (W05's and W19's) added as well.
                self.assertNotIn(schema | frozenset(W03B + W13 + W05 + W19), g.STATE_SCHEMAS)
        # W13's copy on the complete W04 layout without W03b's copy (a skipped generation) is not a schema.
        self.assertNotIn(PRE_W03B | frozenset(W13), g.STATE_SCHEMAS)


class DecodeStateTests(unittest.TestCase):
    def test_an_old_pre_w03b_root_decodes_with_a_zero_copy(self):
        p = packet(PRE_W03B, hp=[[[123] * 6] * 2], pending_residual=[True], shed_skin_draws=[[17, 83]], **LIVE_W04)
        for lay in (layout(PRE_W03B), dict(r._state_layout())):
            with self.subTest(layout=len(lay)):
                state = g.decode_state(p, lay, installations=g.FRESH_CONSTRUCTION)
                self.assertIsInstance(state, BattleState)
                assert_zero_copy(self, state)
                for name in PRE_W03B:      # every stored leaf, the W04 counters included, is kept literally
                    self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)

    def test_older_layouts_also_decode_with_a_zero_copy(self):
        for fields in (g.PRE_SIDE_CONDITION_FIELDS, g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS):
            with self.subTest(fields=len(fields)):
                assert_zero_copy(self, g.decode_state(packet(fields), layout(fields),
                                                      installations=g.FRESH_CONSTRUCTION))

    def test_restore_state_fills_only_the_copy_on_the_w04_layout(self):
        values, old = g._state_values(packet(PRE_W03B, **LIVE_W04), layout(PRE_W03B))
        self.assertTrue(old)
        state = g.restore_state(values, installations=g.FRESH_CONSTRUCTION)
        assert_zero_copy(self, state)
        for name in W04:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), LIVE_W04[name], name)

    def test_a_complete_w03b_root_keeps_its_copy_literally(self):
        """The complete W03b layout (a historical generation, not the current one) carries the copy: it decodes through
        restoration with the stored copy kept literally and only the later saved copies (W13's residual_ties, W05's
        multihit) zero-filled."""
        p = packet(W03B_COMPLETE, pending_residual=[True], random_power_draws=SAVED, **LIVE_W04)
        for lay in (layout(W03B_COMPLETE), dict(r._state_layout())):
            with self.subTest(layout=len(lay)):
                with patch.object(g, 'restore_state', wraps=g.restore_state) as restore:
                    state = g.decode_state(p, lay, installations=g.FRESH_CONSTRUCTION)
                self.assertEqual(restore.call_count, 1)
                value = np.asarray(state.random_power_draws)
                self.assertEqual((value.dtype, value.tolist()), (np.dtype('int32'), SAVED))
                ties = np.asarray(state.residual_tie_draws)
                self.assertEqual((ties.shape, ties.dtype, ties.tolist()), ((1, 8), np.dtype('int32'), [[0] * 8]))
                for name in W03B_COMPLETE:
                    self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)

    def test_a_current_root_round_trips_without_restoration(self):
        p = packet(CURRENT, hp=[[[77] * 6] * 2], pending_residual=[True], random_power_draws=SAVED, **LIVE_W04)
        with patch.object(g, 'restore_state', side_effect=AssertionError('current layout restored')):
            state = g.decode_state(p, dict(r._state_layout()))
        for name in CURRENT:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)
        self.assertEqual(np.asarray(state.random_power_draws).dtype, np.dtype('int32'))

    def test_the_copy_on_an_old_schema_is_refused(self):
        lay = dict(r._state_layout())
        for fields in (PRE_W04, g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS):
            with self.subTest(fields=len(fields)):
                p = packet(fields | frozenset(W03B), random_power_draws=SAVED)
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(p, lay)
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(p, layout(fields | frozenset(W03B)))

    def test_restore_state_refuses_the_current_layout_and_a_copy_on_an_old_one(self):
        values, _ = g._state_values(packet(CURRENT), layout(CURRENT))
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.restore_state(values)
        values, _ = g._state_values(packet(PRE_W04), layout(PRE_W04))
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.restore_state(dict(values, random_power_draws=np.zeros((1, 2), np.int32)))

    def test_a_historical_layout_spec_for_the_copy_is_still_checked(self):
        bad = copy.deepcopy(layout(CURRENT))
        bad['random_power_draws']['dtype'] = 'bool'
        with self.assertRaisesRegex(ValueError, 'random_power_draws'):
            g.decode_state(packet(PRE_W03B), bad)
        bad = copy.deepcopy(layout(CURRENT))
        bad['random_power_draws']['shape'] = [2, 6]
        with self.assertRaisesRegex(ValueError, 'random_power_draws'):
            g.decode_state(packet(PRE_W03B), bad)

    def test_wrong_shape_copy_on_a_current_layout_refuses(self):
        p = packet(CURRENT, random_power_draws=[[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, 'random_power_draws'):
            g.decode_state(p, dict(r._state_layout()))


class OrdinaryPanelTests(unittest.TestCase):
    def test_old_roots_batch_with_a_zero_copy(self):
        raw = root(PRE_W03B, **{k: v[0] for k, v in LIVE_W04.items()})
        fresh = g.FRESH_CONSTRUCTION
        state = ordinary_panel._batched(raw, installations=fresh)
        assert_zero_copy(self, state)
        for name in W04:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), LIVE_W04[name], name)
        assert_zero_copy(self, ordinary_panel._batched(root(PRE_W04), installations=fresh))
        assert_zero_copy(self, ordinary_panel._batched(root(g.PRE_SUSPENSION_FIELDS), installations=fresh))

    def test_a_current_root_round_trips(self):
        raw = root(CURRENT, random_power_draws=SAVED[0], **{k: v[0] for k, v in LIVE_W04.items()})
        state = ordinary_panel._batched(raw)
        value = np.asarray(state.random_power_draws)
        self.assertEqual((value.dtype, value.tolist()), (np.dtype('int32'), SAVED))
        for name in CURRENT:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), [raw[name]], name)

    def test_the_copy_on_an_old_root_is_refused(self):
        for fields in (PRE_W04, g.PRE_SUSPENSION_FIELDS):
            with self.subTest(fields=len(fields)):
                raw = root(fields | frozenset(W03B), random_power_draws=SAVED[0])
                with self.assertRaisesRegex(ValueError, 'random_power copy on a layout from before W04: refused'):
                    ordinary_panel._batched(raw)

    def test_a_partial_w04_root_with_the_copy_still_refuses_as_partial(self):
        raw = root(PRE_W04 | frozenset(W03B) | {'reflect_counter'}, random_power_draws=SAVED[0])
        with self.assertRaisesRegex(ValueError, 'partial side-condition layout'):
            ordinary_panel._batched(raw)


class SavedStreamRoutingTests(unittest.TestCase):
    def run_saved(self, measured):
        seen = []

        def collect(pool, teams, state, captured, catalog, **kwargs):
            seen.append((kwargs['root_ids'][0], np.asarray(state.random_power_draws).tolist()))
            return dict(rows=[dict(root_id=kwargs['root_ids'][0], state_status='UNKNOWN', owners=[])])

        with patch.object(saved.comparison, 'collect_constructors', side_effect=collect), \
                patch.object(g, 'restore_state', wraps=g.restore_state) as restore:
            result = saved.compare_saved(measured, None, None, showdown_root='/not-read', node='not-run',
                                         native_seed_start=700)
        return result, seen, restore.call_count

    def test_an_old_packet_is_routed_through_restoration_with_a_zero_copy(self):
        result, seen, restored = self.run_saved(w04.SavedStreamRoutingTests.measured(
            PRE_W03B, pending_residual=[False, True]))
        self.assertEqual(seen, [(101, [[0, 0]]), (102, [[0, 0]])])
        self.assertEqual(restored, 2)

    def test_a_current_packet_passes_unchanged(self):
        result, seen, restored = self.run_saved(w04.SavedStreamRoutingTests.measured(
            CURRENT, random_power_draws=[[1, 2], [30299, 0]]))
        self.assertEqual(seen, [(101, [[1, 2]]), (102, [[30299, 0]])])
        self.assertEqual(restored, 0)

    def test_the_copy_on_an_old_packet_is_refused(self):
        result, seen, restored = self.run_saved(w04.SavedStreamRoutingTests.measured(PRE_W04 | frozenset(W03B)))
        self.assertEqual((seen, restored), ([], 0))
        self.assertEqual([row['error']['type'] for row in result['rows']], ['MISSING_ACTUAL_CONSTRUCTOR_CAPTURE'] * 2)


class W10GenerationTests(unittest.TestCase):
    """Gen 3 batch W10 (M08): the three [B,2,6] int32 restriction leaves after W05's copy, over the fixed generations."""

    def test_the_w10_generation_is_declared(self):
        self.assertEqual(g.RESTRICTION_FIELDS, W10)
        self.assertEqual(g.PRE_RESTRICTION_FIELDS, W19_COMPLETE)
        self.assertEqual(g.PRE_LOCK_ON_FIELDS, W10_COMPLETE)
        at = g.STATE_SCHEMAS.index(W10_COMPLETE)
        self.assertEqual(g.STATE_SCHEMAS[at + 1], W19_COMPLETE)
        for schema in g.STATE_SCHEMAS[at + 1:]:
            with self.subTest(fields=len(schema)):
                self.assertFalse(set(W10) & schema)

    def test_a_complete_w05_root_decodes_with_zero_restriction_leaves(self):
        p = packet(W05_COMPLETE, pending_residual=[True], random_power_draws=SAVED, **LIVE_W04)
        state = g.decode_state(p, layout(W05_COMPLETE), installations=g.FRESH_CONSTRUCTION)
        for name in W10:
            value = np.asarray(getattr(state, name))
            self.assertEqual((value.shape, value.dtype, value.any()), ((1, 2, 6), np.dtype('int32'), False), name)
        for name in W05_COMPLETE:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)

    def test_a_historical_root_needing_a_real_value_refuses(self):
        disabled = [[[[False] * 4 for _ in range(6)] for _ in range(2)]]
        disabled[0][0][0][0] = True
        for fields in (W05_COMPLETE, W13_COMPLETE, W03B_COMPLETE, PRE_W03B):
            with self.subTest(fields=len(fields)):
                with self.assertRaisesRegex(ValueError, 'historical disabled slot'):
                    g.decode_state(packet(fields, disabled=disabled), layout(fields))
                volatile = [[[0] * 6, [0] * 6]]
                volatile[0][1][0] = 1 << 22
                with self.assertRaisesRegex(ValueError, 'torment/imprison/grudge'):
                    g.decode_state(packet(fields, volatile=volatile), layout(fields))

    def test_a_partial_w10_layout_refuses(self):
        for complete in (CURRENT, W10_COMPLETE):
            for leaf in W10:
                with self.subTest(fields=len(complete), missing=leaf):
                    fields = complete - {leaf}
                    with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                        g.decode_state(packet(fields), layout(fields))

    def test_ordinary_panel_w10_generation(self):
        state = ordinary_panel._batched(root(W05_COMPLETE), installations=g.FRESH_CONSTRUCTION)
        for name in W10:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), [[[0] * 6] * 2], name)
        with self.assertRaisesRegex(ValueError, 'partial restriction layout'):
            ordinary_panel._batched(root(CURRENT - {'disable_move'}))
        with self.assertRaisesRegex(ValueError, 'restriction leaves on a layout from before W19'):
            ordinary_panel._batched(root(W06_COMPLETE | frozenset(W10)))
        disabled = [[False] * 4 for _ in range(6)]
        disabled[0][0] = True
        with self.assertRaisesRegex(ValueError, 'historical disabled slot'):
            ordinary_panel._batched(root(W05_COMPLETE, disabled=[disabled, [[False] * 4] * 6]))


if __name__ == '__main__':
    unittest.main()
