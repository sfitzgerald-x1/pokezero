"""Saved engine-state schemas (finite_gameplay_comparison, finite_stream_comparison_saved, ordinary_panel._batched):
explicit committed field lists, and pre-PR-2 (PRE_SUSPENSION_FIELDS) decoding on closed and suspended turns."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import device_recorded_reencoding as r
from gpu_engine import finite_gameplay_comparison as g
from gpu_engine import finite_stream_comparison_saved as saved
from gpu_engine import ordinary_panel
from gpu_engine.state import ATTRACT, BattleState, LEECH_SEED, ROOTED, TRUANT, empty_state

ROOT = Path(__file__).resolve().parents[1]
# Gen 3 batch W05: each column's largest in-bound value of one seat's saved multihit row, spelled out from the reviewed
# column bounds 8 | 16 x 8 | 100 x 3 | 60 x 4 | 4 x 4 (not read from gpu_engine.multihit).
MULTIHIT_TOP_ROW = [7] + [15] * 8 + [99] * 3 + [59] * 4 + [3] * 4
# Gen 3 batch W25's six appended leaves, in BattleState order.
W25_LEAVES = ('last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker', 'caller_pick_draws',
              'metronome_draws')
# The six generations older than K's complete W13 layout, named literally (not sliced from STATE_SCHEMAS).
OLDER_THAN_K = ('PRE_RESIDUAL_TIES_FIELDS', 'PRE_RANDOM_POWER_FIELDS', 'PRE_SIDE_CONDITION_FIELDS',
                'PRE_SUSPENSION_FIELDS', 'PRE_CURE_FIELDS', 'PRE_TRANSFORM_FIELDS')
# Gen 3 wave 3: W08's five leaves, then W12's one, in BattleState order.
W08_LEAVES = ('future_counter', 'future_move', 'future_damage', 'future_source', 'delayed_accuracy_draws')
W12_LEAVES = ('active_move_actions',)
# Gen 3 batch W26's five appended leaves, named literally.
W26_LEAVES = ('mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws')
# Gen 3 batch W24: HistoricalTruantTests' live fixtures (turn 0, entries resolved, not done) supply the inactive-history
# provenance of their engine item vocabulary (['_none'], items.ItemTable.consumed all False).
_NO_CONSUMED = np.zeros(1, bool)
_NO_ITEMS = SimpleNamespace(consumed=_NO_CONSUMED, i2_heal=np.zeros(1, np.int32), i2_flavour=np.zeros(1, np.int32))
_NO_CONSUMED_POOL = SimpleNamespace(metadata=lambda: {'vocabulary': {'items': ['_none']}})


def _decode(pkt, lay, **kwargs):
    return g.decode_state(pkt, lay, consumed=_NO_CONSUMED, **kwargs)


def _batched(raw, **kwargs):
    return ordinary_panel._batched(raw, i2_table=_NO_ITEMS, **kwargs)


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
        self.assertEqual(g.STATE_FIELDS, frozenset(BattleState._fields))
        # Gen 3 batch W04: the layout before the four side-condition counters is PRE_SIDE_CONDITION_FIELDS (77 leaves);
        # the current layout adds the four counters (81) and is a fifth accepted schema.
        self.assertEqual(g.PRE_SUSPENSION_FIELDS,
                         g.PRE_SIDE_CONDITION_FIELDS - set(g.SUSPENSION_QUEUE_FIELDS) - set(g.ATTRACT_SOURCE_FIELDS))
        self.assertEqual(len(g.PRE_TRANSFORM_FIELDS), 67)
        self.assertEqual(len(g.PRE_CURE_FIELDS), 73)
        self.assertEqual(len(g.PRE_SUSPENSION_FIELDS), 74)
        self.assertEqual(len(g.PRE_SIDE_CONDITION_FIELDS), 77)
        # Gen 3 batch W04's complete layout (81 leaves, formerly "the current layout") is PRE_RANDOM_POWER_FIELDS; batch
        # W03b appends random_power_draws (82, PRE_RESIDUAL_TIES_FIELDS), batch W13 appends residual_tie_draws (83, the
        # complete W13 layout, formerly "the current layout", now the fixed historical PRE_MULTIHIT_FIELDS) and batch W05
        # appends multihit_draws (84, PRE_FUTURE_ATTACK_FIELDS). Wave 3: W08 (89), W12 (90). Wave 4: W16 (91).
        # Wave 5: W06 (101). Wave 6: W19 (103). Wave 7: W10 (106), W11 (108). W17 (111, PRE_HELD_EXTRA_FIELDS).
        # Wave 8: W21 appends quick_claw_draw and held_extra_draws (113, PRE_CRIT_THIRD_FIELDS).
        # Wave 9: W18 appends crit_third_draws (114, PRE_LAST_ITEM_FIELDS). Wave 10: W24 appends last_item (115, PRE_COPY_FIELDS).
        # Wave 11: W26 appends its five copy/conversion leaves (120, PRE_BOUNCE_ACCURACY_FIELDS).
        # Wave 12: W27 appends bounce_accuracy_draws (121, PRE_CALLER_FIELDS).
        self.assertEqual(g.PRE_RANDOM_POWER_FIELDS,
                         g.PRE_SIDE_CONDITION_FIELDS
                         | {'reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter'})
        self.assertEqual(g.PRE_RESIDUAL_TIES_FIELDS, g.PRE_RANDOM_POWER_FIELDS | {'random_power_draws'})
        self.assertEqual(g.PRE_MULTIHIT_FIELDS, g.PRE_RESIDUAL_TIES_FIELDS | {'residual_tie_draws'})
        self.assertEqual(g.PRE_FUTURE_ATTACK_FIELDS, g.PRE_MULTIHIT_FIELDS | {'multihit_draws'})
        self.assertEqual(g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS, g.PRE_FUTURE_ATTACK_FIELDS | set(W08_LEAVES))
        self.assertEqual(g.PRE_STOCKPILE_FIELDS, g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS | set(W12_LEAVES))
        self.assertEqual(g.PRE_LOCK_FIELDS, g.PRE_STOCKPILE_FIELDS | {'stockpile_layers'})
        self.assertEqual(g.PRE_LOCK_FIELDS - {'stockpile_layers'}, g.PRE_STOCKPILE_FIELDS)
        self.assertEqual(g.PRE_ITEM_PICK_FIELDS, g.PRE_LOCK_FIELDS | {
            'locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source', 'locked_stamp', 'lock_clock',
            'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws'})
        self.assertEqual(g.PRE_RESTRICTION_FIELDS, g.PRE_ITEM_PICK_FIELDS | {'nature', 'item_pick_draws'})
        self.assertEqual(g.ITEM_PICK_FIELDS, ('nature', 'item_pick_draws'))
        self.assertEqual(g.PRE_LOCK_ON_FIELDS,
                         g.PRE_RESTRICTION_FIELDS | {'taunt_counter', 'disable_counter', 'disable_move'})
        self.assertEqual(g.PRE_PARTY_ORDER_FIELDS, g.PRE_LOCK_ON_FIELDS | {'lock_on_counter', 'lock_on_target'})
        self.assertEqual(g.PRE_HELD_EXTRA_FIELDS,
                         g.PRE_PARTY_ORDER_FIELDS | {'fury_cutter_mult', 'fury_cutter_turns', 'party_order'})
        self.assertEqual(g.PRE_CRIT_THIRD_FIELDS, g.PRE_HELD_EXTRA_FIELDS | {'quick_claw_draw', 'held_extra_draws'})
        self.assertEqual(g.PRE_CRIT_THIRD_FIELDS - {'quick_claw_draw', 'held_extra_draws'}, g.PRE_HELD_EXTRA_FIELDS)
        self.assertEqual(g.PRE_LAST_ITEM_FIELDS, g.PRE_CRIT_THIRD_FIELDS | {'crit_third_draws'})
        self.assertEqual(g.PRE_LAST_ITEM_FIELDS - {'crit_third_draws'}, g.PRE_CRIT_THIRD_FIELDS)
        self.assertEqual(g.PRE_COPY_FIELDS, g.PRE_LAST_ITEM_FIELDS | {'last_item'})
        self.assertEqual(g.PRE_COPY_FIELDS - {'last_item'}, g.PRE_LAST_ITEM_FIELDS)
        self.assertEqual(g.COPY_FIELDS, W26_LEAVES)
        self.assertEqual(g.PRE_BOUNCE_ACCURACY_FIELDS, g.PRE_COPY_FIELDS | set(W26_LEAVES))
        self.assertEqual(g.BOUNCE_ACCURACY_FIELDS, ('bounce_accuracy_draws',))
        self.assertEqual(g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS | {'bounce_accuracy_draws'})
        self.assertEqual(g.PRE_CALLER_FIELDS - {'bounce_accuracy_draws'}, g.PRE_BOUNCE_ACCURACY_FIELDS)
        self.assertEqual(g.STATE_FIELDS, g.PRE_CALLER_FIELDS | set(W25_LEAVES))
        self.assertEqual(g.ATTACK_RECORD_FIELDS + g.CALLER_STREAM_FIELDS, W25_LEAVES)
        self.assertEqual(g.CALLER_STREAM_BOUNDS, {'caller_pick_draws': 232792560, 'metronome_draws': 336})
        self.assertEqual(g.MULTIHIT_FIELDS, ('multihit_draws',))
        self.assertEqual(g.HELD_EXTRA_FIELDS, ('quick_claw_draw', 'held_extra_draws'))
        self.assertEqual(g.CRIT_THIRD_FIELDS, ('crit_third_draws',))
        self.assertEqual(g.LAST_ITEM_FIELDS, ('last_item',))
        self.assertEqual((g.FUTURE_ATTACK_FIELDS, g.ACTIVE_MOVE_ACTIONS_FIELDS), (W08_LEAVES, W12_LEAVES))
        self.assertEqual(g.STOCKPILE_FIELDS, ('stockpile_layers',))
        self.assertEqual(len(g.PRE_RANDOM_POWER_FIELDS), 81)
        self.assertEqual(len(g.PRE_RESIDUAL_TIES_FIELDS), 82)
        self.assertEqual(len(g.PRE_MULTIHIT_FIELDS), 83)
        self.assertEqual(len(g.PRE_FUTURE_ATTACK_FIELDS), 84)
        self.assertEqual(len(g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS), 89)
        self.assertEqual(len(g.PRE_STOCKPILE_FIELDS), 90)
        self.assertEqual(len(g.PRE_LOCK_FIELDS), 91)
        self.assertEqual(len(g.PRE_ITEM_PICK_FIELDS), 101)
        self.assertEqual(len(g.PRE_RESTRICTION_FIELDS), 103)
        self.assertEqual(len(g.PRE_LOCK_ON_FIELDS), 106)
        self.assertEqual(len(g.PRE_PARTY_ORDER_FIELDS), 108)
        self.assertEqual(len(g.PRE_HELD_EXTRA_FIELDS), 111)
        self.assertEqual(len(g.PRE_CRIT_THIRD_FIELDS), 113)
        self.assertEqual(len(g.PRE_LAST_ITEM_FIELDS), 114)
        self.assertEqual(len(g.PRE_COPY_FIELDS), 115)
        self.assertEqual(len(g.PRE_BOUNCE_ACCURACY_FIELDS), 120)
        self.assertEqual(len(g.PRE_CALLER_FIELDS), 121)
        self.assertEqual(len(g.STATE_FIELDS), 127)
        self.assertEqual(len(set(g.STATE_SCHEMAS)), 22)
        # Newest first, every accepted generation exactly once; K's complete W13 layout and Wave 2..12 layouts are
        # kept as historical generations.
        self.assertEqual(g.STATE_SCHEMAS, (g.STATE_FIELDS, g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS,
                                           g.PRE_COPY_FIELDS, g.PRE_LAST_ITEM_FIELDS, g.PRE_CRIT_THIRD_FIELDS,
                                           g.PRE_HELD_EXTRA_FIELDS, g.PRE_PARTY_ORDER_FIELDS, g.PRE_LOCK_ON_FIELDS,
                                           g.PRE_RESTRICTION_FIELDS, g.PRE_ITEM_PICK_FIELDS, g.PRE_LOCK_FIELDS,
                                           g.PRE_STOCKPILE_FIELDS, g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS,
                                           g.PRE_FUTURE_ATTACK_FIELDS, g.PRE_MULTIHIT_FIELDS,
                                           g.PRE_RESIDUAL_TIES_FIELDS,
                                           g.PRE_RANDOM_POWER_FIELDS, g.PRE_SIDE_CONDITION_FIELDS,
                                           g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS, g.PRE_TRANSFORM_FIELDS))
        # W19: one of its leaves alone, or both on an older layout than W06's, is not an accepted schema.
        for leaf in g.ITEM_PICK_FIELDS:
            self.assertNotIn(g.PRE_ITEM_PICK_FIELDS | {leaf}, g.STATE_SCHEMAS)
        first_older = g.STATE_SCHEMAS.index(g.PRE_ITEM_PICK_FIELDS) + 1
        for older in g.STATE_SCHEMAS[first_older:]:
            self.assertNotIn(older | set(g.ITEM_PICK_FIELDS), g.STATE_SCHEMAS)
        self.assertNotIn(g.STATE_FIELDS - {'multihit_draws'}, g.STATE_SCHEMAS)
        self.assertIn(g.PRE_MULTIHIT_FIELDS, g.STATE_SCHEMAS)
        self.assertIn('residual_tie_draws', g.PRE_MULTIHIT_FIELDS)
        self.assertNotIn('multihit_draws', g.PRE_MULTIHIT_FIELDS)
        # PR 2's layout without the infatuation source was never released: current storage requires the leaf.
        self.assertNotIn(g.STATE_FIELDS - {'attract_source'}, g.STATE_SCHEMAS)
        self.assertNotIn(g.PRE_MULTIHIT_FIELDS - {'attract_source'}, g.STATE_SCHEMAS)   # the same guard on K's 83 fields
        self.assertNotIn(g.PRE_SUSPENSION_FIELDS | set(g.SUSPENSION_QUEUE_FIELDS), g.STATE_SCHEMAS)
        # An appended leaf on an older layout is not an accepted schema (finite_gameplay_comparison.py:62-63, :71).
        self.assertNotIn(g.PRE_SIDE_CONDITION_FIELDS | {'random_power_draws'}, g.STATE_SCHEMAS)
        self.assertNotIn(g.PRE_RANDOM_POWER_FIELDS | {'residual_tie_draws'}, g.STATE_SCHEMAS)
        self.assertNotIn(g.STATE_FIELDS - {'random_power_draws'}, g.STATE_SCHEMAS)
        self.assertNotIn(g.PRE_MULTIHIT_FIELDS - {'random_power_draws'}, g.STATE_SCHEMAS)  # K's own W13 negative
        # Gen 3 batches W05 and W18: multihit_draws or crit_third_draws on any older generation is not an accepted schema,
        # and the current layout (or the complete W05 one) with an earlier saved copy removed is not one either.
        for older in (g.PRE_RESIDUAL_TIES_FIELDS, g.PRE_RANDOM_POWER_FIELDS, g.PRE_SIDE_CONDITION_FIELDS,
                      g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS, g.PRE_TRANSFORM_FIELDS):
            with self.subTest(older=len(older)):
                self.assertNotIn(older | {'multihit_draws'}, g.STATE_SCHEMAS)
        self.assertNotIn(g.STATE_FIELDS - {'residual_tie_draws'}, g.STATE_SCHEMAS)
        self.assertNotIn(g.PRE_FUTURE_ATTACK_FIELDS - {'residual_tie_draws'}, g.STATE_SCHEMAS)   # W05's own negative
        # Gen 3 wave 3: no part of W08's five leaves is a layout, nor W12's leaf without them, nor either on an older one.
        for name in W08_LEAVES:
            with self.subTest(w08_leaf=name):
                self.assertNotIn(g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(g.PRE_STOCKPILE_FIELDS - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(g.PRE_LOCK_FIELDS - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(g.STATE_FIELDS - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(g.PRE_FUTURE_ATTACK_FIELDS | {name}, g.STATE_SCHEMAS)
        self.assertNotIn(g.PRE_FUTURE_ATTACK_FIELDS | set(W12_LEAVES), g.STATE_SCHEMAS)
        for older in (g.PRE_MULTIHIT_FIELDS, *(getattr(g, name) for name in OLDER_THAN_K)):
            with self.subTest(older=len(older)):
                self.assertNotIn(older | set(W08_LEAVES), g.STATE_SCHEMAS)
                self.assertNotIn(older | set(W08_LEAVES) | set(W12_LEAVES), g.STATE_SCHEMAS)
        # Gen 3 batch W16: stockpile_layers on any generation older than the complete W12 layout is not an accepted schema,
        # and neither is the current layout with an earlier wave's leaf removed.
        for older in (g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS, g.PRE_FUTURE_ATTACK_FIELDS, g.PRE_MULTIHIT_FIELDS,
                      *(getattr(g, name) for name in OLDER_THAN_K)):
            with self.subTest(older=len(older), leaf='stockpile_layers'):
                self.assertNotIn(older | {'stockpile_layers'}, g.STATE_SCHEMAS)
        # Gen 3 batch W06: the ten lock leaves are all present or all absent, and only on the complete Wave 4 layout.
        for name in g.LOCK_FIELDS:
            with self.subTest(lock_leaf=name):
                self.assertNotIn(g.STATE_FIELDS - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(g.PRE_LOCK_ON_FIELDS - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(g.PRE_RESTRICTION_FIELDS - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(g.PRE_ITEM_PICK_FIELDS - {name}, g.STATE_SCHEMAS)
                self.assertNotIn(g.PRE_LOCK_FIELDS | {name}, g.STATE_SCHEMAS)
        # All ten on the complete Wave 4 layout ARE the complete Wave 5 layout; on anything older they are a partial one.
        self.assertEqual(g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(g.PRE_ITEM_PICK_FIELDS) + 1], g.PRE_LOCK_FIELDS)
        self.assertEqual(g.PRE_LOCK_FIELDS | set(g.LOCK_FIELDS), g.PRE_ITEM_PICK_FIELDS)
        self.assertIn(g.PRE_ITEM_PICK_FIELDS, g.STATE_SCHEMAS)
        for older in g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(g.PRE_LOCK_FIELDS) + 1:]:
            with self.subTest(locks_on_older=len(older)):
                self.assertNotIn(older | set(g.LOCK_FIELDS), g.STATE_SCHEMAS)
        self.assertNotIn(g.STATE_FIELDS - {'multihit_draws'}, g.STATE_SCHEMAS)
        self.assertNotIn(g.STATE_FIELDS - set(W12_LEAVES), g.STATE_SCHEMAS)
        # Wave 7 + W17 + W21 + W18 + W24 + W26 + W27: each generation's leaves come together and only on its immediate predecessor.
        for leaf in ('taunt_counter', 'disable_counter', 'disable_move', 'lock_on_counter', 'lock_on_target',
                     *g.W17_FIELDS, 'quick_claw_draw', 'held_extra_draws', 'crit_third_draws', 'last_item', *W26_LEAVES):
            with self.subTest(partial=leaf):
                self.assertNotIn(g.STATE_FIELDS - {leaf}, g.STATE_SCHEMAS)
        self.assertNotIn(g.PRE_RESTRICTION_FIELDS | {'lock_on_counter', 'lock_on_target'}, g.STATE_SCHEMAS)
        self.assertNotIn(g.PRE_ITEM_PICK_FIELDS | {'taunt_counter', 'disable_counter', 'disable_move'}, g.STATE_SCHEMAS)
        for older in g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(g.PRE_PARTY_ORDER_FIELDS) + 1:]:
            self.assertNotIn(older | set(g.W17_FIELDS), g.STATE_SCHEMAS)
        for older in g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(g.PRE_HELD_EXTRA_FIELDS) + 1:]:
            with self.subTest(w21_on_older=len(older)):
                self.assertNotIn(older | {'quick_claw_draw', 'held_extra_draws'}, g.STATE_SCHEMAS)
        for older in g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(g.PRE_CRIT_THIRD_FIELDS) + 1:]:
            with self.subTest(w18_on_older=len(older)):
                self.assertNotIn(older | {'crit_third_draws'}, g.STATE_SCHEMAS)
        for older in g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(g.PRE_LAST_ITEM_FIELDS) + 1:]:
            with self.subTest(w24_on_older=len(older)):
                self.assertNotIn(older | {'last_item'}, g.STATE_SCHEMAS)
        for name in W26_LEAVES:
            with self.subTest(w26_leaf=name):
                self.assertNotIn(g.PRE_COPY_FIELDS | {name}, g.STATE_SCHEMAS)
        for older in g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(g.PRE_COPY_FIELDS) + 1:]:
            with self.subTest(w26_on_older=len(older)):
                self.assertNotIn(older | set(W26_LEAVES), g.STATE_SCHEMAS)
        for leaf in W25_LEAVES:
            self.assertNotIn(g.STATE_FIELDS - {leaf}, g.STATE_SCHEMAS)
            self.assertNotIn(g.PRE_CALLER_FIELDS | {leaf}, g.STATE_SCHEMAS)
        for older in g.STATE_SCHEMAS[2:]:
            self.assertNotIn(older | set(W25_LEAVES), g.STATE_SCHEMAS)
        for older in g.STATE_SCHEMAS[g.STATE_SCHEMAS.index(g.PRE_BOUNCE_ACCURACY_FIELDS) + 1:]:
            with self.subTest(bounce_on_older=len(older)):
                self.assertNotIn(older | {'bounce_accuracy_draws'}, g.STATE_SCHEMAS)

    def test_pre_suspension_closed_and_suspended_packets_decode_with_neutral_queue_fields(self):
        fields = g.PRE_SUSPENSION_FIELDS
        for pending in (False, True):
            p = packet(fields, pending_residual=[pending], shed_skin_draws=[[17, 83]], hp=[[[123] * 6] * 2])
            for lay in (layout(fields), dict(r._state_layout())):
                state = g.decode_state(p, lay, installations=g.FRESH_CONSTRUCTION)
                self.assertIsInstance(state, BattleState)
                self.assertEqual(state.queued_switch_target.dtype, np.dtype('int32'))
                self.assertEqual(state.queued_switch_target.tolist(), [[-1, -1]])
                self.assertEqual(state.queued_run_switch.dtype, np.dtype('bool'))
                self.assertEqual(state.queued_run_switch.tolist(), [[False, False]])
                self.assertEqual(state.attract_source.dtype, np.dtype('int32'))
                self.assertEqual(state.attract_source.tolist(), [[[-1] * 6] * 2])
                self.assertEqual(state.pending_residual.tolist(), [pending])
                self.assertEqual(state.shed_skin_draws.tolist(), [[17, 83]])
                self.assertEqual(state.hp.tolist(), [[[123] * 6] * 2])
        self.assertFalse(g.missing_saved_cure(fields))
        self.assertTrue(g.missing_saved_cure(g.PRE_CURE_FIELDS))

    def test_current_packets_decode_with_their_suspension_queue_fields(self):
        p = packet(g.STATE_FIELDS, queued_switch_target=[[3, -1]], queued_run_switch=[[False, True]])
        state = g.decode_state(p, dict(r._state_layout()))
        self.assertEqual(state.queued_switch_target.tolist(), [[3, -1]])
        self.assertEqual(state.queued_run_switch.tolist(), [[False, True]])

    def test_current_storage_requires_the_infatuation_source(self):
        source = [[[-1] * 6, [-1] * 6]]; source[0][0][2] = 4
        p = packet(g.STATE_FIELDS, attract_source=source)
        state = g.decode_state(p, dict(r._state_layout()))
        self.assertEqual(state.attract_source.dtype, np.dtype('int32'))
        self.assertEqual(state.attract_source.tolist(), source)
        lay = dict(r._state_layout())
        # PR 2's unreleased intermediate layout (queue leaves, no source), a stripped source and a wrong shape refuse.
        intermediate = packet(g.PRE_SUSPENSION_FIELDS | set(g.SUSPENSION_QUEUE_FIELDS))
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.decode_state(intermediate, lay)
        wrong = packet(g.STATE_FIELDS); wrong['attract_source'] = [[-1] * 6]
        with self.assertRaisesRegex(ValueError, 'attract_source'):
            g.decode_state(wrong, lay)
        bad_layout = copy.deepcopy(layout(g.PRE_SUSPENSION_FIELDS))
        bad_layout.update(layout(g.SUSPENSION_QUEUE_FIELDS)); bad_layout.update(layout(g.ATTRACT_SOURCE_FIELDS))
        # Gen 3 batch W04: a layout must be the packet's own field set or the complete current one (STATE_FIELDS, with
        # the four side-condition counters), else the earlier 'literal complete ...' refusal fires first.
        bad_layout.update(layout(g.SIDE_CONDITION_FIELDS))
        # Gen 3 batches W03b and W13: the complete current layout also carries the two saved chance copies.
        bad_layout.update(layout(('random_power_draws',))); bad_layout.update(layout(('residual_tie_draws',)))
        # Gen 3 batch W05: multihit; wave 3..13.
        bad_layout.update(layout(('multihit_draws', *W08_LEAVES, *W12_LEAVES, 'stockpile_layers', *g.LOCK_FIELDS,
                                  *g.ITEM_PICK_FIELDS, *g.RESTRICTION_FIELDS, *g.LOCK_ON_FIELDS, *g.W17_FIELDS,
                                  'quick_claw_draw', 'held_extra_draws', 'crit_third_draws', 'last_item', *W26_LEAVES,
                                  'bounce_accuracy_draws', *W25_LEAVES)))
        self.assertEqual(set(bad_layout), g.STATE_FIELDS)
        bad_layout['attract_source']['shape'] = [2]
        with self.assertRaisesRegex(ValueError, 'attract_source'):
            g.decode_state(packet(g.PRE_SUSPENSION_FIELDS), bad_layout)

    def test_historical_infatuation_binds_the_living_opposing_active_once_or_refuses(self):
        fields = g.PRE_SUSPENSION_FIELDS; lay = layout(fields)
        volatile = [[[0] * 6, [0] * 6]]; volatile[0][0][1] = 128
        # Gen 3 batch W17: the actives are not the leads, so this layout decodes only with its complete installation history.
        roster, history = [[[1] * 6] * 2], ((1,), (3,))
        bound = g.decode_state(packet(fields, volatile=volatile, active=[[1, 3]], hp=[[[100] * 6] * 2], species=roster), lay,
                               installations=history)
        self.assertEqual(bound.party_order.tolist(), [[[1, 0, 2, 3, 4, 5], [3, 1, 2, 0, 4, 5]]])
        expected = [[[-1] * 6, [-1] * 6]]; expected[0][0][1] = 3
        self.assertEqual(bound.attract_source.tolist(), expected)
        dead = [[[100] * 6, [100] * 6]]; dead[0][1][3] = 0
        with self.assertRaisesRegex(ValueError, 'ambiguous historical infatuation source'):
            g.decode_state(packet(fields, volatile=volatile, active=[[1, 3]], hp=dead), lay)
        with self.assertRaisesRegex(ValueError, 'ambiguous historical infatuation source'):
            g.decode_state(packet(fields, volatile=volatile, active=[[2, 3]], hp=[[[100] * 6] * 2]), lay)
        template = empty_state(1)
        raw = {name: np.asarray(getattr(template, name))[0].tolist() for name in fields}
        raw.update(volatile=volatile[0], active=[1, 3], hp=[[100] * 6] * 2, species=roster[0])
        self.assertEqual(np.asarray(ordinary_panel._batched(raw, installations=history).attract_source).tolist(), expected)
        with self.assertRaisesRegex(ValueError, 'PARTY_ORDER_HISTORY_UNAVAILABLE'):
            ordinary_panel._batched(raw)
        raw.update(hp=dead[0])
        with self.assertRaisesRegex(ValueError, 'ambiguous historical infatuation source'):
            ordinary_panel._batched(raw)

    def test_missing_saved_chance_operands_are_distinct_from_missing_suspension_queue(self):
        p = packet(g.PRE_CURE_FIELDS, pending_residual=[True])
        with self.assertRaisesRegex(ValueError, 'legacy suspended state lacks saved Shed Skin draws'):
            g.decode_state(p, layout(g.PRE_CURE_FIELDS))
        closed = g.decode_state(packet(g.PRE_CURE_FIELDS), layout(g.PRE_CURE_FIELDS), installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(closed.shed_skin_draws.tolist(), [[0, 0]])
        self.assertEqual(closed.queued_switch_target.tolist(), [[-1, -1]])
        self.assertEqual(closed.queued_run_switch.tolist(), [[False, False]])

    def test_malformed_packets_still_refuse(self):
        lay = dict(r._state_layout())
        cases = []
        missing = packet(g.PRE_SUSPENSION_FIELDS); del missing['hp']; cases.append(missing)
        one_leaf = packet(g.PRE_SUSPENSION_FIELDS | {'queued_switch_target'}); cases.append(one_leaf)
        extra = packet(g.STATE_FIELDS); extra['unknown_leaf'] = [[0]]; cases.append(extra)
        for bad in cases:
            with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                g.decode_state(bad, lay)
        bad_shape = packet(g.STATE_FIELDS); bad_shape['queued_switch_target'] = [[-1, -1, -1]]
        with self.assertRaisesRegex(ValueError, 'queued_switch_target'):
            g.decode_state(bad_shape, lay)
        bad_layout = copy.deepcopy(layout(g.PRE_SUSPENSION_FIELDS))
        bad_layout.update(layout(g.SUSPENSION_QUEUE_FIELDS)); bad_layout.update(layout(g.ATTRACT_SOURCE_FIELDS))
        bad_layout.update(layout(g.SIDE_CONDITION_FIELDS))   # W04: the complete current layout (see above)
        bad_layout.update(layout(('random_power_draws',))); bad_layout.update(layout(('residual_tie_draws',)))  # W03b, W13
        bad_layout.update(layout(('multihit_draws', *W08_LEAVES, *W12_LEAVES, 'stockpile_layers', *g.LOCK_FIELDS,
                                  *g.ITEM_PICK_FIELDS, *g.RESTRICTION_FIELDS, *g.LOCK_ON_FIELDS, *g.W17_FIELDS,
                                  'quick_claw_draw', 'held_extra_draws', 'crit_third_draws', 'last_item', *W26_LEAVES,
                                  'bounce_accuracy_draws', *W25_LEAVES)))   # W05..W25
        self.assertEqual(set(bad_layout), g.STATE_FIELDS)
        bad_layout['queued_run_switch']['dtype'] = 'int32'
        with self.assertRaisesRegex(ValueError, 'queued_run_switch'):
            g.decode_state(packet(g.PRE_SUSPENSION_FIELDS), bad_layout)

    def test_a_packet_or_layout_lacking_a_side_condition_leaf_refuses(self):
        # finite_gameplay_comparison._state_values (:140-141): a field set outside STATE_SCHEMAS, or a layout that is
        # neither the packet's fields nor STATE_FIELDS, refuses with 'literal complete actual state packet required'.
        lay = dict(r._state_layout())
        self.assertEqual(set(lay), g.STATE_FIELDS)
        # Positive controls: the complete current packet decodes, and a historical packet under the complete current
        # layout decodes with the four counters zero (restore_state).
        current = g.decode_state(packet(g.STATE_FIELDS), lay)
        historical = g.decode_state(packet(g.PRE_SUSPENSION_FIELDS), layout(g.STATE_FIELDS),
                                    installations=g.FRESH_CONSTRUCTION)
        for name in g.SIDE_CONDITION_FIELDS:
            self.assertEqual(np.asarray(getattr(current, name)).tolist(), [[0, 0]], name)
            self.assertEqual(np.asarray(getattr(historical, name)).dtype, np.dtype('int32'), name)
            self.assertEqual(np.asarray(getattr(historical, name)).tolist(), [[0, 0]], name)
        for name in g.SIDE_CONDITION_FIELDS:
            with self.subTest(missing=name):
                short = packet(g.STATE_FIELDS); del short[name]
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(short, lay)
                # A complete current packet under a layout lacking the leaf refuses the same way.
                short_layout = layout(g.STATE_FIELDS); del short_layout[name]
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(packet(g.STATE_FIELDS), short_layout)

    def test_w25_leaves_current_w05_historical_and_malformed_packets(self):
        # Gen 3 batch W25 (no_callers): the complete W05 packet decodes with an empty record and zero copies; a current
        # packet keeps its own; an out-of-bound saved draw, a partial layout and a malformed layout refuse.
        lay = dict(r._state_layout())
        for pending in (False, True):
            old = g.decode_state(packet(g.PRE_CALLER_FIELDS, pending_residual=[pending]), layout(g.PRE_CALLER_FIELDS))
            for name in W25_LEAVES:
                value = np.asarray(getattr(old, name))
                self.assertEqual((value.dtype, value.shape), (np.dtype('int32'), (1, 2) if name.endswith('_draws') else (1, 2, 6)))
                self.assertTrue((value == (-1 if name.endswith('attacker') else 0)).all(), name)
        own = dict(caller_pick_draws=[[232792559, 0]], metronome_draws=[[0, 335]])
        current = g.decode_state(packet(g.STATE_FIELDS, **own), lay)
        for name, value in own.items():
            self.assertEqual(getattr(current, name).tolist(), value)
        for name, value in (('caller_pick_draws', 232792560), ('metronome_draws', 336), ('metronome_draws', -1)):
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, 'outside its saved column bounds: ' + name):
                    g.decode_state(packet(g.STATE_FIELDS, **{name: [[0, value]]}), lay)
        for name in W25_LEAVES:
            with self.subTest(partial=name):
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(packet(g.STATE_FIELDS - {name}), lay)
                bad = layout(g.STATE_FIELDS); bad[name]['dtype'] = 'bool'
                with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: ' + name):
                    g.decode_state(packet(g.PRE_CALLER_FIELDS), bad)

    def test_multihit_leaf_current_k_historical_and_malformed_packets(self):
        # Gen 3 batch W05 (finite_gameplay_comparison._state_values, multihit_bank and restore_state): the current packet
        # decodes with its own saved multihit copy; K's complete W13 packet (PRE_MULTIHIT_FIELDS) decodes with the neutral
        # zero bank; the leaf on an older generation, a malformed current packet and a malformed layout refuse.
        lay = dict(r._state_layout())
        self.assertEqual(set(lay), g.STATE_FIELDS)
        self.assertEqual(tuple(lay['multihit_draws']['shape']), (2, 20))
        self.assertEqual(lay['multihit_draws']['dtype'], 'int32')
        # Current: the packet's own bank (every column at its largest in-bound value on seat 0) decodes verbatim.
        bank = [[MULTIHIT_TOP_ROW, [3] + [0] * 19]]
        for current_layout in (lay, layout(g.STATE_FIELDS)):
            current = g.decode_state(packet(g.STATE_FIELDS, multihit_draws=bank), current_layout)
            self.assertEqual(current.multihit_draws.dtype, np.dtype('int32'))
            self.assertEqual(current.multihit_draws.tolist(), bank)
        # K historical (a packet without the leaf is K's complete 83-field generation): closed and suspended turns both
        # decode, under its own layout and under the complete current one, with the whole bank zero and K's leaves kept.
        ties = [[1, 0, 1, 0, 0, 0, 0, 0]]
        for pending in (False, True):
            k_packet = packet(g.PRE_MULTIHIT_FIELDS, pending_residual=[pending], residual_tie_draws=ties)
            for k_layout in (layout(g.PRE_MULTIHIT_FIELDS), lay):
                with self.subTest(pending=pending, layout=len(k_layout)):
                    historical = g.decode_state(k_packet, k_layout, installations=g.FRESH_CONSTRUCTION)
                    self.assertIsInstance(historical, BattleState)
                    self.assertEqual(historical.multihit_draws.dtype, np.dtype('int32'))
                    self.assertEqual(historical.multihit_draws.tolist(), [[[0] * 20] * 2])
                    self.assertEqual(historical.residual_tie_draws.tolist(), ties)
                    self.assertEqual(historical.pending_residual.tolist(), [pending])
        # An older generation plus multihit_draws alone is not an accepted layout.
        for name in OLDER_THAN_K:
            with self.subTest(older=name):
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(packet(getattr(g, name) | {'multihit_draws'}), lay)
        # The current packet with an earlier saved copy removed refuses; the complete current packet under a layout
        # lacking multihit_draws refuses.
        for name in ('residual_tie_draws', 'random_power_draws'):
            with self.subTest(missing=name):
                short = packet(g.STATE_FIELDS); del short[name]
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(short, lay)
        short_layout = layout(g.STATE_FIELDS); del short_layout['multihit_draws']
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.decode_state(packet(g.STATE_FIELDS), short_layout)
        # A malformed current packet refuses (it is never decoded as K's generation): wrong shape, boolean or float
        # cells, a boolean cell numpy would coerce into an integer array, and any column outside its bound.
        malformed = {
            'one seat': [[MULTIHIT_TOP_ROW]],
            'nineteen columns': [[MULTIHIT_TOP_ROW[:19], MULTIHIT_TOP_ROW[:19]]],
            'boolean bank': [[[False] * 20] * 2],
            'float cell': [[[1.0] + [0] * 19, [0] * 20]],
            'boolean cell': [[[True] + [0] * 19, [0] * 20]],
        }
        for case, value in malformed.items():
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: multihit_draws'):
                    g.decode_state(packet(g.STATE_FIELDS, multihit_draws=value), lay)
        # The complete W05 packet (PRE_LOCK_FIELDS) keeps its own bank and gains neutral lock leaves (W06).
        w05 = g.decode_state(packet(g.PRE_LOCK_FIELDS, multihit_draws=bank), layout(g.PRE_LOCK_FIELDS),
                             installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(w05.multihit_draws.tolist(), bank)
        self.assertEqual(w05.bide_source.tolist(), [[[-1] * 6] * 2])
        self.assertEqual(w05.lock_fatigue_draws.tolist(), [[0, 0]])
        for column, value in ((0, 8), (1, 16), (8, 16), (9, 100), (11, 100), (12, 60), (15, 60), (16, 4), (19, 4),
                              (5, -1)):
            row = [0] * 20; row[column] = value
            with self.subTest(column=column, value=value):
                with self.assertRaisesRegex(ValueError, 'outside its saved column bounds: multihit_draws'):
                    g.decode_state(packet(g.STATE_FIELDS, multihit_draws=[[[0] * 20, row]]), lay)
        # A malformed declared layout refuses for the current packet and for K's packet alike.
        for key, bad in (('shape', [20]), ('shape', [2, 19]), ('dtype', 'int64'), ('dtype', 'bool')):
            for fields in (g.STATE_FIELDS, g.PRE_MULTIHIT_FIELDS):
                with self.subTest(key=key, bad=bad, packet=len(fields)):
                    bad_layout = layout(g.STATE_FIELDS); bad_layout['multihit_draws'][key] = bad
                    with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: multihit_draws'):
                        g.decode_state(packet(fields), bad_layout)

    def test_w21_leaves_current_w05_historical_and_malformed_packets(self):
        # Gen 3 batch W21: a current packet keeps its own two leaves; the complete W17 packet decodes with -1 (no Quick
        # Claw roll) and the zero bank; one leaf alone, an older generation and malformed values refuse.
        lay = dict(r._state_layout())
        self.assertEqual((tuple(lay['quick_claw_draw']['shape']), lay['quick_claw_draw']['dtype']), ((), 'int32'))
        self.assertEqual((tuple(lay['held_extra_draws']['shape']), lay['held_extra_draws']['dtype']), ((2, 15), 'int32'))
        bank = [[[99] * 6 + [9] * 9, [1] + [0] * 14]]
        for draw in (-1, 0, 4):
            state = g.decode_state(packet(g.STATE_FIELDS, quick_claw_draw=[draw], held_extra_draws=bank), lay)
            self.assertEqual((state.quick_claw_draw.tolist(), state.held_extra_draws.tolist()), ([draw], bank))
        multihit = [[MULTIHIT_TOP_ROW, [0] * 20]]
        for pending in (False, True):
            old = packet(g.PRE_HELD_EXTRA_FIELDS, pending_residual=[pending], multihit_draws=multihit)
            for old_layout in (layout(g.PRE_HELD_EXTRA_FIELDS), lay):
                with self.subTest(pending=pending, layout=len(old_layout)):
                    state = g.decode_state(old, old_layout)
                    self.assertEqual((state.quick_claw_draw.dtype, state.quick_claw_draw.tolist()),
                                     (np.dtype('int32'), [-1]))
                    self.assertEqual((state.held_extra_draws.dtype, state.held_extra_draws.tolist()),
                                     (np.dtype('int32'), [[[0] * 15] * 2]))
                    self.assertEqual(state.multihit_draws.tolist(), multihit)
        for name in ('quick_claw_draw', 'held_extra_draws'):
            with self.subTest(missing=name):
                short = packet(g.STATE_FIELDS); del short[name]
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(short, lay)
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.decode_state(packet(g.PRE_MULTIHIT_FIELDS | {'quick_claw_draw', 'held_extra_draws'}), lay)
        for name, value in (('quick_claw_draw', [True]), ('quick_claw_draw', [1.0]), ('quick_claw_draw', [[0]]),
                            ('held_extra_draws', [[[0] * 14] * 2]), ('held_extra_draws', [[[0] * 15]]),
                            ('held_extra_draws', [[[True] + [0] * 14, [0] * 15]])):
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: ' + name):
                    g.decode_state(packet(g.STATE_FIELDS, **{name: value}), lay)
        for draw in (-2, 5):
            with self.subTest(draw=draw), self.assertRaisesRegex(
                    ValueError, 'outside its saved column bounds: quick_claw_draw'):
                g.decode_state(packet(g.STATE_FIELDS, quick_claw_draw=[draw]), lay)
        for column, value in ((0, 100), (5, 100), (6, 10), (14, 10), (13, -1)):
            row = [0] * 15; row[column] = value
            with self.subTest(column=column, value=value), self.assertRaisesRegex(
                    ValueError, 'outside its saved column bounds: held_extra_draws'):
                g.decode_state(packet(g.STATE_FIELDS, held_extra_draws=[[[0] * 15, row]]), lay)

    def test_bounce_accuracy_leaf_current_w26_historical_and_malformed_packets(self):
        # Gen 3 batch W27: the current packet decodes with its own saved bounce_accuracy copy; W26's complete packet
        # (PRE_BOUNCE_ACCURACY_FIELDS) decodes with the copy zero and its own multihit bank kept; the leaf on an older
        # generation and a malformed current packet refuse.
        lay = dict(r._state_layout())
        self.assertEqual((list(lay['bounce_accuracy_draws']['shape']), lay['bounce_accuracy_draws']['dtype']), ([2], 'int32'))
        for current_layout in (lay, layout(g.STATE_FIELDS)):
            current = g.decode_state(packet(g.STATE_FIELDS, bounce_accuracy_draws=[[4, 99]]), current_layout)
            self.assertEqual(current.bounce_accuracy_draws.dtype, np.dtype('int32'))
            self.assertEqual(current.bounce_accuracy_draws.tolist(), [[4, 99]])
        bank = [[MULTIHIT_TOP_ROW, [3] + [0] * 19]]
        for pending in (False, True):
            w26 = packet(g.PRE_BOUNCE_ACCURACY_FIELDS, pending_residual=[pending], multihit_draws=bank)
            for w26_layout in (layout(g.PRE_BOUNCE_ACCURACY_FIELDS), lay):
                with self.subTest(pending=pending, layout=len(w26_layout)):
                    historical = g.decode_state(w26, w26_layout)
                    self.assertEqual(historical.bounce_accuracy_draws.dtype, np.dtype('int32'))
                    self.assertEqual(historical.bounce_accuracy_draws.tolist(), [[0, 0]])
                    self.assertEqual(historical.multihit_draws.tolist(), bank)
                    self.assertEqual(historical.pending_residual.tolist(), [pending])
        for name in ('PRE_COPY_FIELDS', 'PRE_MULTIHIT_FIELDS', *OLDER_THAN_K):
            with self.subTest(older=name):
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(packet(getattr(g, name) | {'bounce_accuracy_draws'}), lay)
        for case, value in {'three columns': [[0, 0, 0]], 'one column': [[0]]}.items():
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, 'bounce_accuracy_draws'):
                    g.decode_state(packet(g.STATE_FIELDS, bounce_accuracy_draws=value), lay)


class OrdinaryPanelRootTests(unittest.TestCase):
    def test_saved_root_without_suspension_queue_fields_batches_with_neutral_defaults(self):
        template = empty_state(1)
        raw = {name: np.asarray(getattr(template, name))[0].tolist() for name in g.PRE_SUSPENSION_FIELDS}
        state = ordinary_panel._batched(raw, installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(np.asarray(state.queued_switch_target).dtype, np.dtype('int32'))
        self.assertEqual(np.asarray(state.queued_switch_target).tolist(), [[-1, -1]])
        self.assertEqual(np.asarray(state.queued_run_switch).dtype, np.dtype('bool'))
        self.assertEqual(np.asarray(state.queued_run_switch).tolist(), [[False, False]])
        current = dict(raw, queued_switch_target=[2, -1], queued_run_switch=[False, True])
        state = ordinary_panel._batched(current, installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(np.asarray(state.queued_switch_target).tolist(), [[2, -1]])
        self.assertEqual(np.asarray(state.queued_run_switch).tolist(), [[False, True]])
        missing = dict(raw); del missing['hp']
        with self.assertRaises(KeyError):
            ordinary_panel._batched(missing)


class SavedStreamPreSuspensionTests(unittest.TestCase):
    def test_compare_saved_decodes_pre_suspension_suspended_turns_preserving_shed_skin(self):
        template = empty_state(1)
        init_state = {name: np.repeat(np.asarray(getattr(template, name)), 2, axis=0).tolist()
                      for name in g.PRE_SUSPENSION_FIELDS}
        init_state['pending_residual'] = [False, True]
        init_state['shed_skin_draws'] = [[11, 22], [33, 44]]
        obs = dict(numeric_features=np.zeros((23, 132), np.float32).tolist(),
                   categorical_ids=np.zeros((23, 41), np.int32).tolist(),
                   token_type_ids=np.zeros((23,), np.int32).tolist(),
                   attention_mask=np.ones((23,), bool).tolist(),
                   legal_action_mask=np.ones((9,), bool).tolist())
        measured = dict(
            original_denominator=2,
            cohort=[dict(stream_id=101, team_indices=[0, 1]), dict(stream_id=102, team_indices=[1, 0])],
            initial_engine_state=init_state,
            initial_frame_input_witness=dict(
                owner_full_words=np.zeros((2, 2, 64, 16), np.int32).tolist(),
                owner_full_valid=np.zeros((2, 2, 64), bool).tolist(),
                owner_full_more=np.zeros((2, 2), bool).tolist()),
            initial_engine_observations=[
                dict(stream_id=101, owners={'0': obs}),
                dict(stream_id=102, owners={'1': obs}),
            ],
        )
        seen = []

        def collect(pool, teams, state, captured, catalog, **kwargs):
            seen.append((kwargs['root_ids'][0], state.pending_residual.tolist(), state.shed_skin_draws.tolist(),
                         state.queued_switch_target.tolist(), state.queued_run_switch.tolist()))
            return dict(rows=[dict(root_id=kwargs['root_ids'][0], state_status='UNKNOWN', owners=[])])

        with patch.object(saved.comparison, 'collect_constructors', side_effect=collect):
            saved.compare_saved(measured, None, None, showdown_root='/not-read', node='not-run', native_seed_start=700)
        self.assertEqual(seen, [
            (101, [False], [[11, 22]], [[-1, -1]], [[False, False]]),
            (102, [True], [[33, 44]], [[-1, -1]], [[False, False]]),
        ])

    @staticmethod
    def _measured(init_state):
        obs = dict(numeric_features=np.zeros((23, 132), np.float32).tolist(),
                   categorical_ids=np.zeros((23, 41), np.int32).tolist(),
                   token_type_ids=np.zeros((23,), np.int32).tolist(),
                   attention_mask=np.ones((23,), bool).tolist(),
                   legal_action_mask=np.ones((9,), bool).tolist())
        return dict(
            original_denominator=2,
            cohort=[dict(stream_id=101, team_indices=[0, 1]), dict(stream_id=102, team_indices=[1, 0])],
            initial_engine_state=init_state,
            initial_frame_input_witness=dict(
                owner_full_words=np.zeros((2, 2, 64, 16), np.int32).tolist(),
                owner_full_valid=np.zeros((2, 2, 64), bool).tolist(),
                owner_full_more=np.zeros((2, 2), bool).tolist()),
            initial_engine_observations=[
                dict(stream_id=101, owners={'0': obs}),
                dict(stream_id=102, owners={'1': obs}),
            ],
        )

    def test_compare_saved_multihit_current_k_historical_and_malformed_packets(self):
        # Gen 3 batch W05 (finite_stream_comparison_saved.compare_saved): a current batch keeps its own saved multihit
        # copy; K's complete W13 batch (PRE_MULTIHIT_FIELDS) is restored by restore_state with the zero bank; a malformed
        # current batch raises before any root is decoded; an older generation plus multihit_draws is not in
        # STATE_SCHEMAS and every root is reported missing, without decoding.
        template = empty_state(1)

        def batch(fields):
            return {name: np.repeat(np.asarray(getattr(template, name)), 2, axis=0).tolist() for name in fields}

        seen = []

        def collect(pool, teams, state, captured, catalog, **kwargs):
            seen.append((kwargs['root_ids'][0], np.asarray(state.pending_residual).tolist(),
                         np.asarray(state.multihit_draws).tolist(), np.asarray(state.residual_tie_draws).tolist()))
            return dict(rows=[dict(root_id=kwargs['root_ids'][0], state_status='UNKNOWN', owners=[])])

        def run(init_state):
            seen.clear()
            with patch.object(saved.comparison, 'collect_constructors', side_effect=collect):
                return saved.compare_saved(self._measured(init_state), None, None, showdown_root='/not-read',
                                           node='not-run', native_seed_start=700)

        zero_ties = [0] * 8
        # Current.
        banks = [[MULTIHIT_TOP_ROW, [3] + [0] * 19], [[0] * 20, [1] * 20]]
        current = batch(g.STATE_FIELDS); current['pending_residual'] = [False, True]; current['multihit_draws'] = banks
        run(current)
        self.assertEqual(seen, [(101, [False], [banks[0]], [zero_ties]), (102, [True], [banks[1]], [zero_ties])])
        # K historical, closed and suspended.
        k_batch = batch(g.PRE_MULTIHIT_FIELDS); k_batch['pending_residual'] = [False, True]
        k_batch['residual_tie_draws'] = [[1, 0, 1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]]
        run(k_batch)
        self.assertEqual(seen, [(101, [False], [[[0] * 20] * 2], [[1, 0, 1, 0, 0, 0, 0, 0]]),
                                (102, [True], [[[0] * 20] * 2], [[0, 1, 0, 0, 0, 0, 0, 0]])])
        # Malformed current batch: refused whole, nothing collected.
        out_of_bound = [[[0] * 20, [0] * 20], [[0] * 20, [0] * 19 + [4]]]   # column 19's bound is 4
        malformed = {
            'column outside its bound': (out_of_bound, 'outside its saved column bounds: multihit_draws'),
            'nineteen columns': ([[[0] * 19] * 2] * 2, 'actual state shape/type changed: multihit_draws'),
            'boolean cell': ([[[True] + [0] * 19, [0] * 20], [[0] * 20] * 2],
                             'actual state shape/type changed: multihit_draws'),
        }
        for case, (value, message) in malformed.items():
            with self.subTest(case=case):
                bad = batch(g.STATE_FIELDS); bad['multihit_draws'] = value
                with self.assertRaisesRegex(ValueError, message):
                    run(bad)
                self.assertEqual(seen, [])
        # An older generation plus multihit_draws, or the current layout with an earlier saved copy removed.
        older = [getattr(g, name) | {'multihit_draws'} for name in OLDER_THAN_K[:2]]
        for fields in (*older, g.STATE_FIELDS - {'residual_tie_draws'}):
            with self.subTest(fields=len(fields)):
                result = run(batch(fields))
                self.assertEqual(seen, [])
                self.assertEqual([row['error']['type'] for row in result['rows']],
                                 ['MISSING_ACTUAL_CONSTRUCTOR_CAPTURE'] * 2)


class HistoricalTruantTests(unittest.TestCase):
    """Historical state restoration for Truant's volatile bit (TRUANT = 256) on stamped pre-PR-3 layouts."""

    @staticmethod
    def _truant_table():
        import jax.numpy as j
        from gpu_engine import effects, entry, pursuit, transition
        meta = {'vocabulary': {
            'moves': ['_none', 'splash', 'slackoff', 'struggle', 'pursuit'],
            'abilities': ['_none', 'truant', 'trace', 'swarm'],
            'types': ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost',
                      'steel', 'fire', 'water', 'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark'],
            'items': ['_none'], 'species': ['_none', 'slaking', 'gardevoir'],
        }}
        return transition.MoveTable(
            j.array([0, 0, 0, 50, 40]), j.array([0, 1, 1, 0, 17]),
            j.array([False, False, False, True, False]), j.full(5, 100),
            j.ones(5, bool), j.zeros(5, j.int32), j.ones((18, 18), j.int32),
            j.ones((18, 18), j.int32), j.array(3),
            effects=effects.from_metadata(meta), entry=entry.from_metadata(meta),
            pursuit=pursuit.from_metadata(meta))

    @staticmethod
    def _live_slaking(*, move_id=2, ability=1, base_ability=1, truant_loaf=True, volatile=0):
        import jax.numpy as j
        s = empty_state(1, seed=71)
        return s._replace(
            hp=j.full_like(s.hp, 1000).at[0, 0, 0].set(100),
            max_hp=j.full_like(s.max_hp, 1000),
            level=j.full_like(s.level, 100),
            stats=j.full_like(s.stats, 200).at[:, 0, :, 5].set(301),
            pp=j.full_like(s.pp, 8),
            moves=j.ones_like(s.moves).at[0, 0, 0, 0].set(move_id),
            ability=s.ability.at[0, 0, 0].set(ability),
            base_ability=s.base_ability.at[0, 0, 0].set(base_ability),
            truant_loaf=s.truant_loaf.at[0, 0, 0].set(truant_loaf),
            volatile=s.volatile.at[0, 0, 0].set(j.uint32(volatile)),
            types=s.types.at[..., 0].set(1),
            done=j.zeros_like(s.done),
            entry_pending=j.zeros_like(s.entry_pending),
        )

    @staticmethod
    def _packet_from(state, fields, **overrides):
        out = {}
        for name in fields:
            arr = np.asarray(getattr(state, name))
            if name == 'effect_draws' and fields == g.PRE_TRANSFORM_FIELDS:
                arr = arr[..., :4]
            out[name] = arr.tolist()
        out.update(overrides)
        return out

    @staticmethod
    def _layout_for(fields):
        lay = layout(fields)
        if fields == g.PRE_TRANSFORM_FIELDS:
            lay['effect_draws'] = dict(shape=[2, 4], dtype='int32')
        return lay

    def test_historical_native_truant_binds_volatile_and_loafs_in_step(self):
        import jax
        import jax.numpy as j
        from gpu_engine import transition

        to_device = lambda state: jax.tree.map(j.asarray, state)
        table = self._truant_table()
        # 1. Ordinary move (Slack Off): restored historical active Slaking with truant_loaf=True, volatile=0 must loaf.
        base = self._live_slaking(move_id=2, ability=1, base_ability=1, truant_loaf=True, volatile=0)
        for fields in (g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS, g.PRE_TRANSFORM_FIELDS):
            with self.subTest(route='decode_state', schema=len(fields)):
                restored = _decode(self._packet_from(base, fields), self._layout_for(fields),
                                   installations=g.FRESH_CONSTRUCTION)
                self.assertEqual(int(restored.volatile[0, 0, 0]), TRUANT)
                self.assertTrue(bool(restored.truant_loaf[0, 0, 0]))
                after_loaf = transition.step(to_device(restored), j.array([[0, 0]]), table).state
                self.assertEqual((int(after_loaf.hp[0, 0, 0]), int(after_loaf.pp[0, 0, 0, 0]),
                                  bool(after_loaf.truant_loaf[0, 0, 0]),
                                  int(after_loaf.volatile[0, 0, 0]) & TRUANT), (100, 8, False, 0))
                after_act = transition.step(after_loaf, j.array([[0, 0]]), table).state
                self.assertEqual((int(after_act.hp[0, 0, 0]), int(after_act.pp[0, 0, 0, 0]),
                                  bool(after_act.truant_loaf[0, 0, 0]),
                                  int(after_act.volatile[0, 0, 0]) & TRUANT), (600, 7, True, TRUANT))

        # 2. ordinary_panel._batched: same loafing native Slaking root without attract_source binds TRUANT and loafs.
        raw = {name: np.asarray(getattr(base, name))[0].tolist() for name in g.PRE_SUSPENSION_FIELDS}
        batched = _batched(raw, installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(int(batched.volatile[0, 0, 0]), TRUANT)
        after_panel = transition.step(to_device(batched), j.array([[0, 0]]), table).state
        self.assertEqual((int(after_panel.hp[0, 0, 0]), int(after_panel.pp[0, 0, 0, 0])), (100, 8))

        # 3. Pursuit: restored historical loafing Slaking must NOT intercept a switching foe.
        pursuit_base = self._live_slaking(move_id=4, ability=1, base_ability=1, truant_loaf=True, volatile=0)
        restored_p = _decode(
            self._packet_from(pursuit_base, g.PRE_SUSPENSION_FIELDS), self._layout_for(g.PRE_SUSPENSION_FIELDS),
            installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(int(restored_p.volatile[0, 0, 0]), TRUANT)
        after_p = transition.step(to_device(restored_p), j.array([[0, 4]]), table).state
        self.assertEqual(int(after_p.pp[0, 0, 0, 0]), 8)
        self.assertEqual(int(after_p.hp[0, 1, 0]), 1000)
        self.assertFalse(bool(after_p.truant_loaf[0, 0, 0]))
        self.assertEqual(int(after_p.volatile[0, 0, 0]) & TRUANT, 0)

        # 4. Contrast: a CURRENT (STATE_FIELDS) state with truant_loaf=True and volatile=0 is a December split;
        #    decode_state preserves volatile=0 verbatim and the December step ACTS (proving step reads the bit).
        current_split = g.decode_state(self._packet_from(base, g.STATE_FIELDS), self._layout_for(g.STATE_FIELDS))
        self.assertEqual(int(current_split.volatile[0, 0, 0]), 0)
        after_split = transition.step(to_device(current_split), j.array([[0, 0]]), table).state
        self.assertEqual((int(after_split.hp[0, 0, 0]), int(after_split.pp[0, 0, 0, 0])), (600, 7))

        # 5. Other volatile bits (LEECH_SEED | ATTRACT) are preserved alongside the newly bound TRUANT bit.
        seeded = self._live_slaking(move_id=2, ability=1, base_ability=1, truant_loaf=True,
                                    volatile=LEECH_SEED | ATTRACT)
        restored_seeded = _decode(
            self._packet_from(seeded, g.PRE_SUSPENSION_FIELDS), self._layout_for(g.PRE_SUSPENSION_FIELDS),
            installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(int(restored_seeded.volatile[0, 0, 0]), LEECH_SEED | ATTRACT | TRUANT)
        self.assertEqual(int(restored_seeded.attract_source[0, 0, 0]), 0)

        # 6. Bench and fainted slots with truant_loaf=True keep TRUANT clear (clearVolatile).
        bench_and_dead = self._live_slaking(move_id=2, ability=1, base_ability=1, truant_loaf=False, volatile=0)
        bench_and_dead = bench_and_dead._replace(
            truant_loaf=bench_and_dead.truant_loaf.at[0, 0, 1].set(True).at[0, 1, 0].set(True),
            ability=bench_and_dead.ability.at[0, 0, 1].set(1).at[0, 1, 0].set(1),
            base_ability=bench_and_dead.base_ability.at[0, 0, 1].set(1).at[0, 1, 0].set(1),
            hp=bench_and_dead.hp.at[0, 1, 0].set(0),
        )
        restored_bd = _decode(
            self._packet_from(bench_and_dead, g.PRE_SUSPENSION_FIELDS), self._layout_for(g.PRE_SUSPENSION_FIELDS),
            installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(int(restored_bd.volatile[0, 0, 1]) & TRUANT, 0)
        self.assertEqual(int(restored_bd.volatile[0, 1, 0]) & TRUANT, 0)

        # 7. finite_stream_comparison_saved.compare_saved routes through restore_state and binds TRUANT.
        init_state = {name: np.asarray(getattr(base, name)).tolist() for name in g.PRE_SUSPENSION_FIELDS}
        obs = dict(numeric_features=np.zeros((23, 132), np.float32).tolist(),
                   categorical_ids=np.zeros((23, 41), np.int32).tolist(),
                   token_type_ids=np.zeros((23,), np.int32).tolist(),
                   attention_mask=np.ones((23,), bool).tolist(),
                   legal_action_mask=np.ones((9,), bool).tolist())
        measured = dict(
            original_denominator=1,
            cohort=[dict(stream_id=201, team_indices=[0, 1])],
            initial_engine_state=init_state,
            initial_frame_input_witness=dict(
                owner_full_words=np.zeros((1, 2, 64, 16), np.int32).tolist(),
                owner_full_valid=np.zeros((1, 2, 64), bool).tolist(),
                owner_full_more=np.zeros((1, 2), bool).tolist()),
            initial_engine_observations=[dict(stream_id=201, owners={'0': obs})],
        )
        seen_vol = []

        def collect(pool, teams, state, captured, catalog, **kwargs):
            seen_vol.append(int(state.volatile[0, 0, 0]))
            return dict(rows=[dict(root_id=kwargs['root_ids'][0], state_status='UNKNOWN', owners=[])])

        with patch.object(saved.comparison, 'collect_constructors', side_effect=collect):
            saved.compare_saved(measured, _NO_CONSUMED_POOL, None, showdown_root='/not-read', node='not-run',
                                native_seed_start=700)
        self.assertEqual(seen_vol, [TRUANT])

    def test_historical_ambiguous_truant_trace_and_copies_refuse_by_name(self):
        # Living active Trace holder (ability=truant != base_ability=trace) with truant_loaf=True refuses by name.
        traced = self._live_slaking(ability=1, base_ability=2, truant_loaf=True, volatile=0)
        for fields in (g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS, g.PRE_TRANSFORM_FIELDS):
            with self.subTest(case='trace', schema=len(fields)):
                with self.assertRaisesRegex(ValueError, 'ambiguous historical Truant phase'):
                    g.decode_state(self._packet_from(traced, fields), self._layout_for(fields))
        raw_traced = {name: np.asarray(getattr(traced, name))[0].tolist() for name in g.PRE_SUSPENSION_FIELDS}
        with self.assertRaisesRegex(ValueError, 'ambiguous historical Truant phase'):
            ordinary_panel._batched(raw_traced)

        # Living active Transformed copy with truant_loaf=True refuses by name.
        transformed = self._live_slaking(ability=1, base_ability=1, truant_loaf=True, volatile=0)
        transformed = transformed._replace(transformed=np.array([[True, False]]))
        for fields in (g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS):
            with self.subTest(case='transformed', schema=len(fields)):
                with self.assertRaisesRegex(ValueError, 'ambiguous historical Truant phase'):
                    g.decode_state(self._packet_from(transformed, fields), self._layout_for(fields))
        raw_transformed = {name: np.asarray(getattr(transformed, name))[0].tolist() for name in g.PRE_SUSPENSION_FIELDS}
        with self.assertRaisesRegex(ValueError, 'ambiguous historical Truant phase'):
            ordinary_panel._batched(raw_transformed)

        # Unset ability (0) with truant_loaf=True refuses by name.
        unset = self._live_slaking(ability=0, base_ability=0, truant_loaf=True, volatile=0)
        with self.assertRaisesRegex(ValueError, 'ambiguous historical Truant phase'):
            g.decode_state(self._packet_from(unset, g.PRE_SUSPENSION_FIELDS), self._layout_for(g.PRE_SUSPENSION_FIELDS))

        # Historical packet that already carries TRUANT (256) refuses by name.
        already_bit = self._live_slaking(ability=1, base_ability=1, truant_loaf=True, volatile=TRUANT)
        with self.assertRaisesRegex(ValueError, 'unexpected historical Truant volatile bit'):
            g.decode_state(self._packet_from(already_bit, g.PRE_SUSPENSION_FIELDS),
                           self._layout_for(g.PRE_SUSPENSION_FIELDS))
        raw_bit = {name: np.asarray(getattr(already_bit, name))[0].tolist() for name in g.PRE_SUSPENSION_FIELDS}
        with self.assertRaisesRegex(ValueError, 'unexpected historical Truant volatile bit'):
            ordinary_panel._batched(raw_bit)

        # Current layout (STATE_FIELDS / ordinary_panel._batched with attract_source) preserves split Trace literally.
        current_traced = g.decode_state(self._packet_from(traced, g.STATE_FIELDS), self._layout_for(g.STATE_FIELDS))
        self.assertTrue(bool(current_traced.truant_loaf[0, 0, 0]))
        self.assertEqual(int(current_traced.volatile[0, 0, 0]), 0)
        raw_current_traced = {name: np.asarray(getattr(traced, name))[0].tolist() for name in g.STATE_FIELDS}
        batched_current = ordinary_panel._batched(raw_current_traced)
        self.assertTrue(bool(batched_current.truant_loaf[0, 0, 0]))
        self.assertEqual(int(batched_current.volatile[0, 0, 0]), 0)

    def test_historical_non_truant_state_has_unchanged_bytes(self):
        import json

        # Includes: non-Truant active with Leech Seed + Ingrain + Attract, a non-Truant Trace holder
        # (ability=3 'swarm' != base_ability=2 'trace', truant_loaf=False), and a native Truant holder on an ACT turn.
        base = self._live_slaking(ability=3, base_ability=2, truant_loaf=False, volatile=LEECH_SEED | ROOTED | ATTRACT)
        base = base._replace(
            ability=base.ability.at[0, 1, 0].set(1),
            base_ability=base.base_ability.at[0, 1, 0].set(1),
            truant_loaf=base.truant_loaf.at[0, 1, 0].set(False),
        )
        for fields in (g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS, g.PRE_TRANSFORM_FIELDS):
            with self.subTest(route='decode_state', schema=len(fields)):
                p = self._packet_from(base, fields)
                restored = _decode(p, self._layout_for(fields), installations=g.FRESH_CONSTRUCTION)
                for name in fields:
                    expected = np.asarray(getattr(base, name))
                    actual = np.asarray(getattr(restored, name))
                    if name == 'effect_draws' and fields == g.PRE_TRANSFORM_FIELDS:
                        actual = actual[..., :4]
                        expected = expected[..., :4]
                    self.assertEqual(actual.dtype, expected.dtype, name)
                    self.assertEqual(actual.tobytes(), expected.tobytes(), name)
        raw = {name: np.asarray(getattr(base, name))[0].tolist() for name in g.PRE_SUSPENSION_FIELDS}
        batched = _batched(raw, installations=g.FRESH_CONSTRUCTION)
        self.assertEqual(batched.volatile.dtype, np.dtype('uint32'))
        self.assertEqual(batched.volatile.tobytes(), np.asarray(base.volatile, dtype=np.uint32).tobytes())
        for name in g.PRE_SUSPENSION_FIELDS:
            expected_raw = np.asarray([raw[name]], dtype=np.uint32 if name in ('keys', 'volatile') else None)
            actual = np.asarray(getattr(batched, name))
            self.assertEqual(actual.dtype, expected_raw.dtype, name)
            self.assertEqual(actual.tobytes(), expected_raw.tobytes(), name)

        # Real committed pre-Shed-Skin historical fixture decodes with unchanged volatile bytes.
        fixture = json.loads((Path(__file__).parent / 'fixtures/state_schemas/pre_shed_skin_6caf071b.json').read_text())
        decoded = g.decode_state(fixture['packet'], fixture['layout'], installations=g.FRESH_CONSTRUCTION)
        expected_vol = np.asarray(fixture['packet']['volatile'], dtype=np.uint32)
        self.assertEqual(decoded.volatile.tobytes(), expected_vol.tobytes())

    def test_historical_truant_volatile_follows_replay_rule_registry(self):
        from pokezero import replay_rules as rr

        native = self._live_slaking(ability=1, base_ability=1, truant_loaf=True, volatile=0)
        traced = self._live_slaking(ability=1, base_ability=2, truant_loaf=True, volatile=0)
        native_vals = {name: np.asarray(getattr(native, name)) for name in g.PRE_SUSPENSION_FIELDS}
        traced_vals = {name: np.asarray(getattr(traced, name)) for name in g.PRE_SUSPENSION_FIELDS}

        clock_only = rr.described_rules(rr.CHAMPION_REVISION)
        clock_and_vol = rr.described_rules(rr.SUCCESSOR_REVISION)
        self.assertEqual(clock_only.truant_state, 'clock_only')
        self.assertEqual(clock_and_vol.truant_state, 'clock_and_volatile')

        # Under clock_only (April), historical volatile bytes are unchanged for both native and Trace.
        self.assertEqual(g.historical_truant_volatile(native_vals, rules=clock_only).tobytes(),
                         native_vals['volatile'].tobytes())
        self.assertEqual(g.historical_truant_volatile(traced_vals, rules=clock_only).tobytes(),
                         traced_vals['volatile'].tobytes())

        # Under engine_rules() / clock_and_volatile (December), native binds TRUANT and Trace refuses by name.
        self.assertEqual(int(g.historical_truant_volatile(native_vals)[0, 0, 0]), TRUANT)
        self.assertEqual(g.historical_truant_volatile(native_vals).tobytes(),
                         g.historical_truant_volatile(native_vals, rules=clock_and_vol).tobytes())
        with self.assertRaisesRegex(ValueError, 'ambiguous historical Truant phase'):
            g.historical_truant_volatile(traced_vals, rules=clock_and_vol)


if __name__ == '__main__':
    unittest.main()
