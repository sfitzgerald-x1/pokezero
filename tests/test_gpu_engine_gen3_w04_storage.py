"""Gen 3 batch W04: historical saved-state compatibility for the four side-condition counters.

W04 appends reflect_counter, light_screen_counter, safeguard_counter and mist_counter ([B,2] int32) to BattleState.
Saved storage made before W04 lacks them. The three storage readers (finite_gameplay_comparison.decode_state /
restore_state, ordinary_panel._batched and finite_stream_comparison_saved.compare_saved) must:
- restore a recognised historical layout with all four counters zero;
- refuse a partial layout (some counters only) and a current layout with one counter missing;
- pass a current layout through unchanged (no restoration).

The field lists here are written out locally, not read from the module under test, so that on the code before this
fix the historical case fails for the reason the fix addresses: the complete pre-W04 layout used to be the current
schema and was built straight into BattleState, which then lacks the four new leaves (TypeError).
"""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import device_recorded_reencoding as r
from gpu_engine import finite_gameplay_comparison as g
from gpu_engine import finite_stream_comparison_saved as saved
from gpu_engine import ordinary_panel
from gpu_engine.state import BattleState, empty_state

W04 = ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter')
CURRENT = frozenset(BattleState._fields)
# Fixed historical generations (wave-1 round-2 verdict, inherited guard omissions), never "today's tree minus the later
# leaves": a leaf appended by any later batch (W13's residual_tie_draws, or a future wave's) must not leak into a
# historical layout. PRE_W04_ORDER is the complete BattleState field order before W04, written out locally from the
# pre-W04 tree (gpu_engine/state.py BattleState ending at attract_source; the same set as that tree's
# finite_gameplay_comparison.STATE_FIELDS = PRE_SUSPENSION_FIELDS | queue leaves | attract_source).
PRE_W04_ORDER = (
    'species', 'level', 'hidden_power_type', 'hidden_power_power', 'happiness', 'gender', 'types', 'base_types', 'stats',
    'hp', 'max_hp', 'status', 'status_counter', 'sleep_skipped', 'rest_origin', 'moves', 'pp', 'disabled', 'choice_move',
    'last_move', 'last_action_kind', 'last_action_index', 'encore_move', 'encore_counter', 'charge_move', 'charge_counter',
    'item', 'ability', 'base_ability', 'boosts', 'volatile', 'confusion_counter', 'protect_counter', 'substitute_hp',
    'active', 'entry_pending', 'active_turns', 'trapped', 'trap_source', 'forced_switch', 'baton_pass', 'queued_actor',
    'queued_actions', 'queued_stall', 'pending_residual', 'residual_draws', 'phazing_draws', 'secondary_draws',
    'sleep_talk_draws', 'replacement_count', 'spikes', 'wish_counter', 'wish_amount', 'weather', 'weather_counter', 'turn',
    'keys', 'done', 'winner', 'truant_loaf', 'item_knocked', 'effect_draws', 'recharge_counter', 'perish_counter',
    'yawn_counter', 'partial_trap_counter', 'partial_trap_source', 'transformed', 'transform_species', 'transform_stats',
    'transform_moves', 'transform_pp', 'transform_hidden_power', 'shed_skin_draws', 'queued_switch_target',
    'queued_run_switch', 'attract_source')
# Gen 3 batch W03b appended random_power_draws after W04; the wave-1 integration (W13 binding) appended
# residual_tie_draws after that (tests/test_gpu_engine_gen3_w03b_storage.py covers the W03b leaf's own schemas).
W03B = ('random_power_draws',)
W13 = ('residual_tie_draws',)
# Wave 2 (W05) appended multihit_draws after W13's copy; wave 3 (W08, W12) and wave 4 (W16) appended seven leaves;
# wave 5 (W06) appends its ten M03 lock leaves after that, in this order (state.py).
W05 = ('multihit_draws',)
W08 = ('future_counter', 'future_move', 'future_damage', 'future_source', 'delayed_accuracy_draws')
W12 = ('active_move_actions',)
W16 = ('stockpile_layers',)
W06 = ('locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source', 'locked_stamp', 'lock_clock',
       'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws')
PRE_W04 = frozenset(PRE_W04_ORDER)   # the complete layout before W04 (attract_source and the queue leaves kept)
W04_COMPLETE = PRE_W04 | frozenset(W04)          # the complete W04 layout (= the complete layout before W03b)
W03B_COMPLETE = W04_COMPLETE | frozenset(W03B)   # the complete W03b layout (= the complete layout before W13)
W13_COMPLETE = W03B_COMPLETE | frozenset(W13)    # the complete W13 layout (= the complete layout before W05)
W05_COMPLETE = W13_COMPLETE | frozenset(W05)     # the complete W05 layout (= the complete layout before W08)
W08_COMPLETE = W05_COMPLETE | frozenset(W08)
W12_COMPLETE = W08_COMPLETE | frozenset(W12)
W16_COMPLETE = W12_COMPLETE | frozenset(W16)     # the complete Wave 4 layout (= the complete layout before W06)
LIVE = {'reflect_counter': [[5, 0]], 'light_screen_counter': [[0, 3]], 'safeguard_counter': [[1, 4]],
        'mist_counter': [[2, 2]]}


def packet(fields, **overrides):
    template = empty_state(1)
    out = {name: np.asarray(getattr(template, name)).tolist() for name in fields}
    out.update(overrides)
    return out


def layout(fields):
    template = empty_state(1)
    return {name: dict(shape=list(np.asarray(getattr(template, name)).shape[1:]),
                       dtype=str(np.asarray(getattr(template, name)).dtype)) for name in fields}


def root(fields, **overrides):
    """One unbatched saved root (ordinary_panel._batched's input)."""
    template = empty_state(1)
    out = {name: np.asarray(getattr(template, name))[0].tolist() for name in fields}
    out.update(overrides)
    return out


class SchemaDeclarationTests(unittest.TestCase):
    def test_the_fixed_generations_are_the_actual_field_order(self):
        """The fixed generations are BattleState's actual prefix, in order: the complete pre-W04 layout, then W04's four
        counters, then W03b's copy, then W13's copy. A later batch may append after them; none may move them."""
        fields = BattleState._fields
        k = len(PRE_W04_ORDER)
        self.assertEqual(fields[:k], PRE_W04_ORDER)
        self.assertEqual(fields[k:k + 4], W04)
        self.assertEqual(fields[k + 4:k + 5], W03B)
        self.assertEqual(fields[k + 5:k + 6], W13)
        self.assertEqual(fields[k + 6:k + 7], W05)
        # Wave 3-4's seven leaves (W08, W12, W16), then W06's ten leaves, contiguous and in order.
        self.assertEqual(fields[k + 7:k + 14], W08 + W12 + W16)
        self.assertEqual(fields[k + 14:k + 14 + len(W06)], W06)
        self.assertEqual(len(PRE_W04), len(PRE_W04_ORDER))   # no duplicate in the literal
        # Omission negatives: the historical layout carries none of the later leaves.
        for name in (*W04, *W03B, *W13, *W05, *W08, *W12, *W16, *W06):
            self.assertNotIn(name, PRE_W04, name)
        for name in W06:
            self.assertNotIn(name, W16_COMPLETE, name)
        self.assertTrue(PRE_W04 < W04_COMPLETE < W03B_COMPLETE < W13_COMPLETE < W05_COMPLETE < W08_COMPLETE < W12_COMPLETE < W16_COMPLETE <= CURRENT)
        self.assertTrue(set(W06) <= CURRENT)

    def test_the_pre_w04_layout_is_declared_and_distinct_from_the_current_one(self):
        self.assertTrue(set(W04) <= CURRENT)
        self.assertEqual(g.SIDE_CONDITION_FIELDS, W04)
        self.assertEqual(g.PRE_SIDE_CONDITION_FIELDS, PRE_W04)
        self.assertEqual(g.PRE_RANDOM_POWER_FIELDS, W04_COMPLETE)
        self.assertEqual(g.STATE_FIELDS, CURRENT)
        self.assertIn(PRE_W04, g.STATE_SCHEMAS)
        self.assertIn(W04_COMPLETE, g.STATE_SCHEMAS)
        self.assertIn(CURRENT, g.STATE_SCHEMAS)
        # Exactly the layouts from W04 on carry the counters; every layout before W04 carries none of them.
        for schema in g.STATE_SCHEMAS:
            with self.subTest(fields=len(schema)):
                carried = set(W04) & schema
                self.assertIn(carried, (set(), set(W04)))
                self.assertEqual(bool(carried), W04_COMPLETE <= schema)
        # No partial side-condition layout is a schema, on the complete W04 layout itself, on every later fixed
        # generation (W03b, W13, W05) and on the current layout.
        self.assertIn(W13_COMPLETE, g.STATE_SCHEMAS)
        self.assertIn(W05_COMPLETE, g.STATE_SCHEMAS)
        for base in (W04_COMPLETE, W03B_COMPLETE, W13_COMPLETE, W05_COMPLETE, CURRENT):
            for k in range(1, len(W04)):
                for dropped in (W04[:k], W04[k:]):
                    with self.subTest(base=len(base), dropped=dropped):
                        self.assertNotIn(base - frozenset(dropped), g.STATE_SCHEMAS)
            for name in W04:
                with self.subTest(base=len(base), missing=name):
                    self.assertNotIn(base - {name}, g.STATE_SCHEMAS)
        # The pre-W04 layout with any later generation's leaf (but not the counters) is not a schema either.
        for later in (W03B, W13, W03B + W13, W06, W03B + W13 + W05 + W06):
            with self.subTest(later=later):
                self.assertNotIn(PRE_W04 | frozenset(later), g.STATE_SCHEMAS)


class DecodeStateTests(unittest.TestCase):
    def assert_zero_counters(self, state):
        for name in W04:
            value = np.asarray(getattr(state, name))
            self.assertEqual((value.shape, value.dtype, value.tolist()), ((1, 2), np.dtype('int32'), [[0, 0]]), name)

    def test_a_historical_pre_w04_record_restores_with_four_zero_counters(self):
        source = [[[-1] * 6, [-1] * 6]]; source[0][0][2] = 4
        p = packet(PRE_W04, hp=[[[123] * 6] * 2], queued_switch_target=[[3, -1]], attract_source=source,
                   shed_skin_draws=[[17, 83]])
        for lay in (layout(PRE_W04), dict(r._state_layout())):
            with self.subTest(layout=len(lay)):
                state = g.decode_state(p, lay, installations=g.FRESH_CONSTRUCTION)
                self.assertIsInstance(state, BattleState)
                self.assert_zero_counters(state)
                # The later generations' saved copies are restored zero too (W03b [1,2], W13 [1,8]).
                for name, width in (('random_power_draws', 2), ('residual_tie_draws', 8)):
                    value = np.asarray(getattr(state, name))
                    self.assertEqual((value.shape, value.dtype, value.tolist()),
                                     ((1, width), np.dtype('int32'), [[0] * width]), name)
                # Every stored leaf is kept literally: the pre-W04 layout already carries attract_source and the queue
                # leaves, so neither the historical source binding nor the queue defaults apply.
                for name in PRE_W04:
                    self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)

    def test_older_historical_layouts_also_restore_with_four_zero_counters(self):
        for fields in (g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS):
            self.assert_zero_counters(g.decode_state(packet(fields), layout(fields),
                                                     installations=g.FRESH_CONSTRUCTION))

    def test_restore_state_restores_only_complete_recognised_layouts(self):
        values, old = g._state_values(packet(PRE_W04), layout(PRE_W04))
        self.assertTrue(old)
        self.assert_zero_counters(g.restore_state(values, installations=g.FRESH_CONSTRUCTION))
        partial = dict(values, reflect_counter=np.zeros((1, 2), np.int32))
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.restore_state(partial)
        short = dict(values); del short['attract_source']
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.restore_state(short)

    def test_a_partial_layout_refuses(self):
        lay = dict(r._state_layout())
        for present in (W04[:1], W04[:2], W04[1:], ('safeguard_counter', 'mist_counter')):
            with self.subTest(present=present):
                p = packet(PRE_W04 | frozenset(present))
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(p, lay)
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(p, layout(PRE_W04 | frozenset(present)))

    def test_a_current_layout_missing_one_counter_refuses(self):
        lay = dict(r._state_layout())
        for name in W04:
            with self.subTest(missing=name):
                p = packet(CURRENT, **LIVE); del p[name]
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    g.decode_state(p, lay)

    def test_a_current_layout_round_trips_unchanged_without_restoration(self):
        p = packet(CURRENT, hp=[[[77] * 6] * 2], **LIVE)
        with patch.object(g, 'restore_state', side_effect=AssertionError('current layout restored')):
            state = g.decode_state(p, dict(r._state_layout()))
        for name in CURRENT:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)
        for name in W04:
            self.assertEqual(np.asarray(getattr(state, name)).dtype, np.dtype('int32'), name)

    def test_a_historical_layout_spec_for_a_counter_is_still_checked(self):
        bad = copy.deepcopy(layout(CURRENT))
        bad['mist_counter']['dtype'] = 'bool'
        with self.assertRaisesRegex(ValueError, 'mist_counter'):
            g.decode_state(packet(PRE_W04), bad)
        bad = copy.deepcopy(layout(CURRENT))
        bad['reflect_counter']['shape'] = [2, 6]
        with self.assertRaisesRegex(ValueError, 'reflect_counter'):
            g.decode_state(packet(PRE_W04), bad)

    def test_wrong_shape_counter_on_a_current_layout_refuses(self):
        p = packet(CURRENT, **LIVE); p['light_screen_counter'] = [[0, 0, 0]]
        with self.assertRaisesRegex(ValueError, 'light_screen_counter'):
            g.decode_state(p, dict(r._state_layout()))


class OrdinaryPanelTests(unittest.TestCase):
    def assert_zero_counters(self, state):
        for name in W04:
            value = np.asarray(getattr(state, name))
            self.assertEqual((value.shape, value.dtype, value.tolist()), ((1, 2), np.dtype('int32'), [[0, 0]]), name)

    def test_a_historical_root_batches_with_four_zero_counters(self):
        raw = root(PRE_W04, queued_switch_target=[2, -1])
        state = ordinary_panel._batched(raw, installations=g.FRESH_CONSTRUCTION)
        self.assert_zero_counters(state)
        self.assertEqual(np.asarray(state.queued_switch_target).tolist(), [[2, -1]])
        self.assert_zero_counters(ordinary_panel._batched(root(g.PRE_SUSPENSION_FIELDS),
                                                          installations=g.FRESH_CONSTRUCTION))

    def test_a_partial_root_refuses(self):
        for present in (W04[:1], W04[:3], W04[2:]):
            with self.subTest(present=present):
                raw = root(PRE_W04 | frozenset(present))
                with self.assertRaisesRegex(ValueError, 'partial side-condition layout'):
                    ordinary_panel._batched(raw)

    def test_a_current_root_missing_one_counter_refuses(self):
        for name in W04:
            with self.subTest(missing=name):
                raw = root(CURRENT, **{k: v[0] for k, v in LIVE.items()}); del raw[name]
                with self.assertRaisesRegex(ValueError, 'partial side-condition layout'):
                    ordinary_panel._batched(raw)

    def test_a_current_root_round_trips_unchanged(self):
        raw = root(CURRENT, **{k: v[0] for k, v in LIVE.items()})
        state = ordinary_panel._batched(raw)
        for name in W04:
            value = np.asarray(getattr(state, name))
            self.assertEqual((value.dtype, value.tolist()), (np.dtype('int32'), LIVE[name]), name)
        for name in CURRENT:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), [raw[name]], name)

    def test_unrecognised_counterless_roots_and_incomplete_current_roots_refuse(self):
        extra = root(PRE_W04, unknown_leaf=[0])
        with self.assertRaisesRegex(ValueError, 'not a recognised historical layout'):
            ordinary_panel._batched(extra)
        no_source = root(CURRENT, **{k: v[0] for k, v in LIVE.items()}); del no_source['attract_source']
        with self.assertRaises(KeyError):
            ordinary_panel._batched(no_source)
        no_hp = root(PRE_W04); del no_hp['hp']
        with self.assertRaises(KeyError):
            ordinary_panel._batched(no_hp)


class SavedStreamRoutingTests(unittest.TestCase):
    @staticmethod
    def measured(fields, **overrides):
        template = empty_state(1)
        init_state = {name: np.repeat(np.asarray(getattr(template, name)), 2, axis=0).tolist() for name in fields}
        init_state.update(overrides)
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
            initial_engine_observations=[dict(stream_id=101, owners={'0': obs}), dict(stream_id=102, owners={'1': obs})])

    def run_saved(self, measured):
        seen = []

        def collect(pool, teams, state, captured, catalog, **kwargs):
            seen.append((kwargs['root_ids'][0], {name: np.asarray(getattr(state, name)).tolist() for name in W04}))
            return dict(rows=[dict(root_id=kwargs['root_ids'][0], state_status='UNKNOWN', owners=[])])

        with patch.object(saved.comparison, 'collect_constructors', side_effect=collect), \
                patch.object(g, 'restore_state', wraps=g.restore_state) as restore:
            result = saved.compare_saved(measured, None, None, showdown_root='/not-read', node='not-run',
                                         native_seed_start=700)
        return result, seen, restore.call_count

    def test_a_historical_pre_w04_packet_is_routed_through_restoration(self):
        result, seen, restored = self.run_saved(self.measured(PRE_W04, pending_residual=[False, True]))
        zero = {name: [[0, 0]] for name in W04}
        self.assertEqual(seen, [(101, zero), (102, zero)])
        self.assertEqual(restored, 2)

    def test_a_current_packet_passes_unchanged_without_restoration(self):
        live = {name: [LIVE[name][0], LIVE[name][0][::-1]] for name in W04}
        result, seen, restored = self.run_saved(self.measured(CURRENT, **live))
        self.assertEqual(seen, [(101, {n: [live[n][0]] for n in W04}), (102, {n: [live[n][1]] for n in W04})])
        self.assertEqual(restored, 0)

    def test_partial_and_current_missing_one_counter_packets_are_refused(self):
        for fields in (PRE_W04 | {'reflect_counter'}, CURRENT - {'mist_counter'}):
            with self.subTest(fields=len(fields)):
                result, seen, restored = self.run_saved(self.measured(fields))
                self.assertEqual(seen, [])
                self.assertEqual(restored, 0)
                self.assertEqual([row['error']['type'] for row in result['rows']],
                                 ['MISSING_ACTUAL_CONSTRUCTOR_CAPTURE'] * 2)


if __name__ == '__main__':
    unittest.main()
