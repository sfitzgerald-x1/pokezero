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
CURRENT = frozenset(BattleState._fields)
PRE_W03B = CURRENT - frozenset(W03B)                 # the complete W04 layout
PRE_W04 = PRE_W03B - frozenset(W04)                  # the complete layout before W04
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
        self.assertEqual(g.PRE_SIDE_CONDITION_FIELDS, PRE_W04)
        self.assertEqual(g.STATE_SCHEMAS[:3], (CURRENT, PRE_W03B, PRE_W04))

    def test_no_older_schema_carries_the_copy(self):
        older = g.STATE_SCHEMAS[1:]
        # Every schema older than the current one lacks the copy.
        for schema in older:
            with self.subTest(fields=len(schema)):
                self.assertNotIn('random_power_draws', schema)
        # The copy added to the complete W04 layout is, by construction, the current layout: the one registered schema
        # allowed to carry it. (It is STATE_SCHEMAS[0], so it is excluded from the check below, not exempted from it.)
        self.assertEqual(older[0], PRE_W03B)
        self.assertEqual(PRE_W03B | frozenset(W03B), CURRENT)
        self.assertEqual(g.STATE_SCHEMAS[0], CURRENT)
        # Every schema older than the complete W04 layout, given the copy, is not a registered schema, so the readers'
        # schema gate (finite_gameplay_comparison._state_values: `fields not in STATE_SCHEMAS`) refuses it, not decodes.
        before_w04 = older[1:]
        self.assertTrue(before_w04)
        for schema in before_w04:
            with self.subTest(fields=len(schema)):
                self.assertNotIn(schema | frozenset(W03B), g.STATE_SCHEMAS)


class DecodeStateTests(unittest.TestCase):
    def test_an_old_pre_w03b_root_decodes_with_a_zero_copy(self):
        p = packet(PRE_W03B, hp=[[[123] * 6] * 2], pending_residual=[True], shed_skin_draws=[[17, 83]], **LIVE_W04)
        for lay in (layout(PRE_W03B), dict(r._state_layout())):
            with self.subTest(layout=len(lay)):
                state = g.decode_state(p, lay)
                self.assertIsInstance(state, BattleState)
                assert_zero_copy(self, state)
                for name in PRE_W03B:      # every stored leaf, the W04 counters included, is kept literally
                    self.assertEqual(np.asarray(getattr(state, name)).tolist(), p[name], name)

    def test_older_layouts_also_decode_with_a_zero_copy(self):
        for fields in (g.PRE_SIDE_CONDITION_FIELDS, g.PRE_SUSPENSION_FIELDS, g.PRE_CURE_FIELDS):
            with self.subTest(fields=len(fields)):
                assert_zero_copy(self, g.decode_state(packet(fields), layout(fields)))

    def test_restore_state_fills_only_the_copy_on_the_w04_layout(self):
        values, old = g._state_values(packet(PRE_W03B, **LIVE_W04), layout(PRE_W03B))
        self.assertTrue(old)
        state = g.restore_state(values)
        assert_zero_copy(self, state)
        for name in W04:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), LIVE_W04[name], name)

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
        state = ordinary_panel._batched(raw)
        assert_zero_copy(self, state)
        for name in W04:
            self.assertEqual(np.asarray(getattr(state, name)).tolist(), LIVE_W04[name], name)
        assert_zero_copy(self, ordinary_panel._batched(root(PRE_W04)))
        assert_zero_copy(self, ordinary_panel._batched(root(g.PRE_SUSPENSION_FIELDS)))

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


if __name__ == '__main__':
    unittest.main()
