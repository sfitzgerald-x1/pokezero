"""Saved engine-state schemas (finite_gameplay_comparison, finite_stream_comparison_saved, ordinary_panel._batched):
explicit committed field lists, and pre-PR-2 (PRE_SUSPENSION_FIELDS) decoding on closed and suspended turns."""
import ast
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import device_recorded_reencoding as r
from gpu_engine import finite_gameplay_comparison as g
from gpu_engine import finite_stream_comparison_saved as saved
from gpu_engine import ordinary_panel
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
        self.assertEqual(g.STATE_FIELDS, frozenset(BattleState._fields))
        self.assertEqual(g.PRE_SUSPENSION_FIELDS,
                         g.STATE_FIELDS - set(g.SUSPENSION_QUEUE_FIELDS) - set(g.ATTRACT_SOURCE_FIELDS))
        self.assertEqual(len(g.PRE_TRANSFORM_FIELDS), 67)
        self.assertEqual(len(g.PRE_CURE_FIELDS), 73)
        self.assertEqual(len(g.PRE_SUSPENSION_FIELDS), 74)
        self.assertEqual(len(g.STATE_FIELDS), 77)
        self.assertEqual(len(set(g.STATE_SCHEMAS)), 4)
        # PR 2's layout without the infatuation source was never released: current storage requires the leaf.
        self.assertNotIn(g.STATE_FIELDS - {'attract_source'}, g.STATE_SCHEMAS)

    def test_pre_suspension_closed_and_suspended_packets_decode_with_neutral_queue_fields(self):
        fields = g.PRE_SUSPENSION_FIELDS
        for pending in (False, True):
            p = packet(fields, pending_residual=[pending], shed_skin_draws=[[17, 83]], hp=[[[123] * 6] * 2])
            for lay in (layout(fields), dict(r._state_layout())):
                state = g.decode_state(p, lay)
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
        bad_layout['attract_source']['shape'] = [2]
        with self.assertRaisesRegex(ValueError, 'attract_source'):
            g.decode_state(packet(g.PRE_SUSPENSION_FIELDS), bad_layout)

    def test_historical_infatuation_binds_the_living_opposing_active_once_or_refuses(self):
        fields = g.PRE_SUSPENSION_FIELDS; lay = layout(fields)
        volatile = [[[0] * 6, [0] * 6]]; volatile[0][0][1] = 128
        bound = g.decode_state(packet(fields, volatile=volatile, active=[[1, 3]], hp=[[[100] * 6] * 2]), lay)
        expected = [[[-1] * 6, [-1] * 6]]; expected[0][0][1] = 3
        self.assertEqual(bound.attract_source.tolist(), expected)
        dead = [[[100] * 6, [100] * 6]]; dead[0][1][3] = 0
        with self.assertRaisesRegex(ValueError, 'ambiguous historical infatuation source'):
            g.decode_state(packet(fields, volatile=volatile, active=[[1, 3]], hp=dead), lay)
        with self.assertRaisesRegex(ValueError, 'ambiguous historical infatuation source'):
            g.decode_state(packet(fields, volatile=volatile, active=[[2, 3]], hp=[[[100] * 6] * 2]), lay)
        template = empty_state(1)
        raw = {name: np.asarray(getattr(template, name))[0].tolist() for name in fields}
        raw.update(volatile=volatile[0], active=[1, 3], hp=[[100] * 6] * 2)
        self.assertEqual(np.asarray(ordinary_panel._batched(raw).attract_source).tolist(), expected)
        raw.update(hp=dead[0])
        with self.assertRaisesRegex(ValueError, 'ambiguous historical infatuation source'):
            ordinary_panel._batched(raw)

    def test_missing_saved_chance_operands_are_distinct_from_missing_suspension_queue(self):
        p = packet(g.PRE_CURE_FIELDS, pending_residual=[True])
        with self.assertRaisesRegex(ValueError, 'legacy suspended state lacks saved Shed Skin draws'):
            g.decode_state(p, layout(g.PRE_CURE_FIELDS))
        closed = g.decode_state(packet(g.PRE_CURE_FIELDS), layout(g.PRE_CURE_FIELDS))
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
        bad_layout['queued_run_switch']['dtype'] = 'int32'
        with self.assertRaisesRegex(ValueError, 'queued_run_switch'):
            g.decode_state(packet(g.PRE_SUSPENSION_FIELDS), bad_layout)


class OrdinaryPanelRootTests(unittest.TestCase):
    def test_saved_root_without_suspension_queue_fields_batches_with_neutral_defaults(self):
        template = empty_state(1)
        raw = {name: np.asarray(getattr(template, name))[0].tolist() for name in g.PRE_SUSPENSION_FIELDS}
        state = ordinary_panel._batched(raw)
        self.assertEqual(np.asarray(state.queued_switch_target).dtype, np.dtype('int32'))
        self.assertEqual(np.asarray(state.queued_switch_target).tolist(), [[-1, -1]])
        self.assertEqual(np.asarray(state.queued_run_switch).dtype, np.dtype('bool'))
        self.assertEqual(np.asarray(state.queued_run_switch).tolist(), [[False, False]])
        current = dict(raw, queued_switch_target=[2, -1], queued_run_switch=[False, True])
        state = ordinary_panel._batched(current)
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


if __name__ == '__main__':
    unittest.main()
