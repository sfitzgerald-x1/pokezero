"""Broken-control negatives for the part-2 sleep witnesses, moved verbatim out of the part-2 sleep module.

The witnesses, their registered builders and views, and every constant these controls use stay in
tests/test_replay_rule_part2_sleep_wire_fold_witnesses.py, which is outside the component glob so it is imported
once, under its canonical name. This module imports it canonically (tests.-qualified) and takes only non-TestCase
names from it; the registrations the controls resolve by name are made by that import.
"""
from __future__ import annotations

import random
import unittest

from _showdown_root import showdown_root
from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
from pokezero.mcts_eval.paper_reference_factory import PublicRootWorldFactory
from pokezero.randbat import load_gen3_randbat_source_cached
from tests import replay_rule_witness as witness
from tests.test_replay_rule_part2_sleep_wire_fold_witnesses import (
    APRIL,
    DECEMBER,
    FIELD,
    GUARDED_SCENARIO,
    GUARDED_SHA256,
    PHASE_D_SCENARIO,
    PHASE_D_SHA256,
    SHOWDOWN_CONTROL,
    SHOWDOWN_CONTROL_SHA256,
    SHOWDOWN_SCENARIO,
    SHOWDOWN_SHA256,
    SITE3_OLD_TRACE_SEED,
    SITE_CONTEXT,
    SITE_PHASE_D,
    SITE_REF_SLEEP,
    SITE_SHOWDOWN,
    SLEEP_COL_ONE_TURN,
    UP_PHASE_D,
    UP_SLEEP,
    _refusal_spec,
    _uniform_eval,
)


class Part2SleepWitnessBrokenControlNegatives(unittest.TestCase):
    """Broken-control negative checks proving each v12 kind rejects broken controls as designed."""

    def test_showdown_projection_rejects_unchanged_control(self):
        dec = witness.revision_invariant_projection_witness(
            SITE_SHOWDOWN,
            field=FIELD,
            callable='pokezero.showdown.parse_showdown_replay',
            scenario=SHOWDOWN_SCENARIO,
            sha256=SHOWDOWN_SHA256,
            build='showdown_replay_lines',
            view='showdown_rest_ledger',
            expected={
                'counts': {'p1:snorlax': 2},
                'skipped': {'p1:snorlax': 1},
                'refunded': {'p1:snorlax': 1},
                'pending': {},
            },
            control=SHOWDOWN_CONTROL,
            control_sha256=SHOWDOWN_CONTROL_SHA256,
            control_expected={
                'counts': {'p1:snorlax': 2},
                'skipped': {'p1:snorlax': 1},
                'refunded': {'p1:snorlax': 1},
                'pending': {},
            },
        )
        with self.assertRaises(witness.WitnessError):
            dec(lambda self: None)(self)

    def test_phase_d_route_rejects_swapped_expected_support(self):
        dec = witness.wire_fold_witness(
            SITE_PHASE_D,
            upstream=UP_PHASE_D,
            upstream_callable='gpu_engine.phase_d_protocol_world._sleep_origins',
            field=FIELD,
            route_mode=True,
            view='restore_sleep_support',
            decision_view='sleep_origin_snorlax',
            rules_kwarg='simulator_revision',
            binding_kind='revision',
            build_fold='phase_d_fold_origins',
            build_encode='phase_d_encode_restore',
            scenario=PHASE_D_SCENARIO,
            sha256=PHASE_D_SHA256,
            expected={
                APRIL: {'sleep_support': (3,)},
                DECEMBER: {'sleep_support': (2,)},
            },
        )
        with self.assertRaises(witness.WitnessError):
            dec(lambda self: None)(self)

    def test_public_context_wire_rejects_a_fractionally_wrong_sleep_column(self):
        """The view's sleep column is compared exactly: a value one float32 step away, or a rounded-looking 0.25, is
        refused, so no rounding of the observed column can let a wrong value pass."""
        import numpy as np
        self.assertEqual(SLEEP_COL_ONE_TURN, float(np.float32(1) / np.float32(5)))
        near = float(np.nextafter(np.float32(SLEEP_COL_ONE_TURN), np.float32(1)))
        for wrong in (near, 0.25, 0.2):
            with self.subTest(wrong=wrong):
                dec = witness.wire_fold_witness(
                    SITE_CONTEXT,
                    callable='gpu_engine.public_context.compile_context',
                    upstream=UP_SLEEP,
                    upstream_callable='gpu_engine.public_sleep.compile_sleep',
                    field=FIELD,
                    decision='sleep_tables',
                    decision_view='sleep_tables_refund_rule',
                    view='context_sleep_rule',
                    rules_kwarg='simulator_revision',
                    binding_kind='revision',
                    build_static='public_context_sleep_static',
                    build_binding='public_context_sleep_binding',
                    scenario=PHASE_D_SCENARIO,
                    sha256=PHASE_D_SHA256,
                    expected={
                        APRIL: {
                            'refund_at_departure': False,
                            'simulator_revision': APRIL,
                            'snorlax_sleep_col_at_departure': wrong,
                            'gardevoir_sleep_col_at_departure': 0.0,
                            'absol_sleep_col_at_departure': 0.0,
                            'snorlax_sleep_col_after_return': 0.0,
                            'gardevoir_sleep_col_after_return': 0.0,
                            'absol_sleep_col_after_return': 0.0,
                        },
                        DECEMBER: {
                            'refund_at_departure': True,
                            'simulator_revision': DECEMBER,
                            'snorlax_sleep_col_at_departure': 0.0,
                            'gardevoir_sleep_col_at_departure': 0.0,
                            'absol_sleep_col_at_departure': 0.0,
                            'snorlax_sleep_col_after_return': 0.0,
                            'gardevoir_sleep_col_after_return': 0.0,
                            'absol_sleep_col_after_return': 0.0,
                        },
                    },
                )
                with self.assertRaises((witness.WitnessError, AssertionError)):
                    dec(lambda self: None)(self)

    def test_public_context_wire_rejects_broken_static_and_wrong_binding(self):
        # 1) Wrong-revision binding holder must be refused
        dec_wrong = witness.wire_fold_witness(
            SITE_CONTEXT,
            callable='gpu_engine.public_context.compile_context',
            upstream=UP_SLEEP,
            upstream_callable='gpu_engine.public_sleep.compile_sleep',
            field=FIELD,
            decision='sleep_tables',
            decision_view='sleep_tables_refund_rule',
            view='context_sleep_rule',
            rules_kwarg='simulator_revision',
            binding_kind='revision',
            build_static='public_context_sleep_static',
            build_binding='public_context_sleep_binding_wrong',
            scenario=PHASE_D_SCENARIO,
            sha256=PHASE_D_SHA256,
            expected={
                APRIL: {'refund_at_departure': False, 'simulator_revision': APRIL},
                DECEMBER: {'refund_at_departure': True, 'simulator_revision': DECEMBER},
            },
        )
        with self.assertRaises(witness.WitnessError):
            dec_wrong(lambda self: None)(self)

        # 2) Revision-bearing holder smuggled as static must be refused
        dec_static_rules = witness.wire_fold_witness(
            SITE_CONTEXT,
            callable='gpu_engine.public_context.compile_context',
            upstream=UP_SLEEP,
            upstream_callable='gpu_engine.public_sleep.compile_sleep',
            field=FIELD,
            decision='sleep_tables',
            decision_view='sleep_tables_refund_rule',
            view='context_sleep_rule',
            rules_kwarg='simulator_revision',
            binding_kind='revision',
            build_static='public_context_sleep_static_with_rules',
            build_binding='public_context_sleep_binding',
            scenario=PHASE_D_SCENARIO,
            sha256=PHASE_D_SHA256,
            expected={
                APRIL: {'refund_at_departure': False, 'simulator_revision': APRIL},
                DECEMBER: {'refund_at_departure': True, 'simulator_revision': DECEMBER},
            },
        )
        with self.assertRaisesRegex(witness.WitnessError, 'revision-bearing'):
            dec_static_rules(lambda self: None)(self)

        # 3) Substituted binding in upstream_kwargs must be refused
        dec_sub = witness.wire_fold_witness(
            SITE_CONTEXT,
            callable='gpu_engine.public_context.compile_context',
            upstream=UP_SLEEP,
            upstream_callable='gpu_engine.public_sleep.compile_sleep',
            field=FIELD,
            decision='sleep_tables',
            decision_view='sleep_tables_refund_rule',
            view='context_sleep_rule',
            rules_kwarg='simulator_revision',
            binding_kind='revision',
            upstream_kwargs={'simulator_revision': APRIL},
            build_static='public_context_sleep_static',
            build_binding='public_context_sleep_binding',
            scenario=PHASE_D_SCENARIO,
            sha256=PHASE_D_SHA256,
            expected={
                APRIL: {'refund_at_departure': False, 'simulator_revision': APRIL},
                DECEMBER: {'refund_at_departure': True, 'simulator_revision': DECEMBER},
            },
        )
        with self.assertRaisesRegex(witness.WitnessError, 'collides|reserved'):
            dec_sub(lambda self: None)(self)

    def test_april_guarded_rejects_identical_server_source_refusal_reasons(self):
        same_refusal = _refusal_spec('server', DECEMBER)
        dec = witness.april_only_guarded_witness(
            SITE_REF_SLEEP,
            field=FIELD,
            site_callable='pokezero.mcts_eval.reference_sleep.condition_sleep',
            route_callable='pokezero.mcts_eval.paper_reference_factory.PublicRootWorldFactory.__call__',
            materialization_callable='pokezero.local_showdown.LocalShowdownEnv.materialize_public_world',
            guard_callable='pokezero.local_showdown._require_reference_sleep_revisions',
            restoration_callables=(
                'pokezero.local_showdown.LocalShowdownEnv.reset_with_start_override',
                'pokezero.local_showdown.LocalShowdownEnv._bridge_request_event',
            ),
            proposal_callable='pokezero.mcts_eval.reference_sleep_joint.joint_sleep_proposal',
            opt_ins=('reference_rest_sleep', 'reference_joint_sleep'),
            scenario=GUARDED_SCENARIO,
            sha256=GUARDED_SHA256,
            build='april_guarded_factory',
            view='april_guarded_world',
            april_expected={
                'reference_rest_sleep': {'subject_side': 'p1'},
                'reference_joint_sleep': {'subject_side': 'p1'},
            },
            refusals={
                opt: {
                    'server_mismatch': same_refusal,
                    'source_mismatch': same_refusal,
                    'both_mismatch': same_refusal,
                }
                for opt in ('reference_rest_sleep', 'reference_joint_sleep')
            },
        )
        with self.assertRaisesRegex(witness.WitnessError, 'role-specific'):
            dec(lambda self: None)(self)

    def test_old_trace_seed_still_raises_trace_refusal(self):
        """Regression guard: old seed 2026100424 (Gardevoir/Trace, 0 sleep episodes) must still raise
        ReferenceRefusal at src/pokezero/mcts_eval/reference_trace.py:70 rather than being dodged silently."""
        from pokezero.mcts_eval.paper_reference import ReferenceRefusal
        apr_root = showdown_root()
        apr_src = load_gen3_randbat_source_cached(apr_root)
        live = LocalShowdownEnv(LocalShowdownConfig(showdown_root=apr_root, set_belief_source=True))
        sampled = LocalShowdownEnv(LocalShowdownConfig(showdown_root=apr_root, set_belief_source=True))
        try:
            live.reset(seed=SITE3_OLD_TRACE_SEED)
            obs = live.observe('p1')
            st = live.public_materialization_state('p1')
            factory = PublicRootWorldFactory(
                env=sampled, state=st, observation=obs, evaluator=_uniform_eval,
                set_source=apr_src, joint_sleep_proposal_cap=32, allow_earlier_compatible_template=True,
            )
            with self.assertRaisesRegex(
                ReferenceRefusal, 'joint Trace materialization needs resolved stateless public history'
            ):
                factory(random.Random(19))
        finally:
            live.close()
            sampled.close()


if __name__ == '__main__':
    unittest.main()
