"""A plan's declared learner token backward (``v5_run.Plan.learner_token_backward``): the value it may hold, where it is
recorded, how the worker reads it, and the fused launch check that makes a declaring run fixed from update one.

The four-rank refusals through ``v2_fused.main`` are in test_v2_fused_launch_refusals (cases 8 and 9); these are the
plan, loader and check-function cases, on the worker test fixture's bound declaration and runtime."""
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from pokezero import v5_phasec as phase, v5_run as run
from pokezero.live_protocol_actor import ActorContract
from pokezero.v2_fused_state import FIXED_ROLE_FP32
import test_v5_worker as worker_tests   # a module import, so unittest does not collect WorkerTests here too

ANCHOR = 'a' * 64


def refuses(checks, action, pattern):
    try:
        action()
    except Exception as error:   # noqa: BLE001 - any other outcome is a failed assertion, never a test error
        checks.assertIsInstance(error, ValueError, f'expected a refusal, got {type(error).__name__}: {error}')
        checks.assertRegex(str(error), pattern)
    else:
        checks.fail(f'expected a refusal matching {pattern!r}')


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.authored = worker_tests.WorkerTests()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.recipe, self.contract, self.document, self.runtime_record, self.runtime = self.authored.fixture(self.root)
        with patch.object(ActorContract, 'champion', return_value=self.contract):
            self.compact = replace(self.recipe, evaluation=None, iterations=phase.campaign_iterations(
                'unit', 250, stream_start=10_000, team_start=20_000, identity_seed_start=10_000,
                constructor_seed_start=10_000, sampling_seed_start=10_000, gender_seed=60, gender_domain=7,
                gender_root_start=10_000))

    def declaration(self, name, plan, **changes):
        return worker_tests.record(self.root / f'plan-{name}.json', dict(plan.manifest(), **changes))

    def test_a_declared_compact_plan_records_the_mode_and_round_trips_through_the_worker(self):
        declared = replace(self.compact, learner_token_backward=FIXED_ROLE_FP32)
        manifest = declared.manifest()
        self.assertEqual(manifest['learner_token_backward'], FIXED_ROLE_FP32)
        self.assertEqual({k: v for k, v in manifest.items() if k != 'learner_token_backward'}, self.compact.manifest())
        loaded = self.authored.load(self.declaration('declared', declared), self.runtime_record, self.contract).plan
        self.assertEqual(loaded, declared)
        self.assertEqual(loaded.learner_token_backward, FIXED_ROLE_FP32)

    def test_an_undeclared_plan_records_no_key_and_loads_as_unspecified(self):
        for plan in (self.recipe, self.compact):
            with self.subTest(compact=plan.compact):
                self.assertNotIn('learner_token_backward', plan.manifest())
                self.assertIsNone(plan.learner_token_backward)
        loaded = self.authored.load(self.document, self.runtime_record, self.contract).plan
        self.assertIsNone(loaded.learner_token_backward)

    def test_only_the_exact_mode_is_accepted(self):
        for value in (1, True, '', 'fixed-role-fp32-v2', ' fixed-role-fp32-v1', b'fixed-role-fp32-v1'):
            with self.subTest(value=value):
                refuses(self, lambda: replace(self.compact, learner_token_backward=value),
                        "plan: learner_token_backward is exactly 'fixed-role-fp32-v1' when declared")

    def test_a_literal_plan_cannot_declare_it(self):
        """The literal (non-compact) route, v5_run._run, does not enforce the declaration, so it refuses one."""
        refuses(self, lambda: replace(self.recipe, learner_token_backward=FIXED_ROLE_FP32),
                'plan: a declared learner token backward requires a compact plan')

    def test_an_explicit_null_and_a_bad_value_in_a_declaration_are_refused_by_the_loader(self):
        for name, value, pattern in (('null', None, 'full original plan differs'),
                                     ('number', 1, "learner_token_backward is exactly"),
                                     ('other', 'fixed-role-fp32-v2', "learner_token_backward is exactly")):
            with self.subTest(value=value):
                document = self.declaration(name, self.compact, learner_token_backward=value)
                refuses(self, lambda: self.authored.load(document, self.runtime_record, self.contract),
                        pattern)


class FusedCheckTests(unittest.TestCase):
    def check(self, declared, *, compact=True, mode=FIXED_ROLE_FP32, startup=True):
        from gpu_engine import v2_fused
        plan = NS(compact=compact, learner_token_backward=declared)
        args = NS(learner_token_backward=None if mode is None else [mode, ANCHOR], fixed_token_startup=startup)
        return v2_fused.check_declared_token_backward(plan, args)

    def test_a_declaring_plan_needs_the_mode_and_the_startup_flag_on_every_launch(self):
        self.assertIsNone(self.check(FIXED_ROLE_FP32))
        refuses(self, lambda: self.check(FIXED_ROLE_FP32, mode=None),
                "the plan declares learner token backward 'fixed-role-fp32-v1'; every launch needs")
        refuses(self, lambda: self.check(FIXED_ROLE_FP32, startup=False),
                'requires --fixed-token-startup on every launch: fixed from update one')
        refuses(self, lambda: self.check(FIXED_ROLE_FP32, mode='fixed-role-fp32-v0'),
                "the plan declares learner token backward 'fixed-role-fp32-v1'; every launch needs")
        refuses(self, lambda: self.check(FIXED_ROLE_FP32, compact=False),
                'declared learner token backward requires a compact plan')

    def test_an_undeclared_plan_is_unchanged(self):
        """No declaration: adoption (no startup flag), an off run and a fixed start are all left to the existing checks."""
        for mode, startup in ((FIXED_ROLE_FP32, False), (None, False), (FIXED_ROLE_FP32, True)):
            with self.subTest(mode=mode, startup=startup):
                self.assertIsNone(self.check(None, mode=mode, startup=startup))
        self.assertIsNone(self.check(None, compact=False, mode=None, startup=False))

    def test_the_check_runs_right_after_prepare_in_main(self):
        """Structural: main() calls it on the prepared plan before anything else uses the plan."""
        import inspect
        from gpu_engine import v2_fused
        source = inspect.getsource(v2_fused.main)
        self.assertIn("context = prepare(args);plan = context['plan']\n    check_declared_token_backward(plan, args)\n",
                      source)


if __name__ == '__main__':
    unittest.main()
