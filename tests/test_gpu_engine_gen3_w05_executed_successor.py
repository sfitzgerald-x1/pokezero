"""Gen 3 batch W05, requirement 2 on executed successors: the executed native comparison of the saved multihit bank.

Moved verbatim from tests/test_gpu_engine_gen3_w05_ordinary.py (ExecutedSuccessorTests: its original setUpClass,
outputs and test_executed_suspending_and_closing_turns_carry_the_raw_bank_or_zero, with their skip conditions). It runs
only when the engine revision equals the native oracle's and the isolated conditioned native bindings are installed;
neither holds on main (December engine, April oracle), so this module is a manual nightly exclusion
(tests/gpu_component_nightly_exclusions.json; the reason is in tests/guard_crosswalk.json). The named revision refusal
that does run in the light tier stays in tests/test_gpu_engine_gen3_w05_ordinary.py:
ExecutedSuccessorTests.test_on_the_revision_split_the_native_requirements_reader_refuses_by_name_before_the_crate.

    JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_gen3_w05_executed_successor
"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from test_gpu_engine_gen3_w05_ordinary import CELLS, CHOSEN, HAS_JAX, NATIVE, RUST_STEP_CHANCE, ZERO, _chosen

if NATIVE:
    import pokezero_search


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ExecutedSuccessorTests(unittest.TestCase):
    """The native oracle (pokezero_search's conditioned step) implements only its own simulator revision
    (pokezero.search_world.require_native_oracle_revision); ordinary_law._native_requirements calls that guard before
    the crate, and ordinary_law.plan_for_state calls _native_requirements. So:
    - when the engine revision differs from the native oracle's (the revision split), the executed comparison is
      skipped as the revision split; the named revision refusal is asserted in tests/test_gpu_engine_gen3_w05_ordinary.py
      (ExecutedSuccessorTests), with no native build and no heavy fixture;
    - only when the two revisions match does the executed comparison run: tests/test_conditioned_native_ordinary.py
      OrdinaryCarryTests' fixture and table, both engines execute one case whose (inactive, single-cell) multihit
      coordinates carry the chosen raw bank. It goes through the real ordinary_law.plan_for_state, so it also needs
      current ordinary pins and the current native build.
    The revision guard is never stubbed here, and the engine's rules are never replaced in the executed comparison."""

    @classmethod
    def setUpClass(cls):
        from tests.native_oracle_revision_helper import native_oracle_matches_engine
        cls.matching = native_oracle_matches_engine()
        if not (cls.matching and NATIVE):
            return                                                          # no heavy fixture on the light paths
        from tests import test_conditioned_native_ordinary as native_ordinary
        native_ordinary.OrdinaryCarryTests.setUpClass.__func__(cls)
        cls.fixture = native_ordinary.OrdinaryCarryTests.fixture

    def outputs(self, state, actions, bank):
        import json
        from gpu_engine import carry_law as algebra, ordinary_law as law
        from gpu_engine.fidelity_panel import JaxCaseExecutor
        from gpu_engine.finite_law import Case, chance_fields
        native_input = self.f.native_input_from_jax(state, 0, self.meta, module=self.engine)
        plan = law.plan_for_state(state, actions, self.table, self.meta, cap=16384, native_input=native_input)
        self.assertIsInstance(plan, law.OrdinaryPlan, plan)
        self.assertEqual(law._multihit_consumers(plan.law), ())
        cell = next(algebra.execution_cells(plan.law, cap=16384))
        values = dict(cell.case.values)
        values.update(_chosen(bank))
        reference = JaxCaseExecutor(state, actions, self.table, plan, batch_size=1)((Case(tuple(values.items()),
                                                                                           cell.case.mass),))[0]
        request = law._native_request(plan, chance_fields(values))
        self.assertEqual(tuple(request['chance']), RUST_STEP_CHANCE)
        raw = json.loads(pokezero_search.conditioned_step(native_input.raw_native, json.dumps(request)))['branches'][0]
        self.assertNotIn('multihit_draws', raw['capsule'])
        return reference, law._native_output(raw, native_input.certificate, values)

    def test_executed_suspending_and_closing_turns_carry_the_raw_bank_or_zero(self):
        from gpu_engine import carry_law as algebra
        if not self.matching:
            self.skipTest('revision split: the engine revision is not the native oracle revision, so the native oracle '
                          'refuses by name (asserted by the revision-split test in this class); this is not a missing '
                          'native build')
        if not NATIVE:
            self.skipTest('requires JAX and the isolated fixed-chance native bindings')
        for pivot in (0, 1):
            with self.subTest(pivot=pivot, kind='suspended'):
                names = ['splash', 'splash']
                names[pivot] = 'batonpass'
                reference, native = self.outputs(*self.fixture(names, fast=pivot), CHOSEN)
                for output in (reference, native):
                    capsule, rows = dict(output.capsule), dict(output.expressions)
                    self.assertIs(capsule['pending_residual'], True)
                    self.assertEqual(capsule['multihit_draws'], CHOSEN)
                    for seat, column in CELLS:
                        self.assertEqual(rows[f'multihit_draws.{seat}.{column}'], algebra.Copy(f'multihit.{seat}.{column}'))
                self.assertEqual(reference.capsule, native.capsule)
                self.assertEqual(reference.expressions, native.expressions)
        with self.subTest(kind='closed'):
            reference, native = self.outputs(*self.fixture(), CHOSEN)
            for output in (reference, native):
                capsule, rows = dict(output.capsule), dict(output.expressions)
                self.assertIs(capsule['pending_residual'], False)
                self.assertEqual(capsule['multihit_draws'], ZERO)
                for seat, column in CELLS:
                    self.assertEqual(rows[f'multihit_draws.{seat}.{column}'], algebra.Constant(0))
            self.assertEqual(reference.capsule, native.capsule)


if __name__ == '__main__':
    unittest.main()
