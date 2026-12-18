"""Focused differential for the position-zero lifecycle accounting anchor (wave-1 integration amendment).

JAX on CPU: JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_residual_anchor_differential
(eager steps, no whole-step compile; the fixture is the kernel-risk callsite boundary of
tests/test_gpu_engine_kernel_risk_callsites.py, reached through its module so its tests are not collected here).

Three programs are built from the current gpu_engine/transition.py text:
- AMENDED: the source as it is (the ability gate carries `or (_lifecycle_trace and order == 0)`);
- REFERENCE: an independently specified UNSKIPPED accounting program: the R2 gate without the anchor clause and
  `_all_positions = _lifecycle_trace`, so in lifecycle mode every older handler (Speed Boost, Leftovers/pinch, status,
  Leech Seed) runs its accounting call at every position, with or without the entry table. It does not rely on the
  anchor at all; it is the program R2's skipping must be equivalent to;
- REMOVED: the anchor clause removed (the R2 gate as it was before the amendment).
All three get the same two inert hooks (also text): one just before the order-10 loop, which records the refusals and,
for the lanes the case names, ORs a non-zero refusal into the LEDGER without touching the tape, and one immediately
before and after the residual loop's Encore kernel-risk read, which records the tape refusal, the ledger refusal and
the risk carry there (the observation boundary). The injected ledger/tape pair is a deliberately inconsistent local
control of the propagation: it does NOT show that such a pair is naturally reachable.

Case matrix in one batch of 7 lanes (and three risk modes): unequal / equal Speed; Ingrain active / inactive; clean
ledgers / an existing non-zero ledger refusal whose tape bit is absent; a done (inactive) lane among live ones; the
risk context present (zero carry), present with a non-zero carry, and absent; Encore unregistered (no registered
direct-hit context). NOT built here (no constructor in tests/ composes them with this accounting/risk boundary):
suspended / resumed lanes and a registered Encore context; see RESULT of the integration amendment.
"""
from pathlib import Path
import types
import unittest

import jax
import jax.numpy as j
import numpy as np

import gpu_engine
from gpu_engine import transition as t, residual_order as ro, residual_volatiles
from gpu_engine import engine_execution_completeness as a, engine_kernel_frame_risk as r
import test_gpu_engine_kernel_risk_callsites as risk_fixture

ROOT = Path(__file__).resolve().parents[1]
B = 7
UNEQUAL = np.array([1, 0, 1, 0, 1, 0, 1], bool)    # lanes 1, 3, 5: equal Speed
INGRAIN = np.array([0, 0, 1, 1, 0, 0, 0], bool)    # a ROOTED side-0 active below max HP
INJECT = np.array([0, 0, 0, 1, 1, 1, 1], bool)     # a non-zero ledger refusal, tape bit absent (local control)
DONE = np.array([0, 0, 0, 0, 0, 0, 1], bool)       # an inactive lane among live ones
RISKY = np.array([1, 0, 0, 0, 1, 0, 0], bool)      # lanes with a non-zero risk carry in the 'risk-nonzero' mode
MODES = ('risk', 'risk-nonzero', 'no-risk')

LOOP = '    for order in range(residual_order.EVENTS):\n'
ENCORE_READ = ('                    _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.ENCORE,\n'
               '                        _encore_attempt,active=live,captured_encore=_encore_residual_capture)\n')
ANCHOR_GATE = ("        if (order in residual_order.POSITIONS['ability'] or _all_positions"
               " or (_lifecycle_trace and order == 0)):\n")
R2_GATE = "        if order in residual_order.POSITIONS['ability'] or _all_positions:\n"
ALL_POSITIONS = ("    _all_positions = _lifecycle_trace and table.entry is None"
                 "   # R2: lifecycle mode without Speed Boost's accounting call\n")
UNSKIPPED = '    _all_positions = _lifecycle_trace   # reference: every older accounting call at every position\n'


def _replace_once(text, good, bad):
    if text.count(good) != 1:
        raise AssertionError(f'expected exactly one occurrence of {good[:70]!r}')
    return text.replace(good, bad)


def _hooked(text):
    """The same two inert hooks for every program."""
    text = _replace_once(text, LOOP, '    _public_trace=_anchor_entry(_public_trace)\n' + LOOP)
    return _replace_once(text, ENCORE_READ, "                    _anchor_probe(order,'before',_public_trace)\n" + ENCORE_READ
                         + "                    _anchor_probe(order,'after',_public_trace)\n")


def _load(label, text):
    """A module executing `text` as gpu_engine.transition (its relative imports resolve in the package)."""
    module = types.ModuleType(f'gpu_engine._anchor_differential_{label}')
    module.__package__ = 'gpu_engine'
    module.__file__ = str(Path(gpu_engine.__file__).parent / 'transition.py')
    exec(compile(text, module.__file__, 'exec'), module.__dict__)
    return module


class Recorder:
    """Loop-entry injection and observation-boundary records for one step."""
    def __init__(self, inject):
        self.inject = inject
        self.entry = None
        self.before = {}
        self.after = {}

    def entry_hook(self, tape):
        ledger = tape.execution.ledger
        self.entry = dict(tape=np.asarray(tape.refusal), ledger=np.asarray(ledger.refusal))
        if self.inject is not None:
            # Ledger only: _put_context's sticky OR is what must carry it to the tape before the first risk read.
            ledger = ledger._replace(refusal=ledger.refusal | j.where(j.asarray(self.inject), a.UNKNOWN_SITE, 0)
                                     .astype(ledger.refusal.dtype))
            tape = tape._replace(execution=tape.execution._replace(ledger=ledger))
        return tape

    def probe(self, order, when, tape):
        risks = tape.execution.risks
        record = dict(tape=np.asarray(tape.refusal), ledger=np.asarray(tape.execution.ledger.refusal),
                      risk=None if risks is None else np.asarray(risks.carry.risk))
        (self.before if when == 'before' else self.after).setdefault(order, record)


class ResidualAnchorDifferentialTests(unittest.TestCase):
    _fixture_error = None

    @classmethod
    def setUpClass(cls):
        # A failure (or a SkipTest) while building the shared fixture is recorded and re-raised by setUp as an error
        # of every test, so it can neither hide the test count behind one class-level error nor become a skip.
        try:
            cls._build_fixture()
        except Exception as error:
            cls._fixture_error = error

    def setUp(self):
        if self._fixture_error is not None:
            raise RuntimeError('the shared differential fixture failed to build') from self._fixture_error

    @classmethod
    def _build_fixture(cls):
        risk_fixture.KernelRiskCallsitesTests.setUpClass()
        cls.f = risk_fixture.KernelRiskCallsitesTests('test_actual_weather_step_and_none_context_preserve_state_rng_and_ledger')
        cls.table = cls.f.table
        source = (ROOT / 'gpu_engine' / 'transition.py').read_text()
        removed = _replace_once(source, ANCHOR_GATE, R2_GATE)
        cls.texts = {'amended': source, 'removed': removed,
                     'reference': _replace_once(removed, ALL_POSITIONS, UNSKIPPED)}
        cls.programs = {name: _load(name, _hooked(text)) for name, text in cls.texts.items()}
        cls.cases = {mode: cls.case(mode) for mode in MODES}
        cls.runs = {}
        for name in cls.programs:
            for mode in MODES:
                cls.runs[name, mode] = cls.run_program(name, mode, INJECT)

    @classmethod
    def case(cls, mode):
        state, tape = cls.f.boundary(B)
        rows = j.arange(B);act0 = state.active[:, 0];act1 = state.active[:, 1]
        # One ability on both actives, so the Speed relation is the stat's alone.
        state = state._replace(ability=state.ability.at[rows, 1, act1].set(state.ability[rows, 0, act0]))
        state = state._replace(stats=state.stats.at[rows, 0, act0, 5].set(150)
                               .at[rows, 1, act1, 5].set(j.where(j.asarray(UNEQUAL), 100, 150)))
        volatile = state.volatile;rooted = j.asarray(residual_volatiles.ROOTED, volatile.dtype)
        old = volatile[rows, 0, act0]
        state = state._replace(volatile=volatile.at[rows, 0, act0].set(j.where(j.asarray(INGRAIN), old | rooted, old)))
        hp = state.hp[rows, 0, act0];half = j.maximum(1, state.max_hp[rows, 0, act0] // 2)
        state = state._replace(hp=state.hp.at[rows, 0, act0].set(j.where(j.asarray(INGRAIN), half, hp)),
                               done=state.done | j.asarray(DONE))
        if mode == 'risk-nonzero':
            carry = tape.execution.risks.carry
            carry = carry._replace(risk=carry.risk | j.where(j.asarray(RISKY), r.UPSTREAM, 0).astype(carry.risk.dtype))
            # As the retained driver does when a frame opens with a non-zero carry.
            tape = tape._replace(execution=tape.execution._replace(risks=r.Context(carry, tape.execution.risks.tables)),
                                 refusal=tape.refusal | j.where(j.asarray(RISKY), a.UNKNOWN_KERNEL_RISK, 0))
        elif mode == 'no-risk':
            tape = tape._replace(execution=tape.execution._replace(risks=None))
        return state, tape

    @classmethod
    def run_program(cls, name, mode, inject):
        program = cls.programs[name];recorder = Recorder(inject)
        program._anchor_entry = recorder.entry_hook
        program._anchor_probe = recorder.probe
        state, tape = cls.cases[mode]
        result = program.step_with_chance(state, j.zeros((B, 2), j.int32), cls.table, cls.f.chance(B),
                                          _public_trace=tape, _lifecycle_trace=True)
        return result, recorder

    def same(self, x, y, label):
        left, right = jax.tree.leaves(x), jax.tree.leaves(y)
        self.assertEqual(len(left), len(right), label)
        for index, (p, q) in enumerate(zip(left, right)):
            np.testing.assert_array_equal(np.asarray(p), np.asarray(q), err_msg=f'{label}: leaf {index}')

    def test_fixture_preconditions(self):
        # Never skipped: a missing table means the case matrix is not what it claims.
        self.assertIsNotNone(self.table.entry, 'entry table required (the anchor exists only with it)')
        self.assertIsNotNone(self.table.encore, 'Encore table required (its residual risk read is the boundary)')
        self.assertIsNotNone(self.table.residual_volatiles, 'residual_volatiles required (Ingrain active lanes)')
        self.assertEqual(ro.POSITIONS['ingrain'] & {0}, {0});self.assertNotIn(0, ro.POSITIONS['ability'])
        for mode in MODES:
            with self.subTest(mode=mode):
                _, recorder = self.runs['amended', mode]
                entry = recorder.entry
                # Clean ledgers on the clean lanes; the injected lanes' tape bit is absent when the loop starts.
                self.assertEqual(entry['ledger'][~INJECT].tolist(), [0] * int((~INJECT).sum()))
                self.assertEqual((entry['tape'][INJECT] & a.UNKNOWN_EXECUTION).tolist(), [0] * int(INJECT.sum()))
                # Every residual position reached the Encore read (lifecycle mode: Encore at every position).
                self.assertEqual(sorted(recorder.before), list(range(ro.EVENTS)))

    def test_the_hooks_are_inert(self):
        # The hooked amended copy without injection equals the production module, whole result.
        for mode in MODES:
            with self.subTest(mode=mode):
                state, tape = self.cases[mode]
                actual = t.step_with_chance(state, j.zeros((B, 2), j.int32), self.table, self.f.chance(B),
                                            _public_trace=tape, _lifecycle_trace=True)
                hooked, _ = self.run_program('amended', mode, None)
                self.same(actual, hooked, f'{mode}: hooked amended vs production')

    def test_the_amended_program_equals_the_unskipped_reference(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                amended, seen = self.runs['amended', mode]
                reference, want = self.runs['reference', mode]
                # Final gameplay state, ledger, callback tape and risk carry (the whole traced result).
                self.same(amended.step.state, reference.step.state, f'{mode}: state')
                self.same(amended.callbacks.execution.ledger, reference.callbacks.execution.ledger, f'{mode}: ledger')
                for name in ('words', 'count', 'refusal', 'event_turn', 'event_phase', 'event_generation'):
                    self.same(getattr(amended.callbacks, name), getattr(reference.callbacks, name), f'{mode}: tape {name}')
                self.same(amended.callbacks.execution.risks, reference.callbacks.execution.risks, f'{mode}: risk carry')
                self.same(amended, reference, f'{mode}: whole result')
                # The observation boundary: the refusals and risk carry immediately before (and after) the first
                # position-zero risk read, and at every later position.
                for order in range(ro.EVENTS):
                    for when, got, expected in (('before', seen.before, want.before), ('after', seen.after, want.after)):
                        for key in ('tape', 'ledger', 'risk'):
                            if expected[order][key] is None:
                                self.assertIsNone(got[order][key]);continue
                            np.testing.assert_array_equal(got[order][key], expected[order][key],
                                                          err_msg=f'{mode}: {when} order {order} {key}')
                # At the position-zero boundary every lane with a non-zero ledger refusal has its tape bit.
                boundary = seen.before[0]
                self.assertEqual(((boundary['tape'] & a.UNKNOWN_EXECUTION) != 0).tolist(), (boundary['ledger'] != 0).tolist())
                self.assertTrue(((boundary['tape'][INJECT] & a.UNKNOWN_EXECUTION) != 0).all())

    def test_the_removed_anchor_is_detected_at_the_observation_boundary(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                _, removed = self.runs['removed', mode]
                _, reference = self.runs['reference', mode]
                got, want = removed.before[0], reference.before[0]
                # The same ledger reaches the boundary, but without the anchor its refusal is not yet on the tape.
                np.testing.assert_array_equal(got['ledger'], want['ledger'])
                self.assertTrue(((want['tape'][INJECT] & a.UNKNOWN_EXECUTION) != 0).all())
                self.assertEqual((got['tape'][INJECT] & a.UNKNOWN_EXECUTION).tolist(), [0] * int(INJECT.sum()))
                self.assertFalse(np.array_equal(got['tape'], want['tape']))
                # Clean lanes are unaffected by the removal.
                np.testing.assert_array_equal(got['tape'][~INJECT], want['tape'][~INJECT])

    def test_the_encore_visit_count_is_unchanged(self):
        # The extra position-zero Speed Boost call is not an Encore visit: 2 + EVENTS on every live lane, in all three.
        live = ~DONE
        for mode in ('risk', 'risk-nonzero'):
            with self.subTest(mode=mode):
                counts = {name: np.asarray(self.runs[name, mode][0].callbacks.execution.risks.carry.counts[:, r.Branch.ENCORE - 1])
                          for name in self.programs}
                self.assertEqual(counts['amended'].tolist(), counts['reference'].tolist())
                self.assertEqual(counts['amended'].tolist(), counts['removed'].tolist())
                self.assertEqual(counts['amended'][live].tolist(), [2 + ro.EVENTS] * int(live.sum()))


if __name__ == '__main__':
    unittest.main()
