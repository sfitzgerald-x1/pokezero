"""The two focused differential cases for the position-zero lifecycle accounting anchor (wave-1 integration).

JAX on CPU: JAX_PLATFORMS=cpu python -B -m unittest -v tests.test_gpu_engine_residual_anchor_resume_encore
Needs POKEZERO_ENGINE_SHOWDOWN_ROOT (a built December Showdown checkout) and `node`, as the two source fixture
modules do (tests/test_gpu_engine_encore_owning.py and tests/test_gpu_engine_direct_ko_components.py, through their
own fixture chains). Like them it never skips: a missing root is a construction failure, which every test reports as
an ERROR (see `_FixtureGuard`). Every step is eager (no whole-step compile).

The programs and hooks are those of tests/test_gpu_engine_residual_anchor_differential.py, imported from it
(`_replace_once`, `_hooked`, `_load`, `Recorder` and the gate/text constants): AMENDED (the source as it is),
REFERENCE (the R2 gate without the anchor clause and `_all_positions = _lifecycle_trace`, every older accounting call
at every position) and REMOVED (the anchor clause removed). This module adds one more inert probe, immediately before
the residual loop's registered `encore_callbacks.begin` (after the anchor, before that call's own open_attempt).

A. Registered Encore (RegisteredEncoreAnchorTests). The real compiled producer, engine table and prepared runtime of
   tests/test_gpu_engine_encore_owning.py (its registered direct-hit context, execution accounting and kernel-risk
   tables), a cursor and tape built on that producer exactly as its `component` builds them, and a legal active
   Encore (positive counter, matching locked move at the last-used slot, PP left, physical active identity). The
   real registered context goes through `_direct_hit_context=`. The clean registered transaction (no injection) is
   compared amended vs reference; a SEPARATE run carries the labelled local ledger-only injection, probed before the
   registered begin. Because engine_encore_callbacks.begin itself calls open_attempt (which ORs the sticky ledger
   refusal) even with a false mask, the removed-anchor mutant is NOT required to differ after that call.

B. Suspended and resumed residual (ResumedResidualAnchorTests). A real action KO with a surviving replacement from
   the lifecycle constructor `engine_lifecycle_callbacks.trace_step` on the direct-KO fixture's catalog
   (tests/test_gpu_engine_direct_ko_components.py: its birth `born`, the same KO its tests assert); the successor
   state and cursor are kept as produced. The resume frame opens a fresh execution ledger and risk carry compiled
   against that same catalog (as that module's `play` and the retained driver open a frame), supplies the legal
   replacement and closes the deferred residual. The removed-anchor negative uses the UNREGISTERED resume with the
   labelled local ledger-only injection (Recorder's), which shows propagation, not natural reachability.
"""
import importlib
import unittest

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import transition as t, residual_order as ro
from gpu_engine import engine_execution_completeness as ex, engine_kernel_frame_risk as risk
from gpu_engine import engine_lifecycle_callbacks as life

# The extra probe: immediately before the residual loop's registered Encore begin (exactly one occurrence).
BEGIN = ('                    if _direct_hit_context is not None and _direct_hit_registered'
         ' and _direct_hit_context.data.encore is not None:\n'
         '                        _public_trace,_encore_residual_pending=encore_callbacks.begin(_public_trace,work,side,\n')
BEGIN_PROBE = "                    _anchor_probe(order,'begin',_public_trace)\n"
KEYS = ('tape', 'ledger', 'risk')
SAVED_BANK = ('pending_residual', 'residual_draws', 'effect_draws', 'phazing_draws', 'secondary_draws',
              'sleep_talk_draws', 'queued_actor', 'queued_actions', 'queued_stall', 'replacement_count', 'turn')
CALLBACK_FIELDS = ('words', 'count', 'refusal', 'event_turn', 'event_phase', 'event_generation')

_SHARED = {}


def _differential():
    """The existing differential module (imported lazily so an import failure is a per-test ERROR)."""
    if 'diff' not in _SHARED:
        _SHARED['diff'] = importlib.import_module('test_gpu_engine_residual_anchor_differential')
    return _SHARED['diff']


def _programs():
    """AMENDED / REFERENCE / REMOVED, each with the differential's two hooks plus the pre-begin probe."""
    if 'programs' not in _SHARED:
        diff = _differential()
        source = (diff.ROOT / 'gpu_engine' / 'transition.py').read_text()
        removed = diff._replace_once(source, diff.ANCHOR_GATE, diff.R2_GATE)
        texts = {'amended': source, 'removed': removed,
                 'reference': diff._replace_once(removed, diff.ALL_POSITIONS, diff.UNSKIPPED)}
        _SHARED['programs'] = {
            name: diff._load('r16_' + name, diff._replace_once(diff._hooked(text), BEGIN, BEGIN_PROBE + BEGIN))
            for name, text in texts.items()}
    return _SHARED['programs']


def _recorder(inject):
    """The differential's Recorder, plus the records of the pre-begin probe."""
    base = _differential().Recorder

    class BeginRecorder(base):
        def __init__(self, mask):
            super().__init__(mask)
            self.begin = {}

        def probe(self, order, when, tape):
            if when != 'begin':
                return super().probe(order, when, tape)
            risks = tape.execution.risks
            self.begin.setdefault(order, dict(tape=np.asarray(tape.refusal),
                                              ledger=np.asarray(tape.execution.ledger.refusal),
                                              risk=None if risks is None else np.asarray(risks.carry.risk)))

    return BeginRecorder(inject)


def step_program(name, inject, state, actions, table, chance, tape, context):
    """One eager lifecycle step of a hooked program; `context` None is the unregistered mode."""
    program = _programs()[name]
    recorder = _recorder(inject)
    program._anchor_entry = recorder.entry_hook
    program._anchor_probe = recorder.probe
    extra = {} if context is None else {'_direct_hit_context': context}
    result = program.step_with_chance(state, actions, table, chance, _public_trace=tape, _lifecycle_trace=True, **extra)
    return result, recorder


def production_step(state, actions, table, chance, tape, context):
    extra = {} if context is None else {'_direct_hit_context': context}
    return t.step_with_chance(state, actions, table, chance, _public_trace=tape, _lifecycle_trace=True, **extra)


def kind_counts(tape, kind):
    words = np.asarray(tape.words[..., 0]);count = np.asarray(tape.count)
    return [int((words[lane, :count[lane]] == kind).sum()) for lane in range(len(count))]


class _FixtureGuard:
    """Mixin (not itself a TestCase, so it is never collected). A failure (or SkipTest) while building a fixture
    becomes an ERROR of every test, never zero tests or a skip."""
    _fixture_error = None

    @classmethod
    def setUpClass(cls):
        cls._fixture_error = None
        try:
            cls._build_fixture()
        except Exception as error:   # SkipTest included: it must not turn into a skip here
            cls._fixture_error = error

    def setUp(self):
        if self._fixture_error is not None:
            raise RuntimeError(f'the {type(self).__name__} fixture failed to build') from self._fixture_error

    @classmethod
    def _build_fixture(cls):
        raise NotImplementedError

    def same(self, x, y, label):
        left, right = jax.tree.leaves(x), jax.tree.leaves(y)
        self.assertGreater(len(left), 0, label)
        self.assertEqual(len(left), len(right), label)
        for index, (p, q) in enumerate(zip(left, right)):
            np.testing.assert_array_equal(np.asarray(p), np.asarray(q), err_msg=f'{label}: leaf {index}')

    def same_boundaries(self, seen, want, label, kinds=('before', 'after', 'begin')):
        self.assertGreater(ro.EVENTS, 0)
        for kind in kinds:
            got_map, want_map = getattr(seen, kind), getattr(want, kind)
            self.assertEqual(sorted(got_map), list(range(ro.EVENTS)), f'{label}: {kind} positions')
            self.assertEqual(sorted(want_map), list(range(ro.EVENTS)), f'{label}: {kind} positions')
            for order in range(ro.EVENTS):
                for key in KEYS:
                    if want_map[order][key] is None:
                        self.assertIsNone(got_map[order][key], f'{label}: {kind} order {order} {key}');continue
                    np.testing.assert_array_equal(got_map[order][key], want_map[order][key],
                                                  err_msg=f'{label}: {kind} order {order} {key}')

    def same_traced(self, got, want, label):
        """Gameplay, saved bank, callbacks, ledger, risk carry, then the whole traced result."""
        self.same(got.step.state, want.step.state, f'{label}: gameplay state')
        for name in SAVED_BANK:
            np.testing.assert_array_equal(np.asarray(getattr(got.step.state, name)),
                                          np.asarray(getattr(want.step.state, name)), err_msg=f'{label}: bank {name}')
        for name in CALLBACK_FIELDS:
            self.same(getattr(got.callbacks, name), getattr(want.callbacks, name), f'{label}: callbacks {name}')
        self.same(got.callbacks.cursor, want.callbacks.cursor, f'{label}: cursor')
        self.same(got.callbacks.execution.ledger, want.callbacks.execution.ledger, f'{label}: ledger')
        self.same(got.callbacks.execution.risks.carry, want.callbacks.execution.risks.carry, f'{label}: risk carry')
        self.same(got, want, f'{label}: whole result')

    def removed_negative(self, removed, reference, amended, inject, kind, label):
        """At position 0 (`kind` boundary): same ledger, but the removed program lacks the tape bit on injected lanes."""
        got, want, mine = getattr(removed, kind)[0], getattr(reference, kind)[0], getattr(amended, kind)[0]
        np.testing.assert_array_equal(got['ledger'], want['ledger'], err_msg=f'{label}: ledger')
        self.assertEqual(((want['ledger'][inject]) != 0).tolist(), [True] * int(inject.sum()), f'{label}: injected ledger')
        self.assertEqual(((want['tape'][inject] & ex.UNKNOWN_EXECUTION) != 0).tolist(), [True] * int(inject.sum()),
                         f'{label}: reference carries the bit')
        self.assertEqual(((mine['tape'][inject] & ex.UNKNOWN_EXECUTION) != 0).tolist(), [True] * int(inject.sum()),
                         f'{label}: amended carries the bit')
        self.assertEqual((got['tape'][inject] & ex.UNKNOWN_EXECUTION).tolist(), [0] * int(inject.sum()),
                         f'{label}: removed lacks the bit')
        self.assertFalse(np.array_equal(got['tape'], want['tape']), label)
        np.testing.assert_array_equal(got['tape'][~inject], want['tape'][~inject], err_msg=f'{label}: clean lanes')


class RegisteredEncoreAnchorTests(_FixtureGuard, unittest.TestCase):
    """Case A: one genuinely bound registered Encore residual transaction."""
    B = 8
    COUNTER = np.array([2, 2, 2, 2, 2, 2, 1, 0], np.int32)   # lanes 0-5 tick, lane 6 ends, lane 7 holds no Encore
    INJECT = np.array([0, 1, 0, 1, 0, 0, 1, 1], bool)       # the separate injected run only

    @classmethod
    def _build_fixture(cls):
        fixture = importlib.import_module('test_gpu_engine_encore_owning')
        from gpu_engine import state as state_module, engine_direct_hit_controls as direct
        fixture.EncoreOwningTests.setUpClass()
        F = cls.F = fixture.EncoreOwningTests
        cls.direct = direct
        cls.cb = importlib.import_module('gpu_engine.engine_encore_callbacks')
        cls.table = F.table;cls.producer = F.producer
        cls.context = F.runtime['direct_hit_context']   # the prepared runtime's own registered context
        b = cls.B;rows = j.arange(b);yes = j.ones(b, bool);z = j.zeros(b, j.int32)
        # State: adapted from EncoreOwningTests.component (encore_owning.py:60-62) for a whole step: both actives
        # hold Surf at slot 1 (last used), Pressure, 400 HP and 200 stats (so no KO), and the side `rows % 2` active
        # holds an active Encore locked on that Surf.
        side = rows % 2;active = j.stack((z + 3, z + 4), axis=1);physical = active[rows, side];foe = active[rows, 1 - side]
        vocabulary = F.metadata['vocabulary']
        cls.surf = surf = vocabulary['moves'].index('surf');pressure = vocabulary['abilities'].index('pressure')
        counter = j.asarray(cls.COUNTER)
        s = state_module.empty_state(b)._replace(done=j.zeros(b, bool), active=active, gender=j.ones((b, 2, 6), j.int32),
            hp=j.full((b, 2, 6), 400, j.int32), max_hp=j.full((b, 2, 6), 400, j.int32),
            species=j.broadcast_to(j.array([1, 2])[None, :, None], (b, 2, 6)), level=j.full((b, 2, 6), 80, j.int32),
            ability=j.full((b, 2, 6), pressure, j.int32), stats=j.full((b, 2, 6, 6), 200, j.int32).at[..., 0].set(400))
        types = F.rules.device.species_types[s.species]
        s = s._replace(types=types, base_types=types,
            moves=s.moves.at[rows, side, physical, 1].set(surf).at[rows, 1 - side, foe, 1].set(surf),
            pp=s.pp.at[rows, side, physical, 1].set(8).at[rows, 1 - side, foe, 1].set(8),
            last_action_kind=j.full((b, 2), 2, j.int32), last_action_index=j.ones((b, 2), j.int32),
            encore_counter=s.encore_counter.at[rows, side, physical].set(counter),
            encore_move=s.encore_move.at[rows, side, physical].set(j.where(counter > 0, surf, 0)))
        cls.state = s;cls.side = np.asarray(side);cls.physical = np.asarray(physical)
        # Cursor: encore_owning.py:66-68 (registered stream, initial reveals of both actives, turn 1).
        start = life.register(rows + 64001, **F.kw);initial = life._tape(start, F.producer, 64)
        for seat in (0, 1):
            initial = life._reveal(initial, s, z + seat, z - 1, active[:, seat], eligible=yes, replacement=~yes,
                                   baton=~yes, initial=True)
        initial = initial._replace(cursor=initial.cursor._replace(initialized=yes));initial = life._turn(initial, yes)
        cls.cursor = initial.cursor
        # Tape: encore_owning.py:72 (execution accounting and kernel-risk carry from the prepared runtime).
        tape = life._tape(initial.cursor, F.producer, 64);account = F.runtime['execution_compiled']
        rt = F.runtime['kernel_risk_compiled'].device
        tape = ex.begin_on_tape(tape, ex.initialize(start.stream_id, compiled=account), account.device, active=yes)
        carry = risk.begin_frame_device(risk.initialize_device(tape.stream_id, rt), tape, rt, active=yes)
        cls.tape = tape._replace(execution=tape.execution._replace(risks=risk.Context(carry, rt)))
        cls.actions = j.ones((b, 2), j.int32)   # both actives use slot 1 (Surf; the Encore holder's locked move)
        # Copied from tests/test_gpu_engine_kernel_risk_callsites.py:65-67 (no crit, hits, minimum damage roll).
        cls.chance = t.ChanceInputs(j.zeros((b, 2, 12), j.int32).at[:, :, 4].set(1),
                                    *[j.zeros((b, 2), j.int32) for _ in range(4)], j.zeros(b, j.int32))
        args = (cls.state, cls.actions, cls.table, cls.chance, cls.tape, cls.context)
        cls.clean = {name: step_program(name, None, *args) for name in ('amended', 'reference')}
        cls.injected = {name: step_program(name, cls.INJECT, *args) for name in ('amended', 'reference', 'removed')}
        cls.production = production_step(*args)

    def encore_words(self, tape):
        """Per lane: the tape indices of ENCORE words."""
        words = np.asarray(tape.words);count = np.asarray(tape.count)
        return [[i for i in range(int(count[lane])) if int(words[lane, i, 0]) == self.cb.ENCORE] for lane in range(self.B)]

    def test_registered_fixture_preconditions(self):
        self.assertIs(type(self.context), self.direct.RegisteredContext)
        self.assertIsNotNone(self.context.data.encore, 'the registered context must carry Encore data')
        self.assertEqual(np.asarray(self.cb._bound(self.tape, self.context)).tolist(), [True] * self.B,
                         'Encore data bound to this tape (bindings, risk tables, cursor)')
        self.assertIsNotNone(self.table.entry);self.assertIsNotNone(self.table.encore)
        np.testing.assert_array_equal(np.asarray(self.table.encore.move), np.asarray(self.context.data.encore.installed.move))
        self.assertTrue(bool(np.asarray(self.table.encore.allowed_last)[self.surf]), 'Surf can be Encore-locked')
        rows = np.arange(self.B);s = self.state
        self.assertEqual(np.asarray(self.cursor.physical_active).tolist(), np.asarray(s.active).tolist())
        self.assertEqual(np.asarray(s.encore_counter)[rows, self.side, self.physical].tolist(), self.COUNTER.tolist())
        held = self.COUNTER > 0
        self.assertEqual(np.asarray(s.encore_move)[rows, self.side, self.physical][held].tolist(), [self.surf] * int(held.sum()))
        self.assertEqual(np.asarray(s.moves)[rows, self.side, self.physical, 1].tolist(), [self.surf] * self.B)
        self.assertEqual((np.asarray(s.pp)[rows, self.side, self.physical, 1] > 0).tolist(), [True] * self.B)
        for name in ('amended', 'reference'):
            recorder = self.clean[name][1]
            self.assertEqual(recorder.entry['ledger'].tolist(), [0] * self.B, f'{name}: clean ledger at loop entry')
            for kind in ('before', 'after', 'begin'):
                self.assertEqual(sorted(getattr(recorder, kind)), list(range(ro.EVENTS)), f'{name}: {kind} reached')
        entry = self.injected['amended'][1].entry
        self.assertEqual((entry['tape'][self.INJECT] & ex.UNKNOWN_EXECUTION).tolist(), [0] * int(self.INJECT.sum()))

    def test_registered_encore_tick_really_executes(self):
        result = self.clean['amended'][0];tape = result.callbacks;rows = np.arange(self.B)
        located = self.encore_words(tape);words = np.asarray(tape.words)
        expected = [self.cb.TICK] * 6 + [self.cb.END]
        index = np.zeros(self.B, np.int32)
        for lane in range(self.B):
            if self.COUNTER[lane] == 0:
                self.assertEqual(located[lane], [], f'lane {lane}: no Encore, no word');continue
            self.assertEqual(len(located[lane]), 1, f'lane {lane}: one residual Encore word')
            raw = words[lane, located[lane][0]];index[lane] = located[lane][0]
            self.assertEqual((int(raw[1]), int(raw[2]), int(raw[3]), int(raw[4])),
                             (int(self.side[lane]), int(self.physical[lane]), expected[lane], self.surf), f'lane {lane}')
        owned = np.asarray(self.cb.owned(tape, j.asarray(index)))
        held = self.COUNTER > 0
        self.assertEqual(owned[held].tolist(), [True] * int(held.sum()), 'each Encore word is an owned registered capture')
        after = np.asarray(result.step.state.encore_counter)[rows, self.side, self.physical]
        self.assertEqual(after.tolist(), [1] * 6 + [0, 0])
        ledger = result.callbacks.execution.ledger;site = np.asarray(ledger.site);count = np.asarray(ledger.count)
        for lane in range(self.B):
            sites = site[lane, :count[lane]].tolist()
            self.assertEqual(int(ex.Site.ENCORE) in sites, bool(held[lane]), f'lane {lane}: ENCORE ledger entry')

    def test_registered_amended_equals_unskipped_reference(self):
        (amended, seen), (reference, want) = self.clean['amended'], self.clean['reference']
        self.same_traced(amended, reference, 'registered clean')
        self.same_boundaries(seen, want, 'registered clean')
        # The later real Encore transaction: the same words at the same indices, the same counters.
        self.assertEqual(self.encore_words(amended.callbacks), self.encore_words(reference.callbacks))
        self.same(amended.step.state.encore_counter, reference.step.state.encore_counter, 'encore counter')
        # The position-zero boundary: the tape bit is present exactly where the ledger is refused.
        for kind in ('begin', 'before'):
            boundary = getattr(seen, kind)[0]
            self.assertEqual(((boundary['tape'] & ex.UNKNOWN_EXECUTION) != 0).tolist(), (boundary['ledger'] != 0).tolist(), kind)
        # The same in the separate injected run (local control): amended equals reference there too.
        (amended, seen), (reference, want) = self.injected['amended'], self.injected['reference']
        self.same_traced(amended, reference, 'registered injected')
        self.same_boundaries(seen, want, 'registered injected')

    def test_registered_hooks_are_inert(self):
        self.same(self.production, self.clean['amended'][0], 'hooked amended vs production (registered)')

    def test_registered_injected_removed_anchor_probe_before_begin(self):
        # Local control (ledger-only injection, tape bit absent at loop entry), kept apart from the clean transaction.
        # Probed immediately BEFORE the registered begin: after it, begin's own open_attempt may OR the refusal.
        self.removed_negative(self.injected['removed'][1], self.injected['reference'][1], self.injected['amended'][1],
                              self.INJECT, 'begin', 'registered pre-begin')


class ResumedResidualAnchorTests(_FixtureGuard, unittest.TestCase):
    """Case B: a real KO-suspended residual, resumed with its replacement in an instrumented frame."""
    B = 4
    INJECT = np.array([0, 1, 0, 1], bool)   # the unregistered injected run only

    @classmethod
    def _build_fixture(cls):
        fixture = importlib.import_module('test_gpu_engine_direct_ko_components')
        fixture.DirectKOComponentTests.setUpClass()
        f = cls.f = fixture.DirectKOComponentTests()
        b = cls.B;yes = j.ones(b, bool)
        cls.table = f.table;cls.context = f.context
        # Birth (direct_ko_components.py:45-54): side 1's active at 10 HP, a healthy bench; side 0 faster.
        cls.state0, cls.cursor0, _ = f.born(b, last=False, consume=False)
        # The real action KO through the lifecycle constructor (as engine_lifecycle_callbacks tests :46-49, :124).
        cls.ko = life.trace_step(cls.state0, j.zeros((b, 2), j.int32), cls.table, cursor=cls.cursor0,
                                 chance_inputs=f.chance(b), capacity=64, **f.kw)
        # The resume frame on the KO's own cursor, same catalog; fresh accounting and risk carry, as play() at
        # direct_ko_components.py:57-58 (without its refusal preset) and the retained driver (:268-276).
        tape = life._tape(cls.ko.cursor, f.producer, 64)
        tape = ex.begin_on_tape(tape, ex.initialize(cls.ko.cursor.stream_id, compiled=f.account), f.account.device, active=yes)
        carry = risk.begin_frame_device(risk.initialize_device(tape.stream_id, f.risks.device), tape, f.risks.device, active=yes)
        cls.tape = tape._replace(execution=tape.execution._replace(risks=risk.Context(carry, f.risks.device)))
        cls.actions = j.array([[0, 4]] * b, j.int32)   # side 1 sends the replacement in slot 1; side 0's is not re-run
        cls.chance = f.chance(b)
        args = (cls.ko.state, cls.actions, cls.table, cls.chance, cls.tape)
        cls.registered = {name: step_program(name, None, *args, cls.context) for name in ('amended', 'reference')}
        cls.production = production_step(*args, cls.context)
        cls.unregistered = {name: step_program(name, cls.INJECT, *args, None) for name in ('amended', 'reference', 'removed')}

    def test_resume_fixture_preconditions(self):
        ko, b = self.ko, self.B
        self.assertIsNotNone(self.table.entry);self.assertIsNotNone(self.table.encore)
        # A real suspension: the KO, the pending residual, the forced replacement and a surviving bench.
        self.assertEqual(np.asarray(ko.state.hp[:, 1, 0]).tolist(), [0] * b)
        self.assertEqual(np.asarray(ko.state.pending_residual).tolist(), [True] * b)
        self.assertEqual(np.asarray(ko.state.forced_switch).tolist(), [[False, True]] * b)
        self.assertEqual(np.asarray(ko.state.done).tolist(), [False] * b)
        self.assertEqual((np.asarray(ko.state.hp[:, 1, 1]) > 0).tolist(), [True] * b)
        self.assertEqual(kind_counts(ko.callbacks, life.UPKEEP), [0] * b)
        self.assertEqual(kind_counts(ko.callbacks, life.TURN), [0] * b)
        # The saved residual bank holds the suspended turn's draws.
        self.assertEqual(np.asarray(ko.state.residual_draws).any(axis=(1, 2)).tolist(), [True] * b)
        # Identities agree: stream, catalog bindings, physical actives, the fresh ledger's namespace.
        np.testing.assert_array_equal(np.asarray(ko.cursor.stream_id), np.asarray(self.cursor0.stream_id))
        np.testing.assert_array_equal(np.asarray(self.tape.stream_id), np.asarray(ko.cursor.stream_id))
        np.testing.assert_array_equal(np.asarray(self.tape.execution.ledger.stream_id), np.asarray(ko.cursor.stream_id))
        np.testing.assert_array_equal(np.asarray(self.tape.engine_binding), np.asarray(self.f.producer.engine_binding, np.uint32))
        self.assertEqual(np.asarray(ko.cursor.physical_active).tolist(), np.asarray(ko.state.active).tolist())
        self.assertEqual(np.asarray(self.tape.execution.ledger.opened).tolist(), [True] * b)
        self.assertEqual(np.asarray(self.tape.execution.ledger.refusal).tolist(), [0] * b)
        for label, runs in (('registered', self.registered), ('unregistered', self.unregistered)):
            for name, (_, recorder) in runs.items():
                self.assertEqual(recorder.entry['ledger'].tolist(), [0] * b, f'{label} {name}: clean ledger at loop entry')
                for kind in ('before', 'after', 'begin'):
                    self.assertEqual(sorted(getattr(recorder, kind)), list(range(ro.EVENTS)), f'{label} {name}: {kind}')
        entry = self.unregistered['amended'][1].entry
        self.assertEqual((entry['tape'][self.INJECT] & ex.UNKNOWN_EXECUTION).tolist(), [0] * int(self.INJECT.sum()))

    def test_suspension_closes_once_on_the_resumed_step(self):
        ko, b = self.ko, self.B
        for label, result in (('registered', self.registered['amended'][0]), ('unregistered', self.unregistered['amended'][0])):
            state, tape = result.step.state, result.callbacks
            self.assertEqual(np.asarray(state.pending_residual).tolist(), [False] * b, label)
            self.assertEqual(np.asarray(state.active[:, 1]).tolist(), [1] * b, f'{label}: replacement installed')
            self.assertEqual(kind_counts(tape, life.SWITCH_INSTALLED), [1] * b, label)
            self.assertEqual(kind_counts(tape, life.UPKEEP), [1] * b, f'{label}: the deferred residual closes once')
            self.assertEqual(kind_counts(tape, life.TURN), [1] * b, label)
            # The action turn advanced once (at the KO step) and not again at the replacement.
            self.assertEqual(np.asarray(ko.state.turn).tolist(), (np.asarray(self.state0.turn) + 1).tolist(), label)
            self.assertEqual(np.asarray(state.turn).tolist(), np.asarray(ko.state.turn).tolist(), label)
            self.assertEqual(np.asarray(ko.cursor.turn).tolist(), np.asarray(self.cursor0.turn).tolist(), label)
            self.assertEqual(np.asarray(tape.cursor.turn).tolist(), (np.asarray(ko.cursor.turn) + 1).tolist(), label)
            words = np.asarray(tape.words[..., 0]);turns = np.asarray(tape.event_turn);count = np.asarray(tape.count)
            for lane in range(b):
                self.assertGreater(int(count[lane]), 0)
                for i in range(int(count[lane])):
                    expected = int(ko.cursor.turn[lane]) + (1 if int(words[lane, i]) == life.TURN else 0)
                    self.assertEqual(int(turns[lane, i]), expected, f'{label}: lane {lane} event {i}')
            # The saved bank is consumed by the closure.
            self.assertEqual(np.asarray(state.residual_draws).any(axis=(1, 2)).tolist(), [False] * b, label)
            self.assertEqual(np.asarray(state.queued_actor).tolist(), [-1] * b, label)

    def test_resumed_amended_equals_unskipped_reference(self):
        (amended, seen), (reference, want) = self.registered['amended'], self.registered['reference']
        self.same_traced(amended, reference, 'registered resume')
        self.same_boundaries(seen, want, 'registered resume')
        boundary = seen.before[0]
        self.assertEqual(((boundary['tape'] & ex.UNKNOWN_EXECUTION) != 0).tolist(), (boundary['ledger'] != 0).tolist())
        (amended, seen), (reference, want) = self.unregistered['amended'], self.unregistered['reference']
        self.same_traced(amended, reference, 'unregistered injected resume')
        self.same_boundaries(seen, want, 'unregistered injected resume')
        # The position-zero propagation on the resumed step: the injected ledger refusal is on the tape at the first
        # risk read, and the tape bit is present exactly where the ledger is refused.
        boundary = seen.before[0]
        self.assertEqual(((boundary['tape'] & ex.UNKNOWN_EXECUTION) != 0).tolist(), (boundary['ledger'] != 0).tolist())
        self.assertEqual(((boundary['tape'][self.INJECT] & ex.UNKNOWN_EXECUTION) != 0).tolist(), [True] * int(self.INJECT.sum()))

    def test_resumed_hooks_are_inert(self):
        self.same(self.production, self.registered['amended'][0], 'hooked amended vs production (registered resume)')

    def test_unregistered_resume_removed_anchor_negative(self):
        # Local control (ledger-only injection); unregistered, so no begin call ORs the refusal before the read.
        for kind in ('begin', 'before'):
            self.removed_negative(self.unregistered['removed'][1], self.unregistered['reference'][1],
                                  self.unregistered['amended'][1], self.INJECT, kind, f'unregistered resume {kind}')


if __name__ == '__main__':
    unittest.main()
