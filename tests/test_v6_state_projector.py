"""The v6 STATE projector (pokezero.v6_state_projector, gpu_engine.v6_state_projector). The public entry points are
``project(facts, active, batch=...)`` for the canonical catalogue and ``project_declaration(declaration, ...)`` for a v6
declaration; blocks, columns, tokens and divisors are derived inside each call and never returned. Nothing reads the
projectors; every block stays DECLARED_ONLY.

All six catalogue STATE blocks are closed and projectable: the three duration blocks (delayed, restrict, locked) were
filled at Showdown 24c80eef. The open-block refusal is still tested, through a test-local declaration that REOPENS
those three blocks.

Oracles: the contract's own descriptors (column names, tokens, divisors); EXPECTED, a hand-written map of every fact name
to its block, column, token scope and observer side (not derived from the module's FACTS); an exact Fraction oracle for
every quotient; the fact dictionaries today's device tracker readout actually emits; the recorded golden states used by
the contract's test; and the pinned simulator's own data read through Node.
"""
import ast
import dataclasses
import importlib.util
import re
import unittest
import warnings
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from unittest import mock

import numpy as np

from pokezero import v6_catalogue
from pokezero import v6_contract as v6
from pokezero import v6_state_projector as ref
from _showdown_root import showdown_root

HAS_JAX = importlib.util.find_spec('jax') is not None
ROOT = showdown_root()
HAS_SHOWDOWN = (ROOT / 'dist' / 'sim' / 'index.js').exists()
REPO = Path(__file__).resolve().parent.parent
# Catalogue order. The three duration blocks were filled at Showdown 24c80eef; REOPENED is the set the test-local
# reopened declaration opens again, to keep the open-block refusal under test.
CLOSED = ('state.hail.v1', 'state.side_timers.v1', 'state.delayed.v1', 'state.restrict.v1', 'state.locked.v1',
          'state.stockpile.v1')
REOPENED = ('state.delayed.v1', 'state.restrict.v1', 'state.locked.v1')
# The filled divisors, written out by hand (the Captain's rulings of 14:41Z, checked at the pin).
FILLED_DIVISORS = {'state.delayed.v1': (3.0, 3.0), 'state.restrict.v1': (2.0, 6.0, 1.0), 'state.locked.v1': (5.0, 5.0)}
TOKENS = {'field': (0,), 'tendency': (22,), 'mon': tuple(range(1, 13)), 'move': (13, 14, 15, 16)}
OWN, OPPONENT, PER_TOKEN = 'own', 'opponent', 'per token (own Pokemon 1-6, opponent Pokemon 7-12)'
# Written out by hand: fact name -> (block, contract column, token scope, observer side).
EXPECTED = {
    'opp_set_hail': ('state.hail.v1', 'hail_set_this_game_by_opponent', 'tendency', OPPONENT),
    'self_reflect_turns': ('state.side_timers.v1', 'own_reflect_turns', 'field', OWN),
    'opp_reflect_turns': ('state.side_timers.v1', 'opponent_reflect_turns', 'field', OPPONENT),
    'self_light_screen_turns': ('state.side_timers.v1', 'own_light_screen_turns', 'field', OWN),
    'opp_light_screen_turns': ('state.side_timers.v1', 'opponent_light_screen_turns', 'field', OPPONENT),
    'self_safeguard_turns': ('state.side_timers.v1', 'own_safeguard_turns', 'field', OWN),
    'opp_safeguard_turns': ('state.side_timers.v1', 'opponent_safeguard_turns', 'field', OPPONENT),
    'self_mist_turns': ('state.side_timers.v1', 'own_mist_turns', 'field', OWN),
    'opp_mist_turns': ('state.side_timers.v1', 'opponent_mist_turns', 'field', OPPONENT),
    'self_delayed_attack_turns': ('state.delayed.v1', 'own_side_turns_until_delayed_attack', 'field', OWN),
    'opp_delayed_attack_turns': ('state.delayed.v1', 'opponent_side_turns_until_delayed_attack', 'field', OPPONENT),
    'taunt_turns': ('state.restrict.v1', 'taunt_turns', 'mon', PER_TOKEN),
    'disable_turns': ('state.restrict.v1', 'disable_turns', 'mon', PER_TOKEN),
    'move_disabled': ('state.restrict.v1', 'own_move_disabled', 'move', OWN),
    'locked_move_turns': ('state.locked.v1', 'locked_move_turns', 'mon', PER_TOKEN),
    'chain_count': ('state.locked.v1', 'chain_count', 'mon', PER_TOKEN),
    'stockpile_count': ('state.stockpile.v1', 'stockpile_count', 'mon', PER_TOKEN),
    'substitute_hp_upper': ('state.substitute_evidence.v1', 'substitute_hp_upper', 'mon', PER_TOKEN),   # live only
    'substitute_hp_lower': ('state.substitute_evidence.v1', 'substitute_hp_lower', 'mon', PER_TOKEN),   # live only
}
SIDE_PAIRS = (('self_reflect_turns', 'opp_reflect_turns'), ('self_light_screen_turns', 'opp_light_screen_turns'),
              ('self_safeguard_turns', 'opp_safeguard_turns'), ('self_mist_turns', 'opp_mist_turns'),
              ('self_delayed_attack_turns', 'opp_delayed_attack_turns'))


def mon_values(d, seed):
    """Counts 0..d per Pokemon token; each opponent token is one more (mod d + 1) than the matching own token."""
    return np.array([[(t % 6 + row + seed + (t >= 6)) % (d + 1) for t in range(12)] for row in range(2)], np.int32)


# Hand-chosen counts, batch 2: the self and opponent value of every pair differ in every row, and own and opponent
# Pokemon tokens differ.
VALUES = {
    'opp_set_hail': np.array([1, 0], np.int32),
    'self_reflect_turns': np.array([1, 2], np.int32), 'opp_reflect_turns': np.array([3, 4], np.int32),
    'self_light_screen_turns': np.array([5, 1], np.int32), 'opp_light_screen_turns': np.array([2, 3], np.int32),
    'self_safeguard_turns': np.array([4, 5], np.int32), 'opp_safeguard_turns': np.array([1, 3], np.int32),
    'self_mist_turns': np.array([2, 5], np.int32), 'opp_mist_turns': np.array([4, 1], np.int32),
    'self_delayed_attack_turns': np.array([1, 2], np.int32), 'opp_delayed_attack_turns': np.array([2, 1], np.int32),
    'taunt_turns': mon_values(4, 0), 'disable_turns': mon_values(6, 1),
    'move_disabled': np.array([[1, 0, 0, 1], [0, 1, 1, 0]], np.int32),
    'locked_move_turns': mon_values(3, 2), 'chain_count': mon_values(5, 3), 'stockpile_count': mon_values(3, 1),
    'substitute_hp_upper': mon_values(64, 5), 'substitute_hp_lower': mon_values(64, 4),
}


def with_blocks(**changes):
    """The V0 catalogue with some blocks replaced: ``changes`` maps an underscored key to field changes."""
    blocks = []
    for block in v6.V0_CATALOGUE:
        change = changes.get(block.v6_key.replace('.', '_'))
        blocks.append(block._replace(**change) if change else block)
    return v6.V6Declaration(tuple(blocks))


def filled_declaration():
    """The live catalogue: every block closed, the Substitute evidence block included."""
    return v6_catalogue.live_declaration()


def reopened_declaration():
    """Test-local: the three duration blocks with their divisors open again."""
    return with_blocks(**{key.replace('.', '_'): dict(v6_divisors=None, v6_open=(('v6_divisors', 'test-local reopen'),))
                          for key in REOPENED})


def descriptor(declaration, key):
    return next(block for block in declaration.v6_blocks if block.v6_key == key)


def place(fact, declaration):
    """(block key, column index, divisor, tokens) of a fact, from EXPECTED and the contract descriptor."""
    key, column, scope, _ = EXPECTED[fact]
    block = descriptor(declaration, key)
    index = block.v6_columns.index(column)
    return key, index, int(block.v6_divisors[index]), TOKENS[scope]


def expected_blocks(declaration, facts, active, batch):
    """The blocks the projectors must write, computed from EXPECTED, the descriptors and the quotient oracle."""
    table = ref.quotient_table()
    out = {key: np.zeros((batch, 29, len(descriptor(declaration, key).v6_columns)), np.float32)
           for key in ref.projectable(declaration)}
    bad = np.zeros(batch, bool)
    for fact, value in facts.items():
        key, index, d, tokens = place(fact, declaration)
        row_bad = (value < 0) | (value > d)
        clean = table[d, np.clip(value, 0, d)]
        if EXPECTED[fact][2] == 'mon':
            clean = np.where(active, clean, np.float32(0))
            row_bad = row_bad & active
        if clean.ndim == 1:
            clean = clean[:, None]
        else:
            row_bad = row_bad.any(axis=-1)
        bad |= row_bad
        out[key][:, list(tokens), index] = clean
    return out, bad


def counts(rng, fact, declaration, batch, *, bad=0.0):
    _, _, d, tokens = place(fact, declaration)
    size = (batch,) if EXPECTED[fact][2] in ('field', 'tendency') else (batch, len(tokens))
    value = rng.integers(0, d + 1, size)
    poison = rng.random(size) < bad
    wrong = np.array([-1, -7, d + 1, d + 9, 2 ** 31 - 1, -2 ** 31])
    return np.where(poison, wrong[rng.integers(0, len(wrong), size)], value).astype(np.int32)


def random_active(rng, batch):
    active = np.zeros((batch, 12), bool)
    for row in range(batch):
        active[row, rng.integers(0, 6)] = rng.random() < 0.95
        active[row, 6 + rng.integers(0, 6)] = rng.random() < 0.95
    return active


def device():
    from gpu_engine import v6_state_projector as module
    return module


class RefusalAssertions:
    def built(self, call, *args, **kwargs):
        """The value of a call that must succeed; any exception fails the test by assertion, not as an error."""
        try:
            return call(*args, **kwargs)
        except Exception as error:   # noqa: BLE001  (reported, never swallowed)
            self.fail(f'{getattr(call, "__name__", call)} raised {error!r}')

    def assertRefuses(self, error, message, call, *args, **kwargs):
        """The call raises, the exception is an ``error`` and its message contains ``message``. Any other outcome is an
        assertion failure. A different exception is kept with its traceback (assertRaises would clear it) and chained
        into the failure, so mutation evidence can see what was raised and where."""
        try:
            call(*args, **kwargs)
        except Exception as error_raised:
            raised = error_raised
        else:
            self.fail(f'{getattr(call, "__name__", call)} did not raise')
        try:
            self.assertIsInstance(raised, error, repr(raised))
            self.assertIn(message, str(raised))
        except AssertionError as failure:
            raise failure from raised

    def projectors(self):
        """(name, project_declaration) for the reference and, with JAX, the device projector eager and under jit."""
        out = [('reference', ref.project_declaration)]
        if HAS_JAX:
            import jax
            out.append(('device', device().project_declaration))

            def jitted(declaration, facts, active=None, *, batch):
                return jax.jit(lambda f, a: device().project_declaration(declaration, f, a, batch=batch))(facts, active)
            out.append(('device-jit', jitted))
        return out

    def plan_calls(self):
        """(name, call) that derives the catalogue's plan: the reference's ``projectable`` and, with JAX, the device
        projector over the catalogue (both through the shared derivation)."""
        out = [('reference', ref.projectable)]
        if HAS_JAX:
            out.append(('device', lambda: device().project_declaration(ref._CATALOGUE, {}, batch=1)))
        return out

    def canonical(self):
        """(name, project) for the canonical-catalogue entry points."""
        out = [('reference', ref.project)]
        if HAS_JAX:
            import jax
            out.append(('device', device().project))
            out.append(('device-jit', lambda facts, active=None, *, batch:
                        jax.jit(lambda f, a: device().project(f, a, batch=batch))(facts, active)))
        return out

    def assertSameBlocks(self, got, want, label):
        got, bad = got
        want, want_bad = want
        self.assertEqual(sorted(got), sorted(want), label)   # jit returns the dict with its keys sorted
        for key in want:
            self.assertEqual(np.asarray(got[key]).dtype, np.float32, (label, key))
            self.assertEqual(np.asarray(got[key]).tobytes(), np.asarray(want[key]).tobytes(), (label, key))
        self.assertEqual(np.asarray(bad).tolist(), np.asarray(want_bad).tolist(), label)


class QuotientTableTests(RefusalAssertions, unittest.TestCase):
    def test_every_entry_is_the_nearest_float32_and_no_tie_occurs(self):
        table = ref.quotient_table()
        self.assertEqual(table.shape, (65, 65))
        self.assertEqual(table.dtype, np.float32)
        checked = 0
        for d in range(1, 65):
            for v in range(d + 1):
                got = table[d, v]
                exact = Fraction(v, d)
                distance = abs(Fraction(float(got)) - exact)
                for neighbour in np.nextafter(got, np.array([-np.inf, np.inf], np.float32)):
                    other = abs(Fraction(float(neighbour)) - exact)
                    self.assertLess(distance, other, (d, v))   # strictly nearer: nearest, and never a tie
                checked += 1
            self.assertFalse(table[d, d + 1:].any())
        self.assertFalse(table[0].any())
        self.assertEqual(checked, sum(d + 1 for d in range(1, 65)))

    def test_the_canonical_table_is_immutable_bytes_and_every_view_is_fresh_and_read_only(self):
        self.assertIs(type(ref._QUOTIENTS), bytes)
        self.assertEqual(len(ref._QUOTIENTS), 65 * 65 * 4)
        first, second = ref.quotient_table(), ref.quotient_table()
        self.assertIsNot(first, second)
        self.assertIsNot(ref.table_view(), ref.table_view())
        for view in (first, ref.table_view()):
            with self.assertRaises(ValueError):
                view[5, 1] = 0.5
            with self.assertRaises(ValueError):
                view.setflags(write=True)

    def test_altering_any_reachable_table_changes_no_projection(self):
        """dtype reinterpretation, a shape change and a non-canonical stride layout on every array a caller can reach
        leave the current and every later projection unchanged, in all three paths."""
        facts = {'self_reflect_turns': np.arange(6, dtype=np.int32), 'opp_set_hail': np.array([1, 0] * 3, np.int32)}
        before = {name: project(facts, batch=6) for name, project in self.canonical()}
        altered = []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for reach in (ref.quotient_table, ref.table_view):
                for change in ('dtype', 'shape', 'strides'):
                    view = reach()
                    try:
                        if change == 'dtype':
                            view.dtype = np.int32
                        elif change == 'shape':
                            view.shape = (65 * 65,)
                        else:
                            view.strides = (4, 260)   # transposed layout of the same buffer
                        altered.append((reach.__name__, change))
                    except (AttributeError, ValueError, TypeError):
                        pass   # numpy refused the alteration itself
                    for name, project in self.canonical():
                        self.assertSameBlocks(project(facts, batch=6), before[name], (reach.__name__, change, name))
        self.assertGreaterEqual(len(altered), 2, altered)   # alterations were really made
        self.assertEqual(ref.quotient_table()[5, 1], np.float32(0.2))
        self.assertEqual(ref.quotient_table().dtype, np.float32)


class DerivationTests(RefusalAssertions, unittest.TestCase):
    def test_catalogue_projects_all_six_blocks(self):
        self.assertEqual(self.built(ref.projectable), CLOSED)
        live = v6_catalogue.live_declaration()   # V0's six, then the Substitute evidence block
        self.assertEqual(ref.projectable(live), CLOSED + ('state.substitute_evidence.v1',))
        self.assertEqual(ref.projectable(live), ref.STATE_BLOCKS)
        self.assertEqual(ref.open_facts(), frozenset())
        self.assertEqual(set(ref.STATE_BLOCKS), {b.v6_key for b in live.v6_blocks if b.v6_kind == 'STATE'})
        for key, divisors in FILLED_DIVISORS.items():
            block = v6.v0_catalogue_block(key)
            self.assertFalse(block.v6_is_open, key)
            self.assertEqual(block.v6_divisors, divisors, key)
        reopened = reopened_declaration()
        self.assertEqual(ref.projectable(reopened), tuple(k for k in CLOSED if k not in REOPENED))
        self.assertEqual(ref.open_facts(reopened), frozenset(f for f, (key, *_) in EXPECTED.items() if key in REOPENED))
        self.assertEqual(len(ref.open_facts(reopened)), 7)

    def test_the_hand_map_covers_every_fact_and_column(self):
        names = [fact for facts in ref.FACTS.values() for _, fact, _ in facts]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), set(EXPECTED))
        declaration = filled_declaration()
        for key in ref.STATE_BLOCKS:
            self.assertEqual(sorted(column for k, column, _, _ in EXPECTED.values() if k == key),
                             sorted(descriptor(declaration, key).v6_columns), key)

    def test_no_specification_object_is_exposed(self):
        self.assertFalse(hasattr(ref, 'ProjectionSpec'))
        self.assertFalse(hasattr(ref, 'projection_spec'))
        self.assertTrue(all(type(key) is str for key in ref.projectable()))
        self.assertTrue(all(type(fact) is str for fact in ref.open_facts()))
        blocks, bad = ref.project({}, batch=1)
        self.assertEqual(set(map(type, blocks.values())), {np.ndarray})
        self.assertIs(type(bad), np.ndarray)

    def test_derived_indices_and_divisors_are_exact_ints(self):
        for plan in (ref._plan(ref._CATALOGUE), ref._plan(filled_declaration())):
            for block in plan:
                self.assertIs(type(block.open), bool)
                for column in block.columns:
                    self.assertIs(type(column.index), int)
                    self.assertTrue(column.divisor is None or type(column.divisor) is int, column)
                    self.assertTrue(all(type(t) is int for t in column.tokens), column)

    def test_token_drift_is_refused(self):
        mon = tuple(range(1, 13))
        for key, tokens in (('state_stockpile_v1', (1,)),                     # partial overlap
                            ('state_stockpile_v1', mon[:-1]),                 # a missing token
                            ('state_stockpile_v1', (0,) + mon),               # an extra token
                            ('state_side_timers_v1', (0, 22)),                # an extra token
                            ('state_restrict_v1', mon),                       # the move tokens missing
                            ('state_hail_v1', (0,))):                         # a different token
            for name, project in self.projectors()[:2]:
                self.assertRefuses(ValueError, 'the fact scopes write tokens', project,
                                   with_blocks(**{key: dict(v6_tokens=tokens)}), {}, batch=1)
        self.built(ref.project_declaration, with_blocks(state_stockpile_v1=dict(v6_tokens=mon)), {}, batch=1)

    def test_the_scope_metadata_is_three_separate_parts(self):
        """Each scope's token placement, input shape per row and mask rule, spelled out here."""
        self.assertEqual({name: tuple(scope) for name, scope in ref.SCOPES.items()}, {
            'field': ((0,), (), None), 'tendency': ((22,), (), None),
            'mon': (tuple(range(1, 13)), (12,), (0, 12)), 'move': ((13, 14, 15, 16), (4,), None),
            'opponent_mon': ((7, 8, 9, 10, 11, 12), (6,), (6, 12))})
        self.assertTrue(all(type(scope) is ref.Scope for scope in ref.SCOPES.values()))
        self.assertIs(type(ref.SCOPES), MappingProxyType)
        for block in ref._plan(ref._CATALOGUE):
            for column in block.columns:
                scope = ref.SCOPES[column.scope]
                self.assertEqual((column.tokens, column.input_shape, column.mask), tuple(scope), column.fact)

    def test_scope_parts_are_exact_ints(self):
        """The two exact-int guard cases from #2097's review, on the scope metadata: a field scope of (False,) for (0,)
        and a Pokemon scope of (True, 2, ..., 12) for (1, ..., 12). Both compare equal to the declared tokens, so only
        the exact-int check refuses them. The opponent-Pokemon scope (7, ..., 12) has no equal-valued bool, so an int
        subclass of value 7 and a NumPy int64 7 play that role there. Every refusal comes from the registry check,
        with the private cache cleared, on the reference and the device projector."""
        class Int(int):
            pass
        cases = ((ref.FIELD, 'tokens', (False,)), (ref.MON, 'tokens', (True, *range(2, 13))),
                 (ref.OPPONENT_MON, 'tokens', (Int(7), *range(8, 13))),
                 (ref.OPPONENT_MON, 'tokens', (np.int64(7), *range(8, 13))),
                 (ref.MOVE, 'input_shape', (np.int64(4),)), (ref.MON, 'mask', (False, 12)),
                 (ref.OPPONENT_MON, 'mask', (6, Int(12))))
        for scope, part, value in cases:
            original = ref.SCOPES[scope]
            self.assertEqual(value, getattr(original, part))   # equal in value: only the exact-int check can refuse
            changed = MappingProxyType({**ref.SCOPES, scope: original._replace(**{part: value})})
            for name, call in self.plan_calls():
                with self.subTest(scope=scope, part=part, value=repr(value), projector=name):
                    with mock.patch.object(ref, 'SCOPES', changed), mock.patch.dict(ref._PLANS, clear=True):
                        self.assertRefuses(ValueError, ref.EXACT_INT_REFUSAL, call)

    def test_malformed_scope_records_are_refused(self):
        """Generated over every scope in the registry: an over-long or shortened record, a subclass, a plain tuple, and
        each part's wrong shape. The registry itself must be an exact mapping proxy."""
        class SubScope(ref.Scope):
            pass
        for name, scope in ref.SCOPES.items():
            tokens, shape, mask = scope
            forms = {'over-long': tuple.__new__(ref.Scope, (*scope, None)),
                     'shortened': tuple.__new__(ref.Scope, tuple(scope)[:2]),
                     'subclass': SubScope(*scope), 'plain tuple': tuple(scope),
                     'tokens as a list': ref.Scope(list(tokens), shape, mask),
                     'a repeated token': ref.Scope(tokens + tokens[:1], shape, mask),
                     'a token out of range': ref.Scope(tokens[:-1] + (29,), shape, mask),
                     'a shape for another width': ref.Scope(tokens, (len(tokens) + 1,), mask),
                     'a mask of another width': ref.Scope(tokens, shape, (0, 1) if mask != (0, 1) else (0, 2))}
            for form, value in forms.items():
                changed = MappingProxyType({**ref.SCOPES, name: value})
                with self.subTest(scope=name, form=form):
                    with mock.patch.object(ref, 'SCOPES', changed), mock.patch.dict(ref._PLANS, clear=True):
                        self.assertRefuses(ValueError, '', ref.projectable)
        with mock.patch.object(ref, 'SCOPES', dict(ref.SCOPES)), mock.patch.dict(ref._PLANS, clear=True):
            self.assertRefuses(ValueError, 'SCOPES is an exact mapping proxy', ref.projectable)
        # The registry as a whole: exactly the five scopes, each with its own meaning.
        scopes = dict(ref.SCOPES)
        without = lambda name: {k: v for k, v in scopes.items() if k != name}
        registries = {
            'empty': ({}, "missing ['field', 'mon', 'move', 'opponent_mon', 'tendency']"),
            'the opponent scope omitted': (without(ref.OPPONENT_MON), "missing ['opponent_mon']"),
            'a used scope removed': (without(ref.MON), "missing ['mon']"),
            'an extra alias': ({**scopes, 'pokemon': scopes[ref.MON]}, "extra [\"'pokemon'\"]"),
            'an empty key': ({**scopes, '': scopes[ref.FIELD]}, "extra [\"''\"]"),
            'the whole Pokemon scope as the opponent scope': ({**scopes, ref.OPPONENT_MON: scopes[ref.MON]},
                                                             'writes exactly its own tokens with its own mask'),
            'two opponent tokens read as one scalar': ({**scopes, ref.OPPONENT_MON: ref.Scope((7, 8), (), None)},
                                                       'one value per row for exactly one token'),
            'a field scalar spread over two tokens': ({**scopes, ref.FIELD: ref.Scope((0, 22), (), None)},
                                                      'one value per row for exactly one token'),
            'the own half as the opponent scope': ({**scopes, ref.OPPONENT_MON: ref.Scope((1, 2, 3, 4, 5, 6), (6,), (0, 6))},
                                                   'writes exactly its own tokens with its own mask')}
        for label, (registry, message) in registries.items():
            with self.subTest(registry=label):
                with mock.patch.object(ref, 'SCOPES', MappingProxyType(registry)), mock.patch.dict(ref._PLANS, clear=True):
                    for name, call in self.plan_calls():
                        self.assertRefuses(ValueError, message, call)

    def test_scope_equality_and_hashing_check_both_operands(self):
        """Worker rule 9 on the private Scope record: (False,) compares equal to (0,) as a plain tuple, so a Scope compares
        and hashes only after both operands are checked; a plain tuple is never equal to a Scope."""
        good, bad = ref.Scope((0,), (), None), ref.Scope((False,), (), None)
        self.assertTrue(tuple(good) == tuple(bad) and hash(tuple(good)) == hash(tuple(bad)))   # the collision
        for call in (lambda: good == bad, lambda: bad == good, lambda: bad != good, lambda: hash(bad),
                     lambda: {good: 1}[bad]):
            self.assertRefuses(ValueError, ref.EXACT_INT_REFUSAL, call)
        self.assertEqual({good: 1}[ref.Scope((0,), (), None)], 1)   # control
        for plain_compare, expected in ((lambda: tuple(good) == good, False), (lambda: good == tuple(good), False),
                                        (lambda: good != tuple(good), True)):
            self.assertIs(plain_compare(), expected)

    def test_the_refusal_helper_keeps_a_wrong_exception_in_the_failure(self):
        """assertRefuses chains a refusal of the wrong type, with its traceback, into its failure."""
        def refuse_wrongly():
            raise TypeError('the wrong refusal')
        try:
            self.assertRefuses(ValueError, 'the wrong refusal', refuse_wrongly)
        except AssertionError as failure:
            cause = failure.__cause__
        else:
            self.fail('assertRefuses accepted a TypeError for a ValueError')
        self.assertIs(type(cause), TypeError)
        tb = cause.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        self.assertEqual(tb.tb_frame.f_code.co_name, 'refuse_wrongly')

    def test_scope_methods_refuse_a_foreign_or_subclass_receiver(self):
        """Worker rule 9b: no Scope method answers for a receiver that is not an intact, exact Scope. Unbound calls with
        foreign receivers, in both operand orders, and a subclass that overrides equality, asked through every
        inherited comparison and hash, are refused; an intact Scope is unequal to a foreign operand."""
        good = ref.Scope((0,), (), None)

        class Overriding(ref.Scope):
            __slots__ = ()

            def __eq__(self, other):
                return True
            __hash__ = ref.Scope.__hash__
        sub = Overriding((0,), (), None)
        for receiver in (None, (0,), ((0,), (), None), sub):
            with self.subTest(receiver=type(receiver).__name__):
                for call in (lambda: ref.Scope.__eq__(receiver, good), lambda: ref.Scope.__ne__(receiver, good),
                             lambda: ref.Scope.__eq__(receiver, receiver), lambda: ref.Scope.__hash__(receiver)):
                    self.assertRefuses(ValueError, 'a scope is an exact Scope of three fields', call)
        for call in (lambda: sub != good, lambda: hash(sub)):
            self.assertRefuses(ValueError, 'a scope is an exact Scope of three fields', call)
        for operand in (None, (0,), ((0,), (), None)):
            self.assertIs(ref.Scope.__eq__(good, operand), False)
            self.assertIs(ref.Scope.__ne__(good, operand), True)

    def test_scope_representation_refuses_a_record_that_is_not_intact(self):
        """Worker rule 9b on the representation: Scope.__repr__ checks the record before formatting it. A foreign tuple,
        None, a subclass that overrides __class__ as a property (the property is never run), the Boolean collision, a
        shortened and an overlong record are refused; a valid scope formats as before."""
        executed = []

        class Sub(ref.Scope):
            __slots__ = ()

            @property
            def __class__(self):
                executed.append(True)
                return ref.Scope
        forms = {'a foreign tuple': (((0,), (), None), 'a scope is an exact Scope of three fields'),
                 'None': (None, 'a scope is an exact Scope of three fields'),
                 'a subclass': (Sub((False,), (), None), 'a scope is an exact Scope of three fields'),
                 'the Boolean collision': (ref.Scope((False,), (), None), ref.EXACT_INT_REFUSAL),
                 'shortened': (tuple.__new__(ref.Scope, ((0,), ())), 'a scope is an exact Scope of three fields'),
                 'overlong': (tuple.__new__(ref.Scope, ((0,), (), None, 1)), 'a scope is an exact Scope of three fields')}
        for label, (record, message) in forms.items():
            with self.subTest(form=label):
                self.assertRefuses(ValueError, message, ref.Scope.__repr__, record)
        self.assertRefuses(ValueError, ref.EXACT_INT_REFUSAL, repr, ref.Scope((False,), (), None))
        self.assertEqual(executed, [])
        self.assertEqual(repr(ref.Scope((0,), (), None)), 'Scope(tokens=(0,), input_shape=(), mask=None)')
        self.assertEqual(repr(ref.SCOPES[ref.OPPONENT_MON]),
                         'Scope(tokens=(7, 8, 9, 10, 11, 12), input_shape=(6,), mask=(6, 12))')

    def test_declared_blocks_partition_into_projected_written_elsewhere_and_not_projectable_yet(self):
        """Every catalogue block is in exactly one of three sets, so a new block cannot be added without landing in
        one; the not-yet set is computed, never listed by hand. Spelled out here for both catalogues. An entry of
        WRITTEN_ELSEWHERE counts only for a closed block: V0's four open blocks are written by nothing."""
        others = ('rows.universe.v1', 'rows.unknown.v1', 'labels.appended.v1', 'property.v1', 'slot.v1',
                  'rows.charge.v1', 'bag.overflow.v1', 'bag.disabled_move.v1')
        self.assertEqual(tuple(ref.WRITTEN_ELSEWHERE), others)
        for declaration, unwritten in ((ref._CATALOGUE, ('labels.appended.v1', 'property.v1', 'slot.v1', 'rows.charge.v1')),
                                       (v6_catalogue.live_declaration(), ())):
            projected, pending = set(ref.projectable(declaration)), ref.not_projectable_yet(declaration)
            elsewhere = {b.v6_key for b in declaration.v6_blocks if b.v6_key in ref.WRITTEN_ELSEWHERE and not b.v6_is_open}
            self.assertEqual(pending, unwritten)
            self.assertFalse(projected & elsewhere or projected & set(pending) or elsewhere & set(pending))
            self.assertEqual(projected | elsewhere | set(pending), set(declaration.v6_keys))
        self.assertEqual(ref.not_projectable_yet(), ref.not_projectable_yet(ref._CATALOGUE))
        reopened = reopened_declaration()   # a reopened STATE block is not written either
        self.assertEqual(set(ref.not_projectable_yet(reopened)) & set(REOPENED), set(REOPENED))
        with mock.patch.object(ref, 'WRITTEN_ELSEWHERE', MappingProxyType({})):   # computed from the table, not listed
            self.assertEqual(ref.not_projectable_yet(v6_catalogue.live_declaration()), others)
        with mock.patch.object(ref, 'WRITTEN_ELSEWHERE', {'bag.overflow.v1': 'a test-only writer'}):
            self.assertRefuses(ValueError, 'WRITTEN_ELSEWHERE is an exact mapping proxy', ref.not_projectable_yet)
        with mock.patch.object(ref, 'PENDING_FACTS', dict(ref.PENDING_FACTS)):
            self.assertRefuses(ValueError, 'PENDING_FACTS is an exact mapping proxy', ref.refuse_pending, ref._CATALOGUE, {})
        for bad in ({'bag.disabled_move.v1': ()}, {'bag.disabled_move.v1': ('',)}, {'bag.disabled_move.v1': (1,)},
                    {'bag.disabled_move.v1': 'opponent_disabled_move'},   # a bare string, never read letter by letter
                    {'bag.disabled_move.v1': ['opponent_disabled_move']}):
            with mock.patch.object(ref, 'PENDING_FACTS', MappingProxyType(bad)):
                self.assertRefuses(ValueError, 'PENDING_FACTS maps block keys to a non-empty tuple of exact non-empty strings',
                                   ref.refuse_pending, ref._CATALOGUE, {})
        for bad in ({'bag.overflow.v1': ('a writer',)}, {'bag.overflow.v1': ''}, {'': 'a writer'}):
            with mock.patch.object(ref, 'WRITTEN_ELSEWHERE', MappingProxyType(bad)):
                self.assertRefuses(ValueError, 'WRITTEN_ELSEWHERE maps', ref.not_projectable_yet)

    def test_the_admission_condition_is_pinned_and_documented(self):
        self.assertEqual(ref.ADMISSION_CONDITION, 'no v6 declaration may be admitted for training or serving while '
                                                  'v6_state_projector.not_projectable_yet(declaration) is non-empty')
        doc = (REPO / 'docs/v6_contract.md').read_text()
        self.assertIn('`v6_state_projector.not_projectable_yet(declaration)` is non-empty', doc)
        self.assertIn('v6_state_projector.ADMISSION_CONDITION', doc)

    def test_divisors_must_be_whole_numbers_up_to_64(self):
        for divisor in (2.5, 0.5, 65.0, 1e6):
            for name, project in self.projectors()[:2]:
                self.assertRefuses(ValueError, 'projector divisors are whole numbers 1..64', project,
                                   with_blocks(state_hail_v1=dict(v6_divisors=(divisor,))), {}, batch=1)
        for divisor in (0.0, -1.0):   # refused by the contract itself
            self.assertRefuses(ValueError, 'divisors must be exact finite positive floats', with_blocks,
                               state_hail_v1=dict(v6_divisors=(divisor,)))
        for divisor in (1.0, 64.0):
            declaration = with_blocks(state_hail_v1=dict(v6_divisors=(divisor,)))
            blocks, _ = self.built(ref.project_declaration, declaration,
                                   {'opp_set_hail': np.array([1], np.int32)}, batch=1)
            self.assertEqual(blocks['state.hail.v1'][0, 22, 0], ref.quotient_table()[int(divisor), 1])

    def test_a_declaration_the_contract_refuses_is_refused(self):
        """The declaration's identity is the contract's: a declaration the contract refuses (here the catalogue over
        another v5 base) is refused by the contract's revalidation before any derivation is cached or read."""
        ref.projectable()   # the catalogue's derivation is cached
        other_base = ref._CATALOGUE.v6_base.replace(ref._CATALOGUE.v6_payload()['base']['contract_descriptor_sha256'],
                                                    'f' * 64)
        forged = v6.V6Declaration(ref._CATALOGUE.v6_blocks, other_base)
        for name, project in self.projectors()[:2]:
            self.assertRefuses(ValueError, 'declaration changed after construction', project, forged,
                               {'taunt_turns': VALUES['taunt_turns']}, np.ones((2, 12), bool), batch=2)

    def test_other_refusals(self):
        for name, project in self.projectors()[:2]:
            self.assertRefuses(ValueError, 'a V6Declaration is required', project, v6.V0_CATALOGUE, {}, batch=1)
            self.assertRefuses(ValueError, 'the fact names do not match the declared columns', project,
                               with_blocks(state_hail_v1=dict(v6_columns=('renamed',))), {}, batch=1)


class ExpectedMappingTests(RefusalAssertions, unittest.TestCase):
    """Every fact lands in the block, column, tokens and side EXPECTED says, with asymmetric values for every
    observer-relative pair, through the reference, the device eagerly and the device under jit."""

    def test_the_hand_values_are_asymmetric(self):
        for own, opponent in SIDE_PAIRS:
            self.assertTrue((VALUES[own] != VALUES[opponent]).all(), (own, opponent))
        for fact, (_, _, scope, _) in EXPECTED.items():
            if scope == 'mon':
                self.assertFalse((VALUES[fact][:, :6] == VALUES[fact][:, 6:]).all(), fact)
        self.assertEqual(set(VALUES), set(EXPECTED))

    def test_all_facts_together(self):
        declaration = filled_declaration()
        active = np.ones((2, 12), bool)
        want = expected_blocks(declaration, VALUES, active, 2)
        for name, project in self.projectors():
            self.assertSameBlocks(project(declaration, VALUES, active, batch=2), want, name)

    def test_each_fact_alone_writes_only_its_place(self):
        declaration = filled_declaration()
        active = np.zeros((2, 12), bool)
        active[0, 2] = active[0, 8] = active[1, 0] = active[1, 6] = True
        for fact, value in VALUES.items():
            want = expected_blocks(declaration, {fact: value}, active, 2)
            for name, project in self.projectors()[:2]:
                self.assertSameBlocks(project(declaration, {fact: value}, active, batch=2), want, (fact, name))

    def test_the_canonical_entry_point_matches(self):
        closed = {fact: value for fact, value in VALUES.items() if EXPECTED[fact][0] in CLOSED}
        active = np.ones((2, 12), bool)
        want = expected_blocks(ref._CATALOGUE, closed, active, 2)
        for name, project in self.canonical():
            self.assertSameBlocks(project(closed, active, batch=2), want, name)


class ReferenceSemanticsTests(RefusalAssertions, unittest.TestCase):
    def test_no_facts_is_all_zero(self):
        for declaration in (ref._CATALOGUE, filled_declaration()):
            for name, project in self.projectors():
                blocks, bad = project(declaration, {}, batch=3)
                self.assertEqual(sorted(blocks), sorted(ref.projectable(declaration)), name)
                for key in blocks:
                    self.assertEqual(np.asarray(blocks[key]).shape[:2], (3, 29))
                    self.assertFalse(np.asarray(blocks[key]).any(), (name, key))
                self.assertFalse(np.asarray(bad).any())

    def test_projection_reads_the_canonical_bytes_and_never_divides(self):
        sentinel = (np.frombuffer(ref._QUOTIENTS, '<f4') + np.float32(0.125)).astype('<f4').tobytes()
        with mock.patch.object(ref, '_QUOTIENTS', sentinel):
            table = np.frombuffer(sentinel, '<f4').reshape(65, 65)
            values = np.arange(6, dtype=np.int32)
            stock = np.zeros((4, 12), np.int32)
            stock[:, 7] = np.arange(4)
            active = np.zeros((4, 12), bool)
            active[:, 7] = True
            for name, project in self.canonical():
                blocks, _ = project({'self_reflect_turns': values}, batch=6)
                self.assertEqual(np.asarray(blocks['state.side_timers.v1'])[:, 0, 0].tobytes(),
                                 table[5, :6].tobytes(), name)
                blocks, _ = project({'stockpile_count': stock}, active, batch=4)
                self.assertEqual(np.asarray(blocks['state.stockpile.v1'])[:, 8, 0].tobytes(),
                                 table[3, :4].tobytes(), name)

    def test_writes_follow_the_derived_tokens(self):
        """A permuted token assignment (Pokemon tokens in reverse order; a test-only rebinding with the private cache
        cleared) is followed by both projectors: Pokemon fact index 0 lands on token 12."""
        mon = ref.SCOPES[ref.MON]
        permuted = MappingProxyType({**ref.SCOPES, ref.MON: ref.Scope(tuple(reversed(mon.tokens)), mon.input_shape,
                                                                       mon.mask)})
        with mock.patch.object(ref, 'SCOPES', permuted), mock.patch.dict(ref._PLANS, clear=True):
            value = np.zeros((1, 12), np.int32)
            value[0, 0] = 3
            active = np.zeros((1, 12), bool)
            active[0, 0] = True
            for name, project in self.canonical():
                blocks, bad = project({'stockpile_count': value}, active, batch=1)
                written = np.asarray(blocks['state.stockpile.v1'])[0, :, 0]
                self.assertEqual(np.flatnonzero(written).tolist(), [12], name)
                self.assertEqual(written[12], np.float32(1), name)

    def test_the_opponent_only_scope_reads_the_opponent_half_of_the_mask(self):
        """No catalogue block uses the opponent-only scope yet, so a test-local STATE block does: its fact [B, 6] is
        written to tokens 7-12 only where the OPPONENT half of the active mask is set, with own and opponent halves
        deliberately different. Reference, device and device under jit."""
        block = v6.v0_catalogue_block('state.stockpile.v1')._replace(
            v6_name='state.test_opponent_only', v6_tokens=(7, 8, 9, 10, 11, 12), v6_columns=('opponent_only_count',),
            v6_divisors=(5.0,))
        declaration = v6.V6Declaration((block,))
        facts = MappingProxyType({**ref.FACTS, 'state.test_opponent_only.v1':
                                  (('opponent_only_count', 'opponent_only_count', ref.OPPONENT_MON),)})
        value = np.array([[1, 2, 3, 4, 5, 2], [5, 4, 3, 2, 1, 0]], np.int32)   # within 0..5 where active
        value[1, 5] = 9   # out of range, but on an inactive opponent slot: never marks the row bad
        active = np.zeros((2, 12), bool)
        active[0, :6] = True                       # own half all active in row 0 ...
        active[0, 6:] = [True, False, True, False, False, True]
        active[1, :6] = [False, True, False, True, False, True]
        active[1, 6:] = [False, True, True, False, True, False]
        table = ref.quotient_table()
        want = np.zeros((2, 29), np.float32)
        for row in range(2):
            for slot in range(6):
                if active[row, 6 + slot]:
                    want[row, 7 + slot] = table[5, value[row, slot]]
        with mock.patch.object(ref, 'FACTS', facts), mock.patch.dict(ref._PLANS, clear=True):
            for name, project in self.projectors():
                with self.subTest(projector=name):
                    blocks, bad = project(declaration, {'opponent_only_count': value}, active, batch=2)
                    got = np.asarray(blocks['state.test_opponent_only.v1'])[:, :, 0]
                    self.assertEqual(got.tobytes(), want.tobytes())
                    self.assertEqual(np.asarray(bad).tolist(), [False, False])
                    self.assertTrue((got[:, :7] == 0).all() and (got[:, 13:] == 0).all())

    def test_bad_counts_mark_only_their_row(self):
        for poison, written in ((-1, 0.0), (-2 ** 31, 0.0), (6, 1.0), (2 ** 31 - 1, 1.0)):
            values = np.array([3, poison, 5], np.int32)
            for name, project in self.canonical():
                blocks, bad = project({'opp_mist_turns': values}, batch=3)
                self.assertEqual(np.asarray(bad).tolist(), [False, True, False], (name, poison))
                timers = np.asarray(blocks['state.side_timers.v1'])
                self.assertEqual(timers[1, 0, 7], np.float32(written), (name, poison))
                self.assertEqual(timers[0, 0, 7], ref.quotient_table()[5, 3])

    def test_mon_facts_count_only_active_tokens(self):
        value = np.zeros((1, 12), np.int32)
        value[0, 4] = -5     # inactive: neither written nor bad
        value[0, 3] = 1      # inactive and valid: not written
        value[0, 7] = 2
        active = np.zeros((1, 12), bool)
        active[0, 7] = True
        expected = np.zeros((1, 29, 1), np.float32)
        expected[0, 8, 0] = ref.quotient_table()[3, 2]
        for name, project in self.canonical():
            blocks, bad = project({'stockpile_count': value}, active, batch=1)
            self.assertFalse(np.asarray(bad).any(), name)
            self.assertEqual(np.asarray(blocks['state.stockpile.v1']).tobytes(), expected.tobytes(), name)
            active_too = active.copy()
            active_too[0, 4] = True
            self.assertTrue(np.asarray(project({'stockpile_count': value}, active_too, batch=1)[1])[0], name)

    def test_every_open_fact_is_refused(self):
        reopened = reopened_declaration()
        for fact in sorted(ref.open_facts(reopened)):
            value = VALUES[fact][:1]
            active = np.ones((1, 12), bool)
            for name, project in self.projectors():
                with self.subTest(fact=fact, projector=name):
                    self.assertRefuses(ValueError, ref.OPEN_REFUSAL, project, reopened, {fact: value}, active, batch=1)
            for name, project in self.canonical():   # control: the catalogue's filled block projects it
                project({fact: value}, active, batch=1)

    def test_a_fact_of_a_declared_block_the_projectors_do_not_write_is_refused(self):
        """The opponent's disabled move is written by another component: its fact is refused by every projector, under
        the catalogue and under any declaration containing the block, with the other message while no component writes
        it; under a declaration without the block the key is an unknown key and is ignored, as every unknown key is."""
        value = {'opponent_disabled_move': np.zeros((1, 6), np.int32)}
        small = v6.V6Declaration((v6.v0_catalogue_block('state.hail.v1'), v6.v0_catalogue_block('bag.disabled_move.v1')))
        for declaration in (ref._CATALOGUE, small):
            for name, project in self.projectors():
                with self.subTest(declaration=len(declaration.v6_blocks), projector=name):
                    self.assertRefuses(ValueError, ref.ELSEWHERE_REFUSAL + ': opponent_disabled_move', project,
                                       declaration, value, np.ones((1, 12), bool), batch=1)
        with mock.patch.object(ref, 'WRITTEN_ELSEWHERE', MappingProxyType({})):
            for name, project in self.canonical():
                self.assertRefuses(ValueError, 'declared but not projectable yet: opponent_disabled_move', project, value,
                                   np.ones((1, 12), bool), batch=1)
        without = v6.V6Declaration(tuple(b for b in v6.V0_CATALOGUE if b.v6_key != 'bag.disabled_move.v1'))
        for name, project in self.projectors():   # control: no such block, so an ignored unknown key
            project(without, value, np.ones((1, 12), bool), batch=1)

    def test_float_and_other_non_int32_inputs_are_refused(self):
        """Under jit, JAX converts the arguments first (int64 to int32 with x64 off, Python ints to int32); the
        projector refuses what it then sees, so those cases are checked eagerly only (see docs/v6_contract.md)."""
        eager_only = ('int64', 'list', 'int')
        for label, value in (('float32', np.ones(1, np.float32)), ('float64', np.ones(1, np.float64)),
                             ('int64', np.ones(1, np.int64)), ('bool', np.ones(1, bool)),
                             ('int16', np.ones(1, np.int16)), ('list', [1]), ('int', 1)):
            for name, project in self.canonical():
                if name == 'device-jit' and label in eager_only:
                    continue
                with self.subTest(value=label, projector=name):
                    self.assertRefuses(TypeError, ref.INTEGER_REFUSAL, project, {'self_reflect_turns': value},
                                       batch=1)
        for name, project in self.canonical():   # control
            self.built(project, {'self_reflect_turns': np.ones(1, np.int32)}, batch=1)

    def test_input_refusals(self):
        for name, project in self.canonical():
            with self.subTest(projector=name):
                self.assertRefuses(ValueError, 'state fact shape: self_reflect_turns', project,
                                   {'self_reflect_turns': np.zeros((2, 1), np.int32)}, batch=2)
                self.assertRefuses(ValueError, 'an active mask [B, 12] is required', project,
                                   {'stockpile_count': np.zeros((2, 12), np.int32)}, batch=2)
                self.assertRefuses(ValueError, 'active mask [B, 12] bool required', project,
                                   {'stockpile_count': np.zeros((2, 12), np.int32)}, np.ones((2, 12), np.int32),
                                   batch=2)
        for name, project in self.canonical()[:2]:   # jit traces with a concrete batch only
            for batch in (0, -1, True, 2.0):
                with self.subTest(projector=name, batch=batch):
                    self.assertRefuses(ValueError, 'a positive batch size is required', project, {}, batch=batch)

    def test_projected_blocks_are_v6_observation_data(self):
        import test_v6_contract as contract
        blocks, _ = ref.project({'self_reflect_turns': np.array([5], np.int32),
                                 'opp_set_hail': np.ones(1, np.int32)}, batch=1)
        base = contract.v5_observation()
        observation = v6.V6Observation(base, v6.V6Declaration(v6.V0_CATALOGUE),
                                       {key: value[0] for key, value in blocks.items()})
        self.assertEqual(observation.v6_present, CLOSED)
        self.assertFalse(observation.v6_all_zero)
        with self.assertRaises(ValueError):
            v6.v6_project_v5(observation)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceEqualityTests(RefusalAssertions, unittest.TestCase):
    """Reference and device, eager and under jit: bitwise equal floats and equal masks."""

    def compare(self, declaration, facts, active, batch, label):
        want = ref.project_declaration(declaration, facts, active, batch=batch)
        for name, project in self.projectors()[1:]:
            self.assertSameBlocks(project(declaration, facts, active, batch=batch), want, (label, name))

    def test_every_legal_count_and_the_bad_values(self):
        declaration = filled_declaration()
        compared = 0
        for fact in EXPECTED:
            _, _, d, tokens = place(fact, declaration)
            values = list(range(-3, d + 4)) + [2 ** 31 - 1, -2 ** 31]
            batch = len(values)
            if EXPECTED[fact][2] in ('field', 'tendency'):
                value = np.array(values, np.int32)
            else:
                value = np.tile(np.array(values, np.int32)[:, None], (1, len(tokens)))
            active = np.ones((batch, 12), bool)
            active[::3, 5] = False
            self.compare(declaration, {fact: value}, active, batch, fact)
            compared += 1
        self.assertEqual(compared, 19)

    def test_random_batches(self):
        rng = np.random.default_rng(20261213)
        declaration = filled_declaration()
        for trial in range(40):
            batch = int(rng.integers(1, 9))
            include = rng.random()
            facts = {fact: counts(rng, fact, declaration, batch, bad=0.15 if trial % 2 else 0.0)
                     for fact in EXPECTED if rng.random() < include}
            self.compare(declaration, facts, random_active(rng, batch), batch, trial)


class EmittedFactsTests(RefusalAssertions, unittest.TestCase):
    """The fact names are disjoint from every key today's device tracker readout actually emits (dynamic keys such as
    self_/opp_hazard_credit_pair and weather_reveal_0..5 included) and from every key the v4 device projector reads;
    passing those dictionaries to the projectors produces nothing."""

    @classmethod
    def setUpClass(cls):
        if not HAS_JAX:
            raise unittest.SkipTest('requires JAX')
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as hooks, engine_device_trackers as trackers
        from gpu_engine.state import empty_state
        b = 2
        state = empty_state(b)._replace(
            active=j.zeros((b, 2), j.int32), turn=j.zeros(b, j.int32),
            species=j.broadcast_to(j.array([[2, 1, 0, 0, 0, 0], [3, 1, 0, 0, 0, 0]], j.int32), (b, 2, 6)))
        carry = hooks.initialize(state)
        cls.emitted = {}
        for owner in (0, 1):
            view = trackers.readout(carry.trackers, j.full(b, owner, j.int32))
            for name, value in view._asdict().items():
                if isinstance(value, dict):
                    cls.emitted.setdefault(name, {}).update(value)

    def test_emitted_and_read_keys_are_disjoint_from_the_fact_names(self):
        from gpu_engine import engine_device_features as features
        names = {fact for facts in ref.FACTS.values() for _, fact, _ in facts}
        emitted = set().union(*(set(d) for d in self.emitted.values()))
        for key in ('self_hazard_credit_pair', 'opp_hazard_credit_pair', *(f'weather_reveal_{i}' for i in range(6))):
            self.assertIn(key, emitted)   # the dynamic keys are reached
        self.assertGreaterEqual(len(self.emitted), 4)
        read = set(features.MON_FIELDS) | set(features.FIELD_FIELDS) | set(features.STATS_FIELDS)
        read |= {f'weather_reveal_{i}' for i in range(6)}
        self.assertEqual(names & (emitted | read), set())

    def test_emitted_dictionaries_produce_nothing(self):
        declaration = filled_declaration()
        active = np.ones((2, 12), bool)
        for label, facts in self.emitted.items():
            for name, project in self.projectors()[:2]:
                blocks, bad = self.built(project, declaration, facts, active, batch=2)
                self.assertFalse(any(np.asarray(v).any() for v in blocks.values()), (label, name))
                self.assertFalse(np.asarray(bad).any(), (label, name))


class RecordedStateZeroTests(unittest.TestCase):
    """With no state facts, every block is zero and the recorded v5 observation is returned unchanged. The states are
    the contract test's recorded set (test_v6_contract.recorded_v5_states: five recorded golden states lifted to v5);
    HOOK: when the corpus fixture of PR #2093 is on main, add its loader there and this test covers it."""

    def test_zero_blocks_and_unchanged_v5_on_recorded_states(self):
        import test_v6_contract as contract
        source, states = contract.recorded_v5_states()
        self.assertGreaterEqual(len(states), 5, source)
        declaration = v6.V6Declaration(v6.V0_CATALOGUE)
        blocks, bad = ref.project({}, batch=len(states))
        self.assertFalse(bad.any())
        for row, (old, v5) in enumerate(states):
            data = {key: value[row] for key, value in blocks.items()}
            observation = v6.V6Observation(v5, declaration, data)
            self.assertEqual(observation.v6_present, CLOSED)
            self.assertTrue(observation.v6_all_zero)
            projected = v6.v6_project_v5(observation)
            self.assertIs(projected, v5)
            self.assertEqual(np.asarray(projected.model_inputs()['numeric_features'], np.float64)[:23].tobytes(),
                             np.asarray(old.numeric_features, np.float64).tobytes())


@unittest.skipUnless(HAS_SHOWDOWN, f'needs a built Showdown checkout under {ROOT}')
class SimulatorBoundTests(unittest.TestCase):
    """The over-divisor rule cannot fire on a legitimate state of a projectable block: each divisor is the most the
    pinned simulator allows. Screens: Gen 3 Reflect, Light Screen, Safeguard and Mist last 5 turns, so the largest
    remaining value (at the turn of setting, before the end-of-turn decrement) is 5; every extension in their duration
    callbacks hangs on an item or ability that Gen 3 does not have. (The screens proof, PR #2094, counted each countdown
    value against the simulator.) Stockpile stops at 3 layers. The hail fact is a 0/1 flag.

    The durations tool is an inspection aid; the known cases below are why a person must read the handlers."""

    @classmethod
    def setUpClass(cls):
        cls.durations = ref.simulator_durations(ROOT)
        print('pinned simulator, static durations and duration-related handlers (an inspection aid):')
        for name in ref.DURATION_IDS:
            entry = cls.durations[name]
            print(f'  {name}: static={entry["static_duration"]} handlers={entry["duration_handlers"]}')

    def handler(self, name, handler):
        entry = self.durations[name]
        self.assertIn(handler, entry['handlers'], (name, sorted(entry['handlers'])))
        return entry['handlers'][handler]

    def test_side_timers_never_exceed_five(self):
        from pokezero.gen3_universe import load_gen3_universe
        universe = load_gen3_universe(ROOT)
        self.assertEqual(set(descriptor(ref._CATALOGUE, 'state.side_timers.v1').v6_divisors), {5.0})
        for name in ('reflect', 'lightscreen', 'safeguard', 'mist'):
            entry = self.durations[name]
            self.assertEqual(entry['static_duration'], 5, name)
            for handler, source in entry['handlers'].items():
                if not handler.endswith('durationCallback'):
                    continue
                # Every extension the callback grants hangs on an item or ability that Gen 3 does not have.
                items = re.findall(r"hasItem\(\s*['\"]([a-z]+)['\"]", source)
                abilities = re.findall(r"hasAbility\(\s*['\"]([a-z]+)['\"]", source)
                self.assertTrue(items or abilities, (name, source))
                self.assertFalse(set(items) & set(universe.battle_items), (name, items))
                self.assertFalse(set(abilities) & set(universe.abilities), (name, abilities))
        self.assertGreater(self.durations['_lightclay']['gen'], 3)

    def test_stockpile_never_exceeds_three(self):
        self.assertEqual(descriptor(ref._CATALOGUE, 'state.stockpile.v1').v6_divisors, (3.0,))
        self.assertRegex(self.handler('stockpile', 'move.condition.onRestart'), r'layers\s*>=\s*3')

    def test_hail_flag_is_at_most_one(self):
        self.assertEqual(descriptor(ref._CATALOGUE, 'state.hail.v1').v6_divisors, (1.0,))
        for value, row_bad in ((0, False), (1, False), (2, True)):
            self.assertEqual(ref.project({'opp_set_hail': np.array([value], np.int32)}, batch=1)[1][0], row_bad)

    def test_the_duration_fills_match_the_pinned_handlers(self):
        """The three filled blocks, against the handlers at the pin (the executed scenarios are in the fill record)."""
        self.assertEqual(descriptor(ref._CATALOGUE, 'state.delayed.v1').v6_divisors, (3.0, 3.0))
        for name in ('doomdesire', 'futuresight'):
            self.assertRegex(self.handler(name, 'move.onTry'), r'duration:\s*3')   # lands on the third turn
        self.assertEqual(descriptor(ref._CATALOGUE, 'state.restrict.v1').v6_divisors, (2.0, 6.0, 1.0))
        self.assertEqual(self.durations['taunt']['static_duration'], 2)
        self.assertNotRegex(self.durations['taunt']['handlers'].get('move.condition.onStart', ''), r'duration\+\+')
        self.assertRegex(self.handler('disable', 'move.condition.durationCallback'), r'random\(\s*2\s*,\s*6\s*\)')
        self.assertRegex(self.handler('disable', 'move.condition.onStart'), r'duration\+\+')   # 5 + 1 = 6
        self.assertEqual(descriptor(ref._CATALOGUE, 'state.locked.v1').v6_divisors, (5.0, 5.0))
        uproar = ' '.join(self.durations['uproar']['handlers'].values())
        self.assertRegex(uproar, r'random\(\s*2\s*,\s*6\s*\)')   # at most 5 turns
        self.assertEqual(self.durations['bide']['static_duration'], 3)
        self.assertRegex(' '.join(self.durations['lockedmove']['handlers'].values()), r'random\(\s*2\s*,\s*4\s*\)')
        self.assertRegex(self.handler('rollout', 'move.basePowerCallback'), r'hitCount\s*<\s*5')
        self.assertRegex(' '.join(self.durations['furycutter']['handlers'].values()), r'multiplier\s*<\s*16')

    def test_disable_gains_its_extra_turn_when_the_target_has_already_moved(self):
        """The DIRECTION of Disable's extra turn, by a scenario pair at the checkout under test: the target has already
        moved (the Disable user is slower) against the target still to move (the user is faster). The initial duration
        sets must be {3..6} and {2..5}."""
        from pokezero.node_json import run_node_json
        script = r'''
const root = process.argv[1];
const {Battle, Teams} = require(root + '/dist/sim');
function mon(species, moves, spe) {
  return {name: species, species, ability: '', item: '', moves, nature: 'Serious', level: 100, gender: 'M',
          evs: {hp: 252, atk: 0, def: 252, spa: 0, spd: 252, spe}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}};
}
function initial(targetAlreadyMoved, seed) {
  // The target uses Splash on turn 1 so it has a last move; Disable is used on turn 2.
  const target = mon('Snorlax', ['Splash', 'Rest'], targetAlreadyMoved ? 252 : 0);
  const user = mon('Slowbro', ['Disable', 'Splash'], targetAlreadyMoved ? 0 : 252);
  const b = new Battle({formatid: 'gen3customgame', seed});
  b.setPlayer('p1', {name: 'P1', team: Teams.pack([target])});
  b.setPlayer('p2', {name: 'P2', team: Teams.pack([user])});
  b.choose('p1', 'move 1'); b.choose('p2', 'move 2');
  b.choose('p1', 'move 1'); b.choose('p2', 'move 1');
  const d = b.sides[0].active[0].volatiles.disable;
  return d ? d.duration + 1 : null;   // one residual has run since it started
}
const out = {already_moved: [], still_to_move: []};
for (let s = 1; s <= 120; s++) {
  const seed = [s, s + 17, s + 31, s + 73];
  const a = initial(true, seed); if (a !== null) out.already_moved.push(a);
  const f = initial(false, seed); if (f !== null) out.still_to_move.push(f);
}
console.log(JSON.stringify(out));
'''
        out = run_node_json(script, str(ROOT), what='Disable initial durations by turn order')
        self.assertGreater(len(out['already_moved']), 40)
        self.assertGreater(len(out['still_to_move']), 40)
        self.assertEqual(sorted(set(out['already_moved'])), [3, 4, 5, 6])
        self.assertEqual(sorted(set(out['still_to_move'])), [2, 3, 4, 5])
        self.assertEqual(descriptor(ref._CATALOGUE, 'state.restrict.v1').v6_divisors[1], 6.0)

    def test_the_known_cases_are_in_handlers_not_static_durations(self):
        """The reviewer's five cases: a static duration alone would misread each."""
        self.assertRegex(self.handler('doomdesire', 'move.onTry'), r'duration:\s*3')
        self.assertRegex(self.handler('futuresight', 'move.onTry'), r'futuremove')
        self.assertRegex(self.handler('futuresight', 'move.onTry'), r'duration:\s*3')   # its own assignment
        self.assertRegex(self.handler('rollout', 'move.basePowerCallback'), r'duration\s*=\s*2')
        locked = ' '.join(self.durations['lockedmove']['handlers'].values())
        self.assertRegex(locked, r'trueDuration')
        self.assertRegex(self.handler('disable', 'move.condition.durationCallback'), r'random\(\s*2\s*,\s*6\s*\)')
        self.assertRegex(self.handler('disable', 'move.condition.onStart'), r'duration\+\+')   # a conditional extra turn

    def test_the_tool_lists_every_id_and_what_it_does_not_cover(self):
        self.assertEqual(set(self.durations) - {'_lightclay', '_not_covered'}, set(ref.DURATION_IDS))
        for name in ('reflect', 'lightscreen', 'safeguard', 'disable', 'uproar'):   # duration callbacks are listed
            self.assertTrue(any(h.endswith('durationCallback') for h in self.durations[name]['duration_handlers']), name)
        self.assertIn('not printed', self.durations['_not_covered'])
        for name in ref.DURATION_IDS:
            entry = self.durations[name]
            self.assertTrue(set(entry['duration_handlers']) <= set(entry['handlers']), name)
        self.assertEqual(ref.main(['--bad']), 2)


class SourceTests(unittest.TestCase):
    def test_only_v6_modules_name_the_projectors(self):
        hits = []
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.name == 'v6_state_projector.py' and path.parent.name == 'pokezero':
                    continue
                if re.search(r'v6_state_projector', path.read_text(errors='replace')):
                    hits.append(str(path.relative_to(REPO)))
        self.assertEqual(hits, ['src/pokezero/v6_admission.py', 'gpu_engine/v6_observation.py',
                                'gpu_engine/v6_state_projector.py'])

    def test_imports_are_minimal(self):
        def imported(path):
            names = set()
            for node in ast.walk(ast.parse((REPO / path).read_text())):
                if isinstance(node, ast.Import):
                    names.update(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    names.add(('.' * node.level) + (node.module or ''))
            return names
        self.assertEqual(imported('src/pokezero/v6_state_projector.py'),
                         {'__future__', 'json', 'sys', 'types', 'typing', 'numpy', '.', '.node_json'})
        self.assertEqual(imported('gpu_engine/v6_state_projector.py'),
                         {'__future__', 'jax.numpy', 'pokezero'})

    def test_the_device_projector_never_divides(self):
        source = (REPO / 'gpu_engine/v6_state_projector.py').read_text()
        code = '\n'.join(line for line in source.splitlines() if not line.lstrip().startswith(('#', '"', "'")))
        self.assertNotIn(' / ', code)
        self.assertNotIn('normalized', code)


if __name__ == '__main__':
    unittest.main()
