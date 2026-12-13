"""The v6 STATE projector (pokezero.v6_state_projector, gpu_engine.v6_state_projector): one sealed projection
specification built from a declaration, a reference projector and a device projector that accept only that
specification. Nothing reads them; every block stays DECLARED_ONLY.

Three of the six STATE blocks are closed and projectable today (hail, side timers, stockpile). The other three await
their divisors; the mechanism is tested on them through a test-local declaration with FILLED copies of their descriptors,
whose divisors below are placeholders chosen for the test, not durations.

Oracles: the contract's own descriptors (columns, tokens, divisors), the expected writes spelled out here per scope, an
exact Fraction oracle for every quotient, the fact dictionaries today's device tracker readout actually emits, the
recorded golden states used by the contract's test, and the pinned simulator's own data read through Node.
"""
import ast
import copy
import dataclasses
import importlib.util
import pickle
import re
import unittest
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from unittest import mock

import numpy as np

from pokezero import v6_contract as v6
from pokezero import v6_state_projector as ref
from _showdown_root import showdown_root

HAS_JAX = importlib.util.find_spec('jax') is not None
ROOT = showdown_root()
HAS_SHOWDOWN = (ROOT / 'dist' / 'sim' / 'index.js').exists()
REPO = Path(__file__).resolve().parent.parent
CLOSED = ('state.hail.v1', 'state.side_timers.v1', 'state.stockpile.v1')
OPEN = ('state.delayed.v1', 'state.restrict.v1', 'state.locked.v1')
# Placeholder divisors for the test-local filled copies (NOT durations; the real values await the simulator pin).
PLACEHOLDER_DIVISORS = {'state.delayed.v1': (2.0, 2.0), 'state.restrict.v1': (4.0, 6.0, 1.0),
                        'state.locked.v1': (3.0, 5.0)}
EXPECTED_SCOPES = {'state.hail.v1': ('tendency',), 'state.side_timers.v1': ('field',) * 8,
                   'state.delayed.v1': ('field', 'field'), 'state.restrict.v1': ('mon', 'mon', 'move'),
                   'state.locked.v1': ('mon', 'mon'), 'state.stockpile.v1': ('mon',)}
TOKENS = {'field': (0,), 'tendency': (22,), 'mon': tuple(range(1, 13)), 'move': (13, 14, 15, 16)}


def with_blocks(**changes):
    """The V0 catalogue with some blocks replaced: ``changes`` maps an underscored key to field changes."""
    blocks = []
    for block in v6.V0_CATALOGUE:
        change = changes.get(block.v6_key.replace('.', '_'))
        blocks.append(dataclasses.replace(block, **change) if change else block)
    return v6.V6Declaration(tuple(blocks))


def filled_declaration():
    return with_blocks(**{key.replace('.', '_'): dict(v6_divisors=divisors, v6_open=())
                          for key, divisors in PLACEHOLDER_DIVISORS.items()})


def filled_spec():
    return ref.projection_spec(filled_declaration())


def column_of(spec, fact):
    for block in spec.blocks:
        for column in block.columns:
            if column.fact == fact:
                return block, column
    raise KeyError(fact)


def counts(rng, column, batch, *, bad=0.0):
    size = ref.fact_shape(column, batch)
    value = rng.integers(0, column.divisor + 1, size)
    poison = rng.random(size) < bad
    wrong = np.array([-1, -7, column.divisor + 1, column.divisor + 9, 2 ** 31 - 1, -2 ** 31])
    return np.where(poison, wrong[rng.integers(0, len(wrong), size)], value).astype(np.int32)


def random_facts(rng, spec, batch, *, include=0.7, bad=0.1):
    return {column.fact: counts(rng, column, batch, bad=bad)
            for block in spec.blocks if not block.open for column in block.columns if rng.random() < include}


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
        with self.assertRaises(Exception) as caught:
            call(*args, **kwargs)
        self.assertIsInstance(caught.exception, error, repr(caught.exception))
        self.assertIn(message, str(caught.exception))

    def projectors(self):
        """(name, project) for the reference and, with JAX, the device projector eager and under jit."""
        out = [('reference', ref.project)]
        if HAS_JAX:
            import jax
            out.append(('device', device().project))

            def jitted(spec, facts, active=None, *, batch):
                return jax.jit(lambda f, a: device().project(spec, f, a, batch=batch))(facts, active)
            out.append(('device-jit', jitted))
        return out


class QuotientTableTests(unittest.TestCase):
    def test_every_entry_is_the_nearest_float32_and_no_tie_occurs(self):
        table = ref.QUOTIENT_TABLE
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
        self.assertEqual(table[5, 5], np.float32(1))
        self.assertEqual(table[3, 1].view(np.uint32), np.float32(1 / 3).view(np.uint32))

    def test_the_table_is_read_only(self):
        with self.assertRaises(ValueError):
            ref.QUOTIENT_TABLE[5, 1] = 0.5
        with self.assertRaises(ValueError):
            ref.QUOTIENT_TABLE.setflags(write=True)


class SpecificationTests(RefusalAssertions, unittest.TestCase):
    def test_catalogue_spec_projects_the_three_closed_blocks(self):
        spec = self.built(ref.projection_spec)
        self.assertEqual(tuple(block.key for block in spec.blocks), ref.STATE_BLOCKS)
        self.assertEqual(spec.projectable, CLOSED)
        self.assertEqual(spec.open_facts, frozenset(fact for key in OPEN for _, fact, _ in ref.FACTS[key]))
        self.assertEqual(set(ref.STATE_BLOCKS), {b.v6_key for b in v6.V0_CATALOGUE if b.v6_kind == 'STATE'})
        for key in OPEN:
            self.assertTrue(v6.v0_catalogue_block(key).v6_is_open, key)

    def test_spec_blocks_are_the_contract_descriptors(self):
        spec = self.built(filled_spec)
        self.assertEqual(spec.projectable, ref.STATE_BLOCKS)
        for block in spec.blocks:
            descriptor = filled_declaration().v6_blocks[[b.v6_key for b in filled_declaration().v6_blocks]
                                                         .index(block.key)]
            self.assertEqual(block.width, len(descriptor.v6_columns))
            self.assertEqual(tuple(c.divisor for c in block.columns), tuple(int(d) for d in descriptor.v6_divisors))
            self.assertTrue(all(type(c.divisor) is int for c in block.columns))
            self.assertEqual(tuple(c.index for c in block.columns), tuple(range(block.width)))
            self.assertEqual(tuple(column for column, _, _ in ref.FACTS[block.key]), descriptor.v6_columns)
            self.assertEqual(tuple(c.scope for c in block.columns), EXPECTED_SCOPES[block.key])
            self.assertEqual(tuple(c.tokens for c in block.columns), tuple(TOKENS[c.scope] for c in block.columns))
            self.assertEqual(tuple(sorted({t for c in block.columns for t in c.tokens})), descriptor.v6_tokens)

    def test_fact_names_are_unique(self):
        names = [fact for facts in ref.FACTS.values() for _, fact, _ in facts]
        self.assertEqual(len(names), len(set(names)))

    def test_token_drift_is_refused(self):
        mon = tuple(range(1, 13))
        for key, tokens in (('state_stockpile_v1', (1,)),                     # partial overlap
                            ('state_stockpile_v1', mon[:-1]),                 # a missing token
                            ('state_stockpile_v1', (0,) + mon),               # an extra token
                            ('state_side_timers_v1', (0, 22)),                # an extra token
                            ('state_restrict_v1', mon),                       # the move tokens missing
                            ('state_hail_v1', (0,))):                         # a different token
            self.assertRefuses(ValueError, 'the fact scopes write tokens', ref.projection_spec,
                               with_blocks(**{key: dict(v6_tokens=tokens)}))
        self.built(ref.projection_spec, with_blocks(state_stockpile_v1=dict(v6_tokens=mon)))   # control

    def test_divisors_must_be_whole_numbers_up_to_64(self):
        for divisor in (2.5, 0.5, 65.0, 1e6):
            self.assertRefuses(ValueError, 'projector divisors are whole numbers 1..64', ref.projection_spec,
                               with_blocks(state_hail_v1=dict(v6_divisors=(divisor,))))
        for divisor in (0.0, -1.0):   # refused by the contract itself
            self.assertRefuses(ValueError, 'divisors must be exact finite positive floats', with_blocks,
                               state_hail_v1=dict(v6_divisors=(divisor,)))
        for divisor in (1.0, 64.0):
            spec = self.built(ref.projection_spec, with_blocks(state_hail_v1=dict(v6_divisors=(divisor,))))
            self.assertEqual(column_of(spec, 'opp_set_hail')[1].divisor, int(divisor))

    def test_other_refusals_at_construction(self):
        self.assertRefuses(ValueError, 'a V6Declaration is required', ref.projection_spec, v6.V0_CATALOGUE)
        self.assertRefuses(ValueError, 'the fact names do not match the declared columns', ref.projection_spec,
                           with_blocks(state_hail_v1=dict(v6_columns=('renamed',))))
        self.assertRefuses(ValueError, ref.SPEC_REFUSAL, ref.ProjectionSpec, v6.V6Declaration(v6.V0_CATALOGUE), ())

    def test_a_spec_is_immutable_and_cannot_be_copied(self):
        spec = ref.projection_spec()
        with self.assertRaises(AttributeError):
            spec.blocks = ()
        with self.assertRaises(AttributeError):
            del spec.blocks
        with self.assertRaises(AttributeError):
            spec._replace
        for clone in (copy.copy, copy.deepcopy, pickle.dumps):
            self.assertRefuses(TypeError, 'rebuilt from its declaration', clone, spec)

    def test_a_forged_or_altered_spec_is_refused_by_both_projectors(self):
        good = ref.projection_spec()
        forged = object.__new__(ref.ProjectionSpec)   # every field copied except the seal
        for name in ('declaration', 'blocks', 'quotient_table'):
            object.__setattr__(forged, name, getattr(good, name))
        object.__setattr__(forged, '_seal', object())
        empty = object.__new__(ref.ProjectionSpec)
        hail_block, hail = column_of(good, 'opp_set_hail')
        altered_blocks = tuple(block._replace(columns=(hail._replace(divisor=2),)) if block is hail_block else block
                               for block in good.blocks)
        moved_blocks = tuple(block._replace(columns=(hail._replace(tokens=(0,)),)) if block is hail_block else block
                             for block in good.blocks)
        opened = tuple(block._replace(open=False) for block in good.blocks)
        cases = [('forged', forged), ('empty', empty), ('not a spec', object()), ('the declaration', good.declaration)]
        for label, blocks in (('divisor', altered_blocks), ('tokens', moved_blocks), ('open flag', opened),
                              ('no blocks', ())):
            spec = ref.projection_spec()
            object.__setattr__(spec, 'blocks', blocks)
            cases.append((label, spec))
        table = ref.projection_spec()
        object.__setattr__(table, 'quotient_table', np.zeros((65, 65), np.float32))
        cases.append(('table', table))
        swapped = ref.projection_spec()
        object.__setattr__(swapped, 'declaration', filled_declaration())
        cases.append(('declaration swapped', swapped))
        for label, spec in cases:
            for name, project in self.projectors():
                with self.subTest(case=label, projector=name):
                    self.assertRefuses(ValueError, ref.SPEC_REFUSAL, project, spec, {}, batch=1)
        for name, project in self.projectors():   # control
            self.built(project, good, {'opp_set_hail': np.ones(1, np.int32)}, batch=1)


class ReferenceSemanticsTests(RefusalAssertions, unittest.TestCase):
    def test_no_facts_is_all_zero(self):
        for spec in (ref.projection_spec(), filled_spec()):
            for name, project in self.projectors():
                blocks, bad = project(spec, {}, batch=3)
                self.assertEqual(sorted(blocks), sorted(spec.projectable), name)   # jit returns sorted keys
                for block in spec.blocks:
                    if block.open:
                        continue
                    self.assertEqual(np.asarray(blocks[block.key]).shape, (3, 29, block.width))
                    self.assertEqual(np.asarray(blocks[block.key]).dtype, np.float32)
                    self.assertFalse(np.asarray(blocks[block.key]).any(), (name, block.key))
                self.assertFalse(np.asarray(bad).any())

    def test_each_fact_writes_only_its_column_and_tokens(self):
        spec = filled_spec()
        active = np.zeros((2, 12), bool)
        active[0, 2] = active[0, 8] = True
        active[1, 0] = active[1, 6] = True
        for block in spec.blocks:
            for column in block.columns:
                value = np.full(ref.fact_shape(column, 2), column.divisor, np.int32)
                blocks, bad = ref.project(spec, {column.fact: value}, active, batch=2)
                self.assertFalse(bad.any(), column.fact)
                expected = np.zeros((2, 29, block.width), np.float32)
                if column.scope == 'mon':
                    expected[:, 1:13, column.index] = np.where(active, 1.0, 0.0)
                else:
                    for token in TOKENS[column.scope]:
                        expected[:, token, column.index] = 1.0
                self.assertEqual(blocks[block.key].tobytes(), expected.tobytes(), column.fact)
                for other in spec.blocks:
                    if other.key != block.key:
                        self.assertFalse(blocks[other.key].any(), (column.fact, other.key))

    def test_values_come_from_the_quotient_table(self):
        spec = ref.projection_spec()
        values = np.arange(6, dtype=np.int32)
        blocks, bad = ref.project(spec, {'self_reflect_turns': values}, batch=6)
        self.assertEqual(blocks['state.side_timers.v1'][:, 0, 0].tobytes(), ref.QUOTIENT_TABLE[5, :6].tobytes())
        self.assertFalse(bad.any())

    def test_projection_reads_the_table_and_never_divides(self):
        sentinel = np.frombuffer((ref.QUOTIENT_TABLE + np.float32(0.125)).tobytes(), np.float32).reshape(65, 65)
        with mock.patch.object(ref, 'QUOTIENT_TABLE', sentinel):
            spec = ref.projection_spec()
            values = np.arange(6, dtype=np.int32)
            stock = np.zeros((4, 12), np.int32)
            stock[:, 7] = np.arange(4)
            active = np.zeros((4, 12), bool)
            active[:, 7] = True
            for name, project in self.projectors():
                blocks, _ = project(spec, {'self_reflect_turns': values}, batch=6)
                self.assertEqual(np.asarray(blocks['state.side_timers.v1'])[:, 0, 0].tobytes(),
                                 sentinel[5, :6].tobytes(), name)
                blocks, _ = project(spec, {'stockpile_count': stock}, active, batch=4)
                self.assertEqual(np.asarray(blocks['state.stockpile.v1'])[:, 8, 0].tobytes(),
                                 sentinel[3, :4].tobytes(), name)

    def test_writes_follow_the_carried_tokens(self):
        """A permuted token assignment (Pokemon tokens in reverse order) is carried by the spec, and both projectors
        write where it says: Pokemon fact index 0 lands on token 12."""
        permuted = MappingProxyType({**ref.SCOPE_TOKENS, ref.MON: tuple(reversed(ref.SCOPE_TOKENS[ref.MON]))})
        with mock.patch.object(ref, 'SCOPE_TOKENS', permuted):
            spec = ref.projection_spec()
            self.assertEqual(column_of(spec, 'stockpile_count')[1].tokens, tuple(range(12, 0, -1)))
            value = np.zeros((1, 12), np.int32)
            value[0, 0] = 3
            active = np.zeros((1, 12), bool)
            active[0, 0] = True
            for name, project in self.projectors():
                blocks, bad = project(spec, {'stockpile_count': value}, active, batch=1)
                written = np.asarray(blocks['state.stockpile.v1'])[0, :, 0]
                self.assertEqual(np.flatnonzero(written).tolist(), [12], name)
                self.assertEqual(written[12], np.float32(1), name)

    def test_bad_counts_mark_only_their_row(self):
        spec = ref.projection_spec()
        for poison, written in ((-1, 0.0), (-2 ** 31, 0.0), (6, 1.0), (2 ** 31 - 1, 1.0)):
            values = np.array([3, poison, 5], np.int32)
            for name, project in self.projectors():
                blocks, bad = project(spec, {'opp_mist_turns': values}, batch=3)
                self.assertEqual(np.asarray(bad).tolist(), [False, True, False], (name, poison))
                timers = np.asarray(blocks['state.side_timers.v1'])
                self.assertEqual(timers[1, 0, 7], np.float32(written), (name, poison))
                self.assertEqual(timers[0, 0, 7], ref.QUOTIENT_TABLE[5, 3])

    def test_mon_facts_count_only_active_tokens(self):
        spec = ref.projection_spec()
        value = np.zeros((1, 12), np.int32)
        value[0, 4] = -5     # inactive: neither written nor bad
        value[0, 3] = 1      # inactive and valid: not written
        value[0, 7] = 2
        active = np.zeros((1, 12), bool)
        active[0, 7] = True
        expected = np.zeros((1, 29, 1), np.float32)
        expected[0, 8, 0] = ref.QUOTIENT_TABLE[3, 2]
        for name, project in self.projectors():
            blocks, bad = project(spec, {'stockpile_count': value}, active, batch=1)
            self.assertFalse(np.asarray(bad).any(), name)
            self.assertEqual(np.asarray(blocks['state.stockpile.v1']).tobytes(), expected.tobytes(), name)
            active_too = active.copy()
            active_too[0, 4] = True
            self.assertTrue(np.asarray(project(spec, {'stockpile_count': value}, active_too, batch=1)[1])[0], name)

    def test_every_open_fact_is_refused(self):
        spec = ref.projection_spec()
        self.assertEqual(len(spec.open_facts), 7)
        for fact in sorted(spec.open_facts):
            block, column = next((b, c) for b in spec.blocks for c in b.columns if c.fact == fact)
            value = np.zeros(ref.fact_shape(column, 1), np.int32)
            active = np.ones((1, 12), bool)
            for name, project in self.projectors():
                with self.subTest(fact=fact, projector=name):
                    self.assertRefuses(ValueError, ref.OPEN_REFUSAL, project, spec, {fact: value}, active, batch=1)
            self.built(ref.project, filled_spec(), {fact: value}, active, batch=1)   # control: filled, accepted

    def test_float_and_other_non_int32_inputs_are_refused(self):
        """Under jit, JAX converts the arguments first (int64 to int32 with x64 off, Python ints to int32); the
        projector refuses what it then sees, so those two cases are checked eagerly only."""
        spec = ref.projection_spec()
        eager_only = ('int64', 'list', 'int')
        for label, value in (('float32', np.ones(1, np.float32)), ('float64', np.ones(1, np.float64)),
                             ('int64', np.ones(1, np.int64)), ('bool', np.ones(1, bool)),
                             ('int16', np.ones(1, np.int16)), ('list', [1]), ('int', 1)):
            for name, project in self.projectors():
                if name == 'device-jit' and label in eager_only:
                    continue
                with self.subTest(value=label, projector=name):
                    self.assertRefuses(TypeError, ref.INTEGER_REFUSAL, project, spec, {'self_reflect_turns': value},
                                       batch=1)
        for name, project in self.projectors():   # control
            self.built(project, spec, {'self_reflect_turns': np.ones(1, np.int32)}, batch=1)

    def test_input_refusals(self):
        spec = ref.projection_spec()
        for name, project in self.projectors():
            with self.subTest(projector=name):
                self.assertRefuses(ValueError, 'state fact shape: self_reflect_turns', project, spec,
                                   {'self_reflect_turns': np.zeros((2, 1), np.int32)}, batch=2)
                self.assertRefuses(ValueError, 'an active mask [B, 12] is required', project, spec,
                                   {'stockpile_count': np.zeros((2, 12), np.int32)}, batch=2)
                self.assertRefuses(ValueError, 'active mask [B, 12] bool required', project, spec,
                                   {'stockpile_count': np.zeros((2, 12), np.int32)}, np.ones((2, 12), np.int32),
                                   batch=2)
        for name, project in self.projectors()[:2]:   # jit traces with a concrete batch only
            for batch in (0, -1, True, 2.0):
                with self.subTest(projector=name, batch=batch):
                    self.assertRefuses(ValueError, 'a positive batch size is required', project, spec, {}, batch=batch)

    def test_projected_blocks_are_v6_observation_data(self):
        import test_v6_contract as contract
        spec = ref.projection_spec()
        blocks, _ = ref.project(spec, {'self_reflect_turns': np.array([5], np.int32),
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

    def compare(self, spec, facts, active, batch, label):
        want, want_bad = ref.project(spec, facts, active, batch=batch)
        for name, project in self.projectors()[1:]:
            got, bad = project(spec, facts, active, batch=batch)
            self.assertEqual(sorted(got), sorted(want), (label, name))   # jit returns the dict with sorted keys
            for key in want:
                self.assertEqual(np.asarray(got[key]).dtype, np.float32)
                self.assertEqual(np.asarray(got[key]).tobytes(), want[key].tobytes(), (label, name, key))
            self.assertEqual(np.asarray(bad).tolist(), want_bad.tolist(), (label, name))

    def test_every_legal_count_and_the_bad_values(self):
        spec = filled_spec()
        compared = 0
        for block in spec.blocks:
            for column in block.columns:
                values = list(range(-3, column.divisor + 4)) + [2 ** 31 - 1, -2 ** 31]
                batch = len(values)
                if column.scope in ('field', 'tendency'):
                    value = np.array(values, np.int32)
                else:
                    value = np.tile(np.array(values, np.int32)[:, None], (1, len(column.tokens)))
                active = np.ones((batch, 12), bool)
                active[::3, 5] = False
                self.compare(spec, {column.fact: value}, active, batch, column.fact)
                compared += 1
        self.assertEqual(compared, 17)

    def test_random_batches(self):
        rng = np.random.default_rng(20261213)
        spec = filled_spec()
        for trial in range(40):
            batch = int(rng.integers(1, 9))
            facts = random_facts(rng, spec, batch, include=rng.random(), bad=0.15 if trial % 2 else 0.0)
            self.compare(spec, facts, random_active(rng, batch), batch, trial)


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
        spec = filled_spec()
        active = np.ones((2, 12), bool)
        for label, facts in self.emitted.items():
            for name, project in self.projectors()[:2]:
                blocks, bad = self.built(project, spec, facts, active, batch=2)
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
        blocks, bad = ref.project(ref.projection_spec(declaration), {}, batch=len(states))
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
        spec = ref.projection_spec()
        self.assertEqual({c.divisor for c in column_of(spec, 'self_reflect_turns')[0].columns}, {5})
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
        self.assertEqual(column_of(ref.projection_spec(), 'stockpile_count')[1].divisor, 3)
        self.assertRegex(self.handler('stockpile', 'move.condition.onRestart'), r'layers\s*>=\s*3')

    def test_hail_flag_is_at_most_one(self):
        spec = ref.projection_spec()
        self.assertEqual(column_of(spec, 'opp_set_hail')[1].divisor, 1)
        for value, row_bad in ((0, False), (1, False), (2, True)):
            self.assertEqual(ref.project(spec, {'opp_set_hail': np.array([value], np.int32)}, batch=1)[1][0], row_bad)

    def test_the_known_cases_are_in_handlers_not_static_durations(self):
        """The reviewer's five cases: a static duration alone would misread each."""
        self.assertRegex(self.handler('doomdesire', 'move.onTry'), r'duration:\s*3')
        self.assertRegex(self.handler('futuresight', 'move.onTry'), r'futuremove')
        self.assertRegex(self.handler('rollout', 'move.basePowerCallback'), r'duration\s*=\s*2')
        locked = ' '.join(self.durations['lockedmove']['handlers'].values())
        self.assertRegex(locked, r'trueDuration')
        disable = ' '.join(self.durations['disable']['handlers'].values())
        self.assertRegex(disable, r'random\(\s*2\s*,\s*6\s*\)')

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
    def test_only_the_device_projector_imports_the_reference(self):
        hits = []
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.name == 'v6_state_projector.py' and path.parent.name == 'pokezero':
                    continue
                if re.search(r'v6_state_projector', path.read_text(errors='replace')):
                    hits.append(str(path.relative_to(REPO)))
        self.assertEqual(hits, ['gpu_engine/v6_state_projector.py'])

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
