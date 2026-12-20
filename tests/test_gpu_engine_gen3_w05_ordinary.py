"""Gen 3 batch W05: the dedicated ordinary-law test group for the saved multihit bank (ordinary_law.MULTIHIT_BANK).

What each class proves (one method per numbered requirement or named negative):
- BankIdentityTests (requirement 1): all forty saved multihit cells are rows of ordinary_law.BANK and SPACE and cells of
  the capsule identity, seat-major and column-minor, each with its frozen column bound, dormant columns 7-8 included.
- OutputReconstructionTests (requirements 2 and 3): the real _jax_output and _native_output rebuild a pending and a closed
  successor (a complete future_state-shaped successor, and a native wire written by the test-side FAKE module of
  tests/test_gpu_engine_future_state.py), never a hand-built Output; a pending output carries Copy(multihit.s.c) for all
  forty cells and a closed one Constant(0); compare_plan runs end to end over those real reconstructions.
- OutputNegativeTests (requirement 4): missing row, swapped seat, dormant-cell mutation, same-observation-class raw
  mutation, representative-constant substitution and malformed bounds.
- RegisteredPlannerRefusalTests (requirement 5, runs JAX): the real registered planner (chance_consumers.plan_for_state,
  reached through ordinary_law.plan_for_state) declares a reachable multi-hit member's columns, and the ordinary law
  refuses the whole slot as ORDINARY_NATIVE_MULTIHIT_CONSUMER on either seat; an inactive root keeps the six-field native
  request. The revision-dependent native requirements reader and the ordinary source gate are isolated (stubbed). No
  native successor is executed here and no native successor equality is claimed.
- MissingInputBoundaryTests (requirement 6): at each reachable malformed-input boundary a missing W05 input gives a named
  refusal or a whole-slot UNKNOWN, never an escaping KeyError.
- ExecutedSuccessorTests (requirement 2 on executed successors, revision-aware): when the engine revision differs from
  the native oracle's, the named revision refusal (REFUSE_NATIVE_ORACLE_REVISION) at the direct
  ordinary_law._native_requirements boundary, before the native crate, needing JAX only; when they match (and with the
  isolated conditioned native bindings and current pins), both engines' actual successors of a suspending and of a
  closing turn carry the raw bank or zero. No native successor equality is claimed under the revision split.

Importing gpu_engine.ordinary_law imports JAX (chance_consumers -> mechanics), as for
tests/test_gpu_engine_gen3_w03b_ordinary.py; only RegisteredPlannerRefusalTests and ExecutedSuccessorTests execute JAX.
Literals (the multihit column bounds, the six native step fields, the row positions) are restated here as reviewed
values, never read from the code under test.
"""
import contextlib
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import importlib.util
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HAS_JAX = bool(importlib.util.find_spec('jax'))
NATIVE = all(importlib.util.find_spec(name) for name in ('jax', 'poke_engine', 'pokezero_search'))
if NATIVE:
    import pokezero_search
    NATIVE = hasattr(pokezero_search, 'conditioned_step')

# rust/pokezero-search/src/conditioned_step.rs:21, restated (as in tests/test_gpu_engine_gen3_w03b_ordinary.py).
RUST_STEP_CHANCE = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie')
# The frozen multihit column bounds: 8 | 16 x 8 | 100 x 3 | 60 x 4 | 4 x 4 (columns 7-8 dormant).
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
CELLS = tuple((seat, column) for seat in range(2) for column in range(20))
DORMANT = (7, 8)
MULTIHIT_NAMES = tuple(f'multihit.{seat}.{column}' for seat, column in CELLS)
# Fixed row positions: NATIVE_BANK is 30 rows (2 x 12 residual_draws + 3 fields x 2), EFFECT_BANK 22 (10 effect, 2
# shed_skin, 2 random_power, 8 residual_ties), so the forty multihit rows are BANK[52:92]. CAPSULE is the 13 native
# capsule fields, then five JAX-only saved blocks, multihit_draws last (17).
FIRST_MULTIHIT_ROW = 52
BANK_ROWS = 92
CAPSULE_LENGTH = 18
# A nonzero bank whose two seats differ in every column: seat 0 holds bound - 2, seat 1 bound - 3 (dormant cells too).
CHOSEN = (tuple(bound - 2 for bound in MULTIHIT_BOUNDS), tuple(bound - 3 for bound in MULTIHIT_BOUNDS))
ZERO = ((0,) * 20, (0,) * 20)
SOURCE = ('authored source certificate',)
ADDRESS = (('turn', 0), ('keys', (1, 2)), ('next_keys', (3, 4)))
MULTIHIT_REFUSAL = 'ORDINARY_NATIVE_MULTIHIT_CONSUMER'
# pokezero.search_world.ORACLE_CODE, restated: the native oracle's named refusal of an engine at another revision.
REVISION_REFUSAL = 'REFUSE_NATIVE_ORACLE_REVISION'
NUMERIC = 'NUMERIC_OUTPUT_DOES_NOT_MATCH_COPY_CONSTANT_PROOF: '


def _frozen(bank):
    return tuple(tuple(row) for row in bank)


def _chosen(bank):
    """The coordinate values of a [2][20] bank, by coordinate name."""
    return {f'multihit.{seat}.{column}': bank[seat][column] for seat, column in CELLS}


def _other_seat(name):
    field, seat, column = name.split('.')
    return f'{field}.{1 - int(seat)}.{column}'


def _read(capsule, name):
    """Test-side reading of one bank row name (field.index[.index]) in a capsule dictionary."""
    field, *indices = name.split('.')
    value = capsule[field]
    for index in indices:
        value = value[int(index)]
    return value


def _plan(active=None):
    """A complete plan: each named coordinate active with one less_than read at its value (two cells: below it, and from
    it to the bound, whose representative is the value), every other coordinate inactive."""
    from gpu_engine.finite_law import Axis, COORDINATES, Observation, Plan
    active = active or {}
    return Plan(tuple(Axis(name, (Observation('less_than', active[name]),), ('authored W05 hit-loop reader',))
                      if name in active else Axis(name, (), inactive_reason='authored inactive consumer')
                      for name, _ in COORDINATES))


def _cell(plan, values):
    """The plan's one execution cell whose representatives are `values` (every other coordinate: its only cell, 0)."""
    from gpu_engine import carry_law as algebra
    from gpu_engine.finite_law import COORDINATES, Case
    rows, domains, mass = [], [], Fraction(1)
    for (name, _), cells in zip(COORDINATES, plan.cells(), strict=True):
        want = values.get(name, 0)
        cell = next(c for c in cells if c.representative == want)
        rows.append((name, want))
        domains.append((name, cell.members))
        mass *= cell.mass
    return algebra.ExecutionCell(Case(tuple(rows), mass), tuple(domains), algebra._partition_identity(plan))


class _Root:
    """A complete future_state-shaped closed root (tests/test_gpu_engine_future_state.fixture) with its construction
    certificate through the FAKE native module, and the successors and native branches derived from it. A pending
    successor is a direct Baton Pass suspension (seat 0 forced and passing); a closed one is an ordinary completed turn.
    Both are at turn 1 with keys (3, 4), the address ADDRESS binds."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import future_state as mapping
        from test_gpu_engine_future_state import FAKE, fixture
        data, meta = fixture()
        data.update(pending_residual=False, forced_switch=[False, False], baton_pass=[False, False])
        native = mapping.native_input_from_jax(data, None, meta, module=FAKE)
        if not isinstance(native, mapping.NativeInput):
            raise AssertionError(repr(native))
        cls.root, cls.meta, cls.native, cls.fake, cls.mapping = data, meta, native, FAKE, mapping

    def successor(self, pending, bank):
        data = deepcopy(self.root)
        data.update(turn=1, keys=[3, 4], multihit_draws=[list(row) for row in bank])
        if pending:
            data.update(pending_residual=True, forced_switch=[True, False], baton_pass=[True, False])
        return data

    def jax_output(self, successor):
        from gpu_engine import ordinary_law as law
        return law._jax_output(successor, None, self.meta, self.native.certificate)

    def branch(self, successor):
        """The native report branch for this successor: its physical state written as a native wire by the FAKE module
        from the same coupled-output mapping, its native capsule (the thirteen wire fields only) and its native bank
        rows (copies on a suspension, constants otherwise)."""
        from gpu_engine import conditioned_future, ordinary_law as law
        data = self.mapping._sample(successor, None)
        expected, gaps, _, _, _ = self.mapping._prepare(data, self.meta, self.native.certificate,
                                                        boundary='coupled-output')
        if gaps:
            raise AssertionError(repr(gaps))
        raw = self.mapping._construct_native(expected, self.fake).to_string()
        capsule = {name: deepcopy(successor[name]) for name in conditioned_future.CAPSULE_FIELDS}
        capsule.update(version=1, schema='pokezero.suspended-turn')
        pending = successor['pending_residual'] is True
        bank = []
        for name, coordinate, _ in law.NATIVE_BANK:
            value = _read(capsule, name)
            bank.append({'value': value, 'copy': coordinate} if pending else {'value': value, 'constant': value})
        return {'percentage': 100, 'state': raw, 'capsule': capsule, 'bank': bank, 'instructions': []}

    def native_output(self, successor, values):
        from gpu_engine import ordinary_law as law
        return law._native_output(self.branch(successor), self.native.certificate, values)

    def compare(self, successor, branch, law_plan, *, executor=None):
        """compare_plan, unchanged, over the real reconstructions: the JAX executor returns the bound plan's own
        canonical_successor (_jax_output) of `successor`, the native module returns `branch`. Isolated: the source gate,
        the native oracle revision reader and the native module import."""
        import json
        from gpu_engine import ordinary_law as law
        requests = []

        def step(raw_native, text):
            requests.append(json.loads(text))
            return json.dumps({'version': 1, 'schema': 'pokezero.ordinary-step-result', 'branches': [branch]})

        class Executor:
            def __init__(self, state, actions, table, bound, *, batch_size):
                self.bound = bound

            def __call__(self, cases):
                return tuple(self.bound.canonical_successor(successor, None) for _ in cases)
        jax_plan = SimpleNamespace(native_input=self.native, native_actions=SimpleNamespace(raw_actions=(0, 0)),
                                   metadata=self.meta, table_certificate=())
        plan = law.OrdinaryPlan(law_plan, jax_plan, ADDRESS, SOURCE)
        with mock.patch.object(law, '_source_certificate', return_value=SOURCE), \
                mock.patch.object(law, 'JaxCaseExecutor', executor or Executor), \
                mock.patch.object(law, 'require_native_oracle_revision'), \
                mock.patch.object(law, 'import_module', return_value=SimpleNamespace(conditioned_step=step)):
            result = law.compare_plan(plan, None, (0, 0), None, cap=1, batch_size=1, max_nodes=100000)
        return result, requests


# ------------------------------------------------------------------------------------------------- requirement 1
class BankIdentityTests(unittest.TestCase):
    def test_all_forty_rows_are_in_bank_and_space_in_seat_column_order_with_frozen_bounds(self):
        from gpu_engine import conditioned_future, finite_law, ordinary_law as law
        expected = tuple((f'multihit_draws.{seat}.{column}', f'multihit.{seat}.{column}', MULTIHIT_BOUNDS[column])
                         for seat, column in CELLS)
        self.assertEqual(len(expected), 40)
        self.assertEqual((len(law.NATIVE_BANK), len(law.EFFECT_BANK), len(law.MULTIHIT_BANK)), (30, 22, 40))
        self.assertEqual(law.MULTIHIT_BANK, expected)
        self.assertEqual(law.BANK, law.NATIVE_BANK + law.EFFECT_BANK + law.MULTIHIT_BANK)
        self.assertEqual(len(law.BANK), BANK_ROWS)
        self.assertEqual(law.BANK[FIRST_MULTIHIT_ROW:], expected)
        self.assertEqual(law.SPACE.bounds[FIRST_MULTIHIT_ROW:], tuple((name, bound) for name, _, bound in expected))
        self.assertEqual(len(law.SPACE.bounds), BANK_ROWS)
        # Each row copies the registered coordinate of the same seat and column, whose finite-law bound is the row's.
        self.assertEqual(tuple(finite_law.COORDINATES[-40:]), tuple((coordinate, bound) for _, coordinate, bound in expected))
        self.assertEqual(tuple(coordinate for _, coordinate, _ in law.MULTIHIT_BANK), finite_law.MULTIHIT_COORDINATES)
        bounds = dict(finite_law.COORDINATES)
        for name, coordinate, bound in law.MULTIHIT_BANK:
            with self.subTest(row=name):
                self.assertEqual(bounds[coordinate], bound)
        # The dormant columns 7-8 of both seats are ordinary rows at their fixed positions, bound 16.
        for seat in range(2):
            for column in DORMANT:
                with self.subTest(seat=seat, dormant=column):
                    index = FIRST_MULTIHIT_ROW + 20 * seat + column
                    self.assertEqual(law.BANK[index], (f'multihit_draws.{seat}.{column}', f'multihit.{seat}.{column}', 16))
                    self.assertEqual(law.SPACE.bounds[index], (f'multihit_draws.{seat}.{column}', 16))
        self.assertEqual((finite_law.MULTIHIT_BOUNDS, conditioned_future.MULTIHIT_BOUNDS), (MULTIHIT_BOUNDS,) * 2)
        # The rows are JAX-only: none is on the native wire, and the earlier banks hold none.
        self.assertFalse(any('multihit' in name or 'multihit' in coordinate for name, coordinate, _ in law.NATIVE_BANK))
        self.assertFalse(any('multihit' in name or 'multihit' in coordinate for name, coordinate, _ in law.EFFECT_BANK))
        self.assertEqual(law.NATIVE_STEP_CHANCE, RUST_STEP_CHANCE)
        self.assertEqual(law.JAX_ONLY_CHANCE[-1], 'multihit')

    def test_capsule_identity_carries_every_cell_by_seat_and_column_including_dormant(self):
        from gpu_engine import conditioned_future, ordinary_law as law
        from test_gpu_engine_gen3_w03b_ordinary import _capsule
        self.assertEqual(len(law.CAPSULE), CAPSULE_LENGTH)
        self.assertEqual(law.CAPSULE[:13], conditioned_future.CAPSULE_FIELDS)
        self.assertEqual(law.CAPSULE[17:], ('multihit_draws',))
        self.assertIn('multihit_draws', law.BANK_FIELDS)
        self.assertNotIn('multihit_draws', conditioned_future.CAPSULE_FIELDS)
        # One cell at a time set to 1 (every bound is at least 4): exactly the row of that seat and column reads it.
        for seat, column in CELLS:
            with self.subTest(seat=seat, column=column):
                bank = [[0] * 20, [0] * 20]
                bank[seat][column] = 1
                capsule = law._capsule(_capsule(True, multihit_draws=bank))
                self.assertEqual(tuple(name for name, _ in capsule), law.CAPSULE)
                self.assertEqual(dict(capsule)['multihit_draws'], _frozen(bank))
                read = {name: law._bank_value(dict(capsule), name) for name, _, _ in law.MULTIHIT_BANK}
                self.assertEqual(read, {f'multihit_draws.{s}.{c}': int((s, c) == (seat, column)) for s, c in CELLS})
        # The whole nonzero bank (dormant cells included) is kept exactly, and seat order is part of the identity.
        kept = law._capsule(_capsule(True, multihit_draws=[list(row) for row in CHOSEN]))
        self.assertEqual(dict(kept)['multihit_draws'], CHOSEN)
        swapped = law._capsule(_capsule(True, multihit_draws=[list(CHOSEN[1]), list(CHOSEN[0])]))
        self.assertNotEqual(kept, swapped)

    def test_every_cell_bound_is_enforced_including_dormant_columns(self):
        from gpu_engine import ordinary_law as law
        from test_gpu_engine_gen3_w03b_ordinary import _capsule
        for seat, column in CELLS:
            bound = MULTIHIT_BOUNDS[column]
            for value, accepted in ((bound - 1, True), (bound, False), (-1, False)):
                with self.subTest(seat=seat, column=column, value=value):
                    bank = [[0] * 20, [0] * 20]
                    bank[seat][column] = value
                    if accepted:
                        self.assertEqual(dict(law._capsule(_capsule(True, multihit_draws=bank)))['multihit_draws'],
                                         _frozen(bank))
                    else:
                        code = f'ORDINARY_CAPSULE_BANK: multihit_draws.{seat}.{column}'
                        with self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                            law._capsule(_capsule(True, multihit_draws=bank))


# --------------------------------------------------------------------------------------- requirements 2 and 3
class OutputReconstructionTests(_Root, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.plan = _plan(_chosen(CHOSEN))
        cls.cell = _cell(cls.plan, _chosen(CHOSEN))

    def outputs(self, pending, bank):
        successor = self.successor(pending, bank)
        return self.jax_output(successor), self.native_output(successor, dict(self.cell.case.values))

    def test_pending_successor_is_rebuilt_by_both_real_reconstructions(self):
        from gpu_engine import ordinary_law as law
        reference, native = self.outputs(True, CHOSEN)
        for output in (reference, native):
            self.assertIsInstance(output, law.Output)
            capsule = dict(output.capsule)
            self.assertIs(capsule['pending_residual'], True)
            self.assertEqual(capsule['multihit_draws'], CHOSEN)
            self.assertEqual(tuple(name for name, _ in output.capsule), law.CAPSULE)
            self.assertEqual(tuple(name for name, _ in output.expressions), tuple(name for name, _, _ in law.BANK))
        self.assertEqual(reference.capsule, native.capsule)
        self.assertEqual(reference.expressions, native.expressions)
        self.assertEqual(reference.physical, native.physical)
        term = reference.term(self.plan, self.cell)
        self.assertEqual(term, native.term(self.plan, self.cell))
        # Each saved cell is a copy of its own coordinate's cell domain (from the representative to the bound).
        names = [name for name, _ in law.SPACE.bounds]
        for seat, column in CELLS:
            with self.subTest(seat=seat, column=column):
                entry = term.pattern[names.index(f'multihit_draws.{seat}.{column}')]
                self.assertEqual((entry[0], entry[2]), (1, tuple(range(CHOSEN[seat][column], MULTIHIT_BOUNDS[column]))))

    def test_closed_successor_is_rebuilt_by_both_real_reconstructions(self):
        from gpu_engine import ordinary_law as law
        # The case values carry the nonzero chosen bank; a completed turn still saves none of it.
        reference, native = self.outputs(False, ZERO)
        for output in (reference, native):
            capsule = dict(output.capsule)
            self.assertIs(capsule['pending_residual'], False)
            self.assertEqual(capsule['multihit_draws'], ZERO)
            self.assertEqual(tuple(name for name, _ in output.expressions), tuple(name for name, _, _ in law.BANK))
        self.assertEqual(reference.capsule, native.capsule)
        self.assertEqual(reference.expressions, native.expressions)
        self.assertEqual(reference.physical, native.physical)
        term = reference.term(self.plan, self.cell)
        self.assertEqual(term, native.term(self.plan, self.cell))
        names = [name for name, _ in law.SPACE.bounds]
        for seat, column in CELLS:
            self.assertEqual(term.pattern[names.index(f'multihit_draws.{seat}.{column}')], (0, 0))

    def test_suspension_copies_each_cell_and_completion_saves_constant_zero(self):
        from gpu_engine import carry_law as algebra
        for pending, bank in ((True, CHOSEN), (False, ZERO)):
            reference, native = self.outputs(pending, bank)
            for engine, output in (('jax', reference), ('native', native)):
                rows = dict(output.expressions)
                multihit = [name for name, _ in output.expressions if name.startswith('multihit_draws.')]
                self.assertEqual(multihit, [f'multihit_draws.{seat}.{column}' for seat, column in CELLS])
                for seat, column in CELLS:
                    with self.subTest(pending=pending, engine=engine, seat=seat, column=column):
                        want = algebra.Copy(f'multihit.{seat}.{column}') if pending else algebra.Constant(0)
                        self.assertEqual(rows[f'multihit_draws.{seat}.{column}'], want)

    def test_compare_plan_over_the_real_reconstructions_agrees_pending_and_closed(self):
        for pending in (True, False):
            with self.subTest(pending=pending):
                successor = self.successor(pending, ZERO)
                result, requests = self.compare(successor, self.branch(successor), _plan())
                self.assertEqual(result['status'], 'AGREE', result)
                self.assertEqual((result['execution_cells'], result['comparison']['half_l1']), (1, 0))
                self.assertEqual(len(requests), 1)
                self.assertEqual(tuple(requests[0]['chance']), RUST_STEP_CHANCE)
                self.assertNotIn('multihit', requests[0]['chance'])


# ------------------------------------------------------------------------------------------------- requirement 4
class OutputNegativeTests(_Root, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.plan = _plan(_chosen(CHOSEN))
        cls.cell = _cell(cls.plan, _chosen(CHOSEN))
        cls.values = dict(cls.cell.case.values)

    def assertNumeric(self, output, row):
        with self.assertRaisesRegex(ValueError, '^' + re.escape(NUMERIC + row) + '$'):
            output.term(self.plan, self.cell)

    def test_missing_row_is_refused(self):
        from gpu_engine import ordinary_law as law
        reference = self.jax_output(self.successor(True, CHOSEN))
        reference.term(self.plan, self.cell)                                # control
        for dropped in ('multihit_draws.0.7', 'multihit_draws.1.19'):
            short = tuple(row for row in reference.expressions if row[0] != dropped)
            self.assertEqual(len(short), len(reference.expressions) - 1)
            with self.subTest(dropped=dropped):
                if dropped == 'multihit_draws.1.19':
                    # The last row: every name before it matches, the ordered bank is one row longer.
                    with self.assertRaises(ValueError):
                        replace(reference, expressions=short).term(self.plan, self.cell)
                else:
                    with self.assertRaisesRegex(ValueError, '^INCOMPLETE_ORDERED_BANK_OUTPUT$'):
                        replace(reference, expressions=short).term(self.plan, self.cell)
        # The capsule without the saved copy.
        capsule = {**dict(reference.capsule), 'version': 1, 'schema': 'pokezero.suspended-turn'}
        law._capsule(capsule)                                               # control
        del capsule['multihit_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(capsule)

    def test_swapped_seat_is_detected(self):
        from gpu_engine import carry_law as algebra
        swapped = (CHOSEN[1], CHOSEN[0])
        crossed_values = {name: self.values[_other_seat(name)] if name.startswith('multihit.') else value
                          for name, value in self.values.items()}
        self.assertNumeric(self.jax_output(self.successor(True, swapped)), 'multihit_draws.0.0')
        self.assertNumeric(self.native_output(self.successor(True, swapped), crossed_values), 'multihit_draws.0.0')
        # The expressions copying the other seat's coordinates.
        reference = self.jax_output(self.successor(True, CHOSEN))
        crossed = tuple((name, algebra.Copy(_other_seat(expression.coordinate)))
                        if name.startswith('multihit_draws.') else (name, expression)
                        for name, expression in reference.expressions)
        self.assertNumeric(replace(reference, expressions=crossed), 'multihit_draws.0.0')
        reference.term(self.plan, self.cell)                                # control

    def test_dormant_cell_mutation_is_detected(self):
        from gpu_engine.fidelity_panel import WholeSlotUnknown
        for seat in range(2):
            for column in DORMANT:
                with self.subTest(seat=seat, dormant=column):
                    bank = [list(row) for row in CHOSEN]
                    bank[seat][column] = 0                                  # outside the representative's cell
                    row = f'multihit_draws.{seat}.{column}'
                    self.assertNumeric(self.jax_output(self.successor(True, bank)), row)
                    mutated = dict(self.values, **{f'multihit.{seat}.{column}': 0})
                    self.assertNumeric(self.native_output(self.successor(True, CHOSEN), mutated), row)
        # A completed turn never saves a draw: a nonzero dormant cell on a closed successor refuses the whole output.
        bank = [[0] * 20, [0] * 20]
        bank[1][8] = 3
        with self.assertRaises(WholeSlotUnknown) as caught:
            self.jax_output(self.successor(False, bank))
        self.assertEqual(caught.exception.category, 'UNSUPPORTED_POSITIVE_JAX_OUTPUT')
        self.assertEqual([gap['code'] for gap in caught.exception.detail['gaps']], ['MULTIHIT_DRAWS_UNREPRESENTED'])

    def test_same_observation_class_raw_mutation_is_detected(self):
        domains = dict(self.cell.domains)
        for seat, column in ((0, 0), (0, 7), (0, 11), (1, 8), (1, 19)):
            with self.subTest(seat=seat, column=column):
                raw = MULTIHIT_BOUNDS[column] - 1
                name = f'multihit.{seat}.{column}'
                # The same declared cell as the representative, a different raw value.
                self.assertIn(raw, domains[name])
                self.assertNotEqual(raw, CHOSEN[seat][column])
                bank = [list(row) for row in CHOSEN]
                bank[seat][column] = raw
                row = f'multihit_draws.{seat}.{column}'
                self.assertNumeric(self.jax_output(self.successor(True, bank)), row)
                self.assertNumeric(self.native_output(self.successor(True, CHOSEN), dict(self.values, **{name: raw})), row)

    def test_representative_constant_substitution_changes_the_law(self):
        from gpu_engine import carry_law as algebra, ordinary_law as law
        coordinate, row = 'multihit.0.11', 'multihit_draws.0.11'
        plan = _plan({coordinate: 98})
        cells = tuple(algebra.execution_cells(plan, cap=2))
        self.assertEqual([len(dict(cell.domains)[coordinate]) for cell in cells], [98, 2])

        def law_of(kind):
            terms = []
            for cell in cells:
                values = dict(cell.case.values)
                bank = [[0] * 20, [0] * 20]
                bank[0][11] = values[coordinate]
                successor = self.successor(True, bank)
                output = self.native_output(successor, values) if kind == 'native' else self.jax_output(successor)
                if kind == 'constant':
                    # The per-cell numeric check passes (the capsule holds the representative), yet the law differs.
                    output = replace(output, expressions=tuple(
                        (name, algebra.Constant(values[coordinate])) if name == row else (name, expression)
                        for name, expression in output.expressions))
                terms.append(output.term(plan, cell))
            return algebra.OutputLaw(law.SPACE, tuple(terms))

        def half_l1(left, right):
            return algebra.compare(left, right, mass_tolerance=Fraction(), max_nodes=10 ** 6).half_l1
        reference = law_of('copy')
        self.assertEqual(half_l1(reference, law_of('copy')), 0)
        self.assertEqual(half_l1(reference, law_of('native')), 0)
        self.assertGreater(half_l1(reference, law_of('constant')), 0)

    def test_malformed_bounds_are_refused(self):
        from gpu_engine import carry_law as algebra, ordinary_law as law
        from gpu_engine.fidelity_panel import WholeSlotUnknown
        for seat, column, value in ((0, 7, 16), (1, 8, 16), (1, 19, 4), (0, 0, 8), (0, 11, -1), (1, 12, 60)):
            with self.subTest(seat=seat, column=column, value=value):
                code = f'ORDINARY_CAPSULE_BANK: multihit_draws.{seat}.{column}'
                bank = [list(row) for row in CHOSEN]
                bank[seat][column] = value
                with self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                    self.jax_output(self.successor(True, bank))
                with self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                    self.native_output(self.successor(True, CHOSEN), dict(self.values, **{f'multihit.{seat}.{column}': value}))
        bank = [list(row) for row in CHOSEN]
        bank[1][7] = True
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_TYPE_OR_SHAPE: multihit_draws$'):
            self.jax_output(self.successor(True, bank))
        with self.assertRaises(WholeSlotUnknown) as caught:
            self.jax_output(self.successor(True, [list(CHOSEN[0][:19]), list(CHOSEN[1][:19])]))
        self.assertEqual([gap['code'] for gap in caught.exception.detail['gaps']], ['INVALID_FIELD_SHAPE'])
        # A narrowed output-space bound for a dormant row: the copied cell domain no longer fits it.
        narrowed = algebra.OutputSpace(tuple((name, 8) if name == 'multihit_draws.0.7' else (name, bound)
                                             for name, bound in law.SPACE.bounds))
        reference = self.jax_output(self.successor(True, CHOSEN))
        with mock.patch.object(law, 'SPACE', narrowed), \
                self.assertRaisesRegex(ValueError, '^INVALID_POSITIVE_COPY_DOMAIN: multihit_draws\\.0\\.7$'):
            reference.term(self.plan, self.cell)
        reference.term(self.plan, self.cell)                                # control


# ------------------------------------------------------------------------------------------------- requirement 5
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RegisteredPlannerRefusalTests(unittest.TestCase):
    """The chance-consumer fixture (tests/test_gpu_engine_chance_consumers.py) with the multi-hit rows exactly as
    tests/test_gpu_engine_gen3_w05.py PlannerTests builds them, batched as a one-lane root and bound to a FAKE native
    input. Isolated: ordinary_law._source_certificate (pins and the native build fingerprint) and the revision-dependent
    ordinary_law._native_requirements reader; the planner's own source gate only where stated."""
    EXTRA = ('armthrust', 'doublekick', 'bonemerang', 'triplekick', 'twineedle', 'pinmissile')
    POWER = {'armthrust': (15, 100), 'doublekick': (30, 100), 'bonemerang': (50, 90), 'triplekick': (10, 90),
             'twineedle': (25, 100), 'pinmissile': (14, 85)}
    CONTACT_ROWS = ('armthrust', 'cometpunch', 'doubleslap', 'furyattack', 'furyswipes', 'triplekick', 'doublekick')
    BIG = 10 ** 18

    def root(self, side0, side1='splash'):
        from collections import namedtuple
        import numpy as np
        from gpu_engine import damage_moves, future_state as mapping, multihit
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        data, meta = fixture()
        names = meta['vocabulary']['moves']
        for name in self.EXTRA:
            if name not in names:
                names.append(name)
        data['moves'][0][0][0] = names.index(side0)
        data['moves'][1][0][0] = names.index(side1)
        t = table(meta)
        for name, (power, accuracy) in self.POWER.items():
            t['power'][names.index(name)] = power
            t['accuracy'][names.index(name)] = accuracy
        for name in self.CONTACT_ROWS:
            if name in names:
                t['secondary']['contact'][names.index(name)] = True
        t['damage_moves'] = {'hits': [damage_moves.hit_row(name) for name in names]}
        rows = [None if name == '_none' else {'flags': {'contact': 1} if name in self.CONTACT_ROWS else {}}
                for name in names]
        real = multihit.from_metadata({'vocabulary': {'moves': names}, 'moves': rows})
        t['multihit'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
        Root = namedtuple('Root', tuple(data))
        state = Root(**{name: np.asarray([value], dtype=np.uint32 if name in ('keys', 'volatile') else None)
                        for name, value in data.items()})
        native = mapping.native_input_from_jax(state, 0, meta, module=FAKE)
        self.assertIsInstance(native, mapping.NativeInput, native)
        return state, t, meta, native

    @contextlib.contextmanager
    def isolated(self, *, gate=True, requirements=()):
        from gpu_engine import chance_consumers, ordinary_law as law
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(law, '_source_certificate', return_value=SOURCE))
            stack.enter_context(mock.patch.object(law, '_native_requirements', return_value=list(requirements)))
            if gate:
                # The planner's source and domain pins (held until the pin step) stubbed as admitted.
                stack.enter_context(mock.patch.object(chance_consumers, 'SOURCE_PINS', {}))
                stack.enter_context(mock.patch.object(chance_consumers, '_domain_certificate',
                                                      return_value=(None, 'authored domain identity')))
            yield

    def test_a_registered_member_reaches_the_ordinary_multihit_refusal_on_either_seat(self):
        from gpu_engine import chance_consumers, future_state as mapping, ordinary_law as law
        for side0, side1, seat, columns in (('armthrust', 'splash', 0, tuple(range(7))), ('tackle', 'twineedle', 1, (11,))):
            with self.subTest(seat=seat, member=side0 if seat == 0 else side1):
                state, t, meta, native = self.root(side0, side1)
                with self.isolated():
                    consumer = chance_consumers.plan_for_state(state, 0, (0, 0), t, meta, cap=self.BIG,
                                                               native_input=native, exact_move_slots=True)
                    refused = law.plan_for_state(state, (0, 0), t, meta, cap=self.BIG, native_input=native)
                    unknown = law.compare_slot(state, (0, 0), t, meta, cap=self.BIG, batch_size=1, max_nodes=100000,
                                               native_input=native)
                # The registered planner plans the root and declares exactly the member's reachable columns.
                self.assertIsInstance(consumer, chance_consumers.ConsumerPlan, consumer)
                declared = tuple(f'multihit.{seat}.{column}' for column in columns)
                self.assertEqual(tuple(axis.coordinate for axis in consumer.law.axes
                                       if axis.coordinate.startswith('multihit.') and axis.observations), declared)
                # The ordinary law refuses the whole slot by name (planning defence), naming those columns.
                self.assertIsInstance(refused, mapping.Refused, refused)
                self.assertEqual([(gap.field, gap.code) for gap in refused.gaps], [('ordinary_plan', MULTIHIT_REFUSAL)])
                self.assertTrue(refused.gaps[0].detail.startswith(
                    'The JAX source domain declares ' + ','.join(declared) + ' ('), refused.gaps[0].detail)
                self.assertEqual(refused.raw_actions, (0, 0))
                self.assertEqual((unknown['status'], unknown['category'], unknown['identified_mass'],
                                  unknown['unknown_mass']), ('UNKNOWN', 'INPUT_OR_PLAN_REFUSED', '0', '1'))
                self.assertEqual([gap['code'] for gap in unknown['detail']['gaps']], [MULTIHIT_REFUSAL])

    def test_an_inactive_root_keeps_the_six_field_native_request(self):
        from gpu_engine import carry_law as algebra, future_state as mapping, ordinary_law as law
        from gpu_engine.finite_law import Axis, Observation, Plan, chance_fields
        # Tackle against Splash, with every multi-hit row in the table: no reachable member.
        state, t, meta, native = self.root('tackle', 'splash')
        with self.isolated():
            plan = law.plan_for_state(state, (0, 0), t, meta, cap=self.BIG, native_input=native)
        self.assertIsInstance(plan, law.OrdinaryPlan, plan)
        axes = [axis for axis in plan.law.axes if axis.coordinate.startswith('multihit.')]
        self.assertEqual(tuple(axis.coordinate for axis in axes), MULTIHIT_NAMES)
        self.assertFalse(any(axis.observations for axis in axes))
        self.assertTrue(all(axis.inactive_reason for axis in axes))
        self.assertEqual(law._multihit_consumers(plan.law), ())
        cell = next(algebra.execution_cells(plan.law, cap=plan.law.cardinality))
        fields = chance_fields(dict(cell.case.values))
        self.assertEqual(fields['multihit'], [[0] * 20, [0] * 20])        # the JAX executor still receives the stream
        request = law._native_request(plan, fields)
        self.assertEqual(set(request), {'version', 'schema', 'actions', 'chance', 'address'})
        self.assertEqual((request['version'], request['schema']), (1, 'pokezero.ordinary-step'))
        self.assertEqual(tuple(request['chance']), RUST_STEP_CHANCE)
        self.assertNotIn('multihit', request['chance'])
        self.assertEqual(request['actions'], (0, 0))
        self.assertEqual(request['address'], dict(plan.address))
        # Request-construction defence: the same bound plan with a dormant column declared active refuses by name.
        active = replace(plan, law=Plan(tuple(
            Axis(axis.coordinate, (Observation('less_than', 1),), ('authored W05 reader',))
            if axis.coordinate == 'multihit.1.8' else axis for axis in plan.law.axes)))
        with self.assertRaisesRegex(ValueError, '^' + MULTIHIT_REFUSAL + ': multihit\\.1\\.8$'):
            law._native_request(active, fields)
        # A native requirement naming a multihit cell activates it in the common refinement: the planning defence refuses.
        with self.isolated(requirements=[{'coordinate': 'multihit.0.7', 'kind': 'less_than', 'argument': 1}]):
            refused = law.plan_for_state(state, (0, 0), t, meta, cap=self.BIG, native_input=native)
        self.assertIsInstance(refused, mapping.Refused, refused)
        self.assertEqual([gap.code for gap in refused.gaps], [MULTIHIT_REFUSAL])
        self.assertIn('declares multihit.0.7 (', refused.gaps[0].detail)

    def test_through_the_real_planner_gate_the_registered_member_reaches_the_ordinary_multihit_refusal(self):
        """With the planner's own source and domain gate NOT stubbed (pins current): the real gate admits the tree, the
        registered planner returns a ConsumerPlan declaring the member's columns, and the ordinary law's planning
        defence (not the planner's drift refusal) refuses the whole slot by name."""
        from gpu_engine import chance_consumers, future_state as mapping, ordinary_law as law
        state, t, meta, native = self.root('armthrust')
        with self.isolated(gate=False):
            consumer = chance_consumers.plan_for_state(state, 0, (0, 0), t, meta, cap=self.BIG, native_input=native,
                                                       exact_move_slots=True)
            result = law.plan_for_state(state, (0, 0), t, meta, cap=self.BIG, native_input=native)
        # The ConsumerPlan branch: a drift refusal here is a failure, not an accepted alternative.
        self.assertIsInstance(consumer, chance_consumers.ConsumerPlan, consumer)
        declared = tuple(f'multihit.0.{column}' for column in range(7))
        self.assertEqual(tuple(axis.coordinate for axis in consumer.law.axes
                               if axis.coordinate.startswith('multihit.') and axis.observations), declared)
        # ORDINARY_NATIVE_MULTIHIT_CONSUMER from the ordinary law's own gap ('ordinary_plan'), never a passed-through
        # planner gap ('chance_plan').
        self.assertIsInstance(result, mapping.Refused, result)
        self.assertEqual([(gap.field, gap.code) for gap in result.gaps], [('ordinary_plan', MULTIHIT_REFUSAL)])
        self.assertTrue(result.gaps[0].detail.startswith('The JAX source domain declares ' + ','.join(declared) + ' ('),
                        result.gaps[0].detail)
        self.assertEqual(result.raw_actions, (0, 0))


# ------------------------------------------------------------------------------------------------- requirement 6
class MissingInputBoundaryTests(_Root, unittest.TestCase):
    """Reading of ordinary_law.py: compare_slot and compare_plan catch ValueError, WholeSlotUnknown and
    CardinalityRefusal; a KeyError would escape. Each place a W05 input can be missing is guarded by a named ValueError
    before any mapping lookup: the case values (finite_law.chance_fields, read first by the JAX executor and by
    _native_output), the chance fields (_native_request), the capsule (_capsule), an executed successor's leaves (the
    executor's successor cache) and stored evidence (ordinary_panel._decode_output, Output.term)."""

    def test_a_case_missing_a_multihit_coordinate_refuses_by_name(self):
        from gpu_engine.finite_law import chance_fields
        from test_gpu_engine_gen3_w03b_ordinary import _values
        values = _values()
        successor = self.successor(True, ZERO)
        for name in ('multihit.0.0', 'multihit.1.7', 'multihit.1.19'):
            missing = {key: value for key, value in values.items() if key != name}
            with self.subTest(missing=name):
                with self.assertRaisesRegex(ValueError, '^CASE_COORDINATE_MISSING: ' + re.escape(name) + '$'):
                    chance_fields(missing)
                with self.assertRaisesRegex(ValueError, '^CASE_COORDINATE_MISSING: ' + re.escape(name) + '$'):
                    self.native_output(successor, missing)
        self.native_output(successor, values)                              # control

    def test_chance_fields_without_the_multihit_stream_refuse_the_native_request(self):
        from gpu_engine import ordinary_law as law
        from gpu_engine.finite_law import chance_fields
        from test_gpu_engine_gen3_w03b_ordinary import _stub, _values
        fields = chance_fields(_values())
        self.assertEqual(tuple(law._native_request(_stub(_plan()), fields)['chance']), RUST_STEP_CHANCE)
        without = {key: value for key, value in fields.items() if key != 'multihit'}
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CHANCE_FIELDS_DIFFER$'):
            law._native_request(_stub(_plan()), without)

    def test_a_successor_without_the_leaf_is_refused_where_the_executor_reads_it(self):
        from collections import namedtuple
        import numpy as np
        from gpu_engine.fidelity_panel import _PhysicalSuccessorCache
        successor = self.successor(False, ZERO)
        legacy = {key: value for key, value in successor.items() if key != 'multihit_draws'}
        Host = namedtuple('Host', tuple(legacy))
        host = Host(**{key: np.asarray([value]) for key, value in legacy.items()})
        with self.assertRaisesRegex(ValueError, '^complete fixed-size successor state required$'):
            _PhysicalSuccessorCache(tuple(successor), 1).canonicalize(host, 1, None)

    def test_stored_evidence_without_the_copy_or_its_rows_refuses(self):
        from gpu_engine import carry_law as algebra, ordinary_panel as panel
        plan = _plan()
        cell = next(algebra.execution_cells(plan, cap=1))
        reference = self.jax_output(self.successor(True, ZERO))
        capsule = {'version': 1, 'schema': 'pokezero.suspended-turn', **dict(reference.capsule)}
        expressions = [{'name': name, 'copy': expression.coordinate} if isinstance(expression, algebra.Copy)
                       else {'name': name, 'constant': expression.value} for name, expression in reference.expressions]
        row = {'physical': [], 'capsule': capsule, 'expressions': expressions}
        panel._decode_output(deepcopy(row), (), ADDRESS).term(plan, cell)  # control
        without_copy = deepcopy(row)
        del without_copy['capsule']['multihit_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            panel._decode_output(without_copy, (), ADDRESS)
        without_rows = deepcopy(row)
        without_rows['expressions'] = [e for e in expressions if not e['name'].startswith('multihit_draws.')]
        decoded = panel._decode_output(without_rows, (), ADDRESS)
        with self.assertRaises(ValueError):
            decoded.term(plan, cell)

    def test_compare_plan_turns_a_missing_or_supplied_w05_input_into_a_whole_slot_unknown(self):
        from collections import namedtuple
        import numpy as np
        from gpu_engine.fidelity_panel import _PhysicalSuccessorCache
        successor = self.successor(True, ZERO)
        branch = self.branch(successor)
        legacy = {key: value for key, value in successor.items() if key != 'multihit_draws'}
        Host = namedtuple('Host', tuple(legacy))

        class LegacyExecutor:
            """The executor's real successor cache, handed a successor without the multihit leaf."""
            def __init__(self, state, actions, table, bound, *, batch_size):
                self.bound, self.cache = bound, _PhysicalSuccessorCache(tuple(successor), batch_size)

            def __call__(self, cases):
                host = Host(**{key: np.asarray([value]) for key, value in legacy.items()})
                return self.cache.canonicalize(host, len(cases), self.bound)

        class NotReached:
            def __init__(self, *args, **kwargs):
                raise AssertionError('the executor was created for a refused plan')
        supplied = deepcopy(branch)
        supplied['capsule']['multihit_draws'] = [list(row) for row in ZERO]
        cases = (('successor without the leaf', dict(branch=branch, law_plan=_plan(), executor=LegacyExecutor),
                  'complete fixed-size successor state required'),
                 ('native capsule supplying the copy', dict(branch=supplied, law_plan=_plan()), 'ORDINARY_CAPSULE_FIELDS'),
                 ('dormant column declared active', dict(branch=branch, law_plan=_plan({'multihit.0.7': 1}),
                                                         executor=NotReached), MULTIHIT_REFUSAL + ': multihit.0.7'))
        for label, arguments, detail in cases:
            with self.subTest(case=label):
                result, _ = self.compare(successor, **arguments)
                self.assertEqual((result['status'], result['identified_mass'], result['unknown_mass']), ('UNKNOWN', '0', '1'))
                self.assertEqual((result['category'], result['detail'], result['completed_cases']), ('ValueError', detail, 0))
                self.assertIs(result['partial_laws_accepted'], False)
        result, _ = self.compare(successor, branch, _plan())               # control
        self.assertEqual(result['status'], 'AGREE', result)


# ------------------------------------------------------------------------------ requirement 2, executed successors
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ExecutedSuccessorTests(unittest.TestCase):
    """The native oracle (pokezero_search's conditioned step) implements only its own simulator revision
    (pokezero.search_world.require_native_oracle_revision); ordinary_law._native_requirements calls that guard before
    the crate, and ordinary_law.plan_for_state calls _native_requirements. So:
    - when the engine revision differs from the native oracle's (the revision split), the named revision refusal is
      asserted at the direct _native_requirements boundary, with no native build and no heavy fixture, and the
      executed comparison is skipped as the revision split;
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

    def test_on_the_revision_split_the_native_requirements_reader_refuses_by_name_before_the_crate(self):
        """The real guard, reached through the real ordinary_law._native_requirements: the named revision refusal, raised
        before the native crate is imported or called and without consulting the build-provenance certificate (whose
        own refusal, ORDINARY_NATIVE_BUILD_NOT_CURRENT, is a different failure)."""
        from gpu_engine import ordinary_law as law
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import replay_rules as rr, search_world as sw
        if self.matching:
            self.skipTest('the engine revision is the native oracle revision: there is no revision split to refuse')
        self.assertNotEqual(ENGINE_MECHANICS_REVISION, rr.CHAMPION_REVISION)
        self.assertEqual(rr.engine_rules().revision, ENGINE_MECHANICS_REVISION)
        self.assertEqual(sw.ORACLE_CODE, REVISION_REFUSAL)
        imports, calls = [], []
        crate = SimpleNamespace(conditioned_step_requirements=lambda raw, actions: calls.append((raw, actions)) or
                                '{"version": 1, "schema": "pokezero.native-step-consumers", "requirements": []}')

        def load(name):
            imports.append(name)
            return crate
        native_input = SimpleNamespace(raw_native='authored native state')
        with mock.patch.object(law, 'import_module', load), \
                mock.patch.object(law, '_source_certificate',
                                  side_effect=AssertionError('the build-provenance certificate was consulted')):
            with self.assertRaises(sw.NativeOracleRevisionRefused) as caught:
                law._native_requirements(native_input, (2, 1))
            refused = (list(imports), list(calls))
            # Control at the same direct boundary only (no comparison is run): given the native oracle's own rules
            # record, the same reader does import and call the same authored crate, so the empty lists are not vacuous.
            control = law._native_requirements(native_input, (2, 1), rules=rr.described_rules(rr.CHAMPION_REVISION))
        error = caught.exception
        self.assertIsInstance(error, ValueError)                            # compare_slot turns it into UNKNOWN
        self.assertEqual((error.code, error.where), (REVISION_REFUSAL, 'ordinary_law._native_requirements'))
        self.assertEqual(str(error), REVISION_REFUSAL + ': ordinary_law._native_requirements: '
                         "the engine's revision is not the native oracle's")
        self.assertNotIn('ORDINARY_NATIVE_BUILD_NOT_CURRENT', str(error))
        self.assertEqual(refused, ([], []))                                 # refused before the crate
        self.assertEqual(control, [])
        self.assertEqual((imports, calls), (['pokezero_search'], [('authored native state', '[2, 1]')]))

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
