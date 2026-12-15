"""Enrolment of every module that touches a replayed rule, a revision identity or the request law.

tests/replay_rule_search.py finds the modules: by normalised markers, tests and JavaScript included,
then through call, alias and carrier references (see its docstring for the layers and their limits).
Each enrolled (key, module) pair takes one disposition:

* a hand row in tests/replay_rule_enrolment.py, which names its kind, its reason, and either a pending
  stack part or a test; or
* a computed predicate (replay_rule_search.predicate), whose text is the reason.

A pair with neither fails. So does a hand row with no pair (stale), a required-present site that the
search stops finding, and an 'engine implementation' hand row outside the engine step's import
closure. The structural guard runs on every enrolled Python pair, whatever its disposition. A part
that has landed (by a signal in the tree, never an environment variable) may leave none of its pending
migrations behind.

python -m tests.test_gpu_engine_replay_rule_enrolment --report OUT.json writes the pairs, dispositions,
guard findings and counts.
"""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import re
import sys
import textwrap
import unittest

from pokezero import replay_rules as rr
from tests import replay_rule_search as rs

ROOT = rs.ROOT

IDENTITY = 'identity'
ENGINE = 'engine implementation'
AUDIT = 'off-model audit'
UNRELATED = 'unrelated match'
PENDING = 'pending migration'
READS = 'reads the registry or the law'
WIRE = 'wire fold, no rule of its own'
HAND_KINDS = (IDENTITY, ENGINE, AUDIT, UNRELATED, PENDING, READS, WIRE)
PARTS = ('part 1', 'part 2', 'part 3')

# The engine's own request copies, left to part 2.
PART2_REQUEST_COPIES = ('gpu_engine/transition.py', 'gpu_engine/state.py', 'gpu_engine/engine_device_observation.py',
                        'gpu_engine/engine_request_source.py', 'gpu_engine/engine_lifecycle_callbacks.py',
                        'gpu_engine/species_diagnostic.py', 'gpu_engine/benchmark_capture_gap_census.py')

_RESULT = None


def result():
    global _RESULT
    if _RESULT is None:
        _RESULT = rs.search()
    return _RESULT


def _hand():
    from tests import replay_rule_enrolment
    return replay_rule_enrolment.HAND, replay_rule_enrolment.REQUIRED_PRESENT


def _test_oracles():
    """Test modules declared as oracles: each states every revision's expectation by name, so it may branch on one."""
    from tests import replay_rule_enrolment
    oracles = tuple(getattr(replay_rule_enrolment, 'TEST_ORACLES', ()))
    assert all(type(o) is str and o.startswith('tests/') for o in oracles), 'TEST_ORACLES lists test modules only'
    return oracles


def _declared_landed():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'LANDED_PARTS', ()))


def hand_problems(row):
    if row is None:
        return ['unclassified']
    if type(row) is not tuple or not row or row[0] not in HAND_KINDS:
        return ['malformed or unknown kind']
    kind = row[0]
    if kind == PENDING:
        if len(row) != 3 or row[1] not in PARTS:
            return ['a pending migration names its part and a reason']
    elif kind == READS:
        if len(row) != 3 or not _test_exists(row[2]):
            return ['a migrated reader names an existing test']
    elif kind == WIRE and len(row) == 3:
        # The third element is the upstream module (a path) or, for a registered revision-invariant site, the
        # witness test (an id); landed_site_problem and invariant_site_problem check which applies to the pair.
        if type(row[2]) is not str or not (row[2].endswith(('.py', '.js', '.mjs', '.cjs')) or row[2].startswith('tests.test_')):
            return ['a wire fold names its upstream module by path, or its invariance witness test by id']
    elif len(row) != 2:
        return ['a hand row gives one reason']
    reason = row[1] if kind in (READS, WIRE) else row[-1]
    if type(reason) is not str or len(reason.strip()) < 12:
        return ['a hand row needs a reason']
    return []


def landed_site_problem(pair, row, hand, enrolled, read):
    """Why a required site whose part has landed is not acceptable, or None.

    Accepted: 'reads the registry or the law' naming an existing witness test; or a wire fold that
    (i) names, as its third element, the upstream module whose decision it folds;
    (ii) has no revision branch, no rule-value comparison and no rule value constant of its own (structural guard);
    (iii) folds a module that is itself enrolled under the same key as 'reads the registry or the law' with an
         existing witness test, so a wire fold never points at another wire fold or at nothing.
    `enrolled` is the set of enrolled pairs; `read(path)` returns a module's source text."""
    if row is not None and row[0] == READS:
        return None if (len(row) == 3 and _test_exists(row[2])) else 'reads the law but names no existing witness test'
    if row is None or row[0] != WIRE:
        return 'the site must read the registry or the law, or be a wire fold of a module that does'
    if len(row) != 3 or type(row[2]) is not str or not row[2]:
        return 'a wire fold names nothing: it must name the upstream module whose decision it folds'
    if row[2].startswith('tests.'):
        return invariant_site_problem(pair, row, read)
    upstream = row[2]
    if (pair[0], upstream) not in enrolled:
        return f'a wire fold names {upstream}, which is not an enrolled {pair[0]} module'
    up = hand.get((pair[0], upstream))
    if up is None or up[0] != READS or len(up) != 3 or not _test_exists(up[2]):
        kind = None if up is None else up[0]
        return f'a wire fold names {upstream}, whose row is {kind!r}, not one that reads the law with a witness test'
    text = read(pair[1])
    findings = rs.guard(text) if pair[1].endswith('.py') else []
    constants = rs.rule_constants(text) if pair[1].endswith('.py') else []
    if findings or constants:
        return f'a wire fold has a rule of its own: {findings[:2] or constants[:2]}'
    return None


# The required sites accepted as identical at both revisions. A change to this list is a reviewed change; a row
# that merely satisfies the form is not enough (the enrolment test compares the table's list with this one).
EXPECTED_REVISION_INVARIANT_ROWS = (
    ('hazard_ko_source_cleanup', 'gpu_engine/engine_device_public_hooks.py'),
    ('hazard_ko_source_cleanup', 'gpu_engine/phase_d_protocol_world.py'),
)
INVARIANCE_ASSERTION = 'assert_identical_at_both_revisions'


def _test_function_source(test_id):
    """The source of a named test (module.Class.method or module.function), or None."""
    parts = test_id.split('.')
    path = ROOT / 'tests' / (parts[1] + '.py')
    if not path.is_file():
        return None
    tree = ast.parse(path.read_text())
    scope = tree.body
    node = None
    for name in parts[2:]:
        node = next((n for n in scope if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name), None)
        if node is None:
            return None
        scope = node.body
    return node


def invariant_site_problem(pair, row, read, registered=None):
    """Why a revision-invariant required site is not acceptable, or None. The row is
    ('wire fold, no rule of its own', reason, witness test id): the pair is one of the registered rows; the named
    test exists and calls the invariance assertion (the same inputs at both simulator checkouts give identical
    outputs); and the module has no revision branch, no rule comparison and no rule value constant."""
    registered = _revision_invariant_rows() if registered is None else registered
    if pair not in registered:
        return 'is not a registered revision-invariant row (a reviewed change to REVISION_INVARIANT_ROWS)'
    test = row[2]
    node = _test_function_source(test) if _test_exists(test) else None
    if node is None:
        return f'names the witness test {test}, which does not exist'
    calls = {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, 'attr', None)
             for n in ast.walk(node) if isinstance(n, ast.Call)}
    if INVARIANCE_ASSERTION not in calls:
        return f'names {test}, which does not assert identical outputs at both revisions ({INVARIANCE_ASSERTION})'
    text = read(pair[1])
    findings = rs.guard(text) if pair[1].endswith('.py') else []
    constants = rs.rule_constants(text) if pair[1].endswith('.py') else []
    if findings or constants:
        return f'a revision-invariant site has a rule of its own: {findings[:2] or constants[:2]}'
    return None


def kernel_witness_problems(witnesses, kernel_fields, landed):
    """{field: problem} for the kernel witness map. Every field with a P-kernel pair has an entry; an entry is a
    witness test id that exists, or ('P-kernel, unverified', part) while that part has not landed."""
    problems = {}
    for field in sorted(kernel_fields):
        entry = witnesses.get(field)
        if entry is None:
            problems[field] = 'enrolled as P-kernel with no witness test and no unverified entry'
        elif type(entry) is str:
            if not _test_exists(entry):
                problems[field] = f'names the witness test {entry}, which does not exist'
        elif (type(entry) is tuple and len(entry) == 2 and entry[0] == 'P-kernel, unverified'
              and entry[1] in PARTS):
            if entry[1] in landed:
                problems[field] = f'{entry[1]} has landed: the engine step needs its witness test'
        else:
            problems[field] = f'malformed entry {entry!r}'
    for field in sorted(set(witnesses) - set(rr.FIELD_NAMES)):
        problems[field] = 'is not a registry field'
    return problems


def _kernel_witnesses():
    from tests import replay_rule_enrolment
    return dict(getattr(replay_rule_enrolment, 'KERNEL_WITNESSES', {}))


def _revision_invariant_rows():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'REVISION_INVARIANT_ROWS', ()))


def _test_exists(test_id):
    if type(test_id) is not str or not test_id.startswith('tests.test_'):
        return False
    parts = test_id.split('.')
    path = ROOT / 'tests' / (parts[1] + '.py')
    if not path.is_file():
        return False
    text = path.read_text()
    return all(re.search(r'\b(?:class|def)\s+' + re.escape(p) + r'\b', text) for p in parts[2:])


def disposition(pair):
    hand, _ = _hand()
    if pair in hand:
        return hand[pair]
    p = result().disposition(pair)
    return None if p is None else ('computed', p)


# ---- the part signals (read from the tree) ----------------------------------------------------------------

def part_one_landed():
    """The engine moved to the successor revision, or a world on it is admitted."""
    return ((ROOT / 'gpu_engine' / 'mechanics_pin.py').is_file()
            or rr.ENGINE_REVISION == rr.SUCCESSOR_REVISION or rr.SUCCESSOR_REVISION in rr.ADMITTED_WORLD_REVISIONS)


def part_two_landed():
    """The request law's suspension hook has a body, or the engine state carries a queued replacement."""
    from gpu_engine import request_law
    fn = ast.parse(textwrap.dedent(inspect.getsource(request_law.suspended_replacement))).body[0]
    body = [n for n in fn.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    stub = (len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Constant)
            and body[0].value.value is None)
    state_text = (ROOT / 'gpu_engine' / 'state.py').read_text()
    return (not stub) or re.search(r'^\s+(?:queued_replacement|suspended_replacement|queued_switch_target)\s*:', state_text, re.M) is not None


def part_three_landed():
    """The engine state carries the two-state Truant volatile."""
    return re.search(r'^TRUANT\s*=', (ROOT / 'gpu_engine' / 'state.py').read_text(), re.M) is not None


def landed_parts():
    return [p for p, f in (('part 1', part_one_landed), ('part 2', part_two_landed), ('part 3', part_three_landed)) if f()]


# ---- tests ---------------------------------------------------------------------------------------------

class EnrolmentTests(unittest.TestCase):
    def test_every_field_and_identity_key_is_searched(self):
        self.assertEqual(set(rs.keys()), set(rr.FIELD_NAMES) | {rs.REVISION_KEY, rs.REQUEST_KEY})

    def test_every_enrolled_pair_has_a_disposition(self):
        missing = sorted(pair for pair in result().pairs if disposition(pair) is None)
        self.assertLess(len(result().pairs), 20000, 'the search is out of its expected range')
        self.assertEqual(missing, [], 'pairs with neither a hand row nor a predicate')

    def test_no_stale_hand_rows(self):
        hand, _ = _hand()
        self.assertEqual(sorted(set(hand) - set(result().pairs)), [])

    def test_hand_rows_are_well_formed(self):
        hand, _ = _hand()
        self.assertEqual({pair: hand_problems(row) for pair, row in hand.items() if hand_problems(row)}, {})

    def test_engine_implementation_only_inside_the_kernel_closure(self):
        hand, _ = _hand()
        kernel = result().kernel
        self.assertEqual(sorted(p for p, row in hand.items() if row and row[0] == ENGINE and p[1] not in kernel), [])

    def test_required_present_sites_are_found_and_labelled(self):
        hand, required = _hand()
        landed = landed_parts()
        problems = {}
        for pair, need in required.items():
            entry = result().pairs.get(pair)
            if entry is None:
                problems[pair] = 'not enrolled'
                continue
            row = hand.get(pair)
            if need.get('part') in landed:
                # The part that owned the site has landed: the site reads the law (naming its witness test) or is a
                # wire fold of a module that does (landed_site_problem lists the conditions).
                problem = landed_site_problem(pair, row, hand, result().pairs, lambda path: result().texts[path])
                if problem:
                    problems[pair] = f'{need["part"]} has landed: {problem}'
                continue
            if row is None or row[0] != need['kind'] or (need.get('part') and row[1] != need['part']):
                problems[pair] = f'needs a hand row {need}'
            for first, last in need.get('lines', ()):
                if not any(first <= line <= last for line in entry['lines']):
                    problems[pair] = f'the search no longer hits lines {first}-{last}'
        self.assertEqual(problems, {})

    def test_every_kernel_field_names_its_witness_or_its_owing_part(self):
        fields = {key for (key, relative) in result().pairs
                  if key in rr.FIELD_NAMES and (result().disposition((key, relative)) or '').startswith('P-kernel')}
        self.assertEqual(kernel_witness_problems(_kernel_witnesses(), fields, _declared_landed()), {})

    def test_the_engine_request_copies_follow_the_landed_parts(self):
        # Before part 2 lands each engine request copy is pending on it. Once it lands each reads the request law and
        # names its behavioural test.
        hand, _ = _hand()
        landed = 'part 2' in _declared_landed()
        for path in PART2_REQUEST_COPIES:
            row = hand.get((rs.REQUEST_KEY, path))
            with self.subTest(path=path):
                if landed:
                    self.assertTrue(row is not None and row[0] == READS and len(row) == 3, row)
                    self.assertTrue(_test_exists(row[2]), row)
                else:
                    self.assertEqual((row or (None,))[:2], (PENDING, 'part 2'))

    def test_a_landed_part_leaves_no_pending_migration(self):
        hand, _ = _hand()
        landed = landed_parts()
        self.assertEqual(sorted(p for p, row in hand.items() if row and row[0] == PENDING and row[1] in landed), [])

    def test_the_landed_parts_are_the_declared_ones(self):
        # The signals read the tree. A part that lands declares itself in LANDED_PARTS, so a landing can be neither
        # silent nor claimed without its tree signal.
        self.assertEqual(tuple(landed_parts()), _declared_landed())

    def test_the_structural_guard_holds_for_every_enrolled_module(self):
        hand, _ = _hand()
        findings = {}
        for pair, v in rs.guard_violations(result()).items():
            row = hand.get(pair)
            if row is not None and row[0] == PENDING:
                continue                        # the pending part removes it; its witness names the case
            if pair[1].startswith('tests/') and ((row is not None and row[0] == AUDIT) or pair[1] in _test_oracles()):
                continue                        # a test oracle that states each revision's expectation by name
            findings[pair] = v
        self.assertEqual(findings, {})


GUARD_CLEAN = '''
def fold(line, rules):
    if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller':
        return 1
    if revision != EXPECTED_REVISION:
        raise ValueError('wrong world')
    return 0
'''


class KernelWitnessTests(unittest.TestCase):
    """The kernel witness map: each refusal by name."""
    TEST = 'tests.test_gpu_engine_request_law.TruthTableTests'

    def test_a_witness_test_or_an_unverified_entry_before_its_part_is_accepted(self):
        witnesses = {'pressure_extra_pp': self.TEST, 'truant_state': ('P-kernel, unverified', 'part 3')}
        self.assertEqual(kernel_witness_problems(witnesses, {'pressure_extra_pp', 'truant_state'}, ()), {})

    def test_a_kernel_field_with_no_entry_is_refused(self):
        self.assertIn('no witness', kernel_witness_problems({}, {'truant_state'}, ())['truant_state'])

    def test_an_unverified_entry_after_its_part_has_landed_is_refused(self):
        problems = kernel_witness_problems({'truant_state': ('P-kernel, unverified', 'part 3')}, {'truant_state'}, ('part 3',))
        self.assertIn('needs its witness test', problems['truant_state'])

    def test_a_missing_witness_test_is_refused(self):
        missing = 'tests.test_gpu_engine_request_law.NoSuchTests'
        self.assertIn('does not exist', kernel_witness_problems({'truant_state': missing}, {'truant_state'}, ())['truant_state'])

    def test_malformed_and_unknown_entries_are_refused(self):
        problems = kernel_witness_problems({'truant_state': ('unverified',), 'not_a_field': self.TEST}, {'truant_state'}, ())
        self.assertIn('malformed', problems['truant_state'])
        self.assertIn('not a registry field', problems['not_a_field'])


class RevisionInvariantSiteTests(unittest.TestCase):
    """The revision-invariant form: exactly the registered rows, a witness that asserts the invariance, no rule."""
    PAIR = EXPECTED_REVISION_INVARIANT_ROWS[0]
    WITNESS = 'tests.test_gpu_engine_replay_rule_enrolment.RevisionInvariantSiteTests._witness_example'
    CLEAN = 'def bind(state, source):\n    return state if source is None else state\n'

    def _witness_example(self):
        from tests.replay_rule_invariance import assert_identical_at_both_revisions
        assert_identical_at_both_revisions(self, lambda revision, root: 1, roots={r: None for r in rr.DESCRIBED_REVISIONS})

    def _silent_example(self):
        self.assertTrue(True)

    def _problem(self, row, text=None, registered=EXPECTED_REVISION_INVARIANT_ROWS):
        return invariant_site_problem(self.PAIR, row, lambda path: self.CLEAN if text is None else text,
                                      registered=registered)

    def test_both_wire_fold_shapes_are_well_formed_rows(self):
        self.assertEqual(hand_problems((WIRE, 'binds identically at both revisions', self.WITNESS)), [])
        self.assertEqual(hand_problems((WIRE, 'encodes the charge the upstream decided', 'gpu_engine/upstream.py')), [])
        self.assertTrue(hand_problems((WIRE, 'encodes the charge the upstream decided', 'upstream')))

    def test_the_registered_rows_are_exactly_the_reviewed_two(self):
        self.assertEqual(_revision_invariant_rows(), EXPECTED_REVISION_INVARIANT_ROWS)

    def test_a_registered_site_with_an_invariance_witness_is_accepted(self):
        self.assertIsNone(self._problem((WIRE, 'binds identically at both revisions', self.WITNESS)))

    def test_a_row_outside_the_registered_list_is_refused(self):
        self.assertIn('not a registered', self._problem((WIRE, 'binds identically at both revisions', self.WITNESS),
                                                        registered=()))

    def test_a_row_naming_nothing_is_refused(self):
        hand = {self.PAIR: (WIRE, 'binds identically at both revisions')}
        problem = landed_site_problem(self.PAIR, hand[self.PAIR], hand, {self.PAIR}, lambda path: self.CLEAN)
        self.assertIn('names nothing', problem)

    def test_a_row_naming_a_missing_test_is_refused(self):
        missing = 'tests.test_gpu_engine_replay_rule_enrolment.RevisionInvariantSiteTests.no_such_test'
        self.assertIn('does not exist', self._problem((WIRE, 'binds identically at both revisions', missing)))

    def test_a_witness_that_does_not_assert_the_invariance_is_refused(self):
        silent = 'tests.test_gpu_engine_replay_rule_enrolment.RevisionInvariantSiteTests._silent_example'
        self.assertIn('does not assert', self._problem((WIRE, 'binds identically at both revisions', silent)))

    def test_a_revision_branch_or_a_rule_constant_is_refused(self):
        row = (WIRE, 'binds identically at both revisions', self.WITNESS)
        branch = "def bind(state, revision):\n    return 1 if revision == '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7' else 0\n"
        self.assertIn('rule of its own', self._problem(row, text=branch))
        self.assertIn('rule of its own', self._problem(row, text="CLEANUP = 'next_update'\n"))

    def test_the_invariance_assertion_compares_outputs(self):
        from tests.replay_rule_invariance import assert_identical_at_both_revisions
        roots = {r: None for r in rr.DESCRIBED_REVISIONS}
        with self.assertRaises(AssertionError):
            assert_identical_at_both_revisions(self, lambda revision, root: revision, roots=roots)
        with self.assertRaises(AssertionError):
            assert_identical_at_both_revisions(self, lambda revision, root: 1, roots={rr.DESCRIBED_REVISIONS[0]: None})


class LandedSiteTests(unittest.TestCase):
    """The conditions on a landed required site, each refused by name."""
    LAW = 'tests.test_gpu_engine_request_law.TruthTableTests'
    SITE = ('pressure_extra_pp', 'gpu_engine/site.py')
    UP = ('pressure_extra_pp', 'gpu_engine/upstream.py')
    CLEAN = 'def fold(view):\n    return view.charge\n'

    def _problem(self, row, hand=None, enrolled=None, text=None):
        hand = dict({self.UP: (READS, 'reads the registry for the charge', self.LAW)} if hand is None else hand)
        hand[self.SITE] = row
        enrolled = {self.SITE, self.UP} if enrolled is None else enrolled
        return landed_site_problem(self.SITE, row, hand, enrolled, lambda path: self.CLEAN if text is None else text)

    def test_a_site_reading_the_law_with_its_test_is_accepted(self):
        self.assertIsNone(self._problem((READS, 'reads the registry for the charge', self.LAW)))

    def test_a_wire_fold_of_a_law_reading_module_is_accepted(self):
        self.assertIsNone(self._problem((WIRE, 'encodes the charge the upstream decided', self.UP[1])))

    def test_a_wire_fold_naming_nothing_is_refused(self):
        self.assertIn('names nothing', self._problem((WIRE, 'encodes the charge the upstream decided')))

    def test_a_wire_fold_naming_another_wire_fold_is_refused(self):
        hand = {self.UP: (WIRE, 'folds something else entirely', 'gpu_engine/other.py')}
        self.assertIn("'wire fold, no rule of its own'", self._problem((WIRE, 'encodes the upstream charge', self.UP[1]), hand=hand))

    def test_a_wire_fold_naming_a_module_that_is_not_enrolled_is_refused(self):
        self.assertIn('not an enrolled', self._problem((WIRE, 'encodes the upstream charge', self.UP[1]), enrolled={self.SITE}))

    def test_a_wire_fold_with_a_rule_of_its_own_is_refused(self):
        text = "def fold(view, rules):\n    return 1 if rules.pressure_extra_pp == 'charged_to_called_move' else 0\n"
        self.assertIn('rule of its own', self._problem((WIRE, 'encodes the upstream charge', self.UP[1]), text=text))
        text = "CHOICE = 'charged_to_called_move'\n"
        self.assertIn('rule of its own', self._problem((WIRE, 'encodes the upstream charge', self.UP[1]), text=text))

    def test_any_other_kind_is_refused(self):
        self.assertIn('must read the registry', self._problem((AUDIT, 'an audit of the charge stream')))


class GuardTests(unittest.TestCase):
    """The structural guard's seeded negatives and positive controls."""

    def test_positive_control_accessor_branch_and_identity_refusal(self):
        self.assertEqual(rs.guard(GUARD_CLEAN), [])

    def test_a_branch_on_a_revision_is_found(self):
        text = "def f(x):\n    if simulator_revision == '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7':\n        return x + 1\n    return x\n"
        self.assertTrue(rs.guard(text))

    def test_a_revision_ternary_is_found(self):
        self.assertTrue(rs.guard('y = 1 if contract.showdown_revision == CHAMPION_REVISION else 0\n'))

    def test_a_membership_test_on_a_data_key_is_not_a_rule_comparison(self):
        self.assertEqual(rs.guard("def f(data):\n    return 'phazed_via_queued_run_switch' in data\n"), [])

    def test_a_stale_value_compared_with_its_field_is_found(self):
        stale = "def f(rules):\n    return rules.pressure_extra_pp == 'pp_bearing_caller'\n"
        self.assertTrue(rs.guard(stale))
        self.assertTrue(rs.guard("def f(rules):\n    return rules.pressure_extra_pp in ('pp_bearing_caller',)\n"))
        current = "def f(rules):\n    return rules.pressure_extra_pp == 'charged_to_pp_bearing_caller'\n"
        self.assertEqual(rs.guard(current), [])

    def test_a_presence_test_on_a_revision_is_not_a_branch_on_one(self):
        text = "def f(r, a, b):\n    return a if simulator_revision is None else b\n"
        self.assertEqual(rs.guard(text), [])
        self.assertTrue(rs.guard("def f(a, b):\n    return a if simulator_revision is None or simulator_revision == CHAMPION_REVISION else b\n"))

    def test_only_listed_test_modules_are_oracles(self):
        from tests import replay_rule_enrolment as table
        self.assertTrue(all(o.startswith('tests/') for o in getattr(table, 'TEST_ORACLES', ())))

    def test_a_bare_rule_value_comparison_is_found(self):
        self.assertTrue(rs.guard("def f(v):\n    return v == 'charged_to_pp_bearing_caller'\n"))

    def test_mutation_row_a_branch_added_to_a_wire_fold_module_fails(self):
        path = ROOT / 'src' / 'pokezero' / 'showdown.py'
        text = path.read_text()
        self.assertEqual(rs.guard(text), [], 'the unmutated module is clean')
        mutated = text + ("\n\ndef _seeded(line, showdown_revision):\n"
                          "    if showdown_revision == 'f76228a1354b5d0f307ca2d16101294ad3a2308b':\n"
                          "        return line\n    return line.upper()\n")
        self.assertTrue(rs.guard(mutated))


class PredicateTests(unittest.TestCase):
    """Each predicate's seeded negative: the same hit in a form the predicate must not accept."""

    def _p(self, key, relative, text, kernel=frozenset(), via=None):
        lines, _ = rs.hits(text, rs.keys()[key])
        return rs.predicate(key, relative, text, lines, set(kernel), via)

    def test_test_module(self):
        text = "ENCORE_CASE = 'encore'\n"
        self.assertEqual(self._p('encore_without_queued_move', 'tests/test_x.py', text), rs.P_TEST)
        self.assertNotEqual(self._p('encore_without_queued_move', 'gpu_engine/x.py', 'def f(m):\n    return m.encore_counter + 1\n'), rs.P_TEST)

    def test_prose(self):
        self.assertEqual(self._p('encore_without_queued_move', 'gpu_engine/x.py', '# Encore lasts\nx = 1\n'), rs.P_PROSE)
        self.assertIsNone(self._p('encore_without_queued_move', 'gpu_engine/x.py', '# Encore lasts\nx = s.encore_counter + 1\n'))

    def test_vocabulary(self):
        self.assertEqual(self._p('grudge_source', 'gpu_engine/x.py', "NAMES = ('grudge', 'spite')\n"), rs.P_VOCABULARY)
        self.assertIsNone(self._p('grudge_source', 'gpu_engine/x.py', "NAMES = ('grudge',)\nok = move == 'grudge'\n"))

    def test_carrier(self):
        self.assertTrue(self._p('encore_without_queued_move', 'gpu_engine/x.py', 'x = 1\n', via='m.f').startswith('P-carrier'))
        self.assertIsNone(self._p('encore_without_queued_move', 'gpu_engine/x.py', 'x = s.encore_counter + 1\n', via='m.f'))

    def test_kernel(self):
        text = 'def f(s):\n    return s.encore_counter - 1\n'
        self.assertEqual(self._p('encore_without_queued_move', 'gpu_engine/k.py', text, kernel={'gpu_engine/k.py'}), rs.P_KERNEL)
        self.assertIsNone(self._p('encore_without_queued_move', 'gpu_engine/k.py', text))
        self.assertIsNone(self._p('request', 'gpu_engine/k.py', 'f = s.forced_switch | dead\n', kernel={'gpu_engine/k.py'}))

    def test_provenance(self):
        ok = "def f(m):\n    if m['showdown_commit'] != SHOWDOWN_REVISION:\n        raise ValueError('pin')\n"
        self.assertEqual(self._p('revision', 'gpu_engine/x.py', ok), rs.P_PROVENANCE)
        bad = "def f(m, a, b):\n    return a if m.showdown_revision == SHOWDOWN_REVISION else b\n"
        self.assertIsNone(self._p('revision', 'gpu_engine/x.py', bad))

    def test_over_broad_senses_are_excluded_and_counted(self):
        lines, dropped = rs.hits('x = backpressure + time_pressure\n', rs.keys()['pressure_extra_pp'])
        self.assertEqual((lines, dropped), (set(), 2))
        lines, _ = rs.hits('x = pressure_targets\n', rs.keys()['pressure_extra_pp'])
        self.assertEqual(lines, {1})

    def test_normalised_names(self):
        for text in ('Knock Off', 'knock_off', 'knockoff', 'KNOCK-OFF'):
            self.assertTrue(rs.hits(text, rs.keys()['knocked_off_item'])[0], text)


def report(path):
    r = result()
    hand, required = _hand()
    rows = {}
    for pair in sorted(r.pairs):
        d = disposition(pair)
        rows['|'.join(pair)] = dict(lines=sorted(r.pairs[pair]['lines'])[:12], via=r.pairs[pair]['via'],
                                    disposition=None if d is None else list(d))
    counts = {}
    for pair, row in rows.items():
        key = pair.split('|')[0]
        d = row['disposition']
        label = 'UNCLASSIFIED' if d is None else (d[1].split(':')[0] if d[0] == 'computed' else 'hand:' + d[0])
        counts.setdefault(key, {}).setdefault(label, 0)
        counts[key][label] += 1
    out = dict(pairs=rows, counts=counts, dropped=r.dropped, kernel=sorted(r.kernel),
               guard={'|'.join(k): v for k, v in rs.guard_violations(r).items()}, total=len(rows))
    Path(path).write_text(json.dumps(out, indent=1, sort_keys=True))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--report':
        report(sys.argv[2])
    else:
        unittest.main()
