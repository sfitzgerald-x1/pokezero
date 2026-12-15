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
import os
import json
from pathlib import Path
import re
import sys
import textwrap
import unittest

from pokezero import replay_rules as rr
from tests import replay_rule_search as rs
from tests import replay_rule_witness as witness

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
        # A registered revision-invariant site: its witness test id (invariant_site_problem decides the pair).
        if type(row[2]) is not str or not row[2].startswith('tests.test_'):
            return ['a revision-invariant row names its witness test by id']
    elif kind == WIRE and len(row) == 4:
        # A wire fold: the upstream module (a path) and its wire-fold witness test (an id).
        if (type(row[2]) is not str or not row[2].endswith(('.py', '.js', '.mjs', '.cjs'))
                or type(row[3]) is not str or not row[3].startswith('tests.test_')):
            return ['a wire fold names its upstream module by path and its witness test by id']
    elif len(row) != 2:
        return ['a hand row gives one reason']
    reason = row[1] if kind in (READS, WIRE) else row[-1]
    if type(reason) is not str or len(reason.strip()) < 12:
        return ['a hand row needs a reason']
    return []


def _witness_tests():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'WITNESS_TESTS', ()))


_MARKERS = None


def witness_markers(test_ids=None):
    """{test id: (kind, key)} for the registered witness tests, read from the decorated test objects."""
    global _MARKERS
    if test_ids is not None:
        return witness.registered_witnesses(test_ids)
    if _MARKERS is None:
        _MARKERS = witness.registered_witnesses(_witness_tests())
    return _MARKERS


def _rule_of_its_own(path, read):
    text = read(path)
    findings = rs.guard(text) if path.endswith('.py') else []
    constants = rs.rule_constants(text) if path.endswith('.py') else []
    return findings[:2] or constants[:2]


def landed_site_problem(pair, row, hand, enrolled, read, markers=None):
    """Why a required site whose part has landed is not acceptable, or None.

    Accepted: 'reads the registry or the law' naming an existing witness test; a registered revision-invariant row
    (invariant_site_problem); or a wire fold (WIRE, reason, upstream module, witness test) where
    (i) the upstream module is enrolled under the same key as reading the law with an existing witness test;
    (ii) the site has no revision branch, no rule comparison and no rule value constant of its own; and
    (iii) the witness test is a registered wire_fold_witness for this site, upstream and field: it changes the
         upstream decision through the real registry records while holding the site's other inputs fixed and
         requires the site's exact expected output (tests/replay_rule_witness.py)."""
    markers = witness_markers() if markers is None else markers
    if row is not None and row[0] == READS:
        return None if (len(row) == 3 and _test_exists(row[2])) else 'reads the law but names no existing witness test'
    if row is None or row[0] != WIRE:
        return 'the site must read the registry or the law, or be a wire fold of a module that does'
    if len(row) == 3 and type(row[2]) is str and row[2].startswith('tests.'):
        return invariant_site_problem(pair, row, read, markers=markers)
    if len(row) != 4 or type(row[2]) is not str or not row[2]:
        return 'a wire fold names nothing: it must name its upstream module and its witness test'
    upstream, test = row[2], row[3]
    if (pair[0], upstream) not in enrolled:
        return f'a wire fold names {upstream}, which is not an enrolled {pair[0]} module'
    up = hand.get((pair[0], upstream))
    if up is None or up[0] != READS or len(up) != 3 or not _test_exists(up[2]):
        kind = None if up is None else up[0]
        return f'a wire fold names {upstream}, whose row is {kind!r}, not one that reads the law with a witness test'
    marker = markers.get(test)
    if marker is None or marker[0] != 'wire':
        return f'names {test}, which is not a registered wire-fold witness'
    site, _, up_site, _, field = marker[1]
    if (site, up_site, field) != (pair[1], upstream, pair[0]):
        return f'names {test}, which witnesses {(field, site, up_site)}, not this site and upstream'
    own = _rule_of_its_own(pair[1], read)
    if own:
        return f'a wire fold has a rule of its own: {own}'
    return None


# The required sites accepted as identical at both revisions. A change to this list is a reviewed change; a row
# that merely satisfies the form is not enough (the enrolment test compares the table's list with this one).
EXPECTED_REVISION_INVARIANT_ROWS = (
    ('hazard_ko_source_cleanup', 'gpu_engine/engine_device_public_hooks.py'),
    ('hazard_ko_source_cleanup', 'gpu_engine/phase_d_protocol_world.py'),
)


def invariant_site_problem(pair, row, read, registered=None, markers=None):
    """Why a revision-invariant required site is not acceptable, or None. The row is
    ('wire fold, no rule of its own', reason, witness test id): the pair is one of the registered rows; the named
    test is a registered revision_invariant_witness for this site (its helper checks the production callable's
    identity, both real checkouts, a discriminating case with the independently expected output and a positive
    control); and the module has no revision branch, no rule comparison and no rule value constant."""
    registered = _revision_invariant_rows() if registered is None else registered
    markers = witness_markers() if markers is None else markers
    if pair not in registered:
        return 'is not a registered revision-invariant row (a reviewed change to REVISION_INVARIANT_ROWS)'
    test = row[2]
    marker = markers.get(test)
    if marker is None or marker[0] != 'invariant':
        return f'names {test}, which is not a registered revision-invariant witness'
    if marker[1][0] != pair[1]:
        return f'names {test}, which witnesses {marker[1][0]}, not this site'
    own = _rule_of_its_own(pair[1], read)
    if own:
        return f'a revision-invariant site has a rule of its own: {own}'
    return None


UNVERIFIED = 'P-kernel, unverified'


def kernel_witness_problems(witnesses, landed, markers=None, digest=None):
    """{field: problem} for the kernel witness map. Its keys are exactly the registry's fields. An entry is
    (scenario, sha256, value) bound to a registered kernel_witness test for that field and scenario;
    ('census', test id, sha256) for a rule the admitted format cannot reach, bound to a registered kernel_census
    test; or ('P-kernel, unverified', part) while that part has not landed."""
    markers = witness_markers() if markers is None else markers
    digest = witness.scenario_digest if digest is None else digest
    by_key = {}
    for test, (kind, key) in markers.items():
        by_key.setdefault((kind, key), []).append(test)
    problems = {}
    for field in sorted(set(rr.FIELD_NAMES) - set(witnesses)):
        problems[field] = 'has no entry: a witness, a census or an unverified entry against its part'
    for field in sorted(set(witnesses) - set(rr.FIELD_NAMES)):
        problems[field] = 'is not a registry field'
    for field in sorted(set(witnesses) & set(rr.FIELD_NAMES)):
        entry = witnesses[field]
        if type(entry) is tuple and len(entry) == 2 and entry[0] == UNVERIFIED and entry[1] in PARTS:
            if entry[1] in landed:
                problems[field] = f'{entry[1]} has landed: the engine step needs its witness'
        elif type(entry) is tuple and len(entry) == 3 and entry[0] == 'census':
            if rr.SPECS[field].scope != rr.UNREACHABLE:
                problems[field] = 'a census is only for a rule the admitted format cannot reach'
            elif len(by_key.get(('census', field), [])) != 1 or entry[1] not in by_key.get(('census', field), []):
                problems[field] = f'names {entry[1]}, which is not its one registered kernel_census test'
        elif (type(entry) is tuple and len(entry) == 3 and all(type(x) is str for x in entry[:2])
              and entry[0] != 'census'):
            scenario, sha, value = entry
            try:
                actual = digest(scenario)
            except OSError:
                actual = None
            if actual != sha:
                problems[field] = f'the scenario {scenario} does not match its registered digest'
            elif value not in rr.SPECS[field].choices:
                problems[field] = f'{value!r} is not one of the rule\'s values'
            elif len(by_key.get(('kernel', (field, scenario)), [])) != 1:
                problems[field] = f'has {len(by_key.get(("kernel", (field, scenario)), []))} registered kernel_witness tests on {scenario}, not exactly one'
        else:
            problems[field] = f'malformed entry {entry!r}'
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
        self.assertEqual(kernel_witness_problems(_kernel_witnesses(), _declared_landed()), {})

    def test_every_registered_witness_executes(self):
        listed = set(_witness_tests())
        discovered, succeeded, failed, skipped, _ = witness.run_roster(sorted(listed))
        self.assertEqual(sorted(listed - set(discovered)), [], 'listed tests that are not decorated witnesses')
        self.assertEqual((failed, sorted(skipped)), ({}, []))
        self.assertEqual(sorted(succeeded), sorted(discovered))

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


# ---- fixtures for the helper and check tests (functions in this module are their production callables) --------

SELF = 'tests/test_gpu_engine_replay_rule_enrolment.py'
SELF_MODULE = 'tests.test_gpu_engine_replay_rule_enrolment'


def _bind(state):
    """A site function: the bound source for a state (identity of its genuine input)."""
    return dict(state)


def _constant(state):
    return {'source': 1}


def _upstream_charge(rules):
    """An upstream decision: the PP charged to a calling move."""
    return 1 if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0


def _fold_charge(charge, view):
    """A site that folds the upstream decision into the caller's PP."""
    return view['caller_pp'] - charge


def _independent_charge(charge, view):
    """A site that ignores the upstream decision and charges by itself (the reviewer's counterexample)."""
    return view['callee_pp'] - 2


class _Case(unittest.TestCase):
    def runTest(self):
        pass


def _helper(kind, key, outcome, **kw):
    case = _Case()
    return witness._HELPERS[kind](case, key, outcome, **kw) if kw else witness._HELPERS[kind](case, key, outcome)


class WitnessHelperTests(unittest.TestCase):
    """The helpers' own assertions; every counterexample reproduced in review is a negative control."""
    ROOTS = {r: None for r in rr.DESCRIBED_REVISIONS}

    def _invariant(self, **change):
        record = lambda revision, root: (revision, {'source': 2})
        case = witness.RevisionInvariantCase(_bind, record, {'source': 2}, {'source': 3}, {'source': 3})
        return _helper('invariant', (SELF, SELF_MODULE + '._bind'), case._replace(**change), roots=self.ROOTS)

    def test_revision_invariant_accepts_identical_expected_outputs_with_a_positive_control(self):
        self.assertIsNone(self._invariant())

    def test_revision_invariant_refuses_a_constant_function(self):
        with self.assertRaisesRegex(witness.WitnessError, 'not the registered production callable'):
            self._invariant(function=_constant)
        with self.assertRaisesRegex(witness.WitnessError, 'positive control'):
            _helper('invariant', (SELF, SELF_MODULE + '._constant'),
                    witness.RevisionInvariantCase(_constant, lambda r, root: (r, {}), {'source': 1}, {}, {'source': 9}),
                    roots=self.ROOTS)

    def test_revision_invariant_compares_array_outputs_and_takes_several_arguments(self):
        import numpy as np
        record = lambda revision, root: (np.array([1 if revision == rr.DESCRIBED_REVISIONS[0] else 2]), {'source': 2})
        case = witness.RevisionInvariantCase(_bind, record, np.array([2]), {'source': 3}, np.array([3]),
                                             call=lambda fn, x: (fn(x), None), view=lambda out: np.array([out[0]['source']]))
        self.assertIsNone(_helper('invariant', (SELF, SELF_MODULE + '._bind'), case, roots=self.ROOTS))
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            _helper('invariant', (SELF, SELF_MODULE + '._bind'), case._replace(expected=np.array([4])), roots=self.ROOTS)

    def test_a_callable_neither_defined_in_nor_called_by_the_site_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'neither defined in nor called by'):
            _helper('invariant', ('gpu_engine/state.py', SELF_MODULE + '._bind'),
                    witness.RevisionInvariantCase(_bind, lambda r, root: (r, {}), {}, {'a': 1}, {'a': 1}), roots=self.ROOTS)

    def test_revision_invariant_refuses_a_case_that_does_not_discriminate(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not discriminate'):
            self._invariant(record=lambda revision, root: ('same', {'source': 2}))

    def test_revision_invariant_refuses_an_unexpected_output_and_a_still_positive_control(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            self._invariant(expected={'source': 5})
        with self.assertRaisesRegex(witness.WitnessError, 'expects no change'):
            self._invariant(control_expected={'source': 2})

    def test_revision_invariant_reads_the_real_checkouts_only(self):
        saved = {v: os.environ.pop(v, None) for v in witness.ROOT_VARIABLES}
        try:
            record = lambda revision, root: (revision, {'source': 2})
            case = witness.RevisionInvariantCase(_bind, record, {'source': 2}, {'source': 3}, {'source': 3})
            with self.assertRaisesRegex(witness.WitnessError, 'simulator checkout'):
                _helper('invariant', (SELF, SELF_MODULE + '._bind'), case)
        finally:
            for v, value in saved.items():
                if value is not None:
                    os.environ[v] = value

    def _wire(self, site_fn=_fold_charge, dotted='._fold_charge', **change):
        case = witness.WireFoldCase(site_fn, _upstream_charge, lambda up, rules: up(rules),
                                    lambda fn, decision, fixed: fn(decision, fixed), {'caller_pp': 10, 'callee_pp': 10},
                                    {rr.DESCRIBED_REVISIONS[0]: 10, rr.DESCRIBED_REVISIONS[1]: 9})
        key = (SELF, SELF_MODULE + dotted, SELF, SELF_MODULE + '._upstream_charge', 'pressure_extra_pp')
        return _helper('wire', key, case._replace(**change))

    def test_a_wire_fold_following_the_upstream_decision_exactly_is_accepted(self):
        self.assertIsNone(self._wire())

    def test_a_site_charging_independently_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            self._wire(site_fn=_independent_charge, dotted='._independent_charge')

    def test_a_witness_that_never_changes_the_upstream_decision_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not change'):
            self._wire(decide=lambda up, rules: 1)

    def test_a_wire_witness_using_another_callable_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'not the registered production callable'):
            self._wire(upstream_function=_bind)

    def test_activation_is_registered_once_per_field_from_a_witness_module(self):
        saved = dict(witness.ACTIVATION), dict(witness.ACTIVATION_OWNER)
        try:
            witness.ACTIVATION.pop('grudge_source', None)
            witness.ACTIVATION_OWNER.pop('grudge_source', None)
            witness.register_activation('grudge_source', lambda log: True, ('charged',))
            self.assertEqual(witness.ACTIVATION_OWNER['grudge_source'], __name__)
            with self.assertRaisesRegex(witness.WitnessError, 'already registered'):
                witness.register_activation('grudge_source', lambda log: True, ('charged',))
            with self.assertRaisesRegex(witness.WitnessError, 'not a registry field'):
                witness.register_activation('not_a_field', lambda log: True, ('x',))
            with self.assertRaisesRegex(witness.WitnessError, 'non-empty tuple'):
                witness.register_activation('truant_state', lambda log: True, [])
        finally:
            witness.ACTIVATION.clear(); witness.ACTIVATION.update(saved[0])
            witness.ACTIVATION_OWNER.clear(); witness.ACTIVATION_OWNER.update(saved[1])

    def test_kernel_and_census_helpers_refuse_unbound_entries(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not bind'):
            _helper('kernel', ('truant_state', 'no_such_scenario.json'), {})
        with self.assertRaisesRegex(witness.WitnessError, 'does not declare a census'):
            _helper('census', 'truant_state', ((), 'x'))


class KernelWitnessCheckTests(unittest.TestCase):
    """The kernel witness map check: each refusal by name, including the counterexamples reproduced in review."""

    def _all(self, entry):
        return {f: entry for f in rr.FIELD_NAMES}

    def test_every_field_unverified_before_its_part_is_accepted(self):
        self.assertEqual(kernel_witness_problems(self._all((UNVERIFIED, 'part 2')), (), markers={}), {})

    def test_an_unrelated_test_named_for_every_field_is_refused(self):
        problems = kernel_witness_problems(self._all('tests.test_gpu_engine_request_law.TruthTableTests'), (), markers={})
        self.assertEqual(set(problems), set(rr.FIELD_NAMES))
        problems = kernel_witness_problems(self._all('tests.test_gpu_engine_request_law'), (), markers={})
        self.assertEqual(set(problems), set(rr.FIELD_NAMES))

    def test_an_unverified_entry_anywhere_after_its_part_has_landed_is_refused(self):
        problems = kernel_witness_problems(self._all((UNVERIFIED, 'part 3')), ('part 3',), markers={})
        self.assertEqual(set(problems), set(rr.FIELD_NAMES))

    def test_a_missing_or_extra_key_is_refused(self):
        witnesses = self._all((UNVERIFIED, 'part 1'))
        del witnesses['truant_state']
        witnesses['not_a_field'] = (UNVERIFIED, 'part 1')
        problems = kernel_witness_problems(witnesses, (), markers={})
        self.assertEqual(set(problems), {'truant_state', 'not_a_field'})

    def test_a_scenario_entry_needs_its_digest_and_exactly_one_registered_witness(self):
        witnesses = self._all((UNVERIFIED, 'part 1'))
        witnesses['truant_state'] = ('loaf.json', 'a' * 64, 'clock_and_volatile')
        digest = lambda name: 'a' * 64
        self.assertIn('kernel_witness', kernel_witness_problems(witnesses, (), markers={}, digest=digest)['truant_state'])
        markers = {'tests.test_x.T.test_y': ('kernel', ('truant_state', 'loaf.json'))}
        self.assertEqual(kernel_witness_problems(witnesses, (), markers=markers, digest=digest), {})
        self.assertIn('digest', kernel_witness_problems(witnesses, (), markers=markers, digest=lambda n: 'b' * 64)['truant_state'])

    def test_a_census_is_only_for_an_unreachable_rule_with_its_registered_test(self):
        witnesses = self._all((UNVERIFIED, 'part 1'))
        witnesses['grudge_source'] = ('census', 'tests.test_x.T.test_census', 'c' * 64)
        self.assertIn('kernel_census', kernel_witness_problems(witnesses, (), markers={})['grudge_source'])
        markers = {'tests.test_x.T.test_census': ('census', 'grudge_source')}
        self.assertEqual(kernel_witness_problems(witnesses, (), markers=markers), {})
        witnesses['truant_state'] = ('census', 'tests.test_x.T.test_census', 'c' * 64)
        self.assertIn('cannot reach', kernel_witness_problems(witnesses, (), markers=markers)['truant_state'])


class LandedSiteTests(unittest.TestCase):
    """Wire folds and revision-invariant sites at a landed required site: each refusal by name."""
    LAW = 'tests.test_gpu_engine_request_law.TruthTableTests'
    SITE = ('pressure_extra_pp', 'gpu_engine/site.py')
    UP = ('pressure_extra_pp', 'gpu_engine/upstream.py')
    WITNESS = 'tests.test_x.T.test_fold'
    CLEAN = 'def fold(view, charge):\n    return view.caller_pp - charge\n'

    def _markers(self, site='gpu_engine/site.py', upstream='gpu_engine/upstream.py', field='pressure_extra_pp'):
        return {self.WITNESS: ('wire', (site, 'gpu_engine.site.fold', upstream, 'gpu_engine.upstream.decide', field))}

    def _problem(self, row, hand=None, enrolled=None, text=None, markers=None):
        hand = dict({self.UP: (READS, 'reads the registry for the charge', self.LAW)} if hand is None else hand)
        hand[self.SITE] = row
        enrolled = {self.SITE, self.UP} if enrolled is None else enrolled
        return landed_site_problem(self.SITE, row, hand, enrolled, lambda path: self.CLEAN if text is None else text,
                                   markers=self._markers() if markers is None else markers)

    def _wire(self, **kw):
        return self._problem((WIRE, 'folds the upstream charge into the caller', self.UP[1], self.WITNESS), **kw)

    def test_a_site_reading_the_law_and_a_witnessed_wire_fold_are_accepted(self):
        self.assertIsNone(self._problem((READS, 'reads the registry for the charge', self.LAW)))
        self.assertIsNone(self._wire())

    def test_a_wire_fold_naming_nothing_or_no_witness_is_refused(self):
        self.assertIn('names nothing', self._problem((WIRE, 'folds the upstream charge into the caller')))
        self.assertIn('names nothing', self._problem((WIRE, 'folds the upstream charge', self.UP[1])))
        self.assertIn('not a registered wire-fold witness', self._wire(markers={}))

    def test_an_independent_charge_naming_an_unrelated_reader_is_refused(self):
        # The reviewer's counterexample: a site charging by itself names an enrolled Pressure reader with no
        # witness showing that reader's decision reaching it.
        text = "def fold(view):\n    return view.callee_pp - 2\n"
        self.assertIn('not a registered wire-fold witness', self._wire(text=text, markers={}))

    def test_a_witness_for_another_site_upstream_or_field_is_refused(self):
        for markers in (self._markers(site='gpu_engine/other.py'), self._markers(upstream='gpu_engine/other.py'),
                        self._markers(field='truant_state')):
            self.assertIn('not this site and upstream', self._wire(markers=markers))

    def test_a_wire_fold_of_a_non_reader_or_unenrolled_module_is_refused(self):
        hand = {self.UP: (WIRE, 'folds something else entirely', 'gpu_engine/x.py', self.WITNESS)}
        self.assertIn("'wire fold, no rule of its own'", self._wire(hand=hand))
        self.assertIn('not an enrolled', self._wire(enrolled={self.SITE}))

    def test_a_value_producing_revision_branch_is_refused(self):
        # The reviewer's counterexample: a branch on the successor revision that returns a constant.
        text = ("def fold(view, showdown_revision):\n    if showdown_revision == "
                "'24c80eefdadc02bbcac1d3a3e69c9f89dad244f7':\n        return 2\n    return 1\n")
        self.assertIn('rule of its own', self._wire(text=text))
        self.assertIn('rule of its own', self._wire(text="CHOICE = 'charged_to_called_move'\n"))

    def test_any_other_kind_is_refused(self):
        self.assertIn('must read the registry', self._problem((AUDIT, 'an audit of the charge stream')))


class RevisionInvariantSiteTests(unittest.TestCase):
    PAIR = EXPECTED_REVISION_INVARIANT_ROWS[0]
    WITNESS = 'tests.test_x.T.test_invariant'
    CLEAN = 'def bind(state, source):\n    return state if source is None else state\n'

    def _problem(self, row, text=None, registered=EXPECTED_REVISION_INVARIANT_ROWS, markers=None):
        markers = {self.WITNESS: ('invariant', (self.PAIR[1], 'gpu_engine.x.bind'))} if markers is None else markers
        return invariant_site_problem(self.PAIR, row, lambda path: self.CLEAN if text is None else text,
                                      registered=registered, markers=markers)

    def test_the_registered_rows_are_exactly_the_reviewed_two(self):
        self.assertEqual(_revision_invariant_rows(), EXPECTED_REVISION_INVARIANT_ROWS)

    def test_both_wire_shapes_are_well_formed_rows(self):
        self.assertEqual(hand_problems((WIRE, 'binds identically at both revisions', self.WITNESS)), [])
        self.assertEqual(hand_problems((WIRE, 'folds the upstream charge', 'gpu_engine/up.py', self.WITNESS)), [])
        self.assertTrue(hand_problems((WIRE, 'folds the upstream charge', 'gpu_engine/up.py')))
        self.assertTrue(hand_problems((WIRE, 'folds the upstream charge', 'upstream', self.WITNESS)))

    def test_a_registered_site_with_its_witness_is_accepted(self):
        self.assertIsNone(self._problem((WIRE, 'binds identically at both revisions', self.WITNESS)))

    def test_a_row_outside_the_list_a_missing_or_foreign_witness_is_refused(self):
        row = (WIRE, 'binds identically at both revisions', self.WITNESS)
        self.assertIn('not a registered', self._problem(row, registered=()))
        self.assertIn('not a registered revision-invariant witness', self._problem(row, markers={}))
        # The reviewer's counterexample: an undecorated helper method named as the witness.
        self.assertIn('not a registered revision-invariant witness',
                      self._problem((WIRE, 'binds identically', 'tests.test_x.T._witness_example'), markers={}))
        foreign = {self.WITNESS: ('invariant', ('gpu_engine/other.py', 'gpu_engine.other.bind'))}
        self.assertIn('not this site', self._problem(row, markers=foreign))

    def test_a_revision_branch_or_a_rule_constant_is_refused(self):
        row = (WIRE, 'binds identically at both revisions', self.WITNESS)
        branch = ("def bind(state, revision):\n    if revision == '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7':\n"
                  "        return 2\n    return 1\n")
        self.assertIn('rule of its own', self._problem(row, text=branch))
        self.assertIn('rule of its own', self._problem(row, text="CLEANUP = 'next_update'\n"))


class GuardTests(unittest.TestCase):
    """The structural guard's seeded negatives and positive controls."""

    def test_positive_control_accessor_branch_and_identity_refusal(self):
        self.assertEqual(rs.guard(GUARD_CLEAN), [])

    def test_a_branch_on_a_revision_is_found(self):
        text = "def f(x):\n    if simulator_revision == '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7':\n        return x + 1\n    return x\n"
        self.assertTrue(rs.guard(text))

    def test_a_branch_returning_a_value_on_a_revision_is_found(self):
        # The reviewer's counterexample: a constant return is a value, not a refusal.
        text = ("def f(showdown_revision):\n    if showdown_revision == '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7':\n"
                "        return 2\n    return 1\n")
        self.assertTrue(rs.guard(text))
        self.assertTrue(rs.guard("def f(showdown_revision):\n    if showdown_revision == CHAMPION_REVISION:\n        return None\n"))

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
