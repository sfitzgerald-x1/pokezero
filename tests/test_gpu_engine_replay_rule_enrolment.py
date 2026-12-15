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
import collections
import functools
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
PROJECTION = 'revision-invariant projection'
APRIL_GUARDED = 'april-only guarded reconstruction'
HAND_KINDS = (IDENTITY, ENGINE, AUDIT, UNRELATED, PENDING, READS, WIRE, PROJECTION, APRIL_GUARDED)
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
        # A wire fold (or engine-global fold): the upstream module (a path) and its witness test (an id).
        if (type(row[2]) is not str or not row[2].endswith(('.py', '.js', '.mjs', '.cjs'))
                or type(row[3]) is not str or not row[3].startswith('tests.test_')):
            return ['a wire fold names its upstream module by path and its witness test by id']
    elif kind in (PROJECTION, APRIL_GUARDED):
        if len(row) != 3 or type(row[2]) is not str or not row[2].startswith('tests.test_'):
            return [f'a {kind} row names its witness test by id']
    elif len(row) != 2:
        return ['a hand row gives one reason']
    reason = row[1] if kind in (READS, WIRE, PROJECTION, APRIL_GUARDED) else row[-1]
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


def landed_site_problem(pair, row, hand, enrolled, read, markers=None, kernel_witnesses=None):
    """Why a required site whose part has landed is not acceptable, or None.

    Accepted: 'reads the registry or the law' naming an existing witness test; a registered revision-invariant row
    (invariant_site_problem); a registered revision-invariant projection row (projection_site_problem); a registered
    April-only guarded reconstruction row (april_guarded_site_problem); or a wire / engine-global fold
    (WIRE, reason, upstream module, witness test) where
    (i) the upstream module is enrolled under the same key as reading the law with an existing witness test;
    (ii) the site has no revision branch, no rule comparison and no rule value constant of its own; and
    (iii) the witness test is a registered wire_fold_witness (or, for ENGINE_GLOBAL_ROWS, an
         engine_global_fold_witness with a verified December kernel witness for the field)."""
    markers = witness_markers() if markers is None else markers
    if row is not None and row[0] == READS:
        return None if (len(row) == 3 and _test_exists(row[2])) else 'reads the law but names no existing witness test'
    if row is not None and row[0] == PROJECTION:
        return projection_site_problem(pair, row, read, markers=markers)
    if row is not None and row[0] == APRIL_GUARDED:
        return april_guarded_site_problem(pair, row, read, markers=markers)
    if row is None or row[0] != WIRE:
        return 'the site must read the registry or the law, or use an accepted closed fold/projection/guarded form'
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
    if marker is None or marker[0] not in ('wire', 'engine_global'):
        return f'names {test}, which is not a registered wire-fold or engine-global witness'
    if marker[0] == 'engine_global':
        if pair not in _engine_global_rows():
            return 'is not a registered engine-global row (a reviewed change to ENGINE_GLOBAL_ROWS)'
        kw = _kernel_witnesses() if kernel_witnesses is None else kernel_witnesses
        entry = kw.get(pair[0])
        if entry is None or (type(entry) is tuple and len(entry) >= 1 and entry[0] == UNVERIFIED):
            return f'an engine-global row requires a verified December kernel witness for {pair[0]}'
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

# Wire-fold rows allowed the non-raising production-route mode. A change to this list is a reviewed change.
EXPECTED_WIRE_ROUTE_ROWS = (
    ('knocked_off_item', 'gpu_engine/public_belief_features.py'),
    ('knocked_off_item', 'gpu_engine/v4_encoder.py'),
    ('pressure_extra_pp', 'gpu_engine/phase_d_transform.py'),
    ('sleep_skipped_time_refund', 'gpu_engine/phase_d_constructor_rules.py'),
)

# Required sites accepted under the engine-global disposition. A change to this list is a reviewed change.
EXPECTED_ENGINE_GLOBAL_ROWS = (
    ('knocked_off_item', 'gpu_engine/engine_device_observation.py'),
)

# Required sites accepted as a reviewed revision-invariant projection. A change to this list is a reviewed change.
EXPECTED_REVISION_INVARIANT_PROJECTION_ROWS = (
    ('sleep_skipped_time_refund', 'src/pokezero/showdown.py'),
)

# Required sites accepted as an April-only guarded reconstruction. A change to this list is a reviewed change.
EXPECTED_APRIL_ONLY_GUARDED_ROWS = (
    ('sleep_skipped_time_refund', 'src/pokezero/mcts_eval/reference_sleep.py'),
)


def projection_site_problem(pair, row, read, registered=None, markers=None):
    """Why a revision-invariant projection required site is not acceptable, or None."""
    registered = _projection_rows() if registered is None else registered
    markers = witness_markers() if markers is None else markers
    if pair not in registered:
        return 'is not a registered revision-invariant projection row (a reviewed change to REVISION_INVARIANT_PROJECTION_ROWS)'
    if len(row) != 3 or type(row[2]) is not str or not row[2].startswith('tests.test_'):
        return 'a revision-invariant projection row names its witness test by id'
    test = row[2]
    marker = markers.get(test)
    if marker is None or marker[0] != 'invariant_projection':
        return f'names {test}, which is not a registered revision-invariant projection witness'
    site, _, field = marker[1]
    if (field, site) != pair:
        return f'names {test}, which witnesses {(field, site)}, not this site'
    own = _rule_of_its_own(pair[1], read)
    if own:
        return f'a revision-invariant projection site has a rule of its own: {own}'
    return None


def april_guarded_site_problem(pair, row, read, registered=None, markers=None):
    """Why an April-only guarded reconstruction required site is not acceptable, or None."""
    registered = _april_guarded_rows() if registered is None else registered
    markers = witness_markers() if markers is None else markers
    if pair not in registered:
        return 'is not a registered April-only guarded row (a reviewed change to APRIL_ONLY_GUARDED_ROWS)'
    if len(row) != 3 or type(row[2]) is not str or not row[2].startswith('tests.test_'):
        return 'an April-only guarded row names its witness test by id'
    test = row[2]
    marker = markers.get(test)
    if marker is None or marker[0] != 'april_guarded':
        return f'names {test}, which is not a registered April-only guarded witness'
    site, _, field = marker[1]
    if (field, site) != pair:
        return f'names {test}, which witnesses {(field, site)}, not this site'
    own = _rule_of_its_own(pair[1], read)
    if own:
        return f'an April-only guarded site has a rule of its own: {own}'
    return None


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


# The wire-fold rows allowed a named refusal at one revision. A change to this list is a reviewed change.
EXPECTED_RAISING_WIRE_ROWS = (
    ('truant_state', 'gpu_engine/phase_d_protocol_world.py'),
)

# The fields allowed a coincident disposition. A change to this list is a reviewed change.
EXPECTED_COINCIDENT_FIELDS = ('phazing_switch_in',)


UNVERIFIED = 'P-kernel, unverified'


def kernel_witness_problems(witnesses, landed, markers=None, digest=None):
    """{field: problem} for the kernel witness map. Its keys are exactly the registry's fields. An entry is
    (scenario, sha256, value) bound to a registered kernel_witness test for that field and scenario;
    ('census', source path, sha256) for a rule the admitted format cannot reach, bound to a registered
    kernel_census test on that source; or ('P-kernel, unverified', part) while that part has not landed."""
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
            elif len(by_key.get(('census', (field, entry[1])), [])) != 1:
                problems[field] = f'has no single registered kernel_census test on the source {entry[1]}'
        elif type(entry) is tuple and len(entry) == 3 and entry[0] == 'coincident':
            if field not in _coincident_fields():
                problems[field] = 'a coincident disposition is only for a field in COINCIDENT_FIELDS'
            elif len(by_key.get(('coincident', (field, entry[1])), [])) != 1:
                problems[field] = f'has no single registered kernel_coincident test on the proof {entry[1]}'
        elif (type(entry) is tuple and len(entry) == 3 and all(type(x) is str for x in entry[:2])
              and entry[0] not in ('census', 'coincident')):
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


def _freeze_obligations():
    from tests import replay_rule_enrolment
    return dict(getattr(replay_rule_enrolment, 'FREEZE_OBLIGATIONS', {}))


def freeze_obligation_problems(obligations, landed):
    """{name: problem}: each obligation is (owning part, what it requires), and is refused once that part has landed."""
    problems = {}
    for name, entry in obligations.items():
        if type(name) is not str or not name.strip():
            problems[name] = 'an obligation is named'
        elif not (type(entry) is tuple and len(entry) == 2 and entry[0] in PARTS and type(entry[1]) is str
                  and len(entry[1].strip()) >= 12):
            problems[name] = f'malformed obligation {entry!r}: (owning part, what it requires)'
        elif entry[0] in landed:
            problems[name] = f'{entry[0]} has landed with this obligation open: {entry[1]}'
    return problems


def _coincident_fields():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'COINCIDENT_FIELDS', ()))


def _kernel_witnesses():
    from tests import replay_rule_enrolment
    return dict(getattr(replay_rule_enrolment, 'KERNEL_WITNESSES', {}))


def _revision_invariant_rows():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'REVISION_INVARIANT_ROWS', ()))


def _wire_route_rows():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'WIRE_ROUTE_ROWS', ()))


def _engine_global_rows():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'ENGINE_GLOBAL_ROWS', ()))


def _projection_rows():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'REVISION_INVARIANT_PROJECTION_ROWS', ()))


def _april_guarded_rows():
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'APRIL_ONLY_GUARDED_ROWS', ()))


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

    def test_freeze_obligations_are_owned_and_cleared_when_their_part_lands(self):
        self.assertEqual(freeze_obligation_problems(_freeze_obligations(), _declared_landed()), {})

    def test_every_registered_witness_executes(self):
        # Listed, discovered and freshly successful ids are equal; any failure, error, skip, expected failure,
        # unexpected success or duplicate is refused.
        listed = list(_witness_tests())
        discovered, succeeded, problems = witness.run_roster(listed)
        self.assertEqual(problems, {})
        self.assertEqual(sorted(set(listed)), sorted(discovered), 'listed tests that are not decorated witnesses')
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

    def test_no_ungated_reference_sleep_restoration_consumers(self):
        self.assertEqual(rs.reference_sleep_consumer_problems(), {})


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
FIELD = 'spikes_ko_replacement'
PROVENANCE = {'tool': 'recorded from the simulator'}


def _witness_runner(count):
    """An engine entry point: the queue it builds from its inputs alone."""
    return {'queued': count > 0, 'count': count}


def _truth_runner(*args, **kwargs):
    """A counterexample: a runner that returns a fixed outcome whatever its inputs."""
    return {'queued': True, 'count': 1}


def _witness_observe(result):
    return {'queued': result['queued']}


def _constant_observe(result):
    return {'queued': True}


def _observe_unless_idle(result):
    """A counterexample: an observation that reports nothing on an idle step."""
    return {'queued': result['queued']} if result['count'] else {}


def _fires(log):
    return any(line.startswith('|replace|') for line in log)


def _always(log):
    return True


def _empty_rows(source):
    """A counterexample: a query that returns one empty row on any source with moves."""
    return [{}] if source['moves'] else []


def _array_one_observe(result):
    """A counterexample: a constant observation as a numeric array."""
    import numpy as np
    return {'queued': np.array(1)}


def _int_key_site(charge, view):
    """A counterexample: the site keys its output by a seat index where an owner flag is expected."""
    return {1: view['caller_pp'] - charge}


def _empty_extras_site(charge, view):
    """A counterexample: an empty extras array whose trailing dimension differs from the expected one."""
    import numpy as np
    return {'pp': view['caller_pp'] - charge, 'extras': np.empty((0, 4))}


def _empty_rows_site(charge, view):
    """A counterexample: an output of shape (2 + charge, 0); the revisions differ in shape but no element exists."""
    import numpy as np
    return np.zeros((2 + charge, 0), dtype=np.int32)


def _masked_site(charge, view):
    """A counterexample: a masked output, whose mask conversion would silently drop."""
    import numpy as np
    return np.ma.array([view['caller_pp'] - charge], mask=[True])


def _raw_observe(result):
    return {'queued': result['queued']}


def _empty_runner(count):
    return {'queued': [], 'count': count}


def _constant_array_site(charge, view):
    """A counterexample: an independent constant numeric output."""
    import numpy as np
    return np.array([1])


def _refuses_on_champion(*, replay_rules):
    """An upstream that refuses under the champion's rule and returns otherwise."""
    if replay_rules.pressure_extra_pp == rr.described_rules(rr.CHAMPION_REVISION).pressure_extra_pp:
        raise ValueError('the source is ambiguous')
    return 1


def _site_two_calls(payload):
    """A counterexample: at the successor, one call with the successor's record that returns, then one with the
    champion's record that raises the expected refusal. At the champion it catches the refusal and returns."""
    if payload['revision'] == rr.CHAMPION_REVISION:
        try:
            _refuses_on_champion(replay_rules=rr.described_rules(rr.CHAMPION_REVISION))
        except ValueError:
            return payload['value'] - 1
    _refuses_on_champion(replay_rules=rr.described_rules(payload['revision']))
    return payload['value'] - _refuses_on_champion(replay_rules=rr.described_rules(rr.CHAMPION_REVISION))


def _census_rows(source):
    return [move for move in source['moves'] if move == 'grudge']


def _bind_source(state, source=None):
    """A site function with array output and a keyword argument."""
    import numpy as np
    return np.array([state, 0 if source is None else source])


def _constant_bind(state, source=None):
    import numpy as np
    return np.array([2, 1])


_aliased_bind = _bind_source


def _build_bind(inputs):
    return {'args': [inputs['state']], 'kwargs': {'source': inputs['source']}}


def _view_list(output):
    return [int(x) for x in output]


def _upstream_charge(rules):
    """An upstream decision: the PP charged to a calling move."""
    return 1 if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0


def _constant_upstream(rules):
    return 1


def _refusing_upstream(rules):
    """An upstream that refuses at the revision whose rule differs from the champion's."""
    if rules.pressure_extra_pp != rr.described_rules(rr.CHAMPION_REVISION).pressure_extra_pp:
        raise ValueError('the source is ambiguous')
    return 1


def _wrong_type_refusal(rules):
    if rules.pressure_extra_pp != rr.described_rules(rr.CHAMPION_REVISION).pressure_extra_pp:
        raise KeyError('the source is ambiguous')
    return 1


def _always_refusing(rules):
    raise ValueError('the source is ambiguous')


def _refusing_named(*, replay_rules):
    """An upstream decision taking its record as replay_rules, refusing at the successor's rule."""
    return _refusing_upstream(replay_rules)


def _site_entry(payload):
    """A site entry that reads the revision from its input; the decision flows internally from the upstream."""
    return payload['value'] - _refusing_named(replay_rules=rr.described_rules(payload['revision']))


def _site_shortcut(payload):
    """A counterexample: a site that reproduces the refusal without reaching the upstream."""
    rules = rr.described_rules(payload['revision'])
    if rules.pressure_extra_pp != rr.described_rules(rr.CHAMPION_REVISION).pressure_extra_pp:
        raise ValueError('the source is ambiguous')
    return payload['value'] - 1


def _upstream_by_rule(*, replay_rules):
    """An upstream that returns 1 under the champion's rule and 2 otherwise, never refusing."""
    return 1 if replay_rules.pressure_extra_pp == rr.described_rules(rr.CHAMPION_REVISION).pressure_extra_pp else 2


def _site_raises_itself(payload):
    """A counterexample: the upstream returns, and the site raises the expected refusal by itself."""
    charge = _upstream_by_rule(replay_rules=rr.described_rules(payload['revision']))
    if payload['revision'] != rr.CHAMPION_REVISION:
        raise ValueError('the source is ambiguous')
    return payload['value'] - charge


def _site_value_only(payload):
    return payload['value'] - _upstream_by_rule(replay_rules=rr.described_rules(payload['revision']))


def _raising_view(output):
    """A counterexample: a view that raises the expected refusal itself on the successor's output."""
    successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
    if output in (8, 10 - _upstream_charge(rr.described_rules(successor))):
        raise ValueError('the source is ambiguous')
    return output


def _raising_view_on_successor(output):
    """A counterexample: a view that raises the expected refusal itself on the successor's end-to-end output."""
    if output == 8:
        raise ValueError('the source is ambiguous')
    return output


def _build_entry(inputs):
    return {'args': [inputs]}


def _build_wrong_revision(inputs):
    """A counterexample: a builder that sets the champion's revision whatever was recorded."""
    return {'args': [dict(inputs, revision=rr.CHAMPION_REVISION)]}


def _upstream_charge_named(*, replay_rules):
    """An upstream taking its record under another keyword."""
    return _upstream_charge(replay_rules)


def _fold_charge(charge, view):
    """A site that folds the upstream decision into the caller's PP."""
    return view['caller_pp'] - charge


def _independent_charge(charge, view):
    """A counterexample: a site that ignores the upstream decision and charges by itself."""
    return view['callee_pp'] - 2


def _same_value(output):
    return output


class _Isolated(unittest.TestCase):
    """Each helper test starts with no registrations and its own scenario and source directories."""

    def setUp(self):
        import tempfile
        from unittest import mock
        self._saved = dict(witness._BINDINGS), dict(witness._NAME_KIND), set(witness.EXECUTED)
        witness._BINDINGS.clear()
        witness._NAME_KIND.clear()
        self.dir = Path(tempfile.mkdtemp())
        for target, value in ((witness, ('SCENARIO_DIR', self.dir)), (witness, ('SOURCE_ROOT', self.dir))):
            patcher = mock.patch.object(target, value[0], value[1])
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        import shutil
        witness._BINDINGS.clear(); witness._BINDINGS.update(self._saved[0])
        witness._NAME_KIND.clear(); witness._NAME_KIND.update(self._saved[1])
        witness.EXECUTED.clear(); witness.EXECUTED.update(self._saved[2])
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, name, data):
        text = json.dumps(data, sort_keys=True)
        (self.dir / name).write_text(text)
        import hashlib
        return hashlib.sha256(text.encode()).hexdigest()

    def kernel_scenario(self, name, count, queued, log, field=FIELD, revision=None):
        revision = rr.ENGINE_REVISION if revision is None else revision
        return self.write(name, {'field': field, 'value': getattr(rr.engine_rules(), FIELD), 'revision': revision,
                                 'provenance': dict(PROVENANCE, revision=revision),
                                 'inputs': {'args': [count]}, 'log': log, 'outcome': {'queued': queued}})


class RegistrationTests(_Isolated):
    def test_a_binding_is_unique_by_kind_owner_and_name_and_never_reused_under_another_kind(self):
        witness.register_runner(FIELD, 'run', _witness_runner)
        with self.assertRaisesRegex(witness.WitnessError, 'already registered'):
            witness.register_runner(FIELD, 'run', _witness_runner)
        with self.assertRaisesRegex(witness.WitnessError, 'already bound as a runner'):
            witness.register_view(SELF, 'run', _view_list)

    def test_a_lambda_a_nested_function_or_an_unknown_field_is_refused(self):
        def nested(count):
            return count
        with self.assertRaisesRegex(witness.WitnessError, 'module-level function'):
            witness.register_runner(FIELD, 'run', lambda count: count)
        with self.assertRaisesRegex(witness.WitnessError, 'module-level function'):
            witness.register_runner(FIELD, 'run', nested)
        with self.assertRaisesRegex(witness.WitnessError, 'not a registry field'):
            witness.register_runner('not_a_field', 'run', _witness_runner)

    def test_activation_runs_its_controls_at_registration(self):
        on = self.kernel_scenario('on.json', 2, True, ['|replace|p2a'])
        off = self.kernel_scenario('off.json', 0, False, ['|switch|p2a'])
        witness.register_activation(FIELD, 'fires', _fires, activating='on.json', activating_sha256=on,
                                    inactive='off.json', inactive_sha256=off)
        # A counterexample: a predicate that holds on any log, the empty log included.
        with self.assertRaisesRegex(witness.WitnessError, 'near-miss'):
            witness.register_activation(FIELD, 'always', _always, activating='on.json', activating_sha256=on,
                                        inactive='off.json', inactive_sha256=off)
        with self.assertRaisesRegex(witness.WitnessError, 'sha256'):
            witness.register_activation(FIELD, 'fires2', _fires, activating='on.json', activating_sha256='0' * 64,
                                        inactive='off.json', inactive_sha256=off)
        empty = self.kernel_scenario('empty.json', 0, False, [])
        with self.assertRaisesRegex(witness.WitnessError, 'with a log'):
            witness.register_activation(FIELD, 'fires3', _fires, activating='on.json', activating_sha256=on,
                                        inactive='empty.json', inactive_sha256=empty)

    def test_an_observation_names_its_keys(self):
        control = self.kernel_scenario('control.json', 0, False, ['|switch|p2a'])
        with self.assertRaisesRegex(witness.WitnessError, 'non-empty tuple'):
            witness.register_observation(FIELD, 'obs', _witness_observe, keys=(), control='control.json',
                                         control_sha256=control)

    def test_witness_data_carrying_a_callable_at_any_depth_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'must not contain a callable'):
            witness.kernel_witness(FIELD, scenario='s.json', sha256='0' * 64, runner=_witness_runner, observe='o',
                                   activation='a')
        with self.assertRaisesRegex(witness.WitnessError, 'must not contain a callable'):
            witness.wire_fold_witness(SELF, callable='x', upstream=SELF, upstream_callable='y', field=FIELD,
                                      decision=0, view='v', expected={}, kwargs={'nested': [_fold_charge]})

    def test_a_production_callable_is_named_where_it_is_defined(self):
        self.assertIs(witness.production(SELF_MODULE + '._bind_source'), _bind_source)
        with self.assertRaisesRegex(witness.WitnessError, 'alias'):
            witness.production(SELF_MODULE + '._aliased_bind')


class _KernelFixture(_Isolated):
    def setUp(self):
        super().setUp()
        from unittest import mock
        self.sha = self.kernel_scenario('witness.json', 2, True, ['|replace|p2a'])
        self.control = self.kernel_scenario('control.json', 0, False, ['|switch|p2a'])
        from tests import replay_rule_enrolment as table
        value = getattr(rr.engine_rules(), FIELD)
        patcher = mock.patch.dict(table.KERNEL_WITNESSES, {FIELD: ('witness.json', self.sha, value)})
        patcher.start()
        self.addCleanup(patcher.stop)
        witness.register_activation(FIELD, 'fires', _fires, activating='witness.json', activating_sha256=self.sha,
                                    inactive='control.json', inactive_sha256=self.control)
        witness.register_runner(FIELD, 'run', _witness_runner)
        witness.register_runner(FIELD, 'truth', _truth_runner)
        witness.register_observation(FIELD, 'obs', _witness_observe, keys=('queued',), control='control.json',
                                     control_sha256=self.control)
        witness.register_observation(FIELD, 'constant', _constant_observe, keys=('queued',), control='control.json',
                                     control_sha256=self.control)

    def kernel_data(self, **change):
        data = dict(field=FIELD, scenario='witness.json', sha256=self.sha, runner='run', observe='obs',
                    activation='fires')
        data.update(change)
        return data

    def kernel(self, **change):
        return witness._kernel(**self.kernel_data(**change))


class KernelHelperTests(_KernelFixture):
    def test_the_engine_reproducing_the_recorded_outcome_is_accepted(self):
        self.assertIsNone(self.kernel())

    def test_a_runner_returning_a_fixed_outcome_is_refused(self):
        # A counterexample: the runner never sees the recorded truth, so a fixed result fails the control.
        with self.assertRaisesRegex(witness.WitnessError, 'control'):
            self.kernel(runner='truth')

    def test_a_constant_observation_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'control'):
            self.kernel(observe='constant')

    def test_a_log_where_the_rule_did_not_fire_is_refused(self):
        sha = self.kernel_scenario('quiet.json', 2, True, [])
        from unittest import mock
        from tests import replay_rule_enrolment as table
        with mock.patch.dict(table.KERNEL_WITNESSES, {FIELD: ('quiet.json', sha, getattr(rr.engine_rules(), FIELD))}):
            with self.assertRaisesRegex(witness.WitnessError, 'firing'):
                self.kernel(scenario='quiet.json', sha256=sha)

    def test_a_scenario_for_another_rule_or_revision_or_digest_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not bind'):
            self.kernel(sha256='0' * 64)
        from unittest import mock
        from tests import replay_rule_enrolment as table
        value = getattr(rr.engine_rules(), FIELD)
        other = self.kernel_scenario('other.json', 2, True, ['|replace|p2a'], field='truant_state')
        with mock.patch.dict(table.KERNEL_WITNESSES, {FIELD: ('other.json', other, value)}):
            with self.assertRaisesRegex(witness.WitnessError, 'recorded for'):
                self.kernel(scenario='other.json', sha256=other)
        stale = [r for r in rr.DESCRIBED_REVISIONS if r != rr.ENGINE_REVISION][0]
        moved = self.kernel_scenario('moved.json', 2, True, ['|replace|p2a'], revision=stale)
        with mock.patch.dict(table.KERNEL_WITNESSES, {FIELD: ('moved.json', moved, value)}):
            with self.assertRaisesRegex(witness.WitnessError, 'recorded from the'):
                self.kernel(scenario='moved.json', sha256=moved)

    def test_an_unregistered_name_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'no runner named'):
            self.kernel(runner='missing')

    def test_a_numeric_array_does_not_equal_a_recorded_bool(self):
        # A counterexample: a constant runner and a constant numeric-array observation, recorded True against a
        # control recorded 1.
        control = self.write('int_control.json', {'field': FIELD, 'inputs': {'args': [0]}, 'outcome': {'queued': 1}})
        witness.register_observation(FIELD, 'array_one', _array_one_observe, keys=('queued',),
                                     control='int_control.json', control_sha256=control)
        with self.assertRaisesRegex(witness.WitnessError, 'the engine gives'):
            self.kernel(runner='truth', observe='array_one')

    def test_an_observation_control_missing_its_keys_on_both_sides_is_refused(self):
        # A counterexample: an empty observed and an empty recorded control outcome compared equal.
        empty = self.write('empty_control.json', {'field': FIELD, 'inputs': {'args': [0]}, 'outcome': {}})
        witness.register_observation(FIELD, 'partial', _observe_unless_idle, keys=('queued',),
                                     control='empty_control.json', control_sha256=empty)
        with self.assertRaisesRegex(witness.WitnessError, 'lacks queued'):
            self.kernel(observe='partial')

    def test_an_observation_control_that_does_not_discriminate_is_refused(self):
        twin = self.kernel_scenario('twin.json', 5, True, ['|replace|p2a'])
        witness.register_observation(FIELD, 'twin', _witness_observe, keys=('queued',), control='twin.json',
                                     control_sha256=twin)
        with self.assertRaisesRegex(witness.WitnessError, 'does not discriminate'):
            self.kernel(observe='twin')


class CensusHelperTests(_Isolated):
    def setUp(self):
        super().setUp()
        from unittest import mock
        from tests import replay_rule_enrolment as table
        self.positive = self.write('reaches.json', {'moves': ['tackle', 'grudge']})
        self.source = self.write('admitted.json', {'moves': ['tackle']})
        patcher = mock.patch.dict(table.KERNEL_WITNESSES, {'grudge_source': ('census', 'admitted.json', self.source)})
        patcher.start()
        self.addCleanup(patcher.stop)
        witness.register_census_query('grudge_source', 'moves', _census_rows, positive='reaches.json',
                                      positive_sha256=self.positive, expected_row='grudge')

    def test_a_source_that_cannot_reach_the_rule_is_accepted(self):
        self.assertIsNone(witness._census('grudge_source', 'admitted.json', self.source, 'moves'))

    def test_a_changed_or_reaching_source_is_refused(self):
        self.write('admitted.json', {'moves': ['tackle', 'grudge']})
        with self.assertRaisesRegex(witness.WitnessError, 'changed'):
            witness._census('grudge_source', 'admitted.json', self.source, 'moves')
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self.write('reaching.json', {'moves': ['grudge']})
        with mock.patch.dict(table.KERNEL_WITNESSES, {'grudge_source': ('census', 'reaching.json', sha)}):
            with self.assertRaisesRegex(witness.WitnessError, 'can reach'):
                witness._census('grudge_source', 'reaching.json', sha, 'moves')

    def test_a_query_that_misses_its_expected_row_is_refused_at_registration(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not find'):
            witness.register_census_query('grudge_source', 'moves2', _census_rows, positive='admitted.json',
                                          positive_sha256=self.source, expected_row='grudge')

    def test_a_census_the_map_does_not_declare_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not declare'):
            witness._census('grudge_source', 'reaches.json', self.positive, 'moves')


PHAZE = 'phazing_switch_in'


def _phaze_runner(slot):
    return {'active': slot, 'pp': 10}


def _phaze_observe(result):
    return {'active': result['active'], 'pp': result['pp']}


class CoincidentHelperTests(_Isolated):
    def setUp(self):
        super().setUp()
        from unittest import mock
        from tests import replay_rule_enrolment as table
        self.successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        self.roots = {}
        for r in rr.DESCRIBED_REVISIONS:
            root = self.dir / r[:8]
            root.mkdir()
            (root / 'moves.ts').write_text(f'drag at {r[:8]}')
            self.roots[r] = root
        (self.roots[rr.ENGINE_REVISION] / 'formats.ts').write_text("{name: '[Gen 3] Random Battle'},\n{name: '[Gen 3] OU'}")
        self.sources = {r: {'moves.ts': self.digest(self.roots[r] / 'moves.ts')} for r in rr.DESCRIBED_REVISIONS}
        self.format = {'id': table.ADMITTED_FORMAT, 'source': 'formats.ts',
                       'sha256': self.digest(self.roots[rr.ENGINE_REVISION] / 'formats.ts')}
        (self.dir / 'proof.md').write_text('the drag path is the same at both revisions')
        self.proof = self.digest(self.dir / 'proof.md')
        self.case = self.both('case.json', PHAZE, {'active': 2, 'pp': 10}, {'active': 2, 'pp': 10}, [2])
        self.control = self.both('control.json', 'knocked_off_item', {'active': 2, 'pp': 9}, {'active': 2, 'pp': 10}, [2])
        control_scenario = self.write('obs.json', {'field': PHAZE, 'inputs': {'args': [1]},
                                                   'outcome': {'active': 1, 'pp': 10}})
        witness.register_runner(PHAZE, 'phaze', _phaze_runner)
        witness.register_observation(PHAZE, 'phaze_obs', _phaze_observe, keys=('active', 'pp'), control='obs.json',
                                     control_sha256=control_scenario)
        for patcher in (mock.patch.dict(table.KERNEL_WITNESSES, {PHAZE: ('coincident', 'proof.md', self.proof)}),
                        mock.patch.object(witness, '_checkout', lambda revision: self.roots[revision])):
            patcher.start()
            self.addCleanup(patcher.stop)

    def digest(self, path):
        import hashlib
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def both(self, name, field, april, december, args):
        records = {rr.CHAMPION_REVISION: {'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                                          'outcome': april},
                   self.successor: {'provenance': dict(PROVENANCE, revision=self.successor), 'outcome': december}}
        return self.write(name, {'field': field, 'inputs': {'args': args}, 'records': records})

    def coincident(self, **change):
        data = dict(field=PHAZE, cases=(('case.json', self.case),), controls=(('control.json', self.control),),
                    runner='phaze', observe='phaze_obs', proof='proof.md', proof_sha256=self.proof,
                    sources=self.sources, admitted_format=self.format)
        data.update(change)
        return witness._coincident(**data)

    def test_coinciding_recordings_reproduced_by_the_engine_with_a_flagged_control_are_accepted(self):
        self.assertIsNone(self.coincident())

    def test_a_field_outside_the_list_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'COINCIDENT_FIELDS'):
            self.coincident(field='truant_state')

    def test_the_engine_differing_from_the_successor_recording_is_refused(self):
        sha = self.both('off.json', PHAZE, {'active': 3, 'pp': 10}, {'active': 3, 'pp': 10}, [2])
        with self.assertRaisesRegex(witness.WitnessError, 'the engine gives'):
            self.coincident(cases=(('off.json', sha),))

    def test_recordings_that_differ_are_refused(self):
        sha = self.both('apart.json', PHAZE, {'active': 1, 'pp': 10}, {'active': 2, 'pp': 10}, [2])
        with self.assertRaisesRegex(witness.WitnessError, 'two simulators differ'):
            self.coincident(cases=(('apart.json', sha),))

    def test_a_control_the_comparison_does_not_flag_is_refused(self):
        sha = self.both('blind.json', 'knocked_off_item', {'active': 2, 'pp': 10}, {'active': 2, 'pp': 10}, [2])
        with self.assertRaisesRegex(witness.WitnessError, 'does not flag'):
            self.coincident(controls=(('blind.json', sha),))
        own = self.both('own.json', PHAZE, {'active': 2, 'pp': 9}, {'active': 2, 'pp': 10}, [2])
        with self.assertRaisesRegex(witness.WitnessError, 'another rule'):
            self.coincident(controls=(('own.json', own),))
        with self.assertRaisesRegex(witness.WitnessError, 'cases and controls'):
            self.coincident(controls=())

    def test_a_changed_proof_source_or_format_is_refused(self):
        (self.dir / 'proof.md').write_text('edited')
        with self.assertRaisesRegex(witness.WitnessError, 'proof changed'):
            self.coincident()
        (self.dir / 'proof.md').write_text('the drag path is the same at both revisions')
        (self.roots[self.successor] / 'moves.ts').write_text('drag changed')
        with self.assertRaisesRegex(witness.WitnessError, 'moves.ts changed'):
            self.coincident()
        (self.roots[self.successor] / 'moves.ts').write_text(f'drag at {self.successor[:8]}')
        with self.assertRaisesRegex(witness.WitnessError, 'admitted format'):
            self.coincident(admitted_format=dict(self.format, id='gen3ou'))
        # A counterexample: a substring of the definition file passed as the format's identity.
        with self.assertRaisesRegex(witness.WitnessError, 'not the admitted format'):
            self.coincident(admitted_format=dict(self.format, id='Gen'))
        with self.assertRaisesRegex(witness.WitnessError, 'both checkouts'):
            self.coincident(sources={rr.CHAMPION_REVISION: self.sources[rr.CHAMPION_REVISION]})

    def test_empty_controls_of_different_shapes_are_not_a_difference(self):
        # A counterexample: control outcomes {'active': None, 'pp': []} and {'active': None, 'pp': [[]]}.
        sha = self.both('shapes.json', 'knocked_off_item', {'active': None, 'pp': []}, {'active': None, 'pp': [[]]}, [2])
        with self.assertRaisesRegex(witness.WitnessError, 'empty evidence'):
            self.coincident(controls=(('shapes.json', sha),))

    def test_identical_empty_controls_are_not_a_difference(self):
        # A counterexample: two empty control outcomes counted as a flagged difference.
        empty = self.both('empty.json', 'knocked_off_item', {}, {}, [2])
        with self.assertRaisesRegex(witness.WitnessError, 'lacks a compared key'):
            self.coincident(controls=(('empty.json', empty),))

    def test_the_observation_control_runs_and_must_carry_the_observed_keys(self):
        # A counterexample: an observation control recorded for another key, which was never executed.
        mismatched = self.kernel_scenario('queued.json', 1, True, ['|drag|'], field=PHAZE)
        witness.register_observation(PHAZE, 'queued_control', _phaze_observe, keys=('active', 'pp'),
                                     control='queued.json', control_sha256=mismatched)
        with self.assertRaisesRegex(witness.WitnessError, 'lacks active'):
            self.coincident(observe='queued_control')

    def test_a_missing_checkout_fails(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {'POKEZERO_SHOWDOWN_ROOT': '', 'POKEZERO_ENGINE_SHOWDOWN_ROOT': ''}):
            with self.assertRaisesRegex(witness.WitnessError, 'both checkouts are required'):
                _real_checkout(rr.CHAMPION_REVISION)


_real_checkout = witness._checkout


class RevisionInvariantHelperTests(_Isolated):
    def setUp(self):
        super().setUp()
        from unittest import mock
        from tests import replay_rule_enrolment as table
        patcher = mock.patch.object(table, 'REVISION_INVARIANT_ROWS', (('hazard_ko_source_cleanup', SELF),))
        patcher.start()
        self.addCleanup(patcher.stop)
        records = {r: {'provenance': dict(PROVENANCE, revision=r), 'raw': f'cleaned at {i}',
                       'inputs': {'state': 2, 'source': 1}} for i, r in enumerate(rr.DESCRIBED_REVISIONS)}
        self.sha = self.write('invariant.json', {'field': 'hazard_ko_source_cleanup', 'records': records})
        self.control = self.write('control.json', {'field': 'hazard_ko_source_cleanup', 'control': {
            'provenance': dict(PROVENANCE), 'inputs': {'state': 3, 'source': 1}}})
        witness.register_builder(SELF, 'build', _build_bind)
        witness.register_view(SELF, 'list', _view_list)

    def invariant(self, **change):
        data = dict(site=SELF, callable=SELF_MODULE + '._bind_source', scenario='invariant.json', sha256=self.sha,
                    build='build', view='list', expected=[2, 1], control='control.json',
                    control_sha256=self.control, control_expected=[3, 1])
        data.update(change)
        return witness._invariant(**data)

    def test_identical_array_outputs_with_a_moving_control_are_accepted(self):
        self.assertIsNone(self.invariant())

    def test_a_constant_function_is_refused_by_its_control(self):
        with self.assertRaisesRegex(witness.WitnessError, 'positive control gives'):
            self.invariant(callable=SELF_MODULE + '._constant_bind')

    def test_an_alias_or_a_callable_defined_elsewhere_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'alias'):
            self.invariant(callable=SELF_MODULE + '._aliased_bind')
        with self.assertRaisesRegex(witness.WitnessError, 'not in the site'):
            self.invariant(site='gpu_engine/state.py')

    def test_records_that_do_not_discriminate_or_lack_provenance_are_refused(self):
        same = {r: {'provenance': dict(PROVENANCE, revision=r), 'raw': 'same', 'inputs': {'state': 2, 'source': 1}}
                for r in rr.DESCRIBED_REVISIONS}
        sha = self.write('same.json', {'field': 'hazard_ko_source_cleanup', 'records': same})
        with self.assertRaisesRegex(witness.WitnessError, 'do not discriminate'):
            self.invariant(scenario='same.json', sha256=sha)
        bare = {r: {'raw': r, 'inputs': {'state': 2, 'source': 1}} for r in rr.DESCRIBED_REVISIONS}
        sha = self.write('bare.json', {'field': 'hazard_ko_source_cleanup', 'records': bare})
        with self.assertRaisesRegex(witness.WitnessError, 'provenanced'):
            self.invariant(scenario='bare.json', sha256=sha)

    def test_empty_raw_outcomes_of_different_shapes_do_not_discriminate(self):
        # A counterexample: recorded raw [] at one revision and [[]] at the other.
        records = {r: {'provenance': dict(PROVENANCE, revision=r), 'raw': raw, 'inputs': {'state': 2, 'source': 1}}
                   for r, raw in zip(rr.DESCRIBED_REVISIONS, ([], [[]]))}
        sha = self.write('shapes.json', {'field': 'hazard_ko_source_cleanup', 'records': records})
        with self.assertRaisesRegex(witness.WitnessError, 'empty evidence'):
            self.invariant(scenario='shapes.json', sha256=sha)

    def test_a_missing_raw_outcome_or_another_rule_s_evidence_is_refused(self):
        # A counterexample: the successor's raw outcome omitted, and a scenario recorded for another rule.
        partial = {r: {'provenance': dict(PROVENANCE, revision=r), 'inputs': {'state': 2, 'source': 1}}
                   for r in rr.DESCRIBED_REVISIONS}
        partial[rr.CHAMPION_REVISION]['raw'] = 'cleaned at 0'
        sha = self.write('partial.json', {'field': 'hazard_ko_source_cleanup', 'records': partial})
        with self.assertRaisesRegex(witness.WitnessError, 'no raw simulator outcome'):
            self.invariant(scenario='partial.json', sha256=sha)
        nulls = {r: dict(partial[r], raw=None) for r in rr.DESCRIBED_REVISIONS}
        sha = self.write('nulls.json', {'field': 'hazard_ko_source_cleanup', 'records': nulls})
        with self.assertRaisesRegex(witness.WitnessError, 'no raw simulator outcome'):
            self.invariant(scenario='nulls.json', sha256=sha)
        records = {r: {'provenance': dict(PROVENANCE, revision=r), 'raw': f'r{i}', 'inputs': {'state': 2, 'source': 1}}
                   for i, r in enumerate(rr.DESCRIBED_REVISIONS)}
        sha = self.write('other.json', {'field': 'truant_state', 'records': records})
        with self.assertRaisesRegex(witness.WitnessError, 'registered field'):
            self.invariant(scenario='other.json', sha256=sha)
        control = self.write('other_control.json', {'field': 'truant_state', 'control': {
            'provenance': dict(PROVENANCE), 'inputs': {'state': 3, 'source': 1}}})
        with self.assertRaisesRegex(witness.WitnessError, 'registered field'):
            self.invariant(control='other_control.json', control_sha256=control)

    def test_an_unexpected_output_or_a_control_expecting_no_change_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            self.invariant(expected=[2, 2])
        with self.assertRaisesRegex(witness.WitnessError, 'expects no change'):
            self.invariant(control_expected=[2, 1])
        unbound = self.write('unbound.json', {'field': 'hazard_ko_source_cleanup',
                                              'control': {'inputs': {'state': 3, 'source': 1}}})
        with self.assertRaisesRegex(witness.WitnessError, 'recorded evidence'):
            self.invariant(control='unbound.json', control_sha256=unbound)


class WireFoldHelperTests(_Isolated):
    FIXED = {'caller_pp': 10, 'callee_pp': 10}

    def setUp(self):
        super().setUp()
        witness.register_view(SELF, 'same', _same_value)

    def wire(self, **change):
        data = dict(site=SELF, callable=SELF_MODULE + '._fold_charge', upstream=SELF,
                    upstream_callable=SELF_MODULE + '._upstream_charge', field='pressure_extra_pp', decision=0,
                    view='same', args=(self.FIXED,), kwargs={}, upstream_args=(), upstream_kwargs={},
                    expected={r: 10 - _upstream_charge(rr.described_rules(r)) for r in rr.DESCRIBED_REVISIONS})
        data.update(change)
        return witness._wire(**data)

    def test_a_site_following_the_upstream_decision_exactly_is_accepted(self):
        self.assertIsNone(self.wire())

    def test_a_constant_numeric_array_does_not_match_a_bool_expectation(self):
        # A counterexample: an independent constant output np.array([1]) with expected [True] and [1].
        expected = {rr.DESCRIBED_REVISIONS[0]: [True], rr.DESCRIBED_REVISIONS[1]: [1]}
        with self.assertRaisesRegex(witness.WitnessError, 'site gives'):
            self.wire(callable=SELF_MODULE + '._constant_array_site', expected=expected)

    def test_empty_or_masked_outputs_earn_no_credit(self):
        # Counterexamples, through the wire-fold helper: an output with no element, matched by expected outputs of
        # the same shapes; and a masked output against the unmasked expected values.
        import numpy as np
        expected = {r: np.zeros((2 + _upstream_charge(rr.described_rules(r)), 0), dtype=np.int32)
                    for r in rr.DESCRIBED_REVISIONS}
        with self.assertRaisesRegex(witness.WitnessError, 'empty evidence'):
            self.wire(callable=SELF_MODULE + '._empty_rows_site', expected=expected)
        expected = {r: [10 - _upstream_charge(rr.described_rules(r))] for r in rr.DESCRIBED_REVISIONS}
        with self.assertRaisesRegex(witness.WitnessError, 'not an admitted'):
            self.wire(callable=SELF_MODULE + '._masked_site', expected=expected)

    def test_a_numpy_float_key_is_refused(self):
        # A counterexample, through the wire-fold helper: expected {np.float32(1): n} against the int-key site.
        import numpy as np
        expected = {r: {np.float32(1): 10 - _upstream_charge(rr.described_rules(r))} for r in rr.DESCRIBED_REVISIONS}
        with self.assertRaisesRegex(witness.WitnessError, 'not an admitted mapping key'):
            self.wire(callable=SELF_MODULE + '._int_key_site', expected=expected)

    def test_a_bool_key_is_not_an_int_key(self):
        # A counterexample, through the wire-fold helper: expected {True: n}, the site gives {1: n}.
        expected = {r: {True: 10 - _upstream_charge(rr.described_rules(r))} for r in rr.DESCRIBED_REVISIONS}
        with self.assertRaisesRegex(witness.WitnessError, 'site gives'):
            self.wire(callable=SELF_MODULE + '._int_key_site', expected=expected)

    def test_an_empty_array_keeps_its_shape(self):
        # A counterexample, through the wire-fold helper: expected extras of shape (0, 3), the site gives (0, 4).
        import numpy as np
        expected = {r: {'pp': 10 - _upstream_charge(rr.described_rules(r)), 'extras': np.empty((0, 3))}
                    for r in rr.DESCRIBED_REVISIONS}
        with self.assertRaisesRegex(witness.WitnessError, 'site gives'):
            self.wire(callable=SELF_MODULE + '._empty_extras_site', expected=expected)

    def test_the_same_output_at_both_revisions_is_refused(self):
        expected = {rr.DESCRIBED_REVISIONS[0]: [1], rr.DESCRIBED_REVISIONS[1]: [1.0]}
        with self.assertRaisesRegex(witness.WitnessError, 'must differ'):
            self.wire(callable=SELF_MODULE + '._constant_array_site', expected=expected)

    def test_an_independent_charge_is_refused(self):
        # A counterexample: a site charging by itself, whatever it declares.
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            self.wire(callable=SELF_MODULE + '._independent_charge')
        with self.assertRaisesRegex(witness.WitnessError, 'must differ'):
            self.wire(callable=SELF_MODULE + '._independent_charge', expected={r: 8 for r in rr.DESCRIBED_REVISIONS})

    def test_expected_outputs_need_exactly_the_two_revisions(self):
        with self.assertRaisesRegex(witness.WitnessError, 'both revisions'):
            self.wire(expected={rr.DESCRIBED_REVISIONS[0]: 9})

    def test_an_upstream_that_does_not_change_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not change'):
            self.wire(upstream_callable=SELF_MODULE + '._constant_upstream')

    def test_the_rules_argument_and_the_decision_slot_are_reserved(self):
        with self.assertRaisesRegex(witness.WitnessError, 'reserved'):
            self.wire(upstream_kwargs={'rules': None})
        with self.assertRaisesRegex(witness.WitnessError, 'conflicts'):
            self.wire(decision='view', args=(), kwargs={'view': self.FIXED})

    def test_the_rules_keyword_may_be_named_and_stays_reserved(self):
        self.assertIsNone(self.wire(upstream_callable=SELF_MODULE + '._upstream_charge_named',
                                    rules_kwarg='replay_rules'))
        with self.assertRaisesRegex(witness.WitnessError, 'reserved'):
            self.wire(upstream_callable=SELF_MODULE + '._upstream_charge_named', rules_kwarg='replay_rules',
                      upstream_kwargs={'replay_rules': None})
        with self.assertRaisesRegex(witness.WitnessError, 'identifier'):
            self.wire(rules_kwarg='not an identifier')

    def refusing(self, **change):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        expected = {rr.CHAMPION_REVISION: 9, successor: {'raises': 'builtins.ValueError', 'match': 'the source is ambiguous'}}
        data = dict(upstream_callable=SELF_MODULE + '._refusing_upstream', expected=expected)
        data.update(change)
        rows = change.pop('rows', (('pressure_extra_pp', SELF),))
        data.pop('rows', None)
        with mock.patch.object(table, 'RAISING_WIRE_ROWS', rows):
            return self.wire(**data)

    def test_a_named_refusal_at_one_revision_is_accepted_for_a_listed_row(self):
        self.assertIsNone(self.refusing())

    def test_a_refusal_for_an_unlisted_row_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'RAISING_WIRE_ROWS'):
            self.refusing(rows=())

    def test_a_different_exception_or_reason_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected ValueError'):
            self.refusing(upstream_callable=SELF_MODULE + '._wrong_type_refusal')
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        with self.assertRaisesRegex(witness.WitnessError, 'expected ValueError: unrelated reason'):
            self.refusing(expected={rr.CHAMPION_REVISION: 9,
                                    successor: {'raises': 'builtins.ValueError', 'match': 'unrelated reason'}})
        # A counterexample: a pattern matching any reason.
        with self.assertRaisesRegex(witness.WitnessError, 'expected ValueError: .\\*'):
            self.refusing(expected={rr.CHAMPION_REVISION: 9,
                                    successor: {'raises': 'builtins.ValueError', 'match': '.*'}})

    def test_a_refusal_from_the_view_is_not_the_upstream_s(self):
        # A counterexample: both production calls return and only the registered view raises.
        witness.register_view(SELF, 'raising', _raising_view)
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        with self.assertRaisesRegex(witness.WitnessError, 'expected its refusal'):
            self.refusing(upstream_callable=SELF_MODULE + '._upstream_charge', view='raising',
                          expected={rr.CHAMPION_REVISION: 10 - _upstream_charge(rr.described_rules(rr.CHAMPION_REVISION)),
                                    successor: {'raises': 'builtins.ValueError', 'match': 'the source is ambiguous'}})

    def test_a_refusal_is_expected_at_the_successor_with_a_value_at_the_champion(self):
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        with self.assertRaisesRegex(witness.WitnessError, 'at the successor revision'):
            self.refusing(expected={rr.CHAMPION_REVISION: {'raises': 'builtins.ValueError',
                                                           'match': 'the source is ambiguous'}, successor: 9})

    def test_a_path_raising_at_both_revisions_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'where a value is expected'):
            self.refusing(upstream_callable=SELF_MODULE + '._always_refusing')
        refusal = {'raises': 'builtins.ValueError', 'match': 'the source is ambiguous'}
        with self.assertRaisesRegex(witness.WitnessError, 'at the successor revision'):
            self.refusing(upstream_callable=SELF_MODULE + '._always_refusing',
                          expected={r: dict(refusal, match=f'ambiguous|{i}') for i, r in enumerate(rr.DESCRIBED_REVISIONS)})

    def test_a_malformed_refusal_is_refused(self):
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        with self.assertRaisesRegex(witness.WitnessError, 'not an exception type'):
            self.refusing(expected={rr.CHAMPION_REVISION: 9,
                                    successor: {'raises': SELF_MODULE + '._fold_charge', 'match': 'the source is ambiguous'}})
        with self.assertRaisesRegex(witness.WitnessError, 'named reason'):
            self.refusing(expected={rr.CHAMPION_REVISION: 9, successor: {'raises': 'builtins.ValueError'}})

    def end_to_end(self, rows=(('pressure_extra_pp', SELF),), **change):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        for name, fn in (('entry', _build_entry), ('wrong', _build_wrong_revision)):
            if ('builder', SELF, name) not in witness._BINDINGS:
                witness.register_builder(SELF, name, fn)
        records = {r: {'provenance': dict(PROVENANCE, revision=r), 'inputs': {'revision': r, 'value': 10}}
                   for r in rr.DESCRIBED_REVISIONS}
        sha = self.write('entry.json', {'field': 'pressure_extra_pp', 'records': records})
        data = dict(site=SELF, callable=SELF_MODULE + '._site_entry', upstream=SELF,
                    upstream_callable=SELF_MODULE + '._refusing_named', field='pressure_extra_pp', decision=None,
                    view='same', args=(), kwargs={}, upstream_args=(), upstream_kwargs={},
                    rules_kwarg='replay_rules', scenario='entry.json', sha256=sha, build='entry',
                    expected={rr.CHAMPION_REVISION: 9,
                              successor: {'raises': 'builtins.ValueError', 'match': 'the source is ambiguous'}})
        data.update(change)
        with mock.patch.object(table, 'RAISING_WIRE_ROWS', rows):
            return witness._wire_end_to_end(**data)

    def test_end_to_end_a_value_and_a_named_refusal_through_the_upstream_are_accepted(self):
        self.assertIsNone(self.end_to_end())

    def test_end_to_end_a_site_whose_path_does_not_reach_the_upstream_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not reach'):
            self.end_to_end(callable=SELF_MODULE + '._site_shortcut')

    def test_end_to_end_a_refusal_from_a_call_with_another_revision_s_record_is_refused(self):
        # A counterexample: the successor path calls the upstream once with the successor's record, which returns,
        # then with the champion's record, which raises the expected refusal.
        with self.assertRaisesRegex(witness.WitnessError, 'every call|received this revision'):
            self.end_to_end(callable=SELF_MODULE + '._site_two_calls',
                            upstream_callable=SELF_MODULE + '._refuses_on_champion')

    def test_end_to_end_a_builder_setting_the_wrong_revision_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not reach'):
            self.end_to_end(build='wrong')

    def test_end_to_end_inputs_come_from_the_recording_only(self):
        with self.assertRaisesRegex(witness.WitnessError, 'no fixed or upstream inputs'):
            self.end_to_end(args=(10,))

    def test_end_to_end_is_only_for_a_listed_row_with_one_refusal(self):
        with self.assertRaisesRegex(witness.WitnessError, 'RAISING_WIRE_ROWS'):
            self.end_to_end(rows=())
        with self.assertRaisesRegex(witness.WitnessError, 'at the successor revision'):
            self.end_to_end(expected={r: 9 + i for i, r in enumerate(rr.DESCRIBED_REVISIONS)})
        with self.assertRaisesRegex(witness.WitnessError, 'no decision slot'):
            self.end_to_end(decision=0)

    def test_end_to_end_a_different_reason_is_refused(self):
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        with self.assertRaisesRegex(witness.WitnessError, 'expected ValueError: unrelated'):
            self.end_to_end(expected={rr.CHAMPION_REVISION: 9,
                                      successor: {'raises': 'builtins.ValueError', 'match': 'unrelated'}})

    def test_end_to_end_a_refusal_raised_outside_the_upstream_or_by_the_view_is_refused(self):
        # The site raises the refusal itself, so the first check reached is the binding of the refusing frame to an
        # upstream call observed with the successor's record.
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        binding = re.escape(f"{SELF}: at {successor[:8]} the refusal was not raised by an upstream call that received "
                            "this revision's record")
        with self.assertRaisesRegex(witness.WitnessError, '^' + binding + '$'):
            self.end_to_end(callable=SELF_MODULE + '._site_raises_itself', upstream_callable=SELF_MODULE + '._upstream_by_rule')
        witness.register_view(SELF, 'raising_e2e', _raising_view_on_successor)
        with self.assertRaisesRegex(witness.WitnessError, 'path returns'):
            self.end_to_end(callable=SELF_MODULE + '._site_value_only',
                            upstream_callable=SELF_MODULE + '._upstream_by_rule', view='raising_e2e')

    def test_a_refusal_whose_traceback_misses_the_upstream_is_refused(self):
        # The upstream-frame check in _check_refusal is the first refusal reached when it is called on an error
        # raised outside the upstream; on the witness paths the binding or the upstream call itself reaches first.
        successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
        try:
            _raising_view(10 - _upstream_charge(rr.described_rules(successor)))
        except ValueError as error:
            raised = error
        exact = re.escape(f"{SELF}: at {successor[:8]} the refusal ValueError: the source is ambiguous was not raised "
                          "by the upstream")
        with self.assertRaisesRegex(witness.WitnessError, '^' + exact + '$'):
            witness._check_refusal(SELF, successor, raised, (ValueError, 'the source is ambiguous'),
                                   _refusing_named.__code__)

    def test_callables_outside_the_named_modules_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'defined in the site and upstream'):
            self.wire(upstream='gpu_engine/state.py')


class RosterTests(_KernelFixture):
    """Roster credit comes only from a kind's helper completing on its validated data."""

    def setUp(self):
        super().setUp()
        import types
        # A top-level module, so the loader reaches it by name without an attribute on the tests package.
        self.module = types.ModuleType('_witness_roster_fixture')
        sys.modules[self.module.__name__] = self.module
        self.addCleanup(sys.modules.pop, self.module.__name__, None)

    def _case(self, method, expect_failure=False):
        if expect_failure:
            method = unittest.expectedFailure(method)
        case = type('Fixture', (unittest.TestCase,), {'test_witness': method})
        case.__module__ = self.module.__name__
        self.module.Fixture = case
        return f'{self.module.__name__}.Fixture.test_witness'

    def _kernel_case(self, expect_failure=False, **change):
        def body(self):
            raise RuntimeError('the decorated body must never run')
        return self._case(witness.kernel_witness(**self.kernel_data(**change))(body), expect_failure)

    def test_a_completed_helper_counts_and_the_body_never_runs(self):
        test_id = self._kernel_case()
        discovered, succeeded, problems = witness.run_roster([test_id])
        self.assertEqual((set(discovered), succeeded, problems), ({test_id}, {test_id}, {}))

    def test_an_arbitrary_check_cannot_issue_credit(self):
        # A counterexample: the private decorator with an arbitrary check, and a hand-made marked method.
        with self.assertRaises((TypeError, witness.WitnessError)):
            witness._witness('kernel', (FIELD, 'witness.json'), lambda: None)
        with self.assertRaisesRegex(witness.WitnessError, 'not a witness kind'):
            witness._witness('anything', {})
        with self.assertRaisesRegex(witness.WitnessError, 'must not contain a callable'):
            witness._witness('kernel', dict(self.kernel_data(), runner=_witness_runner))
        with self.assertRaisesRegex(witness.WitnessError, 'must give exactly'):
            witness._witness('kernel', dict(self.kernel_data(), check='none'))

        def forged(case):
            witness.EXECUTED.add((case.id(), forged))
        forged.__witness__ = ('kernel', (FIELD, 'witness.json'))
        test_id = self._case(forged)
        discovered, succeeded, _ = witness.run_roster([test_id])
        self.assertEqual((discovered, succeeded), ({}, set()))

    def _invariant_wrapper(self):
        def body(self):
            raise RuntimeError('the decorated body must never run')
        return witness.revision_invariant_witness(
            SELF, callable=SELF_MODULE + '._bind_source', scenario='missing.json', sha256='0' * 64, build='b',
            view='v', expected=[1], control='missing.json', control_sha256='0' * 64, control_expected=[2])(body)

    def _kernel_wrapper(self):
        def body(self):
            raise RuntimeError('the decorated body must never run')
        return witness.kernel_witness(**self.kernel_data())(body)

    def test_copied_attributes_do_not_change_what_a_wrapper_witnesses(self):
        # A counterexample: functools.update_wrapper copies another wrapper's marker onto a succeeding kernel wrapper.
        kernel, invariant = self._kernel_wrapper(), self._invariant_wrapper()
        functools.update_wrapper(kernel, invariant)
        test_id = self._case(kernel)
        discovered, succeeded, problems = witness.run_roster([test_id])
        self.assertEqual(discovered, {test_id: ('kernel', (FIELD, 'witness.json'))})
        self.assertEqual((succeeded, problems), ({test_id}, {}))

    def test_a_wrapper_swapped_in_after_discovery_is_not_credited(self):
        # A counterexample: setUpClass replaces the discovered invariant wrapper with a succeeding kernel wrapper.
        kernel, invariant = self._kernel_wrapper(), self._invariant_wrapper()

        def swap(cls):
            cls.test_witness = kernel
        test_id = self._case(invariant)
        self.module.Fixture.setUpClass = classmethod(swap)
        discovered, succeeded, _ = witness.run_roster([test_id])
        self.assertEqual(discovered[test_id][0], 'invariant')
        self.assertEqual(succeeded, set())

    def test_an_earlier_execution_is_not_credited_to_a_failing_run(self):
        test_id = self._kernel_case(sha256='0' * 64)
        wrapper = witness._discover([test_id])[test_id][0]
        witness.EXECUTED.add((test_id, wrapper))
        _, succeeded, problems = witness.run_roster([test_id])
        self.assertEqual(succeeded, set())
        self.assertIn('failures', problems)

    def test_expected_failures_and_unexpected_successes_are_refused(self):
        test_id = self._kernel_case(expect_failure=True)
        _, succeeded, problems = witness.run_roster([test_id])
        self.assertEqual(succeeded, set())
        self.assertIn('unexpected_successes', problems)
        test_id = self._kernel_case(expect_failure=True, sha256='0' * 64)
        _, succeeded, problems = witness.run_roster([test_id])
        self.assertEqual(succeeded, set())
        self.assertIn('expected_failures', problems)

    def test_empty_evidence_earns_no_roster_credit(self):
        # Through the roster: a kernel witness whose recorded and observed consequences are both empty.
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self.kernel_scenario('empty_outcome.json', 2, [], ['|replace|p2a'])
        witness.register_runner(FIELD, 'empty', _empty_runner)
        witness.register_observation(FIELD, 'raw', _raw_observe, keys=('queued',), control='control.json',
                                     control_sha256=self.control)
        value = getattr(rr.engine_rules(), FIELD)
        patcher = mock.patch.dict(table.KERNEL_WITNESSES, {FIELD: ('empty_outcome.json', sha, value)})
        patcher.start()
        self.addCleanup(patcher.stop)
        test_id = self._kernel_case(scenario='empty_outcome.json', sha256=sha, observe='raw', runner='empty')
        _, succeeded, problems = witness.run_roster([test_id])
        self.assertEqual(succeeded, set())
        self.assertIn('empty evidence', problems['failures'][test_id])

    def test_duplicates_are_refused(self):
        test_id = self._kernel_case()
        _, _, problems = witness.run_roster([test_id, test_id])
        self.assertIn('duplicates', problems)


_Decision = collections.namedtuple('_Decision', ['owner', 'charge'])
_DecisionOwnerOnly = collections.namedtuple('_DecisionOwnerOnly', ['owner'])
_DecisionRenamed = collections.namedtuple('_DecisionRenamed', ['owner', 'pp'])


class _DecisionSubclass(_Decision):
    """A subclass of a named tuple: not admitted."""


def _jax_numpy():
    import jax.numpy as jnp
    return jnp


def _canon_equal(a, b):
    """Equality of canonical forms, for the grammar's own tests (which include values that are not evidence)."""
    return witness._canon(a) == witness._canon(b)


def _category(scalar_type):
    """The canonical tag of an admitted numpy scalar type, from numpy's own type hierarchy."""
    import numpy as np
    if scalar_type is np.bool_:
        return 'bool'
    if scalar_type is np.str_:
        return 'str'
    if issubclass(scalar_type, (np.integer, np.floating)):
        return 'num'
    raise AssertionError(f'no category for {scalar_type}')


def _generated_values():
    """Values covering every production of the admission grammar, derived from its whitelist and nested two levels
    deep, each with a type-tagged canonical key built alongside it from how it was made (never read back from the
    value). Every admitted numpy scalar type appears as a scalar, a 0-d array and arrays of positive and zero size."""
    import numpy as np

    def num(v):
        return ('num', v)
    sample = {'bool': (True, ('bool', True)), 'num': (1, num(1)), 'str': ('a', ('str', 'a'))}
    scalars = [(None, ('none',)), (True, ('bool', True)), (False, ('bool', False)), (0, num(0)), (1, num(1)),
               (2, num(2)), (0.0, num(0)), (1.0, num(1)), (2.5, num(2.5)), ('', ('str', '')), ('1', ('str', '1')),
               ('a', ('str', 'a'))]
    arrays, lists = [], []
    shapes = [(3,), (2, 3), (0,), (2, 0)]
    for scalar_type in sorted(witness.numpy_scalar_types(), key=lambda t: t.__name__):
        category = _category(scalar_type)
        raw, key = sample[category]
        scalars.append((scalar_type(raw), key))
        scalars.append((np.array(raw, dtype=scalar_type), key))               # a 0-d array is its scalar
        for shape in shapes:
            size = int(np.prod(shape))
            flat = ([i % 2 == 0 for i in range(size)] if category == 'bool' else
                    [str(i) for i in range(size)] if category == 'str' else list(range(size)))
            tag = {'bool': lambda x: ('bool', x), 'str': lambda x: ('str', x), 'num': num}[category]
            arrays.append((np.array(flat, dtype=scalar_type).reshape(shape),
                           ('nd', shape, category, tuple(tag(x) for x in flat))))
    for category, tag in (('bool', lambda x: ('bool', x)), ('num', num), ('str', lambda x: ('str', x))):
        for shape in shapes:
            size = int(np.prod(shape))
            flat = ([i % 2 == 0 for i in range(size)] if category == 'bool' else
                    [str(i) for i in range(size)] if category == 'str' else list(range(size)))
            if size:
                nested = flat if len(shape) == 1 else [flat[i * shape[1]:(i + 1) * shape[1]] for i in range(shape[0])]
                key = ('nd', shape, category, tuple(tag(x) for x in flat))
                lists.append((nested, key))
                lists.append((tuple(nested), key))
            else:
                nested = [] if shape[0] == 0 else [[] for _ in range(shape[0])]
                lists.append((nested, ('nd', shape[:shape.index(0) + 1], None, ())))
    kind_of = {'bool': 'bool', 'num': 'num', 'str': 'str'}

    def wrap(value, key):
        if key[0] in kind_of:
            return [value], ('nd', (1,), kind_of[key[0]], (key,))
        if key[0] == 'nd':
            return [value], ('nd', (1,) + key[1], key[2], key[3])
        return [value], ('seq', (key,))

    def pair(a, ka, b, kb):
        parts = []
        for k in (ka, kb):
            if k[0] in kind_of:
                parts.append(((), kind_of[k[0]], (k,)))
            elif k[0] == 'nd':
                parts.append(k[1:])
            else:
                return [a, b], ('seq', (ka, kb))
        if parts[0][0] == parts[1][0] and parts[0][1] == parts[1][1]:
            return [a, b], ('nd', (2,) + parts[0][0], parts[0][1], parts[0][2] + parts[1][2])
        return [a, b], ('seq', (ka, kb))

    key_domain = [('a', ('str', 'a')), (np.str_('a'), ('str', 'a')), (1, num(1)), (np.int64(1), num(1)),
                  (np.uint8(1), num(1)), (0, num(0)), (True, ('bool', True)), (np.bool_(True), ('bool', True)),
                  (False, ('bool', False))]

    def mapping(*items):
        return {k: v for k, _, v, _ in items}, ('map', frozenset((kk, key) for _, kk, _, key in items))

    # The one grammar extension: named tuples (every field by name) and concrete JAX arrays (their own tag).
    named = [(_Decision(True, 1), ('ntuple', (('owner', ('bool', True)), ('charge', num(1))))),
             (_Decision(np.int64(1), 1.0), ('ntuple', (('owner', num(1)), ('charge', num(1))))),
             (_Decision('a', None), ('ntuple', (('owner', ('str', 'a')), ('charge', ('none',))))),
             (_DecisionOwnerOnly(True), ('ntuple', (('owner', ('bool', True)),))),
             (_DecisionRenamed(True, 1), ('ntuple', (('owner', ('bool', True)), ('pp', num(1)))))]
    jnp = _jax_numpy()
    jax_arrays = []
    for scalar_type in sorted(witness.numpy_scalar_types(), key=lambda t: t.__name__):
        category = _category(scalar_type)
        if category == 'str':
            continue                                    # JAX has no str arrays
        tag = {'bool': lambda x: ('bool', x), 'num': num}[category]
        for shape in [(), (3,), (2, 3), (0,), (2, 0)]:
            size = int(np.prod(shape))
            flat = [i % 2 == 0 for i in range(size)] if category == 'bool' else list(range(size))
            source = np.array(flat if shape else (True if category == 'bool' else 1), dtype=scalar_type).reshape(shape)
            elements = tuple(tag(x) for x in flat) if shape else (tag(True if category == 'bool' else 1),)
            jax_arrays.append((jnp.asarray(source), ('jnd', shape, category, elements)))
    named.append((_Decision(jax_arrays[1][0], jax_arrays[2][0]),
                  ('ntuple', (('owner', jax_arrays[1][1]), ('charge', jax_arrays[2][1])))))
    level1 = scalars + arrays + lists + named + jax_arrays
    for value, key in scalars[::2]:
        level1.append(wrap(value, key))
        level1.append(((value,), wrap(value, key)[1]))
        for k, kk in key_domain:
            level1.append(mapping((k, kk, value, key)))
    # Mappings with several keys, across key domains.
    # (1 and True are one Python dict key, so they never share a mapping here.)
    for (k1, kk1), (k2, kk2) in [(key_domain[0], key_domain[2]), (key_domain[0], key_domain[6]),
                                 (key_domain[1], key_domain[4]), (key_domain[6], key_domain[5])]:
        for (v1, c1), (v2, c2) in [(scalars[1], scalars[4]), (scalars[4], scalars[1]), (arrays[0], scalars[11])]:
            level1.append(mapping((k1, kk1, v1, c1), (k2, kk2, v2, c2)))
    for (a, ka), (b, kb) in [(scalars[1], scalars[4]), (scalars[4], scalars[7]), (scalars[0], scalars[4]),
                             (scalars[10], scalars[11]), (scalars[4], scalars[10])]:
        level1.append(pair(a, ka, b, kb))
    level1.append(({}, ('map', frozenset())))

    level2 = []
    seeds = [v for v in level1 if v[1][0] in ('nd', 'seq', 'map', 'ntuple', 'jnd')][::4]
    for value, key in seeds:
        level2.append(wrap(value, key))
        for k, kk in (key_domain[0], key_domain[2], key_domain[6]):
            level2.append(mapping((k, kk, value, key)))
    # A shaped empty extra inside an otherwise substantive record.
    level2.append(mapping(('pp', ('str', 'pp'), 9, num(9)),
                          ('extras', ('str', 'extras'), np.empty((0, 3)), ('nd', (0, 3), 'num', ()))))
    for (a, ka), (b, kb) in [(arrays[0], arrays[1]), (arrays[4], arrays[5]), (lists[0], arrays[0])]:
        level2.append(pair(a, ka, b, kb))
    return level1 + level2


# Comparisons in tests/replay_rule_witness.py outside same() and differs(): none compares evidence. Each function's
# entries, by line and source, with the reason; any new comparison, or a moved one, fails the test until reviewed here.
NON_EVIDENCE_COMPARISONS = {
    '_identity': ('identity of a registered function', (
        (98, "'<' in function.__qualname__"),
        (101, 'resolve(dotted) is not function'),
    )),
    'production': ('identity of a production callable', (
        (108, 'type(dotted) is not str'),
        (111, '_identity(obj) != dotted'),
    )),
    'load_scenario': ('argument types and the scenario digest', (
        (134, 'type(name) is not str'),
        (134, 'type(sha256) is not str'),
        (139, 'scenario_digest(name) != sha256'),
    )),
    '_provenance': ('the recorded revision id', (
        (146, "p.get('revision') != revision"),
    )),
    '_np': ('module cache', (
        (193, '_NUMPY is None'),
    )),
    'numpy_scalar_types': ('module cache', (
        (212, 'NUMPY_SCALAR_TYPES is None'),
    )),
    '_scalar_form': ('exact type dispatch and the NaN refusal', (
        (229, 'type(value) is np.bool_'),
        (235, 'number != number'),
    )),
    '_canon': ('exact type dispatch and the NaN refusal (building canonical forms)', (
        (244, 'value is None'),
        (246, 'kind is bool'),
        (248, 'kind is int'),
        (250, 'kind is float'),
        (251, 'value != value'),
        (254, 'kind is str'),
        (256, 'kind is dict'),
        (258, 'kind is list'),
        (258, 'kind is tuple'),
        (260, 'nd is not None'),
        (268, 'kind is np.ndarray'),
        (270, 'scalar not in numpy_scalar_types()'),
        (272, 'scalar is np.bool_'),
        (272, 'scalar is np.str_'),
        (273, 'value.ndim == 0'),
        (276, 'kind in numpy_scalar_types()'),
    )),
    '_is_named_tuple': ('type structure', (
        (285, 'kind.__bases__ == (tuple,)'),
        (285, 'type(fields) is tuple'),
        (285, 'len(fields) == len(value)'),
        (286, 'type(name) is str'),
    )),
    '_is_jax_array': ('type identity', (
        (294, 'jax is not None'),
        (294, "kind.__name__ == 'ArrayImpl'"),
        (294, "kind.__module__.split('.')[0] in ('jax', 'jaxlib')"),
    )),
    '_jax_form': ('type and dtype admission', (
        (304, 'type(array) is not np.ndarray'),
        (304, 'scalar not in numpy_scalar_types()'),
        (306, 'scalar is np.bool_'),
        (306, 'scalar is np.str_'),
    )),
    '_key_form': ('exact key type dispatch', (
        (323, 'kind not in key_types()'),
        (325, 'kind is bool'),
        (327, 'kind is str'),
        (329, 'kind is int'),
    )),
    '_sequence_nd': ('rectangularity over canonical forms', (
        (336, 'len(value) == 0'),
        (341, "form[0] in ('bool', 'num', 'str')"),
        (343, "form[0] == 'nd'"),
        (347, 'len({p[0] for p in parts}) != 1'),
        (347, 'len({p[1] for p in parts}) != 1'),
    )),
    '_has_scalar': ('canonical form tags', (
        (354, "tag in ('bool', 'num', 'str')"),
        (356, "tag in ('nd', 'jnd')"),
        (357, 'len(form[3]) > 0'),
        (358, "tag == 'seq'"),
        (360, "tag == 'ntuple'"),
        (362, "tag == 'map'"),
    )),
    'walk': ('canonical form tags for the identifying check', (
        (407, "tag == 'none'"),
        (407, "f == ('str', '')"),
        (407, "tag in ('nd', 'jnd')"),
        (408, "tag in ('seq', 'map', 'ntuple')"),
        (410, "tag in ('nd', 'jnd')"),
        (413, "tag == 'ntuple'"),
        (416, "tag == 'seq'"),
        (419, "tag == 'map'"),
    )),
    '_register': ('registration names and kinds', (
        (437, 'kind not in KINDS'),
        (437, 'type(owner) is not str'),
        (437, 'type(name) is not str'),
        (440, '_NAME_KIND.get(name, kind) != kind'),
        (442, '(kind, owner, name) in _BINDINGS'),
    )),
    '_bound': ('registry lookup', (
        (450, 'binding is None'),
    )),
    '_field': ('registry field names', (
        (456, 'field not in rr.FIELD_NAMES'),
    )),
    'register_observation': ('argument types and the control field', (
        (470, 'type(keys) is not tuple'),
        (470, 'type(k) is not str'),
        (473, "control_scenario.get('field') != field"),
    )),
    'register_activation': ('the scenario field and the predicate verdict on its controls', (
        (484, "scenario.get('field') != field"),
        (486, "predicate(list(on['log'])) is not True"),
        (488, "predicate(list(off['log'])) is not False"),
        (490, 'predicate([]) is not False'),
    )),
    'register_census_query': ('the positive control digest', (
        (502, 'hashlib.sha256(path.read_bytes()).hexdigest() != positive_sha256'),
    )),
    '_witness': ('witness kind and data parameters', (
        (525, 'kind not in _KINDS'),
        (531, 'set(data) != parameters'),
    )),
    '_kernel': ('map entry, scenario field, revision and rule value, and key presence', (
        (556, 'len(entry) == 3'),
        (556, 'entry[0] == scenario'),
        (556, 'entry[1] == sha256'),
        (559, "record.get('field') != field"),
        (562, "record.get('revision') != rr.ENGINE_REVISION"),
        (564, "getattr(rr.engine_rules(), field) == entry[2] == record.get('value')"),
        (567, "predicate(list(record.get('log') or ())) is not True"),
        (574, 'key not in observed'),
        (574, 'key not in truth'),
    )),
    '_observation_control': ('key presence', (
        (594, 'key not in control_observed'),
        (594, 'key not in control_truth'),
    )),
    '_census': ('map entry and the source digest', (
        (614, 'len(entry) == 3'),
        (614, "entry[0] == 'census'"),
        (614, 'entry[1] == source'),
        (615, 'entry[2] == sha256'),
        (620, 'hashlib.sha256(path.read_bytes()).hexdigest() != sha256'),
    )),
    '_checkout': ('checkout revision id', (
        (653, 'head == revision'),
    )),
    '_both_records': ('revision set', (
        (667, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
    )),
    '_coincident': ('map entry, digests, format id, field names, revision ids and key presence', (
        (676, "field not in tuple(getattr(table, 'COINCIDENT_FIELDS', ()))"),
        (679, 'len(entry) == 3'),
        (679, "entry[0] == 'coincident'"),
        (679, 'entry[1] == proof'),
        (680, 'entry[2] == proof_sha256'),
        (683, '_file_digest(SOURCE_ROOT / proof) != proof_sha256'),
        (685, 'set(sources) != set(rr.DESCRIBED_REVISIONS)'),
        (690, '_file_digest(root / path) != digest'),
        (692, "set(admitted_format) != {'id', 'source', 'sha256'}"),
        (694, "admitted_format['id'] != getattr(table, 'ADMITTED_FORMAT', None)"),
        (697, "_file_digest(format_file) != admitted_format['sha256']"),
        (699, "admitted_format['id'] not in _defined_format_ids(format_file.read_text())"),
        (706, 'r != rr.CHAMPION_REVISION'),
        (710, "record.get('field') != field"),
        (719, 'key not in observed'),
        (719, 'key not in outcomes[r]'),
        (736, "record.get('field') in (None, field)"),
        (736, "record.get('field') not in rr.FIELD_NAMES"),
        (739, 'key in outcomes[r]'),
    )),
    '_run_invariant_core': ('projected key presence and control field', (
        (769, 'keys is not None'),
        (773, 'keys is not None'),
        (774, 'k not in output'),
        (780, 'keys is not None'),
        (781, 'k not in expected'),
        (782, 'k not in control_expected'),
        (792, "control_file.get('field') != field"),
        (800, 'keys is not None'),
        (801, 'k not in got'),
    )),
    '_invariant': ('site path, registered row, field names, revision set and raw presence', (
        (817, '_module_path(fn) != site'),
        (822, 's == site'),
        (823, 'len(fields) != 1'),
        (826, "record.get('field') != fields[0]"),
        (829, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
        (833, "'raw' not in entry"),
        (833, "entry['raw'] is None"),
    )),
    '_positive_number': ('canonical form tag and sign of the skipped-run count', (
        (858, "tag == 'num'"),
        (859, 'form[1] > 0'),
        (860, "tag in ('nd', 'jnd')"),
        (861, "e[0] == 'num'"),
        (861, 'e[1] > 0'),
        (862, "tag == 'seq'"),
        (864, "tag == 'map'"),
        (866, "tag == 'ntuple'"),
    )),
    '_invariant_projection': ('listed row, site path, field name, revision set and hidden-key presence', (
        (874, "(field, site) not in tuple(getattr(table, 'REVISION_INVARIANT_PROJECTION_ROWS', ()))"),
        (879, '_module_path(fn) != site'),
        (884, "record.get('field') != field"),
        (887, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
        (896, 'k not in hidden'),
        (896, 'hidden[k] is None'),
    )),
    '_derive_binding': ('closed binding-kind dispatch and registered revision id', (
        (920, 'binding_kind not in BINDING_KINDS'),
        (922, "binding_kind == 'record'"),
        (924, "binding_kind == 'compiled'"),
        (927, 'type(revision) is not str'),
        (927, 'revision not in rr.DESCRIBED_REVISIONS'),
    )),
    '_binding_matches': ('binding-kind dispatch, interned record/compiled identity and exact str equality', (
        (933, "binding_kind in ('record', 'compiled')"),
        (934, 'value is expected'),
        (935, 'type(value) is str'),
        (935, 'value == expected'),
    )),
    '_require_explicit_binding_param': ('identifier check and inspect.Parameter kind', (
        (939, 'type(rules_kwarg) is not str'),
        (943, 'param is None'),
        (943, 'param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,                                        inspect.Parameter.POSITIONAL_ONLY)'),
    )),
    '_bind_with_rule': ('reserved binding keyword check', (
        (950, 'rules_kwarg in kwargs'),
    )),
    '_valid_index': ('array index types and bounds against shape', (
        (963, 'type(index) is int'),
        (964, 'len(shape) >= 1'),
        (964, '0 <= index < shape[0]'),
        (965, 'type(index) is tuple'),
        (965, 'len(index) == len(shape)'),
        (965, 'type(i) is int'),
        (966, '0 <= i < dim'),
    )),
    '_get_path': ('container type dispatch, field/key presence and index bounds', (
        (974, 'kind is dict'),
        (975, 'step not in cur'),
        (978, 'kind is list'),
        (979, 'type(step) is not int'),
        (979, '0 <= step < len(cur)'),
        (982, 'type(step) is str'),
        (983, 'step not in cur._fields'),
        (986, 'kind is tuple'),
        (987, 'type(step) is not int'),
        (987, '0 <= step < len(cur)'),
        (992, 'type(step) is not str'),
        (992, 'step not in names'),
        (995, 'kind is _np().ndarray'),
    )),
    '_set_path': ('container type dispatch, field/key presence and index bounds', (
        (1009, 'kind is dict'),
        (1010, 'step not in obj'),
        (1015, 'kind is list'),
        (1016, 'type(step) is not int'),
        (1016, '0 <= step < len(obj)'),
        (1021, 'type(step) is str'),
        (1022, 'step not in obj._fields'),
        (1025, 'kind is tuple'),
        (1026, 'type(step) is not int'),
        (1026, '0 <= step < len(obj)'),
        (1033, 'type(step) is not str'),
        (1033, 'step not in names'),
        (1036, 'kind is _np().ndarray'),
    )),
    '_mask_leaf': ('array type and dtype dispatch for neutral masking', (
        (1055, 'type(parent) is _np().ndarray'),
        (1057, 'scalar is _np().bool_'),
        (1057, 'scalar is _np().str_'),
    )),
    '_normalize_decision_paths': ('path shape and step types', (
        (1064, 'type(decision) is str'),
        (1066, 'type(decision) is tuple'),
        (1067, 'type(p) is tuple'),
        (1067, 'type(p[0]) is str'),
        (1068, 'type(s) in (str, int)'),
        (1070, 'type(decision[0]) is str'),
        (1070, 'type(s) in (str, int)'),
    )),
    '_place_decision': ('decision slot type, bounds and path root presence', (
        (1077, 'type(decision) is int'),
        (1078, '0 <= decision <= len(a)'),
        (1082, 'type(decision) is str'),
        (1083, 'decision in kw'),
        (1087, 'type(decision) is tuple'),
        (1087, 'len(decision) >= 2'),
        (1087, 'type(decision[0]) in (str, int)'),
        (1088, 'type(s) in (str, int)'),
        (1088, 'type(s) is tuple'),
        (1088, 'type(i) is int'),
        (1091, 'type(root) is str'),
        (1092, 'root not in kw'),
        (1096, '0 <= root < len(a)'),
    )),
    'wire_fold_witness': ('mode selection', (
        (1111, 'route_callable is not None'),
        (1116, 'build is not None'),
    )),
    'profile': ('frame/code identity, active-stack membership and opt-in/revision tracking', (
        (1132, "event == 'call'"),
        (1132, 'frame.f_code is code'),
        (1158, "event == 'call'"),
        (1159, 'code is route_code'),
        (1162, 'code is up_code'),
        (1166, 'code is fn_code'),
        (1167, 'p in frame.f_locals'),
        (1170, "event == 'return'"),
        (1171, 'frame in up_frames'),
        (1174, 'frame in fn_frames'),
        (1177, 'route_active[-1] is frame'),
        (1624, "event == 'call'"),
        (1625, 'code is route_code'),
        (1628, 'code is proposal_code'),
        (1630, 'code is site_code'),
        (1633, 'ep is not None'),
        (1635, 'len(ep) > 0'),
        (1639, 'code is mat_code'),
        (1646, 'code is guard_code'),
        (1652, 'code in restore_codes'),
        (1654, "event == 'return'"),
        (1655, 'proposal_stack[-1][0] is frame'),
        (1657, 'len(arg) >= 1'),
        (1658, 'assignments is not None'),
        (1660, 'mat_active[-1] is frame'),
        (1662, 'code is guard_code'),
        (1662, 'f is frame'),
        (1664, 'route_active[-1] is frame'),
    )),
    '_wire_route': ('listed row, site/upstream paths, revision set, parameter names, mode flags and execution order', (
        (1196, "(field, site) not in tuple(getattr(table, 'WIRE_ROUTE_ROWS', ()))"),
        (1201, '_module_path(fn) != site'),
        (1201, '_module_path(up) != upstream'),
        (1204, 'decision_view is not None'),
        (1208, 'set(expected) != set(rr.DESCRIBED_REVISIONS)'),
        (1212, '_refusal_expected(expected[r]) is not None'),
        (1215, 'fn is not route'),
        (1216, 'paths is not None'),
        (1218, 'p[0] not in fn_sig.parameters'),
        (1222, 'build is not None'),
        (1225, "recording.get('field') != field"),
        (1230, 'route_rules_kwarg is None'),
        (1236, 'builder is not None'),
        (1252, 'fn is not route'),
        (1252, 'up_before > 0'),
        (1266, 'fn is not route'),
    )),
    '_refusing_frame': ('traceback frames by code identity', (
        (1288, 'tb is not None'),
        (1289, 'tb.tb_frame.f_code is code'),
    )),
    '_wire_end_to_end': ('listed rows, site paths, argument shapes, revision set, refusal presence and frame identity', (
        (1299, "(field, site) not in tuple(getattr(table, 'RAISING_WIRE_ROWS', ()))"),
        (1302, '_module_path(fn) != site'),
        (1302, '_module_path(up) != upstream'),
        (1307, 'decision is not None'),
        (1307, 'decision_view is not None'),
        (1310, "recording.get('field') != field"),
        (1313, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
        (1317, 'set(expected) != set(rr.DESCRIBED_REVISIONS)'),
        (1322, 'refusals[r] is None'),
        (1341, 'refusals[r] is not None'),
        (1344, 'raised is None'),
        (1347, 'frame is None'),
        (1347, 'f is frame'),
        (1351, 'raised is not None'),
    )),
    '_refusal_at_successor_only': ('revision ids and refusal presence', (
        (1365, 'r != rr.CHAMPION_REVISION'),
        (1366, 'refusals[successor] is None'),
        (1366, 'refusals[rr.CHAMPION_REVISION] is not None'),
    )),
    '_raised_in': ('traceback frames by code identity', (
        (1374, 'tb is not None'),
        (1375, 'tb.tb_frame.f_code is code'),
    )),
    '_check_refusal': ('the exception type', (
        (1386, 'type(error) is not error_type'),
    )),
    '_wire': ('site paths, revision set, listed rows and outcome kinds', (
        (1394, '_module_path(fn) != site'),
        (1394, '_module_path(up) != upstream'),
        (1397, 'decision_view is not None'),
        (1399, 'set(expected) != set(rr.DESCRIBED_REVISIONS)'),
        (1404, 'refusals[r] is None'),
        (1408, "(field, site) not in tuple(getattr(table, 'RAISING_WIRE_ROWS', ()))"),
        (1424, 'refusals[r] is None'),
        (1430, 'refusals[r] is not None'),
        (1442, "observed[r][0] == 'value'"),
        (1443, 'len(values) == 2'),
        (1447, "kind == 'value'"),
        (1449, "observed[r][0] == 'value'"),
        (1450, 'len(outputs) == 2'),
    )),
    '_derive_possession_control': ('exact scalar type dispatch for flipping the possession leaf', (
        (1475, 'type(current) is bool'),
        (1476, 'type(current) is _np().bool_'),
    )),
    '_engine_global': ('listed row, engine revision, site/upstream paths, arity, scenario field, revision set and key presence', (
        (1500, "(field, site) not in tuple(getattr(table, 'ENGINE_GLOBAL_ROWS', ()))"),
        (1502, 'r != rr.CHAMPION_REVISION'),
        (1503, 'rr.ENGINE_REVISION != successor'),
        (1506, '_module_path(fn) != site'),
        (1506, '_module_path(up) != upstream'),
        (1508, 'len(inspect.signature(up).parameters) == 0'),
        (1514, "recording.get('field') != field"),
        (1522, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
        (1529, 'key in entry'),
        (1567, "'revealed_item' in results['december']"),
        (1568, "'revealed_item' in results['control']"),
        (1569, "'revealed_item' not in results['december']"),
        (1569, "'revealed_item' not in results['control']"),
    )),
    '_april_guarded': ('listed row, production targets, site path, callable distinctness, opt-ins, refusal keys, revision sets and frame identity', (
        (1684, "(field, site) not in tuple(getattr(table, 'APRIL_ONLY_GUARDED_ROWS', ()))"),
        (1686, '(field, site) in APRIL_GUARDED_TARGETS'),
        (1688, '(route_callable, materialization_callable, guard_callable) != expected_targets'),
        (1692, '_module_path(site_fn) != site'),
        (1701, 'len({route_fn.__code__, mat_fn.__code__, guard_fn.__code__}) != 3'),
        (1703, 'tuple(opt_ins) != APRIL_GUARDED_OPT_INS'),
        (1705, 'set(april_expected) != set(APRIL_GUARDED_OPT_INS)'),
        (1709, 'set(refusals) != set(APRIL_GUARDED_OPT_INS)'),
        (1715, 'set(entry) != refusal_combos'),
        (1720, 'parsed is None'),
        (1729, "recording.get('field') != field"),
        (1740, 'combo not in opt_cases'),
        (1754, "opt == 'reference_rest_sleep'"),
        (1755, 'rest_flag is not True'),
        (1755, 'joint_arg is not None'),
        (1759, 'rest_flag is not False'),
        (1759, 'joint_arg is None'),
        (1769, 'len(matching_guard) != len(guard_calls)'),
        (1771, "combo == 'april_april'"),
        (1772, 'raised is not None'),
        (1776, "opt == 'reference_joint_sleep'"),
        (1792, 'raised is None'),
        (1797, 'frame is None'),
        (1797, 'f is frame'),
        (1800, "combo == 'source_mismatch'"),
    )),
    '_refusal_expected': ('the refusal spec shape', (
        (1806, "'raises' in value"),
        (1808, "set(value) != {'raises', 'match'}"),
        (1808, "type(value['raises']) is not str"),
        (1808, "type(value['match']) is not str"),
    )),
    '_discover': ('wrapper identity', (
        (1841, 'function is wrapper'),
    )),
    'run_roster': ('roster ids and wrapper identity', (
        (1859, 'len(set(listed)) != len(listed)'),
        (1860, 'listed.count(t) > 1'),
        (1863, 'e[0] in found'),
        (1879, '(t, wrapper) in EXECUTED'),
        (1879, 't not in bad'),
    )),
}

class ComparisonChokePointTests(unittest.TestCase):
    """Evidence is compared only by same() and differs(), and each requires substantive evidence on both sides."""

    def test_evidence_is_compared_only_by_same_and_differs(self):
        source = Path(witness.__file__).read_text()
        found = {}

        def visit(node, function):
            for child in ast.iter_child_nodes(node):
                name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
                if isinstance(child, ast.Compare) and name not in ('same', 'differs'):
                    found.setdefault(name, []).append(
                        (child.lineno, ast.get_source_segment(source, child).replace('\n', ' ')))
                visit(child, name)
        visit(ast.parse(source), '<module>')
        self.assertEqual(found, {name: list(items) for name, (_, items) in NON_EVIDENCE_COMPARISONS.items()})

    def test_both_primitives_require_substantive_evidence_on_both_sides(self):
        import numpy as np
        for left, right in (([], []), ([1], []), ([], [1]), ({}, {'a': 1}), (None, 1), ([[]], [])):
            with self.subTest(left=left, right=right):
                for primitive in (witness.same, witness.differs):
                    with self.assertRaisesRegex(witness.WitnessError, 'empty evidence'):
                        primitive(left, right)
        record = {'pp': 9, 'extras': np.empty((0, 3))}
        self.assertTrue(witness.same(record, dict(record)))
        self.assertFalse(witness.differs(record, dict(record)))
        self.assertTrue(witness.differs(record, {'pp': 9, 'extras': np.empty((0, 4))}))


class KeyAdmissionTests(unittest.TestCase):
    def test_every_numpy_scalar_type_as_a_key_is_admitted_or_refused_by_name(self):
        import numpy as np
        keys = witness.key_types()
        registry = set(np.sctypeDict.values())
        samples = {np.bool_: True, np.str_: 'a', np.bytes_: b'a', np.datetime64: '2020-01-01'}
        for scalar_type in sorted(registry, key=lambda t: t.__name__):
            try:
                value = (np.timedelta64(1, 'D') if scalar_type is np.timedelta64 else
                         scalar_type(samples.get(scalar_type, 1)))
            except (TypeError, ValueError):
                self.assertNotIn(scalar_type, keys)
                continue
            if type(value) is not scalar_type:
                self.assertNotIn(scalar_type, keys)
                continue
            with self.subTest(type=scalar_type.__name__):
                if scalar_type in keys:
                    self.assertTrue(_canon_equal({value: 9}, {value: 9}))
                else:
                    with self.assertRaisesRegex(witness.WitnessError, 'not an admitted mapping key'):
                        witness._key_form(value)
                    try:
                        mapping = {value: 9}
                    except TypeError:
                        mapping = None
                    if mapping is not None:
                        with self.assertRaisesRegex(witness.WitnessError, 'not an admitted mapping key'):
                            witness._canon(mapping)

    def test_float_keys_are_refused_numpy_or_not(self):
        import numpy as np
        for key in (1.0, np.float16(1), np.float32(1), np.float64(1)):
            with self.subTest(key=type(key).__name__), \
                    self.assertRaisesRegex(witness.WitnessError, 'not an admitted mapping key'):
                witness._canon({key: 9})


class FreezeObligationTests(unittest.TestCase):
    def test_an_open_obligation_is_refused_once_its_part_lands(self):
        obligations = {'x': ('part 3', 'something the freeze needs done')}
        self.assertEqual(freeze_obligation_problems(obligations, ('part 1', 'part 2')), {})
        self.assertIn('has landed', freeze_obligation_problems(obligations, ('part 3',))['x'])

    def test_a_malformed_obligation_is_refused(self):
        for entry in (('part 9', 'something the freeze needs'), ('part 3', ''), 'part 3', ('part 3',)):
            with self.subTest(entry=entry):
                self.assertIn('malformed', freeze_obligation_problems({'x': entry}, ())['x'])

    def test_the_pin_gate_obligations_stay_until_their_part_lands(self):
        # Until part 3 lands, both pin-gate obligations stay listed; part 3 removes them as it delivers and lands.
        if 'part 3' not in _declared_landed():
            self.assertTrue({'pin gate activation detector', 'pin gate receipt-derivation consumer'}
                            <= set(_freeze_obligations()))


class EqualityTests(unittest.TestCase):
    """The equality helper against an independently keyed, generated set: for every ordered pair, the helper says
    equal exactly when the canonical keys are equal."""

    def test_every_ordered_pair_of_the_generated_set(self):
        values = _generated_values()
        findings = []
        for va, ka in values:
            for vb, kb in values:
                if _canon_equal(va, vb) is not (ka == kb):
                    findings.append((repr(va)[:60], repr(vb)[:60], ka == kb))
        self.assertGreater(len(values), 300)
        self.assertEqual(findings[:20], [], f'{len(findings)} disagreements over {len(values) ** 2} ordered pairs')

    def test_the_reported_cases(self):
        import numpy as np
        # A counterexample: a bool key against an int key.
        self.assertFalse(_canon_equal({True: 9}, {1: 9}))
        # A counterexample: empty arrays whose trailing dimensions differ, and an array with an empty inner dimension.
        self.assertFalse(_canon_equal({'pp': 9, 'extras': np.empty((0, 3))}, {'pp': 9, 'extras': np.empty((0, 4))}))
        self.assertFalse(_canon_equal(np.empty((2, 0)), np.empty((0,))))
        self.assertFalse(_canon_equal(np.empty((2, 0)), [[], []]))
        self.assertTrue(_canon_equal(np.empty((2, 0)), np.zeros((2, 0), dtype=np.int64)))

    def test_every_admitted_type_has_representatives(self):
        # The generator is derived from the whitelist: every admitted numpy scalar type appears as a scalar and as
        # an array dtype, including unsigned arrays of positive dimension and 0-d str arrays; mappings with several
        # keys appear too.
        import numpy as np
        values = [v for v, _ in _generated_values()]
        admitted = witness.numpy_scalar_types()
        as_scalar = {type(v) for v in values if type(v) in admitted}
        as_array = {v.dtype.type for v in values if type(v) is np.ndarray and v.ndim >= 1 and v.size}
        as_zero_d = {v.dtype.type for v in values if type(v) is np.ndarray and v.ndim == 0}
        self.assertEqual((as_scalar, as_array, as_zero_d), (set(admitted), set(admitted), set(admitted)))
        self.assertTrue({bool, int, float, str, list, tuple, dict, type(None)} <= {type(v) for v in values})
        self.assertTrue(any(type(v) is dict and len(v) >= 2 for v in values))
        self.assertTrue(any(witness._is_named_tuple(v) for v in values))
        jax_types = {np.asarray(v).dtype.type for v in values if witness._is_jax_array(v) and v.size}
        self.assertTrue(jax_types and jax_types <= set(admitted))

    def test_every_numpy_scalar_type_is_admitted_or_refused_by_name(self):
        # numpy's own registry: each concrete scalar type is admitted (and compares) or refused by name, as a scalar
        # and as an array dtype.
        import numpy as np
        admitted = witness.numpy_scalar_types()
        registry = set(np.sctypeDict.values())
        for code in np.typecodes['All']:
            try:
                registry.add(np.dtype(code).type)
            except TypeError:
                pass
        self.assertTrue(admitted <= registry)
        for scalar_type in sorted(registry, key=lambda t: t.__name__):
            try:
                array = np.zeros(2, dtype=scalar_type)
            except (TypeError, ValueError):
                self.assertNotIn(scalar_type, admitted)     # not constructible as an array: never admitted
                continue
            with self.subTest(type=scalar_type.__name__):
                if scalar_type in admitted:
                    self.assertTrue(_canon_equal(array, array.copy()))
                    self.assertTrue(_canon_equal(array[0], array[1]))
                else:
                    with self.assertRaisesRegex(witness.WitnessError, 'not admitted|not an admitted'):
                        _canon_equal(array, array)
                    if type(array[0]) is scalar_type:
                        with self.assertRaisesRegex(witness.WitnessError, 'not an admitted'):
                            _canon_equal(array[0], array[0])

    def test_every_dtype_kind_is_admitted_or_refused_by_name(self):
        import numpy as np
        admitted = witness.numpy_scalar_types()
        for code in np.typecodes['All']:
            try:
                array = np.zeros(1, dtype=code)
            except (TypeError, ValueError):
                continue
            with self.subTest(code=code, kind=array.dtype.kind):
                if array.dtype.type in admitted:
                    self.assertTrue(_canon_equal(array, array.copy()))
                else:
                    with self.assertRaisesRegex(witness.WitnessError, 'not admitted'):
                        _canon_equal(array, array)

    def test_subclasses_and_extended_floats_are_refused_before_conversion(self):
        # Counterexamples: a masked array or masked scalar would lose its mask in conversion; long double recursed.
        import numpy as np
        for value in (np.ma.array([9], mask=[True]), np.ma.masked, np.ma.array([9]), np.matrix([[1]]),
                      np.rec.array([(1,)], dtype=[('a', 'i8')]), np.longdouble(1), np.array([1], dtype=np.longdouble),
                      np.clongdouble(1)):
            with self.subTest(value=type(value).__name__), \
                    self.assertRaisesRegex(witness.WitnessError, 'not admitted|not an admitted'):
                _canon_equal(value, 0)

    def test_named_tuples_compare_by_every_field_and_only_with_named_tuples(self):
        self.assertTrue(_canon_equal(_Decision(True, 1), _Decision(True, 1.0)))
        # A missing field, a renamed field, and the same values as a plain tuple or a mapping.
        self.assertFalse(_canon_equal(_Decision(True, 1), _DecisionOwnerOnly(True)))
        self.assertFalse(_canon_equal(_Decision(True, 1), _DecisionRenamed(True, 1)))
        self.assertFalse(_canon_equal(_Decision(True, 1), (True, 1)))
        self.assertFalse(_canon_equal(_Decision(True, 1), {'owner': True, 'charge': 1}))
        with self.assertRaisesRegex(witness.WitnessError, 'not an admitted'):
            _canon_equal(_DecisionSubclass(True, 1), _DecisionSubclass(True, 1))

    def test_jax_arrays_compare_only_with_jax_arrays_of_the_same_shape(self):
        import numpy as np
        jnp = _jax_numpy()
        self.assertTrue(_canon_equal(jnp.asarray([1, 2]), jnp.asarray([1.0, 2.0])))
        self.assertFalse(_canon_equal(jnp.asarray([1, 2]), np.array([1, 2])))
        self.assertFalse(_canon_equal(jnp.asarray([1, 2]), np.array([[1, 2]])))
        self.assertFalse(_canon_equal(jnp.asarray([1, 2]), jnp.asarray([[1, 2]])))
        self.assertFalse(_canon_equal(jnp.zeros((0, 3)), jnp.zeros((0, 4))))
        self.assertFalse(_canon_equal(jnp.asarray(1), 1))
        self.assertFalse(_canon_equal(jnp.asarray([True]), jnp.asarray([1])))

    def test_jax_dtypes_follow_the_admitted_scalar_types(self):
        import numpy as np
        jnp = _jax_numpy()
        admitted = witness.numpy_scalar_types()
        for code in np.typecodes['All']:
            try:
                array = jnp.zeros(2, dtype=code)
            except (TypeError, ValueError):
                continue
            with self.subTest(code=code):
                if np.asarray(array).dtype.type in admitted:
                    self.assertTrue(_canon_equal(array, jnp.zeros(2, dtype=code)))
                else:
                    with self.assertRaisesRegex(witness.WitnessError, 'not admitted'):
                        _canon_equal(array, array)
        with self.assertRaisesRegex(witness.WitnessError, 'not admitted'):
            _canon_equal(jnp.zeros(2, dtype=jnp.bfloat16), jnp.zeros(2, dtype=jnp.bfloat16))

    def test_a_tracer_is_not_a_concrete_jax_array(self):
        import jax
        jnp = _jax_numpy()
        with self.assertRaisesRegex(witness.WitnessError, 'not an admitted'):
            jax.jit(lambda x: _canon_equal(x, x) and x)(jnp.zeros(2))

    def test_values_outside_the_grammar_are_refused_by_name(self):
        import numpy as np
        for value in ({1.5: 1}, {None: 1}, {(1,): 1}, set(), frozenset(), b'x', 1j, float('nan'),
                      np.array([1j]), np.array([None], dtype=object), object(), np.datetime64('2020-01-01'),
                      [set()], {'a': b'x'}, np.array([b'x'])):
            with self.subTest(value=repr(value)), self.assertRaisesRegex(witness.WitnessError, 'equality grammar'):
                _canon_equal(value, value)



class EmptyEvidenceTests(_KernelFixture):
    """Expected values, rows, mappings and evidence refuse empty and non-identifying input."""

    def test_empty_recorded_inputs_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'recorded inputs'):
            witness._call(_witness_runner, {})
        with self.assertRaisesRegex(witness.WitnessError, 'recorded inputs'):
            witness._call(_witness_runner, {'args': [], 'kwargs': {}})

    def test_empty_census_rows_are_refused(self):
        # A counterexample: a query returning [{}] with the expected row {}.
        sha = self.write('positive.json', {'moves': ['grudge']})
        for row in ({}, [], '', None, {'move': ''}, [None]):
            with self.subTest(row=row), self.assertRaisesRegex(witness.WitnessError, 'empty'):
                witness.register_census_query('grudge_source', 'empty', _empty_rows, positive='positive.json',
                                              positive_sha256=sha, expected_row=row)

    def test_evidence_must_hold_a_scalar(self):
        import numpy as np
        for value in (np.zeros((2, 0), dtype=np.int32), np.zeros((0,)), [[], []], [], {}, {'a': []}, None,
                      {'a': np.zeros((0, 3))}, [None]):
            with self.subTest(value=repr(value)), self.assertRaisesRegex(witness.WitnessError, 'empty'):
                witness._nonempty(value, 'evidence')
        # A shaped empty extra inside an otherwise substantive record stays allowed.
        self.assertIsNone(witness._nonempty({'pp': 9, 'extras': np.empty((0, 3))}, 'evidence'))

    def test_empty_expected_outputs_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'empty'):
            witness._nonempty([], 'an expected output')
        with self.assertRaisesRegex(witness.WitnessError, 'empty'):
            witness._nonempty({}, 'an expected output')
        self.assertIsNone(witness._nonempty(0, 'an expected output'))
        self.assertIsNone(witness._nonempty(False, 'an expected output'))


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

    def test_a_coincident_entry_is_only_for_a_listed_field_with_its_registered_test(self):
        witnesses = self._all((UNVERIFIED, 'part 1'))
        witnesses['phazing_switch_in'] = ('coincident', 'docs/proof.md', 'd' * 64)
        self.assertIn('kernel_coincident', kernel_witness_problems(witnesses, (), markers={})['phazing_switch_in'])
        markers = {'tests.test_x.T.test_coincident': ('coincident', ('phazing_switch_in', 'docs/proof.md'))}
        self.assertEqual(kernel_witness_problems(witnesses, (), markers=markers), {})
        witnesses['truant_state'] = ('coincident', 'docs/proof.md', 'd' * 64)
        self.assertIn('COINCIDENT_FIELDS', kernel_witness_problems(witnesses, (), markers=markers)['truant_state'])

    def test_a_census_is_only_for_an_unreachable_rule_with_its_registered_test(self):
        witnesses = self._all((UNVERIFIED, 'part 1'))
        witnesses['grudge_source'] = ('census', 'data/formats.json', 'c' * 64)
        self.assertIn('kernel_census', kernel_witness_problems(witnesses, (), markers={})['grudge_source'])
        markers = {'tests.test_x.T.test_census': ('census', ('grudge_source', 'data/formats.json'))}
        self.assertEqual(kernel_witness_problems(witnesses, (), markers=markers), {})
        other = {'tests.test_x.T.test_census': ('census', ('grudge_source', 'data/other.json'))}
        self.assertIn('kernel_census', kernel_witness_problems(witnesses, (), markers=other)['grudge_source'])
        witnesses['truant_state'] = ('census', 'data/formats.json', 'c' * 64)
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
        # A counterexample: a site charging by itself names an enrolled Pressure reader with no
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
        # A counterexample: a branch on the successor revision that returns a constant.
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

    def test_the_coincident_fields_are_exactly_the_reviewed_one(self):
        self.assertEqual(_coincident_fields(), EXPECTED_COINCIDENT_FIELDS)

    def test_the_admitted_format_is_the_engine_s(self):
        from gpu_engine import g3rb_views
        from tests import replay_rule_enrolment as table
        self.assertEqual(table.ADMITTED_FORMAT, g3rb_views.FORMAT)

    def test_the_rows_allowed_an_expected_refusal_are_exactly_the_reviewed_one(self):
        from tests import replay_rule_enrolment as table
        self.assertEqual(tuple(getattr(table, 'RAISING_WIRE_ROWS', ())), EXPECTED_RAISING_WIRE_ROWS)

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
        # A counterexample: an undecorated helper method named as the witness.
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
        # A counterexample: a constant return is a value, not a refusal.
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


# ---- v12 witness fixtures & tests (binding kinds, route mode, engine-global, projection, April-only guarded) ---

def _v12_upstream_compiled(*, compiled_rules):
    return 1 if compiled_rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0


def _v12_upstream_revision(*, simulator_revision):
    return 1 if simulator_revision == rr.CHAMPION_REVISION else 0


def _v12_upstream_varkw(**kwargs):
    return 1 if kwargs['rules'].pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0


def _v12_upstream_pos_or_kw(base, rules):
    return base + (1 if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0)


def _v12_upstream_complex(rules):
    """Returns a non-grammar wrapper carrying substantive leaves; decision_view extracts the leaf."""
    charge = 1 if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0
    return {('slot', 0): charge, 'charge': charge}


def _v12_decision_leaf(made):
    return {'charge': made['charge']}


def _v12_upstream_same_leaf(rules):
    """Different unprojected noise, identical substantive leaf."""
    tag = 'a' if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 'b'
    return {'charge': 1, 'noise': tag}


def _v12_fold_nested_context(context, base):
    return base - context['items']['removed']


def _v12_fold_from_complex(decision, base):
    return base - decision['charge']


def _v12_route_internal(base, *, rules):
    """Consumer that calls the upstream internally (like tracker_leaves -> copied_charges)."""
    return base - _upstream_charge(rules=rules)


def _v12_route_separate(context, base, *, rules):
    """Production route calling producer then consumer with only the decision path changing."""
    charge = _upstream_charge(rules=rules)
    updated = {'items': {'removed': charge, 'revealed': context['items']['revealed']}}
    return _v12_fold_nested_context(updated, base)


def _v12_route_unrelated_carry(context, base, *, rules):
    """Counterexample: route also alters an unrelated carry field between revisions."""
    charge = _upstream_charge(rules=rules)
    updated = {'items': {'removed': charge, 'revealed': 'Leftovers' if charge else 'Choice Band'}}
    return _v12_fold_nested_context(updated, base)


def _v12_consumer_independent(context, base):
    """Counterexample: consumer ignores the decision leaf and reads an unrelated field."""
    return base - (1 if context['items']['revealed'] == 'Leftovers' else 0)


def _v12_route_independent_consumer(context, base, *, rules):
    """Route calling producer then an independent consumer that ignores the decision."""
    charge = _upstream_charge(rules=rules)
    updated = {'items': {'removed': charge, 'revealed': 'Leftovers'}}
    return _v12_consumer_independent(updated, base)


def _v12_route_no_producer(context, base, *, rules):
    """Counterexample: route runs consumer without invoking the upstream producer inside the route."""
    charge = 1 if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0
    updated = {'items': {'removed': charge, 'revealed': context['items']['revealed']}}
    return _v12_fold_nested_context(updated, base)


def _v12_route_producer_after_consumer(context, base, *, rules):
    """Counterexample: consumer runs before producer on the route."""
    out = _v12_fold_nested_context(context, base)
    _upstream_charge(rules=rules)
    return out


class WireFoldV12BindingAndRouteTests(_Isolated):
    """Section (a): closed binding kinds, signature binding, closed decision paths and non-raising route mode."""

    def setUp(self):
        super().setUp()
        witness.register_view(SELF, 'same', _same_value)
        witness.register_view(SELF, 'leaf', _v12_decision_leaf)

    def _run(self, **kw):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', (('pressure_extra_pp', SELF),)):
            base = dict(callable=SELF_MODULE + '._fold_charge', upstream=SELF,
                        upstream_callable=SELF_MODULE + '._upstream_charge',
                        field='pressure_extra_pp', decision='charge', view='same',
                        kwargs={'view': {'caller_pp': 10, 'callee_pp': 10}},
                        expected={r: 10 - _upstream_charge(rr.described_rules(r)) for r in rr.DESCRIBED_REVISIONS})
            base.update(kw)
            witness.wire_fold_witness(SELF, **base)(lambda self: None)(self)

    def test_record_compiled_and_revision_bindings_work(self):
        self._run(binding_kind='record')
        self._run(binding_kind='compiled', upstream_callable=SELF_MODULE + '._v12_upstream_compiled',
                  rules_kwarg='compiled_rules')
        self._run(binding_kind='revision', upstream_callable=SELF_MODULE + '._v12_upstream_revision',
                  rules_kwarg='simulator_revision')

    def test_closed_decision_field_path_and_decision_view_work(self):
        self._run(callable=SELF_MODULE + '._v12_fold_nested_context',
                  decision=('context', 'items', 'removed'),
                  kwargs={'context': {'items': {'removed': 0, 'revealed': 'Leftovers'}}, 'base': 10})
        self._run(callable=SELF_MODULE + '._v12_fold_from_complex',
                  upstream_callable=SELF_MODULE + '._v12_upstream_complex',
                  decision='decision', decision_view='leaf', kwargs={'base': 10})

    def test_non_raising_production_route_internal_and_separate_work(self):
        # Internal upstream (fn is route, like tracker_leaves -> copied_charges).
        self._run(callable=SELF_MODULE + '._v12_route_internal',
                  route_callable=SELF_MODULE + '._v12_route_internal',
                  route_rules_kwarg='rules', decision=None, kwargs={'base': 10})
        # Separate producer -> consumer on one route with nested decision path.
        self._run(callable=SELF_MODULE + '._v12_fold_nested_context',
                  route_callable=SELF_MODULE + '._v12_route_separate',
                  route_rules_kwarg='rules', decision=('context', 'items', 'removed'),
                  kwargs={'context': {'items': {'removed': 0, 'revealed': 'Leftovers'}}, 'base': 10})

    def test_unknown_binding_kind_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'unknown binding_kind'):
            self._run(binding_kind='host')

    def test_substituted_binding_keyword_or_positional_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'reserved'):
            self._run(upstream_kwargs={'rules': 'substituted'})
        with self.assertRaisesRegex(witness.WitnessError, 'collides'):
            self._run(upstream_callable=SELF_MODULE + '._v12_upstream_pos_or_kw',
                      upstream_args=(1, 'positional_collision'))

    def test_ignored_or_var_kwargs_binding_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'no explicit keyword parameter'):
            self._run(upstream_callable=SELF_MODULE + '._v12_upstream_varkw')
        with self.assertRaisesRegex(witness.WitnessError, 'does not change'):
            self._run(upstream_callable=SELF_MODULE + '._constant_upstream')

    def test_reversed_revisions_are_refused(self):
        rev_a, rev_b = rr.DESCRIBED_REVISIONS
        reversed_expected = {rev_a: 10 - _upstream_charge(rr.described_rules(rev_b)),
                             rev_b: 10 - _upstream_charge(rr.described_rules(rev_a))}
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            self._run(expected=reversed_expected)

    def test_identical_substantive_upstream_decisions_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not change'):
            self._run(callable=SELF_MODULE + '._v12_fold_from_complex',
                      upstream_callable=SELF_MODULE + '._v12_upstream_same_leaf',
                      decision='decision', decision_view='leaf', kwargs={'base': 10})

    def test_independently_recomputed_downstream_result_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected|same output'):
            self._run(callable=SELF_MODULE + '._independent_charge')
        with self.assertRaisesRegex(witness.WitnessError, 'expected|same output'):
            self._run(callable=SELF_MODULE + '._v12_consumer_independent',
                      route_callable=SELF_MODULE + '._v12_route_independent_consumer',
                      route_rules_kwarg='rules', decision=('context', 'items', 'removed'),
                      kwargs={'context': {'items': {'removed': 0, 'revealed': 'Leftovers'}}, 'base': 10})

    def test_unrelated_changed_carry_on_route_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'unrelated carry'):
            self._run(callable=SELF_MODULE + '._v12_fold_nested_context',
                      route_callable=SELF_MODULE + '._v12_route_unrelated_carry',
                      route_rules_kwarg='rules', decision=('context', 'items', 'removed'),
                      kwargs={'context': {'items': {'removed': 0, 'revealed': 'Leftovers'}}, 'base': 10})

    def test_producer_called_separately_outside_consumer_route_is_refused(self):
        # Even if producer ran separately before the witness, the route itself did not run it.
        _upstream_charge(rules=rr.described_rules(rr.CHAMPION_REVISION))
        with self.assertRaisesRegex(witness.WitnessError, 'did not execute'):
            self._run(callable=SELF_MODULE + '._v12_fold_nested_context',
                      route_callable=SELF_MODULE + '._v12_route_no_producer',
                      route_rules_kwarg='rules', decision=('context', 'items', 'removed'),
                      kwargs={'context': {'items': {'removed': 0, 'revealed': 'Leftovers'}}, 'base': 10})
        with self.assertRaisesRegex(witness.WitnessError, 'did not run before|expected'):
            self._run(callable=SELF_MODULE + '._v12_fold_nested_context',
                      route_callable=SELF_MODULE + '._v12_route_producer_after_consumer',
                      route_rules_kwarg='rules', decision=('context', 'items', 'removed'),
                      kwargs={'context': {'items': {'removed': 0, 'revealed': 'Leftovers'}}, 'base': 10})

    def test_unlisted_row_or_refusal_in_route_mode_is_refused(self):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', ()), \
                self.assertRaisesRegex(witness.WitnessError, 'WIRE_ROUTE_ROWS'):
            witness.wire_fold_witness(
                SELF, callable=SELF_MODULE + '._v12_route_internal', upstream=SELF,
                upstream_callable=SELF_MODULE + '._upstream_charge', field='pressure_extra_pp',
                decision=None, view='same', route_callable=SELF_MODULE + '._v12_route_internal',
                route_rules_kwarg='rules', kwargs={'base': 10},
                expected={r: 10 - _upstream_charge(rr.described_rules(r)) for r in rr.DESCRIBED_REVISIONS},
            )(lambda self: None)(self)
        with self.assertRaisesRegex(witness.WitnessError, 'non-raising'):
            self._run(callable=SELF_MODULE + '._v12_route_internal',
                      route_callable=SELF_MODULE + '._v12_route_internal',
                      route_rules_kwarg='rules', decision=None, kwargs={'base': 10},
                      expected={rr.CHAMPION_REVISION: 9,
                                rr.SUCCESSOR_REVISION: {'raises': 'builtins.ValueError', 'match': 'no'}})


# ---- Section (b): Engine-global fixtures & tests ----

def _v12_eg_install(inputs):
    return {
        'present': list(inputs['present']),
        'item_removed': list(inputs['item_removed']),
        'revealed_item': list(inputs['revealed_item']),
    }


def _v12_eg_zero_arg():
    return {'present': [True, True], 'item_removed': [True, False], 'revealed_item': ['Leftovers', 'Lum Berry']}


def _v12_eg_encode(carry, slot):
    present = bool(carry['present'][slot])
    removed = bool(carry['item_removed'][slot])
    return {'item_removed': removed, 'item_held': int(present and not removed),
            'revealed_item': carry['revealed_item'][slot]}


def _v12_eg_constant_encode(carry, slot):
    return {'item_removed': False, 'item_held': 1, 'revealed_item': carry['revealed_item'][slot]}


def _v12_eg_build_up(inputs):
    return {'args': [inputs]}


def _v12_eg_build_site(inputs):
    return {'kwargs': {'slot': inputs['slot']}}


class EngineGlobalHelperTests(_Isolated):
    """Section (b): engine-global disposition (real December install path -> encode + derived no-strip control)."""

    def setUp(self):
        super().setUp()
        witness.register_builder(SELF, 'eg_up', _v12_eg_build_up)
        witness.register_builder(SELF, 'eg_site', _v12_eg_build_site)
        witness.register_view(SELF, 'same', _same_value)

    def _scenario(self, name='eg.json', **overrides):
        inputs = {'present': [True, True], 'item_removed': [True, False],
                  'revealed_item': ['Leftovers', 'Lum Berry'], 'slot': 0}
        data = {
            'field': 'knocked_off_item', 'actor': 'p2', 'member': 'Snorlax', 'decision_boundary': 'turn-4-switch',
            'inputs': inputs,
            'records': {
                rr.CHAMPION_REVISION: {
                    'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                    'possession': {'present': True, 'item_removed': False, 'item_held': 1, 'revealed_item': 'Leftovers'},
                    'metadata': {'turn': 4},
                },
                rr.SUCCESSOR_REVISION: {
                    'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                    'possession': {'present': True, 'item_removed': True, 'item_held': 0, 'revealed_item': 'Leftovers'},
                    'metadata': {'turn': 4},
                },
            },
        }
        data.update(overrides)
        return self.write(name, data)

    def _run(self, sha=None, scenario='eg.json', engine_rev=None, **kw):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self._scenario(scenario) if sha is None else sha
        engine_rev = rr.SUCCESSOR_REVISION if engine_rev is None else engine_rev
        with mock.patch.object(table, 'ENGINE_GLOBAL_ROWS', (('knocked_off_item', SELF),)), \
                mock.patch.object(rr, 'ENGINE_REVISION', engine_rev):
            base = dict(
                field='knocked_off_item', callable=SELF_MODULE + '._v12_eg_encode',
                upstream=SELF, upstream_callable=SELF_MODULE + '._v12_eg_install',
                scenario=scenario, sha256=sha, build_upstream='eg_up', build_site_inputs='eg_site',
                carry_slot='carry', possession_path=('item_removed',), present_path=('present',),
                member_slot=0, view='same',
                december_expected={'item_removed': True, 'item_held': 0, 'revealed_item': 'Leftovers'},
                control_expected={'item_removed': False, 'item_held': 1, 'revealed_item': 'Leftovers'},
            )
            base.update(kw)
            witness.engine_global_fold_witness(SELF, **base)(lambda self: None)(self)

    def test_december_install_through_observation_and_derived_control_pass(self):
        self._run()

    def test_recordings_differing_only_in_metadata_are_refused(self):
        same_pos = {'present': True, 'item_removed': True, 'item_held': 0, 'revealed_item': 'Leftovers'}
        sha = self._scenario('meta.json', records={
            rr.CHAMPION_REVISION: {'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                                   'possession': same_pos, 'metadata': {'label': 'april'}},
            rr.SUCCESSOR_REVISION: {'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                                    'possession': same_pos, 'metadata': {'label': 'dec'}},
        })
        with self.assertRaisesRegex(witness.WitnessError, 'possession consequence'):
            self._run(sha=sha, scenario='meta.json')

    def test_wrong_slot_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'no strip observed|out of range'):
            self._run(member_slot=1)
        with self.assertRaisesRegex(witness.WitnessError, 'out of range'):
            self._run(member_slot=5)

    def test_absent_member_is_refused(self):
        sha = self._scenario('absent.json', inputs={
            'present': [False, True], 'item_removed': [True, False],
            'revealed_item': ['Leftovers', 'Lum Berry'], 'slot': 0,
        })
        with self.assertRaisesRegex(witness.WitnessError, 'absent'):
            self._run(sha=sha, scenario='absent.json')

    def test_no_observed_strip_is_refused(self):
        sha = self._scenario('nostrip.json', inputs={
            'present': [True, True], 'item_removed': [False, False],
            'revealed_item': ['Leftovers', 'Lum Berry'], 'slot': 0,
        })
        with self.assertRaisesRegex(witness.WitnessError, 'no strip observed'):
            self._run(sha=sha, scenario='nostrip.json')

    def test_fabricated_replacement_carry_is_refused(self):
        observed = {'present': [True, True], 'item_removed': [True, False], 'revealed_item': ['Leftovers', 'Lum Berry']}
        fabricated = {'present': [True, False], 'item_removed': [False, False], 'revealed_item': ['Choice Band', 'None']}
        with self.assertRaisesRegex(witness.WitnessError, 'alters leaves outside'):
            witness._verify_derived_carry(observed, fabricated, ('item_removed',), 0, SELF)

    def test_unrelated_carry_changes_are_refused(self):
        observed = {'present': [True, True], 'item_removed': [True, False], 'revealed_item': ['Leftovers', 'Lum Berry']}
        altered = {'present': [True, True], 'item_removed': [False, True], 'revealed_item': ['Leftovers', 'Lum Berry']}
        with self.assertRaisesRegex(witness.WitnessError, 'alters leaves outside'):
            witness._verify_derived_carry(observed, altered, ('item_removed',), 0, SELF)

    def test_constant_held_column_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected|same output'):
            self._run(callable=SELF_MODULE + '._v12_eg_constant_encode')

    def test_claiming_april_execution_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'successor engine, never April'):
            self._run(engine_rev=rr.CHAMPION_REVISION)
        sha = self._scenario('april.json', april_engine_executed=True)
        with self.assertRaisesRegex(witness.WitnessError, 'never claim April'):
            self._run(sha=sha, scenario='april.json')

    def test_zero_argument_upstream_predicate_and_unlisted_row_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'zero-argument predicate'):
            self._run(upstream_callable=SELF_MODULE + '._v12_eg_zero_arg')
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self._scenario('unlisted.json')
        with mock.patch.object(table, 'ENGINE_GLOBAL_ROWS', ()), \
                mock.patch.object(rr, 'ENGINE_REVISION', rr.SUCCESSOR_REVISION), \
                self.assertRaisesRegex(witness.WitnessError, 'ENGINE_GLOBAL_ROWS'):
            witness.engine_global_fold_witness(
                SELF, field='knocked_off_item', callable=SELF_MODULE + '._v12_eg_encode',
                upstream=SELF, upstream_callable=SELF_MODULE + '._v12_eg_install',
                scenario='unlisted.json', sha256=sha, build_upstream='eg_up', build_site_inputs='eg_site',
                carry_slot='carry', possession_path=('item_removed',), present_path=('present',),
                member_slot=0, view='same',
                december_expected={'item_removed': True, 'item_held': 0, 'revealed_item': 'Leftovers'},
                control_expected={'item_removed': False, 'item_held': 1, 'revealed_item': 'Leftovers'},
            )(lambda self: None)(self)


# ---- Section (c1): Revision-invariant projection fixtures & tests ----

def _v12_proj_parser(events):
    return {
        'counts': events['counts'],
        'skipped': events['skipped'],
        'refunded': events['refunded'],
        'pending': events['pending'],
        'label': events.get('label', 'a'),
    }


def _v12_proj_constant(events):
    return {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0}


def _v12_proj_build(inputs):
    return {'args': [inputs]}


class RevisionInvariantProjectionHelperTests(_Isolated):
    """Section (c1): reviewed revision-invariant public Rest projection."""

    def setUp(self):
        super().setUp()
        witness.register_builder(SELF, 'proj', _v12_proj_build)
        witness.register_view(SELF, 'same', _same_value)

    def _pair(self, name='proj.json', **overrides):
        chron = ['|move|p1a: Snorlax|Rest', '|cant|p1a: Snorlax|slp', '|switch|p1a: Zapdos', '|switch|p1a: Snorlax']
        inputs = {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0}
        data = {
            'field': 'sleep_skipped_time_refund',
            'records': {
                rr.CHAMPION_REVISION: {
                    'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                    'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                    'public_chronology': chron, 'hidden': {'time': 2, 'skippedTime': 1}, 'inputs': inputs,
                },
                rr.SUCCESSOR_REVISION: {
                    'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                    'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                    'public_chronology': chron, 'hidden': {'time': 3, 'skippedTime': 0}, 'inputs': inputs,
                },
            },
        }
        data.update(overrides)
        return self.write(name, data)

    def _ctrl(self, name='proj_ctrl.json', inputs=None, field='sleep_skipped_time_refund'):
        inputs = {'counts': 3, 'skipped': 2, 'refunded': 1, 'pending': 1} if inputs is None else inputs
        return self.write(name, {'field': field, 'control': {'provenance': PROVENANCE, 'inputs': inputs}})

    def _run(self, sha=None, scenario='proj.json', csha=None, control='proj_ctrl.json', **kw):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self._pair(scenario) if sha is None else sha
        csha = self._ctrl(control) if csha is None else csha
        with mock.patch.object(table, 'REVISION_INVARIANT_PROJECTION_ROWS', (('sleep_skipped_time_refund', SELF),)):
            base = dict(
                field='sleep_skipped_time_refund', callable=SELF_MODULE + '._v12_proj_parser',
                scenario=scenario, sha256=sha, build='proj', view='same',
                expected={'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0},
                control=control, control_sha256=csha,
                control_expected={'counts': 3, 'skipped': 2, 'refunded': 1, 'pending': 1},
            )
            base.update(kw)
            witness.revision_invariant_projection_witness(SELF, **base)(lambda self: None)(self)

    def test_valid_projection_and_changed_attempt_control_pass(self):
        self._run()

    def test_wrong_field_is_refused(self):
        sha = self._pair('wf.json', field='pressure_extra_pp')
        with self.assertRaisesRegex(witness.WitnessError, 'not recorded for'):
            self._run(sha=sha, scenario='wf.json')

    def test_missing_or_empty_hidden_evidence_is_refused(self):
        sha = self._pair('nohid.json', records={
            rr.CHAMPION_REVISION: {
                'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                'public_chronology': ['|move|Rest'], 'hidden': {}, 'inputs': {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0},
            },
            rr.SUCCESSOR_REVISION: {
                'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                'public_chronology': ['|move|Rest'], 'hidden': {'time': 3, 'skippedTime': 0},
                'inputs': {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0},
            },
        })
        with self.assertRaisesRegex(witness.WitnessError, 'lacks hidden'):
            self._run(sha=sha, scenario='nohid.json')

    def test_identical_hidden_consequences_are_refused(self):
        chron = ['|move|Rest', '|switch|out', '|switch|in']
        inp = {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0}
        sha = self._pair('samehid.json', records={
            r: {'provenance': dict(PROVENANCE, revision=r), 'sleeper': 'p1:Snorlax', 'departure': True,
                'reentry': True, 'public_chronology': chron, 'hidden': {'time': 2, 'skippedTime': 1}, 'inputs': inp}
            for r in rr.DESCRIBED_REVISIONS
        })
        with self.assertRaisesRegex(witness.WitnessError, 'hidden sleep state does not differ'):
            self._run(sha=sha, scenario='samehid.json')

    def test_differing_public_histories_are_refused(self):
        inp = {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0}
        sha = self._pair('diffpub.json', records={
            rr.CHAMPION_REVISION: {
                'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                'public_chronology': ['|move|Rest', '|cant|slp'], 'hidden': {'time': 2, 'skippedTime': 1}, 'inputs': inp,
            },
            rr.SUCCESSOR_REVISION: {
                'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                'public_chronology': ['|move|Rest', '|cant|slp', '|cant|slp'], 'hidden': {'time': 3, 'skippedTime': 0}, 'inputs': inp,
            },
        })
        with self.assertRaisesRegex(witness.WitnessError, 'same public chronology'):
            self._run(sha=sha, scenario='diffpub.json')

    def test_unchanged_control_is_refused(self):
        # Changing only a non-projected label while keeping the projected ledger identical is refused.
        csha = self._ctrl('labelonly.json', inputs={'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0, 'label': 'b'})
        with self.assertRaisesRegex(witness.WitnessError, 'expects no change'):
            self._run(csha=csha, control='labelonly.json',
                      control_expected={'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0, 'label': 'b'})

    def test_constant_projection_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'positive control gives'):
            self._run(callable=SELF_MODULE + '._v12_proj_constant')

    def test_missing_reentry_and_zero_skipped_run_are_refused(self):
        chron = ['|move|Rest', '|switch|out']
        inp = {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0}
        sha = self._pair('noreentry.json', records={
            rr.CHAMPION_REVISION: {'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                                   'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': False,
                                   'public_chronology': chron, 'hidden': {'time': 2, 'skippedTime': 1}, 'inputs': inp},
            rr.SUCCESSOR_REVISION: {'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                                    'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': False,
                                    'public_chronology': chron, 'hidden': {'time': 3, 'skippedTime': 0}, 'inputs': inp},
        })
        with self.assertRaisesRegex(witness.WitnessError, 'departure and re-entry'):
            self._run(sha=sha, scenario='noreentry.json')
        zero_inp = {'counts': 2, 'skipped': 0, 'refunded': 0, 'pending': 0}
        zsha = self._pair('zeroskip.json', records={
            rr.CHAMPION_REVISION: {'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                                   'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                                   'public_chronology': chron, 'hidden': {'time': 2, 'skippedTime': 1}, 'inputs': zero_inp},
            rr.SUCCESSOR_REVISION: {'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                                    'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                                    'public_chronology': chron, 'hidden': {'time': 3, 'skippedTime': 0}, 'inputs': zero_inp},
        })
        with self.assertRaisesRegex(witness.WitnessError, 'nonzero skipped run'):
            self._run(sha=zsha, scenario='zeroskip.json', expected=zero_inp)


# ---- Section (c2): April-only guarded reconstruction fixtures & tests ----

def _v12_sleep_site(hypotheses):
    return [{'sleeper': hypotheses[0], 'time': 2, 'skippedTime': 1}] if hypotheses else []


def _v12_joint_proposal(hypotheses, accept=True, run_site=True):
    if not accept:
        if run_site:
            _v12_sleep_site(hypotheses)
        return None, {'status': 'REJECTED'}
    rows = _v12_sleep_site(hypotheses) if run_site else [{'sleeper': 'Snorlax', 'time': 2, 'skippedTime': 1}]
    return rows, {'status': 'ACCEPTED'}


def _v12_guard(server_revision, source_revision):
    if server_revision != rr.CHAMPION_REVISION:
        raise ValueError('reference sleep server revision mismatch')
    if source_revision != rr.CHAMPION_REVISION:
        raise ValueError('reference sleep source revision mismatch')


def _v12_restore(payload):
    return {'restored': payload}


def _v12_materialize(*, server_revision, source_revision, reference_rest_sleep=False, reference_joint_sleep=None,
                     mode='ok'):
    if mode == 'restore_before_guard':
        _v12_restore({'early': True})
    if mode == 'wrong_guard_rev':
        _v12_guard(rr.CHAMPION_REVISION, rr.CHAMPION_REVISION)
    else:
        _v12_guard(server_revision, source_revision)
    if mode == 'return_none':
        _v12_restore({'kind': 'none'})
        return None
    payload = {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2} if reference_rest_sleep else {
        'kind': 'joint', 'assignments': reference_joint_sleep}
    return _v12_restore(payload)


def _v12_factory(opt_in, server_revision, source_revision, *, hypotheses=('Snorlax',), mode='ok'):
    if mode == 'bare_guard':
        _v12_guard(server_revision, source_revision)
        return {'restored': {'kind': 'bare'}}
    if mode == 'factory_refuses' and (server_revision != rr.CHAMPION_REVISION or source_revision != rr.CHAMPION_REVISION):
        try:
            _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                             reference_rest_sleep=(opt_in == 'reference_rest_sleep'),
                             reference_joint_sleep=None if opt_in == 'reference_rest_sleep' else [{'sleeper': 'Snorlax', 'time': 2, 'skippedTime': 1}])
        except ValueError:
            raise ValueError('reference sleep server revision mismatch') from None
    if opt_in == 'reference_rest_sleep':
        if mode == 'wrong_optin':
            return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                                    reference_rest_sleep=False,
                                    reference_joint_sleep=[{'sleeper': 'Snorlax', 'time': 2, 'skippedTime': 1}])
        return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                                reference_rest_sleep=True, reference_joint_sleep=None, mode=mode)
    # reference_joint_sleep route: optional rejected proposal, then accepted proposal.
    if mode == 'rejected_only_sampler':
        _v12_joint_proposal(hypotheses, accept=False, run_site=True)
        assignments, _ = _v12_joint_proposal(hypotheses, accept=True, run_site=False)
    else:
        _v12_joint_proposal(hypotheses, accept=False, run_site=True)
        assignments, _ = _v12_joint_proposal(hypotheses, accept=True, run_site=True)
    if mode == 'substituted_assignment':
        assignments = [{'sleeper': 'Zapdos', 'time': 1, 'skippedTime': 0}]
    if mode == 'wrong_optin':
        return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                                reference_rest_sleep=True, reference_joint_sleep=None)
    return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                            reference_rest_sleep=False, reference_joint_sleep=assignments, mode=mode)


def _v12_guarded_build(inputs, opt_in, server_rev, source_rev):
    return {'args': [opt_in, server_rev, source_rev],
            'kwargs': {'hypotheses': tuple(inputs.get('hypotheses', ('Snorlax',))),
                       'mode': inputs.get('mode', 'ok')}}


def _v12_guarded_raising_view(output):
    raise ValueError('reference sleep server revision mismatch')


class AprilGuardedHelperTests(_Isolated):
    """Section (c2): April-only guarded reconstruction (two routes, four revision combinations, provenance)."""

    def setUp(self):
        super().setUp()
        witness.register_builder(SELF, 'ag', _v12_guarded_build)
        witness.register_view(SELF, 'same', _same_value)
        witness.register_view(SELF, 'bad_view', _v12_guarded_raising_view)

    def _scenario(self, name='ag.json', mode='ok', hypotheses=('Snorlax',), combo_modes=None):
        combo_modes = combo_modes or {}
        cases = {}
        for opt in witness.APRIL_GUARDED_OPT_INS:
            cases[opt] = {
                combo: {'hypotheses': list(hypotheses), 'mode': combo_modes.get((opt, combo), mode)}
                for combo, _, _ in witness.APRIL_GUARDED_COMBINATIONS
            }
        return self.write(name, {'field': 'sleep_skipped_time_refund', 'provenance': PROVENANCE, 'cases': cases})

    def _refusals(self):
        per = {
            'server_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep server revision mismatch'},
            'source_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep source revision mismatch'},
            'both_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep server revision mismatch'},
        }
        return {opt: dict(per) for opt in witness.APRIL_GUARDED_OPT_INS}

    def _run(self, sha=None, scenario='ag.json', **kw):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self._scenario(scenario) if sha is None else sha
        with mock.patch.object(table, 'APRIL_ONLY_GUARDED_ROWS', (('sleep_skipped_time_refund', SELF),)):
            base = dict(
                field='sleep_skipped_time_refund',
                site_callable=SELF_MODULE + '._v12_sleep_site',
                route_callable=SELF_MODULE + '._v12_factory',
                materialization_callable=SELF_MODULE + '._v12_materialize',
                guard_callable=SELF_MODULE + '._v12_guard',
                restoration_callables=(SELF_MODULE + '._v12_restore',),
                proposal_callable=SELF_MODULE + '._v12_joint_proposal',
                opt_ins=witness.APRIL_GUARDED_OPT_INS,
                scenario=scenario, sha256=sha, build='ag', view='same',
                april_expected={
                    'reference_rest_sleep': {'restored': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2}},
                    'reference_joint_sleep': {'restored': {'kind': 'joint', 'assignments': [
                        {'sleeper': 'Snorlax', 'time': 2, 'skippedTime': 1}]}},
                },
                refusals=self._refusals(),
            )
            base.update(kw)
            witness.april_only_guarded_witness(SELF, **base)(lambda self: None)(self)

    def test_both_opt_ins_and_all_four_revision_combinations_pass(self):
        self._run()

    def test_bare_guard_call_is_refused(self):
        sha = self._scenario('bare.json', mode='bare_guard')
        with self.assertRaisesRegex(witness.WitnessError, 'did not enter'):
            self._run(sha=sha, scenario='bare.json')
        with self.assertRaisesRegex(witness.WitnessError, 'distinct production entries'):
            self._run(route_callable=SELF_MODULE + '._v12_guard')

    def test_wrong_opt_in_is_refused(self):
        sha = self._scenario('wopt.json', mode='wrong_optin')
        with self.assertRaisesRegex(witness.WitnessError, 'wrong opt-in args'):
            self._run(sha=sha, scenario='wopt.json')
        with self.assertRaisesRegex(witness.WitnessError, 'opt_ins must cover'):
            self._run(opt_ins=('reference_rest_sleep',))

    def test_empty_joint_episode_is_refused(self):
        sha = self._scenario('empty_ep.json', hypotheses=())
        with self.assertRaisesRegex(witness.WitnessError, 'nonempty episode|empty evidence'):
            self._run(sha=sha, scenario='empty_ep.json')

    def test_sampler_execution_only_on_rejected_proposal_is_refused(self):
        sha = self._scenario('rej.json', mode='rejected_only_sampler')
        with self.assertRaisesRegex(witness.WitnessError, 'without .* executing on a nonempty episode'):
            self._run(sha=sha, scenario='rej.json')

    def test_substituted_assignment_is_refused(self):
        sha = self._scenario('sub.json', mode='substituted_assignment')
        with self.assertRaisesRegex(witness.WitnessError, 'substituted assignment'):
            self._run(sha=sha, scenario='sub.json')

    def test_refusal_from_factory_or_view_rather_than_gate_is_refused(self):
        sha = self._scenario('facref.json', mode='factory_refuses')
        with self.assertRaisesRegex(witness.WitnessError, 'did not originate'):
            self._run(sha=sha, scenario='facref.json')
        with self.assertRaises(ValueError):
            self._run(view='bad_view')

    def test_correct_rejection_after_restoration_is_refused(self):
        sha = self._scenario('after.json', mode='restore_before_guard')
        with self.assertRaisesRegex(witness.WitnessError, 'executed restoration despite refusal'):
            self._run(sha=sha, scenario='after.json')

    def test_mismatched_invocation_receiving_wrong_revision_is_refused(self):
        sha = self._scenario('wrongrev.json', mode='wrong_guard_rev')
        with self.assertRaisesRegex(witness.WitnessError, 'mismatched revisions'):
            self._run(sha=sha, scenario='wrongrev.json')

    def test_bare_none_april_output_and_identical_refusal_reasons_are_refused(self):
        sha = self._scenario('none_out.json', combo_modes={('reference_rest_sleep', 'april_april'): 'return_none'})
        with self.assertRaisesRegex(witness.WitnessError, 'empty evidence'):
            self._run(sha=sha, scenario='none_out.json')
        bad_ref = self._refusals()
        for opt in bad_ref:
            bad_ref[opt]['source_mismatch'] = dict(bad_ref[opt]['server_mismatch'])
        with self.assertRaisesRegex(witness.WitnessError, 'role-specific refusal reasons'):
            self._run(refusals=bad_ref)


class ReferenceSleepConsumerScanTests(unittest.TestCase):
    """Section (c2): closed restoration consumer scan across Python and JS/MJS/CJS."""

    def test_current_tree_has_no_ungated_restoration_consumers(self):
        self.assertEqual(rs.reference_sleep_consumer_problems(), {})

    def test_planted_ungated_python_and_js_consumers_fail_by_name(self):
        planted = {
            'src/pokezero/planted_optin.py': 'def f(env, s):\n    env.materialize_public_world(state=s, reference_rest_sleep=True)\n',
            'src/pokezero/planted_cmd.py': 'def f():\n    return {"type": "materialize", "referenceRestSleep": True}\n',
            'src/pokezero/planted_alias.py': 'from pokezero.mcts_eval import reference_sleep as rs_mod\n',
            'scripts/reference_materialization_coverage.py': 'def f(env):\n    env.x(reference_joint_sleep=[])\n',
            'scripts/planted_bridge.mjs': 'import {restoreReferenceSleep as rs} from "./battle_bridge_reference_sleep.mjs";\n',
            'gpu_engine/fresh200_source_preflight.cjs': 'const {bindReferenceRestSources} = require("./battle_bridge_reference_rest.mjs");\n',
        }
        problems = rs.reference_sleep_consumer_problems(extra_files=planted)
        for path in planted:
            with self.subTest(path=path):
                self.assertIn(path, problems)


class V12InventoryAndCommonEnforcementTests(_Isolated):
    """Closed inventories, landed-site checks and roster wrapper attribution for all v12 dispatch paths."""

    def test_all_closed_inventories_match_their_reviewed_lists(self):
        from tests import replay_rule_enrolment as table
        self.assertEqual(_wire_route_rows(), EXPECTED_WIRE_ROUTE_ROWS)
        self.assertEqual(_engine_global_rows(), EXPECTED_ENGINE_GLOBAL_ROWS)
        self.assertEqual(_projection_rows(), EXPECTED_REVISION_INVARIANT_PROJECTION_ROWS)
        self.assertEqual(_april_guarded_rows(), EXPECTED_APRIL_ONLY_GUARDED_ROWS)
        self.assertEqual(tuple(getattr(table, 'RAISING_WIRE_ROWS', ())), EXPECTED_RAISING_WIRE_ROWS)
        self.assertEqual(_revision_invariant_rows(), EXPECTED_REVISION_INVARIANT_ROWS)

    def test_landed_site_refuses_wrong_kind_site_upstream_and_unverified_engine_global_kernel(self):
        clean = lambda _p: 'def f(x):\n    return x\n'
        eg_pair = EXPECTED_ENGINE_GLOBAL_ROWS[0]
        eg_up = ('knocked_off_item', 'gpu_engine/engine_device_public_hooks.py')
        eg_test = 'tests.test_gpu_engine_replay_rule_enrolment.EngineGlobalHelperTests.test_wrong_slot_is_refused'
        hand = {eg_up: (READS, 'reads the registry for knocked off', eg_test)}
        enrolled = {eg_pair, eg_up}
        eg_row = (WIRE, 'folds engine-global item_removed into ITEM_HELD', eg_up[1], eg_test)
        good_marker = {eg_test: ('engine_global', (eg_pair[1], 'gpu_engine.x.encode', eg_up[1], 'gpu_engine.y.install', eg_pair[0]))}
        verified_kw = {'knocked_off_item': ('s.json', 'a' * 64, 'stripped_on_switch_in')}
        unverified_kw = {'knocked_off_item': (UNVERIFIED, 'part 1')}
        self.assertIsNone(landed_site_problem(eg_pair, eg_row, hand, enrolled, clean, markers=good_marker, kernel_witnesses=verified_kw))
        self.assertIn('verified December kernel witness',
                      landed_site_problem(eg_pair, eg_row, hand, enrolled, clean, markers=good_marker, kernel_witnesses=unverified_kw))
        wrong_site = {eg_test: ('engine_global', ('gpu_engine/other.py', 'x', eg_up[1], 'y', eg_pair[0]))}
        self.assertIn('not this site', landed_site_problem(eg_pair, eg_row, hand, enrolled, clean, markers=wrong_site, kernel_witnesses=verified_kw))
        # Projection & April-guarded landed site checks + wrong-kind markers.
        proj_pair = EXPECTED_REVISION_INVARIANT_PROJECTION_ROWS[0]
        proj_row = (PROJECTION, 'same public Rest ledger at both pins', eg_test)
        proj_good = {eg_test: ('invariant_projection', (proj_pair[1], 'pokezero.showdown.f', proj_pair[0]))}
        self.assertIsNone(landed_site_problem(proj_pair, proj_row, {}, {proj_pair}, clean, markers=proj_good))
        self.assertIn('not a registered revision-invariant projection witness',
                      landed_site_problem(proj_pair, proj_row, {}, {proj_pair}, clean, markers=good_marker))
        self.assertIn('not a registered revision-invariant projection row',
                      projection_site_problem(('pressure_extra_pp', proj_pair[1]), proj_row, clean, markers=proj_good))
        ag_pair = EXPECTED_APRIL_ONLY_GUARDED_ROWS[0]
        ag_row = (APRIL_GUARDED, 'April-only reconstruction behind materialize_public_world', eg_test)
        ag_good = {eg_test: ('april_guarded', (ag_pair[1], 'pokezero.mcts_eval.reference_sleep.condition_sleep', ag_pair[0]))}
        self.assertIsNone(landed_site_problem(ag_pair, ag_row, {}, {ag_pair}, clean, markers=ag_good))
        self.assertIn('not a registered April-only guarded witness',
                      landed_site_problem(ag_pair, ag_row, {}, {ag_pair}, clean, markers=proj_good))
        self.assertIn('not a registered April-only guarded row',
                      april_guarded_site_problem(('pressure_extra_pp', ag_pair[1]), ag_row, clean, markers=ag_good))
        self.assertEqual(hand_problems(proj_row), [])
        self.assertEqual(hand_problems(ag_row), [])

    def test_roster_attribution_refuses_swapped_copied_and_stale_wrappers_for_new_kinds(self):
        import functools, types
        from unittest import mock
        from tests import replay_rule_enrolment as table
        witness.register_view(SELF, 'same', _same_value)
        witness.register_builder(SELF, 'proj', _v12_proj_build)
        expected_wire = {r: 10 - _upstream_charge(rr.described_rules(r)) for r in rr.DESCRIBED_REVISIONS}

        @witness.wire_fold_witness(
            SELF, callable=SELF_MODULE + '._v12_route_internal', upstream=SELF,
            upstream_callable=SELF_MODULE + '._upstream_charge', field='pressure_extra_pp',
            decision=None, view='same', route_callable=SELF_MODULE + '._v12_route_internal',
            route_rules_kwarg='rules', kwargs={'base': 10}, expected=expected_wire)
        def _real_route(self):
            pass

        def _fake(self):
            pass
        functools.update_wrapper(_fake, _real_route)

        class _Swap(unittest.TestCase):
            test_real = _real_route
            test_fake = _fake
            test_swapped = _real_route

            @classmethod
            def setUpClass(cls):
                cls.test_swapped = lambda self: None

        mod_name = '_v12_roster_fixture'
        mod = types.ModuleType(mod_name)
        mod.T = _Swap
        sys.modules[mod_name] = mod
        self.addCleanup(sys.modules.pop, mod_name, None)
        real_id = f'{mod_name}.T.test_real'
        fake_id = f'{mod_name}.T.test_fake'
        swap_id = f'{mod_name}.T.test_swapped'
        # Plant stale credit for real_id and verify run_roster clears it before running.
        witness.EXECUTED.add((real_id, _real_route))
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', (('pressure_extra_pp', SELF),)):
            discovered, succeeded, problems = witness.run_roster([real_id, fake_id, swap_id])
        self.assertEqual(problems, {})
        self.assertIn(real_id, discovered)
        self.assertNotIn(fake_id, discovered)
        self.assertIn(swap_id, discovered)
        self.assertEqual(succeeded, {real_id})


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
