"""Enrolment of every module that touches a replayed rule, a revision identity or the request law.

tests/replay_rule_search.py finds the modules: by normalised markers, tests and JavaScript included,
then through call, alias and carrier references (see its docstring for the layers and their limits).
Each enrolled (key, module) pair takes one disposition:

* a hand row in tests/replay_rule_enrolment.py, which names its kind, its reason, and either a pending
  stack part or a test; or
* a computed predicate (replay_rule_search.predicate), whose text is the reason.

A pair with neither fails. So does a hand row with no pair (stale), a required-present site that the
search stops finding, and an 'engine implementation' hand row outside the engine step's import
closure, and an 'unwired successor implementation' row outside UNWIRED_SUCCESSOR_ROWS, inside that closure, on a
production call path or with its moves admitted. The structural guard runs on every enrolled Python pair, whatever its disposition. A part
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
import secrets
import subprocess
import sys
import tempfile
import textwrap
from typing import NamedTuple
import unittest

from pokezero import replay_rules as rr
from tests import replay_rule_search as rs
from tests import replay_rule_guard_exceptions as guard_exceptions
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
UNWIRED = 'unwired successor implementation'
HAND_KINDS = (IDENTITY, ENGINE, AUDIT, UNRELATED, PENDING, READS, WIRE, PROJECTION, APRIL_GUARDED, UNWIRED)
PARTS = ('part 1', 'part 2', 'part 3')

# The temporary 'unwired successor implementation' disposition (reviewed ruling): a standalone module that implements
# the successor revision's rule, is on no production call path, is outside the engine step's import closure, and whose
# moves the fail-closed ported list does not admit. EXACTLY these pairs, each with exactly this reason; each row goes
# (and its entry here with it) when its module is wired into the kernel, where the pair computes P-kernel. A change to
# this table is a reviewed change. {pair: (reason, move ids that must stay unadmitted)}
UNWIRED_SUCCESSOR_ROWS = {
    ('grudge_source', 'gpu_engine/restrictions.py'): (
        'M08 Grudge uses the successor source-HP gate. No production caller; Grudge refused until W10. '
        'Remove upon kernel enrollment.',
        ('grudge',)),
    # Gen 3 wave 10 (W24) wired item_transfer.py into the kernel and admitted Thief and Covet: its entry and its row went,
    # and ('knocked_off_item', 'gpu_engine/item_transfer.py') computes P-kernel.
}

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
    elif kind == UNWIRED:
        # The pair, kernel, call-path and admission checks are unwired_successor_problems'.
        if len(row) != 2 or row[1] not in {reason for reason, _ in UNWIRED_SUCCESSOR_ROWS.values()}:
            return ["an unwired successor implementation row carries one of the ruling's reasons exactly"]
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


def _rule_of_its_own(path, read, *, pair=None, hand=None):
    """Structural guard stays file-wide; rule value constants are scoped per-field so a shared file that genuinely
    reads another field (enrolled in hand as READS with an existing witness test) does not falsely fail an unrelated
    wire-fold / projection / invariant / guarded row in the same file. Any constant for pair[0] itself, or for an
    other_field not enrolled as READS on path, still fails by name."""
    text = read(path)
    findings = rs.guard(text) if path.endswith('.py') else []
    if not path.endswith('.py'):
        return findings[:2]
    constants = []
    for const, owner_field in rs.rule_constants_by_field(text):
        if pair is not None and hand is not None and owner_field != pair[0]:
            other = hand.get((owner_field, path))
            if other is not None and other[0] == READS and len(other) == 3 and _test_exists(other[2]):
                continue
        constants.append(const)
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
        return projection_site_problem(pair, row, read, markers=markers, hand=hand)
    if row is not None and row[0] == APRIL_GUARDED:
        return april_guarded_site_problem(pair, row, read, markers=markers, hand=hand)
    if row is None or row[0] != WIRE:
        return 'the site must read the registry or the law, or use an accepted closed fold/projection/guarded form'
    if len(row) == 3 and type(row[2]) is str and row[2].startswith('tests.'):
        return invariant_site_problem(pair, row, read, markers=markers, hand=hand)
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
        kind_label = 'engine-global' if pair in _engine_global_rows() else 'wire-fold'
        return f'names {test}, which is not a registered {kind_label} witness'
    if marker[0] == 'engine_global':
        rows = _engine_global_rows()
        if pair not in rows:
            return 'is not a registered engine-global row (a reviewed change to ENGINE_GLOBAL_ROWS)'
        spec = rows[pair]
        if upstream != spec['upstream']:
            return f'names {upstream}, not the pinned engine-global upstream {spec["upstream"]}'
        kw = _kernel_witnesses() if kernel_witnesses is None else kernel_witnesses
        entry = kw.get(pair[0])
        if entry is None or (type(entry) is tuple and len(entry) >= 1 and entry[0] == UNVERIFIED):
            return f'an engine-global row requires a verified December kernel witness for {pair[0]}'
        site, field = marker[1]
        if (field, site) != pair:
            return f'names {test}, which witnesses {(field, site)}, not this site'
    else:
        site, _, up_site, _, field = marker[1]
        if (site, up_site, field) != (pair[1], upstream, pair[0]):
            return f'names {test}, which witnesses {(field, site, up_site)}, not this site and upstream'
    own = _rule_of_its_own(pair[1], read, pair=pair, hand=hand)
    if own:
        return f'a wire fold has a rule of its own: {own}'
    return None


# The required sites accepted as identical at both revisions. A change to this list is a reviewed change; a row
# that merely satisfies the form is not enough (the enrolment test compares the table's list with this one).
EXPECTED_REVISION_INVARIANT_ROWS = (
    ('hazard_ko_source_cleanup', 'gpu_engine/engine_device_public_hooks.py'),
    ('hazard_ko_source_cleanup', 'gpu_engine/phase_d_protocol_world.py'),
)

# Wire-fold rows allowed the non-raising production-route mode, pinning callables, roles, paths and consequences.
EXPECTED_WIRE_ROUTE_ROWS = {
    ('knocked_off_item', 'gpu_engine/public_belief_features.py'): {
        'mode': 'pair',
        'fold_callable': 'gpu_engine.v4_encoder.fold_chunk',
        'encode_callable': 'gpu_engine.v4_encoder.encode',
        'consumer_callable': 'gpu_engine.public_belief_features.project_opponent',
        'state_slot': 'state',
        'fold_returns_error': True,
        'consequence_key': 'known_item',
        'fold_roles': {'state': 'dynamic', 'chunk': 'dynamic', 'catalog': 'binding'},
        'encode_roles': {
            'state': 'dynamic', 'own': 'dynamic', 'catalog': 'binding',
            'observer_sides': 'dynamic', 'set_posterior': 'dynamic',
        },
        'decision_paths': (
            ('state', 'context', 'items', 'removed'),
            ('state', 'context', 'items', 'current'),
        ),
        'binding_paths': (('state', 'binding'), ('own', 'binding')),
        'optional_absent_paths': (('state', 'context', 'items', 'knocked'),),
    },
    ('knocked_off_item', 'gpu_engine/v4_encoder.py'): {
        'mode': 'pair',
        'fold_callable': 'gpu_engine.v4_encoder.fold_chunk',
        'encode_callable': 'gpu_engine.v4_encoder.encode',
        'consumer_callable': 'gpu_engine.v4_encoder.encode',
        'state_slot': 'state',
        'fold_returns_error': True,
        'consequence_key': 'item_held',
        'fold_roles': {'state': 'dynamic', 'chunk': 'dynamic', 'catalog': 'binding'},
        'encode_roles': {
            'state': 'dynamic', 'own': 'dynamic', 'catalog': 'binding',
            'observer_sides': 'dynamic', 'set_posterior': 'dynamic',
        },
        'decision_paths': (
            ('state', 'context', 'items', 'removed'),
            ('state', 'context', 'items', 'current'),
        ),
        'binding_paths': (('state', 'binding'), ('own', 'binding')),
        'optional_absent_paths': (('state', 'context', 'items', 'knocked'),),
    },
    ('pressure_extra_pp', 'gpu_engine/phase_d_transform.py'): {
        'mode': 'internal',
        'fold_callable': 'gpu_engine.phase_d_transform.tracker_leaves',
        'encode_callable': 'gpu_engine.phase_d_transform.tracker_leaves',
        'consumer_callable': 'gpu_engine.phase_d_transform.tracker_leaves',
        'state_slot': None,
        'fold_returns_error': False,
        'consequence_key': 'copied_charges',
        'fold_roles': {},
        'encode_roles': {
            'state': 'dynamic', 'catalog': 'binding', 'vocabulary': 'static',
            'owner': 'dynamic', 'facts': 'dynamic', 'own': 'dynamic', 'running': 'dynamic',
        },
        'decision_paths': (),
        'binding_paths': (('state', 'binding'),),
        'optional_absent_paths': (('state', 'context', 'items', 'knocked'),),
        'holder_binding_kind': 'compiled',
        'revision_extractor': 'gpu_engine.constructor_worlds.catalog_simulator_revision',
        'facts_producer': 'gpu_engine.phase_d_transform.history',
        'key_projections': {
            ('facts', 'borrowed'): 'side_str_species',
            ('facts', 'public'): 'side_str_species',
        },
    },
    ('sleep_skipped_time_refund', 'gpu_engine/phase_d_constructor_rules.py'): {
        'mode': 'pair',
        'fold_callable': 'gpu_engine.phase_d_protocol_world._sleep_origins',
        'encode_callable': 'gpu_engine.phase_d_protocol_world._restore_sleep',
        'consumer_callable': 'gpu_engine.phase_d_constructor_rules.sleep_support',
        'state_slot': 'origins',
        'fold_returns_error': False,
        'consequence_key': 'sleep_support',
        'fold_roles': {'lines': 'dynamic', 'simulator_revision': 'binding'},
        'encode_roles': {
            'physical': 'dynamic', 'detached': 'dynamic', 'metadata': 'static', 'sleepers': 'dynamic',
            'origins': 'dynamic', 'rng': 'dynamic', 'base_abilities': 'dynamic', 'diagnostics': 'dynamic',
        },
        'decision_paths': (
            ('origins',),
            ('detached', 'public', 'mon_features', 'sleep_turns'),
            ('detached', 'public', 'mon_features', 'sleep_skipped_turns'),
            ('detached', 'view', 'mon_features', 'sleep_turns'),
            ('detached', 'view', 'mon_features', 'sleep_skipped_turns'),
            ('detached', 'view', 'own_mon_features', 'sleep_turns'),
            ('detached', 'view', 'own_mon_features', 'sleep_skipped_turns'),
            ('detached', 'view', '_b2_root_inputs', 'numeric_features'),
        ),
        'binding_paths': (),
        'optional_absent_paths': (),
        'key_projections': {'origins': 'side_str_species', 'base_abilities': 'side_int_species'},
        'rng_params': ('rng',),
        'accumulator_params': ('diagnostics',),
        'counter_producer': 'gpu_engine.phase_d_live_worlds.from_b2',
        'counter_rules_kwarg': 'adapter',
        'fresh_root_param': 'detached',
        'root_proxy_fields': ('own', 'view'),
    },
}

EXPECTED_WIRE_DIRECT_SPECS = {
    ('sleep_skipped_time_refund', 'gpu_engine/public_context.py'): {
        'upstream_static_params': ('species_catalog', 'vocabulary'),
        'site_static_params': ('source', 'abilities', 'items', 'field_catalog', 'active_catalog',
                               'type_catalog', 'source_tables', 'species_catalog',
                               'refresh_tables', 'lifecycle_tables'),
        'site_binding_params': ('moves',),
        'proxy_paths': (),
        'key_projections': {},
    },
    ('entry_ability_after_hazard_ko', 'gpu_engine/public_context.py'): {
        'upstream_static_params': ('source', 'species', 'abilities'),
        'site_static_params': ('source', 'abilities', 'items', 'field_catalog', 'active_catalog',
                               'type_catalog', 'source_tables', 'refresh_tables',
                               'lifecycle_tables', 'tendency_tables'),
        'site_binding_params': ('moves', 'sleep_tables'),
        'proxy_paths': (),
        'key_projections': {},
    },
    ('knocked_off_item', 'gpu_engine/public_context.py'): {
        'upstream_static_params': ('source', 'abilities', 'vocabulary'),
        'site_static_params': ('source', 'abilities', 'items', 'field_catalog', 'active_catalog',
                               'type_catalog', 'source_tables', 'refresh_tables',
                               'lifecycle_tables'),
        'site_binding_params': ('moves',),
        'proxy_paths': (),
        'key_projections': {},
    },
}

# Required sites accepted under the engine-global disposition, pinning all three callables and paths.
EXPECTED_ENGINE_GLOBAL_ROWS = {
    ('knocked_off_item', 'gpu_engine/engine_device_observation.py'): {
        'upstream': 'gpu_engine/engine_device_public_hooks.py',
        'upstream_callable': 'gpu_engine.engine_device_public_hooks.install',
        'readout_callable': 'gpu_engine.engine_device_trackers.readout',
        'encode_callable': 'gpu_engine.engine_device_observation.encode',
        'trackers_attr': 'trackers',
        'possession_path': ('item_removed',),
        'present_path': ('present',),
        'revealed_item_path': ('shown_item',),
        'carry_slot': 'public',
        'static_site_params': ('tables',),
    },
}

# Required sites accepted as a reviewed revision-invariant projection. A change to this list is a reviewed change.
EXPECTED_REVISION_INVARIANT_PROJECTION_ROWS = (
    ('sleep_skipped_time_refund', 'src/pokezero/showdown.py'),
)

# Required sites accepted as an April-only guarded reconstruction. A change to this list is a reviewed change.
EXPECTED_APRIL_ONLY_GUARDED_ROWS = (
    ('sleep_skipped_time_refund', 'src/pokezero/mcts_eval/reference_sleep.py'),
)


def projection_site_problem(pair, row, read, registered=None, markers=None, hand=None):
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
    own = _rule_of_its_own(pair[1], read, pair=pair, hand=hand)
    if own:
        return f'a revision-invariant projection site has a rule of its own: {own}'
    return None


def april_guarded_site_problem(pair, row, read, registered=None, markers=None, hand=None):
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
    own = _rule_of_its_own(pair[1], read, pair=pair, hand=hand)
    if own:
        return f'an April-only guarded site has a rule of its own: {own}'
    return None


def invariant_site_problem(pair, row, read, registered=None, markers=None, hand=None):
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
    own = _rule_of_its_own(pair[1], read, pair=pair, hand=hand)
    if own:
        return f'a revision-invariant site has a rule of its own: {own}'
    return None


# The wire-fold rows allowed a named refusal at one revision. A change to this list is a reviewed change.
EXPECTED_RAISING_WIRE_ROWS = (
    ('truant_state', 'gpu_engine/phase_d_protocol_world.py'),
)

# The raising wire rows whose successor leg is a closed upstream refusal: exactly this reviewed pair and record.
EXPECTED_CLOSED_UPSTREAM_REFUSAL_ROWS = {
    ('truant_state', 'gpu_engine/phase_d_protocol_world.py'): {
        'origin': 'gpu_engine.phase_d_live_worlds.from_b2',
        'guard': ('if encoder_pin is not None or (admitted is source) != (world_pin is None) or '
                  '(world_pin is not None and bind_joint_root):'),
        'refusal': 'gpu_engine.phase_d_live_worlds.Refusal',
        'reason': 'PUBLIC_SOURCE_BINDING_DIFFERS',
        'set_source': 'sets-24c80eef',
        'successor_fold': 'not executed',
        'kernel_evidence': 'tests.test_replay_rule_kernel_witnesses.KernelWitnessTests.test_truant_state',
    },
}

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
    return dict(getattr(replay_rule_enrolment, 'WIRE_ROUTE_ROWS', {}))


def _engine_global_rows():
    from tests import replay_rule_enrolment
    return dict(getattr(replay_rule_enrolment, 'ENGINE_GLOBAL_ROWS', {}))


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


# ---- the temporary unwired successor disposition ---------------------------------------------------------

def _admitted_moves():
    """The fail-closed ported list's admitted move ids (gpu_engine/ported/*.json through gpu_engine.ported)."""
    from gpu_engine import ported
    return ported.MOVES


def _production_references(module_path, texts):
    """Searched files outside tests/ that reach module_path: a Python import of it at any level (top-level or lazy,
    absolute or relative, `import pkg.mod` or `from pkg import mod`), or its dotted module name or path written anywhere
    (an import_module argument, a `python -m`, a source pin). A file that never contains the module's last name
    cannot import it explicitly; a star import of the package is not followed."""
    target = rs.module_name(module_path)
    package, _, leaf = target.rpartition('.')
    named = re.compile(r'(?<![A-Za-z0-9_.])' + re.escape(target) + r'(?![A-Za-z0-9_])|' + re.escape(module_path))
    unparsed = re.compile(r'^\s*(?:from|import)\s[^\n]*\b' + re.escape(leaf) + r'\b', re.M)
    found = []
    for relative, text in sorted(texts.items()):
        if relative.startswith('tests/') or relative == module_path or leaf not in text:
            continue
        imported = False
        if relative.endswith('.py'):
            module = rs.Module(relative, text)
            if module.tree is None:
                imported = unparsed.search(text) is not None
            else:
                imported = any(mod == target or mod.startswith(target + '.') or (mod == package and sym == leaf)
                               for mod, sym in module.imports().values())
        if imported or named.search(text):
            found.append(relative)
    return found


def unwired_successor_problems(hand, kernel, texts, admitted_moves, allowlist=None):
    """{pair: why} for the temporary 'unwired successor implementation' rows. The rows must be exactly the allowlisted
    pairs, each with its exact reason; each module must be outside the engine step's import closure (once inside, the
    pair computes P-kernel and the row must go), on no production call path, and its moves unadmitted."""
    allowlist = UNWIRED_SUCCESSOR_ROWS if allowlist is None else allowlist
    rows = {pair: row for pair, row in hand.items() if type(row) is tuple and row and row[0] == UNWIRED}
    problems = {}
    for pair in sorted(set(rows) | set(allowlist)):
        if pair not in allowlist:
            problems[pair] = 'not an allowlisted unwired successor pair (UNWIRED_SUCCESSOR_ROWS is exact)'
            continue
        reason, moves = allowlist[pair]
        row = rows.get(pair)
        if row is None:
            problems[pair] = 'allowlisted but has no unwired successor row: remove its UNWIRED_SUCCESSOR_ROWS entry'
            continue
        if row != (UNWIRED, reason):
            problems[pair] = f'the row must be exactly {(UNWIRED, reason)!r}'
            continue
        if pair[1] in kernel:
            problems[pair] = ("the module is inside the engine step's import closure: remove the temporary row "
                              '(and its UNWIRED_SUCCESSOR_ROWS entry)')
            continue
        callers = _production_references(pair[1], texts)
        if callers:
            problems[pair] = f'the module is on a production call path: {callers[:3]}'
            continue
        admitted = sorted(set(moves) & set(admitted_moves))
        if admitted:
            problems[pair] = f'the ported list admits {admitted}, which the unwired module would have to serve'
    return problems


# ---- tests ---------------------------------------------------------------------------------------------

WITNESS_BEARING_KINDS = (WIRE, PROJECTION, APRIL_GUARDED)


def required_site_problems(required, hand, enrolled, read, landed, markers=None, kernel_witnesses=None):
    """Validate REQUIRED_PRESENT rows: marker validation for landed/witness-bearing rows, preserving kind and line checks."""
    problems = {}
    for pair, need in required.items():
        entry = enrolled.get(pair)
        if entry is None:
            problems[pair] = 'not enrolled'
            continue
        row = hand.get(pair)
        part = need.get('part')
        if part in landed:
            problem = landed_site_problem(
                pair, row, hand, enrolled, read,
                markers=markers, kernel_witnesses=kernel_witnesses,
            )
            if problem:
                problems[pair] = f'{part} has landed: {problem}'
                continue
            if need['kind'] != PENDING and (row is None or row[0] != need['kind']):
                problems[pair] = f'needs a hand row {need}'
        else:
            if row is None or row[0] != need['kind'] or (part and row[1] != part):
                problems[pair] = f'needs a hand row {need}'
            elif need['kind'] in WITNESS_BEARING_KINDS:
                problems[pair] = f'witness-bearing required site must declare a landed part: {need}'
        if pair not in problems:
            for first, last in need.get('lines', ()):
                if not any(first <= line <= last for line in entry['lines']):
                    problems[pair] = f'the search no longer hits lines {first}-{last}'
    return problems


class RequiredPresentPartBindingTests(unittest.TestCase):
    """Negatives for REQUIRED_PRESENT witness-bearing part bindings and preserved kind/line checks."""

    SLEEP_ROWS = (
        (('sleep_skipped_time_refund', 'gpu_engine/phase_d_constructor_rules.py'), 'not a registered wire-fold witness'),
        (('sleep_skipped_time_refund', 'gpu_engine/public_context.py'), 'not a registered wire-fold witness'),
        (('sleep_skipped_time_refund', 'src/pokezero/mcts_eval/reference_sleep.py'), 'not a registered April-only guarded witness'),
        (('sleep_skipped_time_refund', 'src/pokezero/showdown.py'), 'not a registered revision-invariant projection witness'),
    )

    def _run_with(self, *, required=None, hand=None, enrolled=None, markers=None, landed=None):
        base_hand, base_req = _hand()
        res = result()
        return required_site_problems(
            base_req if required is None else required,
            base_hand if hand is None else hand,
            res.pairs if enrolled is None else enrolled,
            lambda path: res.texts[path],
            landed_parts() if landed is None else landed,
            markers=witness_markers() if markers is None else markers,
        )

    def test_missing_marker_refuses_every_part2_sleep_row(self):
        hand, required = _hand()
        base_markers = dict(witness_markers())
        for pair, expected_msg in self.SLEEP_ROWS:
            with self.subTest(pair=pair):
                self.assertEqual(required[pair].get('part'), 'part 2')
                witness_id = hand[pair][-1]
                self.assertIn(witness_id, base_markers)
                dropped = {k: v for k, v in base_markers.items() if k != witness_id}
                problems = self._run_with(markers=dropped)
                self.assertIn(pair, problems)
                self.assertIn(expected_msg, problems[pair])

    def test_missing_marker_refuses_all_other_landed_witness_bearing_rows(self):
        hand, required = _hand()
        base_markers = dict(witness_markers())
        sleep_pairs = {pair for pair, _ in self.SLEEP_ROWS}
        landed = set(landed_parts())
        others = [
            pair for pair, need in sorted(required.items())
            if (need['kind'] in WITNESS_BEARING_KINDS or (hand.get(pair) and hand[pair][0] in WITNESS_BEARING_KINDS)) and need.get('part') in landed and pair not in sleep_pairs
        ]
        self.assertGreaterEqual(len(others), 5)
        for pair in others:
            with self.subTest(pair=pair):
                witness_id = hand[pair][-1]
                self.assertIn(witness_id, base_markers)
                dropped = {k: v for k, v in base_markers.items() if k != witness_id}
                problems = self._run_with(markers=dropped)
                self.assertIn(pair, problems)
                self.assertIn('not a registered', problems[pair])

    def test_unbound_witness_bearing_row_is_refused(self):
        _, required = _hand()
        pair = ('sleep_skipped_time_refund', 'src/pokezero/showdown.py')
        mutated = dict(required)
        mutated[pair] = {'kind': required[pair]['kind']}
        problems = self._run_with(required=mutated)
        self.assertIn(pair, problems)
        self.assertIn('must declare a landed part', problems[pair])

    def test_landed_witness_bearing_row_preserves_kind_and_line_checks(self):
        hand, required = _hand()
        res = result()
        pair = ('knocked_off_item', 'gpu_engine/public_belief_features.py')
        self.assertEqual(required[pair].get('part'), 'part 1')
        self.assertTrue(required[pair].get('lines'))
        # Wrong kind on a landed witness-bearing row is still caught even if landed_site_problem accepts READS.
        mutated_hand = dict(hand)
        mutated_hand[pair] = (READS, 'claims to read the registry directly', hand[('knocked_off_item', 'gpu_engine/public_items.py')][2])
        kind_problems = self._run_with(hand=mutated_hand)
        self.assertIn(pair, kind_problems)
        self.assertIn('needs a hand row', kind_problems[pair])
        # Missed line range on a landed witness-bearing row is still caught.
        mutated_enrolled = dict(res.pairs)
        mutated_enrolled[pair] = {**res.pairs[pair], 'lines': [1]}
        line_problems = self._run_with(enrolled=mutated_enrolled)
        self.assertIn(pair, line_problems)
        self.assertIn('no longer hits lines', line_problems[pair])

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

    def test_unwired_successor_rows_are_exactly_the_ruled_pairs_and_stay_unwired(self):
        hand, _ = _hand()
        res = result()
        self.assertEqual(unwired_successor_problems(hand, res.kernel, res.texts, _admitted_moves()), {})

    def test_required_present_sites_are_found_and_labelled(self):
        hand, required = _hand()
        problems = required_site_problems(
            required, hand, result().pairs, lambda path: result().texts[path], landed_parts(),
        )
        self.assertEqual(problems, {})

    def test_every_kernel_field_names_its_witness_or_its_owing_part(self):
        self.assertEqual(kernel_witness_problems(_kernel_witnesses(), _declared_landed()), {})

    def test_freeze_obligations_are_owned_and_cleared_when_their_part_lands(self):
        self.assertEqual(freeze_obligation_problems(_freeze_obligations(), _declared_landed()), {})

    def test_every_registered_witness_executes(self):
        # Listed, discovered and freshly successful ids are equal; any failure, error, skip, expected failure,
        # unexpected success, duplicate, or child-process isolation violation is refused.
        listed = list(_witness_tests())
        discovered, succeeded, problems = run_roster_isolated(listed)
        self.assertEqual(problems, {})
        self.assertEqual(sorted(set(listed)), sorted(discovered), 'listed tests that are not decorated witnesses; import errors: ' + repr({i: witness._DISCOVERY_ERRORS.get(i) for i in sorted(set(listed) - set(discovered))}))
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
            if not (v := guard_exceptions.exempt_findings(pair[1], result().texts[pair[1]], v, _declared_landed())): continue
            findings[pair] = v
        guard_exceptions.require_exact_sites(result().texts, _declared_landed())
        self.assertEqual(findings, {})

    def test_no_ungated_reference_sleep_restoration_consumers(self):
        self.assertEqual(rs.reference_sleep_consumer_problems(), {})


class UnwiredSuccessorTests(unittest.TestCase):
    """Negative controls for the temporary 'unwired successor implementation' checks, on synthetic tables (no search)."""

    GRUDGE = ('grudge_source', 'gpu_engine/restrictions.py')
    # A second, synthetic pair keeps the per-pair controls two-sided: W24's wiring of item_transfer.py left one ruled pair.
    ITEMS = ('knocked_off_item', 'gpu_engine/item_transfer.py')
    ITEMS_REASON = 'a synthetic second standalone successor module'

    def allowlist(self):
        return {**UNWIRED_SUCCESSOR_ROWS, self.ITEMS: (self.ITEMS_REASON, ('thief', 'covet'))}

    def clean_hand(self):
        return {pair: (UNWIRED, reason) for pair, (reason, _) in self.allowlist().items()}

    def check(self, hand=None, kernel=(), texts=None, admitted=()):
        return unwired_successor_problems(self.clean_hand() if hand is None else hand, set(kernel),
                                          {} if texts is None else texts, frozenset(admitted), self.allowlist())

    def test_the_allowlist_is_the_one_ruled_pair_and_its_row_is_accepted(self):
        self.assertEqual(sorted(UNWIRED_SUCCESSOR_ROWS), [self.GRUDGE])
        self.assertEqual(UNWIRED_SUCCESSOR_ROWS[self.GRUDGE][1], ('grudge',))
        ruled = {self.GRUDGE: (UNWIRED, UNWIRED_SUCCESSOR_ROWS[self.GRUDGE][0])}
        self.assertEqual(unwired_successor_problems(ruled, {'gpu_engine/transition.py'}, {},
                                                    frozenset({'trick', 'knockoff', 'spite', 'thief', 'covet'})), {})
        for row in ruled.values():
            self.assertEqual(hand_problems(row), [])
        self.assertEqual(self.check(kernel={'gpu_engine/transition.py'}, admitted={'trick', 'knockoff', 'spite'}), {})

    def test_the_wired_item_transfer_row_is_no_longer_accepted(self):
        hand = {self.GRUDGE: (UNWIRED, UNWIRED_SUCCESSOR_ROWS[self.GRUDGE][0]), self.ITEMS: (UNWIRED, self.ITEMS_REASON)}
        problems = unwired_successor_problems(hand, set(), {}, frozenset())
        self.assertEqual(sorted(problems), [self.ITEMS])
        self.assertIn('not an allowlisted', problems[self.ITEMS])
        self.assertTrue(hand_problems(hand[self.ITEMS]))

    def test_a_third_pair_or_another_reason_is_refused(self):
        third = ('knocked_off_item', 'gpu_engine/restrictions.py')
        hand = self.clean_hand()
        hand[third] = (UNWIRED, self.ITEMS_REASON)
        problems = self.check(hand=hand)
        self.assertEqual(sorted(problems), [third])
        self.assertIn('not an allowlisted', problems[third])
        swapped = self.clean_hand()
        swapped[self.GRUDGE] = (UNWIRED, self.ITEMS_REASON)
        self.assertEqual(sorted(self.check(hand=swapped)), [self.GRUDGE])
        self.assertTrue(hand_problems((UNWIRED, 'a standalone successor module with no caller yet')))
        self.assertTrue(hand_problems((UNWIRED, UNWIRED_SUCCESSOR_ROWS[self.GRUDGE][0], 'tests.test_x.T.test_y')))

    def test_an_allowlisted_pair_without_its_row_is_refused(self):
        hand = self.clean_hand()
        hand[self.ITEMS] = (UNRELATED, 'relabelled without editing the allowlist')
        problems = self.check(hand=hand)
        self.assertEqual(sorted(problems), [self.ITEMS])
        self.assertIn('no unwired successor row', problems[self.ITEMS])

    def test_the_module_entering_the_kernel_while_the_row_remains_is_refused(self):
        for pair in (self.GRUDGE, self.ITEMS):
            with self.subTest(pair=pair):
                problems = self.check(kernel={'gpu_engine/transition.py', pair[1]})
                self.assertEqual(sorted(problems), [pair])
                self.assertIn('import closure', problems[pair])

    def test_a_production_reference_is_refused_and_a_test_or_prose_one_is_not(self):
        grudge_callers = {
            'gpu_engine/a.py': 'from gpu_engine import restrictions\n',
            'gpu_engine/b.py': 'def f():\n    from .restrictions import grudge_on_faint\n    return grudge_on_faint\n',
            'src/pokezero/c.py': 'import gpu_engine.restrictions as r\n',
            'scripts/d.py': "import importlib\nm = importlib.import_module('gpu_engine.restrictions')\n",
            'scripts/e.sh': 'python -m gpu_engine.restrictions\n',
            'gpu_engine/f.py': "PINS = {'gpu_engine/restrictions.py': '0' * 64}\n",
        }
        for path, text in grudge_callers.items():
            with self.subTest(path=path):
                problems = self.check(texts={path: text})
                self.assertEqual(sorted(problems), [self.GRUDGE])
                self.assertIn(path, problems[self.GRUDGE])
        problems = self.check(texts={'gpu_engine/transition.py': 'from gpu_engine.item_transfer import take\n'})
        self.assertEqual(sorted(problems), [self.ITEMS])
        harmless = {
            'tests/test_x.py': 'from gpu_engine import restrictions, item_transfer\n',
            'gpu_engine/g.py': '"""Startup restrictions are strict refusals."""\nrestrictions = ()\n',
            'gpu_engine/restrictions.py': 'from gpu_engine import restrictions\n',
        }
        self.assertEqual(self.check(texts=harmless), {})

    def test_an_admitted_move_is_refused(self):
        for move, pair in (('grudge', self.GRUDGE), ('thief', self.ITEMS), ('covet', self.ITEMS)):
            with self.subTest(move=move):
                problems = self.check(admitted={move, 'trick', 'knockoff'})
                self.assertEqual(sorted(problems), [pair])
                self.assertIn(move, problems[pair])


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
        (99, "'<' in function.__qualname__"),
        (102, 'resolve(dotted) is not function'),
    )),
    'production': ('identity of a production callable', (
        (109, 'type(dotted) is not str'),
        (112, '_identity(obj) != dotted'),
    )),
    'load_scenario': ('argument types and the scenario digest', (
        (135, 'type(name) is not str'),
        (135, 'type(sha256) is not str'),
        (140, 'scenario_digest(name) != sha256'),
    )),
    '_provenance': ('the recorded revision id', (
        (147, "p.get('revision') != revision"),
    )),
    '_np': ('module cache', (
        (194, '_NUMPY is None'),
    )),
    'numpy_scalar_types': ('module cache', (
        (213, 'NUMPY_SCALAR_TYPES is None'),
    )),
    '_scalar_form': ('exact type dispatch and the NaN refusal', (
        (230, 'type(value) is np.bool_'),
        (236, 'number != number'),
    )),
    '_canon': ('exact type dispatch and the NaN refusal (building canonical forms)', (
        (245, 'value is None'),
        (247, 'kind is bool'),
        (249, 'kind is int'),
        (251, 'kind is float'),
        (252, 'value != value'),
        (255, 'kind is str'),
        (257, 'kind is dict'),
        (259, 'kind is list'),
        (259, 'kind is tuple'),
        (261, 'nd is not None'),
        (269, 'kind is np.ndarray'),
        (271, 'scalar not in numpy_scalar_types()'),
        (273, 'scalar is np.bool_'),
        (273, 'scalar is np.str_'),
        (274, 'value.ndim == 0'),
        (277, 'kind in numpy_scalar_types()'),
    )),
    '_is_named_tuple': ('type structure', (
        (286, 'kind.__bases__ == (tuple,)'),
        (286, 'type(fields) is tuple'),
        (286, 'len(fields) == len(value)'),
        (287, 'type(name) is str'),
    )),
    '_is_jax_array': ('type identity', (
        (295, 'jax is not None'),
        (295, "kind.__name__ == 'ArrayImpl'"),
        (295, "kind.__module__.split('.')[0] in ('jax', 'jaxlib')"),
    )),
    '_jax_form': ('type and dtype admission', (
        (305, 'type(array) is not np.ndarray'),
        (305, 'scalar not in numpy_scalar_types()'),
        (307, 'scalar is np.bool_'),
        (307, 'scalar is np.str_'),
    )),
    '_key_form': ('exact key type dispatch', (
        (324, 'kind not in key_types()'),
        (326, 'kind is bool'),
        (328, 'kind is str'),
        (330, 'kind is int'),
    )),
    '_sequence_nd': ('rectangularity over canonical forms', (
        (337, 'len(value) == 0'),
        (342, "form[0] in ('bool', 'num', 'str')"),
        (344, "form[0] == 'nd'"),
        (348, 'len({p[0] for p in parts}) != 1'),
        (348, 'len({p[1] for p in parts}) != 1'),
    )),
    '_has_scalar': ('canonical form tags', (
        (355, "tag in ('bool', 'num', 'str')"),
        (357, "tag in ('nd', 'jnd')"),
        (358, 'len(form[3]) > 0'),
        (359, "tag == 'seq'"),
        (361, "tag == 'ntuple'"),
        (363, "tag == 'map'"),
    )),
    'walk': ('canonical form tags, static snapshot type dispatch and rule-alias traversal', (
        (408, "tag == 'none'"),
        (408, "f == ('str', '')"),
        (408, "tag in ('nd', 'jnd')"),
        (409, "tag in ('seq', 'map', 'ntuple')"),
        (411, "tag in ('nd', 'jnd')"),
        (414, "tag == 'ntuple'"),
        (417, "tag == 'seq'"),
        (420, "tag == 'map'"),
        (1156, 'value is None'),
        (1156, 'kind in (bool, int, float, str, bytes)'),
        (1159, 'kind is _np().ndarray'),
        (1164, 'kind in numpy_scalar_types()'),
        (1168, 'oid in seen'),
        (1172, 'kind is dict'),
        (1172, 'kind is MappingProxyType'),
        (1182, 'kind in (list, tuple)'),
        (1192, "type(getattr(value, 'digest')) is str"),
        (1201, 'type(kind.__slots__) is str'),
        (1241, 'oid in seen'),
        (1241, 'value is None'),
        (1241, 'type(value) in (bool, int, float, str, bytes)'),
        (1245, 'kind is dict'),
        (1245, 'kind is MappingProxyType'),
        (1247, "k == 'rules'"),
        (1249, "k == 'aliases'"),
        (1257, "name == 'rules'"),
        (1265, "f.name == 'rules'"),
        (1276, "k not in ('rules', 'aliases')"),
    )),
    '_register': ('registration names and kinds', (
        (438, 'kind not in KINDS'),
        (438, 'type(owner) is not str'),
        (438, 'type(name) is not str'),
        (441, '_NAME_KIND.get(name, kind) != kind'),
        (443, '(kind, owner, name) in _BINDINGS'),
    )),
    '_bound': ('registry lookup', (
        (451, 'binding is None'),
    )),
    '_field': ('registry field names', (
        (457, 'field not in rr.FIELD_NAMES'),
    )),
    'register_observation': ('argument types and the control field', (
        (471, 'type(keys) is not tuple'),
        (471, 'type(k) is not str'),
        (474, "control_scenario.get('field') != field"),
    )),
    'register_activation': ('the scenario field and the predicate verdict on its controls', (
        (485, "scenario.get('field') != field"),
        (487, "predicate(list(on['log'])) is not True"),
        (489, "predicate(list(off['log'])) is not False"),
        (491, 'predicate([]) is not False'),
    )),
    'register_census_query': ('the positive control digest', (
        (503, 'hashlib.sha256(path.read_bytes()).hexdigest() != positive_sha256'),
    )),
    '_witness': ('witness kind and data parameters', (
        (526, 'kind not in _KINDS'),
        (532, 'set(data) != parameters'),
    )),
    '_kernel': ('map entry, scenario field, revision and rule value, and key presence', (
        (561, 'len(entry) == 3'),
        (561, 'entry[0] == scenario'),
        (561, 'entry[1] == sha256'),
        (564, "record.get('field') != field"),
        (567, "record.get('revision') != rr.ENGINE_REVISION"),
        (569, "getattr(rr.engine_rules(), field) == entry[2] == record.get('value')"),
        (572, "predicate(list(record.get('log') or ())) is not True"),
        (579, 'key not in observed'),
        (579, 'key not in truth'),
    )),
    '_observation_control': ('key presence', (
        (599, 'key not in control_observed'),
        (599, 'key not in control_truth'),
    )),
    '_census': ('map entry and the source digest', (
        (619, 'len(entry) == 3'),
        (619, "entry[0] == 'census'"),
        (619, 'entry[1] == source'),
        (620, 'entry[2] == sha256'),
        (625, 'hashlib.sha256(path.read_bytes()).hexdigest() != sha256'),
    )),
    '_checkout': ('checkout revision id', (
        (658, 'head == revision'),
    )),
    '_both_records': ('revision set', (
        (672, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
    )),
    '_coincident': ('map entry, digests, format id, field names, revision ids and key presence', (
        (681, "field not in tuple(getattr(table, 'COINCIDENT_FIELDS', ()))"),
        (684, 'len(entry) == 3'),
        (684, "entry[0] == 'coincident'"),
        (684, 'entry[1] == proof'),
        (685, 'entry[2] == proof_sha256'),
        (688, '_file_digest(SOURCE_ROOT / proof) != proof_sha256'),
        (690, 'set(sources) != set(rr.DESCRIBED_REVISIONS)'),
        (695, '_file_digest(root / path) != digest'),
        (697, "set(admitted_format) != {'id', 'source', 'sha256'}"),
        (699, "admitted_format['id'] != getattr(table, 'ADMITTED_FORMAT', None)"),
        (702, "_file_digest(format_file) != admitted_format['sha256']"),
        (704, "admitted_format['id'] not in _defined_format_ids(format_file.read_text())"),
        (711, 'r != rr.CHAMPION_REVISION'),
        (715, "record.get('field') != field"),
        (724, 'key not in observed'),
        (724, 'key not in outcomes[r]'),
        (741, "record.get('field') in (None, field)"),
        (741, "record.get('field') not in rr.FIELD_NAMES"),
        (744, 'key in outcomes[r]'),
    )),
    '_run_invariant_core': ('projected key presence and control field', (
        (774, 'keys is not None'),
        (778, 'keys is not None'),
        (779, 'k not in output'),
        (785, 'keys is not None'),
        (786, 'k not in expected'),
        (787, 'k not in control_expected'),
        (797, "control_file.get('field') != field"),
        (805, 'keys is not None'),
        (806, 'k not in got'),
    )),
    '_invariant': ('site path, registered row, field names, revision set and raw presence', (
        (822, '_module_path(fn) != site'),
        (827, 's == site'),
        (828, 'len(fields) != 1'),
        (831, "record.get('field') != fields[0]"),
        (834, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
        (838, "'raw' not in entry"),
        (838, "entry['raw'] is None"),
    )),
    '_any_true_or_positive': ('canonical form tags and sign of the active use flag', (
        (863, "tag == 'bool'"),
        (864, 'form[1] is True'),
        (865, "tag == 'num'"),
        (866, 'form[1] > 0'),
        (867, "tag in ('nd', 'jnd')"),
        (868, "e[0] == 'bool'"),
        (868, 'e[1] is True'),
        (868, "e[0] == 'num'"),
        (868, 'e[1] > 0'),
        (869, "tag == 'seq'"),
    )),
    '_positive_number': ('canonical form tag and sign of the skipped-run / error count', (
        (878, "tag == 'num'"),
        (879, 'form[1] > 0'),
        (880, "tag in ('nd', 'jnd')"),
        (881, "e[0] == 'num'"),
        (881, 'e[1] > 0'),
        (882, "tag == 'seq'"),
        (884, "tag == 'map'"),
        (886, "tag == 'ntuple'"),
    )),
    '_invariant_projection': ('listed row, site path, field name, revision set and hidden-key presence', (
        (894, "(field, site) not in tuple(getattr(table, 'REVISION_INVARIANT_PROJECTION_ROWS', ()))"),
        (899, '_module_path(fn) != site'),
        (904, "record.get('field') != field"),
        (907, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
        (916, 'k not in hidden'),
        (916, 'hidden[k] is None'),
    )),
    '_derive_binding': ('closed binding-kind dispatch and registered revision id', (
        (940, 'binding_kind not in BINDING_KINDS'),
        (942, "binding_kind == 'record'"),
        (944, "binding_kind == 'compiled'"),
        (947, 'type(revision) is not str'),
        (947, 'revision not in rr.DESCRIBED_REVISIONS'),
    )),
    '_binding_matches': ('binding-kind dispatch, interned record/compiled identity and exact str equality', (
        (953, "binding_kind in ('record', 'compiled')"),
        (954, 'value is expected'),
        (955, 'type(value) is str'),
        (955, 'value == expected'),
    )),
    '_require_explicit_binding_param': ('identifier check and inspect.Parameter kind', (
        (959, 'type(rules_kwarg) is not str'),
        (963, 'param is None'),
        (963, 'param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,                                        inspect.Parameter.POSITIONAL_ONLY)'),
    )),
    '_bind_with_rule': ('reserved binding keyword check', (
        (970, 'rules_kwarg in kwargs'),
    )),
    '_valid_index': ('array index types and bounds against shape', (
        (983, 'type(index) is int'),
        (984, 'len(shape) >= 1'),
        (984, '0 <= index < shape[0]'),
        (985, 'type(index) is tuple'),
        (985, 'len(index) == len(shape)'),
        (985, 'type(i) is int'),
        (986, '0 <= i < dim'),
    )),
    '_get_path': ('container type dispatch, field/key presence and index bounds', (
        (994, 'kind is dict'),
        (994, 'kind is MappingProxyType'),
        (995, 'step not in cur'),
        (998, 'kind is list'),
        (999, 'type(step) is not int'),
        (999, '0 <= step < len(cur)'),
        (1002, 'type(step) is str'),
        (1003, 'step not in cur._fields'),
        (1006, 'kind is tuple'),
        (1007, 'type(step) is not int'),
        (1007, '0 <= step < len(cur)'),
        (1012, 'type(step) is not str'),
        (1012, 'step not in names'),
        (1015, 'kind is _np().ndarray'),
    )),
    '_set_path': ('container type dispatch, field/key presence and index bounds', (
        (1029, 'kind is dict'),
        (1030, 'step not in obj'),
        (1035, 'kind is list'),
        (1036, 'type(step) is not int'),
        (1036, '0 <= step < len(obj)'),
        (1041, 'type(step) is str'),
        (1042, 'step not in obj._fields'),
        (1045, 'kind is tuple'),
        (1046, 'type(step) is not int'),
        (1046, '0 <= step < len(obj)'),
        (1053, 'type(step) is not str'),
        (1053, 'step not in names'),
        (1056, 'kind is _np().ndarray'),
    )),
    '_mask_leaf': ('array type and dtype dispatch for neutral masking', (
        (1075, 'type(parent) is _np().ndarray'),
        (1077, 'scalar is _np().bool_'),
        (1077, 'scalar is _np().str_'),
    )),
    '_normalize_decision_paths': ('path shape and step types', (
        (1084, 'type(decision) is str'),
        (1086, 'type(decision) is tuple'),
        (1087, 'type(p) is tuple'),
        (1087, 'type(p[0]) is str'),
        (1088, 'type(s) in (str, int)'),
        (1090, 'type(decision[0]) is str'),
        (1090, 'type(s) in (str, int)'),
    )),
    '_place_decision': ('decision slot type, bounds and path root presence', (
        (1097, 'type(decision) is int'),
        (1098, '0 <= decision <= len(a)'),
        (1102, 'type(decision) is str'),
        (1103, 'decision in kw'),
        (1107, 'type(decision) is tuple'),
        (1107, 'len(decision) >= 2'),
        (1107, 'type(decision[0]) in (str, int)'),
        (1108, 'type(s) in (str, int)'),
        (1108, 'type(s) is tuple'),
        (1108, 'type(i) is int'),
        (1111, 'type(root) is str'),
        (1112, 'root not in kw'),
        (1116, '0 <= root < len(a)'),
    )),
    '_strip_common_none': ('structural common-None stripping on identical record types', (
        (1129, 'type(left) is type(right)'),
        (1133, 'lv is None'),
        (1133, 'rv is None'),
        (1137, 'type(left) is dict'),
        (1137, 'type(right) is dict'),
        (1137, 'set(left) == set(right)'),
        (1141, 'lv is None'),
        (1141, 'rv is None'),
    )),
    '_catalog_namespace_word': ('mapping type dispatch and namespace key lookup', (
        (1297, 'type(catalog) is dict'),
        (1297, 'type(catalog) is MappingProxyType'),
        (1298, "'bindings' in catalog"),
        (1298, "path in catalog['bindings']"),
        (1300, "'binding' in catalog"),
    )),
    '_namespace_binding_matches': ('array kind, rank, batch non-emptiness and trailing-shape checks before per-row same()', (
        (1311, 'expected_word is None'),
        (1314, 'type(expected_word) is np.ndarray'),
        (1315, 'type(actual_word) is np.ndarray'),
        (1316, 'expected_word.ndim == 1'),
        (1316, 'actual_word.ndim == 2'),
        (1317, '(type(actual_word) is np.ndarray) is not (type(expected_word) is np.ndarray)'),
        (1317, 'type(actual_word) is np.ndarray'),
        (1317, 'type(expected_word) is np.ndarray'),
        (1319, 'actual_word.shape[0] < 1'),
        (1319, 'actual_word.shape[1:] != expected_word.shape'),
    )),
    '_bool_leaf': ('exact bool / 0-d bool array type, shape and dtype checks at pinned presence/possession paths', (
        (1330, 'kind is bool'),
        (1333, 'kind is np.bool_'),
        (1335, 'kind is np.ndarray'),
        (1337, 'arr.shape != ()'),
        (1337, 'arr.dtype.type is not np.bool_'),
    )),
    '_project_tuple_keys': ('strict 2-tuple key shape, side/species validation and bijective count check', (
        (1347, 'type(mapping) is not dict'),
        (1351, 'type(k) is not tuple'),
        (1351, 'len(k) != 2'),
        (1354, "kind == 'side_str_species'"),
        (1355, 'type(side) is not str'),
        (1355, "side not in ('p1', 'p2')"),
        (1357, 'type(species) is not str'),
        (1357, "':' in species"),
        (1357, "':' in side"),
        (1358, 'species != species.strip()'),
        (1358, 'species != species.lower()'),
        (1361, "kind == 'side_int_species'"),
        (1362, 'type(side) is not int'),
        (1362, 'side not in (0, 1)'),
        (1364, 'type(species) is not str'),
        (1364, "':' in species"),
        (1365, 'species != species.strip()'),
        (1365, 'species != species.lower()'),
        (1370, 'proj in out'),
        (1373, 'len(out) != len(mapping)'),
    )),
    '_rng_state_evidence': ('exact random.Random type check', (
        (1381, 'type(rng) is not random.Random'),
    )),
    '_freeze_proxy_value': ('exact MappingProxyType type dispatch and mutable dict refusal at pinned proxy paths', (
        (1399, 'kind is not MappingProxyType'),
        (1401, 'kind is MappingProxyType'),
        (1407, 'kind is dict'),
        (1409, 'kind is tuple'),
        (1413, 'kind is list'),
        (1415, 'kind is _np().ndarray'),
    )),
    '_detach_snapshot_value': ('type dispatch for materialising immutable non-proxy Root field snapshots', (
        (1427, 'value is None'),
        (1427, 'kind in (bool, int, float, str)'),
        (1429, 'kind is _np().ndarray'),
        (1433, 'kind in numpy_scalar_types()'),
        (1435, 'kind is dict'),
        (1437, 'kind is list'),
        (1441, 'kind is tuple'),
    )),
    '_project_fresh_root': ('exact frozen Root and DecisionAddress dataclass field checks', (
        (1452, 'field_names != _ROOT_FIELDS'),
        (1456, 'tuple(f.name for f in dataclasses.fields(addr)) == _ADDRESS_FIELDS'),
        (1463, 'obj.owning_wire is None'),
    )),
    '_check_clean_flags': ('boolean admission/mask flag checks', (
        (1473, "'admitted' in output"),
        (1473, "output['admitted'] is not True"),
        (1475, "'masked' in output"),
        (1475, "output['masked'] is not False"),
        (1477, "'error' in output"),
    )),
    '_paths_overlap': ('closed path prefix comparison', (
        (1484, 'a[:n] == b[:n]'),
    )),
    '_validate_route_roles': ('pinned role coverage, role-name validation, projection/rng/accumulator/counter_producer/fresh_root/holder_binding targets and path shape checks', (
        (1491, "mode not in ('pair', 'internal')"),
        (1495, 'set(enc_roles) != set(enc_sig.parameters)'),
        (1498, 'role not in ROUTE_ROLES'),
        (1500, "mode == 'pair'"),
        (1503, 'set(fold_roles) != set(fold_sig.parameters)'),
        (1506, 'role not in ROUTE_ROLES'),
        (1509, 'type(slot) is not str'),
        (1509, 'slot not in enc_roles'),
        (1509, "enc_roles[slot] != 'dynamic'"),
        (1514, 'type(group) is not tuple'),
        (1517, 'type(p) is not tuple'),
        (1517, 'type(p[0]) is not str'),
        (1518, "s == '*'"),
        (1518, 'type(s) not in (str, int)'),
        (1520, 'p[0] not in enc_roles'),
        (1520, "enc_roles[p[0]] != 'dynamic'"),
        (1527, 'type(key) is not str'),
        (1530, 'type(kp_key) is str'),
        (1531, 'type(path) is not tuple'),
        (1531, 'type(path[0]) is not str'),
        (1532, "s == '*'"),
        (1532, 'type(s) not in (str, int)'),
        (1534, 'path[0] not in enc_roles'),
        (1534, "enc_roles[path[0]] != 'dynamic'"),
        (1536, "proj_kind not in ('side_str_species', 'side_int_species')"),
        (1540, 'hbk is not None'),
        (1540, 'rev_ext is not None'),
        (1541, "key != 'copied_charges'"),
        (1543, "hbk != 'compiled'"),
        (1545, 'type(rev_ext) is not str'),
        (1548, 'fp is not None'),
        (1548, 'type(fp) is not str'),
        (1552, 'param not in enc_roles'),
        (1552, "enc_roles[param] != 'dynamic'"),
        (1554, "key == 'sleep_support'"),
        (1556, 'type(cp) is not str'),
        (1560, 'frp is not None'),
        (1560, 'rpf is not None'),
        (1561, "key != 'sleep_support'"),
        (1563, 'type(frp) is not str'),
        (1563, 'frp not in enc_roles'),
        (1563, "enc_roles[frp] != 'dynamic'"),
        (1565, "tuple(rpf or ()) != ('own', 'view')"),
    )),
    'wire_fold_witness': ('mode selection', (
        (1586, 'build is not None'),
    )),
    'profile': ('frame/code identity, active-stack membership, per-materialization guard binding and opt-in/revision tracking', (
        (1602, "event == 'call'"),
        (1602, 'frame.f_code is code'),
        (1626, "event == 'call'"),
        (1627, 'code is enclosing_code'),
        (1629, 'code is target_code'),
        (1630, 'rules_kwarg is None'),
        (1635, "event == 'return'"),
        (1636, 'frame in frames'),
        (1639, 'active[-1] is frame'),
        (1672, "event == 'call'"),
        (1672, 'frame.f_code is code'),
        (1675, "event == 'return'"),
        (1675, 'frame in frames'),
        (1717, "event == 'call'"),
        (1718, 'code is enclosing_code'),
        (1720, 'in_enclosing > 0'),
        (1720, 'code is extractor_code'),
        (1721, "frame.f_locals.get('catalog') is holder"),
        (1723, 'in_enclosing > 0'),
        (1723, 'code is target_code'),
        (1726, 'arg_val is last_good_ret[0]'),
        (1730, "event == 'return'"),
        (1731, 'code is enclosing_code'),
        (1731, 'in_enclosing > 0'),
        (1736, 'pair[0] is frame'),
        (1739, 'matched_ext is not None'),
        (1747, 'frame in tgt_frames'),
        (1766, "event == 'call'"),
        (1766, 'frame.f_code is producer_code'),
        (1768, "event == 'return'"),
        (1768, 'frame in frames'),
        (2533, "event == 'call'"),
        (2533, 'frame.f_code in watched'),
        (3063, "event == 'call'"),
        (3064, 'code is route_code'),
        (3067, 'code is sampler_code'),
        (3069, 'code is ref_gen_code'),
        (3071, 'code is scen_gen_code'),
        (3073, 'code is proposal_code'),
        (3075, 'code is site_code'),
        (3078, 'ep is not None'),
        (3080, 'len(ep) > 0'),
        (3084, 'code is mat_code'),
        (3091, 'code is guard_code'),
        (3099, 'code in restore_codes'),
        (3106, 'cur_mat is not None'),
        (3106, 'cur_mat in mat_guarded_frames'),
        (3107, 'cur_mat is not None'),
        (3109, "event == 'return'"),
        (3110, 'proposal_stack[-1][0] is frame'),
        (3112, 'len(arg) >= 1'),
        (3113, 'assignments is not None'),
        (3115, 'mat_active[-1] is frame'),
        (3117, 'gen_stack[-1][1] is frame'),
        (3119, 'sampler_active[-1] is frame'),
        (3121, 'frame in guard_owner'),
        (3123, 'route_active[-1] is frame'),
    )),
    'matches': ('catalog presence check for adapter-carried counter producer binding', (
        (1662, 'cat is not None'),
    )),
    '_has_pressured_calls': ('nonempty pressured_calls tuple shape and positive integer count check', (
        (1708, 'len(item) == 2'),
        (1709, 'type(item[0]) is str'),
        (1710, 'type(item[1]) is int'),
        (1710, 'item[1] > 0'),
    )),
    '_check_copied_pp_used_delta': ('array shape, integer dtype, owner bounds and exact +1 peer Sleep Talk slot delta check', (
        (1785, "'copied_pp_used' in apr_raw"),
        (1785, "'copied_pp_used' in dec_raw"),
        (1789, 'type(a_val) is np.ndarray'),
        (1790, 'type(d_val) is np.ndarray'),
        (1793, 'a_arr.shape != (1, 2, 4)'),
        (1793, 'd_arr.shape != (1, 2, 4)'),
        (1794, 'a_arr.dtype == np.bool_'),
        (1795, 'd_arr.dtype == np.bool_'),
        (1797, 'type(owner) is not int'),
        (1797, 'owner not in (0, 1)'),
        (1803, 'x != 0'),
        (1805, 'x == 1'),
        (1806, 'x != 0'),
        (1807, 'len(plus_one) != 1'),
        (1807, 'nonzero != plus_one'),
    )),
    '_check_root_sleep_projection_linkage': ('Root.address.owner bounds, exact single-sleeper changed-coordinate linkage across public/view projections, and F13 _b2_root_inputs shape/dtype/cell checks before same()', (
        (1818, 'type(owner) is not int'),
        (1818, 'owner not in (0, 1)'),
        (1864, 'a_pst != d_pst'),
        (1865, 'a_psk != d_psk'),
        (1866, 'len(st_changed) != 1'),
        (1868, 'sk_changed != st_changed'),
        (1871, 'a_fst != d_fst'),
        (1872, 'a_fsk != d_fsk'),
        (1873, 'a_ost != d_ost'),
        (1874, 'a_osk != d_osk'),
        (1875, 'tside == foe'),
        (1876, 'foe_st_chg != [(tb, tslot)]'),
        (1876, 'foe_sk_chg != [(tb, tslot)]'),
        (1880, 'int(a_slots[tb, j]) == tslot'),
        (1881, 'len(mapped) != 1'),
        (1881, 'own_st_chg != mapped'),
        (1881, 'own_sk_chg != mapped'),
        (1887, "'numeric_features' in b2_a"),
        (1887, "'numeric_features' in b2_b"),
        (1891, 'nf_a.shape != (23, 132)'),
        (1891, 'nf_b.shape != (23, 132)'),
        (1891, 'nf_a.dtype != np.float32'),
        (1891, 'nf_b.dtype != np.float32'),
        (1894, 'nf_a != nf_b'),
        (1895, 'len(nf_changed) != 1'),
        (1899, 'nf_changed[0] != (exp_tok, exp_col)'),
    )),
    '_check_one': ('Root.public/view shape checks and readout own_order -> physical_to_public slot bounds before same()', (
        (1832, 'pub_st.ndim != 3'),
        (1832, 'pub_st.shape[1:] != (2, 6)'),
        (1832, 'pub_sk.shape != pub_st.shape'),
        (1836, 'own_order.shape != pub_st.shape'),
        (1836, 'phys_to_pub.shape != pub_st.shape'),
        (1844, 'slots >= 0'),
        (1845, 'slots >= 0'),
    )),
    '_check_sleep_support_linkage': ('settled-origin structure and matching sleep_support frame arguments', (
        (1929, 'loc is None'),
        (1934, 'sig_tuple in settled'),
    )),
    '_wire_route': ('pinned inventory lookup, callable paths, role dispatch, fold-tuple unpacking, fresh Root identity checks, compiled->revision chain checks, static identity/digest revalidation, rng identity, accumulator checks, sleep_turns slot-count check and mode selection', (
        (1958, '(field, site) not in rows'),
        (1965, '_module_path(up) != upstream'),
        (1967, '_module_path(consumer_fn) != site'),
        (1974, 'decision_view is not None'),
        (1975, 'build_binding is not None'),
        (1977, "mode == 'pair'"),
        (1978, 'set(expected) != set(rr.DESCRIBED_REVISIONS)'),
        (1981, '_refusal_expected(expected[r]) is not None'),
        (1983, 'consequence_key not in expected[r]'),
        (1991, "recording.get('field') != field"),
        (1995, 'binding_builder is not None'),
        (1999, "mode == 'pair'"),
        (2000, "mode == 'pair'"),
        (2001, 'type(k) is str'),
        (2003, "spec.get('holder_binding_kind') is not None"),
        (2003, "binding_kind != 'revision'"),
        (2074, 'binding_builder is None'),
        (2079, "mode == 'pair'"),
        (2083, "'state' in fold_roles"),
        (2083, "'initial_state' not in fold_spec"),
        (2088, "role == 'binding'"),
        (2088, 'pname in extra_fold'),
        (2095, "role == 'binding'"),
        (2097, "role == 'dynamic'"),
        (2098, "pname == 'state'"),
        (2100, "pname == 'chunk'"),
        (2102, 'pname in chunk'),
        (2104, 'pname in fkw'),
        (2109, "role == 'static'"),
        (2118, 'type(raw_fold) is not tuple'),
        (2118, 'len(raw_fold) != 2'),
        (2121, 'fold_error is not None'),
        (2126, "role == 'static'"),
        (2129, 'snap_after != static_before[key][r]'),
        (2138, 'state.error is not None'),
        (2140, "'error' in state"),
        (2149, 'fresh_root_param is not None'),
        (2150, 'fresh_root_param not in ekw'),
        (2155, 'root_1 is root_2'),
        (2166, "mode == 'pair'"),
        (2166, "spec['state_slot'] in ekw"),
        (2169, "role == 'binding'"),
        (2169, 'pname in ekw'),
        (2171, "mode == 'pair'"),
        (2174, "role == 'binding'"),
        (2176, "role == 'dynamic'"),
        (2176, 'pname in ekw'),
        (2176, "mode != 'pair'"),
        (2176, "pname != spec['state_slot']"),
        (2177, 'pname not in rng_params'),
        (2177, 'pname != fresh_root_param'),
        (2183, "role == 'binding'"),
        (2183, 'ebound.arguments[pname] is not holder'),
        (2192, "role == 'static'"),
        (2203, 'aval is not None'),
        (2203, 'type(aval) is list'),
        (2203, 'len(aval) == 0'),
        (2208, "role != 'dynamic'"),
        (2210, 'p in rng_params'),
        (2212, 'p in accumulator_params'),
        (2214, 'p == fresh_root_param'),
        (2218, "mode == 'pair'"),
        (2219, "consequence_key == 'sleep_support'"),
        (2229, 'rev_extractor is not None'),
        (2256, "role == 'static'"),
        (2258, 'snap_after != static_before[pname][r]'),
        (2261, 'fresh_root_param is not None'),
        (2272, 'consequence_key not in got'),
        (2278, "mode == 'internal'"),
        (2284, 'p in key_projections'),
        (2293, 'cfg_a is not None'),
        (2293, 'cfg_b is not None'),
        (2297, 'static_objs[pname][rev_a] is not static_objs[pname][rev_b]'),
        (2299, 'static_before[pname][rev_a] != static_after[pname][rev_b]'),
        (2303, 'rng_objs[rp][rev_a] is rng_objs[rp][rev_b]'),
        (2307, 'fresh_root_param is not None'),
        (2307, 'root_objs[rev_a] is root_objs[rev_b]'),
        (2315, "consequence_key == 'copied_charges'"),
        (2315, 'rev_extractor is not None'),
        (2317, "consequence_key == 'sleep_support'"),
        (2318, 'fresh_root_param is not None'),
        (2322, 'len(cpath) >= 2'),
        (2322, "cpath[-1] in ('sleep_turns', 'sleep_skipped_turns')"),
        (2325, 'ca.shape != cb.shape'),
        (2327, 'ca != cb'),
        (2328, 'changed > 1'),
        (2335, 'va is not None'),
        (2335, 'vb is None'),
        (2345, 'va is None'),
        (2345, 'vb is None'),
        (2347, 'type(va) is dict'),
        (2349, 'type(vb) is dict'),
        (2356, "mode == 'pair'"),
        (2361, 'fresh_root_param is not None'),
        (2365, 'swap_root_obj is root_objs[rev_b]'),
        (2365, 'swap_root_obj is root_objs[rev_a]'),
        (2374, 'dpath[0] == fresh_root_param'),
        (2381, "consequence_key == 'sleep_support'"),
        (2384, "role == 'dynamic'"),
        (2385, 'p in rng_params'),
        (2390, 'p in accumulator_params'),
        (2391, 'type(observed[rev_a][3].arguments[p]) is list'),
        (2392, 'p == fresh_root_param'),
        (2397, 'fresh_root_param is not None'),
        (2397, 'dpath[0] == fresh_root_param'),
        (2402, "consequence_key == 'sleep_support'"),
        (2406, 'fresh_root_param is not None'),
        (2420, 'consequence_key not in swap_got'),
    )),
    '_project_facts_for_cmp': ('nested facts key_projection path prefix and dict type check', (
        (2027, "kp_path[0] == 'facts'"),
        (2027, 'len(kp_path) > 1'),
        (2029, 'type(val) is dict'),
    )),
    '_build_encode_checked': ('counter-producer and facts-producer provenance checks', (
        (2036, 'counter_producer is not None'),
        (2043, 'facts_producer is not None'),
        (2055, "'facts' in kw"),
        (2061, "'detached' in kw"),
        (2064, "cpath[0] == 'detached'"),
    )),
    '_refusing_frame': ('traceback frames by code identity', (
        (2434, 'tb is not None'),
        (2435, 'tb.tb_frame.f_code is code'),
    )),
    '_wire_end_to_end': ('listed rows, site paths, argument shapes, revision set, refusal presence and frame identity, and the closed upstream refusal dispatch', (
        (2445, "(field, site) not in tuple(getattr(table, 'RAISING_WIRE_ROWS', ()))"),
        (2448, '_module_path(fn) != site'),
        (2448, '_module_path(up) != upstream'),
        (2453, 'decision is not None'),
        (2453, 'decision_view is not None'),
        (2456, "recording.get('field') != field"),
        (2459, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
        (2463, 'set(expected) != set(rr.DESCRIBED_REVISIONS)'),
        (2468, 'refusals[r] is None'),
        (2474, 'closed is not None'),
        (2474, 'refusals[r] is not None'),
        (2492, 'refusals[r] is not None'),
        (2495, 'raised is None'),
        (2498, 'frame is None'),
        (2498, 'f is frame'),
        (2499, "binding_kind == 'record'"),
        (2503, 'raised is not None'),
    )),
    '_refusal_at_successor_only': ('revision ids and refusal presence', (
        (2578, 'r != rr.CHAMPION_REVISION'),
        (2579, 'refusals[successor] is None'),
        (2579, 'refusals[rr.CHAMPION_REVISION] is not None'),
    )),
    '_raised_in': ('traceback frames by code identity', (
        (2587, 'tb is not None'),
        (2588, 'tb.tb_frame.f_code is code'),
    )),
    '_check_refusal': ('the exception type', (
        (2599, 'type(error) is not error_type'),
    )),
    '_wire': ('site paths, revision set, listed rows, WIRE_DIRECT_SPECS static/binding parameter pinning and outcome kinds', (
        (2608, '_module_path(fn) != site'),
        (2608, '_module_path(up) != upstream'),
        (2611, 'decision_view is not None'),
        (2613, 'set(expected) != set(rr.DESCRIBED_REVISIONS)'),
        (2618, 'refusals[r] is None'),
        (2622, "(field, site) not in tuple(getattr(table, 'RAISING_WIRE_ROWS', ()))"),
        (2631, 'build_static is not None'),
        (2631, 'build_binding is not None'),
        (2634, '(field, site) not in direct_specs'),
        (2637, 'scenario is None'),
        (2637, 'sha256 is None'),
        (2640, "direct_recording.get('field') != field"),
        (2643, 'build_static is not None'),
        (2651, 'pname not in up_allowed'),
        (2653, 'pname in upstream_kwargs'),
        (2653, 'pname == rules_kwarg'),
        (2658, 'pname not in site_allowed'),
        (2660, 'pname in kwargs'),
        (2660, 'pname == decision'),
        (2664, 'build_binding is not None'),
        (2680, 'refusals[r] is None'),
        (2686, 'refusals[r] is not None'),
        (2692, 'site_binding_builder is not None'),
        (2698, 'bname not in allowed_site_bindings'),
        (2700, 'bname in kw_base'),
        (2700, 'bname == decision'),
        (2713, "_snapshot_static(val, f'{site}:up:{pname}') != static_snaps_before[f'up:{pname}']"),
        (2716, "_snapshot_static(val, f'{site}:site:{pname}') != static_snaps_before[f'site:{pname}']"),
        (2718, "observed[r][0] == 'value'"),
        (2719, 'len(values) == 2'),
        (2723, "kind == 'value'"),
        (2725, "observed[r][0] == 'value'"),
        (2726, 'len(outputs) == 2'),
    )),
    '_derive_possession_control': ('exact scalar type dispatch for flipping the possession leaf', (
        (2751, 'type(current) is _np().bool_'),
    )),
    '_engine_global': ('pinned inventory lookup, engine revision, callable paths, arity, scenario field, observer bounds and static identity/digest revalidation', (
        (2782, '(field, site) not in rows'),
        (2785, 'r != rr.CHAMPION_REVISION'),
        (2786, 'rr.ENGINE_REVISION != successor'),
        (2791, "_module_path(up) != spec['upstream']"),
        (2791, '_module_path(fn) != site'),
        (2793, 'len(inspect.signature(up).parameters) == 0'),
        (2806, "recording.get('field') != field"),
        (2814, 'set(records) != set(rr.DESCRIBED_REVISIONS)'),
        (2821, 'key in entry'),
        (2840, "up_bound.arguments.get('initial') is True"),
        (2843, 'use_arg is not None'),
        (2858, 'type(pre_item) is str'),
        (2872, 'observed_trackers.error is not None'),
        (2895, 'obs_sides is not None'),
        (2897, 'obs_arr.size == 0'),
        (2897, 'int(x) in (0, 1)'),
        (2899, 'type(member_slot) is tuple'),
        (2899, 'len(member_slot) == 3'),
        (2901, 'int(obs_arr[b_idx]) != 1 - int(side_idx)'),
        (2912, 'carry_slot in skw'),
        (2917, 'ebound.arguments[carry_slot] is not pub'),
        (2920, 'sp in ebound.arguments'),
        (2925, 'p != carry_slot'),
        (2925, 'p not in static_params'),
        (2929, 'sp in ebound.arguments'),
        (2931, 'after != static_snaps_before[sp][label]'),
        (2938, "'item_held' not in got"),
        (2949, "static_objs[sp]['december'] is not static_objs[sp]['control']"),
        (2951, "static_snaps_before[sp]['december'] != static_snaps_after[sp]['control']"),
        (2963, "'revealed_item' in results['december']"),
        (2963, "'revealed_item' in results['control']"),
        (2964, "'revealed_item' not in results['december']"),
        (2964, "'revealed_item' not in results['control']"),
    )),
    '_is_exempt_sampling_payload': ('exact key-set, type string, int seed and event_type checks for pre-materialization sampling generators', (
        (3031, "gen_kind == 'scenario_generate_team'"),
        (3032, "keys == {'type', 'seed'}"),
        (3032, "payload.get('type') == 'scenario_generate_team'"),
        (3033, "type(payload.get('seed')) is int"),
        (3033, "event_type == 'scenario_team_generated'"),
        (3034, "gen_kind == 'reference_generate_set'"),
        (3036, "keys == {'type', 'seed', 'species'}"),
        (3036, "payload.get('type') == 'reference_generate_set'"),
        (3037, "type(payload.get('seed')) is int"),
        (3037, 'type(sp) is str'),
        (3038, "event_type == 'reference_set_generated'"),
    )),
    '_april_guarded': ('listed row, production targets, site path, callable distinctness, opt-ins, refusal keys, revision sets, per-materialization guard and payload checks and frame identity', (
        (3145, "(field, site) not in tuple(getattr(table, 'APRIL_ONLY_GUARDED_ROWS', ()))"),
        (3147, '(field, site) in APRIL_GUARDED_TARGETS'),
        (3149, '(route_callable, materialization_callable, guard_callable) != expected_targets'),
        (3152, '(field, site) in APRIL_GUARDED_SAMPLER_TARGETS'),
        (3154, '(sampler_callable, tuple(sampling_generator_callables)) != expected_sampler'),
        (3156, 'len(tuple(sampling_generator_callables)) != 2'),
        (3159, '_module_path(site_fn) != site'),
        (3170, 'len({route_fn.__code__, mat_fn.__code__, guard_fn.__code__}) != 3'),
        (3172, 'tuple(opt_ins) != APRIL_GUARDED_OPT_INS'),
        (3174, 'set(april_expected) != set(APRIL_GUARDED_OPT_INS)'),
        (3178, 'set(refusals) != set(APRIL_GUARDED_OPT_INS)'),
        (3184, 'set(entry) != refusal_combos'),
        (3189, 'parsed is None'),
        (3198, "recording.get('field') != field"),
        (3209, 'combo not in opt_cases'),
        (3226, "opt == 'reference_rest_sleep'"),
        (3227, 'rest_flag is not True'),
        (3227, 'joint_arg is not None'),
        (3231, 'rest_flag is not False'),
        (3231, 'joint_arg is None'),
        (3241, 'len(matching_guard) != len(guard_calls)'),
        (3243, "combo == 'april_april'"),
        (3244, 'raised is not None'),
        (3248, 'mframe in guarded_mats'),
        (3259, "pay.get('type') in _FORBIDDEN_RESTORE_TYPES"),
        (3261, "pay.get('type') != 'materialize'"),
        (3262, 'k in pay'),
        (3266, "opt == 'reference_joint_sleep'"),
        (3283, "pay.get('type') == 'materialize'"),
        (3288, "mev != 'materialized'"),
        (3291, "opt == 'reference_rest_sleep'"),
        (3292, "mpay.get('referenceRestSleep') is not True"),
        (3292, "mpay.get('referenceJointSleep') is not None"),
        (3296, "mpay.get('referenceRestSleep') is not False"),
        (3296, "mpay.get('referenceJointSleep') is None"),
        (3309, 'raised is None'),
        (3314, 'frame is None'),
        (3314, 'f is frame'),
        (3317, "combo == 'source_mismatch'"),
    )),
    'closed_inventory_roster': ('default table check', (
        (3323, 'table is None'),
    )),
    'preflight_closed_inventories': ('roster coverage, inventory dispatch, static identity/digest revalidation, fresh Root identity checks and parameter presence checks', (
        (3353, 'table is None'),
        (3357, 'given_roster != expected_roster'),
        (3378, 'set(rev_inputs) != {rev_a, rev_b}'),
        (3381, "inv == 'WIRE_ROUTE_ROWS'"),
        (3382, "inv == 'WIRE_DIRECT_SPECS'"),
        (3383, "inv == 'ENGINE_GLOBAL_ROWS'"),
        (3385, "inv == 'CLOSED_UPSTREAM_REFUSAL_ROWS'"),
        (3407, 'frp is not None'),
        (3407, "frp in entry.get('fresh_roots', {})"),
        (3410, 'r1 is r2'),
        (3429, 'rev_a in by_rev'),
        (3429, 'rev_b in by_rev'),
        (3430, 'by_rev[rev_a] is not by_rev[rev_b]'),
        (3435, 'after_a != static_before[sp][rev_a]'),
        (3435, 'after_b != static_before[sp][rev_b]'),
        (3444, 'type(k) is str'),
        (3461, 'type(va) is dict'),
        (3463, 'type(vb) is dict'),
        (3468, 'dp not in da'),
        (3468, 'dp not in db'),
        (3477, "spec.get('mode') == 'pair'"),
        (3481, 'frp is not None'),
        (3481, 'dpath[0] == frp'),
    )),
    '_refusal_expected': ('the refusal spec shape', (
        (3493, "'raises' in value"),
        (3495, "set(value) != {'raises', 'match'}"),
        (3495, "type(value['raises']) is not str"),
        (3495, "type(value['match']) is not str"),
    )),
    '_discover': ('wrapper identity', (
        (3528, 'function is wrapper'),
    )),
    'snapshot_before_mutation': ('type dispatch for detached pre-mutation census snapshots', (
        (3542, 'value is None'),
        (3542, 'type(value) in (bool, int, float, str)'),
        (3551, 'type(k) is not str'),
        (3559, 'type(value) is list'),
        (3561, 'type(value) is tuple'),
    )),
    '_v4_showdown_column_name': ('pokezero.showdown V4 column index lookup', (
        (3569, "kind == 'numeric'"),
        (3571, 'type(getattr(sd, name)) is int'),
        (3573, 'int(sd.v4_numeric_index(getattr(sd, name))) == index'),
        (3577, "kind == 'categorical'"),
        (3579, 'getattr(sd, name) == index'),
    )),
    'diff_structure_snapshots': ('structural type/shape/dtype/tag dispatch and changed-coordinate enumeration for the kept census guard (scalars delegate to same())', (
        (3588, 'out is None'),
        (3590, 'snap_a is snap_b'),
        (3592, 'type(snap_a) is not type(snap_b)'),
        (3598, 'snap_a.shape != snap_b.shape'),
        (3598, 'snap_a.dtype != snap_b.dtype'),
        (3602, 'snap_a.size == 0'),
        (3604, 'snap_a != snap_b'),
        (3608, "'_b2_root_inputs' in path"),
        (3608, "path[-1] == 'numeric_features'"),
        (3613, 'type(snap_a) is tuple'),
        (3613, "snap_a[0] in ('__map__', '__nt__', '__dc__')"),
        (3615, 'tag != snap_b[0]'),
        (3615, "tag != '__map__'"),
        (3615, 'snap_a[1] != snap_b[1]'),
        (3621, 'ka != kb'),
        (3627, 'type(snap_a) is tuple'),
        (3627, "snap_a[0] in ('__list__', '__tuple__')"),
        (3628, 'snap_a[0] != snap_b[0]'),
        (3632, 'len(sa) != len(sb)'),
        (3638, 'type(snap_a) is tuple'),
        (3638, "snap_a[0] in ('__rng__', '__obj__')"),
        (3639, 'snap_a != snap_b'),
        (3642, 'type(snap_a) in (bool, int, float, str)'),
    )),
    'check_difference_census': ('kept census guard checks for site coverage, worker errors, separate sections, explicit projected_view_diffs, class admission, metadata changes and approved coordinates', (
        (3663, "'error_rc' in entry"),
        (3666, 'section not in entry'),
        (3673, 'path not in admitted'),
        (3677, 'dclass not in CENSUS_DIFF_CLASSES'),
        (3677, "dclass == 'unrelated'"),
        (3679, "diff.get('kind') == 'array_meta_diff'"),
        (3681, "dclass == 'binding_or_schema'"),
        (3682, "'projected_view_diffs' not in entry"),
        (3686, "diff.get('kind') == 'array_diff'"),
        (3688, "'approved_coords' in rule"),
        (3690, 'c not in approved'),
        (3693, "'max_changed_coords' in rule"),
        (3693, "len(coords) > rule['max_changed_coords']"),
    )),
    'run_roster': ('roster ids and wrapper identity', (
        (3709, 'len(set(listed)) != len(listed)'),
        (3710, 'listed.count(t) > 1'),
        (3713, 'e[0] in found'),
        (3729, '(t, wrapper) in EXECUTED'),
        (3729, 't not in bad'),
    )),
    '_closed_upstream_refusal': ('the closed row shape, the expected refusal against the row, construction success, the refusal type and reason, the raising frame and guard line, the verified pin and the encoder revision', (
        (2523, 'type(closed) is not dict'),
        (2523, 'set(closed) != CLOSED_REFUSAL_KEYS'),
        (2527, 'error_type is not refusal_type'),
        (2527, "reason != closed['reason']"),
        (2545, 'raised is None'),
        (2550, 'type(raised) is not refusal_type'),
        (2550, "raised.args != (closed['reason'],)"),
        (2554, 'last is not None'),
        (2554, 'last.tb_next is not None'),
        (2556, 'last is None'),
        (2556, 'last.tb_frame.f_code is not origin.__code__'),
        (2560, '1 <= index < len(lines)'),
        (2560, "lines[index - 1].strip() != closed['guard']"),
        (2566, 'type(pin) is not world_source.WorldPin'),
        (2566, 'pin.verified is not world_source._SEAL'),
        (2567, "pin.name != closed['set_source']"),
        (2571, 'adapter is None'),
        (2571, 'v4_encoder.catalog_rules(adapter.catalog).revision != revision'),
    )),
}

def _scan_non_exempt_comparisons(source):
    """Collect {function_name: [(line, text)]} for every ast.Compare outside the unique top-level module functions
    `same` and `differs`. Duplicate top-level definitions and nested functions never inherit the exemption."""
    tree = ast.parse(source)
    exempt = set()
    for target in ('same', 'differs'):
        defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == target]
        if len(defs) != 1:
            raise AssertionError(f'expected exactly one top-level {target!r} definition, found {len(defs)}')
        exempt.add(defs[0])
    found = {}

    def visit(node, function, in_exempt):
        for child in ast.iter_child_nodes(node):
            is_fn = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            next_fn = child.name if is_fn else function
            next_exempt = (child in exempt) if is_fn else in_exempt
            if isinstance(child, ast.Compare) and not next_exempt:
                found.setdefault(next_fn, []).append(
                    (child.lineno, ast.get_source_segment(source, child).replace('\n', ' ')))
            visit(child, next_fn, next_exempt)

    visit(tree, '<module>', False)
    return found


_COMPARISON_LIBRARY_CALLS = frozenset({
    'array_equal', 'array_equiv', 'allclose', 'isclose', 'cmp_to_key', 'assert_array_equal',
})
_OPERATOR_COMPARISON_CALLS = frozenset({'eq', 'ne', 'lt', 'le', 'gt', 'ge', 'is_', 'is_not'})


def _scan_comparison_library_calls(source):
    """Return [(line, call_text)] for any comparison-library call in `source`."""
    tree = ast.parse(source)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                if fn.attr in _COMPARISON_LIBRARY_CALLS:
                    hits.append((node.lineno, ast.get_source_segment(source, node)))
                elif isinstance(fn.value, ast.Name) and fn.value.id == 'operator' and fn.attr in _OPERATOR_COMPARISON_CALLS:
                    hits.append((node.lineno, ast.get_source_segment(source, node)))
            elif isinstance(fn, ast.Name) and fn.id in _COMPARISON_LIBRARY_CALLS:
                hits.append((node.lineno, ast.get_source_segment(source, node)))
    return hits


class ComparisonChokePointTests(unittest.TestCase):
    """Evidence is compared only by the top-level same() and differs(), and each requires substantive evidence on
    both sides."""

    def test_evidence_is_compared_only_by_same_and_differs(self):
        source = Path(witness.__file__).read_text()
        found = _scan_non_exempt_comparisons(source)
        self.assertEqual(found, {name: list(items) for name, (_, items) in NON_EVIDENCE_COMPARISONS.items()})

    def test_nested_function_named_same_cannot_inherit_exemption(self):
        nested = (
            "def same(a, b):\n    return a == b\n"
            "def differs(a, b):\n    return a != b\n"
            "def outer(x, y):\n    def same(u, v):\n        return u == v\n    return same(x, y)\n"
        )
        found = _scan_non_exempt_comparisons(nested)
        self.assertEqual(found, {'same': [(7, 'u == v')]})

    def test_duplicate_top_level_same_or_differs_is_refused(self):
        dup_same = "def same(a, b): return a == b\ndef same(a, b): return a == b\ndef differs(a, b): return a != b\n"
        with self.assertRaisesRegex(AssertionError, "expected exactly one top-level 'same' definition, found 2"):
            _scan_non_exempt_comparisons(dup_same)
        dup_diff = "def same(a, b): return a == b\ndef differs(a, b): return a != b\ndef differs(a, b): return a != b\n"
        with self.assertRaisesRegex(AssertionError, "expected exactly one top-level 'differs' definition, found 2"):
            _scan_non_exempt_comparisons(dup_diff)
        missing_diff = "def same(a, b): return a == b\n"
        with self.assertRaisesRegex(AssertionError, "expected exactly one top-level 'differs' definition, found 0"):
            _scan_non_exempt_comparisons(missing_diff)

    def test_no_comparison_library_calls_in_witness_helper(self):
        source = Path(witness.__file__).read_text()
        self.assertEqual(_scan_comparison_library_calls(source), [])
        seeded = "import operator, numpy as np\nok = operator.eq(1, 1) and np.array_equal([1], [1])\n"
        self.assertEqual(len(_scan_comparison_library_calls(seeded)), 2)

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


# ---- v12 witness fixtures & tests (binding kinds, F1 readout, F2 pair/roles, projection, April-only guarded) ---

class _SubStr(str):
    pass


def _v12_upstream_compiled(*, compiled_rules):
    return 1 if compiled_rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0


def _v12_upstream_revision(*, simulator_revision):
    return 0 if simulator_revision == rr.CHAMPION_REVISION else 1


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
    tag = 'a' if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 'b'
    return {'charge': 1, 'noise': tag}


def _v12_fold_nested_context(context, base):
    return base - context['items']['removed']


def _v12_fold_from_complex(decision, base):
    return base - decision['charge']


def _v12_e2e_substr_entry(payload):
    """Counterexample: passes a str subclass as simulator_revision to the upstream."""
    rev = _SubStr(payload['revision'])
    val = _v12_upstream_revision(simulator_revision=rev)
    if rev != rr.CHAMPION_REVISION:
        raise ValueError('the source is ambiguous')
    return payload['value'] - val


# ---- F2 pair-route & internal-route fixtures ----

class _V12Catalog:
    """Non-grammar catalog holder carrying MappingProxyType, CompiledRules aliases, namespace word and config."""
    def __init__(self, rules, *, binding_word, config=('v4', 1), aliases=None):
        from types import MappingProxyType
        self.rules = rules
        self.aliases = (rules,) if aliases is None else tuple(aliases)
        self.ids = MappingProxyType({'Leftovers': 1})
        self.binding = binding_word
        self.config = config


def _v12_item_strip_rule(*, rules):
    return rules.knocked_off_item == 'stripped_on_switch_in'


def _v12_pair_fold_chunk(state, chunk, catalog):
    strip = _v12_item_strip_rule(rules=catalog.rules)
    items = dict(state['context']['items'])
    if chunk.get('arrive'):
        if strip:
            items['removed'] = [True, items['removed'][1]]
            items['current'] = [0, items['current'][1]]
            items['knocked'] = [True, False]
        else:
            items['removed'] = [False, items['removed'][1]]
            items['current'] = [1, items['current'][1]]
            items['knocked'] = None
    return {'context': {'items': items, 'other': state['context']['other']}, 'binding': state['binding'], 'error': 0}


def _v12_pair_fold_chunk_with_error(state, chunk, catalog):
    out = _v12_pair_fold_chunk(state, chunk, catalog)
    err = chunk.get('fold_err', 0)
    return out, err


def _v12_pair_fold_not_a_tuple(state, chunk, catalog):
    return _v12_pair_fold_chunk(state, chunk, catalog)


def _v12_pair_fold_only_knocked(state, chunk, catalog):
    """Counterexample: only the optional knocked field differs; removed/current stay unchanged."""
    strip = _v12_item_strip_rule(rules=catalog.rules)
    items = dict(state['context']['items'])
    items['knocked'] = [True, False] if strip else None
    return {'context': {'items': items, 'other': state['context']['other']}, 'binding': state['binding'], 'error': 0}


def _v12_pair_fold_ignore_last_chunk(state, chunk, catalog):
    """Counterexample: ignores the second chunk (returns earlier chunk's state)."""
    _v12_item_strip_rule(rules=catalog.rules)
    if chunk.get('arrive'):
        return state
    return state


def _v12_pair_fold_no_upstream(state, chunk, catalog):
    """Counterexample: never calls the upstream rule inside fold_chunk."""
    items = dict(state['context']['items'])
    if chunk.get('arrive') and catalog.binding == 'dec':
        items['removed'] = [True, False]
        items['current'] = [0, 1]
    return {'context': {'items': items, 'other': state['context']['other']}, 'binding': state['binding'], 'error': 0}


def _v12_pair_fold_unrelated_slot(state, chunk, catalog):
    """Counterexample: also alters an unrelated slot in context.other."""
    out = _v12_pair_fold_chunk(state, chunk, catalog)
    out['context']['other'] = 9 if out['context']['items']['removed'][0] else 1
    return out


def _v12_pair_project_opponent(items, observer):
    known = int(items['current'][0] > 0 and not items['removed'][0])
    return {'known_item': known, 'observer': observer}


def _v12_pair_other_consumer(items, observer):
    return {'known_item': int(not items['removed'][0]), 'observer': observer}


def _v12_pair_encode(state, own, catalog, *, observer_sides, tables):
    proj = _v12_pair_project_opponent(state['context']['items'], observer_sides)
    held = int(not state['context']['items']['removed'][0])
    return {'known_item': proj['known_item'], 'item_held': held, 'admitted': True, 'masked': False, 'error': 0}


def _v12_pair_encode_wrong_consumer(state, own, catalog, *, observer_sides, tables):
    proj = _v12_pair_other_consumer(state['context']['items'], observer_sides)
    return {'known_item': proj['known_item'], 'item_held': proj['known_item'], 'admitted': True, 'masked': False, 'error': 0}


def _v12_pair_encode_mutates_static(state, own, catalog, *, observer_sides, tables):
    tables['mutated'] = tables.get('mutated', 0) + 1
    return _v12_pair_encode(state, own, catalog, observer_sides=observer_sides, tables=tables)


def _v12_pair_encode_ignores_decision(state, own, catalog, *, observer_sides, tables):
    """Counterexample: reads catalog.binding instead of state.context.items.removed (fails decision swap)."""
    _v12_pair_project_opponent(state['context']['items'], observer_sides)
    val = 0 if catalog.binding == 'dec' else 1
    return {'known_item': val, 'item_held': val, 'admitted': True, 'masked': False, 'error': 0}


def _v12_pair_encode_masked_on_swap(state, own, catalog, *, observer_sides, tables):
    """Counterexample: returns masked zeros when April catalog meets December removed=True."""
    _v12_pair_project_opponent(state['context']['items'], observer_sides)
    removed = state['context']['items']['removed'][0]
    if catalog.binding == 'apr' and removed:
        return {'known_item': 0, 'item_held': 0, 'admitted': False, 'masked': True, 'error': 0}
    val = int(not removed)
    return {'known_item': val, 'item_held': val, 'admitted': True, 'masked': False, 'error': 0}


def _v12_pair_encode_reads_knocked(state, own, catalog, *, observer_sides, tables):
    """Counterexample: reads only the optional April-absent knocked array so outputs appear to differ."""
    _v12_pair_project_opponent(state['context']['items'], observer_sides)
    val = 0 if state['context']['items']['knocked'] is not None else 1
    return {'known_item': val, 'item_held': val, 'admitted': True, 'masked': False, 'error': 0}


def _v12_pair_encode_substituted_ledger(state, own, catalog, *, observer_sides, tables):
    """Counterexample: substitutes its own ledger built from catalog instead of reading state."""
    fake = {'removed': [catalog.binding == 'dec', False], 'current': [0 if catalog.binding == 'dec' else 1, 1]}
    proj = _v12_pair_project_opponent(fake, observer_sides)
    return {'known_item': proj['known_item'], 'item_held': int(not fake['removed'][0]),
            'admitted': True, 'masked': False, 'error': 0}


def _v12_route_internal_entry(base, catalog, vocabulary):
    charge = _upstream_charge(rules=catalog.rules)
    return {'copied_charges': base - charge, 'admitted': True, 'masked': False, 'error': 0}


_V12_STATIC_TABLES = {'law': True}


def _v12_build_catalog(compile_inputs, binding):
    word = 'apr' if binding.revision == rr.CHAMPION_REVISION else 'dec'
    return _V12Catalog(binding, binding_word=word, config=tuple(compile_inputs['cfg']))


def _v12_build_catalog_wrong_rev(compile_inputs, binding):
    return _V12Catalog(rr.described_rules(rr.CHAMPION_REVISION), binding_word='apr', config=tuple(compile_inputs['cfg']))


def _v12_build_catalog_wrong_cfg(compile_inputs, binding):
    cfg = ('v4', 1) if binding.revision == rr.CHAMPION_REVISION else ('v4', 2)
    word = 'apr' if binding.revision == rr.CHAMPION_REVISION else 'dec'
    return _V12Catalog(binding, binding_word=word, config=cfg)


def _v12_build_catalog_mixed_aliases(compile_inputs, binding):
    other = rr.described_rules(rr.CHAMPION_REVISION if binding.revision != rr.CHAMPION_REVISION else rr.SUCCESSOR_REVISION)
    word = 'apr' if binding.revision == rr.CHAMPION_REVISION else 'dec'
    return _V12Catalog(binding, binding_word=word, config=tuple(compile_inputs['cfg']), aliases=(binding, other))


def _v12_build_pair_fold(inputs, catalog):
    init = {
        'context': {'items': {'removed': [False, False], 'current': [1, 1], 'knocked': None}, 'other': 1},
        'binding': catalog.binding,
        'error': 0,
    }
    return {'initial_state': init, 'chunks': list(inputs['chunks'])}


def _v12_build_pair_encode(inputs, catalog):
    return {'kwargs': {
        'own': {'binding': inputs.get('override_own_binding', catalog.binding), 'hp': 100},
        'observer_sides': inputs['observer_sides'],
        'tables': _V12_STATIC_TABLES,
    }}


def _v12_build_pair_encode_with_state(inputs, catalog):
    kw = _v12_build_pair_encode(inputs, catalog)['kwargs']
    kw['state'] = {'context': {'items': {'removed': [True, False], 'current': [0, 1], 'knocked': None}, 'other': 1},
                   'binding': catalog.binding, 'error': 0}
    return {'kwargs': kw}


def _v12_build_pair_encode_fresh_static(inputs, catalog):
    kw = _v12_build_pair_encode(inputs, catalog)['kwargs']
    kw['tables'] = {'law': True}  # new object per revision -> fails static identity
    return {'kwargs': kw}


def _v12_build_internal_encode(inputs, catalog):
    return {'kwargs': {'base': inputs['base'], 'vocabulary': _V12_STATIC_TABLES}}


class WireFoldV12BindingAndRouteTests(_Isolated):
    """Section (a), F2 and Pair Linkage: closed binding kinds, signature binding, closed fold/encode pairs,
    pinned BINDING/STATIC/DYNAMIC roles and April->December decision swap."""

    def setUp(self):
        super().setUp()
        witness.register_view(SELF, 'same', _same_value)
        witness.register_view(SELF, 'leaf', _v12_decision_leaf)
        witness.register_builder(SELF, 'entry', _build_entry)
        witness.register_builder(SELF, 'cat', _v12_build_catalog)
        witness.register_builder(SELF, 'cat_wrev', _v12_build_catalog_wrong_rev)
        witness.register_builder(SELF, 'cat_wcfg', _v12_build_catalog_wrong_cfg)
        witness.register_builder(SELF, 'cat_mix', _v12_build_catalog_mixed_aliases)
        witness.register_builder(SELF, 'pfold', _v12_build_pair_fold)
        witness.register_builder(SELF, 'penc', _v12_build_pair_encode)
        witness.register_builder(SELF, 'penc_state', _v12_build_pair_encode_with_state)
        witness.register_builder(SELF, 'penc_fresh', _v12_build_pair_encode_fresh_static)
        witness.register_builder(SELF, 'ienc', _v12_build_internal_encode)

    def _direct(self, **kw):
        base = dict(callable=SELF_MODULE + '._fold_charge', upstream=SELF,
                    upstream_callable=SELF_MODULE + '._upstream_charge',
                    field='pressure_extra_pp', decision='charge', view='same',
                    kwargs={'view': {'caller_pp': 10, 'callee_pp': 10}},
                    expected={r: 10 - _upstream_charge(rr.described_rules(r)) for r in rr.DESCRIBED_REVISIONS})
        base.update(kw)
        witness.wire_fold_witness(SELF, **base)(lambda self: None)(self)

    def _pair_spec(self, consequence_key='known_item', **overrides):
        spec = {
            'mode': 'pair',
            'fold_callable': SELF_MODULE + '._v12_pair_fold_chunk',
            'encode_callable': SELF_MODULE + '._v12_pair_encode',
            'consumer_callable': SELF_MODULE + '._v12_pair_project_opponent',
            'state_slot': 'state',
            'consequence_key': consequence_key,
            'fold_roles': {'state': 'dynamic', 'chunk': 'dynamic', 'catalog': 'binding'},
            'encode_roles': {
                'state': 'dynamic', 'own': 'dynamic', 'catalog': 'binding',
                'observer_sides': 'dynamic', 'tables': 'static',
            },
            'decision_paths': (
                ('state', 'context', 'items', 'removed'),
                ('state', 'context', 'items', 'current'),
            ),
            'binding_paths': (('state', 'binding'), ('own', 'binding')),
            'optional_absent_paths': (('state', 'context', 'items', 'knocked'),),
        }
        spec.update(overrides)
        return spec

    def _pair_scenario(self, name='pair.json', **inputs_overrides):
        inputs = {'chunks': [{'arrive': False}, {'arrive': True}], 'observer_sides': 0}
        inputs.update(inputs_overrides)
        return self.write(name, {'field': 'knocked_off_item', 'compile_inputs': {'cfg': ['v4', 1]}, 'inputs': inputs})

    def _run_pair(self, spec=None, sha=None, scenario='pair.json', **kw):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        spec = self._pair_spec() if spec is None else spec
        sha = self._pair_scenario(scenario) if sha is None else sha
        key = spec['consequence_key']
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', {('knocked_off_item', SELF): spec}):
            base = dict(
                upstream=SELF, upstream_callable=SELF_MODULE + '._v12_item_strip_rule',
                field='knocked_off_item', view='same', route_mode=True,
                build_binding='cat', build_fold='pfold', build_encode='penc',
                scenario=scenario, sha256=sha,
                expected={rr.CHAMPION_REVISION: {key: 1}, rr.SUCCESSOR_REVISION: {key: 0}},
            )
            base.update(kw)
            witness.wire_fold_witness(SELF, **base)(lambda self: None)(self)

    # --- Section (a) binding kinds & direct mode ---

    def test_record_compiled_and_revision_bindings_work(self):
        self._direct(binding_kind='record')
        self._direct(binding_kind='compiled', upstream_callable=SELF_MODULE + '._v12_upstream_compiled',
                     rules_kwarg='compiled_rules')
        self._direct(binding_kind='revision', upstream_callable=SELF_MODULE + '._v12_upstream_revision',
                     rules_kwarg='simulator_revision')

    def test_closed_decision_field_path_and_decision_view_work(self):
        self._direct(callable=SELF_MODULE + '._v12_fold_nested_context',
                     decision=('context', 'items', 'removed'),
                     kwargs={'context': {'items': {'removed': 0, 'revealed': 'Leftovers'}}, 'base': 10})
        self._direct(callable=SELF_MODULE + '._v12_fold_from_complex',
                     upstream_callable=SELF_MODULE + '._v12_upstream_complex',
                     decision='decision', decision_view='leaf', kwargs={'base': 10})

    def test_non_raising_production_route_internal_and_pair_with_distinct_consequences_work(self):
        # Pair mode: distinct consequences ('known_item' vs 'item_held') certified independently.
        self._run_pair(self._pair_spec(consequence_key='known_item'))
        self._run_pair(self._pair_spec(consequence_key='item_held',
                                       consumer_callable=SELF_MODULE + '._v12_pair_encode'))
        # Internal-upstream route mode (like phase_d_transform.tracker_leaves).
        from unittest import mock
        from tests import replay_rule_enrolment as table
        spec = {
            'mode': 'internal',
            'fold_callable': SELF_MODULE + '._v12_route_internal_entry',
            'encode_callable': SELF_MODULE + '._v12_route_internal_entry',
            'consumer_callable': SELF_MODULE + '._v12_route_internal_entry',
            'state_slot': None, 'consequence_key': 'copied_charges',
            'fold_roles': {},
            'encode_roles': {'base': 'dynamic', 'catalog': 'binding', 'vocabulary': 'static'},
            'decision_paths': (), 'binding_paths': (), 'optional_absent_paths': (),
        }
        sha = self.write('internal.json', {'field': 'pressure_extra_pp', 'compile_inputs': {'cfg': ['v4', 1]},
                                           'inputs': {'base': 10}})
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', {('pressure_extra_pp', SELF): spec}):
            witness.wire_fold_witness(
                SELF, upstream=SELF, upstream_callable=SELF_MODULE + '._upstream_charge',
                field='pressure_extra_pp', view='same', route_mode=True,
                build_binding='cat', build_encode='ienc', scenario='internal.json', sha256=sha,
                expected={r: {'copied_charges': 10 - _upstream_charge(rr.described_rules(r))}
                          for r in rr.DESCRIBED_REVISIONS},
            )(lambda self: None)(self)

    def test_unknown_binding_kind_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'unknown binding_kind'):
            self._direct(binding_kind='host')

    def test_non_interned_record_and_str_subclass_revision_are_refused(self):
        self.assertFalse(witness._binding_matches(_SubStr(rr.CHAMPION_REVISION), rr.CHAMPION_REVISION, 'revision'))
        self.assertFalse(witness._binding_matches(object(), rr.described_rules(rr.CHAMPION_REVISION), 'record'))
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self.write('substr.json', {
            'field': 'pressure_extra_pp',
            'records': {r: {'provenance': dict(PROVENANCE, revision=r), 'inputs': {'revision': r, 'value': 10}}
                        for r in rr.DESCRIBED_REVISIONS},
        })
        with mock.patch.object(table, 'RAISING_WIRE_ROWS', (('pressure_extra_pp', SELF),)), \
                self.assertRaisesRegex(witness.WitnessError, 'revision binding on every call'):
            witness.wire_fold_witness(
                SELF, callable=SELF_MODULE + '._v12_e2e_substr_entry', upstream=SELF,
                upstream_callable=SELF_MODULE + '._v12_upstream_revision', field='pressure_extra_pp',
                decision=None, view='same', rules_kwarg='simulator_revision', binding_kind='revision',
                scenario='substr.json', sha256=sha, build='entry',
                expected={rr.CHAMPION_REVISION: 9,
                          rr.SUCCESSOR_REVISION: {'raises': 'builtins.ValueError', 'match': 'the source is ambiguous'}},
            )(lambda self: None)(self)

    def test_substituted_binding_keyword_or_positional_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'reserved'):
            self._direct(upstream_kwargs={'rules': 'substituted'})
        with self.assertRaisesRegex(witness.WitnessError, 'collides'):
            self._direct(upstream_callable=SELF_MODULE + '._v12_upstream_pos_or_kw',
                         upstream_args=(1, 'positional_collision'))

    def test_ignored_or_var_kwargs_binding_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'no explicit keyword parameter'):
            self._direct(upstream_callable=SELF_MODULE + '._v12_upstream_varkw')
        with self.assertRaisesRegex(witness.WitnessError, 'does not change'):
            self._direct(upstream_callable=SELF_MODULE + '._constant_upstream')

    def test_reversed_revisions_are_refused(self):
        rev_a, rev_b = rr.DESCRIBED_REVISIONS
        reversed_expected = {rev_a: 10 - _upstream_charge(rr.described_rules(rev_b)),
                             rev_b: 10 - _upstream_charge(rr.described_rules(rev_a))}
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            self._direct(expected=reversed_expected)

    def test_identical_substantive_upstream_decisions_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not change'):
            self._direct(callable=SELF_MODULE + '._v12_fold_from_complex',
                         upstream_callable=SELF_MODULE + '._v12_upstream_same_leaf',
                         decision='decision', decision_view='leaf', kwargs={'base': 10})

    def test_independently_recomputed_downstream_result_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            self._direct(callable=SELF_MODULE + '._independent_charge')

    # --- F2 role, catalog & static negatives ---

    def test_missing_or_overlapping_route_roles_are_refused(self):
        missing = self._pair_spec(encode_roles={'state': 'dynamic', 'own': 'dynamic', 'catalog': 'binding'})
        with self.assertRaisesRegex(witness.WitnessError, 'cover every parameter'):
            self._run_pair(missing)
        overlapping = self._pair_spec(binding_paths=(('state', 'context', 'items'), ('own', 'binding')))
        with self.assertRaisesRegex(witness.WitnessError, 'overlapping paths'):
            self._run_pair(overlapping)
        wildcard = self._pair_spec(decision_paths=(('state', '*'),))
        with self.assertRaisesRegex(witness.WitnessError, 'malformed or wildcard path'):
            self._run_pair(wildcard)

    def test_dynamic_as_static_reclassification_is_refused(self):
        reclassified = self._pair_spec(encode_roles={
            'state': 'static', 'own': 'dynamic', 'catalog': 'binding',
            'observer_sides': 'dynamic', 'tables': 'static',
        })
        with self.assertRaisesRegex(witness.WitnessError, 'must name a dynamic parameter'):
            self._run_pair(reclassified)
        with self.assertRaisesRegex(witness.WitnessError, 'not the same object across revisions'):
            self._run_pair(build_encode='penc_fresh')

    def test_reused_mutable_static_changed_in_place_is_refused(self):
        saved = dict(_V12_STATIC_TABLES)
        try:
            with self.assertRaisesRegex(witness.WitnessError, 'mutated in place'):
                self._run_pair(self._pair_spec(encode_callable=SELF_MODULE + '._v12_pair_encode_mutates_static'))
        finally:
            _V12_STATIC_TABLES.clear()
            _V12_STATIC_TABLES.update(saved)

    def test_substituted_catalog_wrong_revision_or_config_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'mixed or wrong-revision rule alias'):
            self._run_pair(build_binding='cat_wrev')
        with self.assertRaisesRegex(witness.WitnessError, 'same compilation configuration'):
            self._run_pair(build_binding='cat_wcfg')

    def test_mixed_catalog_aliases_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'mixed or wrong-revision rule alias'):
            self._run_pair(build_binding='cat_mix')

    def test_incorrect_namespace_words_are_refused(self):
        sha = self._pair_scenario('badns.json', override_own_binding='wrong_word')
        with self.assertRaisesRegex(witness.WitnessError, 'namespace binding'):
            self._run_pair(sha=sha, scenario='badns.json')

    def test_altered_nondecision_input_or_unrelated_slot_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'unrelated dynamic input or slot changed'):
            self._run_pair(self._pair_spec(fold_callable=SELF_MODULE + '._v12_pair_fold_unrelated_slot'))

    def test_decision_differing_solely_through_optional_knocked_is_refused(self):
        # Even if the encoder branches on optional knocked so outputs appear to match expected, the substantive
        # decision leaves (removed, current) are identical and the helper refuses it.
        with self.assertRaisesRegex(witness.WitnessError, 'substantive decision leaves do not differ'):
            self._run_pair(self._pair_spec(fold_callable=SELF_MODULE + '._v12_pair_fold_only_knocked',
                                           encode_callable=SELF_MODULE + '._v12_pair_encode_reads_knocked'))

    # --- F2 Pair-linkage negatives ---

    def test_disconnected_producer_and_consumer_calls_are_refused(self):
        _v12_item_strip_rule(rules=rr.described_rules(rr.CHAMPION_REVISION))
        with self.assertRaisesRegex(witness.WitnessError, 'did not execute'):
            self._run_pair(self._pair_spec(fold_callable=SELF_MODULE + '._v12_pair_fold_no_upstream'))

    def test_ignored_fold_result_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'reserved for the fold'):
            self._run_pair(build_encode='penc_state')

    def test_earlier_chunk_state_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected'):
            self._run_pair(self._pair_spec(fold_callable=SELF_MODULE + '._v12_pair_fold_ignore_last_chunk'))

    def test_substituted_equal_looking_ledger_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'decision swap gives'):
            self._run_pair(self._pair_spec(encode_callable=SELF_MODULE + '._v12_pair_encode_substituted_ledger'))

    def test_wrong_internal_consumer_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'did not execute consumer'):
            self._run_pair(self._pair_spec(encode_callable=SELF_MODULE + '._v12_pair_encode_wrong_consumer'))

    def test_unchanged_result_after_decision_swap_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'decision swap gives'):
            self._run_pair(self._pair_spec(encode_callable=SELF_MODULE + '._v12_pair_encode_ignores_decision'))

    def test_invalid_swapped_invocation_returning_masked_zeros_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'output is not admitted'):
            self._run_pair(self._pair_spec(encode_callable=SELF_MODULE + '._v12_pair_encode_masked_on_swap'))

    def test_unlisted_row_or_refusal_in_route_mode_is_refused(self):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self._pair_scenario('unlisted_r.json')
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', {}), \
                self.assertRaisesRegex(witness.WitnessError, 'WIRE_ROUTE_ROWS'):
            witness.wire_fold_witness(
                SELF, upstream=SELF, upstream_callable=SELF_MODULE + '._v12_item_strip_rule',
                field='knocked_off_item', view='same', route_mode=True,
                build_binding='cat', build_fold='pfold', build_encode='penc',
                scenario='unlisted_r.json', sha256=sha,
                expected={rr.CHAMPION_REVISION: {'known_item': 1}, rr.SUCCESSOR_REVISION: {'known_item': 0}},
            )(lambda self: None)(self)
        with self.assertRaisesRegex(witness.WitnessError, 'non-raising'):
            self._run_pair(expected={rr.CHAMPION_REVISION: {'known_item': 1},
                                     rr.SUCCESSOR_REVISION: {'raises': 'builtins.ValueError', 'match': 'no'}})

    def test_fold_returning_nonzero_error_is_refused(self):
        # F3: pinned error-returning fold unpacks (state, error) across chunks and refuses any nonzero error.
        spec = self._pair_spec(fold_callable=SELF_MODULE + '._v12_pair_fold_chunk_with_error', fold_returns_error=True)
        self._run_pair(spec)
        sha_err0 = self._pair_scenario('ferr0.json', chunks=[{'arrive': False, 'fold_err': 1}, {'arrive': True}])
        with self.assertRaisesRegex(witness.WitnessError, 'returned nonzero fold error'):
            self._run_pair(spec, sha=sha_err0, scenario='ferr0.json')
        sha_err1 = self._pair_scenario('ferr1.json', chunks=[{'arrive': False}, {'arrive': True, 'fold_err': 2}])
        with self.assertRaisesRegex(witness.WitnessError, 'returned nonzero fold error'):
            self._run_pair(spec, sha=sha_err1, scenario='ferr1.json')
        bad_shape = self._pair_spec(fold_callable=SELF_MODULE + '._v12_pair_fold_not_a_tuple', fold_returns_error=True)
        with self.assertRaisesRegex(witness.WitnessError, r'must return \(state, error\)'):
            self._run_pair(bad_shape)

    def test_batched_namespace_binding_requires_every_row_exact(self):
        # F4: batched (B, W) namespace binding matches 1-D (W,) catalog row iff B >= 1 and EVERY row equals it.
        import numpy as np
        cat_row = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.uint32)
        good_batch = np.stack([cat_row, cat_row], axis=0)
        self.assertTrue(witness._namespace_binding_matches(good_batch, cat_row, 'binding'))
        bad_row = good_batch.copy()
        bad_row[1, 3] = 99
        self.assertFalse(witness._namespace_binding_matches(bad_row, cat_row, 'binding'))
        wrong_width = np.zeros((2, 7), dtype=np.uint32)
        self.assertFalse(witness._namespace_binding_matches(wrong_width, cat_row, 'binding'))
        empty_batch = np.zeros((0, 8), dtype=np.uint32)
        self.assertFalse(witness._namespace_binding_matches(empty_batch, cat_row, 'binding'))


# ---- Section (b) / F1: Engine-global fixtures & tests (install -> Context -> Trackers -> readout -> encode) ----

class _V12Context:
    """Plain __slots__ class mirroring engine_device_public_hooks.Context (never an admitted evidence type)."""
    __slots__ = ('trackers', 'belief_tables')

    def __init__(self, trackers, belief_tables=None):
        self.trackers = trackers
        self.belief_tables = belief_tables


class _V12Trackers(NamedTuple):
    present: object
    item_removed: object
    shown_item: object
    error: object = 0
    optional_extra: object = None


class _V12PublicView(NamedTuple):
    present: object
    item_removed: object
    shown_item: object


def _v12_eg_install(c, state, side, use, *, initial=False):
    import numpy as np
    t = c.trackers
    rem = np.array(t.item_removed, copy=True)
    if not initial and bool(use) and state.get('do_strip', True):
        rem[0, side, state['slot']] = True
    return _V12Context(t._replace(item_removed=rem), c.belief_tables)


def _v12_eg_zero_arg():
    return _V12Context(_V12Trackers(None, None, None))


def _v12_eg_readout(trackers, observer_sides):
    foe = 1 - int(observer_sides[0])
    return _V12PublicView(
        present=trackers.present[0, foe],
        item_removed=trackers.item_removed[0, foe],
        shown_item=trackers.shown_item[0, foe],
    )


def _v12_eg_stale_readout(trackers, observer_sides):
    import numpy as np
    return _V12PublicView(present=np.array([True, True]), item_removed=np.array([True, False]),
                          shown_item=np.array([7, 9]))


def _v12_eg_swapped_readout(trackers, observer_sides):
    foe = 1 - int(observer_sides[0])
    return _V12PublicView(present=trackers.present[0, foe], item_removed=~trackers.item_removed[0, foe],
                          shown_item=trackers.shown_item[0, foe])


def _v12_eg_encode(state, public, tables, *, observer_sides):
    slot = state['slot']
    present = bool(public.present[slot])
    removed = bool(public.item_removed[slot])
    if not tables.get('law_enabled', True):
        held = 1
    elif state.get('masked_zero'):
        return {'item_removed': removed, 'item_held': 0, 'revealed_item': int(public.shown_item[slot]),
                'admitted': False, 'masked': True, 'error': 0}
    elif state.get('error_flag'):
        return {'item_removed': removed, 'item_held': 0, 'revealed_item': int(public.shown_item[slot]),
                'admitted': True, 'masked': False, 'error': 1}
    else:
        held = int(present and not removed)
    return {'item_removed': removed, 'item_held': held, 'revealed_item': int(public.shown_item[slot]),
            'admitted': True, 'masked': False, 'error': 0}


def _v12_eg_constant_encode(state, public, tables, *, observer_sides):
    slot = state['slot']
    return {'item_removed': False, 'item_held': 1, 'revealed_item': int(public.shown_item[slot]),
            'admitted': True, 'masked': False, 'error': 0}


_V12_EG_TABLES = {'law_enabled': True}
_V12_EG_DISABLED_TABLES = {'law_enabled': False}
_V12_EG_STATEFUL_COUNTER = [0]


def _v12_eg_build_up(inputs):
    import numpy as np
    present = np.array(inputs['present'], dtype=bool)
    removed = np.array(inputs['pre_removed'], dtype=bool)
    shown = np.array(inputs['shown_item'], dtype=np.int32)
    ctx = _V12Context(_V12Trackers(present=present, item_removed=removed, shown_item=shown, error=inputs.get('error', 0)),
                      belief_tables={'non_grammar': object()})
    return {'args': [ctx, {'slot': inputs['slot'], 'do_strip': inputs.get('do_strip', True)},
                     inputs['side'], inputs.get('use', True)],
            'kwargs': {'initial': inputs.get('initial', False)}}


def _v12_eg_build_readout(inputs):
    import numpy as np
    return {'kwargs': {'observer_sides': np.array([inputs['observer']], dtype=np.int32)}}


def _v12_eg_build_site(inputs):
    import numpy as np
    tbl = _V12_EG_DISABLED_TABLES if inputs.get('disabled_writer') else _V12_EG_TABLES
    return {'kwargs': {
        'state': {'slot': inputs['slot'], 'masked_zero': inputs.get('masked_zero', False),
                  'error_flag': inputs.get('error_flag', False)},
        'tables': tbl,
        'observer_sides': np.array([inputs['observer']], dtype=np.int32),
    }}


def _v12_eg_build_site_with_public(inputs):
    import numpy as np
    kw = _v12_eg_build_site(inputs)['kwargs']
    kw['public'] = _V12PublicView(np.array([True, True]), np.array([True, False]), np.array([7, 9]))
    return {'kwargs': kw}


def _v12_eg_build_site_stateful(inputs):
    """Counterexample: changes an unrelated site input between December and control calls."""
    kw = _v12_eg_build_site(inputs)['kwargs']
    _V12_EG_STATEFUL_COUNTER[0] += 1
    kw['state'] = dict(kw['state'], unrelated_tag=_V12_EG_STATEFUL_COUNTER[0])
    return {'kwargs': kw}


class EngineGlobalHelperTests(_Isolated):
    """Section (b) & F1: pinned install -> Context -> Trackers -> readout -> PublicView -> encode + single-coord control."""

    def setUp(self):
        super().setUp()
        witness.register_builder(SELF, 'eg_up', _v12_eg_build_up)
        witness.register_builder(SELF, 'eg_ro', _v12_eg_build_readout)
        witness.register_builder(SELF, 'eg_site', _v12_eg_build_site)
        witness.register_builder(SELF, 'eg_site_pub', _v12_eg_build_site_with_public)
        witness.register_builder(SELF, 'eg_site_mut', _v12_eg_build_site_stateful)
        witness.register_view(SELF, 'same', _same_value)

    def _spec(self, **overrides):
        spec = {
            'upstream': SELF,
            'upstream_callable': SELF_MODULE + '._v12_eg_install',
            'readout_callable': SELF_MODULE + '._v12_eg_readout',
            'encode_callable': SELF_MODULE + '._v12_eg_encode',
            'trackers_attr': 'trackers',
            'possession_path': ('item_removed',),
            'present_path': ('present',),
            'revealed_item_path': ('shown_item',),
            'carry_slot': 'public',
            'static_site_params': ('tables',),
        }
        spec.update(overrides)
        return spec

    def _scenario(self, name='eg.json', inputs_overrides=None, **overrides):
        inputs = {
            'present': [[[True, True], [True, True]]],
            'pre_removed': [[[False, False], [False, False]]],
            'shown_item': [[[5, 6], [7, 9]]],
            'side': 1, 'slot': 0, 'observer': 0,
        }
        if inputs_overrides:
            inputs.update(inputs_overrides)
        data = {
            'field': 'knocked_off_item', 'actor': 'p2', 'member': 'Snorlax', 'decision_boundary': 'turn-4-switch',
            'inputs': inputs,
            'records': {
                rr.CHAMPION_REVISION: {
                    'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                    'possession': {'present': True, 'item_removed': False, 'item_held': 1, 'revealed_item': 7},
                    'metadata': {'turn': 4},
                },
                rr.SUCCESSOR_REVISION: {
                    'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                    'possession': {'present': True, 'item_removed': True, 'item_held': 0, 'revealed_item': 7},
                    'metadata': {'turn': 4},
                },
            },
        }
        data.update(overrides)
        return self.write(name, data)

    def _run(self, spec=None, sha=None, scenario='eg.json', engine_rev=None, **kw):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        spec = self._spec() if spec is None else spec
        sha = self._scenario(scenario) if sha is None else sha
        engine_rev = rr.SUCCESSOR_REVISION if engine_rev is None else engine_rev
        with mock.patch.object(table, 'ENGINE_GLOBAL_ROWS', {('knocked_off_item', SELF): spec}), \
                mock.patch.object(rr, 'ENGINE_REVISION', engine_rev):
            base = dict(
                field='knocked_off_item', scenario=scenario, sha256=sha,
                build_upstream='eg_up', build_readout_inputs='eg_ro', build_site_inputs='eg_site',
                member_slot=(0, 1, 0), view='same',
                december_expected={'item_removed': True, 'item_held': 0, 'revealed_item': 7,
                                   'admitted': True, 'masked': False, 'error': 0},
                control_expected={'item_removed': False, 'item_held': 1, 'revealed_item': 7,
                                  'admitted': True, 'masked': False, 'error': 0},
            )
            base.update(kw)
            witness.engine_global_fold_witness(SELF, **base)(lambda self: None)(self)

    def test_december_install_through_readout_encode_and_derived_control_pass(self):
        self._run()

    def test_recordings_differing_only_in_metadata_are_refused(self):
        same_pos = {'present': True, 'item_removed': True, 'item_held': 0, 'revealed_item': 7}
        sha = self._scenario('meta.json', records={
            rr.CHAMPION_REVISION: {'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                                   'possession': same_pos, 'metadata': {'label': 'april'}},
            rr.SUCCESSOR_REVISION: {'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                                    'possession': same_pos, 'metadata': {'label': 'dec'}},
        })
        with self.assertRaisesRegex(witness.WitnessError, 'possession consequence'):
            self._run(sha=sha, scenario='meta.json')

    def test_wrong_slot_and_wrong_observer_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'no strip observed'):
            self._run(member_slot=(0, 1, 1))
        with self.assertRaisesRegex(witness.WitnessError, 'out of range'):
            self._run(member_slot=(0, 1, 5))
        sha = self._scenario('wrongobs.json', inputs_overrides={'observer': 1})
        with self.assertRaisesRegex(witness.WitnessError, 'does not oppose'):
            self._run(sha=sha, scenario='wrongobs.json')

    def test_absent_member_is_refused(self):
        sha = self._scenario('absent.json', inputs_overrides={'present': [[[True, True], [False, True]]]})
        with self.assertRaisesRegex(witness.WitnessError, 'absent before install'):
            self._run(sha=sha, scenario='absent.json')

    def test_pre_stripped_input_is_refused(self):
        sha = self._scenario('prestrip.json', inputs_overrides={'pre_removed': [[[False, False], [True, False]]]})
        with self.assertRaisesRegex(witness.WitnessError, 'pre-stripped before install'):
            self._run(sha=sha, scenario='prestrip.json')

    def test_no_observed_strip_is_refused(self):
        sha = self._scenario('nostrip.json', inputs_overrides={'do_strip': False})
        with self.assertRaisesRegex(witness.WitnessError, 'no strip observed'):
            self._run(sha=sha, scenario='nostrip.json')

    def test_second_coordinate_or_other_tracker_leaf_changed_is_refused(self):
        import numpy as np
        obs = _V12Trackers(np.array([[[True, True], [True, True]]]), np.array([[[False, False], [True, False]]]),
                           np.array([[[5, 6], [7, 9]]]))
        second_coord = obs._replace(item_removed=np.array([[[False, False], [False, True]]]))
        with self.assertRaisesRegex(witness.WitnessError, 'alters leaves outside'):
            witness._verify_derived_carry(obs, second_coord, ('item_removed',), (0, 1, 0), SELF)
        other_leaf = obs._replace(item_removed=np.array([[[False, False], [False, False]]]),
                                  shown_item=np.array([[[5, 6], [8, 9]]]))
        with self.assertRaisesRegex(witness.WitnessError, 'alters leaves outside'):
            witness._verify_derived_carry(obs, other_leaf, ('item_removed',), (0, 1, 0), SELF)
        one_sided_none = obs._replace(item_removed=np.array([[[False, False], [False, False]]]), optional_extra=1)
        with self.assertRaisesRegex(witness.WitnessError, 'alters leaves outside'):
            witness._verify_derived_carry(obs, one_sided_none, ('item_removed',), (0, 1, 0), SELF)

    def test_fabricated_replacement_carry_is_refused(self):
        import numpy as np
        obs = _V12Trackers(np.array([[[True, True], [True, True]]]), np.array([[[False, False], [True, False]]]),
                           np.array([[[5, 6], [7, 9]]]))
        fab = _V12Trackers(np.array([[[True, False], [True, True]]]), np.array([[[False, False], [False, False]]]),
                           np.array([[[1, 2], [7, 9]]]))
        with self.assertRaisesRegex(witness.WitnessError, 'alters leaves outside'):
            witness._verify_derived_carry(obs, fab, ('item_removed',), (0, 1, 0), SELF)

    def test_unrelated_carry_changes_are_refused(self):
        # End-to-end through @engine_global_fold_witness (stateful site builder alters unrelated input between calls).
        _V12_EG_STATEFUL_COUNTER[0] = 0
        with self.assertRaisesRegex(witness.WitnessError, 'unrelated site or readout input changed'):
            self._run(build_site_inputs='eg_site_mut')

    def test_stale_or_swapped_readout_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'reserved for the production readout'):
            self._run(build_site_inputs='eg_site_pub')
        with self.assertRaisesRegex(witness.WitnessError, 'on control the site gives'):
            self._run(self._spec(readout_callable=SELF_MODULE + '._v12_eg_stale_readout'))
        with self.assertRaisesRegex(witness.WitnessError, 'on december the site gives'):
            self._run(self._spec(readout_callable=SELF_MODULE + '._v12_eg_swapped_readout'))

    def test_disabled_writer_and_constant_held_column_are_refused(self):
        sha = self._scenario('disabled.json', inputs_overrides={'disabled_writer': True})
        with self.assertRaisesRegex(witness.WitnessError, 'on december the site gives'):
            self._run(sha=sha, scenario='disabled.json')
        with self.assertRaisesRegex(witness.WitnessError, 'on december the site gives'):
            self._run(self._spec(encode_callable=SELF_MODULE + '._v12_eg_constant_encode'))

    def test_masked_or_error_output_mistaken_for_zero_is_refused(self):
        sha_m = self._scenario('masked.json', inputs_overrides={'masked_zero': True})
        with self.assertRaisesRegex(witness.WitnessError, 'output is not admitted'):
            self._run(sha=sha_m, scenario='masked.json')
        sha_e = self._scenario('errflag.json', inputs_overrides={'error_flag': True})
        with self.assertRaisesRegex(witness.WitnessError, 'nonzero error flag'):
            self._run(sha=sha_e, scenario='errflag.json')

    def test_claiming_april_execution_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'successor engine, never April'):
            self._run(engine_rev=rr.CHAMPION_REVISION)
        sha = self._scenario('april.json', april_engine_executed=True)
        with self.assertRaisesRegex(witness.WitnessError, 'never claim April'):
            self._run(sha=sha, scenario='april.json')

    def test_zero_argument_upstream_predicate_and_unlisted_row_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'zero-argument predicate'):
            self._run(self._spec(upstream_callable=SELF_MODULE + '._v12_eg_zero_arg'))
        from unittest import mock
        from tests import replay_rule_enrolment as table
        sha = self._scenario('unlisted.json')
        with mock.patch.object(table, 'ENGINE_GLOBAL_ROWS', {}), \
                mock.patch.object(rr, 'ENGINE_REVISION', rr.SUCCESSOR_REVISION), \
                self.assertRaisesRegex(witness.WitnessError, 'ENGINE_GLOBAL_ROWS'):
            witness.engine_global_fold_witness(
                SELF, field='knocked_off_item', scenario='unlisted.json', sha256=sha,
                build_upstream='eg_up', build_readout_inputs='eg_ro', build_site_inputs='eg_site',
                member_slot=(0, 1, 0), view='same',
                december_expected={'item_removed': True, 'item_held': 0, 'revealed_item': 7},
                control_expected={'item_removed': False, 'item_held': 1, 'revealed_item': 7},
            )(lambda self: None)(self)

    def test_bool_leaf_accepts_0d_jax_bool_and_refuses_other_dtype_or_shape(self):
        # F5: pinned presence/possession paths accept only exact dtype=bool, shape=(), without widening same().
        import jax.numpy as jnp
        import numpy as np
        self.assertIs(witness._bool_leaf(True, 'leaf'), True)
        self.assertIs(witness._bool_leaf(np.bool_(False), 'leaf'), False)
        self.assertIs(witness._bool_leaf(np.asarray(True, dtype=bool), 'leaf'), True)
        self.assertIs(witness._bool_leaf(jnp.asarray(True, dtype=bool), 'leaf'), True)
        self.assertFalse(witness.same(jnp.asarray(True, dtype=bool), True))  # evidence grammar untouched
        for bad in (0, 1, 1.0):
            with self.subTest(bad=bad), self.assertRaisesRegex(witness.WitnessError, 'expected a bool or 0-d bool array leaf'):
                witness._bool_leaf(bad, 'leaf')
        for bad_arr in (np.asarray(1, dtype=np.int32), jnp.asarray(1, dtype=jnp.int32),
                        np.asarray([True], dtype=bool), jnp.asarray([True], dtype=bool),
                        np.asarray(1.0, dtype=np.float32), jnp.asarray(1.0, dtype=jnp.float32)):
            with self.subTest(shape=bad_arr.shape, dtype=str(bad_arr.dtype)), \
                    self.assertRaisesRegex(witness.WitnessError, r'shape=\(\) and dtype=bool'):
                witness._bool_leaf(bad_arr, 'leaf')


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
                'public_chronology': ['|move|Rest'], 'hidden': {},
                'inputs': {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0},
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
                'public_chronology': ['|move|Rest', '|cant|slp', '|cant|slp'],
                'hidden': {'time': 3, 'skippedTime': 0}, 'inputs': inp,
            },
        })
        with self.assertRaisesRegex(witness.WitnessError, 'same public chronology'):
            self._run(sha=sha, scenario='diffpub.json')

    def test_unchanged_control_is_refused(self):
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


def _v12_restore(payload, event_type='materialized'):
    return {'restored': payload, 'event_type': event_type, 'metadata': {'turn': 4}}


def _v12_gen_ref_set(seed, species, mode='ok'):
    if mode == 'sampling_mislabeled':
        return _v12_restore({'type': 'materialize', 'seed': seed, 'species': species}, 'reference_set_generated')
    if mode == 'sampling_ref_flag':
        return _v12_restore({'type': 'reference_generate_set', 'seed': seed, 'species': species,
                             'referenceRestSleep': True}, 'reference_set_generated')
    if mode == 'sampling_joint_flag':
        return _v12_restore({'type': 'reference_generate_set', 'seed': seed, 'species': species,
                             'referenceJointSleep': []}, 'reference_set_generated')
    return _v12_restore({'type': 'reference_generate_set', 'seed': seed, 'species': species}, 'reference_set_generated')


def _v12_gen_scen_team(seed, mode='ok'):
    if mode == 'sampling_scenario_mat':
        return _v12_restore({'type': 'scenario_materialize', 'seed': seed}, 'scenario_team_generated')
    return _v12_restore({'type': 'scenario_generate_team', 'seed': seed}, 'scenario_team_generated')


def _v12_sampler_draw(mode='ok'):
    _v12_gen_ref_set(7, 'Snorlax', mode=mode)
    _v12_gen_scen_team(11, mode=mode)


def _v12_materialize(*, server_revision, source_revision, reference_rest_sleep=False, reference_joint_sleep=None,
                     mode='ok'):
    if mode == 'restore_before_guard':
        _v12_restore({'type': 'materialize', 'referenceRestSleep': reference_rest_sleep,
                      'referenceJointSleep': reference_joint_sleep}, 'materialized')
    if mode == 'wrong_guard_rev':
        _v12_guard(rr.CHAMPION_REVISION, rr.CHAMPION_REVISION)
    else:
        _v12_guard(server_revision, source_revision)
    if mode == 'reset_only_after_guard':
        _v12_restore({'type': 'start', 'seed': 1}, 'started')
        return {'restored': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2}}
    if mode == 'rogue_restore_then_success':
        _v12_restore({'type': 'restore', 'battleId': 'b1'}, 'restored')
    if mode == 'non_null_empty_joint':
        _v12_restore({'type': 'materialize', 'referenceRestSleep': True, 'referenceJointSleep': []}, 'materialized')
        return {'restored': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2}}
    if mode == 'rogue_mat_payload_then_legit':
        _v12_restore({'type': 'materialize', 'referenceRestSleep': True, 'referenceJointSleep': []}, 'materialized')
        _v12_restore({'type': 'materialize', 'referenceRestSleep': reference_rest_sleep,
                      'referenceJointSleep': reference_joint_sleep}, 'materialized')
        return {'restored': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2}}
    if mode == 'rogue_mat_payload_wrong_event_then_legit':
        _v12_restore({'type': 'materialize', 'referenceRestSleep': True, 'referenceJointSleep': []},
                     'reference_set_generated')
        _v12_restore({'type': 'materialize', 'referenceRestSleep': reference_rest_sleep,
                      'referenceJointSleep': reference_joint_sleep}, 'materialized')
        return {'restored': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2}}
    if mode == 'rogue_non_mat_with_ref_flags_then_legit':
        _v12_restore({'type': 'start', 'seed': 1, 'referenceJointSleep': []}, 'started')
        _v12_restore({'type': 'materialize', 'referenceRestSleep': reference_rest_sleep,
                      'referenceJointSleep': reference_joint_sleep}, 'materialized')
        return {'restored': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2}}
    if mode == 'return_none':
        _v12_restore({'type': 'materialize', 'referenceRestSleep': reference_rest_sleep,
                      'referenceJointSleep': reference_joint_sleep}, 'materialized')
        return None
    if mode == 'empty_with_metadata':
        _v12_restore({'type': 'materialize', 'referenceRestSleep': reference_rest_sleep,
                      'referenceJointSleep': reference_joint_sleep}, 'materialized')
        return {'restored': None, 'metadata': {'turn': 4}}
    _v12_restore({'type': 'materialize', 'referenceRestSleep': reference_rest_sleep,
                  'referenceJointSleep': reference_joint_sleep}, 'materialized')
    result = {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2} if reference_rest_sleep else {
        'kind': 'joint', 'assignments': reference_joint_sleep}
    return {'restored': result, 'metadata': {'turn': 4}}


def _v12_factory(opt_in, server_revision, source_revision, *, hypotheses=('Snorlax',), mode='ok'):
    if mode == 'bare_guard':
        _v12_guard(server_revision, source_revision)
        return {'restored': {'kind': 'bare'}}
    if mode == 'sampling_outside_draw':
        _v12_gen_ref_set(7, 'Snorlax', mode='ok')
    elif mode == 'rogue_pre_mat_restore_then_success':
        _v12_restore({'type': 'restore_search', 'battleId': 'b1'}, 'search_restored')
    else:
        _v12_sampler_draw(mode=mode)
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
        if mode == 'rogue_mat_call_then_legit':
            _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                             reference_rest_sleep=True, reference_joint_sleep=[], mode='ok')
            return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                                    reference_rest_sleep=True, reference_joint_sleep=None, mode='ok')
        if mode == 'second_mat_restores_before_its_guard':
            _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                             reference_rest_sleep=True, reference_joint_sleep=None, mode='ok')
            return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                                    reference_rest_sleep=True, reference_joint_sleep=None, mode='restore_before_guard')
        return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                                reference_rest_sleep=True, reference_joint_sleep=None, mode=mode)
    if mode == 'rejected_only_sampler':
        _v12_joint_proposal(hypotheses, accept=False, run_site=True)
        assignments, _ = _v12_joint_proposal(hypotheses, accept=True, run_site=False)
    elif mode == 'rogue_unvalidated_proposal_then_legit':
        _v12_joint_proposal(hypotheses, accept=True, run_site=False)
        assignments, _ = _v12_joint_proposal(hypotheses, accept=True, run_site=True)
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


def _v12_guarded_project_restored(output):
    return None if output is None else output['restored']


def _v12_guarded_raising_view(output):
    raise ValueError('reference sleep server revision mismatch')


class AprilGuardedHelperTests(_Isolated):
    """Section (c2): April-only guarded reconstruction (two routes, four revision combinations, provenance)."""

    def setUp(self):
        super().setUp()
        witness.register_builder(SELF, 'ag', _v12_guarded_build)
        witness.register_view(SELF, 'restored', _v12_guarded_project_restored)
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
                sampler_callable=SELF_MODULE + '._v12_sampler_draw',
                sampling_generator_callables=(SELF_MODULE + '._v12_gen_ref_set',
                                              SELF_MODULE + '._v12_gen_scen_team'),
                opt_ins=witness.APRIL_GUARDED_OPT_INS,
                scenario=scenario, sha256=sha, build='ag', view='restored',
                april_expected={
                    'reference_rest_sleep': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2},
                    'reference_joint_sleep': {'kind': 'joint', 'assignments': [
                        {'sleeper': 'Snorlax', 'time': 2, 'skippedTime': 1}]},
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
        with self.assertRaisesRegex(witness.WitnessError, 'executing on a nonempty episode'):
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
        with self.assertRaisesRegex(witness.WitnessError, "view 'bad_view' raised"):
            self._run(view='bad_view')

    def test_correct_rejection_after_restoration_is_refused(self):
        # Drive ALL EIGHT (opt, combo) pairs individually as subTests so no pair is skipped by an early raise.
        for opt in witness.APRIL_GUARDED_OPT_INS:
            for combo, _, _ in witness.APRIL_GUARDED_COMBINATIONS:
                with self.subTest(opt=opt, combo=combo):
                    name = f'after_{opt}_{combo}.json'
                    sha = self._scenario(name, combo_modes={(opt, combo): 'restore_before_guard'})
                    if combo == 'april_april':
                        pat = rf'{opt}/{combo} executed restoration before .* completed or outside materialization'
                    else:
                        pat = rf'{opt}/{combo} executed restoration despite refusal'
                    with self.assertRaisesRegex(witness.WitnessError, pat):
                        self._run(sha=sha, scenario=name)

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

    def test_populated_metadata_does_not_rescue_empty_april_consequence(self):
        sha = self._scenario('meta_empty.json',
                             combo_modes={('reference_rest_sleep', 'april_april'): 'empty_with_metadata'})
        with self.assertRaisesRegex(witness.WitnessError, 'empty evidence'):
            self._run(sha=sha, scenario='meta_empty.json')

    def test_f12b_sampling_mislabeled_or_carrying_reference_flags_is_refused(self):
        # Genuine pre-materialization PaperHiddenTeamSampler.draw through the two exact production generators
        # passes (covered by test_both_opt_ins_and_all_four_revision_combinations_pass); mislabeled payloads,
        # reference flags, scenario_materialize, or generator calls outside sampler.draw are all refused.
        for tag, mode, pat in (
            ('mislab', 'sampling_mislabeled', 'executed restoration before .* or outside materialization'),
            ('rflag', 'sampling_ref_flag', 'executed restoration before .* or outside materialization'),
            ('jflag', 'sampling_joint_flag', 'executed restoration before .* or outside materialization'),
            ('smat', 'sampling_scenario_mat', 'executed restoration before .* or outside materialization'),
            ('outdraw', 'sampling_outside_draw', 'executed restoration before .* or outside materialization'),
        ):
            sha = self._scenario(f'f12b_{tag}.json', mode=mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(witness.WitnessError, pat):
                self._run(sha=sha, scenario=f'f12b_{tag}.json')
        sha_ref = self._scenario('f12b_ref_mislab.json',
                                 combo_modes={('reference_rest_sleep', 'server_mismatch'): 'sampling_ref_flag'})
        with self.assertRaisesRegex(witness.WitnessError, 'executed restoration despite refusal'):
            self._run(sha=sha_ref, scenario='f12b_ref_mislab.json')

    def test_f12b_pre_guard_or_rogue_restoration_before_legitimate_success_is_refused(self):
        # Drive ALL EIGHT (opt, combo) pairs for pre-guard restoration as individual subTests, each asserting its own
        # (opt, combo) refusal, plus rogue restore / outside-mat restore_search / reset-only across both opt-ins and
        # non-null empty joint list [] on reference_rest_sleep.
        for opt in witness.APRIL_GUARDED_OPT_INS:
            for combo, _, _ in witness.APRIL_GUARDED_COMBINATIONS:
                with self.subTest(case='pre_guard', opt=opt, combo=combo):
                    name = f'f12b_pre_{opt}_{combo}.json'
                    sha_pre = self._scenario(name, combo_modes={(opt, combo): 'restore_before_guard'})
                    if combo == 'april_april':
                        pat = rf'{opt}/{combo} executed restoration before .* completed or outside materialization'
                    else:
                        pat = rf'{opt}/{combo} executed restoration despite refusal'
                    with self.assertRaisesRegex(witness.WitnessError, pat):
                        self._run(sha=sha_pre, scenario=name)
            with self.subTest(case='rogue_restore', opt=opt):
                sha_rog = self._scenario(f'f12b_rog_{opt}.json',
                                         combo_modes={(opt, 'april_april'): 'rogue_restore_then_success'})
                with self.assertRaisesRegex(witness.WitnessError,
                                            rf"{opt}/april_april executed forbidden restoration command 'restore'"):
                    self._run(sha=sha_rog, scenario=f'f12b_rog_{opt}.json')
            with self.subTest(case='rogue_outside', opt=opt):
                sha_out = self._scenario(f'f12b_out_{opt}.json',
                                         combo_modes={(opt, 'april_april'): 'rogue_pre_mat_restore_then_success'})
                with self.assertRaisesRegex(witness.WitnessError,
                                            rf'{opt}/april_april executed restoration before .* completed or outside materialization'):
                    self._run(sha=sha_out, scenario=f'f12b_out_{opt}.json')
            with self.subTest(case='reset_only', opt=opt):
                sha_rst = self._scenario(f'f12b_rst_{opt}.json',
                                         combo_modes={(opt, 'april_april'): 'reset_only_after_guard'})
                with self.assertRaisesRegex(witness.WitnessError,
                                            rf'{opt}/april_april did not execute a guarded materialize command'):
                    self._run(sha=sha_rst, scenario=f'f12b_rst_{opt}.json')
        sha_ej = self._scenario('f12b_ej_apr.json',
                                combo_modes={('reference_rest_sleep', 'april_april'): 'non_null_empty_joint'})
        with self.assertRaisesRegex(witness.WitnessError,
                                    'reference_rest_sleep/april_april materialize payload has mismatched opt-in'):
            self._run(sha=sha_ej, scenario='f12b_ej_apr.json')

    def test_f12b_rogue_materialize_before_legitimate_materialize_is_refused(self):
        # An earlier rogue materialize payload (referenceJointSleep=[]) or rogue materialize_public_world call
        # followed by a legitimate materialize, or a second materialize restoring before its own guard, must refuse.
        cases = (
            ('reference_rest_sleep', 'rogue_mat_payload_then_legit',
             'reference_rest_sleep/april_april materialize payload has mismatched opt-in'),
            ('reference_rest_sleep', 'rogue_mat_payload_wrong_event_then_legit',
             "reference_rest_sleep/april_april materialize payload expected event 'reference_set_generated', "
             "expected 'materialized'"),
            ('reference_rest_sleep', 'rogue_non_mat_with_ref_flags_then_legit',
             "reference_rest_sleep/april_april non-materialize command 'start' carried reference sleep flags"),
            ('reference_joint_sleep', 'rogue_unvalidated_proposal_then_legit',
             'reference_joint_sleep/april_april accepted a proposal without .* executing on a nonempty episode'),
            ('reference_rest_sleep', 'rogue_mat_call_then_legit',
             'reference_rest_sleep/april_april passed wrong opt-in args'),
            ('reference_rest_sleep', 'second_mat_restores_before_its_guard',
             'reference_rest_sleep/april_april executed restoration before .* completed or outside materialization'),
        )
        for opt_case, mode, pat in cases:
            with self.subTest(opt=opt_case, mode=mode):
                name = f'f12b_{mode}.json'
                sha = self._scenario(name, combo_modes={(opt_case, 'april_april'): mode})
                with self.assertRaisesRegex(witness.WitnessError, pat):
                    self._run(sha=sha, scenario=name)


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



# ---- the closed upstream refusal path: mutation negatives on authored origin/site/upstream callables ---------------

class _ClosedRefusalProbe(Exception):
    """An authored refusal type for the closed-path negatives."""


def _closed_probe_origin(adapter, encoder_pin, mode):
    """An authored origin with an earlier same-named check and the decisive guard."""
    if mode == 'earlier':
        raise _ClosedRefusalProbe('PROBE_KIND')
    if encoder_pin is not None or mode == 'never':
        raise _ClosedRefusalProbe('PROBE_KIND')
    return 'built'


def _closed_probe_site(*args, **kwargs):
    return None


def _closed_probe_upstream(*args, **kwargs):
    return None


class ClosedUpstreamRefusalPathTests(_Isolated):
    """The closed path credits only the row's exact refusal, at its origin's decisive guard, before the site or
    upstream runs, on a verified pin and this revision's encoder; every other outcome fails the witness."""

    SPEC = {
        'origin': f'{__name__}._closed_probe_origin',
        'guard': "if encoder_pin is not None or mode == 'never':",
        'refusal': f'{__name__}._ClosedRefusalProbe',
        'reason': 'PROBE_KIND',
        'set_source': 'sets-24c80eef',
        'successor_fold': 'not executed',
        'kernel_evidence': 'tests.test_replay_rule_kernel_witnesses.KernelWitnessTests.test_truant_state',
    }

    def run_path(self, build, spec=None, refusal=None):
        from types import SimpleNamespace as NS
        return witness._closed_upstream_refusal(
            'probe-site', rr.SUCCESSOR_REVISION, dict(spec or self.SPEC), build, {}, _closed_probe_site,
            _closed_probe_upstream, refusal or (_ClosedRefusalProbe, 'PROBE_KIND'))

    def pinned(self, name='sets-24c80eef', sealed=True):
        from gpu_engine import search_world_source as world_source
        pin = world_source.WorldPin(name, 'a' * 64, 'b' * 64, 'c' * 64, None, 'd' * 64, 'model.json', 'e' * 64)
        if sealed:
            object.__setattr__(pin, 'verified', world_source._SEAL)
        return pin

    def test_unexpected_success_fails(self):
        with self.assertRaisesRegex(witness.WitnessError, 'construction succeeded'):
            self.run_path(lambda inputs: _closed_probe_origin(None, None, 'ok'))

    def test_a_refusal_from_an_earlier_same_named_check_fails(self):
        with self.assertRaisesRegex(witness.WitnessError, 'another guard'):
            self.run_path(lambda inputs: _closed_probe_origin(None, self.pinned(), 'earlier'))

    def test_a_refusal_raised_outside_the_origin_fails(self):
        def elsewhere(inputs):
            raise _ClosedRefusalProbe('PROBE_KIND')
        with self.assertRaisesRegex(witness.WitnessError, 'was not raised in'):
            self.run_path(elsewhere)

    def test_another_type_or_reason_fails(self):
        def other_reason(inputs):
            raise _ClosedRefusalProbe('OTHER_KIND')
        with self.assertRaisesRegex(witness.WitnessError, 'not the closed refusal'):
            self.run_path(other_reason)
        with self.assertRaisesRegex(witness.WitnessError, 'not the closed row'):
            self.run_path(lambda inputs: None, refusal=(ValueError, 'PROBE_KIND'))

    def test_entering_the_site_or_upstream_fails(self):
        def enters(inputs):
            _closed_probe_site()
            _closed_probe_origin(None, self.pinned(), 'never')
        with self.assertRaisesRegex(witness.WitnessError, 'ran before the refusal'):
            self.run_path(enters)

    def test_an_unverified_or_substituted_source_fails(self):
        from types import SimpleNamespace as NS
        for pin in (self.pinned(name='another-pin'), self.pinned(sealed=False), NS(name='sets-24c80eef')):
            with self.subTest(pin=type(pin).__name__), \
                    self.assertRaisesRegex(witness.WitnessError, 'not the verified'):
                self.run_path(lambda inputs, pin=pin: _closed_probe_origin(None, pin, 'x'))

    def test_another_revisions_encoder_fails(self):
        from types import SimpleNamespace as NS
        from unittest import mock
        from gpu_engine import v4_encoder
        # create=True: the foundation alone predates the catalog's rule reader; the integrated tree patches the real one.
        with mock.patch.object(v4_encoder, 'catalog_rules', lambda catalog: NS(revision=rr.CHAMPION_REVISION),
                               create=not hasattr(v4_encoder, 'catalog_rules')):
            with self.assertRaisesRegex(witness.WitnessError, "not this revision"):
                self.run_path(lambda inputs: _closed_probe_origin(NS(catalog=None), self.pinned(), 'x'))

    def test_a_malformed_closed_row_fails(self):
        with self.assertRaisesRegex(witness.WitnessError, 'names exactly'):
            self.run_path(lambda inputs: None, spec=dict(self.SPEC, extra=1))

class V12InventoryAndCommonEnforcementTests(_Isolated):
    """Pinned closed inventories, landed-site checks and roster wrapper attribution for all four new dispatch paths."""

    def test_all_closed_inventories_match_their_reviewed_lists(self):
        from tests import replay_rule_enrolment as table
        self.assertEqual(_wire_route_rows(), EXPECTED_WIRE_ROUTE_ROWS)
        self.assertEqual(dict(getattr(table, 'WIRE_DIRECT_SPECS', {})), EXPECTED_WIRE_DIRECT_SPECS)
        self.assertEqual(_engine_global_rows(), EXPECTED_ENGINE_GLOBAL_ROWS)
        self.assertEqual(_projection_rows(), EXPECTED_REVISION_INVARIANT_PROJECTION_ROWS)
        self.assertEqual(_april_guarded_rows(), EXPECTED_APRIL_ONLY_GUARDED_ROWS)
        self.assertEqual(tuple(getattr(table, 'RAISING_WIRE_ROWS', ())), EXPECTED_RAISING_WIRE_ROWS)
        self.assertEqual(dict(getattr(table, 'CLOSED_UPSTREAM_REFUSAL_ROWS', {})), EXPECTED_CLOSED_UPSTREAM_REFUSAL_ROWS)
        # a closed row is a raising row first; the closed inventory never widens RAISING_WIRE_ROWS
        self.assertLessEqual(set(EXPECTED_CLOSED_UPSTREAM_REFUSAL_ROWS), set(EXPECTED_RAISING_WIRE_ROWS))
        self.assertEqual(_revision_invariant_rows(), EXPECTED_REVISION_INVARIANT_ROWS)

    def test_shared_file_rule_constant_allowed_only_for_enrolled_reads_field(self):
        # Two fields legitimately share one file (pressure_extra_pp as READS, sleep_skipped_time_refund as WIRE):
        # pressure_extra_pp's constant is allowed ONLY when (pressure_extra_pp, path) is enrolled as READS with an
        # existing witness test. An undeclared second-field constant or the wire fold's own constant still refuses.
        site = 'gpu_engine/combined_rules.py'
        up = 'gpu_engine/sleep_up.py'
        witness_id = 'tests.test_gpu_engine_replay_rule_enrolment.EngineGlobalHelperTests.test_absent_member_is_refused'
        pair = ('sleep_skipped_time_refund', site)
        row = (WIRE, 'folds sleep_skipped_time_refund from sleep_up', up, witness_id)
        markers = {witness_id: ('wire', (site, 'x.f', up, 'y.g', 'sleep_skipped_time_refund'))}
        enrolled = {pair, ('sleep_skipped_time_refund', up), ('pressure_extra_pp', site)}
        base_hand = {('sleep_skipped_time_refund', up): (READS, 'reads sleep refund rule', witness_id)}
        with_pressure_reads = {**base_hand, ('pressure_extra_pp', site): (READS, 'reads pressure rule', witness_id)}
        has_pressure_const = lambda _p: "def f(r):\n    return r.pressure_extra_pp == 'charged_to_pp_bearing_caller'\n"
        has_own_const = lambda _p: "def f(r):\n    return r.sleep_skipped_time_refund == 'refund_at_switch_out'\n"
        self.assertIsNone(landed_site_problem(pair, row, with_pressure_reads, enrolled, has_pressure_const, markers=markers))
        # Undeclared second rule in the same file (pressure_extra_pp NOT enrolled as READS) still refuses!
        self.assertIn('has a rule of its own',
                      landed_site_problem(pair, row, base_hand, enrolled, has_pressure_const, markers=markers))
        # The wire fold's own field constant STILL refuses even when pressure_extra_pp is enrolled as READS!
        self.assertIn('has a rule of its own',
                      landed_site_problem(pair, row, with_pressure_reads, enrolled, has_own_const, markers=markers))

    def test_landed_site_refuses_wrong_kind_site_upstream_and_unverified_engine_global_kernel(self):
        clean = lambda _p: 'def f(x):\n    return x\n'
        eg_pair = next(iter(EXPECTED_ENGINE_GLOBAL_ROWS))
        eg_up = ('knocked_off_item', EXPECTED_ENGINE_GLOBAL_ROWS[eg_pair]['upstream'])
        other_up = ('knocked_off_item', 'gpu_engine/other_up.py')
        eg_test = 'tests.test_gpu_engine_replay_rule_enrolment.EngineGlobalHelperTests.test_absent_member_is_refused'
        hand = {
            eg_up: (READS, 'reads the registry for knocked off', eg_test),
            other_up: (READS, 'reads the registry for knocked off', eg_test),
        }
        enrolled = {eg_pair, eg_up, other_up}
        eg_row = (WIRE, 'folds engine-global item_removed into ITEM_HELD', eg_up[1], eg_test)
        wrong_up_row = (WIRE, 'folds engine-global item_removed into ITEM_HELD', other_up[1], eg_test)
        good_marker = {eg_test: ('engine_global', (eg_pair[1], eg_pair[0]))}
        verified_kw = {'knocked_off_item': ('s.json', 'a' * 64, 'stripped_on_switch_in')}
        unverified_kw = {'knocked_off_item': (UNVERIFIED, 'part 1')}
        self.assertIsNone(landed_site_problem(eg_pair, eg_row, hand, enrolled, clean, markers=good_marker, kernel_witnesses=verified_kw))
        self.assertIn('pinned engine-global upstream',
                      landed_site_problem(eg_pair, wrong_up_row, hand, enrolled, clean, markers=good_marker, kernel_witnesses=verified_kw))
        self.assertIn('verified December kernel witness',
                      landed_site_problem(eg_pair, eg_row, hand, enrolled, clean, markers=good_marker, kernel_witnesses=unverified_kw))
        wrong_site = {eg_test: ('engine_global', ('gpu_engine/other.py', eg_pair[0]))}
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

    def test_roster_attribution_refuses_swapped_copied_and_stale_wrappers_for_all_new_kinds(self):
        import functools, types
        from unittest import mock
        from tests import replay_rule_enrolment as table
        witness.register_view(SELF, 'same', _same_value)
        witness.register_view(SELF, 'restored', _v12_guarded_project_restored)
        witness.register_builder(SELF, 'cat', _v12_build_catalog)
        witness.register_builder(SELF, 'ienc', _v12_build_internal_encode)
        witness.register_builder(SELF, 'eg_up', _v12_eg_build_up)
        witness.register_builder(SELF, 'eg_ro', _v12_eg_build_readout)
        witness.register_builder(SELF, 'eg_site', _v12_eg_build_site)
        witness.register_builder(SELF, 'proj', _v12_proj_build)
        witness.register_builder(SELF, 'ag', _v12_guarded_build)
        # Prepare valid scenarios for all four new dispatch paths.
        r_sha = self.write('r_int.json', {'field': 'pressure_extra_pp', 'compile_inputs': {'cfg': ['v4', 1]},
                                          'inputs': {'base': 10}})
        eg_sha = self.write('r_eg.json', {
            'field': 'knocked_off_item', 'actor': 'p2', 'member': 'Snorlax', 'decision_boundary': 't4',
            'inputs': {'present': [[[True, True], [True, True]]], 'pre_removed': [[[False, False], [False, False]]],
                       'shown_item': [[[5, 6], [7, 9]]], 'side': 1, 'slot': 0, 'observer': 0},
            'records': {
                rr.CHAMPION_REVISION: {'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                                       'possession': {'item_removed': False, 'item_held': 1}},
                rr.SUCCESSOR_REVISION: {'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                                        'possession': {'item_removed': True, 'item_held': 0}},
            },
        })
        p_sha = self.write('r_proj.json', {
            'field': 'sleep_skipped_time_refund',
            'records': {
                rr.CHAMPION_REVISION: {'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                                       'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                                       'public_chronology': ['|move|Rest'], 'hidden': {'time': 2, 'skippedTime': 1},
                                       'inputs': {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0}},
                rr.SUCCESSOR_REVISION: {'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                                        'sleeper': 'p1:Snorlax', 'departure': True, 'reentry': True,
                                        'public_chronology': ['|move|Rest'], 'hidden': {'time': 3, 'skippedTime': 0},
                                        'inputs': {'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0}},
            },
        })
        pc_sha = self.write('r_proj_c.json', {
            'field': 'sleep_skipped_time_refund',
            'control': {'provenance': PROVENANCE, 'inputs': {'counts': 3, 'skipped': 2, 'refunded': 1, 'pending': 1}},
        })
        ag_sha = self.write('r_ag.json', {
            'field': 'sleep_skipped_time_refund', 'provenance': PROVENANCE,
            'cases': {opt: {c: {'hypotheses': ['Snorlax'], 'mode': 'ok'}
                            for c, _, _ in witness.APRIL_GUARDED_COMBINATIONS}
                      for opt in witness.APRIL_GUARDED_OPT_INS},
        })
        ag_ref = {opt: {
            'server_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep server revision mismatch'},
            'source_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep source revision mismatch'},
            'both_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep server revision mismatch'},
        } for opt in witness.APRIL_GUARDED_OPT_INS}

        @witness.wire_fold_witness(
            SELF, upstream=SELF, upstream_callable=SELF_MODULE + '._upstream_charge',
            field='pressure_extra_pp', view='same', route_mode=True,
            build_binding='cat', build_encode='ienc', scenario='r_int.json', sha256=r_sha,
            expected={r: {'copied_charges': 10 - _upstream_charge(rr.described_rules(r))}
                      for r in rr.DESCRIBED_REVISIONS})
        def _w_route(self): pass

        @witness.engine_global_fold_witness(
            SELF, field='knocked_off_item', scenario='r_eg.json', sha256=eg_sha,
            build_upstream='eg_up', build_readout_inputs='eg_ro', build_site_inputs='eg_site',
            member_slot=(0, 1, 0), view='same',
            december_expected={'item_removed': True, 'item_held': 0, 'revealed_item': 7,
                               'admitted': True, 'masked': False, 'error': 0},
            control_expected={'item_removed': False, 'item_held': 1, 'revealed_item': 7,
                              'admitted': True, 'masked': False, 'error': 0})
        def _w_eg(self): pass

        @witness.revision_invariant_projection_witness(
            SELF, field='sleep_skipped_time_refund', callable=SELF_MODULE + '._v12_proj_parser',
            scenario='r_proj.json', sha256=p_sha, build='proj', view='same',
            expected={'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': 0},
            control='r_proj_c.json', control_sha256=pc_sha,
            control_expected={'counts': 3, 'skipped': 2, 'refunded': 1, 'pending': 1})
        def _w_proj(self): pass

        @witness.april_only_guarded_witness(
            SELF, field='sleep_skipped_time_refund',
            site_callable=SELF_MODULE + '._v12_sleep_site', route_callable=SELF_MODULE + '._v12_factory',
            materialization_callable=SELF_MODULE + '._v12_materialize', guard_callable=SELF_MODULE + '._v12_guard',
            restoration_callables=(SELF_MODULE + '._v12_restore',), proposal_callable=SELF_MODULE + '._v12_joint_proposal',
            sampler_callable=SELF_MODULE + '._v12_sampler_draw',
            sampling_generator_callables=(SELF_MODULE + '._v12_gen_ref_set', SELF_MODULE + '._v12_gen_scen_team'),
            opt_ins=witness.APRIL_GUARDED_OPT_INS, scenario='r_ag.json', sha256=ag_sha, build='ag', view='restored',
            april_expected={'reference_rest_sleep': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2},
                            'reference_joint_sleep': {'kind': 'joint', 'assignments': [
                                {'sleeper': 'Snorlax', 'time': 2, 'skippedTime': 1}]}},
            refusals=ag_ref)
        def _w_ag(self): pass

        wrappers = {'route': _w_route, 'eg': _w_eg, 'proj': _w_proj, 'ag': _w_ag}
        attrs = {}
        swap_names = []
        for tag, w in wrappers.items():
            fake = lambda self: None
            functools.update_wrapper(fake, w)
            attrs[f'test_{tag}_real'] = w
            attrs[f'test_{tag}_fake'] = fake
            attrs[f'test_{tag}_swap'] = w
            swap_names.append(f'test_{tag}_swap')

        @classmethod
        def _setup(cls):
            for name in swap_names:
                setattr(cls, name, lambda self: None)

        mod_name = '_v12_roster_all_fixture'
        attrs['setUpClass'] = _setup
        attrs['__module__'] = mod_name
        cls = type('T', (unittest.TestCase,), attrs)
        mod = types.ModuleType(mod_name)
        mod.T = cls
        sys.modules[mod_name] = mod
        self.addCleanup(sys.modules.pop, mod_name, None)

        real_ids, fake_ids, swap_ids = set(), set(), set()
        for tag, w in wrappers.items():
            rid = f'{mod_name}.T.test_{tag}_real'
            real_ids.add(rid)
            fake_ids.add(f'{mod_name}.T.test_{tag}_fake')
            swap_ids.add(f'{mod_name}.T.test_{tag}_swap')
            witness.EXECUTED.add((rid, w))  # stale credit cleared by run_roster

        route_spec = {
            'mode': 'internal', 'fold_callable': SELF_MODULE + '._v12_route_internal_entry',
            'encode_callable': SELF_MODULE + '._v12_route_internal_entry',
            'consumer_callable': SELF_MODULE + '._v12_route_internal_entry',
            'state_slot': None, 'consequence_key': 'copied_charges', 'fold_roles': {},
            'encode_roles': {'base': 'dynamic', 'catalog': 'binding', 'vocabulary': 'static'},
            'decision_paths': (), 'binding_paths': (), 'optional_absent_paths': (),
        }
        eg_spec = {
            'upstream': SELF, 'upstream_callable': SELF_MODULE + '._v12_eg_install',
            'readout_callable': SELF_MODULE + '._v12_eg_readout', 'encode_callable': SELF_MODULE + '._v12_eg_encode',
            'trackers_attr': 'trackers', 'possession_path': ('item_removed',), 'present_path': ('present',),
            'revealed_item_path': ('shown_item',), 'carry_slot': 'public', 'static_site_params': ('tables',),
        }
        all_ids = sorted(real_ids | fake_ids | swap_ids)
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', {('pressure_extra_pp', SELF): route_spec}), \
                mock.patch.object(table, 'ENGINE_GLOBAL_ROWS', {('knocked_off_item', SELF): eg_spec}), \
                mock.patch.object(table, 'REVISION_INVARIANT_PROJECTION_ROWS', (('sleep_skipped_time_refund', SELF),)), \
                mock.patch.object(table, 'APRIL_ONLY_GUARDED_ROWS', (('sleep_skipped_time_refund', SELF),)), \
                mock.patch.object(rr, 'ENGINE_REVISION', rr.SUCCESSOR_REVISION):
            discovered, succeeded, problems = witness.run_roster(all_ids)
        self.assertEqual(problems, {})
        self.assertEqual(set(discovered), real_ids | swap_ids)
        self.assertEqual(succeeded, real_ids)


# ---- F6: Coupled sleep-refund route, key projections, dynamic rng/base_abilities & diagnostics tests -------

def _f6_sleep_origins(lines, *, simulator_revision):
    is_dec = rr.described_rules(simulator_revision).sleep_skipped_time_refund == 'refund_at_switch_out'
    pending = any(line == '|pending|' for line in lines)
    if is_dec:
        return {('p1', 'snorlax'): {'rest': True, 'attempt_abilities': ['immunity'], 'attempt_refunds': [0],
                                    'refunded': 1, 'skipped': 0, 'pending': pending}}
    return {('p1', 'snorlax'): {'rest': True, 'attempt_abilities': ['immunity'], 'attempt_refunds': [0],
                                'refunded': 0, 'skipped': 1, 'pending': pending}}


def _f6_make_root(count, skipped, *, other_slot=0, extra_own=None, own_override=None, backing=None,
                  binding_sha='a' * 64, proj_mode='ok'):
    from types import MappingProxyType
    import numpy as np
    from gpu_engine.device_public_worlds import Root
    from pokezero.v5_contract import DecisionAddress
    if backing is not None:
        own = MappingProxyType(backing)
    elif own_override is not None:
        own = own_override
    else:
        own_d = {'active': 0, 'hp': MappingProxyType({'p1': 100})}
        if extra_own:
            own_d.update(extra_own)
        own = MappingProxyType(own_d)
    # Non-trivial owner permutation: own_order[0, 0] = [2, 0, 1, 3, 4, 5], phys_to_pub[0, 0] = [0..5]
    # so owner's public slot 0 maps to view.own_mon_features index 1!
    own_order = np.array([[[2, 0, 1, 3, 4, 5], [0, 1, 2, 3, 4, 5]]], dtype=np.int32)
    phys_to_pub = np.array([[[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]], dtype=np.int32)
    pub_st = np.zeros((1, 2, 6), dtype=np.int32)
    pub_sk = np.zeros((1, 2, 6), dtype=np.int32)
    pub_st[0, 0, 0] = count
    pub_st[0, 0, 1] = other_slot
    if proj_mode == 'wrong_sk_slot' and count == 0:
        pub_sk[0, 0, 0] = 0
        pub_sk[0, 0, 2] = 1
    else:
        pub_sk[0, 0, 0] = skipped
    foe_st = pub_st[:, 1, :].copy()
    foe_sk = pub_sk[:, 1, :].copy()
    slots = np.take_along_axis(phys_to_pub[:, 0, :], own_order[:, 0, :], axis=-1)
    own_st = np.take_along_axis(pub_st[:, 0, :], slots, axis=-1)
    own_sk = np.take_along_axis(pub_sk[:, 0, :], slots, axis=-1)
    if proj_mode == 'wrong_proj_slot' and count == 1:
        own_st = np.zeros((1, 6), dtype=np.int32)
        own_st[0, 0] = count
    elif proj_mode == 'wrong_proj_side' and count == 1:
        foe_st[0, 0] = count
        own_st = np.zeros((1, 6), dtype=np.int32)
    elif proj_mode == 'stale_proj' and count == 0:
        own_st[0, 1] = 1
        own_sk[0, 1] = 1
    from pokezero import showdown as sd
    sleep_col = int(sd.v4_numeric_index(sd.NUMERIC_SLEEP_TURNS))
    nf_dtype = np.float64 if proj_mode == 'b2_bad_dtype' else np.float32
    nf = np.zeros((23, 132), dtype=nf_dtype)
    # Targeted sleeper is owner=0, public slot 0 -> own_order mapped own index 1 -> token 1 + 1 = 2.
    val = nf_dtype(min(1.0, float(count) / 5.0))
    if proj_mode == 'b2_wrong_tok':
        nf[1, sleep_col] = val
    elif proj_mode == 'b2_wrong_col':
        nf[2, sleep_col + 1] = val
    elif proj_mode == 'b2_stale':
        nf[2, sleep_col] = nf_dtype(0.2)
    elif proj_mode == 'b2_wrong_val' and count == 1:
        nf[2, sleep_col] = nf_dtype(0.4)
    elif proj_mode == 'b2_extra_cell':
        nf[2, sleep_col] = val
        if count == 0:
            nf[3, 10] = nf_dtype(0.5)
    else:
        nf[2, sleep_col] = val
    view_d = {
        'turn': 4,
        'side': MappingProxyType({'slot': 0}),
        'mon_features': MappingProxyType({'sleep_turns': foe_st, 'sleep_skipped_turns': foe_sk}),
        'own_mon_features': MappingProxyType({'sleep_turns': own_st, 'sleep_skipped_turns': own_sk}),
    }
    if proj_mode != 'b2_missing':
        view_d['_b2_root_inputs'] = MappingProxyType({'numeric_features': nf})
    view = MappingProxyType(view_d)
    pub = {
        'own_order': own_order,
        'physical_to_public': phys_to_pub,
        'mon_features': {'sleep_turns': pub_st, 'sleep_skipped_turns': pub_sk},
    }
    return Root(DecisionAddress(0, 4, 0), own, view, pub, binding_sha, False, None)


def _f6_counter_fold(lines, *, simulator_revision, other_slot=0, force_skipped=None,
                     extra_own=None, own_override=None, backing=None, binding_sha='a' * 64, proj_mode='ok'):
    is_dec = rr.described_rules(simulator_revision).sleep_skipped_time_refund == 'refund_at_switch_out'
    count, skipped = (0, 0) if is_dec else (1, 1)
    if force_skipped is not None:
        skipped = force_skipped
    return _f6_make_root(count, skipped, other_slot=other_slot, extra_own=extra_own,
                         own_override=own_override, backing=backing, binding_sha=binding_sha,
                         proj_mode=proj_mode)


def _f6_sleep_support(count, rest, *, skipped=0, pending=False, refunded=0, force_ret=None):
    if force_ret is not None:
        return force_ret
    return (3 - count,) if rest else (2,)


def _f6_restore_sleep(physical, detached, metadata, sleepers, origins, rng, base_abilities, *, diagnostics=None):
    ev = origins[('p1', 'snorlax')]
    if physical.get('mutate_backing'):
        _F6_MUTABLE_BACKING['active'] = 99
    feats = detached.public['mon_features']
    count = int(feats['sleep_turns'][0, 0, 0])
    skipped = int(feats['sleep_skipped_turns'][0, 0, 0])
    refunded = ev['refunded']
    if len(ev['attempt_abilities']) - refunded != count:
        raise ValueError('PUBLIC_SLEEP_COUNTER_HISTORY_DISAGREEMENT')
    if skipped != ev['skipped'] and not ev['pending']:
        raise ValueError('PUBLIC_SLEEP_SKIPPED_HISTORY_DISAGREEMENT')
    if physical.get('wrong_sleeper_call'):
        _f6_sleep_support(9, True, skipped=0, pending=False, refunded=0)
        return {'sleep_support': (3 - count,), 'admitted': True, 'masked': False, 'error': 0}
    if physical.get('earlier_wrong_support'):
        _f6_sleep_support(count, ev['rest'], skipped=skipped, pending=ev['pending'], refunded=refunded,
                          force_ret=(9,))
    support = _f6_sleep_support(count, ev['rest'], skipped=skipped, pending=ev['pending'], refunded=refunded)
    if diagnostics is not None:
        diagnostics.append({'sleeper': 'p1:snorlax', 'support': support})
    return {'sleep_support': support, 'admitted': True, 'masked': False, 'error': 0}


_F6_METADATA = {'species': ('snorlax',)}
_F6_SHARED_RNG = [None]
_F6_CACHED_ROOT = {}
_F6_BUILD_COUNT = [0]
_F6_MUTABLE_BACKING = {'active': 0}


def _f6_build_fold(inputs, binding):
    return {'chunks': [{'lines': list(inputs['lines'])}]}


def _f6_build_encode(inputs, binding):
    import collections, random
    from types import MappingProxyType
    from gpu_engine.device_public_worlds import Root
    from pokezero.v5_contract import DecisionAddress
    other_slot = 7 if (inputs.get('unrelated_slot') and binding != rr.CHAMPION_REVISION) else 0
    force_skipped = 2 if inputs.get('inconsistent_skipped') else None
    extra_own = {'extra': 2} if (inputs.get('unrelated_root_field') and binding != rr.CHAMPION_REVISION) else None
    binding_sha = ('b' * 64) if (inputs.get('unrelated_sha') and binding != rr.CHAMPION_REVISION) else ('a' * 64)
    if inputs.get('rebuilt_differs'):
        _F6_BUILD_COUNT[0] += 1
        extra_own = {'build_seq': _F6_BUILD_COUNT[0]}
    own_override = None
    if inputs.get('mutable_dict_own'):
        own_override = {'active': 0}
    elif inputs.get('nested_mutable_dict'):
        own_override = MappingProxyType({'active': 0, 'hp': {'p1': 100}})
    elif inputs.get('userdict_own'):
        own_override = collections.UserDict({'active': 0})
    elif inputs.get('chainmap_own'):
        own_override = collections.ChainMap({'active': 0})
    backing = _F6_MUTABLE_BACKING if inputs.get('shared_backing') else None
    if inputs.get('fabricate_counters'):
        is_dec = binding != rr.CHAMPION_REVISION
        count, skipped = (0, 0) if is_dec else (1, 1)
        detached = _f6_make_root(count, skipped, other_slot=other_slot)
    elif inputs.get('decoy_counter_producer'):
        _f6_counter_fold(inputs['lines'], simulator_revision=binding, other_slot=other_slot)
        detached = _f6_make_root(9, 0, other_slot=other_slot)
    elif inputs.get('reuse_root'):
        if binding not in _F6_CACHED_ROOT:
            _F6_CACHED_ROOT[binding] = _f6_counter_fold(inputs['lines'], simulator_revision=binding)
        else:
            _f6_counter_fold(inputs['lines'], simulator_revision=binding)
        detached = _F6_CACHED_ROOT[binding]
    else:
        detached = _f6_counter_fold(inputs['lines'], simulator_revision=binding,
                                    other_slot=other_slot, force_skipped=force_skipped,
                                    extra_own=extra_own, own_override=own_override,
                                    backing=backing, binding_sha=binding_sha,
                                    proj_mode=inputs.get('proj_mode', 'ok'))
    if inputs.get('reused_rng'):
        if _F6_SHARED_RNG[0] is None:
            _F6_SHARED_RNG[0] = random.Random(17)
        rng = _F6_SHARED_RNG[0]
    elif inputs.get('divergent_rng'):
        rng = random.Random(17 if binding == rr.CHAMPION_REVISION else 99)
    else:
        rng = random.Random(17)
    diag = ['stale'] if inputs.get('nonempty_diag') else []
    return {'kwargs': {
        'physical': {'wrong_sleeper_call': bool(inputs.get('wrong_sleeper_call')),
                     'earlier_wrong_support': bool(inputs.get('earlier_wrong_support')),
                     'mutate_backing': bool(inputs.get('shared_backing'))},
        'detached': detached, 'metadata': _F6_METADATA, 'sleepers': [[0, 'snorlax']],
        'rng': rng, 'base_abilities': {(0, 'snorlax'): 'immunity'}, 'diagnostics': diag,
    }}


class F6SleepSupportRouteAndKeyProjectionTests(_Isolated):
    """F6 & F8: coupled 3-leaf sleep-refund decision on real Root/MappingProxyType, fresh builder re-invocation,
    immutable pre/post snapshots, narrowly pinned key projections, dynamic rng/base_abilities and diagnostics."""

    def setUp(self):
        super().setUp()
        _F6_SHARED_RNG[0] = None
        _F6_CACHED_ROOT.clear()
        _F6_BUILD_COUNT[0] = 0
        _F6_MUTABLE_BACKING.clear()
        _F6_MUTABLE_BACKING['active'] = 0
        witness.register_view(SELF, 'same', _same_value)
        witness.register_builder(SELF, 'f6fold', _f6_build_fold)
        witness.register_builder(SELF, 'f6enc', _f6_build_encode)

    def _spec(self, **overrides):
        spec = {
            'mode': 'pair',
            'fold_callable': SELF_MODULE + '._f6_sleep_origins',
            'encode_callable': SELF_MODULE + '._f6_restore_sleep',
            'consumer_callable': SELF_MODULE + '._f6_sleep_support',
            'counter_producer': SELF_MODULE + '._f6_counter_fold',
            'counter_rules_kwarg': 'simulator_revision',
            'state_slot': 'origins',
            'fold_returns_error': False,
            'consequence_key': 'sleep_support',
            'fold_roles': {'lines': 'dynamic', 'simulator_revision': 'binding'},
            'encode_roles': {
                'physical': 'dynamic', 'detached': 'dynamic', 'metadata': 'static', 'sleepers': 'dynamic',
                'origins': 'dynamic', 'rng': 'dynamic', 'base_abilities': 'dynamic', 'diagnostics': 'dynamic',
            },
            'decision_paths': (
                ('origins',),
                ('detached', 'public', 'mon_features', 'sleep_turns'),
                ('detached', 'public', 'mon_features', 'sleep_skipped_turns'),
                ('detached', 'view', 'mon_features', 'sleep_turns'),
                ('detached', 'view', 'mon_features', 'sleep_skipped_turns'),
                ('detached', 'view', 'own_mon_features', 'sleep_turns'),
                ('detached', 'view', 'own_mon_features', 'sleep_skipped_turns'),
                ('detached', 'view', '_b2_root_inputs', 'numeric_features'),
            ),
            'binding_paths': (),
            'optional_absent_paths': (),
            'key_projections': {'origins': 'side_str_species', 'base_abilities': 'side_int_species'},
            'rng_params': ('rng',),
            'accumulator_params': ('diagnostics',),
            'fresh_root_param': 'detached',
            'root_proxy_fields': ('own', 'view'),
        }
        spec.update(overrides)
        return spec

    def _run(self, spec=None, name='f6.json', **inputs_overrides):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        spec = self._spec() if spec is None else spec
        inputs = {'lines': ['|move|p1a: Snorlax|Rest', '|cant|p1a: Snorlax|slp', '|move|p1a: Snorlax|Sleep Talk']}
        inputs.update(inputs_overrides)
        sha = self.write(name, {'field': 'sleep_skipped_time_refund', 'inputs': inputs})
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', {('sleep_skipped_time_refund', SELF): spec}):
            witness.wire_fold_witness(
                SELF, upstream=SELF, upstream_callable=SELF_MODULE + '._f6_sleep_origins',
                field='sleep_skipped_time_refund', view='same', route_mode=True,
                rules_kwarg='simulator_revision', binding_kind='revision',
                build_fold='f6fold', build_encode='f6enc', scenario=name, sha256=sha,
                expected={rr.CHAMPION_REVISION: {'sleep_support': (2,)},
                          rr.SUCCESSOR_REVISION: {'sleep_support': (3,)}},
            )(lambda self: None)(self)

    def test_coupled_three_leaf_sleep_support_route_passes(self):
        self._run()

    def test_key_projections_accept_exact_pairs_and_refuse_all_malformed_keys(self):
        # Positive controls; tuple keys remain refused by _canon everywhere.
        self.assertEqual(witness._project_tuple_keys({('p1', 'snorlax'): 1}, 'side_str_species', 't'), {'p1:snorlax': 1})
        self.assertEqual(witness._project_tuple_keys({(0, 'snorlax'): 'immunity'}, 'side_int_species', 't'),
                         {'0:snorlax': 'immunity'})
        with self.assertRaisesRegex(witness.WitnessError, 'not an admitted mapping key'):
            witness._canon({('p1', 'snorlax'): 1})
        # Separator collision, wrong tuple length, non-tuple key, non-string component, invalid side, empty species.
        bad_str = [
            ({('p1', 'mr:mime'): 1}, 'invalid canonical species'),
            ({('p1',): 1}, 'exact 2-tuple'),
            ({('p1', 'snorlax', 0): 1}, 'exact 2-tuple'),
            ({'p1:snorlax': 1}, 'exact 2-tuple'),
            ({('p1', 123): 1}, 'invalid canonical species'),
            ({('p3', 'snorlax'): 1}, 'invalid side'),
            ({('p1', ''): 1}, 'invalid canonical species'),
            ({('p1', 'Snorlax'): 1}, 'invalid canonical species'),
        ]
        for mapping, msg in bad_str:
            with self.subTest(mapping=mapping), self.assertRaisesRegex(witness.WitnessError, msg):
                witness._project_tuple_keys(mapping, 'side_str_species', 't')
        bad_int = [
            ({(True, 'snorlax'): 'x'}, 'invalid int side'),
            ({('p1', 'snorlax'): 'x'}, 'invalid int side'),
            ({(2, 'snorlax'): 'x'}, 'invalid int side'),
            ({(0, 'mr:mime'): 'x'}, 'invalid canonical species'),
            ({(0, ''): 'x'}, 'invalid canonical species'),
        ]
        for mapping, msg in bad_int:
            with self.subTest(mapping=mapping), self.assertRaisesRegex(witness.WitnessError, msg):
                witness._project_tuple_keys(mapping, 'side_int_species', 't')
        # Missing or extra projected entry fails comparison through same().
        p1 = witness._project_tuple_keys({('p1', 'snorlax'): 1}, 'side_str_species', 't')
        p2 = witness._project_tuple_keys({('p1', 'snorlax'): 1, ('p2', 'zapdos'): 2}, 'side_str_species', 't')
        self.assertFalse(witness.same(p1, p2, 'projected'))

    def test_origins_only_swap_is_refused(self):
        spec = self._spec(decision_paths=(('origins',),))
        with self.assertRaisesRegex(witness.WitnessError, 'unrelated dynamic input'):
            self._run(spec, name='f6_orig_only.json')

    def test_counters_only_swap_is_refused(self):
        spec = self._spec(decision_paths=(('detached', 'public', 'mon_features', 'sleep_turns'),
                                          ('detached', 'public', 'mon_features', 'sleep_skipped_turns')))
        with self.assertRaisesRegex(witness.WitnessError, 'unrelated dynamic input'):
            self._run(spec, name='f6_cnt_only.json')

    def test_inconsistent_skipped_count_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'PUBLIC_SLEEP_SKIPPED_HISTORY_DISAGREEMENT'):
            self._run(name='f6_inc_skip.json', inconsistent_skipped=True)

    def test_pending_attempt_escape_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'unsettled pending sleep attempt'):
            self._run(name='f6_pending.json', lines=['|move|p1a: Snorlax|Rest', '|pending|'])

    def test_unrelated_slot_change_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'expected exactly one targeted sleeper slot to change'):
            self._run(name='f6_unrel.json', unrelated_slot=True)

    def test_f12a_wrong_slot_wrong_side_and_stale_projection_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'projection linkage mismatch on view.own_mon_features.sleep_turns'):
            self._run(name='f12a_wslot.json', proj_mode='wrong_proj_slot')
        with self.assertRaisesRegex(witness.WitnessError, 'changed at different sleeper slots'):
            self._run(name='f12a_wsk.json', proj_mode='wrong_sk_slot')
        with self.assertRaisesRegex(witness.WitnessError, 'projection linkage mismatch on view.mon_features.sleep_turns'):
            self._run(name='f12a_wside.json', proj_mode='wrong_proj_side')
        with self.assertRaisesRegex(witness.WitnessError, 'projection linkage mismatch on view.own_mon_features.sleep_turns'):
            self._run(name='f12a_stale.json', proj_mode='stale_proj')

    def test_f13_b2_root_inputs_missing_wrong_token_wrong_col_stale_and_extra_cell_are_refused(self):
        # F13: Root.view['_b2_root_inputs']['numeric_features'] is REQUIRED and independently checked for
        # shape (23, 132), dtype float32, exact single targeted sleeper cell (2, 24), and exact float32(min(1, count/5)).
        cases = (
            ('b2_missing', r"missing key '_b2_root_inputs' along path \('view', '_b2_root_inputs', 'numeric_features'\)"),
            ('b2_bad_dtype', r'must have shape \(23, 132\) and dtype float32'),
            ('b2_wrong_tok', r'changed at \(1, 24\), expected targeted sleeper cell \(2, 24\)'),
            ('b2_wrong_col', r'changed at \(2, 25\), expected targeted sleeper cell \(2, 24\)'),
            ('b2_stale', r'must change at exactly one cell, got \[\]'),
            ('b2_wrong_val', 'april float32 value mismatch'),
            ('b2_extra_cell', 'must change at exactly one cell'),
        )
        for mode, pat in cases:
            with self.subTest(mode=mode), self.assertRaisesRegex(witness.WitnessError, pat):
                self._run(name=f'f13_{mode}.json', proj_mode=mode)
        # Also directly exercise _check_root_sleep_projection_linkage's required _b2_root_inputs check.
        ra = witness._project_fresh_root(_f6_make_root(1, 1, proj_mode='b2_missing'), ('own', 'view'), 'a')
        rb = witness._project_fresh_root(_f6_make_root(0, 0, proj_mode='b2_missing'), ('own', 'view'), 'b')
        with self.assertRaisesRegex(witness.WitnessError, 'missing required _b2_root_inputs.numeric_features'):
            witness._check_root_sleep_projection_linkage(ra, rb, SELF, 'direct')

    def test_fabricated_but_internally_consistent_counters_are_refused(self):
        # Omitting counter_producer from the sleep_support row is refused; authoring consistent counters without
        # calling counter_producer is refused; calling counter_producer as a decoy and substituting values is refused.
        no_cp = self._spec(counter_producer=None)
        with self.assertRaisesRegex(witness.WitnessError, 'requires a pinned counter_producer'):
            self._run(no_cp, name='f6_nocp.json')
        with self.assertRaisesRegex(witness.WitnessError, 'fabricated counters'):
            self._run(name='f6_fab.json', fabricate_counters=True)
        with self.assertRaisesRegex(witness.WitnessError, 'do not match .* output'):
            self._run(name='f6_decoy.json', decoy_counter_producer=True)

    def test_observed_support_from_different_sleeper_or_invocation_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'does not match the targeted sleeper'):
            self._run(name='f6_diff_sleeper.json', wrong_sleeper_call=True)

    def test_earlier_wrong_sleep_support_return_followed_by_expected_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, r'observed sleep_support \(9,\), expected'):
            self._run(name='f6_earlier_wrong.json', earlier_wrong_support=True)

    def test_reused_rng_or_divergent_rng_state_or_nonempty_diagnostics_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'fresh random.Random per route'):
            self._run(name='f6_reuse_rng.json', reused_rng=True)
        with self.assertRaisesRegex(witness.WitnessError, r'entry getstate\(\) differs'):
            self._run(name='f6_div_rng.json', divergent_rng=True)
        with self.assertRaisesRegex(witness.WitnessError, 'must start as None or'):
            self._run(name='f6_diag.json', nonempty_diag=True)

    def test_f8_reused_root_instance_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'reused Root instance across fresh builds'):
            self._run(name='f8_reuse.json', reuse_root=True)

    def test_f8_shared_mutable_backing_mutating_snapshot_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'shared mutable backing or mutation changed Root snapshot'):
            self._run(name='f8_backing.json', shared_backing=True)

    def test_f8_rebuilt_root_differing_from_first_build_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'rebuilt Root differs from first build'):
            self._run(name='f8_rebuilt.json', rebuilt_differs=True)

    def test_f8_unrelated_changed_root_field_is_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'an unrelated dynamic input or slot changed'):
            self._run(name='f8_unrel_own.json', unrelated_root_field=True)
        with self.assertRaisesRegex(witness.WitnessError, 'an unrelated dynamic input or slot changed'):
            self._run(name='f8_unrel_sha.json', unrelated_sha=True)

    def test_f8_mutable_dict_or_other_mapping_at_proxy_path_and_canon_refusal(self):
        from types import MappingProxyType
        with self.assertRaisesRegex(witness.WitnessError, 'not an admitted evidence type'):
            witness._canon(MappingProxyType({'a': 1}))
        with self.assertRaisesRegex(witness.WitnessError, 'expected exact types.MappingProxyType, got dict'):
            self._run(name='f8_dict.json', mutable_dict_own=True)
        with self.assertRaisesRegex(witness.WitnessError, 'mutable dict is refused inside a pinned MappingProxyType'):
            self._run(name='f8_nested_dict.json', nested_mutable_dict=True)
        with self.assertRaisesRegex(witness.WitnessError, 'expected exact types.MappingProxyType, got UserDict'):
            self._run(name='f8_userdict.json', userdict_own=True)
        with self.assertRaisesRegex(witness.WitnessError, 'expected exact types.MappingProxyType, got ChainMap'):
            self._run(name='f8_chainmap.json', chainmap_own=True)

    def test_f8_fresh_root_param_on_any_other_row_is_refused(self):
        bad = {
            'mode': 'pair', 'fold_callable': SELF_MODULE + '._v12_pair_fold_chunk',
            'encode_callable': SELF_MODULE + '._v12_pair_encode',
            'consumer_callable': SELF_MODULE + '._v12_pair_project_opponent',
            'state_slot': 'state', 'consequence_key': 'known_item',
            'fold_roles': {'state': 'dynamic', 'chunk': 'dynamic', 'catalog': 'binding'},
            'encode_roles': {'state': 'dynamic', 'own': 'dynamic', 'catalog': 'binding',
                             'observer_sides': 'dynamic', 'tables': 'static'},
            'decision_paths': (('state', 'context', 'items', 'removed'),),
            'binding_paths': (), 'optional_absent_paths': (),
            'fresh_root_param': 'state', 'root_proxy_fields': ('own', 'view'),
        }
        with self.assertRaisesRegex(witness.WitnessError, 'pinned exclusively to the sleep_support row'):
            witness._validate_route_roles(bad, _v12_pair_fold_chunk, _v12_pair_encode, SELF)


# ---- Real-production-object witness tests (one per new decorator kind) -------------------------------------

def _real_v4_catalog(compile_inputs, binding):
    import jax.numpy as jnp
    seed = 1 if binding.revision == rr.CHAMPION_REVISION else 2
    word = jnp.arange(seed, seed + 8, dtype=jnp.uint32)
    return _V12Catalog(binding, binding_word=word, config=tuple(compile_inputs['cfg']))


def _real_v4_build_fold(inputs, catalog):
    import jax.numpy as jnp
    from gpu_engine import v4_encoder
    batch = 2
    binding = jnp.broadcast_to(catalog.binding, (batch, 8))
    if inputs.get('bad_binding_row'):
        binding = binding.at[1, 0].set(jnp.uint32(999))
    ctx = {'items': {'removed': jnp.zeros((batch, 2), dtype=bool),
                     'current': jnp.ones((batch, 2), dtype=jnp.int32), 'knocked': None}}
    state = v4_encoder.State(cursor=jnp.zeros((batch,), jnp.int32), beliefs=jnp.zeros((batch,), jnp.int32),
                             mons=jnp.zeros((batch,), jnp.int32), context=ctx, binding=binding)
    return {'initial_state': state, 'chunks': list(inputs['chunks'])}


def _real_v4_build_encode(inputs, catalog):
    import jax.numpy as jnp
    batch = 2
    return {'kwargs': {
        'own': {'binding': jnp.broadcast_to(catalog.binding, (batch, 8)), 'hp': jnp.ones((batch,), jnp.int32)},
        'observer_sides': jnp.zeros((batch,), dtype=jnp.int32),
        'tables': _V12_STATIC_TABLES,
    }}


def _real_v4_fold_chunk(state, chunk, catalog):
    import jax.numpy as jnp
    strip = _v12_item_strip_rule(rules=catalog.rules)
    items = dict(state.context['items'])
    if chunk.get('arrive'):
        if strip:
            items['removed'] = items['removed'].at[:, 0].set(True)
            items['current'] = items['current'].at[:, 0].set(0)
            items['knocked'] = jnp.array([[True, False], [True, False]], dtype=bool)
        else:
            items['knocked'] = None
    next_state = state._replace(context={'items': items})
    err = jnp.full((2,), int(chunk.get('fold_err', 0)), dtype=jnp.int32)
    return next_state, err


def _real_v4_project_opponent(items, observer_sides):
    return {'known_item': int((items['current'][0, 0] > 0) & (~items['removed'][0, 0]))}


def _real_v4_encode(state, own, catalog, *, observer_sides, tables):
    proj = _real_v4_project_opponent(state.context['items'], observer_sides)
    held = int(~state.context['items']['removed'][0, 0])
    return {'known_item': proj['known_item'], 'item_held': held, 'admitted': True, 'masked': False, 'error': 0}


def _real_eg_build_up(inputs):
    import jax.numpy as jnp
    from gpu_engine import engine_device_public_hooks as hooks, engine_device_trackers as trackers_mod
    b = 1
    z = jnp.zeros((b, 2, 6), jnp.int32)
    no = jnp.zeros((b, 2, 6), bool)
    order = jnp.broadcast_to(jnp.arange(6, dtype=jnp.int32), (b, 2, 6))
    present = no.at[0, 1, 0].set(True)
    shown = z.at[0, 1, 0].set(7)
    t = trackers_mod.Trackers(
        jnp.full((b, 2, 6), -1, jnp.int32), jnp.full((b, 2), -1, jnp.int32),
        jnp.full((b, 2), -1, jnp.int32), jnp.zeros((b, 2), jnp.int32), order,
        z, z, jnp.full_like(z, -1), z, z, jnp.zeros((b, 2, 6, 7), jnp.int32),
        present, no, jnp.zeros((b,), jnp.int32), jnp.zeros((b,), jnp.int32),
        jnp.zeros((b, 2), jnp.int32), jnp.zeros((b,), jnp.int32),
        shown_item=shown, item_removed=no,
    )
    ctx = hooks.Context(t, belief_tables={'opaque': object()})
    return {'args': [ctx, {'slot': 0}, 1, jnp.array([True], dtype=bool)], 'kwargs': {'initial': False}}


def _real_eg_install(c, state, side, use, *, initial=False):
    from gpu_engine import engine_device_public_hooks as hooks
    t = c.trackers
    if not initial and bool(use[0]):
        t = t._replace(item_removed=t.item_removed.at[0, side, state['slot']].set(True))
    return hooks.Context(t, c.belief_tables)


def _real_eg_build_readout(inputs):
    import jax.numpy as jnp
    return {'kwargs': {'observer_sides': jnp.array([0], dtype=jnp.int32)}}


def _real_eg_build_site(inputs):
    import jax.numpy as jnp
    return {'kwargs': {'state': {'slot': 0}, 'tables': _V12_EG_TABLES,
                       'observer_sides': jnp.array([0], dtype=jnp.int32)}}


def _real_eg_encode(state, public, tables, *, observer_sides):
    slot = state['slot']
    present = bool(public.present[0, slot])
    removed = bool(public.item_removed[0, slot])
    return {'item_removed': removed, 'item_held': int(present and not removed),
            'revealed_item': int(public.item[0, slot]), 'admitted': True, 'masked': False, 'error': 0}


def _real_showdown_build(inputs):
    return {'args': [list(inputs['lines'])]}


def _real_showdown_view(snapshot):
    key = 'p1:snorlax'
    return {
        'counts': int(snapshot.rest_sleep_counts.get(key, 0)),
        'skipped': int(snapshot.rest_sleep_skipped_turns.get(key, 0)),
        'refunded': int(snapshot.rest_sleep_refunded_turns.get(key, 0)),
        'pending': bool(snapshot.rest_sleep_pending_attempt.get(key, False)),
    }


def _real_sleep_joint_proposal(hypotheses, accept=True):
    from fractions import Fraction
    from pokezero.mcts_eval import reference_sleep as rsleep
    if not accept:
        return None, {'status': 'REJECTED'}
    hyps = tuple(
        rsleep.SleepHypothesis(
            label=name, prior_mass=Fraction(1),
            events=(rsleep.SleepAttempt(early_bird=False, sleep_usable=True, stayed_asleep=True), rsleep.SleepReentry()),
        )
        for name in hypotheses
    )
    posterior = rsleep.condition_sleep(hyps, kind='rest')
    rows = [{'sleeper': out.hypothesis, 'time': out.time, 'skippedTime': out.skipped_time}
            for out in posterior.outcomes]
    return rows, {'status': 'ACCEPTED'}


def _real_sleep_factory(opt_in, server_revision, source_revision, *, hypotheses=('p1:snorlax',)):
    if opt_in == 'reference_rest_sleep':
        return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                                reference_rest_sleep=True, reference_joint_sleep=None)
    _real_sleep_joint_proposal(hypotheses, accept=False)
    assignments, _ = _real_sleep_joint_proposal(hypotheses, accept=True)
    return _v12_materialize(server_revision=server_revision, source_revision=source_revision,
                            reference_rest_sleep=False, reference_joint_sleep=assignments)


def _real_sleep_build(inputs, opt_in, server_rev, source_rev):
    return {'args': [opt_in, server_rev, source_rev],
            'kwargs': {'hypotheses': tuple(inputs['hypotheses'])}}


class _F9Fact:
    def __init__(self, pressured_calls):
        self.copied_uses = (('sleeptalk', 1), ('bodyslam', 1))
        self.pressured_calls = pressured_calls


def _f9_catalog_simulator_revision(catalog):
    return catalog['rules'].revision


def _f9_copied_charges(fact, simulator_revision):
    uses = dict(fact.copied_uses)
    if rr.described_rules(str(simulator_revision)).pressure_extra_pp == 'charged_to_pp_bearing_caller':
        for caller, n in fact.pressured_calls:
            uses[caller] = uses.get(caller, 0) + n
    return uses


_F9_SEEN_FACTS_KEYS = []


def _f9_tracker_leaves(state, catalog, vocabulary, owner, facts, own, running):
    import numpy as np
    # Record the exact keys production received so the test verifies untouched tuple keys.
    _F9_SEEN_FACTS_KEYS.append((tuple(facts['borrowed'].keys()), tuple(facts['public'].keys())))
    mode = own.get('mode', 'ok')
    fact = _F9Fact(() if mode == 'empty_pc' else (('sleeptalk', 1),))
    if mode == 'call_before_ext':
        rev = catalog['rules'].revision
        charges = _f9_copied_charges(fact, rev)
        _f9_catalog_simulator_revision(catalog)
    elif mode == 'wrong_cat_ext':
        other = {'rules': catalog['rules']}
        rev = _f9_catalog_simulator_revision(other)
        charges = _f9_copied_charges(fact, rev)
    elif mode == 'subst_rev':
        rev = _f9_catalog_simulator_revision(catalog)
        fresh_str = ''.join(list(rev))
        charges = _f9_copied_charges(fact, fresh_str)
    elif mode == 'substr_rev':
        rev = _f9_catalog_simulator_revision(catalog)
        charges = _f9_copied_charges(fact, _SubStr(rev))
    else:
        rev = _f9_catalog_simulator_revision(catalog)
        charges = _f9_copied_charges(fact, rev)
    used = np.zeros((1, 2, 4), dtype=np.int32)
    peer = 1 - owner
    st = charges.get('sleeptalk', 0)
    if mode == 'delta_two' and rev != rr.CHAMPION_REVISION:
        st += 1
    used[0, peer, 0] = st
    used[0, peer, 1] = charges.get('bodyslam', 0)
    if mode == 'other_peer_slot' and rev != rr.CHAMPION_REVISION:
        used[0, peer, 2] = 1
    if mode == 'owner_slot' and rev != rr.CHAMPION_REVISION:
        used[0, owner, 0] = 1
    return {'copied_charges': int(used[0, peer, 0]), 'copied_pp_used': used,
            'admitted': True, 'masked': False, 'error': 0}


_F9_VOCAB = {'moves': ('sleeptalk', 'bodyslam'), 'abilities': ('pressure', 'limber')}


def _f9_build_catalog(compile_inputs, compiled_binding):
    import numpy as np
    from gpu_engine import replay_rules_device as rd
    if compile_inputs.get('wrong_cat_on_dec') and compiled_binding.revision != rr.CHAMPION_REVISION:
        compiled_binding = rd.compiled(rr.described_rules(rr.CHAMPION_REVISION))
    word = np.array([1 if compiled_binding.revision == rr.CHAMPION_REVISION else 2, 7], dtype=np.uint32)
    return {'rules': compiled_binding, 'binding': word, 'config': {'v': 1}}


def _f9_build_encode(inputs, holder):
    import numpy as np
    from gpu_engine import phase_d_transform as pdt
    is_dec = holder['rules'].revision != rr.CHAMPION_REVISION
    lines = list(inputs['lines'])
    if inputs.get('unrelated_facts_diff') and is_dec:
        lines = lines + ['|switch|p1a: Zapdos|Zapdos, L80|100/100', '|-ability|p1a: Zapdos|Pressure']
    if inputs.get('fabricate_facts'):
        facts = {'borrowed': {('p2', 'ditto'): 'transform'}, 'public': {('p1', 'snorlax'): 'immunity'},
                 'copies': {}, 'lines': tuple(lines)}
    else:
        facts = pdt.history(lines)
    if inputs.get('unpinned_tuple_key'):
        facts['other'] = {('p1', 'snorlax'): 'extra'}
    if inputs.get('bad_borrowed_key'):
        facts['borrowed'][(0, 'snorlax')] = 'transform'
    if inputs.get('tamper_facts'):
        facts['borrowed'][('p1', 'snorlax')] = 'trace'
    knocked = np.array(True, dtype=np.bool_) if is_dec else None
    state = {'binding': np.stack([holder['binding']], axis=0), 'context': {'items': {'knocked': knocked}}}
    return {'kwargs': {
        'state': state, 'vocabulary': _F9_VOCAB, 'owner': 0, 'facts': facts,
        'own': {'mode': inputs.get('mode', 'ok')}, 'running': np.zeros((1, 2, 6), dtype=np.int32),
    }}


class F9F10PhaseDTransformRouteTests(_Isolated):
    """F9 & F10: compiled->revision catalog chain (tracker_leaves -> catalog_simulator_revision -> copied_charges),
    nonempty pressured_calls, peer copied_pp_used +1 Sleep Talk slot check, genuine B2 state provisions, and
    nested side_str_species key_projections on real phase_d_transform.history(lines) output."""

    _LINES = (
        '|switch|p1a: Snorlax|Snorlax, L80|100/100',
        '|switch|p2a: Ditto|Ditto, L80|100/100',
        '|-ability|p1a: Snorlax|Pressure',
        '|-transform|p2a: Ditto|p1a: Snorlax',
    )

    def setUp(self):
        super().setUp()
        _F9_SEEN_FACTS_KEYS.clear()
        witness.register_view(SELF, 'same', _same_value)
        witness.register_builder(SELF, 'f9cat', _f9_build_catalog)
        witness.register_builder(SELF, 'f9enc', _f9_build_encode)

    def _spec(self, **overrides):
        spec = {
            'mode': 'internal',
            'fold_callable': SELF_MODULE + '._f9_tracker_leaves',
            'encode_callable': SELF_MODULE + '._f9_tracker_leaves',
            'consumer_callable': SELF_MODULE + '._f9_tracker_leaves',
            'state_slot': None,
            'fold_returns_error': False,
            'consequence_key': 'copied_charges',
            'fold_roles': {},
            'encode_roles': {
                'state': 'dynamic', 'catalog': 'binding', 'vocabulary': 'static',
                'owner': 'dynamic', 'facts': 'dynamic', 'own': 'dynamic', 'running': 'dynamic',
            },
            'decision_paths': (),
            'binding_paths': (('state', 'binding'),),
            'optional_absent_paths': (('state', 'context', 'items', 'knocked'),),
            'holder_binding_kind': 'compiled',
            'revision_extractor': SELF_MODULE + '._f9_catalog_simulator_revision',
            'facts_producer': 'gpu_engine.phase_d_transform.history',
            'key_projections': {
                ('facts', 'borrowed'): 'side_str_species',
                ('facts', 'public'): 'side_str_species',
            },
        }
        spec.update(overrides)
        return spec

    def _run(self, spec=None, *, name='f9_ok.json', compile_extra=None, expected_dec=2, **input_flags):
        from tests import replay_rule_enrolment as table
        inputs = dict(lines=list(self._LINES), **input_flags)
        c_inputs = dict(seed=1, **(compile_extra or {}))
        digest = self.write(name, {'field': 'pressure_extra_pp', 'inputs': inputs, 'compile_inputs': c_inputs})
        saved = dict(table.WIRE_ROUTE_ROWS)
        table.WIRE_ROUTE_ROWS[('pressure_extra_pp', SELF)] = spec or self._spec()
        try:
            witness.wire_fold_witness(
                SELF, upstream=SELF, upstream_callable=SELF_MODULE + '._f9_copied_charges',
                field='pressure_extra_pp', view='same', rules_kwarg='simulator_revision',
                binding_kind='revision', route_mode=True,
                build_binding='f9cat', build_encode='f9enc',
                scenario=name, sha256=digest,
                expected={rr.CHAMPION_REVISION: {'copied_charges': 1},
                          rr.SUCCESSOR_REVISION: {'copied_charges': expected_dec}},
            )(lambda self: None)(self)
        finally:
            table.WIRE_ROUTE_ROWS.clear()
            table.WIRE_ROUTE_ROWS.update(saved)

    def test_f9_f10_compiled_to_revision_chain_with_real_history_passes_untouched_tuple_keys(self):
        self._run()
        self.assertEqual(len(_F9_SEEN_FACTS_KEYS), 2)
        for borrowed_keys, public_keys in _F9_SEEN_FACTS_KEYS:
            self.assertIn(('p2', 'ditto'), borrowed_keys)
            self.assertIn(('p1', 'snorlax'), public_keys)

    def test_f9_wrong_catalog_holder_and_disconnected_or_substituted_revision_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'mixed or wrong-revision rule alias'):
            self._run(name='f9_wcat.json', compile_extra={'wrong_cat_on_dec': True})
        with self.assertRaisesRegex(witness.WitnessError, 'disconnected call or substituted revision'):
            self._run(name='f9_before.json', mode='call_before_ext')
        with self.assertRaisesRegex(witness.WitnessError, 'did not extract revision via .* on the authenticated catalog'):
            self._run(name='f9_wcext.json', mode='wrong_cat_ext')
        with self.assertRaisesRegex(witness.WitnessError, 'disconnected call or substituted revision'):
            self._run(name='f9_subst.json', mode='subst_rev')
        with self.assertRaisesRegex(witness.WitnessError, 'wrong revision binding'):
            self._run(name='f9_substr.json', mode='substr_rev')

    def test_f9_empty_pressured_calls_and_bad_slot_deltas_are_refused(self):
        with self.assertRaisesRegex(witness.WitnessError, 'empty pressured_calls'):
            self._run(name='f9_emptypc.json', mode='empty_pc')
        with self.assertRaisesRegex(witness.WitnessError, r'must change by \+1 in exactly one Sleep Talk slot'):
            self._run(name='f9_d2.json', mode='delta_two', expected_dec=3)
        with self.assertRaisesRegex(witness.WitnessError, r'must change by \+1 in exactly one Sleep Talk slot'):
            self._run(name='f9_peer.json', mode='other_peer_slot')
        with self.assertRaisesRegex(witness.WitnessError, 'owner copied_pp_used slots changed'):
            self._run(name='f9_owner.json', mode='owner_slot')

    def test_f9_holder_binding_kind_restricted_to_copied_charges_and_revision_not_loosened(self):
        bad_row = {
            'mode': 'pair', 'fold_callable': SELF_MODULE + '._v12_pair_fold_chunk',
            'encode_callable': SELF_MODULE + '._v12_pair_encode',
            'consumer_callable': SELF_MODULE + '._v12_pair_project_opponent',
            'state_slot': 'state', 'consequence_key': 'known_item',
            'fold_roles': {'state': 'dynamic', 'chunk': 'dynamic', 'catalog': 'binding'},
            'encode_roles': {'state': 'dynamic', 'own': 'dynamic', 'catalog': 'binding',
                             'observer_sides': 'dynamic', 'tables': 'static'},
            'decision_paths': (('state', 'context', 'items', 'removed'),),
            'binding_paths': (), 'optional_absent_paths': (),
            'holder_binding_kind': 'compiled', 'revision_extractor': SELF_MODULE + '._f9_catalog_simulator_revision',
        }
        with self.assertRaisesRegex(witness.WitnessError, 'pinned exclusively to the copied_charges row'):
            witness._validate_route_roles(bad_row, _v12_pair_fold_chunk, _v12_pair_encode, SELF)
        with self.assertRaisesRegex(witness.WitnessError, 'holder_binding_kind must be'):
            witness._validate_route_roles(self._spec(holder_binding_kind='record'),
                                          _f9_tracker_leaves, _f9_tracker_leaves, SELF)
        # Plain 'revision' binding without holder_binding_kind still refuses a CompiledRules holder.
        from gpu_engine import replay_rules_device as rd
        with self.assertRaisesRegex(witness.WitnessError, 'mixed or wrong-revision rule alias'):
            witness._authenticate_binding_holder(
                {'rules': rd.compiled(rr.described_rules(rr.CHAMPION_REVISION))},
                rr.CHAMPION_REVISION, 'revision', SELF)

    def test_f10_nested_key_projection_boundaries_and_facts_provenance(self):
        with self.assertRaisesRegex(
            witness.WitnessError,
            r"^builtins\.tuple \('p1', 'snorlax'\) is not an admitted mapping key \(str, int or bool\) "
            r"\(see the admission and equality grammar in replay_rule_witness\)$",
        ):
            self._run(name='f10_unpin.json', unpinned_tuple_key=True)
        with self.assertRaisesRegex(
            witness.WitnessError,
            r'^tests/test_gpu_engine_replay_rule_enrolment\.py:facts_actual:\(\'facts\', \'borrowed\'\): '
            r'invalid side 0 in key \(0, \'snorlax\'\) \(expected "p1" or "p2"\)$',
        ):
            self._run(name='f10_badk.json', bad_borrowed_key=True)
        with self.assertRaisesRegex(witness.WitnessError, 'an unrelated dynamic input or slot changed'):
            self._run(name='f10_diff.json', unrelated_facts_diff=True)
        with self.assertRaisesRegex(witness.WitnessError, 'fabricated facts without running'):
            self._run(name='f10_fab.json', fabricate_facts=True)
        with self.assertRaisesRegex(witness.WitnessError, 'facts do not match .* output'):
            self._run(name='f10_tamper.json', tamper_facts=True)
        with self.assertRaisesRegex(witness.WitnessError, 'malformed or wildcard key_projection path'):
            witness._validate_route_roles(self._spec(key_projections={('facts', '*'): 'side_str_species'}),
                                          _f9_tracker_leaves, _f9_tracker_leaves, SELF)
        with self.assertRaisesRegex(witness.WitnessError, 'must target a dynamic encode parameter'):
            witness._validate_route_roles(self._spec(key_projections={('vocabulary', 'moves'): 'side_str_species'}),
                                          _f9_tracker_leaves, _f9_tracker_leaves, SELF)


class RealProductionObjectWitnessTests(_Isolated):
    """Drives each new witness decorator kind on real production objects (v4_encoder.State, CompiledRules,
    batched JAX bindings, hooks.Context, trackers.Trackers/readout/PublicView, showdown.parse_showdown_replay,
    and reference_sleep.condition_sleep)."""

    def test_real_wire_route_with_v4_encoder_state_batched_jax_binding_and_pair_fold(self):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        witness.register_view(SELF, 'same', _same_value)
        witness.register_builder(SELF, 'rcat', _real_v4_catalog)
        witness.register_builder(SELF, 'rfold', _real_v4_build_fold)
        witness.register_builder(SELF, 'renc', _real_v4_build_encode)
        spec = {
            'mode': 'pair', 'fold_returns_error': True, 'state_slot': 'state', 'consequence_key': 'known_item',
            'fold_callable': SELF_MODULE + '._real_v4_fold_chunk',
            'encode_callable': SELF_MODULE + '._real_v4_encode',
            'consumer_callable': SELF_MODULE + '._real_v4_project_opponent',
            'fold_roles': {'state': 'dynamic', 'chunk': 'dynamic', 'catalog': 'binding'},
            'encode_roles': {'state': 'dynamic', 'own': 'dynamic', 'catalog': 'binding',
                             'observer_sides': 'dynamic', 'tables': 'static'},
            'decision_paths': (('state', 'context', 'items', 'removed'), ('state', 'context', 'items', 'current')),
            'binding_paths': (('state', 'binding'), ('own', 'binding')),
            'optional_absent_paths': (('state', 'context', 'items', 'knocked'),),
        }
        sha = self.write('real_v4.json', {
            'field': 'knocked_off_item', 'compile_inputs': {'cfg': ['v4', 1]},
            'inputs': {'chunks': [{'arrive': False}, {'arrive': True}]},
        })
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', {('knocked_off_item', SELF): spec}):
            witness.wire_fold_witness(
                SELF, upstream=SELF, upstream_callable=SELF_MODULE + '._v12_item_strip_rule',
                field='knocked_off_item', view='same', route_mode=True, binding_kind='compiled',
                build_binding='rcat', build_fold='rfold', build_encode='renc',
                scenario='real_v4.json', sha256=sha,
                expected={rr.CHAMPION_REVISION: {'known_item': 1}, rr.SUCCESSOR_REVISION: {'known_item': 0}},
            )(lambda self: None)(self)
        bad_sha = self.write('real_v4_badrow.json', {
            'field': 'knocked_off_item', 'compile_inputs': {'cfg': ['v4', 1]},
            'inputs': {'chunks': [{'arrive': False}, {'arrive': True}], 'bad_binding_row': True},
        })
        with mock.patch.object(table, 'WIRE_ROUTE_ROWS', {('knocked_off_item', SELF): spec}), \
                self.assertRaisesRegex(witness.WitnessError, 'namespace binding'):
            witness.wire_fold_witness(
                SELF, upstream=SELF, upstream_callable=SELF_MODULE + '._v12_item_strip_rule',
                field='knocked_off_item', view='same', route_mode=True, binding_kind='compiled',
                build_binding='rcat', build_fold='rfold', build_encode='renc',
                scenario='real_v4_badrow.json', sha256=bad_sha,
                expected={rr.CHAMPION_REVISION: {'known_item': 1}, rr.SUCCESSOR_REVISION: {'known_item': 0}},
            )(lambda self: None)(self)

    def test_real_engine_global_with_hooks_context_trackers_and_readout(self):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        witness.register_view(SELF, 'same', _same_value)
        witness.register_builder(SELF, 'reg_up', _real_eg_build_up)
        witness.register_builder(SELF, 'reg_ro', _real_eg_build_readout)
        witness.register_builder(SELF, 'reg_site', _real_eg_build_site)
        spec = {
            'upstream': SELF,
            'upstream_callable': SELF_MODULE + '._real_eg_install',
            'readout_callable': 'gpu_engine.engine_device_trackers.readout',
            'encode_callable': SELF_MODULE + '._real_eg_encode',
            'trackers_attr': 'trackers',
            'possession_path': ('item_removed',),
            'present_path': ('present',),
            'revealed_item_path': ('shown_item',),
            'carry_slot': 'public',
            'static_site_params': ('tables',),
        }
        sha = self.write('real_eg.json', {
            'field': 'knocked_off_item', 'actor': 'p2', 'member': 'Snorlax', 'decision_boundary': 't4',
            'inputs': {'slot': 0},
            'records': {
                rr.CHAMPION_REVISION: {'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                                       'possession': {'item_removed': False, 'item_held': 1}},
                rr.SUCCESSOR_REVISION: {'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                                        'possession': {'item_removed': True, 'item_held': 0}},
            },
        })
        with mock.patch.object(table, 'ENGINE_GLOBAL_ROWS', {('knocked_off_item', SELF): spec}), \
                mock.patch.object(rr, 'ENGINE_REVISION', rr.SUCCESSOR_REVISION):
            witness.engine_global_fold_witness(
                SELF, field='knocked_off_item', scenario='real_eg.json', sha256=sha,
                build_upstream='reg_up', build_readout_inputs='reg_ro', build_site_inputs='reg_site',
                member_slot=(0, 1, 0), view='same',
                december_expected={'item_removed': True, 'item_held': 0, 'revealed_item': 7,
                                   'admitted': True, 'masked': False, 'error': 0},
                control_expected={'item_removed': False, 'item_held': 1, 'revealed_item': 7,
                                  'admitted': True, 'masked': False, 'error': 0},
            )(lambda self: None)(self)

    def test_real_revision_invariant_projection_with_showdown_replay_parser(self):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        site = 'src/pokezero/showdown.py'
        witness.register_builder(site, 'rsd', _real_showdown_build)
        witness.register_view(site, 'rsd_v', _real_showdown_view)
        lines = [
            '|switch|p1a: Snorlax|Snorlax, L75, M|100/100',
            '|switch|p2a: Zapdos|Zapdos, L75|100/100',
            '|turn|1',
            '|move|p1a: Snorlax|Rest|p1a: Snorlax',
            '|-status|p1a: Snorlax|slp|[from] move: Rest',
            '|turn|2',
            '|cant|p1a: Snorlax|slp',
            '|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax',
            '|turn|3',
            '|switch|p1a: Blissey|Blissey, L75, F|100/100',
            '|turn|4',
            '|switch|p1a: Snorlax|Snorlax, L75, M|100/100 slp',
            '|cant|p1a: Snorlax|slp',
            '|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax',
        ]
        ctrl_lines = lines + ['|turn|5', '|cant|p1a: Snorlax|slp', '|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax']
        sha = self.write('real_sd.json', {
            'field': 'sleep_skipped_time_refund',
            'records': {
                rr.CHAMPION_REVISION: {
                    'provenance': dict(PROVENANCE, revision=rr.CHAMPION_REVISION),
                    'sleeper': 'p1:snorlax', 'departure': True, 'reentry': True,
                    'public_chronology': lines, 'hidden': {'time': 2, 'skippedTime': 1}, 'inputs': {'lines': lines},
                },
                rr.SUCCESSOR_REVISION: {
                    'provenance': dict(PROVENANCE, revision=rr.SUCCESSOR_REVISION),
                    'sleeper': 'p1:snorlax', 'departure': True, 'reentry': True,
                    'public_chronology': lines, 'hidden': {'time': 3, 'skippedTime': 0}, 'inputs': {'lines': lines},
                },
            },
        })
        csha = self.write('real_sd_c.json', {
            'field': 'sleep_skipped_time_refund',
            'control': {'provenance': PROVENANCE, 'inputs': {'lines': ctrl_lines}},
        })
        with mock.patch.object(table, 'REVISION_INVARIANT_PROJECTION_ROWS', (('sleep_skipped_time_refund', site),)):
            witness.revision_invariant_projection_witness(
                site, field='sleep_skipped_time_refund', callable='pokezero.showdown.parse_showdown_replay',
                scenario='real_sd.json', sha256=sha, build='rsd', view='rsd_v',
                expected={'counts': 2, 'skipped': 1, 'refunded': 1, 'pending': False},
                control='real_sd_c.json', control_sha256=csha,
                control_expected={'counts': 3, 'skipped': 2, 'refunded': 1, 'pending': False},
            )(lambda self: None)(self)

    def test_real_april_only_guarded_with_reference_sleep_condition_sleep(self):
        from unittest import mock
        from tests import replay_rule_enrolment as table
        site = 'src/pokezero/mcts_eval/reference_sleep.py'
        witness.register_builder(site, 'rag', _real_sleep_build)
        witness.register_view(site, 'rag_v', _v12_guarded_project_restored)
        cases = {
            opt: {combo: {'hypotheses': ['p1:snorlax']} for combo, _, _ in witness.APRIL_GUARDED_COMBINATIONS}
            for opt in witness.APRIL_GUARDED_OPT_INS
        }
        sha = self.write('real_ag.json', {'field': 'sleep_skipped_time_refund', 'provenance': PROVENANCE, 'cases': cases})
        ref = {opt: {
            'server_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep server revision mismatch'},
            'source_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep source revision mismatch'},
            'both_mismatch': {'raises': 'builtins.ValueError', 'match': 'reference sleep server revision mismatch'},
        } for opt in witness.APRIL_GUARDED_OPT_INS}
        with mock.patch.object(table, 'APRIL_ONLY_GUARDED_ROWS', (('sleep_skipped_time_refund', site),)), \
                mock.patch.object(witness, 'APRIL_GUARDED_TARGETS', {}):
            witness.april_only_guarded_witness(
                site, field='sleep_skipped_time_refund',
                site_callable='pokezero.mcts_eval.reference_sleep.condition_sleep',
                route_callable=SELF_MODULE + '._real_sleep_factory',
                materialization_callable=SELF_MODULE + '._v12_materialize',
                guard_callable=SELF_MODULE + '._v12_guard',
                restoration_callables=(SELF_MODULE + '._v12_restore',),
                proposal_callable=SELF_MODULE + '._real_sleep_joint_proposal',
                opt_ins=witness.APRIL_GUARDED_OPT_INS, scenario='real_ag.json', sha256=sha,
                build='rag', view='rag_v',
                april_expected={
                    'reference_rest_sleep': {'kind': 'rest', 'sleeper': 'Snorlax', 'time': 2},
                    'reference_joint_sleep': {'kind': 'joint', 'assignments': [
                        {'sleeper': 'p1:snorlax', 'time': 3, 'skippedTime': 0}]},
                },
                refusals=ref,
            )(lambda self: None)(self)


def _direct_static_upstream(species_catalog, vocabulary, *, simulator_revision):
    # Mimics public_sleep.compile_sleep(species_catalog, vocabulary, simulator_revision=...):
    # reads MappingProxyType ids on real PublicSpeciesCatalog.
    base = species_catalog.ids['snorlax'] + len(vocabulary['species'])
    return base + (1 if simulator_revision == rr.SUCCESSOR_REVISION else 0)


def _direct_static_site(source, abilities, moves, *, sleep_tables, mutate_static=False):
    if mutate_static:
        abilities['mutated'] = True
    return {'context_code': int(sleep_tables) + int(source.ids['snorlax']) + int(moves['rules'].revision != rr.CHAMPION_REVISION)}


_DIRECT_STATIC_HOLD = {}


def _direct_build_static(inputs):
    from types import MappingProxyType
    from gpu_engine import replay_rules_device as rd
    from gpu_engine.public_team import PublicSpeciesCatalog
    if 'species' not in _DIRECT_STATIC_HOLD:
        _DIRECT_STATIC_HOLD['species'] = PublicSpeciesCatalog(
            names=('', 'Snorlax'), ids=MappingProxyType({'snorlax': 1}), device=None)
        _DIRECT_STATIC_HOLD['abilities'] = {'pressure': 1}
    if inputs.get('misclassify_rules_as_static'):
        return {'upstream': {'species_catalog': _DIRECT_STATIC_HOLD['species'],
                             'vocabulary': {'species': ('Snorlax',)}},
                'site': {'source': _DIRECT_STATIC_HOLD['species'],
                         'abilities': {'rules': rd.compiled(rr.described_rules(rr.CHAMPION_REVISION))}}}
    if inputs.get('unpinned_static_param'):
        return {'upstream': {'species_catalog': _DIRECT_STATIC_HOLD['species'],
                             'vocabulary': {'species': ('Snorlax',)}},
                'site': {'source': _DIRECT_STATIC_HOLD['species'], 'not_pinned': {'x': 1}}}
    return {'upstream': {'species_catalog': _DIRECT_STATIC_HOLD['species'],
                         'vocabulary': {'species': ('Snorlax',)}},
            'site': {'source': _DIRECT_STATIC_HOLD['species'],
                     'abilities': _DIRECT_STATIC_HOLD['abilities']}}


def _direct_build_binding(inputs, compiled_binding):
    return {'moves': {'rules': compiled_binding}}


def _direct_entry_upstream(source, species, abilities, *, rules):
    return int(species.ids['snorlax']) + (1 if rules.entry_ability_after_hazard_ko != rr.described_rules(rr.CHAMPION_REVISION).entry_ability_after_hazard_ko else 0)


def _direct_entry_site(source, abilities, items, moves, sleep_tables, *, switch_tables):
    st_rules = sleep_tables.rules if hasattr(sleep_tables, 'rules') else sleep_tables['rules']
    if st_rules is not moves['rules']:
        raise ValueError('sleep_tables.rules must match moves.device.rules')
    return {'entry_code': int(switch_tables) + int(items.ids['leftovers'])
            + int(st_rules.revision != rr.CHAMPION_REVISION)}


def _build_real_catalog_bundle():
    """Build real SourceTables, CategoryVocabulary, AbilityCatalog, PublicSpeciesCatalog, and ItemCatalog through
    production compile_* functions so preflight samples work identically on main and on the integrated stack."""
    from types import MappingProxyType
    import jax.numpy as jnp
    from gpu_engine import public_abilities, public_belief, public_items, public_team
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import ShowdownDex, SpeciesInfo
    cat_vocab = CategoryVocabulary(tokens=(
        'species:snorlax', 'species:ditto', 'type:normal', 'status:none', 'status:slp',
        'belief:possible_item:leftovers', 'belief:possible_item:choiceband',
        'belief:possible_ability:pressure', 'belief:possible_ability:immunity',
    ))
    word_a = jnp.asarray([1, 2, 3, 4, 5, 6, 7, 8], dtype=jnp.uint32)
    src = public_belief.SourceTables(
        source_hash='a' * 64,
        species_names=('', 'Snorlax', 'Ditto'),
        species_ids=MappingProxyType({'snorlax': 1, 'ditto': 2}),
        predicate_ids=MappingProxyType({
            ('item', 'leftovers'): 1, ('item', 'choiceband'): 2,
            ('ability', 'pressure'): 3, ('ability', 'immunity'): 4,
        }),
        variants=((),),
        device=public_belief.DeviceTables(
            jnp.zeros((3, 2), jnp.uint32), jnp.zeros((3, 3, 2), jnp.uint32),
            jnp.ones((3, 1), bool), word_a,
        ),
    )
    dex = ShowdownDex(
        moves={},
        species={
            'snorlax': SpeciesInfo('snorlax', 'Snorlax', ('Normal',), {'hp': 160, 'atk': 110, 'def': 65, 'spa': 65, 'spd': 110, 'spe': 30}),
            'ditto': SpeciesInfo('ditto', 'Ditto', ('Normal',), {'hp': 48, 'atk': 48, 'def': 48, 'spa': 48, 'spd': 48, 'spe': 48}),
        },
        type_chart={},
    )
    ab_cat = public_abilities.compile_abilities(src, cat_vocab, ability_names=('pressure', 'immunity'))
    sp_cat = public_team.compile_species(src, dex, cat_vocab, ab_cat)
    item_cat = public_items.compile_items(src, cat_vocab, item_names=('leftovers', 'choiceband'))
    return src, cat_vocab, ab_cat, sp_cat, item_cat


def _compile_sleep_tables_for_tree(species_cat, cat_vocab, compiled_binding):
    """Build SleepTables through production public_sleep.compile_sleep on whichever tree is checked out:
    on the integrated stack (5-field SleepTables), returns the unmodified production SleepTables carrying
    .rules=CompiledRules; on main before part 2 lands (4-field SleepTables), pairs it with compiled_binding."""
    import inspect
    from gpu_engine import public_sleep
    if 'simulator_revision' in inspect.signature(public_sleep.compile_sleep).parameters:
        return public_sleep.compile_sleep(species_cat, cat_vocab, simulator_revision=compiled_binding.revision)
    return {'tables': public_sleep.compile_sleep(species_cat, cat_vocab), 'rules': compiled_binding}


def _direct_entry_build_static(inputs):
    if 'entry_static' not in _DIRECT_STATIC_HOLD:
        _DIRECT_STATIC_HOLD['entry_static'] = _build_real_catalog_bundle()
    src, _, ab_cat, sp_cat, item_cat = _DIRECT_STATIC_HOLD['entry_static']
    return {'upstream': {'source': src, 'species': sp_cat, 'abilities': ab_cat},
            'site': {'source': src, 'abilities': ab_cat, 'items': item_cat}}


def _direct_entry_build_binding(inputs, compiled_binding):
    from gpu_engine import replay_rules_device as rd
    if 'entry_static' not in _DIRECT_STATIC_HOLD:
        _DIRECT_STATIC_HOLD['entry_static'] = _build_real_catalog_bundle()
    _, cat_vocab, _, sp_cat, _ = _DIRECT_STATIC_HOLD['entry_static']
    other_rev = rr.SUCCESSOR_REVISION if compiled_binding.revision == rr.CHAMPION_REVISION else rr.CHAMPION_REVISION
    other_compiled = rd.compiled(rr.described_rules(other_rev))
    sleep_rules = other_compiled if inputs.get('mix_sleep_rules') else compiled_binding
    moves_rules = other_compiled if inputs.get('mix_moves_rules') else compiled_binding
    st_holder = _compile_sleep_tables_for_tree(sp_cat, cat_vocab, sleep_rules)
    return {'moves': {'rules': moves_rules}, 'sleep_tables': st_holder}


class ClosedInventoryPreflightTests(_Isolated):
    """Required mechanical preflight over EVERY row of EVERY closed witness inventory on real production inputs:
    exact roster coverage, decorator-time freezing + execution-time copy/canonicalisation/static/binding/proxy/swap
    checks across both revisions, zero execution credit, and all required negative controls."""

    def _real_samples(self):
        import copy
        from types import MappingProxyType
        import jax.numpy as jnp
        import numpy as np
        from gpu_engine import (
            device_public_worlds, engine_device_public_hooks as hooks,
            engine_device_trackers as trackers_mod, phase_d_transform as pdt,
            public_abilities, public_belief, public_items, public_sleep, public_team,
            replay_rules_device as rd, v4_encoder,
        )
        from pokezero import showdown as sd
        from pokezero.category_vocab import CategoryVocabulary
        from pokezero.v5_contract import DecisionAddress
        rev_a, rev_b = rr.DESCRIBED_REVISIONS
        comp_a = rd.compiled(rr.described_rules(rev_a))
        comp_b = rd.compiled(rr.described_rules(rev_b))
        word_a = jnp.asarray([1, 2, 3, 4, 5, 6, 7, 8], dtype=jnp.uint32)
        word_b = jnp.asarray([9, 2, 3, 4, 5, 6, 7, 8], dtype=jnp.uint32)
        cat_a = {'rules': comp_a, 'binding': word_a, 'config': {'v': 4}}
        cat_b = {'rules': comp_b, 'binding': word_b, 'config': {'v': 4}}
        # Real SourceTables, AbilityCatalog, PublicSpeciesCatalog, ItemCatalog, and SleepTables built through
        # production compile_* functions (works on both main and the integrated stack's 5-field SleepTables).
        compiled_source, cat_vocab, ability_cat, species_cat, item_cat = _build_real_catalog_bundle()
        sleep_bind_a = _compile_sleep_tables_for_tree(species_cat, cat_vocab, comp_a)
        sleep_bind_b = _compile_sleep_tables_for_tree(species_cat, cat_vocab, comp_b)
        vocab = {'species': ('Snorlax', 'Ditto'), 'moves': ('sleeptalk', 'bodyslam'), 'abilities': ('pressure', 'immunity')}
        # Real v4_encoder.State with batched (2, 8) JAX binding and April-only knocked=None.
        st_a = v4_encoder.State(
            cursor=jnp.zeros((2,), jnp.int32),
            beliefs=jnp.zeros((2,), jnp.int32),
            mons=jnp.zeros((2,), jnp.int32),
            context={'items': {'removed': jnp.asarray([False, False]),
                               'current': jnp.asarray([1, 1], jnp.int32), 'knocked': None}},
            binding=jnp.stack([word_a, word_a], axis=0),
        )
        st_b = v4_encoder.State(
            cursor=jnp.zeros((2,), jnp.int32),
            beliefs=jnp.zeros((2,), jnp.int32),
            mons=jnp.zeros((2,), jnp.int32),
            context={'items': {'removed': jnp.asarray([True, False]),
                               'current': jnp.asarray([0, 1], jnp.int32),
                               'knocked': jnp.asarray([True, False])}},
            binding=jnp.stack([word_b, word_b], axis=0),
        )
        own_a = {'binding': jnp.stack([word_a, word_a], axis=0), 'hp': jnp.ones((2,), jnp.int32)}
        own_b = {'binding': jnp.stack([word_b, word_b], axis=0), 'hp': jnp.ones((2,), jnp.int32)}
        # Real phase_d_transform.history(lines) output with (side, species) tuple keys.
        lines = (
            '|switch|p1a: Snorlax|Snorlax, L80|100/100',
            '|switch|p2a: Ditto|Ditto, L80|100/100',
            '|-ability|p1a: Snorlax|Pressure',
            '|-transform|p2a: Ditto|p1a: Snorlax',
        )
        facts = pdt.history(lines)
        # Real device_public_worlds.Root with MappingProxyType own/view (distinct instances per build).
        def mk_root(count, skipped):
            return _f6_make_root(count, skipped)
        # Real engine_device_public_hooks.Context and engine_device_trackers.Trackers with JAX bool leaves.
        eg_ctx = _real_eg_build_up({})['args'][0]
        eg_tables = {'species': ('Snorlax',)}
        # Real showdown replay lines + reference_sleep input data.
        replay_lines = ['|player|p1|A', '|player|p2|B', '|switch|p1a: Snorlax|Snorlax, L80|100/100', '|turn|1']
        _ = sd.parse_showdown_replay(replay_lines)

        v4_entry = {
            'decorator_data': {'site': 'gpu_engine/v4_encoder.py', 'scenario': 's.json', 'sha256': '0' * 64,
                               'binding_kind': 'compiled', 'route_mode': True},
            'revisions': {
                rev_a: {'binding': {'catalog': ('compiled', cat_a)},
                        'dynamic': {'state': st_a, 'own': own_a, 'observer_sides': jnp.asarray([0, 1], jnp.int32),
                                    'set_posterior': jnp.ones((2, 2), jnp.float32)}},
                rev_b: {'binding': {'catalog': ('compiled', cat_b)},
                        'dynamic': {'state': st_b, 'own': own_b, 'observer_sides': jnp.asarray([0, 1], jnp.int32),
                                    'set_posterior': jnp.ones((2, 2), jnp.float32)}},
            },
        }
        pbf_entry = dict(v4_entry, decorator_data=dict(v4_entry['decorator_data'], site='gpu_engine/public_belief_features.py'))
        pdt_entry = {
            'decorator_data': {'site': 'gpu_engine/phase_d_transform.py', 'scenario': 's.json', 'sha256': '0' * 64,
                               'binding_kind': 'revision', 'route_mode': True},
            'revisions': {
                rev_a: {'binding': {'catalog': ('compiled', cat_a)}, 'static': {'vocabulary': vocab},
                        'dynamic': {'state': st_a, 'owner': 0, 'facts': copy.deepcopy(facts),
                                    'own': {'active': 0}, 'running': np.zeros((1, 2, 6), dtype=np.int32)}},
                rev_b: {'binding': {'catalog': ('compiled', cat_b)}, 'static': {'vocabulary': vocab},
                        'dynamic': {'state': st_b, 'owner': 0, 'facts': copy.deepcopy(facts),
                                    'own': {'active': 0}, 'running': np.zeros((1, 2, 6), dtype=np.int32)}},
            },
        }
        pcr_entry = {
            'decorator_data': {'site': 'gpu_engine/phase_d_constructor_rules.py', 'scenario': 's.json', 'sha256': '0' * 64,
                               'binding_kind': 'revision', 'route_mode': True},
            'revisions': {
                rev_a: {'binding': {'simulator_revision': ('revision', rev_a)}, 'static': {'metadata': vocab},
                        'fresh_roots': {'detached': (mk_root(1, 1), mk_root(1, 1))},
                        'dynamic': {'physical': {'turn': 4}, 'sleepers': [[0, 'snorlax']],
                                    'origins': {('p1', 'snorlax'): {'rest': True, 'refunded': 0, 'skipped': 1, 'pending': False}},
                                    'base_abilities': {(0, 'snorlax'): 'immunity'}, 'diagnostics': None}},
                rev_b: {'binding': {'simulator_revision': ('revision', rev_b)}, 'static': {'metadata': vocab},
                        'fresh_roots': {'detached': (mk_root(0, 0), mk_root(0, 0))},
                        'dynamic': {'physical': {'turn': 4}, 'sleepers': [[0, 'snorlax']],
                                    'origins': {('p1', 'snorlax'): {'rest': True, 'refunded': 1, 'skipped': 0, 'pending': False}},
                                    'base_abilities': {(0, 'snorlax'): 'immunity'}, 'diagnostics': None}},
            },
        }
        pc_direct_sleep = {
            'decorator_data': {'site': 'gpu_engine/public_context.py', 'build_static': 's', 'build_binding': 'b',
                               'scenario': 's.json', 'sha256': '0' * 64, 'binding_kind': 'revision'},
            'revisions': {
                rev_a: {'static': {'species_catalog': species_cat, 'source': compiled_source, 'abilities': ability_cat,
                                   'items': item_cat, 'vocabulary': vocab},
                        'binding': {'moves': ('compiled', cat_a)}, 'dynamic': {'args': ()}},
                rev_b: {'static': {'species_catalog': species_cat, 'source': compiled_source, 'abilities': ability_cat,
                                   'items': item_cat, 'vocabulary': vocab},
                        'binding': {'moves': ('compiled', cat_b)}, 'dynamic': {'args': ()}},
            },
        }
        pc_direct_entry = {
            'decorator_data': {'site': 'gpu_engine/public_context.py', 'build_static': 's', 'build_binding': 'b',
                               'scenario': 's.json', 'sha256': '0' * 64, 'binding_kind': 'record'},
            'revisions': {
                rev_a: {'static': {'source': compiled_source, 'species': species_cat, 'abilities': ability_cat,
                                   'items': item_cat},
                        'binding': {'moves': ('compiled', cat_a), 'sleep_tables': ('compiled', sleep_bind_a)},
                        'dynamic': {'args': ()}},
                rev_b: {'static': {'source': compiled_source, 'species': species_cat, 'abilities': ability_cat,
                                   'items': item_cat},
                        'binding': {'moves': ('compiled', cat_b), 'sleep_tables': ('compiled', sleep_bind_b)},
                        'dynamic': {'args': ()}},
            },
        }
        pc_direct_knock = {
            'decorator_data': {'site': 'gpu_engine/public_context.py', 'build_static': 's', 'build_binding': 'b',
                               'scenario': 's.json', 'sha256': '0' * 64, 'binding_kind': 'record'},
            'revisions': {
                rev_a: {'static': {'source': compiled_source, 'abilities': ability_cat, 'items': item_cat,
                                   'vocabulary': vocab},
                        'binding': {'moves': ('compiled', cat_a)}, 'dynamic': {'args': ()}},
                rev_b: {'static': {'source': compiled_source, 'abilities': ability_cat, 'items': item_cat,
                                   'vocabulary': vocab},
                        'binding': {'moves': ('compiled', cat_b)}, 'dynamic': {'args': ()}},
            },
        }
        eg_entry = {
            'decorator_data': {'site': 'gpu_engine/engine_device_observation.py', 'scenario': 's.json', 'sha256': '0' * 64,
                               'member_slot': (0, 1, 0)},
            'revisions': {
                rev_a: {'static': {'tables': eg_tables}, 'dynamic': {'trackers': eg_ctx.trackers, 'observer_sides': np.array([0])}},
                rev_b: {'static': {'tables': eg_tables}, 'dynamic': {'trackers': eg_ctx.trackers, 'observer_sides': np.array([0])}},
            },
        }
        proj_entry = {
            'decorator_data': {'site': 'src/pokezero/showdown.py', 'scenario': 's.json', 'sha256': '0' * 64},
            'revisions': {
                rev_a: {'dynamic': {'lines': replay_lines}},
                rev_b: {'dynamic': {'lines': replay_lines}},
            },
        }
        ag_entry = {
            'decorator_data': {'site': 'src/pokezero/mcts_eval/reference_sleep.py', 'scenario': 's.json', 'sha256': '0' * 64,
                               'opt_ins': witness.APRIL_GUARDED_OPT_INS},
            'revisions': {
                rev_a: {'dynamic': {'hypotheses': ('Snorlax',)}},
                rev_b: {'dynamic': {'hypotheses': ('Snorlax',)}},
            },
        }
        truant_entry = {
            'decorator_data': {'site': 'gpu_engine/phase_d_protocol_world.py', 'scenario': 's.json', 'sha256': '0' * 64,
                               'build': 'b'},
            'revisions': {
                rev_a: {'binding': {'rules': ('record', rr.described_rules(rev_a))}, 'dynamic': {'turn': 2}},
                rev_b: {'binding': {'rules': ('record', rr.described_rules(rev_b))}, 'dynamic': {'turn': 2}},
            },
        }
        inv_pw = {
            'decorator_data': {'site': 'gpu_engine/phase_d_protocol_world.py', 'scenario': 's.json', 'sha256': '0' * 64},
            'revisions': {
                rev_a: {'dynamic': {'source_hp': np.array([0, 100], dtype=np.int32)}},
                rev_b: {'dynamic': {'source_hp': np.array([0, 100], dtype=np.int32)}},
            },
        }
        inv_hooks = {
            'decorator_data': {'site': 'gpu_engine/engine_device_public_hooks.py', 'scenario': 's.json', 'sha256': '0' * 64},
            'revisions': {
                rev_a: {'dynamic': {'attract': np.array([False, False], dtype=np.bool_)}},
                rev_b: {'dynamic': {'attract': np.array([False, False], dtype=np.bool_)}},
            },
        }
        return {
            ('WIRE_ROUTE_ROWS', 'knocked_off_item', 'gpu_engine/public_belief_features.py'): pbf_entry,
            ('WIRE_ROUTE_ROWS', 'knocked_off_item', 'gpu_engine/v4_encoder.py'): v4_entry,
            ('WIRE_ROUTE_ROWS', 'pressure_extra_pp', 'gpu_engine/phase_d_transform.py'): pdt_entry,
            ('WIRE_ROUTE_ROWS', 'sleep_skipped_time_refund', 'gpu_engine/phase_d_constructor_rules.py'): pcr_entry,
            ('WIRE_DIRECT_SPECS', 'sleep_skipped_time_refund', 'gpu_engine/public_context.py'): pc_direct_sleep,
            ('WIRE_DIRECT_SPECS', 'entry_ability_after_hazard_ko', 'gpu_engine/public_context.py'): pc_direct_entry,
            ('WIRE_DIRECT_SPECS', 'knocked_off_item', 'gpu_engine/public_context.py'): pc_direct_knock,
            ('ENGINE_GLOBAL_ROWS', 'knocked_off_item', 'gpu_engine/engine_device_observation.py'): eg_entry,
            ('REVISION_INVARIANT_PROJECTION_ROWS', 'sleep_skipped_time_refund', 'src/pokezero/showdown.py'): proj_entry,
            ('APRIL_ONLY_GUARDED_ROWS', 'sleep_skipped_time_refund', 'src/pokezero/mcts_eval/reference_sleep.py'): ag_entry,
            ('RAISING_WIRE_ROWS', 'truant_state', 'gpu_engine/phase_d_protocol_world.py'): truant_entry,
            ('CLOSED_UPSTREAM_REFUSAL_ROWS', 'truant_state', 'gpu_engine/phase_d_protocol_world.py'): truant_entry,
            ('REVISION_INVARIANT_ROWS', 'hazard_ko_source_cleanup', 'gpu_engine/phase_d_protocol_world.py'): inv_pw,
            ('REVISION_INVARIANT_ROWS', 'hazard_ko_source_cleanup', 'gpu_engine/engine_device_public_hooks.py'): inv_hooks,
        }

    def test_preflight_all_closed_inventory_rows_with_real_production_objects(self):
        before_exec = set(witness.EXECUTED)
        before_wrappers = list(witness._WRAPPERS)
        samples = self._real_samples()
        self.assertEqual(frozenset(samples), witness.closed_inventory_roster())
        failures = witness.preflight_closed_inventories(samples)
        self.assertEqual(failures, {})
        # Preflight earns ZERO execution credit.
        self.assertEqual(set(witness.EXECUTED), before_exec)
        self.assertEqual(list(witness._WRAPPERS), before_wrappers)

    def test_preflight_requires_exact_roster_coverage_and_earns_no_execution_credit(self):
        samples = self._real_samples()
        one_key = next(iter(samples))
        missing = {k: v for k, v in samples.items() if k != one_key}
        with self.assertRaisesRegex(witness.WitnessError, 'preflight roster mismatch'):
            witness.preflight_closed_inventories(missing)
        extra = {**samples, ('WIRE_DIRECT_SPECS', 'truant_state', 'gpu_engine/other.py'): samples[one_key]}
        with self.assertRaisesRegex(witness.WitnessError, 'preflight roster mismatch'):
            witness.preflight_closed_inventories(extra)

    def test_preflight_catches_unpinned_proxy_at_decorator_and_execution_time(self):
        from types import MappingProxyType
        samples = self._real_samples()
        row = ('WIRE_DIRECT_SPECS', 'sleep_skipped_time_refund', 'gpu_engine/public_context.py')
        samples[row]['decorator_data']['kwargs'] = {'species_catalog': MappingProxyType({'snorlax': 1})}
        samples[row]['revisions'][rr.CHAMPION_REVISION]['dynamic']['leak'] = MappingProxyType({'a': 1})
        failures = witness.preflight_closed_inventories(samples)
        self.assertIn((row, 'decorator', 'kwargs', ()), failures)
        self.assertIn((row, f'deepcopy:{rr.CHAMPION_REVISION[:8]}', 'leak', ()), failures)

    def test_preflight_catches_substituted_static_object_across_revisions(self):
        from types import MappingProxyType
        from gpu_engine.public_team import PublicSpeciesCatalog
        samples = self._real_samples()
        row = ('WIRE_DIRECT_SPECS', 'sleep_skipped_time_refund', 'gpu_engine/public_context.py')
        samples[row]['revisions'][rr.SUCCESSOR_REVISION]['static']['species_catalog'] = PublicSpeciesCatalog(
            names=('', 'Snorlax', 'Ditto'), ids=MappingProxyType({'snorlax': 1, 'ditto': 2}), device=None)
        failures = witness.preflight_closed_inventories(samples)
        self.assertIn((row, 'static:cross_revision', 'species_catalog', ()), failures)

    def test_preflight_catches_mutated_static_object(self):
        samples = self._real_samples()
        row = ('WIRE_ROUTE_ROWS', 'pressure_extra_pp', 'gpu_engine/phase_d_transform.py')
        vocab = samples[row]['revisions'][rr.CHAMPION_REVISION]['static']['vocabulary']
        samples[row]['post_hook'] = lambda: vocab.update({'tampered': True})
        failures = witness.preflight_closed_inventories(samples)
        self.assertIn((row, 'static:post_check', 'vocabulary', ()), failures)

    def test_preflight_catches_revision_bearing_holder_misclassified_as_static(self):
        from gpu_engine import replay_rules_device as rd
        samples = self._real_samples()
        row = ('WIRE_DIRECT_SPECS', 'sleep_skipped_time_refund', 'gpu_engine/public_context.py')
        bad_moves = {'rules': rd.compiled(rr.described_rules(rr.CHAMPION_REVISION))}
        samples[row]['revisions'][rr.CHAMPION_REVISION]['static']['moves'] = bad_moves
        samples[row]['revisions'][rr.SUCCESSOR_REVISION]['static']['moves'] = bad_moves
        failures = witness.preflight_closed_inventories(samples)
        self.assertIn((row, f'static:{rr.CHAMPION_REVISION[:8]}', 'moves', ()), failures)
        self.assertIn('revision-bearing holder cannot be classified as static',
                      failures[(row, f'static:{rr.CHAMPION_REVISION[:8]}', 'moves', ())])

    def test_direct_wire_fold_static_and_binding_builders_and_negatives(self):
        from types import MappingProxyType
        from tests import replay_rule_enrolment as table
        _DIRECT_STATIC_HOLD.clear()
        witness.register_view(SELF, 'same', _same_value)
        witness.register_builder(SELF, 'd_static', _direct_build_static)
        witness.register_builder(SELF, 'd_bind', _direct_build_binding)
        digest = self.write('dir_ok.json', {'field': 'sleep_skipped_time_refund', 'inputs': {'x': 1}})
        saved = dict(table.WIRE_DIRECT_SPECS)
        table.WIRE_DIRECT_SPECS[('sleep_skipped_time_refund', SELF)] = {
            'upstream_static_params': ('species_catalog', 'vocabulary'),
            'site_static_params': ('source', 'abilities'),
            'site_binding_params': ('moves',),
            'proxy_paths': (), 'key_projections': {},
        }
        try:
            # Positive control: real PublicSpeciesCatalog (MappingProxyType) as STATIC + CompiledRules holder as BINDING.
            witness.wire_fold_witness(
                SELF, callable=SELF_MODULE + '._direct_static_site',
                upstream=SELF, upstream_callable=SELF_MODULE + '._direct_static_upstream',
                field='sleep_skipped_time_refund', decision='sleep_tables', view='same',
                rules_kwarg='simulator_revision', binding_kind='revision',
                build_static='d_static', build_binding='d_bind', scenario='dir_ok.json', sha256=digest,
                expected={rr.CHAMPION_REVISION: {'context_code': 3}, rr.SUCCESSOR_REVISION: {'context_code': 5}},
            )(lambda self: None)(self)
            # Negative: unpinned MappingProxyType passed directly in decorator kwargs refuses at freeze time.
            with self.assertRaisesRegex(witness.WitnessError, 'unpinned MappingProxyType'):
                witness.wire_fold_witness(
                    SELF, callable=SELF_MODULE + '._direct_static_site',
                    upstream=SELF, upstream_callable=SELF_MODULE + '._direct_static_upstream',
                    field='sleep_skipped_time_refund', decision='sleep_tables', view='same',
                    rules_kwarg='simulator_revision', binding_kind='revision',
                    upstream_kwargs={'species_catalog': MappingProxyType({'snorlax': 1})},
                    expected={rr.CHAMPION_REVISION: {'context_code': 3}, rr.SUCCESSOR_REVISION: {'context_code': 5}},
                )
            # Negative: revision-bearing holder misclassified as static refuses by name.
            d_bad = self.write('dir_bad_static.json',
                               {'field': 'sleep_skipped_time_refund', 'inputs': {'misclassify_rules_as_static': True}})
            with self.assertRaisesRegex(witness.WitnessError, 'revision-bearing holder cannot be classified as static'):
                witness.wire_fold_witness(
                    SELF, callable=SELF_MODULE + '._direct_static_site',
                    upstream=SELF, upstream_callable=SELF_MODULE + '._direct_static_upstream',
                    field='sleep_skipped_time_refund', decision='sleep_tables', view='same',
                    rules_kwarg='simulator_revision', binding_kind='revision',
                    build_static='d_static', build_binding='d_bind', scenario='dir_bad_static.json', sha256=d_bad,
                    expected={rr.CHAMPION_REVISION: {'context_code': 3}, rr.SUCCESSOR_REVISION: {'context_code': 5}},
                )(lambda self: None)(self)
            # Negative: unpinned static parameter refuses by name.
            d_unp = self.write('dir_unp.json',
                               {'field': 'sleep_skipped_time_refund', 'inputs': {'unpinned_static_param': True}})
            with self.assertRaisesRegex(witness.WitnessError, 'not pinned in WIRE_DIRECT_SPECS'):
                witness.wire_fold_witness(
                    SELF, callable=SELF_MODULE + '._direct_static_site',
                    upstream=SELF, upstream_callable=SELF_MODULE + '._direct_static_upstream',
                    field='sleep_skipped_time_refund', decision='sleep_tables', view='same',
                    rules_kwarg='simulator_revision', binding_kind='revision',
                    build_static='d_static', build_binding='d_bind', scenario='dir_unp.json', sha256=d_unp,
                    expected={rr.CHAMPION_REVISION: {'context_code': 3}, rr.SUCCESSOR_REVISION: {'context_code': 5}},
                )(lambda self: None)(self)
            # Negative: mutated static parameter refuses by name.
            with self.assertRaisesRegex(witness.WitnessError, 'static site parameter .* was mutated in place'):
                witness.wire_fold_witness(
                    SELF, callable=SELF_MODULE + '._direct_static_site',
                    upstream=SELF, upstream_callable=SELF_MODULE + '._direct_static_upstream',
                    field='sleep_skipped_time_refund', decision='sleep_tables', view='same',
                    rules_kwarg='simulator_revision', binding_kind='revision',
                    kwargs={'mutate_static': True},
                    build_static='d_static', build_binding='d_bind', scenario='dir_ok.json', sha256=digest,
                    expected={rr.CHAMPION_REVISION: {'context_code': 3}, rr.SUCCESSOR_REVISION: {'context_code': 5}},
                )(lambda self: None)(self)
            # Negative: unlisted row cannot use build_static.
            del table.WIRE_DIRECT_SPECS[('sleep_skipped_time_refund', SELF)]
            with self.assertRaisesRegex(witness.WitnessError, 'allowed only for a row in WIRE_DIRECT_SPECS'):
                witness.wire_fold_witness(
                    SELF, callable=SELF_MODULE + '._direct_static_site',
                    upstream=SELF, upstream_callable=SELF_MODULE + '._direct_static_upstream',
                    field='sleep_skipped_time_refund', decision='sleep_tables', view='same',
                    rules_kwarg='simulator_revision', binding_kind='revision',
                    build_static='d_static', build_binding='d_bind', scenario='dir_ok.json', sha256=digest,
                    expected={rr.CHAMPION_REVISION: {'context_code': 3}, rr.SUCCESSOR_REVISION: {'context_code': 5}},
                )(lambda self: None)(self)
        finally:
            table.WIRE_DIRECT_SPECS.clear()
            table.WIRE_DIRECT_SPECS.update(saved)

    def test_item_catalog_static_regression_guard_across_revisions(self):
        # Regression guard: ItemCatalog built from identical non-rule inputs under April vs December has an identical
        # complete structural snapshot and holds zero rule aliases; same-object and mutation checks are retained.
        from types import MappingProxyType
        import jax.numpy as jnp
        from gpu_engine import public_belief, public_items
        from pokezero.category_vocab import CategoryVocabulary
        src = public_belief.SourceTables(
            source_hash='a' * 64, species_names=('', 'Snorlax'),
            species_ids=MappingProxyType({'snorlax': 1}),
            predicate_ids=MappingProxyType({('item', 'leftovers'): 1, ('item', 'choiceband'): 2}),
            variants=((),),
            device=public_belief.DeviceTables(
                jnp.zeros((2, 2), jnp.uint32), jnp.zeros((3, 2, 2), jnp.uint32),
                jnp.ones((2, 1), bool), jnp.arange(1, 9, dtype=jnp.uint32)),
        )
        cat_vocab = CategoryVocabulary(tokens=('belief:possible_item:leftovers', 'belief:possible_item:choiceband'))
        # Build under both described revisions' contexts from identical non-rule inputs.
        built = {}
        for r in rr.DESCRIBED_REVISIONS:
            _ = rr.described_rules(r)
            built[r] = public_items.compile_items(src, cat_vocab, item_names=('leftovers', 'choiceband'))
        rev_a, rev_b = rr.DESCRIBED_REVISIONS
        snap_a = witness._validate_static_object(built[rev_a], 'ItemCatalog:april')
        snap_b = witness._validate_static_object(built[rev_b], 'ItemCatalog:december')
        self.assertEqual(snap_a, snap_b)
        self.assertEqual(witness._collect_rule_aliases(built[rev_a]), [])
        self.assertEqual(witness._collect_rule_aliases(built[rev_b]), [])
        # Same-object check still refuses substituting a second ItemCatalog instance across revisions.
        samples = self._real_samples()
        row = ('WIRE_DIRECT_SPECS', 'sleep_skipped_time_refund', 'gpu_engine/public_context.py')
        samples[row]['revisions'][rev_a]['static']['items'] = built[rev_a]
        samples[row]['revisions'][rev_b]['static']['items'] = built[rev_b]
        failures = witness.preflight_closed_inventories(samples)
        self.assertIn((row, 'static:cross_revision', 'items', ()), failures)

    def test_sleep_tables_binding_and_mixed_revision_with_moves_refused(self):
        # sleep_tables on entry_ability_after_hazard_ko is BINDING: matched April/April & December/December pass;
        # mixing sleep_tables of one revision with moves of the other refuses by name in both @wire_fold_witness
        # and preflight_closed_inventories; misclassifying SleepTables(rules=...) as STATIC refuses by name.
        from tests import replay_rule_enrolment as table
        _DIRECT_STATIC_HOLD.clear()
        witness.register_view(SELF, 'same', _same_value)
        witness.register_builder(SELF, 'e_static', _direct_entry_build_static)
        witness.register_builder(SELF, 'e_bind', _direct_entry_build_binding)
        saved = dict(table.WIRE_DIRECT_SPECS)
        table.WIRE_DIRECT_SPECS[('entry_ability_after_hazard_ko', SELF)] = {
            'upstream_static_params': ('source', 'species', 'abilities'),
            'site_static_params': ('source', 'abilities', 'items'),
            'site_binding_params': ('moves', 'sleep_tables'),
            'proxy_paths': (), 'key_projections': {},
        }
        try:
            d_ok = self.write('e_ok.json', {'field': 'entry_ability_after_hazard_ko', 'inputs': {'x': 1}})
            witness.wire_fold_witness(
                SELF, callable=SELF_MODULE + '._direct_entry_site',
                upstream=SELF, upstream_callable=SELF_MODULE + '._direct_entry_upstream',
                field='entry_ability_after_hazard_ko', decision='switch_tables', view='same',
                rules_kwarg='rules', binding_kind='record',
                build_static='e_static', build_binding='e_bind', scenario='e_ok.json', sha256=d_ok,
                expected={rr.CHAMPION_REVISION: {'entry_code': 4}, rr.SUCCESSOR_REVISION: {'entry_code': 6}},
            )(lambda self: None)(self)
            # Mixed-revision negative 1: sleep_tables from the opposite revision with moves from the current revision.
            d_ms = self.write('e_ms.json', {'field': 'entry_ability_after_hazard_ko', 'inputs': {'mix_sleep_rules': True}})
            with self.assertRaisesRegex(witness.WitnessError, 'mixed or wrong-revision rule alias on binding object'):
                witness.wire_fold_witness(
                    SELF, callable=SELF_MODULE + '._direct_entry_site',
                    upstream=SELF, upstream_callable=SELF_MODULE + '._direct_entry_upstream',
                    field='entry_ability_after_hazard_ko', decision='switch_tables', view='same',
                    rules_kwarg='rules', binding_kind='record',
                    build_static='e_static', build_binding='e_bind', scenario='e_ms.json', sha256=d_ms,
                    expected={rr.CHAMPION_REVISION: {'entry_code': 4}, rr.SUCCESSOR_REVISION: {'entry_code': 6}},
                )(lambda self: None)(self)
            # Mixed-revision negative 2: moves from the opposite revision with sleep_tables from the current revision.
            d_mm = self.write('e_mm.json', {'field': 'entry_ability_after_hazard_ko', 'inputs': {'mix_moves_rules': True}})
            with self.assertRaisesRegex(witness.WitnessError, 'mixed or wrong-revision rule alias on binding object'):
                witness.wire_fold_witness(
                    SELF, callable=SELF_MODULE + '._direct_entry_site',
                    upstream=SELF, upstream_callable=SELF_MODULE + '._direct_entry_upstream',
                    field='entry_ability_after_hazard_ko', decision='switch_tables', view='same',
                    rules_kwarg='rules', binding_kind='record',
                    build_static='e_static', build_binding='e_bind', scenario='e_mm.json', sha256=d_mm,
                    expected={rr.CHAMPION_REVISION: {'entry_code': 4}, rr.SUCCESSOR_REVISION: {'entry_code': 6}},
                )(lambda self: None)(self)
        finally:
            table.WIRE_DIRECT_SPECS.clear()
            table.WIRE_DIRECT_SPECS.update(saved)
        # Preflight mixed-revision negative & misclassified-as-static negative (run against the restored closed roster).
        samples = self._real_samples()
        row = ('WIRE_DIRECT_SPECS', 'entry_ability_after_hazard_ko', 'gpu_engine/public_context.py')
        rev_a, rev_b = rr.DESCRIBED_REVISIONS
        sleep_b = samples[row]['revisions'][rev_b]['binding']['sleep_tables']
        samples[row]['revisions'][rev_a]['binding']['sleep_tables'] = sleep_b
        failures = witness.preflight_closed_inventories(samples)
        self.assertIn((row, f'binding:{rev_a[:8]}', 'sleep_tables', ()), failures)
        samples2 = self._real_samples()
        samples2[row]['revisions'][rev_a]['static']['sleep_tables'] = sleep_b[1]
        samples2[row]['revisions'][rev_b]['static']['sleep_tables'] = sleep_b[1]
        failures2 = witness.preflight_closed_inventories(samples2)
        self.assertIn((row, f'static:{rev_a[:8]}', 'sleep_tables', ()), failures2)
        self.assertIn('revision-bearing holder cannot be classified as static',
                      failures2[(row, f'static:{rev_a[:8]}', 'sleep_tables', ())])


class DifferenceCensusGuardTests(unittest.TestCase):
    """Kept mechanical census guard: pre-mutation snapshots, pokezero.showdown V4 column names, four closed classes
    (including binding_or_schema), separate output/accumulator sections, and all five required failure modes."""

    def test_pre_mutation_snapshot_and_showdown_column_resolution(self):
        import numpy as np
        from pokezero import showdown as sd
        col = int(sd.v4_numeric_index(sd.NUMERIC_SLEEP_TURNS))
        a = {'_b2_root_inputs': {'numeric_features': np.zeros((23, 132), dtype=np.float32)}}
        b = {'_b2_root_inputs': {'numeric_features': np.zeros((23, 132), dtype=np.float32)}}
        a['_b2_root_inputs']['numeric_features'][2, col] = np.float32(0.2)
        snap_a = witness.snapshot_before_mutation(a)
        snap_b = witness.snapshot_before_mutation(b)
        # Mutating `a` in place after snapshotting cannot hide the pre-mutation difference.
        a['_b2_root_inputs']['numeric_features'][2, col] = np.float32(0.0)
        diffs = witness.diff_structure_snapshots(snap_a, snap_b)
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0]['path'], ('_b2_root_inputs', 'numeric_features'))
        self.assertEqual(diffs[0]['changed_coords'], [(2, col)])
        self.assertEqual(diffs[0]['columns'], {f'2,{col}': 'NUMERIC_SLEEP_TURNS'})
        # Must serialize cleanly with plain json.dumps (no tuple keys, no default=str).
        self.assertIn('NUMERIC_SLEEP_TURNS', json.dumps(diffs))

    def test_census_guard_requires_explicit_projected_view_diffs(self):
        expected_sites = ('site7',)
        admitted = {'site7': {('public_lines', 27): {'class': 'binding_or_schema', 'requires_zero_projected_diffs': True}}}
        missing_proj = {'site7': {'input_diffs': [{'path': ('public_lines', 27), 'kind': 'scalar_diff'}],
                                  'output_diffs': [], 'accumulator_diffs': []}}
        with self.assertRaisesRegex(witness.WitnessError, 'requires an explicit empty projected_view_diffs list'):
            witness.check_difference_census(expected_sites, missing_proj, admitted)

    def test_census_guard_accepts_valid_four_class_census_and_refuses_all_five_failure_modes(self):
        import copy
        expected_sites = ('site1', 'site4', 'site5', 'site7')
        admitted = {
            'site1': {('item_removed',): {'class': 'decision_projection', 'approved_coords': [(0, 1, 0)], 'max_changed_coords': 1}},
            'site4': {('state', 'context', 'items', 'knocked'): {'class': 'binding_or_schema'}},
            'site5': {('detached', 'view', '_b2_root_inputs', 'numeric_features'): {
                'class': 'encoded_copy', 'approved_coords': [(2, 24)], 'max_changed_coords': 1}},
            'site7': {('public_lines', 27): {'class': 'binding_or_schema', 'requires_zero_projected_diffs': True}},
        }
        good = {
            'site1': {'input_diffs': [{'path': ('item_removed',), 'kind': 'array_diff', 'changed_coords': [(0, 1, 0)]}],
                      'output_diffs': [{'path': ('numeric_features',), 'kind': 'array_diff', 'changed_coords': [(0, 7, 120)]}],
                      'accumulator_diffs': []},
            'site4': {'input_diffs': [{'path': ('state', 'context', 'items', 'knocked'), 'kind': 'type_diff'}],
                      'output_diffs': [{'path': ('copied_pp_used',), 'kind': 'array_diff', 'changed_coords': [(0, 1, 0)]}],
                      'accumulator_diffs': []},
            'site5': {'input_diffs': [{'path': ('detached', 'view', '_b2_root_inputs', 'numeric_features'),
                                       'kind': 'array_diff', 'changed_coords': [(2, 24)]}],
                      'output_diffs': [{'path': ('support',), 'kind': 'scalar_diff'}],
                      'accumulator_diffs': [{'path': ('diagnostics', 0), 'kind': 'scalar_diff'}]},
            'site7': {'input_diffs': [{'path': ('public_lines', 27), 'kind': 'scalar_diff'}],
                      'output_diffs': [], 'accumulator_diffs': [], 'projected_view_diffs': []},
        }
        witness.check_difference_census(expected_sites, good, admitted)
        # 1. Missing site
        c_miss = copy.deepcopy(good); del c_miss['site1']
        with self.assertRaisesRegex(witness.WitnessError, 'missing sites'):
            witness.check_difference_census(expected_sites, c_miss, admitted)
        # 2. Worker error
        c_err = copy.deepcopy(good); c_err['site1'] = {'error_rc': 1, 'error': 'boom'}
        with self.assertRaisesRegex(witness.WitnessError, 'worker error on site1'):
            witness.check_difference_census(expected_sites, c_err, admitted)
        # 3. Unexpected differing leaf
        c_unexp = copy.deepcopy(good); c_unexp['site5']['input_diffs'].append({'path': ('detached', 'own', 'hp'), 'kind': 'scalar_diff'})
        with self.assertRaisesRegex(witness.WitnessError, 'unexpected differing leaf'):
            witness.check_difference_census(expected_sites, c_unexp, admitted)
        # 4. Changed array metadata (shape or dtype) on an admitted leaf
        c_meta = copy.deepcopy(good)
        c_meta['site5']['input_diffs'][0] = {'path': ('detached', 'view', '_b2_root_inputs', 'numeric_features'),
                                            'kind': 'array_meta_diff', 'a': 'float32(23, 132)', 'b': 'float64(23, 132)'}
        with self.assertRaisesRegex(witness.WitnessError, 'changed array metadata'):
            witness.check_difference_census(expected_sites, c_meta, admitted)
        # 5. Unapproved coordinate within an admitted leaf
        c_coord = copy.deepcopy(good)
        c_coord['site5']['input_diffs'][0]['changed_coords'] = [(2, 24), (3, 10)]
        with self.assertRaisesRegex(witness.WitnessError, 'unapproved coordinates'):
            witness.check_difference_census(expected_sites, c_coord, admitted)
        # 6. Nonsemantic raw spelling refused when projected_view_diffs is non-empty
        c_raw = copy.deepcopy(good); c_raw['site7']['projected_view_diffs'] = [{'path': ('counts',), 'kind': 'scalar_diff'}]
        with self.assertRaisesRegex(witness.WitnessError, 'requires an explicit empty projected_view_diffs list'):
            witness.check_difference_census(expected_sites, c_raw, admitted)
        # 7. 'unrelated' class refused even if listed
        bad_adm = copy.deepcopy(admitted); bad_adm['site1'][('item_removed',)]['class'] = 'unrelated'
        with self.assertRaisesRegex(witness.WitnessError, 'disallowed class'):
            witness.check_difference_census(expected_sites, good, bad_adm)
        # 8. Separate output/accumulator sections required
        c_sec = copy.deepcopy(good); del c_sec['site5']['accumulator_diffs']
        with self.assertRaisesRegex(witness.WitnessError, 'must classify accumulator_diffs separately'):
            witness.check_difference_census(expected_sites, c_sec, admitted)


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


_BATCH_RECEIPT_SCHEMA = 'pokezero.witness_batch_receipt.v1'


def _encode_marker(value):
    if isinstance(value, tuple):
        return ['__tuple__', [_encode_marker(v) for v in value]]
    if isinstance(value, list):
        return ['__list__', [_encode_marker(v) for v in value]]
    if isinstance(value, dict):
        return ['__dict__', [[k, _encode_marker(v)] for k, v in sorted(value.items())]]
    return value


def _partition_roster_by_module(discovered_ids, max_batch_size=None):
    """Partition discovered witness ids exactly once by module (bounded optionally by max_batch_size)."""
    if max_batch_size is not None and (type(max_batch_size) is not int or max_batch_size < 1):
        raise ValueError(f'max_batch_size must be a positive integer, got {max_batch_size!r}')
    groups = collections.OrderedDict()
    for tid in sorted(discovered_ids):
        parts = tid.rsplit('.', 2)
        mod = parts[0] if len(parts) == 3 else tid
        groups.setdefault(mod, []).append(tid)
    batches = []
    for mod, tids in groups.items():
        if max_batch_size is None:
            batches.append((mod, tids))
        else:
            for start in range(0, len(tids), max_batch_size):
                batches.append((mod, tids[start:start + max_batch_size]))
    flat = [tid for _, batch in batches for tid in batch]
    if len(flat) != len(discovered_ids) or sorted(flat) != sorted(discovered_ids):
        raise AssertionError('roster partition is not an exact once-only cover')
    return batches


def _run_witness_batch_child(receipt_path, nonce, batch_ids):
    """Child entrypoint: execute existing in-process witness.run_roster on assigned ids and write an atomic receipt."""
    assigned = list(batch_ids)
    discovered, succeeded, problems = witness.run_roster(assigned)
    receipt = {
        'schema': _BATCH_RECEIPT_SCHEMA,
        'nonce': nonce,
        'pid': os.getpid(),
        'assigned': assigned,
        'discovered': {tid: _encode_marker(marker) for tid, marker in discovered.items()},
        'succeeded': sorted(succeeded),
        'executed_count': len(succeeded),
        'problems': problems,
    }
    target = Path(receipt_path)
    tmp_path = target.with_name(target.name + f'.tmp.{os.getpid()}')
    tmp_path.write_text(json.dumps(receipt, sort_keys=True))
    os.replace(tmp_path, target)
    ok = (
        not problems
        and len(assigned) > 0
        and sorted(discovered) == sorted(assigned)
        and sorted(succeeded) == sorted(assigned)
    )
    return 0 if ok else 1


def _record_batch_error(problems, tids, message):
    errors = problems.setdefault('errors', {})
    for tid in tids:
        errors.setdefault(tid, message)


def _merge_child_problems(problems, child_problems, allowed_ids):
    if not isinstance(child_problems, dict):
        return set()
    recorded = set()
    for label in ('failures', 'errors', 'skipped', 'expected_failures'):
        entries = child_problems.get(label)
        if isinstance(entries, dict) and entries:
            dest = problems.setdefault(label, {})
            for tid, msg in entries.items():
                dest[tid] = str(msg)[-300:]
                if tid in allowed_ids:
                    recorded.add(tid)
    unexp = child_problems.get('unexpected_successes')
    if isinstance(unexp, list) and unexp:
        dest = set(problems.get('unexpected_successes', ()))
        for tid in unexp:
            dest.add(tid)
            if tid in allowed_ids:
                recorded.add(tid)
        problems['unexpected_successes'] = sorted(dest)
    dups = child_problems.get('duplicates')
    if isinstance(dups, list) and dups:
        problems['duplicates'] = sorted(set(problems.get('duplicates', ())) | set(dups))
        recorded.update(tid for tid in dups if tid in allowed_ids)
    return recorded


def run_roster_isolated(test_ids, *, timeout=900, max_batch_size=None, child_argv_builder=None, env=None,
                        batch_pids=None):
    """Discover the full witness roster in parent, partition once per module, and execute each batch in a fresh
    Python interpreter calling witness.run_roster. Never forks a populated JAX process."""
    listed = list(test_ids)
    problems = {}
    if len(set(listed)) != len(listed):
        problems['duplicates'] = sorted({t for t in listed if listed.count(t) > 1})
    found = witness._discover(sorted(set(listed)))
    discovered = {test_id: marker for test_id, (_, marker) in found.items()}
    if not discovered:
        return discovered, set(), problems
    batches = _partition_roster_by_module(sorted(discovered), max_batch_size=max_batch_size)
    succeeded = set()
    parent_pid = os.getpid()
    run_env = os.environ.copy() if env is None else dict(env)
    with tempfile.TemporaryDirectory(prefix='witness-roster-') as tmp_dir:
        for idx, (_mod, batch_ids) in enumerate(batches):
            nonce = secrets.token_hex(16)
            receipt_path = os.path.join(tmp_dir, f'batch_{idx}.json')
            if child_argv_builder is None:
                argv = [
                    sys.executable, '-B', '-m', 'tests.test_gpu_engine_replay_rule_enrolment',
                    '--run-witness-batch', receipt_path, nonce, *batch_ids,
                ]
            else:
                argv = list(child_argv_builder(receipt_path, nonce, list(batch_ids)))
            try:
                proc = subprocess.run(
                    argv, cwd=str(ROOT), env=run_env, capture_output=True, text=True, timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                _record_batch_error(problems, batch_ids, f'child timed out after {timeout}s')
                continue
            rc = proc.returncode
            stderr_tail = (proc.stderr or proc.stdout or '').strip()[-240:]
            if rc < 0:
                sig = -rc
                _record_batch_error(
                    problems, batch_ids,
                    f'child killed by signal {sig} (exit {128 + sig}): {stderr_tail}' if stderr_tail
                    else f'child killed by signal {sig} (exit {128 + sig})',
                )
                continue
            rec = None
            if os.path.isfile(receipt_path):
                try:
                    rec = json.loads(Path(receipt_path).read_text())
                except (OSError, ValueError):
                    rec = None
            if rc != 0:
                covered = set()
                if isinstance(rec, dict) and rec.get('nonce') == nonce and isinstance(rec.get('problems'), dict):
                    covered = _merge_child_problems(problems, rec['problems'], set(batch_ids))
                missing = [tid for tid in batch_ids if tid not in covered]
                if missing:
                    msg = f'child exited {rc}: {stderr_tail}' if stderr_tail else f'child exited {rc}'
                    _record_batch_error(problems, missing, msg)
                continue
            if not isinstance(rec, dict):
                _record_batch_error(problems, batch_ids, 'missing or malformed child receipt')
                continue
            if rec.get('schema') != _BATCH_RECEIPT_SCHEMA:
                _record_batch_error(problems, batch_ids, f"invalid child receipt schema {rec.get('schema')!r}")
                continue
            if rec.get('nonce') != nonce:
                _record_batch_error(problems, batch_ids, 'stale or mismatched child receipt nonce')
                continue
            child_pid = rec.get('pid')
            if type(child_pid) is not int or child_pid <= 0 or child_pid == parent_pid:
                _record_batch_error(problems, batch_ids, f'invalid child pid {child_pid!r}')
                continue
            if batch_pids is not None:
                batch_pids.append(child_pid)
            if rec.get('assigned') != list(batch_ids):
                _record_batch_error(problems, batch_ids, 'child receipt assigned ids mismatch')
                continue
            child_problems = rec.get('problems')
            if not isinstance(child_problems, dict) or child_problems:
                covered = _merge_child_problems(problems, child_problems, set(batch_ids)) if isinstance(child_problems, dict) else set()
                remaining = [tid for tid in batch_ids if tid not in covered]
                if remaining:
                    _record_batch_error(problems, remaining, 'child exited 0 with non-empty problems')
                continue
            child_disc = rec.get('discovered')
            child_succ = rec.get('succeeded')
            exec_count = rec.get('executed_count')
            if not isinstance(child_disc, dict) or not isinstance(child_succ, list):
                _record_batch_error(problems, batch_ids, 'malformed child receipt discovery or succeeded fields')
                continue
            if len(child_succ) != len(set(child_succ)):
                _record_batch_error(problems, batch_ids, 'duplicate witness ids in child receipt')
                continue
            expected_set = set(batch_ids)
            if set(child_disc) != expected_set or not set(child_succ).issubset(expected_set):
                _record_batch_error(problems, batch_ids, 'child receipt reported wrong or extra witness ids')
                continue
            if type(exec_count) is not int or exec_count <= 0 or exec_count != len(batch_ids):
                _record_batch_error(
                    problems, batch_ids,
                    f'child exited 0 with invalid executed_count={exec_count!r} (expected {len(batch_ids)})',
                )
                continue
            batch_ok = True
            for tid in batch_ids:
                if child_disc.get(tid) != _encode_marker(discovered[tid]):
                    _record_batch_error(problems, [tid], 'child receipt marker mismatch')
                    batch_ok = False
                elif tid not in child_succ:
                    _record_batch_error(problems, [tid], 'child exited 0 without valid witness credit')
                    batch_ok = False
            if batch_ok:
                succeeded.update(batch_ids)
    return discovered, succeeded, problems


class IsolatedRosterExecutionTests(unittest.TestCase):
    """Verify serial child-process isolation, receipt binding, and refusal of every child failure mode."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='isolated-roster-test-')
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        sys.path.insert(0, str(self.tmp_dir))
        self.addCleanup(lambda: sys.path.remove(str(self.tmp_dir)) if str(self.tmp_dir) in sys.path else None)
        self._loaded_mods = []
        self.addCleanup(self._cleanup_mods)

    def _cleanup_mods(self):
        for name in self._loaded_mods:
            sys.modules.pop(name, None)

    def _env_with_tmp(self):
        env = os.environ.copy()
        existing = env.get('PYTHONPATH', '')
        parts = [str(self.tmp_dir), str(ROOT / 'src'), str(ROOT), str(ROOT / 'tests')]
        if existing:
            parts.append(existing)
        env['PYTHONPATH'] = os.pathsep.join(parts)
        return env

    def _write_good_witness_module(self, mod_name, method_names):
        import hashlib
        scen_dir = self.tmp_dir / f'scen_{mod_name}'
        scen_dir.mkdir(exist_ok=True)
        rev = rr.ENGINE_REVISION
        val = getattr(rr.engine_rules(), FIELD)
        def write_scen(fname, count, queued, log):
            text = json.dumps({
                'field': FIELD, 'value': val, 'revision': rev,
                'provenance': dict(PROVENANCE, revision=rev),
                'inputs': {'args': [count]}, 'log': log, 'outcome': {'queued': queued},
            }, sort_keys=True)
            (scen_dir / fname).write_text(text)
            return hashlib.sha256(text.encode()).hexdigest()
        w_sha = write_scen('witness.json', 2, True, ['|replace|p2a'])
        c_sha = write_scen('control.json', 0, False, ['|switch|p2a'])
        methods = '\n'.join(
            f"""    @witness.kernel_witness(
        FIELD, scenario='witness.json', sha256={w_sha!r},
        runner='run', observe='obs', activation='fires',
    )
    def {m}(self):
        raise RuntimeError('decorated body must never run')"""
            for m in method_names
        )
        src = f"""from pathlib import Path
import unittest
from pokezero import replay_rules as rr
from tests import replay_rule_enrolment as table, replay_rule_witness as witness
from tests import test_gpu_engine_replay_rule_enrolment as enrol

FIELD = enrol.FIELD

class GoodFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_sdir = witness.SCENARIO_DIR
        cls._orig_sroot = witness.SOURCE_ROOT
        cls._orig_kw = dict(table.KERNEL_WITNESSES)
        cls._orig_reg = (dict(witness._BINDINGS), dict(witness._NAME_KIND))
        witness.SCENARIO_DIR = Path({str(scen_dir)!r})
        witness.SOURCE_ROOT = Path({str(scen_dir)!r})
        table.KERNEL_WITNESSES[FIELD] = ('witness.json', {w_sha!r}, getattr(rr.engine_rules(), FIELD))
        witness._BINDINGS.clear(); witness._NAME_KIND.clear()
        witness.register_activation(FIELD, 'fires', enrol._fires, activating='witness.json', activating_sha256={w_sha!r}, inactive='control.json', inactive_sha256={c_sha!r})
        witness.register_runner(FIELD, 'run', enrol._witness_runner)
        witness.register_observation(FIELD, 'obs', enrol._witness_observe, keys=('queued',), control='control.json', control_sha256={c_sha!r})

    @classmethod
    def tearDownClass(cls):
        witness.SCENARIO_DIR = cls._orig_sdir
        witness.SOURCE_ROOT = cls._orig_sroot
        table.KERNEL_WITNESSES.clear(); table.KERNEL_WITNESSES.update(cls._orig_kw)
        witness._BINDINGS.clear(); witness._BINDINGS.update(cls._orig_reg[0])
        witness._NAME_KIND.clear(); witness._NAME_KIND.update(cls._orig_reg[1])

{methods}
"""
        (self.tmp_dir / f'{mod_name}.py').write_text(src)
        self._loaded_mods.append(mod_name)
        return [f'{mod_name}.GoodFixture.{m}' for m in method_names]

    def _write_misbehaving_witness_module(self, mod_name, method_name, setup_body):
        src = f"""import os, signal, sys, time, unittest
from tests import replay_rule_witness as witness
from tests import test_gpu_engine_replay_rule_enrolment as enrol

class BadFixture(unittest.TestCase):
    def setUp(self):
{textwrap.indent(setup_body, '        ')}

    @witness.revision_invariant_witness(
        enrol.SELF, callable=enrol.SELF_MODULE + '._bind_source',
        scenario='missing.json', sha256='0' * 64, build='b', view='v',
        expected=[1], control='missing.json', control_sha256='0' * 64, control_expected=[2],
    )
    def {method_name}(self):
        raise RuntimeError('decorated body must never run')

    def test_undecorated(self):
        pass
"""
        (self.tmp_dir / f'{mod_name}.py').write_text(src)
        self._loaded_mods.append(mod_name)
        return f'{mod_name}.BadFixture.{method_name}', f'{mod_name}.BadFixture.test_undecorated'

    def test_positive_multi_module_isolation_and_sub_batch_splitting(self):
        ids_a = self._write_good_witness_module('_iso_good_a', ['test_one', 'test_two'])
        ids_b = self._write_good_witness_module('_iso_good_b', ['test_three'])
        all_ids = ids_a + ids_b
        pids = []
        discovered, succeeded, problems = run_roster_isolated(all_ids, env=self._env_with_tmp(), batch_pids=pids)
        self.assertEqual(problems, {})
        self.assertEqual(sorted(discovered), sorted(all_ids))
        self.assertEqual(sorted(succeeded), sorted(all_ids))
        self.assertEqual(len(pids), 2)
        self.assertTrue(all(p != os.getpid() for p in pids))
        self.assertEqual(len(set(pids)), 2)

        split_pids = []
        d2, s2, p2 = run_roster_isolated(all_ids, max_batch_size=1, env=self._env_with_tmp(), batch_pids=split_pids)
        self.assertEqual((p2, sorted(d2), sorted(s2)), ({}, sorted(all_ids), sorted(all_ids)))
        self.assertEqual(len(split_pids), 3)
        self.assertEqual(len(set(split_pids)), 3)

    def test_duplicates_and_undecorated_ids_are_refused(self):
        ids = self._write_good_witness_module('_iso_dup', ['test_dup'])
        _, undec = self._write_misbehaving_witness_module('_iso_undec', 'test_marked', 'pass')
        discovered, succeeded, problems = run_roster_isolated([ids[0], ids[0], undec], env=self._env_with_tmp())
        self.assertEqual(problems, {'duplicates': [ids[0]]})
        self.assertEqual(sorted(discovered), [ids[0]])
        self.assertEqual(succeeded, {ids[0]})
        self.assertNotIn(undec, discovered)
        self.assertNotIn(undec, succeeded)

    def test_actual_child_abort_kill_timeout_skip_and_nonzero_exit_are_refused_by_name(self):
        cases = (
            ('abort', '_iso_abort', 'os.abort()', 'errors', 'signal'),
            ('kill', '_iso_kill', 'os.kill(os.getpid(), signal.SIGKILL)', 'errors', 'signal'),
            ('timeout', '_iso_timeout', 'time.sleep(10)', 'errors', 'timed out'),
            ('skip', '_iso_skip', "self.skipTest('skipped child')", 'skipped', 'skipped child'),
            ('nonzero', '_iso_exit2', 'os._exit(2)', 'errors', 'exited 2'),
            ('exit0_no_receipt', '_iso_exit0', 'os._exit(0)', 'errors', 'missing or malformed'),
        )
        for name, mod, body, bucket, snippet in cases:
            with self.subTest(case=name):
                tid, _ = self._write_misbehaving_witness_module(mod, 'test_case', body)
                discovered, succeeded, problems = run_roster_isolated(
                    [tid], timeout=1.0 if name == 'timeout' else 30.0, env=self._env_with_tmp(),
                )
                self.assertEqual(sorted(discovered), [tid])
                self.assertEqual(succeeded, set())
                self.assertIn(bucket, problems)
                self.assertIn(tid, problems[bucket])
                self.assertIn(snippet, problems[bucket][tid])

    def test_exit_zero_child_without_valid_credit_and_corrupted_receipts_are_refused_by_name(self):
        tid, _ = self._write_misbehaving_witness_module('_iso_corrupt', 'test_case', 'pass')
        found = witness._discover([tid])
        valid_marker = _encode_marker(found[tid][1])

        def fake_child(writer_code):
            def build(receipt_path, nonce, batch_ids):
                return [sys.executable, '-B', '-c', writer_code, receipt_path, nonce, json.dumps(batch_ids), json.dumps(valid_marker)]
            return build

        common = (
            "import json, os, sys; rp, nonce, bids, mk = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), json.loads(sys.argv[4]); "
            "tid = bids[0]; "
            "rec = {'schema': 'pokezero.witness_batch_receipt.v1', 'nonce': nonce, 'pid': os.getpid(), 'assigned': bids, "
            "'discovered': {tid: mk}, 'succeeded': [tid], 'executed_count': 1, 'problems': {}}; "
        )
        cases = (
            ('missing_receipt', "import sys; sys.exit(0)", 'missing or malformed'),
            ('malformed_json', common + "open(rp, 'w').write('{not-json')", 'missing or malformed'),
            ('wrong_schema', common + "rec['schema'] = 'wrong'; open(rp, 'w').write(json.dumps(rec))", 'schema'),
            ('stale_nonce', common + "rec['nonce'] = '0' * 32; open(rp, 'w').write(json.dumps(rec))", 'nonce'),
            ('same_pid', common + f"rec['pid'] = {os.getpid()}; open(rp, 'w').write(json.dumps(rec))", 'pid'),
            ('wrong_id', common + "rec['discovered'] = {'other.T.test_x': mk}; rec['succeeded'] = ['other.T.test_x']; open(rp, 'w').write(json.dumps(rec))", 'wrong or extra'),
            ('duplicate_succeeded', common + "rec['succeeded'] = [tid, tid]; open(rp, 'w').write(json.dumps(rec))", 'duplicate'),
            ('zero_case', common + "rec['succeeded'] = []; rec['executed_count'] = 0; open(rp, 'w').write(json.dumps(rec))", 'executed_count=0'),
            ('exit_zero_without_credit', common + "rec['succeeded'] = []; open(rp, 'w').write(json.dumps(rec))", 'without valid witness credit'),
            ('wrong_marker', common + "rec['discovered'][tid] = ['kernel', ['other', 'x.json']]; open(rp, 'w').write(json.dumps(rec))", 'marker mismatch'),
            ('nonzero_problems_exit0', common + "rec['problems'] = {'errors': {tid: 'boom'}}; open(rp, 'w').write(json.dumps(rec))", 'boom'),
        )
        for name, code, snippet in cases:
            with self.subTest(case=name):
                discovered, succeeded, problems = run_roster_isolated(
                    [tid], child_argv_builder=fake_child(code), env=self._env_with_tmp(),
                )
                self.assertEqual(sorted(discovered), [tid])
                self.assertEqual(succeeded, set())
                self.assertIn('errors', problems)
                self.assertIn(tid, problems['errors'])
                self.assertIn(snippet, problems['errors'][tid])


def load_tests(loader, standard_tests, pattern):
    """The component runner discovers tests/ with tests/ as the top-level directory, so it imports this file under its
    bare name. Every identity here (SELF_MODULE, the witness ids, callables resolved through SELF_MODULE) is the
    canonical tests.-qualified one, so a bare copy returns the canonical module's tests: one module object, under the
    name its assertions use. Imported canonically, it returns its own tests unchanged."""
    if __name__ == SELF_MODULE:
        return standard_tests
    import importlib
    return loader.loadTestsFromModule(importlib.import_module(SELF_MODULE))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--report':
        report(sys.argv[2])
    elif len(sys.argv) >= 5 and sys.argv[1] == '--run-witness-batch':
        sys.exit(_run_witness_batch_child(sys.argv[2], sys.argv[3], sys.argv[4:]))
    else:
        unittest.main()
