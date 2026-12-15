"""A2 source guard, re-simulation evaluation (schema v3).

Every expected assignment is played by the bound December simulator from its branch script and ends in exactly one
of three outcomes:

``REACHED``
    the script's positive semantic witness holds over the simulator's own trace (``a2_source_guard_scripts.reach``),
    and the battle is bound to its census rows (R1). Both real readers are then compared on every boundary, every own
    member and every real slot.
``IMPOSSIBLE``
    removed only by a registered impossibility whose proof names the exact assignment identities.
``NOT_REACHED`` / ``ERROR``
    named, kept in the receipt, and refusing qualification (``REFUSE_NOT_REACHED``, ``REFUSE_EXECUTION_ERROR``).
    A failed setup is fixed by another setup in the script, never excluded.

The attempt loop (setups x seeds) is driven only by the reach predicate. A reader mismatch never causes a retry or a
reclassification: readers run after an assignment is REACHED, on that one battle.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import re
import secrets
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from gpu_engine import a2_source_guard_scripts as S
from gpu_engine import a2_source_guard_sim as SIM

SCHEMA = 'pokezero.a2.source_guard.v3'
WITNESS_SCHEMA = 'pokezero.a2.source_guard_witnesses.v1'
IDENTITY_SCHEMA = 'pokezero.a2.source_guard_identity.v2'
READERS = ('own_moves', 'wire')
CHUNK = 960
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.resolve()
WITNESSES = HERE / 'a2_source_guard_witnesses.json'
_HEX40 = re.compile(r'^[0-9a-f]{40}$')
_HEX64 = re.compile(r'^[0-9a-f]{64}$')


def _sha(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _id(value: Any) -> str:
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def canonical_label(label: str) -> str:
    """A reader's move label as a canonical real move id: typed Hidden Power stays typed; Return and Frustration lose
    their power suffix."""
    move = _id(label)
    m = re.fullmatch(r'(return|frustration)\d*', move)
    return m.group(1) if m else move


def assignment_key(template: str, assignment: Sequence[tuple]) -> str:
    return template + '|' + ('-' if not assignment else ','.join(f'{r}={v}' + (f':{m}' if m else '') for r, v, m in assignment))


# ------------------------------------------------------------------------------------------------ execution
def execute(units: Sequence[tuple], rows_by_vid: Mapping, facts: Mapping, simulate: Callable, on_reached: Callable,
            log: Callable = lambda *a: None, scripts: Mapping | None = None) -> dict:
    """Play every unit (template, assignment) until REACHED or the script's attempts are spent.

    ``on_reached([(index, job, result), ...])`` is called once per chunk with that chunk's REACHED units (the reader
    comparison) and returns one record per unit, stored as the unit's ``compare``. Returns {index: outcome record}."""
    scripts = S.SCRIPTS if scripts is None else scripts
    started = time.time()
    outcomes, attempt = {}, {i: 0 for i in range(len(units))}
    pending = list(range(len(units)))
    budget = S.SETUPS * SIM.SEED_BUDGET
    round_ = 0
    while pending:
        round_ += 1
        for start in range(0, len(pending), CHUNK):
            chunk = pending[start:start + CHUNK]
            jobs, index = [], []
            for i in chunk:
                template, assignment = units[i]
                try:
                    job = S.instantiate(scripts[template], assignment, rows_by_vid, facts, attempt=attempt[i])
                except (S.ScriptError, KeyError) as error:
                    outcomes[i] = {'outcome': 'ERROR', 'reason': f'script: {error}', 'attempts': attempt[i]}
                    continue
                job['id'] = f'{i}:{attempt[i]}'
                jobs.append(job)
                index.append(i)
            try:
                results = simulate(jobs) if jobs else []
            except Exception as error:   # noqa: BLE001 - a driver failure is an execution error for every job in it
                for i in index:
                    outcomes[i] = {'outcome': 'ERROR', 'reason': f'driver: {type(error).__name__}: {error}'[:500], 'attempts': attempt[i]}
                continue
            reached = []
            for i, job, result in zip(index, jobs, results):
                template = units[i][0]
                if result.get('exception') or result.get('errors'):
                    outcomes[i] = {'outcome': 'ERROR', 'reason': 'simulator: ' + json.dumps(
                        result.get('exception') or result.get('errors'))[:500], 'attempts': attempt[i] + 1, 'seed': job['seed']}
                    continue
                if not result.get('boundaries') or any('truth' not in b for b in result['boundaries']):
                    outcomes[i] = {'outcome': 'ERROR', 'reason': 'missing oracle', 'attempts': attempt[i] + 1}
                    continue
                problems = S.binding(job, result, rows_by_vid)
                if problems:
                    outcomes[i] = {'outcome': 'ERROR', 'reason': 'binding', 'binding': problems[:10], 'attempts': attempt[i] + 1}
                    continue
                try:
                    verdict = S.reach(scripts[template], job, result, rows_by_vid)
                except SIM.TraceError as error:   # a driver result without a consistent ordered trace
                    outcomes[i] = {'outcome': 'ERROR', 'reason': f'trace: {error}', 'attempts': attempt[i] + 1}
                    continue
                if verdict['reached']:
                    outcomes[i] = {'outcome': 'REACHED', 'attempts': attempt[i] + 1, 'setup': job['setup'],
                                   'seed': job['seed'], 'boundaries': len(result['boundaries']),
                                   'job_sha256': _sha({k: v for k, v in job.items() if k != 'id'}),
                                   'tweaks': result.get('tweaks'), 'recording_sha256': SIM.result_digest(result)}
                    reached.append((i, job, result))
                    continue
                attempt[i] += 1
                if attempt[i] >= budget:
                    outcomes[i] = {'outcome': 'NOT_REACHED', 'attempts': attempt[i], 'failed_step': verdict.get('failed_step'),
                                   'step': verdict.get('step'), 'seed': job['seed'], 'setup': job['setup']}
            if reached:
                for (i, _, _), record in zip(reached, on_reached(reached)):
                    outcomes[i]['compare'] = record
            log(f'round {round_} chunk {start // CHUNK}: {len(jobs)} simulated, {len(reached)} reached '
                f'({time.time() - started:.0f} s)')
        pending = [i for i in pending if i not in outcomes]
        log(f'round {round_}: {len(outcomes)} settled, {len(pending)} pending')
    return outcomes


# ------------------------------------------------------------------------------------------------ R5: real slots
_RECHARGE_MOVES = frozenset(('hyperbeam', 'blastburn', 'frenzyplant', 'hydrocannon'))
_LOCKED_OR_CHARGING_MOVES = frozenset((
    'solarbeam', 'skyattack', 'razorwind', 'skullbash', 'dig', 'fly', 'dive', 'bounce',
    'bide', 'outrage', 'thrash', 'petaldance', 'rollout', 'iceball', 'uproar',
))


def _is_eligible_ppless_request(moves: Sequence[Mapping], truth_current: Sequence) -> bool:
    """Positive eligibility check for the explicit Gen 3 simulator-supported PP-less active request shapes:
    Struggle (every effective slot at 0 PP or disabled), Recharge (a recharge move in effective slots), or a
    locked/charging continuation (that move in effective slots)."""
    if len(moves) != 1 or not isinstance(moves[0], Mapping) or 'pp' in moves[0]:
        return False
    move_id = S._canon(canonical_label(moves[0].get('id', '')))
    if move_id == 'struggle':
        return bool(truth_current) and all(pp == 0 or bool(disabled) for _, pp, _, disabled in truth_current)
    if move_id == 'recharge':
        return any(S._canon(m) in _RECHARGE_MOVES for m, _, _, _ in truth_current)
    if move_id in _LOCKED_OR_CHARGING_MOVES:
        return any(S._canon(m) == move_id for m, _, _, _ in truth_current)
    return False


def effective_request_problems(result: Mapping) -> list:
    """The simulator's own active request against its effective (current) slot truth: ids and PP in slot order.
    Independent of the readers; a disagreement, missing active/truth, wrong slot count, missing PP on a normal
    request, or an ineligible PP-less request refuses (REFUSE_EFFECTIVE_REQUEST)."""
    problems = []
    for index, b in enumerate(result['boundaries']):
        req = b.get('request')
        if not isinstance(req, Mapping):
            problems.append({'boundary': index, 'reason': 'malformed_request'})
            continue
        fs = req.get('forceSwitch')
        has_force_switch = any(fs) if isinstance(fs, (list, tuple)) else bool(fs)
        is_non_active = bool(req.get('wait')) or has_force_switch or bool(req.get('teamPreview'))
        if is_non_active:
            if req.get('active'):
                problems.append({'boundary': index, 'reason': 'non_active_request_carries_active'})
            continue
        active_list = req.get('active')
        if not isinstance(active_list, list) or len(active_list) != 1 or not isinstance(active_list[0], Mapping):
            problems.append({'boundary': index, 'reason': 'missing_active_request'})
            continue
        moves = active_list[0].get('moves')
        if not isinstance(moves, list) or not moves:
            problems.append({'boundary': index, 'reason': 'empty_active_moves'})
            continue
        side_pokemon = (req.get('side') or {}).get('pokemon') or []
        actives = [p for p in side_pokemon if isinstance(p, Mapping) and p.get('active')]
        if len(actives) != 1:
            problems.append({'boundary': index, 'reason': 'missing_active_member' if not actives else 'multiple_active_members'})
            continue
        name = str(actives[0].get('ident', '')).split(':', 1)[-1].strip()
        truth = ((b.get('truth') or {}).get('p1') or {}).get(name)
        if not isinstance(truth, Mapping) or not isinstance(truth.get('current'), list) or not truth['current']:
            problems.append({'boundary': index, 'member': name, 'reason': 'missing_effective_truth'})
            continue
        truth_current = truth['current']
        if any(not isinstance(m, Mapping) or 'pp' not in m for m in moves):
            if _is_eligible_ppless_request(moves, truth_current):
                continue
            problems.append({'boundary': index, 'member': name, 'reason': 'missing_or_ineligible_pp',
                             'request_moves': [m.get('id') if isinstance(m, Mapping) else None for m in moves],
                             'truth': [(S._canon(m), pp, bool(d)) for m, pp, _, d in truth_current]})
            continue
        if any(type(m.get('pp')) is not int for m in moves):
            problems.append({'boundary': index, 'member': name, 'reason': 'malformed_pp_value'})
            continue
        if len(moves) != len(truth_current):
            problems.append({'boundary': index, 'member': name, 'reason': 'slot_count_mismatch',
                             'request_slots': len(moves), 'truth_slots': len(truth_current)})
            continue
        got = [(S._canon(canonical_label(m.get('id', ''))), m['pp']) for m in moves]
        want = [(S._canon(m), pp) for m, pp, _, _ in truth_current]
        if got != want:
            problems.append({'boundary': index, 'member': name, 'reason': 'effective_slot_mismatch',
                             'request': got, 'truth': want})
    return problems


def expected_unit_keys(job: Mapping, result: Mapping, rows_by_vid: Mapping) -> set:
    """The reader keys a REACHED unit must produce: every recorded boundary, both readers, every own member and every
    real move of its census row. Derived from the assignment's census rows (named as the battle names them), not from
    any reader."""
    members = {}
    for spec in list(job['roles'].values()) + list(job['bench']):
        if spec['side'] == 'p1':
            name = result['sets']['p1'][spec['index']]['name']
            members[name.casefold()] = rows_by_vid[spec['variant_id']]['moves']
    return {(b, reader, member, move) for b in range(len(result['boundaries'])) for reader in READERS
            for member, moves in members.items() for move in moves}


class SlotValue(NamedTuple):
    """Expected or observed real-slot value for one reader key."""
    move: str
    pp: int | None
    valid: bool


def compare_readers(job: Mapping, result: Mapping, readers: Mapping[str, Callable], maximum_pp: Callable) -> dict:
    """Both real readers against the base (real-slot) oracle on every boundary and own member: an order-free bijection
    of canonical real move ids (no oracle fill for untyped Hidden Power), then PP and validity per real slot. Rejects
    extra reader members and malformed state or PP vectors by name."""
    observed, observed_values, mismatches, roster, errors = [], [], [], [], []
    for reader_name, reader in readers.items():
        for index, b in enumerate(result['boundaries']):
            prefix = tuple(result['lines'][:b['line'] + 1])
            try:
                states = reader(prefix, b['request'], maximum_pp)
                if not isinstance(states, Mapping):
                    raise TypeError(f'reader returned {type(states).__name__}')
            except Exception as error:   # noqa: BLE001 - a raising reader is a reader error, never a mechanics refusal
                errors.append({'reader': reader_name, 'boundary': index, 'type': type(error).__name__, 'message': str(error)[:300]})
                continue
            expected_members = {name.casefold() for name in b['truth']['p1']}
            for raw_key in sorted(states, key=lambda x: str(x).casefold()):
                norm_key = str(raw_key).casefold()
                if norm_key not in expected_members:
                    extra_state = states[raw_key]
                    extra_labels = (list(extra_state[0])
                                    if isinstance(extra_state, (tuple, list)) and len(extra_state) == 2
                                    and isinstance(extra_state[0], (tuple, list)) else None)
                    roster.append({'reader': reader_name, 'boundary': index, 'member': norm_key,
                                   'kind': 'extra_member', 'expected_ids': [], 'observed_ids': extra_labels})
            for name, truth in b['truth']['p1'].items():
                member = name.casefold()
                state = states.get(member)
                want = {m: pp for m, pp, _ in truth['base']}
                if state is None:
                    roster.append({'reader': reader_name, 'boundary': index, 'member': member, 'kind': 'missing',
                                   'expected_ids': sorted(want), 'observed_ids': None})
                    continue
                if not isinstance(state, (tuple, list)) or len(state) != 2:
                    errors.append({'reader': reader_name, 'boundary': index, 'member': member,
                                   'type': 'MalformedState',
                                   'message': f'expected (labels, pps) pair, got {type(state).__name__}'})
                    continue
                labels, pps = state
                if not isinstance(labels, (tuple, list)):
                    errors.append({'reader': reader_name, 'boundary': index, 'member': member,
                                   'type': 'MalformedLabels',
                                   'message': f'labels must be a list or tuple, got {type(labels).__name__}'})
                    continue
                got_ids = [canonical_label(x) for x in labels]
                if pps is not None:
                    if (not isinstance(pps, (tuple, list)) or len(pps) != len(got_ids)
                            or any(type(p) is not int for p in pps)):
                        errors.append({'reader': reader_name, 'boundary': index, 'member': member,
                                       'type': 'MalformedPP',
                                       'message': f'pp vector invalid for {len(got_ids)} labels: {pps!r}'[:300]})
                        continue
                if Counter(got_ids) != Counter(list(want)):
                    if len(set(got_ids)) < len(got_ids):
                        kind = 'duplicate'
                    elif len(got_ids) == len(want):
                        kind = 'wrong'
                    elif len(got_ids) > len(want):
                        kind = 'extra'
                    else:
                        kind = 'missing'
                    roster.append({'reader': reader_name, 'boundary': index, 'member': member, 'kind': kind,
                                   'expected_ids': sorted(want), 'observed_ids': got_ids})
                for slot, move in enumerate(got_ids):
                    key = (index, reader_name, member, move)
                    observed.append(key)
                    expected_pp = want.get(move)
                    got = None if pps is None else pps[slot]
                    observed_values.append((key, SlotValue(move=move, pp=got, valid=(got is not None))))
                    if expected_pp is None or got != expected_pp:
                        mismatches.append({'reader': reader_name, 'boundary': index, 'member': member, 'move': move,
                                           'expected': expected_pp, 'observed': got,
                                           'kind': 'invalid' if got is None else 'value'})
    return {'observed': observed, 'observed_values': observed_values,
            'mismatches': mismatches, 'roster': roster, 'errors': errors}


# ------------------------------------------------------------------------------------------------ R6: adapter leg
def adapter_units(templates: Sequence[str], expected: Mapping[str, Sequence[tuple]]) -> list:
    """The frozen representative rule: per template, the recorded example (the pinned assignment) and the first
    assignment of the template's sorted expected population. Chosen before any adapter or reader runs."""
    out = []
    for template in sorted(templates):
        out.append((template, ()))
        population = sorted(expected.get(template) or ())
        if population and population[0] != ():
            out.append((template, tuple(population[0])))
    return out


def _expected_unit_members(result: Mapping) -> list[str]:
    """Own member identities for one battle, derived from simulator sets/oracle independently of the consumed request
    whenever present."""
    sets_p1 = (result.get('sets') or {}).get('p1')
    if isinstance(sets_p1, Sequence) and sets_p1:
        return [str(m['name']).casefold() for m in sets_p1]
    boundaries = result.get('boundaries') or []
    if boundaries:
        truth_p1 = ((boundaries[0].get('truth') or {}).get('p1'))
        if isinstance(truth_p1, Mapping) and truth_p1:
            return [str(name).casefold() for name in truth_p1]
        pokemon = ((boundaries[0].get('request') or {}).get('side') or {}).get('pokemon') or []
        return [str(p.get('ident', '')).split(':', 1)[-1].strip().casefold() for p in pokemon]
    return []


def adapter_obligations(units: Sequence[tuple], results: Mapping,
                        actionable: Callable[[Mapping], bool]) -> tuple[set, list, dict]:
    """Independently derive the adapter leg's expected key set ``(unit, decision_boundary, reader, member)`` and
    validate full raw-request reconciliation (including trailing raw requests), explicit WAIT non-decisions, non-empty
    decision counts per representative, and member-identity consistency."""
    expected: set = set()
    errors: list = []
    decisions_by_unit: dict = {}
    members_by_unit: dict = {}
    wait_total = 0
    for template, assignment in units:
        name = assignment_key(template, assignment)
        result = results.get(name)
        if result is None:
            errors.append({'unit': name, 'adapter_error': 'no REACHED battle for the representative'})
            continue
        boundaries = result.get('boundaries') or []
        if not boundaries:
            errors.append({'unit': name, 'adapter_error': 'representative battle has no boundaries'})
            continue
        raw = result.get('raw_lines')
        if not isinstance(raw, Sequence):
            errors.append({'unit': name, 'adapter_error': 'representative battle has no raw_lines'})
            continue
        raw_req_indices = [idx for idx, line in enumerate(raw) if isinstance(line, str) and line.startswith('|request|')]
        recorded_req_indices = [b.get('raw_line') for b in boundaries]
        if raw_req_indices != recorded_req_indices:
            errors.append({
                'unit': name,
                'adapter_error': (f'raw request indices {raw_req_indices} differ from recorded boundary raw_lines '
                                  f'{recorded_req_indices}'),
            })
            continue
        members = _expected_unit_members(result)
        if not members:
            errors.append({'unit': name, 'adapter_error': 'representative battle has no own member identities'})
            continue
        decisions = []
        unit_bad = False
        for i, b in enumerate(boundaries):
            raw_idx = recorded_req_indices[i]
            req = b['request']
            if not raw[raw_idx].startswith('|request|') or json.loads(raw[raw_idx][len('|request|'):]) != req:
                errors.append({'unit': name, 'adapter_error': f'the raw request at {raw_idx} differs from boundary {i}'})
                unit_bad = True
                break
            req_members = [str(p.get('ident', '')).split(':', 1)[-1].strip().casefold()
                           for p in (req.get('side') or {}).get('pokemon') or []]
            if set(req_members) != set(members):
                errors.append({'unit': name, 'adapter_error': f'boundary {i} request members {req_members} differ from {members}'})
                unit_bad = True
                break
            is_wait = bool(req.get('wait'))
            is_decision = bool(actionable(req))
            if is_wait and is_decision:
                errors.append({'unit': name, 'adapter_error': f'WAIT boundary {i} was classified as actionable'})
                unit_bad = True
                break
            if not is_wait and not is_decision:
                errors.append({'unit': name, 'adapter_error': f'non-WAIT boundary {i} was skipped as non-decision'})
                unit_bad = True
                break
            if is_decision:
                decisions.append(i)
            else:
                wait_total += 1
        if unit_bad:
            continue
        if not decisions:
            errors.append({'unit': name, 'adapter_error': 'representative has zero actionable decision boundaries'})
            continue
        decisions_by_unit[name] = decisions
        members_by_unit[name] = members
        expected |= {(name, i, r, m) for i in decisions for r in READERS for m in members}
    return expected, errors, {'decisions': decisions_by_unit, 'members': members_by_unit, 'wait_boundaries': wait_total}


def check_adapter_observations(expected: set, observed: Sequence[tuple], differences: Sequence[dict], *,
                               units_count: int, rows: Sequence[dict], wait_boundaries: int = 0) -> dict:
    """Production adapter keyset and equivalence checker over independently derived ``expected`` obligations and
    actual ``observed`` comparison receipts."""
    counts = Counter(observed)
    missing, extra = sorted(expected - set(counts)), sorted(set(counts) - expected)
    duplicate = sorted(k for k, n in counts.items() if n > 1)
    diff_list = list(differences)
    refusals = []
    if not expected or missing:
        refusals.append('REFUSE_ADAPTER_KEYSET_MISSING')
    if extra:
        refusals.append('REFUSE_ADAPTER_KEYSET_EXTRA')
    if duplicate:
        refusals.append('REFUSE_ADAPTER_KEYSET_DUPLICATE')
    if any('adapter_error' in d for d in diff_list):
        refusals.append('REFUSE_ADAPTER_ERROR')
    if any('adapter_error' not in d for d in diff_list):
        refusals.append('REFUSE_ADAPTER_EQUIVALENCE')
    return {'units': units_count, 'expected_keys': len(expected), 'observed_keys': len(observed),
            'wait_boundaries': wait_boundaries,
            'missing': missing[:50], 'extra': extra[:50], 'duplicate': duplicate[:50],
            'differences': diff_list[:100], 'difference_count': len(diff_list), 'rows_sha256': _sha(list(rows)),
            'refusals': refusals}


def adapter_leg(units: Sequence[tuple], results: Mapping, encoder_catalog, readers: Mapping[str, Callable],
                maximum_pp: Callable, actionable: Callable[[Mapping], bool], *,
                observe_hook: Callable[[list, list], None] | None = None) -> dict:
    """Each representative battle through the production JaxRecordedAdapter exactly as the live backend ingests it:
    the raw owner channel split at its requests, every non-request segment fed, and an encode only at an actionable
    request (WAIT requests are explicitly parsed as non-decisions and never enter the adapter's own history). The
    encoded own columns are compared with both readers' outputs against independently derived obligations."""
    import numpy as np
    from pokezero import showdown as SD
    from pokezero.recorded_encoder_runner import JaxRecordedAdapter
    pp_cols = [SD.v4_numeric_index(SD.NUMERIC_OPP_MOVE_PP_OFFSET + i) for i in range(4)]
    valid_cols = [SD.v4_numeric_index(SD.NUMERIC_OPP_MOVE_PP_VALID_OFFSET + i) for i in range(4)]
    count_col = SD.v4_numeric_index(SD.NUMERIC_REVEALED_MOVE_COUNT)
    cat_cols = [SD.CATEGORY_BELIEF_MOVE_OFFSET + i for i in range(4)]
    moves_catalog = encoder_catalog.self_moves.moves
    top = np.asarray(encoder_catalog.self_moves.device.max_pp)
    category = np.asarray(encoder_catalog.self_moves.device.category)
    expected, obl_errors, meta = adapter_obligations(units, results, actionable)
    observed, differences, rows = [], list(obl_errors), []
    adapter = JaxRecordedAdapter(encoder_catalog, owner_side=0)
    for n, (template, assignment) in enumerate(units, 1):
        name = assignment_key(template, assignment)
        if name not in meta['decisions']:
            continue
        result = results[name]
        decisions = meta['decisions'][name]
        try:
            adapter.reset(stream_id=n, battle_id=f'source-guard-adapter-{n}')
            raw = result['raw_lines']
            requests = [b['raw_line'] for b in result['boundaries']]
            fed = 0
            for index, b in enumerate(result['boundaries']):
                segment = tuple(raw[fed:requests[index]])
                if any(x.startswith('|request|') for x in segment):
                    raise ValueError('a request inside a fed segment')
                if segment:
                    adapter.feed(segment)
                fed = requests[index] + 1
                if index not in decisions:
                    continue
                out = adapter.encode(b['request'], owner_side=0)
                numeric, categorical = np.asarray(out['numeric_features']), np.asarray(out['categorical_ids'])
                prefix = tuple(result['lines'][:b['line'] + 1])
                for reader_name, reader in readers.items():
                    states = reader(prefix, b['request'], maximum_pp)
                    for i, row in enumerate(b['request']['side']['pokemon']):
                        member = row['ident'].split(':', 1)[-1].strip().casefold()
                        moves, pps = states.get(member, ([], None))
                        order = sorted(range(len(moves)), key=lambda k: moves_catalog.move_id(moves[k]))
                        want_pp, want_valid, want_cat = [0.0] * 4, [0.0] * 4, [0] * 4
                        for bucket, k in enumerate(order):
                            mid = moves_catalog.move_id(moves[k])
                            want_cat[bucket] = int(category[mid])
                            if pps is not None:
                                want_valid[bucket] = 1.0
                                want_pp[bucket] = float(np.float32(min(1.0, max(0, pps[k]) / max(int(top[mid]), 1))))
                        got = {'pp': [float(x) for x in numeric[1 + i, pp_cols]],
                               'valid': [float(x) for x in numeric[1 + i, valid_cols]],
                               'category': [int(x) for x in categorical[1 + i, cat_cols]],
                               'count': float(numeric[1 + i, count_col])}
                        want = {'pp': want_pp, 'valid': want_valid, 'category': want_cat, 'count': float(len(moves))}
                        observed.append((name, index, reader_name, member))
                        rows.append({'unit': name, 'boundary': index, 'reader': reader_name, 'member': member, **got})
                        if got != want:
                            differences.append({'unit': name, 'boundary': index, 'reader': reader_name, 'member': member,
                                                'observed': got, 'expected': want})
            trailing = raw[fed:]
            if any(isinstance(x, str) and x.startswith('|request|') for x in trailing):
                raise ValueError('trailing raw request after the final recorded boundary')
        except Exception as error:   # noqa: BLE001 - an adapter refusal is a difference by name, with its cause
            cause = error.__cause__ or error.__context__
            differences.append({'unit': name, 'adapter_error': f'{type(error).__name__}: {error}',
                                'cause': None if cause is None else f'{type(cause).__name__}: {cause}'})
    if observe_hook is not None:
        observe_hook(observed, rows)
    return check_adapter_observations(expected, observed, differences, units_count=len(units), rows=rows,
                                      wait_boundaries=meta['wait_boundaries'])


# ------------------------------------------------------------------------------------------------ population
def population(expected: Mapping, production: Mapping) -> dict:
    """Exact accounting of the independently derived expected population against the production enumeration, both
    {template: [assignment, ...]} with assignments as tuples of (role, variant_id, move|None)."""
    refusals, detail = [], {}
    for template in sorted(set(expected) | set(production)):
        e = Counter(map(tuple, expected.get(template) or ()))
        p = Counter(map(tuple, production.get(template) or ()))
        missing, extra = sorted(set(e) - set(p)), sorted(set(p) - set(e))
        dup = sorted(k for k, n in (e + p).items() if e[k] > 1 or p[k] > 1)
        if missing or extra or dup:
            detail[template] = {'missing': missing[:20], 'extra': extra[:20], 'duplicate': dup[:20],
                                'counts': [len(missing), len(extra), len(dup)]}
    if any(d['counts'][0] for d in detail.values()):
        refusals.append('REFUSE_KEYSET_MISSING')
    if any(d['counts'][1] for d in detail.values()):
        refusals.append('REFUSE_KEYSET_EXTRA')
    if any(d['counts'][2] for d in detail.values()):
        refusals.append('REFUSE_KEYSET_DUPLICATE')
    return {'refusals': refusals, 'differences': detail,
            'expected': sum(len(v) for v in expected.values()), 'production': sum(len(v) for v in production.values())}


# ------------------------------------------------------------------------------------------------ drift witnesses
def witness_check(outcomes: Mapping, units: Sequence, registered: Mapping | None,
                  runtime: Mapping | None = None) -> tuple[list, dict]:
    """Each pinned assignment (the recorded example) must reproduce its registered recording digest in this run, and
    the registered witness document's runtime metadata (schema, Node version & binary sha256, driver sha256, and
    mechanics revision) must equal this run's (refusing REFUSE_WITNESS_RUNTIME on any difference).

    Supports both legacy ``(template, assignment)`` tuples and ``UnitIdentity(role, branch, context, assignment)``
    objects (selecting witnesses strictly by ``unit.role == 'witness'``)."""
    from gpu_engine import a2_source_census as C
    from gpu_engine import a2_source_guard as G
    current = {}
    for i, unit in enumerate(units):
        if hasattr(unit, 'role'):
            if getattr(unit, 'role', None) != 'witness':
                continue
            template = getattr(unit, 'template', None) or template_of(unit.branch, unit.context)
            o = outcomes.get(unit, outcomes.get(i, {}))
        else:
            template, assignment = unit
            if assignment != ():
                continue
            o = outcomes.get(i, {})
        if o.get('outcome') == 'REACHED':
            current[template] = {'setup': o['setup'], 'seed': o['seed'], 'recording_sha256': o['recording_sha256']}
    if registered is None:
        return ['REFUSE_WITNESS_UNREGISTERED'], {'current': current}
    expected = runtime if runtime is not None else {
        'schema': WITNESS_SCHEMA,
        'mechanics_revision': G.MECHANICS_REVISION,
        'driver_sha256': SIM.DRIVER_SHA256,
        'node': {'version': C.NODE_VERSION, 'sha256': C.NODE_SHA256},
    }
    runtime_diff = {}
    for field in ('schema', 'mechanics_revision', 'driver_sha256'):
        if registered.get(field) != expected.get(field):
            runtime_diff[field] = {'registered': registered.get(field), 'current': expected.get(field)}
    reg_node = registered.get('node')
    exp_node = expected.get('node') or {}
    if not isinstance(reg_node, Mapping):
        runtime_diff['node'] = {'registered': reg_node, 'current': dict(exp_node)}
    else:
        for subfield in ('version', 'sha256'):
            if reg_node.get(subfield) != exp_node.get(subfield):
                runtime_diff[f'node.{subfield}'] = {'registered': reg_node.get(subfield), 'current': exp_node.get(subfield)}
    reg_witnesses = registered.get('witnesses')
    if not isinstance(reg_witnesses, Mapping):
        runtime_diff['witnesses'] = {'registered': type(reg_witnesses).__name__, 'current': 'dict'}
        reg_witnesses = {}
    drift = {t: {'registered': reg_witnesses.get(t), 'current': current.get(t)}
             for t in sorted(set(reg_witnesses) | set(current))
             if reg_witnesses.get(t) != current.get(t)}
    refusals = []
    if runtime_diff:
        refusals.append('REFUSE_WITNESS_RUNTIME')
    if drift:
        refusals.append('REFUSE_WITNESS_DRIFT')
    return refusals, {'drift': drift, 'runtime_diff': runtime_diff, 'witnesses': len(current)}


def executed_build_check(census: Mapping, registration: Mapping | None,
                         driver_build: Mapping | None = None) -> tuple[list, dict]:
    """Compare the census's executed scan digest and compiled simulator tree — and, when battles ran, the driver's
    verified loaded implementation set — against the registered simulation build expectation."""
    reg_executed = (registration or {}).get('executed_sha256')
    reg_tree = (registration or {}).get('compiled_tree_sha256')
    executed = census.get('executed') if isinstance(census.get('executed'), Mapping) else {}
    got_executed = executed.get('sha256')
    got_tree = executed.get('compiled_tree_sha256')
    differences = {}
    if not reg_executed or got_executed != reg_executed:
        differences['executed_sha256'] = {'registered': reg_executed, 'observed': got_executed}
    if not reg_tree or got_tree != reg_tree:
        differences['compiled_tree_sha256'] = {'registered': reg_tree, 'observed': got_tree}
    driver_summary = None
    if driver_build is not None:
        driver_summary = {k: v for k, v in driver_build.items() if not str(k).startswith('_')}
        if not driver_build.get('ok'):
            differences['driver'] = {'error': driver_build.get('error') or 'driver build not verified',
                                     'compiled_tree_sha256': driver_build.get('compiled_tree_sha256')}
        elif driver_build.get('compiled_tree_sha256') != reg_tree:
            differences['driver_compiled_tree_sha256'] = {'registered': reg_tree,
                                                          'observed': driver_build.get('compiled_tree_sha256')}
        elif int(driver_build.get('batches') or 0) > 0 and int(driver_build.get('files') or 0) <= 0:
            differences['driver'] = {'error': 'driver reported zero loaded files'}
    detail = {
        'registered_executed_sha256': reg_executed,
        'observed_executed_sha256': got_executed,
        'registered_compiled_tree_sha256': reg_tree,
        'observed_compiled_tree_sha256': got_tree,
        'driver': driver_summary,
        'differences': differences,
    }
    return (['REFUSE_EXECUTED_BUILD'] if differences else []), detail


# ------------------------------------------------------------------------------------------------ provenance & workers
IDENTITY = HERE / 'a2_source_guard_identity.json'
# Mandatory roster defined OUTSIDE the manifest (F12 4.1): readers, production catalog & encoder composition,
# _actionable and its delegate, checker modules, and frozen inputs.
MANDATORY_READERS = {
    'pokezero.own_moves': 'src/pokezero/own_moves.py',
    'gpu_engine.private_self_moves': 'gpu_engine/private_self_moves.py',
    'gpu_engine.public_wire': 'gpu_engine/public_wire.py',
    'pokezero.recorded_encoder_runner': 'src/pokezero/recorded_encoder_runner.py',
    'pokezero.belief': 'src/pokezero/belief.py',
    'gpu_engine.public_moves': 'gpu_engine/public_moves.py',
    'gpu_engine.public_belief': 'gpu_engine/public_belief.py',
    'gpu_engine.v4_encoder': 'gpu_engine/v4_encoder.py',
    'pokezero.live_protocol_actor': 'src/pokezero/live_protocol_actor.py',
    'pokezero.local_showdown': 'src/pokezero/local_showdown.py',
    'pokezero.dex': 'src/pokezero/dex.py',
    'pokezero.set_source': 'src/pokezero/set_source.py',
    'pokezero.showdown': 'src/pokezero/showdown.py',
}
MANDATORY_CHECKER = {
    'gpu_engine.a2_source_census': 'gpu_engine/a2_source_census.py',
    'gpu_engine.a2_source_guard': 'gpu_engine/a2_source_guard.py',
    'gpu_engine.a2_source_guard_branches': 'gpu_engine/a2_source_guard_branches.py',
    'gpu_engine.a2_source_guard_run': 'gpu_engine/a2_source_guard_run.py',
    'gpu_engine.a2_source_guard_scripts': 'gpu_engine/a2_source_guard_scripts.py',
    'gpu_engine.a2_source_guard_sim': 'gpu_engine/a2_source_guard_sim.py',
    'gpu_engine.a2_source_guard_expected': 'gpu_engine/a2_source_guard_expected.py',
    'gpu_engine.a2_source_guard_diagnostic': 'gpu_engine/a2_source_guard_diagnostic.py',
}
MANDATORY_INPUTS = (
    'gpu_engine/a2_source_guard_allowlist.json',
    'gpu_engine/a2_source_guard_impossible.json',
    'gpu_engine/a2_source_guard_registration.json',
    'gpu_engine/a2_source_guard_witnesses.json',
    'gpu_engine/a2_source_guard_branch_spec.json',
    'gpu_engine/a2_source_guard_mutation_roster.json',
    'tests/test_gpu_engine_a2_source_guard_mutations.py',
    'tests/fixtures/a2_guard_negative_readers/census_subset.json',
    'tests/fixtures/a2_guard_negative_readers/own_moves_c2950dbbb.py',
    'tests/fixtures/a2_guard_negative_readers/belief_c2950dbbb.py',
    'tests/fixtures/a2_guard_negative_readers/readers.py',
)
READER_MODULES = tuple(MANDATORY_READERS)


class WorkerProvenanceError(RuntimeError):
    """Raised inside a spawned reader worker when provenance or runtime binding fails."""

    def __init__(self, refusals: Sequence[str], detail: Mapping | None = None):
        self.refusals = list(refusals)
        self.detail = dict(detail or {})
        super().__init__(f"worker provenance refused: {', '.join(self.refusals)}")


def _catalog_digest(catalog) -> str:
    import numpy as np
    return _sha({
        'names': list(catalog.moves.names),
        'max_pp': [int(x) for x in np.asarray(catalog.device.max_pp).tolist()],
        'move_binding': [int(x) for x in np.asarray(catalog.device.move_binding).tolist()],
    })


def _pressure_species_digest(source) -> str:
    from pokezero import own_moves
    if not hasattr(own_moves, 'pressure_species'):
        raise WorkerProvenanceError(['REFUSE_READER_IDENTITY'], {'why': 'pokezero.own_moves lacks pressure_species'})
    return _sha(sorted(own_moves.pressure_species(source)))


def module_identity(names: Sequence[str], *, checkout_root: Path = REPO_ROOT) -> dict:
    """Import and hash each module, verifying its resolved origin lies inside ``checkout_root`` and recording only
    its normalized repo-relative POSIX origin (never an absolute path) and content sha256."""
    import importlib
    root = Path(checkout_root).resolve()
    out = {}
    for name in names:
        try:
            module = importlib.import_module(name)
        except Exception as error:   # noqa: BLE001
            out[name] = {'sha256': None, 'origin': None, 'inside_checkout': False, 'error': f'{type(error).__name__}: {error}'[:200]}
            continue
        spec = getattr(module, '__spec__', None)
        raw_origin = getattr(spec, 'origin', None) if spec is not None else getattr(module, '__file__', None)
        if not raw_origin or raw_origin in ('built-in', 'frozen'):
            out[name] = {'sha256': None, 'origin': None, 'inside_checkout': False}
            continue
        origin = Path(raw_origin).resolve()
        try:
            rel = origin.relative_to(root).as_posix()
            inside = True
        except ValueError:
            rel = None
            inside = False
        digest = hashlib.sha256(origin.read_bytes()).hexdigest() if origin.is_file() else None
        out[name] = {'sha256': digest, 'origin': rel, 'inside_checkout': inside}
    return out


def repo_import_closure(*, checkout_root: Path = REPO_ROOT) -> dict:
    """Normalized repo-relative origins and sha256s of every currently imported repository module under
    ``checkout_root`` (never third-party installations, never absolute paths)."""
    root = Path(checkout_root).resolve()
    entries = {}
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        spec = getattr(mod, '__spec__', None)
        raw = getattr(spec, 'origin', None) if spec is not None else getattr(mod, '__file__', None)
        if not raw or raw in ('built-in', 'frozen'):
            continue
        try:
            p = Path(raw).resolve()
            rel = p.relative_to(root).as_posix()
        except (OSError, ValueError):
            continue
        if p.is_file():
            entries[name] = {'origin': rel, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    ordered = sorted(entries.items())
    return {'modules': len(ordered), 'sha256': _sha(ordered), 'origins': {k: v['sha256'] for k, v in ordered}}


def source_tree_sha256(root: Path) -> str:
    """Deterministic SHA-256 over all files, symlinks, and empty dirs under ``root``, matching the held runner's
    ``tree_sha256`` algorithm byte for byte."""
    base = Path(root).resolve()
    entries = []
    for cur, dirs, files in os.walk(base):
        dirs.sort()
        files.sort()
        rel_cur = Path(cur).relative_to(base).as_posix()
        if rel_cur != '.':
            entries.append(('D', rel_cur, None))
        for name in files:
            p = Path(cur) / name
            rel = p.relative_to(base).as_posix()
            if p.is_symlink():
                entries.append(('L', rel, os.readlink(p)))
            else:
                entries.append(('F', rel, p))
    entries.sort(key=lambda x: (x[1], x[0]))
    h = hashlib.sha256()
    for kind, rel, payload in entries:
        h.update(f'{kind}\0{rel}\0'.encode())
        if kind == 'L':
            h.update(payload.encode() + b'\0')
        elif kind == 'F':
            sz = payload.stat().st_size
            h.update(f'{sz}\0'.encode())
            with open(payload, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
    return h.hexdigest()


def verify_qualifying_receipt(guard_document: Mapping, runner_receipt: Mapping | None, *,
                              declared_commit: str | None = None,
                              declared_archive_sha256: str | None = None) -> tuple[list, dict]:
    """Verify a held runner ``--qualifying`` receipt against ``guard.json``'s recorded source provenance and optional
    preregistered declarations: ``qualifying`` true, ``source_mutated`` false, matching commit, archive digest, and
    pre/post source tree digests."""
    if not isinstance(runner_receipt, Mapping):
        return ['REFUSE_SOURCE_ARCHIVE_MISSING'], {'why': 'runner receipt missing'}
    prov = guard_document.get('source_provenance') if isinstance(guard_document.get('source_provenance'), Mapping) else {}
    refusals, diff = [], {}
    if runner_receipt.get('qualifying') is not True:
        diff['qualifying'] = {'expected': True, 'observed': runner_receipt.get('qualifying')}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
    if runner_receipt.get('source_mutated') is not False:
        diff['source_mutated'] = {'expected': False, 'observed': runner_receipt.get('source_mutated')}
        refusals.append('REFUSE_SOURCE_MUTATED')
    r_commit = runner_receipt.get('commit')
    r_archive = runner_receipt.get('archive_sha256')
    g_commit = prov.get('source_commit')
    g_archive = prov.get('archive_sha256')
    if not isinstance(r_commit, str) or not _HEX40.fullmatch(r_commit) or not isinstance(r_archive, str) or not _HEX64.fullmatch(r_archive):
        diff['identity'] = {'commit': r_commit, 'archive_sha256': r_archive}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
    else:
        if g_commit != r_commit or (declared_commit is not None and r_commit != declared_commit):
            diff['commit'] = {'receipt': r_commit, 'guard': g_commit, 'declared': declared_commit}
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
        if g_archive != r_archive or (declared_archive_sha256 is not None and r_archive != declared_archive_sha256):
            diff['archive_sha256'] = {'receipt': r_archive, 'guard': g_archive, 'declared': declared_archive_sha256}
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    tb = runner_receipt.get('source_tree_sha256_before')
    ta = runner_receipt.get('source_tree_sha256_after')
    gtb = prov.get('source_tree_sha256_before')
    gta = prov.get('source_tree_sha256_after')
    if not tb or not ta or tb != ta:
        diff['runner_tree'] = {'before': tb, 'after': ta}
        refusals.append('REFUSE_SOURCE_MUTATED')
    elif (gtb is not None and gtb != tb) or (gta is not None and gta != ta):
        diff['tree_match'] = {'runner': tb, 'guard_before': gtb, 'guard_after': gta}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    if runner_receipt.get('status') != 'exited' or runner_receipt.get('exit_status') != 0:
        diff['exit'] = {'status': runner_receipt.get('status'), 'exit_status': runner_receipt.get('exit_status')}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    return sorted(set(refusals)), {'differences': diff, 'commit': r_commit, 'archive_sha256': r_archive}


def source_archive_check(env: Mapping[str, str] | None = None, *, out_dir: Path | None = None,
                         checkout_root: Path = REPO_ROOT, source_record_path: Path | None = None,
                         declared_commit: str | None = None, declared_archive_sha256: str | None = None,
                         archive_path: Path | None = None, runner_receipt: Mapping | None = None,
                         compute_tree: bool = False) -> tuple[list, dict]:
    """Bind the qualifying run to the held runner's verified ``--qualifying`` source identity:
    - ``V2_SOURCE_COMMIT`` (40-hex) and ``V2_ARCHIVE_SHA256`` (64-hex);
    - the runner's ``source.json`` record (commit & archive_sha256 matching env and declarations);
    - ``HELD_SOURCE`` (when set) resolving to ``checkout_root``;
    - optional delivered ``archive_path`` verified by sha256 and member byte equality against ``checkout_root``;
    - optional ``runner_receipt`` verified for ``qualifying: true`` and ``source_mutated: false``;
    - optional pre-run ``source_tree_sha256_before`` over ``checkout_root`` (checked again at end of run)."""
    src = os.environ if env is None else env
    commit = src.get('V2_SOURCE_COMMIT')
    archive = src.get('V2_ARCHIVE_SHA256')
    root = Path(checkout_root).resolve()
    refusals, diff = [], {}
    if not isinstance(commit, str) or not _HEX40.fullmatch(commit) or not isinstance(archive, str) or not _HEX64.fullmatch(archive):
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
        diff['env'] = {'V2_SOURCE_COMMIT': commit, 'V2_ARCHIVE_SHA256': archive}
    else:
        if declared_commit is not None and commit != declared_commit:
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
            diff['declared_commit'] = {'declared': declared_commit, 'observed': commit}
        if declared_archive_sha256 is not None and archive != declared_archive_sha256:
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
            diff['declared_archive_sha256'] = {'declared': declared_archive_sha256, 'observed': archive}

    # Verify runner's source.json record written alongside HELD_OUT (or out_dir) by pod_runner --qualifying.
    rec_path = source_record_path
    if rec_path is None:
        held_out = src.get('HELD_OUT')
        if held_out:
            rec_path = Path(held_out).parent / 'source.json'
        elif out_dir is not None:
            rec_path = Path(out_dir).parent / 'source.json'
    source_record_ok = False
    if rec_path is None or not Path(rec_path).is_file():
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
        diff['source_record'] = 'missing'
    else:
        try:
            rec = json.loads(Path(rec_path).read_text())
        except (OSError, ValueError):
            rec = None
        if not isinstance(rec, Mapping) or not isinstance(rec.get('commit'), str) or not isinstance(rec.get('archive_sha256'), str):
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
            diff['source_record'] = 'malformed'
        elif rec.get('commit') != commit or rec.get('archive_sha256') != archive:
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
            diff['source_record'] = {'record': {'commit': rec.get('commit'), 'archive_sha256': rec.get('archive_sha256')},
                                     'env': {'commit': commit, 'archive_sha256': archive}}
        else:
            source_record_ok = True

    held_source = src.get('HELD_SOURCE')
    if held_source:
        try:
            same_root = Path(held_source).resolve() == root
        except OSError:
            same_root = False
        if not same_root:
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
            diff['checkout_root'] = 'HELD_SOURCE disagrees with loaded checkout root'

    # Optional direct archive verification (checks archive sha256 AND mandatory member bytes against checkout_root).
    arch_file = archive_path
    if arch_file is None and src.get('V2_ARCHIVE_PATH'):
        arch_file = Path(src['V2_ARCHIVE_PATH'])
    archive_verified = False
    if arch_file is not None:
        arch_p = Path(arch_file)
        if not arch_p.is_file():
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
            diff['archive_file'] = 'missing'
        else:
            got_arch = hashlib.sha256(arch_p.read_bytes()).hexdigest()
            if got_arch != archive:
                refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
                diff['archive_file'] = {'expected': archive, 'observed': got_arch}
            else:
                try:
                    mismatched = []
                    with tarfile.open(arch_p, 'r:*') as tf:
                        members = {m.name.lstrip('./'): m for m in tf.getmembers() if m.isfile()}
                        required = set(MANDATORY_READERS.values()) | set(MANDATORY_CHECKER.values()) | set(MANDATORY_INPUTS)
                        for rel in sorted(required):
                            mem = members.get(rel)
                            disk = root / rel
                            if mem is None or not disk.is_file():
                                mismatched.append(rel)
                                continue
                            data = tf.extractfile(mem).read()
                            if hashlib.sha256(data).hexdigest() != hashlib.sha256(disk.read_bytes()).hexdigest():
                                mismatched.append(rel)
                    if mismatched:
                        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
                        diff['archive_members'] = mismatched[:20]
                    else:
                        archive_verified = True
                except (OSError, tarfile.TarError):
                    refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
                    diff['archive_file'] = 'unreadable tar archive'

    tree_before = source_tree_sha256(root) if compute_tree else None
    detail = {
        'source_commit': commit,
        'archive_sha256': archive,
        'declared_commit': declared_commit,
        'declared_archive_sha256': declared_archive_sha256,
        'source_record_verified': source_record_ok,
        'archive_verified': archive_verified,
        'source_tree_sha256_before': tree_before,
        'source_tree_sha256_after': None,
        'source_mutated': None,
        'differences': diff,
    }
    if runner_receipt is not None:
        r_refusals, r_detail = verify_qualifying_receipt(
            {'source_provenance': detail}, runner_receipt,
            declared_commit=declared_commit, declared_archive_sha256=declared_archive_sha256,
        )
        refusals += r_refusals
        detail['runner_receipt'] = r_detail
    return sorted(set(refusals)), detail


def provenance_check(declared_sha256: str | None, path: Path = IDENTITY, *,
                     checkout_root: Path = REPO_ROOT) -> tuple[list, dict]:
    """The integrated reader, catalog/encoder/actionability, checker and input identity, declared in a frozen manifest
    whose sha256 is registered separately (``declared_sha256``). Validates the mandatory schema and exact required
    roster defined OUTSIDE the manifest, and verifies every module's resolved origin inside ``checkout_root`` and
    content sha256."""
    if not path.is_file():
        return ['REFUSE_IDENTITY_MISSING'], {}
    raw = path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if declared_sha256 is None or actual_sha != declared_sha256:
        return ['REFUSE_IDENTITY_UNDECLARED'], {'identity_sha256': actual_sha, 'declared': declared_sha256}
    try:
        declared = json.loads(raw)
    except ValueError:
        return ['REFUSE_IDENTITY_INCOMPLETE'], {'identity_sha256': actual_sha, 'why': 'invalid JSON'}
    if not isinstance(declared, Mapping):
        return ['REFUSE_IDENTITY_INCOMPLETE'], {'identity_sha256': actual_sha, 'why': 'manifest is not a mapping'}
    refusals, diff, incomplete = [], {}, {}
    if declared.get('schema') != IDENTITY_SCHEMA:
        incomplete['schema'] = {'expected': IDENTITY_SCHEMA, 'observed': declared.get('schema')}
    for group, mandatory in (('readers', MANDATORY_READERS), ('checker', MANDATORY_CHECKER)):
        entries = declared.get(group)
        if not isinstance(entries, Mapping):
            incomplete[group] = 'missing or not a mapping'
            continue
        missing = sorted(set(mandatory) - set(entries))
        extra = sorted(set(entries) - set(mandatory))
        if missing or extra:
            incomplete[group] = {'missing': missing, 'extra': extra}
    inputs_decl = declared.get('inputs')
    if not isinstance(inputs_decl, Mapping):
        incomplete['inputs'] = 'missing or not a mapping'
    else:
        missing = sorted(set(MANDATORY_INPUTS) - set(inputs_decl))
        extra = sorted(set(inputs_decl) - set(MANDATORY_INPUTS))
        if missing or extra:
            incomplete['inputs'] = {'missing': missing, 'extra': extra}
    if incomplete:
        refusals.append('REFUSE_IDENTITY_INCOMPLETE')

    root = Path(checkout_root).resolve()
    names_to_load = sorted(set(MANDATORY_READERS) | set(MANDATORY_CHECKER)
                           | set((declared.get('readers') or {}) if isinstance(declared.get('readers'), Mapping) else ())
                           | set((declared.get('checker') or {}) if isinstance(declared.get('checker'), Mapping) else ()))
    loaded = module_identity(names_to_load, checkout_root=root)

    for group, mandatory, code in (('readers', MANDATORY_READERS, 'REFUSE_READER_IDENTITY'),
                                   ('checker', MANDATORY_CHECKER, 'REFUSE_CHECKER_IDENTITY')):
        entries = declared.get(group) if isinstance(declared.get(group), Mapping) else {}
        for name in sorted(set(mandatory) | set(entries)):
            spec_entry = entries.get(name)
            if spec_entry is None:
                continue   # already reported in incomplete
            if isinstance(spec_entry, Mapping):
                want_sha = spec_entry.get('sha256')
                want_origin = spec_entry.get('origin')
            else:
                want_sha = None
                want_origin = None
                if 'REFUSE_IDENTITY_INCOMPLETE' not in refusals:
                    refusals.append('REFUSE_IDENTITY_INCOMPLETE')
                incomplete.setdefault('malformed', []).append(name)
                continue
            expected_origin = mandatory.get(name, want_origin)
            if not isinstance(want_sha, str) or not _HEX64.fullmatch(want_sha) or want_origin != expected_origin:
                if 'REFUSE_IDENTITY_INCOMPLETE' not in refusals:
                    refusals.append('REFUSE_IDENTITY_INCOMPLETE')
                incomplete.setdefault('malformed', []).append(name)
            got = loaded.get(name) or {}
            if (not got.get('inside_checkout') or got.get('origin') != expected_origin
                    or got.get('sha256') != want_sha):
                diff[name] = {
                    'declared_sha256': want_sha,
                    'declared_origin': expected_origin,
                    'loaded_sha256': got.get('sha256'),
                    'loaded_origin': got.get('origin'),
                    'inside_checkout': got.get('inside_checkout'),
                }
                if code not in refusals:
                    refusals.append(code)

    files = {}
    if isinstance(inputs_decl, Mapping):
        for rel, sha in sorted(inputs_decl.items()):
            p = root / rel
            got = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            files[rel] = got
            if got != sha:
                diff[rel] = {'declared': sha, 'loaded': got}
                if 'REFUSE_INPUT_IDENTITY' not in refusals:
                    refusals.append('REFUSE_INPUT_IDENTITY')

    modules_sha256 = _sha(sorted((k, v.get('origin'), v.get('sha256')) for k, v in loaded.items()))
    return sorted(set(refusals)), {
        'schema': declared.get('schema'),
        'identity_sha256': actual_sha,
        'modules_sha256': modules_sha256,
        'loaded': loaded,
        'inputs': files,
        'incomplete': incomplete,
        'differences': diff,
    }


def compute_worker_receipt(*, manifest_sha256: str | None, run_nonce: str, worker_id: str,
                           worker_nonce: str, modules_sha256: str, runtime_sha256: str) -> str:
    """Deterministic worker receipt binding one initialized worker to this run's nonce, the registered manifest,
    and its verified module and runtime identities."""
    return _sha({
        'manifest_sha256': manifest_sha256,
        'run_nonce': run_nonce,
        'worker_id': worker_id,
        'worker_nonce': worker_nonce,
        'modules_sha256': modules_sha256,
        'runtime_sha256': runtime_sha256,
    })


class WorkerRegistry:
    """Parent-side observer of spawned reader worker initializations (F12 4.2).

    A comparison receipt never establishes its own worker's validity: every worker writes its initialization evidence
    during ``_init_reader_worker`` into a parent-owned per-run directory, the parent independently verifies the
    run nonce, manifest digest, module digest, runtime digest and worker receipt, and every comparison receipt's
    ``worker_receipt`` must match a verified worker registered for THIS run."""

    def __init__(self, *, run_nonce: str, manifest_sha256: str | None, expected_modules_sha256: str,
                 expected_runtime_sha256: str, init_dir: Path):
        self.run_nonce = run_nonce
        self.manifest_sha256 = manifest_sha256
        self.expected_modules_sha256 = expected_modules_sha256
        self.expected_runtime_sha256 = expected_runtime_sha256
        self.init_dir = Path(init_dir)
        self.verified_workers: dict[str, dict] = {}
        self.rejected_inits: list[dict] = []
        self.worker_errors: list[dict] = []
        self.receipt_errors: list[dict] = []
        self.units_by_worker: Counter = Counter()
        self.closures_by_worker: dict[str, str] = {}
        self._seen_files: set[str] = set()

    def register_init_record(self, record: Mapping) -> bool:
        """Independently verify one worker initialization record and register it if valid for THIS run."""
        if not isinstance(record, Mapping):
            self.rejected_inits.append({'why': 'init record is not a mapping'})
            return False
        if record.get('status') == 'refused':
            self.worker_errors.append({
                'worker_id': record.get('worker_id'),
                'refusals': list(record.get('refusals') or ['REFUSE_WORKER_PROVENANCE']),
                'detail': record.get('detail'),
            })
            return False
        if record.get('status') != 'ready':
            self.rejected_inits.append({'worker_id': record.get('worker_id'), 'why': f"unexpected status {record.get('status')!r}"})
            return False
        reasons = []
        if record.get('run_nonce') != self.run_nonce:
            reasons.append('run_nonce_mismatch')
        if record.get('manifest_sha256') != self.manifest_sha256:
            reasons.append('manifest_sha256_mismatch')
        if record.get('modules_sha256') != self.expected_modules_sha256:
            reasons.append('modules_sha256_mismatch')
        if record.get('runtime_sha256') != self.expected_runtime_sha256:
            reasons.append('runtime_sha256_mismatch')
        wid = record.get('worker_id')
        wnonce = record.get('worker_nonce')
        claimed = record.get('worker_receipt')
        if not isinstance(wid, str) or not wid or not isinstance(wnonce, str) or not wnonce or not isinstance(claimed, str):
            reasons.append('missing_worker_identity')
        else:
            expected_receipt = compute_worker_receipt(
                manifest_sha256=record.get('manifest_sha256'),
                run_nonce=str(record.get('run_nonce') or ''),
                worker_id=wid,
                worker_nonce=wnonce,
                modules_sha256=str(record.get('modules_sha256') or ''),
                runtime_sha256=str(record.get('runtime_sha256') or ''),
            )
            if claimed != expected_receipt:
                reasons.append('worker_receipt_mismatch')
        if reasons:
            self.rejected_inits.append({'worker_id': wid, 'worker_receipt': claimed, 'reasons': reasons})
            return False
        if claimed in self.verified_workers and self.verified_workers[claimed]['worker_id'] != wid:
            self.rejected_inits.append({'worker_id': wid, 'worker_receipt': claimed, 'reasons': ['duplicate_worker_receipt']})
            return False
        self.verified_workers[claimed] = {
            'worker_id': wid,
            'worker_receipt': claimed,
            'manifest_sha256': record['manifest_sha256'],
            'modules_sha256': record['modules_sha256'],
            'runtime_sha256': record['runtime_sha256'],
            'init_closure_sha256': record.get('init_closure_sha256'),
        }
        return True

    def ingest_init_dir(self) -> None:
        """Read any newly written worker initialization or refusal files from ``self.init_dir``."""
        if not self.init_dir.is_dir():
            return
        for path in sorted(self.init_dir.glob('*.json')):
            if path.name in self._seen_files:
                continue
            self._seen_files.add(path.name)
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                self.rejected_inits.append({'file': path.name, 'why': 'unreadable init record'})
                continue
            self.register_init_record(record)

    def verify_comparison_receipt(self, receipt: Any) -> list[str]:
        """Verify that a comparison receipt (dict or ComparisonReceipt object) carries a ``worker_receipt``
        registered by a verified worker of THIS run."""
        wr = receipt.get('worker_receipt') if isinstance(receipt, Mapping) else getattr(receipt, 'worker_receipt', None)
        closure = (receipt.get('worker_closure_sha256') if isinstance(receipt, Mapping)
                   else getattr(receipt, 'worker_closure_sha256', None))
        if not isinstance(wr, str) or not _HEX64.fullmatch(wr):
            self.receipt_errors.append({'why': 'missing_or_malformed_worker_receipt', 'worker_receipt': wr})
            return ['REFUSE_WORKER_PROVENANCE']
        if wr not in self.verified_workers:
            self.receipt_errors.append({'why': 'unregistered_or_prior_run_worker_receipt', 'worker_receipt': wr})
            return ['REFUSE_WORKER_PROVENANCE']
        self.units_by_worker[wr] += 1
        if isinstance(closure, str):
            self.closures_by_worker[wr] = closure
        return []

    def refusals(self) -> list[str]:
        out = []
        for err in self.worker_errors:
            out.extend(err.get('refusals') or ['REFUSE_WORKER_PROVENANCE'])
        if self.rejected_inits or self.receipt_errors:
            out.append('REFUSE_WORKER_PROVENANCE')
        return sorted(set(out))

    def summary(self) -> dict:
        workers = []
        for wr, info in sorted(self.verified_workers.items()):
            workers.append({
                **info,
                'units_processed': int(self.units_by_worker.get(wr, 0)),
                'post_closure_sha256': self.closures_by_worker.get(wr, info.get('init_closure_sha256')),
            })
        return {
            'run_nonce': self.run_nonce,
            'manifest_sha256': self.manifest_sha256,
            'verified_count': len(workers),
            'active_count': sum(1 for w in workers if w['units_processed'] > 0),
            'workers': workers,
            'rejected_inits': self.rejected_inits[:20],
            'worker_errors': self.worker_errors[:20],
            'receipt_errors': self.receipt_errors[:20],
        }


def _atomic_write_json(path: Path, payload: Mapping) -> None:
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(payload, sort_keys=True) + '\n')
    os.replace(tmp, path)


def reader_pool(workers: int, set_source: str, root: str, rows_by_vid: Mapping, *,
                manifest_path: Path = IDENTITY, declared_manifest_sha256: str | None = None,
                run_nonce: str | None = None, checkout_root: Path = REPO_ROOT,
                expected_runtime: Mapping | None = None, init_dir: Path | None = None,
                qualifying: bool = True):
    """Spawned reader worker pool. Every worker verifies the declared manifest, repo-relative module origins,
    fresh dex, verified Node, mechanics build, catalog and pressure_species before processing any unit."""
    initargs = (
        set_source,
        str(root),
        dict(rows_by_vid),
        str(manifest_path),
        declared_manifest_sha256,
        run_nonce or secrets.token_hex(16),
        str(Path(checkout_root).resolve()),
        dict(expected_runtime or {}),
        str(init_dir) if init_dir is not None else None,
        bool(qualifying),
    )
    return concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                                  initializer=_init_reader_worker, initargs=initargs)


def _init_reader_worker(set_source: str, root: str, rows_by_vid: Mapping,
                        manifest_path: str | None = None, declared_manifest_sha256: str | None = None,
                        run_nonce: str | None = None, checkout_root: str | None = None,
                        expected_runtime: Mapping | None = None, init_dir: str | None = None,
                        qualifying: bool = True) -> None:
    """A spawned reader worker: pre-imports and verifies every mandatory dependency against the registered manifest
    and checkout root, binds fresh dex / verified Node / mechanics build / catalog / pressure_species to the parent's
    runtime identities, records parent-observed initialization evidence, and constructs both real readers."""
    global _READERS, _MAXPP, _ROWS, _WORKER_RECEIPT, _WORKER_CHECKOUT_ROOT, _WORKER_MANIFEST, _WORKER_VERIFIED_CLOSURE
    import importlib
    from gpu_engine import a2_source_census as C
    from gpu_engine import a2_source_guard as G

    worker_nonce = secrets.token_hex(16)
    worker_id = f'w-{os.getpid()}-{worker_nonce[:8]}'
    ck_root = Path(checkout_root).resolve() if checkout_root else REPO_ROOT
    m_path = Path(manifest_path) if manifest_path else IDENTITY
    exp_rt = dict(expected_runtime or {})
    init_path = Path(init_dir) if init_dir else None

    def _refuse(codes: Sequence[str], detail: Mapping) -> None:
        unique = sorted(set(codes)) or ['REFUSE_WORKER_PROVENANCE']
        if init_path is not None and init_path.is_dir():
            try:
                _atomic_write_json(init_path / f'error-{worker_id}.json', {
                    'status': 'refused', 'worker_id': worker_id, 'refusals': unique, 'detail': detail,
                })
            except OSError:
                pass
        raise WorkerProvenanceError(unique, detail)

    # 4.3: Pre-import mandatory execution dependencies (including lazy-imported parse_own_moves & _actionable delegate).
    for mod_name in sorted(set(MANDATORY_READERS) | set(MANDATORY_CHECKER)):
        try:
            importlib.import_module(mod_name)
        except Exception as error:   # noqa: BLE001
            code = 'REFUSE_READER_IDENTITY' if mod_name in MANDATORY_READERS else 'REFUSE_CHECKER_IDENTITY'
            _refuse([code], {'module': mod_name, 'error': f'{type(error).__name__}: {error}'[:200]})

    # 4.1: Independently verify the registered manifest and every module's origin inside checkout_root.
    manifest_declared = None
    if qualifying or declared_manifest_sha256 is not None:
        prov_refusals, prov = provenance_check(declared_manifest_sha256, m_path, checkout_root=ck_root)
        if prov_refusals:
            _refuse(prov_refusals, {'incomplete': prov.get('incomplete'), 'differences': prov.get('differences')})
        modules_sha256 = prov['modules_sha256']
        manifest_sha256 = prov['identity_sha256']
        manifest_declared = json.loads(m_path.read_bytes())
    else:
        loaded = module_identity(sorted(set(MANDATORY_READERS) | set(MANDATORY_CHECKER)), checkout_root=ck_root)
        bad_origin = {k: v for k, v in loaded.items() if not v.get('inside_checkout')
                      or v.get('origin') != (MANDATORY_READERS.get(k) or MANDATORY_CHECKER.get(k))}
        if bad_origin:
            codes = []
            if any(k in MANDATORY_READERS for k in bad_origin):
                codes.append('REFUSE_READER_IDENTITY')
            if any(k in MANDATORY_CHECKER for k in bad_origin):
                codes.append('REFUSE_CHECKER_IDENTITY')
            _refuse(codes, {'bad_origin': bad_origin})
        modules_sha256 = _sha(sorted((k, v.get('origin'), v.get('sha256')) for k, v in loaded.items()))
        manifest_sha256 = None

    # 4.4: Bind Node, source lineage/payload, mechanics compiled tree, fresh dex, catalog and pressure_species.
    root_p = Path(root)
    try:
        node_durable, node_path = C.resolve_node()
        source, _, binding = C.bound_source(set_source, root_p)
        ct_sha, _ = C.compiled_dist_manifest(root_p)
        catalog = G.real_catalog(source, root_p, root_p, node=node_path)
        new_history = G.history_factory(source)
        cat_sha = _catalog_digest(catalog)
        ps_sha = _pressure_species_digest(source)
    except WorkerProvenanceError as error:
        _refuse(error.refusals, error.detail)
    except Exception as error:   # noqa: BLE001
        msg = f'{type(error).__name__}: {error}'
        code = 'REFUSE_READER_IDENTITY' if 'REFUSE_READER_IDENTITY' in msg else 'REFUSE_WORKER_PROVENANCE'
        _refuse([code], {'error': msg[:300]})

    worker_runtime = {
        'node': node_durable,
        'source_hash': source.metadata.source_hash,
        'binding': binding,
        'compiled_tree_sha256': ct_sha,
        'catalog_sha256': cat_sha,
        'pressure_species_sha256': ps_sha,
    }
    if exp_rt:
        rt_diff = {k: {'expected': exp_rt.get(k), 'observed': worker_runtime.get(k)}
                   for k in sorted(set(exp_rt) | set(worker_runtime)) if exp_rt.get(k) != worker_runtime.get(k)}
        if rt_diff:
            _refuse(['REFUSE_WORKER_PROVENANCE'], {'runtime_diff': rt_diff})
    runtime_sha256 = _sha(worker_runtime)

    top = {name: int(pp) for name, pp in zip(catalog.moves.names, list(catalog.device.max_pp))}
    _MAXPP = lambda key: top.get(key, 0)
    _READERS = {'own_moves': G.make_own_moves_reader(new_history), 'wire': G.make_wire_reader(catalog, new_history)}
    _ROWS = rows_by_vid
    _WORKER_CHECKOUT_ROOT = ck_root
    _WORKER_MANIFEST = manifest_declared
    init_closure = repo_import_closure(checkout_root=ck_root)
    _WORKER_VERIFIED_CLOSURE = dict(init_closure['origins'])

    receipt = compute_worker_receipt(
        manifest_sha256=manifest_sha256,
        run_nonce=run_nonce or '',
        worker_id=worker_id,
        worker_nonce=worker_nonce,
        modules_sha256=modules_sha256,
        runtime_sha256=runtime_sha256,
    )
    _WORKER_RECEIPT = receipt
    if init_path is not None and init_path.is_dir():
        _atomic_write_json(init_path / f'init-{worker_id}.json', {
            'status': 'ready',
            'worker_id': worker_id,
            'worker_nonce': worker_nonce,
            'run_nonce': run_nonce or '',
            'manifest_sha256': manifest_sha256,
            'modules_sha256': modules_sha256,
            'runtime_sha256': runtime_sha256,
            'init_closure_sha256': init_closure['sha256'],
            'worker_receipt': receipt,
        })


# ------------------------------------------------------------------------------------------------ the qualifying run
def template_of(branch: str, context: str) -> str:
    base = branch.split('/', 1)[0]
    return base if context == '-' else f'{base}_{context.upper()}'


def production_population(census: Mapping, B, impossible_predicates: Mapping, impossible_names) -> tuple[dict, dict]:
    """{template: [assignment]} from the production branch table, with the registered impossibilities removed by
    exact identity ({template: [(name, assignment)]})."""
    rid = {f"{r['species']}#{r['index']}": r['variant_id'] for r in census['rows']}
    by_vid = {r['variant_id']: r for r in census['rows']}
    out, removed = {}, {}
    for branch in B.BRANCHES:
        if not B.required(branch, census):
            continue
        assignments = [tuple((role, rid[r], m) for role, r, m in a) for a in B.fillers(branch, census)] if branch.varying else [()]
        for context in branch.contexts:
            template = B.template_name(branch, context)
            for a in assignments:
                rows = [by_vid[v] for _, v, _ in a]
                hit = next((n for n in impossible_names if impossible_predicates[n](branch.name, rows, census, a)), None)
                if hit is None:
                    out.setdefault(template, []).append(a)
                else:
                    removed.setdefault(template, []).append((hit, a))
    return out, removed


def run(set_source: str, root: str, out_dir: Path, *, identity_sha256: str | None, workers: int | None = None,
        record_witnesses: Path | None = None, source_commit: str | None = None,
        archive_sha256: str | None = None, log: Callable = print) -> tuple[int, dict]:
    """The QUALIFYING run: nothing is injectable. ``record_witnesses`` (non-qualifying) writes the witness file."""
    return _evaluate(set_source, root, out_dir, identity_sha256=identity_sha256, workers=workers,
                     record_witnesses=record_witnesses, source_commit=source_commit,
                     archive_sha256=archive_sha256, log=log, inject=None)


def _evaluate(set_source: str, root: str, out_dir: Path, *, identity_sha256: str | None, workers: int | None,
              record_witnesses: Path | None, log: Callable, inject: Mapping | None,
              source_commit: str | None = None, archive_sha256: str | None = None) -> tuple[int, dict]:
    """The evaluation. ``inject`` (the diagnostic harness only; stamps qualifying: false) may replace: census,
    readers, simulate, expected (the obligations document), registration, scripts, adapter, prerequisites,
    witnesses (the registered witness document) and branches (a production branch table module)."""
    from gpu_engine import a2_source_census as C
    from gpu_engine import a2_source_guard as G
    from gpu_engine import a2_source_guard_branches as B
    inject = {k: v for k, v in dict(inject or {}).items() if k != '_diagnostic'} | ({'_diagnostic': True} if inject else {})
    B = inject.get('branches', B)
    scripts = inject.get('scripts', S.SCRIPTS)
    qualifying = record_witnesses is None and not inject
    document = {'schema': SCHEMA, 'qualifying': qualifying, 'set_source': set_source,
                'mechanics_revision': G.MECHANICS_REVISION, 'driver_sha256': SIM.DRIVER_SHA256, 'refusals': [], 'error': None}
    refusals = []
    root_path = Path(root)
    try:
        source, weights, binding = C.bound_source(set_source, root_path)
        census = inject['census'] if 'census' in inject else C.build(source, root_path, root_path, weights=weights, lineage=binding)
    except Exception as error:   # noqa: BLE001 - an unbindable input refuses the run
        document.update(error=f'{type(error).__name__}: {error}', refusals=['REFUSE_INPUT'])
        return G.INPUT_REFUSED, document
    durable = C.durable_census(census)
    census_path = out_dir / 'source_census.json'
    census_path.write_text(json.dumps(durable, sort_keys=True) + '\n')
    node = SIM.node_identity()
    document.update(source_hash=durable.get('source_hash'), binding=durable.get('binding'), executed=durable.get('executed'),
                    node={k: v for k, v in node.items() if not k.startswith('_')},
                    census_sha256=C.census_receipt_sha256(durable))
    rows_by_vid = {r['variant_id']: r for r in durable['rows']}
    facts = {m: (e.get('signature') or {}).get('facts') or {} for m, e in durable['tokens']['moves'].items()}

    # R9 provenance first: nothing counts on an undeclared reader, checker, or unverified source archive.
    prov_refusals, prov = provenance_check(identity_sha256)
    refusals += prov_refusals if qualifying else []
    document['provenance'] = prov
    check_archive = qualifying or any(k in inject for k in ('env', 'source_record_path', 'archive_path', 'runner_receipt')) \
        or source_commit is not None or archive_sha256 is not None
    arch_refusals, arch_detail = source_archive_check(
        env=inject.get('env'),
        out_dir=out_dir,
        checkout_root=REPO_ROOT,
        source_record_path=inject.get('source_record_path'),
        declared_commit=source_commit,
        declared_archive_sha256=archive_sha256,
        archive_path=inject.get('archive_path'),
        runner_receipt=inject.get('runner_receipt'),
        compute_tree=qualifying,
    )
    if check_archive:
        refusals += arch_refusals
    document['source_provenance'] = arch_detail

    # Allowlist, uniformity, absence closures and registration (unchanged checks).
    allowlist, impossible = G.load_allowlist(), G.load_impossible()
    allow_refusals, findings, by_token = G.allowlist_verdicts(census, allowlist, {b.name for b in B.BRANCHES})
    refusals += allow_refusals
    uniform_refusals, uniformity = G.species_uniformity(census)
    refusals += uniform_refusals
    absence = B.absence_findings(census)
    refusals += [f'REFUSE_ABSENT_BRANCH_REACHABLE_{n.replace("/", "_")}' for n in absence]
    registration = inject['registration'] if 'registration' in inject else json.loads(G.REGISTRATION.read_text())
    reg_refusals, registration_detail = G.registration_check(census, registration, B)
    refusals += reg_refusals
    document.update(allowlist_sha256=allowlist['sha256'], impossible_sha256=impossible['sha256'],
                    allowlist_findings=findings, species_uniformity=uniformity, absence_findings=absence,
                    registration=registration_detail)

    # R4: the expected population, derived independently and before execution.
    production, removed = production_population(census, B, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
    try:
        if 'expected' in inject:
            obligations = inject['expected']
        else:
            from gpu_engine import a2_source_guard_expected as E
            spec = json.loads((HERE / 'a2_source_guard_branch_spec.json').read_text())
            obligations = E.expected_obligations(census, registration, spec)
        expected, expected_impossible = {}, {}
        refusals += list(obligations.get('refusals') or [])
        refusals += [f'REFUSE_ABSENT_BRANCH_REACHABLE_{n.replace("/", "_")}' for n in sorted(obligations.get('absence_reopened') or {})]
        document['absent'] = obligations.get('absent')
        document['absence_reopened'] = obligations.get('absence_reopened')
        for branch, context, assignment in obligations['assignments']:
            expected.setdefault(template_of(branch, context), []).append(tuple(map(tuple, assignment)))
        for entry in obligations['impossible']:
            for branch, context, assignment in entry.get('assignments') or ():
                expected_impossible.setdefault(template_of(branch, context), []).append(tuple(map(tuple, assignment)))
    except Exception as error:   # noqa: BLE001 - no independent population: nothing qualifies
        expected, expected_impossible = None, None
        refusals.append('REFUSE_EXPECTED_POPULATION')
        document['expected_error'] = f'{type(error).__name__}: {error}'
    if expected is not None:
        accounted = {t: list(production.get(t, [])) + [a for _, a in removed.get(t, [])] for t in set(production) | set(removed)}
        derived = {t: list(expected.get(t, [])) + list(expected_impossible.get(t, [])) for t in set(expected) | set(expected_impossible)}
        pop = population(derived, accounted)
        refusals += pop['refusals']
        unproven = {t: [a for n, a in v if a not in set(expected_impossible.get(t, []))] for t, v in removed.items()}
        unproven = {t: v for t, v in unproven.items() if v}
        if unproven or any(set(v) - {a for _, a in removed.get(t, [])} for t, v in expected_impossible.items()):
            refusals.append('REFUSE_IMPOSSIBLE_UNPROVEN')
        document['population'] = dict(pop, impossible_unproven={t: v[:10] for t, v in unproven.items()})
    missing_scripts = sorted(t for t in production if t not in scripts)
    if missing_scripts:
        refusals.append('REFUSE_SCRIPT_MISSING')
    document['scripts_missing'] = missing_scripts

    # Execution: every production assignment, plus each script's recorded example (its drift witness).
    units = []
    for template in sorted(scripts):
        units.append((template, ()))
    for template in sorted(production):
        if template in scripts:
            units += [(template, a) for a in sorted(production[template]) if a != ()]
    consumed = {t for t, _ in units}
    unconsumed = sorted(t for t in production if t not in consumed)
    if unconsumed:
        refusals.append('REFUSE_SCRIPT_UNCONSUMED')
    representatives = set(adapter_units([t for t in production if t in scripts],
                                        {t: production[t] for t in production}))
    rep_results = {}
    if 'readers' in inject and 'maximum_pp' in inject:
        catalog, maximum_pp, new_history = None, inject['maximum_pp'], None   # diagnostic harness: no catalog compile
    else:
        catalog = G.real_catalog(source, root_path, root_path, node=node['_path'])
        top = {name: int(pp) for name, pp in zip(catalog.moves.names, list(catalog.device.max_pp))}
        maximum_pp = lambda key: top.get(key, 0)
        new_history = None if 'readers' in inject else G.history_factory(source)
    global _READERS, _MAXPP, _ROWS, _WORKER_RECEIPT, _WORKER_CHECKOUT_ROOT, _WORKER_MANIFEST, _WORKER_VERIFIED_CLOSURE
    _ROWS = rows_by_vid
    _READERS = inject['readers'] if 'readers' in inject else {'own_moves': G.make_own_moves_reader(new_history),
                                                              'wire': G.make_wire_reader(catalog, new_history)}
    _MAXPP = maximum_pp
    _WORKER_RECEIPT = None
    _WORKER_CHECKOUT_ROOT = REPO_ROOT
    _WORKER_MANIFEST = None
    _WORKER_VERIFIED_CLOSURE = {}
    driver_build: dict = {}
    reg_tree = (registration or {}).get('compiled_tree_sha256')
    reg_non_dist = (durable.get('executed') or {}).get('non_dist') if isinstance(durable.get('executed'), Mapping) else None
    simulate = inject['simulate'] if 'simulate' in inject else (
        lambda jobs: SIM.simulate(jobs, root_path, node, workers=workers,
                                  expected_compiled_tree=reg_tree, expected_non_dist=reg_non_dist,
                                  build_receipt=driver_build)
    )
    def keep(items):
        for i, job, result in items:
            if units[i] in representatives:
                rep_results[assignment_key(*units[i])] = result
    worker_summary = None
    if 'readers' in inject:
        # injected readers are compared in this process (the diagnostic harness)
        def on_reached(items):
            keep(items)
            return [_compare_one((job, result)) for _, job, result in items]
        outcomes = execute(units, rows_by_vid, facts, simulate, on_reached, log=log, scripts=scripts)
    else:
        # the real readers in spawned workers, each verifying manifest/origins/fresh-dex/runtime before any unit
        # (never forked from a process that has started JAX threads)
        ct_sha, _ = C.compiled_dist_manifest(root_path)
        expected_worker_runtime = {
            'node': document['node'],
            'source_hash': source.metadata.source_hash,
            'binding': binding,
            'compiled_tree_sha256': ct_sha,
            'catalog_sha256': _catalog_digest(catalog),
            'pressure_species_sha256': _pressure_species_digest(source),
        }
        parent_loaded = prov.get('loaded') or module_identity(sorted(set(MANDATORY_READERS) | set(MANDATORY_CHECKER)))
        expected_modules_sha = prov.get('modules_sha256') or _sha(
            sorted((k, v.get('origin'), v.get('sha256')) for k, v in parent_loaded.items())
        )
        with tempfile.TemporaryDirectory(prefix='a2-guard-workers-') as init_tmp:
            registry = WorkerRegistry(
                run_nonce=secrets.token_hex(16),
                manifest_sha256=prov.get('identity_sha256') if (qualifying or identity_sha256 is not None) else None,
                expected_modules_sha256=expected_modules_sha,
                expected_runtime_sha256=_sha(expected_worker_runtime),
                init_dir=Path(init_tmp),
            )
            with reader_pool(
                workers or 8, set_source, root, rows_by_vid,
                manifest_path=IDENTITY, declared_manifest_sha256=identity_sha256,
                run_nonce=registry.run_nonce, checkout_root=REPO_ROOT,
                expected_runtime=expected_worker_runtime, init_dir=Path(init_tmp),
                qualifying=qualifying,
            ) as pool:
                def on_reached(items):
                    keep(items)
                    try:
                        records = list(pool.map(_compare_one, [(job, result) for _, job, result in items], chunksize=8))
                    except Exception as error:   # noqa: BLE001 - worker provenance or pool failure refuses the run
                        registry.ingest_init_dir()
                        if not registry.worker_errors:
                            registry.worker_errors.append({'refusals': ['REFUSE_WORKER_PROVENANCE'],
                                                           'detail': f'{type(error).__name__}: {error}'[:300]})
                        return []
                    registry.ingest_init_dir()
                    for rec in records:
                        refusals.extend(registry.verify_comparison_receipt(rec))
                    return records
                outcomes = execute(units, rows_by_vid, facts, simulate, on_reached, log=log, scripts=scripts)
            registry.ingest_init_dir()
            refusals += registry.refusals()
            worker_summary = registry.summary()

    # F13: Compare the census's executed scan digest and compiled tree, plus the driver's loaded implementation set.
    check_build = qualifying or bool((registration or {}).get('executed_sha256')) \
        or bool((registration or {}).get('compiled_tree_sha256')) or ('executed' in durable) \
        or (driver_build.get('ok') is False)
    build_refusals, build_detail = executed_build_check(
        durable, registration, driver_build if ('simulate' not in inject and (qualifying or driver_build)) else None,
    )
    if check_build:
        refusals += build_refusals
    document['executed_build'] = build_detail
    document['workers'] = worker_summary

    # Outcomes and the per-unit exact reader key sets.
    per_unit, counts = [], Counter()
    mismatch_branches, totals = set(), Counter()
    for i, (template, assignment) in enumerate(units):
        o = outcomes.get(i, {'outcome': 'ERROR', 'reason': 'unsettled'})
        counts[o['outcome']] += 1
        record = {'template': template, 'assignment': assignment_key(template, assignment), **{k: v for k, v in o.items() if k != 'compare'}}
        c = o.get('compare')
        if c is not None:
            for k in ('expected', 'observed', 'missing', 'extra', 'duplicate', 'mismatches', 'roster', 'errors', 'effective'):
                totals[k] += c['counts'][k]
            record['compare'] = c
            if c['counts']['mismatches']:
                mismatch_branches.add(scripts[template].family)
        per_unit.append(record)
    if counts['NOT_REACHED']:
        refusals.append('REFUSE_NOT_REACHED')
    if counts['ERROR']:
        refusals.append('REFUSE_EXECUTION_ERROR')
    for name, code in (('missing', 'REFUSE_KEYSET_MISSING'), ('extra', 'REFUSE_KEYSET_EXTRA'),
                       ('duplicate', 'REFUSE_KEYSET_DUPLICATE'), ('roster', 'REFUSE_READER_ROSTER'),
                       ('errors', 'REFUSE_READER_ERROR'), ('effective', 'REFUSE_EFFECTIVE_REQUEST')):
        if totals[name]:
            refusals.append(code)
    refusals += [f'REFUSE_READER_MISMATCH_{b}' for b in sorted(mismatch_branches)]
    exercised = sorted({r for u in per_unit for r in (u.get('compare') or {}).get('readers', [])})
    if exercised != sorted(READERS):
        refusals.append('REFUSE_READER_COVERAGE')
    results_path = out_dir / 'guard_units.jsonl'
    results_path.write_text(''.join(json.dumps(u, sort_keys=True, default=str) + '\n' for u in per_unit))

    # Drift witnesses: the recorded examples reproduce their registered recordings and runtime metadata in this run.
    witness_runtime = {'schema': WITNESS_SCHEMA, 'mechanics_revision': G.MECHANICS_REVISION,
                       'driver_sha256': SIM.DRIVER_SHA256, 'node': document['node']}
    if record_witnesses is not None:
        _, current = witness_check(outcomes, units, None)
        record_witnesses.write_text(json.dumps({**witness_runtime, 'witnesses': current['current']},
                                               indent=1, sort_keys=True) + '\n')
    registered = inject['witnesses'] if 'witnesses' in inject else (json.loads(WITNESSES.read_text()) if WITNESSES.is_file() else None)
    w_refusals, witness_detail = witness_check(outcomes, units, registered, runtime=witness_runtime)
    refusals += w_refusals

    # F6: independent allowlist-to-evidence obligation discharge (consumes by_token and verified population receipts).
    from gpu_engine import a2_source_guard_obligations as O
    ob_spec = inject['branch_spec'] if 'branch_spec' in inject else json.loads((HERE / 'a2_source_guard_branch_spec.json').read_text())
    ob_allowlist = inject['allowlist'] if 'allowlist' in inject else allowlist['document']
    ob_receipts = inject['obligation_receipts'] if 'obligation_receipts' in inject else O.receipts_from_outcomes(
        units, outcomes, ob_spec, production_templates=production, scripts=scripts,
    )
    ob_impossible = obligations.get('impossible') if expected is not None and isinstance(obligations, Mapping) else None
    ob_verified_witnesses = None
    if isinstance(registered, Mapping) and isinstance(registered.get('witnesses'), Mapping):
        drifted = set((witness_detail.get('drift') or {}).keys())
        ob_verified_witnesses = set(registered['witnesses'].keys()) - drifted
    ob_report = O.evaluate_allowlist_obligations(
        census,
        ob_spec,
        ob_allowlist,
        ob_receipts,
        registration=registration,
        impossible=ob_impossible,
        verified_witnesses=ob_verified_witnesses,
        by_token=by_token,
        registered_witnesses=registered,
    )
    refusals += ob_report['refusals']
    (out_dir / 'allowlist_obligations.json').write_text(json.dumps(ob_report, indent=1, sort_keys=True, default=str) + '\n')
    document['allowlist_obligations'] = {
        'schema': ob_report['schema'],
        'counts': ob_report['counts'],
        'representatives': ob_report['representatives'],
        'expected': ob_report['expected'],
        'discharged': ob_report['discharged'],
        'impossible': ob_report['impossible'],
        'closed': ob_report['closed'],
        'inert': ob_report['inert'],
        'missing': ob_report['missing'],
        'refusals': ob_report['refusals'],
        'sha256': hashlib.sha256((out_dir / 'allowlist_obligations.json').read_bytes()).hexdigest(),
    }

    # R6: the adapter leg on unmodified recordings with production input handling.
    expected_reps = (
        sorted(adapter_units([t for t in expected if t in scripts], expected))
        if expected is not None else sorted(representatives)
    )
    prod_reps = sorted(representatives)
    if expected is not None:
        if set(expected_reps) - set(prod_reps):
            refusals.append('REFUSE_ADAPTER_KEYSET_MISSING')
        if set(prod_reps) - set(expected_reps):
            refusals.append('REFUSE_ADAPTER_KEYSET_EXTRA')
    try:
        from pokezero.live_protocol_actor import _actionable
        if 'adapter' in inject:
            leg = inject['adapter'](expected_reps, rep_results, _READERS, maximum_pp, _actionable)
        else:
            leg = adapter_leg(expected_reps, rep_results,
                              G.compile_self_moves_catalog(source, root_path, root_path, node=node['_path']),
                              _READERS, maximum_pp, _actionable)
        gate_expected, gate_errors, _ = adapter_obligations(expected_reps, rep_results, _actionable)
        gate_refusals = list(leg.get('refusals') or [])
        if gate_errors and 'REFUSE_ADAPTER_ERROR' not in gate_refusals:
            gate_refusals.append('REFUSE_ADAPTER_ERROR')
        if (not expected_reps or not gate_expected
                or leg.get('units') != len(expected_reps)
                or leg.get('expected_keys') != len(gate_expected)
                or int(leg.get('observed_keys') or 0) < len(gate_expected)):
            if 'REFUSE_ADAPTER_KEYSET_MISSING' not in gate_refusals:
                gate_refusals.append('REFUSE_ADAPTER_KEYSET_MISSING')
        leg = dict(leg, refusals=sorted(set(gate_refusals)))
    except Exception as error:   # noqa: BLE001 - import failure or adapter failure refuses, never falls back
        leg = {'refusals': ['REFUSE_ADAPTER_ERROR'], 'error': f'{type(error).__name__}: {error}'}
    refusals += leg['refusals']
    (out_dir / 'adapter_leg.json').write_text(json.dumps(leg, sort_keys=True, default=str) + '\n')

    # R10: the device-anchor inventory the acceptance gate must cover.
    inventory = [{'template': t, 'family': scripts[t].family, 'context': scripts[t].ctx,
                  'move_role': scripts[t].move_holder, 'consequence': 'own real-slot PP (S-PP.effective own)'}
                 for t in sorted(production) if t in scripts]
    (out_dir / 'anchor_inventory.json').write_text(json.dumps(inventory, indent=1, sort_keys=True) + '\n')

    # R8: the registered prerequisites (bound to this run's verified mechanics root).
    try:
        if 'prerequisites' in inject:
            prerequisites = inject['prerequisites']
        else:
            from gpu_engine import a2_source_guard_diagnostic as D
            prerequisites = G.run_prerequisites(D, source=source, mechanics_root=root_path)
    except Exception as error:   # noqa: BLE001
        prerequisites = {'status': 'error', 'error': f'{type(error).__name__}: {error}'}
    if prerequisites.get('status') != 'passed':
        refusals.append('REFUSE_PREREQUISITE')

    # F12 4.5: Verify post-run source tree immutability (when qualifying) and record parent import closure separately.
    if qualifying and arch_detail.get('source_tree_sha256_before') is not None:
        tree_after = source_tree_sha256(REPO_ROOT)
        mutated = tree_after != arch_detail['source_tree_sha256_before']
        arch_detail['source_tree_sha256_after'] = tree_after
        arch_detail['source_mutated'] = mutated
        if mutated:
            refusals.append('REFUSE_SOURCE_MUTATED')
    document['import_closure'] = repo_import_closure(checkout_root=REPO_ROOT)

    document.update(outcomes=dict(counts), reader_keys=dict(totals), readers_exercised=exercised,
                    results_sha256=hashlib.sha256(results_path.read_bytes()).hexdigest(),
                    witnesses=witness_detail, adapter_leg={k: leg.get(k) for k in ('units', 'expected_keys', 'observed_keys',
                                                                                    'difference_count', 'rows_sha256', 'refusals', 'error')},
                    adapter_leg_sha256=hashlib.sha256((out_dir / 'adapter_leg.json').read_bytes()).hexdigest(),
                    anchor_inventory_sha256=hashlib.sha256((out_dir / 'anchor_inventory.json').read_bytes()).hexdigest(),
                    prerequisites=prerequisites, refusals=sorted(set(refusals)))
    return (G.REFUSE if document['refusals'] else G.PASS), document


_READERS: Mapping = {}
_MAXPP: Callable = lambda key: 0
_WORKER_RECEIPT: str | None = None
_WORKER_CHECKOUT_ROOT: Path = REPO_ROOT
_WORKER_MANIFEST: Mapping | None = None
_WORKER_VERIFIED_CLOSURE: dict[str, str] = {}


def _verify_worker_post_closure() -> str | None:
    """Verify any repository module lazily imported during comparison execution (F12 4.3)."""
    if _WORKER_RECEIPT is None:
        return None
    closure = repo_import_closure(checkout_root=_WORKER_CHECKOUT_ROOT)
    origins = closure['origins']
    if origins != _WORKER_VERIFIED_CLOSURE:
        if isinstance(_WORKER_MANIFEST, Mapping):
            for group, code in (('readers', 'REFUSE_READER_IDENTITY'), ('checker', 'REFUSE_CHECKER_IDENTITY')):
                entries = _WORKER_MANIFEST.get(group) or {}
                for name, spec_entry in entries.items():
                    if name in origins and isinstance(spec_entry, Mapping):
                        if origins[name] != spec_entry.get('sha256'):
                            raise WorkerProvenanceError([code], {'lazy_module': name})
        _WORKER_VERIFIED_CLOSURE.clear()
        _WORKER_VERIFIED_CLOSURE.update(origins)
    return closure['sha256']


def _compare_one(args) -> dict:
    """One REACHED unit, in a worker: the effective-request check, both readers, the exact per-unit key set, and
    the worker provenance receipt bound to this run."""
    job, result = args
    by_vid = _ROWS
    expected = expected_unit_keys(job, result, by_vid)
    c = compare_readers(job, result, _READERS, _MAXPP)
    counts_ = Counter(c['observed'])
    observed = set(counts_)
    effective = effective_request_problems(result)
    post_closure_sha = _verify_worker_post_closure()
    return {'readers': sorted({k[1] for k in observed}),
            'counts': {'expected': len(expected), 'observed': len(c['observed']), 'missing': len(expected - observed),
                       'extra': len(observed - expected), 'duplicate': sum(1 for n in counts_.values() if n > 1),
                       'mismatches': len(c['mismatches']), 'roster': len(c['roster']), 'errors': len(c['errors']),
                       'effective': len(effective)},
            'mismatches': c['mismatches'][:10], 'roster': c['roster'][:5], 'errors': c['errors'][:5],
            'effective': effective[:3], 'missing': sorted(expected - observed)[:10], 'extra': sorted(observed - expected)[:10],
            'keys_sha256': _sha(sorted(observed)),
            'worker_receipt': _WORKER_RECEIPT,
            'worker_closure_sha256': post_closure_sha}


_ROWS: Mapping = {}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--set-source', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--identity-sha256', default=None, help='the registered sha256 of a2_source_guard_identity.json')
    parser.add_argument('--source-commit', default=None, help='preregistered 40-hex commit matching V2_SOURCE_COMMIT')
    parser.add_argument('--archive-sha256', default=None, help='preregistered 64-hex archive digest matching V2_ARCHIVE_SHA256')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--record-witnesses', default=None, help='non-qualifying: write the witness file here')
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    code, document = run(args.set_source, args.root, out, identity_sha256=args.identity_sha256, workers=args.workers,
                         record_witnesses=Path(args.record_witnesses) if args.record_witnesses else None,
                         source_commit=args.source_commit, archive_sha256=args.archive_sha256)
    (out / 'guard.json').write_text(json.dumps(document, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'exit': code, 'outcomes': document.get('outcomes'), 'refusals': document.get('refusals'),
                      'error': document.get('error')}, default=str))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
