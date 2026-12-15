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
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from gpu_engine import a2_source_guard_scripts as S
from gpu_engine import a2_source_guard_sim as SIM

SCHEMA = 'pokezero.a2.source_guard.v3'
READERS = ('own_moves', 'wire')
CHUNK = 960
HERE = Path(__file__).resolve().parent
WITNESSES = HERE / 'a2_source_guard_witnesses.json'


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
def witness_check(outcomes: Mapping, units: Sequence[tuple], registered: Mapping | None) -> tuple[list, dict]:
    """Each pinned assignment (the recorded example) must reproduce its registered recording digest, in this run."""
    current = {}
    for i, (template, assignment) in enumerate(units):
        if assignment == () and outcomes.get(i, {}).get('outcome') == 'REACHED':
            o = outcomes[i]
            current[template] = {'setup': o['setup'], 'seed': o['seed'], 'recording_sha256': o['recording_sha256']}
    if registered is None:
        return ['REFUSE_WITNESS_UNREGISTERED'], {'current': current}
    drift = {t: {'registered': registered['witnesses'].get(t), 'current': current.get(t)}
             for t in sorted(set(registered['witnesses']) | set(current))
             if registered['witnesses'].get(t) != current.get(t)}
    return (['REFUSE_WITNESS_DRIFT'] if drift else []), {'drift': drift, 'witnesses': len(current)}


def reader_pool(workers: int, set_source: str, root: str, rows_by_vid: Mapping):
    return concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                                  initializer=_init_reader_worker, initargs=(set_source, str(root), dict(rows_by_vid)))


def _init_reader_worker(set_source: str, root: str, rows_by_vid: Mapping) -> None:
    """A reader worker: the production catalog and both real readers, built from the bound source."""
    global _READERS, _MAXPP, _ROWS
    from gpu_engine import a2_source_census as C
    from gpu_engine import a2_source_guard as G
    source, _, _ = C.bound_source(set_source, Path(root))
    catalog = G.real_catalog(source, Path(root), Path(root))
    top = {name: int(pp) for name, pp in zip(catalog.moves.names, list(catalog.device.max_pp))}
    _MAXPP = lambda key: top.get(key, 0)
    new_history = G.history_factory(source)
    _READERS = {'own_moves': G.make_own_moves_reader(new_history), 'wire': G.make_wire_reader(catalog, new_history)}
    _ROWS = rows_by_vid


# ------------------------------------------------------------------------------------------------ provenance
IDENTITY = HERE / 'a2_source_guard_identity.json'
READER_MODULES = ('pokezero.own_moves', 'gpu_engine.private_self_moves', 'gpu_engine.public_wire',
                  'pokezero.recorded_encoder_runner', 'pokezero.belief')


def module_identity(names: Sequence[str]) -> dict:
    import importlib
    out = {}
    for name in names:
        module = importlib.import_module(name)
        origin = Path(module.__spec__.origin).resolve()
        out[name] = {'sha256': hashlib.sha256(origin.read_bytes()).hexdigest(), 'file': origin.name}
    return out


def provenance_check(declared_sha256: str | None, path: Path = IDENTITY) -> tuple[list, dict]:
    """The integrated reader and checker identity, declared in a frozen file whose sha256 is registered separately
    (``declared_sha256``); the modules actually loaded must equal it."""
    if not path.is_file():
        return ['REFUSE_IDENTITY_MISSING'], {}
    raw = path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if declared_sha256 is None or actual_sha != declared_sha256:
        return ['REFUSE_IDENTITY_UNDECLARED'], {'identity_sha256': actual_sha, 'declared': declared_sha256}
    declared = json.loads(raw)
    loaded = module_identity(sorted(set(declared.get('readers', {})) | set(declared.get('checker', {}))))
    refusals, diff = [], {}
    for group, code in (('readers', 'REFUSE_READER_IDENTITY'), ('checker', 'REFUSE_CHECKER_IDENTITY')):
        for name, sha in sorted((declared.get(group) or {}).items()):
            if loaded[name]['sha256'] != sha:
                diff[name] = {'declared': sha, 'loaded': loaded[name]['sha256']}
                if code not in refusals:
                    refusals.append(code)
    files = {}
    for rel, sha in sorted((declared.get('inputs') or {}).items()):
        p = HERE.parent / rel
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        files[rel] = got
        if got != sha:
            diff[rel] = {'declared': sha, 'loaded': got}
            if 'REFUSE_INPUT_IDENTITY' not in refusals:
                refusals.append('REFUSE_INPUT_IDENTITY')
    return refusals, {'identity_sha256': actual_sha, 'loaded': loaded, 'inputs': files, 'differences': diff}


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
        record_witnesses: Path | None = None, log: Callable = print) -> tuple[int, dict]:
    """The QUALIFYING run: nothing is injectable. ``record_witnesses`` (non-qualifying) writes the witness file."""
    return _evaluate(set_source, root, out_dir, identity_sha256=identity_sha256, workers=workers,
                     record_witnesses=record_witnesses, log=log, inject=None)


def _evaluate(set_source: str, root: str, out_dir: Path, *, identity_sha256: str | None, workers: int | None,
              record_witnesses: Path | None, log: Callable, inject: Mapping | None) -> tuple[int, dict]:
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
    census_path = out_dir / 'source_census.json'
    census_path.write_text(json.dumps(census, sort_keys=True) + '\n')
    node = SIM.node_identity()
    document.update(source_hash=census.get('source_hash'), binding=census.get('binding'), executed=census.get('executed'),
                    node={k: v for k, v in node.items() if not k.startswith('_')}, census_sha256=_sha(census))
    rows_by_vid = {r['variant_id']: r for r in census['rows']}
    facts = {m: (e.get('signature') or {}).get('facts') or {} for m, e in census['tokens']['moves'].items()}

    # R9 provenance first: nothing counts on an undeclared reader or checker.
    prov_refusals, prov = provenance_check(identity_sha256)
    refusals += prov_refusals if qualifying else []
    document['provenance'] = prov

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
    new_history = G.history_factory(source)
    if 'readers' in inject and 'maximum_pp' in inject:
        catalog, maximum_pp = None, inject['maximum_pp']      # the diagnostic harness: no production catalog compile
    else:
        catalog = G.real_catalog(source, root_path, root_path)
        top = {name: int(pp) for name, pp in zip(catalog.moves.names, list(catalog.device.max_pp))}
        maximum_pp = lambda key: top.get(key, 0)
    global _READERS, _MAXPP, _ROWS
    _ROWS = rows_by_vid
    _READERS = inject['readers'] if 'readers' in inject else {'own_moves': G.make_own_moves_reader(new_history),
                                                              'wire': G.make_wire_reader(catalog, new_history)}
    _MAXPP = maximum_pp
    simulate = inject['simulate'] if 'simulate' in inject else (lambda jobs: SIM.simulate(jobs, root_path, node, workers=workers))
    def keep(items):
        for i, job, result in items:
            if units[i] in representatives:
                rep_results[assignment_key(*units[i])] = result
    if 'readers' in inject:
        # injected readers are compared in this process (the diagnostic harness)
        def on_reached(items):
            keep(items)
            return [_compare_one((job, result)) for _, job, result in items]
        outcomes = execute(units, rows_by_vid, facts, simulate, on_reached, log=log, scripts=scripts)
    else:
        # the real readers in spawned workers, each building its own catalog and readers from the bound source
        # (never forked from a process that has started JAX threads)
        with reader_pool(workers or 8, set_source, root, rows_by_vid) as pool:
            def on_reached(items):
                keep(items)
                return list(pool.map(_compare_one, [(job, result) for _, job, result in items], chunksize=8))
            outcomes = execute(units, rows_by_vid, facts, simulate, on_reached, log=log, scripts=scripts)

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

    # Drift witnesses: the recorded examples reproduce their registered recordings in this run.
    if record_witnesses is not None:
        _, current = witness_check(outcomes, units, None)
        record_witnesses.write_text(json.dumps({'schema': 'pokezero.a2.source_guard_witnesses.v1',
                                                'mechanics_revision': G.MECHANICS_REVISION, 'driver_sha256': SIM.DRIVER_SHA256,
                                                'node': document['node'], 'witnesses': current['current']},
                                               indent=1, sort_keys=True) + '\n')
    registered = inject['witnesses'] if 'witnesses' in inject else (json.loads(WITNESSES.read_text()) if WITNESSES.is_file() else None)
    w_refusals, witness_detail = witness_check(outcomes, units, registered)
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
            leg = adapter_leg(expected_reps, rep_results, G.compile_self_moves_catalog(source, root_path, root_path),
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

    # R8: the registered prerequisites.
    try:
        if 'prerequisites' in inject:
            prerequisites = inject['prerequisites']
        else:
            from gpu_engine import a2_source_guard_diagnostic as D
            prerequisites = G.run_prerequisites(D, source=source)
    except Exception as error:   # noqa: BLE001
        prerequisites = {'status': 'error', 'error': f'{type(error).__name__}: {error}'}
    if prerequisites.get('status') != 'passed':
        refusals.append('REFUSE_PREREQUISITE')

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


def _compare_one(args) -> dict:
    """One REACHED unit, in a worker: the effective-request check, both readers, and the exact per-unit key set."""
    job, result = args
    by_vid = _ROWS
    expected = expected_unit_keys(job, result, by_vid)
    c = compare_readers(job, result, _READERS, _MAXPP)
    counts_ = Counter(c['observed'])
    observed = set(counts_)
    effective = effective_request_problems(result)
    return {'readers': sorted({k[1] for k in observed}),
            'counts': {'expected': len(expected), 'observed': len(c['observed']), 'missing': len(expected - observed),
                       'extra': len(observed - expected), 'duplicate': sum(1 for n in counts_.values() if n > 1),
                       'mismatches': len(c['mismatches']), 'roster': len(c['roster']), 'errors': len(c['errors']),
                       'effective': len(effective)},
            'mismatches': c['mismatches'][:10], 'roster': c['roster'][:5], 'errors': c['errors'][:5],
            'effective': effective[:3], 'missing': sorted(expected - observed)[:10], 'extra': sorted(observed - expected)[:10],
            'keys_sha256': _sha(sorted(observed))}


_ROWS: Mapping = {}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--set-source', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--identity-sha256', default=None, help='the registered sha256 of a2_source_guard_identity.json')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--record-witnesses', default=None, help='non-qualifying: write the witness file here')
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    code, document = run(args.set_source, args.root, out, identity_sha256=args.identity_sha256, workers=args.workers,
                         record_witnesses=Path(args.record_witnesses) if args.record_witnesses else None)
    (out / 'guard.json').write_text(json.dumps(document, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'exit': code, 'outcomes': document.get('outcomes'), 'refusals': document.get('refusals'),
                      'error': document.get('error')}, default=str))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
