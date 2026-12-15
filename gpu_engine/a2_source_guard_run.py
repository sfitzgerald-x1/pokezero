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
from typing import Any, Callable, Mapping, Sequence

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
def effective_request_problems(result: Mapping) -> list:
    """The simulator's own active request against its effective (current) slot truth: ids and PP in slot order.
    Independent of the readers; a disagreement refuses (REFUSE_EFFECTIVE_REQUEST)."""
    problems = []
    for index, b in enumerate(result['boundaries']):
        req = b['request']
        if req.get('wait') or req.get('forceSwitch') or not req.get('active'):
            continue
        active = next((p for p in req['side']['pokemon'] if p.get('active')), None)
        if active is None:
            continue
        name = active['ident'].split(':', 1)[-1].strip()
        truth = b['truth']['p1'].get(name)
        moves = req['active'][0].get('moves') or []
        if truth is None or any('pp' not in m for m in moves) or len(moves) != len(truth['current']):
            continue          # a locked or charging request lists no PP: nothing to compare
        got = [(S._canon(canonical_label(m['id'])), m['pp']) for m in moves]
        want = [(S._canon(m), pp) for m, pp, _, _ in truth['current']]
        if got != want:
            problems.append({'boundary': index, 'member': name, 'request': got, 'truth': want})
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


def compare_readers(job: Mapping, result: Mapping, readers: Mapping[str, Callable], maximum_pp: Callable) -> dict:
    """Both real readers against the base (real-slot) oracle on every boundary and own member: an order-free bijection
    of canonical real move ids, then PP and validity per real slot."""
    observed, mismatches, roster, errors = [], [], [], []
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
            for name, truth in b['truth']['p1'].items():
                member = name.casefold()
                state = states.get(member)
                want = {m: pp for m, pp, _ in truth['base']}
                if state is None:
                    roster.append({'reader': reader_name, 'boundary': index, 'member': member, 'kind': 'missing',
                                   'expected_ids': sorted(want), 'observed_ids': None})
                    continue
                labels, pps = state
                got_ids = [canonical_label(x) for x in labels]
                # an untyped 'hiddenpower' label binds to the member's single typed Hidden Power slot
                typed = [m for m in want if m.startswith('hiddenpower')]
                got_ids = [typed[0] if g == 'hiddenpower' and len(typed) == 1 else g for g in got_ids]
                if Counter(got_ids) != Counter(list(want)):
                    kind = 'duplicate' if len(set(got_ids)) < len(got_ids) else ('wrong' if len(got_ids) == len(want) else 'missing')
                    roster.append({'reader': reader_name, 'boundary': index, 'member': member, 'kind': kind,
                                   'expected_ids': sorted(want), 'observed_ids': got_ids})
                for slot, move in enumerate(got_ids):
                    observed.append((index, reader_name, member, move))
                    expected_pp = want.get(move)
                    got = None if pps is None else pps[slot]
                    if expected_pp is None or got != expected_pp:
                        mismatches.append({'reader': reader_name, 'boundary': index, 'member': member, 'move': move,
                                           'expected': expected_pp, 'observed': got,
                                           'kind': 'invalid' if got is None else 'value'})
    return {'observed': observed, 'mismatches': mismatches, 'roster': roster, 'errors': errors}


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


def adapter_leg(units: Sequence[tuple], results: Mapping, encoder_catalog, readers: Mapping[str, Callable],
                maximum_pp: Callable, actionable: Callable[[Mapping], bool]) -> dict:
    """Each representative battle through the production JaxRecordedAdapter exactly as the live backend ingests it:
    the raw owner channel split at its requests, every non-request segment fed, and an encode only at an actionable
    request (WAIT requests are parsed and not encoded, and so never enter the adapter's own history). The encoded own
    columns are compared with both readers' outputs; the expected key set is (unit, decision boundary, reader, member)."""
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
    expected, observed, differences, rows = set(), [], [], []
    adapter = JaxRecordedAdapter(encoder_catalog, owner_side=0)
    for n, (template, assignment) in enumerate(units, 1):
        name = assignment_key(template, assignment)
        result = results.get(name)
        if result is None:
            differences.append({'unit': name, 'adapter_error': 'no REACHED battle for the representative'})
            continue
        decisions = [i for i, b in enumerate(result['boundaries']) if actionable(b['request'])]
        members = [p['ident'].split(':', 1)[-1].strip().casefold() for p in result['boundaries'][0]['request']['side']['pokemon']]
        expected |= {(name, i, r, m) for i in decisions for r in READERS for m in members}
        try:
            adapter.reset(stream_id=n, battle_id=f'source-guard-adapter-{n}')
            raw = result['raw_lines']
            requests = [b['raw_line'] for b in result['boundaries']]
            for i, b in zip(requests, result['boundaries']):
                if not raw[i].startswith('|request|') or json.loads(raw[i][len('|request|'):]) != b['request']:
                    raise ValueError(f'the raw request at {i} differs from the request delivered at its boundary')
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
        except Exception as error:   # noqa: BLE001 - an adapter refusal is a difference by name, with its cause
            cause = error.__cause__ or error.__context__
            differences.append({'unit': name, 'adapter_error': f'{type(error).__name__}: {error}',
                                'cause': None if cause is None else f'{type(cause).__name__}: {cause}'})
    counts = Counter(observed)
    missing, extra = sorted(expected - set(counts)), sorted(set(counts) - expected)
    duplicate = sorted(k for k, n in counts.items() if n > 1)
    refusals = []
    if missing:
        refusals.append('REFUSE_ADAPTER_KEYSET_MISSING')
    if extra:
        refusals.append('REFUSE_ADAPTER_KEYSET_EXTRA')
    if duplicate:
        refusals.append('REFUSE_ADAPTER_KEYSET_DUPLICATE')
    if any('adapter_error' in d for d in differences):
        refusals.append('REFUSE_ADAPTER_ERROR')
    if any('adapter_error' not in d for d in differences):
        refusals.append('REFUSE_ADAPTER_EQUIVALENCE')
    return {'units': len(units), 'expected_keys': len(expected), 'observed_keys': len(observed),
            'missing': missing[:50], 'extra': extra[:50], 'duplicate': duplicate[:50],
            'differences': differences[:100], 'difference_count': len(differences), 'rows_sha256': _sha(rows),
            'refusals': refusals}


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
    try:
        from pokezero.live_protocol_actor import _actionable
    except ImportError:
        _actionable = lambda request: not request.get('wait')
    try:
        if 'adapter' in inject:
            leg = inject['adapter'](sorted(representatives), rep_results, _READERS, maximum_pp, _actionable)
        else:
            leg = adapter_leg(sorted(representatives), rep_results, G.compile_self_moves_catalog(source, root_path, root_path),
                              _READERS, maximum_pp, _actionable)
    except Exception as error:   # noqa: BLE001 - the leg must run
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
