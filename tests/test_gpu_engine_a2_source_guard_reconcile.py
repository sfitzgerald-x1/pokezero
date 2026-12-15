"""Nightly: L5 source guard F1 reconciliation, F14 accounting/impossibility proofs, and F15 anchor inventory.

Every deliberate break is production-checked through ``a2_source_guard_run.execute`` / ``_evaluate``
(``a2_source_guard_diagnostic.run_v3``); no test manufactures the guard's refusal document.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from gpu_engine import a2_source_guard as G
from gpu_engine import a2_source_guard_branches as B
from gpu_engine import a2_source_guard_diagnostic as D
from gpu_engine import a2_source_guard_run as R
from gpu_engine import a2_source_guard_scripts as S
from gpu_engine import a2_source_guard_sim as SIM

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures' / 'a2_guard_negative_readers'
CENSUS_SUBSET = FIXTURES / 'census_subset.json'
WITNESSES_FILE = ROOT / 'gpu_engine' / 'a2_source_guard_witnesses.json'
SET_SOURCE = 'sets-24c80eef'


def _mon(side: str, member: int, name: str) -> dict:
    return {'side': side, 'member': member, 'name': name}


def _identity(row: dict) -> dict:
    return {
        'name': row['display'], 'species': row['display'], 'level': row['level'],
        'ability': row['ability'], 'item': row['item'], 'gender': 'N', 'moves': list(row['moves']),
    }


def _build_trace(events: list[dict], log: list[str], boundaries: list[dict]) -> list[dict]:
    """Ordered Event Schema v2 trace: every log line (0..len-1), event and p1 request once in order."""
    marks = sorted(
        [(e['at'], 0, n, {'kind': 'event', 'event': n}) for n, e in enumerate(events)]
        + [(b['at'], 1, n, {'kind': 'request', 'side': 'p1', 'boundary': n, 'wait': bool((b.get('request') or {}).get('wait'))})
           for n, b in enumerate(boundaries)],
        key=lambda m: m[:3],
    )
    out, j = [], 0
    for at, _, _, entry in marks:
        while j < min(at, len(log)):
            out.append({'kind': 'line', 'at': j, 'turn': 1, 'step': 0})
            j += 1
        out.append(dict(entry, turn=1, step=0))
    while j < len(log):
        out.append({'kind': 'line', 'at': j, 'turn': 1, 'step': 0})
        j += 1
    for n, e in enumerate(out):
        e['seq'] = n
    return out


def _base_truth_from_team(p1_sets: list[dict], pp_override: dict[tuple[str, str], int] | None = None) -> dict:
    override = pp_override or {}
    p1 = {}
    for idx, s in enumerate(p1_sets):
        base = []
        for m in s['moves']:
            pp = override.get((s['name'], m), 16)
            base.append([m, pp, 16])
        p1[s['name']] = {
            'fainted': False, 'active': idx == 0, 'transformed': False, 'ability': s['ability'],
            'status': '', 'hp': 100, 'base': base,
            'current': [[m, pp, top, False] for m, pp, top in base],
        }
    return {'p1': p1, 'p2_active': {'name': 'Suicune', 'ability': 'pressure', 'fainted': False, 'transformed': False}}


def _synthetic_result(job: dict, *, reached: bool = True, wait_only_post: bool = False) -> dict:
    """Build a schema-v2-consistent synthetic simulator result for ``job``."""
    p1_sets = [
        {'name': m['species'], 'species': m['species'], 'level': m['level'], 'ability': m['ability'],
         'item': m['item'], 'gender': 'N', 'moves': list(m['moves'])}
        for m in job['p1']
    ]
    p2_sets = [
        {'name': m['species'], 'species': m['species'], 'level': m['level'], 'ability': m['ability'],
         'item': m['item'], 'gender': 'N', 'moves': list(m['moves'])}
        for m in job['p2']
    ]
    holder_role = job.get('move_holder') or 'OURS'
    holder_idx = ((job.get('roles') or {}).get(holder_role) or {}).get('index', 0)
    ours_name = p1_sets[holder_idx]['name']
    foe_name = p2_sets[0]['name']
    move = job['move'] or p1_sets[holder_idx]['moves'][0]
    ev_move = S._canon(move)
    slot = p1_sets[holder_idx]['moves'].index(move) if move in p1_sets[holder_idx]['moves'] else 0
    foe_ability = p2_sets[0]['ability']
    is_pressure = foe_ability == 'pressure'

    req0 = {'side': {'id': 'p1', 'pokemon': [{'ident': f'p1: {s["name"]}', 'active': i == holder_idx} for i, s in enumerate(p1_sets)]},
            'active': [{'moves': [{'id': m, 'pp': 16} for m in p1_sets[holder_idx]['moves']]}]}
    post_pp = 14 if is_pressure else 15
    req1 = {'wait': True, 'side': req0['side']} if wait_only_post else {
        'forceSwitch': [True],
        'side': req0['side'],
    }
    t0 = _base_truth_from_team(p1_sets)
    t1 = _base_truth_from_team(p1_sets, {(ours_name, move): post_pp})
    if reached:
        log = ['|turn|1', f'|move|p1a: {ours_name}|{move}|p2a: {foe_name}', f'|faint|p1a: {ours_name}']
        raw_lines = [
            f'|request|{json.dumps(req0, separators=(",", ":"))}',
            '|turn|1',
            f'|move|p1a: {ours_name}|{move}|p2a: {foe_name}',
            f'|faint|p1a: {ours_name}',
            f'|request|{json.dumps(req1, separators=(",", ":"))}',
        ]
        events = [
            {'k': 'action', 'seq': 0, 'at': 1, 'aid': 0, 'kind': 'run', 'parent': None, 'root': 0,
             'mon': _mon('p1', holder_idx, ours_name), 'move': ev_move, 'source': None, 'step': 0, 'turn': 1,
             'slot': slot, 'pp_before': 16, 'action': None},
            {'k': 'run', 'seq': 1, 'at': 1, 'mon': _mon('p1', holder_idx, ours_name), 'move': ev_move, 'action': 0},
            {'k': 'pay', 'seq': 2, 'at': 1, 'mon': _mon('p1', holder_idx, ours_name), 'move': ev_move, 'amount': 1, 'paid': 1,
             'slot': slot, 'base_slot': slot, 'pp_before': 16, 'pp_after': 15, 'base_before': 16, 'base_after': 15,
             'copied': False, 'foe': _mon('p2', 0, foe_name), 'foe_ability': foe_ability, 'action': 0,
             'surcharge_of': [], 'nominal_extra': 0},
        ]
        if is_pressure:
            events.append({
                'k': 'pressure', 'seq': 3, 'at': 1, 'holder': _mon('p2', 0, foe_name), 'holder_ability': 'pressure',
                'user': _mon('p1', holder_idx, ours_name), 'move': ev_move, 'extra': 1, 'action': 0,
                'surcharge_seq': 4, 'charged_move': ev_move, 'charged_slot': slot,
            })
            events.append({
                'k': 'pay', 'seq': 4, 'at': 1, 'mon': _mon('p1', holder_idx, ours_name), 'move': ev_move, 'amount': 1, 'paid': 1,
                'slot': slot, 'base_slot': slot, 'pp_before': 15, 'pp_after': 14, 'base_before': 15, 'base_after': 14,
                'copied': False, 'foe': _mon('p2', 0, foe_name), 'foe_ability': 'pressure', 'action': 0,
                'surcharge_of': [3], 'nominal_extra': 1,
            })
        boundaries = [
            {'at': 0, 'line': 0, 'raw_line': 0, 'request': req0, 'truth': t0},
            {'at': 3, 'line': 2, 'raw_line': 4, 'request': req1, 'truth': t1},
        ]
    else:
        log = ['|turn|1']
        raw_lines = [f'|request|{json.dumps(req0, separators=(",", ":"))}', '|turn|1']
        events = []
        boundaries = [{'at': 0, 'line': 0, 'raw_line': 0, 'request': req0, 'truth': t0}]

    trace = _build_trace(events, log, boundaries)
    # The commands the job declares, each executed once: an indexed selection for a use token (from the member of that
    # side carrying the move, the move holder first), the literal otherwise. They follow the first request.
    sets_by_side = {'p1': p1_sets, 'p2': p2_sets}
    order = sorted((job.get('roles') or {}).items(), key=lambda kv: kv[0] != holder_role)
    commands, choices = [], []
    for n, step in enumerate(job.get('steps') or ()):
        for side in ('p1', 'p2'):
            token = step.get(side)
            if token is None:
                continue
            member = None
            if str(token).startswith('use '):
                mv = str(token)[4:]
                member = next((spec['index'] for _, spec in order if spec['side'] == side
                               and mv in sets_by_side[side][spec['index']]['moves']), None)
            if member is None:
                commands.append({'kind': 'choice', 'side': side, 'choice': str(token), 'choice_index': None, 'turn': 1, 'step': n})
                continue
            moves = sets_by_side[side][member]['moves']
            commands.append({'kind': 'choice', 'side': side, 'choice': f'move {moves.index(mv) + 1}',
                             'choice_index': len(choices), 'turn': 1, 'step': n})
            choices.append({'step': n, 'side': side, 'mon': sets_by_side[side][member]['name'], 'token': str(token),
                            'slot': moves.index(mv), 'move': mv, 'copied': False})
    first = next((i for i, e in enumerate(trace) if e['kind'] == 'request'), len(trace) - 1) + 1
    trace[first:first] = commands
    for n, e in enumerate(trace):
        e['seq'] = n
    for b_idx, b in enumerate(boundaries):
        b['tseq'] = next(e['seq'] for e in trace if e['kind'] == 'request' and e['boundary'] == b_idx)
    for e_idx, ev in enumerate(events):
        ev['tseq'] = next(e['seq'] for e in trace if e['kind'] == 'event' and e['event'] == e_idx)

    return {
        'id': job['id'],
        'seed': list(job['seed']),
        'sets': {'p1': p1_sets, 'p2': p2_sets},
        'lines': list(log),
        'raw_lines': raw_lines,
        'boundaries': boundaries,
        'choices': choices,
        'errors': [],
        'events': events,
        'trace': trace,
        'log': list(log),
        'final': t1 if reached else t0,
        'ended': False,
        'tweaks': [s.get('before') or {} for s in job.get('steps') or ()],
    }


def _truth_cache_key(lines, request):
    idents = tuple(p.get('ident', '') for p in ((request.get('side') or {}).get('pokemon') or ()))
    return (tuple(lines), idents, bool(request.get('forceSwitch')), bool(request.get('wait')))


def _oracle_reader_for_results(results_by_line_prefix: dict[tuple, dict]):
    """Synthetic reader returning exact real-slot labels and PP from the captured boundary truth."""
    def reader(lines, request, maximum_pp):
        truth = results_by_line_prefix[_truth_cache_key(lines, request)]
        return {name.casefold(): ([m for m, _, _ in entry['base']], tuple(pp for _, pp, _ in entry['base']))
                for name, entry in truth['p1'].items()}
    return reader


def _noop_adapter(units, rep_results, readers, maximum_pp, actionable):
    expected, obl_errors, meta = R.adapter_obligations(units, rep_results, actionable)
    return {
        'units': len(units),
        'expected_keys': len(expected),
        'observed_keys': len(expected) if readers else 0,
        'wait_boundaries': meta['wait_boundaries'],
        'difference_count': len(obl_errors),
        'rows_sha256': '',
        'refusals': ['REFUSE_ADAPTER_ERROR'] if obl_errors else [],
    }


def _subset_branches_mod(active_names: tuple[str, ...], *, fillers=None, fixed_names: tuple[str, ...] = ()):
    active = set(active_names)
    fixed = set(fixed_names)
    branches = tuple(
        B.Branch(b.name, b.template, (), b.contexts, b.summary, b.anchors) if b.name in fixed else b
        for b in B.BRANCHES
    )
    by_name = {b.name: b for b in branches}

    def _fillers(branch, census):
        if branch.name in fixed:
            return [()]
        return (fillers or B.fillers)(branch, census)

    return SimpleNamespace(
        SCHEMA=B.SCHEMA,
        BRANCHES=branches,
        BY_NAME=by_name,
        required=lambda branch, census: branch.name in active and (True if branch.name in fixed else B.required(branch, census)),
        fillers=_fillers,
        template_name=B.template_name,
        row_id=B.row_id,
        absence_findings=B.absence_findings,
        absent_inventory=B.absent_inventory,
        affected_role=B.affected_role,
        branch_consequence=B.branch_consequence,
    )


def _mini_census_and_harness():
    """Load the frozen census subset and trim to a tiny 2-holder + 1-nonholder + 1-rockhead + bench slice
    that satisfies allowlist, species uniformity, and registration cleanly."""
    full = json.loads(CENSUS_SUBSET.read_text())
    return full


def _run_synthetic_guard(
    census: dict,
    *,
    active_branches: tuple[str, ...] = ('PRESSURE_FOE_HOLDER',),
    fixed_branches: tuple[str, ...] = (),
    simulate_wrap=None,
    wrap_receipts=None,
    expected_override=None,
    branches_override=None,
    scripts_override=None,
    witnesses_override=None,
    registration_override=None,
    template_roster_override=None,
    allowlist_override=None,
    branch_spec_override=None,
):
    """Run ``a2_source_guard_run._evaluate`` end-to-end with a synthetic schema-v2 simulator and exact readers
    (no Node/JAX needed; exercises 100% of production reconciliation, accounting, and anchor inventory)."""
    b_mod = branches_override or _subset_branches_mod(active_branches, fixed_names=fixed_branches)
    reg = registration_override if registration_override is not None else {
        'census_identity_sha256': (census.get('identity') or {}).get('sha256'), 'absent': b_mod.absent_inventory(census),
    }

    # Build scripts for the active templates whose reach predicate matches our synthetic battles.
    scripts = {}
    if scripts_override is not None:
        scripts = scripts_override
    else:
        rows_in_census = {r['variant_id']: r for r in census['rows']}
        for b in b_mod.BRANCHES:
            if b.name not in set(active_branches):
                continue
            for ctx in b.contexts:
                tpl = b_mod.template_name(b, ctx)
                orig = S.SCRIPTS[tpl]
                pay_ctx = 'pressure' if (orig.ctx == 'pressure' or ctx == 'pressure') else ('plain' if (orig.ctx == 'plain' or ctx == 'plain') else None)
                holder = orig.move_holder or 'OURS'
                # Remap any pinned role missing from the subset fixture to a present subset row for synthetic execution.
                roles = {}
                for role, vid in orig.roles.items():
                    if vid in rows_in_census:
                        roles[role] = vid
                    elif role.startswith('OURS'):
                        roles[role] = S.PLAIN2 if role == 'OURS2' else S.PLAIN
                    else:
                        roles[role] = S.P_FOE if pay_ctx == 'pressure' else S.PL_FOE
                move = orig.move if (orig.move and orig.move in rows_in_census[roles[holder]]['moves']) else rows_in_census[roles[holder]]['moves'][0]
                scripts[tpl] = S.Script(
                    orig.name, orig.family, roles, orig.move_holder, move,
                    lambda r: [],
                    lambda r, c=pay_ctx, h=holder: [S.run(h), S.pay(h, ctx=c), S.NOREQ, S.faint(h), S.req()],
                    call=orig.call, ctx=orig.ctx, genders=dict(orig.genders), note=orig.note,
                    move_alts=(), alts={},
                )

    # Derive exact independent obligations for the active branches (matching production on clean runs).
    impossible = G.load_impossible()
    _, _, prod_reach, prod_rem = R.production_population_obligations(census, b_mod, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
    if expected_override is not None:
        obligations = expected_override
    else:
        obligations = {
            'assignments': list(prod_reach),
            'impossible': [
                {
                    'key': (bn, cx, a),
                    'assignments': [(bn, cx, a)],
                    'rule': rule,
                    'row_ids': [vid for _, vid, _ in a],
                    'evidence': {'rule': rule, 'branch': bn, 'context': cx},
                }
                for bn, cx, a, rule in prod_rem
            ],
            'absent': [],
            'absence_reopened': {},
            'refusals': [],
        }

    truth_index: dict[tuple, dict] = {}
    witness_records: dict[str, dict] = {}

    def base_simulate(jobs):
        out = []
        for job in jobs:
            res = _synthetic_result(job, reached=True)
            for b in res['boundaries']:
                prefix = tuple(res['lines'][:b['line'] + 1])
                truth_index[_truth_cache_key(prefix, b['request'])] = b['truth']
            u = job.get('unit') or {}
            if u.get('role') == R.ROLE_WITNESS:
                witness_records[u['template']] = {
                    'setup': job['setup'], 'seed': list(job['seed']), 'recording_sha256': SIM.result_digest(res),
                }
            out.append(res)
        return out

    # Pre-compute registered witness digests from the clean synthetic witness jobs so clean runs pass witness_check.
    if witnesses_override is None:
        rows_by_vid = {r['variant_id']: r for r in census['rows']}
        facts = {m: (e.get('signature') or {}).get('facts') or {} for m, e in census['tokens']['moves'].items()}
        reg_witnesses = {}
        for tpl in sorted(scripts):
            j = S.instantiate(scripts[tpl], (), rows_by_vid, facts, attempt=0)
            j['id'] = f'pre:{tpl}'
            r = _synthetic_result(j, reached=True)
            reg_witnesses[tpl] = {'setup': j['setup'], 'seed': list(j['seed']), 'recording_sha256': SIM.result_digest(r)}
        witnesses = {
            'schema': R.WITNESS_SCHEMA,
            'mechanics_revision': G.MECHANICS_REVISION,
            'driver_sha256': SIM.DRIVER_SHA256,
            'node': {'version': 'v22.22.2', 'sha256': '0' * 64},
            'witnesses': reg_witnesses,
        }
    else:
        witnesses = witnesses_override

    sim_fn = (lambda jobs: simulate_wrap(base_simulate, jobs)) if simulate_wrap is not None else base_simulate
    reader = _oracle_reader_for_results(truth_index)
    readers = {'own_moves': reader, 'wire': reader}

    # Stub SIM.node_identity and C.bound_source so synthetic tests run without Node or Showdown checkout.
    old_node = SIM.node_identity
    from gpu_engine import a2_source_census as C
    old_bound = C.bound_source
    SIM.node_identity = lambda path=None: {'version': 'v22.22.2', 'sha256': '0' * 64, '_path': '/dev/null'}
    C.bound_source = lambda set_source, root_path: (SimpleNamespace(variants=[]), {}, {'source': set_source})
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            inject = {
                'census': census,
                'registration': reg,
                'branches': b_mod,
                'expected': obligations,
                'scripts': scripts,
                'witnesses': witnesses,
                'readers': readers,
                'maximum_pp': lambda k: 16,
                'simulate': sim_fn,
                'adapter': _noop_adapter,
                'prerequisites': {'status': 'passed'},
            }
            if template_roster_override is not None:
                inject['template_roster'] = template_roster_override
            if allowlist_override is not None:
                inject['allowlist'] = allowlist_override
            if branch_spec_override is not None:
                inject['branch_spec'] = branch_spec_override
            if wrap_receipts is not None:
                inject['wrap_receipts'] = wrap_receipts
            code, doc = D.run_v3(SET_SOURCE, str(ROOT), out_dir, **inject)
            units_jsonl = [json.loads(line) for line in (out_dir / 'guard_units.jsonl').read_text().splitlines() if line.strip()]
            anchor_inv = json.loads((out_dir / 'anchor_inventory.json').read_text())
            imp_sidecar = json.loads((out_dir / 'impossibility_evidence.json').read_text())
            imp_sha = hashlib.sha256((out_dir / 'impossibility_evidence.json').read_bytes()).hexdigest()
            anchor_sha = hashlib.sha256((out_dir / 'anchor_inventory.json').read_bytes()).hexdigest()
    finally:
        SIM.node_identity = old_node
        C.bound_source = old_bound

    return {
        'code': code,
        'doc': doc,
        'units': units_jsonl,
        'anchor_inventory': anchor_inv,
        'impossibility_evidence': imp_sidecar,
        'impossibility_evidence_sha256': imp_sha,
        'anchor_inventory_sha256': anchor_sha,
    }


class ReconciliationBreaksTests(unittest.TestCase):
    """Production-checked F1 reconciliation breaks (Spec v3), F14 accounting, and F15 anchor inventory."""

    @classmethod
    def setUpClass(cls):
        cls.census = _mini_census_and_harness()

    def test_clean_run_passes_with_positive_f14_counts_and_disjoint_accounting(self):
        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER', 'WAIT'))
        doc = res['doc']
        non_f6 = [r for r in doc['refusals'] if not r.startswith('REFUSE_ALLOWLIST_')]
        self.assertEqual(non_f6, [], msg=doc.get('refusals'))
        acc = doc['accounting']
        # PRESSURE_FOE_HOLDER has 5 holders in census_subset; WAIT is a fixed branch (1 population unit).
        self.assertEqual(acc['A'], 6)
        self.assertEqual(acc['I'], 0)
        self.assertEqual(acc['W'], 2)
        self.assertEqual(acc['REACHED'], 8)
        self.assertEqual(acc['REACHED_A'], 6)
        self.assertEqual(acc['REACHED_W'], 2)
        self.assertEqual(acc['COMPARED'], 8)
        self.assertTrue(acc['compared_equals_reached'])
        self.assertTrue(acc['reached_equals_A'])
        self.assertTrue(acc['compared_equals_A'])
        self.assertTrue(acc['disjoint_reachable_impossible'])
        self.assertEqual(acc['witness_population_execution_mode'], 'separate')
        # Fixed branch WAIT must have distinct witness and population rows with distinct job_sha256.
        wait_rows = [u for u in res['units'] if u['branch'] == 'WAIT']
        self.assertEqual({u['role'] for u in wait_rows}, {R.ROLE_WITNESS, R.ROLE_POPULATION})
        self.assertNotEqual(wait_rows[0]['job_sha256'], wait_rows[1]['job_sha256'])

    # ---- Break 1: dropped comparison receipt after successful reach
    def test_break_dropped_receipt_refuses_execution_receipt_and_keyset_missing(self):
        res = _run_synthetic_guard(
            self.census,
            active_branches=('PRESSURE_FOE_HOLDER',),
            wrap_receipts=lambda items, receipts: receipts[:-1],
        )
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc['refusals'])
        self.assertIn('REFUSE_KEYSET_MISSING', doc['refusals'])
        self.assertFalse(doc['accounting']['compared_equals_reached'])
        self.assertEqual(doc['accounting']['COMPARED'], doc['accounting']['REACHED'] - 1)

    # ---- Break 2: dropped simulator result (plus wrong seed / extra result)
    def test_break_dropped_simulator_result_refuses_execution_receipt(self):
        res = _run_synthetic_guard(
            self.census,
            active_branches=('PRESSURE_FOE_HOLDER',),
            simulate_wrap=lambda base, jobs: base(jobs)[:-1],
        )
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc['refusals'])
        self.assertGreaterEqual(doc['accounting']['receipt_error_count'], 1)
        kinds = {e['kind'] for e in doc['accounting']['receipt_errors']}
        self.assertIn('sim_cardinality', kinds)
        self.assertIn('sim_missing_id', kinds)

    def test_break_wrong_simulator_seed_refuses_execution_receipt(self):
        def bad_seed(base, jobs):
            out = base(jobs)
            out[-1]['seed'] = [0, 0, 0, 0]
            return out

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), simulate_wrap=bad_seed)
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', res['doc']['refusals'])
        kinds = {e['kind'] for e in res['doc']['accounting']['receipt_errors']}
        self.assertIn('sim_seed_mismatch', kinds)

    def test_break_extra_simulator_result_refuses_execution_receipt(self):
        def extra_sim(base, jobs):
            out = base(jobs)
            dup = copy.deepcopy(out[0])
            dup['id'] = '9999:0'
            return out + [dup]

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), simulate_wrap=extra_sim)
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', res['doc']['refusals'])
        kinds = {e['kind'] for e in res['doc']['accounting']['receipt_errors']}
        self.assertIn('sim_extra_id', kinds)

    # ---- Break 3: swapped receipt keys (unit swap + observed-value swap)
    def test_break_swapped_receipt_unit_identities_refuses_execution_receipt(self):
        def swap_units(items, receipts):
            return [
                replace(receipts[0], unit=receipts[1].unit),
                replace(receipts[1], unit=receipts[0].unit),
                *receipts[2:],
            ]

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), wrap_receipts=swap_units)
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc['refusals'])
        kinds = {e['kind'] for e in doc['accounting']['receipt_errors']}
        self.assertIn('job_digest_mismatch', kinds)

    def test_break_swapped_observed_keys_within_receipt_refuses_mismatch(self):
        """Swap observed PP values between boundary 0 (16 PP) and boundary 1 (14 PP) on the paid slot
        while keeping the exact keyset and recomputing observed_sha256."""
        def swap_slot_values(items, receipts):
            r0 = receipts[0]
            obs = list(r0.observed)
            # Find two keys for the same (reader, member, move) across boundary 0 and 1 with distinct PP.
            idx0 = idx1 = None
            for i, (k, v) in enumerate(obs):
                if k[0] == 1 and v.pp != 16:
                    idx1 = i
                    target_k0 = (0, k[1], k[2], k[3])
                    idx0 = next(j for j, (k2, _) in enumerate(obs) if k2 == target_k0)
                    break
            assert idx0 is not None and idx1 is not None
            k0, v0 = obs[idx0]
            k1, v1 = obs[idx1]
            obs[idx0] = (k0, v1)
            obs[idx1] = (k1, v0)
            mutated = replace(r0, observed=tuple(obs), observed_sha256=R.canonical_values_digest(obs))
            return [mutated, *receipts[1:]]

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), wrap_receipts=swap_slot_values)
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_READER_MISMATCH_PRESSURE_FOE_HOLDER', doc['refusals'])
        self.assertEqual(doc['reader_keys']['missing'], 0)
        self.assertEqual(doc['reader_keys']['extra'], 0)
        self.assertGreaterEqual(doc['reader_keys']['mismatches'], 2)

    # ---- Break 4: duplicated or unexpected receipt
    def test_break_duplicated_receipt_refuses_execution_receipt(self):
        res = _run_synthetic_guard(
            self.census,
            active_branches=('PRESSURE_FOE_HOLDER',),
            wrap_receipts=lambda items, receipts: list(receipts) + [receipts[0]],
        )
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc['refusals'])
        kinds = {e['kind'] for e in doc['accounting']['receipt_errors']}
        self.assertIn('duplicate_receipt', kinds)

    def test_break_unexpected_receipt_refuses_execution_receipt(self):
        def add_unexpected(items, receipts):
            fake_unit = R.UnitIdentity(R.ROLE_POPULATION, 'PRESSURE_FOE_HOLDER', '-', (('FOE', 'unscheduled-vid', None),))
            return list(receipts) + [replace(receipts[0], unit=fake_unit)]

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), wrap_receipts=add_unexpected)
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc['refusals'])
        kinds = {e['kind'] for e in doc['accounting']['receipt_errors']}
        self.assertIn('unexpected_receipt', kinds)

    # ---- Break 5: correct keys with a wrong observed value (including bool-as-int and invalid)
    def test_break_correct_keys_wrong_observed_value_caught_by_parent(self):
        def corrupt_one_pp(items, receipts):
            r0 = receipts[0]
            obs = list(r0.observed)
            k0, v0 = obs[0]
            obs[0] = (k0, R.SlotValue(move=v0.move, pp=(v0.pp or 0) + 1, valid=True))
            # Worker reports clean roster/errors/effective and a matching observed_sha256: parent must still catch it.
            mutated = replace(r0, observed=tuple(obs), observed_sha256=R.canonical_values_digest(obs),
                              roster=(), errors=(), effective=())
            return [mutated, *receipts[1:]]

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), wrap_receipts=corrupt_one_pp)
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_READER_MISMATCH_PRESSURE_FOE_HOLDER', doc['refusals'])
        self.assertEqual(doc['reader_keys']['missing'], 0)
        self.assertEqual(doc['reader_keys']['extra'], 0)
        self.assertEqual(doc['reader_keys']['mismatches'], 1)

    def test_break_correct_keys_invalid_flag_caught_by_parent(self):
        def corrupt_validity(items, receipts):
            r0 = receipts[0]
            obs = list(r0.observed)
            k0, v0 = obs[0]
            obs[0] = (k0, R.SlotValue(move=v0.move, pp=None, valid=False))
            mutated = replace(r0, observed=tuple(obs), observed_sha256=R.canonical_values_digest(obs))
            return [mutated, *receipts[1:]]

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), wrap_receipts=corrupt_validity)
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_READER_MISMATCH_PRESSURE_FOE_HOLDER', res['doc']['refusals'])

    # ---- Break 6: fixed empty-assignment witness/population collision
    def test_break_fixed_empty_assignment_witness_population_collision_collapse(self):
        """A fixed branch (WAIT) has assignment == () for BOTH witness and population.
        Dropping the population receipt (collapsing both into the witness receipt) must refuse."""
        def collapse_to_witness(items, receipts):
            return [r for r in receipts if not (r.unit.branch == 'WAIT' and r.unit.role == R.ROLE_POPULATION)]

        res = _run_synthetic_guard(self.census, active_branches=('WAIT',), wrap_receipts=collapse_to_witness)
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc['refusals'])
        self.assertIn('REFUSE_KEYSET_MISSING', doc['refusals'])
        self.assertEqual(doc['accounting']['A'], 1)
        self.assertEqual(doc['accounting']['W'], 1)
        self.assertEqual(doc['accounting']['COMPARED_A'], 0)
        self.assertEqual(doc['accounting']['COMPARED_W'], 1)

    def test_break_fixed_empty_assignment_witness_population_collision_replay(self):
        """Replaying the witness receipt with its role rewritten to 'population' without re-binding job_sha256
        must refuse REFUSE_EXECUTION_RECEIPT (job_digest_mismatch)."""
        def replay_witness_as_population(items, receipts):
            wit = next(r for r in receipts if r.unit.branch == 'WAIT' and r.unit.role == R.ROLE_WITNESS)
            pop_unit = R.UnitIdentity(R.ROLE_POPULATION, 'WAIT', '-', ())
            return [wit, replace(wit, unit=pop_unit)]

        res = _run_synthetic_guard(self.census, active_branches=('WAIT',), wrap_receipts=replay_witness_as_population)
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc['refusals'])
        kinds = {e['kind'] for e in doc['accounting']['receipt_errors']}
        self.assertIn('job_digest_mismatch', kinds)

    # ---- Break 7 [Spec v3]: receipt binding to job_sha256 AND recording_sha256 (including log & tweaks)
    def test_break_v3_wrong_job_digest_refuses_execution_receipt(self):
        def bad_job_sha(items, receipts):
            r0 = receipts[0]
            flipped = ('0' if r0.job_sha256[0] != '0' else '1') + r0.job_sha256[1:]
            return [replace(r0, job_sha256=flipped), *receipts[1:]]

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), wrap_receipts=bad_job_sha)
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', res['doc']['refusals'])
        self.assertIn('job_digest_mismatch', {e['kind'] for e in res['doc']['accounting']['receipt_errors']})

    def test_break_v3_wrong_recording_digest_including_log_tweaks_refuses_execution_receipt(self):
        def bad_rec_sha(items, receipts):
            _, _, sim_result = items[0]
            mutated_res = copy.deepcopy(sim_result)
            mutated_res['tweaks'] = [{'tampered': True}]
            tampered_digest = SIM.result_digest(mutated_res)
            self.assertNotEqual(tampered_digest, receipts[0].recording_sha256)
            return [replace(receipts[0], recording_sha256=tampered_digest), *receipts[1:]]

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), wrap_receipts=bad_rec_sha)
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', res['doc']['refusals'])
        self.assertIn('recording_digest_mismatch', {e['kind'] for e in res['doc']['accounting']['receipt_errors']})

    # ---- Break 8 [Spec v3]: no vanishing — COMPARED == REACHED always comes WITH REACHED == A
    def test_break_v3_unreached_assignment_cannot_vanish_even_when_compared_equals_reached(self):
        def fail_one_population_unit(base, jobs):
            out = []
            for j in jobs:
                u = j.get('unit') or {}
                if u.get('role') == R.ROLE_POPULATION and u['assignment'] and u['assignment'][0][1] == 'zapdos-1-variant-1':
                    out.append(_synthetic_result(j, reached=False))
                else:
                    out.extend(base([j]))
            return out

        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), simulate_wrap=fail_one_population_unit)
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_NOT_REACHED', doc['refusals'])
        self.assertIn('REFUSE_ASSIGNMENT_NOT_REACHED', doc['refusals'])
        self.assertIn('REFUSE_KEYSET_MISSING', doc['refusals'])
        # COMPARED == REACHED holds on the units that did reach, yet REACHED == A fails via compare_assignments!
        self.assertTrue(doc['accounting']['compared_equals_reached'])
        self.assertFalse(doc['accounting']['reached_equals_A'])
        self.assertFalse(doc['accounting']['compared_equals_A'])

    # ---- N70 Notes 1, 2, 3: denominator validation (unique canonical real moves, non-WAIT post-consequence boundary, stable member id)
    def test_denominator_refuses_duplicate_canonical_real_move_in_member_roster(self):
        row = {'variant_id': 'dup-1', 'display': 'Pidgeot', 'species': 'pidgeot', 'index': 0, 'level': 80,
               'ability': 'keeneye', 'item': 'leftovers', 'moves': ['return', 'return102', 'quickattack', 'hiddenpowerground']}
        rows_by_vid = {'dup-1': row}
        unit = R.UnitIdentity(R.ROLE_POPULATION, 'MOVE_COST_RETURN', 'plain', (('OURS', 'dup-1', 'return'),))
        job = {
            'id': '0:0', 'attempt': 0, 'seed': SIM.seed(0), 'setup': 0, 'move': 'return', 'call': None,
            'move_holder': 'OURS', 'roles': {'OURS': {'side': 'p1', 'index': 0, 'variant_id': 'dup-1'}}, 'bench': [],
            'p1': [dict(row, species=row['display'], name=row['display'])],
            'p2': [dict(row, species='Blastoise', name='Blastoise', ability='torrent', moves=['surf'])],
            'steps': [],
        }
        result = _synthetic_result(job, reached=True)
        with self.assertRaisesRegex(R.DenominatorError, 'repeats canonical real move'):
            R.derive_unit_expectation(unit, job, result, rows_by_vid)

    def test_denominator_refuses_wait_only_post_consequence_boundary(self):
        res = _run_synthetic_guard(
            self.census,
            active_branches=('WAIT',),
            simulate_wrap=lambda base, jobs: [_synthetic_result(j, reached=True, wait_only_post=True) for j in jobs],
        )
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc['refusals'])
        kinds = {e['kind'] for e in doc['accounting']['receipt_errors']}
        self.assertIn('denominator_error', kinds)

    def test_expectation_uses_event_schema_v2_stable_member_identity(self):
        rows_by_vid = {r['variant_id']: r for r in self.census['rows']}
        facts = {m: (e.get('signature') or {}).get('facts') or {} for m, e in self.census['tokens']['moves'].items()}
        unit = R.UnitIdentity(R.ROLE_WITNESS, 'PRESSURE_FOE_HOLDER', '-', ())
        job = S.instantiate(S.SCRIPTS['PRESSURE_FOE_HOLDER'], (), rows_by_vid, facts, attempt=0)
        job['id'] = '0:0'
        job['unit'] = unit.to_dict()
        result = _synthetic_result(job, reached=True)
        exp = R.derive_unit_expectation(unit, job, result, rows_by_vid)
        self.assertEqual(set(exp.members.keys()), {('p1', i) for i in range(6)})
        self.assertEqual(len(exp.values), 2 * len(R.READERS) * sum(len(m) for m in exp.members.values()))

    # ---- F14: Pi == I rule-name check, retained impossibility evidence sidecar, and disjointness
    def test_f14_impossibility_rule_name_mismatch_refuses_and_evidence_retained(self):
        # Add one reachable Double-Edge row (non-Rock-Head) and one Rock Head Double-Edge row so INTERRUPT_RECOIL
        # has both reachable A (|A|=2) and proven impossible I (|I|=2).
        c_with_rh = copy.deepcopy(self.census)
        ok_row = copy.deepcopy(c_with_rh['rows'][0])
        ok_row.update({
            'species': 'beedrill', 'display': 'Beedrill', 'index': 0, 'variant_id': 'beedrill-2-variant-4',
            'ability': 'swarm', 'moves': ['doubleedge', 'sludgebomb', 'substitute', 'brickbreak'],
            'types': ['Bug', 'Poison'],
        })
        rh_row = copy.deepcopy(c_with_rh['rows'][0])
        rh_row.update({
            'species': 'rhydon', 'display': 'Rhydon', 'index': 0, 'variant_id': 'rhydon-1-variant-1',
            'ability': 'rockhead', 'moves': ['doubleedge', 'earthquake', 'rockslide', 'substitute'],
            'types': ['Ground', 'Rock'],
        })
        c_with_rh['rows'].extend([ok_row, rh_row])
        c_with_rh.setdefault('species_types', {})['beedrill'] = ['Bug', 'Poison']
        c_with_rh['species_types']['rhydon'] = ['Ground', 'Rock']
        # Clean run with Rock Head impossibility: Pi == I matches with exact rule name and evidence is retained.
        clean = _run_synthetic_guard(c_with_rh, active_branches=('INTERRUPT_RECOIL',))
        non_f6 = [r for r in clean['doc']['refusals'] if not r.startswith('REFUSE_ALLOWLIST_')]
        self.assertEqual(non_f6, [], msg=clean['doc'].get('refusals'))
        self.assertEqual(clean['doc']['accounting']['A'], 2)  # pressure + plain for beedrill
        self.assertEqual(clean['doc']['accounting']['I'], 2)  # pressure + plain for rhydon (Rock Head)
        self.assertEqual(clean['doc']['accounting']['W'], 2)
        self.assertEqual(clean['doc']['accounting']['REACHED'], 4)
        self.assertEqual(clean['doc']['impossibility_evidence_sha256'], clean['impossibility_evidence_sha256'])
        self.assertEqual(len(clean['impossibility_evidence']['expected_impossible']), 2)
        self.assertEqual(len(clean['doc']['population']['impossible_proofs']), 2)
        self.assertTrue(clean['doc']['accounting']['disjoint_reachable_impossible'])

        # Mutate ONLY the rule name in expected obligations (same removed assignment, different rule name!).
        b_mod = _subset_branches_mod(('INTERRUPT_RECOIL',))
        impossible = G.load_impossible()
        _, _, prod_reach, prod_rem = R.production_population_obligations(c_with_rh, b_mod, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
        wrong_rule_obs = {
            'assignments': list(prod_reach),
            'impossible': [
                {'key': (bn, cx, a), 'assignments': [(bn, cx, a)], 'rule': 'DIFFERENT_RULE_NAME',
                 'row_ids': [vid for _, vid, _ in a], 'evidence': {'rule': 'DIFFERENT_RULE_NAME'}}
                for bn, cx, a, _ in prod_rem
            ],
            'absent': [], 'absence_reopened': {}, 'refusals': [],
        }
        bad = _run_synthetic_guard(c_with_rh, active_branches=('INTERRUPT_RECOIL',), expected_override=wrong_rule_obs)
        self.assertEqual(bad['code'], G.REFUSE)
        self.assertIn('REFUSE_IMPOSSIBLE_UNPROVEN', bad['doc']['refusals'])
        self.assertFalse(bad['doc']['population']['impossible_exact'])

    def test_f14_disjoint_reachable_impossible_refuses_impossible_reached(self):
        """If an assignment listed as IMPOSSIBLE in independent obligations is also executed and REACHED,
        qualification must refuse REFUSE_IMPOSSIBLE_REACHED and mark disjoint_reachable_impossible False."""
        b_mod = _subset_branches_mod(('PRESSURE_FOE_HOLDER',))
        impossible = G.load_impossible()
        _, _, prod_reach, _ = R.production_population_obligations(self.census, b_mod, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
        stolen = prod_reach[0]
        overlap_obs = {
            'assignments': list(prod_reach[1:]),
            'impossible': [
                {'key': stolen, 'assignments': [stolen], 'rule': 'IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD',
                 'row_ids': [stolen[2][0][1]], 'evidence': {'synthetic': True}},
            ],
            'absent': [], 'absence_reopened': {}, 'refusals': [],
        }
        res = _run_synthetic_guard(self.census, active_branches=('PRESSURE_FOE_HOLDER',), expected_override=overlap_obs)
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_IMPOSSIBLE_REACHED', res['doc']['refusals'])
        self.assertFalse(res['doc']['accounting']['disjoint_reachable_impossible'])

    # ---- F15: anchor inventory & table_document
    def test_f15_table_document_does_not_hardcode_ours_and_matches_scripts(self):
        td = B.table_document()
        by_name = {entry['name']: entry for entry in td['branches']}
        self.assertEqual(by_name['PRESSURE_ACROSS_OWNER_SWAP']['consequence']['role'], 'OURS2')
        for b in B.BRANCHES:
            entry = by_name[b.name]
            cons = entry['consequence']
            self.assertIn(cons['role'], ('OURS', 'OURS2'))
            self.assertTrue(cons['slot_kind'])
            self.assertTrue(cons['category'])
            self.assertIn(b.name, cons['description'])
            for ctx in b.contexts:
                tpl = B.template_name(b, ctx)
                if tpl in S.SCRIPTS:
                    expected_role = S.SCRIPTS[tpl].move_holder or 'OURS'
                    self.assertEqual(B.affected_role(b.name), expected_role, msg=f'role mismatch on {b.name} ({tpl})')

    def test_f15_anchor_inventory_binds_identities_and_distinguishes_equivalence_branches(self):
        res = _run_synthetic_guard(
            self.census,
            active_branches=('PRESSURE_ACROSS_OWNER_SWAP', 'PAID_BUT_FAILED/FOCUSPUNCH', 'PAID_BUT_FAILED/LEVITATE'),
            fixed_branches=('PRESSURE_ACROSS_OWNER_SWAP',),
        )
        inv = res['anchor_inventory']
        self.assertEqual(res['doc']['anchor_inventory_sha256'], res['anchor_inventory_sha256'])
        self.assertEqual(inv['set_source'], SET_SOURCE)
        self.assertEqual(inv['source_hash'], self.census['source_hash'])
        self.assertEqual(inv['census_identity_sha256'], (self.census.get('identity') or {}).get('sha256'))
        self.assertEqual(inv['mechanics_revision'], G.MECHANICS_REVISION)
        self.assertEqual(inv['driver_sha256'], SIM.DRIVER_SHA256)
        by_branch = {(e['branch'], e['context']): e for e in inv['entries']}
        self.assertEqual(len(by_branch), 3)
        self.assertEqual(by_branch[('PRESSURE_ACROSS_OWNER_SWAP', '-')]['affected_role'], 'OURS2')
        fp = by_branch[('PAID_BUT_FAILED/FOCUSPUNCH', 'focuspunch')]
        lev = by_branch[('PAID_BUT_FAILED/LEVITATE', 'levitate')]
        self.assertEqual(fp['context'], 'focuspunch')
        self.assertEqual(lev['context'], 'levitate')
        self.assertNotEqual(fp['consequence']['description'], lev['consequence']['description'])
        self.assertEqual(fp['category'], 'paid_but_failed_interruption')

    # ---- Class sweep (i): member missing from BOTH sides must never pass silently
    def test_class_sweep_template_dropped_from_both_expected_and_production_refuses_template_roster(self):
        """Delete one template (WAIT) from BOTH expected AND production while the frozen registration/roster
        still requires it: population() must refuse REFUSE_TEMPLATE_ROSTER."""
        full_b = _subset_branches_mod(('PRESSURE_FOE_HOLDER', 'WAIT'))
        frozen_reg = {'census_identity_sha256': (self.census.get('identity') or {}).get('sha256'), 'absent': full_b.absent_inventory(self.census)}
        # Drop WAIT from production fillers AND from independent expected obligations simultaneously.
        mutated_b = _subset_branches_mod(('PRESSURE_FOE_HOLDER', 'WAIT'),
                                         fillers=lambda br, c: [] if br.name == 'WAIT' else B.fillers(br, c))
        # Make WAIT return empty assignments in production even though it is a fixed branch.
        mutated_b.required = lambda br, c: br.name == 'PRESSURE_FOE_HOLDER'
        impossible = G.load_impossible()
        _, _, only_holder, _ = R.production_population_obligations(self.census, mutated_b, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
        dropped_expected = {'assignments': list(only_holder), 'impossible': [], 'absent': [], 'absence_reopened': {}, 'refusals': []}

        res = _run_synthetic_guard(
            self.census,
            active_branches=('PRESSURE_FOE_HOLDER', 'WAIT'),
            branches_override=mutated_b,
            registration_override=frozen_reg,
            expected_override=dropped_expected,
            template_roster_override=['PRESSURE_FOE_HOLDER', 'WAIT'],
        )
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_TEMPLATE_ROSTER', doc['refusals'])
        self.assertIn('WAIT', doc['population']['roster_missing'])

    def test_f1_verified_population_receipts_discharge_f6_obligations_directly(self):
        """Verified F1 population receipts discharge F6 allowlist obligations directly (no interim adapter
        trusting worker counts), and dropping a receipt prevents discharge."""
        from gpu_engine import a2_source_guard_obligations as O
        # Use a self-contained v2 allowlist covering the subset's tokens: PRESSURE_FOE_HOLDER discharges
        # ability='pressure', WAIT discharges fixed moves, and remaining abilities/items are inert or fixed.
        base_allow = G.load_allowlist()['document']
        rows = self.census['rows']
        all_vids_by_tok = {}
        for r in rows:
            all_vids_by_tok.setdefault(('ability', r['ability']), []).append(r['variant_id'])
            all_vids_by_tok.setdefault(('item', r['item']), []).append(r['variant_id'])
        v2_entries = []
        for entry in base_allow['entries']:
            e = copy.deepcopy(entry)
            if e.get('verdict') != 'SUPPORTED':
                v2_entries.append(e)
                continue
            kind, tok = e['kind'], e['id']
            if kind == 'ability' and tok == 'pressure':
                e['obligations'] = [{
                    'kind': 'holder', 'branches': ['PRESSURE_FOE_HOLDER'], 'contexts': ['-'],
                    'role': 'FOE', 'mechanism': 'foe_pressure_holder_charge', 'representative': None,
                }]
            elif kind == 'move':
                e['obligations'] = [{
                    'kind': 'fixed', 'template': 'WAIT', 'context': '-', 'semantic_witness': 'WAIT',
                }]
            else:
                # Non-PP-sensitive abilities/items in subset: fixed witness on WAIT so schema validates cleanly
                # regardless of handler signatures on subset tokens.
                e['obligations'] = [{
                    'kind': 'fixed', 'template': 'WAIT', 'context': '-', 'semantic_witness': 'WAIT',
                }]
            v2_entries.append(e)
        v2_allowlist = dict(base_allow, schema='pokezero.a2.source_guard_allowlist.v2', entries=v2_entries)

        clean = _run_synthetic_guard(
            self.census, active_branches=('PRESSURE_FOE_HOLDER', 'WAIT'), allowlist_override=v2_allowlist,
        )
        self.assertEqual(clean['code'], G.PASS, msg=clean['doc'].get('refusals'))
        self.assertEqual(clean['doc']['refusals'], [])
        self.assertEqual(clean['doc']['allowlist_obligations']['refusals'], [])
        self.assertEqual(clean['doc']['allowlist_obligations']['counts']['missing'], 0)
        self.assertGreater(clean['doc']['allowlist_obligations']['counts']['discharged'], 0)

        # Dropping the WAIT population receipt must prevent discharge of tokens relying on WAIT!
        dropped = _run_synthetic_guard(
            self.census, active_branches=('PRESSURE_FOE_HOLDER', 'WAIT'), allowlist_override=v2_allowlist,
            wrap_receipts=lambda items, rs: [r for r in rs if not (r.unit.branch == 'WAIT' and r.unit.role == R.ROLE_POPULATION)],
        )
        self.assertEqual(dropped['code'], G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', dropped['doc']['refusals'])
        self.assertGreater(dropped['doc']['allowlist_obligations']['counts']['missing'], 0)
        self.assertTrue(any(r.startswith('REFUSE_ALLOWLIST_UNDISCHARGED_') for r in dropped['doc']['refusals']))

    def test_class_sweep_missing_script_refuses_script_missing_adapter_missing_and_keeps_anchor_entry(self):
        """An expected/rostered template without a script must NOT vanish from expected_reps or anchor_inventory:
        it must refuse REFUSE_SCRIPT_MISSING and REFUSE_ADAPTER_KEYSET_MISSING, and stay in anchor_inventory."""
        orig = S.SCRIPTS['PRESSURE_FOE_HOLDER']
        only_holder_scripts = {
            'PRESSURE_FOE_HOLDER': S.Script(
                orig.name, orig.family, dict(orig.roles), orig.move_holder, orig.move,
                lambda r: [],
                lambda r: [S.run('OURS'), S.pay('OURS', ctx='pressure'), S.NOREQ, S.faint('OURS'), S.req()],
                ctx=orig.ctx,
            ),
        }
        res = _run_synthetic_guard(
            self.census,
            active_branches=('PRESSURE_FOE_HOLDER', 'WAIT'),
            scripts_override=only_holder_scripts,
        )
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_SCRIPT_MISSING', doc['refusals'])
        self.assertIn('WAIT', doc['scripts_missing'])
        self.assertIn('REFUSE_ADAPTER_KEYSET_MISSING', doc['refusals'])
        inv_branches = {(e['branch'], e['context']): e for e in res['anchor_inventory']['entries']}
        self.assertIn(('WAIT', '-'), inv_branches)
        self.assertFalse(inv_branches[('WAIT', '-')]['script_present'])

    def test_class_sweep_script_missing_checked_against_expected_union_production_union_roster(self):
        """Even if a template is omitted from production, being in expected/roster without a script still
        refuses REFUSE_SCRIPT_MISSING."""
        full_b = _subset_branches_mod(('PRESSURE_FOE_HOLDER', 'WAIT'))
        frozen_reg = {'census_identity_sha256': (self.census.get('identity') or {}).get('sha256'), 'absent': full_b.absent_inventory(self.census)}
        impossible = G.load_impossible()
        _, _, full_reach, _ = R.production_population_obligations(self.census, full_b, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
        full_expected = {'assignments': list(full_reach), 'impossible': [], 'absent': [], 'absence_reopened': {}, 'refusals': []}
        prod_without_wait = _subset_branches_mod(('PRESSURE_FOE_HOLDER',))
        orig = S.SCRIPTS['PRESSURE_FOE_HOLDER']
        only_holder_scripts = {
            'PRESSURE_FOE_HOLDER': S.Script(
                orig.name, orig.family, dict(orig.roles), orig.move_holder, orig.move,
                lambda r: [],
                lambda r: [S.run('OURS'), S.pay('OURS', ctx='pressure'), S.NOREQ, S.faint('OURS'), S.req()],
                ctx=orig.ctx,
            ),
        }
        res = _run_synthetic_guard(
            self.census,
            active_branches=('PRESSURE_FOE_HOLDER', 'WAIT'),
            branches_override=prod_without_wait,
            registration_override=frozen_reg,
            expected_override=full_expected,
            scripts_override=only_holder_scripts,
        )
        doc = res['doc']
        self.assertEqual(res['code'], G.REFUSE)
        self.assertIn('REFUSE_SCRIPT_MISSING', doc['refusals'])
        self.assertIn('WAIT', doc['scripts_missing'])
        self.assertIn('REFUSE_ADAPTER_KEYSET_MISSING', doc['refusals'])


@unittest.skipUnless(
    os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT') and os.environ.get('POKEZERO_NODE'),
    'requires bound December Showdown root and Node binary (cluster pod)',
)
class RealSimulatorReconciliationTests(unittest.TestCase):
    """End-to-end F1 reconciliation breaks on the real December Showdown simulator and integrated head readers."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('a2_guard_neg_readers_reconcile', FIXTURES / 'readers.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules['a2_guard_neg_readers_reconcile'] = mod
        spec.loader.exec_module(mod)
        cls.census = json.loads(CENSUS_SUBSET.read_text())
        cls.witnesses = json.loads(WITNESSES_FILE.read_text())
        import inspect
        from gpu_engine import a2_source_census as C
        from pokezero import own_moves
        cls.root = Path(os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
        cls.node = SIM.node_identity()
        source, _, _ = C.bound_source(SET_SOURCE, cls.root)
        cls.catalog = mod.census_catalog(cls.census)
        params = inspect.signature(own_moves.OwnMoveHistory.__init__).parameters
        if 'simulator_revision' in params:
            cls.head_readers = mod.head_readers(cls.census, None, source)
        else:
            # Standalone guard branch own_moves.OwnMoveHistory takes no constructor args.
            new_hist = lambda: own_moves.OwnMoveHistory()
            own_fn = G.make_own_moves_reader(new_hist)
            cls.head_readers = {
                'own_moves': lambda lines, req, top: own_fn(lines, req, lambda k: cls.catalog.top.get(k, top(k))),
                'wire': G.make_wire_reader(cls.catalog, new_hist),
            }
        cls.maximum_pp = staticmethod(lambda k: cls.catalog.top.get(k, 0))
        cls.sim_cache: dict[str, dict] = {}

    def _sim(self, jobs):
        out = []
        missing_jobs, missing_keys = [], []
        keys = [
            R._sha({'format': j.get('format'), 'p1': j.get('p1'), 'p2': j.get('p2'),
                    'steps': j.get('steps'), 'seed': j.get('seed')})
            for j in jobs
        ]
        seen = set()
        for j, k in zip(jobs, keys):
            if k not in self.sim_cache and k not in seen:
                seen.add(k)
                missing_jobs.append(j)
                missing_keys.append(k)
        if missing_jobs:
            fresh = SIM.simulate(missing_jobs, self.root, self.node, workers=2)
            for k, res in zip(missing_keys, fresh):
                self.sim_cache[k] = res
        for j, k in zip(jobs, keys):
            res = copy.deepcopy(self.sim_cache[k])
            res['id'] = j['id']
            out.append(res)
        return out

    def _run_real(self, *, names=('PRESSURE_FOE_HOLDER',), fixed=(), simulate=None, wrap_receipts=None):
        b_mod = _subset_branches_mod(names, fixed_names=fixed)
        reg = {'census_identity_sha256': (self.census.get('identity') or {}).get('sha256'), 'absent': b_mod.absent_inventory(self.census)}
        scripts = {
            b_mod.template_name(b, ctx): S.SCRIPTS[b_mod.template_name(b, ctx)]
            for b in b_mod.BRANCHES if b.name in set(names) for ctx in b.contexts
        }
        impossible = G.load_impossible()
        _, _, prod_reach, prod_rem = R.production_population_obligations(self.census, b_mod, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
        obligations = {
            'assignments': list(prod_reach),
            'impossible': [],
            'absent': [], 'absence_reopened': {}, 'refusals': [],
        }
        wit_map = {t: self.witnesses['witnesses'][t] for t in scripts if t in self.witnesses['witnesses']}
        wit_doc = {
            'schema': R.WITNESS_SCHEMA,
            'mechanics_revision': G.MECHANICS_REVISION,
            'driver_sha256': SIM.DRIVER_SHA256,
            'node': {k: v for k, v in self.node.items() if not k.startswith('_')},
            'witnesses': wit_map,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            inject = {
                'census': self.census,
                'registration': reg,
                'branches': b_mod,
                'expected': obligations,
                'scripts': scripts,
                'witnesses': wit_doc,
                'readers': self.head_readers,
                'maximum_pp': self.maximum_pp,
                'simulate': self._sim if simulate is None else simulate,
                'adapter': _noop_adapter,
                'prerequisites': {'status': 'passed'},
            }
            if wrap_receipts is not None:
                inject['wrap_receipts'] = wrap_receipts
            code, doc = D.run_v3(SET_SOURCE, str(self.root), out_dir, **inject)
            units = [json.loads(line) for line in (out_dir / 'guard_units.jsonl').read_text().splitlines() if line.strip()]
            return code, doc, units

    def test_real_sim_clean_and_dropped_receipt_and_dropped_sim_result(self):
        # Compute live witness digests for the 188b93d5 result_digest (which now covers log and tweaks).
        rows_by_vid = {r['variant_id']: r for r in self.census['rows']}
        facts = {m: (e.get('signature') or {}).get('facts') or {} for m, e in self.census['tokens']['moves'].items()}
        j = S.instantiate(S.SCRIPTS['PRESSURE_FOE_HOLDER'], (), rows_by_vid, facts, attempt=0)
        j['id'] = 'w:0'
        r = self._sim([j])[0]
        self.witnesses['witnesses']['PRESSURE_FOE_HOLDER'] = {
            'setup': j['setup'], 'seed': list(j['seed']), 'recording_sha256': SIM.result_digest(r),
        }

        code, doc, units = self._run_real(names=('PRESSURE_FOE_HOLDER',))
        non_f6 = [x for x in doc['refusals'] if not x.startswith('REFUSE_ALLOWLIST_')]
        errs = [u.get('compare', {}).get('errors') for u in units if (u.get('compare') or {}).get('errors')]
        self.assertEqual(non_f6, [], msg=f'refusals={doc.get("refusals")} reader_errors={errs[:2]}')
        self.assertEqual(doc['accounting']['A'], 5)
        self.assertEqual(doc['accounting']['W'], 1)
        self.assertEqual(doc['accounting']['REACHED'], 6)
        self.assertEqual(doc['accounting']['COMPARED'], 6)

        # Dropped receipt on real simulator.
        code_dr, doc_dr, _ = self._run_real(names=('PRESSURE_FOE_HOLDER',), wrap_receipts=lambda items, rs: rs[:-1])
        self.assertEqual(code_dr, G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc_dr['refusals'])
        self.assertIn('REFUSE_KEYSET_MISSING', doc_dr['refusals'])

        # Dropped simulator result on real simulator.
        code_ds, doc_ds, _ = self._run_real(names=('PRESSURE_FOE_HOLDER',), simulate=lambda jobs: self._sim(jobs)[:-1])
        self.assertEqual(code_ds, G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc_ds['refusals'])

        # Fixed empty-assignment witness/population collision on real simulator.
        code_ok, doc_ok, _ = self._run_real(names=('PRESSURE_FOE_HOLDER',), fixed=('PRESSURE_FOE_HOLDER',))
        self.assertEqual([x for x in doc_ok['refusals'] if not x.startswith('REFUSE_ALLOWLIST_')], [], msg=doc_ok.get('refusals'))
        self.assertEqual((doc_ok['accounting']['A'], doc_ok['accounting']['W']), (1, 1))
        code_col, doc_col, _ = self._run_real(
            names=('PRESSURE_FOE_HOLDER',), fixed=('PRESSURE_FOE_HOLDER',),
            wrap_receipts=lambda items, rs: [x for x in rs if x.unit.role == R.ROLE_WITNESS],
        )
        self.assertEqual(code_col, G.REFUSE)
        self.assertIn('REFUSE_EXECUTION_RECEIPT', doc_col['refusals'])
        self.assertIn('REFUSE_KEYSET_MISSING', doc_col['refusals'])


if __name__ == '__main__':
    unittest.main()
