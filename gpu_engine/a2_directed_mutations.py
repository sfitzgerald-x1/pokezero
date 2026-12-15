"""Production-path negatives for the directed A2 evaluator checks (H-zeta; ER §3, §6, §9, §12).

Each negative mutates a copy of a REAL sealed run directory and re-seals through
`observation_parity_gate.seal_run` so every fault reaches the semantic checker rather than failing on a
stale seal, then asserts the exact refusal code(s):

  1. truncated_boundary_matching_count     -> EXTENT_DISPOSITION_MISMATCH
     truncated_boundary_claimed_terminal   -> TERMINAL_EXTENT_MISMATCH
  2. false_summary_dw_zero                 -> DW_COUNT_MISMATCH + DW_DIFFERENCE
     false_summary_pw_zero                 -> PW_COUNT_MISMATCH + PW_DIFFERENCE
  3. omitted_cell_family_names_kept        -> COMPARISON_CELL_OMITTED
  4. anchor_value_altered_status_ok        -> ANCHOR_VALUE_MISMATCH
     anchor_fact_altered_status_ok         -> ANCHOR_STATUS_FALSE_OK
  5. activation_value_changed_coord_kept   -> ACTIVATION_VALUE_DEFAULT
  6. control_wrong_cell                    -> CONTROL_CELL_MISMATCH
     control_null_readers                  -> CONTROL_READERS_MISMATCH
     control_wrong_phase                   -> CONTROL_PHASE_MISMATCH
     control_unrelated_refusal             -> CONTROL_UNRELATED_FAILURE
  7. ledger_code_on_compared_row           -> LEDGER_CODE_ON_COMPARED_ROW
  8. showdown_error_shortened_prefix       -> UNIT_FATAL_STATUS + FATAL_STATUS_SHORTENED_PREFIX
  9. p_only_mask_asymmetry                 -> DW_DIFFERENCE (while PW excludes the law-3 cell)

Optional CLI flags also exercise registration-bound `verify_consumed_bound` and `verify_w_equivalence_bound`
against real sealed consumed and W-construction equivalence directories.

Expected values are explicit constants derived from the specification, never from the function under test.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from . import a2_evaluate as E
from . import a2_evaluate_directed as D
from . import a2_registration as REG
from . import a2_schema as S


def _reseal(run: Path, *, exec_id: str | None = None) -> None:
    from . import observation_parity_gate as G
    old_id = G.RUN_IDENTITY['exec_id']
    if exec_id is not None:
        G.RUN_IDENTITY['exec_id'] = exec_id
    try:
        seal = run / 'seal.json'
        if seal.exists():
            seal.unlink()
        G.seal_run(run)
    finally:
        G.RUN_IDENTITY['exec_id'] = old_id


def _read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        return [S.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, records: list[dict], *, schema_kind: str | None = None) -> None:
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', encoding='utf-8') as fh:
        for rec in records:
            if schema_kind is not None:
                S.write(fh, schema_kind, rec)
            else:
                fh.write(S.dumps(rec))


def _boundaries_path(run: Path) -> Path:
    gz = run / 'boundaries.jsonl.gz'
    return gz if gz.is_file() else (run / 'boundaries.jsonl')


def _games_path(run: Path) -> Path | None:
    for name in ('games.jsonl.gz', 'games.jsonl'):
        p = run / name
        if p.is_file():
            return p
    return None


def _rows(run: Path) -> list[dict]:
    return S.read((run / 'rows.jsonl').read_text(encoding='utf-8').splitlines(), 'row')


def _units(run: Path) -> list[dict]:
    return S.read((run / 'units.jsonl').read_text(encoding='utf-8').splitlines(), 'unit')


def _compared_row(run: Path) -> dict:
    return next(r for r in _rows(run) if r['boundary_kind'] == 'PR' and r['class'] == 'COMPARED')


def _rewrite_shard(run: Path, unit_name: str, edit) -> None:
    units = _units(run)
    unit = next(u for u in units if u['unit'] == unit_name)
    path = run / 'd_shards' / unit['shard']
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    edit(arrays)
    np.savez_compressed(path, **arrays)
    new_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    for u in units:
        if u['unit'] == unit_name:
            u['shard_sha256'] = new_sha
    _write_jsonl(run / 'units.jsonl', units, schema_kind='unit')


# ---------------------------------------------------------------------------------------------------------------
# Mutation 1: truncated boundary stream with a matching count (ER §3).

def _truncate_run_to_one_step(run: Path, *, new_status: str | None = None) -> None:
    units = _units(run)
    u = units[0]
    if u['request_steps'] < 2:
        raise ValueError(f"need request_steps >= 2 to truncate, got {u['request_steps']}")
    uname = u['unit']
    target_steps = 1

    # Truncate boundaries to [0, 1].
    bpath = _boundaries_path(run)
    bounds = [b for b in _read_jsonl(bpath) if b['case'] != uname or b['step'] <= target_steps]
    _write_jsonl(bpath, bounds)

    # Truncate rows to [0, 1] and convert step 1 to extent rows (NS/STOPPED or NT/TERMINAL).
    rows = [r for r in _rows(run) if r['unit'] != uname or r['step'] <= target_steps]
    no_reader = {'present': False, 'sha256': None, 'refusal': None, 'ingest': None}
    for r in rows:
        if r['unit'] == uname and r['step'] == target_steps:
            r['boundary_kind'] = 'NT' if new_status == 'MATCHED_TERMINAL' else 'NS'
            r['class'] = 'TERMINAL' if new_status == 'MATCHED_TERMINAL' else 'STOPPED'
            r['frames'] = None
            r['prepass'] = None
            r['dw'] = None
            r['pw'] = None
            r['readers'] = {'D': dict(no_reader), 'W': dict(no_reader), 'P': dict(no_reader)}
            r['stage1_diffs'] = []
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')

    # Update units.jsonl to matching count (request_steps=1, boundaries=2, rows=4).
    u['request_steps'] = target_steps
    u['boundaries'] = target_steps + 1
    u['rows'] = 2 * (target_steps + 1)
    if new_status is not None:
        u['status'] = new_status
    _write_jsonl(run / 'units.jsonl', units, schema_kind='unit')

    # Update games.jsonl[.gz] so its count ALSO matches the truncated boundary stream!
    gpath = _games_path(run)
    if gpath is not None:
        games = _read_jsonl(gpath)
        for g in games:
            if g.get('unit') == uname:
                g['request_steps'] = target_steps
                if isinstance(g.get('actions'), list):
                    g['actions'] = [a for a in g['actions'] if a.get('step', 0) < target_steps]
                if isinstance(g.get('inputs'), list):
                    g['inputs'] = [a for a in g['inputs'] if a.get('step', 0) < target_steps]
                if isinstance(g.get('captured_stream_chunks'), list):
                    g['captured_stream_chunks'] = g['captured_stream_chunks'][:2 * (target_steps + 1)]
                if new_status is not None:
                    g['status'] = new_status
        _write_jsonl(gpath, games)

    _reseal(run)


def mutate_truncated_boundary_matching_count(run: Path) -> None:
    _truncate_run_to_one_step(run, new_status=None)


def mutate_truncated_boundary_claimed_terminal(run: Path) -> None:
    _truncate_run_to_one_step(run, new_status='MATCHED_TERMINAL')


# ---------------------------------------------------------------------------------------------------------------
# Mutation 2: self-consistent false summary (reader evidence changed with n_diffs=0 kept).

def mutate_false_summary_dw_zero(run: Path) -> None:
    row = _compared_row(run)
    prefix = f"{row['step']}/{row['seat']}/"
    holder = {}

    def edit(arrays):
        d = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'd/')}
        w_delta = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'w/')}
        w = S.decode_delta(d, w_delta, 29, row['readers']['W']['sha256'])
        w['categorical_ids'] = np.asarray(w['categorical_ids']).copy()
        w['categorical_ids'][1, 0] += 1
        for k, v in S.encode_delta(d, w, 29).items():
            arrays[prefix + 'w/' + k] = v
        holder['sha'] = S.view_digest(w, 29)

    _rewrite_shard(run, row['unit'], edit)
    rows = _rows(run)
    for r in rows:
        if (r['unit'], r['step'], r['seat']) == (row['unit'], row['step'], row['seat']):
            r['readers']['W']['sha256'] = holder['sha']
            r['dw'] = {'n_diffs': 0, 'excluded': 0, 'diffs': []}
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')
    _reseal(run)


def mutate_false_summary_pw_zero(run: Path) -> None:
    row = _compared_row(run)
    prefix = f"{row['step']}/{row['seat']}/"
    holder = {}

    def edit(arrays):
        d = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'd/')}
        p_delta = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'p/')}
        p = S.decode_delta(d, p_delta, 23, row['readers']['P']['sha256'])
        p['categorical_ids'] = np.asarray(p['categorical_ids']).copy()
        p['categorical_ids'][1, 0] += 1   # unexcluded own token categorical column 0
        for k, v in S.encode_delta(d, p, 23).items():
            arrays[prefix + 'p/' + k] = v
        holder['sha'] = S.view_digest(p, 23)

    _rewrite_shard(run, row['unit'], edit)
    rows = _rows(run)
    for r in rows:
        if (r['unit'], r['step'], r['seat']) == (row['unit'], row['step'], row['seat']):
            r['readers']['P']['sha256'] = holder['sha']
            r['pw'] = {'n_diffs': 0, 'excluded': 0, 'diffs': []}
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')
    _reseal(run)


# ---------------------------------------------------------------------------------------------------------------
# Mutation 3: omitted cell with all family names kept (ER §6, §12).

def mutate_omitted_cell_family_names_kept(run: Path) -> None:
    """Drop numeric column 131 from D, W, and P while preserving all 6 family names and updating all view digests."""
    row = _compared_row(run)
    prefix = f"{row['step']}/{row['seat']}/"
    holder = {}

    def edit(arrays):
        d = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'd/')}
        w_delta = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'w/')}
        p_delta = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'p/')}
        w = S.decode_delta(d, w_delta, 29, row['readers']['W']['sha256'])
        p = S.decode_delta(d, p_delta, 23, row['readers']['P']['sha256'])

        d_cut = dict(d, numeric_features=np.ascontiguousarray(d['numeric_features'][:, :131]))
        w_cut = dict(w, numeric_features=np.ascontiguousarray(w['numeric_features'][:, :131]))
        p_cut = dict(p, numeric_features=np.ascontiguousarray(p['numeric_features'][:, :131]))

        arrays[prefix + 'd/numeric_features'] = d_cut['numeric_features']
        for k, v in S.encode_delta(d_cut, w_cut, 29).items():
            arrays[prefix + 'w/' + k] = v
        for k, v in S.encode_delta(d_cut, p_cut, 23).items():
            arrays[prefix + 'p/' + k] = v

        holder['D'] = S.view_digest(d_cut, 29)
        holder['W'] = S.view_digest(w_cut, 29)
        holder['P'] = S.view_digest(p_cut, 23)

    _rewrite_shard(run, row['unit'], edit)
    rows = _rows(run)
    for r in rows:
        if (r['unit'], r['step'], r['seat']) == (row['unit'], row['step'], row['seat']):
            for rn in ('D', 'W', 'P'):
                r['readers'][rn]['sha256'] = holder[rn]
            r['dw'] = {'n_diffs': 0, 'excluded': 0, 'diffs': []}
            r['pw'] = {'n_diffs': 0, 'excluded': 0, 'diffs': []}
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')
    _reseal(run)


# ---------------------------------------------------------------------------------------------------------------
# Mutation 4: anchor value altered with status=ok (ER §3, §12).

def mutate_anchor_value_altered_status_ok(run: Path) -> None:
    anchors = _read_jsonl(run / 'anchors.jsonl')
    mutated = False
    for a in anchors:
        if a.get('schema') == 'pokezero.a2.anchor.v1' and a.get('status') == 'ok' and isinstance(a.get('D'), dict):
            if 'fraction' in a['D'] and isinstance(a['D']['fraction'], (int, float)):
                a['D'] = dict(a['D'], fraction=0.125 if a['D']['fraction'] != 0.125 else 0.25)
                mutated = True
                break
    if not mutated:
        for a in anchors:
            if a.get('schema') == 'pokezero.a2.anchor.v1' and a.get('status') == 'ok' and 'D' in a:
                a['D'] = '__mutated_value__'
                mutated = True
                break
    if not mutated:
        raise ValueError('no ok anchor with D value found to mutate')
    _write_jsonl(run / 'anchors.jsonl', anchors)
    _reseal(run)


def mutate_anchor_fact_altered_status_ok(run: Path) -> None:
    """Alter D's recorded own PP fraction inside boundaries.jsonl[.gz] while leaving anchors.jsonl status='ok'."""
    bpath = _boundaries_path(run)
    bounds = _read_jsonl(bpath)
    mutated = False
    for b in bounds:
        facts = b.get('facts') or {}
        d_facts = facts.get('D')
        if not isinstance(d_facts, list):
            continue
        for seat_f in d_facts:
            if not isinstance(seat_f, dict):
                continue
            own_pp = seat_f.get('own_move_pp_fraction')
            if isinstance(own_pp, list) and own_pp and isinstance(own_pp[0], (int, float)):
                own_pp[0] = 0.125 if own_pp[0] != 0.125 else 0.25
                mutated = True
            for mon in seat_f.get('own') or ():
                if not isinstance(mon, dict):
                    continue
                if isinstance(mon.get('pp_cols'), list) and mon['pp_cols'] and isinstance(mon['pp_cols'][0], (int, float)):
                    mon['pp_cols'][0] = 0.125 if mon['pp_cols'][0] != 0.125 else 0.25
                    mutated = True
                if isinstance(mon.get('move_buckets'), list):
                    for mb in mon['move_buckets']:
                        if isinstance(mb, dict) and mb.get('raw_valid') == 1.0 and isinstance(mb.get('fraction'), (int, float)):
                            mb['fraction'] = 0.125 if mb['fraction'] != 0.125 else 0.25
                            mutated = True
                            break
                if mutated:
                    break
            if mutated:
                break
        if mutated:
            break
    if not mutated:
        raise ValueError('no D own PP fraction fact found in boundaries to mutate')
    _write_jsonl(bpath, bounds)
    _reseal(run)


# ---------------------------------------------------------------------------------------------------------------
# Mutation 5: activation value changed with its coordinate kept (ER §9, §12).

def mutate_activation_value_changed_coord_kept(run: Path) -> None:
    """Zero out an activated cell across D, W, and P (so DW/PW stay 0 diffs) while keeping its claimed
    coordinate in coverage.json and run.json['first_activation']."""
    cov_path = run / 'coverage.json'
    cov = S.loads(cov_path.read_text(encoding='utf-8'))
    # Pick a D numeric or categorical activation at token < 23 so D, W, and P all carry it.
    target = next(
        a for a in cov['activations']
        if a['reader'] == 'D' and a['token'] < 23 and a['kind'] == 'numeric'
    )
    unit_name, step, seat = target['case'], int(target['step']), int(target['seat'])
    tok, col = int(target['token']), int(target['column'])
    rows = _rows(run)
    row = next(r for r in rows if (r['unit'], r['step'], r['seat']) == (unit_name, step, seat))
    prefix = f'{step}/{seat}/'
    holder = {}

    def edit(arrays):
        d = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'd/')}
        w_delta = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'w/')}
        p_delta = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'p/')}
        w = S.decode_delta(d, w_delta, 29, row['readers']['W']['sha256'])
        p = S.decode_delta(d, p_delta, 23, row['readers']['P']['sha256'])

        d_mod = dict(d, numeric_features=np.asarray(d['numeric_features']).copy())
        w_mod = dict(w, numeric_features=np.asarray(w['numeric_features']).copy())
        p_mod = dict(p, numeric_features=np.asarray(p['numeric_features']).copy())
        d_mod['numeric_features'][tok, col] = np.float32(0.0)
        w_mod['numeric_features'][tok, col] = np.float32(0.0)
        p_mod['numeric_features'][tok, col] = np.float32(0.0)

        arrays[prefix + 'd/numeric_features'] = d_mod['numeric_features']
        for k, v in S.encode_delta(d_mod, w_mod, 29).items():
            arrays[prefix + 'w/' + k] = v
        for k, v in S.encode_delta(d_mod, p_mod, 23).items():
            arrays[prefix + 'p/' + k] = v

        holder['D'] = S.view_digest(d_mod, 29)
        holder['W'] = S.view_digest(w_mod, 29)
        holder['P'] = S.view_digest(p_mod, 23)

    _rewrite_shard(run, unit_name, edit)
    for r in rows:
        if (r['unit'], r['step'], r['seat']) == (unit_name, step, seat):
            for rn in ('D', 'W', 'P'):
                r['readers'][rn]['sha256'] = holder[rn]
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')
    _reseal(run)


# ---------------------------------------------------------------------------------------------------------------
# Mutation 7: ledger code on a COMPARED row (ER §3).

def mutate_ledger_code_on_compared_row(run: Path) -> None:
    """Attach a non-empty ledger code to a COMPARED row (clearing its stage1_diffs so only ledgers.jsonl
    exposes the fault) and re-seal."""
    rows = _rows(run)
    units = _units(run)
    bpath = _boundaries_path(run)
    bounds = {(b['case'], b['step']): b for b in _read_jsonl(bpath)}
    target = next(r for r in rows if r['boundary_kind'] == 'PR')
    target['class'] = 'COMPARED'
    target['stage1_diffs'] = []
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')

    lpath = run / 'ledgers.jsonl'
    if lpath.is_file() and lpath.read_text(encoding='utf-8').strip():
        ledgers = _read_jsonl(lpath)
        for rec in ledgers:
            if rec.get('unit') == target['unit'] and rec.get('step') == target['step']:
                rec['ok'] = False
                if 'REQUEST_OWNERSHIP_DIFF' not in rec.get('codes', []):
                    rec['codes'] = list(rec.get('codes', [])) + ['REQUEST_OWNERSHIP_DIFF']
                for srec in rec.get('seats', []):
                    if srec.get('seat') == target['seat']:
                        srec['ok'] = False
                        if 'REQUEST_OWNERSHIP_DIFF' not in srec.get('codes', []):
                            srec['codes'] = list(srec.get('codes', [])) + ['REQUEST_OWNERSHIP_DIFF']
        _write_jsonl(lpath, ledgers)
    else:
        from . import a2_lower_w as LW
        ledgers = []
        for u in units:
            for s in range(u['request_steps']):
                b = bounds.get((u['unit'], s)) or {}
                reqs = b.get('requests') or (None, None)
                seats = []
                step_codes = []
                for seat in (0, 1):
                    b_sha = LW.canonical_request_sha256(reqs[seat])
                    is_target = (u['unit'], s, seat) == (target['unit'], target['step'], target['seat'])
                    scodes = ['REQUEST_OWNERSHIP_DIFF'] if is_target else []
                    if is_target:
                        step_codes.append('REQUEST_OWNERSHIP_DIFF')
                    seats.append({
                        'seat': seat,
                        'owner': f'p{seat + 1}',
                        'status': 'absent_present' if is_target else ('matched' if b_sha else 'absent_absent'),
                        'request_source': 'side.activeRequest',
                        'source_independent': True,
                        'captured_stream_source': 'captured_stream',
                        'captured_prefix_sha256': '0' * 64,
                        'captured_lines': 1,
                        'captured_request_count': 0 if is_target else (1 if b_sha else 0),
                        'captured_request_positions': [] if is_target else ([0] if b_sha else []),
                        'request_position': None if is_target else (0 if b_sha else None),
                        'request_ordinal': None if is_target else (1 if b_sha else None),
                        'request_sha256': None if is_target else b_sha,
                        'request_canonical_sha256': None if is_target else b_sha,
                        'boundary_request_canonical_sha256': b_sha,
                        'wait': False,
                        'superseded_requests': [],
                        'corrections': [],
                        'errors': [],
                        'correction_status': 'none',
                        'correction_summary': {
                            'recorded': {'submitted': 0, 'rejected': 0, 'corrected': 0},
                            'observed': {'errors': 0, 'correction_requests': 0, 'superseded_requests': 0},
                        },
                        'readers': {},
                        'ok': not scodes,
                        'codes': scodes,
                    })
                ledgers.append({
                    'schema': 'pokezero.a2.ingest_reconciliation.v1',
                    'unit': u['unit'],
                    'step': s,
                    'ok': not step_codes,
                    'codes': step_codes,
                    'request_source': 'side.activeRequest',
                    'source_independent': True,
                    'seats': seats,
                })
        _write_jsonl(lpath, ledgers)
    _reseal(run)


# ---------------------------------------------------------------------------------------------------------------
# Mutation 8: SHOWDOWN_ERROR attempting to shorten the scored prefix (ER §3).

def mutate_showdown_error_shortened_prefix(run: Path) -> None:
    units = _units(run)
    u = units[0]
    uname = u['unit']
    u['status'] = 'SHOWDOWN_ERROR'
    u['mismatch_step'] = 1
    u['mismatch_phase'] = 'SHOWDOWN_ERROR'
    _write_jsonl(run / 'units.jsonl', units, schema_kind='unit')

    rows = _rows(run)
    for r in rows:
        if r['unit'] == uname and r['step'] >= 1:
            r['boundary_kind'] = 'PD'
            r['class'] = 'POST_DIVERGENCE'
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')

    gpath = _games_path(run)
    if gpath is not None:
        games = _read_jsonl(gpath)
        for g in games:
            if g.get('unit') == uname:
                g['status'] = 'SHOWDOWN_ERROR'
                g['first_divergence_step'] = 1
                g['eligibility_reason'] = 'SHOWDOWN_ERROR'
        _write_jsonl(gpath, games)
    _reseal(run)


# ---------------------------------------------------------------------------------------------------------------
# Mutation 9: P-only mask asymmetry (ER §6: identical discrepancy in a P-excluded cell fails DW, accepted by PW).

def mutate_p_only_mask_asymmetry(run: Path) -> None:
    """Perturb W's opponent numeric column 43 (a registered law-3 P-excluded cell): PW excludes it (0 kept diffs,
    1 excluded), while DW MUST FAIL with DW_DIFFERENCE because DW has zero exclusions."""
    row = _compared_row(run)
    prefix = f"{row['step']}/{row['seat']}/"
    holder = {}

    def edit(arrays):
        d = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'd/')}
        w_delta = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'w/')}
        w = S.decode_delta(d, w_delta, 29, row['readers']['W']['sha256'])
        w['numeric_features'] = np.asarray(w['numeric_features']).copy()
        # Token 7 = opponent slot 0, numeric column 43 = CANDIDATE_SET_COUNT (in 51-cell PW law-3 list).
        w['numeric_features'][7, 43] = np.float32(float(w['numeric_features'][7, 43]) + 1.0)
        for k, v in S.encode_delta(d, w, 29).items():
            arrays[prefix + 'w/' + k] = v
        holder['sha'] = S.view_digest(w, 29)

    _rewrite_shard(run, row['unit'], edit)
    rows = _rows(run)
    for r in rows:
        if (r['unit'], r['step'], r['seat']) == (row['unit'], row['step'], row['seat']):
            r['readers']['W']['sha256'] = holder['sha']
            r['dw'] = {'n_diffs': 0, 'excluded': 0, 'diffs': []}
            r['pw'] = {'n_diffs': 0, 'excluded': 1, 'diffs': []}
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')
    _reseal(run)


# ---------------------------------------------------------------------------------------------------------------
# Control-signature negatives cut from a real sealed run's own rows & anchors (Item 4 & Item 6).

def _run_control_signature_cases(real_run: Path) -> dict[str, dict]:
    rows = _rows(real_run)
    units = _units(real_run)
    anchors = _read_jsonl(real_run / 'anchors.jsonl')
    pr_row = next(r for r in rows if r['boundary_kind'] == 'PR')
    pp_anchor = next(
        (a for a in anchors if a.get('schema') == 'pokezero.a2.anchor.v1'
         and str(a.get('anchor', '')).startswith('S-PP') and a.get('status') == 'ok'),
        {'case': pr_row['unit'], 'step': pr_row['step'], 'observer': pr_row['seat'],
         'anchor': 'S-PP.effective', 'status': 'ok',
         'D': {'fraction': 1.0, 'valid': True}, 'W': {'fraction': 1.0, 'valid': True},
         'P': {'fraction': 1.0, 'valid': True}, 'expected': {'fraction': 1.0, 'valid': True}},
    )
    clean_counterpart = {
        'clean': True, 'kind': 'clean', 'fault': None, 'corrupt': None, 'findings': [],
        'rows': rows, 'anchors': [pp_anchor],
    }

    def base_evidence():
        return {
            'kind': 'fault',
            'route': 'declared',
            'injection': {'name': 'pp_shared', 'applied': True},
            'units': units,
            'rows': [dict(r) for r in rows],
            'events': [{
                'case': pp_anchor['case'],
                'step': pp_anchor['step'],
                'seat': pp_anchor['observer'],
                'cell': 'S-PP.effective',
                'phase': 'PR',
                'readers': ['D', 'W', 'P'],
                'values': {
                    'D': {'fraction': 0.5, 'valid': True},
                    'W': {'fraction': 0.5, 'valid': True},
                    'P': {'fraction': 0.5, 'valid': True},
                },
                'expected': {'fraction': 0.25, 'valid': True},
                'outcome': 'shared_anchor_fail',
            }],
        }

    out = {}

    # Positive control: exact pp_shared signature passes.
    f_ok = E.Findings()
    D.check_control_signature('pp_shared', base_evidence(), findings=f_ok, counterpart=clean_counterpart)
    out['control_pp_shared_exact_pass'] = {
        'codes': sorted({x['code'] for x in f_ok.items}),
        'passed': len(f_ok.items) == 0,
    }

    # Wrong cell: S-ITEM instead of S-PP.
    ev_cell = base_evidence()
    ev_cell['events'][0]['cell'] = 'S-ITEM.possession'
    f_cell = E.Findings()
    D.check_control_signature('pp_shared', ev_cell, findings=f_cell, counterpart=clean_counterpart)
    codes = sorted({x['code'] for x in f_cell.items})
    out['control_wrong_cell'] = {
        'codes': codes, 'expected': ['CONTROL_CELL_MISMATCH'],
        'passed': 'CONTROL_CELL_MISMATCH' in codes,
    }

    # Null reader values (D=W=P=None).
    ev_null = base_evidence()
    ev_null['events'][0]['values'] = {'D': None, 'W': None, 'P': None}
    f_null = E.Findings()
    D.check_control_signature('pp_shared', ev_null, findings=f_null, counterpart=clean_counterpart)
    codes = sorted({x['code'] for x in f_null.items})
    out['control_null_readers'] = {
        'codes': codes, 'expected': ['CONTROL_READERS_MISMATCH'],
        'passed': 'CONTROL_READERS_MISMATCH' in codes,
    }

    # Wrong phase (PW instead of PR).
    ev_phase = base_evidence()
    ev_phase['events'][0]['phase'] = 'PW'
    f_phase = E.Findings()
    D.check_control_signature('pp_shared', ev_phase, findings=f_phase, counterpart=clean_counterpart)
    codes = sorted({x['code'] for x in f_phase.items})
    out['control_wrong_phase'] = {
        'codes': codes, 'expected': ['CONTROL_PHASE_MISMATCH'],
        'passed': 'CONTROL_PHASE_MISMATCH' in codes,
    }

    # Unrelated refusal (W_REFUSED) on a row.
    ev_ref = base_evidence()
    ev_ref['rows'][0]['class'] = 'W_REFUSED'
    f_ref = E.Findings()
    D.check_control_signature('pp_shared', ev_ref, findings=f_ref, counterpart=clean_counterpart)
    codes = sorted({x['code'] for x in f_ref.items})
    out['control_unrelated_refusal'] = {
        'codes': codes, 'expected': ['CONTROL_UNRELATED_FAILURE'],
        'passed': 'CONTROL_UNRELATED_FAILURE' in codes,
    }

    return out


FILE_MUTATION_CASES = (
    ('truncated_boundary_matching_count', mutate_truncated_boundary_matching_count, {'EXTENT_DISPOSITION_MISMATCH'}),
    ('truncated_boundary_claimed_terminal', mutate_truncated_boundary_claimed_terminal, {'TERMINAL_EXTENT_MISMATCH'}),
    ('false_summary_dw_zero', mutate_false_summary_dw_zero, {'DW_COUNT_MISMATCH', 'DW_DIFFERENCE'}),
    ('false_summary_pw_zero', mutate_false_summary_pw_zero, {'PW_COUNT_MISMATCH', 'PW_DIFFERENCE'}),
    ('omitted_cell_family_names_kept', mutate_omitted_cell_family_names_kept, {'COMPARISON_CELL_OMITTED'}),
    ('anchor_value_altered_status_ok', mutate_anchor_value_altered_status_ok, {'ANCHOR_VALUE_MISMATCH'}),
    ('anchor_fact_altered_status_ok', mutate_anchor_fact_altered_status_ok, {'ANCHOR_STATUS_FALSE_OK'}),
    ('activation_value_changed_coord_kept', mutate_activation_value_changed_coord_kept, {'ACTIVATION_VALUE_DEFAULT'}),
    ('ledger_code_on_compared_row', mutate_ledger_code_on_compared_row, {'LEDGER_CODE_ON_COMPARED_ROW'}),
    ('showdown_error_shortened_prefix', mutate_showdown_error_shortened_prefix,
     {'UNIT_FATAL_STATUS', 'FATAL_STATUS_SHORTENED_PREFIX'}),
    ('p_only_mask_asymmetry', mutate_p_only_mask_asymmetry, {'DW_DIFFERENCE'}),
)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Run production-path H-zeta directed evaluator negatives on a real sealed run.')
    p.add_argument('run', help='path to a real sealed run directory with COMPARED rows')
    p.add_argument('--lawdep-cells', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--capabilities', required=True)
    p.add_argument('--ledger-run', default=None, help='optional real sealed run with ledgers.jsonl for ledger negative')
    p.add_argument('--consumed-run', default=None, help='optional real sealed run with consumed.json/.jsonl')
    p.add_argument('--consumed-registration', default=None, help='registered consumed registration JSON')
    p.add_argument('--consumed-unit', action='append', default=None, help='expected unit id for consumed verifier')
    p.add_argument('--w-equiv-dir', default=None, help='optional real sealed W-equivalence output dir')
    p.add_argument('--w-equiv-run', default=None, help='real sealed parity run corresponding to --w-equiv-dir')
    p.add_argument('--w-equiv-unit', action='append', default=None, help='expected unit id for W-equivalence verifier')
    p.add_argument('--w-equiv-seal-sha256', default=None, help='expected W-equivalence seal sha256')
    a = p.parse_args(argv)

    kw = dict(lawdep_cells=a.lawdep_cells, manifest=a.manifest, capabilities=a.capabilities,
              development_subset='slice-dev')
    out = {}
    ok = True

    for name, fn, want in FILE_MUTATION_CASES:
        src = Path(a.ledger_run) if (name == 'ledger_code_on_compared_row' and a.ledger_run) else Path(a.run)
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / 'run'
            shutil.copytree(src, copy_dir)
            try:
                fn(copy_dir)
                verdict, findings, _ = E.evaluate(copy_dir, **kw)
                codes = sorted({x['code'] for x in findings})
                # Require ALL expected codes for multi-code assertions, and FAIL verdict.
                hit = verdict == 'FAIL' and want.issubset(set(codes))
                # Extra assertion for P-only mask asymmetry: PW must NOT report PW_DIFFERENCE!
                if name == 'p_only_mask_asymmetry':
                    hit = hit and ('PW_DIFFERENCE' not in codes)
            except Exception as exc:  # noqa: BLE001
                verdict, codes, hit = 'ERROR', [f'{type(exc).__name__}: {exc}'], False
            out[name] = dict(verdict=verdict, codes=codes, expected=sorted(want), passed=hit)
            ok = ok and hit

    # Control signature cases cut from the real run.
    ctrl_out = _run_control_signature_cases(Path(a.run))
    out.update(ctrl_out)
    ok = ok and all(v['passed'] for v in ctrl_out.values())

    # Optional real consumed-verifier wiring checks.
    if a.consumed_run and a.consumed_registration:
        c_units = a.consumed_unit or ['pair:3']
        f_clean = E.Findings()
        D.verify_consumed_bound(
            a.consumed_run, expected_units=c_units, expected_route='declared',
            consumed_registration=a.consumed_registration, findings=f_clean,
        )
        c_clean_ok = len(f_clean.items) == 0
        out['consumed_bound_clean'] = dict(codes=sorted({x['code'] for x in f_clean.items}), passed=c_clean_ok)
        ok = ok and c_clean_ok

        f_miss = E.Findings()
        D.verify_consumed_bound(
            a.consumed_run, expected_units=list(c_units) + ['pair:9999'], expected_route='declared',
            consumed_registration=a.consumed_registration, findings=f_miss,
        )
        miss_codes = sorted({x['code'] for x in f_miss.items})
        miss_ok = 'CONSUMED_UNIT_MISSING' in miss_codes
        out['consumed_bound_missing_unit'] = dict(
            codes=miss_codes, expected=['CONSUMED_UNIT_MISSING'], passed=miss_ok,
        )
        ok = ok and miss_ok

    # Optional real W-equivalence verifier wiring checks.
    if a.w_equiv_dir and a.w_equiv_run:
        w_units = a.w_equiv_unit or ['pair:3']
        f_wclean = E.Findings()
        wv, _ = D.verify_w_equivalence_bound(
            a.w_equiv_dir, run_dir=a.w_equiv_run, expected_units=w_units,
            findings=f_wclean, expected_seal_sha256=a.w_equiv_seal_sha256,
        )
        w_clean_ok = (wv == 'PASS' and len(f_wclean.items) == 0)
        out['w_equiv_bound_clean'] = dict(verdict=wv, codes=sorted({x['code'] for x in f_wclean.items}), passed=w_clean_ok)
        ok = ok and w_clean_ok

        f_wmiss = E.Findings()
        wv2, _ = D.verify_w_equivalence_bound(
            a.w_equiv_dir, run_dir=a.w_equiv_run, expected_units=list(w_units) + ['pair:9999'],
            findings=f_wmiss, expected_seal_sha256=a.w_equiv_seal_sha256,
        )
        wmiss_codes = sorted({x['code'] for x in f_wmiss.items})
        wmiss_ok = (wv2 == 'FAIL' and 'EQ_MISSING_UNIT' in wmiss_codes)
        out['w_equiv_bound_missing_unit'] = dict(
            verdict=wv2, codes=wmiss_codes, expected=['EQ_MISSING_UNIT'], passed=wmiss_ok,
        )
        ok = ok and wmiss_ok

    print(json.dumps(out, sort_keys=True, default=str))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
