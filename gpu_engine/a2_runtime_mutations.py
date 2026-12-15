"""Production-path negatives for runtime identity, warm-cache assertion, closed eligibility table, and
submitted simulator action vs D `map_actions`.

Each negative mutates a copy of a REAL sealed run directory and re-seals through
`observation_parity_gate.seal_run` so the fault reaches the semantic checker (never failing on `SEAL_STALE`),
then runs `a2_evaluate.evaluate` and requires the EXACT refusal code(s):

  1. missing_runtime_field               -> RUNTIME_FIELD_MISSING
  2. missing_runtime_field_node_sha      -> RUNTIME_FIELD_MISSING
  3. cold_cache_claimed_warm             -> RUNTIME_WARM_CACHE_COLD
  4. unknown_ending_status               -> UNKNOWN_UNIT_STATUS
  5. submitted_action_differs_from_mapped -> SUBMITTED_ACTION_MAP_MISMATCH
  6. fatal_status_shortened_prefix       -> UNIT_FATAL_STATUS + FATAL_STATUS_SHORTENED_PREFIX
  7. xla_flags_thread_cap                -> RUNTIME_XLA_THREAD_CAP_FORBIDDEN
  8. runtime_exec_id_mismatch            -> RUNTIME_EXEC_ID_MISMATCH

Usage:
    python -m gpu_engine.a2_runtime_mutations RUN --lawdep-cells F --manifest F --capabilities F
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile

from . import a2_evaluate as E
from . import a2_runtime_identity as RI
from . import a2_schema as S


def _reseal(run: Path, *, exec_id: str | None = None) -> None:
    from . import observation_parity_gate as G
    old_id = G.RUN_IDENTITY['exec_id']
    if exec_id is not None:
        G.RUN_IDENTITY['exec_id'] = exec_id
    else:
        run_doc = S.loads((run / 'run.json').read_text(encoding='utf-8'))
        G.RUN_IDENTITY['exec_id'] = str(run_doc.get('exec_id', old_id))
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


def _games_path(run: Path) -> Path | None:
    for name in ('games.jsonl.gz', 'games.jsonl'):
        p = run / name
        if p.is_file():
            return p
    return None


def _boundaries_path(run: Path) -> Path:
    gz = run / 'boundaries.jsonl.gz'
    return gz if gz.is_file() else (run / 'boundaries.jsonl')


def _ensure_runtime_record(run: Path) -> tuple[dict, dict]:
    """Return `(run_doc, runtime_record)`, deriving a clean sealed record from `run.json` on legacy runs."""
    run_doc = S.loads((run / 'run.json').read_text(encoding='utf-8'))
    rt_path = run / RI.RUNTIME_IDENTITY_FILE
    if rt_path.is_file():
        rt_doc = S.loads(rt_path.read_text(encoding='utf-8'))
    else:
        rt_doc = RI.runtime_record_from_legacy_run_doc(run_doc)
    return run_doc, rt_doc


def _write_runtime_and_run_doc(run: Path, run_doc: dict, rt_doc: dict, *, recompute_sha: bool = True) -> None:
    if recompute_sha:
        rt_doc['runtime_sha256'] = RI.compute_runtime_sha256(rt_doc)
    ref = RI.write_runtime_record(run, rt_doc)
    run_doc['runtime_identity'] = ref
    (run / 'run.json').write_text(json.dumps(run_doc, indent=1, sort_keys=True) + '\n', encoding='utf-8')


def _fill_valid_submitted_actions_if_absent(run: Path) -> None:
    """When upgrading a legacy run copy with runtime_identity.json, populate valid submitted_actions on PR rows
    from the bound boundary + frames so only the intended mutation fails."""
    rows = S.read((run / 'rows.jsonl').read_text(encoding='utf-8').splitlines(), 'row')
    if all(r['submitted_action'] is not None for r in rows if r['boundary_kind'] == 'PR'):
        return
    bounds = {(b['case'], b['step']): b for b in _read_jsonl(_boundaries_path(run))}
    gpath = _games_path(run)
    games = {g['unit']: g for g in _read_jsonl(gpath)} if gpath is not None else {}
    for r in rows:
        if r['boundary_kind'] != 'PR' or r['submitted_action'] is not None or r['frames'] is None:
            continue
        b = bounds.get((r['unit'], r['step']))
        seat = r['seat']
        game = games.get(r['unit'])
        if game is not None and isinstance(game.get('inputs'), list) and r['step'] < len(game['inputs']):
            ch = game['inputs'][r['step']].get('choices') or []
            if len(ch) == 2 and ch[seat]:
                r['submitted_action'] = ch[seat]
                continue
        if b is None:
            continue
        act = r['frames']['action']
        eng = r['frames']['engine_action']
        party = b['battle']['sides'][seat]['pokemon']
        phys = (b.get('physical_species') or (None, None))[seat]
        if act < 4:
            r['submitted_action'] = f'move {act + 1}'
        else:
            _, active_pz = RI._active_mon_and_pz(b['battle'], seat, phys)
            lane = eng - 4
            target_pz = lane + (1 if active_pz is not None and lane >= active_pz else 0)
            for idx, mon in enumerate(party):
                if RI._mon_physical_index(mon, phys) == target_pz:
                    r['submitted_action'] = f'switch {idx + 1}'
                    break
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')


# ---------------------------------------------------------------------------------------------------------------
# Mutations.

def missing_runtime_field(run: Path) -> None:
    """Drop required `jax.device_kind` from the sealed runtime record and re-seal."""
    _fill_valid_submitted_actions_if_absent(run)
    run_doc, rt_doc = _ensure_runtime_record(run)
    del rt_doc['jax']['device_kind']
    _write_runtime_and_run_doc(run, run_doc, rt_doc, recompute_sha=True)
    _reseal(run)


def missing_runtime_field_node_sha(run: Path) -> None:
    """Drop required `node.sha256` from the sealed runtime record and re-seal."""
    _fill_valid_submitted_actions_if_absent(run)
    run_doc, rt_doc = _ensure_runtime_record(run)
    del rt_doc['node']['sha256']
    _write_runtime_and_run_doc(run, run_doc, rt_doc, recompute_sha=True)
    _reseal(run)


def cold_cache_claimed_warm(run: Path) -> None:
    """Compiled run claiming warm cache (`claimed_warm=True, probe_passed=True`) with `hits=0, misses=3`."""
    _fill_valid_submitted_actions_if_absent(run)
    run_doc, rt_doc = _ensure_runtime_record(run)
    rt_doc['execution'] = 'compiled'
    rt_doc['jax']['lowering_id'] = 'a' * 64
    rt_doc['warm_cache'] = {
        'required': True,
        'claimed_warm': True,
        'cache_dir_configured': True,
        'hits': 0,
        'misses': 3,
        'probe_passed': True,
        'keys_sample': [['miss', 'deadbeef00000001']],
    }
    _write_runtime_and_run_doc(run, run_doc, rt_doc, recompute_sha=True)
    _reseal(run)


def unknown_ending_status(run: Path) -> None:
    """Unknown ending status `MATCHED_MYSTERY` (would have passed prefix matching) in units.jsonl & games.jsonl.gz."""
    units = S.read((run / 'units.jsonl').read_text(encoding='utf-8').splitlines(), 'unit')
    units[0]['status'] = 'MATCHED_MYSTERY'
    _write_jsonl(run / 'units.jsonl', units, schema_kind='unit')
    gpath = _games_path(run)
    if gpath is not None:
        games = _read_jsonl(gpath)
        for g in games:
            if g.get('unit') == units[0]['unit']:
                g['status'] = 'MATCHED_MYSTERY'
        _write_jsonl(gpath, games)
    _reseal(run)


def submitted_action_differs_from_mapped(run: Path) -> None:
    """Set `row.submitted_action` on a real PR COMPARED row to a valid choice that maps to a DIFFERENT engine action."""
    rows = S.read((run / 'rows.jsonl').read_text(encoding='utf-8').splitlines(), 'row')
    bounds = {(b['case'], b['step']): b for b in _read_jsonl(_boundaries_path(run))}
    target = next(r for r in rows if r['boundary_kind'] == 'PR' and r['class'] == 'COMPARED' and r['frames'] is not None)
    b = bounds[(target['unit'], target['step'])]
    seat = target['seat']
    act = target['frames']['action']
    req = (b.get('requests') or (None, None))[seat]
    req_moves = (((req or {}).get('active') or [{}])[0] or {}).get('moves') or []
    # Pick a syntactically valid choice of the SAME kind (move vs move, switch vs switch) that maps to a DIFFERENT
    # engine action than D's map_actions.
    if act < 4:
        wrong_choice = f'move {((act + 1) % len(req_moves)) + 1}' if len(req_moves) > 1 else 'switch 2'
    else:
        party = b['battle']['sides'][seat]['pokemon']
        phys = (b.get('physical_species') or (None, None))[seat]
        _, active_pz = RI._active_mon_and_pz(b['battle'], seat, phys)
        lane = target['frames']['engine_action'] - 4
        mapped_pz = lane + (1 if active_pz is not None and lane >= active_pz else 0)
        alt = next(
            (idx + 1 for idx, m in enumerate(party)
             if RI._mon_physical_index(m, phys) not in (None, active_pz, mapped_pz)),
            None,
        )
        wrong_choice = f'switch {alt}' if alt is not None else ('move 1' if req_moves else 'switch 2')
    target['submitted_action'] = wrong_choice
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')
    # Also update games.jsonl.gz choice so the failure is proven to come from D map_actions verification,
    # not merely from a game transcript string mismatch.
    gpath = _games_path(run)
    if gpath is not None:
        games = _read_jsonl(gpath)
        for g in games:
            if g.get('unit') == target['unit']:
                if isinstance(g.get('inputs'), list) and target['step'] < len(g['inputs']):
                    entry = g['inputs'][target['step']]
                    if isinstance(entry.get('choices'), list) and len(entry['choices']) == 2:
                        entry['choices'][seat] = wrong_choice
                    if isinstance(entry.get('submitted_choices'), list) and len(entry['submitted_choices']) == 2:
                        entry['submitted_choices'][seat] = wrong_choice
                if isinstance(g.get('actions'), list) and target['step'] < len(g['actions']):
                    act_e = g['actions'][target['step']]
                    if isinstance(act_e.get('submitted_choices'), list) and len(act_e['submitted_choices']) == 2:
                        act_e['submitted_choices'][seat] = wrong_choice
        _write_jsonl(gpath, games)
    _reseal(run)


def fatal_status_shortened_prefix(run: Path) -> None:
    """SHOWDOWN_ERROR attempting to shorten the scored prefix at step 1."""
    units = S.read((run / 'units.jsonl').read_text(encoding='utf-8').splitlines(), 'unit')
    rows = S.read((run / 'rows.jsonl').read_text(encoding='utf-8').splitlines(), 'row')
    u = units[0]
    cut = max(0, min(1, u['request_steps']))
    u['status'] = 'SHOWDOWN_ERROR'
    u['mismatch_step'] = cut
    u['mismatch_phase'] = 'SHOWDOWN_ERROR'
    for r in rows:
        if r['unit'] == u['unit'] and r['step'] >= cut:
            r['boundary_kind'] = 'PD'
            r['class'] = 'POST_DIVERGENCE'
    _write_jsonl(run / 'units.jsonl', units, schema_kind='unit')
    _write_jsonl(run / 'rows.jsonl', rows, schema_kind='row')
    gpath = _games_path(run)
    if gpath is not None:
        games = _read_jsonl(gpath)
        for g in games:
            if g.get('unit') == u['unit']:
                g['status'] = 'SHOWDOWN_ERROR'
                g['first_divergence_step'] = cut
                g['eligibility_reason'] = 'SHOWDOWN_ERROR'
        _write_jsonl(gpath, games)
    _reseal(run)


def xla_flags_thread_cap(run: Path) -> None:
    """Smuggling a thread cap through XLA_FLAGS must fail with RUNTIME_XLA_THREAD_CAP_FORBIDDEN."""
    _fill_valid_submitted_actions_if_absent(run)
    run_doc, rt_doc = _ensure_runtime_record(run)
    raw = '--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2'
    rt_doc['xla_flags'] = {
        'raw': raw,
        'sha256': RI._sha256_text(raw),
        'modified_by_runner': False,
        'contains_thread_cap': False,  # lied about contains_thread_cap; evaluator must still detect from raw
    }
    _write_runtime_and_run_doc(run, run_doc, rt_doc, recompute_sha=True)
    _reseal(run)


def runtime_exec_id_mismatch(run: Path) -> None:
    """Sealed runtime_identity.json carrying a different exec_id than seal.json / run.json."""
    _fill_valid_submitted_actions_if_absent(run)
    run_doc, rt_doc = _ensure_runtime_record(run)
    rt_doc['exec_id'] = 'f' * 64
    _write_runtime_and_run_doc(run, run_doc, rt_doc, recompute_sha=True)
    _reseal(run)


CASES = (
    ('missing_runtime_field', missing_runtime_field, {'RUNTIME_FIELD_MISSING'}),
    ('missing_runtime_field_node_sha', missing_runtime_field_node_sha, {'RUNTIME_FIELD_MISSING'}),
    ('cold_cache_claimed_warm', cold_cache_claimed_warm, {'RUNTIME_WARM_CACHE_COLD'}),
    ('unknown_ending_status', unknown_ending_status, {'UNKNOWN_UNIT_STATUS'}),
    ('submitted_action_differs_from_mapped', submitted_action_differs_from_mapped, {'SUBMITTED_ACTION_MAP_MISMATCH'}),
    ('fatal_status_shortened_prefix', fatal_status_shortened_prefix, {'UNIT_FATAL_STATUS', 'FATAL_STATUS_SHORTENED_PREFIX'}),
    ('xla_flags_thread_cap', xla_flags_thread_cap, {'RUNTIME_XLA_THREAD_CAP_FORBIDDEN'}),
    ('runtime_exec_id_mismatch', runtime_exec_id_mismatch, {'RUNTIME_EXEC_ID_MISMATCH'}),
)


def run_mutations(
    run_dir: str | Path,
    *,
    lawdep_cells,
    manifest,
    capabilities,
    development_subset='slice-dev',
    allow_candidate_baseline: bool = False,
) -> dict:
    kw = dict(lawdep_cells=lawdep_cells, manifest=manifest, capabilities=capabilities,
              development_subset=development_subset)
    verdict, findings, stats = E.evaluate(run_dir, **kw)
    baseline_codes = sorted({x['code'] for x in findings})
    baseline_set = set(baseline_codes)
    clean_passed = verdict == 'NON_QUALIFYING'
    out = dict(clean=dict(verdict=verdict, n_findings=len(findings), codes=baseline_codes,
                          findings=findings[:20], stats=stats, passed=clean_passed))
    muts_ok = True
    for name, fn, want in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / 'run'
            shutil.copytree(run_dir, copy_dir)
            try:
                fn(copy_dir)
                v, f_items, _ = E.evaluate(copy_dir, **kw)
                codes = sorted({x['code'] for x in f_items})
                new_codes = sorted(set(codes) - baseline_set)
                hit = (
                    v == 'FAIL'
                    and want.issubset(set(codes))
                    and not (want & baseline_set)
                    and 'SEAL_STALE' not in codes
                )
            except Exception as error:  # noqa: BLE001
                v, codes, new_codes, hit = 'ERROR', [f'{type(error).__name__}: {error}'], [], False
            out[name] = dict(verdict=v, codes=codes, new_codes=new_codes, expected=sorted(want), passed=hit)
            muts_ok = muts_ok and hit
    out['mutations_passed'] = muts_ok
    out['all_passed'] = muts_ok and (clean_passed or allow_candidate_baseline)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('run')
    p.add_argument('--lawdep-cells', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--capabilities', required=True)
    p.add_argument('--development-subset', default='slice-dev')
    p.add_argument('--allow-candidate-baseline', action='store_true',
                   help='accept a candidate run with unrelated baseline findings (every mutation must still introduce its exact new code)')
    a = p.parse_args(argv)
    out = run_mutations(a.run, lawdep_cells=a.lawdep_cells, manifest=a.manifest, capabilities=a.capabilities,
                        development_subset=a.development_subset,
                        allow_candidate_baseline=a.allow_candidate_baseline)
    print(json.dumps(out, sort_keys=True, default=str))
    return 0 if out['all_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
