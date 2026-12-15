"""The A2 observation-parity evaluator on the shared schema (design v2): the first vertical slice.

It reads one sealed run directory and recomputes the verdict from the evidence the runner preserved, never from the
runner's summaries:
  1. the seal: the exact file inventory, every file's sha256, size and record count, and one shard per unit;
  2. strict records (a2_schema): rows, units and boundaries;
  3. row accounting per unit (two rows per decided request step plus the two terminal rows), and boundary extent;
  4. the boundary kind and row class of every row, re-derived from the simulator's requests and battle in the bound
     boundary records and the collector's own Frames record in the row;
  5. both comparisons re-run with the production comparators on views rebuilt from the shard (D's tensors, W and P as
     exact deltas checked against their digests): D/W with no exclusion, P/W outside the registered 51 law-3 cells;
     zero differences required, and the recomputed counts must equal the row's;
  6. the simulator anchors re-evaluated offline from the bound boundaries (a2_anchors.replay over the serialized
     battles and the readers' recorded facts) and required to equal the runner's anchor rows, every anchored cell ok.

Verdict: PASS_QUALIFYING (0) only under the counted entry with the frozen run specification (not in this slice);
FAIL (1) on any failed check, listed with its code and coordinate; NON_QUALIFYING (3) when every applicable check
passes on a run that is a marked development subset. A counted invocation missing evidence is FAIL, never
NON_QUALIFYING.
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from . import a2_schema as S

EXIT = dict(PASS_QUALIFYING=0, FAIL=1, NON_QUALIFYING=3)
REQUIRED_FILES = ('rows.jsonl', 'units.jsonl', 'anchors.jsonl', 'run.json')
UNSEALED_LOGS = ('timing.jsonl', 'memory.jsonl', 'p_lifecycle.jsonl', 'seal.json')
# The evaluator's own inventory: every sealed file must match one of these (anything else is refused).
ALLOWED_FILES = re.compile(r'^(rows|units|pairs|cases|anchors|facts|replay|a1_source|ledgers|consumed)\.jsonl$|^(games|boundaries)\.jsonl(\.gz)?$'
                           r'|^(coverage|run|receipt|p_runtime_identity|runtime_identity|consumed)\.json$|^w_constructed\.[a-z]+\.schema\.json$'
                           r'|^d_shards/[A-Za-z0-9_.-]+\.npz$')


class Findings:
    def __init__(self):
        self.items = []

    def fail(self, code, where, detail=''):
        self.items.append(dict(code=code, where=where, detail=str(detail)))


def _lines(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        return fh.read().splitlines()


def _check_seal_record(run, f):
    """(seal_record, files) after checking each file against disk; (None, None) if the seal itself is unusable."""
    try:
        seal = S.read(_lines(run / 'seal.json'), 'seal')
    except (OSError, S.SchemaError, ValueError) as error:
        f.fail('SEAL_UNREADABLE', 'seal.json', error)
        return None, None
    if len(seal) != 1:
        f.fail('SEAL_UNREADABLE', 'seal.json', f'{len(seal)} records')
        return None, None
    files = seal[0]['files']
    for name in REQUIRED_FILES:
        if name not in files:
            f.fail('SEAL_MISSING_FILE', name)
    if not any(n.startswith('boundaries.jsonl') for n in files):
        f.fail('SEAL_MISSING_FILE', 'boundaries.jsonl[.gz]')
    for name, entry in sorted(files.items()):
        path = run / name
        if not path.is_file():
            f.fail('SEAL_FILE_ABSENT', name)
            continue
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != entry['sha256'] or len(blob) != entry['bytes']:
            f.fail('SEAL_STALE', name, 'content differs from its sealed digest')
    for name in sorted(files):
        if not ALLOWED_FILES.match(name):
            f.fail('SEAL_UNEXPECTED_FILE', name)
    on_disk = {str(p.relative_to(run)) for p in run.rglob('*') if p.is_file()}
    for extra in sorted(on_disk - set(files) - set(UNSEALED_LOGS)):
        f.fail('SEAL_UNLISTED_FILE', extra)
    return seal[0], files


def check_seal(run, f):
    """The seal's files, after checking each against the bytes on disk; None if the seal itself is unusable."""
    _, files = _check_seal_record(run, f)
    return files


def boundary_kinds(boundary, step, request_steps, mismatch_step):
    """(kind seat 0, kind seat 1) re-derived from the bound boundary record: the simulator's own requests and battle."""
    from .a2_records import sim_seat
    out = []
    for seat in (0, 1):
        if mismatch_step is not None and step >= mismatch_step:
            out.append('PD')
        elif step == request_steps:
            out.append('NT' if (boundary.get('battle') or {}).get('ended') else 'NS')
        else:
            requests = boundary.get('requests') or (None, None)
            out.append('PR' if sim_seat(requests[seat])[0] else 'PW')
    return tuple(out)


def expected_class(row, kind, route):
    """The closed class table from the row's own evidence (never the row's class field)."""
    if kind == 'PD':
        return 'POST_DIVERGENCE'
    if kind == 'NT':
        return 'TERMINAL'
    if kind == 'NS':
        return 'STOPPED'
    frames = row['frames']
    if row['stage1_diffs'] or (frames is not None and frames['requested'] != row['sim']['requested']):
        return 'OWNERSHIP_DIFF'
    if kind == 'PW':
        return 'WAITING'
    if frames is None or frames['errors']:
        return 'D_ERROR'
    if route == 'guard_d_only':
        return 'COMPARED'
    if not row['readers']['W']['present']:
        return 'W_REFUSED'
    if route in ('declared', 'custom_P') and not row['readers']['P']['present']:
        return 'P_REFUSED'
    return 'COMPARED'


def _npz_views(shard, step, seat):
    def take(prefix):
        keys = [k for k in shard.files if k.startswith(prefix)]
        return {k[len(prefix):]: shard[k] for k in keys}
    return take(f'{step}/{seat}/d/'), take(f'{step}/{seat}/w/'), take(f'{step}/{seat}/p/')


def compare_row(row, shard, lawdep, f):
    """Re-run D/W (no exclusion) and P/W (route-specific exclusion) on the rebuilt views."""
    from . import a2_anchors
    from . import a2_evaluate_directed as D
    from .a2_python_view import compare_PW
    from .observation_parity_gate import first_diffs
    route = row['route']
    if route == 'guard_d_only':
        return
    where = f"{row['unit']}/{row['step']}/{row['seat']}"
    d, w_delta, p_delta = _npz_views(shard, row['step'], row['seat'])
    if not d:
        f.fail('VIEW_MISSING', where, 'D')
        return
    if S.view_digest(d, 29) != row['readers']['D']['sha256']:
        f.fail('VIEW_DIGEST', where, 'D')
        return
    try:
        w = S.decode_delta(d, w_delta, 29, row['readers']['W']['sha256'])
    except (KeyError, S.SchemaError) as error:
        f.fail('VIEW_MISSING' if isinstance(error, KeyError) else error.code, where, f'W {error}')
        return
    dw_shapes_ok = D.check_view_coverage_and_semantics(row, d, w, None, lawdep, f)
    if route in ('declared', 'literal_L3') and dw_shapes_ok:
        diffs_dw, n_dw = first_diffs(d, w)
        if row['dw'] is None or row['dw']['n_diffs'] != n_dw:
            f.fail('DW_COUNT_MISMATCH', where,
                   f"row {None if row['dw'] is None else row['dw']['n_diffs']}, recomputed {n_dw}")
        if n_dw:
            gaps = a2_anchors.standing_gaps_for_diff(diffs_dw[0], readers=('D', 'W')) if diffs_dw else ()
            gap_tag = f" [standing_gaps={','.join(gaps)}]" if gaps else ''
            f.fail('DW_DIFFERENCE', where, f'{n_dw}{gap_tag}')
    if route not in ('declared', 'custom_P'):
        return
    try:
        p = S.decode_delta(d, p_delta, 23, row['readers']['P']['sha256'])
    except (KeyError, S.SchemaError) as error:
        f.fail('VIEW_MISSING' if isinstance(error, KeyError) else error.code, where, f'P {error}')
        return
    p_shapes_ok = D.check_view_coverage_and_semantics(row, None, None, p, lawdep, f)
    if not (dw_shapes_ok and p_shapes_ok):
        return
    p['admitted'] = True
    w23 = dict(w, admitted=True)
    try:
        diffs = compare_PW(p, w23)
    except ValueError as error:
        f.fail('COMPARISON_CELL_OMITTED', where, f'P/W shape mismatch: {error}')
        return
    kept = [x for x in diffs if not _excluded(x, lawdep)]
    excluded = len(diffs) - len(kept)
    if row['pw'] is None or row['pw']['n_diffs'] != len(kept) or row['pw']['excluded'] != excluded:
        f.fail('PW_COUNT_MISMATCH', where, f"row {row['pw']}, recomputed {len(kept)} kept {excluded} excluded")
    if kept:
        gaps = a2_anchors.standing_gaps_for_diff(kept[0], readers=('P', 'W'))
        gap_tag = f" [standing_gaps={','.join(gaps)}]" if gaps else ''
        f.fail('PW_DIFFERENCE', where, f'{kept[0]}{gap_tag}')


def _excluded(diff, lawdep):
    from .a2_facts import OPP_TOKENS, OWN_TOKENS
    if lawdep is None or diff.get('token') is None or diff.get('column') is None:
        return False
    token = int(diff['token'])
    role = 'opponent' if token in OPP_TOKENS else 'own' if token in OWN_TOKENS else 'field' if token == 0 else None
    kind = {'numeric_features': 'numeric', 'categorical_ids': 'categorical'}.get(diff.get('field'))
    return (role, kind, int(diff['column'])) in lawdep


def load_cells(path):
    """The registered exclusion cell set {(role, kind, column)} from a file path or pre-loaded set/None."""
    if path is None:
        return None
    if isinstance(path, (set, frozenset)):
        return frozenset(path)
    from . import a2_registration as REG
    doc = S.loads(Path(path).read_text(encoding='utf-8'))
    return REG.parse_exclusion_cells(doc)


def check_anchors(run, boundaries, manifest_path, capabilities_path, f, *, recomputed_out=None):
    """The anchors re-evaluated offline from the bound boundaries must equal the runner's rows, every anchored cell ok."""
    from . import a2_anchors, a2_evaluate_directed as D, a2_manifest
    manifest = a2_manifest.load(manifest_path)
    capabilities = json.loads(Path(capabilities_path).read_text())
    by_source = {}
    for b in boundaries:
        by_source.setdefault(b['source'], []).append(b)
    recomputed = []
    for source, items in by_source.items():
        recomputed += a2_anchors.replay(items, manifest, capabilities=capabilities,
                                        own_pp_readers=a2_anchors.app.own_pp_readers_from(manifest), source=source)
    if recomputed_out is not None:
        recomputed_out.extend(recomputed)
    written = [S.loads(line) for line in _lines(run / 'anchors.jsonl') if line.strip()]

    D.check_anchors_strict(recomputed, written, f)

    def key(r):
        return json.dumps({k: r.get(k) for k in sorted(r) if k not in ('seconds',)}, sort_keys=True, default=str)
    a, b = {key(r) for r in recomputed}, {key(r) for r in written}
    for missing in sorted(a - b)[:20]:
        f.fail('ANCHOR_MISSING', json.loads(missing).get('case'), missing)
    for extra in sorted(b - a)[:20]:
        f.fail('ANCHOR_UNEXPECTED', json.loads(extra).get('case'), extra)
    for r in recomputed:
        if r.get('status') not in ('ok', 'excluded', 'UNANCHORED_SIMULATOR', 'NOT_REPRESENTED', 'omitted') \
                and r.get('schema') == 'pokezero.a2.anchor.v1':
            gaps = a2_anchors.standing_gaps_for_anchor(r)
            gap_tag = f" [standing_gaps={','.join(gaps)}]" if gaps else ''
            f.fail('ANCHOR_FAILED', f"{r.get('case')}/{r.get('step')}", f'{json.dumps(r, default=str)}{gap_tag}')
    return len(recomputed)


def evaluate_run_evidence(
    run,
    *,
    lawdep_cells,
    manifest,
    capabilities,
    f=None,
    allow_qualifying_flag=False,
    reg_manifest=None,
    expected_units=None,
    expected_route=None,
    expected_exec_id=None,
    consumed_registration=None,
    require_consumed=False,
    w_equivalence_dir=None,
    w_equivalence_seal_sha256=None,
    require_w_equivalence=False,
    bound_games=None,
    expected_scripts=None,
    require_games=False,
    require_ledgers=False,
    directed_floors=None,
    control_signature=None,
    control_evidence=None,
    control_counterpart=None,
):
    """Run every per-run evidence check (seal, strict schema, accounting, boundary sequence, Stage 1 / ledgers,
    comparisons, anchors, recomputed activations & hazards, optional verifier wiring, directed floors, and
    negative-control signatures) into `f`.

    Returns (stats, parsed_dict_or_None). Never grants PASS_QUALIFYING; verdict resolution goes through `a2_counted`.
    """
    from . import a2_evaluate_directed as D

    run = Path(run)
    f = Findings() if f is None else f
    seal_rec, files = _check_seal_record(run, f)
    if files is None:
        return {}, None
    try:
        run_doc = S.loads((run / 'run.json').read_text(encoding='utf-8'))
        if not isinstance(run_doc, dict):
            raise S.SchemaError('TYPE', 'run.json', 'object required')
        rows = S.read(_lines(run / 'rows.jsonl'), 'row')
        units = S.read(_lines(run / 'units.jsonl'), 'unit')
        bname = 'boundaries.jsonl.gz' if (run / 'boundaries.jsonl.gz').exists() else 'boundaries.jsonl'
        boundaries = [S.loads(line) for line in _lines(run / bname) if line.strip()]
    except (OSError, S.SchemaError, ValueError) as error:
        f.fail(getattr(error, 'code', 'RECORD_UNREADABLE'), getattr(error, 'path', 'records'), error)
        return {}, None
    if not allow_qualifying_flag and run_doc.get('qualifying') is True:
        f.fail('QUALIFYING_CLAIM_WITHOUT_ENTRY', 'run.json',
               'run.json claims qualifying=true without invoking the counted entry (a2_counted --qualifying)')

    # Sealed runtime & process identity + warm-cache assertion.
    from . import a2_runtime_identity as RI
    runtime_doc = RI.verify_runtime_identity(
        run,
        run_doc=run_doc,
        seal_rec=seal_rec,
        sealed_files=files,
        findings=f,
        expected_exec_id=expected_exec_id,
        expected_route=expected_route,
        require_record=False,
    )
    lawdep = load_cells(lawdep_cells)
    by_unit = {}
    for r in rows:
        by_unit.setdefault(r['unit'], []).append(r)
    bounds = {}
    for b in boundaries:
        key = (b['case'], b['step'])
        if key in bounds:
            f.fail('DUPLICATE_BOUNDARY', f'{key}')
        bounds[key] = b
    stats = dict(units=len(units), rows=len(rows), compared=0, waiting=0, terminal=0)
    for u in units:
        name, steps = u['unit'], u['request_steps']
        if u['harness_error'] is not None:
            f.fail('HARNESS_ERROR', name, u['harness_error'])
        urows = by_unit.pop(name, [])
        coords = sorted((r['step'], r['seat']) for r in urows)
        if coords != [(s, seat) for s in range(steps + 1) for seat in (0, 1)]:
            f.fail('ROW_ACCOUNTING', name, f'{len(urows)} rows for {steps} request steps')
        if u['shard'] is None or files.get(f"d_shards/{u['shard']}", {}).get('sha256') != u['shard_sha256']:
            f.fail('SHARD_UNBOUND', name)
            continue
        with np.load(run / 'd_shards' / u['shard'], allow_pickle=False) as shard:
            for r in sorted(urows, key=lambda r: (r['step'], r['seat'])):
                where = f"{name}/{r['step']}/{r['seat']}"
                b = bounds.get((name, r['step']))
                if b is None:
                    f.fail('BOUNDARY_MISSING', where)
                    continue
                kind = boundary_kinds(b, r['step'], steps, u['mismatch_step'])[r['seat']]
                if kind != r['boundary_kind']:
                    f.fail('BOUNDARY_KIND', where, f"row {r['boundary_kind']}, derived {kind}")
                cls = expected_class(r, kind, r['route'])
                if cls != r['class']:
                    f.fail('ROW_CLASS', where, f"row {r['class']}, derived {cls}")
                if kind == 'PR' and r['frames'] is None:
                    f.fail('FRAMES_MISSING', where)
                if kind == 'PR' and r['frames'] is not None and not r['frames']['advanced']:
                    f.fail('NOT_ADVANCED', where)
                if kind == 'PR' and r['frames'] is not None and r['frames']['request_refused']:
                    f.fail('REQUEST_REFUSED', where)
                if cls == 'COMPARED':
                    stats['compared'] += 1
                    compare_row(r, shard, lawdep, f)
                elif cls in ('OWNERSHIP_DIFF', 'D_ERROR', 'W_REFUSED', 'P_REFUSED', 'GAME_IDENTITY_REFUSED'):
                    f.fail(cls, where)
                stats['waiting'] += cls == 'WAITING'
                stats['terminal'] += cls == 'TERMINAL'
    for name in by_unit:
        f.fail('ROWS_WITHOUT_UNIT', name)

    # Exact ordered boundary sequence, closed status tables, and driver transcript reconciliation (ER §3).
    games_by_unit = D.check_boundary_sequence_and_transcript(
        run, units, rows, boundaries, run_doc, f,
        counted=allow_qualifying_flag,
        bound_games=bound_games,
        expected_scripts=expected_scripts,
        require_games=require_games,
    )

    # Independent Stage 1 and ingestion/reconciliation ledger checks (ER §3, Design v2 §7).
    ledgers_by_coord = D.check_stage1_and_ledgers(
        run, units, rows, boundaries, f,
        require_ledgers=require_ledgers,
        games_by_unit=games_by_unit,
    )

    # Offline simulator anchor replay + strict coordinate-joined value verification.
    recomputed_anchors = []
    stats['anchors'] = check_anchors(run, boundaries, manifest, capabilities, f, recomputed_out=recomputed_anchors)

    # Recomputed activations & hazards (cells 117/118) from rebuilt views over eligible clean population only.
    derived = D.recompute_activations_and_hazards(
        run, units, rows, boundaries, run_doc, manifest, f,
        ledgers_by_coord=ledgers_by_coord,
    )
    stats['recomputed_activations'] = len(derived['first_activations'])
    stats['hazard_compared'] = derived['hazards']['compared_decisions']

    # Registration-bound verifier wiring: consumed.json/.jsonl and W-construction equivalence.
    has_consumed_files = (run / 'consumed.json').exists() or (run / 'consumed.jsonl').exists()
    if consumed_registration is not None or require_consumed or has_consumed_files:
        D.verify_consumed_bound(
            run,
            expected_units=expected_units,
            expected_route=expected_route,
            consumed_registration=consumed_registration,
            findings=f,
            reg_manifest=reg_manifest,
            expected_exec_id=expected_exec_id,
            sealed_files=files,
        )
    if w_equivalence_dir is not None or require_w_equivalence:
        D.verify_w_equivalence_bound(
            w_equivalence_dir,
            run_dir=run,
            expected_units=expected_units,
            findings=f,
            reg_manifest=reg_manifest,
            expected_seal_sha256=w_equivalence_seal_sha256,
            expected_exec_id=expected_exec_id,
        )

    # Directed floors bound to their required discriminating observation.
    floor_results = None
    if directed_floors is not None:
        floor_results = D.check_directed_floors(
            directed_floors,
            derived=derived,
            units=units,
            rows=rows,
            recomputed_anchors=recomputed_anchors,
            run_doc=run_doc,
            findings=f,
        )

    # Negative-control exact signature verification.
    if control_signature is not None:
        ev = control_evidence if control_evidence is not None else {
            'kind': run_doc.get('kind'),
            'route': run_doc.get('route'),
            'injection': {'name': run_doc.get('fault') or run_doc.get('corrupt'), 'applied': bool(run_doc.get('fault') or run_doc.get('corrupt'))},
            'units': units,
            'rows': rows,
            'events': [],
        }
        D.check_control_signature(
            control_signature, ev, findings=f, reg_manifest=reg_manifest, counterpart=control_counterpart,
        )

    parsed = dict(
        seal=seal_rec, files=files, run_doc=run_doc, runtime_doc=runtime_doc, rows=rows, units=units, boundaries=boundaries,
        games=games_by_unit, ledgers_by_coord=ledgers_by_coord, recomputed_anchors=recomputed_anchors,
        derived=derived, directed_floors=floor_results,
    )
    return stats, parsed


def evaluate(
    run,
    *,
    lawdep_cells,
    manifest,
    capabilities,
    development_subset,
    reg_manifest=None,
    expected_units=None,
    expected_route=None,
    expected_exec_id=None,
    consumed_registration=None,
    require_consumed=False,
    w_equivalence_dir=None,
    w_equivalence_seal_sha256=None,
    require_w_equivalence=False,
    bound_games=None,
    expected_scripts=None,
    require_games=False,
    require_ledgers=False,
    directed_floors=None,
    control_signature=None,
    control_evidence=None,
    control_counterpart=None,
):
    from . import a2_counted
    f = Findings()
    stats, parsed = evaluate_run_evidence(
        run,
        lawdep_cells=lawdep_cells,
        manifest=manifest,
        capabilities=capabilities,
        f=f,
        allow_qualifying_flag=False,
        reg_manifest=reg_manifest,
        expected_units=expected_units,
        expected_route=expected_route,
        expected_exec_id=expected_exec_id,
        consumed_registration=consumed_registration,
        require_consumed=require_consumed,
        w_equivalence_dir=w_equivalence_dir,
        w_equivalence_seal_sha256=w_equivalence_seal_sha256,
        require_w_equivalence=require_w_equivalence,
        bound_games=bound_games,
        expected_scripts=expected_scripts,
        require_games=require_games,
        require_ledgers=require_ledgers,
        directed_floors=directed_floors,
        control_signature=control_signature,
        control_evidence=control_evidence,
        control_counterpart=control_counterpart,
    )
    if parsed is None:
        return 'FAIL', f.items, stats
    return a2_counted.resolve_dev_verdict(f, development_subset=development_subset, stats=stats)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('run')
    p.add_argument('--lawdep-cells', required=True, help='the registered 51-cell law-3 file')
    p.add_argument('--manifest', required=True)
    p.add_argument('--capabilities', required=True)
    p.add_argument('--development-subset', default=None, help='the registered development subset id (dev only)')
    p.add_argument('--findings-out', default=None, help='write EVERY finding here (JSONL), uncut')
    p.add_argument('--consumed-registration', default=None, help='registered consumed-check JSON (bound by sha256)')
    p.add_argument('--w-equivalence-dir', default=None, help='sealed W-construction equivalence output directory')
    p.add_argument('--w-equivalence-seal-sha256', default=None, help='registered W-equivalence seal sha256')
    p.add_argument('--expected-unit', action='append', default=None, help='expected unit id from registration')
    p.add_argument('--expected-route', default=None, help='expected route from registration')
    p.add_argument('--require-games', action='store_true')
    p.add_argument('--require-ledgers', action='store_true')
    a = p.parse_args(argv)
    verdict, findings, stats = evaluate(
        a.run,
        lawdep_cells=a.lawdep_cells,
        manifest=a.manifest,
        capabilities=a.capabilities,
        development_subset=a.development_subset,
        expected_units=a.expected_unit,
        expected_route=a.expected_route,
        consumed_registration=a.consumed_registration,
        w_equivalence_dir=a.w_equivalence_dir,
        w_equivalence_seal_sha256=a.w_equivalence_seal_sha256,
        require_games=a.require_games,
        require_ledgers=a.require_ledgers,
    )
    if a.findings_out:
        with open(a.findings_out, 'w') as fh:
            for item in findings:
                fh.write(json.dumps(item, sort_keys=True) + '\n')
    print(json.dumps(dict(verdict=verdict, findings=findings[:100], n_findings=len(findings), stats=stats),
                     sort_keys=True))
    return EXIT[verdict]


if __name__ == '__main__':
    sys.exit(main())
