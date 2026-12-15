"""Production-path negatives of the A2 vertical slice: each mutates a copy of a REAL sealed run directory, re-seals
it through the runner's own sealer where the fault must reach a semantic check (a stale seal is its own case), runs
the evaluator, and requires the exact refusal code. The clean run must come out NON_QUALIFYING.

    python -m gpu_engine.a2_slice_mutations RUN --lawdep-cells F --manifest F --capabilities F
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import a2_evaluate as E
from . import a2_schema as S


def _reseal(run):
    from .observation_parity_gate import seal_run
    (run / 'seal.json').unlink()
    seal_run(run)


def _rows(run):
    return [S.loads(x) for x in (run / 'rows.jsonl').read_text().splitlines() if x.strip()]


def _write_rows(run, rows):
    with (run / 'rows.jsonl').open('w') as fh:
        for r in rows:
            S.write(fh, 'row', r)


def _compared(run):
    return next(r for r in _rows(run) if r['class'] == 'COMPARED')


def _rewrite_shard(run, row, edit):
    unit = next(u for u in S.read((run / 'units.jsonl').read_text().splitlines(), 'unit') if u['unit'] == row['unit'])
    path = run / 'd_shards' / unit['shard']
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    edit(arrays, f"{row['step']}/{row['seat']}/")
    np.savez_compressed(path, **arrays)
    import hashlib
    units = S.read((run / 'units.jsonl').read_text().splitlines(), 'unit')
    for u in units:
        if u['unit'] == row['unit']:
            u['shard_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with (run / 'units.jsonl').open('w') as fh:
        for u in units:
            S.write(fh, 'unit', u)


def missing_p(run):
    row = _compared(run)

    def edit(arrays, prefix):
        for k in [k for k in arrays if k.startswith(prefix + 'p/')]:
            del arrays[k]
    _rewrite_shard(run, row, edit)
    _reseal(run)


def false_zero(run):
    """A writer that stored a different W yet recorded zero D/W differences (digest updated to its own W)."""
    row = _compared(run)
    holder = {}

    def edit(arrays, prefix):
        d = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'd/')}
        delta = {k[len(prefix) + 2:]: arrays[k] for k in arrays if k.startswith(prefix + 'w/')}
        w = S.decode_delta(d, delta, 29, row['readers']['W']['sha256'])
        w['categorical_ids'] = np.asarray(w['categorical_ids']).copy()
        w['categorical_ids'][1, 0] += 1
        for k, v in S.encode_delta(d, w, 29).items():
            arrays[prefix + 'w/' + k] = v
        holder['sha'] = S.view_digest(w, 29)
    _rewrite_shard(run, row, edit)
    rows = _rows(run)
    for r in rows:
        if (r['unit'], r['step'], r['seat']) == (row['unit'], row['step'], row['seat']):
            r['readers']['W']['sha256'] = holder['sha']
    _write_rows(run, rows)
    _reseal(run)


def missing_anchor(run):
    lines = [x for x in (run / 'anchors.jsonl').read_text().splitlines() if x.strip()]
    keep = [x for x in lines if json.loads(x).get('status') != 'ok']
    drop = next(x for x in lines if json.loads(x).get('status') == 'ok')
    (run / 'anchors.jsonl').write_text(''.join(x + '\n' for x in lines if x is not drop))
    del keep
    _reseal(run)


def stale_seal(run):
    blob = (run / 'rows.jsonl').read_bytes()
    (run / 'rows.jsonl').write_bytes(blob + b'\n')


CASES = (('missing_p', missing_p, {'VIEW_MISSING'}), ('false_zero', false_zero, {'DW_COUNT_MISMATCH', 'DW_DIFFERENCE'}),
         ('missing_anchor', missing_anchor, {'ANCHOR_UNEXPECTED', 'ANCHOR_MISSING'}),
         ('stale_seal', stale_seal, {'SEAL_STALE'}))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--lawdep-cells', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--capabilities', required=True)
    a = p.parse_args(argv)
    kw = dict(lawdep_cells=a.lawdep_cells, manifest=a.manifest, capabilities=a.capabilities,
              development_subset='slice-dev')
    verdict, findings, stats = E.evaluate(a.run, **kw)
    out = dict(clean=dict(verdict=verdict, findings=findings[:20], stats=stats))
    ok = verdict == 'NON_QUALIFYING'
    for name, fn, want in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            shutil.copytree(a.run, run)
            try:
                fn(run)
                v, f, _ = E.evaluate(run, **kw)
                codes = sorted({x['code'] for x in f})
                hit = v == 'FAIL' and bool(want & set(codes))
            except Exception as error:   # noqa: BLE001 - a mutation that cannot be applied is a failed case
                v, codes, hit = 'ERROR', [f'{type(error).__name__}: {error}'], False
            out[name] = dict(verdict=v, codes=codes, expected=sorted(want), passed=hit)
            ok = ok and hit
    print(json.dumps(out, sort_keys=True, default=str))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
