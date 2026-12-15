"""Development tool: bound gate rows for a sample of bridge pairs (p % 10 == 3), from the gate's own driver.

Builds (or reuses) the band pool prefix that covers the sample, replays each pair with pin_gate._worker_run_slice
exactly as the acceptance chunk worker does (first_game 0, lo_offset/hi_offset = the global pair, the bridge format,
turn cap 200, request cap 1,000, full state), in parallel processes, and writes one JSONL of gate rows plus a receipt
(pool sha256, rows sha256, per-pair status). The observation-parity runner then binds each pair to its row by the
gate's comparison digest.

Usage: python -B -m gpu_engine.a2_bridge_sample SHOWDOWN_ROOT NODE OUT_DIR FIRST_PAIR COUNT WORKERS
"""
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import subprocess
import sys

BAND_LO = 3_508_020_000
FORMAT = 'gen3customgame@@@sleepclausemod'


def _one(job):
    pair, pool_path, root, node, out = job
    import numpy as np
    from gpu_engine import fidelity as F, pin_gate as PG
    with np.load(pool_path, allow_pickle=False) as z:
        metadata = json.loads(z['metadata_utf8'].tobytes())
        pool = {k: z[k] for k in z.files if k != 'metadata_utf8'}
    packed, roster = F.reconstruct(pool, metadata, Path(root), node, first_game=pair, games=1)
    # The gate's own record drops the harness error text; keep it beside the row (diagnostic only).
    original, errors = F.run_one_game, []
    def recorded(*a, **k):
        row, reset = original(*a, **k)
        if row.get('status') == 'HARNESS_ERROR':
            errors.append({key: row.get(key) for key in ('error', 'close_error', 'request_steps', 'mismatch_step')})
        return row, reset
    F.run_one_game = recorded
    path = Path(out) / f'pair-{pair}.jsonl'
    res = PG._worker_run_slice(dict(worker_id=pair, pool_path=pool_path, showdown=root, node=node, format_id=FORMAT,
                                    lo_offset=pair, hi_offset=pair + 1, first_game=0, turn_cap=200, request_cap=1000,
                                    full_state=True, packed_slice=packed, jsonl_path=str(path)))
    F.run_one_game = original
    if errors:
        (Path(out) / f'pair-{pair}.errors.json').write_text(json.dumps(errors, indent=1, default=str))
        print(json.dumps(dict(pair=pair, harness_errors=errors), default=str)[:4000], flush=True)
    return pair, dict(res.get('status_counts') or {}), roster.get('original_seed_range')


def main():
    root, node, out, first, count, workers = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), \
        int(sys.argv[5]), int(sys.argv[6])
    out.mkdir(parents=True, exist_ok=True)
    pairs = [p for p in range(first, first + 10 * count + 10) if p % 10 == 3][:count]
    pool_path = out / 'pool.npz'
    teams = 2 * (max(pairs) + 1)
    if not pool_path.exists():
        subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.team_pool', '--showdown-root', root,
                        '--source-commit-label', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '--node', node,
                        '--teams', str(teams), '--seed-start', str(BAND_LO), '--out', str(pool_path)], check=True)
    pool_sha = hashlib.sha256(pool_path.read_bytes()).hexdigest()
    with Pool(workers) as p:
        results = p.map(_one, [(q, str(pool_path), root, node, str(out)) for q in pairs], chunksize=1)
    rows = []
    for q in pairs:
        rows += (out / f'pair-{q}.jsonl').read_text().splitlines()
    (out / 'gate_rows.jsonl').write_text('\n'.join(rows) + '\n')
    rows_sha = hashlib.sha256((out / 'gate_rows.jsonl').read_bytes()).hexdigest()
    receipt = dict(schema='pokezero.a2.bridge_sample.v1', pairs=pairs, pool_teams=teams, band_lo=BAND_LO,
                   pool_sha256=pool_sha, rows_sha256=rows_sha, format_id=FORMAT,
                   per_pair={str(q): dict(status=s, seed_range=r) for q, s, r in results})
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=1, sort_keys=True) + '\n')
    print(json.dumps(dict(pairs=len(pairs), rows_sha256=rows_sha, pool_sha256=pool_sha,
                          statuses=sorted({k for _, s, _ in results for k in s}))))
    harness = sorted(q for q, st, _ in results if st.get('HARNESS_ERROR'))
    if harness:
        # A gate row that is a harness error is not a bound game: the sample fails.
        print(json.dumps(dict(refused='HARNESS_ERROR gate rows', pairs=harness)), file=sys.stderr, flush=True)
        sys.exit(7)


if __name__ == '__main__':
    main()
