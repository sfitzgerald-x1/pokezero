"""DEVELOPMENT GPU job: the compiled-vs-eager cross-check of the A2 runner on a few bridge pairs (one GPU).

usage: python -m gpu_engine.a2_crosscheck_job ROOT NODE PAIRS STEPS HARD_END_SECONDS

For each of the first PAIRS registered bridge pairs (p % 10 == 3, from 3), the runner replays the pair twice on the
same inputs, compiled (RefillCollector.compile, warm from the shared compile cache) and eager, each stopped after STEPS
request steps, and the per-row digests (step, seat, engine_state_sha256, d_row_sha256) are compared. Every stage is
recorded as it happens (RECORD lines; files under $V2_OUT/attempt-<UTC>/). Exits non-zero on any difference, any
harness error, a refused start-up check or a missing row.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parents[1]


def main():
    from gpu_engine import a2_scripts_shim as _shim
    _shim.take_staged(sys.argv)          # --staged-scripts=PATH (untracked launcher config) or A2_STAGED_SCRIPTS
    root, node, pairs, steps, hard_end = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    t0 = time.monotonic()
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = str(Path(root).resolve())
    from gpu_engine import a2_concurrency_job as J, a2_rate_job as base, a2_scripts_shim
    out = J.out_dir()
    base.out_dir = J.out_dir
    staged = os.environ.get('A2_STAGED_SCRIPTS')
    J.record('bridge_modules.json', a2_scripts_shim.prepare(
        SRC, staged if not (SRC / 'scripts' / 'battle_bridge.mjs').exists() else None))
    reuse = os.environ.get('A2_XCHECK_REUSE')          # development smoke: compare a prior attempt's replays again
    compiled_as = os.environ.get('A2_XCHECK_COMPILED_AS', 'compiled')   # 'eager' only on a CPU smoke
    plant = os.environ.get('A2_XCHECK_PLANT')          # development smoke: 'digest' or 'missing'
    J.record('mode.json', dict(reuse=reuse, compiled_as=compiled_as, plant=plant,
                               development=bool(reuse or plant or compiled_as != 'compiled')))
    if reuse:
        return compare_all(J, Path(reuse), json.loads((Path(reuse) / 'sample' / 'receipt.json').read_text())['pairs'],
                           steps, compiled_as, plant, lambda execution, pair: read_rows(Path(reuse) / f'{execution}_{pair}'))
    pre, passed = base.preflight(root, node)
    J.record('preflight.json', pre)
    if not passed:
        J.FAILURES.append(dict(stage='preflight'))
        return finish()
    vocab, sha, pool, built = base.build_inputs(root, node)
    if built['code'] != 0:
        J.FAILURES.append(dict(stage='inputs', err=J.clean_err(built['err'], 2000)))
        return finish()
    sample = out / 'sample'
    gate = base.run([sys.executable, '-B', '-m', 'gpu_engine.a2_bridge_sample', root, node, str(sample), '3', str(pairs),
                     str(min(8, pairs))], timeout=1800, cwd=SRC)
    J.record('stage_gate.json', dict(code=gate['code'], out=gate['out'][-1500:], err=J.clean_err(gate['err'], 2000)))
    if gate['code'] != 0:
        J.FAILURES.append(dict(stage='gate_rows', code=gate['code']))
        return finish()
    recipe = base.recipe(out / 'recipe_bridge.json', vocab, sha, 3, set_source_root=str(root))
    rows = sample / 'gate_rows.jsonl'
    chosen = json.loads((sample / 'receipt.json').read_text())['pairs']

    used = set()

    def replay(execution, pair):
        name = f'{execution}_{pair}'
        if name in used:
            name = f'{execution}_b_{pair}'
        used.add(name)
        folder = out / name
        # A step-limited replay is incomplete by design (non-zero exit); only its rows and its error text count here.
        started = time.monotonic()
        p = subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', '--pool',
                            str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(recipe),
                            '--execution', execution, '--bridge-rows', str(rows), '--pairs', str(pair), '--max-steps',
                            str(steps), '--out', str(folder), '--trial', *base.consumed_args()], capture_output=True,
                           text=True, timeout=max(120, int(t0 + hard_end - 300 - time.monotonic())), cwd=SRC)
        r = dict(code=p.returncode, seconds=round(time.monotonic() - started, 1), out=p.stdout[-3000:],
                 err=J.clean_err(p.stderr, 3000))
        digests, summary = read_rows(folder)
        return digests, summary, r

    compare_all(J, out, chosen, steps, compiled_as, plant, None, replay)


def read_rows(folder, r=None):
    """The per-row digests of one replay folder (non-terminal rows) and the runner's pair summary line."""
    path = folder / 'rows.jsonl'
    got = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    # (step, seat, engine-state digest = the input carry at the boundary, D-row digest, successor carry digests by
    # field when recorded, else None)
    digests = [(x.get('step'), x.get('seat'), x.get('engine_state_sha256'), x.get('d_row_sha256'),
                None if x.get('successor_carry_sha256') is None
                else json.dumps(x['successor_carry_sha256'], sort_keys=True))
               for x in got if x.get('class') != 'TERMINAL_BOUNDARY' and x.get('step') is not None]
    pairs = folder / 'pairs.jsonl'
    summary = json.loads(pairs.read_text().splitlines()[0]) if pairs.exists() and pairs.read_text().strip() else None
    return digests, summary


def compare(compiled, eager, summaries, plant=None):
    """One pair's verdict. plant (development smoke only) alters the compiled leg first: 'digest' flips the last
    row's D digest, 'missing' drops the last row; either must fail."""
    compiled = list(compiled)
    if plant == 'digest' and compiled:
        last = list(compiled[-1])
        last[3] = 'planted-' + str(last[3])
        compiled[-1] = tuple(last)
    elif plant == 'missing' and compiled:
        compiled = compiled[:-1]
    harness = [s for s in summaries if s is None or s.get('harness_error') or s.get('status') == 'HARNESS_ERROR']
    same = bool(compiled) and compiled == eager
    first = next((dict(compiled=a, eager=b) for a, b in zip(compiled, eager) if a != b), None)
    ok = same and not harness and len(compiled) == len(eager)
    return ok, dict(identical=same, rows=dict(compiled=len(compiled), eager=len(eager)),
                    rows_compared=min(len(compiled), len(eager)), first_difference=first,
                    harness_errors=[s and s.get('harness_error') for s in harness], planted=plant)


def compare_all(J, out, chosen, steps, compiled_as, plant, reader, replay=None):
    results = {}
    for pair in chosen:
        if replay is not None:
            (compiled, cs, cr), (eager, es, er) = replay(compiled_as, pair), replay('eager', pair)
            # with compiled_as == 'eager' (CPU smoke) both legs share one folder name; keep them apart
        else:
            (compiled, cs), (eager, es) = reader(compiled_as, pair), reader('eager_b' if compiled_as == 'eager'
                                                                             else 'eager', pair)
            cr = er = dict(seconds=None, err='')
        ok, row = compare(compiled, eager, (cs, es), plant)
        row.update(compiled_seconds=cr['seconds'], eager_seconds=er['seconds'])
        results[str(pair)] = row
        J.record(f'crosscheck_{pair}.json', row)
        if row['harness_errors']:
            J.record(f'errors_{pair}.json', dict(compiled=cr['err'], eager=er['err']))
        if not ok:
            J.FAILURES.append(dict(stage=f'crosscheck_{pair}', identical=row['identical'],
                                   harness=bool(row['harness_errors'])))
    J.record('crosscheck.json', dict(schema='pokezero.a2.compiled_eager_crosscheck.v1', pairs=chosen, steps=steps,
                                     compiled_as=compiled_as, planted=plant, results=results,
                                     verdict='PASS' if not J.FAILURES else 'FAIL',
                                     development=bool(plant or compiled_as != 'compiled')))
    finish()


def finish():
    from gpu_engine import a2_concurrency_job as J
    J.record('result.json', dict(failures=J.FAILURES, complete=not J.FAILURES,
                                 finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    sys.exit(6 if J.FAILURES else 0)


if __name__ == '__main__':
    main()
