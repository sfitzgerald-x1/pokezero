"""CPU job: the EAGER leg of the registered compiled-vs-eager cross-check (D only; never on a GPU node).

usage: python -m gpu_engine.a2_dcheck_eager_job ROOT NODE MANIFEST PARALLEL [EXECUTION]

MANIFEST is the frozen case list (gpu_engine/a2_registration/A2-REGISTERED-XCHECK-CASES.v1.json). Every case's
witness runs through the runner in test-scoped --d-only mode (D only; no W reader, no P owner), EAGER, every step of
every axis case, with the successor-carry digests on, PARALLEL cases at a time. Each row records, per (case, step,
seat): engine_state_sha256 (the input carry at the boundary), d_row_sha256 (that seat's full D observation outputs and
masks) and successor_carry_sha256 by field. The compiled leg (GPU) writes the same rows; a2_dcheck_compare compares
them. Every stage's timeout is caught and recorded. EXECUTION=compiled is the GPU leg (same code, same manifest).
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parents[1]
PROBES = SRC / 'gpu_engine' / 'effect_probes'


def main():
    root, node, manifest_path, parallel = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
    execution = sys.argv[5] if len(sys.argv) > 5 else 'eager'
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = str(Path(root).resolve())
    # The dex loaders call `node` from PATH: the registered binary goes first.
    os.environ['PATH'] = str(Path(node).parent) + os.pathsep + os.environ.get('PATH', '')
    from gpu_engine import a2_concurrency_job as J, a2_rate_job as base, a2_scripts_shim
    out = J.out_dir()
    base.out_dir = J.out_dir
    manifest = json.loads(manifest_path.read_text())
    J.record('manifest.json', dict(manifest, manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                                   execution=execution))
    if execution == 'eager' and os.environ.get('NVIDIA_VISIBLE_DEVICES', 'void') not in ('void', '', 'none'):
        pass   # the launcher hides GPUs on CPU pods; the eager leg runs JAX on the CPU platform either way
    try:
        J.record('bridge_modules.json', a2_scripts_shim.prepare(
            SRC, None if (SRC / 'scripts' / 'battle_bridge.mjs').exists()
            else next((x for x in (os.environ.get('A2_STAGED_SCRIPTS'), '/shared/scott/v2p/v2e-3c4a1d156-gpu/scripts',
                                   '/shared/v2p/n69-staged-scripts') if x and Path(x, 'battle_bridge.mjs').exists()),
                      '/shared/v2p/n69-staged-scripts')))
    except Exception as error:      # noqa: BLE001
        J.FAILURES.append(dict(stage='scripts', error=str(error)[:800]))
    pool = out / 'pool.npz'
    built = base.run([sys.executable, '-B', '-m', 'gpu_engine.team_pool', '--showdown-root', root,
                      '--source-commit-label', base.PIN_COMMIT, '--node', node, '--teams', '8', '--seed-start',
                      '3508020000', '--out', str(pool)], timeout=1800, cwd=SRC)
    if built['code'] != 0:
        J.FAILURES.append(dict(stage='pool', err=J.clean_err(built['err'], 1500)))
        return finish(J)
    from pokezero import set_source as SS
    v = SS.category_vocabulary(root, root)
    vocab = out / 'vocab.json'
    vocab.write_text(json.dumps(dict(tokens=list(v.tokens), oov_buckets=v.oov_buckets, aliases=dict(v.aliases))))
    vsha = hashlib.sha256(vocab.read_bytes()).hexdigest()
    recipe = out / 'recipe.json'
    recipe.write_text(json.dumps(dict(self_moves=True, set_posterior_law=3, learner='selfplay', set_source_root=root,
                                      category_vocabulary=dict(path=str(vocab), sha256=vsha))))
    env = dict(os.environ, A2_SUCCESSOR_DIGEST='1')
    queue = list(manifest['cases'])
    running, results = {}, {}

    def launch(case):
        name = case['witness']
        args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', '--pool', str(pool),
                '--showdown-root', root, '--node', node, '--recipe', str(recipe), '--execution', execution,
                '--witness', str(PROBES / f'{name}.json'), '--out', str(out / name), '--trial', '--d-only',
                *base.consumed_args()]
        return time.monotonic(), subprocess.Popen(args, cwd=SRC, env=env, stdout=subprocess.PIPE,
                                                  stderr=subprocess.PIPE, text=True)

    per_case_timeout = int(os.environ.get('A2_DCHECK_CASE_TIMEOUT', '14400'))
    while queue or running:
        while queue and len(running) < parallel:
            case = queue.pop(0)
            running[case['witness']] = (case, *launch(case))
        time.sleep(10)
        for name, (case, started, proc) in list(running.items()):
            elapsed = time.monotonic() - started
            if proc.poll() is None and elapsed < per_case_timeout:
                continue
            if proc.poll() is None:
                proc.kill()
            try:
                _, se = proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                se = ''
            rows_path = out / name / 'rows.jsonl'
            rows = [json.loads(x) for x in rows_path.read_text().splitlines()] if rows_path.exists() else []
            digests = [dict(case=r.get('case'), step=r.get('step'), seat=r.get('seat'), cls=r.get('class'),
                            engine_state_sha256=r.get('engine_state_sha256'), d_row_sha256=r.get('d_row_sha256'),
                            successor_carry_sha256=r.get('successor_carry_sha256')) for r in rows]
            steps = sorted({(d['case'], d['step']) for d in digests if d['step'] is not None and d['cls'] != 'TERMINAL_BOUNDARY'})
            expected = case['steps'] * case['axis_cases']
            results[name] = dict(family=case['family'], code=proc.returncode, seconds=round(elapsed, 1),
                                 timed_out=elapsed >= per_case_timeout, rows=len(digests), steps_seen=len(steps),
                                 steps_expected=expected, successor_recorded=all(
                                     d['successor_carry_sha256'] is not None for d in digests
                                     if d['engine_state_sha256'] is not None) and bool(digests),
                                 err=None if proc.returncode == 0 else J.clean_err(se, 1500))
            (out / name / 'digests.json').write_text(json.dumps(digests, indent=1, sort_keys=True))
            J.record(f'case_{name}.json', results[name])
            if results[name]['timed_out'] or not digests:
                J.FAILURES.append(dict(stage=name, note='timed out' if results[name]['timed_out'] else 'no rows'))
            del running[name]
    J.record('dcheck_leg.json', dict(execution=execution, mode=manifest['readings']['mode'], earns=manifest['earns'],
                                     cases=results, development=False))
    finish(J)


def finish(J):
    J.record('result.json', dict(failures=J.FAILURES, complete=not J.FAILURES,
                                 finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    sys.exit(6 if J.FAILURES else 0)


if __name__ == '__main__':
    main()
