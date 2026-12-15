"""DEVELOPMENT GPU job (one GPU): the compiled-vs-eager cross-check, then the runner's rate under per-process thread
caps at several CPU counts and concurrencies.

usage: python -m gpu_engine.a2_verify_job ROOT NODE HARD_END_SECONDS CONFIG_SECONDS [CONC:CORES,...]

Order:
  0. staged gate-bridge scripts restored and checked; preflight; inputs; the gate binds 48 bridge pairs (a harness
     error in any gate row fails the job).
  1. cross-check: pairs 3, 13, 23, first 8 request steps, compiled (warm from the shared cache) and eager, all six legs
     at once; per-row (step, seat, engine-state digest, D-row digest) must be identical; then the planted self-test on
     the same rows (a changed digest and a missing row) must FAIL.
  2-4. configurations, each CONFIG_SECONDS of wall (warm compile included), the 45 other pairs shared out:
       (2) thread caps, concurrency 8 on 8 cores; (3) thread caps, concurrency 8 on 16 cores;
       (4) thread caps, concurrency 16 on 16 cores.
Telemetry is written as it runs ($V2_OUT/attempt-*/): gpu.jsonl (nvidia-smi every 15 s), cpu.jsonl (the pod cgroup's
cpu.stat every 15 s), per-config records with request steps, pairs, per-process peak RSS and the cgroup CPU used.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

SRC = Path(__file__).resolve().parents[1]
CAPS = {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
        'TF_NUM_INTRAOP_THREADS': '1', 'TF_NUM_INTEROP_THREADS': '1'}
XLA_CAPS = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'


def cgroup_cpu():
    try:
        stat = dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
        return {k: int(v) for k, v in stat.items() if k in ('usage_usec', 'nr_periods', 'nr_throttled', 'throttled_usec')}
    except OSError:
        return {}


def sampler(out, stop):
    with open(out / 'gpu.jsonl', 'a') as g, open(out / 'cpu.jsonl', 'a') as c:
        while not stop.is_set():
            r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
            now = round(time.time(), 1)
            g.write(json.dumps(dict(t=now, smi=r.stdout.strip())) + '\n'); g.flush()
            c.write(json.dumps(dict(t=now, **cgroup_cpu())) + '\n'); c.flush()
            stop.wait(15)


def main():
    from gpu_engine import a2_scripts_shim as _shim
    _shim.take_staged(sys.argv)          # --staged-scripts=PATH (untracked launcher config) or A2_STAGED_SCRIPTS
    root, node, hard_end, config_s = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    n_cfg = len((sys.argv[5] if len(sys.argv) > 5 else '8:8,8:16,16:16').split(','))
    t0 = time.monotonic()
    left = lambda: int(t0 + hard_end - time.monotonic())
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = str(Path(root).resolve())
    from gpu_engine import a2_concurrency_job as J, a2_rate_job as base, a2_scripts_shim
    from gpu_engine.a2_crosscheck_job import compare, read_rows
    out = J.out_dir()
    base.out_dir = J.out_dir
    stop = threading.Event()
    threading.Thread(target=sampler, args=(out, stop), daemon=True).start()

    def done():
        stop.set()
        J.record('result.json', dict(failures=J.FAILURES, complete=not J.FAILURES,
                                     finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        for name in ('pool.npz', 'vocab.json'):
            (out / name).unlink(missing_ok=True)
        sys.exit(6 if J.FAILURES else 0)

    staged = os.environ.get('A2_STAGED_SCRIPTS')
    J.record('bridge_modules.json', a2_scripts_shim.prepare(
        SRC, staged if not (SRC / 'scripts' / 'battle_bridge.mjs').exists() else None))
    cores = sorted(os.sched_getaffinity(0))
    J.record('environment.json', dict(host_cores=os.cpu_count(), affinity=len(cores), cgroup_cpu_max=Path(
        '/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None,
        caps=CAPS, xla_caps=XLA_CAPS, development=True, qualifying=False))
    pre, passed = base.preflight(root, node)
    J.record('preflight.json', pre)
    if not passed:
        J.FAILURES.append(dict(stage='preflight'))
        return done()
    vocab, sha, pool, built = base.build_inputs(root, node)
    if built['code'] != 0:
        J.FAILURES.append(dict(stage='inputs', err=J.clean_err(built['err'], 1500)))
        return done()
    sample = out / 'sample'
    gate = base.run([sys.executable, '-B', '-m', 'gpu_engine.a2_bridge_sample', root, node, str(sample), '3', '48', '14'],
                    timeout=max(60, left()), cwd=SRC)
    J.record('stage_gate.json', dict(code=gate['code'], out=gate['out'][-1500:], err=J.clean_err(gate['err'], 1500)))
    if gate['code'] != 0:
        J.FAILURES.append(dict(stage='gate_rows', code=gate['code']))
        return done()
    recipe = base.recipe(out / 'recipe_bridge.json', vocab, sha, 3, set_source_root=str(root))
    rows = sample / 'gate_rows.jsonl'
    chosen = json.loads((sample / 'receipt.json').read_text())['pairs']

    def env_for(caps):
        e = dict(os.environ)
        if caps:
            e.update(CAPS)
            e['XLA_FLAGS'] = (e.get('XLA_FLAGS', '') + ' ' + XLA_CAPS).strip()
        return e

    def start(folder, pairs, execution, *, caps, cpus=None, max_steps=None, budget=None):
        args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *base.consumed_args(), '--pool',
                str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(recipe),
                '--execution', execution, '--bridge-rows', str(rows), '--pairs', ','.join(str(p) for p in pairs),
                '--out', str(folder), '--trial']
        if max_steps:
            args += ['--max-steps', str(max_steps)]
        if budget:
            args += ['--budget-seconds', str(budget)]
        pre_exec = (lambda: os.sched_setaffinity(0, cpus)) if cpus else None
        return subprocess.Popen(args, cwd=SRC, env=env_for(caps), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, preexec_fn=pre_exec)

    # 1. cross-check: six legs at once.
    xpairs = [p for p in chosen if p in (3, 13, 23)]
    errs = {}
    for ex in ('compiled', 'eager'):     # two waves of three, so the host memory holds
        legs = {(ex, p): start(out / f'x_{ex}_{p}', [p], ex, caps=False, max_steps=8) for p in xpairs}
        for key, proc in legs.items():
            try:
                _, se = proc.communicate(timeout=max(60, min(left() - n_cfg * config_s, 1500)))
            except subprocess.TimeoutExpired:
                proc.kill(); _, se = proc.communicate()
            errs[key] = J.clean_err(se, 2000)
    results, planted = {}, {}
    for p in xpairs:
        (c, cs), (e, es) = read_rows(out / f'x_compiled_{p}'), read_rows(out / f'x_eager_{p}')
        ok, row = compare(c, e, (cs, es))
        row['errors'] = None if ok else dict(compiled=errs[('compiled', p)], eager=errs[('eager', p)])
        results[str(p)] = row
        if not ok:
            J.FAILURES.append(dict(stage=f'crosscheck_{p}'))
        if p == xpairs[0]:
            planted = {k: compare(c, e, (cs, es), k)[0] for k in ('digest', 'missing')}
    self_test = dict(planted_digest_failed=planted.get('digest') is False,
                     planted_missing_failed=planted.get('missing') is False)
    if not all(self_test.values()):
        J.FAILURES.append(dict(stage='crosscheck_self_test', planted=planted))
    J.record('crosscheck.json', dict(schema='pokezero.a2.compiled_eager_crosscheck.v1', pairs=xpairs, steps=8,
                                     results=results, self_test=self_test,
                                     verdict='PASS' if not J.FAILURES else 'FAIL', development=True))

    # 1b. where a compiled step's time goes: ONE warm compiled process with thread caps, alone on the GPU, one pair,
    # at most 40 request steps, under cProfile (the D tick's device time shows as the dispatch/wait it costs the host).
    if left() > n_cfg * config_s + 400:
        from gpu_engine.a2_profile_job import summarize
        prof, folder = out / 'prof.out', out / 'profiled'
        e = env_for(True)
        t1 = time.monotonic()
        p = subprocess.run([sys.executable, '-B', '-m', 'cProfile', '-o', str(prof), '-m',
                            'gpu_engine.observation_parity_gate', *base.consumed_args(), '--pool', str(sample / 'pool.npz'),
                            '--showdown-root', root, '--node', node, '--recipe', str(recipe), '--execution', 'compiled',
                            '--bridge-rows', str(rows), '--pairs', str(chosen[3]), '--max-steps', '40', '--out',
                            str(folder), '--trial'], cwd=SRC, env=e, capture_output=True, text=True,
                           timeout=max(60, min(600, left() - n_cfg * config_s - 120)))
        timing = base.timings(folder)
        steps = [t for t in timing if 'advance_s' in t]
        J.record('profile.json', dict(exit=p.returncode, wall_s=round(time.monotonic() - t1, 1), steps=len(steps),
                                      advance_s=[t['advance_s'] for t in steps][:60],
                                      step_t=[t['t'] for t in steps][:60],
                                      compile=[t.get('compile_seconds') for t in timing if 'compile_seconds' in t]))
        if prof.exists():
            text = summarize(prof)
            (out / 'profile.txt').write_text(text)
            print('PROFILE_BEGIN', flush=True)
            print(text[:20000], flush=True)
            print('PROFILE_END', flush=True)

    # 2-4. configurations.
    rest = [p for p in chosen if p not in (3, 13, 23)]
    spec = sys.argv[5] if len(sys.argv) > 5 else '8:8,8:16,16:16'   # CONCURRENCY:CORES, comma-separated
    configs = [(f'c{c}_cpu{n}', int(c), cores[:int(n)]) for c, n in (x.split(':') for x in spec.split(','))]
    for name, conc, cpus in configs:
        if left() < config_s + 120:
            J.FAILURES.append(dict(stage=name, note='skipped: not enough time before the hard end'))
            continue
        shares = [rest[i::conc] for i in range(conc)]
        before, started = cgroup_cpu(), time.monotonic()
        procs = [(k, out / f'{name}_{k}', start(out / f'{name}_{k}', share, 'compiled', caps=True, cpus=cpus,
                                                budget=config_s - 30)) for k, share in enumerate(shares) if share]
        # The window is fixed: at CONFIG_SECONDS every process still running is stopped (the runner's own budget acts
        # only between pairs); throughput counts the request steps timed inside the window after each warm compile.
        deadline = started + config_s
        while time.monotonic() < deadline and any(proc.poll() is None for _, _, proc in procs):
            time.sleep(5)
        stopped = [k for k, _, proc in procs if proc.poll() is None]
        for _, _, proc in procs:
            if proc.poll() is None:
                proc.terminate()
        res = {}
        for k, folder, proc in procs:
            try:
                _, se = proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill(); _, se = proc.communicate()
            timing = base.timings(folder)
            steps = [t for t in timing if 'advance_s' in t]
            pairs_done = [t for t in timing if t.get('pair_done')]
            harness = [t for t in pairs_done if t.get('status') == 'HARNESS_ERROR']
            res[k] = dict(code=proc.returncode, steps=len(steps), pairs_done=len(pairs_done),
                          pair_steps=sum(t.get('request_steps') or 0 for t in pairs_done), harness_errors=len(harness),
                          peak_rss_gib=max([t.get('peak_rss_gib') or 0 for t in timing] or [0]),
                          compile=[t.get('compile_seconds') for t in timing if 'compile_seconds' in t],
                          first_step_t=steps[0]['t'] if steps else None, last_step_t=steps[-1]['t'] if steps else None,
                          stopped_at_window=k in stopped,
                          err=None if (proc.returncode in (0, 5, 6) or k in stopped) else J.clean_err(se, 1500))
            if harness or (proc.returncode not in (0, 5, 6) and k not in stopped):
                J.FAILURES.append(dict(stage=f'{name}_{k}', code=proc.returncode, harness=len(harness)))
        wall = time.monotonic() - started
        after = cgroup_cpu()
        used = (after.get('usage_usec', 0) - before.get('usage_usec', 0)) / 1e6
        J.record(f'config_{name}.json', dict(
            config=name, concurrency=conc, cores=len(cpus), wall_s=round(wall, 1), processes=res,
            steps=sum(r['steps'] for r in res.values()), pairs_done=sum(r['pairs_done'] for r in res.values()),
            pair_steps=sum(r['pair_steps'] for r in res.values()),
            window_start_t=round(time.time() - wall, 1), cpu_seconds=round(used, 1), cpu_cores_mean=round(used / wall, 2),
            throttled_s=round((after.get('throttled_usec', 0) - before.get('throttled_usec', 0)) / 1e6, 1)))
    return done()


if __name__ == '__main__':
    main()
