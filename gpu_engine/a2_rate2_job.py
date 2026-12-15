"""DEVELOPMENT GPU job (one GPU): the runner's rate with per-process thread caps, and where each step's time goes.

usage: python -m gpu_engine.a2_rate2_job ROOT NODE HARD_END_SECONDS [CONC:CORES:SECONDS,...]

Default configurations: 1:8:240 (one process alone: the solo split), 4:8:540, 4:16:540. Every runner process gets
the thread caps (OMP/OPENBLAS/MKL/NUMEXPR/TF at 1 thread; XLA_FLAGS unchanged, since they key the compilation
cache) and a CPU affinity of CORES cores. Each configuration runs for a fixed window; processes still running at its end are stopped, and throughput
counts the request steps each process timed after its own first step (warm compile and pair setup excluded from the
steady rate, included in the per-pair overhead reported apart). Every step's timing record carries the observer's
phase timers (the runner records them), so the split per step is: advance (D: readers, routes, the compiled tick, frame
checks, digests), the observer phases (gate observer compare, W feed and encode, P, boundary build, hooks), and the
remainder of the interval (the gate driver and the simulator). Every stage is timed out, the timeout caught and
recorded; nothing is fatal except the end of the job. Telemetry as it runs: gpu.jsonl and cpu.jsonl (every 15 s).
Development switches (CPU test only): A2_RATE2_EXECUTION=eager, A2_RATE2_PAIRS=N.
"""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

SRC = Path(__file__).resolve().parents[1]
CAPS = {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
        'TF_NUM_INTRAOP_THREADS': '1', 'TF_NUM_INTEROP_THREADS': '1'}
XLA_CAPS = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
MEAN_STEPS_PER_PAIR = 96.5     # attempt 7's 21 complete bridge pairs (2,027 request steps); labelled where used


def cgroup_cpu():
    try:
        stat = dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
        return {k: int(v) for k, v in stat.items() if k in ('usage_usec', 'nr_periods', 'nr_throttled', 'throttled_usec')}
    except (OSError, ValueError):
        return {}


def sampler(out, stop):
    with open(out / 'gpu.jsonl', 'a') as g, open(out / 'cpu.jsonl', 'a') as c:
        while not stop.is_set():
            try:
                r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
                smi = r.stdout.strip()
            except (OSError, subprocess.TimeoutExpired) as error:
                smi = f'unavailable: {type(error).__name__}'
            now = round(time.time(), 1)
            g.write(json.dumps(dict(t=now, smi=smi)) + '\n'); g.flush()
            c.write(json.dumps(dict(t=now, **cgroup_cpu())) + '\n'); c.flush()
            stop.wait(15)


def summarize_process(timing, window):
    """One process's steady rate and per-step split inside the window (t0, t1), after its own first step."""
    steps = [t for t in timing if 'advance_s' in t and window[0] <= t['t'] <= window[1]]
    pairs_done = [t for t in timing if t.get('pair_done') and window[0] <= t['t'] <= window[1]]
    first_by_pair, steady = {}, []
    for t in steps:
        if t['case'] not in first_by_pair:
            first_by_pair[t['case']] = t
        else:
            steady.append(t)
    rate = None
    if len(steady) >= 2:
        span = steady[-1]['t'] - steady[0]['t']
        rate = (len(steady) - 1) / span if span > 0 else None
    split = {}
    if steady:
        split['advance_s'] = statistics.mean(t['advance_s'] for t in steady)
        outside = [t['started_after_last_s'] for t in steady if t.get('started_after_last_s') is not None]
        split['outside_s'] = statistics.mean(outside) if outside else None
        phases = {}
        for t in steady:
            for name, (seconds, _calls) in (t.get('phases') or {}).items():
                phases.setdefault(name, []).append(seconds)
        split['phases_s'] = {name: round(sum(v) / len(steady), 4) for name, v in sorted(phases.items())}
        if split['outside_s'] is not None:
            # Top-level observer phases only: on_step contains decide (and decide contains _p_step and _boundary).
            top = sum(split['phases_s'].get(n, 0) for n in ('on_initial', 'on_step', 'on_compared', 'push_channels',
                                                             '_absorb', 'check_transcript', 'terminal_boundary'))
            split['gate_driver_and_simulator_s'] = round(max(0.0, split['outside_s'] - top), 4)
        split = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in split.items()}
    first = [t['advance_s'] for t in first_by_pair.values()]
    return dict(steps_in_window=len(steps), steady_steps=len(steady), steady_steps_per_s=None if rate is None
                else round(rate, 4), pairs_done=len(pairs_done), pair_steps=sum(t.get('request_steps') or 0
                                                                                for t in pairs_done),
                harness_errors=sum(1 for t in pairs_done if t.get('status') == 'HARNESS_ERROR'),
                first_step_advance_s=[round(x, 1) for x in first], split=split,
                peak_rss_gib=max([t.get('peak_rss_gib') or 0 for t in timing] or [0]),
                compile=[t.get('compile_seconds') for t in timing if 'compile_seconds' in t])


def gpu_window(out, window):
    rows = []
    try:
        for line in (out / 'gpu.jsonl').read_text().splitlines():
            g = json.loads(line)
            if window[0] <= g['t'] <= window[1] and g['smi'] and not g['smi'].startswith('unavailable'):
                used, total, util = (float(x) for x in g['smi'].split(','))
                rows.append((used, total, util))
    except (OSError, ValueError):
        return None
    if not rows:
        return None
    return dict(samples=len(rows), util_mean=round(statistics.mean(r[2] for r in rows), 1),
                util_max=max(r[2] for r in rows), mem_mib_mean=round(statistics.mean(r[0] for r in rows)),
                mem_mib_max=max(r[0] for r in rows), mem_mib_total=rows[0][1])


def main():
    from gpu_engine import a2_scripts_shim as _shim
    _shim.take_staged(sys.argv)          # --staged-scripts=PATH (untracked launcher config) or A2_STAGED_SCRIPTS
    root, node, hard_end = sys.argv[1], sys.argv[2], int(sys.argv[3])
    spec = sys.argv[4] if len(sys.argv) > 4 else '1:8:240,4:8:540,4:16:540'
    configs = [tuple(int(v) for v in x.split(':')) for x in spec.split(',')]
    execution = os.environ.get('A2_RATE2_EXECUTION', 'compiled')
    n_pairs = int(os.environ.get('A2_RATE2_PAIRS', '48'))
    t0 = time.monotonic()
    left = lambda: int(t0 + hard_end - time.monotonic())
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = str(Path(root).resolve())
    # The dex loaders and generator builds call `node` from PATH: the registered binary goes first.
    os.environ['PATH'] = str(Path(node).parent) + os.pathsep + os.environ.get('PATH', '')
    from gpu_engine import a2_concurrency_job as J, a2_rate_job as base, a2_scripts_shim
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

    def stage(name, fn):
        try:
            return fn()
        except Exception as error:      # noqa: BLE001 - recorded; the job ends cleanly
            J.FAILURES.append(dict(stage=name, error=f'{type(error).__name__}: {error}'[:1500]))
            return None

    staged = os.environ.get('A2_STAGED_SCRIPTS')
    J.record('bridge_modules.json', stage('scripts', lambda: a2_scripts_shim.prepare(
        SRC, staged if not (SRC / 'scripts' / 'battle_bridge.mjs').exists() else None)))
    cores = sorted(os.sched_getaffinity(0))
    J.record('environment.json', dict(host_cores=os.cpu_count(), affinity=len(cores), configs=configs,
                                      execution=execution, caps=CAPS, xla_flags=os.environ.get('XLA_FLAGS'), development=True,
                                      qualifying=False, cgroup_cpu_max=stage('cpu.max', lambda: Path(
                                          '/sys/fs/cgroup/cpu.max').read_text().strip())))
    pre = stage('preflight', lambda: base.preflight(root, node))
    if pre is None or not pre[1]:
        J.FAILURES.append(dict(stage='preflight', record=None if pre is None else pre[0]))
        return done()
    J.record('preflight.json', pre[0])
    built = stage('inputs', lambda: base.build_inputs(root, node))
    if built is None or built[3]['code'] != 0:
        J.FAILURES.append(dict(stage='inputs', err=None if built is None else J.clean_err(built[3]['err'], 1500)))
        return done()
    vocab, vsha = built[0], built[1]
    sample = out / 'sample'
    gate = base.run([sys.executable, '-B', '-m', 'gpu_engine.a2_bridge_sample', root, node, str(sample), '3',
                     str(n_pairs), '14'], timeout=max(60, min(1500, left() - 300)), cwd=SRC)
    J.record('stage_gate.json', dict(code=gate['code'], out=gate['out'][-1500:], err=J.clean_err(gate['err'], 1500)))
    if gate['code'] != 0:
        J.FAILURES.append(dict(stage='gate_rows', code=gate['code'], err=gate['err'][-300:]))
        return done()
    recipe = base.recipe(out / 'recipe_bridge.json', vocab, vsha, 3, set_source_root=str(root))
    rows = sample / 'gate_rows.jsonl'
    chosen = json.loads((sample / 'receipt.json').read_text())['pairs']
    # XLA_FLAGS are part of the persistent compilation cache key: changing them makes every process compile cold. The
    # caps are the library thread counts plus the CPU affinity (XLA sizes its host pools to the schedulable CPUs).
    env = dict(os.environ, **CAPS)

    # The warm-cache probe: one capped process, one request step. Its compile must HIT the persistent cache (hits > 0,
    # misses == 0); otherwise the job stops here, so a cold compile can never pass as a measurement window.
    probe_dir = out / 'probe'
    probe_args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *base.consumed_args(), '--pool',
                  str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(recipe),
                  '--execution', execution, '--bridge-rows', str(rows), '--pairs', str(chosen[0]), '--max-steps', '1',
                  '--out', str(probe_dir), '--trial']
    probe = base.run(probe_args, timeout=max(60, min(600, left() - 300)), cwd=SRC, env=env)
    compiles = [t for t in base.timings(probe_dir) if t.get('case') == 'compile']
    cache = compiles[0].get('persistent_cache') if compiles else None
    warm = execution != 'compiled' or bool(cache and cache.get('hits', 0) > 0 and cache.get('misses', 0) == 0)
    J.record('cache_probe.json', dict(code=probe['code'], cache=cache, warm=warm,
                                      compile=compiles[0].get('compile_seconds') if compiles else None,
                                      wall_s=compiles[0].get('wall_s') if compiles else None,
                                      err=None if warm else J.clean_err(probe['err'], 1500)))
    if not warm:
        J.FAILURES.append(dict(stage='cache_probe', note='the warm compile did not hit the persistent cache', cache=cache))
        return done()

    for conc, ncores, seconds in configs:
        name = f'c{conc}_cpu{ncores}'
        if left() < seconds + 120:
            J.FAILURES.append(dict(stage=name, note=f'skipped: {left()} s left before the hard end'))
            continue
        cpus = cores[:ncores]
        shares = [chosen[i::conc] for i in range(conc)]
        before, started_wall, started = cgroup_cpu(), time.time(), time.monotonic()
        procs = []
        for k, share in enumerate(shares):
            if not share:
                continue
            folder = out / f'{name}_{k}'
            args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *base.consumed_args(), '--pool',
                    str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(recipe),
                    '--execution', execution, '--bridge-rows', str(rows), '--pairs', ','.join(str(p) for p in share),
                    '--out', str(folder), '--trial', '--budget-seconds', str(max(30, seconds - 30))]
            proc = stage(f'{name}_{k}_start', lambda: subprocess.Popen(
                args, cwd=SRC, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                preexec_fn=lambda: os.sched_setaffinity(0, cpus)))
            if proc is not None:
                procs.append((k, folder, proc))
        deadline = started + seconds
        while time.monotonic() < deadline and any(p.poll() is None for _, _, p in procs):
            time.sleep(5)
        stopped = [k for k, _, p in procs if p.poll() is None]
        for _, _, p in procs:
            if p.poll() is None:
                p.terminate()
        wall = time.monotonic() - started
        window = (started_wall, started_wall + wall)
        after = cgroup_cpu()
        res = {}
        for k, folder, p in procs:
            try:
                _, se = p.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                _, se = p.communicate()
            summary = stage(f'{name}_{k}_summary', lambda: summarize_process(base.timings(folder), window)) or {}
            summary.update(code=p.returncode, stopped_at_window=k in stopped,
                           err=None if (p.returncode in (0, 5, 6) or k in stopped) else J.clean_err(se, 1500))
            res[k] = summary
            if summary.get('harness_errors') or (p.returncode not in (0, 5, 6) and k not in stopped):
                J.FAILURES.append(dict(stage=f'{name}_{k}', code=p.returncode, harness=summary.get('harness_errors')))
        rates = [r['steady_steps_per_s'] for r in res.values() if r.get('steady_steps_per_s')]
        total = sum(rates)
        used = (after.get('usage_usec', 0) - before.get('usage_usec', 0)) / 1e6
        record = dict(config=name, concurrency=conc, cores=ncores, window_s=round(wall, 1), processes=res,
                      steady_steps_per_s_total=round(total, 4),
                      pairs_per_gpu_hour_at_mean_pair=round(total * 3600 / MEAN_STEPS_PER_PAIR, 1),
                      mean_pair_steps_assumed=MEAN_STEPS_PER_PAIR,
                      cpu_cores_used_mean=round(used / wall, 2), cpu_seconds=round(used, 1),
                      throttled_s=round((after.get('throttled_usec', 0) - before.get('throttled_usec', 0)) / 1e6, 1),
                      gpu=gpu_window(out, window))
        J.record(f'config_{name}.json', record)
    return done()


if __name__ == '__main__':
    main()
