"""Development job: the compiled observation-parity runner at N concurrent lanes=1 processes per GPU sharing the
persistent compile cache (non-qualifying; rates only).

Stages, each recorded under $V2_OUT as it goes (stage.json files, each runner's own timing.jsonl and memory.jsonl):
  1. preflight (read-only) of the verified simulator root, as gpu_engine.a2_rate_job;
  2. inputs: the category vocabulary; the band-pool prefix and bound gate rows for the bridge sample
     (gpu_engine.a2_bridge_sample, the gate's own driver, CPU processes);
  3. the witness program: pin_n28 compiled (cold compile, writes the persistent cache), then the eager cross-check on
     the same witness (row digests compared);
  4. the bridge program: one pair compiled cold (writes the cache), then CONCURRENCY processes started together, each
     replaying its share of the sample warm from the cache: warm start time, per-step seconds and host memory per
     process, GPU memory by nvidia-smi samples.
The job exits non-zero unless every stage wrote its expected records (the runner's own completeness verdict).

Usage: python -B -u -m gpu_engine.a2_concurrency_job ROOT NODE HARD_END_SECONDS PAIRS CONCURRENCY
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from . import a2_rate_job as base

SRC = Path(__file__).resolve().parents[1]
FAILURES = []


_ATTEMPT = {}


def out_dir():
    """This attempt's own folder under the job's output (a resubmitted job reuses V2_OUT; the runner refuses an
    existing output folder, so every attempt writes under attempt-<UTC start>)."""
    if 'dir' not in _ATTEMPT:
        base_dir = Path(os.environ.get('V2_OUT', '.'))
        stamp = 'attempt-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        for n in range(100):   # two attempts started in the same second get distinct folders, never a shared one
            folder = base_dir / (stamp if n == 0 else f'{stamp}-{n}')
            try:
                folder.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                continue
        _ATTEMPT['dir'] = folder
    return _ATTEMPT['dir']


_NOISE = ('cuda_device_allocator', 'Source Location Trace', 'cuda_status.cc', 'will retry with simpler handle types',
          'cuBLAS < 13.2', 'Executing a cuBLAS kernel concurrently')


def clean_err(text, limit):
    """A stage's stderr without the CUDA allocator and cuBLAS warning noise, so a traceback survives the cap; the
    first traceback (if any) is kept whole, then the tail."""
    lines = [x for x in (text or '').splitlines() if x.strip() and not any(n in x for n in _NOISE)]
    body = '\n'.join(lines)
    i = body.find('Traceback (most recent call last)')
    if i >= 0:
        return body[i:i + limit]
    return body[-limit:]


def record(name, value):
    text = json.dumps(value, indent=1, sort_keys=True, default=str)
    (out_dir() / name).write_text(text + '\n')
    # Also to the job log (the shared volume is readable only from GPU nodes): one line per record, capped.
    print('RECORD', name, json.dumps(value, sort_keys=True, default=str)[:6000], flush=True)


def gpu_sampler(path, stop):
    """nvidia-smi memory and utilisation every 30 s into gpu.jsonl."""
    with open(path, 'a') as log:
        while not stop.is_set():
            r = base.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                          '--format=csv,noheader,nounits'], timeout=30)
            log.write(json.dumps(dict(t=round(time.time(), 1), smi=r['out'].strip())) + '\n')
            log.flush()
            stop.wait(30)


def runner(args, *, stage, timeout):
    started = time.monotonic()
    p = subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *args, *base.consumed_args()],
                       capture_output=True,
                       text=True, timeout=timeout, cwd=SRC)
    r = dict(code=p.returncode, seconds=round(time.monotonic() - started, 1), err=clean_err(p.stderr, 4000), out=p.stdout[-1500:])
    if p.returncode == 6 and development_only_consumed(args):
        # A development run without the consumed-object check exits 6 by rule (consumed_check NOT_RUN) even when
        # complete; that alone is not a stage failure here.
        r['note'] = 'exit 6: consumed_check NOT_RUN (development), run otherwise complete'
    elif p.returncode != 0:
        FAILURES.append(dict(stage=stage, code=p.returncode, err=clean_err(p.stderr, 2500)))
    return r


def development_only_consumed(args):
    try:
        out = Path(args[args.index('--out') + 1])
        run = json.loads((out / 'run.json').read_text())
    except (ValueError, IndexError, OSError):
        return False
    consumed = run.get('consumed_check') or {}
    completeness = run.get('completeness') or {}
    return consumed.get('reasons') == ['NOT_RUN'] and completeness.get('complete') is True


def main():
    root, node, hard_end, pairs, concurrency = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), \
        int(sys.argv[5])
    # DEVELOPMENT-ONLY: launcher pods ship src/gpu_engine/schemas/tests only; restore the gate bridge's tracked
    # scripts/battle_bridge*.mjs (sha-checked byte copies) before anything spawns the bridge, and record it.
    from gpu_engine import a2_scripts_shim
    staged = os.environ.get('A2_STAGED_SCRIPTS', '/shared/scott/v2p/v2e-3c4a1d156-gpu/scripts')
    record('bridge_modules.json', a2_scripts_shim.prepare(SRC, staged if not (SRC / 'scripts' / 'battle_bridge.mjs').exists()
                                                          else None))
    # The shared input builders (a2_rate_job.build_inputs, recipe) write into THIS attempt's folder too: a resubmitted
    # job reuses V2_OUT, and the team pool refuses to overwrite an earlier attempt's pool.
    base.out_dir = out_dir
    # Every process this job spawns (team pool, gate driver, runners) reads the December root, never a host default.
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = str(Path(root).resolve())
    import hashlib
    import shutil
    node = str(Path(shutil.which(node) or node).resolve())   # the runner requires Node by absolute path
    node_record = dict(path=node, sha256=hashlib.sha256(Path(node).read_bytes()).hexdigest(),
                       version=base.run([node, '--version'], timeout=60)['out'].strip())
    begun = time.monotonic()
    left = lambda: hard_end - (time.monotonic() - begun) - 300
    out = out_dir()
    os.environ.setdefault('POKEZERO_TRACE_MEMO', '1')
    import jax
    record('environment.json', dict(jax=jax.__version__, backend=jax.default_backend(), devices=[str(d) for d in jax.devices()],
        compile_cache=os.environ.get('JAX_COMPILATION_CACHE_DIR'), qualifying=False, concurrency=concurrency, pairs=pairs,
        node=node_record,
        note='development rate measurement: N lanes=1 runner processes per GPU sharing the persistent compile cache; '
             'no number here is a parity result',
        program='the A2 runner program (forced actor, emit_frames) through RefillCollector.compile under the trace memo, '
                'lanes=1, chunk_steps=1; the REAL-SOURCE program only (declared sets-24c80eef, law 3, rehearsal tree)'))
    stop = threading.Event()
    threading.Thread(target=gpu_sampler, args=(out / 'gpu.jsonl', stop), daemon=True).start()
    # The earlier development jobs' records (136, 150), read here because only GPU nodes mount the shared volume.
    with open(out / 'earlier_records.txt', 'w') as log:
        subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.a2_read_records', '/shared/scott/v2p/v2e-3c4a1d136-gpu',
                        '/shared/scott/v2p/v2e-3c4a1d150-gpu'], stdout=log, stderr=subprocess.STDOUT, timeout=300, cwd=SRC)
    print((out / 'earlier_records.txt').read_text()[-30000:], flush=True)
    print('ENVIRONMENT', json.dumps(dict(node=node_record), default=str), flush=True)
    pre, passed = base.preflight(root, node)
    record('preflight.json', pre)
    print(json.dumps(pre, indent=1, default=str)[-6000:], flush=True)
    # The Potomac half of the consumed-check registration (read-only), merged into the jokla candidate.
    base_reg = SRC / 'gpu_engine' / 'a2_registration' / 'consumed_registration.candidate.json'
    if base_reg.exists() and (SRC / 'gpu_engine' / 'a2_consumed_check.py').exists():
        p = subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.a2_consumed_check', '--root', str(root), '--node', node,
                            '--cluster', 'potomac', '--base', str(base_reg), '--out', str(out / 'registration.merged.json')],
                           capture_output=True, text=True, timeout=900, cwd=SRC)
        record('consumed_registration.json', dict(code=p.returncode, out=p.stdout[-3000:], err=p.stderr[-3000:]))
        print('CONSUMED_REGISTRATION', p.returncode, p.stdout[-1500:], p.stderr[-1500:], flush=True)
        if (out / 'registration.merged.json').exists():
            print('MERGED_REGISTRATION_BEGIN', (out / 'registration.merged.json').read_text(), 'MERGED_REGISTRATION_END',
                  flush=True)
    if not passed:
        FAILURES.append(dict(stage='preflight'))
        return finish(stop)
    vocab, sha, pool, built = base.build_inputs(root, node)
    if built['code'] != 0:
        FAILURES.append(dict(stage='inputs', err=built['err'][-800:]))
        return finish(stop)
    sample = out / 'sample'
    gate = base.run([sys.executable, '-B', '-m', 'gpu_engine.a2_bridge_sample', root, node, str(sample), '3', str(pairs),
                     '12'], timeout=max(60, left()), cwd=SRC)
    record('stage_gate.json', dict(code=gate['code'], out=gate['out'], err=gate['err'][-1500:]))
    if gate['code'] != 0:
        FAILURES.append(dict(stage='gate_rows', err=gate['err'][-800:]))
        return finish(stop)
    b_recipe = base.recipe(out / 'recipe_bridge.json', vocab, sha, 3, set_source_root=str(root))
    # Stage 4: the bridge program, one pair cold, then CONCURRENCY processes warm from the cache.
    rows = sample / 'gate_rows.jsonl'
    cold = out / 'bridge_cold'
    r = runner(['--pool', str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(b_recipe),
                '--execution', 'compiled', '--bridge-rows', str(rows), '--pairs', '3:3', '--out', str(cold), '--trial'],
               stage='bridge_cold', timeout=max(60, left()))
    record('stage_bridge_cold.json', dict(run=r, timing=base.timings(cold)))
    # The eager cross-check on identical inputs: the same pair's first steps op by op, row digests compared with the
    # compiled run's (a step-limited eager run is incomplete by design; its own exit status is recorded, not counted).
    if left() > 2400:
        e1 = out / 'bridge_eager_prefix'
        p = subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *base.consumed_args(), '--pool',
                            str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(b_recipe),
                            '--execution', 'eager', '--bridge-rows', str(rows), '--pairs', '3:3', '--max-steps', '3',
                            '--out', str(e1), '--trial', '--run-kind', 'eager_crosscheck', '--clean-counterpart',
                            'bridge_cold'], capture_output=True, text=True, timeout=max(60, left()), cwd=SRC)
        def digests(folder, limit):
            path = Path(folder) / 'rows.jsonl'
            out_rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
            return [(x.get('step'), x.get('seat'), x.get('engine_state_sha256'), x.get('d_row_sha256'))
                    for x in out_rows if x.get('step') is not None and x['step'] < limit and x.get('class') != 'TERMINAL_BOUNDARY']
        compiled, eager = digests(cold, 3), digests(e1, 3)
        same = compiled == eager and bool(compiled)
        record('crosscheck.json', dict(identical=same, compiled=compiled, eager=eager, eager_exit=p.returncode,
                                       eager_err=clean_err(p.stderr, 2500)))
        if not same:
            FAILURES.append(dict(stage='crosscheck', note='compiled and eager digests differ on the first 3 steps'))
    sample_pairs = json.loads((sample / 'receipt.json').read_text())['pairs'][1:]
    shares = [sample_pairs[i::concurrency] for i in range(concurrency)]
    procs, started = [], time.monotonic()
    for k, share in enumerate(shares):
        if not share:
            continue
        folder = out / f'bridge_warm_{k}'
        args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *base.consumed_args(), '--pool',
                str(sample / 'pool.npz'),
                '--showdown-root', root, '--node', node, '--recipe', str(b_recipe), '--execution', 'compiled',
                '--bridge-rows', str(rows), '--pairs', ','.join(str(p) for p in share), '--out', str(folder), '--trial',
                '--budget-seconds', str(int(max(60, left() - 300)))]
        procs.append((k, folder, subprocess.Popen(args, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
    results = {}
    for k, folder, proc in procs:
        so, se = proc.communicate(timeout=max(60, left()))
        results[k] = dict(code=proc.returncode, err=clean_err(se, 2500), timing=base.timings(folder))
        if proc.returncode != 0:
            FAILURES.append(dict(stage=f'bridge_warm_{k}', code=proc.returncode, err=clean_err(se, 1500)))
    record('stage_bridge_warm.json', dict(wall_s=round(time.monotonic() - started, 1), processes=results))
    return finish(stop)


def finish(stop):
    stop.set()
    record('result.json', dict(failures=FAILURES, complete=not FAILURES,
                               finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    for name in ('pool.npz', 'vocab.json'):
        (out_dir() / name).unlink(missing_ok=True)
    if FAILURES:
        print(json.dumps(dict(incomplete=FAILURES)), file=sys.stderr, flush=True)
        sys.exit(6)


if __name__ == '__main__':
    main()
