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


def out_dir():
    return Path(os.environ.get('V2_OUT', '.'))


def record(name, value):
    (out_dir() / name).write_text(json.dumps(value, indent=1, sort_keys=True, default=str) + '\n')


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
    p = subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *args], capture_output=True,
                       text=True, timeout=timeout, cwd=SRC)
    r = dict(code=p.returncode, seconds=round(time.monotonic() - started, 1), err=p.stderr[-2000:], out=p.stdout[-1500:])
    if p.returncode != 0:
        FAILURES.append(dict(stage=stage, code=p.returncode, err=p.stderr[-800:]))
    return r


def main():
    root, node, hard_end, pairs, concurrency = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), \
        int(sys.argv[5])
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
                'lanes=1, chunk_steps=1'))
    stop = threading.Event()
    threading.Thread(target=gpu_sampler, args=(out / 'gpu.jsonl', stop), daemon=True).start()
    # The earlier development jobs' records (136, 150), read here because only GPU nodes mount the shared volume.
    with open(out / 'earlier_records.txt', 'w') as log:
        subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.a2_read_records', '/shared/scott/v2p/v2e-3c4a1d136-gpu',
                        '/shared/scott/v2p/v2e-3c4a1d150-gpu'], stdout=log, stderr=subprocess.STDOUT, timeout=300, cwd=SRC)
    print((out / 'earlier_records.txt').read_text()[-30000:], flush=True)
    pre, passed = base.preflight(root, node)
    record('preflight.json', pre)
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
    w_recipe = base.recipe(out / 'recipe_witness.json', vocab, sha, 3)
    b_recipe = base.recipe(out / 'recipe_bridge.json', vocab, sha, 3, set_source_root=str(root))
    witness = 'gpu_engine/effect_probes/pin_n28_spikes_ko_suspended_request.json'
    # Stage 3: the witness program, cold, then the eager cross-check on identical inputs.
    w1 = out / 'witness_compiled'
    r = runner(['--pool', str(pool), '--showdown-root', root, '--node', node, '--recipe', str(w_recipe), '--execution',
                'compiled', '--witness', witness, '--out', str(w1), '--trial'], stage='witness_compiled', timeout=max(60, left()))
    record('stage_witness.json', dict(run=r, timing=base.timings(w1)))
    if left() > 1500:
        e1 = out / 'witness_eager'
        r = runner(['--pool', str(pool), '--showdown-root', root, '--node', node, '--recipe', str(w_recipe), '--execution',
                    'eager', '--witness', witness, '--out', str(e1), '--trial', '--run-kind', 'eager_crosscheck',
                    '--clean-counterpart', 'witness_compiled'], stage='witness_eager', timeout=max(60, left()))
        def digests(folder):
            path = Path(folder) / 'rows.jsonl'
            rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
            return [(x.get('case'), x.get('step'), x.get('seat'), x.get('engine_state_sha256'),
                     (x.get('dev') or {}).get('tensor_sha256'), (x.get('dev') or {}).get('rows_sha256')) for x in rows]
        compiled, eager = digests(w1), digests(e1)
        same = compiled == eager and bool(compiled)
        record('crosscheck.json', dict(identical=same, compiled_rows=len(compiled), eager_rows=len(eager),
                                       differing=[(c, e) for c, e in zip(compiled, eager) if c != e][:20], run=r))
        if not same:
            FAILURES.append(dict(stage='crosscheck', note='compiled and eager row digests differ'))
    # Stage 4: the bridge program, one pair cold, then CONCURRENCY processes warm from the cache.
    rows = sample / 'gate_rows.jsonl'
    cold = out / 'bridge_cold'
    r = runner(['--pool', str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(b_recipe),
                '--execution', 'compiled', '--bridge-rows', str(rows), '--pairs', '3:3', '--out', str(cold), '--trial'],
               stage='bridge_cold', timeout=max(60, left()))
    record('stage_bridge_cold.json', dict(run=r, timing=base.timings(cold)))
    sample_pairs = json.loads((sample / 'receipt.json').read_text())['pairs'][1:]
    shares = [sample_pairs[i::concurrency] for i in range(concurrency)]
    procs, started = [], time.monotonic()
    for k, share in enumerate(shares):
        if not share:
            continue
        folder = out / f'bridge_warm_{k}'
        args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', '--pool', str(sample / 'pool.npz'),
                '--showdown-root', root, '--node', node, '--recipe', str(b_recipe), '--execution', 'compiled',
                '--bridge-rows', str(rows), '--pairs', ','.join(str(p) for p in share), '--out', str(folder), '--trial',
                '--budget-seconds', str(int(max(60, left() - 300)))]
        procs.append((k, folder, subprocess.Popen(args, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
    results = {}
    for k, folder, proc in procs:
        so, se = proc.communicate(timeout=max(60, left()))
        results[k] = dict(code=proc.returncode, err=se[-1200:], timing=base.timings(folder))
        if proc.returncode != 0:
            FAILURES.append(dict(stage=f'bridge_warm_{k}', code=proc.returncode, err=se[-600:]))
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
