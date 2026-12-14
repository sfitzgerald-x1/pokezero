"""DEVELOPMENT GPU job for leg (i) of the three-way bridge (never qualifying, never in a launch).

usage (cwd = the source tree, PYTHONPATH=src:.; in a release-launcher pod on the native runtime):
  python -m gpu_engine.a2_trainer_bridge_job INPUTS_DIR MAX_CHUNKS HARD_END_SECONDS

INPUTS_DIR holds the launch owner's capture-dev-argv.json and trainer_collector.v1.py
(/shared/scott/v2p/dec-rehearsal-inputs-20261214). Steps, each recorded as it happens (RECORD lines in the log and
files under $V2_OUT/attempt-<UTC>/):
  1. capture(argv) with --out replaced by a fresh folder: the trainer's own collector (b), its init args, its tree.
     The record is checked against the probe's shape (levels [2048, 512, 128], games 5000, groups 65 for rank 0 of
     four) and against the argv's collector arguments (a2_trainer_bridge.check_args).
  2. (b) compile through the trainer's own collector.compile (warm from the shared cache), then the readout run for
     MAX_CHUNKS chunks (the preregistered stopping rule), every chunk boundary reduced to leaf digests.
  3. (c) the emit_frames twin from the same init args, cold compile, the same readout.
  4. (d) leg (i): the first differing (chunk, field, leaf), or PASS over the compared prefix.
The options the launch owner removed from q1 (coordinator and four-rank learner options) do not reach RefillCollector
construction; that is recorded with the argv.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

FAILURES = []
_ATTEMPT = {}
PROBE_SHAPE = dict(levels=[2048, 512, 128], games=5000, groups=65)


def out_dir():
    if 'dir' not in _ATTEMPT:
        base = Path(os.environ.get('V2_OUT', '.'))
        _ATTEMPT['dir'] = base / ('attempt-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
        _ATTEMPT['dir'].mkdir(parents=True, exist_ok=False)
    return _ATTEMPT['dir']


def record(name, value):
    text = json.dumps(value, sort_keys=True, default=str)
    (out_dir() / name).write_text(text + '\n')
    print('RECORD', name, text[:6000], flush=True)


def finish(code=0):
    record('result.json', dict(failures=FAILURES, complete=not FAILURES,
                               finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    sys.exit(6 if FAILURES else code)


def main():
    inputs, max_chunks, hard_end = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    t0 = time.monotonic()
    deadline = lambda: t0 + hard_end - 600
    os.environ.setdefault('JAX_ENABLE_COMPILATION_CACHE', 'true')
    os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', '/shared/scott/v2p/jax-cache')
    os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
    doc_bytes = (inputs / 'capture-dev-argv.json').read_bytes()
    doc = json.loads(doc_bytes)
    argv = list(doc['fused_argv'])
    i = argv.index('--out')
    argv[i + 1] = str(out_dir() / 'trainer_out')
    harness_path = inputs / 'trainer_collector.v1.py'
    harness_sha = hashlib.sha256(harness_path.read_bytes()).hexdigest()
    record('inputs.json', dict(argv_file_sha256=hashlib.sha256(doc_bytes).hexdigest(), harness_sha256=harness_sha,
                               removed=doc.get('removed'), argv=argv, v2_run_name=os.environ.get('V2_RUN_NAME'),
                               cache=os.environ.get('JAX_COMPILATION_CACHE_DIR'),
                               note='the options removed from q1 (coordinator and four-rank learner options) do not '
                                    'reach RefillCollector construction'))
    spec = importlib.util.spec_from_file_location('trainer_collector', harness_path)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    from gpu_engine import a2_trainer_bridge as B
    clock = time.monotonic()
    try:
        collector, init, tree, rec = harness.capture(argv)
    except Exception as error:
        FAILURES.append(dict(stage='capture', error=f'{type(error).__name__}: {error}'[:1500]))
        return finish()
    rec['argv'] = argv
    record('capture.json', dict(record=rec, seconds=round(time.monotonic() - clock, 1)))
    shape = dict(levels=rec['levels'], games=rec['roster']['games'], groups=rec['roster']['groups'])
    if shape != PROBE_SHAPE:
        FAILURES.append(dict(stage='probe_shape', got=shape, want=PROBE_SHAPE))
    try:
        B.check_args(dict(rec, argv_sha256=hashlib.sha256(json.dumps(argv, separators=(',', ':')).encode()).hexdigest()),
                     argv)
    except ValueError as error:
        FAILURES.append(dict(stage='check_args', error=str(error)))
    if FAILURES:
        return finish()

    def leg(name, inst):
        clock = time.monotonic()
        timings = inst.compile(tree)
        compile_s = round(time.monotonic() - clock, 1)
        record(f'{name}_compile.json', dict(seconds=compile_s, timings=timings, emit_frames=inst.emit_frames))
        digests = []
        clock = time.monotonic()
        final, _ = B.readout_run(inst, tree, sink=lambda r: digests.append(B.digest_record(r)),
                                 max_chunks=max_chunks, deadline=deadline())
        run_s = round(time.monotonic() - clock, 1)
        record(f'{name}_readout.json', dict(chunks=len(digests), seconds=run_s, stopped=final.get('stopped_after_chunks'),
                                            last=digests[-1] if digests else None))
        return digests, final

    try:
        b_digests, b_final = leg('b', collector)
    except Exception as error:
        FAILURES.append(dict(stage='b', error=f'{type(error).__name__}: {error}'[:1500]))
        return finish()
    try:
        c_digests, c_final = leg('c', B.twin(init))
    except Exception as error:
        FAILURES.append(dict(stage='c', error=f'{type(error).__name__}: {error}'[:1500]))
        return finish()
    n = min(len(b_digests), len(c_digests))
    first = B.compare_digest_chunks(b_digests[:n], c_digests[:n])
    record('leg1.json', dict(schema='pokezero.a2.trainer_bridge_leg1.v1', compared_chunks=n, first_difference=first,
                             verdict='PASS' if first is None and n > 0 else 'FAIL', development=True,
                             stopping_rule=dict(max_chunks=max_chunks, hard_end_seconds=hard_end)))
    if first is not None or n == 0:
        FAILURES.append(dict(stage='leg1', first_difference=first, compared=n))
    finish()


if __name__ == '__main__':
    main()
