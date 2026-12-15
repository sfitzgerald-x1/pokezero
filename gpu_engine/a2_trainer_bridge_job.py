"""DEVELOPMENT GPU job for leg (i) of the three-way compiled-reader bridge (never qualifying, never in a launch).

Parameterised strictly by the launch owner's read-only inputs, each verified by exact SHA-256 digest before any
capture, compile or readout runs:

  python -m gpu_engine.a2_trainer_bridge_job \\
      --capture-argv PATH --capture-argv-sha256 SHA256 \\
      --trainer-collector PATH --trainer-collector-sha256 SHA256 \\
      (--trainer-record PATH --trainer-record-sha256 SHA256 |
       --trainer-record-ruling PATH --trainer-record-ruling-sha256 SHA256) \\
      --max-chunks N --hard-end-seconds S

Refuses before running if any required input is absent, unreadable, malformed, or fails its SHA-256 check, or if both
or neither of --trainer-record and --trainer-record-ruling are supplied.

Steps, each recorded as it happens (RECORD lines in the log and JSON files under the attempt output directory):
  0. GPU free-memory preflight (unless --skip-gpu-preflight for CPU unit tests): verifies exactly one visible GPU with
     used memory at or below --gpu-preflight-max-used-mib (default 4096 MiB), else exits 75.
  1. Read-only input verification (exact SHA-256 for capture-argv, trainer-collector, and trainer-record or ruling).
  2. capture(argv) with only --out's value substituted to a fresh subdir under the attempt output directory. Verifies
     the probe shape and runs a2_trainer_bridge.check_args (mandatory argv, kwarg and trainer-record/ruling checks).
  3. (b) compile through the trainer's own collector.compile (warm from cache), then readout_run for --max-chunks
     chunks, reducing every chunk boundary and final state to leaf digests.
  4. (c) emit_frames=True twin from the exact same init (args, kwargs), compile, and the same readout_run.
  5. (d) leg (i) verdict: leaf-by-leaf comparison of full (b) vs (c) digest sequences, naming the first difference as
     (chunk, field, leaf) or PASS over the compared prefix.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

_HEX64 = re.compile(r'^[0-9a-f]{64}$')
DEFAULT_PROBE_LEVELS = (2048, 512, 128)
DEFAULT_PROBE_GAMES = 5000
DEFAULT_PROBE_GROUPS = 65


def verify_input_file(path, expected_sha256, label):
    """Read a required input file read-only and verify its exact 64-hex SHA-256 digest."""
    if not path:
        raise ValueError(f'{label}: path is required')
    if not isinstance(expected_sha256, str) or not _HEX64.fullmatch(expected_sha256):
        raise ValueError(f'{label}: expected sha256 must be 64 lowercase hex chars, got {expected_sha256!r}')
    p = Path(path)
    if not p.is_file():
        raise ValueError(f'{label}: file does not exist or is not a regular file: {p}')
    data = p.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f'{label}: sha256 mismatch for {p}: expected {expected_sha256}, got {actual}')
    return p, data, actual


def replace_out_flag(fused_argv, out_value):
    """Return a copy of fused_argv with only the single --out value replaced. Refuses missing or duplicate --out."""
    if not isinstance(fused_argv, list) or not fused_argv or not all(isinstance(x, str) for x in fused_argv):
        raise ValueError('capture-argv fused_argv must be a non-empty list of strings')
    argv = list(fused_argv)
    positions = [i for i, tok in enumerate(argv) if tok == '--out' or tok.startswith('--out=')]
    if len(positions) != 1:
        raise ValueError(f'capture-argv fused_argv must contain exactly one --out flag, found {len(positions)}')
    idx = positions[0]
    if argv[idx] == '--out':
        if idx + 1 >= len(argv) or argv[idx + 1].startswith('--'):
            raise ValueError('capture-argv --out flag is missing its value')
        argv[idx + 1] = str(out_value)
    else:
        argv[idx] = f'--out={out_value}'
    return argv


def parse_probe_levels(text):
    parts = [s.strip() for s in str(text).split(',') if s.strip()]
    if not parts:
        raise ValueError('probe levels must be a non-empty comma-separated list of positive ints')
    levels = [int(s) for s in parts]
    if any(n <= 0 for n in levels):
        raise ValueError(f'probe levels must be positive ints, got {levels!r}')
    return levels


def build_parser():
    ap = argparse.ArgumentParser(description='Leg (i) trainer equivalence GPU job (parameterised, read-only inputs).')
    ap.add_argument('--capture-argv', required=True, help='Read-only path to launch-owner capture-argv JSON.')
    ap.add_argument('--capture-argv-sha256', required=True, help='Expected 64-hex SHA-256 of --capture-argv.')
    ap.add_argument('--trainer-collector', required=True, help='Read-only path to launch-owner trainer_collector .py.')
    ap.add_argument('--trainer-collector-sha256', required=True, help='Expected 64-hex SHA-256 of --trainer-collector.')
    ap.add_argument('--trainer-record', default=None, help='Read-only path to four-rank trainer capture record JSON.')
    ap.add_argument('--trainer-record-sha256', default=None, help='Expected 64-hex SHA-256 of --trainer-record.')
    ap.add_argument('--trainer-record-ruling', default=None,
                    help='Read-only path to launch-owner written ruling waiving a four-rank trainer record.')
    ap.add_argument('--trainer-record-ruling-sha256', default=None,
                    help='Expected 64-hex SHA-256 of --trainer-record-ruling.')
    ap.add_argument('--max-chunks', required=True, type=int, help='Positive stopping chunk count for (b) and (c).')
    ap.add_argument('--hard-end-seconds', required=True, type=int, help='Job hard wall deadline in seconds.')
    ap.add_argument('--deadline-margin-seconds', type=int, default=120,
                    help='Margin before hard-end-seconds for readout stop (default 120).')
    ap.add_argument('--probe-levels', default=','.join(str(x) for x in DEFAULT_PROBE_LEVELS),
                    help='Expected comma-separated collector level lane counts (default 2048,512,128).')
    ap.add_argument('--probe-games', type=int, default=DEFAULT_PROBE_GAMES,
                    help='Expected shard roster game count (default 5000).')
    ap.add_argument('--probe-groups', type=int, default=DEFAULT_PROBE_GROUPS,
                    help='Expected shard roster group count (default 65).')
    ap.add_argument('--gpu-preflight-max-used-mib', type=int, default=4096,
                    help='Maximum allowed foreign GPU memory in MiB during preflight (default 4096).')
    ap.add_argument('--skip-gpu-preflight', action='store_true',
                    help='Skip nvidia-smi GPU preflight (CPU unit tests only; recorded in inputs.json).')
    ap.add_argument('--out-dir', default=None,
                    help='Explicit attempt output directory (must not exist; defaults to $V2_OUT/attempt-<UTC>).')
    return ap


def load_verified_inputs(args):
    """Validate CLI parameters and read-only input files + SHA-256 digests. Raises ValueError on any refusal."""
    if args.max_chunks <= 0:
        raise ValueError(f'--max-chunks must be > 0, got {args.max_chunks}')
    if args.hard_end_seconds <= 0:
        raise ValueError(f'--hard-end-seconds must be > 0, got {args.hard_end_seconds}')
    if args.deadline_margin_seconds < 0 or args.deadline_margin_seconds >= args.hard_end_seconds:
        raise ValueError('--deadline-margin-seconds must be in [0, hard_end_seconds)')
    if args.gpu_preflight_max_used_mib < 0:
        raise ValueError('--gpu-preflight-max-used-mib must be >= 0')
    probe_shape = dict(
        levels=parse_probe_levels(args.probe_levels),
        games=int(args.probe_games),
        groups=int(args.probe_groups),
    )
    if probe_shape['games'] <= 0 or probe_shape['groups'] <= 0:
        raise ValueError(f'probe games/groups must be positive, got {probe_shape!r}')

    has_rec_path = args.trainer_record is not None
    has_rec_sha = args.trainer_record_sha256 is not None
    has_rul_path = args.trainer_record_ruling is not None
    has_rul_sha = args.trainer_record_ruling_sha256 is not None
    if has_rec_path != has_rec_sha:
        raise ValueError('--trainer-record and --trainer-record-sha256 must be supplied together')
    if has_rul_path != has_rul_sha:
        raise ValueError('--trainer-record-ruling and --trainer-record-ruling-sha256 must be supplied together')
    if has_rec_path and has_rul_path:
        raise ValueError('supply either --trainer-record or --trainer-record-ruling, not both')
    if not has_rec_path and not has_rul_path:
        raise ValueError('one of --trainer-record (+ sha256) or --trainer-record-ruling (+ sha256) is required')

    argv_path, argv_bytes, argv_sha = verify_input_file(
        args.capture_argv, args.capture_argv_sha256, 'capture-argv')
    try:
        argv_doc = json.loads(argv_bytes.decode('utf-8'))
    except Exception as error:
        raise ValueError(f'capture-argv is not valid UTF-8 JSON: {error}') from error
    if not isinstance(argv_doc, dict) or 'fused_argv' not in argv_doc:
        raise ValueError('capture-argv JSON must be an object containing fused_argv')

    collector_path, _, collector_sha = verify_input_file(
        args.trainer_collector, args.trainer_collector_sha256, 'trainer-collector')

    trainer_record = None
    trainer_record_meta = None
    trainer_record_ruling = None
    if has_rec_path:
        rec_path, rec_bytes, rec_sha = verify_input_file(
            args.trainer_record, args.trainer_record_sha256, 'trainer-record')
        try:
            trainer_record = json.loads(rec_bytes.decode('utf-8'))
        except Exception as error:
            raise ValueError(f'trainer-record is not valid UTF-8 JSON: {error}') from error
        if not isinstance(trainer_record, dict):
            raise ValueError('trainer-record JSON must be an object')
        trainer_record_meta = dict(path=str(rec_path), sha256=rec_sha, bytes=len(rec_bytes))
    else:
        rul_path, rul_bytes, rul_sha = verify_input_file(
            args.trainer_record_ruling, args.trainer_record_ruling_sha256, 'trainer-record-ruling')
        if not rul_bytes.strip():
            raise ValueError(f'trainer-record-ruling file is empty: {rul_path}')
        trainer_record_ruling = dict(path=str(rul_path), sha256=rul_sha, bytes=len(rul_bytes))

    return dict(
        argv_path=argv_path,
        argv_sha256=argv_sha,
        argv_doc=argv_doc,
        collector_path=collector_path,
        collector_sha256=collector_sha,
        trainer_record=trainer_record,
        trainer_record_meta=trainer_record_meta,
        trainer_record_ruling=trainer_record_ruling,
        probe_shape=probe_shape,
    )


def gpu_preflight(limit_mib=4096):
    """Verify exactly one visible GPU with used memory <= limit_mib. Returns a status dict."""
    q = subprocess.run(
        ['nvidia-smi', '--query-gpu=uuid,pci.bus_id,memory.total,memory.used,memory.free',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True,
    )
    rows = [[c.strip() for c in line.split(',')] for line in q.stdout.strip().splitlines() if line.strip()]
    apps_proc = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader'],
        capture_output=True, text=True,
    )
    apps = [line.strip() for line in apps_proc.stdout.strip().splitlines() if line.strip()]
    ok = q.returncode == 0 and len(rows) == 1 and len(rows[0]) >= 5 and int(rows[0][3]) <= limit_mib
    return dict(ok=ok, gpus=rows, compute_apps=apps, limit_mib=limit_mib, returncode=q.returncode)


def _make_out_dir(explicit):
    if explicit is not None:
        out = Path(explicit)
    else:
        base = Path(os.environ.get('V2_OUT', '.'))
        out = base / ('attempt-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
    out.mkdir(parents=True, exist_ok=False)
    return out


def _record(out_dir, name, value):
    text = json.dumps(value, sort_keys=True, default=str)
    (out_dir / name).write_text(text + '\n', encoding='utf-8')
    print('RECORD', name, text[:6000], flush=True)


def run_job(argv_cli=None):
    """Execute the parameterised leg (i) job. Returns an integer exit code (0=PASS, 2=input refusal, 6=FAIL, 75=GPU)."""
    parser = build_parser()
    args = parser.parse_args(argv_cli)
    t0 = time.monotonic()
    try:
        verified = load_verified_inputs(args)
    except ValueError as error:
        print(f'REFUSED: {error}', file=sys.stderr, flush=True)
        return 2

    out_dir = _make_out_dir(args.out_dir)
    failures = []

    def finish(code=0):
        _record(out_dir, 'result.json', dict(
            failures=failures,
            complete=not failures,
            finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        ))
        return 6 if failures else code

    if not args.skip_gpu_preflight:
        try:
            pf = gpu_preflight(args.gpu_preflight_max_used_mib)
        except Exception as error:
            pf = dict(ok=False, error=f'{type(error).__name__}: {error}')
        _record(out_dir, 'preflight.json', pf)
        if not pf.get('ok'):
            failures.append(dict(stage='gpu_preflight', preflight=pf))
            _record(out_dir, 'result.json', dict(
                failures=failures, complete=False,
                finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            ))
            return 75

    os.environ.setdefault('JAX_ENABLE_COMPILATION_CACHE', 'true')
    os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')

    try:
        run_argv = replace_out_flag(verified['argv_doc']['fused_argv'], out_dir / 'trainer_out')
    except ValueError as error:
        failures.append(dict(stage='inputs', error=str(error)))
        return finish()

    _record(out_dir, 'inputs.json', dict(
        capture_argv=dict(path=str(verified['argv_path']), sha256=verified['argv_sha256']),
        trainer_collector=dict(path=str(verified['collector_path']), sha256=verified['collector_sha256']),
        trainer_record=verified['trainer_record_meta'],
        trainer_record_ruling=verified['trainer_record_ruling'],
        removed=verified['argv_doc'].get('removed'),
        source_q1_sha256=verified['argv_doc'].get('source_q1_sha256'),
        argv=run_argv,
        probe_shape=verified['probe_shape'],
        max_chunks=args.max_chunks,
        hard_end_seconds=args.hard_end_seconds,
        deadline_margin_seconds=args.deadline_margin_seconds,
        gpu_preflight_skipped=bool(args.skip_gpu_preflight),
        v2_run_name=os.environ.get('V2_RUN_NAME'),
        cache=os.environ.get('JAX_COMPILATION_CACHE_DIR'),
    ))

    try:
        spec = importlib.util.spec_from_file_location('trainer_collector', verified['collector_path'])
        if spec is None or spec.loader is None:
            raise ValueError(f'could not load trainer collector module from {verified["collector_path"]}')
        harness = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(harness)
        if not callable(getattr(harness, 'capture', None)):
            raise ValueError('trainer collector module lacks callable capture(argv)')
        if verified['trainer_record'] is not None and not callable(getattr(harness, 'check_against_trainer', None)):
            raise ValueError('trainer collector module lacks callable check_against_trainer(record, trainer_record)')
    except Exception as error:
        failures.append(dict(stage='load_collector', error=f'{type(error).__name__}: {error}'[:1500]))
        return finish()

    from gpu_engine import a2_trainer_bridge as B

    clock = time.monotonic()
    try:
        collector, init, tree, rec = harness.capture(run_argv)
    except Exception as error:
        failures.append(dict(stage='capture', error=f'{type(error).__name__}: {error}'[:1500]))
        return finish()
    _record(out_dir, 'capture.json', dict(record=rec, seconds=round(time.monotonic() - clock, 1)))

    try:
        shape = dict(levels=rec['levels'], games=rec['roster']['games'], groups=rec['roster']['groups'])
    except (KeyError, TypeError) as error:
        failures.append(dict(stage='probe_shape', error=f'malformed capture record shape: {error}'))
        return finish()
    if shape != verified['probe_shape']:
        failures.append(dict(stage='probe_shape', got=shape, want=verified['probe_shape']))

    try:
        B.check_args(
            rec,
            run_argv,
            verified['trainer_record'],
            trainer_record_ruling=verified['trainer_record_ruling'],
            collector_module=harness,
            allow_out_diff=True,
        )
    except ValueError as error:
        failures.append(dict(stage='check_args', error=str(error)))
    if failures:
        return finish()

    deadline = t0 + args.hard_end_seconds - args.deadline_margin_seconds

    def leg(name, inst):
        leg_clock = time.monotonic()
        timings = inst.compile(tree)
        compile_s = round(time.monotonic() - leg_clock, 1)
        _record(out_dir, f'{name}_compile.json', dict(seconds=compile_s, timings=timings, emit_frames=inst.emit_frames))
        digests = []
        leg_clock = time.monotonic()
        final, _ = B.readout_run(
            inst,
            tree,
            sink=lambda r: digests.append(B.digest_record(r)),
            max_chunks=args.max_chunks,
            deadline=deadline,
        )
        run_s = round(time.monotonic() - leg_clock, 1)
        final_dig = B.digest_final(final)
        _record(out_dir, f'{name}_readout.json', dict(
            chunks=len(digests),
            seconds=run_s,
            stopped=final.get('stopped_after_chunks'),
            last=digests[-1] if digests else None,
        ))
        return digests, final_dig

    try:
        b_digests, b_final_dig = leg('b', collector)
    except Exception as error:
        failures.append(dict(stage='b', error=f'{type(error).__name__}: {error}'[:1500]))
        return finish()
    try:
        c_digests, c_final_dig = leg('c', B.twin(init))
    except Exception as error:
        failures.append(dict(stage='c', error=f'{type(error).__name__}: {error}'[:1500]))
        return finish()

    verdict_doc = B.verdict_digest_chunks(
        b_digests,
        c_digests,
        b_final=b_final_dig,
        c_final=c_final_dig,
    )
    verdict_doc.update(
        development=True,
        stopping_rule=dict(
            max_chunks=args.max_chunks,
            hard_end_seconds=args.hard_end_seconds,
            deadline_margin_seconds=args.deadline_margin_seconds,
        ),
        input_digests=dict(
            capture_argv_sha256=verified['argv_sha256'],
            trainer_collector_sha256=verified['collector_sha256'],
            trainer_record_sha256=(verified['trainer_record_meta']['sha256']
                                   if verified['trainer_record_meta'] else None),
            trainer_record_ruling_sha256=(verified['trainer_record_ruling']['sha256']
                                          if verified['trainer_record_ruling'] else None),
        ),
    )
    _record(out_dir, 'leg1.json', verdict_doc)
    if verdict_doc['verdict'] != 'PASS':
        failures.append(dict(
            stage='leg1',
            first_difference=verdict_doc['first_difference'],
            compared=verdict_doc['compared'],
            chunks_b=verdict_doc['chunks_b'],
            chunks_c=verdict_doc['chunks_c'],
        ))
    return finish()


def main(argv_cli=None):
    sys.exit(run_job(argv_cli))


if __name__ == '__main__':
    main()
