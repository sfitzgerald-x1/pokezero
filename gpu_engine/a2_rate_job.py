"""Development job: the compiled observation-parity runner's RATES on one GPU (non-qualifying; no parity result).

Stages, each writing its record under $V2_OUT as it goes:
  1. preflight.json: READ-ONLY checks of a candidate 24c80eef simulator root (git HEAD, clean tracked tree, the
     simulator and bridge resolving inside its dist/, the declared set source's hash, the declared path's own check
     where this head has it). Nothing in the root is written.
  2. inputs: the category vocabulary and a small team pool built here, from the chosen simulator root.
  3. witnesses, compiled: each witness's compile and step seconds (timing.jsonl, incremental), so the per-catalog
     compile question is answered by measurement.
  4. bridge pairs, compiled: steps per second on long real-source games (bound to gate rows made here).
  5. cross-check: pin_n28 run eager on the same device; each row's D tensor and learner-row digests must equal the
     compiled run's (crosscheck.json).
Every runner invocation is labelled non-qualifying (source_binding MISMATCH or WITNESS_LITERAL); rates.json is the
summary, holding timing and memory only.

Usage: python -B -u -m gpu_engine.a2_rate_job ROOT FALLBACK_ROOT NODE HARD_END_SECONDS
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PIN_COMMIT = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
PIN_SOURCE_HASH = 'c77b19b6990ed2e5'
SRC = Path(__file__).resolve().parents[1]
WITNESSES = ('gpu_engine/effect_probes/pin_n28_spikes_ko_suspended_request.json',)
WITNESS_DIR = 'gpu_engine/effect_probes'
BRIDGE_PAIRS = '3:23'          # p % 10 == 3: pairs 3, 13, 23


def out_dir():
    return Path(os.environ.get('V2_OUT', '.'))


def record(name, value):
    (out_dir() / name).write_text(json.dumps(value, indent=1, sort_keys=True, default=str) + '\n')


def run(args, *, timeout=None, cwd=None, env=None):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return dict(code=p.returncode, out=p.stdout[-4000:], err=p.stderr[-4000:])
    except FileNotFoundError as error:
        return dict(code=None, out='', err=f'not found: {error}')
    except subprocess.TimeoutExpired:
        return dict(code=None, out='', err='timeout')


def preflight(root, node):
    """The five read-only checks, each recorded with its evidence; returns (record, all_passed)."""
    root = Path(root)
    checks = {}
    head = run(['git', '-C', str(root), 'rev-parse', 'HEAD'], timeout=60)
    checks['1_git_head'] = dict(head, expected=PIN_COMMIT,
                                passed=head['code'] == 0 and head['out'].strip() == PIN_COMMIT,
                                git_missing=head['code'] is None)
    status = run(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'], timeout=120)
    checks['2_tracked_clean'] = dict(status, passed=status['code'] == 0 and status['out'].strip() == '',
                                     git_missing=status['code'] is None)
    code = ("const path=require('path');const root=process.argv[1];"
            "const sim=require.resolve(path.join(root,'dist','sim'));"
            "const tm=require.resolve(path.join(root,'dist','sim','teams.js'));"
            "console.log(JSON.stringify({sim,teams:tm,inside:[sim,tm].every(p=>p.startsWith(path.join(root,'dist')+path.sep))}))")
    resolved = run([node, '-e', code, str(root)], timeout=120)
    try:
        info = json.loads(resolved['out'].strip().splitlines()[-1])
    except (ValueError, IndexError):
        info = None
    version = run([node, '--version'], timeout=30)
    checks['3_dist_resolution'] = dict(resolved, node=node, node_version=version['out'].strip(), info=info,
                                       passed=bool(info and info.get('inside')))
    try:
        from pokezero import set_source as SS
        source = SS.load_source('sets-24c80eef', root)
        checks['4_set_source'] = dict(source_hash=source.metadata.source_hash, expected=PIN_SOURCE_HASH,
                                      passed=source.metadata.source_hash == PIN_SOURCE_HASH)
    except Exception as error:
        checks['4_set_source'] = dict(error=f'{type(error).__name__}: {error}', passed=False)
    try:
        from pokezero import v5_worker
        declared = getattr(v5_worker, 'declared_tables', None)
    except Exception:
        declared = None
    if declared is None:
        checks['5_declared_path'] = dict(passed=None, note='this head has no v5_worker.declared_tables (the declared '
                                         'path lands with the integrated head); not run')
    else:
        try:
            from pokezero import set_source as SS
            vocabulary = SS.category_vocabulary(root, root)
            doc = dict(tokens=list(vocabulary.tokens), oov_buckets=vocabulary.oov_buckets, aliases=dict(vocabulary.aliases))
            import inspect
            runtime = {'set_source': {'name': 'sets-24c80eef', 'root': str(root)}, 'showdown': {'root': str(root)}}
            extra = {}
            if 'checkout' in inspect.signature(declared).parameters:
                # The production route: the verified mechanics checkout, built as the runner and evaluators build it.
                from pokezero import declared_binding
                from pokezero.live_protocol_actor import ActorContract
                from gpu_engine.observation_parity_gate import mechanics_runtime
                contract = ActorContract.for_set_source('sets-24c80eef', PIN_COMMIT)
                runtime['showdown'] = mechanics_runtime(str(root), node, PIN_COMMIT)
                extra['checkout'] = declared_binding.verify_mechanics_checkout(runtime, contract)
            tables = declared(runtime, doc, **extra)
            checks['5_declared_path'] = dict(source_hash=tables.world.source.metadata.source_hash,
                                             passed=tables.world.source.metadata.source_hash == PIN_SOURCE_HASH)
        except Exception as error:
            checks['5_declared_path'] = dict(error=f'{type(error).__name__}: {error}', passed=False)
    required = ('1_git_head', '2_tracked_clean', '3_dist_resolution', '4_set_source')
    passed = all(checks[k]['passed'] for k in required) and checks['5_declared_path']['passed'] is not False
    return dict(root=str(root), checks=checks, all_passed=passed, read_only=True), passed


def consumed_args():
    """The consumed-object check's arguments for a runner invocation: the registered file and its sha256 when
    A2_CONSUMED_REGISTRATION names one, else --no-consumed-check (development: recorded NOT_RUN); nothing on a runner
    without the check."""
    if '--consumed-registration' not in (SRC / 'gpu_engine' / 'observation_parity_gate.py').read_text():
        return []
    path = os.environ.get('A2_CONSUMED_REGISTRATION')
    if path:
        import hashlib
        return ['--consumed-registration', path, '--consumed-registration-sha256',
                hashlib.sha256(Path(path).read_bytes()).hexdigest()]
    return ['--no-consumed-check']


def build_inputs(root, node):
    from pokezero.randbat_vocab import gen3_category_vocabulary
    import hashlib
    out = out_dir()
    v = gen3_category_vocabulary(str(root), include_feature_pack_v4=True)
    vocab = out / 'vocab.json'
    vocab.write_text(json.dumps(dict(tokens=list(v.tokens), oov_buckets=v.oov_buckets, aliases=dict(v.aliases))))
    sha = hashlib.sha256(vocab.read_bytes()).hexdigest()
    pool = out / 'pool.npz'
    built = run([sys.executable, '-B', '-m', 'gpu_engine.team_pool', '--showdown-root', str(root),
                 '--source-commit-label', PIN_COMMIT, '--node', node, '--teams', '48', '--seed-start', '3508020000',
                 '--out', str(pool)], timeout=1800, cwd=SRC)
    return vocab, sha, pool, built


def recipe(path, vocab, sha, law, **extra):
    path.write_text(json.dumps(dict(self_moves=True, set_posterior_law=law, learner='selfplay',
                                    category_vocabulary=dict(path=str(vocab), sha256=sha), **extra)))
    return path


FAILURES = []


def runner(args, *, timeout, stage=None):
    """One runner invocation; a non-zero exit (the runner exits non-zero unless its expected rows are complete) is a
    failed stage, and the job then exits non-zero."""
    started = time.monotonic()
    r = run([sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *args, *consumed_args()], timeout=timeout,
            cwd=SRC)
    r['seconds'] = round(time.monotonic() - started, 1)
    if r['code'] != 0:
        FAILURES.append(dict(stage=stage or args[-1], code=r['code'], err=r['err'][-800:]))
    return r


def timings(folder):
    path = Path(folder) / 'timing.jsonl'
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def main():
    root, fallback, node, hard_end = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    begun = time.monotonic()
    left = lambda: hard_end - (time.monotonic() - begun) - 300
    import jax
    os.environ.setdefault('POKEZERO_TRACE_MEMO', '1')
    env_record = dict(jax=jax.__version__, backend=jax.default_backend(), devices=[str(d) for d in jax.devices()],
                      node=node, started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), qualifying=False,
                      note='development rate measurement; no number here is a parity result',
                      program='the A2 runner program: the qualified collector tick under the forced actor, compiled through '
                              'RefillCollector.compile (trace memo) at lanes=1, chunk_steps=1; not the trainer\'s '
                              'production-shape program (lanes 2048, chunk 8, telemetry, calculator layer)')
    record('environment.json', env_record)
    pre, passed = preflight(root, node)
    record('preflight.json', pre)
    sim_root = root if passed else fallback
    commit = run(['git', '-C', str(sim_root), 'rev-parse', 'HEAD'], timeout=60)
    record('simulator.json', dict(mechanics_root=str(sim_root), preflight_passed=passed,
                                  commit=commit['out'].strip() if commit['code'] == 0 else None,
                                  note=None if passed else 'preflight failed: the fallback (October) runtime simulator'))
    vocab, sha, pool, built = build_inputs(sim_root, node)
    record('inputs.json', dict(vocab_sha256=sha, pool_build=built))
    if built['code'] != 0 or not pool.exists():
        FAILURES.append(dict(stage='inputs', code=built['code'], err=built['err'][-800:]))
        record('rates.json', dict(failures=FAILURES, complete=False))
        sys.exit(6)
    rates = dict(simulator_root=str(sim_root), preflight_passed=passed)
    out = out_dir()
    # 3. Witnesses, compiled: pin_n28 first, then the whole effect-probe directory within the budget.
    w_recipe = recipe(out / 'recipe_witness.json', vocab, sha, 3)
    w1 = out / 'witness_compiled_n28'
    r = runner(['--pool', str(pool), '--showdown-root', str(sim_root), '--node', node, '--recipe', str(w_recipe),
                '--execution', 'compiled', '--out', str(w1), *sum((['--witness', w] for w in WITNESSES), [])],
               timeout=max(60, left()))
    rates['witness_n28_compiled'] = dict(run=r, timing=timings(w1))
    record('rates.json', rates)
    if left() > 1800:
        w_all = out / 'witness_compiled_dir'
        r = runner(['--pool', str(pool), '--showdown-root', str(sim_root), '--node', node, '--recipe', str(w_recipe),
                    '--execution', 'compiled', '--witness-dir', WITNESS_DIR, '--budget-seconds', str(int(left() * 0.4)),
                    '--out', str(w_all)], timeout=max(60, left()))
        rates['witness_dir_compiled'] = dict(run=dict(r, out=r['out'][-1500:]), timing=timings(w_all))
        record('rates.json', rates)
    # 4. Bridge pairs, compiled (real source from the simulator root; non-qualifying), bound to gate rows made here.
    if left() > 1200:
        gate_rows = out / 'gate_rows.jsonl'
        code = (
            "import json,sys,numpy as np\n"
            "from pathlib import Path\n"
            "from gpu_engine import fidelity as F, pin_gate as PG\n"
            "pool,root,node,out=sys.argv[1:5]\n"
            "with np.load(pool,allow_pickle=False) as z:\n"
            "    md=json.loads(z['metadata_utf8'].tobytes()); p={k:z[k] for k in z.files if k!='metadata_utf8'}\n"
            "rows=[]\n"
            "for g in (3,13,23):\n"
            "    packed,_=F.reconstruct(p,md,Path(root),node,first_game=g,games=1)\n"
            "    PG._worker_run_slice(dict(worker_id=0,pool_path=pool,showdown=root,node=node,format_id=F.SLEEP_CLAUSE_FORMAT,"
            "lo_offset=g,hi_offset=g+1,first_game=0,turn_cap=200,request_cap=1000,full_state=True,packed_slice=packed,"
            "jsonl_path=out+f'.{g}'))\n"
            "    rows+=Path(out+f'.{g}').read_text().splitlines()\n"
            "Path(out).write_text('\\n'.join(rows)+'\\n')\n")
        gate = run([sys.executable, '-B', '-c', code, str(pool), str(sim_root), node, str(gate_rows)],
                   timeout=max(60, left()), cwd=SRC)
        rates['bridge_gate'] = dict(code=gate['code'], err=gate['err'][-1500:])
        b_recipe = recipe(out / 'recipe_bridge.json', vocab, sha, 3, set_source_root=str(sim_root))
        b1 = out / 'bridge_compiled'
        r = runner(['--pool', str(pool), '--showdown-root', str(sim_root), '--node', node, '--recipe', str(b_recipe),
                    '--execution', 'compiled', '--bridge-rows', str(gate_rows), '--pairs', BRIDGE_PAIRS,
                    '--budget-seconds', str(int(left() * 0.6)), '--out', str(b1)], timeout=max(60, left()))
        rates['bridge_compiled'] = dict(run=dict(r, out=r['out'][-1500:]), timing=timings(b1))
        record('rates.json', rates)
    # 5. Eager cross-check on pin_n28 (same device, op by op): row digests must equal the compiled run's.
    if left() > 900:
        e1 = out / 'witness_eager_n28'
        r = runner(['--pool', str(pool), '--showdown-root', str(sim_root), '--node', node, '--recipe', str(w_recipe),
                    '--execution', 'eager', '--out', str(e1), *sum((['--witness', w] for w in WITNESSES), [])],
                   timeout=max(60, left()))
        def digests(folder):
            rows = []
            path = Path(folder) / 'rows.jsonl'
            for line in (path.read_text().splitlines() if path.exists() else []):
                x = json.loads(line)
                dev = x.get('dev') or {}
                rows.append((x.get('case'), x.get('step'), x.get('seat'), dev.get('tensor_sha256'), dev.get('rows_sha256')))
            return rows
        compiled, eager = digests(w1), digests(e1)
        record('crosscheck.json', dict(compiled_rows=len(compiled), eager_rows=len(eager),
                                       identical=compiled == eager and bool(compiled),
                                       differing=[(c, e) for c, e in zip(compiled, eager) if c != e][:20],
                                       eager_run=dict(r, out=r['out'][-1500:]), eager_timing=timings(e1)))
    rates['finished'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    rates['failures'] = FAILURES
    rates['complete'] = not FAILURES
    record('rates.json', rates)
    for name in ('pool.npz', 'vocab.json'):
        (out / name).unlink(missing_ok=True)
    if FAILURES:
        print(json.dumps(dict(incomplete=FAILURES)), file=sys.stderr, flush=True)
        sys.exit(6)


if __name__ == '__main__':
    main()
