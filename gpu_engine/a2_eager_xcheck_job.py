"""DEVELOPMENT GPU job: the eager half of the compiled-vs-eager cross-check, against compiled rows already recorded.

usage: python -m gpu_engine.a2_eager_xcheck_job ROOT NODE REFERENCE_ATTEMPT STEPS HARD_END_SECONDS

REFERENCE_ATTEMPT is a verification job's attempt folder: its sample/ (the gate's pool and bound rows),
recipe_bridge.json and x_compiled_<pair>/rows.jsonl (the compiled rows, 8 steps). This job rebuilds the category
vocabulary (refusing unless its sha256 equals the reference recipe's), then replays the same pairs EAGER for STEPS
request steps, all at once on the one GPU, and compares each eager row's (step, seat, engine-state digest, D-row
digest) byte for byte with the compiled rows of the same steps. The planted self-test (a changed digest, a missing
row) runs on the same rows and must fail. Exits 0 only on PASS.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parents[1]


def main():
    root, node, ref, steps, hard_end = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    t0 = time.monotonic()
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = str(Path(root).resolve())
    from gpu_engine import a2_concurrency_job as J, a2_rate_job as base, a2_scripts_shim
    from gpu_engine.a2_crosscheck_job import compare, read_rows
    out = J.out_dir()
    base.out_dir = J.out_dir

    def done():
        J.record('result.json', dict(failures=J.FAILURES, complete=not J.FAILURES,
                                     finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        for name in ('pool.npz', 'vocab.json'):
            (out / name).unlink(missing_ok=True)
        sys.exit(6 if J.FAILURES else 0)

    staged = os.environ.get('A2_STAGED_SCRIPTS', '/shared/scott/v2p/v2e-3c4a1d156-gpu/scripts')
    J.record('bridge_modules.json', a2_scripts_shim.prepare(
        SRC, staged if not (SRC / 'scripts' / 'battle_bridge.mjs').exists() else None))
    pre, passed = base.preflight(root, node)
    J.record('preflight.json', pre)
    if not passed:
        J.FAILURES.append(dict(stage='preflight'))
        return done()
    ref_recipe = json.loads((ref / 'recipe_bridge.json').read_text())
    vocab, sha, pool, built = base.build_inputs(root, node)
    if built['code'] != 0 or sha != ref_recipe['category_vocabulary']['sha256']:
        J.FAILURES.append(dict(stage='inputs', vocab_sha256=sha, reference=ref_recipe['category_vocabulary']['sha256']))
        return done()
    recipe = base.recipe(out / 'recipe_bridge.json', vocab, sha, 3, set_source_root=str(root))
    mine = dict(json.loads(recipe.read_text()), category_vocabulary=None)
    theirs = dict(ref_recipe, category_vocabulary=None)
    sample = ref / 'sample'
    J.record('reference.json', dict(attempt=str(ref), recipe_equal_except_vocab_path=mine == theirs,
                                    pool_sha256=hashlib.sha256((sample / 'pool.npz').read_bytes()).hexdigest(),
                                    rows_sha256=hashlib.sha256((sample / 'gate_rows.jsonl').read_bytes()).hexdigest()))
    if mine != theirs:
        J.FAILURES.append(dict(stage='recipe', note='the rebuilt recipe differs from the reference beyond the vocab path'))
        return done()
    pairs = sorted(int(p.name.rsplit('_', 1)[1]) for p in ref.glob('x_compiled_*'))
    procs = {}
    for p in pairs:
        args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *base.consumed_args(), '--pool',
                str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(recipe),
                '--execution', 'eager', '--bridge-rows', str(sample / 'gate_rows.jsonl'), '--pairs', str(p),
                '--max-steps', str(steps), '--out', str(out / f'x_eager_{p}'), '--trial']
        procs[p] = subprocess.Popen(args, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    errs = {}
    for p, proc in procs.items():
        try:
            _, se = proc.communicate(timeout=max(60, int(t0 + hard_end - 120 - time.monotonic())))
        except subprocess.TimeoutExpired:
            proc.kill(); _, se = proc.communicate()
        errs[p] = J.clean_err(se, 2000)
    results, planted = {}, {}
    for p in pairs:
        c, cs = read_rows(ref / f'x_compiled_{p}')
        c = [r for r in c if r[0] is not None and r[0] < steps]
        e, es = read_rows(out / f'x_eager_{p}')
        ok, row = compare(c, e, (cs, es))
        row['eager_error'] = None if ok else errs[p]
        results[str(p)] = row
        if not ok:
            J.FAILURES.append(dict(stage=f'crosscheck_{p}'))
        if p == pairs[0]:
            planted = {k: compare(c, e, (cs, es), k)[0] for k in ('digest', 'missing')}
    self_test = dict(planted_digest_failed=planted.get('digest') is False,
                     planted_missing_failed=planted.get('missing') is False)
    if not all(self_test.values()):
        J.FAILURES.append(dict(stage='self_test', planted=planted))
    J.record('crosscheck.json', dict(schema='pokezero.a2.compiled_eager_crosscheck.v1', pairs=pairs, steps=steps,
                                     reference=str(ref), results=results, self_test=self_test,
                                     verdict='PASS' if not J.FAILURES else 'FAIL', development=True))
    return done()


if __name__ == '__main__':
    main()
