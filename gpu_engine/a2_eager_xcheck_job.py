"""DEVELOPMENT GPU job: the fixed compiled-vs-eager cross-check on frozen witness pairs (one GPU).

usage: python -m gpu_engine.a2_eager_xcheck_job ROOT NODE MANIFEST STEPS HARD_END_SECONDS

MANIFEST (frozen before submission) names the witness identities, the bridge pairs and their global seeds, and the
reference inputs both legs read: the gate's pool and bound rows (sha256 each) and the recipe. The job refuses unless
every hash matches. Then, from identical inputs, each pair is replayed COMPILED (warm from the shared cache) and EAGER
for STEPS request steps, with the successor-carry digests on. For every (step, seat) row of both seats it compares:
  - the input carry at the boundary: engine_state_sha256 (every leaf of the engine state);
  - the D row: d_row_sha256 (the D tensors and masks of that seat);
  - the successor's observation-relevant carry, field by field: Carry.state, public, streams, frames, status, winner,
    terminal_frame, terminal_hp, terminal_max_hp (every Carry field except `truth`, which no observation reads).
Any difference stops the comparison for that pair with the first differing row and field named. The planted self-test
(a changed D digest, a missing row) runs on the same rows and must fail. Every stage's timeout is caught and recorded;
an eager leg cut by the hard end is compared on the steps it completed and labelled partial.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from gpu_engine import a2_scripts_shim as _shim
    _shim.take_staged(sys.argv)          # --staged-scripts=PATH (untracked launcher config) or A2_STAGED_SCRIPTS
    root, node, manifest_path, steps, hard_end = (sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]),
                                                   int(sys.argv[5]))
    t0 = time.monotonic()
    left = lambda: int(t0 + hard_end - time.monotonic())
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

    def stage(name, fn):
        """Run one stage; any exception (a timeout included) is recorded as that stage's failure, never fatal."""
        try:
            return fn()
        except Exception as error:      # noqa: BLE001 - recorded, then the job ends cleanly
            J.FAILURES.append(dict(stage=name, error=f'{type(error).__name__}: {error}'[:1500]))
            return None

    manifest = json.loads(manifest_path.read_text())
    J.record('manifest.json', dict(manifest, manifest_sha256=sha(manifest_path)))
    staged = os.environ.get('A2_STAGED_SCRIPTS')
    J.record('bridge_modules.json', stage('scripts', lambda: a2_scripts_shim.prepare(
        SRC, staged if not (SRC / 'scripts' / 'battle_bridge.mjs').exists() else None)))
    pre = stage('preflight', lambda: base.preflight(root, node))
    if pre is None or not pre[1]:
        J.FAILURES.append(dict(stage='preflight', record=None if pre is None else pre[0]))
        return done()
    J.record('preflight.json', pre[0])
    ref = manifest['reference']
    sample = Path(ref['sample'])
    found = dict(pool_sha256=sha(sample / 'pool.npz'), gate_rows_sha256=sha(sample / 'gate_rows.jsonl'),
                 recipe_sha256=sha(ref['recipe']))
    expected = {k: ref[k] for k in found}
    pairs = [int(p['pair']) for p in manifest['witnesses']]
    bound = {json.loads(x)['game_id'] for x in (sample / 'gate_rows.jsonl').read_text().splitlines() if x.strip()}
    J.record('identity.json', dict(found=found, expected=expected, pairs=pairs, pairs_bound=sorted(set(pairs) & bound)))
    if found != expected or not set(pairs) <= bound:
        J.FAILURES.append(dict(stage='identity', note='reference inputs differ from the frozen manifest'))
        return done()
    ref_recipe = json.loads(Path(ref['recipe']).read_text())
    built = stage('inputs', lambda: base.build_inputs(root, node))
    if built is None or built[3]['code'] != 0 or built[1] != ref_recipe['category_vocabulary']['sha256']:
        J.FAILURES.append(dict(stage='inputs', vocab_sha256=None if built is None else built[1]))
        return done()
    vocab, vsha = built[0], built[1]
    recipe = base.recipe(out / 'recipe_bridge.json', vocab, vsha, 3, set_source_root=str(root))
    if dict(json.loads(recipe.read_text()), category_vocabulary=None) != dict(ref_recipe, category_vocabulary=None):
        J.FAILURES.append(dict(stage='recipe', note='rebuilt recipe differs from the frozen one beyond the vocab path'))
        return done()
    env = dict(os.environ, A2_SUCCESSOR_DIGEST='1')
    errs, seconds = {}, {}
    for execution in ('compiled', 'eager'):
        procs = {}
        for p in pairs:
            args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', *base.consumed_args(), '--pool',
                    str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe', str(recipe),
                    '--execution', execution, '--bridge-rows', str(sample / 'gate_rows.jsonl'), '--pairs', str(p),
                    '--max-steps', str(steps), '--out', str(out / f'x_{execution}_{p}'), '--trial']
            procs[p] = (time.monotonic(), subprocess.Popen(args, cwd=SRC, env=env, stdout=subprocess.PIPE,
                                                           stderr=subprocess.PIPE, text=True))
        for p, (started, proc) in procs.items():
            budget = max(30, left() - 90) if execution == 'eager' else max(30, min(900, left() - 900))
            try:
                _, se = proc.communicate(timeout=budget)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, se = proc.communicate()
                J.FAILURES.append(dict(stage=f'{execution}_{p}', note=f'timeout after {budget} s (caught)')) \
                    if execution == 'compiled' else None
                se = (se or '') + f'\n[stopped at the hard end after {budget} s]'
            errs[(execution, p)] = J.clean_err(se, 2000)
            seconds[(execution, p)] = round(time.monotonic() - started, 1)
        J.record(f'stage_{execution}.json', {str(p): dict(seconds=seconds[(execution, p)], err=errs[(execution, p)])
                                             for p in pairs})
    results, planted = {}, {}
    for p in pairs:
        c, cs = read_rows(out / f'x_compiled_{p}')
        e, es = read_rows(out / f'x_eager_{p}')
        done_steps = sorted({r[0] for r in e if r[0] is not None})
        # Only whole steps (both seats' rows present in the eager leg) are compared.
        whole = [s for s in done_steps if sum(1 for r in e if r[0] == s) == sum(1 for r in c if r[0] == s)]
        cc = [r for r in c if r[0] in whole]
        ee = [r for r in e if r[0] in whole]
        ok, row = compare(cc, ee, (cs, es)) if whole else (False, dict(identical=False, rows=dict(compiled=len(c),
                                                                                                eager=len(e))))
        first = row.get('first_difference')
        if first:
            names = ('step', 'seat', 'engine_state (input carry)', 'd_row', 'successor carry')
            row['first_difference_field'] = [names[i] for i in range(5) if first['compiled'][i] != first['eager'][i]]
            if 'successor carry' in row['first_difference_field'] and first['compiled'][4] and first['eager'][4]:
                a, b = json.loads(first['compiled'][4]), json.loads(first['eager'][4])
                row['successor_fields_differing'] = sorted(k for k in a if a.get(k) != b.get(k))
        row.update(steps_compared=whole, partial=len(whole) < steps,
                   successor_compared=all(r[4] is not None for r in cc + ee) and bool(cc),
                   errors=None if ok else dict(compiled=errs[('compiled', p)], eager=errs[('eager', p)]))
        results[str(p)] = row
        if not ok or not row['successor_compared']:
            J.FAILURES.append(dict(stage=f'crosscheck_{p}', identical=row.get('identical'), steps=whole))
        if p == pairs[0] and cc:
            planted = {k: compare(cc, ee, (cs, es), k)[0] for k in ('digest', 'missing')}
    self_test = dict(planted_digest_failed=planted.get('digest') is False,
                     planted_missing_failed=planted.get('missing') is False)
    if not all(self_test.values()):
        J.FAILURES.append(dict(stage='self_test', planted=planted))
    J.record('crosscheck.json', dict(schema='pokezero.a2.compiled_eager_crosscheck.v2', manifest=manifest.get('name'),
                                     pairs=pairs, steps=steps, results=results, self_test=self_test,
                                     compared=['engine_state_sha256 (input carry)', 'd_row_sha256',
                                               'successor_carry_sha256 by field: state, public, streams, frames, '
                                               'status, winner, terminal_frame, terminal_hp, terminal_max_hp'],
                                     verdict='PASS' if not J.FAILURES else 'FAIL', development=True))
    return done()


if __name__ == '__main__':
    main()
