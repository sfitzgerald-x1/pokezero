"""DEVELOPMENT DIAGNOSTIC (one GPU pod, bridge pair 3 alone): reproduce the GPU-pod-only failure of the runner's
bridge replay and print its error text. Eager execution (no collector compile), at most 3 request steps, then exit.

usage: python -m gpu_engine.a2_diag_pair ROOT NODE
Writes under $V2_OUT/diag-<UTC>/ and prints the runner's pair summary line (with harness_error) and its stderr with
the CUDA warning noise removed.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parents[1]


def main():
    from gpu_engine import a2_scripts_shim as _shim
    _shim.take_staged(sys.argv)          # --staged-scripts=PATH (untracked launcher config) or A2_STAGED_SCRIPTS
    root, node = sys.argv[1], sys.argv[2]
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = str(Path(root).resolve())
    out = Path(os.environ.get('V2_OUT', '.')) / ('diag-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
    out.mkdir(parents=True, exist_ok=False)
    from gpu_engine import a2_scripts_shim
    staged = os.environ.get('A2_STAGED_SCRIPTS')
    print('BRIDGE_MODULES', json.dumps(a2_scripts_shim.prepare(
        SRC, staged if not (SRC / 'scripts' / 'battle_bridge.mjs').exists() else None)), flush=True)
    from gpu_engine import a2_concurrency_job as J
    from gpu_engine import a2_rate_job as base
    base.out_dir = lambda: out
    vocab, sha, pool, built = base.build_inputs(root, node)
    print('INPUTS', built['code'], flush=True)
    sample = out / 'sample'
    gate = base.run([sys.executable, '-B', '-m', 'gpu_engine.a2_bridge_sample', root, node, str(sample), '3', '1', '1'],
                    timeout=600, cwd=SRC)
    print('GATE', gate['code'], gate['out'][-600:], flush=True)
    recipe = base.recipe(out / 'recipe_bridge.json', vocab, sha, 3, set_source_root=str(root))
    args = [sys.executable, '-B', '-m', 'gpu_engine.observation_parity_gate', '--pool', str(sample / 'pool.npz'),
            '--showdown-root', root, '--node', node, '--recipe', str(recipe), '--execution', 'eager',
            '--bridge-rows', str(sample / 'gate_rows.jsonl'), '--pairs', '3', '--max-steps', '3', '--no-consumed-check',
            '--out', str(out / 'pair3'), '--trial']
    p = subprocess.run(args, capture_output=True, text=True, timeout=600, cwd=SRC)
    (out / 'runner.stderr.txt').write_text(p.stderr)
    (out / 'runner.stdout.txt').write_text(p.stdout)
    print('RUNNER_EXIT', p.returncode, flush=True)
    for line in p.stdout.splitlines():
        if line.startswith('{"pair"'):
            print('PAIR_SUMMARY', line[:6000], flush=True)
    print('RUNNER_STDERR_CLEAN', J.clean_err(p.stderr, 8000), flush=True)
    try:
        for line in (out / 'pair3' / 'pairs.jsonl').read_text().splitlines():
            row = json.loads(line)
            print('PAIR_ROW', json.dumps({k: row.get(k) for k in ('pair', 'status', 'request_steps', 'harness_error')})[:6000],
                  flush=True)
    except OSError as error:
        print('PAIR_ROW none', error, flush=True)


if __name__ == '__main__':
    main()
