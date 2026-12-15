"""DEVELOPMENT CPU job: where a runner step's time goes, outside the D collector tick.

usage: python -m gpu_engine.a2_profile_job ROOT NODE STEPS

Builds the same inputs as the rate job, binds bridge pair 3 through the gate, then replays it EAGER on the CPU for
STEPS request steps under cProfile (the D tick's eager cost dominates the total and is reported apart). Prints the
profile grouped by component (simulator and wire, the W owning reader, the P view, the observer's comparisons and
hashing, record writing, JAX dispatch) plus the process tree's CPU use. No GPU, no compile.
"""
import collections
import json
import os
from pathlib import Path
import pstats
import resource
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parents[1]

GROUPS = (
    ('D tick and readers (jax, eager)', ('/jax/', '/jaxlib/', 'collector', 'v5_device', 'encoder_numeric',
                                         'lane_index', 'engine_', 'device_protocol')),
    ('W owning reader', ('jax_backend', 'live_protocol', 'v4_', 'a2_wire', 'set_source', 'compiled_encoder')),
    ('P python view', ('a2_python_view', 'python_owner', 'belief')),
    ('gate driver and simulator wire', ('fidelity', 'pin_gate', 'battle_bridge', 'subprocess', 'selectors')),
    ('observer compare, hashing, records', ('observation_parity_gate', 'a2_digest', 'a2_records', 'a2_facts',
                                            'a2_anchors', 'hashlib', 'gzip', 'zlib', 'json')),
    ('numpy', ('/numpy/',)),
)


def group(path):
    for name, keys in GROUPS:
        if any(k in path for k in keys):
            return name
    return 'other'


def main():
    from gpu_engine import a2_scripts_shim as _shim
    _shim.take_staged(sys.argv)          # --staged-scripts=PATH (untracked launcher config) or A2_STAGED_SCRIPTS
    root, node, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    for name in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        os.environ[name] = str(Path(root).resolve())
    from gpu_engine import a2_concurrency_job as J, a2_rate_job as base, a2_scripts_shim
    out = J.out_dir()
    base.out_dir = J.out_dir
    staged = os.environ.get('A2_STAGED_SCRIPTS')
    J.record('bridge_modules.json', a2_scripts_shim.prepare(
        SRC, staged if not (SRC / 'scripts' / 'battle_bridge.mjs').exists() else None))
    print('NPROC', os.cpu_count(), 'AFFINITY', len(os.sched_getaffinity(0)), flush=True)
    vocab, sha, pool, built = base.build_inputs(root, node)
    assert built['code'] == 0, built['err'][-2000:]
    sample = out / 'sample'
    gate = base.run([sys.executable, '-B', '-m', 'gpu_engine.a2_bridge_sample', root, node, str(sample), '3', '1', '1'],
                    timeout=1800, cwd=SRC)
    print('GATE', gate['code'], gate['out'][-400:], flush=True)
    assert gate['code'] == 0
    recipe = base.recipe(out / 'recipe_bridge.json', vocab, sha, 3, set_source_root=str(root))
    prof = out / 'prof.out'
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, '-B', '-m', 'cProfile', '-o', str(prof), '-m', 'gpu_engine.observation_parity_gate',
                        '--pool', str(sample / 'pool.npz'), '--showdown-root', root, '--node', node, '--recipe',
                        str(recipe), '--execution', 'eager', '--bridge-rows', str(sample / 'gate_rows.jsonl'),
                        '--pairs', '3', '--max-steps', str(steps), '--out', str(out / 'b1'), '--trial',
                        *base.consumed_args()], capture_output=True, text=True, cwd=SRC)
    wall = time.monotonic() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    print('RUNNER exit', p.returncode, 'wall_s', round(wall, 1), 'children user_s', round(ru.ru_utime, 1), 'sys_s',
          round(ru.ru_stime, 1), 'cpu_per_wall', round((ru.ru_utime + ru.ru_stime) / wall, 2), 'maxrss_gib',
          round(ru.ru_maxrss / 2**20, 2), flush=True)
    print(J.clean_err(p.stderr, 3000)[-1500:], flush=True)
    timing = [json.loads(x) for x in (out / 'b1' / 'timing.jsonl').read_text().splitlines()] \
        if (out / 'b1' / 'timing.jsonl').exists() else []
    print('TIMING', json.dumps(timing)[:3000], flush=True)
    print(summarize(prof), flush=True)
    print('PROFILE_DONE', flush=True)


def summarize(prof, top=90):
    """The profile as text: self time grouped by component, then the top functions by cumulative and self time."""
    import io
    buf = io.StringIO()
    print_ = lambda *a: print(*a, file=buf)
    st = pstats.Stats(str(prof)).stats
    total = max(v[3] for v in st.values())
    print_('PROFILE total cumulative s', round(total, 1))
    selfg = collections.Counter()
    for k, v in st.items():
        selfg[group(k[0])] += v[2]
    print_('=== self time by component (s)')
    for name, t in selfg.most_common():
        print_(f'{t:10.2f} {name}')
    rows = sorted(((v[3], v[2], v[1], f"{k[0].split('/')[-1]}:{k[1]}:{k[2]}") for k, v in st.items()), reverse=True)
    print_('=== top cumulative (cum s, self s, calls, function)')
    for c, t, n, name in rows[:90]:
        print_(f'{c:10.2f} {t:9.2f} {n:>9} {name}')
    print_('=== top self')
    for t, n, name in sorted(((v[2], v[1], f"{k[0].split('/')[-1]}:{k[1]}:{k[2]}") for k, v in st.items()),
                             reverse=True)[:50]:
        print_(f'{t:10.2f} {n:>9} {name}')
    return buf.getvalue()


if __name__ == '__main__':
    main()
