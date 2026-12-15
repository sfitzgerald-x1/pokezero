"""DEVELOPMENT CPU smoke of gpu_engine.a2_crosscheck_job (no GPU).

usage: python -m gpu_engine.a2_crosscheck_smoke ROOT NODE STEPS [EARLIER_REPLAYS_FOLDER]

1. The cross-check job on bridge pair 3 for STEPS steps with BOTH legs eager (no compiled tick on a CPU): must exit 0.
2. The same replays compared again with a planted digest difference: must exit non-zero.
3. The same replays compared again with the compiled leg's last row missing: must exit non-zero.
Exits 0 only when all three behave as required; each case's verdict is printed and recorded.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

SRC = Path(__file__).resolve().parents[1]


def run(root, node, steps, **env):
    e = dict(os.environ, **env)
    p = subprocess.run([sys.executable, '-B', '-m', 'gpu_engine.a2_crosscheck_job', root, node, '1', str(steps), '5400'],
                       capture_output=True, text=True, cwd=SRC, env=e)
    lines = [x for x in p.stdout.splitlines() if x.startswith('RECORD crosscheck.json') or x.startswith('RECORD result')]
    return p.returncode, lines, p.stderr[-2000:]


def main():
    root, node, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    out = Path(os.environ.get('V2_OUT', '.'))
    reuse = sys.argv[4] if len(sys.argv) > 4 else os.environ.get('A2_SMOKE_REPLAYS')   # an earlier smoke's replay folder: only the planted cases rerun
    if reuse:
        code, lines, err, first = 0, ['(replays reused from an earlier smoke)'], '', Path(reuse)
    else:
        before = set(out.glob('attempt-*'))
        code, lines, err = run(root, node, steps, A2_XCHECK_COMPILED_AS='eager')
        attempts = sorted(set(out.glob('attempt-*')) - before)
        first = attempts[0] if attempts else None
    cases = [dict(case='clean (both legs eager)', required='exit 0', code=code, ok=code == 0, records=lines,
                  err=None if code == 0 else err)]
    print(json.dumps(cases[-1])[:3000], flush=True)
    for plant in ('digest', 'missing'):
        if first is None:
            break
        c, l, e = run(root, node, steps, A2_XCHECK_COMPILED_AS='eager', A2_XCHECK_REUSE=str(first),
                      A2_XCHECK_PLANT=plant)
        # Only the cross-check's own refusal counts: exit 6 with its FAIL record (a crash is not a detection).
        detected = c == 6 and any('"verdict": "FAIL"' in x or '"complete": false' in x for x in l)
        cases.append(dict(case=f'planted {plant}', required='exit 6 with verdict FAIL', code=c, ok=detected, records=l,
                          err=None if detected else e))
        print(json.dumps(cases[-1])[:3000], flush=True)
    verdict = 'PASS' if len(cases) == 3 and all(x['ok'] for x in cases) else 'FAIL'
    (out / 'crosscheck_smoke.json').write_text(json.dumps(dict(cases=cases, verdict=verdict, replays=str(first)),
                                                          indent=1))
    print('SMOKE', verdict, flush=True)
    sys.exit(0 if verdict == 'PASS' else 1)


if __name__ == '__main__':
    main()
