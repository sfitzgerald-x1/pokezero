"""Temporary coverage probe: run each listed module alone under scripts.run_ci_unittest and record the outcome."""
import json, os, subprocess, sys, time

kind, shard, count = os.environ['KIND'], int(os.environ['SHARD']), int(os.environ['COUNT'])
mods = [line.strip() for line in open(f'.ci-probe/{kind}.txt') if line.strip()][shard::count]
deadline = time.time() + float(os.environ.get('BUDGET_S', '7800'))
with open(f'probe-{kind}-{shard}.jsonl', 'w') as out:
    for m in mods:
        if time.time() > deadline:
            out.write(json.dumps(dict(module=m, status='not_run_budget')) + '\n'); out.flush(); continue
        print(f'::group::{m}', flush=True)
        t = time.time()
        p = subprocess.run(['timeout', '-k', '30', '900', '/usr/bin/time', '-f', 'PROBE_MAXRSS_KB=%M',
                            sys.executable, '-B', '-m', 'scripts.run_ci_unittest', f'tests.{m}'],
                           capture_output=True, text=True)
        text = p.stdout + p.stderr
        rss = [l for l in text.splitlines() if l.startswith('PROBE_MAXRSS_KB=')]
        status = 'pass' if p.returncode == 0 else 'timeout' if p.returncode in (124, 137) else 'fail'
        if status == 'fail' and 'skipped' in text and 'FAILED' not in text and 'Error' not in text:
            status = 'skip_refused'
        lines = [l for l in text.splitlines() if not l.startswith('PROBE_MAXRSS_KB=')]
        rec = dict(module=m, status=status, rc=p.returncode, wall_s=round(time.time() - t, 1),
                   maxrss_mb=int(rss[-1].split('=')[1]) // 1024 if rss else None, tail=lines[-25:])
        out.write(json.dumps(rec) + '\n'); out.flush()
        print('\n'.join(lines[-25:]))
        print(f'::endgroup::\nPROBE {m} {status} {rec["wall_s"]}s {rec["maxrss_mb"]}MB', flush=True)
