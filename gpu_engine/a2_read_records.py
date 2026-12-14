"""Development tool: print a compact summary of observation-parity job records on the shared volume (read only).

Usage: python -B -u -m gpu_engine.a2_read_records DIR [DIR ...]
"""
import json
from pathlib import Path
import sys


def tail(path, n=40):
    try:
        lines = Path(path).read_text(errors='replace').splitlines()
    except OSError as error:
        return [f'<{error}>']
    return lines[-n:]


def show(root):
    root = Path(root)
    print(f'===== {root}', flush=True)
    if not root.exists():
        print('missing')
        return
    for p in sorted(root.rglob('*')):
        if p.is_file():
            print(f'{p.stat().st_size:>12} {p.relative_to(root)}')
    for name in ('environment.json', 'preflight.json', 'simulator.json', 'inputs.json', 'rates.json', 'crosscheck.json',
                 'log.txt'):
        p = root / name
        if p.exists():
            print(f'----- {name}')
            text = p.read_text(errors='replace')
            print(text[-6000:])
    for sub in sorted(x for x in root.iterdir() if x.is_dir()):
        for name in ('timing.jsonl', 'cases.jsonl', 'pairs.jsonl', 'run.json'):
            p = sub / name
            if p.exists():
                print(f'----- {sub.name}/{name}')
                for line in tail(p, 60):
                    print(line[:1500])
        p = sub / 'memory.jsonl'
        if p.exists():
            rows = []
            for line in p.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
            if rows:
                print(f'----- {sub.name}/memory.jsonl samples={len(rows)} peak_rss_gib={max(r.get("rss", 0) for r in rows) / 2**30:.2f} '
                      f'peak_cgroup_gib={max(r.get("cgroup", 0) for r in rows) / 2**30:.2f} first_t={rows[0].get("t")} last_t={rows[-1].get("t")}')


if __name__ == '__main__':
    for d in sys.argv[1:]:
        show(d)
