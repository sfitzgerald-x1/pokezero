"""Blend ordinary archives. Each input JSON has declaration/runtime/archive {path, sha256},
plan_arm and checkpoint_sha256. For a child without a frozen parent checkpoint pin,
include launch {path, sha256} for the resolved build_multimeta_plan launch.json.
Stdout is the derived evaluation side (supply conditioning_id).
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'child', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--alpha', type=float, required=True)
    args = parser.parse_args()
    from gpu_engine.mixture_actor import export_wise_ft
    pins = {}
    paths = []
    for role in ('parent', 'child'):
        spec = json.loads(getattr(args, role).read_bytes())
        archive = spec.pop('archive')
        paths.append(archive['path'])
        pins[role] = dict(spec, archive_sha256=archive['sha256'])
    meta = export_wise_ft(*paths, args.out, **pins, alpha=args.alpha)
    print(json.dumps(dict(archive=dict(path=str(args.out.resolve()), sha256=meta['weights_archive_sha256']),
                          wise_ft=dict(**pins, alpha=args.alpha), conditioning_id=None), sort_keys=True))


if __name__ == '__main__':
    main()
