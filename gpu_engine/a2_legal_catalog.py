"""Dump the bound December set catalog (A2 legal belief witnesses' universe).

The catalog is the registered source itself: set_source.load_source('sets-24c80eef', root) on the verified December
root (source hash c77b19b6990ed2e5), each species' variants in source order (the lane order) with their variant_id, and
the pin's K1 prior over them (search_tables.world_tables), written as exact fractions. It checks no team: legality is
scripts/check_a2_legality.py, the one checker. Nothing here reads a fold, belief tracker, encoder or law implementation.

Usage (held runner): python -m gpu_engine.a2_legal_catalog --root <verified root> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PIN = 'sets-24c80eef'
SOURCE_HASH = 'c77b19b6990ed2e5'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', default=os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'))
    ap.add_argument('--out', type=Path, default=Path(os.environ.get('HELD_OUT', '.')))
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'src'))
    from pokezero import set_source, search_tables
    args.out.mkdir(parents=True, exist_ok=True)
    src = set_source.load_source(PIN, args.root)
    if src.metadata.source_hash != SOURCE_HASH or set_source.lineage(PIN).source_hash != SOURCE_HASH:
        raise SystemExit(f'source hash {src.metadata.source_hash} is not {SOURCE_HASH}')
    report = dict(schema='pokezero.a2.legal_catalog.v1', pin=PIN, source_hash=src.metadata.source_hash)
    tables = search_tables.world_tables(PIN, args.root)
    catalog = {}
    for species, universe in sorted(src.universes.items()):
        prior = list(tables.k1_prior.get(species, ()))
        rows = []
        for lane, v in enumerate(universe.variants):
            p = prior[lane] if lane < len(prior) else None
            rows.append(dict(lane=lane, variant_id=v.variant_id, role=v.role, level=v.level, moves=list(v.moves),
                             ability=v.ability, item=v.item,
                             p1=None if p is None else f'{p.numerator}/{p.denominator}'))
        catalog[species] = rows
    report['catalog'] = catalog
    report['k1_prior_lengths_match'] = all(len(tables.k1_prior.get(s, ())) == len(u.variants)
                                           for s, u in src.universes.items())
    (args.out / 'a2_legal_catalog.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(dict(source_hash=report['source_hash'], species=len(report['catalog']))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
