"""Dump the bound December set catalog and check legal witness teams against it (A2 legal belief witnesses).

The catalog is the registered source itself: set_source.load_source('sets-24c80eef', root) on the verified December
root (source hash c77b19b6990ed2e5), each species' variants in source order (the lane order) with their variant_id, and
the pin's K1 prior over them (search_tables.world_tables), written as exact fractions. Nothing here reads a fold, belief
tracker, encoder or law implementation.

The legality check is the witness rule: every member of every listed scenario team must match one variant of its species
exactly (all four moves, ability, item, level), species are distinct per side, and the matched variant_id is recorded.

Usage (held runner): python -m gpu_engine.a2_legal_catalog --root <verified root> --out <dir> [--scenario <path> ...]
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


def toid(value):
    return ''.join(c for c in str(value).lower() if c.isalnum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', default=os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'))
    ap.add_argument('--out', type=Path, default=Path(os.environ.get('HELD_OUT', '.')))
    ap.add_argument('--scenario', action='append', default=[])
    ap.add_argument('--no-catalog', action='store_true')
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'src'))
    from pokezero import set_source, search_tables
    args.out.mkdir(parents=True, exist_ok=True)
    src = set_source.load_source(PIN, args.root)
    if src.metadata.source_hash != SOURCE_HASH or set_source.lineage(PIN).source_hash != SOURCE_HASH:
        raise SystemExit(f'source hash {src.metadata.source_hash} is not {SOURCE_HASH}')
    report = dict(schema='pokezero.a2.legal_catalog.v1', pin=PIN, source_hash=src.metadata.source_hash)
    if not args.no_catalog:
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
    checks, ok = [], True
    for path in args.scenario:
        path = Path(path) if Path(path).is_absolute() else ROOT / path
        scenario = json.loads(path.read_text())
        sides = []
        for side, team in enumerate(scenario['teams']):
            names = [toid(m['species']) for m in team]
            distinct = len(set(names)) == len(names)
            members = []
            for m in team:
                universe = src.universes.get(toid(m['species']))
                hits = [] if universe is None else [
                    v.variant_id for v in universe.filter_variants(revealed_moves=m['moves'], revealed_ability=m['ability'],
                                                                   revealed_item=m['item'] or None)
                    if v.level == m['level'] and sorted(toid(x) for x in v.moves) == sorted(toid(x) for x in m['moves'])]
                members.append(dict(species=m['species'], variants=hits))
                ok &= len(hits) >= 1
            ok &= distinct
            sides.append(dict(distinct=distinct, members=members))
        checks.append(dict(scenario=Path(path).name, sides=sides))
    report['legality'] = dict(ok=ok, scenarios=checks)
    (args.out / 'a2_legal_catalog.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(dict(source_hash=report['source_hash'], legality_ok=ok, scenarios=len(checks),
                          species=len(report.get('catalog', {})))))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
