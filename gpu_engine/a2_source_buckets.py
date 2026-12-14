"""Belief-bucket reach of a registered set source, for the A2 manifest's opponent bucket cells.

For every species of the bound source: the size of the union of its variants' abilities, items and moves (moves counted
both with Hidden Power types distinct and collapsed to one generic Hidden Power, the two conventions the readers use),
and the largest of each over the source. A bucket index at or beyond the largest union can never be written by any
reader. For named witness opponents it also derives, from the source alone, the bucketed move list after each set of
revealed moves (revealed first, then the remaining candidates of the variants consistent with the reveals in source
order, at most 16, sorted lexically) and the bucket position of each revealed move (the PP column index).

usage: python -B gpu_engine/a2_source_buckets.py --root SET_SOURCE_ROOT --expect-hash PREFIX --out OUT.json
"""
import argparse
import json
import sys

from pokezero import set_source
from pokezero.dex import normalize_id

# (witness case, observer, opponent species, [revealed-move sets by step]) from the scenario scripts.
WITNESS_REVEALS = (
    ('a2_rb_pp_pressure_sleeptalk/base', 1, 'snorlax', {1: ['curse'], 2: ['curse', 'rest'], 3: ['curse', 'rest', 'sleeptalk'],
                                                         4: ['curse', 'rest', 'sleeptalk', 'bodyslam']}),
    ('a2_rb_pp_pressure_sleeptalk/base', 0, 'suicune', {1: ['surf'], 2: ['surf', 'calmmind']}),
    ('a2_rb_slp_refund/base', 0, 'blissey', {1: ['seismictoss'], 3: ['seismictoss', 'softboiled']}),
    ('a2_rb_item_knockoff_trick/base', 1, 'sableye', {1: ['knockoff'], 2: ['knockoff', 'recover']}),
    ('a2_rb_item_knockoff_trick/base', 0, 'kecleon', {1: ['return'], 2: ['return', 'trick']}),
    ('a2_rb_coverage_opponent/base', 0, 'girafarig', {4: ['wish'], 5: ['wish', 'protect'], 6: ['wish', 'protect', 'toxic']}),
    ('a2_rb_coverage_girafarig_mirror/base', 1, 'girafarig', {1: ['thunderwave'], 2: ['thunderwave', 'return'],
                                                               3: ['thunderwave', 'return', 'psychic']}),
    ('a2_rb_coverage_girafarig_mirror/base', 0, 'girafarig', {1: ['substitute'], 2: ['substitute', 'thunderbolt'],
                                                               3: ['substitute', 'thunderbolt', 'psychic']}),
    ('a2_rb_coverage_girafarig_rest/base', 0, 'girafarig', {1: ['thunderbolt'], 2: ['thunderbolt', 'rest']}),
    ('a2_rb_coverage_opponent/base', 0, 'charizard', {}),
    ('a2_rb_coverage_opponent/base', 0, 'swalot', {}),
)


def hp(move):
    key = normalize_id(move)
    return 'hiddenpower' if key.startswith('hiddenpower') else key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--expect-hash', required=True)
    parser.add_argument('--lineage', default='sets-24c80eef')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    source = set_source.load_source(args.lineage, args.root)
    if not source.metadata.source_hash.startswith(args.expect_hash):
        print(json.dumps(dict(error='source hash differs', source_hash=source.metadata.source_hash)))
        return 3
    per = {}
    for name, universe in source.universes.items():
        variants = universe.variants
        per[normalize_id(name)] = dict(
            variants=len(variants),
            abilities=len({normalize_id(v.ability) for v in variants if v.ability}),
            items=len({normalize_id(v.item) for v in variants if v.item}),
            moves_typed=len({normalize_id(m) for v in variants for m in v.moves}),
            moves_hp_collapsed=len({hp(m) for v in variants for m in v.moves}))
    # The bucket position a revealed move m can take: its lexical rank in the move union of the species' variants that
    # contain m (more reveals or a narrower support only shrink that union, so this rank is the largest position m can
    # ever take). Per position: the examples (species, move, variants containing it), single-variant ones first.
    reach = {}
    for name, universe in source.universes.items():
        for m in sorted({normalize_id(x) for v in universe.variants for x in v.moves}):
            holders = [v for v in universe.variants if m in {normalize_id(x) for x in v.moves}]
            union = sorted({normalize_id(x) for v in holders for x in v.moves})
            reach.setdefault(union.index(m), []).append((len(holders), normalize_id(name), m))
    pp_reach = dict(max_position=max(reach), examples={str(k): [dict(species=s, move=m, variants_containing=n)
                    for n, s, m in sorted(v)[:4]] for k, v in sorted(reach.items())})
    maxima = {k: max(p[k] for p in per.values()) for k in ('abilities', 'items', 'moves_typed', 'moves_hp_collapsed')}
    at_max = {k: sorted(s for s, p in per.items() if p[k] == maxima[k]) for k in maxima}
    witnesses = []
    for case, observer, species, steps in WITNESS_REVEALS:
        universe = next(u for n, u in source.universes.items() if normalize_id(n) == species)
        rows = []
        for step, revealed in sorted({0: [], **steps}.items()):
            keys = [normalize_id(m) for m in revealed]
            alive = [v for v in universe.variants if all(k in {normalize_id(m) for m in v.moves} for k in keys)]
            ordered = list(keys)
            for v in alive:
                for m in v.moves:
                    k = normalize_id(m)
                    if k not in ordered and len(ordered) < 16:
                        ordered.append(k)
            buckets = sorted(ordered)[:16]
            rows.append(dict(step=step, revealed=keys, consistent_variants=len(alive), buckets=buckets,
                             revealed_positions={k: buckets.index(k) for k in keys if k in buckets},
                             abilities=sorted({normalize_id(v.ability) for v in alive if v.ability}),
                             items=sorted({normalize_id(v.item) for v in alive if v.item})))
        witnesses.append(dict(case=case, observer=observer, species=species, **per[species], steps=rows))
    result = dict(lineage=args.lineage, source_hash=source.metadata.source_hash, species=len(per), maxima=maxima,
                  species_at_maximum=at_max, swalot=per.get("swalot"), pp_reach=pp_reach, witnesses=witnesses)
    with open(args.out, 'w') as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(dict(maxima=maxima, species_at_maximum=at_max, pp_reach=pp_reach)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
