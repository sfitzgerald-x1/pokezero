"""The variant width of a registered set source: the largest per-species variant count, which bounds the posterior
(0-63) and prior (64-127) tail lanes that any reader can write (lanes at or beyond it are padding).

usage: python -B gpu_engine/a2_source_width.py --root SET_SOURCE_ROOT --expect-hash PREFIX [--lineage sets-24c80eef] --out OUT.json
Exit 3 when the loaded source's hash does not start with the expected prefix.
"""
import argparse
import json
import sys

from pokezero import set_source
from pokezero.v5_contract import source_variant_census


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--expect-hash', required=True)
    parser.add_argument('--lineage', default='sets-24c80eef')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    source = set_source.load_source(args.lineage, args.root)
    census = source_variant_census(source)
    result = dict(lineage=args.lineage, source_hash=census['source_hash'], source_rows_sha256=census['source_rows_sha256'],
                  species=census['species'], variant_rows=census['variant_rows'], max_variants=census['maximum'],
                  maximum_species=list(census['maximum_species']),
                  species_over_capacity=[list(x) for x in census['species_over_capacity']],
                  hash_matches=census['source_hash'].startswith(args.expect_hash))
    multi_level = {name: sorted({v.level for v in universe.variants}) for name, universe in source.universes.items()
                   if len({v.level for v in universe.variants}) > 1}
    result.update(multi_level_species_count=len(multi_level), multi_level_species=multi_level)
    with open(args.out, 'w') as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result))
    return 0 if result['hash_matches'] else 3


if __name__ == '__main__':
    sys.exit(main())
