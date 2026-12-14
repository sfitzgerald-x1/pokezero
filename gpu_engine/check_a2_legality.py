"""The one legality check for A2 legal witnesses: every member is exactly one variant of the recipe-bound set source.

For each scenario, every team member must match a variant of the pinned set source sets-24c80eef, whose source hash
must be c77b19b6990ed2e5: exactly the variant's move list (as a set, whatever its length: Ditto's only variant has
Transform alone), its ability, item and level, with distinct species on each side. The
recorded variant id must be among the matches. It is read from the scenario's top-level "randbat_variants"
([side][team index]), or else from its expectation file under gpu_engine/a2_expect/<dir>/. EVs and IVs are not part
of a variant, so they are not checked here.

usage: python scripts/check_a2_legality.py --set-root ROOT --node /abs/path/to/node [--out receipt.json] SCENARIO.json [...]

ROOT is the verified December checkout. The loader executes the generator with the given Node (the registered A2
Node, by absolute path), whose path, sha256 and version the receipt records; a root
whose .git cannot be read refuses, so on a pod without git pass a view of the root without .git. Exit status is 0
only when every member of every scenario is an exact, correctly recorded variant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PIN = 'sets-24c80eef'
SOURCE_HASH = 'c77b19b6990ed2e5'
ROOT = Path(__file__).resolve().parents[1]


def scenario_digest(scenario: dict) -> str:
    """The scenario's identity for receipts: sha256 of its canonical JSON without the a2_status key (which records
    the receipts themselves): json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=False), UTF-8."""
    body = {k: v for k, v in scenario.items() if k != 'a2_status'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()


def _move_id(move):
    return ''.join(c for c in str(move).lower() if c.isalnum())


def exact_matches(member, variants):
    """The variant ids whose move list equals the member's exactly (as sets, any length) and whose ability, item and
    level equal the member's."""
    moves = sorted(_move_id(m) for m in member['moves'])
    if len(set(moves)) != len(moves):
        return []
    norm = lambda x: _move_id(x or '')
    return [v.variant_id for v in variants
            if sorted(_move_id(m) for m in v.moves) == moves and norm(v.ability) == norm(member.get('ability'))
            and norm(v.item) == norm(member.get('item')) and v.level == member.get('level')]


def _recorded(path: Path, scenario: dict):
    if 'randbat_variants' in scenario:
        return scenario['randbat_variants']
    for expect in sorted((ROOT / 'gpu_engine' / 'a2_expect' / path.parent.name).glob(f'{path.stem}*.a2_expect.json')):
        doc = json.loads(expect.read_text())
        if 'randbat_variants' in doc:
            return doc['randbat_variants']
    return None


def node_identity(node):
    path = Path(node)
    if not path.is_absolute() or not path.is_file():
        raise SystemExit(f'--node must be an absolute path to a Node binary, got {node}')
    version = subprocess.run([str(path), '--version'], capture_output=True, text=True, check=True).stdout.strip()
    return dict(node_path=str(path), node_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), node_version=version)


def check(paths, set_root, node):
    identity = node_identity(node)
    # the set source's loader runs the generator with the first node on PATH: make it this one
    os.environ['PATH'] = str(Path(node).parent) + os.pathsep + os.environ.get('PATH', '')
    from pokezero import set_source
    if set_source.lineage(PIN).source_hash != SOURCE_HASH:
        raise SystemExit(f'the registered lineage of {PIN} is not {SOURCE_HASH}')
    source = set_source.load_source(PIN, set_root)
    if source.metadata.source_hash != SOURCE_HASH:
        raise SystemExit(f'{set_root} gives source hash {source.metadata.source_hash}, not {SOURCE_HASH}')
    report = []
    for raw in paths:
        path = Path(raw)
        scenario = json.loads(path.read_text())
        recorded = _recorded(path, scenario)
        entry = dict(scenario=str(path), scenario_digest=scenario_digest(scenario),
                     digest_rule='sha256 of canonical JSON without a2_status', members=[], problems=[])
        if recorded is None:
            entry['problems'].append('no randbat_variants recorded')
        for side, team in enumerate(scenario['teams']):
            if len({m['species'] for m in team}) != len(team):
                entry['problems'].append(f'side {side} repeats a species')
            for index, member in enumerate(team):
                key = member['species'].lower().replace(' ', '').replace('-', '').replace('.', '')
                universe = source.universes.get(key)
                hits = [] if universe is None else exact_matches(member, universe.variants)
                claimed = recorded[side][index] if recorded else None
                entry['members'].append(dict(side=side, index=index, species=member['species'], claimed=claimed, matches=hits))
                if not hits:
                    entry['problems'].append(f'{side}:{index} {member["species"]} is no variant of {PIN}')
                elif recorded and claimed not in hits:
                    entry['problems'].append(f'{side}:{index} recorded {claimed}, matches {hits}')
        report.append(entry)
    return dict(schema='pokezero.a2.legality_receipt.v1', pin=PIN, source_hash=source.metadata.source_hash,
                set_root=str(set_root), **identity,
                checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), scenarios=report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--set-root', required=True)
    parser.add_argument('--node', required=True, help='absolute path of the registered A2 Node')
    parser.add_argument('--out', default=None)
    parser.add_argument('scenarios', nargs='+')
    args = parser.parse_args(argv)
    receipt = check(args.scenarios, args.set_root, args.node)
    text = json.dumps(receipt, indent=1) + '\n'
    if args.out:
        Path(args.out).write_text(text)
    bad = [s for s in receipt['scenarios'] if s['problems']]
    members = sum(len(s['members']) for s in receipt['scenarios'])
    print(f"{receipt['source_hash']} node {receipt['node_version']} checker {receipt['checker_sha256'][:12]}: {len(receipt['scenarios'])} scenarios, "
          f"{members} members, {len(bad)} with problems")
    for s in bad:
        print(s['scenario'], s['problems'][:3])
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
