#!/usr/bin/env python3
"""Offline tool: the held items a Gen 3 random-battle generator version assigns, found by EXECUTING it.

    python scripts/gen3_generator_items_table.py SHOWDOWN_ROOT [--teams 2000]

Run it on a clean checkout of one upstream version, built by the recipe in docs/search_tables.md (a clean LF checkout,
`npm ci && node build`). It prints one entry for scripts/gen3_generator_items.json. For the built generator it:
  1. enumerates exhaustively the modeled randomSet branches: every species of the generator times the 16 combinations
     of the four team-context bits, with cosmetic formes and move order collapsed (the repository's exact enumerator,
     scripts/gen3_generator_weights.cjs), and collects the item of every set;
  2. generates --teams whole teams through the public team API from a fixed seed range and collects their items;
  3. reads the generator source with the static reader (scripts/gen3_generator_items_reader.py), as a cross-check.
It stops unless the sampled items are a SUBSET of the enumerated items and the static reader finds exactly the
enumerated items. Whole-team generation is covered only by the sample: an adjustment made after randomSet that the
sample never hits would not be seen. The entry's items are the enumerated items.

Nothing in the package imports this tool or its table. The table records what each version's generator assigns, so
the monthly refresh can compare a new version's item set with the pinned vocabulary (item_set_change below); a changed
item set is a decision for the vocabulary owner, never an edit to existing base rows.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE_PATH = HERE / 'gen3_generator_items.json'
TABLE_SCHEMA = 'pokezero.gen3-generator-items.v2'
METHOD = 'modeled-randomset-enumeration+sampled-teams'
ENTRY_KEYS = {'showdown_commit', 'commit_date', 'items', 'sampled_items', 'method', 'species', 'contexts',
              'sets_enumerated', 'teams_sampled'}

ENUMERATE = r'''
const path = require('node:path'), fs = require('node:fs'), crypto = require('node:crypto');
const [weightsPath, rootArg, teamsArg] = process.argv.slice(1);
const W = require(weightsPath);
const root = path.resolve(rootArg);
const dist = fs.realpathSync(path.join(root, 'dist'));
const {RandomGen3Teams} = require(path.join(dist, 'data/random-battles/gen3/teams.js'));
const {Teams} = require(path.join(dist, 'sim/teams.js'));
const id = value => String(value || '').toLowerCase().replace(/[^a-z0-9]/g, '');
const generator = new RandomGen3Teams('gen3randombattle', [1, 2, 3, 4]);
const species = Object.keys(generator.randomSets).sort();
const enumerated = new Set();
let sets = 0, leaves = 0;
for (const name of species) {
  for (let index = 0; index < 16; index++) {
    const result = W.enumerate(generator, name, W.contextFromIndex(index));
    leaves += result.leaves;
    for (const key of result.outcomes.keys()) { sets++; enumerated.add(JSON.parse(key)[4]); }
  }
}
const sampled = new Set();
const teams = Number(teamsArg);
for (let i = 0; i < teams; i++) {
  const bytes = crypto.createHash('sha256').update('pokezero-generator-items-table:' + i).digest();
  const seed = Array.from({length: 4}, (_, k) => bytes.readUInt16LE(2 * k));
  for (const set of Teams.generate('gen3randombattle', {seed})) sampled.add(id(set.item));
}
console.log(JSON.stringify({species: species.length, sets, leaves, enumerated: [...enumerated].sort(),
                            sampled: [...sampled].sort(), teams}));
'''


class TableError(ValueError):
    """The generator item table is malformed."""


def _item_list(value, what):
    if not isinstance(value, list) or not value or not all(isinstance(i, str) for i in value):
        raise TableError(f'{what}: must be a non-empty list of strings')
    if not all(i and re.fullmatch('[a-z0-9]+', i) for i in value) or value != sorted(set(value)):
        raise TableError(f'{what}: must be sorted, unique, lower-case alphanumeric item ids')
    return tuple(value)


def parse_table(payload) -> dict:
    """The table by Showdown commit. Refuses any malformed entry."""
    if not isinstance(payload, dict) or payload.get('schema') != TABLE_SCHEMA or not isinstance(payload.get('entries'), list):
        raise TableError('generator item table: wrong schema')
    table = {}
    for entry in payload['entries']:
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            raise TableError('generator item table: malformed entry')
        commit = entry['showdown_commit']
        if not isinstance(commit, str) or re.fullmatch('[0-9a-f]{40}', commit) is None:
            raise TableError('generator item table: showdown_commit must be 40 lower-case hex digits')
        if not isinstance(entry['commit_date'], str) or re.fullmatch(r'\d{4}-\d\d-\d\d', entry['commit_date']) is None:
            raise TableError(f'generator item table: bad commit_date for {commit}')
        try:
            date.fromisoformat(entry['commit_date'])
        except ValueError:
            raise TableError(f'generator item table: commit_date of {commit} is not a calendar date') from None
        items = _item_list(entry['items'], f'items of {commit}')
        sampled = _item_list(entry['sampled_items'], f'sampled_items of {commit}')
        if not set(sampled) <= set(items):
            raise TableError(f'generator item table: sampled items of {commit} are not a subset of its items')
        for key in ('species', 'contexts', 'sets_enumerated', 'teams_sampled'):
            if type(entry[key]) is not int or entry[key] < 1:
                raise TableError(f'generator item table: {key} of {commit} must be a positive integer')
        if entry['method'] != METHOD:
            raise TableError(f'generator item table: unknown method for {commit}')
        if commit in table:
            raise TableError(f'generator item table: duplicate commit {commit}')
        table[commit] = dict(entry, items=items, sampled_items=sampled)
    return table


def load_table(path: Path = TABLE_PATH) -> dict:
    return parse_table(json.loads(Path(path).read_text(encoding='utf-8')))


def item_set_change(version_items, vocabulary_items) -> dict:
    """How a generator version's item set differs from a vocabulary's item rows, in both directions."""
    version, vocabulary = set(version_items), set(vocabulary_items)
    return {'same': version == vocabulary, 'only_in_generator': sorted(version - vocabulary),
            'only_in_vocabulary': sorted(vocabulary - version)}


def git_head(root: Path) -> tuple[str, str]:
    commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                            text=True).stdout.strip()
    date = subprocess.run(['git', '-C', str(root), 'log', '-1', '--format=%cs'], check=True, capture_output=True,
                          text=True).stdout.strip()
    return commit, date


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('root')
    parser.add_argument('--teams', type=int, default=2000)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    sys.path.insert(0, str(HERE.parent / 'src'))
    sys.path.insert(0, str(HERE))
    from gen3_generator_items_reader import generator_items
    from pokezero.gen3_universe import _SCRIPT as UNIVERSE_SCRIPT
    from pokezero.node_json import run_node_json
    run = subprocess.run(['node', '--max-old-space-size=4096', '-e', ENUMERATE, str(HERE / 'gen3_generator_weights.cjs'),
                          str(root), str(args.teams)], check=True, capture_output=True, text=True)
    result = json.loads(run.stdout)
    enumerated = set(result['enumerated'])
    if '' in enumerated:
        raise SystemExit('a generated set has no item')
    sampled = set(result['sampled'])
    if not sampled <= enumerated:
        raise SystemExit(f'sampled teams hold items the enumeration never produced: {sorted(sampled - enumerated)}')
    # Item names of this version's Gen 3 dex (no closed-count checks: this tool may read any historical version).
    dex = run_node_json(UNIVERSE_SCRIPT, str(root), what='Gen 3 item names')
    names = {str(r['id']): str(r['name']) for r in dex['items']
             if r.get('exists', True) and not r['nonstandard'] and 1 <= int(r['gen']) <= 3}
    static = generator_items(root, names)
    if static != enumerated:
        raise SystemExit(f'the static reader disagrees with execution: only static {sorted(static - enumerated)}, '
                         f'only executed {sorted(enumerated - static)}')
    commit, date = git_head(root)
    entry = dict(showdown_commit=commit, commit_date=date, items=sorted(enumerated), sampled_items=sorted(sampled),
                 method=METHOD, species=result['species'], contexts=16, sets_enumerated=result['sets'],
                 teams_sampled=result['teams'])
    parse_table({'schema': TABLE_SCHEMA, 'entries': [entry]})
    print(json.dumps(dict(entry=entry, leaves=result['leaves']), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
