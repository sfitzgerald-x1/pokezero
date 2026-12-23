#!/usr/bin/env python3
"""Prepare the registration of one monthly Gen 3 Random Battle snapshot as a declarable set source.

    python tools/register_set_source_snapshot.py --showdown-root SNAPSHOT --mechanics-root PIN --month 2026-06 --out DIR

SNAPSHOT is a clean, built checkout (``npm ci && node build``) of the commit that served that month. PIN is the built
checkout of the engine's mechanics revision. The snapshot selects SETS ONLY: its own checkout supplies ``sets.json`` and
the team generator; dex data and mechanics come from PIN, for every format.

The command measures; it registers nothing. It writes a new folder with the three offline tables, ``registration.json``
and ``REPORT.md``: a compatibility report and the exact text to paste into each registry. No repository file is changed,
and every digest in the output was computed from the files read here. It refuses (exit code 2, no registry text) unless:

- the checkout is clean, built, not newer than the month, and its table files are byte for byte the commit's;
- no registered pin has the same commit or the same sets and generator;
- the repository's port of the generator rules covers its ``teams.ts`` (see ``choose_rules``);
- every species, move, ability and item it can deal is in the shared Gen 3 vocabulary (Items 36 and 96);
- PIN is the registered simulator build of the mechanics revision.

For a commit that is already registered it rebuilds every table and compares it with the registered lineage instead.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import MappingProxyType

REPO = Path(__file__).resolve().parents[1]
for _path in (str(REPO), str(REPO / 'src')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from pokezero import mechanics_revision, rulesets, search_tables as ST, set_source, shared_gen3_vocab as shared_vocab  # noqa: E402

SCHEMA = 'pokezero.set_source_registration.v1'
HELPER = Path(__file__).with_name('snapshot_tables.cjs')
TABLE_FILES = {'generator_weights': 'gen3_generator_weights-{}.json', 'team_model': 'gen3_team_model-{}.json',
               'p1_contexts': 'set_posterior_p1_contexts-{}.json'}


class SnapshotError(ValueError):
    """Every refusal of this tool's own checks."""


# ------------------------------------------------------------------------------------------------- the checkouts

@dataclass(frozen=True)
class Snapshot:
    """What a checkout is, measured from its files."""
    commit: str
    committed: str                  # the commit's UTC date, YYYY-MM-DD
    sets_sha256: str
    generator_sha256: str
    built_generator_sha256: str
    executed_sha256: str

    @property
    def short(self) -> str:
        return self.commit[:8]

    @property
    def pin_name(self) -> str:
        return f'sets-{self.short}'


def _git(root, *args) -> bytes:
    done = subprocess.run(['git', '-C', str(root), *args], capture_output=True, timeout=120,
                          env=dict(os.environ, TZ='UTC'))
    if done.returncode:
        raise SnapshotError(f'git {args[0]} failed in the checkout')
    return done.stdout


def clean_head(root, what) -> str:
    """The commit of a checkout that is its own git repository and has no modified tracked file."""
    if not (Path(root) / '.git').exists():
        raise SnapshotError(f'{what}: not a git checkout; its commit cannot be shown')
    head = _git(root, 'rev-parse', 'HEAD').decode().strip()
    if not re.fullmatch('[0-9a-f]{40}', head):
        raise SnapshotError(f'{what}: no full commit id')
    if _git(root, 'status', '--porcelain', '--untracked-files=no').strip():
        raise SnapshotError(f'{what}: the checkout has modified tracked files')
    return head


def read_snapshot(root, *, expected_commit=None, node='node') -> Snapshot:
    what = 'snapshot'
    root = Path(root).resolve(strict=True)
    commit = clean_head(root, what)
    if expected_commit is not None and commit != expected_commit:
        raise SnapshotError(f'{what}: the checkout is at {commit}, not the expected {expected_commit}')
    digests = {}
    for relative in (ST.SETS, ST.GENERATOR):
        if not (root / relative).is_file():
            raise SnapshotError(f'{what}: no {relative}. This commit predates the present Gen 3 layout (or is not Showdown), '
                                'and the generator port does not read older layouts')
        data = ST._read_bytes(root / relative, relative)
        if data != _git(root, 'cat-file', 'blob', f'HEAD:{relative}'):   # a clean status hides line-ending conversion
            raise SnapshotError(f'{what}: {relative} is not byte for byte the committed file (line-ending conversion?)')
        digests[relative] = hashlib.sha256(data).hexdigest()
        if relative == ST.SETS and type(ST._strict_json(data, relative)) is not dict:
            raise SnapshotError(f'{what}: {relative} is not a species table')
    if not (root / ST.BUILT_GENERATOR).is_file():
        raise SnapshotError(f'{what}: not built (no {ST.BUILT_GENERATOR}); run npm ci && node build')
    built = hashlib.sha256(ST._read_bytes(root / ST.BUILT_GENERATOR, ST.BUILT_GENERATOR)).hexdigest()
    committed = _git(root, 'show', '-s', '--date=format-local:%Y-%m-%d', '--format=%cd', 'HEAD').decode().strip()
    return Snapshot(commit, committed, digests[ST.SETS], digests[ST.GENERATOR], built, ST.executed_digest(root, node=node))


def check_month(month, committed) -> str:
    if type(month) is not str or not re.fullmatch(r'20\d\d-(0[1-9]|1[0-2])', month):
        raise SnapshotError('the month is written YYYY-MM')
    if committed[:7] > month:
        raise SnapshotError(f'the commit is from {committed}, after {month}: it cannot have served that month')
    return month


def check_new(snapshot) -> None:
    """Refuse a snapshot that is a registered pin under another name."""
    for pin in ST.SEARCH_TABLE_PINS.values():
        same_commit = pin.showdown_commit == snapshot.commit
        if pin.name == ST.DEFAULT_SEARCH_TABLES and same_commit:
            raise SnapshotError("this commit is the default ('pinned') source. It is never declared, and a second pin with its "
                                'source hash would make every default route refuse')
        if same_commit or (pin.sets_sha256, pin.generator_sha256) == (snapshot.sets_sha256, snapshot.generator_sha256):
            raise SnapshotError(f"the snapshot deals the sets of registered pin '{pin.name}': the same format twice in a "
                                'mixture is only a larger weight')
        if pin.name == snapshot.pin_name:
            raise SnapshotError(f"pin name '{pin.name}' is taken by another commit")


def choose_rules(snapshot, stated=None) -> tuple[str, str]:
    """(rules version, why). A ``teams.ts`` identical to a registered pin's uses that pin's rules. Any other file needs a
    stated version, and is held to the stricter check in ``author``: the port must list no set the generator cannot make."""
    from pokezero.randbat import GEN3_RULES
    for pin in ST.SEARCH_TABLE_PINS.values():
        if pin.generator_sha256 == snapshot.generator_sha256:
            if stated not in (None, pin.rules):
                raise SnapshotError(f"teams.ts is that of pin '{pin.name}', whose rules are {pin.rules!r}, not {stated!r}")
            return pin.rules, f"teams.ts is byte-identical to pin '{pin.name}'"
    if stated is None:
        raise SnapshotError(f'teams.ts ({snapshot.generator_sha256[:12]}...) is no registered pin\'s. Read its differences, '
                            f'then state the rules version it follows with --rules ({", ".join(GEN3_RULES)}) or port a new one '
                            '(docs/search_tables.md)')
    if stated not in GEN3_RULES:
        raise SnapshotError(f'unknown generator rules {stated!r}')
    return stated, 'stated on the command line; teams.ts is no registered pin\'s'


def registered_tree(revision) -> str:
    """The one compiled simulator the rule sets register for ``revision``."""
    trees = {record.simulator_compiled_tree_sha256 for record in rulesets.RULESETS.values()
             if record.mechanics_revision == revision}
    if len(trees) != 1:
        raise SnapshotError(f'no registered simulator build for mechanics revision {revision}')
    return trees.pop()


def check_mechanics(root, revision, *, node='node') -> str:
    """The mechanics checkout is ``revision``, clean, and built to the registered tree; returns the tree."""
    if mechanics_revision.check(revision, context='mechanics checkout') is None:
        raise SnapshotError('a monthly set source needs a declared mechanics revision')
    head = clean_head(root, 'mechanics checkout')
    if head != revision:
        raise SnapshotError(f'the mechanics checkout is at {head}, not at mechanics revision {revision}')
    code = 'const p=require(process.argv[1]);console.log(JSON.stringify(p.compiledTree(process.argv[2]).sha256))'
    tree = json.loads(subprocess.run([node, '-e', code, str(REPO / 'gpu_engine/gender_policy.cjs'), str(Path(root) / 'dist')],
                                     check=True, capture_output=True, timeout=600).stdout)
    expected = registered_tree(revision)
    if tree != expected:
        raise SnapshotError(f'the mechanics checkout builds simulator tree {tree}, not the registered {expected}')
    return tree


# -------------------------------------------------------------------------------------------------- compatibility

def names_of(source, dex) -> dict[str, list[str]]:
    """Every name the source can deal, spelled as ``set_source.load`` admits them."""
    variants = [variant for universe in source.universes.values() for variant in universe.variants]

    def display(species):
        info = dex.species_info(species)
        return info.name if info is not None and info.name else species
    return dict(species=sorted({display(variant.species) for variant in variants}),
                moves=sorted({move for variant in variants for move in variant.moves}),
                abilities=sorted({variant.ability for variant in variants}),
                items=sorted({variant.item for variant in variants if variant.item}))


def audit_names(names, shared) -> dict:
    """Each name against the shared vocabulary, one at a time, so the report lists every problem and not only the first."""
    refused, own, no_effect = [], [], []
    for item in names['items']:
        try:
            (no_effect if shared_vocab.check_item(item) == shared_vocab.SHARED_NOEFFECT_ROW else own).append(item)
        except shared_vocab.SharedVocabularyError as error:
            refused.append(dict(kind='items', name=item, reason=str(error)))
    empty = dict(species=(), moves=(), abilities=(), items=())
    for kind in ('species', 'moves', 'abilities'):
        for name in names[kind]:
            try:
                shared.admit_source(**dict(empty, **{kind: (name,)}))
            except shared_vocab.SharedVocabularyError as error:
                refused.append(dict(kind=kind, name=name, reason=str(error)))
    if not refused:
        shared.admit_source(**names)   # the whole set, through the loader's own check
    return dict(counts={kind: len(values) for kind, values in names.items()}, items_with_their_own_row=own,
                items_on_the_shared_no_effect_row=no_effect, refused=refused)


# --------------------------------------------------------------------------------------------------------- tables

def default_seeds(commit, count) -> list[str]:
    """Generator seeds that depend on the commit alone, so a rerun draws the same sample."""
    head = ','.join(str(int(commit[i:i + 4], 16)) for i in (0, 4, 8))
    return sorted(f'{head},{index}' for index in range(count))


def merge_contexts(snapshot, weights, samples) -> dict:
    """The signed context-count payload of the species whose weights depend on the team context."""
    rows = weights['species']
    dependent = [key for key, row in rows.items() if any(row['contexts'][str(i)] != row['contexts']['0'] for i in range(16))]
    unknown = sorted({key for sample in samples for key in sample['counts']} - set(rows))
    if unknown:
        raise SnapshotError(f'the sample has species outside the weight table: {unknown[:8]}')
    counts = {key: [sum(sample['counts'].get(key, [0] * 16)[i] for sample in samples) for i in range(16)] for key in dependent}
    unseen = sorted(key for key, row in counts.items() if not sum(row))
    if unseen:
        raise SnapshotError(f'the sample never drew context-dependent species {unseen[:8]}; use more sets')
    payload = dict(schema='pokezero.set_posterior_p1_contexts.v1', showdown_commit=snapshot.commit,
                   executed_sha256=snapshot.executed_sha256, contexts=16, counts=counts,
                   note='Team-context frequencies of the context-dependent species, counted from the unmodified Gen 3 '
                        f'random-battle generator of this commit (tools/snapshot_tables.cjs) over {len(samples)} seeds.',
                   seeds=[sample['seed'] for sample in samples], sets=sum(sample['sets'] for sample in samples),
                   teams=sum(sample['teams'] for sample in samples))
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(payload, sha256=hashlib.sha256(canonical.encode()).hexdigest())


def _write_json(path, value) -> None:
    with open(path, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')


def generate_tables(root, snapshot, source, folder, *, sets_per_seed, seeds, jobs, node='node') -> dict[str, Path]:
    """The three offline tables, from the snapshot's own generator."""
    from pokezero.generator_weights import source_manifest
    paths = {kind: Path(folder) / name.format(snapshot.short) for kind, name in TABLE_FILES.items()}

    def run(mode, *rest):
        done = subprocess.run([node, str(HELPER), mode, str(root), snapshot.commit, snapshot.executed_sha256, *map(str, rest)],
                              capture_output=True, text=True)
        if done.returncode:
            raise SnapshotError(f'{mode} generation failed: {done.stderr.strip()[-600:]}')
    with tempfile.TemporaryDirectory(prefix='snapshot-tables-') as scratch:
        scratch = Path(scratch)
        manifest = scratch / 'variants.json'
        manifest.write_text(json.dumps(source_manifest(source), ensure_ascii=False, separators=(',', ':')) + '\n',
                            encoding='utf-8')
        run('weights', manifest, paths['generator_weights'])
        run('team-model', paths['team_model'])
        outputs = [scratch / f'contexts-{index}.json' for index in range(len(seeds))]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(lambda pair: run('contexts', sets_per_seed, *pair), zip(seeds, outputs)))
        samples = [json.loads(path.read_bytes()) for path in outputs]
        weights = json.loads(paths['generator_weights'].read_bytes())
        _write_json(paths['p1_contexts'], merge_contexts(snapshot, weights, samples))
    return paths


# ----------------------------------------------------------------------------------------------------- the records

@contextlib.contextmanager
def candidate_pin(pin, pack):
    """``pin`` and its tables registered in this process only, so the repository's own loaders read and check them."""
    pins, packs = ST.SEARCH_TABLE_PINS, ST.PACK
    ST.SEARCH_TABLE_PINS = MappingProxyType({**pins, pin.name: pin})
    ST.PACK = MappingProxyType({**packs, pin.name: MappingProxyType(pack)})
    try:
        yield
    finally:
        ST.SEARCH_TABLE_PINS, ST.PACK = pins, packs


@contextlib.contextmanager
def candidate_records(record, ruleset, digest):
    """The lineage and rule-set records registered in this process only."""
    lineages, records, pinned = set_source.LINEAGES, rulesets._RECORDS, rulesets._PINNED_SHA256
    set_source.LINEAGES = MappingProxyType({**lineages, record.pin: record})
    rulesets._RECORDS, rulesets._PINNED_SHA256 = (*records, ruleset), (*pinned, (ruleset[0], digest))
    try:
        yield
    finally:
        set_source.LINEAGES, rulesets._RECORDS, rulesets._PINNED_SHA256 = lineages, records, pinned


def mixed_prior(source, table, contexts) -> dict:
    """The K1 prior of ``set_posterior_tables.k1_prior``, whose digest a new pin has yet to record. ``author`` then has
    k1_prior itself rebuild the prior against that digest, so a difference between the two is refused."""
    prior = {}
    for key in source.universes:
        row = table.species[key]
        counts = [1] if all(context == row.contexts[0] for context in row.contexts) else contexts['counts'][key]
        total = sum(counts)
        prior[key] = tuple(sum(Fraction(count, total) * Fraction(row.contexts[context][variant], row.denominator)
                               for context, count in enumerate(counts)) for variant in range(len(row.variant_ids)))
    return prior


def zero_weight_variants(table) -> list[str]:
    """Port variants the real generator never makes, in any team context."""
    return [f'{key}: {variant}' for key, row in table.species.items() for index, variant in enumerate(row.variant_ids)
            if not any(context[index] for context in row.contexts)]


@dataclass(frozen=True)
class Authored:
    pin: ST.SearchTablePin
    pack: dict                      # kind -> (absolute path, the table's own digest)
    record: set_source.SetSourceLineage
    parts: dict
    zero_weight: list


def author(snapshot, source, tables, *, name, lineage, rules, showdown_root, mechanics_root, dex, node='node',
           accepted_zero_weight=None) -> Authored:
    """The pin and lineage records, each value measured by the repository's own builders. ``accepted_zero_weight``: the
    exact number of port variants without weight the caller accepts; None only counts them."""
    from pokezero import set_posterior_law as LAW
    from pokezero.generator_weights import generator_weights_from_payload
    pack = {}
    for kind in ST.KINDS:
        payload = ST._strict_json(ST._read_bytes(Path(tables[kind]), kind), kind)
        if type(payload) is not dict or not set_source._hex(payload.get('sha256'), 64):
            raise SnapshotError(f'{kind}: not a signed table')
        pack[kind] = (str(Path(tables[kind]).resolve()), payload['sha256'])   # pack_payload recomputes it below
    pin = ST.SearchTablePin(name=name, showdown_commit=snapshot.commit, rules=rules, sets_sha256=snapshot.sets_sha256,
                            generator_sha256=snapshot.generator_sha256, built_generator_sha256=snapshot.built_generator_sha256,
                            executed_sha256=snapshot.executed_sha256, source_hash=source.metadata.source_hash,
                            k1_prior_sha256='')   # not known yet; replaced before the pin is used or returned
    with candidate_pin(pin, pack):
        table = generator_weights_from_payload(source, ST.pack_payload(name, 'generator_weights'), pack['generator_weights'][1],
                                               showdown_commit=snapshot.commit, executed_sha256=snapshot.executed_sha256)
        contexts = ST.pack_payload(name, 'p1_contexts')
    zero = zero_weight_variants(table)
    if accepted_zero_weight is not None and len(zero) != accepted_zero_weight:
        raise SnapshotError(f'the generator port lists {len(zero)} variants this generator never makes ({"; ".join(zero[:5])}), '
                            f'not the accepted {accepted_zero_weight}: port its rules, or review them and pass '
                            '--accept-zero-weight-variants')
    pin = replace(pin, k1_prior_sha256=LAW.prior_sha256(mixed_prior(source, table, contexts)))
    with candidate_pin(pin, pack):
        identities, parts = set_source.measure(name, set_source_root=showdown_root, mechanics_root=mechanics_root,
                                               k1_tables=True, dex=dex, node=node)
    record = set_source.SetSourceLineage(lineage=lineage, **identities)
    record.identity()   # refuses a malformed record
    return Authored(pin, pack, record, parts, zero)


def ruleset_record(month, pin_name, revision) -> tuple[tuple, bytes, str]:
    """(record values, canonical bytes, digest) of the month's rule set on the registered simulator build."""
    values = (f'gen3rb-{month}', rulesets.FORMAT, pin_name, revision, registered_tree(revision), rulesets._TEAM_BUILDER)
    canonical = rulesets._canonical(dict(zip(rulesets.RuleSet._fields, values), schema=rulesets.SCHEMA))
    return values, canonical, hashlib.sha256(canonical).hexdigest()


def check_registration(authored, ruleset, digest) -> None:
    """The three records together pass the registries' own checks beside every record already there."""
    with candidate_pin(authored.pin, authored.pack), candidate_records(authored.record, ruleset, digest):
        set_source.check_registry()
        rulesets.of(authored.record.pin, ruleset[3])
        rulesets.get(ruleset[0])


# --------------------------------------------------------------------------------------------------------- output

def snippets(authored, ruleset, canonical, digest) -> list[tuple[str, str, str]]:
    """(file, where, text) for each registry, in the order to apply them."""
    pin, record = authored.pin, authored.record
    env = 'POKEZERO_SEARCH_TABLES_ROOT_' + pin.showdown_commit[:8].upper()
    files = {kind: Path(path).name for kind, (path, _) in authored.pack.items()}

    def call(kind, value, fields):
        return f"    '{pin.name}': {kind}(\n" + ',\n'.join(f'        {f}={getattr(value, f)!r}' for f in fields) + '),'
    pack = '\n'.join(f"        '{kind}': ({files[kind]!r},\n            {authored.pack[kind][1]!r})," for kind in ST.KINDS)
    return [
        ('src/pokezero/data/', 'copy the three files of this folder\'s data/ here', '\n'.join(files.values())),
        ('pyproject.toml', 'the "pokezero" package-data list', '\n'.join(f'"data/{name}",' for name in files.values())),
        ('src/pokezero/search_tables.py', 'SEARCH_TABLE_PINS', call('SearchTablePin', pin, list(pin.identity()))),
        ('src/pokezero/search_tables.py', 'PACK', f"    '{pin.name}': MappingProxyType({{\n{pack}\n    }}),"),
        ('src/pokezero/set_source.py', 'LINEAGES', call('SetSourceLineage', record, record._fields)),
        ('src/pokezero/rulesets.py', '_RECORDS', f'    {ruleset!r},'),
        ('src/pokezero/rulesets.py', '_PINNED_SHA256', f'    ({ruleset[0]!r}, {digest!r}),'),
        ('tests/test_rulesets.py', 'MONTHLY', f'    ({ruleset[0]!r},\n     {canonical!r},\n     {digest!r}),'),
        ('tests/test_december_rule_reachability.py', 'PIN_ROOT_ENV', f'    {pin.name!r}: {env!r},'),
        ('.github/workflows/ci-nightly.yml', f'jobs that run the search-table, set-source or reachability tests: check out and '
         f'build this commit, and set {env}', pin.showdown_commit),
    ]


def report_text(facts) -> str:
    """REPORT.md. It names no path, host or user."""
    snapshot, audit = facts.get('snapshot'), facts.get('compatibility')
    lines = [f"# Set-source snapshot {facts['month']}", '', f"**Status: {facts['status']}**", '']
    if facts.get('reason'):
        lines += [facts['reason'], '']
    if snapshot:
        lines += ['## Snapshot', '', '| | |', '|---|---|', *(f'| {key} | `{value}` |' for key, value in snapshot.items()),
                  f"| mechanics revision | `{facts['mechanics_revision']}` |"]
        if facts.get('rules'):
            lines += [f"| generator rules | `{facts['rules'][0]}`: {facts['rules'][1]} |"]
        lines += ['', 'The snapshot supplies the sets and the team generator. Dex data and mechanics come from the mechanics '
                  'revision.', '']
    if audit:
        lines += ['## Shared vocabulary', '', '| Kind | Names dealt |', '|---|---|',
                  *(f'| {kind} | {count} |' for kind, count in audit['counts'].items()), '',
                  f"- Items with their own row: {', '.join(audit['items_with_their_own_row']) or 'none'}",
                  f"- Items on the shared no-effect row: {', '.join(audit['items_on_the_shared_no_effect_row']) or 'none'}",
                  f"- Refused names: {len(audit['refused'])}",
                  *(f"  - {row['kind']} `{row['name']}`: {row['reason']}" for row in audit['refused']), '',
                  'A row gives a name an embedding. It does not show that the engine implements its mechanics.', '']
    if facts.get('zero_weight_variants') is not None:
        lines += ['## Generator port', '', 'Every set the generator can make is in the port\'s list (the weight table is refused '
                  f"otherwise). Port variants it never makes: {len(facts['zero_weight_variants'])}.",
                  *(f'- {row}' for row in facts['zero_weight_variants'][:40]), '']
    if facts.get('snippets'):
        lines += ['## Registration', '', 'Every digest below was measured by this run. Rerun the command on a second clean build '
                  'and compare `registration.json` before merging.', '']
        for path, where, text in facts['snippets']:
            lines += [f'### `{path}`: {where}', '', '```', text, '```', '']
    return '\n'.join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--showdown-root', required=True, type=Path, help='the built snapshot checkout')
    parser.add_argument('--mechanics-root', required=True, type=Path, help='the built checkout of the mechanics revision')
    parser.add_argument('--month', required=True, help='YYYY-MM: names the rule set and the format id')
    parser.add_argument('--out', required=True, type=Path, help='a new folder')
    parser.add_argument('--expect-commit', help='refuse a checkout at any other commit')
    parser.add_argument('--mechanics-revision', default=mechanics_revision.DECLARABLE[-1])
    parser.add_argument('--rules', help='the generator rules version of a teams.ts no registered pin has')
    parser.add_argument('--accept-zero-weight-variants', type=int, metavar='N',
                        help='accept exactly N port variants the generator never makes')
    parser.add_argument('--tables', type=Path, help='reuse the three tables of an earlier run instead of generating them')
    parser.add_argument('--seeds', type=int, default=16)
    parser.add_argument('--sets-per-seed', type=int, default=4_000_000)
    parser.add_argument('--jobs', type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument('--node', default='node')
    return parser


def _examine(args, facts) -> None:
    """Fill ``facts`` in order, cheap checks first. Raises on the first refusal; what was measured before it is kept."""
    from pokezero.randbat import Gen3RandbatSource
    root, mechanics = args.showdown_root.resolve(strict=True), args.mechanics_root.resolve(strict=True)
    node, revision = args.node, args.mechanics_revision
    if args.seeds < 1 or args.sets_per_seed < 1 or args.jobs < 1:
        raise SnapshotError('seeds, sets per seed and jobs are positive')
    snapshot = read_snapshot(root, expected_commit=args.expect_commit, node=node)
    facts['snapshot'] = dict(vars(snapshot))
    check_month(args.month, snapshot.committed)
    check_mechanics(mechanics, revision, node=node)
    shared = shared_vocab.load_shared_gen3_vocabulary(mechanics, format_ids=(facts['format_id'],))
    if snapshot.pin_name in set_source.LINEAGES and set_source.lineage(snapshot.pin_name) and (
            ST.search_table_pin(snapshot.pin_name).showdown_commit == snapshot.commit):
        set_source.check_registry()
        rulesets.of(snapshot.pin_name, revision)
        set_source.load(snapshot.pin_name, set_source_root=root, mechanics_root=mechanics, k1_tables=True, node=node,
                        shared_vocabulary=shared)
        facts.update(status='ALREADY REGISTERED', reason=f"Every table was rebuilt and equals the lineage of '{snapshot.pin_name}'.")
        return
    check_new(snapshot)
    rules, why = choose_rules(snapshot, args.rules)
    facts['rules'] = [rules, why]
    dex = set_source._fresh_dex(mechanics, node=node)
    with tempfile.TemporaryDirectory(prefix='snapshot-source-') as cache:
        source = Gen3RandbatSource.from_showdown_root(root, rules=rules, cache_dir=cache, node=node)
    facts['compatibility'] = audit = audit_names(names_of(source, dex), shared)
    if audit['refused']:
        raise SnapshotError(f"the snapshot deals {len(audit['refused'])} names the shared vocabulary refuses")
    data = args.out / 'data'
    data.mkdir()
    if args.tables is None:
        tables = generate_tables(root, snapshot, source, data, sets_per_seed=args.sets_per_seed,
                                 seeds=default_seeds(snapshot.commit, args.seeds), jobs=args.jobs, node=node)
    else:
        tables = {kind: data / name.format(snapshot.short) for kind, name in TABLE_FILES.items()}
        for path in tables.values():
            shutil.copyfile(args.tables / path.name, path)
    proven = why.startswith('teams.ts is byte-identical')
    accepted = args.accept_zero_weight_variants if proven or args.accept_zero_weight_variants is not None else 0
    authored = author(snapshot, source, tables, name=snapshot.pin_name, lineage=f'randbat-{snapshot.short}-1', rules=rules,
                      showdown_root=root, mechanics_root=mechanics, dex=dex, node=node, accepted_zero_weight=accepted)
    facts['zero_weight_variants'] = authored.zero_weight
    set_source._shared_vocabularies(authored.record, authored.parts, shared, dex)   # names and label axes, as load admits them
    ruleset, canonical, digest = ruleset_record(args.month, snapshot.pin_name, revision)
    check_registration(authored, ruleset, digest)
    if read_snapshot(root, node=node) != snapshot:
        raise SnapshotError('the snapshot checkout changed during the run')
    facts.update(status='READY FOR REVIEW', pin=authored.pin.identity(), lineage=authored.record.identity(),
                 lineage_sha256=authored.record.sha256, ruleset=json.loads(canonical), ruleset_sha256=digest,
                 tables={kind: dict(file=Path(path).name, sha256=sha) for kind, (path, sha) in authored.pack.items()},
                 snippets=snippets(authored, ruleset, canonical, digest))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True)   # a new folder: never an earlier run's
    facts = dict(schema=SCHEMA, status='REFUSED', month=args.month, format_id=f'gen3-{args.month}',
                 mechanics_revision=args.mechanics_revision)
    try:
        _examine(args, facts)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f'REFUSED: {error}', file=sys.stderr)
        reason = str(error)
        for path, label in ((args.showdown_root, 'SNAPSHOT'), (args.mechanics_root, 'MECHANICS'), (args.out, 'OUT')):
            for spelling in {str(path.resolve()), str(path)} - {'.'}:
                reason = reason.replace(spelling, label)
        facts['reason'] = reason
    _write_json(args.out / 'registration.json', facts)
    (args.out / 'REPORT.md').write_text(report_text(facts), encoding='utf-8')
    print(f"{facts['status']}: {args.out / 'REPORT.md'}")
    return 2 if facts['status'] == 'REFUSED' else 0


if __name__ == '__main__':
    sys.exit(main())
