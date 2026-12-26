#!/usr/bin/env python3
"""The monthly Gen 3 metas of a cross-meta run, and the steps from their commits to its plan recipe.

    python tools/monthly_metas.py check                       # every month, and what still blocks it
    python tools/monthly_metas.py probe --showdown-clone DIR  # full commits, and months with the same teams.ts (git only)
    python tools/monthly_metas.py commits                     # "pin commit" of each checkout to build
    python tools/monthly_metas.py register 2026-06 --checkouts DIR --mechanics-root PIN --out DIR
    python tools/monthly_metas.py jobs DRAFT.json --checkouts DIR --pools DIR --out DIR [--exclude NAME ...]
    python tools/monthly_metas.py recipe DRAFT.json --checkouts DIR --pools DIR --out RECIPE.json [--exclude NAME ...]

``gen3_monthly_metas.json`` maps each month to its Showdown commit, generator rules version and relative weight. This tool
checks it and drives the tools that do the work: ``register_set_source_snapshot.py``, ``build_pool_segments.py`` and
``build_multimeta_plan.py``. It registers nothing and draws no team itself.

A month is never dropped silently. ``jobs`` and ``recipe`` refuse while a month is blocked, unless ``--exclude`` names it.
Months served by one commit are one format with their weights added, because a mixture names a set source once.

DRAFT.json is a plan recipe whose ``trunk.formats`` is an empty list. A checkout is the folder ``CHECKOUTS/<pin>`` and a
pool is written to ``POOLS/<pin>``. ``docs/set_source.md`` ("Monthly metas") has the whole sequence. Only ``jobs`` and
``recipe`` import the package; the rest needs the standard library and git.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from math import gcd
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
for _path in (str(REPO), str(REPO / 'src')):
    if _path not in sys.path:
        sys.path.insert(0, _path)
for _path in (str(REPO / 'scripts'), str(REPO / 'tools')):   # single modules; they shadow nothing
    if _path not in sys.path:
        sys.path.append(_path)

import gen3_generator_items_table as items_table  # noqa: E402

SCHEMA = 'pokezero.monthly_metas.v1'
MANIFEST = Path(__file__).with_name('gen3_monthly_metas.json')
MONTHS = tuple(f'{2025 + index // 12}-{index % 12 + 1:02d}' for index in range(9, 24))   # 2025-10 .. 2026-12
MONTH_KEYS = ('name', 'commit', 'commit_date', 'rules', 'weight')
CHAMPION = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'   # mechanics_revision.champion_revision(): the default set source
WEIGHT_TOTAL = 10_000                                   # build_multimeta_plan.WEIGHT_TOTAL
TEAMS_PER_ROUND = 40_000                                # two teams per game of a 20,000-game round
GENERATOR = 'data/random-battles/gen3/teams.ts'
SETS = 'data/random-battles/gen3/sets.json'


class MetaError(ValueError):
    """Every refusal of this tool's own checks."""


@dataclass(frozen=True)
class Month:
    name: str
    commit: str
    commit_date: str
    rules: str
    weight: int

    @property
    def month(self) -> str:
        return self.name.removeprefix('gen3rb-')

    @property
    def pin(self) -> str:
        """The set-source name register_set_source_snapshot gives this commit."""
        return f'sets-{self.commit[:8]}'


@dataclass(frozen=True)
class Format:
    """One format of the mixture: one commit, whichever months it served."""
    format_id: str
    set_source: str
    commit: str
    rules: str
    weight: int
    months: tuple[str, ...]


# ------------------------------------------------------------------------------------------------------ the manifest

def rule_versions() -> tuple[str, ...]:
    """The rules versions randbat.py ports, read from its text: importing the package needs more than the standard library."""
    text = (REPO / 'src/pokezero/randbat.py').read_text(encoding='utf-8')
    found = tuple(re.findall(r'^GEN3_RULES_[0-9A-F]{8} = "([0-9a-f]{8})"$', text, re.M))
    if not found:
        raise MetaError('randbat.py names no generator rules version')
    return found


def in_force(table, month) -> dict | None:
    """The table's last version dated in or before ``month``; None for a month older than the table. Entries of one day
    keep the table's order."""
    dated = [entry for entry in table.values() if entry['commit_date'][:7] <= month]
    return sorted(dated, key=lambda entry: entry['commit_date'])[-1] if dated else None


def _exact(value, keys, what) -> None:
    if type(value) is not dict or set(value) != set(keys):
        raise MetaError(f'{what} has exactly the keys {sorted(keys)}')


def _check_month(item, table, versions) -> None:
    if type(item.commit) is not str or not re.fullmatch('[0-9a-f]{40}', item.commit):
        raise MetaError(f'{item.name}: commit is 40 lowercase hex digits')
    if item.rules not in versions:
        raise MetaError(f'{item.name}: unknown generator rules {item.rules!r} (ported: {", ".join(versions)})')
    named = [version for version in versions if item.commit.startswith(version)]
    if named and item.rules != named[0]:
        raise MetaError(f'{item.name}: its commit is the one rules {named[0]!r} port, not {item.rules!r}')
    if type(item.weight) is not int or item.weight < 1:
        raise MetaError(f'{item.name}: weight is a positive int')
    served = in_force(table, item.month)
    if served is None:
        # The generator items table starts in November 2025.
        if item.month != '2025-10':
            raise MetaError(f'{item.name}: missing generator table entry')
        expected = ('b1192c40e5d1ff87605d742fb3e22e30fa489e57', '2025-10-01')
    else:
        expected = (served['showdown_commit'], served['commit_date'])
    if (item.commit, item.commit_date) != expected:
        raise MetaError(f'{item.name}: the version in force was {expected[0]} of {expected[1]}, '
                        f'not {item.commit} of {item.commit_date}')


def check_manifest(document, table, versions) -> tuple[Month, ...]:
    _exact(document, ('schema', 'selection', 'months'), 'the manifest')
    if document['schema'] != SCHEMA:
        raise MetaError(f'the manifest schema is {SCHEMA!r}')
    rows = document['months']
    if type(rows) is not list:
        raise MetaError('months is a list')
    for row in rows:
        _exact(row, MONTH_KEYS, 'a month')
    if [row['name'] for row in rows] != [f'gen3rb-{month}' for month in MONTHS]:
        raise MetaError(f'the manifest lists gen3rb-{MONTHS[0]} to gen3rb-{MONTHS[-1]}, each once and in order')
    months, rules = tuple(Month(**row) for row in rows), {}
    for item in months:
        _check_month(item, table, versions)
        if rules.setdefault(item.commit, item.rules) != item.rules:
            raise MetaError(f'{item.name}: another month of the same commit has other rules')
    return months


def load(path=MANIFEST) -> tuple[Month, ...]:
    return check_manifest(json.loads(Path(path).read_text(encoding='utf-8')), items_table.load_table(), rule_versions())


def blocker(item) -> str | None:
    """Why a month cannot be in a mixture yet."""
    if item.commit == CHAMPION:
        return 'it is the default set source, which a mixture never declares (set_source_mixture.MixtureFormat)'
    return None


# ------------------------------------------------------------------------------------------------------- the mixture

def normalise(weights, total=WEIGHT_TOTAL) -> list[int]:
    """Integer weights with the given ratios that add up to ``total`` (largest remainder; a tie goes to the earlier)."""
    whole = sum(weights)
    shares = [divmod(weight * total, whole) for weight in weights]
    result = [share for share, _ in shares]
    for index in sorted(range(len(shares)), key=lambda i: -shares[i][1])[:total - sum(result)]:
        result[index] += 1
    if min(result) < 1:
        raise MetaError(f'a format weight rounds to nothing out of {total}')
    return result


def mix(months, excluded=(), *, normalize=True) -> list[Format]:
    """The formats of the months not excluded. Refuses while one of them is blocked, naming every one."""
    unknown = sorted(set(excluded) - {item.name for item in months})
    if unknown:
        raise MetaError(f'--exclude names no month of the manifest: {unknown}')
    chosen = [item for item in months if item.name not in excluded]
    blocked = [f'{item.name}: {reason}' for item in chosen if (reason := blocker(item))]
    if blocked:
        raise MetaError('blocked months (resolve them, or name each with --exclude):\n  ' + '\n  '.join(blocked))
    groups, first = {}, {}
    for item in months:
        first.setdefault(item.commit, item.month)   # the id does not depend on what is excluded
    for item in chosen:
        groups.setdefault(item.commit, []).append(item)
    if len(groups) < 2:
        raise MetaError('a mixture needs at least two formats')
    weights = [sum(item.weight for item in group) for group in groups.values()]
    if normalize:
        weights = normalise(weights)
    return [Format(f'gen3-{first[commit]}', group[0].pin, commit, group[0].rules, weight, tuple(item.name for item in group))
            for (commit, group), weight in zip(groups.items(), weights)]


def require_registered(formats, pins) -> None:
    """Every format is a registered search-table pin of the manifest's commit and rules version."""
    for item in formats:
        pin = pins.get(item.set_source)
        if pin is None:
            raise MetaError(f'{item.months[0]}: {item.set_source} is not registered; run register and merge its report')
        if (pin.showdown_commit, pin.rules) != (item.commit, item.rules):
            raise MetaError(f'{item.months[0]}: {item.set_source} is registered with commit {pin.showdown_commit} and rules '
                            f'{pin.rules!r}, not {item.commit} and {item.rules!r}')


# --------------------------------------------------------------------------------------------------------- the pools

def segment_sizes(games, formats, *, bytes_per_team, limit) -> dict[str, int]:
    """The largest equal segments of whole rounds that hold the run's teams and fit in memory, one per format at once."""
    rounds, rest = divmod(2 * games, TEAMS_PER_ROUND)
    if rest or rounds < 1:
        raise MetaError('games is a whole number of 20,000-game rounds')
    most = limit // (bytes_per_team * formats * TEAMS_PER_ROUND)
    if most < 1:
        raise MetaError(f'{formats} formats do not fit in memory at one round each')
    each = max(size for size in range(1, min(most, rounds) + 1) if rounds % size == 0)
    # Shards of 200,000 teams where the segment allows it.
    return dict(segments=rounds // each, segment_teams=each * TEAMS_PER_ROUND, shards_per_segment=each // gcd(each, 5))


def draft_options(recipe, *, packed, smoke_games, format_block_games=None, row_permutation_seed=None):
    """Validate before importing the training package or creating job files."""
    trunk = dict(recipe['trunk'])
    if trunk['formats'] != []:
        raise MetaError('the draft recipe has an empty trunk.formats; this step writes it')
    if smoke_games is not None:
        trunk.update(games=smoke_games, smoke=True)
    if format_block_games is not None:
        trunk['block_games'] = format_block_games
    if 'block_games' in trunk and (type(trunk['block_games']) is not int or trunk['block_games'] <= 0):
        raise MetaError('trunk.block_games must be a positive integer')
    if 'block_games' in trunk and trunk['addresses']['stream_start'] % trunk['block_games']:
        print('WARNING: stream_start is not a multiple of block_games. Rank shards of that size will span '
              'two blocks.', file=sys.stderr)
    if packed:
        trunk['pool_addressing'] = 'packed'
    if trunk.get('pool_addressing', 'global') not in ('global', 'packed'):
        raise MetaError('trunk.pool_addressing is global or packed')
    smoke, games = trunk.get('smoke', False), trunk['games']
    if type(smoke) is not bool or smoke and recipe.get('specialize') is not None:
        raise MetaError('smoke is a boolean and a smoke run cannot specialize')
    allowed = (40_000, 60_000, 80_000, 100_000) if smoke else (
        100_000_000, 120_000_000, 135_000_000, 150_000_000, 200_000_000)
    if type(games) is not int or games not in allowed:
        raise MetaError(f'trunk.games must be one of {allowed} (smoke={smoke})')
    if row_permutation_seed is not None:
        trunk['row_permutation_seed'] = row_permutation_seed
    if any(k in trunk for k in ('block_games', 'row_permutation_seed', 'lr_trunk', 'continuous_schedule', 'checkpoint_retention')):
        from pokezero.multimeta_trunk import STAGE_A_SEED, trunk_options
        if format_block_games is not None:
            trunk.setdefault('row_permutation_seed', STAGE_A_SEED)
        try:
            controls = trunk_options(trunk, recipe.get('launch', {}))
        except ValueError as error:
            raise MetaError(str(error)) from error
        if 'row_permutation_seed' in controls:
            trunk['row_permutation_seed'] = controls['row_permutation_seed']
    return dict(recipe, trunk=trunk)


def packed_sizes(offsets, *, bytes_per_team, limit):
    """Group whole rounds greedily within each format's resident memory allowance."""
    cap = limit // (bytes_per_team * len(offsets[0]))
    for column in zip(*offsets):
        sizes, start = [], 0
        for previous, end in zip(column, column[1:]):
            if end - previous > cap:
                raise MetaError('a packed round exceeds the per-format memory budget')
            if end - start > cap:
                sizes.append(previous - start)
                start = previous
        if column[-1] == 0:
            yield dict(segments=0, segment_teams=[], shards_per_segment=1)
            continue
        sizes.append(column[-1] - start)
        shards = min(min(sizes), (max(sizes) + 199_999) // 200_000)
        yield dict(segments=len(sizes), segment_teams=sizes, shards_per_segment=shards)


def job(recipe, item, sizes, *, schema, checkouts, pools, seed_start) -> dict:
    """The build_pool_segments job of one format, with zero-based rows for packed pools."""
    trunk = recipe['trunk']
    return dict(schema=schema, set_source=item.set_source, snapshot_root=str(checkouts / item.set_source),
                showdown=recipe['runtime']['showdown'], row_start=0 if trunk.get('pool_addressing') == 'packed' else trunk['addresses']['team_start'],
                seed_start=seed_start, out=str(pools / item.set_source), **sizes)


def fill(recipe, formats, *, checkouts, pools) -> dict:
    """The draft recipe with its trunk formats, each on its finished segment manifest."""
    if recipe['trunk']['formats'] != []:
        raise MetaError('the draft recipe has an empty trunk.formats; this step writes it')
    rows = []
    for item in formats:
        path = pools / item.set_source / 'manifest.json'
        if not path.is_file():
            raise MetaError(f'{item.months[0]}: the pool of {item.set_source} has no manifest.json yet')
        rows.append(dict(format_id=item.format_id, set_source=item.set_source, root=str(checkouts / item.set_source),
                         weight=item.weight,
                         pool_segments=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
    return dict(recipe, trunk=dict(recipe['trunk'], formats=rows))


# ------------------------------------------------------------------------------------------------------- the commits

def git(clone, *args) -> str:
    done = subprocess.run(['git', '-C', str(clone), *args], capture_output=True, text=True, timeout=300,
                          env=dict(os.environ, TZ='UTC'))
    if done.returncode:
        raise MetaError(f'git {args[0]} {args[-1]} failed in the Showdown clone')
    return done.stdout.strip()


def compare(months, files) -> dict[str, dict]:
    """Check profiles against equal teams.ts blobs and report repeats of the generator or both files."""
    generators, dealt, found = {}, {}, {}
    for item in months:
        generator = generators.setdefault(files[item.name][0], item)
        if generator.rules != item.rules:
            raise MetaError(f'{item.name}: its teams.ts is that of {generator.name} with rules {generator.rules!r}, '
                            f'not {item.rules!r}')
        first = dealt.setdefault(files[item.name], item)
        found[item.name] = dict(rules=item.rules, same_teams_ts_as=None if generator is item else generator.name,
                                same_sets_as=None if first.commit == item.commit else first.name)
    return found


def probe(months, clone) -> list[dict]:
    """Every month's full commit and date, and what its generator files prove. Reads git objects only: nothing is built."""
    commits, files = {}, {}
    for item in months:
        commits[item.name] = full = git(clone, 'rev-parse', '--verify', f'{item.commit}^{{commit}}')
        if full != item.commit:
            raise MetaError(f'{item.name}: {item.commit} is not a commit of the clone')
        files[item.name] = tuple(git(clone, 'rev-parse', '--verify', f'{full}:{name}') for name in (GENERATOR, SETS))
    found = compare(months, files)
    return [dict(name=item.name, commit=commits[item.name], **found[item.name],
                 commit_date=item.commit_date,
                 committer_date_utc=git(clone, 'show', '-s', '--date=format-local:%Y-%m-%d', '--format=%cd', commits[item.name]))
            for item in months]


def registrable(months) -> list[Month]:
    """The first month of every commit that can have a pin."""
    first = {}
    for item in months:
        if item.commit != CHAMPION:
            first.setdefault(item.commit, item)
    return list(first.values())


def register_argv(months, month, *, checkouts, mechanics_root, out) -> list[str]:
    """The registration command with the audited rules for this snapshot."""
    item = next((item for item in months if item.month == month), None)
    if item is None:
        raise MetaError(f'the manifest has no month {month!r}')
    if item not in registrable(months):
        first = next(other for other in months if other.commit == item.commit)
        raise MetaError(f'{item.name}: ' + (blocker(item) if first is item else f'use the shared commit of {first.name}'))
    argv = [sys.executable, str(REPO / 'tools/register_set_source_snapshot.py'), '--showdown-root', str(checkouts / item.pin),
            '--mechanics-root', str(mechanics_root), '--month', item.month, '--expect-commit', item.commit, '--out', str(out)]
    return [*argv, '--rules', item.rules]


# ------------------------------------------------------------------------------------------------------------- main

def _write_new(path, value) -> None:
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=1) + '\n')


def _formats(args, months, trunk) -> list[Format]:
    from pokezero.search_tables import SEARCH_TABLE_PINS
    formats = mix(months, args.exclude, normalize='block_games' not in trunk)
    require_registered(formats, SEARCH_TABLE_PINS)
    return formats


def _packed_offsets(trunk, formats):
    from pokezero.mixture_schedule import prefixes
    start, count = trunk['addresses']['stream_start'], TEAMS_PER_ROUND // 2
    ranges = tuple((start + n, count) for n in range(0, trunk['games'], count))
    return prefixes(trunk['sampling_seed'], tuple(item.weight for item in formats), ranges, trunk.get('block_games'))


def write_jobs(args, months) -> None:
    recipe = draft_options(json.loads(args.draft.read_bytes()), packed=args.packed, smoke_games=args.smoke_games,
                           format_block_games=getattr(args, 'format_block_games', None),
                           row_permutation_seed=getattr(args, 'row_permutation_seed', None))
    import build_pool_segments as builder
    formats, trunk = _formats(args, months, recipe['trunk']), recipe['trunk']
    memory = dict(bytes_per_team=builder.pool_segments.RESIDENT_BYTES_PER_TEAM,
                  limit=builder.pool_segments.RESIDENT_LIMIT_BYTES)
    if trunk.get('pool_addressing') == 'packed':
        offsets = _packed_offsets(trunk, formats)
        plans = packed_sizes(offsets, **memory)
    else:
        plans = [segment_sizes(trunk['games'], len(formats), **memory)] * len(formats)
    jobs = {item.set_source: builder.check_job(job(recipe, item, sizes, schema=builder.SCHEMA, checkouts=args.checkouts,
                                                   pools=args.pools, seed_start=args.seed_start))
            for item, sizes in zip(formats, plans, strict=True)}
    args.out.mkdir(parents=True)
    for name, document in jobs.items():
        _write_new(args.out / f'{name}.json', document)
        if not document['segments']:
            print(f'{name}: 0 teams, run manifest only to prepare the anchor')
            continue
        sizes = document['segment_teams']
        total = sum(sizes) if type(sizes) is list else sizes * document['segments']
        print(f"{name}: {total} teams, shards 0..{document['segments'] * document['shards_per_segment'] - 1}, "
              f"segments 0..{document['segments'] - 1}")


def write_recipe(args, months) -> None:
    recipe = draft_options(json.loads(args.draft.read_bytes()), packed=args.packed, smoke_games=args.smoke_games,
                           format_block_games=getattr(args, 'format_block_games', None),
                           row_permutation_seed=getattr(args, 'row_permutation_seed', None))
    formats = _formats(args, months, recipe['trunk'])
    trunk = recipe['trunk']
    if 'block_games' in trunk and trunk.get('pool_addressing') == 'packed':
        trunk['format_team_counts'] = dict(zip((f.format_id for f in formats), _packed_offsets(trunk, formats)[-1]))
    _write_new(args.out, fill(recipe, formats, checkouts=args.checkouts, pools=args.pools))
    for item in formats:
        print(f"{item.format_id}\t{item.set_source}\t{item.weight}\t{','.join(item.months)}")


def build_parser():
    def absolute(text):
        return Path(text).resolve()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest='step', required=True)
    steps.add_parser('check')
    steps.add_parser('commits')
    step = steps.add_parser('probe')
    step.add_argument('--showdown-clone', required=True, type=absolute, help='any clone with the commits; nothing is built')
    step = steps.add_parser('register')
    step.add_argument('month', help='YYYY-MM')
    step.add_argument('--checkouts', required=True, type=absolute)
    step.add_argument('--mechanics-root', required=True, type=absolute)
    step.add_argument('--out', required=True, type=absolute, help='a new folder')
    for name in ('jobs', 'recipe'):
        step = steps.add_parser(name)
        step.add_argument('draft', type=Path, help='a plan recipe with an empty trunk.formats')
        step.add_argument('--checkouts', required=True, type=absolute)
        step.add_argument('--pools', required=True, type=absolute)
        step.add_argument('--out', required=True, type=absolute, help='a new folder (jobs) or file (recipe)')
        step.add_argument('--format-block-games', type=int, metavar='N',
                          help='assign each absolute block of N streams by smooth weighted round robin')
        step.add_argument('--packed', action='store_true', help='use exact format-local segment rows')
        step.add_argument('--smoke-games', type=int, help='declare a smoke trunk of 2 to 5 whole rounds')
        step.add_argument('--row-permutation-seed', type=int, help='global learner shuffle (block default 1582026)')
        step.add_argument('--exclude', action='append', default=[], metavar='NAME', help='leave out one month, by name')
        if name == 'jobs':
            step.add_argument('--seed-start', type=int, default=0, help='the first team seed of every format')
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        months = load()
        if args.step == 'check':
            for item in months:
                print(f"{item.name}\t{item.commit}\t{item.commit_date}\t{item.rules}\t{item.weight}\t"
                      f"{blocker(item) or 'eligible for mixture'}")
        elif args.step == 'commits':
            for item in registrable(months):
                print(item.pin, item.commit)
        elif args.step == 'probe':
            for row in probe(months, args.showdown_clone):
                print(json.dumps(row, sort_keys=True))
        elif args.step == 'register':
            return subprocess.run(register_argv(months, args.month, checkouts=args.checkouts, mechanics_root=args.mechanics_root,
                                                out=args.out)).returncode
        else:
            (write_jobs if args.step == 'jobs' else write_recipe)(args, months)
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        print(f'REFUSED: {type(error).__name__}: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
