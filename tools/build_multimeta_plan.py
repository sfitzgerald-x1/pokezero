#!/usr/bin/env python3
"""Build and check the declarations of a cross-meta run from registered set sources.

    python tools/build_multimeta_plan.py RECIPE.json --out DIR

One JSON recipe gives the WSD or continuous power trunk over several monthly formats and, once its set source is registered, the
``--fork-mode specialize`` run onto the newest format. ``docs/set_source.md`` ("Cross-meta plans") has an example. The
command writes a new folder: the shared vocabulary, a declaration and a runtime document per run, and ``launch.json`` with
the launcher arguments. Recipe v3 runs the fused learner through gpu_engine.v2_distributed on four ranks.
The worker deadline defaults to one day and can be set with --timeout-seconds. Nothing is launched.

Everything is refused before a file is written, or the new folder is removed again, unless:

- every format is a registered set source with a registered rule set on the recipe's mechanics revision, and each one's
  tables rebuild from its checkout and fit the one shared vocabulary;
- the trunk uses positive integer weights (legacy draws total 10,000), and it trains both reserved format ids, the only ids a later format is shown as;
- a run's pools are the same size, reach its last team, and were drawn by their set source's generator; or, for a run too
  long to hold them, each format names a segment manifest (``pool_segments``, from ``tools/build_pool_segments.py``) that
  covers every required global or packed row, keeps each batch inside one file and fits the memory limit, and whose files are all read back;
- a plain pool states its contiguous seed range, and that range is the one its rows record;
- the specialize run draws no team seed of a set source it shares with the trunk;
- the specialize run reuses no trunk game, team or seed, and its length and learning-rate floor are supported;
- the worker's own readers and the launcher's own argument parser accept the result.

``specialize`` is null until the new format is registered. A digest that does not exist yet (the parent checkpoint's) is
null in the recipe, and that launch is listed as unresolved, never filled in.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, replace
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[1]
for _path in (str(REPO), str(REPO / 'src')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from pokezero import mixture_runtime, rulesets, set_source, set_source_mixture as mixtures  # noqa: E402
from pokezero import shared_gen3_vocab as shared_vocab, v5_phasec as phase, v5_run, v5_worker  # noqa: E402
from pokezero.v2_campaign_schedule import LR_TRUNK, tail_floor  # noqa: E402
from pokezero.v2_fused_state import (SPECIALIZE_CHOICES, check_runtime_matmul, declaration_identity,  # noqa: E402
                                     verify_disjoint_campaign_addresses)
from pokezero.v2_lr_start import scaled_peak_rate  # noqa: E402
from pokezero.mixture_schedule import CHILD_STREAM_ALIGNMENT
from pokezero.multimeta_trunk import check_plan_controls, check_seed, trunk_options
from pokezero.opponent_pool import DIVERSE_32_8R_16A_8F, FrozenAncestors, FrozenOutsider, OpponentPool  # noqa: E402

SCHEMA = 'pokezero.multimeta_plan_recipe.v1'
CALC_SCHEMA = 'pokezero.multimeta_plan_recipe.v3'
LAW_SCHEMA = 'pokezero.multimeta_plan_recipe.v2'
WEIGHT_TOTAL = 10_000            # trunk weights are parts of 10,000, like the two format-id rates
ARM, REPLICATE = 'B', 0
RECIPE_KEYS = ('schema', 'mechanics_revision', 'control_inventory', 'runtime', 'model', 'options', 'launch', 'trunk',
               'specialize')
RUNTIME_KEYS = ('source_commit', 'showdown', 'versions', 'memory_policy', 'precision_policy')
OPTION_KEYS = ('self_moves', 'train_both_seats', 'historical_anchor_slots', 'learner_matmul_precision')
LAUNCH_KEYS = ('recipe', 'lr_scaling', 'lr_warmup_updates')
ADDRESS_KEYS = ('stream_start', 'team_start', 'identity_seed_start', 'constructor_seed_start', 'sampling_seed_start',
                'gender_seed', 'gender_domain', 'gender_root_start')
RUN_KEYS = ('run_id', 'games', 'out', 'selection_seed', 'sampling_seed', 'unknown_per_10000', 'addresses')
TRUNK_KEYS = (*RUN_KEYS, 'live_per_10000', 'formats')
SPECIALIZE_KEYS = (*RUN_KEYS, 'parent', 'optimizer', 'lr_schedule', 'tail_end_lr')
HISTORY_KEYS = ('historical_anchor_slots', 'historical_window', 'historical_fraction', 'opponent_pool')
RATE_KEYS = ('unknown_per_10000', 'live_per_10000')
MEMBER_KEYS = mixture_runtime.FORMAT_KEYS


class PlanError(ValueError):
    """Every refusal of this tool's own checks."""


def member_keys(member) -> tuple:
    """The keys of a format record: with a pool and its gender policy, or with a segment manifest."""
    segmented = type(member) is dict and mixture_runtime.SEGMENTS_KEY in member
    return mixture_runtime.SEGMENTED_KEYS if segmented else MEMBER_KEYS


def _exact(value, keys, what):
    if type(value) is not dict or set(value) != set(keys):
        found = set(value) if type(value) is dict else set()
        raise PlanError(f'{what} has exactly {sorted(keys)} (missing {sorted(set(keys) - found)}, unexpected '
                        f'{sorted(found - set(keys))})')
    return value


def child_members(child):
    return child['formats'] if 'formats' in child else [child['format']]


def check_packed_child(child, trunk):
    optional = [key for key in (*HISTORY_KEYS, 'source_commit', 'frozen_outsiders', 'frozen_ancestors',
                                'format_team_counts', 'live_per_10000',
                                'row_permutation_seed') if key in child]
    _exact(child, (*SPECIALIZE_KEYS, 'formats', 'pool_addressing', 'block_games',
                   *optional), 'specialize')
    if child['pool_addressing'] != 'packed' or type(child['block_games']) is not int or child['block_games'] != 5000:
        raise PlanError('specialize.formats needs packed addressing and block_games=5000')
    if child['optimizer'] != 'carry' or child['lr_schedule'] != 'carry':
        raise PlanError('packed specialize requires carry optimizer and lr_schedule')
    check_seed(child.get('row_permutation_seed', trunk.get('row_permutation_seed')))
    if ('opponent_pool' in child) != ('frozen_outsiders' in child):
        raise PlanError('specialize: opponent_pool and frozen_outsiders are required together')
    if 'opponent_pool' in child:
        if 'frozen_ancestors' in child or OpponentPool.from_metadata(child['opponent_pool']).frozen_ancestors:
            raise PlanError('specialize: frozen_ancestors excludes an outsider directory')
        v5_worker._absolute(child['frozen_outsiders'])
    members = child['formats']
    if type(members) is not list or len(members) < 2:
        raise PlanError('specialize.formats needs a target followed by replay formats')
    parent_ids = {m['format_id'] for m in trunk['formats']}
    sources = set()
    for index, member in enumerate(members):
        rates = RATE_KEYS if type(member) is dict and any(k in member for k in RATE_KEYS) else ()
        _exact(member, (*mixture_runtime.SEGMENTED_KEYS, 'weight', *rates), 'a specialize format')
        if rates and any(type(member[k]) is not int for k in rates):
            raise PlanError('specialize: member rates must be integers')
        if member['set_source'] in sources:
            raise PlanError('specialize: repeated set source')
        sources.add(member['set_source'])
        if index and member['format_id'] not in parent_ids:
            raise PlanError('specialize: replay formats must belong to the trunk')


def check_recipe(recipe) -> dict:
    """The recipe's exact keys and choices. Values with an owner elsewhere are checked by that owner's code below."""
    _exact(recipe, RECIPE_KEYS, 'the recipe')
    if recipe['schema'] not in (SCHEMA, LAW_SCHEMA, CALC_SCHEMA):
        raise PlanError(f'the recipe schema is {SCHEMA!r}')
    _exact(recipe['runtime'], RUNTIME_KEYS, 'runtime')
    calc = recipe['schema'] == CALC_SCHEMA
    _exact(recipe['model'], ('layers', 'expert_width', 'dropout') if calc else ('layers', 'expert_width'), 'model')
    if recipe['schema'] in (LAW_SCHEMA, CALC_SCHEMA):
        extra = ('v5_calc', 'native_embedding_backward', 'learner_token_backward') if calc else ()
        options = _exact(recipe['options'], (*OPTION_KEYS, 'set_posterior_law', *extra), 'options')
        if calc:
            from pokezero.mixture_layers import check_calc_recipe
            try:
                check_calc_recipe(recipe)
            except ValueError as error:
                raise PlanError(str(error)) from error
        if (type(options['set_posterior_law']) is not int or options['set_posterior_law'] != 3
                or options['self_moves'] is not True):
            raise PlanError('mixture law requires set_posterior_law=3 and self_moves=true')
    else:
        _exact(recipe['options'], OPTION_KEYS, 'options')
    _exact(recipe['launch'], LAUNCH_KEYS, 'launch')
    if type(recipe['launch']['lr_warmup_updates']) is not int or recipe['launch']['lr_warmup_updates'] <= 0:
        raise PlanError('launch: a trunk needs a positive number of warmup updates')
    trunk = recipe['trunk']
    optional = tuple(k for k in ('smoke', 'pool_addressing', 'block_games', 'format_team_counts',
                                 'lr_trunk', 'continuous_schedule', 'row_permutation_seed', 'checkpoint_retention')
                     if type(trunk) is dict and k in trunk)
    _exact(trunk, (*TRUNK_KEYS, *optional), 'trunk')
    if 'block_games' in trunk and (type(trunk['block_games']) is not int or trunk['block_games'] <= 0):
        raise PlanError('trunk: block_games must be a positive integer')
    if 'format_team_counts' in trunk and trunk.get('pool_addressing') != 'packed':
        raise PlanError('trunk: format_team_counts requires packed addressing')
    smoke = trunk.get('smoke', False)
    if type(smoke) is not bool or smoke and recipe['specialize'] is not None:
        raise PlanError('trunk: smoke is a boolean and a smoke run cannot specialize')
    if trunk.get('pool_addressing', 'global') not in ('global', 'packed'):
        raise PlanError('trunk: pool_addressing is global or packed')
    if type(trunk['formats']) is not list or len(trunk['formats']) < 2:
        raise PlanError('trunk: a cross-meta trunk needs at least two registered formats')
    for member in trunk['formats']:
        _exact(member, (*member_keys(member), 'weight'), 'a trunk format')
    if not mixture_runtime.is_segmented(trunk['formats']) and trunk.get('pool_addressing') == 'packed':
        raise PlanError('packed addressing requires segment manifests')
    runs = [('trunk', trunk)]
    child = recipe['specialize']
    if child is not None:
        if type(child) is dict and 'formats' in child:
            check_packed_child(child, trunk)
        else:
            optional = ('source_commit',) if type(child) is dict and 'source_commit' in child else ()
            _exact(child, (*SPECIALIZE_KEYS, 'format', *optional), 'specialize')
            _exact(child['format'], member_keys(child['format']), 'the specialize format')
        _exact(child['parent'], ('games', 'checkpoint_sha256'), 'specialize parent')
        if 'formats' in child and child['parent']['checkpoint_sha256'] is not None:
            v5_worker._digest(child['parent']['checkpoint_sha256'])
        if child['optimizer'] not in SPECIALIZE_CHOICES or child['lr_schedule'] not in SPECIALIZE_CHOICES:
            raise PlanError(f'specialize: optimizer and lr_schedule are each one of {SPECIALIZE_CHOICES}')
        if child['run_id'] == trunk['run_id'] or child['out'] == trunk['out']:
            raise PlanError('specialize: it needs its own run id and output folder')
        for target in child_members(child):
            for member in trunk['formats']:
                if (member['format_id'] == target['format_id']) != (member['set_source'] == target['set_source']):
                    raise PlanError('specialize: a format id names one set source in both runs')
        runs.append(('specialize', child))
    for name, run in runs:
        _exact(run['addresses'], ADDRESS_KEYS, f'{name} addresses')
        if type(run['games']) is not int or run['games'] <= 0 or run['games'] % phase.CAMPAIGN_GAMES_PER_ROUND:
            raise PlanError(f'{name}: games is a whole number of {phase.CAMPAIGN_GAMES_PER_ROUND}-game rounds')
        if name == 'specialize' and 'formats' in run and run['addresses']['stream_start'] % CHILD_STREAM_ALIGNMENT:
            raise PlanError(f'specialize: stream_start must be a multiple of {CHILD_STREAM_ALIGNMENT}')
        v5_worker._absolute(run['out'])
    if smoke:
        if not phase.supported_rounds(trunk['games'] // phase.CAMPAIGN_GAMES_PER_ROUND, True):
            raise PlanError('trunk: smoke requires 2 to 5 rounds')
    elif trunk['games'] not in phase.CAMPAIGN_TRUNK_GAMES:
        raise PlanError(f'trunk: a production stable trunk is declared to one of {phase.CAMPAIGN_TRUNK_GAMES} games')
    try:
        trunk_options(trunk, recipe['launch'])
    except ValueError as error:
        raise PlanError(str(error)) from error
    return recipe


# ------------------------------------------------------------------------------------------------------- mixtures

def _mixture(run, members, shared, **rates):
    return mixtures.SetSourceMixture(
        formats=tuple(mixtures.MixtureFormat(member['format_id'], member['set_source'], member['weight'],
                                             *(member.get(k) for k in RATE_KEYS)) for member in members),
        block_games=run.get('block_games'),
        sampling_seed=run['sampling_seed'], category_vocabulary_binding=shared.binding, category_vocab_size=shared.size,
        label_vocabulary_sha256=shared.labels.sha256, condition=True, **rates)


def trunk_mixture(trunk, shared) -> mixtures.SetSourceMixture:
    weights = [member['weight'] for member in trunk['formats']]
    if trunk.get('block_games') is None and (
            any(type(weight) is not int or weight <= 0 for weight in weights) or sum(weights) != WEIGHT_TOTAL):
        raise PlanError(f'trunk: the format weights are positive ints that add up to {WEIGHT_TOTAL} (got {weights})')
    rates = {name: trunk[name] for name in ('unknown_per_10000', 'live_per_10000')}
    if any(type(rate) is not int or rate <= 0 for rate in rates.values()):
        raise PlanError(f'trunk: both format-id rates must be positive ints (got {rates}): a later format is shown only as '
                        f'{mixtures.RESERVED_FORMATS}, so the trunk must train both rows')
    return _mixture(trunk, trunk['formats'], shared, **rates)


def specialize_mixture(child, shared, trunk) -> mixtures.SetSourceMixture:
    """Only rows trained by the parent may reach the child model."""
    unknown = child['unknown_per_10000']
    if type(unknown) is not int or not 0 <= unknown < 10_000:
        raise PlanError('specialize: unknown_per_10000 is an int in 0..9999')
    if 'formats' in child:
        target = _mixture(child, child['formats'], shared, unknown_per_10000=unknown,
                          live_per_10000=child.get('live_per_10000', 0))
        if any(target.rates(item)[1] for item in target.formats[1:]):
            raise PlanError('specialize: replay formats require live_per_10000=0')
    else:
        target = _mixture(child, [dict(child['format'], weight=1)], shared,
                          unknown_per_10000=unknown, live_per_10000=10_000 - unknown)
    untrained = sorted(set(target.conditioning_ids) - set(trunk.conditioning_ids))
    if untrained:
        raise PlanError(f'specialize: the trunk never trains format ids {untrained}')
    if 'formats' in child:
        if set(shared.format_ids) != set(trunk.conditioning_ids):
            raise PlanError('specialize: the shared format rows must be exactly the parent vocabulary')
        target.check_conditioning(shared)
    return target


def check_worlds(mixture, revision, showdown, what) -> None:
    """Every (set source, mechanics) pair is a registered rule set, and the runtime's simulator is that rule set's."""
    for item in mixture.formats:
        world = rulesets.of(item.set_source, revision)
        if world.simulator_compiled_tree_sha256 != showdown['compiled_tree_sha256']:
            raise PlanError(f"{what}: format {item.format_id!r}: the runtime's simulator tree is not that of rule set "
                            f"'{world.name}'")


# ---------------------------------------------------------------------------------------------------------- pools

@dataclass(frozen=True)
class Pool:
    teams: int
    header: dict
    seeds: tuple    # [first, stop) of the seeds its rows record


def read_pool(path) -> Pool:
    """A pool's header, its team count and its seed range, both from the arrays themselves. ``mixture_runtime.metadata``
    hashes the file."""
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        teams, header = len(archive['level']), json.loads(archive['metadata_utf8'].tobytes())
        ledger = archive['seeds'] if 'seeds' in archive.files else None
    if type(header) is not dict or header.get('completed_teams') != teams:
        raise PlanError(f'the pool holds {teams} teams, not the number its header states')
    if ledger is None or ledger.dtype != np.uint32 or ledger.shape != (teams,) or not teams:
        raise PlanError(f'the pool has no seed ledger: one uint32 seed for each of its {teams} teams')
    first, last = int(ledger[0]), int(ledger[-1])
    if last != first + teams - 1 or np.any(np.diff(ledger) != 1):
        raise PlanError('the pool\'s seed ledger is not contiguous: its rows name no one seed range')
    return Pool(teams, header, (first, last + 1))


def pool_seeds(pool, context) -> tuple[int, int]:
    """The [first, stop) seeds of a plain pool, stated by its header and recorded by its rows. Without both there is
    nothing to compare another run's seeds with, so the pool is refused."""
    start, teams = pool.header.get('seed_start'), pool.teams
    if type(start) is not int or start < 0 or type(teams) is not int or teams <= 0 or start + teams > 2 ** 32:
        raise PlanError(f'{context}: its header states no valid seed range (seed_start {start!r}, {teams!r} teams)')
    if tuple(pool.seeds) != (start, start + teams):
        raise PlanError(f'{context}: its header states seeds {start}..{start + teams - 1}, but its rows record '
                        f'{pool.seeds[0]}..{pool.seeds[1] - 1}')
    return start, start + teams


def teams_needed(plan) -> int:
    """One past the last pool row any game of the plan constructs."""
    return max(batch.games.team_start + 2 * len(batch.games) for batches in plan.iterations for batch in batches)


def check_pools(members, pools, needed, showdown, what) -> None:
    from gpu_engine.mechanics_guard import require_pool_engine_mechanics
    sizes = {member['format_id']: pool.teams for member, pool in zip(members, pools, strict=True)}
    if len(set(sizes.values())) != 1:
        raise PlanError(f'{what}: the pools must hold the same number of teams: {sizes}')
    if min(sizes.values()) < needed:
        raise PlanError(f'{what}: the run constructs pool rows up to {needed}, but its pools hold {min(sizes.values())} teams')
    for member, pool in zip(members, pools):
        context = f"{what}: format {member['format_id']!r} pool"
        # The checks the collector makes when it loads the pool (mixture_runtime.prepare_formats and its backend).
        set_source.check_bank_generator(pool.header, member['set_source'], context=context)
        if (pool.header.get('compiled_tree') or {}).get('sha256') != showdown['compiled_tree_sha256']:
            raise PlanError(f"{context}: its rows were not written by the runtime's simulator build")
        require_pool_engine_mechanics(pool.header, context=context)


def check_genders(members, what) -> None:
    for member in members:
        if member['gender_policy'] is None:
            raise PlanError(f"{what}: format {member['format_id']!r} needs its pool's gender policy")
        policy = v5_worker._record(member['gender_policy'])
        if (policy.get('provenance') or {}).get('pool_sha256') != member['constructor_pool']['sha256']:
            raise PlanError(f"{what}: format {member['format_id']!r}: the gender policy belongs to another pool")


def check_segments(members, plan, showdown, what, *, files_of) -> list[dict]:
    """The members' segment manifests: every team row of the plan is covered, no batch crosses a file, the largest segments
    fit in memory together, and ``files_of(manifest, context=)`` has read every file back."""
    manifests = mixture_runtime.segment_manifests(members, compiled_tree_sha256=showdown['compiled_tree_sha256'])
    mixture_runtime.require_coverage(plan, manifests, context=what)
    for member, manifest in zip(members, manifests, strict=True):
        context = f"{what}: format {member['format_id']!r}"
        files_of(manifest, context=context)
    return manifests


def rows_used(plan) -> tuple[int, int]:
    return min(batch.games.team_start for batches in plan.iterations for batch in batches), teams_needed(plan)


def check_child_seeds(reserved):
    # Parent sources can share numeric seeds. Every packed child interval must be fresh globally.
    frontier = child_stop = 0
    for start, stop, name, format_id in sorted(reserved):
        if start < (frontier if name == 'specialize' else child_stop):
            raise PlanError(f'{name}: overlapping packed child team seeds at {format_id}')
        frontier = max(frontier, stop)
        if name == 'specialize':
            child_stop = stop


def check_fresh_seeds(draws) -> None:
    """``draws``: set source -> [(run, its seed ranges)]. A row names a seed only through its own pool, so two pools of one
    set source could hold the same teams at different rows. A plain pool's seeds are linear in its rows, like a segment's."""
    for source, runs in draws.items():
        ranges = sorted((*span, run) for run, spans in runs for span in spans)
        for (_, stop, one), (start, _, other) in zip(ranges, ranges[1:]):
            if start < stop:
                raise PlanError(f"{other}: it draws team seeds of '{source}' that {one} also draws")


# ---------------------------------------------------------------------------------------------------------- plans

def peak_rate(train, launch) -> float:
    """Compute the peak from the recipe batch and launch scaling, as the worker does."""
    if launch['recipe'] is not None:
        from pokezero.v2_distributed import recipe_train
        train = recipe_train(train, launch['recipe'])
    return scaled_peak_rate(train.batch_size, launch['lr_scaling'])


def build_calculators(recipe, members, mixture, model, shared):
    from pokezero import mixture_v5_calc as mc
    from pokezero.live_protocol_actor import ActorContract
    revision = recipe['mechanics_revision']
    checkout = v5_worker.verify_mechanics_checkout(dict(showdown=recipe['runtime']['showdown']),
        ActorContract.for_set_source(mixture.formats[0].set_source, revision), context='recipe calculator')
    calculators = {}
    for item in members:
        name = item['set_source']
        tables = set_source.load(name, set_source_root=item['root'], mechanics_root=checkout.root,
            node=mc.declared_binding.checked_node(checkout), dex=mc.declared_binding.checked_dex(checkout),
            shared_vocabulary=shared, k1_tables=True)
        calculators[item['format_id']] = mc.admit_member(checkout, shared, model, name, revision, tables.k1_tables)
    bundle = mc.admit_bundle(mixture, calculators, mechanics_revision=revision)
    return bundle


def _bind(recipe, run, members, mixture, profile, shared, **schedule):
    plan = phase.bind_campaign_plan(
        profile, shared.labels, category_vocabulary=shared.category, run_id=run['run_id'], arm=ARM, replicate=REPLICATE,
        iterations=phase.campaign_iterations(run['run_id'], run['games'] // phase.CAMPAIGN_GAMES_PER_ROUND,
                                             smoke=run.get('smoke', False), **run['addresses']),
        smoke=run.get('smoke', False),
        row_permutation_seed=schedule.get('row_permutation_seed'),
        pool_sha256=mixture_runtime.formats_binding(members),
        selection_seed=run['selection_seed'], mechanics_revision=recipe['mechanics_revision'], set_source_mixture=mixture)
    options = dict(recipe['options'])
    if recipe.get('schema') == CALC_SCHEMA:
        options.pop('native_embedding_backward')
        options.pop('v5_calc')
        bundle = build_calculators(recipe, members, mixture, plan.model, shared)
        options.update(mixture_calc=bundle.declaration_json, v5_calc_sha256=bundle.sha256)
    if 'parent' in run and 'formats' in run:
        options.update({k: run[k] for k in HISTORY_KEYS if k in run})
        if 'opponent_pool' in options:
            options['opponent_pool'] = OpponentPool.from_metadata(options['opponent_pool'])
    model = phase.compact_model(plan.model, layers=recipe['model']['layers'], expert_width=recipe['model']['expert_width'],
                                calc_profile=recipe['schema'] == CALC_SCHEMA)
    plan = replace(plan, model=model, **options,
                   pool_addressing=run.get('pool_addressing', 'global'), **schedule)
    mixture_runtime.check_plan(plan, context=run['run_id'])
    if 'format_team_counts' in run:
        counts = run['format_team_counts']
        expected = dict(zip((f.format_id for f in mixture.formats), mixture_runtime.packed_offsets(plan)[-1]))
        if counts != expected or any(type(n) is not int for n in counts.values()):
            raise PlanError('packed format_team_counts differ from the declared stream schedule')
    return plan


def trunk_plan(recipe, profile, shared):
    trunk = recipe['trunk']
    mixture = trunk_mixture(trunk, shared)
    check_worlds(mixture, recipe['mechanics_revision'], recipe['runtime']['showdown'], 'trunk')
    options = trunk_options(trunk, recipe['launch'])
    plan = _bind(recipe, trunk, trunk['formats'], mixture, profile, shared, **options)
    if plan.continuous_schedule and plan.continuous_schedule.peak_lr != peak_rate(plan.train, recipe['launch']):
        raise PlanError('continuous_schedule peak_lr differs from the scaled recipe rate')
    return plan


def ancestor_pool(child, trunk):
    """specialize.frozen_ancestors lists eight committed trunk snapshots in draw order."""
    entries = child['frozen_ancestors']
    if type(entries) is not list:
        raise PlanError('specialize.frozen_ancestors must be a list')
    for item in entries:
        _exact(item, ('completed_round', 'archive_sha256', 'checkpoint_sha256'), 'frozen ancestor')
    pins = FrozenAncestors(declaration_identity(trunk.manifest()), child['parent']['games'],
                           child['parent']['checkpoint_sha256'], tuple(item['completed_round'] for item in entries))
    model = v5_run._sha(trunk.model.metadata())
    pool = OpponentPool(DIVERSE_32_8R_16A_8F, tuple(
        FrozenOutsider(f"round-{item['completed_round']}", item['archive_sha256'], item['checkpoint_sha256'], model)
        for item in entries), pins)
    pool.check_cut(phase.CAMPAIGN_GAMES_PER_ROUND)
    return pool


def specialize_plan(recipe, profile, shared, trunk):
    child, parent_games = recipe['specialize'], recipe['specialize']['parent']['games']
    mixture = specialize_mixture(child, shared, trunk.set_source_mixture)
    check_worlds(mixture, recipe['mechanics_revision'], recipe['runtime']['showdown'], 'specialize')
    if parent_games not in phase.CAMPAIGN_TRUNK_GAMES or parent_games > recipe['trunk']['games']:
        raise PlanError(f'specialize: the parent checkpoint is a trunk gate, one of {phase.CAMPAIGN_TRUNK_GAMES}, within the '
                        'declared trunk')
    if child['lr_schedule'] == 'carry':
        if not phase.fork_duration_supported(parent_games, child['games'], linear_tail=True):
            raise PlanError(f"specialize: a linear tail lasts one of {phase.CAMPAIGN_TAIL_GAMES} games")
        rate = peak_rate(trunk.train, recipe['launch'])
        if trunk.continuous_schedule is not None:
            rate *= trunk.continuous_schedule.decay().fraction_at(parent_games)
        schedule = dict(fork_tail_end_lr=tail_floor(rate, end_lr=child['tail_end_lr']))
    elif child['tail_end_lr'] is not None:
        raise PlanError('specialize: tail_end_lr belongs to a carried schedule; a reset one has its own warmup and constant rate')
    else:
        schedule = dict(lr_trunk=LR_TRUNK)
    if 'frozen_ancestors' in child:
        child = dict(child, opponent_pool=ancestor_pool(child, trunk).metadata())
        child.setdefault('historical_anchor_slots', 0)
        child.setdefault('historical_window', 32)
    plan = _bind(recipe, child, child_members(child), mixture, profile, shared,
                 row_permutation_seed=child.get('row_permutation_seed', trunk.row_permutation_seed), **schedule)
    # Against the whole declared trunk, not only the rounds before the gate: the trunk may still be running.
    verify_disjoint_campaign_addresses(trunk.manifest()['iterations'], plan.manifest()['iterations'])
    return plan


def runtime_document(recipe, name, plan, members, vocabulary) -> dict[str, Any]:
    document = dict(recipe['runtime'], schema=v5_worker.SCHEMA, control_inventory=recipe['control_inventory'],
                    category_vocabulary=vocabulary, mechanics_revision=recipe['mechanics_revision'],
                    formats=[{key: member[key] for key in member_keys(member)} for member in members])
    if name == 'specialize' and 'source_commit' in recipe[name]:
        document['source_commit'] = recipe[name]['source_commit']
    document[mixtures.SHA_KEY] = plan.set_source_mixture.sha256
    mixture_runtime.check_document(document, plan.set_source_mixture)
    check_runtime_matmul(plan, document)
    return document


def reread(plan, profile, shared) -> bytes:
    """The declaration's bytes, once the worker's reader rebuilds the same plan from them."""
    payload = v5_run._json(plan.manifest()).encode()
    if v5_worker._declared_plan(json.loads(payload), profile, f'{ARM}{REPLICATE}', shared.category) != plan:
        raise PlanError(f"{plan.run_id}: the worker reads another plan from the declaration")
    return payload


def launch_argv(recipe, name, records, *, trunk_identity=None) -> list[str]:
    """``gpu_engine.v2_fused`` arguments of one run. ``records``: (declaration, runtime), each a path and sha256.
    ``trunk_identity``: the trunk's ``declaration_identity``, which the specialize launch checks its parent against."""
    run, launch, options = recipe[name], recipe['launch'], recipe['options']
    declaration, runtime = records
    argv = ['--declaration', declaration['path'], '--declaration-sha256', declaration['sha256'], '--runtime', runtime['path'],
            '--runtime-sha256', runtime['sha256'], '--plan-arm', f'{ARM}{REPLICATE}', '--out', run['out'],
            '--lr-start', launch['lr_scaling'], '--lr-warmup-updates', str(launch['lr_warmup_updates']), '--campaign-anneal']
    if launch['recipe'] is not None:
        argv += ['--recipe', launch['recipe']]
    if options['learner_matmul_precision'] is not None:
        argv += ['--learner-matmul-precision', options['learner_matmul_precision']]
    controls = trunk_options(recipe['trunk'], launch)
    seed = run.get('row_permutation_seed', controls.get('row_permutation_seed'))
    calc = recipe.get('schema') == CALC_SCHEMA
    if calc:
        argv += ['--native-embedding-backward', '--learner-token-backward', options['learner_token_backward'],
                 'mixture-initializer', '--fixed-token-startup', '--rank-state-digests', '--v5-calc', 'v1', '--v5-calc-store', 'jax',
                 '--v5-calc-packed', '--order', 'ordered']
    if seed is not None or calc:
        argv += ['--row-order', 'file']
    if seed is not None:
        argv += ['--row-permutation-seed', str(seed)]
    if calc or 'continuous_schedule' in controls:
        argv += ['--learner-precision', 'float32', '--learner-dropout', '0']
    if 'continuous_schedule' in controls:
        argv += ['--lanes', '2048', '--cap-as-tie']
    if name == 'trunk':
        if run.get('smoke'):
            argv.append('--smoke')
        if 'checkpoint_retention' in controls:
            argv += controls['checkpoint_retention'].argv()
        decay = controls.get('continuous_schedule')
        return [*argv, '--reference-run', 'none', *(decay.argv() if decay else ['--lr-trunk', LR_TRUNK])]
    if trunk_identity is None:
        raise PlanError('specialize: its launch names the trunk it starts from by declaration identity')
    if 'opponent_pool' in run:
        argv += ['--frozen-outsiders', run['frozen_outsiders']]
    argv += ['--fork-parent-games', str(run['parent']['games']), '--fork-parent-identity', trunk_identity]
    argv += ['--reference-run', recipe['trunk']['out'], '--cooldown-child', recipe['trunk']['out'], '--cooldown-parent-sha256',
             run['parent']['checkpoint_sha256'], '--fork-mode', 'specialize', '--fork-optimizer', run['optimizer'],
             '--fork-lr-schedule', run['lr_schedule']]
    if run['lr_schedule'] == 'carry':
        return [*argv, '--fork-linear-tail', '--fork-tail-end-lr', repr(run['tail_end_lr'])]
    return [*argv, '--lr-trunk', LR_TRUNK]


def check_argv(argv, plan=None) -> None:
    if plan is not None:
        try:
            check_plan_controls(plan)
        except ValueError as error:
            raise PlanError(str(error)) from error
    from gpu_engine.v2_fused import parse_args
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            args = parse_args(list(argv))
    except SystemExit:
        raise PlanError(f'the launcher refuses its arguments: {errors.getvalue().strip()[-300:]}') from None
    if plan is not None:
        from gpu_engine.v2_fused import check_mixture_profile
        check_mixture_profile(plan, args)
        pool = getattr(plan, 'opponent_pool', None)
        if pool and pool.frozen_ancestors:
            pool.frozen_ancestors.check_launch(args)
            if args.declaration_sha256 != v5_run._sha(plan.manifest()):
                raise PlanError('frozen ancestor launch differs from the checked declaration')
        schedule = plan.continuous_schedule
        if (args.row_permutation_seed != plan.row_permutation_seed
                or (plan.row_permutation_seed is not None and args.row_order != 'file')
                or args.checkpoint_retention != plan.checkpoint_retention
                or args.lr_decay != (schedule.decay() if schedule else None)
                or args.lr_trunk != plan.lr_trunk or args.fork_tail_end_lr != plan.fork_tail_end_lr):
            raise PlanError('launch options differ from the checked declaration')
        if schedule and (args.lr_start.warmup_updates != schedule.warmup_updates or
                peak_rate(plan.train, dict(recipe=args.recipe, lr_scaling=args.lr_start.scaling)) != schedule.peak_lr):
            raise PlanError('launch warmup or peak differs from the continuous schedule')


# ----------------------------------------------------------------------------------------------------------- main

def load_shared(recipe):
    """The shared vocabulary from the verified mechanics checkout, after every format's tables have been rebuilt from its own
    checkout, compared with its lineage and admitted onto that vocabulary."""
    from pokezero.declared_binding import checked_dex, checked_node
    from pokezero.live_protocol_actor import ActorContract
    members = [*recipe['trunk']['formats'], *([] if recipe['specialize'] is None else child_members(recipe['specialize']))]
    contract = ActorContract.for_set_source(members[0]['set_source'], recipe['mechanics_revision'])
    checkout = v5_worker.verify_mechanics_checkout(dict(showdown=recipe['runtime']['showdown']), contract, context='recipe')
    shared = shared_vocab.load_shared_gen3_vocabulary(
        checkout.root, format_ids=[member['format_id'] for member in recipe['trunk']['formats']])
    checked = set()
    for member in members:
        key = member['set_source'], member['root']
        if key in checked and recipe['specialize'] is not None and 'formats' in recipe['specialize']:
            continue
        checked.add(key)
        set_source.load(member['set_source'], set_source_root=v5_worker._absolute(member['root']), mechanics_root=checkout.root,
                        dex=checked_dex(checkout, context='recipe'), node=checked_node(checkout, context='recipe'),
                        shared_vocabulary=shared)
    return shared


def build(recipe, profile, shared, *, pool_of=read_pool, files_of=None) -> dict[str, tuple[Any, list]]:
    """Run name -> (plan, its formats), every check made that needs no written file. ``files_of`` reads a segment
    manifest's files back (``pool_segments.verify_files``)."""
    from gpu_engine.pool_segments import training_seeds, verify_files
    check_recipe(recipe)
    set_source.check_registry()
    trunk = trunk_plan(recipe, profile, shared)
    runs = dict(trunk=(trunk, recipe['trunk']['formats']))
    if recipe['specialize'] is not None:
        runs['specialize'] = specialize_plan(recipe, profile, shared, trunk), child_members(recipe['specialize'])
    showdown, draws = recipe['runtime']['showdown'], {}
    packed_child = 'specialize' in runs and 'formats' in recipe['specialize']
    reserved = []
    for name, (plan, members) in runs.items():
        first, last = rows_used(plan)
        if mixture_runtime.is_segmented(members):
            manifests = check_segments(members, plan, showdown, name, files_of=files_of or verify_files)
            spans = [training_seeds(m, plan.pool_addressing, first, last) for m in manifests]
            if packed_child:
                # Reserve whole segments, including unused rows of a global parent.
                reserved.extend((s['seed_start'], s['seed_start'] + s['team_rows'], name, member['format_id'])
                                for member, manifest in zip(members, manifests, strict=True) for s in manifest['segments'])
        else:
            check_genders(members, name)
            pools = [pool_of(member['constructor_pool']['path']) for member in members]
            check_pools(members, pools, last, showdown, name)
            starts = [pool_seeds(pool, f"{name}: format {member['format_id']!r} pool")[0]
                      for member, pool in zip(members, pools, strict=True)]
            spans = [[(start + first, start + last)] for start in starts]
            if packed_child:
                reserved.extend((start, start + pool.teams, name, member['format_id'])
                                for start, pool, member in zip(starts, pools, members, strict=True))
        for member, span in zip(members, spans, strict=True):
            draws.setdefault(member['set_source'], []).append((name, span))
    if packed_child:
        check_child_seeds(reserved)
    check_fresh_seeds(draws)
    return runs


def write(recipe, runs, profile, shared, out, *, timeout_seconds=86400) -> dict:
    """Write the folder and read every document back through the worker's readers. Removes the folder if one refuses."""
    if type(timeout_seconds) is not int or timeout_seconds <= 0:
        raise PlanError('positive worker deadline required')
    out = Path(out).resolve()
    out.mkdir(parents=True)

    def publish(name, payload):
        (out / name).write_bytes(payload)
        return dict(path=str(out / name), sha256=hashlib.sha256(payload).hexdigest())
    try:
        vocabulary = publish('shared-vocabulary.json', v5_run._json(shared.document()).encode())
        launches, trunk_identity = {}, declaration_identity(runs['trunk'][0].manifest())
        for name, (plan, members) in runs.items():
            declaration = publish(f'{name}-declaration.json', reread(plan, profile, shared))
            document = runtime_document(recipe, name, plan, members, vocabulary)
            runtime = publish(f'{name}-runtime.json', v5_run._json(document).encode())
            mixture_runtime.metadata(document, plan.manifest())   # hashes every bound file but segments, which build() read
            unresolved = (['specialize.parent.checkpoint_sha256']
                          if name == 'specialize' and recipe[name]['parent']['checkpoint_sha256'] is None else [])
            argv = None if unresolved else launch_argv(recipe, name, (declaration, runtime),
                                                               trunk_identity=trunk_identity)
            if argv is not None:
                check_argv(argv, plan)
            module = 'gpu_engine.v2_fused'
            if recipe.get('schema') == CALC_SCHEMA:
                module = 'gpu_engine.v2_distributed'
                if argv is not None:
                    argv = ['--ranks', '4', '--timeout-seconds', str(timeout_seconds), *argv]
            launches[name] = dict(module=module, argv=argv, unresolved=unresolved, declaration=declaration,
                                  runtime=runtime, games=recipe[name]['games'],
                                  set_source_mixture_sha256=plan.set_source_mixture.sha256)
            if plan.smoke:
                launches[name]['smoke'] = True
            if plan.pool_addressing == 'packed':
                launches[name]['pool_addressing'] = 'packed'
            if name == 'specialize':
                launches[name]['parent'] = dict(recipe[name]['parent'], declaration_identity=trunk_identity)
        publish('launch.json', (json.dumps(launches, indent=1, sort_keys=True) + '\n').encode())
    except BaseException:
        shutil.rmtree(out)   # the folder this call created
        raise
    return launches


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('recipe', type=Path)
    parser.add_argument('--out', required=True, type=Path, help='a new folder')
    parser.add_argument('--timeout-seconds', type=int, default=86400, help='v3 distributed worker deadline')
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            raise PlanError('--out already exists')
        from pokezero.mixture_layers import loads
        recipe = check_recipe(loads(args.recipe.read_bytes()))
        inventory = recipe['control_inventory']
        v5_worker._record(inventory)
        profile = phase.ChampionProfile.read(inventory['path'], expected_sha256=inventory['sha256'])
        shared = load_shared(recipe)
        launches = write(recipe, build(recipe, profile, shared), profile, shared, args.out, timeout_seconds=args.timeout_seconds)
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f'REFUSED: {type(error).__name__}: {error}', file=sys.stderr)
        return 2
    for name, launch in launches.items():
        print(f"{name}: {launch['games']} games" + (f"; unresolved: {launch['unresolved']}" if launch['unresolved'] else ''))
    if recipe['specialize'] is None:
        print('specialize: not built (the recipe names no target)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
