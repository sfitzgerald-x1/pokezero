"""V2-b fused worker: refill collection -> in-memory rows -> GPU training -> export.

One process, one GPU, no spool/assembly/merge and no training cache files. Per
iteration: construct the declared blocks with the original constructor calls
and planner assignments, collect the whole roster with the refill collector,
finalize the row store on device, hand it to the V2 trainer by DLPack, train
the declared epochs under the original learning-rate window, then checkpoint
and export the actor for the next iteration. Historical opponents follow the
original planner (`v5_run.assignment` with the snapshots exported so far).

The declaration is either a 20k diagnostic config (`--config`, the smoke
schema) or an original arm declaration (`--declaration`/`--runtime` with their
SHA-256 and `--plan-arm`). The initial snapshot comes from `--reference-run`.
Each completed iteration is recorded in `<out>/state.json`; a restarted job
resumes from the last checkpoint with its exact optimizer, RNG and cursor.

Audit: every `--audit-every`-th global construction block's rows are written
compressed to `<out>/audit/` for offline comparison with the file pipeline.

All paths are command-line arguments.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import time
import uuid
import zipfile

import numpy as np
from pokezero.v2_lr_start import LRStart, SCALING_RULES, scaled_peak_rate
from pokezero.run_manifest import LEARNER_MATMUL_PRECISIONS
from pokezero.v2_campaign_schedule import (LR_TRUNK, LR_TRUNK_NAMES, CampaignSchedule, ContinuousSchedule,
    campaign_from_dict, is_stable_trunk, stable_trunk, tail_floor)
from pokezero import v2_fused_state

from gpu_engine.v2_bench_collector import log
from gpu_engine.v2_collector_options import DEFAULT_MIN_LANES

S0_RESERVED_ROUNDS = 120
LOSS_OVERRIDE_FIELDS = frozenset({'entropy_coefficient', 'uniform_kl_coefficient'})
ROW_PERMUTATION_SCHEME = 'segmented-frame-splitmix64(seed,round,stream)-stream-owner'
BEHAVIOR_THRESHOLDS = (0.01, 0.02, 0.05)


def behavior_counts(tensors):
    """Per-round counts of the learner's sampled actions by behavior probability (descriptive).

    ``contested``: trainable PPO rows with at least two legal actions. ``neg_log_p_sum`` / ``contested`` is an
    unbiased estimate of the acting policy's entropy on visited contested states (E[-log p(a)], a ~ p).
    """
    import torch
    probability = tensors['action_probabilities'].double()
    trainable = tensors['training_weights'] > 0
    sampled = trainable & tensors['ppo_advantage_mask']
    contested = sampled & (tensors['legal_action_mask'].sum(-1) >= 2)
    counts = dict(trainable=int(trainable.sum()), sampled=int(sampled.sum()), contested=int(contested.sum()))
    for threshold in BEHAVIOR_THRESHOLDS:
        counts[f'contested_p_lt_{threshold:g}'] = int((contested & (probability < threshold)).sum())
    counts['contested_neg_log_p_sum'] = float(torch.where(
        contested, -probability.clamp_min(1e-30).log(), torch.zeros_like(probability)).sum())
    return counts


def journal(run):
    """Reference run journal; tolerant of an event being written by a live run."""
    events = []
    for path in sorted(Path(run, 'journal').glob('*.json')):
        try:events.append(json.loads(path.read_text()))
        except (json.JSONDecodeError, OSError):continue
    return events


# A --config launch carries set_source and mechanics_revision into its plan (a lineage digest is the registry's, by
# name). These declaration keys it cannot carry: a config naming one is refused rather than launched without it.
# learner_token_backward among them: the diagnostic route has no fixed start-up, so it refuses the declaration rather
# than silently dropping it.
CONFIG_UNCARRIED_KEYS = ('mixture_calc', 'mixture_law', 'set_source_sha256', 'set_posterior_law_sha256', 'v5_calc', 'v5_calc_sha256',
                         'learner_token_backward')
# Likewise the declared learner options and the set-source mixture, which only a compact --declaration run carries.
CONFIG_UNCARRIED_OPTIONS = ('lr_trunk', 'fork_tail_end_lr', 'learner_matmul_precision', 'set_source_mixture',
                            'set_source_mixture_sha256', 'pool_addressing', 'smoke',
                            'continuous_schedule', 'row_permutation_seed', 'checkpoint_retention', 'frozen_ancestors')


def _refuse_declared_calculator_flags(args, plan):
    """A DECLARED plan (a set source, mechanics revision or calculator commitment) refuses, by name, the calculator paths
    that are not bound to its declaration: the legacy damage calculator (--damage-calc) and the Torch store backend
    (--v5-calc-store torch). An undeclared plan is unchanged."""
    declared = [name for name in ('set_source', 'mechanics_revision', 'v5_calc_sha256')
                if getattr(plan, name, None) is not None]
    if not declared:
        return
    for flag, value in (('--damage-calc', getattr(args, 'damage_calc', None)),
                        ('--damage-calc-cudagraph', getattr(args, 'damage_calc_cudagraph', False) or None)):
        if value is not None:
            raise ValueError(f"training launch: {flag} (the legacy calculator) is refused for a plan declaring "
                             f"{', '.join(declared)}; a declared run uses the committed v5 calculator (--v5-calc)")
    if getattr(args, 'v5_calc_cudagraph', False) is not False:
        raise ValueError(f"training launch: --v5-calc-cudagraph (the Torch calculator's CUDA graph) is refused for a plan "
                         f"declaring {', '.join(declared)}; a declared run's store features come from the JAX "
                         f"calculator")
    store = getattr(args, 'v5_calc_store', 'jax')
    if type(store) is not str or store != 'jax':
        raise ValueError(f"training launch: --v5-calc-store {store!r} is refused for a plan declaring "
                         f"{', '.join(declared)}; a declared run's store features come from the JAX calculator "
                         f"(--v5-calc-store jax)")


MIXTURE_INITIALIZER = 'mixture-initializer'


def check_mixture_profile(plan, args):
    request = getattr(args, 'learner_token_backward', None)
    selector = bool(request and request[1] == MIXTURE_INITIALIZER)
    calc = getattr(plan, 'mixture_calc', None) is not None
    if selector != calc:
        raise ValueError('mixture-initializer requires the declared fixed mixture calculator profile')
    if getattr(plan, 'set_source_mixture', None) is None:
        return
    if getattr(args, 'v5_calc_k1', None) is not None or getattr(args, 'v5_calc_k1_sha256', None) is not None:
        raise ValueError('mixtures refuse --v5-calc-k1 and --v5-calc-k1-sha256')
    if not calc:
        if getattr(args, 'v5_calc', None) or getattr(args, 'fixed_token_startup', False) or request:
            raise ValueError('mixture without a calculator refuses --v5-calc and --fixed-token-startup')
        return
    _refuse_declared_calculator_flags(args, plan)
    if not getattr(args, 'rank_state_digests', False):
        raise ValueError('fixed mixture calculator requires --rank-state-digests')
    if (args.recipe not in ('R2', 'R2x1') or args.v5_calc != 'v1' or not args.v5_calc_packed or not args.fixed_token_startup
            or request[0] != v2_fused_state.FIXED_ROLE_FP32 or plan.learner_token_backward != request[0]
            or args.learner_precision != 'float32' or args.learner_matmul_precision != 'highest'
            or not args.native_embedding_backward or args.learner_dropout != 0 or args.mode == 'reference'
            or args.order != 'ordered' or args.row_order != 'file' or args.loss_override or args.frozen_opponent
            or args.branch_from or args.adopt_2m_prefix_runtime or args.row_permutation_seed != plan.row_permutation_seed
            or (args.cooldown_child and (args.fork_mode != 'specialize' or args.reference_run != args.cooldown_child))
            or (args.reference_run == 'none') != (args.cooldown_child is None)):
        raise ValueError('mixture calculator requires the complete fixed Arm-2 launch')


def prepare(args):
    from gpu_engine.mechanics_guard import (refuse_regression_fixture_world, require_engine_mechanics_revision,
        require_metadata_engine_mechanics)
    refuse_regression_fixture_world(args, context='v2_fused.prepare')
    from pokezero import v5_worker as worker, v5_run as runs, v5_contract as contract, v5_device_smoke as smoke
    material = None
    if args.config:
        blob = Path(args.config).read_bytes();config = json.loads(blob)
        from pokezero import mechanics_revision as declared_mechanics
        if type(config) is not dict:raise ValueError('a fused-run config is a JSON object')
        # Declaration keys this branch cannot carry end to end into the plan are refused by name, never dropped.
        for key in (*CONFIG_UNCARRIED_KEYS, *CONFIG_UNCARRIED_OPTIONS):
            if key in config:
                raise ValueError(f'training launch: the config carries {key}, which a --config launch cannot carry into '
                                 f'its plan; declare it in a --declaration run')
        if 'opponent_pool' in config:   # its own refusal: a diagnostic plan is not compact, so it cannot hold a pool
            raise ValueError('training launch: the config carries opponent_pool; declare it in a compact --declaration run')
        # A training launch declaring a set source declares its mechanics revision too, refused here before anything is read.
        declared_mechanics.require_launch(config.get('set_source'), config.get('mechanics_revision'), context='training launch')
        runtime = worker._record(config['runtime']);labels = contract.LabelVocabulary(**worker._record(config['labels']))
        profile, vocabulary, gender, category = worker._runtime_metadata(runtime, expected_pool_sha256=config['bank']['pool_sha256'])
        if gender is None:raise ValueError('original gender metadata for declared pool required')
        # V2 self_moves: the config's optional declaration (absent = off); Plan refuses a non-bool value.
        plan = smoke.build_plan(config['bank'], profile, labels, category, arm=args.arm, iterations=args.iterations,
            self_moves=config.get('self_moves', False), set_posterior_law=config.get('set_posterior_law'),
            set_source=config.get('set_source'), mechanics_revision=config.get('mechanics_revision'))
        from pokezero import set_source as declared_source, mechanics_revision as declared_mechanics
        declared_source.require_equal(declared_source.runtime_declaration(runtime)[0], plan.set_source, context='runtime')
        declared_mechanics.require_equal(declared_mechanics.read_declaration(runtime, context='runtime'),
                                         plan.mechanics_revision, context='runtime')
        require_metadata_engine_mechanics(runtime, context='v2_fused.prepare runtime')
        require_engine_mechanics_revision(plan.mechanics_revision, context='v2_fused.prepare plan')
        inputs = worker.Inputs(plan, profile, json.dumps(runtime), json.dumps(vocabulary), json.dumps(gender), runs._sha(plan.manifest()))
        declared = dict(config_sha256=hashlib.sha256(blob).hexdigest())
    else:
        if args.material is not None:
            from gpu_engine.v2_material_contract import load_segment
            material = load_segment(args.material, args.max_iterations, args.segment_start[0])
        options = {} if material is None else {'material': material}
        inputs = worker.load_inputs(declaration=args.declaration, expected_declaration_sha256=args.declaration_sha256,
            runtime=args.runtime, expected_runtime_sha256=args.runtime_sha256, arm=args.plan_arm, enable_v5=True, **options)
        plan = inputs.plan;runtime = inputs.runtime;gender = inputs.gender_policy
        from pokezero import mechanics_revision as declared_mechanics
        declared_mechanics.require_launch(getattr(plan, 'set_source', None), getattr(plan, 'mechanics_revision', None),
                                          context='training launch')
        require_metadata_engine_mechanics(runtime, context='v2_fused.prepare runtime')
        require_engine_mechanics_revision(getattr(plan, 'mechanics_revision', None), context='v2_fused.prepare plan')
        declared = dict(declaration_sha256=args.declaration_sha256, runtime_sha256=args.runtime_sha256, plan_arm=args.plan_arm)
    from pokezero.mixture_schedule import check_launch
    check_launch(getattr(plan, 'smoke', False), getattr(args, 'smoke', False))
    _refuse_declared_calculator_flags(args, plan)
    mixture = getattr(plan, 'set_source_mixture', None)
    if mixture is not None:
        check_mixture_profile(plan, args)
        refused = [flag for flag, value in (('--material', material),
            # A rank may never need a specialization used by another rank.
            ('--compile-rank0-first', getattr(args, 'compile_rank0_first', False) or None),
            # The shared mixture cache has no restart_cache observe/commit wiring.
            ('--restart-cache', getattr(args, 'restart_cache', None))) if value is not None]
        if refused:
            # --material names one source's segments; a mixture's runtime document names each format's (pool_segments).
            raise ValueError(f"training launch: {', '.join(refused)} is refused for a set-source mixture")
    try:worker._probe(runtime)
    except ValueError as error:
        import jax
        log('PROBE_DIFFERS', error=str(error))
        jax.config.update('jax_enable_x64', False);jax.config.update('jax_default_matmul_precision', 'highest')
    options = {}
    if material is not None:
        from gpu_engine.v2_material_contract import round_rows
        _, _, segment = material
        window = segment['window']
        document = plan.manifest()
        if not plan.compact or round_rows(document['iterations'], *window['rounds']) != window['rows']:
            raise ValueError('segment material does not cover the training declaration')
        options['material_pool'] = segment['pool']
    checkout = None
    if getattr(plan, 'set_source', None) is not None or getattr(plan, 'mechanics_revision', None) is not None:
        # A declared run's mechanics checkout is verified ITSELF (git, Node, a fresh dex) once, here, before any data is
        # read from it; the device runtime and the calculator take that one verified object.
        from pokezero.live_protocol_actor import ActorContract
        # A mixture's formats share one mechanics revision, so any format's contract names the checkout to verify.
        pin = plan.set_source if mixture is None else mixture.formats[0].set_source
        checkout = worker.verify_mechanics_checkout(runtime, ActorContract.for_set_source(pin,
                                                    plan.mechanics_revision), context='training launch')
        options['checkout'] = checkout
    if mixture is not None:
        from pokezero.mixture_layers import roots
        from pokezero.mixture_runtime import prepare_formats
        declared.update(roots(plan))
        if roots(plan) and (getattr(args, 'branch_from', None) or getattr(args, 'adopt_2m_prefix_runtime', None)):
            raise ValueError('mixture law does not support branch or prefix adoption')
        begin = time.perf_counter();formats = prepare_formats(inputs, checkout=checkout)
        return dict(declared=declared, plan=plan, prepared=None, pool=None, gender=gender, material=None, formats=formats,
            preparation_seconds=time.perf_counter() - begin, checkout=checkout)
    begin = time.perf_counter();prepared, pool, _, _ = worker.prepare_device_runtime(inputs, **options)
    if material is not None and pool.metadata()['completed_teams'] != segment['team_rows']:
        raise ValueError('segment material has an incorrect constructor row count')
    return dict(declared=declared, plan=plan, prepared=prepared, pool=pool, gender=gender, material=material,
        preparation_seconds=time.perf_counter() - begin, checkout=checkout)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):h.update(part)
    return h.hexdigest()


def _declared(plan):
    return getattr(plan, 'set_source', None) is not None or getattr(plan, 'mechanics_revision', None) is not None


def _run_expectations(plan):
    """The admitted run's declarations, as the expectations an export compares a checkpoint with (empty when the run
    declares nothing: an undeclared export is exactly as before). A declared run states its law too (None = off)."""
    names = ('set_source', 'mechanics_revision', 'v5_calc_sha256')
    expectations = {f'expected_{name}': getattr(plan, name, None) for name in names if getattr(plan, name, None) is not None}
    if _declared(plan):
        expectations['expected_set_posterior_law'] = getattr(plan, 'set_posterior_law', None)
    return expectations


def _plan_declaration(plan):
    """(set source, mechanics revision, law version, calculator commitment) of the admitted plan, every run."""
    return tuple(getattr(plan, name, None) for name in ('set_source', 'mechanics_revision', 'set_posterior_law',
                                                          'v5_calc_sha256'))


def _run_declaration(plan):
    """A declared run's (set source, mechanics revision, law version, calculator commitment), read from the ADMITTED
    PLAN, for the trainer to compare what it saves with; None for an undeclared run (its save is exactly as before)."""
    from pokezero.mixture_layers import origin
    return origin(plan) if _declared(plan) else None


def run_provenance(plan, *, reference_run, first, parent_root=None, parent_declaration=None, ancestor_root=None):
    """The proof of pre-layer provenance (gpu_engine.layer_provenance) for a declared run that commits a calculator or
    declares a law: proved from the reference run's declaration (no parent) or the cooldown parent's (and its
    ancestor's), never from the archives it admits. None otherwise: nothing changes for any other run."""
    if getattr(plan, 'set_source_mixture', None) is not None:
        return None
    if not _declared(plan) or (getattr(plan, 'v5_calc_sha256', None) is None
                               and getattr(plan, 'set_posterior_law', None) is None):
        return None
    from gpu_engine import layer_provenance
    if parent_root is None:
        return layer_provenance.of_reference_run(reference_run, first)
    return layer_provenance.of_parent(parent_root, declaration_fallback=parent_declaration, ancestor_root=ancestor_root)


def archive_loads(digest, inherited_history, snapshots):
    """Every role the archive with this digest holds in the run now: 'inherited' (a cooldown parent's history),
    'first' (the run's iteration -1 actor) or 'own' (any later snapshot, a branch source's included)."""
    loads = {'inherited' for item in inherited_history if item.archive_sha256 == digest}
    loads.update('first' if index == 0 else 'own' for index, item in enumerate(snapshots) if item.archive_sha256 == digest)
    return frozenset(loads)


def layer_provenance_for(provenance, loads):
    """The run's pre-layer proof restricted to the roles one digest holds now (gpu_engine.layer_provenance.for_roles)."""
    from gpu_engine import layer_provenance
    return layer_provenance.for_roles(provenance, loads, context='v2 fused checkpoint load')


def warm_starts(plan, provenance, snapshot, loads, *, calculator, law):
    """(calc_warm_start, law_warm_start) for a checkpoint load: the requested ones, and for a declared run's committed
    calculator or declared law, only where the checkpoint's snapshot is proven to predate that layer in every role it
    holds (a branch restart's source shares this run's declaration, so never). A declared run first narrows the
    requested flags to the layers its declaration actually has (a run without a calculator or without a law adds
    neither, and needs no proof for it). Undeclared runs: unchanged."""
    if getattr(plan, 'set_source_mixture', None) is not None:
        return False, False
    if _declared(plan):
        calculator = calculator and getattr(plan, 'v5_calc_sha256', None) is not None
        law = law and getattr(plan, 'set_posterior_law', None) is not None
    if provenance is None:
        return calculator, law
    from gpu_engine import layer_provenance
    proof = layer_provenance.for_roles(provenance, loads)
    if getattr(plan, 'v5_calc_sha256', None) is not None:
        calculator = calculator and layer_provenance.admits(proof, snapshot.archive_sha256, layer_provenance.CALCULATOR)
    if getattr(plan, 'set_posterior_law', None) is not None:
        law = law and layer_provenance.admits(proof, snapshot.archive_sha256, layer_provenance.LAW)
    return calculator, law


def load_actor(plan, snapshot, root, damage_calc=None, v5_calc=None, provenance=None, loads=None, inherited=()):
    from gpu_engine.mechanics_guard import (load_engine_v5_model, refuse_regression_fixture_world,
        require_engine_mechanics_revision)
    refuse_regression_fixture_world(plan, snapshot, context='v2_fused.load_actor')
    mechanics = require_engine_mechanics_revision(getattr(plan, 'mechanics_revision', None),
                                                  context='v2_fused.load_actor')
    if getattr(plan, 'set_source_mixture', None) is not None:
        if damage_calc is not None or v5_calc is not None or provenance is not None:
            raise ValueError('mixture actors reject single-source calculator arguments and pre-layer history')
        from gpu_engine import mixture_actor
        return mixture_actor.load(Path(root, snapshot.archive), plan=plan, expected_archive_sha256=snapshot.archive_sha256,
                                  expected_checkpoint_sha256=snapshot.checkpoint_sha256, inherited=inherited)[0]
    if inherited:
        raise ValueError('only a set-source mixture run states the ancestors whose archives it plays')
    commitment = getattr(plan, 'v5_calc_sha256', None)
    stated = {}
    if _declared(plan):
        # The run's law and its pre-layer proof, restricted to the roles this digest holds now (no proof: none admitted).
        from gpu_engine import layer_provenance
        stated = dict(expected_set_posterior_law=getattr(plan, 'set_posterior_law', None))
        if provenance is not None:
            stated['pre_layer'] = layer_provenance.for_roles(provenance, loads, context='v2 fused actor')
    params, config, meta = load_engine_v5_model(Path(root, snapshot.archive), expected_archive_sha256=snapshot.archive_sha256,
        expected_checkpoint_sha256=snapshot.checkpoint_sha256, expected_category_vocabulary_sha256=plan.model.category_vocabulary_sha256,
        expected_label_vocabulary_sha256=plan.model.label_vocabulary.sha256, enable_v5=True,
        expected_set_source=getattr(plan, 'set_source', None),
        expected_mechanics_revision=mechanics, context='v2_fused.load_actor',
        **({} if commitment is None else dict(expected_v5_calc_sha256=commitment)), **stated)
    if config != plan.model:raise ValueError('loaded actor configuration differs from plan')
    from gpu_engine.private_self_moves import check_run_actor,checked_actor_initializer
    initializer=checked_actor_initializer(meta,plan_self_moves=plan.self_moves,snapshot=snapshot,root=root)
    check_run_actor(meta, plan_self_moves=plan.self_moves, iteration=snapshot.iteration, context='v2 fused actor',
        initializer=initializer)
    # Workstream P's law: an archive declaring a law must declare the run's. A declared run's archive without it was
    # admitted above only when proven to predate the law; an undeclared run's (a branch parent's history from before
    # the law) is admitted as before.
    from pokezero.posterior_law_flag import read_declaration, require_equal_declaration, run_declaration
    law = read_declaration(meta, context='actor archive')
    if law != (None, None):   # (version, law hash) must be the run's
        require_equal_declaration(law, run_declaration(getattr(plan, 'set_posterior_law', None), getattr(plan, 'set_source', None)),
                                  context='v2 fused actor')
    v5_declared = meta.get('v5_calc')
    if v5_calc is None:
        if v5_declared is not None:raise ValueError('actor archive carries a v5 calculator layer the run does not declare')
    else:
        if v5_declared is not None and v5_declared != v5_calc[1]:
            raise ValueError('actor archive v5 calculator declaration differs from the run')
        from pokezero import v5_calc_model as v5_layer
        if v5_declared is None:   # an archive from before the layer: zero layer, identical outputs
            if commitment is not None:
                # the padding tables, at their use: the run's committed calculator, never the archive's
                from pokezero.declared_binding import check_calculator
                check_calculator(v5_calc[0], v5_calc[1], commitment, context='v2 fused actor padding')
            import jax.numpy as jnp
            padded = v5_layer.archive_arrays(v5_calc[0], v5_layer.zero_layer(plan.model.width))
            return dict(params, **{k: jnp.asarray(v) for k, v in padded.items()})
        return params
    declared = meta.get('damage_calc')
    if damage_calc is None:
        if declared is not None:raise ValueError('actor archive carries a damage-calc layer the run does not declare')
        return params
    if declared is not None and declared != damage_calc[1]:
        raise ValueError('actor archive damage-calc declaration differs from the run')
    # An archive from before the layer (a branch parent, its history) evaluates with a zero projection: same outputs.
    from pokezero import damage_calc_model as calc_model
    return calc_model.with_zero_projection(params, damage_calc[0], plan.model.width)


def export_run_actor(plan, checkpoint, archive, *, checkpoint_sha256, off_provenance, lineage=None, binding=None):
    """The actor archive of one of the run's own checkpoints; a mixture run's is readable by that run only. ``lineage``
    (``training_lineage``) is stated in a mixture run's archive; None is recorded as not stated."""
    from gpu_engine import mixture_actor, v5_model
    if getattr(plan, 'set_source_mixture', None) is not None:
        cut = binding['snapshot']['checkpoint_sha256'] if binding and 'snapshot' in binding else None
        return mixture_actor.export(checkpoint, archive, plan=plan, expected_checkpoint_sha256=checkpoint_sha256,
                                    off_provenance=off_provenance, trained_from=lineage, parent_checkpoint_sha256=cut)
    return v5_model.export(checkpoint, archive, expected_checkpoint_sha256=checkpoint_sha256, enable_v5=True,
        self_moves=plan.self_moves, **_run_expectations(plan), off_provenance=off_provenance)


def history_window(plan, current, past, *, warmup_floor=None):
    """The same finite eligible bank used by the declared assignment."""
    from pokezero.v5_run import opponent_history
    if plan.model.arm == 'A' or plan.historical_fraction == 0:return ()
    return opponent_history(plan,current,past,warmup_floor=warmup_floor)


def admit_frozen_outsiders(plan, args):
    """Resolve the pool source. A specialize fork verifies its pins with the parent ledger below."""
    pool = getattr(plan, 'opponent_pool', None)
    directory = getattr(args, 'frozen_outsiders', None)
    if pool is None:
        if directory is not None:
            raise ValueError('--frozen-outsiders requires a declaration with an opponent_pool')
        return None
    if pool.frozen_ancestors is not None:
        pool.frozen_ancestors.check_launch(args)
        pool.check_lanes(args.lanes)
        return Path(args.reference_run).resolve()
    if directory is None:
        raise ValueError(f'the declared opponent pool {pool.rule} requires --frozen-outsiders on every launch')
    if args.frozen_opponent:
        raise ValueError('--frozen-opponent and a declared opponent pool are exclusive')
    pool.check_lanes(args.lanes)
    return pool.verify_archives(directory)


def add_outsider_roots(outsiders, directory, roots):
    """Where each outsider archive is loaded from. One already in the run's own history would fill two slots."""
    for outsider in outsiders:
        if outsider.archive_sha256 in roots:
            raise ValueError(f"frozen outsider {outsider.label} is already an actor of this run's own history")
        roots[outsider.archive_sha256] = directory


def check_exported_actor(digest, outsiders, iteration):
    """Refuse a new actor with a frozen outsider's digest before it enters the roots, the history or a commit."""
    for outsider in outsiders:
        if outsider.archive_sha256 == digest:
            raise ValueError(f'the actor exported by round {iteration} has the archive digest of frozen outsider '
                             f'{outsider.label}; the round is not committed')


def collector_history_slots(plan, count):
    """Reserve the full declared history layout from the first campaign round."""
    from gpu_engine import v2_collector as v2
    if getattr(plan, 'compact', False) and plan.model.arm != 'A' and plan.historical_fraction:
        return plan.historical_window
    return v2.history_slots(count)


def _round_slices(plan, iteration, shard=None):
    """Use identical rank bounds for format routing and full-batch construction."""
    offset = 0
    for batch in plan.iterations[iteration]:
        begin, end = (0, len(batch.games)) if shard is None else (
            max(0, shard[0] - offset), min(len(batch.games), shard[1] - offset))
        offset += len(batch.games)
        if end <= begin:
            continue
        yield batch, begin, end


def _round_streams(plan, iteration, shard=None):
    for batch, begin, end in _round_slices(plan, iteration, shard):
        games = batch.games
        if hasattr(games, 'stream_start'):
            yield from range(games.stream_start + begin, games.stream_start + end)
        else:
            yield from (game.stream_id for game in games[begin:end])


def construct(context, backend, iteration, current, past, ordinal, *, shard=None):
    """Original per-block constructor calls and planner assignments for one iteration."""
    import jax
    from pokezero import v5_run as runs
    from gpu_engine import v5_device_rollout as rollout, v2_collector as v2
    plan = context['plan'];prepared = context['prepared'];blocks = [];kinds = dict(SELFPLAY=0, HISTORICAL=0)
    frozen = context.get('frozen_opponent')
    if frozen is None:
        window = history_window(plan, current, past, warmup_floor=context.get('historical_warmup_floor'))
    else:
        # The only opponent is the frozen parent. In the first round the learner still IS the parent,
        # so the game is parent vs parent (planner SELFPLAY); either way only the learner seat trains.
        window = () if current.archive_sha256 == frozen.archive_sha256 else (frozen,)
        kinds['FROZEN_PARENT'] = 0
    pool = getattr(plan, 'opponent_pool', None)
    outsiders = frozenset() if pool is None else frozenset(item.archive_sha256 for item in pool.frozen)
    if outsiders:
        kinds['FROZEN_OUTSIDER'] = 0   # counted within HISTORICAL
    historical = [candidate.archive_sha256 for candidate in window if candidate is not None]
    # The planner returns the same frozen snapshot for many games. Expand it
    # once, leaving the canonical JSON hash to actor_bank_from_assignments.
    opponents = {s: asdict(s) for s in (current, *window) if type(s) is runs.Snapshot}
    for batch, begin, end in _round_slices(plan, iteration, shard):
        games = batch.games
        assignments = tuple(
            runs.assignment(plan, game, games.first_ordinal + index if ordinal is None else ordinal[game.stream_id],
                            current, past, history=window)
            for index, game in enumerate(games[begin:end], start=begin)
        )
        if all(type(a['opponent']) is runs.Snapshot for a in assignments):
            recorded = [dict(a, opponent=opponents[a['opponent']]) for a in assignments]
        else:
            recorded = json.loads(runs._json(assignments))
        for a in recorded:kinds[a['opponent_kind']] += 1
        if frozen is not None:
            if {a['opponent']['archive_sha256'] for a in recorded} != {frozen.archive_sha256}:
                raise ValueError('frozen-opponent child assigned an opponent other than the frozen parent')
            kinds['FROZEN_PARENT'] += len(recorded)
        if outsiders:
            kinds['FROZEN_OUTSIDER'] += sum(a['opponent']['archive_sha256'] in outsiders for a in recorded)
        required = tuple(dict.fromkeys([current.archive_sha256, *(a['opponent']['archive_sha256'] for a in recorded)]))
        bindings = rollout.Bindings(plan.model.category_vocabulary_sha256, plan.model.label_vocabulary, prepared.source_sha256,
            (current.archive_sha256,) * 2, (True, True), backend.declaration_sha256)
        bank = rollout.actor_bank_from_assignments(bindings, required, current_archive=current.archive_sha256,
            assignments=recorded, train_both_seats=getattr(plan, 'train_both_seats', False) and frozen is None)
        # Construct the original full block BEFORE slicing. Reconstructing a
        # smaller batch would change shape/index-dependent constructor RNG.
        carry = jax.block_until_ready(backend._construct(batch))
        if begin or end != len(batch.games):
            carry = jax.tree.map(lambda value: value[begin:end], carry)
        blocks.append((carry, bank, batch.sampling_seed))
    slots = collector_history_slots(plan, len(historical))
    archives, groups = v2.canonical_groups(current.archive_sha256, historical, slots=slots)
    roster = v2.roster_from_blocks(blocks, archives=archives, groups=groups);jax.block_until_ready(roster.device)
    return roster, kinds, len(historical)


_AUDIT_GATHER_ROWS = 4096


def host_memory(cgroup=Path('/sys/fs/cgroup'), proc=Path('/proc/self/cgroup')):
    """Read the worker's cgroup v2 budget, including any finite ancestor limit."""
    if not proc.is_file() or not cgroup.is_dir():
        return {}
    relative = next((line[3:] for line in proc.read_text().splitlines() if line.startswith('0::')), '')
    group = cgroup / relative.lstrip('/')
    candidates = (group, *group.parents) if group.is_dir() else (cgroup,)
    groups = [path for path in candidates if path.is_relative_to(cgroup)]

    def counter(path, name):
        file = path / name
        value = file.read_text().strip() if file.is_file() else ''
        return int(value) if value.isdecimal() else None

    bounded = [(limit, counter(path, 'memory.current')) for path in groups
               if (limit := counter(path, 'memory.max')) is not None]
    result = dict(cgroup_peak_bytes=counter(groups[0], 'memory.peak'))
    if bounded:
        result['cgroup_limit_bytes'] = min(limit for limit, _ in bounded)
        available = [limit - current for limit, current in bounded if current is not None]
        if available:
            result['cgroup_available_bytes'] = min(available)
    return result


def audit(store, blocks, out, *, host_workers=None):
    """Compressed host copy of the audited blocks' rows (keys, targets and inputs)."""
    if not blocks:
        return []
    import jax
    import torch

    streams = np.asarray(jax.device_get(store.arrays['streams']))[:store.n]
    columns = {name: torch.from_dlpack(value) for name, value in store.arrays.items()}
    device = columns['streams'].device
    written = []
    for index, lo, hi in blocks:
        rows = np.flatnonzero((streams >= lo) & (streams <= hi))
        if host_workers is not None:
            row_bytes = sum(value.dtype.itemsize * np.prod(value.shape[1:], dtype=np.int64)
                            for value in store.arrays.values())
            available = host_memory().get('cgroup_available_bytes')
            # Keep room for concurrent rank copies and the compression workspace.
            if available is not None and host_workers * 2 * len(rows) * row_bytes > available:
                raise MemoryError('audited replay rows exceed available worker cgroup memory')
        arrays = {name: np.empty((len(rows), *value.shape[1:]), dtype=value.dtype)
                  for name, value in store.arrays.items()}
        for begin in range(0, len(rows), _AUDIT_GATHER_ROWS):
            selected = rows[begin:begin + _AUDIT_GATHER_ROWS]
            valid = len(selected)
            padded = np.zeros(_AUDIT_GATHER_ROWS, dtype=np.int64)
            padded[:valid] = selected
            take = torch.as_tensor(padded, device=device)
            # Use fixed-size device gathers and omit padded rows from the archive.
            for name, column in columns.items():
                arrays[name][begin:begin + valid] = column.index_select(0, take)[:valid].cpu().numpy()
        path = Path(out, f'audit-block-{index:06d}.npz')
        # Same NPY members and CRCs as savez_compressed, with fast DEFLATE.
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, array in arrays.items():
                with archive.open(name + '.npy', 'w', force_zip64=True) as member:
                    np.lib.format.write_array(member, array, allow_pickle=False)
        written.append(dict(block=index, streams=[int(lo), int(hi)], rows=int(len(rows)), path=str(path), bytes=path.stat().st_size))
    return written


def collector_levels(stats):
    """Sum sequential formats by lane width, retaining wall time after queue exhaustion."""
    levels = {}
    for entry in stats['levels']:
        lanes = entry['lanes']
        row = levels.setdefault(lanes, dict(lanes=lanes, ticks=0, seconds=0., tail_seconds=0.,
                                            compactions=0, compaction_seconds=0.))
        for name in ('ticks', 'seconds', 'tail_seconds'):
            row[name] += entry[name]
        for name in ('tail_actor_forwards', 'dead_actor_forwards_min', 'dead_actor_rows_min',
                     'live_lane_steps', 'calc_calls', 'calc_overflow'):
            row[name] = row.get(name, 0) + entry.get(name, 0)
    for row in levels.values():
        capacity = row['lanes'] * row['ticks']
        row['occupancy'] = row['live_lane_steps'] / capacity if capacity else None
    for move in stats['compactions']:
        row = levels[move['lanes_from']]
        row['compactions'] += 1
        row['compaction_seconds'] += move['seconds']
    queue = stats['queue_exhausted']
    return dict(levels=list(levels.values()), tail_seconds=stats['tail_seconds'],
                compaction_seconds=sum(row['compaction_seconds'] for row in levels.values()),
                queue_exhausted_seconds=None if queue is None else queue['seconds'])


def training_summary(updates):
    """Mean of every numeric metric over the iteration and over its final epoch."""
    from pokezero.v2_trainer import summarize_stability

    numeric = lambda rows: {key: float(np.mean([r[key] for r in rows])) for key in rows[0]
        if all(isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool) for r in rows)}
    if not updates:return {}
    last_epoch = max(r.get('learning_rate_epoch', 0) for r in updates)
    final = [r for r in updates if r.get('learning_rate_epoch', 0) == last_epoch]
    summary = dict(iteration_mean=dict(numeric(updates), **summarize_stability(updates)),
                   final_epoch_mean=dict(numeric(final), **summarize_stability(final)), final_epoch=last_epoch)
    entropy = [row['entropy'] for row in updates if row.get('entropy_count', 0) > 0]
    if entropy:
        summary['entropy_min'] = float(min(entropy))
    return summary


def file_pipeline_order(keys, batches):
    """Permutation and segments reproducing the file pipeline's cache order.

    Each declared 2,048-game block was one cache, read in block order; inside a
    cache rows follow ``np.argwhere(trainable)`` over (chunk step, bank row,
    owner), and a live game's chunk step equals its frame. So the order is
    (block, frame, row-in-block, owner), one segment per block.
    """
    position = {}
    for block, batch in enumerate(batches):
        for row, game in enumerate(batch.games):position[game.stream_id] = (block, row)
    streams, frames, owners = keys[:, 0], keys[:, 1], keys[:, 2]
    block = np.asarray([position[int(s)][0] for s in streams], np.int64)
    row = np.asarray([position[int(s)][1] for s in streams], np.int64)
    order = np.lexsort((owners, row, frames, block))
    counts = np.bincount(block[order], minlength=len(batches))
    return order, tuple(int(c) for c in counts if c)


def write_json(path, value, *, durable=False):
    temporary = Path(str(path) + '.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=1, default=str) + '\n')
        if durable:
            stream.flush()
            os.fsync(stream.fileno())
    os.replace(temporary, path)
    if durable:
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def select_learner_precision(context, precision, *, record_hash=True):
    """Record an explicit learner override without changing the initial binding."""
    plan = context['plan']
    if precision is None:
        return plan
    from pokezero import v5_run as runs
    plan = replace(plan, train=replace(plan.train, precision=precision))
    context['plan'] = plan
    context['declared'] = dict(context['declared'], learner_precision=precision)
    if record_hash:
        context['declared']['effective_plan_sha256'] = runs._sha(plan.manifest())
    return plan


def select_learner_matmul(context, args, torch):
    """Bind the stated Torch matmul precision: flag, plan and runtime document must agree, Torch is set to it (the
    runtime probe sets it only when every other probe passes) and read back, and the contract records it. A launch and
    plan that state none are unchanged: nothing is set or recorded."""
    from pokezero.run_manifest import LEARNER_MATMUL_KEY
    policy = None
    if args.runtime and args.learner_matmul_precision is not None:
        blob = Path(args.runtime).read_bytes()
        if hashlib.sha256(blob).hexdigest() != args.runtime_sha256:
            raise ValueError('runtime document changed after its binding')
        policy = json.loads(blob)['precision_policy']['torch_matmul']
    precision = v2_fused_state.check_learner_matmul(context['plan'], args.learner_matmul_precision, policy, None)
    if precision is None:
        return None
    torch.set_float32_matmul_precision(precision)
    v2_fused_state.check_learner_matmul(context['plan'], precision, policy, torch.get_float32_matmul_precision())
    context['declared'] = dict(context['declared'], **{LEARNER_MATMUL_KEY: precision})
    return precision


def select_learner_lr_start(context, lr_start, *, record_hash=True):
    """Override the effective learner recipe after binding the original initializer."""
    plan = context['plan']
    if lr_start is None:
        return plan
    from pokezero import v5_run as runs
    peak = scaled_peak_rate(plan.train.batch_size, lr_start.scaling)
    plan = replace(plan, train=replace(plan.train, learning_rate=peak, learning_rate_schedule='constant'))
    context['plan'] = plan
    context['declared'] = dict(context['declared'], lr_start=asdict(lr_start))
    if record_hash:
        context['declared']['effective_plan_sha256'] = runs._sha(plan.manifest())
    return plan


def _validate_lr_start_reports(runtime, reports, plan, policy, *, origin=(0, 0, 0), initial_campaign=None,
                               adopted_prefix=None, base_campaign=None):
    """Bind the fused round ledger and declared games to the loaded checkpoint."""
    if not reports or len(reports) > len(plan.iterations):
        raise ValueError('resuming LR start requires its committed fused rounds')
    start_update, start_row, start_game = origin
    total_games = start_game + sum(len(batch.games) for batches in plan.iterations for batch in batches)
    campaign = initial_campaign
    if campaign is None and runtime.v2_config.campaign is not None:
        campaign = CampaignSchedule() if base_campaign is None else base_campaign
    for iteration, report in enumerate(reports):
        games = sum(len(batch.games) for batch in plan.iterations[iteration])
        end_game = start_game + games
        horizon = (adopted_prefix['previous_total_games'] if adopted_prefix is not None
                   and iteration < adopted_prefix['rounds'] else total_games)
        window = dict(start_game=start_game, end_game=end_game, total_games=horizon)
        training = report['training']
        start = training.get('lr_start')
        steps, rows = training['steps'], training['rows']
        expected = dict(policy=policy, declared_window=window, start_update=start_update,
            end_update=steps, start_row=start_row, end_row=rows)
        if (start != expected or report.get('iteration') != iteration or report.get('games') != games
                or type(steps) is not int or type(rows) is not int or steps <= start_update
                or rows <= start_row or training['updates'] != steps - start_update):
            raise ValueError('LR-start report progress differs from the declaration')
        if campaign is not None:
            recorded = campaign_from_dict(training['campaign_schedule'])
            if recorded != campaign:
                if campaign.cooldown is not None or start_game == 0 or campaign.advance_next_step(start_game) != recorded:
                    raise ValueError('campaign history changes outside an eligible committed boundary')
                campaign = recorded
        origin = (start_update, start_row)
        start_update, start_row, start_game = steps, rows, end_game
    if (runtime.cursor is None or not runtime.cursor['complete'] or runtime.window is None
            or asdict(runtime.window) != window or runtime.lr_start_origin != origin
            or (runtime.steps, runtime.rows) != (start_update, start_row) or campaign != runtime.v2_config.campaign):
        raise ValueError('LR-start round ledger differs from the committed checkpoint')


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--config', help='20k diagnostic config (smoke schema)')
    parser.add_argument('--declaration');parser.add_argument('--declaration-sha256')
    parser.add_argument('--runtime');parser.add_argument('--runtime-sha256');parser.add_argument('--plan-arm')
    parser.add_argument('--reference-run', required=True, help='run root holding the initial snapshot (journal + artifacts)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--require-resume', action='store_true',
        help='refuse to start without a committed fused state in --out')
    parser.add_argument('--adopt-2m-prefix-runtime', metavar='PREVIOUS_RUNTIME',
        help='adopt a committed S0a 2M prefix using its original digest-bound runtime')
    parser.add_argument('--cooldown-child', metavar='PARENT_OUT',
        help='branch a declared cooldown from a committed campaign parent output')
    parser.add_argument('--cooldown-parent-sha256', help='exact checkpoint at the parent decision boundary')
    parser.add_argument('--cooldown-parent-declaration', metavar='EFFECTIVE_DECLARATION',
        help='effective declaration for a legacy parent, checked against its committed digest')
    # Named --fork-* (like --fork-lr): the release launcher accepts only --cooldown-child/--cooldown-parent-sha256
    # among --cooldown* options; v2_fused validates this output against the ancestor itself.
    parser.add_argument('--fork-ancestor', metavar='ANCESTOR_OUT',
        help='chained fork: the committed output the --cooldown-child parent itself forked from')
    parser.add_argument('--fork-lr', type=float,
        help='re-warmed cooldown child: hold this LR after the parent (with --fork-hold-games/--fork-final-lr)')
    parser.add_argument('--fork-hold-games', type=int, help='declared games after the parent held at --fork-lr')
    parser.add_argument('--fork-final-lr', type=float, help='LR reached linearly at the end of the child')
    parser.add_argument('--fork-linear-tail', action='store_true',
        help='cooldown child: decay linearly from the parent\'s applied LR to a floor above zero at the end of the child; '
             'needs --fork-tail-end-lr or --fork-tail-floor-fraction')
    parser.add_argument('--fork-tail-end-lr', type=float, help='linear tail: the LR at its end (e.g. 2.5e-5)')
    parser.add_argument('--fork-tail-floor-fraction', type=float,
        help='linear tail: its end LR as a fraction of the scaled peak, in (0, 1)')
    # Post-training: the parent's weights onto another declared set source (the target is this run's declaration).
    parser.add_argument('--fork-mode', choices=('cooldown', 'specialize'), default='cooldown',
        help='specialize: fork the --cooldown-child parent onto this declaration\'s set source; every vocabulary, shape '
             'and architecture field must match')
    parser.add_argument('--fork-optimizer', choices=v2_fused_state.SPECIALIZE_CHOICES,
        help='specialize: carry the parent\'s AdamW state, or reset it')
    parser.add_argument('--fork-lr-schedule', choices=v2_fused_state.SPECIALIZE_CHOICES,
        help='specialize: carry the parent\'s update and game clock (with --fork-lr or --fork-linear-tail), or reset it '
             'and use this launch\'s own warmup and schedule')
    parser.add_argument('--fork-parent-games', type=int,
        help='specialize: the declared games of the parent checkpoint (its trunk gate); any other checkpoint is refused')
    parser.add_argument('--fork-parent-identity', metavar='SHA256',
        help='specialize: the intended trunk\'s declaration identity (v2_fused_state.declaration_identity)')
    parser.add_argument('--frozen-opponent', action='store_true',
        help='cooldown child: every game is against the frozen parent actor; only the learner seat trains')
    parser.add_argument('--frozen-outsiders', metavar='DIRECTORY',
        help="directory of ordinary outsider archives named <archive_sha256>.npz, excluded for frozen ancestors")
    parser.add_argument('--learner-dropout', type=float,
        help='learner-only dropout override (actors never use dropout); must match on resume')
    # Branches: start from a retained mid-run checkpoint, with learner-only overrides.
    parser.add_argument('--branch-from', metavar='SOURCE_OUT',
        help='branch this output from a committed round of another compact run (same declaration and parents)')
    parser.add_argument('--branch-round', type=int, help='completed source rounds the branch inherits (>= 1)')
    parser.add_argument('--branch-checkpoint-sha256', help='source checkpoint committed at round --branch-round - 1')
    parser.add_argument('--loss-override', action='append', default=[], metavar='NAME=VALUE',
        help='learner-only loss coefficient override (entropy_coefficient, uniform_kl_coefficient); '
             'recorded in the distributed contract; must match on resume')
    parser.add_argument('--row-permutation-seed', type=int,
        help='use distributed rows (one rank on direct launch): shuffle streams within each block and frame '
             'using (seed, round, stream); must match on resume')
    # 2026-12-02 next-run recipe item 2: turn caps score as ties, loop telemetry.
    parser.add_argument('--cap-as-tie', action='store_true',
        help='a turn-capped game ends in a tie (outcome 0) and its rows train advantages and values; must match on resume')
    parser.add_argument('--loop-telemetry', action='store_true',
        help='per-round caps, game-length tail, Struggle and voluntary-switch runs by game class (report "loops")')
    # V2 next-run recipe item 3: the Gen 3 damage-calculator input layer (pokezero.damage_calc).
    parser.add_argument('--damage-calc', choices=('v1',),
        help='add the damage-calculator input layer (zero-initialized projection); recorded in the distributed '
             'contract, checkpoints and archives; must match on resume')
    parser.add_argument('--damage-calc-chunk', type=int, default=2048,
        help='rows per learner feature chunk (memory and speed only; features are identical for any chunk)')
    parser.add_argument('--damage-calc-cudagraph', action='store_true',
        help='replay a CUDA graph of the eager learner feature precompute per chunk (bitwise eager; the graph holds '
             'one chunk of working memory for the run)')
    # V5 inputs (workstream M/I): the calculator over the shared posterior's K1 classes (pokezero.v5_calc_model).
    parser.add_argument('--v5-calc', choices=('v1',),
        help='add the v5 calculator layer (21 blocks, zero output maps); uses per-format tables on mixtures or --v5-calc-k1 on single sources; exclusive with '
             '--damage-calc; recorded in the contract, checkpoints and archives; must match on resume')
    parser.add_argument('--v5-calc-k1', default=None, help="workstream P's frozen K1 class-table payload (tables.json)")
    parser.add_argument('--v5-calc-k1-sha256', default=None, help='its file sha256 (binding)')
    parser.add_argument('--v5-calc-chunk', type=int, default=4096,
        help='rows per learner feature chunk (memory and speed only; features are identical for any chunk)')
    parser.add_argument('--v5-calc-cudagraph', action='store_true',
        help='replay a CUDA graph of the eager v5 learner feature precompute per chunk (bitwise eager; the graph holds '
             'one chunk of working memory for the run)')
    parser.add_argument('--v5-calc-store', choices=('jax', 'torch'), default='jax',
        help='which calculator builds the learner store: the JAX calculator the actor runs (default; through DLPack) or the '
             'Torch one (memory and speed only)')
    parser.add_argument('--v5-calc-live-gate', type=int, default=None,
        help="collector: compute the v5 layer's features only for live lanes' rows, in calls of (tick rows / N) rows per "
             'level (one calculator program per level, looped); rows are bitwise the ungated collector (speed only)')
    parser.add_argument('--v5-calc-tail-rows', type=int, default=None,
        help='experimental mixture calculator row budget per call on the final non-refilling level only. '
             'Overrides the live gate there and omits the full-width fallback.')
    parser.add_argument('--collector-skip-dead-actors', action='store_true',
        help="collector tail layouts: skip the forward of an actor whose lanes have all finished (rows bitwise; speed "
             'only)')
    parser.add_argument('--v5-calc-packed', action='store_true',
        help="store the v5 layer's cell blocks packed (only units a row carries); batches are rebuilt dense, bitwise "
             'the dense store (memory only)')
    parser.add_argument('--arm', default='B', help='model shape for --config')
    parser.add_argument('--iterations', type=int, default=2, help='iterations for --config (1 or 2)')
    parser.add_argument('--smoke', action='store_true', help='required only for a declared short mixture smoke')
    parser.add_argument('--max-iterations', type=int, default=None, help='stop after this many declared iterations')
    parser.add_argument('--segment-outcome', action='store_true',
        help='publish the durable final outcome for the supervised Job')
    parser.add_argument('--segment-start', nargs=3, metavar=('ROUNDS', 'STATE_SHA256', 'ATTEMPT'),
        help='bind a supervised Job to its admitted pointer (0 - for a fresh segment)')
    parser.add_argument('--adopted-milestone-sha256s', nargs=2, metavar=('SHA256_1M', 'SHA256_2M'),
        help='original dispatch digests required for supervised 2M adoption')
    parser.add_argument('--material', nargs=5, metavar=('PLAN', 'PLAN_SHA', 'INDEX', 'MANIFEST', 'MANIFEST_SHA'),
        help='bind the supervised segment to its immutable address plan and material manifest')
    parser.add_argument('--lanes', type=int, default=2048)
    parser.add_argument('--retain-every-rounds', type=int, help='declared full checkpoint interval')
    parser.add_argument('--retain-last-committed', type=int, help='rolling committed checkpoints to keep (minimum 2)')
    parser.add_argument('--pin-completed-round', type=int, action='append', default=[],
                        help='additional one-based full checkpoint pin (repeatable)')
    parser.add_argument('--collector-min-lanes', type=int,
        help='Tail shrink floor, rounded up per actor group (default 128, capped at --lanes when omitted)')
    parser.add_argument('--mode', default='cudagraphs')
    parser.add_argument('--native-embedding-backward', action='store_true',
        help='opt in to native category-embedding backward; must match on resume')
    parser.add_argument('--learner-token-backward', nargs=2, metavar=('MODE', 'PARENT_CHECKPOINT_SHA256'),
        help='bind fixed-role-fp32-v1 at this committed native checkpoint; keep the same pair on resume')
    parser.add_argument('--fixed-token-startup', action='store_true',
        help='use the named scratch initializer as the fixed reduction anchor from update one')
    parser.add_argument('--fallback-random', action='store_true',
        help='opt in to compiler native random/dropout (compiled modes); must match on resume')
    parser.add_argument('--rank-state-digests', action='store_true',
        help='record per-rank state digests at every commit, require cross-rank agreement of parameters and optimizer '
             'state, and check the restored state against the record before the first resumed update')
    parser.add_argument('--learner-precision', choices=('float32', 'bfloat16'), default=None,
        help='explicit learner precision override; recorded in the effective plan and must match on resume')
    parser.add_argument('--learner-matmul-precision', choices=LEARNER_MATMUL_PRECISIONS, default=None,
        help='state the learner\'s Torch float32 matmul precision: highest (FP32, the default) or high (TF32, only for a '
             'plan that declares it); must equal the plan, the runtime document and Torch\'s setting')
    parser.add_argument('--lr-start', choices=SCALING_RULES,
        help='opt in to global-batch peak LR scaling and optional update warmup')
    parser.add_argument('--lr-warmup-updates', type=int,
        help='number of global optimizer updates to reach peak LR (default 0 with --lr-start)')
    parser.add_argument('--campaign-anneal', action='store_true',
        help='opt in to the 50M/75M LR cuts and automatic 90M–100M cooldown; requires LR-start warmup')
    parser.add_argument('--advance-campaign-step-at', type=int,
        help='apply an authorized advance at this exact committed game boundary on resume')
    # 2026-12-02 next-run recipe item 1: a continuous LR decay in place of the step cuts and the final cooldown.
    parser.add_argument('--lr-decay', metavar='SPEC',
        help='with --campaign-anneal: a continuous decay, ContinuousSchedule fields as shape:name=value,... (e.g. '
             'polynomial:end_game=100000000,end_fraction=0.009,exponent=0.6956) or a JSON object; recorded in the '
             'contract and every report; must match on resume')
    parser.add_argument('--lr-trunk', choices=LR_TRUNK_NAMES,
        help='with --campaign-anneal: a stable trunk (warmup, then the constant peak) in place of the step cuts and the '
             'final cooldown; it declares no horizon. The two names mean the same schedule; must be given on resume')
    parser.add_argument('--order', default='ordered')
    parser.add_argument('--row-order', choices=('tick', 'file'), default=None,
        help='tick: collection order; file (default for new runs): the file pipeline cache order (block, frame, row, owner). '
             'A resumed run keeps the order recorded in its state.json')
    parser.add_argument('--check-interval', type=int, default=64)
    parser.add_argument('--recipe', choices=('R5', 'R2', 'R2x1', 'R1'), default=None,
        help='explicit batch/epochs/LR package from the validated R5 reference; records the effective plan hash')
    parser.add_argument('--profile', choices=('v2-production',),
        help='select the V2 production defaults (freeze the Python heap after warmup)')
    parser.add_argument('--freeze-gc-after-warmup', action=argparse.BooleanOptionalAction, default=None,
        help='override the profile default for one heap freeze after the first completed round in this process')
    parser.add_argument('--compile-threads', type=int, default=16)
    parser.add_argument('--compile-rank0-first', action='store_true',
        help='multi-rank: rank 0 compiles each collector first; the other ranks then compile, reading its entries from '
             'the shared persistent compilation cache (host memory; compiled programs are unchanged)')
    parser.add_argument('--compile-slots', type=int, default=None,
        help='multi-rank: at most this many ranks compile a collector at once (host memory)')
    parser.add_argument('--restart-cache', choices=('record', 'require'), default=None,
        help='with JAX_COMPILATION_CACHE_DIR: record the persistent cache entries the collector compile used in '
             '<out>/restart-cache.json; require refuses to start unless that receipt matches this launch and every '
             'recorded entry is intact, and stops every rank before collection unless each one compiles its first '
             'collector from exactly the recorded entries (gpu_engine/restart_compilation_cache.py)')
    parser.add_argument('--audit-every', type=int, default=50)
    parser.add_argument('--torch-memory-fraction', type=float, default=0.45,
        help='Torch per-process GPU memory cap after the runtime probe (V2 also holds the row store in Torch); '
             '0 keeps the runtime declaration\'s torch_fraction. JAX keeps its own fraction')
    return parser


def parse_args(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    if args.v5_calc_tail_rows is not None and (args.v5_calc_tail_rows < 1 or args.restart_cache):
        parser.error('--v5-calc-tail-rows requires a positive row count and no restart receipt mode')
    if args.collector_min_lanes is None:
        args.collector_min_lanes = DEFAULT_MIN_LANES
    elif not 1 <= args.collector_min_lanes <= args.lanes:
        parser.error('--collector-min-lanes must be between 1 and --lanes')
    selector = bool(args.learner_token_backward and args.learner_token_backward[1] == MIXTURE_INITIALIZER)
    # The coordinator parses these same arguments before admitting or spawning ranks.
    if selector and not args.rank_state_digests:
        parser.error('mixture-initializer requires --rank-state-digests')
    if selector and (not args.fixed_token_startup or args.v5_calc != 'v1'
                     or (args.cooldown_child and args.fork_mode != 'specialize')):
        parser.error('mixture-initializer requires fixed mixture scratch or specialization')
    if args.fixed_token_startup and (not args.learner_token_backward or args.branch_from
                                     or args.cooldown_child and not selector):
        parser.error('--fixed-token-startup requires a fixed scratch initializer')
    if args.learner_token_backward:
        mode, parent_digest = args.learner_token_backward
        if mode != v2_fused_state.FIXED_ROLE_FP32 or not (selector or re.fullmatch('[a-f0-9]{64}', parent_digest)):
            parser.error('--learner-token-backward requires fixed-role-fp32-v1 and its parent checkpoint SHA-256')
        if not args.declaration or not (args.require_resume or args.fixed_token_startup) or args.adopt_2m_prefix_runtime:
            parser.error('--learner-token-backward requires a native --declaration --require-resume')
    if args.freeze_gc_after_warmup is None:
        args.freeze_gc_after_warmup = args.profile == 'v2-production'
    if args.lr_start is None and args.lr_warmup_updates is not None:
        parser.error('--lr-warmup-updates requires --lr-start')
    if args.lr_start is not None:
        try:
            args.lr_start = LRStart(args.lr_start, args.lr_warmup_updates or 0)
        except ValueError as error:
            parser.error(str(error))
    if args.campaign_anneal and (args.lr_start is None or args.lr_start.warmup_updates <= 0):
        parser.error('--campaign-anneal requires --lr-start and positive --lr-warmup-updates')
    if args.advance_campaign_step_at is not None and (not args.campaign_anneal or args.advance_campaign_step_at <= 0):
        parser.error('--advance-campaign-step-at requires --campaign-anneal and a positive boundary')
    specialize = args.fork_mode == 'specialize'
    own_clock = specialize and args.fork_lr_schedule == 'reset'   # a child with its own schedule, not the parent's
    if args.lr_decay is not None:
        if (not args.campaign_anneal or args.advance_campaign_step_at is not None
                or args.cooldown_child and not own_clock):
            parser.error('--lr-decay requires --campaign-anneal and excludes step advances and cooldown children')
        try:
            args.lr_decay = parse_lr_decay(args.lr_decay)
        except (TypeError, ValueError) as error:
            parser.error(f'--lr-decay: {error}')
    if args.lr_trunk is not None:
        if (not args.campaign_anneal or args.lr_decay is not None or args.advance_campaign_step_at is not None
                or args.cooldown_child and not own_clock):
            parser.error('--lr-trunk requires --campaign-anneal and excludes --lr-decay, step advances and cooldown '
                         'children')
        args.lr_trunk = LR_TRUNK
    if bool(args.cooldown_child) != bool(args.cooldown_parent_sha256):
        parser.error('--cooldown-child and --cooldown-parent-sha256 must be supplied together')
    if args.cooldown_parent_declaration and not args.cooldown_child:
        parser.error('--cooldown-parent-declaration requires --cooldown-child')
    if args.cooldown_child and (not args.campaign_anneal or args.advance_campaign_step_at is not None):
        parser.error('--cooldown-child needs --campaign-anneal and cannot advance a cut')
    fork = (args.fork_lr, args.fork_hold_games, args.fork_final_lr)
    if any(value is not None for value in fork):
        if not args.cooldown_child or any(value is None for value in fork):
            parser.error('--fork-lr, --fork-hold-games and --fork-final-lr go together on a cooldown child')
        if not (args.fork_lr > 0 and args.fork_final_lr > 0 and args.fork_hold_games >= 0):
            parser.error('re-warmed fork needs positive rates and a nonnegative hold')
    floor = (args.fork_tail_end_lr, args.fork_tail_floor_fraction)
    if args.fork_linear_tail:
        if not args.cooldown_child or any(value is not None for value in fork):
            parser.error('--fork-linear-tail needs --cooldown-child and excludes --fork-lr')
        if sum(value is not None for value in floor) != 1:
            parser.error('--fork-linear-tail needs exactly one of --fork-tail-end-lr and --fork-tail-floor-fraction')
        if (args.fork_tail_end_lr is not None and not (np.isfinite(args.fork_tail_end_lr) and args.fork_tail_end_lr > 0)
                or args.fork_tail_floor_fraction is not None and not 0 < args.fork_tail_floor_fraction < 1):
            parser.error('a linear tail ends above zero: a finite positive LR or a fraction in (0, 1)')
    elif any(value is not None for value in floor):
        parser.error('--fork-tail-end-lr and --fork-tail-floor-fraction require --fork-linear-tail')
    if specialize:
        scheduled = args.fork_linear_tail or args.fork_lr is not None
        if not args.cooldown_child or args.fork_optimizer is None or args.fork_lr_schedule is None:
            parser.error('--fork-mode specialize needs --cooldown-child, --fork-optimizer and --fork-lr-schedule')
        if (args.fork_lr_schedule == 'carry') != bool(scheduled):
            parser.error('--fork-lr-schedule carry needs --fork-lr or --fork-linear-tail; reset takes neither')
        if (args.fork_parent_games is None or args.fork_parent_games <= 0
                or not re.fullmatch('[a-f0-9]{64}', args.fork_parent_identity or '')):
            parser.error('--fork-mode specialize needs its parent gate and trunk: a positive --fork-parent-games and the '
                         '--fork-parent-identity SHA-256')
        if (args.fork_ancestor or args.frozen_opponent or args.branch_from or (args.learner_token_backward and not selector)
                or args.damage_calc or not args.declaration):
            parser.error('--fork-mode specialize needs a --declaration run and excludes --fork-ancestor, '
                         '--frozen-opponent, --branch-from, --learner-token-backward and --damage-calc')
    elif args.fork_optimizer is not None or args.fork_lr_schedule is not None:
        parser.error('--fork-optimizer and --fork-lr-schedule require --fork-mode specialize')
    elif args.fork_parent_games is not None or args.fork_parent_identity is not None:
        parser.error('--fork-parent-games and --fork-parent-identity require --fork-mode specialize')
    if args.fork_ancestor and not args.cooldown_child:
        parser.error('--fork-ancestor requires --cooldown-child')
    if args.frozen_opponent and not args.cooldown_child:
        parser.error('--frozen-opponent requires --cooldown-child')
    if args.learner_dropout is not None and not 0 <= args.learner_dropout < 1:
        parser.error('--learner-dropout must be in [0, 1)')
    branch = (args.branch_from, args.branch_round, args.branch_checkpoint_sha256)
    if any(value is not None for value in branch):
        if any(value is None for value in branch):
            parser.error('--branch-from, --branch-round and --branch-checkpoint-sha256 go together')
        if args.branch_round < 1 or not re.fullmatch(r'[a-f0-9]{64}', args.branch_checkpoint_sha256):
            parser.error('--branch-round must be positive and --branch-checkpoint-sha256 a SHA-256')
        if not args.declaration or args.adopt_2m_prefix_runtime:
            parser.error('a branch needs a supervised declaration and cannot adopt a prefix')
    overrides = {}
    for item in args.loss_override:
        name, _, value = item.partition('=')
        if name not in LOSS_OVERRIDE_FIELDS or name in overrides:
            parser.error(f'--loss-override names one of {sorted(LOSS_OVERRIDE_FIELDS)} once')
        try:
            number = float(value)
        except ValueError:
            parser.error('--loss-override needs a real value')
        if not np.isfinite(number) or number < 0:
            parser.error('--loss-override values must be finite and nonnegative')
        overrides[name] = number
    args.loss_override = dict(sorted(overrides.items()))
    args.checkpoint_retention = None
    if args.retain_every_rounds is not None or args.pin_completed_round or args.retain_last_committed is not None:
        from pokezero.multimeta_trunk import CheckpointRetention
        if not args.declaration or args.retain_every_rounds is None:
            parser.error('checkpoint pins require --declaration and --retain-every-rounds')
        try:
            args.checkpoint_retention = CheckpointRetention(args.retain_every_rounds, tuple(args.pin_completed_round),
                2 if args.retain_last_committed is None else args.retain_last_committed)
        except ValueError as error:
            parser.error(str(error))
    if args.row_permutation_seed is not None and not 0 <= args.row_permutation_seed < 2**63:
        parser.error('--row-permutation-seed must be a nonnegative 63-bit integer')
    if args.adopt_2m_prefix_runtime and (not args.require_resume or not args.campaign_anneal
                                        or args.cooldown_child or not args.declaration):
        parser.error('2M prefix adoption needs a required resume with a successor campaign declaration')
    if args.segment_start is not None:
        rounds, digest, attempt = args.segment_start
        if (not args.segment_outcome or not args.declaration or not re.fullmatch(r'[0-9]{1,5}', rounds)
                or not re.fullmatch(r'[1-9][0-9]{0,8}', attempt)):
            parser.error('--segment-start requires a supervised declaration, starting round and positive attempt')
        rounds = int(rounds)
        if (rounds == 0 and digest != '-') or (rounds > 0 and not re.fullmatch(r'[a-f0-9]{64}', digest)):
            parser.error('--segment-start requires the admitted state SHA-256 or - for a fresh segment')
        args.segment_start = (rounds, digest, int(attempt))
    if args.segment_start and args.adopt_2m_prefix_runtime and not args.adopted_milestone_sha256s:
        parser.error('supervised adoption requires the original 1M and 2M dispatch digests')
    if args.adopted_milestone_sha256s and (not args.adopt_2m_prefix_runtime or not all(
            re.fullmatch(r'[a-f0-9]{64}', digest) for digest in args.adopted_milestone_sha256s)):
        parser.error('--adopted-milestone-sha256s requires 2M adoption and two original digests')
    if args.material is not None and (args.config or args.segment_start is None or args.max_iterations is None):
        parser.error('--material requires a supervised declaration and finite segment boundaries')
    return args


def parse_lr_decay(text):
    """``--lr-decay`` value: a JSON object, or quote-free ``shape:name=value,...`` (launcher entries are unquoted)."""
    if text.lstrip().startswith('{'):
        raw = json.loads(text)
    else:
        shape, _, rest = text.partition(':')
        raw = dict(shape=shape)
        for item in filter(None, rest.split(',')):
            name, sep, value = item.partition('=')
            if not sep or name in raw:
                raise ValueError('expected shape:name=value,... with each name once')
            raw[name] = int(value) if name in ('end_game', 'knee_game') else float(value)
    if type(raw) is not dict:
        raise ValueError('a JSON object or shape:name=value,... is required')
    return ContinuousSchedule(**raw)


def _rank_zero(distribution, phase, action):
    """Complete an owned phase and share its outcome before peers advance."""
    if distribution is None:
        return action()
    result = error = None
    if distribution.rank == 0:
        try:
            result = action()
        except Exception as exc:
            error = exc
    result, failure = distribution.broadcast((result, None if error is None else (type(error).__name__, str(error))))
    if failure is not None:
        kind, message = failure
        error_type = ValueError if kind == 'ValueError' else RuntimeError
        raise error_type(f'{phase} failed on rank 0: {kind}: {message}') from error
    return result


def _validated_on_all_ranks(distribution, action):
    if distribution is None:
        return action()
    error = None
    try:
        result = action()
    except (Exception, SystemExit) as exc:
        error = exc
    failures = distribution.gather(None if error is None else (type(error).__name__, str(error)))
    for rank, failure in enumerate(failures):
        if failure is not None:
            kind, message = failure
            error_type = SystemExit if kind == 'SystemExit' else ValueError
            raise error_type(f'resume inputs failed on rank {rank}: {message}') from error
    return result


def _read_resume_manifest(out, args, segment_owner=None):
    try:
        pointer_data = (out / 'state.json').read_bytes()
    except FileNotFoundError:
        if args.require_resume:
            raise ValueError('--require-resume needs a committed state.json in --out')
        pointer_data = None
    state = None if pointer_data is None else v2_fused_state.read_state(
        out, include_full_reports=False, pointer_data=pointer_data)
    if args.segment_start is not None:
        v2_fused_state.verify_segment_start(state, pointer_data, args.segment_start[:2], segment_owner)
    return state


def _check_resume_bindings(saved, declaration_sha256, lr_start_policy, parent_binding, *, adopting=False):
    if not adopting and saved.get('declaration_sha256') != declaration_sha256:
        raise ValueError('original fused run declaration binding required')
    if saved.get('lr_start') != lr_start_policy:
        raise ValueError('resume requires the original fused LR-start declaration')
    if saved.get('cooldown_parent') != parent_binding:
        raise ValueError('resume requires its original cooldown parent binding')


def _load_committed_checkpoint(path, checkpoint_sha256, reports, args, **options):
    """Restore the latest snapshot with the original adoption SHA from the command line."""
    from pokezero import v2_trainer

    if args.learner_token_backward:
        options.update(learner_token_backward=args.learner_token_backward, committed_report=reports[-1])
    return v2_trainer.load_checkpoint(path, expected_checkpoint_sha256=checkpoint_sha256, **options)


def base_campaign_of(args):
    """The campaign a launch starts from: the declared stable trunk or continuous decay, else the original schedule."""
    if not args.campaign_anneal:
        return None
    if args.lr_trunk is not None:
        return stable_trunk()
    return args.lr_decay or CampaignSchedule()


def _frozen_parent_slots(root, state, declaration, child, snapshots, cut, mixture):
    """Resolve pins in the very same committed prefix as the fork checkpoint, even on cold resume."""
    from pokezero.mixture_runtime import ancestor_identity
    from pokezero.opponent_pool import OpponentPool
    from pokezero.v5_phasec import CAMPAIGN_GAMES_PER_ROUND
    from pokezero.v5_run import _sha
    from gpu_engine import mixture_actor

    pool = OpponentPool.from_metadata(child['opponent_pool'])
    pins = pool.frozen_ancestors
    pool.check_cut(CAMPAIGN_GAMES_PER_ROUND)
    identity = ancestor_identity(declaration)
    if (mixture is None or identity['declaration_identity'] != pins.parent_identity
            or declaration['run_id'] == child['run_id'] or cut.checkpoint_sha256 != pins.parent_checkpoint_sha256
            or (cut.iteration + 1) * CAMPAIGN_GAMES_PER_ROUND != pins.parent_games
            or declaration['mechanics_revision'] != child['mechanics_revision']
            or declaration.get('self_moves', False) is not child.get('self_moves', False)
            or _sha(declaration['model']) != _sha(child['model'])):
        raise ValueError('frozen parent declaration, model or fork cut differs')
    pool.check_model(_sha(child['model']))
    if (len(snapshots) != len(state['reports']) + 1 or any(s.iteration != i - 1 for i, s in enumerate(snapshots))
            or any(sum(b['games']['game_count'] for b in row) != CAMPAIGN_GAMES_PER_ROUND
                   for row in declaration['iterations'])):
        raise ValueError('frozen parent requires an ordered committed ledger')
    frozen = []
    horizon = len(declaration['iterations']) * CAMPAIGN_GAMES_PER_ROUND
    for number, pin in zip(pins.completed_rounds, pool.frozen, strict=True):
        snapshot = snapshots[number]
        report = state['reports'][number - 1]
        games = number * CAMPAIGN_GAMES_PER_ROUND
        window = dict(start_game=games - CAMPAIGN_GAMES_PER_ROUND, end_game=games, total_games=horizon)
        if (report['iteration'] != number - 1 or report.get('snapshot') != asdict(snapshot)
                or report['training']['lr_start']['declared_window'] != window
                or snapshot.archive_sha256 != pin.archive_sha256 or snapshot.checkpoint_sha256 != pin.checkpoint_sha256
                or snapshot.model_sha256 != pin.model_sha256):
            raise ValueError('frozen ancestor differs from the committed parent round')
        checkpoint = mixture_actor.verify_parent_checkpoint(
            root, snapshot, mixture, declaration['mechanics_revision'],
            declaration.get('self_moves', False), _parent_proof(root, state, snapshot, snapshot.checkpoint_sha256), window,
            version=declaration.get('set_posterior_law'),
            **(dict(declaration=declaration, startup=snapshots[0].checkpoint_sha256) if 'mixture_calc' in declaration else {}))
        frozen.append((snapshot, checkpoint))
    return dict(frozen_identity=identity, frozen=frozen, frozen_root=root,
                frozen_model=declaration['model'], frozen_self_moves=declaration.get('self_moves', False))


def specialize_parent(root, checkpoint_sha256, lr_start_policy, *, child_declaration, parent_declaration_path=None,
                      carry_schedule, parent_games, parent_declaration_identity):
    """Resolve the committed parent of a specialize fork: its snapshot, counters, writer receipt and own declarations.

    The model and the set source may differ from the child's (v2_trainer.load_specialized decides what may), so nothing
    here compares them. A parent that is itself a fork is refused: post-training starts from an uncooled trunk. The
    checkpoint must be the one at ``parent_games``, of the trunk whose declaration has ``parent_declaration_identity``.
    """
    from pokezero.v5_deferred_evaluation import read_evaluation_declaration
    from pokezero.set_source_mixture import read_declaration as read_mixture
    from pokezero.v5_run import Snapshot
    from pokezero.mixture_schedule import SMOKE_ROUNDS
    from pokezero.v5_phasec import CAMPAIGN_GAMES_PER_ROUND

    if child_declaration.get('smoke'):
        raise ValueError('cannot specialize a smoke child')
    root = root.resolve()
    state = v2_fused_state.read_state(root, include_full_reports=False)
    if 'frozen_ancestors' in child_declaration.get('opponent_pool', {}) and 'round_ledger' not in state:
        raise ValueError('frozen ancestors require the original compact parent round_ledger')
    if state.get('cooldown_parent') is not None:
        raise ValueError('a specialize parent must be an uncooled trunk, not itself a fork')
    if state.get('adopted_prefix') is not None:
        raise ValueError('a specialize parent cannot carry an adopted prefix')
    snapshots = [Snapshot(**payload) for payload in state['snapshots']]
    matches = [snapshot for snapshot in snapshots[1:] if snapshot.checkpoint_sha256 == checkpoint_sha256]
    if len(matches) != 1:
        raise ValueError('specialize requires one committed parent round with this checkpoint')
    snapshot = matches[0]
    report = state['reports'][snapshot.iteration]
    training = report['training']
    if report['iteration'] != snapshot.iteration or 'lr_start' not in training:
        raise ValueError('specialize requires a committed parent trained under an LR-start declaration')
    if carry_schedule and state.get('lr_start') != lr_start_policy:
        raise ValueError('carrying the LR schedule requires the parent LR-start policy')
    if not (root / snapshot.checkpoint).resolve().is_relative_to(root):
        raise ValueError('the specialize parent checkpoint must resolve within the parent output')
    declaration = read_evaluation_declaration(root, state['declaration_sha256'], fallback=parent_declaration_path)
    # An early checkpoint of a full trunk is eligible. Check the entire committed horizon.
    horizon = sum(batch['games']['game_count'] for batches in declaration['iterations'] for batch in batches)
    if declaration.get('smoke') or horizon in {n * CAMPAIGN_GAMES_PER_ROUND for n in SMOKE_ROUNDS}:
        raise ValueError('cannot specialize from a smoke parent')
    completed = len(state['reports'])
    if len(declaration['iterations']) < completed:
        raise ValueError('parent declaration does not cover the committed rounds')
    identity = v2_fused_state.declaration_identity(declaration)
    if identity != parent_declaration_identity:
        raise ValueError(f'the parent output was trained under declaration identity {identity}, not the intended trunk '
                         f'{parent_declaration_identity}')
    end_game = training['lr_start']['declared_window']['end_game']
    declared_games = sum(batch['games']['game_count'] for batches in declaration['iterations'][:snapshot.iteration + 1]
                         for batch in batches)
    if end_game != parent_games or declared_games != parent_games:
        raise ValueError(f'the parent checkpoint is at {end_game} games (declared: {declared_games}), not at the requested '
                         f'parent gate of {parent_games}')
    # The formats differ, so equal team or seed addresses would still be equal random streams: refuse any reuse. The
    # trunk may run on past this checkpoint, so its declared rounds are reserved whether or not they are committed.
    v2_fused_state.verify_disjoint_campaign_addresses(declaration['iterations'], child_declaration['iterations'])
    declared = {name: declaration.get(name) for name in ('set_source', 'mechanics_revision', 'set_posterior_law',
                                                         'v5_calc_sha256')}
    declared['set_source_mixture'] = read_mixture(declaration, context='specialize parent declaration')
    from types import SimpleNamespace
    from pokezero import mixture_layers as layers, v5_run as runs
    child_mix = read_mixture(child_declaration, context='specialize child')
    if ('mixture_law' in declaration or 'mixture_law' in child_declaration) and (
            child_mix is None or declared['set_source_mixture'] is None):
        raise ValueError('mixture law requires a mixture parent and child')
    if child_mix is not None and declared['set_source_mixture'] is not None:
        declared.update(layers.calc_options(declaration))
        producer = SimpleNamespace(**declared, self_moves=declaration.get('self_moves', False))
        child = SimpleNamespace(set_source_mixture=child_mix, mechanics_revision=child_declaration['mechanics_revision'],
                                set_posterior_law=child_declaration.get('set_posterior_law'),
                                self_moves=child_declaration.get('self_moves', False), **layers.calc_options(child_declaration))
        layers.read_layers(declaration, producer, 'specialize parent')
        layers.read_layers(child_declaration, child, 'specialize child')
        layers.compatible(producer, child)
        if layers.roots(child) and (report.get('snapshot') != asdict(snapshot)
                                    or runs._sha(declaration['model']) != runs._sha(child_declaration['model'])):
            raise ValueError('mixture parent cut or architecture differs')
    token_backward = v2_fused_state.token_backward(training.get('mode', {}))
    extra = {}
    if 'mixture_calc' in declared:
        startup = snapshots[0].checkpoint_sha256
        contract = v2_fused_state.token_backward_resume_contract(state, token_backward, startup, startup=True)
        if (contract['declared'].get('native_embedding_backward') is not True
                or contract['declared'].get('v5_calc_packed') is not True
                or contract['declared'].get('v5_calc_store') != 'jax'
                or contract['world_size'] != 4 or contract['global_batch_size'] != 2048
                or declaration.get('learner_token_backward') != token_backward
                or declaration.get('learner_matmul_precision') != 'highest'
                or any(contract['declared'].get(k) != v for k, v in layers.roots(producer).items())):
            raise ValueError('specialize parent fixed learner differs')
        from gpu_engine import mixture_actor
        from pokezero import mixture_runtime, v2_rank_state
        v2_rank_state.check_agreement(report.get('rank_state'), 4)
        pair = mixture_actor.verify_parent_checkpoint(
            root, snapshot, producer.set_source_mixture, producer.mechanics_revision, True, None,
            training['lr_start']['declared_window'], version=3, declaration=declaration, startup=startup)
        producer.model = mixture_actor.v5_model._config(declaration['model'])
        admission = mixture_runtime.ancestor_identity(declaration)
        admission.pop('declaration_identity')
        producer.train = SimpleNamespace(seed=declaration['train']['seed'])
        initial_binding = mixture_scratch_binding(producer, state['declaration_sha256'])
        verify_mixture_initializer(root, producer, snapshots[0], initial_binding, [], None, identity=admission)
        _, _, meta = mixture_actor._load(root / snapshot.archive, producer, producer.set_source_mixture,
            producer.mechanics_revision, [admission], snapshot.archive_sha256, checkpoint_sha256, numpy_only=True)
        if meta['trained_from'] != [] or (meta['checkpoint_metadata_sha256'], meta['tensor_sha256']) != pair:
            raise ValueError('parent cut archive differs from checkpoint')
        extra.update(parent_startup=startup, parent_report=report)
    else:
        check_cooldown_parent_token_backward(dict(learner_token_backward=token_backward))
    if child_mix is not None and 'mixture_law' in child_declaration:
        extra.update(child_layers=layers.roots(child), parent_layers=layers.roots(producer))
    if 'frozen_ancestors' in child_declaration.get('opponent_pool', {}):
        extra.update(_frozen_parent_slots(root, state, declaration, child_declaration, snapshots, snapshot,
                                         declared['set_source_mixture']))
    return dict(snapshot=snapshot, snapshot_record=asdict(snapshot), history=(), declaration=declared, **extra,
                origin=(training['steps'], training['rows'], end_game), row_order=state['row_order'],
                declaration_sha256=state['declaration_sha256'], declaration_identity=identity, parent_games=parent_games,
                learner_token_backward=token_backward,
                proof=_parent_proof(root, state, snapshot, checkpoint_sha256), roots={})


def training_lineage(parent_root, ancestor_root, *, parent_declaration_path=None):
    """The runs a child's weights descend from, nearest first, each read from the declaration it committed."""
    from pokezero.mixture_runtime import ancestor_identity
    from pokezero.v5_deferred_evaluation import read_evaluation_declaration
    lineage = []
    for root, fallback in ((parent_root, parent_declaration_path), (ancestor_root, None)):
        if root is not None:
            state = v2_fused_state.read_state(root, include_full_reports=False)
            lineage.append(ancestor_identity(read_evaluation_declaration(root, state['declaration_sha256'],
                                                                         fallback=fallback)))
    return lineage


def mixture_scratch_binding(plan, declaration_sha256):
    """What a fresh mixture run's own initializer receipt is bound to. ``weights_seed`` is the seed ``v5_training.create``
    initializes the weights from: the train config's, never the plan's selection seed."""
    from pokezero.mixture_layers import roots
    result = dict(fork_mode='mixture_scratch', declaration_sha256=declaration_sha256,
                  set_source_mixture_sha256=plan.set_source_mixture.sha256, weights_seed=plan.train.seed)
    result.update(roots(plan))
    return result


def create_mixture_scratch(plan, v2_config, binding, **options):
    """A fresh mixture run's runtime, initialized from the seed its receipt records."""
    from pokezero import v2_trainer as v2t
    from pokezero.mixture_layers import roots
    if any(binding.get(key) != value for key, value in roots(plan).items()):
        raise ValueError('mixture initializer layer roots differ')
    runtime = v2t.create(plan.model, plan.loss, plan.train, v2_config, enable_v5=True, self_moves=plan.self_moves,
                         set_posterior_law=getattr(plan, 'set_posterior_law', None),
                         mechanics_revision=plan.mechanics_revision, set_source_mixture=plan.set_source_mixture, **options)
    if runtime.train_config.seed != binding['weights_seed']:
        raise ValueError(f"the weights were initialized from seed {runtime.train_config.seed}, but the receipt records "
                         f"{binding['weights_seed']}")
    return runtime


def publish_specialized_initializer(out, runtime, plan, binding, distribution, *, model_sha256, run_declaration,
                                    lineage=None):
    """Save and export the specialized runtime as the child's own iteration -1 snapshot, then publish its receipt.

    Written once, before the first round. The parent's actor cannot be that snapshot: it declares the parent's set
    source, and every actor load compares declarations. A fresh mixture run publishes its first snapshot here too: no
    reference run can declare its mixture.
    """
    from pokezero import checkpoint_self_moves as encoding, v2_trainer as v2t
    from pokezero.v5_deferred_evaluation import sync_actor
    from pokezero.v5_run import Snapshot, _json, _publish
    from pokezero.set_source_mixture import refuse_actor_export
    if getattr(plan, 'set_source_mixture', None) is None:
        refuse_actor_export(runtime, context='specialized initializer')
    name = _rank_zero(distribution, 'specialize attempt', lambda: f'specialized-{uuid.uuid4().hex}')
    checkpoint = out / 'artifacts' / f'{name}.pt'
    archive = out / 'artifacts' / f'{name}.npz'
    receipt = v2t.save_checkpoint(checkpoint, runtime, run_declaration=run_declaration)

    def export_initializer():
        metadata = export_run_actor(plan, checkpoint, archive, checkpoint_sha256=receipt['sha256'], lineage=lineage,
            binding=binding,
            off_provenance=None if plan.self_moves else encoding.off_from_receipt(receipt['encoding_receipt']))
        sync_actor(archive)
        record = asdict(Snapshot(iteration=-1, checkpoint=str(checkpoint.relative_to(out)),
            checkpoint_sha256=receipt['sha256'], archive=str(archive.relative_to(out)),
            archive_sha256=metadata['weights_archive_sha256'], model_sha256=model_sha256))
        _publish(out / v2_fused_state.SPECIALIZE_RECEIPT, _json(dict(binding=binding, snapshot=record)).encode())
        return record

    return Snapshot(**_rank_zero(distribution, 'specialized initializer', export_initializer))


def _parent_proof(root, state, snapshot, checkpoint_sha256):
    """The parent checkpoint's writer receipt, re-rooted at the parent output."""
    proof = state.get('checkpoint_encoding_receipts', {}).get(checkpoint_sha256)
    if proof is not None:
        receipt_relative = Path(snapshot.checkpoint + '.encoding.json')
        target = (root / receipt_relative).resolve()
        original = Path(proof['path'])
        if not target.is_relative_to(root):
            raise ValueError('cooldown writer receipt does not belong to the parent checkpoint')
        if original != Path('/out') / receipt_relative and original.resolve() != target:
            try:
                same_receipt = original.samefile(target)
            except OSError:
                same_receipt = False
            if not same_receipt:
                raise ValueError('cooldown writer receipt does not belong to the parent checkpoint')
        proof = dict(proof, path=str(target))
    return proof


def chained_cooldown_parent(root, state, checkpoint_sha256, model_sha256, lr_start_policy, cooldown_games, *,
                            ancestor_root, child_declaration=None, parent_declaration_path=None):
    """Resolve the final checkpoint of a completed re-warmed fork as the parent of a continuation.

    The fork's own parent (``ancestor_root``) is resolved with ``cooldown_parent`` and must reproduce the
    fork's committed parent binding exactly. The continuation inherits the opponent history the fork itself
    would see next: the ancestor's history, the ancestor checkpoint, then the fork's own rounds, all on the
    ancestor's global iteration axis, so anchor slots keep their spacing across the chain.
    """
    from pokezero.v5_phasec import CAMPAIGN_COOLDOWN_GAMES_BY_PARENT
    from pokezero.v5_run import Snapshot, _sha

    if ancestor_root is None:
        raise ValueError('a parent that is itself a fork needs its --fork-ancestor output')
    binding = state['cooldown_parent']
    raw = state.get('campaign_schedule')
    campaign = CampaignSchedule(**raw) if raw is not None else None
    if campaign is None or campaign.cooldown is None or campaign.cooldown.hold_rate is None:
        raise ValueError('a chained cooldown parent must be a re-warmed fork')
    if campaign.cooldown.parent.sha256 != binding['snapshot']['checkpoint_sha256']:
        raise ValueError('re-warmed fork schedule differs from its parent binding')
    ancestor = cooldown_parent(ancestor_root, binding['snapshot']['checkpoint_sha256'], model_sha256, lr_start_policy,
                               campaign.cooldown.end_game - campaign.cooldown.parent.declared_games)
    reproduced = dict(snapshot=asdict(ancestor['snapshot']), origin=list(ancestor['origin']),
                      history_sha256=_sha(ancestor['history']))
    if reproduced != binding:
        raise ValueError('cooldown ancestor does not reproduce the parent fork binding')
    offset = ancestor['snapshot'].iteration + 1
    snapshots = [Snapshot(**payload) for payload in state['snapshots']]
    if snapshots[0] != replace(ancestor['snapshot'], iteration=-1):
        raise ValueError('parent fork initializer differs from its ancestor checkpoint')
    matches = [snapshot for snapshot in snapshots[1:] if snapshot.checkpoint_sha256 == checkpoint_sha256]
    if len(matches) != 1 or matches[0].model_sha256 != model_sha256 or state.get('lr_start') != lr_start_policy:
        raise ValueError('cooldown requires a committed parent with the same model and LR-start policy')
    local = matches[0]
    reports = state['reports'][:local.iteration + 1]
    if not reports or len(reports) != local.iteration + 1 or reports[-1]['iteration'] != local.iteration:
        raise ValueError('cooldown parent must be at a committed campaign decision boundary')
    training = reports[-1]['training']
    start_game = training['lr_start']['declared_window']['end_game']
    if CampaignSchedule(**training['campaign_schedule']) != campaign or start_game != campaign.cooldown.end_game:
        raise ValueError('a chained cooldown parent must be the final checkpoint of its completed fork')
    if CAMPAIGN_COOLDOWN_GAMES_BY_PARENT.get(start_game) != cooldown_games:
        raise ValueError('cooldown duration differs from the declared campaign decision boundary')
    if child_declaration is not None:
        from pokezero.v5_deferred_evaluation import read_evaluation_declaration
        if state.get('adopted_prefix') is not None:
            raise ValueError('a chained cooldown parent cannot carry an adopted prefix')
        declaration = read_evaluation_declaration(root, state['declaration_sha256'], fallback=parent_declaration_path)
        completed_rounds = len(state['reports'])
        if len(declaration['iterations']) < completed_rounds:
            raise ValueError('parent declaration does not cover the committed rounds')
        v2_fused_state.verify_disjoint_campaign_addresses(declaration['iterations'][:completed_rounds],
                                                          child_declaration['iterations'])
    own = [snapshot for snapshot in snapshots[1:] if snapshot.iteration < local.iteration]
    paths = [local.checkpoint, local.archive, *(item.archive for item in own)]
    if any(not (root / path).resolve().is_relative_to(root) for path in paths):
        raise ValueError('cooldown inputs must resolve within the parent output')
    history = [*ancestor['history'], ancestor['snapshot'],
               *(replace(item, iteration=item.iteration + offset) for item in own)]
    iterations = [item.iteration for item in history]
    if iterations != sorted(set(iterations)) or iterations[-1] >= local.iteration + offset:
        raise ValueError('chained opponent history must be strictly ordered before the parent checkpoint')
    roots = dict(ancestor['roots'])
    roots.update({item.archive_sha256: root for item in (*own, local)})
    return dict(snapshot=replace(local, iteration=local.iteration + offset), history=history,
                learner_token_backward=v2_fused_state.token_backward(training.get('mode', {})),
                origin=(training['steps'], training['rows'], start_game), campaign=campaign,
                proof=_parent_proof(root, state, local, checkpoint_sha256), row_order=state['row_order'],
                roots=roots, ancestor=binding)


def cooldown_parent(root, checkpoint_sha256, model_sha256, lr_start_policy, cooldown_games, *,
                    child_declaration=None, parent_declaration_path=None, ancestor_root=None, linear_tail=False):
    """Resolve one committed decision checkpoint and its warmed opponent history. ``linear_tail`` also admits the
    declared tail durations (v5_phasec.fork_duration_supported), and only from an uncooled parent."""
    from pokezero.v5_phasec import CAMPAIGN_GAMES_PER_ROUND, fork_duration_supported
    from pokezero.v5_run import Snapshot

    root = root.resolve()
    state = v2_fused_state.read_state(root, include_full_reports=False)
    if state.get('cooldown_parent') is not None:
        if linear_tail:
            raise ValueError('a linear tail branches from an uncooled trunk, not from another fork')
        return chained_cooldown_parent(
            root, state, checkpoint_sha256, model_sha256, lr_start_policy, cooldown_games,
            ancestor_root=None if ancestor_root is None else Path(ancestor_root).resolve(),
            child_declaration=child_declaration, parent_declaration_path=parent_declaration_path)
    if ancestor_root is not None:
        raise ValueError('--fork-ancestor applies only to a parent that is itself a fork')
    snapshots = [Snapshot(**payload) for payload in state['snapshots']]
    matches = [snapshot for snapshot in snapshots[1:] if snapshot.checkpoint_sha256 == checkpoint_sha256]
    if len(matches) != 1 or matches[0].model_sha256 != model_sha256 or state.get('lr_start') != lr_start_policy:
        raise ValueError('cooldown requires a committed parent with the same model and LR-start policy')
    snapshot = matches[0]
    reports = state['reports'][:snapshot.iteration + 1]
    parent_games = CAMPAIGN_GAMES_PER_ROUND * (snapshot.iteration + 1)
    if not reports or len(reports) != snapshot.iteration + 1 or reports[-1]['iteration'] != snapshot.iteration:
        raise ValueError('cooldown parent must be at a committed campaign decision boundary')
    if not fork_duration_supported(parent_games, cooldown_games, linear_tail=linear_tail):
        raise ValueError('cooldown duration differs from the declared campaign decision boundary')
    if child_declaration is not None:
        from pokezero.v5_deferred_evaluation import read_evaluation_declaration
        declaration = read_evaluation_declaration(root, state['declaration_sha256'], fallback=parent_declaration_path)
        completed_rounds = len(state['reports'])
        if len(declaration['iterations']) < completed_rounds:
            raise ValueError('parent declaration does not cover the committed rounds')
        prefix = state.get('adopted_prefix')
        if prefix is None:
            occupied = declaration['iterations'][:completed_rounds]
        else:
            # Reserve the parent's future rounds so a fork remains valid as the main line advances.
            occupied = list(declaration['iterations'])
            original = read_evaluation_declaration(root, prefix['previous_declaration_sha256'])
            occupied.extend(original['iterations'][prefix['rounds']:S0_RESERVED_ROUNDS])
        v2_fused_state.verify_disjoint_campaign_addresses(occupied, child_declaration['iterations'])
    training = reports[-1]['training']
    campaign = campaign_from_dict(training['campaign_schedule'])   # a continuous-decay parent has its own record type
    start_game = training['lr_start']['declared_window']['end_game']
    if start_game != parent_games or campaign.cooldown is not None:
        raise ValueError('cooldown parent must belong to the uncooled campaign')
    warmup = next((row['iteration'] for row in reports
                   if row['training']['steps'] >= lr_start_policy['warmup_updates']), None)
    if warmup is None:
        raise ValueError('cooldown requires a parent past warmup')
    history = [item for item in snapshots[1:] if warmup <= item.iteration < snapshot.iteration]
    paths = [snapshot.checkpoint, snapshot.archive, *(item.archive for item in history)]
    if any(not (root / path).resolve().is_relative_to(root) for path in paths):
        raise ValueError('cooldown inputs must resolve within the parent output')
    return dict(snapshot=snapshot, history=history, origin=(training['steps'], training['rows'], start_game),
                learner_token_backward=v2_fused_state.token_backward(training.get('mode', {})),
                campaign=campaign, proof=_parent_proof(root, state, snapshot, checkpoint_sha256),
                row_order=state['row_order'],
                roots={item.archive_sha256: root for item in (*history, snapshot)})


def adopt_2m_prefix(out, args, saved, plan, material=None):
    """Authorize one in-place declaration transition while keeping the committed state intact."""
    from gpu_engine.source_provenance import verify_constructor_pool_prefix
    from pokezero import v5_worker as worker
    from pokezero.v5_deferred_evaluation import read_evaluation_declaration

    previous_digest = saved['declaration_sha256']
    original = read_evaluation_declaration(out, previous_digest)
    successor = plan.manifest()
    v2_fused_state.verify_campaign_prefix(original, successor, saved)
    ranges = v2_fused_state.campaign_batch_addresses

    # S0a cooled children already used rounds 101–120 of the original bank.
    reserved = [ranges(batch) for round_ in original['iterations'][:S0_RESERVED_ROUNDS] for batch in round_]
    frontier = [max(start + size for start, size in column) for column in zip(*reserved, strict=True)]
    frontier_before_extension = frontier[2]
    for round_ in successor['iterations'][100:]:
        for batch in round_:
            for index, (start, size) in enumerate(ranges(batch)):
                if start < frontier[index]:
                    raise ValueError('successor reuses a committed or cooled-child roster or RNG address')
                frontier[index] = start + size

    previous_runtime_ref = dict(path=str(Path(args.adopt_2m_prefix_runtime).resolve()),
                                sha256=saved['distribution']['declared']['runtime_sha256'])
    previous_runtime = worker._record(previous_runtime_ref)
    new_runtime = worker._record(dict(path=str(Path(args.runtime).resolve()), sha256=args.runtime_sha256))
    mutable = {'source_commit', 'constructor_pool', 'gender_policy'}
    fixed = [{key: value for key, value in item.items() if key not in mutable}
             for item in (previous_runtime, new_runtime)]
    if fixed[0] != fixed[1]:
        raise ValueError('campaign adoption changes the original training runtime contract')
    pools = [item['constructor_pool'] for item in (previous_runtime, new_runtime)]
    expected = successor['pool_sha256'] if material is None else original['pool_sha256']
    if [pool['sha256'] for pool in pools] != [original['pool_sha256'], expected]:
        raise ValueError('campaign adoption constructor pool binding differs')

    gender_contracts = []
    for runtime, pool in zip((previous_runtime, new_runtime), pools, strict=True):
        policy = worker._record(runtime['gender_policy'])
        if policy['provenance'].pop('pool_sha256') != pool['sha256']:
            raise ValueError('campaign adoption GPU gender policy binds a different pool')
        gender_contracts.append(policy)
    if gender_contracts[0] != gender_contracts[1]:
        raise ValueError('campaign adoption changes original gender constructor semantics')

    last_prefix = original['iterations'][99][-1]['games']
    team_end = last_prefix['team_start'] + 2 * last_prefix['game_count']
    last_successor = successor['iterations'][-1][-1]['games']
    successor_end = last_successor['team_start'] + 2 * last_successor['game_count']
    if material is None:
        verify_constructor_pool_prefix(*pools, team_end, successor_teams=successor_end)
    else:
        _, address_plan, _ = material
        if pools[0] != pools[1] or address_plan['preserved_team_rows'] != frontier_before_extension:
            raise ValueError('stream adoption requires every reserved constructor row from the original pool')
        worker._record(pools[0], json_value=False)
    return dict(rounds=100, previous_total_games=5_000_000, previous_declaration_sha256=previous_digest,
                previous_runtime_sha256=previous_runtime_ref['sha256'])


# Launch-time checks of the fixed token backward declaration, one per decision point in main(); each is tested directly.
def check_token_backward_ranks(args, distribution):
    if args.learner_token_backward and (distribution is None or distribution.world_size != 4):
        raise ValueError('scale learner token backward requires four distributed learner ranks')


def check_token_backward_plan(plan, distribution, matmul_precision):
    if (not getattr(plan, 'compact', False) or plan.train.precision != 'float32' or matmul_precision != 'highest'
            or plan.model.width != 512 or plan.train.batch_size // distribution.world_size != 512):
        raise ValueError('scale token backward requires the compact FP32-highest campaign, width 512 and 512 rows per rank')


def check_declared_token_backward(plan, args):
    """A plan that DECLARES its learner token backward is fixed from its first update: every launch, fresh or resumed,
    uses exactly that mode with --fixed-token-startup (so the otherwise legal adoption at a committed cut is refused).
    An undeclared plan is unchanged."""
    declared = getattr(plan, 'learner_token_backward', None)
    if declared is None:
        return
    if not getattr(plan, 'compact', False):
        raise ValueError('declared learner token backward requires a compact plan')
    if not args.learner_token_backward or args.learner_token_backward[0] != declared:
        raise ValueError(f'the plan declares learner token backward {declared!r}; every launch needs '
                         f'--learner-token-backward {declared} with --fixed-token-startup')
    if not args.fixed_token_startup:
        raise ValueError(f'the plan declares learner token backward {declared!r}, which requires --fixed-token-startup '
                         'on every launch: fixed from update one')


def verify_mixture_initializer(out, plan, first, binding, lineage, runtime, *, identity=None):
    """Verify the local -1 pair before admitting its SHA as the fixed-backward parent."""
    from gpu_engine import mixture_actor
    from pokezero import mixture_layers, mixture_v5_calc, v2_trainer, v5_run
    from pokezero.checkpoint_self_moves import checked_checkpoint
    if (first is None or first.iteration != -1 or first.model_sha256 != v5_run._sha(plan.model.metadata())
            or v2_fused_state.read_specialize_receipt(out, binding, committed=True) != asdict(first)):
        raise ValueError('mixture initializer receipt or model differs')
    path, archive = mixture_actor.parent_artifacts(out, first)
    checked = checked_checkpoint(path, expected_checkpoint_sha256=first.checkpoint_sha256)
    mixture_layers.read_layers(checked.metadata, plan, 'mixture initializer')
    mixture_v5_calc.checkpoint_bundle(checked.payload, plan)
    section = checked.payload['v2']
    cfg, anchor = v2_trainer._read_checkpoint_config(section['config'], checked.metadata)
    if (checked.payload['metadata_sha256'] != v5_run._sha(checked.metadata)
            or section['schema'] != v2_trainer.V2_SCHEMA or checked.payload['v2_sha256'] != v2_trainer._v2_digest(section)
            or section['world_size'] != 4 or len(section['rng_by_rank']) != 4
            or any(type(rng) is not dict or set(rng) != {'torch_cpu', 'torch_cuda', 'python', 'numpy'}
                   for rng in section['rng_by_rank'])
            or anchor is not None or cfg.mode == 'reference' or not cfg.distributed_rows
            or not cfg.native_embedding_backward or cfg.order != 'ordered'
            or checked.metadata['training']['precision'] != 'float32' or checked.metadata['training']['batch_size'] != 2048):
        raise ValueError('mixture initializer must precede fixed backward on all four ranks')
    from pokezero.mixture_runtime import training_identity
    _, _, metadata = mixture_actor._load(archive, plan, plan.set_source_mixture, plan.mechanics_revision,
        [training_identity(plan) if identity is None else identity], first.archive_sha256, first.checkpoint_sha256, numpy_only=True)
    state = checked.payload['state_dict']
    arrays = {name: value.detach().cpu().numpy() for name, value in state.items()}
    weights = mixture_actor._validate(arrays, plan.model, plan, checkpoint=True)
    if (metadata['checkpoint_metadata_sha256'] != checked.payload['metadata_sha256']
            or metadata['trained_from'] != lineage or metadata['tensor_sha256'] != mixture_actor._digests(weights)
            or metadata.get('parent_checkpoint_sha256') != binding.get('snapshot', {}).get('checkpoint_sha256')):
        raise ValueError('mixture initializer archive differs from checkpoint or parent')
    if runtime is not None:
        from pokezero.v2_rank_state import digest
        if (cfg != runtime.v2_config or digest(section['rng_by_rank'][runtime.rank]) != digest(runtime.rng)
                or digest(checked.payload['optimizer_state']) != digest(v2_trainer._canonical_optimizer_state(runtime.optimizer))):
            raise ValueError('published mixture initializer optimizer, rank RNG or learner settings differ')
        current = runtime.model.state_dict()
        if (state.keys() != current.keys() or any(
                arrays[k].tobytes() != value.detach().cpu().numpy().tobytes() for k, value in current.items())):
            raise ValueError('published mixture initializer differs from the reconstructed seed or parent cut')
    return checked.sha256


def check_effective_learner(runtime, startup, mode):
    import torch
    cfg = runtime.v2_config
    modules = list(runtime.model.modules())
    dropout = [m.p for m in modules if isinstance(m, torch.nn.Dropout)]
    attention = [m.dropout for m in modules if isinstance(m, torch.nn.MultiheadAttention)]
    if (runtime.model_config.dropout != 0 or any(dropout + attention)
            or len(dropout) != runtime.model_config.layers or len(attention) != runtime.model_config.layers
            or runtime.world_size != 4 or runtime.train_config.batch_size != 2048
            or runtime.train_config.precision != 'float32' or torch.get_float32_matmul_precision() != 'highest'
            or not cfg.native_embedding_backward or cfg.mode != mode or cfg.mode == 'reference' or cfg.order != 'ordered'
            or not cfg.distributed_rows or runtime.learner_token_backward != v2_fused_state.FIXED_ROLE_FP32
            or runtime._token_backward_parent_sha256 != startup):
        raise ValueError('effective mixture learner differs from fixed Arm-2 startup')


def check_fixed_startup_anchor(args, first):
    if args.fixed_token_startup and first.checkpoint_sha256 != args.learner_token_backward[1]:
        raise ValueError('fixed startup requires the original reference checkpoint SHA-256')


def check_token_backward_resume_owner(args, own_checkpoint):
    if args.learner_token_backward and not own_checkpoint:
        raise ValueError('scale token backward needs a native resume of this run, outside branch warm-start')


def check_cooldown_parent_token_backward(parent):
    if parent['learner_token_backward'] is not None:
        raise ValueError('a fixed token backward checkpoint requires a native resume')


def _refuse(receipt, gate, distribution, evidence, message):
    """Raise a gate refusal on this rank, first writing this rank's durable receipt when a receipt context is given.

    ``receipt`` is ``dict(out=, attempt=, committed_rounds=, checkpoint_sha256=)`` from main(); None writes nothing.
    The gate has decided: a failure to publish the receipt never changes that. It is chained into the refusal, and the
    rank still exits with the reserved code.
    """
    from pokezero.v2_gate_refusal import GateRefusal, write_receipt
    if receipt is not None:
        try:
            write_receipt(receipt['out'], attempt=receipt['attempt'], gate=gate,
                          rank=0 if distribution is None else distribution.rank,
                          world_size=1 if distribution is None else distribution.world_size,
                          committed_rounds=receipt['committed_rounds'], checkpoint_sha256=receipt['checkpoint_sha256'],
                          evidence=evidence)
        except Exception as failure:   # noqa: BLE001 - publication never turns a refusal into another outcome
            raise GateRefusal(f'{message} (the refusal receipt could not be published: '
                              f'{type(failure).__name__}: {failure})') from failure
    raise GateRefusal(message)


def committed_rank_state(runtime, distribution, receipt=None):
    """Every rank's digests at the committing synchronisation; parameters and optimizer state must agree."""
    from pokezero import v2_rank_state
    try:
        shared = (v2_rank_state.rank_state(runtime), None)
    except Exception as error:   # noqa: BLE001 - every rank learns of any rank's failure before anyone proceeds
        shared = (None, f'{type(error).__name__}: {error}')
    gathered = [shared] if distribution is None else distribution.gather(shared)
    world_size = 1 if distribution is None else distribution.world_size
    evidence = [dict(rank=rank, current=state, recorded=None, error=failure)
                for rank, (state, failure) in enumerate(gathered)]
    for rank, (_, failure) in enumerate(gathered):
        if failure is not None:
            _refuse(receipt, 'commit_agreement', distribution, evidence,
                    f'rank state digest failed on rank {rank}: {failure}')
    try:
        return v2_rank_state.check_agreement([state for state, _ in gathered], world_size)
    except ValueError as error:
        _refuse(receipt, 'commit_agreement', distribution, evidence, str(error))


def check_restored_rank_state(runtime, reports, own_checkpoint, distribution, receipt=None):
    """Before the first resumed update, on every rank: the restored state equals this rank's committed record."""
    from pokezero import v2_rank_state
    world_size = 1 if distribution is None else distribution.world_size
    rank = 0 if distribution is None else distribution.rank
    current = recorded = error = None
    try:
        if not own_checkpoint or not reports:
            raise ValueError('rank state digests check only a native resume of a committed round')
        recorded = v2_rank_state.checked_records(reports[-1].get('rank_state'), world_size)[rank]
        current = v2_rank_state.rank_state(runtime)
    except Exception as failure:   # noqa: BLE001 - shared with every rank, as the other resume checks are
        # The record could not be established: the error text is the evidence. A record mismatch is not caught here:
        # the two records themselves are its evidence.
        error = f'{failure}' if isinstance(failure, ValueError) else f'{type(failure).__name__}: {failure}'
        current = None
    shared = dict(rank=rank, current=current, recorded=recorded, error=error)
    gathered = [shared] if distribution is None else distribution.gather(shared)
    for entry in gathered:
        message = entry['error']
        if message is None:
            try:
                v2_rank_state.check_restored(entry['current'], entry['recorded'])
            except ValueError as mismatch:
                message = str(mismatch)
        if message is not None:
            _refuse(receipt, 'restore', distribution, gathered, f"resume inputs failed on rank {entry['rank']}: {message}")
    return current


def load_scratch_weights(runtime, path, initializer, proof, initial_train, *, checkpoint_sha256, run_declaration,
                         fixed_request=None, provenance=None):
    """Load verified original weights and bind the same scratch lineage on every learner rank.

    ``run_declaration``: the ADMITTED PLAN's (set source, mechanics revision, law version, calculator commitment), never
    the runtime's; the initializer checkpoint's declarations are compared with it (gpu_engine.v2_bench_trainer).
    ``provenance``: a declared run's proof of the initializer's pre-layer provenance (gpu_engine.layer_provenance)."""
    from gpu_engine import v2_bench_trainer as bench
    from gpu_engine.v2_distributed import Distribution
    from pokezero import checkpoint_self_moves as encoding, v2_trainer as trainer
    distribution = Distribution(runtime.rank, runtime.world_size, runtime.process_group) if runtime.world_size > 1 else None

    def verify():
        if (runtime.learner_token_backward is not None or runtime.steps or runtime.rows
                or runtime.cursor is not None or runtime.window is not None or runtime.order is not None):
            raise ValueError('scratch weights must be loaded into a fresh, unbound runtime')
        model, loss, train, weights, loaded = bench.configurations(
            path, expected_checkpoint_sha256=checkpoint_sha256, expected_self_moves=runtime.self_moves,
            off_provenance=proof, weights_only_initializer=initializer, run_declaration=run_declaration,
            **({} if provenance is None else dict(provenance=provenance)))
        if (model, loss, train) != (runtime.model_config, runtime.loss_config, initial_train):
            raise ValueError('initial checkpoint recipe differs from plan')
        if fixed_request is not None and (
                type(initializer) is not encoding.WeightsOnlyInitializer or not isinstance(fixed_request, (list, tuple))
                or tuple(fixed_request) != (trainer.FIXED_ROLE_FP32, checkpoint_sha256)
                or loaded['checkpoint_sha256'] != checkpoint_sha256
                or runtime.world_size != 4 or not runtime.v2_config.distributed_rows
                or runtime.v2_config.mode == 'reference' or runtime.train_config.precision != 'float32'):
            raise ValueError('fixed scratch startup requires the verified initializer and a fresh four-rank FP32 learner')
        return weights

    weights = _validated_on_all_ranks(distribution, verify)
    if distribution is not None:
        binding = (checkpoint_sha256, tuple(fixed_request) if fixed_request else None)
        if any(other != binding for other in distribution.gather(binding)):
            raise ValueError('ranks must use the same scratch initializer and fixed gradient mode')
    if runtime.v5_calc is not None:
        from pokezero import v5_calc_model as layer
        missing, unexpected = runtime.model.load_state_dict(weights, strict=False)
        if set(missing) != set(layer.layer_keys(runtime.model_config.width)) or unexpected:
            raise ValueError('initializer plus the v5 calculator layer must add exactly the layer')
    elif runtime.damage_calc is not None:
        from pokezero import damage_calc_model as layer
        missing, unexpected = runtime.model.load_state_dict(weights, strict=False)
        if set(missing) != set(layer.PARAM_KEYS) or unexpected:
            raise ValueError('initializer plus damage-calc projection must add exactly the projection')
    else:
        runtime.model.load_state_dict(weights)
    if fixed_request is not None:
        runtime._token_backward_parent_sha256 = checkpoint_sha256


def _gc_cache_state(mixture_collector, collectors):
    """Monotonic count of long-lived collector and executable cache entries."""
    if mixture_collector is not None:
        return (len(mixture_collector.collectors), int(mixture_collector.executables.chunk_compilations))
    return (len(collectors), 0)


def _should_freeze_gc(enabled, iteration, first, cache_state, frozen_cache):
    """Freeze long-lived warmup objects after the first round and whenever a new collector/bucket caches."""
    if not enabled:
        return False
    if iteration == first or frozen_cache is None:
        return True
    return cache_state[0] > frozen_cache[0] or cache_state[1] > frozen_cache[1]


def main(argv=None, *, distribution=None):
    args = parse_args(argv)
    lr_start = args.lr_start
    if bool(args.config) == bool(args.declaration):raise SystemExit('exactly one of --config or --declaration')
    out = Path(args.out)
    parent_root = Path(args.cooldown_child).resolve() if args.cooldown_child else None
    v2_fused_state.validate_output(out, parent_root)
    if args.rank_state_digests:
        # Before any learner is created or restored: refuse while any gate refusal evidence is recorded here, from any
        # attempt, until a person clears it (pokezero.v2_gate_refusal).
        from pokezero.v2_gate_refusal import refuse_uncleared
        refuse_uncleared(out)
    ancestor_root = Path(args.fork_ancestor).resolve() if args.fork_ancestor else None
    if ancestor_root is not None:
        v2_fused_state.validate_output(out, ancestor_root)
    branch_root = Path(args.branch_from).resolve() if args.branch_from else None
    if branch_root is not None:
        v2_fused_state.validate_output(out, branch_root)
        if distribution is None:
            raise ValueError('a branch requires the distributed fused worker')
    state_path = out / 'state.json'
    segment_job = None
    if args.segment_outcome:
        segment_job = os.environ['V2_RUN_NAME']
        if not segment_job or Path(segment_job).name != segment_job:
            raise ValueError('supervised segment outcome requires a Job name')
    if args.segment_start is not None:
        attempt = args.segment_start[2]
        segment_owner = f'{segment_job}:{attempt}'
    if args.require_resume and not state_path.is_file():
        raise ValueError('--require-resume needs a committed state.json in --out')
    if args.adopt_2m_prefix_runtime and distribution is None:
        raise ValueError('2M prefix adoption requires distributed resume')
    coordinated = distribution is not None
    if args.row_permutation_seed is not None and not coordinated:
        # Use the same canonical layout, trainer and resume contract as v2_distributed --ranks 1.
        from gpu_engine.v2_distributed import Distribution
        distribution = Distribution(rank=0, world_size=1, process_group=None)
    check_token_backward_ranks(args, distribution)
    (out / 'artifacts').mkdir(parents=True, exist_ok=True);(out / 'audit').mkdir(exist_ok=True)
    wall_start = time.perf_counter()
    if os.environ.get('JAX_COMPILATION_CACHE_DIR'):
        from gpu_engine import atomic_compilation_cache
        if not atomic_compilation_cache.install():
            raise RuntimeError(f'cannot safely write the shared JAX cache: {atomic_compilation_cache.STATUS["reason"]}')
    restart_cache = None
    if args.restart_cache:
        from gpu_engine.restart_compilation_cache import RestartCache
        restart_cache = RestartCache(args, world_size=1 if distribution is None else distribution.world_size,
                                     rank=0 if distribution is None else distribution.rank)
        # A coordinator has already verified the entry bytes, once, before starting its ranks.
        log('RESTART_CACHE', **restart_cache.admit(verify_entries=not coordinated))
    import torch
    from pokezero import v5_run as runs, v2_trainer as v2t
    from gpu_engine import v5_model, v2_collector as v2c
    from pokezero import checkpoint_self_moves as encoding
    from gpu_engine.v5_device_backend import RuntimeBackend
    context = prepare(args);plan = context['plan']
    check_mixture_profile(plan, args)
    check_declared_token_backward(plan, args)
    select_learner_matmul(context, args, torch)
    outsider_root = admit_frozen_outsiders(plan, args)
    outsiders = () if outsider_root is None else plan.opponent_pool.frozen
    outsider_digests = frozenset(item.archive_sha256 for item in outsiders)
    material = context.get('material')
    both_seats = getattr(plan, 'train_both_seats', False)
    initial_train = plan.train
    if args.recipe is not None:
        from pokezero.v2_distributed import recipe_train
        plan = replace(plan, train=recipe_train(initial_train, args.recipe));context['plan'] = plan
        context['declared'] = dict(context['declared'], recipe=args.recipe)
    plan = select_learner_precision(context, args.learner_precision, record_hash=False)
    plan = select_learner_lr_start(context, lr_start, record_hash=False)
    if args.frozen_opponent:
        # Effective-plan override (like --recipe): every game draws the single frozen history slot.
        plan = replace(plan, historical_fraction=1.0, historical_window=1, historical_anchor_slots=0)
        context['plan'] = plan
        context['declared'] = dict(context['declared'], frozen_opponent='cooldown_parent_learner_seat_only')
    if args.learner_dropout is not None:
        context['declared'] = dict(context['declared'], learner_dropout=args.learner_dropout)
    refusal_attempt = None
    if args.rank_state_digests:
        # A gate refusal receipt is bound to the launcher's run name: refuse to start without a valid one.
        from pokezero.v2_gate_refusal import checked_attempt
        refusal_attempt = checked_attempt(os.environ.get('V2_RUN_NAME'))
        # In the contract, so a resume of a run that records them must keep recording and checking them.
        from pokezero import v2_rank_state
        context['declared'] = dict(context['declared'], rank_state_digests=v2_rank_state.SCHEMA)
    if args.loss_override:
        context['declared'] = dict(context['declared'], loss_override=dict(args.loss_override))
    if args.row_permutation_seed is not None:
        context['declared'] = dict(context['declared'], row_permutation=dict(
            scheme=ROW_PERMUTATION_SCHEME, seed=args.row_permutation_seed))
    # Next-run item 2 (2026-12-02): recorded only when on, so a flags-off contract is the original one.
    if args.cap_as_tie:
        context['declared'] = dict(context['declared'], cap_as_tie='CAPPED_IS_TIE_OUTCOME_0_ELIGIBLE')
    if args.loop_telemetry:
        context['declared'] = dict(context['declared'], loop_telemetry='v1')
    if branch_root is not None:
        context['declared'] = dict(context['declared'], branch=dict(
            source=str(branch_root), rounds=args.branch_round, checkpoint_sha256=args.branch_checkpoint_sha256))
    damage_calc = None
    if args.damage_calc:
        if not args.declaration:
            raise SystemExit('--damage-calc needs a --declaration run (its runtime document names the vocabulary and dex)')
        from pokezero import damage_calc_model as calc_model
        runtime_bytes = Path(args.runtime).read_bytes()
        if hashlib.sha256(runtime_bytes).hexdigest() != args.runtime_sha256:
            raise ValueError('runtime document changed after its binding')
        calc_tables, calc_declared, calc_meta = calc_model.build(json.loads(runtime_bytes), plan.model)
        damage_calc = (calc_tables, calc_declared)
        context['declared'] = dict(context['declared'], damage_calc=calc_declared)
        log('DAMAGE_CALC', **calc_declared, **calc_meta)
    v5_calc = routing = None
    fixed_mixture = getattr(plan, 'mixture_calc', None) is not None
    if args.v5_calc_tail_rows is not None and not fixed_mixture:
        raise ValueError('--v5-calc-tail-rows requires the fixed mixture calculator')
    if fixed_mixture:
        from pokezero.v2_distributed import SourceRouting
        v5_calc = context['formats'][1].calc_bundle
        routing = SourceRouting(plan.set_source_mixture, plan.v5_calc_sha256)
        context['declared'].update(source_route=routing.roots(), native_embedding_backward=True,
                                   v5_calc_packed=True, v5_calc_store='jax')
    elif args.v5_calc:
        if args.damage_calc:
            raise SystemExit('--v5-calc and --damage-calc are exclusive')
        if not args.declaration or not args.v5_calc_k1 or not args.v5_calc_k1_sha256:
            raise SystemExit('--v5-calc needs a --declaration run and --v5-calc-k1 with --v5-calc-k1-sha256')
        from pokezero import v5_calc_model as v5_layer
        runtime_bytes = Path(args.runtime).read_bytes()
        if hashlib.sha256(runtime_bytes).hexdigest() != args.runtime_sha256:
            raise ValueError('runtime document changed after its binding')
        k1_bytes = Path(args.v5_calc_k1).read_bytes()
        if hashlib.sha256(k1_bytes).hexdigest() != args.v5_calc_k1_sha256:
            raise ValueError('K1 class tables differ from their binding')
        if context['checkout'] is None:   # undeclared: exactly as before
            v5_tables, v5_calc_declared, v5_meta = v5_layer.build(json.loads(runtime_bytes), plan.model, json.loads(k1_bytes),
                                                                  set_posterior_law=getattr(plan, 'set_posterior_law', None))
            v5_full = v5_layer.declaration(v5_calc_declared, width=plan.model.width)
        else:
            # A declared run compiles its calculator ONCE, from verified inputs (pokezero.declared_binding), and the
            # result must be the commitment its declaration bound beforehand.
            from pokezero.declared_binding import admit_calculator
            if plan.v5_calc_sha256 is None:
                raise ValueError('a declared run with the v5 calculator needs v5_calc_sha256 in its declaration')
            v5_tables, v5_full, v5_meta, commitment = admit_calculator(
                json.loads(runtime_bytes), plan.model, json.loads(k1_bytes), set_source=plan.set_source,
                mechanics_revision=plan.mechanics_revision, checkout=context['checkout'],
                set_posterior_law=getattr(plan, 'set_posterior_law', None))
            if commitment != plan.v5_calc_sha256:
                raise ValueError(f'the v5 calculator compiles to {commitment}, not the declaration\'s committed '
                                 f'{plan.v5_calc_sha256}')
        v5_calc = (v5_tables, v5_full)
        context['declared'] = dict(context['declared'], v5_calc=v5_full)
        log('V5_CALC', parameters=v5_layer.parameter_count(plan.model.width), **v5_meta)
    if v5_calc is None and getattr(plan, 'v5_calc_sha256', None) is not None:
        raise ValueError('the declaration commits a v5 calculator (v5_calc_sha256) but the run does not use one')
    lr_start_policy = context['declared'].get('lr_start') if lr_start is not None else None
    manifest = plan.manifest()
    declaration_bytes = runs._json(manifest).encode()
    declaration_sha256 = hashlib.sha256(declaration_bytes).hexdigest()
    compact = getattr(plan, 'compact', False)
    if args.learner_token_backward:
        check_token_backward_plan(plan, distribution, torch.get_float32_matmul_precision())
        context['declared']['learner_token_backward'] = args.learner_token_backward[0]
        if args.fixed_token_startup and not fixed_mixture:
            context['declared']['fixed_token_startup_sha256'] = args.learner_token_backward[1]
    if (args.recipe is not None or args.learner_precision is not None or lr_start is not None
            or args.frozen_opponent):
        context['declared']['effective_plan_sha256'] = declaration_sha256
    model_sha256 = runs._sha(plan.model.metadata())
    parent_binding = parent = None
    rewarm = None
    specialize = args.fork_mode == 'specialize'
    # A child on its own clock (specialize with a reset LR schedule) starts at update and game zero, with no cooldown.
    carried_clock = parent_root is not None and not (specialize and args.fork_lr_schedule == 'reset')
    tail_end_lr = (tail_floor(plan.train.learning_rate, end_lr=args.fork_tail_end_lr,
                              floor_fraction=args.fork_tail_floor_fraction) if args.fork_linear_tail else None)
    v2_fused_state.check_declared_learner_options(
        plan, lr_trunk=args.lr_trunk, fork_tail_end_lr=tail_end_lr, lr_decay=args.lr_decay,
        warmup_updates=lr_start.warmup_updates if lr_start else None, row_permutation_seed=args.row_permutation_seed,
        row_order=args.row_order, checkpoint_retention=args.checkpoint_retention)
    base_campaign = base_campaign_of(args)
    cooldown_end_game = None
    parent_offset = 0
    origin = (0, 0, 0)
    if parent_root is not None:
        if not compact:
            raise ValueError('cooldown child requires a separate compact declaration')
        cooldown_games = plan.game_offsets[-1]
        if specialize:
            parent = _rank_zero(distribution, 'specialize parent', lambda: specialize_parent(
                parent_root, args.cooldown_parent_sha256, lr_start_policy, child_declaration=manifest,
                parent_declaration_path=args.cooldown_parent_declaration, carry_schedule=carried_clock,
                parent_games=args.fork_parent_games, parent_declaration_identity=args.fork_parent_identity))
        else:
            parent = _rank_zero(distribution, 'cooldown parent', lambda: cooldown_parent(
                parent_root, args.cooldown_parent_sha256, model_sha256, lr_start_policy, cooldown_games,
                child_declaration=manifest, parent_declaration_path=args.cooldown_parent_declaration,
                ancestor_root=ancestor_root, linear_tail=args.fork_linear_tail))
        if args.row_order not in (None, parent['row_order']):
            raise ValueError('cooldown child must use the parent row order')
        if carried_clock:
            origin = parent['origin']
            cooldown_end_game = origin[2] + cooldown_games
        if specialize:
            # Only child snapshots age. Explicit trunk slots never enter the child's history.
            parent_binding = v2_fused_state.specialize_binding(parent, optimizer=args.fork_optimizer,
                                                               lr_schedule=args.fork_lr_schedule)
        else:
            parent_offset = parent['snapshot'].iteration + 1
            parent_binding = dict(snapshot=asdict(parent['snapshot']), origin=list(origin),
                                  history_sha256=runs._sha(parent['history']))
        if 'ancestor' in parent:
            parent_binding['ancestor'] = parent['ancestor']
            log('CHAINED_PARENT', parent_iteration=parent['snapshot'].iteration, history=len(parent['history']),
                history_iterations=[parent['history'][0].iteration, parent['history'][-1].iteration],
                ancestor_checkpoint_sha256=parent['ancestor']['snapshot']['checkpoint_sha256'], origin=list(origin))
        parent_receipt = out / v2_fused_state.PARENT_RECEIPT

        def bind_parent(*, publish=False):
            if parent_receipt.exists():
                if json.loads(parent_receipt.read_bytes()) != parent_binding:
                    raise ValueError('cooldown child was bound to a different parent')
            elif state_path.exists():
                raise ValueError('resumed cooldown child needs its original parent receipt')
            elif publish:
                runs._publish(parent_receipt, runs._json(parent_binding).encode())

        _rank_zero(distribution, 'cooldown child provenance', bind_parent)
        context['declared'] = dict(context['declared'], cooldown_parent=parent_binding)
        if args.fork_lr is not None:
            rewarm = dict(hold_rate=args.fork_lr, hold_end_game=origin[2] + args.fork_hold_games,
                          final_rate=args.fork_final_lr)
            context['declared'] = dict(context['declared'], fork_schedule=dict(
                lr=args.fork_lr, hold_games=args.fork_hold_games, final_lr=args.fork_final_lr))
        if tail_end_lr is not None:
            context['declared'] = dict(context['declared'], fork_linear_tail=dict(final_lr=tail_end_lr))
        if args.frozen_opponent:
            context['frozen_opponent'] = parent['snapshot']
            log('FROZEN_OPPONENT', iteration=parent['snapshot'].iteration,
                checkpoint_sha256=parent['snapshot'].checkpoint_sha256,
                archive_sha256=parent['snapshot'].archive_sha256)
    if base_campaign is not None:
        # Distributed resume compares this contract with the persisted JSON value.
        context['declared'] = dict(context['declared'], campaign_anneal=json.loads(runs._json(asdict(base_campaign))))
    if distribution is not None:
        distribution.bind(context, args)
    if branch_root is not None and not compact:
        raise ValueError('a branch requires a compact campaign declaration')
    deferred = plan.evaluation is not None and plan.evaluation.deferred
    dispatch = None
    retention_iterations = set()
    retain_last = args.checkpoint_retention.retain_last_committed if args.checkpoint_retention is not None else 2
    pruning = deferred or args.checkpoint_retention is not None
    if pruning:
        from pokezero.checkpoint_retention import prune_snapshots
    if args.checkpoint_retention is not None:
        retention_iterations.update(args.checkpoint_retention.iterations(len(plan.iterations)))
    if compact or deferred:
        from pokezero.v5_deferred_evaluation import sync_actor
    from pokezero import mixture_layers as layers
    from pokezero.v5_deferred_evaluation import evaluation_declaration_path, sync_directory

    def publish_declaration():
        declaration = (evaluation_declaration_path(out, declaration_sha256)
                       if adopted_prefix is not None else out / 'declaration.json')
        # A branch's committed pointer is the source's prefix; its declaration (verified equal to the source's by
        # resume_inputs) is published here on the branch's first admission.
        if deferred and state_path.exists() and not adopting and branch is None and not declaration.is_file():
            raise ValueError('original fused evaluation declaration is missing')
        if declaration.exists():
            if runs._sha(layers.loads(declaration.read_bytes())) != declaration_sha256:
                raise ValueError('original fused declaration differs')
        else:
            declaration.parent.mkdir(parents=True, exist_ok=True)
            runs._publish(declaration, declaration_bytes)
            sync_directory(declaration.parent)

    if deferred:
        from pokezero.v5_deferred_evaluation import MilestoneDispatch

        def setup_dispatch():
            nonlocal dispatch
            milestones = plan.evaluation_milestones()
            prior = {} if adopted_prefix is None else {
                iteration: adopted_prefix['previous_declaration_sha256']
                for iteration in milestones if iteration < adopted_prefix['rounds']
            }
            dispatch = MilestoneDispatch(out, plan.evaluation, milestones, declaration_sha256,
                report_observer_error=lambda reason: log('EVALUATION_STOP_READ_ERROR', reason=reason),
                prior_declarations=prior)
            retention_iterations.update(dispatch.milestones)
            from pokezero.v5_phasec import CAMPAIGN_TRUNK_GAMES
            if parent is None and compact and plan.game_offsets[-1] in CAMPAIGN_TRUNK_GAMES:
                from pokezero.v5_phasec import CAMPAIGN_COOLDOWN_GAMES_BY_PARENT, CAMPAIGN_GAMES_PER_ROUND
                retention_iterations.update(games // CAMPAIGN_GAMES_PER_ROUND - 1
                                            for games in (*CAMPAIGN_COOLDOWN_GAMES_BY_PARENT, *CAMPAIGN_TRUNK_GAMES)
                                            if games <= max(plan.game_offsets[-1], *CAMPAIGN_COOLDOWN_GAMES_BY_PARENT))

    if args.torch_memory_fraction > 0:
        # The runtime probe caps Torch for the file pipeline; V2 holds the row store in Torch too.
        torch.cuda.set_per_process_memory_fraction(args.torch_memory_fraction, 0)
    total_games = sum(len(batch.games) for batches in plan.iterations for batch in batches)
    log('PREPARED', seconds=context['preparation_seconds'], iterations=len(plan.iterations), games=total_games, **context['declared'])
    mixture = getattr(plan, 'set_source_mixture', None)
    if (args.reference_run == 'none') != (parent is None and mixture is not None):
        raise ValueError("--reference-run none is for a fresh set-source mixture run, which makes its own first snapshot, "
                         "and such a run takes no other value")
    # Only cooldown uses inherited history. Frozen slots use the same verified trunk as the fork.
    frozen_params = {}
    if specialize and 'frozen' in parent:
        from gpu_engine import mixture_actor
        lineage = [parent['frozen_identity']]
        frozen_params = _validated_on_all_ranks(distribution, lambda: mixture_actor.load_frozen_ancestors(plan, parent))
    else:
        lineage = [] if mixture is None or parent is None else _rank_zero(distribution, 'training lineage', lambda: (
            training_lineage(parent_root, ancestor_root, parent_declaration_path=args.cooldown_parent_declaration)))
    inherited_actors = dict(inherited=lineage) if lineage and not specialize else {}
    if parent is None and mixture is not None:
        events = ()
        scratch_binding = mixture_scratch_binding(plan, declaration_sha256)
        initializer_root = branch_root or out
        published = _rank_zero(distribution, 'mixture initializer receipt', lambda: v2_fused_state.read_specialize_receipt(
            initializer_root, scratch_binding, committed=branch_root is not None or state_path.exists()))
        first = None if published is None else runs.Snapshot(**published)   # None until the first launch publishes it
        inherited_history = ()
        roots = {} if first is None else {first.archive_sha256: initializer_root}
    elif parent is None:
        _, _, events = encoding.verified_run(args.reference_run)
        initial = [e['payload'] for e in events if e['kind'] == 'SNAPSHOT' and e['payload']['iteration'] == -1]
        if len(initial) != 1:raise ValueError('one initial snapshot required in the reference run')
        first = runs.Snapshot(**initial[0])
        if first.model_sha256 != model_sha256:raise ValueError('initial snapshot model differs from plan')
        inherited_history = ()
        roots = {first.archive_sha256: Path(args.reference_run)}
    elif specialize:
        events = ()
        published = _rank_zero(distribution, 'specialize receipt', lambda: v2_fused_state.read_specialize_receipt(
            out, parent_binding, committed=state_path.exists()))
        first = None if published is None else runs.Snapshot(**published)   # None until the first launch publishes it
        inherited_history = ()
        roots = {} if first is None else {first.archive_sha256: out}
    else:
        events = ()
        first = replace(parent['snapshot'], iteration=-1)
        inherited_history = tuple(parent['history'])
        roots = dict(parent['roots'], **{first.archive_sha256: parent_root})
    if fixed_mixture:
        initializer_binding = parent_binding if specialize else scratch_binding

        def resolve_initializer():
            digest = _validated_on_all_ranks(distribution, lambda: verify_mixture_initializer(
                out, plan, first, initializer_binding, lineage, None if saved is not None else runtime))
            if any(other != digest for other in distribution.gather(digest)):
                raise ValueError('ranks disagree on mixture initializer')
            args.learner_token_backward = (v2_fused_state.FIXED_ROLE_FP32, digest)
            context['declared'] = dict(context['declared'], fixed_token_startup_sha256=digest)
            distribution.bind(context, args)
    else:
        check_fixed_startup_anchor(args, first)
    # A declared run's pre-layer exceptions, proved from run declarations (None for every other run).
    # A specialize fork admits no pre-layer archive: its first snapshot is exported under its own declaration.
    provenance = None if specialize else run_provenance(
        plan, reference_run=args.reference_run, first=first, parent_root=parent_root,
        parent_declaration=args.cooldown_parent_declaration, ancestor_root=ancestor_root)
    run_declaration = _run_declaration(plan)
    v2_config = v2t.V2Config(mode=args.mode, order=args.order, optimizer='fused', check_interval=args.check_interval,
        distributed_rows=distribution is not None, native_embedding_backward=args.native_embedding_backward,
        fallback_random=args.fallback_random, lr_start=lr_start, campaign=base_campaign)
    placement = {} if distribution is None else dict(process_group=distribution.process_group)
    declared_mixture = {} if mixture is None else dict(set_source_mixture=mixture)

    branch = None
    if branch_root is not None:
        def make_branch():
            if not state_path.exists():
                return v2_fused_state.write_branch(
                    out, branch_root, args.branch_round, args.branch_checkpoint_sha256,
                    contract=distribution.contract, parent_binding=parent_binding,
                    segment_job=segment_owner if args.segment_start is not None else None,
                    publish_parent=None if parent is None else (lambda: bind_parent(publish=True)))
            return v2_fused_state.read_branch(out, source=branch_root, rounds=args.branch_round,
                                              checkpoint_sha256=args.branch_checkpoint_sha256,
                                              contract=distribution.contract)

        branch = _rank_zero(distribution, 'branch', make_branch)
        log('BRANCH', source=branch['source'], rounds=branch['rounds'], checkpoint_sha256=branch['checkpoint_sha256'],
            overrides=branch['overrides'])
    else:
        _rank_zero(distribution, 'branch receipt', lambda: v2_fused_state.read_branch(out))
    branch_round = branch['rounds'] if branch is not None else 0
    saved = _rank_zero(distribution, 'resume manifest', lambda: _read_resume_manifest(
        out, args, segment_owner if args.segment_start is not None else None))
    if fixed_mixture and saved is not None:
        resolve_initializer()
    if compact and saved is not None and 'round_ledger' not in saved:
        raise ValueError('compact declaration needs its original fused round ledger')
    adopted_prefix = None if saved is None else saved.get('adopted_prefix')
    adopting = bool(saved is not None and saved.get('declaration_sha256') != declaration_sha256
                    and args.adopt_2m_prefix_runtime)
    if adopting:
        if not compact or not deferred or adopted_prefix is not None:
            raise ValueError('2M prefix adoption requires an original compact deferred campaign')
        adopted_prefix = _rank_zero(distribution, 'verify committed 2M prefix', lambda: adopt_2m_prefix(out, args, saved, plan, material))
    elif args.adopt_2m_prefix_runtime and adopted_prefix is None:
        raise ValueError('2M prefix adoption needs a different successor declaration')
    committed_bytes = 0 if saved is None or not compact else saved['round_ledger']['committed_bytes']
    if saved is not None:
        def resume_inputs():
            if material is not None:
                bounds = material[2]['window']['rounds']
                v2_fused_state.verify_material_resume(saved, bounds, args.material[-1])
            _check_resume_bindings(saved, declaration_sha256, lr_start_policy, parent_binding, adopting=adopting)
            raw_campaign = saved.get('campaign_schedule')
            if args.campaign_anneal != (raw_campaign is not None):
                raise ValueError('resume requires the original fused campaign option')
            campaign = campaign_from_dict(raw_campaign) if args.campaign_anneal else None
            if args.campaign_anneal and (type(campaign) is ContinuousSchedule or args.lr_decay is not None) and (
                    campaign != base_campaign):
                raise ValueError('resume requires the original continuous LR decay')
            if not carried_clock and is_stable_trunk(campaign) != is_stable_trunk(base_campaign):
                raise ValueError('a stable LR trunk resumes only with --lr-trunk, and that flag resumes nothing else')
            cooldown = campaign.cooldown if campaign is not None else None
            if carried_clock == (cooldown is None) or cooldown is not None and (
                cooldown.parent.sha256 != args.cooldown_parent_sha256
                or cooldown.parent.declared_games != origin[2] or cooldown.parent.completed_updates != origin[0]
                or cooldown.end_game != cooldown_end_game
            ):
                raise ValueError('resume requires its original finite cooldown')
            v2_fused_state.check_linear_tail_resume(cooldown, tail_end_lr, rewarmed=args.fork_lr is not None)
            if distribution is not None:
                binding = saved
                if adopting:
                    old_distribution = saved['distribution']
                    declared = dict(old_distribution['declared'])
                    for key in ('declaration_sha256', 'effective_plan_sha256', 'runtime_sha256'):
                        declared[key] = context['declared'][key]
                    binding = dict(saved, distribution=dict(old_distribution, declared=declared))
                if args.learner_token_backward:
                    binding = dict(saved, distribution=v2_fused_state.token_backward_resume_contract(
                        saved, *args.learner_token_backward, startup=args.fixed_token_startup))
                distribution.check_resume(binding)
            elif 'distribution' in saved:
                raise ValueError('distributed fused run requires its original placement on resume')
            recorded = saved.get('row_order')
            if recorded is None and args.row_order is None:
                raise SystemExit('state.json does not record its row order (older runs defaulted to tick); pass --row-order explicitly')
            if recorded is not None and args.row_order not in (None, recorded):
                raise SystemExit(f'run was recorded with --row-order {recorded}; a resume cannot switch to {args.row_order}')
            receipts = saved.get('checkpoint_encoding_receipts', {})
            restored = [runs.Snapshot(**x) for x in saved['snapshots']]
            if mixture is not None and restored[0] != first:
                raise ValueError('original mixture initializer snapshot required')
            if parent is not None and restored[0] != first:
                raise ValueError('original cooldown initializer snapshot required')
            digest = restored[-1].checkpoint_sha256
            proof = None
            if not plan.self_moves and digest in receipts:
                reference = receipts[digest]
                if restored[-1].iteration < branch_round:
                    # The branch checkpoint's writer receipt, re-rooted at the source output (as _parent_proof).
                    reference = dict(reference, path=str(Path(branch['source']) / (restored[-1].checkpoint + '.encoding.json')))
                proof = encoding.off_from_receipt(reference)
            return restored, receipts, recorded or args.row_order, proof, campaign

        snapshots, encoding_receipts, row_order, off_provenance, campaign = _validated_on_all_ranks(distribution, resume_inputs)
        v2_config = replace(v2_config, campaign=campaign)
        reports = saved['reports']
        for snapshot in snapshots[1:]:roots[snapshot.archive_sha256] = v2_fused_state.branch_owner(branch, out, snapshot.iteration)
        checkpoint = v2_fused_state.branch_owner(branch, out, snapshots[-1].iteration) / snapshots[-1].checkpoint
        own_checkpoint = snapshots[-1].iteration >= branch_round
        check_token_backward_resume_owner(args, own_checkpoint)
        expected_loss = replace(plan.loss, **args.loss_override) if args.loss_override and own_checkpoint else plan.loss
        # A branch's first load reads the SOURCE checkpoint: it may predate the layer and use another rank count.
        loads = archive_loads(snapshots[-1].archive_sha256, inherited_history, snapshots)
        calc_warm_start, law_warm_start = warm_starts(
            plan, provenance, snapshots[-1], loads, calculator=not own_checkpoint,
            law=branch is not None and not own_checkpoint)
        # the trainer itself re-checks a declared warm start against the proof, by the checkpoint's own digest
        proof = {} if provenance is None else dict(pre_layer=layer_provenance_for(provenance, loads))
        runtime = _load_committed_checkpoint(checkpoint, snapshots[-1].checkpoint_sha256, reports, args,
            enable_v5=True, v2_config=v2_config, expected_model_config=plan.model,
            expected_loss_config=expected_loss, expected_train_config=plan.train, device='cuda',
            expected_self_moves=plan.self_moves, off_provenance=off_provenance, damage_calc=damage_calc, v5_calc=v5_calc,
            calc_warm_start=calc_warm_start, allow_world_size_change=branch is not None and not own_checkpoint,
            set_posterior_law=getattr(plan, 'set_posterior_law', None), law_warm_start=law_warm_start,
            set_source=getattr(plan, 'set_source', None), mechanics_revision=getattr(plan, 'mechanics_revision', None),
            v5_calc_sha256=getattr(plan, 'v5_calc_sha256', None), **declared_mixture, **proof, **placement)
        if args.rank_state_digests:
            check_restored_rank_state(runtime, reports, own_checkpoint, distribution, receipt=dict(
                out=out, attempt=refusal_attempt, committed_rounds=len(reports),
                checkpoint_sha256=snapshots[-1].checkpoint_sha256))
        if lr_start is not None:
            _validated_on_all_ranks(distribution, lambda: _validate_lr_start_reports(
                runtime, reports, plan, lr_start_policy, origin=origin,
                initial_campaign=campaign if carried_clock else None, adopted_prefix=adopted_prefix,
                base_campaign=base_campaign))
        if args.advance_campaign_step_at is not None:
            advanced = _validated_on_all_ranks(distribution, lambda: v2t.advance_campaign_step(
                runtime, args.advance_campaign_step_at))
            log('ADVANCE_CAMPAIGN_STEP', declared_game=args.advance_campaign_step_at,
                step_down_games=advanced.step_down_games)
        log('RESUMED', completed_iterations=len(reports), checkpoint=str(checkpoint), steps=runtime.steps, row_order=row_order)
    elif specialize:
        source = parent['snapshot']
        proof = encoding.off_from_receipt(parent['proof']) if not plan.self_moves and parent['proof'] is not None else None
        carried = {} if not carried_clock else dict(start_game=origin[2], end_game=cooldown_end_game, rewarm=rewarm,
                                                    linear_tail=tail_end_lr)
        runtime = v2t.load_specialized(parent_root / source.checkpoint,
            parent_checkpoint_sha256=source.checkpoint_sha256, parent_declaration=parent['declaration'],
            **(dict(parent_startup=parent['parent_startup'], parent_report=parent['parent_report']) if fixed_mixture else {}),
            optimizer=args.fork_optimizer, lr_schedule=args.fork_lr_schedule, model_config=plan.model,
            loss_config=plan.loss, train_config=plan.train, v2_config=replace(
                v2_config, campaign=None if carried_clock else base_campaign),
            device='cuda', self_moves=plan.self_moves, off_provenance=proof, set_source=plan.set_source,
            mechanics_revision=plan.mechanics_revision, set_posterior_law=getattr(plan, 'set_posterior_law', None),
            v5_calc=v5_calc, v5_calc_sha256=getattr(plan, 'v5_calc_sha256', None), **declared_mixture, **carried,
            **placement)

        def check_specialized_origin():
            if (runtime.steps, runtime.rows, 0 if runtime.window is None else runtime.window.end_game) != origin:
                raise ValueError('specialize parent checkpoint counters differ from the committed report')

        _validated_on_all_ranks(distribution, check_specialized_origin)
        _rank_zero(distribution, 'specialize child provenance', lambda: bind_parent(publish=True))
        if first is None:
            first = publish_specialized_initializer(out, runtime, plan, parent_binding, distribution, lineage=lineage,
                                                    model_sha256=model_sha256, run_declaration=run_declaration)
            roots[first.archive_sha256] = out
        snapshots = [first]; reports = []; row_order = parent['row_order']; encoding_receipts = {}
        log('SPECIALIZE_CHILD', parent_checkpoint_sha256=source.checkpoint_sha256, optimizer=args.fork_optimizer,
            lr_schedule=args.fork_lr_schedule, set_source=plan.set_source, origin=list(origin))
    elif parent is not None:
        check_cooldown_parent_token_backward(parent)
        snapshots = [first]; reports = []; row_order = parent['row_order']; encoding_receipts = {}
        proof = encoding.off_from_receipt(parent['proof']) if not plan.self_moves and parent['proof'] is not None else None
        runtime = v2t.load_campaign_cooldown(parent_root / first.checkpoint,
            parent_checkpoint_sha256=first.checkpoint_sha256, start_game=origin[2], end_game=cooldown_end_game,
            enable_v5=True, v2_config=replace(v2_config, campaign=parent['campaign']),
            expected_model_config=plan.model, expected_loss_config=plan.loss, expected_train_config=plan.train,
            device='cuda', expected_self_moves=plan.self_moves, off_provenance=proof, rewarm=rewarm,
            linear_tail=tail_end_lr, damage_calc=damage_calc, set_posterior_law=getattr(plan, 'set_posterior_law', None),
            calc_warm_start=warm_starts(plan, provenance, first, archive_loads(first.archive_sha256, inherited_history, snapshots),
                                        calculator=True, law=False)[0],
            v5_calc=v5_calc, set_source=getattr(plan, 'set_source', None),
            mechanics_revision=getattr(plan, 'mechanics_revision', None),
            v5_calc_sha256=getattr(plan, 'v5_calc_sha256', None),
            **({} if provenance is None else dict(pre_layer=layer_provenance_for(
                provenance, archive_loads(first.archive_sha256, inherited_history, snapshots)))),
            **declared_mixture, **placement)

        def check_parent_origin():
            if (runtime.steps, runtime.rows, runtime.window.end_game) != origin:
                raise ValueError('cooldown parent checkpoint counters differ from the committed report')

        _validated_on_all_ranks(distribution, check_parent_origin)
        _rank_zero(distribution, 'cooldown child provenance', lambda: bind_parent(publish=True))
        log('COOLDOWN_CHILD', parent_checkpoint_sha256=first.checkpoint_sha256, parent_games=origin[2])
    elif mixture is not None:
        if args.advance_campaign_step_at is not None:
            raise ValueError('campaign advance requires resuming a committed checkpoint')
        # The train config's seed fixes the first weights, so a launch that stopped before publishing them starts the same.
        runtime = create_mixture_scratch(plan, v2_config, scratch_binding, device='cuda',
            **(dict(v5_calc=v5_calc, v5_calc_sha256=plan.v5_calc_sha256) if fixed_mixture else {}), **placement)
        if first is None:
            first = publish_specialized_initializer(out, runtime, plan, scratch_binding, distribution, lineage=lineage,
                                                    model_sha256=model_sha256, run_declaration=run_declaration)
            roots[first.archive_sha256] = out
        elif not fixed_mixture:   # published by an earlier attempt that committed no round: its exact weights
            published_checkpoint = encoding.checked_checkpoint(out / first.checkpoint,
                                                               expected_checkpoint_sha256=first.checkpoint_sha256)
            pub_meta = published_checkpoint.metadata
            if any(pub_meta.get(key) is not None for key in ('v5_calc', 'v5_calc_sha256', 'damage_calc')):
                raise ValueError('published mixture initializer carries unsupported calculator metadata')
            layers.read_layers(pub_meta, plan, 'published mixture initializer')
            runtime.model.load_state_dict(published_checkpoint.payload['state_dict'], strict=True)
            del published_checkpoint
        snapshots = [first];reports = [];row_order = args.row_order or 'file'
        encoding_receipts = {}
        log('MIXTURE_SCRATCH', set_source_mixture_sha256=mixture.sha256, formats=[x.format_id for x in mixture.formats],
            checkpoint_sha256=first.checkpoint_sha256, weights_seed=scratch_binding['weights_seed'])
    else:
        if args.advance_campaign_step_at is not None:
            raise ValueError('campaign advance requires resuming a committed checkpoint')
        snapshots = [first];reports = [];row_order = args.row_order or 'file'
        encoding_receipts = {}
        initializer, proof = encoding.original_initializer(args.reference_run, first)
        runtime = v2t.create(plan.model, plan.loss, plan.train, v2_config, enable_v5=True, device='cuda',
            self_moves=plan.self_moves, damage_calc=damage_calc, set_posterior_law=getattr(plan, 'set_posterior_law', None),
            v5_calc=v5_calc, set_source=getattr(plan, 'set_source', None),
            mechanics_revision=getattr(plan, 'mechanics_revision', None),
            v5_calc_sha256=getattr(plan, 'v5_calc_sha256', None), **placement)
        load_scratch_weights(runtime, Path(args.reference_run, first.checkpoint), initializer, proof, initial_train,
                             checkpoint_sha256=first.checkpoint_sha256,
                             fixed_request=args.learner_token_backward if args.fixed_token_startup else None,
                             run_declaration=_plan_declaration(plan), provenance=provenance)
    if fixed_mixture and saved is None:
        resolve_initializer()
        committed_rank_state(runtime, distribution)
        runtime._token_backward_parent_sha256 = first.checkpoint_sha256
    if fixed_mixture:
        _validated_on_all_ranks(distribution, lambda: check_effective_learner(runtime, first.checkpoint_sha256, args.mode))
    if args.learner_dropout is not None:
        changed = v2t.set_learner_dropout(runtime.model, args.learner_dropout)
        if changed != 2 * plan.model.layers:
            raise ValueError('learner dropout override did not reach every block dropout and attention module')
        log('LEARNER_DROPOUT', p=args.learner_dropout, modules=changed, model_config_dropout=plan.model.dropout)
    if args.loss_override:
        # Learner-only (like --learner-dropout): the plan keeps its declared Phase C loss; checkpoints record this.
        runtime.loss_config = replace(runtime.loss_config, **args.loss_override)
        log('LOSS_OVERRIDE', **{name: getattr(runtime.loss_config, name) for name in sorted(LOSS_OVERRIDE_FIELDS)},
            declared={name: getattr(plan.loss, name) for name in sorted(LOSS_OVERRIDE_FIELDS)})
    if distribution is None:
        trainer = v2t.Trainer(runtime)
    else:
        from pokezero.v2_distributed import DistributedTrainer
        trainer = DistributedTrainer(runtime)
    _rank_zero(distribution, 'fused declaration', publish_declaration)
    if deferred:
        _rank_zero(distribution, 'evaluation dispatch', setup_dispatch)
    del declaration_bytes, manifest
    params = {}
    calc_device_tables = None
    loaded_roles = {}
    def actor_params(digest):
        if digest in frozen_params:
            return frozen_params[digest]
        proof = inherited_actors   # empty but for a mixture run's cooldown child, which has no pre-layer proof
        if provenance is not None:
            # A declared run's pre-layer exception follows EVERY role the digest holds now, and the cache with it: a
            # digest never keeps the more permissive role it was first loaded under.
            loads = archive_loads(digest, inherited_history, snapshots)
            if digest in outsider_digests:
                loads |= {'own'}   # the role that admits no pre-layer exception
            if loaded_roles.get(digest) != loads:
                params.pop(digest, None)
            proof = dict(provenance=provenance, loads=loads)
        if digest not in params:
            snapshot = next(s for s in (*inherited_history, *snapshots, *outsiders) if s.archive_sha256 == digest)
            # Flag off: the original call (test fixtures replace load_actor with the three-argument form).
            if v5_calc is not None and mixture is None:
                params[digest] = load_actor(plan, snapshot, roots[digest], v5_calc=v5_calc, **proof)
            else:
                params[digest] = (load_actor(plan, snapshot, roots[digest], **proof) if damage_calc is None else
                                  load_actor(plan, snapshot, roots[digest], damage_calc=damage_calc, **proof))
            if provenance is not None:
                loaded_roles[digest] = proof['loads']
        return params[digest]
    if outsiders:
        # Loaded now, so an outsider of another shape, set source, mechanics, law or calculator stops the run before
        # any collection or compile.
        add_outsider_roots(outsiders, outsider_root, roots)
        for outsider in outsiders:
            actor_params(outsider.archive_sha256)
        log('OPPONENT_POOL', rule=plan.opponent_pool.rule, frozen=[item.label for item in outsiders])
    address = None if material is None else (material[0], material[2]['row_offset'])
    if mixture is None:
        backend = RuntimeBackend(context['prepared'], context['pool'], gender_policy=context['gender'],
                                 material_address=address)
        backend.check_plan(plan)
    ordinal = None if compact else {g.stream_id: i for i, g in enumerate(plan.games)}
    collectors = {}
    # Next-run item 2 options (2026-12-02): empty when off, so the collector and finalize calls are the original ones.
    item2_collector = {}
    if args.loop_telemetry:
        item2_collector['telemetry'] = True
    item2_finalize = {}
    if args.cap_as_tie:
        item2_finalize['cap_as_tie'] = True
    def compile_guard(key):
        """The per-host compile order of this rank, or None without one."""
        if distribution is None or not (args.compile_rank0_first or args.compile_slots):
            return None
        from gpu_engine.compile_stagger import CompileStagger
        # The launch token keeps a marker left by an earlier attempt on this host from releasing the other ranks
        # before rank 0 has compiled.
        launch = f"{out.resolve()}\n{os.environ.get('POKEZERO_LAUNCH_TOKEN', '')}"
        run_key = hashlib.sha256(launch.encode()).hexdigest()[:16]
        return CompileStagger(Path('/tmp') / f'pokezero-compile-{run_key}', distribution.rank,
                              args.compile_slots, rank0_first=args.compile_rank0_first, key=repr(key))
    if mixture is not None:
        from gpu_engine.mixture_collection import MixtureCollector
        gate = args.v5_calc_live_gate
        if args.v5_calc_tail_rows is not None:
            gate = v2c.TailCalcGate(args.v5_calc_tail_rows, gate)
            log('TAIL_CALC', rows=gate.rows, earlier_gate=gate.earlier)
        # Only a cache miss enters the guard. Use the shared signature without
        # rank-local placement so all ranks wait on the same compilation.
        mixture_collector = MixtureCollector(plan, *context['formats'], lanes=args.lanes, progress=log,
            compile_threads=args.compile_threads, compile_guard=lambda key: compile_guard(key.stagger_key()), collector_options=dict(
                min_lanes=args.collector_min_lanes,
                rows_per_game=v2c.DEFAULT_ROWS_PER_GAME * (2 if both_seats else 1), calc_gate=gate,
                skip_dead_actors=args.collector_skip_dead_actors, **item2_collector))
    reference_ends = {e['payload']['stream_id']: e['payload'] for e in events if e['kind'] == 'GAME_END'}
    last = len(plan.iterations) if args.max_iterations is None else min(len(plan.iterations), args.max_iterations)
    def publish_evaluation(snapshot):
        dispatch.publish_committed(snapshot, report_error=lambda reason: log(
            'EVALUATION_REQUEST_ERROR', iteration=snapshot.iteration, reason=reason))

    historical_digests = args.adopted_milestone_sha256s
    historical_rounds = adopted_prefix['rounds'] if historical_digests else 0
    if deferred and saved is not None:
        def recover_evaluations():
            if historical_digests:
                v2_fused_state.verify_adopted_dispatches(out, historical_digests)
            for snapshot in snapshots[1 + historical_rounds:]:
                if snapshot.iteration < branch_round:
                    continue  # the source run owns (and published) its own milestones
                if snapshot.iteration in dispatch.milestones and dispatch.request_missing(snapshot):
                    publish_evaluation(snapshot)

        _rank_zero(distribution, 'evaluation recovery', recover_evaluations)
    if pruning and saved is not None:
        _rank_zero(distribution, 'checkpoint retention recovery', lambda: prune_snapshots(
            out, snapshots, retention_iterations, branch_round, recovery=True, retain_last_committed=retain_last))
    route_stop = None
    first = len(reports)
    frozen_cache = None
    warmup_round = None
    if getattr(plan, 'compact', False) and lr_start is not None:
        warmup_round = next((report['iteration'] for report in reports
                             if report['training']['steps'] >= lr_start.warmup_updates), None)
    for iteration in range(first, last):
        if deferred:
            route_stop = _rank_zero(distribution, 'evaluation stop', lambda: dispatch.stop_at_boundary(iteration))
            if route_stop is not None:
                if distribution is None or distribution.rank == 0:
                    log('STOP', iteration=iteration, reason='S0_TRANSFER_FAIL', stop_request=route_stop)
                break
        phase = {};clock = time.perf_counter();start = clock
        def mark(name):
            nonlocal clock
            now = time.perf_counter();phase[name] = now - clock;clock = now
        current = snapshots[-1];past = tuple(s for s in snapshots if s.iteration < current.iteration)
        if parent is not None:
            current = replace(current, iteration=current.iteration + parent_offset)
            past = (*inherited_history, *(replace(s, iteration=s.iteration + parent_offset) for s in past))
        if parent is None and getattr(plan, 'compact', False) and lr_start is not None and plan.game_offsets[iteration] >= 1_000_000:
            context['historical_warmup_floor'] = current.iteration if warmup_round is None else warmup_round
        shard = {} if distribution is None else dict(shard=distribution.shard(plan, iteration))
        def round_params(roster):
            current_params = actor_params(current.archive_sha256)
            return tuple(current_params if digest.startswith(v2c.PAD_PREFIX) else actor_params(digest)
                         for digest in roster.actor_archives)
        def round_fraction(history):
            # A frozen-opponent child's first round (learner == parent) has no history: lay its lanes out as
            # self-play, then recompile once for the frozen-history layout (a distinct collector key).
            return plan.historical_fraction if history or context.get('frozen_opponent') is None else 0.
        if mixture is not None:
            collected = mixture_collector.collect(
                lambda prepared, backend: construct(dict(context, prepared=prepared), backend, iteration, current, past,
                                                    ordinal, **shard),
                round_params, streams=list(_round_streams(plan, iteration, **shard)),
                layout_counts=lambda roster, kinds, history: v2c.expected_counts(
                    roster.groups, roster.games, round_fraction(history)), **item2_finalize)
            roster, (kinds, history) = collected.roster, collected.rest
            rows, loops, records = collected.store, collected.loops, collected.records
            collection_stats, collection_capacity = collected.stats, collected.row_capacity
            compile_timings, reused = collected.compile_timings, not collected.compile_timings
            # The formats run one after another: their construction, compile, play and finalize times are summed.
            phase.update(collected.phase_seconds);clock = time.perf_counter()
            format_report = {name: {key: row[key] for key in ('games', 'rows', 'hidden_unknown', 'hidden_live')}
                             for name, row in collected.formats.items()}
            result = tree = None
            if routing is not None:
                source_index = collected.source_index
            del collected
        else:
            roster, kinds, history = construct(context, backend, iteration, current, past, ordinal, **shard);mark('construct')
            tree = round_params(roster)
            fraction = round_fraction(history)
            layout_counts = v2c.expected_counts(roster.groups, roster.games, fraction)
            if context.get('frozen_opponent') is not None:
                # Groups the planner never fills (self-play, or the history slot in the first round) keep the
                # collector's minimum of one lane; its layout check needs positive expectations.
                layout_counts = tuple(max(1., count) for count in layout_counts)
            key = (len(roster.groups), roster.games, fraction);compile_timings = None
            if key in collectors:
                collector = collectors[key].rebind(roster);reused = True
            else:
                collector = v2c.RefillCollector(context['prepared'].engine_tables, context['prepared'].observation_tables, plan.model,
                    backend.labels, roster, lanes=args.lanes, max_requests=plan.max_requests,
                    min_lanes=args.collector_min_lanes,
                    rows_per_game=v2c.DEFAULT_ROWS_PER_GAME * (2 if both_seats else 1),
                    layout_counts=layout_counts, calc_gate=args.v5_calc_live_gate,
                    skip_dead_actors=args.collector_skip_dead_actors, **item2_collector)
                stagger = compile_guard(key)
                observed = nullcontext() if restart_cache is None else _validated_on_all_ranks(
                    distribution, lambda: restart_cache.observe(repr(key)))
                # A required restart that would compile leaves ``observed`` quietly, so the stagger still releases the other
                # ranks; every rank then raises the same refusal from the receipt step below, before any collection.
                with stagger if stagger is not None else nullcontext(), observed:
                    compile_timings = collector.compile(tree, threads=args.compile_threads);reused = False
                if restart_cache is not None:
                    everyone = [observed.used] if distribution is None else distribution.gather(observed.used)
                    receipt_report = _rank_zero(distribution, 'restart cache receipt',
                                                lambda: restart_cache.commit(repr(key), everyone))
                    log('RESTART_CACHE_COMPILED', layout=repr(key), **receipt_report)
                if stagger is not None:
                    compile_timings = dict(compile_timings or {}, stagger=stagger.report)
                collectors.clear();collectors[key] = collector
            mark('collector_compile')
            result = collector.run(tree);mark('collect')
            rows = v2c.finalize(result, loss_config=plan.loss, discount=plan.discount, **item2_finalize);mark('finalize')
            loops = v2c.loop_summary(result) if args.loop_telemetry else None
            records = v2c.game_records(result)
            collection_stats, collection_capacity = result.stats, collector.row_capacity() if both_seats else None
            # The row arrays hold their own references; dropping the collector's lets each reordered field free its original.
            result.segments.clear()
        base = sum(len(plan.iterations[i]) for i in range(iteration));audited = []
        for k, batch in enumerate(plan.iterations[iteration]):
            if (base + k) % args.audit_every == 0:
                ids = [g.stream_id for g in batch.games];audited.append((base + k, min(ids), max(ids)))
        audit_out = out / 'audit' if distribution is None else out / 'audit' / f'rank-{distribution.rank}'
        audit_out.mkdir(parents=True, exist_ok=True)
        audit_options = dict(host_workers=1 if distribution is None else distribution.world_size) if both_seats else {}
        audit_records = audit(rows, audited, audit_out, **audit_options);mark('audit')
        same = None
        if reference_ends:
            from gpu_engine.v5_device_rollout import STATUS
            same = dict(compared=0, equal=0)
            for i, stream in enumerate(records['streams']):
                ref = reference_ends.get(int(stream))
                if ref is None:continue
                status = STATUS[int(records['status'][i])];same['compared'] += 1
                if ref['status'] == status and ref['terminal_frame'] == int(records['terminal_frame'][i]) and (
                        status != 'COMPLETE' or ref['terminal_winner'] == int(records['winner'][i])):same['equal'] += 1
        segments = None
        row_keys = rows.keys() if distribution is not None or routing is not None else None
        if routing is not None:
            from pokezero.v2_distributed import assigned_sources
            if not np.array_equal(assigned_sources(row_keys, mixture), source_index):
                raise ValueError('collector route differs from row addresses')
        if row_order == 'file' and distribution is None:
            # Permute in JAX memory, one field at a time, before the zero-copy hand-off.
            import jax.numpy as jnp
            order, segments = file_pipeline_order(rows.keys(), plan.iterations[iteration])
            index = jnp.asarray(order)
            for name in list(rows.arrays):
                # Gather straight from the full buffer (indices < n): no slice copy; free each buffer before the next.
                value = rows.arrays[name];rows.arrays[name] = None
                rows.arrays[name] = jnp.take(value, index, axis=0).block_until_ready();del value
            del index
        tensors = rows.to_torch(device='cuda', exact_dtypes=True)
        store = v2t.row_store(tensors, plan.model, plan.loss, segments=segments, store_id=f'v2-iteration-{iteration}')
        del tensors
        behavior = behavior_counts(store.tensors)
        layout_stats = None
        exchange_seconds = None
        if distribution is not None:
            from pokezero.v2_distributed import distribute_store
            rows.arrays.clear()  # DLPack tensors own the buffers through exchange.
            batches = [tuple(g.stream_id for g in b.games) for b in plan.iterations[iteration]]
            permutation = None if args.row_permutation_seed is None else (args.row_permutation_seed, iteration)
            store = distribute_store(store, row_keys, batches, runtime, permutation=permutation,
                                     **(dict(source_routing=routing) if routing is not None else {}))
            layout_stats = getattr(store, 'layout_stats', None)
            exchange_seconds = getattr(store, 'exchange_seconds', None)
        if damage_calc is not None:
            if calc_device_tables is None:
                calc_device_tables = calc_model.tables_to_torch(damage_calc[0], 'cuda')
            mark('handoff')
            calc_model.add_store_features(store, calc_device_tables, chunk=args.damage_calc_chunk,
                                          graphed=args.damage_calc_cudagraph)
            mark('calc_features')
        if routing is not None:
            from pokezero.mixture_v5_calc import add_mixture_calc_features
            if distribution is None:
                from pokezero.v2_distributed import attach_source_route, standalone_source_route
                attach_source_route(store, standalone_source_route(row_keys, routing, order))
            mark('handoff')
            add_mixture_calc_features(store, v5_calc, packed=args.v5_calc_packed, chunk=args.v5_calc_chunk)
            mark('v5_calc_features')
        elif v5_calc is not None:
            from pokezero import v5_calc_model as v5_layer
            binding = None if getattr(plan, 'v5_calc_sha256', None) is None else (plan.v5_calc_sha256, v5_calc[1])
            if calc_device_tables is None:
                if binding is not None:   # a declared run's device tables are made only from committed content
                    from pokezero.declared_binding import check_calculator
                    check_calculator(v5_calc[0], v5_calc[1], plan.v5_calc_sha256, context='v5 calculator device tables')
                calc_device_tables = v5_layer.tables_to_torch(v5_calc[0], 'cuda')
            mark('handoff')
            v5_layer.add_store_features(store, calc_device_tables, None, chunk=args.v5_calc_chunk,
                                        graphed=args.v5_calc_cudagraph, packed=args.v5_calc_packed,
                                        backend=args.v5_calc_store, numpy_tables=v5_calc[0],
                                        **({} if binding is None else dict(binding=binding)))
            mark('v5_calc_features')
        collection = None
        if both_seats:
            collection = dict(capacity_per_rank=collection_capacity)
            if distribution is not None:
                layout = store.distributed_layout
                collection.update(exchange_rows=sum(layout.counts), exchange_digest=layout.digest)
        mark('handoff_validate')
        window = runs.learning_rate_window(plan, iteration)
        if parent is not None:
            window = type(window)(window.start_game + origin[2], window.end_game + origin[2], window.total_games + origin[2])
        train_report = trainer.train(store, window=window)
        torch.cuda.synchronize();mark('train')
        # Drop the synchronized store now. Sweep cycles once after commit,
        # when the remaining round buffers and evicted actors are gone too.
        del store
        released = time.perf_counter()
        # An attempt interrupted before the state commit owns its artifacts.
        suffix = _rank_zero(distribution, 'checkpoint attempt', lambda: f'-{uuid.uuid4().hex}') if deferred or compact else ''
        checkpoint = out / 'artifacts' / f'train-{iteration}{suffix}.pt'
        # A declared run's save compares what it writes with the ADMITTED PLAN's declarations, never the runtime's.
        receipt = v2t.save_checkpoint(checkpoint, runtime, **({} if run_declaration is None else
                                                               dict(run_declaration=run_declaration)))
        saved_at = time.perf_counter()
        archive = out / 'artifacts' / f'actor-{iteration}{suffix}.npz'

        def export_checkpoint():
            checkpoint_sha = receipt['sha256']
            encoding_receipt = receipt['encoding_receipt']
            encoding_receipts[checkpoint_sha] = encoding_receipt
            metadata = export_run_actor(plan, checkpoint, archive, checkpoint_sha256=checkpoint_sha, lineage=lineage,
                binding=parent_binding,
                off_provenance=encoding.off_from_receipt(encoding_receipt) if not plan.self_moves else None)
            if compact or deferred:
                sync_actor(archive)
            return checkpoint_sha, metadata

        checkpoint_sha, metadata = _rank_zero(distribution, 'checkpoint export', export_checkpoint)
        exported_at = time.perf_counter()
        check_exported_actor(metadata['weights_archive_sha256'], outsiders, iteration)   # the same digest on every rank
        snapshot = runs.Snapshot(iteration=iteration, checkpoint=str(checkpoint.relative_to(out)), checkpoint_sha256=checkpoint_sha,
            archive=str(archive.relative_to(out)), archive_sha256=metadata['weights_archive_sha256'],
            model_sha256=model_sha256)
        roots[snapshot.archive_sha256] = out;snapshots.append(snapshot);actor_params(snapshot.archive_sha256)
        checkpoint_seconds = dict(release=released - clock, save_and_sync=saved_at - released,
                                  export_and_broadcast=exported_at - saved_at,
                                  actor_reload=time.perf_counter() - exported_at)
        mark('checkpoint_export_reload')
        games = roster.games;total = time.perf_counter() - start;steady = total - phase['collector_compile'] - phase['audit']
        stats = collection_stats;updates = train_report['updates']
        report = dict(iteration=iteration, games=games, rows=rows.n, dispositions=rows.stats['dispositions'], opponents=kinds,
            history=history, history_slots=(len(roster.groups) - 1) // 2, lane_groups=len(roster.groups), collector_reused=reused,
            compile_timings=compile_timings, phase_seconds=phase, iteration_seconds=total, steady_seconds=steady,
            games_per_second=games / total, games_per_second_steady=games / steady,
            training=dict(updates=len(updates), steps=runtime.steps, rows=runtime.rows, mode=trainer.mode_report(),
                **training_summary(updates)),
            collector={k: v for k, v in stats.items() if isinstance(v, (int, float, str))},
            collector_levels=collector_levels(stats),
            audit=audit_records, games_matching_reference=same, snapshot=asdict(snapshot), behavior=behavior)
        report['training']['loss_coefficients'] = dict(entropy=runtime.loss_config.entropy_coefficient,
                                                       uniform_kl=runtime.loss_config.uniform_kl_coefficient)
        if mixture is not None:
            report['formats'] = format_report
            report['collector']['calc_shared_all_levels'] = all(stats['calc_shared'])
        if layout_stats is not None:
            report['layout'] = layout_stats
        report['checkpoint_seconds'] = checkpoint_seconds
        if exchange_seconds is not None:
            report['exchange_seconds'] = exchange_seconds
        if args.loop_telemetry:
            report['loops'] = loops
        if args.cap_as_tie:
            report['capped_eligible_rows'] = rows.stats['capped_eligible_rows']
        if collection is not None:
            collection.update(host_memory(), peak_rank_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            report['both_seat_collection'] = collection
        if lr_start is not None:
            report['training']['lr_start'] = train_report['lr_start']
        if runtime.v2_config.campaign is not None:
            report['training']['campaign_schedule'] = asdict(runtime.v2_config.campaign)
        if distribution is not None:
            report = distribution.reduce_report(report)
        elif args.loop_telemetry:
            report['loops'] = v2c.combine_loops([report['loops']])
        if args.rank_state_digests:
            report['rank_state'] = committed_rank_state(runtime, distribution, receipt=dict(
                out=out, attempt=refusal_attempt, committed_rounds=iteration, checkpoint_sha256=checkpoint_sha))
        if args.loop_telemetry:
            report['loops'] = v2c.derive_loops(report['loops'])
        reports.append({key: value for key, value in report.items() if key != 'ranks'} if compact else report)
        if warmup_round is None and lr_start is not None and runtime.steps >= lr_start.warmup_updates:
            warmup_round = iteration
        final_metrics = report['training'].get('final_epoch_mean', {})
        log('ITERATION', iteration=iteration, games_per_second=round(report['games_per_second'], 2),
            games_per_second_steady=round(report['games_per_second_steady'], 2), phase_seconds={k: round(v, 1) for k, v in phase.items()},
            history=history, reused=reused, occupancy=round(stats.get('occupancy', 0), 3), dispositions=report['dispositions'],
            final_epoch_loss=final_metrics.get('loss'), matching=same,
            approx_kl=final_metrics.get('approx_kl'), clip_fraction=final_metrics.get('clip_fraction'),
            value_explained_variance=final_metrics.get('value_explained_variance'),
            entropy_min=report['training'].get('entropy_min'), collector_levels=report['collector_levels'])
        def commit_round():
            state = dict(row_order=row_order, declaration_sha256=declaration_sha256)
            if adopted_prefix is not None:
                state['adopted_prefix'] = adopted_prefix
            if lr_start is not None:
                state['lr_start'] = lr_start_policy
            if parent is not None:
                state['cooldown_parent'] = parent_binding
            if runtime.v2_config.campaign is not None:
                state['campaign_schedule'] = asdict(runtime.v2_config.campaign)
            if distribution is not None:
                state['distribution'] = distribution.contract
            if args.segment_start is not None:
                state['segment_job'] = segment_owner
            if material is not None:
                state['material_sha256'] = args.material[-1]
            end = committed_bytes
            guard = v2_fused_state.commit_guard(out, committed_bytes, iteration) if compact else nullcontext()
            with guard:
                if compact:
                    end = v2_fused_state.append_round(out, committed_bytes, report, encoding_receipts[checkpoint_sha])
                    state['round_ledger'] = dict(schema=v2_fused_state.SCHEMA, committed_bytes=end,
                                                completed_rounds=iteration + 1, initializer=asdict(snapshots[0]),
                                                latest_snapshot=asdict(snapshot))
                else:
                    state.update(snapshots=[asdict(s) for s in snapshots], reports=reports,
                                 checkpoint_encoding_receipts=encoding_receipts)
                write_json(state_path, state, durable=deferred or compact)
            if deferred:
                publish_evaluation(snapshot)
            if pruning:
                prune_snapshots(out, snapshots, retention_iterations, branch_round, recovery=False,
                                retain_last_committed=retain_last)
            return end

        committed_bytes = _rank_zero(distribution, 'round commit, outbox and retention', commit_round)
        del rows, result, roster, tree
        if getattr(plan, 'historical_anchor_slots', 0) or outsiders:
            history_snapshot = replace(snapshot, iteration=snapshot.iteration + parent_offset) if parent is not None else snapshot
            bank = history_window(plan, history_snapshot, (*past, current), warmup_floor=context.get('historical_warmup_floor'))
            keep = {s.archive_sha256 for s in (*bank, snapshot) if s is not None}
        else:
            keep = {s.archive_sha256 for s in snapshots[-1 - plan.historical_window:]}
        if context.get('frozen_opponent') is not None:
            keep.add(context['frozen_opponent'].archive_sha256)
        for digest in list(params):
            if digest not in keep:del params[digest]
        cache_state = _gc_cache_state(mixture_collector if mixture is not None else None, collectors)
        sweep_start = time.perf_counter()
        collected = gc.collect()
        if _should_freeze_gc(args.freeze_gc_after_warmup, iteration, first, cache_state, frozen_cache):
            gc.freeze()
            frozen_cache = cache_state
            log('GC_FREEZE', iteration=iteration, collected=collected, frozen_objects=gc.get_freeze_count(),
                cache_state=list(cache_state), seconds=time.perf_counter() - sweep_start)
        else:
            log('ROUND_GC', iteration=iteration, collected=collected, seconds=time.perf_counter() - sweep_start)
    if deferred and route_stop is None:
        route_stop = _rank_zero(distribution, 'evaluation stop', lambda: dispatch.stop_at_boundary(len(reports)))
    total = time.perf_counter() - wall_start
    games = sum(r['games'] for r in reports)
    summary = dict(schema='v2-fused-measurement.v2', declared=context['declared'], lanes=args.lanes, mode=args.mode,
        order=args.order, row_order=row_order, torch_memory_fraction_override=args.torch_memory_fraction if args.torch_memory_fraction > 0 else None, iterations=reports, preparation_seconds=context['preparation_seconds'], wall_seconds_this_attempt=total,
        games=games, games_per_second_steady_mean=games / max(1e-9, sum(r['steady_seconds'] for r in reports)),
        scope='Throughput of the fused V2 pipeline; not a strength result.')
    if route_stop is not None:
        summary.update(status='STOPPED', reason='S0_TRANSFER_FAIL', stop_request=route_stop)
    def write_report():
        if args.segment_outcome and deferred and route_stop is None:
            dispatch.finish_committed_publications([
                item for item in snapshots[1 + historical_rounds:] if item.iteration >= branch_round
            ], report_error=lambda reason: log(
                'EVALUATION_REQUEST_ERROR', reason=reason))
            if historical_digests:
                v2_fused_state.verify_adopted_dispatches(out, historical_digests)
        if compact and reports:
            summary['iterations'] = v2_fused_state.read_state(out)['reports']
        write_json(out / 'report.json', summary)
        if args.segment_outcome:
            write_json(out / f'segment-{segment_job}.json', dict(
                status='STOPPED' if route_stop is not None else 'COMPLETE',
                attempt=None if args.segment_start is None else attempt,
                completed_rounds=len(reports), requested_round=args.max_iterations,
                declaration_sha256=declaration_sha256,
                checkpoint_sha256=snapshots[-1].checkpoint_sha256,
            ), durable=True)

    _rank_zero(distribution, 'final report', write_report)
    log('DONE', wall_seconds=total, iterations=len(reports), games=games)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
