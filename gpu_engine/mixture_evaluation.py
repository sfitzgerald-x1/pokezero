"""Evaluate a checkpoint of a cross-meta run, or of its specialize fork, under one declared rule set.

    python -m gpu_engine.mixture_evaluation REGISTRATION.json --sha256 DIGEST --out RECEIPT.json --batch-size 512

The single-source evaluators refuse a mixture archive: its declaration names no one world to play in. Here the registration
names that world, a registered rule set, and what each policy is shown as its format:

- the games, belief source, encoder tables, team bank and simulator are all the target rule set's;
- a policy trained with format ids needs an explicit ``conditioning_id`` that its own run trained: the target's own id, or
  ``live/latest`` or ``unknown``. A month the run never trained can be shown only as one of those two. A policy trained
  without ids takes null;
- each archive is read against its own run's declaration, whose pools and team rows it must name, and the shared vocabularies
  of both sides must be the same;
- a bank dealing a team that a policy's run, or a run its weights descend from, trains on is refused. ``ancestors`` lists the
  (declaration, runtime, plan_arm) of the runs the archive says it descends from, nearest first, or is []. The receipt's
  ``bank_checked_against_training_seeds`` is true only if every one of those runs was compared; otherwise
  ``bank_unchecked_reasons`` says what was not.

The registration has exactly ``KEYS``. A raw policy has ``SIDE_KEYS`` plus an optional pinned ``launch`` for a
specialization whose plan omits the fork cut. A blend has ``WISE_KEYS``. The opponent may also be ``"max_damage"``.
``constructor_metadata`` is the header of any pool written by the engine's mechanics build. ``plan_bank`` and the bank's own
header are checked by the declared evaluator's reader; the bank's ``root_identity.dist_tree`` is the simulator's build, also
for a historical month, whose own generator build is ``executed_sha256``. The receipt holds digests and outcomes, no paths.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

SCHEMA = 'pokezero.mixture_evaluation.v1'
RECEIPT_SCHEMA = 'pokezero.mixture_evaluation_receipt.v1'
KEYS = ('schema', 'ruleset', 'set_source_root', 'constructor_metadata', 'bank', 'plan_bank', 'panel', 'max_requests',
        'candidate', 'opponent')
SIDE_KEYS = ('declaration', 'runtime', 'plan_arm', 'archive', 'checkpoint_sha256', 'conditioning_id', 'ancestors')
WISE_KEYS = ('archive', 'conditioning_id', 'wise_ft')
ANCESTOR_KEYS = ('declaration', 'runtime', 'plan_arm')
MAX_DAMAGE = 'max_damage'


class MixtureEvaluationError(ValueError):
    """Every refusal of this module's own checks."""


def _exact(value: Any, keys: tuple, what: str) -> None:
    if type(value) is not dict or set(value) != set(keys):
        found = set(value) if type(value) is dict else set()
        raise MixtureEvaluationError(f'{what} has exactly its own keys (missing {sorted(set(keys) - found)}, unexpected '
                                     f'{sorted(found - set(keys))})')


def check_registration(document: Any) -> dict:
    _exact(document, KEYS, 'the registration')
    if document['schema'] != SCHEMA:
        raise MixtureEvaluationError(f'the registration schema is {SCHEMA!r}')
    for what in ('candidate', 'opponent'):
        side = document[what]
        if what == 'opponent' and side == MAX_DAMAGE:
            continue
        if type(side) is dict and 'wise_ft' in side:
            _exact(side, WISE_KEYS, what)
            _exact(side['wise_ft'], ('parent', 'child', 'alpha'), 'wise_ft')
            continue
        _raw_keys(side, f'the {what}')
        if type(side['ancestors']) is not list:
            raise MixtureEvaluationError(f'the {what}: ancestors is a list, empty when none is supplied')
        for ancestor in side['ancestors']:
            _exact(ancestor, ANCESTOR_KEYS, f'an ancestor of the {what}')
    panel = document['panel']
    if type(panel) is not list or len(panel) != 2 or any(type(value) is not int for value in panel):
        raise MixtureEvaluationError('panel is the first and last-plus-one cluster of the bank to play')
    if type(document['max_requests']) is not int or document['max_requests'] <= 0:
        raise MixtureEvaluationError('max_requests is a positive int')
    return document


def _raw_keys(side, role):
    keys = (*SIDE_KEYS, 'launch') if type(side) is dict and 'launch' in side else SIDE_KEYS
    _exact(side, keys, role)
    if 'launch' in side:
        _exact(side['launch'], ('path', 'sha256'), 'specialization launch')


def conditioning_row(mixture: Any, shared: Any, target: Any, conditioning_id: Any) -> int | None:
    """The vocabulary row a policy of ``mixture`` is shown when it plays ``target``, or None when it sees no format."""
    from pokezero import set_source_mixture as mixtures
    if not mixture.condition:
        if conditioning_id is not None:
            raise MixtureEvaluationError('this run trained without format ids; its conditioning_id is null')
        return None
    if mixture.has_overrides:
        mixture.check_conditioning(shared)
    if type(conditioning_id) is not str:
        raise MixtureEvaluationError(f'this run trained with format ids; state one of {mixture.conditioning_ids}')
    if conditioning_id not in mixture.conditioning_ids:
        raise MixtureEvaluationError(f'the run never trained format id {conditioning_id!r}; it trained {mixture.conditioning_ids}')
    if conditioning_id not in mixtures.RESERVED_FORMATS:
        source = {item.format_id: item.set_source for item in mixture.formats}[conditioning_id]
        if source != target.set_source:
            raise MixtureEvaluationError(f"format id {conditioning_id!r} is set source '{source}', but rule set "
                                         f"'{target.name}' plays '{target.set_source}'")
    return shared.format_row(conditioning_id)


@dataclass(frozen=True, eq=False)
class Side:
    """One policy: its admitted plan, its weights and the row it is shown."""
    spec: dict
    runtime: dict
    plan: Any
    shared: Any
    params: Any
    format_row: int | None
    trained_from: list | None = None    # the archive's lineage; None: the archive does not state one
    ancestors: tuple = ()               # an ``Ancestor`` for each run of it, or none
    wise_ft: dict | None = None
    ancestor_identity: dict | None = None
    parent_checkpoint_sha256: str | None = None
    archive_parent_checkpoint_sha256: str | None = None

    def identity(self) -> dict:
        """What the receipt says about it: digests and names, no path."""
        mixture = self.plan.set_source_mixture
        result = dict(run_id=self.plan.run_id, plan_arm=self.spec['plan_arm'], conditioning_id=self.spec['conditioning_id'],
                      declaration_sha256=self.spec['declaration']['sha256'], runtime_sha256=self.spec['runtime']['sha256'],
                      archive_sha256=self.spec['archive']['sha256'], checkpoint_sha256=self.spec['checkpoint_sha256'],
                      set_source_mixture_sha256=mixture.sha256, trained_formats=[item.format_id for item in mixture.formats],
                      pool_sha256=self.plan.pool_sha256, trained_from=self.trained_from)
        if self.wise_ft is not None:
            result['wise_ft'] = self.wise_ft
        if self.ancestor_identity is not None:
            result['ancestor_identity'] = self.ancestor_identity
        if self.parent_checkpoint_sha256 is not None:
            result['parent_checkpoint_sha256'] = self.parent_checkpoint_sha256
        if self.archive_parent_checkpoint_sha256 is not None:
            result['archive_parent_checkpoint_sha256'] = self.archive_parent_checkpoint_sha256
        return result


@dataclass(frozen=True, eq=False)
class Ancestor:
    """A run a policy's weights descend from: its admitted plan and runtime document."""
    plan: Any
    runtime: dict


def load_ancestors(specs: list, trained_from: list | None, *, context: str) -> tuple:
    """The supplied ancestors, each the run the archive names in that place. None supplied is allowed: the bank is then
    recorded as unchecked. No training pool is opened."""
    from pokezero import mixture_runtime, v5_worker as worker
    if not specs:
        return ()
    if not trained_from:
        raise MixtureEvaluationError(f'{context}: ancestors are supplied, but the archive names none')
    if len(specs) != len(trained_from):
        raise MixtureEvaluationError(f'{context}: the archive names {len(trained_from)} ancestor runs, not {len(specs)}')
    found = []
    for spec, stated in zip(specs, trained_from):
        declaration, runtime = worker._record(spec['declaration']), worker._record(spec['runtime'])
        if mixture_runtime.ancestor_identity(declaration) != stated:
            raise MixtureEvaluationError(f"{context}: the supplied ancestor is not the run {stated['run_id']!r} the archive "
                                         'descends from')
        inputs = worker._load_mixture_inputs(declaration, runtime, spec['plan_arm'], spec['declaration']['sha256'],
                                             material=None, verify_pool_files=False)
        found.append(Ancestor(inputs.plan, inputs.runtime))
    return tuple(found)


def load_side(spec: dict, target: Any, *, role: str) -> Side:
    """A policy read against its own run's declaration. No training pool is opened."""
    from pokezero import mixture_runtime, set_source_mixture as mixtures, shared_gen3_vocab as shared_vocab, v5_worker as worker
    from . import mixture_actor
    context = f'mixture evaluation {role}'
    if 'wise_ft' in spec:
        _exact(spec, WISE_KEYS, role)
        _exact(spec['archive'], ('path', 'sha256'), 'derived archive')
        _exact(spec['wise_ft'], ('parent', 'child', 'alpha'), 'wise_ft')
        params, metadata, trunk, fork = mixture_actor.load_wise_ft(
            worker._absolute(spec['archive']['path']), expected_archive_sha256=spec['archive']['sha256'],
            **spec['wise_ft'])
        if fork.plan.mechanics_revision != target.mechanics_revision:
            raise MixtureEvaluationError('WiSE-FT target mechanics differ')
        shared = shared_vocab.from_document(fork.vocabulary)
        row = conditioning_row(trunk.plan.set_source_mixture, shared, target, spec['conditioning_id'])
        child = dict(spec['wise_ft']['child'], archive=spec['archive'], conditioning_id=spec['conditioning_id'])
        return Side(child, fork.runtime, fork.plan, shared, params, row, metadata['trained_from'],
                    (Ancestor(trunk.plan, trunk.runtime),), metadata['wise_ft'],
                    archive_parent_checkpoint_sha256=metadata['parent_checkpoint_sha256'])
    _raw_keys(spec, role)
    declaration, runtime = worker._record(spec['declaration']), worker._record(spec['runtime'])
    if not mixtures._declares(declaration):
        raise MixtureEvaluationError(f'{context}: the run declares no set-source mixture; use the single-source evaluator')
    inputs = worker._load_mixture_inputs(declaration, runtime, spec['plan_arm'], spec['declaration']['sha256'], material=None,
                                         verify_pool_files=False)
    plan = inputs.plan
    mixture = mixture_runtime.check_plan(plan, context=context)
    if plan.mechanics_revision != target.mechanics_revision:
        raise MixtureEvaluationError(f"{context}: the run's mechanics are not those of rule set '{target.name}'")
    shared = shared_vocab.from_document(inputs.vocabulary)
    row = conditioning_row(mixture, shared, target, spec['conditioning_id'])   # before the weights are read
    worker._absolute(spec['archive']['path'])
    params, _, metadata = mixture_actor.load(
        spec['archive']['path'], plan=plan, expected_archive_sha256=spec['archive']['sha256'],
        expected_checkpoint_sha256=spec['checkpoint_sha256'])
    if metadata.get('training_identity') != mixture_runtime.training_identity(plan):
        raise MixtureEvaluationError(f'{context}: training identity including pool addressing differs from the archive')
    trained_from = metadata['trained_from']
    if 'launch' in spec and not trained_from:
        raise MixtureEvaluationError('specialization launch requires parent lineage')
    cut = None
    if trained_from:
        child = dict(declaration_sha256=spec['declaration']['sha256'], runtime_sha256=spec['runtime']['sha256'],
                     plan_arm=spec['plan_arm'])
        cut = mixture_actor._fork_cut(plan, trained_from[0], child, spec.get('launch'), metadata)
    return Side(spec, inputs.runtime, plan, shared, params, row, trained_from,
                load_ancestors(spec['ancestors'], trained_from, context=context),
                ancestor_identity=mixture_runtime.ancestor_identity(declaration), parent_checkpoint_sha256=cut,
                archive_parent_checkpoint_sha256=metadata.get('parent_checkpoint_sha256'))


def _run_unchecked(run: Any, target: Any, addresses: tuple[int, int]) -> str | None:
    """Refuse a bank whose teams this run trains on. Returns why the run could not be compared, or None."""
    from pokezero import mixture_runtime as runtimes
    from .pool_segments import training_seeds
    formats = run.runtime[runtimes.FORMATS_KEY]
    if target.set_source not in {item['set_source'] for item in formats}:
        return None
    if not runtimes.is_segmented(formats):
        return (f"run {run.plan.run_id!r} trained '{target.set_source}' from a plain pool, whose seeds only its own file "
                'states')
    identity = runtimes.training_identity(run.plan)
    first, last = identity['team_rows']
    addressing = identity.get('pool_addressing', 'global')
    for manifest in runtimes.segment_manifests(formats, compiled_tree_sha256=run.runtime['showdown']['compiled_tree_sha256']):
        if manifest['set_source'] == target.set_source and any(
                start <= addresses[1] and addresses[0] < stop for start, stop in training_seeds(manifest, addressing, first, last)):
            raise MixtureEvaluationError(f'the bank deals teams that run {run.plan.run_id!r} trains on')
    return None


def bank_unchecked_reasons(sides: Any, target: Any, addresses: tuple[int, int]) -> list[str]:
    """Refuse a bank whose teams a side, or a run its weights descend from, trains on: banks and training pools draw from
    one address space per generator, and a run's whole declared rows count. Returns what could not be compared; only an
    empty list means the bank is held out from everything the weights have seen."""
    reasons = []
    for side in sides:
        name = side.plan.run_id
        reasons += [_run_unchecked(run, target, addresses) for run in (side, *side.ancestors)]
        if side.trained_from is None:
            reasons.append(f'the archive of run {name!r} does not state which runs its weights descend from')
        elif len(side.ancestors) != len(side.trained_from):
            reasons.append(f"run {name!r} descends from {[item['run_id'] for item in side.trained_from]}, whose declarations "
                           'and runtimes were not supplied')
        elif not side.trained_from and getattr(side.plan, 'fork_tail_end_lr', None) is not None:
            reasons.append(f'run {name!r} uses a fork tail but its archive names no parent')
        elif not side.trained_from and len(side.plan.set_source_mixture.formats) == 1:
            reasons.append(f'run {name!r} trains one format, as a specialized run does, but its archive names no parent')
    return list(dict.fromkeys(reason for reason in reasons if reason is not None))


@dataclass(frozen=True, eq=False)
class World:
    """The target rule set's compiled tables, on the shared vocabulary. ``tables``: by the sides' self_moves."""
    metadata: dict
    show: dict
    dex: Any
    engine: Any
    tables: dict
    targets: tuple = ()
    bound: tuple = ()


def side_params(world, side):
    if getattr(side.plan, 'mixture_calc', None) is None:
        return side.params
    for owner, params in world.bound:
        if owner is side:
            return params
    raise MixtureEvaluationError('no calculator admitted for this side')


def table_key(plan):
    return bool(plan.self_moves), getattr(plan, 'set_posterior_law', None)


def side_tables(world, plan):
    key = table_key(plan)
    if key[1] is None and key not in world.tables:
        return world.tables[key[0]]  # legacy standalone world
    return world.tables[key]


def build_world(target: Any, runtime: dict, shared: Any, *, set_source_root: str, metadata: dict, self_moves: Any = None, sides=()) -> World:
    """As ``mixture_runtime.prepare_formats`` builds one training format, without a team pool."""
    from pokezero import set_source as sources, v5_worker as worker
    from pokezero.declared_binding import checked_dex, checked_node, verify_mechanics_checkout
    from pokezero.live_protocol_actor import ActorContract
    from . import device_set_posterior, public_belief, v4_encoder
    from .mechanics_guard import (compile_admitted_observation_tables, compile_admitted_tables, require_contract_engine_mechanics,
                                  require_pool_engine_mechanics)
    context, show = f"mixture evaluation under '{target.name}'", runtime['showdown']
    contract = ActorContract.for_set_source(target.set_source, target.mechanics_revision)
    mechanics = require_contract_engine_mechanics(contract, context=context)
    require_pool_engine_mechanics(metadata, declared=mechanics, context=context)
    for what, tree in (('runtime simulator', show['compiled_tree_sha256']),
                       ('constructor metadata', (metadata.get('compiled_tree') or {}).get('sha256'))):
        if tree != target.simulator_compiled_tree_sha256:
            raise MixtureEvaluationError(f'{context}: the {what} is another build than the rule set\'s')
    checkout = verify_mechanics_checkout(runtime, contract, context=context)
    if sides:
        from types import SimpleNamespace
        from pokezero.mixture_layers import resolve_target
        compiled, identities, bound = {}, [], []
        for side in sides:
            plan = side.plan
            if side.wise_ft is not None:
                plan = SimpleNamespace(**vars(plan), conditioning_mixture=side.ancestors[0].plan.set_source_mixture)
            resolved = resolve_target(plan, target.name, checkout, worker._absolute(set_source_root),
                                      shared, side.spec['conditioning_id'])
            identities.append(resolved.identity)
            if getattr(plan, 'mixture_calc', None) is not None:
                bound.append((side, resolved.bind(side.params)))
            key = table_key(plan)
            if key in compiled:
                continue
            if not compiled:
                engine, compiled[key] = compile_admitted_tables(metadata, resolved.catalog, source=resolved.source,
                                                                declared=mechanics, context=context)
            else:
                compiled[key] = compile_admitted_observation_tables(metadata, resolved.catalog, engine_tables=engine,
                                                                    declared=mechanics, context=context)
        return World(metadata, show, checked_dex(checkout), engine, compiled, tuple(identities), tuple(bound))
    # Standalone law-off table census, without an actor.
    tables = sources.load(target.set_source, set_source_root=worker._absolute(set_source_root), mechanics_root=checkout.root,
                          dex=checked_dex(checkout, context=context), node=checked_node(checkout, context=context),
                          shared_vocabulary=shared)
    checked_node(checkout, context=f'{context}, after the build')
    source, dex = tables.world.source, checked_dex(checkout, context=context)
    device_set_posterior.register_source(source)
    belief = public_belief.compile_source(source)

    def catalog(own_moves):
        encoder = replace(contract, self_moves=own_moves)
        return v4_encoder.compile_encoder(belief, dex, shared.category, simulator_revision=mechanics,
                                          checkpoint_sha256=encoder.checkpoint_sha256, feature_masks=encoder.encoder_masks())
    first, *others = dict.fromkeys(self_moves)
    engine, observation = compile_admitted_tables(metadata, catalog(first), source=source, declared=mechanics, context=context)
    compiled = {first: observation}
    for own_moves in others:
        compiled[own_moves] = compile_admitted_observation_tables(metadata, catalog(own_moves), engine_tables=engine,
                                                                  declared=mechanics, context=context)
    return World(metadata, show, dex, engine, compiled)


def shown_as(observation: Any, format_row: int | None) -> Any:
    """The observation with one format row in every lane; unchanged for a policy that sees no format."""
    if format_row is None:
        return observation
    import jax.numpy as jnp
    from .v2_collector import condition_observation
    return condition_observation(observation, jnp.full(len(observation.error), format_row, jnp.int32))


def batch_factory(format_row: int | None):
    """The batch builder for a candidate shown ``format_row``: the frozen ``make_batch`` itself for a candidate that sees
    no format, else ``mixture_evaluation_device.make_conditioned_batch`` with the row bound."""
    if format_row is None:
        from .v2_engine_evaluation_device import make_batch
        return make_batch
    from .mixture_evaluation_device import make_conditioned_batch
    return partial(make_conditioned_batch, format_row=format_row)


def policy_opponent(model_config: Any, tables: Any, format_row: int | None):
    """A mixture policy in the opponent's seat: the candidate's own rule, raw greedy over legal actions."""
    from . import engine_device_observation as encoder, v2_engine_evaluation_device as device, v5_model

    def choose(params, state, public, sides, legal, seeds, requests, *, known_disabled=None):
        observation = device._observe(state, public, sides, legal, tables, known_disabled=known_disabled)
        observation = shown_as(observation, format_row)
        output = v5_model.forward(params, encoder.actor_inputs(observation), model_config, compute_dtype='float32')
        action, valid = device._choose(output, observation)
        return encoder.map_actions(observation, state, sides, action), valid
    return choose


def make_match(world: World, candidate: Side, opponent: Side | None, *, max_requests: int):
    """(compiled batch, opponent parameters). ``opponent`` None is max damage."""
    own = side_tables(world, candidate.plan)
    options = {}
    if opponent is None:
        from . import v2_engine_eval_max_damage as max_damage
        rival = max_damage.opponent(max_damage.compile_tables(world.metadata['vocabulary'], world.dex), world.engine.struggle)
    else:
        tables = side_tables(world, opponent.plan)
        rival = policy_opponent(opponent.plan.model, tables, opponent.format_row)
        if tables is not own:
            options['opponent_tables'] = tables
    execute = batch_factory(candidate.format_row)(world.engine, own, candidate.plan.model, rival, max_requests=max_requests,
                                                  **options)
    return execute, None if opponent is None else side_params(world, opponent)


def wire_ruleset(name):
    """Live targets include the undeclared April champion world."""
    from pokezero import rulesets
    return rulesets.get(name)


def target_ruleset(name):
    target = wire_ruleset(name)
    if target.set_source is None or target.mechanics_revision is None:
        raise MixtureEvaluationError(f"rule set '{target.name}' declares no set source and mechanics for a mixture to play")
    return target


def evaluate(document: Any, *, batch_size: int) -> dict:
    """Play the registered panel, both seats of every cluster, and return the result part of the receipt."""
    from pokezero import v5_worker as worker
    from pokezero.multimeta_promotion import INFERENCE, game_score
    from . import v2_engine_eval_runner as runner
    from .v2_engine_evaluation import score
    check_registration(document)
    if type(batch_size) is not int or batch_size <= 0:
        raise MixtureEvaluationError('the batch size is a positive int')
    target = target_ruleset(document['ruleset'])
    candidate = load_side(document['candidate'], target, role='candidate')
    opponent = None if document['opponent'] == MAX_DAMAGE else load_side(document['opponent'], target, role='opponent')
    sides = [side for side in (candidate, opponent) if side is not None]
    if len({side.shared.binding for side in sides}) != 1 or len({side.shared.labels.sha256 for side in sides}) != 1:
        raise MixtureEvaluationError('the two policies read different shared vocabularies')
    bank, panel = document['bank'], document['panel']
    _exact(bank, ('path', 'sha256'), 'the bank')
    rows, first_cluster, addresses = runner._bank_slice(
        Path(worker._absolute(bank['path'])).read_bytes(), bank_sha256=bank['sha256'], plan_bank=document['plan_bank'],
        set_source=target.set_source, ruleset_tree=target.simulator_compiled_tree_sha256, panel_start=panel[0], panel_stop=panel[1])
    unchecked = bank_unchecked_reasons(sides, target, addresses)
    if unchecked and any(side.wise_ft is not None for side in sides):
        raise MixtureEvaluationError(f'WiSE-FT requires a checked bank: {unchecked}')
    world = build_world(target, candidate.runtime, candidate.shared, set_source_root=document['set_source_root'],
                        metadata=worker._record(document['constructor_metadata']),
                        sides=sides)
    cells = runner._declared_schedule(rows)
    arrays, genders = runner._declared_decode(rows, metadata=world.metadata, show=world.show)
    execute, rival = make_match(world, candidate, opponent, max_requests=document['max_requests'])
    outcomes = runner._play(cells, arrays, genders, execute, side_params(world, candidate), rival, batch_size)
    result = score(cells, outcomes, max_requests=document['max_requests'])
    if any(side.wise_ft is not None for side in sides):
        result['score'] = sum(game_score(g.seat, g.capped, g.winner) for g in outcomes) / len(cells)
    return dict(inference=INFERENCE, ruleset=target.name, ruleset_sha256=target.sha256, set_source=target.set_source,
                mechanics_revision=target.mechanics_revision, bank_sha256=bank['sha256'], first_cluster=first_cluster,
                clusters=len(rows), team_addresses=list(addresses), bank_checked_against_training_seeds=not unchecked,
                bank_unchecked_reasons=unchecked, max_requests=document['max_requests'], candidate=candidate.identity(),
                opponent=MAX_DAMAGE if opponent is None else opponent.identity(),
                result=result, **(dict(targets=list(world.targets)) if any(table_key(s.plan)[1] for s in sides) else {}),
                games=[[game.seed, game.seat, game.requests, game.capped, game.winner] for game in outcomes])


def _source_commit() -> str:
    root = Path(__file__).resolve().parents[1]
    git = lambda *args: subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if git('status', '--porcelain', '--', 'gpu_engine', 'src/pokezero'):
        raise MixtureEvaluationError('the evaluator source has uncommitted changes')
    return git('rev-parse', 'HEAD')


def run(registration: Any, sha256: str, out: Any, *, batch_size: int) -> dict:
    """The command: one GPU, a digest-bound registration, and a receipt that is created once."""
    from .v2_engine_eval_runner import _strict_json
    blob, out = Path(registration).read_bytes(), Path(out)
    if hashlib.sha256(blob).hexdigest() != sha256:
        raise MixtureEvaluationError('the registration bytes are not the registered ones')
    if out.exists():
        raise FileExistsError(out)
    document, commit = check_registration(_strict_json(blob, context='registration')), _source_commit()
    import jax
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != 'gpu':
        raise MixtureEvaluationError('an evaluation runs on exactly one visible GPU')
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    receipt = dict(evaluate(document, batch_size=batch_size), schema=RECEIPT_SCHEMA, registration_sha256=sha256,
                   source_commit=commit, batch_size=batch_size)
    with out.open('x') as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False)
    return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('registration', type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--batch-size', required=True, type=int)
    args = parser.parse_args(argv)
    receipt = run(args.registration, args.sha256, args.out, batch_size=args.batch_size)
    print(json.dumps(receipt['result'], sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
