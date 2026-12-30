"""Target-bound raw greedy serving on the same device requests as mixture evaluation.

Export a path-free contract once with export(). Rebuild with bind(expected=...)
using the same registered side and constructor header. Call choose with engine
state, public trackers, sides, physical legal mask, seeds and request counts.
As in evaluation, a false validity flag refuses dispatch.
"""
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from typing import Callable

from gpu_engine import mechanics_guard, mixture_evaluation as evaluation
from . import actions, set_source_mixture as mixtures, shared_gen3_vocab, v5_contract, v5_worker


@dataclass(frozen=True)
class BoundActor:
    contract: dict
    engine: object
    choose: Callable


def bind(*, ruleset, side, set_source_root, constructor_metadata, expected):
    target = evaluation.target_ruleset(ruleset)
    if not side.get('conditioning_id'):
        raise ValueError('serving requires a declared target and explicit conditioning id')
    actor = evaluation.load_side(side, target, role='serving')
    plan = actor.plan
    if actor.format_row is None or actor.format_row != actor.shared.format_row(side['conditioning_id']):
        raise ValueError('serving conditioning row differs')
    if (actor.trained_from is None or len(actor.ancestors) != len(actor.trained_from)
            or (not actor.trained_from and (len(plan.set_source_mixture.formats) == 1
                                           or getattr(plan, 'fork_tail_end_lr', None) is not None))):
        raise ValueError('serving requires complete lineage')
    mixture = plan.set_source_mixture
    if actor.trained_from and side['conditioning_id'] == mixtures.LIVE_FORMAT and not any(
            item.set_source == target.set_source and mixture.rates(item)[1] for item in mixture.formats):
        raise ValueError('LIVE target differs from the specialization')
    own = bool(plan.self_moves)
    contract = dict(schema='pokezero.mixture_serving.v1', ruleset=target.name, ruleset_sha256=target.sha256,
                    set_source=target.set_source, mechanics_revision=target.mechanics_revision,
                    constructor_sha256=constructor_metadata['sha256'], actor=actor.identity(), self_moves=own,
                    observation=v5_contract.OBSERVATION_SCHEMA_VERSION_V5, vocabulary=actor.shared.binding,
                    labels=actor.shared.labels.sha256, format_token=shared_gen3_vocab.FORMAT_TOKEN,
                    format_column=shared_gen3_vocab.FORMAT_COLUMN, format_row=actor.format_row,
                    action_schema=actions.ACTION_SCHEMA_VERSION, action_count=actions.ACTION_COUNT,
                    legal_mask='physical_bool_to_canonical', inference='public_raw_greedy_float32')
    world = evaluation.build_world(target, actor.runtime, actor.shared, set_source_root=set_source_root,
                                   metadata=v5_worker._record(constructor_metadata), sides=[actor])
    if evaluation.table_key(plan)[1] is not None:
        contract.update(schema='pokezero.mixture_serving.v2', target=world.targets[0])
    if expected is not None and json.dumps(contract, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('serving contract differs')
    tables = evaluation.side_tables(world, plan)
    mechanics_guard.require_admitted_tables(world.engine, tables, context='mixture serving')
    choose = evaluation.policy_opponent(plan.model, tables, actor.format_row)
    return BoundActor(contract, world.engine, partial(choose, evaluation.side_params(world, actor)))


def export(out, **binding):
    actor = bind(expected=None, **binding)
    with Path(out).open('x') as stream:
        json.dump(actor.contract, stream, sort_keys=True, allow_nan=False)
    return actor
