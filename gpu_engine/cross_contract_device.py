"""Cross-contract diagnostic only. Both folds receive one battle, one action pair and one chance draw.

Keep the V2 retry protocol, but compare both numerical states before advancing.
No diagnostic tables are registered for operational use.
"""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import benchmark_device_selfplay as sampling
from . import engine_device_observation as encoder
from . import engine_device_trackers as trackers
from . import encoder_numeric, request_view, state as state_module, transition, v5_model
from . import v2_engine_eval_max_damage as baseline
from .v2_engine_evaluation import disposition
from .v2_engine_evaluation_device import Batch, _choose, _retry_choices
from .v5_device_rollout import CAPPED, COMPLETE, REFUSED, RUNNING


def _different(left, right):
    differences = jax.tree.map(lambda x, y: jnp.any(x != y, axis=tuple(range(1, x.ndim))), left, right)
    return jnp.any(jnp.stack(jax.tree.leaves(differences)), axis=0)


def _categories(ids, vocabulary):
    """Count non-padding categorical cells before replacing hashed OOV buckets."""
    start = 1 + len(vocabulary.tokens)
    missing = (ids >= start) & (ids < start + vocabulary.oov_buckets)
    counts = jnp.stack([missing.sum((1, 2)), (ids != 0).sum((1, 2))], axis=1).astype(jnp.int32)
    return jnp.where(missing, 0, ids), counts


def _observe(state, public, sides, legal, tables, *, known_disabled=None):
    from pokezero import showdown

    view = trackers.readout(public, sides)
    observation = encoder.encode(state, view, tables, observer_sides=sides,
                                 legal_action_mask=legal[jnp.arange(len(sides)), sides],
                                 known_disabled=known_disabled)
    # A public reveal outside the source's lexical catalog has source index
    # zero. The belief writer then emits inferred possibilities. Restore the
    # revealed category from the engine lookup in both copies of the foe row.
    ids = observation.categorical_ids
    for revealed, lexical, category, offset, width in (
            (view.item, tables.belief.engine_item, tables.items,
             showdown.CATEGORY_BELIEF_ITEM_OFFSET, showdown.BELIEF_ITEM_BUCKET_COUNT),
            (view.ability, tables.belief.engine_ability, tables.abilities,
             showdown.CATEGORY_BELIEF_ABILITY_OFFSET, showdown.BELIEF_ABILITY_BUCKET_COUNT)):
        safe = jnp.clip(revealed, 0, len(category) - 1)
        outside = view.present & (revealed > 0) & (lexical[safe] == 0)
        replacement = jnp.where(jnp.arange(width) == 0, category[safe, None], 0)
        for start in (7, 23):
            region = (slice(None), slice(start, start + 6), slice(offset, offset + width))
            ids = ids.at[region].set(jnp.where(outside[..., None], replacement, ids[region]))
    return observation._replace(categorical_ids=ids)


def _policy(reader, *, allow_oov=False):
    from . import champion, mixture_evaluation
    from pokezero.v5_model import TOKEN_ROLES

    config = reader.model
    kind = reader.identity['kind']
    format_row = reader.identity['format_row']
    vocabulary = reader.vocabulary
    if allow_oov and kind not in ('v5', 'champion'):
        raise ValueError('only legacy readers may pad unknown categories')

    def choose(tables, params, state, public, sides, legal, seeds, requests, *, known_disabled=None):
        observation = _observe(state, public, sides, legal, tables, known_disabled=known_disabled)
        observation = mixture_evaluation.shown_as(observation, format_row)
        # The posterior fold already maps engine IDs through its own source
        # tables (absent species/predicates use row zero). Only categorical
        # embeddings use hashed unknown rows. Never rewrite battle or public IDs.
        if kind == 'champion':
            inputs = encoder.champion_inputs(observation)
            ids, counts = _categories(inputs['categorical'], vocabulary)
            inputs['categorical'] = ids
            valid = (jnp.all((ids >= 0) & (ids < config.vocabulary), axis=(1, 2))
                     & jnp.all(jnp.isfinite(inputs['numeric']), axis=(1, 2))
                     & jnp.all(inputs['token_types'] == jnp.asarray(TOKEN_ROLES[:23]), axis=1)
                     & jnp.any(inputs['attention'], axis=1))
            result = champion.forward(params, **inputs, c=config, compute_dtype='float32')
            output = v5_model.Output(result.policy_logits, result.value, None, valid)
        else:
            ids, counts = _categories(observation.categorical_ids, vocabulary)
            inputs = encoder.actor_inputs(observation._replace(categorical_ids=ids))
            output = v5_model.forward(params, inputs, config, compute_dtype='float32')
        action, valid = _choose(output, observation)
        if not allow_oov:
            valid &= counts[:, 0] == 0
        if kind == 'mixture':
            counts = jnp.zeros_like(counts)
        return encoder.map_actions(observation, state, sides, action), valid, counts
    return choose


# The transition cache is independent of the actors and the number of folds.
# Bind numeric lookups inside each trace so their arrays are runtime operands.
@jax.jit
def jit_init(raw, engine_tables, belief_tables, numeric_tables):
    with encoder_numeric.bind_tables(jax.lax.stop_gradient(numeric_tables)):
        return transition.initialize_with_public(raw, engine_tables, belief_tables=belief_tables)


@jax.jit
def jit_step_public(before, actions, engine_tables, public, belief_tables, chance, numeric_tables):
    with encoder_numeric.bind_tables(jax.lax.stop_gradient(numeric_tables)):
        return transition.step_with_public(before, actions, engine_tables, public,
                                           belief_tables=belief_tables, chance_inputs=chance)


@jax.jit
def _start(state, public, other, opponent_public, enabled, seats):
    if other is not None:
        enabled = enabled & ~_different(state, other)
    zeros_bool = jnp.zeros((len(seats), 2), dtype=bool)
    batch = Batch(
        state, public, opponent_public, jnp.zeros_like(seats),
        jnp.where(enabled, RUNNING, REFUSED),
        zeros_bool, zeros_bool, jnp.full((len(seats), 2), -1, jnp.int32),
        jnp.zeros((len(seats), 2, 4), bool),
    )
    return batch, jnp.zeros((len(seats), 2), jnp.int32), jnp.any(enabled)


class _Request(NamedTuple):
    state: state_module.BattleState
    live: jax.Array
    raw_requested: jax.Array
    request_refused: jax.Array
    active_requested: jax.Array
    exec_legal: jax.Array
    shown: jax.Array


@partial(jax.jit, static_argnames=('candidate_legality', 'opponent_legality'))
def jit_pre_step(batch, seats, engine_tables, candidate_legality, opponent_legality):
    rows = jnp.arange(len(seats))
    move_retry = getattr(engine_tables, 'restrictions', None) is not None
    live = batch.status == RUNNING
    state = batch.state._replace(done=batch.state.done | ~live)
    raw_requested = sampling.request_seats(state) & live[:, None]
    request_refused = sampling.refused_boundaries(state) & live
    active_requested = raw_requested & ~batch.held_valid
    exec_legal = transition.action_mask(state, engine_tables)
    if candidate_legality == request_view.REQUEST or opponent_legality == request_view.REQUEST:
        request_shown = request_view.shown_mask(state, engine_tables, batch.switch_rejected, batch.known_disabled)
    else:
        request_shown = exec_legal
    own_legal = request_shown if candidate_legality == request_view.REQUEST else exec_legal
    foe_legal = request_shown if opponent_legality == request_view.REQUEST else exec_legal
    if candidate_legality == opponent_legality:
        shown = own_legal
    else:
        is_candidate_seat = (jnp.arange(2)[None, :] == seats[:, None])[..., None]
        shown = jnp.where(is_candidate_seat, own_legal, foe_legal)

    def disclosed(owners, legality):
        if move_retry and legality == request_view.REQUEST:
            return dict(known_disabled=batch.known_disabled[rows, owners])
        return {}

    request = _Request(state, live, raw_requested, request_refused, active_requested, exec_legal, shown)
    foe = 1 - seats
    return (request, foe, own_legal, foe_legal,
            disclosed(seats, candidate_legality), disclosed(foe, opponent_legality))


def _jit_policy(policy):
    @jax.jit
    def choose(tables, params, state, public, sides, legal, seeds, requests, options, numeric_tables):
        with encoder_numeric.bind_tables(jax.lax.stop_gradient(numeric_tables)):
            return policy(tables, params, state, public, sides, legal, seeds, requests, **options)
    return choose


@jax.jit
def _jit_max_damage(params, struggle, state, public, sides, legal, seeds, requests, options):
    choose = baseline.opponent(params, struggle)
    dispatch, valid = choose(None, state, public, sides, legal, seeds, requests, **options)
    return dispatch, valid, jnp.zeros((len(sides), 2), jnp.int32)


@jax.jit
def jit_retry_and_chance(batch, request, seats, foe, engine_tables, own_dispatch, own_valid,
                         foe_dispatch, foe_valid):
    state, live, raw_requested, request_refused, active_requested, exec_legal, shown = request
    rows = jnp.arange(len(seats))
    assembled = jnp.zeros_like(exec_legal[..., 0], dtype=jnp.int32)
    assembled = assembled.at[rows, seats].set(own_dispatch).at[rows, foe].set(foe_dispatch)
    actions = jnp.where(batch.held_valid, batch.held_engine_action, assembled)
    invalid = ((active_requested[rows, seats] & ~own_valid)
               | (active_requested[rows, foe] & ~foe_valid))
    in_range = (actions >= 0) & (actions <= 8)
    clipped = jnp.clip(actions, 0, 8)[..., None]
    exec_ok = in_range & jnp.take_along_axis(exec_legal, clipped, axis=-1)[..., 0]
    shown_ok = in_range & jnp.take_along_axis(shown, clipped, axis=-1)[..., 0]
    invalid |= request_refused | jnp.any(active_requested & ~shown_ok, axis=1)
    forced = state_module.forced_seats(state)
    candidate, switches, disabled, row_rejected = _retry_choices(
        batch, state, engine_tables, actions, raw_requested, active_requested, forced,
        shown_ok, exec_ok, live & ~invalid)
    invalid |= ~row_rejected & jnp.any(raw_requested & ~exec_ok, axis=1)
    before = state._replace(done=state.done | invalid | row_rejected)
    chance = transition.sample_chance_inputs(before)
    return before, actions, chance, (invalid, candidate, switches, disabled, row_rejected)


@jax.jit
def jit_post_step(batch, request, actions, retry, stepped, shadow, totals, counts, foe, max_requests):
    state, live, raw_requested = request.state, request.live, request.raw_requested
    invalid, candidate, switches, disabled, row_rejected = retry
    rows = jnp.arange(len(foe))
    totals += jnp.where(request.active_requested[rows, foe, None], counts, 0)
    next_opponent = None
    if shadow is not None:
        invalid |= _different(stepped.step.state, shadow.step.state)
        invalid |= stepped.step.invalid_actions != shadow.step.invalid_actions
        next_opponent = sampling.select_rows(row_rejected, batch.opponent_public, shadow.trackers)
    after = sampling.select_rows(row_rejected, state, stepped.step.state)
    next_public = sampling.select_rows(row_rejected, batch.public, stepped.trackers)
    requests = batch.requests + live.astype(jnp.int32)
    refused, complete, capped = disposition(live=live,
        refused=invalid | (~row_rejected & stepped.step.invalid_actions), done=after.done,
        requests=requests, cap=max_requests)
    status = jnp.where(refused, REFUSED, jnp.where(complete, COMPLETE,
                       jnp.where(capped, CAPPED, batch.status)))
    keep = row_rejected & (status == RUNNING)
    next_switch_rejected = keep[:, None] & switches
    next_disabled = keep[:, None, None] & disabled
    next_held_valid = keep[:, None] & raw_requested & ~candidate
    next_held_action = jnp.where(next_held_valid, actions, jnp.int32(-1))
    next_batch = Batch(after, next_public, next_opponent, requests, status,
                       next_switch_rejected, next_held_valid, next_held_action, next_disabled)
    return next_batch, totals, jnp.any(next_batch.status == RUNNING)


def _batch(engine_tables, candidate_tables, opponent_tables, candidate_policy, opponent, max_requests):
    candidate_legality = request_view.switch_legality_of(
        candidate_tables, context='cross_contract_device')
    opponent_legality = (
        request_view.switch_legality_of(
            opponent_tables, context='cross_contract_device opponent')
        if opponent_tables is not None else candidate_legality
    )
    separate_fold = opponent_tables is not None and opponent_tables.belief is not candidate_tables.belief

    jit_choose_a = _jit_policy(candidate_policy)
    jit_choose_b = _jit_policy(opponent) if opponent_tables is not None else _jit_max_damage

    def evaluate(raw, seats, seeds, enabled, candidate_params, opponent_params,
                 engine_tables, candidate_tables, opponent_tables, numeric_tables):
        state, public = jit_init(raw, engine_tables, candidate_tables.belief, numeric_tables)
        other = opponent_public = None
        if separate_fold:
            other, opponent_public = jit_init(raw, engine_tables, opponent_tables.belief, numeric_tables)
        batch, totals, any_running = _start(state, public, other, opponent_public, enabled, seats)

        # Only the continuation scalar crosses to the host. Every live tick,
        # including a rejected choice, consumes a request in jit_post_step.
        while bool(any_running):
            request, foe, own_legal, foe_legal, own_options, foe_options = jit_pre_step(
                batch, seats, engine_tables, candidate_legality, opponent_legality)
            own_dispatch, own_valid, _ = jit_choose_a(
                candidate_tables, candidate_params, request.state, batch.public, seats, own_legal,
                seeds, batch.requests, own_options, numeric_tables)
            foe_public = batch.opponent_public if separate_fold else batch.public
            foe_args = (request.state, foe_public, foe, foe_legal, seeds, batch.requests, foe_options)
            if opponent_tables is None:
                foe_dispatch, foe_valid, counts = jit_choose_b(opponent_params, engine_tables.struggle, *foe_args)
            else:
                foe_dispatch, foe_valid, counts = jit_choose_b(
                    opponent_tables, opponent_params, *foe_args, numeric_tables)
            before, actions, chance, retry = jit_retry_and_chance(
                batch, request, seats, foe, engine_tables, own_dispatch, own_valid, foe_dispatch, foe_valid)
            stepped = jit_step_public(before, actions, engine_tables, batch.public,
                                      candidate_tables.belief, chance, numeric_tables)
            shadow = None
            if separate_fold:
                shadow = jit_step_public(before, actions, engine_tables, foe_public,
                                         opponent_tables.belief, chance, numeric_tables)
            batch, totals, any_running = jit_post_step(
                batch, request, actions, retry, stepped, shadow, totals, counts, foe, max_requests)
        return batch.status, batch.state.winner, batch.requests, totals

    return evaluate
