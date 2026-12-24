"""Batched PROGRESS games using V2's transition and policy encoders."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import benchmark_device_selfplay as sampling
from . import engine_device_observation as encoder
from . import engine_device_trackers as trackers
from . import request_view, state as state_module, transition, v5_model
from .v2_engine_evaluation import disposition
from .v5_device_rollout import CAPPED, COMPLETE, REFUSED, RUNNING


class Batch(NamedTuple):
    state: object
    public: object
    opponent_public: object
    requests: jax.Array
    status: jax.Array
    switch_rejected: jax.Array
    held_valid: jax.Array
    held_engine_action: jax.Array
    known_disabled: jax.Array


def _retry_choices(batch, state, tables, actions, requested, deciding, forced, shown_ok, exec_ok, eligible):
    """Accumulate only facts disclosed by this turn's rejected choices, as in v5_device_rollout."""
    refusable = deciding & ~forced & shown_ok & ~exec_ok
    switches = refusable & ~batch.switch_rejected & (actions >= 4)
    moves, disabled = request_view.imprison_rejection(state, tables, refusable, actions)
    candidate = switches | moves
    other_fail = jnp.any(requested & ~exec_ok & ~candidate, axis=1)
    retry = eligible & jnp.any(candidate, axis=1) & ~other_fail
    return candidate, batch.switch_rejected | switches, batch.known_disabled | disabled, retry


def champion_slot(evaluator, params, observation):
    return evaluator(params, encoder.actor_inputs(observation))


def _observe(state, public, owners, legal, tables, *, known_disabled=None):
    owner_legal = legal[jnp.arange(len(owners)), owners]
    return encoder.encode(state, trackers.readout(public, owners), tables,
                          observer_sides=owners, legal_action_mask=owner_legal, known_disabled=known_disabled)


def _choose(output, observation):
    legal = observation.legal_action_mask
    logits = output.policy_logits
    action = jnp.argmax(jnp.where(legal, logits, -jnp.inf), axis=-1).astype(jnp.int32)
    valid = (output.valid & jnp.isfinite(output.value) & jnp.all(jnp.isfinite(logits), axis=-1)
             & (observation.error == 0) & jnp.any(legal, axis=-1))
    return action, valid


def make_batch(engine_tables, candidate_tables, model_config, opponent, *, max_requests, opponent_tables=None):
    """Compile an evaluation-only batch with one candidate and one opponent per lane.

    `opponent` selects a legal engine dispatch action and reports whether its
    requested input was usable. For request views with restrictions it receives
    known_disabled[B,4] for its own seat. Its parameters are passed dynamically so the
    same executable can serve multiple milestone checkpoints. Pass its encoder
    tables for a separately encoded opponent. State-only opponents and policies
    sharing the candidate encoder need only the candidate fold.
    """
    from .mechanics_guard import refuse_regression_fixture_world, require_admitted_tables
    refuse_regression_fixture_world(engine_tables, candidate_tables, opponent_tables, model_config,
        context='v2_engine_evaluation_device.make_batch')
    require_admitted_tables(engine_tables, candidate_tables,
        context='v2_engine_evaluation_device.make_batch')
    if opponent_tables is not None:
        require_admitted_tables(engine_tables, opponent_tables,
            context='v2_engine_evaluation_device.make_batch opponent')
    candidate_legality = request_view.switch_legality_of(
        candidate_tables, context='v2_engine_evaluation_device.make_batch')
    opponent_legality = (
        request_view.switch_legality_of(
            opponent_tables, context='v2_engine_evaluation_device.make_batch opponent')
        if opponent_tables is not None else candidate_legality
    )
    move_retry = getattr(engine_tables, 'restrictions', None) is not None
    separate_fold = opponent_tables is not None and opponent_tables.belief is not candidate_tables.belief

    def evaluate(raw, seats, seeds, enabled, candidate_params, opponent_params):
        state, public = transition.initialize_with_public(
            raw, engine_tables, belief_tables=candidate_tables.belief)
        opponent_public = None
        if separate_fold:
            _, opponent_public = transition.initialize_with_public(
                raw, engine_tables, belief_tables=opponent_tables.belief)
        rows = jnp.arange(len(seats))
        zeros_bool = jnp.zeros((len(seats), 2), dtype=bool)
        no_held_action = jnp.full((len(seats), 2), -1, dtype=jnp.int32)
        start = Batch(
            state, public, opponent_public, jnp.zeros_like(seats),
            jnp.where(enabled, RUNNING, REFUSED),
            zeros_bool, zeros_bool, no_held_action, jnp.zeros((len(seats), 2, 4), bool),
        )

        def tick(batch):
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

            own = _observe(state, batch.public, seats, own_legal, candidate_tables,
                           **disclosed(seats, candidate_legality))
            output = v5_model.forward(candidate_params, encoder.actor_inputs(own), model_config,
                                      compute_dtype='float32')
            own_action, own_valid = _choose(output, own)
            own_dispatch = encoder.map_actions(own, state, seats, own_action)
            foe = 1 - seats
            foe_public = batch.opponent_public if separate_fold else batch.public
            foe_dispatch, foe_valid = opponent(opponent_params, state, foe_public, foe, foe_legal,
                                               seeds, batch.requests, **disclosed(foe, opponent_legality))
            assembled = jnp.zeros_like(exec_legal[..., 0], dtype=jnp.int32)
            assembled = assembled.at[rows, seats].set(own_dispatch).at[rows, foe].set(foe_dispatch)
            actions = jnp.where(batch.held_valid, batch.held_engine_action, assembled)
            invalid = ((active_requested[rows, seats] & ~own_valid)
                       | (active_requested[rows, foe] & ~foe_valid))
            in_range = (actions >= 0) & (actions <= 8)
            clipped = jnp.clip(actions, 0, 8)[..., None]
            exec_ok = in_range & jnp.take_along_axis(exec_legal, clipped, axis=-1)[..., 0]
            shown_ok = in_range & jnp.take_along_axis(shown, clipped, axis=-1)[..., 0]
            forced = state_module.forced_seats(state)
            candidate, switches, disabled, row_rejected = _retry_choices(
                batch, state, engine_tables, actions, raw_requested, active_requested, forced,
                shown_ok, exec_ok, live & ~invalid & ~request_refused)
            before = state._replace(done=state.done | invalid | row_rejected)
            chance = transition.sample_chance_inputs(before)
            stepped = transition.step_with_public(before, actions, engine_tables, batch.public,
                                                  belief_tables=candidate_tables.belief, chance_inputs=chance)
            next_opponent = None
            if separate_fold:
                next_opponent = transition.step_with_public(
                    before, actions, engine_tables, foe_public, belief_tables=opponent_tables.belief,
                    chance_inputs=chance).trackers
            after = sampling.select_rows(row_rejected, state, stepped.step.state)
            next_public = sampling.select_rows(row_rejected, batch.public, stepped.trackers)
            if separate_fold:
                next_opponent = sampling.select_rows(row_rejected, foe_public, next_opponent)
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
            return Batch(after, next_public, next_opponent, requests, status,
                         next_switch_rejected, next_held_valid, next_held_action, next_disabled)

        end = jax.lax.while_loop(lambda batch: jnp.any(batch.status == RUNNING), tick, start)
        return end.status, end.state.winner, end.requests

    return jax.jit(evaluate)


def champion_opponent(evaluator, tables):
    def choose(params, state, public, sides, legal, seeds, requests, *, known_disabled=None):
        observation = _observe(state, public, sides, legal, tables, known_disabled=known_disabled)
        action, valid = _choose(champion_slot(evaluator, params, observation), observation)
        return encoder.map_actions(observation, state, sides, action), valid

    return choose
