"""The evaluation batch of a candidate that is shown a format row (gpu_engine.mixture_evaluation).

``v2_engine_evaluation_device.make_batch`` is a frozen, reviewed source with no format row. ``make_conditioned_batch`` is
its loop written out, with one difference: the format row goes into the candidate's observation before the network reads
it. Nothing of the frozen module is replaced, rebound or patched. tests/test_multimeta_segments_and_eval.py compares the
two functions statement by statement, so a change to either one alone fails there.
"""
import jax
import jax.numpy as jnp

from . import benchmark_device_selfplay as sampling
from . import engine_device_observation as encoder
from . import request_view, state as state_module, transition, v5_model
from . import v2_engine_evaluation_device as device
from .v2_collector import condition_observation
from .v2_engine_evaluation import disposition
from .v2_engine_evaluation_device import Batch, _choose
from .v5_device_rollout import CAPPED, COMPLETE, REFUSED, RUNNING


def make_conditioned_batch(engine_tables, candidate_tables, model_config, opponent, *, max_requests, format_row,
                           opponent_tables=None):
    """``make_batch`` for a candidate shown ``format_row``, a row of the shared vocabulary. The opponent's observation is
    its own (``mixture_evaluation.policy_opponent``)."""
    from .mechanics_guard import refuse_regression_fixture_world, require_admitted_tables
    refuse_regression_fixture_world(engine_tables, candidate_tables, opponent_tables, model_config,
        context='mixture_evaluation_device.make_conditioned_batch')
    require_admitted_tables(engine_tables, candidate_tables,
        context='mixture_evaluation_device.make_conditioned_batch')
    if opponent_tables is not None:
        require_admitted_tables(engine_tables, opponent_tables,
            context='mixture_evaluation_device.make_conditioned_batch opponent')
    candidate_legality = request_view.switch_legality_of(
        candidate_tables, context='mixture_evaluation_device.make_conditioned_batch')
    opponent_legality = (
        request_view.switch_legality_of(
            opponent_tables, context='mixture_evaluation_device.make_conditioned_batch opponent')
        if opponent_tables is not None else candidate_legality
    )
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
            zeros_bool, zeros_bool, no_held_action,
        )

        def tick(batch):
            live = batch.status == RUNNING
            state = batch.state._replace(done=batch.state.done | ~live)
            raw_requested = sampling.request_seats(state) & live[:, None]
            request_refused = sampling.refused_boundaries(state) & live
            active_requested = raw_requested & ~batch.held_valid
            exec_legal = transition.action_mask(state, engine_tables)
            if candidate_legality == request_view.REQUEST or opponent_legality == request_view.REQUEST:
                request_shown = request_view.shown_mask(state, engine_tables, batch.switch_rejected)
            else:
                request_shown = exec_legal
            own_legal = request_shown if candidate_legality == request_view.REQUEST else exec_legal
            foe_legal = request_shown if opponent_legality == request_view.REQUEST else exec_legal
            if candidate_legality == opponent_legality:
                shown = own_legal
            else:
                is_candidate_seat = (jnp.arange(2)[None, :] == seats[:, None])[..., None]
                shown = jnp.where(is_candidate_seat, own_legal, foe_legal)
            own = condition_observation(device._observe(state, batch.public, seats, own_legal, candidate_tables),
                                        jnp.full(len(seats), format_row, jnp.int32))   # the one difference
            output = v5_model.forward(candidate_params, encoder.actor_inputs(own), model_config,
                                      compute_dtype='float32')
            own_action, own_valid = _choose(output, own)
            own_dispatch = encoder.map_actions(own, state, seats, own_action)
            foe = 1 - seats
            foe_public = batch.opponent_public if separate_fold else batch.public
            foe_dispatch, foe_valid = opponent(opponent_params, state, foe_public, foe, foe_legal,
                                               seeds, batch.requests)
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
            candidate = (active_requested & ~forced & ~batch.switch_rejected
                         & (actions >= 4) & shown_ok & ~exec_ok)
            other_fail = jnp.any(raw_requested & ~exec_ok & ~candidate, axis=1)
            pending = jnp.any(batch.switch_rejected | batch.held_valid, axis=1)
            row_rejected = (live & jnp.any(candidate, axis=1)
                            & ~invalid & ~request_refused & ~other_fail & ~pending)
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
                refused=invalid | stepped.step.invalid_actions, done=after.done,
                requests=requests, cap=max_requests)
            status = jnp.where(refused, REFUSED, jnp.where(complete, COMPLETE,
                               jnp.where(capped, CAPPED, batch.status)))
            keep = row_rejected & (status == RUNNING)
            next_switch_rejected = keep[:, None] & candidate
            next_held_valid = keep[:, None] & raw_requested & ~candidate
            next_held_action = jnp.where(next_held_valid, actions, jnp.int32(-1))
            return Batch(after, next_public, next_opponent, requests, status,
                         next_switch_rejected, next_held_valid, next_held_action)

        end = jax.lax.while_loop(lambda batch: jnp.any(batch.status == RUNNING), tick, start)
        return end.status, end.state.winner, end.requests

    return jax.jit(evaluate)
