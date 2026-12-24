"""Compiled evaluator-device proofs for player-view hidden-trap switch legality (light synthetic/control suite)."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as NS
from typing import NamedTuple
import unittest
from unittest import mock

import numpy as np


class _Features(NamedTuple):
    switch_legality: object


class _ObsTables(NamedTuple):
    belief: object
    features: object = _Features('request')


def _build_trap_world(batch_size: int = 2, *, seed: int = 19):
    """Build real MoveTable + CombatTable + EntryTable + BattleState fixtures with hidden traps."""
    import jax.numpy as jnp
    from gpu_engine import combat, entry, engine_device_public_hooks as hooks, transition
    from gpu_engine.state import empty_state

    abilities = [
        '_none', 'shadowtag', 'arenatrap', 'magnetpull', 'levitate',
        'sandveil', 'sturdy', 'naturalcure', 'trace', 'pressure', 'intimidate',
    ]
    types = [
        '_none', 'normal', 'flying', 'steel', 'fire', 'ice', 'ground',
        'fighting', 'poison', 'rock', 'bug', 'ghost', 'water', 'grass',
        'electric', 'psychic', 'dragon', 'dark',
    ]
    moves = ['_none', 'tackle', 'bodyslam', 'quickattack', 'splash', 'struggle']
    meta = {
        'vocabulary': {
            'abilities': abilities,
            'types': types,
            'items': ['_none'],
            'moves': moves,
        },
    }
    # Move 1 (tackle) and Move 2 (bodyslam): identical power/type/accuracy (genuine max_damage tie).
    # Move 3 (quickattack): high power + priority +1 (one-hit KO when HP is low).
    # Move 4 (splash): 0 power (non-damaging stall move for cap-boundary tests).
    table = transition.MoveTable(
        power=jnp.array([0, 40, 40, 200, 0, 50], jnp.int32),
        type=jnp.array([0, 1, 1, 1, 1, 0], jnp.int32),
        physical=jnp.array([False, True, True, True, False, True], bool),
        accuracy=jnp.array([100, 100, 100, 100, 100, 100], jnp.int32),
        always_hit=jnp.ones(6, bool),
        priority=jnp.array([0, 0, 0, 1, 0, 0], jnp.int32),
        type_num=jnp.ones((18, 18), jnp.int32),
        type_den=jnp.ones((18, 18), jnp.int32),
        struggle=jnp.array(5, jnp.int32),
        entry=entry.from_metadata(meta),
        combat=combat.from_metadata(meta),
    )

    state = empty_state(batch_size, seed=seed)
    shape = (batch_size, 2, 6)
    stats = jnp.full_like(state.stats, 80)
    # Four distinct moves on every pokemon: [1=tackle, 2=bodyslam, 3=quickattack, 4=splash]
    move_ids = jnp.broadcast_to(jnp.array([1, 2, 3, 4], jnp.int32), (batch_size, 2, 6, 4))
    # Two healthy pokemon per side (active 0 + bench 1); bench slots 2..5 fainted so switch lane 4 -> slot 1.
    hp = jnp.zeros(shape, jnp.int32).at[:, :, :2].set(300)
    max_hp = jnp.full(shape, 300, jnp.int32)
    pp = jnp.full((batch_size, 2, 6, 4), 255, jnp.int32)
    species = jnp.broadcast_to(jnp.arange(1, 13, dtype=jnp.int32).reshape(1, 2, 6), shape)
    mon_types = jnp.zeros((batch_size, 2, 6, 2), jnp.int32).at[..., 0].set(1)  # Normal by default
    state = state._replace(
        species=species,
        stats=stats,
        level=jnp.full(shape, 100, jnp.int32),
        gender=jnp.ones(shape, jnp.int32),
        hp=hp,
        max_hp=max_hp,
        moves=move_ids,
        pp=pp,
        types=mon_types,
        done=jnp.zeros(batch_size, bool),
    )
    ids = NS(
        NONE=0, SHADOW_TAG=1, ARENA_TRAP=2, MAGNET_PULL=3, LEVITATE=4, SAND_VEIL=5, STURDY=6,
        NORMAL=1, FLYING=2, STEEL=3,
        TACKLE=1, BODYSLAM=2, QUICKATTACK=3, SPLASH=4, STRUGGLE=5,
    )
    return state, table, hooks.initialize(state).trackers, ids


def _admit_tables(engine_table, *, distinct_opponent: bool = False, tag: int = 1):
    from gpu_engine import engine_device_observation as encoder, mechanics_guard, transition
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, set_source
    from tests.test_engine_mechanics_guard import _real_december_sources

    dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION, 'fixture_tag': tag}
    set_source.write_declaration(dec_meta, 'sets-24c80eef')
    mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
    _, compiled_src = _real_december_sources()
    dec_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))
    cand_obs = _ObsTables(belief=None, features=_Features('request'))
    opp_obs = _ObsTables(belief=None, features=_Features('request'))
    with (mock.patch.object(transition, 'tables_from_metadata', return_value=engine_table),
          mock.patch.object(encoder, 'compile_tables', return_value=cand_obs)):
        eng, cand = mechanics_guard.compile_admitted_tables(
            dec_meta, dec_cat, declared=ENGINE_MECHANICS_REVISION, context=f'eval_pv:{tag}')
    if not distinct_opponent:
        return eng, cand, None
    with mock.patch.object(encoder, 'compile_tables', return_value=opp_obs):
        opp = mechanics_guard.compile_admitted_observation_tables(
            dec_meta, dec_cat, engine_tables=eng, declared=ENGINE_MECHANICS_REVISION, context=f'eval_pv_opp:{tag}')
    return eng, cand, opp


def _encode_with_legal(state, view, tables, *, observer_sides, legal_action_mask, known_disabled=None):
    """Lightweight deterministic observation encoder for fast synthetic wrapper-control tests."""
    import jax.numpy as jnp
    from gpu_engine import engine_device_observation as encoder

    b = len(observer_sides)
    rows = jnp.arange(b)
    foe = 1 - observer_sides
    num = jnp.zeros((b, 29, 132), jnp.float32)
    num = num.at[:, 0, 0].set(state.turn.astype(jnp.float32))
    num = num.at[:, 0, 1].set(state.hp[rows, observer_sides, state.active[rows, observer_sides]].astype(jnp.float32))
    num = num.at[:, 0, 2].set(state.hp[rows, foe, state.active[rows, foe]].astype(jnp.float32))
    num = num.at[:, 0, 3].set(observer_sides.astype(jnp.float32))
    num = num.at[:, 1, :9].set(legal_action_mask.astype(jnp.float32))
    cat = jnp.zeros((b, 29, 41), jnp.int32)
    cat = cat.at[:, 0, 0].set(state.species[rows, observer_sides, state.active[rows, observer_sides]])
    cat = cat.at[:, 0, 1].set(state.species[rows, foe, state.active[rows, foe]])
    return encoder.Observation(
        num, cat, jnp.zeros((b, 29), jnp.int32), jnp.ones((b, 29), bool),
        legal_action_mask,
        jnp.broadcast_to(jnp.array([1, 2, 3, 4, 5], jnp.int32), (b, 5)),
        jnp.zeros(b, jnp.int32),
        jnp.zeros(len(encoder.ERROR_KINDS), jnp.int32),
        jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (b, 4)),
    )


def _actor_inputs_passthru(observation):
    return {
        'numeric_features': observation.numeric_features,
        'categorical_ids': observation.categorical_ids,
        'legal_action_mask': observation.legal_action_mask,
    }


def _map_actions_identity(observation, state, owners, actions):
    return actions


def _legal_sensitive_forward(params, inputs, config, *, compute_dtype='float32'):
    """Deterministic greedy policy whose argmax over moves CHANGES when LEGAL[switch] changes.

    - When switch lane 4 is legal in LEGAL: logits = [move0=2.0, move1=1.0, move2=-1.0, move3=0.0, switch4=5.0, ...].
      A retained-logit mask of switch4 would fall back to move 0 (tackle, logit 2.0).
    - When switch lane 4 is masked in LEGAL (retry tick): forward sees changed LEGAL and outputs
      logits = [move0=1.0, move1=1.0, move2=6.0, move3=0.0, switch4=-5.0, ...] -> selects move 2 (quickattack, KO!).
    """
    import jax.numpy as jnp

    legal = inputs['legal_action_mask']
    switch_legal = legal[:, 4]
    b = legal.shape[0]
    when_switch_legal = jnp.broadcast_to(
        jnp.array([2.0, 1.0, -1.0, 0.0, 5.0, -5.0, -5.0, -5.0, -5.0], jnp.float32), (b, 9))
    when_switch_masked = jnp.broadcast_to(
        jnp.array([1.0, 1.0, 6.0, 0.0, -5.0, -5.0, -5.0, -5.0, -5.0], jnp.float32), (b, 9))
    logits = jnp.where(switch_legal[:, None], when_switch_legal, when_switch_masked)
    return NS(policy_logits=logits, value=jnp.zeros(b, jnp.float32), valid=jnp.ones(b, bool))


class CompiledEvaluatorPlayerViewTests(unittest.TestCase):
    """Real jax.jit compiled evaluator proofs for hidden-trap refusal, explicit hold, cap, and convention controls.

    Genuine December observation-table witnesses live in the heavy module
    `tests/test_gpu_engine_v2_engine_evaluation_player_view_real.py`.
    """

    def test_compiled_evaluator_arena_trap_and_magnet_pull_changed_legal_contrasting_logits_both_seats(self):
        """Scenarios 1, 2, 15: real jax.jit round trip for Arena Trap and Magnet Pull in both physical orientations.

        Proves:
        - Refusal tick does not advance battle state or public carries and increments requests by 1.
        - Retry tick runs a real second forward seeing changed LEGAL (switch masked) and chooses
          move 2 (lethal quickattack, ending the battle on tick 1 -> requests=2, winner=candidate),
          which retained-logit masking of tick 0's logits would NOT have chosen (runner-up was move 0, non-lethal).
        """
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        for scenario, setup in (
            ('arena_trap', lambda st, ids: st._replace(
                ability=st.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 0, 0].set(ids.ARENA_TRAP),
                hp=st.hp.at[0, 1, 0].set(100).at[0, 1, 1].set(0).at[1, 0, 0].set(100).at[1, 0, 1].set(0),
            )),
            ('magnet_pull', lambda st, ids: st._replace(
                types=st.types.at[0, 0, 0, 0].set(ids.STEEL).at[1, 1, 0, 0].set(ids.STEEL),
                ability=st.ability.at[0, 1, 0].set(ids.MAGNET_PULL).at[1, 0, 0].set(ids.MAGNET_PULL),
                hp=st.hp.at[0, 1, 0].set(100).at[0, 1, 1].set(0).at[1, 0, 0].set(100).at[1, 0, 1].set(0),
            )),
        ):
            with self.subTest(scenario=scenario):
                raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=41)
                raw_state = setup(raw_state, ids)
                eng, cand, _ = _admit_tables(engine_table, tag=100 + (0 if scenario == 'arena_trap' else 1))

                def splash_opponent(params, state, public, sides, legal, seeds, requests):
                    return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

                with (mock.patch.object(device.transition, 'initialize_with_public',
                                        side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
                      mock.patch.object(device.encoder, 'encode', _encode_with_legal),
                      mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
                      mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
                      mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
                    play = device.make_batch(eng, cand, None, splash_opponent, max_requests=2)
                    seats = jnp.array([0, 1], jnp.int32)
                    seeds = jnp.array([7, 8], jnp.uint32)
                    enabled = jnp.array([True, True], bool)
                    status, winner, requests = play(raw_state, seats, seeds, enabled, None, None)

                np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
                np.testing.assert_array_equal(np.asarray(winner), [0, 1])
                np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_simultaneous_dugtrio_mirror_refusal_retries_together_without_hold(self):
        """Scenario 9: Dugtrio vs Dugtrio with living benches on BOTH sides and BOTH candidate orientations.

        Explicitly proves:
        - At request 0, shown mask S[..., 4] == True AND execution mask E[..., 4] == False for BOTH physical seats.
        - Both initial physical dispatches are switch lane 4 ([[4, 4], [4, 4]]); tick 0 freezes state & public carry.
        - Neither seat is held; BOTH retry on tick 1 seeing LEGAL[4] == False and execute their new non-switch moves.
        - Clean two-request capped trace (winner=-1, requests=2) in both orientations, eagerly traced and compiled!
        """
        import jax
        import jax.numpy as jnp
        from gpu_engine import request_view, transition, v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=61)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[:, 0, 0].set(ids.ARENA_TRAP).at[:, 1, 0].set(ids.ARENA_TRAP),
        )
        init_shown = np.asarray(request_view.shown_mask(raw_state, engine_table, jnp.zeros((2, 2), bool)))
        init_exec = np.asarray(transition.action_mask(raw_state, engine_table))
        for lane in (0, 1):
            for seat in (0, 1):
                self.assertTrue(bool(init_shown[lane, seat, 4]), f'lane {lane} seat {seat} S[...,4] must be True')
                self.assertFalse(bool(init_exec[lane, seat, 4]), f'lane {lane} seat {seat} E[...,4] must be False')

        eng, cand, _ = _admit_tables(engine_table, tag=300)

        def foe_switch_then_bodyslam(params, state, public, sides, legal, seeds, requests):
            rows = jnp.arange(len(sides))
            sw_ok = legal[rows, sides, 4]
            return jnp.where(sw_ok, jnp.int32(4), jnp.int32(1)), jnp.ones(len(sides), bool)

        real_step = device.transition.step_with_public
        calls = []

        def recording_step(before, actions, engine, public, *, belief_tables, chance_inputs):
            out = real_step(before, actions, engine, public, belief_tables=belief_tables, chance_inputs=chance_inputs)
            calls.append((
                jax.tree.map(np.asarray, before),
                np.asarray(actions).tolist(),
                jax.tree.map(np.asarray, public),
                jax.tree.map(np.asarray, out.step.state),
            ))
            return out

        seats = jnp.array([0, 1], jnp.int32)
        with (jax.disable_jit(),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.transition, 'step_with_public', side_effect=recording_step),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play_eager = device.make_batch(eng, cand, None, foe_switch_then_bodyslam, max_requests=2)
            play_eager(raw_state, seats, jnp.array([1, 2], jnp.uint32), jnp.array([True, True], bool), None, None)

        self.assertEqual(len(calls), 2)
        self.assertTrue(bool(calls[0][0].done.all()))
        self.assertEqual(calls[0][1], [[4, 4], [4, 4]])
        self.assertFalse(bool(calls[1][0].done.any()))
        self.assertEqual(calls[1][1], [[2, 1], [1, 2]])
        for name in calls[0][0]._fields:
            if name != 'done':
                np.testing.assert_array_equal(getattr(calls[0][0], name), getattr(calls[1][0], name))
        for l0, l1 in zip(jax.tree.leaves(calls[0][2]), jax.tree.leaves(calls[1][2])):
            np.testing.assert_array_equal(l0, l1)
        np.testing.assert_array_equal(calls[1][3].turn, [1, 1])
        np.testing.assert_array_equal(calls[1][3].active, [[0, 0], [0, 0]])
        self.assertTrue(bool((calls[1][3].hp[:, :, 0] < 300).all()))

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play = device.make_batch(eng, cand, None, foe_switch_then_bodyslam, max_requests=2)
            status, winner, requests = play(raw_state, seats, jnp.array([1, 2], jnp.uint32),
                                            jnp.array([True, True], bool), None, None)

        np.testing.assert_array_equal(np.asarray(status), [device.CAPPED, device.CAPPED])
        np.testing.assert_array_equal(np.asarray(winner), [-1, -1])
        np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_scenario_17_held_dispatch_wins_over_discarded_callback_and_real_max_damage_tie(self):
        """Scenario 17 (held-dispatch semantics):
        (A) Held physical dispatch wins over a deliberately different (and invalid!) discarded callback on retry.
        (B) Real v2_engine_eval_max_damage tie where request=0 and request=1 pick different moves: the request=0
            choice is held and executed on tick 1 (request=1), NOT request=1's choice.
        (C) Mutual-trap asymmetric variant: BOTH sides have Arena Trap and living benches; candidate attempts switch 4
            on tick 0 while foe plays an accepted move; on tick 1 foe's discarded callback attempts the OTHER switch 4
            (which is legal in foe's LEGAL mask), yet held move executes with zero second refusal in both orientations.
        """
        import jax
        import jax.numpy as jnp
        from gpu_engine import v2_engine_eval_max_damage as max_damage, v2_engine_evaluation_device as device

        # --- Subtest A: deterministic held dispatch vs deliberately different + invalid discarded callback ---
        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=71)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 0, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[0, 0, :2].set(100).at[1, 1, :2].set(100),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=400)

        def cand_switch_then_splash(params, inputs, config, *, compute_dtype='float32'):
            legal = inputs['legal_action_mask']
            b = legal.shape[0]
            sw = jnp.broadcast_to(jnp.array([-5., -5., -5., 0., 5., -5., -5., -5., -5.], jnp.float32), (b, 9))
            sp = jnp.broadcast_to(jnp.array([-5., -5., -5., 5., -5., -5., -5., -5., -5.], jnp.float32), (b, 9))
            logits = jnp.where(legal[:, 4:5], sw, sp)
            return NS(policy_logits=logits, value=jnp.zeros(b, jnp.float32), valid=jnp.ones(b, bool))

        def changing_opponent(params, state, public, sides, legal, seeds, requests):
            is_retry = requests == 1
            act = jnp.where(is_retry, jnp.int32(3), jnp.int32(2))
            valid = jnp.where(is_retry, False, True)
            return act, valid

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play = device.make_batch(eng, cand, None, changing_opponent, max_requests=4)
            seats = jnp.array([0, 1], jnp.int32)
            status, winner, requests = play(raw_state, seats, jnp.array([3, 4], jnp.uint32),
                                            jnp.array([True, True], bool), None, None)

        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [1, 0])
        np.testing.assert_array_equal(np.asarray(requests), [4, 4])

        # --- Subtest B: genuine real v2_engine_eval_max_damage tie whose request=0 and request=1 choose differently ---
        raw_md, table_md, pub_md, ids = _build_trap_world(1, seed=73)
        md_tables = max_damage.Tables(
            power=jnp.array([0, 40, 40, 0, 0, 50], jnp.int32),
            accuracy=jnp.full(6, 100, jnp.int32),
            priority=jnp.zeros(6, jnp.int32),
            recoil=jnp.zeros(6, bool),
            selfdestruct=jnp.zeros(6, bool),
            stab_twice=jnp.full((6, 13), 2, jnp.int32),
            effectiveness_fourfold=jnp.full((6, 13), 4, jnp.int32),
        )
        chosen_seed = None
        req0_move = None
        for cand_seed in range(1, 200):
            k0 = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(cand_seed), 1), 0)
            k1 = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(cand_seed), 1), 1)
            mask2 = jnp.array([0., 0., -jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf])
            a0 = int(jax.random.categorical(k0, mask2))
            a1 = int(jax.random.categorical(k1, mask2))
            if a0 != a1:
                chosen_seed, req0_move = cand_seed, a0
                break
        self.assertIsNotNone(chosen_seed)
        lethal_id = req0_move + 1
        weak_id = (1 - req0_move) + 1
        table_md = table_md._replace(power=table_md.power.at[lethal_id].set(200).at[weak_id].set(10))
        raw_md = raw_md._replace(
            ability=raw_md.ability.at[0, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_md.hp.at[0, 0, :2].set(100),
            pp=raw_md.pp.at[0, 1, 0, 2:].set(0),
        )
        eng_md, cand_md, _ = _admit_tables(table_md, tag=401)
        md_opponent = max_damage.opponent(md_tables, eng_md.struggle)

        real_step = device.transition.step_with_public
        md_calls = []

        def record_md_step(before, actions, engine, public, *, belief_tables, chance_inputs):
            out = real_step(before, actions, engine, public, belief_tables=belief_tables, chance_inputs=chance_inputs)
            md_calls.append((
                bool(np.asarray(before.done)[0]),
                np.asarray(actions[0]).tolist(),
                int(np.asarray(out.step.state.hp)[0, 0, 0]),
            ))
            return out

        with (jax.disable_jit(),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, pub_md)),
              mock.patch.object(device.transition, 'step_with_public', side_effect=record_md_step),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play_md_eager = device.make_batch(eng_md, cand_md, None, md_opponent, max_requests=2)
            play_md_eager(
                raw_md, jnp.array([0], jnp.int32), jnp.array([chosen_seed], jnp.uint32),
                jnp.array([True], bool), None, None,
            )

        self.assertEqual(len(md_calls), 2)
        self.assertTrue(md_calls[0][0])
        self.assertFalse(md_calls[1][0])
        self.assertEqual(md_calls[1][1][1], req0_move)
        self.assertEqual(md_calls[1][2], 0)

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, pub_md)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play_md = device.make_batch(eng_md, cand_md, None, md_opponent, max_requests=2)
            status, winner, requests = play_md(
                raw_md, jnp.array([0], jnp.int32), jnp.array([chosen_seed], jnp.uint32),
                jnp.array([True], bool), None, None,
            )

        np.testing.assert_array_equal(np.asarray(status), [device.CAPPED])
        np.testing.assert_array_equal(np.asarray(winner), [-1])
        np.testing.assert_array_equal(np.asarray(requests), [2])

        # --- Subtest C: mutual-trap asymmetric variant (both Arena Trap, both benches alive; discarded retry tries switch 4) ---
        raw_mut, table_mut, pub_mut, ids = _build_trap_world(2, seed=79)
        raw_mut = raw_mut._replace(
            ability=raw_mut.ability.at[:, 0, 0].set(ids.ARENA_TRAP).at[:, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_mut.hp.at[0, 0, :2].set(100).at[1, 1, :2].set(100),
        )
        eng_mut, cand_mut, _ = _admit_tables(table_mut, tag=402)

        def tempting_switch_opponent(params, state, public, sides, legal, seeds, requests):
            is_retry = requests == 1
            return jnp.where(is_retry, jnp.int32(4), jnp.int32(2)), jnp.ones(len(sides), bool)

        mut_calls = []

        def record_mut_step(before, actions, engine, public, *, belief_tables, chance_inputs):
            out = real_step(before, actions, engine, public, belief_tables=belief_tables, chance_inputs=chance_inputs)
            mut_calls.append((np.asarray(before.done).tolist(), np.asarray(actions).tolist()))
            return out

        seats = jnp.array([0, 1], jnp.int32)
        with (jax.disable_jit(),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, pub_mut)),
              mock.patch.object(device.transition, 'step_with_public', side_effect=record_mut_step),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play_mut_eager = device.make_batch(eng_mut, cand_mut, None, tempting_switch_opponent, max_requests=2)
            play_mut_eager(raw_mut, seats, jnp.array([5, 6], jnp.uint32), jnp.array([True, True], bool), None, None)

        self.assertEqual(mut_calls, [([True, True], [[4, 2], [2, 4]]), ([False, False], [[3, 2], [2, 3]])])

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, pub_mut)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play_mut = device.make_batch(eng_mut, cand_mut, None, tempting_switch_opponent, max_requests=4)
            status, winner, requests = play_mut(raw_mut, seats, jnp.array([5, 6], jnp.uint32),
                                                jnp.array([True, True], bool), None, None)

        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [1, 0])
        np.testing.assert_array_equal(np.asarray(requests), [4, 4])

    def test_scenario_19_request_250_refusal_caps_without_winner_and_terminal_at_250_completes(self):
        """Scenario 19: refusal at max_requests=250 -> CAPPED (winner=-1, no request 251);
        terminal execution at max_requests=250 -> COMPLETE (precedence over CAPPED, winner preserved).
        """
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=83)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[:, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=500)

        def cap_edge_forward(params, inputs, config, *, compute_dtype='float32'):
            turn = inputs['numeric_features'][:, 0, 0]
            legal = inputs['legal_action_mask']
            splash = jnp.array([-5., -5., -5., 5., -5., -5., -5., -5., -5.], jnp.float32)
            sw = jnp.array([-5., -5., -5., 0., 5., -5., -5., -5., -5.], jnp.float32)
            ko = jnp.array([-5., -5., 5., 0., -5., -5., -5., -5., -5.], jnp.float32)
            row0 = jnp.where(turn[0] < 249, splash, jnp.where(legal[0, 4], sw, ko))
            row1 = jnp.where(turn[1] < 248, splash, jnp.where(legal[1, 4], sw, ko))
            logits = jnp.stack([row0, row1], axis=0)
            return NS(policy_logits=logits, value=jnp.zeros(2, jnp.float32), valid=jnp.ones(2, bool))

        def splash_opp(params, state, public, sides, legal, seeds, requests):
            return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cap_edge_forward)):
            play = device.make_batch(eng, cand, None, splash_opp, max_requests=250)
            status, winner, requests = play(
                raw_state, jnp.array([0, 0], jnp.int32), jnp.array([1, 2], jnp.uint32),
                jnp.array([True, True], bool), None, None,
            )

        np.testing.assert_array_equal(np.asarray(status), [device.CAPPED, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [-1, 0])
        np.testing.assert_array_equal(np.asarray(requests), [250, 250])

    def test_mixed_live_finished_padded_lanes_and_invalid_input_fails_closed(self):
        """Scenario 15: mixed live refusal, instant terminal completion, padded disabled lane, and invalid-input negative."""
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(4, seed=97)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[3, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=600)

        def mixed_forward(params, inputs, config, *, compute_dtype='float32'):
            legal = inputs['legal_action_mask']
            sw = jnp.array([-5., -5., -5., 0., 5., -5., -5., -5., -5.], jnp.float32)
            ko = jnp.array([-5., -5., 5., 0., -5., -5., -5., -5., -5.], jnp.float32)
            r0 = jnp.where(legal[0, 4], sw, ko)
            r1 = ko
            r2 = ko
            r3 = jnp.where(legal[3, 4], sw, ko)
            return NS(policy_logits=jnp.stack([r0, r1, r2, r3], axis=0),
                      value=jnp.zeros(4, jnp.float32), valid=jnp.ones(4, bool))

        def mixed_opp(params, state, public, sides, legal, seeds, requests):
            valid = jnp.array([True, True, True, False], bool)
            return jnp.full(4, 3, jnp.int32), valid

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', mixed_forward)):
            play = device.make_batch(eng, cand, None, mixed_opp, max_requests=4)
            status, winner, requests = play(
                raw_state, jnp.zeros(4, jnp.int32), jnp.arange(4, dtype=jnp.uint32),
                jnp.array([True, True, False, True], bool), None, None,
            )

        np.testing.assert_array_equal(
            np.asarray(status),
            [device.COMPLETE, device.COMPLETE, device.REFUSED, device.REFUSED],
        )
        np.testing.assert_array_equal(np.asarray(winner), [0, 0, -1, -1])
        np.testing.assert_array_equal(np.asarray(requests), [2, 1, 0, 1])

    def test_other_fail_candidate_paired_with_execution_illegal_valid_callback_is_refused(self):
        """Exercise other_fail independently of actor invalidity (foe_valid=True):
        A genuine hidden-Arena-Trap switch candidate on seat 0 paired with a requested, non-candidate,
        execution-illegal dispatch on seat 1 while the callback reports valid (both switch-to-fainted-slot
        and out-of-range dispatch) MUST fail closed with REFUSED at request 1 (no retry, no cap).
        """
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        for label, bad_dispatch in (('fainted_bench_slot_5', 5), ('out_of_range_9', 9)):
            with self.subTest(bad_dispatch=label):
                raw_state, engine_table, init_public, ids = _build_trap_world(1, seed=103)
                raw_state = raw_state._replace(
                    ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP),
                )
                eng, cand, _ = _admit_tables(engine_table, tag=650 + (0 if bad_dispatch == 5 else 1))

                def valid_bad_dispatch_opp(params, state, public, sides, legal, seeds, requests):
                    return jnp.full(len(sides), bad_dispatch, jnp.int32), jnp.ones(len(sides), bool)

                with (mock.patch.object(device.transition, 'initialize_with_public',
                                        side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
                      mock.patch.object(device.encoder, 'encode', _encode_with_legal),
                      mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
                      mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
                      mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
                    play = device.make_batch(eng, cand, None, valid_bad_dispatch_opp, max_requests=4)
                    status, winner, requests = play(
                        raw_state, jnp.array([0], jnp.int32), jnp.array([1], jnp.uint32),
                        jnp.array([True], bool), None, None,
                    )

                np.testing.assert_array_equal(np.asarray(status), [device.REFUSED])
                np.testing.assert_array_equal(np.asarray(winner), [-1])
                np.testing.assert_array_equal(np.asarray(requests), [1])

    def test_scenario_22_paired_public_input_witness_identical_pre_refusal_observation(self):
        """Lightweight wrapper control for Scenario 22 (supplemental to the real-encoder witness in the heavy module)."""
        import jax.numpy as jnp
        from gpu_engine import request_view, v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=109)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 1, 0].set(ids.SAND_VEIL),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        owners = jnp.array([0, 0], jnp.int32)
        req_mask = request_view.request_mask(raw_state, engine_table)
        obs = _encode_with_legal(raw_state, init_public, None, observer_sides=owners,
                                 legal_action_mask=req_mask[jnp.arange(2), owners])
        inputs = _actor_inputs_passthru(obs)
        np.testing.assert_array_equal(np.asarray(inputs['numeric_features'][0]), np.asarray(inputs['numeric_features'][1]))
        np.testing.assert_array_equal(np.asarray(inputs['categorical_ids'][0]), np.asarray(inputs['categorical_ids'][1]))
        np.testing.assert_array_equal(np.asarray(inputs['legal_action_mask'][0]), np.asarray(inputs['legal_action_mask'][1]))

        eng, cand, _ = _admit_tables(engine_table, tag=700)

        def splash_opp(params, state, public, sides, legal, seeds, requests):
            return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play = device.make_batch(eng, cand, None, splash_opp, max_requests=2)
            status, winner, requests = play(raw_state, owners, jnp.array([1, 1], jnp.uint32),
                                            jnp.array([True, True], bool), None, None)

        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.CAPPED])
        np.testing.assert_array_equal(np.asarray(winner), [0, -1])
        np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_cross_convention_refusal_isolated_execution_control_and_frozen_runner_table_cache(self):
        """Admission, Scenario 23, and runner cache controls:
        1. Anchored cross-convention refusal through device.make_batch (both candidate_tables and opponent_tables):
           asserts BOTH candidate-vs-opponent context AND convention-specific cause (ordinary unregistered-pair
           refusal cannot satisfy these regexes; mixed conventions are refused by admission).
        2. Isolated execution-view numerical control (explicitly patched seam; NOT operational April admission):
           an 'execution' side sees E (action_mask), never triggers a hidden-trap refusal, and pairs per-side.
        3. Frozen v2_engine_eval_runner._TableCache separates 'request' vs 'execution' contracts via encoder_masks().
        """
        import jax.numpy as jnp
        from gpu_engine import mechanics_guard, v2_engine_eval_runner as runner, v2_engine_evaluation_device as device
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero.live_protocol_actor import ActorContract

        raw_state, engine_table, init_public, ids = _build_trap_world(1, seed=113)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[0, 1, 0].set(100).at[0, 1, 1].set(0),
        )
        eng, cand_req, _ = _admit_tables(engine_table, tag=800)

        cases = (
            ('execution', rf"observation_tables\.features declares switch_legality='execution'; December mechanics revision {ENGINE_MECHANICS_REVISION}"),
            (None, rf"observation_tables\.features is missing switch_legality; December mechanics revision {ENGINE_MECHANICS_REVISION}"),
            ('invalid', rf"observation_tables\.features has malformed switch_legality='invalid'; December mechanics revision {ENGINE_MECHANICS_REVISION}"),
            (1, rf"observation_tables\.features has malformed switch_legality=1; December mechanics revision {ENGINE_MECHANICS_REVISION}"),
        )
        for bad_val, cause_pat in cases:
            bad_tables = _ObsTables(belief=None, features=_Features(bad_val))
            with self.subTest(role='candidate', switch_legality=bad_val):
                with self.assertRaisesRegex(
                    mechanics_guard.EngineMechanicsMismatch,
                    r'^v2_engine_evaluation_device\.make_batch: ' + cause_pat,
                ):
                    device.make_batch(eng, bad_tables, None, lambda *a: None, max_requests=2)
            with self.subTest(role='opponent', switch_legality=bad_val):
                with self.assertRaisesRegex(
                    mechanics_guard.EngineMechanicsMismatch,
                    r'^v2_engine_evaluation_device\.make_batch opponent: ' + cause_pat,
                ):
                    device.make_batch(eng, cand_req, None, lambda *a: None, max_requests=2, opponent_tables=bad_tables)

        cand_exec = _ObsTables(belief=None, features=_Features('execution'))

        def splash_opp(params, state, public, sides, legal, seeds, requests):
            return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

        with (mock.patch('gpu_engine.mechanics_guard.require_admitted_tables', return_value=None),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play_exec = device.make_batch(eng, cand_exec, None, splash_opp, max_requests=2, opponent_tables=cand_req)
            status, winner, requests = play_exec(
                raw_state, jnp.array([0], jnp.int32), jnp.array([5], jnp.uint32),
                jnp.array([True], bool), None, None,
            )
        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [0])
        np.testing.assert_array_equal(np.asarray(requests), [1])

        world = NS(identity={'world': 'december'})
        dec_contract = ActorContract.for_set_source('sets-24c80eef', ENGINE_MECHANICS_REVISION)
        exec_contract = ActorContract.for_set_source('sets-24c80eef')
        self.assertEqual(dec_contract.encoder_masks().get('switch_legality'), 'request')
        self.assertNotIn('switch_legality', exec_contract.encoder_masks())
        compile_mock = mock.Mock(side_effect=lambda w, c: object())
        cache = runner._TableCache(compile_mock)
        entry_dec = cache.tables(world, dec_contract)
        entry_dec_same = cache.tables(world, replace(dec_contract, checkpoint_sha256='a' * 64))
        entry_exec = cache.tables(world, exec_contract)
        self.assertIs(entry_dec, entry_dec_same)
        self.assertIsNot(entry_dec, entry_exec)
        self.assertEqual(compile_mock.call_count, 2)


if __name__ == '__main__':
    unittest.main()
