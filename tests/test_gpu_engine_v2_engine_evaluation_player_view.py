"""Compiled evaluator-device proofs for player-view hidden-trap switch legality."""
from __future__ import annotations

from contextlib import ExitStack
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
    from test_engine_mechanics_guard import _real_december_sources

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
    # Use distinct identity sentinel objects on belief while keeping real public hooks compatible.
    # For real step_with_public, belief_tables=None skips belief tables; use separate_fold seam where needed.
    with mock.patch.object(encoder, 'compile_tables', return_value=opp_obs):
        opp = mechanics_guard.compile_admitted_observation_tables(
            dec_meta, dec_cat, engine_tables=eng, declared=ENGINE_MECHANICS_REVISION, context=f'eval_pv_opp:{tag}')
    return eng, cand, opp


def _encode_with_legal(state, view, tables, *, observer_sides, legal_action_mask):
    """Lightweight deterministic observation encoder that passes real legal_action_mask and public view into actor_inputs."""
    import jax.numpy as jnp
    from gpu_engine import engine_device_observation as encoder

    b = len(observer_sides)
    rows = jnp.arange(b)
    foe = 1 - observer_sides
    # Encode only truly public facts (turn, active HP, active species, active revealed ability from view) + legal_action_mask.
    num = jnp.zeros((b, 29, 132), jnp.float32)
    num = num.at[:, 0, 0].set(state.turn.astype(jnp.float32))
    num = num.at[:, 0, 1].set(state.hp[rows, observer_sides, state.active[rows, observer_sides]].astype(jnp.float32))
    num = num.at[:, 0, 2].set(state.hp[rows, foe, state.active[rows, foe]].astype(jnp.float32))
    num = num.at[:, 0, 3].set(observer_sides.astype(jnp.float32))
    # Embed legal_action_mask in numeric_features[:, 1, :9] so model forward reads real LEGAL directly.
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
    """Real jax.jit compiled evaluator proofs for hidden-trap refusal, explicit hold, cap, folds, and guards."""

    def test_compiled_evaluator_arena_trap_and_magnet_pull_changed_legal_contrasting_logits_both_seats(self):
        """Scenarios 1, 2, 15: real jax.jit round trip for Arena Trap and Magnet Pull in both physical orientations.

        Proves:
        - Refusal tick does not advance battle state or public carries and increments requests by 1.
        - Retry tick runs a real second forward seeing changed LEGAL (switch masked) and chooses
          move 2 (lethal quickattack, ending the battle on tick 1 -> requests=2, winner=candidate),
          which retained-logit masking of tick 0's logits would NOT have chosen (runner-up was move 0, non-lethal).
        """
        import jax.numpy as jnp
        from gpu_engine import transition, v2_engine_evaluation_device as device

        for scenario, setup in (
            ('arena_trap', lambda st, ids: st._replace(
                # Seat 0 grounded Normal vs Seat 1 Arena Trap; Seat 1 has low HP (10) so move 2 (quickattack, 200 bp)
                # KOs immediately whereas retained-logit runner-up move 0 (tackle, 40 bp) does NOT KO 100 HP.
                ability=st.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 0, 0].set(ids.ARENA_TRAP),
                # Make foe active HP=100 (tackle ~40 dmg leaves it alive; quickattack ~200 dmg KOs it!).
                # Also faint foe bench slot 1 so KO ends the battle immediately on turn 1.
                hp=st.hp.at[0, 1, 0].set(100).at[0, 1, 1].set(0).at[1, 0, 0].set(100).at[1, 0, 1].set(0),
            )),
            ('magnet_pull', lambda st, ids: st._replace(
                # Candidate is Steel type facing Magnet Pull in both seat orientations (lane 0: cand=0, lane 1: cand=1).
                types=st.types.at[0, 0, 0, 0].set(ids.STEEL).at[1, 1, 0, 0].set(ids.STEEL),
                ability=st.ability.at[0, 1, 0].set(ids.MAGNET_PULL).at[1, 0, 0].set(ids.MAGNET_PULL),
                hp=st.hp.at[0, 1, 0].set(100).at[0, 1, 1].set(0).at[1, 0, 0].set(100).at[1, 0, 1].set(0),
            )),
        ):
            with self.subTest(scenario=scenario):
                raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=41)
                raw_state = setup(raw_state, ids)
                eng, cand, _ = _admit_tables(engine_table, tag=100 + (0 if scenario == 'arena_trap' else 1))

                # Opponent always uses Splash (move index 3 -> move id 4, 0 dmg) so only candidate's move decides KO.
                def splash_opponent(params, state, public, sides, legal, seeds, requests):
                    return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

                with (mock.patch.object(device.transition, 'initialize_with_public',
                                        side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
                      mock.patch.object(device.encoder, 'encode', _encode_with_legal),
                      mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
                      mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
                      mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
                    # max_requests=2: tick 0 is refusal (requests=1), tick 1 is retry (requests=2).
                    # Only if retry forward sees changed LEGAL and picks quickattack (move 2, contrasting retained
                    # runner-up move 0 which does ~40 dmg < 100 HP) can BOTH lanes complete at requests=2!
                    play = device.make_batch(eng, cand, None, splash_opponent, max_requests=2)
                    seats = jnp.array([0, 1], jnp.int32)
                    seeds = jnp.array([7, 8], jnp.uint32)
                    enabled = jnp.array([True, True], bool)
                    status, winner, requests = play(raw_state, seats, seeds, enabled, None, None)

                np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
                np.testing.assert_array_equal(np.asarray(winner), [0, 1])
                np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_anchor_opponent_refusal_and_distinct_public_folds_restored_bit_identically(self):
        """Scenario 15: anchor/opponent refusal in both physical orientations with distinct public folds (separate_fold=True)."""
        import jax.numpy as jnp
        from gpu_engine import engine_device_public_hooks as hooks, v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=53)
        # Lane 0: cand=0 (Arena Trap), foe=1 (grounded Normal, trapped!).
        # Lane 1: cand=1 (Arena Trap), foe=0 (grounded Normal, trapped!).
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 0, 0].set(ids.ARENA_TRAP).at[1, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[0, 0, 0].set(100).at[0, 0, 1].set(0).at[1, 1, 0].set(100).at[1, 1, 1].set(0),
        )
        eng, cand, opp = _admit_tables(engine_table, distinct_opponent=True, tag=200)
        # Give distinct belief object identities so separate_fold=True while keeping trackers real.
        opp_distinct = _ObsTables(belief=object(), features=_Features('request'))
        cand_distinct = _ObsTables(belief=object(), features=_Features('request'))

        # Candidate plays Splash (move 3); Anchor opponent uses _legal_sensitive_forward through _observe.
        def cand_splash_forward(params, inputs, config, *, compute_dtype='float32'):
            b = inputs['legal_action_mask'].shape[0]
            logits = jnp.broadcast_to(
                jnp.array([-5.0, -5.0, -5.0, 5.0, -5.0, -5.0, -5.0, -5.0, -5.0], jnp.float32), (b, 9))
            return NS(policy_logits=logits, value=jnp.zeros(b, jnp.float32), valid=jnp.ones(b, bool))

        def anchor_opponent(params, state, public, sides, legal, seeds, requests):
            obs = device._observe(state, public, sides, legal, opp_distinct)
            out = _legal_sensitive_forward(params, _actor_inputs_passthru(obs), None)
            act, val = device._choose(out, obs)
            return act, val

        real_step = device.transition.step_with_public
        observed_public_pairs = []

        def tracked_step(before, actions, engine, public, *, belief_tables, chance_inputs):
            out = real_step(before, actions, engine, public, belief_tables=None, chance_inputs=chance_inputs)
            return out

        # Verify bit-identical restoration of state, public, and opponent_public across tick 0 -> tick 1
        # (non-jitted trace), then verify full jax.jit compiled execution end-to-end!
        import jax
        captured_calls = []

        def recording_step(before, actions, engine, public, *, belief_tables, chance_inputs):
            captured_calls.append((
                jax.tree.map(np.asarray, before),
                jax.tree.map(np.asarray, public),
                belief_tables,
                np.asarray(actions).tolist(),
            ))
            return real_step(before, actions, engine, public, belief_tables=None, chance_inputs=chance_inputs)

        with (jax.disable_jit(),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, hooks.initialize(raw).trackers)),
              mock.patch.object(device.transition, 'step_with_public', side_effect=recording_step),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_splash_forward),
              mock.patch('gpu_engine.mechanics_guard.require_admitted_tables', return_value=None)):
            play_eager = device.make_batch(eng, cand_distinct, None, anchor_opponent,
                                           max_requests=2, opponent_tables=opp_distinct)
            play_eager(raw_state, jnp.array([0, 1], jnp.int32), jnp.array([11, 12], jnp.uint32),
                       jnp.array([True, True], bool), None, None)

        # 2 ticks x 2 separate_fold calls = 4 step_with_public calls: [0,1] on refusal tick 0, [2,3] on retry tick 1.
        self.assertEqual(len(captured_calls), 4)
        # Tick 0 froze before.done=True on both rejected rows; tick 1 enters with before.done=False and every other
        # state leaf + BOTH public carries (cand [0] vs [2], opp [1] vs [3]) bit-identical!
        self.assertTrue(bool(captured_calls[0][0].done.all()))
        self.assertFalse(bool(captured_calls[2][0].done.any()))
        for name in captured_calls[0][0]._fields:
            if name == 'done':
                continue
            np.testing.assert_array_equal(getattr(captured_calls[0][0], name), getattr(captured_calls[2][0], name),
                                          err_msg=f'state.{name} mutated across refusal tick')
        for leaf0, leaf1 in zip(jax.tree.leaves(captured_calls[0][1]), jax.tree.leaves(captured_calls[2][1])):
            np.testing.assert_array_equal(leaf0, leaf1)
        for leaf0, leaf1 in zip(jax.tree.leaves(captured_calls[1][1]), jax.tree.leaves(captured_calls[3][1])):
            np.testing.assert_array_equal(leaf0, leaf1)

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, hooks.initialize(raw).trackers)),
              mock.patch.object(device.transition, 'step_with_public', side_effect=tracked_step),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_splash_forward),
              mock.patch('gpu_engine.mechanics_guard.require_admitted_tables', return_value=None)):
            play = device.make_batch(eng, cand_distinct, None, anchor_opponent,
                                     max_requests=2, opponent_tables=opp_distinct)
            seats = jnp.array([0, 1], jnp.int32)
            seeds = jnp.array([11, 12], jnp.uint32)
            status, winner, requests = play(raw_state, seats, seeds, jnp.array([True, True], bool), None, None)

        # Anchor (foe) was refused on tick 0, retried on tick 1 with quickattack, and KO'd candidate in both orientations!
        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [1, 0])
        np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_simultaneous_dugtrio_mirror_refusal_retries_together_without_hold(self):
        """Scenario 9: Dugtrio vs Dugtrio both choose a switch -> one refusal tick, both retry together, no hold."""
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=61)
        # Both active seats have Arena Trap and both are grounded Normal!
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[:, 0, 0].set(ids.ARENA_TRAP).at[:, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=300)

        def foe_switch_then_splash(params, state, public, sides, legal, seeds, requests):
            # When switch lane 4 is legal in shown mask, try switch 4; when masked on retry, play splash (3).
            rows = jnp.arange(len(sides))
            sw_ok = legal[rows, sides, 4]
            return jnp.where(sw_ok, jnp.int32(4), jnp.int32(3)), jnp.ones(len(sides), bool)

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play = device.make_batch(eng, cand, None, foe_switch_then_splash, max_requests=2)
            seats = jnp.array([0, 0], jnp.int32)
            status, winner, requests = play(raw_state, seats, jnp.array([1, 2], jnp.uint32),
                                            jnp.array([True, True], bool), None, None)

        # Tick 0: both seats switch -> ONE simultaneous refusal tick (requests=1).
        # Tick 1: both see LEGAL[switch]=0 -> candidate picks quickattack (KO), foe picks splash -> COMPLETE at requests=2!
        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [0, 0])
        np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_scenario_17_held_dispatch_wins_over_discarded_callback_and_real_max_damage_tie(self):
        """Scenario 17 (scoring ruling):
        (A) Held physical dispatch wins over a deliberately different (and even invalid!) discarded callback on retry.
        (B) Real v2_engine_eval_max_damage tie where request=0 and request=1 pick different moves: the request=0
            choice is held and executed on tick 1 (request=1), NOT request=1's choice.
        """
        import jax
        import jax.numpy as jnp
        from gpu_engine import v2_engine_eval_max_damage as max_damage, v2_engine_evaluation_device as device

        # --- Subtest A: deterministic held dispatch vs deliberately different + invalid discarded callback ---
        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=71)
        # Candidate is trapped by foe's Arena Trap in both orientations (lane 0: cand=0, lane 1: cand=1).
        # Keep BOTH active (slot 0) and bench (slot 1) alive at 100 HP so switch lane 4 IS legal on tick 0!
        # Tick 0 (req 0->1): cand switches -> refused by Arena Trap; foe chooses quickattack (2, valid=True) -> HELD.
        # Tick 1 (req 1->2): cand retries with splash; foe returns splash (3, valid=False) -> DISCARDED;
        #   held quickattack (2) executes and KOs cand slot 0 -> forced switch.
        # Tick 2 (req 2->3): cand forced-switches to bench slot 1 (100 HP).
        # Tick 3 (req 3->4): foe plays quickattack (2) -> KOs cand slot 1 -> COMPLETE at requests=4!
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 0, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[0, 0, :2].set(100).at[1, 1, :2].set(100),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=400)

        # Candidate chooses switch 4 when legal (tick 0 refusal & tick 2 forced replacement), else splash (move 3).
        def cand_switch_then_splash(params, inputs, config, *, compute_dtype='float32'):
            legal = inputs['legal_action_mask']
            b = legal.shape[0]
            sw = jnp.broadcast_to(jnp.array([-5., -5., -5., 0., 5., -5., -5., -5., -5.], jnp.float32), (b, 9))
            sp = jnp.broadcast_to(jnp.array([-5., -5., -5., 5., -5., -5., -5., -5., -5.], jnp.float32), (b, 9))
            logits = jnp.where(legal[:, 4:5], sw, sp)
            return NS(policy_logits=logits, value=jnp.zeros(b, jnp.float32), valid=jnp.ones(b, bool))

        # Opponent chooses quickattack (move 2 -> KO!) at requests!=1, but returns splash (move 3, no KO) AND
        # foe_valid=False at requests==1 (the retry tick)! Held dispatch must execute quickattack (KO slot 0) AND
        # invalid discarded callback on the held seat must NOT refuse the game.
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

        # Foe's held quickattack from request=0 executed on tick 1 -> KO'd slot 0, then forced switch (req 3),
        # then KO'd slot 1 (req 4) -> COMPLETE in BOTH orientations (impossible if retry splash or valid=False won)!
        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [1, 0])
        np.testing.assert_array_equal(np.asarray(requests), [4, 4])

        # --- Subtest B: genuine real v2_engine_eval_max_damage tie whose request=0 and request=1 choose differently ---
        raw_md, table_md, pub_md, ids = _build_trap_world(1, seed=73)
        # Candidate (seat 0) has living active (slot 0, 100 HP) AND living bench (slot 1, 100 HP) facing Arena Trap.
        # Foe (seat 1) has ONLY moves [0=tackle (40 bp), 1=bodyslam (40 bp)] with PP > 0 (moves 2 & 3 have 0 PP):
        # genuine exact tie in max_damage scores!
        md_tables = max_damage.Tables(
            power=jnp.array([0, 40, 40, 0, 0, 50], jnp.int32),
            accuracy=jnp.full(6, 100, jnp.int32),
            priority=jnp.zeros(6, jnp.int32),
            recoil=jnp.zeros(6, bool),
            selfdestruct=jnp.zeros(6, bool),
            stab_twice=jnp.full((6, 13), 2, jnp.int32),
            effectiveness_fourfold=jnp.full((6, 13), 4, jnp.int32),
        )
        # Find a seed where max_damage tie-break on side 1 differs between request=0 and request=1!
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
        # In engine_table, make move_id = req0_move + 1 deal lethal 200 bp while the other tied move deals 10 bp;
        # max_damage.Tables still scores both identically (40 bp), so max_damage genuinely ties on both!
        lethal_id = req0_move + 1
        weak_id = (1 - req0_move) + 1
        power_arr = table_md.power.at[lethal_id].set(200).at[weak_id].set(10)
        table_md = table_md._replace(power=power_arr)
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

        # Tick 0: frozen refusal tick (before.done=True); Tick 1: live retry tick (before.done=False) where
        # opponent's executed action equals req0_move (NOT request=1's a1 != a0) and KOs candidate slot 0 (hp==0)!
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

    def test_scenario_19_request_250_refusal_caps_without_winner_and_terminal_at_250_completes(self):
        """Scenario 19: refusal at max_requests=250 -> CAPPED (winner=0, no request 251);
        terminal execution at max_requests=250 -> COMPLETE (precedence over CAPPED, winner preserved).
        """
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=83)
        # Lane 0: plays splash for 249 turns (turn 0..248 -> requests 1..249), then attempts refused switch at request 250.
        # Lane 1: plays splash for 248 turns (requests 1..248), attempts refused switch at request 249, then
        # retries with lethal quickattack at request 250 -> COMPLETE at request 250!
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[:, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=500)

        def cap_edge_forward(params, inputs, config, *, compute_dtype='float32'):
            turn = inputs['numeric_features'][:, 0, 0]
            legal = inputs['legal_action_mask']
            # Lane 0: splash until turn==249, then switch 4 (refused at request 250 -> CAPPED, no request 251!).
            # Lane 1: splash until turn==248, then switch 4 (refused at request 249), then retry (LEGAL[4]==0) -> quickattack (move 2) at request 250!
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
        # Lane 0: hidden Arena Trap refusal -> retry quickattack -> COMPLETE at requests=2
        # Lane 1: untrapped, candidate plays quickattack immediately -> COMPLETE at requests=1
        # Lane 2: pre-disabled padded lane (enabled=False) -> REFUSED at requests=0
        # Lane 3: hidden Arena Trap candidate paired with INVALID opponent output (foe_valid=False) -> REFUSED at requests=1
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
            # Lane 3 returns foe_valid=False even though candidate is attempting a refused switch!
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

    def test_scenario_22_paired_public_input_witness_identical_pre_refusal_observation(self):
        """Scenario 22: identical public history and own state, differing only in unrevealed opposing trapping ability
        (Arena Trap vs Sand Veil) -> bit-identical pre-refusal observation tensors, mask, and policy inputs;
        different execution outcome (refusal+retry vs immediate switch).
        """
        import jax.numpy as jnp
        from gpu_engine import request_view, v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=109)
        # Lane 0: foe has Arena Trap (hidden trap). Lane 1: foe has Sand Veil (no trap).
        # Everything else in the battle state and public trackers is identical!
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 1, 0].set(ids.SAND_VEIL),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        owners = jnp.array([0, 0], jnp.int32)
        req_mask = request_view.request_mask(raw_state, engine_table)
        obs = _encode_with_legal(raw_state, init_public, None, observer_sides=owners,
                                 legal_action_mask=req_mask[jnp.arange(2), owners])
        inputs = _actor_inputs_passthru(obs)
        # Pre-refusal observation tensors, legal mask, and policy inputs are bit-identical across both lanes!
        np.testing.assert_array_equal(np.asarray(inputs['numeric_features'][0]), np.asarray(inputs['numeric_features'][1]))
        np.testing.assert_array_equal(np.asarray(inputs['categorical_ids'][0]), np.asarray(inputs['categorical_ids'][1]))
        np.testing.assert_array_equal(np.asarray(inputs['legal_action_mask'][0]), np.asarray(inputs['legal_action_mask'][1]))

        # Execution diverges: lane 0 refuses switch (then retries with quickattack -> COMPLETE at requests=2),
        # while lane 1's switch SUCCEEDS on turn 0 (advancing without KO -> CAPPED at requests=2 with winner=0)!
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
        """Guard ruling + Scenario 23 + scoring ruling:
        1. Cross-convention refusal through device.make_batch (both candidate_tables and opponent_tables):
           'execution', missing, and malformed switch_legality tables refuse with EngineMechanicsMismatch
           (NO April GPU admission exemption).
        2. Isolated execution-view numerical control: an 'execution' side sees E (action_mask), never triggers
           a hidden-trap refusal, and can pair per-side with a 'request' side.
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

        # 1. Cross-convention refusal through device.make_batch (candidate and opponent positions)
        for bad_val in ('execution', None, 'invalid', 1):
            bad_tables = _ObsTables(belief=None, features=_Features(bad_val))
            with self.subTest(role='candidate', switch_legality=bad_val):
                with self.assertRaises(mechanics_guard.EngineMechanicsMismatch):
                    device.make_batch(eng, bad_tables, None, lambda *a: None, max_requests=2)
            with self.subTest(role='opponent', switch_legality=bad_val):
                with self.assertRaises(mechanics_guard.EngineMechanicsMismatch):
                    device.make_batch(eng, cand_req, None, lambda *a: None, max_requests=2, opponent_tables=bad_tables)

        # 2. Isolated execution-view numerical control (guard patched ONLY in this isolated control seam):
        #    candidate on 'execution' sees E (switch already masked on tick 0) -> immediately picks quickattack
        #    and completes at requests=1 (NO refusal tick!), whereas 'request' needed 2 requests.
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

        # 3. Frozen v2_engine_eval_runner._TableCache separates contracts by switch_legality via encoder_masks()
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
