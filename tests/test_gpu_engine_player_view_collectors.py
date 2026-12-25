"""Compiled V2 collector and V5 device rollout proofs for player-view switch legality.

Covers player-view switch legality, accepted-action holding, and collector bookkeeping:
  - Real jax.jit round trip and cross-convention refusal through compiled C2 and C5 wrappers.
  - Asymmetric hidden-trap refusal with explicit accepted-action hold (Scenarios 1, 2, 14, 17).
  - Simultaneous double refusal and opponent-action sentinel/masking (Scenario 9).
  - V5 disk spool round-trip serialization of Frames.choice_rejected.
  - Chunk-boundary refusal, neighbor refill, compaction, tail retire, historical non-learner,
    and fresh-block carry refusal (Scenario 18).
  - Held voluntary-switch streak preserving original telemetry value across compaction, plus
    input_refused and other_fail precedence over retry (extended Scenario 20).
  - Cap-edge refusal and exact decision-time GAE hand calculation through both collectors
    (Scenarios 19, 21).
  - April execution-convention control producing execution masks and zero refusals (Scenario 23).
"""
from __future__ import annotations

from dataclasses import dataclass
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import (
    engine_device_features as edf,
    engine_device_observation as e,
    engine_device_public_hooks as h,
    mechanics_guard,
    request_view,
    transition,
    v2_collector as v2,
    v5_device_rollout as d,
    v5_device_spool as spool_mod,
    v5_model,
)
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from gpu_engine.state import empty_state
from pokezero import mechanics_revision, set_source, v5_data, v5_run as runs
from pokezero.v5_loss import V5LossConfig
from pokezero.v5_model import TOKEN_ROLES
from tests.test_gpu_engine_v5_device_rollout import fixture as base_fixture


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _CombatStub:
    shadow_tag: object
    magnet_pull: object
    arena_trap: object


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _EngTables:
    struggle: object
    combat: object = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _ObsTables:
    belief: object = None
    features: object = None


def _real_feature_tables(switch_legality: str):
    arr = j.zeros(2, dtype=j.int32)
    return edf.Tables(arr, arr, arr, arr, j.int32(0), j.bool_(True), switch_legality)


def _admitted_tables(switch_legality: str = 'request'):
    from tests.test_engine_mechanics_guard import _real_december_sources

    # Ability indices: 0=none, 1=shadow_tag, 2=arena_trap, 3=magnet_pull
    combat = _CombatStub(
        shadow_tag=j.asarray([False, True, False, False], bool),
        arena_trap=j.asarray([False, False, True, False], bool),
        magnet_pull=j.asarray([False, False, False, True], bool),
    )
    eng = _EngTables(j.array(2, j.int32), combat)
    obs = _ObsTables(None, _real_feature_tables(switch_legality))
    _, compiled_src = _real_december_sources()
    meta = {'source_commit_label': ENGINE_MECHANICS_REVISION, 'mechanics_revision': ENGINE_MECHANICS_REVISION}
    set_source.write_declaration(meta, 'sets-24c80eef')
    mechanics_revision.write_declaration(meta, ENGINE_MECHANICS_REVISION)
    cat = NS(source=compiled_src, masks=NS(switch_legality=switch_legality))
    with patch.object(transition, 'tables_from_metadata', return_value=eng), \
            patch.object(e, 'compile_tables', return_value=obs):
        return mechanics_guard.compile_admitted_tables(
            meta, cat, declared=ENGINE_MECHANICS_REVISION, context='pv_c2_dec',
        )


def _execution_tables():
    combat = _CombatStub(
        shadow_tag=j.asarray([False, True, False, False], bool),
        arena_trap=j.asarray([False, False, True, False], bool),
        magnet_pull=j.asarray([False, False, False, True], bool),
    )
    return _EngTables(j.array(2, j.int32), combat), _ObsTables(None, _real_feature_tables('execution'))


def _make_state(b: int, *, abilities=((0, 2),), hp0=40, turn_limit=5):
    """Build a BattleState where abilities[row] = (side0_active_ability, side1_active_ability)."""
    shape = (b, 2, 6)
    s = empty_state(b, seed=101)
    hp = np.full(shape, 100, np.int32)
    hp[:, :, 0] = hp0
    level = np.full(shape, 80, np.int32)
    level[:, 0, 0] = turn_limit
    ab = np.zeros(shape, np.int32)
    for row in range(b):
        a0, a1 = abilities[row % len(abilities)]
        ab[row, 0, 0] = a0
        ab[row, 1, 0] = a1
    s = s._replace(
        species=j.broadcast_to(j.array([1, 2], j.int32)[None, :, None], shape),
        level=j.asarray(level),
        gender=j.ones(shape, j.int32),
        hp=j.asarray(hp),
        max_hp=j.full(shape, 100, j.int32),
        moves=j.broadcast_to(j.array([1, 2, 3, 4], j.int32)[None, None, None, :], (b, 2, 6, 4)),
        pp=j.full((b, 2, 6, 4), 10, j.int32),
        ability=j.asarray(ab),
        base_ability=j.asarray(ab),
        done=j.zeros(b, bool),
        forced_switch=j.zeros((b, 2), bool),
    )
    public = h.initialize(s).trackers
    truth = d.ConstructorTruth(
        j.zeros((b, 2, 6, 64), j.float32).at[..., 0].set(1.0),
        j.broadcast_to(j.array([0, 1], j.int32)[None, :, None], shape),
        j.ones(shape, bool),
    )
    return s, public, truth


def _encode(state, view, tables, *, observer_sides, legal_action_mask):
    b = len(observer_sides)
    numeric = j.zeros((b, 29, 132), j.float32)
    numeric = numeric.at[:, 0, 0].set(state.turn.astype(j.float32))
    numeric = numeric.at[:, 0, 1].set(observer_sides.astype(j.float32))
    numeric = numeric.at[:, 0, 2].set(legal_action_mask[:, 4].astype(j.float32))  # carries LEGAL switch bit!
    numeric = numeric.at[:, 0, 3].set(state.level[:, 0, 0].astype(j.float32))
    numeric = numeric.at[:, 0, 4].set(state.hp[:, 0, 0].astype(j.float32))
    cat = j.zeros((b, 29, 41), j.int32)
    return e.Observation(
        numeric, cat, j.broadcast_to(j.array(TOKEN_ROLES, j.int32), (b, 29)),
        j.ones((b, 29), bool), legal_action_mask,
        j.broadcast_to(j.arange(1, 6, dtype=j.int32), (b, 5)),
        j.zeros(b, j.int32), j.zeros(len(e.ERROR_KINDS), j.int32),
        j.broadcast_to(j.arange(4, dtype=j.int32), (b, 4)),
    )


def _exec_mask_from_abilities(state, table):
    """Execution mask: hides switches when foe active has Shadow Tag (1), Arena Trap (2), or Magnet Pull (3)."""
    base = request_view.request_mask(state, table)
    if table.combat is None:
        return base
    rows = j.arange(state.hp.shape[0])[:, None]
    sides = j.arange(2)[None, :]
    hp = state.hp[rows, sides, state.active]
    foe_ab = state.ability[rows, sides, state.active][:, ::-1]
    hidden = (table.combat.arena_trap[foe_ab] | table.combat.magnet_pull[foe_ab]) & (hp > 0) & (hp[:, ::-1] > 0)
    forced = state.forced_switch
    return j.concatenate((base[..., :4], base[..., 4:] & ~(hidden & ~forced)[..., None]), axis=-1)


def _step_mutating_public(state, actions, table, public, *, belief_tables):
    """Step that advances turn & mutates a public tracker field on live rows — AND intentionally mutates
    a tracker field even on done rows to verify explicit wrapper restoration."""
    b = state.done.shape[0]
    active = ~state.done
    exec_m = _exec_mask_from_abilities(state, table)
    in_rng = (actions >= 0) & (actions <= 8)
    ok = in_rng & j.take_along_axis(exec_m, j.clip(actions, 0, 8)[..., None], axis=-1)[..., 0]
    invalid = active & j.any(~ok, axis=1)
    live = active & ~invalid
    turn = state.turn + live.astype(j.int32)
    ended = live & (turn >= state.level[:, 0, 0])
    # Encode executed side-1 action into hp[:, 1, 1] so tests can prove WHICH action actually executed!
    hp = state.hp.at[:, 1, 1].set(j.where(live, actions[:, 1] + 10, state.hp[:, 1, 1]))
    hp = hp.at[:, 0, 1].set(j.where(live, actions[:, 0] + 10, hp[:, 0, 1]))
    after = state._replace(
        turn=turn,
        hp=hp,
        done=state.done | ended,
        winner=j.where(ended, 0, state.winner),
    )
    # Intentionally mutate public.step_count even on frozen rows to verify wrapper restores c.public!
    mutated_public = public._replace(error=public.error + 1)
    return h.PublicStepResult(
        transition.StepResult(after, invalid, j.zeros(b, j.int32)),
        mutated_public,
    )


class PlayerViewCollectorsTests(unittest.TestCase):
    def _bindings_labels_config(self):
        _, _, labels, config, bindings = base_fixture()
        return labels, config, bindings

    def test_real_jit_roundtrip_and_cross_convention_refusal_through_compiled_collectors(self):
        """Compiled jax.jit round trip and cross-convention admission refusals through V2 and V5 collectors."""
        labels, config, bindings = self._bindings_labels_config()
        # Cross-convention refusal: December declaration with switch_legality='execution' must fail admission.
        with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, 'switch_legality'):
            _admitted_tables('execution')

        eng_dec, obs_dec = _admitted_tables('request')
        self.assertIsInstance(obs_dec.features, edf.Tables)
        self.assertEqual(obs_dec.features.switch_legality, 'request')
        # Post-admission swap from 'request' to 'execution' refused by both V5 and V2 factories (unpatched).
        swapped_exec = _ObsTables(None, _real_feature_tables('execution'))
        v5_exec_pat = r"v5_device_rollout\.make_collector.*observation_tables\.features.*switch_legality='execution'.*December"
        with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, v5_exec_pat):
            d.make_collector(eng_dec, swapped_exec, config, labels, bindings, sampling_seed=7, chunk_steps=2, max_requests=4)
        # Tampered/unrecognized switch_legality refused by both collectors.
        bad_obs = _ObsTables(None, NS(switch_legality='bogus'))
        with patch.object(mechanics_guard, 'require_admitted_tables', lambda *a, **kw: None):
            with self.assertRaisesRegex(ValueError, 'switch_legality'):
                d.make_collector(eng_dec, bad_obs, config, labels, bindings, sampling_seed=7, chunk_steps=2, max_requests=4)

        # Real jax.jit round trip through both C2 and C5 with admitted December tables.
        s, pub, truth = _make_state(2, abilities=((0, 2), (0, 0)), turn_limit=2)
        carry = d.initialize((s, pub), np.asarray([101, 102], np.int32), truth=truth)
        self.assertEqual(carry.switch_rejected.shape, (2, 2))
        self.assertEqual(carry.held_valid.shape, (2, 2))
        self.assertEqual(carry.held_engine_action.shape, (2, 2))
        self.assertTrue((np.asarray(carry.held_engine_action) == -1).all())

        def fwd(params, inputs, cfg, *, compute_dtype):
            n = len(inputs['numeric_features'])
            logits = j.zeros((n, 9), j.float32).at[:, 0].set(20.0)
            return v5_model.Output(logits, j.full(n, 0.25, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        bank = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 101, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},
                         {'stream_id': 102, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}}),
        )
        roster = v2.roster_from_blocks([(carry, bank, 7)])
        # Unpatched V2 factory refusal on substituted execution-convention tables.
        v2_exec_pat = r"v2_collector\.RefillCollector.*observation_tables\.features.*switch_legality='execution'.*December"
        with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, v2_exec_pat):
            v2.RefillCollector(eng_dec, swapped_exec, config, labels, roster, lanes=2, min_lanes=2, chunk_steps=3, max_requests=4)
        # After-construction substitution negatives on RefillCollector._tick:
        # (1) before the first kernel / start is built, and (2) before a subsequently built layout (level 1).
        tick_exec_pat = r"v2_collector\.RefillCollector\._tick.*observation_tables\.features.*switch_legality='execution'.*December"
        s_two, p_two, t_two = _make_state(4, abilities=((0, 2), (0, 0), (0, 0), (0, 0)), turn_limit=2)
        c_two = d.initialize((s_two, p_two), np.asarray([111, 112, 113, 114], np.int32), truth=t_two)
        b_two = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=tuple({'stream_id': 111 + i, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}} for i in range(4)),
        )
        roster_two = v2.roster_from_blocks([(c_two, b_two, 11)])
        refill_before_first = v2.RefillCollector(
            eng_dec, obs_dec, config, labels, roster_two, lanes=4, min_lanes=2, shrink_factor=2, chunk_steps=2, max_requests=4,
        )
        self.assertGreater(len(refill_before_first.levels), 1)
        refill_before_first.observation_tables = swapped_exec
        with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, tick_exec_pat):
            refill_before_first.start()
        with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, tick_exec_pat):
            refill_before_first.kernel(0)
        refill_before_next = v2.RefillCollector(
            eng_dec, obs_dec, config, labels, roster_two, lanes=4, min_lanes=2, shrink_factor=2, chunk_steps=2, max_requests=4,
        )
        self.assertIsNotNone(refill_before_next.kernel(0))
        refill_before_next.observation_tables = swapped_exec
        with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, tick_exec_pat):
            refill_before_next.kernel(1)
        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5 = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=7, chunk_steps=3, max_requests=4, actor_bank=bank)
            out5 = d.boundary(c5(carry, ({'actor': j.array(0)},)))
            refill = v2.RefillCollector(eng_dec, obs_dec, config, labels, roster, lanes=2, min_lanes=2, chunk_steps=3, max_requests=4, emit_frames=True)
            out2 = refill.run(({'actor': j.array(0)},))
        self.assertEqual(out5.carry.status.tolist(), [d.COMPLETE, d.COMPLETE])
        self.assertEqual(np.asarray(jax.device_get(out2.book.status)).tolist(), [d.COMPLETE, d.COMPLETE])

    def test_asymmetric_hidden_trap_refusal_explicit_hold_and_spool_roundtrip(self):
        """Scenarios 1, 2, 14, 17 + V5 Spool round trip of Frames.choice_rejected."""
        labels, config, bindings = self._bindings_labels_config()
        eng_dec, obs_dec = _admitted_tables('request')
        # Row 0: foe has Arena Trap (2); Row 1: foe has Magnet Pull (3). Both seat 0 hidden-trapped.
        s, pub, truth = _make_state(2, abilities=((0, 2), (0, 3)), turn_limit=2)
        carry = d.initialize((s, pub), np.asarray([201, 202], np.int32), truth=truth)

        # Policy:
        #   Seat 0: strongly prefers switch lane 4 when LEGAL=1 (turn 0 refusal), then move lane 1 when LEGAL=0 (retry).
        #   Seat 1: on turn 0 (when switch bit is 1 and frame=0), picks move lane 2 with prob ~1, EXCEPT we make
        #           its logits depend on nothing so we instead test explicit hold by using a per-call side effect
        #           via state-independent key? Even stronger: make seat 1 have equal logits on move 2 and switch 5
        #           OR verify with different logits on retry: we pass a policy where seat 1 prefers move 2 at turn 0
        #           and if redrawn on a different key/mask would differ; better yet, verify seat 1's executed action
        #           stored in hp[:, 1, 1] matches tick-0 action even when seat 1's logits are flat over (0, 1, 2, 4, 5)!
        def fwd(params, inputs, cfg, *, compute_dtype):
            x = inputs['numeric_features'][:, 0, 0]
            turn = x[:, 0]
            side = x[:, 1]
            sw_legal = x[:, 2]
            n = len(x)
            # Seat 0: at turn 0 with switch legal, pick switch 4 decisively; when switch illegal, pick move 1.
            s0 = j.where(((turn == 0) & (sw_legal > 0.5))[:, None],
                         j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9)),
                         j.broadcast_to(j.array([-20., 20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9)))
            # Seat 1: uniform across moves 0..3 at turn 0 (stochastic; different frames draw different actions!)
            s1 = j.where((turn == 0)[:, None],
                         j.broadcast_to(j.array([0., 0., 0., 0., -20., -20., -20., -20., -20.]), (n, 9)),
                         j.broadcast_to(j.array([20., -20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9)))
            logits = j.where((side < 0.5)[:, None], s0, s1)
            val = j.where(side < 0.5, j.where(sw_legal > 0.5, 0.3, 0.5), 0.25)
            return v5_model.Output(logits, val, j.zeros((n, 101), j.float32), j.ones(n, bool))

        bank = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 201, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},
                         {'stream_id': 202, 'learner_side': 1, 'opponent': {'archive_sha256': '2' * 64}}),
        )
        roster = v2.roster_from_blocks([(carry, bank, 13)])
        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5_one = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=13, chunk_steps=1, max_requests=6, actor_bank=bank)
            out5_one = d.boundary(c5_one(carry, ({'actor': j.array(0)},)))
            c5 = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=13, chunk_steps=4, max_requests=6, actor_bank=bank)
            out5 = d.boundary(c5(carry, ({'actor': j.array(0)},)))
            refill = v2.RefillCollector(eng_dec, obs_dec, config, labels, roster, lanes=2, min_lanes=2, chunk_steps=4, max_requests=6, emit_frames=True)
            out2 = refill.run(({'actor': j.array(0)},))

        f5 = out5.frames
        f2 = out2.frames[0][0]
        # Explicit request-0 execution-mask precondition: Arena Trap (row 0) & Magnet Pull (row 1) forbid seat 0 switch in E.
        exec0 = np.asarray(_exec_mask_from_abilities(s, eng_dec))
        self.assertEqual(exec0[:, :, 4].tolist(), [[False, True], [False, True]])
        # Tick 0 (refusal tick): both rows refused on seat 0, accepted & held on seat 1.
        for f in (f5, f2):
            # Explicit request-0 shown-mask R and both initial dispatches.
            self.assertEqual(f.legal_action_mask[0, :, :, 4].tolist(), [[True, True], [True, True]])
            self.assertEqual(f.engine_actions[0, :, 0].tolist(), [4, 4])
            self.assertTrue(all(0 <= int(a) <= 3 for a in f.engine_actions[0, :, 1]))
            self.assertEqual(f.choice_rejected[0].tolist(), [[True, False], [True, False]])
            self.assertEqual(f.advanced[0].tolist(), [False, False])
            self.assertEqual(f.request_refused[0].tolist(), [False, False])
            self.assertEqual(f.requested[0].tolist(), [[True, True], [True, True]])
            self.assertEqual(f.semantic_targets[0].tolist(), [[-1, -1], [-1, -1]])
            self.assertEqual(f.semantic_mask[0].tolist(), [[False, False], [False, False]])
            self.assertTrue(bool(f.legal_action_mask[0, 0, 0, 4]))  # switch shown legal on tick 0!
            self.assertEqual(f.turns[0].tolist(), [0, 0])

            # Tick 1 (retry tick): ONLY seat 0 requested, shown E (switch illegal), seat 1 held!
            self.assertEqual(f.choice_rejected[1].tolist(), [[False, False], [False, False]])
            self.assertEqual(f.advanced[1].tolist(), [True, True])
            self.assertEqual(f.requested[1].tolist(), [[True, False], [True, False]])
            self.assertFalse(bool(f.legal_action_mask[1, 0, 0, 4]))  # switch hidden on retry!
            self.assertEqual(f.turns[1].tolist(), [0, 0])  # battle did NOT advance on tick 0!
            # Seat 0's retry row predicts Seat 1's HELD executed action (from tick 0)!
            self.assertEqual(f.semantic_mask[1].tolist(), [[True, False], [True, False]])
            self.assertEqual(f.engine_actions[1, 0, 1], f.engine_actions[0, 0, 1])
            self.assertEqual(f.engine_actions[1, 1, 1], f.engine_actions[0, 1, 1])

            # Tick 2 (turn 1): battle advanced cleanly.
            self.assertEqual(f.turns[2].tolist(), [1, 1])
            self.assertEqual(f.advanced[2].tolist(), [True, True])

        # Public tracker restoration verified: right after refusal tick 0, error is still [0, 0] (restored!),
        # and across all 4 scan ticks error incremented 3 times (ticks 1, 2, 3), NOT on refusal tick 0!
        self.assertEqual(np.asarray(out5_one.carry.public.error).tolist(), [0, 0])
        self.assertEqual(np.asarray(out5.carry.public.error).tolist(), [3, 3])
        # All 3 carry leaves cleared at completion.
        self.assertFalse(np.asarray(out5.carry.switch_rejected).any())
        self.assertFalse(np.asarray(out5.carry.held_valid).any())
        self.assertTrue((np.asarray(out5.carry.held_engine_action) == -1).all())

        # V2 and V5 exact equality on retained frames!
        for name in ('requested', 'trainable', 'policy_valid', 'advanced', 'choice_rejected',
                     'actions', 'engine_actions', 'semantic_targets', 'semantic_mask', 'hidden_mask', 'turns'):
            np.testing.assert_array_equal(getattr(f2, name), getattr(f5, name), err_msg=name)

        # Genuine V5 chunk boundary RIGHT AT rejection (4 separate chunk_steps=1 collector calls) into Spool,
        # plus full V2 vs V5 comparison on compacted retained rows, owner positions, probabilities, and semantic labels.
        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5_step = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=13, chunk_steps=1, max_requests=6, actor_bank=bank)
            cur = carry
            c5_chunks = []
            for _ in range(4):
                chunk_out = d.boundary(c5_step(cur, ({'actor': j.array(0)},)))
                c5_chunks.append(chunk_out)
                cur = chunk_out.carry
        # Verify carry holds pending rejection and accepted action across the actual C5 chunk boundary.
        self.assertEqual(np.asarray(c5_chunks[0].carry.switch_rejected).tolist(), [[True, False], [True, False]])
        self.assertEqual(np.asarray(c5_chunks[0].carry.held_valid).tolist(), [[False, True], [False, True]])
        self.assertEqual(np.asarray(c5_chunks[0].carry.held_engine_action[:, 1]).tolist(), f5.engine_actions[0, :, 1].tolist())
        self.assertFalse(np.asarray(c5_chunks[1].carry.switch_rejected).any())
        self.assertFalse(np.asarray(c5_chunks[1].carry.held_valid).any())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store = runs.Store(root / 'store', NS(manifest=lambda: {'schema': 'test.player_view_spool.v1'}))
            spool = spool_mod.Spool(store, bank, bank_sha256='a' * 64)
            for chunk_out in c5_chunks:
                spool.append(chunk_out)
            self.assertIn('choice_rejected', spool.records[0]['frames'])
            for row in (0, 1):
                g = spool.game(row)
                np.testing.assert_array_equal(g.frames.choice_rejected, f5.choice_rejected[:, row:row + 1])
                self.assertIsNone(g.carry.switch_rejected)
                self.assertIsNone(g.carry.held_valid)
                self.assertIsNone(g.carry.held_engine_action)
            games = (
                runs.Game(201, 'b201', 1, (0, 1)),
                runs.Game(202, 'b202', 2, (2, 3)),
            )
            loss = V5LossConfig()
            for row in (1, 0):
                spool.finalize_game(row, games[row], bindings=bindings, loss_config=loss, discount=0.9999)
            merged = spool.merge(root / 'merged')
            baseline = d.training_batch(
                tuple(c5_chunks), bindings, actor_bank=bank,
                battle_ids=('b201', 'b202'), seeds=(1, 2), loss_config=loss, discount=0.9999,
            )
            expected = v5_data.write_cache(root / 'baseline', baseline)
            self.assertEqual(merged['metadata_sha256'], expected['metadata_sha256'])
            # Compare V2 compacted row store against V5 training_batch on keys, actions, probs, and semantic labels.
            store2 = v2.finalize(out2, loss_config=loss, discount=0.9999)
            np2 = store2.to_numpy()
            keys2 = store2.keys().astype(np.int64)
            ord2 = np.lexsort((keys2[:, 2], keys2[:, 1], keys2[:, 0]))
            keys5 = np.asarray([(a['stream'], a['frame'], a['owner']) for a in baseline.v5_columns['addresses']], dtype=np.int64)
            ord5 = np.lexsort((keys5[:, 2], keys5[:, 1], keys5[:, 0]))
            np.testing.assert_array_equal(keys2[ord2], keys5[ord5])
            np.testing.assert_array_equal(np2['action_indices'][ord2], np.asarray(baseline.action_indices)[ord5])
            np.testing.assert_allclose(np2['action_probabilities'][ord2], np.asarray(baseline.action_probabilities)[ord5], rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(np2['opponent_semantic_action_targets'][ord2], np.asarray(baseline.v5_columns['opponent_semantic_action_targets'])[ord5])
            np.testing.assert_array_equal(np2['opponent_semantic_action_target_mask'][ord2], np.asarray(baseline.v5_columns['opponent_semantic_action_target_mask'])[ord5])

    def test_simultaneous_double_refusal_both_collectors(self):
        """Scenario 9: Dugtrio vs Dugtrio, both pick a switch -> one refusal tick, both retry, opponent_mask False."""
        labels, config, bindings = self._bindings_labels_config()
        eng_dec, obs_dec = _admitted_tables('request')
        s, pub, truth = _make_state(1, abilities=((2, 2),), turn_limit=2)
        carry = d.initialize((s, pub), np.asarray([301], np.int32), truth=truth)

        def fwd(params, inputs, cfg, *, compute_dtype):
            x = inputs['numeric_features'][:, 0, 0]
            turn, sw_legal = x[:, 0], x[:, 2]
            n = len(x)
            logits = j.where(
                ((turn == 0) & (sw_legal > 0.5))[:, None],
                j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9)),
                j.broadcast_to(j.array([20., -20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9)),
            )
            return v5_model.Output(logits, j.full(n, 0.1, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        bank = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 301, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},),
        )
        roster = v2.roster_from_blocks([(carry, bank, 5)])
        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5 = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=5, chunk_steps=4, max_requests=6, actor_bank=bank)
            f5 = d.boundary(c5(carry, ({'actor': j.array(0)},))).frames
            refill = v2.RefillCollector(eng_dec, obs_dec, config, labels, roster, lanes=1, min_lanes=1, chunk_steps=4, max_requests=6, emit_frames=True)
            f2 = refill.run(({'actor': j.array(0)},)).frames[0][0]
        exec_sim = np.asarray(_exec_mask_from_abilities(s, eng_dec))
        self.assertEqual(exec_sim[0, :, 4].tolist(), [False, False])
        for f in (f5, f2):
            self.assertEqual(f.legal_action_mask[0, 0, :, 4].tolist(), [True, True])
            self.assertEqual(f.engine_actions[0, 0].tolist(), [4, 4])
            self.assertEqual(f.choice_rejected[0, 0].tolist(), [True, True])
            self.assertFalse(bool(f.advanced[0, 0]))
            self.assertEqual(f.semantic_targets[0, 0].tolist(), [-1, -1])
            self.assertEqual(f.semantic_mask[0, 0].tolist(), [False, False])
            self.assertEqual(f.requested[1, 0].tolist(), [True, True])
            self.assertEqual(f.choice_rejected[1, 0].tolist(), [False, False])
            self.assertTrue(bool(f.advanced[1, 0]))
            self.assertEqual(f.semantic_mask[1, 0].tolist(), [True, True])

    def test_refill_compaction_chunk_boundary_historical_and_telemetry_pending_value(self):
        """Scenario 18 (C2 refill + compaction + historical seat + fresh-block check) + extended Scenario 20
        (held voluntary switch preserves original +0.42 telemetry value across chunk boundary & compaction
        despite retry forward returning -0.77, plus invalid-input & other_fail precedence)."""
        labels, config, bindings = self._bindings_labels_config()
        eng_dec, obs_dec = _admitted_tables('request')

        # Fresh-block check refuses any non-initial rejection or hold carry leaf.
        s1, p1, t1 = _make_state(1, abilities=((0, 2),), turn_limit=2)
        c_fresh = d.initialize((s1, p1), np.asarray([901], np.int32), truth=t1)
        b_fresh = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 901, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},),
        )
        for bad_kw in (
            dict(switch_rejected=j.ones((1, 2), bool)),
            dict(held_valid=j.ones((1, 2), bool)),
            dict(held_engine_action=j.zeros((1, 2), j.int32)),
        ):
            with self.assertRaisesRegex(ValueError, 'fresh unplayed block carry required'):
                v2.roster_from_blocks([(c_fresh._replace(**bad_kw), b_fresh, 1)])

        # 5 games on 4 lanes -> shrinks to 2 lanes via compactor after queue exhausts!
        # Game 0 (turn_limit=1): finishes on tick 0, refills with Game 4!
        # Game 1 (turn_limit=3, abilities=(0,2)): at turn 1 (tick 1 = LAST tick of chunk 0 with chunk_steps=2!),
        #   Seat 0 (historical non-learner!) picks hidden-trapped switch -> REFUSED!
        #   Seat 1 (learner!) picks legal switch 4 with value +0.42 -> HELD across chunk boundary & compaction!
        #   On retry tick (turn 1 still, after compaction!), Seat 1's discarded forward returns -0.77!
        # Games 2, 3 (turn_limit=1): finish on tick 0 so after chunk 0 only Game 1 + Game 4 remain -> COMPACTION triggers!
        s, pub, truth = _make_state(5, abilities=((0, 0), (0, 2), (0, 0), (0, 0), (0, 0)), turn_limit=1)
        lvl = np.asarray(s.level).copy()
        lvl[1, 0, 0] = 3  # Game 1 lasts 3 turns
        lvl[4, 0, 0] = 3  # Game 4 lasts 3 turns
        s = s._replace(level=j.asarray(lvl))
        carry = d.initialize((s, pub), np.asarray([401, 402, 403, 404, 405], np.int32), truth=truth)
        bank = d.actor_bank_from_assignments(
            bindings, ('2' * 64, '3' * 64), current_archive='2' * 64,
            assignments=tuple(
                {'stream_id': 401 + i, 'learner_side': 1 if i == 1 else 0, 'opponent': {'archive_sha256': '3' * 64}}
                for i in range(5)
            ),
        )
        roster = v2.roster_from_blocks([(carry, bank, 19)])
        # Build a counter-based value change via state: on Game 1 (limit==3), turn==1:
        #   At tick 1 (chunk 0 end), Seat 0 has sw_legal=1 (picks switch 4 -> refused), Seat 1 picks switch 4 (held, value=+0.42).
        #   Wait: on the retry tick, Seat 1 STILL sees turn==1, sw_legal==1! How do we make Seat 1's discarded retry
        #   forward return a DIFFERENT value (-0.77) without changing state? Use a second forward patched by frame
        #   or pass params that change between chunks — even better: run chunk 0 with params_a (value +0.42) and
        #   chunk 1 (after compaction!) with params_b (value -0.77) using RefillCollector's compiled kernels directly!
        def fwd(params, inputs, cfg, *, compute_dtype):
            x = inputs['numeric_features'][:, 0, 0]
            turn, side, sw_legal, limit = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
            n = len(x)
            # Game 1 (limit==3) at turn==1:
            g1_t1 = (limit == 3) & (turn == 1)
            # Seat 0 switches when sw_legal=1, else moves 0.
            s0 = j.where(
                (g1_t1 & (sw_legal > 0.5))[:, None],
                j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9)),
                j.broadcast_to(j.array([20., -20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9)),
            )
            # Seat 1 switches at g1_t1 (starts voluntary switch streak!), moves 0 otherwise.
            s1 = j.where(
                g1_t1[:, None],
                j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9)),
                j.broadcast_to(j.array([20., -20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9)),
            )
            logits = j.where((side < 0.5)[:, None], s0, s1)
            val = j.broadcast_to(params['val'].astype(j.float32), (n,))
            return v5_model.Output(logits, val, j.zeros((n, 101), j.float32), j.ones(n, bool))

        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            refill = v2.RefillCollector(
                eng_dec, obs_dec, config, labels, roster,
                lanes=4, min_lanes=2, shrink_factor=2, chunk_steps=2, max_requests=10,
                emit_frames=True, telemetry=True,
            )
            self.assertGreater(len(refill.levels), 1)
            exec_g1 = np.asarray(_exec_mask_from_abilities(s, eng_dec))
            self.assertEqual(exec_g1[1, :, 4].tolist(), [False, True])
            p_chunk0 = ({'val': j.array(0.42, j.float32)}, {'val': j.array(0.42, j.float32)})
            refill.bind_calc(p_chunk0)
            lanes, book = refill.start()(roster.device)
            rows = v2.allocate_rows(refill.row_capacity())
            # Chunk 0 (2 ticks) with value = +0.42: Game 1 hits refusal on tick 1 (last tick of chunk 0)!
            lanes, book, rows, out, f_c0 = refill.kernel(0)(lanes, book, rows, roster.device, p_chunk0)
            live, cursor, _ = jax.device_get(out)
            # Verify Game 1 refusal-tick shown mask R, both dispatches [4, 4], and pending refusal + held switch!
            g1_lane = int(np.flatnonzero(np.asarray(lanes.game) == 1)[0])
            f_c0_host = jax.device_get(f_c0)
            self.assertEqual(np.asarray(f_c0_host.legal_action_mask[1, g1_lane, :, 4]).tolist(), [True, True])
            self.assertEqual(np.asarray(f_c0_host.engine_actions[1, g1_lane]).tolist(), [4, 4])
            self.assertEqual(np.asarray(f_c0_host.choice_rejected[1, g1_lane]).tolist(), [True, False])
            self.assertEqual(np.asarray(lanes.carry.switch_rejected[g1_lane]).tolist(), [True, False])
            self.assertEqual(np.asarray(lanes.carry.held_valid[g1_lane]).tolist(), [False, True])
            self.assertEqual(int(lanes.carry.held_engine_action[g1_lane, 1]), 4)
            self.assertAlmostEqual(float(lanes.loops.pending_value[g1_lane, 1]), 0.42, places=5)

            # Compact into smaller layout (level 0 -> level 1)!
            self.assertTrue(bool(np.all(np.asarray(cursor) >= roster.counts)))
            lanes = refill.compactor(0)(lanes)
            g1_lane_after = int(np.flatnonzero(np.asarray(lanes.game) == 1)[0])
            self.assertEqual(np.asarray(lanes.carry.switch_rejected[g1_lane_after]).tolist(), [True, False])
            self.assertEqual(np.asarray(lanes.carry.held_valid[g1_lane_after]).tolist(), [False, True])
            self.assertAlmostEqual(float(lanes.loops.pending_value[g1_lane_after, 1]), 0.42, places=5)
            # Chunk 1..end with deliberately different value = -0.77!
            p_chunk1 = ({'val': j.array(-0.77, j.float32)}, {'val': j.array(-0.77, j.float32)})
            for _ in range(4):
                lanes, book, rows, out, _ = refill.kernel(1)(lanes, book, rows, roster.device, p_chunk1)
                if not np.asarray(jax.device_get(out)[0]).any():
                    break
            # Explicit non-empty empty-lane precondition: after tail retirement all level-1 lanes are empty,
            # with both carry leaves AND LoopLanes zeroed.
            lanes_end = jax.device_get(lanes)
            empty_lanes = np.flatnonzero(np.asarray(lanes_end.game) < 0)
            self.assertGreater(len(empty_lanes), 0)
            for el in empty_lanes:
                self.assertEqual(np.asarray(lanes_end.carry.switch_rejected[el]).tolist(), [False, False])
                self.assertEqual(np.asarray(lanes_end.carry.held_valid[el]).tolist(), [False, False])
                self.assertEqual(np.asarray(lanes_end.carry.held_engine_action[el]).tolist(), [-1, -1])
                self.assertEqual(np.asarray(lanes_end.loops.run[el]).tolist(), [0, 0])
                self.assertEqual(np.asarray(lanes_end.loops.voluntary[el]).tolist(), [0, 0])
                self.assertEqual(np.asarray(lanes_end.loops.switches[el]).tolist(), [0, 0])
                self.assertEqual(np.asarray(lanes_end.loops.pending_value[el]).tolist(), [0.0, 0.0])
            book = jax.device_get(book)

        # Game 1 completed cleanly; Seat 1's voluntary switch streak recorded ONCE with ORIGINAL value +0.42 (NOT -0.77)!
        self.assertEqual(int(book.status[1]), d.COMPLETE)
        self.assertEqual(int(book.loops.switches[1, 1]), 1)
        self.assertEqual(int(book.loops.longest[1, 1]), 1)
        self.assertEqual(int(book.loops.voluntary[1, 1]), 3)  # 3 executed turns, NOT 4!
        self.assertAlmostEqual(float(book.loops.longest_value[1, 1]), 0.42, places=5)

        # Precedence negative: Seat 0 picks hidden-trapped switch while Seat 1 outputs NaN -> REFUSED (not retried!).
        s_bad, p_bad, t_bad = _make_state(1, abilities=((0, 2),), turn_limit=3)
        c_bad = d.initialize((s_bad, p_bad), np.asarray([501], np.int32), truth=t_bad)
        b_bad = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 501, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},),
        )

        def fwd_nan(params, inputs, cfg, *, compute_dtype):
            side = inputs['numeric_features'][:, 0, 0, 1]
            n = len(side)
            logits = j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9))
            val = j.where(side < 0.5, 0.1, j.nan)
            return v5_model.Output(logits, val, j.zeros((n, 101), j.float32), j.ones(n, bool))

        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd_nan), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5_bad = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=3, chunk_steps=2, max_requests=4, actor_bank=b_bad)
            out_bad = d.boundary(c5_bad(c_bad, ({'actor': j.array(0)},)))
        self.assertEqual(out_bad.carry.status.tolist(), [d.REFUSED])
        self.assertFalse(bool(out_bad.frames.choice_rejected[0].any()))
        self.assertFalse(bool(out_bad.carry.switch_rejected.any()))

    def test_cap_edge_refusal_and_decision_time_gae_hand_calculation(self):
        """Cap-edge refusal, completion precedence, and decision-time GAE calculation through V2 and V5."""
        labels, config, bindings = self._bindings_labels_config()
        eng_dec, obs_dec = _admitted_tables('request')

        # Scenario 19: refusal on tick 0 with max_requests=1 -> CAPPED, no step, cleared leaves.
        s_cap, p_cap, t_cap = _make_state(1, abilities=((0, 2),), turn_limit=5)
        c_cap = d.initialize((s_cap, p_cap), np.asarray([601], np.int32), truth=t_cap)
        b_cap = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 601, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},),
        )
        r_cap = v2.roster_from_blocks([(c_cap, b_cap, 21)])

        def fwd_sw(params, inputs, cfg, *, compute_dtype):
            side = inputs['numeric_features'][:, 0, 0, 1]
            n = len(side)
            s0 = j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9))
            s1 = j.broadcast_to(j.array([20., -20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9))
            return v5_model.Output(j.where((side < 0.5)[:, None], s0, s1), j.zeros(n, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd_sw), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5 = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=21, chunk_steps=2, max_requests=1, actor_bank=b_cap)
            out5 = d.boundary(c5(c_cap, ({'actor': j.array(0)},)))
            refill = v2.RefillCollector(eng_dec, obs_dec, config, labels, r_cap, lanes=1, min_lanes=1, chunk_steps=2, max_requests=1, emit_frames=True)
            out2 = refill.run(({'actor': j.array(0)},))
            store2 = v2.finalize(out2, loss_config=V5LossConfig(), discount=0.9999, cap_as_tie=True)
            batch5 = d.training_batch((out5,), bindings, actor_bank=b_cap, battle_ids=('b601',), seeds=(1,), loss_config=V5LossConfig(), discount=0.9999)
        exec_cap = np.asarray(_exec_mask_from_abilities(s_cap, eng_dec))
        self.assertEqual(exec_cap[0, :, 4].tolist(), [False, True])
        self.assertEqual(out5.frames.legal_action_mask[0, 0, :, 4].tolist(), [True, True])
        self.assertEqual(out5.frames.engine_actions[0, 0].tolist(), [4, 0])
        self.assertEqual(out5.frames.choice_rejected[0, 0].tolist(), [True, False])
        self.assertEqual(out5.carry.status.tolist(), [d.CAPPED])
        self.assertEqual(int(out5.carry.state.turn[0]), 0)  # no battle step!
        self.assertFalse(bool(out5.carry.switch_rejected.any()))
        self.assertFalse(bool(out5.carry.held_valid.any()))
        self.assertTrue((np.asarray(out5.carry.held_engine_action) == -1).all())
        self.assertEqual(float(store2.to_numpy()['outcome_targets'][0]), 0.0)  # cap_as_tie -> 0
        self.assertFalse(bool(batch5.ppo_advantage_mask[0]))  # V5 excludes capped trajectory

        # Exact decision-time GAE hand calculation (d0=0.2, refused=0.4, retry=0.5, d2=0.6; outcome=+1).
        s_gae, p_gae, t_gae = _make_state(1, abilities=((0, 2),), turn_limit=3)
        c_gae = d.initialize((s_gae, p_gae), np.asarray([701], np.int32), truth=t_gae)
        b_gae = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 701, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},),
        )
        r_gae = v2.roster_from_blocks([(c_gae, b_gae, 29)])

        def fwd_gae(params, inputs, cfg, *, compute_dtype):
            x = inputs['numeric_features'][:, 0, 0]
            turn, side, sw_legal = x[:, 0], x[:, 1], x[:, 2]
            n = len(x)
            # Seat 0: turn 0 move (v=0.2); turn 1 sw_legal=1 switch 4 (v=0.4); turn 1 sw_legal=0 move (v=0.5); turn 2 move (v=0.6)
            pick_sw = (side < 0.5) & (turn == 1) & (sw_legal > 0.5)
            logits = j.where(
                pick_sw[:, None],
                j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9)),
                j.broadcast_to(j.array([20., -20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9)),
            )
            val = j.where(turn == 0, 0.2, j.where(turn == 1, j.where(sw_legal > 0.5, 0.4, 0.5), 0.6))
            return v5_model.Output(logits, val, j.zeros((n, 101), j.float32), j.ones(n, bool))

        loss_dec = V5LossConfig(policy_lambda=0.754, value_lambda=0.95)
        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd_gae), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5 = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=29, chunk_steps=5, max_requests=8, actor_bank=b_gae)
            out5 = d.boundary(c5(c_gae, ({'actor': j.array(0)},)))
            batch5 = d.training_batch((out5,), bindings, actor_bank=b_gae, battle_ids=('b701',), seeds=(1,), loss_config=loss_dec, discount=0.9999)
            refill = v2.RefillCollector(eng_dec, obs_dec, config, labels, r_gae, lanes=1, min_lanes=1, chunk_steps=5, max_requests=8)
            store2 = v2.finalize(refill.run(({'actor': j.array(0)},)), loss_config=loss_dec, discount=0.9999)

        exp_adv = np.array([0.503534, 0.402658, 0.401510, 0.400000], dtype=np.float32)
        exp_vt = np.array([0.927928, 0.955811, 0.979902, 1.000000], dtype=np.float32)
        np.testing.assert_allclose(batch5.ppo_advantages, exp_adv, atol=1e-5)
        np.testing.assert_allclose(batch5.ppo_value_targets, exp_vt, atol=1e-5)
        np2 = store2.to_numpy()
        np.testing.assert_allclose(np2['ppo_advantages'], exp_adv, atol=1e-5)
        np.testing.assert_allclose(np2['ppo_value_targets'], exp_vt, atol=1e-5)

    def test_april_execution_contract_control_both_collectors(self):
        """Scenario 23: April execution contract shows E from tick 0 and produces zero refusals."""
        labels, config, bindings = self._bindings_labels_config()
        eng_apr, obs_apr = _execution_tables()
        self.assertIsInstance(obs_apr.features, edf.Tables)
        self.assertEqual(obs_apr.features.switch_legality, 'execution')
        s, pub, truth = _make_state(1, abilities=((0, 2),), turn_limit=2)
        carry = d.initialize((s, pub), np.asarray([801], np.int32), truth=truth)
        bank = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 801, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},),
        )
        roster = v2.roster_from_blocks([(carry, bank, 31)])

        def fwd(params, inputs, cfg, *, compute_dtype):
            n = len(inputs['numeric_features'])
            # Prefers switch 4 strongly, move 0 second — under execution mask switch 4 is illegal so move 0 is sampled!
            logits = j.broadcast_to(j.array([10., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9))
            return v5_model.Output(logits, j.zeros(n, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        with patch.object(mechanics_guard, 'require_admitted_tables', lambda *a, **kw: None), \
                patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5 = d.make_collector(eng_apr, obs_apr, config, labels, bindings, sampling_seed=31, chunk_steps=3, max_requests=5, actor_bank=bank)
            out5 = d.boundary(c5(carry, ({'actor': j.array(0)},)))
            refill = v2.RefillCollector(eng_apr, obs_apr, config, labels, roster, lanes=1, min_lanes=1, chunk_steps=3, max_requests=5, emit_frames=True)
            out2 = refill.run(({'actor': j.array(0)},))

        exec_apr = np.asarray(_exec_mask_from_abilities(s, eng_apr))
        self.assertEqual(exec_apr[0, :, 4].tolist(), [False, True])
        for f in (out5.frames, out2.frames[0][0]):
            self.assertEqual(f.legal_action_mask[0, 0, :, 4].tolist(), [False, True])  # E shown from tick 0!
            self.assertEqual(f.engine_actions[0, 0].tolist(), [0, 4])
            self.assertFalse(bool(f.choice_rejected.any()))
            self.assertEqual(f.advanced[:2, 0].tolist(), [True, True])
        self.assertEqual(out5.carry.frames.tolist(), [2])  # zero extra ticks!


    def test_mutual_trap_asymmetric_mirrored_counterfactual_and_exact_prob(self):
        """Mutual hidden trap with asymmetric refusal in both seat orientations, counterfactual redraw check, and exact prob."""
        labels, config, bindings = self._bindings_labels_config()
        eng_dec, obs_dec = _admitted_tables('request')
        # Both rows have mutual Arena Trap (2, 2); Row 0 rejects seat 0 / holds seat 1; Row 1 mirrors (rejects seat 1 / holds seat 0).
        s, pub, truth = _make_state(2, abilities=((2, 2), (2, 2)), turn_limit=2)
        exec0 = np.asarray(_exec_mask_from_abilities(s, eng_dec))
        self.assertEqual(exec0[:, :, 4].tolist(), [[False, False], [False, False]])
        carry = d.initialize((s, pub), np.asarray([1701, 1702], np.int32), truth=truth)
        bank = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 1701, 'learner_side': 1, 'opponent': {'archive_sha256': '2' * 64}},
                         {'stream_id': 1702, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}}),
        )
        # Distinguish row 0 vs row 1 via level[:, 0, 0] (set row 0 limit=2, row 1 limit=3).
        lvl = np.asarray(s.level).copy()
        lvl[1, 0, 0] = 3
        carry = carry._replace(state=s._replace(level=j.asarray(lvl)))

        def fwd(params, inputs, cfg, *, compute_dtype):
            x = inputs['numeric_features'][:, 0, 0]
            turn, side, sw_legal, limit = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
            n = len(x)
            is_row0 = limit == 2
            is_reject_seat = j.where(is_row0, side < 0.5, side >= 0.5)
            # Rejected seat: prefers switch 4 when sw_legal=1, move 2 when sw_legal=0.
            rej_logits = j.where(
                ((turn == 0) & (sw_legal > 0.5))[:, None],
                j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9)),
                j.broadcast_to(j.array([-20., -20., 20., -20., -20., -20., -20., -20., -20.]), (n, 9)),
            )
            # Accepted seat:
            #   chunk 0 (counterfactual==0): uniform over moves {0, 1} -> exact probability 0.5!
            #   chunk 1 (counterfactual==1): strongly prefers switch 5 (+20) so a redraw would pick switch 5 instead of held move!
            acc_c0 = j.broadcast_to(j.array([0., 0., -20., -20., -20., -20., -20., -20., -20.]), (n, 9))
            acc_c1 = j.broadcast_to(j.array([-20., -20., -20., -20., -20., 20., -20., -20., -20.]), (n, 9))
            acc_logits = j.where(params['cf'] > 0.5, acc_c1, acc_c0)
            logits = j.where(is_reject_seat[:, None], rej_logits, acc_logits)
            return v5_model.Output(logits, j.full(n, 0.2, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5 = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=17, chunk_steps=1, max_requests=6, actor_bank=bank)
            out0 = d.boundary(c5(carry, ({'cf': j.array(0.0, j.float32)},)))
            out1 = d.boundary(c5(out0.carry, ({'cf': j.array(1.0, j.float32)},)))

        # Tick 0: both seats shown switch legal; Row 0 rejects seat 0 & holds seat 1, Row 1 mirrors!
        self.assertEqual(out0.frames.legal_action_mask[0, :, :, 4].tolist(), [[True, True], [True, True]])
        self.assertEqual(out0.frames.choice_rejected[0].tolist(), [[True, False], [False, True]])
        self.assertEqual(np.asarray(out0.carry.held_valid).tolist(), [[False, True], [True, False]])
        held_r0 = int(out0.frames.engine_actions[0, 0, 1])
        held_r1 = int(out0.frames.engine_actions[0, 1, 0])
        self.assertIn(held_r0, (0, 1))
        self.assertIn(held_r1, (0, 1))
        # Exact original probability = 0.5 for the held learner seat on both orientations!
        self.assertAlmostEqual(float(out0.frames.probabilities[0, 0, 1]), 0.5, places=5)
        self.assertAlmostEqual(float(out0.frames.probabilities[0, 1, 0]), 0.5, places=5)
        # Tick 1 (with counterfactual policy preferring switch 5!): held move STILL executes, never redrawn!
        self.assertEqual(out1.frames.requested[0].tolist(), [[True, False], [False, True]])
        self.assertEqual(out1.frames.advanced[0].tolist(), [True, True])
        self.assertEqual(int(out1.frames.engine_actions[0, 0, 1]), held_r0)
        self.assertEqual(int(out1.frames.engine_actions[0, 1, 0]), held_r1)
        self.assertEqual(int(out1.carry.state.hp[0, 1, 1]), held_r0 + 10)
        self.assertEqual(int(out1.carry.state.hp[1, 0, 1]), held_r1 + 10)

    def test_cap_precedence_other_fail_stream_mismatch_c2_nan_and_switch_streak(self):
        """Exact-cap completion, actual other_fail, V5 stream mismatch, C2 NaN precedence, and switch streak across rejection."""
        labels, config, bindings = self._bindings_labels_config()
        eng_dec, obs_dec = _admitted_tables('request')

        # 1. Terminal execution on the exact cap frame (max_requests=1, turn_limit=1) -> COMPLETE (not CAPPED)!
        s_fin, p_fin, t_fin = _make_state(1, abilities=((0, 0),), turn_limit=1)
        c_fin = d.initialize((s_fin, p_fin), np.asarray([1901], np.int32), truth=t_fin)
        b_fin = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 1901, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},),
        )
        r_fin = v2.roster_from_blocks([(c_fin, b_fin, 3)])

        def fwd_move0(params, inputs, cfg, *, compute_dtype):
            n = len(inputs['numeric_features'])
            logits = j.broadcast_to(j.array([20., -20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9))
            return v5_model.Output(logits, j.zeros(n, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd_move0), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5_fin = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=3, chunk_steps=2, max_requests=1, actor_bank=b_fin)
            out5_fin = d.boundary(c5_fin(c_fin, ({'actor': j.array(0)},)))
            out2_fin = v2.RefillCollector(eng_dec, obs_dec, config, labels, r_fin, lanes=1, min_lanes=1, chunk_steps=2, max_requests=1).run(({'actor': j.array(0)},))
        self.assertEqual(out5_fin.carry.status.tolist(), [d.COMPLETE])
        self.assertEqual(np.asarray(jax.device_get(out2_fin.book.status)).tolist(), [d.COMPLETE])

        # 2. Actual other_fail: valid finite actor outputs, Seat 0 picks hidden-trapped switch 4, Seat 1 picks illegal move 3
        #    (exec_mask forbids move 3 while shown_mask does not) -> other_fail vetoes retry, status == REFUSED!
        def _exec_mask_forbid_s1_m3(state, table):
            m = _exec_mask_from_abilities(state, table)
            return m.at[:, 1, 3].set(False)

        def _encode_expose_s1_m3(state, view, tables, *, observer_sides, legal_action_mask):
            obs = _encode(state, view, tables, observer_sides=observer_sides, legal_action_mask=legal_action_mask)
            is_s1 = (observer_sides == 1)[:, None]
            patched_legal = j.where(is_s1, obs.legal_action_mask.at[:, 3].set(True), obs.legal_action_mask)
            return obs._replace(legal_action_mask=patched_legal)

        def fwd_other_fail(params, inputs, cfg, *, compute_dtype):
            side = inputs['numeric_features'][:, 0, 0, 1]
            n = len(side)
            s0 = j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9))
            s1 = j.broadcast_to(j.array([-20., -20., -20., 20., -20., -20., -20., -20., -20.]), (n, 9))
            return v5_model.Output(j.where((side < 0.5)[:, None], s0, s1), j.zeros(n, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        s_of, p_of, t_of = _make_state(1, abilities=((0, 2),), turn_limit=3)
        c_of = d.initialize((s_of, p_of), np.asarray([1902], np.int32), truth=t_of)
        b_of = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 1902, 'learner_side': 0, 'opponent': {'archive_sha256': '2' * 64}},),
        )
        r_of = v2.roster_from_blocks([(c_of, b_of, 5)])
        with patch.object(e, 'encode', _encode_expose_s1_m3), patch.object(v5_model, 'forward', fwd_other_fail), \
                patch.object(transition, 'action_mask', _exec_mask_forbid_s1_m3), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5_of = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=5, chunk_steps=2, max_requests=4, actor_bank=b_of)
            out5_of = d.boundary(c5_of(c_of, ({'actor': j.array(0)},)))
            out2_of = v2.RefillCollector(eng_dec, obs_dec, config, labels, r_of, lanes=1, min_lanes=1, chunk_steps=2, max_requests=4, emit_frames=True).run(({'actor': j.array(0)},))
        self.assertEqual(out5_of.carry.status.tolist(), [d.REFUSED])
        self.assertFalse(bool(out5_of.frames.choice_rejected.any()))
        self.assertEqual(np.asarray(jax.device_get(out2_of.book.status)).tolist(), [d.REFUSED])
        self.assertFalse(bool(out2_of.frames[0][0].choice_rejected.any()))

        # 3. V5 stream mismatch + hidden-trap switch -> input_refused vetoes retry, status == REFUSED!
        c_wrong_stream = c_of._replace(streams=j.asarray([9999], j.int32))
        def fwd_sw4(params, inputs, cfg, *, compute_dtype):
            n = len(inputs['numeric_features'])
            logits = j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9))
            return v5_model.Output(logits, j.zeros(n, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))
        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd_sw4), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            c5_sm = d.make_collector(eng_dec, obs_dec, config, labels, bindings, sampling_seed=5, chunk_steps=2, max_requests=4, actor_bank=b_of)
            out5_sm = d.boundary(c5_sm(c_wrong_stream, ({'actor': j.array(0)},)))
        self.assertEqual(out5_sm.carry.status.tolist(), [d.REFUSED])
        self.assertFalse(bool(out5_sm.frames.choice_rejected.any()))

        # 4. C2 (V2 RefillCollector) invalid-input (NaN value) precedence over hidden-trap rejection!
        def fwd_nan(params, inputs, cfg, *, compute_dtype):
            side = inputs['numeric_features'][:, 0, 0, 1]
            n = len(side)
            logits = j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9))
            val = j.where(side < 0.5, 0.1, j.nan)
            return v5_model.Output(logits, val, j.zeros((n, 101), j.float32), j.ones(n, bool))
        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd_nan), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            out2_nan = v2.RefillCollector(eng_dec, obs_dec, config, labels, r_of, lanes=1, min_lanes=1, chunk_steps=2, max_requests=4, emit_frames=True).run(({'actor': j.array(0)},))
        self.assertEqual(np.asarray(jax.device_get(out2_nan.book.status)).tolist(), [d.REFUSED])
        self.assertFalse(bool(out2_nan.frames[0][0].choice_rejected.any()))

        # 5. Pre-existing voluntary switch streak preserved across a rejected tick (turn 0 switch -> turn 1 rejected tick + held switch -> longest=2, switches=2, voluntary=2)!
        s_st, p_st, t_st = _make_state(1, abilities=((0, 2),), turn_limit=2)
        c_st = d.initialize((s_st, p_st), np.asarray([1903], np.int32), truth=t_st)
        b_st = d.actor_bank_from_assignments(
            bindings, ('2' * 64,), current_archive='2' * 64,
            assignments=({'stream_id': 1903, 'learner_side': 1, 'opponent': {'archive_sha256': '2' * 64}},),
        )
        r_st = v2.roster_from_blocks([(c_st, b_st, 7)])

        def fwd_streak(params, inputs, cfg, *, compute_dtype):
            x = inputs['numeric_features'][:, 0, 0]
            turn, side, sw_legal = x[:, 0], x[:, 1], x[:, 2]
            n = len(x)
            # Seat 0: turn 0 moves 0 (so turn 0 advances cleanly while Seat 1 switches!), turn 1 picks switch 4 when sw_legal=1 (rejected!), then moves 0 on retry.
            s0 = j.where(
                ((turn == 1) & (sw_legal > 0.5))[:, None],
                j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9)),
                j.broadcast_to(j.array([20., -20., -20., -20., -20., -20., -20., -20., -20.]), (n, 9)),
            )
            # Seat 1: switches on BOTH turn 0 (starts streak=1!) and turn 1 (held across Seat 0's rejection -> streak=2!).
            s1 = j.broadcast_to(j.array([-20., -20., -20., -20., 20., -20., -20., -20., -20.]), (n, 9))
            return v5_model.Output(j.where((side < 0.5)[:, None], s0, s1), j.full(n, 0.3, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        with patch.object(e, 'encode', _encode), patch.object(v5_model, 'forward', fwd_streak), \
                patch.object(transition, 'action_mask', _exec_mask_from_abilities), \
                patch.object(transition, 'step_with_public', _step_mutating_public):
            out2_st = v2.RefillCollector(eng_dec, obs_dec, config, labels, r_st, lanes=1, min_lanes=1, chunk_steps=4, max_requests=6, emit_frames=True, telemetry=True).run(({'actor': j.array(0)},))
        book_st = jax.device_get(out2_st.book)
        f_st = out2_st.frames[0][0]
        self.assertEqual(f_st.choice_rejected[:3, 0].tolist(), [[False, False], [True, False], [False, False]])
        self.assertEqual(int(book_st.status[0]), d.COMPLETE)
        self.assertEqual(int(book_st.loops.switches[0, 1]), 2)
        self.assertEqual(int(book_st.loops.longest[0, 1]), 2)
        self.assertEqual(int(book_st.loops.voluntary[0, 1]), 2)


if __name__ == '__main__':
    unittest.main()
