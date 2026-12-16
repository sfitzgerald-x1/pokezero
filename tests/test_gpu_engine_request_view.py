"""Unit tests for player-view switch legality, ActorContract binding, Guard admission, and table-cache separation."""
from __future__ import annotations

import subprocess
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest import mock

import numpy as np

from gpu_engine import request_view as rv
from gpu_engine.mechanics_guard import (
    EngineMechanicsMismatch,
    compile_admitted_observation_tables,
    compile_admitted_tables,
    require_admitted_tables,
)
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import mechanics_revision as mr, set_source as ss
from pokezero.live_protocol_actor import ActorContract, CHAMPION_SHOWDOWN_REVISION

DEC_SOURCE = 'sets-24c80eef'
DEC_REV = ENGINE_MECHANICS_REVISION
APRIL_NAMESPACE = '7fa8eb235ed3a44363a40e7765af9505f4a0fadb71ca420c71f17767d61f42b4'
DEC_REQUEST_NAMESPACE = '7b329f90fd15b13396fe840a1f8d7e1d6594b27ed958a4dc8f70c49ca7050b01'


class _Features(NamedTuple):
    switch_legality: object


class _Eng(NamedTuple):
    tag: int


class _Obs(NamedTuple):
    tag: int
    features: object = _Features('request')


def _dec_meta(seed: int = 1001) -> dict:
    meta = {'source_commit_label': DEC_REV, 'pool_seed': seed}
    ss.write_declaration(meta, DEC_SOURCE)
    mr.write_declaration(meta, DEC_REV)
    return meta


class ActorContractSwitchLegalityTests(unittest.TestCase):
    def test_request_view_module_import_is_pure_stdlib_without_jax_or_transition(self):
        proc = subprocess.run(
            [
                sys.executable,
                '-c',
                (
                    "import sys; import gpu_engine.request_view as rv; "
                    "assert 'jax' not in sys.modules, 'jax imported'; "
                    "assert 'gpu_engine.transition' not in sys.modules, 'transition imported'; "
                    "assert rv.check_switch_legality('request') == 'request'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f'stdout={proc.stdout!r}\nstderr={proc.stderr!r}')

    def test_april_champion_namespace_and_masks_are_unchanged(self):
        champ = ActorContract.champion()
        self.assertEqual(champ.switch_legality, 'execution')
        self.assertNotIn('switch_legality', champ.identity())
        self.assertNotIn('switch_legality', champ.encoder_masks())
        self.assertEqual(champ.namespace, APRIL_NAMESPACE)

    def test_declared_set_source_on_april_mechanics_keeps_execution_and_champion_revision_cannot_be_declared(self):
        # Legitimate declared-set-source contract on April mechanics (mechanics_revision=None) keeps 'execution'.
        april_sets = ActorContract.for_set_source(DEC_SOURCE)
        self.assertIsNone(april_sets.mechanics_revision)
        self.assertEqual(april_sets.showdown_revision, CHAMPION_SHOWDOWN_REVISION)
        self.assertEqual(april_sets.switch_legality, 'execution')
        self.assertNotIn('switch_legality', april_sets.identity())
        self.assertNotIn('switch_legality', april_sets.encoder_masks())
        # Declaring CHAMPION_SHOWDOWN_REVISION explicitly is refused by mechanics_revision.check by design.
        with self.assertRaisesRegex(mr.MechanicsRevisionError, "the champion's mechanics revision is never declared"):
            ActorContract.for_set_source(DEC_SOURCE, CHAMPION_SHOWDOWN_REVISION)

    def test_december_contract_binds_request_legality_in_identity_namespace_and_masks(self):
        dec = ActorContract.for_set_source(DEC_SOURCE, DEC_REV)
        self.assertEqual(dec.switch_legality, 'request')
        self.assertEqual(dec.identity()['switch_legality'], 'request')
        self.assertEqual(dec.encoder_masks()['switch_legality'], 'request')
        self.assertEqual(dec.namespace, DEC_REQUEST_NAMESPACE)

    def test_actor_contract_refuses_invalid_or_mismatched_switch_legality(self):
        dec = ActorContract.for_set_source(DEC_SOURCE, DEC_REV)
        champ = ActorContract.champion()
        with self.assertRaisesRegex(ValueError, "declared December mechanics revision requires switch_legality='request'"):
            replace(dec, switch_legality='execution')
        with self.assertRaisesRegex(ValueError, "undeclared contract requires switch_legality='execution'"):
            replace(champ, switch_legality='request')
        for bad in (None, 1, True, 'shadow', ''):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    replace(dec, switch_legality=bad)

    def test_require_execution_view_accepts_execution_and_refuses_request_or_bad(self):
        self.assertEqual(rv.require_execution_view(_Obs(1, _Features('execution')), context='unit'), 'execution')
        with self.assertRaisesRegex(
            EngineMechanicsMismatch,
            r"unit: observation tables declare switch_legality='request'; this execution-mask consumer refuses player-view \('request'\) tables",
        ):
            rv.require_execution_view(_Obs(1, _Features('request')), context='unit')
        for bad in (None, 0, 'unknown'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(
                    EngineMechanicsMismatch,
                    r"unit: observation_tables\.features\.switch_legality must be exact 'execution' or 'request'",
                ):
                    rv.require_execution_view(_Obs(1, _Features(bad)), context='unit')


class RealBattleStateRequestAndShownMaskTests(unittest.TestCase):
    """Real BattleState fixtures exercised through real state.legal_actions and real transition.action_mask."""

    def _real_state_and_table(self):
        import jax.numpy as jnp
        from gpu_engine.state import ROOTED, empty_state

        # Ability IDs: 0=none, 1=shadow_tag, 2=arena_trap, 3=magnet_pull, 4=levitate
        # Types: 0=normal, 1=flying, 2=steel
        combat = NS(
            shadow_tag=jnp.array([False, True, False, False, False], dtype=bool),
            arena_trap=jnp.array([False, False, True, False, False], dtype=bool),
            magnet_pull=jnp.array([False, False, False, True, False], dtype=bool),
            levitate=jnp.array([False, False, False, False, True], dtype=bool),
            flying_type=jnp.int32(1),
            steel_type=jnp.int32(2),
        )
        table = NS(combat=combat)

        # 14 real BattleState rows covering every non-hidden trap/lock and both hidden traps:
        #   0: Mean Look / linked trap source (p0 trapped by p1 active 0)
        #   1: Ingrain (p0 ROOTED volatile)
        #   2: Partial trap Wrap/Bind (p0 partial_trap_counter=3, source=0)
        #   3: Charge lock (p0 charge_move=1)
        #   4: Recharge lock (p0 recharge_counter=1)
        #   5: Fainted opposing active (p1 hp=0 even with Arena Trap)
        #   6: Forced replacement (p0 hp=0, forced_switch=True vs Shadow Tag / Arena Trap)
        #   7: Shadow Tag vs Shadow Tag (both seats visibly trapped)
        #   8: Flying vs Arena Trap (immune to Arena Trap)
        #   9: Levitate vs Arena Trap (immune to Arena Trap)
        #  10: Non-Steel vs Magnet Pull (immune to Magnet Pull)
        #  11: HIDDEN TRAP: Grounded non-Levitate vs Arena Trap (switches legal in request_mask, masked in action_mask)
        #  12: HIDDEN TRAP: Steel vs Magnet Pull (switches legal in request_mask, masked in action_mask)
        #  13: Ordinary untrapped battle
        base = empty_state(14, seed=29)
        hp = np.full((14, 2, 6), 100, dtype=np.int32)
        pp = np.full((14, 2, 6, 4), 10, dtype=np.int32)
        moves = np.full((14, 2, 6, 4), 1, dtype=np.int32)
        done = np.zeros((14,), dtype=bool)
        ability = np.zeros((14, 2, 6), dtype=np.int32)
        types = np.zeros((14, 2, 6, 2), dtype=np.int32)
        volatile = np.zeros((14, 2, 6), dtype=np.uint32)
        trap_source = np.full((14, 2, 6), -1, dtype=np.int32)
        partial_counter = np.zeros((14, 2, 6), dtype=np.int32)
        partial_source = np.full((14, 2, 6), -1, dtype=np.int32)
        charge_move = np.zeros((14, 2, 6), dtype=np.int32)
        recharge_counter = np.zeros((14, 2, 6), dtype=np.int32)
        forced_switch = np.zeros((14, 2), dtype=bool)

        # Row 0: Mean Look / linked trap source
        trap_source[0, 0, 0] = 0
        # Row 1: Ingrain
        volatile[1, 0, 0] = ROOTED
        # Row 2: Partial trap (Wrap/Bind)
        partial_counter[2, 0, 0] = 3
        partial_source[2, 0, 0] = 0
        # Row 3: Charge lock
        charge_move[3, 0, 0] = 1
        # Row 4: Recharge lock
        recharge_counter[4, 0, 0] = 1
        # Row 5: Fainted opposing active (with Arena Trap on fainted foe)
        hp[5, 1, 0] = 0
        ability[5, 1, 0] = 2
        forced_switch[5, 1] = True
        # Row 6: Forced replacement for p0 vs Shadow Tag (p1) and Arena Trap (p0)
        hp[6, 0, 0] = 0
        forced_switch[6, 0] = True
        ability[6, 1, 0] = 1
        ability[6, 0, 0] = 2
        # Row 7: Shadow Tag vs Shadow Tag
        ability[7, 0, 0] = 1
        ability[7, 1, 0] = 1
        # Row 8: Flying vs Arena Trap
        types[8, 0, 0, 0] = 1
        ability[8, 1, 0] = 2
        # Row 9: Levitate vs Arena Trap
        ability[9, 0, 0] = 4
        ability[9, 1, 0] = 2
        # Row 10: Non-Steel vs Magnet Pull
        types[10, 0, 0, 0] = 0
        ability[10, 1, 0] = 3
        # Row 11: Grounded non-Levitate vs Arena Trap (hidden trap on seat 0)
        ability[11, 1, 0] = 2
        # Row 12: Steel vs Magnet Pull (hidden trap on seat 0)
        types[12, 0, 0, 0] = 2
        ability[12, 1, 0] = 3

        st = base._replace(
            hp=jnp.asarray(hp),
            pp=jnp.asarray(pp),
            moves=jnp.asarray(moves),
            done=jnp.asarray(done),
            ability=jnp.asarray(ability),
            types=jnp.asarray(types),
            volatile=jnp.asarray(volatile),
            trap_source=jnp.asarray(trap_source),
            partial_trap_counter=jnp.asarray(partial_counter),
            partial_trap_source=jnp.asarray(partial_source),
            charge_move=jnp.asarray(charge_move),
            recharge_counter=jnp.asarray(recharge_counter),
            forced_switch=jnp.asarray(forced_switch),
        )
        return st, table

    def test_real_battle_state_invariants_across_all_traps_locks_and_shown_mask(self):
        import jax.numpy as jnp
        from gpu_engine import state as state_module, transition

        st, table = self._real_state_and_table()
        req = np.asarray(rv.request_mask(st, table))
        exe = np.asarray(transition.action_mask(st, table))
        base = np.asarray(state_module.legal_actions(st))

        # 1. Global superset invariant: request_mask >= action_mask everywhere
        self.assertFalse(bool((exe & ~req).any()), 'request_mask must be a superset of action_mask everywhere')

        # 2. Wherever request_mask and action_mask differ, ONLY on switch lanes (4..8)
        np.testing.assert_array_equal(req[..., :4], exe[..., :4])

        # 3. Exact equality on every non-hidden-trap scenario (rows 0..10, 13) and on every seat 1
        for row, label in (
            (0, 'mean_look_linked_trap'),
            (1, 'ingrain_rooted'),
            (2, 'partial_trap_wrap'),
            (3, 'charge_lock'),
            (4, 'recharge_lock'),
            (5, 'fainted_opposing_active'),
            (6, 'forced_replacement'),
            (7, 'shadow_tag_vs_shadow_tag'),
            (8, 'flying_vs_arena_trap'),
            (9, 'levitate_vs_arena_trap'),
            (10, 'non_steel_vs_magnet_pull'),
            (13, 'ordinary_untrapped'),
        ):
            with self.subTest(row=row, scenario=label):
                np.testing.assert_array_equal(req[row], exe[row])
        # Seat 1 never faces a living Arena Trap / Magnet Pull in any row -> exact equality across all 14 rows
        np.testing.assert_array_equal(req[:, 1], exe[:, 1])

        # Verify the traps/locks actually masked switches in rows 0..4 and 7 (non-vacuous checks)
        for row in (0, 1, 2, 3, 4, 7):
            self.assertFalse(req[row, 0, 4:].any(), msg=f'row {row} must mask switches')
            self.assertFalse(exe[row, 0, 4:].any(), msg=f'row {row} must mask switches')
        self.assertFalse(req[7, 1, 4:].any())  # Shadow Tag vs Shadow Tag traps seat 1 too
        # Forced switch row 6 permits switches in both masks
        self.assertTrue(req[6, 0, 4:].all())
        self.assertTrue(exe[6, 0, 4:].all())
        # Immune rows 8..10 permit switches in both masks
        for row in (8, 9, 10):
            self.assertTrue(req[row, 0, 4:].all())
            self.assertTrue(exe[row, 0, 4:].all())

        # 4. Hidden traps (rows 11 Arena Trap, 12 Magnet Pull): switches LEGAL in request_mask, MASKED in action_mask
        for row, label in ((11, 'arena_trap_hidden'), (12, 'magnet_pull_hidden')):
            with self.subTest(row=row, scenario=label):
                self.assertTrue(req[row, 0, 4:].all())
                self.assertFalse(exe[row, 0, 4:].any())

        # 5. table.combat is None returns state.legal_actions identically
        np.testing.assert_array_equal(np.asarray(rv.request_mask(st, NS(combat=None))), base)

        # 6. shown_mask selects action_mask per-seat iff switch_rejected is True, else request_mask
        rejected = np.zeros((14, 2), dtype=bool)
        rejected[11, 0] = True
        rejected[12, 1] = True
        shown = np.asarray(rv.shown_mask(st, table, jnp.asarray(rejected)))
        np.testing.assert_array_equal(shown[11, 0], exe[11, 0])  # rejected Arena Trap seat -> execution mask
        np.testing.assert_array_equal(shown[11, 1], req[11, 1])  # unrejected opponent seat -> request mask
        np.testing.assert_array_equal(shown[12, 0], req[12, 0])  # unrejected Magnet Pull seat -> request mask
        np.testing.assert_array_equal(shown[12, 1], exe[12, 1])  # rejected seat 1 -> execution mask


class GuardAdmissionSwitchLegalityTests(unittest.TestCase):
    def _dec_source(self):
        from test_engine_mechanics_guard import _real_december_sources
        return _real_december_sources()[1]

    def test_all_three_admission_points_refuse_missing_malformed_and_execution(self):
        from gpu_engine import engine_device_observation, transition

        compiled_src = self._dec_source()
        meta = _dec_meta(7101)
        good_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))
        with (mock.patch.object(transition, 'tables_from_metadata', return_value=_Eng(7101)),
              mock.patch.object(engine_device_observation, 'compile_tables', return_value=_Obs(7101, _Features('request')))):
            admitted_eng, admitted_obs = compile_admitted_tables(meta, good_cat, declared=DEC_REV, context='setup')
        self.assertEqual(require_admitted_tables(admitted_eng, admitted_obs, context='setup-ok'), DEC_REV)

        bad_cases = (
            ('missing_none', None, rf"is missing switch_legality; December mechanics revision {DEC_REV} requires exact switch_legality='request'"),
            ('malformed_int', 1, rf"has malformed switch_legality=1; December mechanics revision {DEC_REV} requires exact switch_legality='request'"),
            ('malformed_str', 'shadow', rf"has malformed switch_legality='shadow'; December mechanics revision {DEC_REV} requires exact switch_legality='request'"),
            ('execution', 'execution', rf"declares switch_legality='execution'; December mechanics revision {DEC_REV} refuses 'execution' and requires switch_legality='request'"),
        )

        # Admission point 1: compile_admitted_tables (catalog.masks and compiled observation_tables.features)
        for label, bad_val, pattern in bad_cases:
            with self.subTest(point='compile_admitted_tables.catalog', case=label):
                bad_cat = NS(source=compiled_src, masks=NS(switch_legality=bad_val))
                with self.assertRaisesRegex(EngineMechanicsMismatch, r'^pt1-cat: catalog\.masks ' + pattern):
                    compile_admitted_tables(meta, bad_cat, declared=DEC_REV, context='pt1-cat')
            with self.subTest(point='compile_admitted_tables.tables', case=label):
                with (mock.patch.object(transition, 'tables_from_metadata', return_value=_Eng(7102)),
                      mock.patch.object(engine_device_observation, 'compile_tables', return_value=_Obs(7102, _Features(bad_val)))):
                    with self.assertRaisesRegex(EngineMechanicsMismatch, r'^pt1-tbl: observation_tables\.features ' + pattern):
                        compile_admitted_tables(meta, good_cat, declared=DEC_REV, context='pt1-tbl')

        # Admission point 2: compile_admitted_observation_tables (catalog.masks and compiled observation_tables.features)
        for label, bad_val, pattern in bad_cases:
            with self.subTest(point='compile_admitted_observation_tables.catalog', case=label):
                bad_cat = NS(source=compiled_src, masks=NS(switch_legality=bad_val))
                with self.assertRaisesRegex(EngineMechanicsMismatch, r'^pt2-cat: catalog\.masks ' + pattern):
                    compile_admitted_observation_tables(
                        meta, bad_cat, engine_tables=admitted_eng, declared=DEC_REV, context='pt2-cat')
            with self.subTest(point='compile_admitted_observation_tables.tables', case=label):
                with mock.patch.object(engine_device_observation, 'compile_tables', return_value=_Obs(7103, _Features(bad_val))):
                    with self.assertRaisesRegex(EngineMechanicsMismatch, r'^pt2-tbl: observation_tables\.features ' + pattern):
                        compile_admitted_observation_tables(
                            meta, good_cat, engine_tables=admitted_eng, declared=DEC_REV, context='pt2-tbl')

        # Admission point 3: require_admitted_tables (missing/malformed/execution & post-admission substitution)
        for label, bad_val, pattern in bad_cases:
            with self.subTest(point='require_admitted_tables', case=label):
                bad_obs = _Obs(7101, _Features(bad_val))
                with self.assertRaisesRegex(EngineMechanicsMismatch, r'^pt3-req: observation_tables\.features ' + pattern):
                    require_admitted_tables(admitted_eng, bad_obs, context='pt3-req')

        # Completely absent masks / features attributes (missing case)
        with self.assertRaisesRegex(EngineMechanicsMismatch, r'^pt1-absent: catalog\.masks is missing switch_legality'):
            compile_admitted_tables(meta, NS(source=compiled_src), declared=DEC_REV, context='pt1-absent')
        with self.assertRaisesRegex(EngineMechanicsMismatch, r'^pt2-absent: catalog\.masks is missing switch_legality'):
            compile_admitted_observation_tables(
                meta, NS(source=compiled_src), engine_tables=admitted_eng, declared=DEC_REV, context='pt2-absent')
        with self.assertRaisesRegex(EngineMechanicsMismatch, r'^pt3-absent: observation_tables\.features is missing switch_legality'):
            require_admitted_tables(admitted_eng, NS(tag=7101), context='pt3-absent')

    def test_table_cache_separates_switch_legality_conventions_and_shares_matching_ones(self):
        from gpu_engine import v2_engine_eval_runner as runner

        world = NS(identity={'world': 'same-world', 'rev': DEC_REV})
        dec_req = ActorContract.for_set_source(DEC_SOURCE, DEC_REV)
        dec_req_self = replace(dec_req, self_moves=True)
        april_exec = ActorContract.champion()

        built = []

        def fake_compile(w, contract):
            tag = (len(built), contract.switch_legality, contract.self_moves)
            built.append(tag)
            return tag

        cache = runner._TableCache(fake_compile)
        # Shared case: identical world + contract reuses cached tables
        t1 = cache.tables(world, dec_req)
        t1_again = cache.tables(world, dec_req)
        self.assertEqual(t1, t1_again)
        # Distinct convention on the exact same world: NEVER shares cache entry with request contract
        t_exec = cache.tables(world, april_exec)
        self.assertNotEqual(t1, t_exec)
        # Distinct fold/mask on the same world also separates cleanly
        t_self = cache.tables(world, dec_req_self)
        self.assertNotEqual(t1, t_self)
        self.assertNotEqual(t_exec, t_self)
        self.assertEqual(len(built), 3)

    def test_table_gate_treats_switch_legality_as_static_non_array_leaf(self):
        import jax.numpy as jnp
        from gpu_engine import engine_device_features as edf, table_gate

        arr = jnp.zeros(2, dtype=jnp.int32)
        t_exec = edf.Tables(arr, arr, arr, arr, jnp.int32(0), jnp.bool_(True), 'execution')
        t_req = edf.Tables(arr, arr, arr, arr, jnp.int32(0), jnp.bool_(True), 'request')
        prog = table_gate._TablesProgram(lambda x, *, tables: x)
        k_exec, _, dyn_exec, stat_exec, arr_exec = prog._split((arr,), t_exec)
        k_req, _, dyn_req, stat_req, arr_req = prog._split((arr,), t_req)
        self.assertEqual(len(arr_exec), len(arr_req))
        self.assertEqual(dyn_exec, dyn_req)
        self.assertIn('execution', stat_exec)
        self.assertIn('request', stat_req)
        self.assertNotEqual(k_exec, k_req)


if __name__ == '__main__':
    unittest.main()
