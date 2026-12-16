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

    def test_table_gate_pytree_aux_data_and_real_jax_jit_device_transfer(self):
        import jax
        import jax.numpy as jnp
        from gpu_engine import engine_device_features as edf, mechanics_guard as mg, table_gate

        arr = jnp.zeros(2, dtype=jnp.int32)
        t_exec = edf.Tables(arr, arr, arr, arr, jnp.int32(0), jnp.bool_(True), 'execution')
        t_req = edf.Tables(arr, arr, arr, arr, jnp.int32(0), jnp.bool_(True), 'request')

        # 1. Exact 6 numerical leaves with historical GetAttrKey paths (switch_legality lives in aux_data, NOT a leaf)
        exec_paths = [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_leaves_with_path(t_exec)]
        req_paths = [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_leaves_with_path(t_req)]
        expected_paths = [
            '.volatile_categories',
            '.last_move_categories',
            '.switch_categories',
            '.traced_abilities',
            '.stats_role',
            '.stats_enabled',
        ]
        self.assertEqual(exec_paths, expected_paths)
        self.assertEqual(req_paths, expected_paths)
        self.assertNotEqual(jax.tree_util.tree_structure(t_exec), jax.tree_util.tree_structure(t_req))

        # 2. _TablesProgram._split separates execution vs request via treedef with identical 6 traced arrays
        prog = table_gate._TablesProgram(lambda x, *, tables: x)
        k_exec, _, dyn_exec, _, arr_exec = prog._split((arr,), t_exec)
        k_req, _, dyn_req, _, arr_req = prog._split((arr,), t_req)
        self.assertEqual(len(arr_exec), 6)
        self.assertEqual(len(arr_req), 6)
        self.assertEqual(dyn_exec, dyn_req)
        self.assertNotEqual(k_exec, k_req)

        # 3. _table_content_digest still hashes switch_legality (different digests for execution vs request)
        self.assertNotEqual(
            mg._table_content_digest(t_exec, context='exec'),
            mg._table_content_digest(t_req, context='req'),
        )

        # 4. _replace preserves dataclass behavior, validates switch_legality, and equals-array/opposite-convention refuses admission
        t_rep = t_exec._replace(switch_legality='request')
        self.assertEqual(t_rep.switch_legality, 'request')
        for name in edf._TABLES_CHILDREN:
            np.testing.assert_array_equal(np.asarray(getattr(t_rep, name)), np.asarray(getattr(t_req, name)))
        with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
            t_exec._replace(switch_legality='invalid')

        # Equal-array / opposite-convention substitution refusal through mechanics_guard
        from gpu_engine import engine_device_observation, transition
        compiled_src = self._dec_source()
        meta = _dec_meta(7199)
        good_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))
        obs_req = _Obs(7199, t_req)
        obs_exec_same_arrays = _Obs(7199, t_exec)
        with (mock.patch.object(transition, 'tables_from_metadata', return_value=_Eng(7199)),
              mock.patch.object(engine_device_observation, 'compile_tables', return_value=obs_req)):
            eng_adm, obs_adm = compile_admitted_tables(meta, good_cat, declared=DEC_REV, context='eq-arr')
        self.assertEqual(require_admitted_tables(eng_adm, obs_adm, context='eq-arr-ok'), DEC_REV)
        with self.assertRaisesRegex(EngineMechanicsMismatch, r"refuses 'execution'"):
            require_admitted_tables(eng_adm, obs_exec_same_arrays, context='eq-arr-sub')

        # 5. Real jax.jit compilation and jax.device_put/device_get round-trip on both execution and request tables
        for tbl, want_sl in ((t_exec, 'execution'), (t_req, 'request')):
            with self.subTest(switch_legality=want_sl):
                on_dev = jax.device_put(tbl)
                self.assertEqual(on_dev.switch_legality, want_sl)
                back = jax.device_get(on_dev)
                self.assertEqual(back.switch_legality, want_sl)
                jitted = jax.jit(lambda t: (t.volatile_categories + 1, t))
                out_arr, out_tbl = jitted(on_dev)
                self.assertEqual(int(out_arr[0]), 1)
                self.assertEqual(out_tbl.switch_legality, want_sl)


class LegacyAprilExecutionContractCompatibilityTests(unittest.TestCase):
    """Compatibility proof across ObservationFeatureMasks, dataset serialization, live_protocol_actor boundaries,
    and table_gate_fixture contract identity for both April and December contracts."""

    def test_observation_feature_masks_hash_equality_unpacking_and_negatives(self):
        from pokezero.observation import ObservationFeatureMasks

        default_m = ObservationFeatureMasks()
        exec_m = ObservationFeatureMasks(switch_legality='execution')
        req_m = ObservationFeatureMasks(switch_legality='request')
        self.assertEqual(default_m.switch_legality, 'execution')
        self.assertEqual(default_m, exec_m)
        self.assertEqual(hash(default_m), hash(exec_m))
        self.assertNotEqual(default_m, req_m)
        # All 7 encoder_masks -> ObservationFeatureMasks(**masks) unpacking paths work for April, April+sets, and December
        for contract, want_sl in (
            (ActorContract.champion(), 'execution'),
            (ActorContract.for_set_source(DEC_SOURCE), 'execution'),
            (ActorContract.for_set_source(DEC_SOURCE, DEC_REV), 'request'),
        ):
            with self.subTest(set_source=contract.set_source, mechanics=contract.mechanics_revision):
                masks = contract.encoder_masks()
                masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
                unpacked = ObservationFeatureMasks(**masks)
                self.assertEqual(unpacked.switch_legality, want_sl)
        for bad in (None, 1, True, 'shadow', ''):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    ObservationFeatureMasks(switch_legality=bad)

    def test_dataset_feature_masks_payload_canonical_omission_on_dataclass_and_mapping(self):
        from pokezero.dataset import _feature_masks_payload
        from pokezero.observation import ObservationFeatureMasks

        # Dataclass path: omits 'execution', retains 'request'
        p_exec = _feature_masks_payload(ObservationFeatureMasks())
        self.assertNotIn('switch_legality', p_exec)
        p_req = _feature_masks_payload(ObservationFeatureMasks(switch_legality='request'))
        self.assertEqual(p_req['switch_legality'], 'request')
        # Mapping path: omits 'execution', retains 'request', refuses malformed values
        m_exec = _feature_masks_payload({'stats_block': True, 'switch_legality': 'execution'})
        self.assertNotIn('switch_legality', m_exec)
        m_req = _feature_masks_payload({'stats_block': True, 'switch_legality': 'request'})
        self.assertEqual(m_req['switch_legality'], 'request')
        for bad in (None, 0, True, 'invalid'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    _feature_masks_payload({'stats_block': True, 'switch_legality': bad})

    def test_table_gate_fixture_contract_identity_pins_april_profiles_and_validates_switch_legality(self):
        from gpu_engine import table_gate_fixture as tgf

        APRIL_PIN = 'b30f9c53ed2c3f68e82f24d9e46b7f8fcc3da0a21d99fd0966107e887441d244'
        self.assertEqual(len(tgf.PROFILE_NAMES), 2)
        for profile in tgf.PROFILE_NAMES:
            with self.subTest(profile=profile):
                self.assertEqual(tgf.REGRESSION_PROFILES[profile].contract_identity_sha256, APRIL_PIN)
        champ_law = replace(ActorContract.champion(), self_moves=True, set_posterior_law=3)
        self.assertEqual(tgf.contract_identity_sha256(champ_law), APRIL_PIN)

        # Convention-only mutation rejection at independent aux_data validator (leaves untouched, aux_data flipped)
        import jax.numpy as jnp
        from gpu_engine import engine_device_features as edf
        arr = jnp.zeros(2, dtype=jnp.int32)
        t_exec = edf.Tables(arr, arr, arr, arr, jnp.int32(0), jnp.bool_(True), 'execution')
        t_mut = edf.Tables(arr, arr, arr, arr, jnp.int32(0), jnp.bool_(True), 'request')
        fake_cat_april = NS(masks=NS(switch_legality='execution'))
        self.assertEqual(
            tgf._check_observation_switch_legality(
                NS(features=t_exec), contract=champ_law, catalog=fake_cat_april, context='april-ok'
            ),
            'execution',
        )
        with self.assertRaisesRegex(
            tgf.RegressionFixtureError,
            r"april-mut: observation_tables\.features\.switch_legality='request' \(str\) disagrees with expected exact str 'execution'",
        ):
            tgf._check_observation_switch_legality(
                NS(features=t_mut), contract=champ_law, catalog=fake_cat_april, context='april-mut'
            )

        dec_law = replace(ActorContract.for_set_source(DEC_SOURCE, DEC_REV), set_posterior_law=3)
        dec_digest = tgf.contract_identity_sha256(dec_law)
        self.assertEqual(len(dec_digest), 64)
        self.assertNotEqual(dec_digest, APRIL_PIN)

        # Malformed or inconsistent encoder_masks entries are refused
        with mock.patch.object(ActorContract, 'encoder_masks', return_value=dict(champ_law.encoder_masks(), switch_legality='request')):
            with self.assertRaisesRegex(tgf.RegressionFixtureError, 'April contract must omit switch_legality'):
                tgf.contract_identity_sha256(champ_law)
        with mock.patch.object(ActorContract, 'encoder_masks', return_value=dict(dec_law.encoder_masks(), switch_legality='execution')):
            with self.assertRaisesRegex(tgf.RegressionFixtureError, "December contract must emit switch_legality='request'"):
                tgf.contract_identity_sha256(dec_law)
        with mock.patch.object(ActorContract, 'encoder_masks', return_value=dict(dec_law.encoder_masks(), switch_legality='bogus')):
            with self.assertRaisesRegex(tgf.RegressionFixtureError, "malformed encoder_masks entry 'switch_legality'"):
                tgf.contract_identity_sha256(dec_law)

    def test_live_protocol_actor_python_and_jax_boundaries_refuse_cross_convention_pairing_and_drift(self):
        from pokezero import live_protocol_actor as lpa
        from pokezero.observation import ObservationFeatureMasks
        from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC

        champ = ActorContract.champion()
        dec = ActorContract.for_set_source(DEC_SOURCE, DEC_REV)

        # PythonBackend.__init__ (:559-562) refuses April+request and December+execution
        for contract, wrong_sl in ((champ, 'request'), (dec, 'execution')):
            with self.subTest(boundary='PythonBackend.__init__', sl=wrong_sl):
                masks = contract.encoder_masks()
                masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
                masks['switch_legality'] = wrong_sl
                cfg = NS(
                    category_vocab=NS(size=contract.categorical_vocab_size),
                    observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                    feature_masks=ObservationFeatureMasks(**masks),
                    set_belief_source=True,
                )
                with (mock.patch('pokezero.local_showdown.declares_set_source', return_value=False),
                      mock.patch('pokezero.local_showdown.check_declared_reader_pair'),
                      mock.patch.object(lpa, '_vocab_sha', return_value=contract.category_vocab_sha256)):
                    with self.assertRaisesRegex(ValueError, 'Python encoder contract differs'):
                        lpa.PythonBackend(contract, config=cfg, battle_id='b1', owner='p1', stream_id=1)

        # PythonBackend._check_namespace (:610-614) refuses post-init switch_legality drift
        for contract, wrong_sl in ((champ, 'request'), (dec, 'execution')):
            with self.subTest(boundary='PythonBackend._check_namespace', sl=wrong_sl):
                masks = contract.encoder_masks()
                masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
                masks['switch_legality'] = wrong_sl
                pb = object.__new__(lpa.PythonBackend)
                pb.contract = contract
                pb.owner = 'p1'
                pb.env = NS(
                    _process=None,
                    _battle_token=None,
                    _declared_source=None,
                    _belief_set_source=NS(metadata=NS(source_hash=contract.belief_set_source_hash)),
                    _parser=NS(hp_visibility={'p1': 'exact', 'p2': 'percentage'}),
                    config=NS(category_vocab=NS(), feature_masks=ObservationFeatureMasks(**masks)),
                )
                with (mock.patch('pokezero.local_showdown.declares_set_source', return_value=False),
                      mock.patch.object(pb, '_check_declared'),
                      mock.patch.object(lpa, 'require_contract_simulator_revision'),
                      mock.patch.object(lpa, '_vocab_sha', return_value=contract.category_vocab_sha256)):
                    with self.assertRaisesRegex(ValueError, 'Python namespace drift'):
                        pb._check_namespace()

        # JaxBackend.__init__ (:671-674) refuses April+request and December+execution
        for contract, wrong_sl in ((champ, 'request'), (dec, 'execution')):
            with self.subTest(boundary='JaxBackend.__init__', sl=wrong_sl):
                cat = NS(
                    checkpoint_sha256=contract.checkpoint_sha256,
                    source=NS(source_hash=contract.belief_set_source_hash),
                    vocabulary=NS(size=contract.categorical_vocab_size),
                    masks=NS(**dict(contract.feature_masks, self_moves=contract.self_moves,
                                    set_posterior_law=contract.set_posterior_law, switch_legality=wrong_sl)),
                )
                with mock.patch.object(lpa, '_vocab_sha', return_value=contract.category_vocab_sha256):
                    with self.assertRaisesRegex(ValueError, 'JAX encoder contract differs'):
                        lpa.JaxBackend(contract, catalog=cat, battle_id='b1', owner='p1', stream_id=1)

        # JaxBackend._check_namespace (:716-719) refuses post-init switch_legality drift
        for contract, wrong_sl in ((champ, 'request'), (dec, 'execution')):
            with self.subTest(boundary='JaxBackend._check_namespace', sl=wrong_sl):
                binding = np.zeros(8, dtype=np.uint32)
                cat = NS(
                    checkpoint_sha256=contract.checkpoint_sha256,
                    source=NS(source_hash=contract.belief_set_source_hash),
                    vocabulary=NS(size=contract.categorical_vocab_size),
                    masks=NS(**dict(contract.feature_masks, self_moves=contract.self_moves,
                                    set_posterior_law=contract.set_posterior_law, switch_legality=wrong_sl)),
                    binding=binding,
                )
                jb = object.__new__(lpa.JaxBackend)
                jb.contract = contract
                jb.owner = 'p1'
                jb._bound_owner = 'p1'
                jb.catalog = cat
                jb._compiled_functions = None
                jb._admission = object()
                jb._catalog_binding = binding.copy()
                jb.adapter = NS(
                    owner_side=0,
                    catalog=cat,
                    compiled_functions=None,
                    _check_compiled_functions=lambda: None,
                    jax=NS(config=NS(jax_enable_x64=False, jax_default_matmul_precision='highest')),
                )
                with (mock.patch('gpu_engine.replay_rules_device.check', return_value=NS(revision=contract.showdown_revision)),
                      mock.patch.object(lpa, '_vocab_sha', return_value=contract.category_vocab_sha256)):
                    with self.assertRaisesRegex(ValueError, 'JAX namespace drift'):
                        jb._check_namespace()

    def test_v4_encoder_masks_from_checkpoint_and_actual_python_observation_tensors_unchanged(self):
        from gpu_engine import v4_encoder

        champ = ActorContract.champion()
        dec = ActorContract.for_set_source(DEC_SOURCE, DEC_REV)
        m_april = v4_encoder.Masks.from_checkpoint(champ.encoder_masks())
        m_dec = v4_encoder.Masks.from_checkpoint(dec.encoder_masks())
        self.assertEqual(m_april.switch_legality, 'execution')
        self.assertEqual(m_dec.switch_legality, 'request')
        self.assertNotEqual(m_april, m_dec)
        for bad in (None, 1, 'bogus'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    v4_encoder.Masks.from_checkpoint(dict(champ.encoder_masks(), switch_legality=bad))

    def test_require_admitted_prepared_refuses_retained_handle_catalog_only_mutation_and_str_subclass(self):
        from gpu_engine import mechanics_guard as mg
        from test_engine_mechanics_guard import _make_admitted_dec_prepared

        class _StrSub(str):
            pass

        prepared, _, catalog, _, _ = _make_admitted_dec_prepared(tag=8801)
        self.assertEqual(mg.require_admitted_prepared(prepared, context='prep-ok'), DEC_REV)

        # Retained-handle catalog-only mutation: observation_tables and id(catalog) stay identical!
        orig_masks = catalog.masks
        try:
            catalog.masks = NS(self_moves=False, switch_legality='execution')
            with self.assertRaisesRegex(EngineMechanicsMismatch, r"refuses 'execution'"):
                mg.require_admitted_prepared(prepared, context='prep-cat-exec')

            catalog.masks = NS(self_moves=False, switch_legality=_StrSub('request'))
            with self.assertRaisesRegex(EngineMechanicsMismatch, r"has malformed switch_legality='request'"):
                mg.require_admitted_prepared(prepared, context='prep-cat-sub')
        finally:
            catalog.masks = orig_masks
        self.assertEqual(mg.require_admitted_prepared(prepared, context='prep-restored'), DEC_REV)

    def test_exact_str_type_refusals_legacy_schema_validation_and_real_retained_fixture_mutation(self):
        import os
        from dataclasses import dataclass
        from gpu_engine import engine_device_features as edf, table_gate_fixture as tgf, table_gate_tables as tgt

        class _StrSub(str):
            pass

        # 1. Exact str key & value checks in table_gate_fixture.contract_identity_sha256
        dec_law = replace(ActorContract.for_set_source(DEC_SOURCE, DEC_REV), set_posterior_law=3)
        sub_key_masks = dict(dec_law.encoder_masks())
        sub_key_masks.pop('switch_legality')
        sub_key_masks[_StrSub('switch_legality')] = 'request'
        with mock.patch.object(ActorContract, 'encoder_masks', return_value=sub_key_masks):
            with self.assertRaisesRegex(tgf.RegressionFixtureError, "malformed encoder_masks entry 'switch_legality'"):
                tgf.contract_identity_sha256(dec_law)
        with mock.patch.object(ActorContract, 'encoder_masks', return_value=dict(dec_law.encoder_masks(), switch_legality=_StrSub('request'))):
            with self.assertRaisesRegex(tgf.RegressionFixtureError, "malformed encoder_masks entry 'switch_legality'"):
                tgf.contract_identity_sha256(dec_law)

        # 2. Exact str checks in _check_observation_switch_legality
        champ_law = replace(ActorContract.champion(), self_moves=True, set_posterior_law=3)
        sub_cat = NS(masks=NS(switch_legality=_StrSub('execution')))
        ok_obs = NS(features=NS(switch_legality='execution'))
        with self.assertRaisesRegex(tgf.RegressionFixtureError, r'catalog\.masks\.switch_legality'):
            tgf._check_observation_switch_legality(ok_obs, contract=champ_law, catalog=sub_cat, context='sub-cat')
        with self.assertRaisesRegex(tgf.RegressionFixtureError, r'observation_tables\.features\.switch_legality'):
            tgf._check_observation_switch_legality(
                NS(features=NS(switch_legality=_StrSub('execution'))),
                contract=champ_law, catalog=NS(masks=NS(switch_legality='execution')), context='sub-obs')

        # 3. Explicit legacy schema vs current schema in table_gate_tables._validate_fixture_switch_legality
        class _LegacyFeatures(NamedTuple):
            volatile_categories: object
            last_move_categories: object
            switch_categories: object
            traced_abilities: object
            stats_role: object
            stats_enabled: object = False

        @dataclass(frozen=True)
        class _LegacyMasks:
            exact_state: bool = True

        @dataclass(frozen=True)
        class _CurrentMasks:
            switch_legality: object = 'execution'

        leg_obs = NS(features=_LegacyFeatures(0, 0, 0, 0, 0, True))
        leg_cat = NS(masks=_LegacyMasks())
        self.assertEqual(tgt._validate_fixture_switch_legality(leg_obs, leg_cat), 'legacy')
        # Mixed legacy + current refuses
        with self.assertRaisesRegex(tgt.Refused, 'mixed historical and current'):
            tgt._validate_fixture_switch_legality(leg_obs, NS(masks=_CurrentMasks('execution')))
        # str subclass on current schema refuses
        import jax.numpy as jnp
        arr = jnp.zeros(2, dtype=jnp.int32)
        cur_tbl = edf.Tables(arr, arr, arr, arr, jnp.int32(0), jnp.bool_(True), 'execution')
        with self.assertRaisesRegex(tgt.Refused, "requires exact str switch_legality='execution'"):
            tgt._validate_fixture_switch_legality(NS(features=cur_tbl), NS(masks=_CurrentMasks(_StrSub('execution'))))
        # Current-schema record with missing/None switch_legality NEVER defaults to 'execution'
        with self.assertRaisesRegex(tgt.Refused, "requires exact str switch_legality='execution'"):
            tgt._validate_fixture_switch_legality(NS(features=cur_tbl), NS(masks=_CurrentMasks(None)))

        # 4. Exact str & absent-on-December controls at live_protocol_actor pairing (__init__) & revalidation (_check_namespace)
        from pokezero import live_protocol_actor as lpa
        from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC

        dec_c = ActorContract.for_set_source(DEC_SOURCE, DEC_REV)
        apr_c = ActorContract.champion()
        # Positive: absent switch_legality still accepted for legacy April only, never for December
        legacy_apr_masks = NS(**dict(apr_c.feature_masks, opponent_tendency_stats_block=True, self_moves=False, set_posterior_law=None))
        self.assertTrue(lpa._matching_switch_legality(legacy_apr_masks, apr_c))
        self.assertFalse(lpa._matching_switch_legality(legacy_apr_masks, dec_c))
        # Equal-but-not-exact str subclass & malformed values refused at BOTH pairing & revalidation on Python & JAX
        for contract, bad_masks_obj in (
            (dec_c, NS(**dict(dec_c.feature_masks, opponent_tendency_stats_block=True, self_moves=False, set_posterior_law=None, switch_legality=_StrSub('request')))),
            (dec_c, NS(**dict(dec_c.feature_masks, opponent_tendency_stats_block=True, self_moves=False, set_posterior_law=None, switch_legality=None))),
            (dec_c, NS(**dict(dec_c.feature_masks, opponent_tendency_stats_block=True, self_moves=False, set_posterior_law=None))),
            (apr_c, NS(**dict(apr_c.feature_masks, opponent_tendency_stats_block=True, self_moves=False, set_posterior_law=None, switch_legality=_StrSub('execution')))),
        ):
            with self.subTest(contract_mech=contract.mechanics_revision, bad=getattr(bad_masks_obj, 'switch_legality', '<absent>')):
                cfg = NS(category_vocab=NS(size=contract.categorical_vocab_size), observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                         feature_masks=bad_masks_obj, set_belief_source=True)
                with (mock.patch('pokezero.local_showdown.declares_set_source', return_value=False),
                      mock.patch('pokezero.local_showdown.check_declared_reader_pair'),
                      mock.patch.object(lpa, '_vocab_sha', return_value=contract.category_vocab_sha256)):
                    with self.assertRaisesRegex(ValueError, 'Python encoder contract differs'):
                        lpa.PythonBackend(contract, config=cfg, battle_id='b1', owner='p1', stream_id=1)
                pb = object.__new__(lpa.PythonBackend)
                pb.contract, pb.owner = contract, 'p1'
                pb.env = NS(_process=None, _battle_token=None, _declared_source=None,
                            _belief_set_source=NS(metadata=NS(source_hash=contract.belief_set_source_hash)),
                            _parser=NS(hp_visibility={'p1': 'exact', 'p2': 'percentage'}),
                            config=NS(category_vocab=NS(), feature_masks=bad_masks_obj))
                with (mock.patch('pokezero.local_showdown.declares_set_source', return_value=False),
                      mock.patch.object(pb, '_check_declared'),
                      mock.patch.object(lpa, 'require_contract_simulator_revision'),
                      mock.patch.object(lpa, '_vocab_sha', return_value=contract.category_vocab_sha256)):
                    with self.assertRaisesRegex(ValueError, 'Python namespace drift'):
                        pb._check_namespace()
                binding = np.zeros(8, dtype=np.uint32)
                cat = NS(checkpoint_sha256=contract.checkpoint_sha256,
                         source=NS(source_hash=contract.belief_set_source_hash),
                         vocabulary=NS(size=contract.categorical_vocab_size),
                         masks=bad_masks_obj, binding=binding)
                with mock.patch.object(lpa, '_vocab_sha', return_value=contract.category_vocab_sha256):
                    with self.assertRaisesRegex(ValueError, 'JAX encoder contract differs'):
                        lpa.JaxBackend(contract, catalog=cat, battle_id='b1', owner='p1', stream_id=1)
                jb = object.__new__(lpa.JaxBackend)
                jb.contract, jb.owner, jb._bound_owner, jb.catalog = contract, 'p1', 'p1', cat
                jb._compiled_functions, jb._admission, jb._catalog_binding = None, object(), binding.copy()
                jb.adapter = NS(owner_side=0, catalog=cat, compiled_functions=None, _check_compiled_functions=lambda: None,
                                jax=NS(config=NS(jax_enable_x64=False, jax_default_matmul_precision='highest')))
                with (mock.patch('gpu_engine.replay_rules_device.check', return_value=NS(revision=contract.showdown_revision)),
                      mock.patch.object(lpa, '_vocab_sha', return_value=contract.category_vocab_sha256)):
                    with self.assertRaisesRegex(ValueError, 'JAX namespace drift'):
                        jb._check_namespace()

        # 5. Real retained RegressionPrepared fixture convention-only mutation rejected on remeasurement
        apr_root = os.environ['POKEZERO_SHOWDOWN_ROOT']
        world = tgf.build_regression_fixture_world(tgf.PROFILE_TABLES, simulator_root=apr_root)
        try:
            prepared = tgf.prepare_regression_fixture(world)
            _, obs_tables = tgf.unwrap_regression_tables(prepared)
            self.assertEqual(obs_tables.features.switch_legality, 'execution')
            # Mutate ONLY aux_data switch_legality in place (all 6 numerical leaves untouched!)
            object.__setattr__(obs_tables.features, 'switch_legality', 'request')
            try:
                with self.assertRaisesRegex(
                    tgf.RegressionFixtureError,
                    r"RegressionPrepared remeasurement: observation_tables\.features\.switch_legality='request'",
                ):
                    tgf.validate_regression_prepared(prepared)
                with self.assertRaisesRegex(
                    tgf.RegressionFixtureError,
                    r"RegressionPrepared remeasurement: observation_tables\.features\.switch_legality='request'",
                ):
                    tgf.unwrap_regression_tables(prepared)
            finally:
                object.__setattr__(obs_tables.features, 'switch_legality', 'execution')
            tgf.validate_regression_prepared(prepared)
        finally:
            world.close()

    def test_instance_deletion_refused_across_all_current_schema_validators_without_class_default_fallback(self):
        import os
        import jax
        from gpu_engine import (
            engine_device_features as edf,
            mechanics_guard as mg,
            request_view as rv,
            table_gate_fixture as tgf,
            table_gate_tables as tgt,
            v4_encoder,
        )
        from pokezero import dataset, live_protocol_actor as lpa
        from pokezero.observation import ObservationFeatureMasks

        # 1. Dump validator & helper remeasurement validator on current dataclasses
        apr_c = lpa.ActorContract.champion()
        dec_c = lpa.ActorContract.for_set_source(DEC_SOURCE, DEC_REV)
        feat_exec = edf.Tables(0, 0, 0, 0, 0, False, 'execution')
        masks_exec = v4_encoder.Masks.from_checkpoint(apr_c.encoder_masks())
        obs_exec = NS(features=feat_exec)
        cat_exec = NS(masks=masks_exec)
        self.assertEqual(tgt._validate_fixture_switch_legality(obs_exec, cat_exec), 'execution')
        self.assertEqual(
            tgf._check_observation_switch_legality(obs_exec, contract=apr_c, catalog=cat_exec, context='del-test'),
            'execution',
        )

        # Delete features.switch_legality -> both dump & remeasurement refuse, then restore
        object.__delattr__(feat_exec, 'switch_legality')
        try:
            with self.assertRaisesRegex(tgt.Refused, r'observation_tables\.features is missing switch_legality on the instance'):
                tgt._validate_fixture_switch_legality(obs_exec, cat_exec)
            with self.assertRaisesRegex(tgf.RegressionFixtureError, r'observation_tables\.features is missing switch_legality on the instance'):
                tgf._check_observation_switch_legality(obs_exec, contract=apr_c, catalog=cat_exec, context='del-test')
        finally:
            object.__setattr__(feat_exec, 'switch_legality', 'execution')
        self.assertEqual(tgt._validate_fixture_switch_legality(obs_exec, cat_exec), 'execution')

        # Delete catalog.masks.switch_legality -> both dump & remeasurement refuse, then restore
        object.__delattr__(masks_exec, 'switch_legality')
        try:
            with self.assertRaisesRegex(tgt.Refused, r'catalog\.masks is missing switch_legality on the instance'):
                tgt._validate_fixture_switch_legality(obs_exec, cat_exec)
            with self.assertRaisesRegex(tgf.RegressionFixtureError, r'catalog\.masks is missing switch_legality on the instance'):
                tgf._check_observation_switch_legality(obs_exec, contract=apr_c, catalog=cat_exec, context='del-test')
        finally:
            object.__setattr__(masks_exec, 'switch_legality', 'execution')
        self.assertEqual(tgt._validate_fixture_switch_legality(obs_exec, cat_exec), 'execution')

        # Delete contract.switch_legality -> contract_identity_sha256, _check_observation_switch_legality,
        # require_set_source_fields, and _matching_switch_legality all refuse, then restore
        object.__delattr__(apr_c, 'switch_legality')
        try:
            with self.assertRaisesRegex(tgf.RegressionFixtureError, r'switch_legality must be present on the instance'):
                tgf.contract_identity_sha256(apr_c)
            with self.assertRaisesRegex(tgf.RegressionFixtureError, r'contract is missing switch_legality on the instance'):
                tgf._check_observation_switch_legality(obs_exec, contract=apr_c, catalog=cat_exec, context='del-test')
            with self.assertRaisesRegex(ValueError, r'switch_legality must be present on the instance'):
                lpa.ActorContract.require_set_source_fields(apr_c)
            self.assertFalse(lpa._matching_switch_legality(masks_exec, apr_c))
        finally:
            object.__setattr__(apr_c, 'switch_legality', 'execution')
        self.assertTrue(lpa._matching_switch_legality(masks_exec, apr_c))

        # 2. Real retained RegressionPrepared handle: deleting features or catalog.masks instance field
        apr_root = os.environ['POKEZERO_SHOWDOWN_ROOT']
        world = tgf.build_regression_fixture_world(tgf.PROFILE_TABLES, simulator_root=apr_root)
        try:
            prepared = tgf.prepare_regression_fixture(world)
            _, obs_tables = tgf.unwrap_regression_tables(prepared)
            pstate = tgf._lookup_prepared(prepared)
            wstate = tgf._lookup_world(pstate.world)
            object.__delattr__(obs_tables.features, 'switch_legality')
            try:
                with self.assertRaisesRegex(tgf.RegressionFixtureError, r'observation_tables\.features is missing switch_legality on the instance'):
                    tgf.validate_regression_prepared(prepared)
                with self.assertRaisesRegex(tgf.RegressionFixtureError, r'observation_tables\.features is missing switch_legality on the instance'):
                    tgf.unwrap_regression_tables(prepared)
            finally:
                object.__setattr__(obs_tables.features, 'switch_legality', 'execution')
            tgf.validate_regression_prepared(prepared)

            object.__delattr__(wstate.catalog.masks, 'switch_legality')
            try:
                with self.assertRaisesRegex(tgf.RegressionFixtureError, r'catalog\.masks is missing switch_legality on the instance'):
                    tgf.validate_regression_prepared(prepared)
                with self.assertRaisesRegex(tgf.RegressionFixtureError, r'catalog\.masks is missing switch_legality on the instance'):
                    tgf.unwrap_regression_tables(prepared)
            finally:
                object.__setattr__(wstate.catalog.masks, 'switch_legality', 'execution')
            tgf.validate_regression_prepared(prepared)
        finally:
            world.close()

        # 3. request_view, pytree flatten, and mechanics_guard refuse deleted December instance fields
        feat_req = edf.Tables(0, 0, 0, 0, 0, False, 'request')
        masks_req = v4_encoder.Masks.from_checkpoint(dec_c.encoder_masks())
        object.__delattr__(feat_req, 'switch_legality')
        try:
            with self.assertRaisesRegex(ValueError, r"must be exact 'execution' or 'request', got None"):
                rv.switch_legality_of(NS(features=feat_req), context='del-rv')
            with self.assertRaisesRegex(mg.EngineMechanicsMismatch, r"must be exact 'execution' or 'request', got None"):
                rv.require_execution_view(NS(features=feat_req), context='del-rv')
            with self.assertRaisesRegex(ValueError, r"must be exact 'execution' or 'request', got None"):
                jax.tree_util.tree_flatten(feat_req)
            with self.assertRaisesRegex(mg.EngineMechanicsMismatch, r'observation_tables\.features is missing switch_legality'):
                mg._require_december_tables_switch_legality(NS(features=feat_req), context='del-mg')
        finally:
            object.__setattr__(feat_req, 'switch_legality', 'request')
        self.assertEqual(rv.switch_legality_of(NS(features=feat_req)), 'request')

        object.__delattr__(masks_req, 'switch_legality')
        try:
            with self.assertRaisesRegex(mg.EngineMechanicsMismatch, r'catalog\.masks is missing switch_legality'):
                mg._require_december_catalog_switch_legality(NS(masks=masks_req), context='del-mg')
        finally:
            object.__setattr__(masks_req, 'switch_legality', 'request')

        # 4. ObservationFeatureMasks & v4_encoder.Masks deletion refused by _matching_switch_legality and dataset
        ofm = ObservationFeatureMasks()
        object.__delattr__(ofm, 'switch_legality')
        try:
            self.assertFalse(lpa._matching_switch_legality(ofm, apr_c))
            with self.assertRaisesRegex(ValueError, r'switch_legality must be present on the feature_masks instance'):
                dataset._feature_masks_payload(ofm)
        finally:
            object.__setattr__(ofm, 'switch_legality', 'execution')
        self.assertTrue(lpa._matching_switch_legality(ofm, apr_c))
        self.assertNotIn('switch_legality', dataset._feature_masks_payload(ofm))

        object.__delattr__(masks_exec, 'switch_legality')
        try:
            self.assertFalse(lpa._matching_switch_legality(masks_exec, apr_c))
        finally:
            object.__setattr__(masks_exec, 'switch_legality', 'execution')
        # 5. Non-dataclass carriers: effective class-provided attribute is checked before absent fallback;
        # genuinely absent carrier remains accepted for April (champion & declared-sets) and refused for December
        class _RequestCarrier(NS):
            switch_legality = 'request'

        class _ExecCarrier(NS):
            switch_legality = 'execution'

        class _StrSub(str):
            pass

        apr_sets_c = lpa.ActorContract.for_set_source(DEC_SOURCE)
        self.assertFalse(lpa._matching_switch_legality(_RequestCarrier(exact_state=True), apr_c))
        self.assertFalse(lpa._matching_switch_legality(_RequestCarrier(exact_state=True), apr_sets_c))
        self.assertTrue(lpa._matching_switch_legality(_RequestCarrier(exact_state=True), dec_c))
        self.assertFalse(lpa._matching_switch_legality(_ExecCarrier(exact_state=True), dec_c))
        self.assertTrue(lpa._matching_switch_legality(_ExecCarrier(exact_state=True), apr_c))
        for bad_val in (None, 123, 'bogus', _StrSub('execution'), _StrSub('request')):
            class _BadCarrier(NS):
                switch_legality = bad_val

            with self.subTest(bad_val=bad_val):
                self.assertFalse(lpa._matching_switch_legality(_BadCarrier(exact_state=True), apr_c))
                self.assertFalse(lpa._matching_switch_legality(_BadCarrier(exact_state=True), dec_c))
        # Genuine legacy April stand-in without dataclass or class-provided switch_legality field
        self.assertTrue(lpa._matching_switch_legality(NS(exact_state=True), apr_c))
        self.assertTrue(lpa._matching_switch_legality(NS(exact_state=True), apr_sets_c))
        self.assertFalse(lpa._matching_switch_legality(NS(exact_state=True), dec_c))


class UnmigratedExecutionViewRefusalTests(unittest.TestCase):
    """Every unmigrated December-reachable execution-mask factory must fail closed by name."""

    def test_all_ten_unmigrated_execution_view_factories_refuse_december_request_tables(self):
        from unittest import mock
        from gpu_engine import (
            b4_device_canary_collection as b4,
            benchmark_device_selfplay as bds,
            device_d_cost as ddc,
            device_public_teacher as dpt,
            device_rollout_truth as drt,
            phase_d_ladder_search as pdls,
            phase_d_search as pds,
            v2_search_head_to_head as h2h,
            v5_device_evaluation_bank as v5eb,
            v5_device_teacher as v5t,
        )
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import canary_attribution as ca, mechanics_revision, set_source
        from pokezero.live_protocol_actor import ActorContract
        from tests.test_engine_mechanics_guard import _make_admitted_dec_prepared

        good_prepared, _, good_catalog, good_source, good_meta = _make_admitted_dec_prepared(tag=960)
        dec_contract = ActorContract.for_set_source('sets-24c80eef', ENGINE_MECHANICS_REVISION)
        champ_cfg = NS(tokens=23, numeric=132, categorical=41, vocabulary=2)
        dec_archive_meta = mechanics_revision.write_declaration(
            set_source.write_declaration({'weights_archive_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64},
                                         'sets-24c80eef'),
            ENGINE_MECHANICS_REVISION,
        )
        msg = lambda ctx: f"{ctx}:.*refuses player-view \\('request'\\) tables"

        # 1. gpu_engine/v2_search_head_to_head.py:make_step
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('v2_search_head_to_head\\.make_step')):
            h2h.make_step(good_prepared.engine_tables, good_prepared.observation_tables,
                          champ_cfg, sampling_seed=1, max_requests=10)

        # 2. gpu_engine/v5_device_evaluation_bank.py:make_executor
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('v5_device_evaluation_bank\\.make_executor')):
            v5eb.make_executor(good_prepared, champ_cfg)

        # 3. gpu_engine/b4_device_canary_collection.py:make_collector
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('b4_device_canary_collection\\.make_collector')):
            b4.make_collector(good_prepared, champ_cfg, max_requests=10)

        # 4. src/pokezero/canary_attribution.py:make_engine_duel
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('canary_attribution\\.make_engine_duel')):
            ca.make_engine_duel(good_prepared, champ_cfg)

        # 5. gpu_engine/benchmark_device_selfplay.py:make_driver
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('benchmark_device_selfplay\\.make_driver')):
            bds.make_driver(champ_cfg, good_prepared.engine_tables, good_prepared.observation_tables, sampling_seed=1)

        # 6. gpu_engine/device_d_cost.py:_observer & run
        fake_provider = v5t.Provider.__new__(v5t.Provider)
        fake_provider.prepared = good_prepared
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('device_d_cost\\._observer')):
            ddc._observer(fake_provider)
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('device_d_cost\\.run')):
            ddc.run(fake_provider, None, None, None, enable_cost=True)

        # 7. gpu_engine/device_public_teacher.py:make_executor
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('device_public_teacher\\.make_executor')):
            dpt.make_executor(good_prepared.engine_tables, good_prepared.observation_tables,
                              enable_device_teacher=True)

        # 8. gpu_engine/device_rollout_truth.py:RawExecutor
        with mock.patch('gpu_engine.champion.load', return_value=({}, champ_cfg, dec_archive_meta)):
            with self.assertRaisesRegex(EngineMechanicsMismatch, msg('device_rollout_truth\\.RawExecutor')):
                drt.RawExecutor(good_prepared, {'path': '/a.npz', 'sha256': 'a' * 64})

        # 9. gpu_engine/phase_d_search.py:Search
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('phase_d_search\\.Search')):
            pds.Search('/no', expected_archive_sha256='a' * 64, catalog=good_catalog, source=good_source,
                       metadata=good_meta, engine_tables=good_prepared.engine_tables,
                       observation_tables=good_prepared.observation_tables, contract=dec_contract)

        # 10. gpu_engine/phase_d_ladder_search.py:Search (via super AND direct independent check)
        with self.assertRaisesRegex(EngineMechanicsMismatch, msg('phase_d_search\\.Search')):
            pdls.Search('/no', expected_archive_sha256='a' * 64, catalog=good_catalog, source=good_source,
                        metadata=good_meta, engine_tables=good_prepared.engine_tables,
                        observation_tables=good_prepared.observation_tables, rung='R1',
                        owning_config=None, contract=dec_contract)
        with mock.patch.object(pds.Search, '__init__', lambda self, *a, **kw: setattr(
                self, 'observation_tables', good_prepared.observation_tables)):
            with self.assertRaisesRegex(EngineMechanicsMismatch, msg('phase_d_ladder_search\\.Search')):
                pdls.Search('/no', expected_archive_sha256='a' * 64, catalog=good_catalog, source=good_source,
                            metadata=good_meta, engine_tables=good_prepared.engine_tables,
                            observation_tables=good_prepared.observation_tables, rung='R1',
                            owning_config=None, contract=dec_contract)


if __name__ == '__main__':
    unittest.main()
