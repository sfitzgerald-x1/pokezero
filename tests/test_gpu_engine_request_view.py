"""Unit tests for player-view switch legality, ActorContract binding, Guard admission, and table-cache separation."""
from __future__ import annotations

import importlib.util
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest import mock

import numpy as np

from gpu_engine import mechanics_guard as mg, request_view as rv
from gpu_engine.mechanics_guard import (
    EngineMechanicsMismatch,
    compile_admitted_observation_tables,
    compile_admitted_tables,
    require_admitted_tables,
)
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import mechanics_revision as mr, set_source as ss
from pokezero.live_protocol_actor import ActorContract

HAS_JAX = importlib.util.find_spec('jax') is not None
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
    def test_april_champion_namespace_and_masks_are_unchanged(self):
        champ = ActorContract.champion()
        self.assertEqual(champ.switch_legality, 'execution')
        self.assertNotIn('switch_legality', champ.identity())
        self.assertNotIn('switch_legality', champ.encoder_masks())
        self.assertEqual(champ.namespace, APRIL_NAMESPACE)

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


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RequestAndShownMaskTests(unittest.TestCase):
    def _fixture(self):
        import jax.numpy as jnp
        from gpu_engine import state as state_module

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

        # Batch of 4 battles:
        #   row 0: p0 (normal, grounded) faces p1 with Shadow Tag -> visible trap (switches masked in request_mask)
        #   row 1: p0 (normal, grounded) faces p1 with Arena Trap -> hidden trap (switches STAY legal in request_mask, masked in action_mask)
        #   row 2: p0 (steel) faces p1 with Magnet Pull -> hidden trap (switches STAY legal in request_mask, masked in action_mask)
        #   row 3: p0 faces p1 with Shadow Tag, but p0 is forced to replace (hp==0) -> switches legal in both
        hp = np.full((4, 2, 6), 100, dtype=np.int32)
        hp[3, 0, 0] = 0
        ability = np.zeros((4, 2, 6), dtype=np.int32)
        ability[0, 1, 0] = 1  # Shadow Tag on p1
        ability[1, 1, 0] = 2  # Arena Trap on p1
        ability[2, 1, 0] = 3  # Magnet Pull on p1
        ability[3, 1, 0] = 1  # Shadow Tag on p1, forced switch for p0
        types = np.zeros((4, 2, 6, 2), dtype=np.int32)
        types[2, 0, 0, 0] = 2  # Steel on p0 row 2

        base_legal = np.ones((4, 2, 9), dtype=bool)
        base_legal[3, 0, :4] = False  # forced switch for p0 row 3
        forced = np.zeros((4, 2), dtype=bool)
        forced[3, 0] = True

        st = NS(
            hp=jnp.asarray(hp),
            ability=jnp.asarray(ability),
            types=jnp.asarray(types),
            active=jnp.zeros((4, 2), dtype=jnp.int32),
        )
        return state_module, st, table, jnp.asarray(base_legal), jnp.asarray(forced)

    def test_request_mask_hides_arena_trap_and_magnet_pull_but_keeps_shadow_tag_and_forced_switches(self):
        import jax.numpy as jnp
        from gpu_engine import transition

        state_module, st, table, base_legal, forced = self._fixture()
        with (mock.patch.object(state_module, 'legal_actions', return_value=base_legal),
              mock.patch.object(state_module, 'forced_seats', return_value=forced),
              mock.patch.object(transition, 'legal_actions', return_value=base_legal),
              mock.patch.object(transition, 'forced_seats', return_value=forced)):
            req = np.asarray(rv.request_mask(st, table))
            exe = np.asarray(transition.action_mask(st, table))

            # Row 0 (Shadow Tag): switches masked in BOTH request_mask and action_mask
            self.assertFalse(req[0, 0, 4:].any())
            self.assertFalse(exe[0, 0, 4:].any())
            # Row 1 (Arena Trap): switches LEGAL in request_mask, MASKED in action_mask
            self.assertTrue(req[1, 0, 4:].all())
            self.assertFalse(exe[1, 0, 4:].any())
            # Row 2 (Magnet Pull vs Steel): switches LEGAL in request_mask, MASKED in action_mask
            self.assertTrue(req[2, 0, 4:].all())
            self.assertFalse(exe[2, 0, 4:].any())
            # Row 3 (Forced switch vs Shadow Tag): switches LEGAL in BOTH
            self.assertTrue(req[3, 0, 4:].all())
            self.assertTrue(exe[3, 0, 4:].all())
            # table.combat is None -> returns base legal_actions identically
            np.testing.assert_array_equal(np.asarray(rv.request_mask(st, NS(combat=None))), np.asarray(base_legal))

            # shown_mask switches per-seat to action_mask ONLY when switch_rejected is True
            rejected = jnp.array([[False, False], [True, False], [False, True], [False, False]], dtype=bool)
            shown = np.asarray(rv.shown_mask(st, table, rejected))
            np.testing.assert_array_equal(shown[1, 0], exe[1, 0])  # rejected seat gets execution mask
            np.testing.assert_array_equal(shown[1, 1], req[1, 1])  # unrejected opponent seat stays on request mask
            np.testing.assert_array_equal(shown[2, 0], req[2, 0])  # unrejected magnet-pull seat stays on request mask


@unittest.skipUnless(HAS_JAX, 'requires JAX')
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

        # Also test completely absent masks / features attributes (missing case)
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

        cache = runner._TableCache()
        with mock.patch.object(runner, '_compile_declared_tables', side_effect=fake_compile):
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
        # Same number of traced array leaves (switch_legality adds 0 traced arrays), distinct static cache keys
        self.assertEqual(len(arr_exec), len(arr_req))
        self.assertEqual(dyn_exec, dyn_req)
        self.assertIn('execution', stat_exec)
        self.assertIn('request', stat_req)
        self.assertNotEqual(k_exec, k_req)


if __name__ == '__main__':
    unittest.main()
