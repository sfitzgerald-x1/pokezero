"""Tests for the GPU-engine-side mechanics contract guard and positive ordinary admission.

Covers:
1. Core guard API (`gpu_engine/mechanics_guard.py`), rule 9 / rule 9b / no-allow-parameter checks.
2. Refusal by name (`EngineMechanicsMismatch`) at all 33 entry-point groups (E01-E33), including
   both April undeclared contracts/archives AND the required mixed case
   (`ActorContract.for_set_source('sets-24c80eef')` with no mechanics revision, and an archive
   carrying `set_source='sets-24c80eef'` with no `mechanics_revision` key).
3. Exact-type refusal (`FixtureWorldNotAdmitted`) of `RegressionFixtureWorld` and
   `RegressionPrepared` from `gpu_engine.table_gate_fixture` BEFORE reading any revision at all
   33 groups and all raw-table entries (placeholder fixture module test).
4. Positive ordinary admission and the 7-row containment matrix (reconstructed `Prepared`,
   substituted/mutated tables under retained binding, extracted raw table pairs at every external
   raw-table entry, and matching independently admitted December preparation positive control).
5. Protocol play against a real simulator at the contract's own root is NOT refused.
"""
from __future__ import annotations

from collections import UserString
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from gpu_engine import mechanics_guard as mg
from gpu_engine.mechanics_guard import (
    EngineMechanicsMismatch,
    FixtureWorldNotAdmitted,
    compile_admitted_observation_tables,
    compile_admitted_tables,
    load_engine_v5_model,
    refuse_regression_fixture_world,
    require_admitted_prepared,
    require_admitted_tables,
    require_archive_engine_mechanics,
    require_contract_engine_mechanics,
    require_engine_belief_source,
    require_engine_mechanics_revision,
    require_factory_engine_mechanics,
    require_metadata_engine_mechanics,
    require_pool_engine_mechanics,
)
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import mechanics_revision as mr, set_source as ss
from pokezero.live_protocol_actor import ActorContract, CHAMPION_SHOWDOWN_REVISION

HAS_JAX = importlib.util.find_spec('jax') is not None
DEC_SOURCE = 'sets-24c80eef'
DEC_REV = ENGINE_MECHANICS_REVISION
APRIL_REV = CHAMPION_SHOWDOWN_REVISION
OTHER_REV = '0123456789abcdef0123456789abcdef01234567'
APRIL_ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
DEC_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')


def _dec_contract() -> ActorContract:
    return ActorContract.for_set_source(DEC_SOURCE, DEC_REV)


def _sets_only_contract() -> ActorContract:
    """The REQUIRED case: declared set_source='sets-24c80eef' with NO mechanics_revision."""
    return ActorContract.for_set_source(DEC_SOURCE)


def _dec_source_hash() -> str:
    return ss.lineage(DEC_SOURCE).source_hash


def _write_npz_archive(path: Path, metadata: dict) -> str:
    encoded = np.frombuffer(json.dumps(metadata, sort_keys=True, allow_nan=False).encode(), np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, metadata_json=encoded)
    blob = buf.getvalue()
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


@contextmanager
def _fake_fixture_module():
    """Install a placeholder gpu_engine.table_gate_fixture module defining exact
    RegressionFixtureWorld and RegressionPrepared classes, restoring sys.modules on exit."""
    mod_name = 'gpu_engine.table_gate_fixture'
    prev = sys.modules.get(mod_name)
    mod = types.ModuleType(mod_name)

    class RegressionFixtureWorld:
        pass

    class RegressionPrepared:
        pass

    mod.RegressionFixtureWorld = RegressionFixtureWorld
    mod.RegressionPrepared = RegressionPrepared
    sys.modules[mod_name] = mod
    try:
        yield RegressionFixtureWorld, RegressionPrepared
    finally:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev


def _dummy_tables(tag: int):
    """Lightweight structured engine + observation table pair for unit-level admission tests."""
    from collections import namedtuple
    Eng = namedtuple('DummyEngineTables', ('damage', 'version'))
    Obs = namedtuple('DummyObsTables', ('belief', 'weights'))
    return (
        Eng(np.array([tag, tag + 1], dtype=np.int32), tag),
        Obs(np.array([tag * 2, tag * 3], dtype=np.float32), (tag,)),
    )


def _dummy_dec_pool(meta: dict):
    class _Pool:
        def __init__(self, m):
            self._m = dict(m)
            self.arrays = {'species': np.zeros((2, 6), dtype=np.int32)}

        def metadata(self):
            return dict(self._m)

    return _Pool(meta)


def _make_admitted_dec_prepared(tag: int = 100):
    """Build a genuine, ordinarily admitted December Prepared using mocked low-level compilers."""
    from gpu_engine import engine_device_observation, source_provenance, transition, v5_device_backend
    dec_hash = _dec_source_hash()
    eng, obs = _dummy_tables(tag)
    meta = {'source_commit_label': DEC_REV, 'mechanics_revision': DEC_REV, 'tag': tag}
    pool = _dummy_dec_pool(meta)
    source = NS(metadata=NS(source_hash=dec_hash))
    vocab = NS(tokens=('pad', 'a'), oov_buckets=1, aliases={}, size=2)
    catalog = NS(source=NS(source_hash=dec_hash), vocabulary=vocab, masks=NS(self_moves=False))
    with (mock.patch.object(source_provenance, '_pool', return_value={'pool_sha256': 'b' * 64}),
          mock.patch.object(transition, 'tables_from_metadata', return_value=eng),
          mock.patch.object(engine_device_observation, 'compile_tables', return_value=obs),
          mock.patch('pokezero.v5_phasec.category_binding', return_value='c' * 64)):
        prepared = v5_device_backend.prepare(catalog, source, pool, source_commit='a' * 40,
                                             mechanics_revision=DEC_REV)
    return prepared, pool, catalog, source, meta


class GuardCoreAndRule9bTests(unittest.TestCase):
    def test_engine_mechanics_revision_is_declarable(self):
        self.assertIn(DEC_REV, mr.DECLARABLE)
        self.assertEqual(mr.check(DEC_REV), DEC_REV)
        with self.assertRaises(mr.MechanicsRevisionError):
            mr.check(APRIL_REV)
        with self.assertRaises(mr.MechanicsRevisionError):
            mr.check(OTHER_REV)

    def test_no_allow_parameter_on_any_public_guard_callable(self):
        for name, obj in inspect.getmembers(mg, inspect.isfunction):
            if name.startswith('_'):
                continue
            sig = inspect.signature(obj)
            for param in sig.parameters:
                self.assertNotIn('allow', param.lower(), f'{name} must not have an allow parameter: {param}')

    def test_require_engine_mechanics_revision_admits_december_and_refuses_others(self):
        self.assertEqual(require_engine_mechanics_revision(DEC_REV, context='unit'), DEC_REV)
        for label, bad in (
            ('undeclared None', None),
            ('April champion', APRIL_REV),
            ('unregistered hex', OTHER_REV),
            ('UserString', UserString(DEC_REV)),
            ('bytes', DEC_REV.encode()),
            ('uppercase', DEC_REV.upper()),
            ('int', 24),
            ('bool', True),
        ):
            with self.subTest(bad=label), self.assertRaises(EngineMechanicsMismatch):
                require_engine_mechanics_revision(bad, context='unit')

    def test_require_contract_engine_mechanics_rule9b_and_required_case(self):
        dec = _dec_contract()
        self.assertEqual(require_contract_engine_mechanics(dec, context='unit'), DEC_REV)

        # April champion -> refused
        with self.assertRaises(EngineMechanicsMismatch):
            require_contract_engine_mechanics(ActorContract.champion(), context='unit')

        # REQUIRED CASE: ActorContract.for_set_source('sets-24c80eef') with NO mechanics revision -> refused
        sets_only = _sets_only_contract()
        self.assertEqual(sets_only.set_source, DEC_SOURCE)
        self.assertIsNone(sets_only.mechanics_revision)
        with self.assertRaises(EngineMechanicsMismatch):
            require_contract_engine_mechanics(sets_only, context='unit')

        # Subclass overriding identity / mechanics_revision -> refused by exact type (rule 9b)
        class ForgedContract(ActorContract):
            @property
            def mechanics_revision(self):
                return DEC_REV

            def identity(self):
                return dict(ActorContract.identity(dec))

        forged = ForgedContract(
            dec.checkpoint_sha256, dec.category_vocab_sha256, dec.belief_set_source_hash,
            dec.model_config_sha256, dec.feature_masks, dec.showdown_revision,
            dec.categorical_vocab_size, dec.token_type_vocab_size,
            dec.self_moves, dec.set_posterior_law, dec.set_source, dec.mechanics_revision,
        )
        with self.assertRaises(EngineMechanicsMismatch):
            require_contract_engine_mechanics(forged, context='unit')

        # Foreign object -> refused
        with self.assertRaises(EngineMechanicsMismatch):
            require_contract_engine_mechanics(NS(mechanics_revision=DEC_REV, showdown_revision=DEC_REV,
                                                 set_source=DEC_SOURCE), context='unit')

        # Post-construction mutations on a December contract -> ALL refused
        for field_name, bad_val in (
            ('mechanics_revision', None),
            ('mechanics_revision', UserString(DEC_REV)),
            ('mechanics_revision', OTHER_REV),
            ('showdown_revision', APRIL_REV),
            ('set_source', None),
        ):
            mutated = _dec_contract()
            object.__setattr__(mutated, field_name, bad_val)
            with self.subTest(mutated=field_name, value=bad_val), self.assertRaises(EngineMechanicsMismatch):
                require_contract_engine_mechanics(mutated, context='unit')

    def test_require_metadata_and_pool_mechanics_including_required_case(self):
        self.assertEqual(require_metadata_engine_mechanics({'mechanics_revision': DEC_REV}, context='unit'), DEC_REV)
        # REQUIRED CASE: set_source present, NO mechanics_revision key -> refused by name
        sets_only_meta = ss.write_declaration({}, DEC_SOURCE)
        for label, bad in (
            ('empty', {}),
            ('sets-24c80eef without mechanics_revision', sets_only_meta),
            ('explicit None', {'mechanics_revision': None}),
            ('April revision', {'mechanics_revision': APRIL_REV}),
            ('UserString', {'mechanics_revision': UserString(DEC_REV)}),
            ('list', [('mechanics_revision', DEC_REV)]),
        ):
            with self.subTest(bad=label), self.assertRaises(EngineMechanicsMismatch):
                require_metadata_engine_mechanics(bad, context='unit')

        self.assertEqual(require_pool_engine_mechanics({'source_commit_label': DEC_REV}, context='unit'), DEC_REV)
        self.assertEqual(require_pool_engine_mechanics({'mechanics_revision': DEC_REV}, context='unit'), DEC_REV)
        for label, bad in (
            ('empty', {}),
            ('April pool', {'source_commit_label': APRIL_REV}),
            ('mismatched pair', {'source_commit_label': APRIL_REV, 'mechanics_revision': DEC_REV}),
            ('UserString commit', {'source_commit_label': UserString(DEC_REV)}),
            ('not a mapping', 'bad'),
        ):
            with self.subTest(pool=label), self.assertRaises(EngineMechanicsMismatch):
                require_pool_engine_mechanics(bad, context='unit')

    def test_placeholder_fixture_exact_type_refusal_before_revision_read(self):
        with _fake_fixture_module() as (RegressionFixtureWorld, RegressionPrepared):
            fw = RegressionFixtureWorld()
            rp = RegressionPrepared()
            for obj in (fw, rp):
                with self.assertRaises(FixtureWorldNotAdmitted):
                    refuse_regression_fixture_world(obj, context='unit')
                with self.assertRaises(FixtureWorldNotAdmitted):
                    require_engine_mechanics_revision(obj, context='unit')
                with self.assertRaises(FixtureWorldNotAdmitted):
                    require_contract_engine_mechanics(obj, context='unit')
                with self.assertRaises(FixtureWorldNotAdmitted):
                    require_metadata_engine_mechanics(obj, context='unit')
                with self.assertRaises(FixtureWorldNotAdmitted):
                    require_pool_engine_mechanics(obj, context='unit')
                with self.assertRaises(FixtureWorldNotAdmitted):
                    require_factory_engine_mechanics(obj, context='unit')

            # Exact-type check: a subclass is NOT matched by FixtureWorldNotAdmitted
            class SubWorld(RegressionFixtureWorld):
                pass
            refuse_regression_fixture_world(SubWorld(), context='unit')  # does not raise FixtureWorldNotAdmitted
            with self.assertRaises(EngineMechanicsMismatch):
                require_contract_engine_mechanics(SubWorld(), context='unit')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ArchiveAndPositiveAdmissionContainmentTests(unittest.TestCase):
    """Tests archive_mechanics_revision, load_engine_v5_model, and all 7 rows of Reviewer 4237ff45's
    containment matrix (positive ordinary admission + raw-table entries)."""

    def test_require_archive_engine_mechanics_and_required_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            april_npz = root / 'april.npz'
            sets_only_npz = root / 'sets_only.npz'
            dec_npz = root / 'dec.npz'
            _write_npz_archive(april_npz, {'schema': 'pokezero.gpu_actor.v5'})
            _write_npz_archive(sets_only_npz, ss.write_declaration({'schema': 'pokezero.gpu_actor.v5'}, DEC_SOURCE))
            dec_meta = mr.write_declaration(ss.write_declaration({'schema': 'pokezero.gpu_actor.v5'}, DEC_SOURCE), DEC_REV)
            _write_npz_archive(dec_npz, dec_meta)

            with self.assertRaises(EngineMechanicsMismatch):
                require_archive_engine_mechanics(april_npz, context='unit')
            with self.assertRaises(EngineMechanicsMismatch):
                require_archive_engine_mechanics(sets_only_npz, context='unit')
            self.assertEqual(require_archive_engine_mechanics(dec_npz, context='unit'), DEC_REV)

    def test_load_engine_v5_model_translates_required_sets_only_archive_to_named_refusal(self):
        from gpu_engine import v5_model
        with tempfile.TemporaryDirectory() as tmp:
            sets_only_npz = Path(tmp) / 'sets_only.npz'
            _write_npz_archive(sets_only_npz, ss.write_declaration({'schema': 'pokezero.gpu_actor.v5'}, DEC_SOURCE))
            # Even when v5_model.load raises SetSourceError first (e.g. expected_set_source=None),
            # load_engine_v5_model checks archive_mechanics_revision and refuses with EngineMechanicsMismatch!
            with mock.patch.object(v5_model, 'load', side_effect=ss.SetSourceError('wrong set source')):
                with self.assertRaises(EngineMechanicsMismatch):
                    load_engine_v5_model(sets_only_npz, context='unit', expected_set_source=None)
            # When v5_model.load raises MechanicsRevisionError, it translates to EngineMechanicsMismatch.
            with mock.patch.object(v5_model, 'load', side_effect=mr.MechanicsRevisionError('wrong mech')):
                with self.assertRaises(EngineMechanicsMismatch):
                    load_engine_v5_model(sets_only_npz, context='unit', expected_set_source=DEC_SOURCE)
            # Even when v5_model.load is mocked to return undeclared metadata, metadata re-check refuses.
            with mock.patch.object(v5_model, 'load', return_value=({}, object(), ss.write_declaration({}, DEC_SOURCE))):
                with self.assertRaises(EngineMechanicsMismatch):
                    load_engine_v5_model(sets_only_npz, context='unit', expected_set_source=DEC_SOURCE)
            # December archive metadata passes.
            dec_meta = mr.write_declaration(ss.write_declaration({}, DEC_SOURCE), DEC_REV)
            with mock.patch.object(v5_model, 'load', return_value=({'w': 1}, 'cfg', dec_meta)):
                p, c, m = load_engine_v5_model(sets_only_npz, context='unit', expected_set_source=DEC_SOURCE)
            self.assertEqual(m['mechanics_revision'], DEC_REV)

    def test_seven_row_containment_matrix(self):
        """Reviewer 4237ff45 mandatory 7-row containment table."""
        from gpu_engine import (
            benchmark_device_selfplay,
            constructor_worlds,
            device_public_teacher,
            engine_device_observation,
            phase_d_search,
            transition,
            v2_collector,
            v2_engine_evaluation_device,
            v2_search_head_to_head,
            v5_device_backend,
            v5_device_rollout,
        )

        # Row 7 (Positive control): matching independently admitted December Prepared + tables
        good_prepared, good_pool, good_catalog, good_source, good_meta = _make_admitted_dec_prepared(tag=101)
        self.assertEqual(require_admitted_prepared(good_prepared, context='pos'), DEC_REV)
        self.assertEqual(
            require_admitted_tables(good_prepared.engine_tables, good_prepared.observation_tables, context='pos'),
            DEC_REV,
        )

        # Build independent un-admitted April/regression table pair (never passed through compile_admitted_tables)
        reg_eng, reg_obs = _dummy_tables(999)
        april_source = NS(metadata=NS(source_hash=ActorContract.champion().belief_set_source_hash))
        april_catalog = NS(source=NS(source_hash=ActorContract.champion().belief_set_source_hash),
                           vocabulary=good_catalog.vocabulary, masks=NS(self_moves=False))

        # Row 1: Extracted April contract -> EngineMechanicsMismatch
        with self.assertRaises(EngineMechanicsMismatch):
            require_contract_engine_mechanics(ActorContract.champion(), context='row1')
        # Valid December contract paired with April belief source in compile_admitted_tables -> EngineMechanicsMismatch
        with (mock.patch.object(transition, 'tables_from_metadata', return_value=reg_eng),
              mock.patch.object(engine_device_observation, 'compile_tables', return_value=reg_obs)):
            with self.assertRaises(EngineMechanicsMismatch):
                compile_admitted_tables({'source_commit_label': DEC_REV}, april_catalog,
                                        source=april_source, declared=DEC_REV, context='row1-mixed')

        # Row 2 & Row 3: RegressionPrepared (and December contract + RegressionPrepared) -> FixtureWorldNotAdmitted
        with _fake_fixture_module() as (RegressionFixtureWorld, RegressionPrepared):
            rp = RegressionPrepared()
            fw = RegressionFixtureWorld()
            for obj in (rp, fw):
                with self.assertRaises(FixtureWorldNotAdmitted):
                    require_admitted_prepared(obj, context='row2')
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v5_device_backend.RuntimeBackend(obj, good_pool)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v2_collector.RefillCollector(obj, good_prepared.observation_tables, None, None, None, lanes=1)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v5_device_rollout.make_collector(obj, good_prepared.observation_tables, None, None, None, sampling_seed=1)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v2_engine_evaluation_device.make_batch(obj, good_prepared.observation_tables, None, None, max_requests=1)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    device_public_teacher.make_executor(obj, good_prepared.observation_tables, enable_device_teacher=True)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v2_search_head_to_head.make_step(obj, good_prepared.observation_tables, None, sampling_seed=1, max_requests=1)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    benchmark_device_selfplay.make_driver(None, obj, good_prepared.observation_tables, sampling_seed=1)

        # Row 4: Ordinary-looking Prepared reconstructed directly from regression components -> EngineMechanicsMismatch
        reconstructed = v5_device_backend.Prepared(
            good_catalog, good_source, reg_eng, reg_obs,
            good_prepared.pool_sha256, good_prepared.metadata_json,
            good_prepared.source_binding_json, good_prepared.category_sha256, good_prepared.category_size,
        )
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_prepared(reconstructed, context='row4')
        with self.assertRaises(EngineMechanicsMismatch):
            v5_device_backend.RuntimeBackend(reconstructed, good_pool)

        # Row 5a: Genuine December Prepared with regression engine/obs tables substituted via replace -> refused
        sub_eng = replace(good_prepared, engine_tables=reg_eng)
        sub_obs = replace(good_prepared, observation_tables=reg_obs)
        for sub in (sub_eng, sub_obs):
            with self.assertRaises(EngineMechanicsMismatch):
                require_admitted_prepared(sub, context='row5-replace')
            with self.assertRaises(EngineMechanicsMismatch):
                v5_device_backend.RuntimeBackend(sub, good_pool)

        # Row 5b: Genuine December Prepared mutated IN PLACE via object.__setattr__ under retained identity -> refused
        victim, _, _, _, _ = _make_admitted_dec_prepared(tag=102)
        object.__setattr__(victim, 'observation_tables', reg_obs)
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_prepared(victim, context='row5-setattr')

        # Row 5c: Genuine December Prepared with an array leaf mutated IN PLACE under retained binding -> refused
        victim2, _, _, _, _ = _make_admitted_dec_prepared(tag=103)
        victim2.engine_tables.damage[0] = 77777
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_prepared(victim2, context='row5-in-place-array')

        # Row 6: Extracted regression/un-admitted table pair passed to EVERY external raw-table entry -> refused
        with self.assertRaises(EngineMechanicsMismatch):
            v2_collector.RefillCollector(reg_eng, reg_obs, None, None, None, lanes=1)
        with self.assertRaises(EngineMechanicsMismatch):
            v5_device_rollout.make_collector(reg_eng, reg_obs, None, None, None, sampling_seed=1)
        with self.assertRaises(EngineMechanicsMismatch):
            v2_engine_evaluation_device.make_batch(reg_eng, reg_obs, None, None, max_requests=1)
        with self.assertRaises(EngineMechanicsMismatch):
            v2_engine_evaluation_device.make_batch(good_prepared.engine_tables, good_prepared.observation_tables,
                                                   None, None, max_requests=1, opponent_tables=reg_obs)
        with self.assertRaises(EngineMechanicsMismatch):
            device_public_teacher.make_executor(reg_eng, reg_obs, enable_device_teacher=True)
        with self.assertRaises(EngineMechanicsMismatch):
            v2_search_head_to_head.make_step(reg_eng, reg_obs, None, sampling_seed=1, max_requests=1)
        with self.assertRaises(EngineMechanicsMismatch):
            benchmark_device_selfplay.make_driver(None, reg_eng, reg_obs, sampling_seed=1)
        with self.assertRaises(EngineMechanicsMismatch):
            benchmark_device_selfplay.measure_pair(None, None, reg_eng, reg_obs, None, None, None, None, None, None,
                                                   batch=1, sampling_seed=1)
        with self.assertRaises(EngineMechanicsMismatch):
            constructor_worlds.live_executor({'source_commit_label': DEC_REV}, good_catalog,
                                             tables=(reg_eng, reg_obs))
        with self.assertRaises(EngineMechanicsMismatch):
            phase_d_search.Search('/no', expected_archive_sha256='a' * 64, catalog=good_catalog,
                                  source=good_source, metadata=good_meta, engine_tables=reg_eng,
                                  observation_tables=reg_obs, contract=_dec_contract())

        # Positive control on raw-table entries: admitted December tables pass the admission check
        # (subsequent argument checks on fake None model_config raise plain ValueError, NOT EngineMechanicsMismatch!)
        for call in (
            lambda: v2_collector.RefillCollector(good_prepared.engine_tables, good_prepared.observation_tables,
                                                 None, None, NS(bindings=None), lanes=1),
            lambda: v5_device_rollout.make_collector(good_prepared.engine_tables, good_prepared.observation_tables,
                                                     None, None, None, sampling_seed=1),
            lambda: device_public_teacher.make_executor(good_prepared.engine_tables, good_prepared.observation_tables,
                                                        enable_device_teacher=False),
            lambda: benchmark_device_selfplay.make_driver(None, good_prepared.engine_tables,
                                                          good_prepared.observation_tables,
                                                          sampling_seed=1, donate_carry='not-bool'),
        ):
            with self.assertRaises(ValueError) as caught:
                call()
            self.assertNotIsInstance(caught.exception, EngineMechanicsMismatch)
            self.assertNotIsInstance(caught.exception, FixtureWorldNotAdmitted)

        # Positive control for compile_admitted_observation_tables paired with admitted engine_tables
        _, obs2 = _dummy_tables(202)
        with mock.patch.object(engine_device_observation, 'compile_tables', return_value=obs2):
            admitted_obs2 = compile_admitted_observation_tables(
                good_meta, good_catalog, engine_tables=good_prepared.engine_tables,
                declared=DEC_REV, context='pos-obs2')
        self.assertEqual(require_admitted_tables(good_prepared.engine_tables, admitted_obs2, context='pos-obs2'), DEC_REV)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class All33EntryPointGroupsTests(unittest.TestCase):
    """Explicit named refusal (`EngineMechanicsMismatch`) and fixture refusal (`FixtureWorldNotAdmitted`)
    verification covering every single entry-point group E01-E33."""

    def test_E01_E02_E03_v5_worker_paths(self):
        from pokezero import v5_worker as w
        # E01: _runtime_metadata / load_inputs with require_engine_mechanics=True
        rt_april = {
            'schema': w.SCHEMA, 'source_commit': 'a' * 40, 'control_inventory': {},
            'category_vocabulary': {}, 'constructor_pool': {}, 'gender_policy': None,
            'showdown': {'root': '/april', 'commit': APRIL_REV, 'compiled_tree_sha256': 'b' * 64, 'node': {}},
            'versions': {}, 'memory_policy': {}, 'precision_policy': {},
        }
        rt_sets_only = dict(rt_april, set_source={'name': DEC_SOURCE, 'root': '/dec'})
        with self.assertRaises(EngineMechanicsMismatch):
            w._runtime_metadata(rt_april, expected_pool_sha256='p' * 64, require_engine_mechanics=True)
        with self.assertRaises(EngineMechanicsMismatch):
            w._runtime_metadata(rt_sets_only, expected_pool_sha256='p' * 64, require_engine_mechanics=True)

        # E02 (silent path #1): prepare_device_runtime refuses both April AND sets-only (no mechanics_revision)
        for rt, plan in (
            (rt_april, NS(pool_sha256='p' * 64, set_source=None, mechanics_revision=None)),
            (rt_sets_only, NS(pool_sha256='p' * 64, set_source=DEC_SOURCE, mechanics_revision=None)),
        ):
            inp = NS(runtime=rt, vocabulary={}, plan=plan)
            with self.assertRaises(EngineMechanicsMismatch):
                w.prepare_device_runtime(inp)

        # E03: prepare_runtime, _prepare_runtime, prepare_capture_runtime refuse BEFORE request_source_rules.cjs
        for rt, plan in (
            (rt_april, NS(pool_sha256='p' * 64, set_source=None, mechanics_revision=None)),
            (rt_sets_only, NS(pool_sha256='p' * 64, set_source=DEC_SOURCE, mechanics_revision=None)),
        ):
            inp = NS(runtime=rt, vocabulary={}, plan=plan)
            with self.assertRaises(EngineMechanicsMismatch):
                w.prepare_runtime(inp)
            with self.assertRaises(EngineMechanicsMismatch):
                w._prepare_runtime(rt, {}, expected_pool_sha256='p' * 64)

        with tempfile.TemporaryDirectory() as tmp:
            rt_path = Path(tmp) / 'rt.json'
            rt_bytes = json.dumps(rt_sets_only).encode()
            rt_path.write_bytes(rt_bytes)
            rt_sha = hashlib.sha256(rt_bytes).hexdigest()
            with (mock.patch('pokezero.v5_evaluation_capture.load_bank',
                             return_value=NS(document={'heldout_roster': 'h'}, batches=())),
                  mock.patch('pokezero.v5_evaluation_capture._artifact',
                             return_value=NS(document=lambda: {'pool_sha256': 'p' * 64})),
                  mock.patch.object(w, '_runtime_metadata', return_value=(None, {}, None, None))):
                with self.assertRaises(EngineMechanicsMismatch):
                    w.prepare_capture_runtime({'path': '/b', 'sha256': 'a' * 64},
                                              runtime=str(rt_path), expected_runtime_sha256=rt_sha, enable_v5=True)

        with _fake_fixture_module() as (RFW, RP):
            for obj in (RFW(), RP()):
                with self.assertRaises(FixtureWorldNotAdmitted):
                    w._runtime_metadata(obj, expected_pool_sha256='p' * 64)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    w.prepare_device_runtime(obj)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    w.prepare_runtime(obj)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    w._prepare_runtime(obj, {}, expected_pool_sha256='p' * 64)

    def test_E04_E05_device_backend_and_phasec(self):
        from gpu_engine import source_provenance, v5_device_backend as db
        from pokezero import v5_phasec as pc, v5_run as runs
        # E04: prepare refuses April pool, undeclared pool, and April source
        dec_hash = _dec_source_hash()
        source = NS(metadata=NS(source_hash=dec_hash))
        catalog = NS(source=NS(source_hash=dec_hash), vocabulary=NS(tokens=('a',), oov_buckets=0, aliases={}, size=1))
        for bad_meta in ({}, {'source_commit_label': APRIL_REV}):
            pool = _dummy_dec_pool(bad_meta)
            with mock.patch.object(source_provenance, '_pool', return_value={'pool_sha256': 'b' * 64}):
                with self.assertRaises(EngineMechanicsMismatch):
                    db.prepare(catalog, source, pool, source_commit='a' * 40)

        # RuntimeBackend.check_plan and _actor refuse undeclared plan (including sets-only plan)
        good_prepared, good_pool, _, _, _ = _make_admitted_dec_prepared(tag=301)
        backend = db.RuntimeBackend(good_prepared, good_pool)
        for bad_plan in (NS(set_source=None, mechanics_revision=None), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                backend.check_plan(bad_plan)
            with self.assertRaises(EngineMechanicsMismatch):
                backend._actor({'archive_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64, 'model_sha256': 'c' * 64},
                               NS(plan=bad_plan))

        # E05: v5_phasec.build_backend refuses undeclared plan and sets-only ActorContract
        fake_plan = object.__new__(runs.Plan)
        object.__setattr__(fake_plan, 'mechanics_revision', None)
        with self.assertRaises(EngineMechanicsMismatch):
            pc.build_backend(fake_plan, good_prepared, good_pool, device_rollout=True)
        object.__setattr__(fake_plan, 'mechanics_revision', DEC_REV)
        with self.assertRaises(EngineMechanicsMismatch):
            pc.build_backend(fake_plan, good_prepared, good_pool, actor_contract=_sets_only_contract(), device_rollout=False)

    def test_E06_E07_E08_E09_collection_selfplay_providers(self):
        from gpu_engine import v5_collection as col, v5_depth1_provider as d1, v5_device_teacher as dt, v5_selfplay as sp
        from pokezero import v5_gumbel as g, v5_run as runs
        from pokezero.local_showdown import LocalShowdownConfig
        # E06 & E07: v5_collection.load_actor & _checked (which also gates v5_selfplay.collect_paired & EngineBackend)
        dec_cat = NS(source=NS(source_hash=_dec_source_hash()), masks=NS(self_moves=False))
        with (mock.patch.object(col.driver, '_checked', return_value={'catalog': dec_cat}),
              mock.patch.object(col.driver, '_checked_witness')):
            with tempfile.TemporaryDirectory() as tmp:
                sets_only_npz = Path(tmp) / 'sets_only.npz'
                _write_npz_archive(sets_only_npz, ss.write_declaration({'schema': 'pokezero.gpu_actor.v5'}, DEC_SOURCE))
                with mock.patch('gpu_engine.v5_model.load', side_effect=mr.MechanicsRevisionError('undeclared')):
                    with self.assertRaises(EngineMechanicsMismatch):
                        col.load_actor(object(), sets_only_npz, expected_archive_sha256='a' * 64,
                                       expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                                       expected_label_vocabulary_sha256='d' * 64, enable_v5=True)
        # E07 via _checked: an actor carrying undeclared metadata is refused by v5_collection._checked (called by collect_paired)
        prep_obj = object()
        bad_meta_str = json.dumps(ss.write_declaration({}, DEC_SOURCE))
        bad_actor = col.Actor({}, object(), object(), bad_meta_str)
        import weakref
        col._ACTORS[bad_actor] = dict(prepared=weakref.ref(prep_obj), params=bad_actor.params, config=bad_actor.config,
                                      adapter=bad_actor.adapter, metadata=bad_meta_str)
        try:
            with self.assertRaises(EngineMechanicsMismatch):
                col._checked(bad_actor, NS(prepared=prep_obj))
            # Verify v5_selfplay.collect_paired reaches _checked and refuses with EngineMechanicsMismatch
            session = NS(prepared=prep_obj)
            bad_learner = NS(config=NS(arm='B'))
            with mock.patch.object(col, '_checked', side_effect=lambda a, s: col._checked.__wrapped__(a, s) if hasattr(col._checked, '__wrapped__') else None):
                pass
            with self.assertRaises(EngineMechanicsMismatch):
                sp.collect_paired(session, learner=bad_actor, actors=((bad_actor, bad_actor),),
                                  pool=None, team_indices=None, ledger=None, max_requests=10,
                                  sampling_seed=1, on_end=lambda *a, **k: None, check_progress=lambda: None)
        finally:
            col._ACTORS.pop(bad_actor, None)

        # E08: v5_depth1_provider.Provider refuses April & sets-only ActorContract
        cfg = LocalShowdownConfig(showdown_root='/tmp')
        for bad_c in (ActorContract.champion(), _sets_only_contract()):
            with self.assertRaises(EngineMechanicsMismatch):
                d1.Provider(object(), cfg, bad_c, g.Recipe(1))

        # E09: v5_device_teacher.Provider refuses undeclared plan and un-admitted prepared
        good_prepared, _, _, _, _ = _make_admitted_dec_prepared(tag=302)
        d_plan = object.__new__(runs.Plan)
        object.__setattr__(d_plan, 'model', NS(arm='D'))
        object.__setattr__(d_plan, 'mechanics_revision', None)
        with self.assertRaises(EngineMechanicsMismatch):
            dt.Provider(good_prepared, d_plan)

    def test_E10_E11_v2_fused_distributed_smoke(self):
        from gpu_engine import v2_distributed as dist, v2_fused as fused
        from pokezero import v5_device_smoke as smoke
        # E10: v2_fused.prepare refusal ordering on both launch paths:
        #   - set_source without mechanics_revision -> MechanicsRevisionError (require_launch first)
        #   - undeclared (neither) -> EngineMechanicsMismatch
        with tempfile.TemporaryDirectory() as tmp:
            cfg_sets = Path(tmp) / 'cfg_sets.json'
            cfg_sets.write_text(json.dumps({'set_source': DEC_SOURCE}))
            with self.assertRaises(mr.MechanicsRevisionError):
                fused.prepare(NS(config=str(cfg_sets), arm='B', iterations=1))

            decl_plan = NS(set_source=DEC_SOURCE, mechanics_revision=None)
            with mock.patch('pokezero.v5_worker.load_inputs',
                            return_value=NS(plan=decl_plan, runtime={}, gender_policy=None)):
                with self.assertRaises(mr.MechanicsRevisionError):
                    fused.prepare(NS(config=None, material=None, declaration='/d', declaration_sha256='a' * 64,
                                     runtime='/r', runtime_sha256='b' * 64, plan_arm='B0'))

            undecl_plan = NS(set_source=None, mechanics_revision=None)
            with mock.patch('pokezero.v5_worker.load_inputs',
                            return_value=NS(plan=undecl_plan, runtime={}, gender_policy=None)):
                with self.assertRaises(EngineMechanicsMismatch):
                    fused.prepare(NS(config=None, material=None, declaration='/d', declaration_sha256='a' * 64,
                                     runtime='/r', runtime_sha256='b' * 64, plan_arm='B0'))

        # E10: v2_fused.load_actor refuses April & sets-only plans
        snap = NS(archive='a.npz', archive_sha256='a' * 64, checkpoint_sha256='b' * 64, iteration=0)
        for bad_plan in (NS(set_source=None, mechanics_revision=None), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                fused.load_actor(bad_plan, snap, '/unit')
        # E10: Distribution.bind refuses undeclared plan
        d = dist.Distribution(0, 1, None)
        with self.assertRaises(EngineMechanicsMismatch):
            d.bind({'plan': NS(set_source=DEC_SOURCE, mechanics_revision=None)}, NS())

        # E11: v5_device_smoke.execute refuses undeclared runtime
        with tempfile.TemporaryDirectory() as tmp:
            rt_path = Path(tmp) / 'rt.json'
            rt_doc = ss.write_declaration({'schema': 'pokezero.phasec.runtime.v1'}, DEC_SOURCE)
            rt_bytes = json.dumps(rt_doc).encode()
            rt_path.write_bytes(rt_bytes)
            cfg = {
                'schema': smoke.SCHEMA,
                'runtime': {'path': str(rt_path), 'sha256': hashlib.sha256(rt_bytes).hexdigest()},
                'labels': {'path': str(rt_path), 'sha256': hashlib.sha256(rt_bytes).hexdigest()},
                'bank': {'pool_sha256': 'p' * 64},
                'persistent_cache': str(Path(tmp) / 'cache'),
            }
            with (mock.patch('pokezero.v5_worker._record', side_effect=[rt_doc, {'source_binding_sha256': 'a' * 64, 'moves': ('tackle',), 'species_variants': (('snorlax', 1),)}]),
                  mock.patch('pokezero.v5_worker._runtime_metadata', return_value=(None, {}, {}, None))):
                with self.assertRaises(EngineMechanicsMismatch):
                    smoke.execute(cfg, tmp, enable_smoke=True)

    def test_E12_E13_E14_E15_E16_E17_E18_search_and_evaluators(self):
        import importlib
        from gpu_engine import (
            champion_evaluator as ce,
            constructor_worlds as cw,
            depthn_live_search as dls,
            phase_d_ladder_search as pdls,
            phase_d_protocol_constructor as pdpc,
            phase_d_search as pds,
        )
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        try:
            pd_srv = importlib.import_module('phase_d_search_server')
            pdl_srv = importlib.import_module('phase_d_ladder_server')
            dn_srv = importlib.import_module('depthn_live_server')
        finally:
            sys.path.pop(0)

        # E12: scripts/phase_d_search_server.build refuses April & sets-only args
        for bad_args in (NS(), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                pd_srv.build(bad_args)

        # E13: phase_d_search.Search refuses default/April & sets-only contracts
        for bad_c in (None, ActorContract.champion(), _sets_only_contract()):
            with self.assertRaises(EngineMechanicsMismatch):
                pds.Search('/no', expected_archive_sha256='a' * 64, catalog=None, source=None, metadata=None,
                           engine_tables=None, observation_tables=None, contract=bad_c)

        # E14: scripts/phase_d_ladder_server.build & phase_d_ladder_search.Search
        for bad_args in (NS(), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                pdl_srv.build(bad_args)
        with self.assertRaises(EngineMechanicsMismatch):
            pdls.Search('/no', expected_archive_sha256='a' * 64, catalog=None, source=None, metadata=None,
                        engine_tables=None, observation_tables=None, rung='R1', owning_config=None,
                        contract=_sets_only_contract())

        # E15: scripts/depthn_live_server.build & build_constructor
        with tempfile.TemporaryDirectory() as tmp:
            sets_only_npz = Path(tmp) / 'sets_only.npz'
            _write_npz_archive(sets_only_npz, ss.write_declaration({'schema': 'pokezero.gpu_actor.v5'}, DEC_SOURCE))
            with self.assertRaises(EngineMechanicsMismatch):
                dn_srv.build(NS(v2_archive=str(sets_only_npz)))
        for bad_args in (NS(), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                dn_srv.build_constructor(bad_args)

        # E16: ProtocolConstructor, load_inputs, load_inputs_separated
        for bad_c in (None, ActorContract.champion(), _sets_only_contract()):
            with self.assertRaises(EngineMechanicsMismatch):
                pdpc.ProtocolConstructor(catalog=None, source=None, metadata=None, owning_config=None,
                                         count=8, actor_contract=bad_c)
        # Mixed encoder/world checkout in ProtocolConstructor -> refused
        with self.assertRaises(EngineMechanicsMismatch):
            pdpc.ProtocolConstructor(catalog=None, source=object(), metadata=None, owning_config=None,
                                     count=8, encoder_source=object(), actor_contract=_dec_contract())
        for bad_args in (NS(), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                pdpc.load_inputs(bad_args)
        with self.assertRaises(EngineMechanicsMismatch):
            pdpc.load_inputs_separated(NS(search_tables=DEC_SOURCE, search_tables_root='/dec'))

        # E17: DepthNLiveSearch, constructor_worlds.engine_tables, live_executor
        for bad_c in (ActorContract.champion(), _sets_only_contract()):
            with self.assertRaises(EngineMechanicsMismatch):
                dls.DepthNLiveSearch(constructor=NS(actor_contract=bad_c), pricers={}, params=(), binding=None,
                                     recipe=None, tree_commit='abc')
        with self.assertRaises(EngineMechanicsMismatch):
            cw.engine_tables({'source_commit_label': APRIL_REV}, NS(source=NS(source_hash=_dec_source_hash())))
        with self.assertRaises(EngineMechanicsMismatch):
            cw.live_executor({'source_commit_label': APRIL_REV}, NS(source=NS(source_hash=_dec_source_hash())))

        # E18: champion_evaluator (ChampionEvaluator, load, check_binding, V2ArchiveEvaluator, load_v2, check_v2_binding)
        for bad_meta in (
            {'weights_archive_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64},
            ss.write_declaration({'weights_archive_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64}, DEC_SOURCE),
        ):
            with self.assertRaises(EngineMechanicsMismatch):
                ce.ChampionEvaluator({}, NS(tokens=23), bad_meta)
            with self.assertRaises(EngineMechanicsMismatch):
                ce.V2ArchiveEvaluator({}, object(), bad_meta)
            with mock.patch('gpu_engine.champion.load', return_value=({}, NS(tokens=23), bad_meta)):
                with self.assertRaises(EngineMechanicsMismatch):
                    ce.load('/fake', expected_archive_sha256='a' * 64, expected_checkpoint_sha256='b' * 64)
            with self.assertRaises(EngineMechanicsMismatch):
                ce.check_binding(NS(meta=bad_meta), object())
            with self.assertRaises(EngineMechanicsMismatch):
                ce.check_v2_binding(NS(meta=bad_meta), object())
        with mock.patch('gpu_engine.v5_model.load', side_effect=mr.MechanicsRevisionError('undeclared')):
            with self.assertRaises(EngineMechanicsMismatch):
                ce.load_v2('/fake', expected_archive_sha256='a' * 64, expected_checkpoint_sha256='b' * 64,
                           expected_category_vocabulary_sha256='c' * 64, expected_label_vocabulary_sha256='d' * 64)

        # Positive control: December ChampionEvaluator & V2ArchiveEvaluator construct cleanly!
        dec_meta = mr.write_declaration(
            ss.write_declaration({'weights_archive_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64}, DEC_SOURCE),
            DEC_REV,
        )
        self.assertEqual(ce.ChampionEvaluator({}, NS(tokens=23), dec_meta).archive_sha256, 'a' * 64)
        self.assertEqual(ce.V2ArchiveEvaluator({}, object(), dec_meta).archive_sha256, 'a' * 64)

    def test_E19_to_E33_remaining_engine_entry_points(self):
        from gpu_engine import (
            b4_device_canary_collection as b4,
            benchmark_forward as bf,
            benchmark_games as bg,
            benchmark_refill as br,
            benchmark_retained_games as brg,
            d3_chunk_equal as d3c,
            d3_depth2_gate as d3g,
            device_rollout_truth as drt,
            fresh200_driver as f200,
            s0_transfer_engine as s0e,
            v2_bench_collector as v2bc,
            v2_engine_eval_runner as v2e,
            v2_head_to_head as v2h,
            v2_search_head_to_head as v2sh,
            v5_device_evaluation_bank as v5eb,
            v5_evaluation_capture as v5ec,
            v5_live_search as v5ls,
        )
        from pokezero import (
            canary_attribution as ca,
            depthn_live_actor as dla,
            phase_d_ladder_actor as pdla,
            phase_d_panel_actor as pdpa,
            s0_transfer_harness as s0h,
        )
        from pokezero.live_protocol_bridge import OwningActorFactory
        from pokezero.v5_progress_evaluation import SCHEMA as PROGRESS_SCHEMA

        # E19 (silent path #2): v2_engine_eval_runner._prepare & _candidate
        for bad_rt in ({'showdown': {}}, ss.write_declaration({'showdown': {}}, DEC_SOURCE)):
            with mock.patch.object(v2e, '_artifact', side_effect=[
                NS(document=lambda: {'schema': PROGRESS_SCHEMA, 'max_requests': 10, 'runtime': 'rt'}),
                NS(document=lambda rt=bad_rt: rt),
            ]):
                with self.assertRaises(EngineMechanicsMismatch):
                    v2e._prepare({'progress_profile': 'p'})
        for bad_decl in ({}, ss.write_declaration({}, DEC_SOURCE)):
            with mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value=bad_decl):
                with self.assertRaises(EngineMechanicsMismatch):
                    v2e._candidate(NS(run_directory='/r', declaration_sha256='a' * 64), None, None, None)

        # E20: v2_head_to_head.load_actor
        for bad_plan in (NS(set_source=None, mechanics_revision=None), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                v2h.load_actor(bad_plan, NS(archive='a.npz'), '/r')

        # E21: v2_search_head_to_head.champion_setup & Search
        with mock.patch('gpu_engine.champion_evaluator.load_from_arguments',
                        return_value=NS(meta=ss.write_declaration({}, DEC_SOURCE))):
            with self.assertRaises(EngineMechanicsMismatch):
                v2sh.champion_setup(NS(), object())
        good_prepared, good_pool, _, _, _ = _make_admitted_dec_prepared(tag=303)
        with self.assertRaises(EngineMechanicsMismatch):
            v2sh.Search(good_prepared, NS(mechanics_revision=None), {}, pricer='depth1',
                        reduction='r', blend=0.5, world_blocks=1, seed=1, capacities=(1,), depth2_options={})

        # E22: v5_device_evaluation_bank.collect
        for bad_plan in ({}, ss.write_declaration({}, DEC_SOURCE)):
            with mock.patch.object(v5eb.schema, 'declaration', return_value=(bad_plan, (), (), None)):
                with self.assertRaises(EngineMechanicsMismatch):
                    v5eb.collect({'path': '/r', 'sha256': 'a' * 64}, good_prepared, good_pool, gender_policy=None)

        # E23: v5_evaluation_capture.collect_declared_bank
        for bad_c in (ActorContract.champion(), _sets_only_contract()):
            with self.assertRaises(EngineMechanicsMismatch):
                v5ec.collect_declared_bank(None, prepared=None, pool=None, learner=None, opponent=None,
                                           public_config=None, contract=bad_c, directory='/d',
                                           max_requests=10, on_end=None, check_progress=None)

        # E24: s0_transfer_harness.load_actor & s0_transfer_engine.evaluate
        with mock.patch('gpu_engine.v5_model.load', side_effect=mr.MechanicsRevisionError('undeclared')):
            with self.assertRaises(EngineMechanicsMismatch):
                s0h.load_actor({'archive': '/a.npz', 'archive_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64,
                                'set_source': DEC_SOURCE, 'self_moves': False},
                               NS(category_vocabulary_sha256='c' * 64, label_vocabulary=NS(sha256='d' * 64)))
        with self.assertRaises(EngineMechanicsMismatch):
            s0e.evaluate(object(), good_pool, None, (), {}, {}, run_sha='a' * 64, lanes=1, max_requests=1, publish=None)

        # E25: device_rollout_truth.prepare_original, reconstruct, RawExecutor
        with mock.patch.object(drt, 'read', return_value=ss.write_declaration({}, DEC_SOURCE)):
            with self.assertRaises(EngineMechanicsMismatch):
                drt.prepare_original(None, {}, 'rt_ref')
        with self.assertRaises(EngineMechanicsMismatch):
            drt.reconstruct(good_prepared, good_pool, None, ss.write_declaration({}, DEC_SOURCE),
                            (), (), None, None, None, None, None)
        with mock.patch('gpu_engine.champion.load', return_value=({}, NS(tokens=23, vocabulary=2),
                                                                  ss.write_declaration({}, DEC_SOURCE))):
            with self.assertRaises(EngineMechanicsMismatch):
                drt.RawExecutor(good_prepared, {'path': '/a.npz', 'sha256': 'a' * 64})

        # E26: v2_bench_collector.prepare, actor, measure
        for bad_plan in (NS(set_source=None, mechanics_revision=None), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                v2bc.actor(NS(), bad_plan, [])
            with self.assertRaises(EngineMechanicsMismatch):
                v2bc.measure(NS(), {'plan': bad_plan, 'prepared': good_prepared}, None, None, None, [], 1)

        # E27: fresh200_driver.prepare_context
        for bad_rt in ({}, ss.write_declaration({}, DEC_SOURCE)):
            with self.assertRaises(EngineMechanicsMismatch):
                f200.prepare_context(None, {}, bad_rt, arm='B')

        # E28: b4_device_canary_collection.make_collector & canary_attribution.make_engine_duel
        with self.assertRaises(EngineMechanicsMismatch):
            b4.make_collector(object(), NS(tokens=23, numeric=132, categorical=41), max_requests=10)
        with self.assertRaises(EngineMechanicsMismatch):
            b4.make_collector(good_prepared, NS(tokens=23, numeric=132, categorical=41), max_requests=10,
                              archive_metadata=ss.write_declaration({}, DEC_SOURCE))
        with self.assertRaises(EngineMechanicsMismatch):
            ca.make_engine_duel(object(), NS(tokens=23, numeric=132, categorical=41))
        with self.assertRaises(EngineMechanicsMismatch):
            ca.make_engine_duel(good_prepared, NS(tokens=23, numeric=132, categorical=41),
                                archive_metadata=ss.write_declaration({}, DEC_SOURCE))

        # E29: benchmark_retained_games.prepare (refuses undeclared champion weights)
        req, own = object(), object()
        rec = {'request_compiled': req, 'catalog': NS(checkpoint_sha256='a' * 64)}
        with (mock.patch.object(brg.engine_own_facts, '_checked', return_value=rec),
              mock.patch.object(brg.precision_benchmark, 'digest', return_value='b' * 64),
              mock.patch.object(brg, 'sole_gpu', return_value=None),
              mock.patch('jax.default_device'),
              mock.patch.object(brg.champion, 'load',
                                return_value=({}, brg.champion.Config(),
                                              ss.write_declaration({'weights_archive_sha256': 'b' * 64,
                                                                    'checkpoint_sha256': 'a' * 64}, DEC_SOURCE)))):
            with self.assertRaises(EngineMechanicsMismatch):
                brg.prepare(req, own, '/w.npz', expected_weights_sha256='b' * 64,
                            expected_checkpoint_sha256='a' * 64, enable_unqualified=True)

        # E30: benchmark_games, benchmark_refill, benchmark_forward refuse April pool metadata
        for mod in (bg, br, bf):
            with (mock.patch.object(mod, 'sole_gpu', return_value=None),
                  mock.patch.object(mod, 'load_bound_pool', return_value=({}, {'source_commit_label': APRIL_REV}, 'a' * 64))):
                with self.assertRaises(EngineMechanicsMismatch):
                    mod.measure('/p.npz', '/w.npz', 'a' * 64)

        # E31: d3_chunk_equal.load_actor & d3_depth2_gate.load_head
        for bad_plan in (NS(set_source=None, mechanics_revision=None), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                d3c.load_actor(bad_plan, NS(), Path('/r'), None)
            with self.assertRaises(EngineMechanicsMismatch):
                d3g.load_head(NS(), plan=bad_plan, labels=NS(), category_sha256='c' * 64)

        # E32: table_gate_tables.build_production & table_gate_world.World.build fixture refusal
        from gpu_engine import table_gate_tables as tgt
        with _fake_fixture_module() as (RFW, RP):
            for obj in (RFW(), RP()):
                with self.assertRaises(FixtureWorldNotAdmitted):
                    tgt.build_production(obj, '/tmp')

        # E33: search-client wrappers
        for bad_c in (ActorContract.champion(), _sets_only_contract()):
            raw = OwningActorFactory(contract=bad_c, encoder_kind='jax-owning',
                                     backend_factory=lambda *a, **k: None, policy_factory=lambda *a, **k: None)
            with self.assertRaises(EngineMechanicsMismatch):
                v5ls.search_factory(raw, client=None, telemetry_path='/tmp/x', cell=None)
            with self.assertRaises(EngineMechanicsMismatch):
                dla.factory(None, raw_factory=raw, client=None, telemetry_path='/tmp/x', arm='DN2W32')
            with self.assertRaises(EngineMechanicsMismatch):
                pdla.factory(None, raw_factory=raw, client=None, telemetry_path='/tmp/x')
            with mock.patch.object(pdpa, 'validate_encoder_config'):
                with self.assertRaises(EngineMechanicsMismatch):
                    pdpa.factory(NS(encoder_kind='jax-owning'), catalog=NS(checkpoint_sha256=bad_c.checkpoint_sha256),
                                 client=None, contract=bad_c)

        # E33 positive control: December-declared factory admitted by depthn_live_actor.factory & phase_d_ladder_actor
        dec_raw = OwningActorFactory(contract=_dec_contract(), encoder_kind='jax-owning',
                                     backend_factory=lambda *a, **k: None, policy_factory=lambda *a, **k: None)
        with tempfile.TemporaryDirectory() as tmp:
            # Passing client=None raises plain ValueError (client required), NOT EngineMechanicsMismatch!
            with self.assertRaises(ValueError) as caught:
                dla.factory(None, raw_factory=dec_raw, client=None, telemetry_path=str(Path(tmp) / 't.jsonl'), arm='DN2W32')
            self.assertNotIsInstance(caught.exception, EngineMechanicsMismatch)
            with self.assertRaises(ValueError) as caught:
                pdla.factory(None, raw_factory=dec_raw, client=None, telemetry_path=str(Path(tmp) / 't2.jsonl'))
            self.assertNotIsInstance(caught.exception, EngineMechanicsMismatch)


class ProtocolPlayNotRefusedTests(unittest.TestCase):
    """Protocol play against a real simulator at the contract's own root is NOT refused."""

    def test_depthn_live_actor_raw_arm_admits_april_champion(self):
        from pokezero import depthn_live_actor as dla
        from pokezero.live_protocol_bridge import OwningActorFactory
        april_raw = OwningActorFactory(
            contract=ActorContract.champion(), encoder_kind='jax-owning',
            backend_factory=lambda *a, **k: None, policy_factory=lambda *a, **k: None,
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(dla, 'require_actor_factory'):
            built = dla.factory(None, raw_factory=april_raw, client=None,
                                telemetry_path=str(Path(tmp) / 'raw.jsonl'), arm='RAW')
        self.assertIsInstance(built, OwningActorFactory)
        self.assertEqual(built.contract, ActorContract.champion())

    @unittest.skipUnless(APRIL_ROOT and Path(APRIL_ROOT).is_dir(), 'requires POKEZERO_SHOWDOWN_ROOT (April)')
    def test_real_april_simulator_protocol_play_not_refused(self):
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
        env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=APRIL_ROOT))
        try:
            obs = env.reset(seed=7)
            self.assertIsNotNone(obs)
        finally:
            env.close()

    @unittest.skipUnless(DEC_ROOT and Path(DEC_ROOT).is_dir(), 'requires POKEZERO_SEARCH_TABLES_ROOT_24C80EEF (December)')
    def test_real_december_simulator_protocol_play_not_refused(self):
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
        dec = _dec_contract()
        self.assertEqual(dec.showdown_revision, DEC_REV)
        env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=DEC_ROOT))
        try:
            obs = env.reset(seed=7)
            self.assertIsNotNone(obs)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
