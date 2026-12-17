"""Tests for the GPU-engine-side mechanics contract guard and positive ordinary admission.

Covers:
1. Core guard API (`gpu_engine/mechanics_guard.py`), rule 9 / rule 9b / rule 8d / rule 2b /
   no-allow-parameter checks.
2. Refusal by name (`EngineMechanicsMismatch`) at all 33 entry-point groups (E01-E33), including
   both April undeclared contracts/archives AND the required mixed case
   (`ActorContract.for_set_source('sets-24c80eef')` with no mechanics revision, and an archive
   carrying `set_source='sets-24c80eef'` with no `mechanics_revision` key).
3. Exact-type refusal (`FixtureWorldNotAdmitted`) of `RegressionFixtureWorld` and
   `RegressionPrepared` from `gpu_engine.table_gate_fixture` BEFORE reading any revision at all
   33 groups and all raw-table entries (placeholder fixture module test).
4. Positive ordinary admission and the 7-row containment matrix (reconstructed `Prepared`,
   substituted/mutated tables under retained binding including cross-Prepared substitution and
   nested bool/int/float type distinction, extracted raw table pairs at every external raw-table
   entry, and matching independently admitted December preparation positive control).
5. Protocol play against a real simulator at the contract's own root is NOT refused.
"""
from __future__ import annotations

from collections import UserString, namedtuple
from contextlib import contextmanager
from dataclasses import replace
import functools
import hashlib
import importlib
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
import weakref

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
    require_engine_mechanics_revision,
    require_factory_engine_mechanics,
    require_metadata_engine_mechanics,
    require_pool_engine_mechanics,
)
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import mechanics_revision as mr, set_source as ss
from pokezero.live_protocol_actor import ActorContract, CHAMPION_SHOWDOWN_REVISION

HAS_JAX = importlib.util.find_spec('jax') is not None
REPO = Path(__file__).resolve().parents[1]
HAS_SCRIPTS = (REPO / 'scripts' / 'phase_d_search_server.py').is_file()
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


@functools.lru_cache(maxsize=1)
def _real_december_sources():
    """Load the real registered December Gen3RandbatSource and compile its real public_belief.SourceTables
    from POKEZERO_ENGINE_SHOWDOWN_ROOT / POKEZERO_SEARCH_TABLES_ROOT_24C80EEF."""
    root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
    if not root or not Path(root).is_dir():
        raise RuntimeError(
            'POKEZERO_ENGINE_SHOWDOWN_ROOT (or POKEZERO_SEARCH_TABLES_ROOT_24C80EEF) is required to '
            'authenticate real registered December belief sources')
    from gpu_engine import public_belief
    raw = ss.load_source(DEC_SOURCE, root)
    compiled = public_belief.compile_source(raw)
    return raw, compiled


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


_ReqFeatures = namedtuple('ReqFeatures', ('switch_legality',), defaults=('request',))


_DummyEng = namedtuple('DummyEngineTables', ('damage', 'version'))
_DummyObs = namedtuple('DummyObsTables', ('belief', 'weights', 'features'))


def _dummy_tables(tag: int):
    return (
        _DummyEng(np.array([tag, tag + 1], dtype=np.int32), tag),
        _DummyObs(np.array([tag * 2, tag * 3], dtype=np.float32), (tag,), _ReqFeatures()),
    )


def _dummy_dec_pool(meta: dict):
    class _Pool:
        def __init__(self, m):
            self._m = dict(m)
            self.arrays = {'species': np.zeros((2, 6), dtype=np.int32)}

        def metadata(self):
            return dict(self._m)

    return _Pool(meta)


def _minimal_v5_model_and_bindings():
    from gpu_engine import v2_collector, v5_device_rollout as rollout
    from pokezero.v5_contract import LabelVocabulary
    from pokezero.v5_model import V5ModelConfig
    labels = LabelVocabulary('a' * 64, ('tackle',), (('snorlax', 1),))
    model = V5ModelConfig(2, 'c' * 64, labels, arm='B', width=16, layers=1,
                          attention_heads=4, expert_width=16, value_hidden=(16, 16))
    bindings = rollout.Bindings('c' * 64, labels, 'd' * 64, ('e' * 64, 'f' * 64), (True, False), '0' * 64)
    roster = v2_collector.Roster(
        v2_collector.RosterArrays(None, None, None, np.array([1], np.int32), np.array([1], np.uint32),
                                  np.array([[True, False]]), np.array([0], np.int32),
                                  np.array([0], np.int32), np.array([1], np.int32)),
        bindings, ('e' * 64, 'f' * 64), ((0, 1),), np.array([0], np.int32),
        np.array([1], np.int32), np.array([1], np.int64), np.array([[0, 1]], np.int32),
        np.array([[True, False]]),
    )
    return model, labels, bindings, roster


def _make_admitted_dec_prepared(tag: int = 100):
    """Build a genuine, ordinarily admitted December Prepared over the real registered December belief source."""
    from gpu_engine import engine_device_observation, source_provenance, transition, v5_device_backend
    raw_src, compiled_src = _real_december_sources()
    eng, obs = _dummy_tables(tag)
    meta = {'source_commit_label': DEC_REV, 'mechanics_revision': DEC_REV, 'tag': tag}
    pool = _dummy_dec_pool(meta)
    vocab = NS(tokens=('pad', 'a'), oov_buckets=1, aliases={}, size=2)
    catalog = NS(source=compiled_src, vocabulary=vocab, masks=NS(self_moves=False, switch_legality='request'))
    with (mock.patch.object(source_provenance, '_pool', return_value={'pool_sha256': 'b' * 64}),
          mock.patch.object(transition, 'tables_from_metadata', return_value=eng),
          mock.patch.object(engine_device_observation, 'compile_tables', return_value=obs),
          mock.patch('pokezero.v5_phasec.category_binding', return_value='c' * 64)):
        prepared = v5_device_backend.prepare(catalog, raw_src, pool, source_commit='a' * 40,
                                             mechanics_revision=DEC_REV)
    return prepared, pool, catalog, raw_src, meta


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

        # Subclass overriding identity & require_set_source_fields -> refused by exact type (rule 9b)
        class ForgedContract(ActorContract):
            def require_set_source_fields(self):
                return None

            def identity(self):
                return dict(ActorContract.identity(dec))

        forged = object.__new__(ForgedContract)
        for k, v in dec.__dict__.items():
            object.__setattr__(forged, k, v)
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
            ('belief_set_source_hash', ActorContract.champion().belief_set_source_hash),
        ):
            mutated = _dec_contract()
            object.__setattr__(mutated, field_name, bad_val)
            with self.subTest(mutated=field_name, value=bad_val), self.assertRaises(EngineMechanicsMismatch):
                require_contract_engine_mechanics(mutated, context='unit')

        # Factory wrapper refuses April and sets-only contracts via require_factory_engine_mechanics
        for bad_c in (ActorContract.champion(), _sets_only_contract()):
            with self.assertRaises(EngineMechanicsMismatch):
                require_factory_engine_mechanics(NS(contract=bad_c), context='unit')
        self.assertEqual(require_factory_engine_mechanics(NS(contract=dec), context='unit'), DEC_REV)

    def test_require_metadata_and_pool_mechanics_including_required_case_and_rule2b(self):
        self.assertEqual(require_metadata_engine_mechanics({'mechanics_revision': DEC_REV}, context='unit'), DEC_REV)
        # REQUIRED CASE: set_source present, NO mechanics_revision key -> refused by name
        sets_only_meta = ss.write_declaration({}, DEC_SOURCE)
        for label, bad in (
            ('empty', {}),
            ('sets-24c80eef without mechanics_revision', sets_only_meta),
            ('explicit None', {'mechanics_revision': None}),
            ('April revision', {'mechanics_revision': APRIL_REV}),
            ('UserString', {'mechanics_revision': UserString(DEC_REV)}),
            ('bool', {'mechanics_revision': True}),
            ('float', {'mechanics_revision': 1.0}),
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

        # Rule 2b: nested bool vs int vs float produce distinct table content digests
        d_int = mg._table_content_digest({'nested': {'x': 1}}, context='2b')
        d_bool = mg._table_content_digest({'nested': {'x': True}}, context='2b')
        d_float = mg._table_content_digest({'nested': {'x': 1.0}}, context='2b')
        self.assertEqual(len({d_int, d_bool, d_float}), 3)

    def test_unregistered_nonempty_source_hash_refused_by_helper_and_both_builders(self):
        """Finding 2: name_of_source_hash returns None for an unknown non-empty hash;
        require_engine_belief_source, compile_admitted_tables, and compile_admitted_observation_tables
        must all refuse it with EngineMechanicsMismatch."""
        from typing import NamedTuple
        from gpu_engine import engine_device_observation, transition
        from gpu_engine.mechanics_guard import (
            compile_admitted_observation_tables,
            compile_admitted_tables,
            require_engine_belief_source,
        )

        class _Eng(NamedTuple):
            tag: int

        class _Obs(NamedTuple):
            tag: int
            features: object = _ReqFeatures()

        dec_meta = {'source_commit_label': DEC_REV}
        ss.write_declaration(dec_meta, DEC_SOURCE)
        mr.write_declaration(dec_meta, DEC_REV)
        _, compiled_src = _real_december_sources()
        dec_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))
        with (mock.patch.object(transition, 'tables_from_metadata', return_value=_Eng(202)),
              mock.patch.object(engine_device_observation, 'compile_tables', return_value=_Obs(202))):
            admitted_eng, _ = compile_admitted_tables(dec_meta, dec_cat, declared=DEC_REV, context='f2-setup')

        for bad_hash in ('unregistered', 'a' * 64, 'probe-custom-0123456789abcdef'):
            bad_src = NS(metadata=NS(source_hash=bad_hash), source_hash=bad_hash)
            bad_cat = NS(source=bad_src)
            with self.subTest(source_hash=bad_hash):
                with self.assertRaises(EngineMechanicsMismatch):
                    require_engine_belief_source(bad_src, context='f2-helper')
                with (mock.patch.object(transition, 'tables_from_metadata',
                                        side_effect=AssertionError('must refuse before compiling')),
                      self.assertRaises(EngineMechanicsMismatch)):
                    compile_admitted_tables(dec_meta, bad_cat, source=bad_src, declared=DEC_REV, context='f2-both')
                with (mock.patch.object(engine_device_observation, 'compile_tables',
                                        side_effect=AssertionError('must refuse before compiling')),
                      self.assertRaises(EngineMechanicsMismatch)):
                    compile_admitted_observation_tables(
                        dec_meta, bad_cat, engine_tables=admitted_eng, declared=DEC_REV, context='f2-obs')

    def test_known_hash_wrong_content_refused_by_helper_and_both_builders(self):
        """Item 2A: a registered source_hash copied onto different variant content, tampered compiled
        device predicate arrays, or a mutated Gen3RandbatSource must be refused by
        require_engine_belief_source and BOTH authorized builders (compile_admitted_tables and
        compile_admitted_observation_tables)."""
        from typing import NamedTuple
        import jax.numpy as jnp
        from gpu_engine import engine_device_observation, transition
        from gpu_engine.mechanics_guard import (
            compile_admitted_observation_tables,
            compile_admitted_tables,
            require_engine_belief_source,
        )
        from test_gpu_engine_v4_encoder import V4EncoderTests

        class _Eng(NamedTuple):
            tag: int

        class _Obs(NamedTuple):
            tag: int
            features: object = _ReqFeatures()

        raw_dec, compiled_dec = _real_december_sources()
        dec_meta = {'source_commit_label': DEC_REV, 'pool_seed': 2026}
        ss.write_declaration(dec_meta, DEC_SOURCE)
        mr.write_declaration(dec_meta, DEC_REV)
        good_cat = NS(source=compiled_dec, masks=NS(switch_legality='request'))
        with (mock.patch.object(transition, 'tables_from_metadata', return_value=_Eng(2026)),
              mock.patch.object(engine_device_observation, 'compile_tables', return_value=_Obs(2026))):
            admitted_eng, _ = compile_admitted_tables(dec_meta, good_cat, source=raw_dec, declared=DEC_REV, context='2a-ok')

        V4EncoderTests.setUpClass()
        relabelled_compiled = replace(V4EncoderTests().source, source_hash=compiled_dec.source_hash)
        bad_preds = compiled_dec.device.predicates.at[1, 1, 0].set(compiled_dec.device.predicates[1, 1, 0] ^ jnp.uint32(1))
        tampered_device_compiled = replace(compiled_dec, device=compiled_dec.device._replace(predicates=bad_preds))
        duck_stub = NS(source_hash=compiled_dec.source_hash)

        for label, bad_compiled in (
            ('relabelled-authored-SourceTables', relabelled_compiled),
            ('tampered-device-predicates', tampered_device_compiled),
            ('duck-typed-stub', duck_stub),
        ):
            bad_cat = NS(source=bad_compiled)
            with self.subTest(case=label):
                with self.assertRaises(EngineMechanicsMismatch):
                    require_engine_belief_source(bad_compiled, context='2a-helper')
                with (mock.patch.object(transition, 'tables_from_metadata',
                                        side_effect=AssertionError('must refuse before compiling')),
                      self.assertRaises(EngineMechanicsMismatch)):
                    compile_admitted_tables(dec_meta, bad_cat, declared=DEC_REV, context='2a-both')
                with (mock.patch.object(engine_device_observation, 'compile_tables',
                                        side_effect=AssertionError('must refuse before compiling')),
                      self.assertRaises(EngineMechanicsMismatch)):
                    compile_admitted_observation_tables(
                        dec_meta, bad_cat, engine_tables=admitted_eng, declared=DEC_REV, context='2a-obs')

        first_key = next(iter(raw_dec.universes))
        altered_universes = {k: v for k, v in raw_dec.universes.items() if k != first_key}
        mutated_raw = replace(raw_dec, universes=altered_universes)
        self.assertEqual(mutated_raw.metadata.source_hash, raw_dec.metadata.source_hash)
        with self.assertRaises(EngineMechanicsMismatch):
            require_engine_belief_source(mutated_raw, context='2a-raw-helper')
        with (mock.patch.object(transition, 'tables_from_metadata',
                                side_effect=AssertionError('must refuse before compiling')),
              self.assertRaises(EngineMechanicsMismatch)):
            compile_admitted_tables(dec_meta, good_cat, source=mutated_raw, declared=DEC_REV, context='2a-raw-both')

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
            try:
                refuse_regression_fixture_world(SubWorld(), context='unit')
            except FixtureWorldNotAdmitted as exc:
                self.fail(f'subclass must not trigger exact-type FixtureWorldNotAdmitted: {exc}')
            with self.assertRaises(EngineMechanicsMismatch):
                require_contract_engine_mechanics(SubWorld(), context='unit')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ArchiveAndPositiveAdmissionContainmentTests(unittest.TestCase):
    """Tests archive_mechanics_revision, load_engine_v5_model, and all 7 rows of the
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
            # load_engine_v5_model checks archive_mechanics_revision and refuses with EngineMechanicsMismatch.
            with mock.patch.object(v5_model, 'load', side_effect=ss.SetSourceError('wrong set source')):
                try:
                    load_engine_v5_model(sets_only_npz, context='unit', expected_set_source=None)
                except EngineMechanicsMismatch:
                    pass
                except ss.SetSourceError as exc:
                    self.fail(f'expected EngineMechanicsMismatch for sets-only archive, got SetSourceError: {exc}')
                else:
                    self.fail('expected EngineMechanicsMismatch for sets-only archive')
            with mock.patch.object(v5_model, 'load', side_effect=mr.MechanicsRevisionError('wrong mech')):
                with self.assertRaises(EngineMechanicsMismatch):
                    load_engine_v5_model(sets_only_npz, context='unit', expected_set_source=DEC_SOURCE)
            with mock.patch.object(v5_model, 'load', return_value=({}, object(), ss.write_declaration({}, DEC_SOURCE))):
                with self.assertRaises(EngineMechanicsMismatch):
                    load_engine_v5_model(sets_only_npz, context='unit', expected_set_source=DEC_SOURCE)
            dec_meta = mr.write_declaration(ss.write_declaration({}, DEC_SOURCE), DEC_REV)
            with mock.patch.object(v5_model, 'load', return_value=({'w': 1}, 'cfg', dec_meta)):
                _, _, m = load_engine_v5_model(sets_only_npz, context='unit', expected_set_source=DEC_SOURCE)
            self.assertEqual(m['mechanics_revision'], DEC_REV)

    def test_seven_row_containment_matrix(self):
        """Seven-row containment matrix covering positive ordinary admission and raw-table entries."""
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
        model, labels, bindings, roster = _minimal_v5_model_and_bindings()

        # Row 7 (Positive control): matching independently admitted December Prepared + tables
        good_prepared, good_pool, good_catalog, good_source, good_meta = _make_admitted_dec_prepared(tag=101)
        self.assertEqual(require_admitted_prepared(good_prepared, context='pos'), DEC_REV)
        self.assertEqual(
            require_admitted_tables(good_prepared.engine_tables, good_prepared.observation_tables, context='pos'),
            DEC_REV,
        )
        # Rule 8d: Prepared carries NO admitted/verdict attribute of its own.
        self.assertFalse(hasattr(good_prepared, 'admitted'))
        self.assertFalse(hasattr(good_prepared, 'mechanics_admitted'))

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
                    v2_collector.RefillCollector(obj, good_prepared.observation_tables, model, labels, roster, lanes=1)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v5_device_rollout.make_collector(obj, good_prepared.observation_tables, model, labels, bindings, sampling_seed=1)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v2_engine_evaluation_device.make_batch(obj, good_prepared.observation_tables, model, None, max_requests=1)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    device_public_teacher.make_executor(obj, good_prepared.observation_tables, enable_device_teacher=True)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v2_search_head_to_head.make_step(obj, good_prepared.observation_tables, model, sampling_seed=1, max_requests=1)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    benchmark_device_selfplay.make_driver(model, obj, good_prepared.observation_tables, sampling_seed=1)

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
        for sub in (replace(good_prepared, engine_tables=reg_eng), replace(good_prepared, observation_tables=reg_obs)):
            with self.assertRaises(EngineMechanicsMismatch):
                require_admitted_prepared(sub, context='row5-replace')
            with self.assertRaises(EngineMechanicsMismatch):
                v5_device_backend.RuntimeBackend(sub, good_pool)

        # Row 5b: Genuine December Prepared mutated IN PLACE via object.__setattr__ under retained identity -> refused
        victim, _, _, _, _ = _make_admitted_dec_prepared(tag=102)
        object.__setattr__(victim, 'observation_tables', reg_obs)
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_prepared(victim, context='row5-setattr')

        # Row 5c: Cross-Prepared substitution (tables from ANOTHER admitted December Prepared swapped in place
        # under retained binding) -> STILL refused by record.engine_digest / record.observation_digest!
        victim_cross, _, _, _, _ = _make_admitted_dec_prepared(tag=104)
        other_dec, _, _, _, _ = _make_admitted_dec_prepared(tag=105)
        object.__setattr__(victim_cross, 'engine_tables', other_dec.engine_tables)
        object.__setattr__(victim_cross, 'observation_tables', other_dec.observation_tables)
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_prepared(victim_cross, context='row5-cross-prepared')

        # Row 5d: Genuine December Prepared with an array leaf mutated IN PLACE under retained binding -> refused
        victim2, _, _, _, _ = _make_admitted_dec_prepared(tag=103)
        victim2.engine_tables.damage[0] = 77777
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_prepared(victim2, context='row5-in-place-array')

        # Row 6: Extracted regression/un-admitted table pair passed to EVERY external raw-table entry -> refused
        with self.assertRaises(EngineMechanicsMismatch):
            v2_collector.RefillCollector(reg_eng, reg_obs, model, labels, roster, lanes=1)
        with self.assertRaises(EngineMechanicsMismatch):
            v5_device_rollout.make_collector(reg_eng, reg_obs, model, labels, bindings, sampling_seed=1)
        with self.assertRaises(EngineMechanicsMismatch):
            v2_engine_evaluation_device.make_batch(reg_eng, reg_obs, model, None, max_requests=1)
        with self.assertRaises(EngineMechanicsMismatch):
            v2_engine_evaluation_device.make_batch(good_prepared.engine_tables, good_prepared.observation_tables,
                                                   model, None, max_requests=1, opponent_tables=reg_obs)
        with self.assertRaises(EngineMechanicsMismatch):
            device_public_teacher.make_executor(reg_eng, reg_obs, enable_device_teacher=True)
        with self.assertRaises(EngineMechanicsMismatch):
            v2_search_head_to_head.make_step(reg_eng, reg_obs, model, sampling_seed=1, max_requests=1)
        with self.assertRaises(EngineMechanicsMismatch):
            benchmark_device_selfplay.make_driver(model, reg_eng, reg_obs, sampling_seed=1)
        with self.assertRaises(EngineMechanicsMismatch):
            benchmark_device_selfplay.measure_pair(None, model, reg_eng, reg_obs, None, None, None, None, None, None,
                                                   batch=1, sampling_seed=1)
        with self.assertRaises(EngineMechanicsMismatch):
            constructor_worlds.live_executor({'source_commit_label': DEC_REV}, good_catalog,
                                             tables=(reg_eng, reg_obs))
        with self.assertRaises(EngineMechanicsMismatch):
            phase_d_search.Search('/no', expected_archive_sha256='a' * 64, catalog=good_catalog,
                                  source=good_source, metadata=good_meta, engine_tables=reg_eng,
                                  observation_tables=reg_obs, contract=_dec_contract())

        # Raw-table entries: admitted December ('request') tables pass require_admitted_tables;
        # unmigrated execution-view factories refuse by name at require_execution_view, while
        # the three migrated request-view factories succeed cleanly.
        with self.assertRaisesRegex(EngineMechanicsMismatch,
                                    "device_public_teacher\\.make_executor:.*refuses player-view \\('request'\\) tables"):
            device_public_teacher.make_executor(good_prepared.engine_tables, good_prepared.observation_tables,
                                                enable_device_teacher=True)
        with self.assertRaisesRegex(EngineMechanicsMismatch,
                                    "v2_search_head_to_head\\.make_step:.*refuses player-view \\('request'\\) tables"):
            v2_search_head_to_head.make_step(good_prepared.engine_tables, good_prepared.observation_tables,
                                             model, sampling_seed=1, max_requests=10)
        with self.assertRaisesRegex(EngineMechanicsMismatch,
                                    "benchmark_device_selfplay\\.make_driver:.*refuses player-view \\('request'\\) tables"):
            benchmark_device_selfplay.make_driver(model, good_prepared.engine_tables,
                                                  good_prepared.observation_tables, sampling_seed=1)
        col_fn = v5_device_rollout.make_collector(good_prepared.engine_tables, good_prepared.observation_tables,
                                                  model, labels, bindings, sampling_seed=1)
        self.assertTrue(callable(col_fn))
        ev_fn = v2_engine_evaluation_device.make_batch(good_prepared.engine_tables, good_prepared.observation_tables,
                                                       model, None, max_requests=10)
        self.assertTrue(callable(ev_fn))
        # RefillCollector reaches its post-admission layout check without raising EngineMechanicsMismatch
        rc = v2_collector.RefillCollector(good_prepared.engine_tables, good_prepared.observation_tables,
                                          model, labels, roster, lanes=1, min_lanes=1)
        self.assertIs(rc.engine_tables, good_prepared.engine_tables)

        # Positive control for compile_admitted_observation_tables paired with admitted engine_tables
        _, obs2 = _dummy_tables(202)
        with mock.patch.object(engine_device_observation, 'compile_tables', return_value=obs2):
            admitted_obs2 = compile_admitted_observation_tables(
                good_meta, good_catalog, engine_tables=good_prepared.engine_tables,
                declared=DEC_REV, context='pos-obs2')
        self.assertEqual(require_admitted_tables(good_prepared.engine_tables, admitted_obs2, context='pos-obs2'), DEC_REV)

    def test_scalar_and_length_one_vector_table_digests_differ_both_ways(self):
        """Finding 3: a rank-0 scalar () and a rank-1 length-1 vector (1,) must never collide
        in _table_content_digest, require_admitted_tables, or require_admitted_prepared."""
        from typing import NamedTuple
        import numpy as np
        from gpu_engine import engine_device_observation, transition
        from gpu_engine.mechanics_guard import _table_content_digest, compile_admitted_tables, require_admitted_tables

        class _Arr(NamedTuple):
            leaf: object
            features: object = _ReqFeatures()

        dec_meta = {'source_commit_label': DEC_REV, 'pool_seed': 303}
        ss.write_declaration(dec_meta, DEC_SOURCE)
        mr.write_declaration(dec_meta, DEC_REV)
        _, compiled_src = _real_december_sources()
        dec_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))

        scalar = np.array(7, dtype=np.int32)          # shape ()
        vec1 = np.array([7], dtype=np.int32)          # shape (1,)
        self.assertEqual(scalar.shape, ())
        self.assertEqual(vec1.shape, (1,))
        self.assertNotEqual(
            _table_content_digest(_Arr(scalar), context='f3-s'),
            _table_content_digest(_Arr(vec1), context='f3-v'),
        )

        # Direction 1: admitted scalar () replaced with length-1 vector (1,) -> refused
        with (mock.patch.object(transition, 'tables_from_metadata', return_value=_Arr(scalar)),
              mock.patch.object(engine_device_observation, 'compile_tables', return_value=_Arr(np.bool_(True)))):
            eng_s, obs_s = compile_admitted_tables(dec_meta, dec_cat, declared=DEC_REV, context='f3-d1')
        self.assertEqual(require_admitted_tables(eng_s, obs_s, context='f3-d1-ok'), DEC_REV)
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_tables(_Arr(vec1), obs_s, context='f3-d1-eng')
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_tables(eng_s, _Arr(np.array([True], dtype=np.bool_)), context='f3-d1-obs')

        # Direction 2: admitted length-1 vector (1,) replaced with scalar () -> refused
        with (mock.patch.object(transition, 'tables_from_metadata', return_value=_Arr(vec1)),
              mock.patch.object(engine_device_observation, 'compile_tables',
                                return_value=_Arr(np.array([False], dtype=np.bool_)))):
            eng_v, obs_v = compile_admitted_tables(dec_meta, dec_cat, declared=DEC_REV, context='f3-d2')
        self.assertEqual(require_admitted_tables(eng_v, obs_v, context='f3-d2-ok'), DEC_REV)
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_tables(_Arr(scalar), obs_v, context='f3-d2-eng')
        with self.assertRaises(EngineMechanicsMismatch):
            require_admitted_tables(eng_v, _Arr(np.bool_(False)), context='f3-d2-obs')

    def test_second_legitimate_build_does_not_overwrite_first_metadata_admission(self):
        """Finding 4: admitting build B with the same engine content digest under different metadata
        must preserve build A's (engine_digest, metadata_sha256, revision) association."""
        from typing import NamedTuple
        from gpu_engine import engine_device_observation, transition
        from gpu_engine.mechanics_guard import compile_admitted_observation_tables, compile_admitted_tables

        class _Eng(NamedTuple):
            tag: int

        class _Obs(NamedTuple):
            tag: int
            features: object = _ReqFeatures()

        meta_a = {'source_commit_label': DEC_REV, 'pool_seed': 401, 'team_count': 24}
        meta_b = {'source_commit_label': DEC_REV, 'pool_seed': 402, 'team_count': 600}
        for m in (meta_a, meta_b):
            ss.write_declaration(m, DEC_SOURCE)
            mr.write_declaration(m, DEC_REV)
        _, compiled_src = _real_december_sources()
        dec_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))

        with (mock.patch.object(transition, 'tables_from_metadata', side_effect=[_Eng(400), _Eng(400)]),
              mock.patch.object(engine_device_observation, 'compile_tables', side_effect=[_Obs(401), _Obs(402)])):
            eng_a, _ = compile_admitted_tables(meta_a, dec_cat, declared=DEC_REV, context='f4-a')
            eng_b, _ = compile_admitted_tables(meta_b, dec_cat, declared=DEC_REV, context='f4-b')

        with mock.patch.object(engine_device_observation, 'compile_tables', side_effect=[_Obs(403), _Obs(404)]):
            obs_a2 = compile_admitted_observation_tables(
                meta_a, dec_cat, engine_tables=eng_a, declared=DEC_REV, context='f4-a2')
            obs_b2 = compile_admitted_observation_tables(
                meta_b, dec_cat, engine_tables=eng_b, declared=DEC_REV, context='f4-b2')
        self.assertEqual(require_admitted_tables(eng_a, obs_a2, context='f4-check-a'), DEC_REV)
        self.assertEqual(require_admitted_tables(eng_b, obs_b2, context='f4-check-b'), DEC_REV)

    def test_same_engine_same_pair_different_metadata_builds_both_stay_admitted(self):
        """Item 2B restart/rebuild check: two legitimate Prepared builds producing the EXACT SAME
        engine_digest AND the EXACT SAME observation_digest under different December metadata must
        both remain admitted without overwriting each other."""
        from gpu_engine import engine_device_observation, source_provenance, transition, v5_device_backend
        raw_src, compiled_src = _real_december_sources()
        eng_same, obs_same = _dummy_tables(450)
        vocab = NS(tokens=('pad', 'a'), oov_buckets=1, aliases={}, size=2)
        cat = NS(source=compiled_src, vocabulary=vocab, masks=NS(self_moves=False, switch_legality='request'))
        meta_a = {'source_commit_label': DEC_REV, 'pool_seed': 451, 'team_count': 24}
        meta_b = {'source_commit_label': DEC_REV, 'pool_seed': 452, 'team_count': 600}
        for m in (meta_a, meta_b):
            ss.write_declaration(m, DEC_SOURCE)
            mr.write_declaration(m, DEC_REV)
        with (mock.patch.object(source_provenance, '_pool', side_effect=[{'pool_sha256': '1' * 64}, {'pool_sha256': '2' * 64}]),
              mock.patch.object(transition, 'tables_from_metadata', side_effect=[eng_same, eng_same]),
              mock.patch.object(engine_device_observation, 'compile_tables', side_effect=[obs_same, obs_same]),
              mock.patch('pokezero.v5_phasec.category_binding', return_value='c' * 64)):
            prep_a = v5_device_backend.prepare(cat, raw_src, _dummy_dec_pool(meta_a),
                                               source_commit='a' * 40, mechanics_revision=DEC_REV)
            prep_b = v5_device_backend.prepare(cat, raw_src, _dummy_dec_pool(meta_b),
                                               source_commit='b' * 40, mechanics_revision=DEC_REV)
        self.assertEqual(require_admitted_prepared(prep_a, context='same-pair-a'), DEC_REV)
        self.assertEqual(require_admitted_prepared(prep_b, context='same-pair-b'), DEC_REV)
        with mock.patch.object(engine_device_observation, 'compile_tables', side_effect=[obs_same, obs_same]):
            oa = compile_admitted_observation_tables(meta_a, cat, engine_tables=prep_a.engine_tables,
                                                     declared=DEC_REV, context='same-pair-obs-a')
            ob = compile_admitted_observation_tables(meta_b, cat, engine_tables=prep_b.engine_tables,
                                                     declared=DEC_REV, context='same-pair-obs-b')
        self.assertEqual(require_admitted_tables(prep_a.engine_tables, oa, context='same-pair-raw-a'), DEC_REV)
        self.assertEqual(require_admitted_tables(prep_b.engine_tables, ob, context='same-pair-raw-b'), DEC_REV)

    def test_rewrapped_prepared_different_or_same_metadata_refused_and_no_separate_registration(self):
        """Item 2B: assembly and registration of Prepared are inseparable (no importable
        _register_admitted_prepared helper); rewrapping a valid Prepared with either different
        December metadata OR the SAME metadata with different pool_sha256, category_sha256, or
        source_commit is refused by require_admitted_prepared and RuntimeBackend."""
        from gpu_engine import v5_device_backend
        from gpu_engine.mechanics_guard import _canonical_sha256
        self.assertFalse(hasattr(mg, '_register_admitted_prepared'))

        good_prepared, good_pool, _, _, good_meta = _make_admitted_dec_prepared(tag=601)
        other_meta = {'source_commit_label': DEC_REV, 'pool_seed': 602, 'team_count': 999}
        ss.write_declaration(other_meta, DEC_SOURCE)
        mr.write_declaration(other_meta, DEC_REV)
        other_binding = dict(
            source_commit='0' * 40,
            public_source_sha256=good_prepared.source.metadata.source_hash,
            pool_metadata_sha256=_canonical_sha256(other_meta),
        )
        same_meta_other_commit = dict(
            source_commit='f' * 40,
            public_source_sha256=good_prepared.source.metadata.source_hash,
            pool_metadata_sha256=_canonical_sha256(good_meta),
        )
        rewraps = (
            ('different-metadata', replace(
                good_prepared,
                metadata_json=json.dumps(other_meta, sort_keys=True),
                source_binding_json=json.dumps(other_binding, sort_keys=True, separators=(',', ':')),
            )),
            ('same-metadata-different-pool', replace(good_prepared, pool_sha256='f' * 64)),
            ('same-metadata-different-category', replace(good_prepared, category_sha256='e' * 64)),
            ('same-metadata-different-source-commit', replace(
                good_prepared,
                source_binding_json=json.dumps(same_meta_other_commit, sort_keys=True, separators=(',', ':')),
            )),
        )
        for label, bad_prep in rewraps:
            with self.subTest(case=label):
                with self.assertRaises(EngineMechanicsMismatch):
                    require_admitted_prepared(bad_prep, context=f'2b-{label}')
                with self.assertRaises(EngineMechanicsMismatch):
                    v5_device_backend.RuntimeBackend(bad_prep, good_pool)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class All33EntryPointGroupsTests(unittest.TestCase):
    """Explicit named refusal (`EngineMechanicsMismatch`) and fixture refusal (`FixtureWorldNotAdmitted`)
    verification covering every single entry-point group E01-E33."""

    def test_E01_E02_E03_v5_worker_paths(self):
        from gpu_engine import public_belief, source_provenance, v4_encoder, v5_device_backend
        from pokezero import dex, randbat, v5_worker as w
        # E01: _runtime_metadata with require_engine_mechanics=True
        rt_april = {
            'schema': w.SCHEMA, 'source_commit': 'a' * 40, 'control_inventory': {},
            'category_vocabulary': {}, 'constructor_pool': {'path': '/p.npz', 'sha256': 'p' * 64},
            'gender_policy': None,
            'showdown': {'root': '/april', 'commit': APRIL_REV, 'compiled_tree_sha256': 'b' * 64,
                         'node': {'path': '/usr/bin/node', 'sha256': 'n' * 64}},
            'versions': {}, 'memory_policy': {}, 'precision_policy': {},
        }
        rt_sets_only = dict(rt_april, set_source={'name': DEC_SOURCE, 'root': '/dec'})
        with self.assertRaises(EngineMechanicsMismatch):
            w._runtime_metadata(rt_april, expected_pool_sha256='p' * 64, require_engine_mechanics=True)
        with self.assertRaises(EngineMechanicsMismatch):
            w._runtime_metadata(rt_sets_only, expected_pool_sha256='p' * 64, require_engine_mechanics=True)

        # E02 (silent path #1): prepare_device_runtime refuses April AND sets-only (with downstream mocked
        # so guard removal returns cleanly and fails assertRaises by assertion, never downstream error).
        fake_vocab = {'tokens': ['pad', 'a'], 'oov_buckets': 1, 'aliases': {}}
        fake_pool = _dummy_dec_pool({'compiled_tree': {'sha256': 'b' * 64}, 'source_commit_label': APRIL_REV})
        april_hash = ActorContract.champion().belief_set_source_hash
        with (mock.patch.object(w, 'declared_tables', return_value=None),
              mock.patch.object(randbat, 'load_gen3_randbat_source_cached',
                                return_value=NS(metadata=NS(source_hash=april_hash))),
              mock.patch.object(dex, 'load_showdown_dex_cached', return_value=object()),
              mock.patch.object(public_belief, 'compile_source', return_value=object()),
              mock.patch.object(v4_encoder, 'compile_encoder', return_value=object()),
              mock.patch.object(source_provenance, 'load_constructor_pool', return_value=fake_pool),
              mock.patch.object(source_provenance, '_pool', return_value={'pool_sha256': 'p' * 64}),
              mock.patch.object(v5_device_backend, 'prepare', return_value=object())):
            inp_april = NS(runtime=rt_april, vocabulary=fake_vocab,
                           plan=NS(pool_sha256='p' * 64, set_source=None, mechanics_revision=None,
                                   self_moves=False, set_posterior_law=None))
            with self.assertRaises(EngineMechanicsMismatch):
                w.prepare_device_runtime(inp_april)
        inp_sets = NS(runtime=rt_sets_only, vocabulary=fake_vocab,
                      plan=NS(pool_sha256='p' * 64, set_source=DEC_SOURCE, mechanics_revision=None,
                              self_moves=False, set_posterior_law=None))
        with self.assertRaises(EngineMechanicsMismatch):
            w.prepare_device_runtime(inp_sets)

        # E03: prepare_runtime, _prepare_runtime, prepare_capture_runtime refuse BEFORE request_source_rules.cjs
        for rt, plan in (
            (rt_april, NS(pool_sha256='p' * 64, set_source=None, mechanics_revision=None)),
            (rt_sets_only, NS(pool_sha256='p' * 64, set_source=DEC_SOURCE, mechanics_revision=None)),
        ):
            inp = NS(runtime=rt, vocabulary=fake_vocab, plan=plan)
            with self.assertRaises(EngineMechanicsMismatch):
                w.prepare_runtime(inp)
        # Mock downstream of _prepare_runtime so removing the guard returns a sentinel and fails by assertion.
        with (mock.patch.object(randbat, 'load_gen3_randbat_source_cached',
                                side_effect=AssertionError('should refuse before loading source'))):
            try:
                w._prepare_runtime(rt_april, fake_vocab, expected_pool_sha256='p' * 64)
            except EngineMechanicsMismatch:
                pass
            else:
                self.fail('expected EngineMechanicsMismatch from _prepare_runtime')
        with self.assertRaises(EngineMechanicsMismatch):
            w._prepare_runtime(rt_sets_only, fake_vocab, expected_pool_sha256='p' * 64)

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
        raw_src, compiled_src = _real_december_sources()
        source = raw_src
        catalog = NS(source=compiled_src, vocabulary=NS(tokens=('a',), oov_buckets=0, aliases={}, size=1))
        for bad_meta in ({}, {'source_commit_label': APRIL_REV}):
            pool = _dummy_dec_pool(bad_meta)
            with mock.patch.object(source_provenance, '_pool', return_value={'pool_sha256': 'b' * 64}):
                with self.assertRaises(EngineMechanicsMismatch):
                    db.prepare(catalog, source, pool, source_commit='a' * 40)

        good_prepared, good_pool, _, _, _ = _make_admitted_dec_prepared(tag=301)
        backend = db.RuntimeBackend(good_prepared, good_pool)
        for bad_plan in (NS(set_source=None, mechanics_revision=None), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
            with self.assertRaises(EngineMechanicsMismatch):
                backend.check_plan(bad_plan)
            with self.assertRaises(EngineMechanicsMismatch):
                backend._actor({'archive_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64, 'model_sha256': 'c' * 64},
                               NS(plan=bad_plan))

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
        _, compiled_src = _real_december_sources()
        dec_cat = NS(source=compiled_src, masks=NS(self_moves=False, switch_legality='request'))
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

        class _Prep:
            pass
        prep_obj = _Prep()
        bad_meta_str = json.dumps(ss.write_declaration({}, DEC_SOURCE))
        bad_actor = col.Actor({}, NS(arm='B'), object(), bad_meta_str)
        col._ACTORS[bad_actor] = dict(prepared=weakref.ref(prep_obj), params=bad_actor.params, config=bad_actor.config,
                                      adapter=bad_actor.adapter, metadata=bad_meta_str)
        try:
            with self.assertRaises(EngineMechanicsMismatch):
                col._checked(bad_actor, NS(prepared=prep_obj))
            with self.assertRaises(EngineMechanicsMismatch):
                sp.collect_paired(NS(prepared=prep_obj), learner=bad_actor, actors=((bad_actor, bad_actor),),
                                  pool=None, team_indices=None, ledger=None, max_requests=10,
                                  sampling_seed=1, on_end=lambda *a, **k: None, check_progress=lambda: None)
        finally:
            col._ACTORS.pop(bad_actor, None)

        # E08: v5_depth1_provider.Provider refuses April & sets-only ActorContract (mock downstream _checked
        # so removing the guard returns/fails cleanly by assertion!)
        cfg = LocalShowdownConfig(showdown_root='/tmp')
        for bad_c in (ActorContract.champion(), _sets_only_contract()):
            with mock.patch.object(col.driver, '_checked',
                                   side_effect=AssertionError('should refuse contract before driver._checked')):
                with self.assertRaises(EngineMechanicsMismatch):
                    d1.Provider(prep_obj, cfg, bad_c, g.Recipe(1))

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
        model, _, _, _ = _minimal_v5_model_and_bindings()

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

        # E10: v2_fused.load_actor refuses April & sets-only plans BEFORE calling load_engine_v5_model
        snap = NS(archive='a.npz', archive_sha256='a' * 64, checkpoint_sha256='b' * 64, iteration=0)
        for bad_plan in (
            NS(model=model, self_moves=False, set_posterior_law=None, set_source=None, mechanics_revision=None),
            NS(model=model, self_moves=False, set_posterior_law=None, set_source=DEC_SOURCE, mechanics_revision=None),
        ):
            with mock.patch('gpu_engine.mechanics_guard.load_engine_v5_model',
                            side_effect=AssertionError('load_actor must refuse plan before load_engine_v5_model')):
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
            cache_dir = str(Path(tmp) / 'cache')
            cfg = {
                'schema': smoke.SCHEMA,
                'runtime': {'path': str(rt_path), 'sha256': hashlib.sha256(rt_bytes).hexdigest()},
                'labels': {'path': str(rt_path), 'sha256': hashlib.sha256(rt_bytes).hexdigest()},
                'bank': {'pool_sha256': 'p' * 64},
                'persistent_cache': cache_dir,
            }
            with (mock.patch.dict(os.environ, {'JAX_COMPILATION_CACHE_DIR': cache_dir}),
                  mock.patch('pokezero.v5_worker._record',
                             side_effect=[rt_doc, {'source_binding_sha256': 'a' * 64, 'moves': ('tackle',),
                                                   'species_variants': (('snorlax', 1),)}]),
                  mock.patch('pokezero.v5_worker._runtime_metadata', return_value=(None, {}, {}, None))):
                with self.assertRaises(EngineMechanicsMismatch):
                    smoke.execute(cfg, tmp, enable_smoke=True)

    def test_E12_E13_E14_E15_E16_E17_E18_search_and_evaluators(self):
        from gpu_engine import (
            champion_evaluator as ce,
            constructor_worlds as cw,
            depthn_live_search as dls,
            phase_d_ladder_search as pdls,
            phase_d_protocol_constructor as pdpc,
            phase_d_search as pds,
        )

        # Optional scripts/ checks when running from a full repository checkout containing scripts/
        if HAS_SCRIPTS:
            sys.path.insert(0, str(REPO / 'scripts'))
            try:
                pd_srv = importlib.import_module('phase_d_search_server')
                pdl_srv = importlib.import_module('phase_d_ladder_server')
                dn_srv = importlib.import_module('depthn_live_server')
            finally:
                sys.path.pop(0)
            for bad_args in (NS(), NS(set_source=DEC_SOURCE, mechanics_revision=None)):
                with self.assertRaises(EngineMechanicsMismatch):
                    pd_srv.build(bad_args)
                with self.assertRaises(EngineMechanicsMismatch):
                    pdl_srv.build(bad_args)
                with self.assertRaises(EngineMechanicsMismatch):
                    dn_srv.build_constructor(bad_args)
            with tempfile.TemporaryDirectory() as tmp:
                sets_only_npz = Path(tmp) / 'sets_only.npz'
                _write_npz_archive(sets_only_npz, ss.write_declaration({'schema': 'pokezero.gpu_actor.v5'}, DEC_SOURCE))
                with self.assertRaises(EngineMechanicsMismatch):
                    dn_srv.build(NS(v2_archive=str(sets_only_npz)))

        # E13: phase_d_search.Search refuses default/April & sets-only contracts
        for bad_c in (None, ActorContract.champion(), _sets_only_contract()):
            with self.assertRaises(EngineMechanicsMismatch):
                pds.Search('/no', expected_archive_sha256='a' * 64, catalog=None, source=None, metadata=None,
                           engine_tables=None, observation_tables=None, contract=bad_c)

        # E14: phase_d_ladder_search.Search
        with self.assertRaises(EngineMechanicsMismatch):
            pdls.Search('/no', expected_archive_sha256='a' * 64, catalog=None, source=None, metadata=None,
                        engine_tables=None, observation_tables=None, rung='R1', owning_config=None,
                        contract=_sets_only_contract())

        # E16: ProtocolConstructor, load_inputs, load_inputs_separated
        for bad_c in (None, ActorContract.champion(), _sets_only_contract()):
            with mock.patch.object(pdpc.protocol, 'admit_search_tables',
                                   side_effect=AssertionError('ProtocolConstructor must refuse contract first')):
                with self.assertRaises(EngineMechanicsMismatch):
                    pdpc.ProtocolConstructor(catalog=None, source=None, metadata=None, owning_config=None,
                                             count=8, actor_contract=bad_c)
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
            table_gate_tables as tgt,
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
        for bad_rt in (
            {'showdown': {'node': 'n'}},
            {'showdown': {'node': 'n'}, 'set_source': {'name': DEC_SOURCE, 'root': '/dec'}},
        ):
            with mock.patch.object(v2e, '_artifact', side_effect=[
                NS(document=lambda: {'schema': PROGRESS_SCHEMA, 'max_requests': 10, 'runtime': 'rt'}),
                NS(document=lambda rt=bad_rt: rt),
                AssertionError('_prepare must refuse runtime before reading node artifact'),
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

        # E22: v5_device_evaluation_bank.collect + schema.declaration accepts optional December keys
        from pokezero import v5_device_evaluation_bank as v5eb_schema
        for bad_plan in ({}, ss.write_declaration({}, DEC_SOURCE)):
            with mock.patch.object(v5eb.schema, 'declaration', return_value=(bad_plan, (), (), None)):
                with self.assertRaises(EngineMechanicsMismatch):
                    v5eb.collect({'path': '/r', 'sha256': 'a' * 64}, good_prepared, good_pool, gender_policy=None)
        # Verify schema.declaration permits optional set_source/set_source_sha256/mechanics_revision keys
        # (reaches source_commit check rather than refusing the optional keys) and refuses unsupported pairing.
        base_doc = {
            'schema': v5eb_schema.DECLARATION, 'role': 'NONTRAINING_EVALUATION',
            'stop_rule': v5eb_schema.STOP_RULE, 'source_commit': 'not-a-commit',
            'source_sha256': 'a' * 64, 'pool_sha256': 'b' * 64, 'category_vocabulary_sha256': 'c' * 64,
            'category_count': 2, 'label_vocabulary': {}, 'actors': [], 'batches': [],
            'max_requests': 1024, 'output_directory': '/out', 'training_roster_index': {},
            'cost_recipe_seed': 1, 'cost_selectors': [],
        }
        dec_doc = mr.write_declaration(ss.write_declaration(dict(base_doc), DEC_SOURCE), DEC_REV)
        with mock.patch.object(v5eb_schema, 'read_artifact', return_value=dec_doc):
            with self.assertRaisesRegex(ValueError, 'exact frozen device source required'):
                v5eb_schema.declaration({'path': '/r', 'sha256': 'a' * 64})
        bad_pair_doc = mr.write_declaration(dict(base_doc), DEC_REV)
        with mock.patch.object(v5eb_schema, 'read_artifact', return_value=bad_pair_doc):
            with self.assertRaises(mr.MechanicsRevisionError):
                v5eb_schema.declaration({'path': '/r', 'sha256': 'a' * 64})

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

        # E26: v2_bench_collector.actor & measure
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

        # E32: table_gate_tables.build_production fixture refusal
        with _fake_fixture_module() as (RFW, RP):
            for obj in (RFW(), RP()):
                with self.assertRaises(FixtureWorldNotAdmitted):
                    tgt.build_production(obj, '/tmp')

        # E33: search-client wrappers (with valid Client for depthn_live_actor so removing the guard returns
        # and fails assertRaises by assertion cleanly!)
        fake_client = object.__new__(dla.Client)
        object.__setattr__(fake_client, 'rung', 'DN2W16')
        object.__setattr__(fake_client, 'ladder_timer', False)
        with tempfile.TemporaryDirectory() as tmp:
            for idx, bad_c in enumerate((ActorContract.champion(), _sets_only_contract())):
                raw = OwningActorFactory(contract=bad_c, encoder_kind='jax-owning',
                                         backend_factory=lambda *a, **k: None, policy_factory=lambda *a, **k: None)
                with self.assertRaises(EngineMechanicsMismatch):
                    v5ls.search_factory(raw, client=None, telemetry_path=str(Path(tmp) / f'v5-{idx}.jsonl'), cell=None)
                with mock.patch.object(dla, 'require_actor_factory', side_effect=lambda c, f: f):
                    with self.assertRaises(EngineMechanicsMismatch):
                        dla.factory(None, raw_factory=raw, client=fake_client,
                                    telemetry_path=str(Path(tmp) / f'dn-{idx}.jsonl'), arm='DN2W16')
                with self.assertRaises(EngineMechanicsMismatch):
                    pdla.factory(None, raw_factory=raw, client=None, telemetry_path=str(Path(tmp) / f'pd-{idx}.jsonl'))
                with mock.patch.object(pdpa, 'validate_encoder_config'):
                    with self.assertRaises(EngineMechanicsMismatch):
                        pdpa.factory(NS(encoder_kind='jax-owning'), catalog=NS(checkpoint_sha256=bad_c.checkpoint_sha256),
                                     client=None, contract=bad_c)

            # E33 positive control: December-declared factory admitted by depthn_live_actor.factory & phase_d_ladder_actor
            dec_raw = OwningActorFactory(contract=_dec_contract(), encoder_kind='jax-owning',
                                         backend_factory=lambda *a, **k: None, policy_factory=lambda *a, **k: None)
            with mock.patch.object(dla, 'require_actor_factory', side_effect=lambda c, f: f):
                built = dla.factory(None, raw_factory=dec_raw, client=fake_client,
                                    telemetry_path=str(Path(tmp) / 'dn-dec.jsonl'), arm='DN2W16')
            self.assertEqual(built.contract, _dec_contract())
            with self.assertRaises(ValueError) as caught:
                pdla.factory(None, raw_factory=dec_raw, client=None, telemetry_path=str(Path(tmp) / 'pd-dec.jsonl'))
            self.assertNotIsInstance(caught.exception, EngineMechanicsMismatch)


class ContractSimulatorRevisionReplayTests(unittest.TestCase):
    """Contract-bearing Python actor and real-simulator entry points bind contract.showdown_revision
    to the env/checkout's derived simulator revision (April-on-April and December-on-December
    admitted; April-on-December, December-on-April, and missing/unregistered revisions refused
    with SimulatorRevisionError; dual-revision Sleep Talk/Pressure parity through PythonBackend)."""

    _declared_dec_cache = None

    @classmethod
    def _declared_dec_inputs(cls, contract: ActorContract):
        """Real (SetSourceTables, VerifiedCheckout, root) for a declared December reader when
        DeclaredSourceConfig is present on this tree, cached across the class."""
        if cls._declared_dec_cache is None:
            import hashlib
            import shutil
            import subprocess
            from pokezero.declared_binding import verify_mechanics_checkout
            root = (os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
                    or os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF'))
            if not root or not Path(root).is_dir():
                raise unittest.SkipTest('needs the verified December checkout (POKEZERO_ENGINE_SHOWDOWN_ROOT)')
            tables = ss.load(DEC_SOURCE, set_source_root=root, mechanics_root=root)
            node = str(Path(shutil.which('node')).resolve(strict=True))
            script = REPO / 'gpu_engine' / 'gender_policy.cjs'
            code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
            tree = json.loads(subprocess.check_output([node, '-e', code, str(script), str(Path(root) / 'dist')],
                                                      text=True))
            runtime = dict(showdown=dict(root=str(Path(root).resolve()), commit=contract.showdown_revision,
                                         compiled_tree_sha256=tree['sha256'],
                                         node=dict(path=node, sha256=hashlib.sha256(Path(node).read_bytes()).hexdigest())))
            checkout = verify_mechanics_checkout(runtime, contract, context='test_engine_mechanics_guard')
            cls._declared_dec_cache = (tables, checkout, root)
        return cls._declared_dec_cache

    @classmethod
    def _build_python_backend_config(cls, contract: ActorContract, *, root: str, vocab):
        from pokezero import local_showdown
        from pokezero.observation import ObservationFeatureMasks
        from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
        masks = contract.encoder_masks()
        masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
        if contract.set_source is not None:
            tables, checkout, dec_root = cls._declared_dec_inputs(contract)
            return local_showdown.DeclaredSourceConfig(
                showdown_root=dec_root,
                observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                category_vocab=tables.category_vocabulary,
                feature_masks=ObservationFeatureMasks(**masks),
                set_belief_source=True,
                set_source=contract.set_source,
                set_source_tables=tables,
                mechanics_checkout=checkout,
            )
        return local_showdown.LocalShowdownConfig(
            showdown_root=root,
            observation_spec=V4_REPLAY_OBSERVATION_SPEC,
            category_vocab=vocab,
            feature_masks=ObservationFeatureMasks(**masks),
            set_belief_source=True,
        )

    def test_require_contract_simulator_revision_helper_and_rule9b(self):
        from pokezero.belief import SimulatorRevisionError
        from pokezero.live_protocol_actor import require_contract_simulator_revision
        april = ActorContract.champion()
        dec = _dec_contract()

        # Matching pairs admitted
        with mock.patch('pokezero.local_showdown.checkout_simulator_revision', return_value=APRIL_REV):
            self.assertEqual(require_contract_simulator_revision(april, showdown_root='/april', context='u'), APRIL_REV)
        with mock.patch('pokezero.local_showdown.checkout_simulator_revision', return_value=DEC_REV):
            self.assertEqual(require_contract_simulator_revision(dec, showdown_root='/dec', context='u'), DEC_REV)

        # Cross-revision & missing checkout revision refused
        with mock.patch('pokezero.local_showdown.checkout_simulator_revision', return_value=DEC_REV):
            with self.assertRaises(SimulatorRevisionError):
                require_contract_simulator_revision(april, showdown_root='/dec', context='u')
        with mock.patch('pokezero.local_showdown.checkout_simulator_revision', return_value=APRIL_REV):
            with self.assertRaises(SimulatorRevisionError):
                require_contract_simulator_revision(dec, showdown_root='/april', context='u')
        for bad_rev in (None, OTHER_REV, UserString(DEC_REV)):
            with mock.patch('pokezero.local_showdown.checkout_simulator_revision', return_value=bad_rev):
                with self.assertRaises(SimulatorRevisionError):
                    require_contract_simulator_revision(dec, showdown_root='/x', context='u')

        # Env with drifted belief-engine revision refused
        drifted_env = NS(_simulator_revision=DEC_REV, _belief_engine=NS(simulator_revision=APRIL_REV))
        with self.assertRaises(SimulatorRevisionError):
            require_contract_simulator_revision(dec, env=drifted_env, context='u')

        # Rule 9b: ActorContract subclass refused
        class SubContract(ActorContract):
            pass
        sub = object.__new__(SubContract)
        for k, v in dec.__dict__.items():
            object.__setattr__(sub, k, v)
        with mock.patch('pokezero.local_showdown.checkout_simulator_revision', return_value=DEC_REV):
            with self.assertRaises(SimulatorRevisionError):
                require_contract_simulator_revision(sub, showdown_root='/dec', context='u')

    def test_python_backend_cross_revision_refusal_and_matching_admission(self):
        from pokezero import local_showdown
        from pokezero.belief import SimulatorRevisionError
        from pokezero.live_protocol_actor import PythonBackend
        april = ActorContract.champion()
        dec = _dec_contract()
        april_vocab = NS(tokens=('pad',), oov_buckets=0, aliases={}, size=april.categorical_vocab_size)
        dec_vocab = NS(tokens=('pad',), oov_buckets=0, aliases={}, size=dec.categorical_vocab_size)
        april_src = NS(metadata=NS(source_hash=april.belief_set_source_hash))
        dec_src = NS(metadata=NS(source_hash=dec.belief_set_source_hash))

        def _make(contract, vocab, src, checkout_rev):
            cfg = self._build_python_backend_config(contract, root='/sim', vocab=vocab)
            if isinstance(cfg, local_showdown.DeclaredSourceConfig):
                with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=checkout_rev):
                    return PythonBackend(contract, config=cfg, battle_id='b1', owner='p1', stream_id=0)
            with (mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value=contract.category_vocab_sha256),
                  mock.patch.object(local_showdown, 'load_gen3_randbat_source_cached', return_value=src),
                  mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=checkout_rev)):
                return PythonBackend(contract, config=cfg, battle_id='b1', owner='p1', stream_id=0)

        # Matching pairs admitted and ledger bound to exact revision
        with self.subTest(case='matching_april'):
            pb_april = _make(april, april_vocab, april_src, APRIL_REV)
            self.assertEqual(pb_april.env._simulator_revision, APRIL_REV)
            self.assertEqual(pb_april.env._belief_engine.simulator_revision, APRIL_REV)
        with self.subTest(case='matching_december'):
            pb_dec = _make(dec, dec_vocab, dec_src, DEC_REV)
            self.assertEqual(pb_dec.env._simulator_revision, DEC_REV)
            self.assertEqual(pb_dec.env._belief_engine.simulator_revision, DEC_REV)

        # Cross-revision & missing-revision pairs refused (isolated with subTest so no case can mask another)
        with self.subTest(case='april_contract_dec_checkout'):
            with self.assertRaises(SimulatorRevisionError) as caught:
                _make(april, april_vocab, april_src, DEC_REV)
            self.assertIn(APRIL_REV, str(caught.exception))
            self.assertIn(DEC_REV, str(caught.exception))

        with self.subTest(case='dec_contract_april_checkout'):
            with self.assertRaises(local_showdown.LocalShowdownError) as caught:
                _make(dec, dec_vocab, dec_src, APRIL_REV)
            self.assertIn('SIMULATOR_REVISION_UNVERIFIED', str(caught.exception))
            self.assertIn(APRIL_REV, str(caught.exception))
            self.assertIn(DEC_REV, str(caught.exception))

        with self.subTest(case='april_contract_missing_revision'):
            with self.assertRaises(local_showdown.LocalShowdownError) as caught:
                _make(april, april_vocab, april_src, None)
            self.assertIn('SIMULATOR_REVISION_UNREADABLE', str(caught.exception))

        with self.subTest(case='dec_contract_plain_local_config'):
            from pokezero.observation import ObservationFeatureMasks
            from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
            masks = dec.encoder_masks()
            masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
            plain_cfg = local_showdown.LocalShowdownConfig(
                showdown_root='/sim', observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                category_vocab=dec_vocab, feature_masks=ObservationFeatureMasks(**masks),
                set_belief_source=True,
            )
            with self.assertRaises(ss.SetSourceError):
                PythonBackend(dec, config=plain_cfg, battle_id='b1', owner='p1', stream_id=0)

    def test_python_backend_dual_revision_sleep_talk_pressure_parity(self):
        """Replay the Sleep Talk/Pressure fixture through PythonBackend under both April and
        December contracts and verify the belief ledger matches each revision's golden."""
        from pokezero import local_showdown
        from pokezero.live_protocol_actor import PythonBackend

        fixture_dir = REPO / 'tests' / 'fixtures' / 'belief_revision'
        transcript = [
            line for line in (fixture_dir / 'transcript.txt').read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        golden_april = json.loads((fixture_dir / 'golden_april.json').read_text(encoding='utf-8'))['ledger']
        golden_dec = json.loads((fixture_dir / 'golden_december.json').read_text(encoding='utf-8'))['ledger']

        def _replay_through_python_backend(contract: ActorContract, revision: str):
            vocab = NS(tokens=('pad',), oov_buckets=0, aliases={}, size=contract.categorical_vocab_size)
            src = NS(metadata=NS(source_hash=contract.belief_set_source_hash), summarize=lambda **kw: None)
            cfg = self._build_python_backend_config(contract, root=f'/sim-{revision[:8]}', vocab=vocab)
            if isinstance(cfg, local_showdown.DeclaredSourceConfig):
                pb = PythonBackend(contract, config=cfg, battle_id='st-pressure', owner='p1', stream_id=0)
                self.assertEqual(pb.env._simulator_revision, revision)
                self.assertEqual(pb.env._belief_engine.simulator_revision, revision)
                pb.ingest(transcript)
                return pb.env._belief_engine.snapshot()
            with (mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value=contract.category_vocab_sha256),
                  mock.patch.object(local_showdown, 'load_gen3_randbat_source_cached', return_value=src),
                  mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=revision)):
                pb = PythonBackend(contract, config=cfg, battle_id='st-pressure', owner='p1', stream_id=0)
                # Assert ledger revision BEFORE feeding the revision-dependent transcript.
                self.assertEqual(pb.env._simulator_revision, revision)
                self.assertEqual(pb.env._belief_engine.simulator_revision, revision)
                pb.ingest(transcript)
                return pb.env._belief_engine.snapshot()

        snap_april = _replay_through_python_backend(ActorContract.champion(), APRIL_REV)
        snap_dec = _replay_through_python_backend(_dec_contract(), DEC_REV)

        def _snorlax_uses(snap):
            for mon in snap.side('p2'):
                if mon.species == 'Snorlax':
                    return dict(mon.move_uses)
            self.fail('Snorlax missing from p2 belief snapshot')

        april_uses = _snorlax_uses(snap_april)
        dec_uses = _snorlax_uses(snap_dec)
        golden_april_uses = dict(next(m for m in golden_april['sides']['p2'] if m['species'] == 'Snorlax')['move_uses'])
        golden_dec_uses = dict(next(m for m in golden_dec['sides']['p2'] if m['species'] == 'Snorlax')['move_uses'])

        self.assertEqual(april_uses['sleeptalk'], 2)
        self.assertEqual(dec_uses['sleeptalk'], 3)
        self.assertEqual(april_uses, golden_april_uses)
        self.assertEqual(dec_uses, golden_dec_uses)

    def test_contract_bearing_entry_points_cross_revision_refusal(self):
        """Verify every remaining contract-bearing real-simulator entry point refuses
        April-on-December and December-on-April with SimulatorRevisionError."""
        from pokezero import (
            canary_attribution as ca,
            depthn_live_actor as dla,
            live_protocol_runtime as lpr,
            local_showdown,
            s0_transfer_harness as s0h,
            v5_foulplay as v5fp,
            v5_python_collection as v5pc,
            v5_teacher_public_root as tpr,
        )
        from pokezero.belief import SimulatorRevisionError
        from pokezero.live_protocol_bridge import OwningActorFactory

        april = ActorContract.champion()
        dec = _dec_contract()

        # 1. depthn_live_actor.factory (arm='RAW'): April-on-December & December-on-April refused; matching admitted
        with tempfile.TemporaryDirectory() as tmp:
            april_raw = OwningActorFactory(contract=april, encoder_kind='jax-owning',
                                           backend_factory=lambda *a, **k: None, policy_factory=lambda *a, **k: None)
            dec_raw = OwningActorFactory(contract=dec, encoder_kind='jax-owning',
                                         backend_factory=lambda *a, **k: None, policy_factory=lambda *a, **k: None)
            with mock.patch.object(dla, 'require_actor_factory', side_effect=lambda c, f: f):
                with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=DEC_REV):
                    with self.assertRaises(SimulatorRevisionError):
                        dla.factory(NS(showdown_root='/dec'), raw_factory=april_raw, client=None,
                                    telemetry_path=str(Path(tmp) / 'a-on-d.jsonl'), arm='RAW')
                    ok_dec = dla.factory(NS(showdown_root='/dec'), raw_factory=dec_raw, client=None,
                                         telemetry_path=str(Path(tmp) / 'd-on-d.jsonl'), arm='RAW')
                    self.assertEqual(ok_dec.contract, dec)
                with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=APRIL_REV):
                    with self.assertRaises(SimulatorRevisionError):
                        dla.factory(NS(showdown_root='/april'), raw_factory=dec_raw, client=None,
                                    telemetry_path=str(Path(tmp) / 'd-on-a.jsonl'), arm='RAW')
                    ok_april = dla.factory(NS(showdown_root='/april'), raw_factory=april_raw, client=None,
                                           telemetry_path=str(Path(tmp) / 'a-on-a.jsonl'), arm='RAW')
                    self.assertEqual(ok_april.contract, april)

        # 2. live_protocol_runtime._require_source
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=DEC_REV):
                with self.assertRaises(SimulatorRevisionError):
                    lpr._require_source(NS(showdown_root=tmp, node_binary='node'), april)
            with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=APRIL_REV):
                with self.assertRaises(SimulatorRevisionError):
                    lpr._require_source(NS(showdown_root=tmp, node_binary='node'), dec)

        # 3. s0_transfer_harness.factories (real-Showdown half)
        with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=DEC_REV):
            prep_april = NS(contract=april, public_config=NS(resolved_showdown_root=lambda: Path('/dec')))
            with self.assertRaises(SimulatorRevisionError):
                s0h.factories(prep_april, None, {}, sampled=False)
        with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=APRIL_REV):
            prep_dec = NS(contract=dec, public_config=NS(resolved_showdown_root=lambda: Path('/april')))
            with self.assertRaises(SimulatorRevisionError):
                s0h.factories(prep_dec, None, {}, sampled=False)
        # Positive control: matching empty actors map returns cleanly
        with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=APRIL_REV):
            prep_ok = NS(contract=april, public_config=NS(resolved_showdown_root=lambda: Path('/april')))
            self.assertEqual(s0h.factories(prep_ok, None, {}, sampled=False), {})

        # 4. canary_attribution OwningEnv duel (stub downstream so removing guard returns cleanly -> pure DETECTED)
        fake_env = object.__new__(v5pc.OwningEnv)
        fake_env._simulator_revision = DEC_REV
        fake_env._belief_engine = NS(simulator_revision=DEC_REV)
        fake_env.reset = lambda **kw: None
        fake_env.terminal = lambda: NS(winner='p1', reason='normal', capped=True)
        fake_env.close = lambda: None
        fake_env.owner_lines = {'p1': [], 'p2': []}
        fake_env._lines = []
        fake_actor = NS(battle_id='b', generation=0, prefix_sha256='0' * 64,
                        begin_game=lambda **kw: None, close_game=lambda: None)
        f_april = NS(contract=april, actor=lambda rt: fake_actor)
        f_dec = NS(contract=dec, actor=lambda rt: fake_actor)
        with mock.patch.object(v5pc, '_terminal_winner', return_value=0):
            with self.assertRaises(SimulatorRevisionError):
                ca.showdown_game(fake_env, factories={0: f_april, 1: f_dec}, runtimes={0: None, 1: None},
                                 stream=0, seed=1, candidate_seat=0, max_requests=10,
                                 on_decision=lambda **kw: None)

        # 5. v5_foulplay.load_and_run (async coroutine)
        import asyncio
        with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=DEC_REV):
            with self.assertRaises(SimulatorRevisionError):
                asyncio.run(v5fp.load_and_run(
                    NS(showdown_root='/dec'), '/a.npz', catalog=None, contract=april,
                    expected_archive_sha256='a' * 64, expected_checkpoint_sha256='b' * 64,
                    expected_category_vocabulary_sha256='c' * 64, expected_label_vocabulary_sha256='d' * 64,
                    enable_v5=True,
                ))

        # 6. v5_teacher_public_root.capture_root
        from pokezero.v5_contract import DecisionAddress
        addr = DecisionAddress(0, 0, 0)
        with mock.patch.object(local_showdown, 'checkout_simulator_revision', return_value=DEC_REV):
            with self.assertRaises(SimulatorRevisionError):
                tpr.capture_root(
                    config=NS(resolved_showdown_root=lambda: Path('/dec')),
                    contract=april, lines=('|start',), address=addr, battle_id='b1', seed=1,
                )


class ProtocolPlayNotRefusedTests(unittest.TestCase):
    """Protocol play against a real simulator at the contract's own root is NOT refused."""

    def test_depthn_live_actor_raw_arm_admits_april_champion(self):
        from pokezero import depthn_live_actor as dla
        from pokezero.live_protocol_bridge import OwningActorFactory
        april_raw = OwningActorFactory(
            contract=ActorContract.champion(), encoder_kind='jax-owning',
            backend_factory=lambda *a, **k: None, policy_factory=lambda *a, **k: None,
        )
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(dla, 'require_actor_factory', side_effect=lambda c, f: f)):
            built = dla.factory(None, raw_factory=april_raw, client=None,
                                telemetry_path=str(Path(tmp) / 'raw.jsonl'), arm='RAW')
        self.assertIsInstance(built, OwningActorFactory)
        self.assertEqual(built.contract, ActorContract.champion())

    @unittest.skipUnless(APRIL_ROOT and Path(APRIL_ROOT).is_dir(), 'requires POKEZERO_SHOWDOWN_ROOT (April)')
    def test_real_april_root_protocol_source_and_encoder_not_refused(self):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        champion = ActorContract.champion()
        source = load_gen3_randbat_source_cached(APRIL_ROOT)
        dex = load_showdown_dex_cached(APRIL_ROOT)
        vocab = gen3_category_vocabulary(APRIL_ROOT, include_feature_pack_v4=True)
        self.assertEqual(source.metadata.source_hash, champion.belief_set_source_hash)
        self.assertEqual(vocab.size, champion.categorical_vocab_size)
        if HAS_JAX:
            from gpu_engine import public_belief, v4_encoder
            cat = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, vocab,
                                             checkpoint_sha256=champion.checkpoint_sha256,
                                             feature_masks=champion.encoder_masks(),
                                             simulator_revision=champion.showdown_revision)
            self.assertEqual(cat.source.source_hash, champion.belief_set_source_hash)
        if (REPO / 'scripts' / 'battle_bridge.mjs').is_file():
            from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
            env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=APRIL_ROOT))
            try:
                env.reset(seed=7)   # reset returns None; a refusal would raise here
                self.assertEqual(env._simulator_revision, APRIL_REV)
            finally:
                env.close()

    def test_april_champion_owning_service_factory_requires_no_december_declaration(self):
        """Verify loading and serving the April champion's owning-service factory stays free
        of any December mechanics requirement under both jax-owning and python-owning paths."""
        from pokezero.live_protocol_bridge import OwningActorFactory
        champ = ActorContract.champion()
        self.assertIsNone(champ.set_source)
        self.assertIsNone(champ.mechanics_revision)
        self.assertEqual(champ.showdown_revision, APRIL_REV)
        for kind in ('jax-owning', 'python-owning'):
            factory = OwningActorFactory(
                contract=champ,
                encoder_kind=kind,
                backend_factory=lambda *a, **k: None,
                policy_factory=lambda *a, **k: None,
            )
            self.assertEqual(factory.contract, champ)

    @unittest.skipUnless(DEC_ROOT and Path(DEC_ROOT).is_dir(), 'requires POKEZERO_SEARCH_TABLES_ROOT_24C80EEF (December)')
    def test_real_december_root_protocol_source_and_contract_not_refused(self):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import load_gen3_randbat_source_cached
        dec = _dec_contract()
        source = load_gen3_randbat_source_cached(DEC_ROOT)
        dex = load_showdown_dex_cached(DEC_ROOT)
        self.assertTrue(bool(source.metadata.source_hash))
        self.assertNotEqual(source.metadata.source_hash, ActorContract.champion().belief_set_source_hash)
        self.assertIsNotNone(dex)
        self.assertEqual(require_contract_engine_mechanics(dec, context='protocol-dec'), DEC_REV)
        if (REPO / 'scripts' / 'battle_bridge.mjs').is_file():
            from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
            env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=DEC_ROOT))
            try:
                env.reset(seed=7)   # reset returns None; a refusal would raise here
                self.assertEqual(env._simulator_revision, DEC_REV)
            finally:
                env.close()



class DeclarableRegistrationTests(unittest.TestCase):
    """Registering the engine's mechanics revision in ``pokezero.mechanics_revision.DECLARABLE`` is the engine stack's
    statement that this engine implements those mechanics. Without it every declared route refuses by name; with it
    they are admitted; and the registry is exactly the engine's pin, so neither can move alone."""

    def _declared_routes(self):
        from types import MappingProxyType
        from gpu_engine.v2_distributed import Distribution
        from pokezero import v2_trainer
        from test_v2_trainer import configurations
        model, loss, train = configurations()
        plan = NS(model=model, loss=loss, train=train, iterations=(), set_source=DEC_SOURCE, mechanics_revision=DEC_REV)
        # Past its mechanics check, bind's next refusal is the row order (no device preparation is needed to get there).
        args = NS(row_order='random', order='ordered', mode='eager')

        def create():
            # Align the lineage's vocabulary bindings with the unit model so v2_trainer.create reaches
            # the mechanics-revision check rather than refusing the small unit vocabulary first.
            rec = ss.LINEAGES[DEC_SOURCE]._replace(
                category_vocabulary_binding=model.category_vocabulary_sha256,
                category_vocab_size=model.category_vocab_size,
                label_vocabulary_sha256=model.label_vocabulary.sha256,
            )
            with mock.patch.object(ss, 'LINEAGES', MappingProxyType({DEC_SOURCE: rec})):
                return v2_trainer.create(model, loss, train, enable_v5=True, device='cpu',
                                         set_source=DEC_SOURCE, mechanics_revision=DEC_REV)

        def bind():
            try:
                Distribution(0, 1, None).bind(dict(plan=plan), args)
            except ValueError as error:
                if 'distributed V2 requires file row order' not in str(error):
                    raise
                return 'past the mechanics check'
            raise AssertionError('bind passed its row-order check')
        return (
            ('mechanics_revision.check', lambda: mr.check(DEC_REV)),
            ('mechanics_revision.read_declaration', lambda: mr.read_declaration({'mechanics_revision': DEC_REV})),
            ('ActorContract.for_set_source', lambda: ActorContract.for_set_source(DEC_SOURCE, DEC_REV)),
            ('require_engine_mechanics_revision', lambda: require_engine_mechanics_revision(DEC_REV, context='unit')),
            ('require_metadata_engine_mechanics',
             lambda: require_metadata_engine_mechanics({'mechanics_revision': DEC_REV}, context='unit')),
            ('v2_trainer.create', create),
            ('Distribution.bind', bind),
        )

    def test_declared_routes_refuse_by_name_before_the_registration_and_are_admitted_after(self):
        routes = self._declared_routes()
        with mock.patch.object(mr, 'DECLARABLE', ()):          # the guard without the registration
            for name, route in routes:
                with self.assertRaises(ValueError, msg=f'{name}: admitted without the registration') as caught:
                    route()
                self.assertIn('no declarable mechanics revision', str(caught.exception), name)
                self.assertIn(DEC_REV, str(caught.exception), name)
        self.assertEqual(mr.DECLARABLE, (DEC_REV,))
        for name, route in routes:                              # the registration: every route is admitted
            try:
                route()
            except ValueError as error:
                self.fail(f'{name}: refused with the registration: {error}')

    def test_the_registry_is_exactly_the_engine_pin(self):
        """DECLARABLE is exactly (ENGINE_MECHANICS_REVISION,), read from both modules now: moving either alone fails."""
        from gpu_engine import mechanics_pin

        def agree():
            pin = mechanics_pin.ENGINE_MECHANICS_REVISION
            try:
                admitted = mr.check(pin) == pin
            except mr.MechanicsRevisionError:
                admitted = False
            return mr.DECLARABLE == (pin,) and admitted and mg.ENGINE_MECHANICS_REVISION == pin
        self.assertEqual(mr.DECLARABLE, (mechanics_pin.ENGINE_MECHANICS_REVISION,))
        self.assertEqual(mg.ENGINE_MECHANICS_REVISION, mechanics_pin.ENGINE_MECHANICS_REVISION)
        self.assertTrue(agree())
        with mock.patch.object(mr, 'DECLARABLE', (OTHER_REV,)):
            self.assertFalse(agree(), 'the registry moved alone')
        with mock.patch.object(mechanics_pin, 'ENGINE_MECHANICS_REVISION', OTHER_REV):
            self.assertFalse(agree(), 'the engine pin moved alone')
        with mock.patch.object(mr, 'DECLARABLE', (DEC_REV, OTHER_REV)):
            self.assertFalse(agree(), 'a second registered revision')


class DeviceObservationCollectorAndTransportGuardTests(unittest.TestCase):
    """The parity collector refuses running its April champion contract against the December engine,
    and the Phase D transport servers cannot accept a Search instance that bypassed Search.__init__."""

    def test_device_observation_collector_prepare_refuses_undeclared_april_and_mixed_plans(self):
        from gpu_engine import device_observation_collector as doc
        with mock.patch.object(doc.subprocess, 'check_output',
                               side_effect=AssertionError('prepare must refuse before git/pool/JAX')):
            for bad_plan in (
                {},                                                 # undeclared plan
                {'mechanics_revision': APRIL_REV},                  # April mechanics revision
                {'mechanics_revision': DEC_REV},                    # December plan still binds April CHAMPION_CONTRACT
            ):
                with self.subTest(plan=bad_plan), self.assertRaises(EngineMechanicsMismatch):
                    doc.prepare(bad_plan)
            with _fake_fixture_module() as (World, _):
                with self.assertRaises(FixtureWorldNotAdmitted):
                    doc.prepare(object.__new__(World))

    def test_phase_d_transport_servers_refuse_non_search_and_unadmitted_search_instances(self):
        from gpu_engine import phase_d_ladder_search as pdls, phase_d_search as pds
        from pokezero import phase_d_ladder_transport as pdlt, phase_d_search_server as pdss

        for server_cls, search_cls in ((pdss.Server, pds.Search), (pdlt.Server, pdls.Search)):
            with self.subTest(server=server_cls.__module__):
                class SubSearch(search_cls):
                    pass
                for wrong in (object(), object.__new__(SubSearch)):
                    with self.assertRaises(ValueError):
                        server_cls(wrong)
                with _fake_fixture_module() as (World, _):
                    with self.assertRaises(FixtureWorldNotAdmitted):
                        server_cls(object.__new__(World))
                # Bypassing Search.__init__ via object.__new__(Search) is still refused by Server.__init__.
                for bad_contract in (None, ActorContract.champion(), _sets_only_contract()):
                    forged = object.__new__(search_cls)
                    if bad_contract is not None:
                        forged.actor_contract = bad_contract
                    with self.assertRaises(EngineMechanicsMismatch):
                        server_cls(forged)
                forged = object.__new__(search_cls)
                forged.actor_contract = _dec_contract()
                forged.engine_tables = object()
                forged.observation_tables = object()
                with self.assertRaises(EngineMechanicsMismatch):
                    server_cls(forged)


class DeclaredEvalRunnerGuardTests(unittest.TestCase):
    """The declared evaluation runner compiles engine and side observation tables through the
    admitted builders so make_batch admits candidate and opponent tables and refuses raw ones."""

    def test_compile_declared_tables_admits_candidate_and_opponent_and_refuses_unadmitted_inputs(self):
        from typing import NamedTuple
        from gpu_engine import engine_device_observation, transition, v2_engine_eval_runner as v2e
        from gpu_engine import v2_engine_evaluation_device as device, v4_encoder

        class _Eng(NamedTuple):
            tag: int

        class _Obs(NamedTuple):
            belief: int
            features: object = _ReqFeatures()

        with mock.patch.object(mr, 'DECLARABLE', (DEC_REV,)):
            dec_meta = {'source_commit_label': DEC_REV}
            ss.write_declaration(dec_meta, DEC_SOURCE)
            mr.write_declaration(dec_meta, DEC_REV)
            _, compiled_src = _real_december_sources()
            dec_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))
            cand_contract = _dec_contract()
            opp_contract = replace(cand_contract, self_moves=True)

            with (mock.patch.object(transition, 'tables_from_metadata', return_value=_Eng(2135)),
                  mock.patch.object(engine_device_observation, 'compile_tables', return_value=_Obs(0))):
                engine_tables, _ = mg.compile_admitted_tables(
                    dec_meta, dec_cat, declared=DEC_REV, context='test_declared_eval_runner')

            world = NS(metadata=dec_meta, belief=object(), dex=object(), vocabulary=object(), engine=engine_tables)
            with (mock.patch.object(v4_encoder, 'compile_encoder', return_value=dec_cat),
                  mock.patch.object(engine_device_observation, 'compile_tables', side_effect=[_Obs(1), _Obs(2)])):
                cand_tables = v2e._compile_declared_tables(world, cand_contract)
                opp_tables = v2e._compile_declared_tables(world, opp_contract)

            # Both candidate and opponent tables are admitted into make_batch.
            batch = device.make_batch(engine_tables, cand_tables, object(), lambda *a: None,
                                      max_requests=4, opponent_tables=opp_tables)
            self.assertTrue(callable(batch))

            # Raw un-admitted opponent tables are refused by make_batch.
            with self.assertRaises(EngineMechanicsMismatch):
                device.make_batch(engine_tables, cand_tables, object(), lambda *a: None,
                                  max_requests=4, opponent_tables=_Obs(999))

            # Un-admitted world.engine is refused by _compile_declared_tables.
            raw_world = NS(metadata=dec_meta, belief=object(), dex=object(), vocabulary=object(), engine=_Eng(999))
            with mock.patch.object(v4_encoder, 'compile_encoder', return_value=dec_cat), \
                    self.assertRaises(EngineMechanicsMismatch):
                v2e._compile_declared_tables(raw_world, cand_contract)

            # Undeclared (April) and sets-only contracts are refused by _compile_declared_tables.
            for bad_contract in (ActorContract.champion(), _sets_only_contract()):
                with self.assertRaises(EngineMechanicsMismatch):
                    v2e._compile_declared_tables(world, bad_contract)

            # Regression fixture worlds are refused before reading revisions.
            with _fake_fixture_module() as (World, _):
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v2e._compile_declared_tables(object.__new__(World), cand_contract)
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v2e._declared_prepare(object.__new__(World), {}, {})
                with self.assertRaises(FixtureWorldNotAdmitted):
                    v2e._declared_actor(object.__new__(World), world, None, role='candidate')


            # Finding 8: _candidate refuses non-shared compile when engine_tables is omitted (no direct fallback).
            dec_decl = {'model': {}, 'self_moves': True}
            ss.write_declaration(dec_decl, DEC_SOURCE)
            mr.write_declaration(dec_decl, DEC_REV)
            req = NS(run_directory=Path('/unit'), declaration_sha256='a' * 64, archive_path=Path('/unit/a.npz'),
                     snapshot=NS(archive_sha256='a' * 64, checkpoint_sha256='b' * 64, model_sha256='c' * 64))
            fake_model = NS(label_vocabulary=NS(sha256='d' * 64), metadata=lambda: {'m': 1})
            dec_actor = {'self_moves': True}
            ss.write_declaration(dec_actor, DEC_SOURCE)
            mr.write_declaration(dec_actor, DEC_REV)
            with (mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value=dec_decl),
                  mock.patch('pokezero.v5_model.V5ModelConfig.from_metadata', return_value=fake_model),
                  mock.patch('pokezero.v5_phasec.category_binding', return_value='e' * 64),
                  mock.patch('pokezero.v5_run._sha', return_value='c' * 64),
                  mock.patch.object(mg, 'load_engine_v5_model', return_value=({}, fake_model, dec_actor)),
                  self.assertRaises(EngineMechanicsMismatch)):
                v2e._candidate(req, object(), dec_meta, lambda c: dec_cat, champion_tables=None, engine_tables=None)

    def test_declared_prepare_runs_real_compile_encoder_signature_and_refuses_april_catalog(self):
        """Finding 1: drive _declared_prepare and _compile_declared_tables end to end with the REAL
        unmocked v4_encoder.compile_encoder over the REAL registered December source, dex, and
        vocabulary (passing simulator_revision=mechanics unconditionally), asserting
        catalog.moves.device.rules.revision == ENGINE_MECHANICS_REVISION and a champion-revision
        catalog is refused by name in engine_device_belief.compile_tables."""
        from typing import NamedTuple
        from gpu_engine import (
            engine_device_belief,
            engine_device_observation,
            transition,
            v2_engine_eval_runner as v2e,
            v2_engine_evaluation_device as device,
            v4_encoder,
        )
        from pokezero import declared_binding, v5_worker as worker
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary

        class _Eng(NamedTuple):
            tag: int

        class _Obs(NamedTuple):
            belief: int
            features: object = _ReqFeatures()

        dec_root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
        raw_dec, _ = _real_december_sources()
        real_dex = load_showdown_dex_cached(dec_root)
        real_vocab = gen3_category_vocabulary(dec_root, include_feature_pack_v4=True)
        real_lin = ss.lineage(DEC_SOURCE)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            node_path = root / 'node'
            node_path.write_bytes(b'unit-node')
            node_sha = hashlib.sha256(b'unit-node').hexdigest()

            def _write_art(name, doc):
                p = root / name
                raw = json.dumps(doc, sort_keys=True).encode('utf-8')
                p.write_bytes(raw)
                return {'path': str(p), 'sha256': hashlib.sha256(raw).hexdigest()}

            vocab_doc = {'tokens': list(real_vocab.tokens), 'oov_buckets': real_vocab.oov_buckets,
                         'aliases': dict(real_vocab.aliases)}
            vocab_art = _write_art('vocab.json', vocab_doc)
            meta_doc = {'source_commit_label': DEC_REV, 'compiled_tree': {'sha256': 'f' * 64}}
            ss.write_declaration(meta_doc, DEC_SOURCE)
            mr.write_declaration(meta_doc, DEC_REV)
            meta_art = _write_art('meta.json', meta_doc)
            runtime_doc = {
                'showdown': {'root': str(dec_root), 'commit': DEC_REV, 'compiled_tree_sha256': 'f' * 64,
                             'node': {'path': str(node_path), 'sha256': node_sha}},
                'category_vocabulary': vocab_art,
            }
            runtime_art = _write_art('runtime.json', runtime_doc)
            expected = {
                'set_source': DEC_SOURCE,
                'mechanics_revision': DEC_REV,
                'compiled_tree_sha256': 'f' * 64,
                'category_vocabulary_sha256': real_lin.category_vocabulary_sha256,
                'category_vocabulary_binding': real_lin.category_vocabulary_binding,
                'category_vocab_size': real_lin.category_vocab_size,
            }
            config = {'runtime': runtime_art, 'constructor_metadata': meta_art}

            seen_catalogs = []
            real_compile_encoder = v4_encoder.compile_encoder

            def spy_compile_encoder(*args, **kwargs):
                cat = real_compile_encoder(*args, **kwargs)
                seen_catalogs.append(cat)
                return cat

            with (mock.patch.object(mr, 'DECLARABLE', (DEC_REV,)),
                  mock.patch.object(declared_binding, 'verify_mechanics_checkout', return_value=NS(revision=DEC_REV)),
                  mock.patch.object(v2e, '_verify_world', return_value=({'rev': DEC_REV}, NS(model='unit'))),
                  mock.patch.object(worker, 'declared_tables', return_value=NS(world=NS(source=raw_dec))),
                  mock.patch.object(declared_binding, 'checked_dex', return_value=real_dex),
                  mock.patch.object(v2e, '_world_identity', return_value={'world': 'unit-dec'}),
                  mock.patch.object(v4_encoder, 'compile_encoder', side_effect=spy_compile_encoder),
                  mock.patch.object(transition, 'tables_from_metadata', return_value=_Eng(1001)),
                  mock.patch.object(engine_device_observation, 'compile_tables', side_effect=[_Obs(1), _Obs(2)])):
                world = v2e._declared_prepare(config, expected, {})
                cand_tables = v2e._compile_declared_tables(world, world.contract)

            self.assertEqual(len(seen_catalogs), 2)
            for cat in seen_catalogs:
                self.assertEqual(cat.moves.device.rules.revision, DEC_REV)
            batch = device.make_batch(world.engine, cand_tables, object(), lambda *a: None, max_requests=4)
            self.assertTrue(callable(batch))

            april_cat = real_compile_encoder(
                world.belief, real_dex, real_vocab,
                simulator_revision=APRIL_REV,
                checkpoint_sha256=world.contract.checkpoint_sha256,
                feature_masks=world.contract.encoder_masks(),
            )
            self.assertEqual(april_cat.moves.device.rules.revision, APRIL_REV)
            with self.assertRaises(ValueError) as caught:
                engine_device_belief.compile_tables(meta_doc, catalog=april_cat)
            self.assertIn(APRIL_REV, str(caught.exception))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeclaredArchiveReadersRealArchiveTests(unittest.TestCase):
    """Item 3(c): build ONE real untrained declared December archive (set_source='sets-24c80eef',
    mechanics_revision=ENGINE_MECHANICS_REVISION, set_posterior_law=3) via the repository's real
    exporter and load it through EVERY fixed declared-archive reader without patching v5_model.load,
    plus a known-wrong-law negative for each reader."""

    def test_all_eleven_fixed_readers_load_real_declared_archive_and_refuse_wrong_law(self):
        import torch
        from gpu_engine import (
            champion_evaluator,
            d3_chunk_equal,
            d3_depth2_gate,
            device_rollout_truth,
            v2_bench_collector,
            v2_head_to_head,
            v5_collection,
            v5_device_backend,
            v5_device_evaluation_bank,
            v5_model,
        )
        from pokezero import (
            checkpoint_self_moves,
            posterior_law_flag as law,
            s0_transfer_harness,
            v5_contract,
            v5_device_smoke,
            v5_loss,
            v5_model as pz_v5_model,
            v5_run as runs,
            v5_training,
        )

        raw_dec, compiled_dec = _real_december_sources()
        record = ss.lineage(DEC_SOURCE)
        labels = ss.label_vocabulary(raw_dec, expected_source_hash=record.source_hash)
        self.assertEqual(labels.sha256, record.label_vocabulary_sha256)

        model_cfg = pz_v5_model.V5ModelConfig(
            record.category_vocab_size,
            record.category_vocabulary_binding,
            labels,
            arm='D',
            replicate=0,
            width=8,
            layers=1,
            attention_heads=2,
            expert_width=8,
            value_hidden=(8, 8),
        )
        model_sha = runs._sha(model_cfg.metadata())
        law_ver, law_sha = law.run_declaration(3, DEC_SOURCE)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_path = root / 'ref.pt'
            arch_path = root / 'actor.npz'
            pt_model = pz_v5_model.build_v5_model(model_cfg, enable_v5=True).eval()
            meta = dict(
                schema=v5_model.CHECKPOINT_SCHEMA,
                training_schema=v5_contract.TRAINING_CONTRACT_SCHEMA,
                observation_schema=v5_contract.OBSERVATION_SCHEMA_VERSION_V5,
                model=model_cfg.metadata(),
                source_contract=v5_contract.contract_descriptor(),
                source_contract_sha256=v5_model._sha(v5_contract.contract_descriptor()),
                category_vocabulary_sha256=model_cfg.category_vocabulary_sha256,
                label_vocabulary_sha256=model_cfg.label_vocabulary.sha256,
            )
            ss.write_declaration(meta, DEC_SOURCE)
            mr.write_declaration(meta, DEC_REV)
            law.write_declaration(meta, law_ver, law_sha)
            payload = dict(metadata=meta, metadata_sha256=v5_model._sha(meta), state_dict=pt_model.state_dict())
            torch.save(payload, ckpt_path)
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            proof = checkpoint_self_moves.off_from_receipt(checkpoint_self_moves._writer_receipt(
                ckpt_path, checkpoint_sha256=ckpt_sha, metadata_sha256=payload['metadata_sha256'], self_moves=False))
            receipt = v5_model.export(
                ckpt_path, arch_path, expected_checkpoint_sha256=ckpt_sha, enable_v5=True,
                self_moves=False, off_provenance=proof,
                expected_set_source=DEC_SOURCE, expected_mechanics_revision=DEC_REV,
                expected_set_posterior_law=3,
            )
            arch_sha = receipt['weights_archive_sha256']
            snap = runs.Snapshot(iteration=0, checkpoint='ref.pt', checkpoint_sha256=ckpt_sha,
                                 archive='actor.npz', archive_sha256=arch_sha, model_sha256=model_sha)
            plan_ok = NS(
                model=model_cfg, self_moves=False, set_source=DEC_SOURCE,
                mechanics_revision=DEC_REV, set_posterior_law=3, v5_calc_sha256=None,
            )
            plan_wrong_law = NS(
                model=model_cfg, self_moves=False, set_source=DEC_SOURCE,
                mechanics_revision=DEC_REV, set_posterior_law=None, v5_calc_sha256=None,
            )

            # 1a. champion_evaluator.load_v2
            ev = champion_evaluator.load_v2(
                arch_path, expected_archive_sha256=arch_sha, expected_checkpoint_sha256=ckpt_sha,
                expected_category_vocabulary_sha256=record.category_vocabulary_binding,
                expected_label_vocabulary_sha256=labels.sha256,
                expected_set_source=DEC_SOURCE, expected_set_posterior_law=3,
            )
            self.assertEqual(ev.config, model_cfg)
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                champion_evaluator.load_v2(
                    arch_path, expected_archive_sha256=arch_sha, expected_checkpoint_sha256=ckpt_sha,
                    expected_category_vocabulary_sha256=record.category_vocabulary_binding,
                    expected_label_vocabulary_sha256=labels.sha256,
                    expected_set_source=DEC_SOURCE, expected_set_posterior_law=None,
                )

            # 1b. champion_evaluator.load_v2_from_arguments
            fake_cat = NS(
                source=compiled_dec,
                vocabulary=NS(size=record.category_vocab_size),
                masks=NS(self_moves=False, set_posterior_law=3),
            )
            args_ok = NS(
                v2_archive=str(arch_path), v2_archive_sha256=arch_sha, v2_checkpoint_sha256=ckpt_sha,
                v2_label_vocabulary_sha256=labels.sha256, v2_precision='bf16', v2_search_calc13=False,
                set_source=DEC_SOURCE, set_posterior_law=3, self_moves=False, v5_calc_k1=None,
                v5_calc_k1_sha256=None, v5_calc_sha256=None,
            )
            args_wrong = replace_ns = NS(**{**vars(args_ok), 'set_posterior_law': None})
            with (mock.patch('pokezero.v5_phasec.category_binding', return_value=record.category_vocabulary_binding),
                  mock.patch.object(champion_evaluator, 'check_v2_binding')):
                ev2 = champion_evaluator.load_v2_from_arguments(args_ok, fake_cat)
                self.assertEqual(ev2.config, model_cfg)
                with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                    champion_evaluator.load_v2_from_arguments(args_wrong, fake_cat)

            # 2. d3_chunk_equal.load_actor
            p_ce = d3_chunk_equal.load_actor(plan_ok, snap, root, None)
            self.assertTrue(bool(p_ce))
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                d3_chunk_equal.load_actor(plan_wrong_law, snap, root, None)

            # 3. d3_depth2_gate.load_head
            head_args = NS(
                head_archive=str(arch_path), head_archive_sha256=arch_sha, head_checkpoint_sha256=ckpt_sha,
                head_category_sha256=record.category_vocabulary_binding, head_model_sha256=model_sha,
            )
            p_dg, c_dg, _, m_dg = d3_depth2_gate.load_head(
                head_args, plan=plan_ok, labels=labels, category_sha256=record.category_vocabulary_binding)
            self.assertEqual(c_dg, model_cfg)
            self.assertEqual(m_dg, model_sha)
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                d3_depth2_gate.load_head(
                    head_args, plan=plan_wrong_law, labels=labels, category_sha256=record.category_vocabulary_binding)

            # 4. v2_bench_collector.actor
            journal = root / 'journal.jsonl'
            init_snap = replace(snap, iteration=-1)
            journal.write_text(json.dumps({'kind': 'SNAPSHOT', 'payload': vars(init_snap)}) + '\n')
            bench_args = NS(reference_run=str(root))
            _, p_bc, _ = v2_bench_collector.actor(
                bench_args, plan_ok, [{'kind': 'SNAPSHOT', 'payload': vars(init_snap)}])
            self.assertTrue(bool(p_bc))
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                v2_bench_collector.actor(
                    bench_args, plan_wrong_law, [{'kind': 'SNAPSHOT', 'payload': vars(init_snap)}])

            # 5. v5_device_backend.RuntimeBackend._actor
            good_prepared, good_pool, _, _, _ = _make_admitted_dec_prepared(tag=3001)
            backend = v5_device_backend.RuntimeBackend(
                good_prepared, good_pool, chunk_steps=2, measure_runtime=False, cache_workers=0)
            backend.model_sha256 = model_sha
            store_ok = NS(plan=plan_ok, resolve=lambda rel, dig: root / rel)
            store_wrong = NS(plan=plan_wrong_law, resolve=lambda rel, dig: root / rel)
            snap_dict = {'archive': 'actor.npz', 'archive_sha256': arch_sha, 'checkpoint_sha256': ckpt_sha,
                         'model_sha256': model_sha, 'iteration': 0}
            p_rb = backend._actor(snap_dict, store_ok)
            self.assertTrue(bool(p_rb))
            backend2 = v5_device_backend.RuntimeBackend(
                good_prepared, good_pool, chunk_steps=2, measure_runtime=False, cache_workers=0)
            backend2.model_sha256 = model_sha
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                backend2._actor(snap_dict, store_wrong)

            # 6. v2_head_to_head.load_actor
            p_h2h = v2_head_to_head.load_actor(plan_ok, snap, root)
            self.assertTrue(bool(p_h2h))
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                v2_head_to_head.load_actor(plan_wrong_law, snap, root)

            # 7. v5_collection.load_actor
            class _WeakPrep:
                pass
            col_prep = _WeakPrep()
            with (mock.patch.object(v5_collection.driver, '_checked', return_value={'catalog': fake_cat}),
                  mock.patch.object(v5_collection.driver, '_checked_witness'),
                  mock.patch.object(v5_collection.v5_observation, 'compile_adapter', return_value=object())):
                act_col = v5_collection.load_actor(
                    col_prep, arch_path, expected_archive_sha256=arch_sha, expected_checkpoint_sha256=ckpt_sha,
                    expected_category_vocabulary_sha256=record.category_vocabulary_binding,
                    expected_label_vocabulary_sha256=labels.sha256, enable_v5=True,
                    expected_set_source=DEC_SOURCE, expected_set_posterior_law=3,
                )
                self.assertEqual(act_col.config, model_cfg)
                with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                    v5_collection.load_actor(
                        col_prep, arch_path, expected_archive_sha256=arch_sha, expected_checkpoint_sha256=ckpt_sha,
                        expected_category_vocabulary_sha256=record.category_vocabulary_binding,
                        expected_label_vocabulary_sha256=labels.sha256, enable_v5=True,
                        expected_set_source=DEC_SOURCE, expected_set_posterior_law=None,
                    )

            # 8. s0_transfer_harness.load_actor
            s0_actor = dict(
                archive=str(arch_path), archive_sha256=arch_sha, checkpoint_sha256=ckpt_sha,
                self_moves=False, set_source=DEC_SOURCE, set_posterior_law=3,
            )
            p_s0 = s0_transfer_harness.load_actor(s0_actor, model_cfg)
            self.assertTrue(bool(p_s0))
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                s0_transfer_harness.load_actor(dict(s0_actor, set_posterior_law=None), model_cfg)

            # 9 & 10. v5_device_evaluation_bank.collect and device_rollout_truth.reconstruct
            eng_b, obs_b = _dummy_tables(3002)
            bmeta = {'source_commit_label': DEC_REV, 'mechanics_revision': DEC_REV, 'tag': 3002}
            bpool = _dummy_dec_pool(bmeta)
            bcat = NS(source=compiled_dec, vocabulary=NS(tokens=('a',), oov_buckets=0, aliases={}, size=record.category_vocab_size),
                      masks=NS(self_moves=False, set_posterior_law=3, switch_legality='request'))
            from gpu_engine import engine_device_observation, source_provenance, transition
            with (mock.patch.object(source_provenance, '_pool', return_value={'pool_sha256': '9' * 64}),
                  mock.patch.object(transition, 'tables_from_metadata', return_value=eng_b),
                  mock.patch.object(engine_device_observation, 'compile_tables', return_value=obs_b),
                  mock.patch('pokezero.v5_phasec.category_binding', return_value=record.category_vocabulary_binding)):
                bprep = v5_device_backend.prepare(bcat, raw_dec, bpool, source_commit='a' * 40, mechanics_revision=DEC_REV)

            labels_doc = dict(
                source_binding_sha256=labels.source_binding_sha256,
                moves=labels.moves,
                species_variants=labels.species_variants,
            )
            bank_decl = dict(
                source_commit='a' * 40,
                source_sha256=bprep.source_sha256,
                pool_sha256=bprep.pool_sha256,
                category_vocabulary_sha256=record.category_vocabulary_binding,
                category_count=record.category_vocab_size,
                label_vocabulary=labels_doc,
                output_directory=str(root / 'bank_out'),
                cost_selectors=(),
                self_moves=False,
                actors=[{'archive': {'path': str(arch_path), 'sha256': arch_sha}, 'checkpoint_sha256': ckpt_sha}],
            )
            ss.write_declaration(bank_decl, DEC_SOURCE)
            mr.write_declaration(bank_decl, DEC_REV)
            bank_decl_ok = dict(bank_decl)
            law.write_declaration(bank_decl_ok, law_ver, law_sha)

            with (mock.patch.object(v5_device_evaluation_bank.schema, 'declaration', return_value=(bank_decl_ok, (), (), labels)),
                  mock.patch.object(source_provenance, '_pool', return_value={'pool_sha256': bprep.pool_sha256}),
                  mock.patch.object(v5_device_evaluation_bank, '_publish', side_effect=AssertionError('must refuse before publishing journal'))):
                with self.assertRaisesRegex(EngineMechanicsMismatch,
                                            "v5_device_evaluation_bank\\.collect:.*refuses player-view \\('request'\\) tables"):
                    v5_device_evaluation_bank.collect('ref', bprep, bpool, gender_policy=None)
            with (mock.patch.object(v5_device_evaluation_bank.schema, 'declaration', return_value=(bank_decl, (), (), labels)),
                  mock.patch.object(source_provenance, '_pool', return_value={'pool_sha256': bprep.pool_sha256})):
                with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                    v5_device_evaluation_bank.collect('ref', bprep, bpool, gender_policy=None)

            with (mock.patch.object(v5_device_evaluation_bank, 'make_executor', side_effect=AssertionError('must refuse before building executor')),
                  mock.patch.object(device_rollout_truth, 'label_vocabulary_sha256', return_value=labels.sha256)):
                with self.assertRaisesRegex(EngineMechanicsMismatch,
                                            "device_rollout_truth\\.reconstruct:.*refuses player-view \\('request'\\) tables"):
                    device_rollout_truth.reconstruct(
                        bprep, bpool, None, bank_decl_ok, (), (), {}, root, v5_device_evaluation_bank, None, None)
            with mock.patch.object(device_rollout_truth, 'label_vocabulary_sha256', return_value=labels.sha256):
                with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                    device_rollout_truth.reconstruct(
                        bprep, bpool, None, bank_decl, (), (), {}, root, v5_device_evaluation_bank, None, None)

            # 12. v2_engine_eval_runner._candidate (inventory site #5)
            from gpu_engine import v2_engine_eval_runner as v2e
            cand_decl_ok = dict(model=model_cfg.metadata(), self_moves=False)
            ss.write_declaration(cand_decl_ok, DEC_SOURCE)
            mr.write_declaration(cand_decl_ok, DEC_REV)
            law.write_declaration(cand_decl_ok, law_ver, law_sha)
            cand_decl_wrong = dict(model=model_cfg.metadata(), self_moves=False)
            ss.write_declaration(cand_decl_wrong, DEC_SOURCE)
            mr.write_declaration(cand_decl_wrong, DEC_REV)
            cand_req = NS(run_directory=root, declaration_sha256='d' * 64, archive_path=arch_path, snapshot=snap)
            with (mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value=cand_decl_ok),
                  mock.patch('pokezero.v5_phasec.category_binding', return_value=record.category_vocabulary_binding),
                  mock.patch.object(engine_device_observation, 'compile_tables', return_value=obs_b)):
                p_cand, c_cand, _ = v2e._candidate(
                    cand_req, object(), bmeta, lambda c: bcat, champion_tables=None, engine_tables=bprep.engine_tables)
                self.assertEqual(c_cand, model_cfg)
                self.assertTrue(bool(p_cand))
            with (mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value=cand_decl_wrong),
                  mock.patch('pokezero.v5_phasec.category_binding', return_value=record.category_vocabulary_binding)):
                with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                    v2e._candidate(
                        cand_req, object(), bmeta, lambda c: bcat, champion_tables=None, engine_tables=bprep.engine_tables)

            # 11. v5_device_smoke.execute (exercises the real final archive reload at line 160)
            class _FakeStore:
                def __init__(self, pl):
                    self.plan = pl
                    self.emitted = []
                def matching(self, kind, **kw):
                    if kind == 'SNAPSHOT':
                        return [dict(iteration=0, archive='actor.npz', archive_sha256=arch_sha, checkpoint_sha256=ckpt_sha)]
                    return []
                def resolve(self, rel, dig):
                    return root / rel
                def emit(self, kind, **kw):
                    self.emitted.append((kind, kw))

            plan_ok_smoke = NS(**{**vars(plan_ok), 'manifest': lambda: {'ok': 1}})
            plan_wrong_smoke = NS(**{**vars(plan_wrong_law), 'manifest': lambda: {'ok': 2}})
            cache_dir = str(root / 'jax_cache')
            smoke_rt = {
                'showdown': {'root': str(root), 'commit': DEC_REV},
                'memory_policy': {},
                'set_source': {'name': DEC_SOURCE, 'root': str(root)},
                'mechanics_revision': DEC_REV,
            }
            smoke_cfg = {
                'schema': v5_device_smoke.SCHEMA,
                'runtime': smoke_rt,
                'labels': labels_doc,
                'bank': {'pool_sha256': bprep.pool_sha256},
                'persistent_cache': cache_dir,
            }
            with mock.patch.dict(os.environ, {'JAX_COMPILATION_CACHE_DIR': cache_dir}):
                for pl, expect_ok in ((plan_ok_smoke, True), (plan_wrong_smoke, False)):
                    with (mock.patch('pokezero.v5_worker._record', side_effect=[smoke_rt, labels_doc]),
                          mock.patch('pokezero.v5_worker._runtime_metadata', return_value=({}, {}, {'g': 1}, {})),
                          mock.patch('pokezero.v5_worker._source'),
                          mock.patch('pokezero.v5_worker._memory'),
                          mock.patch('pokezero.v5_worker._probe'),
                          mock.patch.object(v5_device_smoke, 'build_plan', return_value=pl),
                          mock.patch('pokezero.v5_worker.prepare_device_runtime', return_value=(bprep, bpool, None, None)),
                          mock.patch('gpu_engine.v5_device_backend.RuntimeBackend', return_value=NS()),
                          mock.patch('pokezero.v5_run.run', return_value={'status': 'COMPLETE_DECLARATION', 'steps': 1, 'rows': 1, 'statuses': {}}),
                          mock.patch('pokezero.v5_run.Store', return_value=_FakeStore(pl)),
                          mock.patch('gpu_engine.v5_device_timing.aggregate', return_value={})):
                        if expect_ok:
                            rep = v5_device_smoke.execute(smoke_cfg, root / 'out', enable_smoke=True)
                            self.assertEqual(rep['jax_reload'], 'VERIFIED_ORIGINAL_TRAINED_ARCHIVE_LOADED')
                        else:
                            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                                v5_device_smoke.execute(smoke_cfg, root / 'out2', enable_smoke=True)


from typing import NamedTuple


class LockBlockerRegressionTests(unittest.TestCase):
    """Real-admission regressions for five source and binding checks:
    1. Swapped SourceTables.species_ids refused through both admitted builders.
    2. Same-value different-dtype device arrays (float32 masks and int64) refused through both builders.
    3. Cold-cache display-name variants that canonicalize identically are refused WITHOUT poisoning
       _LINEAGE_SOURCE_REF: bad-first -> genuine-accepted -> genuine-rebuild, and genuine-first -> bad-refused.
    4. champion_evaluator.load_v2_from_arguments refuses calculator-on declared search by name (no k1 sha256 fallback).
    5. v5_device_backend.RuntimeBackend refuses mismatched ConstructorPool receipts against Prepared.pool_sha256.
    """

    class _LockEng(NamedTuple):
        tag: int

    class _LockObs(NamedTuple):
        tag: int
        belief: object = None
        features: object = _ReqFeatures()

    def _compile_both(self, catalog_source, *, meta_tag='lock'):
        meta = {'source_commit_label': DEC_REV, 'mechanics_revision': DEC_REV, 'tag': meta_tag}
        cat = NS(source=catalog_source, masks=NS(switch_legality='request'))
        with (mock.patch('gpu_engine.transition.tables_from_metadata', return_value=self._LockEng(1)),
              mock.patch('gpu_engine.engine_device_observation.compile_tables', return_value=self._LockObs(1))):
            eng, obs = mg.compile_admitted_tables(meta, cat, context='lock test compile')
            obs2 = mg.compile_admitted_observation_tables(meta, cat, engine_tables=eng, context='lock test obs')
        return eng, obs, obs2

    def test_swapped_species_ids_refused_through_both_builders(self):
        from dataclasses import replace
        from types import MappingProxyType
        _, compiled_src = _real_december_sources()
        eng_ok, _, _ = self._compile_both(compiled_src, meta_tag='species-ok')

        keys = list(compiled_src.species_ids.keys())
        swapped_map = dict(compiled_src.species_ids)
        swapped_map[keys[0]], swapped_map[keys[1]] = swapped_map[keys[1]], swapped_map[keys[0]]
        swapped = replace(compiled_src, species_ids=MappingProxyType(swapped_map))

        meta = {'source_commit_label': DEC_REV, 'mechanics_revision': DEC_REV, 'tag': 'species-swap'}
        cat = NS(source=swapped)
        with (mock.patch('gpu_engine.transition.tables_from_metadata', return_value=self._LockEng(2)),
              mock.patch('gpu_engine.engine_device_observation.compile_tables', return_value=self._LockObs(2))):
            with self.assertRaisesRegex(EngineMechanicsMismatch, 'map a species to another row'):
                mg.compile_admitted_tables(meta, cat, context='swap test compile')
            with self.assertRaisesRegex(EngineMechanicsMismatch, 'map a species to another row'):
                mg.compile_admitted_observation_tables(meta, cat, engine_tables=eng_ok, context='swap test obs')

    def test_different_dtype_same_values_refused_through_both_builders(self):
        from dataclasses import replace
        import numpy as np
        _, compiled_src = _real_december_sources()
        eng_ok, _, _ = self._compile_both(compiled_src, meta_tag='dtype-ok')

        # 1. Exact value-equal int64 pool (np.array_equal returns True, but dtype != uint32).
        int64_pool = np.asarray(compiled_src.device.pool, dtype=np.int64)
        self.assertTrue(np.array_equal(int64_pool, np.asarray(compiled_src.device.pool)))
        bad_int64 = replace(compiled_src, device=compiled_src.device._replace(pool=int64_pool))

        # 2. float32 pool & predicates masks (float32 changes numerical bitmask semantics).
        f32_pool = np.asarray(compiled_src.device.pool, dtype=np.float32)
        f32_pred = np.asarray(compiled_src.device.predicates, dtype=np.float32)
        bad_f32_pool = replace(compiled_src, device=compiled_src.device._replace(pool=f32_pool))
        bad_f32_pred = replace(compiled_src, device=compiled_src.device._replace(predicates=f32_pred))

        # 3. uint8 variant_valid (np.array_equal with bool returns True, but dtype != bool).
        u8_valid = np.asarray(compiled_src.device.variant_valid, dtype=np.uint8)
        self.assertTrue(np.array_equal(u8_valid, np.asarray(compiled_src.device.variant_valid)))
        bad_u8_valid = replace(compiled_src, device=compiled_src.device._replace(variant_valid=u8_valid))

        meta = {'source_commit_label': DEC_REV, 'mechanics_revision': DEC_REV, 'tag': 'dtype-neg'}
        with (mock.patch('gpu_engine.transition.tables_from_metadata', return_value=self._LockEng(3)),
              mock.patch('gpu_engine.engine_device_observation.compile_tables', return_value=self._LockObs(3))):
            for label, bad_src in (('int64-pool', bad_int64), ('float32-pool', bad_f32_pool),
                                   ('float32-predicates', bad_f32_pred), ('uint8-valid', bad_u8_valid)):
                with self.subTest(case=label):
                    with self.assertRaisesRegex(EngineMechanicsMismatch, 'dtype, shape, or bytes'):
                        mg.compile_admitted_tables(meta, NS(source=bad_src), context=f'dtype {label}')
                    with self.assertRaisesRegex(EngineMechanicsMismatch, 'dtype, shape, or bytes'):
                        mg.compile_admitted_observation_tables(meta, NS(source=bad_src), engine_tables=eng_ok, context=f'dtype obs {label}')

    def test_cold_cache_display_name_variant_refused_without_poisoning_genuine_source(self):
        from dataclasses import replace
        _, compiled_src = _real_december_sources()

        # Case A: species_names[1] has trailing space (canonicalizes identically), variants untouched.
        spaced_name = compiled_src.species_names[1] + ' '
        bad_name_only = replace(compiled_src, species_names=('', spaced_name, *compiled_src.species_names[2:]))
        # Case B: both species_names[1] AND v.species carry the trailing space while keeping genuine device.binding
        # (passes require_compiled + v.species == species, fails device.binding exact-bytes check).
        bad_variants = (
            (),
            tuple(replace(v, species=spaced_name) for v in compiled_src.variants[1]),
            *compiled_src.variants[2:],
        )
        bad_name_and_variants = replace(
            compiled_src,
            species_names=('', spaced_name, *compiled_src.species_names[2:]),
            variants=bad_variants,
        )

        # Order 1: cold cache -> bad-first (both variants) refused & cache untouched -> genuine accepted -> rebuild accepted.
        for label, bad_src in (('name-only', bad_name_only), ('name-and-variant-species', bad_name_and_variants)):
            with self.subTest(order='bad-first', variant=label):
                with mg._LINEAGE_SOURCE_REF_LOCK:
                    mg._LINEAGE_SOURCE_REF.clear()
                with self.assertRaises(EngineMechanicsMismatch):
                    self._compile_both(bad_src, meta_tag=f'bad-first-{label}')
                with mg._LINEAGE_SOURCE_REF_LOCK:
                    self.assertEqual(len(mg._LINEAGE_SOURCE_REF), 0,
                                     'rejected source must never populate _LINEAGE_SOURCE_REF')
                self._compile_both(compiled_src, meta_tag=f'good-after-bad-{label}')
                self._compile_both(compiled_src, meta_tag=f'good-rebuild-{label}')

        # Order 2: genuine-first -> bad refused -> genuine still accepted.
        with mg._LINEAGE_SOURCE_REF_LOCK:
            mg._LINEAGE_SOURCE_REF.clear()
        self._compile_both(compiled_src, meta_tag='good-first')
        for label, bad_src in (('name-only', bad_name_only), ('name-and-variant-species', bad_name_and_variants)):
            with self.subTest(order='good-first', variant=label):
                with self.assertRaises(EngineMechanicsMismatch):
                    self._compile_both(bad_src, meta_tag=f'bad-after-good-{label}')
                self._compile_both(compiled_src, meta_tag=f'good-still-ok-{label}')

    def test_champion_evaluator_refuses_calculator_on_declared_search_without_k1_fallback(self):
        import argparse, hashlib, json, tempfile
        from gpu_engine import champion_evaluator
        _, compiled_src = _real_december_sources()
        with tempfile.TemporaryDirectory() as tmp:
            k1_path = Path(tmp) / 'k1.json'
            payload = json.dumps({'schema': 'k1.test', 'sha256': 'c' * 64}).encode()
            k1_path.write_bytes(payload)
            k1_file_sha = hashlib.sha256(payload).hexdigest()
            p = argparse.ArgumentParser()
            champion_evaluator.add_arguments(p)
            champion_evaluator.add_v2_arguments(p)
            args = champion_evaluator.check_v2_arguments(p, p.parse_args([
                '--v2-archive', str(Path(tmp) / 'actor.npz'),
                '--v2-archive-sha256', 'a' * 64,
                '--v2-checkpoint-sha256', 'b' * 64,
                '--v2-label-vocabulary-sha256', 'd' * 64,
                '--set-posterior-law', '3',
                '--v5-calc-k1', str(k1_path),
                '--v5-calc-k1-sha256', k1_file_sha,
                '--self-moves',
            ]))
            cat = NS(source=compiled_src, vocabulary=NS(tokens=('a',), oov_buckets=1, aliases={}),
                     masks=NS(switch_legality='request'))
            with mock.patch.object(champion_evaluator, 'load_v2', side_effect=AssertionError('must refuse before load_v2')):
                with self.assertRaisesRegex(
                    ValueError,
                    'calculator-on live search for declared December archives is retired',
                ):
                    champion_evaluator.load_v2_from_arguments(args, cat)

    def test_runtime_backend_refuses_mismatched_constructor_pool_receipt(self):
        from types import MappingProxyType
        from gpu_engine import ported, source_provenance as sp, v5_device_backend as v5b
        raw_src, compiled_src = _real_december_sources()
        # Gen 3 B00: build_admitted_prepared refuses a ConstructorPool unless its metadata carries a vocabulary naming
        # every id the ported list references and its arrays hold only admitted members. The vocabulary is every
        # referenced id ('_none' first) plus the one member's names; that member uses ids gpu_engine/ported/
        # b00_baseline.json admits unconditionally (no conditional names any of them).
        member = {'species': ['pikachu'], 'types': ['electric'], 'items': ['lightball'], 'abilities': ['static'],
                  'moves': ['quickattack', 'surf', 'thunderbolt', 'thunderwave']}
        referenced = ported.load().referenced_ids()
        vocabulary = {key: ['_none', *sorted((set(referenced[key]) | set(member.get(key, ()))) - {'_none'})]
                      for key in ported.VOCABULARY_KEYS}
        meta = {'source_commit_label': DEC_REV, 'mechanics_revision': DEC_REV, 'vocabulary': vocabulary}
        index = {key: {name: i for i, name in enumerate(names)} for key, names in vocabulary.items()}
        # One team of one member, laid out as ported.members_from_arrays reads it; second type is '_none' (0).
        values = {
            'species': [[index['species']['pikachu']]],
            'types': [[[index['types']['electric'], 0]]],
            'moves': [[[index['moves'][m] for m in member['moves']]]],
            'item': [[index['items']['lightball']]],
            'ability': [[index['abilities']['static']]],
        }
        arrays, descriptions = {}, {}
        for name, value in values.items():
            raw = np.asarray(value, dtype=np.int16)
            data = raw.tobytes()
            # Read-only storage and receipt description, as source_provenance.load_constructor_pool builds them.
            arrays[name] = np.frombuffer(data, dtype=raw.dtype).reshape(raw.shape)
            descriptions[name] = {'shape': list(raw.shape), 'dtype': str(raw.dtype),
                                  'sha256': hashlib.sha256(data).hexdigest()}
        arrays = MappingProxyType(arrays)

        def make_pool(pool_sha):
            receipt = {'schema': 'pokezero.constructor-pool.v1', 'pool_sha256': pool_sha,
                       'metadata_sha256': sp._sha(meta), 'arrays': descriptions}
            rjson = sp._json(receipt)
            return sp.ConstructorPool(arrays, sp._json(meta), rjson, sp._sha(receipt))

        pool_a = make_pool('a' * 64)
        pool_b = make_pool('b' * 64)
        cat = NS(source=compiled_src, vocabulary=NS(tokens=('a',), oov_buckets=1, aliases={}, size=4),
                 masks=NS(self_moves=False, switch_legality='request'))
        with (mock.patch.object(v5b.transition, 'tables_from_metadata', return_value=self._LockEng(7)),
              mock.patch.object(v5b.encoder, 'compile_tables', return_value=self._LockObs(7)),
              mock.patch('pokezero.v5_phasec.category_binding', return_value='c' * 64)):
            prep_a = v5b.prepare(cat, raw_src, pool_a, source_commit='e' * 40, mechanics_revision=DEC_REV)

        # Positive control: coupled (prep_a, pool_a) is admitted.
        backend_ok = v5b.RuntimeBackend(prep_a, pool_a)
        self.assertIs(backend_ok.pool, pool_a)
        # Negative 1: constructing RuntimeBackend(prep_a, pool_b) refuses by name.
        with self.assertRaisesRegex(ValueError, 'constructor pool receipt differs from prepared.pool_sha256'):
            v5b.RuntimeBackend(prep_a, pool_b)
        # Negative 2: mutating backend.pool after construction is caught at check_plan.
        backend_ok.pool = pool_b
        with self.assertRaisesRegex(ValueError, 'constructor pool receipt differs from prepared.pool_sha256'):
            backend_ok.check_plan(NS(mechanics_revision=DEC_REV, pool_sha256=prep_a.pool_sha256,
                                     model=NS(arm='B'), self_moves=False))


if __name__ == '__main__':
    unittest.main()
