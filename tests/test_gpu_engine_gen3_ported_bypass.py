"""Gen 3 batch B00 amendment: a pool consumed beside an admitted Prepared must be the verified pool the Prepared was
admitted with (gpu_engine/mechanics_guard.py require_prepared_pool).

build_admitted_prepared runs the ported check on the pool it is given. Before this amendment a separately supplied
replacement pool could then reach transition.state_from_pool beside that admitted Prepared:
- v5_device_backend.RuntimeBackend checked a receipt only for a ConstructorPool, only its pool_sha256 (a field a
  replacement can copy) and never re-hashed the arrays; any other object passed;
- device_rollout_truth.reconstruct checked the Prepared and never the pool.
Each replacement below carries the unported move Assist. Each consumption point must refuse it before construction:
RuntimeBackend.__init__, RuntimeBackend.check_plan (which RuntimeBackend.collect runs before _construct, the only
state_from_pool call) and device_rollout_truth.reconstruct.

Isolation: the December belief-source check (require_engine_belief_source) is replaced by a fixed answer, and the table
compilers by inert tables, as in tests/test_engine_mechanics_guard.py; every pool, receipt, ported and admission check
runs unpatched. The diagnostic exception STUB_ADMITTED_POOL is tested as named and unreachable without a replaced
source_provenance._pool.

Second amendment (OperationalPathTests): the same three replacements on the four other operational paths, each
refused before its state_from_pool: v5_device_evaluation_bank.collect, b4_device_canary_collection.Backend (construction
and collect), s0_transfer_engine.evaluate, and engine_request_source.construct_from_pool (directly and through
engine_retained_encoder_driver.construct), whose named diagnostic exception AUTHORED_COMPONENT_POOL is tested as named.
Its hardening (B00 amendment 2): that exception is selected only by metadata naming
engine_request_source.AUTHORED_COMPONENT_POOL_SCHEMA; missing or unknown schema is the named refusal
UNDECLARED_CONSTRUCTOR_POOL_SCHEMA, directly, through construct_from_pool and through driver.construct.
Lineage2SelectionTests: mechanics_guard selects the lineage-2 adapter for a shared-id vocabulary and requires the
frozen sorted item order (ported.LINEAGE2_ITEMS), not merely the same set of items.
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import MappingProxyType, SimpleNamespace as NS
from typing import NamedTuple
import unittest
from unittest import mock

import numpy as np

HAS_JAX = importlib.util.find_spec('jax') is not None
ROOT = Path(__file__).resolve().parents[1]
SOURCE_HASH = 'a1' * 32
POOL_SHA256 = 'a' * 64
GOOD = dict(species='pikachu', types=('electric',), item='lightball', ability='static',
            moves=('quickattack', 'surf', 'thunderbolt', 'thunderwave'))
# Assist: named by W07's conditionals (so a vocabulary id) and admitted by no fragment. (Fly served here until W07
# admitted it in ported/m04.json, then Lock-On until W11 admitted it in ported/m09a.json.)
BAD = dict(GOOD, moves=('assist', 'surf', 'thunderbolt', 'thunderwave'))


class _Eng(NamedTuple):
    tag: int


class _Features(NamedTuple):
    switch_legality: str = 'request'


class _Obs(NamedTuple):
    tag: int
    belief: object = None
    features: object = _Features()


def _vocabulary():
    from gpu_engine import ported
    referenced = ported.load().referenced_ids()
    extra = {'species': {GOOD['species']}, 'types': set(GOOD['types']), 'items': {GOOD['item']},
             'abilities': {GOOD['ability']}, 'moves': set(GOOD['moves']) | set(BAD['moves'])}
    return {key: ['_none', *sorted((set(referenced[key]) | extra.get(key, set())) - {'_none'})]
            for key in ported.VOCABULARY_KEYS}


def _arrays(vocabulary, member):
    index = {key: {name: i for i, name in enumerate(names)} for key, names in vocabulary.items()}
    types = [index['types'][t] for t in member['types']] + [0] * (2 - len(member['types']))
    values = {'species': [[index['species'][member['species']]]], 'types': [[types]],
              'moves': [[[index['moves'][m] for m in member['moves']]]],
              'item': [[index['items'][member['item']]]], 'ability': [[index['abilities'][member['ability']]]]}
    arrays, descriptions = {}, {}
    for name, value in values.items():
        built = np.asarray(value, dtype=np.int16)
        data = built.tobytes()
        # Read-only storage over immutable bytes and a receipt description, as load_constructor_pool builds them.
        arrays[name] = np.frombuffer(data, dtype=built.dtype).reshape(built.shape)
        descriptions[name] = {'shape': list(built.shape), 'dtype': str(built.dtype),
                              'sha256': hashlib.sha256(data).hexdigest()}
    return MappingProxyType(arrays), descriptions


def _constructor_pool(metadata, member, *, receipt_of=None):
    """A real source_provenance.ConstructorPool. ``receipt_of``: reuse that pool's receipt (JSON and digest) verbatim
    over these arrays."""
    from gpu_engine import source_provenance as sp
    arrays, descriptions = _arrays(metadata['vocabulary'], member)
    if receipt_of is not None:
        return sp.ConstructorPool(arrays, sp._json(metadata), receipt_of.receipt_json, receipt_of.receipt_sha256)
    receipt = {'schema': 'pokezero.constructor-pool.v1', 'pool_sha256': POOL_SHA256,
               'metadata_sha256': sp._sha(metadata), 'arrays': descriptions}
    return sp.ConstructorPool(arrays, sp._json(metadata), sp._json(receipt), sp._sha(receipt))


@unittest.skipUnless(HAS_JAX, 'requires JAX (v5_device_backend imports it)')
class _AdmittedPoolCase(unittest.TestCase):
    """An admitted Prepared over a real ConstructorPool, and three replacement pools carrying Assist (no tests here)."""
    def setUp(self):
        from gpu_engine import device_rollout_truth, mechanics_guard, ported, source_provenance, v5_device_backend
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        self.mg, self.b, self.drt, self.ported, self.sp = (mechanics_guard, v5_device_backend, device_rollout_truth,
                                                           ported, source_provenance)
        self.rev = ENGINE_MECHANICS_REVISION
        patcher = mock.patch.object(mechanics_guard, 'require_engine_belief_source',
                                    return_value=('sets-24c80eef', SOURCE_HASH))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.metadata = {'source_commit_label': self.rev, 'mechanics_revision': self.rev, 'vocabulary': _vocabulary()}
        self.pool = _constructor_pool(self.metadata, GOOD)
        self.prepared = self.prepare(self.pool)
        bad = _constructor_pool(self.metadata, BAD)
        self.replacements = {
            # Its own self-consistent receipt, copying the admitted file digest (pool_sha256).
            'own receipt, same pool_sha256': (bad, 'differs from the one the Prepared was admitted with'),
            # The admitted receipt verbatim over other arrays (same names, shapes and dtypes).
            'admitted receipt over other arrays': (_constructor_pool(self.metadata, BAD, receipt_of=self.pool),
                                                   'CONSTRUCTOR_POOL_CONTENT_CHANGED'),
            # Not a ConstructorPool at all.
            'not a ConstructorPool': (NS(arrays=bad.arrays, metadata=lambda: dict(self.metadata)),
                                      'the verified ConstructorPool this Prepared was admitted with is required'),
        }

    def prepare(self, pool, tag=31):
        catalog = NS(source=NS(source_hash=SOURCE_HASH), vocabulary=NS(size=4),
                     masks=NS(self_moves=False, switch_legality='request'))
        with (mock.patch.object(self.b.transition, 'tables_from_metadata', return_value=_Eng(tag)),
              mock.patch.object(self.b.encoder, 'compile_tables', return_value=_Obs(tag)),
              mock.patch('pokezero.v5_phasec.category_binding', return_value='c' * 64)):
            return self.b.prepare(catalog, NS(metadata=NS(source_hash=SOURCE_HASH)), pool, source_commit='e' * 40,
                                  mechanics_revision=self.rev)

    def plan(self):
        return NS(mechanics_revision=self.rev, pool_sha256=self.prepared.pool_sha256, model=NS(arm='B'),
                  self_moves=False)


@unittest.skipUnless(HAS_JAX, 'requires JAX (v5_device_backend imports it)')
class ReplacementPoolTests(_AdmittedPoolCase):
    def test_each_replacement_carries_an_unported_member_the_old_checks_let_through(self):
        self.assertEqual(self.mg.require_ported_pool(self.pool, self.metadata, context='control'),
                         self.ported.load().digest)
        bad = self.replacements['own receipt, same pool_sha256'][0]
        with self.assertRaises(self.mg.UnportedMechanics) as caught:
            self.mg.require_ported_pool(bad, self.metadata, context='control')
        self.assertEqual(caught.exception.findings, (self.ported.Finding(0, 0, 'move', 'assist', 'unported'),))
        # The pre-amendment RuntimeBackend check (_pool with rehash=False, pool_sha256 only) accepted both
        # ConstructorPool replacements.
        for label in ('own receipt, same pool_sha256', 'admitted receipt over other arrays'):
            pool = self.replacements[label][0]
            self.assertEqual(self.sp._pool(pool, rehash=False)['pool_sha256'], self.prepared.pool_sha256, label)
        self.assertEqual(self.mg._ADMITTED_PREPARED_POOLS[id(self.prepared)][1], self.pool.receipt_sha256)

    def test_runtime_backend_construction_requires_the_admitted_pool(self):
        backend = self.b.RuntimeBackend(self.prepared, self.pool)
        self.assertIs(backend.pool, self.pool)
        for label, (pool, message) in self.replacements.items():
            with self.subTest(label):
                with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                            r'^v5_device_backend\.RuntimeBackend: .*' + message):
                    self.b.RuntimeBackend(self.prepared, pool)

    def test_check_plan_requires_the_admitted_pool(self):
        backend = self.b.RuntimeBackend(self.prepared, self.pool)
        plan = self.plan()
        backend._plan = plan  # skip the first-plan label compilation; the pool check runs before it
        self.assertIsNone(backend.check_plan(plan))
        for label, (pool, message) in self.replacements.items():
            with self.subTest(label):
                backend.pool = pool
                with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                            r'^v5_device_backend\.RuntimeBackend\.check_plan: .*' + message):
                    backend.check_plan(plan)
                backend.pool = self.pool

    def test_collect_refuses_a_replacement_pool_before_construction(self):
        # RuntimeBackend._construct (the state_from_pool call) is reached only from collect, after check_plan.
        backend = self.b.RuntimeBackend(self.prepared, self.pool)
        plan = self.plan()
        backend._plan = plan
        batch = NS(games=(NS(team_indices=(0, 0)),), constructor_seed=5, gender_seed=None)
        for label, (pool, message) in self.replacements.items():
            with self.subTest(label):
                backend.pool = pool
                with (mock.patch.object(backend, '_construct',
                                        side_effect=AssertionError('replacement pool reached _construct')),
                      mock.patch.object(self.b.transition, 'state_from_pool',
                                        side_effect=AssertionError('replacement pool reached state_from_pool'))):
                    with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                                r'^v5_device_backend\.RuntimeBackend\.check_plan: .*' + message):
                        backend.collect(dict(plan=plan, batch=batch), None, None, lambda: None)
                backend.pool = self.pool

    def test_reconstruct_requires_the_admitted_pool(self):
        from pokezero import mechanics_revision, set_source
        decl = {'actors': []}
        set_source.write_declaration(decl, 'sets-24c80eef')
        mechanics_revision.write_declaration(decl, self.rev)
        args = (None, decl, (), (), {}, None, None, None, None)
        with mock.patch.object(self.b.transition, 'state_from_pool',
                               side_effect=AssertionError('reconstruct reached state_from_pool')):
            # The admitted pool passes the pool check and reaches the next, unrelated refusal (the inert tables
            # are player-view tables), so the pool check is not what stops it.
            with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                        r"^device_rollout_truth\.reconstruct:.*refuses player-view \('request'\) tables"):
                self.drt.reconstruct(self.prepared, self.pool, *args)
            for label, (pool, message) in self.replacements.items():
                with self.subTest(label):
                    with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                                r'^device_rollout_truth\.reconstruct pool: .*' + message):
                        self.drt.reconstruct(self.prepared, pool, *args)

    def test_an_unregistered_prepared_has_no_pool_binding(self):
        with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch, 'no admitted constructor pool binding'):
            self.mg.require_prepared_pool(object(), self.pool, context='unit')

    def test_stub_admitted_pool_is_the_only_exception_and_needs_a_replaced_pool_check(self):
        stub = NS(metadata=lambda: dict(self.metadata))
        # Unreplaced, source_provenance._pool admits only a ConstructorPool: production cannot record the stub value.
        with self.assertRaisesRegex(ValueError, r'^VERIFIED_CONSTRUCTOR_POOL_REQUIRED$'):
            self.prepare(stub)
        with mock.patch.object(self.sp, '_pool', return_value={'pool_sha256': POOL_SHA256}):
            stub_prepared = self.prepare(stub, tag=32)
        self.assertIs(self.mg._ADMITTED_PREPARED_POOLS[id(stub_prepared)][1], self.mg._STUB_ADMITTED_POOL)
        # Named exception, pre-amendment behaviour: a non-ConstructorPool passes ...
        self.assertIsNone(self.mg.require_prepared_pool(stub_prepared, NS(arrays={}), context='unit'))
        self.b.RuntimeBackend(stub_prepared, NS(arrays={}))
        # ... and a ConstructorPool must still carry prepared.pool_sha256.
        other = self.sp.ConstructorPool(self.pool.arrays, self.pool.metadata_json, *self._receipt('b' * 64))
        with self.assertRaisesRegex(ValueError, 'constructor pool receipt differs from prepared.pool_sha256'):
            self.b.RuntimeBackend(stub_prepared, other)

    def _receipt(self, pool_sha256):
        import json
        receipt = dict(json.loads(self.pool.receipt_json), pool_sha256=pool_sha256)
        return self.sp._json(receipt), self.sp._sha(receipt)

    def test_every_consumption_point_checks_the_pool_before_construction(self):
        def calls(function):
            found = {}
            for node in ast.walk(function):
                if isinstance(node, ast.Call):
                    name = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
                    found.setdefault(name, []).append(node.lineno)
            return found
        backend = ast.parse((ROOT / 'gpu_engine' / 'v5_device_backend.py').read_text(encoding='utf-8'))
        runtime = next(n for n in backend.body if isinstance(n, ast.ClassDef) and n.name == 'RuntimeBackend')
        methods = {n.name: n for n in runtime.body if isinstance(n, ast.FunctionDef)}
        for name in ('__init__', 'check_plan'):
            self.assertIn('require_prepared_pool', calls(methods[name]), name)
        # The only state_from_pool call is in _construct, which only collect calls, after check_plan.
        self.assertEqual([name for name, method in methods.items() if 'state_from_pool' in calls(method)],
                         ['_construct'])
        self.assertEqual([name for name, method in methods.items() if '_construct' in calls(method)], ['collect'])
        found = calls(methods['collect'])
        self.assertLess(min(found['check_plan']), min(found['_construct']))
        truth = ast.parse((ROOT / 'gpu_engine' / 'device_rollout_truth.py').read_text(encoding='utf-8'))
        found = calls(next(n for n in truth.body if isinstance(n, ast.FunctionDef) and n.name == 'reconstruct'))
        self.assertLess(max(found['require_prepared_pool']), min(found['state_from_pool']))


@unittest.skipUnless(HAS_JAX, 'requires JAX (the operational modules import it)')
class OperationalPathTests(_AdmittedPoolCase):
    """Second B00 amendment: a replacement pool handed over beside the admitted engine is refused on each of the four
    other operational paths, before its state_from_pool; the admitted pool passes that check."""

    def no_construction(self):
        return mock.patch.object(self.b.transition, 'state_from_pool',
                                 side_effect=AssertionError('reached state_from_pool'))

    def test_evaluation_bank_collect_requires_the_admitted_pool(self):
        from gpu_engine import v5_device_evaluation_bank as bank
        from pokezero import mechanics_revision, set_source
        # source_commit differs from the Prepared's ('e' * 40), so the admitted pool stops at the next, unrelated
        # refusal (the bank source binding), after the pool checks.
        plan = dict(source_sha256=self.prepared.source_sha256, pool_sha256=self.prepared.pool_sha256,
                    source_commit='f' * 40, category_vocabulary_sha256='c' * 64, category_count=4)
        set_source.write_declaration(plan, 'sets-24c80eef')
        mechanics_revision.write_declaration(plan, self.rev)
        with (mock.patch.object(bank.schema, 'declaration', return_value=(plan, (), (), None)),
              mock.patch.object(bank, '_publish', side_effect=AssertionError('published before the pool check')),
              self.no_construction()):
            with self.assertRaisesRegex(ValueError, r'^bank source/category binding differs$'):
                bank.collect('ref', self.prepared, self.pool, gender_policy=None)
            for label, (pool, message) in self.replacements.items():
                with self.subTest(label):
                    with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                                r'^v5_device_evaluation_bank\.collect pool: .*' + message):
                        bank.collect('ref', self.prepared, pool, gender_policy=None)

    def b4_backend(self, pool):
        from gpu_engine import b4_device_canary_collection as b4
        plan = NS(pool_sha256=self.prepared.pool_sha256, source_commit='e' * 40,
                  prepared_binding=self.prepared.source_sha256, max_requests=1)
        return b4.Backend(self.prepared, pool, gender_policy=object(), plan=plan, model_config=NS(to_dict=dict))

    def test_b4_canary_backend_construction_requires_the_admitted_pool(self):
        self.assertIs(self.b4_backend(self.pool).pool, self.pool)
        for label, (pool, message) in self.replacements.items():
            with self.subTest(label):
                with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                            r'^b4_device_canary_collection\.Backend: .*' + message):
                    self.b4_backend(pool)

    def test_b4_canary_backend_collect_refuses_a_swapped_pool_before_construction(self):
        from gpu_engine import b4_device_canary_collection as b4
        backend = self.b4_backend(self.pool)
        batch = NS(games=(NS(team_indices=(0, 0)),), constructor_seed=5)
        with (tempfile.TemporaryDirectory() as root,
              mock.patch.object(b4.champion, 'export', return_value={'checkpoint_sha256': 'x'}),
              mock.patch.object(b4.champion, 'load', return_value=({}, 'config', {})),
              mock.patch.object(b4.champion, 'config_from_checkpoint', return_value='config'),
              mock.patch.object(b4, 'file_sha', return_value='x'),
              self.no_construction()):
            def collect(index):
                backend.collect(batch, 'checkpoint', Path(root) / str(index), dataset_config=None, on_end=None,
                                check_progress=None)
            # The admitted pool passes the check and reaches construction.
            with self.assertRaisesRegex(AssertionError, 'reached state_from_pool'):
                collect(0)
            for index, (label, (pool, message)) in enumerate(self.replacements.items(), 1):
                with self.subTest(label):
                    backend.pool = pool
                    with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                                r'^b4_device_canary_collection\.Backend\.collect: .*' + message):
                        collect(index)
                    backend.pool = self.pool

    def test_s0_transfer_evaluate_requires_the_admitted_pool(self):
        from gpu_engine import s0_transfer_engine as s0
        args = (NS(category_vocabulary_sha256='c' * 64, label_vocabulary=None), [], {}, {})
        options = dict(run_sha='a' * 64, lanes=1, max_requests=1, publish=None)
        with (mock.patch.object(s0.rollout, 'compile_labels', side_effect=AssertionError('reached compile_labels')),
              self.no_construction()):
            # The admitted pool passes the check and reaches the label compilation, before any roster.
            with self.assertRaisesRegex(AssertionError, 'reached compile_labels'):
                s0.evaluate(self.prepared, self.pool, *args, **options)
            for label, (pool, message) in self.replacements.items():
                with self.subTest(label):
                    with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                                r'^s0_transfer_engine\.evaluate pool: .*' + message):
                        s0.evaluate(self.prepared, pool, *args, **options)

    def request_source_case(self, metadata):
        """A compiled request source record built from ``metadata`` (``_checked`` returns it), and a constructor call."""
        from gpu_engine import engine_request_source as source
        record = {'metadata': json.dumps(metadata, sort_keys=True)}

        def construct(pool):
            return source.construct_from_pool(pool, np.asarray([[0, 0]], np.int64), compiled=object(),
                                              stream_ids=np.asarray([1], np.int32), seed=3)
        return source, mock.patch.object(source, '_checked', return_value=record), construct

    def test_request_source_constructor_refuses_an_unported_generated_pool(self):
        from gpu_engine import engine_request_source as source
        metadata = dict(self.metadata, schema=source.OPERATIONAL_POOL_SCHEMA)
        good, bad = _constructor_pool(metadata, GOOD), _constructor_pool(metadata, BAD)
        _, checked, construct = self.request_source_case(metadata)
        with checked, self.no_construction():
            with self.assertRaisesRegex(AssertionError, 'reached state_from_pool'):
                construct(good)
            # The replacement carries the admitted metadata (anything else is refused by the existing metadata check)
            # and its own valid receipt over other arrays.
            with self.assertRaisesRegex(self.mg.UnportedMechanics,
                                        r'^engine_request_source\.construct_from_pool: 1 unported') as caught:
                construct(bad)
            self.assertEqual(caught.exception.findings, (self.ported.Finding(0, 0, 'move', 'assist', 'unported'),))
            # A replacement cannot choose the diagnostic branch: metadata other than the compiled source's refuses.
            with self.assertRaisesRegex(ValueError, '^actual constructor metadata differs from source producer$'):
                construct(_constructor_pool(self.metadata, BAD))

    def test_retained_driver_construct_reaches_the_same_refusal(self):
        from gpu_engine import engine_request_source as source, engine_retained_encoder_driver as driver
        metadata = dict(self.metadata, schema=source.OPERATIONAL_POOL_SCHEMA)
        _, checked, _ = self.request_source_case(metadata)
        r = dict(frame_witness_compiled=None, request_compiled=object(), execution_compiled=None,
                 kernel_risk_compiled=None)

        def construct(pool):
            return driver.construct(pool, np.asarray([[0, 0]], np.int64), prepared=object(),
                                    stream_ids=np.asarray([1], np.int32), seed=3)
        with mock.patch.object(driver, '_checked', return_value=r), checked, self.no_construction():
            with self.assertRaisesRegex(AssertionError, 'reached state_from_pool'):
                construct(_constructor_pool(metadata, GOOD))
            with self.assertRaisesRegex(self.mg.UnportedMechanics, r'^engine_request_source\.construct_from_pool: '):
                construct(_constructor_pool(metadata, BAD))

    def test_authored_component_pool_is_the_named_diagnostic_exception(self):
        # Metadata that explicitly names the diagnostic schema keeps the pre-amendment behaviour: the unported member
        # reaches construction, exactly as the owning/runtime witness fixtures' authored pools do.
        from gpu_engine import engine_request_source as source
        self.assertEqual(source.AUTHORED_COMPONENT_POOL_SCHEMA, 'authored-request-component')
        authored = dict(self.metadata, schema=source.AUTHORED_COMPONENT_POOL_SCHEMA)
        self.assertIsNone(source._require_ported_constructor_pool(_constructor_pool(authored, BAD), authored))
        _, checked, construct = self.request_source_case(authored)
        with checked, self.no_construction():
            with self.assertRaisesRegex(AssertionError, 'reached state_from_pool'):
                construct(_constructor_pool(authored, BAD))
        # The operational branch is decided only by the generated-pool schema.
        operational = dict(self.metadata, schema=source.OPERATIONAL_POOL_SCHEMA)
        with self.assertRaises(self.mg.UnportedMechanics):
            source._require_ported_constructor_pool(_constructor_pool(operational, BAD), operational)
        self.assertEqual(source.OPERATIONAL_POOL_SCHEMA, 'pokezero.gpu-team-pool.v1')

    def undeclared_schemas(self):
        """Metadata with no schema, and metadata whose schema names neither admitted path (each a label)."""
        from gpu_engine import engine_request_source as source
        self.assertNotIn('schema', self.metadata)
        unknown = {
            # The generator's stream header schema (not the packed pool's).
            'generator stream schema': 'pokezero.gpu-team-stream.v1',
            # Other hand-authored schema names in the tests: only the one diagnostic name selects that path.
            'other authored schema': 'literal-constructor',
            'authored, other case': source.AUTHORED_COMPONENT_POOL_SCHEMA.upper(),
            'operational, trailing space': source.OPERATIONAL_POOL_SCHEMA + ' ',
            'empty schema': '',
            'schema None': None,
            'schema not a str': ['pokezero.gpu-team-pool.v1'],
        }
        return {'missing schema': (self.metadata, 'constructor metadata names no schema'),
                **{label: (dict(self.metadata, schema=value), 'constructor metadata schema .* is neither')
                   for label, value in unknown.items()}}

    def test_missing_or_unknown_schema_is_a_named_refusal_not_the_diagnostic_path(self):
        from gpu_engine import engine_request_source as source
        self.assertEqual(source.UNDECLARED_CONSTRUCTOR_POOL_SCHEMA, 'UNDECLARED_CONSTRUCTOR_POOL_SCHEMA')
        prefix = r'^engine_request_source\.construct_from_pool: UNDECLARED_CONSTRUCTOR_POOL_SCHEMA: '
        for label, (metadata, detail) in self.undeclared_schemas().items():
            for member_label, member in (('ported member', GOOD), ('unported member', BAD)):
                with self.subTest(label=label, member=member_label):
                    pool = _constructor_pool(metadata, member)
                    # Direct check: refused by schema alone, whatever the members (not a ported-list finding).
                    with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch, prefix + detail) as caught:
                        source._require_ported_constructor_pool(pool, metadata)
                    self.assertNotIsInstance(caught.exception, self.mg.UnportedMechanics)
                    # Through the constructor, with a compiled source built from that same metadata (so the
                    # existing metadata-equality check passes): refused before any state is built.
                    _, checked, construct = self.request_source_case(metadata)
                    with checked, self.no_construction():
                        with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch, prefix + detail):
                            construct(pool)
        # A mapping is required at all.
        with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch, prefix + 'constructor metadata names no schema'):
            source._require_ported_constructor_pool(self.pool, None)

    def test_retained_driver_construct_refuses_missing_or_unknown_schema(self):
        from gpu_engine import engine_retained_encoder_driver as driver
        r = dict(frame_witness_compiled=None, request_compiled=object(), execution_compiled=None,
                 kernel_risk_compiled=None)
        for label, (metadata, detail) in self.undeclared_schemas().items():
            with self.subTest(label):
                _, checked, _ = self.request_source_case(metadata)
                with mock.patch.object(driver, '_checked', return_value=r), checked, self.no_construction():
                    with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                                r'^engine_request_source\.construct_from_pool: '
                                                r'UNDECLARED_CONSTRUCTOR_POOL_SCHEMA: ' + detail):
                        driver.construct(_constructor_pool(metadata, GOOD), np.asarray([[0, 0]], np.int64),
                                         prepared=object(), stream_ids=np.asarray([1], np.int32), seed=3)

    def test_each_path_checks_the_pool_before_construction(self):
        def calls(function):
            found = {}
            for node in ast.walk(function):
                if isinstance(node, ast.Call):
                    name = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
                    found.setdefault(name, []).append(node.lineno)
            return found

        def function(module, name, owner=None):
            tree = ast.parse((ROOT / 'gpu_engine' / module).read_text(encoding='utf-8'))
            body = tree.body if owner is None else next(
                n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner).body
            return next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
        for module, name, owner, check, consumer in (
                ('v5_device_evaluation_bank.py', 'collect', None, 'require_prepared_pool', 'state_from_pool'),
                ('b4_device_canary_collection.py', 'collect', 'Backend', 'require_prepared_pool', 'state_from_pool'),
                ('s0_transfer_engine.py', 'evaluate', None, 'require_prepared_pool', 'make_roster'),
                ('engine_request_source.py', 'construct_from_pool', None, '_require_ported_constructor_pool',
                 'state_from_pool')):
            with self.subTest(module=module, function=name):
                found = calls(function(module, name, owner))
                self.assertLess(max(found[check]), min(found[consumer]))
        self.assertIn('require_prepared_pool', calls(function('b4_device_canary_collection.py', '__init__', 'Backend')))
        found = calls(function('engine_request_source.py', 'construct_from_pool'))
        self.assertLess(max(found['dumps']), min(found['_require_ported_constructor_pool']))


class Lineage2SelectionTests(unittest.TestCase):
    """mechanics_guard explicitly selects the lineage-2 adapter for a shared-id vocabulary (id 1 '#noeffect') and
    requires the frozen sorted item order; legacy vocabularies keep the strict check_vocabulary."""

    def setUp(self):
        from gpu_engine import mechanics_guard, ported
        self.mg, self.ported = mechanics_guard, ported
        self.legacy = _vocabulary()
        self.frozen = list(ported.LINEAGE2_ITEMS)

    def metadata(self, items):
        return {'vocabulary': dict(self.legacy, items=list(items))}

    def arrays(self, metadata, member):
        return _arrays(metadata['vocabulary'], member)[0]

    def test_the_frozen_order(self):
        self.assertEqual(len(self.frozen), 63)
        self.assertEqual(self.frozen[:2], ['_none', '#noeffect'])
        self.assertEqual(self.frozen[2:], sorted(self.ported.GEN3_EFFECT_ITEMS | {'mail'}))
        self.assertTrue(self.ported.is_shared_item_vocabulary({'items': self.frozen}))
        self.assertFalse(self.ported.is_shared_item_vocabulary(self.legacy))
        self.assertFalse(self.ported.is_shared_item_vocabulary(None))

    def test_the_frozen_order_is_admitted_through_the_adapter(self):
        metadata = self.metadata(self.frozen)
        digest = self.ported.load().digest
        self.assertEqual(self.mg.require_ported_pool(self.arrays(metadata, GOOD), metadata, context='unit'), digest)
        # The shared no-effect item (id 1) is admitted like any of the 54; an unported move is still refused.
        shared = dict(GOOD, item='#noeffect')
        self.assertEqual(self.mg.require_ported_pool(self.arrays(metadata, shared), metadata, context='unit'), digest)
        with self.assertRaises(self.mg.UnportedMechanics) as caught:
            self.mg.require_ported_pool(self.arrays(metadata, BAD), metadata, context='unit')
        self.assertEqual(caught.exception.findings, (self.ported.Finding(0, 0, 'move', 'assist', 'unported'),))

    def test_the_same_items_in_another_order_are_refused(self):
        tail = self.frozen[2:]
        swapped = list(self.frozen)
        swapped[2], swapped[3] = swapped[3], swapped[2]
        orders = {
            'mail first': ['_none', '#noeffect', 'mail', *[i for i in tail if i != 'mail']],
            'reversed': ['_none', '#noeffect', *reversed(tail)],
            'two adjacent swapped': swapped,
        }
        for label, items in orders.items():
            with self.subTest(label):
                self.assertEqual(set(items), set(self.frozen))
                self.assertNotEqual(items, self.frozen)
                metadata = self.metadata(items)
                arrays = self.arrays(metadata, GOOD)
                rows = list(self.ported.members_from_arrays(arrays))
                for name, call in (
                        ('require_ported_pool', lambda: self.mg.require_ported_pool(arrays, metadata, context='unit')),
                        ('require_ported_team', lambda: self.mg.require_ported_team(rows, metadata, context='unit')),
                        ('ported_findings', lambda: self.mg.ported_findings(rows, metadata, context='unit'))):
                    with self.subTest(label=label, entry=name):
                        with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch,
                                                    r'^unit: lineage-2 items must be the frozen sorted order'):
                            call()
                with self.assertRaisesRegex(self.ported.PortedFragmentError, 'frozen sorted order'):
                    self.ported.admit_lineage2_vocabulary(metadata['vocabulary'])

    def test_the_adapter_refusals_still_apply_first(self):
        # A missing effect item is refused by the adapter's own check, not reported as an order difference.
        items = [i for i in self.frozen if i != 'leftovers']
        with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch, r"missing \['leftovers'\]"):
            self.mg.require_ported_pool(self.arrays(self.metadata(items), GOOD), self.metadata(items), context='unit')

    def test_legacy_vocabularies_keep_the_strict_check(self):
        self.assertEqual(self.mg.require_ported_pool(self.arrays(self.metadata(self.legacy['items']), GOOD),
                                                     self.metadata(self.legacy['items']), context='unit'),
                         self.ported.load().digest)
        # A vocabulary missing an id the list names (Poke Ball, a B00 no-op item) is still refused by check_vocabulary.
        self.assertIn('pokeball', self.ported.load().noop_items)
        short = [i for i in self.legacy['items'] if i != 'pokeball']
        with self.assertRaisesRegex(self.mg.EngineMechanicsMismatch, 'not vocabulary ids'):
            self.mg.require_ported_pool(self.arrays(self.metadata(short), GOOD), self.metadata(short), context='unit')


if __name__ == '__main__':
    unittest.main()
