"""Gen 3 batch B00 amendment: a pool consumed beside an admitted Prepared must be the verified pool the Prepared was
admitted with (gpu_engine/mechanics_guard.py require_prepared_pool).

build_admitted_prepared runs the ported check on the pool it is given. Before this amendment a separately supplied
replacement pool could then reach transition.state_from_pool beside that admitted Prepared:
- v5_device_backend.RuntimeBackend checked a receipt only for a ConstructorPool, only its pool_sha256 (a field a
  replacement can copy) and never re-hashed the arrays; any other object passed;
- device_rollout_truth.reconstruct checked the Prepared and never the pool.
Each replacement below carries the unported move Fly. Each consumption point must refuse it before construction:
RuntimeBackend.__init__, RuntimeBackend.check_plan (which RuntimeBackend.collect runs before _construct, the only
state_from_pool call) and device_rollout_truth.reconstruct.

Isolation: the December belief-source check (require_engine_belief_source) is replaced by a fixed answer, and the table
compilers by inert tables, as in tests/test_engine_mechanics_guard.py; every pool, receipt, ported and admission check
runs unpatched. The diagnostic exception STUB_ADMITTED_POOL is tested as named and unreachable without a replaced
source_provenance._pool.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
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
# Fly: named by W02's conditional (so a vocabulary id) and admitted by no fragment.
BAD = dict(GOOD, moves=('fly', 'surf', 'thunderbolt', 'thunderwave'))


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
class ReplacementPoolTests(unittest.TestCase):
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

    def test_each_replacement_carries_an_unported_member_the_old_checks_let_through(self):
        self.assertEqual(self.mg.require_ported_pool(self.pool, self.metadata, context='control'),
                         self.ported.load().digest)
        bad = self.replacements['own receipt, same pool_sha256'][0]
        with self.assertRaises(self.mg.UnportedMechanics) as caught:
            self.mg.require_ported_pool(bad, self.metadata, context='control')
        self.assertEqual(caught.exception.findings, (self.ported.Finding(0, 0, 'move', 'fly', 'unported'),))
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


if __name__ == '__main__':
    unittest.main()
