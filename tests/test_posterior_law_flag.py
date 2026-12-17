"""K3: workstream P's set_posterior_law declaration through the V2 run (pokezero.posterior_law_flag), flag-off bitwise.

- the declaration's values: absent / None = off, 2 or 3; a bool, 1, 4 or a string is refused;
- off documents carry no key: the plan manifest, the actor contract's identity, namespace and encoder masks, the cache
  payload, the trainer checkpoint's metadata, the actor archive's metadata;
- a declared law joins the encoder's fold-state binding (it is not encode-only); absent and None compile the same binding;
- the plan, the contract and the compiled catalog agree; the Python routes fail closed; trainer resume and actor loads
  refuse a different law (a branch's first load may read a parent saved without it);
- read independently of self_moves and of the calculator: no flag implies another.
"""
from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from _showdown_root import requires_showdown
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

HAS_JAX = importlib.util.find_spec('jax') is not None
HAS_TORCH = importlib.util.find_spec('torch') is not None


class FlagTests(unittest.TestCase):
    def test_values(self):
        from pokezero import posterior_law_flag as law
        for value in (None, 2, 3):
            self.assertEqual(law.check(value), value)
        for value in (True, False, 0, 1, 4, '3', 3.0):
            with self.assertRaisesRegex(ValueError, 'must be absent or one of'):law.check(value)

    def test_documents_record_the_key_only_when_declared(self):
        from pokezero import posterior_law_flag as law
        self.assertEqual(law.write({'a': 1}, None), {'a': 1})
        self.assertEqual(law.write({'a': 1}, 3), {'a': 1, 'set_posterior_law': 3})
        self.assertIsNone(law.read({'a': 1}))
        self.assertEqual(law.read({'set_posterior_law': 2}), 2)
        with self.assertRaisesRegex(ValueError, 'must carry a version'):law.read({'set_posterior_law': None})
        law.require_equal(None, None, context='t')
        law.require_equal(3, 3, context='t')
        for a, b in ((None, 3), (3, None), (2, 3)):
            with self.assertRaisesRegex(ValueError, 'differs'):law.require_equal(a, b, context='t')


class MaskTests(unittest.TestCase):
    def test_python_masks_and_cache_payload(self):
        from pokezero.observation import ObservationFeatureMasks, DEFAULT_OBSERVATION_FEATURE_MASKS
        from pokezero.dataset import _feature_masks_payload
        self.assertIsNone(DEFAULT_OBSERVATION_FEATURE_MASKS.set_posterior_law)
        off = ObservationFeatureMasks(self_moves=False)
        self.assertNotIn('set_posterior_law', _feature_masks_payload(off))
        on = replace(off, set_posterior_law=3)
        self.assertEqual(_feature_masks_payload(on)['set_posterior_law'], 3)
        self.assertEqual({k: v for k, v in _feature_masks_payload(on).items() if k != 'set_posterior_law'},
                         _feature_masks_payload(off))
        for value in (True, 1, '2'):
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):replace(off, set_posterior_law=value)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_device_masks(self):
        from gpu_engine import v4_encoder as e
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        base = dict(CHAMPION_CONTRACT['feature_masks'])
        self.assertIn('set_posterior_law', e.OPTIONAL_KEYS)
        self.assertNotIn('set_posterior_law', e.ENCODE_ONLY)       # fold-changing: joins the binding
        self.assertIsNone(e.Masks.from_checkpoint(base).set_posterior_law)
        self.assertIsNone(e.Masks.from_checkpoint(dict(base, set_posterior_law=None)).set_posterior_law)
        self.assertEqual(e.Masks.from_checkpoint(dict(base, set_posterior_law=3)).set_posterior_law, 3)
        for value in (True, 1, 4):
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                e.Masks.from_checkpoint(dict(base, set_posterior_law=value))


class ContractTests(unittest.TestCase):
    def test_off_identity_is_unchanged_and_on_differs(self):
        from pokezero.live_protocol_actor import ActorContract, _canonical, _sha
        champion = ActorContract.champion()
        self.assertIsNone(champion.set_posterior_law)
        # The optional contract fields, each omitted from the identity at its off/default value so the champion's
        # (April) identity stays the pre-option document byte for byte. switch_legality joined them with the player-view
        # switch legality convention (live_protocol_actor.ActorContract: 'execution' is the April default and is
        # omitted; declared December contracts carry 'request'). A new contract field must be added here deliberately.
        optional = {'self_moves': False, 'set_posterior_law': None, 'set_source': None, 'mechanics_revision': None,
                    'switch_legality': 'execution'}
        self.assertEqual({k: champion.__dict__[k] for k in optional}, optional)
        legacy = {k: v for k, v in champion.__dict__.items() if k not in optional}
        self.assertEqual(champion.identity(), legacy)
        self.assertEqual(champion.namespace, _sha(_canonical(legacy)))
        self.assertNotIn('switch_legality', champion.identity())
        self.assertNotIn('switch_legality', champion.encoder_masks())
        # Negative control: an identity that recorded any optional field at its off value would be a different
        # namespace, so the equalities above catch a real drift of the off identity.
        for key, value in optional.items():
            self.assertNotEqual(_sha(_canonical(dict(legacy, **{key: value}))), champion.namespace, key)
        self.assertNotIn('set_posterior_law', champion.encoder_masks())
        on = replace(champion, set_posterior_law=3)
        self.assertEqual(on.identity(), dict(legacy, set_posterior_law=3))
        self.assertNotEqual(on.namespace, champion.namespace)
        self.assertEqual(on.encoder_masks(), dict(champion.encoder_masks(), set_posterior_law=3))
        # independent of self_moves
        both = replace(champion, set_posterior_law=2, self_moves=True)
        self.assertEqual(both.encoder_masks(), dict(champion.feature_masks, self_moves=True, set_posterior_law=2))
        for value in (True, 1, '3'):
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):replace(champion, set_posterior_law=value)


class PlanTests(unittest.TestCase):
    def test_declaration_round_trip_and_off_identity(self):
        import test_v5_worker as fx
        authored = fx.WorkerTests()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe, contract, document, runtime, _ = authored.fixture(root)
            self.assertIsNone(recipe.set_posterior_law)
            self.assertNotIn('set_posterior_law', recipe.manifest())
            self.assertIsNone(authored.load(document, runtime, contract).plan.set_posterior_law)
            from pokezero.posterior_law_flag import run_declaration
            for law in (2, 3):
                on = replace(recipe, set_posterior_law=law)
                self.assertEqual(on.manifest()['set_posterior_law'], law)
                self.assertEqual(on.manifest()['set_posterior_law_sha256'], run_declaration(law)[1])
                self.assertEqual({k: v for k, v in on.manifest().items()
                                  if k not in ('set_posterior_law', 'set_posterior_law_sha256')}, recipe.manifest())
                loaded = authored.load(fx.record(root / f'plan-{law}.json', on.manifest()), runtime, contract).plan
                self.assertEqual(loaded, on)
                # a declaration whose law hash is not this source's law (stale, or missing) is refused
                for sha in ('a' * 64, None):
                    stale = dict(on.manifest(), set_posterior_law_sha256=sha)
                    if sha is None:
                        stale.pop('set_posterior_law_sha256')
                    with self.assertRaisesRegex(ValueError, 'full original plan differs'):
                        authored.load(fx.record(root / f'plan-{law}-{sha}.json', stale), runtime, contract)
            both = replace(recipe, set_posterior_law=3, self_moves=True)
            loaded = authored.load(fx.record(root / 'plan-both.json', both.manifest()), runtime, contract).plan
            self.assertEqual((loaded.self_moves, loaded.set_posterior_law), (True, 3))
            for value, message in ((None, 'full original plan differs'), (1, 'must be absent or one of'),
                                   (True, 'must be absent or one of')):
                bad = fx.record(root / f'plan-{value}.json', dict(recipe.manifest(), set_posterior_law=value))
                with self.assertRaisesRegex(ValueError, message):authored.load(bad, runtime, contract)

    def test_python_routes_when_declared(self):
        # The retained-engine route (v5_worker.prepare_runtime) still refuses a law plan. The owning Python collector
        # (v5_python_backend) serves it through the live actor's law seam: its law gate is gone, so with no runtime it
        # fails on reading the runtime next; self_moves still refuses there.
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import v5_worker as w, v5_python_backend as python
        dec_inputs = SimpleNamespace(plan=SimpleNamespace(self_moves=False, set_posterior_law=3, pool_sha256='p' * 64,
                                                          mechanics_revision=ENGINE_MECHANICS_REVISION))
        with self.assertRaisesRegex(ValueError, 'device route only'):w.prepare_runtime(dec_inputs)
        inputs = SimpleNamespace(plan=SimpleNamespace(self_moves=False, set_posterior_law=3, pool_sha256='p' * 64))
        with self.assertRaisesRegex(AttributeError, 'runtime'):python.prepare(inputs)
        both = SimpleNamespace(plan=SimpleNamespace(self_moves=True, set_posterior_law=3, pool_sha256='p' * 64))
        with self.assertRaisesRegex(ValueError, 'device route only'):python.prepare(both)


class _Stop(Exception):
    pass


@unittest.skipUnless(HAS_JAX, 'requires isolated JAX')
class DeviceRuntimeTests(unittest.TestCase):
    """prepare_device_runtime passes the plan's law to the encoder as the contract's masks (compile_encoder captured)."""

    def masks_for(self, plan):
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import v5_worker as w
        from pokezero.live_protocol_actor import ActorContract
        declared = ActorContract.for_set_source('sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION)
        captured = {}

        def compile_encoder(source, dex, vocabulary, *, simulator_revision, checkpoint_sha256, feature_masks):
            captured.update(feature_masks)
            raise _Stop()
        source = SimpleNamespace(metadata=SimpleNamespace(source_hash=declared.belief_set_source_hash))
        runtime = dict(showdown=dict(root='/unit/showdown', commit=ENGINE_MECHANICS_REVISION),
                       set_source=dict(name='sets-24c80eef', root='/unit/december'),
                       mechanics_revision=ENGINE_MECHANICS_REVISION)
        inputs = SimpleNamespace(runtime=runtime, plan=plan,
                                 vocabulary=dict(tokens=['a'], oov_buckets=1, aliases={}))
        with (mock.patch.object(w, 'verify_mechanics_checkout', return_value=SimpleNamespace(dex=object())),
              mock.patch('pokezero.declared_binding.checked_dex', return_value=object()),
              mock.patch.object(w, 'declared_tables', return_value=SimpleNamespace(world=SimpleNamespace(source=source))),
              mock.patch('pokezero.dex.load_showdown_dex_cached', return_value=object()),
              mock.patch('gpu_engine.public_belief.compile_source', return_value=object()),
              mock.patch('gpu_engine.v4_encoder.compile_encoder', side_effect=compile_encoder)):
            with self.assertRaises(_Stop):
                w.prepare_device_runtime(inputs)
        return captured

    def test_plan_law_reaches_the_encoder_masks(self):
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero.live_protocol_actor import ActorContract
        off = ActorContract.for_set_source('sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION).encoder_masks()
        base = dict(pool_sha256='p' * 64, set_source='sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION)
        self.assertEqual(self.masks_for(SimpleNamespace(**base)), off)
        self.assertEqual(self.masks_for(SimpleNamespace(**base, self_moves=False, set_posterior_law=None)), off)
        self.assertEqual(self.masks_for(SimpleNamespace(**base, self_moves=False, set_posterior_law=3)),
                         dict(off, set_posterior_law=3))


@requires_showdown('the encoder fixture compiles its catalog from a pokemon-showdown checkout')
@unittest.skipUnless(HAS_JAX, 'requires isolated JAX')
class EncoderBindingTests(unittest.TestCase):
    """A declared law joins the fold-state binding; absent and None compile the same binding (test_self_moves_encoders'
    fixture source)."""

    def test_binding(self):
        import numpy as np
        import test_self_moves_encoders as fx
        from gpu_engine import public_belief, v4_encoder
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        f = fx.fixture()
        masks = dict(CHAMPION_CONTRACT['feature_masks'])
        compiled = public_belief.compile_source(f['source'])
        catalogs = {name: v4_encoder.compile_encoder(compiled, f['dex'], f['vocab'], checkpoint_sha256='a' * 64,
                                                     feature_masks=value, simulator_revision=ENGINE_MECHANICS_REVISION)
                    for name, value in (('absent', masks), ('none', dict(masks, set_posterior_law=None)),
                                        ('law3', dict(masks, set_posterior_law=3)), ('law2', dict(masks, set_posterior_law=2)))}
        binding = {k: np.asarray(v.binding) for k, v in catalogs.items()}
        self.assertIsNone(catalogs['absent'].masks.set_posterior_law)
        self.assertEqual(catalogs['law3'].masks.set_posterior_law, 3)
        self.assertTrue(np.array_equal(binding['absent'], binding['none']))
        self.assertFalse(np.array_equal(binding['absent'], binding['law3']))
        self.assertFalse(np.array_equal(binding['law2'], binding['law3']))


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TrainerTests(unittest.TestCase):
    def test_checkpoint_records_and_resume_checks_the_law(self):
        import test_v2_trainer as tt
        from pokezero import v2_trainer as v2
        from pokezero.posterior_law_flag import run_declaration
        model, loss, train = tt.configurations()
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for law in (None, 3):
                runtime = v2.create(model, loss, train, enable_v5=True, self_moves=True, set_posterior_law=law)
                metadata = v2._v5_metadata(runtime)
                self.assertEqual(metadata.get('set_posterior_law', 'absent'), 'absent' if law is None else law)
                self.assertEqual(metadata.get('set_posterior_law_sha256', 'absent'),
                                 'absent' if law is None else run_declaration(law)[1])
                paths[law] = Path(directory) / f'law-{law}.pt'
                v2.save_checkpoint(paths[law], runtime)
            self.assertEqual(v2.load_checkpoint(paths[3], enable_v5=True, set_posterior_law=3).set_posterior_law, 3)
            self.assertIsNone(v2.load_checkpoint(paths[None], enable_v5=True).set_posterior_law)
            for path, law in ((paths[3], None), (paths[3], 2), (paths[None], 3)):
                with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                    v2.load_checkpoint(path, enable_v5=True, set_posterior_law=law)
            # a branch's first load may read a parent saved without the law
            branched = v2.load_checkpoint(paths[None], enable_v5=True, set_posterior_law=3, law_warm_start=True)
            self.assertEqual(branched.set_posterior_law, 3)
            with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                v2.load_checkpoint(paths[3], enable_v5=True, set_posterior_law=2, law_warm_start=True)
            # the law's constants changed since the checkpoint (a different law hash for the same version): refused
            with mock.patch('pokezero.posterior_law_flag.run_declaration', return_value=(3, 'f' * 64)):
                with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                    v2.load_checkpoint(paths[3], enable_v5=True, set_posterior_law=3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ActorLoadTests(unittest.TestCase):
    def test_fused_actor_load_follows_the_plan(self):
        from gpu_engine import v2_fused
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source
        from pokezero.posterior_law_flag import run_declaration
        model = object()
        dec = {}
        set_source.write_declaration(dec, 'sets-24c80eef')
        mechanics_revision.write_declaration(dec, ENGINE_MECHANICS_REVISION)
        declared = lambda law: dict(dec, set_posterior_law=law, set_posterior_law_sha256=run_declaration(law, 'sets-24c80eef')[1])
        cases = ((dict(dec), None, True), (declared(3), 3, True), (dict(dec), 3, True),      # pre-law history admitted
                 (declared(3), None, False), (declared(2), 3, False), (dict(dec, set_posterior_law=3), 3, False),
                 (dict(declared(3), set_posterior_law_sha256='a' * 64), 3, False))   # another law hash
        for meta, law, ok in cases:
            snapshot = SimpleNamespace(archive='a.npz', archive_sha256='a' * 64, checkpoint_sha256='b' * 64, iteration=2)
            plan = SimpleNamespace(model=SimpleNamespace(category_vocabulary_sha256='c' * 64,
                label_vocabulary=SimpleNamespace(sha256='d' * 64)), self_moves=False, set_posterior_law=law,
                set_source='sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION)
            with (mock.patch('gpu_engine.v5_model.load', return_value=(model, plan.model, meta)),
                  mock.patch('gpu_engine.private_self_moves.checked_actor_initializer', return_value=None),
                  mock.patch('gpu_engine.private_self_moves.check_run_actor', return_value=None)):
                if ok:
                    self.assertIs(v2_fused.load_actor(plan, snapshot, '/unit'), model)
                else:
                    with self.assertRaisesRegex(ValueError, 'set_posterior_law'):v2_fused.load_actor(plan, snapshot, '/unit')


if __name__ == '__main__':
    unittest.main()
