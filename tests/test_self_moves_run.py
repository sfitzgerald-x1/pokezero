"""V2 self_moves through a V5/V2 run: the plan declares it and the run follows it.

- Plan.self_moves: off manifests carry no key (declarations, resume and identity unchanged); an on declaration loads as an
  on plan; a present false or non-bool value is refused (no default or discarded field);
- prepare_device_runtime compiles the plan's declaration into the catalog and so into the device tables (on tables for an
  on plan, off for an off plan or a bare pool binding);
- the Python routes, the device backend's plan check, actor loads and the unthreaded gate tools fail closed on a mismatch.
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


class PlanDeclarationTests(unittest.TestCase):
    def test_declaration_round_trip_and_off_identity(self):
        import test_v5_worker as fx
        authored = fx.WorkerTests()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe, contract, document, runtime, _ = authored.fixture(root)
            self.assertIs(recipe.self_moves, False)
            self.assertNotIn('self_moves', recipe.manifest())
            self.assertIs(authored.load(document, runtime, contract).plan.self_moves, False)
            on = replace(recipe, self_moves=True)
            self.assertIs(on.manifest()['self_moves'], True)
            self.assertEqual({k: v for k, v in on.manifest().items() if k != 'self_moves'}, recipe.manifest())
            loaded = authored.load(fx.record(root / 'plan-on.json', on.manifest()), runtime, contract).plan
            self.assertEqual(loaded, on)
            for value, message in ((False, 'full original plan differs'), ('yes', 'explicit bool self_moves')):
                bad = fx.record(root / f'plan-{value}.json', dict(recipe.manifest(), self_moves=value))
                with self.assertRaisesRegex(ValueError, message):authored.load(bad, runtime, contract)
            with self.assertRaisesRegex(ValueError, 'explicit bool self_moves'):replace(recipe, self_moves=1)

    def test_python_routes_fail_closed_when_on(self):
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import v5_worker as w, v5_python_backend as python
        dec_inputs = SimpleNamespace(plan=SimpleNamespace(self_moves=True, pool_sha256='p' * 64,
                                                          mechanics_revision=ENGINE_MECHANICS_REVISION))
        with self.assertRaisesRegex(ValueError, 'device route only'):w.prepare_runtime(dec_inputs)
        inputs = SimpleNamespace(plan=SimpleNamespace(self_moves=True, pool_sha256='p' * 64))
        with self.assertRaisesRegex(ValueError, 'device route only'):python.prepare(inputs)


@requires_showdown('the synthetic fixture compiles its catalog from a pokemon-showdown checkout')
@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class DeviceRuntimeTests(unittest.TestCase):
    """prepare_device_runtime over the synthetic seven-species fixture: real compile_source / compile_encoder, the
    champion contract (its masks, exact_state on) rebound to the fixture source, the pool and backend preparation
    patched; the prepared device tables are compiled from the catalog it builds."""

    @classmethod
    def setUpClass(cls):
        import test_v2_offline_view_parity as fx
        cls.f = fx.fixture()

    def prepare(self, plan):
        from types import MappingProxyType
        from pokezero import set_source, v5_worker as w
        from pokezero.live_protocol_actor import _vocab_sha
        from pokezero.v5_phasec import category_binding
        from gpu_engine import engine_device_observation as encoder
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        f = self.f
        vocabulary = f.catalog.vocabulary
        base_record = set_source.LINEAGES['sets-24c80eef']
        record = base_record._replace(
            category_vocabulary_sha256=_vocab_sha(vocabulary),
            category_vocabulary_binding=category_binding(vocabulary),
            category_vocab_size=vocabulary.size,
        )
        source = replace(f.source, metadata=replace(f.source.metadata, source_hash=record.source_hash))
        captured = {}

        def prepare(catalog, source, pool, *, source_commit, mechanics_revision=None):
            captured.update(catalog=catalog, tables=encoder.compile_tables(f.metadata, catalog=catalog))
            return 'prepared'
        inputs = SimpleNamespace(
            runtime=dict(
                showdown=dict(root='/unit/showdown', commit=ENGINE_MECHANICS_REVISION, compiled_tree_sha256='d' * 64),
                set_source=dict(name='sets-24c80eef', root='/unit/december'),
                mechanics_revision=ENGINE_MECHANICS_REVISION,
                constructor_pool=dict(path='/unit/pool'), source_commit='a' * 40,
            ),
            plan=plan,
            vocabulary=dict(tokens=list(vocabulary.tokens), oov_buckets=vocabulary.oov_buckets, aliases=dict(vocabulary.aliases)),
        )
        with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({'sets-24c80eef': record})):
            gen = set_source.set_generator('sets-24c80eef')
            pool = SimpleNamespace(metadata=lambda: dict(
                compiled_tree=dict(sha256='d' * 64),
                source_commit_label=ENGINE_MECHANICS_REVISION,
                set_generator=gen,
                set_generator_sha256=set_source.set_generator_sha256(gen),
            ))
            with (mock.patch.object(w, 'verify_mechanics_checkout', return_value=SimpleNamespace(dex=f.catalog.dex)),
                  mock.patch('pokezero.declared_binding.checked_dex', return_value=f.catalog.dex),
                  mock.patch.object(w, 'declared_tables', return_value=SimpleNamespace(world=SimpleNamespace(source=source))),
                  mock.patch('gpu_engine.source_provenance.load_constructor_pool', return_value=pool),
                  mock.patch('gpu_engine.source_provenance._pool', return_value=dict(pool_sha256='p' * 64)),
                  mock.patch('gpu_engine.v5_device_backend.prepare', side_effect=prepare)):
                self.assertEqual(w.prepare_device_runtime(inputs), ('prepared', pool, None, None))
        return captured

    def test_an_on_plan_compiles_on_tables(self):
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        base = dict(pool_sha256='p' * 64, set_source='sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION)
        for plan, want in ((SimpleNamespace(**base, self_moves=True), True),
                           (SimpleNamespace(**base, self_moves=False), False),
                           (SimpleNamespace(**base), False)):          # a gate script's bare pool binding
            got = self.prepare(plan)
            self.assertIs(got['catalog'].masks.self_moves, want)
            self.assertEqual(got['tables'].belief.self_moves is not None, want)


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class RunChecksTests(unittest.TestCase):
    def test_device_backend_refuses_a_plan_that_differs_from_its_tables(self):
        from typing import NamedTuple
        from gpu_engine import v5_device_backend
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from gpu_engine.v5_device_backend import RuntimeBackend
        from pokezero import mechanics_revision, set_source
        class _Eng(NamedTuple):
            tag: int
        class _Features(NamedTuple):
            switch_legality: str = 'request'
        class _Obs(NamedTuple):
            belief: object
            features: _Features = _Features()
        meta = {'source_commit_label': ENGINE_MECHANICS_REVISION}
        set_source.write_declaration(meta, 'sets-24c80eef')
        mechanics_revision.write_declaration(meta, ENGINE_MECHANICS_REVISION)
        from test_engine_mechanics_guard import _real_december_sources
        raw_src, compiled_src = _real_december_sources()
        for catalog_on, plan_on in ((False, True), (True, False)):
            source = raw_src
            cat = SimpleNamespace(source=compiled_src, vocabulary=SimpleNamespace(size=7),
                                  masks=SimpleNamespace(self_moves=catalog_on, switch_legality='request'))
            pool = SimpleNamespace(metadata=lambda: dict(meta))
            with (mock.patch.object(v5_device_backend.source_provenance, '_pool', return_value={'pool_sha256': 'p' * 64}),
                  mock.patch.object(v5_device_backend.transition, 'tables_from_metadata', return_value=_Eng(1 if catalog_on else 2)),
                  mock.patch.object(v5_device_backend.encoder, 'compile_tables', return_value=_Obs(None)),
                  mock.patch('pokezero.v5_phasec.category_binding', return_value='c' * 64)):
                prepared = v5_device_backend.prepare(cat, source, pool, source_commit='a' * 40,
                                                     mechanics_revision=ENGINE_MECHANICS_REVISION)
            backend = RuntimeBackend(prepared, None)
            plan = SimpleNamespace(model=SimpleNamespace(arm='B'), pool_sha256='p' * 64, self_moves=plan_on,
                set_source='sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION)
            with self.assertRaisesRegex(ValueError, 'differs from the plan declaration'):backend.check_plan(plan)

    def test_run_actor_declarations(self):
        """An on archive in an off run is refused; an on run's own exports are on, and only its initial snapshot (the
        checkpoint it starts from) may be off: the plan's declaration wins."""
        from gpu_engine.private_self_moves import check_run_actor
        on, off = {'self_moves': True}, {}
        for meta, plan_on, iteration, ok in ((off, False, 0, True), (on, True, 3, True), (off, True, -1, False), (on, True, -1, True),
                                             (off, True, 0, False), (on, False, -1, False), (on, False, 2, False)):
            if ok:check_run_actor(meta, plan_self_moves=plan_on, iteration=iteration, context='t')
            else:
                with self.assertRaisesRegex(ValueError, 'differs from the plan'):
                    check_run_actor(meta, plan_self_moves=plan_on, iteration=iteration, context='t')

    def test_fused_actor_load_follows_the_plan(self):
        from gpu_engine import v2_fused
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source
        model = object()
        dec = {}
        set_source.write_declaration(dec, 'sets-24c80eef')
        mechanics_revision.write_declaration(dec, ENGINE_MECHANICS_REVISION)
        for meta, plan_on, iteration, ok in ((dict(dec), False, 0, True), (dict(dec, self_moves=True), True, 0, True),
                                             (dict(dec), True, -1, False), (dict(dec, self_moves=True), False, -1, False), (dict(dec), True, 0, False)):
            snapshot = SimpleNamespace(archive='a.npz', archive_sha256='a' * 64, checkpoint_sha256='b' * 64, iteration=iteration)
            plan = SimpleNamespace(model=SimpleNamespace(category_vocabulary_sha256='c' * 64,
                label_vocabulary=SimpleNamespace(sha256='d' * 64)), self_moves=plan_on,
                set_source='sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION)
            with mock.patch('gpu_engine.v5_model.load', return_value=(model, plan.model, meta)):
                if ok:self.assertIs(v2_fused.load_actor(plan, snapshot, '/unit'), model)
                else:
                    message='verified original initializer' if plan_on and iteration==-1 else 'differs from the plan'
                    with self.assertRaisesRegex(ValueError, message):v2_fused.load_actor(plan, snapshot, '/unit')

    def test_unthreaded_tools_refuse_an_on_archive(self):
        from gpu_engine.private_self_moves import refuse_unthreaded
        refuse_unthreaded({}, context='t');refuse_unthreaded(None, context='t');refuse_unthreaded({'self_moves': False}, context='t')
        with self.assertRaisesRegex(ValueError, 'not threaded through this tool'):refuse_unthreaded({'self_moves': True}, context='t')

    def test_unthreaded_tools_refuse_on_plans_or_catalogs(self):
        from gpu_engine.private_self_moves import refuse_unthreaded
        for plan_on, catalog_on in ((False, False), (True, False), (False, True), (True, True)):
            plan = SimpleNamespace(self_moves=plan_on)
            catalog = SimpleNamespace(masks=SimpleNamespace(self_moves=catalog_on))
            with self.subTest(plan_on=plan_on, catalog_on=catalog_on):
                if plan_on or catalog_on:
                    with self.assertRaisesRegex(ValueError, 'not threaded through this tool'):
                        refuse_unthreaded({}, plan=plan, catalog=catalog, context='t')
                else:
                    refuse_unthreaded({}, plan=plan, catalog=catalog, context='t')

    def test_champion_search_refuses_before_actor_or_backend_use(self):
        import json
        from gpu_engine import v2_search_head_to_head as search
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source
        dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION}
        set_source.write_declaration(dec_meta, 'sets-24c80eef')
        mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
        with tempfile.TemporaryDirectory() as tmp:
            champion = ['--config', 'unused.json', '--out', tmp, '--b-run', 'champion', '--b-iteration', '0', '--reduction', 'none', '--label', 'unit',
                '--champion-archive', 'c.npz', '--champion-archive-sha256', 'a'*64, '--champion-checkpoint-sha256', 'b'*64]
            for plan_on, catalog_on in ((True, False), (False, True), (True, True)):
                context = dict(plan=SimpleNamespace(self_moves=plan_on, set_source='sets-24c80eef',
                    mechanics_revision=ENGINE_MECHANICS_REVISION),
                    prepared=SimpleNamespace(metadata_json=json.dumps(dec_meta),
                        catalog=SimpleNamespace(masks=SimpleNamespace(self_moves=catalog_on))))
                with self.subTest(plan_on=plan_on, catalog_on=catalog_on), \
                        mock.patch('gpu_engine.v2_fused.prepare', return_value=context), \
                        mock.patch.object(search, 'snapshot', side_effect=AssertionError('actor loaded')), \
                        mock.patch.object(search, 'champion_setup', side_effect=AssertionError('champion loaded')), \
                        mock.patch('gpu_engine.v5_device_backend.RuntimeBackend', side_effect=AssertionError('backend constructed')):
                    with self.assertRaisesRegex(ValueError, 'not threaded through this tool'):
                        search.main(champion)


@requires_showdown('the synthetic fixture compiles its catalog from a pokemon-showdown checkout')
@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class ServingEndpointTests(unittest.TestCase):
    """V5 serving and evaluation take the archive's declaration (load_factory -> take_declaration): an on archive is served
    and evaluated on, an off archive off. The archive load, the encoder functions and the V5 observation adapter are
    patched; the catalog is the synthetic fixture's (real compile_encoder)."""

    @classmethod
    def setUpClass(cls):
        import test_v2_offline_view_parity as fx
        cls.f = fx.fixture()

    def contract(self, **changes):
        from pokezero.live_protocol_actor import ActorContract, _vocab_sha
        return replace(ActorContract.champion(), belief_set_source_hash=self.f.source.metadata.source_hash,
                       category_vocab_sha256=_vocab_sha(self.f.catalog.vocabulary), **changes)

    def catalog(self, contract):
        from gpu_engine import v4_encoder
        f = self.f
        return v4_encoder.compile_encoder(f.catalog.source, f.catalog.dex, f.catalog.vocabulary,
            checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks(),
            simulator_revision=contract.showdown_revision)

    def loading(self, meta, *, model_sha256, category_sha256, archive_sha256, size):
        """Patches under which load_factory reaches a real Factory: the archive load returns `meta` and a config whose
        bindings the caller's contract and expectations match."""
        from contextlib import ExitStack
        from gpu_engine import v5_live_protocol as v5
        config = SimpleNamespace(metadata=lambda: {'model': model_sha256}, category_vocabulary_sha256=category_sha256,
                                 category_vocab_size=size)
        stack = ExitStack()
        stack.enter_context(mock.patch.object(v5, 'CompiledEncoderFunctions'))
        stack.enter_context(mock.patch.object(v5.model, 'load', return_value=({}, config, dict(meta, weights_archive_sha256=archive_sha256))))
        stack.enter_context(mock.patch.object(v5.observation, 'compile_adapter', side_effect=lambda catalog, model_config: SimpleNamespace(catalog=catalog)))
        stack.enter_context(mock.patch.object(v5.observation, 'check_adapter', side_effect=lambda adapter: adapter.catalog))
        return stack, config

    def test_take_declaration(self):
        from gpu_engine.v5_live_protocol import take_declaration
        contract = self.contract(checkpoint_sha256='a' * 64);catalog = self.catalog(contract)
        self.assertEqual(take_declaration({}, contract=contract, catalog=catalog), (contract, catalog))
        taken, on = take_declaration({'self_moves': True}, contract=contract, catalog=catalog)
        self.assertIs(taken.self_moves, True);self.assertIs(on.masks.self_moves, True);self.assertIsNotNone(on.self_moves)
        self.assertTrue(bool((on.binding == catalog.binding).all()))      # encode-only: the fold binding is unchanged
        self.assertEqual(take_declaration({'self_moves': True}, contract=taken, catalog=on), (taken, on))
        back, off = take_declaration({}, contract=taken, catalog=on)
        self.assertIs(back.self_moves, False);self.assertIs(off.masks.self_moves, False)
        with self.assertRaisesRegex(ValueError, 'must be a bool'):take_declaration({'self_moves': 'on'}, contract=contract, catalog=catalog)

    def test_load_factory_serves_the_archive_as_declared(self):
        from gpu_engine import v5_live_protocol as v5
        from pokezero import v5_contract
        model_sha = 'm' * 8
        contract = self.contract(checkpoint_sha256='a' * 64, model_config_sha256=v5_contract._sha({'model': model_sha}))
        catalog = self.catalog(contract)
        for meta, want in (({'self_moves': True}, True), ({}, False)):
            stack, _ = self.loading(meta, model_sha256=model_sha, category_sha256='c' * 64, archive_sha256='w' * 64,
                                    size=contract.categorical_vocab_size)
            with stack:
                factory = v5.load_factory('archive.npz', catalog=catalog, contract=contract, expected_archive_sha256='w' * 64,
                    expected_checkpoint_sha256='a' * 64, expected_category_vocabulary_sha256='c' * 64,
                    expected_label_vocabulary_sha256='d' * 64, enable_v5=True)
            self.assertIs(factory.contract.self_moves, want)
            self.assertIs(factory.catalog.masks.self_moves, want)
            self.assertEqual(factory.contract.namespace == contract.namespace, not want)

    def test_evaluation_factory_evaluates_the_archive_as_declared(self):
        """v5_evaluation._factory (the owned and the detached evaluator child) through the real load_factory."""
        import hashlib, json
        from pokezero import v5_evaluation as evaluation, v5_run as run, v5_contract
        from pokezero.live_protocol_actor import ActorContract
        from pokezero.v5_phasec import category_binding
        f = self.f;vocabulary = f.catalog.vocabulary;model_sha = 'e' * 8
        champion = self.contract()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def artifact(name, value):
                blob = json.dumps(value).encode();(root / name).write_bytes(blob)
                return dict(path=str(root / name), sha256=hashlib.sha256(blob).hexdigest())
            category = artifact('vocabulary.json', dict(tokens=list(vocabulary.tokens), oov_buckets=vocabulary.oov_buckets,
                                                        aliases=dict(vocabulary.aliases)))
            from pokezero import rulesets
            pinned_tree = rulesets.of(None, None).simulator_compiled_tree_sha256
            runtime = artifact('runtime.json', dict(showdown=dict(root='/unit/showdown', commit=champion.showdown_revision,
                node=dict(path='/unit/node'), compiled_tree_sha256=pinned_tree), category_vocabulary=category))
            protocol = dict(runtime=runtime, label_vocabulary_sha256='e' * 64, deterministic=True,
                            model_sha256=run._sha({'model': model_sha}))
            request = SimpleNamespace(archive_path=str(root / 'actor.npz'), snapshot=SimpleNamespace(archive_sha256='w' * 64,
                checkpoint_sha256='b' * 64, model_sha256=v5_contract._sha({'model': model_sha})))
            # The set-posterior law: _factory compiles its catalog with the law the archive's metadata declares.
            import numpy as np
            from pokezero.posterior_law_flag import declaration, write_declaration
            from pokezero.set_posterior_tables import K1_PRIOR_SHA256
            law3 = write_declaration({}, *declaration(3, prior_sha256=K1_PRIOR_SHA256, source_binding=f.catalog.source.source_hash))
            for meta, want, law in (({'self_moves': True}, True, None), ({}, False, None), (law3, False, 3)):
                np.savez_compressed(root / 'actor.npz', metadata_json=np.frombuffer(json.dumps(meta).encode(), np.uint8))
                stack, _ = self.loading(meta, model_sha256=model_sha, category_sha256=category_binding(vocabulary),
                                        archive_sha256='w' * 64, size=champion.categorical_vocab_size)
                with (stack, mock.patch.object(ActorContract, 'champion', return_value=champion),
                      mock.patch('pokezero.v5_worker._source'), mock.patch('pokezero.v5_worker._probe'),
                      # the unit root stands at the champion contract's simulator revision (no git process)
                      mock.patch('pokezero.local_showdown.checkout_simulator_revision',
                                 return_value=champion.showdown_revision),
                      mock.patch.object(evaluation.subprocess, 'check_output', return_value=json.dumps({'sha256': pinned_tree})),
                      mock.patch('pokezero.randbat.load_gen3_randbat_source_cached', return_value=f.source),
                      mock.patch('pokezero.dex.load_showdown_dex_cached', return_value=f.catalog.dex),
                      # The inert '/unit/showdown' root has no checkout: name the revision its HEAD would carry.
                      mock.patch('gpu_engine.public_moves.checkout_simulator_revision',
                                 return_value='f76228a1354b5d0f307ca2d16101294ad3a2308b')):
                    factory = evaluation._factory(protocol, request)
                self.assertIs(factory.contract.self_moves, want)
                self.assertIs(factory.catalog.masks.self_moves, want)
                self.assertEqual(factory.contract.set_posterior_law, law)
                self.assertEqual(getattr(factory.catalog.masks, 'set_posterior_law', None), law)


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class HeldoutMechanismTests(unittest.TestCase):
    """An on run's milestone: the panel is served on, and the heldout mechanisms are measured only on a bank with the
    served head's encoding; otherwise they are explicitly unmeasured (not a raise, so the panel still runs)."""

    def factory(self, on):
        import numpy as np
        forward = lambda n: SimpleNamespace(valid=np.ones(n, bool), value=np.linspace(-0.5, 0.5, n))
        return SimpleNamespace(contract=SimpleNamespace(self_moves=on), forward=forward,
                               config=SimpleNamespace(label_vocabulary=None, category_vocabulary_sha256='c' * 64, category_vocab_size=7))

    def protocol(self, tmp, schema):
        import hashlib, json
        path = Path(tmp) / 'positions.jsonl';blob = (json.dumps(dict(schema=schema)) + '\n').encode();path.write_bytes(blob)
        return dict(positions=dict(path=str(path), sha256=hashlib.sha256(blob).hexdigest()), batch_size=4, bins=2)

    def test_bank_encoding_header(self):
        from pokezero.v5_evaluation import bank_self_moves
        self.assertIs(bank_self_moves({}), False);self.assertIs(bank_self_moves({'self_moves': True}), True)
        with self.assertRaisesRegex(ValueError, 'must be a bool'):bank_self_moves({'self_moves': 'on'})

    def test_device_bank_is_measured_only_with_its_own_encoding(self):
        from pokezero import v5_evaluation as evaluation, v5_device_evaluation_bank as bank
        outcomes = (1, -1, 0, 1, -1)
        with tempfile.TemporaryDirectory() as tmp:
            protocol = self.protocol(tmp, bank.POSITIONS)
            for bank_on, served_on, measured in ((False, True, False), (True, False, False), (True, True, True), (False, False, True)):
                data = bank.BankData(tuple((None, object(), y) for y in outcomes), (), None, bank_on)
                with (mock.patch('pokezero.v5_evaluation._columns', side_effect=lambda rows, config: rows),
                      mock.patch('gpu_engine.v5_model.prepare_inputs', side_effect=lambda rows, config: len(rows)),
                      mock.patch('gpu_engine.v5_live_protocol.check_factory')):
                    result = evaluation.mechanism(protocol, self.factory(served_on), data)
                if measured:
                    self.assertEqual(result['known_outcomes'], len(outcomes));self.assertIsNotNone(result['calibration'])
                    self.assertNotIn('status', result)
                else:
                    self.assertEqual(result['status'], evaluation.UNMEASURED_SELF_MOVES)
                    self.assertEqual((result['bank_self_moves'], result['served_self_moves']), (bank_on, served_on))
                    self.assertIsNone(result['calibration']);self.assertEqual(result['heldout_positions'], len(outcomes))

    def test_resolve_refuses_positions_and_siblings_that_disagree_on_encoding(self):
        import hashlib, json
        from pokezero import v5_device_evaluation_bank as bank
        with tempfile.TemporaryDirectory() as tmp:
            common = dict(split='PHASE_C_FIXED_HELDOUT', rows=0, device_bank={'path': '/unit/bank.json', 'sha256': 'a' * 64},
                          device_source='b' * 40, category_vocabulary_sha256='c' * 64, label_vocabulary_sha256='d' * 64, category_count=7)
            def artifact(name, header):
                blob = (json.dumps(header) + '\n').encode();path = Path(tmp) / name;path.write_bytes(blob)
                return dict(path=str(path), sha256=hashlib.sha256(blob).hexdigest())
            protocol = dict(positions=artifact('p.jsonl', dict(common, schema=bank.POSITIONS, self_moves=True)),
                            siblings=artifact('s.jsonl', dict(common, schema=bank.SIBLINGS)))
            with self.assertRaisesRegex(ValueError, 'different device-bank encodings'):bank.resolve_device_bank(protocol, None)

    def test_python_capture_bank_is_off(self):
        from pokezero import v5_evaluation as evaluation
        data = SimpleNamespace(positions=(1, 2, 3), groups=(4,))
        with tempfile.TemporaryDirectory() as tmp:
            protocol = self.protocol(tmp, evaluation.POSITIONS)
            resolver = SimpleNamespace(evaluate_original_capture=mock.Mock(return_value='measured'))
            with mock.patch.object(evaluation, '_capture_resolver', return_value=resolver):
                self.assertEqual(evaluation.mechanism(protocol, self.factory(False), data), 'measured')
                result = evaluation.mechanism(protocol, self.factory(True), data)
            self.assertEqual(result['status'], evaluation.UNMEASURED_SELF_MOVES)
            self.assertEqual((result['heldout_positions'], result['sibling_groups']), (3, 1))
            resolver.evaluate_original_capture.assert_called_once()


if __name__ == '__main__':
    unittest.main()
