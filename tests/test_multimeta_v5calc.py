"""Multi-meta calculator integration. Device and checkout tests run on cluster CPU workers."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import hashlib
import json
import os
import tempfile
import unittest
import zipfile

import numpy as np

from pokezero import mixture_layers as layers, mixture_v5_calc as mc, v2_fused_state as state
from tests import test_multimeta_v5calc_core as core


def bundle_for(mixture):
    calculators = {}
    for i, member in enumerate(mixture.formats):
        tables = core.tables_for(i)
        calculators[member.format_id] = tables, core.layer_for(tables, member.set_source, width=512)
    return mc.admit_bundle(mixture, calculators, mechanics_revision=core.REVISION)


def producer(mix, bundle, **kwargs):
    return NS(set_source_mixture=mix, mechanics_revision=core.REVISION, self_moves=True, set_posterior_law=3,
              mixture_calc=bundle.declaration_json, v5_calc_sha256=bundle.sha256, **kwargs)


def enable_calc(recipe, b):
    recipe['schema'] = b.CALC_SCHEMA
    recipe['model']['dropout'] = 0.0
    recipe['options'].update(set_posterior_law=3, v5_calc=mc.CALC_VERSION, learner_matmul_precision='highest',
                             learner_token_backward=state.FIXED_ROLE_FP32, native_embedding_backward=True)
    recipe['runtime']['precision_policy']['torch_matmul'] = 'highest'


class ContractTests(unittest.TestCase):
    def test_c4c563df5_compact_resume_with_existing_collector_options(self):
        from gpu_engine import v2_distributed, v2_fused as fused
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mode, anchor = 'fixed-role-fp32-v1', 'a'*64
        declared = dict(learner_token_backward=mode, fixed_token_startup_sha256=anchor,
                        rank_state_digests='v2-rank-state.v1', learner_dropout=0.,
                        row_permutation=dict(scheme='segmented-frame-splitmix64(seed,round,stream)-stream-owner', seed=7))
        # Literal pre-change pointer and ledger shapes, independent of the current writer.
        contract = dict(schema='v2-fused-distributed.v1', world_size=4, global_batch_size=2048, local_batch_size=512,
                        lanes_per_rank=2048, declared=declared, mode='cudagraphs',
                        sharding='contiguous_game_indices_original_block_constructor',
                        rows='segmented_frame_hashed_stream_stream_owner', loss='global_weighted_terms_v1',
                        rng='independent_rank_dropout_streams_checkpointed', checkpoint='shared_round_boundary')
        latest = dict(iteration=0, checkpoint_sha256='b'*64, archive_sha256='c'*64)
        report = dict(iteration=0, snapshot=latest, training=dict(mode=dict(learner_token_backward=mode)))
        line = (json.dumps(dict(report=report, encoding_receipt={})) + '\n').encode()
        (root / 'reports.jsonl').write_bytes(line)
        ledger = dict(schema='pokezero.v2-fused-state.v1', committed_bytes=len(line), completed_rounds=1,
                      initializer=dict(iteration=-1, checkpoint_sha256=anchor), latest_snapshot=latest)
        (root / 'state.json').write_text(json.dumps(dict(distribution=contract, round_ledger=ledger, row_order='file')))
        plan = NS(mechanics_revision=ENGINE_MECHANICS_REVISION, train=NS(batch_size=2048), iterations=[],
                  set_source_mixture=NS(block_games=5000), mixture_calc='fixture', learner_token_backward=mode,
                  row_permutation_seed=7)
        argv = ['--reference-run', 'none', '--out', str(root), '--declaration', 'fixture', '--require-resume',
                '--rank-state-digests', '--lanes', '2048', '--row-permutation-seed', '7', '--row-order', 'file',
                '--learner-precision', 'float32', '--learner-matmul-precision', 'highest', '--learner-dropout', '0',
                '--native-embedding-backward', '--learner-token-backward', mode, 'mixture-initializer',
                '--fixed-token-startup', '--recipe', 'R2', '--v5-calc', 'v1', '--v5-calc-packed']
        for options in ([], ['--collector-skip-dead-actors'], ['--v5-calc-tail-rows', '32']):
            args = fused.parse_args(argv + options)
            fused.check_mixture_profile(plan, args)
            saved = fused._read_resume_manifest(root, args)
            dist = v2_distributed.Distribution(0, 4, None)
            with patch.object(dist, 'gather', lambda value: [value]*4):
                dist.bind(dict(plan=plan, declared=deepcopy(declared)), args)
            dist.check_resume(saved)
            self.assertEqual(state.token_backward_resume_contract(saved, mode, anchor, startup=True), dist.contract)
            with self.assertRaisesRegex(ValueError, 'resume'):
                dist.check_resume(dict(saved, distribution=dict(contract, lanes_per_rank=512)))

    def test_manifest_rejects_partial_reordered_or_single_source_layers(self):
        mix = core.mixture_for()
        plan = producer(mix, bundle_for(mix))
        doc = dict(self_moves=True, mechanics_revision=core.REVISION, **layers.fields(mix, core.REVISION, 3),
                   **layers.calc_fields(plan))
        layers.mixtures.write_declaration(doc, mix)
        self.assertEqual(doc['mixture_calc']['schema'], 'pokezero.mixture_calc.v1')
        self.assertEqual(layers.calc_options(doc)['mixture_calc'], plan.mixture_calc)
        layers.read_layers(doc, plan, 'round trip')
        for key in ('mixture_calc', 'v5_calc_sha256', 'mixture_law', 'self_moves'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                layers.read_layers({k: v for k, v in doc.items() if k != key}, plan, 'partial')
        for key in ('set_source', 'damage_calc', 'v5_calc'):
            with self.assertRaises(ValueError):
                layers.read_layers(dict(doc, **{key: None}), plan, 'smuggled')
        for change in (dict(self_moves=False), dict(set_posterior_law=None), dict(v5_calc_sha256='0'*64)):
            with self.assertRaises(ValueError):
                layers.calc_fields(NS(**{**vars(plan), **change}))
        calc = deepcopy(doc['mixture_calc'])
        calc['formats'].reverse()
        with self.assertRaises(ValueError):
            layers.calc_fields(NS(**{**vars(plan), **layers.calc_options(dict(mixture_calc=calc,
                                                                           v5_calc_sha256=mc._sha(calc)))}))

    def test_launch_and_readback(self):
        from gpu_engine import v2_fused as fused
        from tests import test_set_source_lineages_and_builder as fixture
        b = fixture.builder
        recipe = fixture.recipe(Path(self.enterContext(tempfile.TemporaryDirectory())))
        enable_calc(recipe, b)
        recipe['specialize']['parent']['checkpoint_sha256'] = 'a'*64
        b.check_recipe(recipe)
        for name in ('trunk', 'specialize'):
            argv = b.launch_argv(recipe, name, [dict(path='unit', sha256='a'*64)]*2, trunk_identity='b'*64)
            args = fused.parse_args(argv)
            self.assertTrue(args.rank_state_digests)
            with self.assertRaisesRegex(b.PlanError, 'rank-state-digests'):
                b.check_argv([arg for arg in argv if arg != '--rank-state-digests'])
            plan = producer(core.mixture_for(), bundle_for(core.mixture_for()),
                            learner_token_backward=state.FIXED_ROLE_FP32, row_permutation_seed=None)
            fused.check_mixture_profile(plan, args)
            self.assertNotIn('--row-permutation-seed', argv)
            for change in (dict(v5_calc_store='torch'), dict(v5_calc_packed=False), dict(learner_dropout=.1),
                           dict(native_embedding_backward=False), dict(fixed_token_startup=False),
                           dict(rank_state_digests=False),
                           dict(learner_token_backward=(state.FIXED_ROLE_FP32, 'a'*64)), dict(row_permutation_seed=0)):
                with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                    fused.check_mixture_profile(plan, NS(**{**vars(args), **change}))
            plan.mixture_calc = None
            with self.assertRaises(ValueError):
                fused.check_mixture_profile(plan, args)
        for key, value in (('self_moves', False), ('v5_calc', True), ('learner_matmul_precision', 'high'),
                           ('native_embedding_backward', False), ('set_posterior_law', 2)):
            bad = deepcopy(recipe)
            bad['options'][key] = value
            with self.assertRaises(b.PlanError):
                b.check_recipe(bad)

    def test_startup_digest_and_every_committed_round(self):
        mode, digest = state.FIXED_ROLE_FP32, 'a'*64
        reports = [dict(training=dict(mode=dict(learner_token_backward=mode))) for _ in range(3)]
        old = dict(declared=dict(learner_token_backward=mode, fixed_token_startup_sha256=digest))
        ledger = dict(completed_rounds=3, initializer=dict(iteration=-1, checkpoint_sha256=digest))
        saved = dict(distribution=old, round_ledger=ledger, reports=reports)
        self.assertEqual(state.token_backward_resume_contract(saved, mode, digest, startup=True), old)
        with self.assertRaises(ValueError):
            state.token_backward_resume_contract(saved, mode, 'b'*64, startup=True)
        reports[1]['training']['mode'].clear()
        with self.assertRaises(ValueError):
            state.token_backward_resume_contract(saved, mode, digest, startup=True)


def training_fixture():
    from tests.test_multimeta_train_foundation import training_fields
    from tests.test_v2_trainer import configurations
    model, loss, train = configurations(dropout=0., batch_size=2048)
    model = replace(model, width=512, attention_heads=8, category_vocab_size=1813)
    mixture = replace(core.mixture_for(), category_vocabulary_binding=model.category_vocabulary_sha256,
                      label_vocabulary_sha256=model.label_vocabulary.sha256)
    bundle = bundle_for(mixture)
    plan = producer(mixture, bundle, model=model, loss=loss, train=train, **training_fields())
    return plan, dict(v5_calc=bundle, v5_calc_sha256=bundle.sha256)


class ArtifactTests(unittest.TestCase):
    def test_nonzero_projection_forward_parity(self):
        import jax.numpy as jnp
        import torch
        from gpu_engine import v5_model as actor, mixture_actor
        from pokezero import v2_trainer as trainer
        from tests import test_v2_trainer as fixture
        from tests.test_v5_calc_layer import store_inputs
        plan, options = training_fixture()
        rt = trainer.create(plan.model, plan.loss, plan.train, trainer.V2Config(optimizer='single'),
                            enable_v5=True, device='cpu', self_moves=True, set_posterior_law=3,
                            mechanics_revision=plan.mechanics_revision, set_source_mixture=plan.set_source_mixture,
                            **options)
        store = fixture.store_of(fixture.varied_batch(rows=6, seed=8), plan.model, plan.loss)
        store.tensors.update(store_inputs(6, 9))
        rt.model.eval()
        with torch.no_grad():
            generator = torch.Generator().manual_seed(3)
            for block in rt.model.v5_calc.blocks.values():
                block.shared.copy_(torch.randn(block.shared.shape, generator=generator) * .05)
                block.bias.copy_(torch.randn(block.bias.shape, generator=generator) * .05)
            expected = trainer.forward_unchecked(rt.model, store.tensors, include_auxiliary=False,
                                                 experts=trainer.expert_indices(rt.model, 'cpu'))
        weights = {k: v.detach().numpy() for k, v in rt.model.state_dict().items()}
        raw = mixture_actor._validate(weights, plan.model, plan, checkpoint=True)
        params = mc.bind_actor(raw, options['v5_calc'].members[0])
        inputs = {k: jnp.asarray(store.tensors[k].numpy()) for k in trainer.MODEL_INPUTS}
        feats, idx = mc.cm.batch_inputs(store.tensors)
        calc = {k: jnp.asarray(v.numpy()) for k, v in feats.items()}
        calc['index'] = {k: jnp.asarray(v.numpy()) for k, v in idx.items()}
        result = actor.forward({k: jnp.asarray(v) for k, v in params.items()}, inputs, plan.model, calc_features=calc)
        for key in ('policy_logits', 'value'):
            np.testing.assert_allclose(np.asarray(getattr(result, key)), getattr(expected, key).numpy(),
                                       rtol=1e-4, atol=1e-5)

    def test_cold_restore_and_learned_only_blend(self):
        from gpu_engine import mixture_actor as actor, v2_fused as fused
        from pokezero import v2_trainer as trainer
        plan, options = training_fixture()
        binding = fused.mixture_scratch_binding(plan, 'e'*64)
        runtime = fused.create_mixture_scratch(plan, trainer.V2Config(optimizer='single'), binding,
                                               device='cpu', **options)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pt, npz = root / 'train.pt', root / 'actor.npz'
        receipt = trainer.save_checkpoint(pt, runtime, run_declaration=layers.origin(plan))
        pins = dict(expected_checkpoint_sha256=receipt['sha256'])
        metadata = actor.export(pt, npz, plan=plan, trained_from=[], **pins)
        self.assertEqual(metadata['v5_calc_sha256'], options['v5_calc'].sha256)
        params, _, loaded = actor.load(npz, plan=plan, expected_archive_sha256=metadata['weights_archive_sha256'], **pins)
        with zipfile.ZipFile(npz) as archive:
            self.assertTrue(all(m.compress_type == zipfile.ZIP_STORED for m in archive.infolist()))
        legacy = root / 'compressed.npz'
        with np.load(npz, allow_pickle=False) as archive:
            np.savez_compressed(legacy, **archive)
        old_digest = hashlib.sha256(legacy.read_bytes()).hexdigest()
        old, _, old_meta = actor.load(legacy, plan=plan, expected_archive_sha256=old_digest, **pins)
        self.assertEqual(old_meta, dict(loaded, weights_archive_sha256=old_digest))
        self.assertEqual(old.keys(), params.keys())
        for name, tensor in params.items():
            raw = np.asarray(tensor).tobytes()
            self.assertEqual(raw, np.asarray(old[name]).tobytes())
            self.assertEqual(hashlib.sha256(raw).hexdigest(), metadata['tensor_sha256'][name])
        del old
        with self.assertRaisesRegex(ValueError, 'archive SHA256'):
            actor.load(npz, plan=plan, expected_archive_sha256=old_digest, **pins)
        base, learned = mc.split_unbound_archive(params, 512)
        key = next(iter(learned))
        child = dict(params)
        child[key] = np.ones_like(learned[key])
        blended = actor.interpolate(params, child, .5)
        np.testing.assert_array_equal(blended[key], .5 * learned[key] + .5)
        bound = mc.bind_actor(params, options['v5_calc'].members[0])
        with self.assertRaises(ValueError):
            actor.interpolate(bound, bound, .5)
        with self.assertRaises(ValueError):
            actor._validate(base, plan.model, plan)
        restore = dict(enable_v5=True, device='cpu', expected_self_moves=True, mechanics_revision=core.REVISION,
                       set_posterior_law=3, set_source_mixture=plan.set_source_mixture, **pins, **options)
        cold = trainer.load_checkpoint(pt, **restore)
        self.assertEqual(cold.declared_origin, runtime.declared_origin)
        with self.assertRaisesRegex(ValueError, 'original execution mode'):
            trainer.load_checkpoint(pt, v2_config=replace(runtime.v2_config, mode='cudagraphs'), **restore)
        for change in (dict(v5_calc_sha256='f'*64), dict(v5_calc=None), dict(calc_warm_start=True)):
            with self.assertRaises(ValueError):
                trainer.load_checkpoint(pt, **{**restore, **change})


@unittest.skipUnless(os.environ.get('POKEZERO_CENSUS_DECLARATION'), 'requires registered constructor pools')
class CensusTests(unittest.TestCase):
    def admitted_plan(self, inputs, plan):
        from pokezero import mixture_runtime, shared_gen3_vocab, set_source, v5_worker
        from pokezero.live_protocol_actor import ActorContract
        mix = plan.set_source_mixture
        revision = plan.mechanics_revision
        shared = shared_gen3_vocab.from_document(inputs.vocabulary)
        contract = ActorContract.for_set_source(mix.formats[0].set_source, revision)
        checkout = v5_worker.verify_mechanics_checkout(inputs.runtime, contract, context='calculator census')
        pairs = {}
        for index, item in enumerate(mix.formats):
            member = mixture_runtime.member_runtime(inputs.runtime, index)
            tables = set_source.load(item.set_source, set_source_root=member['set_source']['root'],
                mechanics_root=checkout.root, dex=mc.declared_binding.checked_dex(checkout),
                node=mc.declared_binding.checked_node(checkout), shared_vocabulary=shared, k1_tables=True)
            pairs[item.format_id] = mc.admit_member(checkout, shared, plan.model, item.set_source, revision,
                                                     tables.k1_tables)
        bundle = mc.admit_bundle(mix, pairs, mechanics_revision=revision)
        if plan.mixture_calc:
            self.assertEqual(bundle.declaration_json, plan.mixture_calc)
        result = replace(plan, model=replace(plan.model, dropout=0.), learner_matmul_precision='highest',
                         learner_token_backward=state.FIXED_ROLE_FP32, mixture_calc=bundle.declaration_json,
                         v5_calc_sha256=bundle.sha256)
        self.assertEqual(result.manifest()['mixture_calc'], bundle.declaration)
        return result

    def parity(self, plan, shared, bundle, cold, actors):
        import jax
        import torch
        from gpu_engine import v5_model
        from pokezero import v2_distributed as vd, shared_gen3_vocab as vocab
        cm = mc.cm
        mix = plan.set_source_mixture
        routing = vd.SourceRouting(mix, bundle.sha256)
        keys, cats, numeric, results = [], [], [], []

        @jax.jit
        def features(params, inputs):
            return v5_model.calc_features(params, inputs, plan.model)

        @jax.jit
        def tail(params, inputs, wanted):
            from gpu_engine import v2_collector as collector
            gate = collector.TailCalcGate(4)
            return collector.gated_calc_features(params, inputs, plan.model, wanted,
                collector.calc_rows_cap(8, gate), full_above=collector.calc_full_above(8, gate))

        # Each independent collector replayed the same addresses against its own pool.
        # Give those observations distinct addresses routed to that pool for the mixed-store comparison.
        for i, item in enumerate(mix.formats):
            name = item.format_id
            rows = cold[name][0]
            stream = next(s for s in range(1, 100001) if mix.assign(s).index == i)
            picks = [int(np.flatnonzero(rows['owners'] == seat)[0]) for seat in (0, 1)]
            c = rows['categorical_ids'][picks * 4].copy()
            x = rows['numeric_features'][picks * 4].copy()
            c[:, 0, vocab.FORMAT_TOKEN, vocab.FORMAT_COLUMN] = 0
            tokens = [layers.mixtures.UNKNOWN_FORMAT, layers.mixtures.LIVE_FORMAT, name]
            c[:6] = vocab.apply_format_rows(c[:6], np.repeat([shared.format_row(t) for t in tokens], 2))
            keys.extend((stream, j // 2, j % 2) for j in range(8))
            cats.append(c)
            numeric.append(x)
            params = actors(name, 1)[0]
            inputs = dict(categorical_ids=c, numeric_features=x)
            feats = features(params, inputs)
            wanted = np.repeat([True, False, True, True], 2)
            gated = tail(params, inputs, wanted)
            self.assertEqual(jax.tree.structure(feats), jax.tree.structure(gated))
            for full, small in zip(jax.tree.leaves(feats), jax.tree.leaves(gated)):
                self.assertEqual(np.asarray(full)[wanted].tobytes(), np.asarray(small)[wanted].tobytes(), name)
            index = feats.pop('index')
            results.append({**{cm.STORE_PREFIX + k: np.asarray(v) for k, v in feats.items()},
                            **{cm.STORE_PREFIX + cm.INDEX_PREFIX + k: np.asarray(v) for k, v in index.items()}})
        order = np.random.default_rng(37).permutation(len(keys))
        store = NS(rows=len(keys), store_id='census',
                   tensors=dict(categorical_ids=torch.from_numpy(np.concatenate(cats)[order]),
                                numeric_features=torch.from_numpy(np.concatenate(numeric)[order])))
        vd.attach_source_route(store, vd.standalone_source_route(keys, routing, order))
        mc.add_mixture_calc_features(store, bundle, window=31, chunk=8)
        restored = cm.unpack_batch(store.tensors, store.v5_calc_packed)
        for key in results[0]:
            expected = np.concatenate([r[key] for r in results])[order]
            actual = restored[key].numpy()
            self.assertEqual((expected.shape, expected.dtype), (actual.shape, actual.dtype), key)
            self.assertEqual(expected.tobytes(), actual.tobytes(), key)

    def test_all_members_and_cold_replay(self):
        from tests.test_multimeta_law3 import CensusTests as LawCensus
        LawCensus.replay(self, calculator=self)

    def test_april_and_december_wire_and_cross(self):
        from gpu_engine import mixture_actor as actor, cross_contract_evaluation as cross
        from pokezero import shared_gen3_vocab, v5_worker
        from tests import test_multimeta_law3 as law
        from tests.test_cross_contract_evaluation import archive
        from tests.test_v5_calc_model import random_params
        if not law.APRIL or not law.ENGINE:
            self.skipTest('requires April and engine roots')
        env = os.environ
        inputs = v5_worker.load_inputs(declaration=env['POKEZERO_CENSUS_DECLARATION'],
            expected_declaration_sha256=env['POKEZERO_CENSUS_DECLARATION_SHA256'],
            runtime=env['POKEZERO_CENSUS_RUNTIME'],
            expected_runtime_sha256=env['POKEZERO_CENSUS_RUNTIME_SHA256'], arm=env['POKEZERO_CENSUS_ARM'], enable_v5=True)
        plan = self.admitted_plan(inputs, replace(inputs.plan, set_posterior_law=3, self_moves=True))
        self.shared = shared_gen3_vocab.from_document(inputs.vocabulary)
        self.mixture, self.model = plan.set_source_mixture, plan.model
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.old = archive(root / 'old.npz', self.model, mixture=self.mixture)
        self.path = root / 'calc.npz'
        metadata, _ = cross._metadata(self.old)
        with np.load(self.old, allow_pickle=False) as source:
            params = {k: source[k] for k in source.files if k != 'metadata_json'}
        params.update(random_params(37, self.model.width))
        metadata.update(layers.fields(self.mixture, plan.mechanics_revision, 3), **layers.calc_fields(plan),
                        schema=actor.LAW_SCHEMA, checkpoint_metadata_sha256='c'*64,
                        parameter_count=sum(x.size for x in params.values()), tensor_sha256=actor._digests(params))
        actor._write(self.path, metadata, params)
        law.TargetTests.test_owning_encodes(self)
        law.TargetTests.test_cross_separate_folds_and_trace_census(self)


def _rank_lifecycle(rank, root):
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from gpu_engine import v2_fused as fused
    from gpu_engine.v2_distributed import Distribution
    from pokezero import v2_distributed as vd, v2_rank_state, v2_trainer as trainer, v5_run
    from tests import test_v2_trainer as fixture
    from tests.test_v5_calc_layer import store_inputs
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=300))
    try:
        checks = unittest.TestCase()
        plan, options = training_fixture()
        placement = dict(device='cpu', process_group=dist.group.WORLD)
        distribution = Distribution(rank, 4, dist.group.WORLD)
        config = trainer.V2Config(optimizer='single', native_embedding_backward=True, distributed_rows=True)
        binding = fused.mixture_scratch_binding(plan, 'e'*64)
        origin = layers.origin(plan)
        fresh = fused.create_mixture_scratch(plan, config, binding, **placement, **options)
        first = fused.publish_specialized_initializer(root, fresh, plan, binding, distribution,
            run_declaration=origin, model_sha256=v5_run._sha(plan.model.metadata()), lineage=[])
        checks.assertIsNone(fresh.learner_token_backward)
        retry = fused.create_mixture_scratch(plan, config, binding, **placement, **options)
        for rt in (fresh, retry):
            anchor = fused.verify_mixture_initializer(root, plan, first, binding, [], rt)
            checks.assertEqual(anchor, first.checkpoint_sha256)
        with torch.no_grad():
            next(fresh.model.parameters()).add_(1)
        with checks.assertRaises(ValueError):
            fused.verify_mixture_initializer(root, plan, first, binding, [], fresh)
        del fresh
        retry._token_backward_parent_sha256 = anchor
        fused.check_effective_learner(retry, anchor, config.mode)
        with checks.assertRaises(ValueError):
            fused.check_effective_learner(retry, 'b'*64, config.mode)
        route = vd.SourceRouting(plan.set_source_mixture, plan.v5_calc_sha256)

        def update(rt, iteration):
            streams = np.arange(1, 17)
            local = streams[rank::4]
            batch = fixture.varied_batch(rows=len(local), seed=iteration * 4 + rank)
            store = fixture.store_of(batch, plan.model, plan.loss, store_id=str(iteration))
            keys = np.column_stack((local, local * 0, local % 2))
            store = vd.distribute_store(store, keys, [streams], rt, permutation=(0, iteration), source_routing=route)
            rows, parts = mc.cm.pack_chunk(store_inputs(store.rows, iteration))
            packed, store.v5_calc_packed = mc.cm.pack_store(rows, {k: [v] for k, v in parts.items()})
            store.tensors.update(packed)
            return vd.DistributedTrainer(rt).train(store)

        training = update(retry, 0)
        path = root / 'round.pt'
        receipt = distribution.broadcast(trainer.save_checkpoint(path, retry, run_declaration=origin))
        digest = receipt['sha256']
        report = dict(training=training, world_size=4, snapshot=dict(checkpoint_sha256=digest),
                      rank_state=fused.committed_rank_state(retry, distribution))
        mode = (state.FIXED_ROLE_FP32, anchor)
        opts = dict(set_source_mixture=plan.set_source_mixture, mechanics_revision=core.REVISION, set_posterior_law=3,
                    expected_self_moves=True, enable_v5=True, **placement, **options)
        resume = fused._load_committed_checkpoint(path, digest, [report], NS(learner_token_backward=mode), **opts)
        fused.check_restored_rank_state(resume, [report], True, distribution)
        fused.check_effective_learner(resume, anchor, config.mode)
        update(retry, 1)
        update(resume, 1)
        checks.assertEqual(v2_rank_state.rank_state(retry), v2_rank_state.rank_state(resume))
        child = replace(plan.set_source_mixture, formats=plan.set_source_mixture.formats[:1])
        bundle = bundle_for(child)
        parent = {k: getattr(plan, k, None) for k in ('set_source', 'set_source_mixture', 'mechanics_revision',
                                                      'set_posterior_law', 'v5_calc_sha256', 'mixture_calc')}
        for optimizer in ('carry', 'reset'):
            fork = trainer.load_specialized(path, parent_checkpoint_sha256=digest, parent_declaration=parent,
                parent_startup=anchor, parent_report=report, optimizer=optimizer, lr_schedule='reset',
                model_config=plan.model, loss_config=plan.loss, train_config=plan.train, v2_config=config,
                self_moves=True, set_source=None, mechanics_revision=core.REVISION, set_posterior_law=3,
                set_source_mixture=child, v5_calc=bundle, v5_calc_sha256=bundle.sha256, **placement)
            checks.assertIsNone(fork.learner_token_backward)
            checks.assertEqual(bool(fork.optimizer.state), optimizer == 'carry')
            checks.assertEqual(v2_rank_state.rank_state(fork)['parameters'], report['rank_state'][rank]['parameters'])
    finally:
        dist.destroy_process_group()


class FourRankTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('POKEZERO_CALC_GLOO'), 'requires four CPU learner ranks')
    def test_fresh_retry_commit_resume_specialize(self):
        from tests._bounded_spawn import spawn_bounded
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / 'artifacts').mkdir()
        spawn_bounded(self, _rank_lifecycle, args=(root,), nprocs=4, seconds=900)


class BlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests import test_multimeta_segments_and_eval as fixture
        from tests.test_multimeta_wise_ft_and_promotion import ActorTests
        from tests.test_multimeta_train_foundation import SharedVocabularyTests as vocabulary
        original = fixture.lineages.recipe

        def recipe(root):
            result = original(root)
            enable_calc(result, fixture.builder)
            return result

        def shared(*formats):
            vocabulary.setUpClass()
            size = vocabulary.build(format_ids=formats).size
            groups = dict(vocabulary.groups, extra=[f'extra:{i}' for i in range(1813 - size)])
            return vocabulary.build(groups=groups, format_ids=formats)

        # Substitute only the checkout-dependent builder inputs. Use real manifests,
        # launch records, worker readback and both archive readers.
        with patch.object(fixture.lineages, 'recipe', recipe), patch.object(fixture.lineages, 'shared_vocabulary', shared), \
                patch.object(fixture.builder, 'build_calculators', lambda r, members, mix, model, vocab: bundle_for(mix)):
            ActorTests.setUpClass.__func__(cls)

    def test_derived_readback_and_launch(self):
        from tests.test_multimeta_wise_ft_and_promotion import ActorTests
        from gpu_engine import v2_fused as fused
        for role, plan in [('trunk', self.trunk), ('specialize', self.child)]:
            launch = self.launches[role]
            self.assertEqual(launch['module'], 'gpu_engine.v2_distributed')
            self.assertEqual(launch['argv'][:3], ['--ranks', '4', '--timeout-seconds'])
            fused.check_mixture_profile(plan, fused.parse_args(launch['argv'][4:]))
        self.assertNotEqual(self.trunk.v5_calc_sha256, self.child.v5_calc_sha256)
        self.assertEqual(self.meta['mixture_calc'], self.child.manifest()['mixture_calc'])
        ActorTests.test_checked_load_and_tampering(self)
        params, _, _, _ = self.actor.load_wise_ft(self.out, expected_archive_sha256=self.meta['weights_archive_sha256'],
                                                 **self.side['wise_ft'])
        _, learned = mc.split_unbound_archive(params, 512)
        for value in learned.values():
            np.testing.assert_allclose(np.asarray(value), 1., atol=2e-7)
