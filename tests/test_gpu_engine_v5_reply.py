"""Synthetic v5 reply fold, input-privacy and serving regression tests."""
from dataclasses import replace
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from gpu_engine import v5_reply_model as reply


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('jax'), 'optional model runtimes')
class ReplyTests(unittest.TestCase):
    def setUp(self):
        import torch
        from pokezero import v5_contract as c
        from pokezero.v5_model import V5ModelConfig, TOKEN_ROLES, build_v5_model
        from gpu_engine import v5_model
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.torch = torch
        self.config = V5ModelConfig(16, 'b' * 64, c.LabelVocabulary('a' * 64, ('surf',), (('blissey', 3),)),
                                   width=8, layers=1, attention_heads=2, expert_width=12, value_hidden=(8, 8))
        self.base = build_v5_model(self.config, enable_v5=True).eval()
        self.inputs = dict(categorical_ids=torch.randint(0, 16, (4, 1, 29, 41)),
                           numeric_features=torch.randn(4, 1, 29, 132) * .1,
                           token_type_ids=torch.tensor(TOKEN_ROLES).expand(4, 1, -1).clone(),
                           attention_mask=torch.ones(4, 1, 29, dtype=torch.bool),
                           history_mask=torch.ones(4, 1, dtype=torch.bool))
        self.inputs['categorical_ids'][:, :, 17:22, 3] = torch.arange(5) + 1
        metadata = dict(schema=v5_model.CHECKPOINT_SCHEMA, training_schema=c.TRAINING_CONTRACT_SCHEMA,
                        observation_schema=c.OBSERVATION_SCHEMA_VERSION_V5, model=self.config.metadata(),
                        source_contract=c.contract_descriptor(), source_contract_sha256=v5_model._sha(c.contract_descriptor()),
                        category_vocabulary_sha256=self.config.category_vocabulary_sha256,
                        label_vocabulary_sha256=self.config.label_vocabulary.sha256, self_moves=True)
        self.payload = dict(metadata=metadata, metadata_sha256=v5_model._sha(metadata), state_dict=self.base.state_dict())

    def test_zero_type_identity_and_gender_invariance_preserves_tail(self):
        torch = self.torch
        model = reply.build(self.base).eval()
        clean = {k: v.clone() for k, v in self.inputs.items()}
        clean['numeric_features'][:, :, :23, 34:36] = 0
        with torch.no_grad():
            expected = self.base(**clean).policy_logits
            actual = model(self.inputs, torch.arange(4))
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
            noisy = {k: v.clone() for k, v in self.inputs.items()}
            noisy['numeric_features'][:, :, :23, 34:36] = 900
            torch.testing.assert_close(model(noisy, torch.arange(4)), actual, rtol=0, atol=0)
        import jax.numpy as j
        served = reply.ServedReply(SimpleNamespace(params={}, config=self.config, meta={}, precision='float32', identity=('test',)))
        masked = served.view({k: j.asarray(v.numpy()) for k, v in self.inputs.items()})
        np.testing.assert_array_equal(masked['numeric_features'][:, :, 23:], self.inputs['numeric_features'].numpy()[:, :, 23:])
        self.assertTrue((np.asarray(masked['numeric_features'])[:, :, :23, 34:36] == 0).all())

    def test_each_type_fold_matches_torch_and_served_jax(self):
        import jax.numpy as j
        from gpu_engine import v5_model, champion_evaluator
        from pokezero.v5_model import build_v5_model
        torch = self.torch
        model = reply.build(self.base).eval()
        with torch.no_grad():
            model.type_embedding.normal_(std=.1)
        with tempfile.TemporaryDirectory() as directory:
            for kind in range(len(reply.TYPES)):
                receipt = reply.export(model, self.payload, Path(directory) / str(kind), opponent_type=kind)
                params, config, metadata = v5_model.load(Path(directory) / str(kind) / 'reply.npz', enable_v5=True,
                    expected_archive_sha256=receipt['weights_archive_sha256'], expected_checkpoint_sha256=receipt['checkpoint_sha256'],
                    expected_category_vocabulary_sha256=self.config.category_vocabulary_sha256,
                    expected_label_vocabulary_sha256=self.config.label_vocabulary.sha256)
                served = reply.ServedReply(champion_evaluator.V2ArchiveEvaluator(params, config, metadata, 'float32'))
                with torch.no_grad():
                    expected = model(self.inputs, torch.full((4,), kind)).numpy()
                actual = np.asarray(served(params, {k: j.asarray(v.numpy()) for k, v in self.inputs.items()}).policy_logits)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
                np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))
                folded = build_v5_model(config, enable_v5=True).eval()
                folded.load_state_dict(reply.fold_state(model, kind))
                clean = dict(self.inputs, numeric_features=self.inputs['numeric_features'].clone())
                clean['numeric_features'][:, :, :23, 34:36] = 0
                with torch.no_grad():
                    np.testing.assert_allclose(folded(**clean).policy_logits.numpy(), expected, rtol=0, atol=1e-5)

    def test_export_is_restartable_and_drops_training_metadata(self):
        model = reply.build(self.base).eval()
        payload = dict(self.payload, optimizer_state={'private': 1}, v2_sha256='stale')
        payload['metadata'] = dict(self.payload['metadata'], training={'private': 1}, manifest='unrelated')
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'export'
            first = reply.export(model, payload, target)
            self.assertEqual(first, reply.export(model, payload, target))
            self.assertFalse(first['extra']['bench_shuffled'])
            from gpu_engine.v5_reply_augmentation import POLICY
            with self.assertRaisesRegex(ValueError, 'completed bench-augmentation'):
                reply.export(model, payload, Path(directory) / 'false-claim', training_receipt={})
            proof = dict(signature=dict(bench_augmentation=POLICY), steps=3, bench_shuffle_updates=3)
            trained = reply.export(model, payload, Path(directory) / 'trained', training_receipt=proof)
            self.assertTrue(trained['extra']['bench_shuffled'])
            with self.assertRaisesRegex(ValueError, 'differs'):
                reply.export(model, payload, target, training_receipt=proof)
            checkpoint = self.torch.load(target / 'reply.pt', weights_only=False)
            self.assertEqual(set(checkpoint), {'metadata', 'metadata_sha256', 'state_dict'})
            self.assertNotIn('training', checkpoint['metadata'])
            self.assertNotIn('manifest', checkpoint['metadata'])
            changed = dict(payload, metadata=dict(payload['metadata'], self_moves=False))
            with self.assertRaisesRegex(ValueError, 'differs'):
                reply.export(model, changed, target)
            with self.torch.no_grad():
                model.base.policy_head.bias.add_(1)
            with self.assertRaisesRegex(ValueError, 'differs'):
                reply.export(model, payload, target)

    def test_capacity_expansion_preserves_initial_function(self):
        torch = self.torch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'base.pt'
            torch.save(self.payload, path)
            expanded, _ = reply.load_base(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), layers=3, expert_width=24)
            expanded.eval()
            with torch.no_grad():
                torch.testing.assert_close(expanded(**self.inputs).policy_logits,
                                           self.base(**self.inputs).policy_logits, rtol=0, atol=1e-5)
            self.assertEqual(expanded.config.layers, 3)
            self.assertEqual(expanded.config.expert_width, 24)
            expanded(**self.inputs).policy_logits.square().mean().backward()
            widened_out = [p.grad[:, 12:] for name, p in expanded.named_parameters()
                if name.startswith('encoder.layers.0.') and '.role_experts.experts.' in name
                and name.endswith('.2.weight')]
            self.assertTrue(any(g is not None and torch.count_nonzero(g) > 0 for g in widened_out))
            with self.assertRaises(ValueError):
                reply.load_base(path, expected_sha256='f' * 64)

    def test_interrupted_training_replays_from_committed_rng_boundary(self):
        from unittest.mock import patch
        import copy
        from gpu_engine import v5_reply_train as training
        torch = self.torch
        arrays = {k: value[:, 0].numpy() for k, value in self.inputs.items() if k != 'history_mask'}
        arrays.update(label=np.arange(4), opponent_type=np.arange(4), forced=np.zeros(4, bool),
                      locked=np.zeros(4, bool), censor=np.zeros(4, int), legal_action_mask=np.ones((4, 9), bool))
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'manifest'; manifest.write_text('synthetic')
            args = dict(cpu_threads=1, seed=0, manifest=str(manifest), checkpoint='fixture', checkpoint_sha256='c'*64,
                        layers=None, expert_width=None, device='cpu', lr=1e-3, type_lr=1e-3,
                        batch_size=2, epochs=2, type_dropout=.5, validate_every=2, checkpoint_every=1, resume=False, domain='human')
            def load(*a, **k):
                return copy.deepcopy(self.base), self.payload
            with patch.object(training.data_io, 'load_manifest', return_value=(dict(train=arrays, validation=arrays),
                    dict(checkpoint_sha256='c'*64))), patch.object(training.model_io, 'load_base', side_effect=load), \
                    patch.object(training.model_io, 'export', return_value={}):
                full = Path(directory) / 'full'; restarted = Path(directory) / 'restarted'
                clip = torch.nn.utils.clip_grad_norm_; clips = []
                def checked_clip(parameters, max_norm, **kwargs):
                    parameters = list(parameters)
                    gradients = [p.grad for p in parameters if p.grad is not None]
                    before = [g.clone() for g in gradients]
                    norm = torch.stack([g.float().square().sum() for g in before]).sum().sqrt()
                    returned = clip(parameters, max_norm, **kwargs)
                    self.assertEqual(max_norm, 1.)
                    factor = min(1., 1. / (float(norm) + 1e-6))
                    for old, new in zip(before, gradients):
                        torch.testing.assert_close(new, old * factor, rtol=1e-5, atol=1e-7)
                    torch.testing.assert_close(returned, norm, rtol=1e-5, atol=1e-7)
                    clips.append(float(norm))
                    return returned
                with patch.object(torch.nn.utils, 'clip_grad_norm_', checked_clip):
                    training.train(SimpleNamespace(**args, out=str(full)))
                self.assertEqual(len(clips), 4)
                original = torch.optim.AdamW.step
                attempts = [0]
                def interrupted(optimizer, *a, **k):
                    attempts[0] += 1
                    if attempts[0] == 2:
                        raise RuntimeError('injected before optimizer commit')
                    return original(optimizer, *a, **k)
                with patch.object(torch.optim.AdamW, 'step', interrupted), self.assertRaisesRegex(RuntimeError, 'injected'):
                    training.train(SimpleNamespace(**args, out=str(restarted)))
                saved = torch.load(restarted / 'resume.pt', weights_only=False)
                self.assertEqual(saved['step'], 1)
                training.train(SimpleNamespace(**dict(args, resume=True), out=str(restarted)))
                import signal
                terminated = Path(directory) / 'terminated'
                def terminate(optimizer, *a, **k):
                    result = original(optimizer, *a, **k)
                    signal.raise_signal(signal.SIGTERM)
                    return result
                previous_handler = signal.getsignal(signal.SIGTERM)
                with patch.object(torch.optim.AdamW, 'step', terminate), self.assertRaises(SystemExit) as stopped:
                    training.train(SimpleNamespace(**args, out=str(terminated)))
                self.assertEqual(stopped.exception.code, training.INTERRUPTED_EXIT_CODE)
                self.assertEqual(signal.getsignal(signal.SIGTERM), previous_handler)
                self.assertFalse((terminated / 'TRAINING_DONE.json').exists())
                self.assertEqual(torch.load(terminated / 'resume.pt', weights_only=False)['step'], 1)
                training.train(SimpleNamespace(**dict(args, resume=True), out=str(terminated)))
                deferred = Path(directory) / 'deferred'
                export_args = SimpleNamespace(**dict(args, defer_export=True), out=str(deferred))
                training.train(export_args)
                self.assertTrue((deferred / 'TRAINING_DONE.json').exists())
                self.assertFalse((deferred / 'DONE.json').exists())
                training.export_selected(export_args)
                self.assertTrue((deferred / 'DONE.json').exists())
                for extra in (dict(calculator_preparation='qualification.json'),
                              dict(calculator_preparation_sha256='d'*64)):
                    with patch.object(training.model_io, 'export') as exported:
                        with self.assertRaisesRegex(ValueError, 'calculator-off'):
                            training.export_selected(SimpleNamespace(**dict(vars(export_args), **extra)))
                        exported.assert_not_called()
                tied = Path(directory) / 'tied'
                with patch.object(training, 'evaluate', return_value=(1., np.zeros((4, 9)))) as scored:
                    training.train(SimpleNamespace(**dict(args, validate_every=3), out=str(tied)))
                self.assertEqual(scored.call_count, 2)
                tie_best = torch.load(tied / 'best.pt', weights_only=False)
                self.assertEqual(tie_best['step'], 3)  # step 4 is the final partial validation interval
                self.assertEqual([json.loads(line)['step'] for line in (tied / 'progress.jsonl').read_text().splitlines()], [3, 4])
                with (deferred / 'best.pt').open('ab') as changed:changed.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'declaration differs'):
                    training.export_selected(export_args)
            uninterrupted = torch.load(full / 'resume.pt', weights_only=False)
            resumed = torch.load(restarted / 'resume.pt', weights_only=False)
            after_term = torch.load(terminated / 'resume.pt', weights_only=False)
            self.assertEqual(uninterrupted['step'], resumed['step'])
            self.assertEqual(uninterrupted['signature']['bench_augmentation'], 'own-bench-and-switch-per-update-v1')
            self.assertEqual(uninterrupted['signature']['optimizer'], 'AdamW')
            self.assertEqual(uninterrupted['signature']['eligible_training_rows'], 4)
            self.assertEqual(uninterrupted['signature']['eligible_human_rows'], 4)
            self.assertEqual(uninterrupted['signature']['eligible_foulplay_rows'], 0)
            for name, value in self.base.state_dict().items():
                if name.startswith(('value_', 'opponent_semantic_head', 'hidden_species_head', 'hidden_variant_head', 'survival_head', 'final_hp_head')):
                    torch.testing.assert_close(uninterrupted['model']['base.' + name], value, rtol=0, atol=0)
            def equal(left, right):
                if torch.is_tensor(left): torch.testing.assert_close(left, right, rtol=0, atol=0)
                elif isinstance(left, dict):
                    self.assertEqual(left.keys(), right.keys())
                    for key in left: equal(left[key], right[key])
                elif isinstance(left, (list, tuple)):
                    self.assertEqual(len(left), len(right))
                    for a, b in zip(left, right): equal(a, b)
                else: self.assertEqual(left, right)
            equal(uninterrupted, after_term)
            self.assertEqual(uninterrupted['signature']['base_architecture'],
                             dict(width=8, layers=1, expert_width=12))
            equal(uninterrupted['optimizer'], resumed['optimizer'])
            equal(uninterrupted['visits'], resumed['visits'])
            equal(uninterrupted['type_counts'], resumed['type_counts'])
            proof = json.loads((full / 'TRAINING_DONE.json').read_text())
            self.assertEqual(proof['rows_visited_per_epoch'], [4, 4])
            self.assertEqual(proof['original_type_counts'], [2, 2, 2, 2, 0, 0])
            self.assertEqual(sum(proof['effective_type_counts']), 8)
            self.assertGreater(proof['type_dropout_rows'], 0)
            self.assertTrue(proof['frozen_auxiliary_parameters_unchanged'])
            self.assertTrue(proof['frozen_auxiliary_parameter_names'])
            for key in uninterrupted['model']:
                torch.testing.assert_close(uninterrupted['model'][key], resumed['model'][key], rtol=0, atol=0)
            torch.testing.assert_close(uninterrupted['rng'], resumed['rng'], rtol=0, atol=0)

    def test_calculator_off_rejects_supplied_qualification_before_optimizer(self):
        from unittest.mock import patch
        from gpu_engine import v5_reply_train as training
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'manifest'; manifest.write_text('synthetic')
            args = dict(cpu_threads=1, seed=0, manifest=str(manifest), checkpoint='fixture',
                        checkpoint_sha256='c'*64, layers=None, expert_width=None)
            with patch.object(training.data_io, 'load_manifest', return_value=(
                    {}, dict(checkpoint_sha256='c'*64))), \
                    patch.object(training.model_io, 'load_base', return_value=(self.base, self.payload)), \
                    patch.object(training.model_io, 'build') as built, \
                    patch.object(self.torch.optim, 'AdamW') as optimizer:
                for extra in (dict(calculator_preparation='qualification.json'),
                              dict(calculator_preparation_sha256='d'*64),
                              dict(calculator_preparation='', calculator_preparation_sha256='')):
                    with self.assertRaisesRegex(ValueError, 'calculator-off'):
                        training.train(SimpleNamespace(**args, **extra))
                built.assert_not_called(); optimizer.assert_not_called()
            plain = SimpleNamespace()
            self.assertIsNone(training.calculator_qualification(self.base, self.payload, {}, plain))
            for binding in (dict(calculator_preparation={}), dict(calculator={})):
                with self.assertRaisesRegex(ValueError, 'calculator-off'):
                    training.calculator_qualification(self.base, self.payload, binding, plain)

    def test_training_requires_cpu_store_proof_and_resume_binds_declaration(self):
        import copy
        from unittest.mock import patch
        from gpu_engine import v5_reply_train as training, v5_reply_data as data
        from gpu_engine.v5_reply_store_verify import verify
        arrays = {k: value[:, 0].numpy() for k, value in self.inputs.items() if k != 'history_mask'}
        arrays.update(label=np.arange(4), opponent_type=np.arange(4), forced=np.zeros(4, bool),
                      locked=np.zeros(4, bool), censor=np.zeros(4, int), legal_action_mask=np.ones((4, 9), bool))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); store = root / 'store'; manifest = root / 'manifest'
            records = [data.save_shard(root / (split + '.npz'), arrays, split=split,
                groups=[split]*4, binding=dict(checkpoint_sha256='c'*64)) for split in ('train', 'validation')]
            manifest.write_text('\n'.join(json.dumps(record) for record in records))
            data.load_manifest(manifest, materialize=store)
            args = dict(cpu_threads=1, seed=0, manifest=str(manifest), store=str(store), checkpoint='fixture',
                checkpoint_sha256='c'*64, layers=None, expert_width=None, device='cpu', lr=1e-3, type_lr=1e-3,
                batch_size=2, epochs=1, type_dropout=.5, validate_every=2, checkpoint_every=1, resume=False,
                domain='human', defer_export=True, out=str(root / 'fit'))
            with self.assertRaisesRegex(ValueError, 'CPU store verification'):
                training.train(SimpleNamespace(**args))
            verified = root / 'verified.json'
            proof = verify(store, manifest_sha256=data.file_digest(manifest), output=verified)
            args.update(store_verification=str(verified), store_verification_sha256=data.file_digest(verified))
            with patch.object(training.model_io, 'load_base', side_effect=lambda *a, **kw: (copy.deepcopy(self.base), self.payload)):
                training.train(SimpleNamespace(**args))
                saved = self.torch.load(root / 'fit/resume.pt', weights_only=False)
                self.assertEqual(saved['signature']['store_sha256'], proof['store_sha256'])
                self.assertEqual(saved['store_validation']['phase'], 'checkpoint')
                complete = json.loads((root / 'fit/TRAINING_DONE.json').read_text())
                self.assertEqual(complete['store_validation']['phase'], 'end_of_fit')
                checks = []
                def validator():
                    checks.append(len(checks) + 1)
                    return dict(store_sha256=proof['store_sha256'], checked=True)
                checked_args = SimpleNamespace(**dict(args, out=str(root / 'checked')))
                training.train(checked_args, store_validator=validator, store_validator_identity='fixture-v1')
                self.assertEqual(len(checks), 7)  # before/after load, three snapshots, selected, end
                complete = json.loads((root / 'checked/TRAINING_DONE.json').read_text())
                self.assertEqual(complete['store_validation']['details']['checked'], True)
                self.assertEqual(complete['signature']['store_validator_identity'], 'fixture-v1')
                best = self.torch.load(root / 'checked/best.pt', weights_only=False)
                self.assertEqual(best['store_validation']['phase'], 'selected_checkpoint')
                with self.assertRaisesRegex(ValueError, 'resume recipe/data differs'):
                    training.train(SimpleNamespace(**dict(args, out=str(root / 'checked'), resume=True)),
                                   store_validator=validator, store_validator_identity='fixture-v2')
                with self.assertRaisesRegex(ValueError, 'resume recipe/data differs'):
                    training.train(SimpleNamespace(**dict(args, out=str(root / 'checked'), resume=True)))
                complete.pop('store_validation')
                (root / 'checked/TRAINING_DONE.json').write_text(json.dumps(complete))
                with self.assertRaisesRegex(ValueError, 'final store validation'):
                    training.export_selected(checked_args)
                for fail_at, phase in ((1, 'before_load'), (5, 'selected_checkpoint'), (7, 'end_of_fit')):
                    calls = [0]; failure_out = root / ('refused-' + str(fail_at))
                    def refuse():
                        calls[0] += 1
                        if calls[0] == fail_at:
                            raise ValueError('injected store mutation')
                        return dict(store_sha256=proof['store_sha256'])
                    failed_args = SimpleNamespace(**dict(args, out=str(failure_out)))
                    with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, 'injected store mutation'):
                        training.train(failed_args, store_validator=refuse, store_validator_identity='fixture-v1')
                    self.assertFalse((failure_out / 'TRAINING_DONE.json').exists())
                    self.assertFalse((failure_out / 'DONE.json').exists())
                    refusal = json.loads((failure_out / 'STORE_VALIDATION_FAILED.json').read_text())
                    self.assertEqual(refusal['phase'], phase)
                    if fail_at <= 5:
                        self.assertFalse((failure_out / 'best.pt').exists())
                        self.assertFalse((failure_out / 'validation-logits.npy').exists())
                    with self.assertRaisesRegex(ValueError, 'previous store validation refusal'):
                        training.train(failed_args, store_validator=validator, store_validator_identity='fixture-v1')
                wrong_out = root / 'wrong-declaration'
                with self.assertRaisesRegex(ValueError, 'different declaration'):
                    training.train(SimpleNamespace(**dict(args, out=str(wrong_out))),
                        store_validator=lambda: dict(store_sha256='wrong'), store_validator_identity='fixture-v1')
                self.assertFalse((wrong_out / 'resume.pt').exists())
                declaration = store / 'store.json'; declaration.chmod(0o644)
                record = json.loads(declaration.read_text()); record['fixture_revision'] = 2
                declaration.write_text(json.dumps(record, sort_keys=True))
                verified2 = root / 'verified2.json'
                verify(store, manifest_sha256=data.file_digest(manifest), output=verified2)
                args.update(resume=True, store_verification=str(verified2), store_verification_sha256=data.file_digest(verified2))
                with self.assertRaisesRegex(ValueError, 'resume recipe/data differs'):
                    training.train(SimpleNamespace(**args))

    def test_bench_permutation_matches_independent_legacy_inputs_and_labels(self):
        from gpu_engine.v5_reply_augmentation import permute_bench, CALC_TOKEN_ORDER
        from gpu_engine.human_reply_train import shuffle_bench
        torch = self.torch
        legal = np.array([[True, False, True, False, True, False, True, False, True]]*4)
        labels = np.array([0, 4, 8, -1])
        old = {k: v[:, 0, :23].numpy().copy() for k, v in self.inputs.items() if k != 'history_mask'}
        old.update(legal=legal.copy(), label=labels.copy())
        permutation = shuffle_bench(old, 41)
        fresh, got_legal, got_labels = permute_bench(self.inputs, torch.tensor(legal), torch.tensor(labels), torch.tensor(permutation))
        for key in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
            np.testing.assert_array_equal(fresh[key][:, 0, :23], old[key])
            torch.testing.assert_close(fresh[key][:, :, 23:], self.inputs[key][:, :, 23:], rtol=0, atol=0)
        np.testing.assert_array_equal(got_legal, old['legal'])
        np.testing.assert_array_equal(got_labels, old['label'])
        torch.testing.assert_close(self.inputs['categorical_ids'][:, 0, 17:22, 3], torch.arange(1, 6).expand(4, -1))
        self.assertEqual(fresh[CALC_TOKEN_ORDER].shape, (4, 29))
        with self.assertRaisesRegex(ValueError, 'already applied'):
            permute_bench(fresh, got_legal, got_labels, torch.tensor(permutation))
        with self.assertRaisesRegex(ValueError, 'five-slot permutation'):
            permute_bench(self.inputs, got_legal, got_labels, torch.zeros(4, 5, dtype=torch.long))

    def test_calculator_bench_token_gather_matches_independent_cell_reindexing(self):
        from gpu_engine.v5_reply_augmentation import permute_bench, CALC_TOKEN_ORDER
        from pokezero import v5_calc_model as cm
        from tests.test_v5_calc_model import random_inputs
        from tests.test_v5_calc_layer import stand_in
        torch = self.torch
        _, declared = stand_in(self.config.width)
        self.base.v5_calc = cm.V5CalcLayer(self.config.width, declared, dtype=self.base.numeric_projection.weight.dtype)
        with torch.no_grad():
            for block in self.base.v5_calc.blocks.values():
                block.shared.normal_(std=.01)
                block.bias.normal_(std=.01)
        features, index = random_inputs(92, b=4, m=4)
        features, index = cm.torch_inputs(features, index)
        features = {key: value.float() if value.is_floating_point() else value for key, value in features.items()}
        canonical = dict(self.inputs)
        canonical.update({cm.STORE_PREFIX + k: v for k, v in features.items()})
        canonical.update({cm.STORE_PREFIX + cm.INDEX_PREFIX + k: v for k, v in index.items()})
        permutation = torch.tensor([[4, 1, 3, 0, 2], [1, 2, 3, 4, 0], [0, 4, 3, 2, 1], [3, 1, 0, 2, 4]])
        shuffled, _, _ = permute_bench(canonical, torch.ones(4, 9, dtype=torch.bool), torch.tensor([4, 0, 7, -1]), permutation)
        # Independent reference: physically reindex every canonical cell axis,
        # descriptor and gather index, not the learned output token tensor.
        own = torch.cat([torch.zeros(4, 1, dtype=torch.long), permutation + 1], 1)
        inverse = own.argsort(1)
        all_mons = torch.cat([own, torch.arange(6, 12).expand(4, -1)], 1)
        def gather(value, axis, order):
            shape = [4] + [1]*(value.ndim-1); shape[axis] = order.shape[1]
            size = list(value.shape); size[axis] = order.shape[1]
            return value.gather(axis, order.reshape(shape).expand(size))
        reference = dict(shuffled); reference.pop(CALC_TOKEN_ORDER)
        for key, axis, order in (
                ('mine', 1, own), ('cell_mine', 1, own), ('theirs', 3, own), ('cell_theirs', 3, own),
                ('pair', 1, own), ('pair_present', 1, own), ('mon', 1, all_mons),
                ('mon_present', 1, all_mons), ('move_desc', 1, all_mons)):
            reference[cm.STORE_PREFIX + key] = gather(features[key], axis, order)
        prefix = cm.STORE_PREFIX + cm.INDEX_PREFIX
        reference[prefix + 'own_active'] = inverse.gather(1, index['own_active'][:, None]).squeeze(1)
        reference[prefix + 'switch_own'] = inverse.gather(1, index['switch_own'].gather(1, permutation))
        reference[prefix + 'switch_ok'] = index['switch_ok'].gather(1, permutation)
        model = reply.build(self.base).eval()
        a = model(shuffled, torch.arange(4)); a.sum().backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        b = model(reference, torch.arange(4)); b.sum().backward()
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
        for name, parameter in model.named_parameters():
            if name in grads:
                torch.testing.assert_close(grads[name], parameter.grad, rtol=1e-4, atol=1e-5)
        self.assertTrue(any('v5_calc' in name and bool(value.abs().sum()) for name, value in grads.items()))

    def test_root_and_tree_use_reply_shape_not_player_shape(self):
        import jax.numpy as j
        from gpu_engine.depthn_reply_prior import ReplyPrior
        from gpu_engine.v5_model import Output
        # Authored dispatch fixture: player shape is never consulted by either
        # path; both consume this evaluator's independently configured output.
        class Evaluator:
            params = {'bias': j.arange(9, dtype=j.float32)}
            config = SimpleNamespace(width=16, layers=6)
            meta = {}
            def __call__(self, p, inputs):
                b = inputs['numeric_features'].shape[0]
                return Output(j.broadcast_to(p['bias'], (b, 9)), j.zeros(b), None, j.ones(b, bool))
        from collections import namedtuple
        Observation = namedtuple('Observation', 'error')
        def views(state, public, owner):
            observation = Observation(error=j.zeros(1, j.int32))
            return observation, observation, {}, {'numeric_features': j.zeros((1, 1, 29, 132))}
        evaluator = Evaluator()
        prior = ReplyPrior(SimpleNamespace(), evaluator, views=views)
        worlds = [SimpleNamespace(state=j.zeros(1), public=j.zeros(1)) for _ in range(2)]
        expected = np.broadcast_to(np.arange(9), (2, 9))
        np.testing.assert_array_equal(prior.logits(worlds, 0), expected)
        np.testing.assert_array_equal(prior.jit_logits(worlds, 0), expected)
        logits, usable, errors = prior.tree(2)(j.zeros((2, 1)), j.zeros((2, 1)), np.zeros(2, np.int32))
        np.testing.assert_array_equal(logits, expected)
        self.assertTrue(np.asarray(usable).all())
        self.assertFalse(np.asarray(errors).any())


if __name__ == '__main__':
    unittest.main()
