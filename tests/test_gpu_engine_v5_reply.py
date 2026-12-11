"""Synthetic v5 reply fold, input-privacy and serving regression tests."""
from dataclasses import replace
import hashlib
import importlib.util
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
                        batch_size=2, epochs=2, type_dropout=.5, validate_every=2, checkpoint_every=1, resume=False)
            def load(*a, **k):
                return copy.deepcopy(self.base), self.payload
            with patch.object(training.data_io, 'load_manifest', return_value=(dict(train=arrays, validation=arrays),
                    dict(checkpoint_sha256='c'*64))), patch.object(training.model_io, 'load_base', side_effect=load), \
                    patch.object(training.model_io, 'export', return_value={}):
                full = Path(directory) / 'full'; restarted = Path(directory) / 'restarted'
                training.train(SimpleNamespace(**args, out=str(full)))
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
                deferred = Path(directory) / 'deferred'
                export_args = SimpleNamespace(**dict(args, defer_export=True), out=str(deferred))
                training.train(export_args)
                self.assertTrue((deferred / 'TRAINING_DONE.json').exists())
                self.assertFalse((deferred / 'DONE.json').exists())
                training.export_selected(export_args)
                self.assertTrue((deferred / 'DONE.json').exists())
                with (deferred / 'best.pt').open('ab') as changed:changed.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'declaration differs'):
                    training.export_selected(export_args)
            uninterrupted = torch.load(full / 'resume.pt', weights_only=False)
            resumed = torch.load(restarted / 'resume.pt', weights_only=False)
            self.assertEqual(uninterrupted['step'], resumed['step'])
            for key in uninterrupted['model']:
                torch.testing.assert_close(uninterrupted['model'][key], resumed['model'][key], rtol=0, atol=0)
            torch.testing.assert_close(uninterrupted['rng'], resumed['rng'], rtol=0, atol=0)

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
