"""The v5 calculator layer through the V2 trainer and the JAX actor (workstream I, I2/I3; PREREG-M-I 3.2-3.4, 3.6).

- update 0 is the model without the layer: same base parameters (the layer draws from its own generator), bitwise
  equal outputs (the maps start at zero);
- training moves the maps; checkpoints carry the declaration and tables, resume refuses a different declaration, and
  a warm start adds exactly the layer to a checkpoint without it;
- the exported actor archive carries the layer and its tables, and the JAX forward with the same stored inputs matches
  the Torch learner's forward.
The layer's inputs here are random canonical features of the stored rows' shapes (the calculator itself is tested in
test_v5_calc*); the tables are a small stand-in bound by their declaration.
"""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_JAX = importlib.util.find_spec('jax') is not None


def stand_in(width):
    from pokezero import v5_calc as v5, v5_calc_classes as vcl, v5_calc_model as cm
    tables = {'c.stand_in': np.arange(4, dtype=np.int32), 'rung.M': np.zeros(4, np.int32), 'rung.R': np.zeros(2, np.int32)}
    calc = dict(version=v5.VERSION, rung=dict(cm.RUNG_DEFAULT, M=4, R=2), normalisation_sha256=v5.normalisation_sha256(),
                tables_sha256=vcl.tables_sha256(tables), k1={}, source={})
    return tables, cm.declaration(calc, width=width)


def store_inputs(n, seed):
    """Store keys of random layer inputs for n rows (float16 groups as features() stores them)."""
    import torch
    from pokezero import v5_calc_model as cm
    from test_v5_calc_model import random_inputs
    feats, index = random_inputs(seed, b=n, m=4)
    out = {}
    for k, v in feats.items():
        value = torch.as_tensor(v)
        out[cm.STORE_PREFIX + k] = value.half() if value.is_floating_point() else value
    for k, v in index.items():
        out[cm.STORE_PREFIX + cm.INDEX_PREFIX + k] = torch.as_tensor(np.asarray(v))
    return out


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TrainerLayerTests(unittest.TestCase):
    def setUp(self):
        import test_v2_trainer as tt
        self.tt = tt
        self.batch = tt.varied_batch(rows=6, seed=8)
        self.model, self.loss, self.train = tt.configurations(epochs=1, batch_size=3, schedule='mit-thesis')
        self.tables, self.declared = stand_in(self.model.width)

    def store(self, seed=5):
        store = self.tt.store_of(self.batch, self.model, self.loss)
        store.tensors.update(store_inputs(store.tensors['categorical_ids'].shape[0], seed))
        return store

    def test_update_zero_is_the_model_without_the_layer(self):
        import torch
        from pokezero import v2_trainer as v2
        with_layer = v2.create(self.model, self.loss, self.train, enable_v5=True, self_moves=True,
                               v5_calc=(self.tables, self.declared))
        without = v2.create(self.model, self.loss, self.train, enable_v5=True, self_moves=True)
        base = without.model.state_dict()
        for name, value in with_layer.model.state_dict().items():
            if not name.startswith('v5_calc.'):
                self.assertTrue(torch.equal(value, base[name]), name)
        store = self.store()
        experts = v2.expert_indices(without.model, 'cpu')
        with_layer.model.eval(); without.model.eval()
        with torch.no_grad():
            a = v2.forward_unchecked(with_layer.model, store.tensors, include_auxiliary=False, experts=experts)
            b = v2.forward_unchecked(without.model, {k: v for k, v in store.tensors.items() if not k.startswith('v5_calc.')},
                                     include_auxiliary=False, experts=experts)
        self.assertTrue(torch.equal(a.policy_logits, b.policy_logits))
        self.assertTrue(torch.equal(a.value, b.value))

    def test_training_checkpoints_resume_and_warm_start(self):
        import torch
        from pokezero import v2_trainer as v2, v5_training as v5
        runtime = v2.create(self.model, self.loss, self.train, v2.V2Config(order='shuffled'), enable_v5=True,
                            self_moves=True, v5_calc=(self.tables, self.declared))
        v2.Trainer(runtime).train(self.store(), window=v5.DeclaredGameWindow(0, 4, 4))
        shared = [b.shared for b in runtime.model.v5_calc.blocks.values()]
        self.assertTrue(any(float(s.abs().max()) > 0 for s in shared))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'v2.pt'
            v2.save_checkpoint(path, runtime)
            resumed = v2.load_checkpoint(path, enable_v5=True, v5_calc=(self.tables, self.declared))
            for name, value in runtime.model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.model.state_dict()[name]), name)
            with self.assertRaisesRegex(ValueError, 'v5 calculator declaration differs'):
                v2.load_checkpoint(path, enable_v5=True)
            # a checkpoint without the layer: refused unless the first load of a branch (warm start)
            plain = v2.create(self.model, self.loss, self.train, v2.V2Config(order='shuffled'), enable_v5=True,
                              self_moves=True)
            v2.Trainer(plain).train(self.tt.store_of(self.batch, self.model, self.loss),
                                    window=v5.DeclaredGameWindow(0, 4, 4))
            parent = Path(directory) / 'parent.pt'
            v2.save_checkpoint(parent, plain)
            with self.assertRaisesRegex(ValueError, 'not a warm-start branch'):
                v2.load_checkpoint(parent, enable_v5=True, v5_calc=(self.tables, self.declared))
            warm = v2.load_checkpoint(parent, enable_v5=True, v5_calc=(self.tables, self.declared), calc_warm_start=True)
            for name, value in plain.model.state_dict().items():
                self.assertTrue(torch.equal(value, warm.model.state_dict()[name]), name)
            self.assertEqual(max(float(b.shared.abs().max()) for b in warm.model.v5_calc.blocks.values()), 0.0)

    def test_previous_calculator_version_is_refused(self):
        """A checkpoint and an actor archive written under pokezero.v5_calc.1 (before the 2026-12-03 fixed-damage fix)
        are refused by this source: on resume (under either declaration) and on archive load."""
        from unittest import mock
        from gpu_engine import v5_model as actor
        from pokezero import v2_trainer as v2, v5_calc as calc
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'v2.pt'; archive = Path(directory) / 'actor.npz'
            with mock.patch.object(calc, 'VERSION', 'pokezero.v5_calc.1'):
                old_tables, old = stand_in(self.model.width)
                runtime = v2.create(self.model, self.loss, self.train, v2.V2Config(order='shuffled'), enable_v5=True,
                                    self_moves=True, v5_calc=(old_tables, old))
                saved = v2.save_checkpoint(checkpoint, runtime)
                receipt = v2.export_actor(checkpoint, archive)
            self.assertEqual(old['calc']['version'], 'pokezero.v5_calc.1')
            self.assertEqual(self.declared['calc']['version'], 'pokezero.v5_calc.2')
            for declared in ((self.tables, self.declared), (old_tables, old)):
                with self.assertRaisesRegex(ValueError, 'different calculator contract'):
                    v2.load_checkpoint(checkpoint, enable_v5=True, v5_calc=declared)
            with self.assertRaisesRegex(ValueError, 'different calculator contract'):
                actor.load(archive, expected_archive_sha256=receipt['weights_archive_sha256'],
                           expected_checkpoint_sha256=saved['sha256'],
                           expected_category_vocabulary_sha256=self.model.category_vocabulary_sha256,
                           expected_label_vocabulary_sha256=self.model.label_vocabulary.sha256, enable_v5=True)
            with self.assertRaisesRegex(ValueError, 'different calculator contract'):
                v2.create(self.model, self.loss, self.train, enable_v5=True, self_moves=True, v5_calc=(old_tables, old))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_archive_and_jax_forward_match_the_learner(self):
        import torch
        import jax.numpy as j
        from gpu_engine import v5_model as actor
        from pokezero import v2_trainer as v2, v5_calc_model as cm, v5_training as v5
        runtime = v2.create(self.model, self.loss, self.train, v2.V2Config(order='shuffled'), enable_v5=True,
                            self_moves=True, v5_calc=(self.tables, self.declared))
        with torch.no_grad():   # non-zero maps so the layer's contribution is tested
            generator = torch.Generator().manual_seed(3)
            for block in runtime.model.v5_calc.blocks.values():
                block.shared.copy_(torch.randn(block.shared.shape, generator=generator) * 0.05)
                block.bias.copy_(torch.randn(block.bias.shape, generator=generator) * 0.05)
        store = self.store(seed=9)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'v2.pt'; archive = Path(directory) / 'actor.npz'
            saved = v2.save_checkpoint(checkpoint, runtime)
            receipt = v2.export_actor(checkpoint, archive)
            params, config, metadata = actor.load(archive, expected_archive_sha256=receipt['weights_archive_sha256'],
                expected_checkpoint_sha256=saved['sha256'], expected_category_vocabulary_sha256=self.model.category_vocabulary_sha256,
                expected_label_vocabulary_sha256=self.model.label_vocabulary.sha256, enable_v5=True)
        self.assertEqual(metadata['v5_calc'], self.declared)
        self.assertTrue(any(k.startswith(cm.TABLE_PREFIX) for k in params))
        runtime.model.eval()
        with torch.no_grad():
            expected = v2.forward_unchecked(runtime.model, store.tensors, include_auxiliary=False,
                                            experts=v2.expert_indices(runtime.model, 'cpu'))
        inputs = {name: j.asarray(store.tensors[name].numpy()) for name in v2.MODEL_INPUTS}
        feats, index = cm.batch_inputs(store.tensors)
        calc = {k: j.asarray(v.numpy()) for k, v in feats.items()}
        calc['index'] = {k: j.asarray(v.numpy()) for k, v in index.items()}
        output = actor.forward(params, inputs, config, calc_features=calc)
        np.testing.assert_allclose(np.asarray(output.policy_logits), expected.policy_logits.numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(output.value), expected.value.numpy(), rtol=1e-4, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
