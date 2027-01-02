"""The v5 calculator layer's learner store (workstream I, I3; PREREG-M-I 3.4; candidate compaction).

- the precompute is row-independent: any chunk size gives bitwise the same store (A3's budgets pool per chunk);
- the packed store (cell blocks kept only for the units a row carries) rebuilds every batch's dense tensors bitwise,
  for slices and gathered batches, and is smaller than the dense store;
- the trainer rebuilds packed batches itself: training on a packed store is bitwise training on the dense store.
- the JAX store (the actor's calculator, through DLPack, the last chunk padded) is bitwise the Torch store.
Real features from the A3 corpus (synthetic rows, K1-subset posteriors) in the Torch CPU backend; the CUDA-graph replay
is gated on the GPU (bitwise eager on every row of a production-size round).
"""
import importlib.util
import unittest

import numpy as np

from _showdown_root import requires_showdown

HAS_TORCH = importlib.util.find_spec('torch') is not None


def _gpu_jax():
    try:
        import jax
        return jax.default_backend() == 'gpu'
    except Exception:
        return False


def merged_tables(ext, CT, M=10, R=2):
    from pokezero import v5_calc_model as cm
    tables = {cm.CALC_PREFIX + k: v for k, v in ext.items()}
    tables.update({cm.CLASS_PREFIX + k: v for k, v in CT.items()})
    tables['rung.M'] = np.zeros(M, np.int32)
    tables['rung.R'] = np.zeros(R, np.int32)
    return tables


def bits(t):
    import torch
    t = t.contiguous()
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def equal_trees(a, b):
    import torch
    if set(a) != set(b):
        return sorted(set(a) ^ set(b))
    return [k for k in sorted(a) if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype
            or not torch.equal(bits(a[k]), bits(b[k]))]


@requires_showdown()
@unittest.skipUnless(HAS_TORCH, 'requires torch')
class StoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from pokezero import v5_calc_model as cm
        from test_v5_calc_a3 import corpus
        cats, nums, ext, CT = corpus(24, 97)
        cls.numpy_tables = merged_tables(ext, CT)
        cls.tables = cm.tables_to_torch(cls.numpy_tables, 'cpu')
        cls.c = torch.as_tensor(cats.astype(np.int64))[:, None]
        cls.x = torch.as_tensor(nums)[:, None]

    def test_chunk_size_invariance(self):
        from pokezero import v5_calc_model as cm
        whole = cm.store_features(self.c, self.x, self.tables, None, chunk=24)
        for chunk in (5, 7, 16):
            got = cm.store_features(self.c, self.x, self.tables, None, chunk=chunk)
            self.assertEqual(equal_trees(whole, got), [], chunk)

    def test_packed_store_rebuilds_the_dense_batches(self):
        import types
        import torch
        from pokezero import v5_calc_model as cm
        dense = types.SimpleNamespace(tensors=dict(categorical_ids=self.c, numeric_features=self.x))
        packed = types.SimpleNamespace(tensors=dict(categorical_ids=self.c, numeric_features=self.x))
        cm.add_store_features(dense, self.tables, None, chunk=7)
        cm.add_store_features(packed, self.tables, None, chunk=5, packed=True)
        keys = [k for k in dense.tensors if k.startswith(cm.STORE_PREFIX)]
        n = self.c.shape[0]
        generator = torch.Generator().manual_seed(4)
        batches = [torch.arange(n), torch.arange(3, 11), torch.randint(0, n, (17,), generator=generator),
                   torch.tensor([5])]
        for index in batches:
            want = {k: dense.tensors[k].index_select(0, index) for k in keys}
            batch = {k: v.index_select(0, index) for k, v in packed.tensors.items()}
            got = cm.unpack_batch(batch, packed.v5_calc_packed)
            got = {k: v for k, v in got.items() if k.startswith(cm.STORE_PREFIX)}
            self.assertEqual(equal_trees(want, got), [], index[:4].tolist())
        sizes = dict(dense=cm.store_bytes(dense), packed=cm.store_bytes(packed))
        units = {k: int(v.shape[0]) - 1 for k, v in packed.v5_calc_packed.items()}
        print('store bytes per row:', {k: round(v['total'] / n) for k, v in sizes.items()}, 'packed units:', units,
              'of', dict(theirs=n * 60, mine=n * 6))
        self.assertLess(sizes['packed']['total'], sizes['dense']['total'])

    @unittest.skipUnless(importlib.util.find_spec('jax') is not None and _gpu_jax(), 'GPU only (CPU compiles of the '
                         'jitted mixtures exceed 3 h)')
    def test_jax_store_is_chunk_invariant(self):
        # the JAX calculator (the actor's) builds the store through DLPack: a padded chunk size gives bitwise the one-chunk
        # store, dense and packed (same backend; GPU Torch and JAX mixtures differ in last bits)
        import types
        from pokezero import v5_calc_model as cm
        c, x = self.c.cuda(), self.x.cuda()      # the store's rows live on the GPU, so DLPack hands JAX GPU arrays
        whole = types.SimpleNamespace(tensors=dict(categorical_ids=c, numeric_features=x))
        cm.add_store_features(whole, None, None, chunk=24, backend='jax', numpy_tables=self.numpy_tables)
        want = {k: v for k, v in whole.tensors.items() if k.startswith(cm.STORE_PREFIX)}
        for chunk, packed in ((16, False), (16, True)):     # one jitted program (CPU compiles are slow); 24 rows: padded
            store = types.SimpleNamespace(tensors=dict(categorical_ids=c, numeric_features=x))
            stats = {}
            cm.add_store_features(store, None, None, chunk=chunk, packed=packed, backend='jax',
                                  numpy_tables=self.numpy_tables, stats=stats)
            self.assertEqual(stats['chunks'], -(-c.shape[0] // chunk))
            if packed:
                got = cm.unpack_batch(dict(store.tensors), store.v5_calc_packed)
            else:
                got = store.tensors
            got = {k: v for k, v in got.items() if k.startswith(cm.STORE_PREFIX)}
            self.assertEqual(equal_trees(want, got), [], (chunk, packed))


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class PackedTrainerTests(unittest.TestCase):
    def test_shared_coordinates_preserve_sparse_and_empty_unit_bytes(self):
        import torch
        from pokezero import v5_calc_model as cm
        from test_v5_calc_layer import store_inputs
        inputs = store_inputs(4, 5)
        for value in inputs.values():
            value.zero_()
        for sparse in (False, True):
            if sparse:
                inputs[cm.STORE_PREFIX + 'theirs'][2, 1, 0] = -0.0
                inputs[cm.STORE_PREFIX + 'cell_theirs'][0, 4, 2] = True
                inputs[cm.STORE_PREFIX + 'mine'][1, :, :, 3] = 1
                inputs[cm.STORE_PREFIX + 'cell_mine'][3, :, :, 2] = True
            rows, parts = cm.pack_chunk(inputs)
            rows, blobs = cm.pack_store(rows, {k: [v] for k, v in parts.items()})
            actual = cm.unpack_batch(rows, blobs)
            self.assertEqual(actual.keys(), inputs.keys())
            for name, value in inputs.items():
                self.assertTrue(torch.equal(bits(actual[name]), bits(value)), name)

    def test_training_on_a_packed_store_is_training_on_the_dense_store(self):
        import torch
        import test_v2_trainer as tt
        from pokezero import v2_trainer as v2, v5_calc_model as cm, v5_training as v5
        from test_v5_calc_layer import stand_in, store_inputs
        batch = tt.varied_batch(rows=6, seed=8)
        model, loss, train = tt.configurations(epochs=2, batch_size=3, schedule='mit-thesis')
        tables, declared = stand_in(model.width)
        inputs = store_inputs(6, 5)
        # sparse units, as real rows have them: zero some (their slot, candidate) and their-slot blocks
        rng = np.random.default_rng(2)
        drop_t = torch.as_tensor(rng.random((6, 6, 4)) < 0.5)
        drop_m = torch.as_tensor(rng.random((6, 6)) < 0.4)
        inputs[cm.STORE_PREFIX + 'theirs'][drop_t] = 0
        inputs[cm.STORE_PREFIX + 'cell_theirs'][drop_t] = False
        inputs[cm.STORE_PREFIX + 'move_desc'][:, 6:][drop_t] = 0
        inputs[cm.STORE_PREFIX + 'mine'].permute(0, 3, 1, 2, 4)[drop_m] = 0
        inputs[cm.STORE_PREFIX + 'cell_mine'].permute(0, 3, 1, 2)[drop_m] = False
        rows, blobs = cm.pack_chunk({k: v.clone() for k, v in inputs.items()})
        rows, blobs = cm.pack_store(rows, {k: [v] for k, v in blobs.items()})
        results = []
        for kind in ('dense', 'packed'):
            torch.manual_seed(0)
            runtime = v2.create(model, loss, train, v2.V2Config(order='shuffled'), enable_v5=True, self_moves=True,
                                v5_calc=(tables, declared))
            store = tt.store_of(batch, model, loss)
            if kind == 'dense':
                store.tensors.update(inputs)
            else:
                store.tensors.update(rows)
                store.v5_calc_packed = blobs
            v2.Trainer(runtime).train(store, window=v5.DeclaredGameWindow(0, 4, 4))
            results.append({k: v.detach().clone() for k, v in runtime.model.state_dict().items()})
        self.assertEqual([k for k in results[0] if not torch.equal(results[0][k], results[1][k])], [])
        self.assertTrue(any(float(b.abs().max()) > 0 for k, b in results[1].items() if k.endswith('.shared')))


if __name__ == '__main__':
    unittest.main()
