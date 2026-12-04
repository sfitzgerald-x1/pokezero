"""The v5 calculator model layer (pokezero.v5_calc_model; PREREG-M-I 3.2 with the 2026-12-03 output-map ruling).

- parameter shapes and count (W_shared only, no per-slot maps);
- update 0 is exactly neutral (the maps and bias start at zero), and the first backward reaches the maps;
- every block reads exactly the cells PREREG 3.2 names: the Torch layer against a per-token, per-slot, per-cell loop
  written from the table, with random parameters, features, presence masks and indices;
- JAX against Torch on the same parameters (float32 tight; bf16 reported).
"""
import importlib.util
import math
import unittest

import numpy as np

from pokezero import v5_calc_model as cm

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_JAX = importlib.util.find_spec('jax') is not None
WIDTH = 32


def random_inputs(seed, b=3, m=4):
    rng = np.random.default_rng(seed)
    f = lambda *shape: rng.standard_normal(shape).astype(np.float32)
    feats = dict(mine=f(b, 6, 4, 6, 44), theirs=f(b, 6, m, 6, 48), move_desc=f(b, 12, max(4, m), 7), pair=f(b, 6, 6, 9),
                 mon=f(b, 12, 17), field=f(b, 7), cell_mine=rng.random((b, 6, 4, 6)) < 0.6,
                 cell_theirs=rng.random((b, 6, m, 6)) < 0.6, pair_present=rng.random((b, 6, 6)) < 0.8,
                 mon_present=rng.random((b, 12)) < 0.8)
    feats['cell_mine'][0, 2] = False                    # a mon with no cells at all (empty pools)
    index = dict(own_active=rng.integers(0, 6, b), opp_active=rng.integers(0, 6, b),
                 has_own_active=np.array([True] * (b - 1) + [False]), has_opp_active=rng.random(b) < 0.8,
                 switch_own=rng.integers(0, 6, (b, 5)), switch_ok=rng.random((b, 5)) < 0.8,
                 action_move=rng.integers(0, 4, (b, 4)), action_ok=rng.random((b, 4)) < 0.8)
    return feats, index


def random_params(seed, width=WIDTH):
    rng = np.random.default_rng(seed)
    return {k: (rng.standard_normal(s) * 0.2).astype(np.float32) for k, s in cm.parameter_shapes(width).items()}


def gelu(x):
    from math import erf
    return 0.5 * x * (1 + np.vectorize(erf)(x / math.sqrt(2)))


def reference(params, feats, index, width=WIDTH):
    """PREREG 3.2's table as loops: per block, token, slot and cell."""
    b = feats['mine'].shape[0]
    m = feats['theirs'].shape[2]
    out = np.zeros((b, 29, width))
    mine = lambda r, i, k, j: (np.concatenate([feats['mine'][r, i, k, j], feats['move_desc'][r, i, k]]),
                               feats['cell_mine'][r, i, k, j])
    theirs = lambda r, j, n, i: (np.concatenate([feats['theirs'][r, j, n, i], feats['move_desc'][r, 6 + j, n]]),
                                 feats['cell_theirs'][r, j, n, i])
    pair = lambda r, i, j: (feats['pair'][r, i, j], feats['pair_present'][r, i, j])
    mon = lambda r, i: (feats['mon'][r, i], feats['mon_present'][r, i])

    def gate(cell, ok):
        return cell[0], bool(cell[1] and ok)

    def own_blocks(r, i, ok=True):
        ia, ja, hi, hj = (index[k][r] for k in ('own_active', 'opp_active', 'has_own_active', 'has_opp_active'))
        return dict(
            out=[[gate(mine(r, i, k, j), ok) for k in range(4)] for j in range(6)],
            inn=[[gate(theirs(r, j, n, i), ok) for n in range(m)] for j in range(6)],
            out_act=[[gate(mine(r, i, k, ja), ok and hj) for k in range(4)]],
            in_act=[[gate(theirs(r, ja, n, i), ok and hj) for n in range(m)]])

    for r in range(b):
        ia, ja, hi, hj = (index[k][r] for k in ('own_active', 'opp_active', 'has_own_active', 'has_opp_active'))
        tokens = {}
        for i in range(6):
            o = own_blocks(r, i)
            tokens[('own_out', 1 + i)] = o['out']
            tokens[('own_in', 1 + i)] = o['inn']
            tokens[('own_pair', 1 + i)] = [[pair(r, i, j)] for j in range(6)]
            tokens[('own_mon', 1 + i)] = [[mon(r, i)]]
            tokens[('own_out_act', 1 + i)] = o['out_act']
            tokens[('own_in_act', 1 + i)] = o['in_act']
            tokens[('own_pair_act', 1 + i)] = [[gate(pair(r, i, ja), hj)]]
        for j in range(6):
            tokens[('opp_out', 7 + j)] = [[theirs(r, j, n, i) for n in range(m)] for i in range(6)]
            tokens[('opp_in', 7 + j)] = [[mine(r, i, k, j) for k in range(4)] for i in range(6)]
            tokens[('opp_pair', 7 + j)] = [[pair(r, i, j)] for i in range(6)]
            tokens[('opp_mon', 7 + j)] = [[mon(r, 6 + j)]]
            tokens[('opp_out_act', 7 + j)] = [[gate(theirs(r, j, n, ia), hi) for n in range(m)]]
            tokens[('opp_in_act', 7 + j)] = [[gate(mine(r, ia, k, j), hi) for k in range(4)]]
            tokens[('opp_pair_act', 7 + j)] = [[gate(pair(r, ia, j), hi)]]
        for t in range(4):
            k, ok = index['action_move'][r, t], bool(index['action_ok'][r, t] and hi)
            tokens[('move', 13 + t)] = [[gate(mine(r, ia, k, j), ok)] for j in range(6)]
            tokens[('move_act', 13 + t)] = [[gate(mine(r, ia, k, ja), ok and hj)]]
        for s in range(5):
            o = own_blocks(r, index['switch_own'][r, s], bool(index['switch_ok'][r, s]))
            tokens[('switch_out', 17 + s)] = o['out']
            tokens[('switch_in', 17 + s)] = o['inn']
            tokens[('switch_out_act', 17 + s)] = o['out_act']
            tokens[('switch_in_act', 17 + s)] = o['in_act']
        tokens[('field', 0)] = [[(feats['field'][r], True)]]
        for (name, token), slots in tokens.items():
            p = lambda key: params[f'{cm.PARAM_PREFIX}{name}.{key}'].astype(np.float64)
            total = np.zeros(width)
            for cells in slots:
                hs = [gelu(x.astype(np.float64) @ p('w1') + p('b1')) for x, present in cells if present]
                pooled = (np.concatenate([np.sum(hs, 0), np.max(hs, 0)]) if hs else np.zeros(2 * cm.HIDDEN))
                total += pooled @ p('shared')
            out[r, token] += total + p('bias')
    return out


class ShapeTests(unittest.TestCase):
    def test_parameter_count(self):
        count = cm.parameter_count(512)
        self.assertEqual(len(cm.BLOCKS), 21)
        self.assertTrue(1.40e6 < count < 1.48e6, count)
        print('v5 calculator layer parameters at width 512:', count)
        with self.assertRaisesRegex(ValueError, 'ruling'):
            cm.declaration({}, width=512, slot_maps=True)

    def test_declaration_binds_the_calculator_version(self):
        """pokezero.v5_calc.2 (2026-12-03: fixed-damage immunity, a landed hit deals at least 1): a layer declared
        under .1 names a different calculator contract and is refused."""
        from pokezero import v5_calc as v5
        self.assertEqual(v5.VERSION, 'pokezero.v5_calc.2')
        calc = dict(version=v5.VERSION, normalisation_sha256=v5.normalisation_sha256())
        self.assertEqual(cm.check_declaration(cm.declaration(calc, width=WIDTH))['calc']['version'], v5.VERSION)
        for version in ('pokezero.v5_calc.1', None):
            with self.assertRaisesRegex(ValueError, 'different calculator contract'):
                cm.check_declaration(cm.declaration(dict(calc, version=version), width=WIDTH))


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TorchTests(unittest.TestCase):
    def layer(self, params=None):
        import torch
        layer = cm.V5CalcLayer(WIDTH, cm.declaration({'calc': 'test'}, width=WIDTH), dtype=torch.float32)
        if params is not None:
            state = {k[len(cm.PARAM_PREFIX):].replace('.', '.', 1): v for k, v in params.items()}
            for name, value in state.items():
                block, key = name.split('.')
                getattr(layer.blocks[block], key).data.copy_(torch.as_tensor(value))
        return layer

    def test_update_zero_is_neutral_and_maps_get_gradients(self):
        import torch
        layer = self.layer()
        feats, index = random_inputs(1)
        f, i = cm.torch_inputs(feats, index)
        out = layer(f, i)
        self.assertEqual(tuple(out.shape), (3, 29, WIDTH))
        self.assertEqual(float(out.abs().max()), 0.0)
        (out * torch.randn_like(out)).sum().backward()
        blocks = layer.blocks
        self.assertTrue(any(float(b.shared.grad.abs().max()) > 0 for b in blocks.values()))
        self.assertTrue(all(float(b.bias.grad.abs().max()) > 0 for b in blocks.values()))
        # W1 is drawn from each block's own seeded generator: two layers with one declaration are equal
        again = self.layer()
        for name in blocks:
            self.assertTrue(torch.equal(blocks[name].w1, again.blocks[name].w1))

    def test_blocks_read_the_registered_cells(self):
        import torch
        params = random_params(2)
        layer = self.layer(params)
        for seed in (3, 4):
            feats, index = random_inputs(seed)
            f, i = cm.torch_inputs(feats, index)
            got = layer(f, i).detach().double().numpy()
            want = reference(params, feats, index)
            self.assertLess(float(np.abs(got - want).max()), 1e-3 * max(1.0, float(np.abs(want).max())))


@unittest.skipUnless(HAS_TORCH and HAS_JAX, 'requires torch and jax')
class JaxTests(unittest.TestCase):
    def test_jax_matches_torch(self):
        import torch
        params = random_params(5)
        layer = TorchTests.layer(self, params)
        feats, index = random_inputs(6)
        torch_out = layer(*cm.torch_inputs(feats, index)).detach().numpy()
        jf, ji = cm.jax_inputs(feats, index)
        import jax.numpy as j
        jparams = {k: j.asarray(v) for k, v in params.items()}
        f32 = np.asarray(cm.jax_apply(jparams, jf, ji, dtype='float32'))
        bf16 = np.asarray(cm.jax_apply(jparams, jf, ji, dtype='bfloat16'))
        scale = max(1.0, float(np.abs(torch_out).max()))
        self.assertLess(float(np.abs(f32 - torch_out).max()), 1e-4 * scale)
        print('v5 calculator layer JAX vs Torch: float32 max |diff|', float(np.abs(f32 - torch_out).max()),
              'bf16 max |diff|', float(np.abs(bf16 - torch_out).max()), 'scale', scale)
        self.assertLess(float(np.abs(bf16 - torch_out).max()), 0.1 * scale)


if __name__ == '__main__':
    unittest.main()
