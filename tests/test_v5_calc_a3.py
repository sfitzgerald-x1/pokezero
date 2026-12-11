"""A3 (decided-cell skipping, PREREG-M-I 2.3 / 3.5) and candidate compaction: v5_calc.compute with them on is bitwise
the full enumeration over every cell.

Every output of compute() and features() (raw columns, masks, indices, canonical float16 features) is compared bit for
bit between A3 on (the declared budgets), A3 off (every KO-in-3 and two-hit enumeration over every cell), a budget so
small that every call overflows (the full-enumeration fallback) and a budget that never overflows, under point (M2)
and mixture (M3) semantics, in the numpy, Torch (CPU) and JAX (eager, and jitted on the GPU) backends. Jitted on XLA:CPU
the A3 and A3-off programs fuse differently, so there they agree to rounding (test_jax_jit_cpu_rounding). The census shows
the corpus exercises all three KO-in-3 decisions (decided 0, decided certain, enumerated). The GPU backends run the same
comparison in the GPU gate (``bitwise_report`` is shared).
"""
import unittest

import numpy as np

from pokezero import damage_calc as dc, v5_calc as v5, v5_calc_classes as cl
from _showdown_root import requires_showdown
from test_damage_calc import dex, to_numpy

try:
    import torch
except ImportError:
    torch = None
try:
    import jax
except ImportError:
    jax = None

TINY = dict(ko3=1e-9, two=1e-9, jm=1e-9)   # one cell / unit per row: every call with more falls back to full
ROOMY = dict(ko3=1.0, two=1.0, jm=1.0)     # never overflows: every undecided cell and live unit compacted
NO_JM = dict(ko3=0.35, two=0.06)          # A3 without candidate compaction


def corpus(rows, seed, edit=None):
    """Synthetic rows (gen3 pool) with field, PP, boosts, per-mon state and K1-subset posterior lanes; ``edit(cats,
    nums, tables, text)`` -> the same, applied after the posterior lanes (focused cases)."""
    import test_v5_calc as tv
    from test_v5_calc_classes import K1, with_posterior
    cats, nums, tables, text = tv.synthetic5(rows, seed)
    nums = tv.with_pp(cats, tv.with_field(cats, nums, seed), seed)
    cats = tv.with_boosts(cats, nums, text, seed)
    cats, nums = tv.with_state(cats, nums, text, seed)
    cats, nums = with_posterior(cats, nums, text, seed)
    if edit is not None:
        cats, nums, tables, text = edit(cats, nums, tables, text)
    ext = v5.extend_tables(tables, text, dex())
    CT = cl.build(K1, text, dex(), mv_key=ext['mv_key'])
    # two-hit moves on some of my mons (the pool's are rare; the two-hit sums must be exercised)
    rows = {t: r for r, t in enumerate(text) if t}
    two = [rows[f'belief:possible_move:{m}'] for m in sorted(dc.TWO_HIT) if f'belief:possible_move:{m}' in rows]
    rng = np.random.default_rng(seed + 11)
    L = dc.LAYOUT
    for b in range(len(cats)):
        for i in range(1, 7):
            if two and nums[b, i, L['PRESENT']] > 0.5 and rng.random() < 0.25:
                k = int(rng.integers(4))
                cats[b, i, L['CAT_MOVE'] + k] = two[int(rng.integers(len(two)))]
                nums[b, i, L['PP_VALID'] + k] = 1.0
    return cats, nums, ext, CT


def flat(tree, prefix=''):
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict):
            out.update(flat(v, f'{prefix}{k}.'))
        else:
            out[prefix + k] = v
    return out


def outputs(ops, cats, nums, T, C, a3, M=10, R=2):
    """Every array of compute() and features() (numpy-able tree, flat keys)."""
    out = v5.compute(cats, nums, T, ops, law_lanes=True, classes=C, M=M, R=R, a3=a3)
    feats = v5.features(out, ops)
    tree = flat({k: v for k, v in out.items()})
    tree.update(flat(feats, 'features.'))
    return tree


def bits(x):
    x = np.ascontiguousarray(np.asarray(x))
    if x.dtype.kind == 'f':
        return x.view({2: np.uint16, 4: np.uint32, 8: np.uint64}[x.itemsize])
    return x


def bitwise_report(a, b):
    """(differing keys with their count of differing elements, compared keys, compared elements)."""
    a, b = to_numpy(a), to_numpy(b)
    if set(a) != set(b):
        return {'<keys>': sorted(set(a) ^ set(b))}, 0, 0
    bad, n = {}, 0
    for k in sorted(a):
        x, y = bits(a[k]), bits(b[k])
        if x.shape != y.shape or x.dtype != y.dtype:
            bad[k] = f'shape/dtype {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}'
            continue
        diff = int(np.count_nonzero(x != y))
        n += x.size
        if diff:
            bad[k] = diff
    return bad, len(a), n


@requires_showdown()
class A3BitwiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = corpus(24, 97)

    def run_ops(self, ops, classes=True, jit=False, variants=(None, TINY, ROOMY)):
        cats, nums, ext, CT = self.data
        T = dc.device_tables(ext, ops)
        C = dc.device_tables(CT, ops) if classes else None
        c, x = ops.asarray(cats), ops.asarray(nums)

        def run(a3):
            if jit:
                return jax.jit(lambda c_, x_: outputs(ops, c_, x_, T, C, a3))(c, x)
            return outputs(ops, c, x, T, C, a3)

        base = to_numpy(run(None))
        for a3 in (v5.A3, NO_JM) + tuple(variants[1:]):
            got = to_numpy(run(a3))
            bad, keys, n = bitwise_report(base, got)
            self.assertEqual(bad, {}, f'{ops.name} classes={classes} jit={jit} a3={a3}')
            print(f'{ops.name} classes={classes} jit={jit} a3={a3}: {keys} arrays, {n} values bitwise equal')

    def test_census(self):
        ops = dc.NumpyOps()
        ops.a3_census = {}
        cats, nums, ext, CT = self.data
        v5.compute(cats, nums, dc.device_tables(ext, ops), ops, law_lanes=True, classes=dc.device_tables(CT, ops))
        total = {}
        for k, vs in ops.a3_census.items():
            total[k.split('/')[0]] = total.get(k.split('/')[0], 0) + int(sum(int(np.sum(v)) for v in vs))
        print('A3 census (cells over the corpus):', total)
        self.assertGreater(total['ko3_zero'], 0)
        self.assertGreater(total['ko3_certain'], 0)
        self.assertGreater(total['ko3'], 0)
        self.assertGreater(total['ko3_need'], total['ko3'])
        self.assertGreater(total['jm'], 0)
        self.assertGreater(total['two'], 0)
        self.assertLess(total['jm'], 24 * 60)

    def test_numpy(self):
        self.run_ops(dc.NumpyOps(), classes=True)
        self.run_ops(dc.NumpyOps(), classes=False)

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch(self):
        self.run_ops(dc.TorchOps('cpu'), classes=True)
        self.run_ops(dc.TorchOps('cpu'), classes=False)

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_graph_flags(self):
        """Without host syncs (CUDA-graph capture) the overflow flags are raised, never silently dropped."""
        cats, nums, ext, CT = self.data
        ops = dc.TorchOps('cpu')
        T, C = dc.device_tables(ext, ops), dc.device_tables(CT, ops)
        c, x = ops.asarray(cats), ops.asarray(nums)
        base = to_numpy(outputs(ops, c, x, T, C, None))
        ops.a3_flags = []
        got = to_numpy(outputs(ops, c, x, T, C, v5.A3))
        self.assertTrue(ops.a3_flags and not any(bool(f) for f in ops.a3_flags))
        self.assertEqual(bitwise_report(base, got)[0], {})
        ops.a3_flags = []
        outputs(ops, c, x, T, C, TINY)
        self.assertTrue(any(bool(f) for f in ops.a3_flags))

    @unittest.skipIf(jax is None or jax.default_backend() != 'gpu', 'GPU only: XLA:CPU fuses the jitted A3 and A3-off '
                     'programs differently (rounding-level differences; test_jax_jit_cpu_rounding bounds them)')
    def test_jax_jit(self):
        self.run_ops(dc.JaxOps(), classes=True, jit=True)
        self.run_ops(dc.JaxOps(), classes=False, jit=True, variants=(None, TINY))

    @unittest.skipIf(jax is None or jax.default_backend() == 'gpu', 'CPU only (on the GPU test_jax_jit is bitwise)')
    def test_jax_jit_cpu_rounding(self):
        """Under jit on XLA:CPU, A3 (declared, without candidate compaction, TINY: the R2 multi-chunk loop, ROOMY) agrees
        with A3 off to rounding: the fused programs differ, as jit and eager already do with A3 off (the law-lanes
        precedent: fused XLA is not bitwise across programs). Integer and boolean outputs stay bitwise; floats agree within
        1e-6 with NaN in the same places. A near-zero standard deviation can be 0 in one program and ~2e-7 in the other
        (the square root of a variance one rounding step from 0), so the zero/nonzero support is not required."""
        cats, nums, ext, CT = self.data
        ops = dc.JaxOps()
        T, C = dc.device_tables(ext, ops), dc.device_tables(CT, ops)
        c, x = ops.asarray(cats), ops.asarray(nums)

        def run(a3, classes):
            return to_numpy(jax.jit(lambda c_, x_: outputs(ops, c_, x_, T, C if classes else None, a3))(c, x))
        for classes, variants in ((True, (v5.A3, NO_JM, TINY, ROOMY)), (False, (v5.A3, TINY))):
            base = run(None, classes)
            for a3 in variants:
                got = run(a3, classes)
                self.assertEqual(set(got), set(base))
                worst = 0.0
                for key in sorted(base):
                    a, b = np.asarray(base[key]), np.asarray(got[key])
                    with self.subTest(classes=classes, a3=a3, key=key):
                        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
                        if a.dtype.kind != 'f':
                            self.assertTrue(np.array_equal(a, b))
                            continue
                        self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)))
                        # No zero/nonzero support check: a standard deviation is sqrt(E[x^2] - E[x]^2), so a variance
                        # one rounding step from 0 is 0 in one program and ~2e-7 in the other. Do not tighten this.
                        diff = np.abs(np.where(np.isnan(a), 0, a).astype(np.float64) - np.where(np.isnan(b), 0, b))
                        worst = max(worst, float(diff.max(initial=0.0)))
                        self.assertLessEqual(float(diff.max(initial=0.0)), 1e-6)
                print(f'jax classes={classes} jit=True a3={a3}: {len(base)} arrays, largest difference {worst:.3g}')

    @unittest.skipIf(jax is None or jax.default_backend() != 'gpu', 'GPU only (CPU compiles of the jitted mixtures '
                     'exceed 3 h)')
    def test_jax_overflow_counter(self):
        """Under jit, ops.a3_overflow counts the capped calls that fell back to full (nested ones through the branch
        outputs: no tracer escapes); the outputs stay bitwise."""
        cats, nums, ext, CT = self.data
        ops = dc.JaxOps()
        T, C = dc.device_tables(ext, ops), dc.device_tables(CT, ops)
        c, x = ops.asarray(cats), ops.asarray(nums)

        def run(a3, classes):     # one jitted program each (CPU compiles of the mixtures are slow)
            def f(c_, x_):
                ops.a3_overflow = jax.numpy.zeros((), jax.numpy.int32)
                out = outputs(ops, c_, x_, T, C if classes else None, a3)
                return out, ops.a3_overflow
            out, count = jax.jit(f)(c, x)
            ops.a3_overflow = None
            return to_numpy(out), int(count)

        tiny, tiny_count = run(TINY, True)           # nested capped calls (inside candidate compaction) counted
        roomy, roomy_count = run(ROOMY, True)
        full, full_count = run(None, True)           # A3 off: no capped call, the full enumeration
        self.assertEqual((roomy_count, full_count), (0, 0))
        self.assertGreater(tiny_count, 0)
        self.assertEqual(bitwise_report(full, tiny)[0], {})
        self.assertEqual(bitwise_report(full, roomy)[0], {})
        print('A3 overflow counter (jit): tiny', tiny_count, 'roomy', roomy_count)

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_eager(self):
        self.run_ops(dc.JaxOps(), classes=True, variants=(None,))


if __name__ == '__main__':
    unittest.main()
