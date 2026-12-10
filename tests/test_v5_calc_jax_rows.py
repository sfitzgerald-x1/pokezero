"""The JAX calculator never runs a single-row program (v5_calc_model.JAX_MIN_ROWS).

XLA's GPU program for one row can drop defender classes 1 and 2 from the opponent's wish_hp_after mixture (2026-12-06:
XLA:GPU's multi_output_fusion pass, in some single-row programs only); numpy, Torch, JAX eager, a CPU jit and the GPU's
batched programs are right. features_of computes fewer than JAX_MIN_ROWS rows in a padded batch between optimization
barriers; batches of at least JAX_MIN_ROWS rows (every training program) trace exactly as before.

CPU: the program structure (jaxprs: tracing only, no compile) and the padded rows bitwise the unpadded ones (JAX eager).
GPU only: the jitted calculator at B=1 (padded), B=2 and B=8 against numpy, on synthetic rows with the opponent's Wish
pending and K1-subset posteriors over several defender classes, including classes 1 and 2 (every other row has the
opponent's Wish pending and opponent slots whose variants reach those classes, all variants equally likely).

Smoke test: its synthetic K1-subset tables do not reproduce the GPU single-row Wish defect, even with the trigger seeded
(the unpadded single-row program was right on every trigger row on the GPU). The defect forms only in specific programs
with a run's real calculator tables, so the sensitive check is a private pre-serving gate on those tables, not this test.
"""
import importlib.util
import unittest

import numpy as np

from _showdown_root import requires_showdown

HAS_JAX = importlib.util.find_spec('jax') is not None


def _gpu_jax():
    try:
        import jax
        return jax.default_backend() == 'gpu'
    except Exception:
        return False


def _leaves(tree, prefix=''):
    if isinstance(tree, dict):
        out = {}
        for k in sorted(tree):
            out.update(_leaves(tree[k], f'{prefix}/{k}'))
        return out
    return {prefix: np.asarray(tree)}


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view({2: np.uint16, 4: np.uint32, 8: np.uint64}[a.itemsize]) if a.dtype.kind == 'f' else a


def _class_species(text):
    """K1-subset species in the corpus vocabulary whose variants reach defender classes 1 or 2 (the classes the GPU
    single-row program dropped)."""
    from test_v5_calc_classes import K1
    rows = {t for t in text if t}
    out = []
    for name in sorted(K1['species']):
        sp = K1['species'][name]
        n = len(sp['variant_ids'])
        if 'species:' + name in rows and {int(c) for c in sp['var_def_class'][:n]} & {1, 2}:
            out.append(name)
    return out


def with_wish_cases(cats, nums, tables, text):
    """Every other row: the opponent's Wish pending, and each present opponent slot a species whose variants reach
    defender classes 1 or 2, with every variant equally likely (mass on several defender classes)."""
    from pokezero import damage_calc as dc, v5_calc as v5
    from test_v5_calc_classes import _assign
    F, L = v5.field_columns(), dc.LAYOUT
    names = _class_species(text)
    rows = {t: r for r, t in enumerate(text) if t}
    rng = np.random.default_rng(23)
    cats, nums = cats.copy(), nums.copy()
    for b in range(0, len(cats), 2):
        nums[b, 0, F['OPP_WISH_PENDING']] = 1.0
        for j in range(6):
            if nums[b, 7 + j, L['PRESENT']] > 0.5:
                _assign(cats, nums, rows, b, j, names[int(rng.integers(len(names)))], rng, lanes='uniform')
    return cats, nums, tables, text


def trigger_rows(cats, nums, text):
    """Rows with the opponent's Wish pending and a present opponent slot whose posterior lanes put mass on a variant of
    defender class 1 or 2 (the trigger of the GPU single-row defect)."""
    from pokezero import damage_calc as dc, v5_calc as v5
    from test_v5_calc_classes import K1
    F, L = v5.field_columns(), dc.LAYOUT
    species = {r: t[len('species:'):] for r, t in enumerate(text) if t and t.startswith('species:')}
    out = []
    for b in range(len(cats)):
        if nums[b, 0, F['OPP_WISH_PENDING']] < 0.5:
            continue
        for j in range(6):
            name = species.get(int(cats[b, 7 + j, 0]))
            if nums[b, 7 + j, L['PRESENT']] < 0.5 or name not in K1['species']:
                continue
            sp = K1['species'][name]
            n = len(sp['variant_ids'])
            lanes = nums[b, 23 + j, :n]
            if any(lanes[v] > 0.01 and int(sp['var_def_class'][v]) in (1, 2) for v in range(n)):
                out.append(b)
                break
    return out


@requires_showdown()
@unittest.skipUnless(HAS_JAX, 'requires jax')
class SingleRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as jnp
        from test_v5_calc_a3 import corpus
        from test_v5_calc_store import merged_tables
        seen = {}

        def edit(c, x, t, text):
            seen['text'] = text
            return with_wish_cases(c, x, t, text)
        cats, nums, ext, CT = corpus(24, 97, edit=edit)
        cls.trigger = trigger_rows(cats, nums, seen['text'])
        cls.cats, cls.nums = cats.astype(np.int32), nums.astype(np.float32)
        cls.numpy_tables = merged_tables(ext, CT)
        cls.tables = {k: jnp.asarray(np.ascontiguousarray(v)) for k, v in cls.numpy_tables.items()}

    def features(self, **kw):
        from pokezero import damage_calc as dc, v5_calc_model as cm
        return lambda c, x: cm.features_of(c, x, self.tables, dc.JaxOps(), **kw)

    def test_the_corpus_carries_the_trigger(self):
        # the GPU check below is only sensitive with rows the defect hits: the opponent's Wish pending and posterior
        # mass on defender class 1 or 2
        self.assertGreaterEqual(len(self.trigger), 6, self.trigger)

    def test_a_single_row_is_computed_in_a_padded_batch(self):
        import jax
        from pokezero import v5_calc_model as cm
        self.assertGreaterEqual(cm.JAX_MIN_ROWS, 2)
        c, x = self.cats[:1], self.nums[:1]
        closed = jax.make_jaxpr(self.features())(c, x)
        barriers = [e for e in closed.jaxpr.eqns if e.primitive.name == 'optimization_barrier']
        self.assertEqual(len(barriers), 2)      # the padded inputs, then the padded outputs
        self.assertEqual({v.aval.shape[0] for e in barriers for v in e.invars}, {cm.JAX_MIN_ROWS})
        shapes = jax.eval_shape(self.features(), c, x)
        self.assertEqual({v.shape[0] for v in jax.tree.leaves(shapes)}, {1})
        # the diagnostic switch: min_rows=1 is the unpadded single-row program
        plain = jax.make_jaxpr(self.features(min_rows=1))(c, x)
        self.assertFalse([e for e in plain.jaxpr.eqns if e.primitive.name == 'optimization_barrier'])

    def test_batches_of_at_least_the_floor_trace_unchanged(self):
        import jax
        from pokezero import v5_calc_model as cm
        for rows in (cm.JAX_MIN_ROWS, cm.JAX_MIN_ROWS + 1):
            c, x = self.cats[:rows], self.nums[:rows]
            self.assertEqual(str(jax.make_jaxpr(self.features())(c, x)),
                             str(jax.make_jaxpr(self.features(min_rows=1))(c, x)), rows)

    def test_padded_rows_are_the_unpadded_rows(self):
        # JAX eager (no compile): three rows padded to eight are bitwise the three rows computed alone
        c, x = self.cats[:3], self.nums[:3]
        padded = _leaves(self.features(min_rows=8)(c, x))
        alone = _leaves(self.features(min_rows=1)(c, x))
        self.assertEqual(sorted(padded), sorted(alone))
        bad = [k for k in padded if padded[k].shape != alone[k].shape or not np.array_equal(_bits(padded[k]),
                                                                                             _bits(alone[k]))]
        self.assertEqual(bad, [])

    @unittest.skipUnless(_gpu_jax(), 'GPU only (the defect is in the GPU-compiled single-row program; CPU compiles of '
                         'the jitted calculator exceed 3 h)')
    def test_gpu_single_rows_match_numpy(self):
        import jax
        from pokezero import damage_calc as dc, v5_calc as v5, v5_calc_model as cm
        F = v5.field_columns()
        wish = self.nums[:, 0, F['OPP_WISH_PENDING']] > 0.5
        self.assertTrue(wish.any())
        want = cm.features_of(self.cats, self.nums, self.numpy_tables, dc.NumpyOps())['mon'].astype(np.float32)
        col = list(v5.GROUPS['mon']).index('wish_hp_after')
        n = len(self.cats)

        def run(rows, **kw):
            fn = jax.jit(self.features(**kw))
            got = np.zeros_like(want)
            for s in range(0, n, rows):
                idx = np.arange(s, s + rows) % n
                mon = np.asarray(fn(self.cats[idx], self.nums[idx])['mon']).astype(np.float32)
                got[s:s + min(rows, n - s)] = mon[:min(rows, n - s)]
            return got

        def bad_rows(got):
            # one float16 step of the value (the features are float16; GPU and numpy raw values differ in last bits)
            step = np.maximum(np.spacing(np.abs(want).astype(np.float16)).astype(np.float32), 1e-3)
            return np.flatnonzero((np.abs(got - want) > step).any(axis=(1, 2)))

        for rows in (1, 2, 8):
            got = run(rows)
            self.assertEqual(bad_rows(got).tolist(), [], rows)
        # diagnostic only (not asserted: the compiler may fix it): rows the unpadded single-row program gets wrong
        unpadded = run(1, min_rows=1)
        wrong = np.flatnonzero((np.abs(unpadded[..., col] - want[..., col]) > 1e-3).any(-1))
        print('unpadded single-row program: opponent-Wish rows', int(wish.sum()), 'of', n, '; trigger rows',
              self.trigger, '; rows with a wrong wish_hp_after', wrong.tolist())
