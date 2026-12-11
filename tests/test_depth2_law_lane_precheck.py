"""The pre check's law-lane tolerance (gpu_engine.device_public_teacher_batch.inputs_match, used by the teacher/D3 batch
kernel and by device_depth2_pricer's turn 1; pre-ladder item 18).

Each world's own-view inputs, encoded inside the priced batch's program, must equal the root's expected inputs. In a
two-root (bucket-2) batch the posterior-law lanes (numeric_features belief tokens 23-28, columns 0-63) of some roots came
out 1 float32 ulp apart, and the bitwise check refused the whole root (pre code 3). The fixture cells below are the
measured ones: v2h actor-2699, roots (24,19) and (6,30) of the r5a requests, all 1 ulp, tokens 25 and 27.
Those cells now match under the S-A1b tolerance (|difference| <= 1e-6, same nonzero support); a larger law-lane
difference, a support change, any non-law difference and any other input key still refuse.

The GPU gate (the six refused pairs price COMPLETE paired at bucket 2, plus parity) runs on real tables outside the repo.
"""
import importlib.util
import inspect
import unittest

import numpy as np

from gpu_engine import device_depth2_pricer as depth2, device_public_teacher_batch as teacher

HAS_JAX = importlib.util.find_spec('jax') is not None

# (token, column, expected, own-view) from the GPU diagnosis: every cell 1 float32 ulp apart
FIXTURE_CELLS = (
    (25, 2, 0.11764758825302124, 0.11764759570360184), (25, 5, 0.11764758825302124, 0.11764759570360184),
    (25, 7, 0.11764758825302124, 0.11764759570360184), (25, 9, 0.11764758825302124, 0.11764759570360184),
    (25, 10, 0.17646987736225128, 0.17646989226341248), (25, 11, 0.17646987736225128, 0.17646989226341248),
    (25, 12, 0.17646987736225128, 0.17646989226341248),
    (27, 0, 0.3248205780982971, 0.32482054829597473), (27, 2, 0.3248205780982971, 0.32482054829597473),
    (27, 4, 0.3248205780982971, 0.32482054829597473),
)


def rows(n=4, seed=3):
    """Expected numeric inputs [n, 1, 1, 29, 132]: random features, law lanes with a sparse support."""
    rng = np.random.default_rng(seed)
    x = rng.random((n, 1, 1, 29, 132)).astype(np.float32)
    lanes = rng.random((n, 1, 1, 6, 64)).astype(np.float32) * (rng.random((n, 1, 1, 6, 64)) < 0.3)
    x[..., 23:29, 0:64] = lanes
    return x


def ulp_step(value, steps=1):
    v = np.float32(value)
    return np.int32(v.view(np.int32) + steps).view(np.float32)


class LawLanePrecheckTests(unittest.TestCase):
    backends = [('numpy', np)]
    if HAS_JAX:
        import jax.numpy as jnp
        backends.append(('jax', jnp))

    def match(self, key, value, expected):
        out = []
        for name, xp in self.backends:
            got = np.asarray(depth2.inputs_match(key, xp.asarray(value), xp.asarray(expected), xp))
            out.append(got)
        for got in out[1:]:
            np.testing.assert_array_equal(got, out[0])
        return out[0]

    def test_the_measured_one_ulp_law_cells_match(self):
        expected = rows()
        value = expected.copy()
        for token, column, want, own in FIXTURE_CELLS:
            expected[1, ..., token, column] = np.float32(want)
            value[1, ..., token, column] = np.float32(own)
        self.assertEqual(self.match('numeric_features', value, expected).tolist(), [True] * 4)
        # the same cells refused under the bitwise rule (the refusal this fixes)
        self.assertFalse(bool(np.all(value[1] == expected[1])))

    def test_a_larger_law_lane_difference_refuses(self):
        # a planted 1e-4 law-lane difference on a supported lane (both sides nonzero)
        expected = rows();expected[2, ..., 25, 3] = np.float32(0.25);value = expected.copy()
        value[2, ..., 25, 3] = np.float32(0.25) + np.float32(1e-4)
        self.assertEqual(self.match('numeric_features', value, expected).tolist(), [True, True, False, True])
        # just over the tolerance refuses; just under it matches
        expected = rows();expected[0, ..., 24, 10] = np.float32(0.5);value = expected.copy()
        value[0, ..., 24, 10] = np.float32(0.5) + np.float32(2e-6)
        self.assertFalse(self.match('numeric_features', value, expected)[0])
        value[0, ..., 24, 10] = np.float32(0.5) + np.float32(5e-7)
        self.assertTrue(self.match('numeric_features', value, expected)[0])

    def test_a_support_change_refuses_even_within_the_tolerance(self):
        expected = rows();value = expected.copy()
        expected[3, ..., 26, 7] = 0;value[3, ..., 26, 7] = np.float32(5e-7)
        self.assertEqual(self.match('numeric_features', value, expected).tolist(), [True, True, True, False])

    def test_any_non_law_difference_refuses(self):
        cells = ((25, 64), (28, 131), (23, 100), (7, 120), (0, 5), (22, 0))   # K1 lanes, HELD, other tokens
        for token, column in cells:
            expected = rows();value = expected.copy()
            value[1, ..., token, column] = ulp_step(expected[1, 0, 0, token, column])
            self.assertEqual(self.match('numeric_features', value, expected).tolist(), [True, False, True, True], (token, column))

    def test_other_input_keys_stay_bitwise(self):
        rng = np.random.default_rng(5)
        cats = rng.integers(0, 50, (4, 1, 1, 29, 41)).astype(np.int32)
        other = cats.copy();other[2, ..., 25, 3] += 1
        self.assertEqual(self.match('categorical_ids', other, cats).tolist(), [True, True, False, True])
        mask = np.ones((4, 1, 1, 29), np.float32);changed = mask.copy();changed[0, ..., 25] = ulp_step(1.0)
        self.assertEqual(self.match('attention_mask', changed, mask).tolist(), [False, True, True, True])

    def test_nan_never_matches(self):
        expected = rows();value = expected.copy();value[0, ..., 25, 1] = np.nan
        self.assertFalse(self.match('numeric_features', value, expected)[0])

    def test_the_oracle_pre_code_applies_the_same_tolerance(self):
        # depth2_oracle.pre_code reproduces the kernel's pre code (d3_depth2_gate compares the two exactly); the oracle
        # encodes in fixed chunks, another program shape, so its law lanes can be 1 ulp off in the same way.
        from types import SimpleNamespace
        from gpu_engine import depth2_oracle as oracle
        self.assertIs(oracle.inputs_match, teacher.inputs_match)
        base = rows(1)[0]
        cats = np.random.default_rng(7).integers(0, 50, (1, 1, 29, 41)).astype(np.int32)
        request = SimpleNamespace(root_inputs=dict(numeric_features=base, categorical_ids=cats), root_legal=(1, 0, 1))

        def code(numeric, categorical=cats):
            root = dict(own_error=0, own_legal=(True, False, True), own_inputs=dict(numeric_features=numeric, categorical_ids=categorical),
                        peer_error=0, peer_requested=False, peer_usable=True)
            return oracle.pre_code(request, root)
        self.assertEqual(code(base.copy()), 0)
        value = base.copy()
        for token, column, want, own in FIXTURE_CELLS:   # the measured 1-ulp law cells, on both sides
            base_cell = np.float32(want);value[..., token, column] = np.float32(own)
            request.root_inputs['numeric_features'][..., token, column] = base_cell
        self.assertFalse(np.array_equal(value, request.root_inputs['numeric_features']))
        self.assertEqual(code(value), 0)
        far = value.copy();far[..., 25, 2] += np.float32(1e-4)
        self.assertEqual(code(far), 3)
        outside = request.root_inputs['numeric_features'].copy();outside[..., 7, 120] = ulp_step(outside[0, 0, 7, 120])
        self.assertEqual(code(outside), 3)
        support = request.root_inputs['numeric_features'].copy();support[..., 26, 7] = 0 if support[0, 0, 26, 7] else np.float32(5e-7)
        self.assertEqual(code(support), 3)
        nan = request.root_inputs['numeric_features'].copy();nan[..., 25, 1] = np.nan
        self.assertEqual(code(nan), 3)
        other = cats.copy();other[..., 25, 3] += 1
        self.assertEqual(code(request.root_inputs['numeric_features'].copy(), other), 4)
        self.assertEqual(code(request.root_inputs['numeric_features'][..., :64]), 3)   # a shape change never matches

    def test_both_pre_checks_use_the_tolerant_check(self):
        # device_depth2_pricer's turn 1 and the teacher/D3 batch kernel share one helper
        self.assertIs(depth2.inputs_match, teacher.inputs_match)
        for builder in (depth2.make_turn1_stage, teacher.make_kernel):
            source = inspect.getsource(builder)
            self.assertIn('inputs_match(key,value,expected,j)', source, builder.__name__)
            self.assertNotIn('same=j.all(value==expected', source, builder.__name__)
        self.assertEqual((teacher.LAW_TOKENS, teacher.LAW_COLUMNS, teacher.LAW_TOLERANCE), ((23, 29), (0, 64), 1e-6))
        self.assertEqual((depth2.LAW_TOKENS, depth2.LAW_COLUMNS, depth2.LAW_TOLERANCE), ((23, 29), (0, 64), 1e-6))


if __name__ == '__main__':
    unittest.main()
