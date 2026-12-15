"""The shared A2 record schema: strict codec, record specs and exact view deltas."""
import unittest

import numpy as np

from gpu_engine import a2_schema as S


def _view(tokens=29):
    rng = np.random.default_rng(0)
    return dict(numeric_features=rng.random((tokens, 132), dtype=np.float32),
                categorical_ids=rng.integers(0, 50, (tokens, 41)).astype(np.int32),
                token_type_ids=np.arange(tokens, dtype=np.int32), attention_mask=np.ones(tokens, bool),
                legal_action_mask=np.array([1, 0, 1, 0, 1, 0, 0, 0, 0], bool),
                switch_targets=np.array([1, 2, -1, -1, -1], np.int32))


class CodecTests(unittest.TestCase):
    def test_duplicate_key_and_non_finite_refused(self):
        with self.assertRaises(S.SchemaError) as e:
            S.loads('{"a":1,"a":2}')
        self.assertEqual(e.exception.code, 'DUPLICATE_KEY')
        with self.assertRaises(S.SchemaError) as e:
            S.loads('{"a":NaN}')
        self.assertEqual(e.exception.code, 'NON_FINITE')

    def test_spec_types(self):
        with self.assertRaises(S.SchemaError) as e:
            S.check('int', True)
        self.assertEqual(e.exception.code, 'TYPE')
        with self.assertRaises(S.SchemaError) as e:
            S.check('sha256', 'abc')
        self.assertEqual(e.exception.code, 'DIGEST')
        with self.assertRaises(S.SchemaError) as e:
            S.check({'a': 'int'}, {'a': 1, 'b': 2})
        self.assertEqual(e.exception.code, 'UNKNOWN_FIELD')
        with self.assertRaises(S.SchemaError) as e:
            S.check({'a': 'int'}, {'a': None})
        self.assertEqual(e.exception.code, 'NULL')

    def test_duplicate_coordinate(self):
        seal = dict(schema='pokezero.a2.unit.v2', exec_id='x', route='declared', unit='pair:3', unit_kind='a2_bridge',
                    status='MATCHED_TERMINAL', request_steps=1, mismatch_step=None, mismatch_phase=None, address=None,
                    constructor_seeds=None, comparison_digest=None, harness_error=None, shard=None, shard_sha256=None,
                    rows=4, boundaries=2)
        line = S.dumps(seal)
        with self.assertRaises(S.SchemaError) as e:
            S.read([line, line], 'unit')
        self.assertEqual(e.exception.code, 'DUPLICATE_COORDINATE')


class DeltaTests(unittest.TestCase):
    def test_round_trip_exact(self):
        d = _view()
        w = {k: np.array(v, copy=True) for k, v in d.items()}
        w['numeric_features'][3, 7] = np.float32(0.25)
        w['categorical_ids'][5, 1] = 7
        delta = S.encode_delta(d, w, 29)
        self.assertEqual(delta['numeric_features/idx'].tolist(), [3 * 132 + 7])
        back = S.decode_delta(d, delta, 29, S.view_digest(w, 29))
        for k in S.VIEW_FIELDS:
            self.assertTrue(np.array_equal(back[k], np.asarray(w[k]).astype(S.VIEW_DTYPES[k])))

    def test_digest_refuses_a_changed_delta(self):
        d = _view()
        w = {k: np.array(v, copy=True) for k, v in d.items()}
        w['categorical_ids'][0, 0] += 1
        delta = S.encode_delta(d, w, 29)
        delta['categorical_ids/val'] = delta['categorical_ids/val'] + 1
        with self.assertRaises(S.SchemaError) as e:
            S.decode_delta(d, delta, 29, S.view_digest(w, 29))
        self.assertEqual(e.exception.code, 'VIEW_DIGEST')

    def test_negative_zero_is_a_difference(self):
        d = _view()
        d['numeric_features'][0, 0] = np.float32(0.0)
        w = {k: np.array(v, copy=True) for k, v in d.items()}
        w['numeric_features'][0, 0] = np.float32(-0.0)
        self.assertEqual(S.encode_delta(d, w, 29)['numeric_features/idx'].tolist(), [0])

    def test_p_cut_to_23_tokens(self):
        d, p = _view(29), _view(23)
        delta = S.encode_delta(d, p, 23)
        back = S.decode_delta(d, delta, 23, S.view_digest(p, 23))
        self.assertEqual(back['numeric_features'].shape, (23, 132))


if __name__ == '__main__':
    unittest.main()
