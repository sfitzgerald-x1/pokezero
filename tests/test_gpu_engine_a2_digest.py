"""The shared canonical digest (gpu_engine/a2_digest.py): stdlib and numpy only, so these run without JAX."""
import dataclasses
import hashlib
import json
import unittest
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from gpu_engine import a2_digest as D


class _Vocab(NamedTuple):
    tokens: tuple
    oov_buckets: int
    aliases: dict


def _vocab(tokens=('pikachu', 'raichu', 'thunderbolt', 'surf'), aliases=None):
    return dict(tokens=list(tokens), oov_buckets=16,
                aliases=dict({'pikachucosplay': 'pikachu'} if aliases is None else aliases))


@dataclasses.dataclass(frozen=True)
class _Tables:
    prior: object
    rows: object


class CanonicalDigestTests(unittest.TestCase):
    def sample(self):
        return dict(vocabulary=_vocab(), catalog=dict(species=np.arange(12, dtype=np.int32).reshape(3, 4),
                                                       weights=np.linspace(0, 1, 5, dtype=np.float32)),
                    lineage='sets-24c80eef', pressure_species=('dusclops', 'gengar'), tail=None,
                    prior={'gengar': (Fraction(1, 3), Fraction(2, 3))})

    def test_identical_inputs_equal_digests(self):
        a, b = self.sample(), self.sample()
        self.assertIsNot(a['catalog']['species'], b['catalog']['species'])
        self.assertEqual(D.digest('w', a), D.digest('w', b))
        self.assertEqual(D.record(a), D.record(b))
        # dict insertion order never enters
        self.assertEqual(D.digest('w', dict(reversed(list(a.items())))), D.digest('w', a))

    def test_swapping_two_vocabulary_rows_changes_digest(self):
        v = _vocab()
        swapped = dict(v, tokens=[v['tokens'][1], v['tokens'][0], *v['tokens'][2:]])
        self.assertNotEqual(D.digest('vocabulary_rows', v), D.digest('vocabulary_rows', swapped))
        rows = np.arange(8, dtype=np.int16).reshape(4, 2)
        self.assertNotEqual(D.digest('rows', rows), D.digest('rows', rows[[1, 0, 2, 3]]))

    def test_alias_change_changes_digest(self):
        base = _vocab()
        self.assertNotEqual(D.digest('v', base), D.digest('v', _vocab(aliases={'pikachucosplay': 'raichu'})))
        self.assertNotEqual(D.digest('v', base), D.digest('v', _vocab(aliases={})))
        self.assertNotEqual(D.digest('v', base),
                            D.digest('v', _vocab(aliases={'pikachucosplay': 'pikachu', 'raichualola': 'raichu'})))

    def test_dtype_changes_digest(self):
        a = np.arange(6, dtype=np.int32)
        for other in (np.int64, np.uint32, np.float32, np.int16):
            self.assertNotEqual(D.digest('x', a), D.digest('x', a.astype(other)), other)
        self.assertNotEqual(D.digest('x', np.zeros(3, np.bool_)), D.digest('x', np.zeros(3, np.uint8)))
        self.assertNotEqual(D.digest('x', a), D.digest('x', a.reshape(2, 3)))       # shape enters too
        self.assertNotEqual(D.digest('x', 1), D.digest('x', np.int64(1)))           # a python int is not an int64
        self.assertNotEqual(D.digest('x', 1), D.digest('x', 1.0))
        self.assertNotEqual(D.digest('x', 1), D.digest('x', True))

    def test_byte_order_fixed_and_layout_free(self):
        a = np.arange(6, dtype='<i4').reshape(2, 3)
        self.assertEqual(D.digest('x', a), D.digest('x', a.astype('>i4')))
        self.assertEqual(D.digest('x', a.T), D.digest('x', np.ascontiguousarray(a.T)))
        self.assertEqual(D.schema('x', a.astype('>i4'))['leaves'][0]['dtype'], '<i4')

    def test_floats_by_exact_bytes(self):
        self.assertNotEqual(D.digest('f', 0.0), D.digest('f', -0.0))
        self.assertNotEqual(D.digest('f', np.float32(0.0)), D.digest('f', np.float32(-0.0)))
        self.assertNotEqual(D.digest('f', 0.1), D.digest('f', float(np.float32(0.1))))
        self.assertEqual(D.digest('f', float('nan')), D.digest('f', float('nan')))

    def test_null_leaves_recorded_not_omitted(self):
        with_null = dict(a=1, tail=None)
        self.assertNotEqual(D.digest('w', with_null), D.digest('w', dict(a=1)))
        self.assertNotEqual(D.digest('w', with_null), D.digest('w', dict(a=1, tail=0)))
        self.assertNotEqual(D.digest('w', with_null), D.digest('w', dict(a=1, tail='')))
        self.assertNotEqual(D.digest('w', with_null), D.digest('w', dict(a=1, tail=[])))
        leaves = {e['path']: e for e in D.schema('w', with_null)['leaves']}
        self.assertEqual(leaves['w/tail']['kind'], 'null')
        self.assertIsInstance(D.digest('w', None), str)

    def test_name_and_structure_enter(self):
        self.assertNotEqual(D.digest('a', 1), D.digest('b', 1))
        self.assertNotEqual(D.digest('x', ['ab']), D.digest('x', ['a', 'b']))
        self.assertNotEqual(D.digest('x', {'a': [1]}), D.digest('x', [{'a': 1}]))
        self.assertNotEqual(D.digest('x', 'ab'), D.digest('x', b'ab'))
        self.assertEqual(D.digest('x', [1, 2]), D.digest('x', (1, 2)))          # list and tuple: one sequence
        self.assertEqual(D.digest('x', {'b', 'a'}), D.digest('x', frozenset(('a', 'b'))))
        self.assertNotEqual(D.digest('x', {'a', 'b'}), D.digest('x', ['a', 'b']))
        self.assertNotEqual(D.digest('x', {1: 'a'}), D.digest('x', {'1': 'a'}))
        self.assertNotEqual(D.digest('x', Fraction(1, 2)), D.digest('x', 0.5))
        self.assertNotEqual(D.digest('x', Fraction(1, 3)), D.digest('x', Fraction(2, 3)))

    def test_records_and_dataclasses_hash_by_fields(self):
        v = _Vocab(('a', 'b'), 16, {'c': 'a'})
        self.assertEqual(D.digest('v', v), D.digest('v', _Vocab(('a', 'b'), 16, {'c': 'a'})))
        self.assertNotEqual(D.digest('v', v), D.digest('v', ('a', 'b', 16, {'c': 'a'})))
        t = _Tables(prior=None, rows=np.ones(2, np.float32))
        self.assertEqual(D.digest('t', t), D.digest('t', _Tables(None, np.ones(2, np.float32))))
        self.assertNotEqual(D.digest('t', t), D.digest('t', _Tables(0, np.ones(2, np.float32))))
        self.assertEqual({e['path'] for e in D.schema('t', t)['leaves']}, {'t/prior', 't/rows'})

    def test_unsupported_values_refused_with_path(self):
        with self.assertRaisesRegex(TypeError, r'w/f'):
            D.digest('w', dict(f=lambda: 0))
        with self.assertRaisesRegex(TypeError, r'w/o'):
            D.digest('w', dict(o=np.array([object()], dtype=object)))
        with self.assertRaises(TypeError):
            D.digest('w', {1.5: 3})
        with self.assertRaises(TypeError):
            D.digest('w', {('a', 1.5): 3})
        with self.assertRaises(ValueError):
            D.digest('a/b', 1)

    def test_tuple_keys(self):
        a = {('move', 'surf'): 1, ('ability', 'levitate'): 2}
        self.assertEqual(D.digest('k', a), D.digest('k', dict(reversed(list(a.items())))))
        self.assertNotEqual(D.digest('k', a), D.digest('k', {('move', 'surf'): 2, ('ability', 'levitate'): 1}))

    def test_schema_lists_every_named_leaf(self):
        s = D.schema('w', self.sample())
        paths = {e['path']: e for e in s['leaves']}
        self.assertEqual(paths['w/catalog/species'], dict(path='w/catalog/species', kind='array', dtype='<i4',
                                                         shape=[3, 4], count=None))
        self.assertEqual(paths['w/vocabulary/tokens/[]']['kind'], 'str')
        self.assertEqual(paths['w/vocabulary/tokens/[]#'], dict(path='w/vocabulary/tokens/[]#', kind='sequence',
                                                               dtype=None, shape=None, count=4))
        self.assertEqual(paths['w/tail']['kind'], 'null')
        self.assertEqual(paths['w/prior/gengar/[]']['kind'], 'fraction')
        json.dumps(s)                                             # the schema is plain JSON

    def test_record_fixed_shape(self):
        r = D.record(dict(b=None, a=np.zeros(2, np.int8)))
        self.assertEqual(set(r), {'format', 'digests', 'schema', 'schema_sha256'})
        self.assertEqual(list(r['digests']), ['a', 'b'])
        self.assertEqual(r['digests']['b'], D.digest('b', None))
        self.assertNotEqual(r['schema_sha256'], D.record(dict(b=0, a=np.zeros(2, np.int8)))['schema_sha256'])

    def test_golden_bytes(self):
        # The format is frozen: this stream and its digest change only with FORMAT.
        a = np.array([1, 2], dtype='<i2')
        got = D.canonical_bytes('n', dict(k=a, z=None))
        n = lambda v: v.to_bytes(8, 'big')
        want = (b'F' + n(len(D.FORMAT)) + D.FORMAT.encode() + b'S' + n(1) + b'n'
                + b'M' + n(2)
                + b'S' + n(1) + b'k' + b'A' + n(3) + b'<i2' + n(1) + n(2) + n(4) + a.tobytes()
                + b'S' + n(1) + b'z' + b'N')
        self.assertEqual(got, want)
        self.assertEqual(D.digest('n', dict(k=a, z=None)), hashlib.sha256(want).hexdigest())

    def test_json_digest(self):
        self.assertEqual(D.json_digest({'b': 1, 'a': [1, 2]}), hashlib.sha256(b'{"a":[1,2],"b":1}').hexdigest())
        with self.assertRaises(ValueError):
            D.json_digest(float('nan'))


class _Sealed:
    __slots__ = ('_rules',)

    def __init__(self, rules):
        self._rules = rules


class _Plain:
    def __init__(self, a, b):
        self.a, self.b = a, b


class LowerTests(unittest.TestCase):
    def test_objects_lower_by_type_and_attributes(self):
        import enum

        class Color(enum.Enum):
            RED = 1
        lowered = D.lower(dict(s=_Sealed(('x', 1)), p=_Plain(np.ones(2, np.int8), None), c=Color.RED, f=len,
                               t=_Tables(prior=frozenset({'a', 'b'}), rows=[_Plain(1, 2)])))
        self.assertEqual(lowered['s'], {'__type__': '_Sealed', '_rules': ['x', 1]})
        self.assertEqual(lowered['p']['__type__'], '_Plain')
        self.assertIsNone(lowered['p']['b'])
        self.assertEqual(lowered['c'], {'__type__': 'Color', 'name': 'RED', 'value': 1})
        self.assertEqual(lowered['f'], {'__callable__': 'builtins.len'})
        self.assertEqual(lowered['t']['prior'], frozenset({'a', 'b'}))
        D.digest('x', lowered)
        self.assertEqual(D.digest('x', D.lower(_Plain(1, [2]))), D.digest('x', D.lower(_Plain(1, [2]))))
        self.assertNotEqual(D.digest('x', D.lower(_Plain(1, [2]))), D.digest('x', D.lower(_Plain(1, [3]))))
        self.assertNotEqual(D.digest('x', D.lower(_Plain(1, 2))), D.digest('x', D.lower(_Sealed(1))))

    def test_sealed_tuple_subclass(self):
        class Sealed(tuple):
            __slots__ = ()

            def __iter__(self):
                raise TypeError('Sealed.__iter__ is not supported')

            def __len__(self):
                raise TypeError('Sealed.__len__ is not supported')
        a, b = D.lower(Sealed(('rev', 1))), D.lower(Sealed(('rev', 2)))
        self.assertEqual(a, {'__type__': 'Sealed', 'items': ['rev', 1]})
        self.assertNotEqual(D.digest('s', a), D.digest('s', b))

    def test_shared_and_cyclic_references(self):
        shared = [1, 2]
        a = _Plain(shared, shared)
        self.assertEqual(D.lower(a)['a'], D.lower(a)['b'])
        loop = _Plain(1, None)
        loop.b = loop
        self.assertEqual(D.lower(loop)['b'], {'__cycle__': 0})
        D.digest('loop', D.lower(loop))

    def test_object_and_structured_arrays(self):
        a = D.lower(np.array([1, 'a', None], dtype=object))
        self.assertEqual(a['items'], [1, 'a', None])
        self.assertNotEqual(D.digest('o', a), D.digest('o', D.lower(np.array([1, 'b', None], dtype=object))))
        s = np.zeros(2, dtype=[('x', '<i4'), ('y', '<f4')])
        D.digest('s', D.lower(s))

    def test_sets_of_records(self):
        a = D.lower({_Vocab(('a',), 1, ()), _Vocab(('b',), 1, ())})
        b = D.lower({_Vocab(('b',), 1, ()), _Vocab(('a',), 1, ())})
        self.assertEqual(D.digest('s', a), D.digest('s', b))


class VocabularyIdentityTests(unittest.TestCase):
    """The vocabulary identities equal the set-source lineage's own definitions."""

    def test_matches_lineage_definitions(self):
        from pokezero.category_vocab import CategoryVocabulary
        from pokezero.set_source import vocabulary_identities
        vocabulary = CategoryVocabulary(('pikachu', 'raichu', 'surf'), 16, {'pikachucosplay': 'pikachu'})
        tokens_sha, binding, _ = vocabulary_identities(vocabulary)
        self.assertEqual(D.vocabulary_sha256(vocabulary), tokens_sha)
        self.assertEqual(D.vocabulary_binding(vocabulary), binding)
        from pokezero.live_protocol_actor import _vocab_sha
        from pokezero.v5_phasec import category_binding
        self.assertEqual(D.vocabulary_sha256(vocabulary), _vocab_sha(vocabulary))
        self.assertEqual(D.vocabulary_binding(vocabulary), category_binding(vocabulary))

    def test_rows_and_aliases_separate(self):
        a = _Vocab(('pikachu', 'raichu'), 16, {'pikachucosplay': 'pikachu'})
        swapped = _Vocab(('raichu', 'pikachu'), 16, {'pikachucosplay': 'pikachu'})
        realiased = _Vocab(('pikachu', 'raichu'), 16, {'pikachucosplay': 'raichu'})
        self.assertNotEqual(D.vocabulary_sha256(a), D.vocabulary_sha256(swapped))
        self.assertEqual(D.vocabulary_sha256(a), D.vocabulary_sha256(realiased))   # rows only
        self.assertNotEqual(D.vocabulary_aliases_sha256(a), D.vocabulary_aliases_sha256(realiased))
        self.assertNotEqual(D.vocabulary_binding(a), D.vocabulary_binding(realiased))
        self.assertEqual(D.vocabulary_aliases_sha256(a), D.vocabulary_aliases_sha256(swapped))


class RunnerDigestTests(unittest.TestCase):
    def test_leaves_digest_unchanged(self):
        a = np.arange(6, dtype=np.int32).reshape(2, 3)
        want = hashlib.sha256()
        want.update(b"/x|<i4|(2, 3)|"); want.update(a.tobytes())
        self.assertEqual(D.leaves_digest({'x': a}), want.hexdigest())


if __name__ == '__main__':
    unittest.main()
