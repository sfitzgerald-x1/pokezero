"""Category-vocabulary extension rows: appended after the spare block, identities unchanged when empty."""
import hashlib
import json
import random
import string
import unittest

from pokezero.category_vocab import (
    CategoryVocabulary,
    build_category_vocabulary,
    category_identity_payload,
    normalize_category_value,
)
from _showdown_root import requires_showdown, showdown_root

TOKENS = ('move:psychic', 'move:surf', 'species:Mr. Mime', 'species:Unown', 'status:par', 'type:Water')
ALIASES = {'species:Unown-B': 'species:Unown'}
EXTENSION = ('move:psybeam', 'belief:possible_move:psybeam', 'species:Jirachi')


def _random_strings(n, seed=0):
    rng = random.Random(seed)
    alphabet = string.ascii_lowercase + ':_ -'
    return ['x' + ''.join(rng.choice(alphabet) for _ in range(rng.randint(1, 24))) for _ in range(n)]


# The identity formulas exactly as they were before extensions existed.
def _legacy_category_binding(v):
    payload = dict(tokens=v.tokens, oov_buckets=v.oov_buckets, aliases=dict(v.aliases))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _legacy_private_team_payload(v):
    return json.dumps({"tokens": v.tokens, "oov_buckets": v.oov_buckets, "aliases": dict(v.aliases)},
                      sort_keys=True, separators=(",", ":")).encode()


def _legacy_vocab_sha(v):
    return hashlib.sha256(json.dumps(tuple(v.tokens), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
                          ).hexdigest()


class ExtensionLayoutTests(unittest.TestCase):
    def setUp(self):
        self.base = build_category_vocabulary(TOKENS, aliases=ALIASES)
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def test_empty_extension_is_the_old_vocabulary(self):
        plain = CategoryVocabulary(tokens=self.base.tokens, oov_buckets=16, aliases=dict(ALIASES))
        self.assertEqual(self.base, plain)
        self.assertEqual(self.base.extension, ())
        self.assertEqual(self.base.size, 1 + len(TOKENS) + 16)
        self.assertEqual(self.base.base_size, self.base.size)

    def test_every_base_and_spare_row_is_unchanged(self):
        for token in (*TOKENS, *ALIASES):
            self.assertEqual(self.ext.encode(token), self.base.encode(token), token)
        for value in _random_strings(2000):
            self.assertEqual(self.ext.encode(value), self.base.encode(value), value)
        self.assertEqual(self.ext.encode(''), 0)
        self.assertEqual(self.ext.base_size, self.base.size)

    def test_extension_rows_follow_the_spare_block_in_order(self):
        offset = self.base.size
        for position, token in enumerate(EXTENSION):
            self.assertEqual(self.ext.encode(token), offset + position)
            self.assertTrue(self.ext.is_enumerated(token))
            self.assertFalse(self.base.is_enumerated(token))
        self.assertEqual(self.ext.size, self.base.size + len(EXTENSION))
        self.assertEqual(self.ext.observed_oov_tokens, frozenset())

    def test_builder_drops_base_tokens_and_keeps_first_order(self):
        v = build_category_vocabulary(TOKENS, extension=('move:surf', 'Move:Psybeam', 'move:psybeam', 'species:Jirachi'))
        self.assertEqual(v.extension, ('move:psybeam', 'species:jirachi'))

    def test_invalid_extensions_refuse(self):
        with self.assertRaises(ValueError):
            CategoryVocabulary(tokens=('move:surf',), extension=('move:surf',))
        with self.assertRaises(ValueError):
            CategoryVocabulary(tokens=('move:surf',), extension=('Move:Psybeam',))
        with self.assertRaises(ValueError):
            CategoryVocabulary(tokens=('move:surf',), extension=('move:psybeam', 'move:psybeam'))

    def test_without_extension_round_trip(self):
        self.assertEqual(self.ext.without_extension(), self.base)

    def test_alias_onto_an_extension_token(self):
        v = build_category_vocabulary(TOKENS, aliases={'move:psybeam2': 'move:psybeam'}, extension=('move:psybeam',))
        self.assertEqual(v.encode('move:psybeam2'), v.encode('move:psybeam'))


class IdentityTests(unittest.TestCase):
    """Every identity of a vocabulary without an extension is byte-for-byte the pre-extension identity."""

    def setUp(self):
        self.base = build_category_vocabulary(TOKENS, aliases=ALIASES)
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def test_payload(self):
        self.assertEqual(category_identity_payload(self.base),
                         dict(tokens=self.base.tokens, oov_buckets=16, aliases=dict(ALIASES)))
        self.assertEqual(category_identity_payload(self.ext)['extension'], self.ext.extension)

    def test_v5_category_binding(self):
        from pokezero.v5_phasec import category_binding
        self.assertEqual(category_binding(self.base), _legacy_category_binding(self.base))
        self.assertNotEqual(category_binding(self.ext), category_binding(self.base))

    def test_live_actor_vocab_sha(self):
        from pokezero.live_protocol_actor import _vocab_sha
        self.assertEqual(_vocab_sha(self.base), _legacy_vocab_sha(self.base))
        self.assertNotEqual(_vocab_sha(self.ext), _vocab_sha(self.base))

    def test_private_team_vocabulary_binding(self):
        import numpy as np
        from gpu_engine.private_team import vocabulary_binding
        legacy = np.frombuffer(hashlib.sha256(_legacy_private_team_payload(self.base)).digest(), dtype='>u4').astype(np.uint32)
        np.testing.assert_array_equal(np.asarray(vocabulary_binding(self.base)), legacy)
        self.assertFalse(np.array_equal(np.asarray(vocabulary_binding(self.ext)), legacy))


@requires_showdown()
class PinnedVocabularyIdentityTests(unittest.TestCase):
    """On the real vocabularies of the pinned checkout: the identities equal the pre-extension formulas, and the
    champion contract's recorded vocabulary identity is still produced."""

    @classmethod
    def setUpClass(cls):
        root = showdown_root()
        if not (root / 'dist' / 'sim' / 'index.js').exists():
            raise unittest.SkipTest(f'needs a built Showdown checkout (dist/ missing under {root})')
        from pokezero.randbat_vocab import gen3_category_vocabulary
        cls.vocabularies = {(turn, v4): gen3_category_vocabulary(root, include_turn_merged=turn, include_feature_pack_v4=v4)
                            for turn in (False, True) for v4 in (False, True)}

    def test_identities_unchanged(self):
        import numpy as np
        from gpu_engine.private_team import vocabulary_binding
        from pokezero.live_protocol_actor import _vocab_sha
        from pokezero.v5_phasec import category_binding
        for key, v in self.vocabularies.items():
            self.assertEqual(v.extension, (), key)
            self.assertEqual(category_binding(v), _legacy_category_binding(v), key)
            self.assertEqual(_vocab_sha(v), _legacy_vocab_sha(v), key)
            legacy = np.frombuffer(hashlib.sha256(_legacy_private_team_payload(v)).digest(), dtype='>u4').astype(np.uint32)
            np.testing.assert_array_equal(np.asarray(vocabulary_binding(v)), legacy)

    def test_champion_vocabulary_identity_reproduced(self):
        from pokezero.live_protocol_actor import _vocab_sha
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        matches = [key for key, v in self.vocabularies.items()
                   if _vocab_sha(v) == CHAMPION_CONTRACT['category_vocab_sha256']]
        self.assertTrue(matches, 'no pinned vocabulary reproduces the champion contract identity')
        for key in matches:
            self.assertEqual(self.vocabularies[key].size, CHAMPION_CONTRACT['categorical_vocab_size'])

    def test_extended_real_vocabulary_keeps_every_row(self):
        for key, cached in self.vocabularies.items():
            # A private copy: encoding unknown strings records them as drift on the (process-cached) vocabulary, which
            # other tests in the same process check is empty.
            v = CategoryVocabulary(cached.tokens, cached.oov_buckets, dict(cached.aliases))
            extended = CategoryVocabulary(v.tokens, v.oov_buckets, dict(v.aliases),
                                          ('move:psybeam', 'belief:possible_move:psybeam', 'move:hiddenpowerwater'))
            for token in (*v.tokens, *v.aliases):
                self.assertEqual(extended.encode(token), v.encode(token))
            for value in _random_strings(500, seed=1):
                if normalize_category_value(value) not in extended.extension:
                    self.assertEqual(extended.encode(value), v.encode(value))
            self.assertEqual(extended.size, v.size + 3)


if __name__ == '__main__':
    unittest.main()
