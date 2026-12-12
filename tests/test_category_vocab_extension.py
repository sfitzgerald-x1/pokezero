"""Category-vocabulary extension rows: appended after the spare block; a plain vocabulary unchanged in every respect.

Every row check compares against an INDEPENDENT legacy oracle (`legacy_row`): rows enumerated from 1 in token order,
aliases resolved by the pre-extension rule, spare rows by the pre-extension hash formula. It is written here without
calling the code under test, so a change that moves a row in both the plain and the extended vocabulary still fails.
"""
import dataclasses
import hashlib
import json
import pickle
import random
import string
import unittest

from pokezero.category_vocab import (
    CategoryVocabulary,
    ExtendedCategoryVocabulary,
    build_category_vocabulary,
    category_identity_payload,
    copy_category_vocabulary,
)
from pokezero import vocab_extension_inspection
from _showdown_root import requires_showdown, showdown_root


def row(vocabulary, value):
    """The row of ``value``: a plain vocabulary's own lookup; an extended vocabulary's through the inspection builder
    (its own string-to-row lookups always refuse)."""
    if vocabulary.extension:
        return vocab_extension_inspection.rows(vocabulary, (value,))[0]
    return vocabulary.encode(value)

TOKENS = ('move:psychic', 'move:surf', 'species:mr. mime', 'species:unown', 'status:par', 'type:water')
ALIASES = {'species:Unown-B': 'species:Unown', 'species:unown-c': 'species:unown-b', 'move:surf': 'move:psybeam',
           'move:psybeam2': 'move:psybeam'}
EXTENSION = ('move:psybeam', 'belief:possible_move:psybeam', 'species:jirachi')


def _normalize(value):
    return str(value or '').strip().lower()


def legacy_row(tokens, aliases, oov_buckets, value):
    """The pre-extension lookup, re-implemented independently."""
    index = {}
    for row, token in enumerate(tokens, start=1):
        index[_normalize(token)] = row
    for alias, base in aliases.items():
        row = index.get(_normalize(base))
        if row is not None:
            index[_normalize(alias)] = row
    key = _normalize(value)
    if not key:
        return 0
    if key in index:
        return index[key]
    digest = hashlib.blake2b(key.encode('utf-8'), digest_size=8).digest()
    return 1 + len(tokens) + int.from_bytes(digest, 'big') % oov_buckets


def _random_strings(n, seed=0):
    rng = random.Random(seed)
    alphabet = string.ascii_lowercase + ':_ -'
    return ['x' + ''.join(rng.choice(alphabet) for _ in range(rng.randint(1, 24))) for _ in range(n)]


def _probe_strings(tokens, aliases, extension=()):
    return [*tokens, *aliases, *(_normalize(a) for a in aliases), *extension, '', '  Move:Surf ', *_random_strings(2000)]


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


class PlainVocabularyTests(unittest.TestCase):
    """A plain vocabulary is exactly the pre-extension class: fields, rows, payloads, serialization."""

    def setUp(self):
        self.v = CategoryVocabulary(tokens=TOKENS, oov_buckets=16, aliases=dict(ALIASES))

    def test_rows_equal_the_legacy_oracle(self):
        for value in _probe_strings(TOKENS, ALIASES):
            self.assertEqual(self.v.encode(value), legacy_row(TOKENS, ALIASES, 16, value), value)

    def test_dataclass_shape_is_unchanged(self):
        self.assertEqual([f.name for f in dataclasses.fields(CategoryVocabulary)], ['tokens', 'oov_buckets', 'aliases'])
        self.assertEqual(dataclasses.asdict(self.v), dict(tokens=TOKENS, oov_buckets=16, aliases=dict(ALIASES)))
        self.assertEqual(set(vars(self.v)), {'tokens', 'oov_buckets', 'aliases', '_index', '_oov_offset', '_observed_oov'})
        self.assertNotIn('extension', repr(self.v))
        self.assertEqual(self.v.extension, ())
        self.assertEqual(self.v.size, 1 + len(TOKENS) + 16)
        self.assertEqual(self.v.base_size, self.v.size)
        self.assertIs(self.v.without_extension(), self.v)

    def test_builder_without_extension_returns_the_plain_class(self):
        v = build_category_vocabulary(TOKENS, aliases=ALIASES)
        self.assertIs(type(v), CategoryVocabulary)
        self.assertEqual(v, self.v)
        self.assertIs(type(build_category_vocabulary(TOKENS, extension=('move:surf',))), CategoryVocabulary)

    def test_pickle_round_trip_keeps_the_class(self):
        self.assertIs(type(pickle.loads(pickle.dumps(self.v))), CategoryVocabulary)


class ExtendedVocabularyTests(unittest.TestCase):
    def setUp(self):
        self.base = CategoryVocabulary(tokens=TOKENS, oov_buckets=16, aliases=dict(ALIASES))
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def test_every_base_alias_and_spare_row_equals_the_legacy_oracle(self):
        extension = set(EXTENSION) | {'move:psybeam2'}   # strings that, by design, get extension rows
        for value in _probe_strings(TOKENS, ALIASES):
            if _normalize(value) not in extension:
                self.assertEqual(row(self.ext, value), legacy_row(TOKENS, ALIASES, 16, value), value)

    def test_extension_rows_follow_the_spare_block_in_order(self):
        offset = 1 + len(TOKENS) + 16
        self.assertIs(type(self.ext), ExtendedCategoryVocabulary)
        for position, token in enumerate(EXTENSION):
            self.assertEqual(row(self.ext, token), offset + position)
        self.assertEqual(self.ext.size, offset + len(EXTENSION))
        self.assertEqual(self.ext.base_size, offset)

    def test_a_base_token_alias_is_never_redirected_into_the_extension(self):
        # 'move:surf' is a base token with an (unresolved) alias onto an extension token: it must keep row 2.
        self.assertEqual(row(self.ext, 'move:surf'), legacy_row(TOKENS, ALIASES, 16, 'move:surf'))
        self.assertEqual(row(self.ext, 'move:surf'), 2)

    def test_an_unresolved_alias_onto_an_extension_token_gets_that_row(self):
        self.assertEqual(row(self.ext, 'move:psybeam2'), row(self.ext, 'move:psybeam'))
        self.assertEqual(self.base.encode('move:psybeam2'), legacy_row(TOKENS, ALIASES, 16, 'move:psybeam2'))

    def test_conflicting_extensions_refuse(self):
        with self.assertRaises(ValueError):   # already a base token
            ExtendedCategoryVocabulary(tokens=TOKENS, aliases=dict(ALIASES), extension=('move:surf',))
        with self.assertRaises(ValueError):   # already resolved through an alias
            ExtendedCategoryVocabulary(tokens=TOKENS, aliases=dict(ALIASES), extension=('species:unown-b',))
        with self.assertRaises(ValueError):   # an alias key, even an unresolved one
            ExtendedCategoryVocabulary(tokens=TOKENS, aliases={'move:x': 'move:nowhere'}, extension=('move:x',))
        with self.assertRaises(ValueError):
            ExtendedCategoryVocabulary(tokens=TOKENS, extension=('Move:Psybeam',))
        with self.assertRaises(ValueError):
            ExtendedCategoryVocabulary(tokens=TOKENS, extension=('move:psybeam', 'move:psybeam'))
        with self.assertRaises(ValueError):
            ExtendedCategoryVocabulary(tokens=TOKENS, extension=())

    def test_without_extension_is_the_plain_vocabulary_with_chains_intact(self):
        plain = self.ext.without_extension()
        self.assertIs(type(plain), CategoryVocabulary)
        self.assertEqual(plain, self.base)
        for value in _probe_strings(TOKENS, ALIASES):
            self.assertEqual(plain.encode(value), legacy_row(TOKENS, ALIASES, 16, value), value)
        self.assertEqual(plain.encode('species:unown-c'), plain.encode('species:unown'))

    def test_copy_keeps_class_and_rows(self):
        for v in (self.base, self.ext):
            c = copy_category_vocabulary(v)
            self.assertIs(type(c), type(v))
            self.assertEqual(c, v)
            for value in _probe_strings(TOKENS, ALIASES, EXTENSION)[:200]:
                self.assertEqual(row(c, value), row(v, value))


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.base = CategoryVocabulary(tokens=TOKENS, oov_buckets=16, aliases=dict(ALIASES))
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def test_payload(self):
        self.assertEqual(category_identity_payload(self.base), dict(tokens=TOKENS, oov_buckets=16, aliases=dict(ALIASES)))
        self.assertEqual(category_identity_payload(self.ext)['extension'], EXTENSION)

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


def _legacy_shaped_vocabulary(tokens, oov_buckets, aliases):
    """An independent stand-in with exactly the pre-extension dataclass shape and qualified name (three fields), so a
    generic serializer that walks dataclass fields gives the pre-extension payload for it."""
    cls = dataclasses.make_dataclass('CategoryVocabulary', [('tokens', tuple), ('oov_buckets', int), ('aliases', dict)],
                                     frozen=True)
    cls.__module__ = 'pokezero.category_vocab'
    cls.__qualname__ = 'CategoryVocabulary'
    return cls(tuple(tokens), oov_buckets, dict(aliases))


class GenericSerializerTests(unittest.TestCase):
    """The search-over-raw projection serializes every dataclass field of a config into an identity digest."""

    def test_projection_config_digest_is_the_pre_extension_digest(self):
        from pokezero.local_showdown import LocalShowdownConfig
        from pokezero.mcts_eval.search_over_raw_actor_projection import _state_payload, digest
        plain = LocalShowdownConfig(category_vocab=CategoryVocabulary(tokens=TOKENS, oov_buckets=16,
                                                                      aliases=dict(ALIASES)))
        legacy = LocalShowdownConfig(category_vocab=_legacy_shaped_vocabulary(TOKENS, 16, ALIASES))
        self.assertEqual(digest(_state_payload(plain)), digest(_state_payload(legacy)))
        extended = LocalShowdownConfig(category_vocab=build_category_vocabulary(TOKENS, aliases=ALIASES,
                                                                                extension=EXTENSION))
        self.assertNotEqual(digest(_state_payload(extended)), digest(_state_payload(legacy)))


@requires_showdown()
class PinnedVocabularyIdentityTests(unittest.TestCase):
    """The pinned checkout's four real vocabularies: rows equal the legacy oracle, identities equal the pre-extension
    formulas, and the champion contract's recorded vocabulary identity is still produced."""

    @classmethod
    def setUpClass(cls):
        root = showdown_root()
        if not (root / 'dist' / 'sim' / 'index.js').exists():
            raise unittest.SkipTest(f'needs a built Showdown checkout (dist/ missing under {root})')
        from pokezero.randbat_vocab import gen3_category_vocabulary
        cached = {(turn, v4): gen3_category_vocabulary(root, include_turn_merged=turn, include_feature_pack_v4=v4)
                  for turn in (False, True) for v4 in (False, True)}
        # Private copies: encoding unknown strings records them as drift on the process-cached vocabularies.
        cls.vocabularies = {k: copy_category_vocabulary(v) for k, v in cached.items()}

    def test_rows_equal_the_legacy_oracle(self):
        for key, v in self.vocabularies.items():
            aliases = dict(v.aliases)
            for value in _probe_strings(v.tokens, aliases)[:len(v.tokens) + len(aliases) * 2 + 500]:
                self.assertEqual(v.encode(value), legacy_row(v.tokens, aliases, v.oov_buckets, value), (key, value))

    def test_identities_unchanged(self):
        import numpy as np
        from gpu_engine.private_team import vocabulary_binding
        from pokezero.live_protocol_actor import _vocab_sha
        from pokezero.v5_phasec import category_binding
        for key, v in self.vocabularies.items():
            self.assertIs(type(v), CategoryVocabulary, key)
            self.assertEqual(category_binding(v), _legacy_category_binding(v), key)
            self.assertEqual(_vocab_sha(v), _legacy_vocab_sha(v), key)
            legacy = np.frombuffer(hashlib.sha256(_legacy_private_team_payload(v)).digest(), dtype='>u4').astype(np.uint32)
            np.testing.assert_array_equal(np.asarray(vocabulary_binding(v)), legacy)

    def test_champion_vocabulary_identity_reproduced(self):
        from pokezero.live_protocol_actor import _vocab_sha
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        matches = [key for key, v in self.vocabularies.items()
                   if _vocab_sha(v) == CHAMPION_CONTRACT['category_vocab_sha256']]
        self.assertEqual(len(matches), 1, 'exactly one pinned vocabulary must reproduce the champion contract identity')
        self.assertEqual(self.vocabularies[matches[0]].size, CHAMPION_CONTRACT['categorical_vocab_size'])

    def test_extended_real_vocabulary_keeps_every_legacy_row(self):
        extension = ('move:psybeam', 'belief:possible_move:psybeam', 'move:hiddenpowerwater')
        for key, v in self.vocabularies.items():
            aliases = dict(v.aliases)
            extended = ExtendedCategoryVocabulary(v.tokens, v.oov_buckets, aliases, extension)
            for value in _probe_strings(v.tokens, aliases)[:len(v.tokens) + len(aliases) * 2 + 500]:
                if _normalize(value) not in extension:
                    self.assertEqual(row(extended, value), legacy_row(v.tokens, aliases, v.oov_buckets, value),
                                     (key, value))
            self.assertEqual(extended.size, v.size + 3)


if __name__ == '__main__':
    unittest.main()
