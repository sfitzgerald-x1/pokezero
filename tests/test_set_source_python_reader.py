"""The Python reader (LocalShowdownEnv, and so live_protocol_actor.PythonBackend) on a DECLARED set source.

A DeclaredSourceConfig carries exactly what ``set_source.load`` returned; the env reads that source only after checking
it, by content, against the lineage record retrieved by name. Every other config loads the cached default source of its
checkout, as before. The tests on real checkouts need the default pin's checkout (POKEZERO_SHOWDOWN_ROOT, the mechanics)
and the sets-24c80eef checkout (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF); without them they skip and say why.
"""
from __future__ import annotations

from collections import UserString
import dataclasses
from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest import mock

from pokezero import set_source
from pokezero.local_showdown import DeclaredSourceConfig, LocalShowdownConfig, LocalShowdownEnv, _belief_source_of
from pokezero.set_source import SetSourceError

DEC = 'sets-24c80eef'
DEC_HASH = 'c77b19b6990ed2e5'   # the December source's hash, spelled out here (not read from the registry)
# A stand-in registered mechanics revision (the real registry is empty until the engine constant lands): 40 hex
# characters, spelled out here, never the champion's.
REV = '0123456789abcdef0123456789abcdef01234567'
ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
DEC_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
NEEDS_BOTH = ('needs built checkouts of the default pin (POKEZERO_SHOWDOWN_ROOT, the mechanics) and of sets-24c80eef '
              '(POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
LINEAGE_REFUSAL = r"set source: (no declarable lineage|'pinned' is never declared)"


def _registered(*revisions):
    from pokezero import mechanics_revision
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


def _reader_fields(contract, vocabulary):
    """The fields a Python reader's config has for ``contract`` (as v5_python_backend builds them)."""
    from pokezero.observation import ObservationFeatureMasks
    from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
    masks = contract.encoder_masks()
    masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
    return dict(showdown_root=ROOT, observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                feature_masks=ObservationFeatureMasks(**masks), category_vocab=vocabulary, set_belief_source=True)


def _backend(contract, config):
    from pokezero.live_protocol_actor import PythonBackend
    return PythonBackend(contract, config=config, battle_id='declared-reader', owner='p1', stream_id=1)


class _Subclass(DeclaredSourceConfig):
    pass


class DeclaredSourceConfigWithoutCheckoutsTests(unittest.TestCase):
    """Refusals that happen before any source is read, so they need no checkout."""

    def test_a_declared_config_names_a_declarable_set_source(self):
        for label, name in (('no name', None), ("the default's name", 'pinned'), ('a str-like name', UserString(DEC)),
                            ('an unregistered pin', 'sets-00000000'), ('an int', 3)):
            with self.subTest(name=label), self.assertRaisesRegex(SetSourceError, LINEAGE_REFUSAL):
                DeclaredSourceConfig(set_source=name, set_belief_source=True)

    def test_a_subclass_is_refused_at_construction_and_never_read_as_an_ordinary_config(self):
        with self.assertRaisesRegex(SetSourceError, 'exactly a DeclaredSourceConfig'):
            _Subclass(set_source=DEC, set_belief_source=True)
        made = object.__new__(_Subclass)   # one that skipped construction
        object.__setattr__(made, 'set_source', DEC)
        object.__setattr__(made, 'set_belief_source', True)
        default = object()
        with mock.patch('pokezero.local_showdown.load_gen3_randbat_source_cached', return_value=default) as load, \
                self.assertRaisesRegex(SetSourceError, 'exactly a DeclaredSourceConfig'):
            _belief_source_of(made)
        load.assert_not_called()

    def test_a_plain_config_cannot_carry_a_declared_source(self):
        with self.assertRaises(TypeError):
            LocalShowdownConfig(set_source=DEC)
        with self.assertRaises(TypeError):
            LocalShowdownConfig(set_source_tables=object())


@unittest.skipUnless(ROOT, 'needs a built checkout of the default pin (POKEZERO_SHOWDOWN_ROOT)')
class UndeclaredReaderTests(unittest.TestCase):
    def test_a_plain_config_loads_exactly_the_cached_default_source(self):
        from pokezero.randbat import load_gen3_randbat_source_cached
        env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=ROOT, set_belief_source=True))
        self.assertIs(env._belief_set_source, load_gen3_randbat_source_cached(ROOT))
        self.assertIsNone(LocalShowdownEnv(LocalShowdownConfig(showdown_root=ROOT, set_belief_source=False))._belief_set_source)


@unittest.skipUnless(ROOT and DEC_ROOT, NEEDS_BOTH)
class DeclaredSourceReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pokezero.live_protocol_actor import ActorContract
        cls.tables = set_source.load(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT)
        cls.source = cls.tables.world.source
        cls.vocabulary = cls.tables.category_vocabulary
        cls.contract = ActorContract.for_set_source(DEC)

    def config(self, **overrides):
        fields = dict(_reader_fields(self.contract, self.vocabulary), set_source=DEC, set_source_tables=self.tables)
        return DeclaredSourceConfig(**dict(fields, **overrides))

    def with_source(self, source):
        return replace(self.tables, world=replace(self.tables.world, source=source))

    # (a) ------------------------------------------------------------------------------------------------------------
    def test_a_declared_env_reads_the_december_source_and_the_python_reader_accepts_it(self):
        from pokezero.live_protocol_actor import ActorContract
        config = self.config()
        env = LocalShowdownEnv(config)
        self.assertEqual(env._belief_set_source.metadata.source_hash, DEC_HASH)
        self.assertIs(env._belief_set_source, self.source)
        self.assertIsNone(env._process)
        with _registered(REV):
            for label, contract in (("the champion's mechanics", ActorContract.for_set_source(DEC)),
                                    ('a registered mechanics revision', ActorContract.for_set_source(DEC, mechanics_revision=REV))):
                with self.subTest(mechanics=label):
                    self.assertEqual(contract.belief_set_source_hash, DEC_HASH)
                    backend = _backend(contract, config)
                    self.assertEqual(backend.env._belief_set_source.metadata.source_hash, DEC_HASH)
                    backend._check_namespace()
                    backend.close()

    # (b) ------------------------------------------------------------------------------------------------------------
    def test_an_april_source_under_the_december_declaration_is_refused(self):
        from pokezero.randbat import load_gen3_randbat_source_cached
        april = load_gen3_randbat_source_cached(ROOT)
        self.assertNotEqual(april.metadata.source_hash, DEC_HASH)
        with self.assertRaisesRegex(SetSourceError, "the carried source's hash is not the lineage's"):
            self.config(set_source_tables=self.with_source(april))

    def test_a_source_with_the_lineage_hash_and_other_content_is_refused(self):
        changed = replace(self.source, species_metadata=dict(self.source.species_metadata, pokezerotestspecies={}))
        self.assertEqual(changed.metadata.source_hash, DEC_HASH)
        with self.assertRaisesRegex(SetSourceError, r"the carried source's content \(its payload digest, recomputed\)"):
            self.config(set_source_tables=self.with_source(changed))

    def test_a_december_source_under_no_declaration_is_refused(self):
        from pokezero.live_protocol_actor import ActorContract
        for label, name in (('no name', None), ("the default's name", 'pinned'), ('a str-like name', UserString(DEC))):
            with self.subTest(name=label), self.assertRaisesRegex(SetSourceError, LINEAGE_REFUSAL):
                self.config(set_source=name)
        # The undeclared (April) contract refuses a declared reader (live_protocol_actor's encoder check, unchanged).
        with self.assertRaisesRegex(ValueError, 'Python encoder contract differs'):
            _backend(ActorContract.for_set_source(None), self.config())

    def test_a_source_changed_in_place_after_construction_is_refused_at_use(self):
        config = self.config()
        variant = next(iter(self.source.universes.values())).variants[0]
        item = variant.item
        object.__setattr__(variant, 'item', 'pokezerotestitem')
        try:
            for label, use in (('the env', LocalShowdownEnv), ('the reader', _belief_source_of)):
                with self.subTest(at=label), self.assertRaisesRegex(SetSourceError, "the carried source's content"):
                    use(config)
        finally:
            object.__setattr__(variant, 'item', item)
        metadata = self.source.metadata
        object.__setattr__(metadata, 'source_hash', '0' * 16)
        try:
            with self.assertRaisesRegex(SetSourceError, "the carried source's hash is not the lineage's"):
                LocalShowdownEnv(config)
        finally:
            object.__setattr__(metadata, 'source_hash', DEC_HASH)
        self.assertIs(LocalShowdownEnv(config)._belief_set_source, self.source)   # restored, it is read again

    def test_a_config_changed_in_place_after_construction_is_refused_at_use(self):
        from pokezero.randbat import load_gen3_randbat_source_cached
        april = self.with_source(load_gen3_randbat_source_cached(ROOT))
        changes = {'vars().update to April tables': lambda c: vars(c).update(set_source_tables=april),
                   'object.__setattr__ of the name': lambda c: object.__setattr__(c, 'set_source', None),
                   'object.__setattr__ of the flag': lambda c: object.__setattr__(c, 'set_belief_source', None),
                   're-initialisation without tables': lambda c: c.__init__(set_source=DEC, set_belief_source=True)}
        for label, change in changes.items():
            with self.subTest(change=label):
                config = self.config()
                try:
                    change(config)
                except SetSourceError:   # re-initialisation is refused by construction itself
                    pass
                with self.assertRaises(SetSourceError):
                    LocalShowdownEnv(config)

    def test_the_belief_set_source_must_be_enabled(self):
        for flag in (None, False):
            with self.subTest(set_belief_source=flag), self.assertRaisesRegex(SetSourceError, r'set_belief_source=True'):
                self.config(set_belief_source=flag)

    def test_only_the_carriers_set_source_load_returns_are_read(self):
        from pokezero.randbat import Gen3RandbatSource, RandbatSourceMetadata
        foreign_source = type('ForeignSource', (Gen3RandbatSource,), {})(
            self.source.metadata, self.source.universes, self.source.move_metadata, self.source.species_metadata)
        metadata = self.source.metadata
        foreign_metadata = type('ForeignMetadata', (RandbatSourceMetadata,), {})(
            *(getattr(metadata, field.name) for field in dataclasses.fields(metadata)))
        cases = {'tables of another type': (SimpleNamespace(world=self.tables.world), 'exactly the tables set_source.load returned'),
                 'a world of another type': (replace(self.tables, world=SimpleNamespace(source=self.source)), 'no search-table world'),
                 'a source of a subclass': (self.with_source(foreign_source), 'no randbat source'),
                 'metadata of a subclass': (self.with_source(replace(self.source, metadata=foreign_metadata)),
                                            'no randbat source metadata')}
        for label, (tables, refusal) in cases.items():
            with self.subTest(carrier=label), self.assertRaisesRegex(SetSourceError, refusal):
                self.config(set_source_tables=tables)

    def test_the_category_vocabulary_must_be_the_lineages(self):
        from pokezero.category_vocab import CategoryVocabulary
        v = self.vocabulary
        for label, vocabulary in (('none (the env would build it from the mechanics checkout)', None),
                                  ('one row short', CategoryVocabulary(tuple(v.tokens[:-1]), v.oov_buckets, dict(v.aliases))),
                                  ('fewer spare rows', CategoryVocabulary(tuple(v.tokens), v.oov_buckets - 1, dict(v.aliases)))):
            with self.subTest(vocabulary=label), self.assertRaisesRegex(SetSourceError, "category vocabulary is not the lineage's"):
                self.config(category_vocab=vocabulary)

    def test_a_subclass_with_the_right_fields_is_refused_at_use(self):
        made = object.__new__(_Subclass)
        for name, value in dict(_reader_fields(self.contract, self.vocabulary), set_source=DEC,
                                set_source_tables=self.tables).items():
            object.__setattr__(made, name, value)
        with self.assertRaisesRegex(SetSourceError, 'exactly a DeclaredSourceConfig'):
            LocalShowdownEnv(made)

    # (d) ------------------------------------------------------------------------------------------------------------
    def test_an_undeclared_env_still_refuses_a_december_contract(self):
        from pokezero.live_protocol_actor import ActorContract
        plain = LocalShowdownConfig(**_reader_fields(self.contract, self.vocabulary))
        with _registered(REV):
            for label, contract in (("the champion's mechanics", ActorContract.for_set_source(DEC)),
                                    ('a registered mechanics revision', ActorContract.for_set_source(DEC, mechanics_revision=REV))):
                with self.subTest(mechanics=label):
                    with self.assertRaisesRegex(ValueError, 'fresh process-free bound Python source required'):
                        _backend(contract, plain)
                    with self.assertRaisesRegex(ValueError, 'Python encoder contract differs'):
                        _backend(contract, replace(plain, category_vocab=None))


if __name__ == '__main__':
    unittest.main()
