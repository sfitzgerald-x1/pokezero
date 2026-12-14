"""Declared set sources (pokezero.set_source): the declaration's values and refusals, the lineage record, and the tables a
declared pin builds.

Oracles independent of the module under test:
- April's payload digest is the one #2085 records for its default rule-port entry (S1 r3, `set_versions.APRIL`),
  computed there by another author's run; the copied function must reproduce it on a fresh April load.
- The champion's category vocabulary identity (`recorded_mirror_roots.CHAMPION_CONTRACT`) for the default builder call.
- The December lineage's values were measured by a separate CPU job at main's tree before this module existed (receipts
  named in the PR); here the module rebuilds them from the checkouts.
- Names a December vocabulary must hold are written out in this file (Psybeam and Hidden Power Water, from the census
  of the December generator), not read from the module.
"""
import hashlib
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

from pokezero import randbat_vocab, set_source
from pokezero.set_source import SetSourceError

ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
DEC_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
DEC = 'sets-24c80eef'
# #2085 (S1 r3) records this payload digest for the default rule-port entry (set_versions.APRIL.payload_sha256).
APRIL_PAYLOAD_SHA256 = '9b1f7e5d0b477eb0d57d8384e42c4cf10139186e0e7abc6525affaac23de0b28'


# The December record's values, written out here (measured by separate CPU jobs before the record existed; PR 1's receipt).
DECEMBER_RECORD = {
    'lineage': 'randbat-24c80eef-1', 'pin': 'sets-24c80eef',
    'pin_sha256': '67c4578deb682c708afa5e95975a766d2e57594c6c8bb203d7c122be3af10321',
    'source_hash': 'c77b19b6990ed2e5',
    'source_rows_sha256': 'b0149a82118d14cefd5f0d6635b7bf994302efd82773a7f7f10347793c68781c',
    'source_payload_sha256': '1e84efa24e93c7c1635eaf73805ad194ecb21dd419be197df6942987c3719633',
    'k1_prior_sha256': '50831535aea4028b7323da4fe8c2de1e3d4b795f30b9a434e70ac3763a05183a',
    'k1_tables_sha256': 'ab16846c8328d76aedaa1f13e34b2932ec4234e9fbc9ef9d0772fb88a96fc8ea',
    'category_vocabulary_sha256': '0c91474a53d5e5dfa8c2fcd9591ec920ca9b4390cf9c7729a457fa23b604c1f3',
    'category_vocabulary_binding': 'd3eac3f21516f4ad6b860a0bff341e0eab3009c60a292bb40bfd65ab1cebcf91',
    'category_vocab_size': 917,
    'label_vocabulary_sha256': 'b655b3972b2c35b4f6c9d56e2c408f9f425a46f7f89396dfe04392f441043730',
}


class DeclarationTests(unittest.TestCase):
    def test_absent_means_the_default_and_writes_nothing(self):
        document = {'a': 1}
        self.assertIs(set_source.write_declaration(document, None), document)
        self.assertEqual(document, {'a': 1})
        self.assertEqual(set_source.read_declaration({'a': 1}), (None, None))
        self.assertEqual(set_source.run_declaration(None), (None, None))

    def test_the_default_is_never_declared(self):
        with self.assertRaises(SetSourceError) as caught:
            set_source.check('pinned')
        self.assertIn("'pinned' is never declared", str(caught.exception))
        with self.assertRaises(SetSourceError) as caught:
            set_source.read_declaration({'set_source': 'pinned', 'set_source_sha256': '0' * 64})
        self.assertIn("'pinned' is never declared", str(caught.exception))

    def test_an_unknown_or_malformed_name_is_refused(self):
        for value in ('sets-00000000', '', 3, ['sets-24c80eef'], b'sets-24c80eef'):
            with self.subTest(value=value):
                with self.assertRaises(SetSourceError) as caught:
                    set_source.check(value, context='plan')
                self.assertIn('plan: set source: no declarable lineage', str(caught.exception))

    def test_a_declared_pin_writes_its_name_and_lineage_digest(self):
        document = set_source.write_declaration({}, DEC)
        self.assertEqual(document, {'set_source': DEC, 'set_source_sha256': set_source.LINEAGES[DEC].sha256})
        self.assertEqual(set_source.read_declaration(document), (DEC, set_source.LINEAGES[DEC].sha256))

    def test_a_recorded_declaration_needs_both_keys_and_the_registered_digest(self):
        digest = set_source.LINEAGES[DEC].sha256
        # The wrong digest first: if the digest check were gone this case raises nothing, so it fails by assertion.
        with self.assertRaises(SetSourceError) as caught:
            set_source.read_declaration({'set_source': DEC, 'set_source_sha256': 'f' * 64})
        self.assertIn('lineage digest other than the registered one', str(caught.exception))
        with self.assertRaises(SetSourceError) as caught:
            set_source.read_declaration({'set_source': DEC})
        self.assertIn('lineage digest other than the registered one', str(caught.exception))
        with self.assertRaises(SetSourceError) as caught:
            set_source.read_declaration({'set_source_sha256': digest})
        self.assertIn('needs its set_source', str(caught.exception))
        with self.assertRaises(SetSourceError) as caught:
            set_source.read_declaration({'set_source': None, 'set_source_sha256': digest})
        self.assertIn('must carry a pin name', str(caught.exception))

    def test_a_mismatch_is_refused_naming_both_sides(self):
        set_source.require_equal(None, None, context='archive')
        set_source.require_equal(DEC, DEC, context='archive')
        for recorded, expected in ((DEC, None), (None, DEC)):
            with self.subTest(recorded=recorded):
                with self.assertRaises(SetSourceError) as caught:
                    set_source.require_equal(recorded, expected, context='archive')
                message = str(caught.exception)
                self.assertIn(f"built on set source '{recorded or 'pinned'}'", message)
                self.assertIn(f"this consumer is built on '{expected or 'pinned'}'", message)

    def test_writing_the_default_removes_a_declaration(self):
        document = set_source.write_declaration({'a': 1}, DEC)
        self.assertIs(set_source.write_declaration(document, None), document)
        self.assertEqual(document, {'a': 1})

    def test_rewriting_the_same_pin_is_idempotent(self):
        document = set_source.write_declaration({}, DEC)
        self.assertEqual(set_source.write_declaration(dict(document), DEC), document)

    def test_an_existing_declaration_of_another_pin_or_a_malformed_one_is_not_overwritten(self):
        other = set_source.LINEAGES[DEC]._replace(pin='sets-00000000')
        registry = {DEC: set_source.LINEAGES[DEC], 'sets-00000000': other}
        with mock.patch.object(set_source, 'LINEAGES', MappingProxyType(registry)):
            document = set_source.write_declaration({}, 'sets-00000000')
            with self.assertRaises(SetSourceError) as caught:
                set_source.write_declaration(document, DEC)
            self.assertIn("already declares 'sets-00000000'; it cannot be rewritten as 'sets-24c80eef'", str(caught.exception))
            self.assertEqual(document['set_source'], 'sets-00000000')
        for malformed in ({'set_source': DEC}, {'set_source_sha256': '0' * 64}, {'set_source': DEC, 'set_source_sha256': '0' * 64}):
            for name in (None, DEC):
                with self.subTest(malformed=sorted(malformed), name=name):
                    with self.assertRaises(SetSourceError):
                        set_source.write_declaration(dict(malformed), name)

    def test_the_lineage_digest_covers_every_field_and_the_vocabulary_recipe(self):
        record = set_source.LINEAGES[DEC]
        base = record.sha256
        for field in record._fields:
            value = getattr(record, field)
            changed = value + 1 if type(value) is int else value + 'x'
            with self.subTest(field=field):
                self.assertNotEqual(record._replace(**{field: changed}).sha256, base)
        with mock.patch.object(set_source, 'VOCABULARY_RECIPE', (('oov_buckets', 15), ('include_feature_pack_v4', True))):
            self.assertNotEqual(record.sha256, base)

    def test_the_registered_digest_is_unchanged_by_the_record_type(self):
        # The digest the December record had as a frozen dataclass (first pushed head 76c21907), written out here.
        self.assertEqual(set_source.LINEAGES[DEC].identity(), dict(
            set_source.LINEAGES[DEC]._asdict(), vocabulary_recipe={'oov_buckets': 16, 'include_feature_pack_v4': True}))
        self.assertEqual(set_source.LINEAGES[DEC].sha256, hashlib.sha256(json.dumps(
            set_source.LINEAGES[DEC].identity(), sort_keys=True, separators=(',', ':')).encode()).hexdigest())

    def test_the_december_lineage_names_its_pin_and_is_a_separate_lineage(self):
        from pokezero import search_tables
        record = set_source.LINEAGES[DEC]
        pin = search_tables.search_table_pin(DEC)
        self.assertEqual((record.pin, record.pin_sha256, record.source_hash, record.k1_prior_sha256),
                         (DEC, pin.sha256, pin.source_hash, pin.k1_prior_sha256))
        self.assertEqual(record.lineage, 'randbat-24c80eef-1')
        self.assertNotIn('pinned', set_source.LINEAGES)


class ImmutableRecordTests(unittest.TestCase):
    """The registered record cannot be changed through a shared reference, by re-initialising it, or by assigning an
    attribute; a registry entry that is not an intact record of primitives naming its pin is refused when read."""
    def setUp(self):
        self.record = set_source.LINEAGES[DEC]
        self.values = tuple(self.record)
        self.digest = self.record.sha256

    def tearDown(self):
        self.assertEqual(tuple(set_source.LINEAGES[DEC]), self.values)
        self.assertEqual(set_source.LINEAGES[DEC].sha256, self.digest)

    def test_no_shared_reference_can_change_it(self):
        with self.assertRaises(TypeError):
            vars(self.record).update(source_hash='0' * 16)
        with self.assertRaises(AttributeError):
            self.record.source_hash = '0' * 16
        with self.assertRaises(AttributeError):
            object.__setattr__(self.record, 'source_hash', '0' * 16)
        with self.assertRaises(TypeError):
            set_source.LINEAGES[DEC] = self.record._replace(source_hash='0' * 16)

    def test_reinitialising_it_changes_nothing(self):
        try:
            self.record.__init__(*(['0' * 64] * len(self.values)))
        except TypeError:
            pass
        self.assertEqual(tuple(self.record), self.values)

    def test_every_field_is_a_primitive_of_its_exact_type(self):
        for field in self.record._fields:
            with self.subTest(field=field):
                self.assertIs(type(getattr(self.record, field)), set_source.FIELD_TYPES[field])

    def test_a_tampered_registry_entry_is_refused_when_read(self):
        @dataclasses_free_record
        class Mutable:
            pass
        from collections import UserString
        good = tuple(self.record)
        class Sub(set_source.SetSourceLineage):
            pass
        cases = {
            'another type': Mutable(**self.record._asdict()),
            'a subclass instance': tuple.__new__(Sub, good),
            'a plain tuple of the right length': good,
            'an over-long exact instance': tuple.__new__(set_source.SetSourceLineage, (*good, 'extra')),
            'a shortened exact instance': tuple.__new__(set_source.SetSourceLineage, good[:-1]),
            'a str-like in a str field': self.record._replace(source_hash=UserString(self.record.source_hash)),
            'a bool size': self.record._replace(category_vocab_size=True),
            'a str size': self.record._replace(category_vocab_size='917'),
            'another pin': self.record._replace(pin='sets-00000000'),
        }
        for label, entry in cases.items():
            with self.subTest(label=label), mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: entry})):
                with self.assertRaises(Exception) as caught:   # any exception, then checked: a refusal, not a crash
                    set_source.lineage(DEC)
                self.assertIsInstance(caught.exception, SetSourceError)
                self.assertIn('is not an intact record of its pin', str(caught.exception))

    def test_item_assignment_and_an_omitted_field_fail(self):
        with self.assertRaises(TypeError):
            self.record[0] = 'x'
        fields = dict(DECEMBER_RECORD)
        fields.pop('label_vocabulary_sha256')
        with self.assertRaises(TypeError):
            set_source.SetSourceLineage(**fields)

    def test_the_december_record_is_the_values_written_out_here(self):
        self.assertEqual(dict(self.record._asdict()), DECEMBER_RECORD)
        self.assertEqual(self.record._fields, tuple(DECEMBER_RECORD))

    def test_a_registry_that_is_not_a_read_only_mapping_of_names_is_refused(self):
        for label, registry in (('a plain dict', {DEC: self.record}), ('a non-str key', MappingProxyType({DEC: self.record, 3: self.record}))):
            with self.subTest(label=label), mock.patch.object(set_source, 'LINEAGES', registry):
                with self.assertRaises(SetSourceError) as caught:
                    set_source.lineage(DEC)
                self.assertIn('the lineage registry is not a read-only mapping of pin names', str(caught.exception))

    def test_a_record_handed_to_registered_pin_is_checked_first(self):
        good = tuple(self.record)
        for label, record in (('over-long', tuple.__new__(set_source.SetSourceLineage, (*good, 'x'))),
                              ('shortened', tuple.__new__(set_source.SetSourceLineage, good[:-1])), ('plain tuple', good)):
            with self.subTest(label=label):
                with self.assertRaises(Exception) as caught:   # any exception, then checked: a refusal, not a crash
                    set_source.registered_pin(record)
                self.assertIsInstance(caught.exception, SetSourceError)
                self.assertIn('the lineage record is not an intact record', str(caught.exception))

    def test_the_bank_generator_is_derived_only_from_a_pin_matching_the_record(self):
        for field in ('pin_sha256', 'source_hash'):
            changed = self.record._replace(**{field: '0' * len(getattr(self.record, field))})
            with self.subTest(field=field), mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: changed})):
                with self.assertRaises(SetSourceError) as caught:
                    set_source.set_generator(DEC)
                self.assertIn('the search-table pin is not the one its lineage records', str(caught.exception))


def dataclasses_free_record(cls):
    """A plain mutable class with the record's fields (a stand-in for a record of another type)."""
    def __init__(self, **values):
        self.__dict__.update(values)
    cls.__init__ = __init__
    return cls


class TablesCarrierTests(unittest.TestCase):
    """SetSourceTables is a transient carrier: vocabulary_document (and the writer) re-validate every part against the
    registered record retrieved independently, so a caller-modified carrier never acquires the registered declaration.
    The lineages below are built from DECEMBER_RECORD, the values written out in this file."""
    def setUp(self):
        with mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=_fake_entities), \
                mock.patch.object(randbat_vocab, 'load_showdown_dex_cached', side_effect=_fake_dex):
            self.vocabulary = set_source.category_vocabulary('/sets', '/mechanics')
        tokens_sha, binding, size = set_source.vocabulary_identities(self.vocabulary)
        # A synthetic registered record whose vocabulary identities are the stand-in vocabulary's (everything else as
        # December's), so the positive path needs no checkout.
        self.record = set_source.SetSourceLineage(**dict(DECEMBER_RECORD, category_vocabulary_sha256=tokens_sha,
                                                         category_vocabulary_binding=binding, category_vocab_size=size))
        self.registry = mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: self.record}))
        self.registry.start()
        self.addCleanup(self.registry.stop)

    def tables(self, **changes):
        from types import SimpleNamespace as NS
        parts = dict(lineage=self.record, world=NS(source=NS(metadata=NS(source_hash=DECEMBER_RECORD['source_hash']))),
                     generator_weights=None, category_vocabulary=self.vocabulary,
                     label_vocabulary=NS(sha256=DECEMBER_RECORD['label_vocabulary_sha256']),
                     k1_tables={'sha256': DECEMBER_RECORD['k1_tables_sha256']})
        parts.update(changes)
        return set_source.SetSourceTables(**parts)

    def refused(self, tables, message):
        with self.assertRaises(Exception) as caught:   # any exception, then checked: a refusal, not a crash
            set_source.vocabulary_document(tables)
        self.assertIsInstance(caught.exception, SetSourceError)
        self.assertIn(message, str(caught.exception))

    def test_the_intact_carrier_gives_the_registered_document(self):
        document = set_source.vocabulary_document(self.tables())
        self.assertEqual(document['source_hash'], DECEMBER_RECORD['source_hash'])
        self.assertEqual(document['category_vocab_sha256'], self.record.category_vocabulary_sha256)
        self.assertEqual(set_source.read_declaration(document), (DEC, self.record.sha256))
        self.assertEqual(document['tokens'], list(self.vocabulary.tokens))

    def test_a_13_field_lineage_with_a_mutable_extra_is_refused(self):
        lineage = tuple.__new__(set_source.SetSourceLineage, (*self.record, ['mutable']))
        self.refused(self.tables(lineage=lineage), 'the tables carry a lineage record that is not intact')

    def test_an_11_field_lineage_missing_the_label_digest_is_refused(self):
        lineage = tuple.__new__(set_source.SetSourceLineage, tuple(self.record)[:-1])
        self.refused(self.tables(lineage=lineage), 'the tables carry a lineage record that is not intact')

    def test_a_replaced_lineage_cannot_carry_the_registered_declaration(self):
        import dataclasses
        tables = dataclasses.replace(self.tables(), lineage=self.record._replace(source_hash='f5a5265143d423af'))
        self.refused(tables, f"set source '{DEC}': the tables carry another lineage than the registered one")

    def test_every_other_part_is_rechecked_at_serialisation(self):
        from pokezero.category_vocab import copy_category_vocabulary
        from types import SimpleNamespace as NS
        drifted = copy_category_vocabulary(self.vocabulary)
        drifted._index['belief:possible_move:surf'] = drifted._index['belief:possible_move:psybeam']
        other = copy_category_vocabulary(self.vocabulary, aliases={'species:x': 'species:pikachu'})
        cases = {
            'a drifted vocabulary lookup': (dict(category_vocabulary=drifted), "lookup is not the one its rows and aliases define"),
            'another vocabulary': (dict(category_vocabulary=other), "the tables' category vocabulary is not the lineage's"),
            'another label vocabulary': (dict(label_vocabulary=NS(sha256='0' * 64)), "the tables' label vocabulary is not the lineage's"),
            'another source': (dict(world=NS(source=NS(metadata=NS(source_hash='f5a5265143d423af')))), "the tables' source is not the lineage's"),
            'other K1 tables': (dict(k1_tables={'sha256': '0' * 64}), "the tables' K1 class tables are not the lineage's"),
        }
        for label, (changes, message) in cases.items():
            with self.subTest(label=label):
                self.refused(self.tables(**changes), message)
        with self.subTest(label='not a SetSourceTables'):
            self.refused(NS(**{f: getattr(self.tables(), f) for f in ('lineage', 'world', 'generator_weights',
                                                                       'category_vocabulary', 'label_vocabulary', 'k1_tables')}),
                         'tables must be exactly a SetSourceTables built by load')


class AdversaryTests(unittest.TestCase):
    """WORKER-RULES validator rule 7, by construction: every public callable of the module is enumerated; every one that
    takes a lineage record or a tables carrier (including a record's or carrier's own methods and properties, with self
    as the argument) is fed every malformed generator, and must raise SetSourceError: never another exception type, never
    a returned value. Exemptions are listed in ALLOWED with their reason."""

    # (callable, generator kind) pairs that need not refuse, and why.
    ALLOWED = {
        ('SetSourceLineage.identity', 'substituted'): 'it describes the intact record it is given; another well-formed '
                                                      'record is a different record, not a malformed one, and no registry '
                                                      'claim is made (registered digests come from lineage(name))',
        ('SetSourceLineage.sha256', 'substituted'): 'as identity()',
    }
    # Every public callable that receives a record or a carrier, by parameter. A new one fails this list until handled.
    RECORD_TAKERS = {('registered_pin', 'record'), ('checked_tables', 'tables'), ('vocabulary_document', 'tables')}

    def setUp(self):
        from types import SimpleNamespace as NS
        self.NS = NS
        with mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=_fake_entities), \
                mock.patch.object(randbat_vocab, 'load_showdown_dex_cached', side_effect=_fake_dex):
            self.vocabulary = set_source.category_vocabulary('/sets', '/mechanics')
        tokens_sha, binding, size = set_source.vocabulary_identities(self.vocabulary)
        self.synthetic = set_source.SetSourceLineage(**dict(DECEMBER_RECORD, category_vocabulary_sha256=tokens_sha,
                                                            category_vocabulary_binding=binding, category_vocab_size=size))

    def record_generators(self, good):
        from collections import UserString
        class Sub(set_source.SetSourceLineage):
            pass
        def over_long_mutated():
            record = tuple.__new__(set_source.SetSourceLineage, (*good, ['extra']))
            record[-1].append('mutated')
            return record
        out = {'malformed: over-long': lambda: tuple.__new__(set_source.SetSourceLineage, (*good, ['extra'])),
               'malformed: over-long, extra mutated': over_long_mutated,
               'malformed: shortened': lambda: tuple.__new__(set_source.SetSourceLineage, tuple(good)[:-1]),
               'malformed: subclass': lambda: tuple.__new__(Sub, tuple(good)),
               'malformed: plain tuple': lambda: tuple(good),
               'malformed: _replace with a str in the int field': lambda: good._replace(category_vocab_size='917')}
        for field in good._fields:
            value = getattr(good, field)
            if type(value) is str:
                out[f'malformed: str-like {field}'] = lambda f=field, v=value: good._replace(**{f: UserString(v)})
            else:
                out[f'malformed: bool {field}'] = lambda f=field: good._replace(**{f: True})
        out['substituted: source hash'] = lambda: good._replace(source_hash='f5a5265143d423af')
        out['substituted: pin digest'] = lambda: good._replace(pin_sha256='0' * 64)
        return out

    def carrier(self, **changes):
        NS = self.NS
        parts = dict(lineage=self.synthetic, world=NS(source=NS(metadata=NS(source_hash=DECEMBER_RECORD['source_hash']))),
                     generator_weights=None, category_vocabulary=self.vocabulary,
                     label_vocabulary=NS(sha256=DECEMBER_RECORD['label_vocabulary_sha256']),
                     k1_tables={'sha256': DECEMBER_RECORD['k1_tables_sha256']})
        parts.update(changes)
        return set_source.SetSourceTables(**parts)

    def carrier_generators(self):
        from pokezero.category_vocab import CategoryVocabulary, copy_category_vocabulary
        NS = self.NS
        def drifted():
            vocabulary = copy_category_vocabulary(self.vocabulary)
            vocabulary._index['belief:possible_move:surf'] = vocabulary._index['belief:possible_move:psybeam']
            return vocabulary
        out = {f'lineage {k}': (lambda g=g: self.carrier(lineage=g())) for k, g in self.record_generators(self.synthetic).items()}
        out.update({
            'malformed: no world source': lambda: self.carrier(world=NS()),
            'malformed: no world': lambda: self.carrier(world=None),
            'substituted: world source': lambda: self.carrier(world=NS(source=NS(metadata=NS(source_hash='f5a5265143d423af')))),
            'malformed: drifted vocabulary lookup': lambda: self.carrier(category_vocabulary=drifted()),
            'malformed: empty vocabulary rows': lambda: self.carrier(category_vocabulary=CategoryVocabulary(('x',), 16)),
            'malformed: no vocabulary': lambda: self.carrier(category_vocabulary=None),
            'malformed: no label vocabulary': lambda: self.carrier(label_vocabulary=None),
            'substituted: label vocabulary': lambda: self.carrier(label_vocabulary=NS(sha256='0' * 64)),
            'malformed: empty K1 mapping': lambda: self.carrier(k1_tables={}),
            'malformed: K1 mapping with a wrong key type': lambda: self.carrier(k1_tables={1: DECEMBER_RECORD['k1_tables_sha256']}),
            'malformed: K1 mapping with its entry removed': lambda: self.carrier(k1_tables={'source_hash': 'c77b19b6990ed2e5'}),
            'malformed: K1 not a mapping': lambda: self.carrier(k1_tables=('sha256', DECEMBER_RECORD['k1_tables_sha256'])),
            'substituted: K1 digest': lambda: self.carrier(k1_tables={'sha256': '0' * 64}),
        })
        return out

    def assert_refused(self, label, call):
        with self.subTest(case=label):
            try:
                value = call()
            except SetSourceError:
                return
            except Exception as error:   # noqa: BLE001 - the point of the test
                self.fail(f'{label}: raised {type(error).__name__}, not SetSourceError: {error}')
            self.fail(f'{label}: returned {value!r} instead of refusing')

    def test_the_record_and_carrier_takers_are_exactly_the_listed_ones(self):
        takers = set()
        for name, value in vars(set_source).items():
            if name.startswith('_') or not callable(value) or getattr(value, '__module__', None) != set_source.__name__:
                continue
            if inspect.isclass(value):
                continue
            for parameter in inspect.signature(value).parameters.values():
                annotation = str(parameter.annotation)
                if parameter.name in ('record', 'tables', 'carrier') or 'SetSourceLineage' in annotation or 'SetSourceTables' in annotation:
                    takers.add((name, parameter.name))
        self.assertEqual(takers, self.RECORD_TAKERS)
        # The record's and the carrier's own public methods and properties (namedtuple and dataclass machinery is
        # underscore-named; count/index are tuple's own and read no identity).
        record_public = {n for n in dir(set_source.SetSourceLineage) if not n.startswith('_') and n not in set_source.SetSourceLineage._fields}
        self.assertEqual(record_public, {'identity', 'sha256', 'count', 'index'})
        carrier_public = {n for n in dir(set_source.SetSourceTables) if not n.startswith('_')}
        self.assertEqual(carrier_public, {'name', 'source'})

    def test_every_record_taker_refuses_every_malformed_record(self):
        good = set_source.LINEAGES[DEC]
        for kind_label, make in self.record_generators(good).items():
            kind = kind_label.split(':')[0]
            for name, call in (('SetSourceLineage.identity', lambda r: r.identity()),
                               ('SetSourceLineage.sha256', lambda r: r.sha256),
                               ('registered_pin', set_source.registered_pin)):
                if (name, kind) in self.ALLOWED:
                    continue
                if name.startswith('SetSourceLineage.') and kind_label.endswith('plain tuple'):
                    continue   # a plain tuple has no such method: nothing to call
                self.assert_refused(f'{name} <- {kind_label}', lambda: call(make()))
        # Before and after mutating the extra element, the digest refuses (it never equals the good record's).
        record = tuple.__new__(set_source.SetSourceLineage, (*good, ['extra']))
        self.assert_refused('sha256 before mutation', lambda: record.sha256)
        record[-1].append('mutated')
        self.assert_refused('sha256 after mutation', lambda: record.sha256)

    def test_every_carrier_taker_refuses_every_malformed_or_substituted_carrier(self):
        NS = self.NS
        with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: self.synthetic})):
            for label, make in self.carrier_generators().items():
                for name, call in (('checked_tables', set_source.checked_tables),
                                   ('vocabulary_document', set_source.vocabulary_document),
                                   ('SetSourceTables.name', lambda t: t.name),
                                   ('SetSourceTables.source', lambda t: t.source)):
                    self.assert_refused(f'{name} <- {label}', lambda: call(make()))
            stand_in = NS(**{f: getattr(self.carrier(), f) for f in ('lineage', 'world', 'generator_weights',
                                                                       'category_vocabulary', 'label_vocabulary', 'k1_tables')})
            for name, call in (('checked_tables', set_source.checked_tables), ('vocabulary_document', set_source.vocabulary_document)):
                self.assert_refused(f'{name} <- a stand-in object', lambda: call(stand_in))
            # The intact carrier passes every taker (the generators, not the takers, make the refusals).
            good = self.carrier()
            self.assertIs(set_source.checked_tables(good), good)
            self.assertEqual(good.name, DEC)
            self.assertEqual(good.source.metadata.source_hash, DECEMBER_RECORD['source_hash'])


class FreshLoadTests(unittest.TestCase):
    """The shared on-disk source cache trusts any file whose embedded hash matches, so a declared source is never read
    through it: each load gets its own empty cache folder, removed afterwards."""
    def _captured(self, patch_target, call):
        from pokezero import search_tables
        seen = {}
        class Stop(Exception):
            pass
        def capture(name, root, *, cache_dir=None):
            seen['cache_dir'] = cache_dir
            seen['listing'] = None if cache_dir is None else os.listdir(cache_dir)
            raise Stop
        with mock.patch.object(search_tables, patch_target, side_effect=capture), self.assertRaises(Stop):
            call()
        return seen

    def test_measure_loads_through_a_fresh_empty_cache(self):
        seen = self._captured('world_tables', lambda: set_source.measure(DEC, set_source_root='/dec', mechanics_root='/pin'))
        self.assertIsNotNone(seen['cache_dir'])
        self.assertEqual(seen['listing'], [])
        self.assertFalse(Path(seen['cache_dir']).exists())
        self.assertNotIn(str(Path.home() / '.cache'), str(seen['cache_dir']))

    def test_load_source_loads_through_a_fresh_empty_cache(self):
        seen = self._captured('load_source', lambda: set_source.load_source(DEC, '/dec'))
        self.assertIsNotNone(seen['cache_dir'])
        self.assertEqual(seen['listing'], [])
        self.assertFalse(Path(seen['cache_dir']).exists())


class BankGeneratorTests(unittest.TestCase):
    def test_the_object_is_derived_from_the_registered_pin_and_lineage(self):
        from pokezero import search_tables
        pin = search_tables.search_table_pin(DEC)
        self.assertEqual(set_source.set_generator(DEC), {
            'set_source': DEC, 'lineage': 'randbat-24c80eef-1',
            'showdown_commit': '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', 'format': 'gen3randombattle',
            'sets_json_sha256': 'cffa624ce30795754307b805a81ca65736c3de1416cd96dc6ff1c02c1cbfaa19',
            'teams_ts_sha256': '4511caf63fd0c28182264ffdd25117f2698fbb9d240f69f19fdee0676596a6f1',
            'teams_js_sha256': '008c886906e480e7df1573411d8f44686ab2f98df0802774c8c49436fc24fcfa',
            'executed_sha256': '79911428138a81444414ec2f235cfcfddad5f9610c639fbe3c1ffcb368b4a7cd',
            'seed_domain': 'pokezero-gpu-pool-v1',
            'source_payload_sha256': set_source.LINEAGES[DEC].source_payload_sha256})
        self.assertEqual(pin.executed_sha256, '79911428138a81444414ec2f235cfcfddad5f9610c639fbe3c1ffcb368b4a7cd')
        obj = set_source.set_generator(DEC)
        self.assertEqual(set_source.set_generator_sha256(obj),
                         hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest())

    def test_a_bank_of_another_generator_or_without_the_field_is_refused(self):
        obj = set_source.set_generator(DEC)
        good = {set_source.BANK_KEY: obj, set_source.BANK_SHA_KEY: set_source.set_generator_sha256(obj)}
        set_source.check_bank_generator(good, DEC)
        cases = (
            ({}, 'None'),
            ({set_source.BANK_KEY: obj}, repr(DEC)),
            (dict(good, **{set_source.BANK_SHA_KEY: '0' * 64}), repr(DEC)),
            ({set_source.BANK_KEY: dict(obj, executed_sha256='0' * 64),
              set_source.BANK_SHA_KEY: set_source.set_generator_sha256(dict(obj, executed_sha256='0' * 64))}, repr(DEC)),
            ({set_source.BANK_KEY: dict(obj, set_source='pinned'), set_source.BANK_SHA_KEY: '0' * 64}, "'pinned'"),
            ({set_source.BANK_KEY: dict(obj, extra='x'),
              set_source.BANK_SHA_KEY: set_source.set_generator_sha256(dict(obj, extra='x'))}, repr(DEC)),
        )
        for manifest, found in cases:
            with self.subTest(manifest=sorted(manifest)):
                with self.assertRaises(SetSourceError) as caught:
                    set_source.check_bank_generator(manifest, DEC)
                self.assertIn(f'drawn by generator {found}', str(caught.exception))
                self.assertIn(f"declared set source '{DEC}'", str(caught.exception))


def _fake_entities(root):
    return {'species': ('pikachu', 'raichu'), 'moves': ('psybeam', 'thunderbolt'), 'abilities': ('Static',),
            'items': ('Leftovers',), 'statuses': ()}


def _fake_dex(root):
    return mock.Mock(species_info=lambda s: None, move_info=lambda m: None)


class VocabularyBuilderTests(unittest.TestCase):
    def test_the_cached_builder_is_mains_and_takes_no_set_source(self):
        calls = []
        with mock.patch.object(randbat_vocab, '_cached_category_vocabulary', side_effect=lambda *a: calls.append(a)):
            randbat_vocab.gen3_category_vocabulary('/x', include_feature_pack_v4=True)
            randbat_vocab.gen3_category_vocabulary('/x', include_feature_pack_v4=True, include_gen3_universe=True)
        resolved = str(Path('/x').resolve())
        self.assertEqual(calls, [(resolved, 16, False, (), True), (resolved, 16, False, (), True, True)])
        self.assertNotIn('sets_root', inspect.signature(randbat_vocab.gen3_category_vocabulary).parameters)
        self.assertNotIn('sets_root_key', inspect.signature(randbat_vocab._cached_category_vocabulary.__wrapped__).parameters)

    def test_a_declared_vocabulary_is_built_fresh_never_through_the_cache(self):
        with mock.patch.object(randbat_vocab, '_cached_category_vocabulary', side_effect=AssertionError('cache used')), \
                mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=_fake_entities), \
                mock.patch.object(randbat_vocab, 'load_showdown_dex_cached', side_effect=_fake_dex):
            first = set_source.category_vocabulary('/sets', '/mechanics')
            second = set_source.category_vocabulary('/sets', '/mechanics')
        self.assertIsNot(first, second)
        self.assertIsNot(first._index, second._index)
        self.assertEqual((first.tokens, first.oov_buckets), (second.tokens, 16))
        self.assertTrue(first.is_enumerated('belief:possible_move:psybeam'))

    def test_a_drifted_lookup_is_refused(self):
        with mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=_fake_entities), \
                mock.patch.object(randbat_vocab, 'load_showdown_dex_cached', side_effect=_fake_dex):
            vocabulary = set_source.category_vocabulary('/sets', '/mechanics')
        set_source.checked_lookup(vocabulary)
        from pokezero.category_vocab import CategoryVocabulary, copy_category_vocabulary
        row = vocabulary._index['belief:possible_move:psybeam']
        drifts = {
            'a row moved': lambda v: v._index.__setitem__('belief:possible_move:psybeam', row + 1),
            'a string added': lambda v: v._index.__setitem__('belief:possible_move:surf', row),
            'a string removed': lambda v: v._index.pop('belief:possible_move:psybeam'),
            'the index replaced': lambda v: object.__setattr__(v, '_index', dict(v._index)) or
                                            object.__setattr__(v, '_index', {**v._index, 'x': 1}),
            'the spare rows moved': lambda v: object.__setattr__(v, '_oov_offset', v._oov_offset + 1),
            'a drift record': lambda v: v._observed_oov.add('belief:possible_move:surf'),
        }
        for label, drift in drifts.items():
            fresh = copy_category_vocabulary(vocabulary)
            drift(fresh)
            with self.subTest(label=label):
                with self.assertRaises(SetSourceError) as caught:
                    set_source.checked_lookup(fresh)
                self.assertIn('lookup is not the one its rows and aliases define', str(caught.exception))
        from pokezero.category_vocab import ExtendedCategoryVocabulary
        extended = ExtendedCategoryVocabulary(vocabulary.tokens, vocabulary.oov_buckets, vocabulary.aliases, ('species:mew',))
        with self.assertRaises(SetSourceError) as caught:
            set_source.checked_lookup(extended)
        self.assertIn('must be a plain base CategoryVocabulary', str(caught.exception))
        self.assertIs(type(vocabulary), CategoryVocabulary)

    def test_nothing_else_passes_a_set_list_root_to_the_vocabulary_helpers(self):
        repo = Path(__file__).resolve().parents[1]
        allowed = {'src/pokezero/randbat_vocab.py', 'src/pokezero/set_source.py'}
        found = sorted(str(path.relative_to(repo)) for folder in ('src', 'gpu_engine', 'scripts')
                       for path in (repo / folder).rglob('*.py')
                       if 'sets_root' in path.read_text(encoding='utf-8', errors='replace'))
        self.assertEqual(sorted(set(found) - allowed), [])
        self.assertEqual(sorted(set(found) & allowed), sorted(allowed))

    def test_the_set_list_and_the_dex_come_from_their_own_roots(self):
        seen = {}
        def entities(root):
            seen['sets'] = root
            return {'species': ('pikachu',), 'moves': ('psybeam',), 'abilities': ('Static',), 'items': (), 'statuses': ()}
        def dex(root):
            seen['dex'] = root
            return mock.Mock(species_info=lambda s: None, move_info=lambda m: None)
        with mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=entities), \
                mock.patch.object(randbat_vocab, 'load_showdown_dex_cached', side_effect=dex):
            groups = randbat_vocab.gen3_randbat_category_strings('/mechanics', sets_root='/sets')
        self.assertEqual(seen, {'sets': '/sets', 'dex': '/mechanics'})
        self.assertIn('belief:possible_move:psybeam', groups['belief_move'])


class LoadBoundaryTests(unittest.TestCase):
    """``load`` takes from a build exactly the record's keys, of the record's types, and returns only a vocabulary whose
    lookup it has rebuilt (here with a stand-in build whose identities are the record's, so no checkout is needed)."""
    def setUp(self):
        record = set_source.LINEAGES[DEC]._asdict()
        record.pop('lineage')
        self.identities = record
        with mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=_fake_entities), \
                mock.patch.object(randbat_vocab, 'load_showdown_dex_cached', side_effect=_fake_dex):
            vocabulary = set_source.category_vocabulary('/sets', '/mechanics')
        self.parts = dict(world=mock.Mock(), generator_weights=mock.Mock(), category_vocabulary=vocabulary,
                          label_vocabulary=mock.Mock(), k1_tables=None, coverage={})

    def load(self, identities, parts=None, k1_tables=True):
        with mock.patch.object(set_source, 'measure', return_value=(identities, parts or self.parts)):
            return set_source.load(DEC, set_source_root='/dec', mechanics_root='/pin', k1_tables=k1_tables)

    def test_the_records_own_keys_and_values_pass(self):
        tables = self.load(self.identities)
        self.assertIs(tables.lineage, set_source.LINEAGES[DEC])
        self.load({k: v for k, v in self.identities.items() if k != 'k1_tables_sha256'}, k1_tables=False)

    def test_a_builder_result_missing_a_key_or_with_another_is_refused(self):
        cases = {'source_payload_sha256 missing': {k: v for k, v in self.identities.items() if k != 'source_payload_sha256'},
                 'pin missing': {k: v for k, v in self.identities.items() if k != 'pin'},
                 'k1 tables missing': {k: v for k, v in self.identities.items() if k != 'k1_tables_sha256'},
                 'an extra key': dict(self.identities, lineage='randbat-24c80eef-1'),
                 'empty': {}}
        for label, changed in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(SetSourceError) as caught:
                    self.load(changed)
                self.assertIn("the rebuilt identities are not the record's keys", str(caught.exception))
        with self.assertRaises(SetSourceError) as caught:
            self.load(self.identities, k1_tables=False)
        self.assertIn("extra ['k1_tables_sha256']", str(caught.exception))

    def test_a_value_of_another_type_is_refused(self):
        for label, value in (('a bool size', True), ('a str size', '917'), ('a float size', 917.0)):
            with self.subTest(label=label):
                with self.assertRaises(SetSourceError) as caught:
                    self.load(dict(self.identities, category_vocab_size=value))
                self.assertIn('the rebuilt category_vocab_size is a', str(caught.exception))
        with self.assertRaises(SetSourceError) as caught:
            self.load(dict(self.identities, source_payload_sha256=b'1e84'))
        self.assertIn('the rebuilt source_payload_sha256 is a bytes', str(caught.exception))

    def test_an_empty_value_is_refused(self):
        with self.assertRaises(SetSourceError) as caught:
            self.load(dict(self.identities, source_payload_sha256=''))
        self.assertIn("the rebuilt source_payload_sha256 is not the registered lineage's", str(caught.exception))

    def test_a_built_vocabulary_whose_lookup_drifted_is_refused(self):
        from pokezero.category_vocab import copy_category_vocabulary
        drifted = copy_category_vocabulary(self.parts['category_vocabulary'])
        drifted._index['belief:possible_move:surf'] = drifted._index['belief:possible_move:psybeam']
        with self.assertRaises(SetSourceError) as caught:
            self.load(self.identities, dict(self.parts, category_vocabulary=drifted))
        self.assertIn('lookup is not the one its rows and aliases define', str(caught.exception))


class CoverageTests(unittest.TestCase):
    """Every species, move, ability and item of every variant needs an ENUMERATED row of its own family, distinct per
    value: a spare-bucket id (nonzero, but shared and hashed) does not count."""
    TOKENS = ('species:Pikachu', 'species:Raichu', 'move:thunderbolt', 'move:surf', 'belief:possible_move:thunderbolt',
              'belief:possible_move:surf', 'belief:possible_ability:static', 'belief:possible_item:leftovers',
              'belief:possible_item:choiceband')

    @staticmethod
    def source(*variants):
        universes = {}
        for species, moves, ability, item in variants:
            variant = mock.Mock(species=species, moves=moves, ability=ability, item=item)
            universes.setdefault(species, mock.Mock(variants=[])).variants.append(variant)
        return mock.Mock(universes=universes)

    @staticmethod
    def dex():
        names = {'pikachu': 'Pikachu', 'raichu': 'Raichu'}
        return mock.Mock(species_info=lambda s: _named(names[s]))

    def coverage(self, tokens=TOKENS, aliases=None, variants=None):
        from pokezero.category_vocab import CategoryVocabulary
        variants = variants or [('pikachu', ('thunderbolt', 'surf'), 'Static', 'Leftovers'),
                                ('raichu', ('thunderbolt',), 'Static', 'Choice Band')]
        return set_source.variant_coverage(self.source(*variants), CategoryVocabulary(tokens, 16, aliases or {}), self.dex())

    def test_a_complete_vocabulary_passes(self):
        report = self.coverage()
        self.assertEqual(report['problems'], [])
        self.assertEqual(report['variants'], 2)
        self.assertEqual(report['values'], {'species:': 2, 'move:': 2, 'belief:possible_move:': 2,
                                            'belief:possible_ability:': 1, 'belief:possible_item:': 2})

    def test_a_missing_value_is_a_problem_even_though_encode_gives_a_spare_row(self):
        from pokezero.category_vocab import CategoryVocabulary
        tokens = tuple(t for t in self.TOKENS if t != 'belief:possible_item:choiceband')
        self.assertGreater(CategoryVocabulary(tokens, 16).encode('belief:possible_item:choiceband'), 0)
        self.assertEqual(self.coverage(tokens)['problems'], ['belief:possible_item:choiceband: no enumerated row'])

    def test_a_value_aliased_onto_another_family_or_another_value_is_a_problem(self):
        tokens = tuple(t for t in self.TOKENS if t != 'belief:possible_item:choiceband')
        wrong_family = self.coverage(tokens, aliases={'belief:possible_item:choiceband': 'move:surf'})['problems']
        self.assertEqual(len(wrong_family), 1)
        self.assertIn("not of family 'belief:possible_item:'", wrong_family[0])
        shared = self.coverage(tokens, aliases={'belief:possible_item:choiceband': 'belief:possible_item:leftovers'})
        self.assertEqual(len(shared['problems']), 1)
        self.assertIn('is shared with', shared['problems'][0])

    def test_require_coverage_refuses_by_name(self):
        from pokezero.category_vocab import CategoryVocabulary
        tokens = tuple(t for t in self.TOKENS if t != 'move:surf')
        source = self.source(('pikachu', ('surf',), 'Static', 'Leftovers'))
        with self.assertRaises(SetSourceError) as caught:
            set_source.require_coverage(source, CategoryVocabulary(tokens, 16), self.dex(), pin=DEC)
        self.assertIn(f"set source '{DEC}': 1 variant values lack their own enumerated row", str(caught.exception))
        self.assertIn('move:surf: no enumerated row', str(caught.exception))


def _named(name):
    info = mock.Mock()
    info.name = name
    return info


@unittest.skipUnless(ROOT, 'needs a built Showdown checkout at the default pin (POKEZERO_SHOWDOWN_ROOT)')
class DefaultSourceTests(unittest.TestCase):
    def test_the_copied_payload_digest_is_2085s_for_a_fresh_april_load(self):
        from pokezero.randbat import Gen3RandbatSource
        source = Gen3RandbatSource.from_showdown_root(ROOT, use_cache=False)
        self.assertEqual(set_source.source_payload_sha256(source), APRIL_PAYLOAD_SHA256)

    def test_the_same_root_as_set_list_builds_the_champions_rows(self):
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        vocabulary = set_source.category_vocabulary(ROOT, ROOT)
        tokens_sha, _, size = set_source.vocabulary_identities(vocabulary)
        self.assertEqual((tokens_sha, size), (CHAMPION_CONTRACT['category_vocab_sha256'],
                                              CHAMPION_CONTRACT['categorical_vocab_size']))
        cached = randbat_vocab.gen3_category_vocabulary(ROOT, **dict(set_source.VOCABULARY_RECIPE))
        self.assertIsNot(vocabulary, cached)
        self.assertEqual((vocabulary.tokens, vocabulary.oov_buckets, dict(vocabulary.aliases), vocabulary._index),
                         (cached.tokens, cached.oov_buckets, dict(cached.aliases), cached._index))

    def test_the_default_pin_cannot_be_measured_as_a_declared_source(self):
        with self.assertRaises(SetSourceError) as caught:
            set_source.measure('pinned', set_source_root=ROOT, mechanics_root=ROOT)
        self.assertIn("'pinned' is never declared", str(caught.exception))


@unittest.skipUnless(ROOT and DEC_ROOT, 'needs built checkouts of the default pin (POKEZERO_SHOWDOWN_ROOT) and of '
                     'sets-24c80eef (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class DecemberLineageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Built once, without comparing. A builder that refuses (for example the coverage requirement) or breaks is
        # recorded here and fails every test of the class by assertion (setUp), not as an error of this setup.
        cls.build_error = None
        try:
            cls.built = set_source.measure(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT, k1_tables=True)
            cls.identities, cls.parts = cls.built
        except Exception as error:   # noqa: BLE001 - reported by setUp as a failure
            cls.build_error = f'{type(error).__name__}: {error}'

    def setUp(self):
        if self.build_error is not None:
            self.fail(f'the December build refused or broke: {self.build_error}')

    def test_every_rebuilt_table_is_the_registered_lineages(self):
        record = set_source.LINEAGES[DEC]._asdict()
        record.pop('lineage')
        self.assertEqual(self.identities, record)

    def test_every_value_of_every_variant_has_its_own_enumerated_row(self):
        coverage = self.parts['coverage']
        self.assertEqual(coverage['problems'], [])
        self.assertEqual(coverage['variants'], 1586)
        self.assertEqual(coverage['variants'], sum(len(u.variants) for u in self.parts['world'].source.universes.values()))
        self.assertEqual(coverage['values']['species:'], len(self.parts['world'].source.universes))
        # Recomputed here from the vocabulary's own encode, on a copy (encode records unknown strings on the object it is
        # called on), with the encoder's id form of each name: never padding, never a spare row.
        from pokezero.category_vocab import copy_category_vocabulary
        from pokezero.randbat_vocab import _normalize_identifier as ident
        vocabulary = copy_category_vocabulary(self.parts['category_vocabulary'])
        for universe in self.parts['world'].source.universes.values():
            for variant in universe.variants:
                for token in ([f'belief:possible_move:{ident(m)}' for m in variant.moves]
                              + [f'move:{ident(m)}' for m in variant.moves]
                              + [f'belief:possible_ability:{ident(variant.ability)}',
                                 f'belief:possible_item:{ident(variant.item)}']):
                    self.assertTrue(1 <= vocabulary.encode(token) <= len(vocabulary.tokens), token)
        self.assertEqual(vocabulary.observed_oov_tokens, frozenset())
        set_source.checked_lookup(self.parts['category_vocabulary'])   # the shared build is untouched

    def test_load_accepts_the_registered_lineage(self):
        with mock.patch.object(set_source, 'measure', return_value=self.built):
            tables = set_source.load(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT, k1_tables=True)
        self.assertEqual((tables.name, tables.lineage), (DEC, set_source.LINEAGES[DEC]))

    def test_december_moves_are_base_rows_label_classes_and_calculator_rows(self):
        from pokezero import damage_calc
        from pokezero.dex import load_showdown_dex_cached
        vocabulary, labels = self.parts['category_vocabulary'], self.parts['label_vocabulary']
        for move in ('psybeam', 'hiddenpowerwater'):
            with self.subTest(move=move):
                row = vocabulary.encode(f'move:{move}')
                self.assertTrue(1 <= row <= len(vocabulary.tokens), 'an enumerated base row, not a spare row')
                self.assertTrue(1 <= vocabulary.encode(f'belief:possible_move:{move}') <= len(vocabulary.tokens))
        self.assertIn('MOVE:psybeam', labels.opponent_classes)
        tables, _ = damage_calc.build_tables(vocabulary.tokens, load_showdown_dex_cached(ROOT), rows=vocabulary.size)
        for move in ('psybeam', 'hiddenpowerwater'):
            row = vocabulary.encode(f'move:{move}')
            with self.subTest(move=move):
                self.assertTrue(bool(tables['mv_valid'][row]) and bool(tables['mv_computed'][row]))
        self.assertEqual(int(tables['mv_hp_type'][vocabulary.encode('move:hiddenpowerwater')]),
                         damage_calc.TY['water'])

    def test_a_changed_record_field_refuses_by_name(self):
        record = set_source.LINEAGES[DEC]
        built = self.built
        for field in ('source_rows_sha256', 'source_payload_sha256', 'category_vocabulary_sha256',
                      'category_vocabulary_binding', 'label_vocabulary_sha256', 'k1_tables_sha256'):
            changed = record._replace(**{field: '0' * 64})
            with self.subTest(field=field), mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: changed})), \
                    mock.patch.object(set_source, 'measure', return_value=built):
                with self.assertRaises(SetSourceError) as caught:
                    set_source.load(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT, k1_tables=True)
                self.assertIn(f"set source '{DEC}': the rebuilt {field} is not the registered lineage's",
                              str(caught.exception))

    def test_the_mechanics_checkout_cannot_stand_in_for_the_set_source(self):
        from pokezero.search_tables import SearchTableError
        with self.assertRaises(SearchTableError) as caught:
            set_source.load(DEC, set_source_root=ROOT, mechanics_root=ROOT)
        self.assertIn(f'search-table pin {DEC}', str(caught.exception))

    def test_the_written_files_are_the_lineages(self):
        import hashlib
        from scripts import set_source_tables
        with tempfile.TemporaryDirectory() as out:
            with mock.patch('builtins.print'):
                set_source_tables.main(['write', DEC, '--set-source-root', DEC_ROOT, '--mechanics-root', ROOT,
                                        '--out-dir', out])
            k1 = json.loads(Path(out, 'k1-tables.json').read_text())
            document = json.loads(Path(out, 'category-vocabulary.json').read_text())
        self.assertEqual(k1['sha256'], set_source.LINEAGES[DEC].k1_tables_sha256)
        self.assertEqual((k1['source_hash'], document['source_hash']), (set_source.LINEAGES[DEC].source_hash,) * 2)
        self.assertEqual(set_source.read_declaration(document), (DEC, set_source.LINEAGES[DEC].sha256))
        self.assertEqual(document['category_vocab_sha256'], set_source.LINEAGES[DEC].category_vocabulary_sha256)


if __name__ == '__main__':
    unittest.main()
