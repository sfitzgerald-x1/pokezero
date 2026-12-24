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
import dataclasses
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
    def test_only_the_shared_april_categories_are_exempt_from_declaration(self):
        march = set_source.lineage('sets-1d8968ac')
        self.assertEqual(march.source_hash, '1e3baa80793bc383')
        self.assertIsNone(set_source.name_of_category_vocabulary(march.category_vocabulary_sha256))
        self.assertIsNone(set_source.name_of_category_binding(march.category_vocabulary_binding))
        for name, record in set_source.LINEAGES.items():
            with self.subTest(pin=name):
                self.assertEqual(set_source.name_of_source_hash(record.source_hash), name)
                if name != march.pin:
                    # Months can share a vocabulary, so any matching pin triggers refusal.
                    self.assertIsNotNone(set_source.name_of_category_vocabulary(record.category_vocabulary_sha256))
                    self.assertIsNotNone(set_source.name_of_category_binding(record.category_vocabulary_binding))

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

    def test_a_str_like_name_is_refused_by_type_before_it_is_compared(self):
        class Hostile(str):
            def __eq__(self, other):
                raise RuntimeError('compared')

            def __ne__(self, other):
                raise RuntimeError('compared')

            __hash__ = str.__hash__

        class Equal(str):
            pass

        for value in (Hostile(DEC), Hostile('pinned'), Equal(DEC)):
            for call in (set_source.lineage, set_source.check, set_source.run_declaration):
                with self.subTest(value=type(value).__name__, text=str.__str__(value), call=call.__name__):
                    with self.assertRaises(SetSourceError) as caught:
                        call(value)
                    self.assertIn(f'no declarable lineage for a {type(value).__name__}', str(caught.exception))
        with self.assertRaises(SetSourceError):
            set_source.read_declaration({'set_source': Hostile(DEC), 'set_source_sha256': set_source.LINEAGES[DEC].sha256})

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
            # Another VALID value of each field (the record refuses invalid ones): +1 for the size, another lowercase hex
            # digit first for a digest, a suffix for a name.
            if type(value) is int:
                changed = value + 1
            elif field in set_source.HEX_FIELDS:
                changed = ('1' if value[0] != '1' else '2') + value[1:]
            else:
                changed = value + 'x'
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
            'a negative size': self.record._replace(category_vocab_size=-917),
            'a zero size': self.record._replace(category_vocab_size=0),
            'an empty digest': self.record._replace(source_payload_sha256=''),
            'an upper-case digest': self.record._replace(pin_sha256=DECEMBER_RECORD['pin_sha256'].upper()),
            'a digest of another length': self.record._replace(source_hash=DECEMBER_RECORD['source_hash'] + '0'),
            'an empty lineage name': self.record._replace(lineage=''),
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

    def test_a_pin_without_a_search_table_pin_refuses_as_a_set_source_error(self):
        unregistered = self.record._replace(pin='sets-00000000')
        with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({'sets-00000000': unregistered})):
            with self.assertRaises(Exception) as caught:   # any exception, then checked: a refusal, not another error
                set_source.set_generator('sets-00000000')
        self.assertIs(type(caught.exception), SetSourceError)
        self.assertIn("set source 'sets-00000000': no search-table pin", str(caught.exception))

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


def _synthetic_vocabulary():
    with mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=_fake_entities), \
            mock.patch.object(set_source, '_fresh_dex', side_effect=_fake_dex):
        return set_source.category_vocabulary('/sets', '/mechanics')


def _row_one(vocabulary):
    """The lookup key of row 1 (the value a bool True equals)."""
    return next(key for key, row in vocabulary._index.items() if row == 1 and type(row) is int)


def _k1_payload(source_hash, prior_sha256=None):
    """A structurally complete K1 class-table payload (species rows with contents) and its digest, computed here by the
    rule of set_posterior_tables.build (canonical JSON of every key but sha256). Its prior digest is the December
    record's unless another is given."""
    prior = DECEMBER_RECORD['k1_prior_sha256'] if prior_sha256 is None else prior_sha256
    payload = dict(schema='unit-k1', law_spec={'law': 3}, source_hash=source_hash, prior_sha256=prior,
                   declared={'Cd': 8}, maxima={'Cd': 2},
                   species={'pikachu': dict(variant_ids=['pikachu-0', 'pikachu-1'], p1=['1/2', '1/2'], level=[86, 86]),
                            'raichu': dict(variant_ids=['raichu-0'], p1=['1/1'], level=[84])})
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return payload


class LineageFileTests(unittest.TestCase):
    """vocabulary_document and lineage_files take a pin name and checkout roots, never tables: they call load themselves
    and serialise what it has just built, RECOMPUTING each document's identities from its content (an embedded digest
    is a claim, never the check). Here load is replaced by a stand-in that hands back a structurally complete carrier (a
    real category vocabulary, generator weights, a K1 payload with contents) whose CONTENT is then altered while every
    embedded digest is kept, part by part."""
    def setUp(self):
        from types import SimpleNamespace as NS
        self.vocabulary = _synthetic_vocabulary()
        tokens_sha, binding, size = set_source.vocabulary_identities(self.vocabulary)
        self.k1 = _k1_payload(DECEMBER_RECORD['source_hash'])
        self.record = set_source.SetSourceLineage(**dict(DECEMBER_RECORD, category_vocabulary_sha256=tokens_sha,
                                                         category_vocabulary_binding=binding, category_vocab_size=size,
                                                         k1_tables_sha256=self.k1['sha256']))
        self.carrier = set_source.SetSourceTables(
            lineage=self.record, world=NS(source=NS(metadata=NS(source_hash=DECEMBER_RECORD['source_hash']))),
            generator_weights=NS(species={'pikachu': NS(variant_ids=('pikachu-0', 'pikachu-1'))}),
            category_vocabulary=self.vocabulary, label_vocabulary=NS(sha256=DECEMBER_RECORD['label_vocabulary_sha256']),
            k1_tables=MappingProxyType(dict(self.k1)))
        patcher = mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: self.record}))
        patcher.start()
        self.addCleanup(patcher.stop)

    def files(self, carrier):
        with mock.patch.object(set_source, 'load', return_value=carrier) as load:
            documents = set_source.lineage_files(DEC, set_source_root='/dec', mechanics_root='/pin')
        load.assert_called_once_with(DEC, set_source_root='/dec', mechanics_root='/pin', k1_tables=True)
        return documents

    def refused(self, carrier, message):
        with self.assertRaises(Exception) as caught:   # any exception, then checked: a refusal, not another error
            self.files(carrier)
        self.assertIs(type(caught.exception), SetSourceError)
        self.assertIn(message, str(caught.exception))

    def test_no_public_function_takes_tables(self):
        for function in (set_source.vocabulary_document, set_source.lineage_files):
            with self.subTest(function=function.__name__):
                self.assertEqual(list(inspect.signature(function).parameters), ['name', 'set_source_root', 'mechanics_root'])
        self.assertFalse(hasattr(set_source, 'checked_tables'))
        self.assertFalse(hasattr(set_source, 'registered_pin'))

    def test_the_complete_carrier_gives_the_registered_documents(self):
        documents = self.files(self.carrier)
        self.assertEqual(sorted(documents), ['category-vocabulary.json', 'k1-tables.json'])
        vocabulary = documents['category-vocabulary.json']
        self.assertEqual(set_source.read_declaration(vocabulary), (DEC, self.record.sha256))
        self.assertEqual((vocabulary['tokens'], vocabulary['source_hash']), (list(self.vocabulary.tokens), DECEMBER_RECORD['source_hash']))
        self.assertEqual(documents['k1-tables.json'], self.k1)
        with mock.patch.object(set_source, 'load', return_value=self.carrier) as load:
            self.assertEqual(set_source.vocabulary_document(DEC, set_source_root='/dec', mechanics_root='/pin'), vocabulary)
        load.assert_called_once_with(DEC, set_source_root='/dec', mechanics_root='/pin')

    def test_k1_content_altered_under_its_digest_is_refused(self):
        from collections import UserString
        import dataclasses
        k1 = self.k1
        def without(key):
            return {k: v for k, v in k1.items() if k != key}
        cases = {
            'only the digest': {'sha256': k1['sha256']},
            'species emptied': dict(k1, species={}),
            'a species row changed': dict(k1, species=dict(k1['species'], raichu=dict(k1['species']['raichu'], p1=['0/1']))),
            'a species removed': dict(k1, species={'pikachu': k1['species']['pikachu']}),
            'the prior digest changed': dict(k1, prior_sha256='f' * 64),
            'the maxima removed': without('maxima'),
            'another source hash': dict(k1, source_hash='f5a5265143d423af'),
            'the digest as a str-like': dict(k1, sha256=UserString(k1['sha256'])),
            'no K1 tables': None,
            'not a mapping': tuple(k1.items()),
        }
        for label, k1_tables in cases.items():
            with self.subTest(case=label):
                self.refused(dataclasses.replace(self.carrier, k1_tables=k1_tables), 'K1 class tables')

    def test_a_record_whose_k1_digest_names_another_sources_tables_is_refused(self):
        import dataclasses
        april = _k1_payload('f5a5265143d423af')   # internally consistent K1 tables of another source
        record = self.record._replace(k1_tables_sha256=april['sha256'])
        with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: record})):
            carrier = dataclasses.replace(self.carrier, lineage=record, k1_tables=MappingProxyType(dict(april)))
            self.refused(carrier, "the K1 class tables' source or prior is not the lineage's")

    def test_vocabulary_content_altered_is_refused(self):
        import dataclasses
        from pokezero.category_vocab import CategoryVocabulary, copy_category_vocabulary
        drifted = copy_category_vocabulary(self.vocabulary)
        drifted._index['belief:possible_move:surf'] = drifted._index['belief:possible_move:psybeam']
        bool_row = copy_category_vocabulary(self.vocabulary)
        bool_row._index[_row_one(bool_row)] = True   # row 1 as a bool: equal to 1 under ==, so only an exact type check sees it
        other_rows = CategoryVocabulary(self.vocabulary.tokens[:-1], 16, dict(self.vocabulary.aliases))
        for label, vocabulary, message in (('a drifted lookup', drifted, 'lookup is not the one'),
                                           ('a bool row', bool_row, 'lookup is not the one'),
                                           ('other rows', other_rows, "the category vocabulary is not the lineage's")):
            with self.subTest(case=label):
                self.refused(dataclasses.replace(self.carrier, category_vocabulary=vocabulary), message)


class AdversaryTests(unittest.TestCase):
    """WORKER-RULES validator rules 7 and 8, by construction. PUBLIC classifies EVERY public callable of the module
    explicitly, with its exact parameter names (no name or annotation heuristic): a callable missing from it, or a
    changed signature, fails the test. Every taker is then fed every malformed generator of its kind and must raise
    SetSourceError: never another exception type, never a returned value."""

    # name -> (kind, parameter names, note). Kinds: 'name' takes a declarable pin name; 'document' takes a declaration
    # document (and a name); 'manifest' a bank manifest and a name; 'vocabulary' validates a category vocabulary;
    # 'record' is a record or carrier type; 'content' computes from what it is given and claims no registered identity
    # (exempt from the generators, with the reason); 'builder' builds from checkout roots only.
    PUBLIC = {
        'SetSourceError': ('content', ('args',), 'the refusal type'),
        'SetSourceLineage': ('record', tuple(DECEMBER_RECORD), 'its own methods are fed every malformed record below'),
        'SetSourceTables': ('record', ('lineage', 'world', 'generator_weights', 'category_vocabulary', 'label_vocabulary',
                                       'k1_tables', 'source_label_vocabulary'),
                            'a carrier with no methods; no public function accepts one'),
        'check_registry': ('registry', (), 'takes nothing: reads the registered lineages and pins'),
        'describe': ('content', ('name',), 'a label for refusal messages'),
        'lineage': ('name', ('name',), ''),
        'check': ('name', ('value', 'context'), ''),
        'run_declaration': ('name', ('name',), ''),
        'write_declaration': ('document', ('document', 'name'), ''),
        'read_declaration': ('document', ('document', 'context'), ''),
        'require_equal': ('name', ('recorded', 'expected', 'context'), ''),
        'law_inputs': ('name', ('name',), ''),
        'name_of_source_hash': ('hash', ('source_hash',), ''),
        'name_of_label_vocabulary': ('hash', ('label_vocabulary_sha256',), ''),
        'name_of_category_vocabulary': ('hash', ('category_vocabulary_sha256',), ''),
        'name_of_category_binding': ('hash', ('category_vocabulary_binding',), ''),
        'declared_prior_inputs': ('source', ('source',), ''),
        'runtime_declaration': ('runtime', ('runtime', 'context'), ''),
        'source_payload': ('content', ('source',), 'the payload of the source it is given'),
        'source_payload_sha256': ('content', ('source',), 'the digest of that payload'),
        'load_source': ('name', ('name', 'set_source_root'), ''),
        'category_vocabulary': ('builder', ('set_source_root', 'mechanics_root', 'dex'),
                                'builds from roots (and the verified checkout dex when given); returns checked_lookup'),
        'expected_lookup': ('content', ('tokens', 'aliases'), 'the lookup rows and aliases define'),
        'checked_lookup': ('vocabulary', ('vocabulary',), ''),
        'variant_coverage': ('content', ('source', 'vocabulary', 'dex'), 'a report; its caller refuses on problems'),
        'require_coverage': ('content', ('source', 'vocabulary', 'dex', 'pin'), 'refuses on problems in what it is given'),
        'label_vocabulary': ('content', ('source', 'expected_source_hash'), 'built from the source it is given'),
        'vocabulary_identities': ('vocabulary', ('vocabulary',), ''),
        'measure': ('name', ('pin_name', 'set_source_root', 'mechanics_root', 'k1_tables', 'dex', 'node'), ''),
        'load': ('name', ('name', 'set_source_root', 'mechanics_root', 'k1_tables', 'dex', 'node', 'shared_vocabulary'), ''),
        'check_k1_tables': ('name', ('name', 'k1_tables', 'context'),
                            'names in: the record is looked up by name; the tables are checked by content against it'),
        'vocabulary_document': ('name', ('name', 'set_source_root', 'mechanics_root'), ''),
        'lineage_files': ('name', ('name', 'set_source_root', 'mechanics_root'), ''),
        'set_generator': ('name', ('name',), ''),
        'set_generator_sha256': ('content', ('value',), 'the digest of the object it is given'),
        'check_bank_generator': ('manifest', ('manifest', 'name', 'context'), ''),
    }
    # Every class the module defines, and what == and hash() do for it (a new class fails the test until it is listed).
    CLASS_DUNDERS = {
        'SetSourceError': 'an exception: object identity',
        'SetSourceLineage': 'validated: __eq__, __ne__ and __hash__ check both operands first; a malformed record or another '
                            'tuple-derived value refuses, any other value compares unequal',
        'SetSourceTables': 'eq=False: object identity (nothing compares carriers)',
    }
    # The record's and the carrier's own public attributes besides their fields; tuple's count/index read no identity.
    RECORD_METHODS = {'identity': 'validates self first', 'sha256': 'validates self first (through SetSourceLineage.identity, by name)',
                      'count': "tuple's own; reads no identity", 'index': "tuple's own; reads no identity"}
    # (callable, generator) pairs that need not refuse, and why.
    ALLOWED = {('identity', 'substituted'): 'a well-formed record with other values is a different record, not a '
                                            'malformed one; registered digests come from lineage(name)',
               ('sha256', 'substituted'): 'as identity'}

    def assert_refused(self, label, call):
        with self.subTest(case=label):
            try:
                value = call()
            except SetSourceError:
                return
            except Exception as error:   # noqa: BLE001 - the point of the test
                self.fail(f'{label}: raised {type(error).__name__}, not SetSourceError: {error}')
            self.fail(f'{label}: returned {value!r} instead of refusing')

    def test_every_public_callable_is_classified_with_its_exact_parameters(self):
        found = {name: value for name, value in vars(set_source).items()
                 if not name.startswith('_') and callable(value) and getattr(value, '__module__', None) == set_source.__name__}
        self.assertEqual(sorted(found), sorted(self.PUBLIC))
        for name, value in found.items():
            if inspect.isclass(value) and issubclass(value, Exception):
                continue
            with self.subTest(callable=name):
                parameters = tuple(inspect.signature(value).parameters)
                self.assertEqual(parameters, self.PUBLIC[name][1])
        classes = {n for n, v in found.items() if inspect.isclass(v)}
        self.assertEqual(classes, set(self.CLASS_DUNDERS))
        lineage_class = set_source.SetSourceLineage
        for dunder in ('__eq__', '__ne__', '__hash__'):
            with self.subTest(dunder=dunder):
                self.assertIn(dunder, vars(lineage_class))   # defined by the record itself, not inherited from tuple
        self.assertIs(set_source.SetSourceTables.__eq__, object.__eq__)
        self.assertIs(set_source.SetSourceTables.__hash__, object.__hash__)
        record_public = {n for n in dir(set_source.SetSourceLineage) if not n.startswith('_')} - set(DECEMBER_RECORD)
        self.assertEqual(record_public, set(self.RECORD_METHODS))
        carrier_public = {n for n in dir(set_source.SetSourceTables) if not n.startswith('_')} - set(self.PUBLIC['SetSourceTables'][1])
        self.assertEqual(carrier_public, set())

    def names(self):
        from collections import UserString
        return {'a str-like name': UserString(DEC), 'bytes': DEC.encode(), 'the default': 'pinned',
                'an unregistered name': 'sets-00000000', 'an int': 3, 'a bool': True, 'a list': [DEC], 'empty': ''}

    def test_every_name_taker_refuses_every_malformed_name_before_any_checkout(self):
        roots = dict(set_source_root='/nonexistent/dec', mechanics_root='/nonexistent/pin')
        takers = {'lineage': set_source.lineage, 'check': set_source.check, 'run_declaration': set_source.run_declaration,
                  'require_equal (recorded)': lambda n: set_source.require_equal(n, None, context='unit'),
                  'require_equal (expected)': lambda n: set_source.require_equal(None, n, context='unit'),
                  'load_source': lambda n: set_source.load_source(n, '/nonexistent/dec'),
                  'measure': lambda n: set_source.measure(n, **roots), 'load': lambda n: set_source.load(n, **roots),
                  'vocabulary_document': lambda n: set_source.vocabulary_document(n, **roots),
                  'lineage_files': lambda n: set_source.lineage_files(n, **roots),
                  'set_generator': set_source.set_generator,
                  'law_inputs': set_source.law_inputs,
                  'write_declaration': lambda n: set_source.write_declaration({}, n),
                  'check_bank_generator': lambda n: set_source.check_bank_generator({}, n),
                  'check_k1_tables': lambda n: set_source.check_k1_tables(n, {})}
        self.assertEqual({k.split(' ')[0] for k in takers}, {n for n, (kind, _, _) in self.PUBLIC.items()
                                                            if kind in ('name',)} | {'write_declaration', 'check_bank_generator'})
        for label, name in self.names().items():
            for taker, call in takers.items():
                if taker == 'measure' and label == 'an unregistered name':
                    continue   # measure authors a lineage for any registered search-table pin; covered below
                self.assert_refused(f'{taker} <- {label}', lambda: call(name))
        self.assert_refused('measure <- an unregistered search-table pin', lambda: set_source.measure('sets-00000000', **roots))

    def test_every_document_taker_refuses_every_malformed_document(self):
        from collections import UserString
        digest = set_source.LINEAGES[DEC].sha256
        documents = {'a list': [DEC], 'a name without its digest': {'set_source': DEC},
                     'a digest without its name': {'set_source_sha256': digest},
                     'a str-like digest': {'set_source': DEC, 'set_source_sha256': UserString(digest)},
                     'a str-like name': {'set_source': UserString(DEC), 'set_source_sha256': digest},
                     'an upper-case digest': {'set_source': DEC, 'set_source_sha256': digest.upper()},
                     'a None name': {'set_source': None, 'set_source_sha256': digest},
                     'the default named': {'set_source': 'pinned', 'set_source_sha256': digest}}
        for label, document in documents.items():
            self.assert_refused(f'read_declaration <- {label}', lambda: set_source.read_declaration(document))
            if isinstance(document, dict):
                self.assert_refused(f'write_declaration <- {label}', lambda: set_source.write_declaration(dict(document), DEC))
        self.assert_refused('write_declaration <- a read-only mapping',
                            lambda: set_source.write_declaration(MappingProxyType({}), DEC))
        self.assertEqual(set_source.read_declaration({'set_source': DEC, 'set_source_sha256': digest}), (DEC, digest))

    def test_the_manifest_taker_refuses_every_malformed_manifest(self):
        from collections import UserString
        obj = set_source.set_generator(DEC)
        digest = set_source.set_generator_sha256(obj)
        manifests = {'a str-like value': {'set_generator': dict(obj, executed_sha256=UserString(obj['executed_sha256'])), 'set_generator_sha256': digest},
                     'a str-like digest': {'set_generator': dict(obj), 'set_generator_sha256': UserString(digest)},
                     'a read-only object': {'set_generator': MappingProxyType(dict(obj)), 'set_generator_sha256': digest},
                     'no digest': {'set_generator': dict(obj)}, 'no object': {'set_generator_sha256': digest},
                     'an extra key': {'set_generator': dict(obj, extra='x'), 'set_generator_sha256': digest},
                     'a value changed under its digest': {'set_generator': dict(obj, seed_domain='other'), 'set_generator_sha256': digest},
                     'not a mapping': [obj, digest]}
        for label, manifest in manifests.items():
            self.assert_refused(f'check_bank_generator <- {label}', lambda: set_source.check_bank_generator(manifest, DEC))
        set_source.check_bank_generator({'set_generator': dict(obj), 'set_generator_sha256': digest}, DEC)

    def test_the_hash_takers_refuse_a_str_like_or_non_str_hash(self):
        from collections import UserString
        record = set_source.LINEAGES[DEC]
        for name, value in (('name_of_source_hash', record.source_hash), ('name_of_label_vocabulary', record.label_vocabulary_sha256),
                            ('name_of_category_vocabulary', record.category_vocabulary_sha256),
                            ('name_of_category_binding', record.category_vocabulary_binding)):
            call = getattr(set_source, name)
            for label, bad in (('a str-like', UserString(value)), ('bytes', value.encode()), ('an int', 3), ('None', None)):
                self.assert_refused(f'{name} <- {label}', lambda: call(bad))
            self.assertEqual(call(value), DEC)
            self.assertIsNone(call('0' * len(value)))

    def test_the_source_taker_checks_content_not_the_embedded_hash(self):
        from collections import UserString
        from types import SimpleNamespace as NS
        record = set_source.LINEAGES[DEC]
        @dataclasses.dataclass(frozen=True)
        class Meta:
            source_hash: str
            format_id: str = 'gen3randombattle'
        @dataclasses.dataclass(frozen=True)
        class Source:
            metadata: Meta
            universes: dict
            move_metadata: dict
            species_metadata: dict
        sources = {'December hash, other content': Source(Meta(record.source_hash), {'pikachu': {'level': 86}}, {}, {}),
                   'December hash, empty content': Source(Meta(record.source_hash), {}, {}, {}),
                   'December hash, unreadable content': NS(metadata=NS(source_hash=record.source_hash))}
        for label, source in sources.items():
            self.assert_refused(f'declared_prior_inputs <- {label}', lambda: set_source.declared_prior_inputs(source))
        # A source that does not name a declared pin by an exact str hash is not a declared source: the default path
        # (k1_prior's own defaults and frozen hash) applies, exactly as before this change.
        for label, source in (('a str-like hash', NS(metadata=NS(source_hash=UserString(record.source_hash)))),
                              ('no metadata', NS()), ("April's hash", NS(metadata=NS(source_hash='f5a5265143d423af')))):
            with self.subTest(case=label):
                self.assertIsNone(set_source.declared_prior_inputs(source))

    def test_a_source_changed_in_place_after_admission_is_refused(self):
        from types import MappingProxyType
        @dataclasses.dataclass(frozen=True)
        class Meta:
            source_hash: str
            format_id: str = 'gen3randombattle'
        @dataclasses.dataclass(frozen=True)
        class Source:
            metadata: Meta
            universes: dict
            move_metadata: dict
            species_metadata: dict
        record = set_source.LINEAGES[DEC]
        source = Source(Meta(record.source_hash), {'pikachu': {'level': 86}}, {'tackle': {'basePower': 35}}, {})
        admitted = record._replace(source_payload_sha256=set_source.source_payload_sha256(source))
        with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: admitted})), \
                mock.patch('pokezero.generator_weights.generator_weights_from_payload', return_value='weights'):
            self.assertEqual(set_source.declared_prior_inputs(source)[0], 'weights')   # its content is the lineage's
            source.move_metadata['tackle']['basePower'] = 999                          # the same object, changed in place
            with self.assertRaises(SetSourceError) as caught:
                set_source.declared_prior_inputs(source)
        self.assertIn(f"set source '{DEC}': the source carries the lineage's hash but not its content", str(caught.exception))

    def test_the_runtime_taker_refuses_every_malformed_declaration(self):
        from collections import UserString
        runtimes = {'a list': [DEC], 'a str-like name': {'set_source': {'name': UserString(DEC), 'root': '/dec'}},
                    'a str-like root': {'set_source': {'name': DEC, 'root': UserString('/dec')}},
                    'a read-only declaration': {'set_source': MappingProxyType({'name': DEC, 'root': '/dec'})},
                    'an extra key': {'set_source': {'name': DEC, 'root': '/dec', 'extra': 1}},
                    'a relative root': {'set_source': {'name': DEC, 'root': 'dec'}},
                    'the default named': {'set_source': {'name': 'pinned', 'root': '/dec'}},
                    'None': {'set_source': None}}
        for label, runtime in runtimes.items():
            self.assert_refused(f'runtime_declaration <- {label}', lambda: set_source.runtime_declaration(runtime))
        self.assertEqual(set_source.runtime_declaration({'set_source': {'name': DEC, 'root': '/dec'}}), (DEC, '/dec'))
        self.assertEqual(set_source.runtime_declaration({}), (None, None))

    def records(self, good):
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
               'malformed: negative size': lambda: good._replace(category_vocab_size=-1),
               'malformed: zero size': lambda: good._replace(category_vocab_size=0),
               'malformed: empty lineage name': lambda: good._replace(lineage=''),
               'malformed: empty pin name': lambda: good._replace(pin='')}
        for field in good._fields:
            value = getattr(good, field)
            if type(value) is str:
                out[f'malformed: str-like {field}'] = lambda f=field, v=value: good._replace(**{f: UserString(v)})
            else:
                out[f'malformed: bool {field}'] = lambda f=field: good._replace(**{f: True})
        for field, length in set_source.HEX_FIELDS.items():
            value = getattr(good, field)
            out[f'malformed: empty {field}'] = lambda f=field: good._replace(**{f: ''})
            out[f'malformed: upper-case {field}'] = lambda f=field, v=value: good._replace(**{f: v.upper()})
            out[f'malformed: {field} one character longer'] = lambda f=field, v=value: good._replace(**{f: v + '0'})
            out[f'malformed: {field} not hex'] = lambda f=field, v=value: good._replace(**{f: 'g' + v[1:]})
        out['substituted: source hash'] = lambda: good._replace(source_hash='f5a5265143d423af')
        return out

    def test_the_records_own_methods_refuse_every_malformed_record(self):
        good = set_source.LINEAGES[DEC]
        for label, make in self.records(good).items():
            kind = label.split(':')[0]
            for method, call in (('identity', lambda r: r.identity()), ('sha256', lambda r: r.sha256)):
                if (method, kind) in self.ALLOWED:
                    continue
                self.assert_refused(f'{method} <- {label}', lambda: call(make()))
        record = tuple.__new__(set_source.SetSourceLineage, (*good, ['extra']))
        self.assert_refused('sha256 before mutating the extra element', lambda: record.sha256)
        record[-1].append('mutated')
        self.assert_refused('sha256 after mutating the extra element', lambda: record.sha256)
        self.assertEqual(good.identity()['pin'], DEC)

    def test_equality_and_hashing_refuse_every_malformed_record_in_both_directions(self):
        good = set_source.LINEAGES[DEC]
        for label, make in self.records(good).items():
            if label.startswith('substituted'):
                continue   # a well-formed different record: compared normally (unequal), below
            self.assert_refused(f'good == {label}', lambda: good == make())
            self.assert_refused(f'{label} == good', lambda: make() == good)
            self.assert_refused(f'good != {label}', lambda: good != make())
            self.assert_refused(f'hash({label})', lambda: hash(make()))
            self.assert_refused(f'dictionary lookup with {label}', lambda: {good: 'registered'}.get(make()))
        substituted = good._replace(source_hash='f5a5265143d423af')
        self.assertFalse(good == substituted)
        self.assertTrue(good != substituted)
        self.assertTrue(good == set_source.SetSourceLineage(**DECEMBER_RECORD))
        self.assertEqual(hash(good), hash(set_source.SetSourceLineage(**DECEMBER_RECORD)))
        self.assertFalse(good == 'sets-24c80eef')
        self.assert_refused('good == a plain tuple', lambda: good == tuple(good))

    def test_the_dictionary_key_case_of_the_review(self):
        good = set_source.LINEAGES[DEC]
        from collections import UserString
        for label, bad in (('a float size', good._replace(category_vocab_size=917.0)),
                           ('a str-like pin', good._replace(pin=UserString(good.pin)))):
            with self.subTest(case=label):
                self.assert_refused(f'{label}: lookup', lambda: {good: 'registered'}.get(bad))
                self.assert_refused(f'{label}: equality', lambda: good == bad)
                self.assert_refused(f'{label}: reversed equality', lambda: bad == good)
                self.assert_refused(f'{label}: hash', lambda: hash(bad))

    # Rule 9b: every method and property of the record, called through every receiver a caller could hand it.
    RECEIVER_CALLS = {'identity': lambda r: set_source.SetSourceLineage.identity(r),
                      'sha256': lambda r: set_source.SetSourceLineage.sha256.fget(r),
                      '__eq__ (receiver)': lambda r: set_source.SetSourceLineage.__eq__(r, set_source.LINEAGES[DEC]),
                      '__ne__ (receiver)': lambda r: set_source.SetSourceLineage.__ne__(r, set_source.LINEAGES[DEC]),
                      '__eq__ (operand)': lambda r: set_source.SetSourceLineage.__eq__(set_source.LINEAGES[DEC], r),
                      '__ne__ (operand)': lambda r: set_source.SetSourceLineage.__ne__(set_source.LINEAGES[DEC], r),
                      '__hash__': lambda r: set_source.SetSourceLineage.__hash__(r)}

    def test_every_method_refuses_a_foreign_receiver_called_unbound(self):
        good = set_source.LINEAGES[DEC]
        for label, receiver in (('a plain tuple of the fields', tuple(good)), ('None', None),
                                ('a list of the fields', list(good))):
            for method, call in self.RECEIVER_CALLS.items():
                if method.endswith('(operand)') and label != 'a plain tuple of the fields':
                    continue   # a non-tuple operand compares unequal by design (below)
                self.assert_refused(f'{method} <- {label}', lambda: call(receiver))
        # The review's reproductions, spelled out: neither returns False any more.
        self.assert_refused('__ne__(tuple(good), good)', lambda: set_source.SetSourceLineage.__ne__(tuple(good), good))
        self.assert_refused('__ne__(None, None)', lambda: set_source.SetSourceLineage.__ne__(None, None))
        self.assertIs(set_source.SetSourceLineage.__eq__(good, None), False)
        self.assertIs(set_source.SetSourceLineage.__ne__(good, None), True)

    def test_inequality_refuses_every_malformed_record_in_both_directions(self):
        good = set_source.LINEAGES[DEC]
        for label, make in self.records(good).items():
            if label.startswith('substituted'):
                continue
            self.assert_refused(f'good != {label}', lambda: good != make())
            self.assert_refused(f'{label} != good', lambda: make() != good)

    def test_an_overriding_subclass_gets_nothing_through_an_inherited_method(self):
        good = set_source.LINEAGES[DEC]
        registered_identity = dict(DECEMBER_RECORD, vocabulary_recipe={'oov_buckets': 16, 'include_feature_pack_v4': True})

        class Lying(set_source.SetSourceLineage):
            def identity(self):          # returns the registered answer for a malformed record
                return dict(registered_identity)

            def __eq__(self, other):     # claims equality with anything
                return True

            __hash__ = set_source.SetSourceLineage.__hash__

        malformed = Lying(**dict(DECEMBER_RECORD, category_vocab_size=-1))
        lookalike = Lying(**DECEMBER_RECORD)   # every field registered, but not the record's own class
        for label, record in (('a malformed subclass', malformed), ('a well-formed subclass', lookalike)):
            for method, call in self.RECEIVER_CALLS.items():
                self.assert_refused(f'{method} <- {label}', lambda: call(record))
            self.assert_refused(f'inherited sha256 <- {label}', lambda: record.sha256)
            self.assert_refused(f'inherited != <- {label}', lambda: record != good)
            self.assert_refused(f'inherited hash <- {label}', lambda: hash(record))
            self.assert_refused(f'dictionary lookup <- {label}', lambda: {good: 'registered'}.get(record))

    def test_the_payload_refuses_a_non_str_mapping_key(self):
        @dataclasses.dataclass(frozen=True)
        class Meta:
            source_hash: str
        @dataclasses.dataclass(frozen=True)
        class Source:
            metadata: Meta
            universes: dict
            move_metadata: dict
            species_metadata: dict
        clean = Source(Meta('c77b19b6990ed2e5'), {'pikachu': {'level': 86}}, {'1': {'base': 10}}, {'pikachu': {'types': ['Electric']}})
        shadowed = Source(Meta('c77b19b6990ed2e5'), {'pikachu': {'level': 86}}, {1: {'base': 999}, '1': {'base': 10}},
                          {'pikachu': {'types': ['Electric']}})
        set_source.source_payload_sha256(clean)
        self.assert_refused('an int key beside its str form', lambda: set_source.source_payload_sha256(shadowed))
        for label, value in (('a set', {'a'}), ('bytes', b'x'), ('an object', object())):
            bad = Source(Meta('c77b19b6990ed2e5'), {'pikachu': {'level': value}}, {}, {})
            self.assert_refused(f'a {label} value', lambda: set_source.source_payload_sha256(bad))

    def test_every_registry_reader_refuses_every_malformed_registered_record(self):
        good = set_source.LINEAGES[DEC]
        for label, make in self.records(good).items():
            if label.startswith('substituted'):
                continue   # a well-formed record naming its pin is admitted; values are compared where they are used
            entry = make()
            with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: entry})):
                for reader in (set_source.lineage, set_source.run_declaration, set_source.set_generator,
                               lambda n: set_source.read_declaration({'set_source': n, 'set_source_sha256': good.sha256})):
                    self.assert_refused(f'registry reader <- {label}', lambda: reader(DEC))

    def vocabularies(self):
        from collections import UserString
        from pokezero.category_vocab import CategoryVocabulary, ExtendedCategoryVocabulary, copy_category_vocabulary
        good = _synthetic_vocabulary()
        def changed(edit):
            vocabulary = copy_category_vocabulary(good)
            edit(vocabulary)
            return vocabulary
        return {'a bool row': lambda: changed(lambda v: v._index.__setitem__(_row_one(v), True)),
                'a float row': lambda: changed(lambda v: v._index.__setitem__(_row_one(v), 1.0)),
                'a str-like key': lambda: changed(lambda v: v._index.__setitem__(UserString(_row_one(v)), v._index.pop(_row_one(v)))),
                'a drifted row': lambda: changed(lambda v: v._index.__setitem__(_row_one(v), 2)),
                'an extra string': lambda: changed(lambda v: v._index.__setitem__('belief:possible_move:surf', 1)),
                'a moved spare block': lambda: changed(lambda v: object.__setattr__(v, '_oov_offset', v._oov_offset + 1)),
                'a drift record': lambda: changed(lambda v: v._observed_oov.add('x')),
                'a str-like alias': lambda: CategoryVocabulary(good.tokens, 16, {'species:x': UserString('species:Pikachu')}),
                'extended': lambda: ExtendedCategoryVocabulary(good.tokens, 16, good.aliases, ('species:mew',)),
                'a stand-in': lambda: type('V', (), dict(tokens=good.tokens, oov_buckets=16, aliases={}, extension=()))()}

    def test_every_vocabulary_validator_refuses_every_malformed_vocabulary(self):
        for label, make in self.vocabularies().items():
            for name in ('checked_lookup', 'vocabulary_identities'):
                self.assert_refused(f'{name} <- {label}', lambda: getattr(set_source, name)(make()))
        good = _synthetic_vocabulary()
        self.assertIs(set_source.checked_lookup(good), good)


class FreshLoadTests(unittest.TestCase):
    """The shared on-disk source cache trusts any file whose embedded hash matches, so a declared source is never read
    through it: each load gets its own empty cache folder, removed afterwards."""
    def _captured(self, patch_target, call):
        from pokezero import search_tables
        seen = {}
        class Stop(Exception):
            pass
        def capture(name, root, *, cache_dir=None, node='node'):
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


def _fake_dex(root, *, node='node'):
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
                mock.patch.object(randbat_vocab, 'load_showdown_dex_cached', side_effect=AssertionError('cached dex used')), \
                mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=_fake_entities), \
                mock.patch.object(set_source, '_fresh_dex', side_effect=_fake_dex):
            first = set_source.category_vocabulary('/sets', '/mechanics')
            second = set_source.category_vocabulary('/sets', '/mechanics')
        self.assertIsNot(first, second)
        self.assertIsNot(first._index, second._index)
        self.assertEqual((first.tokens, first.oov_buckets), (second.tokens, 16))
        self.assertTrue(first.is_enumerated('belief:possible_move:psybeam'))

    def test_a_drifted_lookup_is_refused(self):
        with mock.patch.object(randbat_vocab, 'gen3_randbat_entities', side_effect=_fake_entities), \
                mock.patch.object(set_source, '_fresh_dex', side_effect=_fake_dex):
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
        # A hostile extension (its comparison raises) is refused by type, before anything compares it.
        class Hostile(tuple):
            def __eq__(self, other): raise RuntimeError('compared')
            def __ne__(self, other): raise RuntimeError('compared')
            __hash__ = tuple.__hash__
        hostile = copy_category_vocabulary(vocabulary)
        object.__setattr__(hostile, 'extension', Hostile())
        try:
            set_source.checked_lookup(hostile)
        except Exception as error:   # the module's own refusal, never a sentinel's comparison
            caught = error
        else:
            caught = None
        self.assertIsInstance(caught, SetSourceError, f'not refused by name: {caught!r}')
        self.assertIn('must be a plain base CategoryVocabulary', str(caught))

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
                mock.patch.object(set_source, '_fresh_dex', side_effect=_fake_dex):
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
        self.assertEqual((tables.lineage.pin, tables.lineage), (DEC, set_source.LINEAGES[DEC]))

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

    def test_the_written_files_are_byte_for_byte_those_of_round_2(self):
        # The file digests a cluster CPU job recorded at b2cd9cda (PR 1 receipt, round 2), written out here.
        import hashlib
        from scripts import set_source_tables
        with tempfile.TemporaryDirectory() as out:
            with mock.patch('builtins.print'):
                set_source_tables.main(['write', DEC, '--set-source-root', DEC_ROOT, '--mechanics-root', ROOT,
                                        '--out-dir', out])
            digests = {name: hashlib.sha256(Path(out, name).read_bytes()).hexdigest() for name in sorted(os.listdir(out))}
        self.assertEqual(digests, {
            'category-vocabulary.json': '18a7d7eaa88f37e7a872b83ce7b94211cf7a2cd14eaeeea937e0225db9b42b3d',
            'k1-tables.json': '8ef99458087e9d45c0a49974d01aa34728b1b8a28337576caab72cfc62396eb2'})


if __name__ == '__main__':
    unittest.main()
