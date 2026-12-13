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
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pokezero import randbat_vocab, set_source
from pokezero.set_source import SetSourceError

ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
DEC_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
DEC = 'sets-24c80eef'
# #2085 (S1 r3) records this payload digest for the default rule-port entry (set_versions.APRIL.payload_sha256).
APRIL_PAYLOAD_SHA256 = '9b1f7e5d0b477eb0d57d8384e42c4cf10139186e0e7abc6525affaac23de0b28'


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
            with self.subTest(value=value), self.assertRaises(SetSourceError) as caught:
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
            with self.subTest(recorded=recorded), self.assertRaises(SetSourceError) as caught:
                set_source.require_equal(recorded, expected, context='archive')
            message = str(caught.exception)
            self.assertIn(f"built on set source '{recorded or 'pinned'}'", message)
            self.assertIn(f"this consumer is built on '{expected or 'pinned'}'", message)

    def test_the_lineage_digest_covers_every_field_and_the_vocabulary_recipe(self):
        record = set_source.LINEAGES[DEC]
        base = record.sha256
        for field in dataclasses.fields(record):
            value = getattr(record, field.name)
            changed = value + 1 if type(value) is int else value + 'x'
            with self.subTest(field=field.name):
                self.assertNotEqual(dataclasses.replace(record, **{field.name: changed}).sha256, base)
        with mock.patch.object(set_source, 'VOCABULARY_RECIPE', dict(oov_buckets=15, include_feature_pack_v4=True)):
            self.assertNotEqual(record.sha256, base)

    def test_the_december_lineage_names_its_pin_and_is_a_separate_lineage(self):
        from pokezero import search_tables
        record = set_source.LINEAGES[DEC]
        pin = search_tables.search_table_pin(DEC)
        self.assertEqual((record.pin, record.pin_sha256, record.source_hash, record.k1_prior_sha256),
                         (DEC, pin.sha256, pin.source_hash, pin.k1_prior_sha256))
        self.assertEqual(record.lineage, 'randbat-24c80eef-1')
        self.assertNotIn('pinned', set_source.LINEAGES)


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
            with self.subTest(manifest=sorted(manifest)), self.assertRaises(SetSourceError) as caught:
                set_source.check_bank_generator(manifest, DEC)
            self.assertIn(f'drawn by generator {found}', str(caught.exception))
            self.assertIn(f"declared set source '{DEC}'", str(caught.exception))


class VocabularyBuilderTests(unittest.TestCase):
    def test_the_default_call_keeps_its_cache_key(self):
        calls = []
        with mock.patch.object(randbat_vocab, '_cached_category_vocabulary', side_effect=lambda *a: calls.append(a)):
            randbat_vocab.gen3_category_vocabulary('/x', include_feature_pack_v4=True)
            randbat_vocab.gen3_category_vocabulary('/x', include_feature_pack_v4=True, include_gen3_universe=True)
            randbat_vocab.gen3_category_vocabulary('/x', include_feature_pack_v4=True, sets_root='/y')
        resolved = str(Path('/x').resolve())
        self.assertEqual(calls[0], (resolved, 16, False, (), True))
        self.assertEqual(calls[1], (resolved, 16, False, (), True, True))
        self.assertEqual(calls[2], (resolved, 16, False, (), True, False, 1, str(Path('/y').resolve())))

    def test_a_declared_set_list_builds_a_base_vocabulary_only(self):
        with self.assertRaises(ValueError) as caught:
            randbat_vocab.gen3_category_vocabulary('/x', include_gen3_universe=True, sets_root='/y')
        self.assertIn('sets_root builds a base vocabulary', str(caught.exception))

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


@unittest.skipUnless(ROOT, 'needs a built Showdown checkout at the default pin (POKEZERO_SHOWDOWN_ROOT)')
class DefaultSourceTests(unittest.TestCase):
    def test_the_copied_payload_digest_is_2085s_for_a_fresh_april_load(self):
        from pokezero.randbat import Gen3RandbatSource
        source = Gen3RandbatSource.from_showdown_root(ROOT, use_cache=False)
        self.assertEqual(set_source.source_payload_sha256(source), APRIL_PAYLOAD_SHA256)

    def test_the_same_root_as_set_list_builds_the_champions_rows(self):
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        vocabulary = randbat_vocab.gen3_category_vocabulary(ROOT, sets_root=ROOT, **set_source.VOCABULARY_RECIPE)
        tokens_sha, _, size = set_source.vocabulary_identities(vocabulary)
        self.assertEqual((tokens_sha, size), (CHAMPION_CONTRACT['category_vocab_sha256'],
                                              CHAMPION_CONTRACT['categorical_vocab_size']))

    def test_the_default_pin_cannot_be_measured_as_a_declared_source(self):
        with self.assertRaises(SetSourceError) as caught:
            set_source.measure('pinned', set_source_root=ROOT, mechanics_root=ROOT)
        self.assertIn("'pinned' is never declared", str(caught.exception))


@unittest.skipUnless(ROOT and DEC_ROOT, 'needs built checkouts of the default pin (POKEZERO_SHOWDOWN_ROOT) and of '
                     'sets-24c80eef (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class DecemberLineageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Built once, without comparing: a builder break then fails the comparison test by assertion, not this setup.
        cls.built = set_source.measure(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT, k1_tables=True)
        cls.identities, cls.parts = cls.built

    def test_every_rebuilt_table_is_the_registered_lineages(self):
        record = dataclasses.asdict(set_source.LINEAGES[DEC])
        record.pop('lineage')
        self.assertEqual(self.identities, record)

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
            changed = dataclasses.replace(record, **{field: '0' * 64})
            with self.subTest(field=field), mock.patch.object(set_source, 'LINEAGES', {DEC: changed}), \
                    mock.patch.object(set_source, 'measure', return_value=built), self.assertRaises(SetSourceError) as caught:
                set_source.load(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT, k1_tables=True)
            self.assertIn(f"set source '{DEC}': the rebuilt {field} is not the registered lineage's", str(caught.exception))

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
