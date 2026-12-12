"""Versioned search-table pins and the versioned port of the Gen 3 generator rules.

The default rules must reproduce the pinned port exactly; the 24c80eef rules differ only where that
commit's teams.ts differs (getItem order and the Bulk Up + Substitute Salac rule, Unown's whole
movepool, the Poison checker's Bug waiver)."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pokezero import randbat, search_tables
from pokezero.generator_weights import EXECUTED_PIN, SHOWDOWN_PIN
from pokezero.randbat import (DEFAULT_GEN3_RULES, GEN3_RULES_24C80EEF, GEN3_RULES_F76228A1, Gen3RandbatSource,
                              _enumerate_move_sets, _possible_items, _required_stab_types)

NEW = GEN3_RULES_24C80EEF
OLD = GEN3_RULES_F76228A1
SPECIES = {
    'medicham': {'types': ['Fighting', 'Psychic'], 'baseStats': {'spe': 80, 'spa': 60}},
    'farfetchd': {'types': ['Normal', 'Flying'], 'baseStats': {'spe': 60, 'spa': 58}},
    'shedinja': {'types': ['Bug', 'Ghost'], 'baseStats': {'spe': 40, 'spa': 30}},
    'marowak': {'types': ['Ground'], 'baseStats': {'spe': 45, 'spa': 50}},
    'beedrill': {'types': ['Bug', 'Poison'], 'baseStats': {'spe': 75, 'spa': 45}},
}
MOVES = {
    'sludgebomb': {'type': 'Poison', 'category': 'Special', 'basePower': 90},
    'megahorn': {'type': 'Bug', 'category': 'Physical', 'basePower': 120},
    'earthquake': {'type': 'Ground', 'category': 'Physical', 'basePower': 100},
}


def items(species, rules, *, role='Setup Sweeper', moves=(), physical=0, special=0, status=0, ability='Pure Power'):
    return _possible_items(species=species, role=role, moves=moves, ability=ability,
                           counters={'Physical': physical, 'Special': special, 'Status': status},
                           species_metadata=SPECIES, rules=rules)


class RulesTests(unittest.TestCase):
    def test_default_is_the_pinned_generator_and_unknown_versions_refuse(self):
        self.assertEqual(DEFAULT_GEN3_RULES, OLD)
        with self.assertRaisesRegex(ValueError, 'unknown Gen 3 generator rules'):
            Gen3RandbatSource.from_data({}, rules='master')
        with self.assertRaisesRegex(ValueError, 'unknown Gen 3 generator rules'):
            randbat.load_gen3_randbat_source_cached('/nonexistent', rules='newest')

    def test_bulk_up_substitute_salac_is_pinned_only(self):
        kw = dict(moves=('bulkup', 'substitute', 'brickbreak', 'shadowball'), physical=2, status=2)
        self.assertEqual(items('medicham', OLD, **kw), ('Salac Berry',))
        self.assertEqual(items('medicham', NEW, **kw), ('Leftovers',))

    def test_stick_follows_the_berry_sweeper_rules_after_the_pin(self):
        kw = dict(role='Berry Sweeper', moves=('endure', 'flail', 'swordsdance', 'hiddenpowerflying'), physical=2, status=2)
        self.assertEqual(items('farfetchd', OLD, **kw), ('Stick',))
        self.assertEqual(items('farfetchd', NEW, **kw), ('Salac Berry',))
        plain = dict(moves=('return', 'agility', 'batonpass', 'swordsdance'), physical=1, status=3)
        self.assertEqual(items('farfetchd', OLD, **plain), items('farfetchd', NEW, **plain))

    def test_shedinja_lum_follows_the_choice_band_rules_after_the_pin(self):
        kw = dict(moves=('batonpass', 'hiddenpowerfighting', 'shadowball', 'silverwind'), physical=3, status=1)
        self.assertEqual(items('shedinja', OLD, **kw), ('Lum Berry',))
        self.assertEqual(items('shedinja', NEW, **kw), ('Choice Band',))
        weak = dict(moves=('agility', 'hiddenpowerfighting', 'shadowball', 'toxic'), physical=2, status=2)
        self.assertEqual(items('shedinja', NEW, **weak), ('Lum Berry',))

    def test_unchanged_item_rules_agree(self):
        for kw in (dict(moves=('earthquake', 'rockslide', 'doubleedge', 'firepunch'), physical=4),
                   dict(moves=('swordsdance', 'substitute', 'earthquake', 'rockslide'), physical=2, status=2)):
            self.assertEqual(items('marowak', OLD, **kw), items('marowak', NEW, **kw))
            self.assertEqual(items('medicham', OLD, **kw), items('medicham', NEW, **kw))

    def test_unown_takes_its_whole_movepool_after_the_pin(self):
        pool = ['hiddenpowerfighting', 'hiddenpowerflying', 'hiddenpowerghost', 'hiddenpowerground',
                'hiddenpowerpsychic', 'hiddenpowerrock']
        kw = dict(role='Fast Attacker', species='Unown', abilities=('Levitate',), move_metadata={}, species_metadata={})
        self.assertEqual(sorted(_enumerate_move_sets(pool, rules=NEW, **kw)), sorted((m,) for m in pool))
        self.assertTrue(all(len(combo) == 4 for combo in _enumerate_move_sets(pool, rules=OLD, **kw)))
        short = ['hiddenpowerbug', 'hiddenpowerfighting']
        self.assertEqual(_enumerate_move_sets(short, rules=OLD, **kw), _enumerate_move_sets(short, rules=NEW, **kw))

    def test_poison_enforcement_no_longer_waived_by_a_forced_bug_move(self):
        kw = dict(species='Beedrill', preferred_types=('Bug',), full_movepool=('megahorn', 'sludgebomb', 'earthquake'),
                  move_metadata=MOVES, species_metadata=SPECIES)
        self.assertEqual(_required_stab_types(rules=OLD, **kw), {'Bug'})
        self.assertEqual(_required_stab_types(rules=NEW, **kw), {'Bug', 'Poison'})

    def test_other_rules_leave_the_default_identity_and_get_their_own(self):
        data = {'marowak': {'level': 83, 'sets': [{'role': 'Wallbreaker', 'movepool': ['earthquake'],
                                                  'abilities': ['Rock Head']}]}}
        default = Gen3RandbatSource.from_data(data, move_metadata=MOVES, species_metadata=SPECIES)
        explicit = Gen3RandbatSource.from_data(data, move_metadata=MOVES, species_metadata=SPECIES, rules=OLD)
        other = Gen3RandbatSource.from_data(data, move_metadata=MOVES, species_metadata=SPECIES, rules=NEW)
        self.assertEqual(default.to_payload(), explicit.to_payload())
        self.assertEqual(default.metadata.source_hash, randbat._payload_hash(data))
        self.assertNotEqual(other.metadata.source_hash, default.metadata.source_hash)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sets.json'
            path.write_text('{}')
            pinned = randbat._source_hash([path])
            self.assertEqual(randbat._source_hash([path], rules=OLD), pinned)
            self.assertNotEqual(randbat._source_hash([path], rules=NEW), pinned)


class PinTests(unittest.TestCase):
    def test_pinned_is_the_training_commit_and_build(self):
        pin = search_tables.search_table_pin(search_tables.DEFAULT_SEARCH_TABLES)
        self.assertEqual((pin.showdown_commit, pin.executed_sha256, pin.rules), (SHOWDOWN_PIN, EXECUTED_PIN, OLD))
        self.assertEqual(search_tables.search_table_pin('sets-24c80eef').rules, NEW)
        self.assertNotEqual(pin.sha256, search_tables.search_table_pin('sets-24c80eef').sha256)
        with self.assertRaisesRegex(ValueError, 'unknown search-table pin'):
            search_tables.search_table_pin('latest')

    def test_every_pin_names_a_bound_self_consistent_pack(self):
        for name, pin in search_tables.SEARCH_TABLE_PINS.items():
            weights = search_tables.pack_payload(name, 'generator_weights')
            model = search_tables.pack_payload(name, 'team_model')
            self.assertEqual((weights['showdown_commit'], model['showdown_commit']), (pin.showdown_commit,) * 2)
            self.assertTrue(weights['complete'])
            self.assertTrue(all(0 < len(row['variant_ids']) <= 64 and set(row['contexts']) == {str(i) for i in range(16)}
                                for row in weights['species'].values()))
        new = search_tables.pack_payload('sets-24c80eef', 'team_model')
        tyranitar = next(b for b in new['bases'] if b['name'] == 'Tyranitar')
        self.assertIn('Farfetch\u2019d', tyranitar['incompatible'])
        with mock.patch.object(search_tables, 'PACK', {'pinned': {'team_model': ('gen3_team_model.json', '0' * 64)}}):
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                search_tables.pack_payload('pinned', 'team_model')
        with mock.patch.object(search_tables, 'PACK', {'sets-24c80eef': search_tables.PACK['pinned']}):
            with self.assertRaisesRegex(ValueError, 'another generator build'):
                search_tables.pack_payload('sets-24c80eef', 'team_model')

    def test_verify_root_checks_every_file_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contents = {search_tables.SETS: b'{"a": 1}', search_tables.GENERATOR: b'ts', search_tables.BUILT_GENERATOR: b'js'}
            for relative, data in contents.items():
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_bytes(data)
            sha = {k: hashlib.sha256(v).hexdigest() for k, v in contents.items()}
            pin = search_tables.SearchTablePin('test', 'c' * 40, NEW, sha[search_tables.SETS], sha[search_tables.GENERATOR],
                                               sha[search_tables.BUILT_GENERATOR], 'e' * 64)
            with mock.patch.object(search_tables, 'SEARCH_TABLE_PINS', {'test': pin}):
                self.assertIs(search_tables.verify_root('test', root), pin)
                (root / search_tables.GENERATOR).write_bytes(b'ts2')
                with self.assertRaisesRegex(ValueError, 'teams.ts differs'):
                    search_tables.verify_root('test', root)
                (root / search_tables.GENERATOR).unlink()
                with self.assertRaisesRegex(ValueError, 'missing'):
                    search_tables.verify_root('test', root)


if __name__ == '__main__':
    unittest.main()
