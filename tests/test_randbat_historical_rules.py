"""The five registered versions of the Gen 3 generator rules (pokezero.randbat.GEN3_RULES).

Pure Python: no JAX, Node or Showdown checkout. ``reference_f76228a1`` and ``reference_24c80eef`` are frozen copies of the
two getItem ports as they were before the rules became profiles; those versions must still agree with them everywhere.
The three historical versions are held to directed controls, one per rule, stated for all five versions.
"""
from dataclasses import fields, replace
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

from pokezero import randbat, search_tables as ST
from pokezero.randbat import (DEFAULT_GEN3_RULES, GEN3_RULES, GEN3_RULES_24C80EEF, GEN3_RULES_A83C88B8, GEN3_RULES_AD9D7ADD,
                              GEN3_RULES_DB93869D, GEN3_RULES_F76228A1, Gen3RandbatSource, Gen3RuleProfile, _enumerate_move_sets,
                              _possible_items, _required_stab_types, _rule_profile)

REPO = Path(__file__).resolve().parents[1]
F762, C80E, AD9D, A83C, DB93 = (GEN3_RULES_F76228A1, GEN3_RULES_24C80EEF, GEN3_RULES_AD9D7ADD, GEN3_RULES_A83C88B8,
                                GEN3_RULES_DB93869D)


def register_tool():
    """tools/register_set_source_snapshot.py, loaded by path: the folder is not a package."""
    key = '_historical_rules_register_tool'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / 'tools' / 'register_set_source_snapshot.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


# ------------------------------------------------------------------------------ frozen copies: do not edit with randbat

def reference_f76228a1(species, role, moves, ability, counters, speed):
    if species in {'latias', 'latios'}:
        return ('Soul Dew',)
    if species == 'linoone' and role == 'Setup Sweeper':
        return ('Silk Scarf',)
    if species == 'marowak':
        return ('Thick Club',)
    if species == 'pikachu':
        return ('Light Ball',)
    if species == 'shedinja':
        return ('Lum Berry',)
    if species == 'unown':
        return ('Choice Band',) if counters.get('Physical', 0) else ('Twisted Spoon',)
    if species in {'deoxys', 'deoxysattack'}:
        return ('White Herb',)
    if species == 'farfetchd':
        return ('Stick',)
    if 'trick' in moves:
        return ('Choice Band',)
    if counters.get('Physical', 0) >= 4:
        return ('Choice Band',)
    if counters.get('Physical', 0) >= 3 and ('batonpass' in moves or (role == 'Wallbreaker' and counters.get('Special', 0))):
        return ('Choice Band',)
    if 'dragondance' in moves and ability != 'Natural Cure' and 'healbell' not in moves and 'substitute' not in moves:
        return ('Lum Berry',)
    if 'bellydrum' in moves:
        return ('Salac Berry',) if 'substitute' in moves else ('Lum Berry',)
    if 'raindance' in moves and counters.get('Special', 0) >= 3:
        return ('Petaya Berry',)
    if role == 'Berry Sweeper':
        if 'endure' in moves:
            return ('Salac Berry',)
        if 'flail' in moves or 'reversal' in moves:
            return ('Liechi Berry',) if speed >= 90 else ('Salac Berry',)
        if 'substitute' in moves and counters.get('Physical', 0) >= 3:
            return ('Liechi Berry',)
        if 'substitute' in moves and counters.get('Special', 0) >= 3:
            return ('Petaya Berry',)
    salac_reqs = 60 <= speed <= 100 and not counters.get('priority', 0)
    if 'bulkup' in moves and 'substitute' in moves and counters.get('Status', 0) == 2 and salac_reqs:
        return ('Salac Berry',)
    if 'swordsdance' in moves and 'substitute' in moves and counters.get('Status', 0) == 2:
        if salac_reqs:
            return ('Salac Berry',)
        if speed > 100 and counters.get('Physical', 0) >= 2:
            return ('Liechi Berry',)
    if 'swordsdance' in moves and counters.get('Status', 0) == 1:
        if salac_reqs:
            return ('Salac Berry',)
        if speed > 100:
            return ('Lum Berry', 'Liechi Berry') if counters.get('Physical', 0) >= 3 else ('Lum Berry',)
    return ('Leftovers',)


def reference_24c80eef(species, role, moves, ability, counters, speed):
    if species in {'latias', 'latios'}:
        return ('Soul Dew',)
    if species == 'linoone' and role == 'Setup Sweeper':
        return ('Silk Scarf',)
    if species == 'marowak':
        return ('Thick Club',)
    if species == 'pikachu':
        return ('Light Ball',)
    if species == 'unown':
        return ('Choice Band',) if counters.get('Physical', 0) else ('Twisted Spoon',)
    if species in {'deoxys', 'deoxysattack'}:
        return ('White Herb',)
    if 'trick' in moves:
        return ('Choice Band',)
    if counters.get('Physical', 0) >= 4:
        return ('Choice Band',)
    if counters.get('Physical', 0) >= 3 and ('batonpass' in moves or (role == 'Wallbreaker' and counters.get('Special', 0))):
        return ('Choice Band',)
    if species == 'shedinja':
        return ('Lum Berry',)
    if 'dragondance' in moves and ability != 'Natural Cure' and 'healbell' not in moves and 'substitute' not in moves:
        return ('Lum Berry',)
    if 'bellydrum' in moves:
        return ('Salac Berry',) if 'substitute' in moves else ('Lum Berry',)
    if 'raindance' in moves and counters.get('Special', 0) >= 3:
        return ('Petaya Berry',)
    if role == 'Berry Sweeper':
        if 'endure' in moves:
            return ('Salac Berry',)
        if 'flail' in moves or 'reversal' in moves:
            return ('Liechi Berry',) if speed >= 90 else ('Salac Berry',)
        if 'substitute' in moves and counters.get('Physical', 0) >= 3:
            return ('Liechi Berry',)
        if 'substitute' in moves and counters.get('Special', 0) >= 3:
            return ('Petaya Berry',)
    if species == 'farfetchd':
        return ('Stick',)
    salac_reqs = 60 <= speed <= 100 and not counters.get('priority', 0)
    if 'swordsdance' in moves and 'substitute' in moves and counters.get('Status', 0) == 2:
        if salac_reqs:
            return ('Salac Berry',)
        if speed > 100 and counters.get('Physical', 0) >= 2:
            return ('Liechi Berry',)
    if 'swordsdance' in moves and counters.get('Status', 0) == 1:
        if salac_reqs:
            return ('Salac Berry',)
        if speed > 100:
            return ('Lum Berry', 'Liechi Berry') if counters.get('Physical', 0) >= 3 else ('Lum Berry',)
    return ('Leftovers',)


# Every move getItem reads in any version, and one it does not.
TRIGGERS = ('trick', 'batonpass', 'dragondance', 'healbell', 'substitute', 'bellydrum', 'raindance', 'endure', 'flail',
            'reversal', 'bulkup', 'swordsdance', 'rest', 'sleeptalk', 'tackle')
SPECIAL_SPECIES = ('latias', 'linoone', 'marowak', 'pikachu', 'shedinja', 'shuckle', 'unown', 'deoxys', 'deoxysattack',
                   'farfetchd')
ROLES = ('Setup Sweeper', 'Wallbreaker', 'Berry Sweeper')
CATEGORY_COUNTS = tuple((physical, special, 4 - physical - special)
                        for physical in range(5) for special in range(5 - physical))


def item_inputs():
    """(species, role, moves, ability, counters, speed): each named species, then an ordinary one at each speed band."""
    for species, pair in itertools.product(SPECIAL_SPECIES, itertools.combinations(TRIGGERS, 2)):
        for role, ability, counts in itertools.product(ROLES, ('Natural Cure', 'Sturdy'), CATEGORY_COUNTS):
            yield species, role, pair, ability, dict(zip(('Physical', 'Special', 'Status'), counts)), 60
    for speed, triple in itertools.product((50, 80, 95, 120), itertools.combinations(TRIGGERS, 3)):
        for role, ability, counts, priority in itertools.product(ROLES, ('Natural Cure', 'Sturdy'), CATEGORY_COUNTS, (0, 1)):
            yield ('ordinary', role, triple, ability,
                   dict(zip(('Physical', 'Special', 'Status', 'priority'), (*counts, priority))), speed)


def items(rules, species, moves, *, role='Staller', ability='Sturdy', speed=80, physical=0, special=0, status=0, priority=0):
    return _possible_items(species=species, role=role, moves=moves, ability=ability, rules=rules,
                           counters=dict(Physical=physical, Special=special, Status=status, priority=priority),
                           species_metadata={species: {'baseStats': {'spe': speed}}})


MOVES = {name: {'type': type_name, 'category': category, 'basePower': power} for name, type_name, category, power in (
    ('brickbreak', 'Fighting', 'Physical', 75), ('bulkup', 'Fighting', 'Status', 0), ('dragonclaw', 'Dragon', 'Special', 80),
    ('dragondance', 'Dragon', 'Status', 0), ('earthquake', 'Ground', 'Physical', 100), ('encore', 'Normal', 'Status', 0),
    ('flamethrower', 'Fire', 'Special', 95), ('megahorn', 'Bug', 'Physical', 120), ('rest', 'Psychic', 'Status', 0),
    ('shadowball', 'Ghost', 'Physical', 80), ('sludgebomb', 'Poison', 'Physical', 90), ('substitute', 'Normal', 'Status', 0),
    ('swordsdance', 'Normal', 'Status', 0), ('toxic', 'Poison', 'Status', 0), ('wrap', 'Normal', 'Physical', 15))}
SPECIES = {name: {'types': types, 'baseStats': {'spe': speed, 'spa': 60}} for name, types, speed in (
    ('altaria', ['Dragon', 'Flying'], 80), ('beedrill', ['Bug', 'Poison'], 75), ('medicham', ['Fighting', 'Psychic'], 80),
    ('shuckle', ['Bug', 'Rock'], 5), ('steelix', ['Steel', 'Ground'], 30), ('unown', ['Psychic'], 48))}
HIDDEN_POWERS = ['hiddenpowerfighting', 'hiddenpowerflying', 'hiddenpowerghost', 'hiddenpowerground', 'hiddenpowerpsychic',
                 'hiddenpowerrock']


def variants(rules, species, movepool, *, role, ability, **extra):
    """The whole enumeration of one set, through the public constructor."""
    data = {species: {'level': 80, 'sets': [dict(role=role, movepool=movepool, abilities=[ability], **extra)]}}
    source = Gen3RandbatSource.from_data(data, move_metadata=MOVES, species_metadata=SPECIES, rules=rules)
    return source.universe_for(species).variants


class ProfileTests(unittest.TestCase):
    def test_the_registered_versions(self):
        self.assertEqual(GEN3_RULES, ('f76228a1', '24c80eef', 'ad9d7add', 'a83c88b8', 'db93869d'))
        self.assertEqual((F762, C80E, AD9D, A83C, DB93), GEN3_RULES)
        self.assertEqual(DEFAULT_GEN3_RULES, F762)
        self.assertEqual([_rule_profile(rules).version for rules in GEN3_RULES], list(GEN3_RULES))
        for pin in ST.SEARCH_TABLE_PINS.values():
            self.assertIn(pin.rules, GEN3_RULES)

    def test_each_historical_profile_is_its_base_and_the_named_differences(self):
        april, december = _rule_profile(F762), _rule_profile(C80E)
        self.assertEqual(december, replace(april, version=C80E, poison_waived_by_forced_bug=False,
                                           unown_takes_whole_movepool=True, bulk_up_substitute_salac=False,
                                           shedinja_before_choice_band=False, farfetchd_before_choice_band=False))
        self.assertEqual(_rule_profile(AD9D), replace(april, version=AD9D, shuckle_leftovers=True, rest_chesto_berry=True))
        self.assertEqual(_rule_profile(A83C), replace(april, version=A83C, poison_waived_by_forced_bug=False,
                                                      shedinja_before_choice_band=False, farfetchd_before_choice_band=False))
        self.assertEqual(_rule_profile(DB93), replace(december, version=DB93, bulk_up_substitute_salac=True))

    def test_a_profile_answers_every_question_and_is_read_only(self):
        answers = {field.name: getattr(_rule_profile(F762), field.name) for field in fields(Gen3RuleProfile)}
        for name in answers:
            with self.subTest(missing=name), self.assertRaises(TypeError):
                Gen3RuleProfile(**{key: value for key, value in answers.items() if key != name})
        with self.assertRaises(TypeError):
            randbat._RULE_PROFILES['later'] = _rule_profile(F762)
        for rules, name in itertools.product(GEN3_RULES, answers):
            self.assertIs(type(getattr(_rule_profile(rules), name)), str if name == 'version' else bool)


class RegressionTests(unittest.TestCase):
    """f76228a1 and 24c80eef are what they were."""

    def test_items_equal_the_frozen_ports(self):
        seen = {F762: set(), C80E: set()}
        for species, role, moves, ability, counters, speed in item_inputs():
            metadata = {species: {'baseStats': {'spe': speed}}}
            for rules, reference in ((F762, reference_f76228a1), (C80E, reference_24c80eef)):
                expected = reference(species, role, set(moves), ability, counters, speed)
                found = _possible_items(species=species, role=role, moves=moves, ability=ability, counters=counters,
                                        species_metadata=metadata, rules=rules)
                if found != expected:   # one message, not one formatted per input
                    self.fail(f'{rules} {species} {role} {moves} {ability} {counters} {speed}: {found}, not {expected}')
                seen[rules].add(expected)
        everything = {('Soul Dew',), ('Silk Scarf',), ('Thick Club',), ('Light Ball',), ('Lum Berry',), ('Choice Band',),
                      ('Twisted Spoon',), ('White Herb',), ('Stick',), ('Salac Berry',), ('Petaya Berry',), ('Liechi Berry',),
                      ('Lum Berry', 'Liechi Berry'), ('Leftovers',)}
        self.assertEqual(seen, {F762: everything, C80E: everything})   # non-vacuous: every outcome was reached

    def test_source_identities_are_unchanged(self):
        data = {'steelix': {'level': 80, 'sets': [dict(role='Staller', movepool=['earthquake'], abilities=['Sturdy'])]}}

        def digest(payload):
            return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]
        self.assertEqual(Gen3RandbatSource.from_data(data).metadata.source_hash, digest(data))
        for rules in GEN3_RULES:
            expected = digest(data) if rules == F762 else digest(dict(rules=rules, sets=data))
            self.assertEqual(Gen3RandbatSource.from_data(data, rules=rules).metadata.source_hash, expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sets.json'
            path.write_bytes(b'{}')
            for rules in GEN3_RULES:
                prefix = b'' if rules == F762 else b'generator-rules' + rules.encode()
                expected = hashlib.sha256(randbat._SOURCE_CACHE_SCHEMA.encode() + prefix + b'sets.json{}').hexdigest()[:16]
                self.assertEqual(randbat._source_hash([path], rules=rules), expected)
            self.assertEqual(randbat._source_hash([path]), randbat._source_hash([path], rules=F762))
            self.assertEqual(len({randbat._source_hash([path], rules=rules) for rules in GEN3_RULES}), len(GEN3_RULES))


class DirectedControlTests(unittest.TestCase):
    def check(self, expected, observe):
        """``observe(rules)`` for every registered version, against a table that must name them all."""
        self.assertEqual(set(expected), set(GEN3_RULES))
        self.assertEqual({rules: observe(rules) for rules in GEN3_RULES}, expected)

    def test_shuckle_holds_leftovers_before_every_later_rule(self):
        pool = dict(movepool=['encore', 'rest', 'toxic', 'wrap'], role='Staller', ability='Sturdy')
        for rules in GEN3_RULES:
            self.assertEqual([v.item for v in variants(rules, 'shuckle', **pool)], ['Leftovers'])
        # The same set on another species shows that ad9d7add's Shuckle line is what keeps Leftovers there.
        self.assertEqual([v.item for v in variants(AD9D, 'steelix', **pool)], ['Chesto Berry'])
        # Four physical moves: the Choice Band rule comes later than Shuckle's.
        self.check({F762: ('Choice Band',), C80E: ('Choice Band',), AD9D: ('Leftovers',), A83C: ('Choice Band',),
                    DB93: ('Choice Band',)}, lambda rules: items(rules, 'shuckle', ('wrap',), physical=4))

    def test_dragon_dance_with_rest_holds_chesto_whatever_the_ability(self):
        pool = ['dragondance', 'earthquake', 'hiddenpowerflying', 'rest']
        self.check({F762: ['Leftovers'], C80E: ['Leftovers'], AD9D: ['Chesto Berry'], A83C: ['Leftovers'], DB93: ['Leftovers']},
                   lambda rules: [v.item for v in variants(rules, 'altaria', pool, role='Setup Sweeper', ability='Natural Cure')])
        for ability in ('Early Bird', 'Natural Cure', 'Shed Skin', 'Intimidate'):
            with self.subTest(ability=ability):
                self.assertEqual(items(AD9D, 'ordinary', pool, ability=ability, physical=2, status=2), ('Chesto Berry',))
        self.assertEqual(items(F762, 'ordinary', pool, ability='Shed Skin', physical=2, status=2), ('Lum Berry',))

    def test_rest_alone_holds_chesto_unless_the_ability_ends_the_sleep(self):
        pool = ['dragonclaw', 'earthquake', 'flamethrower', 'rest']
        for ability in ('Early Bird', 'Natural Cure', 'Shed Skin'):
            for rules in GEN3_RULES:
                with self.subTest(ability=ability, rules=rules):
                    self.assertEqual([v.item for v in variants(rules, 'altaria', pool, role='Bulky Support', ability=ability)],
                                     ['Leftovers'])
        self.check({F762: ['Leftovers'], C80E: ['Leftovers'], AD9D: ['Chesto Berry'], A83C: ['Leftovers'], DB93: ['Leftovers']},
                   lambda rules: [v.item for v in variants(rules, 'steelix', pool, role='Bulky Support', ability='Sturdy')])

    def test_the_rest_rule_needs_no_sleep_talk_and_follows_trick(self):
        self.assertEqual(items(AD9D, 'ordinary', ('rest', 'sleeptalk'), status=2), ('Leftovers',))
        self.assertEqual(items(AD9D, 'ordinary', ('rest', 'trick'), status=2), ('Choice Band',))
        self.assertEqual(items(AD9D, 'ordinary', ('rest', 'bellydrum'), status=2), ('Chesto Berry',))   # before Belly Drum
        self.assertEqual(items(F762, 'ordinary', ('rest', 'bellydrum'), status=2), ('Lum Berry',))
        self.assertEqual(items(AD9D, 'ordinary', ('toxic',), status=1), ('Leftovers',))

    def test_the_poison_checker_beside_a_forced_bug_move(self):
        arguments = dict(species='beedrill', preferred_types=('Bug',), move_metadata=MOVES, species_metadata=SPECIES)
        self.check({F762: {'Bug'}, C80E: {'Bug', 'Poison'}, AD9D: {'Bug'}, A83C: {'Bug', 'Poison'}, DB93: {'Bug', 'Poison'}},
                   lambda rules: _required_stab_types(full_movepool=('megahorn', 'sludgebomb'), rules=rules, **arguments))
        # Without a Bug move in the pool every version enforces Poison.
        for rules in GEN3_RULES:
            self.assertEqual(_required_stab_types(full_movepool=('earthquake', 'sludgebomb'), rules=rules, **arguments), {'Poison'})
        # The whole enumeration: one of the four Megahorn sets has no Sludge Bomb.
        pool = ['brickbreak', 'earthquake', 'megahorn', 'sludgebomb', 'swordsdance']

        def without_poison(rules):
            found = variants(rules, 'beedrill', pool, role='Fast Attacker', ability='Swarm', preferredTypes=['Bug'])
            sets = {frozenset(v.moves) for v in found}
            return len(sets), sorted(sorted(s) for s in sets if 'sludgebomb' not in s)
        waived, enforced = (4, [['brickbreak', 'earthquake', 'megahorn', 'swordsdance']]), (3, [])
        self.check({F762: waived, C80E: enforced, AD9D: waived, A83C: enforced, DB93: enforced}, without_poison)

    def test_bulk_up_with_substitute_holds_salac(self):
        pool = ['brickbreak', 'bulkup', 'shadowball', 'substitute']
        self.check({F762: ['Salac Berry'], C80E: ['Leftovers'], AD9D: ['Salac Berry'], A83C: ['Salac Berry'],
                    DB93: ['Salac Berry']},
                   lambda rules: [v.item for v in variants(rules, 'medicham', pool, role='Setup Sweeper', ability='Pure Power')])
        both = dict(moves=('bulkup', 'substitute'), physical=2, status=2)
        for speed, item in ((59, 'Leftovers'), (60, 'Salac Berry'), (100, 'Salac Berry'), (101, 'Leftovers')):
            self.assertEqual(items(DB93, 'ordinary', speed=speed, **both), (item,))
        self.assertEqual(items(DB93, 'ordinary', priority=1, **both), ('Leftovers',))
        self.assertEqual(items(DB93, 'ordinary', ('bulkup', 'substitute'), physical=1, status=3), ('Leftovers',))
        self.assertEqual(items(DB93, 'ordinary', ('bulkup', 'rest'), physical=2, status=2), ('Leftovers',))

    def test_unown_movepool(self):
        def sizes(rules):
            sets = _enumerate_move_sets(HIDDEN_POWERS, role='Fast Attacker', species='Unown', abilities=('Levitate',),
                                        move_metadata=MOVES, species_metadata=SPECIES, rules=rules)
            return {len(moves) for moves in sets}
        self.check({F762: {4}, C80E: {1}, AD9D: {4}, A83C: {4}, DB93: {1}}, sizes)

    def test_shedinja_and_farfetchd_order(self):
        """a83c88b8 (2026-05), db93869d (2026-06..08) and 24c80eef all place Shedinja/Farfetch'd below Choice Band / Berry Sweeper."""
        self.check({F762: ('Lum Berry',), C80E: ('Choice Band',), AD9D: ('Lum Berry',), A83C: ('Choice Band',),
                    DB93: ('Choice Band',)},
                   lambda rules: items(rules, 'shedinja', ('batonpass', 'shadowball'), role='Wallbreaker', physical=3, status=1))
        self.check({F762: ('Stick',), C80E: ('Salac Berry',), AD9D: ('Stick',), A83C: ('Salac Berry',), DB93: ('Salac Berry',)},
                   lambda rules: items(rules, 'farfetchd', ('endure', 'flail'), role='Berry Sweeper', physical=2, status=2))
        for rules in GEN3_RULES:
            self.assertEqual(items(rules, 'shedinja', ('toxic',), physical=2, status=2), ('Lum Berry',))
            self.assertEqual(items(rules, 'farfetchd', ('swordsdance',), physical=2, status=2), ('Stick',))


class RefusalTests(unittest.TestCase):
    def test_every_entry_point_refuses_an_unknown_version(self):
        class Lookalike(str):
            pass
        metadata = dict(move_metadata={}, species_metadata={})
        pool = dict(species='steelix', role='Staller', abilities=('Sturdy',), **metadata)
        entries = dict(
            profile=_rule_profile,
            check=randbat._check_rules,
            from_data=lambda rules: Gen3RandbatSource.from_data({}, rules=rules),
            from_showdown_root=lambda rules: Gen3RandbatSource.from_showdown_root('/nonexistent', rules=rules),
            cached=lambda rules: randbat.load_gen3_randbat_source_cached('/nonexistent', rules=rules),
            source_hash=lambda rules: randbat._source_hash([], rules=rules),
            variants=lambda rules: randbat._build_variants_for_species(species='steelix', level=80, raw_sets=[], rules=rules,
                                                                       **metadata),
            move_sets=lambda rules: _enumerate_move_sets(['rest'], rules=rules, **pool),
            move_combo=lambda rules: randbat._valid_gen3_move_combo(['rest'], full_movepool=['rest'], rules=rules, **pool),
            stab_types=lambda rules: _required_stab_types(species='steelix', preferred_types=(), full_movepool=(), rules=rules,
                                                          **metadata),
            items=lambda rules: items(rules, 'latias', ()))
        unknown = ('', 'master', 'later', 'db93869dcc', 'DB93869D', ' f76228a1', None, 1, True, b'f76228a1', ['f76228a1'],
                   Lookalike('f76228a1'), Lookalike('db93869d'))
        for (name, entry), rules in itertools.product(entries.items(), unknown):
            with self.subTest(entry=name, rules=rules), self.assertRaisesRegex(ValueError, 'unknown Gen 3 generator rules version'):
                entry(rules)

    def test_the_registration_tool_accepts_every_version_and_no_other(self):
        register = register_tool()
        snapshot = register.Snapshot(commit='a' * 40, committed='2026-08-01', sets_sha256='a' * 64, generator_sha256='d' * 64,
                                     built_generator_sha256='b' * 64, executed_sha256='c' * 64)
        for rules in GEN3_RULES:
            with self.subTest(rules=rules):
                chosen, why = register.choose_rules(snapshot, rules)
                self.assertEqual(chosen, rules)
                self.assertIn('stated on the command line', why)
        for rules in ('', 'later', 'db93869dcc', 'DB93869D'):
            with self.subTest(rules=rules), self.assertRaisesRegex(ValueError, 'unknown generator rules'):
                register.choose_rules(snapshot, rules)
        with self.assertRaises(ValueError) as unstated:
            register.choose_rules(snapshot)
        for rules in GEN3_RULES:
            self.assertIn(rules, str(unstated.exception))   # the refusal lists what can be stated
        for pin in ST.SEARCH_TABLE_PINS.values():
            matched = replace(snapshot, generator_sha256=pin.generator_sha256)
            self.assertEqual(register.choose_rules(matched)[0], pin.rules)
            for rules in set(GEN3_RULES) - {pin.rules}:
                with self.subTest(pin=pin.name, rules=rules), self.assertRaisesRegex(ValueError, 'whose rules are'):
                    register.choose_rules(matched, rules)


if __name__ == '__main__':
    unittest.main()
