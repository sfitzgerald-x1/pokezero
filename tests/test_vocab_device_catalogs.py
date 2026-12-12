"""Device catalogs and reverse lookups under the Gen 3 universe latch; plain vocabularies unchanged.

Oracles are independent of the code under test:
- rows: `legacy_row` (test_category_vocab_extension's re-implementation of the pre-extension lookup) and the extension
  layout written out here (row = 1 + tokens + spare rows + position);
- names: the hand-written Gen 3 lists of test_gen3_universe and the closed universe loaded from the dex;
- plain catalog bindings: digests pinned from main's unchanged code before this change.
"""
import ast
import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pokezero.category_vocab import (
    DYNAMIC_POWER_FAMILIES,
    DYNAMIC_POWER_MOVES,
    DYNAMIC_POWER_RANGE,
    CategoryVocabulary,
    admit_category_vocabulary,
    build_category_vocabulary,
    category_token_at,
)
from _showdown_root import showdown_root
from test_category_vocab_extension import _normalize, _random_strings, legacy_row

HAS_JAX = importlib.util.find_spec('jax') is not None
ROOT = showdown_root()
HAS_SHOWDOWN = (ROOT / 'dist' / 'sim' / 'index.js').exists()

TOKENS = ('move:return', 'move:surf', 'species:blissey', 'species:gengar', 'species:skarmory', 'species:snorlax',
          'species:starmie', 'species:zapdos', 'status:par')
# The default builder's dynamic-power aliases, for the base's own Return only (randbat_vocab.gen3_category_string_aliases).
ALIASES = {f'move:return{p}': 'move:return' for p in range(1, 103)}
EXTENSION = ('move:frustration', 'move:psybeam', 'species:jirachi', 'tt2_move:frustration')
V4_ABILITIES = ('Natural Cure', 'Early Bird', 'Shed Skin', 'Trace', 'Pressure', 'Truant', 'Levitate', 'Arena Trap',
                'Shadow Tag', 'Magnet Pull', 'Shield Dust')   # gpu_engine/v4_encoder.py compile_encoder's extra list
NEW_ABILITIES = ('Damp', 'Illuminate', 'Lightning Rod', 'Rain Dish', 'Stench')


def extension_row(vocabulary, token):
    """Independent extension layout: rows follow the spare block in extension order."""
    return 1 + len(vocabulary.tokens) + vocabulary.oov_buckets + list(vocabulary.extension).index(token)


def expected_row(vocabulary, value):
    key = _normalize(value)
    if key in vocabulary.extension:
        return extension_row(vocabulary, key)
    return legacy_row(vocabulary.tokens, vocabulary.aliases, vocabulary.oov_buckets, value)


class TokenAtTests(unittest.TestCase):
    def setUp(self):
        self.base = CategoryVocabulary(tokens=TOKENS, aliases=dict(ALIASES))
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def test_plain_rows_are_the_legacy_reverse_lookup(self):
        for row in range(-2, self.base.size + 3):
            legacy = self.base.tokens[row - 1] if 1 <= row <= len(self.base.tokens) else None
            self.assertEqual(category_token_at(self.base, row), legacy, row)

    def test_extension_rows_resolve_and_spare_rows_do_not(self):
        offset = 1 + len(TOKENS) + 16
        for row in range(-2, self.ext.size + 3):
            if 1 <= row <= len(TOKENS):
                expected = TOKENS[row - 1]
            elif offset <= row < offset + len(EXTENSION):
                expected = EXTENSION[row - offset]
            else:
                expected = None
            self.assertEqual(category_token_at(self.ext, row), expected, row)


class DynamicPowerTests(unittest.TestCase):
    """`move:frustration102`: the default aliases cover only the base's own moves, so an extension Frustration needs the
    extended vocabulary's collapse; a plain vocabulary keeps hashing it exactly as before."""

    def setUp(self):
        self.base = CategoryVocabulary(tokens=TOKENS, aliases=dict(ALIASES))
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def test_extension_moves_collapse_onto_their_extension_row(self):
        for family in ('move:', 'tt2_move:'):
            row = extension_row(self.ext, f'{family}frustration')
            for power in range(1, 103):
                self.assertEqual(self.ext.encode(f'{family}frustration{power}'), row, (family, power))

    def test_plain_vocabulary_rows_are_unchanged(self):
        probes = [f'{f}{m}{p}' for f in ('move:', 'tt2_move:') for m in ('return', 'frustration') for p in range(0, 105)]
        for value in probes + _random_strings(500):
            self.assertEqual(self.base.encode(value), legacy_row(TOKENS, ALIASES, 16, value), value)

    def test_extended_vocabulary_changes_no_other_row(self):
        # Base Return aliases, out-of-range powers and families without an extension move keep the legacy row.
        collapsed = {f'{f}frustration{p}' for f in ('move:', 'tt2_move:') for p in range(1, 103)}
        probes = [f'{f}{m}{p}' for f in ('move:', 'tt2_move:', 'belief:possible_move:')
                  for m in ('return', 'frustration', 'psybeam') for p in range(0, 105)]
        for value in probes + _random_strings(500):
            if value in collapsed:
                continue
            self.assertEqual(self.ext.encode(value), expected_row(self.ext, value), value)

    def test_rule_mirrors_the_default_alias_builder(self):
        from pokezero.randbat_vocab import DYNAMIC_POWER_MOVE_ALIASES
        self.assertEqual(tuple(DYNAMIC_POWER_MOVES), tuple(DYNAMIC_POWER_MOVE_ALIASES))
        self.assertEqual(tuple(DYNAMIC_POWER_FAMILIES), ('move:', 'tt2_move:'))
        self.assertEqual(tuple(DYNAMIC_POWER_RANGE), tuple(range(1, 103)))


class ReverseLookupCallSiteTests(unittest.TestCase):
    """Each reverse lookup that bounded rows by len(tokens) accepts an extension row and still refuses a spare row."""

    def setUp(self):
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)
        self.spare = 1 + len(TOKENS)   # first spare row

    def test_deep_line_audit(self):
        from pokezero.deep_line_audit import _reverse_lookup
        self.assertEqual(_reverse_lookup(self.ext, extension_row(self.ext, 'move:psybeam')), 'move:psybeam')
        self.assertEqual(_reverse_lookup(self.ext, 2), 'move:surf')
        self.assertIsNone(_reverse_lookup(self.ext, self.spare))
        self.assertIsNone(_reverse_lookup(self.ext, 0))

    def test_v5_python_collection_species_map(self):
        from pokezero.v5_python_collection import _physical
        own = ('snorlax', 'blissey', 'skarmory', 'gengar', 'starmie', 'zapdos')
        foe = ('jirachi', 'snorlax', 'blissey', 'skarmory', 'gengar', 'starmie')
        birth = ([{'set': {'species': s}} for s in own], [{'set': {'species': s}} for s in foe])
        names = [*own, *foe[::-1]]   # tokens 1-6 own team, 7-12 opponent in reverse physical order
        categorical = [[0]] + [[expected_row(self.ext, f'species:{n}')] for n in names]
        old = SimpleNamespace(attention_mask=[True] * 13, categorical_ids=categorical)
        self.assertEqual(_physical(old, birth, 0, self.ext), (0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0))
        categorical[7] = [self.spare]
        with self.assertRaisesRegex(ValueError, 'not enumerated'):
            _physical(old, birth, 0, self.ext)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_v5_collection_opponent_move(self):
        from pokezero import v5_contract as c
        from gpu_engine.v5_collection import _semantic
        def semantic(row):
            facts = SimpleNamespace(move_primary=np.asarray([[row, 0, 0, 0]], np.int32))
            core = SimpleNamespace(requests=[SimpleNamespace(actions=SimpleNamespace(facts=facts))] * 2)
            return _semantic(core, None, np.zeros((1, 2), np.int32), 0, 0, {'catalog': SimpleNamespace(vocabulary=self.ext)})
        self.assertEqual(semantic(extension_row(self.ext, 'move:psybeam')), c.OpponentAction('MOVE', 'psybeam'))
        self.assertEqual(semantic(2), c.OpponentAction('MOVE', 'surf'))
        self.assertIsNone(semantic(self.spare))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_v5_owning_history_own_request(self):
        from gpu_engine.v5_owning_history import _category_text
        self.assertEqual(_category_text(self.ext, extension_row(self.ext, 'species:jirachi'), 'species:'), 'jirachi')
        self.assertEqual(_category_text(self.ext, 3, 'species:'), 'blissey')
        with self.assertRaisesRegex(ValueError, 'own-request-unknown-category'):
            _category_text(self.ext, self.spare, 'species:')
        with self.assertRaisesRegex(ValueError, 'own-request-category-namespace'):
            _category_text(self.ext, extension_row(self.ext, 'move:psybeam'), 'species:')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SyntheticCatalogTests(unittest.TestCase):
    """A vocabulary that enumerates names the set source lacks: a plain one never widens a catalog (its name space is
    the source plus the explicit extras, as before), an extended one adds exactly the names it enumerates."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import public_abilities, public_belief, public_items
        from pokezero.randbat import (Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant,
                                      RandbatSourceMetadata)
        rows = {}
        for i, (species, ability, item) in enumerate([('Ditto', 'Limber', 'Leftovers'), ('Absol', 'Pressure', 'Lum Berry')]):
            v = Gen3RandbatVariant(str(i), 'fixture', species, 'fixture', 80, ('Rest', 'Protect', 'Body Slam', 'Transform'),
                                   ability, item)
            rows[species.lower()] = Gen3RandbatSpeciesUniverse(species, 80, (v,))
        cls.source = public_belief.compile_source(Gen3RandbatSource(
            RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'catalog-fixture'), rows))
        cls.abilities, cls.items = public_abilities, public_items
        tokens = ('ability:limber', 'belief:possible_ability:damp', 'belief:possible_ability:limber',
                  'belief:possible_item:leftovers', 'belief:possible_item:mail')
        cls.plain = CategoryVocabulary(tokens=tokens)
        cls.ext = build_category_vocabulary(tokens, extension=('ability:stench', 'belief:possible_ability:raindish',
                                                               'belief:possible_item:chestoberry'))

    def test_plain_name_spaces_are_the_source_and_extras(self):
        a = self.abilities.compile_abilities(self.source, self.plain, ability_names=('Levitate',))
        self.assertEqual(a.names, ('', 'levitate', 'limber', 'pressure', 'trace'))
        i = self.items.compile_items(self.source, self.plain, item_names=('Choice Band',))
        self.assertEqual(i.names, ('', 'choiceband', 'leftovers', 'lumberry'))
        with self.assertRaisesRegex(ValueError, 'ability outside frozen public namespace'):
            a.ability_id('Damp')
        with self.assertRaisesRegex(ValueError, 'outside frozen public item namespace'):
            i.item_id('Mail')

    def test_extended_name_spaces_add_every_enumerated_name(self):
        a = self.abilities.compile_abilities(self.source, self.ext, ability_names=('Levitate',), observation_only=True)
        self.assertEqual(a.names, ('', 'damp', 'levitate', 'limber', 'pressure', 'raindish', 'stench', 'trace'))
        self.assertEqual(int(a.device.category[a.ability_id('Stench')]), extension_row(self.ext, 'ability:stench'))
        i = self.items.compile_items(self.source, self.ext, item_names=('Choice Band',), observation_only=True)
        self.assertEqual(i.names, ('', 'chestoberry', 'choiceband', 'leftovers', 'lumberry', 'mail'))
        self.assertEqual(int(i.device.category[i.item_id('Chesto Berry')]),
                         extension_row(self.ext, 'belief:possible_item:chestoberry'))


# Catalog bindings of main's unchanged code (before this change) for the default vocabularies, from the pinned
# Showdown checkout: (abilities with the v4 encoder's extra names, items, species, moves, types, actions), as the
# hex of the eight big-endian uint32 binding words. Key: (include_turn_merged, include_feature_pack_v4).
PINNED_PLAIN_BINDINGS = {
    (False, False): (
        'b1bb531bc8ba02d1caa11b894eea9fe1ae987319ca4b2cb31762efa61600ec28',   # abilities
        'a320f08a3b7df67613aa5b7f2107248953b3e4c0cc76b2de4a630c3d981603db',   # items
        '4a00dbc3359d0748ea6af77629af65d0e5f208d19670eda715a253b71640f306',   # species
        '650f039e0a5826cd2c27fad3eeec802a767bab145f8d54ee1abbaef2421d42dc',   # moves
        'cab3031f7aa267c74686c277308b8673ad679ab0c442c83f9b267275c98a2a99',   # types
        '8e1197eb5934ce0036499e0553a46918131ea09fbd0b05cd3a6c98aae75198f8',   # actions
    ),
    (False, True): (
        '63e0e7a7247a9c475d71e6a471f1d2298b658cbd361fb9d6c159dcbcc03615e7',   # abilities
        '5d561ae8809b72aba566e0792fa1db903d0af1b531f1aeb9a936c5f861bf4890',   # items
        'a7ccd35c30b01b60948a373a672333d3a82132b0b816bfd710287ada84100555',   # species
        '46029e2506b33d35542a7f08a05746915ad84bfc0961c1dc2504e382d58cab2f',   # moves
        '7771f094ec9c815d8e6d9161e3923afb1000e5961cc7725dfb820359c7dffb78',   # types
        '27dec8c1b0c682634630b9d6e2193fa58b702d36b8b159df3aff99746e0a3dfe',   # actions
    ),
    (True, False): (
        'a973eac4ae9a460cc5a449b6bfdf32eba14ceade655ad7fcdfc445e6d9191b1e',   # abilities
        '387f47bee9beabbf5548fd6b33bf1cd5a451d3faa564ce4d5e13528f872f5d1a',   # items
        'fefd3a8e0a11ea5372433263016f471439998479a6f6af240743fa50a5b5a6a4',   # species
        '447843cf2f98df27c155297b91abb93832d8e272a25e40f1cf5c125527681be4',   # moves
        '00a3f862d7e566a0516255d0182d5f3672dc7d62c15be07538e4755675f5e6f9',   # types
        '80fb606f6c9c5869f821c9d05c9829ddf3a8e5fcf8be9675d63b8ec14eca5348',   # actions
    ),
    (True, True): (
        '2c680744c0be4b614c6ac29d32d358af21e3bf0171e07e9f4bc3203c4927cb32',   # abilities
        '3b3dc7c825947514d7446fdcffe42da747ab971727029ccfc84a79c69ee84e88',   # items
        'f4362c656a67bb857b63c0fcb6a456131d494a060a377507ccd51f441ac867f3',   # species
        '5bec964bcf97d4afb39a2804649be933a99070e2f21ad8e0e305a1adab823953',   # moves
        'd5a015ec613d9b30401b3ce4a55c232915e7f7e2f2631f9b1420c9d205ea29d0',   # types
        '43a2c06d6bccab4b1cf7a6c0d97994bfbd552249dffa431c8e922b8fdc8c5f16',   # actions
    ),
}


@unittest.skipUnless(HAS_SHOWDOWN and HAS_JAX, f'needs JAX and a built Showdown checkout under {ROOT}')
class DeviceCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import public_abilities, public_belief, public_items, public_team
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.gen3_universe import load_gen3_universe
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        cls.source = public_belief.compile_source(load_gen3_randbat_source_cached(ROOT))
        cls.dex = load_showdown_dex_cached(ROOT)
        cls.universe = load_gen3_universe(ROOT)
        cls.mods = public_abilities, public_items, public_team
        cls.vocab = {}
        cls.cat = {}
        for key in ((False, False), (True, True)):
            for latched in (False, True):
                v = gen3_category_vocabulary(ROOT, include_turn_merged=key[0], include_feature_pack_v4=key[1],
                                             include_gen3_universe=latched)
                cls.vocab[key, latched] = v
                cls.cat[key, latched] = cls.compile(v)

    @classmethod
    def compile(cls, v):
        public_abilities, public_items, public_team = cls.mods
        ack = {'observation_only': True} if v.extension else {}   # a plain vocabulary is compiled exactly as before
        abilities = public_abilities.compile_abilities(cls.source, v, ability_names=V4_ABILITIES, **ack)
        items = public_items.compile_items(cls.source, v, **ack)
        species = public_team.compile_species(cls.source, cls.dex, v, abilities, **ack)
        return SimpleNamespace(abilities=abilities, items=items, species=species)

    def test_plain_bindings_equal_main(self):
        from gpu_engine import private_actions, public_moves, public_types
        from pokezero.randbat_vocab import gen3_category_vocabulary
        words = lambda a: np.asarray(a).astype('>u4').tobytes().hex()
        self.assertEqual(len(PINNED_PLAIN_BINDINGS), 4)
        for key, pinned in PINNED_PLAIN_BINDINGS.items():
            v = gen3_category_vocabulary(ROOT, include_turn_merged=key[0], include_feature_pack_v4=key[1])
            self.assertEqual(v.extension, ())
            c = self.cat[key, False] if (key, False) in self.cat else self.compile(v)
            moves = public_moves.compile_moves(self.source, self.dex, v)
            types = public_types.compile_types(c.species, self.dex, v)
            actions = private_actions.compile_actions(self.dex, v)
            actual = tuple(words(x) for x in (c.abilities.device.binding, c.items.device.binding,
                                              c.species.device.binding, moves.device.binding, types.device.binding,
                                              actions.device.binding))
            self.assertEqual(actual, pinned, key)

    def test_latched_ability_catalog_covers_every_gen3_ability(self):
        for key in ((False, False), (True, True)):
            v, c = self.vocab[key, True], self.cat[key, True]
            for ability in (*self.universe.abilities, *NEW_ABILITIES):
                i = c.abilities.ability_id(ability)
                self.assertEqual(int(c.abilities.device.category[i]), expected_row(v, f'ability:{_normalize_id(ability)}'))
            self.assertEqual(len(c.abilities.names) - 1, 76)

    def test_latched_item_catalog_covers_every_battle_item(self):
        from test_gen3_universe import EXPECTED_BATTLE_ITEMS
        for key in ((False, False), (True, True)):
            v, c = self.vocab[key, True], self.cat[key, True]
            for item in EXPECTED_BATTLE_ITEMS:
                i = c.items.item_id(item)
                row = int(c.items.device.category[i])
                self.assertEqual(row, expected_row(v, f'belief:possible_item:{item}'))
                self.assertIsNotNone(category_token_at(v, row), item)
            self.assertEqual(set(c.items.names[1:]), set(EXPECTED_BATTLE_ITEMS))

    def test_items_without_a_battle_effect_stay_outside_the_namespace(self):
        from test_gen3_universe import EXPECTED_INERT_ITEMS
        for key in ((False, False), (True, True)):
            for latched in (False, True):
                for item in EXPECTED_INERT_ITEMS:
                    with self.assertRaisesRegex(ValueError, 'outside frozen public item namespace'):
                        self.cat[key, latched].items.item_id(item)

    def test_species_catalog_covers_every_gen3_species_with_its_row(self):
        for key in ((False, False), (True, True)):
            for latched in (False, True):
                v, c = self.vocab[key, latched], self.cat[key, latched]
                for species in self.universe.species:
                    name = self.universe.names[species]
                    i = c.species.species_id(name)
                    row = int(c.species.device.species_category[i])
                    self.assertEqual(row, expected_row(v, f'species:{name}'), (key, latched, name))
                    if latched:
                        self.assertIsNotNone(category_token_at(v, row), name)

    def test_plain_catalogs_refuse_what_they_refused_before(self):
        for key in ((False, False), (True, True)):
            c = self.cat[key, False]
            for ability in NEW_ABILITIES:
                with self.assertRaisesRegex(ValueError, 'ability outside frozen public namespace'):
                    c.abilities.ability_id(ability)
            for item in ('Chesto Berry', 'Mail', 'Quick Claw', 'Razz Berry'):
                with self.assertRaisesRegex(ValueError, 'outside frozen public item namespace'):
                    c.items.item_id(item)

    def test_wire_lines_naming_new_abilities_and_a_berry(self):
        """Design test 6: Damp, Rain Dish and a Gen 3 berry on the public wire: accepted with the latch, refused
        without it, exactly as before."""
        from gpu_engine import public_items, public_switch_protocol
        registry = SimpleNamespace(encounters=((), ()))
        lines = ('|-ability|p2a: Golduck|Damp', '|-heal|p2a: Tentacruel|60/100|[from] ability: Rain Dish')
        for key in ((False, False), (True, True)):
            latched, plain = self.cat[key, True], self.cat[key, False]
            for line, name in zip(lines, ('damp', 'raindish')):
                facts = public_switch_protocol.lexical_facts(line, registry, species_catalog=latched.species,
                                                             abilities=latched.abilities)
                self.assertEqual(facts.confirmed_ability, latched.abilities.ids[name])
                with self.assertRaisesRegex(ValueError, 'ability outside frozen public namespace'):
                    public_switch_protocol.lexical_facts(line, registry, species_catalog=plain.species,
                                                         abilities=plain.abilities)
            berry = '|-enditem|p2a: Snorlax|Chesto Berry|[eat]'
            projected = public_items.project_line(berry, items=latched.items)
            self.assertEqual([f[2] for f in projected.facts], [latched.items.ids['chestoberry']])
            with self.assertRaisesRegex(ValueError, 'outside frozen public item namespace'):
                public_items.project_line(berry, items=plain.items)


class DynamicPowerProtectionTests(unittest.TestCase):
    """The collapse rule only fills strings the base left unresolved, for Return and Frustration alike."""

    def test_resolved_base_suffix_strings_keep_their_rows(self):
        # A suffixed string that the base enumerates as a literal token, and one that a base alias already resolves
        # onto another move: both keep their base rows, while the other suffixes collapse onto the extension row.
        tokens = ('move:frustration7', 'move:surf', 'species:snorlax', 'tt2_move:frustration7', 'tt2_move:surf')
        aliases = {'move:frustration102': 'move:surf', 'tt2_move:frustration102': 'tt2_move:surf'}
        base = build_category_vocabulary(tokens, aliases=aliases)
        ext = build_category_vocabulary(tokens, aliases=aliases, extension=('move:frustration', 'tt2_move:frustration'))
        self.assertEqual(ext.tokens, base.tokens)
        legacy = lambda value: legacy_row(base.tokens, aliases, 16, value)
        for family in ('move:', 'tt2_move:'):
            literal, alias = f'{family}frustration7', f'{family}frustration102'
            self.assertEqual(base.encode(literal), legacy(literal))
            self.assertEqual(ext.encode(literal), legacy(literal), literal)
            self.assertEqual(ext.encode(literal), base.tokens.index(literal) + 1)
            self.assertEqual(base.encode(alias), legacy(alias))
            self.assertEqual(ext.encode(alias), legacy(alias), alias)
            self.assertEqual(ext.encode(alias), base.tokens.index(f'{family}surf') + 1)
            row = extension_row(ext, f'{family}frustration')
            for power in DYNAMIC_POWER_RANGE:
                if power not in (7, 102):
                    self.assertEqual(ext.encode(f'{family}frustration{power}'), row, (family, power))

    def test_extension_return_and_frustration_both_collapse_under_both_prefixes(self):
        # Neither move is in the base, so no default alias covers either: the extension rule must collapse both.
        tokens = ('move:surf', 'species:snorlax', 'tt2_move:surf')
        extension = ('move:return', 'move:frustration', 'tt2_move:return', 'tt2_move:frustration')
        ext = build_category_vocabulary(tokens, extension=extension)
        for family in ('move:', 'tt2_move:'):
            for move in ('return', 'frustration'):
                row = extension_row(ext, f'{family}{move}')
                self.assertEqual(ext.encode(f'{family}{move}'), row)
                for power in range(1, 103):
                    self.assertEqual(ext.encode(f'{family}{move}{power}'), row, (family, move, power))
                for power in (0, 103):   # outside the rule: the legacy spare-row hash
                    value = f'{family}{move}{power}'
                    self.assertEqual(ext.encode(value), legacy_row(ext.tokens, {}, 16, value), value)


class IntegerRowTests(unittest.TestCase):
    """Reverse lookups take integer rows only. A fractional category raises TypeError, as the lookups did before this
    change when they indexed the token tuple directly; it never truncates onto a valid row. Latch off and on."""

    OWN = ('snorlax', 'blissey', 'skarmory', 'gengar', 'starmie', 'zapdos')
    FOE = ('zapdos', 'snorlax', 'blissey', 'skarmory', 'gengar', 'starmie')

    def setUp(self):
        self.base = CategoryVocabulary(tokens=TOKENS, aliases=dict(ALIASES))
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def test_integer_scalars_are_accepted(self):
        for v in (self.base, self.ext):
            for row in (3, np.int64(3), np.int32(3), np.uint8(3)):
                self.assertEqual(category_token_at(v, row), 'species:blissey', (type(row), v))
            self.assertEqual(category_token_at(v, True), TOKENS[0])
        row = extension_row(self.ext, 'species:jirachi')
        self.assertEqual(category_token_at(self.ext, np.int64(row)), 'species:jirachi')

    def test_non_integer_rows_raise_type_error(self):
        for v in (self.base, self.ext):
            for row in (1.75, 3.0, np.float64(3.0), np.float32(1.75), '3', None):
                with self.assertRaises(TypeError, msg=repr(row)):
                    category_token_at(v, row)

    def test_python_collection_species_map_refuses_a_fractional_category(self):
        # Every row plus a fraction truncates to the correct species: integer coercion would silently give a label.
        from pokezero.v5_python_collection import _physical
        birth = ([{'set': {'species': s}} for s in self.OWN], [{'set': {'species': s}} for s in self.FOE])
        names = [*self.OWN, *self.FOE[::-1]]
        for v in (self.base, self.ext):
            rows = [[0]] + [[expected_row(v, f'species:{n}')] for n in names]
            old = SimpleNamespace(attention_mask=[True] * 13, categorical_ids=rows)
            self.assertEqual(_physical(old, birth, 0, v), (0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0))
            for fractional in (0.75, np.float64(0.25)):
                bad = SimpleNamespace(attention_mask=[True] * 13,
                                      categorical_ids=[[0]] + [[r[0] + fractional] for r in rows[1:]])
                with self.assertRaises(TypeError):
                    _physical(bad, birth, 0, v)
            numpy_rows = SimpleNamespace(attention_mask=[True] * 13,
                                         categorical_ids=[[np.int64(r[0])] for r in rows])
            self.assertEqual(_physical(numpy_rows, birth, 0, v), (0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0))

    def test_deep_line_audit_refuses_a_fractional_category(self):
        from pokezero.deep_line_audit import _reverse_lookup
        for v in (self.base, self.ext):
            self.assertEqual(_reverse_lookup(v, np.int64(2)), 'move:surf')
            with self.assertRaises(TypeError):
                _reverse_lookup(v, 2.75)


REFUSED = 'extended category vocabulary refused'
# The masks of an existing v4 encoder fixture (tests/test_depthn_phase_d_transform_constructor.py).
ENCODER_MASKS = dict(exact_state=True, feature_pack_last_move=True, investment_belief_narrowing=False,
                     item_belief_narrowing=False, stats_block=True, tier2_investment=True, tier2_residuals=True,
                     transition_token_budget=0)


class AdmissionGuardTests(unittest.TestCase):
    """Fail-closed admission. Each guarded entry point refuses an extended vocabulary unless the caller passes exactly
    observation_only=True. The arguments other than the vocabulary are placeholders: the guard runs first."""

    def setUp(self):
        self.plain = CategoryVocabulary(tokens=TOKENS, aliases=dict(ALIASES))
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def refuses(self, call):
        with self.assertRaisesRegex(ValueError, REFUSED):
            call()
        for not_true in (1, 'yes', None):   # only exactly True acknowledges
            with self.assertRaisesRegex(ValueError, REFUSED):
                call(observation_only=not_true)

    def test_shared_guard(self):
        self.assertIs(admit_category_vocabulary(self.plain), self.plain)
        self.assertIs(admit_category_vocabulary(self.ext, observation_only=True), self.ext)
        self.refuses(lambda **k: admit_category_vocabulary(self.ext, **k))
        self.assertIn('not battle-mechanics support', self.capture(lambda: admit_category_vocabulary(self.ext)))

    def capture(self, call):
        try:
            call()
        except ValueError as error:
            return str(error)
        self.fail('not refused')

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_v4_encoder_refuses(self):
        from gpu_engine import v4_encoder
        self.refuses(lambda **k: v4_encoder.compile_encoder(None, None, self.ext, checkpoint_sha256='a' * 64,
                                                            feature_masks=dict(ENCODER_MASKS), **k))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_move_catalog_refuses(self):
        from gpu_engine import public_moves
        self.refuses(lambda **k: public_moves.compile_moves(None, None, self.ext, **k))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_ability_catalog_refuses(self):
        from gpu_engine import public_abilities
        self.refuses(lambda **k: public_abilities.compile_abilities(None, self.ext, **k))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_item_catalog_refuses(self):
        from gpu_engine import public_items
        self.refuses(lambda **k: public_items.compile_items(None, self.ext, **k))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_species_catalog_refuses(self):
        from gpu_engine import public_team
        self.refuses(lambda **k: public_team.compile_species(None, None, self.ext, None, **k))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_type_catalog_refuses(self):
        from gpu_engine import public_types
        self.refuses(lambda **k: public_types.compile_types(None, None, self.ext, **k))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_action_catalog_refuses(self):
        from gpu_engine import private_actions
        self.refuses(lambda **k: private_actions.compile_actions(None, self.ext, **k))

    def test_observation_encode_refuses(self):
        from pokezero.showdown import observation_from_player_state
        self.refuses(lambda **k: observation_from_player_state(None, category_vocab=self.ext, **k))

    def test_local_showdown_env_refuses(self):
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
        with self.assertRaisesRegex(ValueError, REFUSED):
            LocalShowdownEnv(LocalShowdownConfig(category_vocab=self.ext, set_belief_source=False))
        env = LocalShowdownEnv(LocalShowdownConfig(category_vocab=self.plain, set_belief_source=False))   # no bridge yet
        self.assertIs(env.config.category_vocab, self.plain)

    def test_no_source_outside_tests_passes_the_acknowledgement(self):
        """Every observation_only keyword in src/, gpu_engine/ and scripts/ either forwards the caller's own
        observation_only parameter or is False, and every observation_only parameter defaults to False."""
        root = Path(__file__).resolve().parents[1]
        forwarded = lambda n: isinstance(n, ast.Name) and n.id == 'observation_only'
        false = lambda n: isinstance(n, ast.Constant) and n.value is False
        offenders, seen = [], 0
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((root / top).rglob('*.py')):
                text = path.read_text(encoding='utf-8')
                if 'observation_only' not in text:
                    continue
                for node in ast.walk(ast.parse(text)):
                    if isinstance(node, ast.keyword) and node.arg == 'observation_only':
                        seen += 1
                        if not (forwarded(node.value) or false(node.value)):
                            offenders.append(f'{path.relative_to(root)}:{node.value.lineno}')
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                        a = node.args
                        positional = list(zip(a.args[len(a.args) - len(a.defaults):], a.defaults))
                        for arg, default in positional + list(zip(a.kwonlyargs, a.kw_defaults)):
                            if arg.arg == 'observation_only':
                                seen += 1
                                if default is None or not false(default):
                                    offenders.append(f'{path.relative_to(root)}:{arg.lineno}')
        self.assertEqual(offenders, [])
        self.assertGreaterEqual(seen, 16)   # the guarded definitions and the encoder's forwarding calls were found


@unittest.skipUnless(HAS_SHOWDOWN and HAS_JAX, f'needs JAX and a built Showdown checkout under {ROOT}')
class AcknowledgedCompilationTests(unittest.TestCase):
    """With observation_only=True the latched vocabulary compiles: the catalogs PR 5 widened, the move, type and
    action catalogs, and the whole v4 encoder (which forwards the acknowledgement to its catalogs)."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import public_belief
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        cls.raw = load_gen3_randbat_source_cached(ROOT)
        cls.source = public_belief.compile_source(cls.raw)
        cls.dex = load_showdown_dex_cached(ROOT)
        cls.vocab = gen3_category_vocabulary(ROOT, include_gen3_universe=True)
        cls.plain = gen3_category_vocabulary(ROOT)
        assert cls.vocab.extension and not cls.plain.extension

    def test_move_type_and_action_catalogs_accept_with_the_acknowledgement(self):
        from gpu_engine import private_actions, public_abilities, public_moves, public_team, public_types
        v = self.vocab
        moves = public_moves.compile_moves(self.source, self.dex, v, observation_only=True)
        self.assertEqual(int(moves.device.last_category[moves.ids['surf']]), expected_row(v, 'move:surf'))
        abilities = public_abilities.compile_abilities(self.source, v, ability_names=V4_ABILITIES, observation_only=True)
        species = public_team.compile_species(self.source, self.dex, v, abilities, observation_only=True)
        public_types.compile_types(species, self.dex, v, observation_only=True)
        actions = private_actions.compile_actions(self.dex, v, observation_only=True)
        self.assertEqual(int(actions.device.category_count), v.size)

    def test_v4_encoder_accepts_with_the_acknowledgement_and_refuses_without(self):
        from gpu_engine import v4_encoder
        compile_ = lambda v, **k: v4_encoder.compile_encoder(self.source, self.dex, v, checkpoint_sha256='a' * 64,
                                                             feature_masks=dict(ENCODER_MASKS), **k)
        with self.assertRaisesRegex(ValueError, REFUSED):
            compile_(self.vocab)
        catalog = compile_(self.vocab, observation_only=True)
        self.assertEqual(catalog.abilities.ability_id('Damp'), catalog.abilities.ids['damp'])
        self.assertEqual(catalog.items.item_id('Chesto Berry'), catalog.items.ids['chestoberry'])
        plain = compile_(self.plain)
        with self.assertRaisesRegex(ValueError, 'ability outside frozen public namespace'):
            plain.abilities.ability_id('Damp')


# A real own request whose ability (Damp) and item (Chesto Berry) have extension rows in the latched vocabulary.
DAMP_CHESTO_REQUEST = {
    'active': [{'moves': [
        {'move': 'Surf', 'id': 'surf', 'pp': 24, 'maxpp': 24, 'target': 'normal', 'disabled': False},
        {'move': 'Ice Beam', 'id': 'icebeam', 'pp': 16, 'maxpp': 16, 'target': 'normal', 'disabled': False},
        {'move': 'Hypnosis', 'id': 'hypnosis', 'pp': 32, 'maxpp': 32, 'target': 'normal', 'disabled': False},
        {'move': 'Psychic', 'id': 'psychic', 'pp': 15, 'maxpp': 16, 'target': 'normal', 'disabled': False},
    ]}],
    'side': {'name': 'p1', 'id': 'p1', 'pokemon': [
        {'ident': 'p1: Golduck', 'details': 'Golduck, L84, M', 'condition': '262/262', 'active': True,
         'stats': {'atk': 172, 'def': 179, 'spa': 216, 'spd': 186, 'spe': 199},
         'moves': ['surf', 'icebeam', 'hypnosis', 'psychic'], 'baseAbility': 'damp', 'item': 'leftovers',
         'pokeball': 'pokeball'},
        {'ident': 'p1: Snorlax', 'details': 'Snorlax, L76, F', 'condition': '404/404 slp', 'active': False,
         'stats': {'atk': 214, 'def': 146, 'spa': 146, 'spd': 214, 'spe': 70},
         'moves': ['rest', 'bodyslam', 'curse', 'earthquake'], 'baseAbility': 'immunity', 'item': 'chestoberry',
         'pokeball': 'pokeball'},
    ]},
    'rqid': 7,
}


@unittest.skipUnless(HAS_SHOWDOWN and HAS_JAX, f'needs JAX and a built Showdown checkout under {ROOT}')
class OwnRequestHistoryTests(unittest.TestCase):
    """The real own-request inverse (gpu_engine/v5_owning_history.py _request), not only its extracted helper, on a
    request whose Damp and Chesto Berry rows are extension rows; the inverse re-parses its own output and must match."""

    def test_request_with_damp_and_chesto_berry_round_trips(self):
        from gpu_engine import private_actions, v5_owning_history
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        v = gen3_category_vocabulary(ROOT, include_gen3_universe=True)
        dex = load_showdown_dex_cached(ROOT)
        for token in ('belief:possible_ability:damp', 'belief:possible_item:chestoberry'):
            self.assertGreaterEqual(v.encode(token), v.base_size, token)   # the fixture exercises extension rows
            self.assertEqual(category_token_at(v, v.encode(token)), token)
        actions = private_actions.compile_actions(dex, v, observation_only=True)
        facts = private_actions.parse_action_facts(DAMP_CHESTO_REQUEST, owner_side=0, vocabulary=v, catalog=actions)
        batch = lambda nt: type(nt)(*(np.asarray(x)[None] for x in nt))
        facts = facts._replace(request=batch(facts.request), team=batch(facts.team),
                               mechanics=np.asarray(facts.mechanics)[None])
        mons = DAMP_CHESTO_REQUEST['side']['pokemon']
        engine_moves = ('', *sorted({m for mon in mons for m in mon['moves']}))
        original = np.zeros((1, 6, 4), np.int32)
        for i, mon in enumerate(mons):
            original[0, i, :len(mon['moves'])] = [engine_moves.index(m) for m in mon['moves']]
        core = SimpleNamespace(
            requests=[SimpleNamespace(actions=SimpleNamespace(facts=facts, admitted=np.asarray([True])))],
            orders=[SimpleNamespace(request_to_physical=np.asarray([[0, 1, 2, 3, 4, 5]], np.int32))],
            originals=[SimpleNamespace(moves=original)])
        text = v5_owning_history._request(core, 0, 0, SimpleNamespace(vocabulary=v, actions=actions),
                                          {'vocabulary': {'moves': list(engine_moves)}})
        out = json.loads(text)
        rows = out['side']['pokemon']
        self.assertEqual([r['baseAbility'] for r in rows], ['damp', 'immunity'])
        self.assertEqual([r['item'] for r in rows], ['leftovers', 'chestoberry'])
        self.assertEqual([r['ident'] for r in rows], ['p1: golduck', 'p1: snorlax'])
        self.assertEqual([r['condition'] for r in rows], ['262/262', '404/404 slp'])
        self.assertEqual([r['moves'] for r in rows], [mon['moves'] for mon in mons])
        self.assertEqual([m['id'] for m in out['active'][0]['moves']], ['surf', 'icebeam', 'hypnosis', 'psychic'])
        self.assertEqual(out['rqid'], 7)


def _normalize_id(value):
    return ''.join(ch for ch in str(value).lower() if ch.isalnum())


if __name__ == '__main__':
    unittest.main()
