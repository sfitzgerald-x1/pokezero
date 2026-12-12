"""Device catalogs and reverse lookups under the Gen 3 universe latch; plain vocabularies unchanged.

Oracles are independent of the code under test:
- rows: `legacy_row` (test_category_vocab_extension's re-implementation of the pre-extension lookup) and the extension
  layout written out here (row = 1 + tokens + spare rows + position);
- names: the hand-written Gen 3 lists of test_gen3_universe and the closed universe loaded from the dex;
- plain catalog bindings: digests pinned from main's unchanged code before this change.
"""
import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from pokezero.category_vocab import (
    DYNAMIC_POWER_FAMILIES,
    DYNAMIC_POWER_MOVES,
    DYNAMIC_POWER_RANGE,
    CategoryVocabulary,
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
        a = self.abilities.compile_abilities(self.source, self.ext, ability_names=('Levitate',))
        self.assertEqual(a.names, ('', 'damp', 'levitate', 'limber', 'pressure', 'raindish', 'stench', 'trace'))
        self.assertEqual(int(a.device.category[a.ability_id('Stench')]), extension_row(self.ext, 'ability:stench'))
        i = self.items.compile_items(self.source, self.ext, item_names=('Choice Band',))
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
        abilities = public_abilities.compile_abilities(cls.source, v, ability_names=V4_ABILITIES)
        items = public_items.compile_items(cls.source, v)
        species = public_team.compile_species(cls.source, cls.dex, v, abilities)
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


def _normalize_id(value):
    return ''.join(ch for ch in str(value).lower() if ch.isalnum())


if __name__ == '__main__':
    unittest.main()
