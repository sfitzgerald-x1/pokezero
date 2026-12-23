"""The Gen 3 universe latch under unconditional refusal; plain vocabularies and catalogs unchanged.

An extended vocabulary refuses every non-empty string-to-row lookup (encode, is_enumerated, the row index the device
catalogs read), always: no encoder, catalog or observation is built from one. Its rows, catalog arrays and reverse
lookups come only from the inspection builders (pokezero.vocab_extension_inspection), which read the private accessor
category_vocab._extended_row_index. RefusalTests and EntryPointRefusalTests check the refusal; the rest check the rows
and catalog arrays through the inspection builders, and that plain vocabularies and the real reverse lookups are
unchanged.

Oracles are independent of the code under test:
- rows: `legacy_row` (test_category_vocab_extension's re-implementation of the pre-extension lookup) and the extension
  layout written out here (row = 1 + tokens + spare rows + position);
- names: the hand-written Gen 3 lists of test_gen3_universe and the closed universe loaded from the dex;
- plain catalog bindings: digests pinned from main's code before this change (generation 1); the move binding of
  generation 2 (the Pressure PP target correction, source commit 45bd6428941f) replaces element 3 only.
"""
import asyncio
import contextvars
import dataclasses
import importlib.util
import json
import threading
import unittest
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np

from pokezero import category_vocab
from pokezero import vocab_extension_inspection as inspection
from pokezero.dex import normalize_id
from pokezero.category_vocab import (
    DYNAMIC_POWER_FAMILIES,
    DYNAMIC_POWER_MOVES,
    DYNAMIC_POWER_RANGE,
    EXTENDED_VOCABULARY_REFUSAL,
    CategoryVocabulary,
    ExtendedCategoryVocabulary,
    _extended_row_index,
    build_category_vocabulary,
    category_token_at,
)
from _showdown_root import showdown_root
from test_category_vocab_extension import _normalize, _random_strings, legacy_row
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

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


REFUSED = 'extended category vocabulary refused'
# The masks of an existing v4 encoder fixture (tests/test_depthn_phase_d_transform_constructor.py).
ENCODER_MASKS = dict(exact_state=True, feature_pack_last_move=True, investment_belief_narrowing=False,
                     item_belief_narrowing=False, stats_block=True, tier2_investment=True, tier2_residuals=True,
                     transition_token_budget=0)


def row(vocabulary, value):
    """An extended vocabulary's row for ``value``, through the inspection builder (its own lookups always refuse)."""
    return inspection.rows(vocabulary, (value,))[0]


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
        for r in range(-2, self.base.size + 3):
            legacy = self.base.tokens[r - 1] if 1 <= r <= len(self.base.tokens) else None
            self.assertEqual(category_token_at(self.base, r), legacy, r)

    def test_extension_rows_resolve_and_spare_rows_do_not(self):
        offset = 1 + len(TOKENS) + 16
        expected = []
        for r in range(-2, self.ext.size + 3):
            if 1 <= r <= len(TOKENS):
                expected.append(TOKENS[r - 1])
            elif offset <= r < offset + len(EXTENSION):
                expected.append(EXTENSION[r - offset])
            else:
                expected.append(None)
            self.assertEqual(category_token_at(self.ext, r), expected[-1], r)
        # The inspection builder's reverse lookup is the same inverse.
        self.assertEqual(inspection.tokens_at(self.ext, range(-2, self.ext.size + 3)), tuple(expected))
        for token in EXTENSION:
            self.assertEqual(inspection.tokens_at(self.ext, (row(self.ext, token),)), (token,))


class DynamicPowerTests(unittest.TestCase):
    """`move:frustration102`: the default aliases cover only the base's own moves, so an extension Frustration needs the
    extended vocabulary's collapse; a plain vocabulary keeps hashing it exactly as before."""

    def setUp(self):
        self.base = CategoryVocabulary(tokens=TOKENS, aliases=dict(ALIASES))
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def test_extension_moves_collapse_onto_their_extension_row(self):
        for family in ('move:', 'tt2_move:'):
            r = extension_row(self.ext, f'{family}frustration')
            for power in range(1, 103):
                self.assertEqual(row(self.ext, f'{family}frustration{power}'), r, (family, power))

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
            self.assertEqual(row(self.ext, value), expected_row(self.ext, value), value)

    def test_rule_mirrors_the_default_alias_builder(self):
        from pokezero.randbat_vocab import DYNAMIC_POWER_MOVE_ALIASES
        self.assertEqual(tuple(DYNAMIC_POWER_MOVES), tuple(DYNAMIC_POWER_MOVE_ALIASES))
        self.assertEqual(tuple(DYNAMIC_POWER_FAMILIES), ('move:', 'tt2_move:'))
        self.assertEqual(tuple(DYNAMIC_POWER_RANGE), tuple(range(1, 103)))


class ReverseLookupCallSiteTests(unittest.TestCase):
    """The real reverse lookups (deep-line audit, Python collection species map, v5 opponent-move label; the own-request
    history in OwnRequestHistoryTests) are unchanged from main and keep refusing extension rows. Nothing can hand them
    one, because nothing encodes with an extended vocabulary; the inspection builder is where extension rows resolve."""

    def setUp(self):
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)
        self.spare = 1 + len(TOKENS)   # first spare row

    def test_deep_line_audit(self):
        from pokezero.deep_line_audit import _reverse_lookup
        psybeam = extension_row(self.ext, 'move:psybeam')
        self.assertIsNone(_reverse_lookup(self.ext, psybeam))   # unchanged: extension rows refused
        self.assertEqual(inspection.tokens_at(self.ext, (psybeam,)), ('move:psybeam',))
        self.assertEqual(_reverse_lookup(self.ext, 2), 'move:surf')
        self.assertIsNone(_reverse_lookup(self.ext, self.spare))
        self.assertIsNone(_reverse_lookup(self.ext, 0))

    def test_v5_python_collection_species_map(self):
        from pokezero.v5_python_collection import _physical
        own = ('snorlax', 'blissey', 'skarmory', 'gengar', 'starmie', 'zapdos')
        def physical(foe, override=None):
            birth = ([{'set': {'species': s}} for s in own], [{'set': {'species': s}} for s in foe])
            names = [*own, *foe[::-1]]   # tokens 1-6 own team, 7-12 opponent in reverse physical order
            categorical = [[0]] + [[expected_row(self.ext, f'species:{n}')] for n in names]
            if override is not None:
                categorical[7] = [override]
            return _physical(SimpleNamespace(attention_mask=[True] * 13, categorical_ids=categorical), birth, 0, self.ext)
        base_foe = ('zapdos', 'snorlax', 'blissey', 'skarmory', 'gengar', 'starmie')
        self.assertEqual(physical(base_foe), (0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0))
        with self.assertRaisesRegex(ValueError, 'not enumerated'):   # unchanged: an extension species row is refused
            physical(('jirachi', 'snorlax', 'blissey', 'skarmory', 'gengar', 'starmie'))
        with self.assertRaisesRegex(ValueError, 'not enumerated'):
            physical(base_foe, override=self.spare)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_v5_collection_opponent_move(self):
        from pokezero import v5_contract as c
        from gpu_engine.v5_collection import _semantic
        def semantic(r):
            facts = SimpleNamespace(move_primary=np.asarray([[r, 0, 0, 0]], np.int32))
            core = SimpleNamespace(requests=[SimpleNamespace(actions=SimpleNamespace(facts=facts))] * 2)
            return _semantic(core, None, np.zeros((1, 2), np.int32), 0, 0, {'catalog': SimpleNamespace(vocabulary=self.ext)})
        self.assertIsNone(semantic(extension_row(self.ext, 'move:psybeam')))   # unchanged: label omitted, not refused
        self.assertEqual(semantic(2), c.OpponentAction('MOVE', 'surf'))
        self.assertIsNone(semantic(self.spare))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SyntheticCatalogTests(unittest.TestCase):
    """A vocabulary that enumerates names the set source lacks: the live catalog compilers refuse an extended one and
    never widen a plain one (its name space is the source plus the explicit extras, as before); the inspection builders
    return the extended name spaces as arrays."""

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

    def test_the_live_compilers_refuse_an_extended_vocabulary(self):
        with self.assertRaisesRegex(ValueError, REFUSED):
            self.abilities.compile_abilities(self.source, self.ext, ability_names=('Levitate',))
        with self.assertRaisesRegex(ValueError, REFUSED):
            self.items.compile_items(self.source, self.ext, item_names=('Choice Band',))

    def test_plain_name_spaces_are_the_source_and_extras(self):
        a = self.abilities.compile_abilities(self.source, self.plain, ability_names=('Levitate',))
        self.assertEqual(a.names, ('', 'levitate', 'limber', 'pressure', 'trace'))
        i = self.items.compile_items(self.source, self.plain, item_names=('Choice Band',))
        self.assertEqual(i.names, ('', 'choiceband', 'leftovers', 'lumberry'))
        with self.assertRaisesRegex(ValueError, 'ability outside frozen public namespace'):
            a.ability_id('Damp')
        with self.assertRaisesRegex(ValueError, 'outside frozen public item namespace'):
            i.item_id('Mail')

    def test_inspection_name_spaces_add_every_enumerated_name(self):
        a = inspection.ability_catalog_arrays(self.source, self.ext, ability_names=('Levitate',))
        self.assertEqual(a.names, ('', 'damp', 'levitate', 'limber', 'pressure', 'raindish', 'stench', 'trace'))
        self.assertEqual(int(a.category[a.ids['stench']]), extension_row(self.ext, 'ability:stench'))
        self.assertEqual(int(a.category[a.ids['limber']]), 1)
        i = inspection.item_catalog_arrays(self.source, self.ext, item_names=('Choice Band',))
        self.assertEqual(i.names, ('', 'chestoberry', 'choiceband', 'leftovers', 'lumberry', 'mail'))
        self.assertEqual(int(i.category[i.ids['chestoberry']]), extension_row(self.ext, 'belief:possible_item:chestoberry'))
        for arrays in (a, i):   # plain read-only arrays, never a device catalog
            self.assertIs(type(arrays), inspection.CatalogArrays)
            self.assertIs(type(arrays.category), np.ndarray)
            self.assertFalse(arrays.category.flags.writeable)
            self.assertFalse(arrays.predicate.flags.writeable)
            self.assertFalse(hasattr(arrays, 'device'))

    def test_inspection_builders_refuse_a_plain_vocabulary(self):
        for build in (lambda v: inspection.ability_catalog_arrays(self.source, v),
                      lambda v: inspection.item_catalog_arrays(self.source, v),
                      lambda v: inspection.rows(v, ('ability:limber',)),
                      lambda v: inspection.tokens_at(v, (1,))):
            with self.assertRaisesRegex(ValueError, 'take an ExtendedCategoryVocabulary'):
                build(self.plain)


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
# Generation 2 (the Pressure PP target correction, 45bd6428941f): the move catalog binding hashes the corrected
# never-pressured list and the Curse target tables (gpu_engine/public_moves.py:231-240), so element 3 of each tuple
# above is replaced; the other five components are generation 1's.
GENERATION_2_PLAIN_MOVE_BINDINGS = {
    (False, False): 'afc765bdfa25f3b761affaa94e0685389b05ed6fd6950c4b690e4803cf0b7c50',
    (False, True): '3178cbbb2a0a67bedff113c0ea9867ba19a384ae7e6bd0407b1eaf598a90b539',
    (True, False): '0564bf9c14c4b65081b71bfde42f303c2cd5f177ae09f204bd7c69a34d147c91',
    (True, True): '2c3cf51ecc5f9615139c8cdaea8c52b5e1e318caca83351af149fe8c7807334f',
}


@unittest.skipUnless(HAS_SHOWDOWN and HAS_JAX, f'needs JAX and a built Showdown checkout under {ROOT}')
class DeviceCatalogTests(unittest.TestCase):
    """Real vocabularies from the pinned checkout. Plain vocabularies: the live catalog compilers, unchanged. Latched
    vocabularies: the inspection builders' catalog arrays (the live compilers refuse them)."""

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
                cls.cat[key, latched] = cls.inspect(v) if latched else cls.compile(v)

    @classmethod
    def compile(cls, v):
        public_abilities, public_items, public_team = cls.mods
        abilities = public_abilities.compile_abilities(cls.source, v, ability_names=V4_ABILITIES)
        items = public_items.compile_items(cls.source, v)
        species = public_team.compile_species(cls.source, cls.dex, v, abilities)
        return SimpleNamespace(abilities=abilities, items=items, species=species)

    @classmethod
    def inspect(cls, v):
        return SimpleNamespace(abilities=inspection.ability_catalog_arrays(cls.source, v, ability_names=V4_ABILITIES),
                               items=inspection.item_catalog_arrays(cls.source, v),
                               species=inspection.species_catalog_arrays(cls.source, cls.dex, v,
                                                                         ability_names=V4_ABILITIES))

    def test_plain_bindings_equal_main(self):
        from gpu_engine import private_actions, public_moves, public_types
        from pokezero.randbat_vocab import gen3_category_vocabulary
        words = lambda a: np.asarray(a).astype('>u4').tobytes().hex()
        self.assertEqual(len(PINNED_PLAIN_BINDINGS), 4)
        self.assertEqual(set(GENERATION_2_PLAIN_MOVE_BINDINGS), set(PINNED_PLAIN_BINDINGS))
        for key, pinned in PINNED_PLAIN_BINDINGS.items():
            v = gen3_category_vocabulary(ROOT, include_turn_merged=key[0], include_feature_pack_v4=key[1])
            self.assertEqual(v.extension, ())
            c = self.cat[key, False] if (key, False) in self.cat else self.compile(v)
            moves = public_moves.compile_moves(self.source, self.dex, v, simulator_revision=ENGINE_MECHANICS_REVISION)
            types = public_types.compile_types(c.species, self.dex, v)
            actions = private_actions.compile_actions(self.dex, v)
            actual = tuple(words(x) for x in (c.abilities.device.binding, c.items.device.binding,
                                              c.species.device.binding, moves.device.binding, types.device.binding,
                                              actions.device.binding))
            expected = pinned[:3] + (GENERATION_2_PLAIN_MOVE_BINDINGS[key],) + pinned[4:]
            self.assertEqual(actual, expected, key)
            self.assertNotEqual(GENERATION_2_PLAIN_MOVE_BINDINGS[key], pinned[3], key)

    def test_latched_ability_arrays_cover_every_gen3_ability(self):
        for key in ((False, False), (True, True)):
            v, c = self.vocab[key, True], self.cat[key, True]
            for ability in (*self.universe.abilities, *NEW_ABILITIES):
                i = c.abilities.ids[normalize_id(ability)]
                self.assertEqual(int(c.abilities.category[i]), expected_row(v, f'ability:{normalize_id(ability)}'))
            self.assertEqual(len(c.abilities.names) - 1, 76)

    def test_latched_item_arrays_are_the_battle_items(self):
        from test_gen3_universe import EXPECTED_BATTLE_ITEMS
        for key in ((False, False), (True, True)):
            v, c = self.vocab[key, True], self.cat[key, True]
            for item in EXPECTED_BATTLE_ITEMS:
                r = int(c.items.category[c.items.ids[item]])
                self.assertEqual(r, expected_row(v, f'belief:possible_item:{item}'))
                self.assertIsNotNone(category_token_at(v, r), item)
            self.assertEqual(set(c.items.names[1:]), set(EXPECTED_BATTLE_ITEMS))

    def test_items_without_a_battle_effect_stay_outside_the_namespace(self):
        from test_gen3_universe import EXPECTED_INERT_ITEMS
        for key in ((False, False), (True, True)):
            for item in EXPECTED_INERT_ITEMS:
                with self.assertRaisesRegex(ValueError, 'outside frozen public item namespace'):
                    self.cat[key, False].items.item_id(item)
                self.assertNotIn(normalize_id(item), self.cat[key, True].items.ids)

    def test_species_rows_cover_every_gen3_species(self):
        for key in ((False, False), (True, True)):
            for latched in (False, True):
                v, c = self.vocab[key, latched], self.cat[key, latched]
                for species in self.universe.species:
                    name = self.universe.names[species]
                    if latched:
                        r = int(c.species.category[c.species.ids[normalize_id(name)]])
                        self.assertIsNotNone(category_token_at(v, r), name)
                    else:
                        r = int(c.species.device.species_category[c.species.species_id(name)])
                    self.assertEqual(r, expected_row(v, f'species:{name}'), (key, latched, name))

    def test_plain_catalogs_refuse_what_they_refused_before(self):
        for key in ((False, False), (True, True)):
            c = self.cat[key, False]
            for ability in NEW_ABILITIES:
                with self.assertRaisesRegex(ValueError, 'ability outside frozen public namespace'):
                    c.abilities.ability_id(ability)
            for item in ('Chesto Berry', 'Mail', 'Quick Claw', 'Razz Berry'):
                with self.assertRaisesRegex(ValueError, 'outside frozen public item namespace'):
                    c.items.item_id(item)

    def test_wire_lines_naming_new_abilities_and_a_berry_stay_refused(self):
        """Damp, Rain Dish and a Gen 3 berry on the public wire: refused by every live catalog, exactly as before. A live
        catalog cannot be compiled from the latched vocabulary; the inspection arrays show the rows it would give."""
        from gpu_engine import public_abilities, public_items, public_switch_protocol
        registry = SimpleNamespace(encounters=((), ()))
        lines = ('|-ability|p2a: Golduck|Damp', '|-heal|p2a: Tentacruel|60/100|[from] ability: Rain Dish')
        berry = '|-enditem|p2a: Snorlax|Chesto Berry|[eat]'
        for key in ((False, False), (True, True)):
            plain, arrays, v = self.cat[key, False], self.cat[key, True], self.vocab[key, True]
            for line in lines:
                with self.assertRaisesRegex(ValueError, 'ability outside frozen public namespace'):
                    public_switch_protocol.lexical_facts(line, registry, species_catalog=plain.species,
                                                         abilities=plain.abilities)
            with self.assertRaisesRegex(ValueError, 'outside frozen public item namespace'):
                public_items.project_line(berry, items=plain.items)
            with self.assertRaisesRegex(ValueError, REFUSED):
                public_abilities.compile_abilities(self.source, v, ability_names=V4_ABILITIES)
            with self.assertRaisesRegex(ValueError, REFUSED):
                public_items.compile_items(self.source, v)
            for name in ('damp', 'raindish'):
                self.assertEqual(category_token_at(v, int(arrays.abilities.category[arrays.abilities.ids[name]])),
                                 f'ability:{name}' if key[1] else None)   # the Trace-feature family needs pack v4
            self.assertEqual(category_token_at(v, int(arrays.items.category[arrays.items.ids['chestoberry']])),
                             'belief:possible_item:chestoberry')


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
            self.assertEqual(row(ext, literal), legacy(literal), literal)
            self.assertEqual(row(ext, literal), base.tokens.index(literal) + 1)
            self.assertEqual(base.encode(alias), legacy(alias))
            self.assertEqual(row(ext, alias), legacy(alias), alias)
            self.assertEqual(row(ext, alias), base.tokens.index(f'{family}surf') + 1)
            r = extension_row(ext, f'{family}frustration')
            for power in DYNAMIC_POWER_RANGE:
                if power not in (7, 102):
                    self.assertEqual(row(ext, f'{family}frustration{power}'), r, (family, power))

    def test_extension_return_and_frustration_both_collapse_under_both_prefixes(self):
        # Neither move is in the base, so no default alias covers either: the extension rule must collapse both.
        tokens = ('move:surf', 'species:snorlax', 'tt2_move:surf')
        extension = ('move:return', 'move:frustration', 'tt2_move:return', 'tt2_move:frustration')
        ext = build_category_vocabulary(tokens, extension=extension)
        for family in ('move:', 'tt2_move:'):
            for move in ('return', 'frustration'):
                r = extension_row(ext, f'{family}{move}')
                self.assertEqual(row(ext, f'{family}{move}'), r)
                for power in range(1, 103):
                    self.assertEqual(row(ext, f'{family}{move}{power}'), r, (family, move, power))
                for power in (0, 103):   # outside the rule: the legacy spare-row hash
                    value = f'{family}{move}{power}'
                    self.assertEqual(row(ext, value), legacy_row(ext.tokens, {}, 16, value), value)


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
            for r in (3, np.int64(3), np.int32(3), np.uint8(3)):
                self.assertEqual(category_token_at(v, r), 'species:blissey', (type(r), v))
            self.assertEqual(category_token_at(v, True), TOKENS[0])
        r = extension_row(self.ext, 'species:jirachi')
        self.assertEqual(category_token_at(self.ext, np.int64(r)), 'species:jirachi')
        self.assertEqual(inspection.tokens_at(self.ext, (np.int64(r),)), ('species:jirachi',))

    def test_non_integer_rows_raise_type_error(self):
        for v in (self.base, self.ext):
            for r in (1.75, 3.0, np.float64(3.0), np.float32(1.75), '3', None):
                with self.assertRaises(TypeError, msg=repr(r)):
                    category_token_at(v, r)
        with self.assertRaises(TypeError):
            inspection.tokens_at(self.ext, (3.0,))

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

    def test_deep_line_audit_reverse_lookup_refuses_a_fractional_row(self):
        from pokezero.deep_line_audit import _reverse_lookup
        for v in (self.base, self.ext):
            self.assertEqual(_reverse_lookup(v, np.int64(2)), 'move:surf')
            with self.assertRaises(TypeError):
                _reverse_lookup(v, 2.75)


@unittest.skipUnless(HAS_SHOWDOWN, f'needs a built Showdown checkout under {ROOT}')
class DeepLineAuditFractionalTests(unittest.TestCase):
    """The deep-line audit's two real species callers (_audit_side_tokens, _audit_candidate_monotonicity) on a real
    encoded observation: integer categories audit as before; a fractional species category (row + 0.75) raises
    TypeError at the audit's integer-only read instead of truncating onto a species. The observation is encoded with
    the plain vocabulary (nothing encodes with an extended one); the audit runs with either vocabulary attached."""

    @classmethod
    def setUpClass(cls):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from pokezero.showdown import V2_REPLAY_OBSERVATION_SPEC, observation_from_player_state
        cls.dex = load_showdown_dex_cached(ROOT)
        cls.plain = gen3_category_vocabulary(ROOT)
        cls.ext = gen3_category_vocabulary(ROOT, include_gen3_universe=True)
        cls.observation = observation_from_player_state(_april_state(), category_vocab=cls.plain,
                                                        spec=V2_REPLAY_OBSERVATION_SPEC, dex=cls.dex)

    def present(self, offset):
        from pokezero.deep_line_audit import _numeric
        from pokezero.showdown import NUMERIC_PRESENT
        tokens = [t for t in range(offset, offset + 6) if _numeric(self.observation, t, NUMERIC_PRESENT) > 0.0]
        self.assertTrue(tokens, offset)
        return tokens[0]

    def fractional(self, token, fraction=0.75):
        from pokezero.showdown import CATEGORY_PRIMARY
        rows = [list(r) for r in self.observation.categorical_ids]
        rows[token][CATEGORY_PRIMARY] = rows[token][CATEGORY_PRIMARY] + fraction
        return dataclasses.replace(self.observation, categorical_ids=rows)

    def test_candidate_monotonicity(self):
        from pokezero.deep_line_audit import DeepLineAuditReport, _audit_candidate_monotonicity, attach_audit_vocabulary
        from pokezero.showdown import CATEGORY_PRIMARY, OPPONENT_POKEMON_TOKEN_OFFSET
        token = self.present(OPPONENT_POKEMON_TOKEN_OFFSET)
        species = self.plain.tokens[int(self.observation.categorical_ids[token][CATEGORY_PRIMARY]) - 1]
        self.assertTrue(species.startswith('species:'), species)
        for v in (self.plain, self.ext):
            report = DeepLineAuditReport()
            _audit_candidate_monotonicity(attach_audit_vocabulary(self.observation, v), 'p1', 1, report)
            self.assertIn(('p1', species), report.candidate_count_history)
            report = DeepLineAuditReport()
            with self.assertRaises(TypeError):
                _audit_candidate_monotonicity(attach_audit_vocabulary(self.fractional(token), v), 'p1', 1, report)
            self.assertEqual(report.candidate_count_history, {})

    def test_side_tokens(self):
        from pokezero.deep_line_audit import DeepLineAuditReport, _audit_side_tokens
        from pokezero.showdown import OPPONENT_POKEMON_TOKEN_OFFSET
        # The opponent side (the replay seat sees no own request, so its own tokens are absent).
        token = self.present(OPPONENT_POKEMON_TOKEN_OFFSET)
        audit = lambda observation, v: _audit_side_tokens(observation, {'pokemon': ()}, OPPONENT_POKEMON_TOKEN_OFFSET,
                                                          None,
                                                          'p1', 1, v, DeepLineAuditReport(), live_type_source=None,
                                                          dex=self.dex)
        for v in (self.plain, self.ext):
            audit(self.observation, v)   # integer categories: no raw Pokemon to match, nothing to compare
            for fraction in (0.75, 0.25):
                with self.assertRaises(TypeError):
                    audit(self.fractional(token, fraction), v)


class RefusalTests(unittest.TestCase):
    """An extended vocabulary's own string-to-row lookups refuse every non-empty lookup, unconditionally: there is no
    scope, flag or context that admits them. A plain vocabulary is unaffected. Only the inspection module reads the
    private accessor."""

    def setUp(self):
        self.plain = CategoryVocabulary(tokens=TOKENS, aliases=dict(ALIASES))
        self.ext = build_category_vocabulary(TOKENS, aliases=ALIASES, extension=EXTENSION)

    def lookups(self, v):
        return (lambda: v.encode('move:psybeam'), lambda: v.encode('move:surf'), lambda: v.encode('unknown:x'),
                lambda: v.encode(' Move:Surf '), lambda: v.is_enumerated('move:surf'),
                lambda: v.is_enumerated('unknown:x'), lambda: v._index)

    def assert_refused(self, v):
        for lookup in self.lookups(v):
            with self.assertRaisesRegex(ValueError, REFUSED):
                lookup()

    def test_every_non_empty_row_lookup_refuses(self):
        self.assertIn('not battle-mechanics support', EXTENDED_VOCABULARY_REFUSAL)
        self.assertIs(type(self.ext), ExtendedCategoryVocabulary)
        self.assert_refused(self.ext)
        # The inherited padding shortcuts answer an empty value without consulting the row index.
        for empty in ('', '   ', None):
            self.assertEqual(self.ext.encode(empty), 0)
            self.assertFalse(self.ext.is_enumerated(empty))

    def test_refusal_does_not_depend_on_context(self):
        """No ambient acknowledgement exists to inherit, copy or forget to exit: a thread, an asyncio task and a copied
        context see the same refusal."""
        self.assertFalse(hasattr(category_vocab, 'observation_only'))
        source = Path(category_vocab.__file__).read_text(encoding='utf-8')
        for name in ('contextvars', 'ContextVar', 'threading', 'observation_only'):
            self.assertNotIn(name, source)
        outcomes = []
        def attempt():
            try:
                self.ext.encode('move:psybeam')
                outcomes.append('accepted')
            except ValueError as error:
                outcomes.append('refused' if REFUSED in str(error) else repr(error))
        thread = threading.Thread(target=attempt)
        thread.start()
        thread.join()
        contextvars.copy_context().run(attempt)
        async def in_task():
            attempt()
        async def main():
            await asyncio.create_task(in_task())
            await asyncio.to_thread(attempt)
        asyncio.run(main())
        attempt()
        self.assertEqual(outcomes, ['refused'] * 5)

    def test_a_plain_vocabulary_is_unaffected(self):
        self.assertIs(type(self.plain), CategoryVocabulary)
        self.assertEqual(self.plain.encode('move:surf'), 2)
        self.assertTrue(self.plain.is_enumerated('move:surf'))
        self.assertEqual(set(vars(self.plain)), {'tokens', 'oov_buckets', 'aliases', '_index', '_oov_offset',
                                                 '_observed_oov'})

    def test_identity_copy_and_reverse_lookups_still_work(self):
        from pokezero.category_vocab import category_identity_payload, copy_category_vocabulary
        self.assertEqual(category_token_at(self.ext, extension_row(self.ext, 'move:psybeam')), 'move:psybeam')
        self.assertEqual(category_identity_payload(self.ext)['extension'], EXTENSION)
        copy = copy_category_vocabulary(self.ext)
        self.assertEqual((copy.tokens, copy.extension, copy.size), (self.ext.tokens, self.ext.extension, self.ext.size))
        self.assert_refused(copy)
        self.assertEqual(dict(_extended_row_index(copy)), dict(_extended_row_index(self.ext)))

    def test_the_private_accessor_is_read_only_and_extended_only(self):
        index = _extended_row_index(self.ext)
        self.assertIsInstance(index, MappingProxyType)
        with self.assertRaises(TypeError):
            index['move:psybeam'] = 2
        self.assertEqual(index['move:psybeam'], extension_row(self.ext, 'move:psybeam'))
        self.assertEqual(index['move:surf'], 2)
        with self.assertRaises(ValueError):
            _extended_row_index(self.plain)
        self.assert_refused(self.ext)   # reading the accessor admits nothing

    def test_only_the_inspection_module_reads_the_private_accessor(self):
        """Under src/, gpu_engine/ and scripts/, only category_vocab.py (which defines it) and the inspection module name
        the private accessor; nothing imports the inspection module; nothing names the removed acknowledgement. So no
        encoder, environment, collection, search or training code reads an extended vocabulary's rows."""
        root = Path(__file__).resolve().parents[1]
        accessor, importers, acknowledgement, scanned = set(), set(), set(), 0
        own = {'src/pokezero/category_vocab.py', 'src/pokezero/vocab_extension_inspection.py'}
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((root / top).rglob('*.py')):
                rel = path.relative_to(root).as_posix()
                scanned += 1
                text = path.read_text(encoding='utf-8')
                if '_extended_row_index' in text:
                    accessor.add(rel)
                if 'vocab_extension_inspection' in text and rel not in own:
                    importers.add(rel)
                if 'observation_only' in text or '_OBSERVATION_ONLY' in text:
                    acknowledgement.add(rel)
        self.assertEqual(accessor, own)
        self.assertEqual(importers, set())
        self.assertEqual(acknowledgement, set())
        self.assertGreater(scanned, 500)


def _april_state(turn_merged=False):
    """The first turn-boundary state of the first April capture, as the p1 seat sees it."""
    from pokezero.belief import PublicBattleBeliefEngine
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.showdown import _ReplayParser, normalize_for_player
    from test_randbat_vocab_gen3_universe import CAPTURE_ROOT
    path = sorted(CAPTURE_ROOT.glob('lines-*.log'))[0]
    engine = PublicBattleBeliefEngine(format_id='gen3randombattle', set_source=load_gen3_randbat_source_cached(ROOT))
    parser = _ReplayParser(battle_id=path.stem)
    fed = 0
    for line in (line for line in path.read_text(encoding='utf-8').splitlines() if line):
        parser.feed([line])
        for event in parser.public_events[fed:]:
            engine.ingest_event(event)
        fed = len(parser.public_events)
        if line.startswith('|turn|'):
            return normalize_for_player(parser.snapshot(), player_id='p1', configured_showdown_slot='p1',
                                        format_id='gen3randombattle', belief_engine=engine,
                                        include_turn_merged=turn_merged, simulator_revision=None)
    raise AssertionError('no turn boundary')


@unittest.skipUnless(HAS_SHOWDOWN and HAS_JAX, f'needs JAX and a built Showdown checkout under {ROOT}')
class EntryPointRefusalTests(unittest.TestCase):
    """Each entry point that builds an encoder, a catalog, request facts or an observation from a vocabulary, given the
    real latched vocabulary: refused, always (there is no scope that admits it). The plain vocabulary is the control
    and is accepted."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import public_abilities, public_belief
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        cls.source = public_belief.compile_source(load_gen3_randbat_source_cached(ROOT))
        cls.dex = load_showdown_dex_cached(ROOT)
        cls.vocab = gen3_category_vocabulary(ROOT, include_gen3_universe=True)
        cls.plain = gen3_category_vocabulary(ROOT)
        assert cls.vocab.extension and not cls.plain.extension and cls.vocab.tokens == cls.plain.tokens
        cls.plain_abilities = public_abilities.compile_abilities(cls.source, cls.plain, ability_names=V4_ABILITIES)

    def check(self, build):
        """build(v) refuses the latched vocabulary and returns a result for the plain one."""
        with self.assertRaisesRegex(ValueError, REFUSED):
            build(self.vocab)
        return build(self.plain)

    def test_move_catalog(self):
        from gpu_engine import public_moves
        moves = self.check(lambda v: public_moves.compile_moves(self.source, self.dex, v, simulator_revision=ENGINE_MECHANICS_REVISION))
        self.assertEqual(int(moves.device.last_category[moves.ids['surf']]), self.plain.encode('move:surf'))

    def test_ability_catalog(self):
        from gpu_engine import public_abilities
        abilities = self.check(lambda v: public_abilities.compile_abilities(self.source, v, ability_names=V4_ABILITIES))
        self.assertGreater(abilities.ability_id('Levitate'), 0)

    def test_item_catalog(self):
        from gpu_engine import public_items
        items = self.check(lambda v: public_items.compile_items(self.source, v))
        self.assertGreater(items.item_id('Leftovers'), 0)

    def test_species_catalog(self):
        from gpu_engine import public_team
        species = self.check(lambda v: public_team.compile_species(self.source, self.dex, v, self.plain_abilities))
        self.assertGreater(species.species_id('Snorlax'), 0)

    def test_type_catalog(self):
        from gpu_engine import public_team, public_types
        from gpu_engine.private_team import vocabulary_binding
        plain_species = public_team.compile_species(self.source, self.dex, self.plain, self.plain_abilities)
        # A species catalog bound to the latched vocabulary cannot be compiled; a stand-in carrying only its binding
        # gets compile_types past its binding check to its row reads.
        stand_in = SimpleNamespace(device=SimpleNamespace(vocabulary_binding=vocabulary_binding(self.vocab)))
        with self.assertRaisesRegex(ValueError, REFUSED):
            public_types.compile_types(stand_in, self.dex, self.vocab)
        public_types.compile_types(plain_species, self.dex, self.plain)

    def test_action_catalog(self):
        from gpu_engine import private_actions
        actions = self.check(lambda v: private_actions.compile_actions(self.dex, v))
        self.assertEqual(int(actions.device.category_count), self.plain.size)

    def test_request_team_facts(self):
        from gpu_engine import private_team
        request = _base_request(self.plain)
        self.check(lambda v: private_team.parse_team_facts(request, owner_side=0, vocabulary=v, dex=self.dex))

    def test_v4_encoder(self):
        from gpu_engine import v4_encoder
        catalog = self.check(lambda v: v4_encoder.compile_encoder(self.source, self.dex, v, checkpoint_sha256='a' * 64,
                                                                  feature_masks=dict(ENCODER_MASKS), simulator_revision=ENGINE_MECHANICS_REVISION))
        v4_encoder.check_catalog(catalog)
        with self.assertRaisesRegex(ValueError, 'ability outside frozen public namespace'):
            catalog.abilities.ability_id('Damp')

    def test_python_observation_encoder(self):
        from pokezero.showdown import V2_REPLAY_OBSERVATION_SPEC, observation_from_player_state
        state = _april_state()
        self.check(lambda v: observation_from_player_state(state, category_vocab=v, spec=V2_REPLAY_OBSERVATION_SPEC,
                                                           dex=self.dex))

    def test_local_showdown_env_observation(self):
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
        from pokezero.showdown import V2_REPLAY_OBSERVATION_SPEC
        state = _april_state()
        def observe(v):
            env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=str(ROOT), category_vocab=v,
                                                       observation_spec=V2_REPLAY_OBSERVATION_SPEC,
                                                       set_belief_source=False))
            env._state_for_player = lambda player, **_: state   # the env's own encode path, without a live battle
            return env.observe('p1')
        self.check(observe)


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


def _base_request(vocabulary):
    """DAMP_CHESTO_REQUEST with every ability and item replaced by a name whose row is a base row."""
    def base(prefix, *preferred):   # the April names where present; else the first base name of the family
        names = [t[len(prefix):] for t in vocabulary.tokens if t.startswith(prefix)]
        return next((n for n in preferred if n in names), names[0])
    request = json.loads(json.dumps(DAMP_CHESTO_REQUEST))
    golduck, snorlax = request['side']['pokemon']
    golduck['baseAbility'] = base('belief:possible_ability:', 'swiftswim', 'cloudnine')
    snorlax['baseAbility'] = base('belief:possible_ability:', 'immunity', 'thickfat')
    golduck['item'] = snorlax['item'] = base('belief:possible_item:', 'leftovers')
    return request


ABILITY, ITEM = 5, 6   # team category columns the own-request inverse decodes (v5_owning_history._request)


@unittest.skipUnless(HAS_SHOWDOWN and HAS_JAX, f'needs JAX and a built Showdown checkout under {ROOT}')
class OwnRequestHistoryTests(unittest.TestCase):
    """The real own-request inverse (gpu_engine/v5_owning_history.py _request, unchanged from main) on own-request facts
    carrying extension rows. No encoder can produce such facts (the latched vocabulary refuses), so the test parses a
    base-name request with the plain vocabulary and writes the latched vocabulary's extension rows into the ability
    and item columns: Damp with a base item, a base ability with Chesto Berry, and both. Each family is refused on its
    own (own-request-unknown-category); with base rows only, the plain vocabulary round-trips and the latched one gets
    past every category and is then refused by the inverse's own re-parse."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import private_actions
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        cls.vocab = gen3_category_vocabulary(ROOT, include_gen3_universe=True)
        cls.plain = gen3_category_vocabulary(ROOT)
        assert cls.vocab.tokens == cls.plain.tokens
        cls.dex = load_showdown_dex_cached(ROOT)
        cls.actions = private_actions.compile_actions(cls.dex, cls.plain)
        cls.request = _base_request(cls.plain)
        cls.damp = row(cls.vocab, 'belief:possible_ability:damp')
        cls.chesto = row(cls.vocab, 'belief:possible_item:chestoberry')

    def facts(self, **columns):
        """Facts of the base-name request; ``columns`` maps (slot, column) names to rows written over them."""
        from gpu_engine import private_actions
        facts = private_actions.parse_action_facts(self.request, owner_side=0, vocabulary=self.plain,
                                                   catalog=self.actions)
        batch = lambda nt: type(nt)(*(np.asarray(x)[None] for x in nt))
        facts = facts._replace(request=batch(facts.request), team=batch(facts.team),
                               mechanics=np.asarray(facts.mechanics)[None])
        categories = np.array(facts.team.categories, copy=True)
        golduck, snorlax = self.request['side']['pokemon']
        # The columns are the ones the inverse decodes: pinned against the plain rows of the base names.
        self.assertEqual(int(categories[0, 0, ABILITY]), self.plain.encode('belief:possible_ability:' + golduck['baseAbility']))
        self.assertEqual(int(categories[0, 1, ITEM]), self.plain.encode('belief:possible_item:' + snorlax['item']))
        for (slot, column), value in columns.values():
            categories[0, slot, column] = value
        return facts._replace(team=facts.team._replace(categories=categories))

    def inverse(self, facts, vocabulary):
        from gpu_engine import v5_owning_history
        mons = self.request['side']['pokemon']
        engine_moves = ('', *sorted({m for mon in mons for m in mon['moves']}))
        original = np.zeros((1, 6, 4), np.int32)
        for i, mon in enumerate(mons):
            original[0, i, :len(mon['moves'])] = [engine_moves.index(m) for m in mon['moves']]
        core = SimpleNamespace(
            requests=[SimpleNamespace(actions=SimpleNamespace(facts=facts, admitted=np.asarray([True])))],
            orders=[SimpleNamespace(request_to_physical=np.asarray([[0, 1, 2, 3, 4, 5]], np.int32))],
            originals=[SimpleNamespace(moves=original)])
        return v5_owning_history._request(core, 0, 0, SimpleNamespace(vocabulary=vocabulary, actions=self.actions),
                                          {'vocabulary': {'moves': list(engine_moves)}})

    def test_the_extension_rows_are_extension_rows(self):
        for token, r in (('belief:possible_ability:damp', self.damp), ('belief:possible_item:chestoberry', self.chesto)):
            self.assertGreaterEqual(r, self.vocab.base_size, token)
            self.assertEqual(inspection.tokens_at(self.vocab, (r,)), (token,))
            self.assertIsNone(category_token_at(self.plain, r))

    def test_damp_with_a_base_item_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'own-request-unknown-category'):
            self.inverse(self.facts(damp=((0, ABILITY), self.damp)), self.vocab)

    def test_a_base_ability_with_chesto_berry_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'own-request-unknown-category'):
            self.inverse(self.facts(chesto=((1, ITEM), self.chesto)), self.vocab)

    def test_damp_and_chesto_berry_together_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'own-request-unknown-category'):
            self.inverse(self.facts(damp=((0, ABILITY), self.damp), chesto=((1, ITEM), self.chesto)), self.vocab)

    def test_base_rows_round_trip_with_the_plain_vocabulary(self):
        golduck, snorlax = self.request['side']['pokemon']
        out = json.loads(self.inverse(self.facts(), self.plain))
        rows = out['side']['pokemon']
        self.assertEqual([r['baseAbility'] for r in rows], [golduck['baseAbility'], snorlax['baseAbility']])
        self.assertEqual([r['item'] for r in rows], [golduck['item'], snorlax['item']])
        self.assertEqual([r['ident'] for r in rows], ['p1: golduck', 'p1: snorlax'])
        self.assertEqual([r['condition'] for r in rows], ['262/262', '404/404 slp'])
        self.assertEqual([r['moves'] for r in rows], [mon['moves'] for mon in self.request['side']['pokemon']])
        self.assertEqual([m['id'] for m in out['active'][0]['moves']], ['surf', 'icebeam', 'hypnosis', 'psychic'])
        self.assertEqual(out['rqid'], 7)

    def test_base_rows_with_the_latched_vocabulary_reach_the_re_parse_and_are_refused_there(self):
        # Every category decodes (no own-request-unknown-category); the inverse's own re-parse then refuses, because
        # no action catalog is bound to the latched vocabulary.
        with self.assertRaisesRegex(ValueError, 'private action vocabulary differs from frozen catalog'):
            self.inverse(self.facts(), self.vocab)


if __name__ == '__main__':
    unittest.main()
