"""Gen 3 batch R4: item rows (gpu_engine/items.py) and the pinch callback's closed berry map.

Members (20): the 15 Gen 3 type boosters and Sea Incense (TYPE_BOOST_ITEMS, with the appended per-item Q12 column
boost_q12), Apicot and Ganlon Berry (PINCH_STAGES, plus engine_pinch_item_callbacks.compile_data's expected map), and
Deep Sea Tooth / Deep Sea Scale (appended deep_sea_tooth, deep_sea_scale, sea_species columns).

Kinds of check:
- identity: with the batch named, every ItemTable field equals the table where the batch's slots hold unknown items
  (and Clamperl an unknown species), except the batch's own rows (no other item's or species' row changes);
- table rows against the pinned simulator's numbers, written here as literals with the export file:line;
- the same literals against the export's source text when the engine Showdown root is set (the citations' lines too);
- behaviour: the item factor chains (items.attack_modifier into combat.attack_modifier) against Showdown's chainModify
  transcription, the species gate, consume_pinch, and whole steps (transition.step);
- the pinch callback's compile_data accepts the five-berry table (needs node and the built December Showdown).
"""
from copy import deepcopy
import importlib.util
import re
import unittest

import numpy as np

HAS_JAX = bool(importlib.util.find_spec('jax'))

TYPES = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel', 'fire', 'water',
         'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']
# Gen 3's category follows the type (data/mods/gen3/scripts.ts:5-13): these types are physical, the rest special.
GEN3_PHYSICAL = frozenset({'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel'})

# The simulator's Gen 3 view of each type item, transcribed: (boosted type, hook, chainModify factor, entry line).
# Every entry sets onBasePower: undefined and tests move?.type === <Type>.
SIM_TYPE_ITEMS = {
    'blackbelt': ('fighting', 'onModifyAtk', 1.1, 38),      # data/mods/gen3/items.ts:38-47
    'blackglasses': ('dark', 'onModifySpA', 1.1, 48),       # data/mods/gen3/items.ts:48-57
    'charcoal': ('fire', 'onModifySpA', 1.1, 58),           # data/mods/gen3/items.ts:58-67
    'dragonfang': ('dragon', 'onModifySpA', 1.1, 68),       # data/mods/gen3/items.ts:68-77
    'hardstone': ('rock', 'onModifyAtk', 1.1, 113),         # data/mods/gen3/items.ts:113-122
    'magnet': ('electric', 'onModifySpA', 1.1, 204),        # data/mods/gen3/items.ts:204-213
    'metalcoat': ('steel', 'onModifyAtk', 1.1, 225),        # data/mods/gen3/items.ts:225-234
    'miracleseed': ('grass', 'onModifySpA', 1.1, 235),      # data/mods/gen3/items.ts:235-244
    'mysticwater': ('water', 'onModifySpA', 1.1, 249),      # data/mods/gen3/items.ts:249-258
    'nevermeltice': ('ice', 'onModifySpA', 1.1, 259),       # data/mods/gen3/items.ts:259-268
    'poisonbarb': ('poison', 'onModifyAtk', 1.1, 291),      # data/mods/gen3/items.ts:291-300
    'sharpbeak': ('flying', 'onModifyAtk', 1.1, 328),       # data/mods/gen3/items.ts:328-337
    'silverpowder': ('bug', 'onModifyAtk', 1.1, 348),       # data/mods/gen3/items.ts:348-357
    'softsand': ('ground', 'onModifyAtk', 1.1, 372),        # data/mods/gen3/items.ts:372-381
    'spelltag': ('ghost', 'onModifyAtk', 1.1, 382),         # data/mods/gen3/items.ts:382-391
    'seaincense': ('water', 'onModifySpA', 1.05, 318),      # data/mods/gen3/items.ts:318-327
}
# Pinch berries: (stage index in atk def spa spd spe acc eva, Showdown stat key, gen3 entry line, base onEat line).
SIM_PINCH = {
    'apicotberry': (3, 'spd', 13, 276),   # data/mods/gen3/items.ts:13-23 (residual 10/4, hp <= maxhp/4); data/items.ts:276-278
    'ganlonberry': (1, 'def', 102, 2412),  # data/mods/gen3/items.ts:102-112; data/items.ts:2412-2414
}
# Clamperl items: (hook, factor, gen4 entry line). data/mods/gen4/items.ts, both test pokemon.species.name === 'Clamperl'.
SIM_SPECIES_ITEMS = {
    'deepseatooth': ('onModifySpA', 2, 110),   # data/mods/gen4/items.ts:110-117
    'deepseascale': ('onModifySpD', 2, 102),   # data/mods/gen4/items.ts:102-109
}
BATCH = (*SIM_TYPE_ITEMS, *SIM_PINCH, *SIM_SPECIES_ITEMS)
OTHER_ITEMS = ('leftovers', 'lumberry', 'choiceband', 'thickclub', 'lightball', 'souldew', 'silkscarf', 'twistedspoon',
               'liechiberry', 'petayaberry', 'salacberry', 'whiteherb')
ITEMS = ['_none', *OTHER_ITEMS, *BATCH]
SPECIES = ['_none', 'mew', 'marowak', 'cubone', 'pikachu', 'latias', 'latios', 'clamperl']
ABILITIES = ['_none', 'hugepower', 'guts', 'plus', 'minus']
SPECIES_FIELDS = frozenset({'club_species', 'ball_species', 'dew_species', 'sea_species'})
OLD_FIELDS = ('leftovers', 'lum', 'choice_band', 'thick_club', 'light_ball', 'club_species', 'ball_species', 'soul_dew',
              'dew_species', 'pinch_stat', 'knock_off', 'sticky_hold', 'trick', 'white_herb', 'type_boost')
NEW_FIELDS = ('boost_q12', 'deep_sea_tooth', 'deep_sea_scale', 'sea_species')


def metadata(items=ITEMS, species=SPECIES):
    return {'vocabulary': dict(moves=['_none'], abilities=ABILITIES, items=list(items), species=list(species),
                               types=TYPES)}


def sd_chain(factors):
    """runEvent's event.modifier after each handler's chainModify(factor) (sim/battle.ts:2354-2363), binary64 as JS."""
    modifier = 1.0
    for factor in factors:
        previous = int(modifier * 4096)
        nxt = int(factor * 4096)
        modifier = ((previous * nxt + 2048) >> 12) / 4096
    return modifier


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_rows_change(self):
        from gpu_engine import items
        named = items.from_metadata(metadata())
        renamed_items = [n if n not in BATCH else f'unknown{i}' for i, n in enumerate(ITEMS)]
        renamed_species = [n if n != 'clamperl' else 'unknownclamperl' for n in SPECIES]
        other = items.from_metadata(metadata(renamed_items, renamed_species))
        batch_rows = {ITEMS.index(n) for n in BATCH}
        clamperl = {SPECIES.index('clamperl')}
        for field in items.ItemTable._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            allowed = clamperl if field in SPECIES_FIELDS else batch_rows
            self.assertTrue(rows <= allowed, (field, sorted(rows - allowed)))

    def test_fields_are_appended_and_old_rows_hold(self):
        from gpu_engine import items
        self.assertEqual(items.ItemTable._fields, OLD_FIELDS + NEW_FIELDS)
        t = items.from_metadata(metadata())
        row = lambda field, name: int(np.asarray(getattr(t, field))[ITEMS.index(name)])
        # Silk Scarf and Twisted Spoon: unchanged type and factor (4505 was the hard-coded value before R4).
        self.assertEqual((row('type_boost', 'silkscarf'), row('boost_q12', 'silkscarf')), (TYPES.index('normal'), 4505))
        self.assertEqual((row('type_boost', 'twistedspoon'), row('boost_q12', 'twistedspoon')),
                         (TYPES.index('psychic'), 4505))
        self.assertEqual([row('pinch_stat', n) for n in ('liechiberry', 'petayaberry', 'salacberry')], [0, 2, 4])
        for name in OTHER_ITEMS:
            if name not in ('silkscarf', 'twistedspoon'):
                self.assertEqual((row('type_boost', name), row('boost_q12', name)), (0, 0), name)
            self.assertFalse(bool(np.asarray(t.deep_sea_tooth)[ITEMS.index(name)]), name)
            self.assertFalse(bool(np.asarray(t.deep_sea_scale)[ITEMS.index(name)]), name)
        # A vocabulary without a type item still needs no type vocabulary.
        plain = items.from_metadata({'vocabulary': dict(items=['_none', 'apicotberry', 'deepseatooth'],
                                                        species=['_none'])})
        # One entry per vocabulary item, and none of the three is a type item (items.TYPE_BOOST_ITEMS), so _boost_q12
        # writes 0 at each: '_none' is no item; Apicot Berry is a pinch berry (data/mods/gen3/items.ts:13-23, no
        # onModifyAtk/onModifySpA); Deep Sea Tooth is a Clamperl-only chainModify(2) that reads no move type
        # (data/mods/gen4/items.ts:110-117), held in deep_sea_tooth, not in boost_q12.
        self.assertEqual(np.asarray(plain.boost_q12).tolist(), [0, 0, 0])
        with self.assertRaisesRegex(ValueError, 'type vocabulary'):
            items.from_metadata({'vocabulary': dict(items=['_none', 'seaincense'], species=['_none'])})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    """Each batch row against the simulator's numbers (literals above, with their export file:line)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import items
        cls.t = items.from_metadata(metadata())

    def test_type_items(self):
        for name, (typ, hook, factor, _) in SIM_TYPE_ITEMS.items():
            with self.subTest(item=name):
                i = ITEMS.index(name)
                self.assertEqual(int(np.asarray(self.t.type_boost)[i]), TYPES.index(typ))
                # chainModify truncates factor*4096 (sim/battle.ts:2361).
                self.assertEqual(int(np.asarray(self.t.boost_q12)[i]), int(factor * 4096))
                # The engine applies the factor by the move's type only; Gen 3's hook agrees with the type's category.
                self.assertEqual(hook == 'onModifyAtk', typ in GEN3_PHYSICAL)
        self.assertEqual((int(1.1 * 4096), int(1.05 * 4096)), (4505, 4300))

    def test_pinch_berries(self):
        for name, (stage, _, _, _) in SIM_PINCH.items():
            with self.subTest(item=name):
                self.assertEqual(int(np.asarray(self.t.pinch_stat)[ITEMS.index(name)]), stage)
        from gpu_engine import items
        self.assertEqual(items.PINCH_STAGES, {'liechiberry': 0, 'petayaberry': 2, 'salacberry': 4,
                                              'apicotberry': 3, 'ganlonberry': 1})

    def test_species_items(self):
        self.assertEqual(np.flatnonzero(np.asarray(self.t.deep_sea_tooth)).tolist(), [ITEMS.index('deepseatooth')])
        self.assertEqual(np.flatnonzero(np.asarray(self.t.deep_sea_scale)).tolist(), [ITEMS.index('deepseascale')])
        self.assertEqual(np.flatnonzero(np.asarray(self.t.sea_species)).tolist(), [SPECIES.index('clamperl')])


class SourceTextTests(unittest.TestCase):
    """The literals above against the December export's own text (and its line numbers)."""
    @classmethod
    def setUpClass(cls):
        from _showdown_root import engine_showdown_root
        root = engine_showdown_root()
        cls.gen3 = (root / 'data/mods/gen3/items.ts').read_text()
        cls.gen4 = (root / 'data/mods/gen4/items.ts').read_text()
        cls.base = (root / 'data/items.ts').read_text()

    @staticmethod
    def block(text, ident):
        start = re.search(rf'^\t{ident}: \{{$', text, re.M)
        if start is None:
            return None, ''
        end = re.compile(r'^\t\},?$', re.M).search(text, start.end())
        return text.count('\n', 0, start.start()) + 1, text[start.start():end.end()]

    def test_type_items(self):
        for name, (typ, hook, factor, line) in SIM_TYPE_ITEMS.items():
            with self.subTest(item=name):
                at, body = self.block(self.gen3, name)
                self.assertEqual(at, line)
                self.assertIn('onBasePower: undefined', body)
                self.assertIn(f'{hook}(', body)
                self.assertIn(f"move?.type === '{typ.capitalize()}'", body)
                self.assertIn(f'chainModify({factor})', body)

    def test_pinch_berries(self):
        for name, (_, stat, line, eat_line) in SIM_PINCH.items():
            with self.subTest(item=name):
                at, body = self.block(self.gen3, name)
                self.assertEqual(at, line)
                for text in ('onUpdate: undefined', 'onResidualOrder: 10', 'onResidualSubOrder: 4',
                             'pokemon.hp <= pokemon.maxhp / 4', 'pokemon.eatItem();'):
                    self.assertIn(text, body)
                _, base = self.block(self.base, name)
                lines = self.base.splitlines()
                self.assertEqual(lines[eat_line - 1].strip(), 'onEat(pokemon) {')
                self.assertEqual(lines[eat_line].strip(), f'this.boost({{ {stat}: 1 }});')
                self.assertIn(f'this.boost({{ {stat}: 1 }});', base)

    def test_species_items(self):
        for name, (hook, factor, line) in SIM_SPECIES_ITEMS.items():
            with self.subTest(item=name):
                at, body = self.block(self.gen4, name)
                self.assertEqual(at, line)
                self.assertIn(f'{hook}(', body)
                self.assertIn("pokemon.species.name === 'Clamperl'", body)
                self.assertIn(f'chainModify({factor})', body)
                # No Gen 3 override.
                self.assertEqual(self.block(self.gen3, name), (None, ''))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ModifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import combat, items
        meta = metadata()
        cls.items_t, cls.combat_t = items.from_metadata(meta), combat.from_metadata(meta)

    def item_pair(self, item, species, physical, move_type):
        import jax.numpy as j
        from gpu_engine import items
        num, den = items.attack_modifier(self.items_t, j.asarray(ITEMS.index(item)), j.asarray(SPECIES.index(species)),
                                         physical, move_type=j.asarray(move_type))
        return int(num), int(den)

    def test_type_items_boost_only_their_type(self):
        for name, (typ, _, factor, _) in SIM_TYPE_ITEMS.items():
            physical = typ in GEN3_PHYSICAL
            with self.subTest(item=name):
                self.assertEqual(self.item_pair(name, 'mew', physical, TYPES.index(typ)), (int(factor * 4096), 4096))
                for other in range(len(TYPES)):
                    if other != TYPES.index(typ):
                        self.assertEqual(self.item_pair(name, 'mew', other and TYPES[other] in GEN3_PHYSICAL, other),
                                         (1, 1), TYPES[other])

    def test_chain_against_showdown(self):
        """The item's Q12 chained with each ability factor, as runEvent chains them (sim/battle.ts:2354-2363)."""
        import jax.numpy as j
        from gpu_engine import combat
        NONE_STATUS, PAR = 0, 1
        cases = []
        for name, (typ, _, factor, _) in SIM_TYPE_ITEMS.items():
            physical = typ in GEN3_PHYSICAL
            cases.append((name, typ, physical, 0, NONE_STATUS, 0, [factor]))
            if physical:
                cases.append((name, typ, physical, ABILITIES.index('hugepower'), NONE_STATUS, 0, [2, factor]))
                cases.append((name, typ, physical, ABILITIES.index('guts'), PAR, 0, [1.5, factor]))
            else:
                # Plus (priority 0) after the item (priority 1) when the foe active has Minus.
                cases.append((name, typ, physical, ABILITIES.index('plus'), NONE_STATUS, ABILITIES.index('minus'),
                              [factor, 1.5]))
        for name, typ, physical, ability, status, foe, factors in cases:
            with self.subTest(item=name, ability=ABILITIES[ability]):
                item_num, item_den = self.item_pair(name, 'mew', physical, TYPES.index(typ))
                q, den = combat.attack_modifier(self.combat_t, j.asarray(ability), j.asarray(status), physical,
                                                item_num=item_num, item_den=item_den, foe_ability=j.asarray(foe),
                                                foe_hp=j.asarray(100))
                self.assertEqual((int(q), int(den)), (int(sd_chain(factors) * 4096), 4096))
        # Two worked values: Sea Incense alone, and Sea Incense with Plus (4300 * 6144 + 2048 >> 12 = 6450).
        self.assertEqual(int(sd_chain([1.05]) * 4096), 4300)
        self.assertEqual(int(sd_chain([1.05, 1.5]) * 4096), 6450)

    def test_clamperl_items(self):
        import jax.numpy as j
        from gpu_engine import items
        water, normal = TYPES.index('water'), TYPES.index('normal')
        # Deep Sea Tooth: SpA x2 on Clamperl only, any special move, never Atk (data/mods/gen4/items.ts:110-117).
        self.assertEqual(self.item_pair('deepseatooth', 'clamperl', False, water), (2, 1))
        self.assertEqual(self.item_pair('deepseatooth', 'clamperl', True, normal), (1, 1))
        self.assertEqual(self.item_pair('deepseatooth', 'mew', False, water), (1, 1))
        self.assertEqual([int(x) for x in items.attack_modifier(self.items_t, j.asarray(ITEMS.index('deepseatooth')),
                                                                j.asarray(SPECIES.index('clamperl')), False)], [2, 1])
        # Deep Sea Scale: SpD x2 on Clamperl only (data/mods/gen4/items.ts:102-109); it modifies no attack stat.
        self.assertEqual(self.item_pair('deepseascale', 'clamperl', False, water), (1, 1))
        defense = lambda item, species, physical: [int(x) for x in items.defense_modifier(
            self.items_t, j.asarray(ITEMS.index(item)), j.asarray(SPECIES.index(species)), physical)]
        self.assertEqual(defense('deepseascale', 'clamperl', False), [2, 1])
        self.assertEqual(defense('deepseascale', 'clamperl', True), [1, 1])
        self.assertEqual(defense('deepseascale', 'mew', False), [1, 1])
        self.assertEqual(defense('deepseatooth', 'clamperl', False), [1, 1])
        # Soul Dew is unchanged.
        self.assertEqual(defense('souldew', 'latias', False), [3, 2])
        self.assertEqual(defense('souldew', 'clamperl', False), [1, 1])

    def test_consume_pinch(self):
        import jax.numpy as j
        from gpu_engine import items
        names = ['apicotberry', 'apicotberry', 'ganlonberry', 'ganlonberry', 'apicotberry', 'ganlonberry']
        item = j.asarray([ITEMS.index(n) for n in names])
        hp = j.asarray([25, 26, 25, 0, 25, 25])
        boosts = j.zeros((6, 7), j.int32).at[4, 3].set(6).at[5, 1].set(-2)
        after_item, after_boosts = items.consume_pinch(self.items_t, item, boosts, hp, j.full((6,), 101))
        # hp <= maxhp/4 (101/4 = 25.25): 25 eats, 26 does not; a fainted holder does not; eaten at the +6 cap.
        self.assertEqual(after_item.tolist(), [0, ITEMS.index('apicotberry'), 0, ITEMS.index('ganlonberry'), 0, 0])
        self.assertEqual(after_boosts.tolist(), [[0, 0, 0, 1, 0, 0, 0], [0] * 7, [0, 1, 0, 0, 0, 0, 0], [0] * 7,
                                                 [0, 0, 0, 6, 0, 0, 0], [0, -1, 0, 0, 0, 0, 0]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StepTests(unittest.TestCase):
    """Whole steps, in the style of tests/test_gpu_engine_items.py: only the held item differs between the runs."""
    NAMES = ['_none', 'hit', 'splash', 'struggle']

    def setUp(self):
        import jax.numpy as j
        from gpu_engine import effects, items, transition
        from gpu_engine.state import empty_state
        self.j, self.t, self.empty = j, transition, empty_state
        meta = {'vocabulary': dict(moves=self.NAMES, items=ITEMS, species=SPECIES, types=TYPES, abilities=ABILITIES)}
        self.table = transition.MoveTable(j.array([0, 40, 0, 50]), j.array([0, 1, 1, 0]),
            j.array([False, True, False, True]), j.full((4,), 100), j.ones((4,), bool), j.zeros((4,), j.int32),
            j.ones((18, 18), j.int32), j.ones((18, 18), j.int32), j.array(3), effects.from_metadata(meta),
            items.from_metadata(meta))

    def live(self, batch=16):
        j = self.j
        s = self.empty(batch, seed=71)
        stats = j.full_like(s.stats, 200).at[..., 0].set(1000)
        return s._replace(stats=stats, level=j.full_like(s.level, 100), hp=j.full_like(s.hp, 1000),
            max_hp=j.full_like(s.hp, 1000), pp=j.full_like(s.pp, 10), moves=j.full_like(s.moves, 2),
            species=j.full_like(s.species, SPECIES.index('mew')), types=s.types.at[..., 0].set(1),
            done=j.zeros_like(s.done))

    def play(self, s, own='splash', foe='splash', table=None):
        s = s._replace(moves=s.moves.at[:, 0, 0, 0].set(self.NAMES.index(own)).at[:, 1, 0, 0].set(self.NAMES.index(foe)))
        return self.t.step(s, self.j.zeros(s.active.shape, self.j.int32), table or self.table).state

    def hit_table(self, typ):
        return self.table._replace(type=self.table.type.at[1].set(TYPES.index(typ)),
                                   physical=self.table.physical.at[1].set(typ in GEN3_PHYSICAL))

    def foe_hp(self, s, table, item=0, species=None, foe_item=0, foe_species=None):
        s = s._replace(item=s.item.at[:, 0, 0].set(item).at[:, 1, 0].set(foe_item))
        if species is not None:s = s._replace(species=s.species.at[:, 0, 0].set(species))
        if foe_species is not None:s = s._replace(species=s.species.at[:, 1, 0].set(foe_species))
        return np.asarray(self.play(s, 'hit', table=table).hp[:, 1, 0])

    def test_type_items_raise_matching_damage_only(self):
        s = self.live()
        for name, (typ, _, _, _) in SIM_TYPE_ITEMS.items():
            with self.subTest(item=name):
                table = self.hit_table(typ)
                reference = self.foe_hp(s, table)
                boosted = self.foe_hp(s, table, ITEMS.index(name))
                self.assertTrue(np.all(boosted <= reference) and np.any(boosted < reference))
                other = 'normal' if typ != 'normal' else 'fighting'
                table = self.hit_table(other)
                np.testing.assert_array_equal(self.foe_hp(s, table, ITEMS.index(name)), self.foe_hp(s, table))

    def test_sea_incense_is_weaker_than_mystic_water(self):
        s = self.live()
        table = self.hit_table('water')
        plain, incense, water = (self.foe_hp(s, table, ITEMS.index(n)) if n else self.foe_hp(s, table)
                                 for n in (None, 'seaincense', 'mysticwater'))
        self.assertTrue(np.all(incense <= plain) and np.all(water <= incense) and np.any(water < incense))

    def test_clamperl_items(self):
        s = self.live()
        clamperl, mew = SPECIES.index('clamperl'), SPECIES.index('mew')
        special, physical = self.hit_table('water'), self.hit_table('normal')
        tooth, scale = ITEMS.index('deepseatooth'), ITEMS.index('deepseascale')
        reference = self.foe_hp(s, special, species=clamperl)
        doubled = self.foe_hp(s, special, tooth, species=clamperl)
        self.assertTrue(np.all(doubled <= reference) and np.any(doubled < reference))
        np.testing.assert_array_equal(self.foe_hp(s, special, tooth, species=mew), self.foe_hp(s, special, species=mew))
        np.testing.assert_array_equal(self.foe_hp(s, physical, tooth, species=clamperl),
                                      self.foe_hp(s, physical, species=clamperl))
        reference = self.foe_hp(s, special, foe_species=clamperl)
        shielded = self.foe_hp(s, special, foe_item=scale, foe_species=clamperl)
        self.assertTrue(np.all(shielded >= reference) and np.any(shielded > reference))
        np.testing.assert_array_equal(self.foe_hp(s, physical, foe_item=scale, foe_species=clamperl),
                                      self.foe_hp(s, physical, foe_species=clamperl))
        np.testing.assert_array_equal(self.foe_hp(s, special, foe_item=scale, foe_species=mew),
                                      self.foe_hp(s, special, foe_species=mew))

    def test_residual_pinch_berries(self):
        for name, (stage, _, _, _) in SIM_PINCH.items():
            for seat in (0, 1):
                with self.subTest(item=name, seat=seat):
                    s = self.live(1)
                    s = s._replace(item=s.item.at[0, seat, 0].set(ITEMS.index(name)),
                                   hp=s.hp.at[0, seat, 0].set(250))
                    result = self.play(s)
                    self.assertEqual(int(result.item[0, seat, 0]), 0)
                    self.assertEqual(np.asarray(result.boosts[0, seat, 0]).tolist(),
                                     [int(k == stage) for k in range(7)])
                    s = s._replace(hp=s.hp.at[0, seat, 0].set(251))
                    result = self.play(s)
                    self.assertEqual(int(result.item[0, seat, 0]), ITEMS.index(name))
                    self.assertEqual(np.asarray(result.boosts[0, seat, 0]).tolist(), [0] * 7)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PinchCompileTests(unittest.TestCase):
    """engine_pinch_item_callbacks.compile_data accepts the five-berry table (fixture as in
    tests/test_gpu_engine_pinch_item_owning.py; needs node and the built December Showdown)."""
    BERRIES = {'liechiberry': ('Liechi Berry', 0), 'petayaberry': ('Petaya Berry', 2), 'salacberry': ('Salac Berry', 4),
               'apicotberry': ('Apicot Berry', 3), 'ganlonberry': ('Ganlon Berry', 1)}

    @classmethod
    def setUpClass(cls):
        from pokezero.category_vocab import CategoryVocabulary
        from pokezero.randbat import (Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant,
                                      RandbatSourceMetadata)
        from gpu_engine import engine_public_events as public, engine_request_source as request
        from gpu_engine import public_belief, transition as tr, v4_encoder as v4
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from _showdown_root import engine_showdown_root
        import test_gpu_engine_protect_owning as fixtures
        fixtures.ProtectOwningTests.setUpClass();f=fixtures.ProtectOwningTests
        cls.metadata = deepcopy(f.metadata)
        for n in cls.BERRIES:
            if n not in cls.metadata['vocabulary']['items']:cls.metadata['vocabulary']['items'].append(n)
        shown = ('Leftovers',) + tuple(name for name, _ in cls.BERRIES.values())
        variants = {n: Gen3RandbatSpeciesUniverse(n, 80, tuple(Gen3RandbatVariant('pinch-'+n+'-'+item, 'authored', n,
                    'authored', 80, f.names, 'Pressure', item) for item in shown))
                    for n in cls.metadata['vocabulary']['species'][1:]}
        source = Gen3RandbatSource(RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'literal-pinch-source'),
                                   variants)
        labels = set(f.catalog.vocabulary.tokens) | {'belief:possible_item:'+n for n in cls.BERRIES}
        catalog = v4.compile_encoder(public_belief.compile_source(source), f.dex, CategoryVocabulary(tuple(sorted(labels))),
                                     checkpoint_sha256='a'*64, feature_masks=f.catalog.masks.__dict__,
                                     simulator_revision=ENGINE_MECHANICS_REVISION)
        cls.table = tr.tables_from_metadata(cls.metadata)
        cls.producer = public.compile_catalog(cls.metadata, cls.table, public_moves=catalog.moves, dex=f.dex,
                                              exposure=public.HealthExposure(public.SHOWDOWN, 'gen3randombattle', True, False))
        cls.rules = request.load_source_rules(engine_showdown_root(), cls.metadata)

    def test_accepts_the_five_berry_table(self):
        from gpu_engine import engine_pinch_item_callbacks as cb
        names = self.metadata['vocabulary']['items']
        data = cb.compile_data(self.producer, self.metadata, self.rules)
        want = [self.BERRIES[n][1] if n in self.BERRIES else -1 for n in names]
        self.assertEqual(np.asarray(data.stats).tolist(), want)
        self.assertEqual(np.asarray(self.table.items.pinch_stat).tolist(), want)

    def test_a_wrong_stage_or_an_unknown_pinch_item_still_refuses(self):
        from dataclasses import replace
        from gpu_engine import engine_pinch_item_callbacks as cb
        names = self.metadata['vocabulary']['items']
        items_t = self.table.items
        wrong = items_t._replace(pinch_stat=items_t.pinch_stat.at[names.index('apicotberry')].set(1))
        with self.assertRaisesRegex(ValueError, 'pinch handler/table differs'):
            cb.compile_data(replace(self.producer, engine_table=self.table._replace(items=wrong)), self.metadata,
                            self.rules)
        plain = next(i for i, n in enumerate(names) if i and n not in self.BERRIES)
        unknown = items_t._replace(pinch_stat=items_t.pinch_stat.at[plain].set(0))
        with self.assertRaisesRegex(ValueError, 'unsupported installed pinch item'):
            cb.compile_data(replace(self.producer, engine_table=self.table._replace(items=unknown)), self.metadata,
                            self.rules)


if __name__ == '__main__':
    unittest.main()
