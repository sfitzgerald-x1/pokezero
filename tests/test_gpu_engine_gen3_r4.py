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

R4 amend:
- Pursuit's switch-out intercept applies the CURRENT holder's Black Glasses, including one received by Trick
  (PursuitTransferTests); r4.json no longer carries the Black Glasses/Pursuit conditional (FragmentTests);
- Apicot and Ganlon produce exact FULL events with owning receipts (PinchFullOwningTests).
R4 amend 2:
- at the +6 cap all five stat berries are eaten and emit the simulator's '-enditem|<mon>|<Berry>|[eat]' then
  '-boost|<mon>|<stat>|0' (SIM_CAP_LINES): a zero-delta owned receipt, a delta-0 semantic BOOST and the FULL cap schema,
  for each side holding the berry and both owners (PinchFullOwningTests.test_all_five_berries_at_the_cap_both_owners,
  SourceTextTests.test_pinch_berry_at_the_cap); Ganlon's not-eaten controls sit beside Apicot's.
R4 amend 2, named changes:
- training parity: transition.step_with_public, run eagerly, reveals and removes a stat berry eaten at +6 and leaves
  the public stages unchanged for both observers, for all five berries, with above-threshold, fainted and
  ineligible (battle already over) controls (TrainingPublicCapTests);
- targeted mutation controls for the FULL cap-column lookup and the lifecycle delta (PinchCapMutationTests, and
  PinchFullOwningTests.test_cap_lookup_table_mutants_are_rejected).
"""
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

import numpy as np

HAS_JAX = bool(importlib.util.find_spec('jax'))
ROOT = Path(__file__).resolve().parents[1]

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
# The three berries implemented before R4, same layout (Gen 3 residual entries and base onEat).
SIM_PINCH_OLDER = {
    'liechiberry': (0, 'atk', 176, 3418),  # data/mods/gen3/items.ts:176-186; data/items.ts:3418-3420
    'petayaberry': (2, 'spa', 280, 4577),  # data/mods/gen3/items.ts:280-290; data/items.ts:4577-4579
    'salacberry': (4, 'spe', 307, 5526),   # data/mods/gen3/items.ts:307-317; data/items.ts:5526-5528
}
# The exact public lines the simulator prints when a stat berry is eaten with its stat already at +6 ({mon} is the
# holder's 'p1a: <Species>' / 'p2a: <Species>' ident):
# - '|-enditem|{mon}|<Berry>|[eat]': eatItem, sim/pokemon.ts:1806 (no boost precondition, :1802-1805);
# - '|-boost|{mon}|<stat>|0': onEat's this.boost({<stat>: 1}) is capped to 0 by getCappedBoost (sim/battle.ts:2067;
#   sim/pokemon.ts:1237), boostBy is 0, and an Item effect takes the non-secondary, non-self branch
#   this.add(msg, target, boostName, boostBy) (sim/battle.ts:2113-2114): no '[from] item:' suffix.
SIM_CAP_LINES = {
    'liechiberry': ('|-enditem|{mon}|Liechi Berry|[eat]', '|-boost|{mon}|atk|0'),
    'petayaberry': ('|-enditem|{mon}|Petaya Berry|[eat]', '|-boost|{mon}|spa|0'),
    'salacberry': ('|-enditem|{mon}|Salac Berry|[eat]', '|-boost|{mon}|spe|0'),
    'apicotberry': ('|-enditem|{mon}|Apicot Berry|[eat]', '|-boost|{mon}|spd|0'),
    'ganlonberry': ('|-enditem|{mon}|Ganlon Berry|[eat]', '|-boost|{mon}|def|0'),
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
# Gen 3 batch W22 (I6) appends the [S] field ditto_species; it is a species field, not an item field.
SPECIES_FIELDS = frozenset({'club_species', 'ball_species', 'dew_species', 'sea_species', 'ditto_species'})
OLD_FIELDS = ('leftovers', 'lum', 'choice_band', 'thick_club', 'light_ball', 'club_species', 'ball_species', 'soul_dew',
              'dew_species', 'pinch_stat', 'knock_off', 'sticky_hold', 'trick', 'white_herb', 'type_boost')
NEW_FIELDS = ('boost_q12', 'deep_sea_tooth', 'deep_sea_scale', 'sea_species')
# Gen 3 batch W22 (I6) appended two fields after R4's (gpu_engine/items.py ItemTable); R4's positions are unchanged.
W22_FIELDS = ('metal_powder', 'ditto_species')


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
        # CHANGED EXPECTATION (Gen 3 W19 + W22): R4's fields keep their positions; batch W19's declared suffix
        # ('i2_heal', 'i2_flavour', 'nature_minus') and batch W22's (W22_FIELDS) are appended after them.
        self.assertEqual(items.ItemTable._fields[:len(OLD_FIELDS + NEW_FIELDS)], OLD_FIELDS + NEW_FIELDS)
        self.assertEqual(items.ItemTable._fields,
                         OLD_FIELDS + NEW_FIELDS + ('i2_heal', 'i2_flavour', 'nature_minus') + W22_FIELDS)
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
        cls.battle = (root / 'sim/battle.ts').read_text()
        cls.pokemon = (root / 'sim/pokemon.ts').read_text()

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
                # No eat precondition besides the residual HP test: no TryEatItem/onTryEatItem on either entry.
                self.assertNotIn('TryEatItem', body)
                self.assertNotIn('TryEatItem', base)

    def test_older_pinch_berries(self):
        """Liechi/Petaya/Salac: the same Gen 3 residual entry and an unconditional onEat boost of 1 (SIM_PINCH_OLDER)."""
        for name, (_, stat, line, eat_line) in SIM_PINCH_OLDER.items():
            with self.subTest(item=name):
                at, body = self.block(self.gen3, name)
                self.assertEqual(at, line)
                for text in ('onUpdate: undefined', 'onResidualOrder: 10', 'onResidualSubOrder: 4',
                             'pokemon.hp <= pokemon.maxhp / 4', 'pokemon.eatItem();'):
                    self.assertIn(text, body)
                lines = self.base.splitlines()
                self.assertEqual(lines[eat_line - 1].strip(), 'onEat(pokemon) {')
                self.assertEqual(lines[eat_line].strip(), f'this.boost({{ {stat}: 1 }});')
                _, base = self.block(self.base, name)
                self.assertNotIn('TryEatItem', body)
                self.assertNotIn('TryEatItem', base)

    def test_pinch_berry_at_the_cap(self):
        """R4 amend 2: at +6 the simulator still eats the berry and prints a zero boost (no [from]): SIM_CAP_LINES.

        eatItem (sim/pokemon.ts:1791-1832) prints -enditem and runs onEat with no boost precondition; boost()
        caps the request (sim/battle.ts:2067, getCappedBoost sim/pokemon.ts:1231-1240 clamps to 0 at +6), so boostBy is 0
        and the non-secondary, non-self branch adds '-boost|<mon>|<stat>|0' (sim/battle.ts:2113-2114). The engine eats
        the berry at the cap (items.consume_pinch, ModifierTests.test_consume_pinch), the callback owns a zero-delta
        receipt, and FULL emits the cap pair (PinchFullOwningTests)."""
        lines = self.pokemon.splitlines()
        self.assertEqual(lines[1806 - 1].strip(), "this.battle.add('-enditem', this, item, '[eat]');")
        self.assertEqual(lines[1237 - 1].strip(), 'cappedBoost[boostName] = this.battle.clampIntRange(this.boosts[boostName] '
                         '+ boost, -6, 6) - this.boosts[boostName];')
        blines = self.battle.splitlines()
        self.assertEqual(blines[2067 - 1].strip(), 'boost = target.getCappedBoost(boost);')
        self.assertEqual(blines[2113 - 1].strip(), '} else if (!isSecondary && !isSelf) {')
        self.assertEqual(blines[2114 - 1].strip(), 'this.add(msg, target, boostName, boostBy);')
        start = self.pokemon.index('\teatItem(force?: boolean')
        end = self.pokemon.index('\n\t}\n', start)
        eat = self.pokemon[start:end]
        self.assertLess(eat.index("this.battle.add('-enditem', this, item, '[eat]');"),
                        eat.index("this.battle.singleEvent('Eat', item, this.itemState, this, source, sourceEffect);"))
        self.assertNotIn('boost', eat)
        self.assertIn('cappedBoost[boostName] = this.battle.clampIntRange(this.boosts[boostName] + boost, -6, 6) - '
                      'this.boosts[boostName];', self.pokemon)
        start = self.battle.index('\tboost(\n')
        body = self.battle[start:self.battle.index('\n\t}\n', start)]
        self.assertIn('boost = target.getCappedBoost(boost);', body)
        self.assertRegex(body, r"\} else if \(!isSecondary && !isSelf\) \{\s*this\.add\(msg, target, boostName, boostBy\);")
        self.assertIn("this.add(msg, target, boostName, boostBy, '[from] item: ' + effect.name);", body)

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
            self.items_t, j.asarray(ITEMS.index(item)), j.asarray(SPECIES.index(species)), physical, transformed=False)]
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


class FragmentTests(unittest.TestCase):
    """R4 amend: the Black Glasses/Pursuit holder refusal is retired (pursuit.intercept passes move_type)."""

    def test_no_conditional_and_black_glasses_still_listed(self):
        doc = json.loads((Path(__file__).resolve().parents[1] / 'gpu_engine/ported/r4.json').read_text(encoding='utf-8'))
        self.assertEqual(doc['conditional'], [])
        self.assertEqual(doc['retires'], [])
        self.assertIn('blackglasses', [row['id'] for row in doc['items']])
        self.assertEqual(sorted(row['id'] for row in doc['items']), sorted(BATCH))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PursuitTransferTests(unittest.TestCase):
    """R4 amend: Pursuit's switch-out intercept runs useMove (data/mods/gen3/moves.ts:513-516), so getDamage's ModifySpA
    sees Pursuit and the holder's CURRENT item: Black Glasses (data/mods/gen3/items.ts:48-57, move?.type === 'Dark')
    boosts it by chainModify(1.1) wherever the item came from. Turn 1 is a whole step in which side 1 uses Trick
    (transition.step's Trick swap); turn 2 is the intercept (pursuit.intercept) with explicit rolls."""
    NAMES = ['_none', 'pursuit', 'splash', 'trick', 'struggle']
    HELD = ['_none', 'blackglasses', 'charcoal']
    NONE_ITEM, GLASSES, CHARCOAL = 0, 1, 2

    def setUp(self):
        import jax.numpy as j
        from gpu_engine import effects, items, mechanics, pursuit, transition
        from gpu_engine.state import empty_state
        self.j, self.m, self.p, self.t, self.empty = j, mechanics, pursuit, transition, empty_state
        meta = {'vocabulary': dict(moves=self.NAMES, items=self.HELD, species=['_none', 'mew'], types=TYPES,
                                   abilities=['_none'])}
        dark, psychic = TYPES.index('dark'), TYPES.index('psychic')
        self.table = transition.MoveTable(j.array([0, 40, 0, 0, 50]), j.array([0, dark, 1, psychic, 0]),
            j.array([False, False, False, False, True]), j.full((5,), 100), j.ones((5,), bool), j.zeros((5,), j.int32),
            j.ones((18, 18), j.int32), j.ones((18, 18), j.int32), j.array(4), effects.from_metadata(meta),
            items.from_metadata(meta), pursuit=pursuit.from_metadata(meta))

    def live(self, own_items, foe_items):
        j = self.j
        b = len(own_items)
        s = self.empty(b, seed=71)
        stats = j.full_like(s.stats, 200).at[..., 0].set(1000).at[..., 3].set(333)
        moves = j.full_like(s.moves, self.NAMES.index('splash'))
        moves = moves.at[:, 0, 0, 0].set(self.NAMES.index('pursuit')).at[:, 1, 0, 0].set(self.NAMES.index('trick'))
        item = s.item.at[:, 0, 0].set(j.asarray(own_items)).at[:, 1, 0].set(j.asarray(foe_items))
        # Normal attacker (no Dark STAB), Normal target.
        return s._replace(stats=stats, level=j.full_like(s.level, 73), hp=j.full_like(s.hp, 1000),
            max_hp=j.full_like(s.hp, 1000), pp=j.full_like(s.pp, 10), moves=moves, item=item,
            species=j.full_like(s.species, 1), types=s.types.at[..., 0].set(1), done=j.zeros_like(s.done))

    def expected(self, num, den):
        return int(self.m.gen3_damage(level=73, power=80, attack=333, defense=200, physical=False, critical=False,
            attack_num=num, attack_den=den, stab=False, effectiveness_num=1, effectiveness_den=1, immune=False, roll=100))

    def test_black_glasses_received_by_trick_boosts_the_intercept(self):
        j = self.j
        G, C, N = self.GLASSES, self.CHARCOAL, self.NONE_ITEM
        # Lanes: (Pursuit user's item, Trick user's item) before turn 1.
        own, foe = [N, G, N, N, G], [G, N, C, N, G]
        s = self.live(own, foe)
        b = len(own)
        # Turn 1: side 0 uses Splash (slot 1), side 1 uses Trick (slot 0).
        s = self.t.step(s, j.tile(j.array([[1, 0]]), (b, 1)), self.table).state
        # Trick fails only when neither holds an item (lane 3); an identical pair swaps unchanged (lane 4).
        self.assertEqual(np.asarray(s.item[:, 0, 0]).tolist(), [G, N, C, N, G])
        self.assertEqual(np.asarray(s.item[:, 1, 0]).tolist(), [N, G, N, N, G])
        self.assertEqual(np.asarray(s.hp[:, 1, 0]).tolist(), [1000] * b)
        # Turn 2: side 0's Pursuit intercepts side 1's switch; no crit (chance[:, 4] != 0), top roll.
        chance = j.zeros((b, 12), j.int32).at[:, 4].set(1).at[:, 5].set(15)
        r, used, _ = self.p.intercept(s, 0, j.zeros(b, j.int32), j.full(b, self.NAMES.index('pursuit')), chance,
                                      self.table, eligible=True, contact_roll=j.zeros(b, j.int32),
                                      crit_third=j.ones(b, j.int32))
        self.assertTrue(bool(j.all(used)))
        boosted, plain = self.expected(4505, 4096), self.expected(1, 1)
        self.assertNotEqual(boosted, plain)
        # Lane 0: received Black Glasses by Trick (the transferred-item case); lane 4: still holds it. Negatives: lane 1
        # gave its Black Glasses away, lane 2 received Charcoal (Fire), lane 3 holds nothing.
        self.assertEqual((1000 - np.asarray(r.hp[:, 1, 0])).tolist(), [boosted, plain, plain, plain, boosted])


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


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PinchFullOwningTests(unittest.TestCase):
    """R4 amend: Apicot and Ganlon through the original residual setter and both FULL writer components, as
    tests/test_gpu_engine_pinch_item_owning.py does for Liechi/Petaya/Salac (same fixture, five berries).

    A successful +1 emits the simulator's pair '-enditem|<mon>|<Berry>|[eat]' (sim/pokemon.ts:1806) and
    '-boost|<mon>|<stat>|1|[from] item: <Berry>' (sim/battle.ts:2099-2100) with an owning receipt. At the +6 cap the
    simulator still eats the berry and prints SIM_CAP_LINES (sim/pokemon.ts:1806; sim/battle.ts:2067,2113-2114): the
    numerical path eats it (stage stays 6), the callback owns a zero-delta receipt (old 6, new 6) and both owners' FULL
    frames carry the cap pair, for all five berries on either side."""
    BERRIES = PinchCompileTests.BERRIES

    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from pokezero.category_vocab import CategoryVocabulary
        from pokezero.randbat import (Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant,
                                      RandbatSourceMetadata)
        from gpu_engine import engine_direct_hit_controls as direct, engine_full_v4_event_device as full
        from gpu_engine import engine_leftovers_callbacks as leftovers, engine_own_facts as own
        from gpu_engine import engine_public_events as public, engine_request_source as request
        from gpu_engine import engine_retained_encoder_driver as driver, public_belief, transition as tr, v4_encoder as v4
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
        cls.catalog = v4.compile_encoder(public_belief.compile_source(source), f.dex, CategoryVocabulary(tuple(sorted(labels))),
                                         checkpoint_sha256='a'*64, feature_masks=f.catalog.masks.__dict__,
                                         simulator_revision=ENGINE_MECHANICS_REVISION)
        cls.table = tr.tables_from_metadata(cls.metadata)
        cls.producer = public.compile_catalog(cls.metadata, cls.table, public_moves=cls.catalog.moves, dex=f.dex,
                                              exposure=public.HealthExposure(public.SHOWDOWN, 'gen3randombattle', True, False))
        cls.rules = request.load_source_rules(engine_showdown_root(), cls.metadata)
        cls.req = request.compile_request_source(cls.metadata, vocabulary=cls.catalog.vocabulary, dex=f.dex,
                                                 checkpoint_sha256='a'*64, rules=cls.rules, lifecycle_catalog=cls.producer)
        cls.helper = direct.compile_direct_hit_controls(engine_catalog=cls.producer, metadata=cls.metadata,
                                                        source_rules=cls.rules)
        cls.prepared = driver.prepare(cls.req, own.compile_own_facts(cls.req, cls.catalog), public_mode='retained-full',
            account_source_sites=True, track_kernel_risks=True, frame_input_mode='source-witness',
            leftovers_compiled=leftovers.compile_leftovers(cls.metadata, engine_catalog=cls.producer),
            leftovers_mode='retained', direct_hit_compiled=cls.helper, direct_hit_mode='kernel-event',
            fake_forward=lambda _: driver.FakeScores(j.zeros(9), j.array(0, j.int32)))
        cls.runtime = driver._checked(cls.prepared)
        cls.kw = dict(catalog=cls.producer, expected_binding=cls.producer.binding,
                      expected_engine_binding=np.asarray(cls.producer.engine_binding, np.uint32))
        cls.fold = staticmethod(jax.jit(lambda s, fr, p: full.project_and_fold(s, fr, cls.runtime['public'].device, p,
                                                                              cls.catalog)))

    def component(self, berries, hp, capped, ineligible=(), refusal=None):
        """One residual pinch call per row; side = row % 2. capped: rows whose berry stat starts at +6."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_execution_completeness as ex, engine_kernel_frame_risk as risk
        from gpu_engine import engine_full_v4_event_device as full, engine_lifecycle_callbacks as life
        from gpu_engine import engine_pinch_item_callbacks as cb, items, v4_encoder as v4
        from test_gpu_engine_gameplay_stream_comparison import state as literal_state
        b = len(berries);rows = j.arange(b);zero = j.zeros(b, j.int32);yes = j.ones(b, bool);actor = rows % 2
        s = literal_state()
        s = jax.tree.map(lambda v: j.broadcast_to(v, (b,)+v.shape[1:]) if hasattr(v, 'shape') and v.ndim and v.shape[0] == 1
                         else v, s)
        active = j.stack((zero+3, zero+4), axis=1)
        s = s._replace(active=active, species=j.broadcast_to(j.array([1, 2])[None, :, None], (b, 2, 6)),
                       ability=j.zeros_like(s.ability), base_ability=j.zeros_like(s.base_ability), gender=j.ones_like(s.gender))
        cursor = life.register(rows+53101, **self.kw);initial = life._tape(cursor, self.producer, 64)
        for side in (0, 1):
            initial = life._reveal(initial, s, zero+side, zero-1, active[:, side], eligible=yes, replacement=~yes,
                                   baton=~yes, initial=True)
        initial = initial._replace(cursor=initial.cursor._replace(initialized=yes));initial = life._turn(initial, yes)
        frame = life.LifecycleResult(s, initial.cursor, initial, life.snapshot(cursor), life.snapshot(initial.cursor), ~yes,
                                     zero)
        consumers = []
        for owner in (0, 1):
            stream = full.register(cursor.stream_id, zero+owner, compiled=self.runtime['public'])
            pub = v4.initialize(self.catalog, stream_ids=cursor.stream_id, owner_sides=zero+owner)
            r = self.fold(stream, frame, pub);self.assertEqual(r.projection.error.tolist(), [0]*b)
            consumers.append((r.projection.state, r.public))
        tape = life._tape(initial.cursor, self.producer, 64);account = self.runtime['execution_compiled']
        r = self.runtime['kernel_risk_compiled']
        tape = ex.begin_on_tape(tape, ex.initialize(cursor.stream_id, compiled=account), account.device, active=yes)
        carry = risk.begin_frame_device(risk.initialize_device(tape.stream_id, r.device), tape, r.device, active=yes)
        tape = tape._replace(execution=tape.execution._replace(risks=risk.Context(carry, r.device)),
                             refusal=j.array([1]*b if refusal is None else refusal, j.int32))
        names = self.metadata['vocabulary']['items']
        item = j.array([names.index(n) for n in berries], j.int32)
        hp = j.array(hp, j.int32);maximum = zero+100
        old = np.zeros((b, 7), np.int32)
        for row in capped:old[row, self.BERRIES[berries[row]][1]] = 6
        old = j.asarray(old);eligible = j.array([row not in ineligible for row in range(b)])
        tape, p = cb.begin(tape, s, actor, item, old, hp, maximum, self.table.items, self.runtime['direct_hit_context'],
                           eligible=eligible)
        after_item, after_boosts = jax.jit(lambda a, z, h: items.consume_pinch(self.table.items, a, z, h, maximum,
                                                                               eligible=eligible))(item, old, hp)
        tape = cb.finish(tape, p, after_item, after_boosts)
        return s, initial.cursor, consumers, tape, after_item, after_boosts

    def expected_words(self, lines, who):
        """public_wire's own projection of the simulator lines for the holder on side who."""
        from gpu_engine import public_wire, v4_encoder as v4
        ids = {side: f'p{side+1}a: '+self.catalog.species.names[side+1] for side in (0, 1)}
        wire, _ = public_wire.project_lines(public_wire.WireState(),
            [f'|switch|{ids[side]}|{self.catalog.species.names[side+1]}, L80, M|100/100' for side in (0, 1)]
            + ['|turn|1'], **v4.wire_kwargs(self.catalog))
        _, packets = public_wire.project_lines(wire, [line.format(mon=ids[who]) for line in lines],
                                               **v4.wire_kwargs(self.catalog))
        return np.asarray([e.words() for p in packets for e in p.events], np.int32)

    def fold_rows(self, s, cursor, consumers, tape, keep, fold=None):
        """Both owners' FULL projections of the receipts on rows < keep (later rows' receipts are dropped). fold: the
        projector to use (default: the compiled runtime's own, self.fold)."""
        import jax.numpy as j
        from gpu_engine import engine_lifecycle_callbacks as life
        b = len(tape.count)
        clean = tape._replace(count=j.where(j.arange(b) < keep, tape.count, 0))
        frame = life.LifecycleResult(s, clean.cursor, clean, life.snapshot(cursor), life.snapshot(clean.cursor),
                                     j.zeros(b, bool), j.zeros(b, j.int32))
        fold = self.fold if fold is None else fold
        return [fold(stream, frame, pub) for stream, pub in consumers]

    def test_compiled_keys(self):
        keys = np.asarray(self.runtime['public'].device.pinch_items)
        names = self.metadata['vocabulary']['items']
        self.assertEqual(keys.shape, (len(names), 2))
        for n in self.BERRIES:
            # Column 0: the +1 pair; column 1: the +6 cap pair (SIM_CAP_LINES). Distinct schemas.
            self.assertGreater(int(keys[names.index(n), 0]), 0, n)
            self.assertGreater(int(keys[names.index(n), 1]), 0, n)
            self.assertNotEqual(int(keys[names.index(n), 0]), int(keys[names.index(n), 1]), n)
        for i, n in enumerate(names):
            if n not in self.BERRIES:
                self.assertEqual(keys[i].tolist(), [0, 0], n)

    def test_apicot_ganlon_owning_and_exact_full_words(self):
        from gpu_engine import engine_pinch_item_callbacks as cb
        # Rows (side = row % 2): Apicot (side 0) and Ganlon (side 1) uncapped; the same two at +6 (SpD for Apicot, Def
        # for Ganlon); Apicot above the threshold (26/100), fainted, ineligible; Ganlon on an already-refused row; then
        # Ganlon's not-eaten controls beside Apicot's: above the threshold (26/100), fainted, ineligible.
        berries = ('apicotberry', 'ganlonberry', 'apicotberry', 'ganlonberry', 'apicotberry', 'apicotberry', 'apicotberry',
                   'ganlonberry', 'ganlonberry', 'ganlonberry', 'ganlonberry')
        s, cursor, consumers, tape, new, boosts = self.component(
            berries, [25, 25, 25, 25, 26, 0, 25, 25, 26, 0, 25], capped=(2, 3), ineligible=(6, 10),
            refusal=[1]*7+[257]+[1]*3)
        names = self.metadata['vocabulary']['items']
        apicot, ganlon = names.index('apicotberry'), names.index('ganlonberry')
        self.assertEqual(cb.owned(tape, 0).tolist(), [True]*4+[False]*3+[True]+[False]*3)
        self.assertEqual(tape.count.tolist(), [1]*4+[0]*3+[1]+[0]*3)
        self.assertEqual(np.asarray(new).tolist(), [0, 0, 0, 0, apicot, apicot, apicot, 0, ganlon, ganlon, ganlon])
        self.assertEqual((int(boosts[0, 3]), int(boosts[1, 1]), int(boosts[7, 1])), (1, 1, 1))
        # +6: eaten, the stage stays at the cap (the simulator's eatItem + capped boost); an owned zero-delta receipt.
        self.assertEqual((int(boosts[2, 3]), int(boosts[3, 1])), (6, 6))
        self.assertEqual(np.asarray(tape.words[2:4, 0, 7:9]).tolist(), [[6, 6], [6, 6]])
        self.assertEqual(np.asarray(tape.words[0:2, 0, 7:9]).tolist(), [[0, 1], [0, 1]])
        # Not eaten (Apicot rows 4-6, Ganlon rows 8-10): item kept, no stage change, no receipt, no refusal.
        for row in (4, 5, 6, 8, 9, 10):
            self.assertEqual(np.asarray(boosts[row]).tolist(), [0]*7, row)
            self.assertEqual(int(tape.refusal[row]), 1, row)
        self.assertEqual((int(tape.refusal[2]), int(tape.refusal[3])), (1, 1))
        self.assertEqual(int(tape.refusal[7]), 257)
        for owner, r in enumerate(self.fold_rows(s, cursor, consumers, tape, 4)):
            self.assertEqual(r.projection.error[:4].tolist(), [0, 0, 0, 0], owner)
            for row in range(4):
                name, stat = (('Apicot Berry', 'spd'), ('Ganlon Berry', 'def'))[row % 2]
                lines = ((f'|-enditem|{{mon}}|{name}|[eat]', f'|-boost|{{mon}}|{stat}|1|[from] item: {name}') if row < 2
                         else SIM_CAP_LINES[berries[row]])
                want = self.expected_words(lines, row % 2)
                actual = np.asarray(r.projection.frames.words[:, row])[np.asarray(r.projection.frames.valid[:, row])]
                np.testing.assert_array_equal(actual, want, (owner, row))

    def test_all_five_berries_at_the_cap_both_owners(self):
        """Each of the five berries held at +6 in its stat, once on each side; both owners see SIM_CAP_LINES."""
        from gpu_engine import engine_pinch_item_callbacks as cb
        berries = tuple(n for n in self.BERRIES for _ in (0, 1))
        b = len(berries)
        s, cursor, consumers, tape, new, boosts = self.component(berries, [25]*b, capped=range(b))
        self.assertEqual(cb.owned(tape, 0).tolist(), [True]*b)
        self.assertEqual(tape.count.tolist(), [1]*b)
        self.assertEqual(np.asarray(new).tolist(), [0]*b)
        self.assertEqual(tape.refusal.tolist(), [1]*b)
        for row, n in enumerate(berries):
            stage = self.BERRIES[n][1]
            self.assertEqual(np.asarray(boosts[row]).tolist(), [6 if k == stage else 0 for k in range(7)], n)
            # The receipt: holder side, item, stat, old 6, new 6.
            self.assertEqual(int(tape.words[row, 0, 1]), row % 2, n)
            self.assertEqual(np.asarray(tape.words[row, 0, 5:10]).tolist(),
                             [self.metadata['vocabulary']['items'].index(n), stage, 6, 6, 0], n)
        # A forged cap receipt is not owned: a stage past the cap, or a changed old stage.
        for col, value in ((8, 7), (8, 5), (7, 5)):
            bad = tape._replace(words=tape.words.at[0, 0, col].set(value))
            self.assertFalse(bool(cb.owned(bad, 0)[0]), (col, value))
        for owner, r in enumerate(self.fold_rows(s, cursor, consumers, tape, b)):
            self.assertEqual(r.projection.error.tolist(), [0]*b, owner)
            for row, n in enumerate(berries):
                want = self.expected_words(SIM_CAP_LINES[n], row % 2)
                actual = np.asarray(r.projection.frames.words[:, row])[np.asarray(r.projection.frames.valid[:, row])]
                np.testing.assert_array_equal(actual, want, (owner, n, row % 2))

    def plus_one_lines(self, berry):
        """The successful +1 pair (sim/pokemon.ts:1806; sim/battle.ts:2099-2100) for berry."""
        name, stat = self.BERRIES[berry][0], {**SIM_PINCH, **SIM_PINCH_OLDER}[berry][1]
        return (f'|-enditem|{{mon}}|{name}|[eat]', f'|-boost|{{mon}}|{stat}|1|[from] item: {name}')

    def accepted(self, results, berries, capped):
        """The acceptance the tests above apply: no FULL error, and every row's frames equal public_wire's projection of
        the simulator lines (SIM_CAP_LINES on capped rows, the +1 pair elsewhere), for both owners."""
        for r in results:
            if np.asarray(r.projection.error).any():
                return False
            for row, n in enumerate(berries):
                lines = SIM_CAP_LINES[n] if row in capped else self.plus_one_lines(n)
                want = self.expected_words(lines, row % 2)
                actual = np.asarray(r.projection.frames.words[:, row])[np.asarray(r.projection.frames.valid[:, row])]
                if actual.shape != want.shape or not np.array_equal(actual, want):
                    return False
        return True

    def test_cap_lookup_table_mutants_are_rejected(self):
        """R4 amend 2 mutation control for the FULL cap lookup (engine_full_v4_event_device: the key column is
        raw8==raw7). Each berry at +6 and at 0, on each side. The compiled tables pass the acceptance; tables whose
        two schema columns are collapsed or swapped (the behaviour of a lookup that ignores or inverts the cap column)
        must not: a FULL error, a refusal or different frames all count as rejection."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_full_v4_event_device as full
        berries = tuple(n for n in self.BERRIES for _ in (0, 1))
        rows = berries + berries
        capped = frozenset(range(len(berries)))
        s, cursor, consumers, tape, new, boosts = self.component(rows, [25]*len(rows), capped=capped)
        self.assertEqual(tape.count.tolist(), [1]*len(rows))
        self.assertEqual(np.asarray(tape.words[:len(berries), 0, 7:9]).tolist(), [[6, 6]]*len(berries))
        self.assertEqual(np.asarray(tape.words[len(berries):, 0, 7:9]).tolist(), [[0, 1]]*len(berries))
        self.assertTrue(self.accepted(self.fold_rows(s, cursor, consumers, tape, len(rows)), rows, capped))
        device = self.runtime['public'].device
        keys = np.asarray(device.pinch_items)

        def projector(tables):
            return jax.jit(lambda st, fr, p: full.project_and_fold(st, fr, tables, p, self.catalog))
        for label, columns in (('cap column ignored (+1 schema at the cap)', [0, 0]),
                               ('+1 column ignored (cap schema below the cap)', [1, 1]),
                               ('columns swapped', [1, 0])):
            with self.subTest(mutant=label):
                mutant = device._replace(pinch_items=j.asarray(keys[:, columns], dtype=device.pinch_items.dtype))
                try:
                    results = self.fold_rows(s, cursor, consumers, tape, len(rows), fold=projector(mutant))
                except ValueError:
                    continue
                self.assertFalse(self.accepted(results, rows, capped), label)


def _source_expression(path, match):
    """(source text, the one expression node `match` selects) in ROOT/path; match maps a node to an expression or None."""
    source = (ROOT / path).read_text()
    found = [e for e in (match(n) for n in ast.walk(ast.parse(source))) if e is not None]
    if len(found) != 1:
        raise AssertionError(f'{path}: expected one expression, found {len(found)}')
    return ast.get_source_segment(source, found[0])


def _evaluate(text, namespace):
    return eval(compile(text, '<engine expression>', 'eval'), {'__builtins__': {}}, dict(namespace))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PinchCapMutationTests(unittest.TestCase):
    """R4 amend 2 targeted mutation controls. The engine's own expressions, read from the current source by AST and
    evaluated on literal receipts (no engine compile): the lifecycle pinch payload's delta (raw[:,8]-raw[:,7]) and the
    FULL writer's pinch key lookup (column raw8==raw7). Each named mutant of that exact text must change the result on
    the same rows. Receipt words: 5 item, 6 stat, 7 old stage, 8 new stage."""
    # (old, new) stages: cap rows (6, 6) and successful rows (old, old+1).
    STAGES = ((6, 6), (5, 6), (0, 1), (3, 4), (6, 6))
    STATS = (3, 1, 0, 4, 2)

    def raw(self):
        import jax.numpy as j
        raw = np.zeros((len(self.STAGES), 10), np.int32)
        for row, ((old, new), stat) in enumerate(zip(self.STAGES, self.STATS)):
            raw[row, 5], raw[row, 6], raw[row, 7], raw[row, 8] = row + 1, stat, old, new
        return j.asarray(raw)

    def lifecycle_payload(self):
        def match(n):
            if (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id == 'pinch_payload'):
                return n.value
            return None
        return _source_expression('gpu_engine/engine_lifecycle_event_device.py', match)

    def full_lookup(self):
        def match(n):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'where'
                    and len(n.args) == 3 and isinstance(n.args[0], ast.Name) and n.args[0].id == 'pinch'):
                return n.args[1]
            return None
        return _source_expression('gpu_engine/engine_full_v4_event_device.py', match)

    def payload(self, text):
        import jax.numpy as j
        from gpu_engine import public_mon_state
        raw = self.raw()
        z = j.zeros(len(self.STAGES), j.int32)
        return np.asarray(_evaluate(text, dict(jnp=j, public_mon_state=public_mon_state, raw=raw, z=z,
                                                actor_enc=z + 7)))

    def lookup(self, text):
        import jax.numpy as j
        keys = np.zeros((8, 2), np.int32)
        for i in range(1, 8):
            keys[i] = (10 + i, 100 + i)
        tape = SimpleNamespace(words=self.raw()[:, None, :])
        return np.asarray(_evaluate(text, dict(jnp=j, tables=SimpleNamespace(pinch_items=j.asarray(keys)), tape=tape,
                                                index=0, len=len)))

    def test_lifecycle_delta_and_its_mutants(self):
        from gpu_engine import public_mon_state
        text = self.lifecycle_payload()
        payload = self.payload(text)
        self.assertEqual(payload.shape, (len(self.STAGES), 8))
        # The delta is the receipt's new-old: 0 at the cap, 1 below it.
        self.assertEqual(payload[:, 2].tolist(), [new - old for old, new in self.STAGES])
        self.assertEqual(payload[:, 2].tolist(), [0, 1, 1, 1, 0])
        self.assertEqual(payload[:, 1].tolist(), list(self.STATS))
        self.assertEqual(payload[:, 0].tolist(), [7]*len(self.STAGES))
        self.assertEqual(payload[:, 3].tolist(), [int(public_mon_state.DELTA)]*len(self.STAGES))
        for label, before, after in (('constant +1 (the pre-amend payload)', 'raw[:,8]-raw[:,7]', 'jnp.ones_like(z)'),
                                     ('inverted delta', 'raw[:,8]-raw[:,7]', 'raw[:,7]-raw[:,8]'),
                                     ('new minus the stat column', 'raw[:,8]-raw[:,7]', 'raw[:,8]-raw[:,6]'),
                                     ('constant 0', 'raw[:,8]-raw[:,7]', 'z')):
            with self.subTest(mutant=label):
                self.assertEqual(text.count(before), 1)
                mutated = self.payload(text.replace(before, after))
                self.assertNotEqual(mutated[:, 2].tolist(), payload[:, 2].tolist(), label)

    def test_full_cap_lookup_and_its_mutants(self):
        text = self.full_lookup()
        keys = self.lookup(text)
        # Cap rows (new == old) read column 1, successful rows column 0, at their own item row (word 5 = row + 1).
        want = [100 + row + 1 if old == new else 10 + row + 1 for row, (old, new) in enumerate(self.STAGES)]
        self.assertEqual(keys.tolist(), want)
        self.assertEqual(keys.tolist(), [101, 12, 13, 14, 105])
        for label, before, after in (
                ('cap test inverted', '(tape.words[:,index,8]==tape.words[:,index,7])',
                 '(tape.words[:,index,8]!=tape.words[:,index,7])'),
                ('cap column never read', '(tape.words[:,index,8]==tape.words[:,index,7]).astype(jnp.int32)', '0'),
                ('cap column always read', '(tape.words[:,index,8]==tape.words[:,index,7]).astype(jnp.int32)', '1'),
                ('new compared with the stat', 'tape.words[:,index,7])', 'tape.words[:,index,6])')):
            with self.subTest(mutant=label):
                self.assertEqual(text.count(before), 1)
                self.assertNotEqual(self.lookup(text.replace(before, after)).tolist(), want, label)


# Training-path parity (R4 amend 2): an authored table and 16-lane state through transition.step_with_public.
TP_MOVES = ['_none', 'struggle', 'splash', 'hit']
TP_SPLASH, TP_HIT = 2, 3
TP_BERRIES = ('liechiberry', 'petayaberry', 'salacberry', 'apicotberry', 'ganlonberry')
TP_ITEMS = ['_none', *TP_BERRIES]
TP_STAGE = {n: (SIM_PINCH.get(n) or SIM_PINCH_OLDER[n])[0] for n in TP_BERRIES}
# (holder side, berry, holder HP of 100, kind). Every holder starts at +6 in its berry's stat.
# - eaten: HP 25 <= 100/4 (data/mods/gen3/items.ts residual hp <= maxhp/4): eaten at the cap;
# - above: HP 26: not eaten;
# - fainted: HP 20, the foe's 'hit' KOs the holder before the residual: not eaten;
# - ineligible: HP 25, the holder's 'hit' KOs the foe's last living mon, the battle is over and no residual runs
#   (transition.py residual eligible = residual_ready & battle_continues): not eaten.
TP_LANES = (tuple((side, n, 25, 'eaten') for n in TP_BERRIES for side in (0, 1))
            + ((0, 'liechiberry', 26, 'above'), (1, 'ganlonberry', 26, 'above'),
               (0, 'salacberry', 20, 'fainted'), (1, 'apicotberry', 20, 'fainted'),
               (0, 'petayaberry', 25, 'ineligible'), (1, 'liechiberry', 25, 'ineligible')))
TP_N = len(TP_LANES)


def training_metadata():
    def row(name, power, category, flags):
        return dict(id=name, base_power=power, type=1, source_type='Normal', category=category, pp=10, accuracy=True,
                    priority=0, flags=flags)
    rows = [None, row('struggle', 50, 'Physical', {'contact': 1}), row('splash', 0, 'Status', {}),
            row('hit', 200, 'Physical', {'protect': 1, 'mirror': 1})]
    return {'vocabulary': dict(moves=TP_MOVES, abilities=['_none'], items=TP_ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TrainingPublicCapTests(unittest.TestCase):
    """R4 amend 2 training parity: the device public carry of transition.step_with_public when a stat berry is eaten at
    +6 (transition.py residual: consume_pinch, then device_public.item_changes; engine_device_public_hooks.item_changes:
    reveal_item, item_removed, observe). The simulator prints '-enditem|<mon>|<Berry>|[eat]' and '-boost|<mon>|<stat>|0'
    (SIM_CAP_LINES): the item is revealed and removed and the public stage stays +6. Checked for both observers
    (engine_device_trackers.readout: the opponent's view of the holder, and the holder's own view), the holder on each
    side, all five berries, with above-threshold, fainted and ineligible controls that reveal and remove nothing.

    Eager (jax.disable_jit), as tests/test_gpu_engine_gen3_w01.py TransitionTests.device: step_with_public's CPU compile
    is too large to run here; op by op it is the same engine code, nothing compiled."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(training_metadata())

    def build(self):
        import jax.numpy as j
        s = self.empty(TP_N, seed=5303)
        s = s._replace(hp=j.full_like(s.hp, 100), max_hp=j.full_like(s.max_hp, 100),
            stats=j.full_like(s.stats, 200).at[..., 0].set(100).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(1), base_types=s.base_types.at[..., 0].set(1),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (TP_N, 2, 6)),
            moves=j.full_like(s.moves, TP_SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(TP_N, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (side, berry, hp, kind) in enumerate(TP_LANES):
            foe = 1 - side
            arrays['item'][lane, side, 0] = TP_ITEMS.index(berry)
            arrays['hp'][lane, side, 0] = hp
            arrays['boosts'][lane, side, 0, TP_STAGE[berry]] = 6
            if kind == 'fainted':
                arrays['moves'][lane, foe, 0, 0] = TP_HIT
            if kind == 'ineligible':
                arrays['moves'][lane, side, 0, 0] = TP_HIT
                arrays['hp'][lane, foe, 0] = 20
                arrays['hp'][lane, foe, 1:] = 0
        arrays['base_types'] = arrays['types'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self):
        """As tests/test_gpu_engine_gen3_w01.py TransitionTests.chance: hit, no crit, max damage roll, effect 0."""
        import jax.numpy as j
        d = np.zeros((TP_N, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        e = np.zeros((TP_N, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((TP_N, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((TP_N, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(TP_N, j.int32), effect=j.asarray(e))

    def test_stat_berry_eaten_at_the_cap_reveals_removes_and_keeps_the_public_stage(self):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as trackers
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(), self.table)
            out = self.t.step_with_public(init.state, j.zeros((TP_N, 2), j.int32), self.table, init.trackers,
                                          chance_inputs=self.chance())
            views = [trackers.readout(out.trackers, j.full((TP_N,), observer, j.int32)) for observer in (0, 1)]
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()))
        state, before, after = out.step.state, init.trackers, out.trackers
        hp = np.asarray(state.hp)
        for lane, (side, berry, _, kind) in enumerate(TP_LANES):
            with self.subTest(lane=lane, side=side, berry=berry, kind=kind):
                foe, item, eaten = 1 - side, TP_ITEMS.index(berry), kind == 'eaten'
                stage = [6 if k == TP_STAGE[berry] else 0 for k in range(7)]
                # The scenario happened as intended.
                self.assertEqual(hp[lane, side, 0] == 0, kind == 'fainted')
                self.assertEqual(hp[lane, foe, 0] == 0, kind == 'ineligible')
                # Numerical: eaten (item 0) only on the eaten lanes; a living holder's stage stays +6.
                self.assertEqual(int(np.asarray(state.item)[lane, side, 0]), 0 if eaten else item)
                if kind != 'fainted':
                    self.assertEqual(np.asarray(state.boosts)[lane, side, 0].tolist(), stage)
                slot0 = int(np.asarray(before.active_slot)[lane, side])
                slot = int(np.asarray(after.active_slot)[lane, side])
                self.assertEqual(slot, slot0)
                # Public stage: +6 known before the step and unchanged after it.
                self.assertEqual(np.asarray(before.boosts)[lane, side, slot0].tolist(), stage)
                self.assertEqual(np.asarray(after.boosts)[lane, side, slot].tolist(), stage)
                # Item reveal and removal in the carry, only when eaten.
                self.assertEqual(int(np.asarray(after.shown_item)[lane, side, slot]), item if eaten else 0)
                self.assertEqual(bool(np.asarray(after.item_removed)[lane, side, slot]), eaten)
                # Observer = the holder's opponent: its view of the holder.
                theirs = views[foe]
                self.assertEqual(int(np.asarray(theirs.item)[lane, slot]), item if eaten else 0)
                self.assertEqual(bool(np.asarray(theirs.item_removed)[lane, slot]), eaten)
                self.assertEqual(np.asarray(theirs.boosts)[lane, slot].tolist(), stage)
                # Observer = the holder: its own active's stages and its own removed-item flag.
                mine = views[side]
                self.assertEqual(np.asarray(mine.own_boosts)[lane].tolist(), stage)
                order = np.asarray(after.own_order)[lane, side]
                position = int(np.argmax(order == int(np.asarray(after.active_physical)[lane, side])))
                self.assertEqual(bool(np.asarray(mine.own_item_removed)[lane, position]), eaten)
                # The holder's opponent held nothing: nothing of its is revealed or removed.
                self.assertEqual(np.asarray(after.shown_item)[lane, foe].tolist(), [0]*6)
                self.assertEqual(np.asarray(after.item_removed)[lane, foe].tolist(), [False]*6)


if __name__ == '__main__':
    unittest.main()
