"""Gen 3 batch M11a-mod: the formula-move module gpu_engine/formula_moves.py (Eruption, Water Spout, Endeavor,
Super Fang, Psywave, False Swipe).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells against the simulator, written here as literals with their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts;
- behaviour: each formula against the simulator callback, worked by hand from the cited lines.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('eruption', 'waterspout', 'endeavor', 'superfang', 'psywave', 'falseswipe')
OTHER_MOVES = ('tackle', 'seismictoss', 'nightshade', 'sonicboom', 'flail', 'reversal', 'horndrill', 'surf')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones). Gen 3's
# category comes from the type (data/mods/gen3/scripts.ts:5-14: Fire, Water, Psychic ... are Special).
SIMULATOR = {
    # data/moves.ts:4894-4911 (accuracy 100 :4896, basePower 150 :4897, basePowerCallback :4898-4902, pp 5 :4905,
    # target allAdjacentFoes :4908, type Fire :4909); no gen3-gen8 mod entry.
    'eruption': dict(accuracy=100, basePower=150, type='Fire', category='Special', pp=5, priority=0,
                     target='allAdjacentFoes', fns=['basePowerCallback']),
    # data/moves.ts:20668-20685 (accuracy 100 :20670, basePower 150 :20671, basePowerCallback :20672-20676, pp 5
    # :20679, target allAdjacentFoes :20682, type Water :20683); no gen3-gen8 mod entry.
    'waterspout': dict(accuracy=100, basePower=150, type='Water', category='Special', pp=5, priority=0,
                       target='allAdjacentFoes', fns=['basePowerCallback']),
    # data/moves.ts:4790-4810 (accuracy 100 :4792, basePower 0 :4793, damageCallback :4794-4796, pp 5 :4799,
    # onTryImmunity :4802-4804, type Normal :4806) + data/mods/gen4/moves.ts:421-429 (inherit, onTry :423-428).
    'endeavor': dict(accuracy=100, basePower=0, type='Normal', category='Physical', pp=5, priority=0,
                     target='normal', fns=['damageCallback', 'onTry', 'onTryImmunity']),
    # data/moves.ts:18468-18483 (accuracy 90 :18470, basePower 0 :18471, damageCallback :18472-18474, pp 10 :18477,
    # type Normal :18481); no gen3-gen8 mod entry.
    'superfang': dict(accuracy=90, basePower=0, type='Normal', category='Physical', pp=10, priority=0,
                      target='normal', fns=['damageCallback']),
    # data/moves.ts:14297-14313 (basePower 0 :14300, damageCallback :14301-14303, pp 15 :14307, type Psychic :14311)
    # + data/mods/gen5/moves.ts:651-654 (accuracy 80 :653) + data/mods/gen7/moves.ts:727-730 (isNonstandard null).
    'psywave': dict(accuracy=80, basePower=0, type='Psychic', category='Special', pp=15, priority=0,
                    target='normal', fns=['damageCallback']),
    # data/moves.ts:5145-5161 (accuracy 100 :5147, basePower 40 :5148, pp 40 :5151, onDamagePriority -20 :5154,
    # onDamage :5155-5157, type Normal :5159); no gen3-gen8 mod entry.
    'falseswipe': dict(accuracy=100, basePower=40, type='Normal', category='Physical', pp=40, priority=0,
                       target='normal', fns=['onDamage']),
}
# Table field each member sets (gpu_engine/formula_moves.FormulaMoveTable).
FIELD_OF = {'eruption': 'hp_scaled', 'waterspout': 'hp_scaled', 'endeavor': 'endeavor', 'superfang': 'half_hp',
            'psywave': 'psywave', 'falseswipe': 'false_swipe'}
# data/moves.ts:14302 random(50, 151); sim/prng.ts:101 from inclusive, to exclusive.
PSYWAVE_LOW, PSYWAVE_HIGH = 50, 150
# docs/gen3/g01_multi_hit.md 3.3: random_power bound.
RANDOM_POWER_BOUND = 30300


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Physical', pp=5,
                          accuracy=100, priority=0, flags={'protect': 1}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none', 'sturdy'], items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cell against the literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import formula_moves
        cls.fm = formula_moves
        cls.t = formula_moves.from_metadata(metadata(MOVES))

    def test_rows(self):
        for field in self.t._fields:
            row = np.asarray(getattr(self.t, field))
            self.assertEqual(row.dtype, np.bool_, field)
            self.assertEqual(row.shape, (len(MOVES),), field)
            for move in MOVES:
                with self.subTest(field=field, move=move):
                    self.assertEqual(bool(row[MOVES.index(move)]), FIELD_OF.get(move) == field)

    def test_each_member_sets_exactly_one_field(self):
        for move in BATCH_MOVES:
            set_fields = [f for f in self.t._fields if bool(np.asarray(getattr(self.t, f))[MOVES.index(move)])]
            self.assertEqual(set_fields, [FIELD_OF[move]], move)

    def test_module_constants_equal_the_simulator(self):
        fm = self.fm
        self.assertEqual(set(fm.HP_SCALED_MOVES), {'eruption', 'waterspout'})
        self.assertEqual((fm.ENDEAVOR, fm.SUPER_FANG, fm.PSYWAVE, fm.FALSE_SWIPE),
                         ('endeavor', 'superfang', 'psywave', 'falseswipe'))
        self.assertEqual(fm.PSYWAVE_MIN, PSYWAVE_LOW)
        self.assertEqual(fm.PSYWAVE_MIN + fm.PSYWAVE_SPAN - 1, PSYWAVE_HIGH)
        self.assertEqual(fm.RANDOM_POWER_BOUND, RANDOM_POWER_BOUND)
        self.assertEqual(RANDOM_POWER_BOUND % fm.PSYWAVE_SPAN, 0)   # unbiased v % 101
        self.assertEqual(fm.PSYWAVE_DENOMINATOR, 100)               # data/moves.ts:14302 `/ 100`

    def test_shares_the_random_power_stream(self):
        """One `random_power` stream (module review verdict, M11a item 3): the module imports M11c's coordinate
        instead of defining a second bound, salt or sampler. Salt 2828427 and bound 30300: docs/gen3/g01_multi_hit.md
        3.3."""
        from gpu_engine import random_power
        self.assertIs(self.fm.random_power_chance, random_power.random_power_chance)
        self.assertEqual((self.fm.RANDOM_POWER_SALT, self.fm.RANDOM_POWER_BOUND), (2828427, 30300))
        self.assertEqual((random_power.RANDOM_POWER_SALT, random_power.RANDOM_POWER_BOUND), (2828427, 30300))

    def test_fixed_damage_rows(self):
        import jax.numpy as j
        got = np.asarray(self.fm.fixed_damage(self.t, j.asarray(range(len(MOVES)), j.int32)))
        self.assertEqual(got.tolist(), [m in ('endeavor', 'superfang', 'psywave') for m in MOVES])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import formula_moves
        named = formula_moves.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = formula_moves.from_metadata(metadata(renamed))
        allowed = {field: {MOVES.index(m) for m in BATCH_MOVES if FIELD_OF[m] == field} for field in named._fields}
        self.assertEqual(set(named._fields), set(FIELD_OF.values()))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            self.assertEqual(rows, allowed[field], field)
            self.assertFalse(b.any(), field)                        # unknown names carry no formula cell


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    if key == 'fns':
                        self.assertEqual(sorted(f['fns']['move']), value)
                    else:
                        self.assertEqual(f[key], value, key)
                # None of the members uses a plain field the engine reads elsewhere instead of the callback.
                self.assertIsNone(f['damage'])
                self.assertFalse(f['ohko'])
                self.assertIsNone(f['multihit'])
                self.assertEqual(f['secondaries'], [])

    def test_table_over_the_gen3_move_list(self):
        from gpu_engine import formula_moves
        moves = ['_none'] + sorted(self.facts)
        t = formula_moves.from_metadata(metadata(moves))
        for field in t._fields:
            got = {moves[i] for i in np.flatnonzero(np.asarray(getattr(t, field)))}
            self.assertEqual(got, {m for m, f in FIELD_OF.items() if f == field}, field)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case, against the simulator callbacks worked by hand."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import formula_moves, held_extra
        cls.j, cls.fm, cls.he = j, formula_moves, held_extra
        cls.t = formula_moves.from_metadata(metadata(MOVES))
        cls.items = ['_none', 'leftovers', 'focusband']
        cls.held = held_extra.from_metadata({'vocabulary': {'items': cls.items, 'moves': MOVES}})

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    # Eruption / Water Spout: data/moves.ts:4899 / :20673, then clampIntRange(bp, 1) (sim/battle-actions.ts:1679).
    def test_hp_scaled_power_floors_with_minimum_one(self):
        hp = [300, 200, 299, 151, 101, 2, 1, 1]
        max_hp = [300, 300, 300, 302, 303, 300, 300, 150]
        # 150*hp/maxhp = 150, 100, 149.5, 75, 50, 1, 0.5, 1
        got = np.asarray(self.fm.hp_scaled_power(self.arr([150] * 8), self.arr(hp), self.arr(max_hp)))
        self.assertEqual(got.tolist(), [150, 100, 149, 75, 50, 1, 1, 1])
        self.assertEqual(got.dtype, np.int32)

    def test_power_replaces_only_hp_scaled_rows(self):
        moves = self.mv('eruption', 'waterspout', 'surf', 'flail', 'falseswipe', 'eruption')
        base = self.arr([150, 150, 95, 0, 40, 150])
        got = np.asarray(self.fm.power(self.t, moves, base, self.arr([150, 75, 75, 75, 1, 300]),
                                       self.arr([300, 300, 300, 300, 300, 300])))
        self.assertEqual(got.tolist(), [75, 37, 95, 0, 40, 150])       # 150*75/300 = 37.5 -> 37

    # Endeavor: data/mods/gen4/moves.ts:423-428 onTry; data/moves.ts:4795 damageCallback.
    def test_endeavor_fails_when_user_hp_is_not_lower(self):
        moves = self.mv('endeavor', 'endeavor', 'endeavor', 'endeavor', 'tackle', 'superfang')
        got = np.asarray(self.fm.endeavor_fails(self.t, moves, self.arr([100, 99, 150, 1, 300, 300]),
                                                self.arr([100, 100, 100, 1, 1, 1])))
        self.assertEqual(got.tolist(), [True, False, True, True, False, False])

    def test_endeavor_try_fails_before_accuracy(self):
        """gen3 tryMoveHit runs Try at data/mods/gen3/scripts.ts:302 and returns at :303, before Invulnerability
        (:322), immunity (:333), the accuracy roll (:386) and TryHit/Protect (:391). Lane 0: equal HP fails
        (gen4/moves.ts:424 `>=`). Lane 1: lower user HP proceeds. Lane 2: a higher-HP user against a 1-HP target fails
        (as it would against a Ghost or a Flying user: Try precedes both checks). Lane 3: an Endeavor that does not act
        neither fails nor proceeds. Lane 4: another move passes through as `acts`."""
        moves = self.mv('endeavor', 'endeavor', 'endeavor', 'endeavor', 'tackle')
        out = self.fm.endeavor_try(self.t, moves, self.arr([100, 99, 150, 100, 300]), self.arr([100, 100, 1, 100, 1]),
                                   acts=self.arr([True, True, True, False, True], bool))
        self.assertEqual(np.asarray(out.failed).tolist(), [True, False, True, False, False])
        self.assertEqual(np.asarray(out.proceeds).tolist(), [False, True, False, False, True])
        # A failed lane takes no accuracy draw: the draw mask the caller uses is `proceeds`, which is False there.
        self.assertFalse(bool(np.any(np.asarray(out.failed) & np.asarray(out.proceeds))))

    def test_endeavor_damage_is_hp_difference(self):
        got = self.fm.damage(self.t, self.mv('endeavor', 'endeavor', 'endeavor'), self.arr([0, 0, 0]),
                             user_hp=self.arr([30, 1, 99]), target_hp=self.arr([250, 2, 100]),
                             level=self.arr([50, 50, 50]), psywave_draw=self.arr([0, 0, 0]),
                             immune=self.arr([False, False, False], bool))
        self.assertEqual(np.asarray(got).tolist(), [220, 1, 1])

    # Super Fang: data/moves.ts:18473 clampIntRange(target.hp / 2, 1).
    def test_super_fang_halves_current_hp_with_minimum_one(self):
        hp = [1, 2, 3, 300, 301, 714]
        got = self.fm.damage(self.t, self.mv(*['superfang'] * 6), self.arr([0] * 6), user_hp=self.arr([100] * 6),
                             target_hp=self.arr(hp), level=self.arr([50] * 6), psywave_draw=self.arr([0] * 6),
                             immune=self.arr([False] * 6, bool))
        self.assertEqual(np.asarray(got).tolist(), [1, 1, 1, 150, 150, 357])

    # Psywave: data/moves.ts:14302; floor and minimum 1 at sim/battle.ts:2147 and sim/pokemon.ts:1620-1621.
    def test_psywave_percent_covers_50_to_150(self):
        got = np.asarray(self.fm.psywave_percent(self.arr([0, 100, 101, 30299, 50])))
        self.assertEqual(got.tolist(), [50, 150, 50, 150, 100])         # 30299 % 101 = 100

    def test_psywave_draw_distribution_is_uniform(self):
        """Every value 50..150 from exactly 300 of the 30300 draws (random(50, 151) is uniform, sim/prng.ts:101)."""
        got = np.asarray(self.fm.psywave_percent(self.j.arange(RANDOM_POWER_BOUND, dtype=self.j.int32)))
        values, counts = np.unique(got, return_counts=True)
        self.assertEqual(values.tolist(), list(range(PSYWAVE_LOW, PSYWAVE_HIGH + 1)))
        self.assertEqual(set(counts.tolist()), {RANDOM_POWER_BOUND // 101})

    def test_psywave_damage(self):
        level = [100, 100, 50, 50, 1, 1, 2, 73]
        draw = [0, 100, 1, 0, 0, 100, 100, 37]
        # r = 50, 150, 51, 50, 50, 150, 150, 87; r*level/100 = 50, 150, 25.5, 25, 0.5, 1.5, 3, 63.51
        got = self.fm.damage(self.t, self.mv(*['psywave'] * 8), self.arr([0] * 8), user_hp=self.arr([1] * 8),
                             target_hp=self.arr([500] * 8), level=self.arr(level), psywave_draw=self.arr(draw),
                             immune=self.arr([False] * 8, bool))
        self.assertEqual(np.asarray(got).tolist(), [50, 150, 25, 25, 1, 1, 3, 63])
        self.assertEqual(np.asarray(self.fm.psywave_damage(self.arr(level), self.arr(draw))).tolist(),
                         [50, 150, 25, 25, 1, 1, 3, 63])

    def test_psywave_exact_numerator_and_denominator(self):
        """data/moves.ts:14302 `(random(50, 151) * level) / 100`: the exact value is r * L / 100. Draw 1 -> r 51, level
        50: 2550/100 = 25.5, floored 25 on the Pokemon. Draw 37 -> r 87, level 73: 6351/100, floored 63. Draw 0, level
        1: 50/100 = 0.5, at least 1 on the Pokemon (sim/pokemon.ts:1620). Draw 100, level 100: 15000/100 = 150."""
        got = self.fm.psywave_exact(self.arr([50, 73, 1, 100]), self.arr([1, 37, 0, 100]))
        self.assertEqual(np.asarray(got.numerator).tolist(), [2550, 6351, 50, 15000])
        self.assertEqual(got.denominator, 100)
        self.assertEqual(np.asarray(got.hp_damage).tolist(), [25, 63, 1, 150])

    def test_psywave_two_hits_break_a_51_hp_substitute_at_level_50(self):
        """The reviewer's example (module review verdict, M11a item 1): level 50, two 51% rolls into a 51-HP
        Substitute. gen4/moves.ts:1319-1324 subtracts the unfloored 25.5 each time: 51 - 25.5 = 25.5 (kept, 25.5 is not
        > 25.5 so no cap), then 25.5 - 25.5 = 0 <= 0: broken. In units of 1/100: 5100 -> 2550 -> 0. The floored integer
        model would leave 51 - 25 - 25 = 1 HP."""
        fm = self.fm
        hit = fm.psywave_exact(self.arr([50]), self.arr([1]))
        units = fm.substitute_units(self.arr([51]))
        self.assertEqual(np.asarray(units).tolist(), [5100])
        first = fm.substitute_hit_exact(units, hit.numerator)
        self.assertEqual(np.asarray(first.units).tolist(), [2550])
        self.assertEqual(np.asarray(first.dealt_units).tolist(), [2550])
        self.assertEqual(np.asarray(first.broken).tolist(), [False])
        second = fm.substitute_hit_exact(first.units, hit.numerator)
        self.assertEqual(np.asarray(second.units).tolist(), [0])
        self.assertEqual(np.asarray(second.dealt_units).tolist(), [2550])
        self.assertEqual(np.asarray(second.broken).tolist(), [True])
        self.assertEqual(51 - 25 - 25, 1)                              # the floored model's wrong remainder
        self.assertEqual(np.asarray(hit.hp_damage).tolist(), [25])

    def test_substitute_hit_exact_caps_at_the_remaining_hp(self):
        """`if (damage > sub.hp) damage = sub.hp` (gen4/moves.ts:1319-1320): 25.5 left, an integer 30 (3000 units) takes
        exactly 2550 and breaks it; an integer 25 leaves 0.5 (50 units), which survives (0.5 > 0)."""
        out = self.fm.substitute_hit_exact(self.arr([2550, 2550]), self.arr([3000, 2500]))
        self.assertEqual(np.asarray(out.units).tolist(), [0, 50])
        self.assertEqual(np.asarray(out.dealt_units).tolist(), [2550, 2500])
        self.assertEqual(np.asarray(out.broken).tolist(), [True, False])

    def test_immunity_zeroes_callback_damage_and_other_rows_pass_through(self):
        """Type immunity / Wonder Guard (sim/battle-actions.ts:1660-1662) gives 0; Endeavor on a Ghost, Psywave on a
        Dark type. Rows outside the batch keep the step's damage, immune or not."""
        moves = self.mv('endeavor', 'superfang', 'psywave', 'tackle', 'seismictoss', 'eruption', 'falseswipe')
        got = self.fm.damage(self.t, moves, self.arr([0, 0, 0, 42, 50, 77, 13]), user_hp=self.arr([1] * 7),
                             target_hp=self.arr([200] * 7), level=self.arr([100] * 7), psywave_draw=self.arr([0] * 7),
                             immune=self.arr([True, True, True, False, True, False, False], bool))
        self.assertEqual(np.asarray(got).tolist(), [0, 0, 0, 42, 50, 77, 13])
        self.assertEqual(np.asarray(got).dtype, np.int32)

    def test_callback_moves_never_crit(self):
        """getDamage returns the damageCallback at sim/battle-actions.ts:1665, before the crit roll (:1682-1701)."""
        moves = self.mv('endeavor', 'superfang', 'psywave', 'eruption', 'waterspout', 'falseswipe', 'tackle')
        got = self.fm.critical(self.t, moves, self.arr([True] * 7, bool))
        self.assertEqual(np.asarray(got).tolist(), [False, False, False, True, True, True, True])

    # False Swipe: data/moves.ts:5155-5157; no Damage event on a Substitute (data/mods/gen4/moves.ts:1309-1340).
    def test_false_swipe_leaves_one_hp(self):
        moves = self.mv('falseswipe', 'falseswipe', 'falseswipe', 'falseswipe', 'falseswipe', 'tackle')
        hp = self.arr([100, 1, 100, 100, 100, 100])
        capacity = self.arr([100, 1, 99, 25, 100, 100])                # lane 3: Endure; lane 4: a 25-HP Substitute
        hits_sub = self.arr([False, False, False, True, False, False], bool)
        got = np.asarray(self.fm.false_swipe_capacity(self.t, moves, capacity, hp, hits_sub))
        self.assertEqual(got.tolist(), [99, 0, 99, 25, 99, 100])
        # The step's dealt = min(capacity, damage): a 200 hit leaves 1 HP, a smaller hit is unchanged, a 1-HP target
        # takes 0, and the Substitute takes its full 25.
        dealt = np.minimum(got, np.asarray([200, 5, 200, 200, 30, 200]))
        self.assertEqual(dealt.tolist(), [99, 0, 99, 25, 30, 100])

    def test_false_swipe_caps_before_focus_band_decides(self):
        """Damage-event order by descending priority (sim/battle.ts:421): Endure -10, False Swipe -20
        (data/moves.ts:5154-5156), Focus Band -40 (data/items.ts:2271-2277). Every lane: 100 HP target (lane 1: 1 HP)
        holding Focus Band with roll 0 (randomChance(1, 10) passes).
        0: False Swipe 200 -> 99 before Focus Band, which then sees 99 < 100 and does NOT activate.
        1: False Swipe 5 into 1 HP -> 0; runEvent stops at the falsy 0 (sim/battle.ts:931-937): Focus Band not reached.
        2: False Swipe 30 -> unchanged 30; Focus Band reached, 30 < 100, no activation.
        3: False Swipe into a Substitute: no Damage event (gen4/moves.ts:1309-1340), unchanged, Focus Band not reached.
        4: Tackle 200 -> unchanged; Focus Band reached and activates (200 >= 100).
        5: False Swipe 200 under Endure -> Endure's 99 first; False Swipe does not cap; Focus Band sees 99, no.
        6: False Swipe exactly 100 -> 99 (`damage >= target.hp`)."""
        he = self.he
        moves = self.mv('falseswipe', 'falseswipe', 'falseswipe', 'falseswipe', 'tackle', 'falseswipe', 'falseswipe')
        damage = self.arr([200, 5, 30, 200, 200, 200, 100])
        hp = self.arr([100, 1, 100, 100, 100, 100, 100])
        hits_sub = self.arr([False, False, False, True, False, False, False], bool)
        enduring = self.arr([False, False, False, False, False, True, False], bool)
        out = self.fm.false_swipe_damage(self.t, moves, damage, hp, hits_sub, enduring=enduring)
        self.assertEqual(np.asarray(out.damage).tolist(), [99, 0, 30, 200, 200, 99, 99])
        self.assertEqual(np.asarray(out.capped).tolist(), [True, True, False, False, False, False, True])
        self.assertEqual(np.asarray(out.focus_band_reached).tolist(), [True, False, True, False, True, True, True])
        band = he.focus_band_activates(self.held, self.j.asarray([self.items.index('focusband')] * 7, self.j.int32), hp,
                                       out.damage, self.arr([0] * 7), enduring=enduring, substitute_hit=hits_sub,
                                       eligible=out.focus_band_reached)
        self.assertEqual(np.asarray(band).tolist(), [False, False, False, False, True, False, False])

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda mv, od, uh, th, lv, dr, im: self.fm.damage(
            self.t, mv, od, user_hp=uh, target_hp=th, level=lv, psywave_draw=dr, immune=im))
        out = fn(self.mv('psywave', 'superfang', 'tackle'), self.arr([0, 0, 9]), self.arr([10, 10, 10]),
                 self.arr([90, 90, 90]), self.arr([60, 60, 60]), self.arr([10, 10, 10]),
                 self.arr([False, False, False], bool))
        self.assertEqual(np.asarray(out).tolist(), [36, 45, 9])         # 60*60/100 = 36; 90/2 = 45
        self.assertEqual(out.shape, (3,))


if __name__ == '__main__':
    unittest.main()
