"""Gen 3 batch M11c-mod: the random-power module gpu_engine/random_power.py (Magnitude, Present, Tri Attack).

Module only: nothing here runs the step (the wire batch W15 connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells and constants against the simulator's numbers, written here as literals with their
  source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts;
- behaviour: the exact law of each decoded draw over the whole stream bound, the band boundaries, the power
  resolution, Present's heal branch (full HP, cap, Substitute, miss, no crit, no damage) and Tri Attack's status.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('magnitude', 'present', 'triattack')
OTHER_MOVES = ('tackle', 'earthquake', 'psywave', 'thunderbolt', 'hiddenpower', 'splash')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]

# The simulator's Gen 3 view of each member (Dex.forGen(3)). Category is the Gen 3 class by type
# (data/mods/gen3/scripts.ts:5-13).
SIMULATOR = {
    # data/moves.ts:10897-10940 (accuracy 100 :10899, basePower 0 :10900, pp 30 :10904, target :10935, type :10936);
    # data/mods/gen7/moves.ts:563-566 isNonstandard only.
    'magnitude': dict(accuracy=100, basePower=0, type='Ground', category='Physical', target='allAdjacent', pp=30),
    # data/moves.ts:13924-13949 (accuracy 90 :13926, basePower 0 :13927, pp 15 :13930, target :13946); no mod entry.
    'present': dict(accuracy=90, basePower=0, type='Normal', category='Physical', target='normal', pp=15),
    # data/moves.ts:19852-19871 (accuracy 100 :19854, basePower 80 :19855, pp 10 :19858); Special there, Physical in
    # Gen 3 (Normal); no gen3-gen8 mod entry.
    'triattack': dict(accuracy=100, basePower=80, type='Normal', category='Physical', target='normal', pp=10),
}
# data/moves.ts:10907-10930 Magnitude onModifyMove.
MAGNITUDE_THRESHOLDS = (5, 15, 35, 65, 85, 95)
MAGNITUDE_POWERS = (10, 30, 50, 70, 90, 110, 150)
MAGNITUDE_LEVELS = (4, 5, 6, 7, 8, 9, 10)
# data/moves.ts:13933-13945 Present onModifyMove: rand < 2 heal [1, 4]; < 6 BP 40; < 9 BP 80; else 120.
PRESENT_THRESHOLDS = (2, 6, 9)
PRESENT_POWERS = (0, 40, 80, 120)
PRESENT_HEAL = (1, 4)
# data/moves.ts:19861-19866 Tri Attack secondary: chance 20, sample(['brn', 'par', 'frz']).
TRI_ATTACK_CHANCE = 20
TRI_ATTACK_STATUS_NAMES = ('brn', 'par', 'frz')
# docs/gen3/g01_multi_hit.md section 3.3: the random_power stream.
RANDOM_POWER_SALT = 2828427
RANDOM_POWER_BOUND = 30300
# Salts already used by ChanceInputs (gpu_engine/transition.py:457-465, :493-497) and the other g01 3.3 allocations.
OTHER_SALTS = (271828, 1618033, 1414213, 314159, 982451653, 1732050, 2236067, 2449489, 2645751, 3162277, 3316624,
               3464101, 3605551, 3741657, 3872983, 4123105, 4242640, 4358898)


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Physical', pp=10,
                          accuracy=100, priority=0, flags={'protect': 1}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none', 'wonderguard'], items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells and the module constants against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import mechanics, random_power
        cls.m, cls.rp = mechanics, random_power
        cls.t = random_power.from_metadata(metadata(MOVES))

    def test_member_rows(self):
        for field, name in (('magnitude', 'magnitude'), ('present', 'present'), ('tri_attack', 'triattack')):
            with self.subTest(field=field):
                row = np.asarray(getattr(self.t, field))
                self.assertEqual(row.tolist(), [move == name for move in MOVES])
                self.assertEqual(row.dtype, np.bool_)
                self.assertEqual(row.shape, (len(MOVES),))

    def test_magnitude_constants(self):
        self.assertEqual(self.rp.MAGNITUDE, 'magnitude')
        self.assertEqual(self.rp.MAGNITUDE_MODULUS, 100)                 # random(100), data/moves.ts:10908
        self.assertEqual(tuple(self.rp.MAGNITUDE_THRESHOLDS), MAGNITUDE_THRESHOLDS)
        self.assertEqual(tuple(self.rp.MAGNITUDE_POWERS), MAGNITUDE_POWERS)
        self.assertEqual(tuple(self.rp.MAGNITUDE_LEVELS), MAGNITUDE_LEVELS)

    def test_present_constants(self):
        self.assertEqual(self.rp.PRESENT, 'present')
        self.assertEqual(self.rp.PRESENT_MODULUS, 10)                    # random(10), data/moves.ts:13934
        self.assertEqual(tuple(self.rp.PRESENT_THRESHOLDS), PRESENT_THRESHOLDS)
        self.assertEqual(tuple(self.rp.PRESENT_POWERS), PRESENT_POWERS)
        self.assertEqual(tuple(self.rp.PRESENT_HEAL), PRESENT_HEAL)

    def test_tri_attack_constants(self):
        self.assertEqual(self.rp.TRI_ATTACK, 'triattack')
        self.assertEqual(self.rp.TRI_ATTACK_CHANCE, TRI_ATTACK_CHANCE)
        code = {'brn': self.m.BRN, 'par': self.m.PAR, 'frz': self.m.FRZ}
        self.assertEqual(tuple(self.rp.TRI_ATTACK_STATUSES), tuple(code[s] for s in TRI_ATTACK_STATUS_NAMES))

    def test_stream_allocation(self):
        """g01_multi_hit.md 3.3: salt 2828427, bound 30300 = lcm(100, 10, 101, 3); every modulus divides it."""
        self.assertEqual(self.rp.RANDOM_POWER_SALT, RANDOM_POWER_SALT)
        self.assertEqual(self.rp.RANDOM_POWER_BOUND, RANDOM_POWER_BOUND)
        self.assertEqual(np.lcm.reduce([100, 10, 101, 3]), RANDOM_POWER_BOUND)
        for modulus in (100, 10, 101, 3):
            self.assertEqual(RANDOM_POWER_BOUND % modulus, 0, modulus)
        self.assertNotIn(RANDOM_POWER_SALT, OTHER_SALTS)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import random_power
        named = random_power.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = random_power.from_metadata(metadata(renamed))
        allowed = {'magnitude': {MOVES.index('magnitude')}, 'present': {MOVES.index('present')},
                   'tri_attack': {MOVES.index('triattack')}}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            self.assertEqual(rows, allowed[field], field)
            self.assertFalse(b.any(), field)                        # unknown names carry no member cell


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof, random_power
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.all = random_power.from_metadata(metadata(cls.moves))

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)
                self.assertIsNone(f['heal'])                        # Present's heal is set only by onModifyMove
                self.assertIsNone(f['multihit'])
                self.assertFalse(f['flags'].get('contact'))

    def test_handlers(self):
        self.assertEqual(self.facts['magnitude']['fns']['move'], ['onModifyMove', 'onUseMoveMessage'])
        self.assertEqual(self.facts['present']['fns']['move'], ['onModifyMove'])
        self.assertEqual(self.facts['triattack']['fns']['move'], [])

    def test_tri_attack_secondary(self):
        """One secondary entry, chance 20, no plain status field (the status comes from its onHit sample)."""
        entries = self.facts['triattack']['secondaries']
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['chance'], TRI_ATTACK_CHANCE)
        self.assertIsNone(entries[0]['status'])
        self.assertIsNone(entries[0]['volatileStatus'])
        self.assertIsNone(entries[0]['boosts'])
        self.assertEqual(self.facts['magnitude']['secondaries'], [])
        self.assertEqual(self.facts['present']['secondaries'], [])

    def test_rows_over_the_whole_gen3_move_list(self):
        for field, name in (('magnitude', 'magnitude'), ('present', 'present'), ('tri_attack', 'triattack')):
            self.assertEqual(np.asarray(getattr(self.all, field)).tolist(), [m == name for m in self.moves], field)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import mechanics, random_power
        cls.j, cls.m, cls.rp = j, mechanics, random_power
        cls.t = random_power.from_metadata(metadata(MOVES))
        cls.every = j.arange(RANDOM_POWER_BOUND, dtype=j.int32)

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def test_magnitude_exact_law(self):
        """Over the whole bound each band has (threshold width) / 100 of the draws: 5, 10, 20, 30, 20, 10, 5 %."""
        power = np.asarray(self.rp.magnitude_power(self.every))
        level = np.asarray(self.rp.magnitude_level(self.every))
        widths = np.diff((0, *MAGNITUDE_THRESHOLDS, 100))
        for p, lv, width in zip(MAGNITUDE_POWERS, MAGNITUDE_LEVELS, widths):
            with self.subTest(power=p):
                self.assertEqual(int((power == p).sum()), int(width) * RANDOM_POWER_BOUND // 100)
                self.assertTrue(np.array_equal(power == p, level == lv))
        self.assertEqual(sorted(set(power.tolist())), sorted(MAGNITUDE_POWERS))

    def test_magnitude_boundaries(self):
        """i < 5 -> 10; < 15 -> 30; < 35 -> 50; < 65 -> 70; < 85 -> 90; < 95 -> 110; else 150 (data/moves.ts:10909-10929);
        the draw is read modulo 100."""
        draws = [0, 4, 5, 14, 15, 34, 35, 64, 65, 84, 85, 94, 95, 99, 100, 30299]
        want = [10, 10, 30, 30, 50, 50, 70, 70, 90, 90, 110, 110, 150, 150, 10, 150]
        levels = [4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 4, 10]
        self.assertEqual(np.asarray(self.rp.magnitude_power(self.arr(draws))).tolist(), want)
        self.assertEqual(np.asarray(self.rp.magnitude_level(self.arr(draws))).tolist(), levels)

    def test_present_exact_law(self):
        """Heal 2/10, BP 40 4/10, BP 80 3/10, BP 120 1/10 over the whole bound."""
        power = np.asarray(self.rp.present_power(self.every))
        heals = np.asarray(self.rp.present_heals(self.every))
        unit = RANDOM_POWER_BOUND // 10
        self.assertEqual(int(heals.sum()), 2 * unit)
        self.assertTrue(np.array_equal(heals, power == 0))
        for p, share in ((40, 4), (80, 3), (120, 1)):
            self.assertEqual(int((power == p).sum()), share * unit, p)

    def test_present_boundaries(self):
        draws = [0, 1, 2, 5, 6, 8, 9, 10, 11, 12, 30299]
        self.assertEqual(np.asarray(self.rp.present_power(self.arr(draws))).tolist(),
                         [0, 0, 40, 40, 80, 80, 120, 0, 0, 40, 120])
        self.assertEqual(np.asarray(self.rp.present_heals(self.arr(draws))).tolist(),
                         [True, True, False, False, False, False, False, True, True, False, False])

    def test_tri_attack_status_law(self):
        """sample(['brn', 'par', 'frz']) is uniform: draw % 3 indexes that list (data/moves.ts:19864)."""
        status = np.asarray(self.rp.tri_attack_status(self.every))
        for code in (self.m.BRN, self.m.PAR, self.m.FRZ):
            self.assertEqual(int((status == code).sum()), RANDOM_POWER_BOUND // 3, code)
        got = np.asarray(self.rp.tri_attack_status(self.arr([0, 1, 2, 3, 30298, 30299]))).tolist()
        self.assertEqual(got, [self.m.BRN, self.m.PAR, self.m.FRZ, self.m.BRN, self.m.PAR, self.m.FRZ])

    def test_decodes_are_exactly_uniform_and_jointly_cover_the_bound(self):
        """Each draw value maps to one (v%100, v%10, v%3) triple; each residue class has the same count."""
        v = np.arange(RANDOM_POWER_BOUND)
        for modulus in (100, 10, 3, 101):
            counts = np.bincount(v % modulus, minlength=modulus)
            self.assertTrue((counts == RANDOM_POWER_BOUND // modulus).all(), modulus)

    def test_resolve_power(self):
        moves = self.mv('magnitude', 'magnitude', 'present', 'present', 'present', 'triattack', 'tackle', 'earthquake')
        power = self.arr([0, 0, 0, 0, 0, 80, 35, 100])
        draws = self.arr([4, 99, 1, 7, 9, 0, 0, 4])
        out = self.rp.resolve_power(self.t, moves, power, draws)
        self.assertEqual(np.asarray(out.power).tolist(), [10, 150, 0, 80, 120, 80, 35, 100])
        self.assertEqual(np.asarray(out.heal).tolist(), [False, False, True, False, False, False, False, False])
        self.assertEqual(np.asarray(out.magnitude_level).tolist(), [4, 10, 0, 0, 0, 0, 0, 0])
        self.assertEqual(out.power.dtype, self.j.int32)

    def test_heal_branch_has_no_damage_and_no_crit(self):
        """getDamage returns undefined at sim/battle-actions.ts:1678, before the crit roll (:1682-1701)."""
        heal = self.arr([True, False, True, False], bool)
        self.assertEqual(np.asarray(self.rp.damage(heal, self.arr([1, 57, 30, 0]))).tolist(), [0, 57, 0, 0])
        self.assertEqual(np.asarray(self.rp.critical(heal, self.arr([True, True, False, False], bool))).tolist(),
                         [False, True, False, False])

    def test_heal_branch_power_gives_zero_ordinary_damage(self):
        """The resolved power 0 already makes gen3_damage return 0 (gpu_engine/mechanics.py:90)."""
        m = self.m
        out = m.gen3_damage(level=self.arr([50, 50]), power=self.arr([0, 40]), attack=self.arr([100, 100]),
                            defense=self.arr([100, 100]), physical=self.arr([True, True], bool))
        got = np.asarray(out).tolist()
        self.assertEqual(got[0], 0)
        self.assertGreater(got[1], 0)

    def test_present_heal_quarter_floored_and_capped(self):
        """battle.heal(floor(baseMaxhp / 4)) capped at maxhp - hp (sim/battle-actions.ts:1268-1269,
        sim/pokemon.ts:1663-1675)."""
        n = 5
        out = self.rp.present_heal(self.arr([True] * n, bool), self.arr([1, 100, 290, 299, 50]),
                                   self.arr([300, 300, 300, 300, 203]), landed=self.arr([True] * n, bool),
                                   substitute=self.arr([False] * n, bool))
        self.assertEqual(np.asarray(out.amount).tolist(), [75, 75, 10, 1, 50])   # 203 // 4 = 50
        self.assertFalse(np.asarray(out.failed).any())

    def test_present_heal_fails_at_full_hp(self):
        """target.hp >= target.maxhp: -fail|TARGET|heal, nothing healed (sim/battle-actions.ts:1261-1266); a
        1-HP-max target (Shedinja) is always full."""
        out = self.rp.present_heal(self.arr([True, True], bool), self.arr([300, 1]), self.arr([300, 1]),
                                   landed=self.arr([True, True], bool), substitute=self.arr([False, False], bool))
        self.assertEqual(np.asarray(out.amount).tolist(), [0, 0])
        self.assertEqual(np.asarray(out.failed).tolist(), [True, True])

    def test_present_heal_blocked_by_substitute_in_gen3(self):
        """The Gen 3 substitute condition (data/mods/gen4/moves.ts:1309-1318) ignores move.infiltrates: getDamage
        returns undefined for basePower 0, so -fail and no heal (not the Gen 5+ bypass of data/moves.ts:18349)."""
        out = self.rp.present_heal(self.arr([True, True], bool), self.arr([100, 300]), self.arr([300, 300]),
                                   landed=self.arr([True, True], bool), substitute=self.arr([True, True], bool))
        self.assertEqual(np.asarray(out.amount).tolist(), [0, 0])
        self.assertEqual(np.asarray(out.failed).tolist(), [False, False])

    def test_present_heal_needs_the_heal_branch_and_a_landed_hit(self):
        """A miss, Protect, a Ghost target's natural immunity or Wonder Guard (`landed` False) heals nothing; a
        damaging branch never heals."""
        out = self.rp.present_heal(self.arr([True, False, True], bool), self.arr([100, 100, 0]),
                                   self.arr([300, 300, 300]), landed=self.arr([False, True, True], bool),
                                   substitute=self.arr([False, False, False], bool))
        self.assertEqual(np.asarray(out.amount).tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(out.failed).tolist(), [False, False, False])

    def test_secondary_chance_and_status(self):
        moves = self.mv('triattack', 'triattack', 'triattack', 'thunderbolt', 'tackle')
        static_chance = self.arr([0, 0, 0, 10, 0])
        static_status = self.arr([self.m.NONE, self.m.NONE, self.m.NONE, self.m.PAR, self.m.NONE])
        draws = self.arr([3, 4, 5, 2, 1])
        self.assertEqual(np.asarray(self.rp.secondary_chance(self.t, moves, static_chance)).tolist(),
                         [20, 20, 20, 10, 0])
        self.assertEqual(np.asarray(self.rp.secondary_status(self.t, moves, draws, static_status)).tolist(),
                         [self.m.BRN, self.m.PAR, self.m.FRZ, self.m.PAR, self.m.NONE])

    def test_sampler_shape_bounds_and_own_salt(self):
        import jax
        keys = jax.vmap(lambda key: jax.random.split(key, 2))(
            jax.vmap(jax.random.fold_in, in_axes=(None, 0))(jax.random.PRNGKey(7), self.j.arange(64, dtype=self.j.uint32)))[:, 1]
        got = np.asarray(self.rp.random_power_chance(keys))
        self.assertEqual(got.shape, (64, 2))
        self.assertTrue(((got >= 0) & (got < RANDOM_POWER_BOUND)).all())
        want = np.asarray(jax.vmap(lambda key: jax.random.randint(
            jax.random.fold_in(key, RANDOM_POWER_SALT), (2,), 0, RANDOM_POWER_BOUND))(keys))
        self.assertTrue(np.array_equal(got, want))
        self.assertTrue(np.array_equal(got, np.asarray(self.rp.random_power_chance(keys))))   # deterministic

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda mv, p, d: self.rp.resolve_power(self.t, mv, p, d))
        out = fn(self.mv('magnitude', 'present'), self.arr([0, 0]), self.arr([50, 3]))
        self.assertEqual(np.asarray(out.power).tolist(), [70, 40])
        self.assertEqual(out.power.shape, (2,))


if __name__ == '__main__':
    unittest.main()
