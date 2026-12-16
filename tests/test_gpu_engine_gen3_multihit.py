"""Gen 3 batch M01-mod: the multi-hit module gpu_engine/multihit.py (Arm Thrust, Barrage, Bone Rush, Bullet Seed,
Comet Punch, Double Slap, Fury Attack, Fury Swipes, Icicle Spear, Pin Missile, Rock Blast, Spike Cannon, Twineedle,
Triple Kick).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells against the simulator's numbers, written here as literals with their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, and the
  multihit rows over the whole Gen 3 move list;
- behaviour: the 2-5 distribution, fixed counts, Triple Kick's per-hit power and accuracy, the per-hit roll columns,
  Twineedle's per-hit secondary roll, the loop's stop rule, and the appended chance stream.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('armthrust', 'barrage', 'bonerush', 'bulletseed', 'cometpunch', 'doubleslap', 'furyattack',
               'furyswipes', 'iciclespear', 'pinmissile', 'rockblast', 'spikecannon', 'twineedle', 'triplekick')
# Bonemerang and Double Kick are damage_moves.hits rows (not this module's); Tackle is contact, Thunderbolt is not.
OTHER_MOVES = ('tackle', 'thunderbolt', 'bonemerang', 'doublekick', 'splash')
OTHER_CONTACT = {'tackle', 'doublekick'}
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]

# The simulator's Gen 3 view of each member (Dex.forGen(3): the nearest mod entry over data/moves.ts). No member has a
# data/mods/gen3 move entry. `contact` is flags.contact; `multihit` the field as load_facts reports it.
SIMULATOR = {
    # data/moves.ts:542-555 (accuracy 100 :544, basePower 15 :545, pp 20 :548, contact :550, multihit [2,5] :551).
    'armthrust': dict(multihit=[2, 5], basePower=15, accuracy=100, type='Fighting', pp=20, contact=True),
    # data/moves.ts:1059-1073 (accuracy 85 :1061, basePower 15 :1062, no contact :1068, multihit :1069);
    # data/mods/gen7/moves.ts:23-26 only isNonstandard null.
    'barrage': dict(multihit=[2, 5], basePower=15, accuracy=85, type='Normal', pp=20, contact=False),
    # data/moves.ts:1677-1692 (basePower 25 :1680, multihit :1686); data/mods/gen4/moves.ts:156-159 accuracy 80.
    'bonerush': dict(multihit=[2, 5], basePower=25, accuracy=80, type='Ground', pp=10, contact=False),
    # data/moves.ts:2007-2022 (accuracy 100 :2009, pp 30 :2013, multihit :2016); data/mods/gen4/moves.ts:164-167 bp 10.
    'bulletseed': dict(multihit=[2, 5], basePower=10, accuracy=100, type='Grass', pp=30, contact=False),
    # data/moves.ts:2668-2683 (accuracy 85 :2670, basePower 18 :2671, contact :2677, multihit :2678); gen7 :101-104.
    'cometpunch': dict(multihit=[2, 5], basePower=18, accuracy=85, type='Normal', pp=15, contact=True),
    # data/moves.ts:3976-3990 (accuracy 85 :3978, basePower 15 :3979, contact :3985, multihit :3986); gen7 :166-169.
    'doubleslap': dict(multihit=[2, 5], basePower=15, accuracy=85, type='Normal', pp=10, contact=True),
    # data/moves.ts:6297-6310 (accuracy 85 :6299, basePower 15 :6300, contact :6305, multihit :6306).
    'furyattack': dict(multihit=[2, 5], basePower=15, accuracy=85, type='Normal', pp=20, contact=True),
    # data/moves.ts:6344-6358 (accuracy 80 :6346, basePower 18 :6347, contact :6352, multihit :6353).
    'furyswipes': dict(multihit=[2, 5], basePower=18, accuracy=80, type='Normal', pp=15, contact=True),
    # data/moves.ts:9459-9474 (accuracy 100 :9461, pp 30 :9465, multihit :9468); data/mods/gen4/moves.ts:683-686 bp 10.
    'iciclespear': dict(multihit=[2, 5], basePower=10, accuracy=100, type='Ice', pp=30, contact=False),
    # data/moves.ts:13377-13392 (pp 20 :13383, multihit :13386); data/mods/gen5/moves.ts:613-617 accuracy 85, bp 14.
    'pinmissile': dict(multihit=[2, 5], basePower=14, accuracy=85, type='Bug', pp=20, contact=False),
    # data/moves.ts:15193-15208 (basePower 25 :15196, multihit :15202); data/mods/gen4/moves.ts:1170-1173 accuracy 80;
    # data/mods/gen6/moves.ts:101-104 flags without bullet (no contact either way).
    'rockblast': dict(multihit=[2, 5], basePower=25, accuracy=80, type='Rock', pp=10, contact=False),
    # data/moves.ts:17491-17506 (accuracy 100 :17493, basePower 20 :17494, multihit :17501); gen7 :909-912.
    'spikecannon': dict(multihit=[2, 5], basePower=20, accuracy=100, type='Normal', pp=15, contact=False),
    # data/moves.ts:20142-20161 (basePower 25 :20145, multihit 2 :20152, secondary chance 20 psn :20153-20156);
    # gen7 :1056-1059.
    'twineedle': dict(multihit=2, basePower=25, accuracy=100, type='Bug', pp=20, contact=False),
    # data/moves.ts:20044-20063 (accuracy 90 :20046, basePower 10 :20047, basePowerCallback 10*move.hit :20048-20050,
    # contact :20055, multihit 3 :20056, multiaccuracy :20057).
    'triplekick': dict(multihit=3, basePower=10, accuracy=90, type='Fighting', pp=10, contact=True),
}
# data/mods/gen3/scripts.ts:420 `sample([2, 2, 2, 3, 3, 3, 4, 5])`.
HIT_SAMPLE = (2, 2, 2, 3, 3, 3, 4, 5)
# data/moves.ts:20049 `return 10 * move.hit;`.
TRIPLE_KICK_STEP = 10
# data/moves.ts:20153-20156 `secondary: {chance: 20, status: 'psn'}`.
TWINEEDLE_CHANCE, TWINEEDLE_STATUS = 20, 'psn'
# docs/gen3/g01_multi_hit.md section 3.3 (the binding chance registry).
MULTIHIT_SALT = 2645751
MULTIHIT_BOUNDS = (8, 16, 16, 16, 16, 16, 16, 16, 16, 100, 100, 100)
# Salts already in use (transition.py sample_chance_inputs / EFFECT_SALT / INFATUATION_SALT / SHED_SKIN_SALT) and the
# other g01 allocations.
OTHER_SALTS = (271828, 1618033, 1414213, 314159, 982451653, 1732050, 2236067, 2449489, 2828427, 3162277, 3316624,
               3464101, 3605551, 3741657, 3872983, 4123105, 4242640)


def gen3_category(move_type):
    """data/mods/gen3/scripts.ts:5-13 (init): a damaging move is Special iff its type is one of these eight, so
    Bullet Seed (Grass) and Icicle Spear (Ice) are Special in Gen 3 and every other member is Physical."""
    special = ('Fire', 'Water', 'Grass', 'Ice', 'Electric', 'Dark', 'Psychic', 'Dragon')
    return 'Special' if move_type in special else 'Physical'


def expected_hits(move):
    if move not in SIMULATOR:
        return 0
    value = SIMULATOR[move]['multihit']
    return -1 if value == [2, 5] else value


def contact_of(move):
    return SIMULATOR[move]['contact'] if move in SIMULATOR else move in OTHER_CONTACT


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=SIMULATOR.get(name, {}).get('basePower', 40), type=1,
                          source_type='Normal', category='Physical', pp=20,
                          accuracy=SIMULATOR.get(name, {}).get('accuracy', 100), priority=0,
                          flags={'protect': 1, **({'contact': 1} if contact_of(name) else {})})
                     for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none', 'roughskin'], items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import multihit
        cls.mh = multihit
        cls.t = multihit.from_metadata(metadata(MOVES))

    def test_hits_rows(self):
        row = np.asarray(self.t.hits)
        for move in MOVES:
            with self.subTest(move=move):
                self.assertEqual(int(row[MOVES.index(move)]), expected_hits(move))
        self.assertEqual(row.dtype, np.int32)
        self.assertEqual(row.shape, (len(MOVES),))

    def test_triple_kick_rows(self):
        for field in ('power_per_hit', 'multiaccuracy'):
            row = np.asarray(getattr(self.t, field))
            self.assertEqual(row.tolist(), [m == 'triplekick' for m in MOVES], field)
            self.assertEqual(row.dtype, np.bool_)

    def test_twineedle_row(self):
        row = np.asarray(self.t.per_hit_secondary)
        self.assertEqual(row.tolist(), [m == 'twineedle' for m in MOVES])
        self.assertEqual(self.mh.SECONDARY_ROWS, {'twineedle': (TWINEEDLE_CHANCE, self.mh.m.PSN, False, False)})

    def test_contact_rows(self):
        """Members with flags.contact only; Tackle and Double Kick are contact but not this module's rows."""
        row = np.asarray(self.t.contact_per_hit)
        want = [m in SIMULATOR and SIMULATOR[m]['contact'] for m in MOVES]
        self.assertEqual(row.tolist(), want)
        self.assertEqual({m for m in BATCH_MOVES if SIMULATOR[m]['contact']},
                         {'armthrust', 'cometpunch', 'doubleslap', 'furyattack', 'furyswipes', 'triplekick'})

    def test_module_constants_equal_the_simulator(self):
        self.assertEqual(self.mh.HIT_SAMPLE, HIT_SAMPLE)
        self.assertEqual(self.mh.TRIPLE_KICK_POWER_STEP, TRIPLE_KICK_STEP)
        self.assertEqual(set(self.mh.MEMBERS), set(BATCH_MOVES))
        self.assertEqual(self.mh.RANGE_2_5, -1)
        self.assertEqual(self.mh.MAX_HITS, max(HIT_SAMPLE))
        self.assertEqual(self.mh.MULTIHIT_SALT, MULTIHIT_SALT)
        self.assertEqual(self.mh.MULTIHIT_BOUNDS, MULTIHIT_BOUNDS)
        self.assertNotIn(MULTIHIT_SALT, OTHER_SALTS)

    def test_metadata_length_mismatch_is_refused(self):
        meta = metadata(MOVES)
        meta['moves'] = meta['moves'][:-1]
        with self.assertRaises(ValueError):
            self.mh.from_metadata(meta)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import multihit
        named = multihit.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        meta = metadata(renamed)
        # Keep each slot's contact flag so only the naming differs.
        for i, m in enumerate(MOVES[1:], start=1):
            meta['moves'][i]['flags'] = metadata(MOVES)['moves'][i]['flags']
        other = multihit.from_metadata(meta)
        members = {MOVES.index(m) for m in BATCH_MOVES}
        allowed = {'hits': members, 'power_per_hit': {MOVES.index('triplekick')},
                   'multiaccuracy': {MOVES.index('triplekick')}, 'per_hit_secondary': {MOVES.index('twineedle')},
                   'contact_per_hit': {MOVES.index(m) for m in BATCH_MOVES if SIMULATOR[m]['contact']}}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            self.assertEqual(rows, allowed[field], field)
            self.assertFalse(b.any(), field)                        # unknown names carry no multi-hit cell


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals and rows against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof, multihit
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        rows = [None] + [dict(id=k, flags=cls.facts[k]['flags']) for k in cls.moves[1:]]
        cls.all = multihit.from_metadata({'vocabulary': dict(moves=cls.moves), 'moves': rows})

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key in ('multihit', 'basePower', 'accuracy', 'type', 'pp'):
                    self.assertEqual(f[key], want[key], key)
                self.assertEqual(bool(f['flags'].get('contact')), want['contact'])
                self.assertEqual(f['category'], gen3_category(want['type']))
                self.assertEqual(f['target'], 'normal')
                self.assertEqual(f['critRatio'], 1)
                self.assertIsNone(f['recoil'])

    def test_handlers(self):
        """Only Triple Kick has a move function (its basePowerCallback); Twineedle's rule is its plain secondary."""
        for move in BATCH_MOVES:
            with self.subTest(move=move):
                fns = self.facts[move]['fns']['move']
                self.assertEqual(fns, ['basePowerCallback'] if move == 'triplekick' else [])

    def test_twineedle_secondary(self):
        secs = self.facts['twineedle']['secondaries']
        self.assertEqual(len(secs), 1)
        self.assertEqual((secs[0]['chance'], secs[0]['status']), (TWINEEDLE_CHANCE, TWINEEDLE_STATUS))
        for move in BATCH_MOVES:
            if move != 'twineedle':
                self.assertEqual(self.facts[move]['secondaries'], [], move)

    def test_every_multihit_row_matches_the_simulator(self):
        """Every Gen 3 move with a [2,5] multihit is a member; every fixed-count one is a member or a damage_moves.hits
        row (Bonemerang, Double Kick); members' cells equal the simulator's field."""
        row = np.asarray(self.all.hits)
        ranged = {m for m, f in self.facts.items() if f['multihit'] == [2, 5]}
        fixed = {m for m, f in self.facts.items() if isinstance(f['multihit'], int)}
        self.assertEqual(ranged, {m for m in BATCH_MOVES if SIMULATOR[m]['multihit'] == [2, 5]})
        self.assertLessEqual(fixed, {'twineedle', 'triplekick', 'bonemerang', 'doublekick'})
        self.assertFalse({m for m, f in self.facts.items() if isinstance(f['multihit'], list)} - ranged)
        for i, move in enumerate(self.moves[1:], start=1):
            with self.subTest(move=move):
                want = expected_hits(move) if move in BATCH_MOVES else 0
                self.assertEqual(int(row[i]), want)
        contact = np.asarray(self.all.contact_per_hit)
        for i, move in enumerate(self.moves[1:], start=1):
            self.assertEqual(bool(contact[i]), move in BATCH_MOVES and bool(self.facts[move]['flags'].get('contact')),
                             move)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import mechanics, multihit
        cls.j, cls.m, cls.mh = j, mechanics, multihit
        cls.t = multihit.from_metadata(metadata(MOVES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def test_two_to_five_distribution(self):
        """Each [2,5] member over the eight equally likely sample indices: 3/8, 3/8, 1/8, 1/8 (scripts.ts:419-420)."""
        ranged = [m for m in BATCH_MOVES if SIMULATOR[m]['multihit'] == [2, 5]]
        for move in ranged:
            with self.subTest(move=move):
                got = np.asarray(self.mh.hit_count(self.t, self.mv(*[move] * 8), self.arr(range(8))))
                self.assertEqual(tuple(got.tolist()), HIT_SAMPLE)
                counts = {k: got.tolist().count(k) for k in (2, 3, 4, 5)}
                self.assertEqual(counts, {2: 3, 3: 3, 4: 1, 5: 1})

    def test_fixed_counts_ignore_the_draw(self):
        for move, want in (('twineedle', 2), ('triplekick', 3)):
            got = np.asarray(self.mh.hit_count(self.t, self.mv(*[move] * 8), self.arr(range(8))))
            self.assertEqual(got.tolist(), [want] * 8, move)

    def test_other_rows_take_the_default(self):
        """Rows this module does not own keep the caller's count (damage_moves.hits: Bonemerang 2, others 1)."""
        moves = self.mv('tackle', 'bonemerang', 'thunderbolt', 'bulletseed')
        got = np.asarray(self.mh.hit_count(self.t, moves, self.arr([7, 7, 0, 7]), default=self.arr([1, 2, 1, 1])))
        self.assertEqual(got.tolist(), [1, 2, 1, 5])
        self.assertEqual(got.dtype, np.int32)
        got = np.asarray(self.mh.hit_count(self.t, self.mv('tackle'), self.arr([3])))
        self.assertEqual(got.tolist(), [1])

    def test_triple_kick_power_rises_per_hit(self):
        """basePowerCallback 10 * move.hit (data/moves.ts:20048-20050); every other row keeps its power."""
        moves = self.mv('triplekick', 'armthrust', 'twineedle', 'tackle')
        power = self.arr([10, 15, 25, 40])
        for hit, tk in ((1, 10), (2, 20), (3, 30)):
            got = np.asarray(self.mh.hit_power(self.t, moves, hit, power))
            self.assertEqual(got.tolist(), [tk, 15, 25, 40], hit)
        self.assertEqual(TRIPLE_KICK_STEP * 1, SIMULATOR['triplekick']['basePower'])

    def test_roll_columns_per_hit(self):
        """Hit 1 draws[4]/[5], hit 2 effect[0]/[1], hit h>=3 multihit[2h-5]/[2h-4] (g01 section 3.3)."""
        draws = self.arr([list(range(100, 112))])
        effect = self.arr([list(range(200, 205))])
        multi = self.arr([list(range(300, 312))])
        want = {1: (104, 105), 2: (200, 201), 3: (301, 302), 4: (303, 304), 5: (305, 306), 6: (307, 308)}
        for hit, pair in want.items():
            crit, dmg = self.mh.hit_rolls(hit, draws, effect, multi)
            self.assertEqual((int(crit[0]), int(dmg[0])), pair, hit)
        used = {c for h in range(3, 7) for c in (2 * h - 5, 2 * h - 4)}
        self.assertEqual(used, set(range(1, 9)))                        # cols 1-8, disjoint from 0 and 9-11
        for bad in (0, 7, 2.0):
            with self.assertRaises(ValueError):
                self.mh.hit_rolls(bad, draws, effect, multi)

    def test_accuracy_and_secondary_columns(self):
        draws = self.arr([list(range(100, 112))])
        multi = self.arr([list(range(300, 312))])
        self.assertEqual(int(self.mh.accuracy_roll(1, draws, multi)[0]), 106)
        self.assertEqual(int(self.mh.accuracy_roll(2, draws, multi)[0]), 309)
        self.assertEqual(int(self.mh.accuracy_roll(3, draws, multi)[0]), 310)
        self.assertEqual(int(self.mh.secondary_roll(1, self.arr([55]), multi)[0]), 55)
        self.assertEqual(int(self.mh.secondary_roll(2, self.arr([55]), multi)[0]), 311)
        with self.assertRaises(ValueError):
            self.mh.accuracy_roll(4, draws, multi)
        with self.assertRaises(ValueError):
            self.mh.secondary_roll(3, self.arr([55]), multi)

    def test_triple_kick_rerolls_accuracy(self):
        """scripts.ts:436-462: hits 2 and 3 recompute accuracy 90 with the stages and roll randomChance(acc, 100)
        (random(100) < acc, sim/prng.ts:115-117); rows without multiaccuracy always pass."""
        multi = np.zeros((4, 12), np.int32)
        multi[:, 9] = [89, 90, 0, 99]
        multi[:, 10] = [0, 0, 89, 90]
        multi = self.arr(multi)
        moves = self.mv('triplekick', 'triplekick', 'triplekick', 'armthrust')
        acc = self.arr([90, 90, 90, 100])
        zero = self.arr([0, 0, 0, 0])
        h2 = np.asarray(self.mh.later_hit_accuracy(self.t, moves, 2, acc, zero, zero, multi))
        h3 = np.asarray(self.mh.later_hit_accuracy(self.t, moves, 3, acc, zero, zero, multi))
        self.assertEqual(h2.tolist(), [True, False, True, True])
        self.assertEqual(h3.tolist(), [True, True, True, True])
        # The same law as the step's first-hit accuracy (mechanics.accuracy_hit) at -1 accuracy: 90 * 3/4.
        want = np.asarray(self.m.accuracy_hit(acc, self.arr([-1] * 4), zero, multi[:, 9]))
        got = np.asarray(self.mh.later_hit_accuracy(self.t, moves, 2, acc, self.arr([-1] * 4), zero, multi))
        self.assertEqual(got[:3].tolist(), want[:3].tolist())
        self.assertTrue(got[3])
        with self.assertRaises(ValueError):
            self.mh.later_hit_accuracy(self.t, moves, 1, acc, zero, zero, multi)

    def test_stop_rule(self):
        """scripts.ts:431-466 for hit 2 on eight lanes."""
        T, F = True, False
        got = np.asarray(self.mh.next_hit(
            2, self.arr([2, 1, 5, 5, 5, 5, 5, 5]), self.arr([T, T, F, T, T, T, T, T], bool),
            target_hp=self.arr([1, 9, 9, 0, 9, 9, 9, 9]), user_hp=self.arr([1, 9, 9, 9, 0, 9, 9, 9]),
            user_asleep=self.arr([F, F, F, F, F, T, T, F], bool),
            sleep_usable=self.arr([F, F, F, F, F, F, T, F], bool),
            accuracy_passed=self.arr([T, T, T, T, T, T, T, F], bool)))
        # ran; count 1; hit 1 did not run; target fainted; user fainted; asleep; asleep via Sleep Talk; re-roll miss.
        self.assertEqual(got.tolist(), [T, F, F, F, F, F, T, F])
        for bad in (1, 6):
            with self.assertRaises(ValueError):
                self.mh.next_hit(bad, self.arr([5]), self.arr([T], bool), target_hp=self.arr([1]),
                                 user_hp=self.arr([1]), user_asleep=self.arr([F], bool))

    def reference_loop(self, count, target_hp, damage, accuracy_ok):
        """data/mods/gen3/scripts.ts:431-466 written directly (no Substitute, user unharmed): returns hits run, HP."""
        i = 0
        while i < count and target_hp:
            if i > 0 and not accuracy_ok[i]:
                break
            target_hp = max(0, target_hp - damage[i])
            i += 1
        return i, target_hp

    def test_loop_composed_from_the_module_equals_the_simulator_loop(self):
        """The module's hit_count, hit_power and next_hit, chained as the wire batch will, against the reference loop
        for every [2,5] index, three target HPs, and Triple Kick's re-roll outcomes."""
        j, mh = self.j, self.mh
        cases = []
        for draw in range(8):
            for hp in (12, 30, 100):
                cases.append(('furyswipes', draw, hp, (True,) * 5))
        for acc in ((True, True, True), (True, False, True), (True, True, False)):
            for hp in (25, 60):
                cases.append(('triplekick', 0, hp, acc + (True, True)))
        for move, draw, hp, acc in cases:
            with self.subTest(move=move, draw=draw, hp=hp, acc=acc):
                mv = self.mv(move)
                count = mh.hit_count(self.t, mv, self.arr([draw]))
                power = self.arr([SIMULATOR[move]['basePower']])
                damage = [int(mh.hit_power(self.t, mv, h, power)[0]) for h in range(1, 6)]
                left, running, ran = hp - damage[0], j.asarray([True]), 1
                left = max(0, left)
                for h in range(2, 6):
                    running = mh.next_hit(h, count, running, target_hp=self.arr([left]), user_hp=self.arr([1]),
                                          user_asleep=j.asarray([False]),
                                          accuracy_passed=j.asarray([acc[h - 1] if h <= 3 else True]))
                    if bool(running[0]):
                        left, ran = max(0, left - damage[h - 1]), h
                want_ran, want_left = self.reference_loop(int(count[0]), hp, damage, acc)
                self.assertEqual((ran, left), (want_ran, want_left))

    def test_multihit_stream_shape_bounds_and_independence(self):
        import jax
        keys = jax.vmap(lambda k: jax.random.split(k, 2))(jax.random.split(jax.random.PRNGKey(7), 64))[:, 1]
        draws = np.asarray(self.mh.multihit_chance(keys))
        self.assertEqual(draws.shape, (64, 2, 12))
        self.assertTrue((draws >= 0).all())
        self.assertTrue((draws < np.asarray(MULTIHIT_BOUNDS)).all())
        again = np.asarray(self.mh.multihit_chance(keys))
        self.assertTrue((draws == again).all())                        # a pure function of the step key
        base = np.asarray(jax.vmap(lambda k: jax.random.randint(k, (2, 12), 0, 100))(keys))
        self.assertFalse((draws == base).all())                        # its own fold_in, not the `draws` key

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda mv, d, p: (self.mh.hit_count(self.t, mv, d), self.mh.hit_power(self.t, mv, 3, p)))
        count, power = fn(self.mv('rockblast', 'triplekick'), self.arr([6, 6]), self.arr([25, 10]))
        self.assertEqual(np.asarray(count).tolist(), [4, 3])
        self.assertEqual(np.asarray(power).tolist(), [25, 30])
        self.assertEqual(count.shape, (2,))


if __name__ == '__main__':
    unittest.main()
