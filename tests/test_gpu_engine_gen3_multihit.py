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
- behaviour: the 2-5 distribution, fixed counts, Triple Kick's per-hit power and its item-aware later-hit accuracy
  (Bright Powder, Lax Incense, Foresight, Lock-On), the per-hit roll columns, the per-hit contact-event coordinates
  of the six contact members and Double Kick, Twineedle's per-hit poison roll (including a Substitute hit and Shield
  Dust: no draw on a direct hit, a draw but no poison behind a Substitute), the loop's stop rule
  against literal outcomes, and the appended chance stream.
Expected values are literals traced to the simulator lines cited at each test, never computed by the module.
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
# Double Kick is contact (data/moves.ts:3944) with multihit 2 (:3945), so its two hits use the module's per-hit contact
# selectors (multihit.PER_HIT_CONTACT_ROWS); Bonemerang is not contact (data/moves.ts:1670).
OTHER_MOVES = ('tackle', 'thunderbolt', 'bonemerang', 'doublekick', 'splash')
OTHER_CONTACT = {'tackle', 'doublekick'}
PER_HIT_CONTACT_OTHERS = ('doublekick',)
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
# docs/gen3/g01_multi_hit.md section 3.3 (the binding chance registry, amended by the M01 review): cols 12-15 are the
# contact-ability rolls of hits 2-5 (bound 60, as phazing[s]), cols 16-19 their Effect Spore sleep rolls (bound 4, as
# effect[s][2]).
MULTIHIT_SALT = 2645751
MULTIHIT_BOUNDS = (8, 16, 16, 16, 16, 16, 16, 16, 16, 100, 100, 100, 60, 60, 60, 60, 4, 4, 4, 4)
CONTACT_MEMBERS = ('armthrust', 'cometpunch', 'doubleslap', 'furyattack', 'furyswipes', 'triplekick')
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
        """Members with flags.contact, plus Double Kick (contact, two hits: data/moves.ts:3944-3945). Tackle is contact
        but single-hit; Bonemerang is two hits but not contact. Double Kick keeps its non-member count cell."""
        row = np.asarray(self.t.contact_per_hit)
        want = [(m in SIMULATOR and SIMULATOR[m]['contact']) or m == 'doublekick' for m in MOVES]
        self.assertEqual(row.tolist(), want)
        self.assertEqual({m for m in BATCH_MOVES if SIMULATOR[m]['contact']}, set(CONTACT_MEMBERS))
        self.assertEqual(self.mh.PER_HIT_CONTACT_ROWS, PER_HIT_CONTACT_OTHERS)
        dk = MOVES.index('doublekick')
        self.assertEqual(int(np.asarray(self.t.hits)[dk]), 0)          # count stays damage_moves.hits
        self.assertFalse(bool(np.asarray(self.t.power_per_hit)[dk]))
        self.assertFalse(bool(np.asarray(self.t.contact_per_hit)[MOVES.index('bonemerang')]))

    def test_module_constants_equal_the_simulator(self):
        self.assertEqual(self.mh.HIT_SAMPLE, HIT_SAMPLE)
        self.assertEqual(self.mh.TRIPLE_KICK_POWER_STEP, TRIPLE_KICK_STEP)
        self.assertEqual(set(self.mh.MEMBERS), set(BATCH_MOVES))
        self.assertEqual(self.mh.RANGE_2_5, -1)
        self.assertEqual(self.mh.MAX_HITS, max(HIT_SAMPLE))
        self.assertEqual(self.mh.MULTIHIT_SALT, MULTIHIT_SALT)
        self.assertEqual(self.mh.MULTIHIT_BOUNDS, MULTIHIT_BOUNDS)
        self.assertEqual(self.mh.MULTIHIT_WIDTH, 20)
        self.assertEqual(self.mh.TWINEEDLE_CHANCE, TWINEEDLE_CHANCE)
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
            # Unknown names carry no multi-hit cell; the only named non-member cell is Double Kick's contact_per_hit.
            keep = {MOVES.index(m) for m in PER_HIT_CONTACT_OTHERS} if field == 'contact_per_hit' else set()
            self.assertEqual({int(i) for i in np.argwhere(b)[:, 0]}, keep, field)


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
            self.assertEqual(bool(contact[i]), (move in BATCH_MOVES or move in PER_HIT_CONTACT_OTHERS)
                             and bool(self.facts[move]['flags'].get('contact')), move)
        self.assertTrue(bool(self.facts['doublekick']['flags'].get('contact')))   # data/moves.ts:3944


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import mechanics, multihit
        from gpu_engine import held_extra
        cls.j, cls.m, cls.mh = j, mechanics, multihit
        cls.t = multihit.from_metadata(metadata(MOVES))
        # Item ids 0 none, 1 Bright Powder, 2 Lax Incense.
        cls.held = held_extra.from_metadata({'vocabulary': dict(items=['_none', 'brightpowder', 'laxincense'],
                                                                moves=list(MOVES))})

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
        multi = self.arr([list(range(300, 320))])
        want = {1: (104, 105), 2: (200, 201), 3: (301, 302), 4: (303, 304), 5: (305, 306), 6: (307, 308)}
        for hit, pair in want.items():
            crit, dmg = self.mh.hit_rolls(hit, draws, effect, multi)
            self.assertEqual((int(crit[0]), int(dmg[0])), pair, hit)
        used = {c for h in range(3, 7) for c in (2 * h - 5, 2 * h - 4)}
        self.assertEqual(used, set(range(1, 9)))                        # cols 1-8, disjoint from 0 and 9-19
        for bad in (0, 7, 2.0):
            with self.assertRaises(ValueError):
                self.mh.hit_rolls(bad, draws, effect, multi)

    def test_accuracy_and_secondary_columns(self):
        draws = self.arr([list(range(100, 112))])
        multi = self.arr([list(range(300, 320))])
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
        multi = np.zeros((4, 20), np.int32)
        multi[:, 9] = [89, 90, 0, 99]
        multi[:, 10] = [0, 0, 89, 90]
        multi = self.arr(multi)
        moves = self.mv('triplekick', 'triplekick', 'triplekick', 'armthrust')
        acc = self.arr([90, 90, 90, 100])
        zero = self.arr([0, 0, 0, 0])
        kw = dict(held_table=self.held, target_item=zero)
        h2 = np.asarray(self.mh.later_hit_accuracy(self.t, moves, 2, acc, zero, zero, multi, **kw))
        h3 = np.asarray(self.mh.later_hit_accuracy(self.t, moves, 3, acc, zero, zero, multi, **kw))
        self.assertEqual(h2.tolist(), [True, False, True, True])
        self.assertEqual(h3.tolist(), [True, True, True, True])
        # Accuracy stage -1 (scripts.ts:441-446): 90 / (4/3) = 67.5 in binary64; random(100) < 67.5 hits on 0..67.
        multi = np.zeros((4, 20), np.int32)
        multi[:, 9] = [67, 68, 0, 99]
        got = np.asarray(self.mh.later_hit_accuracy(self.t, moves, 2, acc, self.arr([-1] * 4), zero,
                                                    self.arr(multi), **kw))
        self.assertEqual(got.tolist(), [True, False, True, True])
        with self.assertRaises(ValueError):
            self.mh.later_hit_accuracy(self.t, moves, 1, acc, zero, zero, multi, **kw)
        with self.assertRaises(TypeError):                              # the target's item is a required input
            self.mh.later_hit_accuracy(self.t, moves, 2, acc, zero, zero, multi)

    def test_triple_kick_later_hits_read_evasion_items_foresight_and_lock_on(self):
        """Hits 2 and 3 run ModifyAccuracy on the target (data/mods/gen3/scripts.ts:458) and the Accuracy event
        (:459-461). Expected thresholds by hand from the simulator's binary64 arithmetic, roll = random(100) and the
        test random(100) < accuracy (sim/prng.ts randomChance):
        - no item: 90 -> hits on 0..89;
        - Bright Powder `accuracy * 0.9` (data/mods/gen4/items.ts:30): 90 * 0.9 = 81.0 -> 0..80;
        - Lax Incense `accuracy * 0.95` (data/mods/gen3/items.ts:169): 90 * 0.95 = 85.5 -> 0..85;
        - evasion +1 (scripts.ts:451-452): 90 / (4/3) = 67.5, then Bright Powder 60.75 -> 0..60;
        - Foresight turns evasion +1 into 0 (data/moves.ts:6120-6124): Bright Powder 81.0 again -> 0..80;
        - Lock-On against this target: the Accuracy event returns true (data/moves.ts:10424-10426), no roll."""
        T, F = True, False
        BP, LAX = 1, 2
        lanes = [  # (item, evasion stage, foresight, sure hit, roll, expected)
            (0, 0, F, F, 89, T), (0, 0, F, F, 90, F),
            (BP, 0, F, F, 80, T), (BP, 0, F, F, 81, F),
            (LAX, 0, F, F, 85, T), (LAX, 0, F, F, 86, F),
            (BP, 1, F, F, 60, T), (BP, 1, F, F, 61, F),
            (BP, 1, T, F, 80, T), (BP, 1, T, F, 81, F),
            (BP, 0, F, T, 99, T), (LAX, 1, F, T, 99, T),
        ]
        n = len(lanes)
        item, eva, fs, sure, roll, want = (list(col) for col in zip(*lanes))
        moves = self.mv(*['triplekick'] * n)
        acc, zero = self.arr([90] * n), self.arr([0] * n)
        for hit, col in ((2, 9), (3, 10)):
            multi = np.zeros((n, 20), np.int32)
            multi[:, col] = roll
            got = np.asarray(self.mh.later_hit_accuracy(
                self.t, moves, hit, acc, zero, self.arr(eva), self.arr(multi), held_table=self.held,
                target_item=self.arr(item), foresight=self.arr(fs, bool), sure_hit=self.arr(sure, bool)))
            self.assertEqual(got.tolist(), want, hit)

    def test_accuracy_roll_read(self):
        """The re-roll is drawn only for a running Triple Kick whose Accuracy event is not true (scripts.ts:459-461)."""
        T, F = True, False
        moves = self.mv('triplekick', 'triplekick', 'triplekick', 'armthrust')
        got = np.asarray(self.mh.accuracy_roll_read(self.t, moves, 2, self.arr([T, T, F, T], bool),
                                                    sure_hit=self.arr([F, T, F, F], bool)))
        self.assertEqual(got.tolist(), [T, F, F, F])
        for bad in (1, 4):
            with self.assertRaises(ValueError):
                self.mh.accuracy_roll_read(self.t, moves, bad, self.arr([T] * 4, bool))

    def test_per_hit_contact_layout_for_each_contact_member(self):
        """Each hit's DamagingHit has its own (contact roll, sleep roll) coordinates: hit 1 the step's phazing[s] and
        effect[s][2], hits 2-5 multihit cols (12, 16), (13, 17), (14, 18), (15, 19) (g01 section 3.3). The coordinates
        are distinct per hit, ordered by hit, and disjoint from the count, crit/damage, accuracy and secondary
        columns (0-11)."""
        self.assertEqual(self.mh.CONTACT_COLUMNS, {2: 12, 3: 13, 4: 14, 5: 15})
        self.assertEqual(self.mh.SLEEP_COLUMNS, {2: 16, 3: 17, 4: 18, 5: 19})
        self.assertEqual((self.mh.CONTACT_BOUND, self.mh.SLEEP_BOUND), (60, 4))
        n = len(CONTACT_MEMBERS)
        phazing = self.arr([400] * n)
        effect = self.arr([list(range(200, 205))] * n)
        multi = self.arr([list(range(300, 320))] * n)
        want = {1: (400, 202), 2: (312, 316), 3: (313, 317), 4: (314, 318), 5: (315, 319)}
        last_hit = {m: (3 if m == 'triplekick' else 5) for m in CONTACT_MEMBERS}
        true, false = self.arr([True] * n, bool), self.arr([False] * n, bool)
        moves = self.mv(*CONTACT_MEMBERS)
        for hit, (roll, sleep) in want.items():
            ev = self.mh.contact_event(self.t, moves, hit, true, self.arr([7] * n), false, phazing, effect, multi)
            for i, move in enumerate(CONTACT_MEMBERS):
                if hit > last_hit[move]:
                    continue
                with self.subTest(move=move, hit=hit):
                    self.assertEqual((int(ev.roll[i]), int(ev.sleep_roll[i])), (roll, sleep))
                    self.assertTrue(bool(ev.eligible[i]))
        coords = [want[h] for h in range(1, 6)]
        flat = [c for pair in coords for c in pair]
        self.assertEqual(len(set(flat)), 10)                            # distinct per hit
        self.assertEqual([c for c, _ in coords[1:]], [312, 313, 314, 315])
        self.assertFalse({c - 300 for c in flat if 300 <= c < 320} & set(range(12)))
        with self.assertRaises(ValueError):                              # Beat Up's hit 6 is not contact
            self.mh.contact_rolls(6, phazing, effect, multi)

    def test_contact_event_eligibility(self):
        """No DamagingHit on a Substitute hit, on zero damage, on a hit that did not run (sim/battle-actions.ts:
        1122-1126, 1171-1180; abilities' `damage &&`), or for a row that is neither a contact member nor Double Kick.
        Double Kick is contact (data/moves.ts:3944) and its hit 2 is eligible; Bonemerang (no contact, :1670) is not."""
        T, F = True, False
        moves = self.mv('furyswipes', 'furyswipes', 'furyswipes', 'furyswipes', 'bulletseed', 'twineedle', 'tackle',
                        'doublekick', 'bonemerang')
        n = 9
        ev = self.mh.contact_event(
            self.t, moves, 2, self.arr([T, T, T, F, T, T, T, T, T], bool), self.arr([7, 7, 0, 7, 7, 7, 7, 7, 7]),
            self.arr([F, T, F, F, F, F, F, F, F], bool), self.arr([1] * n), self.arr([[0] * 5] * n),
            self.arr([[0] * 20] * n))
        self.assertEqual(np.asarray(ev.eligible).tolist(), [T, F, F, F, F, F, F, T, F])

    def test_double_kick_each_hit_has_its_own_contact_draws(self):
        """Double Kick (contact :3944, multihit 2 :3945) keeps its damage_moves count (hit_count's default 2) and its
        hit-1 / hit-2 crit-damage columns (draws[4]/[5], effect[0]/[1]), and runs one DamagingHit per hit through the
        same selectors as a member: hit 1 phazing[s] / effect[s][2], hit 2 multihit cols 12 / 16. Hit 2 on a
        Substitute, at zero damage, or not run is ineligible."""
        T, F = True, False
        mv = self.mv('doublekick', 'doublekick', 'doublekick', 'doublekick')
        self.assertEqual(np.asarray(self.mh.hit_count(self.t, mv, self.arr([7] * 4),
                                                      default=self.arr([2] * 4))).tolist(), [2, 2, 2, 2])
        phazing = self.arr([400] * 4)
        effect = self.arr([list(range(200, 205))] * 4)
        multi = self.arr([list(range(300, 320))] * 4)
        draws = self.arr([list(range(100, 112))] * 4)
        self.assertEqual([int(x[0]) for x in self.mh.hit_rolls(1, draws, effect, multi)], [104, 105])
        self.assertEqual([int(x[0]) for x in self.mh.hit_rolls(2, draws, effect, multi)], [200, 201])
        h1 = self.mh.contact_event(self.t, mv, 1, self.arr([T] * 4, bool), self.arr([7] * 4),
                                   self.arr([F] * 4, bool), phazing, effect, multi)
        self.assertEqual(np.asarray(h1.roll).tolist(), [400] * 4)
        self.assertEqual(np.asarray(h1.sleep_roll).tolist(), [202] * 4)
        self.assertEqual(np.asarray(h1.eligible).tolist(), [T, T, T, T])
        h2 = self.mh.contact_event(self.t, mv, 2, self.arr([T, T, T, F], bool), self.arr([7, 7, 0, 7]),
                                   self.arr([F, T, F, F], bool), phazing, effect, multi)
        self.assertEqual(np.asarray(h2.roll).tolist(), [312] * 4)
        self.assertEqual(np.asarray(h2.sleep_roll).tolist(), [316] * 4)
        self.assertEqual(np.asarray(h2.eligible).tolist(), [T, F, F, F])

    def test_twineedle_per_hit_poison_roll_including_substitute(self):
        """One random(100) per hit (sim/battle-actions.ts:1403): hit 1 secondary[s], hit 2 multihit col 11. It is drawn
        even when a Substitute took the hit (target null, not false: :1122-1126, :1399) but cannot reach the
        Pokemon. The chance is 20 (data/moves.ts:20154): roll 19 passes, roll 20 fails; Serene Grace makes it 40."""
        T, F = True, False
        moves = self.mv('twineedle', 'twineedle', 'twineedle', 'armthrust')
        secondary = self.arr([55, 19, 20, 5])
        multi = np.zeros((4, 20), np.int32)
        multi[:, 11] = [19, 20, 0, 99]
        multi = self.arr(multi)
        sub = self.arr([F, T, F, F], bool)
        ran = self.arr([T, T, T, T], bool)
        no_dust = self.arr([F, F, F, F], bool)
        for hit, rolls in ((1, [55, 19, 20, 5]), (2, [19, 20, 0, 99])):
            ev = self.mh.secondary_event(self.t, moves, hit, ran, sub, secondary, multi, shield_dust=no_dust)
            self.assertEqual(np.asarray(ev.roll).tolist(), rolls, hit)
            self.assertEqual(np.asarray(ev.drawn).tolist(), [T, T, T, F], hit)
            self.assertEqual(np.asarray(ev.reaches_target).tolist(), [T, F, T, F], hit)
        # Substitute lane 1, hit 1: roll 19 would poison, but the Substitute took the hit.
        ev = self.mh.secondary_event(self.t, moves, 1, ran, sub, secondary, multi, shield_dust=no_dust)
        self.assertTrue(bool(self.mh.poison_roll_passes(ev.roll)[1]))
        self.assertFalse(bool(ev.reaches_target[1]))
        # Hit 2 that did not run draws nothing.
        ev = self.mh.secondary_event(self.t, moves, 2, self.arr([F, T, T, T], bool), sub, secondary, multi,
                                     shield_dust=no_dust)
        self.assertEqual(np.asarray(ev.drawn).tolist(), [F, T, T, F])
        with self.assertRaises(TypeError):                              # the target's Shield Dust is a required input
            self.mh.secondary_event(self.t, moves, 1, ran, sub, secondary, multi)
        self.assertEqual(np.asarray(self.mh.poison_roll_passes(self.arr([19, 20, 39, 40]))).tolist(), [T, F, F, F])
        self.assertEqual(np.asarray(self.mh.poison_roll_passes(self.arr([19, 20, 39, 40]),
                                                               serene_grace=True)).tolist(), [T, T, T, F])

    def test_twineedle_against_shield_dust(self):
        """ModifySecondaries runs on the target BEFORE the roll (sim/battle-actions.ts:1400-1403); Shield Dust keeps
        only self secondaries (data/abilities.ts:4229-4234). Behind a Substitute the target is null (:1122-1126) and
        runEvent on a null target runs on the battle (sim/battle.ts:791-794), so the holder's Shield Dust is not
        consulted. Literal expectations, all lanes Twineedle against a Shield Dust holder:
        - lane 0, hit 1 direct: NO draw, nothing lands;
        - lane 1, hit 1 into a Substitute: DRAW, nothing lands (roll 0 would pass the 20% test);
        - lane 1, hit 2 after hit 1 broke that Substitute (direct hit now): NO draw;
        - lane 2, both hits into a Substitute that survives hit 1: both DRAW, nothing lands."""
        T, F = True, False
        moves = self.mv('twineedle', 'twineedle', 'twineedle')
        secondary = self.arr([0, 0, 0])
        multi = np.zeros((3, 20), np.int32)
        multi[:, 11] = [0, 0, 0]
        multi = self.arr(multi)
        dust = self.arr([T, T, T], bool)
        ran = self.arr([T, T, T], bool)
        # Hit 1: lane 0 direct, lanes 1 and 2 on a Substitute.
        ev = self.mh.secondary_event(self.t, moves, 1, ran, self.arr([F, T, T], bool), secondary, multi,
                                     shield_dust=dust)
        self.assertEqual(np.asarray(ev.drawn).tolist(), [F, T, T])
        self.assertEqual(np.asarray(ev.reaches_target).tolist(), [F, F, F])
        self.assertTrue(bool(self.mh.poison_roll_passes(ev.roll)[1]))  # the drawn roll passes; still no poison
        # Hit 2: lane 0 direct again, lane 1's Substitute broke on hit 1 (direct), lane 2's Substitute still up.
        ev = self.mh.secondary_event(self.t, moves, 2, ran, self.arr([F, F, T], bool), secondary, multi,
                                     shield_dust=dust)
        self.assertEqual(np.asarray(ev.drawn).tolist(), [F, F, T])
        self.assertEqual(np.asarray(ev.reaches_target).tolist(), [F, F, F])
        # Control: the same broken-Substitute hit 2 without Shield Dust draws and can land.
        ev = self.mh.secondary_event(self.t, moves, 2, ran, self.arr([F, F, T], bool), secondary, multi,
                                     shield_dust=self.arr([F, F, F], bool))
        self.assertEqual(np.asarray(ev.drawn).tolist(), [T, T, T])
        self.assertEqual(np.asarray(ev.reaches_target).tolist(), [T, T, F])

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

    def test_loop_with_literal_expectations(self):
        """The module's hit_count, hit_power and next_hit chained as the wire batch will, against hand-traced literal
        outcomes of data/mods/gen3/scripts.ts:415-472 (no module value feeds the expectation).

        Literal inputs: the count is sample([2,2,2,3,3,3,4,5])[draw] (:420): draw 0 -> 2, 3 -> 3, 6 -> 4, 7 -> 5.
        Fury Swipes' base power is 18 every hit (data/moves.ts:6347); Triple Kick's is 10, 20, 30 (:20048-20050). The
        damage per hit is a stand-in equal to that power, written out literally, so the HP arithmetic is checkable
        by hand. `user_hp` and `asleep` are the user's HP and sleep after hits 1..4 (read by the guard of hits 2..5):
        a Rough Skin holder costs the user 1 per hit; an Effect Spore sleep after hit 2 stops the loop unless Sleep
        Talk called the move (:429, :432)."""
        T, F = True, False
        FS = [18, 18, 18, 18, 18]
        TK = [10, 20, 30, 0, 0]
        awake = [F, F, F, F]
        full = [9, 9, 9, 9]
        cases = [  # (move, draw, count, target hp, damage, re-roll passes, user hp, asleep, sleep usable, ran, hp left)
            ('furyswipes', 0, 2, 100, FS, (T,) * 5, full, awake, F, 2, 64),
            ('furyswipes', 3, 3, 100, FS, (T,) * 5, full, awake, F, 3, 46),
            ('furyswipes', 7, 5, 100, FS, (T,) * 5, full, awake, F, 5, 10),
            ('furyswipes', 7, 5, 30, FS, (T,) * 5, full, awake, F, 2, 0),         # target faints on hit 2
            ('furyswipes', 6, 4, 54, FS, (T,) * 5, full, awake, F, 3, 0),         # faints on hit 3 of 4
            ('furyswipes', 7, 5, 100, FS, (T,) * 5, [1, 0, 0, 0], awake, F, 2, 64),   # Rough Skin KO after hit 2
            ('furyswipes', 7, 5, 100, FS, (T,) * 5, full, [F, T, T, T], F, 2, 64),   # Effect Spore sleep after hit 2
            ('furyswipes', 7, 5, 100, FS, (T,) * 5, full, [F, T, T, T], T, 5, 10),   # ... but called by Sleep Talk
            ('triplekick', 0, 3, 100, TK, (T, T, T, T, T), full, awake, F, 3, 40),
            ('triplekick', 0, 3, 100, TK, (T, F, T, T, T), full, awake, F, 1, 90),  # hit-2 re-roll miss
            ('triplekick', 0, 3, 100, TK, (T, T, F, T, T), full, awake, F, 2, 70),  # hit-3 re-roll miss
            ('triplekick', 0, 3, 25, TK, (T, T, T, T, T), full, awake, F, 2, 0),    # faints on hit 2
        ]
        j, mh = self.j, self.mh
        for move, draw, want_count, hp, damage, acc, user_hp, asleep, usable, want_ran, want_left in cases:
            with self.subTest(move=move, draw=draw, hp=hp, acc=acc, user_hp=user_hp, asleep=asleep, usable=usable):
                mv = self.mv(move)
                count = mh.hit_count(self.t, mv, self.arr([draw]))
                self.assertEqual(int(count[0]), want_count)
                power = [int(mh.hit_power(self.t, mv, h, self.arr([SIMULATOR[move]['basePower']]))[0])
                         for h in range(1, want_count + 1)]
                self.assertEqual(power, damage[:want_count])
                left, running, ran = max(0, hp - damage[0]), j.asarray([True]), 1
                for h in range(2, 6):
                    running = mh.next_hit(h, count, running, target_hp=self.arr([left]),
                                          user_hp=self.arr([user_hp[h - 2]]),
                                          user_asleep=j.asarray([asleep[h - 2]]), sleep_usable=j.asarray([usable]),
                                          accuracy_passed=j.asarray([acc[h - 1]]))
                    if bool(running[0]):
                        left, ran = max(0, left - damage[h - 1]), h
                self.assertEqual((ran, left), (want_ran, want_left))

    def test_multihit_stream_shape_bounds_and_independence(self):
        import jax
        keys = jax.vmap(lambda k: jax.random.split(k, 2))(jax.random.split(jax.random.PRNGKey(7), 64))[:, 1]
        draws = np.asarray(self.mh.multihit_chance(keys))
        self.assertEqual(draws.shape, (64, 2, 20))
        self.assertTrue((draws >= 0).all())
        self.assertTrue((draws < np.asarray(MULTIHIT_BOUNDS)).all())
        again = np.asarray(self.mh.multihit_chance(keys))
        self.assertTrue((draws == again).all())                        # a pure function of the step key
        base = np.asarray(jax.vmap(lambda k: jax.random.randint(k, (2, 20), 0, 100))(keys))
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
