"""Gen 3 batch W18 (F-CRIT; WIRE-RULINGS "W18", G8 binding text), as integrated after W05 (wave 9).

Simulator (Showdown 24c80eef):
- getDamage, gen <= 5: critRatio clamped to 0..5, crit = randomChance(1, critMult[ratio]), critMult = [0, 16, 8, 4, 3, 2]
  (sim/battle-actions.ts, cited at gpu_engine/critical.py:19-23). Ratio 4 is 1/3: the engine reads crit_third[s][h-1] == 0;
  ratios 1, 2, 3, 5 keep their [0,16) thresholds 1, 2, 4, 8.
- Focus Energy: data/moves.ts:5977-6006 (self, accuracy true, volatileStatus focusenergy, onModifyCritRatio +2).
- Scope Lens +1: data/items.ts:5580-5591. Lucky Punch +2 for current species Chansey: data/mods/gen4/items.ts:279-286.
  Stick +2 for Farfetch'd: data/mods/gen4/items.ts:431-437.
- Gen 3 Haze clears boosts only (data/mods/gen3/moves.ts:339-347 overrides gen4's removeVolatile('focusenergy')).
- The Gen 3 hit loop calls getDamage once per hit (data/mods/gen3/scripts.ts:431-472), so each hit of a multi-hit move rolls
  its own crit at the user's current ratio.

Proof list coverage here: ratio boundaries 1-5; ratio 4 at all three crit_third values at hit 1 and at hit 2; the 16-way
roll unread at ratio 4; armor veto; Focus Energy lifecycle (use, repeat, Haze, Baton Pass, departure, faint); Lucky Punch on
Chansey / non-Chansey / transformed Ditto; the Pursuit interception crit; a resumed ratio-4 queued actor across a repeated
suspension; the stream's distinct salt and sampler identity; X20 in both speed orders.
Wave-9 integration (W18 x W05): hits 1-5 of a W05 row at every crit stage, each hit's own column; Triple Kick's stepped power;
armor over the loop; the mixed suspension with different fresh and saved values of BOTH saved streams (multihit and
crit_third). W18 x W22: a transformed-species crit against Metal Powder Ditto (more in test_gpu_engine_gen3_w22.py).
NOT PROVED HERE, owed by later waves (listed, not skipped: the nightly component tier refuses any skipped test): W17, the
failed-kick getDamage crit and Beat Up's per-hit crit with the executing attacker's item, species and Focus Energy; W21, item
moves (Knock Off, Thief, Trick) that move a Scope Lens, Lucky Punch or Stick.

Run:
    python -B -m pytest tests/test_gpu_engine_gen3_w18.py
"""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))

TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, ICE, FIGHTING, GROUND, DARK = 1, 6, 7, 9, 16
MOVES = ['_none', 'struggle', 'splash', 'tackle', 'slash', 'focusenergy', 'batonpass', 'haze', 'bonemerang', 'pursuit',
         'armthrust', 'triplekick']
(STRUGGLE, SPLASH, TACKLE, SLASH, FOCUSENERGY, BATONPASS, HAZE, BONEMERANG, PURSUIT, ARMTHRUST,
 TRIPLEKICK) = range(1, 12)
ABILITIES = ['_none', 'thickfat', 'battlearmor']
THICKFAT, BATTLEARMOR = 1, 2
ITEMS = ['_none', 'stick', 'scopelens', 'luckypunch', 'metalpowder']
STICK, SCOPELENS, LUCKYPUNCH, METALPOWDER = 1, 2, 3, 4
SPECIES = ['_none', 'a', 'b', 'c', 'd', 'e', 'f', 'farfetchd', 'chansey', 'ditto']
FARFETCHD, CHANSEY, DITTO = 7, 8, 9
FOCUS_ENERGY = 1 << 9   # state.FOCUS_ENERGY (volatile bit 9)
# multihit.hit_rolls: the 16-way crit column of hits 3, 4 and 5 (hit 1 draws[s][4], hit 2 effect[s][0]).
LATER_CRIT_COLUMNS = {3: 1, 4: 3, 5: 5}


def metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('slash', 70, NORMAL, 'Physical', 100, dict(pm, contact=1)),                       # critRatio 2
            row('focusenergy', 0, NORMAL, 'Status', True, {'snatch': 1, 'metronome': 1}, pp=30),  # data/moves.ts:5977-5985
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40),
            row('haze', 0, ICE, 'Status', True, {'metronome': 1}, pp=30),
            row('bonemerang', 50, GROUND, 'Physical', 90, pm),
            row('pursuit', 40, DARK, 'Special', 100, dict(pm, contact=1), pp=20),
            row('armthrust', 15, FIGHTING, 'Physical', 100, dict(pm, contact=1), pp=20),          # data/moves.ts:542-555
            row('triplekick', 10, FIGHTING, 'Physical', 90, dict(pm, contact=1), pp=10)]          # data/moves.ts:20044-20060
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=ITEMS, species=SPECIES, types=TYPES),
            'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def bits(side, value, mon=0):
    return {'volatile': [((side, mon), value)]}


FE = lambda side=0: bits(side, FOCUS_ENERGY)
ITEM = lambda side, item, mon=0: {'item': [((side, mon), item)]}
SPECIES_AT = lambda side, sid, mon=0: {'species': [((side, mon), sid)]}
FOE = lambda move: {'moves': [((1, 0, 0), move)]}
HP = lambda side, hp, mon=0: {'hp': [((side, mon), hp)]}
TRANSFORMED = lambda side, into: {'transformed': [((side,), True)], 'transform_species': [((side,), into)]}
ARMOR = {'ability': [((1, 0), BATTLEARMOR)]}
SLOW_SIDE0 = {'stats': [((0, 0, 5), 150)]}


def multihit_rows(n, crits=15, count=7):
    """ChanceInputs.multihit [n,2,20]: count sample `count` (7: five hits), the 16-way crit rolls of hits 3-6 `crits` (int or
    [n]), maximum damage rolls, Triple Kick's re-rolls 0 (hit), no secondary, no contact proc."""
    m = np.zeros((n, 2, 20), np.int32)
    m[:, :, 0] = count
    m[:, :, 1:9] = 15
    m[:, :, [1, 3, 5, 7]] = np.broadcast_to(np.asarray(crits, np.int32), (n,)).reshape(-1, 1, 1)
    m[:, :, 11] = 99
    m[:, :, 12:16] = 59
    return m


# ---------------------------------------------------------------------------------------------------------------------
# critical.py: the one ratio function and the chance event (no step).

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RatioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import critical
        cls.c, cls.j = critical, j
        cls.table = critical.from_metadata(metadata())

    def ratio(self, move, item=0, species=1, fe=False):
        j = self.j
        return int(self.c.ratio(self.table, j.asarray([move]), item=j.asarray([item]), species=j.asarray([species]),
                                focus_energy=j.asarray([fe]))[0])

    def test_every_term_and_the_clamp(self):
        self.assertEqual(self.ratio(TACKLE), 1)
        self.assertEqual(self.ratio(SLASH), 2)
        self.assertEqual(self.ratio(TACKLE, item=SCOPELENS), 2)
        self.assertEqual(self.ratio(SLASH, item=SCOPELENS), 3)
        self.assertEqual(self.ratio(TACKLE, fe=True), 3)
        self.assertEqual(self.ratio(SLASH, fe=True), 4)
        self.assertEqual(self.ratio(TACKLE, item=SCOPELENS, fe=True), 4)
        self.assertEqual(self.ratio(SLASH, item=STICK, species=FARFETCHD), 4)
        self.assertEqual(self.ratio(SLASH, item=STICK, species=1), 2)               # Stick on another species
        self.assertEqual(self.ratio(SLASH, item=LUCKYPUNCH, species=CHANSEY), 4)
        self.assertEqual(self.ratio(SLASH, item=LUCKYPUNCH, species=1), 2)          # Lucky Punch on non-Chansey
        self.assertEqual(self.ratio(SLASH, item=STICK, species=FARFETCHD, fe=True), 5)   # 6 clamped to 5
        self.assertEqual(self.ratio(SLASH, item=SCOPELENS, fe=True), 5)

    def test_thresholds_at_each_boundary(self):
        """roll < CRIT_THRESHOLD[ratio] at ratios 1, 2, 3, 5 (threshold - 1 crits, threshold does not)."""
        j = self.j
        cases = ((TACKLE, 0, 1, False, 1), (SLASH, 0, 1, False, 2), (SLASH, SCOPELENS, 1, False, 4),
                 (SLASH, SCOPELENS, 1, True, 8))
        for move, item, species, fe, threshold in cases:
            for roll, want in ((threshold - 1, True), (threshold, False)):
                with self.subTest(move=move, item=item, fe=fe, roll=roll):
                    got = self.c.chance_event(self.table, j.asarray([move]), j.asarray([roll]), item=j.asarray([item]),
                        species=j.asarray([species]), focus_energy=j.asarray([fe]), third=j.asarray([1]))
                    self.assertEqual(bool(got[0]), want)

    def test_ratio_four_reads_only_crit_third(self):
        """Ratio 4: crit iff crit_third == 0, for every [0,16) roll (no 5/16 approximation)."""
        j = self.j
        for third in (0, 1, 2):
            for roll in (0, 4, 5, 15):
                with self.subTest(third=third, roll=roll):
                    got = self.c.chance_event(self.table, j.asarray([SLASH]), j.asarray([roll]), item=j.asarray([0]),
                        species=j.asarray([1]), focus_energy=j.asarray([True]), third=j.asarray([third]))
                    self.assertEqual(bool(got[0]), third == 0)

    def test_holder_aware_call_without_third_refuses(self):
        j = self.j
        with self.assertRaises(TypeError):
            self.c.chance_event(self.table, j.asarray([SLASH]), j.asarray([0]), item=j.asarray([0]), species=j.asarray([1]))
        with self.assertRaises(TypeError):
            self.c.is_critical(self.table, j.asarray([SLASH]), j.asarray([0]), j.asarray([0]), focus_energy=j.asarray([True]))
        with self.assertRaises(TypeError):
            self.c.ratio(self.table, j.asarray([SLASH]), item=j.asarray([0]))      # item without species

    def test_armor_veto_follows_the_event(self):
        j = self.j
        got = self.c.is_critical(self.table, j.asarray([SLASH, SLASH]), j.asarray([THICKFAT, BATTLEARMOR]), j.asarray([0, 0]),
            item=j.asarray([0, 0]), species=j.asarray([1, 1]), focus_energy=j.asarray([True, True]), third=j.asarray([0, 0]))
        self.assertEqual(np.asarray(got).tolist(), [True, False])

    def test_current_species_is_the_transformed_one(self):
        j = self.j
        got = self.c.current_species(j.asarray([DITTO, CHANSEY, CHANSEY]), j.asarray([True, True, False]),
                                     j.asarray([CHANSEY, 1, 1]))
        self.assertEqual(np.asarray(got).tolist(), [CHANSEY, 1, CHANSEY])

    def test_table_columns_appended_in_order(self):
        self.assertEqual(self.c.CriticalTable._fields[:4], ('high', 'armor', 'stick', 'farfetchd'))
        self.assertEqual(self.c.CriticalTable._fields[4:7], ('scope_lens', 'lucky_punch', 'chansey'))
        self.assertEqual(np.flatnonzero(np.asarray(self.table.scope_lens)).tolist(), [SCOPELENS])
        self.assertEqual(np.flatnonzero(np.asarray(self.table.lucky_punch)).tolist(), [LUCKYPUNCH])
        self.assertEqual(np.flatnonzero(np.asarray(self.table.chansey)).tolist(), [CHANSEY])
        self.assertEqual(np.flatnonzero(np.asarray(self.table.focus_energy)).tolist(), [FOCUSENERGY])
        self.assertEqual(self.c.CRIT_THRESHOLD, (0, 1, 2, 4, 5, 8))   # historical value; index 4 is never read


# ---------------------------------------------------------------------------------------------------------------------
# The step.

class StepHarness:
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=1818)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            ability=j.full_like(s.ability, THICKFAT), base_ability=j.full_like(s.base_ability, THICKFAT),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy();arrays['base_ability'] = arrays['ability'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, crit=None, third=None, effect0=None, roll=15, mh=None):
        """Per-lane chance: crit [n] or scalar -> draws[s][4] (both sides); third [n,2,6] -> crit_third; effect0 [n] or
        scalar -> effect[s][0] (hit 2's 16-way crit); mh -> multihit (default multihit_rows(n)). Accuracy draws 0 (every
        move hits), damage rolls `roll`."""
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 5] = roll
        d[:, :, 4] = 15 if crit is None else np.asarray(crit, np.int32).reshape(-1, 1)
        e = np.zeros((n, 2, len(self.t.EFFECT_BOUNDS)), np.int32);e[:, :, 1] = roll
        e[:, :, 0] = 15 if effect0 is None else np.asarray(effect0, np.int32).reshape(-1, 1)
        if e.shape[-1] > 4:e[:, :, 4] = 1
        t = np.ones((n, 2, 6), np.int32) if third is None else np.asarray(third, np.int32).reshape(n, 2, 6)
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=j.full((n, 2), 59, j.int32),
                                   secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e), shed_skin=z,
                                   random_power=z, residual_ties=j.zeros((n, 8), j.int32),
                                   multihit=j.asarray(multihit_rows(n) if mh is None else mh, j.int32),
                                   crit_third=j.asarray(t))

    def play(self, s, chance, actions=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, acts, self.table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def loss(s, side=1, mon=0):
        return (320 - np.asarray(s.hp)[:, side, mon]).tolist()

    @staticmethod
    def thirds(*cells):
        """[n,2,6] all ones except the listed (lane, side, column) = value cells."""
        out = np.ones((max(c[0] for c in cells) + 1, 2, 6), np.int32)
        for lane, side, column, value in cells:out[lane, side, column] = value
        return out


def has(volatile, bit):
    return ((np.asarray(volatile).astype(np.uint64) & bit) != 0).tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HitOneRatioFourTests(StepHarness, unittest.TestCase):
    """Side 0 (faster) attacks, side 1 Splashes; the damage to side 1's active shows the crit. Every ratio-4 lane sets the
    16-way draw to the value that would crit at any [0,16) threshold when crit_third says no (0) and to 15 when it says
    yes, so a 5/16 (or any 16-way) reading fails."""

    def test_ratio_four_at_all_three_crit_third_values(self):
        stick = merge(ITEM(0, STICK), SPECIES_AT(0, FARFETCHD))
        lp = merge(ITEM(0, LUCKYPUNCH), SPECIES_AT(0, CHANSEY))
        lanes = [(SLASH, stick), (SLASH, stick), (SLASH, stick),        # 0-2 Stick Farfetch'd: third 0 / 1 / 2
                 (SLASH, FE()), (SLASH, FE()), (SLASH, FE()),           # 3-5 Focus Energy + high crit
                 (SLASH, lp), (SLASH, lp), (SLASH, lp),                 # 6-8 Lucky Punch Chansey
                 (SLASH, {}), (SLASH, {})]                              # 9-10 controls: ratio 2, roll 1 crits, roll 2 not
        third = np.ones((11, 2, 6), np.int32)
        for lane, value in ((0, 0), (1, 1), (2, 2), (3, 0), (4, 1), (5, 2), (6, 0), (7, 1), (8, 2), (9, 0), (10, 0)):
            third[lane, 0, 0] = value
        crit = [15, 0, 0, 15, 0, 0, 15, 0, 0, 1, 2]
        loss = self.loss(self.play(self.build(lanes), self.chance(11, crit=crit, third=third)))
        crit_loss, plain_loss = loss[9], loss[10]
        self.assertGreater(crit_loss, plain_loss)
        self.assertEqual([loss[k] for k in (0, 3, 6)], [crit_loss] * 3)
        self.assertEqual([loss[k] for k in (1, 2, 4, 5, 7, 8)], [plain_loss] * 6)

    def test_scope_lens_with_focus_energy_on_an_ordinary_move(self):
        held = merge(ITEM(0, SCOPELENS), FE())
        loss = self.loss(self.play(self.build([(TACKLE, held), (TACKLE, held), (TACKLE, held)]),
                                   self.chance(3, crit=[15, 0, 0], third=self.thirds((0, 0, 0, 0), (1, 0, 0, 1), (2, 0, 0, 2)))))
        self.assertGreater(loss[0], loss[1]);self.assertEqual(loss[1], loss[2])

    def test_lucky_punch_follows_the_current_species(self):
        """0-1 a Ditto transformed into Chansey holding Lucky Punch: ratio 4 (third 0 crits, third 1 does not, roll 0).
        2-3 a Chansey transformed into another species: ratio 2 (roll 1 crits, roll 2 does not, third 0 ignored).
        4-5 a non-Chansey holder: ratio 2 likewise."""
        ditto = merge(SPECIES_AT(0, DITTO), ITEM(0, LUCKYPUNCH), TRANSFORMED(0, CHANSEY))
        chansey_out = merge(SPECIES_AT(0, CHANSEY), ITEM(0, LUCKYPUNCH), TRANSFORMED(0, 1))
        other = ITEM(0, LUCKYPUNCH)
        lanes = [(SLASH, ditto), (SLASH, ditto), (SLASH, chansey_out), (SLASH, chansey_out), (SLASH, other), (SLASH, other)]
        third = self.thirds((0, 0, 0, 0), (1, 0, 0, 1), (2, 0, 0, 0), (3, 0, 0, 0), (4, 0, 0, 0), (5, 0, 0, 0))
        loss = self.loss(self.play(self.build(lanes), self.chance(6, crit=[15, 0, 1, 2, 1, 2], third=third)))
        self.assertGreater(loss[0], loss[1])
        self.assertGreater(loss[2], loss[3])
        self.assertGreater(loss[4], loss[5])

    def test_armor_vetoes_a_ratio_four_crit(self):
        stick = merge(ITEM(0, STICK), SPECIES_AT(0, FARFETCHD))
        loss = self.loss(self.play(self.build([(SLASH, stick), (SLASH, merge(stick, ARMOR))]),
                                   self.chance(2, crit=[15, 15], third=self.thirds((0, 0, 0, 0), (1, 0, 0, 0)))))
        self.assertGreater(loss[0], loss[1])

    def test_ratio_five_threshold_eight(self):
        held = merge(ITEM(0, STICK), SPECIES_AT(0, FARFETCHD), FE())
        loss = self.loss(self.play(self.build([(SLASH, held), (SLASH, held)]),
                                   self.chance(2, crit=[7, 8], third=np.zeros((2, 2, 6)))))
        self.assertGreater(loss[0], loss[1])

    def test_zero_power_moves_read_no_crit_coordinate(self):
        """Splash / Focus Energy / Haze: no damage, so no crit and no crit_third read: every crit_third value and every
        16-way draw give the same successor (crit_third_draws aside, which is saved only on a pause: none here)."""
        lanes = [(FOCUSENERGY, {}), (SPLASH, FE()), (HAZE, FE())]
        state = self.build(lanes)
        a = self.play(state, self.chance(3, crit=0, third=np.zeros((3, 2, 6))))
        b = self.play(state, self.chance(3, crit=15, third=np.full((3, 2, 6), 2)))
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HitTwoRatioFourTests(StepHarness, unittest.TestCase):
    """Bonemerang (two hits) with Focus Energy + Scope Lens: ratio 4 on both hits. Hit 1 reads crit_third[0][0], hit 2
    crit_third[0][1]; both 16-way draws (draws[0][4], effect[0][0]) are 0 throughout."""

    def test_each_hit_reads_its_own_column(self):
        held = merge(ITEM(0, SCOPELENS), FE())
        lanes = [(BONEMERANG, held)] * 6
        cells = []
        for lane, (h1, h2) in enumerate(((1, 1), (0, 1), (1, 0), (0, 0), (2, 2), (1, 2))):
            cells += [(lane, 0, 0, h1), (lane, 0, 1, h2)]
        loss = self.loss(self.play(self.build(lanes), self.chance(6, crit=0, effect0=0, third=self.thirds(*cells))))
        none, first, second, both = loss[:4]
        self.assertLess(none, first);self.assertEqual(first, second);self.assertLess(second, both)
        self.assertEqual(loss[4], none);self.assertEqual(loss[5], none)       # third 2 at either hit: no crit

    def test_hit_two_keeps_the_sixteen_way_column_below_ratio_four(self):
        loss = self.loss(self.play(self.build([(BONEMERANG, {}), (BONEMERANG, {})]),
                                   self.chance(2, crit=15, effect0=[0, 1], third=np.zeros((2, 2, 6)))))
        self.assertGreater(loss[0], loss[1])                                   # ratio 1: effect[0][0] < 1


# ---------------------------------------------------------------------------------------------------------------------
# W18 x W05 (wave-9 integration): the W05 loop's hits 1-5 use the same crit function.

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MultiHitCritStageTests(StepHarness, unittest.TestCase):
    """Arm Thrust (five hits, count sample 7) and Triple Kick (three hits, power 10 / 20 / 30). Hit h's 16-way crit draw is
    draws[0][4] (h 1), effect[0][0] (h 2), multihit[0][1 / 3 / 5] (h 3 / 4 / 5); its ratio-4 draw is crit_third[0][h-1]."""
    HELD = merge(ITEM(0, SCOPELENS), FE())                     # Arm Thrust, Triple Kick: ratio 1 + 1 + 2 = 4

    def run_lanes(self, move, edits, sixteen, third):
        """`sixteen` [n][5]: hits 1-5's 16-way crit draws; `third` [n][6]: side 0's crit_third row."""
        n = len(sixteen)
        rolls = np.asarray(sixteen, np.int32)
        mh = multihit_rows(n)
        for hit, column in LATER_CRIT_COLUMNS.items():mh[:, 0, column] = rolls[:, hit - 1]
        block = np.ones((n, 2, 6), np.int32);block[:, 0] = np.asarray(third, np.int32)
        lanes = [(move, e) for e in edits] if isinstance(edits, list) else [(move, edits)] * n
        return self.loss(self.play(self.build(lanes), self.chance(n, crit=rolls[:, 0], effect0=rolls[:, 1], third=block, mh=mh)))

    def one_hit(self):
        """(plain, crit) damage of one Arm Thrust hit, from the five-hit totals at ratio 1 (no holder operand)."""
        plain, crit = self.run_lanes(ARMTHRUST, {}, [[15] * 5, [0] * 5], [[1] * 6] * 2)
        self.assertEqual((plain % 5, crit % 5), (0, 0))
        self.assertGreater(crit, plain)
        return plain // 5, crit // 5

    def test_every_hit_reads_its_own_crit_third_column_at_ratio_four(self):
        """Lanes 0-4: only hit h's column is 0. Lane 5 none, 6 all, 7 all 2, 8 only column 5 (hit 6: no W05 row has it).
        The 16-way draws are 0 on lanes 0-5, 7, 8 (they would crit at every [0,16) threshold) and 15 on lane 6."""
        plain, crit = self.one_hit()
        third = np.ones((9, 6), np.int32)
        for h in range(5):third[h, h] = 0
        third[6], third[7], third[8, 5] = 0, 2, 0
        sixteen = np.zeros((9, 5), np.int32);sixteen[6] = 15
        loss = self.run_lanes(ARMTHRUST, self.HELD, sixteen, third)
        self.assertEqual(loss[:5], [4 * plain + crit] * 5)
        self.assertEqual(loss[5:], [5 * plain, 5 * crit, 5 * plain, 5 * plain])

    def test_every_hit_keeps_its_sixteen_way_threshold_at_the_other_ratios(self):
        """Ratio 1 / 2 (Scope Lens) / 3 (Focus Energy) / 5 (Focus Energy + Lucky Punch Chansey): at each hit alone, the draw
        threshold - 1 crits and threshold does not. crit_third is 0 throughout and is not read."""
        plain, crit = self.one_hit()
        punch = merge(ITEM(0, LUCKYPUNCH), SPECIES_AT(0, CHANSEY), FE())
        for edits, threshold in (({}, 1), (ITEM(0, SCOPELENS), 2), (FE(), 4), (punch, 8)):
            sixteen = np.full((10, 5), 15, np.int32)
            for h in range(5):
                sixteen[2 * h, h], sixteen[2 * h + 1, h] = threshold - 1, threshold
            with self.subTest(threshold=threshold):
                self.assertEqual(self.run_lanes(ARMTHRUST, edits, sixteen, np.zeros((10, 6), np.int32)),
                                 [4 * plain + crit, 5 * plain] * 5)

    def test_triple_kick_steps_its_power_under_each_hits_own_crit(self):
        """Power 10, 20, 30: a crit on hit h adds more for a later h, and the three single-hit additions sum to the
        all-crit total, so no hit reads another hit's column."""
        third = np.ones((5, 6), np.int32)
        for h in range(3):third[h, h] = 0
        third[4] = 0
        first, second, last, none, every = self.run_lanes(TRIPLEKICK, self.HELD, np.zeros((5, 5), np.int32), third)
        added = [first - none, second - none, last - none]
        self.assertTrue(0 < added[0] < added[1] < added[2], added)
        self.assertEqual(every - none, sum(added))

    def test_armor_vetoes_every_hit(self):
        plain, crit = self.one_hit()
        loss = self.run_lanes(ARMTHRUST, [self.HELD, merge(self.HELD, ARMOR)], np.zeros((2, 5), np.int32),
                              np.zeros((2, 6), np.int32))
        self.assertEqual(loss, [5 * crit, 5 * plain])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PursuitCritTests(StepHarness, unittest.TestCase):
    """Side 1 switches out (action 4); side 0's Pursuit intercepts with Focus Energy + Scope Lens (ratio 4 on Pursuit, a
    non-high-crit move): crit_third[0][0] decides, the 16-way draw (0) does not."""

    def test_interception_reads_the_full_ratio(self):
        held = merge(ITEM(0, SCOPELENS), FE())
        lanes = [(PURSUIT, held), (PURSUIT, held), (PURSUIT, {}), (PURSUIT, {})]
        third = self.thirds((0, 0, 0, 0), (1, 0, 0, 1), (2, 0, 0, 1), (3, 0, 0, 0))
        s = self.play(self.build(lanes), self.chance(4, crit=[0, 0, 0, 1], third=third),
                      actions=[[0, 4]] * 4)
        loss = self.loss(s)                                                    # the outgoing mon (slot 0)
        self.assertGreater(loss[0], loss[1])
        self.assertGreater(loss[2], loss[3])                                   # ratio 1 controls: roll 0 crits, 1 not
        self.assertEqual(loss[0], loss[2]);self.assertEqual(loss[1], loss[3])

    def test_the_interception_crit_is_computed_once(self):
        source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        self.assertEqual(source.count('intercepts.intercept_critical('), 1)
        self.assertIn('critical=_pursuit_crit)', source)
        self.assertIn('_sp_crit=_pursuit_crit', source)
        self.assertIn('_lw_crit=_pursuit_crit', source)
        pursuit = (ROOT / 'gpu_engine' / 'pursuit.py').read_text(encoding='utf-8')
        self.assertNotIn('None if table.critical', pursuit)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FocusEnergyLifecycleTests(StepHarness, unittest.TestCase):
    def test_use_repeat_and_control(self):
        """0 Focus Energy: bit 9 set, one PP. 1 already set: fails, the bit stays, one PP. 2 Splash: no bit."""
        s = self.play(self.build([(FOCUSENERGY, {}), (FOCUSENERGY, FE()), (SPLASH, {})]), self.chance(3))
        self.assertEqual(has(np.asarray(s.volatile)[:, 0, 0], FOCUS_ENERGY), [True, True, False])
        self.assertEqual(np.asarray(s.pp)[:2, 0, 0, 0].tolist(), [9, 9])

    def test_haze_keeps_it(self):
        """Gen 3 Haze clears boosts only (data/mods/gen3/moves.ts:339-347)."""
        s = self.play(self.build([(SPLASH, merge(FE(), FOE(HAZE), {'boosts': [((0, 0, 0), 2)]}))]), self.chance(1))
        self.assertEqual(int(np.asarray(s.boosts)[0, 0, 0, 0]), 0)
        self.assertTrue(has(np.asarray(s.volatile)[:, 0, 0], FOCUS_ENERGY)[0])

    def test_departure_and_faint_clear_it(self):
        """0 the holder switches out (action 4): its slot's bit is gone. 1 a 1-HP holder on side 1 is KO'd by Tackle:
        cleared. 2 control: a surviving side-1 holder keeps it."""
        lanes = [(SPLASH, FE()), (TACKLE, merge(FE(1), HP(1, 1))), (SPLASH, FE(1))]
        s = self.play(self.build(lanes), self.chance(3), actions=[[4, 0], [0, 0], [0, 0]])
        self.assertFalse(has(np.asarray(s.volatile)[:, 0, 0], FOCUS_ENERGY)[0])
        self.assertEqual(has(np.asarray(s.volatile)[:, 1, 0], FOCUS_ENERGY)[1:], [False, True])

    def test_baton_pass_copies_it(self):
        from gpu_engine import baton
        from gpu_engine.state import FOCUS_ENERGY as BIT
        self.assertEqual(BIT, FOCUS_ENERGY)
        self.assertEqual(baton.FOCUS_ENERGY_BATON_COPY, FOCUS_ENERGY)
        self.assertTrue(baton.BATON_VOLATILE_COPY & FOCUS_ENERGY)
        chance = self.chance(1)
        paused = self.play(self.build([(BATONPASS, FE())]), chance)
        self.assertTrue(bool(np.asarray(paused.pending_residual)[0]))
        resumed = self.play(paused, chance, actions=[[4, 0]])
        self.assertEqual(int(np.asarray(resumed.active)[0, 0]), 1)
        self.assertTrue(has(np.asarray(resumed.volatile)[:, 0, 1], FOCUS_ENERGY)[0])
        self.assertEqual(int(np.asarray(resumed.volatile)[0, 0, 0]), 0)

    def test_x20_no_same_turn_draw_in_both_speed_orders(self):
        """X20: Focus Energy gives its user no second action this turn. Side 0 uses it, side 1 Slashes (ratio 2, roll 2: no
        crit) with side 0 faster (lanes 0-1) and slower (lanes 2-3); crit_third 0 or 2 everywhere gives the same successor,
        and side 0's bit is set in every lane."""
        lanes = [(FOCUSENERGY, FOE(SLASH)), (FOCUSENERGY, FOE(SLASH)),
                 (FOCUSENERGY, merge(FOE(SLASH), SLOW_SIDE0)), (FOCUSENERGY, merge(FOE(SLASH), SLOW_SIDE0))]
        state = self.build(lanes)
        a = self.play(state, self.chance(4, crit=2, third=np.zeros((4, 2, 6))))
        b = self.play(state, self.chance(4, crit=2, third=np.full((4, 2, 6), 2)))
        self.assertEqual(has(np.asarray(a.volatile)[:, 0, 0], FOCUS_ENERGY), [True] * 4)
        np.testing.assert_array_equal(np.asarray(a.hp), np.asarray(b.hp))
        self.assertEqual(len(set(self.loss(a, side=0))), 1)
        for module in ('chance_consumers', 'phase_d_chance'):
            text = (ROOT / 'gpu_engine' / f'{module}.py').read_text(encoding='utf-8')
            with self.subTest(module=module):
                self.assertIn('SAME_TURN_DECLARATIONS', text)
                self.assertIn('"focusenergy"', text)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspendedRatioFourTests(StepHarness, unittest.TestCase):
    """Side 0 (faster) Baton Passes; side 1 (Focus Energy, Slash: ratio 4) stays queued and the turn pauses, saving the
    step's crit_third input. Resuming (fresh input = the complement), side 0 passes to slot 1 and the queued Slash hits
    the recipient: the SAVED crit_third[1][0] decides (16-way draw 0 throughout)."""
    BASE = merge(FE(1), FOE(SLASH))
    A = np.ones((3, 2, 6), np.int32)
    A[0, 1, 0], A[1, 1, 0], A[2, 1, 0] = 0, 1, 0
    PAUSED = np.asarray([True, True, False])[:, None, None]

    def lanes(self, recipient_hp=320, live_hp=320):
        """`live_hp`: HP, max HP and HP stat of lane 2's active, which side 1 Slashes on EVERY step (it is never paused)."""
        base = merge(self.BASE, {'hp': [((0, 1), recipient_hp)]})
        live = merge(base, {'hp': [((0, 0), live_hp)], 'max_hp': [((0, 0), live_hp)], 'stats': [((0, 0, 0), live_hp)]})
        return [(BATONPASS, base), (BATONPASS, base), (SPLASH, live)]

    def test_the_resumed_queued_actor_reads_the_saved_copy(self):
        import jax.numpy as j
        paused = self.play(self.build(self.lanes()), self.chance(3, crit=0, third=self.A))
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True, True, False])
        self.assertEqual(np.asarray(paused.crit_third_draws).dtype, np.int32)
        np.testing.assert_array_equal(np.asarray(paused.crit_third_draws), np.where(self.PAUSED, self.A, 0))
        actions = [[4, 0], [4, 0], [0, 0]]
        resumed = self.play(paused, self.chance(3, crit=0, third=2 - self.A), actions=actions)
        loss = self.loss(resumed, side=0, mon=1)[:2]
        self.assertGreater(loss[0], loss[1])
        np.testing.assert_array_equal(np.asarray(resumed.crit_third_draws), np.zeros((3, 2, 6), np.int32))
        # Negative control: swap the saved copies between the two paused lanes; the outcomes swap.
        swapped = paused._replace(crit_third_draws=j.asarray(np.asarray(paused.crit_third_draws)[[1, 0, 2]]))
        flipped = self.play(swapped, self.chance(3, crit=0, third=self.A), actions=actions)
        self.assertEqual(self.loss(flipped, side=0, mon=1)[:2], loss[::-1])

    def test_a_repeated_pause_keeps_the_original_block(self):
        """The recipient has 1 HP: the queued Slash KOs it, a replacement request inside the same suspended turn (pause 2).
        The saved block must still be A, not resume 1's fresh input; resume 2 completes the turn and zeroes it.
        Lane 2 plays three ordinary turns meanwhile and takes three Slashes (a crit, then two plain: 180 + 90 + 90 = 360),
        so it has 640 HP: at 320 the third one KOs it, which is a lawful replacement pause of its own."""
        first = self.play(self.build(self.lanes(recipient_hp=1, live_hp=640)), self.chance(3, crit=0, third=self.A))
        np.testing.assert_array_equal(np.asarray(first.crit_third_draws), np.where(self.PAUSED, self.A, 0))
        second = self.play(first, self.chance(3, crit=0, third=2 - self.A), actions=[[4, 0], [4, 0], [0, 0]])
        self.assertEqual(np.asarray(second.pending_residual).tolist(), [True, True, False])
        self.assertEqual(np.asarray(second.replacement_count).tolist()[:2], [1, 1])
        np.testing.assert_array_equal(np.asarray(second.crit_third_draws), np.where(self.PAUSED, self.A, 0))
        third = self.play(second, self.chance(3, crit=0, third=2 - self.A), actions=[[5, 0], [5, 0], [0, 0]])
        live_hp = int(np.asarray(third.hp)[2, 0, 0])
        self.assertTrue(0 < live_hp < 320, live_hp)      # lane 2 took all three Slashes (over 320 damage) and stands
        self.assertEqual(np.asarray(third.pending_residual).tolist(), [False] * 3)
        np.testing.assert_array_equal(np.asarray(third.crit_third_draws), np.zeros((3, 2, 6), np.int32))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MixedSuspendedStreamsTests(StepHarness, unittest.TestCase):
    """WIRE-RULINGS Waves item 5, W18 x W05: a batch mixing two suspended lanes and a live lane, whose queued actor is a
    ratio-4 Arm Thrust (Focus Energy + Scope Lens on side 1). It reads BOTH saved streams on resumption: the hit count from
    multihit_draws and each hit's crit from crit_third_draws. The fresh values differ from the saved ones in every
    crit_third cell and in the count (saved sample 7: five hits; fresh sample 0: two)."""
    BASE = merge(FE(1), ITEM(1, SCOPELENS), FOE(ARMTHRUST))
    PAUSED = np.asarray([True, True, False])[:, None, None]
    SAVED_THIRD = np.asarray([[[2] * 6, [0, 1, 0, 1, 0, 2]], [[2] * 6, [1, 0, 1, 0, 1, 2]], [[2] * 6, [0, 1, 0, 1, 0, 2]]],
                             np.int32)
    FRESH_THIRD = (SAVED_THIRD + 1) % 3
    ACTIONS = [[4, 0], [4, 0], [0, 0]]

    def lanes(self, recipient_hp=320):
        base = merge(self.BASE, {'hp': [((0, 1), recipient_hp)]})
        return [(BATONPASS, base), (BATONPASS, base), (SPLASH, base)]

    def saved(self):
        return self.chance(3, crit=0, effect0=0, third=self.SAVED_THIRD, mh=multihit_rows(3, crits=0, count=7))

    def fresh(self):
        return self.chance(3, crit=15, effect0=15, third=self.FRESH_THIRD, mh=multihit_rows(3, crits=15, count=0))

    def assert_saved(self, state):
        self.assertEqual(np.asarray(state.pending_residual).tolist(), [True, True, False])
        np.testing.assert_array_equal(np.asarray(state.crit_third_draws), np.where(self.PAUSED, self.SAVED_THIRD, 0))
        np.testing.assert_array_equal(np.asarray(state.multihit_draws),
                                      np.where(self.PAUSED, multihit_rows(3, crits=0, count=7), 0))

    def test_the_resumed_loop_replays_both_saved_streams(self):
        import jax.numpy as j
        # One hit's damage, from a turn that is not suspended: side 1 Arm Thrusts slot 0, every crit_third 1 / every 0.
        live = self.build([(SPLASH, self.BASE)] * 2)
        block = np.ones((2, 2, 6), np.int32);block[1] = 0
        plain, crit = (v // 5 for v in self.loss(self.play(live, self.chance(2, third=block)), side=0))
        self.assertGreater(crit, plain)
        paused = self.play(self.build(self.lanes()), self.saved())
        self.assert_saved(paused)
        resumed = self.play(paused, self.fresh(), actions=self.ACTIONS)
        self.assertEqual(self.loss(resumed, side=0, mon=1)[:2], [3 * crit + 2 * plain, 2 * crit + 3 * plain])
        np.testing.assert_array_equal(np.asarray(resumed.crit_third_draws), 0)
        np.testing.assert_array_equal(np.asarray(resumed.multihit_draws), 0)
        # Negative control: with the FRESH block written into the saved crit_third copy the outcome is the fresh one
        # (no cell 0 on lane 0's hits 1, 3, 5 or 2, 4: saved 0 -> 1, 1 -> 2, 2 -> 0).
        mutated = paused._replace(crit_third_draws=j.asarray(np.where(self.PAUSED, self.FRESH_THIRD, 0), j.int32))
        self.assertEqual(self.loss(self.play(mutated, self.fresh(), actions=self.ACTIONS), side=0, mon=1)[:2],
                         [5 * plain, 5 * plain])

    def test_a_repeated_pause_keeps_both_original_blocks(self):
        """A 1-HP recipient falls to hit 1, which stops the loop and requests a second replacement in the same turn."""
        first = self.play(self.build(self.lanes(recipient_hp=1)), self.saved())
        self.assert_saved(first)
        second = self.play(first, self.fresh(), actions=self.ACTIONS)
        self.assertEqual(np.asarray(second.hp)[:2, 0, 1].tolist(), [0, 0])
        self.assert_saved(second)
        third = self.play(second, self.fresh(), actions=[[5, 0], [5, 0], [0, 0]])
        self.assertEqual(np.asarray(third.pending_residual).tolist(), [False] * 3)
        np.testing.assert_array_equal(np.asarray(third.crit_third_draws), 0)
        np.testing.assert_array_equal(np.asarray(third.multihit_draws), 0)


# ---------------------------------------------------------------------------------------------------------------------
# W18 x W22 (wave-9 integration).

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MetalPowderDittoCritTests(StepHarness, unittest.TestCase):
    def test_metal_powder_ditto(self):
        """The attacker is a Ditto transformed into Chansey holding Lucky Punch (Slash: ratio 4 by its TRANSFORMED species);
        the target a Ditto, untransformed (Metal Powder applies) or transformed (it does not), with and without the item.
        crit_third decides the crit on all of them, and the item changes the damage only on the untransformed target."""
        user = merge(SPECIES_AT(0, DITTO), ITEM(0, LUCKYPUNCH), TRANSFORMED(0, CHANSEY))
        target = merge(user, SPECIES_AT(1, DITTO))
        powder = merge(target, ITEM(1, METALPOWDER))
        kinds = (target, powder, merge(target, TRANSFORMED(1, 1)), merge(powder, TRANSFORMED(1, 1)))
        lanes = [(SLASH, e) for e in kinds] * 2
        third = np.ones((8, 2, 6), np.int32);third[:4, 0, 0] = 0
        loss = self.loss(self.play(self.build(lanes), self.chance(8, crit=[15] * 4 + [0] * 4, third=third)))
        for k in range(4):
            self.assertGreater(loss[k], loss[k + 4], k)
        for base in (0, 4):
            with self.subTest(crit=base == 0):
                self.assertLess(loss[base + 1], loss[base])
                self.assertEqual(loss[base + 2:base + 4], [loss[base]] * 2)


# ---------------------------------------------------------------------------------------------------------------------
# The stream.

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StreamTests(unittest.TestCase):
    OTHER_SALTS = (271828, 1618033, 1414213, 314159, 1732050, 2236067, 2449489, 2828427, 3872983, 2645751)

    def test_distinct_salt_and_its_mirrors(self):
        from gpu_engine import critical, fidelity, multihit, v2e_regress
        self.assertEqual(critical.CRIT_THIRD_SALT, 3605551)
        self.assertEqual(multihit.MULTIHIT_SALT, self.OTHER_SALTS[-1])
        self.assertNotIn(critical.CRIT_THIRD_SALT, self.OTHER_SALTS)
        self.assertFalse(982451653 <= critical.CRIT_THIRD_SALT < 982451653 + 64)
        self.assertEqual((fidelity.CRIT_THIRD_SALT, fidelity.CRIT_THIRD_HITS, fidelity.CRIT_THIRD_BOUND), (3605551, 6, 3))
        self.assertEqual((v2e_regress.CRIT_THIRD_SALT, v2e_regress.CRIT_THIRD_HITS, v2e_regress.CRIT_THIRD_BOUND),
                         (3605551, 6, 3))
        self.assertIn('crit_third_integrity_failures', v2e_regress.INTEGRITY_COUNTERS)

    def test_sampler_matches_an_independent_derivation(self):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        state = empty_state(4, seed=1313)
        sampled = np.asarray(transition.sample_chance_inputs(state).crit_third)
        split = jax.vmap(lambda k: jax.random.split(k, 2))(state.keys)[:, 1]
        want = np.stack([np.asarray(jax.random.randint(jax.random.fold_in(k, 3605551), (2, 6), 0, 3)) for k in split])
        self.assertEqual(sampled.shape, (4, 2, 6))
        np.testing.assert_array_equal(sampled, want)
        self.assertTrue(((sampled >= 0) & (sampled < 3)).all())

    def test_earlier_streams_are_unchanged(self):
        """Appending crit_third (its own fold_in) moves no earlier stream: the predecessor reference W13 pinned still
        matches every field it covers, and W05's multihit stream equals its own module's derivation."""
        import jax
        import test_gpu_engine_gen3_w13 as w13
        import jax.numpy as j
        from gpu_engine import multihit, transition
        from gpu_engine.state import empty_state
        ref = w13.PREDECESSOR_STREAM_REFERENCE
        state = empty_state(4, seed=1313)
        state = state._replace(replacement_count=j.arange(4, dtype=state.replacement_count.dtype))
        sampled = transition.sample_chance_inputs(state)
        for field in w13.PREDECESSOR_STREAM_FIELDS:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(sampled, field)),
                                              np.asarray(ref[field]).astype(np.asarray(getattr(sampled, field)).dtype))
        split = jax.vmap(lambda k: jax.random.split(k, 2))(state.keys)[:, 1]
        np.testing.assert_array_equal(np.asarray(sampled.multihit), np.asarray(multihit.multihit_chance(split)))

    # The literal crit_third sample ([2,2,6] nested lists: empty_state(2, seed=1313), replacement_count 0 and 1), as measured
    # at the integrated wave-9 head (x86_64) and installed verbatim from that receipt; never computed by the author. The
    # test FAILS if it is None and prints the value to review.
    CRIT_THIRD_REFERENCE = [[[1, 0, 2, 0, 2, 2], [0, 2, 0, 0, 0, 0]], [[0, 1, 2, 2, 1, 0], [0, 2, 2, 1, 1, 1]]]

    def test_exact_reference_sample(self):
        import jax.numpy as j
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        state = empty_state(2, seed=1313)
        state = state._replace(replacement_count=j.arange(2, dtype=state.replacement_count.dtype))
        got = np.asarray(transition.sample_chance_inputs(state).crit_third).tolist()
        if self.CRIT_THIRD_REFERENCE is None:
            self.fail(f'REFERENCE NEEDED: CRIT_THIRD_REFERENCE is not installed; this tree samples {got}')
        self.assertEqual(got, self.CRIT_THIRD_REFERENCE)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StreamStepTests(StepHarness, unittest.TestCase):
    def test_none_equals_the_sampled_value(self):
        state = self.build([(SLASH, merge(ITEM(0, STICK), SPECIES_AT(0, FARFETCHD)))] * 4)
        sampled = np.asarray(self.t.sample_chance_inputs(state).crit_third)
        a = self.play(state, self.chance(4, crit=0, third=sampled))
        b = self.play(state, self.chance(4, crit=0)._replace(crit_third=None))
        np.testing.assert_array_equal(np.asarray(a.hp), np.asarray(b.hp))


# ---------------------------------------------------------------------------------------------------------------------
# Admission.

class AdmissionTests(unittest.TestCase):
    def test_fragment(self):
        doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'f_crit.json').read_text(encoding='utf-8'))
        self.assertEqual(doc['batch'], 'W18')
        self.assertEqual([e['id'] for e in doc['moves']], ['focusenergy'])
        self.assertEqual(sorted(e['id'] for e in doc['items']), ['luckypunch', 'scopelens'])
        self.assertEqual(sorted(doc['retires']), ['B00:stick', 'B00:trick'])
        rule = doc['conditional'][0]
        self.assertEqual((rule['id'], rule['kind']), ('focusenergy', 'move'))
        self.assertEqual(set(rule['invalid_with']['moves']), {'metronome', 'sleeptalk', 'snatch'})

    def test_loaded_list(self):
        from gpu_engine import ported
        plist = ported.load()
        self.assertIn('focusenergy', plist.moves)
        self.assertIn('scopelens', plist.items)
        self.assertIn('luckypunch', plist.items)
        self.assertIn(('B00', 'stick'), set(plist.retired))
        self.assertIn(('B00', 'trick'), set(plist.retired))

    def test_proof_families(self):
        doc = json.loads((ROOT / 'gpu_engine' / 'proof_families.json').read_text(encoding='utf-8'))
        for fid in ('SG-focusenergy', 'I-scopelens', 'I-luckypunch'):
            with self.subTest(family=fid):
                self.assertEqual((doc['families'][fid]['status'], doc['families'][fid]['wire_batch']), ('TODAY', None))
        reproofs = doc['families']['I-stick']['spec']['conditional_reproofs']
        self.assertEqual([r['wire_batch'] for r in reproofs], ['W18'])

    def test_move_proof_maps_focus_energy(self):
        from gpu_engine import move_proof_contract as mc
        self.assertIn('focusenergy', mc.MAPPED_VOLATILES)

    @unittest.skipUnless(HAS_JAX, 'requires JAX (gpu_engine.critical)')
    def test_damage_calc_high_crit_list(self):
        sys.path.insert(0, str(ROOT / 'src'))
        from pokezero import damage_calc as dc
        from gpu_engine import critical
        self.assertEqual(dc.HIGH_CRIT, critical.HIGH_CRIT)


if __name__ == '__main__':
    unittest.main()
