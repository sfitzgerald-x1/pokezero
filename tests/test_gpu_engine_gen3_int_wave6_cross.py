"""Gen 3 wave 6: cross tests between batches, through the real step.

- W07 x W15: Magnitude against Dig (hit through and doubled at the final stage at every power band), Fly, Bounce, Dive and
  the three charges that are not semi-invulnerable;
- W07 x W05: a multi-hit move against a two-turn holder (one Invulnerability miss stops the whole loop), and a multi-hit KO;
- W07 x W19: the residual 10/4 berry on the charge turn, on an aborted release, and a flavour-berry confusion whose self-hit
  aborts the next turn's release;
- W19 x W23 (WIRE-RULINGS "Same-wave cross tests" item 8): Rain Dish at 10/3, then the half-HP berry at 10/4 reads the
  healed HP.

Harness: tests/test_gpu_engine_gen3_w07.py's (every stat 200, HP 320, level 100, both Normal, side 0 faster at Speed 301
uses its slot-0 move, side 1 Splash unless stated, no crit, maximum roll, a neutral type chart), with one vocabulary for the
four batches and every chance stream explicit. Hand numbers: a neutral hit without STAB is floor(42 * power / 50) + 2.

Simulator (Showdown 24c80eef, Gen 3 view): Magnitude data/moves.ts:10897-10940; Dig onInvulnerability / onSourceModifyDamage
data/moves.ts:3617, :3622-3626; the Invulnerability event before the hit loop data/mods/gen3/scripts.ts:322-327;
twoturnmove's onMoveAborted data/conditions.ts:320-322; Rain Dish data/mods/gen3/abilities.ts:189-199; the berries
data/mods/gen3/items.ts (residual 10/4).

Nothing in this file has been run by its author (written without a shell).
"""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# Modules only (never TestCase classes), so the batches' own tests are not re-collected here.
import test_gpu_engine_gen3_w05 as w05  # noqa: E402
import test_gpu_engine_gen3_w07 as w07  # noqa: E402
import test_gpu_engine_gen3_w19 as w19  # noqa: E402

HAS_JAX = bool(importlib.util.find_spec('jax'))
MULTI = ('armthrust', 'barrage', 'doublekick', 'triplekick', 'twineedle')
MOVES = [*w07.MOVES, 'magnitude', *MULTI]
MAGNITUDE, ARMTHRUST, BARRAGE, DOUBLEKICK, TRIPLEKICK, TWINEEDLE = range(len(w07.MOVES), len(MOVES))
SPLASH, FLY, DIG, DIVE, BOUNCE, SKULLBASH, RAZORWIND, SKYATTACK, TWISTER = (
    w07.SPLASH, w07.FLY, w07.DIG, w07.DIVE, w07.BOUNCE, w07.SKULLBASH, w07.RAZORWIND, w07.SKYATTACK, w07.TWISTER)
ABILITIES = ['_none', 'thickfat', 'raindish', 'airlock']
RAINDISH, AIRLOCK = 2, 3
RAIN = 1                                             # gpu_engine/weather.py:12
SEMI_INVULNERABLE = (FLY, DIG, DIVE, BOUNCE)
merge, charging, FOE, FASTER_FOE = w07.merge, w07.charging, w07.FOE, w07.FASTER_FOE
HP, ITEM, NATURE, ABILITY, EQUAL_SPEED = w19.HP, w19.ITEM, w19.NATURE, w19.ABILITY, w19.EQUAL_SPEED
IN_RAIN = {'weather': [((), RAIN)]}                  # counter 0: permanent

# (random_power draw, its Magnitude power, one neutral hit, the same hit doubled at the final stage): both ends of every
# band of i = v % 100 (data/moves.ts:10907-10931), and two draws at or above 100 (the stream's bound is 30300).
BANDS = ((0, 10, 10, 20), (4, 10, 10, 20), (5, 30, 27, 54), (14, 30, 27, 54), (15, 50, 44, 88), (34, 50, 44, 88),
         (35, 70, 60, 120), (64, 70, 60, 120), (65, 90, 77, 154), (84, 90, 77, 154), (85, 110, 94, 188),
         (94, 110, 94, 188), (95, 150, 128, 256), (99, 150, 128, 256), (104, 10, 10, 20), (30299, 150, 128, 256))


def metadata():
    """W07's rows, Magnitude (W15's row) and five multi-hit rows (W05's), W19's items and natures, Rain Dish and Air Lock."""
    meta = w07.metadata()
    multi = w05.transition_metadata()['moves']
    ground = w07.GROUND
    magnitude = dict(id='magnitude', base_power=0, type=ground, source_type=w07.TYPES[ground].title(), category='Physical',
                     pp=30, accuracy=100, priority=0, flags={'protect': 1, 'mirror': 1, 'nonsky': 1, 'metronome': 1})
    meta['moves'] = [*meta['moves'], magnitude, *(multi[w05.MOVES.index(name)] for name in MULTI)]
    meta['vocabulary'].update(moves=list(MOVES), abilities=list(ABILITIES), items=list(w19.T_ITEMS), natures=list(w19.NATURES))
    return meta


class Harness(w07.Harness):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.meta = metadata()
        cls.table = cls.t.tables_from_metadata(cls.meta)

    def streams(self, n, *, power=0, pick=0, confusion=0, foe_secondary=99, ability_tie=0, heal_tie=0, twineedle=99):
        """W07's block with every appended stream explicit. Per lane (an int or a list): `power` side 1's random_power draw
        (side 0's is always 50, the 70 BP band, so a read of the wrong side shows in every other band), `pick` side 0's item_pick,
        `confusion` side 0's confusion roll (a self-hit iff >= 50), the 10/3 and 10/4 equal-Speed ties, `twineedle` side 1's
        second-hit poison roll. Hit 2 takes the maximum roll and no crit, as hits 1 and 3-5 do."""
        import jax.numpy as j
        lane = lambda value: np.broadcast_to(np.asarray(value, np.int32), (n,))
        base = self.chances(n, foe_secondary=foe_secondary)
        draws = np.array(base.draws)
        draws[:, 0, 3], draws[:, 1, 0], draws[:, 0, 9] = lane(confusion), lane(ability_tie), lane(heal_tie)
        effect = np.zeros((n, 2, 5), np.int32);effect[:, :, :2] = 15
        random_power = np.full((n, 2), 50, np.int32);random_power[:, 1] = lane(power)
        item_pick = np.zeros((n, 2), np.int32);item_pick[:, 0] = lane(pick)
        return base._replace(draws=j.asarray(draws), effect=j.asarray(effect), shed_skin=j.zeros((n, 2), j.int32),
                             random_power=j.asarray(random_power), residual_ties=j.zeros((n, 8), j.int32),
                             multihit=j.asarray(w05.multihit_rows(n, {11: twineedle}, side=1)), item_pick=j.asarray(item_pick))

    def charge(self, s, side=0):
        return list(zip(self.at(s, 'charge_move', side).tolist(), self.at(s, 'charge_counter', side).tolist()))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MagnitudeAgainstTwoTurnTests(Harness, unittest.TestCase):
    """W07 x W15. Side 0 (faster) charges, side 1 then uses Magnitude."""

    def test_every_band_is_doubled_against_dig(self):
        """The drawn power is resolved first and Dig's x2 is the final stage: 10 BP doubled is 20, where a 20 BP hit would
        deal 18. The draw read is the executing side's (side 0's column holds 50, the 70 BP band)."""
        self.assertEqual((self.hit(10, True, final=(2, 1)), self.hit(20, True)), (20, 18))
        for _, power, plain, doubled in BANDS:
            self.assertEqual((self.hit(power, True), self.hit(power, True, final=(2, 1))), (plain, doubled))
        n = len(BANDS)
        lanes = [(DIG, FOE(MAGNITUDE))] * n + [(SPLASH, FOE(MAGNITUDE))] * n
        s = self.play(self.build(lanes), self.streams(2 * n, power=[row[0] for row in BANDS] * 2))
        got = (320 - self.at(s, 'hp', 0)).tolist()
        self.assertEqual(got[:n], [row[3] for row in BANDS])
        self.assertEqual(got[n:], [row[2] for row in BANDS])                          # control: no charge
        self.assertEqual(self.charge(s), [(DIG, 1)] * n + [(0, 0)] * n)              # the hit leaves the charge
        self.assertEqual(np.asarray(s.pp)[:, 1, 0, 0].tolist(), [9] * (2 * n))

    def test_the_other_holders(self):
        """Power 50 (draw 20): Fly, Bounce and Dive are missed; Razor Wind and Sky Attack are hit undoubled (44), Skull Bash
        undoubled against its charge turn's Def +1 (floor(42 * 50 * 200 / 300 / 50) + 2 = 30)."""
        holders = (FLY, BOUNCE, DIVE, RAZORWIND, SKYATTACK, SKULLBASH)
        s = self.play(self.build([(own, FOE(MAGNITUDE)) for own in holders]), self.streams(len(holders), power=20))
        self.assertEqual((320 - self.at(s, 'hp', 0)).tolist(), [0, 0, 0, 44, 44, 30])
        self.assertEqual(self.charge(s), [(own, 1) for own in holders])
        self.assertEqual(np.asarray(s.pp)[:, 1, 0, 0].tolist(), [9] * len(holders))   # a miss spends the PP too

    def test_a_faster_magnitude_on_the_release_turn_is_doubled_and_the_release_still_hits(self):
        """Lane 0: Dig is held from last turn and the faster foe moves first, so it still meets the charge. Lane 1: the
        slower foe moves after the release, when no charge is left. Dig's release: floor(42 * 60 / 50) + 2 = 52."""
        lanes = [(DIG, merge(charging(DIG), FASTER_FOE, FOE(MAGNITUDE))), (DIG, merge(charging(DIG), FOE(MAGNITUDE)))]
        s = self.play(self.build(lanes), self.streams(2, power=20))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [320 - 88, 320 - 44])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320 - 52] * 2)
        self.assertEqual(self.charge(s), [(0, 0)] * 2)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MultiHitAgainstTwoTurnTests(Harness, unittest.TestCase):
    """W07 x W05. No multi-hit move is on a hit-through list, and the Invulnerability event precedes the hit loop."""

    def test_no_hit_of_the_loop_reaches_a_semi_invulnerable_holder(self):
        """Every poison roll passes (Twineedle), so a hit that ran would show in HP or status."""
        rows = [(own, foe) for own in SEMI_INVULNERABLE for foe in (ARMTHRUST, BARRAGE, DOUBLEKICK, TRIPLEKICK, TWINEEDLE)]
        s = self.play(self.build([(own, FOE(foe)) for own, foe in rows]),
                      self.streams(len(rows), foe_secondary=0, twineedle=0))
        for lane, (own, foe) in enumerate(rows):
            with self.subTest(holder=MOVES[own], move=MOVES[foe]):
                self.assertEqual((int(self.at(s, 'hp', 0)[lane]), int(self.at(s, 'status', 0)[lane])), (320, self.m.NONE))
        self.assertEqual(self.charge(s), [(own, 1) for own, _ in rows])
        self.assertEqual(np.asarray(s.pp)[:, 1, 0, 0].tolist(), [9] * len(rows))

    def test_the_other_charges_take_every_hit(self):
        """Controls. Arm Thrust, five hits: 14 each against Razor Wind (70), 10 each against Skull Bash's Def +1 (50).
        Twineedle poisons a Razor Wind holder."""
        lanes = [(RAZORWIND, FOE(ARMTHRUST)), (SKULLBASH, FOE(ARMTHRUST)), (RAZORWIND, FOE(TWINEEDLE))]
        s = self.play(self.build(lanes), self.streams(3, foe_secondary=[99, 99, 0]))
        self.assertEqual((320 - self.at(s, 'hp', 0)).tolist()[:2], [70, 50])
        self.assertEqual(self.at(s, 'status', 0).tolist(), [self.m.NONE, self.m.NONE, self.m.PSN])
        self.assertEqual(self.charge(s), [(RAZORWIND, 1), (SKULLBASH, 1), (RAZORWIND, 1)])

    def test_a_ko_inside_the_loop_clears_the_charge(self):
        """The faster Arm Thrust (14 a hit) KOs a 30-HP Skull Bash holder on hit 3, before its release."""
        s = self.play(self.build([(SKULLBASH, merge(charging(SKULLBASH), FASTER_FOE, FOE(ARMTHRUST), HP(0, 30)))]),
                      self.streams(1))
        self.assertEqual((self.at(s, 'hp', 0).tolist(), self.at(s, 'hp', 1).tolist()), ([0], [320]))
        self.assertEqual(self.charge(s), [(0, 0)])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BerryOnATwoTurnHolderTests(Harness, unittest.TestCase):
    """W07 x W19."""

    def test_the_berry_is_eaten_on_the_charge_turn_and_the_move_still_releases(self):
        """At 160 / 320: Sitrus 30, Figy 40 (a neutral nature). Lane 3 also has Rain Dish in rain (W23): 140 -> 160 -> Oran
        170. The charge stays, and the next turn releases (Dig 52, Fly 60 = floor(42 * 70 / 50) + 2)."""
        hardy = NATURE(0, 'hardy')
        lanes = [(DIG, merge(hardy, HP(0, 160), ITEM(0, w19.SITRUS))), (FLY, merge(hardy, HP(0, 160), ITEM(0, w19.SITRUS))),
                 (DIG, merge(hardy, HP(0, 160), ITEM(0, w19.FIGY))),
                 (DIG, merge(hardy, HP(0, 140), ITEM(0, w19.ORAN), ABILITY(0, RAINDISH), IN_RAIN))]
        s = self.play(self.build(lanes), self.streams(4))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [190, 190, 200, 170])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0] * 4)
        self.assertEqual(self.charge(s), [(DIG, 1), (FLY, 1), (DIG, 1), (DIG, 1)])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320] * 4)
        s = self.play(s, self.streams(4))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320 - 52, 320 - 60, 320 - 52, 320 - 52])
        self.assertEqual(self.charge(s), [(0, 0)] * 4)

    def test_a_disliked_berrys_confusion_can_abort_the_release(self):
        """Modest dislikes Figy: the charge turn's residual starts confusion (2 + 3 % 4 = 5). Next turn the counter falls to
        4 and roll 50 hits the holder itself (40 BP typeless: 35), which clears the charge; roll 49 releases Dig."""
        lanes = [(DIG, merge(NATURE(0, 'modest'), HP(0, 160), ITEM(0, w19.FIGY)))] * 2
        s = self.play(self.build(lanes), self.streams(2, pick=3))
        self.assertEqual(self.at(s, 'confusion_counter', 0).tolist(), [5, 5])
        self.assertEqual(self.charge(s), [(DIG, 1)] * 2)
        s = self.play(s, self.streams(2, confusion=[50, 49]))
        self.assertEqual(self.at(s, 'confusion_counter', 0).tolist(), [4, 4])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [200 - 35, 200])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320 - 52])
        self.assertEqual(self.charge(s), [(0, 0)] * 2)

    def test_an_aborted_release_still_reaches_the_berry(self):
        """Lane 0: asleep, the release is aborted. Lanes 1-2: a faster Twister (35) takes the Skull Bash holder from 195 to
        160; with its flinch the release is aborted, without it Skull Bash lands. Each holder then eats its Sitrus."""
        asleep = {'status': [((0, 0), self.m.SLP)], 'status_counter': [((0, 0), 3)]}
        hit = merge(charging(SKULLBASH), FASTER_FOE, FOE(TWISTER), HP(0, 195), ITEM(0, w19.SITRUS))
        lanes = [(DIG, merge(charging(DIG), asleep, HP(0, 160), ITEM(0, w19.SITRUS))), (SKULLBASH, hit), (SKULLBASH, hit)]
        s = self.play(self.build(lanes), self.streams(3, foe_secondary=[99, 0, 99]))
        self.assertEqual(self.charge(s), [(0, 0)] * 3)
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [190] * 3)
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0] * 3)
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320, 320 - self.hit(100, True, stab=True)])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RainDishThenBerryTests(Harness, unittest.TestCase):
    """W19 x W23: 10/3 before 10/4 on one holder. Rain Dish heals 320 // 16 = 20, Oran 10, at or below 160."""

    def test_the_berry_reads_the_healed_hp(self):
        dish = merge(ABILITY(0, RAINDISH), ITEM(0, w19.ORAN))
        rows = [(merge(dish, IN_RAIN, HP(0, 160)), 180, w19.ORAN),                       # lifted over the threshold
                (merge(dish, IN_RAIN, HP(0, 140)), 170, 0),                              # 160 exactly: eaten
                (merge(dish, IN_RAIN, HP(0, 141)), 161, w19.ORAN),                       # one above
                (merge(dish, HP(0, 160)), 170, 0),                                       # no rain: the berry alone
                (merge(dish, IN_RAIN, HP(0, 160), ABILITY(1, AIRLOCK)), 170, 0),         # rain suppressed
                (merge(ITEM(0, w19.ORAN), IN_RAIN, HP(0, 160)), 170, 0)]                 # rain without the ability
        s = self.play(self.build([(SPLASH, edits) for edits, _, _ in rows]), self.streams(len(rows)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [hp for _, hp, _ in rows])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [item for _, _, item in rows])

    def test_equal_speed_under_both_ties_of_both_pairs(self):
        """Both sides hold Rain Dish and Oran, side 0 at 140 (eats) and side 1 at 160 (does not): the same in all four
        orders of the two pairs."""
        both = merge(EQUAL_SPEED, IN_RAIN, *(merge(ABILITY(s, RAINDISH), ITEM(s, w19.ORAN)) for s in (0, 1)),
                     HP(0, 140), HP(1, 160))
        s = self.play(self.build([(SPLASH, both)] * 4), self.streams(4, ability_tie=[0, 0, 1, 1], heal_tie=[0, 1, 0, 1]))
        self.assertEqual(np.asarray(s.hp)[:, :, 0].tolist(), [[170, 180]] * 4)
        self.assertEqual(np.asarray(s.item)[:, :, 0].tolist(), [[0, w19.ORAN]] * 4)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class WhirlwindDepartureMirrorTests(Harness, unittest.TestCase):
    """engine_whirlwind_callbacks._departed mirrors entry.depart on Wave 6: departing W07 charge_move / charge_counter /
    charge_stamp clear on the departing active only, while immutable nature and item_pick_draws are never cleared."""

    def test_departed_clears_w07_charge_and_preserves_nature_and_item_pick_draws(self):
        from types import SimpleNamespace
        import jax.numpy as j
        from gpu_engine import engine_whirlwind_callbacks as ww, entry
        # The departing active (1, 0) holds Skull Bash; its bench (1, 1) and the phazer (0, 0) hold payloads that must stay.
        s = self.build([(SKULLBASH, merge(NATURE(1, 'adamant'), {
            'charge_move': [((1, 0), SKULLBASH), ((1, 1), FLY), ((0, 0), DIG)],
            'charge_counter': [((1, 0), 1), ((1, 1), 1), ((0, 0), 1)],
            'charge_stamp': [((1, 0), 4), ((1, 1), 2), ((0, 0), 3)],
            'item_pick_draws': [((0,), 5), ((1,), 17)]}))])
        nature_before = np.asarray(s.nature).copy()
        pick_before = np.asarray(s.item_pick_draws).copy()
        # p.side is the phazer's side (0); _departed clears 1 - p.side == 1.
        via_ww = ww._departed(SimpleNamespace(before=s, side=j.asarray([0], j.int32)), j.asarray([1], j.int32))
        via_entry = entry.depart(s, 1, None, eligible=j.asarray([True]))   # no entry table: no Natural Cure read
        for label, after in (('whirlwind._departed', via_ww), ('entry.depart', via_entry)):
            with self.subTest(path=label):
                self.assertEqual(int(np.asarray(after.charge_move)[0, 1, 0]), 0)
                self.assertEqual(int(np.asarray(after.charge_counter)[0, 1, 0]), 0)
                self.assertEqual(int(np.asarray(after.charge_stamp)[0, 1, 0]), 0)
                self.assertEqual(int(np.asarray(after.charge_move)[0, 1, 1]), FLY)
                self.assertEqual(int(np.asarray(after.charge_counter)[0, 1, 1]), 1)
                self.assertEqual(int(np.asarray(after.charge_stamp)[0, 1, 1]), 2)
                self.assertEqual([int(np.asarray(getattr(after, name))[0, 0, 0])
                                  for name in ('charge_move', 'charge_counter', 'charge_stamp')], [DIG, 1, 3])
                np.testing.assert_array_equal(np.asarray(after.nature), nature_before)
                np.testing.assert_array_equal(np.asarray(after.item_pick_draws), pick_before)


if __name__ == '__main__':
    unittest.main()
