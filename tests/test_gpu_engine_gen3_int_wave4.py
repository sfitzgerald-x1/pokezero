"""Gen 3 wave-4 integration (W09 -> W14 -> W16 on waves 1 and 2): the cross-batch interactions, through the real step.

- W09 x W05 (WIRE-RULINGS I1.R2, M01.R2): the I1 berries eat at the Update after EACH hit of a multi-hit move
  (data/mods/gen3/scripts.ts:472), inside W05's _w05_update.
- W14 x W05 (X1.3, M09c.R3): the defender's Rage rises once per hit that reaches it; the attacker's Charge factor heads
  every hit's own BasePower event and Charge is removed once, after the move.
- W16 x W09: a Spit Up / Swallow user whose last PP paid for the move eats Leppa; a Chesto holder that wakes before its
  Sleep Talk keeps its layers (the selected Spit Up never executes).
- W16 x W14: Spit Up's AfterMove removes both its layers and Charge; Spit Up raises a Rage holder once.

Each expectation is chosen so that the composition without the interaction gives a different result (named per lane).
Harnesses: tests/test_gpu_engine_gen3_w05.py's W05Harness and tests/test_gpu_engine_gen3_w16.py's StepHarness, with the
other batches' moves and items appended to their metadata (every earlier index unchanged).

Nothing in this file has been run by its author.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w05 as w05  # noqa: E402
import test_gpu_engine_gen3_w16 as w16  # noqa: E402

HAS_JAX = w05.HAS_JAX
BERRIES = ('cheriberry', 'chestoberry', 'pechaberry', 'rawstberry', 'aspearberry', 'persimberry', 'leppaberry')
CHARGE, RAGE = 1 << 14, 1 << 17
NONE_, PAR, PSN = 0, 1, 3          # gpu_engine/mechanics.py:16
merge = w05.merge


def extended(meta, moves=()):
    """`meta` with rows appended to its moves and the seven I1 berries appended to its items."""
    vocabulary = meta['vocabulary']
    meta['vocabulary'] = dict(vocabulary, moves=[*vocabulary['moves'], *(row['id'] for row in moves)],
                              items=[*vocabulary['items'], *BERRIES])
    meta['moves'] = [*meta['moves'], *moves]
    return meta


# data/moves.ts:14556-14565 (Rage) and :2267-2276 (Charge).
RAGE_ROW = dict(id='rage', base_power=20, type=1, source_type='Normal', category='Physical', pp=20, accuracy=100,
                priority=0, flags={'protect': 1, 'mirror': 1, 'contact': 1, 'metronome': 1})
CHARGE_ROW = dict(id='charge', base_power=0, type=4, source_type='Electric', category='Status', pp=20, accuracy=True,
                  priority=0, flags={'snatch': 1, 'metronome': 1})


def multi_hit_metadata(**armthrust):
    """W05's metadata plus Rage, Charge and the berries; `armthrust` overrides fields of the Arm Thrust row."""
    meta = extended(w05.transition_metadata(), (RAGE_ROW, CHARGE_ROW))
    if armthrust:
        meta['moves'] = [dict(row, **armthrust) if row is not None and row['id'] == 'armthrust' else row
                         for row in meta['moves']]
    return meta


W05_ITEMS = [*w05.ITEMS, *BERRIES]
CHERI, PECHA, LEPPA = (W05_ITEMS.index(name) for name in ('cheriberry', 'pechaberry', 'leppaberry'))
W16_ITEMS = [*w16.ITEMS, *BERRIES]
W16_CHESTO, W16_LEPPA = W16_ITEMS.index('chestoberry'), W16_ITEMS.index('leppaberry')


def volatile(side, value):
    return {'volatile': [((side, 0), value)]}


def has(state, side, bit):
    return ((np.asarray(state.volatile)[:, side, 0].astype(np.uint64) & bit) != 0).tolist()


class MultiHitHarness(w05.W05Harness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(multi_hit_metadata())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BerriesPerHitTests(MultiHitHarness, unittest.TestCase):
    def test_cheri_between_the_hits(self):
        """Arm Thrust, two hits (col0 0), into Static; the attacker holds Cheri. Hit 1's contact roll is phazing[0], hit
        2's multihit col 12. 0 both succeed: cured at hit 1's Update (berry gone), paralysed again at hit 2: PAR (one
        Update after the move would cure the single paralysis: NONE). 1 hit 1 only: cured. 2 hit 2 only: cured. 3 neither:
        the berry is kept. The damage is two hits in every lane."""
        lane = merge(w05.foe_ability(w05.STATIC), w05.item(0, CHERI))
        mh = w05.multihit_rows(4, {0: 0, 12: [0, 59, 0, 59]})
        out = self.play(self.build([(w05.ARMTHRUST, lane)] * 4), self.chance(4, mh=mh, phazing=[0, 0, 59, 59]))
        self.assertEqual(self.at(out, 'status', 0).tolist(), [PAR, NONE_, NONE_, NONE_])
        self.assertEqual(self.at(out, 'item', 0).tolist(), [0, 0, 0, CHERI])
        self.assertEqual(self.loss(out), [2 * w05.ARM_THRUST] * 4)
        self.assertEqual(self.update_counts(4), [2] * 4)

    def test_the_target_eats_between_twineedles_hits(self):
        """Twineedle into a Pecha holder: hit 1's poison roll is secondary[0], hit 2's multihit col 11. 0 both: cured at
        hit 1, poisoned again at hit 2: PSN, berry gone. 1 hit 1 only: cured, no poison tick. 2 neither: berry kept."""
        lane = w05.item(1, PECHA)
        mh = w05.multihit_rows(3, {11: [0, 99, 99]})
        out = self.play(self.build([(w05.TWINEEDLE, lane)] * 3), self.chance(3, mh=mh, secondary=[0, 0, 99]))
        self.assertEqual(self.at(out, 'status', 1).tolist(), [PSN, NONE_, NONE_])
        self.assertEqual(self.at(out, 'item', 1).tolist(), [0, 0, PECHA])
        two = 320 - 2 * w05.TWINEEDLE_HIT
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [two - w05.PSN_TICK, two, two])

    def test_leppa_at_hit_ones_update_and_never_at_zero_hp(self):
        """Arm Thrust with its last PP into Rough Skin (20 per hit), the user holding Leppa. 0 at 30 HP: hit 1 leaves 10,
        hit 1's Update eats Leppa, hit 2 KOs the user (an Update only after the move would leave the berry). 1 at 20 HP:
        hit 1 KOs the user before its Update: the berry is kept. 2 at full HP: eaten, the slot is back at 10."""
        base = merge(w05.foe_ability(w05.ROUGHSKIN), w05.item(0, LEPPA), {'pp': [((0, 0, 0), 1)]})
        lanes = [(w05.ARMTHRUST, merge(base, {'hp': [((0, 0), 30)]})), (w05.ARMTHRUST, merge(base, {'hp': [((0, 0), 20)]})),
                 (w05.ARMTHRUST, base)]
        out = self.play(self.build(lanes), self.chance(3, mh=w05.multihit_rows(3, {0: 0})))
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [0, 0, 320 - 2 * w05.ROUGH])
        self.assertEqual(self.at(out, 'item', 0).tolist(), [0, LEPPA, 0])
        self.assertEqual(int(np.asarray(out.pp)[2, 0, 0, 0]), 10)

    def test_no_berry_table_leaves_every_multi_hit_trajectory_unchanged(self):
        lanes = [(w05.ARMTHRUST, w05.foe_ability(w05.STATIC)), (w05.TWINEEDLE, {}), (w05.TRIPLEKICK, {}), (w05.TACKLE, {})]
        s = self.build(lanes)
        chance = self.chance(4, mh=w05.multihit_rows(4, {0: 0, 12: 0}), phazing=0)
        a = self.play(s, chance)
        b = self.play(s, chance, table=self.table._replace(berries=None))
        for name in a._fields:
            np.testing.assert_array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name)), name)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MarkersPerHitTests(MultiHitHarness, unittest.TestCase):
    def test_rage_rises_once_per_hit_that_reaches_the_holder(self):
        """Five Arm Thrust hits into a slower RAGE holder (its own later Splash removes RAGE, the stages stay). 0: +5 (one
        rise per move would give +1). 1 from +4: capped at +6. 2 a 30-HP Substitute takes hits 1 and 2: +3. 3 no RAGE: 0.
        4 Tackle: +1. 5 two hits (col0 0): +2."""
        rage = volatile(1, RAGE)
        lanes = [(w05.ARMTHRUST, rage), (w05.ARMTHRUST, merge(rage, {'boosts': [((1, 0, 0), 4)]})),
                 (w05.ARMTHRUST, merge(rage, w05.sub(30))), (w05.ARMTHRUST, {}), (w05.TACKLE, rage), (w05.ARMTHRUST, rage)]
        out = self.play(self.build(lanes), self.chance(6, mh=w05.multihit_rows(6, {0: [7, 7, 7, 7, 7, 0]})))
        self.assertEqual(np.asarray(out.boosts)[:, 1, 0, 0].tolist(), [5, 6, 3, 0, 1, 2])
        self.assertEqual(has(out, 1, RAGE), [False] * 6)

    def test_charge_multiplies_every_hit_and_goes_once(self):
        """Arm Thrust re-typed Electric / Special in this table (Gen 3 has no Electric multi-hit move; the test needs one to
        see the factor on hits 2-5). Charged 15 BP, five hits, equals uncharged 30 BP, five hits, and differs from
        uncharged 15 BP; a factor on hit 1 only would give less. CHARGE is gone after the move."""
        electric = dict(type=w05.ELECTRIC, source_type='Electric', category='Special')
        table = self.t.tables_from_metadata(multi_hit_metadata(**electric))
        double = self.t.tables_from_metadata(multi_hit_metadata(base_power=30, **electric))
        state = self.build([(w05.ARMTHRUST, volatile(0, CHARGE)), (w05.ARMTHRUST, {})])
        charged = self.play(state, self.chance(2), table=table)
        reference = self.play(state._replace(volatile=np.zeros_like(np.asarray(state.volatile))), self.chance(2), table=double)
        self.assertEqual(self.loss(charged)[0], self.loss(reference)[1])
        self.assertGreater(self.loss(charged)[0], self.loss(charged)[1])
        self.assertEqual(has(charged, 0, CHARGE), [False, False])

    def test_all_of_them_on_one_move(self):
        """Two Arm Thrust hits by a charged Cheri holder into a Static RAGE holder, both contact rolls succeeding: the
        berry cures hit 1's paralysis, hit 2's stays; Attack +2 on the target; Charge gone; Fighting damage unchanged."""
        lane = merge(volatile(0, CHARGE), volatile(1, RAGE), w05.item(0, CHERI), w05.foe_ability(w05.STATIC))
        out = self.play(self.build([(w05.ARMTHRUST, lane)]),
                        self.chance(1, mh=w05.multihit_rows(1, {0: 0, 12: 0}), phazing=0))
        self.assertEqual((int(self.at(out, 'status', 0)[0]), int(self.at(out, 'item', 0)[0])), (PAR, 0))
        self.assertEqual(int(np.asarray(out.boosts)[0, 1, 0, 0]), 2)
        self.assertEqual((has(out, 0, CHARGE), has(out, 1, RAGE)), ([False], [False]))
        self.assertEqual(self.loss(out), [2 * w05.ARM_THRUST])


class StockpileHarness(w16.StepHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(extended(w16.metadata(), (CHARGE_ROW,)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StockpileWithBerriesTests(StockpileHarness, unittest.TestCase):
    LAST_PP = {'pp': [((0, 0, 0), 1)]}

    def test_the_last_pp_of_spit_up_and_swallow_with_leppa(self):
        """Every user holds Leppa and pays its last PP. 0 Spit Up at 2 layers hits (255). 1 the same misses (evasion +6, draw
        99): no post-hit Update, the action's closing one eats. 2 zero layers: the Try fails after the PP is paid, the
        closing Update eats. 3 Swallow at 2 layers from 100: 260. In every lane the berry is eaten, the slot is at 10 and
        no layer is left."""
        leppa = merge({'item': [((0, 0), W16_LEPPA)]}, self.LAST_PP)
        lanes = [(w16.SPITUP, merge(w16.BIG_FOE, w16.LAYERS(0, 2), leppa)),
                 (w16.SPITUP, merge(w16.BIG_FOE, w16.LAYERS(0, 2), leppa, w16.EVASIVE_FOE)),
                 (w16.SPITUP, merge(w16.BIG_FOE, leppa)),
                 (w16.SWALLOW, merge(w16.BIG_FOE, w16.HP(0, 100), w16.LAYERS(0, 2), leppa))]
        s = self.play(self.build(lanes), self.chance(4, accuracy=np.asarray([0, 99, 0, 0])))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [999 - w16.SPIT_UP_DAMAGE[2], 999, 999, 999])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [320, 320, 320, 260])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0] * 4)
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [10] * 4)
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [0] * 4)

    def test_chesto_wakes_the_sleep_talker_before_spit_up_is_called(self):
        """2 layers, asleep, Sleep Talk with Spit Up in slots 1-3. 0 holding Chesto: the beforeTurn Update wakes it, Sleep
        Talk fails awake, the selected Spit Up never executes, so the layers stay. 1 no berry: called, 255, layers gone."""
        base = merge(w16.BIG_FOE, w16.LAYERS(0, 2), w16.ASLEEP(0), w16.CALLS_SPIT_UP)
        lanes = [(w16.SLEEPTALK, merge(base, {'item': [((0, 0), W16_CHESTO)]})), (w16.SLEEPTALK, base)]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [2, 0])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [999, 999 - w16.SPIT_UP_DAMAGE[2]])
        self.assertEqual(self.at(s, 'status', 0).tolist(), [NONE_, w16.SLP])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StockpileWithMarkersTests(StockpileHarness, unittest.TestCase):
    def test_after_move_removes_layers_and_charge(self):
        """0 a charged Spit Up at 2 layers: Normal damage unchanged (255), layers and Charge gone. 1 a charged Stockpile:
        one layer gained, Charge gone. 2 asleep, a charged Spit Up is aborted: MoveAborted removes Charge, the layers stay.
        3 Spit Up into a RAGE holder: +1 Attack, once."""
        both = merge(w16.BIG_FOE, w16.LAYERS(0, 2), volatile(0, CHARGE))
        lanes = [(w16.SPITUP, both), (w16.STOCKPILE, merge(w16.BIG_FOE, volatile(0, CHARGE))),
                 (w16.SPITUP, merge(both, w16.ASLEEP(0))), (w16.SPITUP, merge(w16.BIG_FOE, w16.LAYERS(0, 2), volatile(1, RAGE)))]
        s = self.play(self.build(lanes), self.chance(4))
        hit = 999 - w16.SPIT_UP_DAMAGE[2]
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [hit, 999, 999, hit])
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [0, 1, 2, 0])
        self.assertEqual(has(s, 0, CHARGE), [False] * 4)
        self.assertEqual(np.asarray(s.boosts)[:, 1, 0, 0].tolist(), [0, 0, 0, 1])


if __name__ == '__main__':
    unittest.main()
