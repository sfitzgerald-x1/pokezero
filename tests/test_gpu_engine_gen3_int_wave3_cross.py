"""Gen 3 wave-3 cross-batch proof through the real step: W08 (Future Sight, Doom Desire) x W13 (Ingrain, Nightmare, Curse
and the residual_ties stream), and W12 (Revenge, Dream Eater, Fake Out) x W05 (the multi-hit loop).

W08 x W13 (states: tests/test_gpu_engine_gen3_w13.py's StepHarness over its metadata plus the two delayed moves; stored
damage 69, Future Sight accuracy 90):
- ResidualCompositionTests: the order-11 impact runs after every order-10 handler, on the HP they left; an order-10 faint
  wastes it; an order-10 KO of a last member ends the battle before it; a delayed KO clears the residual volatiles;
- TieColumnTests: the Curse pair reads residual_ties column 2, the delayed pair column 6, each blind to the other;
- StreamTests: absent streams equal the key-derived ones, the delayed_accuracy law restated from its salt, salts distinct;
- MixedSuspensionTests: a suspended turn replays BOTH saved banks against a complementary fresh input, one bank at a time in
  the negative controls;
- RepeatedPauseTests: a second pause of the same turn keeps the original saved delayed_accuracy and the live slot.

W12 x W05 (tests/test_gpu_engine_gen3_w05.py's W05Harness over its metadata plus three W12 rows; Arm Thrust 28 per hit):
- RevengeAfterMultiHitTests: Revenge doubles exactly when the LAST executed hit took HP (data/mods/gen3/scripts.ts:470,
  :478; data/moves.ts:15062-15071), in both seats;
- DreamEaterAfterMultiHitTests: the drain is half of Dream Eater's own damage, never the multi-hit move's;
- ActionCounterTests: a multi-hit move is one runMove (sim/battle-actions.ts:274), so the next Fake Out fails;
- RevengeOperandTests: the posterior producers' separate `hit_by` operand covers every doubled lane, and conservatively the
  Substitute lanes too.

Damage literals (level 100, every stat 200, Normal target, maximum roll, no crit): Revenge floor(42*60*200/200/50)+2 = 52,
x2 Fighting on Normal = 104; doubled power 120: (100+2)*2 = 204. Dream Eater 42*100/50+2 = 86, drain 43.

Nothing in this file has been run by its author.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# Module attribute access only: no TestCase class is bound at this module's top level, so none is re-collected here.
import test_gpu_engine_gen3_w05 as w05  # noqa: E402
import test_gpu_engine_gen3_w05_public as w05p  # noqa: E402
import test_gpu_engine_gen3_w13 as w13  # noqa: E402

HAS_JAX = w13.HAS_JAX
merge, bits, HP, FOE, ASLEEP, LAST_MON = w13.merge, w13.bits, w13.HP, w13.FOE, w13.ASLEEP, w13.LAST_MON
ROOTED, NIGHTMARE, CURSED = w13.ROOTED, w13.NIGHTMARE, w13.CURSED
SPLASH, TACKLE, BATONPASS = w13.SPLASH, w13.TACKLE, w13.BATONPASS
STEEL = w13.TYPES.index('steel')
DELAYED_MOVES = [*w13.TRANSITION_MOVES, 'futuresight', 'doomdesire']
FUTURESIGHT = DELAYED_MOVES.index('futuresight')
IMPACT = 69
DELAYED_ACCURACY_SALT, DELAYED_ACCURACY_BOUND = 3741657, 100
FUTURE_SIGHT_ACCURACY = 90
CURSE_COLUMN, DELAYED_COLUMN = 2, 6


# ------------------------------------------------------------------------------------------------------ W08 x W13

def delayed_metadata():
    """W13's metadata plus Future Sight and Doom Desire (tests/test_gpu_engine_gen3_w08.py transition_metadata's rows)."""
    meta = w13.transition_metadata()

    def row(name, power, typ, category, accuracy, pp):
        return dict(id=name, base_power=power, type=typ, source_type=w13.TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=0, flags={'metronome': 1, 'futuremove': 1})
    meta['moves'] = [*meta['moves'], row('futuresight', 80, w13.PSYCHIC, 'Special', 90, 15),
                     row('doomdesire', 120, STEEL, 'Physical', 85, 5)]
    meta['vocabulary'] = dict(meta['vocabulary'], moves=DELAYED_MOVES)
    return meta


def slot(side, counter=1):
    """A Future Sight slot condition on `side`, set by the other side's party 0; counter 1 is due at this residual."""
    return {'future_counter': [((side,), counter)], 'future_move': [((side,), FUTURESIGHT)],
            'future_damage': [((side,), IMPACT)], 'future_source': [((side,), 0)]}


class DelayedHarness(w13.StepHarness):
    """W13's step harness over delayed_metadata(), with an explicit delayed_accuracy stream."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(delayed_metadata())

    def chance(self, n, ties=None, delayed=None):
        import jax.numpy as j
        d = np.zeros((n, 2), np.int32) if delayed is None else np.asarray(delayed, np.int32).reshape(n, 2)
        return super().chance(n, ties=ties)._replace(delayed_accuracy=j.asarray(d))

    @staticmethod
    def side(s, name, side):
        return np.asarray(getattr(s, name))[:, side].tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ResidualCompositionTests(DelayedHarness, unittest.TestCase):
    def test_the_impact_follows_every_order_ten_handler(self):
        """The slot's holder is side 1. 0 ROOTED at full HP: silent Ingrain, then 69 -> 251 (an impact first would leave
        271); 1 ROOTED at 100: +20, -69 -> 51; 2 asleep with all three at 320: Ingrain 0, Nightmare 80, Curse 80, 69 -> 91;
        3 CURSED at 80: faints at order 10, the impact is wasted; 4 CURSED at 140: 60 left, the impact KOs it and the faint
        clears CURSED. Every slot is empty afterwards."""
        lanes = [(SPLASH, merge(slot(1), bits(1, ROOTED))), (SPLASH, merge(slot(1), bits(1, ROOTED), HP(1, 100))),
                 (SPLASH, merge(slot(1), bits(1, ROOTED | NIGHTMARE | CURSED), ASLEEP(1))),
                 (SPLASH, merge(slot(1), bits(1, CURSED), HP(1, 80))), (SPLASH, merge(slot(1), bits(1, CURSED), HP(1, 140)))]
        s = self.play(self.build(lanes), self.chance(5))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [251, 51, 91, 0, 0])
        self.assertEqual(self.side(s, 'future_counter', 1), [0] * 5)
        self.assertEqual(self.side(s, 'future_source', 1), [-1] * 5)
        held = self.at(s, 'volatile', 1).astype(np.uint64) & np.uint64(ROOTED | NIGHTMARE | CURSED)
        self.assertEqual(held.tolist(), [ROOTED, ROOTED, ROOTED | NIGHTMARE | CURSED, 0, 0])

    def test_an_order_ten_ko_of_the_last_member_ends_the_battle_before_the_impact(self):
        """Side 0's slot is due; side 1 is CURSED at 80 HP. 0: side 1's last member, so Curse ends the battle at order 10
        (sim/battle.ts:582 resolveFaints, checkWin) and side 0 keeps 320; 1: control with a bench, side 0 takes 69."""
        dying = merge(slot(0), bits(1, CURSED), HP(1, 80))
        s = self.play(self.build([(SPLASH, merge(dying, LAST_MON(1))), (SPLASH, dying)]), self.chance(2))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [0, 0])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [320, 320 - IMPACT])
        self.assertEqual(np.asarray(s.winner).tolist(), [0, -1])


def queued_ko(hp0=50):
    """Equal Speed, both last members: side 0's slot is due and lethal, side 1's does not expire, side 1 has perish 1.
    Side 0's visit first: side 1's visit resolves the queued KO, winner 1. Side 1's first: the KO stays queued into the
    Perish pass, both sides empty, a tie (winner 2). (tests/test_gpu_engine_gen3_w08.py TieTests.)"""
    return merge(slot(0), slot(1, counter=2), HP(0, hp0), LAST_MON(0), LAST_MON(1), w13.EQUAL_SPEED,
                 {'perish_counter': [((1, 0), 1)]})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TieColumnTests(DelayedHarness, unittest.TestCase):
    def test_each_pair_reads_its_own_column(self):
        """Even lanes: both last members CURSED at 80 HP with both slots due; the Curse pair decides at order 10: column 2 =
        0 faints side 0 first (winner 1), 1 side 1 (winner 0), whatever column 6 holds. Odd lanes: queued_ko with both sides
        CURSED (side 0 at 130, so 50 at order 11); column 6 decides (winner 1 / 2), whatever column 2 holds."""
        cursed = merge(bits(0, CURSED), bits(1, CURSED))
        curse_lane = merge(cursed, slot(0), slot(1), HP(0, 80), HP(1, 80), LAST_MON(0), LAST_MON(1), w13.EQUAL_SPEED)
        delayed_lane = merge(queued_ko(hp0=130), cursed)
        lanes, ties, want = [], [], []
        for curse in (0, 1):
            for delayed in (0, 1):
                row = np.zeros(8, np.int32)
                row[CURSE_COLUMN], row[DELAYED_COLUMN] = curse, delayed
                lanes += [(SPLASH, curse_lane), (SPLASH, delayed_lane)]
                ties += [row, row]
                want += [(1, 0)[curse], (1, 2)[delayed]]
        s = self.play(self.build(lanes), self.chance(8, ties=np.stack(ties)))
        self.assertEqual(np.asarray(s.done).tolist(), [True] * 8)
        self.assertEqual(np.asarray(s.winner).tolist(), want)

    def test_the_column_is_the_one_residual_order_names(self):
        from gpu_engine import residual_order as ro
        self.assertEqual(ro.FUTURE_TIE_COLUMN, DELAYED_COLUMN)
        self.assertEqual(self.t.RESIDUAL_TIES_COLUMNS, 8)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StreamTests(DelayedHarness, unittest.TestCase):
    LANES = 16

    def reference(self, state):
        """The two streams restated from the step's key law: split(key, 2)[1], then each stream's own fold_in."""
        import jax
        ties, delayed = [], []
        for key in np.asarray(state.keys):
            half = jax.random.split(key, 2)[1]
            ties.append(np.asarray(jax.random.randint(jax.random.fold_in(half, 3872983), (8,), 0, 2)))
            delayed.append(np.asarray(jax.random.randint(jax.random.fold_in(half, DELAYED_ACCURACY_SALT), (2,), 0,
                                                         DELAYED_ACCURACY_BOUND)))
        return np.stack(ties), np.stack(delayed)

    def test_absent_streams_are_the_key_derived_ones(self):
        """queued_ko on 16 keys with both streams absent: bitwise the explicit reference streams, and each lane's outcome is
        the one its own column 6 and delayed_accuracy name (a miss leaves side 0 alive and Perish faints side 1: winner 0)."""
        state = self.build([(SPLASH, queued_ko())] * self.LANES)
        ties, delayed = self.reference(state)
        sampled = self.t.sample_chance_inputs(state)
        np.testing.assert_array_equal(np.asarray(sampled.residual_ties), ties)
        np.testing.assert_array_equal(np.asarray(sampled.delayed_accuracy), delayed)
        explicit = self.play(state, self.chance(self.LANES, ties=ties, delayed=delayed))
        absent = self.play(state, self.chance(self.LANES)._replace(residual_ties=None, delayed_accuracy=None))
        for field in explicit._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(absent, field)), np.asarray(getattr(explicit, field)))
        want = [((1, 2)[t] if d < FUTURE_SIGHT_ACCURACY else 0) for t, d in zip(ties[:, DELAYED_COLUMN], delayed[:, 0])]
        self.assertEqual(np.asarray(absent.winner).tolist(), want)
        self.assertEqual({int(t) for t in ties[:, DELAYED_COLUMN]}, {0, 1})     # the sweep covers both orders

    def test_salts_are_distinct(self):
        from gpu_engine import multihit, random_power
        salts = [271828, 1618033, 1414213, 314159, self.t.EFFECT_SALT, self.t.INFATUATION_SALT, self.t.SHED_SKIN_SALT,
                 random_power.RANDOM_POWER_SALT, self.t.RESIDUAL_TIES_SALT, multihit.MULTIHIT_SALT,
                 self.t.DELAYED_ACCURACY_SALT]
        self.assertEqual(len(set(salts)), len(salts))
        self.assertEqual((self.t.DELAYED_ACCURACY_SALT, self.t.DELAYED_ACCURACY_BOUND),
                         (DELAYED_ACCURACY_SALT, DELAYED_ACCURACY_BOUND))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MixedSuspensionTests(DelayedHarness, unittest.TestCase):
    """Side 1 Baton Passes (perish 1, its slot at counter 2) and the turn pauses; it resumes into party 1, which inherits
    the Perish count and ties side 0 at Speed 200. Side 0's last member (50 HP) has a due, lethal slot.
    Saved column 6 = 0: side 0's KO resolves at side 1's visit, the battle ends before Perish: the recipient keeps 320.
    Saved column 6 = 1: the KO is still queued when Perish runs: the recipient faints. Either way side 1 wins (bench).
    Saved accuracy 99: the impact misses, side 0 keeps 50 and Perish faints the recipient."""
    TIES = np.asarray([[1, 0, 1, 1, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0, 1, 1], [1, 1, 0, 0, 1, 1, 0, 0]], np.int32)
    DELAYED = np.asarray([[0, 99], [0, 99], [99, 0]], np.int32)

    def pause(self):
        lane = merge(slot(0), slot(1, counter=2), HP(0, 50), LAST_MON(0), w13.EQUAL_SPEED, FOE(BATONPASS),
                     {'perish_counter': [((1, 0), 1)]})
        return self.play(self.build([(SPLASH, lane)] * 3), self.chance(3, ties=self.TIES, delayed=self.DELAYED))

    def resume(self, paused, ties, delayed):
        s = self.play(paused, self.chance(3, ties=ties, delayed=delayed), actions=[[0, 4]] * 3)
        self.assertEqual(np.asarray(s.active)[:, 1].tolist(), [1] * 3)
        return s, self.at(s, 'hp', 0).tolist(), self.at(s, 'hp', 1, mon=1).tolist(), np.asarray(s.winner).tolist()

    def test_both_saved_banks_are_replayed(self):
        import jax.numpy as j
        paused = self.pause()
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True] * 3)
        np.testing.assert_array_equal(np.asarray(paused.residual_tie_draws), self.TIES)
        np.testing.assert_array_equal(np.asarray(paused.delayed_accuracy_draws), self.DELAYED)
        self.assertEqual(np.asarray(paused.future_counter).tolist(), [[1, 2]] * 3)
        fresh_ties, fresh_delayed = 1 - self.TIES, 99 - self.DELAYED
        s, hp0, hp1, winner = self.resume(paused, fresh_ties, fresh_delayed)
        self.assertEqual((hp0, hp1, winner), ([0, 0, 50], [320, 0, 0], [1, 1, -1]))
        self.assertFalse(np.asarray(s.residual_tie_draws).any())
        self.assertFalse(np.asarray(s.delayed_accuracy_draws).any())
        # Negative controls, one bank at a time: the saved bank swapped for the fresh one moves only its own consumer.
        _, hp0, hp1, _ = self.resume(paused._replace(residual_tie_draws=j.asarray(fresh_ties)), self.TIES, fresh_delayed)
        self.assertEqual((hp0, hp1), ([0, 0, 50], [0, 320, 0]))
        _, hp0, hp1, _ = self.resume(paused._replace(delayed_accuracy_draws=j.asarray(fresh_delayed)), fresh_ties,
                                     self.DELAYED)
        self.assertEqual((hp0, hp1), ([50, 50, 0], [0, 0, 320]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RepeatedPauseTests(DelayedHarness, unittest.TestCase):
    """tests/test_gpu_engine_gen3_w13.py RepeatedPauseTests' two pauses of one turn, with a due slot on side 1: side 0
    Baton Passes (pause 1), the 1-HP recipient is KO'd by side 1's queued Tackle (pause 2), and its replacement completes the
    turn. The impact reads pause 1's draw: 99 misses, 0 hits, each against the complementary fresh input."""
    SAVED = np.asarray([[0, 99], [99, 0]], np.int32)

    def test_the_second_pause_keeps_the_original_draw_and_slot(self):
        fresh = self.chance(2, delayed=99 - self.SAVED)
        lane = merge(slot(1), FOE(TACKLE), {'hp': [((0, 1), 1)]})
        first = self.play(self.build([(BATONPASS, lane)] * 2), self.chance(2, delayed=self.SAVED))
        second = self.play(first, fresh, actions=[[4, 0]] * 2)
        self.assertEqual(self.at(second, 'hp', 0, mon=1).tolist(), [0, 0])
        for label, s in (('first pause', first), ('second pause', second)):
            with self.subTest(label):
                self.assertEqual(np.asarray(s.pending_residual).tolist(), [True, True])
                np.testing.assert_array_equal(np.asarray(s.delayed_accuracy_draws), self.SAVED)
                self.assertEqual(self.side(s, 'future_counter', 1), [1, 1])
                self.assertEqual(self.side(s, 'future_damage', 1), [IMPACT] * 2)
        third = self.play(second, fresh, actions=[[5, 0]] * 2)
        self.assertEqual(np.asarray(third.pending_residual).tolist(), [False, False])
        self.assertEqual(self.at(third, 'hp', 1).tolist(), [320, 320 - IMPACT])
        self.assertFalse(np.asarray(third.delayed_accuracy_draws).any())


# ------------------------------------------------------------------------------------------------------ W12 x W05

W05_W12_MOVES = [*w05.MOVES, 'revenge', 'dreameater', 'fakeout']
REVENGE, DREAMEATER, FAKEOUT = (W05_W12_MOVES.index(n) for n in ('revenge', 'dreameater', 'fakeout'))
REVENGE_60, REVENGE_120 = 104, 204
DREAM_EATER_DAMAGE = 86
SLEEP = {'status': [((0, 0), w13.SLP)], 'status_counter': [((0, 0), 3)]}


def gated_metadata():
    """W05's metadata plus three W12 rows (tests/test_gpu_engine_gen3_w12.py transition_metadata's)."""
    meta = w05.transition_metadata()
    protect = {'protect': 1, 'mirror': 1}

    def row(name, power, typ, category, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=w05.TYPES[typ].title(), category=category, pp=pp,
                    accuracy=100, priority=priority, flags=flags)
    meta['moves'] = [*meta['moves'], row('revenge', 60, w05.FIGHTING, 'Physical', dict(protect, contact=1), priority=-4),
                     row('dreameater', 100, w05.PSYCHIC, 'Special', protect, pp=15),
                     row('fakeout', 40, w05.NORMAL, 'Physical', protect, priority=1)]
    meta['vocabulary'] = dict(meta['vocabulary'], moves=W05_W12_MOVES)
    return meta


def own_sub(hp):
    return {'substitute_hp': [((0, 0), hp)]}


def foe(move):
    return {'moves': [((1, 0, 0), move)]}


# Side 0 uses Revenge (priority -4) after side 1's move: (side 1's move, side 0's Substitute, side 0's HP after it, doubled).
REVENGE_CASES = (
    ('five hits on the Pokemon', w05.ARMTHRUST, 0, 180, True),
    ('five hits on a Substitute', w05.ARMTHRUST, 200, 320, False),
    ('the Substitute breaks on hit 2', w05.ARMTHRUST, 30, 236, True),
    ('the Substitute breaks on the last hit', w05.ARMTHRUST, 120, 320, False),
    ('a miss', w05.BARRAGE, 0, 320, False),
    ('Triple Kick stopped after hit 1', w05.TRIPLEKICK, 0, 300, True),
    ('no attack', w05.SPLASH, 0, 320, False),
)
MISS_LANE, TRIPLE_KICK_LANE = 4, 5


def revenge_lanes():
    return [(REVENGE, merge(foe(move), own_sub(hp) if hp else {})) for _, move, hp, _, _ in REVENGE_CASES]


def revenge_chance(harness):
    """Side 1: five hits, no crit, maximum roll; Barrage (85) misses on 99; Triple Kick's hit 2 re-roll (column 9) misses."""
    import jax.numpy as j
    n = len(REVENGE_CASES)
    rerolls = [0] * n
    rerolls[TRIPLE_KICK_LANE] = 99
    chance = harness.chance(n, mh=w05.multihit_rows(n, {9: rerolls}, side=1))
    draws = np.asarray(chance.draws).copy()
    draws[MISS_LANE, 1, 6] = 99
    return chance._replace(draws=j.asarray(draws))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class GatedMultiHitHarness(w05.W05Harness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(gated_metadata())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RevengeAfterMultiHitTests(GatedMultiHitHarness, unittest.TestCase):
    def test_the_last_executed_hit_decides(self):
        s = self.play(self.build(revenge_lanes()), revenge_chance(self))
        own, dealt = self.at(s, 'hp', 0).tolist(), self.loss(s, side=1)
        for lane, (label, _, _, hp, doubled) in enumerate(REVENGE_CASES):
            with self.subTest(label):
                self.assertEqual(own[lane], hp)
                self.assertEqual(dealt[lane], REVENGE_120 if doubled else REVENGE_60)
        self.assertEqual(self.at(s, 'substitute_hp', 0).tolist(), [0, 60, 0, 0, 0, 0, 0])
        self.assertEqual(np.asarray(s.active_move_actions).tolist(), [[1, 1]] * len(REVENGE_CASES))

    def test_the_other_seat(self):
        """Side 0 multi-hits and side 1 uses Revenge: on the Pokemon x2, on side 1's 200-HP Substitute x1."""
        s = self.play(self.build([(w05.ARMTHRUST, foe(REVENGE)), (w05.ARMTHRUST, merge(foe(REVENGE), w05.sub(200)))]),
                      self.chance(2))
        self.assertEqual(self.loss(s, side=1), [140, 0])
        self.assertEqual(self.loss(s, side=0), [REVENGE_120, REVENGE_60])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DreamEaterAfterMultiHitTests(GatedMultiHitHarness, unittest.TestCase):
    def test_the_drain_reads_its_own_damage(self):
        """Side 0 sleeps: Sleep Talk calls its only callable non-Splash slot (the first), Arm Thrust, five hits (140) on
        side 1, whose Dream Eater then deals 86 and heals 43: 180 -> 223. A drain of the 140 would give 250. Control lane:
        side 0 only sleeps through Tackle, side 1 at 100 HP ends at 143."""
        talk = merge(SLEEP, {'moves': [((0, 0, 1), w05.ARMTHRUST)]}, foe(DREAMEATER))
        control = merge(SLEEP, foe(DREAMEATER), {'hp': [((1, 0), 100)]})
        s = self.play(self.build([(w05.SLEEPTALK, talk), (w05.TACKLE, control)]), self.chance(2))
        self.assertEqual(self.loss(s, side=0), [DREAM_EATER_DAMAGE] * 2)
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320 - 140 + DREAM_EATER_DAMAGE // 2, 100 + DREAM_EATER_DAMAGE // 2])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ActionCounterTests(GatedMultiHitHarness, unittest.TestCase):
    def test_a_multi_hit_move_counts_once_and_the_next_fake_out_fails(self):
        lane = {'moves': [((0, 0, 1), FAKEOUT)]}
        first = self.play(self.build([(w05.ARMTHRUST, lane)]), self.chance(1))
        self.assertEqual((np.asarray(first.active_move_actions).tolist(), self.loss(first)), ([[1, 1]], [140]))
        second = self.play(first, self.chance(1), actions=[[1, 0]])
        self.assertEqual((np.asarray(second.active_move_actions).tolist(), self.loss(second)), ([[2, 2]], [140]))
        # Control: the same Fake Out as the first action hits.
        fresh = self.play(self.build([(w05.ARMTHRUST, lane)]), self.chance(1), actions=[[1, 0]])
        self.assertGreater(self.loss(fresh)[0], 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RevengeOperandTests(w05p.W05Device, unittest.TestCase):
    """The posterior producers' `hit_by` operand through one eager public step with both producers' recorders on. It is a
    separate, conservative predicate (device_set_posterior and engine_device_law refuse Revenge whenever it is set): it must
    cover every lane Revenge doubles, and it also covers the lanes whose hits all stopped at a Substitute."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(gated_metadata())

    def test_hit_by_covers_every_doubled_lane(self):
        from gpu_engine import engine_device_public_hooks as hooks
        from gpu_engine import transition
        n = len(REVENGE_CASES)
        calls = {'narrowing': [], 'law': []}

        def recorder(name):
            def record(c, state, side, move, *operands, pursuit=False, hit_by=None, **keywords):
                if not pursuit:
                    use = operands[-1]
                    calls[name].append(tuple(np.broadcast_to(np.asarray(x), (n,)).copy() for x in (side, move, use, hit_by)))
                return c
            return record

        def step_sites_only(c):
            return sys._getframe(1).f_globals.get('__name__') == transition.__name__
        with mock.patch.object(hooks, 'set_posterior_enabled', lambda c: True), \
                mock.patch.object(hooks, 'set_posterior_strike', recorder('narrowing')), \
                mock.patch.object(hooks, 'law3_enabled', step_sites_only), \
                mock.patch.object(hooks, 'law_move_hard', lambda *a, **k: None), \
                mock.patch.object(hooks, 'law_strike', recorder('law')):
            _, out, _ = self.device(revenge_lanes(), revenge_chance(self))
        doubled = np.asarray([case[4] for case in REVENGE_CASES])
        loss = 320 - self.a(out.step.state.hp)[:, 1, 0]
        self.assertEqual(loss.tolist(), np.where(doubled, REVENGE_120, REVENGE_60).tolist())
        for name, rows in calls.items():
            with self.subTest(producer=name):
                used, hit_by = np.zeros(n, bool), np.zeros(n, bool)
                for side, move, use, by in rows:
                    mine = use.astype(bool) & (side == 0) & (move == REVENGE)
                    used |= mine
                    hit_by |= mine & by.astype(bool)
                self.assertEqual(used.tolist(), [True] * n)
                self.assertFalse((doubled & ~hit_by).any())
                self.assertEqual(hit_by.tolist(), [True, True, True, True, False, True, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DelayedImpactRageTests(w13.StepHarness, unittest.TestCase):
    """Cross-wave W08 x Rage regression (Showdown 24c80eef verified): a Future Sight / Doom Desire delayed hit
    reaching a living Rage holder raises Atk +1; a miss, Substitute interception, or KO does not raise Atk."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        meta = delayed_metadata()
        rage_moves = [*DELAYED_MOVES, 'rage']
        meta['moves'] = [*meta['moves'], dict(
            id='rage', base_power=20, type=w13.NORMAL, source_type='Normal', category='Physical', pp=20,
            accuracy=100, priority=0, flags={'contact': 1, 'protect': 1, 'mirror': 1, 'metronome': 1})]
        meta['vocabulary'] = dict(meta['vocabulary'], moves=rage_moves)
        cls.rage_table = cls.t.tables_from_metadata(meta)
        cls.RAGE_ID = rage_moves.index('rage')

    def test_delayed_hit_raises_rage_atk_only_on_living_non_sub_hit(self):
        import jax.numpy as jnp
        from gpu_engine import power_markers
        # 4 lanes: side 1 uses Rage on the impact turn (setting RAGE via real set_rage, matching Showdown 24c80eef),
        # then order-11 Future Sight: 0 lands on living holder -> Atk +1; 1 misses -> 0; 2 hits Substitute -> 0; 3 KOs -> 0.
        rage_move = {'moves': [((1, 0, 0), self.RAGE_ID)]}
        lanes = [
            (SPLASH, merge(slot(1), rage_move)),
            (SPLASH, merge(slot(1), rage_move)),
            (SPLASH, merge(slot(1), rage_move, {'substitute_hp': [((1, 0), 80)]})),
            (SPLASH, merge(slot(1), rage_move, {'hp': [((1, 0), 50)]})),
        ]
        state = self.build(lanes)
        ch = self.chance(4)._replace(delayed_accuracy=jnp.asarray([[0, 0], [0, 99], [0, 0], [0, 0]], jnp.int32))
        out = self.step(state, jnp.zeros((4, 2), jnp.int32), self.rage_table, ch).state
        self.assertEqual(np.asarray(out.hp)[:, 1, 0].tolist(), [320 - IMPACT, 320, 320, 0])
        self.assertEqual(np.asarray(out.substitute_hp)[:, 1, 0].tolist(), [0, 0, 80 - IMPACT, 0])
        self.assertEqual(np.asarray(out.boosts)[:, 1, 0, power_markers.ATK].tolist(), [1, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
