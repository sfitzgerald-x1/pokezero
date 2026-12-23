"""Gen 3 wave 5 integration: W06's locks (M03) with the batches already in the tree, through the real step.

- W05 multi-hit x Bide (M03.R4 x M01.R3): each hit is its own Damage event on a Bide holder, so the stored total is the sum
  of every hit that reached the Pokemon; the hits a Substitute took add nothing, the hits after it breaks do.
- W05 multihit_draws x W06 lock_fatigue_draws on one suspended turn: both saved copies are kept and each is replayed by its
  own reader; the fresh inputs of the resuming step are not read.
- W13 Nightmare x Uproar: the wake ends Nightmare with the sleep.

The harness and move rows are tests/test_gpu_engine_gen3_w06.py's; three moves are appended, so its move ids are unchanged.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))

import test_gpu_engine_gen3_w06 as w06  # noqa: E402  (module only, so its tests are not collected again here)
from test_gpu_engine_gen3_w06 import BIDE, FIGHTING, MOVES, NORMAL, SPLASH, THRASH, UPROAR, lock, merge  # noqa: E402

BATONPASS, FURYATTACK, DOUBLEKICK = range(len(MOVES), len(MOVES) + 3)
TWO_HITS, FIVE_HITS = 0, 7          # indices into the count sample (2, 2, 2, 3, 3, 3, 4, 5)


def metadata():
    meta = w06.transition_metadata()

    def row(name, power, typ, category, accuracy, flags, pp):
        return dict(id=name, base_power=power, type=typ, source_type=w06.TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=0, flags=flags)
    contact = {'protect': 1, 'mirror': 1, 'contact': 1}
    meta['vocabulary'] = dict(meta['vocabulary'], moves=list(MOVES) + ['batonpass', 'furyattack', 'doublekick'])
    meta['moves'] = list(meta['moves']) + [row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, 40),
                                           row('furyattack', 15, NORMAL, 'Physical', 85, contact, 20),
                                           row('doublekick', 30, FIGHTING, 'Physical', 100, contact, 30)]
    return meta


class Wave5Harness(w06.StepHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(metadata())

    def rolls(self, counts, fatigue=0):
        """Every hit lands with no crit and the maximum damage roll, so all hits of one lane deal the same damage; `counts`
        is each lane's count index, for both sides; `fatigue` an int or an [n,2] list."""
        import jax.numpy as j
        n = len(counts)
        bank = np.zeros((n, 2, 20), np.int32)
        bank[:, :, 0] = np.asarray(counts)[:, None]
        bank[:, :, 1:9] = 15
        bank[:, :, 11] = 99
        bank[:, :, 12:16] = 59
        base = self.chance(n)
        return base._replace(effect=base.effect.at[:, :, 1].set(15), multihit=j.asarray(bank),
                             lock_fatigue=j.asarray(np.broadcast_to(np.asarray(fatigue, np.int32), (n, 2))))

    def lost(self, s, side, mon=0):
        return (320 - self.at(s, 'hp', side, mon)).tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BideMultiHitTests(Wave5Harness, unittest.TestCase):
    """Side 0 attacks first; side 1 holds a non-final Bide that has stored nothing yet."""

    def holder(self, *edits):
        return merge(lock(1, self.locks.SLOT_BIDE, BIDE, 3), {'bide_source': [((1, 0), -1)]}, *edits)

    def test_every_hit_adds_its_own_damage(self):
        lanes = [(FURYATTACK, self.holder()), (FURYATTACK, self.holder()), (DOUBLEKICK, self.holder())]
        s = self.play(self.build(lanes), self.rolls([TWO_HITS, FIVE_HITS, FIVE_HITS]))
        lost = self.lost(s, 1)
        self.assertGreater(lost[0], 0)
        self.assertGreater(lost[2], 0)
        self.assertEqual(lost[0] * 5, lost[1] * 2)                          # nonvacuity: two hits against five
        self.assertEqual(self.at(s, 'bide_damage', 1).tolist(), lost)       # the whole total, not hit 1's
        self.assertEqual(self.at(s, 'bide_source', 1).tolist(), [0, 0, 0])
        self.assertEqual(self.slot(s, 'locked_move', 1, self.locks.SLOT_BIDE).tolist(), [BIDE] * 3)

    def test_only_hits_past_the_substitute_are_stored(self):
        single = self.play(self.build([(FURYATTACK, self.holder())]), self.rolls([FIVE_HITS]))
        hit = self.lost(single, 1)[0] // 5
        self.assertGreater(hit, 1)
        # A Substitute with one HP more than a hit's damage takes hits 1 and 2; hits 3-5 reach the holder. One that
        # outlasts all five hits leaves nothing stored and no source.
        lanes = [(FURYATTACK, self.holder({'substitute_hp': [((1, 0), hit + 1)]})),
                 (FURYATTACK, self.holder({'substitute_hp': [((1, 0), 5 * hit + 1)]}))]
        s = self.play(self.build(lanes), self.rolls([FIVE_HITS, FIVE_HITS]))
        self.assertEqual(self.lost(s, 1), [3 * hit, 0])
        self.assertEqual(self.at(s, 'bide_damage', 1).tolist(), [3 * hit, 0])
        self.assertEqual(self.at(s, 'bide_source', 1).tolist(), [0, -1])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [0, 1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MixedSuspensionTests(Wave5Harness, unittest.TestCase):
    """Side 0 (faster) Baton Passes; side 1 stays queued, the turn pauses, and side 0 resumes into bench slot 1 (action 4).
    Lane 0: side 1 is locked into Thrash, whose lock ends this turn (the lock_fatigue reader). Lane 1: side 1 has Fury
    Attack queued (the multihit count reader)."""
    SAVED, FRESH = [[2, 0], [1, 3]], [[1, 3], [2, 0]]

    def paused(self):
        lanes = [(BATONPASS, lock(1, self.locks.SLOT_LOCKEDMOVE, THRASH, 1, aux=1)),
                 (BATONPASS, {'moves': [((1, 0, 0), FURYATTACK)]})]
        chance = self.rolls([TWO_HITS, TWO_HITS], self.SAVED)
        s = self.play(self.build(lanes, foe_move=THRASH), chance)
        self.assertEqual(np.asarray(s.pending_residual).tolist(), [True, True])
        np.testing.assert_array_equal(np.asarray(s.multihit_draws), np.asarray(chance.multihit))
        np.testing.assert_array_equal(np.asarray(s.lock_fatigue_draws), self.SAVED)
        return s

    def resume(self, s):
        return self.play(s, self.rolls([FIVE_HITS, FIVE_HITS], self.FRESH), actions=[[4, 0], [4, 0]])

    def test_each_saved_copy_is_replayed_by_its_own_reader(self):
        import jax.numpy as j
        paused = self.paused()
        out = self.resume(paused)
        self.assertEqual(np.asarray(out.pending_residual).tolist(), [False, False])
        self.assertEqual(self.at(out, 'confusion_counter', 1).tolist(), [2 + self.SAVED[0][1], 0])
        self.assertFalse(np.asarray(out.multihit_draws).any())               # both copies are zeroed on completion
        self.assertFalse(np.asarray(out.lock_fatigue_draws).any())
        two = self.lost(out, 0, mon=1)[1]
        self.assertGreater(two, 0)
        # Changing one saved copy moves only its own reader.
        fatigue = self.resume(paused._replace(lock_fatigue_draws=j.asarray(self.FRESH, j.int32)))
        self.assertEqual(self.at(fatigue, 'confusion_counter', 1).tolist(), [2 + self.FRESH[0][1], 0])
        self.assertEqual(self.lost(fatigue, 0, mon=1), self.lost(out, 0, mon=1))
        count = self.resume(paused._replace(multihit_draws=paused.multihit_draws.at[:, :, 0].set(FIVE_HITS)))
        self.assertEqual(self.lost(count, 0, mon=1)[1] * 2, two * 5)
        self.assertEqual(self.at(count, 'confusion_counter', 1).tolist(), self.at(out, 'confusion_counter', 1).tolist())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UproarNightmareTests(Wave5Harness, unittest.TestCase):
    def test_the_wake_ends_nightmare(self):
        from gpu_engine.residual_volatiles import NIGHTMARE
        asleep = {'status': [((1, 0), self.m.SLP)], 'status_counter': [((1, 0), 3)]}
        haunted = merge(asleep, {'volatile': [((1, 0), NIGHTMARE)]})
        s = self.play(self.build([(UPROAR, haunted), (UPROAR, asleep), (SPLASH, haunted)]), self.chance(3, duration=1))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [0, 0, self.m.SLP])
        self.assertEqual(((self.at(s, 'volatile', 1) & NIGHTMARE) != 0).tolist(), [False, False, True])
        lost = self.lost(s, 1)
        self.assertEqual(lost[0], lost[1])                                   # no Nightmare damage after the wake
        self.assertGreater(lost[2], 0)                                       # nonvacuity: it does damage a sleeper


if __name__ == '__main__':
    unittest.main()
