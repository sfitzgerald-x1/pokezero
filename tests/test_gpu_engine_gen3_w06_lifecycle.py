"""Gen 3 batch W06 part a (M03) lifecycle: Baton Pass, departure, faint, the insertion stamps and clock, the external
recharge answer, the slot order, the oldest answerer, the Encore / Metronome concurrent-lock counterexample (state level)
and the single-turn half of the fatigue draw's saved policy.

Binding rulings: docs/gen3/WIRE-RULINGS.md M03.R1 (concurrent locks), R5 (clear on departure and faint), R6 / R8 / R10
(Baton Pass copies the live locks with their stamps and payloads, both external stamps and the recharge payload, clears
the departing holder, never Defense Curl), R8 (oldest answerer; the external recharge answer kept), P4 (lock_fatigue
saved policy).

The repeated suspension (suspended -> suspended -> resumed) of lock_fatigue_draws is in
tests/test_gpu_engine_gen3_w06_storage.py, and with a differing multihit copy in tests/test_gpu_engine_gen3_int_wave5.py.
The real Encore -> Metronome -> Uproar / Rollout sequence needs Metronome (unported here) and stays a forced simulator
comparison fixture.
"""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))
# The sibling module imports no JAX at import time (its harness imports it in setUpClass), so this works without JAX.
from test_gpu_engine_gen3_w06 import (  # noqa: E402
    StepHarness, lock, merge, THRASH, ROLLOUT, UPROAR, BIDE, TACKLE, SPLASH)


class SlotOrderTests(unittest.TestCase):
    """M03 slot order and Bide's source domain (no JAX: the module constants)."""
    def test_slots_and_bide_source(self):
        from gpu_engine import locked_moves as L
        self.assertEqual((L.SLOT_LOCKEDMOVE, L.SLOT_ROLLOUT, L.SLOT_ICEBALL, L.SLOT_UPROAR, L.SLOT_BIDE, L.N_SLOTS),
                         (0, 1, 2, 3, 4, 5))
        self.assertEqual((L.BIDE_SOURCE_NONE, L.BIDE_SOURCE_SELF), (-1, 6))
        self.assertEqual(L.DEFENSE_CURL, 1 << 11)
        from gpu_engine import state, baton
        self.assertEqual((state.LOCK_SOURCE_CHARGE, state.LOCK_SOURCE_RECHARGE), (L.N_SLOTS, L.N_SLOTS + 1))
        # M03.R6: the named M03 constant is OR'd into the copy mask and carries no Defense Curl bit.
        self.assertEqual(baton.M03_BATON_COPY, 0)
        self.assertEqual(baton.BATON_VOLATILE_COPY & L.DEFENSE_CURL, 0)
        self.assertEqual(baton.BATON_VOLATILE_COPY | baton.M03_BATON_COPY, baton.BATON_VOLATILE_COPY)

    def test_the_faint_union_names_every_lock_leaf(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))
        text = ast.unparse(tree)
        self.assertIn('for name in LOCK_SLOT_LEAVES', text)
        self.assertIn("for name in LOCK_MON_LEAVES if name != 'bide_source'", text)
        self.assertIn('bide_source=jnp.where(work.hp > 0, work.bide_source, locks.BIDE_SOURCE_NONE)', text)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LifecycleTests(StepHarness, unittest.TestCase):
    def holder(self, n=1):
        """Side 0 mon 0 holding lockedmove (stamp 1), uproar (stamp 2), bide (stamp 3; 40 from party 2), a live
        twoturnmove (charge_move Tackle, stamp 4), mustrecharge (1, stamp 5), clock 5, Defense Curl."""
        L = self.locks
        e = merge(lock(0, L.SLOT_LOCKEDMOVE, THRASH, 2, aux=3, stamp=1), lock(0, L.SLOT_UPROAR, UPROAR, 3, stamp=2),
                  lock(0, L.SLOT_BIDE, BIDE, 2, stamp=3),
                  {'bide_damage': [((0, 0), 40)], 'bide_source': [((0, 0), 2)], 'lock_clock': [((0, 0), 5)],
                   'charge_move': [((0, 0), TACKLE)], 'charge_counter': [((0, 0), 1)], 'charge_stamp': [((0, 0), 4)],
                   'recharge_counter': [((0, 0), 1)], 'recharge_stamp': [((0, 0), 5)],
                   'volatile': [((0, 0), L.DEFENSE_CURL)]})
        return self.build([(SPLASH, e)] * n)

    def test_baton_copies_live_locks_payloads_stamps_clock_and_clears_the_passer(self):
        import jax.numpy as j
        from gpu_engine import baton
        s = self.holder(2)
        out = baton.copy_to_recipient(s, 0, j.asarray([1, 1]), eligible=j.asarray([True, False]))
        for name in ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp'):
            got = np.asarray(getattr(out, name))
            src = np.asarray(getattr(s, name))
            self.assertEqual(got[0, 0, 1].tolist(), src[0, 0, 0].tolist(), name)   # recipient (mon 1) got the copy
            self.assertFalse(got[0, 0, 0].any(), name)                             # passer cleared
            self.assertEqual(got[1].tolist(), src[1].tolist(), name)               # ineligible lane untouched
        for name, want in (('lock_clock', 5), ('bide_damage', 40), ('bide_source', 2), ('charge_stamp', 4),
                           ('recharge_stamp', 5), ('recharge_counter', 1), ('charge_move', TACKLE)):
            self.assertEqual(int(np.asarray(getattr(out, name))[0, 0, 1]), want, name)
        self.assertEqual(int(np.asarray(out.bide_source)[0, 0, 0]), -1)
        # No Defense Curl on the recipient.
        self.assertEqual(int(np.asarray(out.volatile)[0, 0, 1]) & self.locks.DEFENSE_CURL, 0)
        # The recipient's getLockedMove keeps the same oldest answerer (lockedmove, stamp 1).
        from gpu_engine.state import get_locked_move
        out = out._replace(active=out.active.at[0, 0].set(1))
        choice = get_locked_move(out)
        self.assertEqual((int(choice.move[0, 0]), int(choice.source[0, 0])), (THRASH, self.locks.SLOT_LOCKEDMOVE))

    def test_departure_clears_every_lock_leaf(self):
        import jax.numpy as j
        from gpu_engine import entry
        out = entry.depart(self.holder(), 0, None, eligible=j.asarray([True]))
        for name in ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp', 'lock_clock', 'bide_damage',
                     'charge_stamp', 'recharge_stamp', 'charge_move', 'recharge_counter', 'volatile'):
            self.assertFalse(np.asarray(getattr(out, name))[0, 0, 0].any(), name)
        self.assertEqual(int(np.asarray(out.bide_source)[0, 0, 0]), -1)

    def test_faint_clears_every_lock_leaf(self):
        L = self.locks
        # Side 1 holds Rollout (stamp 1) and Bide at 1 HP; side 0 (faster) Tackles it first.
        e = merge(lock(1, L.SLOT_ROLLOUT, ROLLOUT, 1, aux=2, stamp=1), lock(1, L.SLOT_BIDE, BIDE, 2, stamp=2),
                  {'hp': [((1, 0), 1)], 'bide_damage': [((1, 0), 9)], 'bide_source': [((1, 0), 0)],
                   'volatile': [((1, 0), L.DEFENSE_CURL)]})
        s = self.play(self.build([(TACKLE, e)]), self.chance(1))
        self.assertEqual(int(self.at(s, 'hp', 1)[0]), 0)
        for name in ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp', 'lock_clock', 'bide_damage',
                     'charge_stamp', 'recharge_stamp'):
            self.assertFalse(np.asarray(getattr(s, name))[0, 1, 0].any(), name)
        self.assertEqual(int(self.at(s, 'bide_source', 1)[0]), -1)
        self.assertEqual(int(self.at(s, 'volatile', 1)[0]) & L.DEFENSE_CURL, 0)

    def test_external_starts_take_stamps_from_the_same_clock_and_end_with_their_payloads(self):
        import jax.numpy as j
        L = self.locks
        before = self.build([(SPLASH, lock(0, L.SLOT_UPROAR, UPROAR, 3, stamp=1))] * 2)
        after = before._replace(charge_move=before.charge_move.at[0, 0, 0].set(TACKLE),
                                recharge_counter=before.recharge_counter.at[1, 0, 0].set(2))
        out = self.t._lock_stamp_starts(before, after, 0)
        self.assertEqual(np.asarray(out.charge_stamp)[:, 0, 0].tolist(), [2, 0])
        self.assertEqual(np.asarray(out.recharge_stamp)[:, 0, 0].tolist(), [0, 2])
        self.assertEqual(np.asarray(out.lock_clock)[:, 0, 0].tolist(), [2, 2])
        ended = self.t._lock_stamp_ends(out._replace(charge_move=j.zeros_like(out.charge_move)))
        self.assertFalse(np.asarray(ended.charge_stamp).any())
        self.assertEqual(np.asarray(ended.recharge_stamp)[:, 0, 0].tolist(), [0, 2])

    def test_external_recharge_answer_and_oldest_answerer(self):
        from gpu_engine.state import get_locked_move, LOCK_SOURCE_RECHARGE, LOCK_SOURCE_CHARGE
        L = self.locks
        older_recharge = merge(lock(0, L.SLOT_UPROAR, UPROAR, 3, stamp=2),
                               {'recharge_counter': [((0, 0), 1)], 'recharge_stamp': [((0, 0), 1)]})
        younger_recharge = merge(lock(0, L.SLOT_UPROAR, UPROAR, 3, stamp=1),
                                 {'recharge_counter': [((0, 0), 1)], 'recharge_stamp': [((0, 0), 2)]})
        older_lock_than_charge = merge(lock(0, L.SLOT_ROLLOUT, ROLLOUT, 1, aux=1, stamp=1),
                                       {'charge_move': [((0, 0), TACKLE)], 'charge_counter': [((0, 0), 1)],
                                        'charge_stamp': [((0, 0), 2)]})
        older_charge = merge(lock(0, L.SLOT_ROLLOUT, ROLLOUT, 1, aux=1, stamp=2),
                             {'charge_move': [((0, 0), TACKLE)], 'charge_counter': [((0, 0), 1)],
                              'charge_stamp': [((0, 0), 1)]})
        s = self.build([(SPLASH, older_recharge), (SPLASH, younger_recharge), (SPLASH, older_lock_than_charge),
                        (SPLASH, older_charge), (SPLASH, {})])
        c = get_locked_move(s)
        self.assertEqual(np.asarray(c.held)[:, 0].tolist(), [True, True, True, True, False])
        self.assertEqual(np.asarray(c.source)[:, 0].tolist(),
                         [LOCK_SOURCE_RECHARGE, L.SLOT_UPROAR, L.SLOT_ROLLOUT, LOCK_SOURCE_CHARGE, L.SLOT_NONE])
        # The recharge answer is kept although its transport move is 0.
        self.assertEqual(np.asarray(c.move)[:, 0].tolist(), [0, UPROAR, ROLLOUT, TACKLE, 0])

    def test_encore_metronome_counterexample_state_level(self):
        """M03.R1: Metronome called Uproar (stamp 1), then (Encore-overridden) Metronome called Rollout (stamp 2). Both
        volatiles live; the oldest (Uproar) decides the locked choice; the turn is PP-exempt whatever move executes."""
        L = self.locks
        from gpu_engine.state import get_locked_move, active_lock
        e = merge(lock(0, L.SLOT_UPROAR, UPROAR, 2, stamp=1), lock(0, L.SLOT_ROLLOUT, ROLLOUT, 1, aux=1, stamp=2),
                  {'lock_clock': [((0, 0), 2)]})
        s = self.build([(SPLASH, e)])
        c = get_locked_move(s)
        self.assertEqual((int(c.move[0, 0]), int(c.source[0, 0])), (UPROAR, L.SLOT_UPROAR))
        self.assertTrue(bool(L.pp_exempt(active_lock(s, 0))[0]))
        out = self.play(s, self.chance(1))
        self.assertEqual(np.asarray(out.pp)[0, 0, 0, 0], 10)
        # The Rollout volatile (hitCount 1, duration 1) ends at the tail; Uproar ticks at 10/11 (2 -> 1).
        self.assertEqual(self.slot(out, 'locked_move', 0, L.SLOT_ROLLOUT).tolist(), [0])
        self.assertEqual(self.slot(out, 'locked_counter', 0, L.SLOT_UPROAR).tolist(), [1])

    def test_fatigue_draw_is_never_read_on_an_ordinary_turn_without_fatigue(self):
        """A completed turn zeroes the saved leaf whatever the input (single-turn half of the saved policy)."""
        L = self.locks
        s = self.build([(THRASH, {'lock_fatigue_draws': [((0,), 3)]})])
        out = self.play(s, self.chance(1, fatigue=2))
        self.assertFalse(np.asarray(out.lock_fatigue_draws).any())
        self.assertEqual(int(self.at(out, 'confusion_counter', 0)[0]), 0)
        self.assertEqual(self.slot(out, 'locked_move', 0, L.SLOT_LOCKEDMOVE).tolist(), [THRASH])


if __name__ == '__main__':
    unittest.main()
