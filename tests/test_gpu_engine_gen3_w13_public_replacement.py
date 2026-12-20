"""Gen 3 batch W13 public-consequence audit, device leg: actual faint replacements of holders of the volatile facts
(W13 second amendment, item 3: FaintReplacementPublicTests, BatonThenFaintReplacementPublicTests).

Moved verbatim from tests/test_gpu_engine_gen3_w13_public.py, whose module docstring states what is checked; the only
edit is the base class, base.DeviceHarness (the EAGER device harness, jax.disable_jit). PASS stays in that module and is
imported from it. The module is split so that no light-tier shard runs every eager device class of the audit in one
block.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w13 as w13  # noqa: E402
import test_gpu_engine_gen3_w13_public as base  # noqa: E402
from test_gpu_engine_gen3_w13 import (  # noqa: E402
    SPLASH, TACKLE, INGRAIN, NIGHTMARE_MOVE, CURSE, GHOST, ASLEEP, HP, FOE, FASTER_FOE, GHOST_USER, merge, CURSED)
from test_gpu_engine_gen3_w13_public import PASS  # noqa: E402


class FaintReplacementPublicTests(base.DeviceHarness, unittest.TestCase):
    """An actual faint REPLACEMENT of a holder of the volatile facts (not a voluntary departure).

    Lane 0: side 0 (Ghost) Curses side 1 at 130 HP: the residual takes it to 50 (step 1), then to 0 on step 2 (side 0
    Splash, its slot 1): an END-OF-TURN faint, so side 1 is a forced_switch seat and step 3 is a replacement-only step.
    Lane 1: Nightmare into a sleeper (counter 5) at 130 HP, the same timing. Lane 2: side 1 Ingrains at 1 HP (+20 -> 21,
    step 1), then side 0's Tackle (its slot 1) KOs it on step 2: a MID-TURN faint, so the turn pauses (pending_residual)
    and step 3's replacement completes it. Step 3: side 1 sends bench slot 1 (action 4).
    The fainted holder's public bag is emptied (engine_device_public_hooks.faint_clear) and the replacement's bag is empty
    for both observers; the hidden ROOTED / NIGHTMARE / CURSED neither stay on the fainted mon (FAINT_CLEAR) nor reach
    the replacement (only a Baton Pass copies: transition.py passes baton_copy `do_switch & _device_baton`)."""

    HELD = w13.ROOTED | w13.NIGHTMARE | CURSED
    LANES = [(CURSE, merge(GHOST_USER, HP(1, 130))), (NIGHTMARE_MOVE, merge(ASLEEP(1), HP(1, 130))),
             (SPLASH, merge(FOE(INGRAIN), HP(1, 1), {'moves': [((0, 0, 1), TACKLE)]}))]
    STEPS = ((0, 0), (1, 0), (0, 4))

    def test_the_replacement_carries_nothing(self):
        _, one, views1 = self.device(self.LANES, steps=self.STEPS[:1])
        # Control: each fact was public before the faint.
        self.assertEqual(self.bag(one, views1, 1, 'curse'), [True, False, False])
        self.assertEqual(self.bag(one, views1, 1, 'nightmare'), [False, True, False])
        self.assertEqual(self.bag(one, views1, 1, 'ingrain'), [False, False, True])
        self.assertEqual(self.a(one.step.state.hp)[:, 1, 0].tolist(), [50, 50, 21])
        # Both replacement kinds are reached.
        _, two, _ = self.device(self.LANES, steps=self.STEPS[:2])
        self.assertEqual(self.a(two.step.state.hp)[:, 1, 0].tolist(), [0, 0, 0])
        # forced_switch marks every seat whose active is at 0 HP (transition.py's final forced_switch); pending_residual
        # separates the mid-turn pause (lane 2) from the end-of-turn requests (lanes 0, 1).
        self.assertEqual(self.a(two.step.state.forced_switch)[:, 1].tolist(), [True, True, True])
        self.assertEqual(self.a(two.step.state.pending_residual).tolist(), [False, False, True])
        _, three, views3 = self.device(self.LANES, steps=self.STEPS)
        state = three.step.state
        self.assertEqual(self.a(state.active)[:, 1].tolist(), [1, 1, 1])
        self.assertEqual(self.a(state.pending_residual).tolist(), [False] * 3)
        for name in ('curse', 'nightmare', 'ingrain'):
            self.assertEqual(self.bag(three, views3, 1, name), [False] * 3, name)
        # The fainted holder's own public slot keeps nothing (the carry itself, not only the readout).
        slot = self.a(three.trackers.physical_to_public)[:, 1, 0]
        fainted = self.a(three.trackers.public_volatiles)[np.arange(3), 1, slot]
        for name in ('curse', 'nightmare', 'ingrain'):
            self.assertEqual(fainted[:, self.col[name]].tolist(), [False] * 3, name)
        hidden = self.a(state.volatile)[:, 1, :2].astype(np.uint64) & np.uint64(self.HELD)
        self.assertEqual(hidden.tolist(), [[0, 0]] * 3)


class BatonThenFaintReplacementPublicTests(base.DeviceHarness, unittest.TestCase):
    """The Baton facts through an actual forced / faint replacement after a pass.

    Lane 0: step 1 side 1 (Ghost, Speed 400) Curses side 0 (the bag gains 'curse'); step 2 side 1's second Curse fails
    and side 0 Baton Passes (its slot 1); step 3 the pass to bench slot 1 (action 4, 50 HP): the recipient takes the
    passed Curse and its residual KOs it, an END-OF-TURN faint (forced_switch); step 4 the replacement, bench slot 2
    (action 5: bench_indices of active 1 is 0, 2, 3, 4, 5). Lane 1: step 1 side 0 Ingrains (side 1 Tackles); step 2
    side 0 Baton Passes first and side 1's Tackle stays queued; step 3 the pass to bench slot 1 (1 HP, it takes ROOTED
    and the public 'ingrain'); the queued Tackle KOs it: a SECOND pause of the same turn (replacement_count 1);
    step 4 the replacement (bench slot 2) completes the turn. The replacement's bag holds neither fact (both observers)
    and its hidden bits are clear: a faint replacement is not a Baton Pass."""

    LANES = [(SPLASH, merge(FASTER_FOE, FOE(CURSE), {'types': [((1, 0, 0), GHOST)]}, PASS, {'hp': [((0, 1), 50)]})),
             (INGRAIN, merge(FOE(TACKLE), PASS, {'hp': [((0, 1), 1)]}))]
    STEPS = ((0, 0), (1, 0), (4, 0), (5, 0))

    def test_the_replacement_after_a_pass_carries_nothing(self):
        _, three, _ = self.device(self.LANES, steps=self.STEPS[:3])
        state = three.step.state
        self.assertEqual(self.a(state.active)[:, 0].tolist(), [1, 1])
        self.assertEqual(self.a(state.hp)[:, 0, 1].tolist(), [0, 0])   # lane 0: only the passed CURSED can deal it
        self.assertEqual(self.a(state.forced_switch)[:, 0].tolist(), [True, True])
        self.assertEqual(self.a(state.pending_residual).tolist(), [False, True])   # end-of-turn vs a second pause
        self.assertEqual(self.a(state.replacement_count).tolist(), [0, 1])
        _, four, views4 = self.device(self.LANES, steps=self.STEPS)
        state = four.step.state
        self.assertEqual(self.a(state.active)[:, 0].tolist(), [2, 2])
        self.assertEqual(self.a(state.pending_residual).tolist(), [False, False])
        for name in ('curse', 'ingrain', 'nightmare'):
            self.assertEqual(self.bag(four, views4, 0, name), [False, False], name)
        hidden = self.a(state.volatile)[:, 0, :3].astype(np.uint64) & np.uint64(w13.ROOTED | CURSED)
        self.assertEqual(hidden.tolist(), [[0, 0, 0]] * 2)


if __name__ == '__main__':
    unittest.main()
