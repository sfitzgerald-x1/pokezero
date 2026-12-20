"""Gen 3 batch W13 public-consequence audit, device leg: the Baton Pass carry (BatonPublicTests, BatonCarryPublicTests).

Moved verbatim from tests/test_gpu_engine_gen3_w13_public.py, whose module docstring states what is checked; the only
edit is the base class, base.DeviceHarness (the EAGER device harness, jax.disable_jit). The module is split so that no
light-tier shard runs every eager device class of the audit in one block.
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
    SPLASH, INGRAIN, CURSE, BATONPASS, GHOST, bits, merge, CURSED)


class BatonPublicTests(base.DeviceHarness, unittest.TestCase):
    def test_the_recipient_carries_ingrain(self):
        """Step 1 Ingrain (the bag gains it); step 2 Baton Pass (pauses); step 3 the pass to bench slot 1 (action 4): the
        recipient's public bag holds 'ingrain' for both observers. Control lane: Splash, Baton Pass, pass."""
        lanes = [(INGRAIN, {'moves': [((0, 0, 1), BATONPASS)]}), (SPLASH, {'moves': [((0, 0, 1), BATONPASS)]})]
        _, out, views = self.device(lanes, steps=((0, 1), (1, 1), (4, 0)))
        self.assertEqual(self.a(out.step.state.active)[:, 0].tolist(), [1, 1])
        self.assertEqual(self.bag(out, views, 0, 'ingrain'), [True, False])
        self.assertEqual(self.bag(out, views, 0, 'curse'), [False, False])
        # The other half: the passer (physical 0, now benched) keeps nothing for either observer (withdraw).
        self.assertEqual(self.departed_bag(out, views, 0, 0, 'ingrain'), [False, False])
        self.assertEqual(self.departed_bag(out, views, 0, 0, 'curse'), [False, False])


class BatonCarryPublicTests(base.DeviceHarness, unittest.TestCase):
    def test_a_pass_carries_public_curse_and_ingrain_only(self):
        """Step 1: lane 0 side 1 (Ghost) Curses side 0 (its slot 1); lane 1 side 0 Ingrains; lane 2 side 0 holds
        authored hidden CURSED | ROOTED that no line published. Step 2: side 0 Baton Pass (slot 1); step 3 the pass to
        bench slot 1. The recipient's bag: lane 0 curse, lane 1 ingrain (both observers), lane 2 nothing, though its
        hidden bits passed (the removed call-site patch wrote them from those hidden bits)."""
        pass_edits = {'moves': [((0, 0, 1), BATONPASS)]}
        lanes = [(SPLASH, merge(pass_edits, {'moves': [((1, 0, 1), CURSE)], 'types': [((1, 0, 0), GHOST)]})),
                 (INGRAIN, pass_edits),
                 (SPLASH, merge(pass_edits, bits(0, CURSED | w13.ROOTED)))]
        _, out, views = self.device(lanes, steps=((0, 1), (1, 0), (4, 0)))
        state = out.step.state
        self.assertEqual(self.a(state.active)[:, 0].tolist(), [1, 1, 1])
        self.assertEqual(self.bag(out, views, 0, 'curse'), [True, False, False])
        self.assertEqual(self.bag(out, views, 0, 'ingrain'), [False, True, False])
        self.assertEqual(self.bag(out, views, 0, 'nightmare'), [False, False, False])
        # The other half: the passer (physical 0, now benched) keeps nothing for either observer (withdraw).
        for name in ('curse', 'ingrain', 'nightmare'):
            self.assertEqual(self.departed_bag(out, views, 0, 0, name), [False, False, False], name)
        got = self.a(state.volatile)[:, 0, 1].astype(np.uint64)
        self.assertEqual([bool(v & CURSED) for v in got], [True, False, True])
        self.assertEqual([bool(v & w13.ROOTED) for v in got], [False, True, True])


if __name__ == '__main__':
    unittest.main()
