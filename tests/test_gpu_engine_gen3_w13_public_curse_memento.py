"""Gen 3 batch W13 public-consequence audit, device leg: Ghost Curse and Memento (CursePublicTests, MementoPublicTests).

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
import test_gpu_engine_gen3_w13_public as base  # noqa: E402
from test_gpu_engine_gen3_w13 import (  # noqa: E402
    CURSE, MEMENTO, PROTECT, SUB, FOE, GHOST_USER, bits, merge, CURSED)
from test_gpu_engine_gen3_w13_public import percent  # noqa: E402


class CursePublicTests(base.DeviceHarness, unittest.TestCase):
    def test_start_cost_residual_and_failures(self):
        """0 Ghost Curse: 'curse' on the target, the user's public HP 50 (cost 160), the target's 75 (residual 80). 1 a
        Substitute: nothing. 2 an already-cursed target (the bag empty): -fail, no cost, no -start (the hidden bit still
        deals 80). 3 a non-Ghost Curse: no volatile, the user's stages +1 / +1 / -1."""
        lanes = [(CURSE, GHOST_USER), (CURSE, merge(GHOST_USER, SUB(1, 80))), (CURSE, merge(GHOST_USER, bits(1, CURSED))),
                 (CURSE, {})]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 1, 'curse'), [True, False, False, False])
        self.assertEqual(self.public_hp(out, 0), [50, 100, 100, 100])
        self.assertEqual(self.public_hp(out, 1), [percent(240), 100, percent(240), 100])
        self.assertEqual(self.a(out.trackers.boosts)[3, 0, 0, :5].tolist(), [1, 1, 0, 0, -1])
        self.assertFalse(self.a(out.trackers.boosts)[:3, 0, 0].any())


class MementoPublicTests(base.DeviceHarness, unittest.TestCase):
    def test_drop_faint_and_controls(self):
        """0 Memento: the target's carried stages -2 Atk / -2 SpA, the user's public HP 0. 1 the target's Protect, 2 a
        Substitute: no drop, the user stays at 100."""
        lanes = [(MEMENTO, {}), (MEMENTO, FOE(PROTECT)), (MEMENTO, SUB(1, 80))]
        _, out, views = self.device(lanes)
        state, t = out.step.state, out.trackers
        self.assertEqual(self.a(state.boosts)[:, 1, 0, [0, 2]].tolist(), [[-2, -2], [0, 0], [0, 0]])
        np.testing.assert_array_equal(self.a(t.boosts)[:, 1, 0], self.a(state.boosts)[:, 1, 0])
        self.assertEqual(self.public_hp(out, 0), [0, 100, 100])
        # Both observers read the carried stages: the foe view of observer 0 is side 1's active.
        slot = self.a(views[0].active).argmax(axis=1)
        np.testing.assert_array_equal(self.a(views[0].boosts)[np.arange(3), slot], self.a(t.boosts)[:, 1, 0])


if __name__ == '__main__':
    unittest.main()
