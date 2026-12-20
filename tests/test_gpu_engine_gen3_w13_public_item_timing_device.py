"""Gen 3 batch W13 public-consequence audit, device leg: each W13 HP line against the device's pre-item snapshot rule
(W13 second amendment, item 4: NegativeItemTimingDeviceTests; its host twin, NegativeItemTimingHostTests, stays in
tests/test_gpu_engine_gen3_w13_public.py).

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
    SPLASH, INGRAIN, NIGHTMARE_MOVE, CURSE, ASLEEP, HP, GHOST_USER)
from test_gpu_engine_gen3_w13_public import percent  # noqa: E402


class NegativeItemTimingDeviceTests(base.DeviceHarness, unittest.TestCase):
    """The device's pre-item snapshot (trackers.negative_items.percent at the active's public slot) after one real step.
    The initial switch-in sets it (install: HP_ACTION). 0 Ingrain at 100 HP: the residual heal (HP_PRE_ITEM) moves it
    32 -> 38. 1 Ghost Curse: the user's cost (HP_ACTION) moves the user's to 50; the target's residual -80 (HP_POST_ITEM)
    leaves the target's at 100 while its public HP shows 75. 2 Nightmare into a sleeper: the same, post-item. 3 control
    (Splash at 100 HP): 32 throughout. A post-item class for Ingrain would leave lane 0 at 32; a pre-item one for
    Nightmare / Curse would move lanes 1-2's target to 75."""

    def snapshot(self, trackers, side):
        slot = self.a(trackers.active_slot)[:, side]
        return self.a(trackers.negative_items.percent)[np.arange(len(slot)), side, slot].tolist()

    def test_each_w13_hp_line_against_the_snapshot_rule(self):
        lanes = [(INGRAIN, HP(0, 100)), (CURSE, GHOST_USER), (NIGHTMARE_MOVE, ASLEEP(1)), (SPLASH, HP(0, 100))]
        init, out, _ = self.device(lanes)
        self.assertEqual(self.snapshot(init.trackers, 0), [percent(100), 100, 100, percent(100)])
        self.assertEqual(self.snapshot(init.trackers, 1), [100] * 4)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [120, 160, 320, 100])
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [320, 240, 240, 320])
        self.assertEqual(self.snapshot(out.trackers, 0), [percent(120), percent(160), 100, percent(100)])
        self.assertEqual(self.snapshot(out.trackers, 1), [100] * 4)
        self.assertEqual(self.public_hp(out, 1), [100, percent(240), percent(240), 100])
        self.assertEqual((percent(100), percent(120), percent(160)), (32, 38, 50))


if __name__ == '__main__':
    unittest.main()
