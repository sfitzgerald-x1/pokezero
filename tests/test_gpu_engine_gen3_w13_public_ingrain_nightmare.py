"""Gen 3 batch W13 public-consequence audit, device leg: Ingrain and Nightmare (IngrainPublicTests,
NightmarePublicTests).

Moved verbatim from tests/test_gpu_engine_gen3_w13_public.py, whose module docstring states what is checked; the only
edit is the base class, base.DeviceHarness (the EAGER device harness, jax.disable_jit). The module is split so that no
light-tier shard runs every eager device class of the audit in one block.
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w13 as w13  # noqa: E402
import test_gpu_engine_gen3_w13_public as base  # noqa: E402
from test_gpu_engine_gen3_w13 import (  # noqa: E402
    SPLASH, INGRAIN, NIGHTMARE_MOVE, ASLEEP, SUB, HP, bits, merge)
from test_gpu_engine_gen3_w13_public import percent  # noqa: E402


class IngrainPublicTests(base.DeviceHarness, unittest.TestCase):
    def test_start_and_heal(self):
        """0 Ingrain at 100 HP: 'ingrain' in the bag for both observers, public HP after the -heal 120. 1 a duplicate
        (ROOTED authored, the bag empty at start): -fail prints no -start, so the bag stays empty while the hidden bit
        heals. 2 control Splash: nothing."""
        lanes = [(INGRAIN, HP(0, 100)), (INGRAIN, merge(HP(0, 100), bits(0, w13.ROOTED))), (SPLASH, HP(0, 100))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 0, 'ingrain'), [True, False, False])
        self.assertEqual(self.public_hp(out, 0), [percent(120), percent(120), percent(100)])
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [INGRAIN, INGRAIN, SPLASH])


class NightmarePublicTests(base.DeviceHarness, unittest.TestCase):
    def test_start_damage_failures_and_the_silent_end(self):
        """Step 1: 0 Nightmare into a sleeper (counter 2): -start, residual -80 (public 75). 1 awake target: -fail. 2 behind
        a Substitute: -fail. 3 an evasion +6 sleeper: accuracy true, it still lands (the miss control). Step 2 (Splash):
        lane 0's sleeper wakes (counter 1 -> 0) and the bag drops 'nightmare' with no damage; lane 3 (counter 5) keeps it
        and takes another 80."""
        lanes = [(NIGHTMARE_MOVE, ASLEEP(1, 2)), (NIGHTMARE_MOVE, {}), (NIGHTMARE_MOVE, merge(ASLEEP(1), SUB(1, 80))),
                 (NIGHTMARE_MOVE, merge(ASLEEP(1), {'boosts': [((1, 0, 6), 6)]}))]
        _, one, views1 = self.device(lanes)
        self.assertEqual(self.bag(one, views1, 1, 'nightmare'), [True, False, False, True])
        self.assertEqual(self.public_hp(one, 1), [percent(240), 100, 100, percent(240)])
        _, two, views2 = self.device(lanes, steps=((0, 0), (1, 0)))
        self.assertEqual(self.bag(two, views2, 1, 'nightmare'), [False, False, False, True])
        self.assertEqual(self.public_hp(two, 1), [percent(240), 100, 100, percent(160)])


if __name__ == '__main__':
    unittest.main()
