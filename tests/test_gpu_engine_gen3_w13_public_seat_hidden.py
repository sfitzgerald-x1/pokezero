"""Gen 3 batch W13 public-consequence audit, device leg: both seat orders and the hidden-state twin
(SeatOrderPublicTests, HiddenStateNonLeakTests).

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
import test_gpu_engine_gen3_w13_public as base  # noqa: E402
from test_gpu_engine_gen3_w13 import (  # noqa: E402
    SPLASH, TACKLE, INGRAIN, NIGHTMARE_MOVE, CURSE, MEMENTO, PROTECT, GROWL, GHOST, ASLEEP, SUB, HP, FOE, FASTER_FOE,
    GHOST_USER, merge)
from test_gpu_engine_gen3_w13_public import percent  # noqa: E402


class SeatOrderPublicTests(base.DeviceHarness, unittest.TestCase):
    def test_a_faster_side_one_user_publishes_the_mirror_facts(self):
        """The members used by side 1 at Speed 400 against side 0 (Splash): the same facts with the sides exchanged."""
        lanes = [(SPLASH, merge(FASTER_FOE, FOE(INGRAIN), {'hp': [((1, 0), 100)]})),
                 (SPLASH, merge(FASTER_FOE, FOE(NIGHTMARE_MOVE), ASLEEP(0))),
                 (SPLASH, merge(FASTER_FOE, FOE(CURSE), {'types': [((1, 0, 0), GHOST)]}))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 1, 'ingrain'), [True, False, False])
        self.assertEqual(self.bag(out, views, 0, 'nightmare'), [False, True, False])
        self.assertEqual(self.bag(out, views, 0, 'curse'), [False, False, True])
        self.assertEqual(self.public_hp(out, 1), [percent(120), 100, 50])
        self.assertEqual(self.public_hp(out, 0), [100, percent(240), percent(240)])


class HiddenStateNonLeakTests(base.DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds identical in every public fact differ in unused move slots and a bench member's HP on each side;
        every W13 branch above runs in them. The carry at initialization and after the step is bitwise the same."""
        lanes = [(INGRAIN, HP(0, 100)), (NIGHTMARE_MOVE, ASLEEP(1)), (CURSE, GHOST_USER), (MEMENTO, {}),
                 (CURSE, merge(GHOST_USER, SUB(1, 80)))]
        hidden = {'moves': [((0, 0, 1), TACKLE), ((0, 0, 2), PROTECT), ((1, 0, 1), GROWL), ((1, 1, 0), TACKLE)],
                  'hp': [((1, 1), 150), ((0, 2), 200)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


if __name__ == '__main__':
    unittest.main()
