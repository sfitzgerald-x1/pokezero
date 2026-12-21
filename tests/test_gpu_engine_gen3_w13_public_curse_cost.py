"""Gen 3 batch W13 public-consequence audit, device leg: the Ghost Curse cost is damage TAKEN by its user (W13 amend,
item 1: CurseCostTakenTests).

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
    TACKLE, CURSE, PROTECT, GROWL, SUB, HP, GHOST_USER, bits, merge, CURSED)
from test_gpu_engine_gen3_w13_public import percent  # noqa: E402


class CurseCostTakenTests(base.DeviceHarness, unittest.TestCase):
    def damage(self, out, views, side, name):
        """(the foe observer's readout, the owner's readout) of mon feature `name` for side `side`'s active."""
        foe_view, own_view = views[1 - side], views[side]
        rows = np.arange(len(self.a(foe_view.active)))
        slot = self.a(foe_view.active).argmax(axis=1)
        own_index = (self.a(own_view.own_order) == self.a(out.step.state.active)[:, side, None]).argmax(axis=1)
        return (self.a(foe_view.mon_features[name])[rows, slot],
                self.a(own_view.own_mon_features[name])[rows, own_index])

    def test_cost_paid_and_survived_both_readouts(self):
        """0 Ghost Curse at max HP 333: cost 166 (max(1, 333 // 2)), the user at 167. The owner reads 166/333 exactly; the
        foe reads the shown loss 100 - ceil(100*167/333) = 49 points. 1 at 320: 160, both 0.5. 2 a Substitute, 3 an
        already-cursed target: the move fails before onHit, no cost, nothing taken. 4 non-Ghost Curse: boosts only. In
        every lane the user DEALT nothing (its own cost; the residual is [from] Curse), and the target's residual is the
        target's TAKEN (0.25 where it is cursed: lanes 0, 1 and the authored bit of 3)."""
        lanes = [(CURSE, merge(GHOST_USER, HP(0, 333, 333))), (CURSE, GHOST_USER), (CURSE, merge(GHOST_USER, SUB(1, 80))),
                 (CURSE, merge(GHOST_USER, bits(1, CURSED))), (CURSE, {})]
        _, out, views = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [167, 160, 320, 320, 320])
        shown, exact = self.damage(out, views, 0, 'last_damage_taken')
        np.testing.assert_allclose(exact, [166 / 333, 0.5, 0, 0, 0], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(shown, [(100 - percent(167, 333)) / 100, 0.5, 0, 0, 0], rtol=1e-6, atol=1e-7)
        self.assertEqual(percent(167, 333), 51)    # so the foe's 0.49 differs from the owner's 0.4985
        for side in (0, 1):
            dealt_shown, dealt_exact = self.damage(out, views, side, 'last_damage_dealt')
            np.testing.assert_array_equal(dealt_shown, 0)
            np.testing.assert_array_equal(dealt_exact, 0)
        target_shown, target_exact = self.damage(out, views, 1, 'last_damage_taken')
        np.testing.assert_allclose(target_exact, [0.25, 0.25, 0, 0.25, 0], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(target_shown, [0.25, 0.25, 0, 0.25, 0], rtol=1e-6, atol=1e-7)

    def test_the_cost_ko_is_taken(self):
        """0 Ghost Curse at 100 HP: the cost is min(100, 160), the user faints and the turn pauses for its replacement
        (GhostCurseTests lane 4), so the round has not settled; showdown.py:3930 reads 0 fnt as 0 HP, the full 100 taken.
        Read as accumulator + settled (whichever holds it): exact 100/320, shown ceil(100*100/320) = 32 points. Control 1:
        the surviving cost, settled at the turn's end. Nothing is DEALT by the user."""
        lanes = [(CURSE, merge(GHOST_USER, HP(0, 100))), (CURSE, GHOST_USER)]
        _, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [0, 160])
        t = out.trackers
        pending = self.a(t.damage_history.taken).sum(axis=-1)     # [B,2,(shown,exact)]
        dealt = self.a(t.damage_history.dealt).sum(axis=-1)
        exact = pending[:, 0, 1] + self.a(t.damage_exact_taken)[:, 0, 0]
        shown = pending[:, 0, 0] + self.a(t.mon_features['last_damage_taken'])[:, 0, 0]
        np.testing.assert_allclose(exact, [100 / 320, 0.5], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(shown, [percent(100) / 100, 0.5], rtol=1e-6, atol=1e-7)
        self.assertEqual(percent(100), 32)
        np.testing.assert_array_equal(dealt[:, 0] + self.a(t.damage_exact_dealt)[:, 0, :1], 0)
        # The public HP shows the faint.
        self.assertEqual(self.public_hp(out, 0), [0, 50])

    def test_hidden_state_twin(self):
        """The cost lanes above (paid, KO, Sub, already cursed) in two worlds differing only in unused move slots and a
        side-1 bench member's HP: the carry is bitwise the same."""
        lanes = [(CURSE, merge(GHOST_USER, HP(0, 333, 333))), (CURSE, merge(GHOST_USER, HP(0, 100))),
                 (CURSE, merge(GHOST_USER, SUB(1, 80))), (CURSE, merge(GHOST_USER, bits(1, CURSED)))]
        hidden = {'moves': [((0, 0, 2), TACKLE), ((0, 0, 3), PROTECT), ((1, 0, 1), GROWL), ((1, 1, 0), TACKLE)],
                  'hp': [((1, 1), 150)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


if __name__ == '__main__':
    unittest.main()
