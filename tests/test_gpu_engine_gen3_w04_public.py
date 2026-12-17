"""Gen 3 batch W04 public-consequence audit: Reflect, Light Screen, Brick Break, Safeguard and Mist on the TRAINING path's
device-public leg (transition.step_with_public and gpu_engine/engine_device_public_hooks.py), not the lifecycle / FULL
writer (which marks every W04 consequence UNKNOWN: status_callbacks.unknown at each W04 site in transition.py).

Every device run is EAGER (jax.disable_jit), as tests/test_gpu_engine_gen3_w03_public.py runs it. The states and the
kernel table are tests/test_gpu_engine_gen3_w04.py's (StepHarness: 320-HP level-100 lanes, every stat 200, side 0 faster,
side 0 uses its slot-0 move, side 1 Splash unless stated; no crit, maximum damage roll unless stated).

What is checked:
- the move line of each setter (revealed and charged) for the shared carry;
- placement and expiry: the carry has NO side-condition leaf today (no hook publishes -sidestart / -sideend; see RESULT
  TOP, proposed change), so a world with an expiring Reflect publishes the same carry as one without: this pins the
  present behaviour the proposal changes;
- a screened hit and a screened crit: the published HP facts for BOTH observers are the true (halved / unhalved) loss;
- a blocked status (Safeguard) and a blocked stat drop (Mist): the carry's status and stages equal the true, unchanged
  ones, and differ from the unguarded controls;
- Brick Break's removal: its own unscreened damage is published; Protect / miss / immunity controls;
- a hidden-information control: two worlds differing only in unrevealed facts publish bitwise the same carry.

Simulator literals: see tests/test_gpu_engine_gen3_w04.py (data/mods/gen4/moves.ts:1131-1139, :750-758 screens;
data/mods/gen3/moves.ts:107-115 Brick Break; data/moves.ts:15598-15617 Safeguard; :12093-12108 Mist).
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w04 as w04  # noqa: E402
from test_gpu_engine_gen3_w04 import (  # noqa: E402
    HAS_JAX, SPLASH, TACKLE, SURF, BRICKBREAK, REFLECT, LIGHTSCREEN, MIST, SAFEGUARD, PROTECT, THUNDERWAVE, GROWL,
    EVADES, PROTECTS, GHOSTLY, counters, merge)


def percent(hp, max_hp=320):
    """engine_device_trackers._percent: ceil(100 hp / maxhp), 99 below full."""
    value = math.ceil(100 * hp / max_hp)
    return 99 if value == 100 and hp < max_hp else value


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w04.StepHarness):
    def device(self, lanes, accuracy=0, crit=15):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            out = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, init.trackers,
                                          chance_inputs=self.chance(n, accuracy=accuracy, crit=crit))
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
        return init, out, views

    @staticmethod
    def a(x):
        return np.asarray(x)

    def assert_victim(self, out, views, side, losses):
        """Side `side`'s active lost `losses[i]` HP on lane i (no KO, so the TURN line settles the pair). Observer `side`
        (the owner) reads the exact fraction; observer 1 - side the shown-percent loss."""
        hp_after = [320 - x for x in losses]
        shown = [(100 - percent(h)) / 100 for h in hp_after]
        exact = [x / 320 for x in losses]
        owner, other = views[side], views[1 - side]
        self.assertEqual(self.a(out.step.state.hp)[:, side, 0].tolist(), hp_after)
        self.assertEqual(self.a(out.trackers.hp_percent)[:, side, 0].tolist(), [percent(h) for h in hp_after])
        np.testing.assert_allclose(self.a(other.mon_features['last_damage_taken'])[:, 0], shown, atol=1e-6)
        np.testing.assert_allclose(self.a(other.own_mon_features['last_damage_dealt'])[:, 0], shown, atol=1e-6)
        np.testing.assert_allclose(self.a(owner.own_mon_features['last_damage_taken'])[:, 0], exact, atol=1e-6)
        np.testing.assert_allclose(self.a(owner.mon_features['last_damage_dealt'])[:, 0], exact, atol=1e-6)

    def assert_same_carry(self, a, b):
        import jax
        leaves_a, tree_a = jax.tree_util.tree_flatten(a)
        leaves_b, tree_b = jax.tree_util.tree_flatten(b)
        self.assertEqual(tree_a, tree_b)
        for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
            with self.subTest(leaf=k):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class PlacementAndExpiryPublicTests(DeviceHarness, unittest.TestCase):
    def test_the_move_line_is_published_and_no_side_condition_leaf_exists(self):
        lanes = [(REFLECT, {}), (LIGHTSCREEN, {}), (MIST, {}), (SAFEGUARD, {}), (REFLECT, counters(reflect=(0, 3)))]
        init, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.reflect_counter)[:, 0].tolist(), [4, 0, 0, 0, 2])
        moves = self.a(out.trackers.observed_moves)[:, 0, 0]
        self.assertEqual(moves[:, 0].tolist(), [REFLECT, LIGHTSCREEN, MIST, SAFEGUARD, REFLECT])
        self.assertFalse(moves[:, 1:].any())
        self.assertEqual(self.a(out.trackers.pp_used)[:, 0, 0, 0].tolist(), [1] * 5)
        # No carry leaf names a side condition (the -sidestart / -sideend lines have no device consumer today).
        for name in out.trackers._fields:
            for word in ('screen', 'reflect', 'safeguard', 'mist', 'side_cond'):
                self.assertNotIn(word, name.lower(), name)

    def test_an_expiring_condition_publishes_the_same_carry_as_none(self):
        """Present behaviour pinned (RESULT TOP proposes the hook that changes it): Reflect ending at this residual on
        side 0 and Safeguard on side 1 publish nothing the carry keeps."""
        plain = [(SPLASH, {}), (SPLASH, {})]
        ending = [(SPLASH, counters(reflect=(0, 1))), (SPLASH, counters(safeguard=(1, 1), mist=(0, 4)))]
        init_a, out_a, _ = self.device(plain)
        init_b, out_b, _ = self.device(ending)
        self.assertEqual(self.a(out_b.step.state.reflect_counter)[:, 0].tolist(), [0, 0])
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


class ScreenedHitPublicTests(DeviceHarness, unittest.TestCase):
    def test_screened_hits_publish_the_true_loss_for_both_observers(self):
        lanes = [(TACKLE, counters(reflect=(1, 3))), (TACKLE, {}), (SURF, counters(lightscreen=(1, 3))), (SURF, {})]
        _, out, views = self.device(lanes)
        want = [self.damage(35, True, stab=True, screen=True), self.damage(35, True, stab=True),
                self.damage(95, False, stab=False, screen=True), self.damage(95, False, stab=False)]
        self.assert_victim(out, views, 1, want)

    def test_a_screened_crit_publishes_the_unhalved_loss(self):
        lanes = [(TACKLE, counters(reflect=(1, 3))), (SURF, counters(lightscreen=(1, 3)))]
        _, out, views = self.device(lanes, crit=0)
        self.assert_victim(out, views, 1, [self.damage(35, True, stab=True, critical=True),
                                          self.damage(95, False, stab=False, critical=True)])


class BlockedEffectPublicTests(DeviceHarness, unittest.TestCase):
    def test_blocked_status_and_blocked_drop_publish_the_unchanged_target(self):
        lanes = [(THUNDERWAVE, counters(safeguard=(1, 3))), (THUNDERWAVE, {}), (GROWL, counters(mist=(1, 3))), (GROWL, {})]
        _, out, _ = self.device(lanes)
        state, t = out.step.state, out.trackers
        self.assertEqual(self.a(state.status)[:, 1, 0].tolist(), [self.m.NONE, self.m.PAR, self.m.NONE, self.m.NONE])
        self.assertEqual(self.a(state.boosts)[:, 1, 0, 0].tolist(), [0, 0, 0, -1])
        # The carry's public status and stages of side 1's active (public slot 0) are the true ones.
        np.testing.assert_array_equal(self.a(t.status)[:, 1, 0] != 0, self.a(state.status)[:, 1, 0] != 0)
        np.testing.assert_array_equal(self.a(t.boosts)[:, 1, 0], self.a(state.boosts)[:, 1, 0])


class BrickBreakPublicTests(DeviceHarness, unittest.TestCase):
    def test_brick_break_publishes_its_unscreened_damage_and_the_controls(self):
        """0 through both screens (removed first: unscreened); 1 a miss; 2 Protect (blocked once); 3 a Ghost."""
        both = counters(reflect=(1, 3), lightscreen=(1, 3))
        lanes = [(BRICKBREAK, both), (BRICKBREAK, merge(both, EVADES)), (BRICKBREAK, merge(both, PROTECTS)),
                 (BRICKBREAK, merge(both, GHOSTLY))]
        _, out, views = self.device(lanes, accuracy=[0, 99, 0, 0])
        self.assert_victim(out, views, 1, [self.damage(75, True, stab=False), 0, 0, 0])
        self.assertEqual(self.a(out.step.state.reflect_counter)[:, 1].tolist(), [0, 2, 2, 2])
        self.assertEqual(self.a(out.trackers.public_port.blocked)[:, 0].tolist(), [0, 0, 1, 0])
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [BRICKBREAK] * 4)


class HiddenStateNonLeakTests(DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds identical in every public fact differ in the user's three unused move slots, the target's unused
        slots and a bench member's HP and moves on each side; every W04 branch above runs in them. The carry after the
        step (and at initialization) is bitwise the same."""
        lanes = [(REFLECT, {}), (TACKLE, counters(reflect=(1, 3))), (BRICKBREAK, counters(reflect=(1, 3))),
                 (THUNDERWAVE, counters(safeguard=(1, 3))), (GROWL, counters(mist=(1, 3))), (SURF, counters(lightscreen=(1, 3)))]
        hidden = {'moves': [((0, 0, 1), TACKLE), ((0, 0, 2), PROTECT), ((0, 0, 3), SURF), ((1, 0, 1), TACKLE),
                            ((1, 0, 2), GROWL), ((1, 1, 0), TACKLE)],
                  'hp': [((1, 1), 150), ((0, 2), 200)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        np.testing.assert_array_equal(self.a(out_a.step.state.hp)[:, :, 0], self.a(out_b.step.state.hp)[:, :, 0])
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


if __name__ == '__main__':
    unittest.main()
