"""Gen 3 batch W13 public-consequence audit: Ingrain, Nightmare, Ghost Curse and Memento on the TRAINING path's
device-public leg (transition.step_with_public and gpu_engine/engine_device_public_hooks.py), not the lifecycle / FULL
writer (which marks every W13 consequence UNKNOWN: status_callbacks.unknown at each W13 site in transition.py).

Every device run is EAGER (jax.disable_jit), as tests/test_gpu_engine_gen3_w04_public.py runs it. States and the kernel
table are tests/test_gpu_engine_gen3_w13.py's (320-HP level-100 lanes, side 0 faster at Speed 301 uses its slot-0 move,
side 1 Splash unless stated). Both observers read the carry through engine_device_trackers.readout: observer s sees its
own active in own_volatiles and the foe's in volatiles (public_active.NAMES columns 'ingrain', 'nightmare', 'curse',
src/pokezero/showdown.py:5135-5137).

What is checked (W13 TASK, public tests):
- Ingrain: -start (the bag gains 'ingrain' for both observers) and the -heal's public HP;
- Nightmare: -start into a sleeper, the residual -damage's public HP, the silent -end at the natural wake (the bag
  drops it, src/pokezero/showdown.py:5337-5356 does not filter [silent]);
- Ghost Curse: -start ... [of] on the target, the user's cost and the target's residual in public HP; Substitute and
  duplicate failures publish no change;
- Memento: the drop in the carried stages and the user's faint; Protect and Substitute controls;
- Baton Pass: the recipient's public bag carries 'ingrain' (B2's _BATON_PASS_TRANSFERRED_VOLATILES, showdown.py:5170-5172);
- controls: a miss is unreachable (all four are accuracy true, so an evasion +6 target still receives the effect); a
  hidden-state twin publishes bitwise the same carry; both seat orders (the member used by side 0, and by a faster
  side 1).
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w13 as w13  # noqa: E402
from test_gpu_engine_gen3_w13 import (  # noqa: E402
    HAS_JAX, SPLASH, TACKLE, INGRAIN, NIGHTMARE_MOVE, CURSE, MEMENTO, PROTECT, BATONPASS, GROWL, GHOST, ASLEEP, SUB, HP,
    FOE, FASTER_FOE, GHOST_USER, bits, merge, CURSED)


def percent(hp, max_hp=320):
    """engine_device_trackers._percent: ceil(100 hp / maxhp), 99 below full."""
    value = math.ceil(100 * hp / max_hp)
    return 99 if value == 100 and hp < max_hp else value


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w13.StepHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine.public_active import NAMES
        cls.col = {name: NAMES.index(name) for name in ('ingrain', 'nightmare', 'curse')}

    def device(self, lanes, steps=((0, 0),), ties=None):
        """Run the device leg for len(steps) requests; steps[k] is one [2] action pair for every lane (or a per-lane list)."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        chance = self.chance(n, ties=ties)
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            state, trackers, out = init.state, init.trackers, None
            for actions in steps:
                acts = np.asarray(actions, np.int32)
                acts = np.broadcast_to(acts, (n, 2)) if acts.ndim == 1 else acts
                out = self.t.step_with_public(state, j.asarray(acts), self.table, trackers, chance_inputs=chance)
                self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
                state, trackers = out.step.state, out.trackers
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        return init, out, views

    @staticmethod
    def a(x):
        return np.asarray(x)

    def bag(self, out, views, side, name):
        """The 'name' column of side `side`'s active: the carry, the foe observer's view and the owner's view (all three
        must agree; returns the carry's [B] bool)."""
        col = self.col[name]
        carry = self.a(out.trackers.public_volatiles)[:, side, 0, col]
        foe_view = views[1 - side]
        slot = self.a(foe_view.active).argmax(axis=1)
        seen_by_foe = self.a(foe_view.volatiles)[np.arange(len(slot)), slot, col]
        own_view = views[side]
        own_index = (self.a(own_view.own_order) == self.a(out.step.state.active)[:, side, None]).argmax(axis=1)
        seen_by_owner = self.a(own_view.own_volatiles)[np.arange(len(slot)), own_index, col]
        np.testing.assert_array_equal(seen_by_foe, carry)
        np.testing.assert_array_equal(seen_by_owner, carry)
        return carry.tolist()

    def public_hp(self, out, side):
        return self.a(out.trackers.hp_percent)[:, side, 0].tolist()

    def assert_same_carry(self, a, b):
        import jax
        leaves_a, tree_a = jax.tree_util.tree_flatten(a)
        leaves_b, tree_b = jax.tree_util.tree_flatten(b)
        self.assertEqual(tree_a, tree_b)
        for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
            with self.subTest(leaf=k):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class IngrainPublicTests(DeviceHarness, unittest.TestCase):
    def test_start_and_heal(self):
        """0 Ingrain at 100 HP: 'ingrain' in the bag for both observers, public HP after the -heal 120. 1 a duplicate
        (ROOTED authored, the bag empty at start): -fail prints no -start, so the bag stays empty while the hidden bit
        heals. 2 control Splash: nothing."""
        lanes = [(INGRAIN, HP(0, 100)), (INGRAIN, merge(HP(0, 100), bits(0, w13.ROOTED))), (SPLASH, HP(0, 100))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 0, 'ingrain'), [True, False, False])
        self.assertEqual(self.public_hp(out, 0), [percent(120), percent(120), percent(100)])
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [INGRAIN, INGRAIN, SPLASH])


class NightmarePublicTests(DeviceHarness, unittest.TestCase):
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


class CursePublicTests(DeviceHarness, unittest.TestCase):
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


class MementoPublicTests(DeviceHarness, unittest.TestCase):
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


class BatonPublicTests(DeviceHarness, unittest.TestCase):
    def test_the_recipient_carries_ingrain(self):
        """Step 1 Ingrain (the bag gains it); step 2 Baton Pass (pauses); step 3 the pass to bench slot 1 (action 4): the
        recipient's public bag holds 'ingrain' for both observers. Control lane: Splash, Baton Pass, pass."""
        lanes = [(INGRAIN, {'moves': [((0, 0, 1), BATONPASS)]}), (SPLASH, {'moves': [((0, 0, 1), BATONPASS)]})]
        _, out, views = self.device(lanes, steps=((0, 1), (1, 1), (4, 0)))
        self.assertEqual(self.a(out.step.state.active)[:, 0].tolist(), [1, 1])
        self.assertEqual(self.bag(out, views, 0, 'ingrain'), [True, False])
        self.assertEqual(self.bag(out, views, 0, 'curse'), [False, False])


class SeatOrderPublicTests(DeviceHarness, unittest.TestCase):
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


class HiddenStateNonLeakTests(DeviceHarness, unittest.TestCase):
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
