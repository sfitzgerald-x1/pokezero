"""Gen 3 batch W16 public-consequence audit (PROVISIONAL write-ahead): Stockpile, Spit Up and Swallow on the TRAINING
path's device-public leg (transition.step_with_public), not the lifecycle / FULL writer (which marks every acting W16
row UNKNOWN: status_callbacks.unknown at the W16 sites in transition.py).

Every device run is EAGER (jax.disable_jit), as tests/test_gpu_engine_gen3_w13_public.py runs it. States and the kernel
table are tests/test_gpu_engine_gen3_w16.py's (320-HP level-100 lanes, side 0 faster at Speed 301 uses its slot-0 move,
side 1 Splash unless stated).

What is checked:
- Swallow: the action-phase -heal's public HP (2 layers at 100/320: +160, public 82); a full-HP Swallow and a
  zero-layer Swallow publish no HP change;
- Spit Up: the target's public HP after the hit (2 layers, 255 of 320: public 21); a miss and a Protect block publish no
  HP change; the used move is observed for both an executed and a failed (zero-layer) Spit Up;
- Stockpile: the public volatile bag's 'stockpile' column stays empty, as the host reader keeps it: the Gen 3 condition
  prints -start|MON|stockpile1..3 (data/mods/gen3/moves.ts:598, :603), and src/pokezero/showdown.py's volatile update
  records only names in TRACKED_VOLATILES ('stockpile', not 'stockpile1': showdown.py:5135-5138, :5342). The device leg
  mirrors the host reader; that the layer count is public in the protocol but in neither reader is a reviewer item;
- both seat orders (Swallow used by a faster side 1) and a hidden-state twin (bitwise the same carry).
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w16 as w16  # noqa: E402
from test_gpu_engine_gen3_w16 import (  # noqa: E402
    HAS_JAX, SPLASH, TACKLE, STOCKPILE, SPITUP, SWALLOW, PROTECT, LAYERS, FOE, HP, EVASIVE_FOE, merge)


def percent(hp, max_hp=320):
    """engine_device_trackers._percent: ceil(100 hp / maxhp), 99 below full."""
    value = math.ceil(100 * hp / max_hp)
    return 99 if value == 100 and hp < max_hp else value


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w16.StepHarness):
    def device(self, lanes, steps=((0, 0),), accuracy=0):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        chance = self.chance(n, accuracy=accuracy)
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


class SwallowPublicTests(DeviceHarness, unittest.TestCase):
    def test_heal_full_hp_and_zero_layers(self):
        """0 Swallow at 100/320 with 2 layers: +160 (half of 320), public 82. 1 at full HP with 2 layers: no heal (-fail),
        public 100. 2 no layers: the Try fails, public 32. The engine HP agrees, and every layer spent is gone."""
        lanes = [(SWALLOW, merge(HP(0, 100), LAYERS(0, 2))), (SWALLOW, LAYERS(0, 2)), (SWALLOW, HP(0, 100))]
        _, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [260, 320, 100])
        self.assertEqual(self.public_hp(out, 0), [percent(260), 100, percent(100)])
        self.assertEqual(self.a(out.step.state.stockpile_layers)[:, 0, 0].tolist(), [0, 0, 0])
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [SWALLOW] * 3)


class SpitUpPublicTests(DeviceHarness, unittest.TestCase):
    def test_hit_and_zero_layer_failure(self):
        """0 Spit Up at 2 layers: 255 of the foe's 320, public 21. 1 at 0 layers: the Try fails, public 100. Both are
        observed as Spit Up."""
        lanes = [(SPITUP, LAYERS(0, 2)), (SPITUP, {})]
        _, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [320 - 255, 320])
        self.assertEqual(self.public_hp(out, 1), [percent(65), 100])
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [SPITUP, SPITUP])

    def test_miss_and_protect_publish_no_damage(self):
        """Accuracy draw 99: 0 an evasion +6 foe (miss), 1 the foe's Protect. No HP change for either observer's view of
        the foe; the layers are gone in both (AfterMove)."""
        lanes = [(SPITUP, merge(LAYERS(0, 2), EVASIVE_FOE)), (SPITUP, merge(LAYERS(0, 2), FOE(PROTECT)))]
        _, out, _ = self.device(lanes, accuracy=99)
        self.assertEqual(self.public_hp(out, 1), [100, 100])
        self.assertEqual(self.a(out.step.state.stockpile_layers)[:, 0, 0].tolist(), [0, 0])


class StockpileBagTests(DeviceHarness, unittest.TestCase):
    def test_the_bag_mirrors_the_host_reader(self):
        """Stockpile from 0 and from 2 layers: the engine counts 1 and 3; the public 'stockpile' column stays empty for
        both observers (the host reader ignores -start|MON|stockpileN; module docstring)."""
        from gpu_engine.public_active import NAMES
        lanes = [(STOCKPILE, {}), (STOCKPILE, LAYERS(0, 2))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.a(out.step.state.stockpile_layers)[:, 0, 0].tolist(), [1, 3])
        self.assertIn('stockpile', NAMES)
        col = NAMES.index('stockpile')
        self.assertFalse(self.a(out.trackers.public_volatiles)[:, :, :, col].any())
        for view in views:
            self.assertFalse(self.a(view.volatiles)[..., col].any())
            self.assertFalse(self.a(view.own_volatiles)[..., col].any())


class SeatOrderPublicTests(DeviceHarness, unittest.TestCase):
    def test_a_faster_side_one_swallow(self):
        """Side 1 at Speed 400 Swallows at 100/320 with 2 layers (side 0 Splash): public 82 for side 1."""
        lanes = [(SPLASH, merge({'stats': [((1, 0, 5), 400)]}, FOE(SWALLOW), {'hp': [((1, 0), 100)]}, LAYERS(1, 2)))]
        _, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [260])
        self.assertEqual(self.public_hp(out, 1), [percent(260)])
        self.assertEqual(self.a(out.step.state.stockpile_layers)[:, 1, 0].tolist(), [0])


class HiddenStateNonLeakTests(DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds identical in every public fact differ in unused move slots and a bench member's HP on each side;
        every W16 branch above runs in them. The carry at initialization and after the step is bitwise the same."""
        lanes = [(STOCKPILE, {}), (SPITUP, LAYERS(0, 2)), (SPITUP, {}), (SWALLOW, merge(HP(0, 100), LAYERS(0, 2))),
                 (SWALLOW, LAYERS(0, 2))]
        hidden = {'moves': [((0, 0, 2), TACKLE), ((0, 0, 3), PROTECT), ((1, 0, 1), TACKLE)],
                  'hp': [((1, 1), 150), ((0, 2), 200)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


if __name__ == '__main__':
    unittest.main()
