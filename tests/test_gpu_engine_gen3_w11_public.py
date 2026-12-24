"""Gen 3 batch W11 public-consequence audit. Nothing here was run by its author.

Two legs, as for W13 (tests/test_gpu_engine_gen3_w13_public.py):
- the TRAINING path's device-public leg (transition.step_with_public, run EAGER under jax.disable_jit): Minimize's evasion
  +1 is a public -boost and reaches the carried stages for both observers; Lock-On / Mind Reader / Foresight / Odor
  Sleuth change no carried stage or HP. TRACKED_VOLATILES names lockon, foresight and minimize, but the device bag does not
  write them yet (open consumer work, not a leak): a hidden lock (bit and leaves with no public line) publishes bitwise
  the same carry as no lock;
- the lifecycle / FULL writer: every W11 consequence without an owning lifecycle receipt is marked UNKNOWN at its site
  (status_callbacks.unknown), checked as source text: the set sites, the pair's sure hit / Foresight's evasion and
  negated immunity at the accuracy step, and the pending Minimize factor (MINIMIZE_FINAL_PAIR_PENDING_W07).

States and the kernel table are tests/test_gpu_engine_gen3_w11.py's.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w11 as w11  # noqa: E402
from test_gpu_engine_gen3_w11 import (  # noqa: E402
    HAS_JAX, SPLASH, TACKLE, LOCKON, MINDREADER, FORESIGHT, ODORSLEUTH, MINIMIZE, PROTECT, LOCK, BITS, FOE, merge,
    MINIMIZE_BIT, FORESIGHT_BIT)


class DeviceHarness(w11.StepHarness):
    def device(self, lanes, steps=((0, 0),)):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        chance = self.chance(n)
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            state, trackers, out = init.state, init.trackers, None
            for actions in steps:
                acts = np.broadcast_to(np.asarray(actions, np.int32), (n, 2))
                out = self.t.step_with_public(state, j.asarray(acts), self.table, trackers, chance_inputs=chance)
                self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
                state, trackers = out.step.state, out.trackers
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        return init, out, views

    @staticmethod
    def a(x):
        return np.asarray(x)

    def assert_same_carry(self, a, b):
        import jax
        leaves_a, tree_a = jax.tree_util.tree_flatten(a)
        leaves_b, tree_b = jax.tree_util.tree_flatten(b)
        self.assertEqual(tree_a, tree_b)
        for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
            with self.subTest(leaf=k):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MinimizePublicTests(DeviceHarness, unittest.TestCase):
    def test_the_evasion_boost_is_carried_for_both_observers(self):
        """0 Minimize: side 0's carried evasion +1 equals the state's; observer 1 sees it on its foe view. 1 at +6: no
        change published (capped). 2 control Splash."""
        lanes = [(MINIMIZE, {}), (MINIMIZE, {'boosts': [((0, 0, 6), 6)]}), (SPLASH, {})]
        _, out, views = self.device(lanes)
        state, t = out.step.state, out.trackers
        self.assertEqual(self.a(state.boosts)[:, 0, 0, 6].tolist(), [1, 6, 0])
        np.testing.assert_array_equal(self.a(t.boosts)[:, 0, 0], self.a(state.boosts)[:, 0, 0])
        slot = self.a(views[1].active).argmax(axis=1)
        np.testing.assert_array_equal(self.a(views[1].boosts)[np.arange(3), slot], self.a(t.boosts)[:, 0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MarkerPublicTests(DeviceHarness, unittest.TestCase):
    def test_setters_change_no_carried_stage_or_hp(self):
        """Lock-On, Mind Reader, Foresight, Odor Sleuth (and a Protect-blocked Lock-On): no carried boost or HP change
        on either side."""
        lanes = [(LOCKON, {}), (MINDREADER, {}), (FORESIGHT, {}), (ODORSLEUTH, {}), (LOCKON, FOE(PROTECT)), (SPLASH, {})]
        _, out, _ = self.device(lanes)
        t = out.trackers
        for k in range(len(lanes)):
            with self.subTest(lane=k):
                np.testing.assert_array_equal(self.a(t.boosts)[k], self.a(t.boosts)[-1])
                np.testing.assert_array_equal(self.a(t.hp_percent)[k], self.a(t.hp_percent)[-1])

    def test_hidden_markers_publish_nothing(self):
        """Two worlds identical in every public fact; one carries a hidden lock (bit and both leaves) on side 0 and
        hidden foresight / minimize bits on side 1. The carry at initialization and after a Splash / Splash step is
        bitwise the same."""
        lanes = [(SPLASH, {}), (TACKLE, {})]
        hidden = merge(LOCK(0, 0), BITS(1, FORESIGHT_BIT | MINIMIZE_BIT))
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes, steps=((1, 1),))
        init_b, out_b, _ = self.device(twin, steps=((1, 1),))
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


class LifecycleUnknownSourceTests(unittest.TestCase):
    """Fail closed: each W11 consequence without an owning lifecycle receipt is UNKNOWN at its site (source text)."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')

    def test_each_site_is_unknown(self):
        for snippet in (
                # the three set sites
                '_public_trace=status_callbacks.unknown(_public_trace,acts & (_w11.lock_on[move] | _w11.foresight[move]',
                # the pair's sure hit, Foresight's accuracy-only evasion and its negated immunity
                '_public_trace=status_callbacks.unknown(_public_trace,acts & (_w11_sure | (_w11_evasion!=defense_boosts[:, 6])',
                # the pending Minimize factor (named refusal)
                'if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w11_final_pending)'):
            with self.subTest(snippet=snippet[:60]):
                self.assertEqual(self.source.count(snippet), 1)

    def test_minimize_boost_is_observed_on_the_device_leg(self):
        self.assertEqual(self.source.count('device_public.observe(_device_public,work,_w11_min.boosted)'), 1)


if __name__ == '__main__':
    unittest.main()
