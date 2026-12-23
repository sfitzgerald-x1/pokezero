"""Gen 3 batch W14 public-consequence audit: Charge, Mud Sport, Water Sport and Rage on the TRAINING path's device-public
leg (transition.step_with_public and gpu_engine/engine_device_public_hooks.py), not the lifecycle / FULL writer (which
marks every W14 consequence UNKNOWN: status_callbacks.unknown at each W14 site in transition.py).

PROVISIONAL, written ahead from A2 (3acb1b27c); nothing here was run by its author.

Every device run is EAGER (jax.disable_jit), as tests/test_gpu_engine_gen3_w13_public.py runs it. States and the kernel
table are tests/test_gpu_engine_gen3_w14.py's. Both observers read the carry through engine_device_trackers.readout
(public_active.NAMES columns 'charge', 'mudsport', 'watersport', 'rage'; src/pokezero/showdown.py:5135-5146).

What is checked:
- Charge: -start|USER|Charge (the bag gains 'charge'), the restart's -start, and the silent -end at AfterMove
  (data/moves.ts:2309-2311 '-end ... [silent]'; B2 discards the name on any -end);
- Mud Sport / Water Sport: -start for the user; a duplicate's -fail publishes nothing;
- Rage: -singlemove|USER|Rage (data/moves.ts:14570-14572) and the holder's carried Atk stage after a Rage hit
  (-boost|HOLDER|atk|1), against the state;
- two KNOWN public gaps outside W14's files, as expected failures (REVIEWER NEEDED): B2 never expires
  'rage' (src/pokezero/showdown.py _SINGLEMOVE_VOLATILES lacks it), and the device Baton copy's name set
  (engine_device_public_hooks.baton_copy) lacks the Sports (so gpu_engine/ported/m09c.json refuses each Sport beside
  Baton Pass).
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w14 as w14  # noqa: E402
from test_gpu_engine_gen3_w14 import (  # noqa: E402
    HAS_JAX, SPLASH, TACKLE, CHARGE_MOVE, MUDSPORT, WATERSPORT, RAGE_MOVE, VOLT40, BATONPASS, CHARGE, MUD, FOE, SLOTS,
    bits, merge)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w14.StepHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine.public_active import NAMES
        cls.col = {name: NAMES.index(name) for name in ('charge', 'mudsport', 'watersport', 'rage')}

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
        must agree; returns the carry's [B] bool). As tests/test_gpu_engine_gen3_w13_public.py's DeviceHarness.bag."""
        col = self.col[name]
        t = out.trackers
        rows = np.arange(len(self.a(t.error)))
        physical = self.a(out.step.state.active)[:, side]
        active_slot = self.a(t.active_slot)[:, side]
        self.assertTrue((active_slot >= 0).all(), active_slot)
        np.testing.assert_array_equal(self.a(t.physical_to_public)[rows, side, physical], active_slot)
        carry = self.a(t.public_volatiles)[rows, side, active_slot, col]
        foe_view = views[1 - side]
        slot = self.a(foe_view.active).argmax(axis=1)
        np.testing.assert_array_equal(slot, active_slot)
        np.testing.assert_array_equal(self.a(foe_view.volatiles)[rows, slot, col], carry)
        own_view = views[side]
        own_index = (self.a(own_view.own_order) == physical[:, None]).argmax(axis=1)
        np.testing.assert_array_equal(self.a(own_view.own_volatiles)[rows, own_index, col], carry)
        return carry.tolist()


class ChargePublicTests(DeviceHarness, unittest.TestCase):
    def test_start_restart_and_the_silent_end(self):
        """Turn 1: 0 Charge: 'charge' in the bag. 1 Charge with the hidden bit already up (bag empty): onRestart prints
        -start again, so the bag gains it. 2 Splash: nothing. Turn 2 (lane 0 slot 1, Electric 40): AfterMove's silent -end
        drops it."""
        lanes = [(CHARGE_MOVE, SLOTS(0, CHARGE_MOVE, VOLT40)), (CHARGE_MOVE, bits(0, CHARGE)), (SPLASH, {})]
        _, one, views = self.device(lanes)
        self.assertEqual(self.bag(one, views, 0, 'charge'), [True, True, False])
        _, two, views2 = self.device(lanes, steps=((0, 0), [[1, 0], [0, 0], [0, 0]]))
        self.assertEqual(self.bag(two, views2, 0, 'charge'), [False, True, False])
        self.assertTrue(bool(self.a(two.step.state.volatile)[1, 0, 0] & CHARGE))


class SportPublicTests(DeviceHarness, unittest.TestCase):
    def test_start_and_duplicate(self):
        """0 Mud Sport: 'mudsport'. 1 a duplicate (hidden bit up, bag empty): -fail, nothing published. 2 Water Sport:
        'watersport'. Both observers agree (bag)."""
        lanes = [(MUDSPORT, {}), (MUDSPORT, bits(0, MUD)), (WATERSPORT, {})]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 0, 'mudsport'), [True, False, False])
        self.assertEqual(self.bag(out, views, 0, 'watersport'), [False, False, True])


class RagePublicTests(DeviceHarness, unittest.TestCase):
    def test_singlemove_and_the_carried_boost(self):
        """0 Rage, then the foe's Tackle: 'rage' in the bag and the holder's carried Atk +1 (as the state). 1 control,
        Tackle into Tackle: neither."""
        lanes = [(RAGE_MOVE, FOE(TACKLE)), (TACKLE, FOE(TACKLE))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 0, 'rage'), [True, False])
        self.assertEqual(self.a(out.trackers.boosts)[:, 0, 0, 0].tolist(), [1, 0])
        np.testing.assert_array_equal(self.a(out.trackers.boosts)[:, 0, 0], self.a(out.step.state.boosts)[:, 0, 0])

    @unittest.expectedFailure
    def test_known_gap_b2_keeps_rage_after_the_next_attempt(self):
        """KNOWN GAP (REVIEWER NEEDED): the engine removes RAGE at the holder's next BeforeMove, silently; B2 only expires
        the names in showdown.py _SINGLEMOVE_VOLATILES, which lacks 'rage', so host and device keep it. This asserts the
        simulator's truth and is expected to fail until that set (and a device writer like destiny_bond's) lands."""
        lanes = [(RAGE_MOVE, merge(SLOTS(0, RAGE_MOVE, SPLASH), FOE(TACKLE)))]
        _, out, views = self.device(lanes, steps=((0, 0), (1, 0)))
        self.assertFalse(bool(self.a(out.step.state.volatile)[0, 0, 0] & w14.RAGE))
        self.assertEqual(self.bag(out, views, 0, 'rage'), [False])


class BatonPublicGapTests(DeviceHarness, unittest.TestCase):
    @unittest.expectedFailure
    def test_known_gap_device_baton_copy_lacks_the_sports(self):
        """KNOWN GAP (REVIEWER NEEDED): Baton Pass copies MUD_SPORT in the engine and B2 transfers 'mudsport'
        (showdown.py _BATON_PASS_TRANSFERRED_VOLATILES), but engine_device_public_hooks.baton_copy's name set lacks it.
        Expected to fail until that set gains 'mudsport' / 'watersport' (then retire W14:mudsport / W14:watersport)."""
        lanes = [(BATONPASS, merge(bits(0, MUD), SLOTS(0, BATONPASS)))]
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        _, first, _ = self.device(lanes)
        with jax.disable_jit():
            out = self.t.step_with_public(first.step.state, j.asarray([[4, 0]], j.int32), self.table, first.trackers,
                                          chance_inputs=self.chance(1))
            views = tuple(tr.readout(out.trackers, j.full((1,), o, j.int32)) for o in range(2))
        self.assertTrue(bool(self.a(out.step.state.volatile)[0, 0, 1] & MUD))
        self.assertEqual(self.bag(out, views, 0, 'mudsport'), [True])


if __name__ == '__main__':
    unittest.main()
