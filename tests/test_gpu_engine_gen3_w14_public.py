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
- Rage's silent end at the holder's next move attempt, whatever stops the move, in the device carry (RagePublicTests)
  and the host reader (RageHostReaderTests): not at a switch-time Pursuit, never passed by Baton Pass, set again by the
  next Rage that lands;
- one KNOWN public gap outside W14's files, as an expected failure: the device Baton copy's name set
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
    HAS_JAX, SPLASH, TACKLE, CHARGE_MOVE, MUDSPORT, WATERSPORT, RAGE_MOVE, VOLT40, BATONPASS, PROTECT, PURSUIT, CHARGE, MUD, FOE,
    SLOTS, bits, merge)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w14.StepHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine.public_active import NAMES
        cls.col = {name: NAMES.index(name) for name in ('charge', 'mudsport', 'watersport', 'rage')}

    def device(self, lanes, steps=((0, 0),), chances=None):
        """`chances`: one ChanceInputs per step (default: self.chance for every step)."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        chances = [self.chance(n)] * len(steps) if chances is None else chances
        self.assertEqual(len(chances), len(steps))
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            state, trackers, out = init.state, init.trackers, None
            for actions, chance in zip(steps, chances):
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

    def held(self, out, side=0):
        """The engine's own RAGE bit on side `side`'s active, per lane."""
        state = out.step.state
        rows = np.arange(len(self.a(state.active)))
        return w14.has(self.a(state.volatile)[rows, side, self.a(state.active)[:, side]], w14.RAGE)

    def test_the_next_attempt_ends_rage(self):
        """Turn 1 Rage lands, turn 2 Splash: the engine removes RAGE silently at BeforeMove and the bag drops 'rage'."""
        lanes = [(RAGE_MOVE, merge(SLOTS(0, RAGE_MOVE, SPLASH), FOE(TACKLE)))]
        _, out, views = self.device(lanes, steps=((0, 0), (1, 0)))
        self.assertEqual(self.held(out), [False])
        self.assertEqual(self.bag(out, views, 0, 'rage'), [False])

    def test_a_failed_attempt_ends_rage_and_a_landing_one_sets_it_again(self):
        """Every lane's Rage lands on turn 1 and is used again on turn 2. 0 fully paralysed (paralysis draw 0). 1 a miss
        (foe evasion +6, accuracy draw 99). 2 the foe's Protect. 3 it lands again: 'rage' is back, no attempt between.
        Turn 1's draws let every lane land."""
        par = {'status': [((0, 0), 1)]}
        lanes = [(RAGE_MOVE, par), (RAGE_MOVE, {'boosts': [((1, 0, 6), 6)]}),
                 (RAGE_MOVE, SLOTS(1, SPLASH, PROTECT)), (RAGE_MOVE, {})]
        n = len(lanes)
        first = self.chance(n)
        second = self.chance(n, accuracy=[0, 99, 0, 0])
        second = second._replace(draws=second.draws.at[0, 0, 2].set(0))   # BeforeMove's paralysis roll, lane 0, side 0
        _, one, views = self.device(lanes, chances=[first])
        self.assertEqual(self.held(one), [True] * n)
        self.assertEqual(self.bag(one, views, 0, 'rage'), [True] * n)
        _, two, views = self.device(lanes, steps=((0, 0), [[0, 0], [0, 0], [0, 1], [0, 0]]), chances=[first, second])
        self.assertEqual(self.held(two), [False, False, False, True])
        self.assertEqual(self.bag(two, views, 0, 'rage'), [False, False, False, True])

    def test_switch_time_pursuit_keeps_rage(self):
        """Turn 1 Rage. Turn 2, Pursuit (slot 1): 0 the foe switches out and the interception (useMove, no attempt) keeps
        'rage'. 1 the foe stays: an ordinary Pursuit attempt ends it."""
        lanes = [(RAGE_MOVE, SLOTS(0, RAGE_MOVE, PURSUIT))] * 2
        _, out, views = self.device(lanes, steps=((0, 0), [[1, 4], [1, 0]]))
        self.assertEqual(self.a(out.step.state.active)[:, 1].tolist(), [1, 0])
        self.assertEqual(int(self.a(out.step.state.hp)[0, 1, 1]), 320)   # Pursuit hit the outgoing mon, not the entrant
        self.assertEqual(self.held(out), [True, False])
        self.assertEqual(self.bag(out, views, 0, 'rage'), [True, False])

    def test_baton_pass_after_rage_passes_none(self):
        """Turn 1 Rage, turn 2 Baton Pass (its own attempt ends Rage), then the pass to bench slot 1: the recipient's bag
        has no 'rage', though baton_copy's name set holds it."""
        lanes = [(RAGE_MOVE, SLOTS(0, RAGE_MOVE, BATONPASS))]
        _, out, views = self.device(lanes, steps=((0, 0), (1, 0), (4, 0)))
        self.assertEqual(self.a(out.step.state.active)[:, 0].tolist(), [1])
        self.assertEqual(self.held(out), [False])
        self.assertEqual(self.bag(out, views, 0, 'rage'), [False])


class RageHostReaderTests(unittest.TestCase):
    """The host reader (src/pokezero/showdown.py _update_volatiles) on literal protocol lines; no JAX."""
    LEAD = ['|switch|p1a: Primeape|Primeape, L80|100/100', '|switch|p2a: Snorlax|Snorlax, L80|100/100', '|turn|1']
    RAGE = ['|move|p1a: Primeape|Rage|p2a: Snorlax', '|-damage|p2a: Snorlax|90/100', '|-singlemove|p1a: Primeape|Rage',
            '|upkeep', '|turn|2']

    def rage(self, *lines):
        from pokezero.showdown import parse_showdown_replay
        replay = parse_showdown_replay([*self.LEAD, *self.RAGE, *lines], battle_id='rage-host-reader')
        return 'rage' in replay.volatiles.get('p1', ())

    def test_a_landed_rage_is_held_and_every_attempt_ends_it(self):
        self.assertTrue(self.rage())
        for name, lines in {
                'another move': ['|move|p1a: Primeape|Tackle|p2a: Snorlax'],
                'paralysis': ['|cant|p1a: Primeape|par'],
                'flinch': ['|cant|p1a: Primeape|flinch'],
                'confusion self-hit': ['|-activate|p1a: Primeape|confusion',
                                       '|-damage|p1a: Primeape|90/100|[from] confusion'],
                'miss': ['|move|p1a: Primeape|Rage|p2a: Snorlax|[miss]', '|-miss|p1a: Primeape|p2a: Snorlax'],
                'Protect': ['|-singleturn|p2a: Snorlax|Protect', '|move|p1a: Primeape|Rage|p2a: Snorlax',
                            '|-activate|p2a: Snorlax|Protect']}.items():
            with self.subTest(attempt=name):
                self.assertFalse(self.rage(*lines))

    def test_consecutive_rage_hits_set_it_again(self):
        self.assertTrue(self.rage(*self.RAGE[:3]))
        self.assertFalse(self.rage(*self.RAGE[:2]))   # the second Rage's own attempt, before its -singlemove

    def test_lines_that_are_no_attempt_of_the_holder_keep_it(self):
        self.assertTrue(self.rage('|move|p1a: Primeape|Pursuit|p2a: Snorlax|[from] Pursuit',
                                  '|-damage|p2a: Snorlax|60/100', '|switch|p2a: Absol|Absol, L80|100/100'))
        self.assertTrue(self.rage('|move|p2a: Snorlax|Tackle|p1a: Primeape', '|-damage|p1a: Primeape|90/100'))
        # Damp's cant names the ability's holder; the mon whose move it stops is the [of] one.
        self.assertTrue(self.rage('|move|p2a: Snorlax|Self-Destruct|p1a: Primeape',
                                  '|cant|p1a: Primeape|ability: Damp|Self-Destruct|[of] p2a: Snorlax'))

    def test_baton_pass_after_rage_passes_none(self):
        self.assertFalse(self.rage('|move|p1a: Primeape|Baton Pass|p1a: Primeape',
                                   '|switch|p1a: Absol|Absol, L80|100/100|[from] Baton Pass'))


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
