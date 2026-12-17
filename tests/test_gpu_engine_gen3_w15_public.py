"""Gen 3 batch W15 public-consequence audit: Magnitude, Present and Tri Attack on the TRAINING path's device-public leg
(transition.step_with_public and gpu_engine/engine_device_public_hooks.py), run EAGERLY (jax.disable_jit) as
tests/test_gpu_engine_gen3_w03b_public.py runs it. States and table: tests/test_gpu_engine_gen3_w15.py's (the W03 authored
320-HP lanes, side 0 faster, both sides Normal), with an explicit random_power block ([n, 2], both seats) and side 0's
secondary roll.

What is checked:
- Present's heal on the public leg: the action-phase -heal publishes the healed HP to BOTH observers (shown percent and
  the attacker-owner readout); the full-HP failure, a Substitute, a Ghost target, Wonder Guard (revealed), Protect
  (blocked) and a miss publish no HP change;
- hidden-state non-leak: draws that select the same branch (the same Magnitude band, Present band or Tri Attack status,
  or a failed Tri Attack secondary) publish bitwise the same carry; so does the user's hidden Atk on a heal; both seat
  orders (side 1 acting on its own column);
- negative controls: draws in different bands / different statuses publish different carries.

Known public gaps (listed in the W15 result, not fixed here; the device leg has no hook for them): Magnitude's
`-activate|USER|move: Magnitude|N` (data/moves.ts:10932-10934, printed at ModifyMove even on a miss / Protect), Present's
`-fail|USER` against a Substitute (data/mods/gen4/moves.ts:1315) and `-fail|TARGET|heal` at full HP
(sim/battle-actions.ts:1261-1266). The non-leak tests below therefore pin the engine's CURRENT carry, which under-reveals
the Magnitude number relative to the simulator; they do not claim the simulator's log is equal.

Nothing in this file has been run by its author.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03b_public as w03bp  # noqa: E402
import test_gpu_engine_gen3_w15 as w15  # noqa: E402
from test_gpu_engine_gen3_w03 import HAS_JAX, GHOST, SPLASH, WONDERGUARD, StepHarness  # noqa: E402
from test_gpu_engine_gen3_w03b import PROTECTS, SUB, WONDER, merge  # noqa: E402
from test_gpu_engine_gen3_w15 import MAGNITUDE, PRESENT, TRIATTACK, foe, foe_move, foe_type  # noqa: E402

STRONG = {'stats': [((0, 0, 1), 400), ((0, 0, 3), 400)]}     # side 0's Atk / SpA (hidden)


def percent(h, max_hp=320):
    """engine_device_trackers._percent: ceil(100 hp / maxhp), 99 below full, 1 above 0."""
    p = -(-100 * h // max_hp)
    if 0 < h < max_hp and p == 100:
        p = 99
    if h > 0 and p == 0:
        p = 1
    return p


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w03bp.DeviceHarness):
    """The W03b public harness over the W15 table; self.power may be [n, 2] (both seats); self.secondary is side 0's
    secondary roll."""
    secondary = 99

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(w15.transition_metadata())

    def chance(self, n, accuracy=0, crit=15, roll=15):
        import jax.numpy as j
        base = StepHarness.chance(self, n, accuracy=accuracy, crit=crit, roll=roll)
        p = np.asarray(self.power, np.int32)
        if p.ndim < 2:
            p = np.stack([np.broadcast_to(p, (n,)), np.zeros(n, np.int32)], axis=1)
        sec = np.full((n, 2), 99, np.int32)
        sec[:, 0] = np.broadcast_to(np.asarray(self.secondary, np.int32), (n,))
        return base._replace(random_power=j.asarray(p, j.int32), secondary=j.asarray(sec))

    def play_public(self, lanes, power, accuracy=0, secondary=99):
        self.secondary = secondary
        return self.device_run(lanes, power, accuracy=accuracy)

    def assert_same(self, out, n, lane, others):
        base = self.lane_carry(out.trackers, lane, n)
        for other in others:
            leaves = self.lane_carry(out.trackers, other, n)
            self.assertEqual(len(base), len(leaves))
            for k, (x, y) in enumerate(zip(base, leaves)):
                with self.subTest(lane=lane, other=other, leaf=k):
                    np.testing.assert_array_equal(x, y)

    def assert_differs(self, out, n, lane, other):
        a, b = self.lane_carry(out.trackers, lane, n), self.lane_carry(out.trackers, other, n)
        self.assertTrue(any(not np.array_equal(x, y) for x, y in zip(a, b)), (lane, other))


class PresentHealPublicTests(DeviceHarness, unittest.TestCase):
    def test_heal_published_to_both_observers(self):
        """Side 1 at 200 (63%) unless stated. 0 heal -> 280 (88%); 1 heal at 300 -> 320 (100%); 2 full HP: fails, 100%;
        3 an 80-HP Substitute: 200; 4 Ghost: 200; 5 Wonder Guard: 200, revealed; 6 Protect: 200, blocked; 7 a miss (roll 99
        at accuracy 90): 200; 8 at 1 -> 81 (26%)."""
        lanes = [(PRESENT, foe(hp=200)), (PRESENT, foe(hp=300)), (PRESENT, {}), (PRESENT, merge(foe(hp=200), SUB(80))),
                 (PRESENT, merge(foe(hp=200), foe_type(GHOST))), (PRESENT, merge(foe(hp=200), WONDER)),
                 (PRESENT, merge(foe(hp=200), PROTECTS)), (PRESENT, foe(hp=200)), (PRESENT, foe(hp=1))]
        n = len(lanes)
        want = [280, 320, 320, 200, 200, 200, 200, 200, 81]
        init, out, views = self.play_public(lanes, 0, accuracy=[0] * 7 + [99, 0])
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), want)
        self.assertEqual(self.a(out.trackers.hp_percent)[:, 1, 0].tolist(), [percent(h) for h in want])
        np.testing.assert_allclose(self.a(views[0].hp_fraction)[:, 0], np.asarray([percent(h) for h in want]) / 100,
                                   atol=1e-6)
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0, 0, 0, 80, 0, 0, 0, 0, 0])
        self.assert_public_controls(init, out, views, move=PRESENT, blocked=[0] * 6 + [1, 0, 0],
                                    revealed=[0] * 5 + [WONDERGUARD, 0, 0, 0], fainted=[False] * n)

    def test_the_heal_reads_no_hidden_attack(self):
        """Present's heal reads none of the user's stats: a twin with Atk / SpA 400 publishes the same carry."""
        import jax
        lanes = [(PRESENT, foe(hp=200)), (PRESENT, foe(hp=1)), (PRESENT, {}), (PRESENT, merge(foe(hp=200), SUB(80)))]
        twin = [(m, merge(e, STRONG)) for m, e in lanes]
        _, a, _ = self.play_public(lanes, 1)
        _, b, _ = self.play_public(twin, 1)
        la, ta = jax.tree_util.tree_flatten(a.trackers)
        lb, tb = jax.tree_util.tree_flatten(b.trackers)
        self.assertEqual(ta, tb)
        for k, (x, y) in enumerate(zip(la, lb)):
            with self.subTest(leaf=k):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class BandNonLeakTests(DeviceHarness, unittest.TestCase):
    def test_magnitude_draws_in_one_band_publish_the_same_carry(self):
        """Lanes 0-3: v = 0, 4, 100, 30200 (all band 0, BP 10); 4: v = 99 (band 6, negative control); 5-6 Protect at v 0
        and v 99; 7 a Flying target at v 99."""
        lanes = [(MAGNITUDE, {})] * 5 + [(MAGNITUDE, PROTECTS)] * 2 + [(MAGNITUDE, foe_type(w15.FLYING))]
        n = len(lanes)
        _, out, _ = self.play_public(lanes, [0, 4, 100, 30200, 99, 0, 99, 99])
        self.assert_same(out, n, 0, (1, 2, 3))
        self.assert_differs(out, n, 0, 4)
        self.assert_same(out, n, 5, (6,))

    def test_present_draws_in_one_band_publish_the_same_carry(self):
        """Lanes at 200: v 0 / 1 / 10 (heal); v 2 / 5 (40); v 6 / 8 (80); v 9 (120)."""
        lanes = [(PRESENT, foe(hp=200))] * 8
        _, out, _ = self.play_public(lanes, [0, 1, 10, 2, 5, 6, 8, 9])
        self.assert_same(out, 8, 0, (1, 2))
        self.assert_same(out, 8, 3, (4,))
        self.assert_same(out, 8, 5, (6,))
        for a, b in ((0, 3), (3, 5), (5, 7), (0, 7)):
            self.assert_differs(out, 8, a, b)

    def test_tri_attack_status_and_failed_secondary(self):
        """Roll 0: v 0 / 3 (brn) equal, v 1 (par) differs; roll 99: v 0 / 1 / 2 equal (no status, the draw is unused)."""
        lanes = [(TRIATTACK, {})] * 6
        _, out, _ = self.play_public(lanes, [0, 3, 1, 0, 1, 2], secondary=[0, 0, 0, 99, 99, 99])
        self.assertEqual(self.a(out.step.state.status)[:, 1, 0].tolist(), [w15.BRN, w15.BRN, w15.PAR, 0, 0, 0])
        self.assert_same(out, 6, 0, (1,))
        self.assert_differs(out, 6, 0, 2)
        self.assert_same(out, 6, 3, (4, 5))

    def test_side_one_acting_on_its_own_column(self):
        """Both seat orders: side 1 Magnitude / Present (side 0 Splash) reads column 1; side 0's column never shows."""
        lanes = [(SPLASH, foe_move(MAGNITUDE))] * 4 + [(SPLASH, merge(foe_move(PRESENT), {'hp': [((0, 0), 200)]}))] * 4
        p = np.zeros((8, 2), np.int32)
        p[:, 1] = [0, 4, 99, 0, 0, 1, 9, 0]
        p[:, 0] = [0, 99, 0, 30299, 0, 7, 0, 3]
        _, out, _ = self.play_public(lanes, p)
        self.assert_same(out, 8, 0, (1, 3))
        self.assert_differs(out, 8, 0, 2)
        self.assert_same(out, 8, 4, (5, 7))
        self.assert_differs(out, 8, 4, 6)
        self.assertEqual(self.a(out.step.state.hp)[4:, 0, 0].tolist()[:2], [280, 280])


# ---------------------------------------------------------------------------------------------------------------------
# W15 amendment (reviewer amendments 1b and 1c on the public leg). Nothing below has been run by its author.
# ---------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AmendDeviceHarness(DeviceHarness):
    """DeviceHarness over tests/test_gpu_engine_gen3_w15.py amend_metadata (Sleep Talk, Pressure, Lum Berry appended)."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(w15.amend_metadata())


class TriAttackLumSynchronizePublicTests(AmendDeviceHarness, unittest.TestCase):
    """Reviewer amendment 1b: Lum Berry and Synchronize after a Tri Attack status, as both observers read them. Side 0 Tri
    Attacks (secondary roll 0 unless stated), side 1 Splashes. The engine side (secondary.after_status_event: reflect
    first, then each event's Lum; engine_device_public_hooks.item_changes: the consumption reveals the item and marks it
    removed, then observe polls the cured status; reveal_ability on a reflection) is what is pinned:
    0 side 1 Lum, v0 brn -> cured, Lum revealed and removed; 1 Lum, v2 frz -> cured, the same; 2 no item, v0 -> brn shown;
    3 Lum, the secondary fails -> nothing shown, Lum not revealed; 4 Synchronize, v1 -> par on both, Synchronize revealed;
    5 Synchronize, v2 -> frz on side 1 only, nothing revealed; 6 Synchronize + Lum, v0 -> side 0 brn (reflected), side 1
    cured, both revealed; 7 Synchronize, side 0 Lum, v1 -> side 1 par, side 0's Lum revealed, removed and side 0 cured."""
    def test_both_observers(self):
        LUM, SYNC = w15.LUM, w15.SYNCHRONIZE
        sync = foe(ability=SYNC)
        lanes = [(TRIATTACK, foe(item=LUM)), (TRIATTACK, foe(item=LUM)), (TRIATTACK, {}), (TRIATTACK, foe(item=LUM)),
                 (TRIATTACK, sync), (TRIATTACK, sync), (TRIATTACK, foe(ability=SYNC, item=LUM)),
                 (TRIATTACK, merge(sync, {'item': [((0, 0), LUM)]}))]
        n = len(lanes)
        _, out, views = self.play_public(lanes, [0, 2, 0, 0, 1, 2, 0, 1], secondary=[0, 0, 0, 99, 0, 0, 0, 0])
        t = out.trackers
        status1 = [0, 0, w15.BRN, 0, w15.PAR, w15.FRZ, 0, w15.PAR]
        status0 = [0, 0, 0, 0, w15.PAR, 0, w15.BRN, 0]
        self.assertEqual(self.a(out.step.state.status)[:, 1, 0].tolist(), status1)
        self.assertEqual(self.a(out.step.state.status)[:, 0, 0].tolist(), status0)
        # The shared carry, both seats.
        self.assertEqual(self.a(t.status)[:, 1, 0].tolist(), status1)
        self.assertEqual(self.a(t.status)[:, 0, 0].tolist(), status0)
        item1 = [LUM, LUM, 0, 0, 0, 0, LUM, 0]
        item0 = [0] * 7 + [LUM]
        self.assertEqual(self.a(t.shown_item)[:, 1, 0].tolist(), item1)
        self.assertEqual(self.a(t.shown_item)[:, 0, 0].tolist(), item0)
        self.assertEqual([int(x) for x in self.a(t.item_removed)[:, 1, 0]], [int(bool(x)) for x in item1])
        self.assertEqual([int(x) for x in self.a(t.item_removed)[:, 0, 0]], [int(bool(x)) for x in item0])
        self.assertEqual(self.a(t.shown_ability)[:, 1, 0].tolist(), [0, 0, 0, 0, SYNC, 0, SYNC, SYNC])
        self.assertFalse(self.a(t.shown_ability)[:, 0].any())
        # Observer 0 reads side 1 as its foe; observer 1 reads side 0.
        for observer, status, item in ((0, status1, item1), (1, status0, item0)):
            with self.subTest(observer=observer):
                self.assertEqual(self.a(views[observer].status)[:, 0].tolist(), status)
                self.assertEqual(self.a(views[observer].item)[:, 0].tolist(), item)
                self.assertEqual([int(x) for x in self.a(views[observer].item_removed)[:, 0]], [int(bool(x)) for x in item])
        self.assertEqual(self.a(views[0].ability)[:, 0].tolist(), [0, 0, 0, 0, SYNC, 0, SYNC, SYNC])
        self.assertFalse(self.a(views[1].ability)[:, 0].any())
        # Negative control: the cured lane and the never-statused lane differ only by the revealed / removed Lum.
        self.assert_differs(out, n, 0, 3)


class PressureCalledMovePublicTests(AmendDeviceHarness, unittest.TestCase):
    """Reviewer amendment 1c on the public leg: side 0 (asleep) Sleep Talks into the member in slot 1. The Pressure holder's
    owner (observer 1, who knows its own Pressure; tests/test_gpu_engine_device_public_move_parity.py
    test_sleep_talk_called_move_charges_pressure_extra_pp_to_caller_matching_b2) reads 2 PP used on Sleep Talk (revealed
    first) and 0 on the called move (revealed second); without Pressure 1 and 0. Lane 6: the called Splash into Pressure
    costs Sleep Talk 1."""
    def test_observer_reads_the_charge_on_sleep_talk(self):
        sleeping = {'status': [((0, 0), w15.SLP)], 'status_counter': [((0, 0), 4)]}
        pressured = foe(ability=w15.PRESSURE)
        called = lambda move:{'moves': [((0, 0, 1), move)]}
        lanes = []
        for move in (MAGNITUDE, PRESENT, TRIATTACK):
            lanes += [(w15.SLEEPTALK, merge(sleeping, called(move), pressured)), (w15.SLEEPTALK, merge(sleeping, called(move)))]
        lanes += [(w15.SLEEPTALK, merge(sleeping, pressured))]
        _, out, views = self.play_public(lanes, [50, 50, 2, 2, 1, 1, 0])
        self.assertEqual(self.a(out.step.state.pp)[:, 0, 0, 0].tolist(), [8, 9, 8, 9, 8, 9, 9])
        self.assertEqual(self.a(out.step.state.pp)[:, 0, 0, 1].tolist(), [10] * 7)
        used = self.a(views[1].move_pp_used)[:, 0]
        self.assertEqual(used[:, 0].tolist(), [2, 1, 2, 1, 2, 1, 1])
        self.assertEqual(used[:, 1].tolist(), [0] * 7)


if __name__ == '__main__':
    unittest.main()
