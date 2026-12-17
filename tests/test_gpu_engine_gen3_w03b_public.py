"""Gen 3 batch W03b public-consequence audit: Psywave on the TRAINING path's device-public leg
(transition.step_with_public and gpu_engine/engine_device_public_hooks.py), run EAGERLY (jax.disable_jit) as
tests/test_gpu_engine_gen3_w03_public.py runs it. States and table: tests/test_gpu_engine_gen3_w03b.py's harness (the
W03 authored 320-HP lanes, side 0 faster and acting with its slot-0 move, side 1 Splash unless stated), with an explicit
random_power column.

What is checked:
- the published HP facts for BOTH observers as literal values (shown percent, the settled previous-turn damage pair, the
  observer-relative readout), for hits at several levels / draws, the minimum-1 hit, a miss, Protect, a Dark immunity
  and Wonder Guard (blocked and revealed);
- Substitute (X23 truncate rule): the public follows engine state. A hit truncated to 0 and a hit that removes 1 HP of
  the Substitute publish bitwise the same carry (Showdown prints the same Substitute-damage activation for both and
  never prints a Substitute's HP); a breaking hit ends the published Substitute (sub_present from engine state,
  engine_device_public_hooks.public_move_state) and differs from them (negative control); nothing spills to the
  Pokemon's published HP;
- hidden-state non-leak: worlds differing only in unrevealed facts (Atk / SpA, the target's SpD, unused slots, bench)
  publish bitwise the same carry, since Psywave reads none of them;
- the set-posterior readers classify Psywave as a fixed-damage move (refused as a class, as before this batch).

Simulator: data/moves.ts:14301-14303 (damageCallback), data/mods/gen5/moves.ts:651-654 (accuracy 80),
sim/battle-actions.ts:1660-1665 (immunity before the callback; no crit), data/mods/gen4/moves.ts:1309-1340 (Substitute:
the hit is absorbed, no -damage on the Pokemon), data/mods/gen4/abilities.ts:593-597 (Wonder Guard -immune [from]).
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03_public as w03p  # noqa: E402
import test_gpu_engine_gen3_w03b as w03b  # noqa: E402
from test_gpu_engine_gen3_w03 import HAS_JAX, PSYWAVE, TACKLE, PROTECT, COUNTER, ENDURE, WONDERGUARD  # noqa: E402
from test_gpu_engine_gen3_w03b import DARKNESS, PROTECTS, SUB, WONDER, level, merge  # noqa: E402

EVADES = {'boosts': [((1, 0, 6), 1)]}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w03p.DeviceHarness):
    """The W03 public harness over the W03b table; self.power is side 0's random_power column for the next device run."""
    power = 0

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(w03b.transition_metadata())

    def chance(self, n, accuracy=0, crit=15, roll=15):
        import jax.numpy as j
        base = super().chance(n, accuracy=accuracy, crit=crit, roll=roll)
        p = np.zeros((n, 2), np.int32);p[:, 0] = np.broadcast_to(np.asarray(self.power, np.int32), (n,))
        return base._replace(random_power=j.asarray(p))

    def device_run(self, lanes, power, accuracy=0):
        self.power = power
        return self.device(lanes, accuracy=accuracy)

    def lane_carry(self, trackers, lane, n):
        """Every batched leaf of the public carry at one lane."""
        import jax
        return [np.asarray(x)[lane] for x in jax.tree_util.tree_leaves(trackers)
                if np.ndim(x) and np.shape(x)[0] == n]


class PsywavePublicTests(DeviceHarness, unittest.TestCase):
    def test_psywave_published_facts_both_observers(self):
        """0 L100 v0: 50 (270, 85%); 1 L100 v100: 150 (170, 54%); 2 L1 v0: the minimum 1 (319, 99%); 3 L50 v1: 25
        (295, 93%); 4 a miss (roll 99 at accuracy 80); 5 Protect (blocked once); 6 a Dark target: bare -immune, nothing
        revealed; 7 Wonder Guard: blocked and revealed; 8 L37 v57: 39 (281, 88%)."""
        lanes = [(PSYWAVE, {}), (PSYWAVE, {}), (PSYWAVE, level(user=1)), (PSYWAVE, level(user=50)), (PSYWAVE, {}),
                 (PSYWAVE, PROTECTS), (PSYWAVE, DARKNESS), (PSYWAVE, WONDER), (PSYWAVE, level(user=37))]
        init, out, views = self.device_run(lanes, [0, 100, 0, 1, 100, 100, 100, 100, 57],
                                    accuracy=[0, 0, 0, 0, 99, 0, 0, 0, 0])
        self.assert_victim(out, views, 1, hp_after=[270, 170, 319, 295, 320, 320, 320, 320, 281],
                           percent=[85, 54, 99, 93, 100, 100, 100, 100, 88],
                           shown=[.15, .46, .01, .07, 0, 0, 0, 0, .12],
                           exact=[.15625, .46875, .003125, .078125, 0, 0, 0, 0, .121875])
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0] * 9)
        self.assert_public_controls(init, out, views, move=PSYWAVE, blocked=[0, 0, 0, 0, 0, 1, 0, 0, 0],
                                    revealed=[0] * 7 + [WONDERGUARD, 0], fainted=[False] * 9)


class SubstitutePublicTests(DeviceHarness, unittest.TestCase):
    """X23 truncate rule on the public leg. Lanes (80-HP Substitute unless stated, side 0 at level 1 unless stated):
    0 v0: truncated to 0 (Substitute keeps 80); 1 v100: 1 (79); 2 v50: 1 (79); 3 L100 v100: breaks it (150 >= 80);
    4 L100 v0 on a 50-HP Substitute: exactly 50 breaks it; 5 a miss (roll 99) behind it; 6 L1 v0 with no Substitute
    (the minimum 1 hits the Pokemon); 7 L50 v1: 25 (55)."""
    LANES = [(PSYWAVE, merge(level(user=1), SUB(80))), (PSYWAVE, merge(level(user=1), SUB(80))),
             (PSYWAVE, merge(level(user=1), SUB(80))), (PSYWAVE, SUB(80)), (PSYWAVE, SUB(50)),
             (PSYWAVE, merge(level(user=1), SUB(80))), (PSYWAVE, level(user=1)), (PSYWAVE, merge(level(user=50), SUB(80)))]
    POWER = [0, 100, 50, 100, 0, 0, 0, 1]

    def test_engine_state_and_published_hp(self):
        init, out, views = self.device_run(self.LANES, self.POWER, accuracy=[0, 0, 0, 0, 0, 99, 0, 0])
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [80, 79, 79, 0, 0, 80, 0, 55])
        # Nothing spills over: only lane 6 (no Substitute) loses Pokemon HP.
        self.assert_victim(out, views, 1, hp_after=[320] * 6 + [319, 320], percent=[100] * 6 + [99, 100],
                           shown=[0] * 6 + [.01, 0], exact=[0] * 6 + [.003125, 0])

    def test_a_zero_truncated_hit_publishes_what_a_one_hp_hit_publishes(self):
        """Lanes 0 (0 removed), 1 and 2 (1 removed) are publicly identical: the same move line, the same absorbed hit, no
        HP change on the Pokemon, the Substitute still up. Their carries are bitwise equal lane for lane."""
        n = len(self.LANES)
        _, out, _ = self.device_run(self.LANES, self.POWER, accuracy=[0, 0, 0, 0, 0, 99, 0, 0])
        zero = self.lane_carry(out.trackers, 0, n)
        for lane in (1, 2):
            other = self.lane_carry(out.trackers, lane, n)
            self.assertEqual(len(zero), len(other))
            for k, (x, y) in enumerate(zip(zero, other)):
                with self.subTest(lane=lane, leaf=k):
                    np.testing.assert_array_equal(x, y)

    def test_a_breaking_hit_ends_the_published_substitute(self):
        """Negative control: lanes 3 and 4 break the Substitute, which the public carry records (it differs from the
        zero-truncated lane 0 in at least one leaf); the Pokemon's published HP stays 100%."""
        n = len(self.LANES)
        init, out, _ = self.device_run(self.LANES, self.POWER, accuracy=[0, 0, 0, 0, 0, 99, 0, 0])
        zero = self.lane_carry(out.trackers, 0, n)
        for lane in (3, 4):
            broken = self.lane_carry(out.trackers, lane, n)
            self.assertTrue(any(not np.array_equal(x, y) for x, y in zip(zero, broken)), lane)
        self.assertEqual(self.a(out.trackers.hp_percent)[[3, 4], 1, 0].tolist(), [100, 100])


class HiddenStateNonLeakTests(DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds identical in every public fact; the twin adds the user's Atk / SpA 400, the target's SpD 400,
        unused move slots on both sides and a bench member's HP. Psywave reads none of these (data/moves.ts:14302), so
        the public carry after the step (and at initialization) is bitwise the same."""
        import jax
        lanes = [(PSYWAVE, {}), (PSYWAVE, level(user=50)), (PSYWAVE, merge(level(user=1), SUB(80))),
                 (PSYWAVE, SUB(80)), (PSYWAVE, PROTECTS), (PSYWAVE, DARKNESS), (PSYWAVE, level(user=37)),
                 (PSYWAVE, WONDER)]
        power = [0, 1, 0, 100, 100, 100, 57, 100]
        hidden = {'stats': [((0, 0, 1), 400), ((0, 0, 3), 400), ((1, 0, 4), 400)],
                  'moves': [((0, 0, 1), TACKLE), ((0, 0, 2), PROTECT), ((0, 0, 3), COUNTER),
                            ((1, 0, 1), TACKLE), ((1, 0, 2), COUNTER), ((1, 0, 3), ENDURE), ((1, 1, 0), TACKLE)],
                  'hp': [((1, 1), 150), ((0, 2), 200)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device_run(lanes, power)
        init_b, out_b, _ = self.device_run(twin, power)
        self.assertEqual(self.a(out_a.step.state.hp)[:, 1, 0].tolist(), [270, 295, 320, 320, 320, 320, 281, 320])
        np.testing.assert_array_equal(self.a(out_a.step.state.hp)[:, :, 0], self.a(out_b.step.state.hp)[:, :, 0])
        for label, a, b in (('initialize', init_a.trackers, init_b.trackers), ('step', out_a.trackers, out_b.trackers)):
            leaves_a, tree_a = jax.tree_util.tree_flatten(a)
            leaves_b, tree_b = jax.tree_util.tree_flatten(b)
            self.assertEqual(tree_a, tree_b)
            for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
                with self.subTest(carry=label, leaf=k):
                    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class SetPosteriorClassTests(unittest.TestCase):
    """Both set-posterior readers keep Psywave in their fixed-damage class (refused as a move class; no new operand)."""
    def test_psywave_is_a_fixed_damage_move_in_both_readers(self):
        from gpu_engine import device_set_posterior
        from pokezero import set_posterior
        self.assertIn('psywave', device_set_posterior.FIXED_DAMAGE_MOVES)
        self.assertIn('psywave', set_posterior.FIXED_DAMAGE_MOVES)
        self.assertNotIn('tackle', device_set_posterior.FIXED_DAMAGE_MOVES)


if __name__ == '__main__':
    unittest.main()
