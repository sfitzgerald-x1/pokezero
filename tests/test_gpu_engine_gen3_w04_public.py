"""Gen 3 batch W04 public-consequence audit: Reflect, Light Screen, Brick Break, Safeguard and Mist on the TRAINING path's
device-public leg (transition.step_with_public and gpu_engine/engine_device_public_hooks.py), not the lifecycle / FULL
writer (which marks every W04 consequence UNKNOWN: status_callbacks.unknown at each W04 site in transition.py).

Every device run is EAGER (jax.disable_jit), as tests/test_gpu_engine_gen3_w03_public.py runs it. The states and the
kernel table are tests/test_gpu_engine_gen3_w04.py's (StepHarness: 320-HP level-100 lanes, every stat 200, side 0 faster,
side 0 uses its slot-0 move, side 1 Splash unless stated; no crit, maximum damage roll unless stated).

What is checked:
- the move line of each setter (revealed and charged) for the shared carry;
- placement and expiry: expired counters are zero, a surviving Mist counter is decremented, and every carry field a
  side condition does not drive equals the condition-free world's (whole-carry equality is not required: the v6 public
  carry, batch E1, carries the counters); a separate hidden-state non-leak control on the same conditions;
- version-scoped observations: v4 / v5 observations carry no side-condition column (reviewer ruling T4); the later
  v6 carry is not prohibited;
- a screened hit and a screened crit: the published HP facts for BOTH observers are the true (halved / unhalved) loss;
- a blocked status (Safeguard) and a blocked stat drop (Mist): the carry's status and stages equal the true, unchanged
  ones, and differ from the unguarded controls;
- Brick Break's removal: its own unscreened damage is published; Protect / miss / immunity controls;
- a hidden-information control: two worlds differing only in unrevealed facts publish bitwise the same carry.

Simulator literals: see tests/test_gpu_engine_gen3_w04.py (data/mods/gen4/moves.ts:1131-1139, :750-758 screens;
data/mods/gen3/moves.ts:107-115 Brick Break; data/moves.ts:15598-15617 Safeguard; :12093-12108 Mist).
"""
import math
import re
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
    def test_the_move_line_is_published(self):
        lanes = [(REFLECT, {}), (LIGHTSCREEN, {}), (MIST, {}), (SAFEGUARD, {}), (REFLECT, counters(reflect=(0, 3)))]
        init, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.reflect_counter)[:, 0].tolist(), [4, 0, 0, 0, 2])
        moves = self.a(out.trackers.observed_moves)[:, 0, 0]
        self.assertEqual(moves[:, 0].tolist(), [REFLECT, LIGHTSCREEN, MIST, SAFEGUARD, REFLECT])
        self.assertFalse(moves[:, 1:].any())
        self.assertEqual(self.a(out.trackers.pp_used)[:, 0, 0, 0].tolist(), [1] * 5)
        # Which observation versions carry side-condition columns is checked by VersionScopedObservationTests below
        # (v4 / v5 carry none). The device carry may gain a side-condition leaf (the v6 public carry, reviewer ruling
        # T4 / batch E1); nothing here forbids it.

    # A carry leaf whose key path names a side condition (the v6 public carry, batch E1, adds such leaves; e.g.
    # Trackers.side_screens per gpu_engine/v6_fact_sources.py:7-8). Every other carry leaf is unaffected by a side
    # condition's expiry or decrement and must stay equal across the two worlds below.
    SIDE_CONDITION_LEAF = re.compile(r'reflect|light_?screen|screen|safeguard|mist|side_?cond|side_?timer')

    def unaffected_leaves(self, carry):
        import jax
        leaves, _ = jax.tree_util.tree_flatten_with_path(carry)
        return {jax.tree_util.keystr(path): leaf for path, leaf in leaves
                if not self.SIDE_CONDITION_LEAF.search(jax.tree_util.keystr(path).lower())}

    def assert_same_unaffected(self, a, b):
        left, right = self.unaffected_leaves(a), self.unaffected_leaves(b)
        self.assertEqual(sorted(left), sorted(right))
        self.assertTrue(left)   # the comparison is not empty
        for name in sorted(left):
            with self.subTest(leaf=name):
                np.testing.assert_array_equal(np.asarray(left[name]), np.asarray(right[name]))

    def test_expired_counters_are_zero_the_surviving_mist_decrements_and_unaffected_carry_fields_are_equal(self):
        """Reflect ends at this residual on side 0 (1 -> 0) and Safeguard on side 1 (1 -> 0); Mist on side 0 survives
        (4 -> 3: -1 at each residual, tests/test_gpu_engine_gen3_w04.py DurationTests). Against a world with no side
        condition: the expired counters are zero, the surviving Mist counter is decremented, and every carry field a
        side condition does not drive is equal. (Replaces the whole-carry equality, which a carried Mist counter makes
        wrong: reviewer verdict section 5, E1.)"""
        plain = [(SPLASH, {}), (SPLASH, {})]
        ending = [(SPLASH, counters(reflect=(0, 1))), (SPLASH, counters(safeguard=(1, 1), mist=(0, 4)))]
        init_a, out_a, _ = self.device(plain)
        init_b, out_b, _ = self.device(ending)
        before, after, control = init_b.state, out_b.step.state, out_a.step.state
        # The authored counters before the step.
        self.assertEqual(self.a(before.reflect_counter).tolist(), [[1, 0], [0, 0]])
        self.assertEqual(self.a(before.safeguard_counter).tolist(), [[0, 0], [0, 1]])
        self.assertEqual(self.a(before.mist_counter).tolist(), [[0, 0], [4, 0]])
        # Expired counters are zero (as in the world without them); nothing else was set.
        self.assertEqual(self.a(after.reflect_counter).tolist(), [[0, 0], [0, 0]])
        self.assertEqual(self.a(after.safeguard_counter).tolist(), [[0, 0], [0, 0]])
        self.assertEqual(self.a(after.light_screen_counter).tolist(), [[0, 0], [0, 0]])
        # The surviving Mist counter is decremented once, on its own side only.
        self.assertEqual(self.a(after.mist_counter).tolist(), [[0, 0], [3, 0]])
        for name in ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter'):
            self.assertFalse(self.a(getattr(control, name)).any(), name)
        # Every carry field a side condition does not drive is equal, at initialization and after the step.
        self.assert_same_unaffected(init_a.trackers, init_b.trackers)
        self.assert_same_unaffected(out_a.trackers, out_b.trackers)

    def test_an_expiring_condition_leaks_no_hidden_state(self):
        """Hidden-state non-leak control, independent of the comparison above: the same expiring / surviving conditions
        in two worlds that differ only in unrevealed facts (unused move slots, a bench member's HP and moves) publish
        bitwise the same carry, side-condition leaves included."""
        ending = [(SPLASH, counters(reflect=(0, 1))), (SPLASH, counters(safeguard=(1, 1), mist=(0, 4)))]
        hidden = {'moves': [((0, 0, 1), TACKLE), ((0, 0, 2), PROTECT), ((1, 0, 3), SURF), ((1, 1, 0), TACKLE)],
                  'hp': [((1, 1), 150), ((0, 2), 200)]}
        twin = [(move, merge(edits, hidden)) for move, edits in ending]
        init_a, out_a, _ = self.device(ending)
        init_b, out_b, _ = self.device(twin)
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


class VersionScopedObservationTests(unittest.TestCase):
    """Reviewer ruling T4: no v4 / v5 observation column carries a side condition. The legacy writer still computes the
    screen flags and the eight turn counters (src/pokezero/showdown.py NUMERIC_SELF_SCREENS ... NUMERIC_OPP_MIST_TURNS),
    v3 drops them (V3_DROPPED_LEGACY_NUMERIC_INDICES, showdown.py:811-828), v4 keeps that drop
    (V4_DROPPED_LEGACY_NUMERIC_INDICES, :1083-1087), and v5 appends belief tokens to the v4 rows with unchanged v4 widths
    (src/pokezero/v5_contract.py:26-28, :288-291, :357-358). Scoped to v4 / v5: the v6 side-timer columns
    (state.side_timers.v1) are a later contract and are not prohibited here. No JAX needed."""

    @staticmethod
    def side_condition_columns():
        from pokezero import showdown as sd
        return {sd.NUMERIC_SELF_SCREENS, sd.NUMERIC_OPP_SCREENS,
                sd.NUMERIC_SELF_REFLECT_TURNS, sd.NUMERIC_SELF_LIGHT_SCREEN_TURNS, sd.NUMERIC_SELF_SAFEGUARD_TURNS,
                sd.NUMERIC_SELF_MIST_TURNS, sd.NUMERIC_OPP_REFLECT_TURNS, sd.NUMERIC_OPP_LIGHT_SCREEN_TURNS,
                sd.NUMERIC_OPP_SAFEGUARD_TURNS, sd.NUMERIC_OPP_MIST_TURNS}

    def test_the_columns_are_real_writer_columns(self):
        """Control: the ten names are ten distinct columns of the writer row v4 projects, so their absence below is a
        real drop, not an empty check."""
        from pokezero import showdown as sd
        columns = self.side_condition_columns()
        self.assertEqual(len(columns), 10)
        self.assertLessEqual(columns, set(range(sd.V4_PRIVATE_WRITER_NUMERIC_FEATURE_COUNT)))

    def test_v4_observations_carry_no_side_condition_column(self):
        from pokezero import showdown as sd
        columns = self.side_condition_columns()
        self.assertLessEqual(columns, sd.V4_DROPPED_LEGACY_NUMERIC_INDICES)
        self.assertFalse(columns & set(sd.V4_NUMERIC_LEGACY_INDEX_BY_NEW_INDEX))
        for column in sorted(columns):
            with self.subTest(column=column), self.assertRaises(ValueError):
                sd.v4_numeric_index(column)

    def test_v5_observations_keep_the_v4_numeric_row(self):
        """v5's numeric row is v4's (same width; the belief tokens are appended rows, not columns), so it carries no
        side-condition column either."""
        from pokezero import showdown as sd
        from pokezero import v5_contract as v5
        self.assertEqual(v5.V4_SPEC.numeric_feature_count, v5.NUMERIC_FEATURES)
        self.assertEqual(sd.V4_REPLAY_OBSERVATION_SPEC.numeric_feature_count, v5.NUMERIC_FEATURES)


if __name__ == '__main__':
    unittest.main()
