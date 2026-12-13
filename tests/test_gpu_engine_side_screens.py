"""Reflect, Light Screen and Brick Break's removal (gpu_engine/side_screens.py): the state rules in isolation.

The two-engine proof against the pinned simulator is the move-proof run; these checks pin each rule's arithmetic and
its guards so a deliberate break fails by assertion here.
"""
import unittest

import jax.numpy as jnp
import numpy as np

from gpu_engine import mechanics as m
from gpu_engine import side_screens as screens
from gpu_engine.state import empty_state

VOCAB = ['_none', 'tackle', 'reflect', 'lightscreen', 'brickbreak']
TABLE = screens.from_metadata(dict(vocabulary=dict(moves=VOCAB)))
ROWS = jnp.arange(4)


def state(reflect=((0, 0),) * 4, light=((0, 0),) * 4):
    return empty_state(4)._replace(reflect_turns=jnp.asarray(reflect, jnp.int32),
                                   light_screen_turns=jnp.asarray(light, jnp.int32))


class TableTests(unittest.TestCase):
    def test_rows_follow_the_vocabulary(self):
        self.assertEqual(np.asarray(TABLE.sets).tolist(), [0, 0, 1, 2, 0])
        self.assertEqual(np.asarray(TABLE.brick_break).tolist(), [False, False, False, False, True])

    def test_empty_state_carries_zero_leaves_and_a_legacy_state_does_not(self):
        s = empty_state(3)
        self.assertTrue(screens.present(s))
        self.assertEqual(np.asarray(s.reflect_turns).tolist(), [[0, 0]] * 3)
        self.assertEqual(np.asarray(s.light_screen_turns).tolist(), [[0, 0]] * 3)
        self.assertFalse(screens.present(s._replace(reflect_turns=None, light_screen_turns=None)))


class UseTests(unittest.TestCase):
    def test_set_for_five_turns_on_the_users_side(self):
        moves = jnp.asarray([2, 3, 1, 2])
        acts = jnp.asarray([True, True, True, False])
        r = screens.use(state(), TABLE, 1, moves, acts, ROWS)
        self.assertEqual(np.asarray(r.state.reflect_turns).tolist(), [[0, 5], [0, 0], [0, 0], [0, 0]])
        self.assertEqual(np.asarray(r.state.light_screen_turns).tolist(), [[0, 0], [0, 5], [0, 0], [0, 0]])
        self.assertEqual(np.asarray(r.started).tolist(), [True, True, False, False])
        self.assertEqual(np.asarray(r.failed).tolist(), [False] * 4)
        self.assertEqual(np.asarray(r.kind).tolist()[:2], [screens.REFLECT, screens.LIGHT_SCREEN])

    def test_reuse_while_active_fails_and_keeps_the_timer(self):
        s = state(reflect=((3, 0), (0, 0), (2, 0), (0, 0)), light=((0, 0), (1, 0), (0, 0), (0, 0)))
        r = screens.use(s, TABLE, 0, jnp.asarray([2, 3, 3, 2]), jnp.ones(4, bool), ROWS)
        self.assertEqual(np.asarray(r.failed).tolist(), [True, True, False, False])
        self.assertEqual(np.asarray(r.started).tolist(), [False, False, True, True])
        self.assertEqual(np.asarray(r.state.reflect_turns)[:, 0].tolist(), [3, 0, 2, 5])
        self.assertEqual(np.asarray(r.state.light_screen_turns)[:, 0].tolist(), [0, 1, 5, 0])


class DamageTests(unittest.TestCase):
    def test_category_selects_the_screen(self):
        s = state(reflect=((0, 4),) * 4, light=((0, 0), (0, 2), (0, 0), (0, 2)))
        physical = jnp.asarray([True, True, False, False])
        self.assertEqual(np.asarray(screens.halves(s, 1, physical, ROWS)).tolist(), [True, True, False, True])
        self.assertEqual(np.asarray(screens.halves(s, 0, physical, ROWS)).tolist(), [False] * 4)

    def test_gen3_damage_halves_and_a_critical_hit_ignores_it(self):
        kw = dict(level=100, power=80, attack=300, defense=200, stab=False, roll=100)
        plain = int(m.gen3_damage(**kw, screen=False))
        halved = int(m.gen3_damage(**kw, screen=True))
        self.assertEqual(halved, int(m.gen3_damage(**kw, phase1_num=1, phase1_den=2)))
        self.assertLess(halved, plain)
        crit = int(m.gen3_damage(**kw, critical=True, screen=False))
        self.assertEqual(int(m.gen3_damage(**kw, critical=True, screen=True)), crit)


class BrickBreakTests(unittest.TestCase):
    def test_landed_brick_break_removes_both_on_the_foe_side_only(self):
        s = state(reflect=((5, 4), (5, 4), (5, 4), (5, 0)), light=((3, 2), (3, 2), (3, 2), (3, 0)))
        moves = jnp.asarray([4, 4, 1, 4])
        landed = jnp.asarray([True, False, True, True])
        r = screens.brick_break(s, TABLE, 1, moves, landed, ROWS)
        self.assertEqual(np.asarray(r.state.reflect_turns).tolist(), [[5, 0], [5, 4], [5, 4], [5, 0]])
        self.assertEqual(np.asarray(r.state.light_screen_turns).tolist(), [[3, 0], [3, 2], [3, 2], [3, 0]])
        self.assertEqual(np.asarray(r.reflect).tolist(), [True, False, False, False])
        self.assertEqual(np.asarray(r.light).tolist(), [True, False, False, False])


class ResidualTests(unittest.TestCase):
    def test_count_down_and_end_at_zero(self):
        s = state(reflect=((5, 1), (1, 0), (2, 3), (1, 1)), light=((0, 2), (1, 1), (0, 0), (1, 1)))
        r = screens.residual(s, jnp.asarray([True, True, True, False]))
        self.assertEqual(np.asarray(r.state.reflect_turns).tolist(), [[4, 0], [0, 0], [1, 2], [1, 1]])
        self.assertEqual(np.asarray(r.state.light_screen_turns).tolist(), [[0, 1], [0, 0], [0, 0], [1, 1]])
        self.assertEqual(np.asarray(r.ended).tolist(), [[[False, False], [True, False]], [[True, True], [False, True]],
                                                        [[False, False], [False, False]],
                                                        [[False, False], [False, False]]])

    def test_five_residuals_after_the_set_end_it(self):
        s = screens.use(state(), TABLE, 0, jnp.full(4, 2), jnp.ones(4, bool), ROWS).state
        seen = []
        for _ in range(5):
            r = screens.residual(s, jnp.ones(4, bool));s = r.state
            seen.append((int(s.reflect_turns[0, 0]), bool(r.ended[0, 0, 0])))
        self.assertEqual(seen, [(4, False), (3, False), (2, False), (1, False), (0, True)])


class DeviceCarryTests(unittest.TestCase):
    """The step orders its actors per lane, so `side` is a [B] array; each lane writes only its own actor's side."""
    def test_per_lane_sides_start_and_end_only_their_own_lane(self):
        from typing import NamedTuple
        class T(NamedTuple):
            side_screens: object
        from gpu_engine.engine_device_public_hooks import Context
        rows = jnp.arange(2)
        c = Context(T(jnp.zeros((2, 2, 2), jnp.int32)))
        screens.device_start(c, jnp.asarray([0, 1]), jnp.asarray([True, True]), jnp.asarray([0, 1]), rows)
        self.assertEqual(np.asarray(c.trackers.side_screens).tolist(), [[[5, 0], [0, 0]], [[0, 0], [0, 5]]])
        screens.device_residual(c, jnp.asarray([True, False]))
        self.assertEqual(np.asarray(c.trackers.side_screens).tolist(), [[[4, 0], [0, 0]], [[0, 0], [0, 5]]])
        screens.device_end(c, jnp.asarray([1, 1]), jnp.asarray([False, False]), jnp.asarray([False, True]), rows)
        self.assertEqual(np.asarray(c.trackers.side_screens).tolist(), [[[4, 0], [0, 0]], [[0, 0], [0, 0]]])
        screens.device_end(c, jnp.asarray([0, 0]), jnp.asarray([True, False]), jnp.asarray([False, False]), rows)
        self.assertEqual(np.asarray(c.trackers.side_screens).tolist(), [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])

    def test_a_carry_without_the_timers_is_left_alone(self):
        self.assertIsNone(screens.device_start(None, 0, jnp.asarray([True]), jnp.asarray([0]), jnp.arange(1)))


if __name__ == '__main__':
    unittest.main()
