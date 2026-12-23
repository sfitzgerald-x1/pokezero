"""Gen 3 batch W06 part b (M03) public consequences on the device-public leg (engine_device_public_hooks.py).

B2 (src/pokezero/showdown.py) tracks 'uproar', 'bide' and 'confusion' in the public bag (TRACKED_VOLATILES) and carries
'bide' and 'uproar' through Baton Pass (_BATON_PASS_TRANSFERRED_VOLATILES). The lines:
- Uproar: -start|X|Uproar (bag gains uproar), -start|X|Uproar|[upkeep] (kept), -end|X|Uproar (bag drops it); the wake
  of a sleeper is its -curestatus (the public status);
- lockedmove (Thrash / Outrage / Petal Dance): silent start; the fatigue -start|X|confusion|[fatigue] (bag gains
  confusion; CONFUSION_TURNS starts at 0); Own Tempo or an already-confused holder: nothing new;
- Bide: -start|X|Bide (store), -activate|X|Bide (non-final turns), -end|X|Bide at both duration-1 exits (the -fail exit
  and the release, an opposing or a self-target one); an aborted holder prints nothing (the bag keeps bide).
Nothing may publish the stored Bide amount (bide_damage), its source (bide_source), the fatigue draw
(lock_fatigue_draws) or the remaining confusion duration (2 + draw).

Hook-level classes call the hooks directly (lock_starts, lock_residual, bide_turn, baton_copy). Step-level classes run
transition.step_with_public eagerly (jax.disable_jit) on part a's states (tests/test_gpu_engine_gen3_w06.py).
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w06 as w06  # noqa: E402
from test_gpu_engine_gen3_w06 import (  # noqa: E402
    BIDE, HAS_JAX, OWNTEMPO, SPLASH, TACKLE, THRASH, UPROAR, lock, merge)

UPROAR_SLOT, BIDE_SLOT, LOCKEDMOVE_SLOT = 3, 4, 0
NAMES = ('uproar', 'bide', 'confusion')


def hook_state(b):
    """A fixture state (level 80, 200/200 HP, species 1-12), as tests/test_gpu_engine_gen3_w13_public.py's _hook_state."""
    import jax.numpy as j
    from gpu_engine.state import empty_state
    s = empty_state(b);shape = (b, 2, 6)
    return s._replace(species=j.broadcast_to(j.arange(1, 13, dtype=j.int32).reshape(1, 2, 6), shape),
                      level=j.full(shape, 80, j.int32), gender=j.ones(shape, j.int32), hp=j.full(shape, 200, j.int32),
                      max_hp=j.full(shape, 200, j.int32), done=j.zeros(b, bool))


def set_slot(state, name, side, slot, values, mon=0):
    import jax.numpy as j
    leaf = getattr(state, name)
    return state._replace(**{name: leaf.at[:, side, mon, slot].set(j.asarray(values, leaf.dtype))})


def set_mon(state, name, side, values, mon=0):
    import jax.numpy as j
    leaf = getattr(state, name)
    return state._replace(**{name: leaf.at[:, side, mon].set(j.asarray(values, leaf.dtype))})


def assert_same_carry(test, a, b):
    import jax
    leaves_a, tree_a = jax.tree_util.tree_flatten(a)
    leaves_b, tree_b = jax.tree_util.tree_flatten(b)
    test.assertEqual(tree_a, tree_b)
    for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
        with test.subTest(leaf=k):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HookTests(unittest.TestCase):
    """The hooks on authored before / after pairs (side 0's active is physical 0 at public slot 0)."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import engine_device_public_hooks as h
        cls.h = h
        cls.col = {name: h.VOLATILE_NAMES.index(name) for name in NAMES}

    def bag(self, c, side, name, physical=0):
        rows = np.arange(len(np.asarray(c.trackers.error)))
        slot = np.asarray(c.trackers.physical_to_public)[rows, side, physical]
        return np.asarray(c.trackers.public_volatiles)[rows, side, slot, self.col[name]].tolist()

    def turns(self, c, side, physical=0):
        rows = np.arange(len(np.asarray(c.trackers.error)))
        slot = np.asarray(c.trackers.physical_to_public)[rows, side, physical]
        return np.asarray(c.trackers.mon_features['confusion_turns'])[rows, side, slot].tolist()

    def test_names_are_b2_columns(self):
        for name in NAMES:
            self.assertIn(name, self.h.VOLATILE_NAMES)
        self.assertEqual((self.h.LOCK_UPROAR_SLOT, self.h.LOCK_BIDE_SLOT, self.h.LOCK_LOCKEDMOVE_SLOT), (3, 4, 0))

    def test_uproar_and_bide_starts(self):
        """0 Uproar starts, 1 Bide starts, 2 lockedmove starts silently, 3 nothing, 4 an Uproar slot on a DIFFERENT
        active (a switch between before and after: not this active's start), 5 an Uproar already held (no new line)."""
        import jax.numpy as j
        before = hook_state(6)
        before = set_slot(before, 'locked_move', 0, UPROAR_SLOT, [0, 0, 0, 0, 0, UPROAR])
        after = set_slot(before, 'locked_move', 0, UPROAR_SLOT, [UPROAR, 0, 0, 0, UPROAR, UPROAR])
        after = set_slot(after, 'locked_move', 0, BIDE_SLOT, [0, BIDE, 0, 0, 0, 0])
        after = set_slot(after, 'locked_move', 0, LOCKEDMOVE_SLOT, [0, 0, THRASH, 0, 0, 0])
        after = after._replace(active=after.active.at[4, 0].set(1))
        after = after._replace(locked_move=after.locked_move.at[4, 0, 1, UPROAR_SLOT].set(UPROAR))
        yes = j.ones(6, bool)
        c = self.h.initialize(before)
        c = self.h.lock_starts(c, before, after, yes)
        self.assertEqual(self.bag(c, 0, 'uproar'), [True, False, False, False, False, False])
        self.assertEqual(self.bag(c, 0, 'bide'), [False, True, False, False, False, False])
        self.assertEqual(self.bag(c, 0, 'confusion'), [False] * 6)
        self.assertEqual(self.bag(c, 1, 'uproar'), [False] * 6)

    def test_uproar_end_and_upkeep(self):
        """The bag shows uproar. 0 counter 1 at the step's start and gone: -end, dropped. 1 counter 2 and gone (a Struggle
        delete): no -end, the [upkeep] re-adds it, kept. 2 counter 2, still held: kept."""
        import jax.numpy as j
        before = set_slot(hook_state(3), 'locked_move', 0, UPROAR_SLOT, [UPROAR] * 3)
        before = set_slot(before, 'locked_counter', 0, UPROAR_SLOT, [1, 2, 2])
        after = set_slot(before, 'locked_move', 0, UPROAR_SLOT, [0, 0, UPROAR])
        after = set_slot(after, 'locked_counter', 0, UPROAR_SLOT, [0, 0, 1])
        yes = j.ones(3, bool)
        c = self.h.initialize(before)
        c = self.h.volatile(c, before, 0, 'uproar', yes, yes)
        c = self.h.lock_residual(c, before, after, yes)
        self.assertEqual(self.bag(c, 0, 'uproar'), [False, True, True])

    def test_fatigue_confusion(self):
        """lockedmove held with counter 1 at the step's start and gone. 0 trueDuration 1, confused now: -start ...
        [fatigue], bag gains confusion, CONFUSION_TURNS 0. 1 trueDuration 2 (no onEnd confusion): nothing. 2 confusion 0
        after (Own Tempo / a failed Start): nothing. 3 already shown confused (CONFUSION_TURNS 3): nothing new, the clock
        kept. 4 the lock is still held (counter 2 before): nothing."""
        import jax.numpy as j
        before = set_slot(hook_state(5), 'locked_move', 0, LOCKEDMOVE_SLOT, [THRASH] * 5)
        before = set_slot(before, 'locked_counter', 0, LOCKEDMOVE_SLOT, [1, 1, 1, 1, 2])
        before = set_slot(before, 'locked_aux', 0, LOCKEDMOVE_SLOT, [1, 2, 1, 1, 1])
        after = set_slot(before, 'locked_move', 0, LOCKEDMOVE_SLOT, [0, 0, 0, 0, THRASH])
        after = set_mon(after, 'confusion_counter', 0, [5, 0, 0, 4, 3])
        yes = j.ones(5, bool)
        c = self.h.initialize(before)
        shown = j.asarray([False, False, False, True, False])
        c = self.h.volatile(c, before, 0, 'confusion', shown, shown)
        c = self.h.feature(c, 0, j.zeros(5, j.int32), 'confusion_turns', j.full(5, 3, j.int32), shown)
        c = self.h.lock_residual(c, before, after, yes)
        self.assertEqual(self.bag(c, 0, 'confusion'), [True, False, False, True, False])
        self.assertEqual(self.turns(c, 0)[0], 0)
        self.assertEqual(self.turns(c, 0)[3], 3)

    def test_bide_exits(self):
        """The bag shows bide. 0 the -fail exit, 1 an opposing release, 2 a self-target release: -end, dropped. 3 an
        aborted holder (onMoveAborted, silent): kept. 4 a non-final turn: kept."""
        import jax.numpy as j
        s = hook_state(5);yes = j.ones(5, bool)
        c = self.h.initialize(s)
        c = self.h.volatile(c, s, 0, 'bide', yes, yes)
        turn = SimpleNamespace(fail=j.asarray([True, False, False, False, False]),
                               release=j.asarray([False, True, True, False, False]))
        c = self.h.bide_turn(c, s, 0, turn, yes)
        self.assertEqual(self.bag(c, 0, 'bide'), [False, False, False, True, True])

    def test_baton_copy_carries_bide_and_uproar(self):
        """B2 transfers bide and uproar through Baton Pass: lane 0 a pass carries both; lane 1 an ordinary switch carries
        nothing."""
        import jax.numpy as j
        s = hook_state(2);yes = j.ones(2, bool);baton = j.asarray([True, False])
        c = self.h.initialize(s)
        for name in ('bide', 'uproar'):
            c = self.h.volatile(c, s, 0, name, yes, yes)
        passed = s._replace(active=s.active.at[:, 0].set(1))
        c = self.h.install(c, passed, 0, yes)
        c = self.h.baton_copy(c, passed, 0, j.zeros(2, j.int32), baton)
        c = self.h.withdraw(c, passed, 0, j.zeros(2, j.int32), yes)
        self.assertEqual(self.bag(c, 0, 'bide', physical=1), [True, False])
        self.assertEqual(self.bag(c, 0, 'uproar', physical=1), [True, False])

    def test_no_hidden_lock_value_leaks(self):
        """Twins differing only in bide_damage, bide_source, the saved fatigue draw and the confusion duration (2 + v)
        give bitwise the same carry through every lock hook."""
        import jax.numpy as j
        def world(damage, source, draw, confusion):
            before = set_slot(hook_state(3), 'locked_move', 0, LOCKEDMOVE_SLOT, [THRASH] * 3)
            before = set_slot(before, 'locked_counter', 0, LOCKEDMOVE_SLOT, [1] * 3)
            before = set_slot(before, 'locked_aux', 0, LOCKEDMOVE_SLOT, [1] * 3)
            before = set_slot(before, 'locked_move', 1, BIDE_SLOT, [BIDE] * 3)
            before = set_slot(before, 'locked_counter', 1, BIDE_SLOT, [2] * 3)
            before = set_mon(before, 'bide_damage', 1, [damage] * 3)
            before = set_mon(before, 'bide_source', 1, [source] * 3)
            before = before._replace(lock_fatigue_draws=j.full((3, 2), draw, j.int32))
            after = set_slot(before, 'locked_move', 0, LOCKEDMOVE_SLOT, [0] * 3)
            after = set_mon(after, 'confusion_counter', 0, [confusion] * 3)
            after = set_mon(after, 'bide_damage', 1, [damage + 40] * 3)
            yes = j.ones(3, bool)
            c = self.h.initialize(before)
            c = self.h.lock_starts(c, before, after, yes)
            c = self.h.lock_residual(c, before, after, yes)
            c = self.h.bide_turn(c, after, 1, SimpleNamespace(fail=j.zeros(3, bool), release=j.zeros(3, bool)), yes)
            return c.trackers
        assert_same_carry(self, world(0, 0, 0, 2), world(150, 6, 3, 5))


class DeviceHarness(w06.StepHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine.public_active import NAMES as VOLATILES
        cls.col = {name: VOLATILES.index(name) for name in NAMES}

    def device(self, lanes, steps=((0, 0),), chance=None, foe_move=SPLASH):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        chance = self.chance(n) if chance is None else chance
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes, foe_move=foe_move), self.table)
            state, trackers, out = init.state, init.trackers, None
            for actions in steps:
                acts = np.broadcast_to(np.asarray(actions, np.int32), (n, 2))
                out = self.t.step_with_public(state, j.asarray(acts), self.table, trackers, chance_inputs=chance)
                self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
                state, trackers = out.step.state, out.trackers
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        return init, out, views

    def bag(self, out, views, side, name):
        """The carry at side's active public slot; the foe observer's and the owner's views must agree with it."""
        col = self.col[name]
        t = out.trackers
        rows = np.arange(len(np.asarray(t.error)))
        physical = np.asarray(out.step.state.active)[:, side]
        slot = np.asarray(t.active_slot)[:, side]
        np.testing.assert_array_equal(np.asarray(t.physical_to_public)[rows, side, physical], slot)
        carry = np.asarray(t.public_volatiles)[rows, side, slot, col]
        foe = views[1 - side]
        np.testing.assert_array_equal(np.asarray(foe.volatiles)[rows, np.asarray(foe.active).argmax(axis=1), col], carry)
        own = views[side]
        own_index = (np.asarray(own.own_order) == physical[:, None]).argmax(axis=1)
        np.testing.assert_array_equal(np.asarray(own.own_volatiles)[rows, own_index, col], carry)
        return carry.tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UproarPublicTests(DeviceHarness, unittest.TestCase):
    def test_start_upkeep_and_end(self):
        """Step 1: lane 0 Uproar (draws[s][7] = 0: duration 2, ticked to 1 at the residual): the bag gains uproar. Lane 1
        Splash: nothing. Step 2 (lane 0 locked into Uproar): the residual ends it, -end, the bag drops it."""
        _, one, views1 = self.device([(UPROAR, {}), (SPLASH, {})])
        self.assertEqual(self.bag(one, views1, 0, 'uproar'), [True, False])
        _, two, views2 = self.device([(UPROAR, {}), (SPLASH, {})], steps=((0, 0), (0, 0)))
        self.assertEqual(w06.StepHarness.slot(self, two.step.state, 'locked_move', 0, UPROAR_SLOT).tolist(), [0, 0])
        self.assertEqual(self.bag(two, views2, 0, 'uproar'), [False, False])

    def test_wake_is_the_public_status(self):
        """Uproar wakes a sleeping foe (the -curestatus): public status 0. A Ghost foe is not hit: it stays asleep."""
        asleep = {'status': [((1, 0), self.m.SLP)], 'status_counter': [((1, 0), 3)]}
        lanes = [(UPROAR, asleep), (UPROAR, merge(asleep, {'types': [((1, 0, 0), w06.GHOST)]}))]
        _, out, _ = self.device(lanes, chance=self.chance(2, duration=1))
        self.assertEqual(np.asarray(out.step.state.status)[:, 1, 0].tolist(), [0, self.m.SLP])
        self.assertEqual(np.asarray(out.trackers.status)[:, 1, 0].tolist(), [0, self.m.SLP])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FatiguePublicTests(DeviceHarness, unittest.TestCase):
    def test_fatigue_confusion_and_own_tempo(self):
        """A held lockedmove (counter 1, trueDuration 1) ends at the residual: lane 0 the bag gains confusion; lane 1 Own
        Tempo blocks the Start: nothing. The draw (3) is not published: lane 2, the same as lane 0 with draw 0, shows the
        same bag."""
        held = lock(0, LOCKEDMOVE_SLOT, THRASH, 1, aux=1)
        lanes = [(TACKLE, held), (TACKLE, merge(held, {'ability': [((0, 0), OWNTEMPO)]})), (TACKLE, held)]
        import jax.numpy as j
        chance = self.chance(3)._replace(lock_fatigue=j.asarray([[3, 0], [3, 0], [0, 0]], j.int32))
        _, out, views = self.device(lanes, chance=chance)
        self.assertEqual(self.at(out.step.state, 'confusion_counter', 0).tolist(), [5, 0, 2])
        self.assertEqual(self.bag(out, views, 0, 'confusion'), [True, False, True])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BidePublicTests(DeviceHarness, unittest.TestCase):
    def test_store_starts_bide(self):
        """Bide's first turn against the foe's Tackle: -start|X|Bide, the bag gains bide; the stored amount is not in the
        carry (NonLeakTests)."""
        _, out, views = self.device([(BIDE, {}), (SPLASH, {})], foe_move=TACKLE)
        self.assertEqual(self.bag(out, views, 0, 'bide'), [True, False])

    def run_steps(self, lanes, steps, foe_move=SPLASH, between=None):
        """[(out, views)] per step, every step action (0, 0) (slot 0 holds Bide: the only offered slot while it is held).
        `between(k, state)` may edit the hidden state before step k (the trackers are left as they are)."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes);chance = self.chance(n);outs = []
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes, foe_move=foe_move), self.table)
            state, trackers = init.state, init.trackers
            for k in range(steps):
                if between is not None:state = between(k, state)
                out = self.t.step_with_public(state, j.zeros((n, 2), j.int32), self.table, trackers, chance_inputs=chance)
                self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
                state, trackers = out.step.state, out.trackers
                outs.append((out, tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))))
        return outs

    def test_unleash_and_fail_exits_drop_bide(self):
        """Lane 0: Bide against the foe's Tackle (stores, -activate, then the release at duration 1: the foe loses HP).
        Lane 1: the foe uses Splash (totalDamage 0: the -fail exit at duration 1). Both exits print -end|X|Bide through
        transition.py's bide_turn call, so the bag drops bide on the third step only."""
        lanes = [(BIDE, {}), (BIDE, {'moves': [((1, 0, 0), SPLASH)]})]
        (one, v1), (two, v2), (three, v3) = self.run_steps(lanes, 3, foe_move=TACKLE)
        self.assertEqual(self.bag(one, v1, 0, 'bide'), [True, True])
        self.assertEqual(self.bag(two, v2, 0, 'bide'), [True, True])
        self.assertEqual(w06.StepHarness.slot(self, two.step.state, 'locked_counter', 0, BIDE_SLOT).tolist(), [1, 1])
        self.assertEqual(w06.StepHarness.slot(self, three.step.state, 'locked_move', 0, BIDE_SLOT).tolist(), [0, 0])
        foe_hp = self.at(three.step.state, 'hp', 1).tolist()
        self.assertLess(foe_hp[0], self.at(two.step.state, 'hp', 1).tolist()[0])
        self.assertEqual(foe_hp[1], 320)
        self.assertEqual(self.bag(three, v3, 0, 'bide'), [False, False])

    def test_self_target_release_drops_bide(self):
        """Bide against Splash; before the final step the hidden payload is set to totalDamage 50 from source 6 (self, the
        kick-crash source, M03-amend2): the release hits the holder for 100 (X25) and -end drops bide from the bag."""
        import jax.numpy as j
        def between(k, state):
            if k != 2:return state
            return state._replace(bide_damage=state.bide_damage.at[:, 0, 0].set(50),
                                  bide_source=state.bide_source.at[:, 0, 0].set(j.int32(self.locks.BIDE_SOURCE_SELF)))
        (one, v1), (two, v2), (three, v3) = self.run_steps([(BIDE, {})], 3, between=between)
        self.assertEqual(self.bag(two, v2, 0, 'bide'), [True])
        self.assertEqual(self.at(three.step.state, 'hp', 0).tolist(), [220])
        self.assertEqual(w06.StepHarness.slot(self, three.step.state, 'locked_move', 0, BIDE_SLOT).tolist(), [0])
        self.assertEqual(self.bag(three, v3, 0, 'bide'), [False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class NonLeakTests(DeviceHarness, unittest.TestCase):
    def test_twins_differ_only_in_hidden_lock_values(self):
        """Lane 0: side 0 holds Bide (counter 3: a non-final turn) with a stored amount and source; lane 1: a held
        lockedmove that ends with fatigue confusion. The twin differs in bide_damage (50 vs 120), bide_source (0 vs 3) and
        the fatigue draw (0 vs 3, so the confusion lasts 2 vs 5): the carry is bitwise the same."""
        import jax.numpy as j
        def lanes(damage, source):
            bide = merge(lock(0, BIDE_SLOT, BIDE, 3), {'bide_damage': [((0, 0), damage)], 'bide_source': [((0, 0), source)]})
            return [(BIDE, bide), (TACKLE, lock(0, LOCKEDMOVE_SLOT, THRASH, 1, aux=1))]
        a_chance = self.chance(2)._replace(lock_fatigue=j.zeros((2, 2), j.int32))
        b_chance = self.chance(2)._replace(lock_fatigue=j.full((2, 2), 3, j.int32))
        init_a, out_a, _ = self.device(lanes(50, 0), chance=a_chance)
        init_b, out_b, _ = self.device(lanes(120, 3), chance=b_chance)
        self.assertNotEqual(np.asarray(out_a.step.state.confusion_counter)[1, 0, 0],
                            np.asarray(out_b.step.state.confusion_counter)[1, 0, 0])
        assert_same_carry(self, init_a.trackers, init_b.trackers)
        assert_same_carry(self, out_a.trackers, out_b.trackers)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LockedRequestTests(unittest.TestCase):
    """The device encoder's request for a forced move: one row in action 0 naming the oldest answerer's move
    (state.get_locked_move), against the original writer on the request Showdown sends ([{move, id}], trapped).

    The encoder fixture's dex has no M03 move, so Body Slam (2) or Surf (1) stands in for the locked id: the encoder reads
    a lock by its slot leaves, never by its name. Owner 0's active is physical 1 with moves [Surf 1, Body Slam 2]."""

    @classmethod
    def setUpClass(cls):
        from typing import NamedTuple
        import test_gpu_engine_device_observation as fixture
        from gpu_engine import engine_device_observation as e
        from gpu_engine.state import LOCK_MON_LEAVES, LOCK_SLOT_LEAVES
        fixture.DeviceObservationTests.setUpClass()
        cls.fixture, cls.e = fixture.DeviceObservationTests(), e
        cls.Locked = NamedTuple('Locked', [(n, object) for n in fixture.State._fields + ('recharge_counter',)
                                           + LOCK_SLOT_LEAVES + LOCK_MON_LEAVES])
        cls.slot_leaves, cls.mon_leaves = LOCK_SLOT_LEAVES, LOCK_MON_LEAVES

    def state(self, *, side=0, mon=1, moves=None, pp=None, m03=None, charge=None, recharge=None):
        """m03 = (LOCK_SLOT, move, stamp); charge = (move, stamp); recharge = its stamp, on side's mon."""
        import jax.numpy as j
        s = self.fixture.facts(b=1)[0]
        zero = lambda: j.zeros((1, 2, 6), j.int32)
        leaves = {n: j.zeros((1, 2, 6, 5), j.int32) for n in self.slot_leaves}
        leaves.update({n: zero() for n in self.mon_leaves}, bide_source=j.full((1, 2, 6), -1, j.int32),
                      recharge_counter=zero())
        at = (0, side, mon)
        if moves is not None:s = s._replace(moves=s.moves.at[at].set(j.asarray(moves, j.int32)))
        if pp is not None:s = s._replace(pp=s.pp.at[at].set(j.asarray(pp, j.int32)))
        if m03 is not None:
            slot, move, stamp = m03
            for name, value in (('locked_move', move), ('locked_counter', 2), ('locked_aux', 2), ('locked_stamp', stamp)):
                leaves[name] = leaves[name].at[at + (slot,)].set(value)
        if charge is not None:
            s = s._replace(charge_move=s.charge_move.at[at].set(charge[0]))
            leaves['charge_stamp'] = leaves['charge_stamp'].at[at].set(charge[1])
        if recharge is not None:
            leaves['recharge_counter'] = leaves['recharge_counter'].at[at].set(1)
            leaves['recharge_stamp'] = leaves['recharge_stamp'].at[at].set(recharge)
        return self.Locked(**s._asdict(), **leaves)

    def encode(self, state, legal=None):
        import jax.numpy as j
        _, public, owners, plain = self.fixture.facts(b=1)
        legal = plain if legal is None else j.asarray([legal], bool)
        return self.e.encode(state, public, self.fixture.tables, observer_sides=owners, legal_action_mask=legal)

    def check(self, state, name, label, slot):
        """Every action cell equals the original writer's on the forced request, and action 0 dispatches to `slot`."""
        import jax.numpy as j
        from pokezero import showdown as s
        from gpu_engine.state import usable_moves
        self.assertEqual(np.asarray(usable_moves(state))[0, 0].tolist(), [k == slot for k in range(4)])
        out = self.encode(state, [k == slot for k in range(9)])
        raw = {'side': {'id': 'p1', 'pokemon': [dict(ident='p1: ' + n, details=n + ', L80, M', condition='120/240',
            active=i == 0, ability='Immunity', item='Leftovers',
            stats={'atk': 151, 'def': 160, 'spa': 170, 'spd': 180, 'spe': 190}) for i, n in enumerate(('Snorlax', 'Gardevoir'))]},
            'active': [{'moves': [{'move': label, 'id': name}], 'trapped': True}]}
        team = s._self_team_from_request(raw, 'p1')
        source = SimpleNamespace(request=raw, self_team=team, self_active=team[0], legal_action_mask=s._legal_action_mask(raw))
        self.assertEqual(list(source.legal_action_mask), [True] + [False] * 8)
        nums = [[0.] * s.V4_PRIVATE_WRITER_NUMERIC_FEATURE_COUNT for _ in range(23)]
        cats = [[''] * 60 for _ in range(23)]
        catalog = self.fixture.catalog
        s._encode_action_tokens(cats, nums, source, dex=catalog.dex)
        np.testing.assert_allclose(out.numeric_features[0, 13:22], np.asarray(s._project_v4_numeric_rows(nums)[13:22]),
                                   rtol=0, atol=1e-6)
        np.testing.assert_array_equal(out.categorical_ids[0, 13:22],
                                      [[catalog.vocabulary.encode(x) for x in row[:41]] for row in cats[13:22]])
        self.assertEqual(int(out.categorical_ids[0, 13, 0]), catalog.vocabulary.encode('move:' + name))
        self.assertEqual(np.asarray(out.numeric_features)[0, 13:17, self.e._index('PRESENT')].tolist(), [1, 0, 0, 0])
        self.assertEqual(self.e.map_actions(out, state, j.zeros(1, j.int32), j.zeros(1, j.int32)).tolist(), [slot])

    def test_every_m03_lock_in_a_nonzero_physical_slot(self):
        for slot in range(5):       # lockedmove, rollout, iceball, uproar, bide
            with self.subTest(lock_slot=slot):
                self.check(self.state(m03=(slot, 2, 1)), 'bodyslam', 'Body Slam', 1)

    def test_a_locked_move_without_pp_is_not_struggle(self):
        self.check(self.state(m03=(LOCKEDMOVE_SLOT, 2, 1), pp=[12, 0, 0, 0]), 'bodyslam', 'Body Slam', 1)
        self.check(self.state(m03=(LOCKEDMOVE_SLOT, 2, 1), pp=[0, 0, 0, 0]), 'bodyslam', 'Body Slam', 1)

    def test_an_absent_locked_move_is_named_and_never_the_slot_0_move(self):
        """A Baton recipient holds the passer's lock: the row names it, and slot 0 (Surf) is only its transport index."""
        self.check(self.state(m03=(LOCKEDMOVE_SLOT, 2, 1), moves=[1, 0, 0, 0], pp=[12, 0, 0, 0]), 'bodyslam', 'Body Slam', 0)
        self.check(self.state(m03=(LOCKEDMOVE_SLOT, 2, 1), moves=[1, 0, 0, 0], pp=[0, 0, 0, 0]), 'bodyslam', 'Body Slam', 0)

    def test_a_concurrent_external_lock_yields_to_the_oldest_stamp_in_both_directions(self):
        lock_at = lambda stamp: (LOCKEDMOVE_SLOT, 2, stamp)
        self.check(self.state(m03=lock_at(2), charge=(1, 1)), 'surf', 'Surf', 0)
        self.check(self.state(m03=lock_at(1), charge=(1, 2)), 'bodyslam', 'Body Slam', 1)
        self.check(self.state(m03=lock_at(2), recharge=1), 'recharge', 'Recharge', 0)
        self.check(self.state(m03=lock_at(1), recharge=2), 'bodyslam', 'Body Slam', 1)

    def test_unlocked_output_is_bit_identical_and_only_the_owners_active_lock_is_read(self):
        """Neutral lock leaves change no cell; neither does the owner's benched mon's lock nor the opponent's."""
        plain = self.encode(self.fixture.facts(b=1)[0])
        for state in (self.state(), self.state(mon=0, m03=(LOCKEDMOVE_SLOT, 2, 1), recharge=2),
                      self.state(side=1, m03=(LOCKEDMOVE_SLOT, 2, 1), recharge=2)):
            assert_same_carry(self, plain, self.encode(state))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LockedRolloutLabelTests(unittest.TestCase):
    """The device rollout's opponent-action label names the same oldest answerer (the collector fixture of
    tests/test_gpu_engine_v5_device_rollout.py; here, in the nightly tier, because each case compiles a collector)."""

    def test_semantic_label_uses_the_oldest_locked_answerer(self):
        """Lane 0's side 1 holds the locks; every slot is Tackle (1) at zero PP. Move classes: Tackle 0, Struggle 1, Solar
        Beam 2 (engine id 3). Lane 1 holds nothing: Struggle."""
        import test_gpu_engine_v5_device_rollout as rollout
        at = (0, 1, 0)

        def held(move, stamp, *, charge=0, charge_stamp=0, recharge_stamp=0):
            def edit(s):
                values = dict(locked_move=(at + (0,), move), locked_counter=(at + (0,), 2), locked_stamp=(at + (0,), stamp),
                              charge_move=(at, charge), charge_stamp=(at, charge_stamp), recharge_stamp=(at, recharge_stamp),
                              recharge_counter=(at, int(recharge_stamp > 0)))
                return s._replace(**{n: getattr(s, n).at[index].set(v) for n, (index, v) in values.items()})
            return edit
        cases = (('absent slot', held(3, 1), 2), ('zero PP', held(1, 1), 0),
                 ('M03 before charge', held(1, 1, charge=3, charge_stamp=2), 0),
                 ('charge before M03', held(1, 2, charge=3, charge_stamp=1), 2),
                 ('M03 before recharge', held(3, 1, recharge_stamp=2), 2),
                 ('recharge before M03', held(3, 2, recharge_stamp=1), None))    # Recharge has no move class: masked
        for name, edit, target in cases:
            with self.subTest(name):
                out, _ = rollout.DeviceRolloutTests('run_fake').run_fake(charged_child=True, edit=edit)
                mask, targets = np.asarray(out.frames.semantic_mask), np.asarray(out.frames.semantic_targets)
                self.assertEqual(bool(mask[0, 0, 0]), target is not None)
                self.assertEqual(int(targets[0, 0, 0]), -1 if target is None else target)
                self.assertEqual((bool(mask[0, 1, 0]), int(targets[0, 1, 0])), (True, 1))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LockedContinuationHookTests(unittest.TestCase):
    """hooks.move(locked_continuation=...) against the retained B2 fold (public_moves, public_tendency) and the host parser
    (showdown._ReplayParser) on |move|...|[from] lockedmove."""

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_device_observation as fixture
        from gpu_engine import engine_device_public_hooks as h
        fixture.DeviceObservationTests.setUpClass()
        cls.catalog, cls.tables, cls.h = fixture.DeviceObservationTests.catalog, fixture.DeviceObservationTests.tables, h

    def snorlax(self, b):
        import jax.numpy as j
        from gpu_engine.state import empty_state
        shape = (b, 2, 6)
        return empty_state(b)._replace(done=j.zeros(b, bool), species=j.full(shape, 2, j.int32), hp=j.full(shape, 100, j.int32),
                                       max_hp=j.full(shape, 100, j.int32), level=j.full(shape, 80, j.int32))

    def device(self, tagged):
        """Side 1: lane 0 uses Surf then Surf (a lock on its own move), lane 1 Body Slam then Surf (a lock whose move it
        never showed), lane 2 only Surf (a Baton recipient's first move). A public Choice item arrives before the last."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        yes = j.ones(3, bool)

        def run(s):
            c = self.h.initialize(s, self.tables.belief)
            c = self.h.move(c, s, 1, j.asarray([1, 2, 1], j.int32), j.asarray([True, True, False]), pp_use=True)
            c = self.h.feature(c, 1, s.active[:, 1], 'choice_public', j.ones(3, j.int32), yes)
            before = c.trackers
            c = self.h.move(c, s, 1, j.ones(3, j.int32), yes, pp_use=not tagged,
                            **({'locked_continuation': yes} if tagged else {}))
            return before, c.trackers, tr.readout(c.trackers, j.zeros(3, j.int32))
        return jax.jit(run)(self.snorlax(3))

    def retained(self, tagged):
        import jax.numpy as j
        from gpu_engine import public_belief, public_mon_state, public_moves
        catalog = self.catalog;b = 3
        source, public = catalog.source.species_id('snorlax'), catalog.species.species_id('snorlax')
        belief = public_belief.initialize(j.zeros((b, 2, 6), j.int32).at[:, 0, 0].set(source), catalog.source.device)
        mons = public_mon_state.initialize(b, species_binding=catalog.species.device.binding)
        mons = mons._replace(encounter=mons.encounter.at[:, 1, 0].set(1), active=mons.active.at[:, 1].set(0),
                             species=mons.species.at[:, 1, 0].set(public), source_species=mons.source_species.at[:, 1, 0].set(source))
        args = dict(side=j.ones(b, j.int32), slot=j.zeros(b, j.int32), encounter=j.ones(b, j.int32))
        surf, slam = catalog.moves.move_id('surf'), catalog.moves.move_id('bodyslam')
        first = public_moves.record_move(public_moves.initialize(b, catalog.moves.device), belief, mons, catalog.moves.device,
            catalog.source.device, move_id=j.asarray([surf, slam, surf], j.int32), valid=j.asarray([True, True, False]), **args)
        caller = public_moves.LOCKED_MOVE if tagged else public_moves.NONE
        second = public_moves.record_move(first.state, first.beliefs, mons, catalog.moves.device, catalog.source.device,
            move_id=j.full(b, surf, j.int32), caller=j.full(b, caller, j.int32), has_from=j.full(b, tagged), **args)
        self.assertTrue(bool(second.admitted.all()))
        return first, second

    def test_reveal_pp_last_move_narrowing_and_choice_match_the_retained_fold(self):
        for tagged in (True, False):
            with self.subTest(tagged=tagged):
                before, after, view = self.device(tagged)
                first, second = self.retained(tagged)
                np.testing.assert_array_equal(self.tables.belief.engine_move[view.revealed_moves[:, 0]],
                                              second.state.move_ids[:, 1, 0, :4])
                np.testing.assert_array_equal(view.move_pp_used[:, 0], second.state.uses[:, 1, 0, :4])
                self.assertEqual(view.last_moves[:, 0].tolist(), [1, 2, -1] if tagged else [1, 1, 1])
                self.assertEqual(np.asarray(after.mon_features['choice_locked'])[:, 1, 0].tolist(), [int(not tagged)] * 3)
                if tagged:
                    # Neither fold learns anything: the transferred move is not in the holder's set.
                    self.assertEqual(view.revealed_moves[:, 0].tolist(), [[1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]])
                    np.testing.assert_array_equal(after.belief_mask, before.belief_mask)
                    np.testing.assert_array_equal(second.state.last_id, first.state.last_id)
                    assert_same_carry(self, second.beliefs, first.beliefs)
                else:
                    # Control: the same line without the tag narrows (this catalog has a Snorlax set without Surf).
                    self.assertFalse(np.array_equal(np.asarray(after.belief_mask)[2], np.asarray(before.belief_mask)[2]))

    def test_the_static_default_equals_an_all_false_mask(self):
        import jax.numpy as j
        s = self.snorlax(2);yes = j.ones(2, bool);move = j.asarray([1, 2], j.int32)
        run = lambda **kw: self.h.move(self.h.initialize(s, self.tables.belief), s, 1, move, yes, pp_use=True, **kw).trackers
        assert_same_carry(self, run(), run(locked_continuation=j.zeros(2, bool)))

    def test_the_move_line_still_ends_a_stall_chain(self):
        import jax.numpy as j
        s = self.snorlax(1);yes = j.ones(1, bool);c = self.h.initialize(s, self.tables.belief)
        c = self.h.feature(c, 1, s.active[:, 1], 'stall_counter', j.ones(1, j.int32), yes)
        c = self.h.move(c, s, 1, j.ones(1, j.int32), yes, locked_continuation=yes)
        self.assertEqual(int(c.trackers.mon_features['stall_counter'][0, 1, 0]), 0)

    def test_the_decision_opportunity_matches_public_tendency(self):
        import jax.numpy as j
        from gpu_engine import public_tendency as ref
        catalog = ref.compile_tendency(self.catalog.species, self.catalog.moves, self.catalog.vocabulary)
        for tag, count in (('|[from] lockedmove', 0), ('', 1)):
            with self.subTest(tag=tag):
                r = ref.initialize(1, catalog.device, species_binding=catalog.device.species_binding, complete_prefix=True)
                for line in ('|switch|p1a: Absol|Absol, L80|100/100', '|switch|p2a: Snorlax|Snorlax, L80|100/100', '|turn|1',
                             '|move|p2a: Snorlax|Surf|p1a: Absol' + tag):
                    r, valid = ref.apply(r, catalog.device, ref.decode_line(line, catalog=catalog),
                                         producer_binding=catalog.device.binding)
                    self.assertTrue(bool(valid.all()), line)
                s = self.snorlax(1);yes = j.ones(1, bool)
                c = self.h.move(self.h.initialize(s, self.tables.belief), s, 1, j.ones(1, j.int32), yes,
                                locked_continuation=yes if tag else False)
                self.assertEqual(int(r.opportunities[0, 1]), count)
                self.assertEqual(int(c.trackers.tendency.opportunities[0, 1]), count)

    def test_the_host_parser_keeps_last_move_and_choice_on_the_tagged_line(self):
        from pokezero.showdown import _ReplayParser
        p = _ReplayParser()
        p.feed(['|gen|3', '|gametype|singles', '|switch|p1a: Snorlax|Snorlax, L80|100/100',
                '|switch|p2a: Snorlax|Snorlax, L80|100/100', '|turn|1'])
        p.choice_item_public['p2'] = True
        p.feed(['|move|p2a: Snorlax|Surf|p1a: Snorlax|[from] lockedmove'])
        self.assertEqual((p.last_used_move['p2'], p.choice_locked['p2']), ('switch', False))
        p.feed(['|move|p2a: Snorlax|Surf|p1a: Snorlax'])
        self.assertEqual((p.last_used_move['p2'], p.choice_locked['p2']), ('surf', True))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LockedContinuationStepTests(DeviceHarness, unittest.TestCase):
    def test_a_continuation_publishes_nothing_through_the_real_step(self):
        """0 a held Thrash in the holder's slot 0; 1 a transferred Thrash its holder (all Splash) does not know; 2 the
        first Thrash (control). All three hit; only lane 2's line is a selection."""
        held = lock(0, LOCKEDMOVE_SLOT, THRASH, 2, aux=3)
        init, out, _ = self.device([(THRASH, held), (SPLASH, held), (THRASH, {})])
        self.assertTrue((self.at(out.step.state, 'hp', 1) < 320).all())
        self.assertEqual(np.asarray(out.trackers.observed_moves)[:, 0, 0].tolist(),
                         [[0, 0, 0, 0], [0, 0, 0, 0], [THRASH, 0, 0, 0]])
        self.assertEqual(np.asarray(out.trackers.pp_used)[:, 0, 0].tolist(), [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
        last, start = (np.asarray(t.last_moves)[:, 0, 0] for t in (out.trackers, init.trackers))
        self.assertEqual(last.tolist(), [int(start[0]), int(start[1]), THRASH])
        self.assertNotIn(THRASH, start.tolist())


class HypotheticalWorldRefusalTests(unittest.TestCase):
    """Non-initial hypothetical worlds carrying any W06 move refuse by name rather than defaulting lock/Defense-Curl leaves to 0."""

    def test_locked_moves_set_and_source_refusals(self):
        from gpu_engine import v5_hypothetical_state as hyp
        self.assertEqual(hyp.LOCKED_MOVES, frozenset(w06.BATCH))
        dpws = (Path(__file__).resolve().parents[1] / 'gpu_engine' / 'device_public_world_state.py').read_text(encoding='utf-8')
        self.assertIn('public locked-move state not materialized', dpws)
        for name in w06.BATCH:
            self.assertIn(f"'{name}'", dpws)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_map_spec_refuses_noninitial_and_admits_initial_roots(self):
        from gpu_engine.v5_hypothetical_state import map_spec
        from pokezero.engine_world import BattleSpec, MoveSpec, PokemonSpec, SideSpec

        meta = w06.transition_metadata()

        def mon(moves, *, species='a'):
            return PokemonSpec(id=species, level=100, types=('normal',), hp=320, maxhp=320, attack=200, defense=200,
                               special_attack=200, special_defense=200, speed=200,
                               moves=tuple(MoveSpec(id=m, pp=10, disabled=False) for m in moves), status='none',
                               ability='none', item='none', gender='M', base_types=('normal',))

        for name in w06.BATCH:
            with self.subTest(move=name):
                spec = BattleSpec(side_one=SideSpec(active_index=0, pokemon=(mon(('tackle',)), mon((name,), species='b'))),
                                  side_two=SideSpec(active_index=0, pokemon=(mon(('splash',)),)))
                hap = ((255, 255), (255,))
                initial = map_spec(spec, metadata=meta, seed=1, turn=1, active_turns=(0, 0), happiness=hap)
                self.assertNotIn('locked-move-state-unavailable', initial.refusals)
                noninitial = map_spec(spec, metadata=meta, seed=1, turn=2, active_turns=(1, 1), happiness=hap)
                self.assertIn('locked-move-state-unavailable', noninitial.refusals)
                self.assertIsNone(noninitial.state)


if __name__ == '__main__':
    unittest.main()
