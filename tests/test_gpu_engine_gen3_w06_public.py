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
