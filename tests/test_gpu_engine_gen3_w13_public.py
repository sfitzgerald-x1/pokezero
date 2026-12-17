"""Gen 3 batch W13 public-consequence audit: Ingrain, Nightmare, Ghost Curse and Memento on the TRAINING path's
device-public leg (transition.step_with_public and gpu_engine/engine_device_public_hooks.py), not the lifecycle / FULL
writer (which marks every W13 consequence UNKNOWN: status_callbacks.unknown at each W13 site in transition.py).

Every device run is EAGER (jax.disable_jit), as tests/test_gpu_engine_gen3_w04_public.py runs it. States and the kernel
table are tests/test_gpu_engine_gen3_w13.py's (320-HP level-100 lanes, side 0 faster at Speed 301 uses its slot-0 move,
side 1 Splash unless stated). Both observers read the carry through engine_device_trackers.readout: observer s sees its
own active in own_volatiles and the foe's in volatiles (public_active.NAMES columns 'ingrain', 'nightmare', 'curse',
src/pokezero/showdown.py:5135-5137).

What is checked (W13 TASK, public tests):
- Ingrain: -start (the bag gains 'ingrain' for both observers) and the -heal's public HP;
- Nightmare: -start into a sleeper, the residual -damage's public HP, the silent -end at the natural wake (the bag
  drops it, src/pokezero/showdown.py:5337-5356 does not filter [silent]);
- Ghost Curse: -start ... [of] on the target, the user's cost and the target's residual in public HP; Substitute and
  duplicate failures publish no change;
- Memento: the drop in the carried stages and the user's faint; Protect and Substitute controls;
- Baton Pass: the recipient's public bag carries 'ingrain' (B2's _BATON_PASS_TRANSFERRED_VOLATILES, showdown.py:5170-5172);
- controls: a miss is unreachable (all four are accuracy true, so an evasion +6 target still receives the effect); a
  hidden-state twin publishes bitwise the same carry; both seat orders (the member used by side 0, and by a faster
  side 1).

W13 amend (the reviewer's dispatch), below the original classes:
- item 1, CurseCostTakenTests: the Ghost Curse user's own -damage|USER|hp (no [from]) is damage TAKEN by the user and
  never DEALT, as src/pokezero/showdown.py:3911-3941 counts it (every -damage adds to the victim's TAKEN, a KO's 0 fnt
  included; an untagged line credits DEALT only to a move-window actor other than the victim). The owner reads the exact
  fraction, the foe the shown-percent one (engine_device_damage_history.py:3-5). Sub / already-cursed failures pay
  nothing (data/moves.ts:3291-3293: onTryHit false before onHit; data/mods/gen4/moves.ts:277-280: a Substitute deletes
  volatileStatus and onHit), so no line and nothing taken. A hidden-state twin.
- item 2, BatonCopyHookTests / BatonCarryPublicTests: one mechanism, engine_device_public_hooks.baton_copy's name set,
  carries the PUBLIC ingrain / curse entries; nightmare never (noCopy, data/moves.ts:12718); a hidden-only bit publishes
  nothing.
- item 3, DevicePressureTargetTests (the device reader, hook level, with gpu_engine/pressure.cost as the engine's truth)
  and BeliefPressureTargetTests (pokezero.belief, from protocol lines): Ghost Curse into Pressure 2 PP, non-Ghost 1, the
  user's CURRENT type after a type change, Ingrain 1, and each through Sleep Talk.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w13 as w13  # noqa: E402
from test_gpu_engine_gen3_w13 import (  # noqa: E402
    HAS_JAX, SPLASH, TACKLE, INGRAIN, NIGHTMARE_MOVE, CURSE, MEMENTO, PROTECT, BATONPASS, GROWL, GHOST, ASLEEP, SUB, HP,
    FOE, FASTER_FOE, GHOST_USER, bits, merge, CURSED)


def percent(hp, max_hp=320):
    """engine_device_trackers._percent: ceil(100 hp / maxhp), 99 below full."""
    value = math.ceil(100 * hp / max_hp)
    return 99 if value == 100 and hp < max_hp else value


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w13.StepHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine.public_active import NAMES
        cls.col = {name: NAMES.index(name) for name in ('ingrain', 'nightmare', 'curse')}

    def device(self, lanes, steps=((0, 0),), ties=None):
        """Run the device leg for len(steps) requests; steps[k] is one [2] action pair for every lane (or a per-lane list)."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        chance = self.chance(n, ties=ties)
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
        must agree; returns the carry's [B] bool)."""
        col = self.col[name]
        carry = self.a(out.trackers.public_volatiles)[:, side, 0, col]
        foe_view = views[1 - side]
        slot = self.a(foe_view.active).argmax(axis=1)
        seen_by_foe = self.a(foe_view.volatiles)[np.arange(len(slot)), slot, col]
        own_view = views[side]
        own_index = (self.a(own_view.own_order) == self.a(out.step.state.active)[:, side, None]).argmax(axis=1)
        seen_by_owner = self.a(own_view.own_volatiles)[np.arange(len(slot)), own_index, col]
        np.testing.assert_array_equal(seen_by_foe, carry)
        np.testing.assert_array_equal(seen_by_owner, carry)
        return carry.tolist()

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


class IngrainPublicTests(DeviceHarness, unittest.TestCase):
    def test_start_and_heal(self):
        """0 Ingrain at 100 HP: 'ingrain' in the bag for both observers, public HP after the -heal 120. 1 a duplicate
        (ROOTED authored, the bag empty at start): -fail prints no -start, so the bag stays empty while the hidden bit
        heals. 2 control Splash: nothing."""
        lanes = [(INGRAIN, HP(0, 100)), (INGRAIN, merge(HP(0, 100), bits(0, w13.ROOTED))), (SPLASH, HP(0, 100))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 0, 'ingrain'), [True, False, False])
        self.assertEqual(self.public_hp(out, 0), [percent(120), percent(120), percent(100)])
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [INGRAIN, INGRAIN, SPLASH])


class NightmarePublicTests(DeviceHarness, unittest.TestCase):
    def test_start_damage_failures_and_the_silent_end(self):
        """Step 1: 0 Nightmare into a sleeper (counter 2): -start, residual -80 (public 75). 1 awake target: -fail. 2 behind
        a Substitute: -fail. 3 an evasion +6 sleeper: accuracy true, it still lands (the miss control). Step 2 (Splash):
        lane 0's sleeper wakes (counter 1 -> 0) and the bag drops 'nightmare' with no damage; lane 3 (counter 5) keeps it
        and takes another 80."""
        lanes = [(NIGHTMARE_MOVE, ASLEEP(1, 2)), (NIGHTMARE_MOVE, {}), (NIGHTMARE_MOVE, merge(ASLEEP(1), SUB(1, 80))),
                 (NIGHTMARE_MOVE, merge(ASLEEP(1), {'boosts': [((1, 0, 6), 6)]}))]
        _, one, views1 = self.device(lanes)
        self.assertEqual(self.bag(one, views1, 1, 'nightmare'), [True, False, False, True])
        self.assertEqual(self.public_hp(one, 1), [percent(240), 100, 100, percent(240)])
        _, two, views2 = self.device(lanes, steps=((0, 0), (1, 0)))
        self.assertEqual(self.bag(two, views2, 1, 'nightmare'), [False, False, False, True])
        self.assertEqual(self.public_hp(two, 1), [percent(240), 100, 100, percent(160)])


class CursePublicTests(DeviceHarness, unittest.TestCase):
    def test_start_cost_residual_and_failures(self):
        """0 Ghost Curse: 'curse' on the target, the user's public HP 50 (cost 160), the target's 75 (residual 80). 1 a
        Substitute: nothing. 2 an already-cursed target (the bag empty): -fail, no cost, no -start (the hidden bit still
        deals 80). 3 a non-Ghost Curse: no volatile, the user's stages +1 / +1 / -1."""
        lanes = [(CURSE, GHOST_USER), (CURSE, merge(GHOST_USER, SUB(1, 80))), (CURSE, merge(GHOST_USER, bits(1, CURSED))),
                 (CURSE, {})]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 1, 'curse'), [True, False, False, False])
        self.assertEqual(self.public_hp(out, 0), [50, 100, 100, 100])
        self.assertEqual(self.public_hp(out, 1), [percent(240), 100, percent(240), 100])
        self.assertEqual(self.a(out.trackers.boosts)[3, 0, 0, :5].tolist(), [1, 1, 0, 0, -1])
        self.assertFalse(self.a(out.trackers.boosts)[:3, 0, 0].any())


class MementoPublicTests(DeviceHarness, unittest.TestCase):
    def test_drop_faint_and_controls(self):
        """0 Memento: the target's carried stages -2 Atk / -2 SpA, the user's public HP 0. 1 the target's Protect, 2 a
        Substitute: no drop, the user stays at 100."""
        lanes = [(MEMENTO, {}), (MEMENTO, FOE(PROTECT)), (MEMENTO, SUB(1, 80))]
        _, out, views = self.device(lanes)
        state, t = out.step.state, out.trackers
        self.assertEqual(self.a(state.boosts)[:, 1, 0, [0, 2]].tolist(), [[-2, -2], [0, 0], [0, 0]])
        np.testing.assert_array_equal(self.a(t.boosts)[:, 1, 0], self.a(state.boosts)[:, 1, 0])
        self.assertEqual(self.public_hp(out, 0), [0, 100, 100])
        # Both observers read the carried stages: the foe view of observer 0 is side 1's active.
        slot = self.a(views[0].active).argmax(axis=1)
        np.testing.assert_array_equal(self.a(views[0].boosts)[np.arange(3), slot], self.a(t.boosts)[:, 1, 0])


class BatonPublicTests(DeviceHarness, unittest.TestCase):
    def test_the_recipient_carries_ingrain(self):
        """Step 1 Ingrain (the bag gains it); step 2 Baton Pass (pauses); step 3 the pass to bench slot 1 (action 4): the
        recipient's public bag holds 'ingrain' for both observers. Control lane: Splash, Baton Pass, pass."""
        lanes = [(INGRAIN, {'moves': [((0, 0, 1), BATONPASS)]}), (SPLASH, {'moves': [((0, 0, 1), BATONPASS)]})]
        _, out, views = self.device(lanes, steps=((0, 1), (1, 1), (4, 0)))
        self.assertEqual(self.a(out.step.state.active)[:, 0].tolist(), [1, 1])
        self.assertEqual(self.bag(out, views, 0, 'ingrain'), [True, False])
        self.assertEqual(self.bag(out, views, 0, 'curse'), [False, False])


class SeatOrderPublicTests(DeviceHarness, unittest.TestCase):
    def test_a_faster_side_one_user_publishes_the_mirror_facts(self):
        """The members used by side 1 at Speed 400 against side 0 (Splash): the same facts with the sides exchanged."""
        lanes = [(SPLASH, merge(FASTER_FOE, FOE(INGRAIN), {'hp': [((1, 0), 100)]})),
                 (SPLASH, merge(FASTER_FOE, FOE(NIGHTMARE_MOVE), ASLEEP(0))),
                 (SPLASH, merge(FASTER_FOE, FOE(CURSE), {'types': [((1, 0, 0), GHOST)]}))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.bag(out, views, 1, 'ingrain'), [True, False, False])
        self.assertEqual(self.bag(out, views, 0, 'nightmare'), [False, True, False])
        self.assertEqual(self.bag(out, views, 0, 'curse'), [False, False, True])
        self.assertEqual(self.public_hp(out, 1), [percent(120), 100, 50])
        self.assertEqual(self.public_hp(out, 0), [100, percent(240), percent(240)])


class HiddenStateNonLeakTests(DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds identical in every public fact differ in unused move slots and a bench member's HP on each side;
        every W13 branch above runs in them. The carry at initialization and after the step is bitwise the same."""
        lanes = [(INGRAIN, HP(0, 100)), (NIGHTMARE_MOVE, ASLEEP(1)), (CURSE, GHOST_USER), (MEMENTO, {}),
                 (CURSE, merge(GHOST_USER, SUB(1, 80)))]
        hidden = {'moves': [((0, 0, 1), TACKLE), ((0, 0, 2), PROTECT), ((1, 0, 1), GROWL), ((1, 1, 0), TACKLE)],
                  'hp': [((1, 1), 150), ((0, 2), 200)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


# ---------------------------------------------------------------------------------------------------------------------
# W13 amend, item 1: the Ghost Curse cost is damage TAKEN by its user.

class CurseCostTakenTests(DeviceHarness, unittest.TestCase):
    def damage(self, out, views, side, name):
        """(the foe observer's readout, the owner's readout) of mon feature `name` for side `side`'s active."""
        foe_view, own_view = views[1 - side], views[side]
        rows = np.arange(len(self.a(foe_view.active)))
        slot = self.a(foe_view.active).argmax(axis=1)
        own_index = (self.a(own_view.own_order) == self.a(out.step.state.active)[:, side, None]).argmax(axis=1)
        return (self.a(foe_view.mon_features[name])[rows, slot],
                self.a(own_view.own_mon_features[name])[rows, own_index])

    def test_cost_paid_and_survived_both_readouts(self):
        """0 Ghost Curse at max HP 333: cost 166 (max(1, 333 // 2)), the user at 167. The owner reads 166/333 exactly; the
        foe reads the shown loss 100 - ceil(100*167/333) = 49 points. 1 at 320: 160, both 0.5. 2 a Substitute, 3 an
        already-cursed target: the move fails before onHit, no cost, nothing taken. 4 non-Ghost Curse: boosts only. In
        every lane the user DEALT nothing (its own cost; the residual is [from] Curse), and the target's residual is the
        target's TAKEN (0.25 where it is cursed: lanes 0, 1 and the authored bit of 3)."""
        lanes = [(CURSE, merge(GHOST_USER, HP(0, 333, 333))), (CURSE, GHOST_USER), (CURSE, merge(GHOST_USER, SUB(1, 80))),
                 (CURSE, merge(GHOST_USER, bits(1, CURSED))), (CURSE, {})]
        _, out, views = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [167, 160, 320, 320, 320])
        shown, exact = self.damage(out, views, 0, 'last_damage_taken')
        np.testing.assert_allclose(exact, [166 / 333, 0.5, 0, 0, 0], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(shown, [(100 - percent(167, 333)) / 100, 0.5, 0, 0, 0], rtol=1e-6, atol=1e-7)
        self.assertEqual(percent(167, 333), 51)    # so the foe's 0.49 differs from the owner's 0.4985
        for side in (0, 1):
            dealt_shown, dealt_exact = self.damage(out, views, side, 'last_damage_dealt')
            np.testing.assert_array_equal(dealt_shown, 0)
            np.testing.assert_array_equal(dealt_exact, 0)
        target_shown, target_exact = self.damage(out, views, 1, 'last_damage_taken')
        np.testing.assert_allclose(target_exact, [0.25, 0.25, 0, 0.25, 0], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(target_shown, [0.25, 0.25, 0, 0.25, 0], rtol=1e-6, atol=1e-7)

    def test_the_cost_ko_is_taken(self):
        """0 Ghost Curse at 100 HP: the cost is min(100, 160), the user faints and the turn pauses for its replacement
        (GhostCurseTests lane 4), so the round has not settled; showdown.py:3930 reads 0 fnt as 0 HP, the full 100 taken.
        Read as accumulator + settled (whichever holds it): exact 100/320, shown ceil(100*100/320) = 32 points. Control 1:
        the surviving cost, settled at the turn's end. Nothing is DEALT by the user."""
        lanes = [(CURSE, merge(GHOST_USER, HP(0, 100))), (CURSE, GHOST_USER)]
        _, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [0, 160])
        t = out.trackers
        pending = self.a(t.damage_history.taken).sum(axis=-1)     # [B,2,(shown,exact)]
        dealt = self.a(t.damage_history.dealt).sum(axis=-1)
        exact = pending[:, 0, 1] + self.a(t.damage_exact_taken)[:, 0, 0]
        shown = pending[:, 0, 0] + self.a(t.mon_features['last_damage_taken'])[:, 0, 0]
        np.testing.assert_allclose(exact, [100 / 320, 0.5], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(shown, [percent(100) / 100, 0.5], rtol=1e-6, atol=1e-7)
        self.assertEqual(percent(100), 32)
        np.testing.assert_array_equal(dealt[:, 0] + self.a(t.damage_exact_dealt)[:, 0, :1], 0)
        # The public HP shows the faint.
        self.assertEqual(self.public_hp(out, 0), [0, 50])

    def test_hidden_state_twin(self):
        """The cost lanes above (paid, KO, Sub, already cursed) in two worlds differing only in unused move slots and a
        side-1 bench member's HP: the carry is bitwise the same."""
        lanes = [(CURSE, merge(GHOST_USER, HP(0, 333, 333))), (CURSE, merge(GHOST_USER, HP(0, 100))),
                 (CURSE, merge(GHOST_USER, SUB(1, 80))), (CURSE, merge(GHOST_USER, bits(1, CURSED)))]
        hidden = {'moves': [((0, 0, 2), TACKLE), ((0, 0, 3), PROTECT), ((1, 0, 1), GROWL), ((1, 1, 0), TACKLE)],
                  'hp': [((1, 1), 150)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


# ---------------------------------------------------------------------------------------------------------------------
# W13 amend, item 2: one Baton mechanism (baton_copy's name set).

def _hook_state(b):
    """tests/test_gpu_engine_device_public_hooks.py's fixture state (level 80, 200/200 HP, species 1-12)."""
    import jax.numpy as j
    from gpu_engine.state import empty_state
    s = empty_state(b);shape = (b, 2, 6)
    return s._replace(species=j.broadcast_to(j.arange(1, 13, dtype=j.int32).reshape(1, 2, 6), shape),
                      level=j.full(shape, 80, j.int32), gender=j.ones(shape, j.int32), hp=j.full(shape, 200, j.int32),
                      max_hp=j.full(shape, 200, j.int32), done=j.zeros(b, bool))


def _hook_tables():
    """The same file's belief-table fixture: 10 engine moves (public_move identity but 8 -> 2; evidence for 1-8)."""
    import jax.numpy as j
    from types import SimpleNamespace as NS
    pool = j.full((20, 2), j.uint32(15));m = j.broadcast_to(pool[:, None], (20, 10, 2));a = m;i = m
    m = m.at[:, 2].set(j.uint32(3));a = a.at[:, 3].set(j.uint32(5));i = i.at[:, 4].set(j.uint32(9))
    return NS(species_initial_mask=pool, move_mask=m, ability_mask=a, item_mask=i,
              species_types=j.tile(j.array([[1, 2]], j.int32), (20, 1)),
              public_move=j.arange(10, dtype=j.int32).at[8].set(2),
              source_move_evidence=j.ones(10, bool).at[0].set(False).at[9].set(False))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BatonCopyHookTests(unittest.TestCase):
    def test_ingrain_and_curse_pass_nightmare_never(self):
        """The outgoing side-0 active's public bag holds ingrain, curse and nightmare. Lane 0 a Baton Pass to physical 1:
        the recipient holds ingrain and curse, not nightmare (negative control), for both observers. Lane 1 an ordinary
        switch: nothing."""
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h, engine_device_trackers as tr
        s = _hook_state(2);yes = j.ones(2, bool);baton = j.array([True, False])
        c = h.initialize(s)
        for name in ('ingrain', 'curse', 'nightmare'):
            c = h.volatile(c, s, 0, name, yes, yes)
        passed = s._replace(active=s.active.at[:, 0].set(1))
        c = h.install(c, passed, 0, yes)
        c = h.baton_copy(c, passed, 0, j.zeros(2, j.int32), baton)
        c = h.withdraw(c, passed, 0, j.zeros(2, j.int32), yes)
        col = {n: h.VOLATILE_NAMES.index(n) for n in ('ingrain', 'curse', 'nightmare')}
        slot = np.asarray(c.trackers.physical_to_public)[:, 0, 1]
        bag = np.asarray(c.trackers.public_volatiles)[np.arange(2), 0, slot]
        self.assertEqual(bag[:, col['ingrain']].tolist(), [True, False])
        self.assertEqual(bag[:, col['curse']].tolist(), [True, False])
        self.assertEqual(bag[:, col['nightmare']].tolist(), [False, False])
        foe = tr.readout(c.trackers, j.ones(2, j.int32))        # observer 1 sees side 0 as its foe
        own = tr.readout(c.trackers, j.zeros(2, j.int32))
        at = np.asarray(foe.active).argmax(axis=1)
        own_at = (np.asarray(own.own_order) == 1).argmax(axis=1)
        for name in ('ingrain', 'curse', 'nightmare'):
            want = bag[:, col[name]].tolist()
            self.assertEqual(np.asarray(foe.volatiles)[np.arange(2), at, col[name]].tolist(), want, name)
            self.assertEqual(np.asarray(own.own_volatiles)[np.arange(2), own_at, col[name]].tolist(), want, name)


class BatonCarryPublicTests(DeviceHarness, unittest.TestCase):
    def test_a_pass_carries_public_curse_and_ingrain_only(self):
        """Step 1: lane 0 side 1 (Ghost) Curses side 0 (its slot 1); lane 1 side 0 Ingrains; lane 2 side 0 holds
        authored hidden CURSED | ROOTED that no line published. Step 2: side 0 Baton Pass (slot 1); step 3 the pass to
        bench slot 1. The recipient's bag: lane 0 curse, lane 1 ingrain (both observers), lane 2 nothing, though its
        hidden bits passed (the removed call-site patch wrote them from those hidden bits)."""
        pass_edits = {'moves': [((0, 0, 1), BATONPASS)]}
        lanes = [(SPLASH, merge(pass_edits, {'moves': [((1, 0, 1), CURSE)], 'types': [((1, 0, 0), GHOST)]})),
                 (INGRAIN, pass_edits),
                 (SPLASH, merge(pass_edits, bits(0, CURSED | w13.ROOTED)))]
        _, out, views = self.device(lanes, steps=((0, 1), (1, 0), (4, 0)))
        state = out.step.state
        self.assertEqual(self.a(state.active)[:, 0].tolist(), [1, 1, 1])
        self.assertEqual(self.bag(out, views, 0, 'curse'), [True, False, False])
        self.assertEqual(self.bag(out, views, 0, 'ingrain'), [False, True, False])
        self.assertEqual(self.bag(out, views, 0, 'nightmare'), [False, False, False])
        got = self.a(state.volatile)[:, 0, 1].astype(np.uint64)
        self.assertEqual([bool(v & CURSED) for v in got], [True, False, True])
        self.assertEqual([bool(v & w13.ROOTED) for v in got], [False, True, True])


# ---------------------------------------------------------------------------------------------------------------------
# W13 amend, item 3: PP targeting (Pressure) in both readers.

# Fixture engine move ids over _hook_tables' 10 moves: 3 an ordinary foe-targeted move, 5 Curse, 6 Ingrain, 7 Sleep Talk.
# The static column is what public_moves.compile_moves derives from belief._NEVER_PRESSURED_POOL_MOVES (curse, ingrain
# and sleeptalk in it); ability 2 is Pressure; type 14 is Ghost.
P_FOE, P_CURSE, P_INGRAIN, P_SLEEPTALK, P_PRESSURE, P_GHOST, P_NORMAL = 3, 5, 6, 7, 2, 14, 1


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DevicePressureTargetTests(unittest.TestCase):
    def setUp(self):
        import jax.numpy as j
        from types import SimpleNamespace as NS
        from gpu_engine import pressure
        base = _hook_tables()
        self.belief = NS(**vars(base), public_foe_targeted=j.ones(10, bool).at[0].set(False).at[P_CURSE].set(False)
                         .at[P_INGRAIN].set(False).at[P_SLEEPTALK].set(False),
                         public_pressure=j.zeros(10, bool).at[P_PRESSURE].set(True))
        # The engine's own PressureTable over the same ids (pressure.from_metadata: targets_foe excludes NON_FOE_MOVES,
        # where ingrain and sleeptalk are and curse is not).
        self.table = pressure.PressureTable(
            j.zeros(10, bool).at[P_PRESSURE].set(True),
            j.ones(10, bool).at[0].set(False).at[P_INGRAIN].set(False).at[P_SLEEPTALK].set(False),
            j.zeros(10, bool).at[P_CURSE].set(True), j.asarray(P_GHOST, j.int32))

    def world(self, types, base_types, foe_ability):
        import jax.numpy as j
        s = _hook_state(len(types))
        return s._replace(types=s.types.at[:, 0, 0].set(j.asarray(types, j.int32)),
                          base_types=s.base_types.at[:, 0, 0].set(j.asarray(base_types, j.int32)),
                          ability=s.ability.at[:, 1, 0].set(j.asarray(foe_ability, j.int32)))

    def test_selected_moves(self):
        """0 Ghost Curse into Pressure: 2. 1 non-Ghost Curse: 1. 2 a type change before use (base Normal, CURRENT Ghost:
        Color Change, secondary.apply_color_change, writes state.types): 2. 3 the reverse (base Ghost, current Normal): 1.
        4 Ingrain (target self): 1. 5 control, an ordinary foe-targeted move: 2. 6 Ghost Curse, no Pressure: 1. The
        engine's own charge (gpu_engine/pressure.cost on the same state) agrees lane by lane."""
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h, pressure
        types = [P_GHOST, P_NORMAL, P_GHOST, P_NORMAL, P_NORMAL, P_NORMAL, P_GHOST]
        base_types = [P_GHOST, P_NORMAL, P_NORMAL, P_GHOST, P_NORMAL, P_NORMAL, P_GHOST]
        foe_ability = [P_PRESSURE] * 6 + [4]
        moves = j.asarray([P_CURSE, P_CURSE, P_CURSE, P_CURSE, P_INGRAIN, P_FOE, P_CURSE], j.int32)
        s = self.world(types, base_types, foe_ability);n = len(types);yes = j.ones(n, bool)
        c = h.initialize(s, self.belief)
        c = h.move(c, s, 0, moves, yes, pp_use=True, pressure_table=self.table)
        want = [2, 1, 2, 1, 1, 2, 1]
        self.assertEqual(np.asarray(c.trackers.pp_used)[:, 0, 0, 0].tolist(), want)
        engine = pressure.cost(self.table, moves, s.types[:, 0, 0], s.ability[:, 1, 0], s.hp[:, 1, 0])
        self.assertEqual(np.asarray(engine).tolist(), want)
        # Without the table (the old reader) Ghost Curse lost its double: the column alone says Curse is never pressured.
        c0 = h.initialize(s, self.belief)
        c0 = h.move(c0, s, 0, moves, yes, pp_use=True)
        self.assertEqual(np.asarray(c0.trackers.pp_used)[:, 0, 0, 0].tolist(), [1, 1, 1, 1, 1, 2, 1])

    def test_called_by_sleep_talk(self):
        """Sleep Talk's own line charges 1 (target self). Its called child charges its own slot nothing; Pressure's extra PP
        goes to Sleep Talk where the engine's rules say so (replay_rules.engine_rules().pressure_extra_pp ==
        'charged_to_pp_bearing_caller': data/mods/gen3/scripts.ts:198-209). 0 Ghost Curse: +1. 1 non-Ghost Curse: +0.
        2 Ingrain: +0. 3 control foe move: +1. 4 Curse after a type change to Ghost: +1."""
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h
        from pokezero.replay_rules import engine_rules
        types = [P_GHOST, P_NORMAL, P_GHOST, P_NORMAL, P_GHOST]
        base_types = [P_GHOST, P_NORMAL, P_GHOST, P_NORMAL, P_NORMAL]
        called = j.asarray([P_CURSE, P_CURSE, P_INGRAIN, P_FOE, P_CURSE], j.int32)
        s = self.world(types, base_types, [P_PRESSURE] * 5);n = len(types);yes = j.ones(n, bool)
        c = h.initialize(s, self.belief)
        c = h.move(c, s, 0, j.full(n, P_SLEEPTALK, j.int32), yes, pp_use=True, pressure_table=self.table)
        c = h.move(c, s, 0, called, yes, pp_use=False, count_turn=False, caller_move=j.full(n, P_SLEEPTALK, j.int32),
                   pressure_table=self.table)
        extra = [1, 0, 0, 1, 1] if engine_rules().pressure_extra_pp == 'charged_to_pp_bearing_caller' else [0] * 5
        pp = np.asarray(c.trackers.pp_used)[:, 0, 0]
        self.assertEqual(pp[:, 0].tolist(), [1 + e for e in extra])          # Sleep Talk's slot
        self.assertEqual(pp[:, 1].tolist(), [0] * 5)                          # the called move's slot
        self.assertEqual(np.asarray(c.trackers.observed_moves)[:, 0, 0, 1].tolist(), np.asarray(called).tolist())


class BeliefPressureTargetTests(unittest.TestCase):
    """pokezero.belief's PP ledger from protocol lines (no JAX), the same cases as DevicePressureTargetTests."""

    DECEMBER = "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"
    APRIL = "f76228a1354b5d0f307ca2d16101294ad3a2308b"
    OPENING = ["|start", "|switch|p1a: Zapdos|Zapdos, L77|100/100", "|-ability|p1a: Zapdos|Pressure|[silent]"]

    def uses(self, lines, species, move, *, revision=None):
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.showdown import parse_showdown_replay
        engine = PublicBattleBeliefEngine.from_events(
            parse_showdown_replay(lines, battle_id="battle-gen3randombattle-w13amend").public_events,
            simulator_revision=revision or self.DECEMBER)
        for mon in engine.snapshot().side("p2"):
            if mon.species.lower().startswith(species.lower()):
                return dict(mon.move_uses).get(move, 0)
        raise AssertionError(f"no {species} on p2")

    def lead(self, details):
        return [*self.OPENING, f"|switch|p2a: {details.split(',')[0]}|{details}|100/100"]

    def test_ghost_and_non_ghost_curse(self):
        gengar, snorlax = self.lead("Gengar, L80, M"), self.lead("Snorlax, L79, M")
        self.assertEqual(self.uses([*gengar, "|move|p2a: Gengar|Curse|p1a: Zapdos", "|turn|1"], "Gengar", "curse"), 2)
        # A failing Ghost Curse ([still] blanks the slot) still paid: DeductPP precedes onTryHit.
        self.assertEqual(self.uses([*gengar, "|move|p2a: Gengar|Curse||[still]", "|-fail|p2a: Gengar", "|turn|1"],
                                   "Gengar", "curse"), 2)
        self.assertEqual(self.uses([*snorlax, "|move|p2a: Snorlax|Curse|p2a: Snorlax", "|turn|1"], "Snorlax", "curse"), 1)

    def test_a_type_change_before_use(self):
        kecleon = self.lead("Kecleon, L85, M")
        to_ghost = "|-start|p2a: Kecleon|typechange|Ghost|[from] ability: Color Change"
        curse = "|move|p2a: Kecleon|Curse|p1a: Zapdos"
        self.assertEqual(self.uses([*kecleon, curse, "|turn|1"], "Kecleon", "curse"), 1)
        self.assertEqual(self.uses([*kecleon, to_ghost, curse, "|turn|1"], "Kecleon", "curse"), 2)
        # Leaving the field restores the species' types.
        away = [*kecleon, to_ghost, "|switch|p2a: Snorlax|Snorlax, L79, M|100/100",
                "|switch|p2a: Kecleon|Kecleon, L85, M|100/100", curse, "|turn|1"]
        self.assertEqual(self.uses(away, "Kecleon", "curse"), 1)
        # A Ghost whose current type is no longer Ghost (a Conversion-form untagged typechange).
        gengar = self.lead("Gengar, L80, M")
        self.assertEqual(self.uses([*gengar, "|-start|p2a: Gengar|typechange|Normal",
                                    "|move|p2a: Gengar|Curse|p2a: Gengar", "|turn|1"], "Gengar", "curse"), 1)

    def test_ingrain_is_never_pressured(self):
        snorlax = self.lead("Snorlax, L79, M")
        for line in ("|move|p2a: Snorlax|Ingrain|p2a: Snorlax", "|move|p2a: Snorlax|Ingrain|"):
            with self.subTest(line=line):
                self.assertEqual(self.uses([*snorlax, line, "|turn|1"], "Snorlax", "ingrain"), 1)

    def test_each_via_sleep_talk(self):
        cases = (("Gengar, L80, M", "Curse", "p1a: Zapdos", [], 2),
                 ("Snorlax, L79, M", "Curse", "p2a: Snorlax", [], 1),
                 ("Snorlax, L79, M", "Ingrain", "p2a: Snorlax", [], 1),
                 ("Kecleon, L85, M", "Curse", "p1a: Zapdos",
                  ["|-start|p2a: Kecleon|typechange|Ghost|[from] ability: Color Change"], 2))
        for details, called, target, before, want in cases:
            name = details.split(',')[0]
            lines = [*self.lead(details), *before, f"|cant|p2a: {name}|slp", f"|move|p2a: {name}|Sleep Talk|p2a: {name}",
                     f"|move|p2a: {name}|{called}|{target}|[from] move: Sleep Talk", "|turn|1"]
            with self.subTest(species=name, called=called):
                self.assertEqual(self.uses(lines, name, "sleeptalk"), want)
                self.assertEqual(self.uses(lines, name, called.lower()), 0)
                # The April simulator charges Sleep Talk nothing extra (data/mods/gen3/scripts.ts:176 at f76228a1).
                self.assertEqual(self.uses(lines, name, "sleeptalk", revision=self.APRIL), 1)

    def test_the_target_rule(self):
        from pokezero.belief import _pressure_targets_foe, _NEVER_PRESSURED_POOL_MOVES
        self.assertTrue(_pressure_targets_foe("curse", user_is_ghost=True))
        self.assertFalse(_pressure_targets_foe("Curse", user_is_ghost=False))
        self.assertFalse(_pressure_targets_foe("ingrain", user_is_ghost=True))
        self.assertTrue(_pressure_targets_foe("bodyslam", user_is_ghost=False))
        self.assertIn("ingrain", _NEVER_PRESSURED_POOL_MOVES)
        self.assertIn("curse", _NEVER_PRESSURED_POOL_MOVES)   # the non-Ghost form, for the set's other consumers


if __name__ == '__main__':
    unittest.main()
