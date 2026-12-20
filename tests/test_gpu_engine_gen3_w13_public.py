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

W13 second amendment (the clearance verdict, section 1), at the end of the file (none of these duplicates a control the
verdict lists as present):
- item 2, TransformPressureDeviceTests / BeliefTransformPressureTests: transformed Ghost and non-Ghost users, selected and
  Sleep-Talk-called Curse, identity restored on departure, a Trace-copied Pressure; the device's copied ledger changes and
  the original never does; the host charges a transformed user's real set nothing.
- item 3, FaintReplacementPublicTests / BatonThenFaintReplacementPublicTests: actual end-of-turn and mid-turn faint
  replacements of holders of the volatile facts, and of a Baton recipient (including a second pause of one turn).
- item 4, NegativeItemTimingHostTests / NegativeItemTimingDeviceTests: Ingrain's heal pre-item, Nightmare and Curse
  residuals post-item, the initial Curse cost action-phase, each against the device's snapshot rule (and the host's).
DevicePressureTargetTests.world now writes the first type slot ([:, 0, 0, 0]): an [n] vector does not broadcast into
state.types' [n,2] pair.

W13 third amendment (the host reader's residual tags):
- NegativeItemTimingHostTests.test_ingrain_heal_is_pre_item is now a real positive (belief.py's tag is `[from] Ingrain`),
  plus test_pre_item_ingrain_heal_then_post_item_damage_on_the_same_mon (parser + belief engine, one residual phase);
- PartialTrapHostTests: `-damage|X|hp|[from] move: <M>|[partiallytrapped]` (sim/battle.ts:2176-2178) is at-or-after
  the item slot for all six trapping moves; Wrap unchanged; an unknown `[from]` still discards; `-end` lines and the
  Leech Seed `[silent]` heal are unchanged.

Layout. The twelve classes that run a full EAGER device step through DeviceHarness live in seven sibling modules, so
that no light-tier shard runs all of them in one block; each moved class is unchanged except that it subclasses
base.DeviceHarness from this module:
- tests/test_gpu_engine_gen3_w13_public_baton.py: BatonPublicTests, BatonCarryPublicTests;
- tests/test_gpu_engine_gen3_w13_public_curse_cost.py: CurseCostTakenTests;
- tests/test_gpu_engine_gen3_w13_public_curse_memento.py: CursePublicTests, MementoPublicTests;
- tests/test_gpu_engine_gen3_w13_public_ingrain_nightmare.py: IngrainPublicTests, NightmarePublicTests;
- tests/test_gpu_engine_gen3_w13_public_item_timing_device.py: NegativeItemTimingDeviceTests;
- tests/test_gpu_engine_gen3_w13_public_replacement.py: FaintReplacementPublicTests,
  BatonThenFaintReplacementPublicTests;
- tests/test_gpu_engine_gen3_w13_public_seat_hidden.py: SeatOrderPublicTests, HiddenStateNonLeakTests.
This module keeps DeviceHarness, percent and the module-level fixtures (PASS, TRACE_STAND_IN, COPIED_SET,
DEVICE_TO_HOST, ...), the hook-level and host classes, and BatonCopyHookTests.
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
        must agree; returns the carry's [B] bool).

        public_volatiles is [B,2,6,V] in PUBLIC-slot coordinates (engine_device_public_hooks._write maps a physical
        index through physical_to_public). The active's public slot is trackers.active_slot, which is 0 only for the
        lead: after a Baton Pass or a replacement the newcomer holds a later slot (engine_device_trackers._install
        assigns next_slot), and slot 0 is the departed member's, emptied by withdraw / faint_clear. The carry is read at
        the active's own slot, and that slot is checked to be the current physical active's."""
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
        seen_by_foe = self.a(foe_view.volatiles)[rows, slot, col]
        own_view = views[side]
        own_index = (self.a(own_view.own_order) == physical[:, None]).argmax(axis=1)
        seen_by_owner = self.a(own_view.own_volatiles)[rows, own_index, col]
        np.testing.assert_array_equal(seen_by_foe, carry)
        np.testing.assert_array_equal(seen_by_owner, carry)
        return carry.tolist()

    def departed_bag(self, out, views, side, physical, name):
        """The 'name' column of side `side`'s BENCHED physical member `physical` (e.g. a Baton passer): the carry at its
        public slot, the foe observer's view of that slot and the owner's view of that member (all three must agree;
        returns the carry's [B] bool)."""
        col = self.col[name]
        t = out.trackers
        rows = np.arange(len(self.a(t.error)))
        slot = self.a(t.physical_to_public)[rows, side, physical]
        self.assertTrue((slot >= 0).all(), slot)
        self.assertFalse((slot == self.a(t.active_slot)[:, side]).any(), 'the member is the active, not departed')
        carry = self.a(t.public_volatiles)[rows, side, slot, col]
        seen_by_foe = self.a(views[1 - side].volatiles)[rows, slot, col]
        own_index = (self.a(views[side].own_order) == physical).argmax(axis=1)
        seen_by_owner = self.a(views[side].own_volatiles)[rows, own_index, col]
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


# ---------------------------------------------------------------------------------------------------------------------
# W13 amend, item 1: the Ghost Curse cost is damage TAKEN by its user (CurseCostTakenTests, now in
# tests/test_gpu_engine_gen3_w13_public_curse_cost.py).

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
        """types / base_types: side 0 active's FIRST type per lane (state.types is [B,2,6,2]: the second type stays 0;
        an [n] vector does not broadcast into the [n,2] pair, so it is written to [:, 0, 0, 0])."""
        import jax.numpy as j
        s = _hook_state(len(types))
        return s._replace(types=s.types.at[:, 0, 0, 0].set(j.asarray(types, j.int32)),
                          base_types=s.base_types.at[:, 0, 0, 0].set(j.asarray(base_types, j.int32)),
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


# ---------------------------------------------------------------------------------------------------------------------
# W13 second amendment (the clearance verdict, section 1). Not duplicated here, already present: the surviving cost,
# cost KO, duplicate, Substitute and non-Ghost lanes (CurseCostTakenTests); Baton versus ordinary departure and no private
# reconstruction (BatonCopyHookTests, BatonCarryPublicTests).

# item 3: actual forced / faint REPLACEMENTS (FaintReplacementPublicTests, BatonThenFaintReplacementPublicTests, now in
# tests/test_gpu_engine_gen3_w13_public_replacement.py, which imports PASS from here).

PASS = {'moves': [((0, 0, 1), BATONPASS)]}


# item 2: TRANSFORM. The host real-set ledger skips a transformed user's moves (src/pokezero/belief.py, the `if
# belief.transformed: return` before the PP ledger); the device charges the copied slots instead
# (engine_device_public_hooks.move, the copied_pp_used block). The copied ledger changes, the original never does.

TRACE_STAND_IN = 8   # a non-Pressure ability id of _hook_tables' namespace standing for Trace (public_pressure[8] False)
COPIED_SET = (P_CURSE, P_SLEEPTALK, P_INGRAIN, P_FOE)   # the transformed active's copied slots 0..3


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TransformPressureDeviceTests(unittest.TestCase):
    """Hook level, through engine_device_public_hooks.transform (the real mark) and move with table.pressure.

    Side 0's active (own first type `own`) transforms; its state.types become the copied ones (transform.apply copies
    them) and state.moves holds the copied set COPIED_SET. Side 1 is the Pressure side: its RUNNING ability is
    state.ability, which a Trace copy writes (base_ability TRACE_STAND_IN, ability Pressure); the reverse lane (base
    Pressure, running another ability) is not pressured. gpu_engine/pressure.cost on the transformed state is the
    engine's truth for the total charge."""

    def setUp(self):
        DevicePressureTargetTests.setUp(self)

    def worlds(self, own, copied, foe_ability, foe_base):
        import jax.numpy as j
        s = _hook_state(len(own))
        s = s._replace(types=s.types.at[:, 0, 0, 0].set(j.asarray(own, j.int32)),
                       base_types=s.base_types.at[:, 0, 0, 0].set(j.asarray(own, j.int32)),
                       ability=s.ability.at[:, 1, 0].set(j.asarray(foe_ability, j.int32)),
                       base_ability=s.base_ability.at[:, 1, 0].set(j.asarray(foe_base, j.int32)),
                       moves=s.moves.at[:, 0, 0].set(j.asarray(COPIED_SET, j.int32)))
        return s, s._replace(types=s.types.at[:, 0, 0, 0].set(j.asarray(copied, j.int32)))

    def transformed(self, before, after):
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h
        c = h.initialize(before, self.belief)
        c = h.transform(c, before, after, 0, j.ones(before.hp.shape[0], bool))
        slot = np.asarray(c.trackers.active_slot)[:, 0]
        self.assertTrue(np.asarray(c.trackers.transformed)[np.arange(len(slot)), 0, slot].all())
        return c

    @staticmethod
    def ledgers(c):
        """(side 0's copied ledger [B,4], side 0's original public ledger [B,6,4], its observed moves [B,6,4])."""
        t = c.trackers
        return np.asarray(t.copied_pp_used)[:, 0], np.asarray(t.pp_used)[:, 0], np.asarray(t.observed_moves)[:, 0]

    def test_selected_while_transformed(self):
        """0 into a Ghost, Curse into Pressure: copied Curse +2. 1 into a non-Ghost: +1. 2 into a Ghost, Ingrain: +1.
        3 into a non-Ghost, an ordinary foe move: +2. 4 into a Ghost, Curse into a TRACED Pressure (running Pressure):
        +2. 5 Curse into a foe whose own Pressure is not running (it runs another ability): +1. 6 no Pressure: +1."""
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h, pressure
        P = P_PRESSURE
        own = [P_NORMAL] * 7
        copied = [P_GHOST, P_NORMAL, P_GHOST, P_NORMAL, P_GHOST, P_GHOST, P_GHOST]
        before, after = self.worlds(own, copied, [P, P, P, P, P, 4, 4], [P, P, P, P, TRACE_STAND_IN, P, 4])
        moves = j.asarray([P_CURSE, P_CURSE, P_INGRAIN, P_FOE, P_CURSE, P_CURSE, P_CURSE], j.int32)
        c = self.transformed(before, after)
        c = h.move(c, after, 0, moves, j.ones(7, bool), pp_use=True, pressure_table=self.table)
        copied_ledger, original, observed = self.ledgers(c)
        self.assertEqual(copied_ledger.tolist(), [[2, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2], [2, 0, 0, 0],
                                                  [1, 0, 0, 0], [1, 0, 0, 0]])
        self.assertFalse(original.any())     # the original ledger does not change
        self.assertFalse(observed.any())     # nor is any copied move revealed as the set's
        engine = pressure.cost(self.table, moves, after.types[:, 0, 0], after.ability[:, 1, 0], after.hp[:, 1, 0])
        self.assertEqual(np.asarray(engine).tolist(), copied_ledger.sum(axis=1).tolist())

    def test_sleep_talk_called_while_transformed(self):
        """The copied Sleep Talk slot pays 1, plus Pressure's extra where the engine's rules charge the caller
        (replay_rules.engine_rules().pressure_extra_pp): 0 Ghost, called Curse: +1. 1 non-Ghost Curse: +0. 2 Ingrain:
        +0. 3 an ordinary foe move: +1. 4 Ghost Curse into a TRACED Pressure: +1. The called slot pays nothing; the original
        ledger nothing."""
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h
        from pokezero.replay_rules import engine_rules
        P = P_PRESSURE
        before, after = self.worlds([P_NORMAL] * 5, [P_GHOST, P_NORMAL, P_GHOST, P_NORMAL, P_GHOST], [P] * 5,
                                    [P, P, P, P, TRACE_STAND_IN])
        called = j.asarray([P_CURSE, P_CURSE, P_INGRAIN, P_FOE, P_CURSE], j.int32)
        yes = j.ones(5, bool);talk = j.full(5, P_SLEEPTALK, j.int32)
        c = self.transformed(before, after)
        c = h.move(c, after, 0, talk, yes, pp_use=True, pressure_table=self.table)
        c = h.move(c, after, 0, called, yes, pp_use=False, count_turn=False, caller_move=talk, pressure_table=self.table)
        extra = [1, 0, 0, 1, 1] if engine_rules().pressure_extra_pp == 'charged_to_pp_bearing_caller' else [0] * 5
        copied_ledger, original, observed = self.ledgers(c)
        self.assertEqual(copied_ledger[:, 1].tolist(), [1 + e for e in extra])
        self.assertEqual(copied_ledger[:, [0, 2, 3]].tolist(), [[0, 0, 0]] * 5)
        self.assertFalse(original.any())
        self.assertFalse(observed.any())

    def test_identity_restored_on_departure(self):
        """0 own Normal, transformed into a Ghost; 1 own Ghost, transformed into a Normal; Pressure opposite. While
        transformed a Curse charges the COPIED slot by the copied type (2, 1). The departure (entry.depart reverts
        state.types to base_types) clears the mark and the copied ledger; back in, the same mon's Curse charges its
        ORIGINAL ledger by its OWN type (1, 2), and the copied ledger stays empty."""
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h
        P = P_PRESSURE
        before, after = self.worlds([P_NORMAL, P_GHOST], [P_GHOST, P_NORMAL], [P, P], [P, P])
        yes = j.ones(2, bool);curse = j.full(2, P_CURSE, j.int32);rows = np.arange(2)
        c = self.transformed(before, after)
        c = h.move(c, after, 0, curse, yes, pp_use=True, pressure_table=self.table)
        copied_ledger, original, _ = self.ledgers(c)
        self.assertEqual(copied_ledger[:, 0].tolist(), [2, 1])
        self.assertFalse(original.any())
        out = after._replace(active=after.active.at[:, 0].set(1), types=before.types)
        c = h.depart(c, after, out, 0, None, yes);c = h.install(c, out, 0, yes)
        c = h.withdraw(c, out, 0, j.zeros(2, j.int32), yes)
        slot0 = np.asarray(c.trackers.physical_to_public)[:, 0, 0]
        self.assertFalse(np.asarray(c.trackers.transformed)[rows, 0, slot0].any())
        self.assertFalse(np.asarray(c.trackers.copied_pp_used)[:, 0].any())
        back = out._replace(active=out.active.at[:, 0].set(0))
        c = h.depart(c, out, back, 0, None, yes);c = h.install(c, back, 0, yes)
        c = h.withdraw(c, back, 0, j.ones(2, j.int32), yes)
        c = h.move(c, back, 0, curse, yes, pp_use=True, pressure_table=self.table)
        copied_ledger, original, observed = self.ledgers(c)
        slot0 = np.asarray(c.trackers.physical_to_public)[:, 0, 0]
        at = (observed[rows, slot0] == P_CURSE).argmax(axis=1)
        self.assertTrue((observed[rows, slot0, at] == P_CURSE).all())
        self.assertEqual(original[rows, slot0, at].tolist(), [1, 2])
        self.assertFalse(copied_ledger.any())


class BeliefTransformPressureTests(unittest.TestCase):
    """pokezero.belief from protocol lines (no JAX): a transformed user's copied moves never touch its real-set ledger
    (selected or Sleep-Talk-called, Ghost or non-Ghost copy); back from a departure, its own moves charge it again; a
    TRACED Pressure doubles a Ghost Curse (selected and called) and not a non-Ghost one."""

    DECEMBER = BeliefPressureTargetTests.DECEMBER
    APRIL = BeliefPressureTargetTests.APRIL

    def uses(self, lines, species, move, *, revision=None):
        return BeliefPressureTargetTests.uses(self, lines, species, move, revision=revision)

    @staticmethod
    def ditto_into(details):
        name = details.split(',')[0]
        return ["|start", f"|switch|p1a: {name}|{details}|100/100", "|switch|p2a: Ditto|Ditto, L83|100/100",
                f"|move|p2a: Ditto|Transform|p1a: {name}", f"|-transform|p2a: Ditto|p1a: {name}", "|turn|1",
                "|switch|p1a: Zapdos|Zapdos, L77|100/100", "|-ability|p1a: Zapdos|Pressure|[silent]"]

    def test_copied_moves_never_charge_the_real_set(self):
        for details in ("Gengar, L80, M", "Snorlax, L79, M"):      # a Ghost copy and a non-Ghost copy
            with self.subTest(copied=details):
                lines = self.ditto_into(details)
                selected = [*lines, "|move|p2a: Ditto|Curse|p1a: Zapdos", "|turn|2"]
                self.assertEqual(self.uses(selected, "Ditto", "transform"), 1)   # paid before the copy (no Pressure)
                self.assertEqual(self.uses(selected, "Ditto", "curse"), 0)
                called = [*lines, "|cant|p2a: Ditto|slp", "|move|p2a: Ditto|Sleep Talk|p2a: Ditto",
                          "|move|p2a: Ditto|Curse|p1a: Zapdos|[from] move: Sleep Talk", "|turn|2"]
                self.assertEqual(self.uses(called, "Ditto", "sleeptalk"), 0)
                self.assertEqual(self.uses(called, "Ditto", "curse"), 0)

    def test_identity_restored_on_departure(self):
        lines = [*self.ditto_into("Gengar, L80, M"), "|move|p2a: Ditto|Curse|p1a: Zapdos", "|turn|2",
                 "|switch|p2a: Snorlax|Snorlax, L79, M|100/100", "|turn|3", "|switch|p2a: Ditto|Ditto, L83|100/100",
                 "|move|p2a: Ditto|Transform|p1a: Zapdos", "|-transform|p2a: Ditto|p1a: Zapdos", "|turn|4"]
        # The second Transform is Ditto's own move again, into a Pressure foe: 1 + 2.
        self.assertEqual(self.uses(lines, "Ditto", "transform"), 3)
        self.assertEqual(self.uses(lines, "Ditto", "curse"), 0)

    TRACE = ["|start", "|switch|p1a: Porygon2|Porygon2, L84|100/100", "|switch|p2a: Absol|Absol, L84, M|100/100",
             "|-ability|p1a: Porygon2|Pressure|[from] ability: Trace|[of] p2a: Absol", "|turn|1"]

    def test_a_traced_pressure(self):
        gengar = [*self.TRACE, "|switch|p2a: Gengar|Gengar, L80, M|100/100"]
        snorlax = [*self.TRACE, "|switch|p2a: Snorlax|Snorlax, L79, M|100/100"]
        self.assertEqual(self.uses([*gengar, "|move|p2a: Gengar|Curse|p1a: Porygon2", "|turn|2"], "Gengar", "curse"), 2)
        self.assertEqual(self.uses([*snorlax, "|move|p2a: Snorlax|Curse|p2a: Snorlax", "|turn|2"], "Snorlax", "curse"), 1)
        talk = [*gengar, "|cant|p2a: Gengar|slp", "|move|p2a: Gengar|Sleep Talk|p2a: Gengar",
                "|move|p2a: Gengar|Curse|p1a: Porygon2|[from] move: Sleep Talk", "|turn|2"]
        self.assertEqual(self.uses(talk, "Gengar", "sleeptalk"), 2)
        self.assertEqual(self.uses(talk, "Gengar", "sleeptalk", revision=self.APRIL), 1)


# item 4: reachable negative-item controls. The device's snapshot rule (engine_device_negative_items.hp_line:43-44):
# HP_ACTION and HP_PRE_ITEM update the pre-item snapshot, HP_POST_ITEM keeps it, HP_UNKNOWN discards it. The host's rule
# (pokezero.belief._hp_snapshot_action) answers update / keep / discard for the same line.

DEVICE_TO_HOST = {'HP_ACTION': 'update', 'HP_PRE_ITEM': 'update', 'HP_POST_ITEM': 'keep', 'HP_UNKNOWN': 'discard'}


class NegativeItemTimingHostTests(unittest.TestCase):
    """No JAX. Each W13 HP line's device class (transition.py source) and the host's answer for the simulator's line."""

    SITES = {   # transition.py: the Curse cost (action phase), the Ingrain / Nightmare / Curse residuals
        'device_public.hp_line(_device_public,work,side,_w13_curse.cost>0,source_class=device_public.HP_ACTION)':
            'HP_ACTION',
        'device_public.hp_line(_device_public,work,side,_ingrain.amount>0,source_class=device_public.HP_PRE_ITEM)':
            'HP_PRE_ITEM',
        'device_public.hp_line(_device_public,work,side,_nightmare.amount>0,source_class=device_public.HP_POST_ITEM)':
            'HP_POST_ITEM',
        'device_public.hp_line(_device_public,work,side,_curse.amount>0,source_class=device_public.HP_POST_ITEM)':
            'HP_POST_ITEM'}

    def test_the_device_classes(self):
        source = (HERE.parent / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        for line in self.SITES:
            self.assertEqual(source.count(line), 1, line)

    def action(self, line, *, residual):
        from pokezero.belief import _hp_snapshot_action
        return _hp_snapshot_action(line, in_residual_phase=residual)

    def test_the_curse_cost_is_action_phase(self):
        """directDamage's -damage with no [from] (sim/battle.ts:2286-2288), in the action phase: update, as HP_ACTION."""
        self.assertEqual(self.action("|-damage|p2a: Gengar|50/100", residual=False), DEVICE_TO_HOST['HP_ACTION'])

    def test_nightmare_and_curse_residuals_are_post_item(self):
        """`[from] Nightmare` (10/7) and `[from] Curse` (10/8), after the 10/4 item slot: keep, as HP_POST_ITEM; with or
        without an [of] suffix (sim/battle.ts:2189-2193)."""
        for name in ("Nightmare", "Curse"):
            for line in (f"|-damage|p2a: Snorlax|240/320|[from] {name}",
                         f"|-damage|p2a: Snorlax|240/320|[from] {name}|[of] p1a: Gengar"):
                with self.subTest(line=line):
                    self.assertEqual(self.action(line, residual=True), DEVICE_TO_HOST['HP_POST_ITEM'])

    def test_ingrain_heal_is_pre_item(self):
        """A real protocol-line positive (third amendment: belief.py's tag is now `[from] Ingrain`). Ingrain's residual is
        `this.heal(pokemon.baseMaxhp / 16)` (data/moves.ts:9629-9631) with this.effect the volatile's Condition, built from
        the move as {name: 'Ingrain', ...condition} (sim/dex-conditions.ts:695-699), whose fullname is its bare name
        (sim/dex-data.ts:125); battle.heal prints `[from] ${effect.fullname}` for a non-Move effect (sim/battle.ts:
        2323-2331). So the line is `[from] Ingrain`. Its position is 10/1, before the 10/4 item slot
        (data/mods/gen4/moves.ts:699-706): update, as the device's HP_PRE_ITEM. The old spelling `[from] move: Ingrain`
        is no longer in the tuple, and the old wrong answer (discard) is asserted absent."""
        from pokezero.belief import _PRE_ITEM_SLOT_RESIDUAL_HP_TAGS
        self.assertIn("[from] Ingrain", _PRE_ITEM_SLOT_RESIDUAL_HP_TAGS)
        self.assertNotIn("[from] move: Ingrain", _PRE_ITEM_SLOT_RESIDUAL_HP_TAGS)
        self.assertIn("[from] move: Wish", _PRE_ITEM_SLOT_RESIDUAL_HP_TAGS)   # Wish keeps its prefix (gen4/moves.ts:1529)
        for line in ("|-heal|p2a: Snorlax|120/320|[from] Ingrain",
                     "|-heal|p2a: Snorlax|120/320|[from] Ingrain|[of] p2a: Snorlax"):
            with self.subTest(line=line):
                self.assertEqual(self.action(line, residual=True), DEVICE_TO_HOST['HP_PRE_ITEM'])
                self.assertNotEqual(self.action(line, residual=True), DEVICE_TO_HOST['HP_UNKNOWN'])

    def test_pre_item_ingrain_heal_then_post_item_damage_on_the_same_mon(self):
        """Regression through the real parser and belief engine: one residual phase, the SAME Pokemon, Ingrain's heal
        (10/1, pre-item) then Ghost Curse's damage (10/8, post-item; the same mon's subOrder chain, data/mods/gen4/
        moves.ts:282-286 and :699-706). The pre-item snapshot must read the post-heal HP (66/100): the heal updates it,
        the later damage keeps it. With the old tag the heal discarded the snapshot (None); a pre-item reading of the
        Curse line would give 41/100; an action-phase reading of either line would also give 41/100. |upkeep is left
        off because it clears the per-turn snapshot (test_leftovers_nonproc_soundness)."""
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.showdown import parse_showdown_replay
        lines = ["|start",
                 "|switch|p1a: Gengar|Gengar, L80, M|100/100", "|switch|p2a: Snorlax|Snorlax, L79, M|60/100",
                 "|turn|1",
                 "|move|p1a: Gengar|Curse|p2a: Snorlax", "|-start|p2a: Snorlax|Curse|[of] p1a: Gengar",
                 "|-damage|p1a: Gengar|50/100",
                 "|move|p2a: Snorlax|Ingrain|p2a: Snorlax", "|-start|p2a: Snorlax|move: Ingrain",
                 "|",                                                         # the residual marker (sim/battle.ts:2836)
                 "|-heal|p2a: Snorlax|66/100|[from] Ingrain",
                 "|-damage|p2a: Snorlax|41/100|[from] Curse|[of] p1a: Gengar"]
        engine = PublicBattleBeliefEngine.from_events(     # as BeliefPressureTargetTests.uses builds it
            parse_showdown_replay(lines, battle_id="battle-gen3randombattle-w13amend3").public_events,
            simulator_revision=BeliefPressureTargetTests.DECEMBER)
        self.assertTrue(engine._in_residual_phase, "the bare marker must have opened the residual phase")
        snapshot = {k: v for k, v in engine._hp_after_actions.items() if "snorlax" in k.lower()}
        self.assertEqual(len(snapshot), 1, engine._hp_after_actions)
        value = next(iter(snapshot.values()))
        self.assertIsNotNone(value, "the Ingrain heal discarded the snapshot (the old `[from] move: Ingrain` defect)")
        self.assertAlmostEqual(value, 66 / 100, places=6)
        # The classifier's own answers for the two lines, in the same phase.
        self.assertEqual(self.action(lines[-2], residual=True), DEVICE_TO_HOST['HP_PRE_ITEM'])
        self.assertEqual(self.action(lines[-1], residual=True), DEVICE_TO_HOST['HP_POST_ITEM'])


class PartialTrapHostTests(unittest.TestCase):
    """No JAX. Partial-trap residual damage is printed by spreadDamage's special case (sim/battle.ts:2176-2178) as
    `-damage|TARGET|HP|[from] <the trapping move's fullname>|[partiallytrapped]`; a Move's fullname is `move: <Name>`
    (sim/dex-moves.ts:480). Order 10/9 (data/mods/gen4/conditions.ts:106-114), after the 10/4 item slot: keep, in either
    phase (residual-only, so the classifier settles it without the phase)."""

    TRAPPING_MOVES = ("Wrap", "Bind", "Clamp", "Fire Spin", "Whirlpool", "Sand Tomb")

    def action(self, line, *, residual):
        from pokezero.belief import _hp_snapshot_action
        return _hp_snapshot_action(line, in_residual_phase=residual)

    def test_every_trapping_move_is_at_or_after_item(self):
        for move in self.TRAPPING_MOVES:
            line = f"|-damage|p2a: Snorlax|88/100|[from] move: {move}|[partiallytrapped]"
            for residual in (True, False):
                with self.subTest(move=move, residual=residual):
                    self.assertEqual(self.action(line, residual=residual), 'keep')

    def test_wrap_unchanged(self):
        """Wrap's answer is the same as before the field rule: keep, with or without the field (the `[from] move: Wrap`
        entry is kept)."""
        for line in ("|-damage|p2a: Snorlax|88/100|[from] move: Wrap|[partiallytrapped]",
                     "|-damage|p2a: Snorlax|88/100|[from] move: Wrap"):
            for residual in (True, False):
                with self.subTest(line=line, residual=residual):
                    self.assertEqual(self.action(line, residual=residual), 'keep')

    def test_unknown_source_still_discards(self):
        """An unknown `[from]` with no partial-trap field: discard in the residual phase, update in the action phase."""
        for line in ("|-damage|p2a: Snorlax|88/100|[from] move: Bind",                    # no field: not recognised
                     "|-damage|p2a: Snorlax|88/100|[from] SomeFutureResidual",
                     "|-damage|p2a: Snorlax|88/100|[from] partiallytrappedish"):          # not the exact field
            with self.subTest(line=line):
                self.assertEqual(self.action(line, residual=True), 'discard')
                self.assertEqual(self.action(line, residual=False), 'update')

    def test_only_a_damage_line_counts(self):
        """`-end|X|<move>|[partiallytrapped]` (data/conditions.ts:240, :246) carries the field but is not an HP line: its
        classification is the same as before the field rule (no tag matches)."""
        for line in ("|-end|p2a: Snorlax|Bind|[partiallytrapped]", "|-end|p2a: Snorlax|Bind|[partiallytrapped]|[silent]"):
            with self.subTest(line=line):
                self.assertEqual(self.action(line, residual=True), 'discard')
                self.assertEqual(self.action(line, residual=False), 'update')

    def test_leech_seed_silent_heal_untouched(self):
        """The drainer's `[silent]` heal (sim/battle.ts:2311-2313) still discards in the residual phase; the seeded mon's
        `[from] Leech Seed|[of] ...` damage still keeps."""
        self.assertEqual(self.action("|-heal|p1a: Gengar|60/100|[silent]", residual=True), 'discard')
        self.assertEqual(self.action("|-heal|p1a: Gengar|60/100|[silent]", residual=False), 'update')
        self.assertEqual(self.action("|-damage|p2a: Snorlax|88/100|[from] Leech Seed|[of] p1a: Gengar", residual=True),
                         'keep')


if __name__ == '__main__':
    unittest.main()
