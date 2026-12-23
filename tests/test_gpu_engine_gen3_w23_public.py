"""Gen 3 batch W23 (A2) public consequences of Rain Dish, in both folds (wave-6 integration).

WIRE-RULINGS "W23: A2": a positive heal is a public ability reveal plus public HP ( -heal|X|hp|[from] ability: Rain Dish,
no [of]; sim/battle.ts:2329-2330), in both folds; no line and no reveal at full HP or under Air Lock / Cloud Nine; a
copied ability keeps its Trace attribution (never inferred as the original set ability).

1. The device fold (the training path): transition.step_with_public and gpu_engine/engine_device_public_hooks.py. The
   Rain Dish site calls device_public.reveal_ability and device_public.hp_line(..., HP_PRE_ITEM) on the positive-heal
   mask only; reveal_ability writes the original ability only where no borrowed (Traced) ability is recorded. Every device
   run is EAGER (jax.disable_jit), as the W13 public tests run it. States and table are
   tests/test_gpu_engine_gen3_w23.py's.
2. The host fold: pokezero.belief from protocol lines (no JAX). A -heal's [from] ability tag names the healed mon
   (belief.py _confirmed_ability_from_event); a running borrowed ability is never pinned on the set
   (belief.py _record_raw_ability_reveal); the tag is pre-item (belief.py _PRE_ITEM_SLOT_RESIDUAL_HP_TAGS).
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w23 as w23  # noqa: E402
from test_gpu_engine_gen3_w23 import (  # noqa: E402
    HAS_JAX, SPLASH, RAINDISH, THICKFAT, AIRLOCK, CLOUDNINE, RAIN, HOLDER, HP, ABILITY, WEATHER, merge)


def percent(hp, max_hp=320):
    """engine_device_trackers._percent: ceil(100 hp / maxhp), 99 below full."""
    value = math.ceil(100 * hp / max_hp)
    return 99 if value == 100 and hp < max_hp else value


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w23.StepHarness):
    def device(self, lanes, prepare=None):
        """One request (both Splash). prepare(init) -> trackers lets a test author a public fact on the initialized carry
        (the Trace attribution lane); the step then runs on that carry."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            trackers = init.trackers if prepare is None else prepare(init)
            out = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, trackers,
                                          chance_inputs=self.chance(n))
            self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        return init, out, views

    @staticmethod
    def a(x):
        return np.asarray(x)

    def slot(self, trackers, side, physical=0):
        rows = np.arange(len(self.a(trackers.error)))
        return self.a(trackers.physical_to_public)[rows, side, physical]

    def carry(self, out, name, side):
        """[B] the carry's per-mon ability fact `name` for side `side`'s lead, at its public slot."""
        rows = np.arange(len(self.a(out.trackers.error)))
        return self.a(getattr(out.trackers, name))[rows, side, self.slot(out.trackers, side)].tolist()

    def foe_view(self, out, views, side, name):
        """[B] the OTHER observer's readout of `name` for side `side`'s active (public-slot coordinates)."""
        view = views[1 - side]
        rows = np.arange(len(self.a(view.active)))
        at = self.a(view.active).argmax(axis=1)
        np.testing.assert_array_equal(at, self.slot(out.trackers, side))
        return self.a(getattr(view, name))[rows, at].tolist()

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


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceRevealTests(DeviceHarness, unittest.TestCase):
    def test_reveal_and_hp_on_a_positive_heal_only(self):
        """Side 0's holder. 0 rain at 100: reveal (shown and original Rain Dish, the foe observer reads it) and the public
        HP after +20. 1 rain at full HP: no line, nothing revealed. 2 no weather. 3 rain under the foe's Air Lock, 4 Cloud
        Nine. 5 rain at 315: the capped +5 is still a line and a reveal."""
        lanes = [(SPLASH, merge(HOLDER, WEATHER(RAIN))), (SPLASH, merge(ABILITY(0, RAINDISH), WEATHER(RAIN))),
                 (SPLASH, HOLDER), (SPLASH, merge(HOLDER, ABILITY(1, AIRLOCK), WEATHER(RAIN))),
                 (SPLASH, merge(HOLDER, ABILITY(1, CLOUDNINE), WEATHER(RAIN))),
                 (SPLASH, merge(ABILITY(0, RAINDISH), HP(0, 315), WEATHER(RAIN)))]
        init, out, views = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [120, 320, 100, 100, 100, 320])
        revealed = [RAINDISH, 0, 0, 0, 0, RAINDISH]
        # Nothing about side 0's ability was public before the step.
        rows = np.arange(len(lanes))
        self.assertEqual(self.a(init.trackers.original_ability)[rows, 0, self.slot(init.trackers, 0)].tolist(), [0] * 6)
        self.assertEqual(self.carry(out, 'shown_ability', 0), revealed)
        self.assertEqual(self.carry(out, 'original_ability', 0), revealed)
        self.assertEqual(self.foe_view(out, views, 0, 'ability'), revealed)
        self.assertEqual(self.public_hp(out, 0), [percent(120), 100, percent(100), percent(100), percent(100), 100])
        # The holder's own side never names Rain Dish on the foe.
        self.assertNotIn(RAINDISH, self.carry(out, 'original_ability', 1))

    def test_a_side_one_holder(self):
        """The mirror seat: side 1's holder at 100 heals and is revealed to observer 0; Splash on both sides."""
        lanes = [(SPLASH, merge(ABILITY(1, RAINDISH), HP(1, 100), WEATHER(RAIN))),
                 (SPLASH, merge(ABILITY(1, RAINDISH), HP(1, 100)))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [120, 100])
        self.assertEqual(self.carry(out, 'original_ability', 1), [RAINDISH, 0])
        self.assertEqual(self.foe_view(out, views, 1, 'ability'), [RAINDISH, 0])
        self.assertEqual(self.public_hp(out, 1), [percent(120), percent(100)])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceTraceAttributionTests(DeviceHarness, unittest.TestCase):
    def test_a_borrowed_rain_dish_is_never_the_original(self):
        """Lanes 0 and 1: side 0 runs Rain Dish at 100 in rain (set ability Thick Fat). Lane 0's carry records it as a
        BORROWED (Traced) ability before the step, as engine_device_public_hooks.entry_trace writes it; lane 1 does not.
        The heal's reveal writes the shown ability on both, the original ability only on lane 1; the borrowed record and
        the foe observer's traced column keep lane 0's attribution."""
        # The set ability Thick Fat is authored explicitly: build() copies the current ability into base_ability unless a
        # BASE_ABILITY edit follows (tests/test_gpu_engine_gen3_w23.py StepHarness.build), as in
        # RainDishHealTests.test_current_ability_not_the_set_ability.
        lanes = [(SPLASH, merge(HOLDER, w23.BASE_ABILITY(0, THICKFAT), WEATHER(RAIN)))] * 2

        def prepare(init):
            t = init.trackers
            slot = int(self.slot(t, 0)[0])
            return t._replace(borrowed_ability=t.borrowed_ability.at[0, 0, slot].set(RAINDISH))
        _, out, views = self.device(lanes, prepare)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [120, 120])
        self.assertEqual(self.a(out.step.state.base_ability)[:, 0, 0].tolist(), [THICKFAT, THICKFAT])
        self.assertEqual(self.carry(out, 'shown_ability', 0), [RAINDISH, RAINDISH])
        self.assertEqual(self.carry(out, 'original_ability', 0), [0, RAINDISH])
        self.assertEqual(self.carry(out, 'borrowed_ability', 0), [RAINDISH, 0])
        self.assertEqual(self.foe_view(out, views, 0, 'ability'), [0, RAINDISH])
        self.assertEqual(self.foe_view(out, views, 0, 'borrowed_ability'), [RAINDISH, 0])

    def test_the_hook_itself(self):
        """engine_device_public_hooks.reveal_ability, the call the Rain Dish site makes: with a borrowed record the
        original stays unknown; without one it is pinned; a False mask writes nothing."""
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h
        from gpu_engine.state import empty_state
        # tests/test_gpu_engine_gen3_w13_public.py's _hook_state (level 80, 200/200 HP, species 1-12), side 0's lead
        # running Rain Dish.
        s = empty_state(3);shape = (3, 2, 6)
        s = s._replace(species=j.broadcast_to(j.arange(1, 13, dtype=j.int32).reshape(1, 2, 6), shape),
                       level=j.full(shape, 80, j.int32), gender=j.ones(shape, j.int32), hp=j.full(shape, 200, j.int32),
                       max_hp=j.full(shape, 200, j.int32), done=j.zeros(3, bool),
                       ability=s.ability.at[:, 0, 0].set(RAINDISH))
        c = h.initialize(s)
        slot = int(np.asarray(c.trackers.physical_to_public)[0, 0, 0])
        c = c._replace(trackers=c.trackers._replace(borrowed_ability=c.trackers.borrowed_ability.at[0, 0, slot].set(RAINDISH)))
        c = h.reveal_ability(c, s, 0, j.array([True, True, False]))
        rows = np.arange(3)
        slots = np.asarray(c.trackers.physical_to_public)[rows, 0, 0]
        self.assertEqual(np.asarray(c.trackers.shown_ability)[rows, 0, slots].tolist(), [RAINDISH, RAINDISH, 0])
        self.assertEqual(np.asarray(c.trackers.original_ability)[rows, 0, slots].tolist(), [0, RAINDISH, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHiddenStateTests(DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds identical in every public fact (the reveal lanes above) differ in a bench member's HP and an unused
        move slot on each side: the carry is bitwise the same at initialization and after the step."""
        lanes = [(SPLASH, merge(HOLDER, WEATHER(RAIN))), (SPLASH, merge(ABILITY(0, RAINDISH), WEATHER(RAIN))),
                 (SPLASH, merge(HOLDER, ABILITY(1, AIRLOCK), WEATHER(RAIN)))]
        hidden = {'hp': [((1, 1), 150), ((0, 2), 200)], 'moves': [((0, 0, 2), w23.TACKLE), ((1, 0, 1), w23.TACKLE)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


# ---------------------------------------------------------------------------------------------------------------------
# The host fold (no JAX).

def _engine(lines):
    from pokezero.belief import PublicBattleBeliefEngine
    from pokezero.showdown import parse_showdown_replay
    return PublicBattleBeliefEngine.from_events(
        parse_showdown_replay(lines, battle_id="battle-gen3randombattle-w23").public_events)


def _belief(engine, slot, species):
    for mon in engine.snapshot().side(slot):
        if mon.species.lower().startswith(species.lower()):
            return mon
    raise AssertionError(f"no {species} on {slot}")


RAIN_TURN = ["|move|p1a: Jirachi|Rain Dance|p1a: Jirachi", "|-weather|RainDance", "|", "|-weather|RainDance|[upkeep]"]


class HostFoldTests(unittest.TestCase):
    OPENING = ["|start", "|switch|p1a: Jirachi|Jirachi, L84|100/100", "|switch|p2a: Ludicolo|Ludicolo, L84, M|50/100",
               "|turn|1"]

    def test_the_heal_line_reveals_rain_dish(self):
        engine = _engine([*self.OPENING, *RAIN_TURN, "|-heal|p2a: Ludicolo|56/100|[from] ability: Rain Dish", "|upkeep",
                          "|turn|2"])
        self.assertEqual(_belief(engine, "p2", "Ludicolo").revealed_ability, "Rain Dish")
        self.assertNotEqual(_belief(engine, "p1", "Jirachi").revealed_ability, "Rain Dish")

    def test_no_line_no_reveal(self):
        """Full HP, no rain or a suppressor: the simulator prints nothing, so nothing is revealed."""
        engine = _engine([*self.OPENING, *RAIN_TURN, "|upkeep", "|turn|2"])
        self.assertIsNone(_belief(engine, "p2", "Ludicolo").revealed_ability)

    def test_a_traced_rain_dish_stays_off_the_tracers_set(self):
        """Porygon2 Traces Ludicolo's Rain Dish; its later heal names the copy: Porygon2's set ability stays unknown and the
        running copy is recorded; the Trace line reveals Ludicolo's own Rain Dish."""
        lines = ["|start", "|switch|p1a: Ludicolo|Ludicolo, L84, M|100/100", "|switch|p2a: Porygon2|Porygon2, L80|50/100",
                 "|-ability|p2a: Porygon2|Rain Dish|Trace|[from] ability: Trace|[of] p1a: Ludicolo", "|turn|1",
                 "|move|p1a: Ludicolo|Rain Dance|p1a: Ludicolo", "|-weather|RainDance", "|",
                 "|-weather|RainDance|[upkeep]", "|-heal|p2a: Porygon2|56/100|[from] ability: Rain Dish", "|upkeep",
                 "|turn|2"]
        engine = _engine(lines)
        porygon = _belief(engine, "p2", "Porygon2")
        self.assertIsNone(porygon.revealed_ability)
        self.assertEqual(engine._running_ability[porygon.key].lower().replace(" ", ""), "raindish")
        self.assertEqual((_belief(engine, "p1", "Ludicolo").revealed_ability or "").lower().replace(" ", ""), "raindish")

    def test_the_tag_is_pre_item(self):
        """Rain Dish 10/3 precedes the holder's 10/4 item slot (WIRE-RULINGS X12); the device leg passes HP_PRE_ITEM."""
        from pokezero.belief import _PRE_ITEM_SLOT_RESIDUAL_HP_TAGS
        self.assertIn("[from] ability: Rain Dish", _PRE_ITEM_SLOT_RESIDUAL_HP_TAGS)


if __name__ == '__main__':
    unittest.main()
