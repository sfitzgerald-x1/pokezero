"""Gen 3 batch W03 public-consequence audit: Eruption, Water Spout, Endeavor, Super Fang and False Swipe on the TRAINING
path's device-public leg (transition.step_with_public and gpu_engine/engine_device_public_hooks.py), not the retained
lifecycle / FULL writer.

Every device run is EAGER (jax.disable_jit), as tests/test_gpu_engine_gen3_w01.py's `device` helper runs it: the public
step is never compiled here. The states and the kernel table are tests/test_gpu_engine_gen3_w03.py's (StepHarness, the
authored 320-HP level-100 lanes: every stat 200, side 0 faster at Speed 301, both sides Normal type, side 0 uses its slot-0
move, side 1 its slot-0 move (Splash unless stated); no crit (draw 15), maximum damage roll (draw 15, x100/100)).

What is checked, per move:
- the published HP facts for BOTH observers, as literal values: the shared carry's shown percent (engine_device_trackers
  ._percent: ceil(100 hp / maxhp), 99 below full), the previous-turn damage pair settled at the TURN line
  (engine_device_public_hooks.public_turn) and the observer-relative readout (engine_device_trackers.readout: the victim's
  owner reads the exact fraction, the attacker's owner the shown-percent loss);
- the successful and the failed branches (Endeavor's Try failure, a miss), Substitute, Protect (public_port.blocked), a
  type immunity, Wonder Guard (the one ability reveal these moves can cause), Endure, and a mixed move order;
- a hidden-state non-leak control: two worlds that differ only in unrevealed facts (the user's Atk/SpA, unused move slots,
  bench HP and moves) publish bitwise the same carry;
- the set-posterior strike's `endured` operand for False Swipe (the audit's finding: see the class docstring).

Simulator (Showdown 24c80eef, Gen 3 view; the literals' arithmetic):
- getDamage base tr(tr(tr(tr(2L/5+2) * BP * A) / D) / 50) sim/battle-actions.ts:1776; gen3 modifyDamage +2
  data/mods/gen3/scripts.ts:82, STAB modify(x, 1.5) :97-104, randomizer :130 (sim/battle.ts:2424-2427, roll 100 here).
  Tackle (35, Normal STAB) 46; False Swipe (40, STAB) 52, at Atk 400 103; Eruption (Fire, no STAB) at 150 BP 128, 75 BP
  65, 1 BP 2, 128 BP 109; Water Spout 117 BP 100.
- Eruption / Water Spout basePowerCallback data/moves.ts:4898-4902, :20672-20676; clampIntRange(bp, 1)
  sim/battle-actions.ts:1679.
- Endeavor damageCallback target.hp - pokemon.hp data/moves.ts:4794-4796; gen4 onTry -fail
  data/mods/gen4/moves.ts:423-428 at Try data/mods/gen3/scripts.ts:302 (before the roll :386 and TryHit/Protect :391).
- Super Fang clampIntRange(target.hp / 2, 1) data/moves.ts:18472-18474; damageCallback returns after the immunity check
  sim/battle-actions.ts:1660-1665 (no crit, no roll).
- False Swipe onDamage damage >= target.hp -> target.hp - 1 data/moves.ts:5154-5157; Endure -activate and hp - 1
  data/mods/gen4/moves.ts:434-438; a Substitute takes the hit with no Damage event data/mods/gen4/moves.ts:1309-1340
  (getDamage at :1313, capped at its HP :1319-1320); a 0 damage still prints -damage sim/battle.ts:2147-2188.
- Wonder Guard -immune [from] ability: Wonder Guard data/mods/gen4/abilities.ts:593-597 (a TryHit: after accuracy and
  Protect, data/mods/gen3/scripts.ts:386-401); a natural immunity prints a bare -immune (:398-404, no reveal).
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03 as w03  # noqa: E402
from test_gpu_engine_gen3_w03 import (  # noqa: E402
    HAS_JAX, GHOST, SPLASH, TACKLE, ERUPTION, WATERSPOUT, ENDEAVOR, SUPERFANG, FALSESWIPE, PROTECT, ENDURE, COUNTER,
    WONDERGUARD, NORMAL, hp)

# Authored foe conditions (side 1, mon 0) and the faster-Tackle mixed order.
SUB80 = {'substitute_hp': [((1, 0), 80)]}
SUB30 = {'substitute_hp': [((1, 0), 30)]}
PROTECTS = {'moves': [((1, 0, 0), PROTECT)]}
ENDURES = {'moves': [((1, 0, 0), ENDURE)]}
GHOSTLY = {'types': [((1, 0, 0), GHOST)]}
WONDER = {'ability': [((1, 0), WONDERGUARD)]}
EVADES = {'boosts': [((1, 0, 6), 1)]}       # evasion +1: an accuracy-100 move hits rolls < 75, so roll 99 misses
FAST_TACKLE = {'moves': [((1, 0, 0), TACKLE)], 'stats': [((1, 0, 5), 400)]}   # side 1 Tackles first: 46 to side 0
STRONG = {'stats': [((0, 0, 1), 400), ((0, 0, 3), 400)]}                       # side 0's Atk and SpA (hidden)


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w03.StepHarness):
    """The W03 harness, run through transition.step_with_public eagerly (never compiled)."""

    def device(self, lanes, accuracy=0):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            out = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, init.trackers,
                                          chance_inputs=self.chance(n, accuracy=accuracy))
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
        return init, out, views

    # -- readers ------------------------------------------------------------------------------------------------------
    @staticmethod
    def a(x):
        return np.asarray(x)

    def assert_victim(self, out, views, side, *, hp_after, percent, shown, exact):
        """The victim `side`'s published HP facts. shown / exact: the settled previous-turn loss (None: a lane with no
        TURN line, e.g. a KO that pauses for the replacement). Observer `side` is the victim's owner (exact), observer
        1 - side the attacker's owner (shown)."""
        owner, other = views[side], views[1 - side]
        self.assertEqual(self.a(out.step.state.hp)[:, side, 0].tolist(), hp_after)
        self.assertEqual(self.a(out.trackers.hp_percent)[:, side, 0].tolist(), percent)
        np.testing.assert_allclose(self.a(other.hp_fraction)[:, 0], np.asarray(percent, np.float64) / 100, atol=1e-6)
        settled = [i for i, v in enumerate(shown) if v is not None]
        want_shown = np.asarray([shown[i] for i in settled], np.float64)
        want_exact = np.asarray([exact[i] for i in settled], np.float64)
        # The attacker's owner: the foe's loss from shown percent points, and its own dealt column the same.
        np.testing.assert_allclose(self.a(other.mon_features['last_damage_taken'])[settled, 0], want_shown, atol=1e-6)
        np.testing.assert_allclose(self.a(other.own_mon_features['last_damage_dealt'])[settled, 0], want_shown, atol=1e-6)
        # The victim's owner: its own exact loss, and the attacker's dealt column read exactly.
        np.testing.assert_allclose(self.a(owner.own_mon_features['last_damage_taken'])[settled, 0], want_exact, atol=1e-6)
        np.testing.assert_allclose(self.a(owner.mon_features['last_damage_dealt'])[settled, 0], want_exact, atol=1e-6)

    def assert_public_controls(self, init, out, views, *, move, blocked, revealed, fainted):
        t = out.trackers
        # The move line: revealed and charged for every acting lane, the failures included (useMove prints it before
        # Try / the roll / TryHit); the three unused slots stay unrevealed.
        moves = self.a(t.observed_moves)[:, 0, 0]
        self.assertEqual(moves[:, 0].tolist(), [move] * len(moves))
        self.assertFalse(moves[:, 1:].any())
        self.assertEqual(self.a(t.pp_used)[:, 0, 0, 0].tolist(), [1] * len(moves))
        # Protect's -activate counts only after a passed roll (engine_device_public_port.protect).
        self.assertEqual(self.a(t.public_port.blocked)[:, 0].tolist(), blocked)
        self.assertEqual(self.a(views[0].stats_features['blocked_on_our_attack']).tolist(), blocked)
        # The only ability these moves reveal is a Wonder Guard block; no item is ever revealed.
        self.assertEqual(self.a(t.shown_ability)[:, 1, 0].tolist(), revealed)
        self.assertEqual(self.a(views[0].ability)[:, 0].tolist(), revealed)
        self.assertFalse(self.a(t.shown_ability)[:, 0].any())
        self.assertFalse(self.a(t.shown_item).any())
        self.assertFalse(self.a(t.shown_ability)[:, 1, 1:].any())
        self.assertEqual(self.a(views[0].fainted)[:, 0].tolist(), fainted)
        # Benches are never polled: the opponent's unrevealed members stay as initialized.
        for name in ('species', 'hp_percent', 'present'):
            np.testing.assert_array_equal(self.a(getattr(t, name))[:, :, 1:], self.a(getattr(init.trackers, name))[:, :, 1:])


class EndeavorPublicTests(DeviceHarness, unittest.TestCase):
    def test_endeavor_published_facts_both_observers(self):
        """0 user 100 vs 320: 220 dealt, the target shows 32% (data/moves.ts:4795). 1 equal HP: Try fails
        (data/mods/gen4/moves.ts:424-426): the move line and its PP, no damage, no Protect count. 2 a miss (roll 99 at
        evasion +1). 3 behind an 80-HP Substitute: the Substitute breaks, the Pokemon's HP and every damage column stay
        (data/mods/gen4/moves.ts:1313-1325). 4 Protect: blocked once. 5 a Ghost: bare -immune, nothing revealed. 6 Wonder
        Guard: blocked and revealed. 7 a FAILED Endeavor into Protect: Try precedes TryHit (data/mods/gen3/scripts.ts:302,
        :391), so Protect is not counted. 8 mixed order: side 1 Tackles first (46), then Endeavor reads the user's 274
        at execution: 320 - 274 = 46 (Try would have failed at the start of the turn)."""
        lanes = [(ENDEAVOR, hp(100, 320)), (ENDEAVOR, hp(320, 320)), (ENDEAVOR, merge(hp(100, 320), EVADES)),
                 (ENDEAVOR, merge(hp(100, 320), SUB80)), (ENDEAVOR, merge(hp(100, 320), PROTECTS)),
                 (ENDEAVOR, merge(hp(100, 320), GHOSTLY)), (ENDEAVOR, merge(hp(100, 320), WONDER)),
                 (ENDEAVOR, merge(hp(320, 100), PROTECTS)), (ENDEAVOR, FAST_TACKLE)]
        init, out, views = self.device(lanes, accuracy=[0, 0, 99, 0, 0, 0, 0, 0, 0])
        self.assert_victim(out, views, 1, hp_after=[100, 320, 320, 320, 320, 320, 320, 100, 274],
                           percent=[32, 100, 100, 100, 100, 100, 100, 32, 86],
                           shown=[.68, 0, 0, 0, 0, 0, 0, 0, .14], exact=[.6875, 0, 0, 0, 0, 0, 0, 0, .14375])
        # The user (side 0): only lane 8 took damage (Tackle 46: sim/battle-actions.ts:1776, gen3 scripts.ts:82,97-104).
        self.assert_victim(out, views, 0, hp_after=[100, 320, 100, 100, 100, 100, 100, 320, 274],
                           percent=[32, 100, 32, 32, 32, 32, 32, 100, 86],
                           shown=[0] * 8 + [.14], exact=[0] * 8 + [.14375])
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0] * 9)
        self.assert_public_controls(init, out, views, move=ENDEAVOR, blocked=[0, 0, 0, 0, 1, 0, 0, 0, 0],
                                    revealed=[0, 0, 0, 0, 0, 0, WONDERGUARD, 0, 0], fainted=[False] * 9)


class SuperFangPublicTests(DeviceHarness, unittest.TestCase):
    def test_super_fang_published_facts_both_observers(self):
        """max(1, floor(hp / 2)) (data/moves.ts:18473): 0 320 -> 160 (50%); 1 101 -> 51 (32% -> 16%); 2 1 -> 0, a KO
        (faint published; the turn pauses for the replacement, so no TURN settles the damage pair there); 3 a miss
        (roll 95, accuracy 90); 4 behind an 80-HP Substitute on a 101-HP holder: 50 to the Substitute (30 left), nothing
        to the Pokemon; 5 Protect; 6 a Ghost; 7 Wonder Guard (revealed); 8 Endure at 1 HP: damage 1 >= hp, Endure
        returns hp - 1 = 0 (data/mods/gen4/moves.ts:435-437), the target keeps 1 and nothing is lost."""
        lanes = [(SUPERFANG, hp(target=320)), (SUPERFANG, hp(target=101)), (SUPERFANG, hp(target=1)),
                 (SUPERFANG, {}), (SUPERFANG, merge(hp(target=101), SUB80)), (SUPERFANG, PROTECTS),
                 (SUPERFANG, GHOSTLY), (SUPERFANG, WONDER), (SUPERFANG, merge(hp(target=1), ENDURES))]
        init, out, views = self.device(lanes, accuracy=[0, 0, 0, 95, 0, 0, 0, 0, 0])
        self.assert_victim(out, views, 1, hp_after=[160, 51, 0, 320, 101, 320, 320, 320, 1],
                           percent=[50, 16, 0, 100, 32, 100, 100, 100, 1],
                           shown=[.5, .16, None, 0, 0, 0, 0, 0, 0], exact=[.5, .15625, None, 0, 0, 0, 0, 0, 0])
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0, 0, 0, 0, 30, 0, 0, 0, 0])
        self.assertEqual(self.a(out.step.state.pending_residual).tolist(), [False, False, True] + [False] * 6)
        self.assert_public_controls(init, out, views, move=SUPERFANG, blocked=[0, 0, 0, 0, 0, 1, 0, 0, 0],
                                    revealed=[0, 0, 0, 0, 0, 0, 0, WONDERGUARD, 0],
                                    fainted=[False, False, True] + [False] * 6)


class HpScaledPublicTests(DeviceHarness, unittest.TestCase):
    def test_eruption_and_water_spout_published_facts_both_observers(self):
        """Power floor(150 hp / maxhp), minimum 1 (data/moves.ts:4899, sim/battle-actions.ts:1679), then the ordinary
        Gen 3 formula. 0 full HP: 128 (60%); 1 user 160: 75 BP, 65 (80%); 2 user 1: 1 BP, 2 (99%); 3 Water Spout at 250:
        117 BP, 100 (69%); 4 a miss; 5 an 80-HP Substitute breaks; 6 Protect; 7 Wonder Guard (Fire is neutral on Normal:
        revealed); 8 mixed order: Tackle first (user 274), so 128 BP at execution: 109 (66%)."""
        lanes = [(ERUPTION, {}), (ERUPTION, hp(user=160)), (ERUPTION, hp(user=1)), (WATERSPOUT, hp(user=250)),
                 (ERUPTION, EVADES), (ERUPTION, SUB80), (ERUPTION, PROTECTS), (ERUPTION, WONDER),
                 (ERUPTION, FAST_TACKLE)]
        init, out, views = self.device(lanes, accuracy=[0, 0, 0, 0, 99, 0, 0, 0, 0])
        self.assert_victim(out, views, 1, hp_after=[192, 255, 318, 220, 320, 320, 320, 320, 211],
                           percent=[60, 80, 99, 69, 100, 100, 100, 100, 66],
                           shown=[.40, .20, .01, .31, 0, 0, 0, 0, .34],
                           exact=[.4, .203125, .00625, .3125, 0, 0, 0, 0, .340625])
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0] * 9)
        moves = self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist()
        self.assertEqual(moves, [ERUPTION] * 3 + [WATERSPOUT] + [ERUPTION] * 5)
        self.assertEqual(self.a(out.trackers.public_port.blocked)[:, 0].tolist(), [0] * 6 + [1, 0, 0])
        self.assertEqual(self.a(out.trackers.shown_ability)[:, 1, 0].tolist(), [0] * 7 + [WONDERGUARD, 0])
        self.assertFalse(self.a(out.trackers.shown_item).any())


class FalseSwipePublicTests(DeviceHarness, unittest.TestCase):
    def test_false_swipe_published_facts_both_observers(self):
        """data/moves.ts:5156: 0 a lethal hit on 10 HP leaves 1 (4% -> 1%, 9 lost); 1 a 1-HP target loses 0 (-damage
        with no change: nothing recorded); 2 an ordinary hit at full HP: 52 (84%); 3 Endure first leaves 1 as well;
        4 a 30-HP Substitute on a 10-HP holder breaks (no Damage event, no hp - 1 cap: the Pokemon keeps 10); 5 a Ghost;
        6 Protect; 7 a miss; 8 Wonder Guard (revealed). False Swipe never faints its target."""
        lanes = [(FALSESWIPE, hp(target=10)), (FALSESWIPE, hp(target=1)), (FALSESWIPE, {}),
                 (FALSESWIPE, merge(hp(target=10), ENDURES)), (FALSESWIPE, merge(hp(target=10), SUB30)),
                 (FALSESWIPE, merge(hp(target=10), GHOSTLY)), (FALSESWIPE, merge(hp(target=10), PROTECTS)),
                 (FALSESWIPE, merge(hp(target=10), EVADES)), (FALSESWIPE, merge(hp(target=10), WONDER))]
        init, out, views = self.device(lanes, accuracy=[0, 0, 0, 0, 0, 0, 0, 99, 0])
        self.assert_victim(out, views, 1, hp_after=[1, 1, 268, 1, 10, 10, 10, 10, 10],
                           percent=[1, 1, 84, 1, 4, 4, 4, 4, 4],
                           shown=[.03, 0, .16, .03, 0, 0, 0, 0, 0], exact=[.028125, 0, .1625, .028125, 0, 0, 0, 0, 0])
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0] * 9)
        self.assert_public_controls(init, out, views, move=FALSESWIPE, blocked=[0, 0, 0, 0, 0, 0, 1, 0, 0],
                                    revealed=[0] * 8 + [WONDERGUARD], fainted=[False] * 9)


class HiddenStateNonLeakTests(DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds, identical in every public fact, differ in what is never revealed by these lanes: the user's Atk
        and SpA (200 vs 400: Endeavor and Super Fang ignore them, sim/battle-actions.ts:1665; both False Swipes are
        capped, 52 and 103 >= 10), the user's three unused move slots, the target's unused slots, a bench member's HP
        and moves on each side. The public carry after the step (and at initialization) is bitwise the same."""
        lanes = [(ENDEAVOR, hp(100, 320)), (ENDEAVOR, hp(320, 100)), (SUPERFANG, hp(target=101)),
                 (SUPERFANG, merge(hp(target=101), SUB80)), (FALSESWIPE, hp(target=10)), (FALSESWIPE, hp(target=1)),
                 (SUPERFANG, hp(target=1)), (ENDEAVOR, merge(hp(100, 320), PROTECTS))]
        hidden = merge(STRONG, {'moves': [((0, 0, 1), TACKLE), ((0, 0, 2), PROTECT), ((0, 0, 3), COUNTER),
                                          ((1, 0, 1), TACKLE), ((1, 0, 2), COUNTER), ((1, 0, 3), ENDURE),
                                          ((1, 1, 0), TACKLE)],
                                'hp': [((1, 1), 150), ((0, 2), 200)]})
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        import jax
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        self.assertEqual(self.a(out_a.step.state.hp)[:, 1, 0].tolist(), [100, 100, 51, 101, 1, 1, 0, 320])
        np.testing.assert_array_equal(self.a(out_a.step.state.hp)[:, :, 0], self.a(out_b.step.state.hp)[:, :, 0])
        for label, a, b in (('initialize', init_a.trackers, init_b.trackers), ('step', out_a.trackers, out_b.trackers)):
            leaves_a, tree_a = jax.tree_util.tree_flatten(a)
            leaves_b, tree_b = jax.tree_util.tree_flatten(b)
            self.assertEqual(tree_a, tree_b)
            for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
                with self.subTest(carry=label, leaf=k):
                    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class FalseSwipeSetPosteriorOperandTests(DeviceHarness, unittest.TestCase):
    """AUDIT FINDING F1, applied (W03 amend). Whether a False Swipe was capped (its roll's damage >= the target's HP) is
    NOT public: Showdown prints the same `|-damage|TARGET|1/...` for a capped hit and for an ordinary hit that happens to
    leave exactly 1 HP (data/moves.ts:5156 has no message; Endure's cap prints -activate, data/mods/gen4/moves.ts:436).
    The set-posterior producers' `endured` operand (transition.py set_posterior_strike and law_strike) is therefore back
    to Endure's public cap, `enduring & (damage >= hp)`, and both readers refuse False Swipe as a static move class
    (CONDITIONAL_POWER_MOVES in src/pokezero/set_posterior.py and gpu_engine/device_set_posterior.py; the D7 / D8 kernels'
    verdicts on it are FalseSwipeRefusalControlTests below).

    The producers are switched on here by patching set_posterior_enabled and recording set_posterior_strike's operands
    (no belief tables are needed to read the operand); no production code is changed."""
    _cache = {}

    def recorded(self):
        if 'run' not in self._cache:
            from gpu_engine import engine_device_public_hooks as hooks
            lanes = [(FALSESWIPE, hp(target=53)),                          # 52 < 53: ordinary, 53 -> 1
                     (FALSESWIPE, merge(hp(target=53), STRONG)),           # 103 >= 53: capped, 53 -> 1
                     (FALSESWIPE, merge(hp(target=10), ENDURES)),          # Endure's public -activate
                     (FALSESWIPE, {}),                                     # ordinary at full HP (52)
                     (SUPERFANG, {})] + [(SPLASH, {})] * 3
            n = len(lanes);calls = []

            def record(c, state, side, move, caller_move, critical, hits_sub, endured, dealt, hp_before, hp_after, num,
                       den, use, *, pursuit=False, hit_by=None, hard_mask=None):
                if not pursuit:
                    calls.append(tuple(np.broadcast_to(np.asarray(x), (n,)).copy()
                                       for x in (side, endured, use, dealt, hp_before, hp_after)))
                return c
            with mock.patch.object(hooks, 'set_posterior_enabled', lambda c: True), \
                    mock.patch.object(hooks, 'set_posterior_strike', record):
                init, out, views = self.device(lanes)
            self._cache['run'] = (out, views, calls)
        return self._cache['run']

    def operands(self):
        out, views, calls = self.recorded()
        n = len(calls[0][0])
        endured, used, dealt = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, np.int64)
        before, after = np.zeros(n, np.int64), np.zeros(n, np.int64)
        for side, e, u, d, hb, ha in calls:
            mine = u & (side == 0)
            endured |= e & mine;used |= mine
            dealt = np.where(mine, d, dealt);before = np.where(mine, hb, before);after = np.where(mine, ha, after)
        return endured, used, dealt, before, after

    def test_the_two_false_swipe_lanes_publish_identical_facts(self):
        """Lanes 0 and 1: the same move, no crit, 53 -> 1 (17% -> 1%), 52 lost, for both observers."""
        out, views, _ = self.recorded()
        self.assert_victim(out, views, 1, hp_after=[1, 1, 1, 268, 160, 320, 320, 320],
                           percent=[1, 1, 1, 84, 50, 100, 100, 100],
                           shown=[.16, .16, .03, .16, .5, 0, 0, 0], exact=[.1625, .1625, .028125, .1625, .5, 0, 0, 0])
        endured, used, dealt, before, after = self.operands()
        self.assertEqual(used[:5].tolist(), [True] * 5)
        self.assertEqual(dealt[:5].tolist(), [52, 52, 9, 52, 160])
        self.assertEqual((before[:2].tolist(), after[:2].tolist()), ([53, 53], [1, 1]))
        # Endure's cap is public (-activate): the operand is set there, and not on an ordinary hit or Super Fang.
        self.assertEqual(endured[2:5].tolist(), [True, False, False])

    def test_the_refusal_operand_reads_only_public_facts(self):
        """FINDING F1: publicly identical lanes 0 and 1 get the same `endured` operand (False: neither printed an
        Endure -activate); only lane 2's public Endure sets it."""
        endured = self.operands()[0]
        self.assertEqual(endured[:4].tolist(), [False, False, True, False])


class _NoFlailDex:
    """compile_out_tables' dex: no Flail row (the authored tables carry no Flail / Reversal)."""

    @staticmethod
    def move_info(name):
        return None


def authored_posterior():
    """PosteriorTables built by the production device_set_posterior.assemble (so its move-class table, the one D7 and D8
    read, is the real one) over the harness metadata, with ONE source species (row 1: engine species 1, Normal) of two
    variants, both holding False Swipe, Tackle, Super Fang and Splash at level 100: variant 0 is the harness's true mon
    (HP 320, every other stat 200), variant 1 has Atk and Def 400 (the hidden-Atk world of STRONG). The authored-array
    shape is tests/test_gpu_engine_device_set_posterior.py's variant_arrays."""
    from types import SimpleNamespace
    from gpu_engine import device_set_posterior as dsp
    n = 2
    arrays = dict(count=np.zeros(n, np.int32), species_types=np.zeros((n, 2), np.int32), engine_species=np.zeros(n, np.int32),
                  valid=np.zeros((n, 64), bool), participant=np.zeros((n, 64), bool), level=np.zeros((n, 64), np.int32),
                  stats=np.zeros((n, 64, 6), np.int32), ability=np.zeros((n, 64), np.int32), item=np.zeros((n, 64), np.int32),
                  moves=np.full((n, 64, 4), -1, np.int32), hp_type=np.zeros((n, 64), np.int32),
                  hp_power=np.zeros((n, 64), np.int32))
    arrays['count'][1] = 2;arrays['species_types'][1] = [NORMAL, 0];arrays['engine_species'][1] = 1
    for v, stats in enumerate(([320, 200, 200, 200, 200, 200], [320, 400, 400, 200, 200, 200])):
        arrays['valid'][1, v] = arrays['participant'][1, v] = True
        arrays['level'][1, v] = 100;arrays['stats'][1, v] = stats
        arrays['moves'][1, v] = [FALSESWIPE, TACKLE, SUPERFANG, SPLASH]
    return dsp.assemble(arrays, w03.transition_metadata(), flail=SimpleNamespace(id='flail', base_power=0),
                        source_hash='authored')


class FalseSwipeRefusalControlTests(DeviceHarness, unittest.TestCase):
    """The reviewer's D7 / D8 refusal controls for F1, on the actual kernels.

    One eager public step records the operands BOTH producers receive: narrowing A's set_posterior_strike and law 3's
    law_strike (engine_device_public_hooks). law 3's gate (law3_enabled) is switched on only where transition.py itself
    asks it (the step's law sites), so the hooks' own law-3 work, which needs the law fold this harness does not carry,
    stays off; Pursuit's law hard mask is stubbed (no Pursuit here). The recorded operands then go through the real
    kernels over authored_posterior(): D7 (device_set_posterior.strike, then reduce for narrowing A and law_reduce for
    law 3) judges the attacker's set from the defender's exact loss; D8 (device_set_posterior_out.strike_out, then
    law_reduce) judges the defender's set from its shown percent, and engine_device_law.strike applies D8 only to a
    defender that showed 100% before the hit (engine_device_law.py:288).

    Lanes (side 0 attacks, side 1 Splashes): 0 False Swipe from 320/320 (52 -> 268, 84%); 1 Tackle from 320/320 (46 ->
    274, 86%: the admitted control); 2 False Swipe at hidden Atk 400 on 53 HP (capped, 53 -> 1); 3 False Swipe at Atk 200
    on 53 HP (ordinary, 53 -> 1); 4-7 Splash (no strike). The precondition passed to the kernels is the caller bits the
    recorded operands decide (called, hit-substitute, endure-or-focusband, no-hp-drop); the carry-only bits (transform,
    type-change, item-changed, ability-overridden) need the belief carry and are not exercised here."""
    _cache = {}
    LANES = [(FALSESWIPE, {}), (TACKLE, {}), (FALSESWIPE, merge(hp(target=53), STRONG)), (FALSESWIPE, hp(target=53))] \
        + [(SPLASH, {})] * 4
    FIELDS = ('side', 'move', 'caller_move', 'critical', 'hits_sub', 'endured', 'dealt', 'hp_before', 'hp_after', 'num',
              'den', 'use')

    def recorded(self):
        if 'run' not in self._cache:
            from gpu_engine import engine_device_public_hooks as hooks
            from gpu_engine import transition
            n = len(self.LANES);calls = {'narrowing': [], 'law': []}
            fields = lambda *xs:tuple(np.broadcast_to(np.asarray(x), (n,)).copy() for x in xs)

            def narrowing(c, state, side, move, caller_move, critical, hits_sub, endured, dealt, hp_before, hp_after, num,
                          den, use, *, pursuit=False, hit_by=None, hard_mask=None):
                if not pursuit:
                    calls['narrowing'].append(fields(side, move, caller_move, critical, hits_sub, endured, dealt, hp_before,
                                                     hp_after, num, den, use))
                return c

            def law(c, state, side, move, caller_move, critical, hits_sub, endured, dealt, hp_before, hp_after, num, den,
                    use, *, sub_before, sub_after, pursuit=False, hit_by=None, hard_mask=None, locked=None):
                if not pursuit:
                    calls['law'].append(fields(side, move, caller_move, critical, hits_sub, endured, dealt, hp_before,
                                               hp_after, num, den, use))
                return c

            def step_sites_only(c):
                return sys._getframe(1).f_globals.get('__name__') == transition.__name__
            with mock.patch.object(hooks, 'set_posterior_enabled', lambda c: True), \
                    mock.patch.object(hooks, 'set_posterior_strike', narrowing), \
                    mock.patch.object(hooks, 'law3_enabled', step_sites_only), \
                    mock.patch.object(hooks, 'law_move_hard', lambda *a, **k: None), \
                    mock.patch.object(hooks, 'law_strike', law):
                init, out, views = self.device(self.LANES)
            self._cache['run'] = (init, out, calls)
        return self._cache['run']

    def side0(self, producer):
        """Side 0's strike operands per lane from one producer's recorded calls (the acting call of each lane)."""
        _, _, calls = self.recorded()
        self.assertTrue(calls[producer], producer)
        n = len(self.LANES)
        got = {k: np.zeros(n, np.int64) for k in self.FIELDS[1:-1]}
        used = np.zeros(n, bool)
        for row in calls[producer]:
            values = dict(zip(self.FIELDS, row))
            mine = values['use'].astype(bool) & (values['side'] == 0)
            used |= mine
            for k in got:
                got[k] = np.where(mine, values[k].astype(np.int64), got[k])
        return used, got

    @staticmethod
    def precondition(got):
        from gpu_engine import device_set_posterior as dsp
        return (np.where(got['move'] != got['caller_move'], dsp.bit('called'), 0)
                | np.where(got['hits_sub'] != 0, dsp.bit('hit-substitute'), 0)
                | np.where(got['endured'] != 0, dsp.bit('endure-or-focusband'), 0)
                | np.where((got['hits_sub'] == 0) & (got['dealt'] <= 0), dsp.bit('no-hp-drop'), 0)).astype(np.int32)

    @staticmethod
    def effectiveness(got):
        return np.where(got['num'] > got['den'], 1, np.where(got['num'] < got['den'], -1, 0)).astype(np.int32)

    def both_variants(self):
        import jax.numpy as j
        return j.asarray(np.tile(np.asarray([[3, 0]], np.uint32), (len(self.LANES), 1)))   # variants 0 and 1

    def test_both_producers_receive_the_same_public_operands(self):
        used, narrowing = self.side0('narrowing')
        used_law, law = self.side0('law')
        self.assertEqual(used.tolist(), [True] * 4 + [False] * 4)
        np.testing.assert_array_equal(used_law, used)
        for k in narrowing:
            with self.subTest(operand=k):
                np.testing.assert_array_equal(law[k], narrowing[k])
        self.assertEqual(narrowing['move'][:4].tolist(), [FALSESWIPE, TACKLE, FALSESWIPE, FALSESWIPE])
        self.assertEqual(narrowing['dealt'][:4].tolist(), [52, 46, 52, 52])
        self.assertEqual(narrowing['hp_after'][:4].tolist(), [268, 274, 1, 1])
        # No Endure printed on any lane: the operand is False on the capped lane 2 as on the ordinary lane 3.
        self.assertEqual(narrowing['endured'][:4].tolist(), [0, 0, 0, 0])
        self.assertEqual(self.precondition(narrowing)[:4].tolist(), [0, 0, 0, 0])

    def test_d7_refuses_false_swipe_by_move_class_in_both_producers(self):
        import jax
        import jax.numpy as j
        from gpu_engine import device_set_posterior as dsp
        init, _, _ = self.recorded()
        _, got = self.side0('law')
        n = len(self.LANES)
        state = lambda name:np.asarray(getattr(init.state, name))
        col = lambda v, dtype=np.int32:j.asarray(np.asarray(v, dtype))
        zeros = np.zeros(n, np.int32)
        x = dsp.StrikeInputs(species=col(np.ones(n)), move=col(got['move']), crit=col(got['critical'], bool),
            weather=col(zeros), pursuit=col(zeros, bool), attacker_status=col(zeros), attacker_boosts=col(np.zeros((n, 7))),
            attacker_percent=col(np.asarray(init.trackers.hp_percent)[:, 0, 0]), attacker_flash_fire=col(zeros, bool),
            defender_stats=col(state('stats')[:, 1, 0]), defender_boosts=col(np.zeros((n, 7))),
            defender_types=col(state('types')[:, 1, 0]), defender_ability=col(state('ability')[:, 1, 0]),
            defender_item=col(state('item')[:, 1, 0]), defender_species=col(state('species')[:, 1, 0]),
            defender_status=col(zeros), hp_before=col(got['hp_before']), observed=col(got['dealt']),
            ko=col(got['hp_after'] == 0, bool), effectiveness=col(self.effectiveness(got)),
            precondition=col(self.precondition(got)))
        tables = authored_posterior()
        result = dsp.strike(tables, x)
        words, normal = self.both_variants(), j.ones(n, bool)
        law = jax.device_get(dsp.law_reduce(result, words, x.precondition, normal=normal))
        narrowing = jax.device_get(dsp.reduce(result, words, x.precondition, guard=True))
        bits = np.asarray(result.move_bits)
        cp = dsp.CODE['conditional-power']
        self.assertEqual(int(bits[1]), 0)   # Tackle: no static refusal
        for lane in (0, 2, 3):
            with self.subTest(lane=lane):
                self.assertTrue(int(bits[lane]) & (1 << cp))
                self.assertEqual(int(law.reason[lane]), cp)
                self.assertFalse(bool(law.admitted[lane]));self.assertFalse(bool(law.conflict[lane]))
                self.assertEqual(int(np.asarray(law.counts)[lane].sum()), 0)
                self.assertEqual(int(narrowing.reason[lane]), cp)
                self.assertFalse(np.asarray(narrowing.fit)[lane].any())
        # The admitted control: Tackle's 46 fits the true variant 0 and not the Atk-400 variant 1.
        self.assertEqual((int(law.reason[1]), bool(law.admitted[1])), (0, True))
        self.assertGreater(int(np.asarray(law.counts)[1, 0]), 0);self.assertEqual(int(np.asarray(law.counts)[1, 1]), 0)
        self.assertEqual(int(narrowing.reason[1]), 0)
        # Why the refusal matters: without the move class, lane 2's capped 52 (true attacker: Atk 400, variant 1) would be
        # admitted with the TRUE variant fitting 0 rolls, i.e. a false exclusion keyed on the unprinted cap.
        stripped = jax.device_get(dsp.law_reduce(result._replace(move_bits=j.zeros_like(result.move_bits)), words,
                                                 x.precondition, normal=normal))
        self.assertEqual((int(stripped.reason[2]), bool(stripped.admitted[2])), (0, True))
        self.assertGreater(int(np.asarray(stripped.counts)[2, 0]), 0)
        self.assertEqual(int(np.asarray(stripped.counts)[2, 1]), 0)

    def test_d8_refuses_false_swipe_from_a_shown_100_percent(self):
        import jax
        import jax.numpy as j
        from gpu_engine import device_set_posterior as dsp
        from gpu_engine import device_set_posterior_out as dso
        init, out, _ = self.recorded()
        used, got = self.side0('law')
        n = len(self.LANES)
        # engine_device_law.py:288: D8 is applied only where the defender showed 100% before the hit (and no Substitute).
        shown_before = np.asarray(init.trackers.hp_percent)[:, 1, 0]
        self.assertEqual(shown_before[:4].tolist(), [100, 100, 17, 17])
        eligible = used & (shown_before == 100) & (got['hits_sub'] == 0)
        self.assertEqual(eligible.tolist(), [True, True] + [False] * 6)
        after = np.asarray(out.trackers.hp_percent)[:, 1, 0]
        self.assertEqual(after[:2].tolist(), [84, 86])
        state = lambda name:np.asarray(getattr(init.state, name))[:, 0, 0]
        col = lambda v, dtype=np.int32:j.asarray(np.asarray(v, dtype))
        zeros = np.zeros(n, np.int32)
        y = dso.StrikeOutInputs(species=col(np.ones(n)), move=col(got['move']), crit=col(got['critical'], bool),
            weather=col(zeros), pursuit=col(zeros, bool), attacker_level=col(state('level')),
            attacker_stats=col(state('stats')), attacker_hp=col(state('hp')), attacker_boosts=col(np.zeros((n, 7))),
            attacker_ability=col(state('ability')), attacker_item=col(state('item')), attacker_species=col(state('species')),
            attacker_types=col(state('types')), attacker_status=col(zeros), attacker_flash_fire=col(zeros, bool),
            attacker_hp_type=col(zeros), attacker_hp_power=col(zeros), defender_boosts=col(np.zeros((n, 7))),
            defender_status=col(zeros), after_percent=col(after), effectiveness=col(self.effectiveness(got)),
            precondition=col(self.precondition(got)))
        tables = authored_posterior()
        result = dso.strike_out(tables, dso.compile_out_tables(_NoFlailDex(), 400), y)
        words, normal = self.both_variants(), j.ones(n, bool)
        verdict = jax.device_get(dsp.law_reduce(result, words, y.precondition, normal=normal))
        cp = dsp.CODE['conditional-power']
        # Lane 0: our False Swipe on a defender at a shown 100%: refused by the move class, no edit, no conflict.
        self.assertTrue(int(np.asarray(result.move_bits)[0]) & (1 << cp))
        self.assertEqual(int(verdict.reason[0]), cp)
        self.assertFalse(bool(verdict.admitted[0]));self.assertFalse(bool(verdict.conflict[0]))
        self.assertEqual(int(np.asarray(verdict.counts)[0].sum()), 0)
        # Lane 1, the admitted control: Tackle 274/320 (86%) fits the Def-200 variant 0 and not the Def-400 variant 1.
        self.assertEqual(int(np.asarray(result.move_bits)[1]), 0)
        self.assertEqual((int(verdict.reason[1]), bool(verdict.admitted[1])), (0, True))
        self.assertGreater(int(np.asarray(verdict.counts)[1, 0]), 0);self.assertEqual(int(np.asarray(verdict.counts)[1, 1]), 0)
        # Without the move class lane 0 would be admitted: the refusal, not the fit, is what stops it.
        stripped = jax.device_get(dsp.law_reduce(result._replace(move_bits=j.zeros_like(result.move_bits)), words,
                                                 y.precondition, normal=normal))
        self.assertEqual((int(stripped.reason[0]), bool(stripped.admitted[0])), (0, True))


if __name__ == '__main__':
    unittest.main()
