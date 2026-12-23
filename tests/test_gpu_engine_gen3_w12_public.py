"""Gen 3 batch W12 public-consequence audit: Fake Out, Dream Eater, Snore, Smelling Salts, Revenge and Weather Ball on the
TRAINING path's device-public leg (transition.step_with_public and gpu_engine/engine_device_public_hooks.py), run EAGERLY
(jax.disable_jit) as tests/test_gpu_engine_gen3_w03_public.py runs it, with both observers' readouts
(engine_device_trackers.readout). States and table: tests/test_gpu_engine_gen3_w12.py's harness.

What is checked:
- the published facts for BOTH observers: the shared carry's shown percent equals the engine state's
  (engine_device_trackers._percent), and each observer's readout of the victim's HP; the move line and its PP (charged on a
  Try failure: useMove prints the move before Try, data/mods/gen3/scripts.ts:287-304); a flinched foe's move is never
  revealed (`cant|..|flinch`, no move line); Protect's block count; the abilities these moves reveal (Soundproof's
  TryHit, Liquid Ooze on a Giga Drain only: data/mods/gen4/abilities.ts:279 exempts Dream Eater);
- Smelling Salts' -curestatus (the carry's status) and its absence behind a Substitute or on a miss;
- miss / Protect / Substitute controls;
- hidden-state non-leak: worlds differing only in active_move_actions (where no Fake Out is used) publish bitwise the same
  carry, and the count never reaches either observer;
- both seat orders: the mirrored world publishes the mirrored carry (HP percent, both readouts);
- the set-posterior producers' Revenge operand `hit_by` (device_set_posterior.py:648-650 consumes it): recorded through the
  real step with the producer switched on (as tests/test_gpu_engine_gen3_w03_public.py records its operands), it holds on
  every lane where Revenge doubles (a conservative superset: a Substitute hit also sets it; the multi-hit cases are in
  tests/test_gpu_engine_gen3_int_wave3_cross.py);
- the readers' static move classes: Weather Ball and Smelling Salts are conditional-power in both readers.

W12 amendment (reviewer's verdict, section 4):
- item 1 (the `smellingsalts` id in device_set_posterior.py, src/pokezero/set_posterior.py, damage_calc.py):
  SmellingSaltsRefusalControlTests drives the actual D7 / D8 kernels (Narrowing A's reduce and law 3's law_reduce) on the
  operands both producers record from a real public step, with the stripped-move-class counterfactual showing the
  doubled hit would otherwise narrow the WRONG variant; SmellingSaltsCalculatorRefusalTests shows the calculator's
  action row and belief row valid but uncomputed, no KO in either direction, and a KO with the old misspelled set;
- item 4 (Snore's public premise): Gen 3's slp onBeforeMove prints `cant|X|slp` and THEN lets a sleepUsable move
  continue, counting skippedTime (data/mods/gen3/conditions.ts:34-38); SnoreSleepCounterPublicTests checks the device
  hooks' sleep_turns / sleep_skipped_turns against the engine's status_counter / sleep_skipped in both readouts: plain,
  called (no double count), switch refund, plain-turn reset, and the flinch / confusion self-hit interruptions (whose
  uncredited skipped turn is recorded as an open gap); ReadersAgreeOnNewPathsTests checks the newly reachable Dream
  Eater, Soundproof, flinch and paralysis-cure paths in both readouts and both seat orders.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w12 as w12  # noqa: E402
from test_gpu_engine_gen3_w12 import (  # noqa: E402
    HAS_JAX, ABILITY, ASLEEP, COUNT, EVADES, FOE, GHOST, HP, LIQUIDOOZE, NORMAL, PARALYSED, SUB, SOUNDPROOF, WEATHER,
    W_RAIN, DREAMEATER, FAKEOUT, GIGADRAIN, PROTECT, REVENGE, SLEEPTALK, SMELLINGSALTS, SNORE, SPLASH, TACKLE, WEATHERBALL,
    INNERFOCUS, PAR, SLP, SLOT, at, merge)
from _showdown_root import requires_showdown  # noqa: E402

SLEEP_KEYS = ('sleep_turns', 'sleep_skipped_turns')
CONFUSED = at('confusion_counter', (0, 0), 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w12.W12Harness):
    """The W12 harness through transition.step_with_public, eagerly (never compiled)."""

    def device(self, lanes, state=None, chance=None, **chance_kw):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes) if state is None else state.hp.shape[0]
        state = self.build(lanes) if state is None else state
        chance = self.chance(n, **chance_kw) if chance is None else chance
        with jax.disable_jit():
            init = self.t.initialize_with_public(state, self.table)
            out = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, init.trackers,
                                          chance_inputs=chance)
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
        return init, out, views

    def device_steps(self, lanes, actions):
        """Consecutive eager public steps from one authored state; `actions`: one [B,2] list (or None: slot 0) per step.
        Returns [(out, views)] per step."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        outs = []
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            state, trackers = init.state, init.trackers
            for acts in actions:
                acts = j.zeros((n, 2), j.int32) if acts is None else j.asarray(acts, j.int32)
                out = self.t.step_with_public(state, acts, self.table, trackers, chance_inputs=self.chance(n))
                self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
                views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
                outs.append((out, views))
                state, trackers = out.step.state, out.trackers
        return outs

    @staticmethod
    def a(x):
        return np.asarray(x)

    def assert_hp_published(self, out, views):
        """Both sides' shown percent follows the engine state (engine_device_trackers._percent), and the observer who does
        not own a Pokemon reads that percent."""
        from gpu_engine import engine_device_trackers as tr
        hp, mx = self.a(out.step.state.hp), self.a(out.step.state.max_hp)
        for side in range(2):
            want = self.a(tr._percent(hp[:, side, 0], mx[:, side, 0]))
            self.assertEqual(self.a(out.trackers.hp_percent)[:, side, 0].tolist(), want.tolist())
            np.testing.assert_allclose(self.a(views[1 - side].hp_fraction)[:, 0], want / 100, atol=1e-6)

    def slots(self, out, side, physical):
        """[B] (public slot, own-readout slot) of `side`'s physical Pokemon `physical`. engine_device_public_hooks.feature
        indexes mon_features by public slot (physical_to_public); the owner's readout orders its own team by own_order,
        which every install reorders to put the entrant first."""
        b = out.trackers.hp_percent.shape[0]
        physical = np.broadcast_to(np.asarray(physical), (b,))
        public = self.a(out.trackers.physical_to_public)[np.arange(b), side, physical]
        own = np.argmax(self.a(out.trackers.own_order)[:, side] == physical[:, None], axis=1)
        self.assertTrue((public >= 0).all())
        return public, own

    def sleep_counters(self, out, views, side=0, physical=0):
        """The carry's sleep_turns / sleep_skipped_turns of `side`'s physical Pokemon `physical`, asserted equal in BOTH
        readouts: the owner's own_mon_features and the other observer's mon_features."""
        b = out.trackers.hp_percent.shape[0];r = np.arange(b)
        public, own = self.slots(out, side, physical)
        got = {}
        for key in SLEEP_KEYS:
            carry = self.a(out.trackers.mon_features[key])[r, side, public]
            with self.subTest(readout='own', side=side, key=key):
                np.testing.assert_array_equal(self.a(views[side].own_mon_features[key])[r, own], carry)
            with self.subTest(readout='opponent', side=side, key=key):
                np.testing.assert_array_equal(self.a(views[1 - side].mon_features[key])[r, public], carry)
            got[key] = carry.tolist()
        return got

    def assert_readouts_agree(self, out, views):
        """Every per-Pokemon fact the two readouts share (the observer-relative damage pair aside) is read the same for
        each side's active: the owner's own_mon_features and the other observer's mon_features."""
        b = out.trackers.hp_percent.shape[0];r = np.arange(b)
        for side in range(2):
            public, own_at = self.slots(out, side, self.a(out.step.state.active)[:, side])
            own, opp = views[side].own_mon_features, views[1 - side].mon_features
            keys = (set(own) & set(opp)) - {'last_damage_taken', 'last_damage_dealt'}
            self.assertTrue(keys)
            for key in sorted(keys):
                with self.subTest(side=side, key=key):
                    np.testing.assert_array_equal(self.a(own[key])[r, own_at], self.a(opp[key])[r, public])

    def lane_carry(self, trackers, lane, n):
        import jax
        return [np.asarray(x)[lane] for x in jax.tree_util.tree_leaves(trackers) if np.ndim(x) and np.shape(x)[0] == n]


class FakeOutPublicTests(DeviceHarness, unittest.TestCase):
    def test_hit_flinch_failure_protect_miss_and_inner_focus(self):
        """0 first runMove: hit, the foe's Tackle never printed (flinch); 1 count 1: Try fails silently after the move line
        (a -hint, no -fail: data/moves.ts:5104, data/mods/gen3/scripts.ts:302-304), the foe's Tackle lands; 2 Inner Focus:
        hit and the Tackle; 3 Protect: blocked once; 4 a miss (evasion +1, roll 99)."""
        lanes = [(FAKEOUT, FOE(TACKLE)), (FAKEOUT, merge(FOE(TACKLE), COUNT(1))),
                 (FAKEOUT, merge(FOE(TACKLE), ABILITY(INNERFOCUS))), (FAKEOUT, FOE(PROTECT)),
                 (FAKEOUT, merge(FOE(TACKLE), EVADES))]
        init, out, views = self.device(lanes, accuracy=[0, 0, 0, 0, 99])
        t = out.trackers
        self.assertEqual(self.a(t.observed_moves)[:, 0, 0, 0].tolist(), [FAKEOUT] * 5)
        self.assertEqual(self.a(t.pp_used)[:, 0, 0, 0].tolist(), [1] * 5)
        self.assertEqual(self.a(t.observed_moves)[:, 1, 0, 0].tolist(), [0, TACKLE, TACKLE, PROTECT, TACKLE])
        self.assertEqual(self.a(t.public_port.blocked)[:, 0].tolist(), [0, 0, 0, 1, 0])
        self.assertEqual([bool(x < 320) for x in self.a(out.step.state.hp)[:, 1, 0]], [True, False, True, False, False])
        self.assertEqual([bool(x < 320) for x in self.a(out.step.state.hp)[:, 0, 0]], [False, True, True, False, True])
        self.assert_hp_published(out, views)
        # Inner Focus blocks the flinch silently in Gen 3 (no ability line): nothing revealed.
        self.assertFalse(self.a(t.shown_ability).any())


class DreamEaterPublicTests(DeviceHarness, unittest.TestCase):
    def test_drain_immunity_substitute_and_liquid_ooze(self):
        """User at 100 HP. 0 asleep: hit and the user's -heal [from] drain; 1 awake: -immune, nothing; 2 asleep behind a
        Substitute: -immune; 3 asleep Liquid Ooze: an ordinary drain heal, Liquid Ooze NOT revealed; 4 Giga Drain on Liquid
        Ooze (control): the drainer is damaged and Liquid Ooze is revealed."""
        user = HP(100)
        lanes = [(DREAMEATER, merge(user, ASLEEP(1))), (DREAMEATER, user), (DREAMEATER, merge(user, ASLEEP(1), SUB(80))),
                 (DREAMEATER, merge(user, ASLEEP(1), ABILITY(LIQUIDOOZE))), (GIGADRAIN, merge(user, ABILITY(LIQUIDOOZE)))]
        init, out, views = self.device(lanes)
        own = self.a(out.step.state.hp)[:, 0, 0]
        self.assertEqual([int(np.sign(x - 100)) for x in own], [1, 0, 0, 1, -1])
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0, 0, 80, 0, 0])
        self.assertEqual(self.a(out.trackers.shown_ability)[:, 1, 0].tolist(), [0, 0, 0, 0, LIQUIDOOZE])
        self.assert_hp_published(out, views)


class SnorePublicTests(DeviceHarness, unittest.TestCase):
    def test_asleep_awake_soundproof_substitute_and_miss(self):
        """0 asleep: hit; 1 awake: the move line and PP, nothing else (a false Try prints no -fail); 2 Soundproof: -immune
        [from] ability: Soundproof (revealed); 3 an 80-HP Substitute: absorbed, the Pokemon's HP unchanged; 4 a miss."""
        lanes = [(SNORE, ASLEEP()), (SNORE, {}), (SNORE, merge(ASLEEP(), ABILITY(SOUNDPROOF))),
                 (SNORE, merge(ASLEEP(), SUB(80))), (SNORE, merge(ASLEEP(), EVADES))]
        init, out, views = self.device(lanes, accuracy=[0, 0, 0, 0, 99])
        t = out.trackers
        self.assertEqual(self.a(t.observed_moves)[:, 0, 0, 0].tolist(), [SNORE] * 5)
        self.assertEqual(self.a(t.pp_used)[:, 0, 0, 0].tolist(), [1] * 5)
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist()[1:], [320] * 4)
        self.assertLess(int(self.a(out.step.state.hp)[0, 1, 0]), 320)
        self.assertLess(int(self.a(out.step.state.substitute_hp)[3, 1, 0]), 80)
        self.assertEqual(self.a(t.shown_ability)[:, 1, 0].tolist(), [0, 0, SOUNDPROOF, 0, 0])
        self.assert_hp_published(out, views)


class SnoreSleepCounterPublicTests(DeviceHarness, unittest.TestCase):
    """W12 amend item 4. The CORRECTED premise: Gen 3 prints `|cant|X|slp` BEFORE it permits a sleepUsable move
    (data/mods/gen3/conditions.ts:34 `this.add('cant', pokemon, 'slp')`, then :35-38 `if (move.sleepUsable) {
    skippedTime++; return; }`), so a Snore while asleep publishes `cant|slp` and then its move line. The device hook
    receives the step's `_sleep_eligible` (Sleep Talk | Snore): before_move counts the cant (sleep_turns +1) and marks it
    pending with sleep_usable_pending; the ORIGINAL move line moves it into sleep_skipped_turns (a called move's line does
    not); upkeep clears a still-pending cant and resets the run; a living sleeper's departure refunds the run. The engine
    keeps status_counter and sleep_skipped (sleep_talk.before_move, keyed on `_sleep_eligible`)."""

    def engine(self, out, name):
        return self.a(getattr(out.step.state, name))[:, 0, 0].tolist()

    def test_counters_match_the_engine_in_both_readouts(self):
        """0 Snore asleep (3 -> 2); 1 Sleep Talk calling Snore (one skipped turn, not two: the called line is not an
        original move); 2 Tackle asleep (a plain sleep turn); 3 Snore awake; 4 Snore with 1 turn left (wakes, no cant);
        5 Snore asleep into Soundproof (the move line still follows the cant); 6 Snore asleep and confused, no self-hit
        (confusion -activate, then the move line)."""
        lanes = [(SNORE, ASLEEP()), (SLEEPTALK, merge(ASLEEP(), SLOT(1, SNORE))), (TACKLE, ASLEEP()), (SNORE, {}),
                 (SNORE, ASLEEP(turns=1)), (SNORE, merge(ASLEEP(), ABILITY(SOUNDPROOF))), (SNORE, merge(ASLEEP(), CONFUSED))]
        init, out, views = self.device(lanes)
        self.assertEqual(self.engine(out, 'status'), [SLP, SLP, SLP, 0, 0, SLP, SLP])
        self.assertEqual(self.engine(out, 'status_counter'), [2, 2, 2, 0, 0, 2, 2])
        self.assertEqual(self.engine(out, 'sleep_skipped'), [1, 1, 0, 0, 0, 1, 1])
        got = self.sleep_counters(out, views)
        self.assertEqual(got['sleep_turns'], [1, 1, 1, 0, 0, 1, 1])
        self.assertEqual(got['sleep_skipped_turns'], self.engine(out, 'sleep_skipped'))
        # The cant and the move line are both published: the Snore is revealed on every acting lane.
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(),
                         [SNORE, SLEEPTALK, 0, SNORE, SNORE, SNORE, SNORE])

    def test_switch_refund_and_plain_turn_reset_in_both_readouts(self):
        """Three steps. Lane 0: Snore, Snore, switch out (data/mods/gen3/conditions.ts:20-23 refunds both: counter 1 ->
        3). Lane 1: Tackle, Tackle, switch (no run: no refund). Lane 2: Snore, then Tackle (slot 1: a plain sleep turn
        resets the run, :39), then switch (no refund). After the switch the sleeper keeps its public slot but moves in
        the owner's own order (sleep_counters maps both from its physical slot 0)."""
        lanes = [(SNORE, ASLEEP()), (TACKLE, ASLEEP()), (SNORE, merge(ASLEEP(), SLOT(1, TACKLE)))]
        (o1, v1), (o2, v2), (o3, v3) = self.device_steps(lanes, [None, [[0, 0], [0, 0], [1, 0]], [[4, 0]] * 3])
        self.assertEqual(self.engine(o1, 'sleep_skipped'), [1, 0, 1])
        self.assertEqual(self.sleep_counters(o1, v1), dict(sleep_turns=[1, 1, 1], sleep_skipped_turns=[1, 0, 1]))
        self.assertEqual(self.engine(o2, 'status_counter'), [1, 1, 1])
        self.assertEqual(self.engine(o2, 'sleep_skipped'), [2, 0, 0])
        self.assertEqual(self.sleep_counters(o2, v2), dict(sleep_turns=[2, 2, 2], sleep_skipped_turns=[2, 0, 0]))
        self.assertEqual(self.a(o3.step.state.active)[:, 0].tolist(), [1, 1, 1])
        self.assertEqual(self.engine(o3, 'status_counter'), [3, 1, 1])
        self.assertEqual(self.engine(o3, 'sleep_skipped'), [0, 0, 0])
        got = self.sleep_counters(o3, v3)
        self.assertEqual(got, dict(sleep_turns=[0, 2, 2], sleep_skipped_turns=[0, 0, 0]))
        # Matched: the public net attempt count equals the engine's elapsed sleep (3 - counter) on every lane.
        self.assertEqual(got['sleep_turns'], [3 - c for c in self.engine(o3, 'status_counter')])

    def interrupted(self):
        """0 Snore asleep, the foe's Fake Out (priority 1) flinches it: cant slp, cant flinch, no move line; 1 Snore
        asleep and confused, self-hit (draw 3 = 99): cant slp, -activate confusion, the self-hit, no move line; 2 Tackle
        asleep against the same Fake Out (control): sleep stops it first."""
        lanes = [(SNORE, merge(ASLEEP(), FOE(FAKEOUT))), (SNORE, merge(ASLEEP(), CONFUSED)), (TACKLE, merge(ASLEEP(), FOE(FAKEOUT)))]
        return self.device(lanes, draws=[(1, 0, 3, 99)])

    def test_flinch_and_self_hit_interruptions_publish_alike_in_both_readouts(self):
        """The engine counts the interrupted Snore turns in sleep_skipped (sleep_talk.before_move runs before flinch and
        confusion); both readouts read one carry."""
        init, out, views = self.interrupted()
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [0, 0, 0])
        self.assertTrue((self.a(out.step.state.hp)[:, 0, 0] < 320).all())
        self.assertEqual(self.engine(out, 'status_counter'), [2, 2, 2])
        self.assertEqual(self.engine(out, 'sleep_skipped'), [1, 1, 0])
        got = self.sleep_counters(out, views)
        self.assertEqual(got['sleep_turns'], [1, 1, 1])
        self.assert_readouts_agree(out, views)

    def test_interrupted_sleep_usable_turn_credits_public_skipped_time_and_refunds_on_switch(self):
        """Gen 3 increments skippedTime for a sleepUsable move BEFORE flinch (priority 8) or confusion (priority 3)
        can stop it (data/mods/gen3/conditions.ts:24-41), and the public lines prove it without revealing the move:
        an ordinary sleeping move stops at |cant|...|slp. Both device and host public readers credit
        sleep_skipped_turns == [1, 1, 0] matching the engine, keep observed_moves blank, and refund on a following
        switch-out so public net sleep_turns == 3 - engine status_counter on all three lanes."""
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.showdown import parse_showdown_replay
        init, out, views = self.interrupted()
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [0, 0, 0])
        self.assertEqual(self.engine(out, 'sleep_skipped'), [1, 1, 0])
        self.assertEqual(self.sleep_counters(out, views), dict(sleep_turns=[1, 1, 1], sleep_skipped_turns=[1, 1, 0]))
        self.assert_readouts_agree(out, views)
        # Follow with a switch-out on turn 2: lanes 0 (flinch-interrupted) and 1 (confusion-self-hit-interrupted)
        # refund their skipped turn (status_counter 2 -> 3, public sleep_turns 1 -> 0); lane 2 (ordinary sleep)
        # stays at status_counter 2, public sleep_turns 1.
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        with jax.disable_jit():
            o2 = self.t.step_with_public(
                out.step.state, j.asarray([[4, 0]] * 3, j.int32), self.table, out.trackers,
                chance_inputs=self.chance(3))
            self.assertFalse(bool(np.asarray(o2.step.invalid_actions).any()), np.asarray(o2.step.invalid_actions))
            v2 = tuple(tr.readout(o2.trackers, j.full((3,), o, j.int32)) for o in range(2))
        self.assertEqual(self.a(o2.step.state.active)[:, 0].tolist(), [1, 1, 1])
        self.assertEqual(self.engine(o2, 'status_counter'), [3, 3, 2])
        self.assertEqual(self.engine(o2, 'sleep_skipped'), [0, 0, 0])
        got2 = self.sleep_counters(o2, v2)
        self.assertEqual(got2, dict(sleep_turns=[0, 0, 1], sleep_skipped_turns=[0, 0, 0]))
        self.assertEqual(got2['sleep_turns'], [3 - c for c in self.engine(o2, 'status_counter')])
        self.assert_readouts_agree(o2, v2)
        # Host PublicBattleBeliefEngine agrees on the exact public Showdown line sequences (including non-double-counting
        # when confusion activates before an actual Snore |move| line, and switch-out refund on both interruptions).
        rev = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
        for name, mid_lines, want_skip, want_after_switch in (
            ('flinch', ['|cant|p1a: Snorlax|slp', '|cant|p1a: Snorlax|flinch'], 1, 0),
            ('confusion_self_hit', ['|cant|p1a: Snorlax|slp', '|-activate|p1a: Snorlax|confusion',
                                    '|-damage|p1a: Snorlax|85/100 slp|[from] confusion'], 1, 0),
            ('confusion_then_snore_once', ['|cant|p1a: Snorlax|slp', '|-activate|p1a: Snorlax|confusion',
                                           '|move|p1a: Snorlax|Snore|p2a: Blissey'], 1, 0),
            ('ordinary_sleep', ['|cant|p1a: Snorlax|slp'], 0, 1),
        ):
            with self.subTest(host_case=name):
                base = ['|player|p1|A|1', '|player|p2|B|2',
                        '|switch|p1a: Snorlax|Snorlax, L100|100/100', '|switch|p2a: Blissey|Blissey, L100|100/100',
                        '|-status|p1a: Snorlax|slp', '|turn|1', *mid_lines, '|upkeep', '|turn|2']
                eng = PublicBattleBeliefEngine(simulator_revision=rev)
                for ev in parse_showdown_replay(base, battle_id='w12-sleep').public_events:
                    eng.ingest_event(ev)
                lax = next(b for b in eng.snapshot().sides['p1'] if b.species == 'Snorlax')
                self.assertEqual((lax.sleep_turns, lax.sleep_skipped_turns), (1, want_skip))
                if name in ('flinch', 'confusion_self_hit'):
                    self.assertEqual(lax.move_uses, ())
                eng2 = PublicBattleBeliefEngine(simulator_revision=rev)
                for ev in parse_showdown_replay(
                    [*base, '|switch|p1a: Skarmory|Skarmory, L100|100/100'], battle_id='w12-sleep-sw'
                ).public_events:
                    eng2.ingest_event(ev)
                lax2 = next(b for b in eng2.snapshot().sides['p1'] if b.species == 'Snorlax')
                self.assertEqual((lax2.sleep_turns, lax2.sleep_skipped_turns), (want_after_switch, 0))


class ReadersAgreeOnNewPathsTests(DeviceHarness, unittest.TestCase):
    def test_dream_eater_soundproof_flinch_and_cure_publish_alike(self):
        """0 Dream Eater on a sleeper (drain heal); 1 Dream Eater on an awake foe (-immune); 2 Snore into Soundproof (the
        ability revealed); 3 Fake Out flinches the foe's Tackle (never revealed); 4 Smelling Salts cures paralysis; 5 Snore's
        own 30% flinch (secondary draw 0) stops the foe's Tackle. Both readouts agree on every shared fact, in both seat
        orders, and the mirrored world publishes the mirrored carry."""
        lanes = [(DREAMEATER, merge(HP(100), ASLEEP(1))), (DREAMEATER, HP(100)), (SNORE, merge(ASLEEP(), ABILITY(SOUNDPROOF))),
                 (FAKEOUT, FOE(TACKLE)), (SMELLINGSALTS, PARALYSED()), (SNORE, merge(ASLEEP(), FOE(TACKLE)))]
        n = len(lanes)
        state, chance = self.build(lanes), self.chance(n, secondary=[99, 99, 99, 99, 99, 0])
        init, out, views = self.device(lanes, state=state, chance=chance)
        t = out.trackers
        own = self.a(out.step.state.hp)[:, 0, 0]
        self.assertGreater(int(own[0]), 100)
        self.assertEqual((int(own[1]), int(self.a(out.step.state.hp)[1, 1, 0])), (100, 320))
        self.assertEqual(self.a(t.shown_ability)[:, 1, 0].tolist(), [0, 0, SOUNDPROOF, 0, 0, 0])
        self.assertEqual(self.a(t.observed_moves)[3:, 1, 0, 0].tolist(), [0, SPLASH, 0])
        self.assertEqual(self.a(t.status)[4, 1, 0].tolist(), 0)
        self.assert_hp_published(out, views)
        self.assert_readouts_agree(out, views)
        swap = w12.SeatOrderTests.swap
        _, mirrored, mviews = self.device(lanes, state=swap(state), chance=swap(chance))
        self.assert_readouts_agree(mirrored, mviews)
        for o in range(2):
            for key in set(views[o].own_mon_features) & set(mviews[1 - o].own_mon_features):
                with self.subTest(observer=o, key=key):
                    np.testing.assert_array_equal(self.a(mviews[1 - o].own_mon_features[key]),
                                                  self.a(views[o].own_mon_features[key]))


class SmellingSaltsPublicTests(DeviceHarness, unittest.TestCase):
    def test_cure_is_published_only_where_it_happens(self):
        """0 paralysed: hit and -curestatus|..|par; 1 paralysed behind a Substitute: no cure; 2 paralysed, a miss: no cure;
        3 Protect (an unparalysed protecting foe): blocked."""
        lanes = [(SMELLINGSALTS, PARALYSED()), (SMELLINGSALTS, merge(PARALYSED(), SUB(80))),
                 (SMELLINGSALTS, merge(PARALYSED(), EVADES)), (SMELLINGSALTS, FOE(PROTECT))]
        init, out, views = self.device(lanes, accuracy=[0, 0, 99, 0])
        self.assertEqual(self.a(init.trackers.status)[:3, 1, 0].tolist(), [PAR] * 3)
        self.assertEqual(self.a(out.trackers.status)[:, 1, 0].tolist(), [0, PAR, PAR, 0])
        self.assertEqual(self.a(out.step.state.status)[:, 1, 0].tolist(), [0, PAR, PAR, 0])
        self.assertEqual(self.a(out.trackers.public_port.blocked)[:, 0].tolist(), [0, 0, 0, 1])
        self.assert_hp_published(out, views)


class WeatherBallAndRevengePublicTests(DeviceHarness, unittest.TestCase):
    def test_weather_ball_type_and_revenge_power_reach_the_published_hp(self):
        """0 Weather Ball in rain on a Ghost: a Water hit, published; 1 Weather Ball without weather on a Ghost: -immune;
        2 Revenge after the foe's Tackle (x2); 3 Revenge after a Splash (60): lane 2's foe shows a larger loss."""
        ghost = at('types', (1, 0, 0), GHOST)
        lanes = [(WEATHERBALL, merge(WEATHER(W_RAIN), ghost)), (WEATHERBALL, ghost), (REVENGE, FOE(TACKLE)), (REVENGE, {})]
        init, out, views = self.device(lanes)
        foe = self.a(out.trackers.hp_percent)[:, 1, 0]
        self.assertLess(int(foe[0]), 100)
        self.assertEqual(int(foe[1]), 100)
        self.assertLess(int(foe[2]), int(foe[3]))
        self.assert_hp_published(out, views)


class HiddenCountTests(DeviceHarness, unittest.TestCase):
    def test_active_move_actions_is_never_published(self):
        """Worlds identical in every public fact; the twin carries other active_move_actions on both sides, where no Fake
        Out is used (Tackle, Snore, Smelling Salts, Splash). The public carry after initialization and after the step is
        bitwise the same: neither observer sees the count."""
        import jax
        lanes = [(TACKLE, {}), (SNORE, ASLEEP()), (SMELLINGSALTS, PARALYSED()), (SPLASH, FOE(TACKLE))]
        twin = [(move, merge(edits, COUNT(5), COUNT(2, 1))) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        np.testing.assert_array_equal(self.a(out_a.step.state.hp), self.a(out_b.step.state.hp))
        self.assertFalse(np.array_equal(self.a(out_a.step.state.active_move_actions), self.a(out_b.step.state.active_move_actions)))
        for label, a, b in (('initialize', init_a.trackers, init_b.trackers), ('step', out_a.trackers, out_b.trackers)):
            leaves_a, tree_a = jax.tree_util.tree_flatten(a)
            leaves_b, tree_b = jax.tree_util.tree_flatten(b)
            self.assertEqual(tree_a, tree_b)
            for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
                with self.subTest(carry=label, leaf=k):
                    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class SeatOrderPublicTests(DeviceHarness, unittest.TestCase):
    def test_mirrored_seats_publish_the_mirrored_carry(self):
        lanes = [(FAKEOUT, FOE(TACKLE)), (DREAMEATER, merge(HP(100), ASLEEP(1))), (SMELLINGSALTS, PARALYSED()),
                 (REVENGE, FOE(TACKLE)), (WEATHERBALL, WEATHER(W_RAIN)), (SNORE, merge(ASLEEP(), FOE(TACKLE)))]
        n = len(lanes)
        state, chance = self.build(lanes), self.chance(n)
        swap = w12.SeatOrderTests.swap
        _, out, views = self.device(lanes, state=state, chance=chance)
        _, mirrored, mviews = self.device(lanes, state=swap(state), chance=swap(chance))
        np.testing.assert_array_equal(np.flip(self.a(mirrored.trackers.hp_percent), axis=1), self.a(out.trackers.hp_percent))
        np.testing.assert_array_equal(np.flip(self.a(mirrored.trackers.status), axis=1), self.a(out.trackers.status))
        for o in range(2):
            np.testing.assert_allclose(self.a(mviews[1 - o].hp_fraction), self.a(views[o].hp_fraction), atol=1e-6)
            for key in ('last_damage_taken', 'last_damage_dealt'):
                np.testing.assert_allclose(self.a(mviews[1 - o].own_mon_features[key]),
                                           self.a(views[o].own_mon_features[key]), atol=1e-6)
                np.testing.assert_allclose(self.a(mviews[1 - o].mon_features[key]), self.a(views[o].mon_features[key]),
                                           atol=1e-6)


class RevengeHitByOperandTests(DeviceHarness, unittest.TestCase):
    """The existing producer call (transition.py, set_posterior_strike(..., hit_by=_sp_hit_by[rows, side])) already passes
    `hit_by`: no call-site change is needed. Recorded with the producer switched on (no belief tables needed to read it)."""

    def test_hit_by_holds_wherever_revenge_doubles(self):
        from gpu_engine import engine_device_public_hooks as hooks
        lanes = [(REVENGE, FOE(TACKLE)), (REVENGE, {}), (REVENGE, merge(FOE(TACKLE), SUB(80, 0)))]
        n = len(lanes);calls = []

        def record(c, state, side, move, caller_move, critical, hits_sub, endured, dealt, hp_before, hp_after, num, den,
                   use, *, pursuit=False, hit_by=None, hard_mask=None):
            if not pursuit:
                calls.append(tuple(np.broadcast_to(np.asarray(x), (n,)).copy() for x in (side, move, use, hit_by)))
            return c
        with mock.patch.object(hooks, 'set_posterior_enabled', lambda c: True), \
                mock.patch.object(hooks, 'set_posterior_strike', record):
            self.device(lanes)
        hit_by = np.zeros(n, bool);used = np.zeros(n, bool)
        for side, move, use, hb in calls:
            mine = use.astype(bool) & (side == 0) & (move == REVENGE)
            used |= mine;hit_by |= mine & hb.astype(bool)
        self.assertEqual(used.tolist(), [True, True, True])
        # Lane 0 doubles (HP taken): hit_by set. Lane 1 (no hit): clear. Lane 2 (Substitute hit, Revenge does NOT double):
        # set as well, so the refusal over-covers it (sound, conservative).
        self.assertEqual(hit_by.tolist(), [True, False, True])


# ------------------------------------------------------------------------------------------------ item 1: Smelling Salts

class _NoFlailDex:
    """compile_out_tables' dex: no Flail row (the authored tables carry no Flail / Reversal)."""

    @staticmethod
    def move_info(name):
        return None


def authored_posterior():
    """PosteriorTables built by the production device_set_posterior.assemble (so its move-class table, the one D7 and D8
    read, is the real one) over the W12 harness metadata, with ONE source species (row 1: engine species 1, Normal) of
    two variants holding Smelling Salts, Tackle, Splash and Revenge at level 100: variant 0 is the harness's true mon
    (HP 320, every other stat 200); variant 1 has Atk 400 and Def 100. A doubled Smelling Salts at Atk 200 against Def
    200 has the SAME base damage as an undoubled one at Atk 400 (D7: tr(tr(42*120*200)/200)/50 = tr(tr(42*60*400)/200)/50
    = 100) or against Def 100 (D8: tr(tr(42*60*200)/100)/50 = 100), so without the refusal the doubled hit fits only the
    WRONG variant 1. The authored-array shape is tests/test_gpu_engine_gen3_w03_public.py's authored_posterior."""
    from types import SimpleNamespace
    from gpu_engine import device_set_posterior as dsp
    n = 2
    arrays = dict(count=np.zeros(n, np.int32), species_types=np.zeros((n, 2), np.int32), engine_species=np.zeros(n, np.int32),
                  valid=np.zeros((n, 64), bool), participant=np.zeros((n, 64), bool), level=np.zeros((n, 64), np.int32),
                  stats=np.zeros((n, 64, 6), np.int32), ability=np.zeros((n, 64), np.int32), item=np.zeros((n, 64), np.int32),
                  moves=np.full((n, 64, 4), -1, np.int32), hp_type=np.zeros((n, 64), np.int32),
                  hp_power=np.zeros((n, 64), np.int32))
    arrays['count'][1] = 2;arrays['species_types'][1] = [NORMAL, 0];arrays['engine_species'][1] = 1
    for v, stats in enumerate(([320, 200, 200, 200, 200, 200], [320, 400, 100, 200, 200, 200])):
        arrays['valid'][1, v] = arrays['participant'][1, v] = True
        arrays['level'][1, v] = 100;arrays['stats'][1, v] = stats
        arrays['moves'][1, v] = [SMELLINGSALTS, TACKLE, SPLASH, REVENGE]
    return dsp.assemble(arrays, w12.transition_metadata(), flail=SimpleNamespace(id='flail', base_power=0),
                        source_hash='authored-w12')


class SmellingSaltsRefusalControlTests(DeviceHarness, unittest.TestCase):
    """W12 amend item 1 on the actual kernels (tests/test_gpu_engine_gen3_w03_public.py FalseSwipeRefusalControlTests'
    construction). One eager public step records the operands BOTH producers receive: Narrowing A's set_posterior_strike
    and law 3's law_strike (engine_device_public_hooks); law 3's gate is switched on only at the step's own law sites and
    Pursuit's law hard mask is stubbed. The recorded operands go through the real kernels over authored_posterior(): D7
    (device_set_posterior.strike, then reduce for Narrowing A and law_reduce for law 3) judges the attacker's set from the
    defender's exact loss; D8 (device_set_posterior_out.strike_out, then law_reduce) judges the defender's set from its
    shown percent, only from a shown 100% (engine_device_law.py).

    Lanes (side 0 attacks, side 1 Splashes): 0 Smelling Salts on a paralysed foe (x2, data/moves.ts:17021-17027, and the
    cure); 1 Tackle (the admitted control); 2 Smelling Salts on a healthy foe (60); 3 Splash (no strike)."""
    _cache = {}
    LANES = [(SMELLINGSALTS, PARALYSED()), (TACKLE, {}), (SMELLINGSALTS, {}), (SPLASH, {})]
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

    def test_the_move_class_table_holds_the_real_id(self):
        from gpu_engine import device_set_posterior as dsp
        cp = 1 << dsp.CODE['conditional-power']
        move_class = np.asarray(authored_posterior().move_class)
        self.assertTrue(int(move_class[SMELLINGSALTS]) & cp)
        self.assertFalse(int(move_class[TACKLE]) & cp)

    def test_both_producers_receive_the_same_public_operands(self):
        used, narrowing = self.side0('narrowing')
        used_law, law = self.side0('law')
        self.assertEqual(used.tolist(), [True, True, True, False])
        np.testing.assert_array_equal(used_law, used)
        for k in narrowing:
            with self.subTest(operand=k):
                np.testing.assert_array_equal(law[k], narrowing[k])
        self.assertEqual(narrowing['move'][:3].tolist(), [SMELLINGSALTS, TACKLE, SMELLINGSALTS])
        self.assertGreater(int(narrowing['dealt'][0]), int(narrowing['dealt'][2]))   # the doubled hit
        self.assertEqual(self.precondition(narrowing)[:3].tolist(), [0, 0, 0])

    def test_d7_refuses_smelling_salts_by_move_class_in_both_producers(self):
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
            defender_status=col(state('status')[:, 1, 0]), hp_before=col(got['hp_before']), observed=col(got['dealt']),
            ko=col(got['hp_after'] == 0, bool), effectiveness=col(self.effectiveness(got)),
            precondition=col(self.precondition(got)))
        result = dsp.strike(authored_posterior(), x)
        words, normal = self.both_variants(), j.ones(n, bool)
        law = jax.device_get(dsp.law_reduce(result, words, x.precondition, normal=normal))
        narrowing = jax.device_get(dsp.reduce(result, words, x.precondition, guard=True))
        cp = dsp.CODE['conditional-power']
        bits = np.asarray(result.move_bits)
        self.assertEqual(int(bits[1]), 0)
        for lane in (0, 2):
            with self.subTest(lane=lane):
                self.assertTrue(int(bits[lane]) & (1 << cp))
                self.assertEqual(int(law.reason[lane]), cp)
                self.assertFalse(bool(law.admitted[lane]));self.assertFalse(bool(law.conflict[lane]))
                self.assertEqual(int(np.asarray(law.counts)[lane].sum()), 0)
                self.assertEqual(int(narrowing.reason[lane]), cp)
                self.assertFalse(np.asarray(narrowing.fit)[lane].any())
        # The admitted control: Tackle's loss fits the true variant 0 and not the Atk-400 variant 1.
        self.assertEqual((int(law.reason[1]), bool(law.admitted[1])), (0, True))
        self.assertGreater(int(np.asarray(law.counts)[1, 0]), 0);self.assertEqual(int(np.asarray(law.counts)[1, 1]), 0)
        self.assertEqual(int(narrowing.reason[1]), 0)
        # Why the refusal matters (the pre-amend 'smellingsalt' spelling left move_bits clear): the doubled hit would be
        # admitted with the TRUE variant 0 fitting no roll and the wrong Atk-400 variant 1 fitting, in both producers.
        stripped = result._replace(move_bits=j.zeros_like(result.move_bits))
        law0 = jax.device_get(dsp.law_reduce(stripped, words, x.precondition, normal=normal))
        narrow0 = jax.device_get(dsp.reduce(stripped, words, x.precondition, guard=True))
        self.assertEqual((int(law0.reason[0]), bool(law0.admitted[0])), (0, True))
        self.assertEqual(int(np.asarray(law0.counts)[0, 0]), 0)
        self.assertGreater(int(np.asarray(law0.counts)[0, 1]), 0)
        self.assertEqual(int(narrow0.reason[0]), 0)
        self.assertTrue(np.asarray(narrow0.fit)[0].any())

    def test_d8_refuses_smelling_salts_from_a_shown_100_percent(self):
        import jax
        import jax.numpy as j
        from gpu_engine import device_set_posterior as dsp
        from gpu_engine import device_set_posterior_out as dso
        init, out, _ = self.recorded()
        used, got = self.side0('law')
        n = len(self.LANES)
        shown_before = np.asarray(init.trackers.hp_percent)[:, 1, 0]
        self.assertEqual(shown_before[:3].tolist(), [100, 100, 100])
        eligible = used & (shown_before == 100) & (got['hits_sub'] == 0)
        self.assertEqual(eligible.tolist(), [True, True, True, False])
        after = np.asarray(out.trackers.hp_percent)[:, 1, 0]
        self.assertLess(int(after[0]), int(after[2]))
        state = lambda name:np.asarray(getattr(init.state, name))[:, 0, 0]
        col = lambda v, dtype=np.int32:j.asarray(np.asarray(v, dtype))
        zeros = np.zeros(n, np.int32)
        y = dso.StrikeOutInputs(species=col(np.ones(n)), move=col(got['move']), crit=col(got['critical'], bool),
            weather=col(zeros), pursuit=col(zeros, bool), attacker_level=col(state('level')),
            attacker_stats=col(state('stats')), attacker_hp=col(state('hp')), attacker_boosts=col(np.zeros((n, 7))),
            attacker_ability=col(state('ability')), attacker_item=col(state('item')), attacker_species=col(state('species')),
            attacker_types=col(state('types')), attacker_status=col(zeros), attacker_flash_fire=col(zeros, bool),
            attacker_hp_type=col(zeros), attacker_hp_power=col(zeros), defender_boosts=col(np.zeros((n, 7))),
            defender_status=col(np.asarray(init.state.status)[:, 1, 0]), after_percent=col(after),
            effectiveness=col(self.effectiveness(got)), precondition=col(self.precondition(got)))
        result = dso.strike_out(authored_posterior(), dso.compile_out_tables(_NoFlailDex(), 400), y)
        words, normal = self.both_variants(), j.ones(n, bool)
        verdict = jax.device_get(dsp.law_reduce(result, words, y.precondition, normal=normal))
        cp = dsp.CODE['conditional-power']
        for lane in (0, 2):
            with self.subTest(lane=lane):
                self.assertTrue(int(np.asarray(result.move_bits)[lane]) & (1 << cp))
                self.assertEqual(int(verdict.reason[lane]), cp)
                self.assertFalse(bool(verdict.admitted[lane]));self.assertFalse(bool(verdict.conflict[lane]))
                self.assertEqual(int(np.asarray(verdict.counts)[lane].sum()), 0)
        # The admitted control: Tackle fits the Def-200 variant 0 and not the Def-100 variant 1.
        self.assertEqual(int(np.asarray(result.move_bits)[1]), 0)
        self.assertEqual((int(verdict.reason[1]), bool(verdict.admitted[1])), (0, True))
        self.assertGreater(int(np.asarray(verdict.counts)[1, 0]), 0);self.assertEqual(int(np.asarray(verdict.counts)[1, 1]), 0)
        # Without the move class the doubled hit would be admitted on the wrong (Def-100) variant only.
        stripped = jax.device_get(dsp.law_reduce(result._replace(move_bits=j.zeros_like(result.move_bits)), words,
                                                 y.precondition, normal=normal))
        self.assertEqual((int(stripped.reason[0]), bool(stripped.admitted[0])), (0, True))
        self.assertEqual(int(np.asarray(stripped.counts)[0, 0]), 0)
        self.assertGreater(int(np.asarray(stripped.counts)[0, 1]), 0)


@requires_showdown()
class SmellingSaltsCalculatorRefusalTests(unittest.TestCase):
    """W12 amend item 1, the calculator (tests/test_gpu_engine_gen3_w03_f2.py's fixture: own Snorlax / Raticate at 6 HP,
    opposing Linoone / Zangoose at a shown 2%, all pure Normal, so any computed Normal STAB hit KOs). With 'smellingsalts'
    in damage_calc.NOT_COMPUTED, damage_calc.computable refuses it, move_record is None, and build_tables leaves the
    action row ('move:smellingsalts') and the belief row ('belief:possible_move:smellingsalts') valid but uncomputed.
    The counterfactual restores the pre-amend set (the misspelled 'smellingsalt') and shows a KO in both directions."""
    TOKENS = ('move:smellingsalts', 'belief:possible_move:smellingsalts', 'move:tackle', 'belief:possible_move:tackle')
    ROWS = TOKENS[:2]

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_gen3_w03_f2 as f2
        from pokezero import damage_calc as dc
        from pokezero import damage_calc_extension as ext
        from test_damage_calc import dex
        cls.f2, cls.dc, cls.ext, cls.dex = f2, dc, ext, staticmethod(dex)

    def tables(self):
        tables, meta = self.dc.build_tables(self.f2.COMMON_TOKENS + self.TOKENS, self.dex())
        return tables, meta['text']

    def test_only_not_computed_refuses_it(self):
        info = self.dex().move_info('smellingsalts')
        self.assertIsNotNone(info)
        self.assertGreater(int(info.base_power), 0)
        self.assertEqual(info.gen3_category, 'Physical')
        self.assertEqual(self.dc.normalize_id(info.type), 'normal')
        self.assertNotIn('smellingsalts', self.dc.SPECIAL_MOVES)
        self.assertIn('smellingsalts', self.dc.NOT_COMPUTED)
        self.assertNotIn('smellingsalt', self.dc.NOT_COMPUTED)
        self.assertFalse(self.dc.computable('smellingsalts', self.dex()))
        self.assertIsNone(self.dc.move_record('smellingsalts', self.dex()))
        # Extension rows never compute it either (not in VERIFIED_MOVES).
        self.assertIsNone(self.ext.move_record('smellingsalts', self.dex()))

    def test_action_and_belief_rows_are_valid_but_uncomputed(self):
        tables, text = self.tables()
        row = self.f2.row_map(text)
        for token in self.ROWS:
            with self.subTest(token=token):
                r = row[token]
                self.assertTrue(tables['mv_valid'][r])
                self.assertFalse(tables['mv_computed'][r])
                self.assertEqual(int(tables['mv_bp'][r]), 0)
                self.assertEqual(int(tables['mv_type'][r]), -1)
                self.assertFalse(tables['mv_ko_n'][r])
        for token in self.TOKENS[2:]:
            with self.subTest(token=token):
                self.assertTrue(tables['mv_computed'][row[token]])

    def test_no_ko_in_either_direction(self):
        tables, text = self.tables()
        columns = self.f2.KO_COLUMNS + self.f2.MY_COMPUTED + self.f2.THEIR_COMPUTED
        for direction, moves in (('mine', dict(mine='smellingsalts')), ('theirs', dict(theirs='smellingsalts'))):
            F, _ = self.f2.v1_features(self.dc, tables, text, **moves)
            for column in columns:
                with self.subTest(direction=direction, column=column):
                    self.assertEqual(float(np.abs(F[0, :, self.dc.COL[column]]).max()), 0.0)
        # The control: Tackle in the same matchup is computed and KOs.
        F, _ = self.f2.v1_features(self.dc, tables, text, mine='tackle')
        self.assertGreater(float(F[0, self.f2.MOVE_TOKEN, self.dc.COL['A_ko1']]), 0.0)

    def test_with_the_old_misspelled_set_the_same_matchup_shows_a_ko(self):
        old = (self.dc.NOT_COMPUTED - {'smellingsalts'}) | {'smellingsalt'}
        with mock.patch.object(self.dc, 'NOT_COMPUTED', old):
            tables, text = self.tables()
            row = self.f2.row_map(text)
            for token in self.ROWS:
                self.assertTrue(tables['mv_computed'][row[token]], token)
            F, _ = self.f2.v1_features(self.dc, tables, text, mine='smellingsalts')
            self.assertGreater(float(F[0, self.f2.MOVE_TOKEN, self.dc.COL['A_ko1']]), 0.0)
            F, _ = self.f2.v1_features(self.dc, tables, text, theirs='smellingsalts')
            self.assertGreater(float(F[0, self.f2.OWN_ACTIVE_TOKEN, self.dc.COL['C_opp_ko1']]), 0.0)


class StaticMoveClassTests(unittest.TestCase):
    def test_weather_ball_is_conditional_power_in_both_readers(self):
        from gpu_engine import device_set_posterior
        from pokezero import set_posterior
        self.assertIn('weatherball', device_set_posterior.CONDITIONAL_POWER_MOVES)
        self.assertIn('weatherball', set_posterior.CONDITIONAL_POWER_MOVES)

    def test_smelling_salts_is_conditional_power_under_its_real_id(self):
        """The amended id (gated_moves.SMELLING_SALTS, data/moves.ts:17017) in both readers and the calculator, the old
        spelling nowhere; the two readers' sets stay equal. The behaviour is SmellingSaltsRefusalControlTests and
        SmellingSaltsCalculatorRefusalTests."""
        from gpu_engine import device_set_posterior
        from pokezero import damage_calc, set_posterior
        self.assertEqual(device_set_posterior.CONDITIONAL_POWER_MOVES, set_posterior.CONDITIONAL_POWER_MOVES)
        for name, members in (('device', device_set_posterior.CONDITIONAL_POWER_MOVES),
                              ('host', set_posterior.CONDITIONAL_POWER_MOVES), ('calculator', damage_calc.NOT_COMPUTED)):
            with self.subTest(reader=name):
                self.assertIn('smellingsalts', members)
                self.assertNotIn('smellingsalt', members)


class HypotheticalRootFakeOutHistoryTests(unittest.TestCase):
    """Reconstructed hypothetical worlds must bind BattleState.active_move_actions from real current-stint runMove
    history (never leaving it 0 or substituting active_turns), and map_spec must refuse non-initial roots that omit
    active_move_actions when Fake Out is in the vocabulary."""

    def test_active_move_actions_from_lines_covers_all_five_controls(self):
        from gpu_engine.v5_hypothetical_state import active_move_actions_from_lines
        lead = ['|switch|p1a: Persian|Persian, L100|100/100', '|switch|p2a: Snorlax|Snorlax, L100|100/100', '|turn|1']
        # 1. Fresh lead: 0 actions on both sides.
        self.assertEqual(active_move_actions_from_lines(lead), (0, 0))
        # 2. Prior executed action on p1, prior immobilized action (|cant|) on p2: both count 1.
        self.assertEqual(active_move_actions_from_lines([
            *lead, '|move|p1a: Persian|Tackle|p2a: Snorlax', '|cant|p2a: Snorlax|par', '|upkeep', '|turn|2'
        ]), (1, 1))
        # 3. Cancelled action (p2 fainted before moving, no |move|/|cant|; switch-time [from] Pursuit ignored): stays 0.
        self.assertEqual(active_move_actions_from_lines([
            *lead, '|move|p1a: Persian|Pursuit|p2a: Snorlax|[from] Pursuit',
            '|move|p1a: Persian|Tackle|p2a: Snorlax', '|faint|p2a: Snorlax',
            '|switch|p2a: Skarmory|Skarmory, L100|100/100', '|upkeep', '|turn|2',
            '|move|p1a: Persian|Explosion|p2a: Skarmory', '|faint|p1a: Persian', '|upkeep', '|turn|3'
        ]), (2, 0))
        # 4. Actual switch resets that side's counter to 0 while keeping the opponent's count.
        self.assertEqual(active_move_actions_from_lines([
            *lead, '|move|p1a: Persian|Tackle|p2a: Snorlax', '|move|p2a: Snorlax|Splash|p2a: Snorlax',
            '|upkeep', '|turn|2', '|switch|p1a: Ambipom|Ambipom, L100|100/100',
            '|move|p2a: Snorlax|Tackle|p1a: Ambipom', '|upkeep', '|turn|3'
        ]), (0, 2))
        # 5. Sleep Talk/Snore with confusion activation + move in the same turn counts ONCE, and [from] calls add 0.
        self.assertEqual(active_move_actions_from_lines([
            *lead, '|cant|p1a: Persian|slp', '|-activate|p1a: Persian|confusion',
            '|move|p1a: Persian|Sleep Talk|p1a: Persian',
            '|move|p1a: Persian|Tackle|p2a: Snorlax|[from] Sleep Talk',
            '|-activate|p2a: Snorlax|confusion', '|-damage|p2a: Snorlax|85/100|[from] confusion',
            '|upkeep', '|turn|2'
        ]), (1, 1))
        # 6. Switch-in -> Confuse Ray -> Lum Berry cure emits untagged |-end|...|confusion without the entrant acting:
        #    active_move_actions stays 0 so first Fake Out stays legal!
        lum_lines = [
            *lead,
            '|switch|p1a: Medicham|Medicham, L100|100/100',
            '|move|p2a: Snorlax|Confuse Ray|p1a: Medicham',
            '|-start|p1a: Medicham|confusion',
            '|-enditem|p1a: Medicham|Lum Berry',
            '|-end|p1a: Medicham|confusion',
            '|upkeep', '|turn|2',
        ]
        self.assertEqual(active_move_actions_from_lines(lum_lines), (0, 1))
        # 7. Genuine BeforeMove confusion snap-out followed by a move counts 1 via its |move| line (never 2).
        snap_lines = [
            *lead,
            '|move|p2a: Snorlax|Confuse Ray|p1a: Persian',
            '|-start|p1a: Persian|confusion',
            '|move|p1a: Persian|Tackle|p2a: Snorlax',
            '|upkeep', '|turn|2',
            '|-end|p1a: Persian|confusion',
            '|move|p1a: Persian|Tackle|p2a: Snorlax',
            '|move|p2a: Snorlax|Splash|p2a: Snorlax',
            '|upkeep', '|turn|3',
        ]
        self.assertEqual(active_move_actions_from_lines(snap_lines), (2, 2))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_map_spec_binds_or_refuses_active_move_actions_and_blocks_turn2_fake_out(self):
        from gpu_engine import transition, v5_hypothetical_state as hyp
        from pokezero.engine_world import BattleSpec, MoveSpec, PokemonSpec, SideSpec
        meta = w12.transition_metadata()
        sp = meta['vocabulary']['species'][1]
        ab = meta['vocabulary']['abilities'][1]
        mon = lambda moves: PokemonSpec(
            id=sp, level=100, types=('normal',), hp=320, maxhp=320,
            attack=200, defense=200, special_attack=200, special_defense=200, speed=200,
            moves=tuple(MoveSpec(id=m, pp=10, disabled=False) for m in moves),
            status='none', ability=ab, item='none', gender='M', base_types=('normal',),
        )
        spec = BattleSpec(
            side_one=SideSpec(active_index=0, pokemon=(mon(('fakeout', 'tackle', 'splash', 'protect')),)),
            side_two=SideSpec(active_index=0, pokemon=(mon(('splash', 'tackle', 'protect', 'snore')),)),
        )
        # Non-initial root omitting active_move_actions MUST refuse by name when Fake Out is in vocabulary.
        refused = hyp.map_spec(spec, metadata=meta, seed=1, turn=2, active_turns=(1, 1), happiness=((255,), (255,)))
        self.assertIsNone(refused.state)
        self.assertIn('active-move-actions-unavailable', refused.refusals)
        # Fresh lead (turn=1, active_turns=(0, 0)) defaults cleanly to (0, 0) and Fake Out succeeds.
        fresh = hyp.map_spec(spec, metadata=meta, seed=1, turn=1, active_turns=(0, 0), happiness=((255,), (255,)))
        self.assertEqual(fresh.refusals, ())
        self.assertEqual(np.asarray(fresh.state.active_move_actions)[0].tolist(), [0, 0])
        # Non-initial root with active_move_actions=(1, 0) (prior executed/immobilized move) blocks Fake Out;
        # active_move_actions=(0, 1) with active_turns=(1, 1) (cancelled action / switch reset) still allows Fake Out!
        used = hyp.map_spec(spec, metadata=meta, seed=1, turn=2, active_turns=(1, 1),
                            active_move_actions=(1, 0), happiness=((255,), (255,)))
        cancelled = hyp.map_spec(spec, metadata=meta, seed=1, turn=2, active_turns=(1, 1),
                                 active_move_actions=(0, 1), happiness=((255,), (255,)))
        self.assertEqual((used.refusals, cancelled.refusals), ((), ()))
        self.assertEqual(np.asarray(used.state.active_move_actions)[0].tolist(), [1, 0])
        self.assertEqual(np.asarray(cancelled.state.active_move_actions)[0].tolist(), [0, 1])
        import jax.numpy as jnp
        table = transition.tables_from_metadata(meta)
        d = np.zeros((1, 2, 12), np.int32)
        d[:, :, 1:3] = 99
        d[:, :, 4] = 15
        d[:, :, 5] = 15
        e = np.zeros((1, 2, 4), np.int32)
        e[:, :, 0] = 15
        z = jnp.zeros((1, 2), jnp.int32)
        ch = transition.ChanceInputs(
            draws=jnp.asarray(d), phazing=z, secondary=jnp.full((1, 2), 99, jnp.int32),
            sleep_talk=z, entry_ties=z, initial_tie=jnp.zeros(1, jnp.int32), effect=jnp.asarray(e),
        )
        act = jnp.asarray([[0, 0]], jnp.int32)
        out_used = transition.step_with_chance(used.state, act, table, ch).state
        out_canc = transition.step_with_chance(cancelled.state, act, table, ch).state
        self.assertEqual(int(out_used.hp[0, 1, 0]), 320)       # Fake Out failed on active_move_actions == 1
        self.assertLess(int(out_canc.hp[0, 1, 0]), 320)        # Fake Out succeeded on active_move_actions == 0
        # End-to-end Lum Berry confusion-cure counterexample: switch-in -> Confuse Ray -> Lum cure leaves
        # active_move_actions == 0 at turn 2 so first Fake Out hits.
        lum_counts = hyp.active_move_actions_from_lines([
            '|switch|p1a: Persian|Persian, L100|100/100', '|switch|p2a: Snorlax|Snorlax, L100|100/100', '|turn|1',
            '|switch|p1a: Medicham|Medicham, L100|100/100', '|move|p2a: Snorlax|Confuse Ray|p1a: Medicham',
            '|-start|p1a: Medicham|confusion', '|-enditem|p1a: Medicham|Lum Berry',
            '|-end|p1a: Medicham|confusion', '|upkeep', '|turn|2',
        ])
        self.assertEqual(lum_counts, (0, 1))
        lum_root = hyp.map_spec(spec, metadata=meta, seed=1, turn=2, active_turns=(1, 1),
                                active_move_actions=lum_counts, happiness=((255,), (255,)))
        self.assertEqual(lum_root.refusals, ())
        out_lum = transition.step_with_chance(lum_root.state, act, table, ch).state
        self.assertLess(int(out_lum.hp[0, 1, 0]), 320)         # Fake Out succeeded after Lum cure without acting


if __name__ == '__main__':
    unittest.main()
