"""Gen 3 batch W08 (M07: Future Sight, Doom Desire) public-consequence audit on the TRAINING path's device-public leg
(transition.step_with_public and gpu_engine/engine_device_public_hooks.py), run EAGERLY (jax.disable_jit) as
tests/test_gpu_engine_gen3_w03_public.py runs it, plus the Python set-posterior reader's window rule.

States and table: tests/test_gpu_engine_gen3_w08.py's harness (the W03 authored 320-HP level-100 lanes, side 0 faster at
Speed 301, both Splash unless stated) with a due futuremove slot written directly (counter 1, stored damage 69 for Future
Sight, 102 for Doom Desire) and an explicit delayed_accuracy column.

What is checked:
- the published HP facts for BOTH observers' readouts at impact: the victim's engine HP, the shared carry's shown percent
  (ceil(100 hp / maxhp): 251/320 -> 79, 218/320 -> 69) and the other observer's hp_fraction; a miss and a Substitute hit
  publish no HP change (nothing spills, X23); both seat orders (a slot on either side, either side faster);
- hidden-state non-leak: worlds differing only in unrevealed facts (the source's SpA, the target's SpD and Def, unused move
  slots, a bench member's HP) publish bitwise the same carry, because the impact deals the STORED damage;
- the set-posterior readers: the impact never becomes a strike. The device reader is reached only through the move-site
  strike hooks (set_posterior_strike / law_strike), which the order-11 pass never calls; the Python reader closes a move's
  window at |-end|...|move: Future Sight (src/pokezero/set_posterior.py:448-449), so the impact's -damage is attributed to
  no move; and both readers refuse futuresight / doomdesire statically as conditional-power moves.

Verdict W08 AMEND additions:
- item evidence with REAL device belief tables (the hard-mask layout of tests/test_gpu_engine_device_negative_items.py's
  fixture over this harness's species ids): the delayed hit never excludes Leftovers; an action-phase hit on a
  non-holder does (the positive control that the exclusion machinery runs in this harness);
- the Forecast fold sits at the queued delayed KO's actual faint resolution, not at the hit.

Not published by the device (the audit's open hooks): the use-time |-start|SOURCE|Future Sight, the busy slot's |-fail|,
the impact's |-end|TARGET|move: Future Sight and a hit-time |-miss|SOURCE|TARGET. The public countdown belongs to E5. These
tests do not assert their absence, so a later hook does not break them.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03_public as w03p  # noqa: E402
import test_gpu_engine_gen3_w08 as w08  # noqa: E402
from test_gpu_engine_gen3_w03 import HAS_JAX, SPLASH, TACKLE, PROTECT  # noqa: E402
from test_gpu_engine_gen3_w08 import DOOMDESIRE, DD_DAMAGE, SUB, merge, slot  # noqa: E402


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w03p.DeviceHarness):
    """The W03 public harness over the W08 table; self.delayed is the [n, 2] delayed_accuracy for the next device run."""
    delayed = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(w08.transition_metadata())

    def chance(self, n, accuracy=0, crit=15, roll=15):
        import jax.numpy as j
        base = super().chance(n, accuracy=accuracy, crit=crit, roll=roll)
        d = np.zeros((n, 2), np.int32) if self.delayed is None else np.asarray(self.delayed, np.int32)
        return base._replace(delayed_accuracy=j.asarray(d))

    def device_run(self, lanes, delayed):
        self.delayed = delayed
        return self.device(lanes)

    def lane_carry(self, trackers, lane, n):
        import jax
        return [np.asarray(x)[lane] for x in jax.tree_util.tree_leaves(trackers) if np.ndim(x) and np.shape(x)[0] == n]

    def published(self, out, views, side, *, hp_after, percent):
        """The victim `side`'s engine HP, the shared shown percent and the other observer's readout of it."""
        self.assertEqual(self.a(out.step.state.hp)[:, side, 0].tolist(), hp_after)
        self.assertEqual(self.a(out.trackers.hp_percent)[:, side, 0].tolist(), percent)
        np.testing.assert_allclose(self.a(views[1 - side].hp_fraction)[:, 0], np.asarray(percent, np.float64) / 100,
                                   atol=1e-6)


class ImpactPublicTests(DeviceHarness, unittest.TestCase):
    """Lanes: 0 Future Sight hit (251, 79%); 1 a miss (delayed 95 >= 90); 2 an 80-HP Substitute takes it (11 left);
    3 a 50-HP Substitute breaks, nothing spills; 4 Doom Desire (218, 69%); 5 a slot on side 0 (source side 1) hits side 0;
    6 side 1 faster (Speed 400) with its slot hit; 7 a Protect user is hit anyway."""
    LANES = [(SPLASH, slot(1)), (SPLASH, slot(1)), (SPLASH, merge(slot(1), SUB(80))), (SPLASH, merge(slot(1), SUB(50))),
             (SPLASH, slot(1, DOOMDESIRE, DD_DAMAGE)), (SPLASH, slot(0)),
             (SPLASH, merge(slot(1), {'stats': [((1, 0, 5), 400)]})),
             (SPLASH, merge(slot(1), {'moves': [((1, 0, 0), PROTECT)]}))]
    DELAYED = [[0, 0], [0, 95], [0, 0], [0, 0], [0, 0], [0, 99], [0, 0], [0, 0]]

    def test_published_hp_both_observers_both_seat_orders(self):
        init, out, views = self.device_run(self.LANES, self.DELAYED)
        self.published(out, views, 1, hp_after=[251, 320, 320, 320, 218, 320, 251, 251],
                       percent=[79, 100, 100, 100, 69, 100, 79, 79])
        self.published(out, views, 0, hp_after=[320] * 5 + [251, 320, 320], percent=[100] * 5 + [79, 100, 100])
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0, 0, 11, 0, 0, 0, 0, 0])
        self.assertEqual(self.a(out.step.state.future_counter).tolist(), [[0, 0]] * 8)
        # The shared carry differs between a hit and a miss (the public HP moved), and side 0's readout of the foe too.
        n = len(self.LANES)
        hit, miss = self.lane_carry(out.trackers, 0, n), self.lane_carry(out.trackers, 1, n)
        self.assertTrue(any(not np.array_equal(x, y) for x, y in zip(hit, miss)))
        self.assertNotEqual(self.a(views[0].hp_fraction)[0, 0], self.a(views[0].hp_fraction)[1, 0])

    def test_a_substitute_hit_publishes_no_pokemon_hp(self):
        """X23 on the public leg: lanes 2 and 3 keep the Pokemon's published 100% (nothing spills to its HP)."""
        _, out, _ = self.device_run(self.LANES, self.DELAYED)
        self.assertEqual(self.a(out.trackers.hp_percent)[[2, 3], 1, 0].tolist(), [100, 100])


class HiddenStateNonLeakTests(DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds identical in every public fact; the twin changes the source's SpA (400), the target's SpD and Def
        (400), unused move slots and a bench member's HP. The impact deals the stored damage and reads none of them, so
        the public carry (initialization and step) is bitwise the same."""
        import jax
        lanes = [(SPLASH, slot(1)), (SPLASH, merge(slot(1), SUB(80))), (SPLASH, slot(1, DOOMDESIRE, DD_DAMAGE)),
                 (SPLASH, slot(0)), (SPLASH, slot(1))]
        delayed = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 99]]
        hidden = {'stats': [((0, 0, 3), 400), ((1, 0, 4), 400), ((1, 0, 2), 400)],
                  'moves': [((0, 0, 1), TACKLE), ((1, 0, 1), TACKLE), ((1, 1, 0), TACKLE)],
                  'hp': [((1, 1), 150), ((0, 2), 200)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device_run(lanes, delayed)
        init_b, out_b, _ = self.device_run(twin, delayed)
        self.assertEqual(self.a(out_a.step.state.hp)[:, 1, 0].tolist(), [251, 320, 218, 320, 320])
        np.testing.assert_array_equal(self.a(out_a.step.state.hp)[:, :, 0], self.a(out_b.step.state.hp)[:, :, 0])
        for label, a, b in (('initialize', init_a.trackers, init_b.trackers), ('step', out_a.trackers, out_b.trackers)):
            leaves_a, tree_a = jax.tree_util.tree_flatten(a)
            leaves_b, tree_b = jax.tree_util.tree_flatten(b)
            self.assertEqual(tree_a, tree_b)
            for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
                with self.subTest(carry=label, leaf=k):
                    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class NegativeItemTimingTests(DeviceHarness, unittest.TestCase):
    """Verdict W08 correction 1. The delayed -damage is an untagged residual-phase HP line printed AFTER the holder's
    order-10 item slot. The host reader discards the pre-item snapshot for it (src/pokezero/belief.py:2677-2688: residual
    phase, unrecognized source -> _HP_SNAPSHOT_DISCARD), and the device must match (HP_UNKNOWN ->
    engine_device_negative_items.hp_line's discard). With HP_ACTION the post-impact percent became a "known pre-slot"
    snapshot below 100, and the upkeep's absence rule (known & percent < 100 & no Leftovers heal) ruled out a TRUE
    Leftovers holder that was at full HP at its slot.

    The negative-item carry is shared public evidence (one per battle, not per observer); the upkeep input is captured
    by spying engine_device_negative_items.upkeep, which turn_end calls once with the step's carry before it expires.
    Lanes: 0 a true Leftovers holder at full HP at its slot, then the impact (251, 79%); 1 the same without Leftovers;
    2 an impact that leaves the rounded percent unchanged (300/320 shows 94; stored damage 1 -> 299/320 still shows 94;
    engine_device_trackers._percent), whose literal HP line must still discard (no Leftovers here: a 300-HP Leftovers
    holder would heal and reveal at its slot); 3 the other seat: side 0's Leftovers holder takes side 1's Future Sight;
    4 control, a Leftovers holder and no slot."""
    LEFT = lambda self, side: {'item': [((side, 0), w08.LEFTOVERS)]}

    def lanes(self):
        return [(SPLASH, merge(slot(1), self.LEFT(1))), (SPLASH, slot(1)),
                (SPLASH, merge(slot(1, damage=1), {'hp': [((1, 0), 300)]})),
                (SPLASH, merge(slot(0), self.LEFT(0))), (SPLASH, self.LEFT(1))]

    def run_with_spy(self):
        from unittest import mock
        from gpu_engine import engine_device_negative_items as negative_items
        original = negative_items.upkeep
        seen = []

        def spy(trackers, *args, **kw):
            carry = trackers.negative_items
            seen.append((np.asarray(carry.known).copy(), np.asarray(carry.percent).copy()))
            return original(trackers, *args, **kw)

        with mock.patch.object(negative_items, 'upkeep', spy):
            result = self.device_run(self.lanes(), [[0, 0]] * 5)
        self.assertEqual(len(seen), 1)
        return result, seen[0]

    def test_the_impact_discards_the_pre_item_snapshot(self):
        (_, out, views), (known, percent) = self.run_with_spy()
        # Both observers read the same published HP (the hit lanes and the unchanged-percent lane).
        self.published(out, views, 1, hp_after=[251, 251, 299, 320, 320], percent=[79, 79, 94, 100, 100])
        self.published(out, views, 0, hp_after=[320, 320, 320, 251, 320], percent=[100, 100, 100, 79, 100])
        # Every impact lane's victim has NO known pre-slot snapshot at the upkeep: the line discarded it.
        self.assertEqual([bool(known[0, 1, 0]), bool(known[1, 1, 0]), bool(known[2, 1, 0]), bool(known[3, 0, 0])],
                         [False] * 4)
        # So no lane, either seat, carries the evidence that would rule out Leftovers (known and below 100).
        self.assertFalse(bool(np.any(known & (percent < 100))), (known, percent))

    def test_the_true_holder_is_not_revealed_or_contradicted(self):
        """No Leftovers heal happened (full HP at the slot), so nothing reveals the item either. The exclusion itself is
        checked with real belief tables in test_real_belief_tables_exclude_only_on_action_phase_evidence."""
        (_, out, _), _ = self.run_with_spy()
        self.assertFalse(self.a(out.trackers.shown_item).any())

    @staticmethod
    def belief_tables():
        """Real device belief tables (engine_device_public_hooks.Context.belief_tables), in the layout of
        tests/test_gpu_engine_device_negative_items.py fixture(): per species id, 8 source variants as bits of word 0;
        item_mask[species, item] the variants holding that item: variants 2..7 hold Leftovers, 0..1 do not. Species ids
        1..6 are this harness's party (StepHarness.build); ability and move masks are the whole pool (no narrowing)."""
        import jax.numpy as j
        from types import SimpleNamespace as NS
        count = 7
        pool = j.asarray([[0, 0]] + [[255, 0]] * (count - 1), j.uint32)
        item = j.broadcast_to(pool[:, None, :], (count, len(w08.ITEMS), 2))
        item = item.at[1:, w08.LEFTOVERS].set(j.asarray([252, 0], j.uint32))
        return NS(species_initial_mask=pool, item_mask=item,
                  ability_mask=j.broadcast_to(pool[:, None, :], (count, len(w08.ABILITIES), 2)),
                  move_mask=j.broadcast_to(pool[:, None, :], (count, len(w08.MOVES), 2)))

    def test_real_belief_tables_exclude_only_on_action_phase_evidence(self):
        """Non-optional item evidence (verdict W08: "a non-optional real-belief exclusion check"). Real belief tables
        go through initialize_with_public / step_with_public, so engine_device_negative_items.upkeep runs its Leftovers
        rule (it is skipped only when belief_tables is None) and visible_belief.exclude writes the hard mask and the
        excluded-name ledger. Lanes (side 1's active, species 1): 0 a true Leftovers holder at full HP at its slot, then
        the delayed hit (251); 1 a non-holder, the same delayed hit; 2 positive control: side 0's action-phase Tackle
        (an HP_ACTION line, 274/320 = 86%) on a non-holder, no Leftovers heal, so the upkeep rules Leftovers out
        (belief bits 255 -> 3, ledger bit 1 << LEFTOVERS); 3 nothing happens. The host reader agrees on lanes 0-1: the
        untagged residual -damage discards its snapshot (src/pokezero/belief.py:2677-2688)."""
        import jax
        import jax.numpy as j
        tables = self.belief_tables()
        lanes = [(SPLASH, merge(slot(1), self.LEFT(1))), (SPLASH, slot(1)), (TACKLE, {}), (SPLASH, {})]
        n = len(lanes)
        self.delayed = [[0, 0]] * n
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table, belief_tables=tables)
            out = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, init.trackers,
                                          belief_tables=tables, chance_inputs=self.chance(n))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()))
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [251, 251, 274, 320])
        # The initial hard mask is the species pool (the exclusion below is measured against it).
        self.assertEqual(self.a(init.trackers.belief_mask)[:, 1, 0, 0].tolist(), [255] * n)
        self.assertEqual(self.a(out.trackers.belief_mask)[:, 1, 0, 0].tolist(), [255, 255, 3, 255])
        carry = out.trackers.visible_belief
        self.assertIsNotNone(carry, 'real belief tables must build the visible-belief ledger')
        self.assertEqual(self.a(carry.excluded_items)[:, 1, 0, 0].tolist(), [0, 0, 1 << w08.LEFTOVERS, 0])
        self.assertFalse(self.a(out.trackers.shown_item).any())


class ForecastPublicTests(DeviceHarness, unittest.TestCase):
    """Verdict W08 correction 2 on the public leg: a Cloud Nine holder fainted by a delayed hit exposes a living Castform's
    re-form; the device publishes |-formechange|...|[from] ability: Forecast as B2 folds it (device_public.forecast:
    the Forecast reveal and the live-type overlay) for both observers. Lanes: tests/test_gpu_engine_gen3_w08.py
    forecast_lanes() (0 the faint in the SECOND callback, 1 in the first; 2 and 3 controls)."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(w08.forecast_metadata())

    def test_the_forecast_reveal_follows_the_delayed_ko(self):
        init, out, views = self.device_run(w08.forecast_lanes(), [[0, 0]] * 4)
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [0, 0, 251, 0])
        self.assertEqual(self.a(out.step.state.types)[:, 0, 0].tolist(),
                         [[w08.WATER, 0], [w08.WATER, 0], [w08.NORMAL, 0], [w08.NORMAL, 0]])
        revealed = [w08.FORECAST, w08.FORECAST, 0, 0]
        self.assertEqual(self.a(out.trackers.shown_ability)[:, 0, 0].tolist(), revealed)
        # Observer 1 (the foe of side 0) reads the revealed ability; the published types are the re-formed ones.
        self.assertEqual(self.a(views[1].ability)[:, 0].tolist(), revealed)
        shown = self.a(out.trackers.shown_types)[:, 0, 0]
        self.assertEqual(shown[:2].tolist(), [[w08.WATER, 0]] * 2)
        np.testing.assert_array_equal(shown[2:], self.a(init.trackers.shown_types)[2:, 0, 0])

    def hook_order(self, lanes):
        """Runs the device step (eager) with hp_line / observe / forecast spied during the STEP only (initialization
        is not logged), logging (hook, mask used, class)."""
        import jax
        import jax.numpy as j
        from unittest import mock
        from gpu_engine import engine_device_public_hooks as hooks
        from gpu_engine import engine_device_trackers as tr
        log = []
        hp_line, observe, forecast = hooks.hp_line, hooks.observe, hooks.forecast

        def spy_hp_line(c, state, side, use, **kw):
            log.append(('hp_line', bool(np.asarray(use).any()), kw.get('source_class')))
            return hp_line(c, state, side, use, **kw)

        def spy_observe(c, state, use, **kw):
            log.append(('observe', bool(np.asarray(use).any()), kw.get('record_damage', True)))
            return observe(c, state, use, **kw)

        def spy_forecast(c, state, changed):
            log.append(('forecast', bool(np.asarray(changed).any()), None))
            return forecast(c, state, changed)

        n = len(lanes)
        self.delayed = [[0, 0]] * n
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            with mock.patch.object(hooks, 'hp_line', spy_hp_line), mock.patch.object(hooks, 'observe', spy_observe), \
                    mock.patch.object(hooks, 'forecast', spy_forecast):
                out = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, init.trackers,
                                              chance_inputs=self.chance(n))
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()))
        result = (init, out, views)
        hits = [i for i, (name, used, cls) in enumerate(log) if name == 'hp_line' and used and cls == hooks.HP_UNKNOWN]
        forms = [i for i, (name, used, _) in enumerate(log) if name == 'forecast' and used]
        self.assertEqual(len(hits), 1, log)
        self.assertEqual(len(forms), 1, log)
        perish = [i for i, (name, _, record) in enumerate(log) if name == 'observe' and record is False and i > hits[0]]
        return result, hits[0], forms[0], perish

    def test_the_forecast_folds_at_the_faint_resolution(self):
        """Item 3(d), public ordering. One delayed KO of the 50-HP Cloud Nine holder (side 1) with a surviving Forecast
        Castform (side 0) in permanent rain. The pinned simulator prints, for run A (no later Residual handler):
            |-end|p2a: ...|move: Future Sight    (data/conditions.ts:409)
            |-damage|p2a: ...|0 fnt              (the hit; queued faint, Pokemon.faint)
            |upkeep                              (sim/battle.ts:2874: the expiry `continue`d past resolveFaints)
            |faint|p2a: ...                      (runAction's resolveFaints, sim/battle.ts:2909 -> 2616)
            |-formechange|p1a: Castform|Castform-Rainy|[msg]|[from] ability: Forecast   (Cloud Nine onEnd, :2622)
        The device has no -end / |faint| hook and turn_end (|upkeep) runs last in the step, so what is checked is the
        order the device can show: the Forecast fold follows the impact's HP line AND both Perish-pass (order 12)
        observations, i.e. it is not at the hit. Run B: side 1 faster and side 0's slot not expiring (counter 2): side
        0's visit reaches resolveFaints right after the KO (sim/battle.ts:582), so the simulator prints the |faint| and
        -formechange before anything of order 12; the fold precedes the Perish-pass observations."""
        castform = {'species': [((0, 0), w08.CASTFORM)], 'ability': [((0, 0), w08.FORECAST)],
                    'base_ability': [((0, 0), w08.FORECAST)]}
        nine = {'ability': [((1, 0), w08.CLOUDNINE)], 'base_ability': [((1, 0), w08.CLOUDNINE)], 'hp': [((1, 0), 50)]}
        rain = {'weather': [((), w08.RAIN)], 'weather_counter': [((), 0)]}
        run_a = [(SPLASH, merge(slot(1), castform, nine, rain))]
        run_b = [(SPLASH, merge(slot(1), slot(0, counter=2), castform, nine, rain, {'stats': [((1, 0, 5), 400)]}))]
        for label, lanes in (('A', run_a), ('B', run_b)):
            with self.subTest(run=label):
                (init, out, views), hit, form, perish = self.hook_order(lanes)
                self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [0])
                self.assertEqual(self.a(out.step.state.types)[:, 0, 0].tolist(), [[w08.WATER, 0]])
                self.assertEqual(self.a(out.trackers.shown_ability)[:, 0, 0].tolist(), [w08.FORECAST])
                self.assertEqual(self.a(views[1].ability)[:, 0].tolist(), [w08.FORECAST])
                self.assertEqual(self.a(out.trackers.shown_types)[:, 0, 0].tolist(), [[w08.WATER, 0]])
                self.assertLess(hit, form)
                self.assertGreaterEqual(len(perish), 2, perish)
                if label == 'A':
                    self.assertLess(perish[1], form)
                else:
                    self.assertLess(form, perish[0])


class SetPosteriorTests(unittest.TestCase):
    def test_both_readers_refuse_the_two_moves_statically(self):
        from gpu_engine import device_set_posterior
        from pokezero import set_posterior
        for move in ('futuresight', 'doomdesire'):
            self.assertIn(move, device_set_posterior.CONDITIONAL_POWER_MOVES)
            self.assertIn(move, set_posterior.CONDITIONAL_POWER_MOVES)

    def test_the_impact_damage_is_attributed_to_no_move(self):
        """Protocol of a Future Sight impact (data/conditions.ts:409 -end, then the hit's -damage) after an unrelated
        Splash: the Splash window closes at the -end line, so the only strike is the earlier Tackle (a control)."""
        from pokezero import set_posterior
        lines = ['|switch|p1a: Snorlax|Snorlax, L100|320/320', '|switch|p2a: Gengar|Gengar, L100|100/100',
                 '|turn|1',
                 '|move|p2a: Gengar|Future Sight|p1a: Snorlax', '|-start|p2a: Gengar|Future Sight',
                 '|turn|2',
                 '|move|p2a: Gengar|Tackle|p1a: Snorlax', '|-damage|p1a: Snorlax|274/320',
                 '|turn|3',
                 '|move|p2a: Gengar|Splash|p2a: Gengar', '|-nothing',
                 '|-end|p1a: Snorlax|move: Future Sight', '|-damage|p1a: Snorlax|205/320',
                 '|upkeep', '|turn|4']
        strikes = set_posterior.parse_strikes(lines, 'p1', contexts={})
        self.assertEqual([(s['line'], s['move']) for s in strikes], [(6, 'tackle')])

    def test_the_order_eleven_pass_calls_no_strike_hook(self):
        """The device reader takes strikes only from the move-site hooks; the order-11 pass calls hp_line / observe and the
        Update point, never set_posterior_strike, law_strike or device_public.damage."""
        import ast
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step_with_chance')
        block = next(n for n in fn.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'table.future_attack is not None')
        calls = {ast.unparse(n.func) for n in ast.walk(block) if isinstance(n, ast.Call)}
        self.assertEqual({c for c in calls if c.startswith('device_public.')},
                         {'device_public.hp_line', 'device_public.observe'})
        self.assertIn('_lum_update', calls)


if __name__ == '__main__':
    unittest.main()
