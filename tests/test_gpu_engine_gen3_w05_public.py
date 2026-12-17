"""Gen 3 batch W05 public-consequence audit: the multi-hit members on the TRAINING path's device-public leg
(transition.step_with_public and gpu_engine/engine_device_public_hooks.py), run EAGERLY (jax.disable_jit), as
tests/test_gpu_engine_gen3_w03_public.py runs it.

States and table: tests/test_gpu_engine_gen3_w05.py's metadata over the W03 harness (320-HP level-100 lanes, every stat
200, side 0 faster, Normal types; no crit, maximum roll on every hit). Arm Thrust deals 28 per hit, Twineedle 23.

What is checked:
- each hit's -damage line reaches the public fold (the W05 loop calls device_public.damage / observe per hit, as the
  Bonemerang second hit does): the shown percent after the turn and the settled previous-turn pair for BOTH observers
  (engine_device_public_hooks.damage: the attacker's owner reads shown-percent points, which telescope across hits to the
  turn's shown loss; the victim's owner reads the exact sum);
- miss, Protect and a Substitute absorbing / breaking mid-loop (Substitute hits publish no HP loss);
- both seat orders (side 1 attacking, and both sides attacking with side 1 faster);
- hidden-state non-leak: two worlds with the same public trajectory (same hit counts and damage) differing in the [2,5]
  sample index, unused multihit columns, the non-acting side's row, a stale saved multihit_draws copy outside a
  suspension, bench HP and unused move slots publish bitwise the same carry;
- the set-posterior readers refuse every member statically (device_set_posterior.MULTI_HIT_MOVES, the 'multi-hit' class
  bit in the assembled move-class table), so no posterior-law change follows from the per-hit facts.

Simulator: one |-damage| line per hit (sim/battle-actions.ts spreadMoveHit), |-hitcount|TARGET|N after the loop
(data/mods/gen3/scripts.ts:476); no tracker reads -hitcount (RESULT, public-consequence table).

W05 amendment (input VERDICT-W05): Mental Herb consumption and the relation (MentalHerbPublicTests); F2, Rough Skin's
attacker HP line reaching the negative-item snapshot through the step (RoughSkinHpLineTests, both observers, a quarter
crossing, Substitute, Leftovers, the single-hit path, several lines per move, no double damage accounting) and the
Leftovers rule on the hook fixture (RoughSkinNegativeItemHookTests); public PP under Pressure (PressurePublicTests); the
public Substitute volatile after a mid-loop break (SubstitutePublicTests); Triple Kick's silent later failure
(TripleKickNoMissTests); the -1 range sentinel and the strike reducer (SetPosteriorRefusalTests).
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03_public as w03p  # noqa: E402
import test_gpu_engine_gen3_w05 as w05  # noqa: E402
from test_gpu_engine_gen3_w05 import (  # noqa: E402
    HAS_JAX, ARMTHRUST, TWINEEDLE, TACKLE, SPLASH, PROTECT, NORMAL, MULTIHIT_BOUNDS, W05_MOVES, merge, multihit_rows,
    sub)
from test_gpu_engine_gen3_w05 import (  # noqa: E402  (W05 amendment controls)
    ARM_THRUST, CUTECHARM, LEFTOVERS, MALE_FEMALE, MENTALHERB, PRESSURE, ROUGHSKIN, SLEEPTALK, SUBSTITUTE, TRIPLEKICK,
    TRIPLE_KICK, ability, foe_moves, hp, item)

TW = w05.TWINEEDLE_HIT
PROTECTS = {'moves': [((1, 0, 0), PROTECT)]}
EVADES = {'boosts': [((1, 0, 6), 1)]}     # evasion +1: an accuracy-100 move hits rolls < 75, so roll 99 misses


def percent(h):
    """engine_device_trackers._percent: ceil(100 hp / maxhp), 99 below full (320 max)."""
    if h == 320:
        return 100
    return min(99, -(-100 * h // 320))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class W05Device(w03p.DeviceHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(w05.transition_metadata())

    chance = w05.W05Harness.chance

    def device(self, lanes, chance):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            out = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, init.trackers,
                                          chance_inputs=chance)
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
        return init, out, views

    def facts(self, hp_after, dealt=None):
        """(percent, shown, exact) for a victim that started at 320 and ends at `hp_after`, having lost `dealt` to the
        Pokemon (default 320 - hp_after)."""
        dealt = [320 - h for h in hp_after] if dealt is None else dealt
        pct = [percent(h) for h in hp_after]
        return pct, [(100 - p) / 100 for p in pct], [d / 320 for d in dealt]


class MultiHitPublicTests(W05Device, unittest.TestCase):
    def test_arm_thrust_published_facts_both_observers(self):
        """0-3 col0 0 / 3 / 6 / 7: 2, 3, 4, 5 hits (56, 84, 112, 140); 4 a miss (roll 99 at evasion +1): the move line
        and PP only; 5 Protect: blocked once, nothing lost; 6 an 80-HP Substitute: 28, 28, 24 (broken), then two hits on
        the Pokemon (56): only those publish HP loss; 7 Splash (nothing)."""
        lanes = [(ARMTHRUST, {})] * 4 + [(ARMTHRUST, EVADES), (ARMTHRUST, PROTECTS), (ARMTHRUST, sub(80)), (SPLASH, {})]
        mh = multihit_rows(8, {0: [0, 3, 6, 7, 7, 7, 7, 7]})
        init, out, views = self.device(lanes, self.chance(8, accuracy=[0, 0, 0, 0, 99, 0, 0, 0], mh=mh))
        hp_after = [264, 236, 208, 180, 320, 320, 264, 320]
        pct, shown, exact = self.facts(hp_after)
        self.assertEqual(pct, [83, 74, 65, 57, 100, 100, 83, 100])
        self.assert_victim(out, views, 1, hp_after=hp_after, percent=pct, shown=shown, exact=exact)
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0] * 8)
        # The attacker loses nothing.
        self.assert_victim(out, views, 0, hp_after=[320] * 8, percent=[100] * 8, shown=[0] * 8, exact=[0] * 8)
        t = out.trackers
        moves = self.a(t.observed_moves)[:, 0, 0, 0].tolist()
        self.assertEqual(moves, [ARMTHRUST] * 7 + [SPLASH])
        self.assertEqual(self.a(t.pp_used)[:, 0, 0, 0].tolist(), [1] * 8)
        self.assertEqual(self.a(t.public_port.blocked)[:, 0].tolist(), [0] * 5 + [1, 0, 0])
        self.assertFalse(self.a(t.shown_ability).any())
        self.assertFalse(self.a(t.shown_item).any())

    def test_twineedle_published_facts(self):
        """Two hits of 23 (46, 86%); behind a 30-HP Substitute: 23 to it, then 7 (broken), no HP loss published."""
        lanes = [(TWINEEDLE, {}), (TWINEEDLE, sub(30)), (TWINEEDLE, PROTECTS), (TWINEEDLE, EVADES)]
        init, out, views = self.device(lanes, self.chance(4, accuracy=[0, 0, 0, 99]))
        hp_after = [320 - 2 * TW, 320, 320, 320]
        pct, shown, exact = self.facts(hp_after)
        self.assertEqual(pct[0], 86)
        self.assert_victim(out, views, 1, hp_after=hp_after, percent=pct, shown=shown, exact=exact)
        self.assertEqual(self.a(out.step.state.substitute_hp)[:, 1, 0].tolist(), [0, 0, 0, 0])
        self.assertEqual(self.a(out.trackers.public_port.blocked)[:, 0].tolist(), [0, 0, 1, 0])


class SeatOrderPublicTests(W05Device, unittest.TestCase):
    def test_side_one_attacking_and_both_attacking(self):
        """0-3: side 1 (slower) Arm Thrusts side 0 (col0 0 / 3 / 6 / 7 on side 1's row) after side 0's Splash. 4-5: both
        sides Arm Thrust, side 1 faster (Speed 400): side 1's five hits land first, then side 0's two; both victims'
        facts settle for both observers."""
        fast = {'stats': [((1, 0, 5), 400)]}
        lanes = [(SPLASH, {'moves': [((1, 0, 0), ARMTHRUST)]})] * 4 \
            + [(ARMTHRUST, merge(fast, {'moves': [((1, 0, 0), ARMTHRUST)]}))] * 2
        mh = multihit_rows(6, {0: [0, 3, 6, 7, 7, 7]}, side=1)
        mh[:, 0, 0] = [7, 7, 7, 7, 0, 3]
        init, out, views = self.device(lanes, self.chance(6, mh=mh))
        side0 = [264, 236, 208, 180, 180, 180]
        side1 = [320, 320, 320, 320, 264, 236]
        for side, hp_after in ((0, side0), (1, side1)):
            pct, shown, exact = self.facts(hp_after)
            with self.subTest(victim=side):
                self.assert_victim(out, views, side, hp_after=hp_after, percent=pct, shown=shown, exact=exact)


class HiddenStateNonLeakTests(W05Device, unittest.TestCase):
    def test_hit_draws_and_saved_copy_publish_nothing(self):
        """World A and world B agree on every public fact (the same hit counts and damage on every lane) but differ in:
        side 0's [2,5] index where it gives the same count (0/1/2 -> 2, 3/4/5 -> 3), the crit / roll columns of hits that
        never run, Triple Kick / Twineedle / contact / sleep columns no lane reads (no contact ability; Twineedle hit 2's
        roll stays >= 20), side 1's whole row, a stale nonzero multihit_draws in the initial state (not a suspension: the
        step reads the fresh stream), a bench member's HP and unused move slots. The carry is bitwise the same."""
        import jax
        lanes = [(ARMTHRUST, {})] * 4 + [(TWINEEDLE, {})] * 2 + [(TACKLE, {}), (SPLASH, {})]
        mh_a = multihit_rows(8, {0: [0, 3, 6, 7, 0, 0, 0, 0]})
        rng = np.random.default_rng(7)
        mh_b = mh_a.copy()
        mh_b[:, 1, :] = rng.integers(0, MULTIHIT_BOUNDS, size=(8, 20))
        mh_b[:, 0, 9:] = rng.integers(0, MULTIHIT_BOUNDS[9:], size=(8, 11))
        mh_b[:, 0, 11] = rng.integers(20, 100, size=8)
        mh_b[:, 0, 0] = [2, 5, 6, 7, 5, 1, 7, 3]
        mh_b[0, 0, 1:9] = rng.integers(0, 16, size=8)       # 2 hits: hits 3-6 columns unread
        mh_b[1, 0, 3:9] = rng.integers(0, 16, size=6)       # 3 hits
        mh_b[2, 0, 7:9] = rng.integers(0, 16, size=2)       # 4 hits
        mh_b[4:, 0, 1:9] = rng.integers(0, 16, size=(4, 8))  # Twineedle (2 hits), Tackle, Splash
        stale = [((s, c), int(rng.integers(0, MULTIHIT_BOUNDS[c]))) for s in range(2) for c in range(20)]
        hidden = {'multihit_draws': stale, 'hp': [((1, 1), 150), ((0, 2), 200)],
                  'moves': [((0, 0, 3), TACKLE), ((1, 0, 2), TACKLE), ((1, 1, 0), TACKLE)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes, self.chance(8, mh=mh_a))
        init_b, out_b, _ = self.device(twin, self.chance(8, mh=mh_b))
        self.assertEqual(self.a(out_a.step.state.hp)[:, 1, 0].tolist(),
                         [264, 236, 208, 180, 320 - 2 * TW, 320 - 2 * TW, 274, 320])
        np.testing.assert_array_equal(self.a(out_a.step.state.hp)[:, :, 0], self.a(out_b.step.state.hp)[:, :, 0])
        for label, a, b in (('initialize', init_a.trackers, init_b.trackers), ('step', out_a.trackers, out_b.trackers)):
            leaves_a, tree_a = jax.tree_util.tree_flatten(a)
            leaves_b, tree_b = jax.tree_util.tree_flatten(b)
            self.assertEqual(tree_a, tree_b)
            for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
                with self.subTest(carry=label, leaf=k):
                    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_negative_control_a_different_count_is_published(self):
        """The same lanes with side 0's index 0 -> 7 (2 -> 5 hits) publish a different carry."""
        import jax
        lanes = [(ARMTHRUST, {})] * 2
        _, out_a, _ = self.device(lanes, self.chance(2, mh=multihit_rows(2, {0: 0})))
        _, out_b, _ = self.device(lanes, self.chance(2, mh=multihit_rows(2, {0: 7})))
        diff = [not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in
                zip(jax.tree_util.tree_leaves(out_a.trackers), jax.tree_util.tree_leaves(out_b.trackers))]
        self.assertTrue(any(diff))
        self.assertEqual(self.a(out_a.trackers.hp_percent)[:, 1, 0].tolist(), [83, 83])
        self.assertEqual(self.a(out_b.trackers.hp_percent)[:, 1, 0].tolist(), [57, 57])


class SetPosteriorRefusalTests(unittest.TestCase):
    """Every W05 member is a static 'multi-hit' class in both set-posterior readers, so the per-hit public facts are never
    narrowed on (device_set_posterior.py:66-68, :360-366; src/pokezero/set_posterior.py:101-103). Amendment 2: Bone Rush
    was missing from BOTH readers' MULTI_HIT_MOVES (the first run's 'bonerush' failure); it is added identically."""
    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_member_sets(self):
        from gpu_engine import device_set_posterior as dsp
        self.assertTrue(set(W05_MOVES) <= dsp.MULTI_HIT_MOVES)
        self.assertIn('doublekick', dsp.MULTI_HIT_MOVES)
        self.assertIn('bonemerang', dsp.MULTI_HIT_MOVES)
        # The host reader's literal (read from its source, not imported).
        import ast
        source = (Path(__file__).resolve().parents[1] / 'src' / 'pokezero' / 'set_posterior.py').read_text(encoding='utf-8')
        node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'MULTI_HIT_MOVES' for t in n.targets))
        self.assertEqual(frozenset(ast.literal_eval(node.value.args[0])), dsp.MULTI_HIT_MOVES)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_assembled_move_class_marks_every_member(self):
        """device_set_posterior.assemble over this batch's metadata: the 'multi-hit' bit is set on every member, Double
        Kick and Bonemerang (whatever damage_moves.hits now says for a [2,5] row: -1 is not > 1, the name list decides),
        and not on Tackle."""
        from types import SimpleNamespace
        from gpu_engine import device_set_posterior as dsp
        n = 2
        arrays = dict(count=np.zeros(n, np.int32), species_types=np.zeros((n, 2), np.int32),
                      engine_species=np.zeros(n, np.int32), valid=np.zeros((n, 64), bool),
                      participant=np.zeros((n, 64), bool), level=np.zeros((n, 64), np.int32),
                      stats=np.zeros((n, 64, 6), np.int32), ability=np.zeros((n, 64), np.int32),
                      item=np.zeros((n, 64), np.int32), moves=np.full((n, 64, 4), -1, np.int32),
                      hp_type=np.zeros((n, 64), np.int32), hp_power=np.zeros((n, 64), np.int32))
        arrays['count'][1] = 1;arrays['species_types'][1] = [NORMAL, 0];arrays['engine_species'][1] = 1
        arrays['valid'][1, 0] = arrays['participant'][1, 0] = True
        arrays['level'][1, 0] = 100;arrays['stats'][1, 0] = [320, 200, 200, 200, 200, 200]
        arrays['moves'][1, 0] = [ARMTHRUST, TACKLE, TWINEEDLE, SPLASH]
        tables = dsp.assemble(arrays, w05.transition_metadata(), flail=SimpleNamespace(id='flail', base_power=0),
                              source_hash='authored')
        bits = np.asarray(tables.move_class)
        bit = 1 << dsp.CODE['multi-hit']
        for name in (*W05_MOVES, 'doublekick', 'bonemerang'):
            with self.subTest(move=name):
                self.assertTrue(int(bits[w05.MOVES.index(name)]) & bit)
        self.assertFalse(int(bits[TACKLE]) & bit)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_range_sentinel_minus_one_is_not_caught_by_the_count_fallback(self):
        """Narrowing A negative on the -1 range sentinel: damage_moves.hits is -1 for the twelve [2,5] rows, which is not
        > 1, so device_set_posterior.assemble's count fallback (:360, :366) does NOT mark them; only the name list does.
        With MULTI_HIT_MOVES emptied, the [2,5] rows lose the 'multi-hit' bit while the fixed 2 / 3 rows keep it."""
        from unittest import mock
        from gpu_engine import damage_moves
        from gpu_engine import device_set_posterior as dsp
        hits = np.asarray(damage_moves.from_metadata(w05.transition_metadata()).hits)
        bit = 1 << dsp.CODE['multi-hit']
        full = np.asarray(_posterior_tables().move_class)
        with mock.patch.object(dsp, 'MULTI_HIT_MOVES', frozenset()):
            bare = np.asarray(_posterior_tables().move_class)
        for name in w05.RANGE_MOVES:
            with self.subTest(move=name):
                self.assertEqual(int(hits[w05.MOVES.index(name)]), -1)
                self.assertTrue(int(full[w05.MOVES.index(name)]) & bit)
                self.assertFalse(int(bare[w05.MOVES.index(name)]) & bit)
        for name in ('twineedle', 'triplekick', 'doublekick', 'bonemerang'):
            with self.subTest(move=name):
                self.assertGreater(int(hits[w05.MOVES.index(name)]), 1)
                self.assertTrue(int(bare[w05.MOVES.index(name)]) & bit)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_d7_d8_reducer_refuses_a_member_strike(self):
        """D7 / D8 share device_set_posterior.strike + reduce (in_tree, engine_device_law): a real Arm Thrust strike row
        reduces to the 'multi-hit' refusal with no surviving variant; a Tackle row with the same operands does not.
        Amendment 2: a Bone Rush row (a variant move here; damage_moves.hits -1, so ONLY the name list marks it, the row
        the first run found missing) reduces to 'multi-hit' as well."""
        import jax.numpy as j
        from gpu_engine import device_set_posterior as dsp
        tables = _posterior_tables()
        b = 3
        z = lambda dtype=j.int32: j.zeros(b, dtype)
        x = dsp.StrikeInputs(species=j.ones(b, j.int32), move=j.asarray([ARMTHRUST, TACKLE, w05.BONERUSH], j.int32),
                             crit=z(bool),
                             weather=z(), pursuit=z(bool), attacker_status=z(), attacker_boosts=j.zeros((b, 7), j.int32),
                             attacker_percent=j.full(b, 100, j.int32), attacker_flash_fire=z(bool),
                             defender_stats=j.asarray([[320, 200, 200, 200, 200, 200]] * b, j.int32),
                             defender_boosts=j.zeros((b, 7), j.int32), defender_types=j.asarray([[NORMAL, 0]] * b, j.int32),
                             defender_ability=z(), defender_item=z(), defender_species=j.ones(b, j.int32),
                             defender_status=z(), hp_before=j.full(b, 320, j.int32),
                             observed=j.asarray([ARM_THRUST, 46, 40], j.int32), ko=z(bool),
                             effectiveness=j.asarray([1, 0, 0], j.int32), precondition=z())
        reduced = dsp.reduce(dsp.strike(tables, x), j.asarray([[1, 0]] * b, j.uint32), x.precondition, guard=True)
        self.assertEqual(int(reduced.reason[0]), dsp.CODE['multi-hit'])
        self.assertNotEqual(int(reduced.reason[1]), dsp.CODE['multi-hit'])
        self.assertFalse(np.asarray(reduced.fit)[0].any())
        self.assertEqual(int(reduced.reason[2]), dsp.CODE['multi-hit'])
        self.assertFalse(np.asarray(reduced.fit)[2].any())


def _posterior_tables():
    """device_set_posterior.assemble over this batch's metadata (SetPosteriorRefusalTests' construction)."""
    from types import SimpleNamespace
    from gpu_engine import device_set_posterior as dsp
    n = 2
    arrays = dict(count=np.zeros(n, np.int32), species_types=np.zeros((n, 2), np.int32),
                  engine_species=np.zeros(n, np.int32), valid=np.zeros((n, 64), bool),
                  participant=np.zeros((n, 64), bool), level=np.zeros((n, 64), np.int32),
                  stats=np.zeros((n, 64, 6), np.int32), ability=np.zeros((n, 64), np.int32),
                  item=np.zeros((n, 64), np.int32), moves=np.full((n, 64, 4), -1, np.int32),
                  hp_type=np.zeros((n, 64), np.int32), hp_power=np.zeros((n, 64), np.int32))
    arrays['count'][1] = 1;arrays['species_types'][1] = [NORMAL, 0];arrays['engine_species'][1] = 1
    arrays['valid'][1, 0] = arrays['participant'][1, 0] = True
    arrays['level'][1, 0] = 100;arrays['stats'][1, 0] = [320, 200, 200, 200, 200, 200]
    # Amendment 2: Bone Rush (was Splash, which no test here strikes with) so the D7 / D8 reducer row has a variant
    # that could fit it without the static 'multi-hit' class.
    arrays['moves'][1, 0] = [ARMTHRUST, TACKLE, TWINEEDLE, w05.BONERUSH]
    return dsp.assemble(arrays, w05.transition_metadata(), flail=SimpleNamespace(id='flail', base_power=0),
                        source_hash='authored')


# ============================================================================ W05 amendment (VERDICT-W05 F1, F2, controls)
class _HookProxy:
    """Stands in for engine_device_public_hooks inside gpu_engine.secondary only: records each hp_line call's (side, use)
    and, with drop=True, skips it (the pre-amendment Rough Skin path, for the no-double-accounting comparison)."""
    def __init__(self, real, record, drop=False):
        self._real, self._record, self._drop = real, record, drop

    def __getattr__(self, name):
        return getattr(self._real, name)

    def hp_line(self, c, state, side, use, *, source_class, **kw):
        self._record.append((np.asarray(side).copy(), np.asarray(use).copy(), source_class))
        if self._drop:
            return c
        return self._real.hp_line(c, state, side, use, source_class=source_class, **kw)


def line_counts(record, n):
    """[n,2] Rough Skin HP lines per lane and attacker seat."""
    counts = np.zeros((n, 2), int)
    for side, use, _ in record:
        side, use = np.broadcast_to(side, (n,)), np.broadcast_to(use, (n,))
        for lane in range(n):
            counts[lane, int(side[lane])] += int(use[lane])
    return counts


class MentalHerbPublicTests(W05Device, unittest.TestCase):
    def test_herb_consumption_and_relation_are_published(self):
        """F1, public leg: 0 both contact rolls succeed (the herb is consumed at hit 1's Update, hit 2 infatuates again);
        1 first only; 2 neither; 3 same gender. Published: Cute Charm revealed where it activated (secondary.apply_contact
        reveal_ability), the herb revealed and removed (infatuation.update -> item_changes) for both observers' views,
        and the public attract bag (derived_volatiles) only where the relation remains at the step's end."""
        from gpu_engine.engine_device_public_hooks import VOLATILE_NAMES
        herb, charm = item(0, MENTALHERB), ability(1, CUTECHARM)
        base = merge(MALE_FEMALE, herb, charm)
        same = merge({'gender': [((0, 0), 1), ((1, 0), 1)]}, herb, charm)
        lanes = [(ARMTHRUST, base)] * 3 + [(ARMTHRUST, same)]
        mh = multihit_rows(4, {0: 0, 12: [0, 59, 59, 0]})
        init, out, views = self.device(lanes, self.chance(4, mh=mh, phazing=[0, 0, 59, 0]))
        t = out.trackers
        self.assertEqual(self.a(out.step.state.item)[:, 0, 0].tolist(), [0, 0, MENTALHERB, MENTALHERB])
        self.assertEqual(self.a(t.shown_item)[:, 0, 0].tolist(), [MENTALHERB, MENTALHERB, 0, 0])
        self.assertEqual(self.a(t.item_removed)[:, 0, 0].tolist(), [True, True, False, False])
        self.assertEqual(self.a(views[1].item)[:, 0].tolist(), [MENTALHERB, MENTALHERB, 0, 0])
        self.assertEqual(self.a(t.shown_ability)[:, 1, 0].tolist(), [CUTECHARM, CUTECHARM, 0, 0])
        self.assertEqual(self.a(views[0].ability)[:, 0].tolist(), [CUTECHARM, CUTECHARM, 0, 0])
        bag = self.a(t.public_volatiles)[:, 0, 0, VOLATILE_NAMES.index('attract')]
        self.assertEqual(bag.tolist(), [True, False, False, False])


class RoughSkinHpLineTests(W05Device, unittest.TestCase):
    """F2: Rough Skin's attacker HP line notifies the negative-item updater (engine_device_negative_items.hp_line) at
    each actual line, through the one secondary.apply_contact used by the single-hit path AND each W05 hit."""
    LANES = [(ARMTHRUST, ability(1, ROUGHSKIN)),                                  # 0 five hits: 220 (69%)
             (ARMTHRUST, merge(ability(1, ROUGHSKIN), hp(user=100))),            # 1 two hits from 100: 80 (25%), 60 (19%)
             (ARMTHRUST, merge(ability(1, ROUGHSKIN), sub(200))),                # 2 contact on a Substitute: no line
             (TACKLE, ability(1, ROUGHSKIN)),                                    # 3 the single-hit path: 300 (94%)
             (ARMTHRUST, {}),                                                    # 4 no Rough Skin
             (ARMTHRUST, merge(ability(1, ROUGHSKIN), item(0, LEFTOVERS))),      # 5 a Leftovers holder: 220, then 240
             (SPLASH, merge(foe_moves(ARMTHRUST), ability(0, ROUGHSKIN))),       # 6 side 1 attacks side 0's Rough Skin
             (SPLASH, {})]                                                       # 7 nothing

    def run_lanes(self, drop=False):
        from unittest import mock
        from gpu_engine import engine_device_public_hooks as hooks, secondary
        record = []
        mh = multihit_rows(8, {0: [7, 0, 7, 7, 7, 7, 7, 7]})
        with mock.patch.object(secondary, 'device_public', _HookProxy(hooks, record, drop=drop)):
            init, out, views = self.device(self.LANES, self.chance(8, mh=mh))
        return out, views, record

    def test_each_rough_skin_line_reaches_the_negative_item_snapshot(self):
        out, views, record = self.run_lanes()
        counts = line_counts(record, 8)
        self.assertEqual(counts[:, 0].tolist(), [5, 2, 0, 1, 0, 5, 0, 0])
        self.assertEqual(counts[:, 1].tolist(), [0, 0, 0, 0, 0, 0, 5, 0])
        self.assertTrue(all(source == 0 for _, _, source in record))      # HP_ACTION
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [220, 60, 320, 300, 320, 240, 180, 320])
        self.assertEqual(int(self.a(out.step.state.hp)[6, 1, 0]), 220)
        t = out.trackers
        neg = self.a(t.negative_items.percent)
        # The pre-item snapshot is the attacker's HP after its last Rough Skin line: 69, a crossing of a quarter (19 from
        # 32), unchanged behind a Substitute (100), the single-hit path (94), and the Leftovers holder's pre-heal 69.
        self.assertEqual(neg[:, 0, 0].tolist()[:6] + [neg[7, 0, 0]], [69, 19, 100, 94, 100, 69, 100])
        self.assertEqual(int(neg[6, 1, 0]), 69)
        self.assertEqual(self.a(t.hp_percent)[:, 0, 0].tolist(), [69, 19, 100, 94, 100, 75, 57, 100])
        # The Leftovers heal reveals the item (its holder is never a Leftovers-absence candidate: upkeep needs
        # shown_item == 0, engine_device_negative_items.upkeep).
        self.assertEqual(int(self.a(t.shown_item)[5, 0, 0]), LEFTOVERS)
        self.assertEqual(int(self.a(t.shown_item)[0, 0, 0]), 0)
        # Both observers: the owner reads its exact loss, the opponent the shown-percent points (settled at TURN).
        np.testing.assert_allclose(self.a(views[0].own_mon_features['last_damage_taken'])[[0, 1, 3], 0],
                                   [100 / 320, 40 / 320, 20 / 320], atol=1e-6)
        np.testing.assert_allclose(self.a(views[1].mon_features['last_damage_taken'])[[0, 1, 3], 0],
                                   [.31, .13, .06], atol=1e-6)

    def test_no_double_damage_accounting(self):
        """The same lanes with the new hp_line skipped (the pre-amendment path): the damage history, shown HP and both
        observers' damage columns are identical (the later observe used to settle the same loss once); only the
        negative-item snapshot differs."""
        import jax
        new, new_views, _ = self.run_lanes()
        old, old_views, _ = self.run_lanes(drop=True)
        for x, y in zip(jax.tree_util.tree_leaves(new.trackers.damage_history),
                        jax.tree_util.tree_leaves(old.trackers.damage_history)):
            np.testing.assert_allclose(np.asarray(x, np.float64), np.asarray(y, np.float64), atol=1e-6)
        np.testing.assert_array_equal(self.a(new.trackers.hp_percent), self.a(old.trackers.hp_percent))
        for o in range(2):
            for group in ('mon_features', 'own_mon_features'):
                for key in ('last_damage_taken', 'last_damage_dealt'):
                    with self.subTest(observer=o, group=group, key=key):
                        np.testing.assert_allclose(self.a(getattr(new_views[o], group)[key]),
                                                   self.a(getattr(old_views[o], group)[key]), atol=1e-6)
        old_neg = self.a(old.trackers.negative_items.percent)
        self.assertEqual(old_neg[:, 0, 0].tolist()[:6], [100, 32, 100, 100, 100, 100])
        self.assertEqual(int(old_neg[6, 1, 0]), 100)


class RoughSkinNegativeItemHookTests(W05Device, unittest.TestCase):
    def test_the_leftovers_rule_excludes_a_non_holder_and_keeps_a_restored_holder(self):
        """The real secondary.apply_contact on tests/test_gpu_engine_device_negative_items.py's fixture (200-HP actives,
        variants 0-1 Choice Band, 2-7 Leftovers; side 1 is the attacker, side 0 the holder): 0 one Rough Skin line (188,
        94%): Leftovers excluded at the upkeep (mask 3); 1 the same line, then an actual Leftovers restore (reveal + post-
        item HP line back to 200): not excluded (the reveal narrows TO the Leftovers variants, 252); 2 contact blocked by
        a Substitute (eligible False: no line, no exclusion); 3 no Rough Skin."""
        import jax.numpy as j
        from gpu_engine import engine_device_negative_items as n
        from gpu_engine import engine_device_public_hooks as h
        from gpu_engine import secondary
        from test_gpu_engine_device_negative_items import fixture
        s, tables, leftovers, _ = fixture(batch=4)
        holder = s._replace(ability=s.ability.at[:, 0, 0].set(j.asarray([ROUGHSKIN, ROUGHSKIN, ROUGHSKIN, 0], j.int32)))
        c = h.initialize(holder, tables)
        after = secondary.apply_contact(holder, 1, j.full(4, ARMTHRUST, j.int32), j.full(4, 59, j.int32),
                                        self.table.secondary, eligible=j.asarray([True, True, False, True]),
                                        sleep_roll=j.zeros(4, j.int32), _device_public=c)
        self.assertEqual(self.a(after.hp)[:, 1, 0].tolist(), [188, 188, 200, 200])
        neg = c.trackers.negative_items
        self.assertEqual(self.a(neg.percent)[:, 1, 0].tolist(), [94, 94, 100, 100])
        self.assertTrue(bool(self.a(neg.known)[:2, 1, 0].all()))
        restored = after._replace(hp=after.hp.at[1, 1, 0].set(200))
        heal = j.arange(4) == 1
        h.reveal_item(c, restored, 1, j.full(4, 1, j.int32), heal)
        h.hp_line(c, restored, 1, heal, source_class=n.HP_POST_ITEM)
        self.assertEqual(self.a(c.trackers.negative_items.percent)[:, 1, 0].tolist(), [94, 94, 100, 100])
        h.turn_end(c, holder, restored, j.zeros(4, bool), upkeep=j.ones(4, bool), leftovers=leftovers)
        self.assertEqual(self.a(c.trackers.belief_mask)[:, 1, 0, 0].tolist(), [3, 252, 255, 255])


class PressurePublicTests(W05Device, unittest.TestCase):
    def test_public_pp_is_charged_once_whatever_the_hit_count(self):
        """Against Pressure: 0 five hits, 1 an early stop (target at 30), 2 a first-roll miss (evasion +1, roll 99), 3 a
        Sleep Talk caller; 4 no Pressure. The public move line charges once, outside the loop (engine_device_public_hooks
        move): 1 on every lane here, because this harness carries no belief tables (public_pressure absent, so the
        public extra is 0, :718-733); the numerical PP pays Pressure's extra (2, Sleep Talk's slot included)."""
        m = self.m
        pressure = ability(1, PRESSURE)
        asleep = {'status': [((0, 0), m.SLP)], 'status_counter': [((0, 0), 5)], 'moves': [((0, 0, 1), ARMTHRUST)]}
        lanes = [(ARMTHRUST, pressure), (ARMTHRUST, merge(pressure, hp(target=30))),
                 (ARMTHRUST, merge(pressure, EVADES)), (SLEEPTALK, merge(pressure, asleep)), (ARMTHRUST, {})]
        init, out, views = self.device(lanes, self.chance(5, accuracy=[0, 0, 99, 0, 0]))
        t = out.trackers
        self.assertEqual(self.a(t.observed_moves)[:, 0, 0, 0].tolist(), [ARMTHRUST] * 3 + [SLEEPTALK, ARMTHRUST])
        self.assertEqual(self.a(t.pp_used)[:, 0, 0, 0].tolist(), [1] * 5)
        self.assertEqual(self.a(out.step.state.pp)[:, 0, 0, 0].tolist(), [8, 8, 8, 8, 9])
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [180, 0, 320, 180, 180])


class SubstitutePublicTests(W05Device, unittest.TestCase):
    def test_public_substitute_volatile_after_a_mid_loop_break(self):
        """Side 1 (faster, Speed 400) makes a Substitute (80 = a quarter of 320), then side 0's Arm Thrust: 0 five hits
        (28, 28, 24 break it at hit 3; hits 4-5 reach the Pokemon, 56); 1 two hits (24 left); 2 side 0 Splash (intact);
        3 no Substitute. The PUBLIC volatile bag and sub_present follow the actual start and break."""
        from gpu_engine.engine_device_public_hooks import VOLATILE_NAMES
        fast = {'stats': [((1, 0, 5), 400)]}
        lanes = [(ARMTHRUST, merge(fast, foe_moves(SUBSTITUTE)))] * 2 + [(SPLASH, merge(fast, foe_moves(SUBSTITUTE))),
                                                                          (ARMTHRUST, fast)]
        init, out, views = self.device(lanes, self.chance(4, mh=multihit_rows(4, {0: [7, 0, 7, 7]})))
        state = out.step.state
        self.assertEqual(self.a(state.substitute_hp)[:, 1, 0].tolist(), [0, 80 - 2 * ARM_THRUST, 80, 0])
        self.assertEqual(self.a(state.hp)[:, 1, 0].tolist(), [320 - 80 - 2 * ARM_THRUST, 240, 240, 320 - 5 * ARM_THRUST])
        t = out.trackers
        bag = self.a(t.public_volatiles)[:, 1, 0, VOLATILE_NAMES.index('substitute')]
        self.assertEqual(bag.tolist(), [False, True, True, False])
        self.assertEqual(self.a(t.mon_features['sub_present'])[:, 1, 0].tolist(), [0, 1, 1, 0])
        self.assertEqual(self.a(t.hp_percent)[:, 1, 0].tolist(), [percent(184), 75, 75, percent(180)])


class TripleKickNoMissTests(W05Device, unittest.TestCase):
    def test_a_later_failed_roll_publishes_no_miss(self):
        """data/mods/gen3/scripts.ts:461: a failed second / third roll breaks silently (then -hitcount), no -miss. The
        device has no miss hook at all; three worlds whose hit 2 fails with different hidden later columns publish
        bitwise the same lane carry, and it differs from a first-roll miss (accuracy 99 >= 90: no damage line at all).
        0-2 one hit (20); 3 first-roll miss; 4 three hits (110); 5 two hits (56); 6 Splash (seven lanes, so no
        six-long party axis is mistaken for the batch axis below)."""
        import jax
        from gpu_engine import engine_device_public_hooks as hooks
        self.assertEqual([name for name in dir(hooks) if 'miss' in name.lower()], [])
        lanes = [(TRIPLEKICK, {})] * 6 + [(SPLASH, {})]
        mh = multihit_rows(7, {9: [99, 99, 95, 0, 0, 0, 0], 10: [0, 99, 50, 0, 0, 99, 0]})
        init, out, views = self.device(lanes, self.chance(7, accuracy=[0, 0, 0, 99, 0, 0, 0], mh=mh))
        a, b, c = TRIPLE_KICK
        hp_after = [320 - a] * 3 + [320, 320 - a - b - c, 320 - a - b, 320]
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), hp_after)
        self.assertEqual(self.a(out.trackers.hp_percent)[:, 1, 0].tolist(), [percent(h) for h in hp_after])
        self.assertEqual(self.a(out.trackers.pp_used)[:, 0, 0, 0].tolist(), [1] * 7)
        n = len(lanes)
        for k, leaf in enumerate(jax.tree_util.tree_leaves(out.trackers)):
            leaf = np.asarray(leaf)
            if leaf.ndim >= 1 and leaf.shape[0] == n:
                with self.subTest(leaf=k):
                    np.testing.assert_array_equal(leaf[0], leaf[1])
                    np.testing.assert_array_equal(leaf[0], leaf[2])
        # The first-roll miss publishes no HP loss; the later termination publishes hit 1's.
        self.assertEqual(self.a(out.trackers.hp_percent)[[0, 3], 1, 0].tolist(), [percent(320 - a), 100])
        np.testing.assert_allclose(self.a(views[0].mon_features['last_damage_taken'])[[0, 3], 0],
                                   [(100 - percent(320 - a)) / 100, 0], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
