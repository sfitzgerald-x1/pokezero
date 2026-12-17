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
    narrowed on (device_set_posterior.py:66-67, :359-365; src/pokezero/set_posterior.py:101-102)."""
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


if __name__ == '__main__':
    unittest.main()
