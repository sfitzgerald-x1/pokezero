"""Gen 3 batch W03b (Psywave alone; completes M11a) through the real step.

Binding rulings: docs/gen3/WIRE-RULINGS.md "W03b: Psywave" (six conditions), X10 (the random_power stream), X23 (the
truncate rule against a Substitute, named difference G3-PSYWAVE-INTEGER-SUBSTITUTE), X24 (the literal list delta).

Engine changes under test:
- gpu_engine/transition.py: ChanceInputs.random_power (appended, default None; [B,2] uniform [0,30300), salt 2828427,
  formula_moves.random_power_chance); Psywave (formula_moves.psywave) deals max(1, floor(level * r / 100)) with
  r = 50 + v % 101, from the EXECUTING user's level, 0 on a type immunity or Wonder Guard, never crits and reads no
  ordinary damage roll; against a Substitute it removes min(substitute HP, floor(level * r / 100)) with no minimum of 1;
  the stream is saved as state.random_power_draws when the turn is suspended and replayed by the resuming step;
- gpu_engine/state.py / future_state.py: BattleState.random_power_draws [B,2] (the one saved copy) and its policy;
- gpu_engine/chance_consumers.py and phase_d_chance.py: a reachable Psywave is refused
  (RANDOM_POWER_COORDINATE_UNREGISTERED: finite_law has no random_power axis); conditional_law.py refuses a suspended
  root whose party knows Psywave (SAVED_RANDOM_POWER_UNBOUND).

Simulator (Showdown 24c80eef, Gen 3 view):
- Psywave data/moves.ts:14297-14313: basePower 0 (:14300), damageCallback (this.random(50, 151) * pokemon.level) / 100
  (:14301-14303), Special (:14304), pp 15 (:14307), flags protect / mirror / metronome (:14309, no contact), Psychic
  (:14311); accuracy 80 in the Gen 5 and earlier view (data/mods/gen5/moves.ts:651-654);
- the damageCallback value is floored by getDamage's integer handling and at least 1 against a Pokemon (X23); it returns
  at sim/battle-actions.ts:1665, after the immunity check :1660-1662 and before the crit roll :1682-1701;
- a Substitute takes getDamage's value capped at its HP (data/mods/gen4/moves.ts:1313-1320); X23 fixes the integer rule.
"""
import ast
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03 as w03  # noqa: E402
from test_gpu_engine_gen3_w03 import (  # noqa: E402
    HAS_JAX, NORMAL, PSYCHIC, SPLASH, TACKLE, ENDEAVOR, PROTECT, PSYWAVE, WONDERGUARD, hp)

DARK = w03.TYPES.index('dark')
BATONPASS = len(w03.TRANSITION_MOVES)          # appended after the W03 vocabulary (id 13)
MOVES = [*w03.TRANSITION_MOVES, 'batonpass']
N = 8
# X10: the random_power stream (gpu_engine/random_power.py).
RANDOM_POWER_BOUND, RANDOM_POWER_SALT = 30300, 2828427


def psywave(level, draw):
    """X23 against a Pokemon: max(1, floor(level * (50 + draw % 101) / 100))."""
    return max(1, level * (50 + draw % 101) // 100)


def psywave_substitute(level, draw, substitute_hp):
    """X23 truncate rule against a Substitute: min(substitute HP, floor(level * r / 100)), no minimum of 1."""
    return min(substitute_hp, level * (50 + draw % 101) // 100)


def transition_metadata():
    """The W03 metadata (Psywave row: Psychic, Special, accuracy 80, base power 0, pp 15, protect / mirror) plus Baton
    Pass (the W04 row, for the suspended-turn replay) and Psychic's immunity on Dark (the Gen 3 chart)."""
    meta = w03.transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=MOVES)
    meta['moves'] = [*meta['moves'], dict(id='batonpass', base_power=0, type=NORMAL, source_type='Normal',
                                          category='Status', pp=40, accuracy=True, priority=0, flags={'metronome': 1})]
    chart = np.asarray(meta['type_chart'])
    chart[PSYCHIC - 1, DARK - 1] = 0
    meta['type_chart'] = chart.tolist()
    return meta


def level(user=None, target=None):
    writes = []
    if user is not None:writes.append(((0, 0), user))
    if target is not None:writes.append(((1, 0), target))
    return {'level': writes}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


SUB = lambda h:{'substitute_hp': [((1, 0), h)]}
DARKNESS = {'types': [((1, 0, 0), DARK)]}
WONDER = {'ability': [((1, 0), WONDERGUARD)]}
PROTECTS = {'moves': [((1, 0, 0), PROTECT)]}


class W03bHarness(w03.StepHarness):
    """The W03 step harness over this batch's table; chance() also carries the random_power stream explicitly."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(transition_metadata())

    def chance(self, n, accuracy=0, crit=15, roll=15, power=0):
        """`power`: side 0's random_power draw per lane (int or list), or an [n, 2] array for both sides."""
        import jax.numpy as j
        base = super().chance(n, accuracy=accuracy, crit=crit, roll=roll)
        p = np.asarray(power, np.int32)
        if p.ndim < 2:
            p = np.stack([np.broadcast_to(p, (n,)), np.zeros(n, np.int32)], axis=1)
        return base._replace(random_power=j.asarray(p, j.int32))

    def play(self, s, chance, table=None, actions=None):
        import jax.numpy as j
        a = j.zeros((s.hp.shape[0], 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, a, self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m11a.json: Psywave admitted with the two refusals; the five W03 entries unchanged (no JAX)."""
    def test_psywave_entry_and_refusals(self):
        doc = w03.fragment_doc('m11a.json')
        self.assertEqual(doc['batch'], 'W03')
        moves = {e['id']: e for e in doc['moves']}
        self.assertEqual(set(moves), {*w03.BATCH_MOVES, 'psywave'})
        self.assertEqual((moves['psywave']['family'], moves['psywave']['source'], moves['psywave']['test']),
                         ('single', 'data/moves.ts:14297', 'tests/test_gpu_engine_gen3_w03b.py'))
        conditional = {c['id']: (c['kind'], c['invalid_with']) for c in doc['conditional']}
        self.assertEqual(conditional, {m: ('move', {'items': ['focusband', 'kingsrock']})
                                       for m in (*w03.BATCH_MOVES, 'psywave')})
        self.assertEqual((doc['abilities'], doc['items'], doc['retires']), ([], [], []))
        self.assertEqual(doc['noop'], {'moves': [], 'abilities': [], 'items': []})
        # No caller is admitted by this batch (W03b condition 1).
        for caller in ('metronome', 'mirrormove', 'assist', 'sleeptalk'):
            self.assertNotIn(caller, moves)


class StepSourceTests(unittest.TestCase):
    """The ChanceInputs field and the saved copy on transition.py's code (no JAX)."""
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))

    def test_random_power_is_appended_last_with_default_none(self):
        chance = next(n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef) and n.name == 'ChanceInputs')
        fields = [s for s in chance.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual([f.target.id for f in fields[-2:]], ['shed_skin', 'random_power'])
        self.assertIsInstance(fields[-1].value, ast.Constant);self.assertIsNone(fields[-1].value.value)

    def test_the_stream_is_the_registered_one(self):
        from gpu_engine import formula_moves, random_power
        self.assertEqual((random_power.RANDOM_POWER_BOUND, random_power.RANDOM_POWER_SALT),
                         (RANDOM_POWER_BOUND, RANDOM_POWER_SALT))
        self.assertIs(formula_moves.random_power_chance, random_power.random_power_chance)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(W03bHarness, unittest.TestCase):
    def test_psywave_row(self):
        f = self.table.formula_moves
        self.assertEqual(np.asarray(f.psywave).tolist(), [n == 'psywave' for n in MOVES])
        self.assertEqual(int(np.asarray(self.table.accuracy)[PSYWAVE]), 80)
        self.assertFalse(bool(np.asarray(self.table.always_hit)[PSYWAVE]))
        self.assertEqual(int(np.asarray(self.table.power)[PSYWAVE]), 0)
        self.assertEqual(int(np.asarray(self.table.type)[PSYWAVE]), PSYCHIC)
        self.assertFalse(bool(np.asarray(self.table.physical)[PSYWAVE]))
        self.assertTrue(bool(np.asarray(self.table.effects.protectable)[PSYWAVE]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DamageTests(W03bHarness, unittest.TestCase):
    def test_callback_damage_from_the_users_level_and_its_own_draw(self):
        """Side 0 (level L, its bench at 100) Psywaves side 1 (320 HP) with random_power v:
        0 L100 v0 -> r50 50; 1 L100 v100 -> r150 150; 2 L100 v101 -> r50 50 (v % 101); 3 L100 v30299 (the last value
        below the bound) -> r150 150; 4 L50 v1 -> r51 25; 5 L1 v0 -> 0.5 floored to 0, minimum 1; 6 L37 v57 -> r107 39;
        7 L1 v100 -> 1.5 -> 1, with the TARGET at level 1 (the target's level is not read)."""
        users = [100, 100, 100, 100, 50, 1, 37, 1]
        draws = [0, 100, 101, 30299, 1, 0, 57, 100]
        want = [50, 150, 50, 150, 25, 1, 39, 1]
        self.assertEqual([psywave(u, v) for u, v in zip(users, draws)], want)
        lanes = [(PSYWAVE, level(user=u, target=1 if i == 7 else None)) for i, u in enumerate(users)]
        s = self.play(self.build(lanes), self.chance(N, power=draws))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320 - w for w in want])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * N)

    def test_side_ones_column_is_not_read_by_side_zero(self):
        """The acting side reads its own column: side 1's column differs, side 0's damage does not."""
        import jax.numpy as j
        lanes = [(PSYWAVE, {})] * N
        state = self.build(lanes)
        a = np.zeros((N, 2), np.int32);a[:, 0] = 100
        b = a.copy();b[:, 1] = np.arange(N) * 1000
        sa = self.play(state, self.chance(N)._replace(random_power=j.asarray(a)))
        sb = self.play(state, self.chance(N)._replace(random_power=j.asarray(b)))
        self.assertEqual(self.at(sa, 'hp', 1).tolist(), [170] * N)
        np.testing.assert_array_equal(np.asarray(sa.hp), np.asarray(sb.hp))

    def test_immunity_wonder_guard_protect_and_accuracy(self):
        """0 a Dark target is immune (Psychic on Dark, sim/battle-actions.ts:1660-1662); 1 Wonder Guard on a Normal
        target blocks (Psychic is neutral); 2 Protect; 3 roll 79 hits and 4 roll 80 misses (accuracy 80 at the declared
        threshold); 5 a Dark target behind a Substitute keeps it; 6 a miss behind a Substitute keeps it; 7 Tackle into
        Wonder Guard (control)."""
        threshold = self.m.accuracy_count(80, 0, 0)
        self.assertEqual(threshold, 80)
        lanes = [(PSYWAVE, DARKNESS), (PSYWAVE, WONDER), (PSYWAVE, PROTECTS), (PSYWAVE, {}), (PSYWAVE, {}),
                 (PSYWAVE, merge(DARKNESS, SUB(80))), (PSYWAVE, SUB(80)), (TACKLE, WONDER)]
        s = self.play(self.build(lanes), self.chance(N, accuracy=[0, 0, 0, 79, 80, 0, 80, 0], power=100))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320, 320, 170, 320, 320, 320, 320])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [0, 0, 0, 0, 0, 80, 80, 0])

    def test_accuracy_partitions_at_the_declared_threshold(self):
        s = self.play(self.build([(PSYWAVE, {})] * 100), self.chance(100, accuracy=list(range(100)), power=0))
        self.assertEqual((self.at(s, 'hp', 1) < 320).tolist(), [r < 80 for r in range(100)])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SubstituteTruncateTests(W03bHarness, unittest.TestCase):
    def test_truncate_rule(self):
        """X23 against an 80-HP Substitute (the holder keeps 320 in every lane: no spillover):
        0 L50 v1: floor(25.5) = 25 -> 55; 1 L1 v0: floor(0.5) = 0, NO minimum of 1 -> the Substitute keeps 80 (a
        successful absorbed hit that changes nothing); 2 L1 v100: floor(1.5) = 1 -> 79; 3 L100 v100: 150 breaks it, 0
        left and nothing spills; 4 L100 v0 on a 50-HP Substitute: exactly 50 breaks it; 5 L3 v16: floor(1.98) = 1 -> 79;
        6 L1 v50: floor(1.0) = 1 -> 79; 7 control without a Substitute, L1 v0: the minimum 1 applies to the Pokemon."""
        cases = [(50, 1, 80), (1, 0, 80), (1, 100, 80), (100, 100, 80), (100, 0, 50), (3, 16, 80), (1, 50, 80)]
        self.assertEqual([psywave_substitute(*c) for c in cases], [25, 0, 1, 80, 50, 1, 1])
        lanes = [(PSYWAVE, merge(level(user=u), SUB(h))) for u, _, h in cases] + [(PSYWAVE, level(user=1))]
        s = self.play(self.build(lanes), self.chance(N, power=[v for _, v, _ in cases] + [0]))
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [55, 80, 79, 0, 0, 79, 79, 0])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320] * 7 + [319])

    def test_certified_minimum_against_a_substitute_is_floor_level_over_two(self):
        """The lowest roll (r = 50, v = 0) removes floor(level / 2) from a large Substitute, 0 at level 1."""
        levels = [1, 2, 3, 37, 50, 51, 99, 100]
        self.assertEqual([psywave_substitute(L, 0, 200) for L in levels], [L // 2 for L in levels])
        lanes = [(PSYWAVE, merge(level(user=L), SUB(200))) for L in levels]
        s = self.play(self.build(lanes), self.chance(N, power=0))
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [200 - L // 2 for L in levels])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320] * N)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceReadTests(W03bHarness, unittest.TestCase):
    def test_psywave_reads_neither_the_crit_nor_the_damage_roll(self):
        """The same Psywave lanes under different crit / damage-roll columns are bitwise the same state, except the saved
        INPUT draws on the one lane a KO pauses (checked against the inputs, as in tests/test_gpu_engine_gen3_w03.py)."""
        lanes = [(PSYWAVE, {}), (PSYWAVE, level(user=50)), (PSYWAVE, SUB(80)), (PSYWAVE, hp(target=1)),
                 (PSYWAVE, level(user=1)), (PSYWAVE, merge(level(user=1), SUB(80))), (PSYWAVE, DARKNESS),
                 (PSYWAVE, level(user=37))]
        draws = [100, 1, 0, 5, 0, 0, 100, 57]
        state = self.build(lanes)
        base_chance = self.chance(N, crit=15, roll=15, power=draws)
        base = self.play(state, base_chance)
        paused = np.asarray(base.pending_residual)
        self.assertEqual(paused.tolist(), [False, False, False, True, False, False, False, False])
        for crit, roll in ((0, 0), (0, 15), (15, 0), (7, 9)):
            chance = self.chance(N, crit=crit, roll=roll, power=draws)
            other = self.play(state, chance)
            for field in base._fields:
                if field == 'residual_draws':
                    continue
                with self.subTest(crit=crit, roll=roll, field=field):
                    np.testing.assert_array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field)))
            for out, inputs in ((base, base_chance), (other, chance)):
                np.testing.assert_array_equal(np.asarray(out.residual_draws),
                                              np.where(paused[:, None, None], np.asarray(inputs.draws), 0))

    def test_the_draw_changes_psywave_and_nothing_else(self):
        """Negative control: a different random_power column changes Psywave's damage; Tackle, Endeavor and Splash lanes
        are bitwise the same state under any random_power (no lane pauses, so the saved copy stays 0)."""
        import jax.numpy as j
        psy = self.build([(PSYWAVE, {})] * N)
        a = self.at(self.play(psy, self.chance(N, power=0)), 'hp', 1)
        b = self.at(self.play(psy, self.chance(N, power=100)), 'hp', 1)
        self.assertEqual((a.tolist(), b.tolist()), ([270] * N, [170] * N))
        others = self.build([(TACKLE, {}), (ENDEAVOR, hp(100, 320)), (SPLASH, {}), (TACKLE, SUB(30))] * 2)
        x = self.play(others, self.chance(N, power=0))
        y = self.play(others, self.chance(N)._replace(random_power=j.asarray(
            np.arange(2 * N, dtype=np.int32).reshape(N, 2) * 1777 % RANDOM_POWER_BOUND)))
        self.assertFalse(np.asarray(x.pending_residual).any())
        for field in x._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(x, field)), np.asarray(getattr(y, field)))
        np.testing.assert_array_equal(np.asarray(x.random_power_draws), np.zeros((N, 2), np.int32))

    def test_a_caller_without_the_stream_gets_the_sampled_one(self):
        """ChanceInputs.random_power None: the step draws formula_moves.random_power_chance from its split keys, the value
        sample_chance_inputs would supply, in [0, 30300)."""
        import jax
        import jax.numpy as j
        from gpu_engine import formula_moves
        state = self.build([(PSYWAVE, {})] * N)
        keys = jax.vmap(lambda key:jax.random.split(key, 2))(state.keys)[:, 1]
        sampled = np.asarray(formula_moves.random_power_chance(keys))
        self.assertEqual(sampled.shape, (N, 2))
        self.assertTrue(((sampled >= 0) & (sampled < RANDOM_POWER_BOUND)).all())
        full = self.t.sample_chance_inputs(state)
        np.testing.assert_array_equal(np.asarray(full.random_power), sampled)
        # The step with random_power None equals the step given that sampled value explicitly.
        explicit = self.chance(N)._replace(random_power=j.asarray(sampled))
        implicit = self.chance(N)._replace(random_power=None)
        a, b = self.play(state, explicit), self.play(state, implicit)
        np.testing.assert_array_equal(np.asarray(a.hp), np.asarray(b.hp))
        self.assertEqual(self.at(a, 'hp', 1).tolist(), [320 - psywave(100, int(v)) for v in sampled[:, 0]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspendedReplayTests(W03bHarness, unittest.TestCase):
    """X10 / g01_multi_hit.md 3.3: the one saved suspended-turn copy. Lanes 0-3: side 0 (faster) uses Baton Pass, side
    1's Psywave (level 40) stays queued, the turn pauses; side 0 passes to bench slot 1 (action 4) and the resuming step
    runs the queued Psywave into the entrant. Lane 4 (control): side 0 Splash, no pause."""
    LANES = [(BATONPASS, {'moves': [((1, 0, 0), PSYWAVE)], 'level': [((1, 0), 40)]})] * 4 \
        + [(SPLASH, {'moves': [((1, 0, 0), PSYWAVE)], 'level': [((1, 0), 40)]})]
    A = np.asarray([[0, 0], [0, 100], [0, 57], [0, 30299], [0, 7]], np.int32)
    B = np.asarray([[0, 100], [0, 0], [0, 3], [0, 1], [0, 9]], np.int32)

    def pause(self):
        import jax.numpy as j
        chance = self.chance(5)._replace(random_power=j.asarray(self.A))
        return self.play(self.build(self.LANES), chance)

    def test_the_saved_copy_is_the_input_on_paused_lanes_only(self):
        paused = self.pause()
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True] * 4 + [False])
        self.assertEqual(np.asarray(paused.random_power_draws).dtype, np.int32)
        np.testing.assert_array_equal(np.asarray(paused.random_power_draws),
                                      np.where(np.asarray([True] * 4 + [False])[:, None], self.A, 0))
        # The control lane's Psywave already ran on the first step: 40 * 57 // 100 = 22.
        self.assertEqual(self.at(paused, 'hp', 0)[4], 320 - psywave(40, 7))

    def test_the_resumed_psywave_reads_the_saved_copy_not_the_fresh_draw(self):
        import jax.numpy as j
        paused = self.pause()
        actions = [[4, 0]] * 4 + [[0, 0]]
        fresh = self.chance(5)._replace(random_power=j.asarray(self.B))
        resumed = self.play(paused, fresh, actions=actions)
        self.assertFalse(np.asarray(resumed.pending_residual).any())
        self.assertEqual(np.asarray(resumed.active)[:4, 0].tolist(), [1] * 4)
        want = [320 - psywave(40, int(v)) for v in self.A[:4, 1]]
        self.assertEqual(want, [300, 260, 278, 260])
        self.assertEqual(np.asarray(resumed.hp)[:4, 0, 1].tolist(), want)
        # Negative control: replacing the saved copy with B (fresh input A) makes the queued Psywave follow B.
        swapped = self.play(paused._replace(random_power_draws=j.asarray(np.where(
            np.asarray([True] * 4 + [False])[:, None], self.B, 0))), self.chance(5)._replace(random_power=j.asarray(self.A)),
            actions=actions)
        self.assertEqual(np.asarray(swapped.hp)[:4, 0, 1].tolist(), [320 - psywave(40, int(v)) for v in self.B[:4, 1]])
        self.assertEqual(np.asarray(resumed.random_power_draws).tolist(), [[0, 0]] * 5)


class StateLayoutTests(unittest.TestCase):
    """The saved copy's state field and its future_state policy (no JAX for the policy tables)."""
    def test_state_field_and_policy(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        state = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        fields = [s.target.id for s in state.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual(fields[-2:], ['mist_counter', 'random_power_draws'])
        source = (ROOT / 'gpu_engine' / 'future_state.py').read_text(encoding='utf-8')
        self.assertIn('RANDOM_POWER_FIELD = "random_power_draws"', source)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_future_state_classifies_the_field(self):
        from gpu_engine import future_state
        self.assertEqual(future_state.RANDOM_POWER_FIELD, 'random_power_draws')
        self.assertIn('random_power', future_state.FIELD_POLICY['random_power_draws'])
        self.assertIn('random_power', future_state.NATIVE_PATHS['random_power_draws'][0])


class PlannerPredicateTests(unittest.TestCase):
    """The planners' and conditional_law's Psywave reachability predicates on host tables (no JAX)."""
    def test_selected_closure_predicate(self):
        from gpu_engine import chance_consumers, phase_d_chance
        t = {'formula_moves': {'psywave': [False, False, True, False]}}
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertTrue(planner._random_power_reachable(t, [{2}, set()]))
                self.assertTrue(planner._random_power_reachable(t, [{1}, {3, 2}]))
                self.assertFalse(planner._random_power_reachable(t, [{1, 3}, {0}]))
                self.assertFalse(planner._random_power_reachable({}, [{2}, {2}]))
                self.assertFalse(planner._random_power_reachable({'formula_moves': {}}, [{2}, set()]))
                self.assertIn('random_power', planner._RANDOM_POWER_REFUSAL)

    def test_suspended_root_predicate(self):
        from gpu_engine import conditional_law
        party = lambda move:[[move, 0, 0, 0]] + [[1, 0, 0, 0]] * 5
        t = {'formula_moves': {'psywave': [False, False, True]}}
        self.assertTrue(conditional_law._saved_random_power_reachable(t, {'moves': [party(1), party(2)]}))
        self.assertFalse(conditional_law._saved_random_power_reachable(t, {'moves': [party(1), party(1)]}))
        self.assertFalse(conditional_law._saved_random_power_reachable({}, {'moves': [party(2), party(2)]}))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerRefusalTests(unittest.TestCase):
    """Through the real planners (the W03 FormulaPlannerTests construction): a reachable Psywave is refused with
    RANDOM_POWER_COORDINATE_UNREGISTERED; Tackle from the same root still plans (control).

    Like the W03 planner tests, these return CONSUMER_SOURCE_DRIFT until the runner refreshes the planners' source pins
    for this batch's transition.py / state.py edits."""
    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, formula_moves, future_state, phase_d_chance
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.formula, cls.mapping = formula_moves, future_state
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, move):
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        if 'psywave' not in names:
            names += ['psywave']
        data['moves'][0][0][0] = names.index(move)
        slots = [names[m] for m in data['moves'][1][0]]
        actions = (0, slots.index('splash'))
        t = self.table(meta)
        t['accuracy'][names.index('psywave')] = 80
        t['power'][names.index('psywave')] = 0
        real = self.formula.from_metadata({'vocabulary': dict(moves=names)})
        t['formula_moves'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            return planner.plan_for_state(data, None, actions, t, meta, cap=100_000_000)

    def test_psywave_is_refused_and_tackle_plans(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                refused = self.plan(planner, 'psywave')
                self.assertIsInstance(refused, self.mapping.Refused)
                self.assertEqual([g.code for g in refused.gaps], ['RANDOM_POWER_COORDINATE_UNREGISTERED'])
                self.assertIsInstance(self.plan(planner, 'tackle'), planner.ConsumerPlan)


if __name__ == '__main__':
    unittest.main()
