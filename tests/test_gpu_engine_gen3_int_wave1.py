"""Gen 3 wave-1 integration (W13 binding of the residual_ties coordinate, with W15 merged).

Covers the integration TASK's item 7:
- the pre-W13 ChanceInputs streams stay bit-identical to the predecessor (34576d9e8c) for fixed keys, against the same
  independent reference tests/test_gpu_engine_gen3_w13.py pastes (PREDECESSOR_STREAM_REFERENCE);
- every stream salt is distinct (the sampled streams' literal salts and every module-level *_SALT constant);
- the new stream's exact reference samples against the frozen, reviewer-accepted RESIDUAL_TIES_REFERENCE (produced
  independently on unmodified source by the runner in the test's docstring), beside an independent law copy;
- a mixed suspension (saved random_power_draws AND saved residual_tie_draws differ from the fresh inputs) resumes from the
  saved copies, and a mutation restoring from the fresh input is detected; a repeated suspension keeps the original
  blocks;
- intermediate-layout decode (the complete W03b layout zero-fills the residual_ties copy; the leaf on an older layout,
  a partial layout and a malformed leaf refuse), ChanceControl.begin's saved-vs-input selection, the optional appended
  ChanceInputs field in device_recorded_reencoding / v5_hypothetical_batch / effect_probe, ordinary_panel's layout gate,
  and conditioned_future's saved-bank validator and required keyword-only `saved_residual_ties`;
- cross tests: Tri Attack's brn / par / frz with residual ordering, Present's heal against Ingrain / Curse residuals,
  and W13's device-public hook sites unchanged by W15.
Real planner cases (replacing W13's refusal-only assertions) are in tests/test_gpu_engine_gen3_w13.py PlannerTests /
PlannerPredicateTests.

Gen 3 wave 2 (W05 multi-hit refit on K, VERDICT-W05-DESIGN Q3, Q4, Q5, Q7, Q8): the current layout is extended, not
relaxed. ChanceInputs gains `multihit` at position 10 after K's ten fields; BattleState gains `multihit_draws` at 83;
STATE_SCHEMAS gains the 84-field current generation ahead of K's complete 83-field one (PRE_MULTIHIT_FIELDS), which stays
an accepted historical generation and keeps its own residual_ties copy; `_complete_key` requires the keyword-only
`saved_multihit` after `saved_residual_ties`; Baton's SUSPENSION_FIELDS ends with `multihit_draws`; the lexical Nightmare
snapshot / sync count is the reviewed (14, 14). K's ten-field blocks, K's key negatives and K's refusals are kept as
their own cases; the multihit-only negatives are separate. The repeated-pause control also carries the multihit bank
through two pauses of ONE action turn (the move-KO and the hazard-KO replacement pause), beside K's two saved blocks.

Gen 3 wave 5 (W06 locked moves, M03): extended the same way, after W05's additions (ChanceInputs `lock_fatigue` at 11, ten
BattleState lock leaves at 84-93, a prepended 94-field generation, a third required saved bank, column 3 of residual_ties).

Nothing in this file has been run by its author.
"""
import ast
import importlib.util
import inspect
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w13 as w13  # noqa: E402  (module attribute access only: its TestCases are not re-collected)

HAS_JAX = bool(importlib.util.find_spec('jax'))
NONE_, PAR, BRN, FRZ = 0, 1, 2, 6            # gpu_engine/mechanics.py status codes (as tests/test_gpu_engine_gen3_w15.py)

# Gen 3 batch W05 (VERDICT-W05-DESIGN Q2, frozen and reviewed): the multihit stream's per-column bounds, restated here
# from the ruling, not read from the implementation under test. A bank is [seat][column], 2 x 20.
W05_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
W05_ZERO = [[0] * 20, [0] * 20]
# Gen 3 batch W21's two required _complete_key banks at their neutral values (no Quick Claw roll; the zero held_extra copy).
W21_KEY = dict(saved_quick_claw=-1, saved_held_extra=((0,) * 15,) * 2)
W05_BANK = [[bound - 1 for bound in W05_BOUNDS], [column % 4 for column in range(20)]]   # every column's top; small values


# Gen 3 batch W26's five state leaves, declared after W05's multihit_draws.
W26_LEAVES = ('mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws')


def _w05_banks(shift, lanes=3):
    """A [lane][seat][column] multihit input inside W05_BOUNDS: cell = (column + 3 * seat + 5 * lane + shift) % bound.
    Every bound is 4 or more and none divides 1, 2 or 3, so two shifts 1 or 2 apart differ in EVERY cell, and the two
    seats of one lane differ in every cell (distinct banks for both seats)."""
    bounds = np.asarray(W05_BOUNDS, np.int32)
    lane, seat, column = np.meshgrid(np.arange(lanes), np.arange(2), np.arange(20), indexing='ij')
    return ((column + 3 * seat + 5 * lane + shift) % bounds[column]).astype(np.int32)


# ---------------------------------------------------------------------------------------------------------------------
# Streams.

class OldStreamTests(unittest.TestCase):
    """The nine pre-W13 fields against the predecessor reference (the same literal the W13 test pastes)."""

    def test_reference_is_the_predecessor_and_has_no_new_field(self):
        ref = w13.PREDECESSOR_STREAM_REFERENCE
        self.assertTrue(ref['revision'].startswith(w13.PREDECESSOR_COMMIT))
        self.assertEqual(set(ref) - {'revision'}, {'keys', *w13.PREDECESSOR_STREAM_FIELDS})
        self.assertNotIn('residual_ties', ref)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_old_streams_bit_identical(self):
        import jax.numpy as j
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        ref = w13.PREDECESSOR_STREAM_REFERENCE
        state = empty_state(4, seed=1313)
        state = state._replace(replacement_count=j.arange(4, dtype=state.replacement_count.dtype))
        np.testing.assert_array_equal(np.asarray(state.keys), np.asarray(ref['keys'], dtype=np.asarray(state.keys).dtype))
        sampled = transition.sample_chance_inputs(state)
        # K's ten-field prefix exactly (the predecessor's nine, then W13's residual_ties at 9), then W05..W27.
        self.assertEqual(transition.ChanceInputs._fields[:10], (*w13.PREDECESSOR_STREAM_FIELDS, 'residual_ties'))
        self.assertEqual(transition.ChanceInputs._fields[10:],
                         ('multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra',
                          'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        for field in w13.PREDECESSOR_STREAM_FIELDS:
            with self.subTest(field=field):
                got = np.asarray(getattr(sampled, field))
                want = np.asarray(ref[field])
                self.assertEqual(got.shape, want.shape)
                np.testing.assert_array_equal(got, want.astype(got.dtype))


class SaltTests(unittest.TestCase):
    """Every salt distinct (source text; no JAX)."""

    def salts(self):
        found = {}
        for path in sorted((ROOT / 'gpu_engine').glob('*.py')):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                targets = node.targets[0]
                names = [targets] if isinstance(targets, ast.Name) else list(getattr(targets, 'elts', ()))
                values = [node.value] if isinstance(targets, ast.Name) else list(getattr(node.value, 'elts', ()))
                for name, value in zip(names, values):
                    if (isinstance(name, ast.Name) and name.id.endswith('_SALT') and isinstance(value, ast.Constant)
                            and type(value.value) is int):
                        found.setdefault(name.id, set()).add(value.value)
        return found

    def test_named_salts_are_consistent_and_distinct(self):
        found = self.salts()
        for name, values in found.items():
            self.assertEqual(len(values), 1, f'{name} restated with different values: {values}')
        self.assertEqual(found['RESIDUAL_TIES_SALT'], {3872983})
        self.assertEqual(found['RANDOM_POWER_SALT'], {2828427})
        self.assertEqual(found['MULTIHIT_SALT'], {2645751})          # W05, frozen by VERDICT-W05-DESIGN Q2
        self.assertEqual(found['DELAYED_ACCURACY_SALT'], {3741657})  # W08
        self.assertEqual(found['LOCK_FATIGUE_SALT'], {4358898})      # W06 (M03.R8 P4)
        self.assertEqual(len(found['ITEM_PICK_SALT']), 1)            # W19 (wave 6); distinctness is checked below
        self.assertEqual((found['QUICK_CLAW_SALT'], found['HELD_EXTRA_SALT']), ({3464101}, {4242640}))   # W21 (I4.R5)
        self.assertEqual(found['CRIT_THIRD_SALT'], {3605551})        # W18 (WIRE-RULINGS W18, G8 binding text)
        self.assertEqual(found['CONVERSION_TYPE_SALT'], {4472135})   # W26 (WIRE-RULINGS X17)
        self.assertEqual(found['BOUNCE_ACCURACY_SALT'], {4582575})   # W27 (WIRE-RULINGS G9)
        by_value = {}
        for name, values in found.items():
            by_value.setdefault(next(iter(values)), set()).add(name)
        self.assertEqual({v: n for v, n in by_value.items() if len(n) > 1}, {}, 'two named streams share a salt')

    def test_sampled_literals_are_distinct_from_every_named_salt(self):
        source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        body = source[source.index('def sample_chance_inputs'):source.index('def action_mask')]
        literals = {271828, 1618033, 1414213, 314159}
        for value in literals:
            self.assertIn(str(value), body)
        self.assertIn('982451653', body)                     # entry_ties: 982451653 + replacement_count
        found = self.salts()
        named = {next(iter(v)) for v in found.values()}
        # The one overlap is the same stream named: fidelity.PHAZING_SALT restates the phazing literal 271828.
        self.assertEqual(found.get('PHAZING_SALT'), {271828})
        self.assertEqual(literals & named, {271828})
        # replacement_count is small (at most five faint replacements per side): no named salt falls in its window.
        self.assertTrue(all(not 982451653 <= v <= 982451653 + 64 for v in named))


class NewStreamReferenceTests(unittest.TestCase):
    def test_residual_ties_reference_literal_is_frozen(self):
        """The accepted literal itself (no JAX): four lanes of eight 0/1 ties, exactly as the reviewer accepted it."""
        self.assertEqual(len(RESIDUAL_TIES_REFERENCE), 4)
        self.assertTrue(all(len(row) == 8 and set(row) <= {0, 1} for row in RESIDUAL_TIES_REFERENCE))
        self.assertEqual(RESIDUAL_TIES_REFERENCE[0], [0, 1, 0, 0, 1, 1, 1, 0])
        self.assertEqual(RESIDUAL_TIES_REFERENCE[3], [1, 1, 1, 1, 1, 0, 1, 0])

    def test_residual_ties_exact_reference_samples(self):
        """The sampled stream against the accepted independent reference RESIDUAL_TIES_REFERENCE (below; produced on a
        cluster CPU job from unmodified source by the reviewer-accepted command, never regenerated here):
            python -B -c "from gpu_engine import transition; from gpu_engine.state import empty_state; import jax.numpy as j, json; s = empty_state(4, seed=1313); s = s._replace(replacement_count=j.arange(4, dtype=s.replacement_count.dtype)); print(json.dumps(transition.sample_chance_inputs(s).residual_ties.tolist()))"
        """
        if not HAS_JAX:
            self.skipTest('requires JAX (the reference itself is present)')
        import jax.numpy as j
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        s = empty_state(4, seed=1313)
        s = s._replace(replacement_count=j.arange(4, dtype=s.replacement_count.dtype))
        np.testing.assert_array_equal(np.asarray(transition.sample_chance_inputs(s).residual_ties),
                                      np.asarray(RESIDUAL_TIES_REFERENCE, np.int32))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_residual_ties_law_against_an_independent_copy(self):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        s = empty_state(4, seed=1313)
        split = jax.vmap(lambda key: jax.random.split(key, 2))(s.keys)[:, 1]
        copy = jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, 3872983), (8,), 0, 2))(split)
        got = np.asarray(transition.sample_chance_inputs(s).residual_ties)
        self.assertEqual(got.shape, (4, 8))
        np.testing.assert_array_equal(got, np.asarray(copy))


# Accepted by the wave-1 closure verdict (section 2): the literal printed by the command in
# test_residual_ties_exact_reference_samples' docstring on unmodified source. Frozen: never produced by this test.
RESIDUAL_TIES_REFERENCE = [
    [0, 1, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0, 1, 1, 1],
    [1, 1, 1, 0, 0, 0, 1, 1],
    [1, 1, 1, 1, 1, 0, 1, 0],
]


# ---------------------------------------------------------------------------------------------------------------------
# Suspension.

class MixedHarness(w13.StepHarness):
    def chance(self, n, accuracy=0, crit=15, roll=15, ties=None, power=None, secondary=99, multihit=None):
        import jax.numpy as j
        out = super().chance(n, accuracy, crit, roll, ties)
        rp = np.zeros((n, 2), np.int32) if power is None else np.asarray(power, np.int32).reshape(n, 2)
        out = out._replace(random_power=j.asarray(rp), secondary=j.full((n, 2), secondary, j.int32))
        if multihit is None:                       # unchanged for every earlier caller: the step derives it from the keys
            return out
        return out._replace(multihit=j.asarray(np.asarray(multihit, np.int32).reshape(n, 2, 20)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MixedSuspensionTests(MixedHarness, unittest.TestCase):
    """W13's SuspendedReplayTests lanes (a Baton Pass pause; the Curse pair at the resumed residual reads column 2) with a
    random_power input as well. Saved: A and R; fresh on resume: 1 - A and R2 (all different)."""
    A = w13.SuspendedReplayTests.A
    R = np.asarray([[123, 4567], [29999, 1], [77, 88]], np.int32)
    R2 = np.asarray([[30000, 2], [5, 30299], [9, 10]], np.int32)
    PAUSED = np.asarray([[True], [True], [False]])

    def test_resume_reads_both_saved_copies_and_a_fresh_restore_is_detected(self):
        import jax.numpy as j
        paused = self.play(self.build(w13.SuspendedReplayTests.LANES), self.chance(3, ties=self.A, power=self.R))
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True, True, False])
        np.testing.assert_array_equal(np.asarray(paused.residual_tie_draws), np.where(self.PAUSED, self.A, 0))
        np.testing.assert_array_equal(np.asarray(paused.random_power_draws), np.where(self.PAUSED, self.R, 0))
        self.assertFalse((np.where(self.PAUSED, self.A, 0) == np.where(self.PAUSED, 1 - self.A, 0))[:2].all())
        actions = [[4, 0], [4, 0], [0, 0]]
        resumed = self.play(paused, self.chance(3, ties=1 - self.A, power=self.R2), actions=actions)
        self.assertEqual(np.asarray(resumed.hp)[:2, 0, 1].tolist(), [220, 300])      # the saved column 2
        # Mutation "restore from the fresh input": the saved copies replaced by the fresh ones flips the Curse order.
        mutated = paused._replace(residual_tie_draws=j.asarray(np.where(self.PAUSED, 1 - self.A, 0), j.int32),
                                  random_power_draws=j.asarray(np.where(self.PAUSED, self.R2, 0), j.int32))
        wrong = self.play(mutated, self.chance(3, ties=1 - self.A, power=self.R2), actions=actions)
        self.assertNotEqual(np.asarray(wrong.hp)[:2, 0, 1].tolist(), np.asarray(resumed.hp)[:2, 0, 1].tolist())
        # Completed: both copies zero on every lane.
        self.assertEqual(np.asarray(resumed.residual_tie_draws).tolist(), [[0] * 8] * 3)
        self.assertEqual(np.asarray(resumed.random_power_draws).tolist(), [[0, 0]] * 3)

    # Gen 3 wave 2 (W05, repeated suspension of ONE action turn): the multihit inputs of the repeated-pause controls.
    # M1 is saved at pause 1; M2 is the contradictory fresh input at the replacement pause (every cell differs from M1);
    # M3 is the fresh input at completion and the changed saved bank of the negative (every cell differs from M1).
    M1, M2, M3 = _w05_banks(1), _w05_banks(2), _w05_banks(3)

    def check_bank_inputs(self):
        """The inputs themselves (not the engine): in bounds, both seats distinct, the fresh banks contradict M1 in all
        forty cells of every lane."""
        bounds = np.asarray(W05_BOUNDS)
        for bank in (self.M1, self.M2, self.M3):
            self.assertEqual((bank.shape, bank.dtype), ((3, 2, 20), np.dtype(np.int32)))
            self.assertTrue(((bank >= 0) & (bank < bounds)).all())
            self.assertTrue((bank[:, 0] != bank[:, 1]).all())
        self.assertTrue((self.M1 != self.M2).all())
        self.assertTrue((self.M1 != self.M3).all())

    def assert_saved_blocks(self, state, ties, power, bank):
        """K's two inherited saved blocks and the W05 bank, all forty cells of each paused lane; zero on the control."""
        np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), np.where(self.PAUSED, ties, 0))
        np.testing.assert_array_equal(np.asarray(state.random_power_draws), np.where(self.PAUSED, power, 0))
        got = np.asarray(state.multihit_draws)
        self.assertEqual((got.shape, got.dtype), ((3, 2, 20), np.dtype(np.int32)))
        np.testing.assert_array_equal(got, np.where(self.PAUSED[:, :, None], bank, 0))

    def assert_cleared(self, state):
        """Completion: no pending turn, no queued action, and all three saved blocks zero on every lane."""
        self.assertEqual(np.asarray(state.pending_residual).tolist(), [False] * 3)
        self.assertEqual(np.asarray(state.queued_actor).tolist(), [-1] * 3)
        self.assertEqual(np.asarray(state.residual_tie_draws).tolist(), [[0] * 8] * 3)
        self.assertEqual(np.asarray(state.random_power_draws).tolist(), [[0, 0]] * 3)
        self.assertEqual(np.asarray(state.multihit_draws).tolist(), [W05_ZERO] * 3)

    def test_repeated_suspension_keeps_both_original_blocks(self):
        """W13's RepeatedPauseTests lanes: pause 1 saves (A, R); resume 1 with fresh (1 - A, R2) pauses again; both saved
        copies are still (A, R), never the fresh inputs (which a restore-from-fresh would carry).

        Gen 3 wave 2 (W05): the same ONE action turn also carries the multihit bank. Pause 1 (the Baton Pass) saves M1,
        distinct for both seats; resume 1 supplies the contradictory fresh M2 and the queued Tackle KOs the recipient (the
        replacement pause, pause 2): all forty cells of M1 survive on each paused lane beside K's (A, R). A different
        bank saved at pause 1 is what pause 2 carries (the changed saved-state negative). Resume 2 (the replacement)
        completes the turn and clears all three blocks. The queued Tackle runs once, at resume 1, and is not replayed."""
        import jax.numpy as j
        self.check_bank_inputs()
        first = self.play(self.build(w13.RepeatedPauseTests.LANES),
                          self.chance(3, ties=self.A, power=self.R, multihit=self.M1))
        self.assertEqual(np.asarray(first.pending_residual).tolist(), [True, True, False])
        self.assert_saved_blocks(first, self.A, self.R, self.M1)
        self.assertEqual(np.asarray(first.queued_actor).tolist(), [1, 1, -1])         # side 1's Tackle stays queued
        self.assertEqual(np.asarray(first.pp)[:2, 1, 0, 0].tolist(), [10, 10])        # ... and has not run
        resume = [[4, 0], [4, 0], [0, 0]]
        second = self.play(first, self.chance(3, ties=1 - self.A, power=self.R2, multihit=self.M2), actions=resume)
        self.assertEqual(np.asarray(second.pending_residual).tolist(), [True, True, False])
        np.testing.assert_array_equal(np.asarray(second.residual_tie_draws), np.where(self.PAUSED, self.A, 0))
        np.testing.assert_array_equal(np.asarray(second.random_power_draws), np.where(self.PAUSED, self.R, 0))
        self.assertFalse(np.array_equal(np.asarray(second.random_power_draws), np.where(self.PAUSED, self.R2, 0)))
        # W05: the second pause of the same turn (a faint replacement request), all forty original cells per paused lane.
        self.assertEqual(np.asarray(second.active)[:, 0].tolist(), [1, 1, 0])
        self.assertEqual(np.asarray(second.hp)[:2, 0, 1].tolist(), [0, 0])            # the recipient fainted
        self.assertEqual(np.asarray(second.replacement_count).tolist(), [1, 1, 0])
        self.assert_saved_blocks(second, self.A, self.R, self.M1)
        self.assertFalse((np.asarray(second.multihit_draws)[:2] == self.M2[:2]).any())  # no cell from the fresh bank
        self.assertEqual(np.asarray(second.queued_actor).tolist(), [-1, -1, -1])      # the queued move was consumed
        self.assertEqual(np.asarray(second.pp)[:2, 1, 0, 0].tolist(), [9, 9])         # ... exactly once
        # The carry is the STATE's: a different saved copy at pause 1 survives pause 2 against the same fresh input.
        other = first._replace(random_power_draws=j.asarray(np.where(self.PAUSED, self.R2, 0), j.int32))
        carried = self.play(other, self.chance(3, ties=1 - self.A, power=self.R), actions=resume)
        np.testing.assert_array_equal(np.asarray(carried.random_power_draws), np.where(self.PAUSED, self.R2, 0))
        # W05 changed-saved-state negative: M3 saved at pause 1 instead of M1, the fresh input at resume 1 now M1 itself.
        # Pause 2 carries M3 (K's blocks untouched), so it is distinguishable from the real run in every paused cell.
        changed = first._replace(multihit_draws=j.asarray(np.where(self.PAUSED[:, :, None], self.M3, 0), j.int32))
        moved = self.play(changed, self.chance(3, ties=1 - self.A, power=self.R2, multihit=self.M1), actions=resume)
        self.assert_saved_blocks(moved, self.A, self.R, self.M3)
        self.assertTrue((np.asarray(moved.multihit_draws)[:2] != np.asarray(second.multihit_draws)[:2]).all())
        # Completion (resume 2: the replacement, bench slot 2, action 5), fresh inputs again different from the saved.
        third = self.play(second, self.chance(3, ties=1 - self.A, power=self.R2, multihit=self.M3),
                          actions=[[5, 0], [5, 0], [0, 0]])
        self.assertEqual(np.asarray(third.active)[:, 0].tolist(), [2, 2, 0])
        self.assert_cleared(third)
        self.assertEqual(np.asarray(third.pp)[:2, 1, 0, 0].tolist(), [9, 9])          # the queued Tackle not replayed

    def test_hazard_ko_replacement_pause_keeps_the_original_multihit_bank(self):
        """Gen 3 wave 2 (W05): the hazard-KO form of the same repeated pause. Lane 0 is W13's RepeatedPauseTests lane 0
        (the queued Tackle KOs the recipient); lane 1 is the same lane with three Spikes layers on side 0's field, so the
        1-HP recipient faints on entry (gpu_engine/entry.py entry_hazards: max(1, 320 * 6 // 24) = 80) and the KO CANCELS
        the queued Tackle (transition.py: "A KO cancels queued moves"; as tests/test_gpu_engine_baton.py
        test_hazard_ko_cancels_queued_move_without_copying_again). Nothing forces the cancelled move: its PP stays 10.
        Lane 2 is W13's control. Both paused lanes keep all forty cells of M1 through pause 2 against the contradictory
        fresh M2, beside K's (A, R); a changed saved bank is what pause 2 carries; completion clears all three."""
        import jax.numpy as j
        self.check_bank_inputs()
        lanes = w13.RepeatedPauseTests.LANES
        hazard = (w13.BATONPASS, w13.merge(w13.RepeatedPauseTests.BASE, {'spikes': [((0,), 3)]}))
        lanes = [lanes[0], hazard, lanes[2]]
        first = self.play(self.build(lanes), self.chance(3, ties=self.A, power=self.R, multihit=self.M1))
        self.assertEqual(np.asarray(first.pending_residual).tolist(), [True, True, False])
        self.assert_saved_blocks(first, self.A, self.R, self.M1)
        self.assertEqual(np.asarray(first.queued_actor).tolist(), [1, 1, -1])
        resume = [[4, 0], [4, 0], [0, 0]]
        second = self.play(first, self.chance(3, ties=1 - self.A, power=self.R2, multihit=self.M2), actions=resume)
        self.assertEqual(np.asarray(second.pending_residual).tolist(), [True, True, False])
        self.assertEqual(np.asarray(second.active)[:, 0].tolist(), [1, 1, 0])
        self.assertEqual(np.asarray(second.hp)[:2, 0, 1].tolist(), [0, 0])            # move KO; hazard KO
        self.assertEqual(np.asarray(second.replacement_count).tolist(), [1, 1, 0])
        self.assertEqual(np.asarray(second.queued_actor).tolist(), [-1, -1, -1])
        self.assertEqual(np.asarray(second.pp)[:2, 1, 0, 0].tolist(), [9, 10])        # ran once; cancelled by the hazard KO
        self.assert_saved_blocks(second, self.A, self.R, self.M1)
        self.assertFalse((np.asarray(second.multihit_draws)[:2] == self.M2[:2]).any())
        # Changed saved-state negative on the same lanes.
        changed = first._replace(multihit_draws=j.asarray(np.where(self.PAUSED[:, :, None], self.M3, 0), j.int32))
        moved = self.play(changed, self.chance(3, ties=1 - self.A, power=self.R2, multihit=self.M1), actions=resume)
        self.assert_saved_blocks(moved, self.A, self.R, self.M3)
        # Completion: the replacement enters (lane 1 takes Spikes again, 320 - 80), the cancelled move stays cancelled.
        third = self.play(second, self.chance(3, ties=1 - self.A, power=self.R2, multihit=self.M3),
                          actions=[[5, 0], [5, 0], [0, 0]])
        self.assertEqual(np.asarray(third.active)[:, 0].tolist(), [2, 2, 0])
        self.assertEqual(np.asarray(third.hp)[:2, 0, 2].tolist(), [320, 240])
        self.assertEqual(np.asarray(third.pp)[:2, 1, 0, 0].tolist(), [9, 10])
        self.assert_cleared(third)


# ---------------------------------------------------------------------------------------------------------------------
# Storage and decoders.

def _arrays(**overrides):
    from gpu_engine.state import empty_state
    d = {k: np.asarray(v) for k, v in empty_state(1, seed=7)._asdict().items()}
    d.update({k: np.asarray(v) for k, v in overrides.items()})
    return d


def _packet(fields, **overrides):
    d = _arrays(**overrides)
    return ({k: d[k].tolist() for k in fields},
            {k: {'shape': list(d[k].shape[1:]), 'dtype': str(d[k].dtype)} for k in fields})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LayoutDecodeTests(unittest.TestCase):
    def test_schemas(self):
        from gpu_engine import finite_gameplay_comparison as g
        from gpu_engine.state import BattleState
        self.assertEqual(g.RESIDUAL_TIES_FIELDS, ('residual_tie_draws',))
        self.assertEqual(g.PRE_RESIDUAL_TIES_FIELDS, g.PRE_RANDOM_POWER_FIELDS | frozenset(g.RANDOM_POWER_FIELDS))
        self.assertEqual(g.STATE_FIELDS, frozenset(BattleState._fields))
        # W05..W25 monotonic progression (83 -> 84 -> 89 -> 90 -> 91 -> 101 -> 103 -> 106 -> 108 -> 111 -> 113 -> 114 ->
        # 115 -> 120 -> 121 -> 127), newest first in STATE_SCHEMAS.
        self.assertEqual(g.MULTIHIT_FIELDS, ('multihit_draws',))
        self.assertEqual(g.ITEM_PICK_FIELDS, ('nature', 'item_pick_draws'))
        self.assertEqual(g.HELD_EXTRA_FIELDS, ('quick_claw_draw', 'held_extra_draws'))
        self.assertEqual(g.CRIT_THIRD_FIELDS, ('crit_third_draws',))
        self.assertEqual(g.COPY_FIELDS, W26_LEAVES)
        self.assertEqual(g.LAST_ITEM_FIELDS, ('last_item',))
        self.assertEqual(g.BOUNCE_ACCURACY_FIELDS, ('bounce_accuracy_draws',))
        self.assertEqual(g.PRE_MULTIHIT_FIELDS, g.PRE_RESIDUAL_TIES_FIELDS | frozenset(g.RESIDUAL_TIES_FIELDS))
        self.assertEqual(g.PRE_FUTURE_ATTACK_FIELDS, g.PRE_MULTIHIT_FIELDS | frozenset(g.MULTIHIT_FIELDS))
        self.assertEqual(g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS, g.PRE_FUTURE_ATTACK_FIELDS | frozenset(g.FUTURE_ATTACK_FIELDS))
        self.assertEqual(g.PRE_STOCKPILE_FIELDS, g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS | frozenset(g.ACTIVE_MOVE_ACTIONS_FIELDS))
        self.assertEqual(g.STOCKPILE_FIELDS, ('stockpile_layers',))
        self.assertEqual(g.PRE_LOCK_FIELDS, g.PRE_STOCKPILE_FIELDS | frozenset(g.STOCKPILE_FIELDS))
        self.assertEqual(g.PRE_ITEM_PICK_FIELDS, g.PRE_LOCK_FIELDS | frozenset(g.LOCK_FIELDS))
        self.assertEqual(g.PRE_RESTRICTION_FIELDS, g.PRE_ITEM_PICK_FIELDS | frozenset(g.ITEM_PICK_FIELDS))
        self.assertEqual(g.PRE_LOCK_ON_FIELDS, g.PRE_RESTRICTION_FIELDS | frozenset(g.RESTRICTION_FIELDS))
        self.assertEqual(g.PRE_PARTY_ORDER_FIELDS, g.PRE_LOCK_ON_FIELDS | frozenset(g.LOCK_ON_FIELDS))
        self.assertEqual(g.W17_FIELDS, ('fury_cutter_mult', 'fury_cutter_turns', 'party_order'))
        self.assertEqual(g.PRE_HELD_EXTRA_FIELDS, g.PRE_PARTY_ORDER_FIELDS | frozenset(g.W17_FIELDS))
        self.assertEqual(g.PRE_CRIT_THIRD_FIELDS, g.PRE_HELD_EXTRA_FIELDS | frozenset(g.HELD_EXTRA_FIELDS))
        self.assertEqual(g.PRE_LAST_ITEM_FIELDS, g.PRE_CRIT_THIRD_FIELDS | frozenset(g.CRIT_THIRD_FIELDS))
        self.assertEqual(g.PRE_COPY_FIELDS, g.PRE_LAST_ITEM_FIELDS | frozenset(g.LAST_ITEM_FIELDS))
        self.assertEqual(g.PRE_BOUNCE_ACCURACY_FIELDS, g.PRE_COPY_FIELDS | frozenset(g.COPY_FIELDS))
        self.assertEqual(g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS | frozenset(g.BOUNCE_ACCURACY_FIELDS))
        self.assertEqual(g.STATE_FIELDS, g.PRE_CALLER_FIELDS | frozenset(g.ATTACK_RECORD_FIELDS)
                         | frozenset(g.CALLER_STREAM_FIELDS))
        self.assertEqual(tuple(map(len, (g.STATE_FIELDS, g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS,
                                         g.PRE_COPY_FIELDS, g.PRE_LAST_ITEM_FIELDS, g.PRE_CRIT_THIRD_FIELDS,
                                         g.PRE_HELD_EXTRA_FIELDS, g.PRE_PARTY_ORDER_FIELDS, g.PRE_LOCK_ON_FIELDS,
                                         g.PRE_RESTRICTION_FIELDS, g.PRE_ITEM_PICK_FIELDS, g.PRE_LOCK_FIELDS,
                                         g.PRE_STOCKPILE_FIELDS, g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS,
                                         g.PRE_FUTURE_ATTACK_FIELDS, g.PRE_MULTIHIT_FIELDS))),
                         (127, 121, 120, 115, 114, 113, 111, 108, 106, 103, 101, 91, 90, 89, 84, 83))
        self.assertEqual(g.STATE_SCHEMAS, (g.STATE_FIELDS, g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS,
                                           g.PRE_COPY_FIELDS, g.PRE_LAST_ITEM_FIELDS, g.PRE_CRIT_THIRD_FIELDS,
                                           g.PRE_HELD_EXTRA_FIELDS, g.PRE_PARTY_ORDER_FIELDS, g.PRE_LOCK_ON_FIELDS,
                                           g.PRE_RESTRICTION_FIELDS, g.PRE_ITEM_PICK_FIELDS, g.PRE_LOCK_FIELDS,
                                           g.PRE_STOCKPILE_FIELDS, g.PRE_ACTIVE_MOVE_ACTIONS_FIELDS,
                                           g.PRE_FUTURE_ATTACK_FIELDS, g.PRE_MULTIHIT_FIELDS,
                                           g.PRE_RESIDUAL_TIES_FIELDS, g.PRE_RANDOM_POWER_FIELDS,
                                           g.PRE_SIDE_CONDITION_FIELDS, g.PRE_SUSPENSION_FIELDS,
                                           g.PRE_CURE_FIELDS, g.PRE_TRANSFORM_FIELDS))
        # Monotonic progression, newest first: W03b (16) -> W13 (15) -> W05 (14) -> W08 (13) -> W12 (12) -> W16 (11) ->
        # W06 (10) -> W19 (9) -> W10 (8) -> W11 (7) -> W17 (6) -> W21 (5) -> W18 (4) -> W24 (3) -> W26 (2) -> W27 (1) -> W25 (0).
        self.assertEqual(g.STATE_SCHEMAS[16] | frozenset(g.RESIDUAL_TIES_FIELDS), g.STATE_SCHEMAS[15])
        self.assertEqual(g.STATE_SCHEMAS[15] | frozenset(g.MULTIHIT_FIELDS), g.STATE_SCHEMAS[14])
        self.assertEqual(g.STATE_SCHEMAS[14] | frozenset(g.FUTURE_ATTACK_FIELDS), g.STATE_SCHEMAS[13])
        self.assertEqual(g.STATE_SCHEMAS[13] | frozenset(g.ACTIVE_MOVE_ACTIONS_FIELDS), g.STATE_SCHEMAS[12])
        self.assertEqual(g.STATE_SCHEMAS[12] | frozenset(g.STOCKPILE_FIELDS), g.STATE_SCHEMAS[11])
        self.assertEqual(g.STATE_SCHEMAS[11] | frozenset(g.LOCK_FIELDS), g.STATE_SCHEMAS[10])
        self.assertEqual(g.STATE_SCHEMAS[10] | frozenset(g.ITEM_PICK_FIELDS), g.STATE_SCHEMAS[9])
        self.assertEqual(g.STATE_SCHEMAS[9] | frozenset(g.RESTRICTION_FIELDS), g.STATE_SCHEMAS[8])
        self.assertEqual(g.STATE_SCHEMAS[8] | frozenset(g.LOCK_ON_FIELDS), g.STATE_SCHEMAS[7])
        self.assertEqual(g.STATE_SCHEMAS[7] | frozenset(g.W17_FIELDS), g.STATE_SCHEMAS[6])
        self.assertEqual(g.STATE_SCHEMAS[6] | frozenset(g.HELD_EXTRA_FIELDS), g.STATE_SCHEMAS[5])
        self.assertEqual(g.STATE_SCHEMAS[5] | frozenset(g.CRIT_THIRD_FIELDS), g.STATE_SCHEMAS[4])
        self.assertEqual(g.STATE_SCHEMAS[4] | frozenset(g.LAST_ITEM_FIELDS), g.STATE_SCHEMAS[3])
        self.assertEqual(g.STATE_SCHEMAS[3] | frozenset(g.COPY_FIELDS), g.STATE_SCHEMAS[2])
        self.assertEqual(g.STATE_SCHEMAS[2] | frozenset(g.BOUNCE_ACCURACY_FIELDS), g.STATE_SCHEMAS[1])
        self.assertEqual(g.STATE_SCHEMAS[1] | frozenset(g.CALLER_FIELDS), g.STATE_FIELDS)
        # Monotonic guard negatives: each generation's leaves on any layout older than its immediate predecessor refuse.
        for schema in g.STATE_SCHEMAS[17:]:
            self.assertNotIn(schema | frozenset(g.RESIDUAL_TIES_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[16:]:
            self.assertNotIn(schema | frozenset(g.MULTIHIT_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[2:]:
            self.assertNotIn(schema | frozenset(g.CALLER_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[17:]:
            self.assertNotIn(schema | frozenset(g.RESIDUAL_TIES_FIELDS) | frozenset(g.MULTIHIT_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[15:]:
            self.assertNotIn(schema | frozenset(g.FUTURE_ATTACK_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[14:]:
            self.assertNotIn(schema | frozenset(g.ACTIVE_MOVE_ACTIONS_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[13:]:
            self.assertNotIn(schema | frozenset(g.STOCKPILE_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[12:]:
            self.assertNotIn(schema | frozenset(g.LOCK_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[11:]:
            self.assertNotIn(schema | frozenset(g.ITEM_PICK_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[10:]:
            for leaf in g.ITEM_PICK_FIELDS:
                self.assertNotIn(schema | {leaf}, g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[10:]:
            self.assertNotIn(schema | frozenset(g.RESTRICTION_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[9:]:
            self.assertNotIn(schema | frozenset(g.LOCK_ON_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[8:]:
            self.assertNotIn(schema | frozenset(g.W17_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[6:]:
            for name in g.HELD_EXTRA_FIELDS:
                self.assertNotIn(schema | {name}, g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[7:]:
            self.assertNotIn(schema | frozenset(g.HELD_EXTRA_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[6:]:
            self.assertNotIn(schema | frozenset(g.CRIT_THIRD_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[7:]:
            self.assertNotIn(schema | frozenset(g.HELD_EXTRA_FIELDS) | frozenset(g.CRIT_THIRD_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[5:]:
            self.assertNotIn(schema | frozenset(g.LAST_ITEM_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[4:]:
            self.assertNotIn(schema | frozenset(g.COPY_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[3:]:
            self.assertNotIn(schema | frozenset(g.BOUNCE_ACCURACY_FIELDS), g.STATE_SCHEMAS)
        for schema in g.STATE_SCHEMAS[4:]:
            self.assertNotIn(schema | frozenset(g.COPY_FIELDS) | frozenset(g.BOUNCE_ACCURACY_FIELDS), g.STATE_SCHEMAS)

    def test_the_w03b_layout_and_older_zero_fill(self):
        from gpu_engine import finite_gameplay_comparison as g
        for fields in (g.PRE_RESIDUAL_TIES_FIELDS, g.PRE_RANDOM_POWER_FIELDS, g.PRE_SIDE_CONDITION_FIELDS):
            for layout_full in (False, True):
                with self.subTest(fields=len(fields), layout_full=layout_full):
                    packet, layout = _packet(fields)
                    if layout_full:
                        layout = _packet(g.STATE_FIELDS)[1]
                    state = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                    self.assertEqual(np.asarray(state.residual_tie_draws).tolist(), [[0] * 8])
                    self.assertEqual(np.asarray(state.residual_tie_draws).dtype, np.int32)
                    # W05: every layout before W05 also gains the neutral zero multihit bank.
                    self.assertEqual(np.asarray(state.multihit_draws).tolist(), [W05_ZERO])
                    self.assertEqual(np.asarray(state.multihit_draws).dtype, np.int32)
                    # W27: and the neutral zero bounce_accuracy copy.
                    self.assertEqual(np.asarray(state.bounce_accuracy_draws).tolist(), [[0, 0]])
                    self.assertEqual(np.asarray(state.bounce_accuracy_draws).dtype, np.int32)

    def test_ks_w13_layout_is_historical_keeps_its_copy_and_zero_fills_multihit(self):
        """W05: K's complete 83-field layout (the current layout before W05, an accepted historical generation) decodes
        with its own residual_ties copy kept and the neutral zero multihit bank, with its own layout or the current one."""
        from gpu_engine import finite_gameplay_comparison as g
        ties = np.asarray([[1, 0, 1, 0, 0, 0, 0, 1]], np.int32)
        for layout_full in (False, True):
            with self.subTest(layout_full=layout_full):
                packet, layout = _packet(g.PRE_MULTIHIT_FIELDS, residual_tie_draws=ties, pending_residual=np.asarray([True]))
                self.assertNotIn('multihit_draws', packet)
                if layout_full:
                    layout = _packet(g.STATE_FIELDS)[1]
                state = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), ties)
                self.assertEqual(np.asarray(state.multihit_draws).tolist(), [W05_ZERO])
                self.assertEqual(np.asarray(state.multihit_draws).dtype, np.int32)

    def test_the_current_layout_keeps_its_copy(self):
        from gpu_engine import finite_gameplay_comparison as g
        ties = np.asarray([[1, 0, 1, 0, 0, 0, 0, 1]], np.int32)
        packet, layout = _packet(g.STATE_FIELDS, residual_tie_draws=ties, pending_residual=np.asarray([True]))
        np.testing.assert_array_equal(np.asarray(g.decode_state(packet, layout).residual_tie_draws), ties)
        # W05: the current layout keeps its saved multihit copy too, beside the residual_ties copy.
        bank = np.asarray([W05_BANK], np.int32)
        packet, layout = _packet(g.STATE_FIELDS, residual_tie_draws=ties, multihit_draws=bank,
                                 pending_residual=np.asarray([True]))
        state = g.decode_state(packet, layout)
        np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), ties)
        np.testing.assert_array_equal(np.asarray(state.multihit_draws), bank)

    def test_old_layout_with_the_leaf_partial_and_malformed_refuse(self):
        from gpu_engine import finite_gameplay_comparison as g
        bad = [g.PRE_RANDOM_POWER_FIELDS | frozenset(g.RESIDUAL_TIES_FIELDS),          # leaf on the W04 layout
               g.STATE_FIELDS - frozenset(g.RANDOM_POWER_FIELDS),                       # partial current layout
               g.PRE_SIDE_CONDITION_FIELDS | frozenset(g.RESIDUAL_TIES_FIELDS)]
        for fields in bad:
            with self.subTest(fields=sorted(set(g.STATE_FIELDS) ^ set(fields))):
                packet, layout = _packet(fields)
                with self.assertRaises(ValueError):
                    g.decode_state(packet, layout)
        packet, layout = _packet(g.STATE_FIELDS)
        packet['residual_tie_draws'] = [[0] * 7]
        with self.assertRaises(ValueError):
            g.decode_state(packet, layout)
        packet, layout = _packet(g.PRE_RESIDUAL_TIES_FIELDS)
        layout['residual_tie_draws'] = {'shape': [7], 'dtype': 'int32'}                # the layout's own spec drifted
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)

    def test_the_multihit_leaf_on_an_older_layout_partial_and_malformed_refuse(self):
        """W05 only: the multihit leaf on a layout older than K's, the current layout missing K's leaf, a malformed
        current copy, and a drifted multihit spec over K's 83-field packet all refuse; none decodes as an older layout."""
        from gpu_engine import finite_gameplay_comparison as g
        bad = [g.PRE_RESIDUAL_TIES_FIELDS | frozenset(g.MULTIHIT_FIELDS),               # leaf on the W03b layout
               g.PRE_RANDOM_POWER_FIELDS | frozenset(g.RESIDUAL_TIES_FIELDS) | frozenset(g.MULTIHIT_FIELDS),
               g.STATE_FIELDS - frozenset(g.RESIDUAL_TIES_FIELDS),                      # partial current layout
               g.STATE_FIELDS - frozenset(g.MULTIHIT_FIELDS)]                           # W27: its leaf without W05's
        for fields in bad:
            with self.subTest(fields=sorted(set(g.STATE_FIELDS) ^ set(fields))):
                packet, layout = _packet(fields)
                with self.assertRaises(ValueError):
                    g.decode_state(packet, layout)
        for broken in ([[[0] * 20]], [[[0] * 19] * 2], [[[0] * 20] * 3],                     # one seat, 19 columns, 3 seats
                       [[[8] + [0] * 19, [0] * 20]], [[[0] * 19 + [4], [0] * 20]],         # column 0 / column 19 at bound
                       [[[-1] + [0] * 19, [0] * 20]], [[[0.0] * 20] * 2],                  # negative, float
                       [[[True] + [0] * 19, [0] * 20]]):                                   # a bool cell among ints
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                packet, layout = _packet(g.STATE_FIELDS)
                packet['multihit_draws'] = broken
                g.decode_state(packet, layout)
        packet, layout = _packet(g.PRE_MULTIHIT_FIELDS)
        layout['multihit_draws'] = {'shape': [2, 19], 'dtype': 'int32'}                 # the layout's own spec drifted
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)

    def test_the_declared_w16_generation_keeps_the_spec_checks(self):
        """Gen 3 wave 4 (W16): with later leaves appended, an older packet whose layout declares only one drifted later
        spec no longer reaches the spec check (that layout is not the current one, so the schema gate refuses first). The
        spec check itself is kept with the full current layout, for K's leaf and for W05's."""
        from gpu_engine import finite_gameplay_comparison as g
        self.assertEqual(g.PRE_LOCK_FIELDS - g.PRE_STOCKPILE_FIELDS, frozenset(g.STOCKPILE_FIELDS))
        self.assertEqual(g.PRE_ITEM_PICK_FIELDS - g.PRE_LOCK_FIELDS, frozenset(g.LOCK_FIELDS))
        self.assertEqual(g.PRE_RESTRICTION_FIELDS - g.PRE_ITEM_PICK_FIELDS, frozenset(g.ITEM_PICK_FIELDS))
        self.assertEqual(g.PRE_LOCK_ON_FIELDS - g.PRE_RESTRICTION_FIELDS, frozenset(g.RESTRICTION_FIELDS))
        self.assertEqual(g.PRE_PARTY_ORDER_FIELDS - g.PRE_LOCK_ON_FIELDS, frozenset(g.LOCK_ON_FIELDS))
        self.assertEqual(g.PRE_HELD_EXTRA_FIELDS - g.PRE_PARTY_ORDER_FIELDS, frozenset(g.W17_FIELDS))
        self.assertEqual(g.PRE_CRIT_THIRD_FIELDS - g.PRE_HELD_EXTRA_FIELDS, frozenset(g.HELD_EXTRA_FIELDS))
        self.assertEqual(g.PRE_LAST_ITEM_FIELDS - g.PRE_CRIT_THIRD_FIELDS, frozenset(g.CRIT_THIRD_FIELDS))
        self.assertEqual(g.PRE_COPY_FIELDS - g.PRE_LAST_ITEM_FIELDS, frozenset(g.LAST_ITEM_FIELDS))
        for fields, name, shape in ((g.PRE_RESIDUAL_TIES_FIELDS, 'residual_tie_draws', [7]),
                                    (g.PRE_MULTIHIT_FIELDS, 'multihit_draws', [2, 19]),
                                    (g.PRE_STOCKPILE_FIELDS, 'stockpile_layers', [2, 5])):
            with self.subTest(name=name):
                packet, _ = _packet(fields)
                layout = _packet(g.STATE_FIELDS)[1]
                layout[name] = {'shape': shape, 'dtype': 'int32'}
                with self.assertRaisesRegex(ValueError, f'actual state shape/type changed: {name}'):
                    g.decode_state(packet, layout)
        # W05's complete layout zero-fills the W16 leaf and keeps both saved copies.
        ties = np.asarray([[0, 1, 0, 0, 0, 0, 0, 0]], np.int32)
        bank = np.asarray([W05_BANK], np.int32)
        packet, layout = _packet(g.PRE_STOCKPILE_FIELDS, residual_tie_draws=ties, multihit_draws=bank)
        state = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
        np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), ties)
        np.testing.assert_array_equal(np.asarray(state.multihit_draws), bank)
        self.assertEqual(np.asarray(state.stockpile_layers).tolist(), [[[0] * 6] * 2])

    def test_chance_control_selects_saved_or_input(self):
        from gpu_engine import finite_gameplay_comparison as g
        saved = np.asarray([[1, 1, 0, 0, 1, 0, 1, 0]], np.int32)
        fresh = [[0, 1, 1, 1, 0, 0, 0, 1]]
        chance = dict(draws=np.zeros((1, 2, 12), int).tolist(), phazing=[[0, 0]], secondary=[[0, 0]],
                      sleep_talk=[[0, 0]], entry_ties=[[0, 0]], initial_tie=[0], residual_ties=fresh)
        with tempfile.TemporaryDirectory() as folder:
            control = object.__new__(g.ChanceControl)
            control.control = Path(folder) / 'chance.json'
            for pending, want in ((False, fresh[0]), (True, saved[0].tolist())):
                with self.subTest(pending=pending):
                    packet, layout = _packet(g.STATE_FIELDS,
                                             residual_tie_draws=saved if pending else np.zeros((1, 8), np.int32),
                                             pending_residual=np.asarray([pending]))
                    value = control.begin(dict(before=dict(state=packet), chance=chance, stream_id=1, request=2), layout)
                    self.assertEqual(value['residual_ties'], want)
                    self.assertNotIn('random_power', value)
                    self.assertEqual(json.loads(control.control.read_text())['residual_ties'], want)
            packet, layout = _packet(g.STATE_FIELDS)
            for broken in ([[0] * 7], [[2] + [0] * 7], [[-1] + [0] * 7]):
                with self.subTest(broken=broken), self.assertRaises(ValueError):
                    control.begin(dict(before=dict(state=packet), chance=dict(chance, residual_ties=broken),
                                       stream_id=1, request=2), layout)
            with self.assertRaises(ValueError):          # an unknown appended stream still refuses
                control.begin(dict(before=dict(state=packet), chance=dict(chance, other=[[0]]), stream_id=1, request=2),
                              layout)

    def test_ordinary_panel_layout_gate(self):
        from gpu_engine import finite_gameplay_comparison as finite, ordinary_panel
        d = _arrays(residual_tie_draws=np.asarray([[0, 1, 0, 1, 0, 1, 0, 1]], np.int32),
                    multihit_draws=np.asarray([W05_BANK], np.int32))
        raw = {k: v[0].tolist() for k, v in d.items()}
        self.assertEqual(np.asarray(ordinary_panel._batched(raw).residual_tie_draws).tolist(), [[0, 1, 0, 1, 0, 1, 0, 1]])
        self.assertEqual(np.asarray(ordinary_panel._batched(raw).multihit_draws).tolist(), [W05_BANK])
        # K's W03b-layout root (no residual_ties copy) predates W05..W25 as well: it carries none of those leaves and
        # gains each as zero. (W17: the fresh construction is stated, never assumed.)
        from gpu_engine.state import LOCK_MON_LEAVES, LOCK_SLOT_LEAVES
        w06 = (*LOCK_SLOT_LEAVES, *LOCK_MON_LEAVES, 'lock_fatigue_draws')
        w19 = ('nature', 'item_pick_draws')
        wave7 = ('taunt_counter', 'disable_counter', 'disable_move', 'lock_on_counter', 'lock_on_target')
        w17, fresh = finite.W17_FIELDS, finite.FRESH_CONSTRUCTION
        held = finite.HELD_EXTRA_FIELDS
        w18 = finite.CRIT_THIRD_FIELDS
        w24 = finite.LAST_ITEM_FIELDS
        w26 = finite.COPY_FIELDS
        w27 = finite.BOUNCE_ACCURACY_FIELDS
        w25 = finite.CALLER_FIELDS
        post_w17 = (*held, *w18, *w24, *w26, *w27, *w25)
        wave34567 = ('future_counter', 'future_move', 'future_damage', 'future_source', 'delayed_accuracy_draws',
                     'active_move_actions', 'stockpile_layers', *w06, *w19, *wave7, *w17, *post_w17)
        old = {k: v for k, v in raw.items() if k not in ('residual_tie_draws', 'multihit_draws', *wave34567)}
        with self.assertRaisesRegex(ValueError, 'PARTY_ORDER_HISTORY_UNAVAILABLE'):
            ordinary_panel._batched(old)
        out = ordinary_panel._batched(old, installations=fresh).residual_tie_draws
        self.assertEqual((np.asarray(out).tolist(), np.asarray(out).dtype), ([[0] * 8], np.int32))
        out = ordinary_panel._batched(old, installations=fresh).multihit_draws
        self.assertEqual((np.asarray(out).tolist(), np.asarray(out).dtype), ([W05_ZERO], np.int32))
        no_power = {k: v for k, v in raw.items() if k != 'random_power_draws'}
        with self.assertRaisesRegex(ValueError, 'before W03b'):
            ordinary_panel._batched(no_power)
        # W05: K's complete W13 root keeps its residual_ties copy and gains the zero bank; the multihit leaf on a root
        # without K's leaf refuses; a malformed current copy refuses.
        k83 = {k: v for k, v in raw.items() if k not in ('multihit_draws', *wave34567)}
        self.assertEqual(len(k83), 83)
        # W25: caller leaves require W27, are all-or-none, and validate bounds/shapes.
        with self.assertRaisesRegex(ValueError, 'before W27'):
            ordinary_panel._batched({k: v for k, v in raw.items() if k != 'bounce_accuracy_draws'})
        with self.assertRaisesRegex(ValueError, 'partial caller layout'):
            ordinary_panel._batched({k: v for k, v in raw.items() if k != 'prev_attacker'})
        for name, broken in (('metronome_draws', [336, 0]), ('caller_pick_draws', [-1, 0]), ('last_attacker', [[0] * 6]),
                             ('metronome_draws', [0.0, 0])):
            with self.subTest(name=name, broken=broken), self.assertRaisesRegex(ValueError, name):
                ordinary_panel._batched(dict(raw, **{name: broken}))
        w27_root = ordinary_panel._batched({k: v for k, v in raw.items() if k not in w25})
        self.assertEqual((np.asarray(w27_root.last_attacker).tolist(), np.asarray(w27_root.last_attacker).dtype),
                         ([[[-1] * 6] * 2], np.int32))
        self.assertEqual(np.asarray(w27_root.multihit_draws).tolist(), [W05_BANK])
        out = ordinary_panel._batched(k83, installations=fresh)
        self.assertEqual(np.asarray(out.residual_tie_draws).tolist(), [[0, 1, 0, 1, 0, 1, 0, 1]])
        self.assertEqual((np.asarray(out.multihit_draws).tolist(), np.asarray(out.multihit_draws).dtype),
                         ([W05_ZERO], np.int32))
        # W27: W26's complete root gains the zero bounce copy (and W25 defaults); the bounce leaf without W26 refuses.
        w26_root = {k: v for k, v in raw.items() if k not in (*w27, *w25)}
        out = ordinary_panel._batched(w26_root)
        self.assertEqual(np.asarray(out.multihit_draws).tolist(), [W05_BANK])
        self.assertEqual((np.asarray(out.bounce_accuracy_draws).tolist(), np.asarray(out.bounce_accuracy_draws).dtype),
                         ([[0, 0]], np.int32))
        with self.assertRaisesRegex(ValueError, 'before W26'):
            ordinary_panel._batched({k: v for k, v in raw.items() if k != 'conversion_type_draws' and k not in w25})
        no_ties = {k: v for k, v in raw.items() if k != 'residual_tie_draws' and k not in wave34567}
        with self.assertRaisesRegex(ValueError, 'multihit copy on a layout from before W13'):
            ordinary_panel._batched(no_ties)
        # Every generation's leaves are all-or-none and require the generation right before them (_batched's guards, newest
        # first): W24 needs W18, W18 needs W21, W21 needs W17, W17 needs W11, W11 needs W10, W10 needs W19, W19 needs W06, W06 needs W16, W16 needs W12, W12 needs W08,
        # W08 needs W05, W05 needs W13.
        w10, w11 = wave7[:3], wave7[3:]
        for dropped, message in ((('crit_third_draws',), 'W24 last_item on a layout from before W18: refused'),
                                 ((*w24, 'quick_claw_draw'), 'crit_third copy on a layout from before W21: refused'),
                                 *(((leaf,), 'partial held-item layout: refused') for leaf in held),
                                 (w17, 'held item leaves on a layout from before W17: refused'),
                                 *(((leaf,), 'partial party-order layout: refused') for leaf in w17),
                                 (w11, 'party order on a layout from before W11: refused'),
                                 ((*w17, w11[0]), 'partial Lock-On layout: refused'),
                                 ((*w17, w11[1]), 'partial Lock-On layout: refused'),
                                 *(((leaf,), 'partial restriction layout: refused') for leaf in w10),
                                 (w10, 'Lock-On leaves on a layout from before W10: refused'),
                                 (('nature',), 'restriction leaves on a layout from before W19: refused'),
                                 (w19, 'restriction leaves on a layout from before W19: refused'),
                                 ((*w17, *w11, *w19), 'restriction leaves on a layout from before W19: refused'),
                                 ((*w17, *wave7, 'nature'), 'partial W19 nature / item_pick layout: refused'),
                                 ((*w17, *wave7, 'item_pick_draws'), 'partial W19 nature / item_pick layout: refused'),
                                 (('lock_clock',), 'W19 nature / item_pick copy on a layout from before W06: refused'),
                                 (w06, 'W19 nature / item_pick copy on a layout from before W06: refused'),
                                 ((*w17, *wave7, *w19, 'lock_clock'), 'partial M03 lock layout: refused'),
                                 (('stockpile_layers',), 'M03 lock leaves on a layout from before W16: refused'),
                                 ((*w17, *wave7, *w19, 'stockpile_layers'), 'M03 lock leaves on a layout from before W16: refused'),
                                 (('active_move_actions',), 'stockpile layers on a layout from before W12: refused'),
                                 (('residual_tie_draws',), 'multihit copy on a layout from before W13: refused'),
                                 (('multihit_draws',), 'delayed-attack leaves on a layout from before W05: refused')):
            if set(dropped) & set(w17) and dropped != w17:
                dropped = (*dropped, *held)
            if set(dropped) & set(held) and not set(dropped) & set(w24):
                dropped = (*dropped, *w18, *w24)
            if set(dropped) & set(w24):
                dropped = (*dropped, *w26, *w27, *w25)
            with self.subTest(dropped=dropped), self.assertRaisesRegex(ValueError, message):
                ordinary_panel._batched({k: v for k, v in raw.items() if k not in dropped})
        # Wave 5's complete root keeps its lock leaves and gains the two W19 leaves as zero.
        clock = [[3, 0, 0, 0, 0, 0], [0] * 6]
        wave5 = ordinary_panel._batched(
            {k: v for k, v in dict(raw, lock_clock=clock).items() if k not in (*w19, *wave7, *w17, *post_w17)},
            installations=fresh)
        self.assertEqual(np.asarray(wave5.lock_clock).tolist(), [clock])
        for name in w19:
            self.assertEqual(np.asarray(getattr(wave5, name)).dtype, np.int32, name)
            self.assertFalse(np.asarray(getattr(wave5, name)).any(), name)
        for root in (old, {k: v for k, v in raw.items() if k not in (*w06, *w19, *wave7, *w17, *post_w17)}):
            restored = ordinary_panel._batched(root, installations=fresh)
            self.assertEqual(np.asarray(restored.bide_source).tolist(), [[[-1] * 6] * 2])
            self.assertEqual(np.asarray(restored.locked_move).dtype, np.int32)
            self.assertFalse(np.asarray(restored.locked_move).any())
        self.assertEqual(np.asarray(restored.multihit_draws).tolist(), [W05_BANK])
        for broken in ([[0] * 20], [[0] * 19] * 2, [[8] + [0] * 19, [0] * 20], [[True] + [0] * 19, [0] * 20],
                       [[0.5] * 20] * 2):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                ordinary_panel._batched(dict(raw, multihit_draws=broken))
        # W21: W05's complete 84-field root gains -1 and the zero held_extra copy.
        w05_root = {k: v for k, v in raw.items() if k not in wave34567}
        self.assertEqual(len(w05_root), 84)
        w05 = ordinary_panel._batched(w05_root, installations=fresh)
        self.assertEqual((np.asarray(w05.quick_claw_draw).tolist(), np.asarray(w05.held_extra_draws).tolist()),
                         ([-1], [[[0] * 15] * 2]))
        self.assertEqual(np.asarray(w05.multihit_draws).tolist(), [W05_BANK])
        for name in held:
            with self.subTest(added=name), self.assertRaisesRegex(ValueError, 'partial held-item layout: refused'):
                ordinary_panel._batched({**w05_root, name: raw[name]}, installations=fresh)
        # W21: W17's complete root gains -1 and the zero held_extra copy; malformed W21 leaves refuse.
        w17_root = ordinary_panel._batched({k: v for k, v in raw.items() if k not in post_w17})
        self.assertEqual((np.asarray(w17_root.quick_claw_draw).tolist(), np.asarray(w17_root.held_extra_draws).tolist()),
                         ([-1], [[[0] * 15] * 2]))
        self.assertEqual(np.asarray(w17_root.multihit_draws).tolist(), [W05_BANK])
        for name, broken in (('quick_claw_draw', 5), ('quick_claw_draw', -2), ('quick_claw_draw', True),
                             ('held_extra_draws', [[0] * 14] * 2), ('held_extra_draws', [[100] + [0] * 14, [0] * 15])):
            with self.subTest(name=name, broken=broken), self.assertRaisesRegex(ValueError, name):
                ordinary_panel._batched(dict(raw, **{name: broken}))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class W10GenerationLayoutTests(unittest.TestCase):
    """Gen 3 batch W10 (M08): the three [B,2,6] int32 restriction leaves after W19's two. The complete W19 layout and every
    older one zero-fill them; a partial or skipped-generation layout refuses. (W11's pair follows them; its own tests are
    tests/test_gpu_engine_gen3_w11_storage.py, the combined ones tests/test_gpu_engine_gen3_int_wave7.py.)"""
    W10 = ('taunt_counter', 'disable_counter', 'disable_move')

    def test_schemas(self):
        from gpu_engine import finite_gameplay_comparison as g
        self.assertEqual(g.RESTRICTION_FIELDS, self.W10)
        self.assertEqual(g.PRE_RESTRICTION_FIELDS, g.PRE_ITEM_PICK_FIELDS | frozenset(g.ITEM_PICK_FIELDS))
        at = g.STATE_SCHEMAS.index(g.PRE_LOCK_ON_FIELDS)
        self.assertEqual(g.STATE_SCHEMAS[at + 1], g.PRE_RESTRICTION_FIELDS)
        self.assertEqual(g.PRE_RESTRICTION_FIELDS | frozenset(self.W10), g.PRE_LOCK_ON_FIELDS)
        for schema in g.STATE_SCHEMAS[at + 2:]:
            self.assertNotIn(schema | frozenset(self.W10), g.STATE_SCHEMAS)

    def test_the_w05_layout_and_older_zero_fill(self):
        from gpu_engine import finite_gameplay_comparison as g
        for fields in (g.PRE_RESTRICTION_FIELDS, g.PRE_MULTIHIT_FIELDS, g.PRE_RESIDUAL_TIES_FIELDS,
                       g.PRE_SIDE_CONDITION_FIELDS):
            for layout_full in (False, True):
                with self.subTest(fields=len(fields), layout_full=layout_full):
                    packet, layout = _packet(fields)
                    if layout_full:
                        layout = _packet(g.STATE_FIELDS)[1]
                    state = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                    for name in self.W10:
                        self.assertEqual(np.asarray(getattr(state, name)).tolist(), [[[0] * 6] * 2], name)
                        self.assertEqual(np.asarray(getattr(state, name)).dtype, np.int32)

    def test_the_w10_and_current_layouts_keep_the_leaves(self):
        from gpu_engine import finite_gameplay_comparison as g
        move = np.zeros((1, 2, 6), np.int32); move[0, 1, 0] = 7
        counter = np.zeros((1, 2, 6), np.int32); counter[0, 1, 0] = 3
        disabled = np.zeros((1, 2, 6, 4), bool); disabled[0, 1, 0, 2] = True
        for fields in (g.PRE_LOCK_ON_FIELDS, g.STATE_FIELDS):
            with self.subTest(fields=len(fields)):
                packet, layout = _packet(fields, disable_move=move, disable_counter=counter, disabled=disabled)
                state = g.decode_state(packet, layout,
                                       installations=g.FRESH_CONSTRUCTION if fields != g.STATE_FIELDS else None)
                np.testing.assert_array_equal(np.asarray(state.disable_move), move)
                np.testing.assert_array_equal(np.asarray(state.disable_counter), counter)

    def test_partial_skipped_and_malformed_refuse(self):
        from gpu_engine import finite_gameplay_comparison as g
        for fields in (g.STATE_FIELDS - {'taunt_counter'}, g.PRE_LOCK_ON_FIELDS - {'taunt_counter'},
                       g.PRE_MULTIHIT_FIELDS | frozenset(self.W10), g.PRE_RESIDUAL_TIES_FIELDS | frozenset(self.W10)):
            with self.subTest(fields=sorted(set(g.STATE_FIELDS) ^ set(fields))):
                packet, layout = _packet(fields)
                with self.assertRaises(ValueError):
                    g.decode_state(packet, layout)
        # A drifted spec for the leaf over a W05 packet, inside the complete current layout.
        packet, layout = _packet(g.PRE_RESTRICTION_FIELDS)[0], _packet(g.STATE_FIELDS)[1]
        layout['disable_move'] = {'shape': [2], 'dtype': 'int32'}
        with self.assertRaisesRegex(ValueError, 'disable_move'):
            g.decode_state(packet, layout)

    def test_ordinary_panel_layout_gate(self):
        from gpu_engine import finite_gameplay_comparison as g, ordinary_panel
        raw = {k: v[0].tolist() for k, v in _arrays().items()}
        w19 = {k: v for k, v in raw.items()
               if k not in (*self.W10, 'lock_on_counter', 'lock_on_target', *g.W17_FIELDS, *g.HELD_EXTRA_FIELDS, *g.CRIT_THIRD_FIELDS,
                            *g.LAST_ITEM_FIELDS, *g.COPY_FIELDS, *g.BOUNCE_ACCURACY_FIELDS, *g.CALLER_FIELDS)}
        out = ordinary_panel._batched(w19, installations=g.FRESH_CONSTRUCTION).taunt_counter
        self.assertEqual((np.asarray(out).tolist(), np.asarray(out).dtype), ([[[0] * 6] * 2], np.int32))
        with self.assertRaisesRegex(ValueError, 'partial restriction layout'):
            ordinary_panel._batched({k: v for k, v in raw.items() if k != 'disable_counter'})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AppendedChanceFieldTests(unittest.TestCase):
    def packet(self, **extra):
        z = lambda *shape: np.zeros(shape, int).tolist()
        return dict(draws=z(1, 2, 12), phazing=z(1, 2), secondary=z(1, 2), sleep_talk=z(1, 2), entry_ties=z(1, 2),
                    initial_tie=z(1), **extra)

    def test_device_recorded_reencoding_decode_chance(self):
        from gpu_engine import device_recorded_reencoding as d
        self.assertIsNone(d.decode_chance(self.packet()).residual_ties)
        got = d.decode_chance(self.packet(residual_ties=[[1, 0, 1, 1, 0, 0, 1, 0]])).residual_ties
        self.assertEqual(np.asarray(got).tolist(), [[1, 0, 1, 1, 0, 0, 1, 0]])
        for bad in ([[0, 0]], [[0] * 8, [0] * 8], [[2] + [0] * 7], [[-1] + [0] * 7]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                d.decode_chance(self.packet(residual_ties=bad))

    def test_device_recorded_reencoding_decode_chance_multihit(self):
        """W05: K's ten-field packet stays loadable (multihit key-derived); the current eleven-field packet keeps its
        bank; a malformed bank refuses by name."""
        from gpu_engine import device_recorded_reencoding as d
        ten = d.decode_chance(self.packet(residual_ties=[[1, 0, 1, 1, 0, 0, 1, 0]]))
        self.assertIsNone(ten.multihit)
        self.assertEqual(np.asarray(ten.residual_ties).tolist(), [[1, 0, 1, 1, 0, 0, 1, 0]])
        current = d.decode_chance(self.packet(residual_ties=[[1, 0, 1, 1, 0, 0, 1, 0]], multihit=[W05_BANK]))
        self.assertEqual(np.asarray(current.multihit).tolist(), [W05_BANK])
        self.assertEqual(np.asarray(current.multihit).dtype, np.int32)
        for bad in ([[[0] * 20]], [[[0] * 19] * 2], [W05_BANK, W05_BANK], [[[8] + [0] * 19, [0] * 20]],
                    [[[0] * 19 + [4], [0] * 20]], [[[-1] + [0] * 19, [0] * 20]], [[[0.5] * 20] * 2],
                    [[[True] + [0] * 19, [0] * 20]]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'multihit'):
                d.decode_chance(self.packet(multihit=bad))

    def test_device_recorded_reencoding_decode_chance_lock_fatigue(self):
        """Gen 3 batch W06: lock_fatigue [1,2] in [0, transition.LOCK_FATIGUE_BOUND), optional the same way."""
        from gpu_engine import device_recorded_reencoding as d
        self.assertIsNone(d.decode_chance(self.packet()).lock_fatigue)
        got = d.decode_chance(self.packet(lock_fatigue=[[0, 3]])).lock_fatigue
        self.assertEqual((np.asarray(got).tolist(), np.asarray(got).dtype), ([[0, 3]], np.int32))
        for bad in ([[0] * 8], [[0, 0], [0, 0]], [[0, 4]], [[-1, 0]], [[0.5, 0.5]]):
            with self.subTest(lock_fatigue=bad), self.assertRaisesRegex(ValueError, 'lock_fatigue'):
                d.decode_chance(self.packet(lock_fatigue=bad))

    def test_v5_hypothetical_batch_chance(self):
        import jax.numpy as j
        from gpu_engine import transition, v5_hypothetical_batch as v5
        z = lambda *shape: j.zeros(shape, j.int32)
        base = transition.ChanceInputs(z(1, 2, 12), z(1, 2), z(1, 2), z(1, 2), z(1, 2), z(1),
                                       effect=z(1, 2, len(transition.EFFECT_BOUNDS)), shed_skin=z(1, 2),
                                       random_power=z(1, 2), residual_ties=z(1, 8))
        v5._chance(base)
        v5._chance(base._replace(residual_ties=None))
        for bad in (z(1, 2), j.full((1, 8), 2, j.int32), j.zeros((1, 8), j.float32)):
            with self.subTest(shape=bad.shape, dtype=str(bad.dtype)), self.assertRaises(ValueError):
                v5._chance(base._replace(residual_ties=bad))

    def test_v5_hypothetical_batch_chance_multihit(self):
        """W05: the block above is K's ten-field block (multihit None, key-derived); the eleven-field block passes with a
        zero bank and with every column at its top; a malformed bank refuses."""
        import jax.numpy as j
        from gpu_engine import transition, v5_hypothetical_batch as v5
        z = lambda *shape: j.zeros(shape, j.int32)
        base = transition.ChanceInputs(z(1, 2, 12), z(1, 2), z(1, 2), z(1, 2), z(1, 2), z(1),
                                       effect=z(1, 2, len(transition.EFFECT_BOUNDS)), shed_skin=z(1, 2),
                                       random_power=z(1, 2), residual_ties=z(1, 8))
        self.assertIsNone(base.multihit)
        v5._chance(base)
        v5._chance(base._replace(multihit=z(1, 2, 20)))
        v5._chance(base._replace(multihit=j.asarray([W05_BANK], j.int32)))
        for bad in (z(1, 2, 19), z(1, 20), z(2, 2, 20), j.zeros((1, 2, 20), j.float32), j.zeros((1, 2, 20), j.bool_),
                    j.asarray([[[8] + [0] * 19, [0] * 20]], j.int32), j.asarray([[[0] * 19 + [4], [0] * 20]], j.int32),
                    j.asarray([[[-1] + [0] * 19, [0] * 20]], j.int32)):
            with self.subTest(shape=bad.shape, dtype=str(bad.dtype)), self.assertRaises(ValueError):
                v5._chance(base._replace(multihit=bad))
        # Gen 3 batch W06: the twelfth field, lock_fatigue [1,2] in [0, 4), None allowed (key-derived).
        self.assertIsNone(base.lock_fatigue)
        v5._chance(base._replace(lock_fatigue=j.full((1, 2), 3, j.int32)))
        for bad in (z(1, 8), j.full((1, 2), 4, j.int32), j.full((1, 2), -1, j.int32), j.zeros((1, 2), j.float32)):
            with self.subTest(lock_fatigue=bad.shape, dtype=str(bad.dtype)), self.assertRaises(ValueError):
                v5._chance(base._replace(lock_fatigue=bad))


class EffectProbeTapeTests(unittest.TestCase):
    def test_residual_ties_row(self):
        from gpu_engine import effect_probe as ep
        self.assertEqual(ep.DEFAULT_TAPE['residual_ties'], [0] * 8)
        self.assertEqual(ep.BOUNDS['residual_ties'], 2)
        ep._check_value('residual_ties.7', 1)
        ep._check_value('residual_ties.0', 0)
        for field, value in (('residual_ties.8', 0), ('residual_ties.0', 2), ('residual_ties', 0)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                ep._check_value(field, value)
        tape = {'residual_ties': [0] * 8}
        ep._set(tape, 'residual_ties.2', 1)
        self.assertEqual(tape['residual_ties'], [0, 0, 1, 0, 0, 0, 0, 0])

    def test_lock_fatigue_row(self):
        """Gen 3 batch W06: one value per side in [0, 4) (transition.LOCK_FATIGUE_BOUND), default 0."""
        from gpu_engine import effect_probe as ep
        self.assertEqual(ep.DEFAULT_TAPE['lock_fatigue'], [0, 0])
        self.assertEqual(ep.BOUNDS['lock_fatigue'], 4)
        self.assertEqual(ep.LOCK_FATIGUE_BOUND, 4)
        ep._check_value('lock_fatigue.0', 0)
        ep._check_value('lock_fatigue.1', 3)
        for field, value in (('lock_fatigue.2', 0), ('lock_fatigue.0', 4), ('lock_fatigue.1', -1), ('lock_fatigue', 0),
                             ('lock_fatigue.0.0', 0)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                ep._check_value(field, value)
        tape = {'lock_fatigue': [0, 0]}
        ep._set(tape, 'lock_fatigue.1', 3)
        self.assertEqual(tape['lock_fatigue'], [0, 3])


# Gen 3 W17: every complete key carries both sides' party order, so a minimal physical key is those twelve cells.
ORDER_KEY = tuple((f'party_order[{side}][{place}]', place) for side in range(2) for place in range(6))


class ConditionedFutureBankTests(unittest.TestCase):
    """conditioned_future._saved_residual_ties, _saved_multihit and _complete_key (no JAX)."""

    def test_validator(self):
        from gpu_engine import conditioned_future as cf
        self.assertEqual(cf._saved_residual_ties({}), (0,) * 8)                         # closed root without the leaf
        self.assertEqual(cf._saved_residual_ties({'pending_residual': True, cf.SAVED_RESIDUAL_TIES: [1, 0] * 4}),
                         (1, 0) * 4)
        with self.assertRaisesRegex(ValueError, 'MISSING_SAVED_RESIDUAL_TIES_BLOCK'):
            cf._saved_residual_ties({'pending_residual': True})
        for bad in ([0] * 7, [0] * 9, [[0] * 8], [True] + [0] * 7, [2] + [0] * 7, [-1] + [0] * 7, [0.0] * 8, 0,
                    [[0, 0]] * 4):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cf._saved_residual_ties({'pending_residual': True, cf.SAVED_RESIDUAL_TIES: bad})

    def test_multihit_validator(self):
        """W05 (VERDICT-W05-DESIGN Q3): the saved multihit bank, validated without casting."""
        from gpu_engine import conditioned_future as cf
        zero = ((0,) * 20,) * 2
        self.assertEqual(cf.SAVED_MULTIHIT, 'multihit_draws')
        self.assertEqual(cf._saved_multihit({}), zero)                                  # closed root without the leaf
        self.assertEqual(cf._saved_multihit({'pending_residual': True, cf.SAVED_MULTIHIT: W05_BANK}),
                         tuple(tuple(row) for row in W05_BANK))
        with self.assertRaisesRegex(ValueError, 'MISSING_SAVED_MULTIHIT_BLOCK'):
            cf._saved_multihit({'pending_residual': True})
        for bad in ([[0] * 20], [[0] * 19] * 2, [[0] * 21] * 2, [[0] * 20] * 3, [[0] * 20, [0] * 19],
                    [[True] + [0] * 19, [0] * 20], [[0.0] * 20] * 2, [[8] + [0] * 19, [0] * 20],
                    [[0] * 19 + [4], [0] * 20], [[-1] + [0] * 19, [0] * 20], [0] * 40, None, 0, 'bank'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cf._saved_multihit({'pending_residual': True, cf.SAVED_MULTIHIT: bad})

    def test_complete_key_requires_the_keyword(self):
        from gpu_engine import conditioned_future as cf, future_state as mapping
        physical = mapping.CanonicalFuture(key=ORDER_KEY, certificate=None)
        args = (physical, (), cf._NO_BLOCK, (0, 0), (0, 0))
        third = dict(saved_crit_third=cf._NO_CRIT_THIRD, last_item=(0, 0), saved_conversion_type=(0, 0))   # W18 + W24 + W26
        later = dict(saved_multihit=((0,) * 20,) * 2, **W21_KEY, **third)
        with self.assertRaises(TypeError):
            cf._complete_key(*args, **later)                                            # missing
        with self.assertRaises(TypeError):
            cf._complete_key(*args, (0,) * 8)                                           # positional
        multihit = ((0,) * 20,) * 2
        rest = dict(saved_multihit=multihit, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=(0, 0),
                    saved_item_pick=(0, 0), **W21_KEY, **third, saved_bounce_accuracy=(0, 0))
        with self.assertRaises(TypeError):
            cf._complete_key(*args, saved_residual_ties=(0,) * 8, saved_multihit=multihit,
                             saved_delayed_accuracy=(0, 0), saved_lock_fatigue=(0, 0), **W21_KEY, **third,
                             saved_bounce_accuracy=(0, 0))  # W19's keyword missing
        a = cf._complete_key(*args, saved_residual_ties=(0,) * 8, **rest)
        b = cf._complete_key(*args, saved_residual_ties=(0,) * 7 + (1,), **rest)
        self.assertNotEqual(a.key, b.key)
        self.assertIn(('saved.residual_tie_draws[7]', 1), b.key)
        with self.assertRaises(TypeError):
            cf._complete_key(*args, **rest)                                             # this keyword missing alone
        with self.assertRaises(ValueError):
            cf._complete_key(*args, saved_residual_ties=(0,) * 7, **rest)
        self.assertNotIn(cf.SAVED_RESIDUAL_TIES, cf.CAPSULE_FIELDS)                     # the native wire is unchanged

    def test_complete_key_requires_the_multihit_keyword(self):
        """W05 only (VERDICT-W05-DESIGN Q3): `saved_multihit` is required, keyword-only, after `saved_residual_ties`, has
        no default, keys all forty cells, and a single-cell change keys a different future."""
        from gpu_engine import conditioned_future as cf, future_state as mapping
        physical = mapping.CanonicalFuture(key=ORDER_KEY, certificate=None)
        args = (physical, (), cf._NO_BLOCK, (0, 0), (0, 0))
        ties, zero, fatigue, pick = (0,) * 8, ((0,) * 20,) * 2, (0, 0), (0, 0)
        rest = dict(saved_residual_ties=ties, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                    saved_item_pick=pick, **W21_KEY)
        parameters = inspect.signature(cf._complete_key).parameters
        kwonly = [p.name for p in parameters.values() if p.kind is inspect.Parameter.KEYWORD_ONLY]
        self.assertEqual(kwonly, ['saved_residual_ties', 'saved_multihit', 'saved_delayed_accuracy',
                                  'saved_lock_fatigue', 'saved_item_pick', 'saved_quick_claw', 'saved_held_extra',
                                  'saved_crit_third', 'last_item', 'saved_conversion_type', 'saved_bounce_accuracy'])
        self.assertTrue(all(parameters[name].default is inspect.Parameter.empty for name in kwonly))
        third = dict(saved_crit_third=cf._NO_CRIT_THIRD, last_item=(0, 0), saved_conversion_type=(0, 0),
                     saved_bounce_accuracy=(0, 0))
        with self.assertRaises(TypeError):
            cf._complete_key(*args, **rest, **third)                                     # multihit missing alone
        with self.assertRaises(TypeError):
            cf._complete_key(*args, zero, **rest, **third)                               # multihit positional
        with self.assertRaises(TypeError):
            cf._complete_key(*args, saved_multihit=zero, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue, saved_item_pick=pick, **W21_KEY, **third)  # K's keyword still required
        with self.assertRaises(TypeError):
            cf._complete_key(*args, saved_residual_ties=ties, saved_multihit=zero, saved_delayed_accuracy=(0, 0), saved_item_pick=pick, **W21_KEY, **third)    # W06's missing alone
        with self.assertRaises(TypeError):
            cf._complete_key(*args, saved_residual_ties=ties, saved_multihit=zero, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue, **W21_KEY, **third)  # W19's missing alone
        with self.assertRaises(TypeError):
            cf._complete_key(*args, saved_multihit=zero, **rest, last_item=(0, 0), saved_conversion_type=(0, 0), saved_bounce_accuracy=(0, 0))      # W18's missing alone
        with self.assertRaises(TypeError):
            cf._complete_key(*args, saved_multihit=zero, **rest, saved_crit_third=cf._NO_CRIT_THIRD, saved_conversion_type=(0, 0), saved_bounce_accuracy=(0, 0))  # W24's missing alone
        with self.assertRaises(TypeError):
            cf._complete_key(*args, saved_multihit=zero, **rest, saved_crit_third=cf._NO_CRIT_THIRD, last_item=(0, 0), saved_bounce_accuracy=(0, 0))  # W26's missing alone
        with self.assertRaises(TypeError):
            cf._complete_key(*args, saved_multihit=zero, **rest, saved_crit_third=cf._NO_CRIT_THIRD, last_item=(0, 0), saved_conversion_type=(0, 0))  # W27's missing alone
        rest = {**rest, **third}
        a = cf._complete_key(*args, saved_multihit=zero, **rest)
        cells = [name for name, _ in a.key if name.startswith('saved.' + cf.SAVED_MULTIHIT + '[')]
        self.assertEqual(len(cells), 40)
        for seat, column in ((0, 0), (0, 9), (1, 19)):
            with self.subTest(seat=seat, column=column):
                rows = [list(row) for row in zero]
                rows[seat][column] = 1
                b = cf._complete_key(*args, saved_multihit=tuple(map(tuple, rows)), **rest)
                self.assertNotEqual(a.key, b.key)
                self.assertIn((f'saved.multihit_draws[{seat}][{column}]', 1), b.key)
                self.assertEqual(len(set(a.key) ^ set(b.key)), 2)                       # exactly that one cell differs
        for bad in (((0,) * 20,), ((0,) * 19,) * 2, ((0,) * 20,) * 3, ((8,) + (0,) * 19, (0,) * 20),
                    ((0,) * 19 + (4,), (0,) * 20), ((True,) + (0,) * 19, (0,) * 20), ((0.0,) * 20,) * 2):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cf._complete_key(*args, saved_multihit=bad, **rest)
        self.assertNotIn(cf.SAVED_MULTIHIT, cf.CAPSULE_FIELDS)                          # the native wire is unchanged

    def test_complete_key_requires_the_delayed_accuracy_keyword(self):
        """W08 only: `saved_delayed_accuracy` is required, keyword-only, keys both cells, and refuses a malformed pair."""
        from gpu_engine import conditioned_future as cf, future_state as mapping
        physical = mapping.CanonicalFuture(key=ORDER_KEY, certificate=None)
        args = (physical, (), cf._NO_BLOCK, (0, 0), (0, 0))
        rest = dict(saved_residual_ties=(0,) * 8, saved_multihit=((0,) * 20,) * 2, saved_lock_fatigue=(0, 0),
                    saved_item_pick=(0, 0), **W21_KEY, saved_crit_third=cf._NO_CRIT_THIRD, last_item=(0, 0),
                    saved_conversion_type=(0, 0), saved_bounce_accuracy=(0, 0))
        with self.assertRaises(TypeError):
            cf._complete_key(*args, **rest)
        a = cf._complete_key(*args, saved_delayed_accuracy=(0, 0), **rest)
        for seat, value in enumerate(((99, 0), (0, 99))):
            with self.subTest(seat=seat):
                b = cf._complete_key(*args, saved_delayed_accuracy=value, **rest)
                self.assertIn((f'saved.delayed_accuracy_draws[{seat}]', 99), b.key)
                self.assertEqual(len(set(a.key) ^ set(b.key)), 2)                       # exactly that one cell differs
        for bad in ((0,), (0, 0, 0), (100, 0), (-1, 0), (True, 0), (0.0, 0), None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cf._complete_key(*args, saved_delayed_accuracy=bad, **rest)
        self.assertNotIn('delayed_accuracy_draws', cf.CAPSULE_FIELDS)                   # the native wire is unchanged

    def test_complete_key_requires_the_two_w21_keywords(self):
        """Gen 3 batch W21 (P8, P9): both I4 leaves are required keywords, every cell joins the key, and a malformed value
        refuses."""
        from gpu_engine import conditioned_future as cf, future_state as mapping
        args = (mapping.CanonicalFuture(key=ORDER_KEY, certificate=None), (), cf._NO_BLOCK, (0, 0), (0, 0))
        banks = dict(saved_residual_ties=(0,) * 8, saved_multihit=((0,) * 20,) * 2, saved_delayed_accuracy=(0, 0),
                     saved_lock_fatigue=(0, 0), saved_item_pick=(0, 0), saved_crit_third=cf._NO_CRIT_THIRD,
                     last_item=(0, 0), saved_conversion_type=(0, 0), saved_bounce_accuracy=(0, 0))
        for missing in W21_KEY:
            with self.subTest(missing=missing), self.assertRaises(TypeError):
                cf._complete_key(*args, **banks, **{k: v for k, v in W21_KEY.items() if k != missing})
        a = cf._complete_key(*args, **banks, **W21_KEY)
        self.assertEqual(sum(name.startswith('saved.held_extra_draws[') for name, _ in a.key), 30)
        roll = cf._complete_key(*args, **banks, **dict(W21_KEY, saved_quick_claw=0))
        self.assertEqual(len(set(a.key) ^ set(roll.key)), 2)                            # -1 and 0 are different futures
        row = ((0,) * 13 + (9,) + (0,), (0,) * 15)
        band = cf._complete_key(*args, **banks, **dict(W21_KEY, saved_held_extra=row))
        self.assertIn(('saved.held_extra_draws[0][13]', 9), band.key)
        self.assertEqual(len(set(a.key) ^ set(band.key)), 2)
        for name, bad in (('saved_quick_claw', 5), ('saved_quick_claw', -2), ('saved_quick_claw', True),
                          ('saved_held_extra', ((0,) * 14,) * 2), ('saved_held_extra', ((100,) + (0,) * 14, (0,) * 15)),
                          ('saved_held_extra', ((0,) * 6 + (10,) + (0,) * 8, (0,) * 15))):
            with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                cf._complete_key(*args, **banks, **dict(W21_KEY, **{name: bad}))
        self.assertFalse({cf.SAVED_QUICK_CLAW, cf.SAVED_HELD_EXTRA} & set(cf.CAPSULE_FIELDS))


class CallbackAndHookSourceTests(unittest.TestCase):
    def test_baton_suspension_fields(self):
        source = (ROOT / 'gpu_engine' / 'engine_baton_pass_callbacks.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        node = next(n for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'SUSPENSION_FIELDS' for t in n.targets))
        fields = ast.literal_eval(node.value)
        # K's two saved copies, in K's order, then W05, W08, W06, W19, W21, W18, W26, W27 and W25 last.
        at = fields.index('random_power_draws')
        self.assertEqual(fields[at:at + 2], ('random_power_draws', 'residual_tie_draws'))
        self.assertEqual(fields[at + 2:], ('multihit_draws', 'delayed_accuracy_draws', 'lock_fatigue_draws',
                                           'item_pick_draws', 'quick_claw_draw', 'held_extra_draws', 'crit_third_draws',
                                           'conversion_type_draws', 'bounce_accuracy_draws',
                                           'caller_pick_draws', 'metronome_draws'))
        self.assertIn("(2,15)if name=='held_extra_draws'", source)
        self.assertIn("(2,6)if name=='crit_third_draws'", source)
        self.assertEqual(len(fields), len(set(fields)))
        self.assertIn("(8,)if name=='residual_tie_draws'", source)
        self.assertIn("(2,20)if name=='multihit_draws'", source)
        self.assertIn("(2,6)if name=='crit_third_draws'", source)

    def test_chance_hooks_residual_tie_reader(self):
        hooks = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')
        self.assertIn("(c.residual_ties===undefined||row(c.residual_ties,[2,2,2,2,2,2,2,2]))", hooks)
        # Gen 3 batch W06 + W10: Uproar (col 3, subOrder 11) and Taunt (col 4, subOrder 15) are appended.
        self.assertIn("const tieColumn={ingrain:[0,1],nightmare:[1,7],curse:[2,8],uproar:[3,11],taunt:[4,15]}[group[0].effect?.id];",
                      hooks)
        self.assertIn("(c.lock_fatigue===undefined||row(c.lock_fatigue,[LOCK_FATIGUE_BOUND,LOCK_FATIGUE_BOUND]))", hooks)
        self.assertIn("unknown('LOCK_FATIGUE_STREAM_ABSENT'", hooks)
        # The fatigue reader is placed before the actor check and before the generic confusion_duration role.
        fatigue = hooks.index("this.event.effect?.id==='lockedmove'")
        random_fn = hooks.index("Battle.prototype.random=function(m,n){")
        actor = hooks.index("if(s!==0&&s!==1)return unknown('MISSING_ACTOR',from);", random_fn)
        self.assertLess(random_fn, fatigue)
        self.assertLess(fatigue, actor)
        self.assertLess(fatigue, hooks.index("2+duration(c,'confusion_duration',s)"))
        self.assertIn("LOCK_FATIGUE_MIN+take(c,'lock_fatigue',side,c.lock_fatigue[side])", hooks)
        self.assertIn("unknown('RESIDUAL_TIES_STREAM_ABSENT'", hooks)
        self.assertIn("'residual_tie:'+tieColumn[0]", hooks)
        # The reader sits inside the two-handler Residual block, after the draws-column categories, before TIE_ORDER.
        start = hooks.index("const category=h=>heals.has(h.effect?.id)")
        reader = hooks.index("const tieColumn=")
        self.assertLess(start, reader)
        self.assertLess(reader, hooks.index("TIE_ORDER", reader))
        # The (order, subOrder) pairs match the simulator literals W13 records (gen4 moves :703-704, :991-992, :284-285).
        for kind, column in (('ingrain', 0), ('nightmare', 1), ('curse', 2)):
            self.assertIn(f"{kind}:[{column},{w13.SIMULATOR[kind]['suborder']}]", hooks)


# ---------------------------------------------------------------------------------------------------------------------
# Cross tests (W13 x W15).

TRIATTACK_ROW = dict(id='triattack', base_power=80, type=w13.NORMAL, source_type='Normal', category='Physical', pp=10,
                     accuracy=100, priority=0, flags={'protect': 1, 'mirror': 1, 'metronome': 1})
PRESENT_ROW = dict(id='present', base_power=0, type=w13.NORMAL, source_type='Normal', category='Physical', pp=15,
                   accuracy=90, priority=0, flags={'protect': 1, 'mirror': 1, 'metronome': 1})
CROSS_MOVES = w13.TRANSITION_MOVES + ['triattack', 'present']
TRIATTACK, PRESENT = CROSS_MOVES.index('triattack'), CROSS_MOVES.index('present')


def cross_metadata():
    """W13's metadata plus Tri Attack and Present (tests/test_gpu_engine_gen3_w15.py's rows, data/moves.ts:19852-19871,
    :13924-13949): the residual_volatiles and random_power tables are both name-keyed from it."""
    meta = w13.transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=CROSS_MOVES)
    meta['moves'] = [*meta['moves'], TRIATTACK_ROW, PRESENT_ROW]
    return meta


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class CrossTests(MixedHarness, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(cross_metadata())

    def test_tri_attack_status_with_residual_ordering(self):
        """Side 0 Tri Attack (secondary roll 0 < 20); its status is TRI_ATTACK[v % 3] (brn, par, frz) for v = 0, 1, 2 and
        does not depend on residual_ties; both actives hold ROOTED and CURSED at full-enough HP (the order-10 Ingrain and
        Curse pairs both run, Speed unequal and, in the second half, equal), and flipping every residual_ties column
        leaves the successor identical: neither stream moves the other's reader."""
        held = w13.merge(w13.bits(0, w13.ROOTED | w13.CURSED), w13.bits(1, w13.ROOTED | w13.CURSED))
        for equal in (False, True):
            edits = w13.merge(held, w13.EQUAL_SPEED) if equal else held
            lanes = [(TRIATTACK, edits)] * 3
            state = self.build(lanes)
            outs = [self.play(state, self.chance(3, ties=np.full((3, 8), t), power=[[v, 0] for v in (0, 1, 2)],
                                                 secondary=0)) for t in (0, 1)]
            for out in outs:
                self.assertEqual(self.at(out, 'status', 1).tolist(), [BRN, PAR, FRZ])
            for field in outs[0]._fields:
                with self.subTest(equal=equal, field=field):
                    np.testing.assert_array_equal(np.asarray(getattr(outs[0], field)), np.asarray(getattr(outs[1], field)))
            # Control: the roll that misses the 20% secondary sets no status whatever v is.
            miss = self.play(state, self.chance(3, power=[[v, 0] for v in (0, 1, 2)], secondary=99))
            self.assertEqual(self.at(miss, 'status', 1).tolist(), [NONE_] * 3)

    def test_present_heal_against_ingrain_and_curse_residuals(self):
        """Side 0 Present with v = 0 (v % 10 < 2: the heal branch) on side 1 at 100 / 320 HP: +floor(320 / 4) = 80 at the
        move, then the residuals: ROOTED +20 (320 // 16) -> 200; CURSED -80 (320 // 4) -> 100; both -> 120; neither ->
        180. Each lane's holder is alone (side 0 holds nothing), so residual_ties cannot matter: both values agree."""
        lanes = [(PRESENT, w13.merge(w13.HP(1, 100), w13.bits(1, bits))) if bits else (PRESENT, w13.HP(1, 100))
                 for bits in (w13.ROOTED, w13.CURSED, w13.ROOTED | w13.CURSED, 0)]
        state = self.build(lanes)
        for t in (0, 1):
            out = self.play(state, self.chance(4, ties=np.full((4, 8), t), power=[[0, 0]] * 4))
            with self.subTest(ties=t):
                self.assertEqual(self.at(out, 'hp', 1).tolist(), [200, 100, 120, 180])
                self.assertEqual(self.at(out, 'hp', 0).tolist(), [320] * 4)


class W13PublicHooksUnchangedTests(unittest.TestCase):
    """W13's device-public hook sites survive the W15 merge exactly once each (source text; the behaviour is
    tests/test_gpu_engine_gen3_w13_public.py's). Gen 3 batch W18 (wave 9) adds FOCUS_ENERGY to the one faint mask, after
    W13's FAINT_CLEAR, so the exact current mask is pinned; W13's three bits are still cleared there."""

    def test_sites(self):
        source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        # The faint block's mask is matched whole: Gen 3 batch W27 OR-ed snatch / magiccoat (reflect_steal.TURN_LOCAL) into it
        # and kept every earlier term.
        for site in ('device_public.hp_line(_device_public,work,side,_w13_curse.cost>0,source_class=device_public.HP_ACTION)',
                     'device_public.observe(_device_public,work,_w13_memento.lands,record_damage=False)',
                     '~(DESTINY_BOND|TRUANT|residual_volatiles.FAINT_CLEAR|FOCUS_ENERGY|interception.TURN_LOCAL)&0xffffffff)'):
            self.assertEqual(source.count(site), 1, site)
        # The reviewed lexical literal (VERDICT-W05-DESIGN Q5): K's twelve status-writing sites plus W05's two per-hit sites
        # (around secondaries.apply and secondaries.apply_contact in the hit helper), each a snapshot / sync pair: (14, 14).
        # Gen 3 batch W06 (CHANGED EXPECTATION: (15, 15)) adds exactly one pair, Uproar's onTryHit wake (cureStatus of every
        # sleeping active ends Nightmare with the sleep). It is named separately, and the reviewed fourteen are still
        # counted on their own, outside it.
        sync = '_nightmare_sync(_nightmare_before,work,_device_public=_device_public)'
        w06 = source.index('_w06_wakes=locks.uproar_wakes(')
        w06_end = source.index(sync, w06) + len(sync)
        self.assertEqual(source.count('_nightmare_before=work', w06, w06_end), 1)
        self.assertEqual(source.count(sync, 0, w06) + source.count(sync, w06_end), 14)
        self.assertEqual(source.count('_nightmare_before=work', 0, w06) + source.count('_nightmare_before=work', w06_end), 14)
        self.assertEqual((source.count(sync), source.count('_nightmare_before=work')), (15, 15))
        hooks = ast.parse((ROOT / 'gpu_engine' / 'engine_device_public_hooks.py').read_text(encoding='utf-8'))
        fn = next(n for n in ast.walk(hooks) if isinstance(n, ast.FunctionDef) and n.name == 'baton_copy')
        names = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'names' for t in n.targets))
        literal = {e.value for e in names.elts if isinstance(e, ast.Constant)}
        self.assertTrue({'ingrain', 'curse'} <= literal, literal)
        self.assertTrue(literal.isdisjoint({'nightmare', 'magnitude', 'present', 'triattack'}), literal)
        move = next(n for n in ast.walk(hooks) if isinstance(n, ast.FunctionDef) and n.name == 'move')
        self.assertIn('pressure_table', [a.arg for a in move.args.kwonlyargs])
        # W15's own sites sit beside, not inside, W13's: the Present heal line exists once.
        self.assertEqual(len(re.findall(r'_w15_heal=random_power\.present_heal\(', source)), 1)


if __name__ == '__main__':
    unittest.main()
