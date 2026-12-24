"""Gen 3 wave 1 (J-carry findings 2 and 3): the pending-residual tail's two saved operands and the regress integrity sum.

Finding 2. phase_d_tail.restore builds a hypothetical pending-residual world (the Phase D protocol constructor's replacement
root). The resumed JAX step replays state.random_power_draws and state.residual_tie_draws verbatim
(transition.step_with_chance), so the tail must write both from the SAME frozen sample as the six older saved copies, and
must refuse by name (PUBLIC_REPLACEMENT_SAVED_OPERAND_UNAVAILABLE) when the sample cannot carry one, never keep the
state's prior value. The native-wire refusals (conditional_law SAVED_RANDOM_POWER_QUEUED_MOVE,
SAVED_RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED) are not on this path: this world is stepped by the JAX engine only.

Finding 3. v2e_regress's patched pass must fail a run on a residual_ties integrity failure, and its KO-cascade allowance
accepts a changed (side-less) residual_tie_draws leaf only where this tree's copy equals its law copy.

Gen 3 wave 2 (W05 multi-hit refit on K, VERDICT-W05-DESIGN Q3-Q4 "Missing writer scope" and Q8): the tail carries a third
saved operand, multihit_draws (BattleState 83, per lane (2,20)) from ChanceInputs.multihit, from the SAME sample, never a
prior leaf or a second draw; pending_chance._Residual carries it after K's two; v2e_regress.INTEGRITY_COUNTERS gains
multihit_integrity_failures (a 4-tuple whose first three are K's). K's two-operand evidence is kept; the multihit-only
negatives are separate.

Gen 3 waves 5..9 append lock_fatigue, item_pick, quick_claw, held_extra, and crit_third (phase_d_tail.SAVED_OPERANDS,
pending_chance._Residual), carried, refused and summed the same way.
"""
from collections import namedtuple
import inspect
import unittest
from unittest.mock import patch

import jax.numpy as j
import numpy as np

from gpu_engine import conditional_law, pending_chance, phase_d_tail as tail, transition, v2e_regress
from gpu_engine.v5_hypothetical_state import map_spec
from test_phase_d_tail import fixture, storage

NIGHTMARE, CURSED = 1 << 18, 1 << 19
# Gen 3 batch W05 (VERDICT-W05-DESIGN Q2, frozen and reviewed): the multihit stream's per-column bounds, restated from the
# ruling (not read from the implementation under test); [seat][column] is 2 x 20.
W05_BOUNDS = np.asarray((8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4)
W21_BOUNDS = np.asarray((100,) * 6 + (10,) * 9)     # Gen 3 batch W21: the held_extra columns, from the ruling (I4.R5, X22)
W26_BOUND = 12252240   # Gen 3 batch W26's conversion_type [B,2], the tail's tenth saved operand


def tail_inputs():
    """The test_phase_d_tail replacement root: p1's active fainted before the residual (pending_residual True)."""
    request, payload, lines = fixture()
    phase = tail.replacement_phase(request, payload, lines)
    spec, meta = storage()
    projected, cursors = tail.mapping_spec(spec, phase)
    mapped = map_spec(projected, metadata=meta, seed=71, turn=4, active_turns=(1, 1), happiness=((255,) * 6,) * 2,
                      party_order=(tuple(range(6)),) * 2, cursors=cursors)
    assert mapped.state is not None, mapped.refusals
    return mapped.state, spec, cursors, phase, meta


def restore(state, spec, cursors, phase, meta):
    checks = []
    facts = dict(replacement=phase, fresh_substitutes={}, wish_set_turns={}, turn=4)
    return tail.restore(state, spec, cursors, facts, metadata=meta, checks=checks), checks


def poisoned(state, reference):
    """A held prior value that differs from the frozen sample in every coordinate (W05: every multihit cell too, each
    within its own column bound)."""
    return state._replace(
        random_power_draws=j.asarray((np.asarray(reference.random_power) + 1) % 30300, j.int32),
        residual_tie_draws=j.asarray(1 - np.asarray(reference.residual_ties), j.int32),
        multihit_draws=j.asarray((np.asarray(reference.multihit) + 1) % W05_BOUNDS, j.int32),
        delayed_accuracy_draws=j.asarray((np.asarray(reference.delayed_accuracy) + 1) % 100, j.int32),
        # Gen 3 batch W06: the fifth saved operand, lock_fatigue_draws, bound transition.LOCK_FATIGUE_BOUND
        lock_fatigue_draws=j.asarray((np.asarray(reference.lock_fatigue) + 1) % transition.LOCK_FATIGUE_BOUND, j.int32),
        item_pick_draws=j.asarray((np.asarray(reference.item_pick) + 1) % 60, j.int32),   # W19: bound 60
        # Gen 3 batch W21: the Quick Claw roll and the held_extra copy, likewise different everywhere and in bound.
        quick_claw_draw=j.asarray((np.asarray(reference.quick_claw) + 1) % 5, j.int32),
        held_extra_draws=j.asarray((np.asarray(reference.held_extra) + 1) % W21_BOUNDS, j.int32),
        crit_third_draws=j.asarray((np.asarray(reference.crit_third) + 1) % 3, j.int32),   # W18: every cell differs
        conversion_type_draws=j.asarray((np.asarray(reference.conversion_type) + 1) % W26_BOUND, j.int32),
        # W27 (G9): the saved bounce_accuracy operand, poisoned the same way.
        bounce_accuracy_draws=j.asarray((np.asarray(reference.bounce_accuracy) + 1) % 100, j.int32),
        # Gen 3 batch W25: the two caller streams (bounds 232792560 and 336).
        caller_pick_draws=j.asarray((np.asarray(reference.caller_pick) + 1) % 232792560, j.int32),
        metronome_draws=j.asarray((np.asarray(reference.metronome) + 1) % 336, j.int32))


class TailSavedOperands(unittest.TestCase):
    def setUp(self):
        pending_chance._queue.active = None   # the plain sampler (transition.sample_chance_inputs)
        self.state, self.spec, self.cursors, self.phase, self.meta = tail_inputs()
        self.assertTrue(self.phase['pending_residual'])
        # restore touches neither keys nor replacement_count, so this is the sample the tail draws
        self.reference = transition.sample_chance_inputs(self.state)

    def assert_carried(self, state, sample):
        for leaf, stream in (('residual_draws', 'draws'), ('phazing_draws', 'phazing'), ('secondary_draws', 'secondary'),
                             ('sleep_talk_draws', 'sleep_talk'), ('effect_draws', 'effect'), ('shed_skin_draws', 'shed_skin'),
                             ('random_power_draws', 'random_power'), ('residual_tie_draws', 'residual_ties'),
                             ('multihit_draws', 'multihit'), ('delayed_accuracy_draws', 'delayed_accuracy'),
                             ('lock_fatigue_draws', 'lock_fatigue'), ('item_pick_draws', 'item_pick'),
                             ('quick_claw_draw', 'quick_claw'), ('held_extra_draws', 'held_extra'),
                             ('crit_third_draws', 'crit_third'), ('conversion_type_draws', 'conversion_type'),
                             ('bounce_accuracy_draws', 'bounce_accuracy'),
                             ('caller_pick_draws', 'caller_pick'), ('metronome_draws', 'metronome')):
            with self.subTest(leaf=leaf):
                np.testing.assert_array_equal(np.asarray(getattr(state, leaf)), np.asarray(getattr(sample, stream)))

    def test_the_tail_carries_both_operands_from_the_same_frozen_sample(self):
        """Before: random_power_draws and residual_tie_draws kept the poisoned prior value. W05: multihit_draws likewise."""
        self.assertEqual(np.asarray(self.reference.multihit).shape, (1, 2, 20))
        self.assertEqual(np.asarray(self.reference.crit_third).shape, (1, 2, 6))
        for label, start in (
                ('plain', poisoned(self.state, self.reference)),
                # a queued random-power operand: a prior queued actor and saved copy; the tail rewrites the queue (-1)
                ('queued', poisoned(self.state, self.reference)._replace(queued_actor=j.array([0], j.int32),
                    queued_actions=j.ones_like(self.state.queued_actions))),
                # residual ties both actives may order (Nightmare and Curse on every member of both sides)
                ('ties', poisoned(self.state, self.reference)._replace(
                    volatile=j.full_like(self.state.volatile, NIGHTMARE | CURSED)))):
            with self.subTest(start=label):
                self.assertFalse(np.array_equal(np.asarray(start.random_power_draws), np.asarray(self.reference.random_power)))
                self.assertFalse(np.array_equal(np.asarray(start.residual_tie_draws), np.asarray(self.reference.residual_ties)))
                self.assertFalse((np.asarray(start.multihit_draws) == np.asarray(self.reference.multihit)).any())
                self.assertFalse((np.asarray(start.delayed_accuracy_draws)
                                  == np.asarray(self.reference.delayed_accuracy)).any())
                self.assertFalse((np.asarray(start.lock_fatigue_draws) == np.asarray(self.reference.lock_fatigue)).any())
                self.assertFalse((np.asarray(start.crit_third_draws) == np.asarray(self.reference.crit_third)).any())
                self.assertFalse((np.asarray(start.conversion_type_draws) == np.asarray(self.reference.conversion_type)).any())
                state, checks = restore(start, self.spec, self.cursors, self.phase, self.meta)
                self.assertTrue(bool(np.asarray(state.pending_residual)[0]))
                self.assertEqual(int(np.asarray(state.queued_actor)[0]), -1)
                self.assertFalse(np.asarray(state.queued_actions).any())
                self.assert_carried(state, self.reference)
                # the sample the resumed step's own keys give is that same sample
                self.assert_carried(state, transition.sample_chance_inputs(state))
                self.assertEqual(checks[-1]['kind'], 'PUBLIC_REPLACEMENT_PHASE')

    def test_a_mutated_sample_is_what_the_tail_writes(self):
        """Mutation negative: the written operands follow the sampler, not a constant or the state."""
        mutated = self.reference._replace(random_power=(self.reference.random_power + 7) % 30300,
                                          residual_ties=1 - self.reference.residual_ties,
                                          multihit=j.asarray((np.asarray(self.reference.multihit) + 3) % W05_BOUNDS, j.int32),
                                          delayed_accuracy=(self.reference.delayed_accuracy + 7) % 100,
                                          lock_fatigue=(self.reference.lock_fatigue + 2) % transition.LOCK_FATIGUE_BOUND,
                                          # +2: neither the reference (+0) nor the poisoned prior leaf (+1) mod 3
                                          crit_third=j.asarray((np.asarray(self.reference.crit_third) + 2) % 3, j.int32),
                                          conversion_type=(self.reference.conversion_type + 5) % W26_BOUND)
        with patch.object(pending_chance, 'sample_chance_inputs', return_value=mutated):
            state, _ = restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)
        self.assert_carried(state, mutated)
        self.assertFalse(np.array_equal(np.asarray(state.random_power_draws), np.asarray(self.reference.random_power)))
        self.assertFalse(np.array_equal(np.asarray(state.residual_tie_draws), np.asarray(self.reference.residual_ties)))
        self.assertFalse(np.array_equal(np.asarray(state.multihit_draws), np.asarray(self.reference.multihit)))
        # and never the poisoned prior leaf
        self.assertFalse(np.array_equal(np.asarray(state.multihit_draws),
                                        np.asarray(poisoned(self.state, self.reference).multihit_draws)))
        # W06 & W18: neither the reference nor the poisoned prior value (+1), which the +2 mutation differs from everywhere
        self.assertFalse(np.array_equal(np.asarray(state.lock_fatigue_draws), np.asarray(self.reference.lock_fatigue)))
        self.assertFalse(np.array_equal(np.asarray(state.lock_fatigue_draws),
                                        np.asarray(poisoned(self.state, self.reference).lock_fatigue_draws)))
        self.assertFalse((np.asarray(state.crit_third_draws) == np.asarray(self.reference.crit_third)).any())
        self.assertFalse((np.asarray(state.crit_third_draws)
                          == np.asarray(poisoned(self.state, self.reference).crit_third_draws)).any())

    def test_a_sample_that_cannot_carry_an_operand_refuses_by_name(self):
        """Before: each case returned a world whose saved operand was the state's prior value."""
        r = self.reference
        six = namedtuple('Six', 'draws phazing secondary sleep_talk effect shed_skin')
        cases = dict(
            old_six_field_residual=six(r.draws, r.phazing, r.secondary, r.sleep_talk, r.effect, r.shed_skin),
            random_power_none=r._replace(random_power=None),
            residual_ties_none=r._replace(residual_ties=None),
            residual_ties_two_columns=r._replace(residual_ties=r.residual_ties[:, :2]),
            random_power_eight_columns=r._replace(random_power=j.zeros((1, 8), j.int32)),
            random_power_float=r._replace(random_power=r.random_power.astype(j.float32)),
            residual_ties_two_rows=r._replace(residual_ties=j.concatenate((r.residual_ties, r.residual_ties))))
        for label, sample in cases.items():
            with self.subTest(sample=label), patch.object(pending_chance, 'sample_chance_inputs', return_value=sample):
                with self.assertRaisesRegex(ValueError, '^' + tail.SAVED_OPERAND_UNAVAILABLE + '$'):
                    restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)
        self.assertEqual(tail.SAVED_OPERAND_UNAVAILABLE, 'PUBLIC_REPLACEMENT_SAVED_OPERAND_UNAVAILABLE')

    def test_a_sample_that_cannot_carry_the_multihit_operand_refuses_by_name(self):
        """W05 only: a sample with K's two operands intact but no lawful multihit operand refuses by the same name and
        never keeps the poisoned prior leaf. K's eight-field _Residual (no `multihit`) and K's ten-field ChanceInputs
        block are actual historical shapes; the others are malformed banks."""
        r = self.reference
        k_residual = namedtuple('KResidual', 'draws phazing secondary sleep_talk effect shed_skin random_power residual_ties')
        k_ten = namedtuple('KChanceInputs', 'draws phazing secondary sleep_talk entry_ties initial_tie effect shed_skin '
                                            'random_power residual_ties')
        cases = dict(
            k_eight_field_residual=k_residual(r.draws, r.phazing, r.secondary, r.sleep_talk, r.effect, r.shed_skin,
                                              r.random_power, r.residual_ties),
            k_ten_field_chance_inputs=k_ten(*(getattr(r, name) for name in k_ten._fields)),
            multihit_none=r._replace(multihit=None),
            multihit_nineteen_columns=r._replace(multihit=r.multihit[:, :, :19]),
            multihit_one_seat=r._replace(multihit=r.multihit[:, :1]),
            multihit_two_rows=r._replace(multihit=j.concatenate((r.multihit, r.multihit))),
            multihit_float=r._replace(multihit=r.multihit.astype(j.float32)),
            multihit_bool=r._replace(multihit=r.multihit > 0),
            # Gen 3 batch W21: the same rule for its two operands.
            quick_claw_none=r._replace(quick_claw=None),
            quick_claw_two_rows=r._replace(quick_claw=j.concatenate((r.quick_claw, r.quick_claw))),
            held_extra_none=r._replace(held_extra=None),
            held_extra_fourteen_columns=r._replace(held_extra=r.held_extra[:, :, :14]),
            held_extra_float=r._replace(held_extra=r.held_extra.astype(j.float32)),
            # W27: malformed bounce_accuracy operands refuse by the same name.
            bounce_accuracy_none=r._replace(bounce_accuracy=None),
            bounce_accuracy_eight_columns=r._replace(bounce_accuracy=j.zeros((1, 8), j.int32)),
            bounce_accuracy_two_rows=r._replace(bounce_accuracy=j.concatenate((r.bounce_accuracy, r.bounce_accuracy))),
            bounce_accuracy_float=r._replace(bounce_accuracy=r.bounce_accuracy.astype(j.float32)),
            # Gen 3 batch W25's two operands, the same refusal.
            caller_pick_none=r._replace(caller_pick=None),
            metronome_none=r._replace(metronome=None),
            metronome_one_seat=r._replace(metronome=r.metronome[:, :1]),
            caller_pick_float=r._replace(caller_pick=r.caller_pick.astype(j.float32)))
        for label, sample in cases.items():
            with self.subTest(sample=label), patch.object(pending_chance, 'sample_chance_inputs', return_value=sample):
                with self.assertRaisesRegex(ValueError, '^' + tail.SAVED_OPERAND_UNAVAILABLE + '$'):
                    restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)

    def test_a_sample_that_cannot_carry_the_delayed_accuracy_operand_refuses_by_name(self):
        """W08 only: W05's nine-field residual and eleven-field block, and malformed rolls, refuse by the same name."""
        r = self.reference
        w05_residual = namedtuple('W05Residual', 'draws phazing secondary sleep_talk effect shed_skin random_power '
                                                 'residual_ties multihit')
        w05_block = namedtuple('W05ChanceInputs', 'draws phazing secondary sleep_talk entry_ties initial_tie effect '
                                                  'shed_skin random_power residual_ties multihit')
        cases = dict(
            w05_nine_field_residual=w05_residual(*(getattr(r, name) for name in w05_residual._fields)),
            w05_eleven_field_chance_inputs=w05_block(*(getattr(r, name) for name in w05_block._fields)),
            delayed_none=r._replace(delayed_accuracy=None),
            delayed_one_seat=r._replace(delayed_accuracy=r.delayed_accuracy[:, :1]),
            delayed_two_rows=r._replace(delayed_accuracy=j.concatenate((r.delayed_accuracy, r.delayed_accuracy))),
            delayed_float=r._replace(delayed_accuracy=r.delayed_accuracy.astype(j.float32)),
            delayed_bool=r._replace(delayed_accuracy=r.delayed_accuracy > 0))
        for label, sample in cases.items():
            with self.subTest(sample=label), patch.object(pending_chance, 'sample_chance_inputs', return_value=sample):
                with self.assertRaisesRegex(ValueError, '^' + tail.SAVED_OPERAND_UNAVAILABLE + '$'):
                    restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)

    def test_a_sample_that_cannot_carry_the_lock_fatigue_operand_refuses_by_name(self):
        """W06 only: the fifth operand, refused the same ways ([1,2] int, held lock_fatigue_draws), W08's ten-field
        _Residual (every earlier operand intact, no `lock_fatigue`) included."""
        r = self.reference
        ten = namedtuple('Ten', 'draws phazing secondary sleep_talk effect shed_skin random_power residual_ties multihit delayed_accuracy')
        cases = dict(
            w08_ten_field_residual=ten(*(getattr(r, name) for name in ten._fields)),
            lock_fatigue_none=r._replace(lock_fatigue=None),
            lock_fatigue_eight_columns=r._replace(lock_fatigue=j.zeros((1, 8), j.int32)),
            lock_fatigue_float=r._replace(lock_fatigue=r.lock_fatigue.astype(j.float32)),
            lock_fatigue_two_rows=r._replace(lock_fatigue=j.concatenate((r.lock_fatigue, r.lock_fatigue))))
        for label, sample in cases.items():
            with self.subTest(sample=label), patch.object(pending_chance, 'sample_chance_inputs', return_value=sample):
                with self.assertRaisesRegex(ValueError, '^' + tail.SAVED_OPERAND_UNAVAILABLE + '$'):
                    restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)

    def test_a_sample_that_cannot_carry_the_item_pick_operand_refuses_by_name(self):
        """W19 only: a sample with the five earlier operands intact but no lawful item_pick refuses by the same name. W06's
        eleven-field _Residual (no `item_pick`) is an actual historical shape."""
        r = self.reference
        w06_residual = namedtuple('W06Residual', 'draws phazing secondary sleep_talk effect shed_skin random_power '
                                                 'residual_ties multihit delayed_accuracy lock_fatigue')
        cases = dict(
            w06_eleven_field_residual=w06_residual(*(getattr(r, name) for name in w06_residual._fields)),
            item_pick_none=r._replace(item_pick=None),
            item_pick_one_side=r._replace(item_pick=r.item_pick[:, :1]),
            item_pick_two_rows=r._replace(item_pick=j.concatenate((r.item_pick, r.item_pick))),
            item_pick_float=r._replace(item_pick=r.item_pick.astype(j.float32)))
        for label, sample in cases.items():
            with self.subTest(sample=label), patch.object(pending_chance, 'sample_chance_inputs', return_value=sample):
                with self.assertRaisesRegex(ValueError, '^' + tail.SAVED_OPERAND_UNAVAILABLE + '$'):
                    restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)

    def test_a_sample_that_cannot_carry_the_crit_third_operand_refuses_by_name(self):
        """W18 only: a sample with K's and W05's operands intact but no lawful crit_third refuses by the same name. W05's
        nine-field _Residual and eleven-field ChanceInputs are the actual historical shapes; the others are malformed."""
        r = self.reference
        residual_names = 'draws phazing secondary sleep_talk effect shed_skin random_power residual_ties multihit'
        w05_residual = namedtuple('W05Residual', residual_names)
        w05_eleven = namedtuple('W05ChanceInputs', 'draws phazing secondary sleep_talk entry_ties initial_tie effect shed_skin '
                                                   'random_power residual_ties multihit')
        cases = dict(
            w05_nine_field_residual=w05_residual(*(getattr(r, name) for name in w05_residual._fields)),
            w05_eleven_field_chance_inputs=w05_eleven(*(getattr(r, name) for name in w05_eleven._fields)),
            crit_third_none=r._replace(crit_third=None),
            crit_third_five_hits=r._replace(crit_third=r.crit_third[:, :, :5]),
            crit_third_one_seat=r._replace(crit_third=r.crit_third[:, :1]),
            crit_third_two_rows=r._replace(crit_third=j.concatenate((r.crit_third, r.crit_third))),
            crit_third_float=r._replace(crit_third=r.crit_third.astype(j.float32)),
            crit_third_bool=r._replace(crit_third=r.crit_third > 0))
        for label, sample in cases.items():
            with self.subTest(sample=label), patch.object(pending_chance, 'sample_chance_inputs', return_value=sample):
                with self.assertRaisesRegex(ValueError, '^' + tail.SAVED_OPERAND_UNAVAILABLE + '$'):
                    restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)

    def test_a_sample_that_cannot_carry_the_conversion_type_operand_refuses_by_name(self):
        """W26 only: every earlier operand intact but no lawful conversion_type one (W05's nine-field _Residual, an absent
        stream, a malformed one) refuses by the same name and never keeps the poisoned prior leaf."""
        r = self.reference
        w05_residual = namedtuple('W05Residual', 'draws phazing secondary sleep_talk effect shed_skin random_power '
                                                 'residual_ties multihit')
        cases = dict(
            w05_nine_field_residual=w05_residual(*(getattr(r, name) for name in w05_residual._fields)),
            none=r._replace(conversion_type=None),
            one_column=r._replace(conversion_type=r.conversion_type[:, :1]),
            two_rows=r._replace(conversion_type=j.concatenate((r.conversion_type, r.conversion_type))),
            floats=r._replace(conversion_type=r.conversion_type.astype(j.float32)))
        for label, sample in cases.items():
            with self.subTest(sample=label), patch.object(pending_chance, 'sample_chance_inputs', return_value=sample):
                with self.assertRaisesRegex(ValueError, '^' + tail.SAVED_OPERAND_UNAVAILABLE + '$'):
                    restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)

    def test_a_paid_residual_writes_no_operand(self):
        """Control: with the residual already paid the tail samples nothing and leaves every saved leaf untouched."""
        request, payload, lines = fixture(paid=True)
        phase = tail.replacement_phase(request, payload, lines)
        self.assertFalse(phase['pending_residual'])
        start = poisoned(self.state, self.reference)
        with patch.object(pending_chance, 'sample_chance_inputs', side_effect=AssertionError('sampled')):
            state, _ = restore(start, self.spec, self.cursors, phase, self.meta)
        np.testing.assert_array_equal(np.asarray(state.random_power_draws), np.asarray(start.random_power_draws))
        np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), np.asarray(start.residual_tie_draws))
        np.testing.assert_array_equal(np.asarray(state.multihit_draws), np.asarray(start.multihit_draws))
        np.testing.assert_array_equal(np.asarray(state.delayed_accuracy_draws), np.asarray(start.delayed_accuracy_draws))
        np.testing.assert_array_equal(np.asarray(state.lock_fatigue_draws), np.asarray(start.lock_fatigue_draws))
        np.testing.assert_array_equal(np.asarray(state.quick_claw_draw), np.asarray(start.quick_claw_draw))
        np.testing.assert_array_equal(np.asarray(state.held_extra_draws), np.asarray(start.held_extra_draws))
        np.testing.assert_array_equal(np.asarray(state.crit_third_draws), np.asarray(start.crit_third_draws))
        np.testing.assert_array_equal(np.asarray(state.conversion_type_draws), np.asarray(start.conversion_type_draws))
        np.testing.assert_array_equal(np.asarray(state.bounce_accuracy_draws), np.asarray(start.bounce_accuracy_draws))

    def test_the_optimized_residual_tuple_carries_both_operands(self):
        """Before: _Residual had six fields, so consumed() dropped both operands (AttributeError on .random_power).
        W05..W27 append their saved operands in exact order."""
        self.assertEqual(pending_chance._Residual._fields[:6],
                         ('draws', 'phazing', 'secondary', 'sleep_talk', 'effect', 'shed_skin'))
        self.assertEqual(pending_chance._Residual._fields[6:8], ('random_power', 'residual_ties'))
        self.assertEqual(pending_chance._Residual._fields[8:],
                         ('multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra',
                          'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertTrue(set(pending_chance._Residual._fields) <= set(transition.ChanceInputs._fields))
        self.assertEqual(tail.SAVED_OPERANDS[:2], (('random_power_draws', 'random_power'),
                                                   ('residual_tie_draws', 'residual_ties')))
        self.assertEqual(tail.SAVED_OPERANDS[2:], (('multihit_draws', 'multihit'),
                                                   ('delayed_accuracy_draws', 'delayed_accuracy'),
                                                   ('lock_fatigue_draws', 'lock_fatigue'),
                                                   ('item_pick_draws', 'item_pick'),
                                                   ('quick_claw_draw', 'quick_claw'),
                                                   ('held_extra_draws', 'held_extra'),
                                                   ('crit_third_draws', 'crit_third'),
                                                   ('conversion_type_draws', 'conversion_type'),
                                                   ('bounce_accuracy_draws', 'bounce_accuracy'),
                                                   ('caller_pick_draws', 'caller_pick'),
                                                   ('metronome_draws', 'metronome')))
        self.assertEqual({leaf for leaf, _ in tail.SAVED_OPERANDS},
                         {'random_power_draws', 'residual_tie_draws', 'multihit_draws',
                          'delayed_accuracy_draws', 'lock_fatigue_draws', 'item_pick_draws',
                          'quick_claw_draw', 'held_extra_draws', 'crit_third_draws', 'conversion_type_draws',
                          'bounce_accuracy_draws', 'caller_pick_draws', 'metronome_draws'})
        consumed = pending_chance.consumed(self.reference)
        for stream in pending_chance._Residual._fields:
            with self.subTest(stream=stream):
                np.testing.assert_array_equal(np.asarray(getattr(consumed, stream)), np.asarray(getattr(self.reference, stream)))
        with patch.object(pending_chance, 'sample_chance_inputs', return_value=consumed):
            state, _ = restore(poisoned(self.state, self.reference), self.spec, self.cursors, self.phase, self.meta)
        self.assert_carried(state, self.reference)

    def test_the_native_refusals_would_apply_to_this_state_but_belong_to_the_native_wire(self):
        """The tail's queue is -1, so conditional_law's queued-move predicate cannot fire on it; its residual-ties predicate
        can (both sides may hold Nightmare and Curse). Both refusals guard the version-1 native resume wire, which the JAX
        world this tail builds never reaches; the JAX step replays the carried copy (asserted above)."""
        self.assertFalse(conditional_law._queued_random_power_reachable({}, dict(queued_actor=-1)))
        bits = NIGHTMARE | CURSED
        data = dict(queued_actor=-1, volatile=((bits,) * 6,) * 2)
        meta = dict(vocabulary=dict(moves=('',), types=('',)))
        self.assertEqual(conditional_law._saved_residual_ties_native_order(meta, data), ('nightmare', 'curse'))


class RegressIntegritySum(unittest.TestCase):
    def counts(self, **changed):
        counts = dict(changed_but_uninvolved=0, changed_involved_unexpected_fields=0, shed_skin_integrity_failures=0,
                      random_power_integrity_failures=0, residual_ties_integrity_failures=0,
                      multihit_integrity_failures=0, delayed_accuracy_integrity_failures=0,
                      lock_fatigue_integrity_failures=0, item_pick_integrity_failures=0,
                      held_extra_integrity_failures=0, quick_claw_integrity_failures=0,
                      crit_third_integrity_failures=0, conversion_type_integrity_failures=0,
                      bounce_accuracy_integrity_failures=0, caller_integrity_failures=0)
        counts.update(changed)
        return counts

    def test_a_residual_ties_integrity_failure_fails_the_run(self):
        """Before: the inline sum at the end of patched_pass omitted residual_ties_integrity_failures (failures 0)."""
        self.assertEqual(v2e_regress.run_failures(self.counts()), 0)
        self.assertEqual(v2e_regress.run_failures(self.counts(residual_ties_integrity_failures=1)), 1)
        for name in ('changed_but_uninvolved', 'changed_involved_unexpected_fields') + v2e_regress.INTEGRITY_COUNTERS:
            with self.subTest(counter=name):
                self.assertEqual(v2e_regress.run_failures(self.counts(**{name: 3})), 3)
        # K's three counters, in K's order, then W05's (VERDICT-W05-DESIGN Q9: retain all three K counters).
        self.assertEqual(v2e_regress.INTEGRITY_COUNTERS[:3], ('shed_skin_integrity_failures',
                                                             'random_power_integrity_failures',
                                                             'residual_ties_integrity_failures'))
        self.assertEqual(v2e_regress.INTEGRITY_COUNTERS, ('shed_skin_integrity_failures', 'random_power_integrity_failures',
                                                         'residual_ties_integrity_failures', 'multihit_integrity_failures',
                                                         'delayed_accuracy_integrity_failures',
                                                         'lock_fatigue_integrity_failures',
                                                         'item_pick_integrity_failures',
                                                         'held_extra_integrity_failures',
                                                         'quick_claw_integrity_failures',
                                                         'crit_third_integrity_failures',
                                                         'conversion_type_integrity_failures',
                                                         'bounce_accuracy_integrity_failures',
                                                         'caller_integrity_failures'))     # W08..W25 last
        self.assertEqual(v2e_regress.run_failures(self.counts(bounce_accuracy_integrity_failures=1)), 1)
        self.assertEqual(v2e_regress.run_failures(self.counts(caller_integrity_failures=1)), 1)

    def test_a_crit_third_integrity_failure_fails_the_run(self):
        """W18 only: a crit_third integrity failure alone fails the run, adds to the others, and is never a silent zero."""
        self.assertEqual(v2e_regress.run_failures(self.counts(crit_third_integrity_failures=1)), 1)
        self.assertEqual(v2e_regress.run_failures(self.counts(crit_third_integrity_failures=2,
                                                              multihit_integrity_failures=1)), 3)
        counts = self.counts();del counts['crit_third_integrity_failures']
        with self.assertRaises(KeyError):
            v2e_regress.run_failures(counts)

    def test_a_multihit_integrity_failure_fails_the_run(self):
        """W05 only: a multihit integrity failure alone fails the run, and adds to the other counters."""
        self.assertEqual(v2e_regress.run_failures(self.counts(multihit_integrity_failures=1)), 1)
        self.assertEqual(v2e_regress.run_failures(self.counts(multihit_integrity_failures=2,
                                                              residual_ties_integrity_failures=1)), 3)

    def test_a_missing_counter_is_not_a_zero(self):
        counts = self.counts();del counts['residual_ties_integrity_failures']
        with self.assertRaises(KeyError):
            v2e_regress.run_failures(counts)
        for name in ('multihit_integrity_failures', 'delayed_accuracy_integrity_failures', 'lock_fatigue_integrity_failures',
                     'item_pick_integrity_failures'):
            counts = self.counts();del counts[name]
            with self.subTest(counter=name), self.assertRaises(KeyError):
                v2e_regress.run_failures(counts)

    def test_the_patched_pass_uses_the_sum_and_initialises_the_counter(self):
        """Source wiring only (the patched pass needs captures and a stepper; not exercised end to end here)."""
        source = inspect.getsource(v2e_regress.patched_pass)
        self.assertIn('failures = run_failures(counts)', source)
        self.assertIn('residual_ties_integrity_failures=0', source)
        self.assertIn("counts['residual_ties_integrity_failures'] +=", source)
        self.assertIn("residual_ties_ok=None if result.get('residual_ties_ok') is None", source)
        # W05: the multihit counter is initialised and accumulated the same way.
        self.assertIn('multihit_integrity_failures=0', source)
        self.assertIn("counts['multihit_integrity_failures'] +=", source)
        self.assertIn("multihit_ok=None if result.get('multihit_ok') is None", source)
        # W06, W19, W18, W26 & W27: and the lock_fatigue, item_pick, crit_third, conversion_type and bounce_accuracy counters.
        self.assertIn('lock_fatigue_integrity_failures=0', source)
        self.assertIn("counts['lock_fatigue_integrity_failures'] +=", source)
        self.assertIn("lock_fatigue_ok=None if result.get('lock_fatigue_ok') is None", source)
        self.assertIn('item_pick_integrity_failures=0', source)
        self.assertIn("counts['item_pick_integrity_failures'] +=", source)
        self.assertIn('crit_third_integrity_failures=0', source)
        self.assertIn("counts['crit_third_integrity_failures'] +=", source)
        self.assertIn("crit_third_ok=None if result.get('crit_third_ok') is None", source)
        self.assertIn('conversion_type_integrity_failures=0', source)
        self.assertIn("counts['conversion_type_integrity_failures'] +=", source)
        self.assertIn('bounce_accuracy_integrity_failures=0', source)
        self.assertIn("counts['bounce_accuracy_integrity_failures'] +=", source)
        self.assertIn("bounce_accuracy_ok=None if result.get('bounce_accuracy_ok') is None", source)


class RegressResidualTiesCascade(unittest.TestCase):
    LEAF = v2e_regress.RESIDUAL_TIE_DRAWS

    def cascade(self, **extra):
        return dict(ko_sides=np.array([False, False]), mon_ok=lambda leaf, side: False, families=(), **extra)

    def test_the_leaf_has_no_side_axis(self):
        self.assertFalse(v2e_regress.has_side_axis(self.LEAF, (4, 8), 4))
        self.assertTrue(v2e_regress.has_side_axis(v2e_regress.RANDOM_POWER_DRAWS, (4, 2), 4))

    def test_a_cascade_lane_accepts_the_copy_only_where_it_equals_its_law(self):
        """Before: a moved deferral's changed copy stayed unexpected even when its law copy agreed (the allowance named
        EFFECT / SHED_SKIN / RANDOM_POWER_DRAWS only)."""
        entry = (self.LEAF, None)
        effects = {'curse': [0]}   # glob=() and no CASCADE_ALLOWED entry: only the saved-copy clause can accept it
        self.assertEqual(v2e_regress.lane_verdict({entry}, effects, {}, cascade=self.cascade(residual_ties_ok=np.bool_(True))),
                         ([], [], [entry]))
        for label, cascade in (('law_disagrees', self.cascade(residual_ties_ok=np.bool_(False))),
                               ('no_evidence', self.cascade(residual_ties_ok=None)),
                               ('absent', self.cascade())):
            with self.subTest(cascade=label):
                self.assertEqual(v2e_regress.lane_verdict({entry}, effects, {}, cascade=cascade), ([entry], [], []))
        # never without a cascade
        self.assertEqual(v2e_regress.lane_verdict({entry}, effects, {}), ([entry], [], []))
        # a side-axis entry of the same name (none exists) is not accepted by this clause
        self.assertEqual(v2e_regress.lane_verdict({(self.LEAF, 0)}, effects, {}, cascade=self.cascade(
            residual_ties_ok=np.bool_(True))), ([(self.LEAF, 0)], [], []))


if __name__ == '__main__':
    unittest.main()
