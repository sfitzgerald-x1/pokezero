"""Gen 3 W03b finding F1: the ordinary native comparator carries the saved random_power copy.

Pure source/algebra controls: no JAX, no native module. The engine-backed controls (actual JAX executor inputs, the native
ordinary step's six-field request, suspended and closed successors of both engines) live in
tests/test_conditioned_native_ordinary.py and use that file's gate.
"""
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
# rust/pokezero-search/src/conditioned_step.rs:21, restated so a change on either side fails here.
RUST_STEP_CHANCE = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie')
RAW = 12345            # a raw random_power value; RAW % 101 == 23
SAME_CLASS = RAW + 101 # a DIFFERENT raw value in the SAME modulo-101 class
# Gen 3 batch W05 (wave-2 refit, design ruling Q2): the multihit stream's frozen per-column bounds, restated as the
# reviewed literal (8 | 16 x 8 | 100 x 3 | 60 x 4 | 4 x 4), not read from the code under test.
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
NO_MULTIHIT = [[0] * 20, [0] * 20]
# Gen 3 batch W21 (WIRE-RULINGS P9): the held_extra stream's per-column bounds, restated as the reviewed literal.
HELD_EXTRA_BOUNDS = (100,) * 6 + (10,) * 9
W21_ROWS = 31          # one quick_claw_draw row, then thirty held_extra_draws rows
CONVERSION_TYPE_BOUND = 12252240   # Gen 3 batch W26 (P7b): lcm(1..17), restated as a literal


def _values(**overrides):
    from gpu_engine.finite_law import COORDINATES
    values = {name: 0 for name, _ in COORDINATES}
    values.update(overrides)
    return values


def _plan(*active):
    """A complete plan whose only active axes are the named random_power coordinates (Psywave's modulo-101 read)."""
    from gpu_engine.finite_law import Axis, COORDINATES, Observation, Plan
    return Plan(tuple(Axis(name, (Observation('modulo', 101),), ('authored Psywave damageCallback',)) if name in active
                      else Axis(name, (), inactive_reason='authored inactive consumer') for name, _ in COORDINATES))


def _stub(law):
    return SimpleNamespace(law=law, native_actions=SimpleNamespace(raw_actions=(2, 1)),
                           address=(('turn', 7), ('keys', (1, 2)), ('next_keys', (3, 4))))


def _capsule(pending, random_power=(0, 0), **overrides):
    value = {'version': 1, 'schema': 'pokezero.suspended-turn', 'pending_residual': pending,
             'forced_switch': [False, False], 'baton_pass': [False, False], 'queued_actor': -1, 'queued_actions': [0, 0],
             'queued_stall': [0, 0], 'residual_draws': [[0] * 12, [0] * 12], 'phazing_draws': [0, 0],
             'secondary_draws': [0, 0], 'sleep_talk_draws': [0, 0], 'replacement_count': 0, 'turn': 8, 'keys': [3, 4],
             'effect_draws': [[0] * 5, [0] * 5], 'shed_skin_draws': [0, 0], 'random_power_draws': list(random_power),
             # The wave-1 integration (W13 binding) appended the saved residual_ties copy to ordinary_law.CAPSULE
             # (conditioned_future.SAVED_RESIDUAL_TIES, shape (8,), bound 2); a complete capsule carries it, all zero here.
             'residual_tie_draws': [0] * 8,
             # Gen 3 batch W05 (wave-2 refit, design ruling Q2/Q3) appended the saved multihit copy after it
             # (conditioned_future.SAVED_MULTIHIT, shape (2, 20), per-column MULTIHIT_BOUNDS); all forty cells zero here.
             'multihit_draws': [list(row) for row in NO_MULTIHIT],
             # Gen 3 batch W08 appended the saved delayed_accuracy copy after it (shape (2,), bound 100).
             'delayed_accuracy_draws': [0, 0],
             # Gen 3 batch W06 appended the saved lock_fatigue copy (conditioned_future.SAVED_LOCK_FATIGUE, shape (2,),
             # bound 4); both seats zero here.
             'lock_fatigue_draws': [0, 0],
             # Gen 3 wave 6 (W19) appended the saved item_pick copy (shape (2,), bound 60); both cells zero here.
             'item_pick_draws': [0, 0],
             # Gen 3 batch W21: the kept Quick Claw draw (KEPT_FIELDS; the authored law's quick_claw draw is 0) and the
             # saved held_extra copy.
             'quick_claw_draw': 0, 'held_extra_draws': [[0] * 15, [0] * 15],
             # Gen 3 batch W18 (wave 9) appended the saved crit_third copy after it (conditioned_future.SAVED_CRIT_THIRD,
             # shape (2, 6), bound 3); all twelve cells zero here.
             'crit_third_draws': [[0] * 6, [0] * 6],
             # Gen 3 batch W26 (M13, P7b) appended the saved conversion_type copy
             # (conditioned_future.SAVED_CONVERSION_TYPE, shape (2,), bound CONVERSION_TYPE_BOUND); both zero here.
             'conversion_type_draws': [0, 0],
             # Gen 3 batch W27 (G9) appended the saved bounce_accuracy copy last (shape (2,), bound 100).
             'bounce_accuracy_draws': [0, 0]}
    value.update(overrides)
    return value


class NativeRequestTests(unittest.TestCase):
    def test_strict_six_field_request_and_random_power_in_the_jax_inputs(self):
        from gpu_engine import ordinary_law as law
        from gpu_engine.finite_law import chance_fields
        text = (ROOT/'rust'/'pokezero-search'/'src'/'conditioned_step.rs').read_text()
        match = re.search(r'fields\(&v\["chance"\],&\[([^\]]*)\]\)', text)
        self.assertIsNotNone(match, 'the Rust ordinary step no longer names its chance fields at one site')
        self.assertEqual(tuple(re.findall(r'"(\w+)"', match.group(1))), RUST_STEP_CHANCE)
        self.assertEqual(law.NATIVE_STEP_CHANCE, RUST_STEP_CHANCE)
        values = _values(**{'random_power.0': RAW, 'random_power.1': SAME_CLASS, 'shed_skin.1': 32, 'effect.0.1': 7})
        fields = chance_fields(values)
        # The JAX executor's ChanceInputs come from chance_fields (fidelity_panel.py:197-202): random_power is among them,
        # as the two raw values.
        self.assertEqual(fields['random_power'], [RAW, SAME_CLASS])
        request = law._native_request(_stub(_plan()), fields)
        self.assertEqual(set(request), {'version', 'schema', 'actions', 'chance', 'address'})
        self.assertEqual((request['version'], request['schema']), (1, 'pokezero.ordinary-step'))
        self.assertEqual(tuple(request['chance']), RUST_STEP_CHANCE)
        self.assertEqual(tuple(json.loads(json.dumps(request))['chance']), RUST_STEP_CHANCE)
        for name in ('random_power', 'shed_skin', 'effect'):
            with self.subTest(jax_only=name):
                self.assertIn(name, fields)
                self.assertNotIn(name, request['chance'])
        self.assertEqual(request['address'], {'turn': 7, 'keys': (1, 2), 'next_keys': (3, 4)})

    def test_unknown_or_missing_chance_field_refuses_instead_of_reaching_the_wire(self):
        from gpu_engine import ordinary_law as law
        from gpu_engine.finite_law import chance_fields
        fields = chance_fields(_values())
        for mutant in ({**fields, 'unexpected': 0}, {k: v for k, v in fields.items() if k != 'random_power'},
                       {k: v for k, v in fields.items() if k != 'initial_tie'}):
            with self.subTest(keys=sorted(mutant)), self.assertRaisesRegex(ValueError, '^ORDINARY_CHANCE_FIELDS_DIFFER$'):
                law._native_request(_stub(_plan()), mutant)

    def test_active_random_power_consumer_refuses_by_name_never_strips(self):
        from gpu_engine import ordinary_law as law
        from gpu_engine.finite_law import chance_fields
        fields = chance_fields(_values())
        self.assertEqual(law.RANDOM_POWER_REFUSAL, 'ORDINARY_NATIVE_RANDOM_POWER_CONSUMER')
        for active in (('random_power.0',), ('random_power.1',), ('random_power.0', 'random_power.1')):
            with self.subTest(active=active):
                plan = _plan(*active)
                self.assertEqual(law._random_power_consumers(plan), active)
                # The common refinement never deactivates a JAX-declared consumer the native step does not name.
                refined = law.refine(plan, [], cap=101 * 101)
                self.assertEqual(law._random_power_consumers(refined), active)
                with self.assertRaisesRegex(ValueError, '^ORDINARY_NATIVE_RANDOM_POWER_CONSUMER: ' + ','.join(active) + '$'):
                    law._native_request(_stub(refined), fields)
        self.assertEqual(law._random_power_consumers(_plan()), ())


class CarryBankTests(unittest.TestCase):
    def test_bank_space_and_capsule_carry_the_two_raw_copies(self):
        from gpu_engine import conditioned_future as c, finite_law, ordinary_law as law
        rows = (('random_power_draws.0', 'random_power.0', 30300), ('random_power_draws.1', 'random_power.1', 30300))
        self.assertEqual(c.RANDOM_POWER_BOUND, finite_law.RANDOM_POWER_BOUND)
        # Fixed positions (ordinary_law.py): NATIVE_BANK is 2 x 12 residual_draws + 3 fields x 2 = 30 rows (0-29); EFFECT_BANK
        # follows: 10 effect rows (30-39 of BANK, 0-9 of EFFECT_BANK), the shed_skin pair (40-41; 10-11), W03b's random_power
        # pair (42-43; 12-13), then exactly the eight residual_tie_draws rows the wave-1 integration (W13 binding) appended
        # (44-51; 14-21). CAPSULE is the 13 native CAPSULE_FIELDS (0-12), then the four JAX-only saved blocks (13-16).
        # Gen 3 batch W05 (wave-2 refit; amended expectation): the bounded W13 slices [44:52] / [16:17] keep the history,
        # and the W05 suffix is declared separately and exactly: BANK and SPACE gain the forty multihit_draws rows (52-91,
        # seat-major, column-minor, finite_law multihit.{seat}.{column} order, per-column bound), CAPSULE gains the fifth
        # JAX-only saved block multihit_draws (17). EFFECT_BANK itself is unchanged.
        # Gen 3 batch W06/W08/W19/W21/W18/W26/W27: each wave's suffix is declared separately and in order.
        w06 = tuple((f'lock_fatigue_draws.{seat}', f'lock_fatigue.{seat}', 4) for seat in range(2))
        later = tuple((f'residual_tie_draws.{col}', f'residual_ties.{col}', 2) for col in range(8))
        w05 = tuple((f'multihit_draws.{seat}.{col}', f'multihit.{seat}.{col}', bound)
                    for seat in range(2) for col, bound in enumerate(MULTIHIT_BOUNDS))
        w27 = tuple((f'bounce_accuracy_draws.{holder}', f'bounce_accuracy.{holder}', 100) for holder in range(2))
        self.assertEqual(len(w05), 40)
        # Gen 3 batch W26: exactly two conversion_type_draws rows after them (92-93), and a sixth JAX-only block (18).
        w26 = tuple((f'conversion_type_draws.{seat}', f'conversion_type.{seat}', CONVERSION_TYPE_BOUND) for seat in range(2))
        self.assertEqual(law.BANK[42:44], rows)
        self.assertEqual(law.BANK[44:52], later)
        self.assertEqual(law.BANK[52:92], w05)
        # Gen 3 batch W08 appends 92-93, W06 appends 94-95, W19 appends 96-97, W21 appends 98-128 (31 rows),
        # W18 appends 129-140 (12 rows), W26 appends 141-142 (2 rows), and W27 appends 143-144 (2 rows).
        w08 = tuple((f'delayed_accuracy_draws.{seat}', f'delayed_accuracy.{seat}', 100) for seat in range(2))
        w19 = tuple((f'item_pick_draws.{seat}', f'item_pick.{seat}', 60) for seat in range(2))
        w21 = (('quick_claw_draw', 'quick_claw', 5),) + tuple(
            (f'held_extra_draws.{seat}.{col}', f'held_extra.{seat}.{col}', bound)
            for seat in range(2) for col, bound in enumerate(HELD_EXTRA_BOUNDS))
        w18 = tuple((f'crit_third_draws.{side}.{hit - 1}', f'crit_third.{side}.{hit}', 3)
                    for side in range(2) for hit in range(1, 7))
        self.assertEqual(len(w21), W21_ROWS)
        self.assertEqual(law.BANK[92:94], w08)
        self.assertEqual(law.BANK[94:96], w06)
        self.assertEqual(law.BANK[96:98], w19)
        self.assertEqual(law.BANK[98:129], w21)
        self.assertEqual(law.BANK[129:141], w18)
        self.assertEqual(law.BANK[141:143], w26)
        self.assertEqual(law.BANK[143:], w27)
        self.assertEqual(law.EFFECT_BANK[10:12], (('shed_skin_draws.0', 'shed_skin.0', 100), ('shed_skin_draws.1', 'shed_skin.1', 100)))
        self.assertEqual(law.EFFECT_BANK[14:], later)
        self.assertEqual(law.SPACE.bounds[42:44], tuple((name, bound) for name, _, bound in rows))
        self.assertEqual(law.SPACE.bounds[44:52], tuple((name, bound) for name, _, bound in later))
        self.assertEqual(law.SPACE.bounds[52:92], tuple((name, bound) for name, _, bound in w05))
        self.assertEqual(law.SPACE.bounds[92:94], tuple((name, bound) for name, _, bound in w08))
        self.assertEqual(law.SPACE.bounds[94:96], tuple((name, bound) for name, _, bound in w06))
        self.assertEqual(law.SPACE.bounds[96:98], tuple((name, bound) for name, _, bound in w19))
        self.assertEqual(law.SPACE.bounds[98:129], tuple((name, bound) for name, _, bound in w21))
        self.assertEqual(law.SPACE.bounds[129:141], tuple((name, bound) for name, _, bound in w18))
        self.assertEqual(law.SPACE.bounds[141:143], tuple((name, bound) for name, _, bound in w26))
        self.assertEqual(law.SPACE.bounds[143:], tuple((name, bound) for name, _, bound in w27))
        self.assertEqual(law.CAPSULE[:13], c.CAPSULE_FIELDS)
        self.assertEqual(law.CAPSULE[13:16], (c.SAVED_BLOCK, c.SAVED_CURE, c.SAVED_RANDOM_POWER))
        self.assertEqual(law.CAPSULE[16:17], (c.SAVED_RESIDUAL_TIES,))
        self.assertEqual(law.CAPSULE[17:19], (c.SAVED_MULTIHIT, c.SAVED_DELAYED_ACCURACY))
        self.assertEqual(law.CAPSULE[19:21], (c.SAVED_LOCK_FATIGUE, c.SAVED_ITEM_PICK))
        self.assertEqual(law.CAPSULE[21:23], (c.SAVED_QUICK_CLAW, c.SAVED_HELD_EXTRA))
        self.assertEqual(law.CAPSULE[23:], (c.SAVED_CRIT_THIRD, c.SAVED_CONVERSION_TYPE, c.SAVED_BOUNCE_ACCURACY))
        self.assertEqual(c.SAVED_BOUNCE_ACCURACY, 'bounce_accuracy_draws')
        self.assertIn(c.SAVED_BOUNCE_ACCURACY, law.BANK_FIELDS)
        self.assertNotIn(c.SAVED_BOUNCE_ACCURACY, c.CAPSULE_FIELDS)
        self.assertEqual(c.SAVED_MULTIHIT, 'multihit_draws')
        self.assertEqual(c.SAVED_LOCK_FATIGUE, 'lock_fatigue_draws')
        self.assertEqual(c.SAVED_CRIT_THIRD, 'crit_third_draws')
        self.assertEqual(c.SAVED_CONVERSION_TYPE, 'conversion_type_draws')
        self.assertIn(c.SAVED_LOCK_FATIGUE, law.BANK_FIELDS)
        self.assertIn(c.SAVED_CRIT_THIRD, law.BANK_FIELDS)
        self.assertIn(c.SAVED_CONVERSION_TYPE, law.BANK_FIELDS)
        self.assertFalse(any('lock_fatigue' in name for name, _, _ in law.NATIVE_BANK))
        self.assertFalse(any('crit_third' in name for name, _, _ in law.NATIVE_BANK))
        self.assertFalse(any('conversion_type' in name for name, _, _ in law.NATIVE_BANK))
        self.assertNotIn(c.SAVED_LOCK_FATIGUE, c.CAPSULE_FIELDS)
        self.assertNotIn(c.SAVED_CRIT_THIRD, c.CAPSULE_FIELDS)
        self.assertNotIn(c.SAVED_CONVERSION_TYPE, c.CAPSULE_FIELDS)
        self.assertIn(c.SAVED_RANDOM_POWER, law.BANK_FIELDS)
        self.assertIn(c.SAVED_MULTIHIT, law.BANK_FIELDS)
        # The native ordinary-step bank (the Rust wire) is unchanged: the saved copy is JAX-only, like shed_skin.
        self.assertFalse(any('random_power' in name for name, _, _ in law.NATIVE_BANK))
        self.assertNotIn(c.SAVED_RANDOM_POWER, c.CAPSULE_FIELDS)
        self.assertFalse(any('multihit' in name for name, _, _ in law.NATIVE_BANK))
        self.assertNotIn(c.SAVED_MULTIHIT, c.CAPSULE_FIELDS)

    def test_capsule_validation_drops_types_and_bounds(self):
        from gpu_engine import ordinary_law as law
        self.assertEqual(dict(law._capsule(_capsule(True, (RAW, 30299))))['random_power_draws'], (RAW, 30299))
        missing = _capsule(True, (RAW, 0))
        del missing['random_power_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(missing)
        for bad, code in (([RAW], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: random_power_draws'),
                          ([RAW, 0, 0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: random_power_draws'),
                          ([True, 0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: random_power_draws'),
                          ([0, 30300], 'ORDINARY_CAPSULE_BANK: random_power_draws.1'),
                          ([-1, 0], 'ORDINARY_CAPSULE_BANK: random_power_draws.0')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                law._capsule(_capsule(True, random_power=(0, 0), random_power_draws=bad))
        # Gen 3 batch W05: the saved multihit copy, independently of the random_power copy. Positive: every cell at its
        # column's largest value is kept exactly; a missing copy, a partial or mis-shaped bank, a bool cell and a cell
        # outside its column bound refuse by name.
        top = [[bound - 1 for bound in MULTIHIT_BOUNDS] for _ in range(2)]
        self.assertEqual(dict(law._capsule(_capsule(True, multihit_draws=top)))['multihit_draws'],
                         tuple(tuple(row) for row in top))
        missing = _capsule(True)
        del missing['multihit_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(missing)

        def cell(seat, column, value):
            bank = [list(row) for row in NO_MULTIHIT]
            bank[seat][column] = value
            return bank
        for bad, code in (([[0] * 20], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: multihit_draws'),
                          ([[0] * 19, [0] * 19], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: multihit_draws'),
                          ([[0] * 20] * 3, 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: multihit_draws'),
                          (cell(1, 4, True), 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: multihit_draws'),
                          (cell(0, 0, 8), 'ORDINARY_CAPSULE_BANK: multihit_draws.0.0'),
                          (cell(1, 19, 4), 'ORDINARY_CAPSULE_BANK: multihit_draws.1.19'),
                          (cell(0, 11, -1), 'ORDINARY_CAPSULE_BANK: multihit_draws.0.11')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                law._capsule(_capsule(True, multihit_draws=bad))
        # Gen 3 batch W08: the saved delayed_accuracy copy, the same way.
        self.assertEqual(dict(law._capsule(_capsule(True, delayed_accuracy_draws=[99, 3])))['delayed_accuracy_draws'],
                         (99, 3))
        missing = _capsule(True)
        del missing['delayed_accuracy_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(missing)
        for bad, code in (([0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: delayed_accuracy_draws'),
                          ([0, 0, 0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: delayed_accuracy_draws'),
                          ([True, 0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: delayed_accuracy_draws'),
                          ([0, 100], 'ORDINARY_CAPSULE_BANK: delayed_accuracy_draws.1'),
                          ([-1, 0], 'ORDINARY_CAPSULE_BANK: delayed_accuracy_draws.0')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                law._capsule(_capsule(True, delayed_accuracy_draws=bad))
        # Gen 3 batch W06: the saved lock_fatigue copy, the same way (shape (2,), bound 4).
        self.assertEqual(dict(law._capsule(_capsule(True, lock_fatigue_draws=[3, 1])))['lock_fatigue_draws'], (3, 1))
        for bad, code in (([3], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: lock_fatigue_draws'),
                          ([0, 0, 0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: lock_fatigue_draws'),
                          ([True, 0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: lock_fatigue_draws'),
                          ([4, 0], 'ORDINARY_CAPSULE_BANK: lock_fatigue_draws.0'),
                          ([0, -1], 'ORDINARY_CAPSULE_BANK: lock_fatigue_draws.1')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                law._capsule(_capsule(True, lock_fatigue_draws=bad))


class OutputLawTests(unittest.TestCase):
    """Pending outputs copy random_power.s, closed ones carry Constant(0); the saved RAW value is the identity."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import carry_law as algebra
        cls.plan = _plan('random_power.0')
        cls.cells = tuple(algebra.execution_cells(cls.plan, cap=101))

    def cell(self, residue):
        cell = next(c for c in self.cells if dict(c.case.values)['random_power.0'] == residue)
        self.assertEqual(len(dict(cell.domains)['random_power.0']), 300)
        return cell

    def output(self, pending, saved, expressions=None, physical=()):
        from gpu_engine import carry_law as algebra, ordinary_law as law
        if expressions is None:
            expressions = tuple((name, algebra.Copy(coordinate) if pending else algebra.Constant(0))
                                for name, coordinate, _ in law.BANK)
        return law.Output(physical, law._capsule(_capsule(pending, saved)), expressions)

    def test_suspended_output_copies_and_closed_output_is_zero(self):
        from gpu_engine import carry_law as algebra, ordinary_law as law
        cell = self.cell(23)
        pending = self.output(True, (23, 0))
        rows = dict(pending.expressions)
        self.assertEqual(rows['random_power_draws.0'], algebra.Copy('random_power.0'))
        self.assertEqual(rows['random_power_draws.1'], algebra.Copy('random_power.1'))
        term = pending.term(self.plan, cell)
        index = [name for name, _ in law.SPACE.bounds].index('random_power_draws.0')
        self.assertEqual(term.pattern[index][0], 1)                       # a copy of the whole cell domain
        self.assertEqual(term.pattern[index][2], tuple(range(23, 30300, 101)))
        closed = self.output(False, (0, 0))
        self.assertEqual(dict(closed.expressions)['random_power_draws.0'], algebra.Constant(0))
        self.assertEqual(closed.term(self.plan, cell).pattern[index], (0, 0))

    def test_mutants_dropping_or_changing_a_saved_raw_value_within_its_class_are_detected(self):
        from gpu_engine import ordinary_law as law
        cell = self.cell(23)
        self.output(True, (23, 0)).term(self.plan, cell)                  # control: the exact raw copy
        for saved, name in (((23 + 101, 0), 'random_power_draws.0'),   # same modulo-101 class, different raw value
                            ((23 + 101 * 299, 0), 'random_power_draws.0'),
                            ((0, 23), 'random_power_draws.0'),          # moved to the other seat
                            ((23, 101), 'random_power_draws.1')):       # the inactive seat's 0 changed within class
            with self.subTest(saved=saved), self.assertRaisesRegex(
                    ValueError, '^NUMERIC_OUTPUT_DOES_NOT_MATCH_COPY_CONSTANT_PROOF: ' + name + '$'):
                self.output(True, saved).term(self.plan, cell)
        with self.subTest(closed_nonzero=True), self.assertRaisesRegex(
                ValueError, '^NUMERIC_OUTPUT_DOES_NOT_MATCH_COPY_CONSTANT_PROOF: random_power_draws.0$'):
            self.output(False, (23, 0)).term(self.plan, cell)
        dropped = _capsule(True, (23, 0))
        del dropped['random_power_draws']
        with self.subTest(dropped=True), self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(dropped)
        # An Output whose ordered expressions omit the two rows cannot form a term. The rows are removed by name: since the
        # wave-1 integration (W13 binding) appended residual_tie_draws after them, [:-2] would drop residual_tie_draws.6/.7.
        short = self.output(True, (23, 0))
        without = tuple(row for row in short.expressions if not row[0].startswith('random_power_draws.'))
        self.assertEqual(len(without), len(short.expressions) - 2)
        with self.subTest(missing_expressions=True), self.assertRaises(ValueError):
            law.Output(short.physical, short.capsule, without).term(self.plan, cell)

    def test_a_representative_constant_is_not_the_copy_law(self):
        # A native output that labelled the saved copy by its cell's representative (Constant), instead of
        # Copy(random_power.0), passes the per-cell numeric check yet is a different law, and the exact comparison sees it.
        # Each cell's physical output is labelled by its residue so the symbolic comparison groups one reference and one
        # native row per physical key (bounded work; the copy domains are 300 raw values each).
        from fractions import Fraction
        from gpu_engine import carry_law as algebra, ordinary_law as law

        def law_of(constant):
            terms = []
            for cell in self.cells:
                residue = dict(cell.case.values)['random_power.0']
                expressions = tuple((name, (algebra.Constant(residue) if constant else algebra.Copy(coordinate))
                                     if name == 'random_power_draws.0' else algebra.Constant(0))
                                    for name, coordinate, _ in law.BANK)
                terms.append(self.output(True, (residue, 0), expressions,
                                         (('authored.cell_residue', residue),)).term(self.plan, cell))
            return algebra.OutputLaw(law.SPACE, tuple(terms))

        reference = law_of(False)
        same = algebra.compare(reference, law_of(False), mass_tolerance=Fraction(), max_nodes=10**6)
        self.assertEqual(same.half_l1, 0)
        mutant = algebra.compare(reference, law_of(True), mass_tolerance=Fraction(), max_nodes=10**6)
        self.assertGreater(mutant.half_l1, 0)


class LegacyEvidenceSchemaTests(unittest.TestCase):
    def test_route_criteria_and_evidence_schemas_stay_distinct(self):
        from gpu_engine import ordinary_panel as panel
        self.assertEqual(panel.SCHEMA, 'pokezero.complete-ordinary-carry-panel.v1')
        self.assertEqual(panel.EVIDENCE, 'pokezero.complete-ordinary-cell-emissions.v1')
        self.assertEqual(panel.dispatch('ordinary_carry')['criterion'], 'exact-rational-full-output-law')
        for route in ('legacy', 'conditional'):
            self.assertEqual(panel.dispatch(route)['criterion'], 'legacy-per-key-tolerance')
        for route in ('refused', 'source_failure'):
            self.assertEqual(panel.dispatch(route)['criterion'], 'whole-slot-unit-unknown')

    def test_isolated_missing_w03b_evidence_is_refused_not_zero_filled(self):
        # The ISOLATED missing-W03b negative: a synthetic packet that lacks only W03b's random_power_draws (capsule field and
        # its two space rows) while keeping the later W13 residual_tie_draws. It is not a historical generation (no
        # emission ever carried W13's rows without W03b's); it shows the W03b omission alone is refused, not zero-filled.
        from gpu_engine import ordinary_law as law
        legacy = _capsule(True)
        del legacy['random_power_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)
        legacy_space = tuple(row for row in law.SPACE.bounds if not row[0].startswith('random_power_draws.'))
        self.assertEqual(len(legacy_space), len(law.SPACE.bounds) - 2)
        self.assertNotEqual(json.dumps(legacy_space), json.dumps(law.SPACE.bounds))

    def test_pre_f1_ordinary_evidence_is_refused_not_zero_filled(self):
        # Genuine historical pre-F1 emissions predate BOTH later additions: their capsule carries neither W03b's
        # random_power_draws nor the wave-1 integration's (W13 binding) residual_tie_draws, and their space has neither the
        # two random_power_draws rows nor the eight residual_tie_draws rows. Neither is silently completed: the capsule
        # refuses, and audit_evidence's space binding differs. (Gen 3 batch W05: they carry W05's multihit_draws copy and
        # its forty rows even less, nor W08/W06/W19/W21/W18/W26/W27's saved copies; those omissions are removed too, so the packet
        # is the genuine pre-F1 shape.)
        from gpu_engine import ordinary_law as law
        legacy = _capsule(True)
        del legacy['random_power_draws']
        del legacy['residual_tie_draws']
        del legacy['multihit_draws']
        del legacy['delayed_accuracy_draws']                               # W08's, later still
        del legacy['lock_fatigue_draws']                                   # W06's, wave 5
        del legacy['item_pick_draws']                                      # W19's, wave 6
        del legacy['quick_claw_draw'], legacy['held_extra_draws']          # W21's, wave 8
        del legacy['crit_third_draws']                                     # W18's, wave 9
        del legacy['conversion_type_draws']                                # W26's, wave 11
        del legacy['bounce_accuracy_draws']                                # W27's, wave 12
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)
        legacy_space = tuple(row for row in law.SPACE.bounds
                             if not row[0].startswith(('random_power_draws.', 'residual_tie_draws.', 'multihit_draws.',
                                                       'delayed_accuracy_draws.', 'lock_fatigue_draws.', 'item_pick_draws.',
                                                       'quick_claw_draw', 'held_extra_draws.', 'crit_third_draws.',
                                                       'conversion_type_draws.', 'bounce_accuracy_draws.')))
        self.assertEqual(len(legacy_space), len(law.SPACE.bounds) - 2 - 8 - 40 - 2 - 2 - 2 - W21_ROWS - 12 - 2 - 2)
        self.assertNotEqual(json.dumps(legacy_space), json.dumps(law.SPACE.bounds))

    def test_pre_w05_ordinary_evidence_is_refused_not_zero_filled(self):
        # Gen 3 batch W05 (wave-2 refit): genuine pre-W05 emissions (the wave-1 closure K) carry W03b's random_power_draws
        # and W13's residual_tie_draws but not W05's multihit_draws copy, and their space lacks its forty rows. The capsule
        # refuses rather than zero-filling the copy, and the space binding differs; with the copy restored it is accepted.
        # (Gen 3 batches W06..W27: they lack their later saved copies and rows as well, removed too.)
        from gpu_engine import ordinary_law as law
        # Gen 3 waves 6..9: they lack W19/W21/W18's later copies as well. The multihit omission alone is refused too.
        without_multihit = _capsule(True)
        del without_multihit['multihit_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(without_multihit)
        legacy = _capsule(True)
        del legacy['multihit_draws']
        del legacy['delayed_accuracy_draws']
        del legacy['lock_fatigue_draws']
        del legacy['item_pick_draws']
        del legacy['quick_claw_draw'], legacy['held_extra_draws']          # W21's, wave 8
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)                                          # the W05 copy alone missing
        del legacy['crit_third_draws']
        del legacy['conversion_type_draws']
        del legacy['bounce_accuracy_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)
        self.assertEqual(dict(law._capsule(_capsule(True)))['multihit_draws'], tuple(tuple(row) for row in NO_MULTIHIT))
        legacy_space = tuple(row for row in law.SPACE.bounds
                             if not row[0].startswith(('multihit_draws.', 'delayed_accuracy_draws.', 'lock_fatigue_draws.',
                                                       'item_pick_draws.', 'quick_claw_draw', 'held_extra_draws.',
                                                       'crit_third_draws.', 'conversion_type_draws.',
                                                       'bounce_accuracy_draws.')))
        self.assertEqual(len(legacy_space), len(law.SPACE.bounds) - 40 - 2 - 2 - 2 - W21_ROWS - 12 - 2 - 2)
        self.assertEqual(legacy_space[-8:], tuple((f'residual_tie_draws.{col}', 2) for col in range(8)))
        self.assertNotEqual(json.dumps(legacy_space), json.dumps(law.SPACE.bounds))

    def test_pre_w08_ordinary_evidence_is_refused_not_zero_filled(self):
        # Gen 3 batch W08: genuine wave-2 emissions carry W05's multihit copy but no later-wave copies.
        from gpu_engine import ordinary_law as law
        legacy = _capsule(True)
        for k in ('delayed_accuracy_draws', 'lock_fatigue_draws', 'item_pick_draws', 'quick_claw_draw',
                  'held_extra_draws', 'crit_third_draws', 'conversion_type_draws', 'bounce_accuracy_draws'):
            del legacy[k]
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)
        legacy_space = tuple(row for row in law.SPACE.bounds
                             if not row[0].startswith(('delayed_accuracy_draws.', 'lock_fatigue_draws.',
                                                       'item_pick_draws.', 'quick_claw_draw', 'held_extra_draws.',
                                                       'crit_third_draws.', 'conversion_type_draws.',
                                                       'bounce_accuracy_draws.')))
        self.assertEqual(legacy_space, law.SPACE.bounds[:92])
        self.assertNotEqual(json.dumps(legacy_space), json.dumps(law.SPACE.bounds))

    def test_pre_w06_ordinary_evidence_is_refused_not_zero_filled(self):
        # Gen 3 batch W06: genuine Wave 4 emissions carry every earlier copy but not lock_fatigue_draws.
        from gpu_engine import ordinary_law as law
        legacy = _capsule(True)
        del legacy['lock_fatigue_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)
        self.assertEqual(dict(law._capsule(_capsule(True)))['lock_fatigue_draws'], (0, 0))
        legacy_space = tuple(row for row in law.SPACE.bounds if not row[0].startswith('lock_fatigue_draws.'))
        self.assertEqual(len(legacy_space), len(law.SPACE.bounds) - 2)

    def test_pre_w18_ordinary_evidence_is_refused_not_zero_filled(self):
        # Gen 3 batch W18: genuine W21 emissions carry every copy but crit_third_draws; the same rule as above.
        from gpu_engine import ordinary_law as law
        legacy = _capsule(True)
        del legacy['crit_third_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)
        self.assertEqual(dict(law._capsule(_capsule(True, crit_third_draws=[[0, 1, 2, 0, 1, 2], [2, 1, 0, 2, 1, 0]])))[
            'crit_third_draws'], ((0, 1, 2, 0, 1, 2), (2, 1, 0, 2, 1, 0)))
        for bad, code in (([[0] * 6], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: crit_third_draws'),
                          ([[0] * 5, [0] * 5], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: crit_third_draws'),
                          ([[0] * 6, [0, 0, 0, 0, 0, 3]], 'ORDINARY_CAPSULE_BANK: crit_third_draws.1.5')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                law._capsule(_capsule(True, crit_third_draws=bad))
        legacy_space = tuple(row for row in law.SPACE.bounds
                             if not row[0].startswith(('crit_third_draws.', 'conversion_type_draws.',
                                                       'bounce_accuracy_draws.')))
        self.assertEqual(len(legacy_space), len(law.SPACE.bounds) - 12 - 2 - 2)
        self.assertEqual(legacy_space, law.SPACE.bounds[:-16])

    def test_pre_w26_ordinary_evidence_is_refused_not_zero_filled(self):
        # Gen 3 batch W26: genuine Wave 10 emissions carry every earlier copy but not conversion_type_draws, and
        # their space lacks its two rows.
        from gpu_engine import ordinary_law as law
        legacy = _capsule(True)
        del legacy['conversion_type_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)
        self.assertEqual(dict(law._capsule(_capsule(True)))['conversion_type_draws'], (0, 0))
        legacy_space = tuple(row for row in law.SPACE.bounds
                             if not row[0].startswith(('conversion_type_draws.', 'bounce_accuracy_draws.')))
        self.assertEqual(len(legacy_space), len(law.SPACE.bounds) - 2 - 2)
        self.assertEqual(legacy_space[-1], ('crit_third_draws.1.5', 3))
        self.assertNotEqual(json.dumps(legacy_space), json.dumps(law.SPACE.bounds))

    def test_pre_w27_ordinary_evidence_is_refused_not_zero_filled(self):
        # Gen 3 batch W27 (G9): a genuine Wave 11 emission lacks only the saved bounce_accuracy copy and its two rows. The
        # capsule refuses rather than zero-filling; with the copy restored it is accepted; malformed copies refuse.
        from gpu_engine import ordinary_law as law
        legacy = _capsule(True)
        del legacy['bounce_accuracy_draws']
        with self.assertRaisesRegex(ValueError, '^ORDINARY_CAPSULE_FIELDS$'):
            law._capsule(legacy)
        self.assertEqual(dict(law._capsule(_capsule(True, bounce_accuracy_draws=[7, 99])))['bounce_accuracy_draws'], (7, 99))
        self.assertEqual(law.SPACE.bounds[-2:], (('bounce_accuracy_draws.0', 100), ('bounce_accuracy_draws.1', 100)))
        self.assertEqual(law.SPACE.bounds[-3], ('conversion_type_draws.1', 12252240))
        for bad, code in (([0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: bounce_accuracy_draws'),
                          ([True, 0], 'ORDINARY_CAPSULE_TYPE_OR_SHAPE: bounce_accuracy_draws'),
                          ([0, 100], 'ORDINARY_CAPSULE_BANK: bounce_accuracy_draws.1'),
                          ([-1, 0], 'ORDINARY_CAPSULE_BANK: bounce_accuracy_draws.0')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '^' + re.escape(code) + '$'):
                law._capsule(_capsule(True, bounce_accuracy_draws=bad))


if __name__ == '__main__':
    unittest.main()
