"""Finite-law accounting tests, not a declaration of transition-rule coverage."""
from fractions import Fraction
import unittest
from gpu_engine.finite_law import (
    Axis, COORDINATES, CardinalityRefusal, Observation, Plan, compare_laws, partition, pushforward,
)


def plan(changes=None):
    changes = changes or {}
    return Plan(tuple(Axis(name, changes[name], source_uses=("authored rule",)) if name in changes
                      else Axis(name, (), inactive_reason="authored function does not read this coordinate")
                      for name, _ in COORDINATES))


# The wave-1 integration layout (55 coordinates), FROZEN as a historical literal: it is the exact prefix of the
# current layout and is never recomputed from production.
WAVE1_COORDINATES = (
    ('draws.0.0', 2), ('draws.0.1', 100), ('draws.0.2', 100), ('draws.0.3', 100), ('draws.0.4', 16),
    ('draws.0.5', 16), ('draws.0.6', 100), ('draws.0.7', 4), ('draws.0.8', 8), ('draws.0.9', 2),
    ('draws.0.10', 2), ('draws.0.11', 2),
    ('draws.1.0', 2), ('draws.1.1', 100), ('draws.1.2', 100), ('draws.1.3', 100), ('draws.1.4', 16),
    ('draws.1.5', 16), ('draws.1.6', 100), ('draws.1.7', 4), ('draws.1.8', 8), ('draws.1.9', 2),
    ('draws.1.10', 2), ('draws.1.11', 2),
    ('phazing.0', 60), ('phazing.1', 60), ('secondary.0', 100), ('secondary.1', 100),
    ('sleep_talk.0', 60), ('sleep_talk.1', 60), ('entry_ties.0', 2), ('entry_ties.1', 2),
    ('initial_tie', 2),
    ('effect.0.0', 16), ('effect.0.1', 16), ('effect.0.2', 4), ('effect.0.3', 2),
    ('effect.1.0', 16), ('effect.1.1', 16), ('effect.1.2', 4), ('effect.1.3', 2),
    ('effect.0.4', 2), ('effect.1.4', 2),
    ('shed_skin.0', 100), ('shed_skin.1', 100),
    ('random_power.0', 30300), ('random_power.1', 30300),
    ('residual_ties.0', 2), ('residual_ties.1', 2), ('residual_ties.2', 2), ('residual_ties.3', 2),
    ('residual_ties.4', 2), ('residual_ties.5', 2), ('residual_ties.6', 2), ('residual_ties.7', 2),
)
# Gen 3 batch W05 (multi-hit), per-seat column bounds in the reviewed frozen column order: 0 hit count (8); 1-6 the
# critical/damage rolls of hits 3-5 (16); 7-8 dormant, Beat Up (16); 9-10 later Triple Kick accuracy (100);
# 11 Twineedle's second secondary (100); 12-15 contact rolls of hits 2-5 (60); 16-19 Effect Spore durations (4).
W05_SEATS = 2
W05_COLUMN_BOUNDS = (8, 16, 16, 16, 16, 16, 16, 16, 16, 100, 100, 100, 60, 60, 60, 60, 4, 4, 4, 4)
# Seat-major, column-minor, appended after the eight residual_ties coordinates.
W05_COORDINATES = tuple((f'multihit.{seat}.{column}', bound)
                        for seat in range(W05_SEATS) for column, bound in enumerate(W05_COLUMN_BOUNDS))
# Gen 3 batch W21 (WIRE-RULINGS I4.R3, I4.R5), frozen literal: the battle-wide Quick Claw roll, then per seat six King's Rock
# rolls (100) and nine Focus Band rolls (10: hits 1-6, a delayed impact, the confusion self-hit, the kick crash).
W21_COORDINATES = (('quick_claw', 5),) + tuple((f'held_extra.{seat}.{column}', 100 if column < 6 else 10)
                                               for seat in range(2) for column in range(15))
# Gen 3 batch W18 (G8): crit_third, side-major, hits 1..6, bound 3, appended after the W21 coordinates.
W18_COORDINATES = tuple((f'crit_third.{side}.{hit}', 3) for side in range(2) for hit in range(1, 7))
# Gen 3 batch W26 (M13): one conversion_type draw per seat, bound lcm(1..17) as a literal, appended after W18's twelve.
W26_COORDINATES = (('conversion_type.0', 12252240), ('conversion_type.1', 12252240))
# Gen 3 batch W27 (G9): the reflected copy's accuracy roll, one coordinate per Magic Coat holder, appended after W26's.
W27_COORDINATES = (('bounce_accuracy.0', 100), ('bounce_accuracy.1', 100))


class FiniteLawTests(unittest.TestCase):
    def test_full_physical_inventory(self):
        # 33 original coordinates, ten effect axes, two independent residual cure rolls, then (Gen 3 batch W03b, X10) the
        # two random_power axes: 47. The wave-1 integration (W13 binding) then appends the eight residual_ties columns
        # (finite_law.py: one coordinate per frozen column, RESIDUAL_TIES_COLUMNS = 8): 47 + 8 = 55.
        # Derivation of 55 from the declaration: draws 2 sides x 12 DRAW_BOUNDS = 24 (positions 0-23); phazing,
        # secondary, sleep_talk, entry_ties x 2 sides = 8 (24-31); initial_tie 1 (32); effect 2 x 4 + 2 = 10 (33-42);
        # shed_skin 2 (43-44); random_power 2 (45-46); residual_ties 8 (47-54).
        # Gen 3 batch W05 (wave-2 refit) then appends the multihit stream, 2 seats x 20 columns = 40 (55-94): 55 + 40 = 95.
        # Gen 3 batch W06 (wave 5) appends lock_fatigue, W19 item_pick, W21 quick_claw + held_extra, W18 crit_third, W26 conversion_type, and W27 bounce_accuracy.
        # The historical 55-coordinate layout stays checked as the frozen prefix.
        self.assertEqual(len(WAVE1_COORDINATES), 55)
        self.assertEqual(len(dict(WAVE1_COORDINATES)), 55)
        self.assertEqual(len(W05_COLUMN_BOUNDS), 20)
        self.assertEqual(len(W05_COORDINATES), 40)
        # Wave 3 (W08) appends delayed_accuracy (95-96), Wave 5 (W06) lock_fatigue (97-98), Wave 6 (W19) item_pick
        # (99-100), Gen 3 batch W21 quick_claw + 30 held_extra (101-131), Wave 9 (W18) 12 crit_third (132-143),
        # Wave 11 (W26) 2 conversion_type (144-145), and Wave 12 (W27) 2 bounce_accuracy (146-147): 148.
        self.assertEqual(len(W21_COORDINATES), 31)
        self.assertEqual(len(COORDINATES), 148)
        self.assertEqual(len(dict(COORDINATES)), 148)
        self.assertEqual(COORDINATES[:55], WAVE1_COORDINATES)
        self.assertEqual(COORDINATES[43:45], (('shed_skin.0', 100), ('shed_skin.1', 100)))
        # W03b's pair at its fixed position, then the exact later slice the W13 binding added.
        self.assertEqual(COORDINATES[45:47], (('random_power.0', 30300), ('random_power.1', 30300)))
        self.assertEqual(COORDINATES[47:55], tuple((f'residual_ties.{c}', 2) for c in range(8)))
        # The exact W05 slice, then the exact W08, W06, W19, W21, W18, W26 and W27 suffixes, and nothing after them.
        self.assertEqual(COORDINATES[55:95], W05_COORDINATES)
        self.assertEqual(COORDINATES[95:97], (('delayed_accuracy.0', 100), ('delayed_accuracy.1', 100)))
        self.assertEqual(COORDINATES[97:99], (('lock_fatigue.0', 4), ('lock_fatigue.1', 4)))
        self.assertEqual(COORDINATES[99:101], (('item_pick.0', 60), ('item_pick.1', 60)))
        self.assertEqual(COORDINATES[101:132], W21_COORDINATES)
        self.assertEqual((COORDINATES[101], COORDINATES[102], COORDINATES[131]),
                         (('quick_claw', 5), ('held_extra.0.0', 100), ('held_extra.1.14', 10)))
        self.assertEqual(COORDINATES[132:144], W18_COORDINATES)
        self.assertEqual(COORDINATES[144:146], W26_COORDINATES)
        self.assertEqual(COORDINATES[146:], W27_COORDINATES)
        self.assertEqual(COORDINATES[55], ('multihit.0.0', 8))
        self.assertEqual(COORDINATES[74], ('multihit.0.19', 4))
        self.assertEqual(COORDINATES[75], ('multihit.1.0', 8))
        self.assertEqual(COORDINATES[94], ('multihit.1.19', 4))

    def test_shared_draw_refines_one_axis_not_independent_coins(self):
        p = plan({'draws.0.2': (Observation('less_than', 25), Observation('less_than', 50))})
        law = pushforward(p, lambda c: (dict(c.values)['draws.0.2'] < 25,
                                       dict(c.values)['draws.0.2'] < 50), cap=3)
        self.assertEqual(law, {(True, True): Fraction(1, 4), (False, True): Fraction(1, 4),
                               (False, False): Fraction(1, 2)})

    def test_all_values_exhausted_with_exact_masses(self):
        cells = partition(100, (Observation('less_than', Fraction(19, 2)),))
        self.assertEqual(cells[0].mass, Fraction(1, 10))
        self.assertEqual(sorted(x for cell in cells for x in cell.members), list(range(100)))
        self.assertEqual(sum(c.mass for c in cells), 1)

    def test_modulo_joint_consumers_keep_their_correlation(self):
        cells = partition(60, (Observation('modulo', 2), Observation('modulo', 3)))
        self.assertEqual(len(cells), 6)
        self.assertTrue(all(c.mass == Fraction(1, 6) for c in cells))

    def test_identity_never_merges_distinct_damage_inputs(self):
        self.assertEqual(len(partition(16, (Observation('identity'),))), 16)

    def test_missing_reordered_or_duplicate_coordinate_refuses(self):
        axes = plan().axes
        for bad in (axes[:-1], (axes[1], axes[0], *axes[2:]), (*axes[:-1], axes[0])):
            with self.assertRaises(ValueError): Plan(tuple(bad))

    def test_inactive_coordinate_requires_explicit_domain_reason(self):
        with self.assertRaises(ValueError): Axis('draws.0.0', ())
        with self.assertRaises(ValueError): Axis('draws.0.0', (Observation('identity'),))
        for reason in (['mutable reason'],{'mutable':'reason'},1,True):
            with self.assertRaises(ValueError):Axis('draws.0.0',(),inactive_reason=reason)

    def test_cardinality_refuses_before_any_case_or_callback(self):
        p = plan({'draws.0.5': (Observation('identity'),), 'draws.1.5': (Observation('identity'),)})
        self.assertEqual(p.cardinality, 256)
        with self.assertRaises(CardinalityRefusal) as caught: p.bounded_cases(255)
        self.assertEqual(caught.exception.required, 256)
        called = []
        with self.assertRaises(CardinalityRefusal): pushforward(p, lambda c: called.append(c), cap=255)
        self.assertEqual(called, [])

    def test_execution_refusal_is_not_dropped_or_normalized(self):
        p = plan({'initial_tie': (Observation('identity'),)})
        def run(c):
            if dict(c.values)['initial_tie']: raise RuntimeError('unsupported future state')
            return 'one'
        with self.assertRaisesRegex(RuntimeError, 'unsupported'): pushforward(p, run, cap=2)

    def test_product_mass_and_output_collapsing(self):
        p = plan({'draws.0.4': (Observation('less_than', 1),), 'draws.1.4': (Observation('less_than', 1),)})
        law = pushforward(p, lambda c: sum(dict(c.values)[f'draws.{s}.4'] == 0 for s in range(2)), cap=4)
        self.assertEqual(law, {2: Fraction(1, 256), 1: Fraction(30, 256), 0: Fraction(225, 256)})

    def test_native_mass_is_reported_without_renormalization(self):
        result = compare_laws({'a': Fraction(1)}, {'a': 1.0000001}, mass_tolerance=1e-6)
        self.assertGreater(result['native_mass_residual'], 0)
        self.assertGreater(result['half_l1'], 0)
        self.assertFalse(result['exact_only'] | result['native_only'])
        with self.assertRaises(ValueError): compare_laws({'a': Fraction(1)}, {'a': .99}, mass_tolerance=1e-6)

    def test_support_differences_are_not_hidden_by_equal_total_mass(self):
        result = compare_laws({'a': Fraction(1)}, {'b': 1.0}, mass_tolerance=1e-6)
        self.assertEqual(result['exact_only'], {'a'})
        self.assertEqual(result['native_only'], {'b'})
        self.assertEqual(result['half_l1'], 1)

    def test_invalid_partition_and_mass_parameters_refuse(self):
        for args in [('less_than', .5), ('modulo', 0), ('identity', 1), ('random', 0)]:
            with self.assertRaises(ValueError): Observation(*args)
        with self.assertRaises(ValueError): plan().bounded_cases(True)
        for native in ({'a': float('nan')}, {'a': 0.0}, {'a': -1.0}):
            with self.assertRaises(ValueError): compare_laws({'a': Fraction(1)}, native, mass_tolerance=1e-6)


if __name__ == '__main__': unittest.main()
