"""§6: the effect stream in the finite chance law (pure Python; no JAX import, no transition).

The plan-level consumer tests (Bonemerang, Yawn, the Wrap and Perish pairs) live with the other consumer guards in
test_gpu_engine_chance_consumers; this module holds the coordinate inventory, the case-to-ChanceInputs mapping every
enumerated caller shares, the suspended-root law and the enumerated callers' source bindings.
"""
import ast
from fractions import Fraction
from pathlib import Path
import re
import unittest

from gpu_engine import conditional_law
from gpu_engine.finite_law import (COORDINATES, DRAW_BOUNDS, EFFECT_BOUNDS, EFFECT_COORDINATES, MULTIHIT_BOUNDS,
    MULTIHIT_WIDTH, Axis, Observation, Plan, chance_fields)

ENGINE = Path(conditional_law.__file__).parent


def _assigned(path, name):
    tree = ast.parse(path.read_text())
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets))


def _case(**changes):
    values = {name: 0 for name, _ in COORDINATES}
    values.update(changes)
    return values


class EffectCoordinateTests(unittest.TestCase):
    def test_ten_effect_axes_preserve_old_coordinate_positions(self):
        self.assertEqual(EFFECT_BOUNDS, (16, 16, 4, 2, 2))
        self.assertEqual(EFFECT_BOUNDS, _assigned(ENGINE/'transition.py', 'EFFECT_BOUNDS'))   # transition's own constant
        # 33 original + ten effect + two shed_skin + (Gen 3 batch W03b, X10) two random_power axes = 47, then the wave-1
        # integration (W13 binding) appends the eight residual_ties columns (finite_law.RESIDUAL_TIES_COLUMNS): 47 + 8 = 55,
        # then the wave-2 refit (W05) appends two seats x twenty multihit columns (finite_law.MULTIHIT_WIDTH): 55 + 40 = 95,
        # then wave 3 (W08) appends the two landing-side delayed_accuracy axes (95 + 2 = 97),
        # wave 5 (W06) appends the two lock_fatigue axes (97 + 2 = 99),
        # wave 6 (W19) appends the two item_pick axes (99 + 2 = 101),
        # Gen 3 batch W21 appends quick_claw and two seats x fifteen held_extra columns (101 + 31 = 132),
        # wave 9 (W18) appends two sides x six crit_third hits (finite_law.CRIT_THIRD_HITS): 132 + 12 = 144,
        # wave 11 (W26) appends one conversion_type coordinate per side: 144 + 2 = 146,
        # and wave 12 (W27) appends one bounce_accuracy coordinate per Magic Coat holder: 146 + 2 = 148.
        self.assertEqual(len(COORDINATES), 148)
        self.assertEqual(len(dict(COORDINATES)), 148)
        # The 33 original coordinates keep their positions; the stream follows initial_tie.
        self.assertEqual(COORDINATES[32], ('initial_tie', 2))
        self.assertEqual(COORDINATES[:24], tuple((f'draws.{s}.{c}', b) for s in range(2) for c, b in enumerate(DRAW_BOUNDS)))
        self.assertEqual(COORDINATES[33:41], tuple((f'effect.{s}.{c}', b) for s in range(2) for c, b in enumerate(EFFECT_BOUNDS[:4])))
        self.assertEqual(COORDINATES[41:43], (('effect.0.4',2),('effect.1.4',2)))
        self.assertEqual(COORDINATES[43:45], (('shed_skin.0', 100), ('shed_skin.1', 100)))
        self.assertEqual(COORDINATES[45:47], (('random_power.0', 30300), ('random_power.1', 30300)))
        # The W13 binding: one coordinate per frozen residual_ties column, bound 2.
        self.assertEqual(COORDINATES[47:55], tuple((f'residual_ties.{c}', 2) for c in range(8)))
        # W05's block (wave-2 refit): seat-major, column-minor, each column's frozen MULTIHIT_BOUNDS bound; then the exact
        # later suffixes (W08..W27).
        self.assertEqual(MULTIHIT_WIDTH, 20)
        self.assertEqual(COORDINATES[55:95], tuple((f'multihit.{s}.{c}', b) for s in range(2) for c, b in enumerate(MULTIHIT_BOUNDS)))
        # The exact wave-3 (W08), wave-5 (W06), wave-6 (W19), wave-8 (W21), wave-9 (W18), wave-11 (W26) and wave-12 (W27) suffixes.
        self.assertEqual(COORDINATES[95:97], (('delayed_accuracy.0', 100), ('delayed_accuracy.1', 100)))
        self.assertEqual(COORDINATES[97:99], (('lock_fatigue.0', 4), ('lock_fatigue.1', 4)))
        self.assertEqual(COORDINATES[99:101], (('item_pick.0', 60), ('item_pick.1', 60)))
        self.assertEqual(COORDINATES[101:132], (('quick_claw', 5),) + tuple(
            (f'held_extra.{s}.{c}', b) for s in range(2) for c, b in enumerate((100,) * 6 + (10,) * 9)))
        self.assertEqual(COORDINATES[132:144], tuple((f'crit_third.{s}.{h}', 3) for s in range(2) for h in range(1, 7)))
        self.assertEqual(COORDINATES[144:146], (('conversion_type.0', 12252240), ('conversion_type.1', 12252240)))   # W26
        self.assertEqual(COORDINATES[146:], (('bounce_accuracy.0', 100), ('bounce_accuracy.1', 100)))   # W27
        self.assertEqual(EFFECT_COORDINATES, tuple(name for name, _ in COORDINATES[33:43]))

    def test_an_inactive_effect_axis_is_one_point_and_an_active_one_partitions_its_bound(self):
        axes = tuple(Axis(name, (Observation('identity'),), ('authored',)) if name == 'effect.1.2'
                     else Axis(name, (), inactive_reason='authored: no consumer') for name, _ in COORDINATES)
        plan = Plan(axes)
        self.assertEqual(plan.cardinality, 4)
        cases = list(plan.bounded_cases(4))
        self.assertEqual([dict(c.values)['effect.1.2'] for c in cases], [0, 1, 2, 3])
        self.assertEqual({c.mass for c in cases}, {Fraction(1, 4)})
        self.assertTrue(all(dict(c.values)['effect.0.0'] == 0 for c in cases))


class ChanceFieldsTests(unittest.TestCase):
    def test_every_field_comes_from_the_case_effect_included(self):
        fields = chance_fields(_case(**{'effect.0.1': 7, 'effect.1.3': 1, 'draws.1.5': 15, 'initial_tie': 1, 'multihit.1.19': 3,
                                        'lock_fatigue.1': 2,
                                        'quick_claw': 4, 'held_extra.0.5': 99, 'held_extra.1.13': 9,
                                        'crit_third.1.2': 2, 'conversion_type.1': 12252239}))
        # The nineteen ChanceInputs fields: through W26's conversion_type plus W27's bounce_accuracy, all always passed.
        self.assertEqual(set(fields), {'draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie', 'effect', 'shed_skin',
                                       'random_power', 'residual_ties', 'multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick',
                                       'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy',
                                       'caller_pick', 'metronome'})
        self.assertEqual(fields['delayed_accuracy'], [0, 0])          # W08, the twelfth: both landing sides, never None
        self.assertEqual(fields['lock_fatigue'], [0, 2])              # W06, the thirteenth: both holder sides, never None
        self.assertEqual(fields['item_pick'], [0, 0])                 # W19, the fourteenth: both residual sides, never None
        self.assertEqual(fields['quick_claw'], 4)                     # W21, the fifteenth
        self.assertEqual(fields['held_extra'], [[0] * 5 + [99] + [0] * 9, [0] * 13 + [9, 0]])
        self.assertEqual(fields['crit_third'], [[0] * 6, [0, 2, 0, 0, 0, 0]])     # W18, the seventeenth (hit 2 is column 1)
        self.assertEqual(fields['conversion_type'], [0, 12252239])    # W26, the eighteenth
        self.assertEqual(fields['bounce_accuracy'], [0, 0])           # W27, the nineteenth
        # Batch W25's two are not coordinates (the planners refuse their readers by name): constant zeros, never left None.
        self.assertEqual((fields['caller_pick'], fields['metronome']), ([0, 0], [0, 0]))
        self.assertEqual(fields['random_power'], [0, 0])
        self.assertEqual(fields['residual_ties'], [0] * 8)
        self.assertEqual(fields['multihit'], [[0] * MULTIHIT_WIDTH, [0] * (MULTIHIT_WIDTH - 1) + [3]])
        self.assertEqual(fields['effect'], [[0, 7, 0, 0, 0], [0, 0, 0, 1, 0]])
        self.assertEqual(fields['draws'][1][5], 15)
        self.assertEqual(fields['initial_tie'], 1)

    def test_a_case_missing_a_declared_effect_key_refuses(self):
        for name in EFFECT_COORDINATES:
            values = _case()
            del values[name]
            with self.subTest(missing=name), self.assertRaisesRegex(ValueError, 'CASE_COORDINATE_MISSING: ' + re.escape(name)):
                chance_fields(values)
        legacy = {name: 0 for name, _ in COORDINATES[:33]}   # a pre-§6 six-field case
        with self.assertRaisesRegex(ValueError, 'CASE_COORDINATE_MISSING'):
            chance_fields(legacy)

    def test_enumerated_callers_build_chance_inputs_through_chance_fields(self):
        # The three plan-case executors; none may build a six-field ChanceInputs (effect=None samples the stream).
        for module, owner in (('fidelity_panel.py', '__call__'), ('phase_d_search.py', 'process_many'),
                              ('ordinary_law.py', 'compare_plan')):
            tree = ast.parse((ENGINE/module).read_text())
            function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == owner)
            calls = [n for n in ast.walk(function) if isinstance(n, ast.Call)]
            names = {getattr(c.func, 'id', getattr(c.func, 'attr', None)) for c in calls}
            with self.subTest(module=module):
                self.assertIn('chance_fields', names)
                for call in calls:
                    if getattr(call.func, 'id', getattr(call.func, 'attr', None)) == 'ChanceInputs':
                        # Every field by name, one comprehension over all of ChanceInputs._fields with no filter, so
                        # effect is always among them (no positional six-field form, no effect=None, no `if`).
                        self.assertEqual(call.args, [])
                        self.assertEqual([k.arg for k in call.keywords], [None])
                        fields = call.keywords[0].value
                        self.assertIsInstance(fields, ast.DictComp)
                        self.assertEqual(len(fields.generators), 1)
                        self.assertEqual(fields.generators[0].ifs, [])
                        self.assertTrue(ast.unparse(fields.generators[0].iter).endswith('ChanceInputs._fields'))


class SuspendedLawTests(unittest.TestCase):
    def test_a_suspended_root_reads_the_saved_effect_block(self):
        law = conditional_law._law()
        self.assertEqual(law.cardinality, 4)                       # the two fresh entry ties only
        for axis in law.axes:
            if axis.coordinate in EFFECT_COORDINATES:
                with self.subTest(axis=axis.coordinate):
                    self.assertEqual(axis.observations, ())
                    self.assertIn('saved effect block', axis.inactive_reason)
        # The engine line the inactivity cites: a resumed step replaces the supplied stream by the saved block.
        source = (ENGINE/'transition.py').read_text()
        self.assertIn('effect_draws=jnp.where(resuming[:,None,None],state.effect_draws,effect_draws)', source)
        self.assertIn('effect_draws=jnp.where(defer_residual[:,None,None],effect_draws,0)', source)



class TransformLawTests(unittest.TestCase):
    def test_transform_adds_no_coordinate_and_is_pinned_with_the_kernel(self):
        """Transform makes no PRNG call (data/moves.ts transform: accuracy true, no protect flag; transformInto draws
        nothing), so it adds no law coordinate: gpu_engine/transform.py reads no draw, effect-stream or PRNG leaf. A copied
        ability or stage switches on existing axes only (the closure in chance_consumers/phase_d_chance, tested there), and
        the conditional law pins transform.py with the other kernel modules, so an edit there drifts the source frame."""
        tree = ast.parse((ENGINE/'transform.py').read_text())
        names = ({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
                 | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})
        for chance in ('draws', 'effect_draws', 'random', 'rng', 'prng', 'key', 'chance'):
            with self.subTest(name=chance):
                self.assertNotIn(chance, names)
        self.assertIn('transform', conditional_law.KERNEL_MODULES)
        # 47 (both infatuation axes and W03b's random_power pair included) + 8 residual_ties columns (W13 binding) = 55,
        # + 40 multihit (W05) = 95, + 2 delayed_accuracy (W08) = 97, + 2 lock_fatigue (W06) = 99, + 2 item_pick (W19) = 101,
        # + quick_claw and 30 held_extra (W21) = 132, + 12 crit_third (W18) = 144, + 2 conversion_type (W26) = 146,
        # + 2 bounce_accuracy (W27) = 148; no Transform axis.
        self.assertEqual(len(COORDINATES), 148)
        self.assertFalse(any(name.startswith('transform') for name, _ in COORDINATES))


if __name__ == '__main__':
    unittest.main()
