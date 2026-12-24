"""Gen 3 batch W19 (wave 6): planners, refusals, mirrors and the PF amendment.

Condition 6: both planners (gpu_engine/chance_consumers.py and gpu_engine/phase_d_chance.py) declare item_pick.{s} live
iff a flavour-berry confusion Start may run on seat s (over-declared, never under), and use the saved copy or refuse
(ordinary_law ORDINARY_NATIVE_ITEM_PICK_CONSUMER; conditional_law SAVED_ITEM_PICK_NATIVE_UNSUPPORTED; conditioned_future
_complete_key's required keyword saved_item_pick).
Condition 7: the mirrors (fidelity.py, v2e_regress.py) restate the binding coordinate; v2e_diff registers item_pick as a
deferred CUDA stream (no parity claimed); the simulator adapter (chance_hooks.cjs) validates and consumes it.
Condition 8: proof_families.json order subjects residual_event / residual_lines for I-confuseberry, I-oranberry and
I-sitrusberry, with the item, HP and confusion-absence controls.

A call through the planners' or ordinary_law's pinned entry points refuses with a drift code until the whole-file pins
are refreshed (scripts/refresh_source_pins.py). The tests below therefore exercise the W19 predicates directly. Nothing in
this file has been run by its author.
"""
import importlib.util
import inspect
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
NAT_HARDY, NAT_MODEST, NAT_ADAMANT = 9, 16, 1       # tests/test_gpu_engine_gen3_w19.py NATURES
FIGY, WIKI, ORAN = 4, 5, 2                          # tests/test_gpu_engine_gen3_w19.py T_ITEMS
# i2_flavour per item id (T_ITEMS order) and nature_minus per nature id (NATURES order), as berries.i2_columns builds them.
FLAVOUR = [0, 0, 0, 0, 1, 3, 5, 4, 2]
NATURE_MINUS = [0, 3, 0, 1, 5, 1, 3, 0, 2, 0, 2, 3, 3, 4, 2, 2, 1, 4, 4, 5, 0, 4, 5, 5, 0, 1]


def record(items, natures=None):
    """A host root record: items[s][p], natures[s][p] (default hardy), and W24's persistent last_item."""
    return {'item': items, 'nature': natures or [[NAT_HARDY] * 6, [NAT_HARDY] * 6], 'last_item': [0, 0]}


def table(trick_moves=()):
    return {'items': {'i2_flavour': FLAVOUR, 'nature_minus': NATURE_MINUS,
                      'trick': [m in trick_moves for m in range(8)]}}


@unittest.skipUnless(HAS_JAX, 'the planner modules import JAX-adjacent engine modules')
class PlannerSeatTests(unittest.TestCase):
    MODULES = ('chance_consumers', 'phase_d_chance')

    def seats(self, module, t, data, selected=((1,), (1,)), participants=((0,), (0,))):
        return module._item_pick_seats(t, data, selected, participants)

    def test_the_literal_columns_are_the_built_ones(self):
        """The two literals above against berries.i2_columns on the W19 vocabulary."""
        from gpu_engine import berries
        from tests.test_gpu_engine_gen3_w19 import transition_metadata
        columns = berries.i2_columns(transition_metadata()['vocabulary'])
        self.assertEqual([int(v) for v in columns.i2_flavour], FLAVOUR)
        self.assertEqual([int(v) for v in columns.nature_minus], NATURE_MINUS)

    def test_both_planners_agree_and_declare_iff(self):
        import importlib
        for name in self.MODULES:
            with self.subTest(module=name):
                mod = importlib.import_module('gpu_engine.' + name)
                none = [[0] * 6, [0] * 6]
                figy0 = [[FIGY, 0, 0, 0, 0, 0], [0] * 6]
                self.assertEqual(self.seats(mod, table(), record(none)), (False, False))
                # A neutral holder: no Start possible.
                self.assertEqual(self.seats(mod, table(), record(figy0)), (False, False))
                # A disliking holder: live on its seat only.
                modest0 = [[NAT_MODEST] * 6, [NAT_HARDY] * 6]
                self.assertEqual(self.seats(mod, table(), record(figy0, modest0)), (True, False))
                # Wiki dislikes adamant (-spa), not modest (-atk).
                wiki0 = [[WIKI, 0, 0, 0, 0, 0], [0] * 6]
                self.assertEqual(self.seats(mod, table(), record(wiki0, modest0)), (False, False))
                adamant0 = [[NAT_ADAMANT] * 6, [NAT_HARDY] * 6]
                self.assertEqual(self.seats(mod, table(), record(wiki0, adamant0)), (True, False))
                # Oran never reads the stream.
                oran0 = [[ORAN, 0, 0, 0, 0, 0], [0] * 6]
                self.assertEqual(self.seats(mod, table(), record(oran0, modest0)), (False, False))
                # An unrecorded nature is possibly disliked (over-declared, never under).
                self.assertEqual(self.seats(mod, table(), record(figy0, [[0] * 6, [0] * 6])), (True, False))
                # Trick in a closed selected set: the opposing seat may receive the berry.
                modest1 = [[NAT_HARDY] * 6, [NAT_MODEST] * 6]
                self.assertEqual(self.seats(mod, table(), record(figy0, modest1)), (False, False))
                self.assertEqual(self.seats(mod, table(trick_moves=(5,)), record(figy0, modest1),
                                            selected=((5,), (1,))), (False, True))
                # No I2 columns in the table: nothing declared.
                self.assertEqual(self.seats(mod, {'items': {}}, record(figy0, modest0)), (False, False))

    def test_coordinates_and_consumers(self):
        import importlib
        from gpu_engine import finite_law
        self.assertEqual([c for c in finite_law.COORDINATES if c[0].startswith('item_pick.')],
                         [('item_pick.0', 60), ('item_pick.1', 60)])
        # W19 occupies indices 99 and 100 even after later waves append coordinates.
        self.assertEqual([name for name, _ in finite_law.COORDINATES[98:101]],
                         ['lock_fatigue.1', 'item_pick.0', 'item_pick.1'])
        self.assertEqual(finite_law.ITEM_PICK_COORDINATES, ('item_pick.0', 'item_pick.1'))
        self.assertEqual(finite_law.ITEM_PICK_CONFUSION_MODULUS, 4)
        self.assertEqual(60 % finite_law.ITEM_PICK_CONFUSION_MODULUS, 0)
        values = {name: 0 for name, _ in finite_law.COORDINATES};values['item_pick.1'] = 7
        self.assertEqual(finite_law.chance_fields(values)['item_pick'], [0, 7])
        for name in self.MODULES:
            mod = importlib.import_module('gpu_engine.' + name)
            for s in range(2):
                self.assertIn(f'item_pick.{s}', mod.CONSUMERS)
            self.assertEqual(mod.ITEM_PICK_CONFUSION_OBSERVATION, finite_law.Observation('modulo', 4))


@unittest.skipUnless(HAS_JAX, 'requires the engine modules')
class RefusalTests(unittest.TestCase):
    def test_ordinary_law_jax_only_and_named_refusal(self):
        from gpu_engine import ordinary_law as o
        self.assertIn('item_pick', o.JAX_ONLY_CHANCE)
        self.assertEqual(o.ITEM_PICK_REFUSAL, 'ORDINARY_NATIVE_ITEM_PICK_CONSUMER')
        Axis = type('Axis', (), {})

        def axis(coordinate, observations):
            a = Axis();a.coordinate = coordinate;a.observations = observations;return a
        law = type('Law', (), {})()
        law.axes = (axis('item_pick.0', ('m',)), axis('item_pick.1', ()), axis('draws.0.0', ('x',)))
        self.assertEqual(o._item_pick_consumers(law), ('item_pick.0',))
        source = (ROOT / 'gpu_engine' / 'ordinary_law.py').read_text(encoding='utf-8')
        self.assertGreaterEqual(source.count('ITEM_PICK_REFUSAL'), 4)    # definition + request + plan + compare
        self.assertIn('SAVED_ITEM_PICK', source)

    def test_conditional_law_saved_copy_refusal(self):
        from gpu_engine import conditional_law as c
        self.assertEqual(c.SAVED_ITEM_PICK_NATIVE, 'SAVED_ITEM_PICK_NATIVE_UNSUPPORTED')
        items = type('Items', (), {'i2_flavour': FLAVOUR})()
        t = type('T', (), {'items': items})()
        self.assertTrue(c._saved_item_pick_reachable(t, {'item': [[0, 0, 0, 0, 0, FIGY], [0] * 6], 'last_item': [0, 0]}))
        self.assertFalse(c._saved_item_pick_reachable(t, {'item': [[ORAN] * 6, [0] * 6], 'last_item': [0, 0]}))
        self.assertFalse(c._saved_item_pick_reachable(type('T', (), {'items': None})(), {'item': [[FIGY] * 6] * 2}))
        source = (ROOT / 'gpu_engine' / 'conditional_law.py').read_text(encoding='utf-8')
        self.assertIn('SAVED_ITEM_PICK_NATIVE', source[source.index('def plan_for_suspension'):])

    def test_complete_key_requires_the_saved_copy(self):
        from gpu_engine import conditioned_future as cf
        parameter = inspect.signature(cf._complete_key).parameters['saved_item_pick']
        self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(parameter.default, inspect.Parameter.empty)
        self.assertEqual(cf._saved_item_pick({'pending_residual': False}), (0, 0))
        self.assertEqual(cf._saved_item_pick({'pending_residual': True, 'item_pick_draws': [3, 59]}), (3, 59))
        with self.assertRaisesRegex(ValueError, 'MISSING_SAVED_ITEM_PICK_BLOCK'):
            cf._saved_item_pick({'pending_residual': True})
        for bad in ([3], [3, 60], [-1, 0], [[1, 2]], [True, 2]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'INVALID_SAVED_ITEM_PICK_BLOCK'):
                cf._saved_item_pick({'pending_residual': True, 'item_pick_draws': bad})
        # A float or non-number leaf fails the shape check, and _saved_item_pick re-raises that by the block's own name (as
        # _saved_lock_fatigue does; the older random_power copy lets the shape check's generic message through).
        for bad in ([1.0, 2], [3, None], 'bank', None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '^INVALID_SAVED_ITEM_PICK_BLOCK$'):
                cf._saved_item_pick({'pending_residual': True, 'item_pick_draws': bad})


class MirrorTests(unittest.TestCase):
    """Condition 7: every mirror restates salt 4123105, bound 60 (source text; no JAX)."""

    def read(self, name):
        return (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8')

    def test_fidelity(self):
        s = self.read('fidelity.py')
        self.assertIn('ITEM_PICK_SALT,ITEM_PICK_BOUND=4123105,60', s)
        self.assertIn("if hasattr(state,'item_pick_draws'):item_pick=state.item_pick_draws", s)
        self.assertIn('item_pick=np.asarray(item_pick)[0].tolist()', s)

    def test_v2e_regress(self):
        s = self.read('v2e_regress.py')
        self.assertIn("ITEM_PICK_DRAWS = 'state.item_pick_draws'", s)
        self.assertIn('ITEM_PICK_SALT, ITEM_PICK_BOUND = 4123105, 60', s)
        self.assertIn("'item_pick_integrity_failures'", s)
        self.assertIn('item_pick_ok=out.step.state.item_pick_draws==reference', s)

    def test_cuda_gap_registered_without_parity(self):
        s = self.read('v2e_diff.py')
        deferred = re.search(r"CUDA_CHANCE_DEFERRED = \(([^)]*)\)", s, re.S).group(1)
        self.assertIn("'item_pick'", deferred)
        compared = re.search(r"CUDA_CHANCE_COMPARED = \(([^)]*)\)", s).group(1)
        self.assertNotIn('item_pick', compared)

    def test_simulator_adapter(self):
        s = self.read('chance_hooks.cjs')
        self.assertIn('const ITEM_PICK_BOUND=60,ITEM_PICK_CONFUSION_SPAN=4;', s)
        self.assertIn("(c.item_pick===undefined||row(c.item_pick,[ITEM_PICK_BOUND,ITEM_PICK_BOUND]))", s)
        # One key PER SIDE: `take` refuses a repeated key (REPEATED_ROLE), and both holders may start confusion in one
        # residual, so a single shared key would leave the second side's duration unresolved.
        self.assertIn("take(c,'item_pick_confusion',side,c.item_pick[side],'item_pick:'+side)%ITEM_PICK_CONFUSION_SPAN", s)
        self.assertIn("unknown('ITEM_PICK_STREAM_ABSENT'", s)
        # The berry branch precedes the generic confusion duration (the actor's draws[s][7] for Swagger etc.).
        self.assertLess(s.index("take(c,'item_pick_confusion'"), s.index("return 2+duration(c,'confusion_duration',s)"))

    def test_tape_consumers(self):
        self.assertIn("'item_pick'", self.read('move_proof.py'))
        e = self.read('effect_probe.py')
        self.assertIn('ITEM_PICK_BOUND=60', e.replace(' ', ''))
        self.assertIn("('item_pick_draws','item_pick')", self.read('phase_d_tail.py').replace(' ', ''))
        self.assertIn('item_pick_draws', self.read('pending_chance.py'))


class ProofFamilyAmendmentTests(unittest.TestCase):
    """Condition 8 (no JAX)."""

    def test_residual_subjects_and_controls(self):
        doc = json.loads((ROOT / 'gpu_engine' / 'proof_families.json').read_text(encoding='utf-8'))
        models = None
        stack = [doc]
        while stack and models is None:
            node = stack.pop()
            if isinstance(node, dict):
                if 'I-oranberry' in node and isinstance(node['I-oranberry'], dict) and 'subject' in node['I-oranberry']:
                    models = node
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
        self.assertIsNotNone(models, 'order models not found')
        for family in ('I-confuseberry', 'I-oranberry', 'I-sitrusberry'):
            with self.subTest(family=family):
                row = models[family]
                self.assertEqual((row['subject'], row['witness']), ('residual_event', 'residual_lines'))
                for control in ('item', 'HP', 'confusion absence'):
                    self.assertIn(control, row['note'])


if __name__ == '__main__':
    unittest.main()
