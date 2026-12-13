"""The screens proof's coverage reader and B2's screen extension (gpu_engine/screens_proof.py, public_field.py).

The reader credits a rule only from the simulator's own lines and durations; these checks feed it literal protocol so a
reader that credits the wrong thing fails here. The B2 checks pin that the extension is off by default (no fact, no
leaf, the original binding) and folds starts, ends and upkeeps when on.
"""
import unittest

import jax.numpy as jnp
import numpy as np

from gpu_engine import public_field, screens_proof
from gpu_engine.screens_proof import Coverage

METADATA = dict(moves=[None] + [dict(id=i, category=c, base_power=p) for i, c, p in (
    ('earthquake', 'Physical', 100), ('surf', 'Special', 95), ('reflect', 'Status', 0), ('lightscreen', 'Status', 0),
    ('brickbreak', 'Physical', 75), ('seismictoss', 'Physical', 1), ('hiddenpower', 'Physical', 60))])


def snap(r0=0, l0=0, r1=0, l1=0, hp_type='fire'):
    mon = dict(transform=dict(hp_type=hp_type))
    return dict(sides=[dict(side_conditions=dict(reflect=r0, lightscreen=l0), mons=[mon], active=0),
                       dict(side_conditions=dict(reflect=r1, lightscreen=l1), mons=[mon], active=0)])


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.c = Coverage(METADATA);self.lane = Coverage.new_fold()

    def feed(self, lines, before, after):
        return self.c.step(lines, before, after, self.lane)

    def test_start_halved_hit_and_first_tick(self):
        added = self.feed(['|move|p1a: Blissey|Reflect|p1a: Blissey', '|-sidestart|p1: p1|Reflect',
                           '|move|p2a: Tauros|Earthquake|p1a: Blissey', '|-damage|p1a: Blissey|600/672', '|', '|upkeep'],
                          snap(), snap(r0=4))
        self.assertEqual(added['set_reflect_0'], 1)
        self.assertEqual(added['halved_physical'], 1)
        self.assertNotIn('countdown_reflect_5', added)

    def test_crit_cross_category_fail_and_countdown(self):
        self.lane['turns'][0] = [3, 0]
        added = self.feed(['|move|p1a: Blissey|Reflect|p1a: Blissey', '|-fail|p1a: Blissey',
                           '|move|p2a: Tauros|Surf|p1a: Blissey', '|-damage|p1a: Blissey|600/672',
                           '|move|p2a: Tauros|Earthquake|p1a: Blissey', '|-crit|p1a: Blissey', '|-damage|p1a: Blissey|500/672',
                           '|', '|upkeep'], snap(r0=3), snap(r0=2))
        self.assertEqual((added['fail_reflect'], added['cross_special'], added['crit_physical']), (1, 1, 1))
        self.assertEqual(added['countdown_reflect_3'], 1)
        self.assertNotIn('halved_physical', added)

    def test_fixed_damage_is_never_credited(self):
        self.lane['turns'][0] = [3, 0]
        added = self.feed(['|move|p2a: Tauros|Seismic Toss|p1a: Blissey', '|-damage|p1a: Blissey|600/672'],
                          snap(r0=3), snap(r0=3))
        self.assertEqual(sum(added.values()), 0)

    def test_expiry_tie_and_hit_after_expiry(self):
        self.lane['turns'] = [[1, 0], [1, 0]]
        added = self.feed(['|', '|-sideend|p1: p1|Reflect', '|-sideend|p2: p2|Reflect', '|upkeep'],
                          snap(r0=1, r1=1), snap())
        self.assertEqual((added['expire_reflect'], added['tie_reflect']), (2, 1))
        added = self.feed(['|move|p2a: Tauros|Earthquake|p1a: Blissey', '|-damage|p1a: Blissey|600/672'], snap(), snap())
        self.assertEqual(added['unhalved_physical_after_expiry'], 1)

    def test_brick_break_removal_before_damage_through_a_substitute(self):
        self.lane['turns'][0] = [3, 2]
        added = self.feed(['|move|p2a: Hitmonlee|Brick Break|p1a: Blissey', '|-sideend|p1: p1|Reflect',
                           '|-sideend|p1: p1|move: Light Screen', '|-activate|p1a: Blissey|move: Substitute|[damage]'],
                          snap(r0=3, l0=2), snap())
        self.assertEqual((added['bb_before_damage'], added['bb_through_substitute']), (1, 1))
        self.assertNotIn('expire_reflect', added)

    def test_brick_break_damage_before_removal_is_not_credited(self):
        self.lane['turns'][0] = [3, 0]
        added = self.feed(['|move|p2a: Hitmonlee|Brick Break|p1a: Blissey', '|-damage|p1a: Blissey|600/672',
                           '|-sideend|p1: p1|Reflect'], snap(r0=3), snap())
        self.assertNotIn('bb_before_damage', added)

    def test_brick_break_kept_out_by_immunity_and_protect(self):
        self.lane['turns'][0] = [3, 2]
        added = self.feed(['|move|p2a: Hitmonlee|Brick Break|p1a: Gengar', '|-immune|p1a: Gengar'], snap(r0=3, l0=2),
                          snap(r0=2, l0=1))
        self.assertEqual(added['bb_immune_kept'], 1)
        added = self.feed(['|move|p2a: Hitmonlee|Brick Break|p1a: Blissey', '|-activate|p1a: Blissey|move: Protect'],
                          snap(r0=2, l0=1), snap(r0=1))
        self.assertEqual(added['bb_protect_kept'], 1)

    def test_hidden_power_category_comes_from_the_simulators_type(self):
        self.lane['turns'][0] = [0, 4]
        added = self.feed(['|move|p2a: Tauros|Hidden Power|p1a: Blissey', '|-damage|p1a: Blissey|600/672'],
                          snap(l0=4), snap(l0=4, hp_type='fire'))
        self.assertEqual((added['halved_special'], added['halved_hiddenpower']), (1, 1))

    def test_every_scenario_rule_is_a_counter_the_reader_can_emit(self):
        known = {'halved_physical', 'halved_special', 'crit_physical', 'crit_special', 'cross_physical', 'cross_special',
                 'cross_hiddenpower', 'halved_hiddenpower', 'pursuit_halved', 'bb_before_damage', 'bb_through_substitute',
                 'bb_immune_kept', 'bb_protect_kept', 'tie_reflect', 'tie_lightscreen', 'expire_reflect',
                 'expire_lightscreen', 'fail_reflect', 'fail_lightscreen', 'unhalved_physical_after_expiry',
                 'unhalved_special_after_expiry', 'unhalved_physical_after_removal', 'unhalved_special_after_removal'}
        known |= {f'set_{n}_{s}' for n in ('reflect', 'lightscreen') for s in (0, 1)}
        known |= {f'countdown_{n}_{k}' for n in ('reflect', 'lightscreen') for k in (4, 3, 2)}
        for sc in screens_proof.SCENARIOS:
            self.assertLessEqual(set(sc['rules']), known, sc['name'])
            self.assertTrue(all(len(t) == 6 for t in sc['teams']), sc['name'])

    def test_every_mutation_names_a_scenario(self):
        names = {sc['name'] for sc in screens_proof.SCENARIOS}
        for name, (path, old, new, scenario) in screens_proof.MUTATIONS.items():
            self.assertIn(scenario, names, name)
            self.assertNotEqual(old, new, name)


class FieldExtensionTests(unittest.TestCase):
    VOCAB = None

    def catalog(self, screens):
        from pokezero.category_vocab import CategoryVocabulary
        labels = ['field'] + ['weather:' + n for n in ('raindance', 'sunnyday', 'sandstorm', 'hail')]
        labels += ['request_kind:' + n for n in ('none', 'wait', 'team_preview', 'force_switch', 'move', 'unknown')]
        return public_field.compile_field(CategoryVocabulary(tuple(sorted(labels))), screens=screens)

    def test_off_by_default_emits_no_fact_and_keeps_the_binding(self):
        off, on = self.catalog(False), self.catalog(True)
        self.assertIs(type(off.device), public_field.FieldTables)
        self.assertFalse(off.screens)
        self.assertTrue(on.screens)
        self.assertFalse(np.array_equal(np.asarray(off.device.binding), np.asarray(on.device.binding)))
        for line in ('|-sidestart|p1: p1|Reflect', '|-sideend|p2: p2|move: Light Screen', '|upkeep'):
            self.assertEqual(public_field.project_line(line, catalog=off).facts, ())
        self.assertIs(type(public_field.initialize(2, off.device)), public_field.FieldState)
        self.assertEqual(public_field.project_line('|-sidestart|p2: p2|Spikes', catalog=off).facts,
                         ((public_field.SPIKES, 1, 1, False, False),))

    def test_on_folds_start_upkeep_and_end(self):
        cat = self.catalog(True);t = cat.device;state = public_field.initialize(1, t)
        def apply(line):
            nonlocal state
            for op, side, value, upkeep, ability in public_field.project_line(line, catalog=cat).facts:
                state, ok = public_field.apply(state, t, operation=op, side=side, value=value, upkeep=upkeep,
                                               from_ability=ability, producer_binding=t.binding)
                self.assertTrue(bool(ok[0]), line)
        apply('|-sidestart|p1: p1|Reflect');apply('|-sidestart|p2: p2|move: Light Screen');apply('|upkeep')
        self.assertEqual(np.asarray(state.screen_turns)[0].tolist(), [[4, 0], [0, 4]])
        apply('|-sideend|p1: p1|Reflect');apply('|upkeep')
        self.assertEqual(np.asarray(state.screen_turns)[0].tolist(), [[0, 0], [0, 3]])

    def test_a_fold_without_the_leaf_refuses_screen_operations(self):
        off = self.catalog(False);state = public_field.initialize(1, off.device)
        _, ok = public_field.apply(state, off.device, operation=public_field.REFLECT, side=0, value=1,
                                   producer_binding=off.device.binding)
        self.assertFalse(bool(ok[0]))

    def test_a_second_start_is_refused(self):
        cat = self.catalog(True);t = cat.device;state = public_field.initialize(1, t)
        state, ok = public_field.apply(state, t, operation=public_field.REFLECT, side=0, value=1, producer_binding=t.binding)
        self.assertTrue(bool(ok[0]))
        _, ok = public_field.apply(state, t, operation=public_field.REFLECT, side=0, value=1, producer_binding=t.binding)
        self.assertFalse(bool(ok[0]))


class ObservationExtensionTests(unittest.TestCase):
    def test_columns_agree_with_the_v6_catalogue_side_timer_block(self):
        from gpu_engine import observation_ext_screens as ext
        from pokezero import v6_contract
        block = next(b for b in v6_contract.V0_CATALOGUE if b.v6_name == ext.CATALOGUE_BLOCK)
        self.assertEqual(block.v6_columns, ext.COLUMNS)
        self.assertEqual(block.v6_divisors, ext.DIVISORS)
        self.assertEqual(block.v6_tokens, (ext.FIELD_TOKEN,))
        self.assertEqual(block.v6_shape, (ext.TOKENS, len(ext.COLUMNS)))

    def test_observer_relative_block_and_refusal_without_a_source(self):
        from types import SimpleNamespace
        from gpu_engine import observation_ext_screens as ext
        turns = jnp.asarray([[[4, 0], [0, 2]], [[4, 0], [0, 2]]], jnp.int32)
        block = ext.from_b2(SimpleNamespace(screen_turns=turns), jnp.asarray([0, 1]))
        self.assertEqual(block.schema, ext.SCHEMA)
        values = np.asarray(block.values)
        self.assertEqual(values.shape, (2, 29, 8))
        self.assertFalse(values[:, 1:].any())
        expected = np.asarray([[4, 0, 0, 0, 0, 2, 0, 0], [0, 2, 0, 0, 4, 0, 0, 0]], np.float32) / np.float32(5)
        self.assertTrue(np.array_equal(values[:, 0], expected))
        self.assertFalse(values[:, 0, [i for i, f in enumerate(ext.FILLED) if not f]].any())
        self.assertTrue(np.array_equal(np.asarray(ext.from_device(SimpleNamespace(side_screens=turns), jnp.asarray([0, 1])).values),
                                       values))
        with self.assertRaisesRegex(ValueError, 'without the screen extension'):
            ext.from_b2(SimpleNamespace(screen_turns=None), jnp.asarray([0]))
        with self.assertRaisesRegex(ValueError, 'no side-screen timers'):
            ext.from_device(SimpleNamespace(side_screens=None), jnp.asarray([0]))
        self.assertFalse(ext.ENABLED_BY_DEFAULT)

    def test_nothing_that_builds_checks_or_trains_on_v5_reads_the_block(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        readers = sorted(str(p.relative_to(root)) for d in ('src', 'gpu_engine', 'scripts') for p in (root / d).rglob('*.py')
                         if p.name != 'observation_ext_screens.py' and 'observation_ext_screens' in p.read_text(errors='ignore'))
        self.assertEqual(readers, ['gpu_engine/screens_proof.py'])
        from pokezero import v5_contract
        from gpu_engine import observation_ext_screens as ext
        block = ext._block(jnp.zeros((1, 2, 2), jnp.int32), jnp.asarray([0]))
        self.assertNotIsInstance(block, v5_contract.V5Observation)
        self.assertEqual((v5_contract.V5_TOKENS, v5_contract.NUMERIC_FEATURES, v5_contract.CATEGORICAL_FEATURES), (29, 132, 41))
        self.assertEqual(len(public_field.NUMERIC_COLUMNS), 10)


if __name__ == '__main__':
    unittest.main()
