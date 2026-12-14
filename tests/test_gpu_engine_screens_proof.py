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
    ('brickbreak', 'Physical', 75), ('seismictoss', 'Physical', 1), ('hiddenpower', 'Physical', 60),
    ('bonemerang', 'Physical', 50), ('pursuit', 'Special', 40), ('return', 'Physical', 0))])
WEAKEN_R, WEAKEN_L = '|debug|Reflect weaken', '|debug|Light Screen weaken'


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
                           '|move|p2a: Tauros|Earthquake|p1a: Blissey', WEAKEN_R, '|-damage|p1a: Blissey|600/672', '|', '|upkeep'],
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
        added = self.feed(['|move|p2a: Tauros|Hidden Power|p1a: Blissey', WEAKEN_L, '|-damage|p1a: Blissey|600/672'],
                          snap(l0=4), snap(l0=4, hp_type='fire'))
        self.assertEqual((added['halved_special'], added['halved_hiddenpower']), (1, 1))

    def test_every_scenario_rule_is_a_counter_the_reader_can_emit(self):
        known = {'halved_physical', 'halved_special', 'crit_physical', 'crit_special', 'cross_physical', 'cross_special',
                 'cross_hiddenpower', 'halved_hiddenpower', 'pursuit_halved', 'bb_before_damage', 'bb_through_substitute',
                 'bb_immune_kept', 'bb_protect_kept', 'tie_reflect', 'tie_lightscreen', 'expire_reflect',
                 'expire_lightscreen', 'fail_reflect', 'fail_lightscreen', 'unhalved_physical_after_expiry',
                 'unhalved_special_after_expiry', 'unhalved_physical_after_removal', 'unhalved_special_after_removal',
                 'bb_miss_kept', 'bb_target_only'}
        known |= {f'{k}_{c}_hit{n}' for k in ('halved', 'crit') for c in ('physical', 'special') for n in (1, 2)}
        known |= {f'{k}_{c}_hit2_colorchange' for k in ('halved', 'crit') for c in ('physical', 'special')}
        known |= {f'set_{n}_{s}' for n in ('reflect', 'lightscreen') for s in (0, 1)}
        known |= {f'countdown_{n}_{k}' for n in ('reflect', 'lightscreen') for k in (4, 3, 2)}
        for sc in screens_proof.SCENARIOS:
            self.assertLessEqual(set(sc['rules']), known, sc['name'])
            self.assertTrue(all(len(t) == 6 for t in sc['teams']), sc['name'])

    def test_every_mutation_names_a_scenario_and_its_text_occurs_as_declared(self):
        from pathlib import Path
        root = Path(screens_proof.__file__).resolve().parents[1]
        names = {sc['name'] for sc in screens_proof.SCENARIOS}
        for name, (path, old, new, scenario, *where) in screens_proof.MUTATIONS.items():
            self.assertIn(scenario, names, name)
            self.assertNotEqual(old, new, name)
            occurrence, total = where[0] if where else (0, 1)
            self.assertEqual((root / path).read_text().count(old), total, name)
            self.assertLess(occurrence, total, name)

    def test_damage_sites_map_one_to_one_to_the_source_scenarios_and_mutations(self):
        from pathlib import Path
        root = Path(screens_proof.__file__).resolve().parents[1]
        transition = (root / 'gpu_engine/transition.py').read_text()
        pursuit = (root / 'gpu_engine/pursuit.py').read_text()
        # every gen3_damage call that takes the factor: three in step_with_chance, one in Pursuit
        self.assertEqual(transition.count('screen=screen'), 3)
        self.assertEqual(pursuit.count('screen=screen'), 1)
        self.assertEqual(len(screens_proof.DAMAGE_SITES), 4)
        sites = [m for _, _, m in screens_proof.DAMAGE_SITES]
        self.assertEqual(len(set(sites)), 4)
        names = {sc['name'] for sc in screens_proof.SCENARIOS}
        for _, scenario, mutation in screens_proof.DAMAGE_SITES:
            self.assertIn(scenario, names)
            self.assertEqual(screens_proof.MUTATIONS[mutation][3], scenario)
        self.assertEqual([screens_proof.MUTATIONS[m][4][0] for m in sites[:3]], [0, 1, 2])
        # the confusion self-hit takes no screen factor (the simulator's screens act on the other side's attacks only)
        start = transition.index('confusion_damage = m.gen3_damage(')
        self.assertNotIn('screen=', transition[start:transition.index(')', transition.index('roll=', start))])

    def test_hits_are_distinct_across_a_split_pair(self):
        self.lane['turns'][0] = [3, 0]
        added = self.feed(['|move|p2a: Tauros|Earthquake|p1a: Blissey', WEAKEN_R, '|split|p1',
                           '|-damage|p1a: Blissey|600/672', '|-damage|p1a: Blissey|89/100'], snap(r0=3), snap(r0=3))
        self.assertEqual(added['halved_physical'], 1)

    def test_a_variable_power_move_is_an_ordinary_hit_of_its_category(self):
        self.lane['turns'][0] = [3, 0]
        added = self.feed(['|move|p2a: Tauros|Return|p1a: Blissey', WEAKEN_R, '|split|p1', '|-damage|p1a: Blissey|622/672',
                           '|-damage|p1a: Blissey|93/100'], snap(r0=3), snap(r0=3))
        self.assertEqual((added['halved_physical'], added['weaken_disagreement']), (1, 0))

    def test_halving_needs_the_simulators_weaken_line_and_agrees_with_the_reader(self):
        self.lane['turns'][0] = [3, 0]
        added = self.feed(['|move|p2a: Tauros|Earthquake|p1a: Blissey', '|-damage|p1a: Blissey|600/672'], snap(r0=3), snap(r0=3))
        self.assertEqual((added['halved_physical'], added['weaken_disagreement']), (0, 1))
        added = self.feed(['|move|p2a: Tauros|Surf|p1a: Blissey', WEAKEN_R, '|-damage|p1a: Blissey|600/672'], snap(r0=3), snap(r0=3))
        self.assertEqual(added['weaken_disagreement'], 1)
        added = self.feed(['|move|p2a: Tauros|Earthquake|p1a: Blissey', '|-crit|p1a: Blissey', WEAKEN_R,
                           '|-damage|p1a: Blissey|600/672'], snap(r0=3), snap(r0=3))
        self.assertEqual(added['weaken_disagreement'], 1)

    def test_two_hits_each_roll_their_own_critical_and_color_change_is_named(self):
        self.lane['turns'][0] = [3, 0]
        added = self.feed(['|move|p2a: Marowak|Bonemerang|p1a: Blissey', '|-crit|p1a: Blissey', '|split|p1',
                           '|-damage|p1a: Blissey|629/672', '|-damage|p1a: Blissey|629/672', WEAKEN_R, '|split|p1',
                           '|-damage|p1a: Blissey|618/672', '|-damage|p1a: Blissey|618/672', '|-hitcount|p1a: Blissey|2'],
                          snap(r0=3), snap(r0=3))
        self.assertEqual((added['crit_physical_hit1'], added['halved_physical_hit2'], added['halved_physical']), (1, 1, 1))
        self.assertNotIn('halved_physical_hit1', added)
        added = self.feed(['|move|p2a: Marowak|Bonemerang|p1a: Kecleon', WEAKEN_R, '|-damage|p1a: Kecleon|277/282',
                           '|-start|p1a: Kecleon|typechange|Ground|[from] ability: Color Change', '|-crit|p1a: Kecleon',
                           '|-damage|p1a: Kecleon|260/282', '|-hitcount|p1a: Kecleon|2'], snap(r0=3), snap(r0=3))
        self.assertEqual((added['halved_physical_hit1'], added['crit_physical_hit2_colorchange']), (1, 1))
        self.assertNotIn('crit_physical_hit2', added)

    def test_brick_break_miss_and_target_only_removal(self):
        self.lane['turns'][0] = [3, 2]
        added = self.feed(['|move|p2a: Togetic|Brick Break|p1a: Blissey', '|-miss|p2a: Togetic|p1a: Blissey'],
                          snap(r0=3, l0=2), snap(r0=3, l0=2))
        self.assertEqual(added['bb_miss_kept'], 1)
        self.lane['turns'] = [[3, 2], [4, 3]]
        added = self.feed(['|move|p2a: Hitmonlee|Brick Break|p1a: Blissey', '|-sideend|p1: p1|Reflect',
                           '|-sideend|p1: p1|move: Light Screen', '|-damage|p1a: Blissey|600/672'],
                          snap(r0=3, l0=2, r1=4, l1=3), snap(r1=4, l1=3))
        self.assertEqual((added['bb_before_damage'], added['bb_target_only']), (1, 1))


class VerdictTests(unittest.TestCase):
    """Negative verdicts: a run is PROVEN only when it means it."""

    def summary(self, scen='PROVEN', random_statuses=None, counts=None, requested=2, lanes=2, lane_steps=None, budget=24,
                ended_early=0, **extra):
        rnd = dict(statuses=random_statuses if random_statuses is not None else {'EXACT': requested},
                   counts=counts or {}, requested=requested, lanes=lanes, budget=budget,
                   lane_steps=lane_steps if lane_steps is not None else [budget] * requested, ended_early=ended_early)
        return dict(dict(scenarios={'a': dict(verdict=scen)}, random={'a': rnd}), **extra)

    def test_full_exact_run_is_proven_and_a_partial_one_only_diagnostic(self):
        self.assertEqual(screens_proof.overall(self.summary(), full=True, device=False), 'PROVEN')
        self.assertEqual(screens_proof.overall(self.summary(), full=False, device=False), 'DIAGNOSTIC_PASS')

    def test_any_non_exact_random_lane_is_never_proven(self):
        for status in ('UNRESOLVED', 'SHOWDOWN_ERROR', 'ENGINE_INVALID_ACTION', 'SCRIPT_INVALID_FOR_ENGINE'):
            s = self.summary(random_statuses={'EXACT': 1, status: 1})
            self.assertEqual(screens_proof.overall(s, full=True, device=False), 'HARNESS_GAP', status)
        self.assertEqual(screens_proof.overall(self.summary(random_statuses={'EXACT': 1, 'MISMATCH': 1}), full=True,
                                               device=False), 'FAILED')
        self.assertEqual(screens_proof.overall(self.summary(lanes=1, random_statuses={'EXACT': 1}), full=True,
                                               device=False), 'HARNESS_GAP')
        self.assertEqual(screens_proof.overall(self.summary(counts={'weaken_disagreement': 1}), full=True,
                                               device=False), 'FAILED')

    def test_a_random_leg_without_compared_transitions_is_never_proven(self):
        gap = lambda **kw:screens_proof.overall(self.summary(**kw), full=True, device=False)
        self.assertEqual(gap(budget=0, lane_steps=[0, 0]), 'HARNESS_GAP')            # --random-steps 0
        self.assertEqual(gap(budget=-1, lane_steps=[0, 0]), 'HARNESS_GAP')
        self.assertEqual(gap(lane_steps=[0, 24]), 'HARNESS_GAP')                     # one lane compared nothing
        self.assertEqual(gap(lane_steps=[7, 24]), 'HARNESS_GAP')                     # stopped early, not accounted
        self.assertEqual(gap(lane_steps=[7, 24], ended_early=1), 'PROVEN')           # a finished battle, accounted
        self.assertEqual(gap(lane_steps=[25, 24]), 'HARNESS_GAP')                    # more than the budget
        self.assertEqual(gap(lane_steps=[24]), 'HARNESS_GAP')                        # a lane missing from the counts
        bare = self.summary();del bare['random']['a']['lane_steps']
        self.assertEqual(screens_proof.overall(bare, full=True, device=False), 'HARNESS_GAP')

    def test_scenario_verdicts_carry_through(self):
        self.assertEqual(screens_proof.overall(self.summary(scen='FAILED'), full=True, device=False), 'FAILED')
        self.assertEqual(screens_proof.overall(self.summary(scen='HARNESS_GAP'), full=True, device=False), 'HARNESS_GAP')
        self.assertEqual(screens_proof.overall(self.summary(scen='THIN'), full=True, device=False), 'THIN')
        self.assertEqual(screens_proof.overall(self.summary(scen='THIN'), full=False, device=False), 'THIN')
        self.assertEqual(screens_proof.overall(dict(scenarios={}, random={}), full=True, device=False),
                         'ERROR_EMPTY_SELECTION')

    def test_a_device_run_needs_mixed_order_and_mixed_screen_steps(self):
        self.assertEqual(screens_proof.overall(self.summary(), full=True, device=True), 'HARNESS_GAP')
        self.assertEqual(screens_proof.overall(self.summary(device_mixed_order_steps=3, device_mixed_screen_steps=0),
                                               full=True, device=True), 'HARNESS_GAP')
        self.assertEqual(screens_proof.overall(self.summary(device_mixed_order_steps=3, device_mixed_screen_steps=2),
                                               full=True, device=True), 'PROVEN')

    def test_scenario_verdict_fails_on_a_reader_disagreement(self):
        spec = dict(rules=['halved_physical'])
        rec = dict(status='EXACT', coverage={'halved_physical': 1, 'weaken_disagreement': 1})
        self.assertEqual(screens_proof.scenario_verdict(spec, [rec])['verdict'], 'FAILED')
        rec = dict(status='EXACT', coverage={'halved_physical': 1})
        self.assertEqual(screens_proof.scenario_verdict(spec, [rec])['verdict'], 'PROVEN')
        self.assertEqual(screens_proof.scenario_verdict(spec, [rec, dict(status='UNRESOLVED', coverage={})])['verdict'],
                         'HARNESS_GAP')
        self.assertEqual(screens_proof.scenario_verdict(dict(rules=['halved_special']), [rec])['verdict'], 'THIN')

    def test_the_expiry_order_control_needs_an_observed_reversal(self):
        row = dict(statuses=['EXACT', 'EXACT'], final_snapshot_equal=True, lines_equal_as_multiset=True)
        reversed_ = dict(row, lines_equal_in_order=False,
                         differing=[('|-sideend|p1: p1|Reflect', '|-sideend|p2: p2|Reflect')])
        same = dict(row, lines_equal_in_order=True, differing=[])
        other = dict(row, lines_equal_in_order=False, differing=[('|-damage|p1a: X|1/2', '|-damage|p1a: X|2/2')])
        self.assertTrue(screens_proof.tie_ok([same, reversed_]))
        self.assertFalse(screens_proof.tie_ok([same, same]))        # a disabled tie-order switch
        self.assertFalse(screens_proof.tie_ok([other]))
        self.assertFalse(screens_proof.tie_ok([dict(reversed_, final_snapshot_equal=False)]))
        self.assertFalse(screens_proof.tie_ok([]))

    def test_bad_selections_and_device_without_b2_are_refused(self):
        import argparse
        base = dict(only=None, device=False, b2=False, scripted_only=False, random_lanes=16, lanes=16, random_steps=24)
        ns = lambda **kw:argparse.Namespace(**dict(base, **kw))
        self.assertTrue(screens_proof.check_args(ns()))
        self.assertFalse(screens_proof.check_args(ns(only=['screens_core'])))
        self.assertFalse(screens_proof.check_args(ns(scripted_only=True)))
        for bad in (ns(only=[]), ns(only=['screens_cor_typo']), ns(device=True), ns(random_lanes=32), ns(random_steps=0),
                    ns(random_steps=-3)):
            with self.assertRaises(SystemExit):screens_proof.check_args(bad)
        self.assertTrue(screens_proof.check_args(ns(device=True, b2=True)))
        with self.assertRaises(SystemExit):
            screens_proof.mutations(ns(only=['no_such_mutation'], out='/nonexistent/never-created'))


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

    def test_no_replaceable_duration_under_the_screen_binding(self):
        on = self.catalog(True);t = on.device
        # The extended tables carry the original fields only: no duration operand a caller could swap under the binding.
        self.assertEqual(public_field.ScreenFieldTables._fields, public_field.FieldTables._fields)
        with self.assertRaises((TypeError, ValueError)):t._replace(screens=jnp.asarray(4, jnp.int32))   # TypeError from 3.13
        state = public_field.initialize(1, t)
        state, ok = public_field.apply(state, t, operation=public_field.LIGHT_SCREEN, side=1, value=1, producer_binding=t.binding)
        self.assertTrue(bool(ok[0]))
        self.assertEqual(np.asarray(state.screen_turns)[0].tolist(), [[0, 0], [0, public_field.SCREEN_DURATION]])
        self.assertEqual(public_field.SCREEN_DURATION, 5)

    def test_the_extension_needs_the_extended_types_not_just_the_binding(self):
        on = self.catalog(True);t = on.device;state = public_field.initialize(1, t)
        plain = public_field.FieldTables(*t)          # the same arrays and binding, the original table type
        _, ok = public_field.apply(state, plain, operation=public_field.REFLECT, side=0, value=1, producer_binding=t.binding)
        self.assertFalse(bool(ok[0]))
        plain_state = public_field.FieldState(*state[:-1])
        _, ok = public_field.apply(plain_state, t, operation=public_field.REFLECT, side=0, value=1, producer_binding=t.binding)
        self.assertFalse(bool(ok[0]))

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
        self.assertIs(ext.checked(block), block)
        self.assertEqual(type(block).SCHEMA, ext.SCHEMA)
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

    def test_a_block_is_admitted_only_as_itself(self):
        from gpu_engine import observation_ext_screens as ext
        good = ext._block(jnp.zeros((1, 2, 2), jnp.int32), jnp.asarray([0]))
        self.assertEqual(ext.ScreenBlock._fields, ('values',))      # the schema is the class's, not a settable field
        class Sub(ext.ScreenBlock):
            pass
        bad = (tuple(good), Sub(good.values), tuple.__new__(ext.ScreenBlock, (good.values, 'extra')),
               ext.ScreenBlock(good.values.astype(jnp.int32)), ext.ScreenBlock(good.values[:, :28]))
        for b in bad:
            with self.subTest(b=type(b).__name__):
                with self.assertRaises(ValueError):ext.checked(b)

    def test_nothing_that_builds_checks_or_trains_on_v5_reads_the_block(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        import ast

        def imports_block(path):
            # An import of the module, not a mention (gpu_engine/v6_fact_sources.py names it in its docstring).
            for node in ast.walk(ast.parse(path.read_text(errors='ignore'))):
                if isinstance(node, ast.Import) and any(a.name.endswith('observation_ext_screens') for a in node.names):return True
                if isinstance(node, ast.ImportFrom) and ((node.module or '').endswith('observation_ext_screens')
                        or any(a.name == 'observation_ext_screens' for a in node.names)):return True
            return False
        readers = sorted(str(p.relative_to(root)) for d in ('src', 'gpu_engine', 'scripts') for p in (root / d).rglob('*.py')
                         if p.name != 'observation_ext_screens.py' and imports_block(p))
        self.assertEqual(readers, ['gpu_engine/screens_proof.py'])
        from pokezero import v5_contract
        from gpu_engine import observation_ext_screens as ext
        block = ext._block(jnp.zeros((1, 2, 2), jnp.int32), jnp.asarray([0]))
        self.assertNotIsInstance(block, v5_contract.V5Observation)
        self.assertEqual((v5_contract.V5_TOKENS, v5_contract.NUMERIC_FEATURES, v5_contract.CATEGORICAL_FEATURES), (29, 132, 41))
        self.assertEqual(len(public_field.NUMERIC_COLUMNS), 10)


if __name__ == '__main__':
    unittest.main()
