"""Authored source-domain guards; no transitions, panel, or coverage credit."""
from copy import deepcopy
from fractions import Fraction
from functools import partial
import unittest
from unittest.mock import patch

from gpu_engine import chance_consumers as c
from gpu_engine import future_state as mapping
from gpu_engine.finite_law import COORDINATES, partition
from test_gpu_engine_future_state import action_fixture, FAKE, nested


def fixture():
    data, meta = action_fixture()
    extra = ["overheat", "psychoboost", "struggle", "icebeam", "thunderbolt", "thunder", "doubleteam", "haze",
             "raindance", "sunnyday", "sleeptalk", "encore", "roar", "protect", "spore", "leechseed", "painsplit", "reversal", "flail", "tailglow", "bellydrum"]
    meta["vocabulary"]["moves"] += extra
    return data, meta


def table(meta):
    names = meta["vocabulary"]["moves"]
    field = lambda values, default=0: [values.get(name, default) for name in names]
    return dict(power=field({"overheat":140,"psychoboost":140,"tackle": 40, "struggle": 50, "icebeam": 95, "thunderbolt": 95, "thunder": 120}),
        accuracy=field({"overheat":90,"psychoboost":90,"thunder": 70}, 100), always_hit=field({"splash": True, "haze": True, "doubleteam": True}, False),
        priority=field({"protect": 3, "roar": -6}), struggle=names.index("struggle"),
        effects=dict(status=field({"spore": 5}),
            self_boosts=field({"doubleteam": [0, 0, 0, 0, 0, 0, 1], "tailglow": [0,0,2,0,0,0,0]}, [0]*7),
            haze=field({"haze": True}, False), protect=field({"protect": True}, False), endure=field({}),
            # The actual EffectsTable's M2 flags (effects.py:50-52); a real kernel table always carries them.
            perishsong=field({}, False), yawn=field({}, False), wrap=field({}, False),
        ), secondary=dict(chance=field({"icebeam": 10, "thunderbolt": 10, "thunder": 30}),
            status=field({"icebeam": 6, "thunderbolt": 1, "thunder": 1}),
            # SecondaryTable.confusion (fidelity B, Signal Beam): the proof reads it, so the host table supplies it.
            confusion=field({}, False),
            contact=field({}, False), static=[False]*len(meta['vocabulary']['abilities']),
            synchronize=[False]*len(meta['vocabulary']['abilities'])),
        weather=dict(move_weather=field({"raindance": 1, "sunnyday": 2}), thunder=field({"thunder": True}, False)),
        sleep_talk=dict(move=field({"sleeptalk": True}, False),
            callable=[name not in {"_none", "sleeptalk", "struggle"} for name in names]),
        encore=dict(move=field({"encore": True}, False),
            allowed_last=[name not in {"_none", "struggle", "encore"} for name in names]),
        phazing=dict(move=field({"roar": True}, False)),
        sustain=dict(seed=field({"leechseed": True}, False)),
        variable_moves=dict(hidden_power=field({},False),returns=field({},False),
            frustration=field({},False),hp_dependent=field({"reversal":True,"flail":True},False)),
    )


class ChanceConsumerTests(unittest.TestCase):
    def test_infatuation_axis_in_both_planners_and_same_turn_closure(self):
        import sys
        from gpu_engine import phase_d_chance
        for planner in (c,phase_d_chance):
            with self.subTest(planner=planner.__name__),patch.object(sys.modules[__name__],'c',planner):
                data,meta=fixture();meta['vocabulary']['moves'].append('attract')
                data['gender']=[[1]*6,[2]*6]
                t=table(meta);names=meta['vocabulary']['moves']
                t['infatuation']=dict(attract=[n=='attract' for n in names],
                    cute_charm=[False]*len(meta['vocabulary']['abilities']))
                plain=self.plan(data,meta,kernel_table=t)
                self.assertIsInstance(plain,planner.ConsumerPlan,plain)
                self.assertEqual(len(self.cells(plain,'effect.0.4')),1)
                data['volatile'][0][0]|=128
                held=self.plan(data,meta,kernel_table=t)
                self.assertIsInstance(held,planner.ConsumerPlan,held)
                self.assertEqual([x.mass for x in self.cells(held,'effect.0.4')],[Fraction(1,2)]*2)
                data['volatile'][0][0]=0
                self.choose(data,meta,1,'attract')
                same_turn=self.plan(data,meta,kernel_table=t)
                self.assertIsInstance(same_turn,planner.ConsumerPlan,same_turn)
                self.assertEqual(len(self.cells(same_turn,'effect.0.4')),2)
                self.choose(data,meta,1,'sleeptalk');self.choose(data,meta,1,'attract',slot=1)
                called=self.plan(data,meta,kernel_table=t)
                self.assertIsInstance(called,planner.ConsumerPlan,called)
                self.assertEqual(len(self.cells(called,'effect.0.4')),2)

    def test_plain_binary64_threshold_refines_actual_integer_rolls(self):
        data,meta=fixture();self.choose(data,meta,0,'return');move=meta['vocabulary']['moves'].index('return')
        t=table(meta);t['accuracy'][move]=80
        data['boosts'][0][0][5]=2;data['boosts'][1][0][6]=5
        plan=self.plan(data,meta,kernel_table=t)
        self.assertIsInstance(plan,c.ConsumerPlan,plan)
        self.assertEqual([len(cell.members) for cell in self.cells(plan,'draws.0.6')],[51,49])

    def test_plain_actual_table_outside_accuracy_domain_also_refuses(self):
        data,meta=fixture();self.choose(data,meta,0,'return');t=table(meta)
        t['accuracy'][meta['vocabulary']['moves'].index('return')]=101
        plan=self.plan(data,meta,kernel_table=t)
        self.assertIsInstance(plan,mapping.Refused)
        self.assertEqual(plan.gaps[0].code,'ACCURACY_DOMAIN')

    def test_trace_compound_eyes_and_weather_sand_veil_cuts_are_retained(self):
        data,meta=fixture();t=self.hustle_table(data,meta)
        meta['vocabulary']['abilities']+=['compoundeyes','sandveil']
        t['combat']['hustle']+=[False,False]
        t['combat']['compound_eyes']=[False]*4+[True,False]
        t['entry']['trace']+=[False,False];t['entry']['weather_ability']+=[0,0]
        t['secondary']['static']+=[False,False];t['secondary']['synchronize']+=[False,False]
        t['weather']['sand_veil']=[False]*5+[True]
        self.choose(data,meta,0,'return');t['accuracy'][meta['vocabulary']['moves'].index('return')]=85
        data['ability'][0][0]=3;data['base_ability'][0][0]=3
        data['ability'][1][0]=5;data['base_ability'][1][0]=5
        data['ability'][1][1]=4;data['base_ability'][1][1]=4
        data['weather']=3;data['weather_counter']=5
        plan=self.plan(data,meta,actions=(0,4),kernel_table=t)
        self.assertIsInstance(plan,c.ConsumerPlan,plan)
        axis=next(a for a in plan.axes if a.coordinate=='draws.0.6')
        self.assertIn(Fraction(88),{o.argument for o in axis.observations})
        self.assertIn(Fraction(68),{o.argument for o in axis.observations})

    def hustle_table(self,data,meta,*,hidden=False):
        meta['vocabulary']['abilities']+=['hustle','trace']
        data['ability'][0][0]=2;data['base_ability'][0][0]=2
        t=table(meta);t['type']=[1]*len(meta['vocabulary']['moves'])
        t['combat']={'hustle':[False,False,True,False],
            'physical_type':[n in {'normal','ground'} for n in meta['vocabulary']['types']]}
        t['entry']={'trace':[False,False,False,True],'weather_ability':[0]*4}
        if hidden:
            self.choose(data,meta,0,'hiddenpowerice')
            move=meta['vocabulary']['moves'].index('hiddenpowerice')
            t['variable_moves']['hidden_power'][move]=True
            t['variable_moves']['dark_type']=meta['vocabulary']['types'].index('dark')
        return t

    def test_hustle_accuracy_partition_uses_actor_hidden_power_type(self):
        data,meta=fixture()
        meta['vocabulary']['types']+=['ground','dark']
        if 'hiddenpowerice' not in meta['vocabulary']['moves']:meta['vocabulary']['moves'].append('hiddenpowerice')
        t=self.hustle_table(data,meta,hidden=True)
        data['hidden_power_type'][0][0]=meta['vocabulary']['types'].index('ground')
        p=self.plan(data,meta,kernel_table=t)
        self.assertIsInstance(p,c.ConsumerPlan,p)
        self.assertEqual([len(cell.members) for cell in self.cells(p,'draws.0.6')],[80,20])
        data['hidden_power_type'][0][0]=meta['vocabulary']['types'].index('ice')
        p=self.plan(data,meta,kernel_table=t)
        self.assertEqual([len(cell.members) for cell in self.cells(p,'draws.0.6')],[100])

    def test_hustle_type_status_fractional_and_always_hit_cuts(self):
        data,meta=fixture();t=self.hustle_table(data,meta)
        self.choose(data,meta,0,'return')
        data['boosts'][0][0][5]=-4
        p=self.plan(data,meta,kernel_table=t)
        self.assertIsInstance(p,c.ConsumerPlan,p)
        self.assertEqual([len(cell.members) for cell in self.cells(p,'draws.0.6')],[43,57])
        data['boosts'][0][0][5]=0
        move=meta['vocabulary']['moves'].index('return');t['power'][move]=0
        p=self.plan(data,meta,kernel_table=t)
        self.assertEqual([len(cell.members) for cell in self.cells(p,'draws.0.6')],[80,20])
        t['always_hit'][move]=True
        p=self.plan(data,meta,kernel_table=t)
        self.assertEqual([len(cell.members) for cell in self.cells(p,'draws.0.6')],[100])

    def test_trace_hustle_closure_preserves_other_seats_accuracy_cut(self):
        data,meta=fixture();t=self.hustle_table(data,meta)
        self.choose(data,meta,0,'return')
        # Opponent's Trace entrant copies Hustle. Both possible ability states
        # remain in the conservative closure; no sampled execution is needed.
        data['ability'][0][0]=3;data['base_ability'][0][0]=3
        data['ability'][1][1]=2;data['base_ability'][1][1]=2
        p=self.plan(data,meta,actions=(0,4),kernel_table=t)
        self.assertIsInstance(p,c.ConsumerPlan,p)
        self.assertEqual([len(cell.members) for cell in self.cells(p,'draws.0.6')],[80,20])

    def test_hustle_actual_table_accuracy_outside_finite_domain_refuses_before_engines(self):
        for value in (-1,101,85.5,100.0,False):
            data,meta=fixture();t=self.hustle_table(data,meta);self.choose(data,meta,0,'return')
            t['accuracy'][meta['vocabulary']['moves'].index('return')]=value
            plan=self.plan(data,meta,kernel_table=t)
            with self.subTest(value=value):
                self.assertIsInstance(plan,mapping.Refused)
                self.assertEqual(plan.gaps[0].code,'ACCURACY_DOMAIN')

    def plan(self, data=None, meta=None, actions=(0, 0), *, cap=100_000_000, kernel_table=None):
        if data is None:
            data, meta = fixture()
        construct = partial(mapping.native_input_from_jax, module=FAKE)
        with patch.object(c.mapping, "native_input_from_jax", side_effect=construct):
            return c.plan_for_state(data, None, actions,
                table(meta) if kernel_table is None else kernel_table, meta, cap=cap)

    def choose(self, data, meta, side, name, slot=0):
        data["moves"][side][0][slot] = meta["vocabulary"]["moves"].index(name)

    def cells(self, plan, coordinate):
        axis = next(a for a in plan.axes if a.coordinate == coordinate)
        return partition(dict(COORDINATES)[coordinate], axis.observations)

    def test_synchronize_after_static_keeps_other_seats_paralysis_axis(self):
        for actor in (0,1):
            data,meta=fixture();meta['vocabulary']['abilities']+=['synchronize','static']
            data['ability'][actor][0]=2;data['base_ability'][actor][0]=2
            data['ability'][1-actor][0]=3;data['base_ability'][1-actor][0]=3
            # Return is a non-paralysis contact fixture: reflection is the
            # only path by which the waiting Static holder can become paralyzed.
            for seat in (0,1):self.choose(data,meta,seat,'return')
            move=meta['vocabulary']['moves'].index('return')
            t=table(meta);t['power'][move]=102;t['secondary']['contact'][move]=True
            t['secondary']['static'][3]=True;t['secondary']['synchronize'][2]=True
            plan=self.plan(data,meta,kernel_table=t)
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual(len(self.cells(plan,f'draws.{1-actor}.2')),2)
            t['secondary']['synchronize'][2]=False
            plain=self.plan(data,meta,kernel_table=t)
            self.assertEqual(len(self.cells(plain,f'draws.{1-actor}.2')),1)

    def test_trace_copied_synchronize_is_in_reflected_status_closure(self):
        for actor in (0,1):
            data,meta=fixture();meta['vocabulary']['abilities']+=['synchronize','trace']
            meta['vocabulary']['moves'].append('bodyslam');move=len(meta['vocabulary']['moves'])-1
            data['ability'][actor][0]=2;data['base_ability'][actor][0]=2
            data['ability'][1-actor][1]=3;data['base_ability'][1-actor][1]=3
            data['moves'][actor][0][0]=move
            t=table(meta);t['power'][move]=85;t['secondary']['contact'][move]=True
            t['secondary']['chance'][move]=30;t['secondary']['status'][move]=1
            t['secondary']['synchronize'][2]=True
            t['entry']={'trace':[False,False,False,True],'weather_ability':[0,0,0,0]}
            actions=(0,4) if actor==0 else (4,0)
            plan=self.plan(data,meta,actions=actions,kernel_table=t)
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual(len(self.cells(plan,f'draws.{actor}.2')),2)
            t['entry']['trace'][3]=False
            plain=self.plan(data,meta,actions=actions,kernel_table=t)
            self.assertEqual(len(self.cells(plain,f'draws.{actor}.2')),1)

    def test_synchronize_toxic_activates_both_sides_residual_status_coin(self):
        for actor in (0,1):
            data,meta=fixture();meta['vocabulary']['abilities'].append('synchronize')
            meta['vocabulary']['moves'].append('toxic');move=len(meta['vocabulary']['moves'])-1
            data['ability'][1-actor][0]=2;data['base_ability'][1-actor][0]=2
            data['moves'][actor][0][0]=move
            t=table(meta);t['effects']['status'][move]=4;t['secondary']['synchronize'][2]=True
            actions=(0,1) if actor==0 else (1,0)
            plan=self.plan(data,meta,actions=actions,kernel_table=t)
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual(len(self.cells(plan,'draws.1.9')),2)
            self.assertEqual(len(self.cells(plan,f'draws.{actor}.2')),1)
            t['secondary']['synchronize'][2]=False
            plain=self.plan(data,meta,actions=actions,kernel_table=t)
            self.assertEqual(len(self.cells(plain,'draws.1.9')),1)

    def test_complete_physical_inventory_and_exact_unit_mass(self):
        plan = self.plan()
        self.assertIsInstance(plan, c.ConsumerPlan)
        self.assertEqual(tuple(a.coordinate for a in plan.axes), tuple(name for name, _ in COORDINATES))
        self.assertEqual(plan.cardinality, 4608)
        self.assertEqual(sum(case.mass for case in plan.bounded_cases()), 1)

    def test_pain_split_changes_hp_without_adding_a_chance_coordinate(self):
        data,meta=fixture()
        self.choose(data,meta,0,"painsplit")
        for hp in (1,101,999):
            data["hp"][0][0]=hp
            plan=self.plan(data,meta,actions=(0,1),cap=2)  # foe's existing unique Splash slot
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual(plan.cardinality,2)  # conservative binary action-order coin
            self.assertEqual(sum(case.mass for case in plan.bounded_cases()),1)

    def test_zero_catalog_hp_moves_retain_existing_critical_and_damage_axes(self):
        for name in ('reversal','flail'):
            data,meta=fixture();self.choose(data,meta,0,name)
            plan=self.plan(data,meta,actions=(0,1))  # foe's unique Splash slot
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual(len(self.cells(plan,'draws.0.4')),3)
            self.assertEqual(len(self.cells(plan,'draws.0.5')),16)
            self.assertEqual(len(self.cells(plan,'draws.1.5')),1)
            self.assertEqual(sum(case.mass for case in plan.bounded_cases()),1)

    def test_tail_glow_changes_no_accuracy_or_random_coordinate(self):
        data,meta=fixture();self.choose(data,meta,0,'tailglow')
        for stage in (-6,0,5,6):
            data['boosts'][0][0][2]=stage
            plan=self.plan(data,meta,actions=(0,1),cap=2)
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual(plan.cardinality,2)
            self.assertEqual(sum(case.mass for case in plan.bounded_cases()),1)

    def test_successful_hit_spa_drop_adds_no_random_coordinate(self):
        for name in ('overheat','psychoboost'):
            baseline=None
            for stage in (-6,-5,0,6):
                data,meta=fixture();self.choose(data,meta,0,name)
                data['boosts'][0][0][2]=stage
                plan=self.plan(data,meta,actions=(0,1))
                self.assertIsInstance(plan,c.ConsumerPlan,plan)
                self.assertEqual(sum(case.mass for case in plan.bounded_cases()),1)
                self.assertGreater(plan.cardinality,2)  # full hit/crit/damage law remains
                signature=tuple((a.coordinate,a.observations) for a in plan.axes)
                if baseline is None:baseline=signature
                self.assertEqual(signature,baseline)

    def test_earlier_freeze_and_paralysis_activate_later_status_gates(self):
        data, meta = fixture()
        self.choose(data, meta, 0, "icebeam")
        self.choose(data, meta, 1, "thunderbolt")
        plan = self.plan(data, meta)
        self.assertEqual(len(self.cells(plan, "draws.1.1")), 2)
        self.assertEqual(len(self.cells(plan, "draws.0.2")), 2)
        self.assertEqual(len(self.cells(plan, "draws.0.1")), 1)

    def test_belly_drum_hp_and_attack_change_add_no_random_coordinate(self):
        data,meta=fixture();self.choose(data,meta,0,'bellydrum')
        for hp,atk in ((300,0),(150,-6),(151,6)):
            data['hp'][0][0]=hp;data['boosts'][0][0][0]=atk
            plan=self.plan(data,meta,actions=(0,1),cap=2)
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual(plan.cardinality,2)
            self.assertEqual(sum(case.mass for case in plan.bounded_cases()),1)

    def test_haze_boosts_and_weather_refine_the_same_accuracy_coordinate(self):
        data, meta = fixture()
        data["boosts"][0][0][5] = -1
        self.choose(data, meta, 0, "thunder")
        self.choose(data, meta, 1, "haze")
        plan = self.plan(data, meta)
        axis = next(a for a in plan.axes if a.coordinate == "draws.0.6")
        self.assertEqual({o.argument for o in axis.observations}, {Fraction(53), Fraction(70)})
        self.choose(data, meta, 1, "sunnyday")
        plan = self.plan(data, meta)
        axis = next(a for a in plan.axes if a.coordinate == "draws.0.6")
        self.assertIn(Fraction(38), {o.argument for o in axis.observations})
        self.choose(data, meta, 1, "doubleteam")
        plan = self.plan(data, meta)
        self.assertGreater(len(self.cells(plan, "draws.0.6")), 1)

    def test_encore_reachable_override_dispatches_sleeptalk_and_zero_pp_callable(self):
        data, meta = fixture()
        self.choose(data, meta, 0, "encore")
        self.choose(data, meta, 1, "sleeptalk", 1)
        self.choose(data, meta, 1, "icebeam", 2)
        # The diagnostic identity may be stale; the retained slot owns Encore.
        data["last_move"][1][0] = 0
        data['last_action_kind'][1] = 2
        data['last_action_index'][1] = 1
        data["pp"][1][0][2] = 0
        plan = self.plan(data, meta)
        self.assertIsInstance(plan, c.ConsumerPlan, plan)
        self.assertIn(meta["vocabulary"]["moves"].index("icebeam"), plan.reachable_moves[1])
        self.assertEqual(len(self.cells(plan, "sleep_talk.1")), 3)
        self.assertEqual(len(self.cells(plan, "draws.0.7")), 4)
        self.assertEqual(len(self.cells(plan, "draws.0.1")), 2)

    def test_phazing_retains_all_bench_participants_and_joint_moduli(self):
        data, meta = fixture()
        self.choose(data, meta, 0, "roar")
        data["hp"][1][4] = 0
        plan = self.plan(data, meta)
        self.assertEqual(plan.reachable_participants[1], (0, 1, 2, 3, 5))
        self.assertEqual(len(self.cells(plan, "phazing.0")), 60)

    def test_secondary_union_preserves_grace_correlation_not_independent_events(self):
        data, meta = fixture()
        self.choose(data, meta, 0, "icebeam")
        plan = self.plan(data, meta)
        cells = self.cells(plan, "secondary.0")
        self.assertEqual([cell.mass for cell in cells], [Fraction(1, 10), Fraction(1, 10), Fraction(4, 5)])

    def test_optional_legacy_trace_table_none_or_absent_stays_inactive(self):
        data,meta=fixture()
        for entry in ({'weather_ability':[0,0],'trace':None},{'weather_ability':[0,0]}):
            t=table(meta);t['entry']=entry
            plan=self.plan(data,meta,actions=(0,1),kernel_table=t)
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual(len(self.cells(plan,'phazing.0')),1)

    def test_trace_recipient_copying_static_keeps_contact_axis_both_seats(self):
        for actor in (0,1):
            data,meta=fixture();meta['vocabulary']['abilities']+=['static','trace']
            meta['vocabulary']['moves'].append('bodyslam')
            body=meta['vocabulary']['moves'].index('bodyslam')
            data['moves'][actor][0][0]=body
            data['ability'][actor][0]=2;data['base_ability'][actor][0]=2
            data['ability'][1-actor][1]=3;data['base_ability'][1-actor][1]=3
            t=table(meta);t['entry']={'trace':[False,False,False,True],'weather_ability':[0,0,0,0]}
            t['secondary']['static'][2]=True
            t['power'][body]=85
            t['secondary']['contact'][body]=True
            t['secondary']['chance'][body]=30
            t['secondary']['status'][body]=1
            actions=(0,4) if actor==0 else (4,0)
            plan=self.plan(data,meta,actions=actions,kernel_table=t)
            self.assertIsInstance(plan,c.ConsumerPlan,plan)
            self.assertEqual([x.mass for x in self.cells(plan,f'phazing.{actor}')],
                [Fraction(1,3),Fraction(2,3)])
            t['entry']['trace'][3]=False
            without_copy=self.plan(data,meta,actions=actions,kernel_table=t)
            self.assertEqual(len(self.cells(without_copy,f'phazing.{actor}')),1)

    def plan_transform(self, data, meta, actions, kernel_table, module=c):
        """The input mapper refuses a Transform inventory (future_state DYNAMIC_INVENTORY), so bind the native input and actions
        on a copy whose Transform reads Tackle: the plan's own closure, which reads the actual root, is what the test sees."""
        names = meta['vocabulary']['moves'];transform, splash = names.index('transform'), names.index('tackle')
        def strip(state):
            copy = deepcopy(state)
            copy['moves'] = [[[splash if m == transform else m for m in row] for row in party] for party in copy['moves']]
            return copy
        build, bind = mapping.native_input_from_jax, mapping.native_actions_from_jax
        with patch.object(module.mapping, 'native_input_from_jax',
                          side_effect=lambda state, index, metadata: build(strip(state), index, metadata, module=FAKE)), \
             patch.object(module.mapping, 'native_actions_from_jax',
                          side_effect=lambda state, index, acts, native, **kw: bind(strip(state), index, acts, native, **kw)):
            return module.plan_for_state(data, None, actions, kernel_table, meta, cap=100_000_000)

    def test_transform_closure_copies_static_and_evasion_in_both_plan_programs(self):
        """Transform draws nothing, but a selected Transform copies the foe's ability and stages (gpu_engine/transform.py): a
        copied Static switches on the foe's contact axis, and a copied +2 evasion refines the foe's accuracy axis. Without the
        table (or without Transform selected) both stay as before. chance_consumers and phase_d_chance carry the same closure."""
        from gpu_engine import phase_d_chance
        for module in (c, phase_d_chance):
            data, meta = fixture();meta['vocabulary']['abilities'] += ['static']
            names = meta['vocabulary']['moves'];names.append('bodyslam');body = names.index('bodyslam')
            transform = names.index('transform')
            data['moves'][0][0][0] = transform
            data['moves'][1][0][0] = body
            data['ability'][1][0] = 2;data['base_ability'][1][0] = 2
            data['boosts'][1][0][6] = 2                     # the foe's +2 evasion, which a Transform copies
            t = table(meta)
            t['secondary']['static'][2] = True
            t['power'][body] = 85;t['accuracy'][body] = 80;t['secondary']['contact'][body] = True
            t['transform'] = dict(move=[name == 'transform' for name in names], copied_pp=[5] * len(names))
            plan = self.plan_transform(data, meta, (0, 0), t, module)
            self.assertIsInstance(plan, module.ConsumerPlan, plan)
            self.assertEqual([x.mass for x in self.cells(plan, 'phazing.1')], [Fraction(1, 3), Fraction(2, 3)])
            with_copy = len(self.cells(plan, 'draws.1.6'))
            t['transform'] = None
            plan = self.plan_transform(data, meta, (0, 0), t, module)
            self.assertEqual(len(self.cells(plan, 'phazing.1')), 1)
            self.assertLess(len(self.cells(plan, 'draws.1.6')), with_copy)

    def test_static_has_exact_thirds_on_one_existing_auxiliary_axis(self):
        data, meta = fixture(); meta['vocabulary']['abilities'].append('static')
        data['ability'][1][0] = 2
        t = table(meta); t['secondary']['static'][2] = True
        t['secondary']['contact'][meta['vocabulary']['moves'].index('tackle')] = True
        plan = self.plan(data, meta, actions=(0, 1), kernel_table=t)
        self.assertIsInstance(plan, c.ConsumerPlan, plan)
        self.assertEqual([x.mass for x in self.cells(plan, 'phazing.0')], [Fraction(1,3), Fraction(2,3)])
        self.assertEqual(len(self.cells(plan, 'phazing.1')), 1)
        self.assertEqual(len(self.cells(plan, 'draws.0.2')), 2)
        data['ability'][1][0] = 0
        plan = self.plan(data, meta, actions=(0, 1), kernel_table=t)
        self.assertEqual(len(self.cells(plan, 'phazing.0')), 1)
        data['ability'][1][1] = 2
        plan = self.plan(data, meta, actions=(0, 4), kernel_table=t)
        self.assertEqual(len(self.cells(plan, 'phazing.0')), 2)

    def test_tier_d_contact_abilities_share_the_auxiliary_axis_exactly(self):
        # Fidelity tier D (secondary.apply_contact): Poison Point / Flame Body at phazing[s] < 20 (1/3) like Static; Effect
        # Spore at < 6 (1/10) with its slp/par/psn pick draw // 2 (1/30 each), and an Effect Spore sleep's 2+effect[s][2].
        for name, status, masses in (('poisonpoint', 3, [Fraction(1, 3), Fraction(2, 3)]),
                                     ('flamebody', 2, [Fraction(1, 3), Fraction(2, 3)]),
                                     ('effectspore', None, [Fraction(1, 30)] * 3 + [Fraction(9, 10)])):
            with self.subTest(name):
                data, meta = fixture(); meta['vocabulary']['abilities'].append(name)
                data['ability'][1][0] = 2
                n = len(meta['vocabulary']['abilities'])
                t = table(meta); t['secondary']['static'] = [False] * n; t['secondary']['synchronize'] = [False] * n
                t['secondary']['contact_status'] = [0] * n; t['secondary']['effect_spore'] = [False] * n
                if status is None:t['secondary']['effect_spore'][2] = True
                else:t['secondary']['contact_status'][2] = status
                t['secondary']['contact'][meta['vocabulary']['moves'].index('tackle')] = True
                plan = self.plan(data, meta, actions=(0, 1), kernel_table=t)
                self.assertIsInstance(plan, c.ConsumerPlan, plan)
                self.assertEqual(sorted(x.mass for x in self.cells(plan, 'phazing.0')), sorted(masses))
                self.assertEqual(len(self.cells(plan, 'phazing.1')), 1)
                self.assertEqual(len(self.cells(plan, 'effect.0.2')), 4 if status is None else 1)
                self.assertEqual(len(self.cells(plan, 'effect.1.2')), 1)
                # Effect Spore's paralysis reaches this side's later paralysis gate (the status closure).
                self.assertEqual(len(self.cells(plan, 'draws.0.2')), 2 if status is None else 1)
                # No contact move: no axis.
                t['secondary']['contact'][meta['vocabulary']['moves'].index('tackle')] = False
                plan = self.plan(data, meta, actions=(0, 1), kernel_table=t)
                self.assertEqual((len(self.cells(plan, 'phazing.0')), len(self.cells(plan, 'effect.0.2'))), (1, 1))

    def test_tier_d_contact_poison_and_burn_reach_the_residual_status_coin(self):
        data, meta = fixture(); meta['vocabulary']['abilities'] += ['poisonpoint', 'flamebody']
        data['ability'][1][0] = 2;data['ability'][0][0] = 3
        n = len(meta['vocabulary']['abilities'])
        t = table(meta); t['secondary']['static'] = [False] * n; t['secondary']['synchronize'] = [False] * n
        t['secondary']['contact_status'] = [0, 0, 3, 2]; t['secondary']['effect_spore'] = [False] * n
        tackle = meta['vocabulary']['moves'].index('tackle'); t['secondary']['contact'][tackle] = True
        for seat in (0, 1):self.choose(data, meta, seat, 'tackle')
        plan = self.plan(data, meta, kernel_table=t)
        self.assertIsInstance(plan, c.ConsumerPlan, plan)
        self.assertEqual(len(self.cells(plan, 'draws.1.9')), 2)
        t['secondary']['contact_status'] = [0] * n
        self.assertEqual(len(self.cells(self.plan(data, meta, kernel_table=t), 'draws.1.9')), 1)

    def test_tier_d_multihit_contact_move_refuses(self):
        data, meta = fixture()
        t = table(meta); tackle = meta['vocabulary']['moves'].index('tackle')
        t['secondary']['contact'][tackle] = True
        t['damage_moves'] = {'hits': [1] * len(meta['vocabulary']['moves'])}
        self.assertIsInstance(self.plan(data, meta, kernel_table=t), c.ConsumerPlan)
        t['damage_moves']['hits'][tackle] = 2
        out = self.plan(data, meta, kernel_table=t)
        self.assertIsInstance(out, mapping.Refused)
        self.assertEqual(out.gaps[0].code, 'CONTACT_MULTIHIT')

    def test_caller_union_refines_shared_phazing_static_axis_without_multiplying_it(self):
        data, meta = fixture(); meta['vocabulary']['abilities'].append('static')
        data['ability'][1][0] = 2
        self.choose(data, meta, 0, 'sleeptalk')
        self.choose(data, meta, 0, 'tackle', 1)
        self.choose(data, meta, 0, 'roar', 2)
        t = table(meta); t['secondary']['static'][2] = True
        t['secondary']['contact'][meta['vocabulary']['moves'].index('tackle')] = True
        plan = self.plan(data, meta, actions=(0, 1), kernel_table=t)
        self.assertIsInstance(plan, c.ConsumerPlan, plan)
        self.assertEqual(len(self.cells(plan, 'phazing.0')), 60)
        self.assertEqual(sum(x.mass for x in self.cells(plan, 'phazing.0')), 1)
        t['secondary']['contact'][meta['vocabulary']['moves'].index('roar')] = True
        out = self.plan(data, meta, actions=(0, 1), kernel_table=t)
        self.assertIsInstance(out, mapping.Refused)
        self.assertEqual(out.gaps[0].code, 'CONTACT_PHAZING_OVERLAP')

    def test_stall_only_uses_admitted_denominators_and_one_shared_axis(self):
        data, meta = fixture()
        self.choose(data, meta, 0, "protect")
        data["protect_counter"][0][0] = 4
        plan = self.plan(data, meta)
        self.assertEqual([cell.mass for cell in self.cells(plan, "draws.0.8")], [Fraction(1, 4), Fraction(3, 4)])
        data["protect_counter"][0][0] = 3
        self.assertIsInstance(self.plan(data, meta), mapping.Refused)

    def test_literal_order_coordinate_mapping_and_commutativity_proofs(self):
        data, meta = fixture()
        data["status"][0][0] = 2
        data["status"][1][0] = 3
        data["volatile"][0][0] = data["volatile"][1][0] = 4
        plan = self.plan(data, meta)
        self.assertEqual(len(self.cells(plan, "draws.1.9")), 2)
        self.assertEqual(len(self.cells(plan, "draws.0.10")), 2)
        self.assertEqual(len(self.cells(plan, "draws.1.10")), 1)
        self.assertEqual(len(self.cells(plan, "draws.0.9")), 1)
        self.assertIn("own live holder", next(a for a in plan.axes if a.coordinate == "draws.0.9").inactive_reason)
        plan = self.plan(actions=(4, 4))
        self.assertEqual(len(self.cells(plan, "draws.0.11")), 2)
        self.assertEqual(len(self.cells(plan, "draws.1.10")), 1)

    def test_cap_precount_refuses_without_case_iteration_or_truncation(self):
        out = self.plan(cap=4607)
        self.assertIsInstance(out, mapping.Refused)
        self.assertEqual(out.gaps[0].code, "CHANCE_CARDINALITY_CAP")
        self.assertIn("required=4608", out.gaps[0].detail)
        self.assertEqual(self.plan(cap=0).gaps[0].code, "INVALID_EXPLICIT_CASE_CAP")

    def test_new_unsupported_successor_refuses_whole_slot_and_raw_is_retained(self):
        data, meta = fixture()
        plan = self.plan(data, meta)
        data["pending_residual"] = True
        data["queued_actor"] = 1
        out = plan.canonical_successor(data, None)
        self.assertIsInstance(out, mapping.Refused)
        self.assertIn("LIVE_SUSPENSION_INTERFACE", {g.code for g in out.gaps})
        self.assertTrue(out.raw_jax)

    # §6: the appended effect stream's consumers (transition.py:1158-1198, 2350-2357, 2643-2653, 2688-2709).
    def plan_live(self, data, meta, actions=(0, 0), *, kernel_table=None, cap=100_000_000, clean=()):
        """The input mapper refuses a live Yawn, Perish or partial-trap count (future_state.py:495-502). Bind the native
        input and actions on a copy without those counts, so the plan's own consumer closure, which reads the actual
        root, is what the test sees."""
        fields = dict(yawn_counter=nested((2, 6), 0), perish_counter=nested((2, 6), 0),
                      partial_trap_counter=nested((2, 6), 0), partial_trap_source=nested((2, 6), -1), **dict(clean))
        def strip(state):
            copy = deepcopy(state);copy.update(deepcopy(fields))
            return copy
        build, bind = mapping.native_input_from_jax, mapping.native_actions_from_jax   # the real ones, before patching
        with patch.object(c.mapping, "native_input_from_jax",
                          side_effect=lambda state, index, metadata: build(strip(state), index, metadata, module=FAKE)), \
             patch.object(c.mapping, "native_actions_from_jax",
                          side_effect=lambda state, index, acts, native, **kw: bind(strip(state), index, acts, native, **kw)):
            return c.plan_for_state(data, None, actions, table(meta) if kernel_table is None else kernel_table,
                meta, cap=cap)

    def effect_fixture(self, *moves):
        data, meta = fixture()
        meta['vocabulary']['moves'] += list(moves)
        return data, meta

    def effect_axes(self, plan):
        return {a.coordinate: len(self.cells(plan, a.coordinate)) for a in plan.axes
                if a.coordinate.startswith('effect.') and a.observations}

    def test_bonemerang_second_hit_enumerates_its_own_critical_and_damage_roll(self):
        data, meta = self.effect_fixture('bonemerang', 'slash')
        names = meta['vocabulary']['moves'];bone = names.index('bonemerang')
        self.choose(data, meta, 0, 'bonemerang')
        t = table(meta);t['power'][bone] = 50;t['accuracy'][bone] = 90
        single = self.plan(data, meta, actions=(0, 1), kernel_table=t)   # foe's unique Splash slot
        self.assertIsInstance(single, c.ConsumerPlan, single)
        self.assertEqual(self.effect_axes(single), {})                    # no multihit table: hit 2 never runs
        t['damage_moves'] = {'hits': [2 if n == 'bonemerang' else 1 for n in names]}
        plan = self.plan(data, meta, actions=(0, 1), kernel_table=t)
        self.assertIsInstance(plan, c.ConsumerPlan, plan)
        self.assertEqual(self.effect_axes(plan), {'effect.0.0': 2, 'effect.0.1': 16})
        self.assertEqual([x.mass for x in self.cells(plan, 'effect.0.0')], [Fraction(1, 16), Fraction(15, 16)])
        self.assertEqual({x.mass for x in self.cells(plan, 'effect.0.1')}, {Fraction(1, 16)})
        self.assertEqual(plan.cardinality, single.cardinality * 32)
        self.assertEqual(sum(case.mass for case in plan.bounded_cases()), 1)
        # A high-crit multihit move cuts its own critical roll below 2 (critical.is_critical); the table decides.
        t['damage_moves']['hits'][names.index('slash')] = 2
        t['critical'] = {'high': [n == 'slash' for n in names], 'armor': [False] * len(meta['vocabulary']['abilities'])}
        self.choose(data, meta, 0, 'slash')
        high = self.plan(data, meta, actions=(0, 1), kernel_table=t)
        self.assertEqual([x.members for x in self.cells(high, 'effect.0.0')], [(0, 1), tuple(range(2, 16))])
        # Only the attacker's own side: the foe's Splash reads no effect column.
        self.assertFalse(any(a.observations for a in high.axes if a.coordinate.startswith('effect.1.')))

    def test_stick_farfetchd_cuts_its_critical_roll_below_four(self):
        """Stick (critical.ratio 3, 1/4): the kernel table's stick / farfetchd columns decide; here they mark item 1 and
        species 1 (the fixture's own names do not matter to the plan). Ratio 4 (a high-crit move) plans on
        crit_third.0.1 (Gen 3 batch W18; formerly refused). Both planner copies (chance_consumers and phase_d_chance's
        plan_for_state)."""
        from gpu_engine import phase_d_chance
        for module in (c, phase_d_chance):
            with self.subTest(module=module.__name__), patch.object(self, 'module', module, create=True):
                self._stick_case()

    def _stick_case(self):
        def plan_with(data, meta, actions, kernel_table):
            construct = partial(mapping.native_input_from_jax, module=FAKE)
            with patch.object(self.module.mapping, "native_input_from_jax", side_effect=construct):
                return self.module.plan_for_state(data, None, actions, kernel_table, meta, cap=100_000_000)
        data, meta = self.effect_fixture('slash', 'bonemerang')
        names = meta['vocabulary']['moves']
        count = lambda key: len(meta['vocabulary'][key])
        t = table(meta);t['power'][names.index('slash')] = 70;t['power'][names.index('bonemerang')] = 50
        t['critical'] = {'high': [n == 'slash' for n in names], 'armor': [False] * count('abilities'),
                         'stick': [i == 1 for i in range(count('items'))], 'farfetchd': [i == 1 for i in range(count('species'))]}
        self.choose(data, meta, 0, 'tackle')
        members = lambda plan: [x.members for x in self.cells(plan, 'draws.0.4')]
        three, four = [(0,), (1,), tuple(range(2, 16))], [(0,), (1,), (2, 3), tuple(range(4, 16))]
        self.assertEqual(data['species'][0][data['active'][0]], 1)
        self.assertEqual(members(plan_with(data, meta, (0, 1), t)), three)   # no Stick held
        data['item'][0][data['active'][0]] = 1
        plan = plan_with(data, meta, (0, 1), t)
        self.assertEqual(members(plan), four)
        self.assertEqual([x.mass for x in self.cells(plan, 'draws.0.4')],
                         [Fraction(1, 16), Fraction(1, 16), Fraction(2, 16), Fraction(12, 16)])
        self.assertEqual(sum(case.mass for case in plan.bounded_cases()), 1)
        self.assertFalse(any(a.observations for a in plan.axes if a.coordinate == 'draws.1.4'))   # the foe's Splash
        # Without the table's Stick columns (a pre-Stick host table) nothing changes.
        legacy = deepcopy(t);del legacy['critical']['stick'], legacy['critical']['farfetchd']
        self.assertEqual(members(plan_with(data, meta, (0, 1), legacy)), three)
        # Another species holding Stick: unchanged. Gen 3 batch W18: the planner's species superset spans both seats'
        # participants (Transform makes the attacker the foe's species, _crit_ratios), so no Farfetch'd may sit on either
        # seat for this negative; the foe's active (species 1 in the fixture) is moved off Farfetch'd too.
        data['species'][0][data['active'][0]] = 2;data['species'][1][data['active'][1]] = 2
        self.assertEqual(members(plan_with(data, meta, (0, 1), t)), three)
        # A Farfetch'd facing a Stick-holding foe (a Trick may hand it over): the superset cut.
        data['species'][1][data['active'][1]] = 1
        data['species'][0][data['active'][0]] = 1;data['item'][0][data['active'][0]] = 0;data['item'][1][data['active'][1]] = 1
        self.assertEqual(members(plan_with(data, meta, (0, 1), t)), four)
        # A second hit (Bonemerang) cuts effect.0.0 below 4 too.
        data['item'][1][data['active'][1]] = 0;data['item'][0][data['active'][0]] = 1
        t['damage_moves'] = {'hits': [2 if n == 'bonemerang' else 1 for n in names]}
        self.choose(data, meta, 0, 'bonemerang')
        bone = plan_with(data, meta, (0, 1), t)
        self.assertEqual([x.members for x in self.cells(bone, 'effect.0.0')], [(0,), (1, 2, 3), tuple(range(4, 16))])
        self.assertEqual(members(bone), four)
        self.assertFalse(any(a.observations for a in bone.axes if a.coordinate.startswith('crit_third.')))
        # Stick on a high-crit move is critRatio 4 (1/3). Gen 3 batch W18 (replaces the former CRIT_RATIO_UNREPRESENTABLE
        # refusal): a plan. draws.0.4 keeps the ratio-2 cut (item 0 in the superset) and no ratio-4 [0,16) cut;
        # crit_third.0.1 is live with the crit_third == 0 cell (1/3); hit 2 and the foe's columns stay inactive.
        self.choose(data, meta, 0, 'slash')
        out = plan_with(data, meta, (0, 1), t)
        self.assertIsInstance(out, self.module.ConsumerPlan, out)
        self.assertEqual(members(out), three)
        self.assertEqual([x.members for x in self.cells(out, 'crit_third.0.1')], [(0,), (1, 2)])
        self.assertEqual([x.mass for x in self.cells(out, 'crit_third.0.1')], [Fraction(1, 3), Fraction(2, 3)])
        self.assertEqual(sum(case.mass for case in out.bounded_cases()), 1)
        self.assertEqual([a.coordinate for a in out.axes if a.coordinate.startswith('crit_third.') and a.observations],
                         ['crit_third.0.1'])

    def test_yawn_holder_at_one_enumerates_its_own_sides_duration(self):
        data, meta = self.effect_fixture()
        data['yawn_counter'][1][0] = 1
        plan = self.plan_live(data, meta, actions=(0, 1))
        self.assertIsInstance(plan, c.ConsumerPlan, plan)
        self.assertEqual(self.effect_axes(plan), {'effect.1.2': 4})       # the drowsy mon's side only
        self.assertEqual({x.mass for x in self.cells(plan, 'effect.1.2')}, {Fraction(1, 4)})
        self.assertEqual(sum(case.mass for case in plan.bounded_cases()), 1)
        data['yawn_counter'][1][0] = 2                                    # a fresh Yawn ends at the NEXT residual
        self.assertEqual(self.effect_axes(self.plan_live(data, meta, actions=(0, 1))), {})
        data['yawn_counter'][1][0] = 1;data['hp'][0][0] = 0;data['forced_switch'][0] = True   # a replacement runs no residual
        out = self.plan_live(data, meta, actions=(4, 1))
        self.assertIsInstance(out, c.ConsumerPlan, out)
        self.assertEqual(self.effect_axes(out), {})

    def test_wrap_pair_tie_needs_both_seats_trapped(self):
        data, meta = self.effect_fixture('wrap')
        wrap = meta['vocabulary']['moves'].index('wrap')
        t = table(meta);t['power'][wrap] = 15;t['accuracy'][wrap] = 85;t['effects']['wrap'][wrap] = True
        for side in (0, 1):self.choose(data, meta, side, 'wrap')
        plan = self.plan(data, meta, kernel_table=t)
        self.assertIsInstance(plan, c.ConsumerPlan, plan)
        self.assertEqual(self.effect_axes(plan), {'effect.0.3': 2})
        self.assertEqual({x.mass for x in self.cells(plan, 'effect.0.3')}, {Fraction(1, 2)})
        self.assertEqual(sum(case.mass for case in plan.bounded_cases()), 1)
        single = self.plan(data, meta, actions=(0, 1), kernel_table=t)    # only side 1 is trapped
        self.assertEqual(self.effect_axes(single), {})
        data['partial_trap_counter'][0][0] = 2;data['partial_trap_source'][0][0] = 0   # side 0 already held
        held = self.plan_live(data, meta, actions=(0, 1), kernel_table=t)
        self.assertIsInstance(held, c.ConsumerPlan, held)
        self.assertEqual(self.effect_axes(held), {'effect.0.3': 2})

    def test_perish_pair_tie_after_perish_song_or_two_counts(self):
        data, meta = self.effect_fixture('perishsong')
        song = meta['vocabulary']['moves'].index('perishsong')
        t = table(meta);t['effects']['perishsong'][song] = True;t['always_hit'][song] = True
        self.choose(data, meta, 0, 'perishsong')
        plan = self.plan(data, meta, actions=(0, 1), kernel_table=t)
        self.assertIsInstance(plan, c.ConsumerPlan, plan)
        self.assertEqual(self.effect_axes(plan), {'effect.1.3': 2})
        self.assertEqual(sum(case.mass for case in plan.bounded_cases()), 1)
        data, meta = self.effect_fixture('perishsong')
        data['perish_counter'][0][0] = 3
        self.assertEqual(self.effect_axes(self.plan_live(data, meta, actions=(1, 1), kernel_table=t)), {})
        data['perish_counter'][1][0] = 2
        both = self.plan_live(data, meta, actions=(1, 1), kernel_table=t)
        self.assertIsInstance(both, c.ConsumerPlan, both)
        self.assertEqual(self.effect_axes(both), {'effect.1.3': 2})

    def test_a_suspended_root_never_enumerates_fresh_effect_coordinates(self):
        data, meta = fixture()
        data['pending_residual'] = True
        self.assertIn('LIVE_SUSPENSION_INTERFACE', {g.code for g in self.plan(data, meta).gaps})   # the mapper, first
        out = self.plan_live(data, meta, clean={'pending_residual': False})
        self.assertIsInstance(out, mapping.Refused)
        self.assertEqual(out.gaps[0].code, 'SUSPENDED_ROOT_SAVED_BLOCKS')

    def test_pr2_entry_ties_and_voluntary_switch_declarations_in_both_planners(self):
        """PR 2 switch-in rework chance declarations across both chance_consumers and phase_d_chance:
        - entry_ties.0 is active (Observation('identity'), 2 cells) on a non-resuming double voluntary switch with
          entry table (the ordinary run-switch use in transition.py, whose ord_coin takes entry_ties[:,0] for the second
          runSwitch, and the runSwitchIdx===1 branch of chance_hooks.cjs), and inactive on single switch, move+move,
          forced replacement, or without an entry table;
        - entry_ties.1 stays inactive on a non-resuming drag (Roar/Whirlwind, direct or Sleep Talk-called), with
          the explicit simulator-only / single-entrant White Herb commutativity reason (the fromDrag branch of
          chance_hooks.cjs), distinct from the non-phazing inactive reason;
        - draws.1.10 stays inactive on a non-resuming single or double voluntary switch with entry table (single
          entrant; the transition.py selector and run-switch use, and the chance_hooks.cjs lines the reason cites), and
          remains active on a forced double replacement.
        Wave-1 integration: every transition.py and chance_hooks.cjs citation in these reasons is production text, not a
        source anchor, and its line numbers move whenever those files grow (transition.py:992 went stale that way). So
        no line number is hard-coded here: whatever lines a reason cites are read from the cited file and must hold
        the cited construct.
        """
        import re
        import sys
        from pathlib import Path
        from gpu_engine import phase_d_chance

        def cited(reason, source, planner):
            """[((lo, hi), the cited lines joined with spaces removed)] for every `source:lo[-hi]` in the reason, read
            from the file next to the planner module."""
            lines = Path(planner.__file__).with_name(source).read_text(encoding='utf-8').splitlines()
            spans = []
            for m in re.finditer(re.escape(source) + r':(\d+)(?:-(\d+))?', reason):
                lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
                self.assertTrue(1 <= lo <= hi <= len(lines), (source, lo, hi))
                spans.append(((lo, hi), ''.join(lines[lo - 1:hi]).replace(' ', '')))
            return spans

        # transition.py:967 / :1088-1092 at the wave-1 head, as constructs (spaces removed), never as numbers.
        selector = 'entry_coin=jnp.where(resuming,entry_ties[:,1],draws[:,1,10])'
        run_switch = ('ord_entering=', 'ord_coin=jnp.where(ord_ran,entry_ties[:,0],entry_coin)', '_run_switch_phase(',
                      'tie_coin=ord_coin')

        def assert_draws_1_10_reason(reason, planner):
            """The first runSwitch coin: exactly two transition.py citations, the one-line selector reading draws[:,1,10]
            when not resuming, then the ordinary run-switch use that passes it as the tie coin."""
            spans = cited(reason, 'transition.py', planner)
            self.assertEqual(len(spans), 2, reason)
            (lo, hi), line = spans[0]
            self.assertEqual(lo, hi, reason)
            self.assertIn(selector, line, (lo, hi))
            span = spans[1][1]
            for construct in run_switch:
                self.assertIn(construct, span, (spans[1][0], construct))

        def assert_entry_ties_0_reason(reason, planner):
            """The second runSwitch coin: one transition.py citation holding the run-switch use (ord_coin takes
            entry_ties[:,0] once ord_ran), and the runSwitchIdx===1 chance_hooks.cjs branch reading c.entry_ties[0]."""
            spans = cited(reason, 'transition.py', planner)
            self.assertEqual(len(spans), 1, reason)
            for construct in run_switch:
                self.assertIn(construct, spans[0][1], (spans[0][0], construct))
            hooks = cited(reason, 'chance_hooks.cjs', planner)
            self.assertEqual(len(hooks), 1, reason)
            self.assertIn('runSwitchIdx===1', hooks[0][1], hooks[0][0])
            self.assertIn('c.entry_ties[0]', hooks[0][1], hooks[0][0])
            self.assertNotIn('fromDrag', hooks[0][1], hooks[0][0])

        for planner in (c, phase_d_chance):
            with self.subTest(planner=planner.__name__), patch.object(sys.modules[__name__], 'c', planner):
                data, meta = fixture()
                t = table(meta)
                t['entry'] = {'trace': [False] * len(meta['vocabulary']['abilities']),
                              'weather_ability': [0] * len(meta['vocabulary']['abilities'])}
                # 1. Double voluntary switch with entry table -> entry_ties.0 active (2 cells), draws.1.10 inactive with true reason.
                dbl = self.plan(data, meta, actions=(4, 4), kernel_table=t)
                self.assertIsInstance(dbl, planner.ConsumerPlan, dbl)
                self.assertEqual([x.mass for x in self.cells(dbl, 'entry_ties.0')], [Fraction(1, 2), Fraction(1, 2)])
                self.assertEqual(len(self.cells(dbl, 'draws.1.10')), 1)
                d110 = next(a for a in dbl.axes if a.coordinate == 'draws.1.10')
                assert_draws_1_10_reason(d110.inactive_reason, planner)
                assert_entry_ties_0_reason(planner.CONSUMERS['entry_ties.0'][0], planner)
                # Wave-1 integration: the reason's chance_hooks.cjs citation is production text, not a source anchor,
                # and its line numbers move whenever chance_hooks.cjs grows. Do not hard-code them: whatever lines the
                # reason cites must be the voluntary runSwitch entry-tie branch that reads draws[1][10], never the
                # drag branch. (Read through the `cited` helper: this block once rebound the name `cited` to a re.Match,
                # which shadowed the helper for every later call in this method and in the second planner's subtest.)
                d110_hooks = cited(d110.inactive_reason, 'chance_hooks.cjs', planner)
                self.assertEqual(len(d110_hooks), 1, d110.inactive_reason)
                (lo, hi), span = d110_hooks[0]
                self.assertIn('runSwitchIdx===0', span, (lo, hi))
                self.assertIn('c.draws[1][10]', span, (lo, hi))
                self.assertNotIn('fromDrag', span, (lo, hi))
                self.assertEqual(sum(case.mass for case in dbl.bounded_cases()), 1)
                # Without entry table -> entry_ties.0 inactive.
                no_entry = self.plan(data, meta, actions=(4, 4), kernel_table=table(meta))
                self.assertIsInstance(no_entry, planner.ConsumerPlan, no_entry)
                self.assertEqual(len(self.cells(no_entry, 'entry_ties.0')), 1)
                # Single voluntary switch with entry table -> entry_ties.0 inactive, draws.1.10 inactive with updated reason.
                single = self.plan(data, meta, actions=(4, 1), kernel_table=t)
                self.assertIsInstance(single, planner.ConsumerPlan, single)
                self.assertEqual(len(self.cells(single, 'entry_ties.0')), 1)
                self.assertEqual(len(self.cells(single, 'draws.1.10')), 1)
                assert_draws_1_10_reason(next(a for a in single.axes if a.coordinate == 'draws.1.10').inactive_reason, planner)
                assert_entry_ties_0_reason(next(a for a in single.axes if a.coordinate == 'entry_ties.0').inactive_reason, planner)
                # Move + move -> entry_ties.0 inactive; entry_ties.1 has non-phazing reason.
                plain = self.plan(data, meta, actions=(1, 1), kernel_table=t)
                self.assertIsInstance(plain, planner.ConsumerPlan, plain)
                self.assertEqual(len(self.cells(plain, 'entry_ties.0')), 1)
                self.assertEqual(len(self.cells(plain, 'entry_ties.1')), 1)
                plain_et1 = next(a for a in plain.axes if a.coordinate == 'entry_ties.1').inactive_reason
                self.assertIn('no phazing move', plain_et1)
                # Forced double replacement with entry table -> draws.1.10 active (2 cells), entry_ties.0 inactive.
                rep_data = deepcopy(data)
                for s in (0, 1):
                    rep_data['hp'][s][0] = 0
                    rep_data['forced_switch'][s] = True
                rep = self.plan(rep_data, meta, actions=(4, 4), kernel_table=t)
                self.assertIsInstance(rep, planner.ConsumerPlan, rep)
                self.assertEqual(len(self.cells(rep, 'draws.1.10')), 2)
                self.assertEqual(len(self.cells(rep, 'entry_ties.0')), 1)
                # 2. Non-resuming drag (direct Roar and Sleep Talk -> Roar) -> entry_ties.1 stays inactive with drag reason.
                for setup in ('direct', 'sleeptalk'):
                    drag_data = deepcopy(data)
                    if setup == 'direct':
                        self.choose(drag_data, meta, 0, 'roar')
                    else:
                        self.choose(drag_data, meta, 0, 'sleeptalk')
                        self.choose(drag_data, meta, 0, 'roar', slot=1)
                    drag = self.plan(drag_data, meta, actions=(0, 1), kernel_table=t)
                    self.assertIsInstance(drag, planner.ConsumerPlan, drag)
                    self.assertEqual(len(self.cells(drag, 'entry_ties.1')), 1)
                    drag_et1 = next(a for a in drag.axes if a.coordinate == 'entry_ties.1').inactive_reason
                    # The drag branch, resolved from chance_hooks.cjs (it was hard-coded as :473-474, stale since the
                    # branch moved; production cites the live lines): the fromDrag branch taking drag_entry_tie from
                    # entry_ties[1] when not resuming.
                    drag_hooks = cited(drag_et1, 'chance_hooks.cjs', planner)
                    self.assertEqual(len(drag_hooks), 1, drag_et1)
                    for construct in ('if(fromDrag)', "'drag_entry_tie'", 'c.entry_ties[1]'):
                        self.assertIn(construct, drag_hooks[0][1], (drag_hooks[0][0], construct))
                    self.assertNotIn('runSwitchIdx', drag_hooks[0][1], drag_hooks[0][0])
                    self.assertIn('White Herb commutes', drag_et1)
                    self.assertNotEqual(drag_et1, plain_et1)

    def test_source_changes_are_not_grandfathered_by_prior_review(self):
        with patch.dict(c.SOURCE_PINS, {"transition.py": "not-the-reviewed-source"}):
            out = self.plan()
        self.assertEqual(out.gaps[0].code, "CONSUMER_SOURCE_DRIFT")


if __name__ == "__main__":
    unittest.main()
