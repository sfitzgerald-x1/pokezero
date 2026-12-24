"""Authored causal-role comparisons, not real-pool coverage or admission."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest
from unittest import mock

from tests.native_oracle_revision_helper import (
    assert_native_oracle_refused,
    native_oracle_matches_engine,
)


AVAILABLE=all(importlib.util.find_spec(name) for name in ('jax','numpy','poke_engine','pokezero_search'))
if AVAILABLE:
    import pokezero_search
    AVAILABLE=bool(getattr(pokezero_search,'CONDITIONED_ORACLE_ENABLED',False))


@unittest.skipUnless(AVAILABLE,'requires isolated conditioned-oracle native bindings and JAX')
class ConditionedRoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        import poke_engine
        from gpu_engine import future_state as f,transition as t,baton,entry,items,secondary
        from gpu_engine.state import empty_state
        spec=importlib.util.spec_from_file_location('resume_fixtures',
            Path(__file__).with_name('test_conditioned_native_resume.py'))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.ConditionedResumeTests.setUpClass()
        cls.fixtures=module.ConditionedResumeTests
        cls.abilities=['swarm','insomnia','synchronize','innerfocus','speedboost','wonderguard',
            'voltabsorb','cutecharm','pressure','runaway','pickup','soundproof','shielddust',
            'intimidate','levitate','naturalcure','plus','earlybird','minus']
        cls.meta=deepcopy(cls.fixtures.meta)
        cls.meta['vocabulary']['abilities']=['_none','static',*cls.abilities,'trace','effectspore']
        cls.meta['vocabulary']['items']=['_none','leftovers','lumberry','choiceband','stick']
        cls.table=cls.fixtures.table._replace(baton=baton.from_metadata(cls.meta),
            entry=entry.from_metadata(cls.meta),items=items.from_metadata(cls.meta),
            secondary=secondary.from_metadata(cls.meta))
        cls.jax,cls.j,cls.engine,cls.f,cls.t=jax,j,poke_engine,f,t
        cls.empty=staticmethod(empty_state);cls.step=staticmethod(jax.jit(t.step_with_chance))

    def setup_case(self,replacing,ability,item,queued_move,*,poison_carrier=False,trace_base=False,copied_ability=None,inert_bench=True):
        from gpu_engine import conditioned_future as c
        helper=self.fixtures('test_full_successors_both_seats_saved_secondary_and_no_redraw')
        _,_,certificate,_,chance=helper.fixture(replacing,99,queued_move=queued_move,poison=False,static_at=1)
        base=self.empty(1)
        state=base._replace(**{k:self.j.asarray([v],dtype=getattr(base,k).dtype)
            for k,v in dict(certificate.input_fields).items()})
        ability_id=self.meta['vocabulary']['abilities'].index(ability)
        state=state._replace(ability=state.ability.at[:,replacing,0].set(ability_id),
            item=state.item.at[:,replacing,0].set(self.meta['vocabulary']['items'].index(item)),
            gender=self.j.ones((1,2,6),self.j.int32).at[:,1,:].set(2))
        if poison_carrier:state=state._replace(status=state.status.at[:,replacing,0].set(3))
        # Both parties retain a reached-unsafe ability/item on an untouched
        # bench Pokemon. Full successor comparison must retain it without hooks.
        if inert_bench:
            state=state._replace(ability=state.ability.at[:,:,2].set(self.meta['vocabulary']['abilities'].index('effectspore')),
                item=state.item.at[:,:,2].set(self.meta['vocabulary']['items'].index('choiceband')))
        state=state._replace(base_ability=state.ability)
        original=self.f.native_input_from_jax(state,0,self.meta,module=self.engine)
        self.assertIsInstance(original,self.f.NativeInput,original)
        if trace_base or copied_ability is not None:
            current=1 if copied_ability is None else self.meta['vocabulary']['abilities'].index(copied_ability)
            state=state._replace(ability=state.ability.at[:,replacing,0].set(current))
            original=self.f._native_input_from_data(self.f._sample(state,0),self.meta,module=self.engine,
                original_static=original.certificate.static_native,
                original_genders=dict(original.certificate.input_fields)['gender'])
            self.assertIsInstance(original,self.f.NativeInput,original)
        actions=self.j.zeros((1,2),self.j.int32)
        paused=self.step(state,actions,self.table,chance).state
        branches=self.engine.generate_instructions(original.state,
            'batonpass' if replacing==0 else queued_move,
            queued_move if replacing==0 else 'batonpass')
        self.assertEqual(len(branches),1)
        native_paused=original.state.apply_instructions(branches[0])
        bound=c.suspended_input_from_jax(paused,0,self.meta,certificate=original.certificate,module=self.engine)
        if not native_oracle_matches_engine():
            assert_native_oracle_refused(self,bound)
            return paused,original.certificate
        self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
        # Independently generated native suspension and JAX suspension retain
        # the same complete represented physical/carry key before resumption.
        # The JAX-only saved effect block (fidelity R) joins the key; the native side takes the bound input's.
        # W03b F1: the state is suspended, so the fifth (required) saved random_power copy is the bound input's.
        # W13 binding (wave-1 integration): the required keyword-only saved residual_ties bank is likewise the ORIGINAL
        # BOUND input's (never a fresh draw, a zero default or another root's bank). The version-1 native wire is
        # unchanged: the bank is JAX-only and joins the key here, exactly like the random_power copy.
        # W05 (wave-2 refit on K, VERDICT-W05-DESIGN Q3): the required keyword-only saved multihit bank, after
        # saved_residual_ties, is likewise the ORIGINAL BOUND input's; the version-1 native wire is still unchanged.
        native_physical=self.f._canonical_native_future(native_paused,original.certificate,boundary='suspended')
        saved_ties=c._saved_residual_ties(dict(bound.raw_jax))
        saved_multihit=c._saved_multihit(dict(bound.raw_jax))
        # W08..W27: the required keyword-only saved copies and persistent last_item.
        saved_delayed=c._saved_delayed_accuracy(dict(bound.raw_jax))
        saved_fatigue=c._saved_lock_fatigue(dict(bound.raw_jax))
        saved_pick=c._saved_item_pick(dict(bound.raw_jax))
        w21=dict(saved_quick_claw=c._saved_quick_claw(dict(bound.raw_jax)),
            saved_held_extra=c._saved_held_extra(dict(bound.raw_jax)))
        saved_third=c._saved_crit_third(dict(bound.raw_jax))
        last_item=c._last_item(dict(bound.raw_jax))
        saved_conversion=c._saved_conversion_type(dict(bound.raw_jax))
        saved_bounce=c._saved_bounce_accuracy(dict(bound.raw_jax))
        native_key=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
            saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
            saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion,
            saved_bounce_accuracy=saved_bounce)
        jax_key=c.canonical_resumed_jax(paused,0,self.meta,native_input=bound)
        self.assertNotIsInstance(native_key,self.f.Refused,native_key)
        self.assertNotIsInstance(jax_key,self.f.Refused,jax_key)
        self.assertEqual(native_key.key,jax_key.key)
        # Omission / substitution negatives: the reconstruction without the bank fails loudly, and a different (valid)
        # bank keys a different suspended future, so the equality above depends on the original bound bank.
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)))
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=(1-saved_ties[0],*saved_ties[1:]),
            saved_multihit=saved_multihit,saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,
            saved_item_pick=saved_pick,**w21,saved_crit_third=saved_third,last_item=last_item,
            saved_conversion_type=saved_conversion,saved_bounce_accuracy=saved_bounce)
        self.assertNotEqual(mutated.key,jax_key.key)
        # W05 only: omitting just the multihit bank fails loudly, and changing one cell of it (seat 1, column 19, bound 4)
        # keys a different suspended future, so the equality above also depends on the original bound multihit bank.
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,
                saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
                saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion,
                saved_bounce_accuracy=saved_bounce)
        cells=[list(row) for row in saved_multihit];cells[1][19]=(cells[1][19]+1)%4
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=tuple(map(tuple,cells)),
            saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
            saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion,
            saved_bounce_accuracy=saved_bounce)
        self.assertNotEqual(mutated.key,jax_key.key)
        # W27 only: the same two negatives for the bounce_accuracy bank (seat 1, bound 100).
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
                saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
                saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion)
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
            saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
            saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion,
            saved_bounce_accuracy=(saved_bounce[0],(saved_bounce[1]+1)%100))
        self.assertNotEqual(mutated.key,jax_key.key)
        # W26 only: the same two negatives for the conversion_type bank (seat 1, bound 12252240).
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
                saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
                saved_crit_third=saved_third,last_item=last_item)
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
            saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
            saved_crit_third=saved_third,last_item=last_item,
            saved_conversion_type=(saved_conversion[0],(saved_conversion[1]+1)%12252240))
        self.assertNotEqual(mutated.key,jax_key.key)
        # W18 only: omitting just the crit_third bank fails loudly, and changing one cell of it (seat 1, hit 6, bound 3)
        # keys a different suspended future.
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
                saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
                last_item=last_item,saved_conversion_type=saved_conversion)
        cells=[list(row) for row in saved_third];cells[1][5]=(cells[1][5]+1)%3
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
            saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
            saved_crit_third=tuple(map(tuple,cells)),last_item=last_item,saved_conversion_type=saved_conversion)
        self.assertNotEqual(mutated.key,jax_key.key)
        # W24 only: omitting last_item fails loudly, and a different last_item keys a different suspended future.
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
                saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
                saved_crit_third=saved_third,saved_conversion_type=saved_conversion)
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
            saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,
            saved_crit_third=saved_third,last_item=(last_item[0]+1,last_item[1]),saved_conversion_type=saved_conversion)
        self.assertNotEqual(mutated.key,jax_key.key)
        # W08, W06 and W19: omitting any one fails loudly, and changing any one keys a different future.
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
                saved_lock_fatigue=saved_fatigue,saved_item_pick=saved_pick,**w21,saved_crit_third=saved_third,
                last_item=last_item,saved_conversion_type=saved_conversion)
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
                saved_delayed_accuracy=saved_delayed,saved_item_pick=saved_pick,**w21,saved_crit_third=saved_third,
                last_item=last_item,saved_conversion_type=saved_conversion)
        with self.assertRaises(TypeError):
            c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
                c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
                saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,**w21,saved_crit_third=saved_third,
                last_item=last_item,saved_conversion_type=saved_conversion)
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
            saved_delayed_accuracy=(saved_delayed[0],(saved_delayed[1]+1)%100),saved_lock_fatigue=saved_fatigue,
            saved_item_pick=saved_pick,**w21,saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion)
        self.assertNotEqual(mutated.key,jax_key.key)
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
            saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=((saved_fatigue[0]+1)%4,*saved_fatigue[1:]),
            saved_item_pick=saved_pick,**w21,saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion)
        self.assertNotEqual(mutated.key,jax_key.key)
        mutated=c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),c._saved_cure(dict(bound.raw_jax)),
            c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,saved_multihit=saved_multihit,
            saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,
            saved_item_pick=(saved_pick[0],(saved_pick[1]+1)%60),**w21,saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion)
        self.assertNotEqual(mutated.key,jax_key.key)
        # W21 only: each of its two keywords is required on its own, and changing either keys a different future.
        key=lambda **changed:c._complete_key(native_physical,bound.capsule,c._saved_block(dict(bound.raw_jax)),
            c._saved_cure(dict(bound.raw_jax)),c._saved_random_power(dict(bound.raw_jax)),saved_residual_ties=saved_ties,
            saved_multihit=saved_multihit,saved_delayed_accuracy=saved_delayed,saved_lock_fatigue=saved_fatigue,
            saved_item_pick=saved_pick,saved_crit_third=saved_third,last_item=last_item,saved_conversion_type=saved_conversion,**changed)
        for missing in w21:
            with self.assertRaises(TypeError):key(**{k:v for k,v in w21.items() if k!=missing})
        cells=[list(row) for row in w21['saved_held_extra']];cells[1][5]=(cells[1][5]+1)%100
        self.assertNotEqual(key(**{**w21,'saved_held_extra':tuple(map(tuple,cells))}).key,jax_key.key)
        self.assertNotEqual(key(**{**w21,'saved_quick_claw':(w21['saved_quick_claw']+2)%5}).key,jax_key.key)
        return paused,original.certificate

    def compare(self,state,certificate,replacing,action=4):
        from gpu_engine.conditional_law import plan_for_suspension,ConditionalConsumerPlan
        from gpu_engine.fidelity_panel import JaxCaseExecutor,compare_slot
        actions=(action,0) if replacing==0 else (0,action)
        if not native_oracle_matches_engine():
            with mock.patch('gpu_engine.conditioned_future.native_successors',
                    side_effect=AssertionError('native_successors reached after revision refusal')), \
                 mock.patch('gpu_engine.fidelity_panel.compare_slot',
                    side_effect=AssertionError('compare_slot reached after revision refusal')):
                plan=plan_for_suspension(state,0,actions,self.table,self.meta,certificate=certificate,cap=4)
            assert_native_oracle_refused(self,plan)
            return plan
        plan=plan_for_suspension(state,0,actions,self.table,self.meta,certificate=certificate,cap=4)
        self.assertIsInstance(plan,ConditionalConsumerPlan,plan)
        return compare_slot(plan,JaxCaseExecutor(state,actions,self.table,plan,batch_size=4),
            plan.native_results,batch_size=4,mass_tolerance=1e-5,probability_tolerance=1e-5)

    def test_actual_carrier_roles_and_inert_benches_match_full_successors(self):
        items=('leftovers','lumberry','choiceband')
        for side in (0,1):
            for move in ('thunderbolt','bodyslam'):
                for i,ability in enumerate(self.abilities):
                    with self.subTest(side=side,move=move,ability=ability,item=items[i%3]):
                        state,certificate=self.setup_case(side,ability,items[i%3],move)
                        result=self.compare(state,certificate,side)
                        if native_oracle_matches_engine():
                            self.assertEqual(result['status'],'AGREE',result)

    def test_natural_cure_departure_preserves_full_status_and_carry(self):
        for side in (0,1):
            for move in ('thunderbolt','bodyslam'):
                state,certificate=self.setup_case(side,'naturalcure','choiceband',move,poison_carrier=True)
                result=self.compare(state,certificate,side)
                if native_oracle_matches_engine():
                    self.assertEqual(result['status'],'AGREE',result)

    def test_original_trace_departure_matches_full_law(self):
        for side in (0,1):
            state,certificate=self.setup_case(side,'trace','leftovers','thunderbolt',trace_base=True)
            result=self.compare(state,certificate,side)
            if native_oracle_matches_engine():
                self.assertEqual(result['status'],'AGREE',result)

    def test_copied_natural_cure_and_original_natural_cure_are_asymmetric_full_laws(self):
        for side in (0,1):
            for original,current,expected_status in (('trace','naturalcure',0),('naturalcure','static',3)):
                state,certificate=self.setup_case(side,original,'leftovers','thunderbolt',
                    poison_carrier=True,copied_ability=current)
                result=self.compare(state,certificate,side)
                if native_oracle_matches_engine():
                    self.assertEqual(result['status'],'AGREE',result)
                chance=self.t.ChanceInputs(draws=self.j.zeros((1,2,12),self.j.int32),phazing=self.j.zeros((1,2),self.j.int32),
                    secondary=self.j.zeros((1,2),self.j.int32),sleep_talk=self.j.zeros((1,2),self.j.int32),
                    entry_ties=self.j.array([[0,1]]),initial_tie=self.j.array([0]))
                actions=self.j.array([[4,0] if side==0 else [0,4]])
                after=self.step(state,actions,self.table,chance).state
                self.assertEqual(int(after.status[0,side,0]),expected_status)
                self.assertEqual(int(after.ability[0,side,0]),self.meta['vocabulary']['abilities'].index(original))
                self.assertTrue(bool(self.j.array_equal(after.base_ability,state.base_ability)))

    def test_trace_originals_survive_hazard_ko_and_following_replacement_laws(self):
        for side in (0,1):
            state,certificate=self.setup_case(side,'trace','leftovers','thunderbolt',
                trace_base=True,inert_bench=False)
            state=state._replace(spikes=state.spikes.at[:,side].set(1),
                hp=state.hp.at[:,side,1].set(125))
            first=self.compare(state,certificate,side)
            if native_oracle_matches_engine():
                self.assertEqual(first['status'],'AGREE',first)
            chance=self.t.ChanceInputs(draws=self.j.zeros((1,2,12),self.j.int32),phazing=self.j.zeros((1,2),self.j.int32),
                secondary=self.j.zeros((1,2),self.j.int32),sleep_talk=self.j.zeros((1,2),self.j.int32),
                entry_ties=self.j.array([[0,1]]),initial_tie=self.j.array([0]))
            actions=self.j.array([[4,0] if side==0 else [0,4]])
            paused=self.step(state,actions,self.table,chance).state
            self.assertTrue(bool(paused.pending_residual[0]))
            self.assertEqual(int(paused.ability[0,side,0]),self.meta['vocabulary']['abilities'].index('trace'))
            self.assertTrue(bool(self.j.array_equal(paused.base_ability,state.base_ability)))
            second=self.compare(paused,certificate,side,action=5)
            if native_oracle_matches_engine():
                self.assertEqual(second['status'],'AGREE',second)

    def test_unrepresented_stick_is_a_named_construction_refusal(self):
        helper=self.fixtures('test_full_successors_both_seats_saved_secondary_and_no_redraw')
        _,_,certificate,_,_=helper.fixture(0,99,poison=False)
        base=self.empty(1)
        state=base._replace(**{k:self.j.asarray([v],dtype=getattr(base,k).dtype)
            for k,v in dict(certificate.input_fields).items()})
        state=state._replace(item=state.item.at[:,0,0].set(self.meta['vocabulary']['items'].index('stick')))
        value=self.f.native_input_from_jax(state,0,self.meta,module=self.engine)
        self.assertIsInstance(value,self.f.Refused,value)
        self.assertTrue({gap.code for gap in value.gaps}&{'CONSTRUCTION_FAILED','CONSTRUCTION_NOT_LOSSLESS'})
        self.assertEqual(dict(value.raw_jax)['item'][0][0],self.meta['vocabulary']['items'].index('stick'))


if __name__=='__main__':unittest.main()
