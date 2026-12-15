"""Authored faint-replacement carry laws; no scientific roster replay."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest import mock

from tests.native_oracle_revision_helper import (
    assert_native_oracle_refused,
    native_oracle_matches_engine,
)

AVAILABLE = all(importlib.util.find_spec(n) for n in ('jax', 'poke_engine', 'pokezero_search'))
if AVAILABLE:
    import pokezero_search
    AVAILABLE = bool(getattr(pokezero_search, 'CONDITIONED_ORACLE_ENABLED', False))

RECORDINGS_PATH = Path(__file__).with_name('fixtures') / 'faint_replacement_recordings.json'


def _recorded_faint_rows():
    from pokezero import replay_rules as rr
    bundle = json.loads(RECORDINGS_PATH.read_text())
    rev = rr.ENGINE_REVISION
    entry = bundle['revisions'][rev]
    if entry.get('showdown_head') != rev:
        raise ValueError(f'fixture head mismatch for {rev}')
    return {(r['hazardSide'], r['layers'], r['terminal'], r['late']): r for r in entry['rows']}


def _recorded_queues(queue):
    target = [-1, -1]
    run_switch = [False, False]
    for item in queue:
        if item['choice'] == 'instaswitch':
            target[item['side']] = item['targetSlot']
        elif item['choice'] == 'runSwitch':
            run_switch[item['side']] = True
    return target, run_switch


@unittest.skipUnless(AVAILABLE, 'requires isolated conditioned native bindings and JAX')
class FaintReplacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_conditioned_native_resume import ConditionedResumeTests
        ConditionedResumeTests.setUpClass.__func__(cls)
        cls.recorded_rows = _recorded_faint_rows()

    def fixture(self, requested, *, hazard_side=None, layers=0, terminal=False,late=False):
        j=self.j
        s=self.empty(1,seed=315)._replace(hp=j.full((1,2,6),1000),
            max_hp=j.full((1,2,6),1000),stats=j.full((1,2,6,6),200).at[...,0].set(1000),
            species=j.ones((1,2,6),j.int32),level=j.full((1,2,6),100),
            types=j.zeros((1,2,6,2),j.int32).at[...,0].set(1),
            base_types=j.zeros((1,2,6,2),j.int32).at[...,0].set(1),
            moves=j.full((1,2,6,4),3),pp=j.full((1,2,6,4),10),done=j.array([False]))
        s=s._replace(stats=s.stats.at[:,0,:,5].set(301).at[:,1,:,5].set(101),
            hp=s.hp.at[:,:,1].set(800),item=s.item.at[:,:,1].set(1),
            status=s.status.at[:,:,1].set(3),base_ability=s.ability)
        original=self.f.native_input_from_jax(s,0,self.meta,module=self.engine)
        self.assertIsInstance(original,self.f.NativeInput,original)
        draws=j.zeros((1,2,12),j.int32).at[:,:,4].set(15).at[:,:,5].set(7)
        chance=self.t.ChanceInputs(draws,j.array([[13,47]]),j.array([[9,99]]),
            j.array([[3,59]]),j.array([[0,1]]),j.array([0]))
        s=s._replace(hp=s.hp.at[:,list(requested),0].set(0),
            forced_switch=j.array([[side in requested for side in (0,1)]]),
            pending_residual=j.array([True]),turn=j.array([4]),residual_draws=draws,
            phazing_draws=chance.phazing,secondary_draws=chance.secondary,
            sleep_talk_draws=chance.sleep_talk)
        if hazard_side is not None:
            damage=(0,125,166,250)[layers]
            s=s._replace(spikes=s.spikes.at[:,hazard_side].set(layers),
                hp=s.hp.at[:,hazard_side,1].set(damage),
                stats=s.stats.at[:,hazard_side,1,5].set(401)
                    .at[:,1-hazard_side,1,5].set(201),
                item=s.item.at[:,hazard_side,1].set(0))
            if late:
                s=s._replace(spikes=s.spikes.at[:,1-hazard_side].set(layers),
                    stats=s.stats.at[:,hazard_side,1,5].set(201)
                        .at[:,1-hazard_side,1,5].set(401))
            if terminal:s=s._replace(hp=s.hp.at[:,hazard_side,2:].set(0))
        return s,original.certificate,chance

    def compare(self,state,certificate,actions):
        from gpu_engine import conditioned_future as cf,conditional_law as law
        from gpu_engine.fidelity_panel import compare_slot,JaxCaseExecutor
        bound=cf.suspended_input_from_jax(state,0,self.meta,certificate=certificate,module=self.engine)
        if not native_oracle_matches_engine():
            assert_native_oracle_refused(self,bound)
            with mock.patch.object(cf,'native_successors',
                    side_effect=AssertionError('native_successors reached after revision refusal')), \
                 mock.patch('gpu_engine.fidelity_panel.compare_slot',
                    side_effect=AssertionError('compare_slot reached after revision refusal')):
                plan=law.plan_for_suspension(state,0,actions,self.table,self.meta,certificate=certificate,cap=4)
            assert_native_oracle_refused(self,plan)
            return bound,plan
        self.assertIsInstance(bound,cf.SuspendedNativeInput,bound)
        plan=law.plan_for_suspension(state,0,actions,self.table,self.meta,certificate=certificate,cap=4)
        self.assertIsInstance(plan,law.ConditionalConsumerPlan,plan)
        result=compare_slot(plan,JaxCaseExecutor(state,actions,self.table,plan,batch_size=4),
            plan.native_results,batch_size=4,mass_tolerance=1e-6,probability_tolerance=1e-6)
        self.assertEqual(result['status'],'AGREE',result)
        return bound,plan

    def _assert_queued_step_refused(self,state,certificate,actions):
        from gpu_engine import conditioned_future as cf,conditional_law as law
        from gpu_engine.fidelity_panel import compare_slot,JaxCaseExecutor
        bound=cf.suspended_input_from_jax(state,0,self.meta,certificate=certificate,module=self.engine)
        if isinstance(bound,self.f.Refused):
            self.assertIn('REFUSE_NATIVE_ORACLE_REVISION',{g.code for g in bound.gaps})
            plan=law.plan_for_suspension(state,0,actions,self.table,self.meta,certificate=certificate,cap=4)
            self.assertIsInstance(plan,self.f.Refused,plan)
            self.assertIn('REFUSE_NATIVE_ORACLE_REVISION',{g.code for g in plan.gaps})
            return bound,plan
        self.assertIsInstance(bound,cf.SuspendedNativeInput,bound)
        plan=law.plan_for_suspension(state,0,actions,self.table,self.meta,certificate=certificate,cap=4)
        self.assertIsInstance(plan,law.ConditionalConsumerPlan,plan)
        result=compare_slot(plan,JaxCaseExecutor(state,actions,self.table,plan,batch_size=4),
            plan.native_results,batch_size=4,mass_tolerance=1e-6,probability_tolerance=1e-6)
        self.assertEqual(result['status'],'UNKNOWN',result)
        self.assertEqual(result['category'],'UNSUPPORTED_POSITIVE_SUCCESSOR',result)
        self.assertIn('SWITCH_QUEUE_UNREPRESENTED',{g['code'] for g in result['detail']['gaps']})
        return bound,plan

    def _assert_queued_continuation_refused(self,state,certificate,actions):
        from gpu_engine import conditioned_future as cf,conditional_law as law
        continued=cf.suspended_input_from_jax(state,0,self.meta,certificate=certificate,module=self.engine)
        self.assertIsInstance(continued,self.f.Refused,continued)
        self.assertIn('SWITCH_QUEUE_UNREPRESENTED',{g.code for g in continued.gaps})
        plan=law.plan_for_suspension(state,0,tuple(actions),self.table,self.meta,certificate=certificate,cap=4)
        self.assertIsInstance(plan,self.f.Refused,plan)
        self.assertTrue(bool(plan.gaps),plan)
        self.assertTrue({g.code for g in plan.gaps} <= {
            'SWITCH_QUEUE_UNREPRESENTED','ILLEGAL_REPLACEMENT_REQUEST','REFUSE_NATIVE_ORACLE_REVISION'},plan)
        return continued,plan

    def test_initial_single_and_joint_faints_have_complete_laws(self):
        for requested in ((0,),(1,),(0,1)):
            with self.subTest(requested=requested):
                s,cert,chance=self.fixture(requested)
                actions=tuple(4 if side in requested else 3 for side in (0,1))
                self.compare(s,cert,actions)
                out=self.step(s,self.j.array([actions]),self.table,chance).state
                self.assertFalse(bool(out.pending_residual[0]))
                self.assertEqual(int(out.turn[0]),4)
                for side in requested:
                    self.assertEqual(int(out.active[0,side]),1)
                    self.assertEqual(int(out.hp[0,side,1]),737)

    def test_joint_hazard_ko_installs_both_and_retains_carry_until_chain_finishes(self):
        from gpu_engine import conditioned_future as cf,request_law
        for side in (0,1):
            for layers in (1,2,3):
                with self.subTest(side=side,layers=layers):
                    rec=self.recorded_rows[(side,layers,False,False)]
                    first,after=rec['first'],rec['afterChain']
                    exp_qst,exp_qrs=_recorded_queues(first['queue'])
                    queued=any(x!=-1 for x in exp_qst) or any(exp_qrs)
                    s,cert,chance=self.fixture((0,1),hazard_side=side,layers=layers)
                    if queued:
                        bound,plan=self._assert_queued_step_refused(s,cert,(4,4))
                    else:
                        bound,plan=self.compare(s,cert,(4,4))
                    out=self.step(s,self.j.array([[4,4]]),self.table,chance).state
                    self.assertEqual(out.active[0].tolist(),first['activeSlots'])
                    self.assertEqual(request_law.seat_requests(out,done=out.done).forced[0].tolist(),first['requested'])
                    self.assertTrue(bool(out.pending_residual[0]))
                    self.assertEqual(int(out.replacement_count[0]),1)
                    self.assertEqual(int(out.hp[0,side,1]),first['partyHp'][side][1])
                    self.assertEqual(int(out.hp[0,1-side,1]),first['partyHp'][1-side][1],
                        'other callback/residual must remain cancelled')
                    if hasattr(out,'queued_switch_target'):
                        self.assertEqual(out.queued_switch_target[0].tolist(),exp_qst)
                        self.assertEqual(out.queued_run_switch[0].tolist(),exp_qrs)
                    for name in ('residual_draws','phazing_draws','secondary_draws','sleep_talk_draws','keys'):
                        self.assertTrue(bool(self.j.array_equal(getattr(out,name),getattr(s,name))),name)
                    actions=[3,3];actions[side]=5
                    if queued:
                        self._assert_queued_continuation_refused(out,cert,actions)
                    else:
                        if native_oracle_matches_engine():
                            native=cf.native_successors(bound,(1,1),(0,1))
                            self.assertIsInstance(native,tuple,native)
                            continued=cf.suspended_input_from_jax(out,0,self.meta,certificate=cert,
                                module=self.engine,native_successor=native[0][1])
                            self.assertIsInstance(continued,cf.SuspendedNativeInput,continued)
                        else:
                            continued=cf.suspended_input_from_jax(out,0,self.meta,certificate=cert,module=self.engine)
                            assert_native_oracle_refused(self,continued)
                        self.compare(out,cert,tuple(actions))
                    final=self.step(out,self.j.array([actions]),self.table,chance).state
                    after_qst,after_qrs=_recorded_queues(after['queue'])
                    self.assertEqual(final.active[0].tolist(),after['activeSlots'])
                    self.assertEqual(request_law.seat_requests(final,done=final.done).forced[0].tolist(),after['requested'])
                    self.assertEqual(int(final.hp[0,side,2]),after['partyHp'][side][2])
                    self.assertEqual(int(final.hp[0,1-side,1]),after['partyHp'][1-side][1])
                    self.assertFalse(bool(final.pending_residual[0]))
                    if hasattr(final,'queued_switch_target'):
                        self.assertEqual(final.queued_switch_target[0].tolist(),after_qst)
                        self.assertEqual(final.queued_run_switch[0].tolist(),after_qrs)

    def test_joint_terminal_hazard_ko_stops_callbacks_and_residuals_both_seats(self):
        from gpu_engine import conditioned_future as cf,request_law
        for side in (0,1):
            for layers in (1,2,3):
                for late in (False,True):
                    with self.subTest(side=side,layers=layers,late=late):
                        rec=self.recorded_rows[(side,layers,True,late)]
                        first=rec['first']
                        exp_qst,exp_qrs=_recorded_queues(first['queue'])
                        queued=any(x!=-1 for x in exp_qst) or any(exp_qrs)
                        s,cert,chance=self.fixture((0,1),hazard_side=side,layers=layers,terminal=True,late=late)
                        if not queued and not late:
                            self.compare(s,cert,(4,4))
                        out=self.step(s,self.j.array([[4,4]]),self.table,chance).state
                        self.assertEqual(bool(out.done[0]),first['ended'])
                        self.assertFalse(bool(out.pending_residual[0]))
                        self.assertEqual(out.active[0].tolist(),first['activeSlots'])
                        self.assertEqual(int(out.hp[0,side,1]),first['partyHp'][side][1])
                        self.assertEqual(int(out.hp[0,1-side,1]),first['partyHp'][1-side][1])
                        self.assertEqual(request_law.seat_requests(out,done=out.done).forced[0].tolist(),first['requested'])
                        # Documented terminal clearing (gpu_engine/transition.py:3112-3113): when done=True,
                        # the engine clears queued_switch_target=[-1,-1] and queued_run_switch=[False,False],
                        # whereas Showdown stops executing and leaves dead unexecuted items in battle.queue.list.
                        if hasattr(out,'queued_switch_target'):
                            self.assertEqual(out.queued_switch_target[0].tolist(),[-1,-1])
                            self.assertEqual(out.queued_run_switch[0].tolist(),[False,False])
                        if queued:
                            self.assertIsInstance(
                                cf.suspended_input_from_jax(out,0,self.meta,certificate=cert,module=self.engine),
                                self.f.Refused)

    def test_joint_native_requests_reject_missing_extra_and_dead_choices(self):
        from gpu_engine import conditioned_future as cf
        for requested in ((0,),(1,),(0,1)):
            s,cert,_=self.fixture(requested)
            bound=cf.suspended_input_from_jax(s,0,self.meta,certificate=cert,module=self.engine)
            if not native_oracle_matches_engine():
                assert_native_oracle_refused(self,bound)
                continue
            self.assertIsInstance(bound,cf.SuspendedNativeInput,bound)
            invalid=((None,None),(0,0),(6,1),(True,1))
            if len(requested)==1:invalid=(*invalid,(1,1))
            else:invalid=(*invalid,(1,None))
            for choices in invalid:
                with self.subTest(requested=requested,choices=choices):
                    self.assertIsInstance(cf.native_successors(bound,choices,(0,1)),self.f.Refused)

    def test_fresh_ordinary_draws_cannot_change_joint_resume(self):
        s,cert,chance=self.fixture((0,1));self.compare(s,cert,(4,4))
        first=self.step(s,self.j.array([[4,4]]),self.table,chance).state
        altered=chance._replace(draws=self.j.zeros_like(chance.draws),
            phazing=self.j.full_like(chance.phazing,59),secondary=self.j.zeros_like(chance.secondary),
            sleep_talk=self.j.zeros_like(chance.sleep_talk))
        other=self.step(s,self.j.array([[4,4]]),self.table,altered).state
        for a,b in zip(self.jax.tree.leaves(first),self.jax.tree.leaves(other)):
            self.assertTrue(bool(self.j.array_equal(a,b)))

    def test_late_hazard_ko_keeps_first_completed_callback_and_defers_residual(self):
        from gpu_engine import request_law
        for side in (0,1):
            for layers in (1,2,3):
                with self.subTest(side=side,layers=layers):
                    rec=self.recorded_rows[(side,layers,False,True)]
                    first,after=rec['first'],rec['afterChain']
                    exp_qst,exp_qrs=_recorded_queues(first['queue'])
                    queued=any(x!=-1 for x in exp_qst) or any(exp_qrs)
                    s,cert,chance=self.fixture((0,1),hazard_side=side,layers=layers,late=True)
                    if queued:
                        self._assert_queued_step_refused(s,cert,(4,4))
                    else:
                        self.compare(s,cert,(4,4))
                    out=self.step(s,self.j.array([[4,4]]),self.table,chance).state
                    self.assertEqual(out.active[0].tolist(),first['activeSlots'])
                    self.assertEqual(request_law.seat_requests(out,done=out.done).forced[0].tolist(),first['requested'])
                    self.assertEqual(int(out.hp[0,side,1]),first['partyHp'][side][1])
                    self.assertEqual(int(out.hp[0,1-side,1]),first['partyHp'][1-side][1])
                    self.assertTrue(bool(out.pending_residual[0]))
                    if hasattr(out,'queued_switch_target'):
                        self.assertEqual(out.queued_switch_target[0].tolist(),exp_qst)
                        self.assertEqual(out.queued_run_switch[0].tolist(),exp_qrs)
                    actions=[3,3];actions[side]=5
                    if queued:
                        self._assert_queued_continuation_refused(out,cert,actions)
                    else:
                        self.compare(out,cert,tuple(actions))
                    final=self.step(out,self.j.array([actions]),self.table,chance).state
                    after_qst,after_qrs=_recorded_queues(after['queue'])
                    self.assertEqual(final.active[0].tolist(),after['activeSlots'])
                    self.assertEqual(request_law.seat_requests(final,done=final.done).forced[0].tolist(),after['requested'])
                    self.assertEqual(int(final.hp[0,side,2]),after['partyHp'][side][2])
                    self.assertEqual(int(final.hp[0,1-side,1]),after['partyHp'][1-side][1])
                    self.assertFalse(bool(final.pending_residual[0]))
                    if hasattr(final,'queued_switch_target'):
                        self.assertEqual(final.queued_switch_target[0].tolist(),after_qst)
                        self.assertEqual(final.queued_run_switch[0].tolist(),after_qrs)

    def test_raw_joint_binding_rejects_boolean_indices_and_ties(self):
        from gpu_engine import conditioned_future as cf
        for requested in ((0,),(1,),(0,1)):
            s,cert,_=self.fixture(requested)
            bound=cf.suspended_input_from_jax(s,0,self.meta,certificate=cert,module=self.engine)
            if not native_oracle_matches_engine():
                assert_native_oracle_refused(self,bound)
                continue
            self.assertIsInstance(bound,cf.SuspendedNativeInput,bound)
            capsule=json.dumps(dict(bound.capsule,version=1,schema='pokezero.suspended-turn'))
            choices=tuple(1 if side in requested else None for side in (0,1))
            for bad,ties in (((True,1),(0,1)),((1,False),(0,1)),(choices,(True,1)),(choices,(0,False))):
                with self.subTest(requested=requested,choices=bad,ties=ties):
                    with self.assertRaises((ValueError,TypeError)):
                        pokezero_search.conditioned_resume_joint(bound.raw_native,capsule,bad,ties)
