"""Pure storage/gather and fake-clock controls; no actor or engine execution."""
import ast
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import device_selfplay_profile as p
from gpu_engine.state import empty_state
from gpu_engine.transition import ChanceInputs, EFFECT_BOUNDS, RESIDUAL_TIES_COLUMNS
from gpu_engine import engine_device_public_hooks as hooks


def fixture():
    # Empty_state is explicitly storage only, not a battle constructor.
    s=empty_state(4);mon=lambda x:j.full((4,2,6),x,j.int32)
    s=s._replace(done=j.array([False,True,True,False]),species=mon(1),level=mon(80),
        hp=j.broadcast_to(j.arange(4,dtype=j.int32)[:,None,None]+50,(4,2,6)),max_hp=mon(100),gender=mon(1))
    public=hooks.initialize(s).trackers
    # The real sampled shapes (transition.ChanceInputs / sample_chance_inputs): residual_ties is [B,8], not [B,2].
    # Gen 3 batch W05 appends the eleventh field multihit, [B,2,20]; K's ten-field block is ChanceInputs(*chance[:10]).
    # Gen 3 batch W21 appends quick_claw and held_extra; W18 appends the seventeenth field, crit_third [B,2,6].
    shapes=dict(draws=(4,2,12),initial_tie=(4,),effect=(4,2,len(EFFECT_BOUNDS)),residual_ties=(4,RESIDUAL_TIES_COLUMNS),
        multihit=(4,2,20),quick_claw=(4,),held_extra=(4,2,15),crit_third=(4,2,6))
    chance=ChanceInputs(**{k:j.zeros(shapes.get(k,(4,2)),j.int32) for k in ChanceInputs._fields})
    return p.FixedInputs(s,public,j.zeros((4,2),j.int32),chance,~s.done)


class Clock:
    def __init__(self):self.time=0
    def __call__(self):self.time+=1000000;return self.time


class FakeJit:
    def __init__(self):self.lowered=[];self.compiled=[];self.called=[]
    def __call__(self,function):
        def lower(*args):
            self.lowered.append((function,args))
            def compile():
                self.compiled.append(function)
                def execute(*actual):
                    self.called.append((function,actual));return function(*actual)
                return execute
            return NS(compile=compile)
        return NS(lower=lower)


class DeviceSelfplayProfileTests(unittest.TestCase):
    def test_six_field_chance_gather_preserves_optional_streams_and_literal_cure_bank(self):
        snapshot=fixture()
        for chance in (ChanceInputs(*snapshot.chance[:6]),snapshot.chance._replace(effect=None),
                snapshot.chance._replace(shed_skin=None),
                ChanceInputs(*snapshot.chance[:10]),                 # K's ten-field block: before W05, no multihit
                snapshot.chance._replace(multihit=None),
                ChanceInputs(*snapshot.chance[:11]),                 # W05's eleven-field block
                ChanceInputs(*snapshot.chance[:12]),                 # W08's twelve-field block
                ChanceInputs(*snapshot.chance[:14]),                 # W19's fourteen-field block: before W21
                ChanceInputs(*snapshot.chance[:16]),                 # W21's sixteen-field block: before W18
                ChanceInputs(*snapshot.chance[:17]),                 # W18's seventeen-field block: before W26
                ChanceInputs(*snapshot.chance[:18]),                 # W26's eighteen-field block: before W27
                ChanceInputs(*snapshot.chance[:19]),                 # W27's nineteen-field block: before W25
                snapshot.chance._replace(delayed_accuracy=None),
                snapshot.chance._replace(lock_fatigue=j.array([[0,1],[2,3],[1,0],[3,2]],j.int32)),
                snapshot.chance._replace(held_extra=None),
                snapshot.chance._replace(crit_third=j.asarray(np.arange(48).reshape(4,2,6)%3,j.int32)),
                snapshot.chance._replace(conversion_type=None),
                snapshot.chance._replace(bounce_accuracy=None),
                snapshot.chance._replace(caller_pick=None,metronome=None)):
            original=p.FixedInputs(snapshot.state,snapshot.trackers,snapshot.actions,chance,snapshot.active_rows)
            tail,meta=p.gather_tail(original,capacity=3)
            for name in ('effect','shed_skin','multihit','delayed_accuracy','lock_fatigue','item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome'):
                value=getattr(chance,name)
                if value is None:self.assertIsNone(getattr(tail.chance,name))
                else:np.testing.assert_array_equal(getattr(tail.chance,name),np.asarray(value)[meta['source_rows']])
        for value in (j.zeros((4,1),j.int32),j.zeros((4,2),j.float32)):
            wrong=p.FixedInputs(snapshot.state,snapshot.trackers,snapshot.actions,
                snapshot.chance._replace(shed_skin=value),snapshot.active_rows)
            with self.assertRaisesRegex(ValueError,'shed_skin'):p.gather_tail(wrong)
        for value in (j.zeros((4,2),j.int32),j.zeros((4,2,20),j.float32)):
            wrong=p.FixedInputs(snapshot.state,snapshot.trackers,snapshot.actions,
                snapshot.chance._replace(multihit=value),snapshot.active_rows)
            with self.assertRaisesRegex(ValueError,'multihit'):p.gather_tail(wrong)

    def test_current_historical_and_malformed_chance_blocks(self):
        # Verdict section 5: residual ties are [B,8]; None only for the key-derived appended streams.
        from gpu_engine.transition import sample_chance_inputs
        snapshot=fixture()
        def check(chance):
            return p._validate(p.FixedInputs(snapshot.state,snapshot.trackers,snapshot.actions,chance,snapshot.active_rows))
        self.assertEqual(check(sample_chance_inputs(snapshot.state)),4)   # a real sampled twenty-one-field block (through W25)
        self.assertEqual(check(snapshot.chance),4)
        for historical in (ChanceInputs(*snapshot.chance[:8]),                       # before W03b: no random_power
                           ChanceInputs(*snapshot.chance[:9]),                       # before W13: no residual_ties
                           ChanceInputs(*snapshot.chance[:10]),                      # before W05: no multihit (K)
                           ChanceInputs(*snapshot.chance[:11]),                      # before W08: no delayed_accuracy
                           ChanceInputs(*snapshot.chance[:12]),                      # before W06: no lock_fatigue
                           ChanceInputs(*snapshot.chance[:13]),                      # before W19: no item_pick
                           ChanceInputs(*snapshot.chance[:16]),                      # before W18: no crit_third
                           snapshot.chance._replace(crit_third=None),
                           snapshot.chance._replace(random_power=None),
                           snapshot.chance._replace(residual_ties=None),
                           snapshot.chance._replace(multihit=None),
                           ChanceInputs(*snapshot.chance[:14]),                      # before W21 (W19)
                           ChanceInputs(*snapshot.chance[:17]),                      # before W26 (W18)
                           ChanceInputs(*snapshot.chance[:18]),                      # before W27 (W26)
                           ChanceInputs(*snapshot.chance[:19]),                      # before W25 (W27)
                           snapshot.chance._replace(delayed_accuracy=None),
                           snapshot.chance._replace(lock_fatigue=None),
                           snapshot.chance._replace(quick_claw=None),
                           snapshot.chance._replace(held_extra=None),
                           snapshot.chance._replace(conversion_type=None),
                           snapshot.chance._replace(bounce_accuracy=None),
                           snapshot.chance._replace(caller_pick=None,metronome=None)):
            self.assertEqual(check(historical),4)
        for name,value in (('residual_ties',j.zeros((4,2),j.int32)),('residual_ties',j.zeros((4,8),j.float32)),
                           ('residual_ties',j.zeros((4,9),j.int32)),('random_power',j.zeros((4,8),j.int32)),
                           ('random_power',j.zeros((4,2),j.float32)),
                           ('multihit',j.zeros((4,2),j.int32)),('multihit',j.zeros((4,2,20),j.float32)),
                           ('multihit',j.zeros((4,2,20),j.bool_)),('multihit',j.zeros((4,2,19),j.int32)),
                           ('multihit',j.zeros((4,20),j.int32)),
                           ('delayed_accuracy',j.zeros((4,1),j.int32)),('delayed_accuracy',j.zeros((4,8),j.int32)),
                           ('delayed_accuracy',j.zeros((4,2),j.float32)),('delayed_accuracy',j.zeros((4,2),j.bool_)),
                           ('lock_fatigue',j.zeros((4,1),j.int32)),('lock_fatigue',j.zeros((4,2),j.float32)),
                           ('item_pick',j.zeros((4,1),j.int32)),('item_pick',j.zeros((4,2),j.float32)),
                           ('quick_claw',j.zeros((4,2),j.int32)),('quick_claw',j.zeros((4,),j.float32)),
                           ('held_extra',j.zeros((4,2,14),j.int32)),('held_extra',j.zeros((4,2,15),j.bool_)),
                           ('crit_third',j.zeros((4,2),j.int32)),('crit_third',j.zeros((4,2,5),j.int32)),
                           ('crit_third',j.zeros((4,2,6),j.float32)),('crit_third',j.zeros((4,2,6),j.bool_)),
                           ('conversion_type',j.zeros((4,2),j.float32)),('conversion_type',j.zeros((4,3),j.int32)),
                           ('bounce_accuracy',j.zeros((4,1),j.int32)),('bounce_accuracy',j.zeros((4,2),j.float32)),
                           ('caller_pick',j.zeros((4,1),j.int32)),('metronome',j.zeros((4,2),j.float32))):
            with self.subTest(name=name,shape=value.shape,dtype=str(value.dtype)),self.assertRaisesRegex(ValueError,name):
                check(snapshot.chance._replace(**{name:value}))
        for name in ('draws','phazing','secondary','sleep_talk','entry_ties','initial_tie'):
            with self.subTest(required=name),self.assertRaisesRegex(ValueError,name):
                check(snapshot.chance._replace(**{name:None}))

    def test_one_lower_compile_repeated_identical_input_and_blocked_intervals(self):
        jit=FakeJit();blocks=[];value=np.array([1,2],np.int32)
        def f(x):self.assertIs(x,value);return x+1
        def block(x):blocks.append(x);return x
        out,report=p._measure(f,(value,),repeats=3,warmup=2,jit=jit,block=block,clock=Clock())
        np.testing.assert_array_equal(out,[2,3]);np.testing.assert_array_equal(value,[1,2])
        self.assertEqual(len(jit.lowered),1);self.assertEqual(len(jit.compiled),1);self.assertEqual(len(jit.called),6)
        self.assertIs(blocks[0][0],value);self.assertEqual(len(blocks),7)
        self.assertEqual(report['lowering_wall_ms'],1);self.assertEqual(report['compile_or_cache_load_wall_ms'],1)
        self.assertEqual(report['first_execute_blocked_ms'],1);self.assertEqual(report['warm_execute_blocked_ms'],[1]*3)
        self.assertEqual(report['warm_median_ms'],1);self.assertEqual(report['warmup_execute_blocked_ms'],[1,1])

    def test_tail_contains_each_active_row_once_and_masks_only_duplicate_padding(self):
        s=fixture();before=np.asarray(s.state.done).copy();tail,meta=p.gather_tail(s,capacity=3)
        self.assertEqual(meta['source_rows'],[0,3,1]);self.assertEqual(meta['padding_mask'],[False,False,True])
        self.assertEqual(meta['active_rows'],2);self.assertEqual(meta['padding_rows'],1)
        np.testing.assert_array_equal(tail.state.done,[False,False,True]);np.testing.assert_array_equal(s.state.done,before)
        for old,new in zip(jax.tree.leaves((s.trackers,s.chance,s.actions)),jax.tree.leaves((tail.trackers,tail.chance,tail.actions))):
            np.testing.assert_array_equal(new,np.asarray(old)[[0,3,1]])
        for name in s.state._fields:
            np.testing.assert_array_equal(getattr(tail.state,name),np.asarray(getattr(s.state,name))[[0,3,1]])
        none,status=p.gather_tail(s,capacity=1)
        self.assertIsNone(none);self.assertEqual(status['status'],'UNMEASURED')
        none,status=p.gather_tail(p.FixedInputs(s.state._replace(done=j.ones(4,bool)),s.trackers,s.actions,s.chance,j.zeros(4,bool)))
        self.assertIsNone(none);self.assertEqual(status['reason'],'NO_ACTIVE_ROWS')
        self.assertNotIn('warm_median_ms',status)

    def test_fake_full_tail_phase_counts_output_geometry_and_no_game_claim(self):
        from pokezero.v5_model import V5ModelConfig
        from pokezero.v5_contract import LabelVocabulary
        config=V5ModelConfig(10,'a'*64,LabelVocabulary('b'*64,('surf',),(('gardevoir',1),)))
        snapshot=fixture();jit=FakeJit();chance_seen=[]
        Obs=namedtuple('Obs','error');Actor=namedtuple('Actor','finite')
        Step=namedtuple('Step','state invalid_actions');Public=namedtuple('Public','step trackers')
        def components(*args,**kwargs):
            def encoder(s,t):return (Obs(error=np.zeros(len(s.done),np.int32)),)*2
            def forward(params,obs):return Actor(finite=np.ones((len(obs[0].error),2),bool))
            def public(s,a,t,chance):
                chance_seen.append(chance);return Public(step=Step(state=s,invalid_actions=np.zeros(len(s.done),bool)),trackers=t)
            def bare(s,a,chance):chance_seen.append(chance);return Step(state=s,invalid_actions=np.zeros(len(s.done),bool))
            def joint(s,a,t,chance,params):return encoder(s,t),forward(params,encoder(s,t)),public(s,a,t,chance)
            return dict(encoder_both_seats=encoder,public29_bf16_forward=forward,step_with_public=public,
                bare_step_same_chance=bare,fixed_actions_joint=joint)
        with patch.object(p,'make_components',side_effect=components),patch('gpu_engine.v5_model.validate_weights'), \
                patch('jax.jit',jit),patch('jax.block_until_ready',side_effect=lambda x:x), \
                patch.object(p.time,'perf_counter_ns',Clock()):
            report=p.profile_fixed(snapshot,params={'inert':np.ones(1)},config=config,engine_tables=object(),
                observation_tables=object(),bindings={'fixture':'not-actual-measurement'},enable_profile=True,
                repeats=2,warmup=1,tail_capacity=3)
        self.assertEqual(len(jit.compiled),10);self.assertEqual(len(jit.lowered),10)
        self.assertEqual(len(jit.called),40)
        full,tail=report['profiles'];self.assertEqual(full['geometry']['physical_bf16_owner_rows'],8)
        self.assertEqual(tail['geometry']['physical_bf16_owner_rows'],6)
        self.assertEqual(tail['geometry']['active_engine_rows'],2);self.assertEqual(tail['geometry']['actual_requested_owner_rows'],4)
        self.assertEqual(full['public_vs_bare_differing_state_fields'],[])
        self.assertGreater(full['returned_payloads']['fixed_actions_joint']['returned_array_leaves'],60)
        self.assertEqual(full['returned_payloads']['fixed_actions_joint']['nonfinite_elements'],0)
        self.assertEqual(report['played_games'],0);self.assertIsNone(report['full_game_throughput'])
        self.assertFalse(report['qualification']);self.assertEqual(report['sampled_chance_calls'],0)
        self.assertTrue(all(x is snapshot.chance for x in chance_seen[:12]))
        self.assertEqual(full['phases']['public29_bf16_forward']['warm_execute_blocked_ms'],[1.,1.])

    def test_enablement_and_real_source_paths_no_sampling_no_policy_mutation(self):
        with self.assertRaises(ValueError):p.profile_fixed(None,params=None,config=None,engine_tables=None,
            observation_tables=None,bindings={})
        snapshot=fixture()
        with self.assertRaises(ValueError):p.gather_tail(snapshot,capacity=17)
        wrong=p.FixedInputs(snapshot.state,snapshot.trackers,snapshot.actions,snapshot.chance._replace(draws=j.zeros((4,2,11),j.int32)),snapshot.active_rows)
        with self.assertRaises(ValueError):p.gather_tail(wrong)
        wrong=p.FixedInputs(snapshot.state,snapshot.trackers,snapshot.actions,snapshot.chance,j.ones(4,bool))
        with self.assertRaises(ValueError):p.gather_tail(wrong)
        tree=ast.parse(Path(p.__file__).read_text())
        functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        factory=functions['make_components'];nested={n.name:n for n in factory.body if isinstance(n,ast.FunctionDef)}
        public=next(n for n in ast.walk(nested['public_step'])if isinstance(n,ast.Call))
        self.assertEqual(ast.unparse(public.func),'transition.step_with_public')
        self.assertEqual(ast.unparse(next(k.value for k in public.keywords if k.arg=='chance_inputs')),'chance')
        forward=next(n for n in ast.walk(nested['forward'])if isinstance(n,ast.Call))
        self.assertEqual(ast.unparse(next(k.value for k in forward.keywords if k.arg=='actor_kind')),"'v5-public29'")
        forbidden={'sample_chance_inputs','state_from_pool','initialize_with_public','sample','map_actions','build_v5_model'}
        self.assertFalse(any(isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr in forbidden for n in ast.walk(tree)))
        self.assertEqual(ast.unparse(nested['joint'].body[-1].value),'(observations, actor, result)')


if __name__=='__main__':unittest.main()
