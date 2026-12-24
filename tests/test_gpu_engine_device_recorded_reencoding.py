"""Typed stored transport + fake numerical worker. No actual engine/model."""
import ast
import copy
import hashlib
import json
import subprocess
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import jax.numpy as j
import numpy as np

from gpu_engine import device_recorded_reencoding as r, device_observation_collector as c
from gpu_engine.device_observation_parity import AgreementParity, SHAPES
from gpu_engine.state import empty_state

LEGACY_SOURCE_COMMIT='9d5b6f72d1db13027c6716957c5c571689611e41'


def view(value=0):
    out={key:np.zeros(shape,np.float32 if kind=='f'else bool if kind=='b'else np.int32)
         for key,(shape,kind)in SHAPES.items()}
    out['numeric_features'][0,0]=value
    return out


def state(root=0,step=0):
    s=empty_state(1)
    return s._replace(done=j.array([step>=2]),turn=j.array([step],j.int32),
        hp=j.full((1,2,6),100+root-step,j.int32),
        keys=j.array([[2**31+1,2**32-1]],j.uint32))


def packet(s):
    return dict(state={key:np.asarray(getattr(s,key)).tolist()for key in s._fields},
        requested=[not bool(s.done[0])]*2)


def chance(*,k_historical=False):
    from gpu_engine.transition import ChanceInputs, EFFECT_BOUNDS, RESIDUAL_TIES_COLUMNS
    # Gen 3 batch W13 appended ChanceInputs.residual_ties, [B,RESIDUAL_TIES_COLUMNS] = [1,8], not [1,2].
    # Gen 3 batch W05 appended ChanceInputs.multihit [1,2,20]; W08 delayed_accuracy [1,2]; W06 lock_fatigue [1,2];
    # W19 item_pick [1,2]; W21 quick_claw [1] and held_extra [1,2,15]; W18 crit_third [1,2,6]; W26 conversion_type [1,2];
    # W27 bounce_accuracy [1,2] (current nineteen-field packet). k_historical=True is the ten-field K packet saved before
    # those streams existed.
    value={key:np.zeros((1,2,12)if key=='draws'else(1,)if key in('initial_tie','quick_claw')
            else(1,2,len(EFFECT_BOUNDS))if key=='effect'else(1,RESIDUAL_TIES_COLUMNS)if key=='residual_ties'
            else(1,2,20)if key=='multihit'else(1,2,15)if key=='held_extra'
            else(1,2,6)if key=='crit_third'else(1,2),np.int32).tolist()
        for key in ChanceInputs._fields}
    if k_historical:
        for key in('multihit','delayed_accuracy','lock_fatigue','item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome'):del value[key]
    return value


def no_consumed_provenance():
    """Gen 3 batch W24: a stored legacy packet has no last_item, and the decode zero-fills it only with provenance. These
    legacy fixtures are authored storage whose vocabulary names no eaten or used item; the module's own decode_state has
    no such vocabulary to consult, so the test supplies it (consumed all False) and the refusal test below does not."""
    from gpu_engine.finite_gameplay_comparison import decode_state
    return patch.object(r, 'decode_state',
        lambda packet, *, installations=None: decode_state(packet, r._state_layout(), installations=installations,
                                                           consumed=np.zeros(1, np.bool_)))


class Runtime:
    def __init__(self,*,bad_after=False,bad_initial=False):
        self.bindings={'test':'new-source'};self.calls=[];self.bad_after=bad_after;self.bad_initial=bad_initial
    def boundary(self,s):return packet(s)
    def initialize(self,s):
        if self.bad_initial:s=s._replace(gender=np.full((1,2,6),2,np.int32))
        return NS(state=s,trackers=0)
    def observe(self,s,t):
        self.calls.append(('observe',int(s.turn[0]),t))
        v={k:x[None]for k,x in view().items()};v['error']=np.zeros(1,np.int32)
        return None,np.array([[True,True]]),None,(NS(**v),NS(**v))
    def advance(self,s,a,t,ch):
        self.calls.append(('advance',int(s.hp[0,0,0]),ch,a.copy()))
        after=s._replace(turn=s.turn+1,hp=s.hp-1,done=np.array([int(s.turn[0])+1>=2]))
        if self.bad_after and int(s.hp[0,0,0])==100 and int(s.turn[0])==0:
            after=after._replace(status_counter=np.ones((1,2,6),np.int32))
        return NS(step=NS(state=after,invalid_actions=np.array([False])),trackers=t+1)


def dataset(folder,*,reference_value=0,routing_mismatch=False,legacy_suspended=False,k_historical_chance=False):
    root=Path(folder)/'old';writer=c.Evidence(root)
    legacy=json.loads((Path(__file__).parent/'fixtures/state_schemas/pre_shed_skin_6caf071b.json').read_text()) if legacy_suspended else None
    source_commit=legacy['source_commit'] if legacy else LEGACY_SOURCE_COMMIT
    def saved(root_id,step=0):
        value=packet(state(root_id,step))
        if legacy:
            value['state']={name:value['state'][name] for name in legacy['packet']}
            value['state']['effect_draws']=[[[0, 0, 0, 0]] * 2]
            value['state']['pending_residual']=[root_id==0 and step==1]
        return value
    def saved_chance():
        # The legacy pre-Shed-Skin packet was built from the ten-field packet and stays exactly that packet.
        value=chance(k_historical=k_historical_chance or bool(legacy))
        if legacy:
            value.pop('shed_skin')
            value['effect']=[[[0, 0, 0, 1], [15, 0, 3, 0]]]
        return value
    cells=[dict(stream_id=10+n,root_id=20+n,native_seed=30+n,team_indices=[2*n,2*n+1])for n in range(2)]
    refdoc=dict(path='/not-loaded',sha256='a'*64)
    plan=dict(schema=c.SCHEMA,source_commit=source_commit,pool=refdoc,vocabulary=refdoc,labels=refdoc,gender_policy=refdoc,
        showdown_root='/not-loaded',node='/not-loaded',node_sha256='b'*64,constructor_seed=1,sampling_seed=2,
        gender_seed=3,gender_domain=4,max_requests=2,max_turns=100,cells=cells,
        policy='PCG64_SEEDSEQUENCE_UNIFORM_PHYSICAL_LEGAL_V1')
    oldsource=subprocess.check_output(['git','show',source_commit+':gpu_engine/device_observation_parity.py'],cwd=c.ROOT)
    (root/'original-reducer.py').write_bytes(oldsource)
    bindings={'test':'original','source_commit':plan['source_commit'],
        'source_files':{'gpu_engine/device_observation_parity.py':hashlib.sha256(oldsource).hexdigest()}}
    old=r._frozen_reducer(bindings)(source_bindings=bindings);final=[]
    flags=[[True,True],[False,True]] if legacy else [[True,None],[False,True]]
    for n,cell in enumerate(cells):
        writer.event(dict(kind='START',**cell,status='ATTEMPTED'))
        writer.boundary(dict(kind='CONSTRUCTOR',stream_id=cell['stream_id'],raw=saved(n),initialized=saved(n)))
        for step in range(2):
            record=dict(kind='STEP',stream_id=cell['stream_id'],request=step,
                before=saved(n,step),after=saved(n,step+1),
                pre_agreement=flags[n][step],actions=[[0,1]],chance=saved_chance())
            sha=writer.boundary(record)
            for side in (0,1):
                row=dict(decision_id=f"{cell['stream_id']}-{step}-{side}",stream_id=cell['stream_id'],
                    root_id=cell['root_id'],request=step,owner_side=side,turn=step,agreement=flags[n][step],
                    line_kinds=['move'],refusal=None,physical_binding_sha256=sha,candidate_error=0,reference_metadata={'literal':'unchanged'})
                original_view=view(reference_value)
                if routing_mismatch:original_view['switch_targets']=np.arange(1,6,dtype=np.int32)
                writer.decision(row,original_view,original_view)
                old.add(decision_id=row['decision_id'],turn=step,line_kinds=['move'],agreement=row['agreement'],
                    reference=original_view,candidate=original_view)
        value=dict(cell,status='TERMINAL',executed_steps=2);final.append(value);writer.event(dict(kind='END',**value))
    writer.close()
    (root/'plan.json').write_text(c._json(plan)+'\n');(root/'source-bindings.json').write_text(c._json(bindings)+'\n')
    summary=old.report();summary.update(declared_cells=2,cells=final,collection_schema=c.SCHEMA,
        artifact_files={name:dict(sha256=c.digest(root/name),bytes=(root/name).stat().st_size)
            for name in ('plan.json','source-bindings.json','physical.jsonl','decisions.jsonl','journal.jsonl')})
    (root/'summary.json').write_text(c._json(summary)+'\n')
    return root,plan,summary,bindings


class DeviceRecordedReencodingTests(unittest.TestCase):
    def run_stored(self,folder,*,runtime=None,reference_value=0,k_historical_chance=False):
        root,plan,summary,bindings=dataset(folder,reference_value=reference_value,k_historical_chance=k_historical_chance)
        writer=c.Evidence(Path(folder)/'new');runtime=Runtime()if runtime is None else runtime
        try:result=r.reencode_records(runtime,root,plan,summary,bindings,root/'physical.jsonl',root/'decisions.jsonl',writer)
        finally:writer.close()
        return result,runtime,root,Path(folder)/'new'

    def test_same_rows_flags_refs_continuous_public_and_no_reference_leak(self):
        # Current seventeen-field saved chance packets, and K's ten-field packets beside them: same expectations.
        for k_historical_chance in (False,True):
          with self.subTest(k_historical_chance=k_historical_chance),tempfile.TemporaryDirectory()as folder:
            result,runtime,old,new=self.run_stored(folder,reference_value=7,k_historical_chance=k_historical_chance)
            self.assertEqual(result['counts']['attempted'],8);self.assertEqual(result['counts']['agreement'],4)
            self.assertEqual(result['counts']['compared'],4);self.assertEqual(result['counts']['joint_match'],0)
            self.assertEqual(result['counts']['state_agreement_unknown'],2);self.assertEqual(result['counts']['state_disagreement'],2)
            self.assertTrue(result['original_report_recomputed_exact']);self.assertEqual(result['new_games'],0)
            self.assertEqual([x[2]for x in runtime.calls if x[0]=='observe'],[0,1,0,1])
            oldrows=[x for x,_ in r._records(old/'decisions.jsonl')];newrows=[x for x,_ in r._records(new/'decisions.jsonl')]
            self.assertEqual([x['original_metadata']for x in newrows],oldrows)
            for row in newrows:
                with np.load(new/row['tensor_path'],allow_pickle=False)as arrays:
                    self.assertEqual(arrays['reference__numeric_features'][0,0],7)
                    self.assertEqual(arrays['candidate__numeric_features'][0,0],0)
                self.assertEqual(row['original_tensor_sha256'],c.digest(row['original_tensor_path']))

    def test_legacy_suspension_refuses_one_root_and_completes_the_stored_report(self):
        with tempfile.TemporaryDirectory() as folder, no_consumed_provenance():
            root,plan,summary,bindings=dataset(folder,legacy_suspended=True)
            writer=c.Evidence(Path(folder)/'new');runtime=Runtime()
            try:result=r.reencode_records(runtime,root,plan,summary,bindings,root/'physical.jsonl',root/'decisions.jsonl',writer)
            finally:writer.close()
            self.assertTrue(result['original_report_recomputed_exact'])
            self.assertEqual(result['new_games'],0)
            self.assertEqual(result['counts']['agreement'],6)
            # Gen 3 batch W17: these packets predate party_order. The constructor and the first decision have a proved
            # empty installation history; the closed root's first AFTER has none, so it refuses by name too instead of
            # assuming an order (before W17 it replayed to the end: compared 4, refused 2, one failed root).
            self.assertEqual(result['counts']['compared'],2)
            self.assertEqual(result['counts']['comparison_refused'],4)
            stopped=result['reencoding_cells'][0]['reencoding_stopped']
            self.assertIn('legacy suspended state lacks saved Shed Skin draws',stopped['reason'])
            stopped=result['reencoding_cells'][1]['reencoding_stopped']
            self.assertIn('PARTY_ORDER_HISTORY_UNAVAILABLE',stopped['reason'])
            self.assertEqual(result['replay_integrity_failed_roots'],2)
            self.assertFalse(result['full_B4_pass'])
            oldrows=[x for x,_ in r._records(root/'decisions.jsonl')]
            newrows=[x for x,_ in r._records(Path(folder)/'new'/'decisions.jsonl')]
            self.assertEqual(len(newrows),8)
            self.assertEqual([x['original_metadata'] for x in newrows],oldrows)
            self.assertEqual([call for call in runtime.calls if call[0] == 'advance'], [])
            # The historical four-column effect stream still decodes at its saved width.
            saved_effect = chance(k_historical=True); saved_effect.pop('shed_skin')
            saved_effect['effect'] = [[[0, 0, 0, 1], [15, 0, 3, 0]]]
            np.testing.assert_array_equal(r.decode_chance(saved_effect).effect, [[[0, 0, 0, 1], [15, 0, 3, 0]]])
            invalid = chance()
            invalid['effect'] = [[[0, 0, 0, 2], [0, 0, 0, 0]]]
            with self.assertRaisesRegex(ValueError, 'saved chance shape/range differs: effect'):
                r.decode_chance(invalid)

    def test_legacy_packets_without_last_item_provenance_refuse_every_root_by_name(self):
        """Gen 3 batch W24 (reviewer ruling): the module's own decode has no provenance for a stored legacy packet's
        missing last_item, so each legacy root whose entries are resolved refuses by name; nothing advances and the
        stored report is still reproduced."""
        from gpu_engine.finite_gameplay_comparison import HISTORICAL_LAST_ITEM_UNAVAILABLE
        with tempfile.TemporaryDirectory() as folder:
            root,plan,summary,bindings=dataset(folder,legacy_suspended=True)
            writer=c.Evidence(Path(folder)/'new');runtime=Runtime()
            try:result=r.reencode_records(runtime,root,plan,summary,bindings,root/'physical.jsonl',root/'decisions.jsonl',writer)
            finally:writer.close()
            self.assertTrue(result['original_report_recomputed_exact'])
            self.assertFalse(any(call[0]=='advance' for call in runtime.calls))
            for cell in result['reencoding_cells']:
                self.assertIn(HISTORICAL_LAST_ITEM_UNAVAILABLE,cell['reencoding_stopped']['reason'])
            self.assertFalse(result['full_B4_pass'])

    def test_numeric_mismatch_stops_root_refuses_but_keeps_original_agreement(self):
        with tempfile.TemporaryDirectory()as folder:
            result,runtime,old,new=self.run_stored(folder,runtime=Runtime(bad_after=True))
            self.assertEqual(result['counts']['agreement'],4);self.assertEqual(result['counts'].get('comparison_refused',0),0)
            self.assertEqual(result['counts']['compared'],4)
            self.assertEqual(result['reencoding_cells'][0]['reencoding_stopped']['differing_state_fields'],['status_counter'])
            self.assertIsNone(result['reencoding_cells'][1]['reencoding_stopped'])
            self.assertEqual(len([x for x in runtime.calls if x[0]=='advance']),3)
            self.assertFalse(result['replay_integrity_requirement_met'])
            self.assertEqual(result['replay_integrity_failed_roots'],1)
            self.assertEqual(result['provenance_qualification_status'],'INELIGIBLE_REPLAY_INTEGRITY_FAILURE')
            self.assertFalse(result['collection_provenance_independently_verified']);self.assertFalse(result['full_B4_pass'])
        with tempfile.TemporaryDirectory()as folder:
            result,runtime,old,new=self.run_stored(folder,runtime=Runtime(bad_initial=True))
            self.assertFalse(any(x[0]=='advance'for x in runtime.calls))
            self.assertEqual(result['counts']['agreement'],4);self.assertEqual(result['counts']['comparison_refused'],4)

    def test_typed_state_unsigned_chance_actions_and_missing_after_never_redraw(self):
        original=state();decoded=r.decode_state(packet(original)['state'])
        self.assertEqual(decoded.keys.dtype,np.uint32);self.assertEqual(decoded.keys.tolist(),[[2**31+1,2**32-1]])
        bad=packet(original)['state'];del bad['hp']
        with self.assertRaises(ValueError):r.decode_state(bad)
        bad=chance();bad['draws'][0][0][0]=2
        with self.assertRaises(ValueError):r.decode_chance(bad)
        bad=chance();bad['phazing']=[[2**32,0]]
        with self.assertRaises(ValueError):r.decode_chance(bad)
        # Gen 3 batch W05: the current multihit bank decodes as [1,2,20] int32; the previous ten-field packet stays
        # loadable without it; a malformed bank (the old [1,2] shape, a float or bool cell, column 0 at its bound 8) refuses.
        decoded_chance=r.decode_chance(chance())
        self.assertEqual(decoded_chance.multihit.shape,(1,2,20));self.assertEqual(decoded_chance.multihit.dtype,np.int32)
        self.assertIsNone(r.decode_chance(chance(k_historical=True)).multihit)
        bad=chance();bad['multihit']=np.zeros((1,2),np.int32).tolist()
        with self.assertRaisesRegex(ValueError,'saved chance shape/range differs: multihit'):r.decode_chance(bad)
        bad=chance();bad['multihit'][0][0][1]=0.0
        with self.assertRaisesRegex(ValueError,'saved chance shape/range differs: multihit'):r.decode_chance(bad)
        bad=chance();bad['multihit'][0][1][2]=True
        with self.assertRaisesRegex(ValueError,'saved chance shape/range differs: multihit'):r.decode_chance(bad)
        bad=chance();bad['multihit'][0][0][0]=8
        with self.assertRaisesRegex(ValueError,'saved chance shape/range differs: multihit'):r.decode_chance(bad)
        # Gen 3 batch W08: the same rules for delayed_accuracy ([1,2], bound 100). The eleven-field packet from before W08
        # stays loadable without it, with its multihit bank intact.
        self.assertEqual(decoded_chance.delayed_accuracy.shape,(1,2))
        self.assertEqual(decoded_chance.delayed_accuracy.dtype,np.int32)
        eleven=chance()
        for k in('delayed_accuracy','lock_fatigue','item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy'):del eleven[k]
        eleven=r.decode_chance(eleven)
        self.assertIsNone(eleven.delayed_accuracy);self.assertIsNone(eleven.lock_fatigue);self.assertEqual(eleven.multihit.shape,(1,2,20))
        for value in ([[100,0]],[[-1,0]],[[0.0,0]],[[True,0]],[[0]],[0,0]):
            bad=chance();bad['delayed_accuracy']=value
            with self.subTest(delayed_accuracy=value), \
                    self.assertRaisesRegex(ValueError,'saved chance shape/range differs: delayed_accuracy'):r.decode_chance(bad)
        # Gen 3 batch W06: lock_fatigue decodes as [1,2] int32 below 4; the W08 twelve-field packet and K's ten-field one
        # stay loadable without it; a wrong shape, a float bank or a value at the bound refuses.
        good=chance();good['lock_fatigue']=[[3,0]];decoded_chance=r.decode_chance(good)
        self.assertEqual(decoded_chance.lock_fatigue.tolist(),[[3,0]]);self.assertEqual(decoded_chance.lock_fatigue.dtype,np.int32)
        w08=chance();del w08['lock_fatigue'];decoded_chance=r.decode_chance(w08)
        self.assertIsNone(decoded_chance.lock_fatigue);self.assertEqual(decoded_chance.multihit.shape,(1,2,20))
        self.assertIsNone(r.decode_chance(chance(k_historical=True)).lock_fatigue)
        for value in ([[4,0]],[[-1,0]],[[0.0,0.0]],[[0,0,0]],[0,0]):
            bad=chance();bad['lock_fatigue']=value
            with self.subTest(lock_fatigue=value),self.assertRaisesRegex(ValueError,'saved chance shape/range differs: lock_fatigue'):
                r.decode_chance(bad)
        # Gen 3 batch W21: both appended streams decode at their shapes, stay optional, and refuse a bad shape, cell or bound.
        self.assertEqual((decoded_chance.quick_claw.shape,decoded_chance.held_extra.shape),((1,),(1,2,15)))
        w17=chance();del w17['quick_claw'],w17['held_extra'];w17=r.decode_chance(w17)
        self.assertIsNone(w17.quick_claw);self.assertIsNone(w17.held_extra);self.assertIsNotNone(w17.multihit)
        for key,value in(('quick_claw',[5]),('quick_claw',[-1]),('quick_claw',[True]),('quick_claw',[[0,0]]),
                ('held_extra',np.zeros((1,2),np.int32).tolist()),('held_extra',[[[0]*6+[10]+[0]*8,[0]*15]]),
                ('held_extra',[[[100]+[0]*14,[0]*15]]),('held_extra',[[[0.0]*15]*2])):
            with self.subTest(key=key,value=value):
                bad=chance();bad[key]=value
                with self.assertRaisesRegex(ValueError,'saved chance shape/range differs: '+key):r.decode_chance(bad)
        # Gen 3 batch W26: conversion_type decodes as [1,2] int32 in [0, lcm(1..17)), is optional, and refuses at its bound.
        self.assertEqual(decoded_chance.conversion_type.shape,(1,2));self.assertEqual(decoded_chance.conversion_type.dtype,np.int32)
        self.assertIsNone(r.decode_chance(chance(k_historical=True)).conversion_type)
        good=chance();good['conversion_type']=[[12252239,0]]
        self.assertEqual(r.decode_chance(good).conversion_type.tolist(),[[12252239,0]])
        for value in ([[12252240,0]],[[-1,0]],[[0]],[[0.0,0.0]]):
            bad=chance();bad['conversion_type']=value
            with self.assertRaisesRegex(ValueError,'saved chance shape/range differs: conversion_type'):r.decode_chance(bad)
        # Gen 3 batch W27: the bounce_accuracy bank decodes as [1,2] int32; an earlier packet stays loadable without
        # it; a malformed bank (one seat, a float cell, a negative value, the bound 100) refuses.
        self.assertEqual(decoded_chance.bounce_accuracy.shape,(1,2));self.assertEqual(decoded_chance.bounce_accuracy.dtype,np.int32)
        w26=chance();del w26['bounce_accuracy']
        self.assertIsNone(r.decode_chance(w26).bounce_accuracy);self.assertIsNotNone(r.decode_chance(w26).multihit)
        for value in ([[0]],[[0.0,0]],[[-1,0]],[[0,100]]):
            bad=chance();bad['bounce_accuracy']=value
            with self.assertRaisesRegex(ValueError,'saved chance shape/range differs: bounce_accuracy'):r.decode_chance(bad)
        with self.assertRaises(ValueError):r.decode_actions([[True,False]])
        runtime=Runtime();replay=r.Replay(runtime);replay.constructor(dict(raw=packet(original),initialized=packet(original)))
        record=dict(before=packet(original),actions=[[0,1]],chance=chance(),engine_error={'literal':'original'})
        candidates,bits,pre,post=replay.step(record)
        self.assertIsNotNone(candidates[0]);self.assertIsNone(pre);self.assertIn('NO_NEW_OUTCOME',post['reason'])
        self.assertFalse(any(x[0]=='advance'for x in runtime.calls))

    def test_actual_base_schema_promotes_only_closed_turns_without_inventing_saved_draws(self):
        from gpu_engine.finite_gameplay_comparison import FRESH_CONSTRUCTION, decode_state
        fixture=json.loads((Path(__file__).parent/'fixtures/state_schemas/pre_shed_skin_6caf071b.json').read_text())
        source=subprocess.check_output(['git','show',fixture['source_commit']+':gpu_engine/state.py'],cwd=c.ROOT)
        self.assertEqual(hashlib.sha256(source).hexdigest(),fixture['source_sha256'])
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='BattleState')
        fields={n.target.id for n in cls.body if isinstance(n,ast.AnnAssign)}
        self.assertEqual(set(fixture['packet']),fields)
        self.assertNotIn('shed_skin_draws',fields)
        for layout in (fixture['layout'],r._state_layout()):
            with self.assertRaisesRegex(ValueError,'PARTY_ORDER_HISTORY_UNAVAILABLE'):
                decode_state(fixture['packet'],layout)
            decoded=decode_state(fixture['packet'],layout,installations=FRESH_CONSTRUCTION)
            for name in fields:
                actual = getattr(decoded, name)
                if name == 'effect_draws':
                    np.testing.assert_array_equal(actual[..., 4], np.zeros((1, 2), np.int32))
                    actual = actual[..., :4]
                np.testing.assert_array_equal(actual,fixture['packet'][name],err_msg=name)
                self.assertEqual(str(actual.dtype),fixture['layout'][name]['dtype'])
            self.assertFalse(decoded.transformed.any())
            np.testing.assert_array_equal(decoded.shed_skin_draws,np.zeros((1,2),np.int32))
            np.testing.assert_array_equal(decoded.queued_switch_target,np.full((1,2),-1,np.int32))
            np.testing.assert_array_equal(decoded.queued_run_switch,np.zeros((1,2),np.bool_))
        invalid=copy.deepcopy(fixture['packet']);invalid['effect_draws'][0][0][0]=1
        with self.assertRaisesRegex(ValueError,'legacy closed state has an invalid saved effect block'):
            decode_state(invalid,fixture['layout'])
        boundary=dict(state=fixture['packet'],requested=[not fixture['packet']['done'][0]]*2)
        replay=r.Replay(Runtime())
        self.assertIsNone(replay.constructor(dict(raw=boundary,initialized=boundary)))
        suspended=copy.deepcopy(fixture['packet']);suspended.update(done=[False],pending_residual=[True])
        for layout in (fixture['layout'],r._state_layout()):
            with self.assertRaisesRegex(ValueError,'legacy suspended state lacks saved Shed Skin draws'):
                decode_state(suspended,layout)
        missing=copy.deepcopy(fixture['packet']);del missing['hp']
        with self.assertRaisesRegex(ValueError,'literal complete actual state packet required'):
            decode_state(missing,fixture['layout'])

    def test_final_owner_manifest_and_dataset_hash_guards(self):
        with tempfile.TemporaryDirectory()as folder:
            root,plan,summary,bindings=dataset(folder)
            runtime_plan=copy.deepcopy(plan);runtime_plan['source_commit']='b'*40
            (root/'runtime-plan.json').write_text(c._json(runtime_plan))
            job=dict(metadata=dict(uid='actual-job'),status=dict(conditions=[dict(type='Complete',status='True')]))
            pod=dict(metadata=dict(ownerReferences=[dict(kind='Job',uid='actual-job')]),status=dict(phase='Succeeded',
                containerStatuses=[dict(state=dict(terminated=dict(exitCode=0)))]))
            (root/'job.json').write_text(c._json(job));(root/'pod.json').write_text(c._json(pod))
            ref=lambda path:dict(path=str(path),sha256=c.digest(path))
            manifest=dict(schema=r.SCHEMA,original_root=str(root),files={k:ref(root/v)for k,v in r.FILES.items()},
                final_owner=dict(job=ref(root/'job.json'),pod=ref(root/'pod.json')),runtime_plan=ref(root/'runtime-plan.json'),
                original_reducer=ref(root/'original-reducer.py'))
            r.validate_inputs(manifest,expected_cells=2)
            with self.assertRaises(ValueError):r.validate_inputs(manifest)  # PUBLIC entry requires512
            runtime_plan['sampling_seed']+=1;(root/'runtime-plan.json').write_text(c._json(runtime_plan))
            manifest['runtime_plan']=ref(root/'runtime-plan.json')
            with self.assertRaises(ValueError):r.validate_inputs(manifest,expected_cells=2)
            pod['status']['containerStatuses'][0]['state']['terminated']['exitCode']=False
            with self.assertRaises(ValueError):r._owner_complete(job,pod)
            job['status']['conditions']=[]
            with self.assertRaises(ValueError):r._owner_complete(job,pod)
            row=next(r._records(root/'decisions.jsonl'))[0]
            with (root/row['tensor_path']).open('ab')as stream:stream.write(b'changed')
            with self.assertRaises(ValueError):r._load_row(root,row)
            (root/'physical.jsonl').write_text('{}\n')
            with self.assertRaises(ValueError):r._verify_file(manifest['files']['physical'])

    def test_frozen_legacy_bytes_before_new_routing_mode_and_no_substituted_source(self):
        with tempfile.TemporaryDirectory()as folder:
            root,plan,summary,bindings=dataset(folder,routing_mismatch=True)
            cls=r._frozen_reducer(bindings,reference=dict(path=str(root/'original-reducer.py'),sha256=c.digest(root/'original-reducer.py')))
            with self.assertRaises(TypeError):cls(source_bindings=bindings,comparison_mode='source_routing_coordinates')
            writer=c.Evidence(Path(folder)/'new');runtime=Runtime()
            try:out=r.reencode_records(runtime,root,plan,summary,bindings,root/'physical.jsonl',root/'decisions.jsonl',writer)
            finally:writer.close()
            self.assertEqual(out['comparison_mode'],'source_routing_coordinates')
            self.assertTrue(out['original_report_recomputed_exact']);self.assertEqual(out['original_counts']['joint_match'],4)
            self.assertEqual(out['counts']['joint_match'],4)
            self.assertEqual(out['switch_target_routing_coordinates']['raw_differing_views'],4)
            self.assertEqual(out['switch_target_routing_coordinates']['raw_differing_slots'],[4]*5)
            current=Path(r.__file__).with_name('device_observation_parity.py')
            with self.assertRaises(ValueError):r._frozen_reducer(bindings,reference=dict(path=str(current),sha256=c.digest(current)))
            # Equal-valued different JSON number types cannot count as byte-
            # exact original report reproduction. No new source input runs.
            summary['counts']['attempted']=8.0;runtime=Runtime();writer=c.Evidence(Path(folder)/'bad')
            try:
                with self.assertRaisesRegex(ValueError,'canonical bytes'):
                    r.reencode_records(runtime,root,plan,summary,bindings,root/'physical.jsonl',root/'decisions.jsonl',writer)
            finally:writer.close()
            self.assertEqual(runtime.calls,[])

    def test_enablement_no_runtime_and_no_native_sampler_constructor_calls(self):
        with patch.object(c,'prepare',side_effect=AssertionError('must not prepare')):
            with self.assertRaises(ValueError):r.run({},out='/fixture-root/fixture/not-created')
        tree=ast.parse(Path(r.__file__).read_text())
        forbidden={'sample','sample_chance_inputs','construct','pool_sets','pack_sets','game','step_with_chance',
            'OwningShowdownEnv','ChanceControl','compare_trace','captured_words','build_v5_model','choose_legal'}
        for call in (x for x in ast.walk(tree)if isinstance(x,ast.Call)):
            name=call.func.attr if isinstance(call.func,ast.Attribute)else call.func.id if isinstance(call.func,ast.Name)else''
            self.assertNotIn(name,forbidden)


if __name__=='__main__':unittest.main()
