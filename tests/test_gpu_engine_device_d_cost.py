"""Declared cost algebra/fake callbacks only; no model, world or game calls."""
from dataclasses import asdict,replace
import json
from pathlib import Path
import tempfile
import weakref
from types import SimpleNamespace as NS
import unittest
from typing import NamedTuple
from unittest.mock import patch
import jax.numpy as j
import numpy as np
from pokezero import v5_run as runs,v5_contract as c,v5_gumbel as g
from gpu_engine import device_d_cost as cost,v5_device_teacher as teacher,v5_device_rollout as rollout,v5_device_evaluation_bank as saved
from tests import test_v5_run as fixtures
from pokezero import v5_device_evaluation_bank as schema


class InertState(NamedTuple):
    turn:object


def plan():
    old=fixtures.plan('D');games=tuple(runs.Game(9000+i,'declared-'+str(i),20000+i,(2*i,2*i+1))for i in range(256))
    batches=tuple(runs.Batch(games[16*k:16*k+16],100+k,200+k,300+k,500,tuple(16*k+i for i in range(16)))for k in range(16))
    return replace(old,iterations=(batches,),max_requests=1024)


def inputs(self_moves=False):
    p=replace(plan(),self_moves=self_moves);provider=teacher.Provider.__new__(teacher.Provider);provider.plan=p
    provider.prepared=NS(source_sha256='d'*64,source_binding_json=json.dumps(dict(source_commit='1'*40,pool_metadata_sha256='e'*64)),
        source=NS(metadata=NS(source_hash='literal-original-source')),engine_tables=object(),
        catalog=NS(masks=NS(self_moves=self_moves)),
        observation_tables=NS(belief=NS(self_moves=object() if self_moves else None),features=NS(switch_legality='execution')))
    snapshot=runs.Snapshot(-1,'original.pt','2'*64,'current-source-d.npz','3'*64,runs._sha(p.model.metadata()))
    namespace=dict(source_commit='1'*40,source_sha256='d'*64,public_source_hash='literal-original-source',pool_sha256=p.pool_sha256,
        pool_metadata_sha256='e'*64,category_vocabulary_sha256=p.model.category_vocabulary_sha256,label_vocabulary_sha256=p.model.label_vocabulary.sha256)
    entries=[dict(selector=dict(stream=a.stream,frame=a.frame,owner=a.owner),status='SAVED',artifact={'path':'inert','sha256':'4'*64},reason=None)for a in cost.select(p)]
    # Keep an actual hash-bound declaration alive for this inert Provider.
    temporary=tempfile.TemporaryDirectory();weakref.finalize(provider,temporary.cleanup)
    directory=Path(temporary.name);path=directory/'declaration.json'
    doc=dict(schema=schema.DECLARATION,role='NONTRAINING_EVALUATION',stop_rule=schema.STOP_RULE,
        source_commit=namespace['source_commit'],source_sha256=namespace['source_sha256'],pool_sha256=p.pool_sha256,
        category_vocabulary_sha256=p.model.category_vocabulary_sha256,category_count=p.model.category_vocab_size,
        label_vocabulary=asdict(p.model.label_vocabulary),
        actors=[dict(archive=dict(path='/inert/bank-A.npz',sha256='5'*64),checkpoint_sha256='6'*64)]*2,
        batches=[asdict(b)for b in p.iterations[0]],max_requests=p.max_requests,output_directory=str(directory/'output'),
        training_roster_index=dict(path='/inert/roster.json',sha256='7'*64),cost_recipe_seed=p.selection_seed,
        cost_selectors=[entry['selector']for entry in entries])
    if self_moves:
        doc['self_moves']=namespace['self_moves']=True
    path.write_text(runs._json(doc))
    return provider,snapshot,dict(schema='pokezero.device_heldout_saved_roots.v1',namespace=namespace,cost_roots=entries,
        cost_recipe_seed=p.selection_seed,declaration=dict(path=str(path),sha256=runs._file_sha(path)))


class DeviceDCostTests(unittest.TestCase):
    def test_fixed40_selection_is_outcome_free_unique_streams_and_original_hash(self):
        p=plan();selected=cost.select(p)
        self.assertEqual(len(selected),40);self.assertEqual(len(set(a.stream for a in selected)),40)
        self.assertEqual([a.frame for a in selected],[frame for frame in cost.FRAMES for _ in range(10)])
        recipe=g.Recipe(p.selection_seed)
        self.assertTrue(all(recipe.selected(a)for a in selected))
        original={game.stream_id:i for i,game in enumerate(p.games)}
        self.assertTrue(all(a.owner==original[a.stream]%2 for a in selected))
        self.assertEqual(selected,cost.select(p))
        with self.assertRaises(ValueError):cost.select(replace(p,iterations=((replace(p.iterations[0][0],games=p.games[:20]),),)))

    def test_cost_plan_preserves_actual_saved_bank_and_strict_archive_loader(self):
        from tests import test_v5_phasec as phase
        p=plan();actual=cost.plan_from_bank(profile=phase.profile(),labels=phase.vocabulary(),category=phase.category(),
            batches=p.iterations[0],pool_sha256=p.pool_sha256,selection_seed=p.selection_seed,run_id='saved-bank-cost',max_requests=p.max_requests)
        self.assertIs(actual.iterations[0][0],p.iterations[0][0]);self.assertEqual(actual.pool_sha256,p.pool_sha256)
        self.assertEqual(actual.model.arm,'D');self.assertIsNone(actual.evaluation)
        snapshot=runs.Snapshot(-1,'genuine.pt','2'*64,'current-d.npz','3'*64,runs._sha(actual.model.metadata()))
        params=object()
        with patch.object(cost.v5_model,'load',return_value=(params,actual.model,{'current':'metadata'}))as load:
            result=cost.actor('literal-current-archive',snapshot=snapshot,plan=actual)
        self.assertIs(result[0],params)
        self.assertEqual(load.call_args.kwargs,dict(expected_archive_sha256=snapshot.archive_sha256,
            expected_checkpoint_sha256=snapshot.checkpoint_sha256,expected_category_vocabulary_sha256=actual.model.category_vocabulary_sha256,
            expected_label_vocabulary_sha256=actual.model.label_vocabulary.sha256,enable_v5=True))
        with patch.object(cost.v5_model,'load')as load:
            with self.assertRaises(ValueError):cost.actor('unused',snapshot=replace(snapshot,model_sha256='f'*64),plan=actual)
            load.assert_not_called()

    def test_saved_root_gates_prepare_the_bank_encoding_before_actor_admission(self):
        from tests import test_v5_phasec as phase
        from gpu_engine import d3_depth2_gate,d3_depthn_gate,d3_saved_root_gate,device_d_frame_parity
        from pokezero import v5_worker as worker

        provider,snapshot,index=inputs(True)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'runtime.json').write_text(json.dumps(dict(constructor_pool=dict(sha256=provider.plan.pool_sha256),memory_policy={})))
            (root/'prespec.json').write_text(json.dumps(dict(cost_run_id='saved-bank-cost')))
            (root/'cost-snapshot.json').write_text(json.dumps(asdict(snapshot)))
            with patch.object(worker,'_runtime_metadata',return_value=(phase.profile(),{},None,phase.category())), \
                 patch.object(worker,'_memory'),patch.object(worker,'_probe'),patch.object(worker,'_record',return_value=index), \
                 patch.object(worker,'prepare_device_runtime',return_value=(provider.prepared,None,None,None)) as prepare, \
                 patch.object(teacher,'Provider',return_value=provider) as make_provider, \
                 patch.object(cost,'run',side_effect=RuntimeError('cost reached')), \
                 patch.object(device_d_frame_parity,'run',side_effect=RuntimeError('parity reached')):
                args=NS(saved_roots=root,index_sha256='f'*64,champion_archive='champion.npz')
                with self.assertRaisesRegex(ValueError,'not threaded'):
                    d3_depthn_gate.load_roots(args)
                prepare.assert_not_called()
                argv=['--bank-root',str(root),'--index-sha256','f'*64,'--out',str(root/'out'),'--execution-source','1'*40]
                with self.assertRaisesRegex(RuntimeError,'parity reached'):
                    d3_saved_root_gate.main(argv)
                with self.assertRaisesRegex(RuntimeError,'cost reached'):
                    d3_depth2_gate.saved_root_requests(args,allow_self_moves=True)
                self.assertEqual(prepare.call_count,2)
                for prepared_call, provider_call in zip(prepare.call_args_list,make_provider.call_args_list,strict=True):
                    prepared_plan=prepared_call.args[0].plan
                    self.assertIs(prepared_plan.self_moves,True)
                    self.assertIs(provider_call.args[1],prepared_plan)

    def test_saved_bank_encoding_must_agree_before_loading_the_actor(self):
        provider,snapshot,index=inputs(True)
        with patch.object(cost,'actor',side_effect=RuntimeError('actor reached')) as actor:
            with self.assertRaisesRegex(RuntimeError,'actor reached'):
                cost.run(provider,snapshot,'unused',index,enable_cost=True)
            actor.assert_called_once()
        for mismatch in ('index','declaration','catalog','tables'):
            with self.subTest(mismatch=mismatch):
                provider,snapshot,index=inputs(True)
                if mismatch=='index':
                    del index['namespace']['self_moves']
                elif mismatch=='declaration':
                    path=Path(index['declaration']['path']);doc=json.loads(path.read_text())
                    del doc['self_moves'];path.write_text(runs._json(doc))
                    index['declaration']['sha256']=runs._file_sha(path)
                elif mismatch=='catalog':
                    provider.prepared.catalog.masks.self_moves=False
                else:
                    provider.prepared.observation_tables.belief.self_moves=None
                with patch.object(cost,'actor') as actor, self.assertRaisesRegex(ValueError,'self_moves differs'):
                    cost.run(provider,snapshot,'unused',index,enable_cost=True)
                actor.assert_not_called()

    def test_cold_first_p95_unknown_denominators_no_refill(self):
        values=[100.,*([2.]*19)]
        records=[dict(status='LABELED'if i%2 else'PROVIDER_REFUSED',label_seconds=x)for i,x in enumerate(values)]
        records.extend(dict(status='UNREACHED',label_seconds=None)for _ in range(20))
        report=cost.summarize(records)
        self.assertEqual(report['timed_provider_attempts'],20);self.assertEqual(report['usable_labeled'],10)
        self.assertEqual(report['cold_first_label_seconds'],100.);self.assertEqual(report['p95_label_seconds'],2.)
        self.assertEqual(report['full_roster_p95_upper_seconds'],'unbounded');self.assertEqual(report['cost_admission'],'INSUFFICIENT_USABLE_LABELS')
        self.assertEqual(report['warm_descriptive_p95_label_seconds'],2.)
        usable=[dict(status='LABELED',label_seconds=x)for x in values]
        usable.extend(dict(status='UNREACHED',label_seconds=None)for _ in range(20))
        self.assertEqual(cost.summarize(usable)['cost_admission'],'PASS')
        only_refusals=[dict(status='PROVIDER_REFUSED',label_seconds=0.)for _ in range(40)]
        self.assertEqual(cost.summarize(only_refusals)['cost_admission'],'INSUFFICIENT_USABLE_LABELS')
        self.assertIsNone(cost.summarize(only_refusals)['p95_label_seconds'])
        # Fast refusals must not lower the successful-label tail used by the
        # gate:40attempts may omit two slow values where20labels omit only one.
        mixed=[dict(status='LABELED',label_seconds=x)for x in ([2.]*18+[31.,100.])]
        mixed.extend(dict(status='PROVIDER_REFUSED',label_seconds=0.)for _ in range(20))
        self.assertEqual(cost.summarize(mixed)['p95_all_provider_attempt_seconds'],2.)
        self.assertEqual(cost.summarize(mixed)['p95_label_seconds'],31.)
        self.assertEqual(cost.summarize(mixed)['cost_admission'],'FAIL')
        bad=[dict(status='LABELED',label_seconds=31.)for _ in range(40)]
        self.assertEqual(cost.summarize(bad)['cost_admission'],'FAIL')
        with self.assertRaises(ValueError):cost.summarize(records[:-1])
        with self.assertRaises(ValueError):cost.summarize([dict(status='UNKNOWN-MALFORMED',label_seconds=None)]*40)
        with self.assertRaises(ValueError):cost.summarize([dict(status='LABELED',label_seconds=float('nan'))]*40)

    def test_actual_provider_frames_both_seats_archive_and_saved_slot_accounting(self):
        provider,snapshot,index=inputs();calls=[];seen=[];notifications=[];param=object()
        index['cost_roots'][-1].update(status='UNREACHED',artifact=None,reason='original game ended before frame24')
        def load(entry,index):
            a=entry['selector'];context=rollout.RootContext(InertState(j.asarray([a['frame']],j.int32)),j.zeros(1),j.asarray([a['stream']],j.int32),j.asarray([a['frame']],j.int32))
            return context,{'actual_bank_logits_are_NOT_D_logits':'UNUSED'}
        def observe(state,public):
            return tuple(NS(numeric_features=j.full((1,29,132),owner+.25),categorical_ids=j.full((1,29,41),owner,j.int32),
                token_type_ids=j.zeros((1,29),j.int32),attention_mask=j.ones((1,29),bool),legal_action_mask=j.ones((1,9),bool),error=j.zeros(1,j.int32))for owner in (0,1))
        def forward(p,columns,config,*,compute_dtype):
            self.assertIs(p,param);self.assertEqual(compute_dtype,'bfloat16');calls.append(float(columns['numeric_features'][0,0,0,0]))
            return NS(policy_logits=j.full((1,9),len(calls),j.float32),value=j.asarray([.2],j.float32),valid=j.asarray([True]),value_logits=j.zeros((1,101)))
        def label(roots,frames,bank,params):
            self.assertEqual(params,(param,));self.assertEqual(frames.requested.shape,(1,1,2))
            self.assertEqual(frames.raw_policy_logits.shape,(1,1,2,9));self.assertIsNone(frames.actions)
            self.assertTrue(frames.policy_valid.all());self.assertEqual(frames.numeric_features[0,0,1,0,0],1.25)
            owner=bank.learner_mask[0].index(True);address=dict(stream=bank.streams[0],frame=int(roots.frames[0,0]),owner=owner)
            seen.append(address);return [dict(address=address,status='REFUSED',refusal='actual explicit unknown world',improvement=None)]
        with patch.object(saved,'load_root',side_effect=load),\
                patch.object(cost,'actor',return_value=(param,dict(parameter_count=99)))as actor,patch.object(cost,'_observer',return_value=observe),\
                patch.object(cost.v5_model,'forward',side_effect=forward),patch.object(cost.jax,'jit',side_effect=lambda fn:fn),\
                patch.object(cost.jax,'block_until_ready',side_effect=lambda x:x),patch.object(cost,'request_seats',return_value=j.ones((1,2),bool)),\
                patch.object(provider,'label_chunk',side_effect=label):
            result=cost.run(provider,snapshot,'strict-current-source-archive',index,enable_cost=True,
                progress_callback=notifications.append)
        actor.assert_called_once();self.assertEqual(len(calls),78);self.assertEqual(len(seen),39)
        self.assertEqual(result['summary']['timed_provider_attempts'],39);self.assertEqual(result['summary']['usable_labeled'],0)
        self.assertEqual(result['summary']['dispositions'],{'PROVIDER_REFUSED':39,'UNREACHED':1})
        self.assertTrue(result['records'][0]['cold_first_label_call']);self.assertFalse(result['records'][1]['cold_first_label_call'])
        self.assertEqual(seen,[entry['selector']for entry in index['cost_roots'][:-1]])
        self.assertEqual(len(notifications),40)
        self.assertEqual(notifications,result['records'])
        self.assertEqual([r['ordinal']for r in notifications],list(range(40)))
        notifications[0]['provider_record']['refusal']='changed callback-owned copy'
        self.assertEqual(result['records'][0]['provider_record']['refusal'],'actual explicit unknown world')

    def test_foreign_namespace_or_changed_selector_refuses_before_model(self):
        provider,snapshot,index=inputs()
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        provider.prepared.observation_tables.features=NS(switch_legality='request')
        with patch.object(cost,'actor')as actor:
            with self.assertRaisesRegex(EngineMechanicsMismatch,r"^device_d_cost\.run:.*refuses player-view \('request'\) tables"):
                cost.run(provider,snapshot,'unused',index,enable_cost=True)
            actor.assert_not_called()
        provider.prepared.observation_tables.features=NS()
        with patch.object(cost,'actor')as actor:
            with self.assertRaisesRegex(EngineMechanicsMismatch,r"^device_d_cost\.run:.*must be exact 'execution' or 'request', got None"):
                cost.run(provider,snapshot,'unused',index,enable_cost=True)
            actor.assert_not_called()
        provider,snapshot,index=inputs()
        with patch.object(cost,'actor')as actor:
            with self.assertRaisesRegex(ValueError,'callback'):
                cost.run(provider,snapshot,'unused',index,enable_cost=True,progress_callback=True)
            actor.assert_not_called()
        provider,snapshot,index=inputs();index['namespace']['pool_sha256']='f'*64
        with patch.object(saved,'load_root'),patch.object(cost,'actor')as actor:
            with self.assertRaisesRegex(ValueError,'namespaces differ'):cost.run(provider,snapshot,'unused',index,enable_cost=True)
            actor.assert_not_called()
        provider,snapshot,index=inputs();index['cost_roots'].reverse()
        with patch.object(saved,'load_root'),patch.object(cost,'actor')as actor:
            with self.assertRaisesRegex(ValueError,'predeclared'):cost.run(provider,snapshot,'unused',index,enable_cost=True)
            actor.assert_not_called()

    def test_actual_declaration_hash_and_complete_batch_recipe_refuse_before_actor(self):
        mutations=('constructor','sampling','gender_seed','gender_domain','gender_roots','game','batch_order','pool','selection','index_seed','cap','hash','declared_recipe')
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                provider,snapshot,index=inputs();p=provider.plan;batches=list(p.iterations[0]);first=batches[0]
                if mutation in ('constructor','sampling','gender_seed','gender_domain','gender_roots','game'):
                    field={'constructor':'constructor_seed','sampling':'sampling_seed','gender_seed':'gender_seed',
                        'gender_domain':'gender_domain','gender_roots':'gender_root_ids','game':'games'}[mutation]
                    value=(tuple(x+1 for x in first.gender_root_ids)if mutation=='gender_roots'else
                        (replace(first.games[0],seed=first.games[0].seed+1),)+first.games[1:]if mutation=='game'else getattr(first,field)+1)
                    batches[0]=replace(first,**{field:value});provider.plan=replace(p,iterations=(tuple(batches),))
                elif mutation=='batch_order':provider.plan=replace(p,iterations=(tuple(reversed(batches)),))
                elif mutation=='pool':provider.plan=replace(p,pool_sha256='8'*64);index['namespace']['pool_sha256']='8'*64
                elif mutation=='selection':provider.plan=replace(p,selection_seed=p.selection_seed+1)
                elif mutation=='index_seed':index['cost_recipe_seed']+=1
                elif mutation=='cap':provider.plan=replace(p,max_requests=p.max_requests+1)
                else:
                    path=Path(index['declaration']['path']);doc=json.loads(path.read_text())
                    doc['batches'][0]['constructor_seed']+=1;path.write_text(runs._json(doc))
                    if mutation=='declared_recipe':index['declaration']['sha256']=runs._file_sha(path)
                with patch.object(cost,'actor')as actor:
                    with self.assertRaises(ValueError):cost.run(provider,snapshot,'unused',index,enable_cost=True)
                    actor.assert_not_called()

if __name__=='__main__':unittest.main()
