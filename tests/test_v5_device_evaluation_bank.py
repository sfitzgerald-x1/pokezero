"""Inert controllers/tensors only: no engine turn, actor or model execution."""
from contextlib import ExitStack
from dataclasses import asdict
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import jax
import jax.numpy as j
import numpy as np
from pokezero import v5_contract as c, v5_run as run, v5_evaluation as evaluation
from pokezero import v5_device_evaluation_bank as schema
from gpu_engine import state, engine_device_trackers as trackers, engine_device_observation as encoder
from gpu_engine import device_root_snapshot as snapshots, v5_device_evaluation_bank as producer
from gpu_engine import engine_device_damage_history as damage, engine_device_negative_items as negative
from gpu_engine import engine_device_public_port as public_port
from gpu_engine import engine_device_visible_belief as visible_belief
from gpu_engine.v5_device_rollout import RootContext
from gpu_engine.engine_device_public_hooks import Initialized, PublicStepResult
from gpu_engine.transition import StepResult


def artifact(path,value):
    path.write_text(run._json(value));return dict(path=str(path),sha256=run._file_sha(path))


def observation(b, offset=0):
    return encoder.Observation(j.full((b,29,132),offset,j.float32),j.zeros((b,29,41),j.int32),
        j.broadcast_to(j.asarray((0,)+(1,)*6+(2,)*6+(3,)*9+(5,)+(7,)*6,j.int32),(b,29)),
        j.ones((b,29),bool),j.broadcast_to(j.asarray([True,True]+[False]*7),(b,9)),
        j.broadcast_to(j.arange(1,6,dtype=j.int32),(b,5)),j.zeros(b,j.int32),
        j.arange(9,dtype=j.int32),j.broadcast_to(j.arange(4,dtype=j.int32),(b,4)))


def initial(b):
    s=state.empty_state(b)._replace(done=j.zeros(b,bool),species=j.ones((b,2,6),j.int32),
        hp=j.full((b,2,6),10,j.int32),max_hp=j.full((b,2,6),10,j.int32),level=j.full((b,2,6),50,j.int32))
    t=trackers.initialize(s)._replace(damage_history=damage.initialize(s),negative_items=negative.empty(b),public_port=public_port.initialize(b),
        mon_features={'unit_current':j.zeros((b,2,6),j.float32)})
    return Initialized(s,t)


def declaration(root):
    batches=[]
    for k in range(16):
        games=tuple(run.Game(1000+16*k+i,'unit-'+str(16*k+i),100+16*k+i,(32*k+2*i,32*k+2*i+1)) for i in range(16))
        batches.append(run.Batch(games,200+k,300+k,400+k,500,tuple(16*k+i for i in range(16))))
    games=tuple(g for batch in batches for g in batch.games)
    labels=c.LabelVocabulary('a'*64,('surf','recover'),(('swampert',2),))
    doc=dict(schema=schema.DECLARATION,role='NONTRAINING_EVALUATION',stop_rule=schema.STOP_RULE,
        source_commit='b'*40,source_sha256='c'*64,pool_sha256='d'*64,category_vocabulary_sha256='e'*64,
        category_count=100,label_vocabulary=asdict(labels),actors=[dict(archive=dict(path='/unit/archive.npz',sha256='f'*64),checkpoint_sha256='1'*64)]*2,
        batches=[asdict(b) for b in batches],max_requests=1024,output_directory=str(root/'output'),
        training_roster_index=dict(path='/unit/original-index.json',sha256='2'*64),cost_recipe_seed=17,
        cost_selectors=schema.cost_selectors(games,17))
    return artifact(root/'declaration.json',doc),doc,games,labels


class DeviceHeldoutBankTests(unittest.TestCase):
    def capture(self, root, enabled, *, encodings=None, catalog=None, tables=None, error=None):
        from typing import NamedTuple
        from gpu_engine import v5_device_backend
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source

        class _Eng(NamedTuple):
            tag: int

        class _Belief(NamedTuple):
            self_moves: object

        class _Features(NamedTuple):
            switch_legality: str = 'request'

        class _Obs(NamedTuple):
            belief: _Belief
            features: _Features = _Features()

        _, document, _, labels = declaration(root)
        if enabled:
            document['self_moves'] = True
        set_source.write_declaration(document, 'sets-24c80eef')
        mechanics_revision.write_declaration(document, ENGINE_MECHANICS_REVISION)
        document['actors'][1] = dict(archive=dict(path='/unit/second.npz', sha256='3' * 64), checkpoint_sha256='4' * 64)
        from test_engine_mechanics_guard import _real_december_sources
        dec_meta = dict(source_commit_label=ENGINE_MECHANICS_REVISION)
        set_source.write_declaration(dec_meta, 'sets-24c80eef')
        mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
        pool = NS(arrays=object(), metadata=lambda: dict(dec_meta))
        source, compiled_src = _real_december_sources()
        cat_obj = NS(source=compiled_src, vocabulary=NS(size=document['category_count']),
                     masks=NS(self_moves=enabled if catalog is None else catalog, switch_legality='request'))
        obs_obj = _Obs(_Belief(1 if (enabled if tables is None else tables) else None))
        with (patch.object(v5_device_backend.source_provenance, '_pool', return_value={'pool_sha256': document['pool_sha256']}),
              patch.object(v5_device_backend.transition, 'tables_from_metadata', return_value=_Eng(10)),
              patch.object(v5_device_backend.encoder, 'compile_tables', return_value=obs_obj),
              patch('pokezero.v5_phasec.category_binding', return_value=document['category_vocabulary_sha256'])):
            prepared = v5_device_backend.prepare(cat_obj, source, pool, source_commit=document['source_commit'],
                                                 mechanics_revision=ENGINE_MECHANICS_REVISION)
        document['source_sha256'] = prepared.source_sha256
        reference = artifact(root / 'capture.json', document)
        actors = [dict(dec_meta, **({'self_moves': True} if on else {})) for on in (encodings or (enabled, enabled))]
        directory = Path(document['output_directory'])
        with ExitStack() as stack:
            stack.enter_context(patch('gpu_engine.source_provenance._pool', return_value={'pool_sha256': prepared.pool_sha256}))
            stack.enter_context(patch.object(c, 'source_variant_census', return_value={'source_rows_sha256': labels.source_binding_sha256}))
            config = object()
            stack.enter_context(patch.object(producer.v5_model, 'load', side_effect=[
                (object(), config, meta) for meta in actors]))
            stack.enter_context(patch.object(producer.jax, 'jit', side_effect=lambda fn: fn))
            stack.enter_context(patch.object(producer.jax, 'block_until_ready', side_effect=lambda value: value))
            stack.enter_context(patch.object(producer.transition, 'state_from_pool'))
            stack.enter_context(patch.object(producer.transition, 'initialize_with_public'))
            stack.enter_context(patch('gpu_engine.engine_request_source._gender'))
            executor = stack.enter_context(patch.object(producer, 'make_executor'))
            stack.enter_context(patch.object(producer, '_collect_batch', return_value=['FAILED'] * 16))
            if error:
                with self.assertRaisesRegex(ValueError, error):
                    producer.collect(reference, prepared, pool, gender_policy=None)
                executor.assert_not_called()
                self.assertFalse(directory.exists())
                return
            # Unpatched collect refuses coherent December request-view tables BEFORE executor or directory creation.
            from gpu_engine import request_view
            from gpu_engine.mechanics_guard import EngineMechanicsMismatch
            with self.assertRaisesRegex(EngineMechanicsMismatch,
                                        r"^v5_device_evaluation_bank\.collect:.*refuses player-view \('request'\) tables"):
                producer.collect(reference, prepared, pool, gender_policy=None)
            executor.assert_not_called()
            self.assertFalse(directory.exists())
            # Historical serialization/namespace check on a narrowly scoped identity- and context-checked seam
            # (does not prove operational December bank collection).
            stack.enter_context(patch.object(producer.v5_model, 'load', side_effect=[
                (object(), config, meta) for meta in actors]))
            real_req = request_view.require_execution_view

            def allow_this_collect(obs, *, context):
                if obs is prepared.observation_tables and context == 'v5_device_evaluation_bank.collect':
                    return 'execution'
                return real_req(obs, context=context)

            with patch.object(request_view, 'require_execution_view', side_effect=allow_this_collect):
                artifacts = producer.collect(reference, prepared, pool, gender_policy=None)
        for name, kind in (('positions', schema.POSITIONS), ('siblings', schema.SIBLINGS)):
            header, rows = schema._records(artifacts[name], kind)
            self.assertEqual(len(rows), 1024)
            self.assertEqual('self_moves' in header, enabled)
            if enabled:
                self.assertIs(header['self_moves'], True)
        protocol = dict(artifacts, label_vocabulary_sha256=labels.sha256)
        self.assertIs(schema.resolve_device_bank(protocol, None).self_moves, enabled)
        index_path = directory / 'cost-root-index.json'
        index = json.loads(index_path.read_text())
        journal = json.loads((directory / 'journal.json').read_text())
        self.assertEqual(index['namespace'], journal['namespace'])
        self.assertEqual('self_moves' in index['namespace'], enabled)
        return protocol, reference, dict(path=str(index_path), sha256=run._file_sha(index_path))

    def test_capture_binds_encoding_in_both_headers_and_the_saved_root_namespace(self):
        from gpu_engine.device_rollout_truth import bank_manifest
        for enabled in (False, True):
            with self.subTest(self_moves=enabled), tempfile.TemporaryDirectory() as tmp:
                protocol, reference, index = self.capture(Path(tmp), enabled)
                config = dict(declaration=reference, positions=protocol['positions'], siblings=protocol['siblings'], root_index=index)
                manifest = bank_manifest(config, schema)[-1]
                self.assertIs(manifest.get('self_moves', False), enabled)
                if enabled:
                    for name in ('positions', 'siblings'):
                        path = Path(protocol[name]['path'])
                        lines = path.read_text().splitlines()
                        header = json.loads(lines[0])
                        del header['self_moves']
                        path.write_text('\n'.join([json.dumps(header), *lines[1:]]) + '\n')
                        protocol[name]['sha256'] = run._file_sha(path)
                    with self.assertRaisesRegex(ValueError, 'header encoding differs from the declaration'):
                        schema.resolve_device_bank(protocol, None)

    def test_capture_rejects_incoherent_catalog_tables_or_either_actor(self):
        for options, error in (
                (dict(catalog=False), 'prepared catalog self_moves'),
                (dict(tables=False), 'observation tables self_moves'),
                (dict(encodings=(False, True)), 'actor archive self_moves'),
                (dict(encodings=(True, False)), 'actor archive self_moves')):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                self.capture(Path(tmp), True, error=error, **options)

    def test_geometry_and_hash_selection_are_pre_outcome_and_exact(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);reference,doc,games,_=declaration(root)
            parsed,batches,actual,_=schema.declaration(reference)
            self.assertEqual(actual,games);self.assertEqual(len(batches),16)
            self.assertEqual(len(schema.selectors(games)),1024)
            self.assertEqual(len({s['stream'] for s in parsed['cost_selectors']}),40)
            self.assertEqual([sum(s['frame']==f for s in parsed['cost_selectors']) for f in schema.FRAMES],[10]*4)
            self.assertTrue(all(s['owner']==(s['stream']-1000)%2 for s in parsed['cost_selectors']))
            for change in ('selector','stream','team','cap','bool','string'):
                bad=copy.deepcopy(doc)
                if change=='selector':bad['cost_selectors'].reverse()
                if change=='stream':bad['batches'][1]['games'][0]['stream_id']=1000
                if change=='team':bad['batches'][1]['games'][0]['team_indices']=[0,33]
                if change=='cap':bad['max_requests']=100
                if change=='bool':bad['self_moves']=False
                if change=='string':bad['self_moves']='true'
                with self.subTest(change=change),self.assertRaises(ValueError):schema.declaration(artifact(root/'bad.json',bad))

    def test_typed_root_roundtrip_both_source_views_and_missing_history_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d);i=initial(3);row=2
            root=RootContext(producer._one(i.state,row),producer._one(i.trackers,row),j.asarray([77],j.int32),j.asarray([12],j.int32))
            views=tuple(producer._one_view(observation(3,n),row) for n in (1,2))
            fields=dict(observations=views,requested=j.ones((1,2),bool),policy_logits=j.zeros((1,2,9),j.float32),
                policy_finite=j.ones((1,2),bool),actions=j.asarray([[0,1]],j.int32))
            namespace={'unit':'source'};selector=dict(stream=77,frame=12,owner=0)
            ref=snapshots.save(directory/'root.npz',root,fields,namespace=namespace,selector=selector)
            entry=dict(selector=selector,status='SAVED',artifact=ref,reason=None)
            index=dict(schema=schema.ROOT_INDEX,namespace=namespace,cost_roots=[entry])
            restored,source=producer.load_root(entry,index)
            for a,b in zip(jax.tree.leaves(root),jax.tree.leaves(restored),strict=True):np.testing.assert_array_equal(a,b)
            self.assertIsNone(restored.public.visible_belief)
            np.testing.assert_array_equal(source['observations'][0].error_counts,np.arange(9))
            self.assertIsNone(restored.public.tendency)
            self.assertEqual(source['namespace'],namespace)
            with self.assertRaises(ValueError):producer.load_root(entry,dict(index,namespace={'unit':'other'}))
            # Genuine typed transport never silently fills a newly missing tail.
            with np.load(ref['path'],allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
            body=json.loads(arrays['metadata_json'].tobytes());body['root']['values'][1]['fields'].pop();body['root']['values'][1]['values'].pop()
            arrays['metadata_json']=np.frombuffer(json.dumps(body).encode(),np.uint8)
            bad=directory/'missing.npz';np.savez(bad,**arrays)
            forged=dict(entry,artifact=dict(path=str(bad),sha256=run._file_sha(bad)))
            with self.assertRaisesRegex(ValueError,'schema changed'):snapshots.load(forged,index)
            # Actual new carry class with its real default-zero pin fields;
            # never fill this missing tail while loading an older snapshot.
            pools=j.asarray([[0,0],[3,0]],j.uint32)
            tables=NS(species_initial_mask=pools,
                ability_mask=j.broadcast_to(pools[:,None],(2,2,2)),item_mask=j.broadcast_to(pools[:,None],(2,2,2)))
            public=root.public._replace(belief_mask=j.broadcast_to(pools[1],(1,2,6,2)))
            public=visible_belief.refresh(public,tables,1,root.state.active[:,1],True)
            current=root._replace(public=public)
            ref=snapshots.save(directory/'current.npz',current,fields,namespace=namespace,selector=selector)
            current_entry=dict(entry,artifact=ref)
            loaded,_=producer.load_root(current_entry,dict(index,cost_roots=[current_entry]))
            self.assertIs(type(loaded.public.visible_belief),visible_belief.State)
            self.assertFalse(bool(loaded.public.visible_belief.pin_active.any()))
            for a,b in zip(jax.tree.leaves(current),jax.tree.leaves(loaded),strict=True):np.testing.assert_array_equal(a,b)

    def test_controller_finite_dispositions_all_legal_siblings_and_no_outcome_copy(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ('roots','positions','games'):(root/name).mkdir()
            batch=run.Batch(tuple(run.Game(100+i,'u'+str(i),200+i,(2*i,2*i+1)) for i in range(3)),1,2)
            init=initial(3);seen=[]
            def query(s,p,streams,frames,params,sampling_seed):
                self.assertEqual(int(sampling_seed),batch.sampling_seed)
                return dict(observations=(observation(len(streams)),observation(len(streams),1)),
                    policy_logits=j.zeros((len(streams),2,9),j.float32),policy_finite=j.ones((len(streams),2),bool),
                    requested=j.ones((len(streams),2),bool),actions=j.zeros((len(streams),2),j.int32),
                    physical=j.zeros((len(streams),2),j.int32),input_valid=j.asarray([True,True,False]),chance=j.arange(len(streams),dtype=j.int32)[:,None])
            def advance(s,p,actions,chance):
                seen.append((np.asarray(actions),np.asarray(chance)))
                if len(s.done)==1:
                    # Child action0 terminates for the opposite seat; action1
                    # remains live. The ordinary game below terminates owner0.
                    terminal=actions[:,0]==0
                    after=s._replace(done=terminal,winner=j.where(terminal,1,-1))
                else:
                    after=s._replace(done=s.done|j.asarray([True,False,False]),winner=j.asarray([0,-1,-1],j.int32))
                return PublicStepResult(StepResult(after,j.zeros(len(s.done),bool),j.zeros(len(s.done),bool)),p)
            executor=producer.Executor(query,advance,lambda s,p:(observation(len(s.done)),observation(len(s.done))))
            cost={(100,0,0):dict(selector=dict(stream=100,frame=0,owner=0),status='UNREACHED',artifact=None,reason='notyet')}
            with patch.object(producer.encoder,'map_actions',side_effect=lambda obs,s,side,choice:choice):
                statuses=producer._collect_batch(executor,init,batch,[0,0,0],dict(max_requests=2),(),root,{},cost,0)
            self.assertEqual(statuses,['COMPLETE','CAPPED','REFUSED'])
            record=json.loads((root/'games/000.json').read_text())
            self.assertEqual(len(record['positions']),4);self.assertEqual(record['terminal']['winner'],0)
            children=record['siblings'][0]['branches'];self.assertEqual([b['action'] for b in children],[0,1])
            self.assertEqual(children[0]['terminal']['winner'],1);self.assertIsNone(children[1]['terminal'])
            self.assertEqual(record['positions'][1]['status'],'UNREACHED')
            self.assertEqual(cost[(100,0,0)]['status'],'SAVED')
            self.assertEqual(children[0]['chance_id'],children[1]['chance_id'])
            np.testing.assert_array_equal(seen[0][1],seen[1][1])
            self.assertEqual(len(list((root/'games').glob('*.json'))),3)

    def test_resolver_preserves_full_denominator_unknowns_and_actual_child_outcome(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);reference,doc,games,labels=declaration(root)
            selections=schema.selectors(games);positions=[];groups=[]
            for selector in selections:
                p,g=producer._unknown(selector,'UNREACHED','fixed-selector-unreached');positions.append(p);groups.append(g)
            literal=producer._observation(observation(1));selector=selections[0]
            positions[0]=dict(selector=selector,status='OBSERVED',root_id='root',world_id='world',observation=literal,
                terminal=dict(status='COMPLETE',done=True,winner=0),reason=None)
            group=dict(selector=selector,status='OBSERVED',root_id='root',world_id='world',chance={'draws':[1,2]},reply=1,branches=[])
            group['chance_id']=schema.digest(group['chance'])
            for action in (0,1):
                group['branches'].append(dict(action=action,root_id='root',world_id='world',chance_id=group['chance_id'],reply=1,
                    status='COMPLETE' if action==0 else 'OBSERVED',terminal=dict(done=True,winner=1) if action==0 else None,
                    observation=None if action==0 else literal,reason=None))
            groups[0]=group
            header=dict(split='PHASE_C_FIXED_HELDOUT',rows=1024,device_bank=reference,device_source=doc['source_commit'],
                category_vocabulary_sha256=doc['category_vocabulary_sha256'],label_vocabulary_sha256=labels.sha256,category_count=100)
            def write(name,kind,rows):
                path=root/name;path.write_text(''.join(run._json(x)+'\n' for x in [dict(header,schema=kind),*rows]));return dict(path=str(path),sha256=run._file_sha(path))
            protocol=dict(positions=write('positions.jsonl',schema.POSITIONS,positions),siblings=write('siblings.jsonl',schema.SIBLINGS,groups),label_vocabulary_sha256=labels.sha256,batch_size=4,bins=4)
            data=schema.resolve_device_bank(protocol,None)
            self.assertEqual(len(data.positions),1024);self.assertEqual(data.positions[0][2],1)
            self.assertEqual(sum(o is not None for _,o,_ in data.positions),1)
            self.assertEqual(data.groups[0]['branches'][0]['terminal']['winner'],1)
            self.assertIs(evaluation._capture_resolver(protocol).resolve_original_capture,schema.resolve_device_bank)
            self.assertEqual(evaluation._capture_resolver().__name__,'pokezero.v5_evaluation_capture')
            # Arithmetic/namespace plumbing through the actual resolver with
            # an inert value function; never run a neural model.
            config=NS(label_vocabulary=labels,category_vocabulary_sha256=doc['category_vocabulary_sha256'],category_vocab_size=100)
            factory=NS(config=config,forward=lambda inputs:NS(valid=np.ones(len(inputs['categorical_ids']),bool),value=np.zeros(len(inputs['categorical_ids']))))
            with patch('gpu_engine.v5_live_protocol.check_factory'),patch.object(producer.v5_model,'prepare_inputs',side_effect=lambda inputs,config:inputs):
                measured=schema.evaluate_device_bank(protocol,factory,data)
            self.assertEqual(measured['known_outcomes'],1);self.assertEqual(measured['unknown_outcomes'],1023)
            self.assertEqual(measured['outcome_rmse'],1.);self.assertEqual(measured['scored_sibling_groups'],1)
            self.assertEqual(measured['top_two_rows'][0]['values'],[-1.,0.])
            self.assertEqual(measured['actual_ranking_accuracy'],'UNMEASURED_NO_MATCHED_TERMINAL_CONTINUATIONS')
            for change in ('omitted','chance','copiedwinner','unknownterminal'):
                bad=copy.deepcopy(groups)
                if change=='omitted':bad[0]['branches'].pop()
                if change=='chance':bad[0]['branches'][1]['chance_id']='different'
                if change=='copiedwinner':bad[0]['branches'][0]['terminal']['winner']=True
                if change=='unknownterminal':bad[0]['branches'][1]['terminal']=dict(done=True,winner=0)
                altered=dict(protocol,siblings=write('bad.jsonl',schema.SIBLINGS,bad))
                with self.subTest(change=change),self.assertRaises(ValueError):schema.resolve_device_bank(altered,None)

    def test_actual_executor_call_contract_uses_inert_original_api_seams(self):
        # Traces this producer's actual query only, replacing every physical,
        # encoder and neural implementation with explicit UNIT functions.
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        init=initial(2)
        req_prepared=NS(engine_tables=object(),observation_tables=NS(belief=None,features=NS(switch_legality='request')))
        with patch.object(producer.jax,'jit',side_effect=AssertionError('must refuse before JIT construction')):
            with self.assertRaisesRegex(EngineMechanicsMismatch,
                                        r"^v5_device_evaluation_bank\.make_executor:.*refuses player-view \('request'\) tables"):
                producer.make_executor(req_prepared,object())
        prepared=NS(engine_tables=object(),observation_tables=NS(belief=None,features=NS(switch_legality='execution')))
        calls=[]
        def fake_forward(params,inputs,config,*,compute_dtype):
            calls.append(compute_dtype);b=len(inputs['categorical_ids'])
            return NS(policy_logits=j.zeros((b,9),j.float32),value=j.zeros(b),value_logits=None,valid=j.ones(b,bool))
        with patch.object(producer.transition,'action_mask',return_value=j.ones((2,2,9),bool)), \
                patch.object(producer.sampling,'request_seats',return_value=j.ones((2,2),bool)), \
                patch.object(producer.trackers,'readout',return_value=None), \
                patch.object(producer.encoder,'encode',side_effect=lambda *a,**kw:observation(2)), \
                patch.object(producer.v5_model,'forward',side_effect=fake_forward), \
                patch.object(producer.encoder,'map_actions',side_effect=lambda obs,s,side,choice:choice), \
                patch.object(producer.transition,'sample_chance_inputs',return_value=j.ones((2,2),j.int32)):
            executor=producer.make_executor(prepared,object())
            streams=j.asarray([3,4]);frames=j.asarray([0,12])
            outputs=[]
            for seed in (9,10):
                result=jax.block_until_ready(executor.query(init.state,init.trackers,streams,frames,({},{}),j.asarray(seed,j.uint32)))
                keys=producer.sampling.sample_keys(streams,frames,sampling_seed=seed)
                safe=j.broadcast_to(j.asarray([0.,0.]+[-j.inf]*7),(4,9))
                expected=jax.vmap(jax.random.categorical)(keys.reshape(-1,2),safe).reshape(2,2)
                np.testing.assert_array_equal(result['actions'],expected)
                outputs.append(result)
        # Same shapes with a changed declared seed use the same traced code;
        # no whole actor tree or result is cached by game/seat.
        self.assertEqual(calls,['bfloat16','bfloat16']);self.assertEqual(result['actions'].shape,(2,2))
        np.testing.assert_array_equal(result['input_valid'],True)


if __name__=='__main__':unittest.main()
