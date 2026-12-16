import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from pokezero import rollout_truth as t
from gpu_engine import device_rollout_truth as producer
from gpu_engine.device_rollout_truth_score import backup_from_grid

SEL=dict(stream=7,frame=4,owner=1)

def full(value):return [dict(replicate=i,status='COMPLETE',outcome=value,requests=3,reason=None)for i in range(64)]

class MetricsTests(unittest.TestCase):
 def test_real_serialized_vocabulary_has_computed_not_stored_digest(self):
  from dataclasses import asdict
  from pokezero.v5_contract import LabelVocabulary
  vocabulary=LabelVocabulary('a'*64,('tackle',),(('ditto',1),))
  metadata=asdict(vocabulary)
  self.assertNotIn('sha256',metadata)
  self.assertEqual(producer.label_vocabulary_sha256(metadata),vocabulary.sha256)
 def test_recipe_is_fixed_by_branch_and_replicate_not_head_or_result(self):
  r=t.Recipe(2103300000)
  a=r.keys(SEL,1,2,'a'*64)
  self.assertEqual(a,t.Recipe(2103300000).keys(dict(SEL),1,2,'a'*64));self.assertEqual(len(a),64)
  self.assertEqual(len(set(a)),64);self.assertNotEqual(a,r.keys(SEL,2,2,'a'*64))
  with self.assertRaises(ValueError):t.Recipe(1,rollouts=63)
 def test_no_survivor_renormalization_and_nonterminal_outcome_refuses(self):
  r=full(1);r[0]=dict(replicate=0,status='CAPPED',outcome=None,requests=9,reason='cap')
  s=t.summarize_rollouts(r);self.assertIsNone(s['value']);self.assertEqual(s['upper'],1);self.assertEqual(s['lower'],62/64)
  r[0]['outcome']=1
  with self.assertRaises(ValueError):t.summarize_rollouts(r)
  with self.assertRaises(ValueError):t.summarize_rollouts(r[:-1])
 def test_brier_uses_terminal_distribution_not_squared_mean(self):
  c=t.calibration([0],[[1,-1]*32]);self.assertEqual(c['brier'],.25);self.assertEqual(c['ece'],0)
  self.assertAlmostEqual(t.spearman([1,2,2,4],[1,3,3,4]),1)
  self.assertIsNone(t.spearman([1,1],[2,2]))
 def test_actual_missing_root_and_child_stay_in_denominator(self):
  roots=[dict(selector=SEL,prediction=1.,outcome=1,backup=1.),dict(selector=dict(stream=8,frame=4,owner=0),prediction=None,outcome=None)]
  kids=[dict(selector=SEL,action=0,prediction=1.,rollouts=full(1)),dict(selector=SEL,action=1,prediction=-1.,rollouts=full(-1))]
  m=t.metrics(roots,kids)
  self.assertEqual(m['root_unknown'],1);self.assertEqual(m['top_two']['unknown_groups'],1)
  self.assertEqual(m['top_two']['resolution'],1);self.assertEqual(m['decision'],'UNKNOWN_INCOMPLETE_DENOMINATOR')
  kids[0]['rollouts']=producer.missing(t.Recipe(3),'missing')
  m=t.metrics(roots,kids);self.assertEqual(m['child_unknown'],1);self.assertEqual(m['child_known'],1)
 def test_top_two_truth_rank_gap_and_backup_must_improve(self):
  roots=[dict(selector=SEL,prediction=0.,outcome=1,backup=1.)]
  kids=[dict(selector=SEL,action=0,prediction=1.,rollouts=full(1)),dict(selector=SEL,action=1,prediction=-1.,rollouts=full(-1))]
  m=t.metrics(roots,kids);self.assertEqual(m['decision'],'PASS');self.assertTrue(m['bars']['backup_lower'])
  self.assertEqual(m['top_two']['gap_units'],'expected_outcome[-1,1]');self.assertEqual(m['top_two']['primary_gap'],.05)
  self.assertTrue(m['top_two_probability_gap_05_sensitivity']['not_a_bar'])
  kids[0]['prediction'],kids[1]['prediction']=-1.,1.
  self.assertEqual(t.metrics(roots,kids)['decision'],'FAIL')
 def test_game_clustered_split_never_splits_frames_or_children(self):
  selectors=[dict(stream=i,frame=f,owner=i%2)for i in range(200)for f in (0,4,12,24)]
  p=t.partition(selectors,seed=500)
  self.assertEqual(len(p),200);self.assertEqual(set(p.values()),{'train','validation','test'})
  self.assertEqual(p,t.partition(list(reversed(selectors)),seed=500))
 def test_all_replies_backup_no_refusal_reweight_and_terminal_value(self):
  rows=[dict(action=a,reply=r,weight=.25 if r==0 else.75,status='OBSERVED',terminal_value=None)for a in (0,1)for r in (0,1)]
  g=dict(status='OBSERVED',rows=rows,own_actions=[0,1],replies=[0,1],reply_weights=[.25,.75])
  self.assertAlmostEqual(backup_from_grid(g,[1.,-1.,0.,1.]),.75)
  self.assertIsNone(backup_from_grid(g,[1.,None,0.,1.]))
  rows[0].update(status='COMPLETE',terminal_value=-1)
  self.assertAlmostEqual(backup_from_grid(g,[1.,-1.,0.,1.]),.75)
  rows[2]['weight']=.5
  with self.assertRaises(ValueError):backup_from_grid(g,[1.,-1.,0.,1.])
 def test_root_acceptance_requires_both_digests_and_literal_public(self):
  class Bank:
   _host=staticmethod(lambda x:x)
   _observation=staticmethod(lambda x:x)
  s={'hp':[2]};p={'revealed':[3]};v={'numeric':[.1]}
  world=t.digest(s);root=t.digest(dict(selector=SEL,world=world,public=p))
  position=dict(world_id=world,root_id=root,observation=v)
  self.assertTrue(producer.accept_root(s,p,v,SEL,position,Bank,t))
  for k in ('world_id','root_id','observation'):
   bad=dict(position);bad[k]='foreign'
   self.assertFalse(producer.accept_root(s,p,v,SEL,bad,Bank,t))
 def test_disabled_collection_does_not_load_inputs_or_original_modules(self):
  with self.assertRaises(ValueError):producer.collect(None,None,None)


class InertContinuationTests(unittest.TestCase):
 def test_actual_batch_controller_both_owners_cap_refusal_and_terminal(self):
  # Only array/control operations; every model/chance/transition callback here
  # is inert. No real engine step or actual forward is called.
  import jax
  import jax.numpy as j
  import numpy as np
  from typing import NamedTuple
  class S(NamedTuple):done:object;winner:object;keys:object;turns:object
  class Step(NamedTuple):state:object;invalid_actions:object
  class Out(NamedTuple):step:object;trackers:object
  source=S(j.asarray([False]),j.asarray([0]),j.zeros((1,2),j.uint32),j.asarray([0]))
  actor=object.__new__(producer.RawExecutor);seen=[]
  actor.policy_keys=lambda p,n:p[:,None,:].repeat(2,axis=1)
  actor.chance=lambda s:j.zeros((len(s.done),),j.int32)
  def query(s,p,k):
   seen.append((np.asarray(s.keys).copy(),np.asarray(s.done).copy()))
   valid=np.ones(len(s.done),bool);valid[0]=False
   return None,None,j.zeros((len(s.done),2),j.int32),j.asarray(valid)
  actor.query=query
  def advance(s,p,a,c):
   ticks=s.turns+1
   # First child completes with seat0 winner; second child reaches cap.
   complete=j.arange(len(s.done))<64
   return Out(Step(s._replace(done=s.done|complete,winner=j.zeros_like(s.winner),turns=ticks),j.zeros(len(s.done),bool)),p)
  actor.advance=advance
  kids=[dict(state=source,public=j.zeros((1,1)),selector=dict(SEL,owner=owner),action=0,reply=1,chance_id='a'*64)for owner in (0,1)]
  rows=actor.continuation_batch(kids,t.Recipe(3,max_requests=2))
  self.assertEqual(len(rows),2);self.assertEqual(len(seen[0][0]),2048)
  self.assertTrue(seen[0][1][128:].all())
  self.assertEqual(rows[0][0]['status'],'REFUSED');self.assertEqual(rows[0][1]['outcome'],1)
  self.assertTrue(all(r['status']=='CAPPED'and r['outcome']is None for r in rows[1]))
  self.assertTrue(np.array_equal(np.asarray(source.keys),np.zeros((1,2),np.uint32)))
  self.assertTrue(np.asarray(seen[1][1])[:64].all())
  seen.clear()
  recipe=t.Recipe(3,max_requests=2)
  mixed=actor.continuation_batch([None,kids[1],None],recipe)
  self.assertIsNone(mixed[0]);self.assertIsNone(mixed[2]);self.assertEqual(len(mixed[1]),64)
  self.assertTrue(seen[0][1][:64].all());self.assertFalse(seen[0][1][64:128].any());self.assertTrue(seen[0][1][128:].all())
  declared=recipe.keys(kids[1]['selector'],0,1,'a'*64)
  expected=np.asarray(jax.vmap(jax.random.PRNGKey)(j.asarray([x[0]for x in declared],j.uint32)))
  self.assertTrue(np.array_equal(seen[0][0][64:128],expected))

class ManifestTests(unittest.TestCase):
 def test_actual_counts_are_reported_even_when_human_brief_differs(self):
  import tempfile,json,hashlib
  from pathlib import Path
  from types import SimpleNamespace
  from unittest.mock import Mock
  declaration={'path':'/immutable/declaration','sha256':'b'*64}
  config=dict(declaration=declaration,positions={},siblings={})
  positions=[dict(status='OBSERVED'if i<1000 else'REFUSED',terminal=dict(status='COMPLETE'))for i in range(1024)]
  groups=[dict(branches=[{}]if i<900 else[])for i in range(1024)]
  header=dict(device_bank=declaration)
  decl=dict(source_commit='a'*40,source_sha256='c'*64,pool_sha256='d'*64,actors=[])
  fake=SimpleNamespace(POSITIONS='p',SIBLINGS='s',declaration=lambda ref:(decl,None,range(256),SimpleNamespace(sha256='e'*64)),
   _records=lambda ref,kind:(header,positions if kind=='p'else groups),resolve_device_bank=lambda *a:None)
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'index.json'
   index=dict(declaration=declaration,namespace=dict(source_commit='a'*40),cost_roots=[])
   p.write_text(json.dumps(index))
   config['root_index']=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
   manifest=producer.bank_manifest(config,fake)[-1]
   self.assertNotIn('self_moves',manifest)
   header['self_moves']=True
   with self.assertRaisesRegex(ValueError,'bank header self_moves differs'):
    producer.bank_manifest(config,fake)
   decl['self_moves']=True
   with self.assertRaisesRegex(ValueError,'saved-root index self_moves differs'):
    producer.bank_manifest(config,fake)
   index['namespace']['self_moves']=True
   p.write_text(json.dumps(index))
   config['root_index']['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
   self.assertIs(producer.bank_manifest(config,fake)[-1]['self_moves'],True)
  self.assertEqual(manifest['declared_slots'],1024);self.assertEqual(manifest['declared_children'],900)
  self.assertEqual(manifest['brief_comparison']['actual_minus_reported_children'],900-8378)
 def test_all_five_test_folds_are_disjoint_from_fit_and_validation(self):
  selectors=[dict(stream=i,frame=f,owner=i%2)for i in range(256)for f in (0,4,12,24)]
  test_counts={i:0 for i in range(256)}
  for k in range(5):
   p=t.partition(selectors,seed=42,holdout_fold=k)
   for i,r in p.items():test_counts[i]+=int(r=='test')
  self.assertEqual(set(test_counts.values()),{1})

class ReconstructionControllerTests(unittest.TestCase):
 def test_actual_prefix_controller_stops_each_row_at_last_needed_selector(self):
  import jax
  import jax.numpy as j
  import numpy as np
  from typing import NamedTuple
  from unittest.mock import patch
  from gpu_engine import transition,v5_device_backend,v5_model,engine_request_source
  from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
  from pokezero import mechanics_revision,set_source
  class _Eng(NamedTuple):tag:int
  class _Obs(NamedTuple):belief:object
  class S(NamedTuple):done:object;counter:object
  class View(NamedTuple):numeric:object
  class Init(NamedTuple):state:object;trackers:object
  class Step(NamedTuple):state:object;invalid_actions:object
  class Out(NamedTuple):step:object;trackers:object
  counter=[];published=[]
  def query(s,p,streams,frames,params,seed):
   view=View(s.counter[:,None])
   return dict(input_valid=j.ones(16,bool),requested=j.ones((16,2),bool),observations=(view,view),actions=j.zeros((16,2),j.int32),policy_logits=j.zeros((16,2,9)),policy_finite=j.ones((16,2),bool),physical=j.zeros((16,2),j.int32),chance=j.zeros(16,j.int32))
  def advance(s,p,a,c):
   active=~np.asarray(s.done);counter.append(active.copy())
   return Out(Step(s._replace(counter=s.counter+(~s.done).astype(j.int32)),j.zeros(16,bool)),p)
  fakebank=SimpleNamespace(make_executor=lambda *a:SimpleNamespace(query=query,advance=advance),
   _one=lambda x,row:jax.tree.map(lambda a:a[row:row+1],x),_one_view=lambda x,row:View(x.numeric[row:row+1]))
  snapshots=SimpleNamespace(SOURCE_FIELDS=('observations','requested','policy_logits','policy_finite','actions'),save=lambda path,context,fields,**kw:(published.append((int(context.streams[0]),int(context.frames[0])))or dict(path=str(path),sha256='a'*64)))
  positions=[]
  for r in range(16):
   for frame in (0,4,12,24):positions.append(dict(selector=dict(stream=r,frame=frame,owner=0),status='OBSERVED'if r or frame==0 else'REFUSED'))
  batch=SimpleNamespace(games=[SimpleNamespace(team_indices=(2*i,2*i+1),stream_id=i)for i in range(16)],constructor_seed=1,sampling_seed=2,gender_seed=3,gender_domain=4,gender_root_ids=range(16))
  decl=dict(actors=[dict(archive=dict(path='unused',sha256='a'*64),checkpoint_sha256='b'*64)],category_vocabulary_sha256='c'*64,label_vocabulary=dict(source_binding_sha256='d'*64,moves=('tackle',),species_variants=(('ditto',1),)))
  set_source.write_declaration(decl,'sets-24c80eef')
  mechanics_revision.write_declaration(decl,ENGINE_MECHANICS_REVISION)
  actor_meta={}
  set_source.write_declaration(actor_meta,'sets-24c80eef')
  mechanics_revision.write_declaration(actor_meta,ENGINE_MECHANICS_REVISION)
  dec_hash=set_source.lineage('sets-24c80eef').source_hash
  from gpu_engine import request_view
  from gpu_engine.mechanics_guard import EngineMechanicsMismatch
  from test_engine_mechanics_guard import _real_december_sources
  class _Feat1(NamedTuple):switch_legality:str='request'
  class _ObsReq1(NamedTuple):belief:object;features:_Feat1=_Feat1()
  pool_meta=dict(actor_meta,source_commit_label=ENGINE_MECHANICS_REVISION)
  src_obj,compiled_src=_real_december_sources()
  cat_obj=SimpleNamespace(source=compiled_src,vocabulary=SimpleNamespace(size=16),masks=SimpleNamespace(self_moves=False,switch_legality='request'))
  with (patch.object(v5_device_backend.source_provenance,'_pool',return_value={'pool_sha256':'p'*64}),
        patch.object(v5_device_backend.transition,'tables_from_metadata',return_value=_Eng(1)),
        patch.object(v5_device_backend.encoder,'compile_tables',return_value=_ObsReq1(None)),
        patch('pokezero.v5_phasec.category_binding',return_value='c'*64)):
   prepared=v5_device_backend.prepare(cat_obj,src_obj,SimpleNamespace(metadata=lambda:dict(pool_meta)),source_commit='a'*40,mechanics_revision=ENGINE_MECHANICS_REVISION)
  with patch.object(v5_model,'load',return_value=(None,None,actor_meta)):
   with self.assertRaisesRegex(EngineMechanicsMismatch,r"^device_rollout_truth\.reconstruct:.*refuses player-view \('request'\) tables"):
    producer.reconstruct(prepared,SimpleNamespace(arrays={}),None,decl,[batch],positions,dict(namespace={}),__import__('pathlib').Path('/unused'),fakebank,SimpleNamespace(FRAMES=(0,4,12,24)),snapshots)
  self.assertEqual(counter,[]);self.assertEqual(published,[])
  real_req=request_view.require_execution_view
  def allow_this_reconstruct(obs,*,context):
   if obs is prepared.observation_tables and context=='device_rollout_truth.reconstruct':return 'execution'
   return real_req(obs,context=context)
  with patch.object(request_view,'require_execution_view',side_effect=allow_this_reconstruct),patch.object(v5_model,'load',return_value=(None,None,actor_meta)),patch.object(transition,'state_from_pool',return_value=S(j.zeros(16,bool),j.zeros(16,j.int32))),patch.object(transition,'initialize_with_public',side_effect=lambda s,*a,**k:Init(s,j.zeros((16,1)))),patch.object(engine_request_source,'_gender',side_effect=lambda s,*a:s),patch.object(producer,'accept_root',return_value=True):
   entries=producer.reconstruct(prepared,SimpleNamespace(arrays={}),None,decl,[batch],positions,dict(namespace={}),__import__('pathlib').Path('/unused'),fakebank,SimpleNamespace(FRAMES=(0,4,12,24)),snapshots)
  self.assertEqual(len(counter),24);self.assertTrue(all(not a[0]for a in counter))
  self.assertEqual([x for x in published if x[0]==0],[(0,0)])
  self.assertEqual(sum(e['status']=='SAVED'for e in entries),61)
  self.assertEqual(len(entries),64)

class SelfMovesTests(unittest.TestCase):
 def test_original_off_bank_accepts_frozen_encoder_contract(self):
  from unittest.mock import Mock,patch
  from pokezero import category_vocab,dex,live_protocol_actor,mechanics_revision,randbat,set_source
  from gpu_engine import public_belief,source_provenance,v4_encoder,v5_device_backend
  from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
  decl=dict(source_commit='a'*40,source_sha256='b'*64,pool_sha256='c'*64,category_vocabulary_sha256='d'*64)
  set_source.write_declaration(decl,'sets-24c80eef')
  mechanics_revision.write_declaration(decl,ENGINE_MECHANICS_REVISION)
  runtime=dict(source_commit=decl['source_commit'],memory_policy={},
               showdown=dict(root='/original',commit=ENGINE_MECHANICS_REVISION),
               set_source=dict(name='sets-24c80eef',root='/original'),
               mechanics_revision=ENGINE_MECHANICS_REVISION,
               constructor_pool=dict(path='original-pool'))
  vocabulary=dict(tokens=(),oov_buckets=0,aliases={})
  contract=live_protocol_actor.ActorContract.for_set_source('sets-24c80eef',mechanics_revision=ENGINE_MECHANICS_REVISION)
  source=SimpleNamespace(metadata=SimpleNamespace(source_hash=contract.belief_set_source_hash))
  worker=Mock()
  worker._runtime_metadata.return_value=(None,vocabulary,'gender',None)
  worker.declared_tables.return_value=SimpleNamespace(world=SimpleNamespace(source=source))
  catalog=SimpleNamespace(masks=SimpleNamespace())
  prepared=SimpleNamespace(source_sha256=decl['source_sha256'],pool_sha256=decl['pool_sha256'],
      category_sha256=decl['category_vocabulary_sha256'],observation_tables=SimpleNamespace(belief=None))
  with patch.object(producer,'read',return_value=runtime),patch.object(category_vocab,'CategoryVocabulary'), \
       patch.object(dex,'load_showdown_dex_cached'),patch.object(randbat,'load_gen3_randbat_source_cached'), \
       patch.object(public_belief,'compile_source'), \
       patch.object(v4_encoder,'compile_encoder',return_value=catalog) as compile_encoder, \
       patch.object(source_provenance,'load_constructor_pool',return_value='pool'), \
       patch.object(v5_device_backend,'prepare',return_value=prepared):
   self.assertEqual(producer.prepare_original(worker,decl,{}),(prepared,'pool','gender'))
   self.assertEqual(compile_encoder.call_args.kwargs['feature_masks'],contract.encoder_masks())

 def test_truth_actor_encodes_off_and_grid_views_follow_the_bank(self):
  from typing import NamedTuple
  from types import SimpleNamespace as Namespace
  from unittest.mock import patch
  import jax
  import jax.numpy as j
  from gpu_engine import benchmark_device_selfplay as sample, champion, engine_device_observation as obs
  from gpu_engine import engine_device_trackers as public, transition, v5_device_backend
  from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
  from pokezero import mechanics_revision, set_source
  class _Eng(NamedTuple):tag:int
  class _Obs(NamedTuple):belief:object
  archive=dict(path='unused',sha256='a'*64)
  meta=dict(weights_archive_sha256=archive['sha256'],checkpoint_sha256=t.CHAMPION)
  set_source.write_declaration(meta,'sets-24c80eef')
  mechanics_revision.write_declaration(meta,ENGINE_MECHANICS_REVISION)
  config=Namespace(tokens=23,vocabulary=32)
  dec_hash=set_source.lineage('sets-24c80eef').source_hash
  from gpu_engine import request_view
  from gpu_engine.mechanics_guard import EngineMechanicsMismatch
  from test_engine_mechanics_guard import _real_december_sources
  class _Feat2(NamedTuple):switch_legality:str='request'
  class _ObsReq2(NamedTuple):belief:object;features:_Feat2=_Feat2()
  pool_meta=dict(meta,source_commit_label=ENGINE_MECHANICS_REVISION)
  src_obj,compiled_src=_real_december_sources()
  cat_obj=Namespace(source=compiled_src,vocabulary=Namespace(size=32),masks=Namespace(self_moves=True,switch_legality='request'))
  with (patch.object(v5_device_backend.source_provenance,'_pool',return_value={'pool_sha256':'p'*64}),
        patch.object(v5_device_backend.transition,'tables_from_metadata',return_value=_Eng(2)),
        patch.object(v5_device_backend.encoder,'compile_tables',return_value=_ObsReq2(None)),
        patch('pokezero.v5_phasec.category_binding',return_value='c'*64)):
   prepared=v5_device_backend.prepare(cat_obj,src_obj,Namespace(metadata=lambda:dict(pool_meta)),source_commit='a'*40,mechanics_revision=ENGINE_MECHANICS_REVISION)
  with patch.object(champion,'load',return_value=({},config,meta)):
   with self.assertRaisesRegex(EngineMechanicsMismatch,r"^device_rollout_truth\.RawExecutor:.*refuses player-view \('request'\) tables"):
    producer.RawExecutor(prepared,archive)
  real_req=request_view.require_execution_view
  def allow_this_raw(obs,*,context):
   if obs is prepared.observation_tables and context=='device_rollout_truth.RawExecutor':return 'execution'
   return real_req(obs,context=context)
  state=Namespace(done=j.zeros(1,bool))
  def encode(s,p,tables,*,observer_sides,legal_action_mask,self_moves=None):
   return Namespace(legal_action_mask=legal_action_mask,error=j.zeros(1,j.int32),self_moves=self_moves is not False)
  def run_actor(params,config,views,*,actor_kind):
   self.assertEqual(actor_kind,'champion23')
   self.assertEqual([v.self_moves for v in views],[False,False])
   return Namespace(policy_logits=j.zeros((1,2,9)),finite=j.ones((1,2),bool))
  with patch.object(request_view,'require_execution_view',side_effect=allow_this_raw),patch.object(jax,'jit',side_effect=lambda f:f),patch.object(champion,'load',return_value=({},config,meta)), \
       patch.object(sample,'request_seats',return_value=j.ones((1,2),bool)),patch.object(transition,'action_mask',return_value=j.ones((1,2,9),bool)), \
       patch.object(public,'readout'),patch.object(obs,'encode',side_effect=encode),patch.object(obs,'map_actions',side_effect=lambda v,s,side,a:a), \
       patch.object(sample,'run_actor',side_effect=run_actor):
   executor=producer.RawExecutor(prepared,archive)
   views,_,actions,valid=executor.query(state,None,None)
   self.assertEqual([v.self_moves for v in views],[False,False])
   self.assertTrue(bool(valid[0]))
   self.assertEqual(actions.tolist(),[[0,0]])
   self.assertEqual([v.self_moves for v in executor.view(state,None)],[True,True])

 def test_both_head_kinds_must_match_the_bank_encoding(self):
  import sys
  from types import SimpleNamespace as Namespace
  from unittest.mock import patch
  from gpu_engine import champion, device_rollout_truth_score as score, v5_model
  archive=dict(path='unused',sha256='a'*64)
  bank=dict(category_count=32,category_vocabulary_sha256='b'*64,label_vocabulary={})
  head=dict(archive=archive,checkpoint_sha256='c'*64,category_vocabulary_sha256='b'*64)
  config=Namespace(tokens=23,vocabulary=32)
  meta=dict(weights_archive_sha256=archive['sha256'],checkpoint_sha256=head['checkpoint_sha256'])
  with patch.dict(sys.modules,{'pokezero.checkpoint_self_moves':None}),patch.object(score,'label_vocabulary_sha256',return_value='d'*64):
   for kind,loader in (('champion23',champion),('public-v5',v5_model)):
    for on in (False,True):
     with self.subTest(kind=kind,self_moves=on):
      archive_meta=dict(meta,self_moves=True) if on else meta
      with patch.object(loader,'load',return_value=({},config,archive_meta)):
       matching=dict(bank,self_moves=True) if on else bank
       mismatched=bank if on else dict(bank,self_moves=True)
       self.assertTrue(callable(score.load_predictor(dict(head,kind=kind),matching)))
       with self.assertRaisesRegex(ValueError,'scoring archive self_moves differs'):
        score.load_predictor(dict(head,kind=kind),mismatched)
    with patch.object(loader,'load',return_value=({},config,dict(meta,self_moves=1))):
     with self.assertRaisesRegex(ValueError,'explicit bool archive self_moves'):
      score.load_predictor(dict(head,kind=kind),bank)


class StoredPredictionTests(unittest.TestCase):
 def test_score_keeps_same_scalar_inputs_and_forwards_for_independent_recomputation(self):
  import json,tempfile
  import numpy as np
  from pathlib import Path
  from unittest.mock import patch
  from gpu_engine import device_rollout_truth_score as score
  other=dict(SEL,stream=8)
  positions=[dict(selector=SEL,observation=dict(value=.2),terminal=dict(status='COMPLETE',winner=1)),
             dict(selector=other,observation=None,terminal=None)]
  branches=[dict(action=0,status='OBSERVED',observation=dict(value=.1)),dict(action=1,status='COMPLETE'),dict(action=2,status='REFUSED')]
  group=dict(selector=SEL,reply=0,chance_id='chance',root_id='root',world_id='world',branches=branches)
  records=[dict(selector=SEL,action=i,reply=0,chance_id='chance',root_id='root',world_id='world',rollouts=full(1))for i in range(3)]
  manifest=dict(declaration={},positions={},siblings={},root_index=dict(path='index.json',sha256='a'*64),
                declared_children=3,declared_slots=2,source_commit='source',
                prespec={},recipe=vars(t.Recipe(3,max_requests=2)),raw_actor={})
  calls=[]
  def predict(docs):
   calls.append(docs)
   return [d['value']if 'value'in d else .4 for d in docs]
  with tempfile.TemporaryDirectory()as directory:
   root=Path(directory)
   grid_file=root/'grid.npz'
   np.savez(grid_file,**{k:np.zeros((2,1))for k in ('numeric_features','categorical_ids','token_type_ids','attention_mask','legal_action_mask')})
   grid_ref=dict(path=str(grid_file),sha256=__import__('hashlib').sha256(grid_file.read_bytes()).hexdigest())
   grids=[dict(selector=SEL,status='OBSERVED',artifact=grid_ref,own_actions=[0],replies=[0,1],reply_weights=[.5,.5],
               rows=[dict(action=0,reply=0,weight=.5,status='COMPLETE',terminal_value=-1),dict(action=0,reply=1,weight=.5,status='OBSERVED',terminal_value=None)]),
          dict(selector=other,status='REFUSED')]
   def jsonl(name,rows):
    path=root/name;path.write_text(''.join(json.dumps(x)+'\n'for x in rows))
    return dict(path=str(path),sha256=__import__('hashlib').sha256(path.read_bytes()).hexdigest())
   summary_ref=producer.publish(root/'summary.json',dict(manifest=manifest,truth=jsonl('truth.jsonl',[manifest,*records]),head_grids=jsonl('grids.jsonl',grids)))
   config=dict(declaration={},prespec={},raw_actor={},seed=3,max_requests=2)
   with patch.object(producer,'bank_manifest',return_value=(None,None,None,None,positions,[group],None,manifest)) as bank_manifest, \
        patch('pokezero.v5_device_evaluation_bank.read_artifact',return_value={}),patch.object(score,'load_predictor',return_value=predict):
    result=score.evaluate(config,summary_ref,dict(kind='inert'),root/'score.json')
    mismatched=dict(manifest,root_index=dict(manifest['root_index'],sha256='b'*64))
    bank_manifest.return_value=(*bank_manifest.return_value[:-1],mismatched)
    with self.assertRaisesRegex(ValueError,'truth and head bank differ'):
     score.evaluate(config,summary_ref,dict(kind='inert'),root/'different-index.json')
   saved=producer.read(result['predictions'])
   self.assertEqual(len(calls),3)
   self.assertEqual([len(c)for c in calls],[1,1,1])
   self.assertEqual(saved['grids'][0]['predictions'],[-1,.4])
   self.assertIsNone(saved['grids'][1]['predictions'])
   self.assertIsNone(saved['roots'][1]['prediction'])
   self.assertEqual([x['prediction']for x in saved['children']],[.1,None,None])
   reconstructed=[dict(row,rollouts=record['rollouts'])for row,record in zip(saved['children'],records,strict=True)]
   self.assertEqual(result['metrics'],t.metrics(saved['roots'],reconstructed))
   self.assertEqual(saved['head'],result['head']);self.assertEqual(saved['truth_summary'],summary_ref)

if __name__=='__main__':unittest.main()
