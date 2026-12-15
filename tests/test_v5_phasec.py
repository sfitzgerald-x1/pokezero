"""Pure configuration/template checks; never allocate a model or game bank."""
from copy import deepcopy
from dataclasses import fields,replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pokezero import v5_phasec as phase
from pokezero.live_protocol_actor import ActorContract
from pokezero.category_vocab import CategoryVocabulary
from test_v5_contract import vocabulary
from test_v5_run import plan


def category():
    return CategoryVocabulary(tuple('unit'+str(i) for i in range(899)),16,{})


def original_metadata():
    # Compact synthetic metadata with the DIRECT9375 source controls. No
    # checkpoint or model tensor is read by this test.
    return dict(checkpoint_sha256=ActorContract.champion().checkpoint_sha256,
        metadata=dict(model_config=dict(policy_id='foundation-midscale-iter-9375',
            categorical_vocab_size=916,dropout=.1),training_config=dict(
                objective='ppo',ppo_target_mode='gae',batch_size=512,epochs=5,
                learning_rate=5.9e-5,learning_rate_schedule='mit-thesis',
                learning_rate_progress_start=.999893333333,learning_rate_progress_end=1.,
                weight_decay=0.,discount=.9999,clip_epsilon=.0829,entropy_coef=.0147,
                value_loss_weight=.4375,value_clip_range=.0184,gae_lambda=.754,
                max_grad_norm=.543,normalize_advantage=True,opponent_action_loss_weight=.1)))


def profile():
    blob=json.dumps(original_metadata(),sort_keys=True)
    return phase.ChampionProfile(hashlib.sha256(blob.encode()).hexdigest(),blob)


class PhaseCPreparationTests(unittest.TestCase):
    def test_direct_metadata_is_external_digest_bound_not_historical_profile(self):
        data=profile();self.assertEqual(data.metadata['training_config']['entropy_coef'],.0147)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'inventory.json';path.write_text(data.payload)
            self.assertEqual(phase.ChampionProfile.read(path,expected_sha256=data.inventory_sha256),data)
            path.write_text(data.payload+' ')
            with self.assertRaisesRegex(ValueError,'differs'):
                phase.ChampionProfile.read(path,expected_sha256=data.inventory_sha256)
        wrong=original_metadata();wrong['checkpoint_sha256']='a'*64
        blob=json.dumps(wrong)
        with self.assertRaisesRegex(ValueError,'selected9375'):
            phase.ChampionProfile(hashlib.sha256(blob.encode()).hexdigest(),blob)

    def test_all_four_arms_have_exact_current_controls_and_intended_treatment_only(self):
        data=profile();configs=[data.configurations(vocabulary(),category_vocabulary=category(),arm=arm,replicate=rep) for arm,rep in phase.ARMS]
        self.assertEqual([x['role'] for x in configs],['A0','B0','D0','B1'])
        for config in configs:
            model=config['model'];loss=config['loss'];train=config['training']
            self.assertEqual((model.width,model.layers,model.attention_heads,model.expert_width,model.dropout),(512,3,8,512,.1))
            self.assertEqual((train['batch_size'],train['epochs'],train['learning_rate'],train['learning_rate_schedule']),(512,5,5.9e-5,'mit-thesis'))
            self.assertEqual((loss.clip_epsilon,loss.value_weight,loss.entropy_coefficient,loss.policy_lambda),(.0829,.4375,.0147,.754))
            self.assertEqual(config['discount'],.9999);self.assertEqual(config['games'],2_000_000)
            self.assertEqual(train['max_grad_norm'],.543)
            self.assertNotIn('learning_rate_progress_start',train)
            self.assertNotIn('opponent_action_loss_weight',train)
            if model.arm=='A':
                self.assertEqual((loss.value_lambda,loss.value_clip,loss.auxiliary_weight,loss.uniform_kl_coefficient,config['historical_fraction']),(.754,.0184,0.,0.,0.))
            else:
                self.assertEqual((loss.value_lambda,loss.value_clip,loss.auxiliary_weight,loss.uniform_kl_coefficient,config['historical_fraction']),(.95,None,.1,.01,.5))
            self.assertEqual(loss.search_policy_weight,1. if model.arm=='D' else 0.)
        self.assertEqual([x['training']['seed'] for x in configs],[0,0,0,1])
        with self.assertRaises(ValueError):data.configurations(vocabulary(),category_vocabulary=category(),arm='C')

    def test_preparation_is_honest_about_unbound_panels_and_runtime(self):
        doc=phase.preparation(profile(),vocabulary(),category_vocabulary=category())
        self.assertEqual(doc['status'],'PREPARATION_ONLY_NO_LAUNCH')
        self.assertEqual(doc['panels']['at'],[500000,1000000,1500000,2000000])
        self.assertIn('NO_EVALUATION_HOOK',doc['panels']['execution'])
        self.assertEqual(doc['endpoint']['paired_games_per_contrast'],2000)
        self.assertEqual(doc['endpoint']['contrasts'],[['B0','A0'],['D0','B0']])
        self.assertEqual(doc['teacher']['outcome_root_mix'],[.5,.5])
        self.assertEqual(doc['teacher']['worlds'],2)
        self.assertEqual(doc['learning_rate']['reset_progress'],[0.,1.])
        self.assertTrue(any('fixed game banks' in x for x in doc['missing_bindings']))
        self.assertFalse(doc['initial_privileged_critic'])
        json.dumps(doc,allow_nan=False)

    def test_bind_requires_full_declared_bank_and_real_scheduled_trainer(self):
        fixture=plan()
        kwargs=dict(category_vocabulary=category(),run_id='prep',arm='B',replicate=0,iterations=fixture.iterations,
            pool_sha256=fixture.pool_sha256,selection_seed=fixture.selection_seed)
        with self.assertRaisesRegex(ValueError,'complete predeclared2M'):
            phase.bind_plan(profile(),vocabulary(),**kwargs)
        # Tiny declared objects only: patch the production LENGTH requirement,
        # never instantiate/iterate a pretend2M bank just to test configuration.
        with patch.object(phase,'GAMES_PER_ARM',len(fixture.games)):
            if 'learning_rate_schedule' not in {x.name for x in fields(phase.training.TrainConfig)}:
                with self.assertRaisesRegex(phase.runs.MissingDependency,'scheduled'):
                    phase.bind_plan(profile(),vocabulary(),**kwargs)
            else:
                bound=phase.bind_plan(profile(),vocabulary(),**kwargs)
                self.assertEqual(bound.discount,.9999)
                self.assertEqual(bound.train.learning_rate_schedule,'mit-thesis')
                self.assertEqual(bound.iterations,fixture.iterations)
                self.assertEqual((bound.watchdog.initial_window_seconds,bound.watchdog.longest_multiplier,
                    bound.watchdog.backstop_seconds),(1800,5.,30*24*3600.))

    def test_a_declared_set_source_needs_both_vocabularies_to_be_its_lineages(self):
        """configurations() under a declared set source: the category binding and size, then the label vocabulary,
        each compared with the lineage by name; the April vocabularies are refused, one difference at a time."""
        from pokezero import set_source
        dec='sets-24c80eef';record=set_source.LINEAGES[dec]
        with self.assertRaisesRegex(ValueError,f"set source '{dec}': the category vocabulary is not its lineage's"):
            profile().configurations(vocabulary(),category_vocabulary=category(),arm='B',set_source=dec)
        # the category binding and size are the lineage's; only the label vocabulary (April's) differs
        lineage_category=type('V',(),{'size':record.category_vocab_size})()
        with patch.object(phase,'category_binding',return_value=record.category_vocabulary_binding):
            with self.assertRaisesRegex(ValueError,f"set source '{dec}': the label vocabulary is not its lineage's"):
                profile().configurations(vocabulary(),category_vocabulary=lineage_category,arm='B',set_source=dec)
        # the size alone differs
        other_size=type('V',(),{'size':record.category_vocab_size+1})()
        with patch.object(phase,'category_binding',return_value=record.category_vocabulary_binding):
            with self.assertRaisesRegex(ValueError,f"set source '{dec}': the category vocabulary is not its lineage's"):
                profile().configurations(vocabulary(),category_vocabulary=other_size,arm='B',set_source=dec)

    def test_backend_wires_original_provider_only_for_D_without_running_it(self):
        from gpu_engine import v5_selfplay,v5_depth1_provider
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision,set_source
        meta=dict(source_commit_label=ENGINE_MECHANICS_REVISION)
        set_source.write_declaration(meta,'sets-24c80eef')
        mechanics_revision.write_declaration(meta,ENGINE_MECHANICS_REVISION)
        prepared=type('PreparedStub',(),{'metadata_json':json.dumps(meta)})()
        pool=object();parser=object()
        contract=ActorContract.for_set_source('sets-24c80eef',mechanics_revision=ENGINE_MECHANICS_REVISION)
        sentinel=object()
        for arm in ('A','B','D'):
            config=replace(plan(arm),set_source='sets-24c80eef',mechanics_revision=ENGINE_MECHANICS_REVISION)
            with patch.object(v5_selfplay,'EngineBackend',return_value=sentinel) as backend,patch.object(v5_depth1_provider,'Provider') as provider:
                self.assertIs(phase.build_backend(config,prepared,pool,public_config=parser,actor_contract=contract),sentinel)
                if arm=='D':
                    self.assertEqual(provider.call_args.args[:3],(prepared,parser,contract))
                    self.assertEqual(provider.call_args.args[3].seed,config.selection_seed)
                    self.assertIs(backend.call_args.kwargs['teacher'],provider.return_value)
                else:
                    provider.assert_not_called();self.assertIsNone(backend.call_args.kwargs['teacher'])
        with self.assertRaises(phase.runs.MissingDependency):
            phase.build_backend(replace(plan('D'),set_source='sets-24c80eef',mechanics_revision=ENGINE_MECHANICS_REVISION),prepared,pool)

    def test_four_suspended_single_gpu_manifests_share_node_not_seeds_or_argv_defaults(self):
        doc=phase.preparation(profile(),vocabulary(),category_vocabulary=category())
        bindings=dict(name='unit-phasec',namespace='test',image='unit@sha256:'+'a'*64,
            worker_command=['python','unit_worker.py'],volumes=[],volume_mounts=[],cpu=4,memory='8Gi',private_manifest_root='/unit/private')
        jobs=phase.job_templates(doc,**bindings)
        self.assertEqual(len(jobs),4)
        self.assertEqual([j['metadata']['labels']['pokezero-arm'] for j in jobs],['A0','B0','D0','B1'])
        for job in jobs:
            self.assertTrue(job['spec']['suspend']);self.assertEqual(job['spec']['backoffLimit'],0)
            spec=job['spec']['template']['spec'];container=spec['containers'][0]
            self.assertEqual(container['resources']['requests']['nvidia.com/gpu'],'1')
            self.assertEqual(container['resources']['limits']['nvidia.com/gpu'],'1')
            self.assertEqual(spec['affinity']['podAffinity']['requiredDuringSchedulingIgnoredDuringExecution'][0]['topologyKey'],'kubernetes.io/hostname')
            self.assertEqual(container['args'][-1],'/unit/private/preparation.json')
        for change in ({'image':'unit:latest'},{'worker_command':'python unit.py'},{'cpu':True}):
            with self.assertRaises(ValueError):phase.job_templates(doc,**dict(bindings,**change))
        malformed=deepcopy(doc);malformed['arms'].pop()
        with self.assertRaisesRegex(ValueError,'four'):phase.job_templates(malformed,**bindings)

    def test_actual_worker_arguments_bind_each_role_without_enabling_jobs(self):
        doc=phase.preparation(profile(),vocabulary(),category_vocabulary=category())
        arguments=dict(name='unit-phasec',namespace='test',image='unit@sha256:'+'a'*64,
            worker_command=['python','-m','pokezero.v5_worker'],volumes=[],volume_mounts=[],cpu=4,memory='8Gi',private_manifest_root='/unit/private')
        bindings={role:phase.WorkerBinding('/unit/'+role+'/declaration.json',str(i+1)*64,
            '/unit/runtime.json','b'*64,'/unit/'+role+'/evaluation.json','c'*64,'/unit/'+role+'/run')
            for i,role in enumerate(('A0','B0','D0','B1'))}
        jobs=phase.worker_job_templates(doc,bindings=bindings,**arguments)
        for role,job in zip(bindings,jobs):
            bound=bindings[role];args=job['spec']['template']['spec']['containers'][0]['args']
            self.assertEqual(args,['--enable-v5','--arm',role,'--declaration',bound.declaration,
                '--expected-declaration-sha256',bound.declaration_sha256,'--runtime',bound.runtime,
                '--expected-runtime-sha256',bound.runtime_sha256,'--run-root',bound.run_root,
                '--evaluation-protocol',bound.evaluation_protocol,'--expected-evaluation-protocol-sha256',bound.evaluation_protocol_sha256])
            self.assertNotIn('/unit/private/preparation.json',args)
            self.assertTrue(job['spec']['suspend']);self.assertEqual(job['spec']['activeDeadlineSeconds'],30*24*3600)
            self.assertEqual(job['metadata']['annotations']['pokezero.launch-state'],'PREPONLY_B4_GATE_PENDING')
            self.assertEqual(job['metadata']['annotations']['pokezero.worker-binding-sha256'],phase._sha(
                {field.name:getattr(bound,field.name) for field in fields(bound)}))
        with self.assertRaisesRegex(ValueError,'four'):phase.worker_job_templates(doc,bindings={'A0':bindings['A0']},**arguments)
        with self.assertRaisesRegex(ValueError,'four'):phase.worker_job_templates(doc,bindings=dict(bindings,B1={}),**arguments)
        for field in ('run_root','declaration','declaration_sha256'):
            changed=dict(bindings,B1=replace(bindings['B1'],**{field:getattr(bindings['A0'],field)}))
            with self.assertRaisesRegex(ValueError,'distinct'):phase.worker_job_templates(doc,bindings=changed,**arguments)
        for field in ('declaration','runtime','evaluation_protocol','run_root'):
            for invalid in ('relative','/unit/../outside',''):
                with self.assertRaises(ValueError):replace(bindings['A0'],**{field:invalid})
        for field in ('declaration_sha256','runtime_sha256','evaluation_protocol_sha256'):
            with self.assertRaises(ValueError):replace(bindings['A0'],**{field:'unbound'})
        with self.assertRaises(TypeError):phase.WorkerBinding(**dict(vars(bindings['A0']),launch_ready=True))
        with self.assertRaises(ValueError):bindings['A0'].argv('C0')


if __name__=='__main__':unittest.main()
