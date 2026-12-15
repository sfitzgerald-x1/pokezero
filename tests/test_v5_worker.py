"""Bound artifact/constructor wiring with mocks; no runtime or model allocation."""
from contextlib import ExitStack,redirect_stdout
from dataclasses import replace
import hashlib
import inspect
import io
import json
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch,Mock

from pokezero import v5_worker as w,v5_run as run,v5_phasec as phase
from pokezero.category_vocab import CategoryVocabulary
from pokezero.live_protocol_actor import ActorContract,_vocab_sha
from test_v5_contract import vocabulary
from test_v5_phasec import original_metadata
from test_v5_run import plan as tiny_plan


def record(path,value):
    blob=json.dumps(value,sort_keys=True,allow_nan=False).encode() if not isinstance(value,bytes) else value
    path.write_bytes(blob);return dict(path=str(path),sha256=hashlib.sha256(blob).hexdigest())


def refuses(test, pattern, call):
    """call() must raise ValueError matching pattern. Any other outcome, including a different exception type (what a
    removed check usually turns into), fails the test rather than erroring it."""
    try:
        call()
    except ValueError as error:
        test.assertRegex(str(error), pattern)
    except Exception as error:  # noqa: BLE001 - reported as an assertion failure on purpose
        test.fail(f'expected a ValueError matching {pattern!r}, got {type(error).__name__}: {error}')
    else:
        test.fail(f'expected a ValueError matching {pattern!r}; nothing was raised')


class WorkerTests(unittest.TestCase):
    def fixture(self,root,*,evaluation=True):
        vocab=CategoryVocabulary(tuple('unit'+str(i) for i in range(111)),16,{})
        contract=replace(ActorContract.champion(),category_vocab_sha256=_vocab_sha(vocab),categorical_vocab_size=vocab.size)
        meta=original_metadata();meta['metadata']['model_config']['categorical_vocab_size']=vocab.size
        inventory=record(root/'inventory.json',meta)
        profile=phase.ChampionProfile.read(inventory['path'],expected_sha256=inventory['sha256'])
        pool=record(root/'pool.npz',b'synthetic-placeholder-not-loaded-as-NPZ')
        with patch.object(ActorContract,'champion',return_value=contract),patch.object(phase,'GAMES_PER_ARM',4):
            recipe=phase.bind_plan(profile,vocabulary(),category_vocabulary=vocab,run_id='unit',arm='B',replicate=0,
                iterations=tiny_plan().iterations,pool_sha256=pool['sha256'],selection_seed=9)
        if evaluation:recipe=replace(recipe,evaluation=run.EvaluationProtocol('c'*64))
        document=record(root/'plan.json',recipe.manifest())
        category=record(root/'vocabulary.json',dict(tokens=vocab.tokens,oov_buckets=16,aliases={},
            category_vocab_sha256=contract.category_vocab_sha256,checkpoint_sha256=contract.checkpoint_sha256,
            source_hash=contract.belief_set_source_hash))
        runtime=dict(schema=w.SCHEMA,source_commit='a'*40,control_inventory=inventory,category_vocabulary=category,
            constructor_pool=pool,gender_policy=None,showdown=dict(root='/unit/showdown',commit=contract.showdown_revision,
                compiled_tree_sha256='d'*64,node=record(root/'node',b'fake-node-never-executed')),
            versions=dict(python='unit',jax='unit',numpy='unit',torch='unit',torch_cuda='unit'),
            memory_policy=dict(environment=dict(zip(w.ENV_KEYS,('false',None,None))),torch_fraction=None),
            precision_policy=dict(training='bfloat16',inference='bfloat16',jax_x64=False,jax_matmul='highest',torch_matmul='highest'))
        runtime_record=record(root/'runtime.json',runtime)
        return recipe,contract,document,runtime_record,runtime

    def load(self,document,runtime,contract):
        with patch.object(ActorContract,'champion',return_value=contract),patch.object(phase,'GAMES_PER_ARM',4):
            return w.load_inputs(declaration=document['path'],expected_declaration_sha256=document['sha256'],
                runtime=runtime['path'],expected_runtime_sha256=runtime['sha256'],arm='B0',enable_v5=True)

    def test_opt_in_precedes_all_artifact_access_and_inspection_does_not_compile(self):
        with patch.object(w.Path,'read_bytes') as read:
            with self.assertRaisesRegex(ValueError,'enablement'):
                w.load_inputs(declaration='/no',expected_declaration_sha256='a'*64,runtime='/no',expected_runtime_sha256='b'*64,arm='B0')
            read.assert_not_called()
        with tempfile.TemporaryDirectory() as directory:
            recipe,contract,doc,rt,_=self.fixture(Path(directory))
            with patch.object(ActorContract,'champion',return_value=contract),patch.object(phase,'GAMES_PER_ARM',4),patch.object(w,'execute') as execute,redirect_stdout(io.StringIO()):
                result=w.main(['--enable-v5','--inspect-only','--arm','B0','--declaration',doc['path'],
                    '--expected-declaration-sha256',doc['sha256'],'--runtime',rt['path'],
                    '--expected-runtime-sha256',rt['sha256'],'--run-root',str(Path(directory)/'out')])
            self.assertEqual(result,0);execute.assert_not_called()

    def test_exact_original_cells_controls_hashes_and_immutable_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            recipe,contract,doc,rt,raw=self.fixture(Path(directory));inputs=self.load(doc,rt,contract)
            self.assertEqual(inputs.plan,recipe);self.assertEqual(inputs.plan.games,recipe.games)
            self.assertEqual(inputs.declaration_sha256,doc['sha256'])
            changed=inputs.runtime;changed['source_commit']='f'*40
            self.assertEqual(inputs.runtime['source_commit'],raw['source_commit'])
            before=Path(doc['path']).read_bytes();value=json.loads(before)
            value['iterations'][0][0]['games'].reverse();Path(doc['path']).write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'digest'):self.load(doc,rt,contract)
            Path(doc['path']).write_bytes(before)
            Path(raw['constructor_pool']['path']).write_bytes(b'foreign-pool')
            with self.assertRaisesRegex(ValueError,'digest'):self.load(doc,rt,contract)

    def test_deferred_plan_round_trips_explicit_cadence_and_route(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipe, contract, _, runtime, _ = self.fixture(root)
            policy = run.EvaluationProtocol('c' * 64, 2, 'deferred', 'd' * 64)
            recipe = replace(recipe, evaluation=policy)
            document = record(root / 'deferred-plan.json', recipe.manifest())
            self.assertEqual(self.load(document, runtime, contract).plan, recipe)
            self.assertEqual(recipe.evaluation_milestones(), {0: 2, 1: 4})
            wrong = recipe.manifest()
            wrong['evaluation']['interval_games'] = 3
            with self.assertRaisesRegex(ValueError, 'crosses'):
                self.load(record(root / 'crossing-plan.json', wrong), runtime, contract)

    def test_both_seats_is_bound_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipe, contract, original, runtime, _ = self.fixture(root)
            self.assertNotIn('train_both_seats', recipe.manifest())
            self.assertFalse(self.load(original, runtime, contract).plan.train_both_seats)
            enabled = replace(recipe, train_both_seats=True)
            document = record(root / 'both.json', enabled.manifest())
            self.assertEqual(self.load(document, runtime, contract).plan, enabled)
            with self.assertRaisesRegex(ValueError, 'requires the fused V2 runner'):
                run.run(enabled, root, backend=NS(), enable_v5=True)
            with self.assertRaisesRegex(ValueError, 'bool train_both_seats'):
                replace(recipe, train_both_seats=1)

    def test_the_shape_registry_is_an_immutable_value(self):
        expected = ((512, 3, 8, 512), (512, 6, 8, 2048))   # built independently of the registry
        shapes = run.RUN_SHAPES
        self.assertIs(type(shapes), tuple)
        self.assertTrue(all(type(entry) is tuple and all(type(x) is int for x in entry) for entry in shapes))
        for target in (shapes, shapes[0], shapes[1]):
            with self.subTest(target=target):
                with self.assertRaises(TypeError):
                    vars(target).update(width=4)
                with self.assertRaises((AttributeError, TypeError)):
                    object.__setattr__(target, 'width', 4)
                with self.assertRaises(AttributeError):
                    target.width = 4
                target.__init__((1, 2, 3, 4))   # tuple re-initialisation is a no-op
        with self.assertRaises(TypeError):
            shapes[0] = (512, 3, 8, 2048)
        with self.assertRaises(AttributeError):
            shapes.append((512, 3, 8, 2048))
        self.assertEqual(shapes, expected)
        self.assertEqual(run.ORIGINAL_RUN_SHAPE, expected[0])

    def test_the_shape_registry_reader_refuses_malformed_registries(self):
        """checked_run_shapes() takes no argument: it re-validates the registered RUN_SHAPES. Each patched registry
        below stands for a future edit of the registry that breaks it; rebinding the module global is not modelled as
        an attack. The reviewed pin RUN_SHAPES_SHA256 is recomputed here from a value spelled out independently."""
        from collections import UserList
        import hashlib

        class Int(int):
            pass

        class Shapes(tuple):
            pass

        good = ((512, 3, 8, 512), (512, 6, 8, 2048))       # spelled out independently of run.RUN_SHAPES
        self.assertEqual(run.checked_run_shapes(), good)
        self.assertIs(run.checked_run_shapes(), run.RUN_SHAPES)
        self.assertEqual(run.RUN_SHAPES_SHA256, hashlib.sha256(b'[[512,3,8,512],[512,6,8,2048]]').hexdigest())
        self.assertEqual(list(inspect.signature(run.checked_run_shapes).parameters), [])
        pin = 'differs from its reviewed pin'      # each case names the check that must refuse it first
        bad = {
            'a shape not registered today': (good + ((512, 3, 8, 2048),), pin),
            'a missing entry': (good[:1], pin),
            'a duplicated entry': ((good[0], good[1], good[1]), 'repeats an entry'),
            'a changed dimension': ((good[0], (512, 6, 8, 1024)), pin),
            'reordered entries': ((good[1], good[0]), pin),
            'a list registry': ([good[0], good[1]], 'must be a nonempty tuple'),
            'a tuple subclass registry': (Shapes(good), 'must be a nonempty tuple'),
            'a list-like registry': (UserList(good), 'must be a nonempty tuple'),
            'an empty registry': ((), 'must be a nonempty tuple'),
            'a list entry': ((list(good[0]), good[1]), 'tuple of four dimensions'),
            'a tuple subclass entry': ((Shapes(good[0]), good[1]), 'tuple of four dimensions'),
            'an over-long entry': ((good[0] + (2048,), good[1]), 'tuple of four dimensions'),
            'a shortened entry': ((good[0][:3], good[1]), 'tuple of four dimensions'),
            'a bool dimension': (((512, True, 8, 512), good[1]), 'must be a positive int'),
            'a float dimension': (((512.0, 3, 8, 512), good[1]), 'must be a positive int'),
            'an int subclass dimension': (((Int(512), 3, 8, 512), good[1]), 'must be a positive int'),
            'a str dimension': ((('512', 3, 8, 512), good[1]), 'must be a positive int'),
            'a zero dimension': (((512, 0, 8, 512), good[1]), 'must be a positive int'),
        }
        carrier = NS(width=512, layers=3, attention_heads=8, expert_width=512)
        for label, (registry, pattern) in bad.items():
            with self.subTest(label):
                with patch.object(run, 'RUN_SHAPES', registry):
                    refuses(self, pattern, run.checked_run_shapes)
                    refuses(self, pattern, lambda: run.declared_run_shape(carrier))

    def test_run_shape_validates_every_dimension(self):
        class Int(int):
            pass

        model = dict(width=512, layers=6, attention_heads=8, expert_width=2048)
        self.assertEqual(run.run_shape(NS(**model)), (512, 6, 8, 2048))
        self.assertEqual(run.declared_run_shape(NS(**model)), (512, 6, 8, 2048))
        for name in model:
            with self.subTest(omitted=name):
                refuses(self, f'omits {name}', lambda: run.run_shape(NS(**{k: v for k, v in model.items() if k != name})))
            for value in (True, float(model[name]), Int(model[name]), str(model[name]), 0, -model[name], None):
                with self.subTest(name=name, value=value):
                    refuses(self, f'{name} must be a positive int', lambda: run.run_shape(NS(**dict(model, **{name: value}))))
        refuses(self, 'outside RUN_SHAPES', lambda: run.declared_run_shape(NS(**dict(model, layers=4))))

    def test_a_declaration_omitting_a_shape_dimension_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipe, contract, original, runtime, _ = self.fixture(root)
            for name in ('layers', 'expert_width', 'attention_heads', 'width', 'value_hidden', 'value_bins'):
                with self.subTest(omitted=name):
                    document = recipe.manifest()
                    document['model'] = {k: v for k, v in document['model'].items() if k != name}
                    declared = record(root / f'omits-{name}.json', json.loads(run._json(document)))
                    refuses(self, f'declared model omits {name}', lambda: self.load(declared, runtime, contract))
            document = recipe.manifest()
            document['model'] = dict(document['model'], depth_multiplier=2)
            declared = record(root / 'extra-key.json', json.loads(run._json(document)))
            refuses(self, 'declared model keys differ', lambda: self.load(declared, runtime, contract))
            document['model'] = sorted(recipe.manifest()['model'].items())
            declared = record(root / 'list-model.json', json.loads(run._json(document)))
            refuses(self, 'must be an object', lambda: self.load(declared, runtime, contract))

    def test_literal_banks_keep_the_original_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipe, contract, original, runtime, _ = self.fixture(root)
            self.assertFalse(recipe.compact)
            self.assertEqual(run.run_shape(recipe.model), run.ORIGINAL_RUN_SHAPE)
            self.assertEqual(self.load(original, runtime, contract).plan, recipe)
            with self.assertRaisesRegex(ValueError, 'literal banks require the original'):
                replace(recipe, model=replace(recipe.model, layers=6, expert_width=2048))

    def test_five_million_compact_games_round_trip_without_materializing_games(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipe, contract, _, _, runtime = self.fixture(root, evaluation=False)
            runtime['gender_policy'] = record(root/'gender.json', {})
            runtime_ref = record(root/'campaign-runtime.json', runtime)
            iterations = phase.campaign_iterations(
                'unit', 250, stream_start=1000, team_start=2000, identity_seed_start=3000,
                constructor_seed_start=4000, sampling_seed_start=5000,
                gender_seed=6000, gender_domain=7, gender_root_start=8000)
            campaign = replace(recipe, iterations=iterations, self_moves=True,
                               evaluation=run.EvaluationProtocol('c'*64, 1_000_000, 'deferred'))
            document = record(root/'campaign.json', campaign.manifest())
            with patch.object(run.GameRange, '__getitem__', side_effect=AssertionError('game materialized')):
                loaded = self.load(document, runtime_ref, contract).plan
                self.assertEqual(loaded, campaign)
                self.assertEqual(loaded.game_offsets[-1], 5_000_000)
                self.assertEqual(loaded.evaluation_milestones(), {49: 1_000_000, 99: 2_000_000,
                    149: 3_000_000, 199: 4_000_000, 249: 5_000_000})
                self.assertEqual(run.learning_rate_window(loaded, 249).start_game, 4_980_000)
            self.assertEqual(loaded.iterations[1][0].games[0],
                             run.Game(21_000, 'unit-20000', 23_000, (42_000, 42_001)))
            self.assertEqual(loaded.iterations[1][0].gender_root_ids[0], 28_000)
            # A range-declared bank may declare the deeper shape from run.RUN_SHAPES, and the worker binds it.
            self.assertEqual(run.RUN_SHAPES, ((512, 3, 8, 512), (512, 6, 8, 2048)))
            self.assertEqual(run.run_shape(campaign.model), run.ORIGINAL_RUN_SHAPE)
            deeper = replace(campaign, model=replace(campaign.model, layers=6, expert_width=2048))
            bound = record(root/'deeper.json', deeper.manifest())
            self.assertNotEqual(bound['sha256'], document['sha256'])
            try:
                loaded = self.load(bound, runtime_ref, contract).plan
            except ValueError as error:
                self.fail(f'the deeper declared shape was refused: {error}')
            self.assertEqual(loaded, deeper)
            self.assertEqual(run.run_shape(loaded.model), (512, 6, 8, 2048))
            # Anything else, including each half of the deeper shape alone, is refused for any bank.
            for layers, expert_width in ((3, 2048), (6, 512), (4, 2048), (6, 1024), (12, 2048)):
                with self.subTest(layers=layers, expert_width=expert_width):
                    with self.assertRaisesRegex(ValueError, 'outside RUN_SHAPES'):
                        replace(campaign, model=replace(campaign.model, layers=layers, expert_width=expert_width))
            for change in (dict(width=256), dict(attention_heads=4), dict(value_hidden=(256, 256)), dict(value_bins=51)):
                with self.subTest(change=change):
                    with self.assertRaisesRegex(ValueError, 'outside RUN_SHAPES'):
                        replace(deeper, model=replace(deeper.model, **change))
            # A hand-edited declaration is refused before any binding.
            edited = campaign.manifest()
            edited['model'] = dict(edited['model'], layers=3, expert_width=2048)
            with self.assertRaisesRegex(ValueError, 'outside RUN_SHAPES'):
                self.load(record(root/'edited.json', json.loads(run._json(edited))), runtime_ref, contract)
            batches = list(iterations[0])
            batches[1] = replace(batches[1], games=replace(batches[1].games, team_start=2000))
            with self.assertRaisesRegex(ValueError, 'reuse roots or teams'):
                replace(campaign, iterations=(tuple(batches), *iterations[1:]))

    def test_missing_or_changed_controls_and_reordered_cells_never_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);recipe,contract,doc,rt,_=self.fixture(root)
            for mutation in ('missing_discount','constant_schedule','wrong_value_lambda','reorder','wrong_role'):
                value=recipe.manifest()
                if mutation=='missing_discount':value.pop('discount')
                if mutation=='constant_schedule':value['train'].pop('learning_rate_schedule')
                if mutation=='wrong_value_lambda':value['loss']['value_lambda']=.99
                if mutation=='reorder':value['iterations'][0][0]['games']=tuple(reversed(value['iterations'][0][0]['games']))
                if mutation=='wrong_role':value['model']['replicate']=1
                altered=record(root/(mutation+'.json'),value)
                if mutation=='reorder':
                    # A differently declared order is preserved EXACTLY, not
                    # silently sorted back into somebody else's original bank.
                    loaded=self.load(altered,rt,contract)
                    self.assertEqual(loaded.plan.games[:2],tuple(reversed(recipe.games[:2])))
                else:
                    with self.subTest(mutation=mutation),self.assertRaises((ValueError,KeyError)):
                        self.load(altered,rt,contract)

    def test_runtime_metadata_and_memory_policy_are_explicit_not_guessed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);_,contract,doc,rt,raw=self.fixture(root)
            for mutation in ('no_torch','bad_memory','missing_memory','foreign_node','foreign_literal_vocab'):
                value=json.loads(json.dumps(raw))
                if mutation=='no_torch':value['versions'].pop('torch')
                if mutation=='bad_memory':value['memory_policy']['torch_fraction']=True
                if mutation=='missing_memory':value.pop('memory_policy')
                if mutation=='foreign_node':value['showdown']['node']['sha256']='b'*64
                if mutation=='foreign_literal_vocab':
                    v=json.loads(Path(value['category_vocabulary']['path']).read_bytes());v['tokens'][0]='foreign'
                    value['category_vocabulary']=record(root/'foreign-vocab.json',v)
                altered=record(root/(mutation+'.json'),value)
                with self.subTest(mutation=mutation),self.assertRaises(ValueError):self.load(doc,altered,contract)

    def test_main_emits_compact_dispositions_and_never_reports_stopped_as_success(self):
        argv=['--enable-v5','--arm','B0','--declaration','/unit/plan','--expected-declaration-sha256','a'*64,
            '--runtime','/unit/runtime','--expected-runtime-sha256','b'*64,'--run-root','/unit/out']
        for status,expected_exit in [('STOPPED',1),('COMPLETE_DECLARATION',0)]:
            result=dict(status=status,reason='literal-source-reason',statuses={1:'REFUSED',2:'NOT_ATTEMPTED'})
            output=io.StringIO();hook=object()
            with patch.object(w,'load_inputs',return_value=object()),patch.object(w,'execute',return_value=result) as execute,redirect_stdout(output):
                self.assertEqual(w.main(argv,evaluation_hook=hook),expected_exit)
            report=json.loads(output.getvalue());self.assertEqual(report['status'],status)
            self.assertEqual(report['disposition_counts'],{'REFUSED':1,'NOT_ATTEMPTED':1})
            self.assertFalse(report['scientific_qualification']);self.assertNotIn('statuses',report)
            self.assertIs(execute.call_args.kwargs['evaluation_hook'],hook)

    def test_execution_requires_declared_panel_before_runtime_and_forwards_exact_api(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);recipe,contract,doc,rt,_=self.fixture(root);inputs=self.load(doc,rt,contract)
            with patch.object(w,'_source') as source:
                with self.assertRaisesRegex(run.MissingDependency,'evaluation'):w.execute(inputs,root/'run')
                source.assert_not_called()
            events=[];prepared=object();pool=object();public=object();backend=object();hook=lambda request:None
            with patch.object(w,'_source',side_effect=lambda _:events.append('source')),patch.object(w,'_memory',side_effect=lambda *a,**k:events.append('memory')),patch.object(w,'_probe',side_effect=lambda _:events.append('probe')),patch.object(w,'prepare_runtime',side_effect=lambda _:(events.append('prepare') or (prepared,pool,public,contract))),patch.object(phase,'build_backend',return_value=backend) as build,patch.object(run,'run',return_value={'unit':True}) as launch:
                self.assertEqual(w.execute(inputs,root/'run',resume=True,evaluation_hook=hook),{'unit':True})
            self.assertEqual(events,['source','memory','probe','prepare'])
            self.assertIs(build.call_args.args[0],inputs.plan);self.assertEqual(build.call_args.args[1:],(prepared,pool))
            self.assertEqual(launch.call_args.kwargs,dict(backend=backend,resume=True,enable_v5=True,evaluation_hook=hook))

    def test_memory_policy_accepts_only_cold_package_torch_and_no_jax(self):
        policy=dict(environment=dict(zip(w.ENV_KEYS,('false',None,None))),torch_fraction=None)
        cold=NS(cuda=NS(is_initialized=lambda:False))
        with patch.dict(sys.modules,{'torch':cold,'jax':None}),patch.dict(w.os.environ,{},clear=True):
            w._memory(policy,apply=True)
            self.assertEqual(w.os.environ[w.ENV_KEYS[0]],'false')
        for value in (NS(cuda=NS(is_initialized=lambda:True)),NS(cuda=NS(is_initialized=lambda:None)),NS(cuda=NS())):
            with patch.dict(sys.modules,{'torch':value,'jax':None}),patch.dict(w.os.environ,{},clear=True):
                with self.assertRaisesRegex(ValueError,'CUDA initialization'):w._memory(policy,apply=True)
                self.assertNotIn(w.ENV_KEYS[0],w.os.environ)
        with patch.dict(sys.modules,{'torch':cold,'jax':object()}),patch.dict(w.os.environ,{},clear=True):
            with self.assertRaisesRegex(ValueError,'JAX imports'):w._memory(policy,apply=True)
            self.assertNotIn(w.ENV_KEYS[0],w.os.environ)

    def test_probe_rejects_absent_or_non_bf16_torch_before_any_compiler(self):
        with tempfile.TemporaryDirectory() as directory:
            *_,runtime=self.fixture(Path(directory))
            runtime['versions']['python']='.'.join(map(str,sys.version_info[:3]))
            cuda=NS(is_available=lambda:True,device_count=lambda:1,get_device_name=lambda _: 'Vendor Fixture-A GPU',
                is_bf16_supported=lambda:False,set_per_process_memory_fraction=Mock())
            torch=NS(__version__='unit',version=NS(cuda='unit'),cuda=cuda,set_float32_matmul_precision=Mock())
            jax=NS(__version__='unit',devices=lambda:[NS(platform='gpu',device_kind='Vendor Fixture-A GPU')],config=NS(update=Mock()))
            with patch.dict(sys.modules,{'torch':None,'jax':jax,'numpy':NS(__version__='unit')}):
                with self.assertRaises(ModuleNotFoundError):w._probe(runtime)
            with patch.dict(sys.modules,{'torch':torch,'jax':jax,'numpy':NS(__version__='unit')}),\
                    patch.dict(w.os.environ,{'POKEZERO_EXPECTED_DEVICE_KIND':''}):
                with self.assertRaisesRegex(ValueError,'one same visible GPU'):w._probe(runtime)
                cuda.is_bf16_supported=lambda:True;w._probe(runtime)
                torch.set_float32_matmul_precision.assert_called_once_with('highest')
                self.assertEqual(jax.config.update.call_args_list[0].args,('jax_enable_x64',False))

    def test_probe_checks_the_configured_device_kind_on_both_runtimes(self):
        with tempfile.TemporaryDirectory() as directory:
            *_,runtime=self.fixture(Path(directory))
            runtime['versions']['python']='.'.join(map(str,sys.version_info[:3]))
            def runtimes(jax_kind,torch_name):
                cuda=NS(is_available=lambda:True,device_count=lambda:1,get_device_name=lambda _:torch_name,
                    is_bf16_supported=lambda:True,set_per_process_memory_fraction=Mock())
                torch=NS(__version__='unit',version=NS(cuda='unit'),cuda=cuda,set_float32_matmul_precision=Mock())
                jax=NS(__version__='unit',devices=lambda:[NS(platform='gpu',device_kind=jax_kind)],config=NS(update=Mock()))
                return {'torch':torch,'jax':jax,'numpy':NS(__version__='unit')}
            for expected,jax_kind,torch_name,ok in (
                    ('','Vendor Fixture-A GPU','Vendor Fixture-B GPU',True),
                    ('Fixture-A','Vendor Fixture-A GPU','Vendor Fixture-A GPU',True),
                    ('Fixture-A','Vendor Fixture-B GPU','Vendor Fixture-A GPU',False),
                    ('Fixture-A','Vendor Fixture-A GPU','Vendor Fixture-B GPU',False),
                    ('fixture-a','Vendor Fixture-A GPU','Vendor Fixture-A GPU',False)):
                with self.subTest(expected=expected,jax_kind=jax_kind,torch_name=torch_name),\
                        patch.dict(sys.modules,runtimes(jax_kind,torch_name)),\
                        patch.dict(w.os.environ,{'POKEZERO_EXPECTED_DEVICE_KIND':expected}):
                    if ok:w._probe(runtime)
                    else:
                        with self.assertRaisesRegex(ValueError,'POKEZERO_EXPECTED_DEVICE_KIND'):w._probe(runtime)

    def december_fixture(self,root,*,evaluation=True):
        from types import MappingProxyType
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import set_source
        vocab=CategoryVocabulary(tuple('unit'+str(i) for i in range(111)),16,{})
        labels=vocabulary()
        record_lin=set_source.LINEAGES['sets-24c80eef']._replace(
            category_vocabulary_sha256=_vocab_sha(vocab),
            category_vocabulary_binding=phase.category_binding(vocab),
            category_vocab_size=vocab.size,
            label_vocabulary_sha256=labels.sha256,
        )
        with patch.object(set_source,'LINEAGES',MappingProxyType({'sets-24c80eef':record_lin})):
            contract=ActorContract.for_set_source('sets-24c80eef',mechanics_revision=ENGINE_MECHANICS_REVISION)
            meta=original_metadata();meta['metadata']['model_config']['categorical_vocab_size']=vocab.size
            inventory=record(root/'inventory.json',meta)
            profile=phase.ChampionProfile.read(inventory['path'],expected_sha256=inventory['sha256'])
            pool=record(root/'pool.npz',b'synthetic-placeholder-not-loaded-as-NPZ')
            with patch.object(phase,'GAMES_PER_ARM',4):
                recipe=phase.bind_plan(profile,labels,category_vocabulary=vocab,run_id='unit',arm='B',replicate=0,
                    iterations=tiny_plan().iterations,pool_sha256=pool['sha256'],selection_seed=9,set_source='sets-24c80eef')
            recipe=replace(recipe,set_source='sets-24c80eef',mechanics_revision=ENGINE_MECHANICS_REVISION)
            if evaluation:recipe=replace(recipe,evaluation=run.EvaluationProtocol('c'*64))
            document=record(root/'plan.json',recipe.manifest())
            vocab_doc=dict(tokens=vocab.tokens,oov_buckets=16,aliases={},
                category_vocab_sha256=record_lin.category_vocabulary_sha256,source_hash=record_lin.source_hash)
            set_source.write_declaration(vocab_doc,'sets-24c80eef')
            category=record(root/'vocabulary.json',vocab_doc)
            runtime=dict(schema=w.SCHEMA,source_commit='a'*40,control_inventory=inventory,category_vocabulary=category,
                constructor_pool=pool,gender_policy=None,
                set_source=dict(name='sets-24c80eef',root='/unit/december'),
                mechanics_revision=ENGINE_MECHANICS_REVISION,
                showdown=dict(root='/unit/showdown',commit=ENGINE_MECHANICS_REVISION,
                    compiled_tree_sha256='d'*64,node=record(root/'node',b'fake-node-never-executed')),
                versions=dict(python='unit',jax='unit',numpy='unit',torch='unit',torch_cuda='unit'),
                memory_policy=dict(environment=dict(zip(w.ENV_KEYS,('false',None,None))),torch_fraction=None),
                precision_policy=dict(training='bfloat16',inference='bfloat16',jax_x64=False,jax_matmul='highest',torch_matmul='highest'))
            runtime_record=record(root/'runtime.json',runtime)
        return recipe,contract,record_lin,document,runtime_record,runtime

    def load_december(self,document,runtime,record_lin):
        from types import MappingProxyType
        from pokezero import set_source
        with patch.object(set_source,'LINEAGES',MappingProxyType({'sets-24c80eef':record_lin})),patch.object(phase,'GAMES_PER_ARM',4):
            return w.load_inputs(declaration=document['path'],expected_declaration_sha256=document['sha256'],
                runtime=runtime['path'],expected_runtime_sha256=runtime['sha256'],arm='B0',enable_v5=True)

    def test_legacy_prepare_runtime_refuses_and_device_runtime_wires_december_compile(self):
        """Legacy retained-FULL prepare_runtime is retired on the December GPU tree (refuses April
        via EngineMechanicsMismatch and December via SET_SOURCE_DEVICE_ONLY); active December
        compile wiring runs through prepare_device_runtime."""
        from types import MappingProxyType
        from pokezero import declared_binding,set_source
        from gpu_engine import source_provenance,public_belief,v4_encoder,v5_device_backend
        from gpu_engine import engine_request_source as requests
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'apr').mkdir();(root/'dec').mkdir()
            _,apr_contract,apr_doc,apr_rt,_=self.fixture(root/'apr')
            apr_inputs=self.load(apr_doc,apr_rt,apr_contract)
            with patch.object(requests,'load_source_rules',side_effect=AssertionError('load_source_rules reached')):
                with self.assertRaises(ValueError):
                    w.prepare_runtime(apr_inputs)
            _,dec_contract,record_lin,dec_doc,dec_rt,dec_raw=self.december_fixture(root/'dec')
            dec_inputs=self.load_december(dec_doc,dec_rt,record_lin)
            with patch.object(requests,'load_source_rules',side_effect=AssertionError('load_source_rules reached')):
                with self.assertRaisesRegex(ValueError,'device route only'):
                    w.prepare_runtime(dec_inputs)
            with ExitStack() as stack:
                stack.enter_context(patch.object(set_source,'LINEAGES',MappingProxyType({'sets-24c80eef':record_lin})))
                gen=set_source.set_generator('sets-24c80eef')
                metadata=dict(compiled_tree=dict(sha256=dec_raw['showdown']['compiled_tree_sha256']),
                    source_commit_label=ENGINE_MECHANICS_REVISION,
                    set_generator=gen,set_generator_sha256=set_source.set_generator_sha256(gen))
                pool=NS(metadata=lambda:metadata);v=dec_inputs.vocabulary
                source=NS(metadata=NS(source_hash=record_lin.source_hash))
                catalog=NS(moves=object(),vocabulary=CategoryVocabulary(tuple(v['tokens']),v['oov_buckets'],v['aliases']),
                    masks=NS(**dict(dec_contract.feature_masks)))
                prepared_sentinel=object()
                stack.enter_context(patch.object(w,'verify_mechanics_checkout',return_value=NS(dex=object())))
                stack.enter_context(patch.object(declared_binding,'checked_dex',return_value=object()))
                stack.enter_context(patch.object(w,'declared_tables',return_value=NS(world=NS(source=source))))
                stack.enter_context(patch.object(public_belief,'compile_source',return_value=object()))
                compile_enc=stack.enter_context(patch.object(v4_encoder,'compile_encoder',return_value=catalog))
                stack.enter_context(patch.object(source_provenance,'load_constructor_pool',return_value=pool))
                stack.enter_context(patch.object(source_provenance,'_pool',return_value={'pool_sha256':dec_inputs.plan.pool_sha256}))
                prep=stack.enter_context(patch.object(v5_device_backend,'prepare',return_value=prepared_sentinel))
                got_prepared,got_pool,got_public,got_contract=w.prepare_device_runtime(dec_inputs)
            self.assertIs(got_prepared,prepared_sentinel);self.assertIs(got_pool,pool)
            self.assertIsNone(got_public);self.assertIsNone(got_contract)
            self.assertEqual(compile_enc.call_args.kwargs['checkpoint_sha256'],dec_contract.checkpoint_sha256)
            self.assertEqual(prep.call_args.args,(catalog,source,pool))
            self.assertEqual(prep.call_args.kwargs['source_commit'],dec_raw['source_commit'])


if __name__=='__main__':unittest.main()
