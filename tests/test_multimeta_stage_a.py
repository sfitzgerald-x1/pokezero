"""Small stdlib fixtures. Isolate the host modules from the training package initializer."""
from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
POWER = dict(shape='power', knee_game=90_000_000, end_game=135_000_000, end_fraction=.5,
             warmup_updates=24000, peak_lr=1.18e-4)
LAUNCH = dict(recipe='R2x1', lr_scaling='sqrt', lr_warmup_updates=24000)
POLICY = dict(retain_every_rounds=100, pin_completed_rounds=[4500, 5400, 6000, 6750])
TRUNK = dict(games=135_000_000, continuous_schedule=POWER, block_games=5000, out='run',
             row_permutation_seed=1582026, checkpoint_retention=POLICY)


class HostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package = ModuleType('pokezero')
        package.__path__ = [str(ROOT / 'src/pokezero')]
        stubs = dict(v5_contract=NS(_binding=lambda digest: None), v5_run=NS(), v5_training=NS(),
                     v5_model=NS(V5ModelConfig=object), v5_loss=NS(V5LossConfig=object),
                     category_vocab=NS(CategoryVocabulary=object, ExtendedCategoryVocabulary=object,
                                       category_identity_payload=None), live_protocol_actor=NS(ActorContract=object),
                     mixture_runtime=NS(FORMAT_KEYS=()), rulesets=NS(), set_source=NS(), set_source_mixture=NS(),
                     shared_gen3_vocab=NS(), v2_trainer=NS(BatchOrder=object, Trainer=object))
        modules = {'pokezero': package, **{'pokezero.' + k: v for k, v in stubs.items()}}
        # Load a fresh isolated copy even when run after the full integration tests.
        with patch.dict(sys.modules, modules), patch.object(sys, 'path', [str(ROOT / 'tools'), *sys.path]):
            for name in tuple(sys.modules):
                if name.startswith('pokezero.') and name not in modules:
                    del sys.modules[name]
            for name in ('build_multimeta_plan', 'monthly_metas'):
                sys.modules.pop(name, None)
            cls.phase = importlib.import_module('pokezero.v5_phasec')
            cls.worker = importlib.import_module('pokezero.v5_worker')
            cls.options = importlib.import_module('pokezero.multimeta_trunk')
            cls.schedule = importlib.import_module('pokezero.v2_campaign_schedule')
            cls.start = importlib.import_module('pokezero.v2_lr_start')
            cls.state = importlib.import_module('pokezero.v2_fused_state')
            cls.retention = importlib.import_module('pokezero.checkpoint_retention')
            cls.metas = importlib.import_module('monthly_metas')
            cls.builder = importlib.import_module('build_multimeta_plan')
            # Exercise the real CLI without importing the collector or numerical libraries.
            engine = ModuleType('gpu_engine')
            engine.__path__ = [str(ROOT / 'gpu_engine')]
            with patch.dict(sys.modules, {'gpu_engine': engine, 'numpy': NS(), 'gpu_engine.v2_bench_collector': NS(log=None)}):
                sys.modules.pop('gpu_engine.v2_fused', None)
                cls.fused = importlib.import_module('gpu_engine.v2_fused')
            cls.modules = {k: v for k, v in sys.modules.items() if k == 'pokezero' or k.startswith('pokezero.')}
            cls.modules['gpu_engine.v2_fused'] = cls.fused

    def setUp(self):
        isolated = patch.dict(sys.modules, self.modules)
        isolated.start()
        self.addCleanup(isolated.stop)

    def test_production_horizons_and_exact_packing(self):
        for games in (100, 120, 135, 150, 200):
            self.assertTrue(self.phase.supported_rounds(games * 50, False))
            self.assertTrue(self.phase.fork_duration_supported(games * 10**6, 10**7, linear_tail=True))
            draft = dict(trunk=dict(games=games * 10**6, formats=[]))
            self.assertEqual(self.metas.draft_options(draft, packed=False, smoke_games=None), draft)
        self.assertFalse(self.phase.supported_rounds(6751, False))
        draft = dict(trunk=dict(TRUNK, formats=[], sampling_seed=2, addresses=dict(stream_start=180_000)), launch=LAUNCH)
        trunk = self.metas.draft_options(draft, packed=True, smoke_games=None)['trunk']
        self.assertEqual(trunk['row_permutation_seed'], 1582026)
        offsets = self.metas._packed_offsets(trunk, [NS(weight=1)] * 9)
        self.assertEqual(len(offsets) - 1, 6750)
        self.assertEqual(divmod(trunk['games'], 5000), (27000, 0))
        self.assertEqual(divmod(27000, 9), (3000, 0))
        self.assertEqual(offsets[-1], (30_000_000,) * 9)
        self.assertEqual(sum(offsets[6000]), 240_000_000)
        for prev, curr in zip(offsets, offsets[1:]):
            self.assertEqual(sorted(b - a for a, b in zip(prev, curr)), [0]*5 + [10000]*4)

    def test_global_permutation_is_repeatable_across_rank_partitions(self):
        # Exercise the real vector hash one row at a time using wrapping unsigned scalars.
        class Word(int):
            def __new__(cls, value):
                return super().__new__(cls, value % 2**64)

            def __add__(self, other):
                return Word(int(self) + other)

            def __mul__(self, other):
                return Word(int(self) * other)

            def __xor__(self, other):
                return Word(int(self) ^ other)

            def astype(self, dtype):
                return dtype(self)

        class Row(tuple):
            def __getitem__(self, index):
                return Word(super().__getitem__(index[1]))

        arrays = NS(ndarray=tuple, uint64=Word, int64=int, errstate=lambda **kw: nullcontext(),
                    asarray=lambda keys, dtype: Row(keys), full=lambda n, value, dtype: Word(value))
        with patch.dict(sys.modules, numpy=arrays):
            sys.modules.pop('pokezero.v2_distributed', None)
            distributed = importlib.import_module('pokezero.v2_distributed')
        seed = self.options.trunk_options(TRUNK, LAUNCH)['row_permutation_seed']
        keys = [(180000 + rank*5000 + game, 1, 0) for rank in range(4) for game in range(8)]

        def order(rows, iteration, salt=seed):
            return sorted(rows, key=lambda key: (key[1], distributed.row_permutation_keys(key, salt, iteration), key))

        self.assertEqual(distributed.row_permutation_keys((9, 0, 0), seed, 2),
                         distributed.row_permutation_keys((9, 7, 1), seed, 2))
        first = order(keys, 2)
        self.assertEqual(first, order(reversed(keys), 2))
        self.assertCountEqual(first, keys)
        self.assertGreater(len({row[0] // 5000 for row in first[:8]}), 1)
        self.assertNotEqual(first, order(keys, 3))
        self.assertNotEqual(first, order(keys, 2, seed+1))

    def test_power_and_linear_handoff(self):
        spec = self.options.trunk_options(TRUNK, LAUNCH)['continuous_schedule']
        decay = spec.decay()
        peak = self.start.scaled_peak_rate(2048, 'sqrt')
        self.assertEqual(spec.peak_lr, peak)
        start = self.schedule.CampaignStart(self.start.LRStart('sqrt', 24000), peak)
        self.assertEqual(start.rate_at(23999), peak)
        self.assertLess(start.rate_at(23998), peak)
        for game, rate in [(0, 1.18e-4), (90, 1.18e-4), (100, 9.8551e-5), (108, 8.6401e-5),
                           (120, 7.2160e-5), (135, 5.90e-5)]:
            self.assertAlmostEqual(peak * decay.fraction_at(game * 10**6), rate, delta=6e-10)
        with self.assertRaises(ValueError):
            decay.fraction_at(135_000_001)
        anchor = self.schedule.CheckpointAnchor('a'*64, spec.end_game, 30000, peak * decay.fraction_at(spec.end_game))
        tail = decay.fork_linear_tail(start, anchor, end_game=145_000_000, final_rate=1e-6)
        first = tail.window_rate(start, NS(start_game=spec.end_game, end_game=135_020_000),
                                 completed_updates=30000, offset=0, window_updates=220)
        self.assertEqual(first, anchor.applied_lr)
        self.assertAlmostEqual(first, 5.9e-5)

    def test_invalid_controls(self):
        for changes in [dict(lr_trunk='wsd'), dict(continuous_schedule=None),
                        *(dict(continuous_schedule=dict(POWER, **change)) for change in [
                            dict(shape='wsd'), dict(knee_game=True), dict(knee_game=135_000_000),
                            dict(end_game=120_000_000), dict(end_fraction=1.), dict(warmup_updates=1),
                            dict(peak_lr=float('nan')), dict(extra=1)]),
                        *(dict(row_permutation_seed=s) for s in (None, True, -1, 2**63)),
                        *(dict(checkpoint_retention=r) for r in [None, dict(retain_every_rounds=0),
                            dict(pin_completed_rounds=[0]), dict(pin_completed_rounds=[6751])])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.options.trunk_options(dict(TRUNK, **changes), LAUNCH)
        with self.assertRaises(ValueError):
            self.options.trunk_options(dict(games=135_000_000, lr_trunk='power'), LAUNCH)

    def test_required_controls_at_every_boundary(self):
        block = dict(games=100_000_000, block_games=5000, out='run', lr_trunk='wsd')
        missing_seed = dict(TRUNK)
        del missing_seed['row_permutation_seed']
        missing_policy = dict(TRUNK)
        del missing_policy['checkpoint_retention']
        cases = [(block, 'row_permutation_seed'), (missing_seed, 'row_permutation_seed'),
                 (dict(TRUNK, row_permutation_seed=17), 'row_permutation_seed'),
                 (missing_policy, 'checkpoint_retention')]
        for change in (dict(retain_every_rounds=7000), dict(retain_every_rounds=200),
                       dict(pin_completed_rounds=[]), dict(pin_completed_rounds=[5400, 6000, 6750]),
                       dict(retain_last_committed=1)):
            cases.append((dict(TRUNK, checkpoint_retention=dict(POLICY, **change)), next(iter(change))))
        for trunk, error in cases:
            with self.subTest(trunk=trunk):
                recipe = dict(trunk=trunk, launch=LAUNCH, options=dict(learner_matmul_precision=None))
                with self.assertRaisesRegex(ValueError, error):
                    self.options.trunk_options(trunk, LAUNCH)
                with self.assertRaisesRegex(ValueError, error):
                    self.builder.launch_argv(recipe, 'trunk', [dict(path='file', sha256='a'*64)]*2)
                document = dict(trunk, iterations=range(trunk['games'] // 20_000))
                document['set_source_mixture'] = dict(block_games=document.pop('block_games'))
                with self.assertRaisesRegex(ValueError, error):
                    self.worker._declared_plan(document, None, 'B0', None)

                schedule = self.options.PowerSchedule(**POWER) if 'continuous_schedule' in trunk else None
                policy = None
                if 'checkpoint_retention' in trunk:
                    raw = trunk['checkpoint_retention']
                    policy = self.options.CheckpointRetention(raw['retain_every_rounds'], tuple(raw['pin_completed_rounds']))
                    # Simulate a corrupt object that bypassed constructor validation.
                    if 'retain_last_committed' in raw:
                        object.__setattr__(policy, 'retain_last_committed', raw['retain_last_committed'])
                plan = NS(continuous_schedule=schedule, row_permutation_seed=trunk.get('row_permutation_seed'),
                          checkpoint_retention=policy, iterations=document['iterations'], compact=True, smoke=False,
                          set_source_mixture=NS(block_games=5000), train=NS(learning_rate=POWER['peak_lr']),
                          game_offsets=[0, trunk['games']], lr_trunk=trunk.get('lr_trunk'), fork_tail_end_lr=None)
                with self.assertRaisesRegex(ValueError, error):
                    self.options.check_plan(plan)
                with patch.dict(sys.modules, {'gpu_engine.v2_fused': None}), self.assertRaisesRegex(ValueError, error):
                    self.builder.check_argv([], plan)
                with self.assertRaisesRegex(ValueError, error):
                    self.state.check_declared_learner_options(plan, lr_trunk=plan.lr_trunk, fork_tail_end_lr=None,
                        lr_decay=schedule.decay() if schedule else None, warmup_updates=24000, row_order='file',
                        row_permutation_seed=plan.row_permutation_seed, checkpoint_retention=policy)

    def test_stronger_policy_and_shorter_horizon(self):
        policy = dict(retain_every_rounds=25, pin_completed_rounds=[42, 4500, 5400, 6000], retain_last_committed=3)
        trunk = dict(TRUNK, games=120_000_000, continuous_schedule=dict(POWER, end_game=120_000_000),
                     checkpoint_retention=policy)
        options = self.options.trunk_options(trunk, LAUNCH)
        document = self.options.manifest_options(NS(**options))
        self.assertEqual(document['checkpoint_retention'], policy)
        self.assertEqual(self.options.read_options(document), options)
        retention = options['checkpoint_retention']
        self.assertIn(41, retention.iterations(6000))
        self.assertIn('--retain-last-committed', retention.argv())
        rows = [dict(iteration=i, path=str(i)) for i in range(5)]
        self.assertEqual(self.retention.retained_full_checkpoints(rows, set(), retain_last_committed=3), {'2', '3', '4'})

    def test_documented_production_trunk(self):
        docs = (ROOT / 'docs/set_source.md').read_text()
        block = docs.split('For the 135M trunk,', 1)[1].split('```json\n', 1)[1].split('\n```', 1)[0]
        trunk = json.loads(block)
        options = self.options.trunk_options(trunk, LAUNCH)
        self.assertEqual(trunk, dict(games=135_000_000, block_games=5000, pool_addressing='packed',
            row_permutation_seed=1582026, continuous_schedule=POWER,
            checkpoint_retention=dict(POLICY, retain_last_committed=2)))
        self.assertEqual(options['checkpoint_retention'].iterations(6750), set(range(99, 6750, 100)) | {6749})

    def test_cli_only_mixture_decay_refused_on_launch_and_resume(self):
        policy = self.options.trunk_options(TRUNK, LAUNCH)['checkpoint_retention']
        for seed, retention in [(17, policy), (1582026, None), (1582026, replace(policy, retain_every_rounds=200)),
                                (1582026, replace(policy, pin_completed_rounds=())), (1582026, policy)]:
            plan = NS(set_source_mixture=NS(block_games=5000), iterations=range(6750), continuous_schedule=None,
                      checkpoint_retention=retention, row_permutation_seed=seed)
            argv = ['--declaration', 'file', '--reference-run', 'none', '--out', 'run', '--row-order', 'file',
                    '--row-permutation-seed', str(seed), '--lr-start', 'sqrt', '--lr-warmup-updates', '24000',
                    '--campaign-anneal', '--lr-decay', 'power:knee_game=90000000,end_game=135000000,end_fraction=0.5']
            if retention:
                argv.extend(retention.argv())
            for extra in ([], ['--require-resume']):
                with self.subTest(seed=seed, retention=retention, extra=extra):
                    args = self.fused.parse_args(argv + extra)
                    with self.assertRaisesRegex(ValueError, 'continuous_schedule'):
                        self.state.check_declared_learner_options(plan, lr_trunk=args.lr_trunk, fork_tail_end_lr=None,
                            lr_decay=args.lr_decay, warmup_updates=args.lr_start.warmup_updates, row_order=args.row_order,
                            row_permutation_seed=args.row_permutation_seed, checkpoint_retention=args.checkpoint_retention)
        # Standalone campaigns still support CLI decay.
        self.state.check_declared_learner_options(NS(), lr_trunk=None, fork_tail_end_lr=None, lr_decay=args.lr_decay)

    def test_shuffled_launch_json_enters_single_rank_worker(self):
        recipe = dict(trunk=TRUNK, launch=LAUNCH, options=dict(learner_matmul_precision='high'))
        plan = NS(**self.options.trunk_options(TRUNK, LAUNCH), train=NS(), smoke=False, pool_addressing='packed',
                  iterations=range(6750), lr_trunk=None, fork_tail_end_lr=None, manifest=dict,
                  set_source_mixture=NS(block_games=5000, sha256='a'*64))
        # Stub file bindings and the model recipe only. Write and parse the actual launch command.
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'plan'
            recipe['trunk'] = dict(TRUNK, out=str(Path(folder) / 'run'))
            with patch.multiple(self.builder, v5_run=NS(_json=json.dumps), declaration_identity=lambda d: 'b'*64,
                                reread=lambda *a: b'{}', runtime_document=lambda *a: {},
                                mixture_runtime=NS(metadata=lambda *a: None), peak_rate=lambda *a: POWER['peak_lr']):
                self.builder.write(recipe, {'trunk': (plan, [])}, None, NS(document=dict), out)
            launch = json.loads((out / 'launch.json').read_bytes())['trunk']
            target = importlib.import_module(launch['module'])
            # Stop at the first output write, before the worker imports Torch.
            with patch.object(target, 'check_token_backward_ranks', wraps=target.check_token_backward_ranks) as check, \
                    patch.object(Path, 'mkdir', side_effect=StopIteration), self.assertRaises(StopIteration):
                target.main(launch['argv'])
            args, distribution = check.call_args.args
            self.assertEqual((args.row_order, args.row_permutation_seed), ('file', 1582026))
            self.assertEqual((distribution.rank, distribution.world_size, distribution.process_group), (0, 1, None))

    def test_launch_and_resume_match_readback(self):
        options = self.options.trunk_options(TRUNK, LAUNCH)
        plan = NS(**options, train=NS(learning_rate=POWER['peak_lr']), compact=True, smoke=False, iterations=range(6750),
                  game_offsets=[0, TRUNK['games']], lr_trunk=None, fork_tail_end_lr=None, set_source_mixture=object())
        self.options.check_plan(plan)
        document = json.loads(json.dumps(self.options.manifest_options(plan)))
        self.assertEqual(self.options.read_options(document), options)
        with self.assertRaises(ValueError):
            self.options.check_plan(NS(**dict(vars(plan), row_permutation_seed=None)))
        recipe = dict(trunk=TRUNK, launch=LAUNCH, options=dict(learner_matmul_precision='high'))
        argv = self.builder.launch_argv(recipe, 'trunk', [dict(path='file', sha256='a'*64)]*2)
        self.assertNotIn('--lr-trunk', argv)
        for key, value in [('--row-order', 'file'), ('--row-permutation-seed', '1582026'),
                           ('--lr-decay', 'power:knee_game=90000000,end_game=135000000,end_fraction=0.5'),
                           ('--retain-every-rounds', '100'), ('--lr-warmup-updates', '24000')]:
            self.assertEqual(argv[argv.index(key)+1], value)
        self.assertEqual([argv[i+1] for i, key in enumerate(argv) if key == '--pin-completed-round'],
                         ['4500', '5400', '6000', '6750'])
        decay = plan.continuous_schedule.decay()
        args = dict(lr_trunk=None, fork_tail_end_lr=None, lr_decay=decay, warmup_updates=24000,
                    row_order='file', row_permutation_seed=1582026, checkpoint_retention=plan.checkpoint_retention)
        check = self.state.check_declared_learner_options
        check(plan, **args)
        for changes in [dict(row_permutation_seed=None), dict(row_permutation_seed=1), dict(row_order='tick'),
                        dict(lr_decay=None), dict(warmup_updates=1), dict(checkpoint_retention=None),
                        *(dict(lr_decay=replace(decay, **c)) for c in
                          [dict(end_fraction=.6), dict(knee_game=1), dict(end_game=140_000_000)])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(plan, **dict(args, **changes))
        plan.train.learning_rate /= 2
        with self.assertRaises(ValueError):
            check(plan, **args)

    def test_legacy_bytes(self):
        old = dict(games=100_000_000, out='run')
        self.assertEqual(self.options.trunk_options(old, LAUNCH), dict(lr_trunk='wsd'))
        base = NS(continuous_schedule=None, row_permutation_seed=None, checkpoint_retention=None)
        self.assertEqual(self.options.manifest_options(base), {})
        self.state.check_declared_learner_options(base, lr_trunk='wsd', fork_tail_end_lr=None)
        recipe = dict(trunk=old, launch=LAUNCH, options=dict(learner_matmul_precision=None))
        argv = self.builder.launch_argv(recipe, 'trunk', [dict(path='file', sha256='abc')]*2)
        self.assertEqual(' '.join(argv).encode(), b'--declaration file --declaration-sha256 abc --runtime file '
                         b'--runtime-sha256 abc --plan-arm B0 --out run --lr-start sqrt --lr-warmup-updates 24000 '
                         b'--campaign-anneal --recipe R2x1 --reference-run none --lr-trunk wsd')

    def test_retained_rounds(self):
        policy = self.options.trunk_options(TRUNK, LAUNCH)['checkpoint_retention']
        pins = policy.iterations(6750)
        self.assertEqual(pins, set(range(99, 6750, 100)) | {6749})
        rows = [dict(iteration=i, path=str(i)) for i in range(-1, 6750)]
        keep = self.retention.retained_full_checkpoints(rows, pins)
        self.assertEqual(keep, {str(i) for i in pins | {-1, 6748}})
        self.assertEqual(len(keep), 70)

    def test_block_seed_reaches_both_roles(self):
        trunk = dict(games=100_000_000, out='run', block_games=5000, row_permutation_seed=1582026)
        self.assertEqual(self.options.trunk_options(trunk, LAUNCH), dict(lr_trunk='wsd', row_permutation_seed=1582026))
        child = dict(parent=dict(games=100_000_000, checkpoint_sha256='b'*64), optimizer='carry',
                     out='tail', lr_schedule='carry', tail_end_lr=1e-6)
        recipe = dict(trunk=trunk, launch=LAUNCH, specialize=child,
                      options=dict(learner_matmul_precision=None))
        for role in ('trunk', 'specialize'):
            argv = self.builder.launch_argv(recipe, role, [dict(path='file', sha256='a'*64)]*2, trunk_identity='c'*64)
            self.assertEqual(argv[argv.index('--row-permutation-seed')+1], '1582026')
            self.assertEqual('--lr-trunk' in argv, role == 'trunk')
            self.assertEqual('--fork-linear-tail' in argv, role == 'specialize')

    def test_power_parent_child_has_its_own_linear_schedule_and_resume_seed(self):
        import math
        child = dict(parent=dict(games=135_000_000, checkpoint_sha256='b'*64), optimizer='carry',
                     out='tail', lr_schedule='carry', tail_end_lr=1e-6, row_permutation_seed=73)
        recipe = dict(trunk=TRUNK, launch=LAUNCH, specialize=child, options=dict(learner_matmul_precision='high'))
        argv = self.builder.launch_argv(recipe, 'specialize', [dict(path='file', sha256='a'*64)]*2,
                                        trunk_identity='c'*64)
        plan = NS(set_source_mixture=NS(block_games=5000), row_permutation_seed=73, checkpoint_retention=None,
                  continuous_schedule=None, lr_trunk=None, fork_tail_end_lr=1e-6)
        with patch.object(self.fused.np, 'isfinite', math.isfinite, create=True):
            self.builder.check_argv(argv, plan)
        self.assertFalse({'--lr-trunk', '--lr-decay', '--retain-every-rounds'} & set(argv))
        for seed in (None, 1582026):
            with self.assertRaisesRegex(ValueError, 'row-permutation-seed'):
                self.state.check_declared_learner_options(plan, lr_trunk=None, fork_tail_end_lr=1e-6,
                                                         row_order='file', row_permutation_seed=seed)

    def test_crash_recovery_and_old_cuts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / 'source'
            root.mkdir()
            artifacts = root / 'artifacts'
            artifacts.mkdir()
            declared = dict(row_permutation=dict(seed=1582026), cap_as_tie='CAPPED_IS_TIE_OUTCOME_0_ELIGIBLE')
            campaign = asdict(self.options.PowerSchedule(**POWER).decay())
            end = 0
            rows = []
            for i in range(-1, 7):
                relative = f'artifacts/train-{i}.pt'
                payload = str(i).encode()
                (root / relative).write_bytes(payload)
                (artifacts / f'actor-{i}.npz').touch()
                (artifacts / f'train-{i}.pt.encoding.json').touch()
                row = dict(iteration=i, checkpoint=relative, checkpoint_sha256=hashlib.sha256(payload).hexdigest())
                rows.append(row)
                if i < 0:
                    continue
                report = dict(iteration=i, snapshot=row, training=dict(campaign_schedule=campaign))
                end = self.state.append_round(root, end, report, {})
                if i == 5:  # The seventh report reaches disk but its pointer never commits.
                    pointer = dict(distribution=dict(declared=declared), campaign_schedule=campaign, row_order='file',
                                   round_ledger=dict(schema=self.state.SCHEMA, committed_bytes=end,
                                   completed_rounds=6, initializer=rows[0], latest_snapshot=row))
                    (root / 'state.json').write_text(json.dumps(pointer))
            snapshots = [NS(**r) for r in self.state.read_state(root)['snapshots']]
            prune = self.retention.prune_snapshots
            for recovery in (False, True):
                prune(root, snapshots, {1, 2}, 0, recovery=recovery, retain_last_committed=3)
                self.assertTrue((artifacts / 'train-3.pt').exists())
            prune(root, snapshots, {1}, 0, recovery=False)
            self.assertFalse((artifacts / 'train-3.pt').exists())
            self.assertTrue((artifacts / 'train-2.pt').exists())
            for _ in range(2):
                prune(root, snapshots, {1}, 0, recovery=True)
                self.assertEqual([s.iteration for s in snapshots if (root / s.checkpoint).exists()], [-1, 1, 4, 5])
            for i in (1, 4, 5):
                snap = snapshots[i+1]
                cut = self.state.committed_prefix(root, i+1, snap.checkpoint_sha256)
                self.assertEqual(cut['latest_snapshot'], vars(snap))
                output = root.parent / f'cut-{i}'
                output.mkdir()
                contract = dict(declared=dict(declared, branch=dict(rounds=i+1)))
                wrong = dict(declared=dict(contract['declared'], row_permutation=dict(seed=7)))
                with self.assertRaises(ValueError):
                    self.state.write_branch(output, root, i+1, snap.checkpoint_sha256, contract=wrong)
                self.state.write_branch(output, root, i+1, snap.checkpoint_sha256, contract=contract)
                branch = self.state.read_state(output)
                self.assertEqual(branch['snapshots'][-1], vars(snap))
                self.assertEqual(branch['campaign_schedule'], campaign)
                self.assertEqual(branch['distribution'], contract)
                self.assertEqual(hashlib.sha256((root / snap.checkpoint).read_bytes()).hexdigest(), snap.checkpoint_sha256)
            self.assertTrue((artifacts / 'train-6.pt').exists())
            for i in range(-1, 7):
                self.assertTrue((artifacts / f'actor-{i}.npz').exists())
                self.assertTrue((artifacts / f'train-{i}.pt.encoding.json').exists())

    def test_foreign_paths_symlinks_and_branch_ownership(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            artifacts = root / 'artifacts'
            artifacts.mkdir()
            other = root / 'other.pt'
            other.write_bytes(b'other')
            digest = hashlib.sha256(b'other').hexdigest()
            rows = [dict(iteration=i, path=f'artifacts/train-{i}.pt', sha256=digest) for i in range(3)]
            prune = self.retention.retain_full_checkpoints
            for path in ('../other.pt', str(other), 'artifacts/actor-0.npz', 'artifacts/train-0-other.pt'):
                with self.assertRaises(ValueError):
                    prune(root, [dict(rows[0], path=path), *rows[1:]], set())
            path = root / rows[0]['path']
            path.write_bytes(b'new owner')
            with self.assertRaises(ValueError):
                prune(root, rows, set())
            self.assertEqual(path.read_bytes(), b'new owner')
            path.unlink()
            path.symlink_to(other)
            with self.assertRaises(ValueError):
                prune(root, rows, set())
            snapshots = [NS(iteration=-1), *(NS(iteration=r['iteration'], checkpoint=r['path'],
                                                 checkpoint_sha256=digest) for r in rows)]
            self.retention.prune_snapshots(root, snapshots, set(), 1, recovery=True)
            self.assertTrue(path.is_symlink())
            artifacts.rename(root / 'foreign')
            artifacts.symlink_to(root / 'foreign', target_is_directory=True)
            with self.assertRaises(ValueError):
                prune(root, rows, set())
            self.assertEqual(other.read_bytes(), b'other')
