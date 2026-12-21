"""Resume through the fused entry refuses mismatched run and checkpoint identity."""
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gpu_engine import v2_fused
from gpu_engine.v2_distributed import Distribution
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import checkpoint_self_moves, v2_trainer, v5_run
from test_v2_trainer import configurations
from _bounded_spawn import spawn_bounded

DECLARED_SET_SOURCE = 'sets-24c80eef'

try:
    import torch
except ImportError:
    torch = None


def exercise_resume(root, distribution=None):
    from pokezero import mechanics_revision as mr, set_source as ss
    model, loss, train = configurations()
    declaration = {'fixture': 'fused-resume', 'self_moves': False}
    ss.write_declaration(declaration, DECLARED_SET_SOURCE)
    mr.write_declaration(declaration, ENGINE_MECHANICS_REVISION)
    # Declared as every run on the December engine is: its set source and the engine's mechanics revision (an
    # undeclared contract means the champion's April mechanics, which Distribution.bind refuses).
    plan = SimpleNamespace(model=model, loss=loss, train=train, self_moves=False, evaluation=None, iterations=(), games=(),
                           manifest=lambda: declaration, set_source=DECLARED_SET_SOURCE,
                           mechanics_revision=ENGINE_MECHANICS_REVISION)
    context = dict(plan=plan, declared={}, preparation_seconds=0)
    checkpoint = root / 'on.pt'
    snapshot = v5_run.Snapshot(-1, checkpoint.name, v2_fused.sha(checkpoint), 'initial.npz',
                              'a' * 64, v5_run._sha(model.metadata()))
    events = [{'kind': 'SNAPSHOT', 'payload': asdict(snapshot)}]
    argv = ['--config', 'unused.json', '--reference-run', str(root), '--torch-memory-fraction', '0']
    rank = 0 if distribution is None else distribution.rank
    if distribution is not None:
        args = v2_fused.argument_parser().parse_args([*argv, '--out', str(root)])
        distribution.bind(context, args)

    cases = {
        'self_moves': 'checkpoint self_moves differs from explicit expectation',
        'digest': 'original checkpoint SHA256 differs',
        'plan': 'original fused run declaration binding required',
        'placement': ('distributed fused run requires its original placement' if distribution is None
                      else 'resume requires identical source/runtime/rank/game/batch contract'),
    }
    assertions = unittest.TestCase()
    for case, message in cases.items():
        out = root / case
        state = dict(snapshots=[asdict(snapshot)], reports=[], row_order='file',
                     declaration_sha256=v5_run._sha(declaration), checkpoint_encoding_receipts={})
        if distribution is not None:
            state['distribution'] = distribution.contract
        if case == 'digest':
            state['snapshots'][0]['checkpoint_sha256'] = 'b' * 64
        elif case == 'plan':
            state['declaration_sha256'] = 'c' * 64
        elif case == 'placement':
            state['distribution'] = dict(state.get('distribution', {}), world_size=2)
        if rank == 0:
            out.mkdir()
            (out / checkpoint.name).hardlink_to(checkpoint)
            v2_fused.write_json(out / 'state.json', state)
        if distribution is not None:
            distribution.barrier()
        with (patch.object(v2_fused, 'prepare', return_value=context),
              patch.object(checkpoint_self_moves, 'verified_run', return_value=(None, None, events)),
              assertions.assertRaisesRegex(ValueError, message)):
            v2_fused.main([*argv, '--out', str(out)], distribution=distribution)


def exercise_rank(rank, root):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank,
                            world_size=4, timeout=timedelta(seconds=90))
    try:
        exercise_resume(root, Distribution(rank, 4, dist.group.WORLD))
    finally:
        dist.destroy_process_group()


def spawn_ranks(test, function, args, nprocs=4):
    """Run ``function`` on ``nprocs`` processes; a rank's failed assertion fails this test instead of erroring it."""
    try:
        spawn_bounded(test, function, args, nprocs, describe=f'spawn_ranks({function.__name__})')
    except torch.multiprocessing.ProcessRaisedException as error:
        if 'AssertionError' in str(error):
            test.fail(f'a rank failed an assertion:\n{error}')
        raise


def exercise_fixed_startup(rank, root, snapshot):
    """Small four-CPU-rank check for both native initialization paths."""
    import torch.distributed as dist
    from dataclasses import replace
    from gpu_engine import v2_bench_trainer
    from pokezero import v2_distributed, v2_fused_state, v5_training
    from pokezero.v2_campaign_schedule import ContinuousSchedule
    from pokezero.v2_lr_start import LRStart, scaled_peak_rate
    from test_v2_lr_start import tensor_bytes
    from test_v2_trainer import _fixed_token_store

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=(root / 'group').as_uri(), rank=rank,
                            world_size=4, timeout=timedelta(seconds=90))
    try:
        check = unittest.TestCase()
        init, proof = checkpoint_self_moves.original_initializer(root / 'ref', snapshot)
        model, loss, base, weights, _ = v2_bench_trainer.configurations(root / 'ref' / snapshot.checkpoint,
            expected_checkpoint_sha256=snapshot.checkpoint_sha256, expected_self_moves=True,
            off_provenance=proof, weights_only_initializer=init)
        config = v2_trainer.V2Config(distributed_rows=True, optimizer='single')
        options = dict(enable_v5=True, process_group=dist.group.WORLD)
        train = replace(base, precision='float32', batch_size=4, learning_rate_schedule='constant',
                        learning_rate=scaled_peak_rate(4, 'sqrt'))
        scratch = v2_trainer.create(model, loss, train, config, self_moves=True, **options)
        mode = v2_trainer.FIXED_ROLE_FP32
        anchor = snapshot.checkpoint_sha256
        with check.assertRaisesRegex(ValueError, 'initial checkpoint recipe differs from plan'):
            v2_fused.load_scratch_weights(scratch, root / 'ref' / snapshot.checkpoint, init, proof, replace(base, seed=base.seed + 1),
                                         checkpoint_sha256=anchor, run_declaration=(None,) * 4)
        with check.assertRaisesRegex(ValueError, 'verified initializer'):
            v2_fused.load_scratch_weights(scratch, root / 'ref' / snapshot.checkpoint, init, proof, base,
                                         checkpoint_sha256=anchor, run_declaration=(None,) * 4, fixed_request=(mode, 'a'*64))
        with check.assertRaisesRegex(ValueError, 'same scratch initializer'):
            v2_fused.load_scratch_weights(scratch, root / 'ref' / snapshot.checkpoint, init, proof, base,
                checkpoint_sha256=anchor, run_declaration=(None,) * 4, fixed_request=(mode, anchor) if rank else None)
        # The runtime may contain unrelated weights before the verified initializer is applied.
        with torch.no_grad():
            next(scratch.model.parameters()).add_(1)
        v2_fused.load_scratch_weights(scratch, root / 'ref' / snapshot.checkpoint, init, proof, base,
                                     checkpoint_sha256=anchor, run_declaration=(None,) * 4, fixed_request=(mode, anchor))
        check.assertEqual(tensor_bytes(scratch.model.state_dict()), tensor_bytes(weights))
        with check.assertRaisesRegex(ValueError, 'unbound runtime'):
            v2_fused.load_scratch_weights(scratch, root / 'ref' / snapshot.checkpoint, init, proof, base,
                                         checkpoint_sha256=anchor, run_declaration=(None,) * 4)

        def round_and_save(runtime, name, window=None):
            store = _fixed_token_store(rank, 4, runtime)
            store.store_id = name
            training = v2_distributed.DistributedTrainer(runtime).train(store, window=window)
            path = root / (name + '.pt')
            receipt = [v2_trainer.save_checkpoint(path, runtime)]
            dist.broadcast_object_list(receipt, src=0)
            return path, dict(world_size=4, training=training, snapshot=dict(checkpoint_sha256=receipt[0]['sha256']))

        path, commit = round_and_save(scratch, 'first')
        check.assertEqual(commit['training']['mode']['learner_token_backward'], mode)
        contract = dict(declared=dict(learner_token_backward=mode, fixed_token_startup_sha256=anchor))
        state = dict(distribution=contract, round_ledger=dict(initializer=asdict(snapshot), completed_rounds=1),
                     reports=[commit])
        check.assertEqual(v2_fused_state.token_backward_resume_contract(state, mode, anchor, startup=True), contract)
        with check.assertRaises(ValueError):
            v2_fused_state.token_backward_resume_contract(state, mode, commit['snapshot']['checkpoint_sha256'], startup=True)
        restored = v2_trainer.load_checkpoint(path, learner_token_backward=(mode, anchor), committed_report=commit,
            expected_checkpoint_sha256=commit['snapshot']['checkpoint_sha256'], **options)
        check.assertEqual(tensor_bytes(restored.optimizer.state_dict()), tensor_bytes(scratch.optimizer.state_dict()))
        check.assertEqual(tensor_bytes(restored.rng), tensor_bytes(scratch.rng))

        end = 100_000_000
        parent_config = replace(config, campaign=ContinuousSchedule('polynomial', end, .009, exponent=.6956),
                                lr_start=LRStart('sqrt', 1))
        parent = v2_trainer.create(model, loss, train, parent_config, self_moves=True, **options)
        path, commit = round_and_save(parent, 'parent', v5_training.DeclaredGameWindow(0, end, end))
        sha = commit['snapshot']['checkpoint_sha256']
        # Fixed token backward has no cooldown lineage on main: a fork from any parent with it bound is refused.
        with check.assertRaisesRegex(ValueError, 'no cooldown fork'):
            v2_trainer.load_campaign_cooldown(path, parent_checkpoint_sha256=sha, start_game=end, end_game=2 * end,
                learner_token_backward=(mode, sha), committed_report=commit, **options)
    finally:
        dist.destroy_process_group()


class TokenBackwardLaunchGuardTests(unittest.TestCase):
    """Each launch-time decision of the fixed token backward declaration refuses on its own (no Torch needed)."""
    MODE = 'fixed-role-fp32-v1'

    def parse_error(self, argv):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            v2_fused.parse_args(argv)
        return err.getvalue()

    def test_fixed_startup_needs_the_token_backward_packet_and_a_scratch_start(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ['--declaration', 'declaration.json', '--reference-run', 'reference', '--out', directory]
            packet = ['--learner-token-backward', self.MODE, 'a' * 64]
            args = v2_fused.parse_args([*argv, *packet, '--fixed-token-startup'])
            self.assertTrue(args.fixed_token_startup)
            self.assertEqual(args.learner_token_backward, [self.MODE, 'a' * 64])
            for extra in (['--fixed-token-startup'], [*packet, '--fixed-token-startup', '--branch-from', 'source'],
                          [*packet, '--fixed-token-startup', '--cooldown-child', 'parent',
                           '--cooldown-parent-sha256', 'b' * 64]):
                with self.subTest(extra=extra):
                    self.assertIn('--fixed-token-startup requires a fixed scratch initializer',
                                  self.parse_error([*argv, *extra]))
            self.assertIn('requires fixed-role-fp32-v1 and its parent checkpoint SHA-256',
                          self.parse_error([*argv, '--learner-token-backward', 'unknown', 'a' * 64, '--fixed-token-startup']))
            self.assertIn('requires a native --declaration --require-resume', self.parse_error([*argv, *packet]))

    def test_launch_helpers_refuse_each_mismatch(self):
        args = SimpleNamespace(learner_token_backward=[self.MODE, 'a' * 64], fixed_token_startup=True)
        off = SimpleNamespace(learner_token_backward=None, fixed_token_startup=False)
        four = SimpleNamespace(world_size=4)
        for distribution in (None, SimpleNamespace(world_size=2)):
            with self.assertRaisesRegex(ValueError, 'requires four distributed learner ranks'):
                v2_fused.check_token_backward_ranks(args, distribution)
            v2_fused.check_token_backward_ranks(off, distribution)
        v2_fused.check_token_backward_ranks(args, four)
        plan = SimpleNamespace(compact=True, model=SimpleNamespace(width=512),
                               train=SimpleNamespace(precision='float32', batch_size=2048))
        v2_fused.check_token_backward_plan(plan, four, 'highest')
        for bad, precision in ((SimpleNamespace(plan.__dict__, compact=False), 'highest'), (plan, 'high'),
                               (SimpleNamespace(plan.__dict__, train=SimpleNamespace(precision='bfloat16', batch_size=2048)), 'highest'),
                               (SimpleNamespace(plan.__dict__, model=SimpleNamespace(width=256)), 'highest'),
                               (SimpleNamespace(plan.__dict__, train=SimpleNamespace(precision='float32', batch_size=1024)), 'highest')):
            with self.subTest(bad=bad, precision=precision):
                with self.assertRaisesRegex(ValueError, 'compact FP32-highest campaign'):
                    v2_fused.check_token_backward_plan(bad, four, precision)
        v2_fused.check_fixed_startup_anchor(args, SimpleNamespace(checkpoint_sha256='a' * 64))
        v2_fused.check_fixed_startup_anchor(off, SimpleNamespace(checkpoint_sha256='c' * 64))
        with self.assertRaisesRegex(ValueError, 'original reference checkpoint SHA-256'):
            v2_fused.check_fixed_startup_anchor(args, SimpleNamespace(checkpoint_sha256='c' * 64))
        v2_fused.check_token_backward_resume_owner(args, True)
        v2_fused.check_token_backward_resume_owner(off, False)
        with self.assertRaisesRegex(ValueError, 'outside branch warm-start'):
            v2_fused.check_token_backward_resume_owner(args, False)
        v2_fused.check_cooldown_parent_token_backward(dict(learner_token_backward=None))
        with self.assertRaisesRegex(ValueError, 'checkpoint requires a native resume'):
            v2_fused.check_cooldown_parent_token_backward(dict(learner_token_backward=self.MODE))

    def test_main_calls_every_launch_helper_once(self):
        import ast
        import inspect
        tree = ast.parse(inspect.getsource(v2_fused.main))
        called = [node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        for name in ('check_token_backward_ranks', 'check_token_backward_plan', 'check_fixed_startup_anchor',
                     'check_token_backward_resume_owner', 'check_cooldown_parent_token_backward', 'load_scratch_weights'):
            with self.subTest(name=name):
                self.assertEqual(called.count(name), 1)

    def test_round_reports_must_agree_on_the_declared_token_backward(self):
        distribution = Distribution(0, 2, None)
        distribution.contract = dict(declared=dict(learner_token_backward=self.MODE))
        distribution.games_by_round = [2]
        def report(mode):
            return dict(iteration=0, snapshot=dict(checkpoint_sha256='a' * 64), games=1, rows=1, dispositions={},
                        opponents={}, iteration_seconds=1., steady_seconds=1., phase_seconds={}, audit=[],
                        games_matching_reference=None, training=dict(steps=1, rows=1, mode={} if mode is None else dict(learner_token_backward=mode)))
        with patch.object(distribution, 'gather', return_value=[report(self.MODE), report(None)]):
            with self.assertRaisesRegex(ValueError, 'rank snapshot/update accounting diverged'):
                distribution.reduce_report(report(self.MODE))
        with patch.object(distribution, 'gather', return_value=[report(self.MODE), report(self.MODE)]):
            self.assertEqual(distribution.reduce_report(report(self.MODE))['world_size'], 2)


@unittest.skipIf(torch is None, 'torch required')
class FusedResumeProvenanceTests(unittest.TestCase):
    def test_token_backward_packet_requires_named_mode_and_committed_native_resume(self):
        argv = ['--declaration', 'declaration.json', '--reference-run', 'reference']
        option = ['--learner-token-backward', 'fixed-role-fp32-v1', 'a' * 64]
        with tempfile.TemporaryDirectory() as directory:
            argv += ['--out', directory]
            self.assertIsNone(v2_fused.parse_args(argv).learner_token_backward)
            with self.assertRaises(SystemExit):
                v2_fused.parse_args([*argv, *option])
            argv += ['--require-resume']
            for bad in (['unknown', option[2]], [option[1], 'unbound']):
                with self.assertRaises(SystemExit):
                    v2_fused.parse_args([*argv, option[0], *bad])
            self.assertEqual(v2_fused.parse_args([*argv, *option]).learner_token_backward, option[1:])
            with self.assertRaisesRegex(ValueError, 'committed state.json'):
                v2_fused.main([*argv, *option])

    def test_fixed_startup_and_cold_resume_from_initializer_and_no_cooldown_fork(self):
        from test_self_moves_checkpoint import RuntimeDeclarationTests
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, _ = RuntimeDeclarationTests().make_run(root / 'ref')
            snap = v5_run.Snapshot(**store.matching('SNAPSHOT')[0])
            spawn_ranks(self, exercise_fixed_startup, (root, snap))

    def checkpoint(self, root):
        runtime = v2_trainer.create(*configurations(), enable_v5=True, device='cpu', self_moves=True)
        v2_trainer.save_checkpoint(root / 'on.pt', runtime)

    def test_serial_refuses_wrong_encoding_digest_plan_and_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.checkpoint(root)
            exercise_resume(root)

    def test_four_ranks_refuse_wrong_encoding_digest_plan_and_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.checkpoint(root)
            spawn_bounded(self, exercise_rank, (root,), nprocs=4, describe='four resume-refusal ranks')


if __name__ == '__main__':
    unittest.main()
