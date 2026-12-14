"""--numerical-policy: each rank applies the named learner numerical policy, reads its effective settings back, and
records them in the distributed contract that bind() compares across ranks and a resume must match."""
import ast
from dataclasses import asdict
import inspect
import os
from pathlib import Path
import tempfile
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

from gpu_engine import v2_fused
from gpu_engine.v2_distributed import Distribution

try:
    import torch
    import torch._inductor.config as inductor_config
except ImportError:
    torch = None

# Stated independently of the module: the three options of the December registration.
EXPECTED = {'inductor-default': (True, None), 'no-shape-padding': (False, None),
            'no-shape-padding-cublas-workspace': (False, ':4096:8')}
def refuses(test, action, pattern):
    """The action must raise a ValueError matching pattern; any other outcome fails the test by assertion."""
    try:
        action()
    except Exception as error:   # noqa: BLE001
        test.assertIsInstance(error, ValueError, f'expected a refusal, got {type(error).__name__}: {error}')
        test.assertRegex(str(error), pattern)
    else:
        test.fail(f'expected a refusal matching {pattern!r}')


KEYS = ('name', 'shape_padding', 'cublas_workspace', 'deterministic_algorithms', 'cuda_matmul_tf32', 'cudnn_tf32',
        'float32_matmul_precision')


class PolicyRegistryTests(unittest.TestCase):
    def test_registry_is_the_three_registered_options_as_an_immutable_value(self):
        registry = v2_fused.NUMERICAL_POLICIES
        self.assertIs(type(registry), MappingProxyType)
        self.assertEqual(dict(registry), EXPECTED)
        self.assertEqual(list(registry), list(EXPECTED))
        for name, value in registry.items():
            with self.subTest(name=name):
                self.assertIs(type(name), str)
                self.assertIs(type(value), tuple)
                self.assertEqual(len(value), 2)
                self.assertIs(type(value[0]), bool)
                self.assertIn(type(value[1]), (str, type(None)))
        with self.assertRaises(TypeError):
            registry['extra'] = (False, None)
        with self.assertRaises(TypeError):
            registry['no-shape-padding'] = (True, None)
        with self.assertRaises((TypeError, AttributeError)):
            object.__setattr__(registry, 'x', 1)
        with self.assertRaises(TypeError):
            registry['no-shape-padding'][0] = True
        self.assertEqual(v2_fused.NUMERICAL_POLICY_KEYS, KEYS)

    def test_the_flag_accepts_exactly_the_registered_names(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as directory:
            argv = ['--config', 'unused.json', '--reference-run', 'reference', '--out', directory]
            self.assertIsNone(v2_fused.parse_args(argv).numerical_policy)
            for name in EXPECTED:
                with self.subTest(name=name):
                    self.assertEqual(v2_fused.parse_args([*argv, '--numerical-policy', name]).numerical_policy, name)
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                v2_fused.parse_args([*argv, '--numerical-policy', 'deterministic'])
            self.assertIn('invalid choice', err.getvalue())


@unittest.skipIf(torch is None, 'torch required')
class PolicyApplicationTests(unittest.TestCase):
    def setUp(self):
        # Torch's config modules do not support mock.patch's delattr on exit, so save and restore by assignment.
        saved = (inductor_config.shape_padding, torch.backends.cuda.matmul.allow_tf32)
        def restore():
            inductor_config.shape_padding, torch.backends.cuda.matmul.allow_tf32 = saved
        self.addCleanup(restore)
        environment = patch.dict(os.environ); environment.start(); self.addCleanup(environment.stop)
        os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)

    def test_each_policy_is_applied_and_read_back(self):
        for name, (padding, workspace) in EXPECTED.items():
            with self.subTest(name=name):
                os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
                inductor_config.shape_padding = not padding
                v2_fused.apply_numerical_policy(name)
                self.assertIs(inductor_config.shape_padding, padding)
                self.assertEqual(os.environ.get('CUBLAS_WORKSPACE_CONFIG'), workspace)
                record = v2_fused.effective_numerical_policy(name)
                self.assertEqual(tuple(record), KEYS)
                self.assertEqual(record['name'], name)
                self.assertIs(record['shape_padding'], padding)
                self.assertEqual(record['cublas_workspace'], workspace)
                self.assertIs(record['deterministic_algorithms'], False)
                self.assertIs(record['cuda_matmul_tf32'], False)
                self.assertIs(type(record['cudnn_tf32']), bool)
                self.assertEqual(record['float32_matmul_precision'], 'highest')
                self.assertEqual(os.environ.get('CUBLAS_WORKSPACE_CONFIG'), workspace)

    def test_an_environment_that_contradicts_the_policy_refuses(self):
        for name, value in (('inductor-default', ':4096:8'), ('no-shape-padding', ':16:8'),
                            ('no-shape-padding-cublas-workspace', ':16:8')):
            with self.subTest(name=name, value=value):
                os.environ['CUBLAS_WORKSPACE_CONFIG'] = value
                with self.assertRaisesRegex(ValueError, 'contradicts the learner numerical policy'):
                    v2_fused.apply_numerical_policy(name)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        v2_fused.apply_numerical_policy('no-shape-padding-cublas-workspace')
        self.assertEqual(v2_fused.effective_numerical_policy('no-shape-padding-cublas-workspace')['cublas_workspace'],
                         ':4096:8')

    def test_unknown_or_non_string_names_refuse(self):
        from collections import UserString
        for name in ('deterministic', UserString('no-shape-padding'), None, 3):
            with self.subTest(name=name):
                refuses(self, lambda: v2_fused.apply_numerical_policy(name), 'unknown learner numerical policy')
                refuses(self, lambda: v2_fused.effective_numerical_policy(name), 'unknown learner numerical policy')

    def test_each_effective_setting_that_differs_from_the_policy_refuses(self):
        message = 'effective learner numerical settings differ from the declared policy'
        cases = {
            'padding changed after apply': lambda: setattr(inductor_config, 'shape_padding', True),
            'workspace set after apply': lambda: os.environ.__setitem__('CUBLAS_WORKSPACE_CONFIG', ':4096:8'),
        }
        for label, change in cases.items():
            with self.subTest(label=label):
                os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
                v2_fused.apply_numerical_policy('no-shape-padding')
                change()
                with self.assertRaisesRegex(ValueError, message):
                    v2_fused.effective_numerical_policy('no-shape-padding')
        os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
        v2_fused.apply_numerical_policy('no-shape-padding-cublas-workspace')
        os.environ.pop('CUBLAS_WORKSPACE_CONFIG')
        with self.subTest(label='workspace removed after apply'), self.assertRaisesRegex(ValueError, message):
            v2_fused.effective_numerical_policy('no-shape-padding-cublas-workspace')
        os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
        v2_fused.apply_numerical_policy('inductor-default')
        for label, patcher in (
                ('deterministic algorithms on', patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True)),
                ('matmul precision high', patch.object(torch, 'get_float32_matmul_precision', return_value='high')),
                ('cudnn tf32 not a bool', patch.object(torch.backends, 'cudnn', SimpleNamespace(allow_tf32=1)))):
            with self.subTest(label=label), patcher, self.assertRaisesRegex(ValueError, message):
                v2_fused.effective_numerical_policy('inductor-default')
        # A CPU-only Torch ignores assignments to the CUDA flag, so the module is replaced for the read.
        with self.subTest(label='cuda matmul tf32 on'), \
                patch.object(torch.backends, 'cuda', SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True))):
            refuses(self, lambda: v2_fused.effective_numerical_policy('inductor-default'), message)
        self.assertEqual(v2_fused.effective_numerical_policy('inductor-default')['name'], 'inductor-default')


class PolicyContractTests(unittest.TestCase):
    """The record enters context['declared'], so the existing distributed checks cover it."""
    def contract(self, policy):
        declared = dict(declaration_sha256='a' * 64)
        if policy is not None:
            declared['numerical_policy'] = dict(zip(KEYS, (policy, False, None, False, False, True, 'highest')))
        return dict(schema='v2-fused-distributed.v1', world_size=4, declared=declared)

    def test_a_resume_with_a_different_or_missing_policy_refuses(self):
        distribution = Distribution(0, 4, None)
        distribution.contract = self.contract('no-shape-padding')
        distribution.check_resume(dict(distribution=self.contract('no-shape-padding')))
        for saved in ('inductor-default', None):
            with self.subTest(saved=saved):
                with self.assertRaisesRegex(ValueError, 'resume requires identical source/runtime/rank/game/batch contract'):
                    distribution.check_resume(dict(distribution=self.contract(saved)))
        distribution.contract = self.contract(None)
        with self.assertRaisesRegex(ValueError, 'resume requires identical source/runtime/rank/game/batch contract'):
            distribution.check_resume(dict(distribution=self.contract('no-shape-padding')))

    def test_ranks_whose_effective_policies_differ_refuse_at_bind(self):
        plan = SimpleNamespace(train=SimpleNamespace(batch_size=8), iterations=((SimpleNamespace(games=(1, 2, 3, 4)),),))
        args = SimpleNamespace(row_order='file', order='ordered', mode='cudagraphs', lanes=2)
        def context(cudnn):
            record = dict(zip(KEYS, ('inductor-default', True, None, False, False, cudnn, 'highest')))
            return dict(plan=plan, declared=dict(numerical_policy=record))
        mine = Distribution(0, 2, None)
        other = Distribution(1, 2, None)
        captured = {}
        def gather_other(value):
            captured['mine'] = value
            return [value, other_contract]
        other_contract = None
        with patch.object(other, 'gather', side_effect=lambda value: [value, value]):
            other.bind(context(False), args)
        other_contract = other.contract
        with patch.object(mine, 'gather', side_effect=gather_other):
            with self.assertRaisesRegex(ValueError, 'ranks disagree about the declared training contract'):
                mine.bind(context(True), args)
        with patch.object(mine, 'gather', side_effect=gather_other):
            mine.bind(context(False), args)


class MainWiringTests(unittest.TestCase):
    def test_main_applies_before_preparation_and_records_before_bind_only_when_named(self):
        source = inspect.getsource(v2_fused.main)
        tree = ast.parse(source)
        calls = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', None)
                calls.setdefault(name, []).append(node.lineno)
        self.assertEqual(len(calls.get('apply_numerical_policy', [])), 1)
        self.assertEqual(len(calls.get('effective_numerical_policy', [])), 1)
        imports = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Import) and any(a.name == 'torch' for a in n.names)]
        prepare = min(calls['prepare'])
        bind = [line for line in calls['bind']]
        self.assertTrue(min(imports) < calls['apply_numerical_policy'][0] < prepare)
        self.assertTrue(prepare < calls['effective_numerical_policy'][0] < min(bind))
        guarded = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                    and ast.unparse(node.test) == 'args.numerical_policy is not None'):
                guarded.update(n.lineno for n in ast.walk(node) if isinstance(n, ast.Call))
        self.assertIn(calls['apply_numerical_policy'][0], guarded)
        self.assertIn(calls['effective_numerical_policy'][0], guarded)
        skips = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == 'cudagraph_skips']
        self.assertEqual(len(skips), 2)


@unittest.skipIf(torch is None, 'torch required')
class MainRecordTests(unittest.TestCase):
    """Through main(): flag off leaves the contract untouched; flag on records the read-back policy before resume."""
    def run_main(self, extra):
        from pokezero import checkpoint_self_moves, v2_trainer, v5_run
        from test_v2_trainer import configurations
        model, loss, train = configurations()
        declaration = {'fixture': 'numerical-policy', 'self_moves': False}
        plan = SimpleNamespace(model=model, loss=loss, train=train, self_moves=False, evaluation=None, iterations=(),
                               games=(), manifest=lambda: declaration)
        context = dict(plan=plan, declared={}, preparation_seconds=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'on.pt'
            v2_trainer.save_checkpoint(checkpoint, v2_trainer.create(model, loss, train, enable_v5=True, device='cpu',
                                                                     self_moves=True))
            snapshot = v5_run.Snapshot(-1, checkpoint.name, v2_fused.sha(checkpoint), 'initial.npz', 'a' * 64,
                                       v5_run._sha(model.metadata()))
            out = root / 'out'; out.mkdir()
            (out / checkpoint.name).hardlink_to(checkpoint)
            state = dict(snapshots=[dict(asdict(snapshot), checkpoint_sha256='b' * 64)], reports=[], row_order='file',
                         declaration_sha256=v5_run._sha(declaration), checkpoint_encoding_receipts={})
            v2_fused.write_json(out / 'state.json', state)
            events = [{'kind': 'SNAPSHOT', 'payload': asdict(snapshot)}]
            argv = ['--config', 'unused.json', '--reference-run', str(root), '--torch-memory-fraction', '0',
                    '--out', str(out), *extra]
            with (patch.object(v2_fused, 'prepare', return_value=context),
                  patch.object(checkpoint_self_moves, 'verified_run', return_value=(None, None, events)),
                  patch.dict(os.environ),
                  self.assertRaisesRegex(ValueError, 'original checkpoint SHA256 differs')):
                os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
                padding = inductor_config.shape_padding
                try:
                    v2_fused.main(argv)
                finally:
                    inductor_config.shape_padding = padding
        return context

    def test_flag_off_leaves_the_contract_unchanged(self):
        with patch.object(v2_fused, 'apply_numerical_policy') as apply, \
                patch.object(v2_fused, 'effective_numerical_policy') as effective:
            context = self.run_main([])
        apply.assert_not_called(); effective.assert_not_called()
        self.assertNotIn('numerical_policy', context['declared'])

    def test_flag_on_records_the_read_back_policy(self):
        context = self.run_main(['--numerical-policy', 'no-shape-padding'])
        self.assertIn('numerical_policy', context['declared'])
        record = context['declared']['numerical_policy']
        self.assertEqual(tuple(record), KEYS)
        self.assertEqual((record['name'], record['shape_padding'], record['cublas_workspace']),
                         ('no-shape-padding', False, None))


if __name__ == '__main__':
    unittest.main()
