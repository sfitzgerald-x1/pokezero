"""Per-rank state digests (``--rank-state-digests``): what the digest covers, cross-rank agreement at a commit, and the
restore check before the first resumed update."""
import ast
from datetime import timedelta
import hashlib
import inspect
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from gpu_engine import v2_fused
from gpu_engine.v2_distributed import Distribution
from pokezero import v2_rank_state as rs
from _bounded_spawn import spawn_bounded

FIELDS = ('parameters', 'optimizer', 'rng', 'counters', 'cursor')   # stated independently of the module
HEX = 'a' * 64


def record(**changes):
    return dict({name: HEX for name in FIELDS}, **changes)


def refuses(test, action, pattern):
    """The action must raise a ValueError matching pattern; any other outcome fails the test by assertion."""
    try:
        action()
    except Exception as error:   # noqa: BLE001 - a different exception type is a test failure, not an error
        test.assertIsInstance(error, ValueError, f'expected a refusal, got {type(error).__name__}: {error}')
        test.assertRegex(str(error), pattern)
    else:
        test.fail(f'expected a refusal matching {pattern!r}')


class RecordValidatorTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(rs.FIELDS, FIELDS)
        self.assertEqual(rs.AGREEING, ('parameters', 'optimizer'))
        self.assertEqual(rs.SCHEMA, 'v2-rank-state.v1')

    def test_a_record_needs_exactly_the_five_lowercase_hex_digests(self):
        from collections import OrderedDict, UserDict, UserString
        self.assertEqual(rs.checked_record(record()), record())
        bad = {
            'missing field': {name: HEX for name in FIELDS[:-1]},
            'extra field': record(extra=HEX),
            'not a dict': [HEX] * 5,
            'dict subclass': OrderedDict(record()),
            'mapping lookalike': UserDict(record()),
            'upper case': record(parameters='A' * 64),
            'short': record(rng='a' * 63),
            'long': record(rng='a' * 65),
            'not hex': record(cursor='g' * 64),
            'str subclass': record(counters=UserString(HEX)),
            'bytes': record(optimizer=HEX.encode()),
            'none': record(parameters=None),
            'trailing newline': record(parameters=HEX + '\n'),
        }
        for label, value in bad.items():
            with self.subTest(label=label):
                refuses(self, lambda: rs.checked_record(value), 'rank state')

    def test_records_need_one_entry_per_rank(self):
        self.assertEqual(rs.checked_records([record(), record()], 2), [record(), record()])
        for records, world in (([record()], 2), ([record()] * 3, 2), ((record(), record()), 2), (None, 1),
                               ([], 0), ([record()], True), ([record()], 1.0)):
            with self.subTest(records=records, world=world):
                refuses(self, lambda: rs.checked_records(records, world), 'one entry per rank')
        refuses(self, lambda: rs.checked_records([record(), {}], 2), 'five digests')

    def test_agreement_refuses_ranks_with_different_parameters_or_optimizer_state(self):
        same = [record(), record(rng='b' * 64, counters='c' * 64, cursor='d' * 64)]
        self.assertEqual(rs.check_agreement(same, 2), same)   # RNG streams differ per rank by design
        for name in ('parameters', 'optimizer'):
            with self.subTest(name=name):
                refuses(self, lambda: rs.check_agreement([record(), record(**{name: 'b' * 64})], 2), f'ranks disagree on {name} after the committing synchronisation')
        refuses(self, lambda: rs.check_agreement([record()], 2), 'one entry per rank')

    def test_restored_state_must_equal_the_record_in_every_field(self):
        self.assertEqual(rs.check_restored(record(), record()), record())
        for name in FIELDS:
            with self.subTest(name=name):
                refuses(self, lambda: rs.check_restored(record(**{name: 'b' * 64}), record()), f'restored rank state differs from the committed record: {name}$')
        refuses(self, lambda: rs.check_restored(record(), {}), 'five digests')
        refuses(self, lambda: rs.check_restored({}, record()), 'five digests')


@unittest.skipIf(torch is None, 'torch required')
class DigestCoverageTests(unittest.TestCase):
    """What the digest covers (dtype, shape, bytes, names, value types). That it does not cover the device needs a GPU:
    tests/test_v2_rank_state_cuda.py."""
    def test_tensor_digest_matches_original_bytes_encoding(self):
        for tensor in (torch.tensor(7), torch.empty(0), torch.tensor([0., -0.]),
                       torch.arange(12).reshape(3, 4).t(), torch.ones(4, dtype=torch.bfloat16)):
            raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            header = f'v2-rank-state.v1\nT{tensor.dtype}|{tuple(tensor.shape)!r}|'.encode()
            self.assertEqual(rs.digest(tensor), hashlib.sha256(header + raw + b';').hexdigest())

    def test_dtype_shape_bytes_and_names_each_change_the_digest(self):
        base = dict(w=torch.arange(6, dtype=torch.float32).reshape(2, 3))
        reference = rs.digest(base)
        self.assertEqual(rs.digest(dict(w=torch.arange(6, dtype=torch.float32).reshape(2, 3))), reference)
        variants = {
            'dtype': dict(w=torch.arange(6, dtype=torch.float64).reshape(2, 3)),
            'dtype only (same bytes and shape)': dict(w=torch.arange(6, dtype=torch.float32).reshape(2, 3).view(torch.int32)),
            'shape': dict(w=torch.arange(6, dtype=torch.float32).reshape(3, 2)),
            'one value': dict(w=torch.tensor([[0., 1., 2.], [3., 4., 5.000001]])),
            'negative zero': dict(w=torch.tensor([[-0., 1., 2.], [3., 4., 5.]])),
            'name': dict(v=torch.arange(6, dtype=torch.float32).reshape(2, 3)),
            'extra entry': dict(base, b=torch.zeros(1)),
        }
        for label, value in variants.items():
            with self.subTest(label=label):
                self.assertNotEqual(rs.digest(value), reference)
        self.assertEqual(rs.digest(dict(w=torch.arange(6, dtype=torch.float32).reshape(2, 3).t().contiguous().t())),
                         reference)   # strides are not covered: only dtype, shape and element bytes

    def test_python_values_are_type_tagged(self):
        pairs = ((1, 1.0), (1, True), (0, None), ('1', 1), ([1, 2], [2, 1]), (dict(a=1), dict(a=1.0)), (0.1, 0.1000001))
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                self.assertNotEqual(rs.digest(left), rs.digest(right))
        self.assertEqual(rs.digest((1, 2)), rs.digest([1, 2]))
        self.assertEqual(rs.digest(dict(b=1, a=2)), rs.digest(dict(a=2, b=1)))
        self.assertNotEqual(rs.digest({1: 0, '1': 1}), rs.digest({1: 1, '1': 0}))   # keys are type-tagged
        for bad in (float('nan'), object(), {1, 2}, {object(): 1}):
            with self.subTest(bad=bad):
                refuses(self, lambda: rs.digest(bad), 'rank state digests')

    def test_a_big_endian_host_refuses(self):
        with patch.object(rs.sys, 'byteorder', 'big'):
            refuses(self, lambda: rs.digest(torch.zeros(1)), 'little-endian')


def _first_state(runtime):
    return next(iter(runtime.optimizer.state.values()))


def _swap_equal_shaped_states(runtime):
    """Exchange the optimizer state of two parameters of equal shape and dtype: same tensors, wrong owners."""
    by_shape = {}
    for parameter in runtime.model.parameters():
        if parameter in runtime.optimizer.state:
            key = (tuple(parameter.shape), parameter.dtype)
            if key in by_shape:
                left, right = by_shape[key], parameter
                if not all(torch.equal(runtime.optimizer.state[left][k], runtime.optimizer.state[right][k])
                           for k in runtime.optimizer.state[left] if k != 'step'):
                    state = runtime.optimizer.state
                    state[left], state[right] = state[right], state[left]
                    return
            by_shape.setdefault(key, parameter)
    raise AssertionError('no two equal-shaped parameters with different optimizer state')


@unittest.skipIf(torch is None, 'torch required')
class RuntimeRoundTripTests(unittest.TestCase):
    """A real runtime: digests equal across save and load; each field moves when its part of the state moves."""
    def runtime(self):
        from pokezero import v2_trainer as v2
        from pokezero import v5_training as v5
        from test_v2_trainer import configurations, store_of, varied_batch
        model, loss, train = configurations(epochs=3, batch_size=2, schedule='mit-thesis')
        config = v2.V2Config(order='shuffled', check_interval=3, optimizer='fused')
        runtime = v2.create(model, loss, train, config, enable_v5=True, self_moves=True)
        store = store_of(varied_batch(rows=7, seed=11), model, loss, store_id='fixture')
        v2.Trainer(runtime).train(store, window=v5.DeclaredGameWindow(0, 5, 10), max_updates=4)
        return v2, runtime, train

    def test_restored_runtime_digests_equal_the_saved_runtime(self):
        v2, runtime, train = self.runtime()
        before = rs.rank_state(runtime)
        self.assertEqual(rs.checked_record(before), before)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'v2.pt'
            v2.save_checkpoint(path, runtime)
            torch.rand(7); np.random.random(3)                    # the live generators move; the record does not
            restored = v2.load_checkpoint(path, enable_v5=True, expected_train_config=train)
            self.assertEqual(rs.check_restored(rs.rank_state(restored), before), before)
            changes = {
                'parameters': lambda rt: next(rt.model.parameters()).data.view(-1)[0].add_(1e-3),
                'optimizer': lambda rt: next(iter(rt.optimizer.state.values()))['exp_avg'].view(-1)[0].add_(1e-3),
                'rng': lambda rt: setattr(rt, 'rng', dict(rt.rng, torch_cpu=torch.get_rng_state())),
                'counters': lambda rt: setattr(rt, 'steps', rt.steps + 1),
                'cursor': lambda rt: setattr(rt, 'cursor', dict(rt.cursor, step=rt.cursor['step'] + 1)),
            }
            optimizer_changes = {
                'step dtype, equal value': lambda rt: _first_state(rt).update(step=_first_state(rt)['step'].to(torch.float64)),
                'live group flag': lambda rt: rt.optimizer.param_groups[0].update(
                    foreach=not rt.optimizer.param_groups[0]['foreach']),
                'state bound to another parameter': _swap_equal_shaped_states,
            }
            for label, change in optimizer_changes.items():
                with self.subTest(label=label):
                    other = v2.load_checkpoint(path, enable_v5=True, expected_train_config=train)
                    change(other)
                    current = rs.rank_state(other)
                    self.assertEqual([field for field in FIELDS if current[field] != before[field]], ['optimizer'])
            for name, change in changes.items():
                with self.subTest(name=name):
                    other = v2.load_checkpoint(path, enable_v5=True, expected_train_config=train)
                    change(other)
                    current = rs.rank_state(other)
                    self.assertEqual([field for field in FIELDS if current[field] != before[field]], [name])
                    refuses(self, lambda: rs.check_restored(current, before), f'committed record: {name}$')

    def test_optimizer_parameters_must_be_named_model_parameters(self):
        _, runtime, _ = self.runtime()
        stray = torch.nn.Parameter(torch.zeros(3))
        runtime.optimizer.param_groups[0]['params'].append(stray)
        refuses(self, lambda: rs.rank_state(runtime), 'named model parameter')

    def test_cost_at_arm_2_shape(self):
        """Measured, not gated: seconds for one rank's digests at 512x6x8/2048 on this host (CPU tensors)."""
        from dataclasses import replace
        from pokezero import v2_trainer as v2
        from test_v2_trainer import configurations
        model, loss, train = configurations(batch_size=512)
        model = replace(model, width=512, layers=6, attention_heads=8, expert_width=2048, value_hidden=(512, 512))
        runtime = v2.create(model, loss, train, v2.V2Config(optimizer='fused'), enable_v5=True, self_moves=True)
        for parameter in runtime.model.parameters():
            runtime.optimizer.state[parameter] = dict(step=torch.tensor(1.), exp_avg=torch.zeros_like(parameter),
                                                      exp_avg_sq=torch.zeros_like(parameter))
        start = time.perf_counter()
        rs.rank_state(runtime)
        seconds = time.perf_counter() - start
        count = sum(p.numel() for p in runtime.model.parameters())
        print(f'RANK_STATE_COST parameters={count} seconds={seconds:.3f}', flush=True)
        self.assertGreater(count, 0)


def _commit_and_restore_rank(rank, root):
    import torch.distributed as dist
    from pokezero import v2_trainer as v2
    from pokezero import v2_distributed as vd
    from test_v2_trainer import _fixed_token_store, configurations

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=90))
    try:
        checks = unittest.TestCase()

        def accepted(action):
            try:
                return action()
            except ValueError as error:
                checks.fail(f'rank {rank}: unexpected refusal: {error}')
        distribution = Distribution(rank, 4, dist.group.WORLD)
        options = dict(enable_v5=True, process_group=dist.group.WORLD)
        config = v2.V2Config(distributed_rows=True, optimizer='single', check_interval=8)
        runtime = v2.create(*configurations(batch_size=4, dropout=.1), config, self_moves=True, **options)
        vd.DistributedTrainer(runtime).train(_fixed_token_store(rank, 4, runtime), max_updates=1)
        records = accepted(lambda: v2_fused.committed_rank_state(runtime, distribution))
        checks.assertEqual(len(records), 4)
        checks.assertEqual(len({r['parameters'] for r in records}), 1)
        path = root / 'commit.pt'
        v2.save_checkpoint(path, runtime)
        reports = [dict(rank_state=records)]
        restored = v2.load_checkpoint(path, v2_config=config, **options)
        checks.assertEqual(accepted(lambda: v2_fused.check_restored_rank_state(restored, reports, True, distribution)),
                           records[rank])
        # A rank whose restored optimizer state differs: every rank refuses, naming it.
        if rank == 2:
            next(iter(restored.optimizer.state.values()))['exp_avg'].view(-1)[0].add_(1.)
        with checks.assertRaisesRegex(ValueError, 'resume inputs failed on rank 2: restored rank state differs from the '
                                                  'committed record: optimizer'):
            v2_fused.check_restored_rank_state(restored, reports, True, distribution)
        # A rank whose parameters differ at a commit: every rank refuses.
        diverged = v2.load_checkpoint(path, v2_config=config, **options)
        if rank == 3:
            next(diverged.model.parameters()).data.view(-1)[0].add_(1.)
        with checks.assertRaisesRegex(ValueError, 'ranks disagree on parameters after the committing synchronisation'):
            v2_fused.committed_rank_state(diverged, distribution)
        # A rank whose own digesting fails: every rank refuses, naming it, before any record is compared.
        original = rs.rank_state
        def failing(rt):
            if rank == 1:
                raise ValueError('digest host failure')
            return original(rt)
        with patch.object(rs, 'rank_state', side_effect=failing):
            with checks.assertRaisesRegex(ValueError, 'rank state digest failed on rank 1: ValueError: digest host failure'):
                v2_fused.committed_rank_state(runtime, distribution)
        # THE STATED LIMITATION (deliberate): the check compares what each rank presents to the trainer after all
        # restoration collectives. A rank-local parameter discrepancy that the loader's rank-zero parameter broadcast
        # overwrites is not detected: rank 2's parameters are perturbed between its local restore and the broadcast,
        # the broadcast heals them, and the restore check passes on every rank.
        from pokezero import v2_trainer as trainer_module
        broadcast = trainer_module._broadcast_parameters
        def perturbed_broadcast(rt):
            if rank == 2:
                next(rt.model.parameters()).data.view(-1)[0].add_(1.)
            return broadcast(rt)
        with patch.object(trainer_module, '_broadcast_parameters', side_effect=perturbed_broadcast):
            healed = v2.load_checkpoint(path, v2_config=config, **options)
        checks.assertEqual(accepted(lambda: v2_fused.check_restored_rank_state(healed, reports, True, distribution)),
                           records[rank])
        # A record without rank state, or a branch's first load, refuses on every rank.
        for bad_reports, own in (([dict()], True), ([], True), (reports, False),
                                 ([dict(rank_state=records[:3])], True)):
            with checks.assertRaisesRegex(ValueError, 'resume inputs failed on rank 0'):
                v2_fused.check_restored_rank_state(restored, bad_reports, own, distribution)
    finally:
        dist.destroy_process_group()


@unittest.skipIf(torch is None, 'torch required')
class FourRankTests(unittest.TestCase):
    def test_four_gloo_ranks_commit_agree_and_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            try:
                spawn_bounded(self, _commit_and_restore_rank, (Path(directory),), nprocs=4,
                              describe='four rank-state ranks')
            except torch.multiprocessing.ProcessRaisedException as error:
                if 'AssertionError' in str(error):
                    self.fail(f'a rank failed an assertion:\n{error}')
                raise


class SingleProcessHelperTests(unittest.TestCase):
    def test_serial_commit_and_restore_helpers(self):
        state = record()
        with patch.object(rs, 'rank_state', return_value=state):
            self.assertEqual(v2_fused.committed_rank_state(SimpleNamespace(), None), [state])
            self.assertEqual(v2_fused.check_restored_rank_state(SimpleNamespace(), [dict(rank_state=[state])], True, None),
                             state)
            for reports, own, message in (([dict(rank_state=[state])], False, 'native resume of a committed round'),
                                          ([], True, 'native resume of a committed round'),
                                          ([dict()], True, 'one entry per rank'),
                                          ([dict(rank_state=[record(cursor='b' * 64)])], True, 'committed record: cursor')):
                with self.subTest(message=message, own=own):
                    refuses(self, lambda: v2_fused.check_restored_rank_state(SimpleNamespace(), reports, own, None), message)


class MainWiringTests(unittest.TestCase):
    def test_flag_declares_records_and_checks_only_when_given(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as directory:
            argv = ['--config', 'unused.json', '--reference-run', 'reference', '--out', directory]
            self.assertFalse(v2_fused.parse_args(argv).rank_state_digests)
            self.assertTrue(v2_fused.parse_args([*argv, '--rank-state-digests']).rank_state_digests)
        tree = ast.parse(inspect.getsource(v2_fused.main))
        guarded = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and ast.unparse(node.test) == 'args.rank_state_digests':
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call):
                        name = inner.func.id if isinstance(inner.func, ast.Name) else getattr(inner.func, 'attr', None)
                        guarded.setdefault(name, 0)
                        guarded[name] += 1
        calls = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        for name in ('committed_rank_state', 'check_restored_rank_state'):
            with self.subTest(name=name):
                self.assertEqual(calls.count(name), 1)
                self.assertEqual(guarded.get(name), 1)
        source = inspect.getsource(v2_fused.main)

        def at(text):
            self.assertIn(text, source)          # a missing call site fails by assertion, not by index()'s error
            return source.index(text)
        at("context['declared'] = dict(context['declared'], rank_state_digests=v2_rank_state.SCHEMA)")
        # The restore check runs right after the native load, before the trainer is built (so before any update).
        restore = at('check_restored_rank_state(runtime, reports, own_checkpoint, distribution')
        self.assertLess(at('_load_committed_checkpoint(checkpoint'), restore)
        self.assertLess(restore, at("log('RESUMED'"))
        self.assertLess(restore, at('trainer = v2t.Trainer(runtime)'))
        # The commit record is added after the round report is reduced and before the round is appended.
        record = at("report['rank_state'] = committed_rank_state(runtime, distribution")
        self.assertLess(at('report = distribution.reduce_report(report)'), record)
        self.assertLess(record, at('reports.append('))

    def test_a_resume_that_drops_or_adds_the_flag_refuses(self):
        def contract(on):
            declared = dict(declaration_sha256='a' * 64, **({'rank_state_digests': rs.SCHEMA} if on else {}))
            return dict(schema='v2-fused-distributed.v1', world_size=4, declared=declared)
        distribution = Distribution(0, 4, None)
        for current, saved in ((True, False), (False, True)):
            with self.subTest(current=current, saved=saved):
                distribution.contract = contract(current)
                with self.assertRaisesRegex(ValueError, 'resume requires identical'):
                    distribution.check_resume(dict(distribution=contract(saved)))
        distribution.contract = contract(True)
        distribution.check_resume(dict(distribution=contract(True)))


if __name__ == '__main__':
    unittest.main()
