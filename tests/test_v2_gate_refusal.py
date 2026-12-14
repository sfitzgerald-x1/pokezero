"""Gate refusal receipts, the coordinator's reserved exit and the resume check (pokezero.v2_gate_refusal,
gpu_engine.v2_distributed, scripts/v2_resume_check.py)."""
import ast
from datetime import timedelta
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import queue
import tempfile
import time
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from gpu_engine import v2_distributed, v2_fused
from gpu_engine.v2_distributed import Distribution
from pokezero import v2_gate_refusal as gr

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v2_resume_check', ROOT / 'scripts' / 'v2_resume_check.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

FIELDS = ('parameters', 'optimizer', 'rng', 'counters', 'cursor')
A, B = 'a' * 64, 'b' * 64
ATTEMPT = 'run-a-r2'


def record(**changes):
    return dict({name: A for name in FIELDS}, **changes)


def refuses(test, action, pattern):
    try:
        action()
    except Exception as error:   # noqa: BLE001 - any other outcome is a failed assertion, never a test error
        test.assertIsInstance(error, ValueError, f'expected a refusal, got {type(error).__name__}: {error}')
        test.assertRegex(str(error), pattern)
    else:
        test.fail(f'expected a refusal matching {pattern!r}')


def agreement_evidence(world=2):
    return [dict(rank=0, current=record(), recorded=None, error=None),
            dict(rank=1, current=record(parameters=B), recorded=None, error=None)][:world]


def restore_evidence():
    return [dict(rank=0, current=record(), recorded=record(), error=None),
            dict(rank=1, current=record(optimizer=B), recorded=record(), error=None)]


def write(out, attempt=ATTEMPT, gate='commit_agreement', evidence=None, rank=0, rounds=7, checkpoint=A):
    return gr.write_receipt(out, attempt=attempt, gate=gate, rank=rank, world_size=2, committed_rounds=rounds,
                            checkpoint_sha256=checkpoint, evidence=agreement_evidence() if evidence is None else evidence)


def written(test, **kwargs):
    """write() must succeed; a refusal here fails the test by assertion."""
    try:
        return write(**kwargs)
    except Exception as error:   # noqa: BLE001
        test.fail(f'the receipt was not written: {type(error).__name__}: {error}')


class ReceiptTests(unittest.TestCase):
    def test_write_and_read_derive_the_category_from_the_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'state.json').write_bytes(b'{"x":1}')
            path, receipt = written(self, out=out)
            self.assertEqual(path.name, f'{ATTEMPT}-c7-rank0.json')
            self.assertEqual((receipt['category'], receipt['state_sha256']),
                             ('agreement', hashlib.sha256(b'{"x":1}').hexdigest()))
            _, second = written(self, out=out, gate='restore', evidence=restore_evidence(), rank=1, rounds=8)
            self.assertEqual(second['category'], 'restore')
            failed = [dict(rank=0, current=None, recorded=None, error='ValueError: host failure'),
                      dict(rank=1, current=record(), recorded=None, error=None)]
            _, third = written(self, out=out, evidence=failed, rank=0, rounds=9)
            self.assertEqual(third['category'], 'digest_failed')
            missing = [dict(rank=0, current=None, recorded=None, error='rank state records need one entry per rank'),
                       dict(rank=1, current=None, recorded=None, error='rank state records need one entry per rank')]
            _, fourth = written(self, out=out, gate='restore', evidence=missing, rank=1, rounds=9)
            self.assertEqual(fourth['category'], 'record')
            valid, invalid, partial = gr.read_receipts(out)
            self.assertEqual(([name for name, _ in valid], invalid, partial),
                             (sorted([f'{ATTEMPT}-c7-rank0.json', f'{ATTEMPT}-c8-rank1.json', f'{ATTEMPT}-c9-rank0.json',
                                      f'{ATTEMPT}-c9-rank1.json']), [], []))

    def test_evidence_that_shows_no_refusal_is_refused(self):
        agree = [dict(rank=0, current=record(), recorded=None, error=None),
                 dict(rank=1, current=record(rng=B), recorded=None, error=None)]   # RNG differs by design
        refuses(self, lambda: gr.derive_category('commit_agreement', agree, 2), 'shows agreement')
        equal = [dict(rank=0, current=record(), recorded=record(), error=None),
                 dict(rank=1, current=record(), recorded=record(), error=None)]
        refuses(self, lambda: gr.derive_category('restore', equal, 2), 'shows equal records')
        with tempfile.TemporaryDirectory() as directory:
            refuses(self, lambda: write(Path(directory), evidence=agree), 'shows agreement')
            self.assertFalse((Path(directory) / 'refusals' / f'{ATTEMPT}-c7-rank0.json').exists())

    def test_a_stated_category_is_never_believed_over_its_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            _, receipt = write(Path(directory))
        for category in ('restore', 'record', 'digest_failed'):
            with self.subTest(category=category):
                refuses(self, lambda: gr.checked_receipt(dict(receipt, category=category)),
                        'differs from the one its evidence implies')
        refuses(self, lambda: gr.checked_receipt(dict(receipt, gate='restore')),
                'restore evidence needs both records|stated refusal category differs')

    def test_exact_primitive_types_at_every_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            _, receipt = write(Path(directory))
        evidence = receipt['evidence']
        bad = {
            'rank True': dict(receipt, rank=True),
            'rank 0.0': dict(receipt, rank=0.0),
            'world_size 2.0': dict(receipt, world_size=2.0),
            'committed_rounds True': dict(receipt, committed_rounds=True),
            'committed_rounds 7.0': dict(receipt, committed_rounds=7.0),
            'negative rounds': dict(receipt, committed_rounds=-1),
            'state digest upper case': dict(receipt, state_sha256='A' * 64),
            'checkpoint digest bytes': dict(receipt, checkpoint_sha256=A.encode()),
            'attempt with a slash': dict(receipt, attempt='a/b'),
            'attempt empty': dict(receipt, attempt=''),
            'extra field': dict(receipt, verdict='retryable'),
            'missing field': {key: value for key, value in receipt.items() if key != 'gate'},
            'schema': dict(receipt, schema='v2-gate-refusal.v0'),
            'nested rank True': dict(receipt, evidence=[dict(evidence[0], rank=False), dict(evidence[1], rank=True)]),
            'nested rank 1.0': dict(receipt, evidence=[evidence[0], dict(evidence[1], rank=1.0)]),
            'nested digest int': dict(receipt, evidence=[evidence[0], dict(evidence[1], current=record(cursor=1))]),
            'nested record extra key': dict(receipt, evidence=[evidence[0],
                                                               dict(evidence[1], current=dict(record(), x=A))]),
            'nested entry extra key': dict(receipt, evidence=[evidence[0], dict(evidence[1], verdict='ok')]),
            'nested error empty': dict(receipt, evidence=[evidence[0], dict(evidence[1], error='')]),
            'ranks out of order': dict(receipt, evidence=[evidence[1], evidence[0]]),
            'one entry short': dict(receipt, evidence=evidence[:1]),
            'rank outside the world': dict(receipt, rank=2),
        }
        for label, value in bad.items():
            with self.subTest(label=label):
                refuses(self, lambda: gr.checked_receipt(value), '.')
        self.assertEqual(gr.checked_receipt(receipt), receipt)
        for error in ('', 5, True, b'x'):
            with self.subTest(error=error):
                refuses(self, lambda: gr._entry(dict(rank=0, current=None, recorded=None, error=error), 1),
                        'evidence error must be a non-empty string')

    def test_exclusive_creation_and_interrupted_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path, _ = write(out)
            self.assertEqual(write(out)[0], path)          # the identical receipt again: accepted, unchanged
            other = [dict(rank=0, current=record(), recorded=None, error=None),
                     dict(rank=1, current=record(optimizer=B), recorded=None, error=None)]
            refuses(self, lambda: write(out, evidence=other), 'a different gate refusal receipt already exists')
            (out / 'refusals' / '.tmpabc.partial').write_bytes(b'{"half":')
            valid, invalid, partial = gr.read_receipts(out)
            self.assertEqual(([name for name, _ in valid], invalid, partial), ([path.name], [], ['.tmpabc.partial']))

    def test_unreadable_or_misnamed_receipts_are_reported_never_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path, receipt = write(out)
            folder = out / 'refusals'
            raw = json.dumps(receipt, sort_keys=True, separators=(',', ':'))
            (folder / f'{ATTEMPT}-c1-rank0.json').write_text(raw)                         # name differs from content
            duplicate = raw.replace('"attempt":', '"attempt":"x","attempt":', 1)            # repeated member
            head, _, tail = duplicate.rpartition('"rank":0')                             # the receipt's own rank
            (folder / f'{ATTEMPT}-c7-rank1.json').write_text(head + '"rank":1' + tail)
            self.assertTrue(gr.checked_receipt(json.loads(head + '"rank":1' + tail)))    # valid but for the repetition
            (folder / 'notes.txt').write_text('x')
            valid, invalid, _ = gr.read_receipts(out)
            self.assertEqual([name for name, _ in valid], [path.name])
            self.assertEqual(sorted(name for name, _ in invalid),
                             sorted([f'{ATTEMPT}-c1-rank0.json', f'{ATTEMPT}-c7-rank1.json', 'notes.txt']))


class CoordinatorTests(unittest.TestCase):
    def test_reserved_exit_is_seen_when_a_secondary_failure_exits_first(self):
        completed = queue.Queue()
        for rank, code in ((1, 1), (0, v2_distributed.GATE_REFUSAL_EXIT), (3, 1), (2, v2_distributed.GATE_REFUSAL_EXIT)):
            completed.put((rank, code))
        self.assertEqual(v2_distributed._wait_workers(completed, 4, time.monotonic() + 5),
                         {1: 1, 0: 79, 3: 1, 2: 79})

    def test_grace_ends_without_a_deadline_outcome(self):
        completed = queue.Queue()
        completed.put((2, 1))
        with patch.object(v2_distributed, 'GATE_REFUSAL_GRACE', 0.2):
            self.assertEqual(v2_distributed._wait_workers(completed, 4, time.monotonic() + 30), {2: 1})
        completed.put((2, 1))
        with patch.object(v2_distributed, 'GATE_REFUSAL_GRACE', 30):
            self.assertEqual(v2_distributed._wait_workers(completed, 4, time.monotonic() + 0.2), {2: 1, 'deadline': 124})

    def test_the_grace_never_extends_the_deadline(self):
        completed = queue.Queue()
        completed.put((2, 1))
        start = time.monotonic()
        with patch.object(v2_distributed, 'GATE_REFUSAL_GRACE', 30):
            codes = v2_distributed._wait_workers(completed, 4, start + 0.3)
        self.assertEqual(codes, {2: 1, 'deadline': 124})
        self.assertLess(time.monotonic() - start, 2.0)    # ended at the deadline, not at the 30 s grace

    def test_a_wedged_peer_is_not_waited_for_beyond_the_grace(self):
        completed = queue.Queue()
        completed.put((0, 1))                              # ranks 1 to 3 never exit (wedged)
        start = time.monotonic()
        with patch.object(v2_distributed, 'GATE_REFUSAL_GRACE', 0.3):
            codes = v2_distributed._wait_workers(completed, 4, start + 60)
        self.assertEqual(codes, {0: 1})
        self.assertLess(time.monotonic() - start, 2.0)

    def test_a_slow_peer_cannot_turn_a_refusal_into_a_non_refusal_or_the_reverse(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write(out)                                     # rank 0 published its receipt, then the grace ran out
            for codes in ({0: 1}, {0: 1, 1: 1}, {1: 1}, {}):    # whatever the slow peers did or did not report
                with self.subTest(codes=codes):
                    self.assertTrue(v2_distributed.gate_outcome(out, ATTEMPT, codes)['refused'])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)                          # an ordinary failure, with no receipt and no reserved exit
            for codes in ({0: 1}, {0: 1, 1: 1, 2: 1, 3: 1}, {0: 1, 'deadline': 124}, {'idle': 124}):
                with self.subTest(codes=codes):
                    self.assertFalse(v2_distributed.gate_outcome(out, ATTEMPT, codes)['refused'])

    def test_gate_outcome_is_derived_from_receipts_and_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            ordinary = {0: 1, 1: 1}
            self.assertFalse(v2_distributed.gate_outcome(out, ATTEMPT, ordinary)['refused'])
            write(out, attempt='run-a-r1')                                                 # stale: another attempt
            outcome = v2_distributed.gate_outcome(out, ATTEMPT, ordinary)
            self.assertEqual((outcome['refused'], outcome['receipts']), (False, []))
            outcome = v2_distributed.gate_outcome(out, ATTEMPT, {0: 79, 1: 1})              # reserved, no receipt
            self.assertEqual((outcome['refused'], outcome['complete'], outcome['exit_seen']), (True, False, True))
            path, _ = write(out)
            outcome = v2_distributed.gate_outcome(out, ATTEMPT, ordinary)                   # receipt, ordinary exits
            self.assertEqual((outcome['refused'], outcome['complete'], outcome['receipts']), (True, True, [path.name]))
            (out / 'refusals' / f'{ATTEMPT}-c9-rank1.json').write_text('{}')
            outcome = v2_distributed.gate_outcome(out, ATTEMPT, ordinary)
            self.assertEqual((outcome['refused'], outcome['complete'], outcome['unreadable']),
                             (True, False, [f'{ATTEMPT}-c9-rank1.json']))
            self.assertFalse(v2_distributed.gate_outcome(out, None, ordinary)['refused'])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'refusals').mkdir()
            (out / 'refusals' / f'{ATTEMPT}-c3-rank0.json').write_text('{"tampered":true}')
            outcome = v2_distributed.gate_outcome(out, ATTEMPT, {0: 1, 1: 1})
            self.assertEqual((outcome['refused'], outcome['receipts'], outcome['complete']), (True, [], False))

    def test_a_rank_maps_a_gate_refusal_to_the_reserved_exit(self):
        with patch.object(v2_fused, 'main', side_effect=gr.GateRefusal('ranks disagree on parameters')):
            try:
                code = v2_distributed._run_rank([], None)
            except Exception as error:   # noqa: BLE001
                self.fail(f'a gate refusal escaped the rank: {type(error).__name__}: {error}')
            self.assertEqual(code, v2_distributed.GATE_REFUSAL_EXIT)
        with patch.object(v2_fused, 'main', side_effect=ValueError('ordinary')):
            refuses(self, lambda: v2_distributed._run_rank([], None), 'ordinary')
        with patch.object(v2_fused, 'main', return_value=0):
            self.assertEqual(v2_distributed._run_rank([], None), 0)

    def test_the_gates_raise_a_gate_refusal(self):
        from pokezero import v2_rank_state as rs
        with patch.object(rs, 'rank_state', side_effect=ValueError('host failure')):
            try:
                v2_fused.committed_rank_state(object(), None)
            except Exception as error:   # noqa: BLE001
                self.assertIsInstance(error, gr.GateRefusal)
            else:
                self.fail('the commit gate did not refuse')
        try:
            v2_fused.check_restored_rank_state(object(), [], True, None)
        except Exception as error:   # noqa: BLE001
            self.assertIsInstance(error, gr.GateRefusal)
        else:
            self.fail('the restore gate did not refuse')

    def test_the_coordinator_returns_the_reserved_exit_whenever_the_gate_refused(self):
        source = inspect.getsource(v2_distributed.main)
        self.assertIn("gate = gate_outcome(out, os.environ.get('V2_RUN_NAME'), codes)", source)
        self.assertIn("if gate['refused']:\n        return GATE_REFUSAL_EXIT", source)
        self.assertLess(source.index("if gate['refused']:"), source.index('return 0 if len(codes) == args.ranks'))
        self.assertEqual(check.GATE_REFUSAL_EXIT, v2_distributed.GATE_REFUSAL_EXIT)
        self.assertEqual(v2_distributed.GATE_REFUSAL_EXIT, 79)
        self.assertNotIn(v2_distributed.GATE_REFUSAL_EXIT, (v2_distributed.CHECKPOINT_WRITE_EXIT,
                                                           v2_distributed.GPU_PREFLIGHT_EXIT, 124, 0, 1))


class ResumeCheckTests(unittest.TestCase):
    def run_check(self, out, attempt=ATTEMPT):
        result = check.decide(out, attempt)
        return result['decision'], result['reasons'], result

    def exit_record(self, out, codes, attempt=ATTEMPT):
        (out / 'rank-exit.json').write_text(json.dumps(dict(codes=codes, attempt=attempt, world_size=2,
                                                            gate_refusal=dict(refused=False))))

    def test_decisions(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'state.json').write_bytes(b'{"head":1}')
            self.assertEqual(self.run_check(out)[:2], ('RESUBMIT_ALLOWED', []))
            self.exit_record(out, {'0': 1, '1': 1})
            self.assertEqual(self.run_check(out)[:2], ('RESUBMIT_ALLOWED', []))       # an ordinary failure
            self.exit_record(out, {'0': 79, '1': 1}, attempt='run-a-r1')             # another attempt's record
            self.assertEqual(self.run_check(out)[:2], ('RESUBMIT_ALLOWED', []))
            self.exit_record(out, {'0': 79, '1': 1})
            self.assertEqual(self.run_check(out)[:2], ('HARD_STOP', ['INCOMPLETE_EVIDENCE']))
            (out / 'refusals').mkdir()
            (out / 'refusals' / '.x.partial').write_bytes(b'{')                       # interrupted publication
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, result['partial']), ('HARD_STOP', ['INCOMPLETE_EVIDENCE'], ['.x.partial']))
            write(out)
            self.assertEqual(self.run_check(out)[:2], ('HARD_STOP', ['GATE_REFUSED']))
            self.exit_record(out, {'0': 0, '1': 0})                                     # the coordinator claims success
            self.assertEqual(self.run_check(out)[:2], ('HARD_STOP', ['CONTRADICTION', 'GATE_REFUSED']))

    def test_stale_and_current_state_receipts_from_other_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'state.json').write_bytes(b'{"head":1}')
            write(out, attempt='run-a-r1')                                               # bound to the head {"head":1}
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, result['receipts_at_current_state']),
                             ('HARD_STOP', ['GATE_REFUSED'], ['run-a-r1-c7-rank0.json']))
            (out / 'state.json').write_bytes(b'{"head":2}')                              # the run advanced since
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, result['stale_receipts']),
                             ('RESUBMIT_ALLOWED', [], ['run-a-r1-c7-rank0.json']))

    def test_a_tampered_receipt_is_a_hard_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path, receipt = write(out, attempt='run-a-r1')
            (out / 'state.json').write_bytes(b'{"head":2}')
            path.write_text(json.dumps(dict(receipt, category='digest_failed'), sort_keys=True))
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, [item['name'] for item in result['unreadable']]),
                             ('HARD_STOP', ['INCOMPLETE_EVIDENCE'], [path.name]))

    def test_malformed_inputs_are_hard_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.exit_record(out, {'0': True, '1': 1})
            self.assertEqual(check.main([str(out), ATTEMPT]), check.HARD_STOP_EXIT)
            self.assertEqual(check.main([str(out), 'bad/name']), check.HARD_STOP_EXIT)
            self.exit_record(out, {'0': 1, '1': 1})
            self.assertEqual(check.main([str(out), ATTEMPT]), 0)
            self.exit_record(out, {'0': 79.0, '1': 1})
            self.assertEqual(check.main([str(out), ATTEMPT]), check.HARD_STOP_EXIT)


def _gate_rank(rank, root):
    import torch.distributed as dist
    from pokezero import v2_trainer as v2
    from pokezero import v2_distributed as vd
    from test_v2_trainer import _fixed_token_store, configurations

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=90))
    try:
        checks = unittest.TestCase()
        distribution = Distribution(rank, 4, dist.group.WORLD)
        options = dict(enable_v5=True, process_group=dist.group.WORLD)
        config = v2.V2Config(distributed_rows=True, optimizer='single', check_interval=8)
        runtime = v2.create(*configurations(batch_size=4, dropout=.1), config, self_moves=True, **options)
        vd.DistributedTrainer(runtime).train(_fixed_token_store(rank, 4, runtime), max_updates=1)
        out = root / 'out'
        records = v2_fused.committed_rank_state(runtime, distribution, receipt=dict(
            out=out, attempt='gate-r1', committed_rounds=0, checkpoint_sha256=A))
        path = root / 'commit.pt'
        v2.save_checkpoint(path, runtime)
        # Gate 1, agreement at a commit: rank 3's parameters drifted. Every rank refuses and writes its receipt.
        diverged = v2.load_checkpoint(path, v2_config=config, **options)
        if rank == 3:
            next(diverged.model.parameters()).data.view(-1)[0].add_(1.)
        refuses(checks, lambda: v2_fused.committed_rank_state(diverged, distribution, receipt=dict(
            out=out, attempt='gate-r1', committed_rounds=5, checkpoint_sha256=A)),
                'ranks disagree on parameters after the committing synchronisation')
        # Gate 2, restore: rank 2's restored optimizer state differs from its committed record.
        restored = v2.load_checkpoint(path, v2_config=config, **options)
        if rank == 2:
            next(iter(restored.optimizer.state.values()))['exp_avg'].view(-1)[0].add_(1.)
        refuses(checks, lambda: v2_fused.check_restored_rank_state(restored, [dict(rank_state=records)], True,
                                                                  distribution, receipt=dict(
            out=out, attempt='gate-r2', committed_rounds=6, checkpoint_sha256=B)),
                'resume inputs failed on rank 2: restored rank state differs from the committed record: optimizer')
        dist.barrier()
        if rank == 0:
            valid, invalid, partial = gr.read_receipts(out)
            checks.assertEqual((invalid, partial), ([], []))
            by_name = dict(valid)
            checks.assertEqual(sorted(by_name), sorted([f'gate-r1-c5-rank{k}.json' for k in range(4)]
                                                       + [f'gate-r2-c6-rank{k}.json' for k in range(4)]))
            checks.assertEqual({receipt['category'] for name, receipt in valid if name.startswith('gate-r1')},
                               {'agreement'})
            checks.assertEqual({receipt['category'] for name, receipt in valid if name.startswith('gate-r2')},
                               {'restore'})
            for attempt in ('gate-r1', 'gate-r2'):
                result = check.decide(out, attempt)
                checks.assertEqual((result['decision'], result['reasons']), ('HARD_STOP', ['GATE_REFUSED']))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@unittest.skipIf(torch is None, 'torch required')
class BothGatesOnFourRanksTests(unittest.TestCase):
    def test_both_corruption_gates_write_receipts_that_stop_a_resubmission(self):
        with tempfile.TemporaryDirectory() as directory:
            try:
                torch.multiprocessing.spawn(_gate_rank, args=(Path(directory),), nprocs=4, join=True)
            except torch.multiprocessing.ProcessRaisedException as error:
                if 'AssertionError' in str(error):
                    self.fail(f'a rank failed an assertion:\n{error}')
                raise


class MainWiringTests(unittest.TestCase):
    def test_main_binds_receipts_at_both_gates_and_requires_the_run_name(self):
        source = inspect.getsource(v2_fused.main)
        self.assertIn("refusal_attempt = checked_attempt(os.environ.get('V2_RUN_NAME'))", source)
        self.assertIn('check_restored_rank_state(runtime, reports, own_checkpoint, distribution, receipt=dict(', source)
        self.assertIn('committed_rounds=len(reports)', source)
        self.assertIn("report['rank_state'] = committed_rank_state(runtime, distribution, receipt=dict(", source)
        self.assertIn('committed_rounds=iteration, checkpoint_sha256=checkpoint_sha', source)
        tree = ast.parse(source)
        guarded = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                   and ast.unparse(node.test) == 'args.rank_state_digests']
        self.assertTrue(any('checked_attempt' in ast.unparse(node) for node in guarded))
        for name in (None, '', 'a/b', '.hidden', 'x' * 129):
            with self.subTest(name=name):
                refuses(self, lambda: gr.checked_attempt(name), 'launcher run name')
        self.assertEqual(gr.checked_attempt('run-a-r2'), 'run-a-r2')


if __name__ == '__main__':
    unittest.main()
