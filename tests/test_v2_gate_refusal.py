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
from _bounded_spawn import spawn_bounded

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


def clear(out, stamp='20261214T093000Z'):
    """What a person does to clear recorded refusal evidence: move it beside a note. No code under test does this."""
    cleared = out / 'refusals-cleared' / stamp
    cleared.mkdir(parents=True)
    if (out / 'refusals').is_dir() and not (out / 'refusals').is_symlink():
        for entry in (out / 'refusals').iterdir():
            entry.rename(cleared / entry.name)
    if (out / 'rank-exit.json').exists():
        (out / 'rank-exit.json').rename(cleared / 'rank-exit.json')
    (cleared / 'NOTE.md').write_text('Investigated: fixture.\n')


def exit_record(out, codes, attempt=ATTEMPT, **extra):
    """A coordinator exit record as a run with rank-state digests writes it. Its coordinator exit defaults to what the
    coordinator would return for these rank codes alone."""
    ranks = [code for key, code in codes.items() if key.isdigit()]
    returned = 79 if 79 in ranks else 0 if ranks and all(code == 0 for code in ranks) else 1
    (out / 'rank-exit.json').write_text(json.dumps(dict(dict(codes=codes, attempt=attempt, world_size=2,
                                                             wall_seconds=1.5, gate_refusal=dict(refused=False),
                                                             coordinator_exit=returned), **extra)))


class AdmissionTests(unittest.TestCase):
    """refuse_uncleared (v2_fused.main, on a run with rank-state digests, before any learner is created or restored)
    and the resume check's UNCLEARED_REFUSALS apply one rule: any refusal evidence, from any attempt or round, valid or
    not, stops until a person clears it."""
    def admits(self, out):
        try:
            gr.refuse_uncleared(out)
        except Exception as error:   # noqa: BLE001
            self.fail(f'admission refused: {type(error).__name__}: {error}')
        self.assertNotIn('UNCLEARED_REFUSALS', check.decide(out, ATTEMPT)['reasons'])

    def refused(self, out):
        try:
            gr.refuse_uncleared(out)
        except gr.UnclearedRefusal as error:
            self.assertIsInstance(error, gr.GateRefusal)        # so the rank exits with the reserved code
            self.assertRegex(str(error), 'uncleared gate refusals')
            self.assertIn('refusals-cleared', str(error))
        except Exception as error:   # noqa: BLE001
            self.fail(f'expected UnclearedRefusal, got {type(error).__name__}: {error}')
        else:
            self.fail('admission did not refuse')
        self.assertEqual(check.main([str(out), ATTEMPT]), check.HARD_STOP_EXIT)

    def test_absent_or_empty_folder_admits(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.admits(out)
            (out / 'refusals').mkdir()
            self.admits(out)
            exit_record(out, {'0': 1, '1': 1})              # an ordinary failure of the last attempt
            self.admits(out)

    def test_any_entry_refuses_whatever_its_attempt_round_or_validity(self):
        def folder(out):
            (out / 'refusals').mkdir()
            return out / 'refusals'
        cases = {
            'an earlier attempt': lambda out: write(out, attempt='run-a-r1'),
            'the current attempt': lambda out: write(out),
            'an earlier committed round': lambda out: write(out, attempt='run-a-r1', rounds=0),
            'a malformed receipt': lambda out: (folder(out) / 'run-a-r1-c3-rank0.json').write_bytes(b'{'),
            'a file that is no receipt': lambda out: (folder(out) / 'notes.txt').write_bytes(b'x'),
            'a hidden file': lambda out: (folder(out) / '.hidden').write_bytes(b''),
            'an interrupted publication': lambda out: (folder(out) / '.x.partial').write_bytes(b'{'),
            'an empty sub-folder': lambda out: (out / 'refusals' / 'sub').mkdir(parents=True),
        }
        for name, make in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                (out / 'state.json').write_bytes(b'{"head":9}')       # the run advanced past every receipt
                make(out)
                self.refused(out)
                clear(out)
                self.admits(out)

    def test_a_prior_reserved_exit_refuses_with_or_without_a_receipt(self):
        for attempt in (ATTEMPT, 'run-a-r1'):              # the same Job re-admitted, or a later resume Job
            with self.subTest(attempt=attempt), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                exit_record(out, {'0': 79, '1': 1}, attempt=attempt)
                self.refused(out)
                exit_record(out, {'0': 1, '1': 79, 'deadline': 124}, attempt=attempt)
                self.refused(out)
                exit_record(out, {'0': 1, '1': 1}, attempt=attempt, coordinator_exit=79)   # the coordinator's own
                self.refused(out)
                exit_record(out, {'0': 79, '1': 1}, attempt=attempt, coordinator_exit=1)   # a rank's, on its own
                self.refused(out)
                clear(out)
                self.admits(out)

    def test_an_unreadable_refusals_path_or_exit_record_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'refusals').write_bytes(b'')                     # a file, not a folder
            self.refused(out)
            (out / 'refusals').unlink()
            (out / 'elsewhere').mkdir()
            (out / 'refusals').symlink_to(out / 'elsewhere')        # a link to an empty folder
            self.refused(out)
            (out / 'refusals').unlink()
            (out / 'refusals').mkdir()
            with patch.object(gr.os, 'listdir', side_effect=PermissionError('denied')):
                self.refused(out)
            with patch.object(gr.os, 'lstat', side_effect=PermissionError('denied')):
                self.refused(out)                                   # a lookup failure is not absence
            self.admits(out)
            (out / 'rank-exit.json').write_bytes(b'{"codes":')
            self.refused(out)
            (out / 'rank-exit.json').unlink()
            (out / 'rank-exit.json').mkdir()                        # unreadable as a file
            self.refused(out)

    def test_main_refuses_before_the_learner_on_every_run_with_rank_state_digests(self):
        source = inspect.getsource(v2_fused.main)
        call = source.index('refuse_uncleared(out)')
        for later in ('prepare(args)', 'v2t.create(', '_load_committed_checkpoint(', 'load_campaign_cooldown(',
                      'import torch'):
            self.assertLess(call, source.index(later), later)
        tree = ast.parse(source)
        guards = [ast.unparse(node.test) for node in ast.walk(tree) if isinstance(node, ast.If)
                  and any('refuse_uncleared' in ast.unparse(child) for child in node.body)]
        self.assertEqual(guards, ['args.rank_state_digests'])
        swallowed = [node for node in ast.walk(tree) if isinstance(node, ast.Try)
                     and 'refuse_uncleared' in ast.unparse(node)]
        self.assertEqual(swallowed, [], 'nothing may catch the admission refusal')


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
                'restore evidence without an error needs both records|stated refusal category differs')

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
                refuses(self, lambda: gr._entry(dict(rank=0, current=None, recorded=None, error=error), 1, 'restore'),
                        'evidence error must be a non-empty string')

    def test_each_entry_must_have_a_form_its_gate_can_produce(self):
        ok, other = record(), record(parameters=B)
        commit = {
            'a recorded value': dict(rank=1, current=other, recorded=ok, error=None),
            'neither record nor error': dict(rank=1, current=None, recorded=None, error=None),
            'a record and an error': dict(rank=1, current=other, recorded=None, error='host failure'),
        }
        for label, entry in commit.items():
            with self.subTest(gate='commit', form=label):
                evidence = [dict(rank=0, current=None, recorded=None, error='host failure'), entry]
                refuses(self, lambda: gr.derive_category('commit_agreement', evidence, 2), 'commit evidence')
        restore = {
            'no recorded record without an error': dict(rank=1, current=other, recorded=None, error=None),
            'no current record without an error': dict(rank=1, current=None, recorded=ok, error=None),
            'a current record with an error': dict(rank=1, current=other, recorded=ok, error='mismatch'),
        }
        for label, entry in restore.items():
            with self.subTest(gate='restore', form=label):
                evidence = [dict(rank=0, current=None, recorded=None, error='record missing'), entry]
                refuses(self, lambda: gr.derive_category('restore', evidence, 2), 'restore evidence')
        # The forms a restore error can take: the committed record established or not.
        for recorded in (None, ok):
            evidence = [dict(rank=0, current=None, recorded=recorded, error='digest failed'),
                        dict(rank=1, current=ok, recorded=ok, error=None)]
            self.assertEqual(gr.derive_category('restore', evidence, 2), 'record')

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

    def test_a_link_or_a_folder_is_never_a_valid_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path, _ = write(out, attempt='run-a-r1')
            elsewhere = out / 'kept.json'
            path.rename(elsewhere)
            (out / 'refusals' / path.name).symlink_to(elsewhere)           # a valid receipt, reached through a link
            (out / 'refusals' / f'{ATTEMPT}-c7-rank1.json').mkdir()           # a folder named like a receipt
            valid, invalid, _ = gr.read_receipts(out)
            self.assertEqual(valid, [])
            self.assertEqual(sorted(name for name, _ in invalid), sorted([path.name, f'{ATTEMPT}-c7-rank1.json']))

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
    def test_without_rank_state_digests_an_ordinary_exit_stops_at_once(self):
        completed = queue.Queue()
        for rank, code in ((1, 1), (0, v2_distributed.GATE_REFUSAL_EXIT), (3, 1), (2, 0)):
            completed.put((rank, code))
        self.assertEqual(v2_distributed._wait_workers(completed, 4, time.monotonic() + 5), {1: 1})
        completed = queue.Queue()
        self.assertEqual(v2_distributed._wait_workers(completed, 4, time.monotonic() + 0.2), {'deadline': 124})

    def test_reserved_exit_is_seen_when_a_secondary_failure_exits_first(self):
        completed = queue.Queue()
        for rank, code in ((1, 1), (0, v2_distributed.GATE_REFUSAL_EXIT), (3, 1), (2, v2_distributed.GATE_REFUSAL_EXIT)):
            completed.put((rank, code))
        self.assertEqual(v2_distributed._wait_workers(completed, 4, time.monotonic() + 5, refusal_grace=30),
                         {1: 1, 0: 79, 3: 1, 2: 79})

    def test_grace_ends_without_a_deadline_outcome(self):
        completed = queue.Queue()
        completed.put((2, 1))
        self.assertEqual(v2_distributed._wait_workers(completed, 4, time.monotonic() + 30, refusal_grace=0.2), {2: 1})

    def test_a_crash_near_the_deadline_stays_a_crash(self):
        completed = queue.Queue()
        completed.put((2, 1))
        start = time.monotonic()
        codes = v2_distributed._wait_workers(completed, 4, start + 0.3, refusal_grace=30)
        self.assertEqual(codes, {2: 1})                    # no deadline outcome outranks the recorded crash
        self.assertLess(time.monotonic() - start, 2.0)    # ended at the deadline, not at the 30 s grace

    def test_a_checkpoint_drain_ends_the_grace(self):
        completed = queue.Queue()
        completed.put((0, v2_distributed.CHECKPOINT_WRITE_EXIT))
        completed.put((1, 1))
        start = time.monotonic()
        with patch.object(v2_distributed, 'CHECKPOINT_WRITE_EXIT_GRACE', 0.3):
            codes = v2_distributed._wait_workers(completed, 4, start + 60, refusal_grace=30)
        self.assertEqual(codes, {0: 75, 1: 1})
        self.assertLess(time.monotonic() - start, 2.0)

    def test_a_wedged_peer_is_not_waited_for_beyond_the_grace(self):
        completed = queue.Queue()
        completed.put((0, 1))                              # ranks 1 to 3 never exit (wedged)
        start = time.monotonic()
        codes = v2_distributed._wait_workers(completed, 4, start + 60, refusal_grace=0.3)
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

    def test_the_reserved_exit_is_one_code_everywhere(self):
        self.assertEqual(check.GATE_REFUSAL_EXIT, v2_distributed.GATE_REFUSAL_EXIT)
        self.assertEqual(gr.RESERVED_EXIT, v2_distributed.GATE_REFUSAL_EXIT)
        self.assertEqual(v2_distributed.GATE_REFUSAL_EXIT, 79)
        self.assertNotIn(v2_distributed.GATE_REFUSAL_EXIT, (v2_distributed.CHECKPOINT_WRITE_EXIT,
                                                           v2_distributed.GPU_PREFLIGHT_EXIT, 124, 0, 1))

    def test_a_failed_publication_still_refuses_with_the_reserved_exit(self):
        from pokezero import v2_rank_state as rs
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'file').write_bytes(b'')
            cases = {
                'before the temporary file': (root / 'file', None),                 # the output is not a folder
                'during publication': (root / 'out', patch.object(gr.os, 'link', side_effect=OSError('volume full'))),
                'at the durable sync': (root / 'out2', patch.object(gr.os, 'fsync', side_effect=OSError('io error'))),
            }
            for name, (out, failure) in cases.items():
                with self.subTest(name):
                    receipt = dict(out=out, attempt=ATTEMPT, committed_rounds=3, checkpoint_sha256=A)
                    with patch.object(rs, 'rank_state', side_effect=ValueError('host failure')):
                        if failure is not None:
                            failure.start()
                        try:
                            v2_fused.committed_rank_state(object(), None, receipt=receipt)
                        except Exception as error:   # noqa: BLE001
                            self.assertIsInstance(error, gr.GateRefusal)
                            self.assertIn('rank state digest failed on rank 0', str(error))
                            self.assertIn('could not be published', str(error))
                            self.assertIsInstance(error.__cause__, OSError)
                        else:
                            self.fail('the gate did not refuse')
                        finally:
                            if failure is not None:
                                failure.stop()
                    with patch.object(v2_fused, 'main', side_effect=gr.GateRefusal('x (could not be published)')):
                        self.assertEqual(v2_distributed._run_rank([], None), v2_distributed.GATE_REFUSAL_EXIT)
            out = root / 'out'                      # what the coordinator and the checker then see: no valid receipt
            self.assertEqual(gr.read_receipts(out)[0], [])
            outcome = v2_distributed.gate_outcome(out, ATTEMPT, {0: 79, 1: 79})
            self.assertEqual((outcome['refused'], outcome['complete']), (True, False))
            exit_record(out, {'0': 79, '1': 79})
            result = check.decide(out, ATTEMPT)
            self.assertEqual((result['decision'], result['reasons']),
                             ('HARD_STOP', ['INCOMPLETE_EVIDENCE', 'UNCLEARED_REFUSALS']))
            refuses(self, lambda: gr.refuse_uncleared(out), 'reserved refusal code 79')
            interrupted = root / 'out2'               # the sync failed after the temporary file was written
            self.assertEqual(len(gr.read_receipts(interrupted)[2]), 1)
            refuses(self, lambda: gr.refuse_uncleared(interrupted), r'1 entries in .*refusals \(\.')


class ResumeCheckTests(unittest.TestCase):
    def run_check(self, out, attempt=ATTEMPT):
        result = check.decide(out, attempt)
        return result['decision'], result['reasons'], result

    def test_decisions(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'state.json').write_bytes(b'{"head":1}')
            self.assertEqual(self.run_check(out)[:2], ('RESUBMIT_ALLOWED', []))
            exit_record(out, {'0': 1, '1': 1})
            self.assertEqual(self.run_check(out)[:2], ('RESUBMIT_ALLOWED', []))       # an ordinary failure
            exit_record(out, {'0': 79, '1': 1}, attempt='run-a-r1')                  # an earlier attempt refused
            self.assertEqual(self.run_check(out)[:2], ('HARD_STOP', ['UNCLEARED_REFUSALS']))
            exit_record(out, {'0': 79, '1': 1})
            self.assertEqual(self.run_check(out)[:2], ('HARD_STOP', ['INCOMPLETE_EVIDENCE', 'UNCLEARED_REFUSALS']))
            (out / 'refusals').mkdir()
            (out / 'refusals' / '.x.partial').write_bytes(b'{')                       # interrupted publication
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, result['partial']),
                             ('HARD_STOP', ['INCOMPLETE_EVIDENCE', 'UNCLEARED_REFUSALS'], ['.x.partial']))
            write(out)
            self.assertEqual(self.run_check(out)[:2], ('HARD_STOP', ['GATE_REFUSED', 'UNCLEARED_REFUSALS']))
            exit_record(out, {'0': 0, '1': 0})                                         # the coordinator claims success
            self.assertEqual(self.run_check(out)[:2],
                             ('HARD_STOP', ['CONTRADICTION', 'GATE_REFUSED', 'UNCLEARED_REFUSALS']))

    def test_receipts_from_other_attempts_stop_until_a_person_clears_them(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'state.json').write_bytes(b'{"head":1}')
            write(out, attempt='run-a-r1')                                               # bound to the head {"head":1}
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, result['receipts_at_current_state']),
                             ('HARD_STOP', ['GATE_REFUSED', 'UNCLEARED_REFUSALS'], ['run-a-r1-c7-rank0.json']))
            (out / 'state.json').write_bytes(b'{"head":2}')                              # the run advanced since
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, result['stale_receipts']),
                             ('HARD_STOP', ['UNCLEARED_REFUSALS'], ['run-a-r1-c7-rank0.json']))  # diagnostic only
            self.assertIn('refusals-cleared', result['instruction'])
            clear(out)
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, result['stale_receipts']), ('RESUBMIT_ALLOWED', [], []))
            self.assertNotIn('instruction', result)
            self.assertTrue((out / 'refusals-cleared' / '20261214T093000Z' / 'run-a-r1-c7-rank0.json').is_file())

    def test_a_tampered_receipt_is_a_hard_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path, receipt = write(out, attempt='run-a-r1')
            (out / 'state.json').write_bytes(b'{"head":2}')
            path.write_text(json.dumps(dict(receipt, category='digest_failed'), sort_keys=True))
            decision, reasons, result = self.run_check(out)
            self.assertEqual((decision, reasons, [item['name'] for item in result['unreadable']]),
                             ('HARD_STOP', ['INCOMPLETE_EVIDENCE', 'UNCLEARED_REFUSALS'], [path.name]))

    def test_malformed_exit_records_are_hard_stops_in_both_places(self):
        good = json.dumps(dict(codes={'0': 1, '1': 1}, attempt=ATTEMPT, world_size=2, coordinator_exit=1))
        malformed = {
            'a repeated rank code': good.replace('"0": 1,', '"0": 79, "0": 0,'),
            'a repeated member': good.replace('"world_size": 2', '"world_size": 2, "world_size": 2'),
            'not an object': '[1, 1]',
            'not JSON': '{"codes":',
            'a NaN code': good.replace('"1": 1', '"1": NaN'),
            'a NaN wall time': json.dumps(dict(codes={'0': 1, '1': 1}, attempt=ATTEMPT, world_size=2,
                                               wall_seconds=float('nan'), coordinator_exit=1)),
            'an unknown member': json.dumps(dict(codes={'0': 1, '1': 1}, attempt=ATTEMPT, world_size=2, coordinator_exit=1, verdict='retry')),
            'no attempt': json.dumps(dict(codes={'0': 1, '1': 1}, world_size=2, coordinator_exit=1)),
            'an invalid attempt': json.dumps(dict(codes={'0': 1, '1': 1}, attempt='a/b', world_size=2, coordinator_exit=1)),
            'a bool world size': json.dumps(dict(codes={'0': 1}, attempt=ATTEMPT, world_size=True, coordinator_exit=1)),
            'a float world size': json.dumps(dict(codes={'0': 1, '1': 1}, attempt=ATTEMPT, world_size=2.0, coordinator_exit=1)),
            'an empty code map': json.dumps(dict(codes={}, attempt=ATTEMPT, world_size=2, coordinator_exit=1)),
            'an incomplete code map': json.dumps(dict(codes={'0': 1}, attempt=ATTEMPT, world_size=2, coordinator_exit=1)),
            'an unknown code key': json.dumps(dict(codes={'0': 1, '1': 1, 'x': 1}, attempt=ATTEMPT, world_size=2, coordinator_exit=1)),
            'a bool code': json.dumps(dict(codes={'0': True, '1': 1}, attempt=ATTEMPT, world_size=2, coordinator_exit=1)),
            'a float code': json.dumps(dict(codes={'0': 79.0, '1': 1}, attempt=ATTEMPT, world_size=2, coordinator_exit=1)),
            'no coordinator exit': json.dumps(dict(codes={'0': 1, '1': 1}, attempt=ATTEMPT, world_size=2,
                                                   gate_refusal=dict(refused=True))),
            'a bool coordinator exit': json.dumps(dict(codes={'0': 1, '1': 1}, attempt=ATTEMPT, world_size=2,
                                                       coordinator_exit=True)),
            'a float coordinator exit': json.dumps(dict(codes={'0': 1, '1': 1}, attempt=ATTEMPT, world_size=2,
                                                        coordinator_exit=79.0)),
            'the older form, as runs without digests write it': json.dumps(dict(codes={'0': 1, '1': 1},
                                                                               wall_seconds=2.0, world_size=2)),
        }
        for name, text in malformed.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                (out / 'rank-exit.json').write_text(text)
                refuses(self, lambda: gr.read_exit_record(out), '.')
                refuses(self, lambda: gr.refuse_uncleared(out), 'coordinator exit record cannot be read')
                self.assertEqual(check.main([str(out), ATTEMPT]), check.HARD_STOP_EXIT)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'rank-exit.json').write_text(good)
            self.assertEqual(check.main([str(out), ATTEMPT]), 0)
            self.assertEqual(check.main([str(out), 'bad/name']), check.HARD_STOP_EXIT)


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
                checks.assertEqual((result['decision'], result['reasons']),
                                   ('HARD_STOP', ['GATE_REFUSED', 'UNCLEARED_REFUSALS']))
            refuses(checks, lambda: gr.refuse_uncleared(out), 'uncleared gate refusals')   # and admission
        dist.barrier()
    finally:
        dist.destroy_process_group()


@unittest.skipIf(torch is None, 'torch required')
class BothGatesOnFourRanksTests(unittest.TestCase):
    def test_both_corruption_gates_write_receipts_that_stop_a_resubmission(self):
        with tempfile.TemporaryDirectory() as directory:
            try:
                spawn_bounded(self, _gate_rank, (Path(directory),), nprocs=4, describe='four gate-refusal ranks')
            except torch.multiprocessing.ProcessRaisedException as error:
                if 'AssertionError' in str(error):
                    self.fail(f'a rank failed an assertion:\n{error}')
                raise


class AdversaryTableTests(unittest.TestCase):
    """Every public callable of pokezero.v2_gate_refusal is either a taker of outside values, exercised here with
    adversarial ones at its own boundary, or listed as exempt with the reason. A new callable fails this test until it
    is classified."""
    EXEMPT = {
        'clearing_instruction': 'formats text for a person; decides nothing',
        'state_sha256': 'hashes the bytes of state.json as they are; a missing file is None',
        'uncleared_entries': 'lists names; every caller treats any name, or any error, as a stop (admission tests)',
        'admission_findings': 'exercised through refuse_uncleared and the resume check below and in AdmissionTests',
        'mark_incomplete_inspection': 'writes a marker whose presence alone stops admission; never raises (CoordinatorMainTests)',
    }

    def takers(self):
        with tempfile.TemporaryDirectory() as directory:
            _, receipt = write(Path(directory))
        evidence = receipt['evidence']
        exit_texts = [b'[]', b'{}', b'{"codes":{"0":1},"attempt":"x","world_size":true}',
                      b'{"codes":{"0":1.0},"attempt":"x","world_size":1}',
                      b'{"codes":{"0":1},"attempt":"x","world_size":1,"world_size":1}']

        def exit_record_values(reader):
            def run(text):
                with tempfile.TemporaryDirectory() as directory:
                    (Path(directory) / 'rank-exit.json').write_bytes(text)
                    reader(Path(directory))
            return [lambda text=text: run(text) for text in exit_texts]

        def receipt_file_values():
            def run(value):
                with tempfile.TemporaryDirectory() as directory:
                    folder = Path(directory) / 'refusals'
                    folder.mkdir()
                    (folder / f'{ATTEMPT}-c7-rank0.json').write_text(json.dumps(value))
                    _, invalid, _ = gr.read_receipts(Path(directory))
                    if invalid:
                        raise ValueError(invalid[0][1])
            return [lambda value=value: run(value) for value in (
                dict(receipt, rank=True), dict(receipt, committed_rounds=7.0),
                dict(receipt, evidence=[evidence[0], dict(evidence[1], rank=True)]))]
        return {
            'checked_attempt': [lambda value=value: gr.checked_attempt(value)
                                for value in (None, 1, True, '', 'a/b', '.x', 'x' * 129, b'run')],
            'receipt_name': [lambda: gr.receipt_name(ATTEMPT, True, 0), lambda: gr.receipt_name(ATTEMPT, 7.0, 0),
                             lambda: gr.receipt_name(ATTEMPT, 7, -1), lambda: gr.receipt_name('a/b', 7, 0)],
            'derive_category': [lambda: gr.derive_category('other', evidence, 2),
                                lambda: gr.derive_category('other', restore_evidence(), 2),
                                lambda: gr.derive_category('Restore', restore_evidence(), 2),
                                lambda: gr.derive_category(None, evidence, 2),
                                lambda: gr.derive_category('commit_agreement', evidence, True),
                                lambda: gr.derive_category('commit_agreement', evidence, 2.0),
                                lambda: gr.derive_category('commit_agreement', evidence, 0),
                                lambda: gr.derive_category('commit_agreement', tuple(evidence), 2),
                                lambda: gr.derive_category('commit_agreement', evidence[:1], 2),
                                lambda: gr.derive_category('commit_agreement',
                                                           [evidence[0], dict(evidence[1], rank=True)], 2),
                                lambda: gr.derive_category('commit_agreement',
                                                           [evidence[0], dict(evidence[1], current=record(rng=True))], 2),
                                lambda: gr.derive_category('commit_agreement', [evidence[0], dict(evidence[1],
                                                           current=None, error='x', recorded=record())], 2)],
            'checked_receipt': [lambda: gr.checked_receipt(dict(receipt, world_size=True)),
                                lambda: gr.checked_receipt(dict(receipt, committed_rounds=7.0)),
                                lambda: gr.checked_receipt(dict(receipt, category='restore')),
                                lambda: gr.checked_receipt(dict(receipt, gate=1)),
                                lambda: gr.checked_receipt([receipt]),
                                lambda: gr.checked_receipt(dict(receipt, evidence=[evidence[0], dict(
                                    evidence[1], current=record(parameters=1))]))],
            'write_receipt': [lambda arguments=arguments: written_nothing(arguments) for arguments in WRITE_ADVERSARIES],
            'read_receipts': receipt_file_values(),
            'read_exit_record': exit_record_values(gr.read_exit_record),
            'refuse_uncleared': exit_record_values(gr.refuse_uncleared),
        }

    def test_every_public_callable_is_classified(self):
        public = {name for name, value in vars(gr).items() if callable(value) and not name.startswith('_')
                  and getattr(value, '__module__', None) == gr.__name__ and not isinstance(value, type)}
        self.assertEqual(public, set(self.takers()) | set(self.EXEMPT))
        self.assertEqual(set(self.takers()) & set(self.EXEMPT), set())

    def test_every_taker_refuses_its_adversaries(self):
        for name, actions in self.takers().items():
            for index, action in enumerate(actions):
                with self.subTest(name=name, case=index):
                    refuses(self, action, '.')



WRITE_ADVERSARIES = (dict(rank=True), dict(rounds=7.0), dict(checkpoint='A' * 64), dict(attempt='a/b'),
                     dict(evidence=[dict(rank=0, current=record(), recorded=None, error=None),
                                    dict(rank=1, current=record(), recorded=None, error=None)]))


def written_nothing(arguments):
    """write_receipt with an adversarial argument; it must raise, and leave nothing behind."""
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory)
        try:
            write(out, **arguments)
        finally:
            if (out / 'refusals').exists() and any((out / 'refusals').iterdir()):
                raise AssertionError('a refused receipt left a file behind')


CHILD = r"""
import json, sys, time
from pathlib import Path
plan = json.loads(sys.argv[1])
time.sleep(plan['sleep'])
if plan.get('receipt'):
    from pokezero import v2_gate_refusal as gr
    record = {name: 'a' * 64 for name in ('parameters', 'optimizer', 'rng', 'counters', 'cursor')}
    evidence = [dict(rank=0, current=record, recorded=None, error=None),
                dict(rank=1, current=dict(record, parameters='b' * 64), recorded=None, error=None)]
    gr.write_receipt(plan['out'], attempt=plan['attempt'], gate='commit_agreement', rank=plan['rank'], world_size=2,
                     committed_rounds=4, checkpoint_sha256=None, evidence=evidence)
sys.exit(plan['code'])
"""


@unittest.skipIf(torch is None, 'torch required')
class CoordinatorMainTests(unittest.TestCase):
    """The real coordinator main() on two controlled child processes (each sleeps, may publish a receipt, then exits
    with a chosen code): what it returns and what it records."""
    def coordinate(self, out, plans, *, digests=True, timeout=60, attempt='coord-r1'):
        import subprocess
        import sys
        from _subproc_env import subproc_env
        real = subprocess.Popen

        self.spawned = []

        def child(command, **kwargs):
            rank = int(command[command.index('--rank') + 1])
            self.spawned.append(rank)
            plan = dict(plans[rank], rank=rank, out=str(out), attempt=attempt)
            return real([sys.executable, '-c', CHILD, json.dumps(plan)], **dict(kwargs, env=subproc_env(kwargs['env'])))
        argv = ['--ranks', '2', '--timeout-seconds', str(timeout), '--config', 'unused.json', '--reference-run',
                str(out), '--out', str(out), *(['--rank-state-digests'] if digests else [])]
        properties = [type('P', (), dict(uuid=f'{index:08x}-0000-0000-0000-000000000000'))() for index in range(2)]
        start = time.monotonic()
        with patch.object(v2_distributed.subprocess, 'Popen', side_effect=child), \
                patch.object(torch.cuda, 'device_count', return_value=2), \
                patch.object(torch.cuda, 'get_device_properties', side_effect=lambda index: properties[index]), \
                patch.dict(v2_distributed.os.environ, V2_RUN_NAME=attempt):
            code = v2_distributed.main(argv)
        raw = (out / 'rank-exit.json').read_bytes() if (out / 'rank-exit.json').is_file() else None
        try:
            record = json.loads(raw)
        except (TypeError, ValueError):
            record = None
        return code, record, time.monotonic() - start

    def test_controlled_child_outcomes(self):
        cases = {
            'an ordinary failure': ([dict(sleep=.1, code=1), dict(sleep=.4, code=0)], 1, False),
            'reserved first': ([dict(sleep=.1, code=79, receipt=True), dict(sleep=.4, code=1)], 79, True),
            'reserved late': ([dict(sleep=.1, code=1), dict(sleep=1.5, code=79, receipt=True)], 79, True),
            'reserved without a receipt': ([dict(sleep=.1, code=79), dict(sleep=.4, code=1)], 79, False),
            'success': ([dict(sleep=.1, code=0), dict(sleep=.2, code=0)], 0, False),
        }
        for name, (plans, expected, complete) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                code, record_, _ = self.coordinate(out, plans)
                self.assertEqual(code, expected)
                self.assertIn('gate_refusal', record_)
                self.assertEqual(record_.get('coordinator_exit'), code)
                gate = record_.get('gate_refusal') or {}
                self.assertEqual((gate.get('refused'), gate.get('complete')), (expected == 79, complete))
                self.assertNotIn('deadline', record_['codes'])
                result = check.decide(out, 'coord-r1')
                self.assertEqual(result['decision'], 'HARD_STOP' if expected == 79 else 'RESUBMIT_ALLOWED')
                if expected == 79:
                    refuses(self, lambda: gr.refuse_uncleared(out), 'uncleared gate refusals')

    def test_admission_refuses_before_any_child_and_leaves_the_evidence_as_it_was(self):
        reserved = json.dumps(dict(codes={'0': 79, '1': 1}, attempt='coord-r1', world_size=2, wall_seconds=3.0,
                                   gate_refusal=dict(refused=True, complete=False), coordinator_exit=79)).encode()
        earlier = reserved.replace(b'coord-r1', b'coord-r0')
        cases = {
            'a reserved exit without a receipt, same Job re-admitted': ('rank-exit.json', reserved),
            'a reserved exit without a receipt, a later Job': ('rank-exit.json', earlier),
            'a malformed exit record': ('rank-exit.json', b'{"codes":'),
            'a stale receipt': ('refusals/coord-r0-c3-rank0.json', None),
        }
        for name, (relative, data) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                if data is None:
                    path, _ = write(out, attempt='coord-r0', rounds=3)
                    data = path.read_bytes()
                else:
                    (out / relative).write_bytes(data)
                before = sorted(str(p.relative_to(out)) for p in out.rglob('*'))
                code, _, _ = self.coordinate(out, [dict(sleep=.1, code=1), dict(sleep=.1, code=1)])
                self.assertEqual(code, v2_distributed.GATE_REFUSAL_EXIT)
                self.assertEqual(self.spawned, [])                         # no child was created
                self.assertEqual((out / relative).read_bytes(), data)      # the evidence is byte-for-byte as it was
                self.assertEqual(sorted(str(p.relative_to(out)) for p in out.rglob('*')), before)

    def test_a_failed_inspection_leaves_a_marker_that_stops_the_next_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(v2_distributed, 'gate_outcome', side_effect=OSError('volume unavailable')):
                code, record_, _ = self.coordinate(out, [dict(sleep=.1, code=1), dict(sleep=.2, code=1)])
            self.assertEqual(code, v2_distributed.GATE_REFUSAL_EXIT)
            self.assertEqual(record_['codes'], {'0': 1, '1': 1})          # the raw codes were ordinary
            folder = out / 'refusals'
            markers = sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []
            self.assertEqual(len(markers), 1)
            self.assertRegex(markers[0], r'^coord-r1-inspection-failed-[0-9a-f]{12}\.json$')
            result = check.decide(out, 'coord-r1')
            self.assertEqual(result['decision'], 'HARD_STOP')
            self.assertIn('UNCLEARED_REFUSALS', result['reasons'])
            code, _, _ = self.coordinate(out, [dict(sleep=.1, code=0), dict(sleep=.1, code=0)])
            self.assertEqual((code, self.spawned), (v2_distributed.GATE_REFUSAL_EXIT, []))

    def test_a_refusal_survives_a_failed_marker(self):
        """Inspection fails, the marker fails before creating anything, the rank codes are ordinary and the exit record
        is published: both readers still stop on the coordinator's own reserved exit."""
        import uuid
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(v2_distributed, 'gate_outcome', side_effect=OSError('volume unavailable')), \
                    patch.object(uuid, 'uuid4', side_effect=OSError('no entropy')):
                code, record_, _ = self.coordinate(out, [dict(sleep=.1, code=1), dict(sleep=.2, code=1)])
            self.assertEqual(code, v2_distributed.GATE_REFUSAL_EXIT)
            self.assertEqual((record_['codes'], record_['coordinator_exit']), ({'0': 1, '1': 1}, 79))
            folder = out / 'refusals'
            self.assertEqual(sorted(folder.iterdir()) if folder.is_dir() else [], [])    # no marker was created
            refuses(self, lambda: gr.refuse_uncleared(out), 'the coordinator returned the reserved refusal code 79')
            result = check.decide(out, 'coord-r1')
            self.assertEqual((result['decision'], result['reasons']), ('HARD_STOP', ['UNCLEARED_REFUSALS']))
            code, _, _ = self.coordinate(out, [dict(sleep=.1, code=0), dict(sleep=.1, code=0)])
            self.assertEqual((code, self.spawned), (v2_distributed.GATE_REFUSAL_EXIT, []))

    def test_a_failed_exit_record_write_keeps_the_reserved_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(v2_distributed.Path, 'write_text', side_effect=OSError('volume full')):
                try:
                    code, _, _ = self.coordinate(out, [dict(sleep=.1, code=79, receipt=True), dict(sleep=.2, code=1)])
                except OSError as error:
                    self.fail(f'the write failure replaced the reserved exit: {error}')
            self.assertEqual(code, v2_distributed.GATE_REFUSAL_EXIT)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)                  # an ordinary outcome: a write failure still raises, as before
            with patch.object(v2_distributed.Path, 'write_text', side_effect=OSError('volume full')):
                with self.assertRaisesRegex(OSError, 'volume full'):
                    self.coordinate(out, [dict(sleep=.1, code=1), dict(sleep=.2, code=0)])

    def test_deadline_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)                  # a genuine crash shortly before the deadline stays a crash
            code, record_, seconds = self.coordinate(out, [dict(sleep=1.0, code=1), dict(sleep=60, code=0)], timeout=2)
            self.assertEqual((code, record_['codes']['0'], 'deadline' in record_['codes']), (1, 1, False))
            self.assertLess(seconds, 20)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)                  # nobody exits: the deadline is the outcome
            code, record_, _ = self.coordinate(out, [dict(sleep=60, code=0), dict(sleep=60, code=0)], timeout=1)
            self.assertEqual((code, record_['codes']['deadline']), (1, 124))
            self.assertFalse(record_['gate_refusal']['refused'])

    def test_without_rank_state_digests_nothing_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write(out, attempt='coord-r1')         # old refusal evidence for this very attempt
            code, record_, seconds = self.coordinate(
                out, [dict(sleep=.1, code=1), dict(sleep=5, code=79, receipt=True)], digests=False)
            self.assertEqual(code, 1)              # stopped at the first ordinary exit, as before; evidence ignored
            self.assertEqual(sorted(record_), ['codes', 'wall_seconds', 'world_size'])
            self.assertEqual(record_['codes']['0'], 1)
            self.assertNotEqual(record_['codes']['1'], 79)
            self.assertLess(seconds, 4)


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
