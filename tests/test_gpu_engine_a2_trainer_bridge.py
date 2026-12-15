"""Unit and negative tests for leg (i) trainer equivalence (`a2_trainer_bridge` and `a2_trainer_bridge_job`).

Covers:
  - refusal of empty chunk lists and empty leaf lists;
  - refusal of missing, type-confused, mutated, or unexpected RefillCollector kwargs (no skipped kwargs);
  - mandatory trainer-record check (or verified launch-owner written ruling);
  - bit-exact leaf-by-leaf comparison naming the first difference as (chunk, field, leaf);
  - parameterised read-only job CLI refusals (missing inputs, wrong SHA-256 digests, neither/both record & ruling)
    and end-to-end PASS/FAIL runs with synthetic collectors.
"""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from gpu_engine import a2_trainer_bridge as B
from gpu_engine import a2_trainer_bridge_job as J


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_and_hash(path: Path, text: str) -> str:
    data = text.encode('utf-8')
    path.write_bytes(data)
    return _sha256_bytes(data)


def _sample_argv(out_path='/out', *, telemetry=True, lanes='2048', calc_gate='4', skip_dead=True):
    argv = ['--out', out_path, '--lanes', str(lanes)]
    if calc_gate is not None:
        argv += ['--v5-calc-live-gate', str(calc_gate)]
    if skip_dead:
        argv.append('--collector-skip-dead-actors')
    if telemetry:
        argv.append('--loop-telemetry')
    return argv


def _sample_record(argv, *, init_overrides=None, drop_kwargs=(), **rec_overrides):
    init_kwargs = dict(
        lanes=2048,
        calc_gate=4,
        skip_dead_actors=True,
        telemetry=True,
        max_requests=4096,
        rows_per_game=256,
        layout_counts=[1000.0, 250.0, 250.0],
    )
    if init_overrides:
        init_kwargs.update(init_overrides)
    for k in drop_kwargs:
        init_kwargs.pop(k, None)
    rec = dict(
        argv=list(argv),
        argv_sha256=B.canonical_argv_sha256(argv),
        shard=dict(rank=0, world=4),
        init_kwargs=init_kwargs,
        init_positional=5,
        init_array_sha256=['a' * 64, 'b' * 64],
        roster=dict(games=5000, groups=65, actors=['actor0']),
        levels=[2048, 512, 128],
        emit_frames=False,
        donate=True,
        chunk_steps=8,
        tree_sha256=['c' * 64],
    )
    rec.update(rec_overrides)
    return rec


def _make_chunk(idx, *, val=1.0, count=4, level=0):
    return dict(
        level=level,
        chunk=idx,
        count=count,
        live=np.array([2, 1], dtype=np.int32),
        cursor=np.array([idx + 1, idx + 1], dtype=np.int32),
        lanes=dict(hp=np.array([val, val + 1.0], dtype=np.float32), turn=np.array([idx], dtype=np.int32)),
        book=dict(ticks=np.array(idx + 1, dtype=np.int32), bad=np.array(0, dtype=np.int32)),
        rows_prefix=dict(obs=np.full((count, 2), val, dtype=np.float32)),
    )


class TestChunkAndDigestComparison(unittest.TestCase):
    def test_empty_chunk_lists_are_refused(self):
        diff = B.compare_digest_chunks([], [])
        self.assertIsNotNone(diff)
        self.assertEqual(diff['field'], 'chunks')
        self.assertEqual(diff['reason'], 'empty chunk list')

        verdict = B.verdict_digest_chunks([], [])
        self.assertEqual(verdict['verdict'], 'FAIL')
        self.assertEqual(verdict['first_difference']['reason'], 'empty chunk list')

        stopped = dict(stopped_after_chunks=0, book=None, segments=None)
        raw_verdict = B.compare_chunks([], [], stopped, stopped)
        self.assertEqual(raw_verdict['verdict'], 'FAIL')
        self.assertEqual(raw_verdict['first_difference']['reason'], 'empty chunk list')

    def test_matching_chunks_and_prefix_pass(self):
        b = [_make_chunk(0, val=1.0), _make_chunk(1, val=2.0)]
        c = [_make_chunk(0, val=1.0), _make_chunk(1, val=2.0)]
        bd = [B.digest_record(r) for r in b]
        cd = [B.digest_record(r) for r in c]
        self.assertIsNone(B.compare_digest_chunks(bd, cd))

        stopped = dict(stopped_after_chunks=2, book=None, segments=None)
        v_dig = B.verdict_digest_chunks(bd, cd, b_final=B.digest_final(stopped), c_final=B.digest_final(stopped))
        self.assertEqual(v_dig['verdict'], 'PASS')
        self.assertEqual(v_dig['compared'], 2)
        self.assertIsNone(v_dig['first_difference'])
        self.assertTrue(v_dig['prefix_only'])

        v_raw = B.compare_chunks(b, c, stopped, stopped)
        self.assertEqual(v_raw['verdict'], 'PASS')
        self.assertEqual(v_raw['compared'], 2)
        self.assertTrue(v_raw['prefix_only'])

    def test_first_difference_named_as_chunk_field_leaf(self):
        b = [_make_chunk(0, val=1.0), _make_chunk(1, val=2.0)]
        c = [_make_chunk(0, val=1.0), _make_chunk(1, val=2.0)]
        c[1]['lanes']['hp'][1] = np.float32(99.0)

        bd = [B.digest_record(r) for r in b]
        cd = [B.digest_record(r) for r in c]
        diff = B.compare_digest_chunks(bd, cd)
        self.assertIsNotNone(diff)
        self.assertEqual(diff['chunk'], 1)
        self.assertEqual(diff['field'], 'lanes')
        self.assertEqual(diff['leaf'], "['hp']")

        stopped = dict(stopped_after_chunks=2, book=None, segments=None)
        raw_v = B.compare_chunks(b, c, stopped, stopped)
        self.assertEqual(raw_v['verdict'], 'FAIL')
        self.assertEqual(raw_v['compared'], 1)
        self.assertEqual(raw_v['first_difference']['chunk'], 1)
        self.assertEqual(raw_v['first_difference']['field'], 'lanes')
        self.assertEqual(raw_v['first_difference']['leaf'], "['hp']")
        self.assertEqual(raw_v['first_difference']['first_index'], [1])

    def test_signed_zero_bit_difference_detected(self):
        b = [_make_chunk(0, val=0.0)]
        c = [_make_chunk(0, val=0.0)]
        c[0]['rows_prefix']['obs'][2, 1] = np.float32(-0.0)
        stopped = dict(stopped_after_chunks=1, book=None, segments=None)
        raw_v = B.compare_chunks(b, c, stopped, stopped)
        self.assertEqual(raw_v['verdict'], 'FAIL')
        self.assertEqual(raw_v['first_difference']['chunk'], 0)
        self.assertEqual(raw_v['first_difference']['field'], 'rows_prefix')
        self.assertEqual(raw_v['first_difference']['leaf'], "['obs']")
        self.assertEqual(raw_v['first_difference']['first_index'], [2, 1])

    def test_chunk_count_and_completion_mismatches_fail(self):
        bd = [B.digest_record(_make_chunk(0)), B.digest_record(_make_chunk(1))]
        cd = [B.digest_record(_make_chunk(0))]
        v = B.verdict_digest_chunks(bd, cd)
        self.assertEqual(v['verdict'], 'FAIL')
        self.assertEqual(v['first_difference']['reason'], 'chunk count differs')

        full_final = dict(
            book=dict(ticks=np.array(1, dtype=np.int32)),
            segments=[(dict(obs=np.zeros((4, 2), dtype=np.float32)), 4)],
        )
        stopped_final = dict(stopped_after_chunks=1, book=None, segments=None)
        v2 = B.verdict_digest_chunks(
            cd, cd, b_final=B.digest_final(full_final), c_final=B.digest_final(stopped_final))
        self.assertEqual(v2['verdict'], 'FAIL')
        self.assertEqual(v2['first_difference']['field'], 'final.stopped_after_chunks')

    def test_empty_leaf_list_or_missing_field_refused(self):
        bd = [B.digest_record(_make_chunk(0))]
        cd = [B.digest_record(_make_chunk(0))]
        cd[0]['book'] = []
        diff = B.compare_digest_chunks(bd, cd)
        self.assertIsNotNone(diff)
        self.assertEqual(diff['chunk'], 0)
        self.assertEqual(diff['field'], 'book')
        self.assertEqual(diff['reason'], 'empty leaf list')

        del cd[0]['book']
        diff2 = B.compare_digest_chunks(bd, cd)
        self.assertIsNotNone(diff2)
        self.assertEqual(diff2['field'], 'book')
        self.assertEqual(diff2['reason'], 'missing field')

    def test_object_dtype_leaf_refused(self):
        class _Opaque:
            pass
        with self.assertRaisesRegex(ValueError, 'object dtype'):
            B.leaf_digests(dict(bad=_Opaque()))


class TestCheckArgs(unittest.TestCase):
    def test_matching_with_trainer_record_passes(self):
        argv = _sample_argv()
        rec = _sample_record(argv)
        trainer_rec = _sample_record(argv, shard=dict(rank=1, world=4))
        self.assertTrue(B.check_args(rec, argv, trainer_rec))

    def test_matching_with_verified_ruling_passes(self):
        argv = _sample_argv()
        rec = _sample_record(argv)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'ruling.md'
            sha = _write_and_hash(p, 'Launch owner ruling: one-GPU run needs no four-rank record.\n')
            self.assertTrue(B.check_args(rec, argv, trainer_record_ruling=dict(path=str(p), sha256=sha)))

    def test_mandatory_trainer_record_or_ruling_refuses_when_absent_or_both(self):
        argv = _sample_argv()
        rec = _sample_record(argv)
        with self.assertRaisesRegex(ValueError, 'mandatory trainer-record'):
            B.check_args(rec, argv)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'ruling.md'
            sha = _write_and_hash(p, 'ruling text\n')
            with self.assertRaisesRegex(ValueError, 'not both'):
                B.check_args(rec, argv, rec, trainer_record_ruling=dict(path=str(p), sha256=sha))

    def test_no_skipped_collector_kwargs(self):
        argv = _sample_argv(telemetry=True)
        for missing in ('lanes', 'calc_gate', 'skip_dead_actors', 'telemetry',
                        'max_requests', 'rows_per_game', 'layout_counts'):
            rec = _sample_record(argv, drop_kwargs=(missing,))
            with self.assertRaisesRegex(ValueError, f'{missing}.*missing'):
                B.check_args(rec, argv, rec)

    def test_mutated_kwargs_refused(self):
        argv = _sample_argv(telemetry=True)
        trainer_rec = _sample_record(argv)
        for bad_kw in (
            dict(lanes=1024),
            dict(lanes=2048.0),
            dict(lanes=True),
            dict(calc_gate=2),
            dict(calc_gate=None),
            dict(skip_dead_actors=False),
            dict(skip_dead_actors=1),
            dict(telemetry=False),
            dict(chunk_steps=4),
            dict(skip_diagnostics=True),
        ):
            rec = _sample_record(argv, init_overrides=bad_kw)
            with self.assertRaises(ValueError, msg=f'expected refusal for {bad_kw!r}'):
                B.check_args(rec, argv, trainer_rec)

        argv_no_tel = _sample_argv(telemetry=False)
        rec_no_tel = _sample_record(argv_no_tel, drop_kwargs=('telemetry',))
        self.assertTrue(B.check_args(rec_no_tel, argv_no_tel, rec_no_tel))
        rec_bad_tel = _sample_record(argv_no_tel, init_overrides=dict(telemetry=True))
        with self.assertRaisesRegex(ValueError, 'telemetry'):
            B.check_args(rec_bad_tel, argv_no_tel, rec_bad_tel)

    def test_trainer_record_difference_and_missing_collector_helper_refused(self):
        argv = _sample_argv()
        rec = _sample_record(argv)
        for field, bad_val in (
            ('levels', [2048, 256, 128]),
            ('tree_sha256', ['f' * 64]),
            ('init_array_sha256', ['0' * 64, 'b' * 64]),
            ('chunk_steps', 4),
            ('roster', dict(games=4999, groups=65, actors=['actor0'])),
        ):
            trec = _sample_record(argv, **{field: bad_val})
            with self.assertRaisesRegex(ValueError, field):
                B.check_args(rec, argv, trec)

        bad_mod = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, 'check_against_trainer'):
            B.check_args(rec, argv, rec, collector_module=bad_mod)

    def test_allow_out_diff_accepts_only_out_change_and_rejects_any_other(self):
        argv_run = _sample_argv(out_path='attempt-1/trainer_out')
        argv_trainer = _sample_argv(out_path='/out')
        rec = _sample_record(argv_run)
        trec = _sample_record(argv_trainer)
        with self.assertRaises(ValueError):
            B.check_args(rec, argv_run, trec, allow_out_diff=False)
        self.assertTrue(B.check_args(rec, argv_run, trec, allow_out_diff=True))

        # Any other flag difference still fails under allow_out_diff=True.
        trec_other = _sample_record(_sample_argv(out_path='/out', lanes='1024'), init_overrides=dict(lanes=1024))
        with self.assertRaises(ValueError):
            B.check_args(rec, argv_run, trec_other, allow_out_diff=True)

        # Forged argv_sha256 fails.
        trec_forged = dict(trec, argv_sha256='0' * 64)
        with self.assertRaisesRegex(ValueError, 'argv_sha256'):
            B.check_args(rec, argv_run, trec_forged, allow_out_diff=True)

    def test_refill_collector_signature_matches_bridge_constants(self):
        import inspect
        from gpu_engine import v2_collector as V
        sig = inspect.signature(V.RefillCollector.__init__)
        params = list(sig.parameters.values())[1:]   # drop self
        pos = [p.name for p in params if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        kw_only = {p.name for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY}
        self.assertEqual(len(pos), 5)
        self.assertTrue(B.ALLOWED_INIT_KWARGS.issubset(kw_only),
                        f'unexpected kwargs not in RefillCollector.__init__: {B.ALLOWED_INIT_KWARGS - kw_only}')
        self.assertTrue({'emit_frames', 'donate'}.issubset(kw_only))

    def test_ruling_file_digest_and_nonempty_enforced(self):
        argv = _sample_argv()
        rec = _sample_record(argv)
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / 'empty.md'
            empty_sha = _write_and_hash(empty, '   \n')
            with self.assertRaisesRegex(ValueError, 'empty'):
                B.check_args(rec, argv, trainer_record_ruling=dict(path=str(empty), sha256=empty_sha))
            real = Path(tmp) / 'ruling.md'
            _write_and_hash(real, 'approved\n')
            with self.assertRaisesRegex(ValueError, 'sha256 mismatch'):
                B.check_args(rec, argv, trainer_record_ruling=dict(path=str(real), sha256='0' * 64))


from typing import NamedTuple


class _FakeBook(NamedTuple):
    rows: np.ndarray
    ticks: np.ndarray


class _FakeCollector:
    """Minimal synthetic collector that exercises B.readout_run + B.twin end-to-end on CPU."""
    def __init__(self, *args, lanes=2048, emit_frames=False, donate=True,
                 diverge_on_emit_chunk=None, early_stop_on_emit_chunks=None, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.lanes = lanes
        self.emit_frames = emit_frames
        self.donate = donate
        self.chunk_steps = 2
        self.diverge_on_emit_chunk = diverge_on_emit_chunk
        self.early_stop_on_emit_chunks = early_stop_on_emit_chunks
        self.levels = [SimpleNamespace(lanes=4, layout=np.array([2, 2], dtype=np.int32))]
        self.roster = SimpleNamespace(
            counts=np.array([10, 10], dtype=np.int32),
            actor_archives=('actor0',),
            device=np.array([1], dtype=np.int32),
            games=10,
            groups=[0, 1],
        )
        self._step = 0

    def bind_calc(self, params):
        return (True,)

    def row_capacity(self):
        return 64

    def compile(self, params):
        return dict(compile_4=0.01)

    def start(self):
        def _start(_dev):
            lanes = dict(hp=np.array([1.0, 2.0], dtype=np.float32))
            book = _FakeBook(rows=np.int32(0), ticks=np.int32(0))
            return lanes, book
        return _start

    def kernel(self, level):
        def _kern(lanes, book, rows, dev, params):
            c = self._step
            self._step += 1
            hp = np.asarray(lanes['hp'], dtype=np.float32) + np.float32(1.0)
            if self.emit_frames and self.diverge_on_emit_chunk == c:
                hp = hp.copy()
                hp[0] += np.float32(0.5)
            new_lanes = dict(hp=hp)
            new_book = _FakeBook(rows=np.int32(c + 1), ticks=np.int32((c + 1) * 2))
            new_rows = dict(obs=np.asarray(rows['obs'], dtype=np.float32).copy())
            new_rows['obs'][:c + 1] = np.float32(c + 1)
            done = self.emit_frames and self.early_stop_on_emit_chunks is not None and self._step >= self.early_stop_on_emit_chunks
            live = np.array([0, 0] if done else [2, 2], dtype=np.int32)
            cursor = np.array([10, 10] if done else [c + 1, c + 1], dtype=np.int32)
            out = (live, cursor, np.int32(c + 1))
            frames = dict(f=np.array([c], dtype=np.int32)) if self.emit_frames else None
            return new_lanes, new_book, new_rows, out, frames
        return _kern

    def compactor(self, level):
        return lambda lanes: lanes


def _write_fake_collector_module(path: Path, *, mode='clean') -> str:
    code = f"""
import hashlib, json
from tests.test_gpu_engine_a2_trainer_bridge import _FakeCollector

MODE = {mode!r}

def capture(argv):
    args = (None, None, None, None, None)
    kw = dict(
        lanes=1024 if MODE == 'mutate_lanes' else 2048,
        calc_gate=4,
        skip_dead_actors=True,
        telemetry=True,
        max_requests=4096,
        rows_per_game=256,
        layout_counts=[5.0, 5.0],
    )
    inst = _FakeCollector(*args, **kw)
    rec = dict(
        argv=list(argv),
        argv_sha256=hashlib.sha256(json.dumps(list(argv), separators=(',', ':')).encode('utf-8')).hexdigest(),
        shard=dict(rank=0, world=4),
        init_kwargs=dict(kw),
        init_positional=5,
        init_array_sha256=['a' * 64],
        roster=dict(games=10, groups=2, actors=['actor0']),
        levels=[4],
        emit_frames=False,
        donate=True,
        chunk_steps=2,
        tree_sha256=['c' * 64],
    )
    return inst, (args, kw), (dict(w=1),), rec

def check_against_trainer(record, trainer_record):
    for name in sorted(set(record) | set(trainer_record)):
        if name == 'shard':
            continue
        if record.get(name) != trainer_record.get(name):
            raise ValueError(f"differs in {{name!r}}")
    return True
"""
    return _write_and_hash(path, code)


class TestTrainerBridgeJob(unittest.TestCase):
    def _stage_inputs(self, tmp: Path, *, mode='clean'):
        fused_argv = _sample_argv(out_path='/out', telemetry=True)
        argv_path = tmp / 'capture-dev-argv.json'
        argv_sha = _write_and_hash(argv_path, json.dumps(dict(fused_argv=fused_argv, removed=[])))
        col_path = tmp / 'trainer_collector.py'
        col_sha = _write_fake_collector_module(col_path, mode=mode)
        trec = dict(
            argv=list(fused_argv),
            argv_sha256=B.canonical_argv_sha256(fused_argv),
            shard=dict(rank=0, world=4),
            init_kwargs=dict(
                lanes=2048, calc_gate=4, skip_dead_actors=True, telemetry=True,
                max_requests=4096, rows_per_game=256, layout_counts=[5.0, 5.0],
            ),
            init_positional=5,
            init_array_sha256=['a' * 64],
            roster=dict(games=10, groups=2, actors=['actor0']),
            levels=[4],
            emit_frames=False,
            donate=True,
            chunk_steps=2,
            tree_sha256=['c' * 64],
        )
        trec_path = tmp / 'trainer_record.json'
        trec_sha = _write_and_hash(trec_path, json.dumps(trec))
        ruling_path = tmp / 'ruling.md'
        ruling_sha = _write_and_hash(ruling_path, 'Launch owner ruling: one-GPU run needs no four-rank record.\n')
        return dict(
            argv_path=argv_path, argv_sha=argv_sha,
            col_path=col_path, col_sha=col_sha,
            trec_path=trec_path, trec_sha=trec_sha,
            ruling_path=ruling_path, ruling_sha=ruling_sha,
        )

    def test_cli_refuses_missing_wrong_digest_neither_and_both(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = self._stage_inputs(tmp)
            base = [
                '--capture-argv', str(inp['argv_path']),
                '--capture-argv-sha256', inp['argv_sha'],
                '--trainer-collector', str(inp['col_path']),
                '--trainer-collector-sha256', inp['col_sha'],
                '--max-chunks', '2',
                '--hard-end-seconds', '600',
                '--skip-gpu-preflight',
            ]
            # Neither trainer-record nor ruling -> refused (exit 2).
            self.assertEqual(J.run_job(base + ['--out-dir', str(tmp / 'o1')]), 2)
            # Both trainer-record and ruling -> refused (exit 2).
            both = base + [
                '--trainer-record', str(inp['trec_path']), '--trainer-record-sha256', inp['trec_sha'],
                '--trainer-record-ruling', str(inp['ruling_path']), '--trainer-record-ruling-sha256', inp['ruling_sha'],
                '--out-dir', str(tmp / 'o2'),
            ]
            self.assertEqual(J.run_job(both), 2)
            # Wrong capture-argv digest -> refused (exit 2).
            bad_argv = list(base)
            bad_argv[3] = '0' * 64
            self.assertEqual(J.run_job(bad_argv + [
                '--trainer-record', str(inp['trec_path']), '--trainer-record-sha256', inp['trec_sha'],
                '--out-dir', str(tmp / 'o3'),
            ]), 2)
            # Wrong collector digest -> refused (exit 2).
            bad_col = list(base)
            bad_col[7] = '1' * 64
            self.assertEqual(J.run_job(bad_col + [
                '--trainer-record', str(inp['trec_path']), '--trainer-record-sha256', inp['trec_sha'],
                '--out-dir', str(tmp / 'o4'),
            ]), 2)
            # Wrong trainer-record digest -> refused (exit 2).
            self.assertEqual(J.run_job(base + [
                '--trainer-record', str(inp['trec_path']), '--trainer-record-sha256', '2' * 64,
                '--out-dir', str(tmp / 'o5'),
            ]), 2)
            # Missing ruling file -> refused (exit 2).
            self.assertEqual(J.run_job(base + [
                '--trainer-record-ruling', str(tmp / 'nonexistent.md'), '--trainer-record-ruling-sha256', inp['ruling_sha'],
                '--out-dir', str(tmp / 'o6'),
            ]), 2)
            # Non-positive max-chunks -> refused (exit 2).
            bad_mc = list(base)
            bad_mc[9] = '0'
            self.assertEqual(J.run_job(bad_mc + [
                '--trainer-record', str(inp['trec_path']), '--trainer-record-sha256', inp['trec_sha'],
                '--out-dir', str(tmp / 'o7'),
            ]), 2)

    def _run_synthetic_job(self, tmp: Path, out_name: str, *, mode='clean', use_ruling=False,
                           diverge_chunk=None, early_stop_chunks=None):
        inp = self._stage_inputs(tmp, mode=mode)
        out_dir = tmp / out_name
        cli = [
            '--capture-argv', str(inp['argv_path']),
            '--capture-argv-sha256', inp['argv_sha'],
            '--trainer-collector', str(inp['col_path']),
            '--trainer-collector-sha256', inp['col_sha'],
            '--max-chunks', '3',
            '--hard-end-seconds', '600',
            '--probe-levels', '4',
            '--probe-games', '10',
            '--probe-groups', '2',
            '--skip-gpu-preflight',
            '--out-dir', str(out_dir),
        ]
        if use_ruling:
            cli += ['--trainer-record-ruling', str(inp['ruling_path']),
                    '--trainer-record-ruling-sha256', inp['ruling_sha']]
        else:
            cli += ['--trainer-record', str(inp['trec_path']),
                    '--trainer-record-sha256', inp['trec_sha']]

        def _fake_ctor(*args, **kwargs):
            return _FakeCollector(*args, diverge_on_emit_chunk=diverge_chunk,
                                  early_stop_on_emit_chunks=early_stop_chunks, **kwargs)

        fake_v2c = SimpleNamespace(
            RefillCollector=_fake_ctor,
            allocate_rows=lambda cap: dict(obs=np.zeros((cap, 2), dtype=np.float32)),
        )
        import gpu_engine
        with mock.patch.dict('sys.modules', {'gpu_engine.v2_collector': fake_v2c}), \
             mock.patch.object(gpu_engine, 'v2_collector', fake_v2c, create=True):
            code = J.run_job(cli)
        return code, out_dir, inp

    def test_end_to_end_pass_with_trainer_record_and_with_ruling(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            code, out_dir, inp = self._run_synthetic_job(tmp, 'pass_rec', use_ruling=False)
            self.assertEqual(code, 0)
            leg1 = json.loads((out_dir / 'leg1.json').read_text())
            self.assertEqual(leg1['verdict'], 'PASS')
            self.assertEqual(leg1['compared'], 3)
            self.assertIsNone(leg1['first_difference'])
            # Read-only input file unchanged.
            self.assertEqual(_sha256_bytes(inp['argv_path'].read_bytes()), inp['argv_sha'])

            code2, out_dir2, inp2 = self._run_synthetic_job(tmp, 'pass_ruling', use_ruling=True)
            self.assertEqual(code2, 0)
            leg1_2 = json.loads((out_dir2 / 'leg1.json').read_text())
            self.assertEqual(leg1_2['verdict'], 'PASS')
            self.assertEqual(leg1_2['input_digests']['trainer_record_ruling_sha256'], inp2['ruling_sha'])

    def test_end_to_end_negative_mutated_kwarg_refused_before_compile(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            code, out_dir, _ = self._run_synthetic_job(tmp, 'neg_kwarg', mode='mutate_lanes')
            self.assertEqual(code, 6)
            res = json.loads((out_dir / 'result.json').read_text())
            self.assertFalse(res['complete'])
            self.assertTrue(any(f['stage'] == 'check_args' and 'lanes' in f['error'] for f in res['failures']))
            self.assertFalse((out_dir / 'b_compile.json').exists())

    def test_end_to_end_negative_leaf_diff_named_as_chunk_field_leaf(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            code, out_dir, _ = self._run_synthetic_job(tmp, 'neg_leaf', diverge_chunk=1)
            self.assertEqual(code, 6)
            leg1 = json.loads((out_dir / 'leg1.json').read_text())
            self.assertEqual(leg1['verdict'], 'FAIL')
            self.assertEqual(leg1['compared'], 1)
            diff = leg1['first_difference']
            self.assertEqual(diff['chunk'], 1)
            self.assertEqual(diff['field'], 'lanes')
            self.assertEqual(diff['leaf'], "['hp']")

    def test_end_to_end_negative_chunk_count_mismatch_not_truncated(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            code, out_dir, _ = self._run_synthetic_job(tmp, 'neg_count', early_stop_chunks=2)
            self.assertEqual(code, 6)
            leg1 = json.loads((out_dir / 'leg1.json').read_text())
            self.assertEqual(leg1['verdict'], 'FAIL')
            self.assertEqual(leg1['chunks_b'], 3)
            self.assertEqual(leg1['chunks_c'], 2)
            self.assertEqual(leg1['first_difference']['reason'], 'chunk count differs')


if __name__ == '__main__':
    unittest.main()
