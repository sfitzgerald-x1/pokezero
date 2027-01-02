"""Global masked-loss equivalence, row accounting, and distributed resume.

CPU/gloo controls deliberately use dropout zero for a rank-count comparison;
independent rank dropout streams are checked separately by exact same-rank
resume. The actual NCCL/collector gates remain required on allocated GPUs.
"""
from dataclasses import replace
import atexit
import datetime
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pokezero import checkpoint_self_moves as encoding, v2_distributed as vd, v2_trainer as v2, v5_training as v5
from pokezero.v2_lr_start import LRStart, scaled_peak_rate
import test_v2_trainer as fixture
from _bounded_spawn import _rank_entry

try:
    import torch
except ImportError:
    torch = None


def example(dropout=0.):
    model, loss, train = fixture.configurations(batch_size=8, epochs=2, dropout=dropout)
    # Nonuniform masks/weights are essential: averaging rank-local losses
    # would otherwise accidentally look like the correct global reduction.
    batch = fixture.varied_batch(rows=23, seed=93)
    store = fixture.store_of(batch, model, loss, segments=(5, 11, 7), store_id='fixed')
    keys = np.column_stack([np.arange(100, 123), np.zeros(23, dtype=int), np.arange(23) % 2])
    batches = [list(range(100, 105)), list(range(105, 116)), list(range(116, 123))]
    return model, loss, train, store, keys, batches


# Bound on the wait for every spawned rank to exit. The whole module took 19 s alone on hosted runners (GitHub run
# 50677050232). The bound is twice gloo's 90 s collective timeout (rank_test's init_process_group), so a collective
# stall inside the body still surfaces first as gloo's own error.
RANK_EXIT_SECONDS = 180


def rank_test(rank, world, directory, dropout, lr_start=None):
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    atexit.register((Path(directory) / f'rank{rank}.atexit').touch)
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + str(Path(directory) / 'rendezvous'),
        rank=rank, world_size=world, timeout=datetime.timedelta(seconds=90))
    try:
        model, loss, train, full, keys, batches = example(dropout)
        selected = np.flatnonzero(np.arange(full.rows) % world == rank)
        local = v2.row_store({**{k: t[selected] for k, t in full.tensors.items()}, **full.bindings,
            'terminal_status': tuple(full.terminal_status[i] for i in selected)}, model, loss, store_id='fixed')
        window = None
        if lr_start is not None:
            train = replace(train, learning_rate=scaled_peak_rate(train.batch_size, lr_start.scaling))
            window = v5.DeclaredGameWindow(0, 23, 46)
        config = v2.V2Config(mode='eager', optimizer='single', distributed_rows=True, check_interval=3,
                             lr_start=lr_start)
        runtime = v2.create(model, loss, train, config, enable_v5=True, process_group=dist.group.WORLD)
        store = vd.distribute_store(local, keys[selected], batches, runtime)
        trainer = vd.DistributedTrainer(runtime)
        prefix = trainer.train(store, window=window, max_updates=3)
        checkpoint = Path(directory) / 'resume.pt'
        receipt = [v2.save_checkpoint(checkpoint, runtime)]
        dist.broadcast_object_list(receipt, src=0, group=dist.group.WORLD)
        binding = dict(expected_self_moves=False, expected_checkpoint_sha256=receipt[0]['sha256'],
                       off_provenance=encoding.off_from_receipt(receipt[0]['encoding_receipt']))
        suffix = trainer.train(store, window=window)
        expected = {k: t.clone() for k, t in runtime.model.state_dict().items()}
        resumed = v2.load_checkpoint(checkpoint, enable_v5=True, process_group=dist.group.WORLD, **binding)
        again = vd.DistributedTrainer(resumed).train(store, window=window)
        for k, t in resumed.model.state_dict().items():
            if not torch.equal(t, expected[k]):
                raise AssertionError('same-rank resume differs: ' + k)
        if again['updates'] != suffix['updates']:
            raise AssertionError('resume metrics/cursor differ')
        if lr_start is not None:
            assertions = unittest.TestCase()
            fixture.fixture.assert_tree_equal(assertions, runtime.rng, resumed.rng)
            fixture.fixture.assert_tree_equal(assertions, runtime.optimizer.state_dict(), resumed.optimizer.state_dict())
            assertions.assertEqual(again['lr_start'], suffix['lr_start'])
            assertions.assertEqual(runtime.cursor, resumed.cursor)
        try:
            v2.load_checkpoint(checkpoint, enable_v5=True, v2_config=v2.V2Config(lr_start=lr_start),
                               process_group=dist.group.WORLD,
                               **binding)
        except ValueError as exc:
            if 'semantics' not in str(exc):
                raise
        else:
            raise AssertionError('legacy loss semantics accepted a distributed checkpoint')
        if rank == 0:
            torch.save(dict(state=expected, updates=prefix['updates'] + suffix['updates'],
                steps=runtime.steps, rows=runtime.rows, counts=store.distributed_layout.counts,
                outputs=fixture.eval_outputs(runtime.model, full.tensors)), Path(directory) / 'result.pt')
        (Path(directory) / f'rank{rank}.body-done').touch()
    finally:
        dist.destroy_process_group()
        (Path(directory) / f'rank{rank}.destroyed').touch()


RANK_MARKERS = ('body-done', 'destroyed', 'atexit')


def join_ranks_bounded(test, context, directory, world, seconds):
    """Join spawned ranks for at most `seconds`; on the deadline dump, kill and FAIL by name.

    torch's ProcessContext.join still raises when a rank exits with an error or a nonzero status. A rank still alive at
    the deadline gets SIGUSR1 (its faulthandler dumps every Python thread to the inherited stderr), is killed, and the
    test fails naming the live ranks and, for every rank, which exit markers it wrote. Never caught, never retried."""
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if context.join(timeout=min(5, remaining)):
            return
    if context.join(timeout=0):
        return
    alive = [index for index, process in enumerate(context.processes) if process.is_alive()]
    for index in alive:
        try:
            os.kill(context.processes[index].pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass
    time.sleep(2)
    for index in alive:
        context.processes[index].kill()
        context.processes[index].join(10)
    markers = ' '.join(
        f'rank{rank}=[' + ','.join(m for m in RANK_MARKERS if (Path(directory) / f'rank{rank}.{m}').exists()) + ']'
        for rank in range(world))
    names = ', '.join(f'rank {index}' for index in alive) or 'no live rank'
    test.fail(f'world {world}: {names} did not exit within {seconds} s; markers: {markers}')


def _rank_never_exits(rank, directory):
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    (Path(directory) / f'rank{rank}.body-done').touch()
    time.sleep(3600)


from _torch_state import torch_state_module_setup

# Restores Torch's thread count, deterministic mode, mkldnn flag and default dtype after this module, and refuses a
# changed inter-op thread count or float32 matmul precision (see _torch_state).
setUpModule = torch_state_module_setup()


class LayoutTests(unittest.TestCase):
    def test_collector_floor_contract_across_parsers(self):
        from gpu_engine import v2_distributed, v2_fused
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

        argv = ['--reference-run', 'ref', '--out', 'out', '--lanes', '512']
        plan = SimpleNamespace(mechanics_revision=ENGINE_MECHANICS_REVISION,
                               train=SimpleNamespace(batch_size=8), iterations=[])
        context = dict(plan=plan, declared={})
        dist = v2_distributed.Distribution(0, 2, None)
        with patch.object(dist, 'gather', side_effect=lambda value: [value, value]):
            dist.bind(context, v2_fused.parse_args(argv))
            legacy = dist.contract
            self.assertNotIn('collector_min_lanes', legacy)
            for parse in (v2_fused.argument_parser().parse_args, v2_fused.parse_args):
                for options in ([], ['--collector-min-lanes', '128']):
                    with self.subTest(parse=parse, options=options):
                        dist.bind(context, parse(argv + options))
                        self.assertEqual(dist.contract, legacy)
                        dist.check_resume(dict(distribution=legacy))
                with self.subTest(parse=parse, floor=32):
                    small = parse([*argv, '--collector-min-lanes', '32'])
                    dist.bind(context, small)
                    self.assertEqual(dist.contract, dict(legacy, collector_min_lanes=32))
                    with self.assertRaisesRegex(ValueError, 'resume'):
                        dist.check_resume(dict(distribution=legacy))
                    with patch.object(dist, 'gather', side_effect=lambda value: [value, legacy]):
                        with self.assertRaisesRegex(ValueError, 'ranks disagree'):
                            dist.bind(context, small)

    def test_constructor_shards_slice_original_blocks_after_rng(self):
        from gpu_engine import v2_fused, v2_collector
        from pokezero import v5_run as runs
        model, _, _ = fixture.configurations()
        games = tuple(runs.Game(i + 1, str(i), i, (2*i, 2*i+1)) for i in range(8))
        batches = (runs.Batch(games[:5], 31, 41), runs.Batch(games[5:], 32, 42))
        plan = SimpleNamespace(model=model, iterations=(batches,), selection_seed=5,
            historical_window=32, historical_fraction=.5)
        context = dict(plan=plan, prepared=SimpleNamespace(source_sha256='a'*64))
        snapshot = runs.Snapshot(-1, 'initial.pt', 'b'*64, 'initial.npz', 'c'*64, 'd'*64)
        called = []
        def constructor(batch):
            called.append(len(batch.games))
            return dict(stream=np.asarray([g.stream_id for g in batch.games]),
                original_position=np.arange(len(batch.games)))
        backend = SimpleNamespace(declaration_sha256='e'*64, _construct=constructor)
        captured = []
        def roster(blocks, **kwargs):
            captured.extend(blocks)
            return SimpleNamespace(device=())
        with patch.object(v2_collector, 'roster_from_blocks', roster):
            v2_fused.construct(context, backend, 0, snapshot, (), {g.stream_id:i for i,g in enumerate(games)}, shard=(4,8))
        self.assertEqual(called, [5, 3])
        self.assertEqual(captured[0][0]['stream'].tolist(), [5])
        self.assertEqual(captured[0][0]['original_position'].tolist(), [4])
        self.assertEqual(captured[1][0]['original_position'].tolist(), [0,1,2])
        self.assertEqual(captured[0][1].streams, (5,))
        self.assertEqual(captured[1][1].streams, (6,7,8))
        for (_, bank, _), indices in zip(captured, (range(4, 5), range(5, 8))):
            assignments = tuple(runs.assignment(plan, games[i], i, snapshot, ()) for i in indices)
            self.assertEqual(bank.assignment_sha256, hashlib.sha256(runs._json(assignments).encode()).hexdigest())

    def test_recipe_packages_preserve_other_controls(self):
        _, _, reference = fixture.configurations(batch_size=512, epochs=5)
        for name, batch, epochs in [('R5', 512, 5), ('R2', 2048, 2), ('R1', 4096, 1)]:
            actual = vd.recipe_train(reference, name)
            self.assertEqual(actual, replace(reference, batch_size=batch, epochs=epochs,
                learning_rate=reference.learning_rate * batch / 512))
        with self.assertRaises(ValueError):
            vd.recipe_train(replace(reference, epochs=2), 'R2')

    def test_shards_cover_global_games_once(self):
        self.assertEqual([vd.shard_bounds(20000, r, 4) for r in range(4)],
            [(0, 5000), (5000, 10000), (10000, 15000), (15000, 20000)])
        with self.assertRaises(ValueError):
            vd.shard_bounds(7, 0, 4)

    def test_canonical_order_preserves_segment_tails(self):
        keys = np.array([[12, 1, 0], [11, 1, 0], [11, 0, 1], [12, 0, 0], [13, 0, 0]])
        layout = vd.canonical_layout(keys, [[11, 12], [13]], 4, 2)
        self.assertEqual(layout.counts, (4, 1))
        self.assertEqual(layout.segments, (2, 2))
        self.assertEqual(layout.destinations.tolist(), [1, 1, 0, 0, 0])
        self.assertEqual(layout.slots.tolist(), [1, 0, 0, 1, 2])
        reordered = vd.canonical_layout(keys[::-1], [[11, 12], [13]], 4, 2)
        self.assertEqual(layout.digest, reordered.digest)

    def test_row_permutation_preserves_blocks_independent_of_input_order_and_world_size(self):
        """Row permutation: seeded stream order within frames."""
        rng = np.random.default_rng(0)
        batches = [list(range(100, 110)), list(range(110, 120)), list(range(120, 123))]
        keys = np.array([[s, f, o] for s in range(100, 123) for f in range(int(rng.integers(1, 9)))
                         for o in (0, 1) if (s + f + o) % 3], dtype=np.int64)
        n = len(keys)
        layout = vd.canonical_layout(keys, batches, 8, 2, permutation=(7, 1750))
        baseline = vd.canonical_layout(keys, batches, 8, 2)
        self.assertEqual(layout.segments, baseline.segments)
        self.assertEqual(layout.counts, baseline.counts)
        batch = layout.slots // layout.local_batch
        # Every row sits in exactly one global batch slot.
        global_slots = batch * 8 + layout.destinations * layout.local_batch + layout.slots % layout.local_batch
        self.assertEqual(sorted(global_slots.tolist()), [8*k+j for k,c in enumerate(layout.counts) for j in range(c)])
        # Same batch membership at any world size and for any input row order.
        one = vd.canonical_layout(keys, batches, 8, 1, permutation=(7, 1750))
        shuffled = rng.permutation(n)
        reordered = vd.canonical_layout(keys[shuffled], batches, 8, 4, permutation=(7, 1750))
        for k in range(len(layout.counts)):
            want = {tuple(r) for r in keys[batch == k]}
            self.assertEqual({tuple(r) for r in keys[(one.slots // one.local_batch) == k]}, want)
            self.assertEqual({tuple(r) for r in keys[shuffled][(reordered.slots // reordered.local_batch) == k]}, want)
        self.assertEqual(layout.digest, reordered.digest)
        # The order differs by seed and by round, and differs from the production order.
        production = vd.canonical_layout(keys, batches, 8, 2)
        self.assertNotEqual(layout.digest, production.digest)
        self.assertNotEqual(layout.digest, vd.canonical_layout(keys, batches, 8, 2, permutation=(8, 1750)).digest)
        self.assertNotEqual(layout.digest, vd.canonical_layout(keys, batches, 8, 2, permutation=(7, 1751)).digest)
        self.assertGreater(len(production.segments), 1)
        # Block tails remain distinct.
        block = np.searchsorted([110, 120], keys[:, 0], side='right')
        mixed = sum(len(set(block[batch == k].tolist())) > 1 for k in range(len(layout.counts)))
        self.assertEqual(mixed, 0)
        for i in range(3):
            frames = keys[np.argsort(global_slots), 1][block[np.argsort(global_slots)] == i]
            self.assertTrue((np.diff(frames) >= 0).all())
        stats = vd.layout_batch_stats(keys, layout)
        self.assertEqual((stats['batches'], stats['segments'], stats['rows_last']),
                         (len(layout.counts), 3, layout.counts[-1]))
        production_stats = vd.layout_batch_stats(keys, production)
        self.assertEqual(production_stats['segments'], 3)
        with self.assertRaises(ValueError):
            vd.canonical_layout(keys, batches, 8, 2, permutation=(-1, 0))

    def test_row_permutation_keys_are_a_pure_function_of_the_address(self):
        keys = np.array([[5, 0, 0], [5, 0, 1], [6, 3, 0]], dtype=np.int64)
        first = vd.row_permutation_keys(keys, 1, 2)
        self.assertEqual(first.dtype, np.uint64)
        self.assertEqual(first.tolist(), vd.row_permutation_keys(keys.copy(), 1, 2).tolist())
        self.assertEqual(vd.row_permutation_keys(keys[::-1], 1, 2).tolist(), first[::-1].tolist())
        self.assertEqual(len(set(first.tolist())), 2)
        self.assertEqual(first[0], first[1])
        self.assertEqual(first[0], vd.row_permutation_keys([[5, 99, 1]], 1, 2)[0])

    def test_seeded_rank_blocks_mix_each_full_batch_without_frame_inversions(self):
        mixture = SimpleNamespace(block_games=5000, formats=range(4),
                                  assign=lambda s: SimpleNamespace(index=s // 5000))
        keys = np.array([(s, f, o) for s in range(20000) for f in range(3) for o in (0, 1)])
        for size, seed in ((2000, 1582026), (2048, 0)):
            chunks = [range(i, min(i + size, 20000)) for i in range(0, 20000, size)]
            permutation = (seed, 2)
            blocks = vd.learner_blocks(chunks, mixture, permutation)
            self.assertEqual(list(map(len, blocks)), list(map(len, chunks)))
            self.assertEqual(sorted(s for block in blocks for s in block), list(range(20000)))
            for block in blocks:
                self.assertEqual(np.bincount(np.asarray(block) // 5000).tolist(), [len(block) // 4] * 4)

            layout = vd.canonical_layout(keys, blocks, 2048, 4, permutation)
            self.assertEqual(len(layout.segments), 10)
            again = vd.learner_blocks(chunks, mixture, permutation)
            self.assertEqual(vd.canonical_layout(keys[::-1], again, 2048, 1, permutation).digest, layout.digest)
            stats = vd._rank_block_stats(keys, layout, mixture, 2048)
            self.assertEqual(stats, dict(full_batches=sum(len(b) * 6 // 2048 for b in blocks),
                                         single_format_full_batches=0, min_formats_per_full_batch=4,
                                         frame_inversions=0))
            step, offset = divmod(layout.slots, 512)
            ordered = keys[np.argsort(step * 2048 + layout.destinations * 512 + offset)]
            cuts = np.cumsum([len(b) * 6 for b in blocks])[:-1]
            for rows in np.split(ordered, cuts):
                self.assertTrue((np.diff(rows[:, 1]) >= 0).all())
                for start in range(0, len(rows) - 2048 + 1, 2048):
                    formats = rows[start:start + 2048, 0] // 5000
                    self.assertTrue((abs(np.bincount(formats, minlength=4) / 2048 - .25) < .08).all())

    def test_rank_block_guards_and_true_source_balance(self):
        chunks = [range(8), range(8, 16), range(16, 19)]
        mixture = SimpleNamespace(block_games=2, assign=lambda s: SimpleNamespace(index=(s // 2) % 2))
        self.assertIs(vd.learner_blocks(chunks, mixture, None), chunks)
        self.assertIs(vd.learner_blocks(chunks, None, (1, 2)), chunks)
        single = chunks[:1]
        self.assertIs(vd.learner_blocks(single, mixture, (1, 2)), single)
        blocks = vd.learner_blocks(chunks, mixture, (1, 2))
        self.assertEqual(list(map(len, blocks)), [8, 8, 3])
        self.assertEqual(sorted(s for block in blocks for s in block), list(range(19)))
        for block in blocks:
            counts = np.bincount([mixture.assign(s).index for s in block], minlength=2)
            self.assertLessEqual(abs(counts[0] - counts[1]), 1)

    def test_resume_rejects_previous_row_permutation_scheme(self):
        from gpu_engine import v2_distributed, v2_fused
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

        dist = v2_distributed.Distribution(0, 1, None)
        plan = SimpleNamespace(mechanics_revision=ENGINE_MECHANICS_REVISION, iterations=[],
                               train=SimpleNamespace(batch_size=2048), set_source_mixture=SimpleNamespace(block_games=5000))
        args = v2_fused.parse_args(['--reference-run', 'ref', '--out', 'out', '--lanes', '512',
                                    '--row-permutation-seed', '7'])
        current = dict(scheme=v2_fused.ROW_PERMUTATION_SCHEME, seed=7)
        dist.bind(dict(plan=plan, declared=dict(row_permutation=current)), args)
        dist.check_resume(dict(distribution=dist.contract))
        old = dict(current, scheme='block-frame-splitmix64(seed,round,stream)-stream-owner')
        with self.assertRaisesRegex(ValueError, 'resume'):
            dist.check_resume(dict(distribution=dict(dist.contract, declared=dict(row_permutation=old))))

    def test_sparse_layout_matches_per_row_reference_and_rejects_duplicates(self):
        batches = [[2**50, 17, 9], [], [3, 2**40], [22]]
        position = {s: (b, i) for b, group in enumerate(batches) for i, s in enumerate(group)}
        keys = np.array([(s, f, o) for s in position if s != 17 for f in (5, 0, 2) for o in (1, 0)],
                        dtype=np.int64)[::-1]
        for permutation in (None, (123, 957)):
            hashes = None if permutation is None else vd.row_permutation_keys(keys, *permutation)

            def address(i):
                s, f, o = keys[i]
                block, row = position[s]
                return (block, f, row, o) if hashes is None else (block, f, hashes[i], s, o)

            order = sorted(range(len(keys)), key=address)
            layout = vd.canonical_layout(keys, batches, 8, 4, permutation)
            self.assertEqual(layout.digest, hashlib.sha256(keys[order].astype('<i8').tobytes()).hexdigest())
            self.assertEqual(layout.counts, (8, 4, 8, 4, 6))
            self.assertEqual(layout.segments, (4, 4, 2))
            step, offset = divmod(layout.slots, 2)
            np.testing.assert_array_equal(np.argsort(step * 8 + layout.destinations * 2 + offset), order)
            pairs = np.unique(np.column_stack((step, keys[:, 0])), axis=0)
            games = np.bincount(pairs[:, 0])
            stats = vd.layout_batch_stats(keys, layout)
            self.assertEqual(stats['games_mean'], games.mean())
            self.assertEqual(stats['games_p10'], np.percentile(games, 10))
            with self.assertRaisesRegex(ValueError, 'duplicate global'):
                vd.canonical_layout(np.concatenate([keys, keys[:1]]), batches, 8, 4, permutation)
            for foreign in (0, 18, 2**51):
                with self.assertRaisesRegex(ValueError, 'outside'):
                    vd.canonical_layout([[foreign, 0, 0]], batches, 8, 4, permutation)

    def test_duplicate_foreign_and_invalid_rows_fail_closed(self):
        for keys in ([[[1, 0, 0], [1, 0, 0]]], [[[2, 0, 0]]], [[[1, -1, 0]]], [[[1, 0, 2]]]):
            with self.assertRaises(ValueError):
                vd.canonical_layout(keys[0], [[1]], 4, 2)
        with self.assertRaises(ValueError):
            vd.canonical_layout([[1, 0, 0]], [[1]], 3, 2)


@unittest.skipIf(torch is None, 'torch required')
class DistributedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_shared_denominators_preserve_collective_bytes(self):
        model, loss, train, store, _, _ = example()
        config = v2.V2Config(mode='eager', optimizer='single', distributed_rows=True)
        runtime = v2.create(model, loss, train, config, enable_v5=True, device='cpu')
        trainer = vd.DistributedTrainer(runtime)
        batch = store.tensors
        w = batch['training_weights']
        active = w > 0
        ppo = batch['ppo_advantage_mask'] & active
        zeros = torch.zeros_like(active)
        hidden = batch['hidden_set_target_mask'] & active[:, None]
        end = batch['pokemon_end_target_mask'] & active[:, None]
        masks = (active, active, ppo, batch.get('search_policy_target_mask', zeros) & active,
                 (batch['ppo_value_target_mask'] | batch.get('search_value_target_mask', zeros)) & active,
                 batch['opponent_semantic_action_target_mask'] & active, hidden, hidden, end, end)
        expected = torch.stack([torch.where(mask, w if mask.ndim == 1 else w[:, None], 0).sum() for mask in masks])
        with patch.object(trainer, '_sum', side_effect=lambda x: x) as reduce, patch.object(v2.Trainer, '_step'):
            trainer._step(batch, store, None)
        self.assertEqual(reduce.call_count, 2)
        actual = reduce.call_args_list[0].args[0][:-2]
        self.assertEqual(actual.numpy().tobytes(), expected.numpy().tobytes())

    def run_ranks(self, world, dropout=0., lr_start=None):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as directory:
            context = mp.spawn(_rank_entry, args=(rank_test, (world, directory, dropout, lr_start)), nprocs=world,
                               join=False)
            join_ranks_bounded(self, context, directory, world, RANK_EXIT_SECONDS)
            return torch.load(Path(directory) / 'result.pt', weights_only=True)

    def test_a_rank_that_never_exits_fails_by_name_within_the_bound(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as directory:
            context = mp.spawn(_rank_never_exits, args=(directory,), nprocs=1, join=False)
            try:
                # Precondition, not part of the bound: wait until the rank has registered its SIGUSR1 handler and
                # written its marker, so a slow spawn on a loaded runner cannot change what the bound reports.
                started = time.monotonic() + 120
                while not (Path(directory) / 'rank0.body-done').exists():
                    if not context.processes[0].is_alive():
                        context.join()
                        self.fail('the never-exiting rank exited before writing its marker')
                    if time.monotonic() > started:
                        self.fail('the never-exiting rank did not start within 120 s')
                    time.sleep(.1)
                with self.assertRaises(self.failureException) as caught:
                    join_ranks_bounded(self, context, directory, 1, 5)
            finally:
                for process in context.processes:
                    if process.is_alive():
                        process.kill()
                        process.join(10)
        self.assertIn('rank 0', str(caught.exception))
        self.assertIn('body-done', str(caught.exception))

    def test_four_ranks_match_original_global_update_and_resume(self):
        model, loss, train, store, _, _ = example()
        runtime = v2.create(model, loss, train, v2.V2Config(mode='eager', optimizer='single'), enable_v5=True)
        reference = v2.Trainer(runtime).train(store)
        result = self.run_ranks(4)
        self.assertEqual(result['steps'], reference['steps'])
        self.assertEqual(result['rows'], 46)
        self.assertEqual(result['counts'], (5, 8, 3, 7))
        for actual, expected in zip(result['updates'], reference['updates']):
            for key in ('loss', 'policy_loss', 'value_loss', 'entropy', 'uniform_kl', 'gradient_norm'):
                self.assertAlmostEqual(actual[key], expected[key], delta=2e-5, msg=key)
            for key in ('optimizer_step', 'learning_rate', 'epoch_step'):
                self.assertEqual(actual[key], expected[key])
        # Adam amplifies roundoff in analytically invariant parameter directions;
        # compare predictions as well as update statistics, not these gauge shifts.
        expected = fixture.eval_outputs(runtime.model, store.tensors)
        for actual, wanted in zip(result['outputs'], expected):
            torch.testing.assert_close(actual, wanted, atol=2e-4, rtol=2e-4)

    def test_one_rank_adapter_matches_original(self):
        model, loss, train, store, _, _ = example()
        runtime = v2.create(model, loss, train, v2.V2Config(mode='eager', optimizer='single'), enable_v5=True)
        reference = v2.Trainer(runtime).train(store)
        result = self.run_ranks(1)
        self.assertEqual(result['steps'], reference['steps'])
        for actual, expected in zip(result['updates'], reference['updates']):
            self.assertAlmostEqual(actual['loss'], expected['loss'], delta=2e-5)

    def test_rank_dropout_streams_resume_exactly(self):
        self.run_ranks(2, dropout=.2)

    def test_four_rank_global_lr_start_resumes_with_rank_local_dropout(self):
        start = LRStart('sqrt', 5)
        result = self.run_ranks(4, dropout=.2, lr_start=start)
        peak = scaled_peak_rate(8, 'sqrt')
        self.assertEqual((result['steps'], result['rows']), (8, 46))
        self.assertEqual([update['learning_rate'] for update in result['updates']],
                         [peak * min(step / 5, 1.) for step in range(1, 9)])


if __name__ == '__main__':
    unittest.main()
