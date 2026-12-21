"""Next-run recipe item 2 (2026-12-02): cap as tie and loop telemetry (the low-temperature lanes were dropped).

Collector tests reuse the inert row-local seams of test_gpu_engine_v2_collector (fake encoder, actor and
transition; real sampling keys, refill, compaction, finalize and GAE). Loss tests reuse the tiny v5 fixtures.
CPU only (CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu).
"""
from types import SimpleNamespace as NS
import unittest

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import v2_collector as v2
from pokezero.v5_loss import V5LossConfig
from tests.test_gpu_engine_v2_collector import CHUNK, MAX_REQUESTS, admitted_tables, declaration, params_for, seams
from gpu_engine.v5_device_rollout import CAPPED, COMPLETE, REFUSED


def collect(blocks, labels, config, *, lanes, emit_frames=False, finalize_options=None, **options):
    roster = v2.roster_from_blocks(blocks)
    collector = v2.RefillCollector(*admitted_tables(), config, labels, roster,
        lanes=lanes, max_requests=MAX_REQUESTS, chunk_steps=CHUNK, rows_per_game=8, emit_frames=emit_frames, **options)
    result = collector.run(params_for(roster.actor_archives))
    store = v2.finalize(result, loss_config=V5LossConfig(), **(finalize_options or {}))
    return roster, result, store


def by_key(store):
    """Host arrays of a row store keyed by (stream, frame, owner)."""
    arrays = store.to_numpy()
    keys = [tuple(map(int, k)) for k in store.keys()]
    return {key: {name: value[i] for name, value in arrays.items()} for i, key in enumerate(keys)}


def fake_logits(numeric, actor=0):
    """The seam actor's logits (tests/test_gpu_engine_v2_collector.forward) from a row's numeric features."""
    x = np.asarray(numeric, np.float32)[..., 0, 0, :4]
    turn, hp, side = x[..., 0], x[..., 1], x[..., 3]
    return np.stack([((turn * (k + 1) + hp * 3 + actor * 7 + side * 5 + k * k) % 11) / 4 for k in range(9)],
                    axis=-1).astype(np.float32)



class Item2CollectorTests(unittest.TestCase):
    def test_flags_off_and_telemetry_on_leave_every_row_and_disposition_unchanged(self):
        blocks, labels, config, _ = declaration()
        with seams():
            _, base_result, base = collect(blocks, labels, config, lanes=4)
            _, result, store = collect(blocks, labels, config, lanes=4, telemetry=True)
            _, _, explicit = collect(blocks, labels, config, lanes=4, telemetry=False,
                                     finalize_options=dict(cap_as_tie=False))
        self.assertIsNone(base_result.book.loops)
        self.assertIsNotNone(result.book.loops)
        for other in (store, explicit):
            self.assertEqual(sorted(other.arrays), sorted(base.arrays))
            ours, theirs = other.to_numpy(), base.to_numpy()
            for name in theirs:
                with self.subTest(field=name):
                    np.testing.assert_array_equal(ours[name], theirs[name])
            self.assertEqual(other.stats['dispositions'], base.stats['dispositions'])
        np.testing.assert_array_equal(np.asarray(result.book.status), np.asarray(base_result.book.status))
        np.testing.assert_array_equal(np.asarray(result.book.terminal_frame), np.asarray(base_result.book.terminal_frame))

    def test_cap_as_tie_makes_capped_rows_eligible_with_terminal_outcome_zero(self):
        blocks, labels, config, _ = declaration()
        with seams():
            roster, result, base = collect(blocks, labels, config, lanes=4)
        tie = v2.finalize(result, loss_config=V5LossConfig(), cap_as_tie=True)
        a, b = base.to_numpy(), tie.to_numpy()
        status = a['terminal_status']
        capped, complete, refused = status == CAPPED, status == COMPLETE, status == REFUSED
        self.assertTrue(capped.any() and complete.any() and refused.any())
        self.assertFalse(a['ppo_advantage_mask'][capped].any())
        eligible_capped = capped & b['ppo_advantage_mask']
        self.assertTrue(eligible_capped.any())
        self.assertTrue(np.array_equal(b['ppo_value_target_mask'], b['ppo_advantage_mask']))
        self.assertFalse(b['ppo_advantage_mask'][refused].any())
        for name in a:
            if name in ('ppo_advantages', 'ppo_advantage_mask', 'ppo_value_targets', 'ppo_value_target_mask'):
                np.testing.assert_array_equal(b[name][~capped], a[name][~capped], err_msg=name)
            else:
                np.testing.assert_array_equal(b[name], a[name], err_msg=name)
        self.assertEqual(tie.stats['capped_eligible_rows'], int(eligible_capped.sum()))
        # Advantages and value targets of the capped trajectories: GAE with a zero terminal reward at the last row.
        rows = np.flatnonzero(eligible_capped)
        trajectory = a['games'][rows].astype(np.int64) * 2 + a['owners'][rows]
        _, compact = np.unique(trajectory, return_inverse=True)
        frames = a['frames'][rows]
        position = np.asarray([np.sum((trajectory == t) & (frames < f)) for t, f in zip(trajectory, frames)])
        advantage, target = v2.trajectory_gae(a['value_estimates'][rows], compact, position,
                                              np.zeros(compact.max() + 1, np.float32), discount=1.,
                                              policy_lambda=V5LossConfig().policy_lambda,
                                              value_lambda=V5LossConfig().value_lambda)
        np.testing.assert_array_equal(b['ppo_advantages'][rows], advantage)
        np.testing.assert_array_equal(b['ppo_value_targets'][rows], target)

    def test_loop_telemetry_matches_a_host_recount_of_every_lane_step(self):
        blocks, labels, config, _ = declaration()
        # Game 0's side 1 has no PP left: every move it dispatches is Struggle.
        carry, bank, seed = blocks[0]
        state = carry.state._replace(pp=carry.state.pp.at[0, 1].set(0))
        blocks = [(carry._replace(state=state), bank, seed), *blocks[1:]]
        with seams():
            roster, result, _ = collect(blocks, labels, config, lanes=4, emit_frames=True, telemetry=True)
        book = jax.device_get(result.book.loops)
        stream_index = {int(s): g for g, s in enumerate(roster.streams)}
        steps = {}
        for frames, _ in result.frames:
            requested = np.asarray(frames.requested)
            for t, lane in zip(*np.nonzero(requested.any(-1))):
                game = stream_index[int(frames.streams[t, lane])]
                steps.setdefault(game, []).append((int(frames.frames[t, lane]), requested[t, lane],
                    bool(frames.advanced[t, lane]), np.asarray(frames.legal_action_mask[t, lane]),
                    np.asarray(frames.actions[t, lane]), np.asarray(frames.engine_actions[t, lane]),
                    np.asarray(frames.values[t, lane])))
        drained = np.zeros((roster.games, 2), bool)
        drained[0, 1] = True
        saw_struggle = saw_run = False
        for game, items in steps.items():
            run = np.zeros(2, int); longest = np.zeros(2, int); switches = np.zeros(2, int); voluntary = np.zeros(2, int)
            struggle = np.zeros(2, bool); start = np.zeros(2, np.float32); best = np.zeros(2, np.float32)
            for _, req, advanced, legal, action, engine, value in sorted(items, key=lambda x: x[0]):
                for seat in range(2):
                    acting = req[seat] and advanced
                    vol = acting and legal[seat, :4].any() and legal[seat].sum() >= 2
                    if vol:
                        voluntary[seat] += 1
                        if action[seat] >= 4:
                            if run[seat] == 0:
                                start[seat] = value[seat]
                            run[seat] += 1; switches[seat] += 1
                        else:
                            run[seat] = 0
                    if run[seat] > longest[seat]:
                        best[seat] = start[seat]
                    longest[seat] = max(longest[seat], run[seat])
                    struggle[seat] |= acting and engine[seat] < 4 and drained[game, seat]
            with self.subTest(game=game):
                np.testing.assert_array_equal(np.asarray(book.longest[game]), longest)
                np.testing.assert_array_equal(np.asarray(book.switches[game]), switches)
                np.testing.assert_array_equal(np.asarray(book.voluntary[game]), voluntary)
                np.testing.assert_array_equal(np.asarray(book.struggle[game]), struggle)
                np.testing.assert_array_equal(np.asarray(book.longest_value[game]), best)
            saw_struggle |= struggle.any(); saw_run |= (longest >= 2).any()
        self.assertTrue(saw_struggle and saw_run)
        summary = v2.loop_summary(result)
        self.assertEqual(sum(summary[name]['games'] for name in v2.LOOP_CLASSES), roster.games)
        merged = v2.combine_loops([summary, summary])
        self.assertEqual(merged['selfplay']['games'], 2 * summary['selfplay']['games'])
        derived = v2.derive_loops(merged)
        games = derived['selfplay']['games']
        self.assertEqual(derived['selfplay']['capped'], 2 * int((np.asarray(result.book.status) == CAPPED).sum()))
        self.assertEqual(derived['selfplay']['length_p99'],
                         sorted(2 * list(map(int, np.asarray(result.book.terminal_frame))), reverse=True)[
                             games - int(np.ceil(.99 * games))])


class WorldSizeAndPreflightTests(unittest.TestCase):
    def test_complete_checkpoint_loads_at_another_world_size_only_when_allowed(self):
        import os, socket, tempfile
        from pathlib import Path
        import torch
        from _bounded_spawn import spawn_bounded
        from pokezero import v2_trainer as t2
        from test_v2_trainer import _ddp_setup, _ddp_worker, store_of, varied_batch
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]
            spawn_bounded(self, _ddp_worker, (2, port, directory), nprocs=2, describe='two-process gloo DDP ranks')
            path = Path(directory) / 'ddp.pt'
            payload = torch.load(path, weights_only=True)
            self.assertEqual(payload['v2']['world_size'], 2)
            self.assertTrue(payload['v2']['cursor']['complete'])
            with self.assertRaisesRegex(ValueError, 'original world size'):
                t2.load_checkpoint(path, enable_v5=True, expected_self_moves=True)
            runtime = t2.load_checkpoint(path, enable_v5=True, expected_self_moves=True, allow_world_size_change=True)
            self.assertEqual((runtime.world_size, runtime.steps, runtime.rows), (1, 3, 10))
            model, loss, _, _ = _ddp_setup()
            report = t2.Trainer(runtime).train(store_of(varied_batch(rows=10, seed=22), model, loss, store_id='next'))
            self.assertEqual(report['steps'], 3 + len(report['updates']))
            self.assertGreater(len(report['updates']), 0)

    def test_gpu_preflight_refuses_foreign_memory_and_records_the_evidence(self):
        from unittest.mock import patch
        import torch
        from gpu_engine import v2_distributed as d
        ids = ['GPU-00000000-0000-0000-0000-000000000001', 'GPU-00000000-0000-0000-0000-000000000002']

        def fake(used):
            def check_output(argv, **_):
                if argv[1].startswith('--query-gpu'):
                    return '\n'.join(f'{u}, 0000:0{i}:00.0, {i}, 284000, {m}, {284000 - m}'
                                     for i, (u, m) in enumerate(zip(ids + ['GPU-other'], used + [0])))
                return f'{ids[1]}, 4242, python, {used[1]}'
            return check_output
        with patch.object(d.subprocess, 'check_output', fake([600, 900])), \
                patch.object(torch.cuda, 'mem_get_info', lambda i: (280 * 2**30, 284 * 2**30)):
            ok = d.gpu_preflight(ids, 4.)
        self.assertTrue(ok['ok'])
        self.assertEqual(set(ok['gpus']), set(ids))
        with patch.object(d.subprocess, 'check_output', fake([600, 110 * 1024])), \
                patch.object(torch.cuda, 'mem_get_info', lambda i: (170 * 2**30, 284 * 2**30)):
            bad = d.gpu_preflight(ids, 4.)
        self.assertFalse(bad['ok'])
        self.assertAlmostEqual(bad['foreign_gib'], 110.)
        self.assertIn('4242', bad['compute_apps'][0])


class Item2OptionsTests(unittest.TestCase):
    def test_fused_flags_parse_and_guard(self):
        from gpu_engine import v2_fused
        base = ['--out', '/tmp/out', '--reference-run', '/tmp/ref']
        args = v2_fused.parse_args([*base, '--cap-as-tie', '--loop-telemetry'])
        self.assertTrue(args.cap_as_tie and args.loop_telemetry)
        off = v2_fused.parse_args(base)
        self.assertFalse(off.cap_as_tie or off.loop_telemetry)
        for argv in (['--low-temperature', '0.3'], ['--low-temperature-share', '0.1']):   # dropped options
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                v2_fused.parse_args([*base, *argv])


if __name__ == '__main__':
    unittest.main()
