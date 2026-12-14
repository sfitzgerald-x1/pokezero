"""The A2 layout-padding proof (gpu_engine.a2_padding) on the refill collector's fake-dynamics fixture: tiny shapes, CPU.

The fixture's encode/forward/step seams (tests/test_gpu_engine_v2_collector.py) replace the engine step, so nothing here
compiles the engine; the collector's own refill, compaction, chunk scan, row compaction and book are the production code.
"""
import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import jax.numpy as j
import numpy as np

from gpu_engine import a2_padding as P, v2_collector as v2, transition
import tests.test_gpu_engine_v2_collector as V
from tests.test_gpu_engine_v2_collector import seams, declaration, params_for, step as fake_step

MAX_REQUESTS = 14
GAMES = 24
# A longer, long-tailed fake roster than the collector tests' nine games, so every level of an 8/4/2 layout is reached:
# foe HP pools (game length about HP/2 ticks, capped at MAX_REQUESTS) and turn limits (7 poisons the actor: REFUSED).
HP = (5, 9, 3, 30, 7, 4, 11, 6, 8, 2, 14, 21, 17, 5, 26, 3, 12, 9, 33, 4, 19, 7, 24, 10)
LIMIT = (20, 20, 20, 20, 7, 4, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20)


def roster_fixture(opponents=None):
    with patch.object(V, 'HP', HP), patch.object(V, 'LIMIT', LIMIT):
        return declaration(opponents, split=(10, GAMES))


def build(blocks, labels, config, *, lanes, chunk, rows_per_game=8, shrink=2, min_lanes=1, archives=None, groups=None):
    roster = v2.roster_from_blocks(blocks, archives=archives, groups=groups)
    return v2.RefillCollector(NS(struggle=j.array(2, j.int32)), NS(belief=None), config, labels, roster, lanes=lanes,
        max_requests=MAX_REQUESTS, chunk_steps=chunk, shrink_factor=shrink, min_lanes=min_lanes,
        rows_per_game=rows_per_game, emit_frames=True)


def reference_maker(labels, config):
    def make(roster):
        return v2.RefillCollector(NS(struggle=j.array(2, j.int32)), NS(belief=None), config, labels, roster, lanes=1,
            max_requests=MAX_REQUESTS, chunk_steps=1, shrink_factor=2, min_lanes=1,
            rows_per_game=2 * MAX_REQUESTS + 8, emit_frames=True)
    return make


class PaddingProofTests(unittest.TestCase):
    def proof(self, *, lanes=8, chunk=3, rows_per_game=1, shrink=2, min_lanes=2, opponents=None, extra=(), **options):
        blocks, labels, config, _ = roster_fixture(opponents)
        with seams(), ExitStack() as stack:
            for target, name, value in extra:
                stack.enter_context(patch.object(target, name, value))
            make = lambda: build(blocks, labels, config, lanes=lanes, chunk=chunk, rows_per_game=rows_per_game,
                                 shrink=shrink, min_lanes=min_lanes)
            collector = make()
            params = params_for(collector.roster.actor_archives)
            fixed = [int(collector.roster.streams[0])]
            result = P.padding_proof(collector, reference_maker(labels, config), params, fixed_streams=fixed,
                                     make_batched=make, **options)
        return json.loads(json.dumps(result, default=lambda x: np.asarray(x).tolist())), collector

    def test_registered_class_list(self):
        document = P.load_classes()
        ids = [c['id'] for c in document['classes']]
        self.assertEqual(len(ids), len(set(ids)))
        for c in document['classes']:
            self.assertIn(c['status'], ('registered', 'void'))
            for key in ('dimension', 'what', 'required_when', 'exercised_by'):
                self.assertIn(key, c)
            if c['status'] == 'void':
                self.assertTrue(c.get('note'))
        trainer = dict(levels=[2048, 512, 128], chunk_steps=8, games=4000, group_games=[4000], max_requests=4096,
                       rows_per_game=128)
        required = P.required_classes(document, trainer)
        for name in ('LEVEL_0', 'LEVEL_2', 'REFILL_MID_CHUNK', 'REFILL_AT_CHUNK_END', 'SPANS_COMPACTION_0',
                     'SPANS_COMPACTION_1', 'RETIRE_TAIL', 'ROW_SEGMENT_SPLIT', 'GAME_END_MID_CHUNK', 'RUN_END_REMAINDER'):
            self.assertIn(name, required)
        for name in ('LEVEL_3', 'SPANS_COMPACTION_2', 'START_EMPTY_LANES', 'MULTI_GROUP', 'CAT_SOURCE_SPECIES'):
            self.assertNotIn(name, required)
        witness = dict(trainer, games=600, group_games=[600])
        self.assertIn('START_EMPTY_LANES', P.required_classes(document, witness))
        self.assertNotIn('REFILL_MID_CHUNK', P.required_classes(document, witness))

    def test_drive_is_the_collectors_run(self):
        blocks, labels, config, _ = roster_fixture()
        with seams():
            a = build(blocks, labels, config, lanes=8, chunk=3, rows_per_game=1, min_lanes=2)
            params = params_for(a.roster.actor_archives)
            trace = P.drive(a, params)
            result = build(blocks, labels, config, lanes=8, chunk=3, rows_per_game=1, min_lanes=2).run(params)
        self.assertEqual(len(trace.segments), result.stats['row_segments'])
        for got, (rows, count) in zip(trace.segments, result.segments):
            np.testing.assert_array_equal(got.heavy_rows, np.arange(count))   # keep=None: every row in full
            for name in v2.Rows._fields:
                value = got.light[name] if name in P.LIGHT_ROWS else got.heavy[name]
                np.testing.assert_array_equal(np.asarray(value), np.asarray(getattr(rows, name))[:count])
        self.assertEqual(len(trace.chunks), len(result.frames))
        for chunk, (frames, level) in zip(trace.chunks, result.frames):
            self.assertEqual(chunk.level, level)
            np.testing.assert_array_equal(chunk.heavy_lanes, np.arange(chunk.lanes))
            for name, value in frames._asdict().items():
                if value is not None:
                    mine = chunk.frames[name] if name in P.LIGHT_FRAMES else chunk.heavy[name]
                    np.testing.assert_array_equal(np.asarray(mine), np.asarray(value))
        np.testing.assert_array_equal(np.asarray(trace.book.status), np.asarray(result.book.status))

    def test_proof_passes_and_covers_every_required_class(self):
        result, collector = self.proof()
        ok, summary = P.verdict(result, P.load_classes())
        if 'HELD_OUT' in os.environ:
            Path(os.environ['HELD_OUT'], 'fixture_result.json').write_text(json.dumps(result, indent=1))
            Path(os.environ['HELD_OUT'], 'fixture_verdict.json').write_text(json.dumps(summary, indent=1))
        self.assertTrue(ok, json.dumps(dict(summary, diffs=result['diffs']), indent=1)[:6000])
        self.assertEqual(result['levels'], [8, 4, 2])
        for name in ('REFILL_MID_CHUNK', 'REFILL_AT_CHUNK_END', 'SPANS_COMPACTION_0', 'SPANS_COMPACTION_1',
                     'RETIRE_TAIL', 'ROW_SEGMENT_SPLIT', 'GAME_END_MID_CHUNK', 'RUN_END_REMAINDER', 'LANE_LAST'):
            self.assertIn(name, summary['classes'])
            self.assertTrue(summary['classes'][name]['passed'], name)
        self.assertGreater(result['counts']['lane_steps'], 0)
        self.assertGreater(result['counts']['rows'], 0)
        self.assertGreater(result['counts']['carries_running'], 0)
        self.assertGreater(result['counts']['carries_retired'], 0)
        self.assertTrue(result['perturbation']['edits'])
        self.assertTrue(result['mutation']['inertness_violations'])

    def test_kept_subset_compares_the_same_and_keeps_light_fields_for_every_lane(self):
        blocks, labels, config, _ = roster_fixture()
        streams = [int(s) for _, bank, _ in blocks for s in bank.streams]
        kept = set(streams[::3])
        with seams():
            make = lambda: build(blocks, labels, config, lanes=8, chunk=3, rows_per_game=1, min_lanes=2)
            collector = make()
            params = params_for(collector.roster.actor_archives)
            full = P.drive(make(), params)
            part = P.drive(make(), params, keep=lambda s: s in kept)
            result = P.padding_proof(collector, reference_maker(labels, config), params, fixed_streams=[streams[0]],
                                     make_batched=make, keep=lambda s: s in kept)
        sf, wf, _, lf = P.lane_steps(full)
        sp, wp, _, lp = P.lane_steps(part)
        self.assertEqual(set(wf), set(wp))
        self.assertEqual({k[0] for k in sp}, kept & {k[0] for k in sf})
        for key, value in sp.items():
            for name, x in value.items():
                np.testing.assert_array_equal(x, sf[key][name])
        self.assertEqual(P.rows_by_key(full)[3], P.rows_by_key(part)[3])
        self.assertTrue(set(result['compared_streams']) <= kept)
        self.assertEqual(P.inertness(part), [])

    def test_groups_and_start_empty_lanes(self):
        # Self-play and historical pairings (several groups) on more lanes than games: start-empty lanes.
        result, _ = self.proof(lanes=32, chunk=3, shrink=4, opponents=(0, 1, 2, 0, 1, 1, 0, 2, 0) * 3)
        ok, summary = P.verdict(result, P.load_classes())
        self.assertTrue(ok, json.dumps(dict(summary, levels=result['levels'], hit={k: len(v) for k, v in result['classes_hit'].items()}, diffs=result['diffs']), indent=1)[:6000])
        for name in ('MULTI_GROUP', 'START_EMPTY_LANES', 'EMPTY_LANES_LEVEL_0'):
            self.assertTrue(summary['classes'][name]['passed'], name)

    def test_a_lane_dependent_program_fails_the_comparison(self):
        def lane_step(state, actions, table, public, *, belief_tables):
            out = fake_step(state, actions, table, public, belief_tables=belief_tables)
            after = out.step.state
            b = after.hp.shape[0]
            bump = ((j.arange(b) == 1) & ~after.done).astype(after.hp.dtype)   # lane 1 only: absent at lanes=1
            after = after._replace(hp=after.hp.at[:, 0, 1].add(-bump))
            return out._replace(step=out.step._replace(state=after))
        result, _ = self.proof(extra=((transition, 'step_with_public', lane_step),), perturb=False, mutation=False)
        ok, summary = P.verdict(result, P.load_classes())
        self.assertFalse(ok)
        self.assertTrue(any(result['diff_counts'].values()))
        self.assertTrue(any('differing' in p for p in summary['problems']))

    def test_padding_contents_leaking_into_live_lanes_fail_the_perturbation(self):
        def leaky(state, actions, table, public, *, belief_tables):
            out = fake_step(state, actions, table, public, belief_tables=belief_tables)
            after = out.step.state
            leak = (j.sum(state.level[:, 1, 3]) % 2).astype(after.hp.dtype)   # every lane, padded ones included
            after = after._replace(hp=after.hp.at[:, 0, 2].add(-leak))
            return out._replace(step=out.step._replace(state=after))
        result, _ = self.proof(extra=((transition, 'step_with_public', leaky),), mutation=False)
        self.assertFalse(result['perturbation']['outputs_equal_unperturbed'])
        ok, summary = P.verdict(result, P.load_classes())
        self.assertFalse(ok)
        self.assertTrue(any(p.startswith('perturbation') for p in summary['problems']))

    def test_an_empty_lane_made_live_is_caught(self):
        blocks, labels, config, _ = roster_fixture()
        with seams():
            collector = build(blocks, labels, config, lanes=8, chunk=3, min_lanes=2)
            params = params_for(collector.roster.actor_archives)
            clean = P.drive(collector, params)
            mutated = P.drive(build(blocks, labels, config, lanes=8, chunk=3, min_lanes=2), params,
                              mutate=P.make_empty_lane_live(0))
            # More lanes than games: the mutated lane was never assigned (stream 0) at the first chunk.
            never = P.drive(build(blocks, labels, config, lanes=32, chunk=3, min_lanes=2), params,
                            mutate=P.make_empty_lane_live(0))
        self.assertEqual(P.inertness(clean), [])
        # A retired lane made live replays its old game's carry under roster game 0.
        self.assertTrue(mutated.mutations)
        rules = {v['rule'] for v in P.inertness(mutated)}
        self.assertIn('stream_game_mismatch', rules)
        self.assertIn('lane_step_after_terminal', rules)
        self.assertEqual(never.mutations[0]['chunk'], 0)
        self.assertIn('requested_lane_without_game', {v['rule'] for v in P.inertness(never)})

    def test_scripted_replay_reproduces_the_recorded_inputs_in_a_batched_layout(self):
        from typing import NamedTuple
        from gpu_engine.observation_parity_gate import forced_actor

        class Tape(NamedTuple):
            draws: object   # [B, 2]

        def chance_step(state, actions, table, public, *, belief_tables, chance_inputs=None):
            out = fake_step(state, actions, table, public, belief_tables=belief_tables)
            after = out.step.state
            if chance_inputs is not None:   # the tape moves our side's second mon: visible in carry and book
                live = ~state.done
                after = after._replace(hp=after.hp.at[:, 0, 1].add(-(chance_inputs.draws[:, 0] % 3) * live))
            return out._replace(step=out.step._replace(state=after))

        blocks, labels, config, _ = roster_fixture()
        rng = np.random.default_rng(5)
        streams = [int(s) for _, bank, _ in blocks for s in bank.streams]
        entries = {(s, f): (rng.integers(0, 9, 2), Tape(j.asarray(rng.integers(0, 50, (1, 2)), j.int32)))
                   for s in streams for f in range(MAX_REQUESTS + 1)}
        table = P.script_table(entries)
        Scripted = P.scripted_collector_class()

        def make_batched():
            roster = v2.roster_from_blocks(blocks)
            c = Scripted(NS(struggle=j.array(2, j.int32)), NS(belief=None), config, labels, roster, lanes=8,
                         max_requests=MAX_REQUESTS, chunk_steps=3, shrink_factor=2, min_lanes=2, rows_per_game=1,
                         emit_frames=True)
            c.calc_shared = tuple(True for _ in c.levels)
            return c

        def make_reference(roster):
            c = Scripted(NS(struggle=j.array(2, j.int32)), NS(belief=None), config, labels, roster, lanes=1,
                         max_requests=MAX_REQUESTS, chunk_steps=1, shrink_factor=2, min_lanes=1,
                         rows_per_game=2 * MAX_REQUESTS + 8, emit_frames=True)
            c.calc_shared = (True,)
            return c

        with seams(), patch.object(transition, 'step_with_public', chance_step), forced_actor():
            collector = make_batched()
            params = ({'a2_script': table},) + tuple({} for _ in collector.roster.actor_archives[1:])
            result = P.padding_proof(collector, make_reference, params, fixed_streams=streams[:2],
                                     make_batched=make_batched)
            trace = P.drive(make_batched(), params)
        result = json.loads(json.dumps(result, default=lambda x: np.asarray(x).tolist()))
        ok, summary = P.verdict(result, P.load_classes())
        self.assertTrue(ok, json.dumps(dict(summary, diffs=result['diffs']), indent=1)[:6000])
        steps, *_ = P.lane_steps(trace)
        self.assertGreater(len(steps), 20)
        for key, value in steps.items():   # every policy action is the scripted one (the fixture's mask is all legal)
            np.testing.assert_array_equal(value['actions'], entries[key][0], err_msg=str(key))

    def test_lane_recorder_passes_through_and_keys_inputs_by_replay_stream(self):
        calls = []

        class FakeLane:
            def __init__(self):
                self.frames = 0

            @property
            def carry(self):
                return NS(frames=np.asarray([self.frames], np.int32))

            def start(self, initialized, truth, *, stream_id, sampling_seed=1):
                calls.append(('start', stream_id, sampling_seed))
                self.frames = 0
                return 'carry'

            def step(self, policy_actions, chance=None):
                calls.append(('step', tuple(np.asarray(policy_actions).reshape(-1)), chance))
                self.frames += 1
                return 'lane-step'

        recorder = P.LaneRecorder()
        lane = recorder.attach(FakeLane())
        for case in range(2):
            recorder.case_name = f'w/{case}'
            self.assertEqual(lane.start('init', 'truth', stream_id=1, sampling_seed=7), 'carry')
            for k in range(3):
                self.assertEqual(lane.step(np.asarray([[k, case]]), chance=f'tape{case}{k}'), 'lane-step')
        self.assertEqual(calls[0], ('start', 1, 7))          # the runner's own call is unchanged
        self.assertEqual([c[1] for c in recorder.cases], [1000, 1001])
        self.assertEqual([c[0] for c in recorder.cases], ['w/0', 'w/1'])
        self.assertEqual(sorted(recorder.inputs), [(s, f) for s in (1000, 1001) for f in range(3)])
        actions, chance = recorder.inputs[(1001, 2)]
        np.testing.assert_array_equal(actions, [2, 1])
        self.assertEqual(chance, 'tape12')

    def test_verdict_counts_against_the_registered_list(self):
        result, _ = self.proof(perturb=False, mutation=False)
        document = P.load_classes()
        self.assertFalse(P.verdict(result, document)[0])     # perturbation and mutation absent
        result, _ = self.proof()
        self.assertTrue(P.verdict(result, document)[0])
        missing = json.loads(json.dumps(result))
        missing['classes_hit'].pop('REFILL_MID_CHUNK')
        ok, summary = P.verdict(missing, document)
        self.assertFalse(ok)
        self.assertIn('class REFILL_MID_CHUNK', ' '.join(summary['problems']))
        with tempfile.TemporaryDirectory() as folder:
            good, bad = Path(folder, 'good.json'), Path(folder, 'bad.json')
            good.write_text(json.dumps(result))
            bad.write_text(json.dumps(missing))
            self.assertEqual(P.main(['--result', str(good)]), 0)
            self.assertEqual(P.main(['--result', str(bad)]), 1)


if __name__ == '__main__':
    unittest.main()
