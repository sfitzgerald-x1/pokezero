"""V2-a refill collector against the production fixed-cohort collector.

Inert row-local encoder/actor/transition seams (as in the device rollout
tests); real sampling keys, refusal rules, Frames, training_batch and the
original Torch GAE. No real models, engine turns or games.
"""
from dataclasses import dataclass
from types import SimpleNamespace as NS
import math
import unittest
from unittest.mock import patch

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import request_view, v2_collector as v2, v5_device_rollout as d, transition, engine_device_observation as e, v5_model
from gpu_engine import engine_device_public_hooks as h, benchmark_device_selfplay as sampling
from gpu_engine.state import empty_state
from pokezero.v5_model import TOKEN_ROLES
from pokezero.v5_loss import V5LossConfig
from tests.test_gpu_engine_v5_device_rollout import fixture

@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class StandInEngineTables:
    struggle: object
    combat: object = None


@dataclass(frozen=True, eq=False)
class _StandInFeatures:
    switch_legality: str = 'request'


jax.tree_util.register_dataclass(_StandInFeatures, data_fields=[], meta_fields=['switch_legality'])


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class StandInObservationTables:
    belief: object = None
    features: object = _StandInFeatures()


def admitted_tables():
    """The inert stand-in tables, admitted through the production builder (mechanics_guard.compile_admitted_tables) over
    December metadata and the sets-24c80eef lineage's belief source, its two compilers returning the stand-ins: the
    collectors admit only an ordinarily admitted (engine_tables, observation_tables) pair."""
    from gpu_engine import mechanics_guard
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from test_engine_mechanics_guard import _real_december_sources
    engine, observation = StandInEngineTables(j.array(2, j.int32)), StandInObservationTables()
    metadata = {'source_commit_label': ENGINE_MECHANICS_REVISION, 'mechanics_revision': ENGINE_MECHANICS_REVISION}
    _, compiled_src = _real_december_sources()
    catalog = NS(source=compiled_src, masks=NS(switch_legality='request'))
    with patch.object(transition, 'tables_from_metadata', return_value=engine), \
            patch.object(e, 'compile_tables', return_value=observation):
        return mechanics_guard.compile_admitted_tables(metadata, catalog, context='v2 collector fixture')


MAX_REQUESTS = 6
CHUNK = 4
ARCHIVES = ('2'*64, '3'*64, '6'*64)
# Per-game fake dynamics: foe HP pool, turn limit (tie), initial forced switch.
HP = (5, 9, 3, 30, 7, 4, 11, 6, 8)
LIMIT = (9, 9, 9, 9, 7, 4, 9, 9, 9)   # LIMIT 7 also poisons the actor at turn 2 -> REFUSED


def encode(state, view, tables, *, observer_sides, legal_action_mask):
    b = len(observer_sides)
    numeric = j.zeros((b, 29, 132), j.float32)
    numeric = numeric.at[:, 0, 0].set(state.turn.astype(j.float32)).at[:, 0, 1].set(state.hp[:, 1, 0].astype(j.float32))
    numeric = numeric.at[:, 0, 2].set(state.level[:, 0, 0].astype(j.float32)).at[:, 0, 3].set(observer_sides.astype(j.float32))
    categorical = j.zeros((b, 29, 41), j.int32).at[:, 0, 0].set(state.hp[:, 0, 0] % 7)
    return e.Observation(numeric, categorical, j.broadcast_to(j.array(TOKEN_ROLES, j.int32), (b, 29)),
        j.ones((b, 29), bool), legal_action_mask, j.broadcast_to(j.arange(1, 6, dtype=j.int32), (b, 5)),
        j.zeros(b, j.int32), j.zeros(len(e.ERROR_KINDS), j.int32), j.broadcast_to(j.arange(4, dtype=j.int32), (b, 4)))


def forward(params, inputs, config, *, compute_dtype):
    assert compute_dtype == 'bfloat16'
    x = inputs['numeric_features'][:, 0, 0];n = len(x)
    turn, hp, limit, side = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    a = params['actor'].astype(j.float32)
    logits = j.stack([((turn*(k+1) + hp*3 + a*7 + side*5 + k*k) % 11) / 4 for k in range(9)], axis=-1)
    value = j.clip((hp - turn - a) / 20, -.9, .9)
    value = j.where((limit == 7) & (turn == 2), j.nan, value)
    return v5_model.Output(logits, value, j.zeros((n, 101), j.float32), j.ones(n, bool))


def step(state, actions, table, public, *, belief_tables):
    b = state.done.shape[0];active = ~state.done
    turn = state.turn + active.astype(j.int32)
    hit = j.where(active, actions[:, 0] % 3 + 1, 0)
    foe = j.maximum(state.hp[:, 1, 0] - hit, 0)
    hp = state.hp.at[:, 1, 0].set(foe).at[:, 0, 0].add(-j.where(active, actions[:, 1] % 2, 0))
    knocked = active & (foe <= 0);tied = active & ~knocked & (turn >= state.level[:, 0, 0])
    ended = knocked | tied
    after = state._replace(turn=turn, hp=hp, done=state.done | ended,
        winner=j.where(knocked, 0, j.where(tied, 2, state.winner)), forced_switch=j.zeros_like(state.forced_switch))
    return h.PublicStepResult(transition.StepResult(after, j.zeros(b, bool), j.zeros(b, j.int32)), public)


def action_mask(state, table):
    return j.ones((state.done.shape[0], 2, 9), bool)


def seams():
    from contextlib import ExitStack
    stack = ExitStack()
    for target, name, value in ((e, 'encode', encode), (v5_model, 'forward', forward),
            (transition, 'step_with_public', step), (transition, 'action_mask', action_mask),
            (request_view, 'request_mask', action_mask)):
        stack.enter_context(patch.object(target, name, value))
    return stack


def block(games, streams):
    """One construction block: fresh carry for the given fake game indices."""
    _, _, labels, config, _ = fixture()
    b = len(games);shape = (b, 2, 6)
    s = empty_state(b, seed=17 + games[0])
    hp = np.full(shape, 100, np.int32);hp[:, 1, 0] = [HP[g] for g in games];hp[:, 0, 0] = [40 + g for g in games]
    level = np.full(shape, 80, np.int32);level[:, 0, 0] = [LIMIT[g] for g in games]
    forced = np.zeros((b, 2), bool);forced[[i for i, g in enumerate(games) if g % 4 == 1], 1] = True
    s = s._replace(species=j.broadcast_to(j.array([1, 2], j.int32)[None, :, None], shape), level=j.asarray(level),
        gender=j.ones(shape, j.int32), hp=j.asarray(hp), max_hp=j.full(shape, 100, j.int32),
        moves=j.ones_like(s.moves), pp=j.full_like(s.pp, 10), done=j.zeros(b, bool), forced_switch=j.asarray(forced))
    public = h.initialize(s).trackers
    known = np.ones(shape, bool);known[:, :, 3:] = np.asarray([g % 2 == 0 for g in games])[:, None, None]
    truth = d.ConstructorTruth(j.zeros((b, 2, 6, 64), j.float32).at[..., 0].set(1),
        j.broadcast_to(j.array([0, 1], j.int32)[None, :, None], shape), j.asarray(known))
    return d.initialize((s, public), np.asarray(streams, np.int32), truth=truth), labels, config


def bank(bindings, streams, ordinals, opponents):
    """Original planner adapter: learner seat ordinal%2, opponent archive per game."""
    rows = [dict(stream_id=int(s), learner_side=o % 2, opponent=dict(archive_sha256=ARCHIVES[a]))
        for s, o, a in zip(streams, ordinals, opponents)]
    required = tuple(dict.fromkeys([ARCHIVES[0], *(ARCHIVES[a] for a in opponents)]))
    return d.actor_bank_from_assignments(bindings, required, current_archive=ARCHIVES[0], assignments=rows)


def params_for(archives):
    return tuple({'actor': j.array(ARCHIVES.index(a), j.int32)} for a in archives)


def declaration(opponents=None, split=(4, 9)):
    """Two original blocks with distinct sampling seeds; returns blocks and batches."""
    _, _, labels, config, bindings = fixture()
    bindings = d.Bindings(bindings.category_sha256, bindings.label_vocabulary, bindings.source_sha256,
        (ARCHIVES[0],)*2, (True, True), bindings.declaration_sha256)
    opponents = opponents or (0,)*split[1]
    out = [];seeds = (7, 2**31 + 9)
    for k, (lo, hi) in enumerate(((0, split[0]), split)):
        games = tuple(range(lo, hi));streams = tuple(1000 + 17*g for g in games)
        carry, labels, config = block(games, streams)
        out.append((carry, bank(bindings, streams, games, [opponents[g] for g in games]), seeds[k]))
    return out, labels, config, bindings


def run_original(blocks, labels, config, bindings):
    """Production fixed-cohort collector + training_batch per block, as the backend."""
    from pokezero.v5_loss import v5_batch_to_torch
    torch_rows = [];frames = []
    for carry, actor_bank, seed in blocks:
        collect = d.make_collector(*admitted_tables(), config, labels, bindings,
            sampling_seed=seed, chunk_steps=CHUNK, max_requests=MAX_REQUESTS, actor_bank=actor_bank)
        params = params_for(actor_bank.actor_archives);rolls = []
        for _ in range(math.ceil(MAX_REQUESTS / CHUNK)):
            device = collect(carry, params);carry = device.carry
            host = d.boundary(device._replace(carry=carry._replace(state=None, public=None, truth=None), roots=None))
            rolls.append(host)
            if np.all(host.carry.status != d.RUNNING):break
        streams = actor_bank.streams
        batch = d.training_batch(tuple(rolls), bindings, battle_ids=tuple(f'g{s}' for s in streams), seeds=tuple(range(len(streams))),
            loss_config=V5LossConfig(), actor_bank=actor_bank)
        tensors = v5_batch_to_torch(batch, config, training=True)
        keys = np.asarray([(a['stream'], a['frame'], a['owner']) for a in batch.v5_columns['addresses']])
        torch_rows.append((keys, tensors));frames.append((rolls, actor_bank))
    return torch_rows, frames


def run_v2(blocks, labels, config, *, lanes, rows_per_game=8, **options):
    roster = v2.roster_from_blocks(blocks)
    collector = v2.RefillCollector(*admitted_tables(), config, labels, roster,
        lanes=lanes, max_requests=MAX_REQUESTS, chunk_steps=CHUNK, rows_per_game=rows_per_game, **options)
    result = collector.run(params_for(roster.actor_archives))
    store = v2.finalize(result, loss_config=V5LossConfig())
    return roster, collector, result, store


def sorted_rows(keys, tensors):
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    return keys[order], {name: (value[order] if hasattr(value, 'shape') and value.ndim and len(value) == len(keys)
        else tuple(np.asarray(value, dtype=object)[order]) if name == 'terminal_status' else value) for name, value in tensors.items()}


def live_frames(chunks, *, v2_frames):
    """(stream, frame) -> per-field values for every live lane-step."""
    out = {}
    for frames in chunks:
        req = np.asarray(frames.requested).any(axis=-1)
        for t, lane in zip(*np.nonzero(req)):
            key = (int(frames.streams[t, lane]), int(frames.frames[t, lane]))
            if key in out:raise AssertionError('duplicate live lane-step')
            out[key] = {name: np.asarray(getattr(frames, name)[t, lane]) for name in d.Frames._fields
                if getattr(frames, name) is not None and name not in ('actor_indices',)}
    return out


class SharedKernelTests(unittest.TestCase):
    def test_numeric_lookup_arguments_and_memo_replay(self):
        from gpu_engine import encoder_numeric as en, trace_memo
        tables = en.numeric_tables()

        def ratios(n, d):
            return tuple(en.ratio(n + offset, d, limit=limit, pair=pair)
                         for limit, pair in ((714, False), (714, True), (100, True), (64, False))
                         for offset in (0, 1))

        def bound(n, d, values):
            with en.bind_tables(values):
                return ratios(n, d)

        inputs = (j.array([0, 1, 2, 4, 12], j.int32), j.array([0, 3, 7, 9, 64], j.int32))
        with trace_memo.Session(active=True) as memo:
            lowered = jax.jit(bound).lower(*inputs, tables)
        self.assertGreater(memo.stats()['gpu_engine.encoder_numeric.ratio']['hits'], 0)
        memo.close()
        text = lowered.as_text()
        for table in tables:
            shape = 'tensor<' + 'x'.join(map(str, table.shape)) + 'xf32>'
            self.assertIn(shape, text)
            self.assertFalse(any('stablehlo.constant' in line and shape in line for line in text.splitlines()))
        compiled = lowered.compile()
        optimized = compiled.as_text()
        print('ratio lookup census', len(text), 'StableHLO chars,', len(optimized), 'optimized HLO chars')
        for table in tables:
            shape = 'f32[' + ','.join(map(str, table.shape)) + ']'
            self.assertFalse(any('constant(' in line and shape in line for line in optimized.splitlines()))
        for args in (inputs, (inputs[0], j.array([1, 65, 101, 714, 715], j.int32))):
            for expected, actual in zip(ratios(*args), compiled(*args, tables), strict=True):
                self.assertEqual(np.asarray(expected).tobytes(), np.asarray(actual).tobytes())
        # Both the first call and its replay must read the actual argument.
        changed = tables._replace(ratio_714=j.zeros_like(tables.ratio_714))
        for value in compiled(*inputs, changed)[:2]:
            self.assertFalse(np.asarray(value).any())
        with en.bind_tables(changed):
            with self.assertRaises(RuntimeError), en.bind_tables(tables):
                raise RuntimeError()
            self.assertEqual(float(en.ratio(1, 2)), 0.)
        self.assertEqual(float(en.ratio(1, 2)), .5)

    def test_cache_uses_layout_and_abstract_inputs(self):
        from gpu_engine import mixture_collection as mc
        blocks, labels, config, _ = declaration()
        roster = v2.roster_from_blocks(blocks)
        params = params_for(roster.actor_archives)
        cache = mc.ExecutableCache()
        guards = []
        engine, observation = admitted_tables()
        for i in range(9):
            collector = v2.RefillCollector(engine, observation, config, labels, roster, lanes=2048)
            self.assertEqual([level.lanes for level in collector.levels], [2048, 512, 128])
            def compile_stub(*args, **kwargs):
                collector._exe.update({('kernel', level): object() for level in range(3)})
                return {}
            with patch.object(collector, 'compile', side_effect=compile_stub) as compile_call:
                timing = cache.bind(collector, params, guards.append, None)
                self.assertEqual(compile_call.call_count, int(i == 0))
                self.assertEqual(timing is None, i != 0)
        self.assertEqual((cache.chunk_compilations, len(guards)), (3, 1))
        key = guards[0]
        for lanes, expected in ((2048, [2048, 512, 128, 32]), (512, [512, 128, 32])):
            smaller = v2.RefillCollector(engine, observation, config, labels, roster, lanes=lanes, min_lanes=32)
            self.assertEqual([level.lanes for level in smaller.levels], expected)
            self.assertNotEqual(key, mc._signature(smaller, params))
        for value in (j.zeros(2, j.int32), j.zeros((), j.float32)):
            changed = (dict(params[0], actor=value), *params[1:])
            self.assertNotEqual(key, mc._signature(collector, changed))
        other = v2.RefillCollector(engine, observation, config, labels, roster, lanes=2048, telemetry=True)
        self.assertNotEqual(key, mc._signature(other, params))
        gate = v2.TailCalcGate(32, earlier=4)
        gated = v2.RefillCollector(engine, observation, config, labels, roster, lanes=2048, calc_gate=gate)
        self.assertNotEqual(key, mc._signature(gated, params))
        with patch.object(v2, '_make_tick') as tick:
            for i in range(3):
                gated._tick(i)
            self.assertEqual([call.kwargs['calc_gate'] for call in tick.call_args_list], [4, 4, gate])
        self.assertEqual(v2.calc_rows_cap(256, gate), 32)
        self.assertIsNone(v2.calc_full_above(256, gate))

    def test_padding_keeps_lexical_buckets_and_original_bounds(self):
        from gpu_engine import engine_device_belief as belief, mixture_collection as mc, public_belief_features as features
        ids = j.array([[1, 2, 1, 0]], j.int32)
        small = belief.Tables(*([None] * len(belief.Tables._fields)))._replace(
            item_category=j.array([0, 9, 3]), variant_item=ids, engine_item=ids[0],
            move_category=j.zeros(1), ability_category=j.zeros(1))
        obs = e.Tables(*([None] * len(e.Tables._fields)))._replace(belief=small)
        widths = dict(ability=1, move=1, item=7)
        padded = mc._pad_lexical(v2.FormatTables(None, obs, None), widths).observation.belief
        self.assertEqual(padded.item_category.tolist(), [0, 9, 3, 0, 0, 0, 0])
        def buckets(table):
            first = features._first_occurrences(ids, ids > 0, len(table.item_category))
            return table.item_category[features._buckets(first < ids.shape[-1], 6)]
        np.testing.assert_array_equal(buckets(small), buckets(padded))
        bad = obs._replace(belief=small._replace(engine_item=j.array([3])))
        with self.assertRaisesRegex(ValueError, 'original lookup'):
            mc._pad_lexical(v2.FormatTables(None, bad, None), widths)


class RefillCollectorTests(unittest.TestCase):
    def test_min_lanes_cli(self):
        from gpu_engine import v2_fused
        argv = ['--reference-run', 'ref', '--out', 'out', '--lanes', '512']
        default = v2_fused.parse_args(argv)
        self.assertIsNone(default.v5_calc_tail_rows)
        with self.assertRaises(SystemExit):
            v2_fused.parse_args([*argv, '--v5-calc-tail-rows', '0'])
        self.assertEqual(default.collector_min_lanes, 128)
        self.assertEqual(v2_fused.parse_args([*argv, '--lanes', '4']).collector_min_lanes, 128)
        for invalid in ('0', '-1', '513', '1.5'):
            with self.subTest(invalid=invalid), self.assertRaises(SystemExit):
                v2_fused.parse_args([*argv, '--collector-min-lanes', invalid])
        small = v2_fused.parse_args([*argv, '--collector-min-lanes', '32'])
        self.assertEqual(small.collector_min_lanes, 32)

    def test_distributed_report_keeps_each_rank_tail(self):
        from gpu_engine.v2_distributed import Distribution
        dist = Distribution(0, 2, None)
        dist.games_by_round = [8]
        reports = [dict(iteration=0, games=4, rows=12, snapshot={}, training=dict(steps=1, rows=24),
                        dispositions={}, opponents={}, phase_seconds={}, iteration_seconds=5., steady_seconds=4.,
                        audit=[], games_matching_reference=None, collector_levels=dict(tail_seconds=tail))
                   for tail in (0.1, 2.3)]
        with patch.object(dist, 'gather', return_value=reports):
            combined = dist.reduce_report(reports[0])
        self.assertEqual(combined['collector_levels']['ranks'], [r['collector_levels'] for r in reports])

    def test_smaller_tail_preserves_row_bytes_and_reports_levels(self):
        from gpu_engine import v2_fused
        blocks, labels, config, _ = declaration()
        with seams():
            _, _, _, baseline = run_v2(blocks, labels, config, lanes=128, min_lanes=128)
            _, _, result, smaller = run_v2(blocks, labels, config, lanes=128, min_lanes=32)
        self.assertEqual(baseline.n, smaller.n)
        self.assertEqual(baseline.arrays.keys(), smaller.arrays.keys())
        for name, value in baseline.arrays.items():
            self.assertEqual(np.asarray(value)[:baseline.n].tobytes(),
                             np.asarray(smaller.arrays[name])[:smaller.n].tobytes(), name)
        summary = v2_fused.collector_levels(result.stats)
        first, tail = summary['levels']
        self.assertEqual((first['lanes'], tail['lanes']), (128, 32))
        self.assertEqual((first['compactions'], tail['compactions']), (1, 0))
        self.assertGreater(tail['ticks'], 0)
        self.assertGreater(tail['seconds'], 0)
        for name in ('live_lane_steps', 'calc_calls', 'calc_overflow'):
            self.assertEqual(first[name] + tail[name], result.stats[name])
        for entry in (first, tail):
            self.assertGreater(entry['occupancy'], 0)
            self.assertLessEqual(entry['occupancy'], 1)
            self.assertEqual(entry['occupancy'], entry['live_lane_steps'] / (entry['ticks'] * entry['lanes']))
        self.assertEqual(summary['compaction_seconds'], result.stats['compactions'][0]['seconds'])
        self.assertAlmostEqual(first['tail_seconds'] + tail['tail_seconds'], summary['tail_seconds'])
        self.assertAlmostEqual(summary['queue_exhausted_seconds'] + summary['tail_seconds'],
                               result.stats['kernel_seconds'])

    def compare_rows(self, original, store):
        import torch
        keys = np.concatenate([k for k, _ in original]);ours = store.to_torch()
        merged = {}
        for name in original[0][1]:
            values = [t[name] for _, t in original]
            if name == 'terminal_status':merged[name] = sum((tuple(v) for v in values), ())
            elif isinstance(values[0], str):merged[name] = values[0]
            else:merged[name] = torch.cat(values)
        want_keys, want = sorted_rows(keys, merged)
        got_keys, got = sorted_rows(store.keys(), {name: ours[name] for name in merged})
        np.testing.assert_array_equal(got_keys, want_keys)
        self.assertEqual(set(merged) - set(ours), set())
        for name, value in want.items():
            with self.subTest(field=name):
                if isinstance(value, str) or name == 'terminal_status':self.assertEqual(got[name], value)
                else:
                    self.assertEqual(got[name].dtype, value.dtype);self.assertEqual(tuple(got[name].shape), tuple(value.shape))
                    self.assertTrue(torch.equal(got[name], value), name)
        return want_keys, want

    def test_no_refill_row_store_equals_original_training_batch(self):
        blocks, labels, config, bindings = declaration()
        with seams():
            original, _ = run_original(blocks, labels, config, bindings)
            roster, collector, result, store = run_v2(blocks, labels, config, lanes=roster_games(blocks))
        self.assertEqual(len(collector.levels), 1);self.assertEqual(result.stats['compactions'], [])
        keys, want = self.compare_rows(original, store)
        statuses = set(want['terminal_status'])
        self.assertTrue({'COMPLETE', 'CAPPED', 'REFUSED'} <= statuses, statuses)
        self.assertTrue(bool(want['ppo_advantage_mask'].any()) and not bool(want['ppo_advantage_mask'].all()))
        self.assertEqual(set(map(int, keys[:, 2])), {0, 1})

    def test_refill_with_shrink_reproduces_every_trajectory_and_row(self):
        blocks, labels, config, bindings = declaration()
        with seams():
            original, original_frames = run_original(blocks, labels, config, bindings)
            _, _, fixed, fixed_store = run_v2(blocks, labels, config, lanes=roster_games(blocks), emit_frames=True)
            roster, collector, refill, store = run_v2(blocks, labels, config, lanes=3, emit_frames=True, shrink_factor=2, min_lanes=1)
        self.assertEqual([x.lanes for x in collector.levels], [3, 2, 1])
        self.assertTrue(refill.stats['compactions'], 'tail shrink exercised')
        self.assertGreater(refill.stats['occupancy'], fixed.stats['occupancy'])
        self.compare_rows(original, store)
        # Every live lane-step of every game equals the fixed-cohort Frames.
        old = {}
        for rolls, actor_bank in original_frames:
            old.update(live_frames([r.frames for r in rolls], v2_frames=False))
        for run in (fixed, refill):
            new = live_frames([f for f, _ in run.frames], v2_frames=True)
            self.assertEqual(set(new), set(old))
            for key, fields in old.items():
                for name, value in fields.items():
                    np.testing.assert_array_equal(new[key][name], value, err_msg=f'{key} {name}')
        # Same per-game terminal records as the original carries.
        records = v2.game_records(refill);row = {int(s): i for i, s in enumerate(records['streams'])}
        for rolls, actor_bank in original_frames:
            c = rolls[-1].carry
            for i, stream in enumerate(actor_bank.streams):
                g = row[stream]
                self.assertEqual(records['status'][g], c.status[i]);self.assertEqual(records['terminal_frame'][g], c.terminal_frame[i])
                self.assertEqual(records['winner'][g], c.winner[i])
                np.testing.assert_array_equal(records['terminal_hp'][g], c.terminal_hp[i])

    def test_static_actor_pairing_groups_refill_from_own_queues(self):
        # Self-play, learner-vs-historical 1 and 2 in both seats.
        opponents = (0, 1, 2, 0, 1, 1, 0, 2, 0)
        blocks, labels, config, bindings = declaration(opponents)
        with seams():
            original, _ = run_original(blocks, labels, config, bindings)
            roster, collector, result, store = run_v2(blocks, labels, config, lanes=5, shrink_factor=2, min_lanes=1)
        self.assertEqual(roster.actor_archives, ARCHIVES)
        self.assertEqual(sorted(roster.groups), sorted({(0, 0), (0, 1), (1, 0), (0, 2), (2, 0)}))
        self.assertEqual(sum(collector.levels[0].layout), 5);self.assertTrue(all(x >= 1 for x in collector.levels[0].layout))
        self.compare_rows(original, store)

    def test_canonical_layout_rebind_reuses_compiled_kernels_for_a_new_roster(self):
        # Two iterations with the same history size but different planner draws
        # share one layout; the rebound collector must equal the original pipeline.
        first, labels, config, bindings = declaration((0, 1, 2, 0, 1, 1, 0, 2, 0))
        second, _, _, _ = declaration((2, 0, 0, 1, 0, 2, 2, 0, 1))
        archives, groups = v2.canonical_groups(ARCHIVES[0], ARCHIVES[1:])
        self.assertEqual(groups, ((0, 0), (0, 1), (1, 0), (0, 2), (2, 0)))
        counts = v2.expected_counts(groups, 9, 0.5)
        with seams():
            original, _ = run_original(second, labels, config, bindings)
            build = lambda blocks: v2.roster_from_blocks(blocks, archives=archives, groups=groups)
            roster_a, roster_b = build(first), build(second)
            collector = v2.RefillCollector(*admitted_tables(), config, labels, roster_a,
                lanes=5, max_requests=MAX_REQUESTS, chunk_steps=CHUNK, rows_per_game=8, layout_counts=counts,
                shrink_factor=2, min_lanes=1)
            layout = collector.levels[0].layout
            collector.compile(params_for(archives))
            executables = dict(collector._exe)
            collector.run(params_for(archives))
            collector.rebind(roster_b)
            store = v2.finalize(collector.run(params_for(archives)), loss_config=V5LossConfig())
        self.assertEqual(collector._exe, executables)
        fresh = v2.RefillCollector(*admitted_tables(), config, labels, roster_b,
            lanes=5, max_requests=MAX_REQUESTS, chunk_steps=CHUNK, rows_per_game=8, layout_counts=counts)
        self.assertEqual(fresh.levels[0].layout, layout)
        self.compare_rows(original, store)
        with self.assertRaises(ValueError):
            collector.rebind(v2.roster_from_blocks(second))

    def test_padded_history_slots_keep_rows_equal_and_layout_stable(self):
        self.assertEqual([v2.history_slots(h) for h in (0, 1, 2, 3, 4, 5, 9, 32)], [0, 1, 2, 4, 4, 8, 16, 32])
        blocks, labels, config, bindings = declaration((0, 1, 1, 0, 1, 0, 0, 1, 0))
        archives, groups = v2.canonical_groups(ARCHIVES[0], ARCHIVES[1:2], slots=2)
        self.assertEqual(len(archives), 3);self.assertTrue(archives[2].startswith(v2.PAD_PREFIX));self.assertEqual(len(groups), 5)
        wider, _ = v2.canonical_groups(ARCHIVES[0], ARCHIVES[1:3], slots=2)
        self.assertEqual(len(wider), 3)
        params = tuple({'actor': j.array(ARCHIVES.index(a) if a in ARCHIVES else 0, j.int32)} for a in archives)
        with seams():
            original, _ = run_original(blocks, labels, config, bindings)
            roster = v2.roster_from_blocks(blocks, archives=archives, groups=groups)
            self.assertEqual(roster.counts[3:].tolist(), [0, 0])
            collector = v2.RefillCollector(*admitted_tables(), config, labels, roster,
                lanes=6, max_requests=MAX_REQUESTS, chunk_steps=CHUNK, rows_per_game=8,
                layout_counts=v2.expected_counts(groups, 9, 0.5), shrink_factor=2, min_lanes=1)
            store = v2.finalize(collector.run(params), loss_config=V5LossConfig())
        self.compare_rows(original, store)

    def test_file_pipeline_order_reproduces_original_cache_row_order(self):
        from types import SimpleNamespace
        from gpu_engine.v2_fused import file_pipeline_order
        blocks, labels, config, bindings = declaration()
        with seams():
            original, _ = run_original(blocks, labels, config, bindings)
            _, _, _, store = run_v2(blocks, labels, config, lanes=3, shrink_factor=2, min_lanes=1)
        batches = [SimpleNamespace(games=tuple(SimpleNamespace(stream_id=s) for s in bank.streams)) for _, bank, _ in blocks]
        keys = store.keys()
        order, segments = file_pipeline_order(keys, batches)
        np.testing.assert_array_equal(keys[order], np.concatenate([k for k, _ in original]))
        self.assertEqual(segments, tuple(len(k) for k, _ in original))

    def test_row_buffer_overflow_segments_and_numpy_export_keep_every_row(self):
        blocks, labels, config, bindings = declaration()
        with seams():
            original, _ = run_original(blocks, labels, config, bindings)
            _, _, result, store = run_v2(blocks, labels, config, lanes=3, rows_per_game=1, shrink_factor=2, min_lanes=1)
        self.assertGreater(result.stats['row_segments'], 1)
        self.compare_rows(original, store)
        host = store.to_numpy();torch_rows = store.to_torch(exact_dtypes=False, status_strings=False)
        self.assertEqual(len(host['numeric_features']), store.n);self.assertEqual(host['categorical_ids'].dtype, np.int32)
        for name in v2.DIRECT_FIELDS + v2.TERMINAL_FIELDS:
            np.testing.assert_array_equal(host[name], torch_rows[name].numpy(), err_msg=name)

    def test_layouts_are_proportional_static_and_shrink_per_group(self):
        self.assertEqual(v2.lane_layout([10000, 10000], 2048), (1024, 1024))
        self.assertEqual(v2.lane_layout([3, 1], 8), (7, 1))
        self.assertEqual(sum(v2.lane_layout([9000, 600, 400, 3], 2048)), 2048)
        layout = v2.lane_layout([9000, 600, 400, 3], 2048);self.assertEqual(layout[-1], 1)
        self.assertEqual([sum(x) for x in v2.shrink_levels((2048,), factor=4, min_lanes=128)], [2048, 512, 128])
        self.assertEqual([sum(x) for x in v2.shrink_levels((8192,), factor=4, min_lanes=128)], [8192, 2048, 512, 128])
        level = v2.make_level((2, 3), ((0, 0), (0, 1)))
        self.assertEqual(level.group_of_lane.tolist(), [0, 0, 1, 1, 1]);self.assertEqual(level.group_first.tolist(), [0, 0, 2, 2, 2])
        self.assertEqual([a for a, _ in level.forward], [0, 1]);self.assertEqual(level.forward[1][1].tolist(), [5, 7, 9])
        with self.assertRaises(ValueError):v2.lane_layout([5, 5, 5], 2)

    def test_per_lane_seed_keys_equal_batch_seed_keys(self):
        streams = j.array([2120000000, 5, 2**31 - 1], j.int32);frames = j.array([0, 7, 1023], j.int32)
        for seed in (0, 7, 2120300009, 2**31, 2**32 - 1):
            want = sampling.sample_keys(streams, frames, sampling_seed=seed)
            got = jax.jit(v2.sample_keys)(streams, frames, j.full(3, seed, j.uint32))
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_vectorized_gae_equals_original_torch_gae_bitwise(self):
        import torch
        from pokezero.v5_loss import gae_targets
        rng = np.random.default_rng(3);lengths = [1, 2, 5, 17, 64, 3]
        values = [rng.uniform(-1, 1, n).astype(np.float32) for n in lengths]
        outcome = np.asarray([1, -1, 0, 1, -1, 1], np.float32)
        for discount, lam in ((1., .95), (.97, .9), (1., 1.)):
            trajectory = np.concatenate([np.full(n, t) for t, n in enumerate(lengths)])
            position = np.concatenate([np.arange(n) for n in lengths])
            perm = rng.permutation(len(trajectory))
            got_a, got_t = v2.trajectory_gae(np.concatenate(values)[perm], trajectory[perm], position[perm], outcome,
                discount=discount, policy_lambda=lam, value_lambda=.95)
            inverse = np.argsort(perm);got_a, got_t = got_a[inverse], got_t[inverse]
            want_a, want_t = [], []
            for v, r in zip(values, outcome):
                v = torch.tensor(v);reward = torch.zeros_like(v);reward[-1] = float(r)
                terminated = torch.zeros(len(v), dtype=torch.bool);terminated[-1] = True
                a, t = gae_targets(reward, v, torch.cat((v[1:], torch.zeros(1))), terminated, ~terminated,
                    discount=discount, policy_lambda=lam, value_lambda=.95)
                want_a.append(a.numpy());want_t.append(t.numpy())
            np.testing.assert_array_equal(got_a, np.concatenate(want_a));np.testing.assert_array_equal(got_t, np.concatenate(want_t))


def roster_games(blocks):
    return sum(len(b.streams) for _, b, _ in blocks)


def calc_stub(params, inputs, config, *, ops=None):
    """Row-local stand-in for the damage-calculator features (a float16 group and an index tree)."""
    x = inputs['numeric_features'][:, 0, 0, :4]
    c = inputs['categorical_ids'][:, 0, 0, 0]
    return {'theirs': (x * 0.37 + c[:, None]).astype(j.float16), 'index': {'cell': (c * 3 + 1).astype(j.int32)}}


def forward_calc(params, inputs, config, *, compute_dtype, calc_features=None):
    out = forward(params, inputs, config, compute_dtype=compute_dtype)
    f = calc_features['theirs'].astype(j.float32).sum(-1) + calc_features['index']['cell'].astype(j.float32)
    bonus = ((j.floor(f)[:, None] + 3 * j.arange(9, dtype=j.float32)[None, :]) % 5) / 4     # action-dependent
    return out._replace(policy_logits=out.policy_logits + bonus, value=j.clip(out.value + (f % 3) / 64, -.95, .95))


class SkipDeadActorsTests(unittest.TestCase):
    """Tail layouts skip the forward of an actor whose lanes have all finished: rows, live lane-steps and game records
    are bitwise the run that computes every actor (with and without the calculator layer)."""

    def test_skipping_dead_actors_keeps_every_row_and_live_frame(self):
        import torch
        opponents = (0, 1, 2, 0, 1, 1, 0, 2, 0)
        blocks, labels, config, bindings = declaration(opponents)
        for calc in (False, True):
            runs = {}
            with seams():
                stack = [patch.object(v5_model, 'calc_features', calc_stub), patch.object(v5_model, 'forward', forward_calc)] if calc else []
                for p_ in stack:
                    p_.start()
                try:
                    for skip in (False, True):
                        runs[skip] = run_v2(blocks, labels, config, lanes=10, emit_frames=True, shrink_factor=2,
                                            min_lanes=1, skip_dead_actors=skip, calc_gate=2 if calc else None)
                finally:
                    for p_ in stack:
                        p_.stop()
            (_, collector, base, base_store), (_, _, got, got_store) = runs[False], runs[True]
            self.assertTrue(base.stats['compactions'], 'tail layouts exercised')
            self.assertGreater(len(collector.levels[-1].forward), 1, 'several actors in the tail')
            np.testing.assert_array_equal(got_store.keys(), base_store.keys())
            want, have = base_store.to_torch(), got_store.to_torch()
            for name, value in want.items():
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(have[name], value), f'calc={calc} {name}')
                else:
                    self.assertEqual(have[name], value)
            want_frames = live_frames([f for f, _ in base.frames], v2_frames=True)
            got_frames = live_frames([f for f, _ in got.frames], v2_frames=True)
            self.assertEqual(set(got_frames), set(want_frames))
            for key, fields in want_frames.items():
                for name, value in fields.items():
                    np.testing.assert_array_equal(got_frames[key][name], value, err_msg=f'calc={calc} {key} {name}')
            records = v2.game_records(got), v2.game_records(base)
            for name in ('status', 'terminal_frame', 'winner'):
                np.testing.assert_array_equal(records[0][name], records[1][name])


class SkipDiagnosticsTests(unittest.TestCase):
    def test_counters_show_no_served_row_skipped_and_running_actors_agree(self):
        opponents = (0, 1, 2, 0, 1, 1, 0, 2, 0)
        blocks, labels, config, bindings = declaration(opponents)
        with seams():
            _, _, result, _ = run_v2(blocks, labels, config, lanes=10, shrink_factor=2, min_lanes=1,
                                     skip_dead_actors=True, skip_diagnostics=True)
            _, _, plain, _ = run_v2(blocks, labels, config, lanes=10, shrink_factor=2, min_lanes=1)
        stats = result.stats['skip_stats']
        self.assertIsNone(plain.stats['skip_stats'])
        self.assertEqual(result.stats['not_ended'], 0)
        self.assertEqual(plain.stats['not_ended'], 0)
        self.assertGreater(stats['forwards'], stats['skipped_forwards'])
        self.assertGreater(stats['skipped_forwards'], 0, 'the tail skipped some finished actors')
        for run in (plain, result):
            self.assertEqual(sum(level['tail_actor_forwards'] for level in run.stats['levels']), stats['forwards'])
            self.assertLessEqual(sum(level['dead_actor_forwards_min'] for level in run.stats['levels']),
                                 stats['skipped_forwards'])
            for level in run.stats['levels']:
                self.assertLessEqual(level['dead_actor_forwards_min'], level['dead_actor_rows_min'])
                self.assertLessEqual(level['dead_actor_rows_min'], 2 * level['ticks'] * level['lanes'])
        self.assertFalse(plain.stats['skip_dead_actors'])
        self.assertTrue(result.stats['skip_dead_actors'])
        self.assertEqual((stats['skipped_live_rows'], stats['skipped_requested_rows']), (0, 0))
        self.assertGreater(stats['greedy_total'], 0)
        self.assertEqual(stats['greedy_agree'], stats['greedy_total'])
        self.assertEqual(stats['max_ulp'], 0.0)
        with self.assertRaises(ValueError):
            v2.RefillCollector(None, None, config, labels, None, lanes=4, skip_diagnostics=True)


class LiveLaneCalcGateTests(unittest.TestCase):
    """Live-lane gating of the calculator features (PREREG-M-I, 2026-12-03 training path): only live lanes' rows are
    computed, in calls of a static row budget per level; rows and every live lane-step are bitwise the ungated run."""

    def test_gated_features_are_the_full_features_on_wanted_rows(self):
        n = 11
        inputs = {'numeric_features': jax.random.normal(jax.random.PRNGKey(3), (n, 1, 29, 132)),
                  'categorical_ids': jax.random.randint(jax.random.PRNGKey(4), (n, 1, 29, 41), 0, 50)}
        with patch.object(v5_model, 'calc_features', calc_stub):
            full = calc_stub(None, inputs, None)
            for wanted in (np.zeros(n, bool), np.ones(n, bool), np.arange(n) % 3 == 1, np.arange(n) >= 9):
                for cap, full_above in ((1, None), (2, None), (4, None), (11, None), (16, None), (4, 8), (2, 4), (4, 0)):
                    got = jax.jit(lambda x, w, cap=cap, f=full_above: v2.gated_calc_features(
                        None, x, None, w, cap, full_above=f))(inputs, wanted)
                    for k, want in (('theirs', full['theirs']), ('cell', full['index']['cell'])):
                        value = got['theirs'] if k == 'theirs' else got['index']['cell']
                        expected = np.where(wanted.reshape((n,) + (1,) * (want.ndim - 1)), np.asarray(want), 0)
                        np.testing.assert_array_equal(np.asarray(value), expected, err_msg=f'{k} cap {cap}')
        with patch.object(v5_model, 'calc_features', lambda *a, **k: None):
            self.assertIsNone(v2.gated_calc_features(None, inputs, None, j.ones(n, bool), 4))
        self.assertEqual([v2.calc_rows_cap(4096, g) for g in (None, 1, 4, 8, 3)], [None, None, 1024, 512, 1366])
        self.assertEqual([v2.calc_full_above(4096, g) for g in (None, 1, 4, 2)], [None, None, 3072, 2048])
        with self.assertRaises(ValueError):
            v2.calc_rows_cap(8, 0)

    def test_final_tail_loop_preserves_row_bytes_and_terminals(self):
        blocks, labels, config, _ = declaration()
        with seams(), patch.object(v5_model, 'calc_features', calc_stub), patch.object(v5_model, 'forward', forward_calc):
            # One game needs all six requests. Others end before the first chunk boundary.
            runs = [run_v2(blocks, labels, config, lanes=9, min_lanes=8, calc_gate=gate)
                    for gate in (None, v2.TailCalcGate(1))]
        (_, _, base, expected), (_, _, result, store) = runs
        first, tail = result.stats['levels']
        self.assertEqual(first['calc_calls'], first['ticks'])
        self.assertGreater(tail['live_lane_steps'], 0)
        self.assertEqual(tail['calc_calls'], 2 * tail['live_lane_steps'])
        self.assertEqual(store.n, expected.n)
        for name in expected.arrays:
            self.assertEqual(np.asarray(store.arrays[name])[:store.n].tobytes(),
                             np.asarray(expected.arrays[name])[:expected.n].tobytes(), name)
        records = v2.game_records(result)
        for name, value in v2.game_records(base).items():
            np.testing.assert_array_equal(records[name], value)

    def test_gated_collection_rows_and_live_frames_are_the_ungated_run(self):
        blocks, labels, config, bindings = declaration()
        runs = {}
        with seams(), patch.object(v5_model, 'calc_features', calc_stub), patch.object(v5_model, 'forward', forward_calc):
            for gate in (None, 2, 4):
                runs[gate] = run_v2(blocks, labels, config, lanes=3, emit_frames=True, shrink_factor=2, min_lanes=1,
                                    calc_gate=gate)
        with seams():
            _, _, _, plain = run_v2(blocks, labels, config, lanes=3, shrink_factor=2, min_lanes=1)
        _, collector, base, base_store = runs[None]
        self.assertTrue(base.stats['compactions'], 'tail shrink exercised')
        self.assertEqual(base.stats['calc_calls'], base.stats['ticks'])          # ungated: one call per tick
        self.assertEqual(base.stats['calc_overflow'], 0)                        # the stand-in has no A3 sites
        for gate in (2, 4):     # at most gate - 1 calls per tick (else one full call), fewer once lanes die
            self.assertLessEqual(runs[gate][2].stats['calc_calls'], (gate - 1) * runs[gate][2].stats['ticks'])
        self.assertLess(base.stats['occupancy'], 1.0, 'dead lanes exercised')
        want_rows = base_store.to_torch()
        import torch
        self.assertTrue(any(v.shape != want_rows[k].shape or not torch.equal(want_rows[k], v)
                            for k, v in plain.to_torch().items() if isinstance(v, torch.Tensor) and k in want_rows),
                        'the stand-in features change the rows')
        want_frames = live_frames([f for f, _ in base.frames], v2_frames=True)
        for gate in (2, 4):
            _, _, result, store = runs[gate]
            np.testing.assert_array_equal(store.keys(), base_store.keys())
            got_rows = store.to_torch()
            self.assertEqual(set(got_rows), set(want_rows))
            for name, value in want_rows.items():
                if isinstance(value, torch.Tensor):
                    self.assertEqual((got_rows[name].dtype, tuple(got_rows[name].shape)), (value.dtype, tuple(value.shape)))
                    self.assertTrue(torch.equal(got_rows[name], value), f'{gate} {name}')
                else:
                    self.assertEqual(got_rows[name], value)
            got_frames = live_frames([f for f, _ in result.frames], v2_frames=True)
            self.assertEqual(set(got_frames), set(want_frames))
            for key, fields in want_frames.items():
                for name, value in fields.items():
                    np.testing.assert_array_equal(got_frames[key][name], value, err_msg=f'{gate} {key} {name}')



def table_params(archives, offsets, *, layer=True):
    """params_for's trees, each with a v5 calculator stand-in: its layer key and one table whose value is the actor's offset."""
    out = []
    for archive, offset in zip(archives, offsets):
        tree = {'actor': j.array(ARCHIVES.index(archive), j.int32)}
        if offset is not None:
            tree['v5_calc_table.offset'] = j.array([offset], j.float32)
            if layer:tree['v5_calc.blocks.field.bias'] = j.zeros(1, j.float32)
        out.append(tree)
    return tuple(out)


def calc_by_table(params, inputs, config, *, ops=None):
    """calc_stub shifted by the actor's own table (None without one): features that depend on WHOSE tables compute them."""
    tables = {k: v for k, v in params.items() if k.startswith('v5_calc_table.')}
    if not tables:
        return None
    out = calc_stub(params, inputs, config)
    return dict(out, theirs=(out['theirs'].astype(j.float32) + tables['v5_calc_table.offset'][0]).astype(j.float16))


def forward_own(params, inputs, config, *, compute_dtype, calc_features=None):
    """forward_calc, computing the actor's own features when none are passed (as v5_model.forward does)."""
    if calc_features is None:
        calc_features = calc_by_table(params, inputs, config)
    if calc_features is None:
        return forward(params, inputs, config, compute_dtype=compute_dtype)
    return forward_calc(params, inputs, config, compute_dtype=compute_dtype, calc_features=calc_features)


class CalcSharingTests(unittest.TestCase):
    """Codex finding #5: the collector shares one calculator feature set across a level's actors only when every actor's layers
    and tables are bitwise identical; otherwise each actor computes its own on its own rows (bitwise its own forward's)."""

    def collect(self, offsets, *, own_features=True, force_shared=None, layer=True, opponents=(0, 1, 2, 0, 1, 1, 0, 2, 0), **options):
        """(collector, store) of a run whose actors carry calculator tables with these offsets. own_features False: the collector
        passes no features (calc_features None) and every actor's forward computes its own: the reference."""
        blocks, labels, config, bindings = declaration(opponents)
        roster = v2.roster_from_blocks(blocks)
        params = table_params(roster.actor_archives, offsets, layer=layer)
        calc = calc_by_table if own_features else (lambda *a, **k: None)
        from contextlib import nullcontext
        with seams(), patch.object(v5_model, 'calc_features', calc), patch.object(v5_model, 'forward', forward_own), \
                (patch.object(v2, 'shared_calc', lambda p, a: force_shared) if force_shared is not None else nullcontext()):
            collector = v2.RefillCollector(*admitted_tables(), config, labels, roster, lanes=10,
                max_requests=MAX_REQUESTS, chunk_steps=CHUNK, rows_per_game=8, shrink_factor=2, min_lanes=1, **options)
            result = collector.run(params)
        return collector, result, v2.finalize(result, loss_config=V5LossConfig())

    def assert_same_rows(self, got, want, equal=True):
        import torch
        same = np.array_equal(got.keys(), want.keys())
        if same:
            a, b = got.to_torch(), want.to_torch()
            same = set(a) == set(b) and all(torch.equal(a[k], v) if isinstance(v, torch.Tensor) else a[k] == v for k, v in b.items())
        self.assertEqual(same, equal)

    def test_shared_calc_compares_layers_and_table_bits(self):
        base = table_params(ARCHIVES, (0.5, 0.5, 0.5))
        self.assertTrue(v2.shared_calc(base, [0, 1, 2]))   # distinct arrays, the same bits
        self.assertTrue(v2.shared_calc(base, [1]))
        self.assertTrue(v2.shared_calc(table_params(ARCHIVES, (None, None, None)), [0, 1, 2]))   # no layer anywhere
        self.assertFalse(v2.shared_calc(table_params(ARCHIVES, (0.5, 0.25, 0.5)), [0, 1, 2]))   # another table
        self.assertTrue(v2.shared_calc(table_params(ARCHIVES, (0.5, 0.25, 0.5)), [0, 2, 0]))
        self.assertFalse(v2.shared_calc(table_params(ARCHIVES, (0.5, None, 0.5)), [0, 1]))   # a layer in one actor only
        self.assertFalse(v2.shared_calc(table_params(ARCHIVES, (0.0, -0.0, 0.0)), [0, 1]))   # bits, not values: -0.0 != 0.0
        nan = table_params(ARCHIVES, (float('nan'),) * 3);self.assertTrue(v2.shared_calc(nan, [0, 1, 2]))   # a NaN equals its own bits
        wide = [dict(t) for t in base];wide[1]['v5_calc_table.offset'] = j.array([0.5, 0.5], j.float32)
        self.assertFalse(v2.shared_calc(wide, [0, 1]))   # another shape
        typed = [dict(t) for t in base];typed[1]['v5_calc_table.offset'] = j.array([0.5], j.float16)
        self.assertFalse(v2.shared_calc(typed, [0, 1]))   # another dtype
        extra = [dict(t) for t in base];extra[1]['v5_calc_table.more'] = j.zeros(1, j.int32)
        self.assertFalse(v2.shared_calc(extra, [0, 1]))   # another table set
        v1 = [dict(t) for t in base];v1[1] = {'actor': j.array(1), 'calc_projection.weight': j.zeros((1, 1)), 'calc_projection.bias': j.zeros(1),
                                             'calc_table.offset': j.array([0.5], j.float32)}
        self.assertFalse(v2.shared_calc(v1, [0, 1]))   # the v1 layer vs the v5 layer
        self.assertEqual(set(v2.calc_tables(v1[1])), {'damage_calc'});self.assertEqual(set(v2.calc_tables(base[0])), {'v5_calc'})
        self.assertEqual(v2.calc_tables({'actor': 1}), {})

    def test_actors_with_other_tables_compute_their_own_features(self):
        offsets = (0.0, 0.25, 0.5)   # each shifts the stand-in's logits and values
        reference = self.collect(offsets, own_features=False)[2]   # each forward computes its own features
        collector, result, store = self.collect(offsets)
        self.assertFalse(all(collector.calc_shared));self.assertEqual(result.stats['calc_shared'], list(collector.calc_shared))
        self.assert_same_rows(store, reference)
        self.assertTrue(result.stats['compactions'], 'tail layouts exercised')
        _, _, shared = self.collect(offsets, force_shared=True)   # finding #5: the first actor's features for every actor
        self.assert_same_rows(shared, reference, equal=False)
        for options in (dict(calc_gate=2), dict(skip_dead_actors=True)):   # the live-lane gate and the tail skip, per actor
            with self.subTest(**options):
                self.assert_same_rows(self.collect(offsets, **options)[2], reference)

    def test_identical_tables_share_one_feature_set(self):
        offsets = (1.5, 1.5, 1.5)
        collector, result, store = self.collect(offsets)
        self.assertTrue(all(collector.calc_shared))
        self.assert_same_rows(store, self.collect(offsets, own_features=False)[2])
        self.assert_same_rows(store, self.collect(offsets, force_shared=False)[2])   # per actor on identical tables: bitwise the same
        self.assertEqual(result.stats['calc_calls'], result.stats['ticks'])   # shared: one calculator call per tick

    def test_a_run_whose_sharing_differs_from_the_kernels_refuses(self):
        blocks, labels, config, bindings = declaration((0, 1, 2, 0, 1, 1, 0, 2, 0))
        roster = v2.roster_from_blocks(blocks)
        with seams(), patch.object(v5_model, 'calc_features', calc_by_table), patch.object(v5_model, 'forward', forward_own):
            collector = v2.RefillCollector(*admitted_tables(), config, labels, roster, lanes=10,
                max_requests=MAX_REQUESTS, chunk_steps=CHUNK, rows_per_game=8)
            with self.assertRaisesRegex(ValueError, 'bind_calc'):collector.kernel(0)   # several actors: never built undecided
            collector.run(table_params(roster.actor_archives, (1.0, 1.0, 1.0)))
            collector.run(table_params(roster.actor_archives, (2.0, 2.0, 2.0)))   # other tables, the same sharing: the same kernels
            with self.assertRaisesRegex(ValueError, 'differs from the compiled kernels'):
                collector.run(table_params(roster.actor_archives, (1.0, 2.0, 1.0)))


if __name__ == '__main__':unittest.main()
