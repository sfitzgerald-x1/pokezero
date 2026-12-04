"""Continuous LR decay (next-run recipe item 1 / launch gate G1, 2026-12-02).

Exact rate at every optimizer update (closed form and through the real Trainer), resume-exact partial training
across save/load, serialization that leaves the step schedule's records unchanged, and the fused CLI/ledger.
CPU only (CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu).
"""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from gpu_engine import v2_fused
from pokezero import v2_trainer as v2, v5_training as v5
from pokezero.v2_campaign_schedule import (CampaignSchedule, CampaignStart, ContinuousSchedule, MILLION,
                                           campaign_from_dict)
from pokezero.v2_lr_start import LRStart
from test_v2_lr_start import fixture, tensor_bytes
from test_v2_trainer import store_of, varied_batch

POLY = dict(shape='polynomial', end_game=100 * MILLION, end_fraction=.009, exponent=.6956)
POWER = dict(shape='power', end_game=100 * MILLION, end_fraction=.009, knee_game=51 * MILLION)


class Start:
    """LR-start double with exact warmup rates."""
    initial_lr = 1.18e-4
    warmup_updates = 4
    scaling = 'sqrt'

    def rate_at(self, completed_updates):
        return self.initial_lr * (completed_updates + 1) / self.warmup_updates


def step_schedule_fraction(game):
    """The 100M production step schedule's multiplier (x0.3 at 50M and 75M, linear 90M->100M cooldown to 10%)."""
    if game < 50 * MILLION:
        return 1.
    if game < 75 * MILLION:
        return .3
    if game < 90 * MILLION:
        return .09
    return .09 * (1 - .9 * (game - 90 * MILLION) / (10 * MILLION))


class ContinuousScheduleTests(unittest.TestCase):
    def test_closed_form_anchors_and_monotone_decay(self):
        poly, power = ContinuousSchedule(**POLY), ContinuousSchedule(**POWER)
        self.assertAlmostEqual(poly.fraction_at(0), 1., places=15)
        self.assertAlmostEqual(poly.fraction_at(100 * MILLION), .009, places=15)
        self.assertEqual(power.fraction_at(0), 1.)
        self.assertEqual(power.fraction_at(51 * MILLION), 1.)
        self.assertAlmostEqual(power.fraction_at(100 * MILLION) / .009, 1., places=12)
        self.assertAlmostEqual(power.alpha, math.log(1 / .009) / math.log(100 / 51), places=14)
        # Continuity just past the knee and strictly decreasing after it.
        self.assertAlmostEqual(power.fraction_at(51 * MILLION + 1), 1., places=6)
        for schedule, begin in ((poly, 0), (power, 51 * MILLION)):
            grid = [begin + k * (100 * MILLION - begin) // 400 for k in range(401)]
            values = [schedule.fraction_at(g) for g in grid]
            self.assertTrue(all(a > b for a, b in zip(values, values[1:])), schedule.shape)
        # Hand-computed values (polynomial: 0.009 + 0.991 * (1 - x)^0.6956).
        for game, want in ((25, .009 + .991 * .75 ** .6956), (50, .009 + .991 * .5 ** .6956),
                           (90, .009 + .991 * .1 ** .6956)):
            self.assertEqual(poly.fraction_at(game * MILLION), .009 + .991 * (1 - game / 100) ** .6956)
            self.assertAlmostEqual(poly.fraction_at(game * MILLION), want, places=15)
        with self.assertRaisesRegex(ValueError, 'outside'):
            poly.fraction_at(100 * MILLION + 1)
        with self.assertRaisesRegex(ValueError, 'outside'):
            power.fraction_at(-1)

    def test_area_closed_form_equals_numeric_integral_and_matches_step_schedule(self):
        step_area = 50 + 25 * .3 + 15 * .09 + 10 * .09 * .55
        for spec in (POLY, POWER):
            schedule = ContinuousSchedule(**spec)
            n = 200_000
            h = schedule.end_game / n
            numeric = h * (sum(schedule.fraction_at(k * h) for k in range(1, n)) +
                           (schedule.fraction_at(0) + schedule.fraction_at(schedule.end_game)) / 2)
            self.assertAlmostEqual(schedule.area() / numeric, 1., places=6, msg=spec['shape'])
            # The proposal parameters match the step schedule's total LR area within 0.2%.
            self.assertAlmostEqual(schedule.area() / MILLION / step_area, 1., delta=2e-3, msg=spec['shape'])
            self.assertAlmostEqual(schedule.area(0, 40 * MILLION) + schedule.area(40 * MILLION), schedule.area(),
                                   delta=1e-6 * schedule.area())
        self.assertAlmostEqual(step_schedule_fraction(99_999_999.999) / .009, 1., places=6)

    def test_exact_rate_at_every_update_with_warmup_product(self):
        start = Start()
        for spec in (POLY, POWER):
            schedule = ContinuousSchedule(**spec)
            completed = 0
            for index in range(5000):
                window = v5.DeclaredGameWindow(index * 20_000, (index + 1) * 20_000, 100 * MILLION)
                schedule.validate_next_window(start, window, completed)
                updates = 3 + index % 5
                for offset in range(updates):
                    game = window.start_game + (window.end_game - window.start_game) * offset / updates
                    factor = schedule.fraction_at(game)
                    want = (start.rate_at(completed) * factor if completed < start.warmup_updates
                            else start.initial_lr * factor)
                    got = schedule.window_rate(start, window, completed_updates=completed, offset=offset,
                                               window_updates=updates)
                    self.assertEqual(got, want)
                    completed += 1
            self.assertGreater(completed, 5000)
            last = v5.DeclaredGameWindow(100 * MILLION - 20_000, 100 * MILLION, 100 * MILLION)
            self.assertAlmostEqual(schedule.window_rate(start, last, completed_updates=10 ** 6, offset=0,
                                                        window_updates=1) / start.initial_lr,
                                   schedule.fraction_at(100 * MILLION - 20_000), places=15)
            with self.assertRaisesRegex(ValueError, 'inside'):
                schedule.validate_next_window(start, v5.DeclaredGameWindow(100 * MILLION, 100 * MILLION + 20_000,
                                                                           120 * MILLION), 10)

    def test_validation_and_unsupported_operations(self):
        for bad in (dict(POLY, shape='cosine'), dict(POLY, end_fraction=1.), dict(POLY, end_fraction=0.),
                    dict(POLY, exponent=0.), dict(POLY, knee_game=5), dict(POWER, knee_game=100 * MILLION),
                    dict(POWER, knee_game=50.5), dict(POWER, exponent=2.), dict(POLY, end_game=1.5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ContinuousSchedule(**bad)
        schedule = ContinuousSchedule(**POLY)
        with self.assertRaisesRegex(ValueError, 'no step-down'):
            schedule.advance_next_step(50 * MILLION)
        with self.assertRaisesRegex(ValueError, 'cooldown'):
            schedule.fork_cooldown(Start(), None, end_game=1)
        with self.assertRaisesRegex(ValueError, 're-warmed'):
            schedule.fork_rewarm(Start(), None, end_game=1, hold_rate=1., hold_end_game=0, final_rate=1.)
        self.assertEqual((schedule.step_down_games, schedule.cooldown, schedule.final_cooldown), ((), None, None))

    def test_serialization_round_trip_and_step_schedule_records_unchanged(self):
        self.assertEqual(set(asdict(CampaignSchedule())), {'step_down_games', 'cooldown', 'final_cooldown'})
        for spec in (POLY, POWER):
            schedule = ContinuousSchedule(**spec)
            persisted = json.loads(json.dumps(asdict(schedule)))
            self.assertEqual(campaign_from_dict(persisted), schedule)
            self.assertIs(type(campaign_from_dict(persisted)), ContinuousSchedule)
        legacy = json.loads(json.dumps(asdict(CampaignSchedule())))
        self.assertEqual(campaign_from_dict(legacy), CampaignSchedule())
        config = v2.V2Config(lr_start=LRStart('sqrt', 4), campaign=asdict(ContinuousSchedule(**POWER)))
        self.assertEqual(config.campaign, ContinuousSchedule(**POWER))


class ContinuousTrainerTests(unittest.TestCase):
    """The real Trainer and checkpoint loader, as in test_v2_campaign_resume (tiny model, CPU)."""

    def setUp(self):
        torch.set_num_threads(1)
        self.model, self.loss, self.train, self.config, self.first = fixture()

    def create(self, schedule, warmup=8):
        config = replace(self.config, lr_start=LRStart('sqrt', warmup), campaign=schedule)
        return v2.create(self.model, self.loss, self.train, config, enable_v5=True, self_moves=True)

    def store(self, slot):
        return store_of(varied_batch(seed=830 + slot), self.model, self.loss,
                        segments=(5, 4), store_id=f'continuous-window-{slot}')

    def assert_same_state(self, full, resumed):
        self.assertEqual((full.steps, full.rows, full.cursor, full.window, full.lr_start_origin, full.v2_config),
                         (resumed.steps, resumed.rows, resumed.cursor, resumed.window, resumed.lr_start_origin,
                          resumed.v2_config))
        for left, right in zip((full.model.state_dict(), full.optimizer.state_dict(), full.rng),
                               (resumed.model.state_dict(), resumed.optimizer.state_dict(), resumed.rng)):
            self.assertEqual(tensor_bytes(left), tensor_bytes(right))

    def test_every_update_rate_and_exact_partial_resume(self):
        for spec in (dict(shape='polynomial', end_game=100, end_fraction=.009, exponent=.7),
                     dict(shape='power', end_game=100, end_fraction=.009, knee_game=30)):
            with self.subTest(shape=spec['shape']):
                schedule = ContinuousSchedule(**spec)
                full, split = self.create(schedule), self.create(schedule)
                start = CampaignStart(full.v2_config.lr_start, full.train_config.learning_rate)
                seen = []
                with TemporaryDirectory() as directory:
                    for slot, count in enumerate((3, 1, 0, 2, 4)):
                        window = v5.DeclaredGameWindow(20 * slot, 20 * (slot + 1), 100)
                        store = self.store(slot)
                        before = full.steps
                        expected = v2.Trainer(full).train(store, window=window)
                        prefix = v2.Trainer(split).train(store, window=window, max_updates=count)
                        path = Path(directory) / f'continuous-{slot}.pt'
                        v2.save_checkpoint(path, split)
                        split = v2.load_checkpoint(path, enable_v5=True, expected_self_moves=True)
                        suffix = v2.Trainer(split).train(store, window=window)
                        self.assertEqual(prefix['updates'] + suffix['updates'], expected['updates'])
                        self.assert_same_state(full, split)
                        updates = expected['updates']
                        for index, update in enumerate(updates):
                            want = schedule.window_rate(start, window, completed_updates=before + index,
                                                        offset=index, window_updates=len(updates))
                            self.assertEqual(update['learning_rate'], want)
                            game = window.start_game + 20 * index / len(updates)
                            if before + index >= start.warmup_updates:
                                self.assertEqual(want, start.initial_lr * schedule.fraction_at(game))
                        seen.extend(update['learning_rate'] for update in updates)
                        self.assertEqual(full.optimizer.param_groups[0]['lr'], updates[-1]['learning_rate'])
                after_warmup = seen[8:]
                self.assertTrue(all(a >= b for a, b in zip(after_warmup, after_warmup[1:])))
                self.assertLess(seen[-1], seen[8] * .2)

    def test_checkpoint_rejects_a_different_schedule(self):
        schedule = ContinuousSchedule(shape='polynomial', end_game=100, end_fraction=.009, exponent=.7)
        runtime = self.create(schedule)
        v2.Trainer(runtime).train(self.store(0), window=v5.DeclaredGameWindow(0, 20, 100))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'c.pt'
            v2.save_checkpoint(path, runtime)
            other = replace(runtime.v2_config, campaign=replace(schedule, exponent=.8))
            with self.assertRaises(ValueError):
                v2.load_checkpoint(path, enable_v5=True, expected_self_moves=True, v2_config=other)
            same = v2.load_checkpoint(path, enable_v5=True, expected_self_moves=True, v2_config=runtime.v2_config)
            self.assertEqual(same.v2_config.campaign, schedule)

    def test_fused_ledger_binds_the_declared_continuous_schedule(self):
        schedule = ContinuousSchedule(shape='power', end_game=40, end_fraction=.05, knee_game=10)
        runtime = self.create(schedule, warmup=3)
        reports = []
        for slot in range(2):
            window = v5.DeclaredGameWindow(20 * slot, 20 * (slot + 1), 40)
            report = v2.Trainer(runtime).train(self.store(slot), window=window)
            reports.append(dict(iteration=slot, games=20, training=dict(
                steps=report['steps'], rows=report['rows'], updates=len(report['updates']), lr_start=report['lr_start'],
                campaign_schedule=asdict(runtime.v2_config.campaign))))
        plan = SimpleNamespace(games=range(40), iterations=((SimpleNamespace(games=range(20)),),) * 2)
        persisted = json.loads(json.dumps(reports))
        policy = asdict(runtime.v2_config.lr_start)
        v2_fused._validate_lr_start_reports(runtime, persisted, plan, policy, base_campaign=schedule)
        with self.assertRaisesRegex(ValueError, 'eligible committed boundary|no step-down'):
            v2_fused._validate_lr_start_reports(runtime, persisted, plan, policy,
                                                base_campaign=replace(schedule, knee_game=11))
        with self.assertRaises(ValueError):
            v2_fused._validate_lr_start_reports(runtime, persisted, plan, policy)  # the default step schedule

    def test_cli_parses_and_guards_the_continuous_option(self):
        decay = json.dumps(dict(POLY, exponent=.7))
        base = ['--out', '/tmp/out', '--reference-run', '/tmp/ref', '--declaration', '/d.json', '--lr-start', 'sqrt',
                '--lr-warmup-updates', '24000']
        args = v2_fused.parse_args([*base, '--campaign-anneal', '--lr-decay', decay])
        self.assertEqual(args.lr_decay, ContinuousSchedule(**dict(POLY, exponent=.7)))
        args = v2_fused.parse_args([*base, '--campaign-anneal', '--lr-decay',
                                    'power:end_game=100000000,end_fraction=0.009,knee_game=51000000'])
        self.assertEqual(args.lr_decay, ContinuousSchedule(**POWER))
        self.assertEqual(v2_fused.parse_lr_decay('polynomial:end_game=100000000,end_fraction=0.009,exponent=0.6956'),
                         ContinuousSchedule(**POLY))
        with self.assertRaises(ValueError):
            v2_fused.parse_lr_decay('polynomial:end_game=100000000,end_game=5')
        for argv in ([*base, '--lr-decay', decay],
                     [*base, '--campaign-anneal', '--lr-decay', json.dumps(dict(POLY, shape='cosine'))],
                     [*base, '--campaign-anneal', '--lr-decay', '[1, 2]'],
                     [*base, '--campaign-anneal', '--lr-decay', decay, '--advance-campaign-step-at', '50000000']):
            with self.subTest(argv=argv[-1]), self.assertRaises(SystemExit):
                v2_fused.parse_args(argv)
        self.assertIsNone(v2_fused.parse_args([*base, '--campaign-anneal']).lr_decay)


if __name__ == '__main__':
    unittest.main()
