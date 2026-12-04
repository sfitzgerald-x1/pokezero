"""The fused production entry keeps learner acceleration options explicit."""
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from gpu_engine import v2_fused
from gpu_engine.v2_fused import argument_parser, parse_args, select_learner_precision
from pokezero import v5_run, v5_training


class LearnerOptionsTests(unittest.TestCase):
    def parse(self, *options):
        return argument_parser().parse_args([
            '--config', 'diagnostic.json', '--reference-run', 'reference', '--out', 'output', *options])

    def test_existing_commands_leave_both_options_disabled(self):
        args = self.parse()
        self.assertFalse(args.native_embedding_backward)
        self.assertFalse(args.fallback_random)
        self.assertEqual(args.mode, 'cudagraphs')

    def test_native_backward_does_not_enable_random_fallback(self):
        args = self.parse('--native-embedding-backward')
        self.assertTrue(args.native_embedding_backward)
        self.assertFalse(args.fallback_random)

    def test_random_fallback_can_be_selected_independently_for_controls(self):
        for native in (False, True):
            with self.subTest(native=native):
                args = self.parse('--fallback-random', *(['--native-embedding-backward'] if native else []))
                self.assertEqual(args.native_embedding_backward, native)
                self.assertTrue(args.fallback_random)


class FreezeOptionsTests(unittest.TestCase):
    def parse(self, *options):
        return parse_args(['--reference-run', 'reference', '--out', 'output', *options])

    def test_freeze_defaults_to_production_profile_only(self):
        self.assertFalse(self.parse().freeze_gc_after_warmup)
        self.assertTrue(self.parse('--profile', 'v2-production').freeze_gc_after_warmup)

    def test_explicit_gc_options_override_profile_default(self):
        self.assertTrue(self.parse('--freeze-gc-after-warmup').freeze_gc_after_warmup)
        self.assertFalse(self.parse('--profile', 'v2-production', '--no-freeze-gc-after-warmup').freeze_gc_after_warmup)


@dataclass(frozen=True)
class PlanFixture:
    train: v5_training.TrainConfig

    def manifest(self):
        return asdict(self)


class LearnerPrecisionTests(unittest.TestCase):
    def fixture(self):
        return dict(plan=PlanFixture(v5_training.TrainConfig(seed=23, precision='bfloat16')),
            declared=dict(declaration_sha256='original', recipe='R5'))

    def test_omitted_precision_preserves_original_plan_and_binding(self):
        context = self.fixture(); original = context['plan']; declared = dict(context['declared'])
        args = argument_parser().parse_args(['--reference-run', 'reference', '--out', 'output'])
        self.assertIsNone(args.learner_precision)
        self.assertIs(select_learner_precision(context, args.learner_precision), original)
        self.assertEqual(context['declared'], declared)

    def test_explicit_FP32_records_effective_plan_and_preserves_initial_train(self):
        context = self.fixture(); initial_train = context['plan'].train
        args = argument_parser().parse_args(['--reference-run', 'reference', '--out', 'output',
            '--learner-precision', 'float32'])
        plan = select_learner_precision(context, args.learner_precision)
        self.assertEqual(plan.train.precision, 'float32')
        self.assertEqual(initial_train.precision, 'bfloat16')
        self.assertEqual(context['declared']['recipe'], 'R5')
        self.assertEqual(context['declared']['declaration_sha256'], 'original')
        self.assertEqual(context['declared']['learner_precision'], 'float32')
        self.assertEqual(context['declared']['effective_plan_sha256'], v5_run._sha(plan.manifest()))

    def test_invalid_precision_refused_without_mutating_context(self):
        context = self.fixture(); original = context['plan']; declared = dict(context['declared'])
        with self.assertRaises(ValueError):
            select_learner_precision(context, 'float16')
        self.assertIs(context['plan'], original)
        self.assertEqual(context['declared'], declared)


class ResumeOptionsTests(unittest.TestCase):
    def test_adopted_prefix_preserves_old_report_horizon_and_checks_successor(self):
        from pokezero.v2_campaign_schedule import CampaignSchedule

        plan = SimpleNamespace(iterations=[(SimpleNamespace(games=range(20_000)),)] * 2)
        policy = dict(scaling='sqrt', warmup_updates=8000)
        campaign = CampaignSchedule()
        prefix = dict(rounds=1, previous_total_games=5_000_000)
        reports = []
        for index, horizon in enumerate((5_000_000, 40_000)):
            window = dict(start_game=index * 20_000, end_game=(index + 1) * 20_000, total_games=horizon)
            lr_start = dict(policy=policy, declared_window=window, start_update=index * 10,
                            end_update=(index + 1) * 10, start_row=index * 100, end_row=(index + 1) * 100)
            reports.append(dict(iteration=index, games=20_000, training=dict(updates=10, steps=(index + 1) * 10,
                                rows=(index + 1) * 100, lr_start=lr_start, campaign_schedule=asdict(campaign))))
        runtime = SimpleNamespace(v2_config=SimpleNamespace(campaign=campaign), cursor=dict(complete=True),
                                  window=v5_training.DeclaredGameWindow(**window), lr_start_origin=(10, 100),
                                  steps=20, rows=200)
        v2_fused._validate_lr_start_reports(runtime, reports, plan, policy, adopted_prefix=prefix)
        reports[0]['training']['lr_start']['declared_window']['total_games'] = 40_000
        with self.assertRaisesRegex(ValueError, 'report progress differs'):
            v2_fused._validate_lr_start_reports(runtime, reports, plan, policy, adopted_prefix=prefix)

    def test_require_resume_refuses_missing_out_before_initialization(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / 'new-output'
            with self.assertRaisesRegex(ValueError, 'needs a committed state.json'):
                v2_fused.main(['--config', 'unused', '--reference-run', 'unused', '--out', str(out), '--require-resume'])
            self.assertFalse(out.exists())

    def test_cooldown_resolves_only_committed_parent_and_does_not_touch_it(self):
        from pokezero.v2_campaign_schedule import CampaignSchedule

        with TemporaryDirectory() as directory:
            root = Path(directory)
            policy = dict(scaling='sqrt', warmup_updates=8000)
            snapshots = [v5_run.Snapshot(i, f'ckpt-{i}', f'{i + 2:064x}', f'actor-{i}', f'{i + 3:064x}', 'a'*64)
                         for i in range(-1, 100)]
            state = dict(snapshots=[asdict(snapshot) for snapshot in snapshots], lr_start=policy, row_order='file',
                         reports=[dict(iteration=i, training=dict(steps=240 * (i + 1), rows=980_000 * (i + 1),
                             lr_start=dict(declared_window=dict(end_game=20_000 * (i + 1))),
                             campaign_schedule=asdict(CampaignSchedule()))) for i in range(100)])
            manifest = root / 'state.json'
            original = v5_run._json(state).encode()
            manifest.write_bytes(original)
            last = snapshots[-1]
            parent = v2_fused.cooldown_parent(root, last.checkpoint_sha256, last.model_sha256, policy, 400_000)
            self.assertEqual(parent['origin'], (24000, 98_000_000, 2_000_000))
            self.assertEqual(parent['history'][0].iteration, 33)
            self.assertEqual(parent['snapshot'], last)
            with self.assertRaisesRegex(ValueError, 'declared campaign decision boundary'):
                v2_fused.cooldown_parent(root, snapshots[-2].checkpoint_sha256, last.model_sha256, policy, 400_000)
            self.assertEqual(manifest.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, 'distinct, non-nested'):
                v2_fused.main(['--config', 'unused', '--reference-run', 'unused', '--out', str(root / 'child'),
                               '--lr-start', 'sqrt', '--lr-warmup-updates', '8000', '--campaign-anneal',
                               '--cooldown-child', str(root), '--cooldown-parent-sha256', last.checkpoint_sha256])
            self.assertEqual(list(root.iterdir()), [manifest])

    def test_longer_cooldown_binds_parent_length_and_writer_mount(self):
        from pokezero.v2_campaign_schedule import CampaignSchedule

        with TemporaryDirectory() as directory:
            root = Path(directory)
            policy = dict(scaling='sqrt', warmup_updates=8000)
            parent = v5_run.Snapshot(674, 'checkpoint.pt', 'a' * 64, 'actor.npz', 'b' * 64, 'c' * 64)
            initial = v5_run.Snapshot(-1, 'initial.pt', 'd' * 64, 'initial.npz', 'e' * 64, parent.model_sha256)
            reports = [dict(iteration=i, training=dict(steps=240 * (i + 1), rows=980_000 * (i + 1),
                        lr_start=dict(declared_window=dict(end_game=20_000 * (i + 1))),
                        campaign_schedule=asdict(CampaignSchedule()))) for i in range(675)]
            state = dict(snapshots=[asdict(initial), asdict(parent)], lr_start=policy, row_order='file', reports=reports)
            receipt = dict(path='/out/checkpoint.pt.encoding.json', sha256='f' * 64)
            state['checkpoint_encoding_receipts'] = {parent.checkpoint_sha256: receipt}
            (root / 'state.json').write_text(v5_run._json(state))
            bound = v2_fused.cooldown_parent(root, parent.checkpoint_sha256, parent.model_sha256, policy, 1_500_000)
            self.assertEqual(bound['origin'][2], 13_500_000)
            self.assertEqual(bound['proof'], dict(receipt, path=str(root.resolve() / 'checkpoint.pt.encoding.json')))
            local = root / 'checkpoint.pt.encoding.json'
            local.write_text('{}')
            alias = root / 'writer' / local.name
            alias.parent.mkdir()
            alias.hardlink_to(local)
            receipt['path'] = str(alias)
            (root / 'state.json').write_text(v5_run._json(state))
            mounted = v2_fused.cooldown_parent(root, parent.checkpoint_sha256, parent.model_sha256, policy, 1_500_000)
            self.assertEqual(mounted['proof'], bound['proof'])
            with self.assertRaisesRegex(ValueError, 'cooldown duration differs'):
                v2_fused.cooldown_parent(root, parent.checkpoint_sha256, parent.model_sha256, policy, 400_000)
            receipt['path'] = '/out/other.pt.encoding.json'
            (root / 'state.json').write_text(v5_run._json(state))
            with self.assertRaisesRegex(ValueError, 'receipt does not belong'):
                v2_fused.cooldown_parent(root, parent.checkpoint_sha256, parent.model_sha256, policy, 1_500_000)

    def test_cooldown_checks_later_commits_and_all_adopted_parent_addresses(self):
        from pokezero.v2_campaign_schedule import CampaignSchedule
        from pokezero.v5_deferred_evaluation import evaluation_declaration_path

        def batch(start):
            return [dict(games=dict(game_count=1, stream_start=start, identity_seed_start=start, team_start=2*start),
                         constructor_seed=start, sampling_seed=start, gender_root_start=start)]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            policy = dict(scaling='sqrt', warmup_updates=1)
            initial = v5_run.Snapshot(-1, 'initial.pt', 'd' * 64, 'initial.npz', 'e' * 64, 'c' * 64)
            parent = v5_run.Snapshot(449, 'parent.pt', 'a' * 64, 'parent.npz', 'b' * 64, initial.model_sha256)
            later = v5_run.Snapshot(450, 'later.pt', 'f' * 64, 'later.npz', '0' * 64, initial.model_sha256)
            original = dict(iterations=[batch(i) for i in range(250)])
            successor = dict(iterations=original['iterations'][:100] + [batch(i) for i in range(1000, 5900)])
            digest = v5_run._sha(successor)
            state = dict(snapshots=[asdict(item) for item in (initial, parent, later)], lr_start=policy,
                         row_order='file', declaration_sha256=digest,
                         reports=[dict(iteration=i, training=dict(steps=i+1, rows=i+1,
                                      lr_start=dict(declared_window=dict(end_game=20_000*(i+1))),
                                      campaign_schedule=asdict(CampaignSchedule()))) for i in range(451)])
            state_path = root / 'state.json'
            state_path.write_text(v5_run._json(state))
            legacy = root / 'legacy-effective.json'
            legacy.write_text(v5_run._json(successor))

            def resolve(start, fallback=None):
                return v2_fused.cooldown_parent(root, parent.checkpoint_sha256, parent.model_sha256, policy, 1_000_000,
                    child_declaration=dict(iterations=[batch(start)]), parent_declaration_path=fallback)

            self.assertEqual(resolve(6000, legacy)['snapshot'], parent)
            with self.assertRaisesRegex(ValueError, 'reuses a committed or reserved parent'):
                resolve(1350, legacy)
            with self.assertRaisesRegex(ValueError, 'declaration differs'):
                legacy.write_text(v5_run._json(original))
                resolve(6000, legacy)

            (root / 'declaration.json').write_text(v5_run._json(original))
            version = evaluation_declaration_path(root, digest)
            version.parent.mkdir(parents=True)
            version.write_text(v5_run._json(successor))
            state['adopted_prefix'] = dict(rounds=100, previous_declaration_sha256=v5_run._sha(original))
            state['reports'].pop()
            state['snapshots'].pop()
            state_path.write_text(v5_run._json(state))
            with self.assertRaisesRegex(ValueError, 'reuses a committed or reserved parent'):
                resolve(1350)  # The first uncommitted main-line round after 9M.
            with self.assertRaisesRegex(ValueError, 'reuses a committed or reserved parent'):
                resolve(110)
            self.assertEqual(resolve(6000)['snapshot'], parent)


if __name__ == '__main__':
    unittest.main()


class ForkOptionsTests(unittest.TestCase):
    """2026-11-30 forks from main-100M: re-warmed LR, frozen opponent and learner dropout flags."""

    def parse(self, *options):
        return parse_args(['--reference-run', 'reference', '--out', 'output', '--lr-start', 'sqrt',
                           '--lr-warmup-updates', '24000', '--campaign-anneal', *options])

    def test_fork_flags_go_together_on_a_cooldown_child(self):
        child = ('--cooldown-child', 'parent', '--cooldown-parent-sha256', 'a' * 64)
        args = self.parse(*child, '--fork-lr', '3.54e-5', '--fork-hold-games', '9000000', '--fork-final-lr', '3.45e-6',
                          '--frozen-opponent', '--learner-dropout', '0')
        self.assertEqual((args.fork_lr, args.fork_hold_games, args.fork_final_lr, args.frozen_opponent,
                          args.learner_dropout), (3.54e-5, 9_000_000, 3.45e-6, True, 0.))
        defaults = self.parse(*child)
        self.assertEqual((defaults.fork_lr, defaults.frozen_opponent, defaults.learner_dropout), (None, False, None))
        for options in (('--fork-lr', '1e-5'),
                        (*child, '--fork-lr', '1e-5', '--fork-hold-games', '10'),
                        (*child, '--fork-lr', '0', '--fork-hold-games', '10', '--fork-final-lr', '1e-6'),
                        ('--frozen-opponent',),
                        ('--learner-dropout', '1'),
                        ('--learner-dropout', '-0.1')):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.parse(*options)
        self.assertEqual(self.parse('--learner-dropout', '0').learner_dropout, 0.)


class BranchOptionsTests(unittest.TestCase):
    """2026-12-01 R2 forks: branch, learner-only loss override and row permutation options."""

    def parse(self, *options):
        return parse_args(['--declaration', 'declaration.json', '--reference-run', 'reference', '--out', 'output',
                           *options])

    def test_branch_flags_go_together(self):
        branch = ('--branch-from', 'source', '--branch-round', '1750', '--branch-checkpoint-sha256', 'f' * 64)
        args = self.parse(*branch, '--require-resume')
        self.assertEqual((args.branch_from, args.branch_round, args.branch_checkpoint_sha256),
                         ('source', 1750, 'f' * 64))
        defaults = self.parse()
        self.assertEqual((defaults.branch_from, defaults.loss_override, defaults.row_permutation_seed), (None, {}, None))
        for options in (branch[:2], branch[:4], (*branch[:4], '--branch-checkpoint-sha256', 'xyz'),
                        ('--branch-from', 'source', '--branch-round', '0', '--branch-checkpoint-sha256', 'f' * 64)):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.parse(*options)
        with self.assertRaises(SystemExit):
            parse_args(['--config', 'c.json', '--reference-run', 'r', '--out', 'o', *branch])

    def test_loss_override_names_known_coefficients_once(self):
        args = self.parse('--loss-override', 'uniform_kl_coefficient=0', '--loss-override', 'entropy_coefficient=0.00735')
        self.assertEqual(args.loss_override, dict(entropy_coefficient=0.00735, uniform_kl_coefficient=0.))
        self.assertEqual(list(args.loss_override), ['entropy_coefficient', 'uniform_kl_coefficient'])
        for options in (('--loss-override', 'value_weight=1'), ('--loss-override', 'entropy_coefficient=-1'),
                        ('--loss-override', 'entropy_coefficient=nan'), ('--loss-override', 'entropy_coefficient=x'),
                        ('--loss-override', 'entropy_coefficient=1', '--loss-override', 'entropy_coefficient=2')):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.parse(*options)

    def test_row_permutation_seed(self):
        self.assertEqual(self.parse('--row-permutation-seed', '1').row_permutation_seed, 1)
        with self.assertRaises(SystemExit):
            self.parse('--row-permutation-seed', '-1')

    def test_override_reaches_the_runtime_loss_without_touching_the_plan_check(self):
        from pokezero.v5_loss import V5LossConfig
        declared = V5LossConfig(arm='B', entropy_coefficient=0.0147, uniform_kl_coefficient=0.01)
        changed = v2_fused.replace(declared, entropy_coefficient=0.00735, uniform_kl_coefficient=0.)
        self.assertEqual((changed.entropy_coefficient, changed.uniform_kl_coefficient, changed.value_weight),
                         (0.00735, 0., declared.value_weight))

class BehaviorCountTests(unittest.TestCase):
    def test_counts_sampled_contested_rows_by_band_and_sum_over_ranks(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch required')
        tensors = dict(action_probabilities=torch.tensor([0.005, 0.015, 0.03, 0.5, 1.0, 0.01], dtype=torch.float64),
                       training_weights=torch.tensor([1., 1., 1., 1., 1., 0.]),
                       ppo_advantage_mask=torch.tensor([True, True, True, True, True, True]),
                       legal_action_mask=torch.tensor([[1, 1], [1, 1], [1, 1], [1, 1], [1, 0], [1, 1]], dtype=torch.bool))
        counts = v2_fused.behavior_counts(tensors)
        self.assertEqual({k: v for k, v in counts.items() if k != 'contested_neg_log_p_sum'},
                         {'trainable': 5, 'sampled': 5, 'contested': 4, 'contested_p_lt_0.01': 1,
                          'contested_p_lt_0.02': 2, 'contested_p_lt_0.05': 3})
        import math
        self.assertAlmostEqual(counts['contested_neg_log_p_sum'],
                               -(math.log(0.005) + math.log(0.015) + math.log(0.03) + math.log(0.5)), places=9)
        from gpu_engine.v2_distributed import Distribution
        distribution = Distribution(0, 1, None)
        distribution.games_by_round = [4]
        rank = dict(snapshot=dict(iteration=0), training=dict(steps=1, rows=1), games=4, rows=6, iteration=0,
                    dispositions={}, opponents={}, iteration_seconds=1., steady_seconds=1., phase_seconds={},
                    audit=[], games_matching_reference=None, behavior=counts, layout=dict(batches=1))
        combined = distribution.reduce_report(rank)
        self.assertEqual(combined['behavior'], counts)
        self.assertEqual(combined['layout'], dict(batches=1))

class ChainedForkTests(unittest.TestCase):
    """2026-11-30 continuation of a completed re-warmed fork (dropout-off main line from FIX at 110M)."""

    def test_chained_parent_resolves_fork_final_checkpoint_with_global_history(self):
        from pokezero.v2_campaign_schedule import CampaignSchedule, CheckpointAnchor, Cooldown

        policy = dict(scaling='sqrt', warmup_updates=8000)
        model = 'c' * 64
        with TemporaryDirectory() as directory:
            ancestor_root, fork_root = Path(directory, 'ancestor'), Path(directory, 'fork')
            ancestor_root.mkdir(); fork_root.mkdir()
            main = [v5_run.Snapshot(i, f'ckpt-{i}', f'{i + 2:064x}', f'actor-{i}', f'{i + 9000:064x}', model)
                    for i in range(-1, 5000)]
            main_reports = [dict(iteration=i, training=dict(steps=240 * (i + 1), rows=980 * (i + 1),
                                 lr_start=dict(declared_window=dict(end_game=20_000 * (i + 1))),
                                 campaign_schedule=asdict(CampaignSchedule()))) for i in range(5000)]
            (ancestor_root / 'state.json').write_text(v5_run._json(dict(
                snapshots=[asdict(s) for s in main], lr_start=policy, row_order='file', reports=main_reports)))
            ancestor = v2_fused.cooldown_parent(ancestor_root, main[-1].checkpoint_sha256, model, policy, 10_000_000)
            binding = dict(snapshot=asdict(ancestor['snapshot']), origin=list(ancestor['origin']),
                           history_sha256=v5_run._sha(ancestor['history']))
            steps, rows = ancestor['origin'][:2]
            fork_campaign = CampaignSchedule((50_000_000, 75_000_000), Cooldown(
                CheckpointAnchor(main[-1].checkpoint_sha256, 100_000_000, steps, 1e-6), 110_000_000,
                hold_rate=3.54e-5, hold_end_game=108_000_000, final_rate=3.45e-6), final_cooldown=None)
            own = [v5_run.Snapshot(i, f'artifacts/train-{i}', f'{i + 20000:064x}', f'artifacts/actor-{i}',
                                   f'{i + 30000:064x}', model) for i in range(500)]
            fork_reports = [dict(iteration=i, training=dict(
                steps=steps + 10 * (i + 1), rows=rows + 50 * (i + 1),
                lr_start=dict(declared_window=dict(end_game=100_000_000 + 20_000 * (i + 1))),
                campaign_schedule=asdict(fork_campaign))) for i in range(500)]
            fork_state = dict(snapshots=[asdict(v2_fused.replace(main[-1], iteration=-1)), *map(asdict, own)],
                              lr_start=policy, row_order='file', reports=fork_reports, cooldown_parent=binding,
                              campaign_schedule=asdict(fork_campaign))
            state_path = fork_root / 'state.json'
            state_path.write_text(v5_run._json(fork_state))
            final = own[-1]

            def resolve(snapshot=final, games=40_000_000, ancestor_root=ancestor_root):
                return v2_fused.cooldown_parent(fork_root, snapshot.checkpoint_sha256, model, policy, games,
                                                ancestor_root=ancestor_root)

            chained = resolve()
            self.assertEqual(chained['snapshot'], v2_fused.replace(final, iteration=5499))
            self.assertEqual(chained['origin'], (steps + 5000, rows + 25000, 110_000_000))
            self.assertEqual(chained['campaign'], fork_campaign)
            self.assertEqual(chained['ancestor'], binding)
            history = chained['history']
            self.assertEqual(len(history), len(ancestor['history']) + 1 + 499)
            self.assertEqual([item.iteration for item in history[-501:-498]], [4998, 4999, 5000])
            self.assertEqual(history[-1], v2_fused.replace(own[-2], iteration=5498))
            self.assertEqual(chained['roots'][main[-1].archive_sha256], ancestor_root.resolve())
            self.assertEqual(chained['roots'][main[100].archive_sha256], ancestor_root.resolve())
            self.assertEqual(chained['roots'][own[0].archive_sha256], fork_root.resolve())
            self.assertEqual(chained['roots'][final.archive_sha256], fork_root.resolve())
            with self.assertRaisesRegex(ValueError, 'needs its --fork-ancestor'):
                resolve(ancestor_root=None)
            with self.assertRaisesRegex(ValueError, 'final checkpoint of its completed fork'):
                resolve(snapshot=own[-2])
            with self.assertRaisesRegex(ValueError, 'cooldown duration differs'):
                resolve(games=10_000_000)
            with self.assertRaisesRegex(ValueError, 'applies only to a parent that is itself a fork'):
                v2_fused.cooldown_parent(ancestor_root, main[-1].checkpoint_sha256, model, policy, 10_000_000,
                                         ancestor_root=fork_root)
            fork_state['cooldown_parent'] = dict(binding, history_sha256='0' * 64)
            state_path.write_text(v5_run._json(fork_state))
            with self.assertRaisesRegex(ValueError, 'does not reproduce the parent fork binding'):
                resolve()

    def test_fork_ancestor_needs_a_cooldown_child(self):
        base = ['--reference-run', 'reference', '--out', 'output', '--lr-start', 'sqrt', '--lr-warmup-updates',
                '24000', '--campaign-anneal']
        with self.assertRaises(SystemExit):
            parse_args([*base, '--fork-ancestor', 'ancestor'])
        args = parse_args([*base, '--cooldown-child', 'parent', '--cooldown-parent-sha256', 'a' * 64,
                           '--fork-ancestor', 'ancestor'])
        self.assertEqual(args.fork_ancestor, 'ancestor')
