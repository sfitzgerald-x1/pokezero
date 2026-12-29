"""CPU-only specialize admission with tiny real checkpoints and committed parent snapshots."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import jax.numpy as j
import numpy as np
import torch

from gpu_engine import mixture_actor, v2_fused as fused, v5_model
from pokezero import set_source_mixture as mixtures, v2_fused_state as state
from pokezero import v2_trainer as trainer, v5_run as run, v5_training
from pokezero.shared_gen3_vocab import apply_format_rows
from pokezero.v2_campaign_schedule import campaign_from_dict, stable_trunk
from tools import build_multimeta_plan as builder
import test_multimeta_train_foundation as foundation
import test_multimeta_pool_and_perf as history
import test_v5_run_token_backward as plans
from test_v2_lr_start import POLICY, fixture
from test_v2_trainer import store_of, varied_batch
from _torch_state import torch_state_module_setup

setUpModule = torch_state_module_setup()
ROUND = 20_000


def batch(i):
    start = i * ROUND
    return [dict(games=dict(game_count=ROUND, team_start=2 * start, stream_start=start, identity_seed_start=start),
                 constructor_seed=start, sampling_seed=start, gender_root_start=start)]


def entry(snapshot):
    return dict(completed_round=snapshot.iteration + 1, archive_sha256=snapshot.archive_sha256,
                checkpoint_sha256=snapshot.checkpoint_sha256)


class FrozenTests(unittest.TestCase):
    version = None

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (cls.root / 'artifacts').mkdir()
        model, loss, train, config, _ = fixture()
        if cls.version is None:
            cls.enterClassContext(foundation.lineages(model))
        config = replace(config, campaign=stable_trunk())
        formats = (mixtures.MixtureFormat('gen3-older', foundation.HISTORICAL, 3),
                   mixtures.MixtureFormat('gen3-newer', foundation.TARGET if cls.version is None else 'sets-2079c747', 1))
        child_mix = foundation.mixture_for(model, formats=formats, condition=True, block_games=5000)
        trunk_mix = replace(child_mix, formats=tuple(replace(f, weight=1) for f in child_mix.formats))
        common = dict(model=model, self_moves=True, set_posterior_law=cls.version, mechanics_revision=foundation.MECHANICS)
        cls.trunk = NS(**common, **foundation.training_fields('trunk', games=9 * ROUND), set_source_mixture=trunk_mix)
        cls.document = dict(model=model.metadata(), self_moves=True, mechanics_revision=foundation.MECHANICS,
                            run_id='trunk', pool_sha256=cls.trunk.pool_sha256, iterations=[batch(i) for i in range(9)])
        mixtures.write_declaration(cls.document, trunk_mix)
        from pokezero.mixture_layers import fields
        cls.document.update(fields(trunk_mix, foundation.MECHANICS, cls.version))
        cls.trunk.manifest = lambda: cls.document
        (cls.root / 'declaration.json').write_text(run._json(cls.document))
        runtime = trainer.create(model, loss, train, config, enable_v5=True, self_moves=True, device='cpu',
                                 mechanics_revision=foundation.MECHANICS, set_source_mixture=trunk_mix,
                                 set_posterior_law=cls.version)
        cls.snapshots = [run.Snapshot(-1, 'init.pt', '1'*64, 'init.npz', '2'*64, run._sha(model.metadata()))]
        cls.pointers = {}
        end = 0
        for i in range(9):
            store = store_of(varied_batch(seed=i), model, loss, segments=(5, 4), store_id=f'parent-{i}')
            window = v5_training.DeclaredGameWindow(i * ROUND, (i + 1) * ROUND, 9 * ROUND)
            trainer.Trainer(runtime).train(store, window=window)
            snapshot, receipt = cls.export(cls.root, runtime, cls.trunk, i, [])
            cls.snapshots.append(snapshot)
            report = dict(iteration=i, snapshot=asdict(snapshot), training=dict(steps=runtime.steps, rows=runtime.rows,
                          lr_start=dict(declared_window=asdict(window))))
            end = state.append_round(cls.root, end, report, receipt)
            cls.pointers[i + 1] = dict(declaration_sha256=run._sha(cls.document), row_order='file', lr_start=asdict(POLICY),
                round_ledger=dict(schema=state.SCHEMA, completed_rounds=i + 1, committed_bytes=end,
                                  initializer=asdict(cls.snapshots[0]), latest_snapshot=asdict(snapshot)))
        cls.cut = cls.snapshots[8]
        cls.recipe = dict(parent=dict(games=8 * ROUND, checkpoint_sha256=cls.cut.checkpoint_sha256),
                          frozen_ancestors=list(map(entry, cls.snapshots[1:9])))
        cls.pool = builder.ancestor_pool(cls.recipe, cls.trunk)
        cls.child = history.campaign(**common, **foundation.training_fields('child'), set_source_mixture=child_mix,
                                     opponent_pool=cls.pool, historical_anchor_slots=0, loss=loss, train=train)
        cls.child.iterations = tuple((NS(games=foundation.Games(2 * i * ROUND, ROUND)),) for i in (10, 11))
        cls.child_doc = dict(run_id='child', model=model.metadata(), mechanics_revision=foundation.MECHANICS,
                             self_moves=True, iterations=[batch(10), batch(11)], opponent_pool=cls.pool.metadata())
        mixtures.write_declaration(cls.child_doc, child_mix)
        cls.child_doc.update(fields(child_mix, foundation.MECHANICS, cls.version))
        parent = cls.resolve()
        cls.config = replace(config, campaign=None)
        specialized = cls.specialize(parent)
        cls.out = cls.root / 'child'
        (cls.out / 'artifacts').mkdir(parents=True)
        binding = state.specialize_binding(parent, optimizer='carry', lr_schedule='carry')
        (cls.out / state.PARENT_RECEIPT).write_text(run._json(binding))
        cls.first = fused.publish_specialized_initializer(cls.out, specialized, cls.child, binding, None,
            model_sha256=cls.cut.model_sha256, run_declaration=fused._run_declaration(cls.child),
            lineage=[parent['frozen_identity']])

    @classmethod
    def specialize(cls, parent):
        return trainer.load_specialized(cls.root / cls.cut.checkpoint, parent_checkpoint_sha256=cls.cut.checkpoint_sha256,
            parent_declaration=parent['declaration'], optimizer='carry', lr_schedule='carry', model_config=cls.child.model,
            loss_config=cls.child.loss, train_config=cls.child.train, v2_config=cls.config, device='cpu', self_moves=True,
            set_source=None, mechanics_revision=foundation.MECHANICS, set_source_mixture=cls.child.set_source_mixture,
            set_posterior_law=cls.version, start_game=parent['origin'][2], end_game=10 * ROUND, linear_tail=1e-6)

    @staticmethod
    def export(root, runtime, plan, i, lineage, *, parent_checkpoint_sha256=None):
        suffix = f'-{i:032x}'
        pt, actor = f'artifacts/train-{i}{suffix}.pt', f'artifacts/actor-{i}{suffix}.npz'
        receipt = trainer.save_checkpoint(root / pt, runtime, run_declaration=fused._run_declaration(plan))
        meta = mixture_actor.export(root / pt, root / actor,
                                    plan=plan, trained_from=lineage, expected_checkpoint_sha256=receipt['sha256'],
                                    parent_checkpoint_sha256=parent_checkpoint_sha256)
        return run.Snapshot(i, pt, receipt['sha256'], actor, meta['weights_archive_sha256'],
                            run._sha(plan.model.metadata())), receipt['encoding_receipt']

    @classmethod
    def resolve(cls, completed=9, *, pointer=None, **changes):
        (cls.root / 'state.json').write_text(run._json(cls.pointers[completed] if pointer is None else pointer))
        return fused.specialize_parent(cls.root, cls.cut.checkpoint_sha256, asdict(POLICY), carry_schedule=True,
            parent_games=8 * ROUND, parent_declaration_identity=state.declaration_identity(cls.document),
            child_declaration=dict(cls.child_doc, **changes))

    def test_cold_reload_rollback_and_initializer(self):
        first = fused.load_actor(self.child, self.first, self.out)
        with np.load(self.out / self.first.archive, allow_pickle=False) as archive:
            metadata = json.loads(archive['metadata_json'].tobytes())
        self.assertEqual(metadata['parent_checkpoint_sha256'], self.cut.checkpoint_sha256)
        self.assertNotEqual(self.first.archive_sha256, self.cut.archive_sha256)
        rows = {name: i + 1 for i, name in enumerate(self.trunk.set_source_mixture.conditioning_ids)}
        child_rows = np.array([rows[name] for name in self.child.set_source_mixture.conditioning_ids])
        n = len(child_rows)
        ids = apply_format_rows(np.zeros((n, 1, 29, 41), np.int32), child_rows)
        inputs = dict(categorical_ids=j.asarray(ids), numeric_features=j.zeros((n, 1, 29, 132), j.float32),
                      token_type_ids=j.broadcast_to(j.asarray(v5_model.TOKEN_ROLES, j.int32), (n, 1, 29)),
                      attention_mask=j.ones((n, 1, 29), bool), history_mask=j.ones((n, 1), bool))
        for completed in (9, 8):
            parent = self.resolve(completed)
            binding = state.specialize_binding(parent, optimizer='carry', lr_schedule='carry')
            self.assertEqual(state.read_specialize_receipt(self.out, binding, committed=True), asdict(self.first))
            binding['frozen_ancestors'].reverse()
            with self.assertRaises(ValueError):
                state.read_specialize_receipt(self.out, binding, committed=True)
            bank = mixture_actor.load_frozen_ancestors(self.child, parent)
            self.assertEqual(list(bank), [a.archive_sha256 for a in self.pool.frozen])
            self.assertNotIn(self.first.archive_sha256, bank)
            for params in bank.values():
                self.assertTrue(v5_model.forward(params, inputs, self.child.model).valid.all().item())
            for key in first:
                self.assertTrue(j.array_equal(first[key], bank[self.cut.archive_sha256][key]))
        with self.assertRaises(ValueError):
            self.resolve(7)
        with self.assertRaises(ValueError):
            fused.add_outsider_roots(self.pool.frozen, self.root, {self.cut.archive_sha256: self.root})
        for inherited in ((), [parent['frozen_identity']]):
            with self.assertRaisesRegex(ValueError, 'set-source mixture'):
                fused.load_actor(self.child, self.cut, self.root, inherited=inherited)

    def test_flattened_parent_is_refused(self):
        self.resolve()
        flattened = state.read_state(self.root)
        del flattened['round_ledger']
        with self.assertRaisesRegex(ValueError, 'round_ledger'):
            self.resolve(pointer=flattened)

    def test_committed_child_cold_resume(self):
        pins = self.pool.frozen_ancestors
        args = fused.parse_args(['--require-resume', '--out', str(self.out), '--declaration', 'child',
            '--declaration-sha256', run._sha(self.child_doc), '--reference-run', str(self.root),
            '--cooldown-child', str(self.root), '--cooldown-parent-sha256', self.cut.checkpoint_sha256,
            '--fork-mode', 'specialize', '--fork-parent-identity', pins.parent_identity,
            '--fork-parent-games', str(pins.parent_games), '--fork-optimizer', 'carry', '--fork-lr-schedule', 'carry',
            '--lr-start', POLICY.scaling, '--lr-warmup-updates', str(POLICY.warmup_updates), '--campaign-anneal',
            '--fork-linear-tail', '--fork-tail-end-lr', '1e-6'])
        self.assertEqual(fused.admit_frozen_outsiders(self.child, args), self.root)
        with self.assertRaisesRegex(ValueError, '--fork-lr-schedule carry'):
            pins.check_launch(NS(**dict(vars(args), fork_lr_schedule='reset')))
        with self.assertRaisesRegex(ValueError, '--require-resume'):
            fused._read_resume_manifest(self.out, args)

        def train(runtime, i):
            store = store_of(varied_batch(seed=10 + i), self.child.model, self.child.loss,
                             segments=(5, 4), store_id=f'child-{i}')
            window = v5_training.DeclaredGameWindow((8 + i) * ROUND, (9 + i) * ROUND, 10 * ROUND)
            return trainer.Trainer(runtime).train(store, window=window)

        parent = self.resolve()
        bank = mixture_actor.load_frozen_ancestors(self.child, parent)
        live = self.specialize(parent)
        result = train(live, 0)
        snapshot, receipt = self.export(self.out, live, self.child, 0, [parent['frozen_identity']],
                                        parent_checkpoint_sha256=self.cut.checkpoint_sha256)
        campaign = asdict(live.v2_config.campaign)
        training = dict(steps=live.steps, rows=live.rows, updates=len(result['updates']),
                        lr_start=result['lr_start'], campaign_schedule=campaign)
        report = dict(iteration=0, games=ROUND, snapshot=asdict(snapshot), training=training)
        end = state.append_round(self.out, 0, report, receipt)
        binding = json.loads((self.out / state.PARENT_RECEIPT).read_bytes())
        pointer = dict(declaration_sha256=run._sha(self.child_doc), row_order='file', lr_start=asdict(POLICY),
            cooldown_parent=binding, campaign_schedule=campaign, round_ledger=dict(schema=state.SCHEMA,
                completed_rounds=1, committed_bytes=end, initializer=asdict(self.first), latest_snapshot=asdict(snapshot)))
        (self.out / 'state.json').write_text(run._json(pointer))

        saved = fused._read_resume_manifest(self.out, args)
        parent = self.resolve(8)
        expected = state.specialize_binding(parent, optimizer=args.fork_optimizer, lr_schedule=args.fork_lr_schedule)
        for changed in (dict(expected, optimizer='reset'), dict(expected, lr_schedule='reset'),
                        dict(expected, frozen_ancestors=expected['frozen_ancestors'][::-1])):
            with self.assertRaisesRegex(ValueError, 'parent binding'):
                fused._check_resume_bindings(saved, args.declaration_sha256, asdict(args.lr_start), changed)
        fused._check_resume_bindings(saved, args.declaration_sha256, asdict(args.lr_start), expected)
        self.assertEqual(saved['snapshots'][0], state.read_specialize_receipt(self.out, expected, committed=True))
        restored = [run.Snapshot(**s) for s in saved['snapshots']]
        latest = restored[-1]
        schedule = campaign_from_dict(saved['campaign_schedule'])
        state.check_linear_tail_resume(schedule.cooldown, args.fork_tail_end_lr)
        cold = fused._load_committed_checkpoint(self.out / latest.checkpoint, latest.checkpoint_sha256,
            saved['reports'], args, enable_v5=True, device='cpu', v2_config=replace(self.config, campaign=schedule),
            expected_model_config=self.child.model, expected_loss_config=self.child.loss,
            expected_train_config=self.child.train, expected_self_moves=True, mechanics_revision=foundation.MECHANICS,
            set_source_mixture=self.child.set_source_mixture, set_posterior_law=self.version)
        fused._validate_lr_start_reports(cold, saved['reports'], self.child, asdict(args.lr_start),
                                         origin=parent['origin'], initial_campaign=schedule)
        reloaded = mixture_actor.load_frozen_ancestors(self.child, parent)
        self.assertEqual(list(reloaded), list(bank))
        for digest, params in bank.items():
            self.assertEqual(reloaded[digest].keys(), params.keys())
            for key, value in params.items():
                self.assertTrue(j.array_equal(reloaded[digest][key], value))

        def draws(current, past):
            slots = run.opponent_history(self.child, current, past)
            start = self.child_doc['iterations'][current.iteration + 1][0]['games']['stream_start']
            return [run.assignment(self.child, NS(stream_id=start + i), i, current, past, history=slots)
                    for i in range(1024)]

        actual = draws(latest, restored[:-1])
        self.assertEqual(actual, draws(snapshot, [self.first]))
        self.assertTrue(set(self.pool.frozen) <= {d['opponent'] for d in actual})
        before = cold.steps, cold.rows
        self.assertEqual(before, (live.steps, live.rows))
        uninterrupted, resumed = train(live, 1), train(cold, 1)
        self.assertEqual(resumed['lr_start'], uninterrupted['lr_start'])
        self.assertEqual((cold.steps, cold.rows, cold.window), (live.steps, live.rows, live.window))
        self.assertGreater(cold.steps, before[0])
        self.assertGreater(cold.rows, before[1])
        self.assertEqual(cold.window.end_game, 10 * ROUND)
        for key, value in live.model.state_dict().items():
            self.assertTrue(torch.equal(cold.model.state_dict()[key], value), key)

    def test_declaration_drift(self):
        model = json.loads(run._json(self.child_doc['model']))
        labels = model['label_vocabulary']
        for change in (dict(self_moves=False), dict(mechanics_revision='0'*40), dict(run_id='trunk'),
                       dict(model=dict(model, width=model['width'] * 2)),
                       dict(model=dict(model, category_vocabulary_sha256='0'*64)),
                       dict(model=dict(model, label_vocabulary=dict(labels, moves=labels['moves'][::-1])))):
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                self.resolve(**change)
        path = self.root / 'declaration.json'
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.write_text(run._json(dict(self.document, run_id='another')))
        with self.assertRaisesRegex(ValueError, 'declaration differs'):
            self.resolve()

    def test_archive_and_checkpoint_admission_on_every_launch(self):
        for relative in (self.snapshots[3].archive, self.snapshots[3].checkpoint):
            path = self.root / relative
            saved = self.root / path.name
            path.rename(saved)
            try:
                with self.assertRaises(ValueError):
                    self.resolve()
                path.symlink_to(saved)
                with self.assertRaises(ValueError):
                    self.resolve()
                path.unlink()
                path.hardlink_to(saved)
                with self.assertRaises(ValueError):
                    self.resolve()
                path.unlink()
                path.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    mixture_actor.load_frozen_ancestors(self.child, self.resolve())
            finally:
                saved.replace(path)

    def test_rehashed_archive_still_requires_the_exact_trunk_and_checkpoint(self):
        parent = self.resolve()
        snapshot, proof = parent['frozen'][0]
        path = self.root / snapshot.archive
        self.addCleanup(path.write_bytes, path.read_bytes())
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        meta = json.loads(arrays.pop('metadata_json').tobytes())
        for change in (dict(training_identity=dict(meta['training_identity'], run_id='other')),
                       dict(trained_from=None), dict(trained_from=[parent['frozen_identity']]),
                       dict(checkpoint_metadata_sha256='a'*64), dict(self_moves=False),
                       {mixtures.KEY: self.child.set_source_mixture.document(),
                        mixtures.SHA_KEY: self.child.set_source_mixture.sha256}):
            metadata = np.frombuffer(run._json(dict(meta, **change)).encode(), np.uint8)
            np.savez(path, metadata_json=metadata, **arrays)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            pin = replace(self.pool.frozen[0], archive_sha256=digest)
            pool = replace(self.pool, frozen=(pin, *self.pool.frozen[1:]))
            listed = [(replace(snapshot, archive_sha256=digest), proof), *parent['frozen'][1:]]
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                mixture_actor.load_frozen_ancestors(NS(**dict(vars(self.child), opponent_pool=pool)),
                                                    dict(parent, frozen=listed))

    def test_duplicate_and_unowned_paths(self):
        self.resolve()
        ledger = state.read_state(self.root)
        for path in (ledger['snapshots'][2]['archive'], '../other.npz', 'artifacts/*.npz'):
            ledger['snapshots'][1]['archive'] = path
            ledger['reports'][0]['snapshot'] = ledger['snapshots'][1]
            with self.assertRaisesRegex(ValueError, 'artifact paths'):
                fused._frozen_parent_slots(self.root, ledger, self.document, self.child_doc,
                    [run.Snapshot(**s) for s in ledger['snapshots']], self.cut, self.trunk.set_source_mixture)

    def test_round_pins(self):
        with self.assertRaisesRegex(ValueError, 'checkpoint progress'):
            mixture_actor.verify_parent_checkpoint(self.root, self.snapshots[9], self.trunk.set_source_mixture,
                foundation.MECHANICS, True, None, dict(start_game=7 * ROUND, end_game=8 * ROUND, total_games=9 * ROUND))
        entries = self.recipe['frozen_ancestors']
        for change in (entry(self.snapshots[9]), entry(self.snapshots[0]), dict(completed_round=True),
                       dict(archive_sha256='bad'), *({k: v} for k, v in entries[1].items())):
            with self.subTest(change=change), self.assertRaises(ValueError):
                builder.ancestor_pool(dict(self.recipe, frozen_ancestors=[dict(entries[0], **change), *entries[1:]]),
                                      self.trunk)
        for key in ('archive_sha256', 'checkpoint_sha256'):
            document = self.pool.metadata()
            document['frozen'][0][key] = 'a'*64
            with self.assertRaisesRegex(ValueError, 'committed parent round'):
                self.resolve(opponent_pool=document)

    def test_round_zero_and_child_only_windows(self):
        plan = history.campaign(opponent_pool=self.pool, historical_anchor_slots=0)
        previous = {}
        for completed in (0, 4, 100, 8300, 4):
            current, past = history.history(completed)
            slots = run.opponent_history(plan, current, past)
            self.assertEqual(slots[24:], self.pool.frozen)
            self.assertEqual([s.iteration for s in slots[16:24] if s],
                             list(range(max(0, completed - 9), completed - 1)))
            self.assertEqual(sum(s is not None for s in slots[:16]), {0: 0, 4: 0, 100: 1, 8300: 16}[completed])
            draws = [run.assignment(plan, NS(stream_id=i), i, current, past, history=slots) for i in range(1024)]
            self.assertTrue(set(self.pool.frozen) <= {d['opponent'] for d in draws})
            encoded = run._json(draws)
            self.assertEqual(previous.setdefault(completed, encoded), encoded)
        plain = history.campaign()
        self.assertEqual(run._json(run.opponent_history(plain, current, past)), run._json((None,) * 8 + past[1:]))
        self.assertFalse(any(run.assignment(plain, NS(stream_id=i), i, self.first, ())['opponent_kind']
                             != 'SELFPLAY' for i in range(128)))


class DeclarationTests(unittest.TestCase):
    def test_checked_plan_and_resume_arguments(self):
        fixture_plan = plans.PlanTests()
        self.addCleanup(fixture_plan.doCleanups)
        fixture_plan.setUp()
        with foundation.lineages():
            base = fixture_plan.compact
            rounds = tuple(n * 50 for n in (76, 88, 100, 108, 116, 120, 128, 135))
            entries = [entry(history.snapshot(n - 1)) for n in rounds]
            child = dict(parent=dict(games=135_000_000, checkpoint_sha256=entries[-1]['checkpoint_sha256']),
                         row_permutation_seed=73,
                         frozen_ancestors=entries, optimizer='carry', lr_schedule='carry', tail_end_lr=1e-6, out='child')
            pool = builder.ancestor_pool(child, base)
            plan = replace(base, set_source_mixture=foundation.mixture_for(base.model, block_games=5000),
                           mechanics_revision=foundation.MECHANICS, pool_addressing='packed', fork_tail_end_lr=1e-6,
                           row_permutation_seed=73,
                           opponent_pool=pool, historical_anchor_slots=0, historical_window=32)
            document = fixture_plan.declaration(plan)
            self.assertEqual(fixture_plan.read(document), plan)
            recipe = dict(trunk=dict(out='parent', games=135_000_000), specialize=child,
                          launch=dict(recipe=None, lr_scaling='sqrt', lr_warmup_updates=8),
                          options=dict(learner_matmul_precision=None))
            argv = builder.launch_argv(recipe, 'specialize', [dict(path='file', sha256=run._sha(document))]*2,
                                       trunk_identity=pool.frozen_ancestors.parent_identity)
            builder.check_argv(argv, plan)
            builder.check_argv([*argv, '--require-resume'], plan)
            for key, value in (('--reference-run', 'other'), ('--fork-parent-games', '150000000'),
                               ('--fork-parent-identity', 'f'*64), ('--cooldown-parent-sha256', 'f'*64),
                               ('--declaration-sha256', 'f'*64), ('--fork-optimizer', 'reset')):
                changed = argv.copy()
                changed[changed.index(key) + 1] = value
                with self.assertRaises(ValueError):
                    builder.check_argv(changed, plan)
                with self.assertRaises(ValueError):
                    builder.check_argv([*changed, '--require-resume'], plan)
            document['opponent_pool']['frozen_ancestors']['completed_rounds'][-1] += 1
            with self.assertRaises(ValueError):
                fixture_plan.read(document)
