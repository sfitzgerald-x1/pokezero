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
from pokezero.v2_campaign_schedule import stable_trunk
from tools import build_multimeta_plan as builder
import test_multimeta_train_foundation as foundation
import test_multimeta_pool_and_perf as history
import test_v5_run_token_backward as plans
from test_v2_lr_start import fixture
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
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (cls.root / 'artifacts').mkdir()
        model, loss, train, config, _ = fixture()
        cls.enterClassContext(foundation.lineages(model))
        config = replace(config, campaign=stable_trunk())
        child_mix = foundation.mixture_for(model, condition=True, block_games=5000)
        trunk_mix = replace(child_mix, formats=tuple(replace(f, weight=1) for f in child_mix.formats))
        common = dict(model=model, self_moves=True, mechanics_revision=foundation.MECHANICS)
        cls.trunk = NS(**common, **foundation.training_fields('trunk', games=9 * ROUND), set_source_mixture=trunk_mix)
        cls.document = dict(model=model.metadata(), self_moves=True, mechanics_revision=foundation.MECHANICS,
                            run_id='trunk', pool_sha256=cls.trunk.pool_sha256, iterations=[batch(i) for i in range(9)])
        mixtures.write_declaration(cls.document, trunk_mix)
        cls.trunk.manifest = lambda: cls.document
        (cls.root / 'declaration.json').write_text(run._json(cls.document))
        runtime = trainer.create(model, loss, train, config, enable_v5=True, self_moves=True, device='cpu',
                                 mechanics_revision=foundation.MECHANICS, set_source_mixture=trunk_mix)
        cls.snapshots = [run.Snapshot(-1, 'init.pt', '1'*64, 'init.npz', '2'*64, run._sha(model.metadata()))]
        cls.pointers = {}
        end = 0
        for i in range(9):
            store = store_of(varied_batch(seed=i), model, loss, segments=(5, 4), store_id=f'parent-{i}')
            window = v5_training.DeclaredGameWindow(i * ROUND, (i + 1) * ROUND, 9 * ROUND)
            trainer.Trainer(runtime).train(store, window=window)
            snapshot, receipt = cls.export(runtime, cls.trunk, i, [])
            cls.snapshots.append(snapshot)
            report = dict(iteration=i, snapshot=asdict(snapshot), training=dict(steps=runtime.steps, rows=runtime.rows,
                          lr_start=dict(declared_window=asdict(window))))
            end = state.append_round(cls.root, end, report, receipt)
            cls.pointers[i + 1] = dict(declaration_sha256=run._sha(cls.document), row_order='file',
                round_ledger=dict(schema=state.SCHEMA, completed_rounds=i + 1, committed_bytes=end,
                                  initializer=asdict(cls.snapshots[0]), latest_snapshot=asdict(snapshot)))
        cls.cut = cls.snapshots[8]
        cls.recipe = dict(parent=dict(games=8 * ROUND, checkpoint_sha256=cls.cut.checkpoint_sha256),
                          frozen_ancestors=list(map(entry, cls.snapshots[1:9])))
        cls.pool = builder.ancestor_pool(cls.recipe, cls.trunk)
        cls.child = NS(**common, **foundation.training_fields('child', team_start=20 * ROUND),
                       set_source_mixture=child_mix, opponent_pool=cls.pool)
        cls.child_doc = dict(run_id='child', model=model.metadata(), mechanics_revision=foundation.MECHANICS,
                             self_moves=True, iterations=[batch(10)], opponent_pool=cls.pool.metadata())
        mixtures.write_declaration(cls.child_doc, child_mix)
        parent = cls.resolve()
        specialized = trainer.load_specialized(cls.root / cls.cut.checkpoint, parent_checkpoint_sha256=cls.cut.checkpoint_sha256,
            parent_declaration=parent['declaration'], optimizer='reset', lr_schedule='reset', model_config=model,
            loss_config=loss, train_config=train, v2_config=config, device='cpu', self_moves=True, set_source=None,
            mechanics_revision=foundation.MECHANICS, set_source_mixture=child_mix)
        cls.out = cls.root / 'child'
        (cls.out / 'artifacts').mkdir(parents=True)
        binding = state.specialize_binding(parent, optimizer='reset', lr_schedule='reset')
        cls.first = fused.publish_specialized_initializer(cls.out, specialized, cls.child, binding, None,
            model_sha256=cls.cut.model_sha256, run_declaration=(None, foundation.MECHANICS, None, None),
            lineage=[parent['frozen_identity']])

    @classmethod
    def export(cls, runtime, plan, i, lineage):
        suffix = f'-{i:032x}'
        pt, actor = f'artifacts/train-{i}{suffix}.pt', f'artifacts/actor-{i}{suffix}.npz'
        receipt = trainer.save_checkpoint(cls.root / pt, runtime, run_declaration=(None, foundation.MECHANICS, None, None))
        meta = mixture_actor.export(cls.root / pt, cls.root / actor,
                                    plan=plan, trained_from=lineage, expected_checkpoint_sha256=receipt['sha256'])
        return run.Snapshot(i, pt, receipt['sha256'], actor, meta['weights_archive_sha256'],
                            run._sha(plan.model.metadata())), receipt['encoding_receipt']

    @classmethod
    def resolve(cls, completed=9, **changes):
        (cls.root / 'state.json').write_text(run._json(cls.pointers[completed]))
        return fused.specialize_parent(cls.root, cls.cut.checkpoint_sha256, None, carry_schedule=False,
            parent_games=8 * ROUND, parent_declaration_identity=state.declaration_identity(cls.document),
            child_declaration=dict(cls.child_doc, **changes))

    def test_cold_reload_rollback_and_initializer(self):
        first = fused.load_actor(self.child, self.first, self.out)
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
            binding = state.specialize_binding(parent, optimizer='reset', lr_schedule='reset')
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
        self.assertEqual(run._json(run.opponent_history(plain, current, past)), run._json(past[1:]))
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
                               ('--declaration-sha256', 'f'*64)):
                changed = argv.copy()
                changed[changed.index(key) + 1] = value
                with self.assertRaises(ValueError):
                    builder.check_argv(changed, plan)
            document['opponent_pool']['frozen_ancestors']['completed_rounds'][-1] += 1
            with self.assertRaises(ValueError):
                fixture_plan.read(document)
