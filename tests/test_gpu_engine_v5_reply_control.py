"""Matched-data control: recipe, schedule, selection, population, finalization and resume (authored fixtures)."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from gpu_engine import human_reply_train as hr
from gpu_engine import v5_reply_contract as contract
from gpu_engine import v5_reply_control as ctl
from gpu_engine import v5_reply_views as views

HAS_TORCH = importlib.util.find_spec('torch') is not None


class RecipeTest(unittest.TestCase):
    def test_registered_recipe_values(self):
        r = ctl.RECIPE
        self.assertEqual((r['seed'], r['epochs'], r['batch'], r['lr'], r['new_lr'], r['weight_decay'], r['clip']),
                         (0, 8, 512, 6e-5, 3e-4, 0.01, 1.0))
        self.assertEqual((r['warmup'], r['final_lr_fraction'], r['eval_every'], r['band_dropout']), (200, 0.1, 300, 0.15))
        self.assertEqual(ctl.check_recipe(dict(r)), r)

    def test_mutated_recipes_refuse(self):
        mutations = dict(wrong_schedule=dict(eval_every=500), v5_warmup=dict(warmup=0.05), float_warmup=dict(warmup=200.0),
                         seed_one=dict(seed=1), other_batch=dict(batch=256), trunk_lr=dict(lr=1e-4), no_floor=dict(final_lr_fraction=0.0),
                         history_on=dict(history=True))
        for name, change in mutations.items():
            with self.subTest(name), self.assertRaises(ctl.ControlError):
                ctl.check_recipe(dict(ctl.RECIPE, **change))
        with self.assertRaises(ctl.ControlError):
            ctl.check_recipe({k: v for k, v in ctl.RECIPE.items() if k != 'warmup'})
        with self.assertRaises(ctl.ControlError):
            ctl.check_recipe(dict(ctl.RECIPE, v5_warmup_fraction=0.05))

    def test_fixed_warmup_then_cosine_to_ten_percent(self):
        for total in (300, 31928, 100000):
            self.assertAlmostEqual(ctl.lr_factor(0, 200, total), 1 / 200)
            self.assertAlmostEqual(ctl.lr_factor(199, 200, total), 1.0)
            self.assertAlmostEqual(ctl.lr_factor(200, 200, total), 1.0)
            self.assertAlmostEqual(ctl.lr_factor(total, 200, total), 0.1)
        # the warm-up length never scales with the run (a v5 five-percent warm-up would)
        self.assertEqual(ctl.lr_factor(199, 200, 100000), 1.0)
        self.assertLess(ctl.lr_factor(1000, 200, 100000), 1.0)
        mid = 200 + (31928 - 200) // 2
        self.assertAlmostEqual(ctl.lr_factor(mid, 200, 31928), .1 + .9 * .5 * (1 + math.cos(math.pi * (mid - 200) / (31928 - 200))))

    def test_schedule_counts(self):
        self.assertEqual(ctl.schedule(2042945, ctl.RECIPE), (3991, 31928, 8))   # the incumbent's own population
        self.assertEqual(ctl.schedule(1100, ctl.RECIPE), (3, 24, 8))
        self.assertEqual(ctl.schedule(1100, ctl.RECIPE, max_steps=4), (3, 4, 2))
        self.assertEqual(ctl.schedule(1100, ctl.RECIPE, batch=100), (11, 88, 8))      # diagnostic batch override
        with self.assertRaises(ctl.ControlError):
            ctl.schedule(1100, ctl.RECIPE, max_steps=25)

    def test_selection_is_strict_with_step_zero_eligible(self):
        best = dict(step=0, val_nll=1.0)
        self.assertFalse(ctl.improves(best, dict(val_nll=1.0)))      # tie: the earlier step (0) stays
        self.assertFalse(ctl.improves(best, dict(val_nll=1.5)))
        self.assertTrue(ctl.improves(best, dict(val_nll=0.9)))


class TargetTest(unittest.TestCase):
    def legal(self, moves=True):
        m = np.zeros(9, bool); m[5] = True
        if moves:
            m[:2] = True
        return m

    def test_all_three_partial_classes_are_partial_targets(self):
        self.assertEqual(ctl.PARTIAL, tuple(views.PARTIAL_CENSORS))
        for censor in ctl.PARTIAL:
            self.assertEqual(ctl.target(censor, np.int64(-1), self.legal(), False), (-1, True))

    def test_refusals(self):
        with self.assertRaises(ctl.ControlError):
            ctl.target('executed_move_substituted', np.int64(-1), self.legal(), True)       # forced switch
        with self.assertRaises(ctl.ControlError):
            ctl.target('cant', np.int64(-1), self.legal(moves=False), False)                # no legal move
        with self.assertRaises(ctl.ControlError):
            ctl.target('label_undecodable', np.int64(-1), self.legal(), False)              # not a fitting class
        with self.assertRaises(ctl.ControlError):
            ctl.target('none', np.int64(3), self.legal(), False)                            # full label off the legal set
        self.assertEqual(ctl.target('none', np.int64(5), self.legal(), False), (5, False))

    def test_a_missing_partial_class_is_refused(self):
        with mock.patch.object(views, 'PARTIAL_CENSORS', ('cant', 'fainted_before_acting')):
            with self.assertRaises(ctl.ControlError):
                ctl.reconstruct(None, None, dict(index=0), [])


def control_rows(n_train=1100, n_val=60, seed=3):
    """Authored corrected rows in canonical order, each class present, v4 shapes."""
    rng = np.random.default_rng(seed); rows = []
    codes = [views.CENSORS.index(c) for c in ('none',) + ctl.PARTIAL]
    for i in range(n_train + n_val):
        legal = rng.random(9) < .6; legal[0] = True
        censor = codes[i % 4] if i % 5 == 0 else codes[0]
        label = -1 if censor != codes[0] else int(rng.choice(np.flatnonzero(legal)))
        cat = rng.integers(1, 40, (23, 41)).astype(np.int32); cat[17:22, hr.SLOT_ID_COL] = np.arange(30, 35)
        rows.append(dict(categorical_ids=cat, numeric_features=rng.random((23, 132)).astype(np.float32),
                         token_type_ids=(np.arange(23) % 16).astype(np.int16), attention_mask=np.ones(23, bool), legal=legal,
                         label=label, partial=censor != codes[0], censor=censor, replay=7, seat=i % 2, turn=i, kind=0,
                         imputation=0, decision=i, rating=float(1000 + i % 700),
                         row_id=np.frombuffer(contract.row_id('human:g', i % 2, i, 0), np.uint8), game=0,
                         role=int(i >= n_train)))
    return rows


class ColumnsTest(unittest.TestCase):
    def test_finalization_is_the_incumbent_recipe_on_the_whole_block(self):
        rows = control_rows(40, 10)
        arrays = ctl.columns(copy.deepcopy(rows))
        ref = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}
        ref['numeric_features'] = ref['numeric_features'].astype(np.float32); ref['label'] = ref['label'].astype(np.int64)
        hr.redact_own_credit(ref['numeric_features']); perm = hr.shuffle_bench(ref, 0)
        for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal', 'label'):
            self.assertTrue(np.array_equal(arrays[k], ref[k]), k)
        self.assertTrue(np.array_equal(arrays['bench_perm'], perm))
        self.assertTrue(np.array_equal(arrays['band'], hr.band_of(ref['rating'])))
        census = ctl.census_of(arrays)
        self.assertEqual(census['train']['rows'], 40); self.assertEqual(census['validation']['rows'], 10)
        self.assertTrue(all(v > 0 for v in census['train']['partial'].values()))

    def test_out_of_order_roles_refuse(self):
        rows = control_rows(5, 5); rows[0], rows[-1] = rows[-1], rows[0]
        with self.assertRaises(ctl.ControlError):
            ctl.columns(rows)

    def test_a_substituted_row_without_its_partial_flag_refuses(self):
        rows = control_rows(20, 5)
        i = next(j for j, r in enumerate(rows) if r['censor'] == views.CENSORS.index('executed_move_substituted'))
        rows[i]['partial'] = False
        with self.assertRaises(ctl.ControlError):
            ctl.columns(rows)


class FakeSnapshot:
    def __init__(self, games, arrays, purpose='fit'):
        self.purpose = purpose
        self.dataset = SimpleNamespace(_declared=dict(games=games))
        self._arrays = arrays

    def count(self, role):
        return int(len(self._arrays.get(role, {}).get('game', [])))

    def batch(self, role, indices):
        return {k: v[indices] for k, v in self._arrays[role].items()}

    def fitting_receipt(self):
        return dict(dataset_sha256='d' * 64, manifest_sha256='m' * 64, row_counts={r: self.count(r) for r in ('train', 'validation')})


class PopulationTest(unittest.TestCase):
    def setUp(self):
        self.sources = {}
        self.games = []
        for ordinal, (origin, role, native) in enumerate([('human', 'train', 'h1'), ('fp', 'train', 'run:S:1'),
                                                          ('human', 'validation', 'h2')]):
            raw = json.dumps(dict(id=native, index=10 + ordinal, log='', vintage='outside', rating=None)).encode()
            gid = contract.game_identity(origin, native)
            self.games.append(dict(origin=origin, role=role, native_id=native, game_id=gid, source_index=10 + ordinal,
                                   input_sha256=hashlib.sha256(raw).hexdigest()))
            if origin == 'human':
                self.sources[ordinal] = raw
        self.store = {role: self.rows([o for o, g in enumerate(self.games) if g['role'] == role]) for role in ('train', 'validation')}

    def rows(self, ordinals):
        out = {k: [] for k in contract.SCALARS + ('legal_action_mask', 'row_id')}
        for o in ordinals:
            for d in range(3):
                for k in contract.SCALARS:
                    out[k].append(dict(game=o, replay=10 + o, seat=d % 2, decision=d, imputation=0, label=0, censor=0,
                                       forced=False).get(k, 0))
                m = np.zeros(9, bool); m[0] = True; out['legal_action_mask'].append(m)
                out['row_id'].append(np.frombuffer(contract.row_id(self.games[o]['game_id'], d % 2, d, 0), np.uint8))
        return {k: np.asarray(v) for k, v in out.items()}

    def fake_reconstruct(self, tables, model, row, admitted):
        return [dict(categorical_ids=np.zeros((23, 41), np.int32), numeric_features=np.zeros((23, 132), np.float32),
                     token_type_ids=np.zeros(23, np.int16), attention_mask=np.ones(23, bool), legal=a['obs']['legal_action_mask'],
                     label=0, partial=False, censor=0, replay=int(a['replay']), seat=int(a['seat']), turn=0, kind=0,
                     imputation=0, decision=int(a['decision']), rating=0.) for a in admitted], {}

    def populate(self, roster=None, sources=None, snapshot=None):
        snapshot = snapshot or FakeSnapshot(self.games, self.store)
        with mock.patch.object(ctl, 'reconstruct', self.fake_reconstruct):
            return ctl.population(snapshot, self.sources if sources is None else sources, tables=None, model=None,
                                  validation_roster=frozenset({'human:h2'}) if roster is None else roster)

    def test_human_rows_only_with_their_identities_in_order(self):
        rows, census = self.populate()
        self.assertEqual([r['role'] for r in rows], [0, 0, 0, 1, 1, 1])
        self.assertEqual(census['archive_rows_not_consumed'], 3)
        self.assertEqual(census['human_games'], dict(train=1, validation=1))
        self.assertEqual(census['roster_sha256'], ctl.roster_sha256(frozenset({'human:h2'})))
        self.assertEqual(census['fitting_receipt']['row_counts'], dict(train=6, validation=3))

    def test_a_roster_game_in_training_refuses(self):
        with self.assertRaises(ctl.ControlError):
            self.populate(roster=frozenset({'human:h1', 'human:h2'}))

    def test_foreign_validation_game_refuses(self):
        with self.assertRaises(ctl.ControlError):
            self.populate(roster=frozenset({'human:other'}))

    def test_wrong_source_bytes_refuse(self):
        with self.assertRaises(ctl.ControlError):
            self.populate(sources={0: b'{}', 2: self.sources[2]})

    def test_inspection_snapshot_refuses(self):
        with self.assertRaises(ctl.ControlError):
            self.populate(snapshot=FakeSnapshot(self.games, self.store, purpose='inspect'))

    def test_row_identity_and_role_mutations_refuse(self):
        bad = copy.deepcopy(self.store); bad['train']['row_id'][1] = bad['train']['row_id'][0]
        with self.assertRaises(ctl.ControlError):
            self.populate(snapshot=FakeSnapshot(self.games, bad))
        games = copy.deepcopy(self.games); games[2]['role'] = 'train'           # a validation row from a train game
        with self.assertRaises(ctl.ControlError):
            self.populate(snapshot=FakeSnapshot(games, self.store))

    def test_real_reconstruct_refuses_a_foreign_or_duplicate_row(self):
        legal = np.zeros(9, bool); legal[0] = True
        item = dict(imputation=np.int64(0), decision=np.int64(1), seat=np.int64(0), replay=np.int64(11), censor=np.int64(0),
                    label=np.int64(0), forced=np.bool_(False), obs=dict(legal_action_mask=legal))
        with self.assertRaises(ctl.ControlError):
            ctl.reconstruct(None, None, dict(index=12), [item])                     # foreign replay
        with self.assertRaises(ctl.ControlError):
            ctl.reconstruct(None, None, dict(index=11), [item, dict(item)])         # duplicate key


@unittest.skipUnless(HAS_TORCH, 'torch')
class TrainTest(unittest.TestCase):
    def setUp(self):
        import torch
        from pokezero import neural_policy as neural
        self.torch = torch
        config = neural.TransformerPolicyConfig(policy_id='unit', window_size=1, categorical_vocab_size=40, token_type_vocab_size=16,
            categorical_feature_count=41, numeric_feature_count=132, token_count=23, embedding_dim=16, transformer_layers=1,
            attention_heads=4, feedforward_dim=32, dropout=0., observation_schema_version='pokezero.observation.v4',
            value_activation='tanh', transition_token_budget=0, category_vocab=tuple('unit%04d' % i for i in range(23)),
            category_oov_buckets=16)
        torch.manual_seed(0)
        self.state = neural.EntityTokenTransformerPolicy(config).state_dict()
        self.config = config
        self.arrays = ctl.columns(control_rows(1100, 60))

    def base(self):
        from pokezero import neural_policy as neural
        model = neural.EntityTokenTransformerPolicy(self.config); model.load_state_dict(self.state)
        return model.eval()

    def run_train(self, out, **diagnostic):
        return ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=out, binding=dict(base='unit'),
                         diagnostic=diagnostic or dict(max_steps=4), log=lambda *_: None)

    def test_step_zero_eligible_and_marked_diagnostic(self):
        with tempfile.TemporaryDirectory() as d:
            report = self.run_train(d, max_steps=4)
            self.assertFalse(report['registered'])
            self.assertEqual(report['history'][0]['step'], 0)
            self.assertEqual([h['step'] for h in report['history']], [0, 4])
            best = min(report['history'], key=lambda h: (h['val_nll'], h['step']))
            self.assertEqual(report['best']['step'], best['step'])
            self.assertEqual(report['total_steps'], 4)

    def test_resume_parity_and_binding_refusal(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as a2, tempfile.TemporaryDirectory() as b:
            straight = self.run_train(a, max_steps=4, ckpt_every=2)
            again = self.run_train(a2, max_steps=4, ckpt_every=2)
            self.assertEqual(again['final_train_state_sha256'], straight['final_train_state_sha256'])   # deterministic
            stopped = self.run_train(b, max_steps=4, ckpt_every=2, stop_at=2)
            self.assertEqual(stopped['stopped_at'], 2)
            with self.assertRaises(ctl.ControlError):          # different population: never resumed
                other = dict(self.arrays); other['row_id'] = other['row_id'].copy(); other['row_id'][0, 0] ^= 1
                ctl.train(other, self.base(), torch=self.torch, device='cpu', out=b, binding=dict(base='unit'),
                          diagnostic=dict(max_steps=4, ckpt_every=2), log=lambda *_: None)
            resumed = self.run_train(b, max_steps=4, ckpt_every=2)
            self.assertEqual(resumed['resumed_from_step'], 2)
            self.assertEqual(resumed['final_train_state_sha256'], straight['final_train_state_sha256'])
            self.assertEqual(resumed['history'], straight['history'])
            self.assertEqual(resumed['best_state_sha256'], straight['best_state_sha256'])

    def test_registered_run_requires_a_complete_binding(self):
        with tempfile.TemporaryDirectory() as d:
            for binding in ({}, dict(base='unit'), {k: 'x' for k in ctl.REGISTERED_BINDING if k != 'roster_sha256'}):
                with self.subTest(binding=binding), self.assertRaises(ctl.ControlError):
                    ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=d, binding=binding, log=lambda *_: None)
            self.assertFalse(any(Path(d).iterdir()))

    def census(self, roster='c' * 64):
        return dict(roster_sha256=roster, rows_sha256=ctl.rows_sha256(self.arrays['row_id'], self.arrays['role']),
                    fitting_receipt=dict(dataset_sha256='d' * 64, manifest_sha256='e' * 64, row_counts={}))

    def registered(self, census):
        return ctl.registered_binding(census, pinned_roster_sha256='c' * 64, base_checkpoint_sha256='1' * 64,
                                      extractor_sha256='2' * 64, source_commit='3' * 40, store_sha256='4' * 64)

    def test_wrong_but_well_formed_digests_refuse(self):
        census = self.census()
        with self.assertRaises(ctl.ControlError):                                  # roster differs from the pin
            ctl.registered_binding(self.census('9' * 64), pinned_roster_sha256='c' * 64, base_checkpoint_sha256='1' * 64,
                                   extractor_sha256='2' * 64, source_commit='3' * 40, store_sha256='4' * 64)
        binding = self.registered(census)
        self.assertEqual({k: binding[k] for k in ctl.DERIVED_BINDING},
                         dict(dataset_sha256='d' * 64, manifest_sha256='e' * 64, roster_sha256='c' * 64,
                              rows_sha256=census['rows_sha256']))
        with tempfile.TemporaryDirectory() as d:
            for name in ctl.DERIVED_BINDING:                                       # caller digests that do not describe the census
                with self.subTest(name), self.assertRaises(ctl.ControlError):
                    ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=d,
                              binding=dict(binding, **{name: 'f' * 64}), census=census, pinned_roster_sha256='c' * 64,
                              log=lambda *_: None)
            lying = dict(census, rows_sha256='0' * 64)                             # a census that does not describe the arrays
            with self.assertRaises(ctl.ControlError):
                ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=d,
                          binding=dict(binding, rows_sha256='0' * 64), census=lying, pinned_roster_sha256='c' * 64,
                          log=lambda *_: None)
            consistent = self.census('9' * 64)                                      # consistent pair, roster not the pin
            other = dict(binding, roster_sha256='9' * 64)
            with self.assertRaises(ctl.ControlError):
                ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=d, binding=other, census=consistent,
                          pinned_roster_sha256='c' * 64, log=lambda *_: None)
            with self.assertRaises(ctl.ControlError):                             # no pin at all
                ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=d, binding=binding, census=census,
                          log=lambda *_: None)
            with self.assertRaises(ctl.ControlError):                             # no census at all
                ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=d, binding=binding, log=lambda *_: None)
            self.assertFalse(any(Path(d).iterdir()))

    def test_a_correctly_derived_registered_run_is_registered(self):
        census = self.census()
        with tempfile.TemporaryDirectory() as d:
            report = ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=d, binding=self.registered(census),
                               census=census, pinned_roster_sha256='c' * 64, log=lambda *_: None)
            self.assertEqual(report['binding']['pinned_roster_sha256'], 'c' * 64)
            self.assertTrue(report['registered'])
            self.assertEqual(report['total_steps'], 24)
            self.assertEqual(report['binding']['rows_sha256'], census['rows_sha256'])
            self.assertEqual(sorted(report['applied_lr'], key=int), ['1', '24'])
            self.assertAlmostEqual(report['applied_lr']['1'][0], 6e-5 / 200, places=15)

    def test_a_changed_input_never_resumes(self):
        with tempfile.TemporaryDirectory() as b:
            self.run_train(b, max_steps=4, ckpt_every=2, stop_at=2)
            for name in ('legal', 'numeric_features', 'bench_perm'):
                other = dict(self.arrays); other[name] = other[name].copy()
                flat = other[name].reshape(-1)
                flat[5] = (not flat[5]) if other[name].dtype == bool else flat[5] + 1
                with self.subTest(name), self.assertRaises(ctl.ControlError):
                    ctl.train(other, self.base(), torch=self.torch, device='cpu', out=b, binding=dict(base='unit'),
                              diagnostic=dict(max_steps=4, ckpt_every=2), log=lambda *_: None)

    def test_the_loop_applies_the_registered_optimizer_and_schedule(self):
        torch = self.torch
        with tempfile.TemporaryDirectory() as d:
            self.run_train(d, max_steps=4, ckpt_every=2, stop_at=2)
            state = torch.load(Path(d)/'ckpt-2.pt', map_location='cpu', weights_only=False)
            groups = state['optimizer']['param_groups']
            self.assertEqual(len(groups), 2)
            for group, base_lr in zip(groups, (6e-5, 3e-4)):
                self.assertAlmostEqual(group['lr'], base_lr * ctl.lr_factor(2, 200, 4), places=15)
                self.assertEqual(group['weight_decay'], 0.01)
                self.assertEqual(group['initial_lr'], base_lr)
            self.assertEqual(state['binding']['recipe'], ctl.RECIPE)
            self.assertTrue(state['binding']['deterministic_algorithms'])

    def test_step_zero_wins_a_tie(self):
        constant = lambda model, store, rows, *a, **k: np.full((len(rows), 9), 1 / 9, np.float32)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ctl.hr, 'predict', constant):
            report = self.run_train(d, max_steps=4)
            self.assertEqual([h['val_nll'] for h in report['history']][0], report['history'][-1]['val_nll'])
            self.assertEqual(report['best']['step'], 0)

    def test_unknown_diagnostic_and_mutated_recipe_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ctl.ControlError):
                self.run_train(d, warmup=10)
            with self.assertRaises(ctl.ControlError):
                ctl.train(self.arrays, self.base(), torch=self.torch, device='cpu', out=d, binding={},
                          recipe=dict(ctl.RECIPE, warmup=0.05), log=lambda *_: None)

    def test_loss_counts_each_partial_class_as_some_legal_move(self):
        torch = self.torch
        legal = torch.tensor([[True, True, False, False, False, True, False, False, False]] * 3)
        logits = torch.randn(3, 9)
        label = torch.tensor([-1, -1, -1]); partial = torch.tensor([True, True, True])
        terms = hr.loss_terms(torch, logits, legal, label, partial)
        logp = torch.log_softmax(logits.masked_fill(~legal, -1e9), -1)
        self.assertTrue(torch.allclose(terms, -torch.logsumexp(logp[:, :2], -1)))


if __name__ == '__main__':
    unittest.main()
