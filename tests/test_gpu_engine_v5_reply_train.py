"""Trainer on the verified store: recipe, schedule, resume, generations and role isolation."""
import copy
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HAVE_TORCH = importlib.util.find_spec('torch') is not None


class ScheduleTests(unittest.TestCase):
    def test_registered_schedule_indices_and_final_rate(self):
        from gpu_engine.v5_reply_train import learning_rate_scale
        for total in (1, 2, 7, 20, 300, 4001):
            scales = [learning_rate_scale(u, total) for u in range(total)]
            warm = max(1, math.ceil(.05 * total))
            self.assertEqual(scales[warm - 1], 1.0)
            self.assertTrue(all(0 < s <= 1 for s in scales))
            if total > warm:
                self.assertAlmostEqual(scales[-1], .1, places=15)
                if total - 1 > warm:
                    self.assertEqual(scales[warm], 1.0)
                self.assertTrue(all(a >= b for a, b in zip(scales[warm:], scales[warm + 1:])))
            for u in range(warm):
                self.assertAlmostEqual(scales[u], (u + 1) / warm)
        for bad in ((-1, 5), (5, 5), (1.0, 5), (True, 5)):
            with self.assertRaises(ValueError):
                learning_rate_scale(*bad)

    def test_registered_arms_match_preregistration(self):
        from gpu_engine import v5_reply_model as m
        self.assertEqual(set(m.ARMS), {'FP-v5', 'H-v5', 'U-v5', 'U6-v5'})
        fp, h, u, u6 = (m.ARMS[k] for k in ('FP-v5', 'H-v5', 'U-v5', 'U6-v5'))
        self.assertEqual((fp.lr, fp.type_lr, fp.domain), (2e-5, None, 'foulplay'))
        self.assertEqual((h.lr, h.type_lr, h.domain), (6e-5, 3e-4, 'human'))
        self.assertEqual((u.lr, u.type_lr, u.type_dropout, u.domain), (6e-5, 3e-4, .15, 'unified'))
        self.assertEqual((u6.width, u6.layers, u6.expert_width), (512, 6, 2048))
        for arm in m.ARMS.values():
            self.assertEqual((arm.epochs, arm.batch_size, arm.weight_decay), (8, 512, .01))
        self.assertEqual(m.RECIPE['seed'], 0)
        self.assertEqual(m.RECIPE['validate_every'], 300)
        self.assertEqual(m.RECIPE['clip_grad_norm'], 1.0)
        with self.assertRaises(TypeError):
            m.ARMS['X'] = fp

    def test_calculator_identity_carries_qualified_executable_and_repack(self):
        import json
        from gpu_engine.v5_reply_train import calculator_identity
        off = dict(calculator=None, preparation=None)
        self.assertTrue(all(v is None for v in calculator_identity(off, None, None).values()))
        with self.assertRaises(ValueError):
            calculator_identity(off, None, b'{}')
        proof = json.dumps(dict(executable_sha256='b' * 64, executable_identity_sha256='c' * 64,
                                serving_sha256='d' * 64)).encode()
        on = dict(calculator={'version': 'x'}, preparation={'mode': 'production'})
        with self.assertRaises(ValueError):
            calculator_identity(on, None, proof)
        got = calculator_identity(on, {'schema': 'repack'}, proof)
        self.assertEqual((got['executable_sha256'], got['executable_identity_sha256'], got['qualified_serving_sha256']),
                         ('b' * 64, 'c' * 64, 'd' * 64))
        self.assertEqual(got['repack'], {'schema': 'repack'})

    def test_epoch_order_visits_once_and_is_seeded(self):
        from gpu_engine.v5_reply_train import epoch_order
        eligible = np.array([3, 5, 7, 11, 13])
        first = epoch_order(eligible, 0, 0)
        self.assertEqual(sorted(first.tolist()), eligible.tolist())
        np.testing.assert_array_equal(first, epoch_order(eligible, 0, 0))
        self.assertFalse(np.array_equal(first, epoch_order(eligible, 0, 1)) and
                         np.array_equal(first, epoch_order(eligible, 0, 2)))

    def test_ties_keep_earlier_and_nonfinite_refuses(self):
        from gpu_engine.v5_reply_train import is_better, selection_score
        self.assertFalse(is_better(1.0, 1.0))
        self.assertTrue(is_better(.9, 1.0))
        with self.assertRaises(FloatingPointError):
            is_better(float('nan'), 1.0)
        self.assertEqual(selection_score(dict(human=1., foulplay=3.), 'unified'), 2.)
        with self.assertRaises(ValueError):
            selection_score(dict(human=1.), 'unified')


@unittest.skipUnless(HAVE_TORCH, 'Torch runtime')
class LossTests(unittest.TestCase):
    def test_full_and_all_partial_classes_and_no_nan_gradients(self):
        import torch
        from gpu_engine.v5_reply_train import loss
        logits = torch.randn(4, 9, requires_grad=True)
        legal = torch.tensor([[1, 1, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0, 0, 0],
                              [1, 0, 1, 0, 0, 0, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        labels = torch.tensor([1, 5, -1, -1])
        partial = torch.tensor([False, False, True, True])
        value = loss(logits, legal, labels, partial)
        value.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        logp = torch.log_softmax(logits.detach().masked_fill(~legal, -torch.inf), -1)
        expected = (-logp[0, 1] - logp[1, 5] - torch.logsumexp(logp[2, :4], 0) - torch.logsumexp(logp[3, :4], 0)) / 4
        torch.testing.assert_close(value.detach(), expected)


@unittest.skipUnless(HAVE_TORCH and importlib.util.find_spec('jax'), 'Torch and JAX runtimes')
class TrainerTests(unittest.TestCase):
    def setUp(self):
        import torch
        from v5_reply_c_fixtures import build_store, write_checkpoint
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint, self.checkpoint_sha256, _, _ = write_checkpoint(self.root)
        self.env = build_store(self.root/'data', self.checkpoint_sha256)

    def kwargs(self, out, **overrides):
        from v5_reply_c_fixtures import train_kwargs
        return train_kwargs(self.env, self.checkpoint, self.checkpoint_sha256, self.root/out, **overrides)

    def run_fit(self, out, **overrides):
        from gpu_engine import v5_reply_train as t
        return t.train(**self.kwargs(out, **overrides))

    def final(self, out):
        from gpu_engine import v5_reply_train as t
        document, files, digest = t.read_generation(self.root/out)
        state = t._load_torch(files['state.pt'])
        return document, state, files

    def assert_same_fit(self, left, right):
        a_doc, a_state, a_files = self.final(left)
        b_doc, b_state, b_files = self.final(right)
        for name, value in a_state['model'].items():
            self.assertTrue(value.equal(b_state['model'][name]), name)
        self.assertEqual(a_state['trace'], b_state['trace'])
        self.assertEqual(a_state['visits'], b_state['visits'])
        self.assertEqual(a_doc['validations'], b_doc['validations'])
        self.assertEqual(a_doc['best'], b_doc['best'])
        self.assertEqual(a_doc['fitting'], b_doc['fitting'])
        self.assertEqual(a_files['predictions.npy'], b_files['predictions.npy'])
        import torch
        a_sel = torch.load(io.BytesIO(a_files['selected.pt']), weights_only=True)
        b_sel = torch.load(io.BytesIO(b_files['selected.pt']), weights_only=True)
        for name, value in a_sel['model'].items():
            self.assertTrue(value.equal(b_sel['model'][name]), name)
        self.assertTrue(torch.equal(a_state['torch_rng'], b_state['torch_rng']))
        for key in a_state['optimizer']['state']:
            for k, v in a_state['optimizer']['state'][key].items():
                self.assertTrue(torch.equal(v, b_state['optimizer']['state'][key][k]))

    def test_complete_fit_cadence_visits_roles_and_receipt(self):
        result = self.run_fit('run')
        self.assertEqual(result['status'], 'complete')
        steps = [v['step'] for v in result['validations']]
        total = result['fitting']['steps']
        self.assertEqual(steps, [s for s in range(1, total + 1) if s % 4 == 0 or s == total])
        self.assertEqual(result['fitting']['bench_shuffle_updates'], total)
        self.assertEqual(result['roles_read']['holdout'], 0)
        self.assertEqual(set(k for k, v in result['roles_read'].items() if v), {'train', 'validation'})
        self.assertEqual(result['fitting']['visits_per_epoch'], [31] * 3)
        self.assertAlmostEqual(result['fitting']['final_learning_rate_scale'], .1)
        document, state, _ = self.final('run')
        signature = document['signature']
        self.assertEqual(set(signature['fit']), {'dataset_sha256', 'manifest_sha256', 'row_counts', 'store_sha256'})
        self.assertEqual(signature['fit']['store_sha256'], self.env['store_sha256'])
        from gpu_engine.v5_reply_serving import CALCULATOR_KEYS
        self.assertEqual(signature['calculator'], {key: None for key in CALCULATOR_KEYS})
        self.assertFalse(signature['base']['calculator_attached'])
        # applied optimizer rates are exactly the registered schedule at each update index
        from gpu_engine.v5_reply_train import learning_rate_scale
        for update, _, scale, _, rate in state['trace']:
            self.assertEqual(scale, learning_rate_scale(update, total))
            self.assertEqual(rate, 6e-5 * scale)
        result['best']['step'] = -1      # returned receipts are detached
        self.assertNotEqual(self.final('run')[0]['best']['step'], -1)

    def test_tie_keeps_earlier_checkpoint_and_nonfinite_validation_refuses(self):
        from gpu_engine import v5_reply_train as t
        with patch.object(t, 'validation_nll', return_value=dict(human=1.0, foulplay=1.0)):
            result = self.run_fit('ties')
        self.assertEqual(result['best']['step'], 4)
        self.assertEqual([v['selected'] for v in result['validations']], [True] + [False] * (len(result['validations']) - 1))
        with patch.object(t, 'validation_nll', return_value=dict(human=float('nan'), foulplay=1.0)):
            with self.assertRaises(FloatingPointError):
                self.run_fit('nan')

    def test_interrupted_resume_is_bitwise_identical_at_any_boundary(self):
        self.run_fit('whole')
        for stop in (1, 3, 4, 9):
            with self.subTest(stop=stop):
                first = self.run_fit(f'cut{stop}', stop_after=stop)
                self.assertEqual((first['status'], first['step']), ('interrupted', stop))
                second = self.run_fit(f'cut{stop}', resume=True)
                self.assertEqual(second['status'], 'complete')
                self.assert_same_fit('whole', f'cut{stop}')

    def test_failure_at_every_publication_step_keeps_previous_generation(self):
        from gpu_engine import v5_reply_train as t
        self.run_fit('whole')
        stages = ['file:state.pt', 'file:selected.pt', 'file:predictions.npy', 'document', 'renamed',
                  'pointer-staged', 'pointer']
        for stage in stages:
            with self.subTest(stage=stage):
                out = f'fail-{stage.replace(":", "-")}'
                self.run_fit(out, stop_after=5)
                before = (self.root/out/t.POINTER).read_bytes()
                calls = []
                def hook(name):
                    calls.append(name)
                    if name == stage and len([c for c in calls if c == stage]) == 1:
                        raise OSError('injected publication failure')
                with patch.object(t, '_publish_hook', side_effect=hook):
                    with self.assertRaises(OSError):
                        self.run_fit(out, resume=True)
                if stage != 'pointer':
                    self.assertEqual((self.root/out/t.POINTER).read_bytes(), before)
                t.read_generation(self.root/out)          # always a verified complete generation
                self.run_fit(out, resume=True)
                self.assert_same_fit('whole', out)

    def test_stale_best_or_state_substitution_is_refused(self):
        from gpu_engine import v5_reply_train as t
        self.run_fit('a', stop_after=9)
        self.run_fit('b', stop_after=9, arm_name='H-v5')    # a different, internally valid selection
        pointer = c_document(self.root/'a'/t.POINTER)
        directory = self.root/'a'/t.GENERATIONS/pointer['generation']
        other = c_document(self.root/'b'/t.POINTER)
        foreign = self.root/'b'/t.GENERATIONS/other['generation']
        for name in ('selected.pt', 'state.pt', 'predictions.npy'):
            with self.subTest(name=name):
                original = (directory/name).read_bytes()
                self.assertNotEqual(original, (foreign/name).read_bytes())
                (directory/name).write_bytes((foreign/name).read_bytes())
                with self.assertRaises(ValueError):
                    t.read_generation(self.root/'a')
                with self.assertRaises(ValueError):
                    self.run_fit('a', resume=True)
                (directory/name).write_bytes(original)
        self.run_fit('a', resume=True)

    def test_resume_refuses_changed_recipe_and_implicit_restart(self):
        self.run_fit('run', stop_after=3)
        with self.assertRaisesRegex(ValueError, 'explicit resume'):
            self.run_fit('run')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.run_fit('run', resume=True, diagnostic_overrides=dict(epochs=3, batch_size=4, validate_every=5))
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.run_fit('run', resume=True, arm_name='H-v5')
        with self.assertRaisesRegex(ValueError, 'explicit resume requires'):
            self.run_fit('fresh', resume=True)
        self.run_fit('run', resume=True)
        with self.assertRaisesRegex(ValueError, 'completed fit'):
            self.run_fit('run', resume=True)

    def test_every_pin_is_mandatory_and_validated_before_io(self):
        from gpu_engine import v5_reply_train as t
        kwargs = self.kwargs('pins')
        for name in ('store_sha256', 'dataset_sha256', 'manifest_sha256', 'checkpoint_sha256'):
            for bad in (None, '', 'A' * 64, 'g' * 64, 7):
                with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                    t.train(**dict(kwargs, **{name: bad}))
            missing = dict(kwargs); missing.pop(name)
            with self.assertRaises(TypeError):
                t.train(**missing)
        for name in ('expected_target', 'qualification', 'qualification_sha256', 'diagnostic_overrides', 'stop_after', 'resume'):
            missing = dict(kwargs); missing.pop(name)
            with self.assertRaises(TypeError):
                t.train(**missing)
        other = dict(kwargs, manifest_sha256='f' * 64)
        with self.assertRaisesRegex(ValueError, 'manifest'):
            t.train(**other)
        with self.assertRaises(ValueError):
            t.train(**dict(kwargs, store_sha256='f' * 64))
        with self.assertRaises(ValueError):
            t.train(**dict(kwargs, qualification=b'{}'))
        with self.assertRaises(ValueError):
            t.train(**dict(kwargs, qualification_sha256='a' * 64))
        self.assertFalse((self.root/'pins').exists())

    def test_registered_mode_requires_calculator_accelerator_and_exact_recipe(self):
        with self.assertRaisesRegex(ValueError, 'exact arm recipe'):
            self.run_fit('r1', mode='registered')
        with self.assertRaisesRegex(ValueError, 'accelerator'):
            self.run_fit('r2', mode='registered', diagnostic_overrides=None)
        with self.assertRaisesRegex(ValueError, 'calculator-on'):
            self.run_fit('r3', mode='registered', diagnostic_overrides=None, device='cuda:0')
        for bad in (dict(lr=1.), dict(epochs=0), dict(batch_size=2.0), None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_fit('r4', diagnostic_overrides=bad)

    def test_holdout_is_never_requested_and_guard_refuses_it(self):
        from gpu_engine import v5_reply_store as store, v5_reply_train as t
        seen = []
        original = store.Snapshot.batch
        def spy(self_, role, indices):
            seen.append(role)
            return original(self_, role, indices)
        with patch.object(store.Snapshot, 'batch', spy):
            self.run_fit('roles', stop_after=6)
        self.assertEqual(set(seen), {'train', 'validation'})
        guard = t._RoleGuard(object())
        for role in ('holdout', 'retired', 'unused', 'excluded'):
            with self.assertRaises(ValueError):
                guard.batch(role, np.array([0]))

    def test_domain_membership_and_arm_typing(self):
        result = self.run_fit('human', arm_name='H-v5')
        self.assertEqual(result['fitting']['visits_per_epoch'], [22] * 3)
        document, state, _ = self.final('human')
        self.assertEqual(document['signature']['eligible']['foulplay'], 0)
        result = self.run_fit('fp', arm_name='FP-v5')
        self.assertEqual(result['fitting']['visits_per_epoch'], [9] * 3)
        self.assertEqual(result['fitting']['type_dropout_rows'], 0)
        document, state, _ = self.final('fp')
        self.assertFalse(document['signature']['typed'])
        self.assertTrue((state['model']['type_embedding'] == 0).all())
        unified = self.run_fit('unified')
        self.assertGreater(unified['fitting']['type_dropout_rows'], 0)
        self.assertEqual(sum(unified['fitting']['original_type_counts']), 31 * 3)

    def test_unified_requires_both_domains(self):
        from v5_reply_c_fixtures import build_store
        env = build_store(self.root/'human-only', self.checkpoint_sha256,
                          games=(('human', 'train', 8, 1300.), ('human', 'validation', 6, 0.)))
        from v5_reply_c_fixtures import train_kwargs
        from gpu_engine import v5_reply_train as t
        with self.assertRaisesRegex(ValueError, 'both'):
            t.train(**train_kwargs(env, self.checkpoint, self.checkpoint_sha256, self.root/'u'))
        with self.assertRaisesRegex(ValueError, 'empty'):
            t.train(**train_kwargs(env, self.checkpoint, self.checkpoint_sha256, self.root/'f', arm_name='FP-v5'))

    def test_binding_must_name_the_pinned_base(self):
        from v5_reply_c_fixtures import write_checkpoint
        other, other_sha, _, _ = write_checkpoint(self.root, seed=23)
        from gpu_engine import v5_reply_train as t
        with self.assertRaisesRegex(ValueError, 'base checkpoint'):
            t.train(**dict(self.kwargs('other'), checkpoint=other, checkpoint_sha256=other_sha))
        with self.assertRaises(ValueError):
            t.train(**dict(self.kwargs('other2'), checkpoint=other))


def c_document(path):
    return json.loads(Path(path).read_bytes())


if __name__ == '__main__':
    unittest.main()
