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
        for name in ('store_sha256', 'dataset_sha256', 'manifest_sha256', 'checkpoint_sha256', 'source_archive_sha256'):
            for bad in (None, '', 'A' * 64, 'g' * 64, 7):
                with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                    t.train(**dict(kwargs, **{name: bad}))
            missing = dict(kwargs); missing.pop(name)
            with self.assertRaises(TypeError):
                t.train(**missing)
        for name in ('expected_target', 'qualification', 'qualification_sha256', 'diagnostic_overrides', 'stop_after', 'resume',
                     'source_archive'):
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

    def build_pin(self, **changes):
        import hashlib
        from gpu_engine import v5_reply_contract as c, v5_reply_train as t
        record = dict(schema=t.BUILD_PIN_SCHEMA, purpose='diagnostic', build_commit='a' * 40,
                      build_source_archive_sha256=self.env['expected_binding']['source_archive_sha256'],
                      closure_table_sha256='c' * 64)
        record.update(changes)
        raw = c.canonical(record)
        return dict(build_pin=raw, build_pin_sha256=hashlib.sha256(raw).hexdigest())

    def registered_pins(self, digest, **extra):
        """The Captain's registered pins file naming ``digest``: (path, sha256) as train() arguments."""
        import hashlib
        from gpu_engine import v5_reply_contract as c, v5_reply_train as t
        raw = c.canonical(dict(schema=t.REGISTERED_PINS_SCHEMA, registered_build_pin_sha256=digest, **extra))
        path = self.root/('PINS-%s.json' % hashlib.sha256(raw).hexdigest()[:12])
        path.write_bytes(raw)
        return dict(registered_pins=path, registered_pins_sha256=hashlib.sha256(raw).hexdigest())

    def test_registered_mode_requires_calculator_accelerator_and_exact_recipe(self):
        pin = self.build_pin(purpose='registered')
        authority = self.registered_pins(pin['build_pin_sha256'])
        with self.assertRaisesRegex(ValueError, 'requires the pinned build head'):
            self.run_fit('r0', mode='registered', diagnostic_overrides=None, device='cuda:0', **authority)
        diagnostic = self.build_pin()
        with self.assertRaisesRegex(ValueError, 'refuses a diagnostic-purpose build pin'):
            self.run_fit('rd', mode='registered', diagnostic_overrides=None, device='cuda:0', **diagnostic,
                         **self.registered_pins(diagnostic['build_pin_sha256']))
        with self.assertRaisesRegex(ValueError, 'exact arm recipe'):
            self.run_fit('r1', mode='registered', **pin, **authority)
        with self.assertRaisesRegex(ValueError, 'accelerator'):
            self.run_fit('r2', mode='registered', diagnostic_overrides=None, **pin, **authority)
        with self.assertRaisesRegex(ValueError, 'calculator-on'):
            self.run_fit('r3', mode='registered', diagnostic_overrides=None, device='cuda:0', **pin, **authority)
        for bad in (dict(lr=1.), dict(epochs=0), dict(batch_size=2.0), None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_fit('r4', diagnostic_overrides=bad)

    def test_build_head_pin_binds_the_store_preparation_archive(self):
        import hashlib
        from gpu_engine import v5_reply_store as store, v5_reply_train as t
        binding = self.env['expected_binding']
        good = self.build_pin()
        self.assertEqual(t.require_build_head(binding, **good)['build_commit'], 'a' * 40)
        with patch.object(store, 'load_store', side_effect=AssertionError('store opened')):
            with self.assertRaisesRegex(ValueError, 'different build source archive'):
                self.run_fit('wrong', **self.build_pin(build_source_archive_sha256='4' * 64))
            tampered = dict(good, build_pin=good['build_pin'] + b' ')
            with self.assertRaisesRegex(ValueError, 'pin differs from its digest'):
                self.run_fit('tampered', **tampered)
            with self.assertRaises(ValueError):
                self.run_fit('half', build_pin=good['build_pin'], build_pin_sha256=None)
            for bad in (dict(schema='other'), dict(schema='pokezero.reply.build-pin.v1'), dict(purpose=None),
                        dict(purpose='release'), dict(build_commit='a' * 7), dict(closure_table_sha256=None)):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    t.require_build_head(binding, **self.build_pin(**bad))
            raw = good['build_pin'][:-1] + b',"note":"x"}'
            with self.assertRaisesRegex(ValueError, 'malformed build-head pin'):
                t.require_build_head(binding, build_pin=raw, build_pin_sha256=hashlib.sha256(raw).hexdigest())
        for name in ('wrong', 'tampered', 'half'):
            self.assertFalse((self.root/name).exists())
        result = self.run_fit('pinned', stop_after=3, **good)
        expected = dict(build_pin_sha256=good['build_pin_sha256'], purpose='diagnostic', build_commit='a' * 40,
                        build_source_archive_sha256=binding['source_archive_sha256'], closure_table_sha256='c' * 64)
        self.assertEqual(result['build'], expected)
        self.assertEqual(result['mode'], 'diagnostic')
        from v5_reply_c_fixtures import source_archive
        self.assertEqual(result['fit_source_archive_sha256'], source_archive()[1])
        self.assertEqual(self.final('pinned')[0]['signature']['build'], expected)
        with self.assertRaisesRegex(ValueError, 'differs'):       # the build head is part of the resumed signature
            self.run_fit('pinned', resume=True)
        self.assertEqual(self.run_fit('pinned', resume=True, **good)['status'], 'complete')
        unpinned = self.run_fit('unpinned', stop_after=3)
        self.assertIsNone(unpinned['build'])                       # a diagnostic fit records the build head as absent
        # Two valid but different pins for the same build archive: a resume under the other refuses.
        other = self.build_pin(closure_table_sha256='d' * 64)
        self.assertNotEqual(other['build_pin_sha256'], good['build_pin_sha256'])
        self.run_fit('two-pins', stop_after=3, **good)
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.run_fit('two-pins', resume=True, **other)
        completed = self.run_fit('two-pins', resume=True, **good)
        # Consumers require the verified generation's mode, not the receipt.
        t.selected_state(self.root/'two-pins', generation_sha256=completed['generation_sha256'], mode='diagnostic')
        with self.assertRaisesRegex(ValueError, 'another mode'):
            t.selected_state(self.root/'two-pins', generation_sha256=completed['generation_sha256'], mode='registered')

    def test_a_caller_binding_refreshed_during_startup_cannot_sign_another_build(self):
        import copy
        import v5_reply_c_fixtures as fx
        from gpu_engine import v5_reply_train as t, v5_reply_worker as w
        original = fx.binding
        with patch.object(fx, 'binding', lambda sha: dict(original(sha), source_archive_sha256='5' * 64)):
            other = fx.build_store(self.root/'build-b', self.checkpoint_sha256)       # a genuine store of build B
        caller = copy.deepcopy(self.env['expected_binding'])                            # initially names build A
        pin = self.build_pin()                                                          # pinned build A
        self.assertEqual(t.require_build_head(caller, **pin)['build_source_archive_sha256'], '3' * 64)
        real = w.SourceArchive
        def refresh(*args, **kwargs):           # after the pin check, before the role preflight
            caller.clear(); caller.update(copy.deepcopy(other['expected_binding']))
            return real(*args, **kwargs)
        kwargs = fx.train_kwargs(other, self.checkpoint, self.checkpoint_sha256, self.root/'refreshed', **pin)
        kwargs['expected_binding'] = caller
        with patch.object(w, 'SourceArchive', side_effect=refresh):
            with self.assertRaises(ValueError):
                t.train(**kwargs)
        self.assertEqual(caller['source_archive_sha256'], '5' * 64)                    # the refresh did happen
        self.assertFalse((self.root/'refreshed').exists())                             # nothing was signed

    def test_registered_build_pin_digest_comes_only_from_the_pins_file(self):
        from gpu_engine import v5_reply_train as t
        approved = self.build_pin(purpose='registered')
        authority = self.registered_pins(approved['build_pin_sha256'])
        other = self.build_pin(purpose='registered', closure_table_sha256='d' * 64)    # valid, registered, not approved
        registered = dict(mode='registered', diagnostic_overrides=None, device='cuda:0')
        # Direct calls: missing authority refuses; so does another valid registered pin, with or without its own digest.
        for name, extra, message in (
                ('no-authority', dict(approved), "Captain's registered pins file"),
                ('half-authority', dict(approved, registered_pins=authority['registered_pins']), "Captain's registered pins file"),
                ('other-digest', dict(other, **authority), "not the Captain's registered build pin"),
                ('other-bytes', dict(other, build_pin_sha256=None, **authority), 'pin differs from its digest'),
                ('wrong-file', dict(approved, registered_pins=authority['registered_pins'],
                                    registered_pins_sha256='0' * 64), 'digest')):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                self.run_fit(name, **registered, **extra)
            self.assertFalse((self.root/name).exists())
        # The caller may omit the digest: train() resolves it from the file and checks the pin bytes against it.
        with self.assertRaisesRegex(ValueError, 'calculator-on'):
            self.run_fit('resolved', **registered, **dict(approved, build_pin_sha256=None), **authority)
        with self.assertRaisesRegex(ValueError, 'registered fits only'):
            self.run_fit('diagnostic-with-file', **self.build_pin(), **authority)
        # The pins file is exactly the two adopted fields.
        self.assertEqual(t.registered_build_pin_sha256(authority['registered_pins'], authority['registered_pins_sha256']),
                         approved['build_pin_sha256'])
        extended = self.registered_pins(approved['build_pin_sha256'], note='x')
        with self.assertRaisesRegex(ValueError, "Captain's registered pins file"):
            t.registered_build_pin_sha256(extended['registered_pins'], extended['registered_pins_sha256'])

    def test_diagnostic_overrides_are_a_detached_snapshot(self):
        from gpu_engine import v5_reply_train as t, v5_reply_worker as w
        overrides = dict(epochs=3, batch_size=4, validate_every=4)
        real = w.SourceArchive
        def change(*args, **kwargs):            # after validation, while the fit starts up
            overrides.update(epochs=1, validate_every=1)
            return real(*args, **kwargs)
        with patch.object(w, 'SourceArchive', side_effect=change):
            result = self.run_fit('overrides', stop_after=3, diagnostic_overrides=overrides)
        self.assertEqual(overrides['epochs'], 1)                                         # the caller's dict changed
        document = self.final('overrides')[0]
        self.assertEqual(document['signature']['overrides'], dict(epochs=3, batch_size=4, validate_every=4))
        self.assertEqual(document['signature']['total_steps'], 24)
        self.assertEqual(result['status'], 'interrupted')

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

    def test_holdout_declaration_refuses_before_any_snapshot(self):
        from v5_reply_c_fixtures import DEFAULT_GAMES, HOLDOUT_GAME, build_store, train_kwargs
        from gpu_engine import v5_reply_store as store, v5_reply_train as t
        env = build_store(self.root/'mixed', self.checkpoint_sha256, games=DEFAULT_GAMES + (HOLDOUT_GAME,))
        with store.load_store(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                              expected_binding=env['expected_binding'], purpose='inspect') as source:
            self.assertEqual(source.count('holdout'), 6)        # the inventory really holds hold-out rows
        snapshots = []
        original = store.snapshot
        def spy(*args, **kwargs):
            snapshots.append(args)
            return original(*args, **kwargs)
        with patch.object(store, 'snapshot', spy):
            with self.assertRaisesRegex(ValueError, 'prohibited from fitting: holdout'):
                t.train(**train_kwargs(env, self.checkpoint, self.checkpoint_sha256, self.root/'mixed-fit'))
        self.assertEqual(snapshots, [])
        self.assertFalse((self.root/'mixed-fit').exists())

    def test_materialized_non_fit_role_refuses_before_any_snapshot(self):
        import hashlib
        import shutil
        from gpu_engine import v5_reply_contract as c, v5_reply_store as store, v5_reply_train as t
        root = self.root/'forged'; shutil.copytree(self.env['store'], root)
        manifest = c_document(root/'manifest.json')
        retired, = [r for r in manifest['records'] if r['split'] == 'retired']
        self.assertEqual((retired['rows'], retired['status']), (0, 'excluded'))
        retired['rows'] = 1
        raw = c.canonical(manifest); (root/'manifest.json').write_bytes(raw)
        record = c_document(root/'store.json'); record['manifest_sha256'] = hashlib.sha256(raw).hexdigest()
        raw_store = c.canonical(record); (root/'store.json').write_bytes(raw_store)
        with patch.object(store, 'snapshot', side_effect=AssertionError('snapshot acquired')):
            with self.assertRaisesRegex(ValueError, 'non-fit role carries prepared rows: retired'):
                self.run_fit('forged-fit', store=root, store_sha256=hashlib.sha256(raw_store).hexdigest(),
                             manifest_sha256=record['manifest_sha256'])

    def test_signature_binds_source_archive_and_effective_numerics(self):
        from v5_reply_c_fixtures import source_archive
        self.run_fit('ctx', stop_after=3)
        document, _, _ = self.final('ctx')
        context = document['signature']['worker']
        self.assertEqual(context['source_archive_sha256'], source_archive()[1])
        for module in ('src/pokezero/v5_model.py', 'src/pokezero/v5_calc_model.py', 'gpu_engine/v5_model.py',
                       'gpu_engine/v5_reply_model.py', 'gpu_engine/v5_reply_train.py'):
            self.assertRegex(context['modules'][module], '^[0-9a-f]{64}$')
        numerics = context['numerics']
        self.assertEqual((numerics['default_dtype'], numerics['float32_matmul_precision']), ('torch.float32', 'highest'))
        self.assertEqual((numerics['deterministic_algorithms'], numerics['deterministic_warn_only']), (True, False))
        self.assertEqual((numerics['matmul_tf32'], numerics['cudnn_tf32'], numerics['cudnn_benchmark'],
                          numerics['cudnn_deterministic']), (False, False, False, True))
        self.assertEqual(numerics['autocast'], dict(cpu=False, cuda=False))
        self.assertIsNone(numerics['cublas_workspace_config'])        # recorded for accelerator fits only
        import torch
        self.assertEqual(numerics['blas'], dict(preferred_blas=str(torch._C._BlasBackend.Cublas), mha_fastpath=True,
                         blas_environment=dict(TORCH_BLAS_PREFER_CUBLASLT=None, CUBLASLT_WORKSPACE_SIZE=None),
                         cublas_workspace_bytes=None, cublaslt_workspace_bytes=None))
        self.assertEqual(numerics['threads'], 1)

    def archive(self, name, members):
        import hashlib
        import tarfile
        path = self.root/name
        with tarfile.open(path, 'w:gz', compresslevel=1) as archive:
            for arcname, raw in members.items():
                info = tarfile.TarInfo(arcname); info.size = len(raw)
                archive.addfile(info, io.BytesIO(raw))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def source_members(self):
        import tarfile
        from v5_reply_c_fixtures import source_archive
        with tarfile.open(source_archive()[0], 'r:gz') as archive:
            return {info.name: archive.extractfile(info).read() for info in archive if info.isreg()}

    def test_source_archive_must_be_the_tree_that_executes(self):
        from v5_reply_c_fixtures import source_archive
        path, digest = source_archive()
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.run_fit('pin', source_archive_sha256='0' * 64)
        members = self.source_members()
        changed = dict(members); changed['src/pokezero/v5_model.py'] += b'\n# another network implementation\n'
        bad, bad_sha = self.archive('changed.tgz', changed)
        with self.assertRaisesRegex(ValueError, 'differs from the source archive: src/pokezero/v5_model.py'):
            self.run_fit('changed', source_archive=bad, source_archive_sha256=bad_sha)
        missing = dict(members); missing.pop('src/pokezero/v5_calc_model.py')
        bad, bad_sha = self.archive('missing.tgz', missing)
        with self.assertRaisesRegex(ValueError, 'not a member of the source archive: pokezero.v5_calc_model'):
            self.run_fit('missing', source_archive=bad, source_archive_sha256=bad_sha)
        import sys
        import types
        outside = types.ModuleType('pokezero.v5_outside_layer'); outside.__file__ = str(self.root/'v5_outside_layer.py')
        sys.modules['pokezero.v5_outside_layer'] = outside
        try:
            with self.assertRaisesRegex(ValueError, 'outside the verified source tree: pokezero.v5_outside_layer'):
                self.run_fit('outside')
        finally:
            sys.modules.pop('pokezero.v5_outside_layer', None)
        for name in ('pin', 'changed', 'missing', 'outside'):
            self.assertFalse((self.root/name).exists())

    def test_module_imported_mid_fit_is_checked_at_publication(self):
        import sys
        import types
        from gpu_engine import v5_reply_train as t
        original = t.publish_generation
        calls = []
        def late_import(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                sys.modules['gpu_engine.v5_late_layer'] = late
            return original(*args, **kwargs)
        late = types.ModuleType('gpu_engine.v5_late_layer'); late.__file__ = str(self.root/'v5_late_layer.py')
        try:
            with patch.object(t, 'publish_generation', late_import):
                with self.assertRaisesRegex(ValueError, 'outside the verified source tree: gpu_engine.v5_late_layer'):
                    self.run_fit('late')
        finally:
            sys.modules.pop('gpu_engine.v5_late_layer', None)

    def test_resume_refuses_a_different_worker_context(self):
        self.run_fit('ctx', stop_after=3)
        # The same members repacked: every file still matches the tree, but the archive is another one.
        other, other_sha = self.archive('other.tgz', self.source_members())
        from v5_reply_c_fixtures import source_archive
        self.assertNotEqual(other_sha, source_archive()[1])
        with self.assertRaisesRegex(ValueError, 'worker context differs from the checkpoint: source_archive_sha256'):
            self.run_fit('ctx', resume=True, source_archive=other, source_archive_sha256=other_sha)
        with self.assertRaisesRegex(ValueError, 'worker context differs from the checkpoint: numerics.threads'):
            self.run_fit('ctx', resume=True, threads=2)
        from gpu_engine import v5_reply_worker as w
        real = w.effective_numerics
        def other_runtime(device, threads):
            return dict(real(device, threads), torch='0.0.other')
        with patch.object(w, 'effective_numerics', other_runtime):
            with self.assertRaisesRegex(ValueError, 'worker context differs from the checkpoint: numerics.torch'):
                self.run_fit('ctx', resume=True)
        self.run_fit('ctx', resume=True, threads=1)

    def test_inherited_autocast_and_ineffective_numerics_refuse(self):
        import os
        import torch
        from gpu_engine import v5_reply_worker as w
        with torch.autocast('cpu', dtype=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, 'autocast'):
                self.run_fit('autocast')
        self.assertFalse((self.root/'autocast').exists())
        with patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=False):
            with self.assertRaisesRegex(ValueError, 'deterministic algorithms'):
                w.effective_numerics('cpu', 1)
        with patch.object(torch, 'get_default_dtype', return_value=torch.float64):
            with self.assertRaisesRegex(ValueError, 'float32 default'):
                w.effective_numerics('cpu', 1)
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':0:0'}):
            with self.assertRaisesRegex(ValueError, 'CUBLAS_WORKSPACE_CONFIG'):
                w.configure('cuda:0', 1, 0)
        environment = {k: v for k, v in os.environ.items() if k != 'CUBLAS_WORKSPACE_CONFIG'}
        with patch.dict(os.environ, environment, clear=True), patch.object(torch.cuda, 'is_initialized', return_value=True):
            with self.assertRaisesRegex(ValueError, 'before CUDA initializes'):
                w.configure('cuda:0', 1, 0)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            self.assertEqual(w.autocast_state()['cpu'], True)
            with self.assertRaisesRegex(ValueError, 'autocast'):
                w.configure('cpu', 1, 0)
        w.configure('cpu', 1, 0)

    def test_blas_workspace_and_attention_dispatch_are_bound_and_refused_when_changed(self):
        import os
        import torch
        from gpu_engine import v5_reply_worker as w
        cuda_api = torch.backends.cuda
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}), \
                patch.object(torch.cuda, 'is_initialized', return_value=True):
            with self.assertRaisesRegex(ValueError, 'before CUDA initializes'):
                w.configure('cuda:0', 1, 0)                 # an already-initialized CUDA never enters
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}), \
                patch.object(cuda_api, 'cublaslt_workspace_size', return_value=1 << 20):
            with patch.object(cuda_api, 'cublas_workspace_size', return_value=4096 * 1024 * 8):
                state = w.blas_state(True)
                self.assertEqual((state['cublas_workspace_bytes'], state['cublaslt_workspace_bytes']), (4096 * 1024 * 8, 1 << 20))
            with patch.object(cuda_api, 'cublas_workspace_size', return_value=1 << 20):      # a setter overrode the env
                with self.assertRaisesRegex(ValueError, 'effective cuBLAS workspace differs'):
                    w.blas_state(True)
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}), \
                patch.object(cuda_api, 'cublas_workspace_size', return_value=4096 * 1024 * 8), \
                patch.object(cuda_api, 'cublaslt_workspace_size', None):
            with self.assertRaisesRegex(ValueError, 'unsupported runtime: required read-back cublaslt_workspace_size'):
                w.blas_state(True)
        with patch.object(cuda_api, 'preferred_blas_library', return_value=torch._C._BlasBackend.Cublaslt):
            with self.assertRaisesRegex(ValueError, 'default BLAS library'):
                self.run_fit('blas')
        with patch.object(cuda_api, 'preferred_blas_library', None):
            with self.assertRaisesRegex(ValueError, 'unsupported runtime: required read-back preferred_blas_library'):
                self.run_fit('blas-unsupported')
        with patch.object(torch.backends.mha, 'get_fastpath_enabled', None):
            with self.assertRaisesRegex(ValueError, 'unsupported runtime: required read-back get_fastpath_enabled'):
                self.run_fit('mha-unsupported')
        with patch.dict(os.environ, {'TORCH_BLAS_PREFER_CUBLASLT': '1'}):
            with self.assertRaisesRegex(ValueError, 'environment overrides'):
                self.run_fit('blas-env')
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            with self.assertRaisesRegex(ValueError, 'attention fast path'):
                self.run_fit('mha')
        finally:
            torch.backends.mha.set_fastpath_enabled(True)
        for name in ('blas', 'blas-unsupported', 'mha-unsupported', 'blas-env', 'mha'):
            self.assertFalse((self.root/name).exists())
        # A setting changed during the fit refuses at the next publication.
        from gpu_engine import v5_reply_train as t
        original = t.publish_generation
        calls = []
        def flip(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                torch.backends.mha.set_fastpath_enabled(False)
            return original(*args, **kwargs)
        try:
            with patch.object(t, 'publish_generation', flip):
                with self.assertRaisesRegex(ValueError, 'attention fast path'):
                    self.run_fit('flip')
        finally:
            torch.backends.mha.set_fastpath_enabled(True)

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
