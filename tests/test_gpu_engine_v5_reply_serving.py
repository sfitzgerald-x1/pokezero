"""Atomic export bound to fit identity, and the pinned serving loader's refusals."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('jax'), 'Torch and JAX runtimes')

def tree(names, obs_keys=None):
    """The serving program's argument key structure as offline compilation records it."""
    from gpu_engine.v5_reply_serving import OBSERVATION_KEYS
    keys = list(OBSERVATION_KEYS) if obs_keys is None else obs_keys
    return ['builtins', 'tuple', None, [['builtins', 'dict', list(names), [None] * len(names)],
                                        ['builtins', 'dict', keys, [None] * len(keys)]]]


def served_rows(n):
    rng = np.random.default_rng(n)
    return dict(label=np.zeros(n, np.int64), categorical_ids=np.zeros((n, 29, 41), np.int32),
                numeric_features=rng.normal(size=(n, 29, 132)).astype(np.float32),
                token_type_ids=np.zeros((n, 29), np.int32), attention_mask=np.ones((n, 29), bool))

class ExportServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from v5_reply_c_fixtures import build_store, train_kwargs, write_checkpoint
        from gpu_engine import v5_reply_train as t, v5_reply_serving as s
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.checkpoint, cls.checkpoint_sha256, _, _ = write_checkpoint(cls.root)
        cls.env = build_store(cls.root/'data', cls.checkpoint_sha256)
        cls.run_dir = cls.root/'run'
        cls.result = t.train(**train_kwargs(cls.env, cls.checkpoint, cls.checkpoint_sha256, cls.run_dir,
                                            diagnostic_overrides=dict(epochs=2, batch_size=4, validate_every=3)))
        cls.calculator = {key: None for key in s.CALCULATOR_KEYS}
        cls.namespace = cls.env['expected_binding']['category_vocabulary_sha256']
        cls.serving = s.declaration(precision='float32', calculator_executable_sha256=None, qualified_serving_sha256=None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def export(self, name, **overrides):
        from gpu_engine import v5_reply_export as e
        kw = dict(generation_sha256=self.result['generation_sha256'], checkpoint=self.checkpoint,
                  checkpoint_sha256=self.checkpoint_sha256, dataset_sha256=self.env['dataset_sha256'],
                  store_sha256=self.env['store_sha256'], manifest_sha256=self.env['manifest_sha256'],
                  category_vocabulary_sha256=self.namespace, qualification_sha256=None,
                  calculator=self.calculator, serving=self.serving, opponent_type='unknown', purpose='diagnostic')
        kw.update(overrides)
        return e.export(self.run_dir, self.root/name, **kw)

    def load(self, name, exported, **overrides):
        from gpu_engine import v5_reply_serving as s
        kw = dict(export_sha256=exported['export_sha256'], purpose='diagnostic', opponent_type='unknown',
                  base_checkpoint_sha256=self.checkpoint_sha256, dataset_sha256=self.env['dataset_sha256'],
                  store_sha256=self.env['store_sha256'], manifest_sha256=self.env['manifest_sha256'],
                  category_vocabulary_sha256=self.namespace, qualification_sha256=None,
                  calculator=self.calculator, serving=self.serving, serving_program=None,
                  route_qualification=None, route_qualification_sha256=None)
        kw.update(overrides)
        return s.load_served(self.root/name, **kw)

    def validation_rows(self):
        from gpu_engine import v5_reply_store as store
        with store.load_store(self.env['store'], store_sha256=self.env['store_sha256'],
                dataset_sha256=self.env['dataset_sha256'], expected_binding=self.env['expected_binding'],
                purpose='fit', expected_target=None, qualification=None) as source:
            return source.batch('validation', np.arange(source.count('validation')))

    def trainer_logits(self, rows, kind):
        import torch
        from gpu_engine import v5_reply_model as m, v5_reply_train as t
        _, selected, predictions = t.selected_state(self.run_dir, generation_sha256=self.result['generation_sha256'])
        base, _, _ = m.load_base(self.checkpoint, expected_sha256=self.checkpoint_sha256, arm_name='U-v5',
                                 calculator=None, mode='diagnostic')
        model = m.build(base, typed=True); model.load_state_dict(selected['model']); model.eval()
        with torch.no_grad():
            logits = model(t.tensor_batch(rows, 'cpu'), torch.full((len(rows['label']),), kind)).numpy()
            own = model(t.tensor_batch(rows, 'cpu'), torch.as_tensor(rows['opponent_type'])).numpy()
        return logits, own, predictions

    def test_served_predictions_equal_trainer_predictions(self):
        rows = self.validation_rows()
        for name, kind in (('unknown', 0), ('foulplay', 5)):
            exported = self.export('export-' + name, opponent_type=name)
            served = self.load('export-' + name, exported, opponent_type=name)
            actual = served.policy_logits(rows)
            expected, own, predictions = self.trainer_logits(rows, kind)
            np.testing.assert_allclose(own, predictions, rtol=0, atol=1e-5)    # stored selection predictions are the trainer's
            legal = rows['legal_action_mask']
            np.testing.assert_allclose(actual[legal], expected[legal], rtol=0, atol=1e-4)
            np.testing.assert_array_equal(np.where(legal, actual, -np.inf).argmax(-1),
                                          np.where(legal, expected, -np.inf).argmax(-1))
            self.assertFalse(actual.flags.writeable)
            receipt = served.receipt; receipt['purpose'] = 'registered'
            self.assertEqual(served.receipt['purpose'], 'diagnostic')
            with self.assertRaises(AttributeError):
                served.anything = 1
            self.assertEqual(exported['receipt']['fit']['store_sha256'], self.env['store_sha256'])
            self.assertEqual(exported['receipt']['generation_sha256'], self.result['generation_sha256'])
            self.assertEqual(exported['receipt']['selected'], self.result['best'])

    def test_loader_refuses_every_mismatch(self):
        from gpu_engine import v5_reply_serving as s
        exported = self.export('pinned')
        other = self.export('other-type', opponent_type='1500_plus')
        self.load('pinned', exported)
        changed_calc = dict(self.calculator, declaration={'version': 'other'})
        changed_serving = dict(self.serving, implementation_sha256='0' * 64)
        cases = {
            'store pin': dict(store_sha256='f' * 64),
            'dataset pin': dict(dataset_sha256='f' * 64),
            'manifest pin': dict(manifest_sha256='f' * 64),
            'category namespace': dict(category_vocabulary_sha256='f' * 64),
            'qualification pin on calculator-off': dict(qualification_sha256='a' * 64),
            'base pin': dict(base_checkpoint_sha256='f' * 64),
            'calculator declaration': dict(calculator=changed_calc),
            'serving implementation': dict(serving=changed_serving),
            'serving precision': dict(serving=dict(self.serving, precision='bfloat16')),
            'opponent type': dict(opponent_type='foulplay'),
            'registered purpose': dict(purpose='registered'),
            'foreign export pin': dict(export_sha256=other['export_sha256']),
            'null pin': dict(export_sha256=None),
            'serving program for calculator-off': dict(serving_program=dict(directory=str(self.root), identity={})),
            'route qualification for calculator-off': dict(route_qualification=b'{}', route_qualification_sha256='a' * 64),
        }
        for name, change in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.load('pinned', exported, **change)
        with self.assertRaises(ValueError):          # foreign export directory under the first pin
            self.load('other-type', exported)
        # A foreign archive placed in the pinned export directory.
        archive = self.root/'pinned'/'reply.npz'; original = archive.read_bytes()
        archive.write_bytes((self.root/'other-type'/'reply.npz').read_bytes())
        with self.assertRaises(ValueError):
            self.load('pinned', exported)
        archive.write_bytes(original)
        # The installed serving implementation differs from the selected one.
        with patch.object(s, 'implementation_sha256', return_value='1' * 64):
            with self.assertRaisesRegex(ValueError, 'installed serving'):
                self.load('pinned', exported)
        self.load('pinned', exported)
        with self.assertRaises(TypeError):
            s.load_served(self.root/'pinned', export_sha256=exported['export_sha256'])

    def test_export_refuses_unbound_or_overclaimed_routes(self):
        from gpu_engine import v5_reply_serving as s
        cases = {
            'registered from diagnostic': dict(purpose='registered'),
            'generation pin': dict(generation_sha256='f' * 64),
            'store pin': dict(store_sha256='f' * 64),
            'category namespace': dict(category_vocabulary_sha256='f' * 64),
            'qualification pin on calculator-off': dict(qualification_sha256='a' * 64),
            'calculator': dict(calculator=dict(self.calculator, qualification_sha256='a' * 64)),
            'serving': dict(serving=dict(self.serving, implementation_sha256='0' * 64)),
            'calculator executable for calc-off': dict(serving=dict(self.serving, calculator_executable_sha256='a' * 64)),
            'opponent type': dict(opponent_type='nobody'),
        }
        for name, change in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.export('bad-' + name.replace(' ', '-'), **change)
            self.assertFalse((self.root/('bad-' + name.replace(' ', '-'))).exists())
        self.export('once')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.export('once')

    def test_incomplete_or_tampered_fit_cannot_export(self):
        from v5_reply_c_fixtures import train_kwargs
        from gpu_engine import v5_reply_train as t
        partial = t.train(**train_kwargs(self.env, self.checkpoint, self.checkpoint_sha256, self.root/'partial',
                                         diagnostic_overrides=dict(epochs=2, batch_size=4, validate_every=3),
                                         stop_after=5))
        from gpu_engine import v5_reply_export as e
        with self.assertRaisesRegex(ValueError, 'completed fit'):
            e.export(self.root/'partial', self.root/'partial-export', generation_sha256=partial['generation_sha256'],
                     checkpoint=self.checkpoint, checkpoint_sha256=self.checkpoint_sha256,
                     dataset_sha256=self.env['dataset_sha256'], store_sha256=self.env['store_sha256'],
                     manifest_sha256=self.env['manifest_sha256'], category_vocabulary_sha256=self.namespace,
                     qualification_sha256=None, calculator=self.calculator, serving=self.serving,
                     opponent_type='unknown', purpose='diagnostic')

    def test_qualified_serving_program_is_read_once_digest_checked_and_device_bound(self):
        import hashlib, json
        import jax, jaxlib
        from gpu_engine import v5_reply_contract as c, v5_reply_serving as s
        identity = dict(schema=1, source='fixture', program='production', target_sha256='0' * 64,
                        runtime=dict(jax=jax.__version__, jaxlib=jaxlib.__version__), signature=[None, []], config=[])
        key = hashlib.sha256(c.canonical(identity)).hexdigest()
        root = self.root/'program'; (root/key).mkdir(parents=True)
        payload = b'not a real executable'
        digest = hashlib.sha256(payload).hexdigest()
        (root/key/'executable.jax').write_bytes(payload)
        (root/key/'manifest.json').write_bytes(json.dumps(dict(key=key, executable_sha256=digest)).encode())
        preparation = dict(jax=jax.__version__, jaxlib=jaxlib.__version__, device_class='NVIDIA GB300')
        calculator = dict(preparation=preparation, qualified_serving_sha256=digest)
        program = dict(directory=str(root), identity=identity)
        with self.assertRaisesRegex(ValueError, 'accelerator'):       # right bytes, but no qualified device here
            s._qualified_program(program, calculator=calculator, allowed_sha256=digest)
        with self.assertRaisesRegex(ValueError, 'digest differs'):
            s._qualified_program(program, calculator=calculator, allowed_sha256='a' * 64)
        with self.assertRaises(ValueError):
            s._qualified_program(program, calculator=calculator, allowed_sha256=None)
        with self.assertRaises((ValueError, OSError)):                # identity not the artifact's key
            s._qualified_program(dict(program, identity=dict(identity, program='other')), calculator=calculator,
                                 allowed_sha256=digest)
        with self.assertRaisesRegex(ValueError, 'runtime'):
            s._qualified_program(program, calculator=dict(calculator, preparation=dict(preparation, jax='0.0.0')),
                                 allowed_sha256=digest)
        (root/key/'manifest.json').write_bytes(json.dumps(dict(key=key, executable_sha256='b' * 64)).encode())
        with self.assertRaisesRegex(ValueError, 'manifest'):
            s._qualified_program(program, calculator=calculator, allowed_sha256=digest)

    def test_route_qualification_is_recomputed_and_fails_closed(self):
        import hashlib
        from types import SimpleNamespace
        from gpu_engine import v5_reply_contract as c, v5_reply_serving as s
        identity = dict(target_sha256='1' * 64, runtime=dict(jax='0.12.0'), signature=[None, []])
        program = dict(identity=identity, digest='2' * 64, device=SimpleNamespace(device_kind='NVIDIA GB300'), batch=64)
        calculator = dict(declaration=dict(calc=dict(tables_sha256='3' * 64)), qualification_sha256='7' * 64,
                          qualified_serving_sha256='2' * 64)
        route = s.route_identity(program, calculator=calculator, serving=self.serving)
        document = dict(schema=s.ROUTE_QUALIFICATION_SCHEMA, route=route, route_sha256=c.sha(route), scope='fixture',
                        evidence=[], passed=True)
        raw = c.canonical(document); pin = hashlib.sha256(raw).hexdigest()
        self.assertEqual(s._require_route(route, raw, pin, calculator=calculator)['route'], route)
        changes = dict(device=dict(program, device=SimpleNamespace(device_kind='NVIDIA H100')), batch=dict(program, batch=16),
                       bytes=dict(program, digest='4' * 64), target=dict(program, identity=dict(identity, target_sha256='5' * 64)))
        for name, other in changes.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'differs'):
                s._require_route(s.route_identity(other, calculator=calculator, serving=self.serving), raw, pin, calculator=calculator)
        with self.assertRaisesRegex(ValueError, 'differs'):
            s._require_route(s.route_identity(program, calculator=calculator,
                                              serving=dict(self.serving, implementation_sha256='6' * 64)), raw, pin,
                              calculator=calculator)
        for bad_raw, bad_pin in ((raw, 'f' * 64), (None, pin), (raw + b' ', pin)):
            with self.assertRaises(ValueError):
                s._require_route(route, bad_raw, bad_pin, calculator=calculator)
        for field, value in (('passed', False), ('route_sha256', '0' * 64), ('schema', 'other')):
            doc = dict(document, **{field: value}); r = c.canonical(doc)
            with self.subTest(field=field), self.assertRaises(ValueError):
                s._require_route(route, r, hashlib.sha256(r).hexdigest(), calculator=calculator)

    def test_route_extension_admits_only_its_program_bound_to_this_qualification(self):
        import hashlib
        from types import SimpleNamespace
        from gpu_engine import v5_reply_contract as c, v5_reply_serving as s
        identity = dict(target_sha256='1' * 64, runtime=dict(jax='0.12.0'), signature=[None, ['capacity-arm']])
        program = dict(identity=identity, digest='8' * 64, device=SimpleNamespace(device_kind='NVIDIA GB300'), batch=64)
        calculator = dict(declaration=dict(calc=dict(tables_sha256='3' * 64)), qualification_sha256='7' * 64,
                          qualified_serving_sha256='2' * 64)
        route = s.route_identity(program, calculator=calculator, serving=self.serving)
        def doc(**kw):
            value = dict(schema=s.ROUTE_EXTENSION_SCHEMA, route=route, route_sha256=c.sha(route), scope='fixture',
                         evidence=[], passed=True, calculator_qualification_sha256='7' * 64,
                         extends_serving_sha256='2' * 64, reference='fixture'); value.update(kw)
            raw = c.canonical(value); return raw, hashlib.sha256(raw).hexdigest()
        raw, pin = doc()
        document, allowed = s._route_document(raw, pin, calculator=calculator)
        self.assertEqual(allowed, '8' * 64)
        self.assertEqual(s._require_route(route, raw, pin, calculator=calculator)['route'], route)
        # The base schema never admits another program, even with the same route.
        base = dict(schema=s.ROUTE_QUALIFICATION_SCHEMA, route=route, route_sha256=c.sha(route), scope='fixture',
                    evidence=[], passed=True)
        base_raw = c.canonical(base)
        self.assertEqual(s._route_document(base_raw, hashlib.sha256(base_raw).hexdigest(), calculator=calculator)[1], '2' * 64)
        with self.assertRaisesRegex(ValueError, 'differs'):
            s._require_route(route, base_raw, hashlib.sha256(base_raw).hexdigest(), calculator=calculator)
        for field, value in (('calculator_qualification_sha256', '9' * 64), ('extends_serving_sha256', '9' * 64)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'not bound'):
                s._route_document(*doc(**{field: value}), calculator=calculator)
        with self.assertRaises(ValueError):                           # extension keys are mandatory
            value = dict(schema=s.ROUTE_EXTENSION_SCHEMA, route=route, route_sha256=c.sha(route), scope='fixture',
                         evidence=[], passed=True); r = c.canonical(value)
            s._route_document(r, hashlib.sha256(r).hexdigest(), calculator=calculator)
        other = s.route_identity(dict(program, digest='9' * 64), calculator=calculator, serving=self.serving)
        with self.assertRaisesRegex(ValueError, 'differs'):
            s._require_route(other, raw, pin, calculator=calculator)

    def test_program_signature_must_equal_export_weights_and_observation_layout(self):
        from gpu_engine import v5_reply_serving as s
        params = dict(b=np.zeros((2, 3), np.float32), a=np.zeros(4, np.int32))
        obs = [[[64, 1, 29], 'bool'], [[64, 1, 29, 41], 'int32'], [[64, 1], 'bool'], [[64, 1, 29, 132], 'float32'],
               [[64, 1, 29], 'int32']]
        good = [[[4], 'int32'], [[2, 3], 'float32']] + obs
        bound = s._bind_program(dict(identity=dict(signature=[tree(['a', 'b']), good])), params)
        self.assertEqual(bound['batch'], 64)
        self.assertEqual(list(bound['params']), ['a', 'b'])
        with self.assertRaises(TypeError):
            bound['params']['a'] = np.ones(4, np.int32)
        for bad in ([[[4], 'int32'], [[3, 2], 'float32']] + obs, [[[4], 'int32']] + obs,
                    [[[4], 'int32'], [[2, 3], 'float32']] + obs[:1] + [[[64, 1, 29, 41], 'int64']] + obs[2:]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s._bind_program(dict(identity=dict(signature=[tree(['a', 'b']), bad])), params)
        # Same sorted shapes and dtypes, but different NAMES: refused.
        renamed = dict(b=params['b'], c=params['a'])
        with self.assertRaisesRegex(ValueError, 'names differ'):
            s._bind_program(dict(identity=dict(signature=[tree(['a', 'b']), [[[2, 3], 'float32'], [[4], 'int32']] + obs])),
                            renamed)
        for broken in (None, tree(['a', 'b'], obs_keys=['x'] * 5), ['builtins', 'list', None, []]):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                s._bind_program(dict(identity=dict(signature=[broken, good])), params)

    def test_calculator_on_reply_runs_only_its_verified_weights(self):
        import jax
        from types import SimpleNamespace
        from gpu_engine import v5_reply_serving as s
        def function(params, observations):
            total = params['w'].sum() + observations['numeric_features'][:, 0, 0, :9]
            return dict(policy_logits=total, valid=observations['history_mask'][:, 0])
        example = dict(attention_mask=np.ones((2, 1, 29), bool), categorical_ids=np.zeros((2, 1, 29, 41), np.int32),
                       history_mask=np.ones((2, 1), bool), numeric_features=np.zeros((2, 1, 29, 132), np.float32),
                       token_type_ids=np.zeros((2, 1, 29), np.int32))
        # A real compiled program: its argument pytree must be exactly a dict of the verified names.
        executable = jax.jit(function).lower(dict(w=np.zeros(3, np.float32)), example).compile()
        def reply(weight):
            params = dict(w=np.full(3, weight, np.float32))
            sig = [tree(['w']), [[[3], 'float32'], [[2, 1, 29], 'bool'], [[2, 1, 29, 41], 'int32'], [[2, 1], 'bool'],
                                 [[2, 1, 29, 132], 'float32'], [[2, 1, 29], 'int32']]]
            program = s._bind_program(dict(identity=dict(signature=sig), executable=executable, digest='1' * 64,
                                           device=jax.devices('cpu')[0]), params)
            evaluator = SimpleNamespace(meta={'v5_calc': {'version': 'x'}}, params=params, identity=('fixture',),
                                        config=None, precision='float32')
            return s._qualified_reply(evaluator, dict(purpose='diagnostic'), program), params
        unknown, unknown_params = reply(1.); foulplay, foulplay_params = reply(2.)
        rows = served_rows(3)
        a, b = unknown.policy_logits(rows), foulplay.policy_logits(rows)
        np.testing.assert_array_equal(a, rows['numeric_features'][:, 0, :9] + 3.)      # the correct export runs
        np.testing.assert_array_equal(b, rows['numeric_features'][:, 0, :9] + 6.)
        # Crossed weights cannot be expressed: the call takes no parameters and no mapping is exposed.
        for params in (foulplay_params, unknown_params):
            with self.assertRaises(TypeError):
                unknown(params, {})
        with self.assertRaises(AttributeError):
            unknown.params
        unknown_params['w'] = foulplay_params['w']                 # the caller's own dict changes later
        np.testing.assert_array_equal(unknown.policy_logits(rows), a)
        with self.assertRaises(AttributeError):
            unknown._program = None
        empty = unknown.policy_logits(served_rows(0))
        self.assertEqual(empty.shape, (0, 9)); self.assertFalse(empty.flags.writeable)

    def test_replies_come_only_from_the_loader_and_off_means_no_calculator_keys(self):
        from types import SimpleNamespace
        from gpu_engine import v5_reply_serving as s
        with self.assertRaisesRegex(ValueError, 'only from load_served'):
            s.ServedReply(SimpleNamespace(meta={}, params={}), dict(purpose='diagnostic'))
        on = SimpleNamespace(meta={'v5_calc': {'version': 'x'}}, params={}, identity=('fixture',))
        with self.assertRaisesRegex(ValueError, 'calculator-attached'):
            s._calculator_off_reply(on, dict(purpose='diagnostic'))
        # Metadata saying "off" does not decide it: calculator parameter KEYS do.
        forged = SimpleNamespace(meta={}, identity=('fixture',), params={
            'v5_calc.blocks.0.weight': np.zeros(2, np.float32), 'v5_calc.tables.x': np.zeros(2, np.float32)})
        with self.assertRaises(ValueError):
            s._calculator_off_reply(forged, dict(purpose='diagnostic'))
        with self.assertRaises(ValueError):
            s._qualified_reply(on, dict(purpose='diagnostic'), dict(digest='1' * 64))   # unverified program

    def test_real_export_reply_takes_no_caller_parameters(self):
        import jax.numpy as j
        rows = self.validation_rows()
        exported = self.export('export-noparams')
        served = self.load('export-noparams', exported)
        other = self.export('export-noparams-foulplay', opponent_type='foulplay')
        crossed = self.load('export-noparams-foulplay', other, opponent_type='foulplay')
        inputs = {k: j.asarray(np.ascontiguousarray(rows[k][:, None])) for k in
                  ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask')}
        inputs['history_mask'] = j.ones((len(rows['label']), 1), bool)
        before = served.policy_logits(rows)
        np.testing.assert_array_equal(np.asarray(served(inputs).policy_logits)[rows['legal_action_mask']],
                                      before[rows['legal_action_mask']])
        self.assertFalse(np.array_equal(before, crossed.policy_logits(rows)))
        for reply in (served, crossed):
            self.assertFalse(hasattr(reply, 'params'))
            with self.assertRaises(TypeError):        # the crossed call cannot be expressed
                reply({}, inputs)
        self.assertEqual(served.policy_logits(rows).tobytes(), before.tobytes())

    def test_pinned_route_is_checked_before_any_program_bytes_are_read(self):
        from gpu_engine import v5_reply_serving as s
        identity = dict(target_sha256='1' * 64, runtime=dict(jax='0.12.0'), signature=[None, []])
        calculator = dict(declaration=dict(calc=dict(tables_sha256='3' * 64)))
        route = dict(s._route_static(identity, calculator=calculator, serving=self.serving),
                     serving_program_sha256='2' * 64, device_kind='NVIDIA GB300', batch=64)
        program = dict(directory=str(self.root/'does-not-exist'), identity=identity)
        s._preload_route(route, program, calculator=calculator, serving=self.serving)      # reads no file
        for field, value in (('offline_target_sha256', '0' * 64), ('program_identity_sha256', '0' * 64),
                             ('implementation_sha256', '0' * 64), ('signature_sha256', '0' * 64),
                             ('calculator_tables_sha256', '0' * 64)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'another program'):
                s._preload_route(dict(route, **{field: value}), program, calculator=calculator, serving=self.serving)
        with self.assertRaisesRegex(ValueError, 'another program'):
            s._preload_route(route, dict(program, identity=dict(identity, target_sha256='9' * 64)),
                             calculator=calculator, serving=self.serving)

    def test_registered_serving_requires_calculator_qualification_and_executable(self):
        from gpu_engine import v5_reply_contract as c, v5_reply_serving as s
        with self.assertRaisesRegex(ValueError, 'calculator-on declaration'):
            s.check_calculator(self.calculator, self.serving, 'registered')
        preparation = dict(mode='production', qualification_sha256='a' * 64, precision='float32',
                           jax=self.serving['jax'], jaxlib=self.serving['jaxlib'])
        on = dict(declaration={'version': 'x'}, preparation=preparation, qualification_sha256='a' * 64,
                  executable_sha256='b' * 64, executable_identity_sha256='c' * 64, qualified_serving_sha256='d' * 64,
                  repack=dict(schema=c.REPACK_SCHEMA))
        good = dict(self.serving, calculator_executable_sha256='b' * 64, qualified_serving_sha256='d' * 64)
        s.check_calculator(on, good, 'registered')
        s.check_calculator(on, good, 'diagnostic')
        cases = {
            'other executable': (on, dict(good, calculator_executable_sha256='e' * 64)),
            'other qualified serving': (on, dict(good, qualified_serving_sha256='e' * 64)),
            'calculator-off serving': (on, self.serving),
            'other runtime': (on, dict(good, jax='0.0.0')),
            'diagnostic target': (dict(on, preparation=dict(preparation, mode='diagnostic')), good),
            'other qualification': (dict(on, preparation=dict(preparation, qualification_sha256='f' * 64)), good),
            'no repack provenance': (dict(on, repack=None), good),
            'malformed executable': (dict(on, executable_sha256='x'), good),
        }
        for name, (calculator, serving) in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                s.check_calculator(calculator, serving, 'registered')
        with self.assertRaisesRegex(ValueError, 'float32'):
            s.declaration(precision='bfloat16', calculator_executable_sha256='b' * 64, qualified_serving_sha256='d' * 64)
        with self.assertRaisesRegex(ValueError, 'together'):
            s.declaration(precision='float32', calculator_executable_sha256='b' * 64, qualified_serving_sha256=None)


if __name__ == '__main__':
    unittest.main()
