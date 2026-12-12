"""Reply model: zero-type identity, gender redaction, type fold, capacity and base contract."""
import copy
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gpu_engine import v5_reply_model as reply


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('jax'), 'Torch and JAX runtimes')
class ReplyModelTests(unittest.TestCase):
    def setUp(self):
        import torch
        from pokezero.v5_model import TOKEN_ROLES
        from v5_reply_c_fixtures import checkpoint_payload, config
        torch.set_num_threads(1)
        self.torch = torch
        self.config = config()
        self.base, self.payload = checkpoint_payload()
        torch.manual_seed(7)
        self.inputs = dict(categorical_ids=torch.randint(0, 16, (4, 1, 29, 41)),
                           numeric_features=torch.randn(4, 1, 29, 132) * .1,
                           token_type_ids=torch.tensor(TOKEN_ROLES).expand(4, 1, -1).clone(),
                           attention_mask=torch.ones(4, 1, 29, dtype=torch.bool),
                           history_mask=torch.ones(4, 1, dtype=torch.bool))
        self.inputs['categorical_ids'][:, :, 17:22, 3] = torch.arange(5) + 1
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def saved(self, payload=None, name='base.pt'):
        path = self.root/name
        self.torch.save(self.payload if payload is None else payload, path)
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def test_zero_type_identity_gender_invariance_and_tail_preserved(self):
        torch = self.torch
        model = reply.build(self.base, typed=True).eval()
        clean = {k: v.clone() for k, v in self.inputs.items()}
        clean['numeric_features'][:, :, :23, 34:36] = 0
        with torch.no_grad():
            expected = self.base(**clean).policy_logits
            actual = model(self.inputs, torch.arange(4))
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
            noisy = {k: v.clone() for k, v in self.inputs.items()}
            noisy['numeric_features'][:, :, :23, 34:36] = 900
            torch.testing.assert_close(model(noisy, torch.arange(4)), actual, rtol=0, atol=0)
            tail = {k: v.clone() for k, v in self.inputs.items()}
            tail['numeric_features'][:, :, 23:, 34:36] += 1
            self.assertFalse(torch.equal(model(tail, torch.arange(4)), actual))
        import jax.numpy as j
        from gpu_engine.v5_reply_serving import ServedReply
        masked = ServedReply.view({k: j.asarray(v.numpy()) for k, v in self.inputs.items()})
        np.testing.assert_array_equal(masked['numeric_features'][:, :, 23:], self.inputs['numeric_features'].numpy()[:, :, 23:])
        self.assertTrue((np.asarray(masked['numeric_features'])[:, :, :23, 34:36] == 0).all())

    def test_each_type_fold_matches_torch_and_served_jax(self):
        import jax.numpy as j
        from gpu_engine import v5_model, champion_evaluator
        from gpu_engine.v5_reply_serving import in_process_programs
        from pokezero.v5_model import build_v5_model
        torch = self.torch
        model = reply.build(self.base, typed=True).eval()
        with torch.no_grad():
            model.type_embedding.normal_(std=.1)
        declaration = dict(schema=reply.REPLY_SCHEMA, fixture=True)
        for kind in range(len(reply.TYPES)):
            written = reply.write_inference(model, self.payload, self.root/str(kind), opponent_type=kind,
                                            declaration=declaration, calculator_attached=False)
            params, config, metadata = v5_model.load(self.root/str(kind)/'reply.npz', enable_v5=True,
                expected_archive_sha256=written['archive_sha256'], expected_checkpoint_sha256=written['checkpoint_sha256'],
                expected_category_vocabulary_sha256=self.config.category_vocabulary_sha256,
                expected_label_vocabulary_sha256=self.config.label_vocabulary.sha256)
            self.assertEqual(metadata['extra'], declaration)
            # The explicitly diagnostic compile helper (plain functions, never a served reply).
            production = in_process_programs(champion_evaluator.V2ArchiveEvaluator(params, config, metadata, 'float32'))['production']
            with torch.no_grad():
                expected = model(self.inputs, torch.full((4,), kind)).numpy()
            actual = np.asarray(production(params, {k: j.asarray(v.numpy()) for k, v in self.inputs.items()})['policy_logits'])
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
            np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))
            folded = build_v5_model(config, enable_v5=True).eval()
            folded.load_state_dict(reply.fold_state(model, kind))
            clean = dict(self.inputs, numeric_features=self.inputs['numeric_features'].clone())
            clean['numeric_features'][:, :, :23, 34:36] = 0
            with torch.no_grad():
                np.testing.assert_allclose(folded(**clean).policy_logits.numpy(), expected, rtol=0, atol=1e-5)
            checkpoint = torch.load(self.root/str(kind)/'reply.pt', weights_only=True)
            self.assertEqual(set(checkpoint), {'metadata', 'metadata_sha256', 'state_dict'})
            self.assertNotIn('training', checkpoint['metadata'])

    def test_capacity_expansion_preserves_function_and_every_added_unit_learns(self):
        torch = self.torch
        path, digest = self.saved()
        arm = reply.Arm('test-capacity', 'unified', 1e-2, 1e-2, 0., layers=3, expert_width=24, width=8)
        with patch.object(reply, 'ARMS', {'test-capacity': arm}):
            expanded, _, description = reply.load_base(path, expected_sha256=digest, arm_name='test-capacity',
                                                       calculator=None, mode='diagnostic')
        self.assertEqual(description['architecture'], dict(width=8, layers=3, expert_width=24))
        self.assertEqual(description['original'], dict(width=8, layers=1, expert_width=12))
        expanded.eval()
        with torch.no_grad():
            torch.testing.assert_close(expanded(**self.inputs).policy_logits, self.base(**self.inputs).policy_logits,
                                       rtol=0, atol=1e-5)
        model = reply.build(expanded, typed=True)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.5)
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        targets = torch.randn(4, 9)
        # Zero outgoing weights gate gradients one hop per update: an added block's
        # attention output learns first, then deeper incoming units. Four updates
        # cover every hop in this three-block fixture.
        for _ in range(4):
            optimizer.zero_grad()
            ((model(self.inputs, torch.arange(4)) - targets) ** 2).mean().backward()
            optimizer.step()
        after = dict(model.named_parameters())
        def moved(name, index=None):
            delta = (after[name].detach() - before[name])
            return bool((delta if index is None else delta[index]).abs().sum() > 0)
        attention = ('self_attn.in_proj_weight', 'self_attn.out_proj.weight', 'norm1.weight', 'norm2.weight')
        for layer in (1, 2):
            p = f'base.encoder.layers.{layer}.'
            for name in attention:
                self.assertTrue(moved(p + name), p + name)
        # Every expert of the inner added block and of the widened original block learns.
        for expert in range(3):
            for part in ('0.weight', '2.weight'):
                self.assertTrue(moved(f'base.encoder.layers.1.role_experts.experts.{expert}.{part}'))
            name = f'base.encoder.layers.0.role_experts.experts.{expert}.'
            self.assertTrue(moved(name + '0.weight', (slice(12, 24),)), 'incoming widened ' + name)
            self.assertTrue(moved(name + '2.weight', (slice(None), slice(12, 24))), 'outgoing widened ' + name)
        # In the top block only the action-token expert reaches the policy head;
        # with value and auxiliary heads frozen, the others have no objective, as in
        # the original top block. This is a property of policy-only fitting.
        top = 'base.encoder.layers.2.role_experts.experts.'
        self.assertTrue(moved(top + '1.0.weight') and moved(top + '1.2.weight'))
        for expert in (0, 2):
            self.assertFalse(moved(f'{top}{expert}.0.weight') or moved(f'{top}{expert}.2.weight'))

    def test_complete_original_contract_is_checked_before_expansion(self):
        torch = self.torch
        cases = {}
        truncated = copy.deepcopy(self.payload)
        key = 'encoder.layers.0.role_experts.experts.0.0.weight'
        truncated['state_dict'][key] = truncated['state_dict'][key][:6].clone()
        cases['truncated expert'] = truncated
        extra = copy.deepcopy(self.payload); extra['state_dict']['unexpected'] = torch.zeros(1)
        cases['extra tensor'] = extra
        missing = copy.deepcopy(self.payload); missing['state_dict'].pop('policy_head.bias')
        cases['missing tensor'] = missing
        nonfinite = copy.deepcopy(self.payload); nonfinite['state_dict']['policy_head.bias'][0] = float('nan')
        cases['nonfinite'] = nonfinite
        double = copy.deepcopy(self.payload); double['state_dict']['policy_head.bias'] = double['state_dict']['policy_head.bias'].double()
        cases['dtype'] = double
        for name, payload in cases.items():
            path, digest = self.saved(payload, name.replace(' ', '-') + '.pt')
            arm = reply.Arm('cap', 'unified', 1e-2, 1e-2, 0., layers=2, expert_width=24)
            with self.subTest(name=name), patch.object(reply, 'ARMS', {'cap': arm}), self.assertRaises(ValueError):
                reply.load_base(path, expected_sha256=digest, arm_name='cap', calculator=None, mode='diagnostic')
        path, digest = self.saved()
        for bad in (dict(layers=True), dict(layers=0), dict(expert_width=6), dict(width=16), dict(layers=2.0)):
            arm = reply.Arm('bad', 'unified', 1e-2, 1e-2, 0., **bad)
            with self.subTest(bad=bad), patch.object(reply, 'ARMS', {'bad': arm}), self.assertRaises(ValueError):
                reply.load_base(path, expected_sha256=digest, arm_name='bad', calculator=None, mode='diagnostic')
        with self.assertRaises(ValueError):
            reply.load_base(path, expected_sha256='f' * 64, arm_name='U-v5', calculator=None, mode='diagnostic')
        with self.assertRaises(ValueError):
            reply.load_base(path, expected_sha256=digest, arm_name='unregistered', calculator=None, mode='diagnostic')

    def test_calculator_declaration_must_match_and_registered_cannot_detach(self):
        from pokezero import v5_calc_model as cm
        from test_v5_calc_layer import stand_in
        path, digest = self.saved()
        tables, declared = stand_in(self.config.width)
        with self.assertRaisesRegex(ValueError, 'calculator differs'):
            reply.load_base(path, expected_sha256=digest, arm_name='U-v5', calculator=declared, mode='diagnostic')
        base = copy.deepcopy(self.base)
        cm.attach(base, declared)
        metadata = dict(self.payload['metadata'], **{cm.METADATA_KEY: declared})
        from gpu_engine import v5_model
        payload = dict(metadata=metadata, metadata_sha256=v5_model._sha(metadata), state_dict=base.state_dict(),
                       **{cm.TABLES_KEY: cm.payload_tables(tables)})
        on, on_digest = self.saved(payload, 'calc-on.pt')
        with self.assertRaisesRegex(ValueError, 'cannot detach'):
            reply.load_base(on, expected_sha256=on_digest, arm_name='U-v5', calculator=None, mode='registered')
        detached, _, description = reply.load_base(on, expected_sha256=on_digest, arm_name='U-v5',
                                                   calculator=None, mode='diagnostic')
        self.assertFalse(hasattr(detached, cm.MODULE))
        self.assertFalse(description['calculator_attached'])
        self.assertEqual(description['base_calculator'], declared)
        attached, _, description = reply.load_base(on, expected_sha256=on_digest, arm_name='U-v5',
                                                   calculator=declared, mode='registered')
        self.assertTrue(hasattr(attached, cm.MODULE) and description['calculator_attached'])
        changed = copy.deepcopy(declared); changed['width'] = 99
        with self.assertRaisesRegex(ValueError, 'calculator differs'):
            reply.load_base(on, expected_sha256=on_digest, arm_name='U-v5', calculator=changed, mode='registered')
        model = reply.build(attached, typed=True)
        with self.assertRaisesRegex(ValueError, 'prepared calculator inputs'):
            model(self.inputs, self.torch.arange(4))
        metadata, tables_out = reply.inference_payload(payload, calculator_attached=False)
        self.assertNotIn(cm.METADATA_KEY, metadata); self.assertEqual(tables_out, {})

    def test_bench_permutation_matches_independent_legacy_inputs_and_labels(self):
        from gpu_engine.v5_reply_augmentation import permute_bench, CALC_TOKEN_ORDER
        from gpu_engine.human_reply_train import shuffle_bench
        torch = self.torch
        legal = np.array([[True, False, True, False, True, False, True, False, True]]*4)
        labels = np.array([0, 4, 8, -1])
        old = {k: v[:, 0, :23].numpy().copy() for k, v in self.inputs.items() if k != 'history_mask'}
        old.update(legal=legal.copy(), label=labels.copy())
        permutation = shuffle_bench(old, 41)
        fresh, got_legal, got_labels = permute_bench(self.inputs, torch.tensor(legal), torch.tensor(labels), torch.tensor(permutation))
        for key in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
            np.testing.assert_array_equal(fresh[key][:, 0, :23], old[key])
            torch.testing.assert_close(fresh[key][:, :, 23:], self.inputs[key][:, :, 23:], rtol=0, atol=0)
        np.testing.assert_array_equal(got_legal, old['legal'])
        np.testing.assert_array_equal(got_labels, old['label'])
        self.assertEqual(fresh[CALC_TOKEN_ORDER].shape, (4, 29))
        with self.assertRaisesRegex(ValueError, 'already applied'):
            permute_bench(fresh, got_legal, got_labels, torch.tensor(permutation))
        with self.assertRaisesRegex(ValueError, 'five-slot permutation'):
            permute_bench(self.inputs, got_legal, got_labels, torch.zeros(4, 5, dtype=torch.long))

    def test_calculator_bench_token_gather_matches_independent_cell_reindexing(self):
        from gpu_engine.v5_reply_augmentation import permute_bench, CALC_TOKEN_ORDER
        from pokezero import v5_calc_model as cm
        from test_v5_calc_model import random_inputs
        from test_v5_calc_layer import stand_in
        torch = self.torch
        _, declared = stand_in(self.config.width)
        self.base.v5_calc = cm.V5CalcLayer(self.config.width, declared, dtype=self.base.numeric_projection.weight.dtype)
        with torch.no_grad():
            for block in self.base.v5_calc.blocks.values():
                block.shared.normal_(std=.01)
                block.bias.normal_(std=.01)
        features, index = random_inputs(92, b=4, m=4)
        features, index = cm.torch_inputs(features, index)
        features = {key: value.float() if value.is_floating_point() else value for key, value in features.items()}
        canonical = dict(self.inputs)
        canonical.update({cm.STORE_PREFIX + k: v for k, v in features.items()})
        canonical.update({cm.STORE_PREFIX + cm.INDEX_PREFIX + k: v for k, v in index.items()})
        permutation = torch.tensor([[4, 1, 3, 0, 2], [1, 2, 3, 4, 0], [0, 4, 3, 2, 1], [3, 1, 0, 2, 4]])
        shuffled, _, _ = permute_bench(canonical, torch.ones(4, 9, dtype=torch.bool), torch.tensor([4, 0, 7, -1]), permutation)
        own = torch.cat([torch.zeros(4, 1, dtype=torch.long), permutation + 1], 1)
        inverse = own.argsort(1)
        all_mons = torch.cat([own, torch.arange(6, 12).expand(4, -1)], 1)
        def gather(value, axis, order):
            shape = [4] + [1]*(value.ndim-1); shape[axis] = order.shape[1]
            size = list(value.shape); size[axis] = order.shape[1]
            return value.gather(axis, order.reshape(shape).expand(size))
        reference = dict(shuffled); reference.pop(CALC_TOKEN_ORDER)
        for key, axis, order in (
                ('mine', 1, own), ('cell_mine', 1, own), ('theirs', 3, own), ('cell_theirs', 3, own),
                ('pair', 1, own), ('pair_present', 1, own), ('mon', 1, all_mons),
                ('mon_present', 1, all_mons), ('move_desc', 1, all_mons)):
            reference[cm.STORE_PREFIX + key] = gather(features[key], axis, order)
        prefix = cm.STORE_PREFIX + cm.INDEX_PREFIX
        reference[prefix + 'own_active'] = inverse.gather(1, index['own_active'][:, None]).squeeze(1)
        reference[prefix + 'switch_own'] = inverse.gather(1, index['switch_own'].gather(1, permutation))
        reference[prefix + 'switch_ok'] = index['switch_ok'].gather(1, permutation)
        model = reply.build(self.base, typed=True).eval()
        a = model(shuffled, torch.arange(4)); a.sum().backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        b = model(reference, torch.arange(4)); b.sum().backward()
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
        for name, parameter in model.named_parameters():
            if name in grads:
                torch.testing.assert_close(grads[name], parameter.grad, rtol=1e-4, atol=1e-5)
        self.assertTrue(any('v5_calc' in name and bool(value.abs().sum()) for name, value in grads.items()))

    def test_frozen_heads_and_untyped_arm(self):
        model = reply.build(self.base, typed=False)
        self.assertFalse(model.type_embedding.requires_grad)
        frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
        self.assertIn('type_embedding', frozen)
        self.assertTrue(any(n.startswith('base.value_') for n in frozen))
        self.assertFalse(any(n.startswith('base.policy_head') for n in frozen))
        with self.assertRaises(ValueError):
            reply.build(self.base, typed=1)
        with self.assertRaises(ValueError):
            reply.fold_state(model, 6)


if __name__ == '__main__':
    unittest.main()
