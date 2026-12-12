"""Reply data privacy, support fallback, split, masking and metrics fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gpu_engine import v5_reply_data as data, v5_reply_metrics as metrics, v5_reply_views as views


class CalculatorPreparationTests(unittest.TestCase):
    def test_positive_zero_is_exact_and_preserves_nonzero_values(self):
        from gpu_engine.v5_reply_calculator import positive_zero
        original = np.array([-0., 0., -1., np.finfo(np.float16).smallest_subnormal], np.float32)
        result = positive_zero(original)
        np.testing.assert_array_equal(result, original)
        self.assertFalse(np.signbit(result[:2]).any())
        self.assertTrue(np.signbit(original[0]))
        np.testing.assert_array_equal(result[2:].view(np.uint32), original[2:].view(np.uint32))
        ints = np.array([0, 1], np.int32)
        self.assertIs(positive_zero(ints), ints)
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                positive_zero(np.array([bad]))

    def test_canonical_jax_kernel_reused_with_padding_and_frozen_tables(self):
        import jax
        import jax.numpy as jnp
        from pokezero import v5_calc_model as calc
        from gpu_engine.v5_reply_calculator import Calculator, validate_binding
        numeric = np.zeros((3, 29, 132), np.float32)
        numeric[:, 0, 0] = [1, 2, 3]
        numeric[:, :23, 34:36] = 9
        numeric[:, 23:, 34:36] = 7
        cats = np.zeros((3, 29, 41), np.int32); cats[:, 0, 0] = [4, 5, 6]
        packet = dict(label=np.arange(3), categorical_ids=cats, numeric_features=numeric)
        tables = {'scale': np.array(2, np.float32)}; traces = []
        def features(c, n, t, ops):
            traces.append((c.shape[0], ops.name))
            return dict(mine=jnp.stack((n[:, 0, 0]*t['scale'], n[:, 0, 34], n[:, 23, 34]), axis=1)
                        .astype(jnp.float16).astype(jnp.float32),
                        mask=c[:, 0, 0] > 4, index={'slot': c[:, 0, 0]})
        with jax.default_matmul_precision('highest'), jax.enable_x64(False), patch.object(calc, 'features_of', side_effect=features):
            prepare = Calculator(tables, chunk=2)
            validate_binding(prepare.binding)
            tables['scale'][...] = 100
            result = prepare(packet)
            again = prepare({k: v[:1] for k, v in packet.items()})
        self.assertEqual(traces, [(2, 'jax')])
        np.testing.assert_array_equal(result[calc.STORE_PREFIX+'mine'], [[2, 0, 7], [4, 0, 7], [6, 0, 7]])
        np.testing.assert_array_equal(again[calc.STORE_PREFIX+'mine'], [[2, 0, 7]])
        np.testing.assert_array_equal(result[calc.STORE_PREFIX+calc.INDEX_PREFIX+'slot'], [4, 5, 6])
        self.assertEqual(result[calc.STORE_PREFIX+'mask'].dtype, np.bool_)
        self.assertTrue((numeric[:, :23, 34:36] == 9).all())
        self.assertTrue((numeric[:, 23:, 34:36] == 7).all())
        self.assertIs(result['label'], packet['label'])

    def test_recipe_refuses_legacy_numpy_and_ambiguous_configuration(self):
        from gpu_engine.v5_reply_calculator import Calculator, RECIPE, ZERO_POLICY, validate_binding
        good = dict(recipe=RECIPE, zero_policy=ZERO_POLICY, platform='cpu', chunk=64,
                    tail_padding='repeat-first-row', jax='fixture', jaxlib='fixture', kernel_sha256='a'*64)
        validate_binding(good)
        for change in ({'recipe': 'numpy'}, {'zero_policy': None}, {'chunk': True}, {'chunk': 1},
                       {'platform': 'default'}, {'kernel_sha256': ''}, {'tail_padding': None}):
            with self.assertRaisesRegex(ValueError, 'recipe differs'):
                validate_binding(dict(good, **change))
        for value in (None, {}, []):
            with self.assertRaisesRegex(ValueError, 'recipe differs'):
                validate_binding(value)
        for chunk in (0, 1, True, 2.0):
            with self.assertRaisesRegex(ValueError, 'chunk'):
                Calculator({}, chunk=chunk)
        with self.assertRaisesRegex(ValueError, 'platform'):
            Calculator({}, platform='default')


    def test_kernel_dependencies_and_resolved_columns_bind_resume(self):
        from gpu_engine.v5_reply_calculator import kernel_identity
        from gpu_engine.v5_human_reply_data import input_identity
        from pokezero import v5_calc, v5_calc_classes
        baseline = kernel_identity()
        with tempfile.TemporaryDirectory() as tmp:
            dependency = Path(tmp) / 'classes.py'
            dependency.write_bytes(Path(v5_calc_classes.__file__).read_bytes() + b'\n# dependency fixture\n')
            with patch.object(v5_calc_classes, '__file__', str(dependency)):
                changed = kernel_identity()
            self.assertNotEqual(baseline, changed)
            with patch.object(v5_calc, 'field_columns', return_value=dict(v5_calc.field_columns(), SELF_HAZARDS=123)):
                self.assertNotEqual(baseline, kernel_identity())
            args = SimpleNamespace(shard=0, shards=1, imputations=1)
            old = dict(calculator_preparation=dict(kernel_sha256=baseline))
            new = dict(calculator_preparation=dict(kernel_sha256=changed))
            self.assertNotEqual(input_identity(args, 'a'*64, old), input_identity(args, 'a'*64, new))
            shard = Path(tmp) / 'shard.npz'; arrays = dict(label=np.array([0]))
            data.save_shard(shard, arrays, split='train', groups=['g'], binding=old)
            with self.assertRaisesRegex(ValueError, 'differs'):
                data.save_shard(shard, arrays, split='train', groups=['g'], binding=new)

    def test_qualification_requires_exact_pinned_recipe_and_checkpoint(self):
        import hashlib
        from gpu_engine.v5_reply_calculator import RECIPE, ZERO_POLICY, kernel_identity, require_qualified
        preparation = dict(recipe=RECIPE, zero_policy=ZERO_POLICY, platform='cpu', chunk=64,
            tail_padding='repeat-first-row', jax='fixture', jaxlib='fixture', kernel_sha256=kernel_identity())
        declaration = dict(version='fixture', tables='fixture')
        payload = dict(metadata=dict(v5_calc=declaration))
        binding = dict(calculator_preparation=preparation, calculator=declaration)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'qualified.json'; path.write_text(json.dumps(preparation))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            def check(actual=binding, **kw):
                return require_qualified(actual, payload, qualification=kw.get('qualification', path),
                                         expected_sha256=kw.get('expected_sha256', digest))
            # No JAX device discovery or initialization is needed to consume a pin.
            with patch('jax.devices', side_effect=AssertionError('device initialization forbidden')):
                self.assertEqual(check(), digest)
                for change in ({'kernel_sha256': 'a'*64}, {'jax': 'other'}, {'jaxlib': 'other'},
                               {'platform': 'cuda'}, {'chunk': 128}):
                    with self.assertRaisesRegex(ValueError, 'qualified contract'):
                        check(dict(binding, calculator_preparation=dict(preparation, **change)))
            for kw in ({'qualification': None}, {'expected_sha256': None}, {'expected_sha256': 'f'*64}):
                with self.assertRaises(ValueError):
                    check(**kw)
            with self.assertRaisesRegex(ValueError, 'declaration differs'):
                check(dict(binding, calculator=dict(version='different')))
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'digest differs'):
                check()

    def test_calculator_rejects_wrong_observation_contract_before_execution(self):
        import jax
        from gpu_engine.v5_reply_calculator import Calculator
        packet = dict(label=np.array([0]), categorical_ids=np.zeros((1, 29, 41), np.int32),
                      numeric_features=np.zeros((1, 29, 132), np.float32))
        with jax.default_matmul_precision('highest'), jax.enable_x64(False):
            prepare = Calculator({}, chunk=2)
            prepare.function = lambda *args: self.fail('invalid input reached execution')
            for key, bad in (('categorical_ids', np.zeros((1,29,4), np.int32)),
                             ('categorical_ids', packet['categorical_ids'].astype(np.float32)),
                             ('numeric_features', packet['numeric_features'].astype(np.float16)),
                             ('numeric_features', np.full((1,29,132), np.nan, np.float32)),
                             ('categorical_ids', np.full((1,29,41), 2**32, np.int64))):
                with self.assertRaisesRegex(ValueError, 'shape, dtype or values'):
                    prepare(dict(packet, **{key: bad}))


class DataTests(unittest.TestCase):
    def human_seat_fixture(self, unsupported=(), fail_seat=None, fail_imputation=None, fail_request=False):
        from contextlib import ExitStack
        row = dict(id='fixture', index=12, vintage=views.human.VINTAGES[0],
                   log='|start\n|turn|1\n|move|p1a: A|Tackle|p2a: B')
        calls = dict(sessions=[], requests=[], encoded=[])
        points = [(2, seat, 'move', 'move tackle', False, 'none', 1) for seat in ('p1', 'p2')]
        class Factory:
            def session(self, seat, key):
                calls['sessions'].append((seat, key))
                def encode(prefix, request):
                    calls['encoded'].append((seat, key, tuple(prefix), dict(request)))
                    if seat == fail_seat and int(key.rsplit(':', 1)[1]) == fail_imputation:
                        raise ValueError('unchanged encoding guard')
                    return dict(legal_action_mask=np.ones(9, bool), switch_targets=np.arange(1, 6),
                                observation=np.array([int(seat[1]), len(prefix)], dtype=np.int32))
                return SimpleNamespace(encode=encode)
        def request(tables, team, prefix, seat, kind, **kwargs):
            calls['requests'].append(seat)
            if fail_request and seat == fail_seat:
                raise ValueError('unchanged request guard')
            return {'seat': seat, 'private_team': team}
        stack = ExitStack()
        stack.enter_context(patch.object(views.human, 'facts', return_value=({'p1': 'p1', 'p2': 'p2'}, {})))
        stack.enter_context(patch.object(views.human, 'decisions', return_value=points))
        stack.enter_context(patch.object(views.human, 'draw_team',
            side_effect=lambda tables, facts, lead, rng: None if facts in unsupported else facts + '-private'))
        stack.enter_context(patch.object(views.human, 'seat_lines', side_effect=lambda lines, seat: lines))
        stack.enter_context(patch.object(views.human, 'request', side_effect=request))
        stack.enter_context(patch.object(views.human, 'choice', return_value='move 1'))
        return stack, row, Factory(), calls

    def test_human_unsupported_seat_matches_legacy_skip_and_kept_inputs(self):
        stack, row, factory, all_calls = self.human_seat_fixture()
        with stack:
            full = views.human_rows(None, factory, row, imputations=2)
        stack, row, factory, calls = self.human_seat_fixture(unsupported=('p2',))
        admission = {}
        with stack:
            kept = views.human_rows(None, factory, row, imputations=2, admission=admission)
        expected = [record for record in full if record['seat'] == 0]
        self.assertEqual(len(kept), 2)
        for actual, original in zip(kept, expected):
            self.assertEqual(actual.keys(), original.keys())
            for key in actual:
                if key == 'obs':
                    for column in actual[key]:
                        np.testing.assert_array_equal(actual[key][column], original[key][column])
                else:
                    self.assertEqual(actual[key], original[key])
        self.assertEqual(calls['requests'], ['p1', 'p1'])
        self.assertTrue(all(seat == 'p1' for seat, _ in calls['sessions']))
        self.assertEqual(calls['encoded'], [record for record in all_calls['encoded'] if record[0] == 'p1'])
        self.assertEqual(admission['seat_team_unmatched'], 2)
        self.assertEqual(admission['seat_team_unmatched:p2'], 2)
        self.assertEqual(admission['seat_team_supported'], 2)
        self.assertEqual(admission['seat_imputation_attempted'], 4)

    def test_human_both_unsupported_has_no_requests_or_sessions(self):
        stack, row, factory, calls = self.human_seat_fixture(unsupported=('p1', 'p2'))
        admission = {}
        with stack:
            self.assertEqual(views.human_rows(None, factory, row, imputations=3, admission=admission), [])
        self.assertEqual(calls, dict(sessions=[], requests=[], encoded=[]))
        self.assertEqual(admission['seat_team_unmatched'], 6)

    def test_other_human_failures_reject_whole_replay_even_after_good_imputation(self):
        for fail_request in (False, True):
            stack, row, factory, calls = self.human_seat_fixture(unsupported=('p2',),
                fail_seat='p1', fail_imputation=1, fail_request=fail_request)
            with stack, self.assertRaisesRegex(ValueError, 'unchanged .* guard'):
                views.human_rows(None, factory, row, imputations=2)
            if not fail_request:
                self.assertEqual(len(calls['encoded']), 2)  # first success was not returned

    def test_human_admission_policy_is_in_resume_identity_not_fp_binding(self):
        from gpu_engine.v5_human_reply_data import input_identity
        args = SimpleNamespace(shard=0, shards=2, imputations=4)
        binding = dict(schema='fixture')
        identity = input_identity(args, 'a'*64, binding)
        self.assertEqual(identity['human_admission_policy'], views.HUMAN_ADMISSION_POLICY)
        self.assertEqual(identity['binding'], binding)
        old = {key: value for key, value in identity.items() if key != 'human_admission_policy'}
        self.assertNotEqual(identity, old)

    def test_root_support_ladder(self):
        for hard, prior, expected, reason, conflict in (
                ([1, 1, 0], [1, 0, 1], [1, 0, 0], 0, False),
                ([0, 1, 0], [1, 0, 1], [0, 1, 0], 2, True),
                ([0, 0, 0], [1, 0, 1], [1, 1, 1], 2, False)):
            support, got_reason, got_conflict = views.root_support(hard, prior)
            np.testing.assert_array_equal(support, expected)
            self.assertEqual((got_reason, got_conflict), (reason, conflict))

    def test_request_positions_use_encoded_switch_targets(self):
        obs = dict(legal_action_mask=np.ones(9, bool), switch_targets=np.array([5, 1, 4, 2, 3]))
        self.assertEqual(views.decode_choice('move 4', obs), 3)
        self.assertEqual(views.decode_choice('switch 6', obs), 4)
        self.assertEqual(views.decode_choice('switch 2', obs), 5)
        obs['legal_action_mask'][5] = False
        self.assertIsNone(views.decode_choice('switch 2', obs))
        # Human synthetic requests may disagree with the observed move. Keep
        # the legacy undecodable censor; never force the action legal.
        from pokezero.teacher_capture import action_index_from_choice_string
        state = SimpleNamespace(legal_action_mask=obs['legal_action_mask'])
        obs['legal_action_mask'][3] = False
        self.assertIsNone(views.decode_choice('move 4', obs))
        self.assertIsNone(action_index_from_choice_string(state, 'move 4'))

    def test_shard_and_record_publish_together_and_recover_torn_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); arrays = {'label': np.array([1]), 'numeric_features': np.ones((1,29,132),np.float32)}
            record = data.save_shard(root/'game.npz', arrays, split='train', groups=['g'], binding={'a':1})
            # Simulate interruption before or in the progress-manifest append.
            (root/'manifest.jsonl').write_text('{"incomplete":')
            recovered = data.recover_manifest(root)
            self.assertEqual(recovered, {'game.npz':record})
            self.assertEqual(json.loads((root/'manifest.jsonl').read_text()), record)
            self.assertEqual(record, data.save_shard(root/'game.npz', arrays, split='train', groups=['g'], binding={'a':1}))
            with self.assertRaisesRegex(ValueError, 'differs'):
                data.save_shard(root/'game.npz', arrays, split='validation', groups=['g'], binding={'a':1})

    def test_zero_fitting_replay_census_survives_resume_and_split_checks(self):
        from collections import Counter
        from gpu_engine.g3rb_views import CENSORS
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            raw = dict(label=np.array([-1, -1]), censor=np.full(2, CENSORS.index('no_action')))
            census = data.replay_census(raw, 0)
            empty = data.save_shard(directory/'empty.npz', {k:v[:0] for k,v in raw.items()},
                                   split='train', groups=[], source_groups=['empty'], binding={}, census=census)
            live = data.save_shard(directory/'live.npz', dict(label=np.array([0]), censor=np.array([0])),
                                  split='train', groups=['live'], binding={},
                                  census=data.replay_census(dict(label=np.array([0]), censor=np.array([0])), 1))
            cold = Counter()
            for record in (empty, live):cold.update(record['census'])
            recovered = data.recover_manifest(directory)
            resumed = Counter()
            for record in recovered.values():resumed.update(record['census'])
            self.assertEqual(cold, resumed)
            self.assertEqual(resumed['raw_decisions'], 3)
            self.assertEqual(resumed['censor:no_action'], 2)
            self.assertEqual(resumed['no_fitting_decisions'], 1)
            loaded, _ = data.load_manifest(directory/'manifest.jsonl', splits=('train',))
            np.testing.assert_array_equal(loaded['train']['label'], [0])
            data.save_shard(directory/'overlap.npz', raw, split='holdout', groups=['empty']*2, binding={})
            data.recover_manifest(directory)
            with self.assertRaisesRegex(ValueError, 'crosses split'):
                data.load_manifest(directory/'manifest.jsonl', splits=('train',))

    def test_manifest_rejects_group_crossing_even_unrequested_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            array = dict(label=np.array([0]), numeric_features=np.zeros((1, 29, 132), np.float32))
            records = [data.save_shard(directory / (split + '.npz'), array, split=split,
                                      groups=['seed:1'], binding={'a': 1}) for split in ('train', 'holdout')]
            path = directory / 'manifest.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in records))
            with self.assertRaisesRegex(ValueError, 'crosses split'):
                data.load_manifest(path, splits=('train',))

    def test_cpu_materialized_store_is_mapped_and_manifest_bound(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            array = dict(label=np.array([2]), numeric_features=np.zeros((1, 29, 132), np.float32))
            records = [data.save_shard(directory / (split + '.npz'), array, split=split,
                       groups=[split], binding={'a': 1}) for split in ('train', 'validation')]
            manifest = directory / 'manifest'; manifest.write_text('\n'.join(json.dumps(r) for r in records))
            data.load_manifest(manifest, materialize=directory / 'store')
            sets, binding = data.load_store(directory / 'store', manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            self.assertIsInstance(sets['train']['numeric_features'], np.memmap)
            np.testing.assert_array_equal(sets['validation']['label'], array['label'])
            self.assertEqual(binding, {'a': 1})
            with self.assertRaisesRegex(ValueError, 'manifest differs'):
                data.load_store(directory / 'store', manifest_sha256='f' * 64)

    def test_calibrated_switch_frequency_fixture(self):
        # Confidence .75 and top-1 frequency .75; switch share .25 exactly.
        probabilities = np.zeros((400, 9)); probabilities[:, 0] = .75; probabilities[:, 4] = .25
        labels = np.tile([0, 0, 0, 4], 100)
        got = metrics.metrics(probabilities, labels)
        self.assertEqual(got['top1'], .75)
        self.assertEqual(got['ece'], 0)
        self.assertEqual(got['predicted_switch_share'], .25)
        self.assertEqual(got['actual_switch_share'], .25)
        self.assertEqual(got['switch_error'], 0)
        self.assertAlmostEqual(got['nll'], -.75*np.log(.75)-.25*np.log(.25))

    def test_clustered_comparison_holm_and_support_merging(self):
        labels = np.zeros(400, int)
        left = np.zeros((400, 9)); left[:, 0] = .75; left[:, 4] = .25
        right = np.zeros((400, 9)); right[:, 0] = .5; right[:, 4] = .5
        compared = metrics.paired_cluster_difference(left, right, labels, np.repeat(np.arange(40), 10), replicates=200)
        self.assertAlmostEqual(compared['mean'], np.log(2/3))
        self.assertEqual(compared['clusters'], 40)
        self.assertEqual(metrics.holm([.001, .04, .2])['rejected'], [True, True, False])
        support = metrics.supported_adjacent_cells(np.array(['early']*200 + ['middle']*100 + ['late']*100),
                    np.arange(400)//10, ['early', 'middle', 'late'])
        self.assertEqual([c['labels'] for c in support['cells']], [['early'], ['middle', 'late']])
        self.assertTrue(all(c['sufficient'] for c in support['cells']))

    def test_preparation_omits_exactly_unused_fitting_rows(self):
        from gpu_engine.v5_reply_data import fitting_masks, select_fitting_rows
        from gpu_engine.v5_reply_train import fit_mask
        from gpu_engine.g3rb_views import CENSORS
        data = dict(label=np.array([0, -1, 4, 0, -1]), forced=np.array([0, 0, 1, 0, 0], bool),
                    locked=np.array([0, 0, 0, 1, 0], bool),
                    censor=np.array([0, CENSORS.index('cant'), 0, 0, CENSORS.index('no_action')]),
                    legal_action_mask=np.ones((5, 9), bool), identity=np.arange(5))
        take, partial = fitting_masks(data)
        np.testing.assert_array_equal(take, [True, True, True, True, False])
        np.testing.assert_array_equal(fit_mask(data)[0], take)
        chosen = select_fitting_rows(data)
        np.testing.assert_array_equal(chosen['identity'], [0, 1, 2, 3])
        np.testing.assert_array_equal(fit_mask(chosen)[1], partial[take])
        self.assertTrue(fit_mask(chosen)[0].all())

    def test_fitting_population_is_all_legal_full_labels_plus_partials(self):
        from gpu_engine.g3rb_views import CENSORS
        from gpu_engine.v5_reply_train import fit_mask
        labels = np.array([0, 4, 0, -1, -1, -1, -1, 9, 2, 0])
        legal = np.ones((10, 9), bool); legal[5, :4] = False; legal[8, 2] = False
        arrays = dict(label=labels, legal_action_mask=legal,
            forced=np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0], bool),
            locked=np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], bool),
            censor=np.array([0, 0, 0, CENSORS.index('cant'), CENSORS.index('fainted_before_acting'),
                CENSORS.index('cant'), CENSORS.index('no_action'), 0, 0, CENSORS.index('recharge')]))
        # This independent expected population must not derive from the mask
        # being tested: forced and locked full labels are still supervision.
        full = np.array([True]*3 + [False]*7)
        partial = np.array([False]*3 + [True]*2 + [False]*5)
        np.testing.assert_array_equal(metrics.decision_mask(arrays), full)
        take, got_partial = data.fitting_masks(arrays)
        np.testing.assert_array_equal(take, full | partial)
        np.testing.assert_array_equal(got_partial, partial)
        np.testing.assert_array_equal(fit_mask(arrays)[0], full | partial)
        np.testing.assert_array_equal(data.select_fitting_rows(arrays)['label'], labels[:5])

    def population_fixture(self):
        from gpu_engine.g3rb_views import CENSORS
        legal = np.zeros((4, 9), bool)
        legal[0, :2] = True; legal[1, 4:6] = True; legal[2, 0] = True; legal[3, :2] = True
        arrays = dict(label=np.array([0, 4, 0, -1]), legal_action_mask=legal,
            forced=np.array([0, 1, 0, 0], bool), locked=np.array([0, 0, 1, 0], bool),
            censor=np.array([0, 0, 0, CENSORS.index('cant')]), rating=np.full(4, 1500),
            turn=np.array([1, 1, 1, 20]), opponent_type=np.ones(4, int))
        logits = np.zeros((4, 9), np.float32); logits[1, 4] = -2
        return arrays, logits

    def test_primary_and_each_group_keep_contested_metrics_beside_full_labels(self):
        arrays, logits = self.population_fixture()
        report = metrics.report(logits, arrays)
        self.assertEqual(report['primary_population'], 'all legal full-label decisions')
        self.assertEqual(report['all']['n'], 3)
        self.assertAlmostEqual(report['all']['nll'], (np.log(2) + np.log1p(np.exp(2))) / 3)
        self.assertEqual(report['ordinary_decisions']['n'], 1)
        self.assertEqual(report['forced_switch']['n'], 1)
        self.assertEqual(report['contested_decisions']['n'], 2)
        for cell in (report['all'], report['rating']['1500_plus'], report['turn']['1_3'],
                     report['rating_by_turn']['1500_plus']['1_3']):
            self.assertEqual(cell['n'], 3)
            self.assertEqual(cell['contested']['n'], 2)

    def test_checkpoint_selection_uses_forced_and_locked_full_labels(self):
        import torch
        from gpu_engine.v5_reply_train import evaluate
        arrays, logits = self.population_fixture()
        class FixedModel:
            def eval(self): return self
            def __call__(self, batch, kinds): return torch.as_tensor(logits[batch])
        with patch('gpu_engine.v5_reply_train.tensor_batch', side_effect=lambda a, ix, device: ix):
            score, _ = evaluate(FixedModel(), arrays, 'cpu', 2, domain='human')
        self.assertAlmostEqual(score, (np.log(2) + np.log1p(np.exp(2))) / 3)

    def test_old_filtered_store_cannot_silently_enter_changed_fitting_population(self):
        from gpu_engine.v5_reply_train import train
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binding = dict(fit_only=True, checkpoint_sha256='c'*64)
            records = [data.save_shard(root/(split+'.npz'), dict(label=np.array([0])),
                split=split, groups=[split], binding=binding) for split in ('train', 'validation')]
            manifest = root/'manifest.jsonl'; manifest.write_text('\n'.join(json.dumps(r) for r in records))
            args = SimpleNamespace(cpu_threads=1, seed=0, manifest=str(manifest), checkpoint_sha256='c'*64)
            with self.assertRaisesRegex(ValueError, 'fitting population differs'):
                train(args)

    def test_registered_schedule_and_domain_membership(self):
        from gpu_engine.v5_reply_train import learning_rate_scale, domain_mask
        self.assertAlmostEqual(learning_rate_scale(0, 2000), .01)
        self.assertAlmostEqual(learning_rate_scale(99, 2000), 1.)
        self.assertAlmostEqual(learning_rate_scale(100, 2000), 1.)
        self.assertAlmostEqual(learning_rate_scale(1050, 2000), .55)
        self.assertAlmostEqual(learning_rate_scale(2000, 2000), .1)
        arrays = {'opponent_type': np.arange(6)}
        np.testing.assert_array_equal(domain_mask(arrays, 'human'), [True]*5 + [False])
        np.testing.assert_array_equal(domain_mask(arrays, 'foulplay'), [False]*5 + [True])
        self.assertTrue(domain_mask(arrays, 'unified').all())
        with self.assertRaises(ValueError): domain_mask(arrays, 'unknown')

    def test_epochs_type_dropout_and_checkpoint_ties_are_explicit(self):
        import torch
        from gpu_engine.v5_reply_train import epoch_order, apply_type_dropout, is_better
        eligible = np.array([0, 4, 7, 20, 23, 31, 41, 52])
        for epoch in range(8):
            order = epoch_order(eligible, 0, epoch)
            np.testing.assert_array_equal(np.sort(order), eligible)
            np.testing.assert_array_equal(order, epoch_order(eligible, 0, epoch))
        kinds = torch.arange(6).repeat(8)
        torch.manual_seed(29); expected_drop = torch.rand(len(kinds)) < .15
        torch.manual_seed(29); actual, dropped = apply_type_dropout(kinds, .15)
        self.assertTrue(torch.equal(dropped, expected_drop))
        self.assertTrue(torch.equal(actual, torch.where(expected_drop, 0, kinds)))
        self.assertFalse(apply_type_dropout(kinds, 0)[1].any())
        self.assertTrue(apply_type_dropout(kinds, 1)[1].all())
        with self.assertRaises(ValueError): apply_type_dropout(kinds, 1.01)
        self.assertTrue(is_better(1., float('inf')))
        self.assertFalse(is_better(1., 1.))
        self.assertFalse(is_better(float('nan'), 1.))
        self.assertTrue(is_better(.9, 1.))

    def test_unified_recipe_refuses_missing_domains(self):
        from gpu_engine.v5_reply_train import validate_domains
        arrays = dict(label=np.zeros(4, int), legal_action_mask=np.ones((4, 9), bool),
            censor=np.zeros(4, int), forced=np.zeros(4, bool), locked=np.zeros(4, bool),
            opponent_type=np.array([1, 5, 5, 5]))
        validate_domains(arrays, arrays, np.arange(4), 'unified')
        with self.assertRaisesRegex(ValueError, 'training requires both'):
            validate_domains(arrays, arrays, np.array([0]), 'unified')
        one = dict(arrays, opponent_type=np.ones(4, int))
        with self.assertRaisesRegex(ValueError, 'validation requires both'):
            validate_domains(arrays, one, np.arange(4), 'unified')
        bad = dict(arrays, opponent_type=np.full(4, 6))
        with self.assertRaisesRegex(ValueError, 'unknown row'):
            validate_domains(bad, arrays, np.arange(4), 'unified')

    def test_unified_selection_weights_domains_not_row_counts(self):
        import torch
        from gpu_engine.v5_reply_train import evaluate
        arrays = dict(label=np.zeros(4, int), legal_action_mask=np.ones((4, 9), bool),
            censor=np.zeros(4, int), forced=np.zeros(4, bool), locked=np.zeros(4, bool),
            opponent_type=np.array([1, 5, 5, 5]))
        logits = np.zeros((4, 9), np.float32); logits[0, 0] = 2
        class FixedModel:
            def eval(self): return self
            def __call__(self, indices, kinds): return torch.tensor(logits[indices])
        with patch('gpu_engine.v5_reply_train.tensor_batch', side_effect=lambda a, ix, device: ix):
            score, _ = evaluate(FixedModel(), arrays, 'cpu', 2)
        expected = (np.log1p(8*np.exp(-2)) + np.log(9)) / 2
        self.assertAlmostEqual(score, expected)

    def test_illegal_logits_never_change_predictions(self):
        legal = np.zeros((2, 9), bool); legal[:, [0, 4]] = True
        logits = np.zeros((2, 9)); logits[:, 1] = 1e6
        got = metrics.probabilities(logits, legal)
        self.assertTrue((got[:, 1] == 0).all())
        np.testing.assert_array_equal(got[:, [0, 4]], np.full((2, 2), .5))

    def test_partial_loss_has_no_nan_for_switch_only_full_label(self):
        import torch
        from gpu_engine.v5_reply_train import loss
        logits = torch.zeros((2, 9), requires_grad=True)
        legal = torch.zeros((2, 9), dtype=torch.bool)
        legal[0, 4] = True; legal[1, :2] = True
        objective = loss(logits, legal, torch.tensor([4, -1]), torch.tensor([False, True]))
        objective.backward()
        self.assertEqual(float(objective), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())


class StoreVerificationTests(unittest.TestCase):
    def fixture(self, root):
        root = Path(root).resolve(); store = root / 'store'; manifest = root / 'manifest'
        array = dict(label=np.array([1]), numeric_features=np.zeros((1, 29, 132), np.float32))
        records = [data.save_shard(root / (split + '.npz'), array, split=split,
            groups=[split], binding={}) for split in ('train', 'validation')]
        manifest.write_text('\n'.join(json.dumps(record) for record in records))
        data.load_manifest(manifest, materialize=store)
        # A small authored calculator blob exercises the second inventory too.
        blob = store / 'train/blobs/v5_calc.fixture.npy'
        np.save(blob, np.arange(4, dtype=np.float32))
        declaration = json.loads((store / 'store.json').read_text())
        declaration['blobs']['train']['v5_calc.fixture'] = dict(shape=[4], dtype='float32',
            bytes=blob.stat().st_size, mtime_ns=blob.stat().st_mtime_ns, sha256=data.file_digest(blob))
        (store / 'store.json').write_text(json.dumps(declaration, sort_keys=True))
        return store, data.file_digest(manifest), blob

    def test_cpu_verification_covers_all_files_and_fast_handoff_never_rehashes_arrays(self):
        from gpu_engine import v5_reply_store_verify as proof
        with tempfile.TemporaryDirectory() as tmp:
            store, manifest_sha, blob = self.fixture(tmp)
            receipt = Path(tmp) / 'verified.json'
            result = proof.verify(store, manifest_sha256=manifest_sha, output=receipt)
            self.assertIn('train/blobs/v5_calc.fixture.npy', result['files'])
            self.assertTrue(result['full_byte_verification'])
            self.assertGreater(result['seal_clock_ns'], max(
                result['declaration']['ctime_ns'], *(x['ctime_ns'] for x in result['files'].values())))
            self.assertNotIn('device', result['declaration'])
            self.assertFalse(list(store.glob('.verification-clock-*')))
            for path in store.rglob('*.npy'):
                self.assertFalse(path.stat().st_mode & 0o222)
            kwargs = dict(manifest_sha256=manifest_sha, verification=receipt, expected_sha256=data.file_digest(receipt))
            with patch.object(proof, 'file_digest', side_effect=AssertionError('bulk read on consumer')):
                self.assertEqual(proof.check(store, **kwargs), data.file_digest(store / 'store.json'))
            with self.assertRaisesRegex(ValueError, 'digest differs'):
                proof.check(store, **dict(kwargs, expected_sha256='0'*64))
            with self.assertRaisesRegex(ValueError, 'already exists'):
                proof.verify(store, manifest_sha256=manifest_sha, output=receipt)
            second = Path(tmp) / 'verified2.json'
            other = proof.verify(store, manifest_sha256=manifest_sha, output=second)
            self.assertEqual(other['store_sha256'], result['store_sha256'])
            proof.check(store, **kwargs)  # a recheck did not mutate file identities

    def test_clock_barrier_precedes_the_first_bulk_hash(self):
        from gpu_engine import v5_reply_store_verify as proof
        with tempfile.TemporaryDirectory() as tmp:
            store, manifest_sha, _ = self.fixture(tmp); events = []
            advance, digest = proof._advance_stat_clock, proof.file_digest
            def barrier(*args, **kwargs):
                events.append('barrier')
                return advance(*args, **kwargs)
            def hashed(path):
                self.assertTrue(events)
                self.assertEqual(events[0], 'barrier')
                events.append('hash')
                return digest(path)
            with patch.object(proof, '_advance_stat_clock', side_effect=barrier), \
                    patch.object(proof, 'file_digest', side_effect=hashed):
                proof.verify(store, manifest_sha256=manifest_sha, output=Path(tmp) / 'verified.json')
            self.assertGreater(len(events), 1)

    def test_filesystem_clock_must_advance_before_receipt_release(self):
        from gpu_engine import v5_reply_store_verify as proof
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'clock did not advance'):
                proof._advance_stat_clock(Path(tmp), 2**63 - 1, timeout=0.)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_changed_blob_with_restored_size_mtime_and_permissions_is_refused(self):
        import os
        from gpu_engine import v5_reply_store_verify as proof
        with tempfile.TemporaryDirectory() as tmp:
            store, manifest_sha, blob = self.fixture(tmp); receipt = Path(tmp) / 'verified.json'
            proof.verify(store, manifest_sha256=manifest_sha, output=receipt)
            before = blob.stat(); blob.chmod(0o644)
            with blob.open('r+b') as stream:
                stream.seek(-1, 2); last = stream.read(1); stream.seek(-1, 2); stream.write(bytes([last[0] ^ 1]))
            os.utime(blob, ns=(before.st_atime_ns, before.st_mtime_ns)); blob.chmod(0o444)
            with self.assertRaisesRegex(ValueError, 'file changed'):
                proof.check(store, manifest_sha256=manifest_sha, verification=receipt, expected_sha256=data.file_digest(receipt))
            with self.assertRaisesRegex(ValueError, 'bytes changed'):
                proof.verify(store, manifest_sha256=manifest_sha, output=Path(tmp) / 'refused.json')
            self.assertFalse((Path(tmp) / 'refused.json').exists())

    def test_changed_declaration_symlink_and_manifest_refuse(self):
        from gpu_engine import v5_reply_store_verify as proof
        with tempfile.TemporaryDirectory() as tmp:
            store, manifest_sha, blob = self.fixture(tmp); receipt = Path(tmp) / 'verified.json'
            with self.assertRaisesRegex(ValueError, 'manifest differs'):
                proof.verify(store, manifest_sha256='0'*64, output=receipt)
            proof.verify(store, manifest_sha256=manifest_sha, output=receipt)
            kwargs = dict(manifest_sha256=manifest_sha, verification=receipt, expected_sha256=data.file_digest(receipt))
            original = blob.with_suffix('.original'); blob.rename(original); blob.symlink_to(original)
            with self.assertRaisesRegex(ValueError, 'regular and not symlinked'):
                proof.check(store, **kwargs)
            blob.unlink(); original.rename(blob)
            declaration = store / 'store.json'; declaration.chmod(0o644)
            declaration.write_text(declaration.read_text() + ' ')
            with self.assertRaisesRegex(ValueError, 'declaration changed'):
                proof.check(store, **kwargs)

    def test_change_to_already_hashed_column_is_caught_at_end(self):
        from gpu_engine import v5_reply_store_verify as proof
        with tempfile.TemporaryDirectory() as tmp:
            store, manifest_sha, blob = self.fixture(tmp); receipt = Path(tmp) / 'verified.json'
            first = store / 'train/label.npy'; original = proof.file_digest
            def tampering_digest(path):
                result = original(path)
                if Path(path).parent.name == 'validation':
                    first.chmod(0o644)  # after its own byte hash, before the final inventory check
                return result
            with patch.object(proof, 'file_digest', side_effect=tampering_digest), self.assertRaisesRegex(ValueError, 'inventory changed'):
                proof.verify(store, manifest_sha256=manifest_sha, output=receipt)
            self.assertFalse(receipt.exists())


class PackedStoreTests(unittest.TestCase):
    def test_sparse_calculator_store_reconstructs_exact_inputs(self):
        from gpu_engine import v5_reply_store as store
        from gpu_engine.v5_reply_data import save_shard
        from gpu_engine.v5_reply_train import tensor_batch
        from pokezero import v5_calc_model as calc
        import torch
        data = dict(label=np.array([0, 1]), categorical_ids=np.zeros((2,29,41),np.int64),
                    numeric_features=np.zeros((2,29,132),np.float32),
                    token_type_ids=np.zeros((2,29),np.int64), attention_mask=np.ones((2,29),bool))
        for key, shape in {'mine':(2,6,4,6,44), 'theirs':(2,6,10,6,48),
                           'move_desc':(2,12,10,7)}.items():
            data[calc.STORE_PREFIX+key] = np.zeros(shape,np.float32)
        data[calc.STORE_PREFIX+'mine'][0,0,0,3,0] = .5
        data[calc.STORE_PREFIX+'theirs'][1,2,1,0,0] = -.25
        data[calc.STORE_PREFIX+'move_desc'][1,8,1,0] = .75
        data[calc.STORE_PREFIX+'cell_mine'] = np.zeros((2,6,4,6),bool)
        data[calc.STORE_PREFIX+'cell_theirs'] = np.zeros((2,6,10,6),bool)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); records=[]
            for i in range(2):
                records.append(save_shard(root/f'{i}.npz',{k:v[i:i+1] for k,v in data.items()},
                    split='train',groups=[f'g{i}'],binding={'same':True}))
            packed=store.materialize_split(records,root/'store')
            self.assertTrue(packed.blobs)
            selected=np.array([1,0,1])
            actual=store.batch(packed,selected)
            for key,value in data.items():
                if key.startswith(calc.STORE_PREFIX):
                    np.testing.assert_array_equal(actual[key].astype(value.dtype),value[selected])
            dense_tensor=tensor_batch(data,selected,'cpu'); packed_tensor=tensor_batch(packed,selected,'cpu')
            self.assertEqual(set(dense_tensor),set(packed_tensor))
            for key in dense_tensor:
                self.assertTrue(torch.equal(dense_tensor[key],packed_tensor[key]),key)
        with self.assertRaisesRegex(ValueError,'exactly representable'):
            store.narrow('v5_calc.mine',np.array([.12345678],np.float32))


class HumanMetadataTests(unittest.TestCase):
    def test_archive_metadata_projection_preserves_battle_evidence(self):
        kept = ['|player|p1|Alice||1200', '|player|p2|Bob||', '|start',
                '|switch|p1a: Lead|Pikachu|100/100', '|turn|1',
                '|player|p1|Alice||', '|-item|p1a: Lead|Leftovers',
                '|move|p1a: Lead|Thunderbolt|p2a: Lead']
        raw = ['|rated', '|rated|', '|rated|Smogon University',
               '|seed|12345,23456,34567,45678'] + kept[:6] + ['|player|p1|'] + kept[6:]
        self.assertEqual(views.human_encoding_lines(raw), kept)
        # Projection must not rewrite or mutate the replay supplied by callers.
        self.assertIn('|player|p1|', raw)
        self.assertIn('|seed|12345,23456,34567,45678', raw)
        for n in range(len(raw) + 1):
            prefix = views.human_encoding_lines(raw[:n])
            self.assertEqual(prefix, views.human_encoding_lines(raw)[:len(prefix)])

    def test_unknown_metadata_shapes_remain_fail_closed(self):
        raw = ['|rated|label|extra', '|rated|[from] ability: Pressure',
               '|seed|1,2,3', '|seed|1,2,3,-4', '|seed|1,2,3,４',
               '|seed|1,2,3,4|extra', '|player|p3|', '|player|p1||',
               '|player|p1|[of] p2a: Lead', '|start', '|rated|late label',
               '|seed|1,2,3,4', '|-damage|p1a: Lead|90/100']
        self.assertEqual(views.human_encoding_lines(raw), raw)

    def test_human_reconstruction_keeps_raw_metadata_until_encoding(self):
        raw = ['|player|p1|Alice||', '|rated|Smogon University',
               '|seed|1,2,3,4', '|start', '|turn|1', '|player|p2|']
        row = dict(log='\n'.join(raw), id='fixture', index=0, vintage='strict')
        observation = dict(legal_action_mask=np.ones(9, bool))
        from unittest.mock import Mock
        session = Mock(); session.encode.return_value = observation
        factory = Mock(); factory.session.return_value = session
        facts = {'p1': [], 'p2': []}
        request = {'side': {'id': 'p1'}}
        point = (len(raw), 'p1', 'move', 'move thunderbolt', False, 'none', 1)
        with patch.object(views.human, 'facts', return_value=(facts, {})) as get_facts, \
                patch.object(views.human, 'decisions', return_value=[point]) as decisions, \
                patch.object(views.human, 'draw_team', return_value=[]), \
                patch.object(views.human, 'seat_lines', side_effect=lambda lines, seat: lines), \
                patch.object(views.human, 'request', return_value=request) as get_request, \
                patch.object(views.human, 'choice', return_value='move 1'):
            rows = views.human_rows(None, factory, row)
        get_facts.assert_called_once_with(raw)
        decisions.assert_called_once_with(raw)
        self.assertEqual(get_request.call_args.args[2], raw)
        session.encode.assert_called_once_with(views.human_encoding_lines(raw), request)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['label'], 0)
        self.assertEqual(rows[0]['censor'], 0)


class LawViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_set_posterior_law_b2 import LawB2
        LawB2.setUpClass()
        cls.fixture = LawB2

    def test_public_root_support_ignores_private_host_likelihood(self):
        fixture = self.fixture
        tail, _ = fixture().adapter()
        fake = SimpleNamespace(catalog=fixture.on.catalog, state=fixture.on_state)
        from gpu_engine import set_posterior_features
        compile_real = set_posterior_features.compile_law_inputs
        def compile_fixture(*args, **kwargs):
            return compile_real(*args, **kwargs, prior=fixture.prior)
        with patch.object(set_posterior_features, 'compile_law_inputs', side_effect=compile_fixture) as compile_inputs:
            post = views.peer_law_inputs(fake, tail, 0)
            payload = compile_inputs.call_args.args[0]
        self.assertTrue(all(not any(row['loglik']) for row in payload['rows'].values()))
        # Every represented posterior is a genuine normalized support row.
        weights = np.asarray(post.weights)[0]
        for row in weights:
            if row.sum():
                self.assertAlmostEqual(float(row.sum()), 1., places=6)
        encoded = fixture().encode(fixture.on, fixture.on_state, post)
        from gpu_engine import v5_observation
        observation = v5_observation.append_law_device(encoded, fixture.on_state, tail,
            observer_sides=fixture.on.j.array([0], fixture.on.j.int32), law_inputs=post)
        self.assertTrue(np.asarray(observation.admitted).all())
        self.assertEqual(observation.numeric_features.shape, (1, 29, 132))
        np.testing.assert_array_equal(observation.numeric_features[:, 23:, :64], observation.posterior_weights)


if __name__ == '__main__':
    unittest.main()
