"""Numerical guards for the offline reply-distribution probe."""
import unittest
from unittest import mock
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from gpu_engine import reply_history_probe as probe


class ProbeTests(unittest.TestCase):
    def data(self, n=40):
        rng = np.random.default_rng(42)
        logits = rng.normal(size=(n, 4))
        legal = np.ones((n, 4), bool)
        legal[:, 3] = False
        classes = np.tile([0, 1, 2, -1], (n, 1))
        labels = rng.integers(3, size=n)
        return logits, legal, classes, labels

    def test_identity_and_illegal_mask(self):
        logits, legal, classes, labels = self.data()
        x = probe.features(logits, legal, classes)
        lp, p = probe.distribution(x, legal, probe.IDENTITY)
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        self.assertTrue((p[:, 3] == 0).all())
        np.testing.assert_allclose(lp[:, 0] - lp[:, 1], logits[:, 0] - logits[:, 1])

    def test_gradient_and_fit(self):
        logits, legal, classes, labels = self.data()
        x = probe.features(logits, legal, classes)
        theta = np.array([0.7, 0.2, -0.3])
        numeric = approx_derivative(lambda t: probe.objective(t, x, legal, labels)[0], theta).ravel()
        np.testing.assert_allclose(probe.objective(theta, x, legal, labels)[1], numeric, atol=1e-7)
        fitted, status = probe.fit(x, legal, labels)
        self.assertFalse(status['fallback'])
        self.assertLessEqual(probe.objective(fitted, x, legal, labels)[0],
                             probe.objective(probe.IDENTITY, x, legal, labels)[0])

    def test_invalid_labels_and_classes(self):
        logits, legal, classes, labels = self.data()
        labels[0] = 3
        with self.assertRaises(ValueError):
            probe.validate(logits, legal, classes, labels)
        labels[0] = 0
        classes[0, 0] = 9
        with self.assertRaises(ValueError):
            probe.validate(logits, legal, classes, labels)

    def test_folds_keep_turns_together(self):
        turns = np.repeat(np.arange(13), 2)
        a = probe.folds(turns, 1101)
        np.testing.assert_array_equal(a[::2], a[1::2])
        self.assertLessEqual(abs(int(a[::2].sum()) * 2 - 13), 1)
        np.testing.assert_array_equal(a, probe.folds(turns, 1101))

    def test_single_turn_crossfit_uses_identity(self):
        logits, legal, classes, labels = self.data(1)
        rows, report = probe.probe_group(logits, legal, classes, labels, [1])
        np.testing.assert_allclose(rows['base_nll'], rows['cross_nll'])
        self.assertEqual(report['empty_fits'], 5)

    def test_single_legal_choice_has_no_gain(self):
        logits, legal, classes, labels = self.data(4)
        legal[:] = False
        legal[np.arange(4), labels] = True
        rows, _ = probe.probe_group(logits, legal, classes, labels, np.arange(4))
        for key in ('base_nll', 'hindsight_nll', 'cross_nll', 'null_gain'):
            np.testing.assert_allclose(rows[key], 0., atol=1e-12)

    def test_class_switch_share(self):
        logits, legal, classes, labels = self.data(10)
        rows, _ = probe.probe_group(logits, legal, classes, labels, np.arange(10))
        np.testing.assert_array_equal(rows['actual_switch'], labels == 2)
        self.assertTrue(((rows['cross_switch'] >= 0) & (rows['cross_switch'] <= 1)).all())

    def test_bootstrap_is_row_weighted_and_paired(self):
        values = np.array([1., 1., 4.])
        point, samples = probe.bootstrap_means(values, [1, 1, 2], draws=100)
        self.assertEqual(point[0], 2.)
        self.assertEqual(set(samples[:, 0]), {1., 2., 4.})
        _, shifted = probe.bootstrap_means(values + 10, [1, 1, 2], draws=100)
        np.testing.assert_allclose(shifted - samples, 10.)

    def test_unequal_turn_balance_and_actual_fit_membership(self):
        turns = np.repeat(np.arange(5), [8, 3, 3, 1, 1])
        logits, legal, classes, labels = self.data(len(turns))
        x = probe.features(logits, legal, classes)
        original = probe.fit
        with mock.patch.object(probe, 'fit', wraps=original) as wrapped:
            lp, records = probe.crossfit_once(x, legal, labels, turns, 1101)
        np.testing.assert_array_equal(np.sort(np.concatenate([r['test'] for r in records])), np.arange(len(turns)))
        self.assertEqual(len(records[0]['test']), 8)
        for record, call in zip(records, wrapped.call_args_list):
            train, test = record['train'], record['test']
            self.assertFalse(set(turns[train]) & set(turns[test]))
            np.testing.assert_array_equal(call.args[0], x[train])
            np.testing.assert_array_equal(call.args[2], labels[train])
            changed = labels.copy()
            changed[test] = (changed[test] + 1) % 3
            other, _ = probe.crossfit_once(x, legal, changed, turns, 1101)
            np.testing.assert_array_equal(lp[test], other[test])

    def test_player_game_isolation(self):
        replay = np.array([2, 1, 2, 1, 2, 1])
        seat = np.array([0, 0, 1, 1, 0, 0])
        groups = probe.group_rows(replay, seat)
        self.assertEqual(len(groups), 4)
        coverage = np.zeros(6, int)
        for key, ix in groups:
            self.assertTrue((replay[ix] == key[0]).all())
            self.assertTrue((seat[ix] == key[1]).all())
            coverage[ix] += 1
        np.testing.assert_array_equal(coverage, 1)

    def test_candidate_classes_and_bench_remapping(self):
        cat = np.array([[10, 11, 12, 0]])
        legal = np.array([[1, 1, 1, 0, 1, 0, 1, 0, 0]], bool)
        classes, _ = probe.candidate_classes(cat, legal, 12, [10, 11])
        np.testing.assert_array_equal(classes, [[0, 0, 1, -1, 2, -1, 2, -1, -1]])
        order = [0, 1, 2, 3, 6, 8, 4, 5, 7]
        remapped, _ = probe.candidate_classes(cat, legal[:, order], 12, [10, 11])
        np.testing.assert_array_equal(remapped, classes[:, order])
        with self.assertRaises(ValueError):
            probe.candidate_classes(np.zeros_like(cat), legal, 12, [10, 11], singleton_unknown=True)
        legal[:] = False
        legal[0, 0] = True
        classes, unknown = probe.candidate_classes(np.zeros_like(cat), legal, 12, [10, 11], singleton_unknown=True)
        self.assertEqual(int(unknown.sum()), 1)
        logits = np.zeros(legal.shape)
        a, _ = probe.distribution(probe.features(logits, legal, classes), legal, [3., 8., -9.])
        self.assertEqual(a[0, 0], 0.)

    def test_null_boundaries_and_extreme_logits(self):
        p = np.array([[0., .3, 0., .7, 0.]] * 3)
        mask = p > 0
        got = probe.sample_labels(p, mask, [0., .3, np.nextafter(1., 0.)])
        np.testing.assert_array_equal(got, [1, 3, 3])
        logits = np.array([[10000., -10000., 3.]])
        legal = np.array([[1, 1, 0]], bool)
        lp, _ = probe.distribution(probe.features(logits, legal, [[0, 1, -1]]), legal, probe.IDENTITY)
        self.assertEqual(lp[0, 1], -20000.)

    def test_optimizer_retries_and_worse_objective_fallback(self):
        logits, legal, classes, labels = self.data()
        x = probe.features(logits, legal, classes)
        fail = SimpleNamespace(x=probe.IDENTITY.copy(), success=False, status=2, message='injected', nit=1)
        success = SimpleNamespace(x=probe.IDENTITY.copy(), success=True, status=0, message='ok', nit=1)
        with mock.patch.object(probe, 'minimize', side_effect=[fail, success]):
            _, status = probe.fit(x, legal, labels)
        self.assertFalse(status['fallback'])
        self.assertEqual(len(status['attempts']), 2)
        self.assertFalse(status['attempts'][0]['accepted'])
        worse = SimpleNamespace(x=np.array([20., 12., -12.]), success=True, status=0, message='worse', nit=1)
        with mock.patch.object(probe, 'minimize', return_value=worse):
            theta, status = probe.fit(x, legal, labels)
        self.assertTrue(status['fallback'])
        np.testing.assert_array_equal(theta, probe.IDENTITY)
        self.assertTrue(all(not a['accepted'] for a in status['attempts']))

    def test_sparse_cells_and_empty_cells(self):
        clusters = np.arange(6)
        cells = [(['a'], clusters < 1), (['b'], (clusters >= 1) & (clusters < 5)), (['c'], clusters >= 5), (['empty'], clusters < 0)]
        merged = probe.merge_cells(cells, clusters, min_rows=2, min_clusters=2)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0][0], ['a', 'b', 'c', 'empty'])
        self.assertTrue(merged[0][2])

    def test_receipts_refuse_failed_counts_stale_outputs_and_changed_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data, receipt = root/'data', root/'receipt.json'
            data.write_bytes(b'prepared')
            with self.assertRaises(ValueError):
                probe.publish_receipt(receipt, [data], {'version': 1}, {'rows': 2}, {'rows': 3})
            self.assertFalse(receipt.exists())
            probe.publish_receipt(receipt, [data], {'version': 1}, {'rows': 3}, {'rows': 3})
            probe.verify_receipt(receipt, {'version': 1})
            with self.assertRaises(ValueError):
                probe.verify_receipt(receipt, {'version': 2})
            data.write_bytes(b'changed preparation')
            with self.assertRaises(ValueError):
                probe.verify_receipt(receipt, {'version': 1})
            with self.assertRaises(FileNotFoundError):
                probe.verify_receipt(root/'missing.json', {})


if __name__ == '__main__':
    unittest.main()
