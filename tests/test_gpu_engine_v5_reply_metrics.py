"""Metrics: calibrated fixture, registered strata, support merging and paired-row identity."""
import hashlib
import unittest

import numpy as np

from gpu_engine import v5_reply_metrics as metrics
from gpu_engine.v5_reply_contract import CENSORS, PARTIAL_CENSORS


def row_ids(n, salt=b''):
    return np.stack([np.frombuffer(hashlib.sha256(salt + bytes([i % 256, i // 256])).digest(), np.uint8)
                     for i in range(n)])


class MetricTests(unittest.TestCase):
    def test_calibrated_switch_frequency_fixture(self):
        probabilities = np.zeros((400, 9)); probabilities[:, 0] = .75; probabilities[:, 4] = .25
        labels = np.tile([0, 0, 0, 4], 100)
        got = metrics.metrics(probabilities, labels)
        self.assertEqual(got['top1'], .75)
        self.assertEqual(got['ece'], 0)
        self.assertEqual(got['predicted_switch_share'], .25)
        self.assertEqual(got['actual_switch_share'], .25)
        self.assertEqual(got['switch_error_pp'], 0)
        self.assertAlmostEqual(got['nll'], -.75*np.log(.75)-.25*np.log(.25))

    def test_illegal_logits_never_change_predictions(self):
        legal = np.zeros((2, 9), bool); legal[:, [0, 4]] = True
        logits = np.zeros((2, 9)); logits[:, 1] = 1e6
        got = metrics.probabilities(logits, legal)
        self.assertTrue((got[:, 1] == 0).all())
        np.testing.assert_array_equal(got[:, [0, 4]], np.full((2, 2), .5))
        for bad in (np.full((2, 9), np.nan), np.zeros((2, 8))):
            with self.assertRaises(ValueError):
                metrics.probabilities(bad, legal if bad.shape[1] == 9 else legal[:, :8])

    def test_support_merging_keeps_original_counts(self):
        support = metrics.supported_adjacent_cells(np.array(['early']*200 + ['middle']*100 + ['late']*100),
                                                   np.arange(400)//10, ['early', 'middle', 'late'])
        self.assertEqual([c['labels'] for c in support['cells']], [['early'], ['middle', 'late']])
        self.assertTrue(all(c['sufficient'] for c in support['cells']))
        self.assertEqual(support['original']['late'], dict(rows=100, clusters=10))
        thin = metrics.supported_adjacent_cells(np.array(['a']*10), np.arange(10), ['a', 'b'])
        self.assertFalse(thin['cells'][0]['sufficient'])

    def fixture(self):
        n = 8
        legal = np.zeros((n, 9), bool)
        legal[0, :2] = True; legal[1, 4:6] = True; legal[2, 0] = True; legal[3:, :3] = True; legal[3:, 4] = True
        data = dict(label=np.array([0, 4, 0, -1, -1, -1, 1, 4]), legal_action_mask=legal,
                    forced=np.array([0, 1, 0, 0, 0, 0, 0, 0], bool), locked=np.array([0, 0, 1, 0, 0, 0, 0, 0], bool),
                    censor=np.array([0, 0, 0] + [CENSORS.index(k) for k in PARTIAL_CENSORS] + [0, 0]),
                    rating=np.array([1500, 1500, 1500, 1500, 0, 0, 0, 0], np.float32),
                    turn=np.array([1, 1, 1, 20, 20, 4, 12, 30]), opponent_type=np.array([4, 4, 4, 4, 1, 1, 5, 5]),
                    row_id=row_ids(n))
        logits = np.zeros((n, 9), np.float32); logits[1, 4] = -2
        clusters = np.array(['g0', 'g0', 'g1', 'g1', 'g2', 'g2', 's0', 's1'])
        return data, logits, clusters

    def test_primary_strata_keep_contested_beside_full_labels_and_partials_separate(self):
        data, logits, clusters = self.fixture()
        report = metrics.report(logits, data, clusters)
        self.assertEqual(report['primary_population'], 'all legal full-label decisions')
        self.assertEqual(report['rows'], dict(total=8, full_label=5, partial=3))
        self.assertEqual(report['all']['n'], 5)
        self.assertEqual(report['forced_switch']['n'], 1)
        self.assertEqual(report['ordinary']['n'], 3)
        self.assertEqual(report['contested_only']['n'], 4)
        self.assertEqual(report['domain']['human']['n'], 3)
        self.assertEqual(report['domain']['foulplay']['n'], 2)
        self.assertEqual(report['rating']['1500_plus']['n'], 3)
        self.assertEqual(report['rating']['unrated']['n'], 0)          # foulplay rows are not a rating band
        for cell in (report['all'], report['rating']['1500_plus'], report['turn']['1_3'],
                     report['rating_by_turn']['1500_plus']['1_3'], report['domain']['human']):
            self.assertIn('contested', cell)
            self.assertIn('clusters', cell)
        self.assertEqual(set(report['partial_descriptive']), set(PARTIAL_CENSORS))
        for name in PARTIAL_CENSORS:
            self.assertEqual(report['partial_descriptive'][name]['n'], 1)
            self.assertAlmostEqual(report['partial_descriptive'][name]['nll_any_legal_move'], -np.log(3/4), places=6)
        self.assertEqual(report['all']['clusters'], 4)
        self.assertIn('turn', report['support']); self.assertIn('rated', report['support'])

    def test_report_refuses_misaligned_or_duplicate_rows(self):
        data, logits, clusters = self.fixture()
        dup = dict(data, row_id=np.concatenate([data['row_id'][:1], data['row_id'][:-1]]))
        for args in ((logits, dup, clusters), (logits[:-1], data, clusters), (logits, data, clusters[:-1]),
                     (np.where(logits == 0, np.nan, logits), data, clusters)):
            with self.assertRaises(ValueError):
                metrics.report(*args)

    def test_paired_difference_requires_identical_row_identity_and_order(self):
        labels = np.zeros(400, int)
        left = np.zeros((400, 9)); left[:, 0] = .75; left[:, 4] = .25
        right = np.zeros((400, 9)); right[:, 0] = .5; right[:, 4] = .5
        ids = row_ids(400); groups = np.repeat(np.arange(40), 10)
        with np.errstate(divide='ignore'):
            left, right = np.log(left), np.log(right)
        compared = metrics.paired_cluster_difference(left, right, labels, left_rows=ids, right_rows=ids,
                                                     clusters=groups, replicates=200)
        self.assertAlmostEqual(compared['mean'], np.log(2/3))
        self.assertEqual(compared['clusters'], 40)
        swapped = ids.copy(); swapped[[0, 1]] = swapped[[1, 0]]
        duplicate = ids.copy(); duplicate[1] = duplicate[0]
        bad_right = right.copy(); bad_right[0, 0] = np.nan
        cases = (dict(right_rows=swapped), dict(left_rows=duplicate, right_rows=duplicate), dict(replicates=0),
                 dict(replicates=10**6), dict(replicates=2.0), dict(right=bad_right), dict(labels=np.full(400, -1)),
                 dict(clusters=np.zeros(400)))
        for change in cases:
            kw = dict(left=left, right=right, labels=labels, left_rows=ids, right_rows=ids, clusters=groups, replicates=50)
            kw.update(change)
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                metrics.paired_cluster_difference(kw.pop('left'), kw.pop('right'), kw.pop('labels'), **kw)
        self.assertEqual(metrics.holm([.001, .04, .2])['rejected'], [True, True, False])

    def test_nll_is_exact_for_extreme_finite_logits(self):
        # A legal target 800 logits below another legal action: about 800 nats, never the former 690.78 clip.
        logits = np.zeros((1, 9)); logits[0, 1] = 800.
        legal = np.zeros((1, 9), bool); legal[0, :2] = True
        logp = metrics.log_probabilities(logits, legal)
        self.assertAlmostEqual(-logp[0, 0], 800., places=9)
        probs = metrics.probabilities(logits, legal)
        got = metrics.metrics(probs, np.array([0]), log_probs=logp)
        self.assertAlmostEqual(got['nll'], 800., places=9); self.assertTrue(got['nll_exact'])
        self.assertAlmostEqual(metrics.metrics(probs, np.array([0]))['nll'], -np.log(1e-300), places=6)   # the clip
        self.assertEqual(metrics.clip_bound_rows(logp, np.array([0])), 1)
        self.assertEqual(metrics.clip_bound_rows(logp, np.array([1])), 0)
        ids = row_ids(4); other = metrics.log_probabilities(np.zeros((4, 9)), np.repeat(legal, 4, 0))
        d = metrics.paired_cluster_difference(np.repeat(logp, 4, 0), other, np.zeros(4, int), left_rows=ids, right_rows=ids,
                                              clusters=np.arange(4), replicates=20)
        self.assertAlmostEqual(d['mean'], 800. - np.log(2.), places=9)

    def test_temperature_grid_is_private(self):
        # The registered consumer is v5_reply_scoring.fit_validation_temperatures (validation roster only).
        self.assertFalse(hasattr(metrics, 'fit_temperature'))
        data, logits, _ = self.fixture()
        t = metrics._fit_temperature(logits, data)
        self.assertTrue(.5 <= t <= 2.)

if __name__ == '__main__':
    unittest.main()
