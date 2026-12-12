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

    def test_tied_large_finite_logits_keep_exact_log_probabilities(self):
        """Residual (review item 6): tied finite 1e20 logits gave logp = 0 in every lane."""
        legal = np.ones((2, 9), bool); legal[1, 5:] = False
        logits = np.full((2, 9), 1e20)
        logp = metrics.log_probabilities(logits, legal)
        np.testing.assert_allclose(logp[0], np.full(9, -np.log(9)), rtol=0, atol=1e-12)
        np.testing.assert_allclose(logp[1, :5], np.full(5, -np.log(5)), rtol=0, atol=1e-12)
        self.assertTrue(np.isneginf(logp[1, 5:]).all())
        np.testing.assert_allclose(metrics.log_probabilities(logits, legal, 1.7)[0], np.full(9, -np.log(9)), atol=1e-12)
        gap = np.zeros((1, 9)); gap[0, 0] = 1e20; gap[0, 1] = 1e20 - 2.4e5     # a representable difference at 1e20
        out = metrics.log_probabilities(gap, np.ones((1, 9), bool))
        self.assertAlmostEqual(out[0, 0], 0., places=12)
        self.assertLess(out[0, 1], -1e5)

    def test_standalone_report_never_clips(self):
        """Residual (review item 6): the standalone report clipped partial and contested NLL at 1e-300."""
        data, logits, clusters = self.fixture()
        logits = logits.astype(np.float64)
        logits[3:6, :4] = -2000.; logits[3:6, 4] = 0.            # partial rows: P(any legal move) ~ e^-2000
        logits[6, :] = 0.; logits[6, 0] = 1500.                  # contested full label 1 at about -1500 nats
        out = metrics.report(logits, data, clusters)
        for name in PARTIAL_CENSORS:
            self.assertGreater(out['partial_descriptive'][name]['nll_any_legal_move'], 1900.)
        take = metrics.decision_mask(data)
        contested = take & (data['legal_action_mask'].sum(-1) > 1)
        logp = metrics.log_probabilities(logits[contested], data['legal_action_mask'][contested])
        target = logp[np.arange(contested.sum()), data['label'][contested]]
        self.assertAlmostEqual(out['contested_only']['nll'], float(-target.mean()), places=9)
        clipped = float(-np.maximum(target, np.log(1e-300)).mean())
        self.assertGreater(out['contested_only']['nll'] - clipped, 100.)   # the 1500-nat row is not capped at 690.8
        self.assertTrue(out['contested_only']['nll_exact'])

    @staticmethod
    def oracle(delta, clusters, replicates, seed):
        """Independent hand-written whole-cluster bootstrap: decision-weighted ratio of resampled cluster sums,
        5th/95th percentiles, the lower tail of the centred draws for p, numpy's default_rng(seed) draws."""
        names = sorted(set(clusters))
        sums = [sum(d for d, k in zip(delta, clusters) if k == name) for name in names]
        sizes = [sum(1 for k in clusters if k == name) for name in names]
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(replicates):
            pick = rng.integers(len(names), size=len(names))
            draws.append(sum(sums[i] for i in pick) / sum(sizes[i] for i in pick))
        mean = sum(delta) / len(delta)
        below = sum(1 for d in draws if d - mean <= mean)
        return mean, [float(np.quantile(draws, .05)), float(np.quantile(draws, .95))], (1 + below) / (replicates + 1)

    def test_paired_bootstrap_matches_an_independent_oracle_with_unequal_clusters(self):
        """Kills the four surviving mutations of the review: 80% interval, another seed, equal cluster weighting
        and the reversed bootstrap tail."""
        sizes = [1, 2, 3, 5, 8, 13]
        clusters = np.array([f'c{i}' for i, k in enumerate(sizes) for _ in range(k)])
        n = len(clusters)
        per_cluster = {f'c{i}': v for i, v in enumerate([-.9, .4, -.3, -.05, -.2, -.01])}
        delta = np.array([per_cluster[k] + .001 * j for j, k in enumerate(clusters)])
        label = np.zeros(n, np.int64)
        left = np.full((n, 9), -np.inf); right = np.full((n, 9), -np.inf)
        left[:, 0] = -.5; left[:, 1] = np.log1p(-np.exp(left[:, 0]))
        right[:, 0] = left[:, 0] + delta; right[:, 1] = np.log1p(-np.exp(right[:, 0]))
        expected = -left[:, 0] + right[:, 0]
        ids = row_ids(n)
        for seed in (0, 7):
            got = metrics.paired_cluster_difference(left, right, label, left_rows=ids, right_rows=ids,
                                                    clusters=clusters, replicates=400, seed=seed)
            mean, ci, p = self.oracle(expected.tolist(), clusters.tolist(), 400, seed)
            self.assertAlmostEqual(got['mean'], mean, places=12)
            np.testing.assert_allclose(got['ci90'], ci, rtol=0, atol=1e-12)
            self.assertAlmostEqual(got['p_improvement'], p, places=12)
            self.assertEqual((got['clusters'], got['decisions']), (6, n))
        # the oracle itself separates each mutation: equal cluster weighting differs from decision weighting
        equal = np.mean([np.mean([d for d, k in zip(expected, clusters) if k == name]) for name in sorted(set(clusters))])
        self.assertGreater(abs(equal - expected.mean()), 1e-3)
        _, ci0, p0 = self.oracle(expected.tolist(), clusters.tolist(), 400, 0)
        self.assertLess(p0, .2)                    # a clear improvement sits in the lower tail (reversed: near 1)
        _, ci7, _ = self.oracle(expected.tolist(), clusters.tolist(), 400, 7)
        self.assertNotEqual(ci0, ci7)              # the seed matters, so a changed seed is visible

    def test_temperature_grid_is_private(self):
        # The registered consumer is v5_reply_scoring.fit_validation_temperatures (validation roster only).
        self.assertFalse(hasattr(metrics, 'fit_temperature'))
        data, logits, _ = self.fixture()
        t = metrics._fit_temperature(logits, data)
        self.assertTrue(.5 <= t <= 2.)

if __name__ == '__main__':
    unittest.main()
