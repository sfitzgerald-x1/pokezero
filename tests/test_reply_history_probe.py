"""Numerical guards for the offline reply-distribution probe."""
import unittest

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
        self.assertTrue(set(samples[:, 0]).issubset({1., 2., 4.}))
        _, shifted = probe.bootstrap_means(values + 10, [1, 1, 2], draws=100)
        np.testing.assert_allclose(shifted - samples, 10.)


if __name__ == '__main__':
    unittest.main()
