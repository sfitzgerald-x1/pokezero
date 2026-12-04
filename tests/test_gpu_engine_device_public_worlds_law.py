"""The device-route worlds under the shared set-posterior law (workstream P, P6's device route): revealed variants are
drawn from the law's weights over its support. Synthetic public-source fixtures; no battle, model or engine step."""
from dataclasses import replace
from fractions import Fraction
import random
import unittest

import numpy as np

from pokezero import set_posterior_law as LAW
from pokezero import v5_contract as contract
from gpu_engine import device_public_worlds as worlds
from test_gpu_engine_device_public_worlds import compile_fixture, root_fixture, source_fixture


def law_source(version):
    source, metadata = source_fixture()
    prior = {key: (Fraction(1, 2), Fraction(1, 2)) for key in source.universes}
    prior['alpha'] = (Fraction(1, 4), Fraction(3, 4))
    census = contract.source_variant_census(source)
    return worlds.compile_source(source, metadata, expected_source_hash=source.metadata.source_hash,
        expected_source_rows_sha256=census['source_rows_sha256'], set_posterior_law=version, law_prior=prior)


def law_root(source, owner=0, **fields):
    root, recipe = root_fixture(owner)
    view = dict(root.view)
    view.update({name: np.asarray(value) for name, value in fields.items()})
    return replace(root, view=worlds._freeze(view), source_binding_sha256=source.binding_sha256), recipe


def fold(hard=(0b11,), evid=(0b11,), loglik=None):
    law_hard = np.full((1, 6, 2), 0xFFFFFFFF, np.uint32); law_hard[0, 0, 0] = hard[0]
    law_evid = np.full((1, 6, 2), 0xFFFFFFFF, np.uint32); law_evid[0, 0, 0] = evid[0]
    lanes = np.zeros((1, 6, 64), np.int32)
    if loglik is not None:
        lanes[0, 0, :len(loglik)] = loglik
    return dict(law_hard=law_hard, law_evid=law_evid, law_loglik=lanes, law_conflict=np.zeros((1, 6), bool))


class DeviceWorldsLawTests(unittest.TestCase):
    def test_off_is_unchanged(self):
        source, metadata = source_fixture()
        census = contract.source_variant_census(source)
        off = worlds.compile_source(source, metadata, expected_source_hash=source.metadata.source_hash,
            expected_source_rows_sha256=census['source_rows_sha256'], set_posterior_law=None)
        base = compile_fixture()
        self.assertIsNone(off.law)
        self.assertEqual(off.binding_sha256, base.binding_sha256)
        root, recipe = root_fixture()
        self.assertEqual(worlds.plan_starts(root, off, recipe), worlds.plan_starts(root, base, recipe))
        self.assertNotEqual(law_source(2).binding_sha256, base.binding_sha256)
        self.assertNotEqual(law_source(2).binding_sha256, law_source(3).binding_sha256)

    def test_law2_draws_p1_over_the_support(self):
        source = law_source(2)
        root, recipe = law_root(source)
        revealed = worlds._revealed(root, source)
        rows = worlds._law_rows(root, source, revealed)
        support, weights = rows[0]
        valid, logp = source.law.rows['alpha']
        self.assertEqual(support, (True, True))
        self.assertEqual(weights, LAW.weights(support, (0, 0), logp))
        candidates = revealed[0][2]
        rng = random.Random(7)
        hits = sum(worlds._law_draw(candidates, support, weights, rng)[0] for _ in range(20000))
        self.assertAlmostEqual(hits / 20000, 0.75, delta=0.02)
        plans = worlds.plan_starts(root, source, recipe)
        for start in plans.starts:
            self.assertIsNotNone(start.opponent_fixtures)
            self.assertIn(start.revealed_source_indices[0][1], (0, 1))

    def test_law3_reads_the_fold_state(self):
        source = law_source(3)
        root, recipe = law_root(source, **fold(evid=(0b10,)))
        rows = worlds._law_rows(root, source, worlds._revealed(root, source))
        self.assertEqual(rows[0][0], (False, True))
        for start in worlds.plan_starts(root, source, recipe).starts:
            self.assertEqual(start.revealed_source_indices, ((0, 1),))
        root, _ = law_root(source, **fold(loglik=(LAW.LOG_Q[1], LAW.LOG_Q[16])))
        support, weights = worlds._law_rows(root, source, worlds._revealed(root, source))[0]
        self.assertEqual(weights, LAW.weights((True, True), (LAW.LOG_Q[1], LAW.LOG_Q[16]), source.law.rows['alpha'][1]))
        self.assertLess(weights[0], 0.1)
        # law_hard (H3b / H5) narrows the support before the evidence.
        root, _ = law_root(source, **fold(hard=(0b01,)))
        self.assertEqual(worlds._law_rows(root, source, worlds._revealed(root, source))[0][0], (True, False))

    def test_law3_fallbacks_and_missing_fold(self):
        source = law_source(3)
        # Evidence disjoint from hard and valid: the ladder falls back to hard and valid.
        root, _ = law_root(source, **fold(evid=(0,)))
        self.assertEqual(worlds._law_rows(root, source, worlds._revealed(root, source))[0][0], (True, True))
        root, recipe = root_fixture()
        root = replace(root, source_binding_sha256=source.binding_sha256)
        for start in worlds.plan_starts(root, source, recipe).starts:
            self.assertIsNone(start.opponent_fixtures)
            self.assertIn('device fold', start.refusals[0])


if __name__ == '__main__':
    unittest.main()
