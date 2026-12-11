"""The frozen K1 prior and tables are reproducible from the repo (workstream P): the sampled context counts plus the
generator weight table give P1 with the frozen prior hash, and the tables payload with the frozen tables hash."""
from __future__ import annotations

from fractions import Fraction
import unittest

from _showdown_root import requires_showdown, showdown_root_str
from pokezero import set_posterior_law as LAW
from pokezero import set_posterior_tables as T
from pokezero.dex import load_showdown_dex_cached
from pokezero.generator_weights import load_generator_weights
from pokezero.randbat import load_gen3_randbat_source_cached


class Lanes(unittest.TestCase):
    def test_p1_lanes_and_valid_count(self):
        prior = (Fraction(1, 3), Fraction(0), Fraction(2, 3))
        self.assertEqual(LAW.p1_lanes(prior), (LAW.f32(1 / 3), 0.0, LAW.f32(2 / 3)))
        self.assertEqual(LAW.valid_count(prior), 2)

    def test_context_counts_load_with_their_pins(self):
        payload = T.load_p1_contexts()
        self.assertEqual(len(payload['counts']), 30)
        self.assertTrue(all(len(row) == payload['contexts'] for row in payload['counts'].values()))


@requires_showdown('K1 needs the pinned gen3 randbats source and dex')
class Frozen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = load_gen3_randbat_source_cached(showdown_root_str())
        cls.dex = load_showdown_dex_cached(showdown_root_str())
        cls.table = load_generator_weights(cls.src)
        cls.prior = T.k1_prior(cls.src, table=cls.table)

    def test_prior_reproduces_the_frozen_hash_and_sums_to_one(self):
        self.assertEqual(LAW.prior_sha256(self.prior), T.K1_PRIOR_SHA256)
        for key, row in self.prior.items():
            self.assertEqual(sum(row), 1, key)
            self.assertEqual(len(row), len(self.src.universes[key].variants), key)

    def test_tables_reproduce_the_frozen_hash(self):
        self.assertEqual(T.build(self.src, self.dex, self.prior, table=self.table)['sha256'], T.K1_TABLES_SHA256)


if __name__ == '__main__':
    unittest.main()
