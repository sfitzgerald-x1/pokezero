"""The shared set-posterior law on the device encoder (workstream P, P5): the support ladder, the floored float32 lane
weights, the K1 prior lanes and the law's tail lanes, against the scalar law (set_posterior_law) on a literal source.
Pure typed/source comparisons; no engine step, model or game."""
from fractions import Fraction
import unittest

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import engine_device_belief as b
from gpu_engine import engine_device_observation as e
from pokezero import set_posterior_law as LAW
from pokezero.randbat import canonical_gen3_randbat_species_id
import test_gpu_engine_device_observation as fixtures


def bits(words, n):
    words = np.asarray(words)
    return tuple(bool(int(words[v // 32]) >> (v % 32) & 1) for v in range(n))


class DeviceLawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.DeviceObservationTests.setUpClass()
        cls.fixture = fixtures.DeviceObservationTests()
        cls.catalog = cls.fixture.catalog; cls.tables = cls.fixture.tables
        source = cls.catalog.source
        cls.prior = {}
        for sid, name in enumerate(source.species_names):
            if not sid:continue
            n = len(source.variants[sid])
            row = [Fraction(v + 1) for v in range(n)]
            if n > 2:row[-1] = Fraction(0)   # one never-generated variant
            total = sum(row)
            cls.prior[canonical_gen3_randbat_species_id(name)] = tuple(x / total for x in row)
        cls.species = 2   # the fixture vocabulary's snorlax
        cls.sid = int(cls.tables.belief.source_species[cls.species])
        cls.n = len(source.variants[cls.sid])
        cls.row = cls.prior[canonical_gen3_randbat_species_id(source.species_names[cls.sid])]

    def law(self, version):
        belief = b.enable_law(self.tables.belief, version, source_tables=self.catalog.source, prior=self.prior)
        return self.tables._replace(belief=belief)

    def facts(self, hard=None, **law_view):
        state, view, owners, legal = self.fixture.facts(b=1)
        view = view._replace(species=view.species.at[0, 0].set(self.species))
        mask = self.tables.belief.species_initial_mask[view.species]
        if hard is not None:
            words = np.zeros(2, np.uint32)
            for v in hard:words[v // 32] |= np.uint32(1 << (v % 32))
            mask = mask.at[0, 0].set(j.asarray(words))
        view = view._replace(belief_mask=mask, **law_view)
        return state, view, owners, legal

    def encode(self, tables, facts):
        state, view, owners, legal = facts
        return jax.jit(lambda s, v: e.encode(s, v, tables, observer_sides=owners, legal_action_mask=legal))(state, view)

    def check_tail(self, out, support, weights, reason, conflict):
        tail = np.asarray(out.numeric_features)[0, 23]
        self.assertFalse(np.asarray(out.error).any())
        np.testing.assert_allclose(tail[:self.n], weights, atol=1e-6, rtol=0)
        self.assertEqual(tuple(bool(x) for x in tail[:self.n] > 0), support)
        np.testing.assert_array_equal(tail[self.n:64], 0)
        np.testing.assert_array_equal(tail[64:64 + self.n], np.asarray(LAW.p1_lanes(self.row), np.float32))
        self.assertEqual(tail[128], np.float32(LAW.valid_count(self.row)) / np.float32(64))
        self.assertEqual(tail[129], np.float32(sum(support)) / np.float32(64))
        self.assertEqual(tail[130], np.float32(reason) / np.float32(3))
        self.assertEqual(tail[131], np.float32(conflict))

    def test_law2_is_p1_over_hard_and_valid(self):
        facts = self.facts()
        support = tuple(p > 0 for p in self.row)
        self.check_tail(self.encode(self.law(2), facts), support,
                        LAW.weights(support, (0,) * self.n, LAW.logp_row(self.row)), 0, False)

    def test_law3_reads_the_fold_evidence_and_loglik(self):
        valid = [v for v, p in enumerate(self.row) if p > 0]
        self.assertGreaterEqual(len(valid), 2)
        evid = np.asarray(self.tables.belief.species_initial_mask[self.species]).copy()
        evid[valid[0] // 32] &= ~np.uint32(1 << (valid[0] % 32))
        loglik = np.zeros(64, np.int32); loglik[valid[1]] = LAW.LOG_Q[3]
        facts = self.facts(law_evid=j.zeros((1, 6, 2), j.uint32).at[0, 0].set(j.asarray(evid)),
                           law_loglik=j.zeros((1, 6, 64), j.int32).at[0, 0].set(j.asarray(loglik)))
        support = tuple(p > 0 and v != valid[0] for v, p in enumerate(self.row))
        weights = LAW.weights(support, tuple(int(x) for x in loglik[:self.n]), LAW.logp_row(self.row))
        self.check_tail(self.encode(self.law(3), facts), support, weights, 0, False)
        # Law 2 ignores the fold's state.
        self.check_tail(self.encode(self.law(2), facts), tuple(p > 0 for p in self.row),
                        LAW.weights(tuple(p > 0 for p in self.row), (0,) * self.n, LAW.logp_row(self.row)), 0, False)

    def test_never_generated_and_pool_fallbacks(self):
        invalid = [v for v, p in enumerate(self.row) if p == 0]
        self.assertTrue(invalid)
        support = tuple(v == invalid[0] for v in range(self.n))
        self.check_tail(self.encode(self.law(2), self.facts(hard=invalid[:1])), support, LAW.uniform(support), 2, True)
        pool = (True,) * self.n
        self.check_tail(self.encode(self.law(3), self.facts(hard=())), pool, LAW.uniform(pool), 2, False)

    def test_sticky_conflict_and_law3_hard_exclusions(self):
        valid = [v for v, p in enumerate(self.row) if p > 0]
        keep = np.zeros(2, np.uint32)
        for v in valid[1:]:keep[v // 32] |= np.uint32(1 << (v % 32))
        facts = self.facts(law_hard=j.full((1, 6, 2), 0xFFFFFFFF, j.uint32).at[0, 0].set(j.asarray(keep)),
                           law_conflict=j.zeros((1, 6), bool).at[0, 0].set(True))
        support = tuple(v in valid[1:] for v in range(self.n))
        self.check_tail(self.encode(self.law(3), facts), support,
                        LAW.weights(support, (0,) * self.n, LAW.logp_row(self.row)), 0, True)

    def test_item_held_bit_follows_item_removed_under_the_law_only(self):
        column = e._index('ITEM_HELD')
        held = self.encode(self.law(3), self.facts())
        self.assertEqual(float(np.asarray(held.numeric_features)[0, 7, column]), 1.0)
        np.testing.assert_array_equal(np.asarray(held.numeric_features)[0, 8:13, column], 0)   # absent slots
        removed = self.facts(item_removed=j.zeros((1, 6), bool).at[0, 0].set(True))
        self.assertEqual(float(np.asarray(self.encode(self.law(2), removed).numeric_features)[0, 7, column]), 0.0)
        self.assertEqual(float(np.asarray(self.encode(self.tables, self.facts()).numeric_features)[0, 7, column]), 0.0)

    def test_law_off_is_unchanged(self):
        facts = self.facts()
        plain = self.encode(self.tables, facts)
        again = self.encode(self.tables._replace(belief=b.enable_law(self.tables.belief, 3)._replace(law=None)), facts)
        np.testing.assert_array_equal(plain.numeric_features, again.numeric_features)
        np.testing.assert_array_equal(plain.categorical_ids, again.categorical_ids)


if __name__ == '__main__':unittest.main()
