"""The world sampler reading the shared set-posterior law (workstream P, P6): the protocol route draws a revealed foe's set
from the law's weights over the law's support and only arranges it with the private move-slot constraints; the joint
route's integer evidence likelihoods."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
import random
import unittest

from _showdown_root import requires_showdown, showdown_root_str
from pokezero import determinization as D
from pokezero import set_posterior_law as LAW


class LawPosteriorDraw(unittest.TestCase):
    def test_draws_only_the_support_in_proportion_to_the_weights(self):
        post = D.LawPosterior(('a', 'b', 'c', 'd'), (False, True, True, False), (0.0, 0.25, 0.75, 0.0))
        rng = random.Random(7)
        counts = Counter(post.draw(rng) for _ in range(20000))
        self.assertEqual(set(counts), {1, 2})
        self.assertAlmostEqual(counts[2] / 20000, 0.75, delta=0.02)

    def test_draw_is_one_uniform_call_in_source_order(self):
        post = D.LawPosterior(('a', 'b', 'c'), (True, True, True), (0.2, 0.3, 0.5))
        for value, index in ((0.0, 0), (0.199, 0), (0.2001, 1), (0.4999, 1), (0.5001, 2), (0.999999, 2)):
            rng = random.Random()
            rng.random = lambda value=value:value
            self.assertEqual(post.draw(rng), index, value)

    def test_rows_must_be_positive_exactly_on_the_support(self):
        with self.assertRaises(ValueError):
            D.LawPosterior(('a', 'b'), (True, False), (0.5, 0.5))
        with self.assertRaises(ValueError):
            D.LawPosterior(('a', 'b'), (False, False), (0.0, 0.0))
        row = dict(variant_ids=['a', 'b'], support=[True, True], weights=[0.5, 0.5], loglik=[0, 0])
        self.assertEqual(D.LawPosterior.from_row(row).support, (True, True))


class JointLikelihoods(unittest.TestCase):
    def test_top_lane_is_two_to_the_48_and_lanes_follow_the_loglik(self):
        support = (True, True, False, True)
        loglik = (0, LAW.LOG_Q[8], 0, -10 ** 9)
        got = LAW.joint_likelihoods(support, loglik)
        self.assertEqual(got[0], 2 ** 48)
        self.assertEqual(got[2], 0)
        self.assertEqual(got[1], math.floor(math.ldexp(math.exp(LAW.LOG_Q[8] / LAW.Q), 48)))
        self.assertAlmostEqual(got[1] / 2 ** 48, 0.5, delta=1e-4)
        # The floor binds: the lane keeps 2^48 e^-20 (> 5e5), so it stays in the support.
        self.assertEqual(got[3], math.floor(math.ldexp(math.exp(-LAW.FLOOR / LAW.Q), 48)))
        self.assertGreater(got[3], 5 * 10 ** 5)


@requires_showdown('the law sampler needs the pinned gen3 randbats source')
class LawRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pokezero.randbat import load_gen3_randbat_source_cached
        cls.src = load_gen3_randbat_source_cached(showdown_root_str())

    def belief(self, species):
        from pokezero.belief import RevealedPokemonBelief
        return RevealedPokemonBelief(showdown_slot='p2', species=species.capitalize(), condition='100/100')

    def law(self, species, keep, notes=None):
        universe = self.src.universe_for(species)
        n = len(universe.variants)
        support = tuple(i in keep for i in range(n))
        return D.LawPosterior(tuple(v.variant_id for v in universe.variants), support,
                              tuple(1.0 / len(keep) if s else 0.0 for s in support), notes)

    def sample(self, species, post, constraints=None, seed=1):
        return D._sample_revealed_opponent_fixture(self.belief(species), set_source=self.src, format_id='gen3randombattle',
            rng=random.Random(seed), move_slot_constraints=constraints, canonicalize_revealed_variants=True, set_posterior=post)

    def test_draws_the_law_support_and_ignores_the_public_hp_filter(self):
        species = 'snorlax'
        universe = self.src.universe_for(species)
        for keep in range(len(universe.variants)):
            fixture = self.sample(species, self.law(species, {keep}))
            variant = universe.variants[keep]
            self.assertEqual(sorted(D._moves_from_payload(variant.to_summary().get('moves'))), sorted(fixture.moves))
            self.assertEqual(variant.to_summary().get('item') or None, fixture.item or None)

    def test_slot_constraints_arrange_and_never_filter(self):
        species = 'snorlax'
        universe = self.src.universe_for(species)
        variant = universe.variants[0]
        moves = D._moves_from_payload(variant.to_summary().get('moves'))
        notes = {}
        post = self.law(species, {0}, notes)
        arranged = self.sample(species, post, {D._normalize_species_id(species): {3: moves[0]}})
        self.assertEqual(arranged.moves[3], moves[0])
        self.assertEqual(notes, {})
        absent = next(m for v in universe.variants for m in D._moves_from_payload(v.to_summary().get('moves')) if m not in moves)
        constraints = {D._normalize_species_id(species): {0: absent}}
        fixture = self.sample(species, post, constraints)
        self.assertEqual(sorted(fixture.moves), sorted(moves))
        self.assertEqual(notes, {'unarrangeable': 1})
        self.assertEqual(D.law_unarrangeable(post, self.belief(species), set_source=self.src,
                                             move_slot_constraints=constraints[D._normalize_species_id(species)]), (0,))

    def test_a_row_from_another_source_order_refuses(self):
        from pokezero.set_posterior import SAMPLER_DISAGREEMENT
        post = self.law('snorlax', {0})
        bad = D.LawPosterior(tuple(reversed(post.variant_ids)), post.support, post.weights)
        with self.assertRaisesRegex(ValueError, SAMPLER_DISAGREEMENT):
            self.sample('snorlax', bad)


if __name__ == '__main__':
    unittest.main()
