"""The law-3 device fold's pure pieces (engine_device_law) on literal carries: H3b capture, the growth and contradiction
restarts, the never-generated conflict, H5 and the verdict update. No engine step, model or game."""
from typing import NamedTuple
import unittest

import jax.numpy as j
import numpy as np

from gpu_engine import device_set_posterior as dsp
from gpu_engine import engine_device_law as law
from pokezero import set_posterior_law as LAW


class Carry(NamedTuple):
    species: object
    belief_mask: object
    visible_belief: object
    shown_item: object
    mon_features: object
    law: object
    physical_to_public: object = None


class Tables(NamedTuple):
    species_initial_mask: object
    source_species: object
    law_valid: object
    item_mask: object


def words(*lanes):
    out = np.zeros(2, np.uint32)
    for v in lanes:out[v // 32] |= np.uint32(1 << (v % 32))
    return out


def lanes(w):
    w = np.asarray(w)
    return [v for v in range(64) if int(w[v // 32]) >> (v % 32) & 1]


# One species (vocab id 1, source id 1) with four variants: 0 and 1 hold item 1, 2 holds item 2, 3 is never generated.
TABLES = Tables(species_initial_mask=j.asarray(np.stack([words(), words(0, 1, 2, 3)])),
                source_species=j.asarray([0, 1], j.int32),
                law_valid=j.asarray(np.stack([words(), words(0, 1, 2)])),
                item_mask=j.asarray(np.stack([np.stack([words(), words(), words()]),
                                              np.stack([words(0, 1, 2, 3), words(0, 1), words(2)])])))


def carry(hard=(0, 1, 2, 3), shown=0, mutated=0, original=0):
    species = j.zeros((1, 2, 6), j.int32).at[0, 1, 0].set(1)
    mask = j.zeros((1, 2, 6, 2), j.uint32).at[0, 1, 0].set(j.asarray(words(*hard)))
    facts = dict(item_mutated=j.zeros((1, 2, 6), j.int32).at[0, 1, 0].set(mutated),
                 item_original=j.zeros((1, 2, 6), j.int32).at[0, 1, 0].set(original))
    return Carry(species, mask, None, j.zeros((1, 2, 6), j.int32).at[0, 1, 0].set(shown), facts, law.empty(1))


def fold_at(c):
    f = c.law
    return dict(hard=lanes(f.hard[0, 1, 0]), evid=lanes(f.evid[0, 1, 0]), loglik=np.asarray(f.loglik[0, 1, 0, :4]).tolist(),
                conflict=bool(f.conflict[0, 1, 0]), original=int(f.original[0, 1, 0]))


class SettleTests(unittest.TestCase):
    def test_h3b_captures_the_shown_item_while_unmutated_and_keeps_it(self):
        c = law.settle(carry(shown=1), TABLES)
        self.assertEqual(fold_at(c)['original'], 1)
        self.assertEqual(fold_at(c)['hard'][:4], [0, 1])
        # A later mutation (a Trick receiving item 2) does not move the original.
        c = law.settle(c._replace(shown_item=c.shown_item.at[0, 1, 0].set(2),
                                  mon_features=dict(c.mon_features, item_mutated=c.mon_features['item_mutated'].at[0, 1, 0].set(1))), TABLES)
        self.assertEqual(fold_at(c)['original'], 1)

    def test_h3b_takes_the_ledger_original_of_a_mutated_holder(self):
        c = law.settle(carry(shown=2, mutated=1, original=1), TABLES)
        self.assertEqual(fold_at(c)['original'], 1)
        c = law.settle(carry(shown=2, mutated=1), TABLES)
        self.assertEqual(fold_at(c)['original'], 0)

    def test_growth_restarts_the_evidence_without_conflict(self):
        c = law.settle(carry(hard=(0,)), TABLES)
        f = c.law
        c = c._replace(law=f._replace(evid=f.evid.at[0, 1, 0].set(j.asarray(words(0))),
                                      loglik=f.loglik.at[0, 1, 0, 0].set(LAW.LOG_Q[5])))
        grown = law.settle(c._replace(belief_mask=c.belief_mask.at[0, 1, 0].set(j.asarray(words(0, 1)))), TABLES)
        self.assertEqual(fold_at(grown)['loglik'], [0, 0, 0, 0])
        self.assertFalse(fold_at(grown)['conflict'])
        self.assertEqual(lanes(grown.law.evid[0, 1, 0]), list(range(64)))

    def test_contradiction_restarts_and_sets_the_conflict(self):
        c = law.settle(carry(hard=(0, 1, 2)), TABLES)
        f = c.law
        c = c._replace(law=f._replace(evid=f.evid.at[0, 1, 0].set(j.asarray(words(0))),
                                      loglik=f.loglik.at[0, 1, 0, 0].set(LAW.LOG_Q[5])))
        c = law.settle(c._replace(belief_mask=c.belief_mask.at[0, 1, 0].set(j.asarray(words(1, 2)))), TABLES)
        self.assertTrue(fold_at(c)['conflict'])
        self.assertEqual(fold_at(c)['loglik'], [0, 0, 0, 0])

    def test_never_generated_sets_the_conflict(self):
        c = law.settle(carry(hard=(3,)), TABLES)
        self.assertTrue(fold_at(c)['conflict'])


class MoveAndVerdictTests(unittest.TestCase):
    def test_h5_two_different_free_moves_rule_choice_band_out(self):
        c = law.settle(carry(), TABLES)
        one = j.ones(1, bool)
        c = law.note_move(c, TABLES, j.asarray([1]), j.asarray([0]), j.asarray([7]), one, one, j.asarray(2))
        self.assertEqual(fold_at(c)['hard'][:4], [0, 1, 2, 3])
        c = law.note_move(c, TABLES, j.asarray([1]), j.asarray([0]), j.asarray([7]), one, one, j.asarray(2))
        self.assertEqual(fold_at(c)['hard'][:4], [0, 1, 2, 3])
        c = law.note_move(c, TABLES, j.asarray([1]), j.asarray([0]), j.asarray([9]), one, one, j.asarray(2))
        self.assertEqual([v for v in fold_at(c)['hard'] if v < 4], [0, 1, 3])
        # A new stay forgets the first move; a shown item stops the conclusion.
        c = law.arrival(c, j.asarray([1]), j.asarray([0]), one)
        self.assertEqual(int(c.law.stay_move[0, 1, 0]), 0)
        shown = law.settle(carry(shown=1), TABLES)
        shown = law.note_move(shown, TABLES, j.asarray([1]), j.asarray([0]), j.asarray([7]), one, one, j.asarray(1))
        shown = law.note_move(shown, TABLES, j.asarray([1]), j.asarray([0]), j.asarray([9]), one, one, j.asarray(1))
        self.assertEqual(fold_at(shown)['hard'][:2], [0, 1])

    def test_apply_adds_log_q_and_clears_non_fitting_support(self):
        c = law.settle(carry(), TABLES)
        support = j.asarray(words(0, 1, 2))[None]
        counts = j.zeros((1, 64), j.int32).at[0, 0].set(4).at[0, 1].set(16)
        verdict = dsp.LawVerdict(j.zeros(1, j.int32), counts, j.ones(1, bool), j.zeros(1, bool))
        c = law.apply(c, j.asarray([1]), j.asarray([0]), verdict, support, j.ones(1, bool))
        f = fold_at(c)
        self.assertEqual(f['loglik'][:3], [LAW.LOG_Q[4], LAW.LOG_Q[16], 0])
        self.assertNotIn(2, f['evid'])
        self.assertIn(3, f['evid'])   # outside the support: untouched
        refused = dsp.LawVerdict(j.zeros(1, j.int32), counts, j.zeros(1, bool), j.ones(1, bool))
        c = law.apply(law.settle(carry(), TABLES), j.asarray([1]), j.asarray([0]), refused, support, j.ones(1, bool))
        self.assertTrue(fold_at(c)['conflict'])
        self.assertEqual(fold_at(c)['loglik'], [0, 0, 0, 0])


class TruthCounterTests(unittest.TestCase):
    def test_measurement_counters_follow_the_true_member(self):
        c = law.settle(carry(), TABLES)
        # Public slot 0 of side 1 is party member 3, whose true variant is 2.
        ptp = j.full((1, 2, 6), -1, j.int32).at[0, 1, 3].set(0)
        truth = j.full((1, 2, 6), -1, j.int32).at[0, 1, 3].set(2)
        c = c._replace(physical_to_public=ptp, law=c.law._replace(truth=truth, stats=j.zeros((1, 2, 6, 6), j.int32)))
        support = j.asarray(words(0, 1, 2))[None]
        counts = j.zeros((1, 64), j.int32).at[0, 0].set(4)          # the true variant 2 fits no roll
        verdict = dsp.LawVerdict(j.zeros(1, j.int32), counts, j.ones(1, bool), j.zeros(1, bool))
        c = law.apply(c, j.asarray([1]), j.asarray([0]), verdict, support, j.ones(1, bool), direction=1)
        np.testing.assert_array_equal(np.asarray(c.law.stats[0, 1, 3]), [0, 1, 0, 1, 0, 0])
        # Next strike: the true variant is no longer in the support (cleared above).
        c = law.apply(c, j.asarray([1]), j.asarray([0]), verdict, j.asarray(words(0, 1))[None], j.ones(1, bool))
        np.testing.assert_array_equal(np.asarray(c.law.stats[0, 1, 3]), [1, 1, 0, 1, 1, 0])

class GuardTests(unittest.TestCase):
    def test_engine_gap_guard_needs_an_active_gap_item_in_a_multi_variant_support(self):
        gap = np.zeros((2, 64), bool); gap[1, 2] = True
        strike = law.LawStrike(None, None, j.asarray(0), j.asarray(0), j.asarray(gap), j.asarray(np.zeros_like(gap)))
        counts = j.zeros((1, 64), j.int32).at[0, 0].set(3)
        boosted = j.zeros((1, 64), bool).at[0, 2].set(True)
        clean = dsp.LawVerdict(j.zeros(1, j.int32), counts, j.ones(1, bool), j.zeros(1, bool))
        guarded = law._guard(clean, strike, j.asarray([1]), j.asarray(words(0, 2))[None], boosted)
        self.assertEqual(int(guarded.reason[0]), dsp.CODE['engine-unmodeled:typeboost'])
        self.assertFalse(bool(guarded.admitted[0]))
        self.assertEqual(int(np.asarray(guarded.counts).sum()), 0)
        # The gap item does not boost this move's type: unchanged.
        self.assertTrue(bool(law._guard(clean, strike, j.asarray([1]), j.asarray(words(0, 2))[None], ~boosted).admitted[0]))
        # No gap variant in the support, or a single-variant support: unchanged.
        self.assertTrue(bool(law._guard(clean, strike, j.asarray([1]), j.asarray(words(0, 1))[None], boosted).admitted[0]))
        single = dsp.LawVerdict(j.full(1, dsp.CODE['single-variant'], j.int32), counts * 0, j.zeros(1, bool), j.zeros(1, bool))
        self.assertEqual(int(law._guard(single, strike, j.asarray([1]), j.asarray(words(2))[None], boosted).reason[0]),
                         dsp.CODE['single-variant'])
        offmodel = dsp.LawVerdict(j.zeros(1, j.int32), counts * 0, j.zeros(1, bool), j.ones(1, bool))
        self.assertFalse(bool(law._guard(offmodel, strike, j.asarray([1]), j.asarray(words(0, 2))[None], boosted).conflict[0]))

if __name__ == '__main__':unittest.main()
