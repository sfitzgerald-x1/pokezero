"""The shared set-posterior law on the host contract (workstream P, P5): PublicPosterior's stored law lanes and their
serialisation, the law hash declaration keys, and the Python 23-token writer's law view. Pure Python."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import unittest

from _showdown_root import requires_showdown, showdown_root_str
from pokezero import posterior_law_flag as flag
from pokezero import set_posterior_law as LAW
from pokezero import set_posterior_law_fold as F
from pokezero import v5_contract as c

FIXTURES = Path(__file__).parent / 'fixtures' / 'set_posterior'


def vocabulary():
    return c.LabelVocabulary('a' * 64, ('surf', 'recover', 'thunderwave'), (('blissey', 3), ('swampert', 2)))


def law_posterior(**kwargs):
    prior = (Fraction(1, 2), Fraction(0), Fraction(1, 2))
    support = (True, False, True)
    weights = LAW.weights(support, (0, 0, LAW.LOG_Q[8]), LAW.logp_row(prior))   # lane 2 fit 8 of 16 rolls
    values = dict(vocabulary=vocabulary(), species='blissey', effective_mask=0b101, prior_weights=LAW.p1_lanes(prior),
                  law=3, weights=weights)
    values.update(kwargs)
    return c.PublicPosterior(**values)


class Lanes(unittest.TestCase):
    def test_law_row_stores_the_lanes_as_computed(self):
        p = law_posterior(pin_conflict=True)
        row = p.numeric_row()
        self.assertEqual(len(row), 132)
        self.assertEqual(row[:3], p.weights)
        self.assertEqual(row[3:64], (0.0,) * 61)
        self.assertEqual(row[64:67], LAW.p1_lanes((Fraction(1, 2), Fraction(0), Fraction(1, 2))))
        self.assertEqual(row[128:], (2 / 64, 2 / 64, 0.0, 1.0))
        self.assertGreater(row[0], row[2])   # the evidence lane moved mass away from lane 2

    def test_law_off_row_is_todays_prior_proportional_row(self):
        p = c.PublicPosterior(vocabulary(), 'blissey', 0b101, (0.2, 0.3, 0.5))
        row = p.numeric_row()
        self.assertEqual((p.law, p.weights), (None, ()))
        mass = sum((0.2, 0.0, 0.5))
        self.assertEqual(row[:3], (0.2 / mass, 0.0, 0.5 / mass))
        self.assertEqual(row[64:67], (0.2, 0.3, 0.5))
        self.assertEqual(row[128:], (3 / 64, 2 / 64, 0.0, 0.0))

    def test_never_generated_fallback_is_admitted_only_off_resolved(self):
        prior = LAW.p1_lanes((Fraction(1), Fraction(0), Fraction(0)))
        uniform = LAW.uniform((False, True, True))
        fallback = c.PublicPosterior(vocabulary(), 'blissey', 0b110, prior, 'INCONSISTENT_REVEALS', True, law=2,
                                     weights=uniform)
        self.assertEqual(fallback.numeric_row()[128:], (1 / 64, 2 / 64, 2 / 3, 1.0))
        with self.assertRaisesRegex(ValueError, 'valid'):
            c.PublicPosterior(vocabulary(), 'blissey', 0b110, prior, law=2, weights=uniform)

    def test_law_lanes_are_validated(self):
        with self.assertRaisesRegex(ValueError, 'exactly on the support'):
            law_posterior(effective_mask=0b001)
        with self.assertRaisesRegex(ValueError, 'float32'):
            law_posterior(weights=(0.1, 0.0, 0.9))
        with self.assertRaisesRegex(ValueError, 'sum to one'):
            law_posterior(weights=(0.25, 0.0, 0.25))
        with self.assertRaisesRegex(ValueError, 'declared version'):
            law_posterior(law=1)
        with self.assertRaisesRegex(ValueError, 'law posterior only'):
            c.PublicPosterior(vocabulary(), 'blissey', 0b101, (0.2, 0.3, 0.5), weights=(0.5, 0.0, 0.5))

    def test_serialisation_adds_the_law_keys_only_when_declared(self):
        off = c.PublicPosterior(vocabulary(), 'blissey', 0b101, (0.2, 0.3, 0.5))
        self.assertEqual(set(c.posterior_to_dict(off)), set(c.POSTERIOR_FIELDS))
        on = law_posterior()
        value = json.loads(json.dumps(c.posterior_to_dict(on)))
        self.assertEqual(set(value), set(c.POSTERIOR_FIELDS) | {'law', 'weights'})
        self.assertEqual(c.PublicPosterior(vocabulary(), **value), on)
        self.assertEqual(c.PublicPosterior(vocabulary(), **json.loads(json.dumps(c.posterior_to_dict(off)))), off)


class Declaration(unittest.TestCase):
    def test_hash_key_is_written_only_with_a_declared_law(self):
        version, sha = flag.declaration(3, prior_sha256='p' * 64, source_binding='s')
        self.assertEqual(sha, LAW.law_sha256(law=3, prior_sha256='p' * 64, source_binding='s'))
        self.assertEqual(flag.declaration(None, prior_sha256='p' * 64, source_binding='s'), (None, None))
        self.assertEqual(flag.write_declaration({}, None, None), {})
        document = flag.write_declaration({}, version, sha)
        self.assertEqual(document, {flag.KEY: 3, flag.SHA_KEY: sha})
        self.assertEqual(flag.read_declaration(document), (3, sha))
        self.assertEqual(flag.read_declaration({}), (None, None))
        flag.require_equal_declaration((3, sha), (3, sha), context='t')
        with self.assertRaisesRegex(ValueError, 'differs'):
            flag.require_equal_declaration((3, sha), (2, sha), context='t')

    def test_hash_key_refusals(self):
        with self.assertRaisesRegex(ValueError, 'without a declared'):
            flag.write_declaration({}, None, 'a' * 64)
        with self.assertRaisesRegex(ValueError, 'sha256 hex'):
            flag.write_declaration({}, 3, None)
        with self.assertRaisesRegex(ValueError, 'needs its set_posterior_law_sha256'):
            flag.read_declaration({flag.KEY: 3})
        with self.assertRaisesRegex(ValueError, 'needs its set_posterior_law'):
            flag.read_declaration({flag.SHA_KEY: 'a' * 64})


@requires_showdown('the law view needs the pinned gen3 randbats source')
class WriterView(unittest.TestCase):
    """Law 2 over a mon whose every hard candidate is valid gives today's candidate list, so the writer's view must equal
    today's belief fields there; elsewhere it is the law's support, summarised as the set source summarises."""

    @classmethod
    def setUpClass(cls):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.generator_weights import load_generator_weights
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero import set_posterior_reference as R
        cls.dex = load_showdown_dex_cached(showdown_root_str())
        cls.src = load_gen3_randbat_source_cached(showdown_root_str())
        cls.prior = R.p1_context_average(cls.src, load_generator_weights(cls.src))

    def view(self, data):
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.showdown import _ReplayParser
        foe = 'p2' if data['owner'] == 'p1' else 'p1'
        parser = _ReplayParser(battle_id='law-view', complete_prefix=True,
                               hp_visibility={data['owner']: 'exact', foe: 'percentage'})
        parser.feed(list(data['request']['lines']))
        engine = PublicBattleBeliefEngine.from_events(parser.public_events, format_id=data['format_id'], set_source=self.src)
        engine.resolve_pending_switches_at_boundary()
        return engine.snapshot().for_player(data['owner'])

    def test_law2_view_equals_todays_beliefs_where_every_candidate_is_valid(self):
        from pokezero.randbat import canonical_gen3_randbat_species_id
        compared = 0
        for path in sorted(FIXTURES.glob('*.json')):
            data = json.loads(path.read_text())
            view = self.view(data)
            fold = F.HostFold(source=self.src, dex=self.dex, prior=self.prior, owner=data['owner'], law=2,
                              format_id=data['format_id'])
            state = fold.state(data['request']['lines'])
            law = F.law_view(view, state, self.src)
            for before, after in zip(view.opponent_pokemon, law.opponent_pokemon):
                row = state['rows'].get(canonical_gen3_randbat_species_id(before.species))
                if row is None:
                    self.assertEqual(before, after)
                    continue
                universe = self.src.universe_for(before.species)
                today = [v.to_summary() for v in universe.variants]
                if (row['reason'] != LAW.RESOLVED
                        or [today[i] for i, s in enumerate(row['support']) if s] != list(before.candidate_variants)):
                    continue
                with self.subTest(fixture=path.stem, species=before.species):
                    compared += 1
                    for name in ('candidate_variants', 'candidate_set_count', 'possible_abilities', 'possible_items',
                                 'possible_moves', 'revealed_moves', 'revealed_item', 'condition'):
                        self.assertEqual(getattr(after, name), getattr(before, name), name)
                    self.assertAlmostEqual(after.uncertainty, before.uncertainty, places=12)
        self.assertGreater(compared, 0)

    def test_law_view_follows_the_support(self):
        from pokezero.randbat import canonical_gen3_randbat_species_id
        data = json.loads((FIXTURES / 'cb_collapse.json').read_text())
        fold = F.HostFold(source=self.src, dex=self.dex, prior=self.prior, owner=data['owner'], law=3,
                          format_id=data['format_id'])
        state = fold.state(data['request']['lines'])
        law = F.law_view(self.view(data), state, self.src)
        for belief in law.opponent_pokemon:
            row = state['rows'].get(canonical_gen3_randbat_species_id(belief.species))
            if row is None:
                continue
            self.assertEqual(belief.candidate_set_count, sum(row['support']))
            self.assertEqual(len(belief.candidate_variants), sum(row['support']))


if __name__ == '__main__':
    unittest.main()
