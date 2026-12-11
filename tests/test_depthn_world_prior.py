"""The world prior (phase_d_protocol_world.WORLD_PRIORS): which belief the opponent's hidden team is drawn from, separate
from the law the root's encoding declares. The archived prior is the sampler before the axis, exactly; law 3 (by the law3
prior, or by model under a law-3 catalog) also draws the random backline from the generator prior, so no variant or species
of zero generator weight is drawn. The plumbing tests use the world-range fixture's sampler double; the backline tests use
the real source and its generator weights (no engine compilation)."""
from contextlib import ExitStack
from types import SimpleNamespace as NS
import random
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import phase_d_protocol_world as pw, phase_d_protocol_constructor as pc
from gpu_engine import v5_public_world
from pokezero import determinization
from pokezero.v5_contract import DecisionAddress


def catalog(law):
    return NS(masks=NS(set_posterior_law=law))


class Resolution(unittest.TestCase):
    def test_priors_and_refusals(self):
        self.assertEqual(pw.WORLD_PRIORS, ('model', 'legacy', 'law3', 'joint', 'archived'))
        for law in (None, 2, 3):
            for prior in ('model', 'law3', 'joint', 'archived'):
                self.assertEqual(pw.check_world_prior(prior, catalog(law)), prior)
        self.assertEqual(pw.check_world_prior('legacy', catalog(None)), 'legacy')
        self.assertEqual(pw.check_world_prior('legacy', 'a catalog without masks'), 'legacy')
        for law in (2, 3):
            with self.assertRaisesRegex(ValueError, 'archived reproduces'):
                pw.check_world_prior('legacy', catalog(law))
        for bad in ('uniform', None, 3):
            with self.assertRaises(ValueError):
                pw.check_world_prior(bad, catalog(None))

    def test_the_world_law_and_the_generator_backline(self):
        expected = {  # (declared law, prior): (world law, generator backline)
            (None, 'archived'): (None, False), (None, 'model'): (None, False), (None, 'legacy'): (None, False),
            (None, 'joint'): (None, False), (None, 'law3'): (3, True),
            (2, 'archived'): (2, False), (2, 'model'): (2, False), (2, 'joint'): (2, False), (2, 'law3'): (3, True),
            (3, 'archived'): (3, False), (3, 'model'): (3, True), (3, 'joint'): (3, False), (3, 'law3'): (3, True),
        }
        for (law, prior), (world, backline) in expected.items():
            inputs = pw.ProtocolInputs(None, (), catalog(law), {}, None, world_prior=prior)
            with self.subTest(law=law, prior=prior):
                self.assertEqual(pw._law(inputs), world)
                self.assertEqual(pw._generator_backline(inputs), backline)
        self.assertEqual(pw.ProtocolInputs(None, (), catalog(3), {}, None).world_prior, 'archived')

    def test_which_priors_draw_as_archived(self):
        expected = {  # (declared law, prior): draws exactly the archived worlds
            (None, 'archived'): True, (None, 'model'): True, (None, 'legacy'): True, (None, 'law3'): False,
            (None, 'joint'): False, (2, 'archived'): True, (2, 'model'): True, (2, 'law3'): False, (2, 'joint'): False,
            (3, 'archived'): True, (3, 'model'): False, (3, 'law3'): False, (3, 'joint'): False,
        }
        for (law, prior), same in expected.items():
            with self.subTest(law=law, prior=prior):
                self.assertIs(pw.draws_as_archived(prior, catalog(law)), same)
        self.assertIs(pw.draws_as_archived('model', None), True)
        with self.assertRaisesRegex(ValueError, 'archived reproduces'):
            pw.draws_as_archived('legacy', catalog(3))

    def test_the_range_binding_names_a_prior_other_than_archived(self):
        root = NS(context=NS(battle_id='b'), owner_lines_sha256='wire')
        detached = NS(address='a', source_binding_sha256='bound')
        base = pw.world_range_binding(root, detached, 17, 'game', None)
        self.assertEqual(base, ('b', 'wire', 'a', 'bound', 17, 'game'))
        self.assertEqual(pw.world_range_binding(root, detached, 17, 'game', None, world_prior='archived'), base)
        for prior in ('model', 'legacy', 'law3', 'joint'):
            self.assertEqual(pw.world_range_binding(root, detached, 17, 'game', None, world_prior=prior),
                             base + (('world_prior', prior),))


class Plumbing(unittest.TestCase):
    WEIGHTS = {'species': (1.0, 0.0)}

    def fixture(self, law=None, prior='archived', count=8):
        address = DecisionAddress(5, 7, 0)
        public = NS(context=NS(battle_id='prior-test'), owner_lines_sha256='wire', address=address)
        root = NS(address=address, source_binding_sha256='bound')
        cat = catalog(law)
        with patch.object(pw, '_generator_weights', return_value=self.WEIGHTS):
            con = pc.ProtocolConstructor(catalog=cat, source=NS(binding_sha256='bound', original='source'), metadata={},
                owning_config=None, count=count, functions=NS(catalog=cat), seed=17, world_prior=prior)
        return con, pc.PreparedRoot(public, root, ('|turn|3',), (True, False), count, 17)

    def run_range(self, con, prepared, **options):
        calls = []
        def sampler(**kw):
            calls.append(kw)
            return kw['rng'].randrange(2**31), None
        def materialize(root, start, *, seed, host_key, **kw):
            return pw.ProtocolWorld((np.asarray([start, seed], np.uint64),), np.asarray([seed], np.uint32), (),
                                    mapper_diagnostics=({'kind': 'test'},))
        with ExitStack() as stack:
            stack.enter_context(patch.object(pw, '_gen3_randbat_belief_start_override_result', side_effect=sampler))
            stack.enter_context(patch.object(v5_public_world, 'materialize', side_effect=materialize))
            stack.enter_context(patch.object(pw, '_generator_weights', return_value=self.WEIGHTS))
            made = pw.world_range(prepared.public, prepared.root, start=0, stop=prepared.count, lines=prepared.lines,
                catalog=con.catalog, source=con.source, metadata={}, config=None, battle_id='prior-test', seed=17,
                count=prepared.count, **options)
        return made, calls

    def test_only_law_three_worlds_draw_a_generator_backline(self):
        for law, prior, weighted in ((None, 'archived', False), (None, 'model', False), (None, 'legacy', False),
                                     (None, 'law3', True), (3, 'archived', False), (3, 'model', True), (3, 'law3', True),
                                     (3, 'joint', False)):
            con, prepared = self.fixture(law, prior)
            made, calls = self.run_range(con, prepared, **({} if prior == 'archived' else dict(world_prior=prior)))
            with self.subTest(law=law, prior=prior):
                self.assertEqual(len(calls), prepared.count)
                for kw in calls:
                    self.assertEqual(kw.get('hidden_weights'), self.WEIGHTS if weighted else None)
                    self.assertEqual('hidden_weights' in kw, weighted)

    def test_the_range_carries_its_prior_in_the_binding(self):
        con, prepared = self.fixture(None)
        archived, _ = self.run_range(con, prepared)
        made, _ = self.run_range(con, prepared, world_prior='law3')
        self.assertEqual(made.binding, archived.binding + (('world_prior', 'law3'),))

    def test_the_constructor_checks_the_generator_weights_once_when_it_draws_them(self):
        for law in (None, 2, 3):
            for prior in pw.WORLD_PRIORS:
                if prior == 'legacy' and law is not None:
                    continue
                cat = catalog(law)
                with patch.object(pw, '_generator_weights', return_value=self.WEIGHTS) as weights:
                    pc.ProtocolConstructor(catalog=cat, source=NS(binding_sha256='bound', original='source'),
                        metadata={}, owning_config=None, count=8, functions=NS(catalog=cat), seed=17, world_prior=prior)
                with self.subTest(law=law, prior=prior):
                    drawn = prior == 'law3' or (prior == 'model' and law == 3)
                    self.assertEqual(weights.call_args_list, [unittest.mock.call('source')] if drawn else [])
        with patch.object(pw, '_generator_weights', side_effect=ValueError('K1 prior binding mismatch')):
            cat = catalog(3)
            with self.assertRaisesRegex(ValueError, 'K1 prior'):
                pc.ProtocolConstructor(catalog=cat, source=NS(binding_sha256='bound', original='source'),
                    metadata={}, owning_config=None, count=8, functions=NS(catalog=cat), seed=17, world_prior='model')

    def test_the_server_header_records_a_prior_only_when_it_draws_other_worlds(self):
        from scripts import depthn_live_server as S
        for law, prior, record in ((None, 'model', {}), (None, 'archived', {}), (None, 'legacy', {}),
                                   (None, 'law3', {'world_prior': 'law3'}), (2, 'model', {}),
                                   (3, 'model', {'world_prior': 'model'}), (3, 'archived', {}),
                                   (3, 'joint', {'world_prior': 'joint'})):
            search = NS(constructor=NS(catalog=catalog(law)))
            with self.subTest(law=law, prior=prior):
                self.assertEqual(S.world_prior_record(NS(world_prior=prior), search), record)
        self.assertEqual(S.world_prior_record(NS(), NS()), {})
        self.assertEqual(S.world_prior_record(NS(world_prior='model'), NS()), {})

    def test_a_response_names_the_prior_only_when_it_draws_other_worlds(self):
        # The proxy's backend identity reads this field (scripts/depthn_live_proxy.identity).
        from gpu_engine import depthn_live_search as live
        for law, prior, record in ((None, 'model', {}), (None, 'archived', {}), (None, 'law3', {'world_prior': 'law3'}),
                                   (3, 'model', {'world_prior': 'model'}), (3, 'archived', {}), (3, 'joint', {'world_prior': 'joint'})):
            search = live.DepthNLiveSearch.__new__(live.DepthNLiveSearch)
            search.constructor = NS(catalog=catalog(law), world_prior=prior)
            with self.subTest(law=law, prior=prior):
                self.assertEqual(search._world_prior_field(), record)
        search.constructor = NS(catalog=catalog(3))   # a stand-in without a prior: the archived sampler
        self.assertEqual(search._world_prior_field(), {})

    def test_a_prior_that_draws_as_archived_gives_the_archived_worlds(self):
        con, prepared = self.fixture(None)
        archived, _ = self.run_range(con, prepared)
        for prior in ('model', 'legacy'):
            made, _ = self.run_range(con, prepared, world_prior=prior)
            self.assertEqual(made.seeds, archived.seeds)
            self.assertEqual([w.state[0].tobytes() for w in made.worlds], [w.state[0].tobytes() for w in archived.worlds])

    def test_the_constructor_passes_its_prior_and_refuses_legacy_under_a_law(self):
        for prior in pw.WORLD_PRIORS:
            if prior == 'legacy':
                continue
            con, prepared = self.fixture(3, prior)
            with patch.object(pw, 'world_range', return_value='range') as world_range:
                self.assertEqual(con.sample_range(prepared, 0, prepared.count), 'range')
            with self.subTest(prior=prior):
                self.assertEqual(world_range.call_args.kwargs.get('world_prior'), None if prior == 'archived' else prior)
                self.assertEqual(con.joint_generator, prior == 'joint')
        with self.assertRaisesRegex(ValueError, 'archived reproduces'):
            self.fixture(3, 'legacy')
        self.assertEqual(self.fixture(None, 'legacy')[0].world_prior, 'legacy')
        with self.assertRaises(ValueError):
            self.fixture(None, 'uniform')


class GeneratorBackline(unittest.TestCase):
    """The real source: the generator-weighted backline never draws a variant or species of zero generator weight, while
    the archived uniform backline does."""

    @classmethod
    def setUpClass(cls):
        from pokezero.randbat import load_gen3_randbat_source_cached
        from tests._showdown_root import showdown_root
        cls.source = load_gen3_randbat_source_cached(showdown_root())
        cls.weights = pw._generator_weights(cls.source)
        cls.weight = {id(v): row[i] for key, universe in cls.source.universes.items()
                      for row in (cls.weights[key],) for i, v in enumerate(universe.variants)}

    def draws(self, seeds, **options):
        seen = []
        original = determinization._fixture_from_variant
        def record(variant, **kw):
            seen.append(self.weight[id(variant)])
            return original(variant, **kw)
        with patch.object(determinization, '_fixture_from_variant', side_effect=record):
            for seed in seeds:
                team = determinization._sample_hidden_backline(self.source, used_species=set(), count=6,
                                                               rng=random.Random(seed), **options)
                self.assertIsNotNone(team)
        return seen

    def test_zero_weight_variants_exist_in_the_source(self):
        zero = sum(1 for w in self.weight.values() if w == 0)
        self.assertGreater(zero, 0)
        self.assertLess(zero, len(self.weight))

    def test_the_generator_backline_never_draws_zero_weight(self):
        seeds = range(400)
        weighted = self.draws(seeds, weights=self.weights)
        self.assertEqual(len(weighted), 6 * len(seeds))
        self.assertTrue(all(w > 0 for w in weighted))
        archived = self.draws(seeds)
        self.assertGreater(sum(1 for w in archived if w == 0), 0)

    def test_a_required_species_is_drawn_from_its_weights(self):
        key = next(k for k, row in self.weights.items() if 0 < sum(1 for w in row if w > 0) < len(row))
        species = self.source.universes[key].species
        seen = []
        original = determinization._fixture_from_variant
        def record(variant, **kw):
            seen.append(variant)
            return original(variant, **kw)
        with patch.object(determinization, '_fixture_from_variant', side_effect=record):
            for seed in range(50):
                team = determinization._sample_hidden_backline(self.source, used_species=set(), count=6, rng=random.Random(seed),
                                                               required_species=species, weights=self.weights)
                self.assertIn(determinization._normalize_species_id(species),
                              {determinization._normalize_species_id(m.species) for m in team})
        self.assertTrue(all(self.weight[id(v)] > 0 for v in seen))

    def test_variants_follow_their_generator_weights(self):
        # The species with the most positive variants among those with unequal weights: each variant's draw frequency
        # over many backlines that must hold it matches its weight share within five standard errors.
        def spread(row):
            positive = [w for w in row if w > 0]
            return len(positive) >= 2 and max(positive) > min(positive)
        key = max((k for k, row in self.weights.items() if spread(row)),
                  key=lambda k: sum(1 for w in self.weights[k] if w > 0))
        universe = self.source.universes[key]
        row = self.weights[key]
        index = {id(v): i for i, v in enumerate(universe.variants)}
        counts = [0] * len(row)
        original = determinization._fixture_from_variant
        def record(variant, **kw):
            if id(variant) in index:
                counts[index[id(variant)]] += 1
            return original(variant, **kw)
        n = 3000
        with patch.object(determinization, '_fixture_from_variant', side_effect=record):
            for seed in range(n):
                determinization._sample_hidden_backline(self.source, used_species=set(), count=1, rng=random.Random(seed),
                                                        required_species=universe.species, weights=self.weights)
        total = sum(row)
        self.assertEqual(sum(counts), n)
        for i, w in enumerate(row):
            p = w / total
            with self.subTest(variant=i, share=p):
                if p == 0:
                    self.assertEqual(counts[i], 0)
                else:
                    self.assertLess(abs(counts[i] / n - p), 5 * (p * (1 - p) / n) ** 0.5 + 1e-9)

    def test_publicly_constrained_hidden_species_follow_their_generator_weights(self):
        # A hidden species the public team-index constraints name (_sample_constrained_hidden_backline): its variant is drawn in
        # proportion to its generator weights, never one of zero weight; without weights the draw stays uniform.
        def spread(row):
            positive = [w for w in row if w > 0]
            return len(positive) >= 2 and max(positive) > min(positive) and len(positive) < len(row)
        key = max((k for k, row in self.weights.items() if spread(row)), key=lambda k: sum(1 for w in self.weights[k] if w > 0))
        universe = self.source.universes[key];row = self.weights[key]
        index = {v.variant_id: i for i, v in enumerate(universe.variants)}
        def counts(n, **options):
            seen = [0] * len(row)
            original = determinization._fixture_from_variant_payload
            def record(variant, **kw):
                seen[index[variant['variant_id']]] += 1
                return original(variant, **kw)
            with patch.object(determinization, '_fixture_from_variant_payload', side_effect=record):
                for seed in range(n):
                    team = determinization._sample_constrained_hidden_backline(
                        self.source, format_id='gen3randombattle', used_species=set(), team_index_constraints={universe.species: 3},
                        move_slot_constraints={}, count_limit=1, rng=random.Random(seed), **options)
                    self.assertEqual(len(team), 1)
            return seen
        n = 3000;weighted = counts(n, weights=self.weights);total = sum(row)
        for i, w in enumerate(row):
            p = w / total
            with self.subTest(variant=i, share=p):
                if p == 0:
                    self.assertEqual(weighted[i], 0)
                else:
                    self.assertLess(abs(weighted[i] / n - p), 5 * (p * (1 - p) / n) ** 0.5 + 1e-9)
        uniform = counts(n)
        self.assertTrue(all(c > 0 for c in uniform))   # zero-weight variants included, as before the weights
        self.assertIsNone(determinization._sample_constrained_hidden_backline(
            self.source, format_id='gen3randombattle', used_species=set(), team_index_constraints={universe.species: 3},
            move_slot_constraints={}, count_limit=1, rng=random.Random(0), weights={**self.weights, key: (0.0,) * len(row)}))

    def test_bad_weights_are_refused(self):
        key = next(iter(self.source.universes))
        for row in ((1.0,), tuple([-1.0] * len(self.source.universes[key].variants)),
                    tuple([float('nan')] * len(self.source.universes[key].variants))):
            with self.assertRaises(ValueError):
                determinization._sample_hidden_backline(self.source, used_species=set(), count=6, rng=random.Random(0),
                                                        weights={**self.weights, key: row})


if __name__ == '__main__':
    unittest.main()
