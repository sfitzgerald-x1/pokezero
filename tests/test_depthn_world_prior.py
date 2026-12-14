"""The world prior (phase_d_protocol_world.WORLD_PRIORS): which belief the opponent's hidden team is drawn from, separate
from the law the root's encoding declares. The archived prior is the sampler before the axis, exactly; law 3 (by the law3
prior, or by model under a law-3 catalog) also draws the random backline as the generator draws it under its team rules, so
no world holds an illegal team or a variant or species of zero generator weight; law3-uncapped keeps the earlier backline
(generator weights, blind to the team rules). The plumbing tests use the world-range fixture's sampler double; the backline
tests use the real source, its generator weights and the pinned team model (no engine compilation)."""
from collections import Counter
import json
from contextlib import ExitStack
import math
from types import SimpleNamespace as NS
import random
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import phase_d_protocol_world as pw, phase_d_protocol_constructor as pc
from gpu_engine import v5_public_world
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import determinization
from pokezero.v5_contract import DecisionAddress

DEC_SET_SOURCE = 'sets-24c80eef'


def _dec_contract():
    return pc.ActorContract.for_set_source(DEC_SET_SOURCE, mechanics_revision=ENGINE_MECHANICS_REVISION)


def catalog(law):
    return NS(masks=NS(set_posterior_law=law))


class Resolution(unittest.TestCase):
    def test_priors_and_refusals(self):
        self.assertEqual(pw.WORLD_PRIORS, ('model', 'legacy', 'law3', 'law3-uncapped', 'joint', 'archived'))
        for law in (None, 2, 3):
            for prior in ('model', 'law3', 'law3-uncapped', 'joint', 'archived'):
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
            (None, 'joint'): (None, False), (None, 'law3'): (3, True), (None, 'law3-uncapped'): (3, True),
            (2, 'archived'): (2, False), (2, 'model'): (2, False), (2, 'joint'): (2, False), (2, 'law3'): (3, True),
            (2, 'law3-uncapped'): (3, True),
            (3, 'archived'): (3, False), (3, 'model'): (3, True), (3, 'joint'): (3, False), (3, 'law3'): (3, True),
            (3, 'law3-uncapped'): (3, True),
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
            (None, 'law3-uncapped'): False, (2, 'law3-uncapped'): False, (3, 'law3-uncapped'): False,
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
        for prior in ('model', 'legacy', 'law3', 'law3-uncapped', 'joint'):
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
                owning_config=None, count=count, functions=NS(catalog=cat), seed=17, world_prior=prior,
                actor_contract=_dec_contract())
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
        # (declared law, prior, generator weights, team rules)
        for law, prior, weighted, capped in ((None, 'archived', False, False), (None, 'model', False, False),
                                             (None, 'legacy', False, False), (None, 'law3', True, True),
                                             (None, 'law3-uncapped', True, False), (3, 'archived', False, False),
                                             (3, 'model', True, True), (3, 'law3', True, True),
                                             (3, 'law3-uncapped', True, False), (3, 'joint', False, False)):
            con, prepared = self.fixture(law, prior)
            made, calls = self.run_range(con, prepared, **({} if prior == 'archived' else dict(world_prior=prior)))
            with self.subTest(law=law, prior=prior):
                self.assertEqual(len(calls), prepared.count)
                for kw in calls:
                    self.assertEqual(kw.get('hidden_weights'), self.WEIGHTS if weighted else None)
                    self.assertEqual('hidden_weights' in kw, weighted)
                    self.assertIs(kw.get('hidden_rules'), determinization.generator_team_rules() if capped else None)
                    self.assertEqual('hidden_rules' in kw, capped)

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
                        metadata={}, owning_config=None, count=8, functions=NS(catalog=cat), seed=17, world_prior=prior,
                        actor_contract=_dec_contract())
                with self.subTest(law=law, prior=prior):
                    drawn = prior in ('law3', 'law3-uncapped') or (prior == 'model' and law == 3)
                    self.assertEqual(weights.call_args_list, [unittest.mock.call('source')] if drawn else [])
        with patch.object(pw, '_generator_weights', side_effect=ValueError('K1 prior binding mismatch')):
            cat = catalog(3)
            with self.assertRaisesRegex(ValueError, 'K1 prior'):
                pc.ProtocolConstructor(catalog=cat, source=NS(binding_sha256='bound', original='source'),
                    metadata={}, owning_config=None, count=8, functions=NS(catalog=cat), seed=17, world_prior='model',
                    actor_contract=_dec_contract())

    # A generator-weighted prior also names its backline: capped (the generator's team rules, pinned by the team model's
    # sha256) or uncapped. Before the team rules law3/model (law 3) drew the uncapped backline and recorded no backline.
    CAPPED = None

    @classmethod
    def capped(cls, prior):
        if cls.CAPPED is None:
            cls.CAPPED = dict(backline='capped', team_model_sha256=determinization.generator_team_rules().sha256)
        return dict(world_prior=prior, **cls.CAPPED)

    def test_the_backline_record_names_the_generator_backline(self):
        sha = determinization.generator_team_rules().sha256
        self.assertRegex(sha, '^[0-9a-f]{64}$')
        for law, prior, record in ((None, 'law3', dict(backline='capped', team_model_sha256=sha)),
                                   (2, 'law3', dict(backline='capped', team_model_sha256=sha)),
                                   (3, 'model', dict(backline='capped', team_model_sha256=sha)),
                                   (None, 'law3-uncapped', dict(backline='uncapped')), (3, 'law3-uncapped', dict(backline='uncapped')),
                                   (None, 'model', {}), (2, 'model', {}), (3, 'archived', {}), (None, 'legacy', {}), (3, 'joint', {})):
            with self.subTest(law=law, prior=prior):
                self.assertEqual(pw.backline_record(prior, catalog(law)), record)

    def test_the_server_header_records_a_prior_only_when_it_draws_other_worlds(self):
        from scripts import depthn_live_server as S
        for law, prior, record in ((None, 'model', {}), (None, 'archived', {}), (None, 'legacy', {}),
                                   (None, 'law3', self.capped('law3')), (2, 'model', {}),
                                   (3, 'law3-uncapped', {'world_prior': 'law3-uncapped', 'backline': 'uncapped'}),
                                   (3, 'model', self.capped('model')), (3, 'archived', {}),
                                   (3, 'joint', {'world_prior': 'joint'})):
            search = NS(constructor=NS(catalog=catalog(law)))
            with self.subTest(law=law, prior=prior):
                self.assertEqual(S.world_prior_record(NS(world_prior=prior), search), record)
        self.assertEqual(S.world_prior_record(NS(), NS()), {})
        self.assertEqual(S.world_prior_record(NS(world_prior='model'), NS()), {})

    def test_a_response_names_the_prior_only_when_it_draws_other_worlds(self):
        # The proxy's backend identity reads this field (scripts/depthn_live_proxy.identity).
        from gpu_engine import depthn_live_search as live
        for law, prior, record in ((None, 'model', {}), (None, 'archived', {}), (None, 'law3', self.capped('law3')),
                                   (3, 'law3-uncapped', {'world_prior': 'law3-uncapped', 'backline': 'uncapped'}),
                                   (3, 'model', self.capped('model')), (3, 'archived', {}), (3, 'joint', {'world_prior': 'joint'})):
            search = live.DepthNLiveSearch.__new__(live.DepthNLiveSearch)
            search.constructor = NS(catalog=catalog(law), world_prior=prior)
            with self.subTest(law=law, prior=prior):
                self.assertEqual(search._world_prior_field(), record)
                self.assertEqual(search._world_prior_field(), record)   # memoized per constructor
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



class CappedBackline(unittest.TestCase):
    """The real source and the pinned team model: the law3 backline draws each hidden member as the pinned generator draws
    it given the team so far (determinization.GeneratorTeamRules), so no drawn team breaks a team rule and no member has
    zero generator weight, and the species draw follows the generator's tokens."""

    @classmethod
    def setUpClass(cls):
        from pokezero.randbat import load_gen3_randbat_source_cached
        from tests._showdown_root import showdown_root
        cls.source = load_gen3_randbat_source_cached(showdown_root())
        cls.weights = pw._generator_weights(cls.source)
        cls.rules = determinization.generator_team_rules()
        cls.model = json.loads(determinization.TEAM_MODEL_PATH.read_text())
        cls.base_of = {form: base for base in cls.model['bases'] for form in base['forms']}

    def draw(self, seed, revealed=(), count=None, **options):
        used = {determinization._normalize_species_id(s) for s in revealed}
        return determinization._sample_hidden_backline(self.source, used_species=used,
            count=6 - len(revealed) if count is None else count, rng=random.Random(seed), weights=self.weights,
            rules=self.rules, **options)

    def violations(self, species):
        """The team rules, checked directly on the model (independent of the sampler's counters)."""
        bases = [self.base_of[determinization._normalize_species_id(s)] for s in species]
        found = set()
        names = [b['name'] for b in bases]
        if len(set(names)) != len(names):
            found.add('base')
        for field, limit in (('types', 2), ('weak', 3), ('double_weak', 1)):
            if any(c > limit for c in Counter(t for b in bases for t in b[field]).values()):
                found.add(field)
        if sum(b['level100'] for b in bases) > 1:
            found.add('level100')
        if any(other in names for b in bases for other in b['incompatible']):
            found.add('incompatible')
        return found

    def test_the_model_covers_the_source(self):
        self.assertEqual(set(self.rules.form_base), set(self.source.universes))
        drawable = determinization._drawable_forms(self.source, self.weights, self.rules)
        self.assertTrue(all(drawable))
        deoxys = self.rules.bases[self.rules.form_base['deoxys']]
        self.assertEqual((deoxys['tokens'], len(deoxys['forms'])), (2, 4))

    def test_the_team_model_digest_is_checked(self):
        import tempfile
        payload = dict(self.model, slots=7)
        with tempfile.NamedTemporaryFile('w', suffix='.json') as f:
            json.dump(payload, f)
            f.flush()
            with self.assertRaisesRegex(ValueError, 'sha256'):
                determinization.generator_team_rules(f.name)

    def test_no_drawn_team_breaks_a_rule_or_draws_zero_weight(self):
        # Revealed cores that leave the rules binding (two Water types, a level-100 member, Tyranitar, Deoxys) and none.
        cores = ((), ('Suicune', 'Starmie'), ('Ditto',), ('Tyranitar', 'Gyarados'), ('Deoxys-Attack', 'Gengar', 'Ludicolo'))
        weight = {id(v): row[i] for key, universe in self.source.universes.items()
                  for row in (self.weights[key],) for i, v in enumerate(universe.variants)}
        seen = []
        original = determinization._fixture_from_variant
        def record(variant, **kw):
            seen.append(weight[id(variant)])
            return original(variant, **kw)
        with patch.object(determinization, '_fixture_from_variant', side_effect=record):
            for core in cores:
                self.assertEqual(self.violations(core), set())
                for seed in range(300):
                    team = self.draw(seed, core)
                    with self.subTest(core=core, seed=seed):
                        self.assertIsNotNone(team)
                        self.assertEqual(len(team), 6 - len(core))
                        self.assertEqual(self.violations(list(core) + [m.species for m in team]), set())
        self.assertTrue(seen and all(w > 0 for w in seen))

    def test_the_uncapped_backline_breaks_rules_the_capped_one_keeps(self):
        uncapped = sum(bool(self.violations([m.species for m in determinization._sample_hidden_backline(
            self.source, used_species=set(), count=6, rng=random.Random(seed), weights=self.weights)]))
            for seed in range(400))
        self.assertGreater(uncapped, 0)

    def test_draws_are_deterministic_under_the_seed(self):
        for seed in (0, 1, 99):
            a, b = self.draw(seed, ('Tyranitar',)), self.draw(seed, ('Tyranitar',))
            self.assertEqual([(m.species, m.moves, m.ability, m.item, m.gender) for m in a],
                             [(m.species, m.moves, m.ability, m.item, m.gender) for m in b])

    def test_the_first_member_follows_the_generator_tokens_and_forms(self):
        n = 20000
        tokens = {b['name']: b['tokens'] for b in self.model['bases']}
        total = sum(tokens.values())
        counts, forms = Counter(), Counter()
        for seed in range(n):
            (member,) = self.draw(seed, count=1)
            key = determinization._normalize_species_id(member.species)
            counts[self.base_of[key]['name']] += 1
            if self.base_of[key]['name'] == 'Deoxys':
                forms[key] += 1
        for name in ('Deoxys', 'Venusaur', 'Tyranitar'):
            p = tokens[name] / total
            with self.subTest(base=name):
                self.assertLess(abs(counts[name] / n - p), 5 * math.sqrt(p * (1 - p) / n))
        self.assertEqual(set(forms), {'deoxys', 'deoxysattack', 'deoxysdefense', 'deoxysspeed'})
        for form, c in forms.items():
            p, m = 0.25, counts['Deoxys']
            self.assertLess(abs(c / m - p), 5 * math.sqrt(p * (1 - p) / m))

    def test_a_revealed_base_blocks_every_form(self):
        for seed in range(300):
            team = self.draw(seed, ('Deoxys-Speed',))
            self.assertFalse(any(self.base_of[determinization._normalize_species_id(m.species)]['name'] == 'Deoxys'
                                 for m in team))

    def test_a_required_species_is_admitted_or_impossible(self):
        for seed in range(100):
            team = self.draw(seed, ('Tyranitar',), required_species='Gengar')
            names = [determinization._normalize_species_id(m.species) for m in team]
            self.assertIn('gengar', names)
            self.assertEqual(self.violations(['Tyranitar'] + names), set())
        # Shedinja and Tyranitar are an incompatible pair; two level-100 members break the cap.
        self.assertIsNone(self.draw(0, ('Tyranitar',), required_species='Shedinja'))
        self.assertIsNone(self.draw(0, ('Ditto',), required_species='Shedinja'))
        self.assertIsNone(self.draw(0, ('Suicune', 'Starmie'), required_species='Gyarados'))

    def reference_admitted(self, present):
        """The bases a legal team ``present`` (base indices) admits next, by the direct rule check."""
        names = [self.model['bases'][i]['forms'][0] for i in present]
        return [i for i, base in enumerate(self.model['bases'])
                if i not in present and not self.violations(names + [base['forms'][0]])]

    def test_admitted_bases_match_the_direct_rule_check(self):
        rng = random.Random(5)
        n = len(self.model['bases'])
        for trial in range(300):
            present = []
            for _ in range(rng.randrange(6)):
                options = self.reference_admitted(present)
                if options:
                    present.append(rng.choice(options))
            mask = sum(1 << i for i in present)
            bases, cumulative = self.rules.admitted(mask)
            with self.subTest(trial=trial, present=present):
                self.assertEqual(list(bases), self.reference_admitted(present))
                tokens = [self.model['bases'][i]['tokens'] for i in bases]
                self.assertEqual(list(cumulative), [sum(tokens[:k + 1]) for k in range(len(tokens))])
        self.assertEqual(len(self.rules.admitted(0)[0]), n)

    def test_draws_match_the_direct_generator_recurrence(self):
        # The recurrence written out: per slot, one rng.random() over the admitted bases' tokens (model order), a uniform
        # form when the base has several, the variant by its weights.
        bases = self.model['bases']

        def reference(seed, core):
            rng = random.Random(seed)
            present = [self.rules.form_base[determinization._normalize_species_id(s)] for s in core]
            out = []
            for _ in range(6 - len(core)):
                options = self.reference_admitted(present)
                goal = rng.random() * sum(bases[i]['tokens'] for i in options)
                running = 0
                for i in options:
                    running += bases[i]['tokens']
                    if goal < running:
                        break
                present.append(i)
                forms = bases[i]['forms']
                key = forms[rng.randrange(len(forms))] if len(forms) > 1 else forms[0]
                universe = self.source.universes[key]
                variant = determinization._weighted_variant(universe, self.weights[key], rng)
                fixture = determinization._fixture_from_variant(variant, set_source=self.source, rng=rng)
                out.append((fixture.species, fixture.moves, fixture.ability, fixture.item, fixture.gender))
            return out
        for core in ((), ('Tyranitar', 'Gyarados'), ('Deoxys-Attack', 'Gengar', 'Ludicolo')):
            for seed in range(40):
                team = self.draw(seed, core)
                with self.subTest(core=core, seed=seed):
                    self.assertEqual([(m.species, m.moves, m.ability, m.item, m.gender) for m in team], reference(seed, core))

    # law3-uncapped reproduces law3 from before the team rules, seed for seed. Generated once from main e70311e9 (the
    # pre-team-rules law3: world_range's backline is hidden_weights only) and checked equal on e7bf4675's law3-uncapped, on the
    # pinned Showdown f76228a1 (CPU job v2s-c6c18a6226-cpu): per configuration, the sha256 over every draw (64 seeds) and the
    # species of seed 0. Configurations: (revealed species, hidden count, required species).
    UNCAPPED_PIN = {
        'empty6': ((), 6, None, 'ecd1b94100cd8ea8ba4e90f8ceaea385720013f74bbb356eebd9fd21ba37893a',
                   ['Deoxys', 'Dunsparce', 'Unown', 'Rayquaza', 'Houndoom', 'Blissey']),
        'revealed3': (('tauros', 'snorlax', 'zapdos'), 3, None, '42acc21dbb453de42a52d2f6663f3cf61861ee744dd45bad426e4192beaf6794',
                      ['Deoxysspeed', 'Granbull', 'Forretress']),
        'required4': (('starmie', 'gengar'), 4, 'blissey', '2277270e96eab4ebeecbde7a81f7a2eace2686857598ba53e5520bea5587b5de',
                      ['Chimecho', 'Kabutops', 'Forretress', 'Blissey']),
    }
    UNCAPPED_TEAM_PIN = ('f4ea7312e70c30cef94db9bfec13d407f45e141de95ada2cd839770482d5ce5c',
                         ['Deoxys', 'Dunsparce', 'Unown', 'Rayquaza', 'Houndoom', 'Blissey'])

    def test_law3_uncapped_reproduces_the_pre_team_rules_law3_draws(self):
        from dataclasses import asdict
        import hashlib
        backline = pw._backline(NS(world_prior='law3-uncapped', catalog=catalog(None)), NS(original=self.source))
        self.assertEqual(set(backline), {'hidden_weights'})   # weights only: no team rules
        def row(team):
            return None if team is None else [json.loads(json.dumps(asdict(m), sort_keys=True, default=str)) for m in team]
        def digest(rows):
            return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        for name, (revealed, count, required, sha, first) in self.UNCAPPED_PIN.items():
            rows = []
            for seed in range(64):
                used = {determinization._normalize_species_id(s) for s in revealed}
                rows.append(row(determinization._sample_hidden_backline(
                    self.source, used_species=used, count=count, rng=random.Random(seed), weights=backline['hidden_weights'],
                    **({} if required is None else dict(required_species=required)))))
            with self.subTest(configuration=name):
                self.assertEqual([m['species'] for m in rows[0]], first)
                self.assertEqual(digest(rows), sha)
        view = NS(opponent_pokemon=(), opponent_slot='p2')
        rows = []
        for seed in range(64):   # the opponent-team sampler with the prior's world-range backline arguments
            team, reason = determinization._opponent_team_from_belief_result(
                view, set_source=self.source, format_id='gen3randombattle', rng=random.Random(seed), team_size=6, **backline)
            rows.append([row(team), reason])
        self.assertEqual([m['species'] for m in rows[0][0]], self.UNCAPPED_TEAM_PIN[1])
        self.assertEqual(digest(rows), self.UNCAPPED_TEAM_PIN[0])

    def test_a_dead_end_is_an_explicit_failure_not_a_fallback(self):
        # Generator weight on the forms of two mutually admitted bases only: every other base has no drawable form and is
        # filtered out of the admitted bases (never drawn), so two members are drawn from those two bases and a third slot
        # admits no base (None). The opponent-team sampler turns that into its explicit failure reason; nothing falls back.
        forms = determinization._drawable_forms(self.source, self.weights, self.rules)
        drawable = [i for i, f in enumerate(forms) if f]
        first, second = next((i, j) for i in drawable for j in drawable if j != i and j in self.rules.admitted(1 << i)[0]
                             and i in self.rules.admitted(1 << j)[0])
        keep = {key for i in (first, second) for key, _universe, _row in forms[i]}
        weights = {key: (row if key in keep else (0.0,) * len(row)) for key, row in self.weights.items()}
        kept = determinization._drawable_forms(self.source, weights, self.rules)
        self.assertEqual([i for i, f in enumerate(kept) if f], sorted((first, second)))
        for seed in range(8):
            team = determinization._sample_hidden_backline(self.source, used_species=set(), count=2, rng=random.Random(seed),
                                                           weights=weights, rules=self.rules)
            self.assertEqual({self.rules.form_base[determinization._normalize_species_id(m.species)] for m in team}, {first, second})
            self.assertIsNone(determinization._sample_hidden_backline(self.source, used_species=set(), count=3,
                                                                      rng=random.Random(seed), weights=weights, rules=self.rules))
        view = NS(opponent_pokemon=(), opponent_slot='p2')
        self.assertEqual(determinization._opponent_team_from_belief_result(
            view, set_source=self.source, format_id='gen3randombattle', rng=random.Random(0), team_size=3,
            hidden_weights=weights, hidden_rules=self.rules), (None, 'random hidden opponent backline could not be sampled'))
        everything_zero = {key: (0.0,) * len(row) for key, row in self.weights.items()}   # no base drawable at all
        self.assertIsNone(determinization._sample_hidden_backline(self.source, used_species=set(), count=1,
                                                                  rng=random.Random(0), weights=everything_zero, rules=self.rules))

    def test_rules_require_generator_weights(self):
        with self.assertRaisesRegex(ValueError, 'generator weights'):
            determinization._sample_hidden_backline(self.source, used_species=set(), count=6, rng=random.Random(0),
                                                    rules=self.rules)


if __name__ == '__main__':
    unittest.main()
