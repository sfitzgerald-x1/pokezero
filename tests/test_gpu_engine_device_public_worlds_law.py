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

    def test_law_exclusions_that_empty_the_legacy_mask_fall_to_the_pool(self):
        # Codex #9: the public mask allows only variant 0 and the law's own hard facts (H3b / H5) rule it out, so hard
        # and law_hard is empty: the encoder's pool rung, uniform over the species' variants, not the legacy candidate.
        source = law_source(3)
        mask = np.zeros((1, 6, 2), np.uint32); mask[0, 0, 0] = 0b01
        root, recipe = law_root(source, belief_mask=mask, **fold(hard=(0b10,)))
        revealed = worlds._revealed(root, source, law=True)
        self.assertEqual([index for index, _ in revealed[0][2]], [0])   # the legacy candidates
        support, weights = worlds._law_rows(root, source, revealed)[0]
        self.assertEqual((support, weights), ((True, True), LAW.uniform((True, True))))
        variants = tuple(enumerate(revealed[0][1].variants))
        rng = random.Random(11)
        hits = sum(worlds._law_draw(variants, support, weights, rng)[0] for _ in range(20000))
        self.assertAlmostEqual(hits / 20000, 0.5, delta=0.02)
        drawn = set()
        for frame in range(5000):
            address = contract.DecisionAddress(81, frame, 0)
            if not recipe.selected(address):continue
            for start in worlds.plan_starts(replace(root, address=address), source, recipe).starts:
                self.assertEqual(start.refusals, ())
                drawn.add(start.revealed_source_indices[0][1])
            if drawn == {0, 1}:break
        self.assertEqual(drawn, {0, 1})   # the legacy candidates alone would only ever draw variant 0

    def test_zero_legacy_mask_is_the_pool_under_the_law_and_refused_without_it(self):
        zero = np.zeros((1, 6, 2), np.uint32)
        for version in (2, 3):
            source = law_source(version)
            root, recipe = law_root(source, belief_mask=zero, **fold())
            support, weights = worlds._law_rows(root, source, worlds._revealed(root, source, law=True))[0]
            self.assertEqual((support, weights), ((True, True), LAW.uniform((True, True))))
            for start in worlds.plan_starts(root, source, recipe).starts:
                self.assertEqual(start.refusals, ())
                self.assertIn(start.revealed_source_indices[0][1], (0, 1))
        off = compile_fixture()
        root, recipe = root_fixture()
        view = dict(root.view); view['belief_mask'] = zero
        root = replace(root, view=worlds._freeze(view))
        with self.assertRaisesRegex(ValueError, 'zero current public variant mass'):
            worlds._revealed(root, off)
        for start in worlds.plan_starts(root, off, recipe).starts:
            self.assertEqual(start.refusals, ('zero current public variant mass; no retry/fallback prior',))


class SamplerEncoderLadderTests(unittest.TestCase):
    """Codex #9: on every rung of the law's support ladder the sampler's support and weights (device_public_worlds
    ._law_rows, then _law_draw over the species' variants) are the encoder's (engine_device_belief.project's law branch,
    read from the opponent slot's law tail), on the device law test's fixture catalog: the evidence rung, the
    contradiction fallback to hard and valid, never-generated, law exclusions that empty the legacy mask, an empty
    legacy mask and law_hard narrowing; law 2 ignores the fold on both sides."""

    @classmethod
    def setUpClass(cls):
        from types import SimpleNamespace
        from pokezero.randbat import canonical_gen3_randbat_species_id
        import test_gpu_engine_device_law as device_law
        device_law.DeviceLawTests.setUpClass()
        cls.fx = device_law.DeviceLawTests()
        source = cls.fx.catalog.source
        name = source.species_names[cls.fx.sid]
        cls.universe = SimpleNamespace(species=name, variants=tuple('variant-%d' % v for v in range(cls.fx.n)))
        cls.rows = {canonical_gen3_randbat_species_id(name): (tuple(p > 0 for p in cls.fx.row), LAW.logp_row(cls.fx.row))}
        cls.valid = [v for v, p in enumerate(cls.fx.row) if p > 0]
        cls.invalid = [v for v, p in enumerate(cls.fx.row) if p == 0]

    def words(self, lanes):
        out = np.zeros(2, np.uint32)
        for v in lanes:out[v // 32] |= np.uint32(1 << (v % 32))
        return out

    def compare(self, version, hard=None, law_hard=None, evid=None, loglik=None):
        """(encoder support, sampler support): every law field is explicit, the same arrays on both sides."""
        from types import SimpleNamespace
        import jax.numpy as j
        pool = np.asarray(self.fx.tables.belief.species_initial_mask[self.fx.species])
        fields = dict(law_hard=np.full((1, 6, 2), 0xFFFFFFFF, np.uint32), law_evid=np.full((1, 6, 2), 0xFFFFFFFF, np.uint32),
                      law_loglik=np.zeros((1, 6, 64), np.int32), law_conflict=np.zeros((1, 6), bool))
        fields['law_hard'][0, 0] = pool if law_hard is None else self.words(law_hard)
        fields['law_evid'][0, 0] = pool if evid is None else self.words(evid)
        if loglik is not None:
            for v, value in loglik.items():fields['law_loglik'][0, 0, v] = value
        facts = self.fx.facts(hard=hard, **{k: j.asarray(v) for k, v in fields.items()})
        tail = np.asarray(self.fx.encode(self.fx.law(version), facts).numeric_features)[0, 23, :self.fx.n]
        encoder = tuple(bool(x) for x in tail > 0)
        view = dict(fields, belief_mask=np.asarray(facts[1].belief_mask))
        root = SimpleNamespace(view=view)
        source = SimpleNamespace(law=worlds.LawSource(version, 'fixture', self.rows))
        support, weights = worlds._law_rows(root, source, ((0, self.universe, (), None, self.universe.species),))[0]
        self.assertEqual(support, encoder)
        np.testing.assert_allclose(np.asarray(weights, np.float64), tail.astype(np.float64), atol=1e-6, rtol=0)
        # The draw's support is the law's: every draw lies in it, and a uniform rung reaches all of it.
        rng = random.Random(5)
        drawn = {worlds._law_draw(tuple(enumerate(self.universe.variants)), support, weights, rng)[0] for _ in range(4000)}
        self.assertLessEqual(drawn, {v for v, s in enumerate(support) if s})
        if len({w for w, s in zip(weights, support) if s}) == 1:
            self.assertEqual(drawn, {v for v, s in enumerate(support) if s})
        return encoder

    def test_every_rung_matches_the_encoder(self):
        self.assertGreaterEqual(len(self.valid), 2)
        self.assertTrue(self.invalid)
        n, valid, invalid = self.fx.n, self.valid, self.invalid
        everything = tuple(range(n))
        # Evidence rung (law 3): the evidence bits narrow hard and valid, loglik weights it.
        got = self.compare(3, evid=[v for v in everything if v != valid[0]], loglik={valid[1]: LAW.LOG_Q[3]})
        self.assertEqual(got, tuple(v in valid and v != valid[0] for v in everything))
        # Contradiction: evidence disjoint from hard and valid falls back to hard and valid.
        self.assertEqual(self.compare(3, evid=[], loglik={valid[1]: LAW.LOG_Q[3]}), tuple(v in valid for v in everything))
        # law_hard (H3b / H5) narrowing.
        self.assertEqual(self.compare(3, law_hard=valid[1:]), tuple(v in valid[1:] for v in everything))
        # Never-generated: hard holds only a variant the law never generates (uniform over it).
        for version in (2, 3):
            self.assertEqual(self.compare(version, hard=invalid[:1]), tuple(v == invalid[0] for v in everything))
        # Law exclusions empty the legacy mask: the pool, uniform (the case the legacy candidates used to restrict).
        self.assertEqual(self.compare(3, hard=valid[:1], law_hard=[v for v in everything if v != valid[0]]), (True,) * n)
        # An empty legacy mask: the pool under either law.
        for version in (2, 3):
            self.assertEqual(self.compare(version, hard=()), (True,) * n)
        # Law 2 reads no fold: the same law_hard is ignored on both sides.
        self.assertEqual(self.compare(2, hard=valid[:1], law_hard=[v for v in everything if v != valid[0]]),
                         tuple(v == valid[0] for v in everything))


def assert_same(test, a, b, path='root'):
    """a and b equal leaf by leaf: the same containers (dict key order, namedtuple type, None) and array-equal leaves
    of the same dtype (device and host arrays compare by value)."""
    from dataclasses import fields, is_dataclass
    from types import MappingProxyType
    if is_dataclass(a) and not isinstance(a, type):
        test.assertIs(type(a), type(b), path)
        for field in fields(a):
            assert_same(test, getattr(a, field.name), getattr(b, field.name), path + '.' + field.name)
    elif isinstance(a, (dict, MappingProxyType)):
        test.assertIsInstance(b, (dict, MappingProxyType), path)
        test.assertEqual(list(a), list(b), path)
        for key in a:
            assert_same(test, a[key], b[key], path + '[' + repr(key) + ']')
    elif isinstance(a, tuple) and hasattr(a, '_fields'):
        test.assertIs(type(a), type(b), path)
        for name in a._fields:
            assert_same(test, getattr(a, name), getattr(b, name), path + '.' + name)
    elif isinstance(a, (tuple, list)):
        test.assertIsInstance(b, (tuple, list), path)
        test.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(test, x, y, path + '[' + str(i) + ']')
    elif a is None:
        test.assertIsNone(b, path)
    elif hasattr(a, 'shape') and hasattr(a, 'dtype'):
        test.assertTrue(hasattr(b, 'shape') and hasattr(b, 'dtype'), path)
        a, b = np.asarray(a), np.asarray(b)
        test.assertEqual(a.dtype, b.dtype, path)
        np.testing.assert_array_equal(a, b, err_msg=path)
    else:
        test.assertEqual(a, b, path)


class DetachedLawRedactionTests(unittest.TestCase):
    """Codex #2: a root detached for owner o carries none of the peer's private law evidence.

    For each owner, two actual roots share the owning transcript (the public carry, the owner's own cells, the owner's
    own law belief about the peer) and differ only in the peer's private state: the peer defender's exact HP loss and
    stats (D7, owner's hit judged by the peer) and the peer attacker's exact stats (D8, the peer's hit judged from a
    shown 100%), run through the device strike kernels (device_set_posterior.strike, device_set_posterior_out.strike_out,
    law_reduce) into the peer's fold Fold[:, owner] by engine_device_law.apply, plus the peer-private exact-damage halves,
    the peer's state cells and the measurement truth. The detached roots are equal leaf by leaf (detach_root and the
    batched detach_roots), the owner's own belief is kept whole, and the peer's fold keeps only the law's public hard
    facts."""

    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        import test_gpu_engine_device_set_posterior as base
        import test_gpu_engine_device_set_posterior_law as kernels
        from gpu_engine import device_set_posterior as dsp
        from gpu_engine import device_set_posterior_out as dso

        def support(*variants):
            return dsp.pack(j.asarray(np.isin(np.arange(64), variants)[None]))

        def d7(banded, **case):
            # The owner's attacker: variants 0 (no item) and 1 (Choice Band); the observed roll fits exactly one.
            plain = base.tier2_rolls(base.base_case(**case))[0]
            band = base.tier2_rolls(base.base_case(item='choiceband', **case))[0]
            observed = next(r for r in (band if banded else plain) if r not in (plain if banded else band))
            tables, c = base.two_variant_tables(observed=observed, **case)
            words = support(0, 1)
            result = dsp.strike(tables, base.inputs_for([c]))
            return jax.device_get(dsp.law_reduce(result, words, j.asarray([0], j.int32), normal=j.asarray([True]))), words

        # D7 with the peer's exact defending stats and HP loss: A fits only the banded variant, B only the plain one.
        cls.d7_a = d7(True)
        cls.d7_b = d7(False, defender_stats=[300, 240, 170, 160, 150, 140])
        # D8 from a shown 100% with the peer attacker's exact stats: the same shown after-percent fits the single
        # variant under the weaker attacker (A) and fits no roll under the stronger one (B: S1's sticky conflict).
        weak, strong = [250, 200, 150, 180, 160, 170], [250, 400, 150, 180, 160, 170]
        cases = [kernels.out_case(stats=stats, after_percent=p) for stats in (weak, strong) for p in range(1, 100)]
        result = jax.device_get(dso.strike_out(kernels.out_tables(cases), dso.compile_out_tables(base.FakeDex({}), 512),
                                               kernels.out_inputs(cases)))
        counts = np.asarray(result.counts)[:, 0]
        stop = (np.asarray(result.unsupported) | np.asarray(result.ambiguous) | np.asarray(result.effdis))[:, 0]
        p = next(p for p in range(99) if counts[p] > 0 and not stop[p] and counts[99 + p] == 0 and not stop[99 + p])
        words = support(0)
        row = lambda i:jax.tree.map(lambda x:j.asarray(x[i:i + 1]), result)
        reduce = lambda i:jax.device_get(dsp.law_reduce(row(i), words, j.asarray([0], j.int32), normal=j.asarray([True])))
        cls.d8_a, cls.d8_b = (reduce(p), words), (reduce(99 + p), words)

    def scenario(self, owner, d7, d8, private):
        """(RootContext, the pre-detach carry) for one owner and one peer-private draw."""
        import jax.numpy as j
        from gpu_engine import engine_device_law as law
        from gpu_engine.engine_device_public_hooks import initialize
        from gpu_engine.state import empty_state
        from gpu_engine.v5_device_rollout import RootContext
        foe = 1 - owner
        state = empty_state(1)._replace(species=j.arange(1, 13, dtype=j.int32).reshape(1, 2, 6),
            hp=j.full((1, 2, 6), 100, j.int32), max_hp=j.full((1, 2, 6), 100, j.int32),
            level=j.full((1, 2, 6), 80, j.int32), gender=j.zeros((1, 2, 6), j.int32),
            active=j.asarray([[0, 0]], j.int32), done=j.asarray([False]))
        carry = initialize(state).trackers
        # The peer's own cells (exact HP, stats) differ; the owner's own cells do not.
        state = state._replace(hp=state.hp.at[0, foe].set(100 - 7 * private),
                               stats=state.stats.at[0, foe].set(200 + 40 * private))
        fold = law.empty(1)
        # Public law facts, the same in both: H5 ruled variant 1 out of the owner's slot 2, H3b's original item of
        # slot 2, the stay's first move of slot 0, and both actives' fresh Substitute marks.
        fold = fold._replace(hard=fold.hard.at[0, owner, 2, 0].set(j.uint32(law.ALL & ~2)),
                             original=fold.original.at[0, owner, 2].set(5),
                             stay_move=fold.stay_move.at[0, owner, 0].set(7),
                             fresh_sub=j.ones((1, 2), bool),
                             # Measurement truth (gate Y2's harness): the peer's draw differs.
                             truth=j.full((1, 2, 6), private, j.int32), stats=j.zeros((1, 2, 6, 6), j.int32))
        exact = j.arange(12, dtype=j.float32).reshape(1, 2, 6) / 100
        carry = carry._replace(law=fold,
            damage_exact_taken=exact.at[0, foe].set(0.3 + 0.1 * private),
            damage_exact_dealt=exact.at[0, owner].set(0.4 + 0.1 * private))
        one = j.ones(1, bool)
        # The owner's own belief about the peer's slot 0 (from the owner's exact HP): identical in both roots.
        carry = law.apply(carry, j.asarray([foe]), j.asarray([0]), self.d7_a[0], self.d7_a[1], one)
        # The peer's belief about the owner's mons from the peer's private state.
        carry = law.apply(carry, j.asarray([owner]), j.asarray([0]), d7[0], d7[1], one)
        carry = law.apply(carry, j.asarray([owner]), j.asarray([1]), d8[0], d8[1], one, direction=1)
        return RootContext(state, carry, j.asarray([81], j.int32), j.asarray([0], j.int32)), carry

    def test_peer_private_law_evidence_never_reaches_a_detached_root(self):
        import jax.numpy as j
        from gpu_engine import engine_device_law as law
        source = law_source(3)
        for owner in (0, 1):
            foe = 1 - owner
            with self.subTest(owner=owner):
                context_a, carry_a = self.scenario(owner, self.d7_a, self.d8_a, 0)
                context_b, carry_b = self.scenario(owner, self.d7_b, self.d8_b, 1)
                # The peer-private draws reach the peer's fold before detaching (the test has teeth).
                self.assertFalse(np.array_equal(carry_a.law.evid[:, owner], carry_b.law.evid[:, owner]))
                self.assertFalse(np.array_equal(carry_a.law.loglik[:, owner], carry_b.law.loglik[:, owner]))
                self.assertFalse(bool(carry_a.law.conflict[0, owner, 1]))
                self.assertTrue(bool(carry_b.law.conflict[0, owner, 1]))
                roots = [worlds.detach_root(context, source, row=0, owner=owner, enable_device_worlds=True)
                         for context in (context_a, context_b)]
                assert_same(self, roots[0], roots[1])
                batched = [worlds.detach_roots(context, source, rows=(0,), owners=(owner,), enable_device_worlds=True)[0]
                           for context in (context_a, context_b)]
                assert_same(self, batched[0], roots[0])
                assert_same(self, batched[1], roots[1])
                got, pre = roots[0].public.law, carry_a.law
                # The peer's fold restarts its evidence; the law's public hard facts stay.
                np.testing.assert_array_equal(got.evid[:, owner], law.ALL)
                np.testing.assert_array_equal(got.previous[:, owner], law.ALL)
                np.testing.assert_array_equal(got.loglik[:, owner], 0)
                np.testing.assert_array_equal(got.conflict[:, owner], False)
                for name in ('hard', 'original', 'stay_move'):
                    np.testing.assert_array_equal(getattr(got, name), getattr(pre, name), name)
                # The owner's own belief is kept whole.
                for name in law.Fold._fields[:7]:
                    np.testing.assert_array_equal(getattr(got, name)[:, foe], getattr(pre, name)[:, foe], name)
                self.assertTrue((np.asarray(got.evid)[0, foe, 0] != law.ALL).any())   # A's D7 cleared a variant
                # Only the peer's active's fresh mark (its D7 interval fit into Fold[:, owner]) is cleared.
                np.testing.assert_array_equal(got.fresh_sub, j.zeros((1, 2), bool).at[0, owner].set(True))
                self.assertIsNone(got.truth)
                self.assertIsNone(got.stats)
                # The owner's readout of the peer (Fold[:, foe]) is unchanged by the redaction.
                view = worlds.public.readout(roots[0].public, j.asarray([owner], j.int32))
                before = worlds.public.readout(carry_a, j.asarray([owner], j.int32))
                for name in ('law_hard', 'law_evid', 'law_loglik', 'law_conflict'):
                    np.testing.assert_array_equal(getattr(view, name), getattr(before, name), name)


if __name__ == '__main__':
    unittest.main()
