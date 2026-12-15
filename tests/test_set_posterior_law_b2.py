"""B2 (the retained protocol encoder) under the shared set-posterior law (workstream P, P5): the host fold's law inputs
replace the summary's support, reason and conflict, the law lanes are the device's own float32 routine
(engine_device_belief.law_weights on the fold's support and LOGP + loglik) and pass through, the v5 tail writes K1's
lanes, and a law-off catalog is unchanged. Literal test source; the law rows are built directly (the real-source host fold check is a
separate script)."""
from fractions import Fraction
import unittest

import numpy as np

from gpu_engine import v4_encoder as E, set_posterior_features as F, v5_observation as V5
from pokezero import set_posterior_law as LAW, v5_contract as C
from pokezero.randbat import canonical_gen3_randbat_species_id
from tests import test_gpu_engine_v4_encoder as fixtures
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION


class LawB2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.V4EncoderTests.setUpClass()
        cls.base = fixtures.V4EncoderTests(); cls.base.shared_jit = True
        cls.on = fixtures.V4EncoderTests(); cls.on.shared_jit = True
        cls.on.catalog = E.compile_encoder(cls.base.source, cls.base.inputdex, cls.base.vocab,
            checkpoint_sha256='a' * 64, feature_masks=dict(cls.base.masks, set_posterior_law=3), simulator_revision=ENGINE_MECHANICS_REVISION)
        cls.off_state = cls.base.ingest([*cls.base.public.prefix, '|turn|1'])
        cls.on_state = cls.on.ingest([*cls.base.public.prefix, '|turn|1'])
        source = cls.on.catalog.source
        # A literal prior: variant v of every species has P1 proportional to v + 1, its last variant never generated.
        cls.prior = {}
        for sid, name in enumerate(source.species_names):
            if not sid:continue
            n = len(source.variants[sid])
            row = [Fraction(v + 1) for v in range(n)]
            if n > 1:row[-1] = Fraction(0)
            total = sum(row)
            cls.prior[canonical_gen3_randbat_species_id(name)] = tuple(x / total for x in row)
        rows = {}
        cls.expected = {}
        for slot, sid in enumerate(np.asarray(cls.on_state.beliefs.species)[0, 0]):
            if not sid:continue
            name = canonical_gen3_randbat_species_id(source.species_names[sid]); variants = source.variants[sid]
            words = np.asarray(cls.on_state.beliefs.hard)[0, 0, slot]
            hard = [bool((int(words[0]) | int(words[1]) << 32) >> i & 1) for i in range(len(variants))]
            prior = cls.prior[name]
            support = [h and p > 0 for h, p in zip(hard, prior)]
            if slot == 0 or not any(support):
                # The first slot exercises the pool fallback (reason 2): a support wider than B2's hard set.
                support, reason, conflict = [True] * len(variants), 2, True
                weights = LAW.uniform(support)
                loglik = [0] * len(variants)
            else:
                reason, conflict = 0, False
                loglik = [LAW.LOG_Q[1 + (3 * v) % 16] if s else 0 for v, s in enumerate(support)]
                weights = LAW.weights(support, loglik, LAW.logp_row(prior))
            rows[name] = dict(variant_ids=[v.variant_id for v in variants], support=support, loglik=loglik,
                              conflict=conflict, reason=reason, mode='normal', weights=list(weights))
            cls.expected[slot] = rows[name]
        cls.payload = dict(schema='pokezero.set_posterior_law.rows.v1', law=3, law_sha256='l' * 64, prior_sha256='p' * 64,
                           owner='p1', game_sha256='g' * 64, rows=rows)
        cls.inputs = F.compile_law_inputs(cls.payload, cls.on.catalog, cls.on_state, owner=0, law=3, prior=cls.prior)

    def encode(self, fixture, state, post=None):
        own = E.parse_own_requests(fixture.catalog, [fixture.request(0)], owner_sides=[0])
        return E.encode(state, own, fixture.catalog, observer_sides=fixture.j.array([0], fixture.j.int32), set_posterior=post)

    def adapter(self):
        from pokezero.v5_model import V5ModelConfig
        from gpu_engine.private_team import vocabulary_binding
        source = self.base.public.source; census = C.source_variant_census(source)
        labels = C.LabelVocabulary(census['source_rows_sha256'], tuple(self.on.catalog.moves.names[1:]), census['species_variants'])
        category = np.asarray(vocabulary_binding(self.on.catalog.vocabulary), dtype='>u4').tobytes().hex()
        config = V5ModelConfig(self.on.catalog.vocabulary.size, category, labels, width=8, layers=1,
            attention_heads=2, expert_width=8, value_hidden=(8, 8))
        return V5.compile_adapter(self.on.catalog, model_config=config, law_prior=self.prior), labels

    def test_law_off_catalog_ignores_law_inputs(self):
        plain = self.encode(self.base, self.off_state)
        supplied = self.encode(self.base, self.off_state, self.inputs)
        for a, b in zip(self.base.jax.tree.leaves(plain), self.base.jax.tree.leaves(supplied)):
            np.testing.assert_array_equal(a, b)
        explicit = E.compile_encoder(self.base.source, self.base.inputdex, self.base.vocab,
            checkpoint_sha256='a' * 64, feature_masks=dict(self.base.masks, set_posterior_law=None), simulator_revision=ENGINE_MECHANICS_REVISION)
        np.testing.assert_array_equal(explicit.binding, self.base.catalog.binding)

    def test_law_catalog_requires_inputs_and_uses_the_law_support(self):
        with self.assertRaisesRegex(ValueError, 'host fold law inputs'):
            self.encode(self.on, self.on_state)
        encoded = self.encode(self.on, self.on_state, self.inputs)
        self.assertEqual(encoded.observation.admitted.tolist(), [True])
        self.assertFalse(np.array_equal(self.on.catalog.binding, self.base.catalog.binding))
        np.testing.assert_array_equal(encoded.posterior_weights, self.inputs.weights)
        np.testing.assert_array_equal(encoded.posterior_mask[0], np.asarray(self.inputs.support)[0, 0])
        for slot, row in self.expected.items():
            self.assertEqual(int(np.asarray(encoded.posterior_reason)[0, slot]), row['reason'])

    def test_law_held_column_is_written_so_the_recorded_adapter_admits_it(self):
        # JaxRecordedAdapter.encode refuses an unwritten nonzero cell: the law's HELD bit on the opponent six must be
        # marked written (it is 1 for every present opponent mon whose item is not publicly removed).
        from pokezero import showdown as reference
        observation = self.encode(self.on, self.on_state, self.inputs).observation
        col = reference.v4_numeric_index(reference.NUMERIC_ITEM_HELD)
        values = np.asarray(observation.numeric_features); written = np.asarray(observation.numeric_written)
        np.testing.assert_array_equal(values[0, 7:13, col], np.asarray(observation.attention_mask)[0, 7:13].astype(np.float32))
        self.assertTrue(bool(values[0, 7:13, col].any()))
        self.assertTrue(bool(written[0, 7:13, col].all()))
        self.assertFalse(bool(np.any(values[~written] != 0)))
        plain = self.encode(self.base, self.off_state).observation
        self.assertFalse(bool(np.any(np.asarray(plain.numeric_features)[~np.asarray(plain.numeric_written)] != 0)))

    def test_v5_tail_writes_k1_lanes_and_matches_numeric_row(self):
        encoded = self.encode(self.on, self.on_state, self.inputs)
        adapter, labels = self.adapter()
        with self.assertRaisesRegex(ValueError, 'host fold law inputs'):
            V5.append_device(encoded, self.on_state, adapter, observer_sides=self.on.j.array([0], self.on.j.int32))
        made = V5.append_law_device(encoded, self.on_state, adapter, observer_sides=self.on.j.array([0], self.on.j.int32),
                                    law_inputs=self.inputs)
        self.assertEqual(made.admitted.tolist(), [True])
        tail = np.asarray(made.numeric_features)[0, 23:]
        source = self.on.catalog.source
        for slot, row in self.expected.items():
            sid = int(np.asarray(self.on_state.beliefs.species)[0, 0, slot])
            name = canonical_gen3_randbat_species_id(source.species_names[sid])
            mask = sum(1 << i for i, s in enumerate(row['support']) if s)
            lanes = tuple(map(float, np.asarray(self.inputs.weights)[0, slot, :len(row['support'])]))
            posterior = C.PublicPosterior(labels, name, mask, LAW.p1_lanes(self.prior[name]), C.BELIEF_REASONS[row['reason']],
                                          row['conflict'], law=3, weights=lanes)
            with self.subTest(slot=slot):
                np.testing.assert_array_equal(tail[slot], np.asarray(posterior.numeric_row(), np.float32))

    def test_law_lanes_are_the_device_routine(self):
        # The lanes are engine_device_belief.law_weights on (support, K1 LOGP + loglik, ladder fallback), bitwise, and
        # within the law's float tolerance of the host fold's own lanes; nonzero exactly on the support.
        from gpu_engine import engine_device_belief as B
        source = self.on.catalog.source
        selected = np.zeros((1, 6, 64), bool); score = np.zeros((1, 6, 64), np.int32); uniform = np.zeros((1, 6), bool)
        for slot, row in self.expected.items():
            sid = int(np.asarray(self.on_state.beliefs.species)[0, 0, slot])
            logp = LAW.logp_row(self.prior[canonical_gen3_randbat_species_id(source.species_names[sid])])
            n = len(row['support'])
            selected[0, slot, :n] = row['support']
            score[0, slot, :n] = [q + l if p > 0 else l for q, l, p in
                                  zip(logp, row['loglik'], self.prior[canonical_gen3_randbat_species_id(source.species_names[sid])])]
            uniform[0, slot] = row['reason'] == 2
        expected = np.asarray(B.law_weights(self.on.j.asarray(selected), self.on.j.asarray(score), self.on.j.asarray(uniform)))
        width = np.asarray(self.inputs.weights).shape[-1]
        np.testing.assert_array_equal(np.asarray(self.inputs.weights), expected[..., :width])
        for slot, row in self.expected.items():
            lanes = np.asarray(self.inputs.weights)[0, slot, :len(row['support'])]
            self.assertEqual([bool(x > 0) for x in lanes], list(row['support']))
            np.testing.assert_allclose(lanes, np.asarray(row['weights'], np.float64), atol=1e-6, rtol=0)
        # The host fold's own float lanes are not read: changing them changes nothing.
        import json
        payload = json.loads(json.dumps(self.payload))
        for row in payload['rows'].values():row['weights'] = [0.5] * len(row['weights'])
        again = F.compile_law_inputs(payload, self.on.catalog, self.on_state, owner=0, law=3, prior=self.prior)
        np.testing.assert_array_equal(np.asarray(again.weights), np.asarray(self.inputs.weights))

    def test_law_inputs_fail_closed(self):
        import json
        with self.assertRaisesRegex(ValueError, 'catalog set_posterior_law'):
            F.compile_law_inputs(self.payload, self.on.catalog, self.on_state, owner=0, law=2, prior=self.prior)
        payload = json.loads(json.dumps(self.payload)); name = next(iter(payload['rows']))
        payload['rows'][name]['variant_ids'] = payload['rows'][name]['variant_ids'][::-1]
        if payload['rows'][name]['variant_ids'] != self.payload['rows'][name]['variant_ids']:
            with self.assertRaisesRegex(ValueError, 'variant order'):
                F.compile_law_inputs(payload, self.on.catalog, self.on_state, owner=0, law=3, prior=self.prior)
        payload = json.loads(json.dumps(self.payload)); payload['rows']['notaspecies'] = payload['rows'][name]
        with self.assertRaisesRegex(ValueError, 'foreign'):
            F.compile_law_inputs(payload, self.on.catalog, self.on_state, owner=0, law=3, prior=self.prior)
        for bad in (0.5, 2 ** 31):
            payload = json.loads(json.dumps(self.payload)); payload['rows'][name]['loglik'][0] = bad
            with self.assertRaisesRegex(ValueError, 'int32'):
                F.compile_law_inputs(payload, self.on.catalog, self.on_state, owner=0, law=3, prior=self.prior)


if __name__ == '__main__':
    unittest.main()
