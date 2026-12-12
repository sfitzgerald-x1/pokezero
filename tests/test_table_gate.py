"""The table byte-identity gate's nightly subset: the encoder alone, over a stored fixture of recorded decision states.

tests/test_table_gate_full.py replays whole games through the public engine step, which a hosted runner cannot compile;
it also writes and checks this fixture (tests/fixtures/table_gate/states.npz): the engine states and public tracker
carries of eight recorded games at a few steps. Here the fixture is encoded without the engine step, so the tables
covered are the ones the encoder, the calculator and the actor read (the belief fold's tables are covered by the full
gate only). Bundle A comes from the unchanged production preparation (gpu_engine/table_gate_world.py).

- the fixture is the pinned games: its identity matches the bank and games rebuilt from the pinned generator;
- independent oracles: the gate's rows equal the production encoder called directly on the stored carries, and their
  digest equals the one pinned when the fixture was written;
- the self-gate (bundle A against an independently compiled bundle) is 0 differing bytes in every channel;
- the gate can fail: one K1 prior lane, one species pool-mask bit, one calculator class-table entry and one category
  vocabulary row, each changed in bundle B only, each give differing bytes in the channel that reads it;
- the full-gate rule (table_gate.FULL_GATE_*): its files exist and each listed fold-table field is a belief-table field
  that a listed step file reads.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

from _showdown_root import requires_showdown
from gpu_engine.table_gate_world import World, _emit

FIXTURE = Path(__file__).parent / 'fixtures' / 'table_gate' / 'states.npz'
# sha256 of bundle A's encoder outputs on the fixture (table_gate.digest) on CPU, recorded once from the committed fixture.
PINNED_OBSERVATION_SHA256 = 'fb3934a832439b7f4c046614e219d13695c866710622f6ac6a929f6d8dfac6fc'


@requires_showdown('the fixture is bound to the pinned generator\'s teams and tables')
class TableGateTests(World, unittest.TestCase):
    _cache = {}

    @classmethod
    def setUpClass(cls):
        cls.build()
        cls.snap, cls.stored_identity = cls.gate.load_snapshot(FIXTURE, *cls.templates())

    @classmethod
    def tearDownClass(cls):
        cls.cleanup()

    @classmethod
    def encoded(cls, name, bundle, *, full):
        key = ('encoded', name, full)
        if key not in cls._cache:
            options = dict(params=cls.params(), config=cls.config()) if full else {}
            cls._cache[key] = cls.gate.encode_snapshot(cls.snap, cls.engine_tables, bundle, **options)
        return cls._cache[key]

    def gate_against_a(self, name, bundle_b, *, full):
        a = self.encoded('a', self.full_bundle_a() if full else self.bundle_a, full=full)
        b = self.gate.encode_snapshot(self.snap, self.engine_tables, bundle_b,
                                      **(dict(params=self.params(), config=self.config()) if full else {}))
        report = self.gate.compare(a, b)
        _emit('fixture:' + name, report)
        return report

    def test_full_gate_rule_names_real_files_and_fields_the_step_reads(self):
        from gpu_engine import engine_device_belief
        root = Path(__file__).resolve().parents[1]
        g = self.gate
        for path in g.FULL_GATE_STEP_FILES + g.FULL_GATE_SOURCE_FILES:
            self.assertTrue((root / path).is_file(), path)
        step = '\n'.join((root / p).read_text() for p in g.FULL_GATE_STEP_FILES if p.endswith('.py'))
        for name in g.FOLD_TABLE_FIELDS:
            self.assertIn(name, engine_device_belief.Tables._fields)
            read = ('.' + name) in step or f"'{name}'" in step or (name.endswith('_mask') and "+'_mask'" in step)
            self.assertTrue(read, name)
        self.assertEqual(g.full_gate_required(['README.md', 'gpu_engine/engine_device_law.py', 'tests/test_table_gate.py',
                                               'src/pokezero/set_posterior_tables.py']),
                         ['gpu_engine/engine_device_law.py', 'src/pokezero/set_posterior_tables.py'])
        self.assertEqual(g.full_gate_required(['gpu_engine/v5_model.py', 'src/pokezero/v5_calc.py']), [])

    def test_mutation_table_sites_are_unique(self):
        from gpu_engine import table_gate_mutations as mutations
        for m in mutations.MUTATIONS:
            if m.get('file'):
                self.assertGreater(mutations.site_line(m), 0)
            for test in m['tests']:
                self.assertTrue(callable(getattr(TableGateTests, test.rsplit('.', 1)[1], None)), test)
            self.assertTrue(set(m['expect']) <= set(m['tests']))

    def test_fixture_is_the_pinned_games(self):
        self.assertEqual(self.mismatches(self.stored_identity), [])
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:header', metadata_equal=self.stored_identity['metadata_sha256']
                                              == self.identity()['metadata_sha256'], header=self.stored_identity),
                                         sort_keys=True), file=sys.stderr, flush=True)
        self.assertEqual(self.stored_identity['provenance']['tables']['observation_tables_sha256'],
                         self.gate._digest(self.bundle_a.observation))
        encoded = self.encoded('a', self.bundle_a, full=False)
        self.assertGreaterEqual(encoded.states, 60)
        rows = {hashlib.sha256(encoded.observation['numeric_features'][n].tobytes()
                               + encoded.observation['categorical_ids'][n].tobytes()).hexdigest() for n in range(encoded.states)}
        self.assertGreaterEqual(len(rows), int(0.9 * encoded.states))
        self.assertGreater(encoded.census['belief_tokens_known'], 0)

    def test_oracles_direct_encoder_and_pinned_digest(self):
        import jax
        import jax.numpy as j
        from gpu_engine import benchmark_device_selfplay as sampling, engine_device_observation as encoder
        from gpu_engine import engine_device_trackers as trackers, transition
        tables, table = self.prepared.observation_tables, self.engine_tables

        @jax.jit
        def observe(state, public):
            b = state.hp.shape[0]
            masks = transition.action_mask(state, table)
            return sampling.request_seats(state), [encoder.encode(state, trackers.readout(public, j.full(b, s, j.int32)), tables,
                                                                  observer_sides=j.full(b, s, j.int32),
                                                                  legal_action_mask=masks[:, s]) for s in range(2)]
        encoded = self.encoded('a', self.bundle_a, full=False)
        fields = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask', 'switch_targets', 'error')
        seen = {f: [] for f in fields}
        for state, public in zip(self.snap.states, self.snap.publics):
            asked, views = observe(jax.tree.map(j.asarray, state), jax.tree.map(j.asarray, public))
            for row, seat in np.argwhere(np.asarray(asked)):
                for f in fields:
                    seen[f].append(np.asarray(getattr(views[seat], f))[row])
        for f in fields:
            self.assertEqual(np.stack(seen[f]).tobytes(), np.ascontiguousarray(encoded.observation[f]).tobytes(), f)
        found = self.gate.digest(encoded)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:digest', observation_sha256=found)), file=sys.stderr, flush=True)
        self.assertEqual(found, PINNED_OBSERVATION_SHA256)

    def test_self_gate_is_byte_identical_in_every_channel(self):
        from gpu_engine import engine_device_observation as encoder
        again = self.gate.Bundle(encoder.compile_tables(self.metadata, catalog=self.catalog), self.calc_tables())
        report = self.gate_against_a('self', again, full=True)
        self.assertEqual(set(report.channels), {'categorical_ids', 'numeric_features', 'structure', 'calc_features',
                                                'policy_logits', 'value', 'value_logits'})
        n = report.states
        expected = dict(categorical_ids=n * 29 * 41 * 4, numeric_features=n * 29 * 132 * 4, policy_logits=n * 9 * 4, value=n * 4,
                        value_logits=n * self.config().value_bins * 4)
        for channel, size in expected.items():
            self.assertEqual(report.channels[channel]['bytes'], size, channel)
        self.assertGreater(report.channels['calc_features']['bytes'], 0)
        self.assertEqual(set(report.channels), {'categorical_ids', 'numeric_features', 'structure', 'calc_features',
                                                'policy_logits', 'value', 'value_logits'})
        for channel, c in report.channels.items():
            self.assertEqual(c['differing_bytes'], 0, channel)
        self.assertTrue(report.identical)

    def test_fail_one_k1_prior_lane(self):
        belief = self.bundle_a.observation.belief
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        sid = int(np.asarray(belief.source_species)[lead])
        p1 = np.array(belief.law_p1)
        lane = int(np.argmax(p1[sid]))
        p1[sid, lane] *= np.float32(0.5)
        bundle = self.gate.Bundle(self.bundle_a.observation._replace(belief=belief._replace(law_p1=self.j.asarray(p1))))
        report = self.gate_against_a('k1_prior_lane', bundle, full=False)
        self.assertGreater(report.channels['numeric_features']['differing_bytes'], 0)
        self.assertEqual(report.channels['categorical_ids']['differing_bytes'], 0)

    def test_fail_one_species_pool_mask_bit(self):
        """One bit of the species pool mask (the belief tables' species_initial_mask) for the true set of game 0's
        second-seat lead: the encoder's support and its uncertainty denominator read it."""
        belief = self.bundle_a.observation.belief
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        variant = self.true_variant(0, 1, 0)
        mask = np.array(belief.species_initial_mask)
        bit = np.uint32(1 << (variant % 32))
        self.assertTrue(mask[lead, variant // 32] & bit)
        mask[lead, variant // 32] &= ~bit
        bundle = self.gate.Bundle(self.bundle_a.observation._replace(belief=belief._replace(species_initial_mask=self.j.asarray(mask))))
        report = self.gate_against_a('pool_mask_bit', bundle, full=False)
        self.assertGreater(report.channels['numeric_features']['differing_bytes'], 0)

    def test_fail_one_calculator_class_table_entry(self):
        from pokezero.randbat import canonical_gen3_randbat_species_id
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        name = canonical_gen3_randbat_species_id(self.metadata['vocabulary']['species'][lead])
        s = sorted(self.k1()['species']).index(name) + 1
        calc = {k: np.array(v, copy=True) for k, v in self.full_bundle_a().calc.items()}
        d = int(calc['k.var_def'][s, self.true_variant(0, 1, 0)])
        self.assertGreaterEqual(d, 0)
        calc['k.def_max_hp'][s, d] += 37
        report = self.gate_against_a('calc_class_entry', self.bundle_a._replace(calc=calc), full=True)
        self.assertIn('calc_features', report.channels)
        self.assertGreater(report.channels['calc_features']['differing_bytes'], 0)
        for channel in ('categorical_ids', 'numeric_features', 'structure'):
            self.assertEqual(report.channels[channel]['differing_bytes'], 0, channel)

    def test_fail_one_category_vocabulary_row_and_the_actor_sees_it(self):
        observation = self.bundle_a.observation
        own, foe = (int(np.asarray(self.initial.species)[0, side, 0]) for side in (0, 1))
        rows = np.array(observation.species)
        other = foe if rows[foe] != rows[own] else next(i for i in range(1, len(rows)) if rows[i] and rows[i] != rows[own])
        rows[own] = rows[other]
        bundle = self.full_bundle_a()._replace(observation=observation._replace(species=self.j.asarray(rows)))
        report = self.gate_against_a('category_row', bundle, full=True)
        self.assertTrue({'policy_logits', 'value'} <= set(report.channels), sorted(report.channels))
        self.assertGreater(report.channels['categorical_ids']['differing_bytes'], 0)
        self.assertGreater(report.channels['policy_logits']['differing_bytes'], 0)
        self.assertGreater(report.channels['value']['differing_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
