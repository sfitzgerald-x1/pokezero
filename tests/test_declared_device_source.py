"""A declared set source's device admission (gpu_engine.declared_device_source): the law prior and the compiled source
tables that device tables and constructor labels are built from are bound to the lineage record, and every diagnostic
override is refused. Each refusal is fired through the real caller that consumes the value. The undeclared path is
shown unchanged.

The lineage record here is synthetic and is patched into the registry (set_source.LINEAGES) only for the test. It is the
record of a small literal source, so its census, payload and prior digests are real digests of real content."""
from collections import namedtuple
from dataclasses import replace
from fractions import Fraction
import contextlib
import importlib.util
import os
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from pokezero import set_source
from pokezero.set_source import SetSourceError, SetSourceLineage

HAS_JAX = importlib.util.find_spec('jax') is not None
DEC = 'sets-24c80eef'
HASH = 'ab12cd34ef56ab78'   # the literal source's hash: declared only while the synthetic record is patched in
OTHER = 'cd34ef56ab78ab12'  # an undeclared hash
MOVES = ('bodyslam', 'rest', 'sleeptalk', 'curse')
PRIOR = {'snorlax': (Fraction(1, 4), Fraction(3, 4)), 'gengar': (Fraction(1),)}
LawTables = namedtuple('LawTables', 'law law_valid law_logp law_p1 law_count')


def _source(source_hash=HASH, *, item='Choice Band'):
    from pokezero.randbat import (Gen3RandbatSource, Gen3RandbatSpeciesUniverse as U, Gen3RandbatVariant as V,
                                  RandbatSourceMetadata)
    universes = {
        'snorlax': U('Snorlax', 80, (V('snorlax-1', 's1', 'Snorlax', 'r', 80, MOVES, 'Thick Fat', 'Leftovers'),
                                     V('snorlax-2', 's2', 'Snorlax', 'r', 80, ('bodyslam', 'earthquake', 'selfdestruct',
                                                                               'shadowball'), 'Immunity', item))),
        'gengar': U('Gengar', 80, (V('gengar-1', 'g1', 'Gengar', 'r', 80, ('thunderbolt', 'icepunch', 'firepunch',
                                                                            'explosion'), 'Levitate', 'Leftovers'),)),
    }
    return Gen3RandbatSource(RandbatSourceMetadata('gen3randombattle', 3, None, None, None, source_hash), universes)


def _record(source):
    from pokezero import set_posterior_law as LAW, v5_contract as contract
    return SetSourceLineage(
        lineage='unit-1', pin=DEC, pin_sha256='1' * 64, source_hash=HASH,
        source_rows_sha256=contract.source_variant_census(source)['source_rows_sha256'],
        source_payload_sha256=set_source.source_payload_sha256(source), k1_prior_sha256=LAW.prior_sha256(PRIOR),
        k1_tables_sha256='5' * 64, category_vocabulary_sha256='6' * 64, category_vocabulary_binding='7' * 64,
        category_vocab_size=917, label_vocabulary_sha256='8' * 64)


class _NoDexCache(dict):
    """dex._DEX_CACHE replaced while a declared consumer runs: any read fails the test."""
    def _read(self, *args, **kwargs):
        raise AssertionError('a declared device consumer read the path-keyed dex cache')
    get = __getitem__ = __contains__ = setdefault = _read


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeclaredDeviceSourceTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import device_set_posterior, engine_device_belief, public_belief
        from pokezero import dex, recorded_encoder_runner
        self.source = _source()
        self.changed = _source(item='Leftovers')   # the lineage's hash, one changed variant (Snorlax's second)
        self.compiled = public_belief.compile_source(self.source)
        self.compiled_changed = public_belief.compile_source(self.changed)
        self.record = _record(self.source)
        patches = [mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: self.record})),
                   mock.patch.dict(device_set_posterior._SOURCES, clear=True),
                   mock.patch.dict(engine_device_belief._LAW_PRIORS, clear=True),
                   mock.patch.dict(recorded_encoder_runner._K1_PRIORS, clear=True),
                   mock.patch.object(dex, '_DEX_CACHE', _NoDexCache()),
                   mock.patch.object(dex, 'load_showdown_dex_cached',
                                     side_effect=AssertionError('a declared consumer read the cached dex'))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    @contextlib.contextmanager
    def refused(self, pattern):
        """The body must be refused BY NAME (a SetSourceError matching pattern). Any other exception, or none, fails
        the test by assertion: a refusal that is removed shows as a failure, not as an unrelated error downstream."""
        try:
            yield
        except SetSourceError as error:
            self.assertRegex(str(error), pattern)
        except Exception as error:   # noqa: BLE001 - anything else is not the named refusal
            self.fail(f'not refused by name: {type(error).__name__}: {error}')
        else:
            self.fail('admitted: no refusal')

    def k1(self):
        """The checked K1 path (set_posterior_tables.k1_prior), standing in for the pinned table over this literal
        source: it returns a fresh copy of the lineage prior, as the real path does for the real source."""
        return mock.patch('pokezero.set_posterior_tables.k1_prior', side_effect=lambda source, **_: dict(PRIOR))

    def undeclared(self):
        return mock.patch.object(set_source, 'LINEAGES', MappingProxyType({}))

    # ------------------------------------------------------------------ (1) the device law tables' prior and rows

    def law(self, compiled, **kwargs):
        from gpu_engine import engine_device_belief as b
        return b.enable_law(LawTables(None, None, None, None, None), 3, source_tables=compiled, **kwargs)

    def test_a_registered_law_prior_is_refused_for_a_declared_source(self):
        from gpu_engine import engine_device_belief as b
        b.register_law_prior(HASH, dict(PRIOR))
        with self.k1(), self.refused("'sets-24c80eef': device law tables: a caller-supplied law prior"):
            self.law(self.compiled)

    def test_an_explicit_law_prior_is_refused_for_a_declared_source(self):
        with self.k1(), self.refused("'sets-24c80eef': device law tables: a caller-supplied law prior"):
            self.law(self.compiled, prior=dict(PRIOR))

    def test_same_hash_changed_variant_tables_are_refused_by_the_device_law_tables(self):
        with self.k1(), self.refused("device law tables: the compiled source tables carry the "
                                                               "lineage's hash but not its variant rows"):
            self.law(self.compiled_changed)

    def test_reordered_species_ids_are_refused_by_the_device_law_tables(self):
        swapped = replace(self.compiled, species_ids=MappingProxyType({'snorlax': 2, 'gengar': 1}))
        with self.k1(), self.refused('map a species to another row than its own'):
            self.law(swapped)

    def test_the_declared_device_law_tables_are_the_pinned_prior_and_the_undeclared_ones_unchanged(self):
        with self.k1() as k1:
            declared = self.law(self.compiled, source=self.source)
        self.assertEqual(k1.call_count, 1)
        with self.undeclared():
            undeclared = self.law(self.compiled, prior=dict(PRIOR))
            from gpu_engine import engine_device_belief as b
            b.register_law_prior(HASH, dict(PRIOR))
            registered = self.law(self.compiled)
        for name in ('law_valid', 'law_logp', 'law_p1', 'law_count'):
            np.testing.assert_array_equal(np.asarray(getattr(declared, name)), np.asarray(getattr(undeclared, name)))
            np.testing.assert_array_equal(np.asarray(getattr(declared, name)), np.asarray(getattr(registered, name)))

    # ------------------------------------------------------------------ (1) v5 observation law lanes (compile_adapter)

    def adapter(self, compiled, *, labels_from=None, **kwargs):
        from gpu_engine import v5_observation as V5
        from pokezero import v5_contract as contract
        from pokezero.v5_model import V5ModelConfig
        census = contract.source_variant_census(labels_from or self.source)
        labels = contract.LabelVocabulary(census['source_rows_sha256'], ('tackle',), census['species_variants'])
        config = V5ModelConfig(4, '0' * 64, labels, width=8, layers=1, attention_heads=2, expert_width=8,
                               value_hidden=(8, 8))
        class Catalog:   # the retained catalog's fields compile_adapter reads (its own check is patched out)
            pass
        catalog = Catalog()
        catalog.vocabulary = NS(size=4); catalog.source = compiled; catalog.masks = NS(set_posterior_law=3)
        catalog.binding = np.zeros(8, np.uint32)
        with (mock.patch.object(V5.v4_encoder, 'check_catalog'),
              mock.patch.object(V5, 'vocabulary_binding', return_value=np.zeros(8, np.uint32))):
            return V5.compile_adapter(catalog, model_config=config, **kwargs), catalog

    def test_a_law_prior_is_refused_by_compile_adapter_for_a_declared_source(self):
        with self.k1(), self.refused("v5 observation law lanes: a caller-supplied law prior"):
            self.adapter(self.compiled, law_prior=dict(PRIOR))

    def test_same_hash_changed_variant_tables_are_refused_by_compile_adapter_under_a_matching_config(self):
        # the caller's model config is built from the changed rows, so compile_adapter's own label check passes
        with self.k1(), self.refused("v5 observation law lanes: the compiled source tables carry "
                                                               "the lineage's hash but not its variant rows"):
            self.adapter(self.compiled_changed, labels_from=self.changed)

    def test_a_changed_bound_source_is_refused_by_compile_adapter(self):
        from gpu_engine import device_set_posterior
        device_set_posterior.register_source(self.changed)
        with self.k1(), self.refused('the set-posterior bound source: the resolved source '
                                                               "carries the lineage's hash but not its content"):
            self.adapter(self.compiled)

    def test_compile_adapter_admits_the_declared_source_with_its_pinned_prior_and_is_unchanged_undeclared(self):
        from gpu_engine import device_set_posterior
        device_set_posterior.register_source(self.source)
        with self.k1():
            (declared, _) = self.adapter(self.compiled)
        with self.undeclared():
            (undeclared, _) = self.adapter(self.compiled, law_prior=dict(PRIOR))
        np.testing.assert_array_equal(np.asarray(declared.tables.law_prior), np.asarray(undeclared.tables.law_prior))
        np.testing.assert_array_equal(np.asarray(declared.tables.law_counts), np.asarray(undeclared.tables.law_counts))

    # ------------------------------------------------------------------ (1) the source bound_source resolves

    def test_bound_source_refuses_same_hash_other_content_by_every_route(self):
        from gpu_engine import device_set_posterior as P
        from pokezero import randbat
        with self.refused("the set-posterior bound source: the resolved source carries"):
            P.bound_source(HASH, self.changed)                       # explicit
        P.register_source(self.source); P.register_source(self.changed)   # the last registration wins
        with self.refused("the set-posterior bound source: the resolved source carries"):
            P.bound_source(HASH)
        P._SOURCES.clear()
        with mock.patch.dict(randbat._SOURCE_CACHE, {('unit',): self.changed}):   # randbat's process cache
            with self.refused("the set-posterior bound source: the resolved source carries"):
                P.bound_source(HASH)
        P.register_source(self.source)
        self.assertIs(P.bound_source(HASH), self.source)

    def test_bound_source_refuses_a_resolved_source_of_another_type(self):
        from gpu_engine import device_set_posterior as P
        with self.refused('the resolved source is a SimpleNamespace, not a Gen3RandbatSource'):
            P.bound_source(HASH, NS(metadata=NS(source_hash=HASH)))

    def test_bound_source_is_unchanged_for_an_undeclared_source(self):
        from gpu_engine import device_set_posterior as P
        with self.undeclared():
            self.assertIs(P.bound_source(HASH, self.changed), self.changed)

    def test_the_law_strike_refuses_a_changed_bound_source_and_changed_producer_tables(self):
        from gpu_engine import engine_device_belief as b
        catalog = NS(source=self.compiled, dex=None)
        with self.refused('the set-posterior bound source: the resolved source carries'):
            b.compile_law_strike({}, catalog, source=self.changed)
        with self.refused('the set-posterior producer tables: the compiled source tables carry '
                                                    "the lineage's hash but not its variant rows"):
            b.compile_law_strike({}, NS(source=self.compiled_changed, dex=None), source=self.source)

    # ------------------------------------------------------------------ (2) the compiled source of constructor labels

    def construct(self, source, compiled, census=None):
        """RuntimeBackend._construct, the caller of v5_device_rollout.constructor_truth, over one fixed team of six
        Snorlax on the lineage's first variant. Returns the constructor truth handed to the rollout."""
        from gpu_engine import v5_device_backend as backend, v5_device_rollout as rollout
        from pokezero import v5_contract as contract
        arrays = dict(species=np.ones((1, 6), np.int32), level=np.full((1, 6), 80, np.int32),
                      moves=np.tile(np.arange(1, 5, dtype=np.int32), (1, 6, 1)), ability=np.ones((1, 6), np.int32),
                      item=np.ones((1, 6), np.int32), hidden_power_type=np.zeros((1, 6), np.int32))
        vocabulary = dict(species=['', 'Snorlax'], moves=['', *MOVES], abilities=['', 'Thick Fat'], items=['', 'Leftovers'],
                          types=[''])
        pool = NS(arrays=arrays, metadata=lambda: dict(vocabulary=vocabulary))
        rows = contract.source_variant_census(self.source)
        if census is not None:
            rows = dict(rows, source_rows_sha256=census)
        labels = contract.LabelVocabulary(rows['source_rows_sha256'], MOVES, rows['species_variants'])
        indices = np.zeros((1, 2), np.int32)
        raw = NS(hp=np.zeros(1), gender=np.zeros((1, 2, 6), np.int32), **{
            name: arrays[key][indices] for name, key in (('species', 'species'), ('level', 'level'), ('moves', 'moves'),
            ('base_ability', 'ability'), ('item', 'item'), ('hidden_power_type', 'hidden_power_type'))})
        runtime = NS(pool=pool, material_address=None, gender_policy=None, measure_runtime=False,
                     prepared=NS(source=source, catalog=NS(source=compiled)), _plan=NS(model=NS(label_vocabulary=labels)),
                     initialize=lambda state: state)
        batch = NS(games=[NS(team_indices=(0, 0), stream_id=1)], constructor_seed=1, gender_seed=None)
        with (mock.patch.object(rollout.contract, 'source_variant_census', return_value=rows),
              mock.patch.object(backend.transition, 'state_from_pool', return_value=raw),
              mock.patch('gpu_engine.engine_request_source._gender', side_effect=lambda raw, *_: raw),
              mock.patch.object(rollout, 'initialize', side_effect=lambda state, streams, *, truth: truth)):
            return backend.RuntimeBackend._construct(runtime, batch)

    def test_same_hash_changed_variant_constructor_label_source_is_refused(self):
        with self.refused("'sets-24c80eef': constructor labels: the compiled source tables carry "
                                                    "the lineage's hash but not its variant rows"):
            self.construct(self.source, self.compiled_changed)

    def test_compiled_tables_of_a_subclass_are_refused_by_the_device_law_tables(self):
        from gpu_engine import public_belief
        class Forged(public_belief.SourceTables):
            pass
        forged = Forged(*(getattr(self.compiled, f) for f in
                          ('source_hash', 'species_names', 'species_ids', 'predicate_ids', 'variants', 'device')))
        with self.k1(), self.refused('device law tables: the compiled source tables are a Forged'):
            self.law(forged)

    def test_a_constructor_label_variant_of_another_type_is_refused(self):
        class Variant(type(self.source.universes['snorlax'].variants[0])):
            pass
        rows = list(self.compiled.variants)
        rows[1] = tuple(Variant(**vars(v)) for v in rows[1])
        with self.refused('not an exact Gen3RandbatVariant'):
            self.construct(self.source, replace(self.compiled, variants=tuple(rows)))

    def test_a_same_hash_original_source_whose_census_is_not_the_lineages_is_refused(self):
        other = 'f' * 64   # an original source (and a label vocabulary built from it) with other variant rows
        with self.refused("'sets-24c80eef': constructor labels: the original source's census is "
                                                    "not the lineage's"):
            self.construct(self.source, self.compiled, census=other)

    def test_constructor_labels_of_the_declared_source_are_admitted_and_unchanged_undeclared(self):
        declared = self.construct(self.source, self.compiled)
        self.assertTrue(bool(np.asarray(declared.known).all()))
        with self.undeclared():
            undeclared = self.construct(self.source, self.compiled)
            changed = self.construct(self.source, self.compiled_changed)   # undeclared: not checked, as before
        for name in ('probabilities', 'species', 'known'):
            np.testing.assert_array_equal(np.asarray(getattr(declared, name)), np.asarray(getattr(undeclared, name)))
            np.testing.assert_array_equal(np.asarray(getattr(declared, name)), np.asarray(getattr(changed, name)))

    def test_constructor_truth_refuses_hostile_source_hash_sentinels_before_comparing(self):
        class _Sentinel:
            def __eq__(self, other):
                raise RuntimeError('compared')
            def __ne__(self, other):
                raise RuntimeError('compared')
        bad_compiled = replace(self.compiled, source_hash=_Sentinel())
        bad_source = replace(self.source, metadata=replace(self.source.metadata, source_hash=_Sentinel()))
        for label, source, compiled in (('compiled_source.source_hash', self.source, bad_compiled),
                                        ('source.metadata.source_hash', bad_source, self.compiled)):
            with self.subTest(case=label):
                try:
                    self.construct(source, compiled)
                except Exception as error:   # the module's own refusal, never a sentinel's comparison
                    caught = error
                else:
                    caught = None
                self.assertIsInstance(caught, ValueError, f'not refused by name: {caught!r}')
                self.assertIn('same original compiled constructor-label source required', str(caught))

    # ------------------------------------------------------------------ (1) the recorded encoder's wire-fold prior

    def fold(self, law_prior=None):
        from pokezero import recorded_encoder_runner as R
        from pokezero.live_protocol_actor import ActorContract
        adapter = NS(catalog=NS(source=self.compiled, dex=None, masks=NS(set_posterior_law=3)), law_prior=law_prior,
                     _law_folds={}, simulator_revision=ActorContract.champion().showdown_revision)   # as every adapter has
        with mock.patch('pokezero.set_posterior_law_fold.HostFold', side_effect=lambda **kw: kw):
            return R.JaxRecordedAdapter.law_fold(adapter, 0)

    def test_a_law_prior_is_refused_by_the_recorded_host_fold_for_a_declared_source(self):
        from gpu_engine import device_set_posterior
        device_set_posterior.register_source(self.source)
        with self.k1(), self.refused('recorded encoder host fold: a caller-supplied law prior'):
            self.fold(law_prior=dict(PRIOR))

    def test_a_substituted_cached_k1_prior_is_refused_by_the_recorded_host_fold(self):
        from gpu_engine import device_set_posterior
        from pokezero import recorded_encoder_runner as R, set_posterior_tables as T
        device_set_posterior.register_source(self.source)
        R._K1_PRIORS[(HASH, T.k1_prior)] = {'snorlax': (Fraction(3, 4), Fraction(1, 4)), 'gengar': (Fraction(1),)}
        with self.refused("recorded encoder K1 prior: the held law prior is not the lineage's"):
            self.fold()
        class Lying(Fraction):
            pass
        R._K1_PRIORS[(HASH, T.k1_prior)] = {key: tuple(Lying(p) for p in row) for key, row in PRIOR.items()}
        with self.refused('recorded encoder K1 prior: the held law prior is not an exact table'):
            self.fold()

    def test_the_recorded_k1_prior_rechecks_the_source_content_on_every_use(self):
        from pokezero import recorded_encoder_runner as R
        with self.k1():
            self.assertEqual(R._k1_prior(self.source), PRIOR)
            with self.refused("recorded encoder K1 prior: the resolved source carries the "
                                                        "lineage's hash but not its content"):
                R._k1_prior(self.changed)   # the cache already holds this hash's prior

    def test_the_recorded_host_fold_admits_the_pinned_prior_and_is_unchanged_undeclared(self):
        from gpu_engine import device_set_posterior
        device_set_posterior.register_source(self.source)
        with self.k1():
            self.assertEqual(self.fold()['prior'], PRIOR)
        with self.undeclared():
            literal = {'snorlax': (Fraction(1, 2), Fraction(1, 2)), 'gengar': (Fraction(1),)}
            self.assertIs(self.fold(law_prior=literal)['prior'], literal)

    # ------------------------------------------------------------------ (1) device public worlds

    def worlds(self, **kwargs):
        from gpu_engine import device_public_worlds as W
        from pokezero import v5_contract as contract
        vocabulary = dict(species=['', 'Snorlax', 'Gengar'], moves=['', 'bodyslam'], abilities=['', 'Levitate'],
                          items=['', 'Leftovers'], types=['', 'Normal'])
        return W.compile_source(self.source, dict(vocabulary=vocabulary), expected_source_hash=HASH,
                                expected_source_rows_sha256=contract.source_variant_census(self.source)['source_rows_sha256'],
                                set_posterior_law=3, **kwargs)

    def test_a_law_prior_is_refused_by_device_public_worlds_for_a_declared_source(self):
        with self.k1(), self.refused('device public worlds: a caller-supplied law prior'):
            self.worlds(law_prior=dict(PRIOR))

    def test_device_public_worlds_draws_the_pinned_prior_and_is_unchanged_undeclared(self):
        with self.k1():
            declared = self.worlds()
        with self.undeclared():
            undeclared = self.worlds(law_prior=dict(PRIOR))
        self.assertEqual(declared.law, undeclared.law)


DECEMBER_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')


@unittest.skipUnless(HAS_JAX and DECEMBER_ROOT, 'needs JAX and a built 24c80eef checkout (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class RealDecemberSourceTests(unittest.TestCase):
    """The December source on real data: its device law tables and the recorded wire fold's prior are the lineage's K1
    prior, and the April default prior refuses for it."""

    refused = DeclaredDeviceSourceTests.refused   # the same by-name refusal witness

    @classmethod
    def setUpClass(cls):
        from gpu_engine import public_belief
        cls.record = set_source.LINEAGES[DEC]
        cls.source = set_source.load_source(DEC, DECEMBER_ROOT)   # content-verified, loaded fresh
        cls.compiled = public_belief.compile_source(cls.source)

    def test_the_device_law_tables_and_the_wire_fold_prior_are_the_lineages_k1_prior(self):
        from gpu_engine import device_set_posterior, engine_device_belief as b
        from pokezero import recorded_encoder_runner as R, set_posterior_law as LAW, set_posterior_tables as T
        self.assertEqual(self.source.metadata.source_hash, self.record.source_hash)
        prior = T.k1_prior(self.source)
        self.assertEqual(LAW.prior_sha256(prior), self.record.k1_prior_sha256)
        with mock.patch.dict(R._K1_PRIORS, clear=True):
            self.assertEqual(LAW.prior_sha256(R._k1_prior(self.source)), self.record.k1_prior_sha256)
        with mock.patch.dict(device_set_posterior._SOURCES, clear=True):
            declared = b.law_source_tables(self.compiled, source=self.source)
            with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({})):   # the same prior handed in directly
                expected = b.law_source_tables(self.compiled, prior=prior)
            with self.refused('a caller-supplied law prior'):
                b.law_source_tables(self.compiled, prior=prior)
        for got, want in zip(declared, expected):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_the_april_default_prior_refuses_for_the_december_source(self):
        from pokezero import set_posterior_tables as T
        from pokezero.generator_weights import load_generator_weights
        with self.assertRaises(ValueError):
            T.k1_prior(self.source, table=load_generator_weights(self.source), contexts=T.load_p1_contexts(),
                       expected_sha256=T.K1_PRIOR_SHA256)


class RegistryAgreementTests(unittest.TestCase):
    def test_every_declared_pin_is_a_known_search_table_pin_with_the_same_k1_prior(self):
        """phase_d_protocol_world._k1_prior serves a known non-default hash only from its verified search-table pin
        (search_world_source.bind checks the prior against search_tables). That is the lineage's prior only while the
        two registries agree, which this test pins."""
        from pokezero import search_tables as ST
        for name in set_source.LINEAGES:
            record = set_source.LINEAGES[name]
            pin = ST.SEARCH_TABLE_PINS[name]
            self.assertEqual((pin.source_hash, pin.k1_prior_sha256), (record.source_hash, record.k1_prior_sha256))
            self.assertNotEqual(name, ST.DEFAULT_SEARCH_TABLES)


if __name__ == '__main__':
    unittest.main()
