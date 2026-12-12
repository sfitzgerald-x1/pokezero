"""World-side search-table pins: the bound source binding, per-pin K1 prior and team rules, the constructor's law snapshot,
the server's header and argument plumbing. The default pin must leave every identity byte for byte as before."""
import hashlib
import json
import os
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gpu_engine import device_public_worlds as plans
from gpu_engine import phase_d_protocol_world as protocol
from pokezero import search_tables as ST
from pokezero.determinization import generator_team_rules
from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
from pokezero.v5_contract import source_variant_census
from scripts import depthn_live_server as S

NEW = 'sets-24c80eef'


def raw_source(source_hash, level=80):
    universes, info = {}, {}
    for name in ('snorlax', 'articuno'):
        variant = Gen3RandbatVariant(name + '-fixture', 'authored', name, 'authored', level, ('tackle', 'protect'), 'pressure', 'leftovers')
        universes[name] = Gen3RandbatSpeciesUniverse(name, level, (variant,))
        info[name] = dict(gender='N', types=['Normal'], baseStats={k: 100 for k in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')})
    return Gen3RandbatSource(RandbatSourceMetadata('gen3randombattle', 3, None, None, None, source_hash), universes,
                             move_metadata={m: dict(type='Normal', category='Physical') for m in ('tackle', 'protect')},
                             species_metadata=info)


METADATA = dict(vocabulary=dict(species=['', 'snorlax', 'articuno'], abilities=['', 'pressure'], types=['', 'Normal'],
                                items=['', 'leftovers'], moves=['', 'tackle', 'protect']))


def bind(raw, **kw):
    return plans.compile_source(raw, METADATA, expected_source_hash=raw.metadata.source_hash,
                                expected_source_rows_sha256=source_variant_census(raw)['source_rows_sha256'], **kw)


class BindingTests(unittest.TestCase):
    def test_the_default_binding_is_unchanged_and_a_pin_joins_it(self):
        raw = raw_source('fixture-hash')
        default = bind(raw)
        self.assertEqual(bind(raw, search_tables=None).binding_sha256, default.binding_sha256)
        census = source_variant_census(raw)['source_rows_sha256']
        namespaces = {name: list(METADATA['vocabulary'][name]) for name in ('species', 'moves', 'abilities', 'items', 'types')}
        golden = hashlib.sha256(json.dumps((plans.SCHEMA, 'fixture-hash', census, namespaces), sort_keys=True,
                                           separators=(',', ':')).encode()).hexdigest()
        self.assertEqual(default.binding_sha256, golden)   # the pre-pin document, byte for byte
        pinned = bind(raw, search_tables=ST.search_table_pin(NEW).identity())
        self.assertNotEqual(pinned.binding_sha256, default.binding_sha256)

    def test_malformed_pin_identities_are_refused(self):
        raw = raw_source('fixture-hash')
        for bad in ({}, [], 'sets-24c80eef', {'name': 1}, {1: 'x'}, {'name': None}):
            with self.subTest(identity=bad), self.assertRaises(ValueError):
                bind(raw, search_tables=bad)


def fake_tables(source_hash='refreshed-hash', name=NEW):
    raw = raw_source(source_hash, level=81)
    prior = {key: (Fraction(1),) for key in raw.universes}
    return ST.WorldTables(ST.search_table_pin(name), raw, prior, str(ST.DATA / ST.PACK[NEW]['team_model'][0]))


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(protocol._WORLD_TABLES), dict(protocol._K1_PRIORS)
        protocol._WORLD_TABLES.clear()

    def tearDown(self):
        protocol._WORLD_TABLES.clear(); protocol._WORLD_TABLES.update(self.saved[0])
        protocol._K1_PRIORS.clear(); protocol._K1_PRIORS.update(self.saved[1])

    def test_registered_tables_serve_their_source_and_nothing_else(self):
        tables = fake_tables()
        protocol.register_world_tables(tables)
        bound = bind(tables.source, search_tables=tables.identity())
        self.assertIs(protocol.world_tables_for(tables.source), tables)
        self.assertIs(protocol.world_tables_for(bound), tables)
        self.assertIsNone(protocol.world_tables_for(raw_source('another-hash')))
        self.assertIsNone(protocol.world_tables_for(SimpleNamespace(original='authored')))   # test doubles without metadata
        self.assertEqual(protocol._k1_prior(tables.source), tables.k1_prior)
        new_rules, default_rules = protocol._team_rules(bound), protocol._team_rules(bind(raw_source('another-hash')))
        self.assertEqual(new_rules.sha256, ST.PACK[NEW]['team_model'][1])
        self.assertEqual(default_rules.sha256, generator_team_rules().sha256)
        self.assertEqual(protocol._team_rules(None).sha256, generator_team_rules().sha256)
        catalog = SimpleNamespace(masks=SimpleNamespace(set_posterior_law=3))
        self.assertEqual(protocol.backline_record('model', catalog, bound)['team_model_sha256'], ST.PACK[NEW]['team_model'][1])
        self.assertEqual(protocol.backline_record('model', catalog), dict(backline='capped', team_model_sha256=generator_team_rules().sha256))

    def test_registration_refuses_the_default_pin_and_a_second_table_set(self):
        with self.assertRaisesRegex(ValueError, 'default pin'):
            protocol.register_world_tables(fake_tables(name='pinned'))
        protocol.register_world_tables(fake_tables())
        protocol.register_world_tables(protocol.world_tables_for(raw_source('refreshed-hash')))   # the same object again: idempotent
        with self.assertRaisesRegex(ValueError, 'another world table set'):
            protocol.register_world_tables(fake_tables())


class ServerTests(unittest.TestCase):
    def test_header_record_and_arguments(self):
        parser = S.parser()
        self.assertEqual((parser.get_default('search_tables'), parser.get_default('search_tables_root')), ('pinned', None))
        self.assertEqual(S.search_tables_record(SimpleNamespace(search_tables='pinned')), {})
        self.assertEqual(S.search_tables_record(SimpleNamespace()), {})
        pin = ST.search_table_pin(NEW)
        record = S.search_tables_record(SimpleNamespace(search_tables=NEW))
        self.assertEqual(record, dict(search_tables=dict(pin.identity(), sha256=pin.sha256)))
        with self.assertRaises(ST.SearchTableError):
            S.search_tables_record(SimpleNamespace(search_tables='latest'))
        self.assertIn('search_tables', S.CONSTRUCTOR_ARGUMENTS)
        self.assertIn('search_tables_root', S.CONSTRUCTOR_ARGUMENTS)


ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
NEW_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')


@unittest.skipUnless(ROOT and NEW_ROOT, 'needs built checkouts of both pins (POKEZERO_SHOWDOWN_ROOT, POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class RealPinTests(unittest.TestCase):
    """Golden values on the real checkouts: the default pin reproduces the default objects exactly."""

    def test_pinned_world_tables_are_the_default_objects(self):
        from pokezero.set_posterior_tables import K1_PRIOR_SHA256, k1_prior
        from pokezero import set_posterior_law as LAW
        tables = ST.world_tables('pinned', ROOT)
        self.assertEqual(tables.source.metadata.source_hash, 'f5a5265143d423af')
        self.assertEqual(LAW.prior_sha256(tables.k1_prior), K1_PRIOR_SHA256)
        self.assertEqual(dict(tables.k1_prior), k1_prior(tables.source))
        self.assertIsNone(tables.team_model_path)

    def test_new_pin_world_tables_reproduce_their_recorded_hashes(self):
        from pokezero import set_posterior_law as LAW
        tables = ST.world_tables(NEW, NEW_ROOT)
        self.assertEqual(tables.source.metadata.source_hash, ST.search_table_pin(NEW).source_hash)
        self.assertEqual(LAW.prior_sha256(tables.k1_prior), ST.search_table_pin(NEW).k1_prior_sha256)
        self.assertEqual(generator_team_rules(tables.team_model_path).sha256, ST.PACK[NEW]['team_model'][1])
        with self.assertRaises(ST.SearchTableError):
            ST.world_tables(NEW, ROOT)   # the other pin's checkout
        with self.assertRaises(ST.SearchTableError):
            ST.world_tables('pinned', NEW_ROOT)


if __name__ == '__main__':
    unittest.main()
