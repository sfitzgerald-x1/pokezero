"""World-side search-table pins: identity only. The bound source binding, the world-table registry, the law snapshot, origin
receipts, joint generation, the live proxy's backend identity and the server's start-up refusal. Only the default pin is
served; every default identity must be byte for byte what it was before pins existed."""
import hashlib
import json
import os
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from gpu_engine import device_public_worlds as plans
from gpu_engine import phase_d_protocol_constructor as pc
from gpu_engine import phase_d_protocol_world as protocol
from pokezero import search_tables as ST
from pokezero.determinization import generator_team_rules
from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
from pokezero.v5_contract import source_variant_census
from scripts import depthn_live_proxy as proxy
from scripts import depthn_live_server as S

NEW = 'sets-24c80eef'
PIN = ST.search_table_pin(NEW)
DEFAULT = ST.search_table_pin('pinned')
# The production bound-source binding of the default pin: the pinned checkout's source and the engine metadata namespaces
# (identical to those the checkout's own team generator emits), recorded from the served metadata, never recomputed here.
DEFAULT_BINDING_SHA256 = '29e206765401268a0bb86a32714de8602e9cd22fa996d7fa2adcbf6444ddcff7'
DEFAULT_ROWS_SHA256 = '01f51bc38812474a95169b3614605272f06426f1a93edc4e04bc0f3f078ec035'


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


def tables(source_hash=PIN.source_hash, pin=PIN, path=None):
    raw = raw_source(source_hash, level=81)
    return ST.WorldTables(pin, raw, {key: (Fraction(1),) for key in raw.universes},
                          path or str(ST.DATA / ST.PACK[NEW]['team_model'][0]))


def consistent(t):
    """_tables_identity for a fixture whose prior is not the pin's (the real K1 check is exercised separately)."""
    return (t.pin.sha256, t.source.metadata.source_hash, t.pin.k1_prior_sha256, t.team_model_path)


class Registry(unittest.TestCase):
    def setUp(self):
        self.saved = dict(protocol._WORLD_TABLES), dict(protocol._K1_PRIORS), dict(protocol._GENERATOR_WEIGHTS)
        for cache in (protocol._WORLD_TABLES, protocol._K1_PRIORS, protocol._GENERATOR_WEIGHTS): cache.clear()

    def tearDown(self):
        for cache, saved in zip((protocol._WORLD_TABLES, protocol._K1_PRIORS, protocol._GENERATOR_WEIGHTS), self.saved):
            cache.clear(); cache.update(saved)


class BindingTests(Registry):
    def test_the_default_binding_is_the_pre_pin_document(self):
        raw = raw_source('fixture-hash')
        census = source_variant_census(raw)['source_rows_sha256']
        namespaces = {name: list(METADATA['vocabulary'][name]) for name in ('species', 'moves', 'abilities', 'items', 'types')}
        expected = hashlib.sha256(json.dumps((plans.SCHEMA, 'fixture-hash', census, namespaces), sort_keys=True,
                                             separators=(',', ':')).encode()).hexdigest()
        self.assertEqual(bind(raw).binding_sha256, expected)
        self.assertEqual(bind(raw, search_tables=None).binding_sha256, expected)

    def test_only_a_non_default_pins_own_identity_on_its_own_source_joins_the_binding(self):
        own = raw_source(PIN.source_hash)
        joined = bind(own, search_tables=PIN.identity())
        self.assertNotEqual(joined.binding_sha256, bind(own).binding_sha256)
        bad = {'not a mapping': ([], own), 'name only': ({'name': NEW}, own), 'unknown pin': (dict(PIN.identity(), name='x'), own),
               'default pin': (DEFAULT.identity(), raw_source(DEFAULT.source_hash)),
               'edited identity': (dict(PIN.identity(), k1_prior_sha256='0' * 64), own),
               'foreign source': (PIN.identity(), raw_source('fixture-hash')),
               'default source': (PIN.identity(), raw_source(DEFAULT.source_hash)), 'unhashable name': ({'name': ['x']}, own)}
        for label, (identity, raw) in bad.items():
            with self.subTest(label), self.assertRaises(ValueError):
                bind(raw, search_tables=identity)


class RegistrationTests(Registry):
    def test_only_the_pins_own_tables_register(self):
        cases = {'default pin': tables(pin=DEFAULT, source_hash=DEFAULT.source_hash),
                 'edited pin': tables(pin=ST.SearchTablePin(**dict(PIN.identity(), k1_prior_sha256='0' * 64))),
                 'foreign source': tables(source_hash='fixture-hash'),
                 'default source': tables(source_hash=DEFAULT.source_hash),
                 'wrong team model': tables(path=str(ST.DATA / 'gen3_team_model.json'))}
        with mock.patch.object(protocol, '_tables_identity', side_effect=consistent):
            for label, value in cases.items():
                with self.subTest(label), self.assertRaises(ValueError):
                    protocol.register_world_tables(value)
        with self.assertRaisesRegex(ValueError, 'K1 prior'):   # the real identity: this fixture's prior is not the pin's
            protocol.register_world_tables(tables())
        self.assertEqual(protocol._WORLD_TABLES, {})

    def test_equivalent_registration_is_idempotent_and_a_primed_cache_refuses(self):
        with mock.patch.object(protocol, '_tables_identity', side_effect=consistent):
            first = tables()
            self.assertIs(protocol.register_world_tables(first), first)
            self.assertIs(protocol.register_world_tables(tables()), first)   # an equivalent, separately built set
            protocol._WORLD_TABLES.clear()
            protocol._K1_PRIORS[PIN.source_hash] = {}
            with self.assertRaisesRegex(ValueError, 'already computed'):
                protocol.register_world_tables(tables())

    def test_registered_tables_serve_their_source_and_the_default_path_is_untouched(self):
        self.assertIsNone(protocol.world_tables_for(NS(original='authored')))   # empty registry: no attribute is read
        with mock.patch.object(protocol, '_tables_identity', side_effect=consistent):
            t = protocol.register_world_tables(tables())
        bound = bind(t.source, search_tables=PIN.identity())
        self.assertIs(protocol.world_tables_for(bound), t)
        self.assertIsNone(protocol.world_tables_for(raw_source('fixture-hash')))
        self.assertIsNone(protocol.world_tables_for(NS(original='authored')))
        self.assertEqual(protocol._k1_prior(t.source), t.k1_prior)
        self.assertEqual(protocol._team_rules(bound).sha256, ST.PACK[NEW]['team_model'][1])
        self.assertEqual(protocol._team_rules(None).sha256, generator_team_rules().sha256)
        catalog = NS(masks=NS(set_posterior_law=3))
        self.assertEqual(protocol.backline_record('model', catalog, bound)['team_model_sha256'], ST.PACK[NEW]['team_model'][1])
        self.assertEqual(protocol.backline_record('model', catalog), dict(backline='capped', team_model_sha256=generator_team_rules().sha256))
        # Origin receipts: unchanged by default; for the pin, identical sampled teams never share an origin.
        body = dict(sampled_teams={'p1': ['snorlax']}, seed=17)
        default_source = bind(raw_source('fixture-hash'))
        self.assertEqual(protocol.origin_document(body, default_source), body)
        self.assertEqual(protocol.origin_document(body, bound),
                         dict(body, search_tables=PIN.sha256, world_source_binding=bound.binding_sha256))
        # A supplied encoder law snapshot never serves the pin's worlds.
        with self.assertRaisesRegex(ValueError, 'law snapshot'):
            protocol.world_range(NS(), NS(source_binding_sha256=bound.binding_sha256), start=0, stop=0, lines=(), catalog=None,
                                 source=bound, metadata={}, config=None, battle_id='b', seed=1, count=8, law_state=b'{}')
        # Joint generation reads the default generator tables: refused with registered tables.
        cat = NS(masks=NS(set_posterior_law=3))
        for prior, joint in (('joint', False), ('model', True)):
            with self.subTest(prior=prior, joint=joint), self.assertRaisesRegex(ValueError, 'joint generation'):
                with mock.patch.object(protocol, '_generator_weights', return_value={}):
                    pc.ProtocolConstructor(catalog=cat, source=bound, metadata={}, owning_config=None, count=8,
                                           functions=NS(catalog=cat), seed=17, world_prior=prior, joint_generator=joint)


def load_inputs_with(extra):
    """pc.load_inputs on inert inputs (the existing constructor test's harness), with `extra` arguments."""
    from tempfile import TemporaryDirectory
    from tests.test_phase_d_protocol_constructor import WrappedStartupVocabulary
    from pokezero import dex, randbat, v5_contract
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.phase_d_ladder_panel import write_new
    from gpu_engine import public_belief, v4_encoder
    vocab, contract, document = WrappedStartupVocabulary().fixture()
    metadata = dict(source_commit_label=contract.showdown_revision, vocabulary=dict(moves=['', 'tackle']), moves=[None, dict(pp=35)])
    with TemporaryDirectory() as directory:
        root = Path(directory); vp = root / 'vocabulary.json'; mp = root / 'metadata.json'
        write_new(vp, document); write_new(mp, metadata)
        args = NS(showdown_root='/inert/showdown', node_binary='/inert/node', vocabulary=str(vp), metadata=str(mp),
                  expected_vocabulary_sha256=hashlib.sha256(vp.read_bytes()).hexdigest(),
                  expected_metadata_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(), **extra)
        source = NS(metadata=NS(source_hash=contract.belief_set_source_hash))
        with mock.patch.object(ActorContract, 'champion', return_value=contract), \
                mock.patch('subprocess.check_output', side_effect=[contract.showdown_revision + '\n', '']), \
                mock.patch.object(randbat, 'load_gen3_randbat_source_cached', autospec=True, return_value=source), \
                mock.patch.object(dex, 'load_showdown_dex_cached', autospec=True, return_value=object()), \
                mock.patch.object(public_belief, 'compile_source', autospec=True, return_value=object()), \
                mock.patch.object(v4_encoder, 'compile_encoder', autospec=True, return_value=object()), \
                mock.patch.object(v5_contract, 'source_variant_census', autospec=True, return_value=dict(source_rows_sha256='c' * 64)), \
                mock.patch.object(plans, 'compile_source', autospec=True, return_value=object()), \
                mock.patch.object(ST, 'world_tables', side_effect=AssertionError('another source was loaded')):
            return pc.load_inputs(args)


class ServingTests(unittest.TestCase):
    def test_the_server_refuses_a_non_default_pin_and_an_orphan_checkout(self):
        parser = S.parser()
        self.assertEqual((parser.get_default('search_tables'), parser.get_default('search_tables_root')), ('pinned', None))
        S.check_search_tables_arguments(parser, NS(search_tables='pinned', search_tables_root=None))
        for args in (NS(search_tables=NEW, search_tables_root='/checkout'), NS(search_tables=NEW, search_tables_root=None),
                     NS(search_tables='pinned', search_tables_root='/checkout')):
            with self.subTest(args=vars(args)), mock.patch('sys.stderr'), self.assertRaises(SystemExit):
                S.check_search_tables_arguments(parser, args)
        for extra in (dict(search_tables=NEW, search_tables_root='/checkout'), dict(search_tables_root='/checkout'),
                      dict(search_tables=NEW)):
            with self.subTest(loader=extra), self.assertRaisesRegex(ValueError, 'only the default search-table pin'):
                load_inputs_with(extra)
        self.assertEqual(len(load_inputs_with({})), 4)
        self.assertEqual(len(load_inputs_with(dict(search_tables='pinned'))), 4)

    def test_default_headers_and_worker_payloads_are_unchanged(self):
        self.assertEqual(S.search_tables_record(NS(search_tables='pinned')), {})
        self.assertEqual(S.search_tables_record(NS()), {})
        self.assertNotIn('search_tables', S.CONSTRUCTOR_ARGUMENTS)
        self.assertEqual(S.SEARCH_TABLE_ARGUMENTS, ('search_tables', 'search_tables_root'))

    def test_the_proxy_compares_the_pin_and_leaves_default_identities_unchanged(self):
        answer = dict(rung='DN2W32', archive_sha256='a' * 64, requested_worlds=32, root_operator='K2', tree_commit='c' * 40,
                      pricer=dict(matmul_precision='highest'))
        default = proxy.identity(answer)
        self.assertNotIn('search_tables', default)
        pinned = proxy.identity(dict(answer, search_tables=dict(name=NEW, sha256=PIN.sha256)))
        other = proxy.identity(dict(answer, search_tables=dict(name=NEW, sha256='0' * 64)))
        self.assertEqual(pinned['search_tables'], f'{NEW}:{PIN.sha256}')
        self.assertTrue(len({json.dumps(x, sort_keys=True) for x in (default, pinned, other)}) == 3)
        for bad in (None, [], dict(name=NEW), dict(name='', sha256=PIN.sha256), dict(name=NEW, sha256='x', extra=1)):
            self.assertEqual(proxy.identity(dict(answer, search_tables=bad))['search_tables'], 'malformed')


ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
NEW_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')


@unittest.skipUnless(ROOT, 'needs a built checkout of the default pin (POKEZERO_SHOWDOWN_ROOT)')
class RealDefaultTests(unittest.TestCase):
    """Golden values that need only the default checkout."""

    def test_the_real_default_binding_is_the_recorded_production_binding(self):
        generator = Path(__file__).resolve().parents[1] / 'gpu_engine' / 'generate_teams.cjs'
        out = subprocess.run(['node', str(generator), ROOT, '1', '0', DEFAULT.showdown_commit], capture_output=True, text=True,
                             timeout=300, check=True).stdout
        vocabulary = json.loads(out.splitlines()[0])['vocabulary']
        source = Gen3RandbatSource.from_showdown_root(ROOT, use_cache=False)
        self.assertEqual(source.metadata.source_hash, DEFAULT.source_hash)
        self.assertEqual(source_variant_census(source)['source_rows_sha256'], DEFAULT_ROWS_SHA256)
        bound = plans.compile_source(source, dict(vocabulary=vocabulary), expected_source_hash=DEFAULT.source_hash,
                                     expected_source_rows_sha256=DEFAULT_ROWS_SHA256)
        self.assertEqual(bound.binding_sha256, DEFAULT_BINDING_SHA256)

    def test_the_default_world_tables_are_the_default_objects(self):
        from pokezero.set_posterior_tables import K1_PRIOR_SHA256, k1_prior
        from pokezero import set_posterior_law as LAW
        t = ST.world_tables('pinned', ROOT)
        self.assertEqual(t.source.metadata.source_hash, DEFAULT.source_hash)
        self.assertEqual(LAW.prior_sha256(t.k1_prior), K1_PRIOR_SHA256)
        self.assertEqual(dict(t.k1_prior), k1_prior(t.source))
        self.assertIsNone(t.team_model_path)


@unittest.skipUnless(ROOT and NEW_ROOT, 'needs built checkouts of both pins (and POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class RealNewPinTests(Registry):
    def test_new_pin_tables_reproduce_their_hashes_and_register_idempotently(self):
        from pokezero import set_posterior_law as LAW
        t = ST.world_tables(NEW, NEW_ROOT)
        self.assertEqual(t.source.metadata.source_hash, PIN.source_hash)
        self.assertEqual(LAW.prior_sha256(t.k1_prior), PIN.k1_prior_sha256)
        self.assertEqual(generator_team_rules(t.team_model_path).sha256, ST.PACK[NEW]['team_model'][1])
        self.assertIs(protocol.register_world_tables(t), t)
        self.assertIs(protocol.register_world_tables(ST.world_tables(NEW, NEW_ROOT)), t)
        for name, root in ((NEW, ROOT), ('pinned', NEW_ROOT)):
            with self.subTest(name=name), self.assertRaises(ST.SearchTableError):
                ST.world_tables(name, root)


if __name__ == '__main__':
    unittest.main()
