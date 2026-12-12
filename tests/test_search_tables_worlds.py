"""Search-table pins, world side, as far as this repository uses them today: the offline world-table loader and its
verification, the default bound-source binding (a literal production golden), the server's refusal of any non-default pin,
and the prepare-worker payload, which must be exactly the historical one. No repository code path draws worlds from another pin."""
import json
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from gpu_engine import device_public_worlds as plans
from pokezero import search_tables as ST
from pokezero.determinization import generator_team_rules
from pokezero.randbat import Gen3RandbatSource
from pokezero.v5_contract import source_variant_census
from scripts import depthn_live_server as S

NEW = 'sets-24c80eef'
PIN = ST.search_table_pin(NEW)
DEFAULT = ST.search_table_pin('pinned')
# The production bound-source binding of the default pin: the pinned checkout's source and the engine metadata namespaces
# (identical to those the checkout's own team generator emits), recorded from the served metadata, never recomputed here.
DEFAULT_BINDING_SHA256 = '29e206765401268a0bb86a32714de8602e9cd22fa996d7fa2adcbf6444ddcff7'
DEFAULT_ROWS_SHA256 = '01f51bc38812474a95169b3614605272f06426f1a93edc4e04bc0f3f078ec035'


class ServerTests(unittest.TestCase):
    def test_the_server_refuses_any_non_default_pin_or_checkout(self):
        parser = S.parser()
        self.assertEqual((parser.get_default('search_tables'), parser.get_default('search_tables_root')), ('pinned', None))
        S.check_search_tables_arguments(parser, NS(search_tables='pinned', search_tables_root=None))
        S.check_search_tables_arguments(parser, NS())
        for args in (NS(search_tables=NEW, search_tables_root='/checkout'), NS(search_tables=NEW, search_tables_root=None),
                     NS(search_tables='latest'), NS(search_tables='pinned', search_tables_root='/checkout')):
            with self.subTest(args=vars(args)), mock.patch('sys.stderr'), self.assertRaises(SystemExit):
                S.check_search_tables_arguments(parser, args)
        self.assertNotIn('search_tables', S.CONSTRUCTOR_ARGUMENTS)
        self.assertNotIn('search_tables_root', S.CONSTRUCTOR_ARGUMENTS)

    def test_the_prepare_pool_receives_exactly_the_historical_arguments(self):
        args = S.parser().parse_args(['--showdown-root', '/sd', '--node-binary', '/node', '--metadata', '/m.json',
                                      '--expected-metadata-sha256', 'a' * 64, '--vocabulary', '/v.json',
                                      '--expected-vocabulary-sha256', 'b' * 64, '--port', '1', '--warmup-requests', '/w.jsonl'])
        args.prepare_workers, args.prepare_cpus, args.compilation_cache = 2, None, None
        captured = {}
        class Pool:
            def __init__(self, *a, **kw):captured.update(args=a, kwargs=kw)
            def start(self, wait):return self
        with mock.patch('gpu_engine.prepare_pool.PreparePool', Pool), mock.patch.object(S, 'warm_in_requests', return_value=()):
            S.make_pool(args)
        target, payload = captured['args']
        self.assertEqual(target, 'scripts.depthn_live_server:worker_constructor')
        historical = ['showdown_root', 'node_binary', 'metadata', 'expected_metadata_sha256', 'vocabulary', 'expected_vocabulary_sha256',
                      'rung', 'seed', 'saved_root_admission', 'incremental_roots', 'eager_peer_fold', 'set_posterior_law', 'self_moves',
                      'world_prior', 'allow_oracle', 'experimental_public_level_worlds']
        self.assertEqual(list(payload), historical)   # names and order, exactly as before search-table pins existed
        self.assertEqual({k: payload[k] for k in historical[:6]},
                         dict(showdown_root='/sd', node_binary='/node', metadata='/m.json', expected_metadata_sha256='a' * 64,
                              vocabulary='/v.json', expected_vocabulary_sha256='b' * 64))
        self.assertEqual(list(captured['kwargs']), ['workers', 'device', 'redaction', 'cpus', 'timeout_seconds', 'warm_in', 'jax_config'])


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
        tables = ST.world_tables('pinned', ROOT)
        self.assertEqual(tables.source.metadata.source_hash, DEFAULT.source_hash)
        self.assertEqual(LAW.prior_sha256(tables.k1_prior), K1_PRIOR_SHA256)
        self.assertEqual(dict(tables.k1_prior), k1_prior(tables.source))
        self.assertIsNone(tables.team_model_path)


@unittest.skipUnless(ROOT and NEW_ROOT, 'needs built checkouts of both pins (and POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class RealNewPinTests(unittest.TestCase):
    def test_new_pin_world_tables_reproduce_their_recorded_hashes(self):
        from pokezero import set_posterior_law as LAW
        tables = ST.world_tables(NEW, NEW_ROOT)
        self.assertEqual(tables.source.metadata.source_hash, PIN.source_hash)
        self.assertEqual(LAW.prior_sha256(tables.k1_prior), PIN.k1_prior_sha256)
        self.assertEqual(generator_team_rules(tables.team_model_path).sha256, ST.PACK[NEW]['team_model'][1])
        for name, root in ((NEW, ROOT), ('pinned', NEW_ROOT)):
            with self.subTest(name=name), self.assertRaises(ST.SearchTableError):
                ST.world_tables(name, root)


if __name__ == '__main__':
    unittest.main()
