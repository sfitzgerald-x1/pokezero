"""Search-table pins, world side: the offline world-table loader and its verification, the default bound-source binding (a
literal production golden), the server's argument rules, the prepare-worker payload (exactly the historical one by default),
and the separation of the encoder-bound source from another pin's world source (law 3 only; every other mode refused)."""
import dataclasses
import json
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

from gpu_engine import device_public_worlds as plans
from gpu_engine import phase_d_protocol_world as protocol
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
    def test_the_server_serves_another_pin_under_law_3_only(self):
        parser = S.parser()
        self.assertEqual((parser.get_default('search_tables'), parser.get_default('search_tables_root')), ('pinned', None))
        S.check_search_tables_arguments(parser, NS(search_tables='pinned', search_tables_root=None))
        S.check_search_tables_arguments(parser, NS())
        law3 = dict(search_tables=NEW, search_tables_root='/checkout', set_posterior_law=3)
        for prior in ('model', 'law3', 'law3-uncapped'):
            S.check_search_tables_arguments(parser, NS(**law3, world_prior=prior))
        for args in (NS(search_tables=NEW, search_tables_root=None, set_posterior_law=3), NS(search_tables='latest'),
                     NS(search_tables='pinned', search_tables_root='/checkout'),
                     NS(**dict(law3, set_posterior_law=2)), NS(**dict(law3, set_posterior_law=None)),
                     NS(**law3, world_prior='legacy'), NS(**law3, world_prior='joint'), NS(**law3, world_prior='archived'),
                     NS(**law3, allow_oracle=True), NS(**law3, experimental_public_level_worlds=True)):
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

class _View(dict):
    pass


@dataclasses.dataclass(frozen=True)
class _Detached:
    view: object
    source_binding_sha256: str = 'b'


def _fake_world_source(hash_='world-hash', variants=None):
    variants = {'alpha': 3, 'beta': 40} if variants is None else variants
    def universe_for(name):
        return None if name not in variants else NS(variants=tuple(range(variants[name])))
    return NS(vocabulary={'species': ['', 'alpha', 'beta', 'gamma']}, binding_sha256='b',
              original=NS(metadata=NS(source_hash=hash_), universe_for=universe_for))


class SeparationTests(unittest.TestCase):
    """The encoder source and another pin's world source are two things: nothing on the world side reads a B2 mask by position."""

    def registered(self, source):
        tables = NS(pin=NS(name=NEW, sha256='p' * 64))
        return mock.patch.dict(protocol._WORLD_TABLES, {source.original.metadata.source_hash: tables}, clear=True)

    def test_nothing_registered_leaves_every_default_path_unchanged(self):
        source = _fake_world_source()
        with mock.patch.dict(protocol._WORLD_TABLES, {}, clear=True):
            self.assertIsNone(protocol.world_tables_for(source))
            detached = _Detached(_View(belief_mask=np.ones((1, 6, 2), np.uint32)))
            self.assertIs(protocol._world_axis(detached, source), detached)
            body = dict(a=1)
            self.assertIs(protocol.origin_document(body, source), body)

    def test_world_axis_rebuilds_support_from_the_world_source_never_from_the_b2_mask(self):
        source = _fake_world_source()
        species = np.array([[1, 2, 3, 0, 1, 0]]); present = np.array([[1, 1, 1, 0, 0, 1]])
        b2 = np.full((1, 6, 2), 0x5, np.uint32)   # encoder-axis bits: must not survive
        detached = _Detached(_View(species=species, present=present, belief_mask=b2))
        with self.registered(source):
            view = protocol._world_axis(detached, source).view
        mask = np.asarray(view['belief_mask'])
        self.assertEqual(mask.dtype, np.uint32)
        self.assertEqual(mask[0, 0].tolist(), [0b111, 0])                       # alpha: all 3 world variants
        self.assertEqual(mask[0, 1].tolist(), [0xffffffff, (1 << 8) - 1])       # beta: all 40, across both words
        self.assertEqual(mask[0, 2].tolist(), [0, 0])                           # gamma: no universe in the world source
        self.assertEqual(mask[0, 4].tolist(), [0, 0])                           # not present
        self.assertEqual(mask[0, 5].tolist(), [0, 0])                           # species index 0
        self.assertIs(view['species'], species)
        self.assertEqual(b2.tolist(), np.full((1, 6, 2), 0x5).tolist())         # the caller's root is not mutated

    def test_origin_documents_differ_across_pins(self):
        source = _fake_world_source()
        with self.registered(source):
            doc = protocol.origin_document(dict(a=1), source)
        self.assertEqual(doc, dict(a=1, search_tables='p' * 64, world_source_binding='b'))

    def test_device_samplers_refuse_another_pin(self):
        source = _fake_world_source()
        with self.registered(source):
            with self.assertRaises(ValueError):plans.plan_starts(None, source, None)
            from gpu_engine import phase_d_live_worlds as live
            with self.assertRaises(ValueError):live.sample_worlds(None, source, None, count=32, seed=1)

    def test_world_range_refuses_every_mode_outside_law_3_for_another_pin(self):
        source = _fake_world_source()
        detached = _Detached(_View())
        base = dict(start=0, stop=1, lines=(), catalog=None, source=source, metadata={}, config=None, battle_id='x', seed=1,
                    count=32)
        with self.registered(source):
            for extra in (dict(law_state=b'{}'), dict(joint_plan=object()), dict(truth=object()), dict(condition=object())):
                with self.subTest(extra=list(extra)), self.assertRaises(ValueError) as caught:
                    protocol.world_range(None, detached, **base, **extra)
                self.assertIn('non-default search-table pin', str(caught.exception))

    def test_constructor_refuses_a_split_source_outside_law_3(self):
        from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor
        world, encoder = _fake_world_source(), _fake_world_source('encoder-hash')
        law3 = NS(masks=NS(set_posterior_law=3)); law2 = NS(masks=NS(set_posterior_law=2))
        base = dict(metadata={}, owning_config=None, count=32, source=world, encoder_source=encoder)
        with mock.patch.dict(protocol._WORLD_TABLES, {}, clear=True), self.assertRaises(ValueError):
            ProtocolConstructor(catalog=law3, world_prior='model', **base)   # an unregistered world source
        with self.registered(world):
            for catalog, extra in ((law2, dict(world_prior='model')), (law3, dict(world_prior='legacy')),
                                   (law3, dict(world_prior='archived')), (law3, dict(world_prior='joint')),
                                   (law3, dict(world_prior='model', joint_generator=True)),
                                   (law3, dict(world_prior='model', allow_oracle=True))):
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    ProtocolConstructor(catalog=catalog, **base, **extra)

    def test_load_inputs_serves_the_default_pin_only(self):
        from gpu_engine.phase_d_protocol_constructor import load_inputs
        for args in (NS(search_tables=NEW), NS(search_tables='pinned', search_tables_root='/c')):
            with self.subTest(args=vars(args)), self.assertRaises(ValueError):
                load_inputs(args)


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
