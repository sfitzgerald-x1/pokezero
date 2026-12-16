"""Search-table pins, world side: the offline world-table loader and its verification, the default bound-source binding (a
literal production golden), the server's argument rules, the prepare-worker payload (exactly the historical one by default),
and the separation of the encoder-bound source from another pin's world source (law 3 only; every other mode refused)."""
import dataclasses
import json
from types import MappingProxyType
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
        with mock.patch.dict(os.environ):
            os.environ.pop('JAX_COMPILATION_CACHE_DIR', None)   # an inherited cache refuses a non-default start (tested below)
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
        """Forwarding-only: explicit valid December declaration preserves the 16 historical keys + 2 declaration keys."""
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        args = S.parser().parse_args(['--showdown-root', '/sd', '--node-binary', '/node', '--metadata', '/m.json',
                                      '--expected-metadata-sha256', 'a' * 64, '--vocabulary', '/v.json',
                                      '--expected-vocabulary-sha256', 'b' * 64, '--port', '1', '--warmup-requests', '/w.jsonl'])
        args.prepare_workers, args.prepare_cpus, args.compilation_cache = 2, None, None
        args.set_source, args.mechanics_revision = 'sets-24c80eef', ENGINE_MECHANICS_REVISION
        captured = {}
        class Pool:
            def __init__(self, *a, **kw):captured.update(args=a, kwargs=kw)
            def start(self, wait):return self
        with mock.patch('gpu_engine.prepare_pool.PreparePool', Pool), mock.patch.object(S, 'warm_in_requests', return_value=()):
            S.make_pool(args)
        target, payload = captured['args']
        self.assertEqual(target, 'scripts.depthn_live_server:worker_constructor')
        expected_keys = [
            'showdown_root', 'node_binary', 'metadata', 'expected_metadata_sha256', 'vocabulary', 'expected_vocabulary_sha256',
            'rung', 'seed', 'saved_root_admission', 'incremental_roots', 'eager_peer_fold', 'set_posterior_law', 'self_moves',
            'world_prior', 'allow_oracle', 'experimental_public_level_worlds',
            'set_source', 'mechanics_revision',
        ]
        self.assertEqual(list(payload), expected_keys)   # exact historical order + explicit validated declarations; default pin omitted
        self.assertNotIn('search_tables', payload)
        self.assertNotIn('search_tables_root', payload)
        self.assertEqual({k: payload[k] for k in expected_keys[:6]},
                         dict(showdown_root='/sd', node_binary='/node', metadata='/m.json', expected_metadata_sha256='a' * 64,
                              vocabulary='/v.json', expected_vocabulary_sha256='b' * 64))
        self.assertEqual(payload['set_source'], 'sets-24c80eef')
        self.assertEqual(payload['mechanics_revision'], ENGINE_MECHANICS_REVISION)
        self.assertEqual(list(captured['kwargs']), ['workers', 'device', 'redaction', 'cpus', 'timeout_seconds', 'warm_in', 'jax_config'])
        self.assertEqual(captured['kwargs']['workers'], 2)

    def test_main_with_prepare_workers_refuses_undeclared_cli_before_starting_pool_or_loading(self):
        """Real options -> main -> make_pool with --prepare-workers 2 refuses undeclared startup before PreparePool or build."""
        import re
        from gpu_engine import phase_d_protocol_constructor as pc
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

        argv = ['--showdown-root', '/sd', '--node-binary', '/node', '--metadata', '/m.json',
                '--expected-metadata-sha256', 'a' * 64, '--vocabulary', '/v.json',
                '--expected-vocabulary-sha256', 'b' * 64, '--port', '1', '--warmup-requests', '/w.jsonl',
                '--champion-archive', '/c.npz', '--champion-archive-sha256', 'c' * 64,
                '--champion-checkpoint-sha256', 'd' * 64, '--prepare-workers', '2']
        pattern = (r'^depthn_live_server\.build_constructor: GPU engine implements '
                   rf'December mechanics revision {re.escape(ENGINE_MECHANICS_REVISION)} only, '
                   r'but received an undeclared mechanics revision')
        with (mock.patch.dict(os.environ, {'JAX_DEFAULT_MATMUL_PRECISION': 'highest'}),
              mock.patch.object(S, 'read_requests', return_value=[{'request_id': 'w0'}]),
              mock.patch.object(S, 'read_warm_in', return_value=()),
              mock.patch.object(S, 'warm_in_requests') as mock_warm_in,
              mock.patch('gpu_engine.prepare_pool.PreparePool') as mock_pool,
              mock.patch.object(pc, 'load_inputs_separated') as mock_load_sep,
              mock.patch.object(pc, 'load_inputs') as mock_load,
              mock.patch.object(S, 'build') as mock_build):
            with self.assertRaisesRegex(EngineMechanicsMismatch, pattern):
                S.main(argv)
            mock_pool.assert_not_called()
            mock_warm_in.assert_not_called()
            mock_load_sep.assert_not_called()
            mock_load.assert_not_called()
            mock_build.assert_not_called()

    def test_forwarded_declaration_survives_worker_boundary_and_invalid_declarations_refuse_on_both(self):
        """Valid December declaration survives make_pool -> worker_constructor; missing/partial/invalid refuse on both."""
        from gpu_engine import phase_d_protocol_constructor as pc
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero.live_protocol_actor import ActorContract

        base_argv = ['--showdown-root', '/sd', '--node-binary', '/node', '--metadata', '/m.json',
                     '--expected-metadata-sha256', 'a' * 64, '--vocabulary', '/v.json',
                     '--expected-vocabulary-sha256', 'b' * 64, '--port', '1', '--warmup-requests', '/w.jsonl']
        # 1. Valid forwarded declaration survives make_pool -> worker_constructor on the isolated constructor seam.
        args = S.parser().parse_args(base_argv)
        args.prepare_workers, args.prepare_cpus, args.compilation_cache = 2, None, None
        args.set_source, args.mechanics_revision = 'sets-24c80eef', ENGINE_MECHANICS_REVISION
        captured = {}
        class Pool:
            def __init__(self, *a, **kw):captured.update(args=a, kwargs=kw)
            def start(self, wait):return self
        with mock.patch('gpu_engine.prepare_pool.PreparePool', Pool), mock.patch.object(S, 'warm_in_requests', return_value=()):
            S.make_pool(args)
        payload = captured['args'][1]
        made = []
        with (mock.patch.object(pc, 'load_inputs_separated', return_value=('cat', 'src', 'src', 'meta', 'cfg')),
              mock.patch.object(pc, 'ProtocolConstructor', side_effect=lambda **kw: made.append(kw) or 'ctor')):
            self.assertEqual(S.worker_constructor(payload), 'ctor')
        self.assertEqual(len(made), 1)
        expected_contract = ActorContract.for_set_source('sets-24c80eef', ENGINE_MECHANICS_REVISION)
        self.assertEqual(made[0]['actor_contract'], expected_contract)
        self.assertEqual(made[0]['actor_contract'].set_source, 'sets-24c80eef')
        self.assertEqual(made[0]['actor_contract'].mechanics_revision, ENGINE_MECHANICS_REVISION)

        # 2. Absence, sets-only, mechanics-only, invalid mechanics pin, and invalid set source refuse on BOTH boundaries.
        invalid_cases = (
            ('absent', {}),
            ('both_none', {'set_source': None, 'mechanics_revision': None}),
            ('sets_only', {'set_source': 'sets-24c80eef', 'mechanics_revision': None}),
            ('mechanics_only', {'set_source': None, 'mechanics_revision': ENGINE_MECHANICS_REVISION}),
            ('invalid_mechanics_pin', {'set_source': 'sets-24c80eef', 'mechanics_revision': '0' * 40}),
            ('malformed_mechanics_pin', {'set_source': 'sets-24c80eef', 'mechanics_revision': 'not-a-pin'}),
            ('invalid_set_source', {'set_source': 'sets-unknown', 'mechanics_revision': ENGINE_MECHANICS_REVISION}),
        )
        for label, decl in invalid_cases:
            with self.subTest(boundary='make_pool', case=label):
                bad_args = S.parser().parse_args(base_argv)
                bad_args.prepare_workers, bad_args.prepare_cpus, bad_args.compilation_cache = 2, None, None
                for k, v in decl.items():
                    setattr(bad_args, k, v)
                with (mock.patch('gpu_engine.prepare_pool.PreparePool') as mock_pool,
                      mock.patch.object(S, 'warm_in_requests') as mock_warm):
                    with self.assertRaisesRegex(EngineMechanicsMismatch, r'^depthn_live_server\.build_constructor:'):
                        S.make_pool(bad_args)
                    mock_pool.assert_not_called()
                    mock_warm.assert_not_called()
            with self.subTest(boundary='worker_constructor', case=label):
                bad_payload = dict(payload)
                bad_payload.pop('set_source', None)
                bad_payload.pop('mechanics_revision', None)
                bad_payload.update(decl)
                with (mock.patch.object(pc, 'load_inputs_separated') as mock_load_sep,
                      mock.patch.object(pc, 'ProtocolConstructor') as mock_ctor):
                    with self.assertRaisesRegex(EngineMechanicsMismatch, r'^depthn_live_server\.build_constructor:'):
                        S.worker_constructor(bad_payload)
                    mock_load_sep.assert_not_called()
                    mock_ctor.assert_not_called()

class ServerPinTests(unittest.TestCase):
    def test_worker_payload_carries_a_non_default_pin_and_its_checkout_whatever_its_path(self):
        """Forwarding-only: explicit valid December declaration forwards non-default search-table pin and checkout."""
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        expected_keys = [
            'showdown_root', 'node_binary', 'metadata', 'expected_metadata_sha256', 'vocabulary', 'expected_vocabulary_sha256',
            'rung', 'seed', 'saved_root_admission', 'incremental_roots', 'eager_peer_fold', 'set_posterior_law', 'self_moves',
            'search_tables', 'search_tables_root',
            'world_prior', 'allow_oracle', 'experimental_public_level_worlds',
            'set_source', 'mechanics_revision',
        ]
        for root in ('pinned', '/abs/checkout'):
            args = S.parser().parse_args(['--showdown-root', '/sd', '--node-binary', '/node', '--metadata', '/m.json',
                                          '--expected-metadata-sha256', 'a' * 64, '--vocabulary', '/v.json',
                                          '--expected-vocabulary-sha256', 'b' * 64, '--port', '1', '--warmup-requests', '/w.jsonl',
                                          '--search-tables', NEW, '--search-tables-root', root])
            args.prepare_workers, args.prepare_cpus, args.compilation_cache = 2, None, None
            args.set_source, args.mechanics_revision = 'sets-24c80eef', ENGINE_MECHANICS_REVISION
            captured = {}
            class Pool:
                def __init__(self, *a, **kw):captured.update(args=a, kwargs=kw)
                def start(self, wait):return self
            with mock.patch('gpu_engine.prepare_pool.PreparePool', Pool), mock.patch.object(S, 'warm_in_requests', return_value=()):
                S.make_pool(args)
            target, payload = captured['args']
            self.assertEqual(target, 'scripts.depthn_live_server:worker_constructor')
            self.assertEqual(list(payload), expected_keys)
            self.assertEqual((payload['search_tables'], payload['search_tables_root']), (NEW, root))
            self.assertEqual((payload['set_source'], payload['mechanics_revision']), ('sets-24c80eef', ENGINE_MECHANICS_REVISION))
            self.assertEqual(list(captured['kwargs']), ['workers', 'device', 'redaction', 'cpus', 'timeout_seconds', 'warm_in', 'jax_config'])
            self.assertEqual(captured['kwargs']['workers'], 2)

    def test_compilation_cache_is_pin_specific_and_the_default_unchanged(self):
        self.assertEqual(S.compilation_cache_dir(NS(compilation_cache='/c', search_tables='pinned')), '/c')
        self.assertIsNone(S.compilation_cache_dir(NS(compilation_cache=None, search_tables=NEW)))
        self.assertEqual(S.compilation_cache_dir(NS(compilation_cache='/c', search_tables=NEW)),
                         f'/c/search-tables-{NEW}-{PIN.sha256[:16]}')

    def test_warm_in_requests_name_a_non_default_pin(self):
        rows = [dict(battle_id='b', owner='p1', stream_id=1, decision_index=0, generation=1, prefix_sha256='x', lines=['|request|{}'],
                     own_request_line='|request|{}')]
        with mock.patch.object(S, 'read_requests', return_value=rows), mock.patch.object(S, 'read_warm_in', return_value=()):
            default = S.warm_in_requests(NS(warmup_requests='w', search_tables='pinned'))
            pinned = S.warm_in_requests(NS(warmup_requests='w', search_tables=NEW))
        self.assertNotIn('search_tables', default[0][0])
        self.assertEqual(pinned[0][0]['search_tables'], dict(name=NEW, sha256=PIN.sha256))

    def test_load_inputs_separated_default_is_load_inputs_itself(self):
        from gpu_engine import phase_d_protocol_constructor as C
        args, out = object(), (1, 2, 3, 4)
        with mock.patch.object(C, 'load_inputs', return_value=out) as load:
            self.assertEqual(C.load_inputs_separated(args), (1, 2, 2, 3, 4))
        load.assert_called_once_with(args)

    def test_load_inputs_serves_the_default_pin_only(self):
        from gpu_engine.phase_d_protocol_constructor import load_inputs
        for args in (NS(search_tables=NEW), NS(search_tables='pinned', search_tables_root='/c')):
            with self.subTest(args=vars(args)), self.assertRaises(ValueError):
                load_inputs(args)

    def test_a_hand_made_world_pin_is_never_verified(self):
        from gpu_engine import search_world_source as W
        pin = W.WorldPin(NEW, PIN.sha256, PIN.source_hash, 'r', {}, PIN.k1_prior_sha256, 'p', 't')
        self.assertIsNone(pin.verified)
        source = NS(pin=pin, source_hash=PIN.source_hash, source_rows_sha256='r', binding_sha256=None, original=None)
        with self.assertRaises(W.PinRefusal):W.pin_of(source)

    def test_inherited_compilation_cache_refuses_a_non_default_start(self):
        parser = S.parser()
        args = dict(search_tables=NEW, search_tables_root='/c', set_posterior_law=3, world_prior='model')
        with mock.patch.dict(os.environ, {'JAX_COMPILATION_CACHE_DIR': '/inherited'}):
            with mock.patch('sys.stderr'), self.assertRaises(SystemExit):
                S.check_search_tables_arguments(parser, NS(**args, compilation_cache=None))
            S.check_search_tables_arguments(parser, NS(**args, compilation_cache='/explicit'))
            S.check_search_tables_arguments(parser, NS(search_tables='pinned', search_tables_root=None, compilation_cache=None))
        self.assertIsNone(S.inherited_compilation_cache(NS(compilation_cache='/explicit')))

    def test_ready_requests_and_responses_share_one_compact_identity(self):
        from gpu_engine.search_world_source import compact_identity
        self.assertEqual(S.search_tables_record(NS(search_tables=NEW)), {'search_tables': dict(name=NEW, sha256=PIN.sha256)})
        self.assertEqual(S.search_tables_record(NS(search_tables='pinned')), {})
        self.assertEqual(compact_identity(NEW), dict(name=NEW, sha256=PIN.sha256))

    def test_known_non_default_hashes_refuse_without_a_verified_pin(self):
        from gpu_engine import search_world_source as W
        self.assertEqual(W.KNOWN_NON_DEFAULT, frozenset({PIN.source_hash}))
        raw = NS(metadata=NS(source_hash=PIN.source_hash))
        for source in (raw, NS(source_hash=PIN.source_hash, original=raw, pin=None)):
            with self.subTest(source=source):
                with self.assertRaises(W.PinRefusal):W.pin_of(source)
                with self.assertRaises(W.PinRefusal):W.refuse_device(source)
        with self.assertRaises(W.PinRefusal):
            plans.compile_source(raw, {}, expected_source_hash=PIN.source_hash, expected_source_rows_sha256='r')
        self.assertIsNone(W.pin_of(NS(source_hash=DEFAULT.source_hash, original=NS(metadata=NS(source_hash=DEFAULT.source_hash)))))
        self.assertIsNone(W.pin_of(object()))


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


@unittest.skipUnless(ROOT and NEW_ROOT, 'needs built checkouts of both pins (and POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class RealBoundSourceTests(unittest.TestCase):
    """Real bound sources of both pins: the pin is intrinsic to the bound source, and every entry admits it the same way."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import search_world_source as W
        generator = Path(__file__).resolve().parents[1] / 'gpu_engine' / 'generate_teams.cjs'
        out = subprocess.run(['node', str(generator), ROOT, '1', '0', DEFAULT.showdown_commit], capture_output=True, text=True,
                             timeout=300, check=True).stdout
        cls.metadata = dict(vocabulary=json.loads(out.splitlines()[0])['vocabulary'])
        raw = Gen3RandbatSource.from_showdown_root(ROOT, use_cache=False)
        cls.default = plans.compile_source(raw, cls.metadata, expected_source_hash=DEFAULT.source_hash,
                                           expected_source_rows_sha256=DEFAULT_ROWS_SHA256)
        cls.new = W.bind(NEW, NEW_ROOT, cls.metadata)
        cls.W = W
        from gpu_engine import public_belief
        cls.law3 = NS(source=public_belief.compile_source(cls.default.original), masks=NS(set_posterior_law=3))
        # A catalog source compiled from the refreshed rows but relabelled with the default hash before compilation.
        cls.relabelled = NS(source=dataclasses.replace(public_belief.compile_source(ST.load_source(NEW, NEW_ROOT)),
                                                       source_hash=DEFAULT.source_hash), masks=NS(set_posterior_law=3))

    def test_bind_carries_the_verified_pin_into_the_source_and_its_binding(self):
        W = self.W
        self.assertIsNone(self.default.pin)
        self.assertIsNone(W.pin_of(self.default))
        self.assertEqual(self.default.binding_sha256, DEFAULT_BINDING_SHA256)
        pin = W.pin_of(self.new)
        self.assertIs(type(pin), W.WorldPin)
        self.assertEqual((pin.name, pin.sha256, pin.source_hash), (NEW, PIN.sha256, PIN.source_hash))
        self.assertNotEqual(self.new.binding_sha256, self.default.binding_sha256)
        with self.assertRaises(TypeError):pin.k1_prior['alakazam'] = ()
        self.assertIs(protocol._k1_prior(self.new), pin.k1_prior)

    def test_a_pin_never_moves_to_another_source_or_off_its_own(self):
        W, pin = self.W, self.new.pin
        altered = [dataclasses.replace(pin), dataclasses.replace(pin, team_model_path=None),
                   dataclasses.replace(pin, k1_prior=dict(pin.k1_prior)), dataclasses.replace(pin, k1_prior_sha256='0' * 64),
                   dataclasses.replace(pin, team_model_sha256='0' * 64), dataclasses.replace(pin, name='pinned'),
                   dataclasses.replace(pin, sha256=DEFAULT.sha256), dataclasses.replace(pin, binding_sha256=self.default.binding_sha256),
                   dataclasses.replace(pin, original=self.default.original)]
        sources = [dataclasses.replace(self.new, pin=p) for p in altered] + [
            dataclasses.replace(self.default, pin=pin), dataclasses.replace(self.new, pin=None),
            dataclasses.replace(self.new, source_rows_sha256='0' * 64),
            dataclasses.replace(self.new, binding_sha256=self.default.binding_sha256),
            dataclasses.replace(self.new, original=ST.load_source(NEW, NEW_ROOT))]
        for i, source in enumerate(sources):
            with self.subTest(case=i), self.assertRaises(W.PinRefusal):
                W.pin_of(source)
        self.assertIs(W.pin_of(dataclasses.replace(self.new)), pin)   # an unchanged copy of the source keeps its own pin

    def test_substituted_source_rows_never_bind_under_the_pin(self):
        src = ST.load_source(NEW, NEW_ROOT)   # the loader's own (unfrozen) source, as bind receives it
        key = next(k for k, u in src.universes.items() if len(u.variants) > 1)
        universes = dict(src.universes)
        universes[key] = dataclasses.replace(universes[key], variants=tuple(reversed(universes[key].variants)))
        mutated = dataclasses.replace(src, universes=universes)
        rows = source_variant_census(mutated)['source_rows_sha256']
        self.assertNotEqual(rows, self.new.source_rows_sha256)
        claim = dataclasses.replace(self.new.pin, source_rows_sha256=rows)   # a claim matching the mutated rows' census
        for pin in (self.new.pin, claim, None):
            with self.subTest(pin=pin is None), self.assertRaises(ValueError):
                plans.compile_source(mutated, self.metadata, expected_source_hash=PIN.source_hash,
                                     expected_source_rows_sha256=rows, world_pin=pin)
        bad_prior = dataclasses.replace(self.new.pin, k1_prior=MappingProxyType({k: tuple(reversed(v)) for k, v in self.new.pin.k1_prior.items()}))
        with self.assertRaises(ValueError):
            plans.compile_source(src, self.metadata, expected_source_hash=PIN.source_hash,
                                 expected_source_rows_sha256=self.new.source_rows_sha256, world_pin=bad_prior)
        with self.assertRaises(ValueError):   # a pin only onto its own source hash
            plans.compile_source(self.default.original, self.metadata, expected_source_hash=DEFAULT.source_hash,
                                 expected_source_rows_sha256=DEFAULT_ROWS_SHA256, world_pin=self.new.pin)

    def test_device_samplers_and_detach_paths_refuse_another_pin(self):
        from gpu_engine import phase_d_live_worlds as live
        for call in (lambda: plans.plan_starts(None, self.new, None),
                     lambda: live.sample_worlds(None, self.new, None, count=32, seed=1),
                     lambda: plans.detach_root(None, self.new, row=0, owner=0),
                     lambda: plans.detach_roots(None, self.new, rows=(0,), owners=(0,))):
            with self.assertRaises(self.W.PinRefusal):call()

    def test_one_admission_for_another_pin(self):
        W, new, default, law3 = self.W, self.new, self.default, self.law3
        for prior in W.SUPPORTED_PRIORS:
            self.assertIs(W.admit(new, catalog=law3, world_prior=prior, encoder_source=default), new.pin)
            self.assertIs(W.admit(new, catalog=law3, world_prior=prior), new.pin)
        self.assertEqual(W.admit_encoder(law3, default), [])
        self.assertTrue(W.admit_encoder(self.relabelled, default))
        bad = [dict(encoder_source=new), dict(encoder_source=object()), dict(catalog=self.relabelled, encoder_source=default),
               dict(encoder_source=dataclasses.replace(default, source_rows_sha256='0' * 64)),
               dict(catalog=NS(source=default.original, masks=NS(set_posterior_law=2))),
               dict(catalog=NS(source=new.original, masks=NS(set_posterior_law=3))),
               dict(world_prior='archived'), dict(world_prior='joint'), dict(world_prior='legacy'), dict(world_prior=None),
               dict(joint_plan=object()), dict(law_state=b'{}'), dict(truth=object()), dict(condition=object()),
               dict(experimental_public_level_worlds=True), dict(joint_generator=True), dict(allow_oracle=True)]
        for extra in bad:
            kwargs = dict(dict(catalog=law3, world_prior='model'), **extra)
            with self.subTest(extra=list(extra)), self.assertRaises(W.PinRefusal):
                W.admit(new, **kwargs)
        self.assertIsNone(W.admit(default, catalog=NS(source=default.original, masks=NS(set_posterior_law=2)),
                                  world_prior='archived', joint_plan=object(), law_state=b'{}'))

    def test_constructor_admits_another_pin_only_with_a_separate_default_encoder_source(self):
        from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor
        base = dict(metadata={}, owning_config=None, count=32, source=self.new, functions=NS(catalog=self.law3), catalog=self.law3)
        for extra in (dict(world_prior='model'),                                   # encoder omitted: the pinned world source itself
                      dict(world_prior='model', encoder_source=self.new),
                      dict(world_prior='archived', encoder_source=self.default),
                      dict(world_prior='joint', encoder_source=self.default),
                      dict(world_prior='model', encoder_source=self.default, joint_generator=True),
                      dict(world_prior='model', encoder_source=self.default, allow_oracle=True),
                      dict(world_prior='model', encoder_source=self.default, experimental_public_level_worlds=True)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                ProtocolConstructor(**base, **extra)
        with self.assertRaises(ValueError):   # a separate encoder source needs a pinned world source
            ProtocolConstructor(**dict(base, source=self.default), world_prior='model', encoder_source=self.default.original)

    def test_world_range_and_sample_refuse_every_unsupported_mode(self):
        detached = NS(source_binding_sha256=self.new.binding_sha256)
        base = dict(start=0, stop=1, lines=(), catalog=self.law3, source=self.new, metadata={}, config=None, battle_id='x', seed=1,
                    count=32)
        for extra in (dict(), dict(world_prior='archived'), dict(world_prior='joint'), dict(world_prior='model', law_state=b'{}'),
                      dict(world_prior='model', joint_plan=object()), dict(world_prior='model', truth=object()),
                      dict(world_prior='model', condition=object()), dict(world_prior='law3', catalog=NS(source=self.default.original,
                                                                                                       masks=NS(set_posterior_law=2)))):
            with self.subTest(extra=list(extra)), self.assertRaises(self.W.PinRefusal):
                protocol.world_range(None, detached, **dict(base, **extra))
        with self.assertRaises(self.W.PinRefusal):
            protocol.sample(None, detached, lines=(), catalog=self.law3, source=self.new, metadata={}, config=None, battle_id='x',
                            seed=1, count=32)

    def test_law_snapshots_are_admitted_only_for_their_own_prior_and_law_both_ways(self):
        lines = ('|turn|1',)
        def inputs(source):return NS(source=source, catalog=self.law3, world_prior='model', lines=lines)
        def state(source):
            prior, law = protocol._expected_law_digests(inputs(source))
            return dict(owner='p1', law=3, game_sha256=protocol.game_lines_sha256(lines), prior_sha256=prior, law_sha256=law)
        self.assertNotEqual(state(self.new)['prior_sha256'], state(self.default)['prior_sha256'])
        for source in (self.new, self.default):
            protocol.check_law_state(inputs(source), state(source), 'p1')
        for here, there in ((self.default, self.new), (self.new, self.default)):
            with self.subTest(here=here.binding_sha256), self.assertRaises(ValueError):
                protocol.check_law_state(inputs(here), state(there), 'p1')
        mixed = dict(state(self.default), law_sha256=state(self.new)['law_sha256'])
        with self.assertRaises(ValueError):protocol.check_law_state(inputs(self.default), mixed, 'p1')

    def test_memo_entries_are_scoped_by_source_prior_catalog_and_snapshot(self):
        one = NS(source=self.default, world_prior='model', catalog=self.law3, law_state=None)
        self.assertNotEqual(protocol._memo_scope(one), protocol._memo_scope(NS(**dict(vars(one), source=self.new))))
        self.assertNotEqual(protocol._memo_scope(one), protocol._memo_scope(NS(**dict(vars(one), world_prior='law3'))))
        self.assertNotEqual(protocol._memo_scope(one), protocol._memo_scope(NS(**dict(vars(one), law_state=b'{}'))))

    def test_the_request_names_exactly_the_tables_served(self):
        W = self.W
        default_id, new_id = dict(name=DEFAULT.name, sha256=DEFAULT.sha256), dict(name=NEW, sha256=PIN.sha256)
        self.assertIsNone(W.request_problem({}, self.default))
        self.assertIsNone(W.request_problem({W.REQUEST_KEY: default_id}, self.default))
        self.assertIn('NOT_SERVED', W.request_problem({W.REQUEST_KEY: new_id}, self.default))
        self.assertIsNone(W.request_problem({W.REQUEST_KEY: new_id}, self.new))
        for sent in ({}, {W.REQUEST_KEY: default_id}, {W.REQUEST_KEY: dict(new_id, sha256='0' * 64)}, {W.REQUEST_KEY: None}):
            with self.subTest(sent=sent):self.assertIn('REQUIRED', W.request_problem(sent, self.new))
        self.assertEqual(W.request_field(self.new), {W.REQUEST_KEY: new_id})
        self.assertEqual(W.request_field(self.default), {})

    def test_the_live_client_request_is_admitted_exactly_by_its_own_server(self):
        """Requests the real depthn_live_actor.Client sends, judged by request_problem on real bound sources of both pins, and
        the client's check of a response marked with the served source's request field."""
        from pokezero import depthn_live_actor as live
        from tests.test_depthn_live_actor import FakeServer, complete, refused, send, snapshot
        W = self.W
        for served, name in ((self.default, None), (self.default, 'pinned'), (self.new, NEW)):
            for asked in (None, NEW):
                ok = (served is self.new) == (asked == NEW)
                reply = lambda r, served=served: (complete(r, **W.request_field(served)) if W.request_problem(r, served) is None
                                                  else refused(r, 'bad_request'))
                with self.subTest(served=name, asked=asked), FakeServer(send(reply)) as server:
                    client = live.Client('127.0.0.1', server.port, rung='DN2W8', search_tables=asked)
                    response = client.request(snapshot(), decision_index=1, started=live.clock())
                    self.assertEqual(W.request_problem(server.requests[0], served) is None, ok)
                    self.assertEqual((response['status'], response['cause']), ('COMPLETE', None) if ok else ('REFUSED', 'bad_request'))

    def test_origins_and_world_axis_follow_the_world_source(self):
        body = dict(a=1)
        self.assertIs(protocol.origin_document(body, self.default), body)
        self.assertEqual(protocol.origin_document(body, self.new),
                         dict(a=1, search_tables=PIN.sha256, world_source_binding=self.new.binding_sha256))
        names = list(self.new.vocabulary['species'])
        index = next(i for i, n in enumerate(names) if i and self.new.original.universe_for(n) is not None)
        count = len(self.new.original.universe_for(names[index]).variants)
        view = dict(species=np.array([[index, 0, 0, 0, 0, 0]]), present=np.array([[1, 0, 0, 0, 0, 0]]),
                    belief_mask=np.full((1, 6, 2), 1, np.uint32))
        detached = NS(view=view)
        self.assertIs(protocol._world_axis(detached, self.default), detached)
        with mock.patch.object(protocol, 'replace', lambda d, view: NS(view=view)):
            mask = np.asarray(protocol._world_axis(detached, self.new).view['belief_mask'])
        bits = (1 << count) - 1
        self.assertEqual(mask[0, 0].tolist(), [bits & 0xffffffff, bits >> 32])
        self.assertEqual(mask[0, 1:].tolist(), [[0, 0]] * 5)


if __name__ == '__main__':
    unittest.main()
