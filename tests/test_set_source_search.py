"""The search server's home set source (pokezero.set_source, part 3): the set source the root encoder is built on.

A declared home is read from the served archive before the constructor is built; "default" then means "home" in
gpu_engine.search_world_source, and the constructor, the V2 binding check, requests, responses and READY name it. A server
whose archive declares nothing (home `pinned`) keeps every refusal, constant, request contract and record of before.

Every refusal added here is exercised and its message asserted inside assertRaises, so a removed guard fails the test by
assertion. Stand-ins replace every checkout; the tests that need built checkouts (POKEZERO_SHOWDOWN_ROOT and
POKEZERO_SEARCH_TABLES_ROOT_24C80EEF) skip without them. Expected values are read from the lineage registry
(set_source.LINEAGES) and the search-table registry, never from the object under test. The home record fixtures carry
non-empty contents (a K1 prior of two species, a frozen source of two species, engine namespaces) whose digests are
computed for real; HomeAdversaryTests classifies every public callable of gpu_engine.search_world_source (WORKER-RULES
validator rules 6 to 9).
"""
from collections import UserString
from contextlib import ExitStack, redirect_stderr
from dataclasses import dataclass, fields, replace
from fractions import Fraction
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from pokezero import search_tables as ST
from pokezero import set_source
from gpu_engine import search_world_source as W

DEC = 'sets-24c80eef'
RECORD = set_source.LINEAGES[DEC]
PIN = ST.search_table_pin(DEC)
DEFAULT = ST.search_table_pin('pinned')
IDENTITY = dict(name=DEC, sha256=RECORD.sha256)
ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
NEW_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
# A stand-in registered mechanics revision (the engine's constant is not on main yet, so the real registry is empty): 40 hex
# characters, spelled out here, never the champion's (tests/test_set_source_run.py uses the same stand-in).
REV = '0123456789abcdef0123456789abcdef01234567'
CHAMPION_REVISION = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
MECHANICS_IDENTITY = dict(IDENTITY, mechanics_revision=REV)


def _registered(*revisions):
    from pokezero import mechanics_revision
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


class _Stop(Exception):
    pass


class _Sealed:
    """A stand-in whose only readable attributes are the ones given: reading any other means the code went past the guard
    under test, which fails the test by assertion (not by an incidental error)."""
    def __init__(self, **values):
        self.__dict__.update(values)

    def __getattr__(self, name):
        raise AssertionError(f'read {name!r}: the code went past the guard under test')


def _past(what):
    return AssertionError(f'{what}: the code went past the guard under test')


@dataclass(frozen=True)
class _Meta:
    source_hash: str
    format_id: str = 'gen3randombattle'


@dataclass(frozen=True)
class _Variant:
    variant_id: str
    species: str
    moves: tuple
    ability: str
    item: str


@dataclass(frozen=True)
class _Universe:
    species: str
    level: int
    variants: tuple


@dataclass(frozen=True)
class _Original:
    """A frozen source with the four parts set_source.source_payload reads, with contents."""
    metadata: _Meta
    universes: object
    move_metadata: object
    species_metadata: object


_ALAKAZAM = _Universe('Alakazam', 82, (_Variant('alakazam-0', 'Alakazam', ('psychic', 'recover'), 'Synchronize', 'Leftovers'),
                                       _Variant('alakazam-1', 'Alakazam', ('psychic', 'thunderbolt'), 'Synchronize', '')))
_RAICHU = _Universe('Raichu', 84, (_Variant('raichu-0', 'Raichu', ('thunderbolt',), 'Static', 'Leftovers'),))
GOOD_ORIGINAL = _Original(_Meta(RECORD.source_hash), MappingProxyType({'alakazam': _ALAKAZAM, 'raichu': _RAICHU}),
                          MappingProxyType({'psychic': MappingProxyType({'type': 'Psychic'})}),
                          MappingProxyType({'alakazam': MappingProxyType({'types': ('Psychic',)})}))
ALTERED_ORIGINAL = replace(GOOD_ORIGINAL, universes=MappingProxyType({'alakazam': _ALAKAZAM}))   # same embedded hash
GOOD_PRIOR = MappingProxyType({'alakazam': (Fraction(3, 4), Fraction(1, 4)), 'raichu': (Fraction(1),)})
NAMESPACES = MappingProxyType({'species': ('Alakazam', 'Raichu'), 'moves': ('psychic', 'recover', 'thunderbolt'),
                               'abilities': ('Synchronize', 'Static'), 'items': ('Leftovers',), 'types': ('Psychic', 'Electric')})
# The binding compile_source records for a declared home's own source, spelled out here independently of the module.
BINDING = hashlib.sha256(json.dumps(['pokezero.device-public-source-world-plans.v1', RECORD.source_hash,
                                     RECORD.source_rows_sha256, {k: list(v) for k, v in NAMESPACES.items()},
                                     ['set_source', DEC, RECORD.sha256]],
                                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _home(**changes):
    """A sealed home record of the December lineage (every descriptor field from the registries, a non-empty prior and frozen
    source, the binding spelled out above), with `changes`."""
    home = W.HomePin(DEC, PIN.sha256, RECORD.sha256, RECORD.source_hash, RECORD.source_rows_sha256, GOOD_PRIOR,
                     PIN.k1_prior_sha256, W._team_model_path(DEC), ST.PACK[DEC]['team_model'][1], BINDING, GOOD_ORIGINAL,
                     W._HOME_SEAL)
    return home._replace(**changes)


def _claim(**changes):
    """An unsealed home claim of the December lineage (no binding, original or seal), with `changes`."""
    return _home(binding_sha256=None, original=None, seal=None)._replace(**changes)


def _home_source(home=None, **changes):
    """A bound-source stand-in carrying `home` (default: _home()), its own facts and contents matching the record."""
    home = _home() if home is None else home
    values = dict(source_hash=RECORD.source_hash, source_rows_sha256=RECORD.source_rows_sha256, binding_sha256=BINDING,
                  vocabulary=NAMESPACES, original=GOOD_ORIGINAL, pin=None, home=home)
    values.update(changes)
    return NS(**values)


def _content_ok():
    """The lineage's content digests for the fixtures' content. The fixtures' K1 prior and frozen source are hashed for real
    (set_posterior_law.prior_sha256, set_source.source_payload_sha256); exactly those two real digests are read as the
    lineage's K1 prior and payload digests, and any other content (an altered row, a removed species, another source under
    the same embedded hash) hashes as itself and is refused. No digest is memoised by object identity (every use
    recomputes it), so nothing outlives the patch."""
    from pokezero import set_posterior_law as LAW
    real_prior, real_payload = LAW.prior_sha256, set_source.source_payload_sha256
    good_prior, good_payload = real_prior(GOOD_PRIOR), real_payload(GOOD_ORIGINAL)
    stack = ExitStack()
    stack.enter_context(mock.patch.object(LAW, 'prior_sha256', side_effect=lambda prior: (
        RECORD.k1_prior_sha256 if real_prior(prior) == good_prior else real_prior(prior))))
    stack.enter_context(mock.patch.object(set_source, 'source_payload_sha256', side_effect=lambda source: (
        RECORD.source_payload_sha256 if real_payload(source) == good_payload else real_payload(source))))
    return stack


def _default_source():
    return NS(source_hash=DEFAULT.source_hash, source_rows_sha256=W.DEFAULT_SOURCE_ROWS_SHA256, binding_sha256='d' * 64,
              original=NS(metadata=NS(source_hash=DEFAULT.source_hash)), pin=None)


class HomeRecordTests(unittest.TestCase):
    """The home record is an immutable value, verified at every use against the registries."""

    def test_the_home_identities_come_from_the_lineage_registry(self):
        self.assertEqual(W.home_identity(DEC), IDENTITY)
        self.assertEqual(W.home_source_identity(DEC), (RECORD.source_hash, RECORD.source_rows_sha256))
        self.assertEqual(W.home_source_identity(None), (W.DEFAULT_SOURCE_HASH, W.DEFAULT_SOURCE_ROWS_SHA256))
        self.assertEqual(W.DEFAULT_SOURCE_HASH, DEFAULT.source_hash)
        self.assertEqual(W.KNOWN_NON_DEFAULT, frozenset({PIN.source_hash}))
        self.assertIs(W.known_non_default(None), W.KNOWN_NON_DEFAULT)
        self.assertEqual(W.known_non_default(DEC), frozenset({DEFAULT.source_hash}))
        for name in ('pinned', 'latest', None):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    W.home_identity(name)

    def test_the_home_record_is_an_immutable_value(self):
        home = _home()
        self.assertFalse(hasattr(home, '__dict__'))
        for attempt in (lambda: setattr(home, 'name', 'pinned'), lambda: object.__setattr__(home, 'name', 'pinned')):
            with self.subTest(attempt=attempt), self.assertRaises((AttributeError, TypeError)):
                attempt()
        home.__init__('pinned')
        self.assertEqual(home.name, DEC)
        with self.assertRaises(TypeError):
            home.k1_prior['x'] = ()

    def test_a_verified_home_source_is_a_default_source(self):
        source = _home_source()
        with _content_ok():
            self.assertIs(W.home_of(source), source.home)
            self.assertEqual(W.HomePin.identity(source.home), IDENTITY)
            self.assertEqual(W.HomePin.identity(_claim()), IDENTITY)
            self.assertEqual(W.home_name(source), DEC)
            self.assertIsNone(W.pin_of(source))
            W.refuse_device(source)
            self.assertIsNone(W.request_problem({}, source))
            self.assertEqual(W.request_field(source), {})
        self.assertIsNone(W.home_of(_default_source()))
        self.assertIsNone(W.home_of(object()))

    def test_an_unsealed_altered_or_foreign_home_is_refused_at_every_use(self):
        other = NS(metadata=NS(source_hash=RECORD.source_hash))
        cases = {
            'unsealed': _home_source(_home(seal=None)),
            'another mark': _home_source(_home(seal=object())),
            'pin digest': _home_source(_home(sha256=DEFAULT.sha256)),
            'lineage digest': _home_source(_home(lineage_sha256='0' * 64)),
            'source hash on the record': _home_source(_home(source_hash=DEFAULT.source_hash)),
            'rows on the record': _home_source(_home(source_rows_sha256='0' * 64), source_rows_sha256='0' * 64),
            'prior digest on the record': _home_source(_home(k1_prior_sha256=DEFAULT.k1_prior_sha256)),
            'team model path': _home_source(_home(team_model_path='/elsewhere.json')),
            'team model digest': _home_source(_home(team_model_sha256='0' * 64)),
            'mutable prior': _home_source(_home(k1_prior=dict(GOOD_PRIOR))),
            'a prior row altered under its digest': _home_source(_home(k1_prior=MappingProxyType(dict(GOOD_PRIOR, raichu=(Fraction(1, 2),))))),
            'another source under the same hash': _home_source(_home(original=ALTERED_ORIGINAL), original=ALTERED_ORIGINAL),
            'namespaces altered under the binding': _home_source(vocabulary=MappingProxyType(dict(NAMESPACES, items=('Choice Band',)))),
            'a str-like binding on the source': _home_source(binding_sha256=UserString(BINDING)),
            'not a home record': _home_source(NS(**_home()._asdict())),
            'beside a world pin': _home_source(pin=object()),
            'source hash of the source': _home_source(source_hash=DEFAULT.source_hash),
            'rows of the source': _home_source(source_rows_sha256='0' * 64),
            'binding of the source': _home_source(binding_sha256='c' * 64),
            'unbound record': _home_source(_home(binding_sha256=None), binding_sha256=None),
            'another original': _home_source(original=other),
            'no original': _home_source(_home(original=None), original=None),
            'unknown pin': _home_source(_home(name='pinned')),
        }
        uses = (('home_of', W.home_of), ('pin_of', W.pin_of), ('refuse_device', W.refuse_device),
                ('request_problem', lambda s: W.request_problem({}, s)))
        for label, source in cases.items():
            # beside a world pin, pin_of's own guards refuse first (test_a_world_pin_never_rides_beside_a_home)
            for use, call in (uses[:1] if label == 'beside a world pin' else uses):
                with self.subTest(case=label, use=use), _content_ok():
                    with self.assertRaises(ValueError) as caught:
                        call(source)
                        raise _past(label)
                    self.assertIn('UNVERIFIED_HOME_SET_SOURCE', str(caught.exception))

    def test_a_sealed_prior_must_hash_to_the_lineage_prior(self):
        with mock.patch.object(W, '_original_digest', return_value=RECORD.source_payload_sha256):
            with self.assertRaises(ValueError) as caught:
                W.home_of(_home_source())   # the fixture prior hashes (really) to a digest of its own, not the lineage's
                raise _past('prior digest')
        self.assertIn('UNVERIFIED_HOME_SET_SOURCE', str(caught.exception))

    def test_a_sealed_source_must_hash_to_the_lineage_payload(self):
        with mock.patch.object(W, '_prior_digest', return_value=RECORD.k1_prior_sha256):
            with self.assertRaises(ValueError) as caught:
                W.home_of(_home_source())   # the fixture source hashes (really) to a payload digest of its own
                raise _past('payload digest')
        self.assertIn('UNVERIFIED_HOME_SET_SOURCE', str(caught.exception))

    def test_a_world_pin_never_rides_beside_a_home(self):
        pin = W.WorldPin(DEC, PIN.sha256, PIN.source_hash, 'r', MappingProxyType({}), PIN.k1_prior_sha256,
                         W._team_model_path(DEC), ST.PACK[DEC]['team_model'][1], 'b' * 64, None)
        object.__setattr__(pin, 'verified', W._SEAL)
        source = NS(pin=pin, home=_home(), source_hash=PIN.source_hash, source_rows_sha256='r', binding_sha256='b' * 64,
                    original=None)
        with self.assertRaises(ValueError) as caught:
            W.pin_of(source)
            raise _past('world pin beside a home')
        self.assertIn('does not carry its own verified pin', str(caught.exception))
        source.home = None
        self.assertIs(W.pin_of(source), pin)   # the same pin without a home is admitted (the guard above is the home's)


class CompileGateTests(unittest.TestCase):
    """compile_source's gate: a home claim binds only its own declared set source, never beside a world pin."""

    def test_a_home_claim_binds_only_its_own_source(self):
        raw = NS(metadata=NS(source_hash=RECORD.source_hash))
        claim = _claim()
        stack = _content_ok()
        self.addCleanup(stack.close)
        self.assertIsNone(W.check_compile(raw, RECORD.source_hash, None, claim))
        world = W.WorldPin(DEC, PIN.sha256, PIN.source_hash, 'r', MappingProxyType({}), PIN.k1_prior_sha256,
                           W._team_model_path(DEC), ST.PACK[DEC]['team_model'][1])
        default_raw = NS(metadata=NS(source_hash=DEFAULT.source_hash))
        for label, args in (('beside a world pin', (raw, RECORD.source_hash, world, claim)),
                            ('already sealed', (raw, RECORD.source_hash, None, _home())),
                            ('another source', (default_raw, DEFAULT.source_hash, None, claim)),
                            ('another expected hash', (raw, DEFAULT.source_hash, None, claim)),
                            ('altered descriptor', (raw, RECORD.source_hash, None, claim._replace(lineage_sha256='0' * 64))),
                            ('not a home record', (raw, RECORD.source_hash, None, NS(**claim._asdict()))),
                            ('a prior altered under its digest', (raw, RECORD.source_hash, None,
                             claim._replace(k1_prior=MappingProxyType({'alakazam': GOOD_PRIOR['alakazam']}))))):
            with self.subTest(case=label):
                with self.assertRaises(ValueError) as caught:
                    W.check_compile(*args)
                    raise _past(label)
                self.assertIn('UNVERIFIED_HOME_SET_SOURCE: a home claim binds only its own declared set source', str(caught.exception))

    def test_the_default_gate_is_unchanged(self):
        raw = NS(metadata=NS(source_hash=RECORD.source_hash))
        with self.assertRaises(ValueError) as caught:
            W.check_compile(raw, RECORD.source_hash, None)
        self.assertIn('must be bound by search_world_source.bind', str(caught.exception))
        W.check_compile(NS(metadata=NS(source_hash=DEFAULT.source_hash)), DEFAULT.source_hash, None)

    def test_bind_home_takes_a_name_and_roots_and_loads_once_itself(self):
        self.assertEqual(list(inspect.signature(W.bind_home).parameters),
                         ['name', 'set_source_root', 'mechanics_root', 'metadata'])
        roots = dict(set_source_root='/dec', mechanics_root='/mechanics')
        with mock.patch.object(set_source, 'load_with_vocabulary_document', side_effect=_past('the load')):
            for bad in ('pinned', UserString(DEC), None, 'sets-00000000', [DEC]):
                with self.subTest(name=bad):
                    with self.assertRaises(set_source.SetSourceError):
                        W.bind_home(bad, metadata={}, **roots)
        source = NS(metadata=NS(source_hash=RECORD.source_hash))
        tables = NS(world=NS(source=source, k1_prior={'alakazam': (Fraction(3, 4), Fraction(1, 4)), 'raichu': (1,)},
                             team_model_path=W._team_model_path(DEC)))
        document = set_source.write_declaration(dict(tokens=['species:Alakazam'], oov_buckets=16, aliases={}), DEC)
        seen = {}
        from gpu_engine import device_public_worlds as plans
        from pokezero import v5_contract
        with mock.patch.object(set_source, 'load_with_vocabulary_document',
                               side_effect=lambda *a, **kw: seen.update(load=(a, kw)) or (tables, document)), \
                mock.patch.object(v5_contract, 'source_variant_census',
                                  return_value={'source_rows_sha256': RECORD.source_rows_sha256}), \
                mock.patch('pokezero.determinization.generator_team_rules',
                           return_value=NS(sha256=ST.PACK[DEC]['team_model'][1])), \
                mock.patch.object(plans, 'compile_source', side_effect=lambda *a, **kw: seen.update(compile=(a, kw)) or 'bound'):
            self.assertEqual(W.bind_home(DEC, metadata={'m': 1}, **roots), (tables, document, 'bound'))
        self.assertEqual(seen['load'], ((DEC,), roots))
        args, kwargs = seen['compile']
        self.assertEqual(args, (source, {'m': 1}))
        claim = kwargs.pop('home')
        self.assertEqual(kwargs, dict(expected_source_hash=RECORD.source_hash, expected_source_rows_sha256=RECORD.source_rows_sha256))
        self.assertIs(type(claim), W.HomePin)
        self.assertEqual(tuple(claim), (DEC, PIN.sha256, RECORD.sha256, RECORD.source_hash, RECORD.source_rows_sha256, GOOD_PRIOR,
                                        RECORD.k1_prior_sha256, W._team_model_path(DEC), ST.PACK[DEC]['team_model'][1],
                                        None, None, None))
        self.assertIs(type(claim.k1_prior), MappingProxyType)
        self.assertIs(type(claim.k1_prior['raichu'][0]), Fraction)

    def test_the_bound_source_has_an_optional_home_field(self):
        from gpu_engine import device_public_worlds as plans
        field = {f.name: f for f in fields(plans.Source)}['home']
        self.assertIsNone(field.default)
        self.assertEqual([f.name for f in fields(plans.Source)][-2:], ['pin', 'home'])


def _world_pin_source():
    pin = W.WorldPin(DEC, PIN.sha256, PIN.source_hash, 'r', MappingProxyType({}), PIN.k1_prior_sha256,
                     W._team_model_path(DEC), ST.PACK[DEC]['team_model'][1], 'w' * 64, NS())
    object.__setattr__(pin, 'verified', W._SEAL)
    return NS(pin=pin, source_hash=PIN.source_hash, source_rows_sha256='r', binding_sha256='w' * 64, original=pin.original)


class AdmissionTests(unittest.TestCase):
    """admit / admit_encoder: "default" becomes the encoder's home."""

    def setUp(self):
        self.memo = mock.patch.dict(W._ENCODER_BINDINGS, clear=True)
        self.memo.start()
        self.addCleanup(self.memo.stop)

    def _held(self, encoder, binding):
        W._ENCODER_BINDINGS[id(encoder.original)] = (encoder.original, binding)

    def test_a_home_encoder_is_admitted_against_its_own_catalog(self):
        encoder = _home_source()
        self._held(encoder, None)   # the catalog stand-in has no compiled device binding either: equal
        catalog = NS(source=NS(source_hash=RECORD.source_hash), masks=NS(set_posterior_law=3))
        with _content_ok():
            self.assertEqual(W.admit_encoder(catalog, encoder), [])

    def test_a_home_encoder_refuses_another_catalog_or_an_unverified_record(self):
        encoder = _home_source()
        self._held(encoder, 'home-binding')
        catalog = NS(source=NS(source_hash=RECORD.source_hash), masks=NS(set_posterior_law=3))
        with _content_ok():
            problems = W.admit_encoder(catalog, encoder)
        self.assertEqual(problems, [f'the catalog must be compiled from the genuine encoder source of its home set source {DEC}'])
        problems = W.admit_encoder(catalog, _home_source(_home(seal=None)))
        self.assertEqual(len(problems), 1)
        self.assertIn('UNVERIFIED_HOME_SET_SOURCE', problems[0])
        with _content_ok():   # a verified home whose source's census is not the lineage's (relabelled rows)
            wrong = _home_source(_home(source_rows_sha256='0' * 64), source_rows_sha256='0' * 64)
            self.assertIn('UNVERIFIED_HOME_SET_SOURCE', W.admit_encoder(catalog, wrong)[0])

    def test_the_genuine_encoder_of_a_home_is_its_lineage_values(self):
        source = _home_source()
        self.assertTrue(W._genuine_home_encoder(source, DEC))
        self.assertFalse(W._genuine_home_encoder(source, None))
        self.assertFalse(W._genuine_home_encoder(_home_source(source_rows_sha256='0' * 64), DEC))
        self.assertTrue(W._genuine_home_encoder(_default_source(), None))
        self.assertFalse(W._genuine_home_encoder(_default_source(), DEC))

    def test_a_world_pin_is_admitted_only_beside_the_home_catalog_and_never_as_the_home(self):
        world = _world_pin_source()
        encoder = _home_source()
        self._held(encoder, None)
        dec_catalog = NS(source=NS(source_hash=RECORD.source_hash), masks=NS(set_posterior_law=3))
        default_catalog = NS(source=NS(source_hash=DEFAULT.source_hash), masks=NS(set_posterior_law=3))
        cases = (('the world pin is the home', dict(catalog=dec_catalog, encoder_source=encoder),
                  f'the world pin must not be the home set source {DEC}'),
                 ('the catalog is not the home', dict(catalog=default_catalog, encoder_source=encoder),
                  f'the catalog must be bound to the search tables of its home set source {DEC}'),
                 ('no encoder: the catalog names the home', dict(catalog=dec_catalog),
                  f'the world pin must not be the home set source {DEC}'))
        for label, kwargs, message in cases:
            with self.subTest(case=label), _content_ok():
                with self.assertRaises(ValueError) as caught:
                    W.admit(world, world_prior='law3', **kwargs)
                    raise _past(label)
                self.assertIn(message, str(caught.exception))

    def test_the_default_home_admission_messages_are_unchanged(self):
        world = _world_pin_source()
        default = _default_source()
        self._held(default, 'default-binding')
        catalog = NS(source=NS(source_hash=DEFAULT.source_hash), masks=NS(set_posterior_law=3))
        with self.assertRaises(ValueError) as caught:
            W.admit(world, catalog=catalog, world_prior='law3', encoder_source=default)
        self.assertEqual(str(caught.exception), f'SEARCH_TABLE_MODE_NOT_SUPPORTED ({DEC}): the catalog must be compiled from the '
                                                'genuine default encoder source')
        with self.assertRaises(ValueError) as caught:
            W.admit(world, catalog=NS(source=NS(source_hash='x'), masks=NS(set_posterior_law=3)), world_prior='law3',
                    encoder_source=_home_source(_home(seal=None)))
        self.assertIn('the catalog must be bound to the default search tables', str(caught.exception))
        self.assertEqual(W.admit_encoder(catalog, object()), ['the encoder source must be the genuine default-bound source'])


class RequestTests(unittest.TestCase):
    def test_a_declared_home_serves_only_requests_naming_it_exactly(self):
        self.assertIsNone(W.home_problem({W.HOME_KEY: IDENTITY}, DEC))
        for label, request in (('absent', {}), ('another digest', {W.HOME_KEY: dict(IDENTITY, sha256='0' * 64)}),
                               ('a name only', {W.HOME_KEY: DEC}), ('not a request', None)):
            with self.subTest(case=label):
                self.assertEqual(W.home_problem(request, DEC), f"SET_SOURCE_REQUIRED: this server's root encoder is built on "
                                                                f'set source {DEC}; a request must name it exactly')
        self.assertEqual(W.home_field(DEC), {W.HOME_KEY: IDENTITY})
        self.assertEqual(W.home_field(None), {})
        self.assertIsNone(W.home_problem({W.HOME_KEY: IDENTITY}, None))   # the default never asks (the key stays unexpected)

    def test_a_home_source_refuses_the_default_pin_identity(self):
        with _content_ok():
            problem = W.request_problem({W.REQUEST_KEY: W.compact_identity('pinned')}, _home_source())
        self.assertEqual(problem, f'SEARCH_TABLES_NOT_SERVED: this server serves the search tables of its home set source {DEC}')
        self.assertIsNone(W.request_problem({W.REQUEST_KEY: W.compact_identity('pinned')}, _default_source()))
        self.assertEqual(W.request_problem({W.REQUEST_KEY: W.compact_identity(DEC)}, _default_source()),
                         'SEARCH_TABLES_NOT_SERVED: this server serves the default search tables')


class ProtocolWorldTests(unittest.TestCase):
    """A home source's world tables are its home pin's (sealed), never the module defaults."""

    def test_the_k1_prior_team_model_and_weights_of_a_home_source_are_its_own(self):
        from gpu_engine import phase_d_protocol_world as protocol
        prior = GOOD_PRIOR
        source = _home_source()
        with _content_ok(), \
                mock.patch('pokezero.determinization.generator_team_rules', side_effect=lambda path=None: path), \
                mock.patch.dict(protocol._GENERATOR_WEIGHTS, clear=True):
            self.assertIs(protocol._k1_prior(source), prior)
            self.assertEqual(protocol._team_rules(source), W._team_model_path(DEC))
            self.assertIs(protocol.table_source(source), source)
            self.assertEqual(protocol._generator_weights(source), {'alakazam': (0.75, 0.25), 'raichu': (1.0,)})
            self.assertEqual(list(protocol._GENERATOR_WEIGHTS), [('home', DEC, RECORD.k1_prior_sha256)])
        default = _default_source()
        self.assertIs(protocol.table_source(default), default.original)   # the default: its original, as before
        with mock.patch('pokezero.determinization.generator_team_rules', side_effect=lambda path=None: path):
            self.assertIsNone(protocol._team_rules(default))
            self.assertIsNone(protocol._team_rules(None))

    def test_a_raw_declared_source_never_reads_the_default_tables(self):
        from gpu_engine import phase_d_protocol_world as protocol
        raw = NS(metadata=NS(source_hash=RECORD.source_hash))
        for call in (protocol._k1_prior, protocol._generator_weights):
            with self.subTest(call=call.__name__):
                with self.assertRaises(ValueError) as caught:
                    call(raw)
                    raise _past(call.__name__)
                self.assertIn('UNVERIFIED_SEARCH_TABLE_SOURCE', str(caught.exception))
        with _content_ok(), self.assertRaises(ValueError) as caught:
            protocol._team_rules(_home_source(_home(seal=None)))
            raise _past('team rules')
        self.assertIn('UNVERIFIED_HOME_SET_SOURCE', str(caught.exception))


def _catalog():
    return NS(masks=NS(set_posterior_law=None), source=NS(source_hash=RECORD.source_hash))


class ConstructorTests(unittest.TestCase):
    """ProtocolConstructor: the encoder source carries exactly the declared home; the contract is the home's."""

    def _make(self, source, **extra):
        from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor
        catalog = _catalog()
        return ProtocolConstructor(catalog=catalog, source=source, metadata={}, owning_config=None, count=8,
                                   functions=NS(catalog=catalog), world_prior='archived', **extra)

    def test_a_declared_home_constructor_serves_the_home_contract(self):
        from pokezero.live_protocol_actor import ActorContract
        with _content_ok():
            made = self._make(_home_source(), set_source=DEC)
        self.assertEqual(made.set_source, DEC)
        self.assertEqual(made.actor_contract, ActorContract.for_set_source(DEC))
        self.assertIsNone(made.search_pin)

    def test_the_encoder_source_must_carry_exactly_the_declared_home(self):
        cases = (('a home source served as the default', _home_source(), {}, f"built on set source '{DEC}', but this consumer "
                  "is built on 'pinned'"),
                 ('a default source served as a home', _default_source(), dict(set_source=DEC), "built on set source 'pinned', "
                  f"but this consumer is built on '{DEC}'"),
                 ('the default is never declared', _default_source(), dict(set_source='pinned'), "is never declared"))
        for label, source, extra, message in cases:
            with self.subTest(case=label), _content_ok():
                with self.assertRaises(ValueError) as caught:
                    self._make(source, **extra)
                    raise _past(label)
                self.assertIn(message, str(caught.exception))

    def test_a_home_source_is_its_own_world_source_only(self):
        with _content_ok(), self.assertRaises(ValueError) as caught:
            self._make(_home_source(), encoder_source=_home_source(), set_source=DEC)
            raise _past('separate home world')
        self.assertIn(f"set source '{DEC}': a home source serves as its own world source only", str(caught.exception))

    def test_a_declared_home_refuses_the_modes_not_verified_for_it(self):
        for extra, named in ((dict(joint_generator=True), 'joint generation'), (dict(allow_oracle=True), 'oracle requests'),
                             (dict(experimental_public_level_worlds=True), 'public-level worlds')):
            with self.subTest(mode=named), _content_ok():
                with self.assertRaises(ValueError) as caught:
                    self._make(_home_source(), set_source=DEC, **extra)
                    raise _past(named)
                self.assertIn(f"set source '{DEC}': a declared home does not serve {named}", str(caught.exception))
        from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor
        catalog = _catalog()
        with _content_ok(), self.assertRaises(ValueError) as caught:
            ProtocolConstructor(catalog=catalog, source=_home_source(), metadata={}, owning_config=None, count=8,
                                functions=NS(catalog=catalog), world_prior='joint', set_source=DEC)
            raise _past('joint prior')
        self.assertIn('does not serve joint generation', str(caught.exception))

    def _request(self, **extra):
        from pokezero.phase_d_search_server import SCHEMA
        return dict(dict(schema=SCHEMA, request_id='r', battle_id='b', owner='p1', stream_id=1, decision_index=0, generation=1,
                         prefix_sha256='x', lines=['|request|{}'], own_request_line='|request|{}'), **extra)

    def _bare(self, source, home):
        from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor
        made = object.__new__(ProtocolConstructor)
        made.allow_oracle, made.source, made.set_source = False, source, home
        return made

    def test_prepare_root_requires_the_declared_home_and_keeps_the_default_contract(self):
        from gpu_engine import phase_d_live_worlds as worlds
        with _content_ok():
            home_server = self._bare(_home_source(), DEC)
            with self.assertRaises(worlds.Refusal) as caught:
                home_server.prepare_root(self._request())
                raise _past('missing home')
            self.assertIn('SET_SOURCE_REQUIRED', str(caught.exception))
            with self.assertRaises(worlds.Refusal) as caught:   # exact identity: past the home check, to the address checks
                home_server.prepare_root(self._request(set_source=IDENTITY, stream_id=0))
            self.assertIn('MALFORMED_SEARCH_ADDRESS', str(caught.exception))
        default_server = self._bare(_default_source(), None)
        with self.assertRaises(worlds.Refusal) as caught:   # a default server: the key is unexpected, exactly as before
            default_server.prepare_root(self._request(set_source=IDENTITY))
        self.assertIn('MALFORMED_SEARCH_REQUEST', str(caught.exception))


class LoadInputsTests(unittest.TestCase):
    def test_the_set_source_checkout_goes_with_a_declared_home_only(self):
        from gpu_engine import phase_d_protocol_constructor as C
        for label, args, message in (
                ('a checkout without a home', _Sealed(search_tables=None, search_tables_root=None, set_source=None,
                 set_source_root='/dec'), 'a set-source checkout needs a declared set source'),
                ('a home without its checkout', NS(set_source=DEC, showdown_root='/sd'), f"set source '{DEC}' needs its own "
                 'checkout (set_source_root)'),
                ('the default named', NS(set_source='pinned', set_source_root='/dec'), 'is never declared')):
            with self.subTest(case=label), mock.patch('subprocess.check_output', side_effect=_past('git')):
                with self.assertRaises(ValueError) as caught:
                    C.load_inputs(args)
                    raise _past(label)
                self.assertIn(message, str(caught.exception))

    def _home_args(self):
        return NS(set_source=DEC, set_source_root='/dec', showdown_root='/mechanics', vocabulary='/v.json',
                  expected_vocabulary_sha256='b' * 64, metadata='/m.json', expected_metadata_sha256='a' * 64)

    def _git(self, calls):
        return mock.patch('subprocess.check_output', side_effect=lambda cmd, text: calls.append(cmd) or
                          ('f76228a1354b5d0f307ca2d16101294ad3a2308b\n' if 'rev-parse' in cmd else ''))

    def test_a_declared_home_reads_its_tables_from_its_own_checkout_and_the_mechanics_separately(self):
        from gpu_engine import phase_d_protocol_constructor as C
        git, loads = [], []
        with self._git(git), mock.patch.object(C, 'read_bound', return_value={}), \
                mock.patch.object(set_source, 'load', side_effect=lambda *a, **kw: loads.append((a, kw)) or (_ for _ in ()).throw(_Stop())):
            with self.assertRaises(_Stop):
                C.load_inputs(self._home_args())
        self.assertEqual(loads, [((DEC,), dict(set_source_root='/dec', mechanics_root='/mechanics'))])
        self.assertTrue(git and all('/mechanics' in cmd for cmd in git))   # the clean-revision check is the mechanics checkout's

    def test_load_home_inputs_binds_once_and_holds_the_file_to_the_recomputed_document(self):
        from gpu_engine import phase_d_protocol_constructor as C
        expected = set_source.write_declaration(dict(tokens=['species:Alakazam'], oov_buckets=16, aliases={}), DEC)
        files = {'/v.json': dict(expected, tokens=['species:Raichu']), '/m.json': {'vocabulary': {}}}
        seen = []
        tables = NS(category_vocabulary=_Sealed(), world=_Sealed())
        with self._git([]), mock.patch.object(C, 'read_bound', side_effect=lambda path, digest: files[path]), \
                mock.patch.object(W, 'bind_home', side_effect=lambda *a, **kw: seen.append((a, kw)) or (tables, expected, 'bound')):
            with self.assertRaises(ValueError) as caught:
                C.load_inputs(self._home_args())
                raise _past('the vocabulary document')
        self.assertIn(f"category vocabulary document: not set source '{DEC}''s lineage vocabulary", str(caught.exception))
        self.assertEqual(seen, [((DEC,), dict(set_source_root='/dec', mechanics_root='/mechanics', metadata={'vocabulary': {}}))])

    def test_naming_the_home_as_search_tables_is_refused(self):
        from gpu_engine import phase_d_protocol_constructor as C
        with mock.patch.object(C, 'load_inputs', side_effect=_past('load_inputs')), self.assertRaises(ValueError) as caught:
            C.load_inputs_separated(NS(set_source=DEC, search_tables=DEC, search_tables_root='/dec'))
            raise _past('home as search tables')
        self.assertIn(f"search tables '{DEC}' are the home set source's own", str(caught.exception))
        with mock.patch.object(C, 'load_inputs', return_value=(1, 2, 3, 4)) as load:   # the default tables: the home's own source
            args = NS(set_source=DEC, search_tables='pinned', search_tables_root=None)
            self.assertEqual(C.load_inputs_separated(args), (1, 2, 2, 3, 4))
        load.assert_called_once_with(args)

    def test_the_vocabulary_document_must_be_the_lineage_document(self):
        from gpu_engine import phase_d_protocol_constructor as C
        self.assertFalse(hasattr(C, 'vocabulary_from_lineage_document'))   # private: fed only what load_home_inputs loaded
        vocabulary = NS(size=RECORD.category_vocab_size)
        tables = NS(category_vocabulary=vocabulary)
        expected = set_source.write_declaration(dict(tokens=['a'], oov_buckets=16, aliases={}), DEC)
        with mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value=RECORD.category_vocabulary_sha256):
            self.assertIs(C._lineage_vocabulary(dict(expected), DEC, tables, dict(expected)), vocabulary)
            cases = (('not an object', ['a'], 'a category vocabulary document object required'),
                     ('undeclared', {k: v for k, v in expected.items() if not k.startswith('set_source')},
                      f"built on set source 'pinned', but this consumer is built on '{DEC}'"),
                     ('another row', dict(expected, tokens=['b']), f"not set source '{DEC}''s lineage vocabulary"),
                     ('an extra key', dict(expected, checkpoint_sha256='0' * 64), f"not set source '{DEC}''s lineage vocabulary"))
            for label, document, message in cases:
                with self.subTest(case=label):
                    with self.assertRaises(ValueError) as caught:
                        C._lineage_vocabulary(document, DEC, tables, dict(expected))
                        raise _past(label)
                    self.assertIn(message, str(caught.exception))
        with mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value='0' * 64), \
                self.assertRaises(ValueError) as caught:
            C._lineage_vocabulary(dict(expected), DEC, tables, dict(expected))
            raise _past('vocabulary digest')
        self.assertIn(f"category vocabulary: not set source '{DEC}''s lineage vocabulary", str(caught.exception))


class DeclaredConfigTests(unittest.TestCase):
    """The owning config carries the verified belief source of a declared home; every other config loads as before."""

    def test_the_default_config_is_unchanged_and_loads_from_its_checkout(self):
        from pokezero import local_showdown as L
        names = [f.name for f in fields(L.LocalShowdownConfig)]
        self.assertNotIn('declared_set_source', names)
        self.assertNotIn('declared_belief_source', names)
        config = L.LocalShowdownConfig(showdown_root='/sd', set_belief_source=True)
        with mock.patch.object(L, 'load_gen3_randbat_source_cached', return_value='default-source') as load:
            self.assertEqual(L._belief_source_of(config), 'default-source')
        load.assert_called_once_with(config.resolved_showdown_root())

    def test_a_declared_config_needs_its_own_verified_source(self):
        from pokezero import local_showdown as L
        stack = _content_ok()
        self.addCleanup(stack.close)
        source = GOOD_ORIGINAL
        config = L.DeclaredSourceConfig(showdown_root='/sd', set_belief_source=True, declared_set_source=DEC,
                                        declared_belief_source=source)
        with mock.patch.object(L, 'load_gen3_randbat_source_cached', side_effect=_past('the cached default loader')):
            self.assertIs(L._belief_source_of(config), source)
        cases = (('another source', dict(declared_belief_source=NS(metadata=NS(source_hash=DEFAULT.source_hash)))),
                 ('other content under the same hash', dict(declared_belief_source=ALTERED_ORIGINAL)),
                 ('unreadable content under the same hash', dict(declared_belief_source=NS(metadata=NS(source_hash=RECORD.source_hash)))),
                 ('no source', dict(declared_belief_source=None)), ('belief source off', dict(set_belief_source=False)))
        for label, change in cases:
            values = dict(showdown_root='/sd', set_belief_source=True, declared_set_source=DEC, declared_belief_source=source)
            values.update(change)
            with self.subTest(case=label):
                with self.assertRaises(ValueError) as caught:
                    L.DeclaredSourceConfig(**values)
                    raise _past(label)
                self.assertIn(f"declared set source '{DEC}': the config needs its own verified belief source", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            L.DeclaredSourceConfig(showdown_root='/sd', set_belief_source=True, declared_set_source='pinned',
                                   declared_belief_source=source)
        self.assertIn('is never declared', str(caught.exception))
        object.__setattr__(config, 'declared_belief_source', ALTERED_ORIGINAL)   # same embedded hash, other content
        # changed after construction: refused at its use
        with mock.patch.object(L, 'load_gen3_randbat_source_cached', side_effect=_past('the cached default loader')), \
                self.assertRaises(ValueError) as caught:
            L._belief_source_of(config)
            raise _past('changed config')
        self.assertIn('needs its own verified belief source', str(caught.exception))


class EvaluatorTests(unittest.TestCase):
    """check_v2_binding and load_v2 bind the archive's set source to the catalog's home."""

    def test_an_archive_whose_set_source_is_not_the_catalogs_home_is_refused_by_name(self):
        from gpu_engine import champion_evaluator as E
        declared = set_source.write_declaration({}, DEC)
        cases = (('a declared archive on a default catalog', declared, DEFAULT.source_hash,
                  f"built on set source '{DEC}', but this consumer is built on 'pinned'"),
                 ('a default archive on a home catalog', {}, RECORD.source_hash,
                  f"built on set source 'pinned', but this consumer is built on '{DEC}'"))
        for label, meta, catalog_hash, message in cases:
            evaluator = NS(meta=meta, config=NS(category_vocab_size=0))
            catalog = NS(source=NS(source_hash=catalog_hash), vocabulary=NS(size=0), masks=NS(self_moves=False))
            with self.subTest(case=label), \
                    mock.patch('pokezero.live_protocol_actor._vocab_sha', side_effect=_past('vocabulary')):
                with self.assertRaises(ValueError) as caught:
                    E.check_v2_binding(evaluator, catalog)
                    raise _past(label)
                self.assertIn(message, str(caught.exception))
                self.assertIn("the search encoder catalog's home set source", str(caught.exception))

    def test_a_declared_archive_is_held_to_its_own_vocabulary(self):
        from gpu_engine import champion_evaluator as E
        from pokezero.live_protocol_actor import ActorContract
        evaluator = NS(meta=set_source.write_declaration({}, DEC), config=NS(category_vocab_size=RECORD.category_vocab_size))
        catalog = NS(source=NS(source_hash=RECORD.source_hash), vocabulary=NS(size=RECORD.category_vocab_size),
                     masks=NS(self_moves=False))
        champion = ActorContract.champion()
        with mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value=champion.category_vocab_sha256), \
                mock.patch('pokezero.live_protocol_actor._mask_values', return_value=champion.feature_masks), \
                self.assertRaises(ValueError) as caught:
            E.check_v2_binding(evaluator, catalog)
            raise _past('the champion vocabulary')
        self.assertIn("category vocabulary is not the V2 archive's", str(caught.exception))
        with mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value=RECORD.category_vocabulary_sha256), \
                mock.patch('pokezero.live_protocol_actor._mask_values', return_value=champion.feature_masks):
            self.assertTrue(E.check_v2_binding(evaluator, catalog))

    def test_load_v2_passes_the_home_to_the_loader_and_the_default_call_is_unchanged(self):
        from gpu_engine import champion_evaluator as E, v5_model
        seen = []
        kwargs = dict(expected_archive_sha256='a' * 64, expected_checkpoint_sha256='c' * 64,
                      expected_category_vocabulary_sha256='b' * 64, expected_label_vocabulary_sha256='d' * 64)
        with mock.patch.object(v5_model, 'load', side_effect=lambda path, **kw: seen.append(kw) or (_ for _ in ()).throw(_Stop())):
            for extra in ({}, dict(expected_set_source=DEC)):
                with self.assertRaises(_Stop):
                    E.load_v2('a.npz', **kwargs, **extra)
        self.assertEqual(seen[0], dict(kwargs, enable_v5=True))
        self.assertEqual(seen[1], dict(kwargs, enable_v5=True, expected_set_source=DEC))

    def test_load_v2_from_arguments_serves_the_resolved_home(self):
        from gpu_engine import champion_evaluator as E
        seen = {}
        args = NS(v2_archive='a.npz', v2_archive_sha256='a' * 64, v2_checkpoint_sha256='c' * 64,
                  v2_label_vocabulary_sha256='d' * 64, v2_precision='bf16', set_posterior_law=None, set_source=DEC)
        with mock.patch.object(E, 'load_v2', side_effect=lambda path, **kw: seen.update(load=kw) or 'ev'), \
                mock.patch.object(E, 'check_v2_declarations', side_effect=lambda ev, cat, **kw: seen.update(declarations=kw)), \
                mock.patch.object(E, 'check_v2_self_moves'), mock.patch.object(E, 'check_v2_binding'), \
                mock.patch('pokezero.v5_phasec.category_binding', return_value='b' * 64):
            E.load_v2_from_arguments(args, NS(vocabulary=None))
            self.assertEqual((seen['load'].get('expected_set_source'), seen['declarations'].get('set_source')), (DEC, DEC))
            E.load_v2_from_arguments(NS(vars(args), set_source=None), NS(vocabulary=None))
            self.assertNotIn('expected_set_source', seen['load'])
            self.assertNotIn('set_source', seen['declarations'])

    def test_the_served_law_is_bound_to_the_home(self):
        from gpu_engine import champion_evaluator as E
        from pokezero import posterior_law_flag as law
        with self.assertRaises(ValueError) as caught:
            E.check_v2_declarations(NS(meta={}), NS(masks=NS(set_posterior_law=None)), set_source='pinned')
            raise _past('served set source')
        self.assertIn('is never declared', str(caught.exception))
        meta = law.write_declaration({}, *law.run_declaration(3))   # an April-bound law
        with self.assertRaises(ValueError):
            E.check_v2_declarations(NS(meta=meta), NS(masks=NS(set_posterior_law=2)), set_posterior_law=2, set_source=DEC)


class ServingSearchTests(unittest.TestCase):
    """DepthNLiveSearch: a declared home's requests name it, its responses and warmups carry it."""

    def _search(self, home, past=False):
        """A search stand-in; its _mode (the step after every request check) raises _Stop, or fails the test when `past`."""
        from gpu_engine import depthn_live_search as live
        search = object.__new__(live.DepthNLiveSearch)
        search.rung = 'DN2W32'
        search.constructor = NS(source=_default_source(), set_source=home, allow_oracle=False, world_prior='archived')
        search._response = lambda request_id, n: {}
        search._mode = lambda request: (_ for _ in ()).throw(_past('the request checks') if past else _Stop())
        return search

    def _request(self, **extra):
        from gpu_engine import depthn_live_search as live
        return dict(schema=live.SCHEMA, request_id='r', battle_id='b', owner='p1', stream_id=1, decision_index=0, generation=1,
                    prefix_sha256='x', lines=[], own_request_line='', rung='DN2W32', budget_seconds=1., **extra)

    def test_a_declared_home_refuses_a_request_not_naming_it(self):
        search = self._search(DEC, past=True)
        for label, request in (('absent', self._request()), ('another', self._request(set_source=dict(IDENTITY, sha256='0' * 64)))):
            with self.subTest(case=label):
                row, problem = search._admit(request, 1)
                self.assertIn('SET_SOURCE_REQUIRED', problem)
        with self.assertRaises(_Stop):   # exact: past every request check, to the mode
            self._search(DEC)._admit(self._request(set_source=IDENTITY), 1)

    def test_a_default_server_keeps_its_request_contract(self):
        row, problem = self._search(None, past=True)._admit(self._request(set_source=IDENTITY), 1)
        self.assertEqual(problem, 'MALFORMED_REQUEST: missing ; unexpected set_source')
        with self.assertRaises(_Stop):
            self._search(None)._admit(self._request(), 1)

    def test_responses_carry_the_home_and_requests_pass_it_on(self):
        from gpu_engine import depthn_live_search as live
        self.assertEqual(self._search(DEC)._world_prior_field(), dict(set_source=IDENTITY))
        self.assertEqual(self._search(None)._world_prior_field(), {})
        request = self._request(set_source=IDENTITY)
        self.assertEqual(live.protocol_request(request)['set_source'], IDENTITY)
        self.assertNotIn('set_source', live.protocol_request(self._request()))


class ClientTests(unittest.TestCase):
    def test_the_client_sends_its_home_and_requires_it_echoed(self):
        from pokezero import depthn_live_actor as live
        self.assertIsNone(live.request_set_source(None))
        self.assertEqual(dict(live.request_set_source(DEC)), IDENTITY)
        for name in ('pinned', 'latest'):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    live.request_set_source(name)
        client = live.Client('127.0.0.1', 9, rung='DN2W32', set_source=DEC)
        self.assertEqual(client.tables(), dict(set_source=IDENTITY))
        self.assertEqual(live.Client('127.0.0.1', 9, rung='DN2W32').tables(), {})
        request = dict(request_id='r', set_source=IDENTITY)
        from pokezero.phase_d_search_server import SCHEMA
        for label, response in (('absent', dict(schema=SCHEMA, request_id='r', rung='DN2W32', status='COMPLETE')),
                                ('another', dict(schema=SCHEMA, request_id='r', rung='DN2W32', status='COMPLETE',
                                                 set_source=dict(IDENTITY, sha256='0' * 64)))):
            with self.subTest(case=label):
                with self.assertRaises(ValueError) as caught:
                    client._check(response, request)
                    raise _past(label)
                self.assertIn('response set source differs from the request', str(caught.exception))

    def test_the_search_factory_takes_the_home_from_the_raw_factory_only(self):
        from pokezero import websocket_owning as WO
        from pokezero.live_protocol_actor import ActorContract
        declared = replace(ActorContract.for_set_source(DEC), checkpoint_sha256='c' * 64, model_config_sha256='d' * 64,
                           set_posterior_law=3)
        self.assertEqual(WO._search_home(NS(contract=declared), {}), (DEC, None))
        self.assertEqual(WO._search_home(NS(contract=ActorContract.champion()), {}), (None, None))
        self.assertEqual(WO._search_home(NS(), {}), (None, None))
        cases = (('a client option', NS(contract=declared), dict(set_source=DEC), "it is not a client option"),
                 ('another mechanics revision', NS(contract=replace(declared, showdown_revision='0' * 40)), {},
                  f"the raw factory's contract is not set source '{DEC}''s"),
                 ('another token vocabulary', NS(contract=replace(declared, token_type_vocab_size=17)), {},
                  f"the raw factory's contract is not set source '{DEC}''s"),
                 ('not a contract', NS(contract=NS(**vars(declared))), {}, f"the raw factory's contract is not set source '{DEC}''s"))
        for label, raw, options, message in cases:
            with self.subTest(case=label):
                with self.assertRaises(WO.Refused) as caught:
                    WO._search_home(raw, options)
                    raise _past(label)
                self.assertIn(message, str(caught.exception))
                self.assertEqual(caught.exception.cause, 'set_source')


def _archive(directory, metadata):
    path = Path(directory) / f'a{len(list(Path(directory).iterdir()))}.npz'
    np.savez(path, metadata_json=np.frombuffer(json.dumps(metadata).encode(), np.uint8))
    return str(path)


class ServerTests(unittest.TestCase):
    """scripts/depthn_live_server: the home is read from the archive before anything is built."""

    @classmethod
    def setUpClass(cls):
        from scripts import depthn_live_server as S
        cls.S = S

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.declared = _archive(self.directory.name, set_source.write_declaration(dict(schema='x'), DEC))
        self.default = _archive(self.directory.name, dict(schema='x'))
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('JAX_COMPILATION_CACHE_DIR', None)

    def args(self, **values):
        return NS(**dict(dict(v2_archive=self.declared, set_source=None, set_source_root='/dec', search_tables='pinned',
                              compilation_cache='/c'), **values))

    def test_the_home_is_the_archives_declaration(self):
        S = self.S
        args = self.args()
        self.assertEqual(S.resolve_set_source(args), DEC)
        self.assertEqual(args.set_source, DEC)
        self.assertEqual(S.resolve_set_source(self.args(set_source=DEC)), DEC)
        plain = self.args(v2_archive=self.default, set_source_root=None)
        self.assertIsNone(S.resolve_set_source(plain))
        self.assertIsNone(plain.set_source)
        self.assertIsNone(S.resolve_set_source(NS(v2_archive=None)))
        self.assertEqual(S.archive_home(self.declared), DEC)

    def test_every_start_up_refusal_names_what_differs(self):
        S = self.S
        cases = (('--set-source differs', self.args(v2_archive=self.default, set_source=DEC, set_source_root=None),
                  f"--v2-archive: built on set source 'pinned', but this consumer is built on '{DEC}'"),
                 ('no checkout', self.args(set_source_root=None), f"--v2-archive declares set source '{DEC}': --set-source-root"),
                 ('a checkout without a declaration', self.args(v2_archive=self.default),
                  '--set-source-root needs a --v2-archive that declares a set source'),
                 ('inherited cache', self.args(compilation_cache=None), f"set source '{DEC}': a persistent compilation cache"),
                 ('the home as search tables', self.args(search_tables=DEC), f"--search-tables {DEC} is the home set source's own"),
                 ('a tampered declaration', self.args(v2_archive=_archive(self.directory.name, dict(set_source=DEC,
                  set_source_sha256='0' * 64))), 'lineage digest other than the registered one'))
        with mock.patch.dict(os.environ, {'JAX_COMPILATION_CACHE_DIR': '/inherited'}):
            for label, args, message in cases:
                with self.subTest(case=label):
                    with self.assertRaises(ValueError) as caught:
                        S.resolve_set_source(args)
                        raise _past(label)
                    self.assertIn(message, str(caught.exception))
                self.assertIsNone(getattr(args, 'set_source', None) if label != '--set-source differs' else None)

    def test_the_flags_go_with_a_v2_archive(self):
        S = self.S
        parser = S.parser()
        self.assertEqual((parser.get_default('set_source'), parser.get_default('set_source_root')), (None, None))
        S.check_set_source_arguments(parser, NS(v2_archive=None, set_source=None, set_source_root=None))
        S.check_set_source_arguments(parser, NS(v2_archive='a.npz', set_source=DEC, set_source_root='/dec'))
        for args, message in ((NS(v2_archive=None, set_source=DEC, set_source_root=None), '--set-source and --set-source-root go '
                               'with --v2-archive'),
                              (NS(v2_archive=None, set_source=None, set_source_root='/dec'), 'go with --v2-archive'),
                              (NS(v2_archive='a.npz', set_source='pinned', set_source_root=None), 'is never declared')):
            err = io.StringIO()
            with self.subTest(args=vars(args)):
                with redirect_stderr(err), self.assertRaises(SystemExit):
                    S.check_set_source_arguments(parser, args)
                    raise _past('flags')
                self.assertIn(message, err.getvalue())
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            S.check_search_tables_arguments(parser, NS(search_tables=DEC, search_tables_root='/dec', set_source=DEC,
                                                       set_posterior_law=3))
            raise _past('home as search tables')
        self.assertIn(f"--search-tables {DEC} is the home set source's own", err.getvalue())

    def test_the_home_travels_to_workers_requests_records_and_its_own_cache(self):
        S = self.S
        argv = ['--showdown-root', '/sd', '--node-binary', '/node', '--metadata', '/m.json', '--expected-metadata-sha256', 'a' * 64,
                '--vocabulary', '/v.json', '--expected-vocabulary-sha256', 'b' * 64, '--port', '1', '--warmup-requests', '/w.jsonl']
        payloads = []
        for home, root in ((None, None), (DEC, '/dec')):
            args = S.parser().parse_args(argv)
            args.prepare_workers, args.prepare_cpus, args.compilation_cache = 2, None, None
            args.set_source, args.set_source_root = home, root
            class Pool:
                def __init__(self, *a, **kw):payloads.append(a[1])
                def start(self, wait):return self
            with mock.patch('gpu_engine.prepare_pool.PreparePool', Pool), \
                    mock.patch.object(S, 'warm_in_requests', return_value=()):
                S.make_pool(args)
        self.assertNotIn('set_source', payloads[0])
        self.assertNotIn('set_source_root', payloads[0])
        self.assertEqual([k for k in payloads[1] if k not in S.SET_SOURCE_ARGUMENTS], list(payloads[0]))
        self.assertEqual((payloads[1].get('set_source'), payloads[1].get('set_source_root')), (DEC, '/dec'))
        self.assertEqual(S.set_source_record(NS(set_source=DEC)), dict(set_source=IDENTITY))
        self.assertEqual(S.set_source_record(NS(set_source=None)), {})
        self.assertEqual(S.set_source_record(NS()), {})
        sub = f'set-source-{DEC}-{RECORD.sha256[:16]}'
        self.assertEqual(S.compilation_cache_dir(NS(compilation_cache='/c', search_tables='pinned', set_source=DEC)), f'/c/{sub}')
        self.assertEqual(S.compilation_cache_dir(NS(compilation_cache='/c', search_tables='pinned', set_source=None)), '/c')
        self.assertEqual(S.compilation_cache_dir(NS(compilation_cache='/c', search_tables='pinned')), '/c')
        rows = [dict(battle_id='b', owner='p1', stream_id=1, decision_index=0, generation=1, prefix_sha256='x', lines=['|request|{}'],
                     own_request_line='|request|{}')]
        with mock.patch.object(S, 'read_requests', return_value=rows), mock.patch.object(S, 'read_warm_in', return_value=()):
            self.assertEqual(S.warm_in_requests(NS(warmup_requests='w', search_tables='pinned', set_source=DEC))[0][0]['set_source'],
                             IDENTITY)
            self.assertNotIn('set_source', S.warm_in_requests(NS(warmup_requests='w', search_tables='pinned'))[0][0])

    def test_build_constructor_names_the_home_only_when_declared(self):
        S = self.S
        from gpu_engine import phase_d_protocol_constructor as C
        seen = []
        args = NS(rung='DN2W8', seed=1, saved_root_admission=True)
        with mock.patch.object(C, 'load_inputs_separated', return_value=('cat', 'src', 'src', 'meta', 'cfg')), \
                mock.patch.object(C, 'ProtocolConstructor', side_effect=lambda **kw: seen.append(kw)):
            S.build_constructor(args)
            S.build_constructor(NS(vars(args), set_source=DEC))
        self.assertNotIn('set_source', seen[0])
        self.assertEqual(seen[1].get('set_source'), DEC)
        self.assertEqual({k: v for k, v in seen[1].items() if k != 'set_source'}, seen[0])

    def test_main_reads_the_home_before_any_worker_or_constructor(self):
        S = self.S
        order = []
        with mock.patch.object(S, 'options', return_value=NS(warmup_requests='w')), \
                mock.patch.object(S, 'resolve_set_source', side_effect=lambda a: order.append('home')), \
                mock.patch.object(S, 'read_requests', side_effect=lambda p: order.append('requests')), \
                mock.patch.object(S, 'read_warm_in', side_effect=lambda a: order.append('warm')), \
                mock.patch.object(S, 'make_pool', side_effect=lambda a: order.append('pool') or None), \
                mock.patch.object(S, 'build', side_effect=lambda a: order.append('build') or (_ for _ in ()).throw(_Stop())):
            with self.assertRaises(_Stop):
                S.main([])
        self.assertEqual(order, ['home', 'requests', 'warm', 'pool', 'build'])


class HomeAdversaryTests(unittest.TestCase):
    """WORKER-RULES validator rules 6 to 9 for gpu_engine.search_world_source, by construction. PUBLIC classifies EVERY public
    callable of the module explicitly, with its exact parameter names (no name or annotation heuristic): a callable missing
    from it, an extra one, or a changed signature fails the test. Every taker of a home record (an unsealed claim, or a sealed
    record carried by a bound source) and HomePin's own identity() are fed every malformed generator and must raise exactly
    PinRefusal: never another exception type, never a returned value. Every taker of a home name must raise exactly
    SetSourceError (the lineage registry's refusal) for every malformed name, before any checkout is read. Exemptions are
    listed with their reasons. The positive fixtures are complete (non-empty prior, frozen source and namespaces), and the
    content cases alter CONTENT under a kept digest."""

    HOME_FIELDS = ('name', 'sha256', 'lineage_sha256', 'source_hash', 'source_rows_sha256', 'k1_prior', 'k1_prior_sha256',
                   'team_model_path', 'team_model_sha256', 'binding_sha256', 'original', 'seal')
    # name -> (kind, parameter names, note). Kinds: 'refusal' the module's refusal type; 'home record' the record type (its
    # own methods are fed every malformed record); 'home source' takes a bound source that may carry a home record; 'home
    # claim' takes an unsealed home claim; 'home name' takes a declared home's name (where the parameter is `home`, None is
    # the default home and is served); 'unchanged' existed before the home set source and takes no home record (reason).
    PUBLIC = {
        'PinRefusal': ('refusal', None, 'the refusal type'),
        'WorldPin': ('unchanged', ('name', 'sha256', 'source_hash', 'source_rows_sha256', 'k1_prior', 'k1_prior_sha256',
                                   'team_model_path', 'team_model_sha256', 'binding_sha256', 'original'),
                     "unchanged: another search-table pin's world record; not a taker of a home record"),
        'compact_identity': ('unchanged', ('name',), "unchanged: a search-table pin's identity from the search-table "
                                                    'registry; not a taker of a home record'),
        'seal': ('unchanged', ('claim', 'original', 'census', 'binding_sha256'),
                 'unchanged: seals a world pin claim; not a taker of a home record'),
        'bind': ('unchanged', ('name', 'showdown_root', 'metadata', 'cache_dir'),
                 "unchanged: binds another search-table pin's world source by name; not a taker of a home record"),
        'HomePin': ('home record', HOME_FIELDS, 'its own identity() is fed every malformed record below'),
        'home_identity': ('home name', ('name',), ''),
        'home_source_identity': ('home name', ('home',), ''),
        'known_non_default': ('home name', ('home',), ''),
        'home_field': ('home name', ('home', 'mechanics_revision'), 'mechanics_revision: HomeMechanicsTests'),
        'home_problem': ('home name', ('request', 'home', 'mechanics_revision'), 'mechanics_revision: HomeMechanicsTests'),
        'bind_home': ('home name', ('name', 'set_source_root', 'mechanics_root', 'metadata'), 'loads the home itself'),
        'home_of': ('home source', ('source',), ''),
        'home_name': ('home source', ('source',), ''),
        'pin_of': ('home source', ('source',), ''),
        'refuse_device': ('home source', ('source',), ''),
        'request_field': ('home source', ('source',), ''),
        'request_problem': ('home source', ('request', 'source'), ''),
        'admit': ('home source', ('source', 'catalog', 'world_prior', 'encoder_source', 'joint_plan', 'law_state', 'truth',
                                  'condition', 'experimental_public_level_worlds', 'joint_generator', 'allow_oracle'), ''),
        'admit_encoder': ('home source', ('catalog', 'encoder_source'),
                          'EXEMPT from raising: it reports problems by contract (admit and from_b2 raise them); every '
                          'generator must make it report the UNVERIFIED_HOME_SET_SOURCE problem'),
        'check_compile': ('home claim', ('source', 'expected_source_hash', 'world_pin', 'home'), ''),
        'seal_home': ('home claim', ('claim', 'original', 'census', 'binding_sha256'), ''),
    }
    # HomePin's own public attributes besides its fields; tuple's count and index read no identity.
    RECORD_METHODS = {'identity': 'validates self first (_verified_home)', 'count': "tuple's own; reads no identity",
                      'index': "tuple's own; reads no identity"}
    HEX = (('sha256', 64), ('lineage_sha256', 64), ('source_hash', 16), ('source_rows_sha256', 64), ('k1_prior_sha256', 64),
           ('team_model_sha256', 64))

    def setUp(self):
        stack = _content_ok()
        self.addCleanup(stack.close)
        memo = mock.patch.dict(W._ENCODER_BINDINGS, clear=True)
        memo.start()
        self.addCleanup(memo.stop)
        # The genuine encoder's compiled binding, held (the catalog stand-ins have none either): admit_encoder never
        # compiles the fixture source; every malformed case is refused before this memo is read.
        W._ENCODER_BINDINGS[id(GOOD_ORIGINAL)] = (GOOD_ORIGINAL, None)

    def assert_refused(self, label, call, expected=W.PinRefusal, marker=None):
        with self.subTest(case=label):
            try:
                value = call()
            except Exception as error:   # noqa: BLE001 - the point of the test
                if type(error) is not expected:
                    self.fail(f'{label}: raised {type(error).__name__}, not {expected.__name__}: {error}')
                if marker is not None:
                    self.assertIn(marker, str(error), label)
                return
            self.fail(f'{label}: returned {value!r} instead of refusing')

    def test_every_public_callable_is_classified_with_its_exact_parameters(self):
        found = {name: value for name, value in vars(W).items()
                 if not name.startswith('_') and callable(value) and getattr(value, '__module__', None) == W.__name__}
        self.assertEqual(sorted(found), sorted(self.PUBLIC))
        for name, value in found.items():
            if inspect.isclass(value) and issubclass(value, Exception):
                continue
            with self.subTest(callable=name):
                self.assertEqual(tuple(inspect.signature(value).parameters), self.PUBLIC[name][1])
        self.assertEqual(W.HomePin._fields, self.HOME_FIELDS)
        self.assertEqual({n for n in dir(W.HomePin) if not n.startswith('_')} - set(self.HOME_FIELDS), set(self.RECORD_METHODS))

    def records(self, good):
        """Every malformed home record made from `good` (a sealed record or an unsealed claim)."""
        class Sub(W.HomePin):
            pass

        def over_long_mutated():
            record = tuple.__new__(W.HomePin, (*good, ['extra']))
            record[-1].append('mutated')
            return record

        def prior(**rows):
            return MappingProxyType({**dict(GOOD_PRIOR), **rows})

        out = {'over-long': lambda: tuple.__new__(W.HomePin, (*good, ['extra'])),
               'over-long, extra mutated': over_long_mutated,
               'shortened': lambda: tuple.__new__(W.HomePin, tuple(good)[:-1]),
               'subclass': lambda: tuple.__new__(Sub, tuple(good)),
               'a plain tuple': lambda: tuple(good),
               'a stand-in with the fields': lambda: NS(**good._asdict()),
               'an empty name': lambda: good._replace(name=''),
               'a name with a space': lambda: good._replace(name='sets 24c80eef'),
               'an empty team model path': lambda: good._replace(team_model_path=''),
               'another seal': lambda: good._replace(seal=object()),
               'a bool seal': lambda: good._replace(seal=True),
               'substituted: the default pin digest': lambda: good._replace(sha256=DEFAULT.sha256),
               'substituted: another lineage digest': lambda: good._replace(lineage_sha256='0' * 64),
               'substituted: the default source hash': lambda: good._replace(source_hash=DEFAULT.source_hash),
               'substituted: other rows': lambda: good._replace(source_rows_sha256='0' * 64),
               'substituted: the default prior digest': lambda: good._replace(k1_prior_sha256=DEFAULT.k1_prior_sha256),
               'substituted: another team model path': lambda: good._replace(team_model_path='/elsewhere.json'),
               'substituted: another team model digest': lambda: good._replace(team_model_sha256='0' * 64),
               'substituted: the default name': lambda: good._replace(name='pinned'),
               'substituted: an unregistered name': lambda: good._replace(name='sets-00000000'),
               'prior: a dict': lambda: good._replace(k1_prior=dict(GOOD_PRIOR)),
               'prior: empty': lambda: good._replace(k1_prior=MappingProxyType({})),
               'prior: an int key': lambda: good._replace(k1_prior=MappingProxyType({**dict(GOOD_PRIOR), 7: (Fraction(1),)})),
               'prior: a str-like key': lambda: good._replace(k1_prior=MappingProxyType(
                   {UserString('alakazam'): GOOD_PRIOR['alakazam'], 'raichu': GOOD_PRIOR['raichu']})),
               'prior: an empty row': lambda: good._replace(k1_prior=prior(raichu=())),
               'prior: a list row': lambda: good._replace(k1_prior=prior(raichu=[Fraction(1)])),
               'prior: an int in a row': lambda: good._replace(k1_prior=prior(raichu=(1,))),
               'prior: a float in a row': lambda: good._replace(k1_prior=prior(raichu=(1.0,))),
               'content under its digest: a prior species removed': lambda: good._replace(
                   k1_prior=MappingProxyType({'alakazam': GOOD_PRIOR['alakazam']})),
               'content under its digest: a prior row changed': lambda: good._replace(
                   k1_prior=prior(alakazam=(Fraction(1, 2), Fraction(1, 2))))}
        for field in self.HOME_FIELDS:
            value = getattr(good, field)
            if type(value) is str:
                out[f'a str-like {field}'] = lambda f=field, v=value: good._replace(**{f: UserString(v)})
                out[f'a bool {field}'] = lambda f=field: good._replace(**{f: True})
        for field, length in self.HEX + ((('binding_sha256', 64),) if good.seal is not None else ()):
            value = getattr(good, field)
            out[f'an empty {field}'] = lambda f=field: good._replace(**{f: ''})
            out[f'an upper-case {field}'] = lambda f=field, v=value: good._replace(**{f: v.upper()})
            out[f'{field} one character longer'] = lambda f=field, v=value: good._replace(**{f: v + '0'})
            out[f'{field} not hex'] = lambda f=field, v=value: good._replace(**{f: 'g' + v[1:]})
        if good.seal is None:
            out.update({'a seal without a binding or original': lambda: good._replace(seal=W._HOME_SEAL),
                        'a binding on a claim': lambda: good._replace(binding_sha256=BINDING),
                        'an original on a claim': lambda: good._replace(original=GOOD_ORIGINAL)})
        else:
            out.update({'sealed without a binding': lambda: good._replace(binding_sha256=None),
                        'sealed without an original': lambda: good._replace(original=None),
                        'unsealed with a binding and an original': lambda: good._replace(seal=None),
                        'content under its digest: another source under the same hash': lambda: good._replace(original=ALTERED_ORIGINAL),
                        'content under its digest: an unreadable source': lambda: good._replace(
                            original=NS(metadata=NS(source_hash=RECORD.source_hash)))})
        return out

    def sources(self):
        """Every malformed bound source: one carrying each malformed sealed record (its own facts otherwise matching), and a
        genuine record carried by a source whose own facts or content differ."""
        out = {f'record: {label}': (lambda make=make: _home_source(make(), original=GOOD_ORIGINAL))
               for label, make in self.records(_home()).items()}
        out.update({
            'source: beside a world pin': lambda: _home_source(pin=object()),
            'source: another source hash': lambda: _home_source(source_hash=DEFAULT.source_hash),
            'source: a str-like source hash': lambda: _home_source(source_hash=UserString(RECORD.source_hash)),
            'source: other rows': lambda: _home_source(source_rows_sha256='0' * 64),
            'source: a str-like binding': lambda: _home_source(binding_sha256=UserString(BINDING)),
            'source: another binding': lambda: _home_source(binding_sha256='c' * 64),
            'source: namespaces altered under the binding': lambda: _home_source(
                vocabulary=MappingProxyType(dict(NAMESPACES, moves=('psychic', 'recover')))),
            'source: no namespaces': lambda: _home_source(vocabulary=None),
            'source: another original object, equal content': lambda: _home_source(original=replace(GOOD_ORIGINAL)),
            'source: an original of another hash': lambda: _home_source(original=replace(GOOD_ORIGINAL, metadata=_Meta(DEFAULT.source_hash))),
        })
        return out

    def test_the_positive_fixtures_are_admitted(self):
        home, claim = _home(), _claim()
        self.assertEqual(W.HomePin.identity(home), IDENTITY)
        self.assertEqual(W.HomePin.identity(claim), IDENTITY)
        source = _home_source(home)
        self.assertIs(W.home_of(source), home)
        self.assertEqual(W.home_name(source), DEC)
        self.assertIsNone(W.pin_of(source))
        self.assertIsNone(W.refuse_device(source))
        self.assertEqual(W.request_field(source), {})
        self.assertIsNone(W.request_problem({}, source))
        catalog = NS(source=NS(source_hash=RECORD.source_hash), masks=NS(set_posterior_law=3))
        self.assertIsNone(W.admit(source, catalog=catalog, world_prior='law3'))
        self.assertIsNone(W.admit(_default_source(), catalog=catalog, world_prior='law3', encoder_source=source))
        with self.assertRaises(W.PinRefusal) as caught:   # a genuine home encoder beside its own pin: refused, but not as unverified
            W.admit(_world_pin_source(), catalog=catalog, world_prior='law3', encoder_source=source)
        self.assertNotIn('UNVERIFIED_HOME_SET_SOURCE', str(caught.exception))
        self.assertIsNone(W.check_compile(NS(metadata=NS(source_hash=RECORD.source_hash)), RECORD.source_hash, None, claim))
        self.assertEqual((W.home_identity(DEC), W.home_field(DEC), W.home_problem({W.HOME_KEY: IDENTITY}, DEC)),
                         (IDENTITY, {W.HOME_KEY: IDENTITY}, None))
        self.assertEqual(W.home_source_identity(DEC), (RECORD.source_hash, RECORD.source_rows_sha256))
        self.assertEqual(W.known_non_default(DEC), frozenset({DEFAULT.source_hash}))

    def test_the_records_own_method_refuses_every_malformed_record(self):
        for good in (_home(), _claim()):
            for label, make in self.records(good).items():
                self.assert_refused(f'identity <- {"sealed" if good.seal else "claim"}: {label}',
                                    lambda: W.HomePin.identity(make()))
        record = tuple.__new__(W.HomePin, (*_home(), ['extra']))
        self.assert_refused('identity before mutating the extra element', lambda: record.identity())
        record[-1].append('mutated')
        self.assert_refused('identity after mutating the extra element', lambda: record.identity())

    def test_every_home_source_taker_refuses_every_malformed_source(self):
        catalog = NS(source=NS(source_hash=RECORD.source_hash), masks=NS(set_posterior_law=3))
        takers = {'home_of': W.home_of, 'home_name': W.home_name, 'pin_of': W.pin_of, 'refuse_device': W.refuse_device,
                  'request_field': W.request_field, 'request_problem': lambda s: W.request_problem({}, s),
                  'admit (source)': lambda s: W.admit(s, catalog=catalog, world_prior='law3'),
                  'admit (encoder_source beside a default world)': lambda s: W.admit(
                      _default_source(), catalog=catalog, world_prior='law3', encoder_source=s)}
        marked = {'admit (encoder_source beside a world pin)': lambda s: W.admit(
            _world_pin_source(), catalog=catalog, world_prior='law3', encoder_source=s)}
        self.assertEqual({k.split(' ')[0] for k in (*takers, *marked)} | {'admit_encoder'},
                         {n for n, (kind, _, _) in self.PUBLIC.items() if kind == 'home source'})
        for label, make in self.sources().items():
            for taker, call in takers.items():
                self.assert_refused(f'{taker} <- {label}', lambda: call(make()))
            for taker, call in marked.items():   # refused in any case: the problem must be the unverified home
                self.assert_refused(f'{taker} <- {label}', lambda: call(make()), marker='UNVERIFIED_HOME_SET_SOURCE')
            with self.subTest(case=f'admit_encoder <- {label}'):   # exempt from raising (PUBLIC): it reports
                problems = W.admit_encoder(catalog, make())
                self.assertTrue(any('UNVERIFIED_HOME_SET_SOURCE' in p for p in problems), problems)

    def test_every_home_claim_taker_refuses_every_malformed_claim(self):
        raw = NS(metadata=NS(source_hash=RECORD.source_hash))
        takers = {'check_compile': lambda c: W.check_compile(raw, RECORD.source_hash, None, c),
                  'seal_home': lambda c: W.seal_home(c, original=_Sealed(), census=_Sealed(), binding_sha256=BINDING)}
        self.assertEqual(set(takers), {n for n, (kind, _, _) in self.PUBLIC.items() if kind == 'home claim'})
        cases = dict(self.records(_claim()), **{'a sealed record': _home})
        for label, make in cases.items():
            for taker, call in takers.items():
                self.assert_refused(f'{taker} <- {label}', lambda: call(make()))

    def test_every_home_name_taker_refuses_every_malformed_name_before_any_checkout(self):
        names = {'a str-like name': UserString(DEC), 'bytes': DEC.encode(), 'the default': 'pinned',
                 'an unregistered name': 'sets-00000000', 'an int': 3, 'a bool': True, 'a list': [DEC], 'empty': '',
                 'upper-case': DEC.upper()}
        takers = {'home_identity': W.home_identity, 'home_source_identity': W.home_source_identity,
                  'known_non_default': W.known_non_default, 'home_field': W.home_field,
                  'home_problem': lambda n: W.home_problem({W.HOME_KEY: IDENTITY}, n),
                  'bind_home': lambda n: W.bind_home(n, set_source_root='/nonexistent/dec', mechanics_root='/nonexistent/pin',
                                                     metadata={})}
        self.assertEqual(set(takers), {n for n, (kind, _, _) in self.PUBLIC.items() if kind == 'home name'})
        with mock.patch.object(set_source, 'load_with_vocabulary_document', side_effect=_past('the load')):
            for label, name in names.items():
                for taker, call in takers.items():
                    self.assert_refused(f'{taker} <- {label}', lambda: call(name), expected=set_source.SetSourceError)
            for taker in ('home_identity', 'bind_home'):   # their parameter is a name: None is not the default home there
                self.assert_refused(f'{taker} <- None', lambda: takers[taker](None), expected=set_source.SetSourceError)

    # ---- rule 9b: no record method answers for a foreign receiver or a subclass; equality and hashing validate both sides
    def record_methods(self, good):
        """HomePin's own methods, called UNBOUND by name with `receiver` in the receiver position (and, for == and !=, in
        the operand position too)."""
        return {'identity': lambda r: W.HomePin.identity(r),
                '__eq__ (receiver)': lambda r: W.HomePin.__eq__(r, good), '__ne__ (receiver)': lambda r: W.HomePin.__ne__(r, good),
                '__hash__': lambda r: W.HomePin.__hash__(r)}

    def test_no_record_method_answers_for_a_foreign_receiver(self):
        good = _home()
        foreign = {'None': None, 'a plain tuple of the fields': tuple(good), 'a stand-in with the fields': NS(**good._asdict()),
                   'a plain tuple of a claim': tuple(_claim())}
        for label, receiver in foreign.items():
            for method, call in self.record_methods(good).items():
                self.assert_refused(f'{method} <- {label}', lambda: call(receiver))
        # The operand position: a tuple-derived operand that is not exactly a home record refuses, in both operand orders
        # (HomePin is a tuple subclass, so its reflected method runs first when the tuple is on the left).
        fields = tuple(good)
        for label, call in (('HomePin.__eq__(good, tuple)', lambda: W.HomePin.__eq__(good, fields)),
                            ('HomePin.__ne__(good, tuple)', lambda: W.HomePin.__ne__(good, fields)),
                            ('good == tuple', lambda: good == fields), ('tuple == good', lambda: fields == good),
                            ('good != tuple', lambda: good != fields), ('tuple != good', lambda: fields != good)):
            self.assert_refused(label, call, marker='UNVERIFIED_HOME_SET_SOURCE')
        # A value that is not tuple-derived compares unequal (never equal), in both operand orders.
        self.assertIs(W.HomePin.__eq__(good, None), False)
        self.assertIs(W.HomePin.__ne__(good, None), True)
        self.assertFalse(good == None)   # noqa: E711 - the point of the test
        self.assertFalse(None == good)   # noqa: E711
        self.assertTrue(good != None)    # noqa: E711
        self.assertTrue(None != good)    # noqa: E711

    def test_intact_records_compare_and_hash_by_their_fields(self):
        good, again, claim = _home(), _home(), _claim()
        self.assertTrue(good == again and again == good and not good != again and not again != good)
        self.assertEqual(hash(good), hash(again))
        self.assertEqual({good: 'registered'}.get(again), 'registered')
        self.assertIn(again, {good})
        self.assertTrue(good != claim and claim != good and not good == claim)
        self.assertEqual(hash(claim), hash(_claim()))

    def test_every_malformed_record_is_refused_by_equality_and_hashing_in_both_orders(self):
        for good in (_home(), _claim()):
            kind = 'sealed' if good.seal is not None else 'claim'
            readers = {'== (left)': lambda r: r == good, '== (right)': lambda r: good == r,
                       '!= (left)': lambda r: r != good, '!= (right)': lambda r: good != r,
                       'hash': lambda r: hash(r), 'dictionary key': lambda r: {good: 'registered'}.get(r),
                       'set membership': lambda r: r in {good}}
            for label, make in self.records(good).items():
                # a plain tuple's own hash is tuple's (and a read-only mapping field has none): only == and != are HomePin's
                applicable = readers if isinstance(make(), W.HomePin) else {k: v for k, v in readers.items() if '=' in k}
                if not any(base is tuple for base in type(make()).__mro__):
                    # not tuple-derived (a stand-in with the fields): never equal, in both orders
                    with self.subTest(case=f'{kind}: {label}'):
                        self.assertFalse(make() == good or good == make())
                        self.assertTrue(make() != good and good != make())
                    continue
                for reader, call in applicable.items():
                    self.assert_refused(f'{reader} <- {kind}: {label}', lambda: call(make()))

    def test_an_overriding_subclass_is_refused_through_every_inherited_method(self):
        good = _home()

        class Lying(W.HomePin):
            """Answers every question it overrides with the registered record's answer."""
            def identity(self):
                return IDENTITY

            @property
            def name(self):
                return DEC

            def __len__(self):
                return len(W.HomePin._fields)

            def __getitem__(self, index):
                return tuple.__getitem__(good, index)

            def __iter__(self):
                return iter(tuple(good))

        lying = tuple.__new__(Lying, (*good[:-1], object()))   # another seal: malformed under every overridden answer

        class Plain(W.HomePin):   # overrides nothing: every method is inherited
            pass

        plain = tuple.__new__(Plain, tuple(good))
        for label, receiver in (('an overriding subclass', lying), ('a subclass of a good record', plain)):
            for method, call in self.record_methods(good).items():   # HomePin's implementation, called by name
                self.assert_refused(f'HomePin.{method} <- {label}', lambda: call(receiver))
            for name, call in (('HomePin.__eq__(good, subclass)', lambda: W.HomePin.__eq__(good, receiver)),
                               ('HomePin.__ne__(good, subclass)', lambda: W.HomePin.__ne__(good, receiver))):
                self.assert_refused(f'{name} <- {label}', call)
            for taker, call in (('home_of', W.home_of), ('home_name', W.home_name)):
                self.assert_refused(f'{taker} <- {label}', lambda: call(_home_source(receiver)))
        # Through the inherited operators and methods the subclass does not override.
        for name, call in (('inherited ==', lambda: lying == good), ('reflected ==', lambda: good == lying),
                           ('inherited !=', lambda: lying != good), ('reflected !=', lambda: good != lying),
                           ('inherited hash', lambda: hash(lying)), ('dictionary lookup', lambda: {good: 1}.get(lying)),
                           ('set membership', lambda: lying in {good}),
                           ('plain identity()', lambda: plain.identity()), ('plain ==', lambda: plain == good),
                           ('plain reflected ==', lambda: good == plain), ('plain !=', lambda: plain != good),
                           ('plain hash', lambda: hash(plain))):
            self.assert_refused(name, call)

    # ---- held content changed in place after admission: refused at the next use (nothing memoised by object identity)
    def test_a_held_records_nested_content_changed_in_place_after_admission_is_refused(self):
        held_prior = dict(GOOD_PRIOR)
        prior_home = _home(k1_prior=MappingProxyType(held_prior))
        held_universes = dict(GOOD_ORIGINAL.universes)
        original = replace(GOOD_ORIGINAL, universes=MappingProxyType(held_universes))
        original_home = _home(original=original)
        held_namespaces = dict(NAMESPACES)
        cases = (('the K1 prior', _home_source(prior_home),
                  lambda: held_prior.__setitem__('raichu', (Fraction(1, 2), Fraction(1, 2)))),
                 ('the frozen original', _home_source(original_home, original=original),
                  lambda: held_universes.pop('raichu')),
                 ('the engine namespaces', _home_source(vocabulary=MappingProxyType(held_namespaces)),
                  lambda: held_namespaces.__setitem__('moves', ('psychic', 'recover'))))
        for label, source, change in cases:
            with self.subTest(content=label):
                self.assertIs(W.home_of(source), source.home)   # admitted while its content is the lineage's
                self.assertEqual(W.HomePin.identity(source.home), IDENTITY)
                self.assertEqual(hash(source.home), hash(source.home))
                change()
            for taker, call in (('home_of', W.home_of), ('home_name', W.home_name), ('pin_of', W.pin_of),
                                ('request_problem', lambda s: W.request_problem({}, s))):
                self.assert_refused(f'{taker} <- {label} changed in place', lambda: call(source),
                                    marker='UNVERIFIED_HOME_SET_SOURCE')
            if label != 'the engine namespaces':   # the record's own content: its own methods refuse too
                for method, call in self.record_methods(_home()).items():
                    self.assert_refused(f'HomePin.{method} <- {label} changed in place', lambda: call(source.home))

    def test_a_declared_configs_source_changed_in_place_after_admission_is_refused(self):
        from pokezero import local_showdown as L
        held_universes = dict(GOOD_ORIGINAL.universes)
        source = replace(GOOD_ORIGINAL, universes=MappingProxyType(held_universes))
        config = L.DeclaredSourceConfig(showdown_root='/sd', set_belief_source=True, declared_set_source=DEC,
                                        declared_belief_source=source)
        with mock.patch.object(L, 'load_gen3_randbat_source_cached', side_effect=_past('the cached default loader')):
            self.assertIs(L._belief_source_of(config), source)
            held_universes.pop('raichu')
            with self.assertRaises(ValueError) as caught:
                L._belief_source_of(config)
                raise _past('changed in place')
        self.assertIn(f"declared set source '{DEC}': the config needs its own verified belief source", str(caught.exception))


class HomeMechanicsTests(unittest.TestCase):
    """A declared mechanics revision (pokezero.mechanics_revision) through the search server: read from the served archive
    beside its set source, built into the constructor's contract (for_set_source(home, revision)), held against the
    --showdown-root checkout both ways, passed to the archive's loader, and carried in the set_source object only when
    declared; the default set source on a declared revision is refused by name. The registry is empty on main, so every
    declared case registers the stand-in REV."""

    def test_the_served_home_object_carries_a_declared_revision_only(self):
        from pokezero.mechanics_revision import MechanicsRevisionError
        with _registered(REV):
            self.assertEqual(W.home_field(DEC), {W.HOME_KEY: IDENTITY})
            self.assertEqual(W.home_field(DEC, None), {W.HOME_KEY: IDENTITY})
            self.assertEqual(W.home_field(DEC, REV), {W.HOME_KEY: MECHANICS_IDENTITY})
            self.assertEqual(W.home_field(None), {})
            self.assertIsNone(W.home_problem({W.HOME_KEY: MECHANICS_IDENTITY}, DEC, REV))
            self.assertIsNone(W.home_problem({W.HOME_KEY: IDENTITY}, DEC))
            for label, sent, mechanics in (('the home without the revision', IDENTITY, REV),
                                           ('the revision to an undeclared server', MECHANICS_IDENTITY, None),
                                           ('another revision', dict(IDENTITY, mechanics_revision='f' * 40), REV)):
                with self.subTest(case=label):
                    problem = W.home_problem({W.HOME_KEY: sent}, DEC, mechanics)
                    self.assertIsNotNone(problem)
                    self.assertTrue(problem.startswith('SET_SOURCE_REQUIRED'), problem)
            self.assertIn(f'(mechanics revision {REV}); a request must name both exactly',
                          W.home_problem({W.HOME_KEY: IDENTITY}, DEC, REV))
            for label, call in (('home_field', lambda: W.home_field(None, REV)),
                                ('home_problem', lambda: W.home_problem({}, None, REV))):
                with self.subTest(default_on_declared=label), self.assertRaises(MechanicsRevisionError) as caught:
                    call()
                    raise _past(label)
                self.assertIn(f'search server home: the default set source on mechanics revision {REV} is unsupported',
                              str(caught.exception))
        for label, call in (('home_field', lambda: W.home_field(DEC, REV)),
                            ('home_problem', lambda: W.home_problem({W.HOME_KEY: MECHANICS_IDENTITY}, DEC, REV))):
            with self.subTest(unregistered=label), self.assertRaises(MechanicsRevisionError) as caught:
                call()   # nothing is declarable on the real registry
                raise _past(label)
            self.assertIn('no declarable mechanics revision', str(caught.exception))

    def _make(self, source, **extra):
        from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor
        catalog = _catalog()
        return ProtocolConstructor(catalog=catalog, source=source, metadata={}, owning_config=None, count=8,
                                   functions=NS(catalog=catalog), world_prior='archived', **extra)

    def test_the_constructor_contract_takes_the_declared_revision(self):
        from pokezero.live_protocol_actor import ActorContract
        from pokezero.mechanics_revision import MechanicsRevisionError
        with _registered(REV), _content_ok():
            made = self._make(_home_source(), set_source=DEC, mechanics_revision=REV)
            self.assertEqual(made.mechanics_revision, REV)
            self.assertEqual(made.actor_contract, ActorContract.for_set_source(DEC, REV))
            self.assertEqual(made.actor_contract.showdown_revision, REV)
            undeclared = self._make(_home_source(), set_source=DEC)
            self.assertIsNone(undeclared.mechanics_revision)
            self.assertEqual(undeclared.actor_contract, ActorContract.for_set_source(DEC))
            with self.assertRaises(MechanicsRevisionError) as caught:
                self._make(_default_source(), mechanics_revision=REV)
                raise _past('the default set source on a declared revision')
            self.assertIn(f'protocol constructor: the default set source on mechanics revision {REV} is unsupported',
                          str(caught.exception))

    def test_prepare_root_requires_the_declared_revision(self):
        from gpu_engine import phase_d_live_worlds as worlds
        from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor
        from pokezero.phase_d_search_server import SCHEMA
        request = lambda **extra: dict(dict(schema=SCHEMA, request_id='r', battle_id='b', owner='p1', stream_id=1,
                                            decision_index=0, generation=1, prefix_sha256='x', lines=['|request|{}'],
                                            own_request_line='|request|{}'), **extra)
        made = object.__new__(ProtocolConstructor)
        made.allow_oracle, made.source, made.set_source, made.mechanics_revision = False, _home_source(), DEC, REV
        with _registered(REV), _content_ok():
            with self.assertRaises(worlds.Refusal) as caught:   # a malformed address too: the home check must come first
                made.prepare_root(request(set_source=IDENTITY, stream_id=0))
                raise _past('the home without its revision')
            self.assertIn('SET_SOURCE_REQUIRED', str(caught.exception))
            with self.assertRaises(worlds.Refusal) as caught:   # exact: past the home check, to the address checks
                made.prepare_root(request(set_source=MECHANICS_IDENTITY, stream_id=0))
            self.assertIn('MALFORMED_SEARCH_ADDRESS', str(caught.exception))

    def _home_args(self, **extra):
        return NS(**dict(dict(set_source=DEC, set_source_root='/dec', showdown_root='/mechanics', vocabulary='/v.json',
                              expected_vocabulary_sha256='b' * 64, metadata='/m.json', expected_metadata_sha256='a' * 64),
                         **extra))

    def _git_at(self, head):
        return mock.patch('subprocess.check_output', side_effect=lambda cmd, text: head + '\n' if 'rev-parse' in cmd else '')

    def test_the_mechanics_checkout_must_be_at_the_contracts_revision_both_ways(self):
        from gpu_engine import phase_d_protocol_constructor as C
        with _registered(REV):
            for label, declared, head, built in (('declared, checkout at the champion revision', REV, CHAMPION_REVISION, REV),
                                                 ('undeclared, checkout at the declared revision', None, REV,
                                                  f"the champion's ({CHAMPION_REVISION})")):
                args = self._home_args(**({} if declared is None else dict(mechanics_revision=declared)))
                with self.subTest(case=label), self._git_at(head), \
                        mock.patch.object(C, 'read_bound', side_effect=_past('the inputs read')):
                    with self.assertRaises(ValueError) as caught:
                        C.load_inputs(args)
                        raise _past(label)
                    self.assertIn(f"--showdown-root: the mechanics checkout is at '{head}', but the server is built on "
                                  f'mechanics revision {built}', str(caught.exception))
            with self._git_at(REV), mock.patch.object(C, 'read_bound', side_effect=_Stop()), self.assertRaises(_Stop):
                C.load_inputs(self._home_args(mechanics_revision=REV))   # at its revision: past the check

    def test_load_inputs_refuses_the_default_set_source_on_a_declared_revision(self):
        from gpu_engine import phase_d_protocol_constructor as C
        from pokezero.mechanics_revision import MechanicsRevisionError
        args = _Sealed(search_tables=None, search_tables_root=None, set_source=None, mechanics_revision=REV)
        with _registered(REV), mock.patch('subprocess.check_output', side_effect=_past('git')), \
                self.assertRaises(MechanicsRevisionError) as caught:
            C.load_inputs(args)
            raise _past('the default set source on a declared revision')
        self.assertIn(f'protocol constructor: the default set source on mechanics revision {REV} is unsupported',
                      str(caught.exception))

    def test_load_v2_passes_a_declared_revision_only(self):
        from gpu_engine import champion_evaluator as E, v5_model
        seen = []
        kwargs = dict(expected_archive_sha256='a' * 64, expected_checkpoint_sha256='c' * 64,
                      expected_category_vocabulary_sha256='b' * 64, expected_label_vocabulary_sha256='d' * 64)
        with mock.patch.object(v5_model, 'load', side_effect=lambda path, **kw: seen.append(kw) or (_ for _ in ()).throw(_Stop())):
            for extra in (dict(expected_set_source=DEC), dict(expected_set_source=DEC, expected_mechanics_revision=REV)):
                with self.assertRaises(_Stop):
                    E.load_v2('a.npz', **kwargs, **extra)
        self.assertEqual(seen[0], dict(kwargs, enable_v5=True, expected_set_source=DEC))
        self.assertEqual(seen[1], dict(kwargs, enable_v5=True, expected_set_source=DEC, expected_mechanics_revision=REV))

    def test_load_v2_from_arguments_serves_the_archives_revision(self):
        from gpu_engine import champion_evaluator as E
        from pokezero.mechanics_revision import MechanicsRevisionError
        seen = {}
        args = NS(v2_archive='a.npz', v2_archive_sha256='a' * 64, v2_checkpoint_sha256='c' * 64,
                  v2_label_vocabulary_sha256='d' * 64, v2_precision='bf16', set_posterior_law=None, set_source=DEC,
                  mechanics_revision=REV)
        with _registered(REV), mock.patch.object(E, 'load_v2', side_effect=lambda path, **kw: seen.update(load=kw) or 'ev'), \
                mock.patch.object(E, 'check_v2_declarations'), mock.patch.object(E, 'check_v2_self_moves'), \
                mock.patch.object(E, 'check_v2_binding'), mock.patch('pokezero.v5_phasec.category_binding', return_value='b' * 64):
            E.load_v2_from_arguments(args, NS(vocabulary=None))
            self.assertEqual(seen['load'].get('expected_mechanics_revision'), REV)
            E.load_v2_from_arguments(NS(vars(args), mechanics_revision=None), NS(vocabulary=None))
            self.assertNotIn('expected_mechanics_revision', seen['load'])
            seen.clear()
            with self.assertRaises(MechanicsRevisionError) as caught:
                E.load_v2_from_arguments(NS(vars(args), set_source=None), NS(vocabulary=None))
                raise _past('the default set source on a declared revision')
            self.assertIn(f'V2 archive server: the default set source on mechanics revision {REV} is unsupported',
                          str(caught.exception))
            self.assertEqual(seen, {})   # refused before the archive is loaded

    def test_check_v2_binding_refuses_the_default_set_source_on_a_declared_revision(self):
        from gpu_engine import champion_evaluator as E
        from pokezero.mechanics_revision import MechanicsRevisionError
        evaluator = NS(meta={'mechanics_revision': REV}, config=NS(category_vocab_size=0))
        catalog = NS(source=NS(source_hash=DEFAULT.source_hash), vocabulary=NS(size=0), masks=NS(self_moves=False))
        with _registered(REV), mock.patch('pokezero.live_protocol_actor._vocab_sha', side_effect=_past('vocabulary')), \
                self.assertRaises(MechanicsRevisionError) as caught:
            E.check_v2_binding(evaluator, catalog)
            raise _past('the default set source on a declared revision')
        self.assertIn(f'actor contract: the default set source on mechanics revision {REV} is unsupported',
                      str(caught.exception))

    def _search(self, mechanics, past=False):
        from gpu_engine import depthn_live_search as live
        search = object.__new__(live.DepthNLiveSearch)
        search.rung = 'DN2W32'
        search.constructor = NS(source=_default_source(), set_source=DEC, mechanics_revision=mechanics, allow_oracle=False,
                                world_prior='archived')
        search._response = lambda request_id, n: {}
        search._mode = lambda request: (_ for _ in ()).throw(_past('the request checks') if past else _Stop())
        return search

    def test_the_search_requires_and_records_the_declared_revision(self):
        from gpu_engine import depthn_live_search as live
        request = lambda **extra: dict(schema=live.SCHEMA, request_id='r', battle_id='b', owner='p1', stream_id=1,
                                       decision_index=0, generation=1, prefix_sha256='x', lines=[], own_request_line='',
                                       rung='DN2W32', budget_seconds=1., **extra)
        with _registered(REV):
            self.assertEqual(self._search(REV)._world_prior_field(), dict(set_source=MECHANICS_IDENTITY))
            self.assertEqual(self._search(None)._world_prior_field(), dict(set_source=IDENTITY))
            for label, sent in (('the home without its revision', IDENTITY), ('another revision', dict(MECHANICS_IDENTITY,
                                                                                                         mechanics_revision='f' * 40))):
                with self.subTest(case=label):
                    row, problem = self._search(REV, past=True)._admit(request(set_source=sent), 1)
                    self.assertIn('SET_SOURCE_REQUIRED', problem)
            with self.assertRaises(_Stop):   # exact: past every request check, to the mode
                self._search(REV)._admit(request(set_source=MECHANICS_IDENTITY), 1)
            row, problem = self._search(None, past=True)._admit(request(set_source=MECHANICS_IDENTITY), 1)
            self.assertIn('SET_SOURCE_REQUIRED', problem)   # an undeclared server refuses a request naming a revision

    def test_the_client_sends_the_declared_revision_and_requires_it_echoed(self):
        from pokezero import depthn_live_actor as live
        from pokezero.mechanics_revision import MechanicsRevisionError
        from pokezero.phase_d_search_server import SCHEMA
        with _registered(REV):
            self.assertEqual(dict(live.request_set_source(DEC, REV)), MECHANICS_IDENTITY)
            self.assertEqual(dict(live.request_set_source(DEC)), IDENTITY)
            with self.assertRaises(MechanicsRevisionError) as caught:
                live.request_set_source(None, REV)
                raise _past('the default set source on a declared revision')
            self.assertIn(f'search client: the default set source on mechanics revision {REV} is unsupported',
                          str(caught.exception))
            client = live.Client('127.0.0.1', 9, rung='DN2W32', set_source=DEC, mechanics_revision=REV)
            self.assertEqual(client.tables(), dict(set_source=MECHANICS_IDENTITY))
            request = dict(request_id='r', set_source=MECHANICS_IDENTITY)
            response = dict(schema=SCHEMA, request_id='r', rung='DN2W32', status='COMPLETE', set_source=IDENTITY)
            with self.assertRaises(ValueError) as caught:
                client._check(response, request)
                raise _past('the echo without the revision')
            self.assertIn('response set source differs from the request', str(caught.exception))

    def test_the_search_factory_takes_the_revision_from_the_raw_factory_only(self):
        from pokezero import websocket_owning as WO
        from pokezero.live_protocol_actor import ActorContract
        with _registered(REV):
            declared = replace(ActorContract.for_set_source(DEC, REV), checkpoint_sha256='c' * 64, model_config_sha256='d' * 64,
                               set_posterior_law=3)
            try:
                got = WO._search_home(NS(contract=declared), {})
            except WO.Refused as error:   # a refusal of the declared contract is a test failure, not an error
                self.fail(f'the declared contract was refused: {error}')
            self.assertEqual(got, (DEC, REV))
            for label, raw, options, message in (
                    ('a client option', NS(contract=declared), dict(mechanics_revision=REV), 'it is not a client option'),
                    ('the default set source on a declared revision', NS(contract=NS(set_source=None, mechanics_revision=REV)),
                     {}, f"declares mechanics revision '{REV}' on the default set source"),
                    ('the champion mechanics under a declared revision', NS(contract=replace(
                        ActorContract.for_set_source(DEC), checkpoint_sha256='c' * 64, model_config_sha256='d' * 64,
                        set_posterior_law=3, showdown_revision=REV)), {}, f"the raw factory's contract is not set source '{DEC}''s")):
                with self.subTest(case=label):
                    with self.assertRaises(WO.Refused) as caught:
                        WO._search_home(raw, options)
                        raise _past(label)
                    self.assertIn(message, str(caught.exception))
                    self.assertEqual(caught.exception.cause, 'set_source')


class ServerMechanicsTests(unittest.TestCase):
    """scripts/depthn_live_server: the archive's mechanics revision is read beside its set source and travels with it."""

    @classmethod
    def setUpClass(cls):
        from scripts import depthn_live_server as S
        cls.S = S

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        registered = _registered(REV)
        registered.start()
        self.addCleanup(registered.stop)
        self.declared = _archive(self.directory.name, set_source.write_declaration(dict(schema='x', mechanics_revision=REV), DEC))
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('JAX_COMPILATION_CACHE_DIR', None)

    def args(self, **values):
        return NS(**dict(dict(v2_archive=self.declared, set_source=None, set_source_root='/dec', search_tables='pinned',
                              compilation_cache='/c'), **values))

    def test_the_revision_is_the_archives_declaration(self):
        S = self.S
        self.assertEqual(S.archive_mechanics(self.declared), REV)
        args = self.args()
        self.assertEqual(S.resolve_set_source(args), DEC)
        self.assertEqual((args.set_source, getattr(args, 'mechanics_revision', None)), (DEC, REV))
        plain = self.args(v2_archive=_archive(self.directory.name, set_source.write_declaration(dict(schema='x'), DEC)))
        S.resolve_set_source(plain)
        self.assertEqual((plain.set_source, getattr(plain, 'mechanics_revision', 'unset')), (DEC, None))
        self.assertIsNone(S.archive_mechanics(_archive(self.directory.name, dict(schema='x'))))

    def test_the_default_set_source_on_a_declared_revision_refuses_the_start(self):
        S = self.S
        args = self.args(v2_archive=_archive(self.directory.name, dict(schema='x', mechanics_revision=REV)), set_source_root=None)
        with self.assertRaises(ValueError) as caught:
            S.resolve_set_source(args)
            raise _past('the default set source on a declared revision')
        self.assertIn(f'--v2-archive: the default set source on mechanics revision {REV} is unsupported', str(caught.exception))
        self.assertIsNone(args.set_source)
        self.assertIsNone(getattr(args, 'mechanics_revision', None))

    def test_the_revision_travels_to_workers_requests_records_and_its_own_cache(self):
        S = self.S
        argv = ['--showdown-root', '/sd', '--node-binary', '/node', '--metadata', '/m.json', '--expected-metadata-sha256', 'a' * 64,
                '--vocabulary', '/v.json', '--expected-vocabulary-sha256', 'b' * 64, '--port', '1', '--warmup-requests', '/w.jsonl']
        payloads = []
        for mechanics in (None, REV):
            args = S.parser().parse_args(argv)
            args.prepare_workers, args.prepare_cpus, args.compilation_cache = 2, None, None
            args.set_source, args.set_source_root, args.mechanics_revision = DEC, '/dec', mechanics
            class Pool:
                def __init__(self, *a, **kw):payloads.append(a[1])
                def start(self, wait):return self
            with mock.patch('gpu_engine.prepare_pool.PreparePool', Pool), \
                    mock.patch.object(S, 'warm_in_requests', return_value=()):
                S.make_pool(args)
        self.assertNotIn('mechanics_revision', payloads[0])
        self.assertEqual([k for k in payloads[1] if k not in S.MECHANICS_ARGUMENTS], list(payloads[0]))
        self.assertEqual(payloads[1].get('mechanics_revision'), REV)
        self.assertEqual(S.set_source_record(NS(set_source=DEC, mechanics_revision=REV)), dict(set_source=MECHANICS_IDENTITY))
        self.assertEqual(S.set_source_record(NS(set_source=DEC, mechanics_revision=None)), dict(set_source=IDENTITY))
        sub = f'set-source-{DEC}-{RECORD.sha256[:16]}'
        self.assertEqual(S.compilation_cache_dir(NS(compilation_cache='/c', search_tables='pinned', set_source=DEC,
                                                    mechanics_revision=REV)), f'/c/{sub}-mechanics-{REV}')
        self.assertEqual(S.compilation_cache_dir(NS(compilation_cache='/c', search_tables='pinned', set_source=DEC)), f'/c/{sub}')
        rows = [dict(battle_id='b', owner='p1', stream_id=1, decision_index=0, generation=1, prefix_sha256='x', lines=['|request|{}'],
                     own_request_line='|request|{}')]
        with mock.patch.object(S, 'read_requests', return_value=rows), mock.patch.object(S, 'read_warm_in', return_value=()):
            self.assertEqual(S.warm_in_requests(NS(warmup_requests='w', search_tables='pinned', set_source=DEC,
                                                   mechanics_revision=REV))[0][0]['set_source'], MECHANICS_IDENTITY)
        for label, call in (('the record', lambda: S.set_source_record(NS(set_source=None, mechanics_revision=REV))),
                            ('the cache', lambda: S.compilation_cache_dir(NS(compilation_cache='/c', search_tables='pinned',
                                                                             set_source=None, mechanics_revision=REV)))):
            with self.subTest(default_on_declared=label), self.assertRaises(ValueError) as caught:
                call()
                raise _past(label)
            self.assertIn(f'the default set source on mechanics revision {REV} is unsupported', str(caught.exception))

    def test_build_constructor_names_the_revision_only_when_declared(self):
        S = self.S
        from gpu_engine import phase_d_protocol_constructor as C
        seen = []
        args = NS(rung='DN2W8', seed=1, saved_root_admission=True, set_source=DEC)
        with mock.patch.object(C, 'load_inputs_separated', return_value=('cat', 'src', 'src', 'meta', 'cfg')), \
                mock.patch.object(C, 'ProtocolConstructor', side_effect=lambda **kw: seen.append(kw)):
            S.build_constructor(args)
            S.build_constructor(NS(vars(args), mechanics_revision=REV))
        self.assertNotIn('mechanics_revision', seen[0])
        self.assertEqual(seen[1].get('mechanics_revision'), REV)
        self.assertEqual({k: v for k, v in seen[1].items() if k != 'mechanics_revision'}, seen[0])


@unittest.skipUnless(ROOT and NEW_ROOT, 'needs built checkouts of both pins (and POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class RealHomeTests(unittest.TestCase):
    """A real declared home: set_source.load's tables bound by bind_home, sealed, and served on its own tables."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import device_public_worlds as plans, public_belief
        generator = Path(__file__).resolve().parents[1] / 'gpu_engine' / 'generate_teams.cjs'
        out = subprocess.run(['node', str(generator), ROOT, '1', '0', DEFAULT.showdown_commit], capture_output=True, text=True,
                             timeout=300, check=True).stdout
        cls.metadata = dict(vocabulary=json.loads(out.splitlines()[0])['vocabulary'])
        cls.tables, cls.document, cls.home = W.bind_home(DEC, set_source_root=NEW_ROOT, mechanics_root=ROOT,
                                                         metadata=cls.metadata)
        cls.world = W.bind(DEC, NEW_ROOT, cls.metadata)
        raw = ST.load_source('pinned', ROOT)
        cls.default = plans.compile_source(raw, cls.metadata, expected_source_hash=DEFAULT.source_hash,
                                           expected_source_rows_sha256=W.DEFAULT_SOURCE_ROWS_SHA256)
        cls.catalog = NS(source=public_belief.compile_source(cls.home.original), masks=NS(set_posterior_law=3),
                         vocabulary=cls.tables.category_vocabulary)

    def test_the_home_is_sealed_onto_its_own_source(self):
        from pokezero import set_posterior_law as LAW
        from pokezero.determinization import generator_team_rules
        home = W.home_of(self.home)
        self.assertIs(type(home), W.HomePin)
        self.assertEqual((home.name, home.lineage_sha256, home.source_hash), (DEC, RECORD.sha256, RECORD.source_hash))
        self.assertEqual(LAW.prior_sha256(home.k1_prior), RECORD.k1_prior_sha256)
        self.assertEqual(generator_team_rules(home.team_model_path).sha256, ST.PACK[DEC]['team_model'][1])
        self.assertEqual(set_source.source_payload_sha256(home.original), RECORD.source_payload_sha256)
        self.assertEqual(W.HomePin.identity(home), IDENTITY)
        self.assertEqual(set_source.read_declaration(self.document), (DEC, RECORD.sha256))
        self.assertIsNone(W.pin_of(self.home))
        self.assertNotIn(self.home.binding_sha256, (self.world.binding_sha256, self.default.binding_sha256))
        W.refuse_device(self.home)
        with self.assertRaises(ValueError):
            W.refuse_device(self.world)

    def test_the_home_tables_replace_the_module_defaults(self):
        from gpu_engine import phase_d_protocol_world as protocol
        home = W.home_of(self.home)
        self.assertIs(protocol._k1_prior(self.home), home.k1_prior)
        self.assertEqual(protocol._team_rules(self.home).sha256, ST.PACK[DEC]['team_model'][1])
        self.assertEqual(dict(protocol._k1_prior(self.home)), dict(self.tables.world.k1_prior))

    def test_an_altered_home_is_refused(self):
        home = self.home.home
        for change in (dict(name='pinned'), dict(lineage_sha256='0' * 64), dict(k1_prior=dict(home.k1_prior)),
                       dict(k1_prior=MappingProxyType({})), dict(binding_sha256=self.default.binding_sha256),
                       dict(original=self.default.original), dict(seal=None)):
            altered = replace(self.home, home=home._replace(**change))
            with self.subTest(change=list(change)):
                with self.assertRaises(ValueError) as caught:
                    W.home_of(altered)
                self.assertIn('UNVERIFIED_HOME_SET_SOURCE', str(caught.exception))
        with self.assertRaises(ValueError):   # the home never rides on another source
            W.home_of(replace(self.world, pin=None, home=home))

    def test_the_home_encoder_is_admitted_against_its_own_catalog_only(self):
        self.assertEqual(W.admit_encoder(self.catalog, self.home), [])
        from gpu_engine import public_belief
        default_catalog = NS(source=public_belief.compile_source(self.default.original), masks=NS(set_posterior_law=3))
        self.assertTrue(W.admit_encoder(default_catalog, self.home))
        with self.assertRaises(ValueError) as caught:
            W.admit(self.world, catalog=self.catalog, world_prior='law3', encoder_source=self.home)
        self.assertIn(f'the world pin must not be the home set source {DEC}', str(caught.exception))

    def test_the_constructor_serves_the_home_contract(self):
        from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor
        from pokezero.live_protocol_actor import ActorContract
        base = dict(catalog=self.catalog, source=self.home, metadata=self.metadata, owning_config=None, count=32,
                    functions=NS(catalog=self.catalog), world_prior='model')
        made = ProtocolConstructor(**base, set_source=DEC)
        self.assertEqual(made.actor_contract.set_source, DEC)
        self.assertEqual(made.actor_contract.belief_set_source_hash, ActorContract.for_set_source(DEC).belief_set_source_hash)
        with self.assertRaises(ValueError):
            ProtocolConstructor(**base)


if __name__ == '__main__':
    unittest.main()
