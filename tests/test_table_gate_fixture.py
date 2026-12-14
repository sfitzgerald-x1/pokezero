"""Tests for the table gate's registered April regression fixture (gpu_engine/table_gate_fixture.py).

Covers:
1. Immutable-record validator checklist (rules 1-9b) for RegressionProfile, REGRESSION_PROFILES,
   and RegressionReceiptEnvelope, including unbound foreign receivers, both operand orders, and
   overriding subclasses through every inherited method and property.
2. Opaque-handle isolation (rule 11) for RegressionFixtureWorld and RegressionPrepared (no tuple,
   no __dict__, no copy/pickle/restore, no production receipt attributes, unregistered refusal).
3. Introspective adversary classifying EVERY public callable in gpu_engine.table_gate_fixture
   (rules 7 & 8; any unclassified public callable fails).
4. Authority separation from gpu_engine.table_gate.TRUSTED_HISTORICAL_FIXTURES (Section E).
5. Narrowly scoped pre-guard base compatibility vs refusal on guarded trees (no general fallback).
6. Real April simulator root verification (commit, dirty/untracked/substituted source & dist files,
   stale source/dex caches), both bank profiles (tables-24 and corpus-600), independent Bundle B,
   in-place numerical mutation re-measurement at admission, and the gate-side rows of the shared
   7-row negative evidence table against gpu_engine.mechanics_guard and operational entries.
"""
from __future__ import annotations

from collections import UserString
import copy
from dataclasses import replace
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import shutil
import tempfile
from types import MappingProxyType
import unittest
from unittest import mock

from _showdown_root import requires_showdown
from gpu_engine import table_gate as G
from gpu_engine import table_gate_fixture as F
from gpu_engine import table_gate_rule as rule
from gpu_engine import table_gate_tables as tt

# The gate's in-process byte diff of two encodings, under its current name (``compare`` before the rename).
_BYTE_DIFF = getattr(G, '_byte_diff', None) or getattr(G, 'compare')


# Independently spelled-out profile expectations (never derived from F's constructors).
EXPECTED_APRIL_COMMIT = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
EXPECTED_DEC_COMMIT = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
EXPECTED_FIXTURE = 'april-canonical-regression-v1'
EXPECTED_PURPOSE = 'implementation regression comparison'
EXPECTED_QUALIFICATION = (
    'no simulator-fidelity, model-play, collection, training or deployment qualification'
)

EXPECTED_PROFILES = {
    'tables-24': (
        EXPECTED_FIXTURE,
        'tables-24',
        EXPECTED_APRIL_COMMIT,
        '367bf8b3a45700aa6c0bc44089b8a4db623dd909f88d7fc2935a066418d3d4cb',
        'c41f6a1e60688d29cfdc1171028b17c3b7bc75e205c956d84d012e78ec2e0a67',
        'b4db5c8a2bc7e5fc0d523649433da2085613061723dbddbd2c75d715c11494d3',
        'a27248481987e94a95cd2a1261ec7f2900b097c84bc1b670ab85f92c0db63f78',
        'f5a5265143d423af',
        '995d8f69982fd46fba83233c85ac853e3a89dd2a9718f027c6c1c5b65d64b02c',
        '23b0fc0cf8c48c6fb689876bb617e79149bd00c4089998715057133d989117c0',
        '6a4fcb1266edfdcd76372e428989af0f3092ef79dc944d62116fbe3e09198a99',
        916,
        'b30f9c53ed2c3f68e82f24d9e46b7f8fcc3da0a21d99fd0966107e887441d244',
        '5301b80edf7966dbcd1d129d49ace9cda8356c393fb406b8deaf2653bd6c21fc',
        '20cbe0f2b3438b127959bcdc8f3d8eb77220ee2185a6a83a28d0ca90cdc3bd16',
        '9ea48b303f41fcf088f64a00b734a49589bb047052f6667facf133ed4476c0a0',
        8,
        24,
        2_143_539_976,
        17,
        23,
        29,
        31,
        37,
        41,
        32,
        'f13a20aaa46a30cef22d4207318d8efc533cb4c1903d10eeb95a83848e7a1c4e',
        '4939a292c2f5164ddcf27a07ddc7ef96928baa3e8967453a7294a9ecebf0a5c3',
        'e45c639a872edabcdec978adeab5cb7944ed84e334b22611702a2ab052dd4624',
    ),
    'corpus-600': (
        EXPECTED_FIXTURE,
        'corpus-600',
        EXPECTED_APRIL_COMMIT,
        '367bf8b3a45700aa6c0bc44089b8a4db623dd909f88d7fc2935a066418d3d4cb',
        'c41f6a1e60688d29cfdc1171028b17c3b7bc75e205c956d84d012e78ec2e0a67',
        'b4db5c8a2bc7e5fc0d523649433da2085613061723dbddbd2c75d715c11494d3',
        'a27248481987e94a95cd2a1261ec7f2900b097c84bc1b670ab85f92c0db63f78',
        'f5a5265143d423af',
        '995d8f69982fd46fba83233c85ac853e3a89dd2a9718f027c6c1c5b65d64b02c',
        '23b0fc0cf8c48c6fb689876bb617e79149bd00c4089998715057133d989117c0',
        '6a4fcb1266edfdcd76372e428989af0f3092ef79dc944d62116fbe3e09198a99',
        916,
        'b30f9c53ed2c3f68e82f24d9e46b7f8fcc3da0a21d99fd0966107e887441d244',
        '5301b80edf7966dbcd1d129d49ace9cda8356c393fb406b8deaf2653bd6c21fc',
        '20cbe0f2b3438b127959bcdc8f3d8eb77220ee2185a6a83a28d0ca90cdc3bd16',
        '9ea48b303f41fcf088f64a00b734a49589bb047052f6667facf133ed4476c0a0',
        32,
        600,
        2_143_539_376,
        17,
        23,
        29,
        31,
        37,
        41,
        32,
        '8eb7508044a807f353ad6ec6192de29dfc689c247a8ffd27d096744a51555745',
        '23dcc56d7a6843cd3faea7184e24ab681c6bbe0866b6a4576e8a614783d4c445',
        '77039a818119c17fc30a510100c5a784a62106600f02f69e57e5fe788f6a7ba9',
    ),
}


def _sample_payload(schema='pokezero.table-gate.report'):
    if schema == 'pokezero.table_gate.receipt.v1':
        return dict(schema=schema, qualifying=False, evidence='cpu-fixture', verdict='identical')
    if schema == 'pokezero.table_gate.v1':
        return dict(schema=schema, profile='complete', qualifying=False, states=3)
    return dict(schema=schema, profile='tables', identical=True)


def _good_envelope(profile='tables-24', measurement='tables', schema='pokezero.table-gate.report'):
    return F.wrap_regression_report(
        _sample_payload(schema),
        profile=profile,
        measurement=measurement,
        base_mechanics_revision=EXPECTED_APRIL_COMMIT,
        head_mechanics_revision=EXPECTED_DEC_COMMIT,
        payload_schema=schema,
    )


def _malformed_profiles():
    good_raw = EXPECTED_PROFILES['tables-24']
    good = F.get_regression_profile('tables-24')

    class ProfileSub(F.RegressionProfile):
        def identity(self):
            return dict(zip(F.RegressionProfile._fields, good_raw))

        def __eq__(self, other):
            return True

    extra = ['mutable']
    overlong = tuple.__new__(F.RegressionProfile, (*good_raw, extra))
    shortened = tuple.__new__(F.RegressionProfile, good_raw[:-1])
    bad = [
        ('none', None),
        ('plain_tuple', tuple(good_raw)),
        ('subclass', tuple.__new__(ProfileSub, good_raw)),
        ('overlong_before_mutate', overlong),
        ('shortened', shortened),
    ]
    # UserString in every str field; bool in every int field; altered value in every field.
    for idx, fname in enumerate(F.RegressionProfile._fields):
        row = list(good_raw)
        if type(row[idx]) is str:
            row[idx] = UserString(row[idx])
            bad.append((f'userstring_{fname}', tuple.__new__(F.RegressionProfile, tuple(row))))
            row2 = list(good_raw)
            row2[idx] = ('0' * len(row2[idx])) if all(c in '0123456789abcdef' for c in row2[idx]) and len(row2[idx]) in (16, 40, 64) else 'other-value'
            bad.append((f'altered_{fname}', tuple.__new__(F.RegressionProfile, tuple(row2))))
        else:
            row[idx] = True
            bad.append((f'bool_in_int_{fname}', tuple.__new__(F.RegressionProfile, tuple(row))))
            row2 = list(good_raw)
            row2[idx] = row2[idx] + 1
            bad.append((f'altered_{fname}', tuple.__new__(F.RegressionProfile, tuple(row2))))
    # Also mutate extra element on overlong instance.
    extra.append('mutated')
    bad.append(('overlong_after_mutate', overlong))
    # Ensure good still validates.
    assert F.validate_regression_profile(good) == good
    return bad


def _malformed_envelopes():
    good = _good_envelope()
    good_raw = tuple(tuple.__iter__(good))

    class EnvSub(F.RegressionReceiptEnvelope):
        def identity(self):
            return dict(zip(F.RegressionReceiptEnvelope._fields, good_raw))

        def __eq__(self, other):
            return True

    extra = ['x']
    overlong = tuple.__new__(F.RegressionReceiptEnvelope, (*good_raw, extra))
    shortened = tuple.__new__(F.RegressionReceiptEnvelope, good_raw[:-1])
    bad = [
        ('none', None),
        ('plain_tuple', tuple(good_raw)),
        ('subclass', tuple.__new__(EnvSub, good_raw)),
        ('overlong', overlong),
        ('shortened', shortened),
    ]
    for idx, fname in enumerate(F.RegressionReceiptEnvelope._fields):
        row = list(good_raw)
        row[idx] = UserString(row[idx])
        bad.append((f'userstring_{fname}', tuple.__new__(F.RegressionReceiptEnvelope, tuple(row))))
        row2 = list(good_raw)
        if fname == 'payload_json':
            row2[idx] = '{"identical":false,"profile":"tables","schema":"pokezero.table-gate.report"}'
        elif fname == 'payload_sha256':
            row2[idx] = '0' * 64
        elif fname in ('base_mechanics_revision', 'head_mechanics_revision'):
            row2[idx] = 'not-a-hex-commit'
        else:
            row2[idx] = 'tampered'
        bad.append((f'altered_{fname}', tuple.__new__(F.RegressionReceiptEnvelope, tuple(row2))))
    # Non-canonical JSON with matching sha256
    non_canon = '{ "identical": true, "profile": "tables", "schema": "pokezero.table-gate.report" }'
    row_nc = list(good_raw)
    row_nc[11] = hashlib.sha256(non_canon.encode()).hexdigest()
    row_nc[12] = non_canon
    bad.append(('non_canonical_json', tuple.__new__(F.RegressionReceiptEnvelope, tuple(row_nc))))
    return bad


def _malformed_worlds():
    class WorldSub(F.RegressionFixtureWorld):
        def identity(self):
            return dict(fixture=EXPECTED_FIXTURE, profile='tables-24')

        def __eq__(self, other):
            return True

    return [
        ('none', None),
        ('plain_tuple', EXPECTED_PROFILES['tables-24']),
        ('dict', dict(fixture=EXPECTED_FIXTURE)),
        ('unregistered_exact', object.__new__(F.RegressionFixtureWorld)),
        ('subclass', object.__new__(WorldSub)),
    ]


def _malformed_prepared():
    class PrepSub(F.RegressionPrepared):
        def identity(self):
            return dict(fixture=EXPECTED_FIXTURE, profile='tables-24')

        def __eq__(self, other):
            return True

    return [
        ('none', None),
        ('plain_tuple', (None, None)),
        ('dict', dict(engine_tables=None, observation_tables=None)),
        ('unregistered_exact', object.__new__(F.RegressionPrepared)),
        ('subclass', object.__new__(PrepSub)),
    ]


def _malformed_fixture_mechanics_revisions():
    good_sha = 'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9'
    good_rev = EXPECTED_APRIL_COMMIT

    class TupleSub(tuple):
        pass

    return [
        ('none', None),
        ('list', [good_sha, good_rev]),
        ('tuple_subclass', TupleSub((good_sha, good_rev))),
        ('short', (good_sha,)),
        ('overlong', (good_sha, good_rev, 'extra')),
        ('userstring_sha', (UserString(good_sha), good_rev)),
        ('userstring_rev', (good_sha, UserString(good_rev))),
        ('uppercase_sha', (good_sha.upper(), good_rev)),
        ('wrong_sha', ('0' * 64, good_rev)),
        ('wrong_rev', (good_sha, EXPECTED_DEC_COMMIT)),
        ('int_in_sha', (123, good_rev)),
        ('bool_in_rev', (good_sha, True)),
    ]


class RegressionProfileAdversaryTests(unittest.TestCase):
    """Validator checklist (rules 1-9b) on RegressionProfile and REGRESSION_PROFILES."""

    def test_both_profiles_registered_and_match_independent_literals(self):
        self.assertIs(type(F.REGRESSION_PROFILES), MappingProxyType)
        self.assertEqual(set(F.REGRESSION_PROFILES), {'tables-24', 'corpus-600'})
        for name, expected_raw in EXPECTED_PROFILES.items():
            prof = F.get_regression_profile(name)
            self.assertIs(type(prof), F.RegressionProfile)
            self.assertEqual(tuple(tuple.__iter__(prof)), expected_raw)
            self.assertEqual(prof.name, name)
            self.assertEqual(prof.fixture, EXPECTED_FIXTURE)
            self.assertEqual(prof.showdown_commit, EXPECTED_APRIL_COMMIT)
        self.assertNotEqual(
            F.get_regression_profile('tables-24').pool_content_sha256,
            F.get_regression_profile('corpus-600').pool_content_sha256,
        )

    def test_immutability_attacks_fail(self):
        prof = F.get_regression_profile('tables-24')
        with self.assertRaises(TypeError):
            vars(prof)
        with self.assertRaises(AttributeError):
            object.__setattr__(prof, 'games', 99)
        with self.assertRaises(TypeError):
            prof.__init__()
        with self.assertRaises(AttributeError):
            prof.games = 99
        with self.assertRaises(TypeError):
            prof[0] = 'x'
        with self.assertRaises(F.RegressionFixtureError):
            prof._replace(games=99)
        with self.assertRaises(F.RegressionFixtureError):
            prof._replace(team_seed=1)
        with self.assertRaises(F.RegressionFixtureError):
            F.RegressionProfile(*EXPECTED_PROFILES['tables-24'][:-1])
        with self.assertRaises(F.RegressionFixtureError):
            F.get_regression_profile(UserString('tables-24'))
        with self.assertRaises(F.RegressionFixtureError):
            F.get_regression_profile('unknown-profile')

    def test_registry_validation_refuses_tampered_mappings(self):
        good = F.REGRESSION_PROFILES
        self.assertIs(F.validate_regression_profiles(good), good)
        for label, bad in (
            ('plain_dict', dict(good)),
            ('empty', MappingProxyType({})),
            ('missing_key', MappingProxyType({'tables-24': good['tables-24']})),
            ('extra_key', MappingProxyType(dict(good, extra=good['tables-24']))),
            ('swapped_key', MappingProxyType({'tables-24': good['corpus-600'], 'corpus-600': good['tables-24']})),
            ('userstring_key', MappingProxyType({UserString('tables-24'): good['tables-24'], 'corpus-600': good['corpus-600']})),
        ):
            with self.subTest(label=label):
                with self.assertRaises(F.RegressionFixtureError):
                    F.validate_regression_profiles(bad)

    def test_rule_9b_methods_properties_unbound_and_subclass(self):
        good = F.get_regression_profile('tables-24')
        bad_list = _malformed_profiles()
        for label, bad in bad_list:
            with self.subTest(label=label):
                with self.assertRaises(F.RegressionFixtureError):
                    F.validate_regression_profile(bad)
                for fname in F.RegressionProfile._fields:
                    prop = getattr(F.RegressionProfile, fname)
                    with self.assertRaises(F.RegressionFixtureError):
                        prop.fget(bad)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile.identity(bad)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile.sha256.fget(bad)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile._asdict(bad)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile._replace(bad, games=8)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile.count(bad, 8)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile.index(bad, 8)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile.__repr__(bad)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile.__hash__(bad)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile.__eq__(bad, good)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionProfile.__ne__(bad, good)
                if bad is not None:
                    with self.assertRaises(F.RegressionFixtureError):
                        F.RegressionProfile.__eq__(good, bad)
                    with self.assertRaises(F.RegressionFixtureError):
                        F.RegressionProfile.__ne__(good, bad)
                else:
                    self.assertFalse(F.RegressionProfile.__eq__(good, None))
                    self.assertTrue(F.RegressionProfile.__ne__(good, None))


class RegressionEnvelopeTests(unittest.TestCase):
    """Validator checklist (rules 1-9b) and schema enforcement on RegressionReceiptEnvelope."""

    def test_valid_envelopes_and_human_summary_header(self):
        for profile, meas, schema in (
            ('tables-24', 'tables', 'pokezero.table-gate.report'),
            ('corpus-600', 'stored-state', 'pokezero.table_gate.v1'),
            ('corpus-600', 'fresh-replay', 'pokezero.table_gate.receipt.v1'),
        ):
            with self.subTest(profile=profile, meas=meas, schema=schema):
                env = _good_envelope(profile, meas, schema)
                doc = env.to_dict()
                self.assertEqual(set(doc), set(F.ENVELOPE_KEYS))
                roundtrip = F.read_regression_envelope(
                    env.to_json(),
                    expected_profile=profile,
                    expected_measurement=meas,
                    expected_payload_schema=schema,
                )
                self.assertEqual(roundtrip, env)
                header = F.human_summary_header(env)
                self.assertIn(EXPECTED_FIXTURE, header)
                self.assertIn(profile, header)
                self.assertIn(EXPECTED_APRIL_COMMIT, header)
                self.assertIn(EXPECTED_DEC_COMMIT, header)
                self.assertIn(EXPECTED_PURPOSE, header)
                self.assertIn(EXPECTED_QUALIFICATION, header)
                self.assertIn(F.MEASUREMENT_SCOPES[meas], header)

    def test_bare_report_and_tampered_envelopes_refused(self):
        env = _good_envelope()
        doc = env.to_dict()
        # Bare report without envelope
        with self.assertRaises(F.RegressionFixtureError):
            F.read_regression_envelope(_sample_payload())
        # Missing/extra key
        missing = dict(doc)
        del missing['purpose']
        with self.assertRaises(F.RegressionFixtureError):
            F.read_regression_envelope(missing)
        extra = dict(doc, operational_admission=True)
        with self.assertRaises(F.RegressionFixtureError):
            F.read_regression_envelope(extra)
        # Altered purpose / qualification / input_revision / profile / measurement_scope
        for key, val in (
            ('purpose', 'operational qualification'),
            ('qualification', 'qualified for training'),
            ('input_revision', EXPECTED_DEC_COMMIT),
            ('profile', 'custom-99'),
            ('measurement_scope', 'wrong scope'),
        ):
            bad = dict(doc, **{key: val})
            with self.subTest(key=key):
                with self.assertRaises(F.RegressionFixtureError):
                    F.read_regression_envelope(bad)
        # Tampered payload under retained payload_sha256
        tampered = json.loads(env.to_json())
        tampered['payload']['identical'] = False
        with self.assertRaises(F.RegressionFixtureError):
            F.read_regression_envelope(tampered)
        # Diagnostic v1 payload claiming qualifying=True must refuse.
        with self.assertRaises(F.RegressionFixtureError):
            F.wrap_regression_report(
                dict(schema='pokezero.table_gate.v1', qualifying=True),
                profile='corpus-600',
                measurement='stored-state',
                base_mechanics_revision=EXPECTED_APRIL_COMMIT,
                head_mechanics_revision=EXPECTED_DEC_COMMIT,
            )
        # Receipt v1 payload missing bool qualifying or str evidence must refuse.
        with self.assertRaises(F.RegressionFixtureError):
            F.wrap_regression_report(
                dict(schema='pokezero.table_gate.receipt.v1', qualifying='yes', evidence=123),
                profile='corpus-600',
                measurement='fresh-replay',
                base_mechanics_revision=EXPECTED_APRIL_COMMIT,
                head_mechanics_revision=EXPECTED_DEC_COMMIT,
            )
        # Duplicate JSON key refused
        dup_json = '{"schema":"a","schema":"b"}'
        with self.assertRaises(F.RegressionFixtureError):
            F.read_regression_envelope(dup_json)

    def test_rule_9b_envelope_adversary(self):
        good = _good_envelope()
        with self.assertRaises(TypeError):
            vars(good)
        with self.assertRaises(AttributeError):
            object.__setattr__(good, 'purpose', 'x')
        with self.assertRaises(TypeError):
            good.__init__()
        for label, bad in _malformed_envelopes():
            with self.subTest(label=label):
                with self.assertRaises(F.RegressionFixtureError):
                    F.validate_regression_envelope(bad)
                for fname in F.RegressionReceiptEnvelope._fields:
                    with self.assertRaises(F.RegressionFixtureError):
                        getattr(F.RegressionReceiptEnvelope, fname).fget(bad)
                for mname in ('payload', 'to_dict', 'to_json', 'identity', '_asdict', '__repr__', '__hash__'):
                    with self.assertRaises(F.RegressionFixtureError):
                        getattr(F.RegressionReceiptEnvelope, mname)(bad)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionReceiptEnvelope.sha256.fget(bad)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionReceiptEnvelope.__eq__(bad, good)
                with self.assertRaises(F.RegressionFixtureError):
                    F.RegressionReceiptEnvelope.__ne__(bad, good)
                if bad is not None:
                    with self.assertRaises(F.RegressionFixtureError):
                        F.RegressionReceiptEnvelope.__eq__(good, bad)
                    with self.assertRaises(F.RegressionFixtureError):
                        F.RegressionReceiptEnvelope.__ne__(good, bad)


class OpaqueHandleAndIntrospectiveAdversaryTests(unittest.TestCase):
    """Rules 7, 8, 9b, 11: opaque handle hardening and exhaustive public-callable adversary."""

    # Explicit classification of EVERY public callable in gpu_engine.table_gate_fixture (rule 7 & 8).
    # Any public callable not in this table fails test_introspective_public_callable_adversary.
    PUBLIC_CALLABLE_TABLE = {
        'RegressionFixtureError': ('non_taker', 'exception class'),
        'RegressionProfile': ('non_taker', 'constructor tested in RegressionProfileAdversaryTests'),
        'RegressionReceiptEnvelope': ('non_taker', 'constructor tested in RegressionEnvelopeTests'),
        'RegressionFixtureWorld': ('non_taker', 'opaque handle; direct construction refused'),
        'RegressionPrepared': ('non_taker', 'opaque handle; direct construction refused'),
        'validate_regression_profile': ('taker', 'profile'),
        'validate_regression_profiles': ('taker', 'profiles_registry'),
        'get_regression_profile': ('non_taker', 'takes str profile name'),
        'validate_fixture_mechanics_revision': ('taker', 'fixture_mechanics_revision'),
        'resolve_fixture_mechanics_revision': ('non_taker', 'takes 64-hex stored fixture sha256 str'),
        'require_identical_committed_fixtures': ('non_taker', 'takes base_tree and head_tree paths'),
        'stored_state_field_digests': ('non_taker', 'takes an encoder-only Encoded'),
        'compare_stored_state_encoding': ('non_taker', 'takes an encoder-only Encoded of the stored states'),
        'validate_regression_envelope': ('taker', 'envelope'),
        'wrap_regression_report': ('non_taker', 'takes raw payload dict and str metadata'),
        'read_regression_envelope': ('non_taker', 'takes JSON str or dict'),
        'human_summary_header': ('taker', 'envelope'),
        'tree_mechanics_revision': ('non_taker', 'takes git repo path and commit sha'),
        'verify_april_simulator_root': ('non_taker', 'takes filesystem path'),
        'pool_content_sha256': ('non_taker', 'takes ConstructorPool'),
        'source_content_sha256': ('non_taker', 'takes Gen3RandbatSource'),
        'dex_content_sha256': ('non_taker', 'takes ShowdownDex'),
        'vocabulary_content_sha256': ('non_taker', 'takes CategoryVocabulary'),
        'contract_identity_sha256': ('non_taker', 'takes ActorContract'),
        'calc_config_sha256': ('non_taker', 'takes V5ModelConfig'),
        'catalog_binding_sha256': ('non_taker', 'takes encoder catalog'),
        'verify_pre_guard_input_digests': ('non_taker', 'takes pre-guard digest dict'),
        'build_regression_fixture_world': ('non_taker', 'takes profile name and simulator_root'),
        'validate_regression_world': ('taker', 'world'),
        'regression_world_parts': ('taker', 'world'),
        'prepare_regression_fixture': ('taker', 'world'),
        'validate_regression_prepared': ('taker', 'prepared'),
        'unwrap_regression_tables': ('taker', 'prepared'),
        'build_regression_k1': ('taker', 'world'),
        'build_regression_calc_config': ('taker', 'world'),
        'build_regression_calc_tables': ('taker', 'world'),
        'compile_regression_catalog': ('taker', 'world'),
        'compile_independent_regression_bundle': ('taker', 'world'),
        'verify_8game_regression_fixture': ('non_taker', 'takes work_dir, simulator_root, and output path'),
        'main': ('non_taker', 'CLI entry point taking argv list'),
    }

    def test_opaque_handles_are_not_tuples_and_block_direct_construction_copy_pickle(self):
        from gpu_engine.v5_device_backend import Prepared
        from pokezero.live_protocol_actor import ActorContract

        for cls in (F.RegressionFixtureWorld, F.RegressionPrepared):
            self.assertFalse(issubclass(cls, tuple))
            self.assertFalse(issubclass(cls, Prepared))
            self.assertFalse(issubclass(cls, ActorContract))
            self.assertFalse(hasattr(cls, '_asdict'))
            self.assertFalse(hasattr(cls, '_replace'))
            with self.assertRaises(F.RegressionFixtureError):
                cls()
            unreg = object.__new__(cls)
            with self.assertRaises(TypeError):
                vars(unreg)
            with self.assertRaises(AttributeError):
                object.__setattr__(unreg, 'injected', 1)
            with self.assertRaises(TypeError):
                unreg.__init__()
            with self.assertRaises(TypeError):
                iter(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                copy.copy(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                copy.deepcopy(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                pickle.dumps(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                cls.identity(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                cls.fixture.fget(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                cls.profile.fget(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                cls.__repr__(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                cls.__hash__(unreg)
            with self.assertRaises(F.RegressionFixtureError):
                cls.__eq__(unreg, None)
            with self.assertRaises(F.RegressionFixtureError):
                cls.__ne__(unreg, None)

    def test_introspective_public_callable_adversary(self):
        defined = {
            name: obj
            for name, obj in inspect.getmembers(F)
            if not name.startswith('_')
            and callable(obj)
            and getattr(obj, '__module__', None) == F.__name__
        }
        unclassified = sorted(set(defined) - set(self.PUBLIC_CALLABLE_TABLE))
        stale = sorted(set(self.PUBLIC_CALLABLE_TABLE) - set(defined))
        self.assertEqual(unclassified, [], f'unclassified public callables: {unclassified}')
        self.assertEqual(stale, [], f'stale entries in PUBLIC_CALLABLE_TABLE: {stale}')

        generators = {
            'profile': _malformed_profiles(),
            'profiles_registry': [
                ('plain_dict', dict(F.REGRESSION_PROFILES)),
                ('empty', MappingProxyType({})),
                ('none', None),
            ],
            'fixture_mechanics_revision': _malformed_fixture_mechanics_revisions(),
            'envelope': _malformed_envelopes(),
            'world': _malformed_worlds(),
            'prepared': _malformed_prepared(),
        }

        for name, (role, kind) in sorted(self.PUBLIC_CALLABLE_TABLE.items()):
            if role != 'taker':
                continue
            fn = defined[name]
            for label, bad in generators[kind]:
                with self.subTest(callable=name, bad=label):
                    with self.assertRaises(F.RegressionFixtureError):
                        fn(bad)


class AuthoritySeparationAndPreGuardTests(unittest.TestCase):
    """Section E separation and narrowly scoped pre-guard base compatibility."""

    def test_trusted_historical_fixtures_and_regression_profiles_are_separate_authorities(self):
        trusted = G.TRUSTED_HISTORICAL_FIXTURES
        profiles = F.REGRESSION_PROFILES
        self.assertEqual(set(trusted) & set(profiles), set())
        for entry in trusted.values():
            with self.assertRaises(F.RegressionFixtureError):
                F.validate_regression_profile(entry)
        for entry in profiles.values():
            with self.assertRaises(G.Refused):
                G.validate_trusted_historical_fixture(entry)
        with self.assertRaises(F.RegressionFixtureError):
            F.validate_regression_profiles(trusted)
        with self.assertRaises(G.Refused):
            G.validate_trusted_historical_fixtures(profiles)

    def test_pre_guard_tree_classification_never_falls_back_on_guarded_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pre = root / 'pre'
            (pre / 'gpu_engine').mkdir(parents=True)
            self.assertEqual(tt.tree_build_mode(pre), tt.BUILD_MODE_PRE_GUARD)

            post = root / 'post'
            (post / 'gpu_engine').mkdir(parents=True)
            (post / 'gpu_engine' / 'table_gate_fixture.py').write_text('# fixture\n')
            (post / 'gpu_engine' / 'mechanics_guard.py').write_text('# guard\n')
            self.assertEqual(tt.tree_build_mode(post), tt.BUILD_MODE_FIXTURE)

            guarded_only = root / 'guarded_only'
            (guarded_only / 'gpu_engine').mkdir(parents=True)
            (guarded_only / 'gpu_engine' / 'mechanics_guard.py').write_text('# guard\n')
            with self.assertRaises(tt.Refused) as caught:
                tt.tree_build_mode(guarded_only)
            self.assertIn('pre-guard compatibility is refused on guarded trees', str(caught.exception))

            linked = root / 'linked'
            (linked / 'gpu_engine').mkdir(parents=True)
            os.symlink('/etc/hostname', linked / 'gpu_engine' / 'table_gate_fixture.py')
            with self.assertRaises(tt.Refused):
                tt.tree_build_mode(linked)

    def test_verify_pre_guard_input_digests_enforces_exact_april_literals(self):
        prof = F.get_regression_profile('tables-24')
        good = dict(
            source_hash=prof.source_hash,
            source_content_sha256=prof.source_content_sha256,
            dex_content_sha256=prof.dex_content_sha256,
            vocabulary_content_sha256=prof.vocabulary_content_sha256,
            vocabulary_size=prof.vocabulary_size,
            contract_identity_sha256=prof.contract_identity_sha256,
            pool_content_sha256=prof.pool_content_sha256,
            k1_prior_sha256=prof.k1_prior_sha256,
            k1_tables_sha256=prof.k1_tables_sha256,
            calc_config_sha256=prof.calc_config_sha256,
        )
        self.assertEqual(F.verify_pre_guard_input_digests(good), good)
        for key in good:
            tampered = dict(good)
            tampered[key] = (good[key] + 1) if type(good[key]) is int else ('0' * len(good[key]))
            with self.subTest(tampered=key):
                with self.assertRaises(F.RegressionFixtureError):
                    F.verify_pre_guard_input_digests(tampered)
        missing = dict(good)
        del missing['pool_content_sha256']
        with self.assertRaises(F.RegressionFixtureError):
            F.verify_pre_guard_input_digests(missing)
        extra = dict(good, extra='x')
        with self.assertRaises(F.RegressionFixtureError):
            F.verify_pre_guard_input_digests(extra)

    def test_table_gate_full_keeps_exact_11_test_ids(self):
        import ast
        full_path = Path(__file__).resolve().with_name('test_table_gate_full.py')
        tree = ast.parse(full_path.read_text(encoding='utf-8'))
        found = sorted(
            node.name
            for cls in tree.body if isinstance(cls, ast.ClassDef)
            for node in cls.body if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')
        )
        expected = sorted((
            'test_recording_is_many_distinct_real_decision_states',
            'test_gate_encoding_equals_direct_production_calls',
            'test_base_versus_head_on_a_common_recording',
            'test_self_gate_replay_is_byte_identical',
            'test_self_gate_is_byte_identical_in_every_channel',
            'test_fail_one_k1_prior_lane',
            'test_fail_one_belief_fact_mask_bit',
            'test_fail_one_calculator_class_table_entry',
            'test_fail_one_category_vocabulary_row_and_the_actor_sees_it',
            'test_stored_fixture_is_these_states',
            'test_oracle_lowers_to_the_gates_engine_programs',
        ))
        self.assertEqual(found, expected)

    def test_fixture_mechanics_revision_literal_and_digest_check(self):
        from gpu_engine.table_gate_world import CANONICAL_CORPUS, FIXTURE, fixture_digest
        self.assertIs(type(F.FIXTURE_MECHANICS_REVISION), tuple)
        self.assertEqual(F.FIXTURE_MECHANICS_REVISION, (CANONICAL_CORPUS['fixture_sha256'], EXPECTED_APRIL_COMMIT))
        measured_sha = fixture_digest(FIXTURE)
        self.assertEqual(measured_sha, F.FIXTURE_MECHANICS_REVISION[0])
        self.assertEqual(F.resolve_fixture_mechanics_revision(measured_sha), EXPECTED_APRIL_COMMIT)
        for bad in ('0' * 64, UserString(measured_sha), measured_sha.upper(), measured_sha[:63], None, 123):
            with self.subTest(bad=bad):
                with self.assertRaises(F.RegressionFixtureError):
                    F.resolve_fixture_mechanics_revision(bad)
        for label, bad_binding in _malformed_fixture_mechanics_revisions():
            with self.subTest(binding=label):
                with self.assertRaises(F.RegressionFixtureError):
                    F.validate_fixture_mechanics_revision(bad_binding)
        with tempfile.TemporaryDirectory() as td:
            base_t, head_t = Path(td) / 'base', Path(td) / 'head'
            rel = Path('tests') / 'fixtures' / 'table_gate' / 'states.npz'
            for root in (base_t, head_t):
                (root / rel).parent.mkdir(parents=True)
                shutil.copy2(FIXTURE, root / rel)
            self.assertEqual(F.require_identical_committed_fixtures(base_t, head_t), measured_sha)
            # 1-byte difference between base and head fixtures refuses
            raw = bytearray((head_t / rel).read_bytes())
            raw[-1] ^= 1
            (head_t / rel).write_bytes(bytes(raw))
            with self.assertRaises(F.RegressionFixtureError):
                F.require_identical_committed_fixtures(base_t, head_t)
            # Identical non-canonical NPZ array bytes also refuse (valid NPZ, wrong digest)
            import numpy as np
            with np.load(FIXTURE) as loaded:
                altered = {k: np.array(loaded[k], copy=True) for k in loaded.files}
            altered['steps'][0] ^= 1
            np.savez(base_t / rel, **altered)
            shutil.copy2(base_t / rel, head_t / rel)
            with self.assertRaises(F.RegressionFixtureError):
                F.require_identical_committed_fixtures(base_t, head_t)
            # Symlink refuses
            (head_t / rel).unlink()
            os.symlink(FIXTURE, head_t / rel)
            with self.assertRaises(F.RegressionFixtureError):
                F.require_identical_committed_fixtures(base_t, head_t)

    def test_verify_8game_regression_fixture_diagnose_contract_and_refusals(self):
        """Verify the registered 8-game verification entry point against diagnose (exit 4)
        and its envelope & Rule 2b checks without requiring GPU compilation."""
        from types import SimpleNamespace
        from unittest import mock

        good_diag = dict(
            schema='pokezero.table_gate.v1',
            profile='complete',
            identical=True,
            states=128,
            bytes_compared=4096,
            differing_bytes=0,
            qualifying=False,
            label='diagnostic, not a qualifying comparison',
            corpus=dict(a='a recording, not a stored fixture', b='a recording, not a stored fixture'),
        )

        def _run_case(diag_rc, diag_payload):
            with tempfile.TemporaryDirectory() as td:
                wdir = Path(td) / 'work'
                env_out = Path(td) / 'envelope.json'
                calls = []

                def fake_run(cmd, **kwargs):
                    calls.append(cmd)
                    sub = cmd[4]
                    if sub == 'diagnose':
                        json_path = Path(cmd[cmd.index('--json') + 1])
                        json_path.write_text(json.dumps(diag_payload), encoding='utf-8')
                        return SimpleNamespace(returncode=diag_rc, stdout='', stderr='')
                    return SimpleNamespace(returncode=0, stdout='', stderr='')

                with mock.patch.object(F, 'verify_april_simulator_root', lambda r: dict(root=str(r), commit=EXPECTED_APRIL_COMMIT)), \
                        mock.patch('subprocess.run', side_effect=fake_run):
                    res = F.verify_8game_regression_fixture(
                        wdir, simulator_root='/data/showdown-april', envelope_out=env_out, compare_mode='diagnose',
                    )
                    written = F.read_regression_envelope(
                        env_out.read_text(encoding='utf-8'),
                        expected_profile=F.PROFILE_TABLES,
                        expected_measurement='fresh-replay',
                        expected_payload_schema='pokezero.table_gate.v1',
                    )
                    return res, written, calls

        res, written, calls = _run_case(4, good_diag)
        self.assertEqual([c[4] for c in calls], ['record', 'replay', 'diagnose'])
        self.assertEqual(res['comparison_exit_code'], 4)
        self.assertEqual(res['profile'], 'tables-24')
        self.assertEqual(res['measurement'], 'fresh-replay')
        self.assertEqual(res['differing_bytes'], 0)
        self.assertEqual(written.purpose, EXPECTED_PURPOSE)
        self.assertEqual(written.qualification, EXPECTED_QUALIFICATION)

        # diagnose exit 0 (never valid for diagnose) or exit 5 (DIAGNOSE_DIFFERENT) must refuse
        for bad_rc in (0, 2, 5):
            with self.subTest(bad_rc=bad_rc):
                with self.assertRaises(F.RegressionFixtureError):
                    _run_case(bad_rc, good_diag)

        # qualifying=True, differing_bytes!=0, bool-as-int (Rule 2b), vacuous states=0 must refuse
        for label, bad_payload in (
            ('qualifying_true', dict(good_diag, qualifying=True)),
            ('identical_false', dict(good_diag, identical=False)),
            ('differing_nonzero', dict(good_diag, differing_bytes=1)),
            ('bool_as_int_diff', dict(good_diag, differing_bytes=False)),
            ('bool_as_int_states', dict(good_diag, states=True)),
            ('vacuous_states', dict(good_diag, states=0)),
        ):
            with self.subTest(bad_payload=label):
                with self.assertRaises(F.RegressionFixtureError):
                    _run_case(4, bad_payload)

        # Exclusive envelope_out: existing file must refuse
        with tempfile.TemporaryDirectory() as td:
            existing = Path(td) / 'existing.json'
            existing.write_text('{}\n')
            with self.assertRaises(F.RegressionFixtureError):
                F.verify_8game_regression_fixture(
                    Path(td) / 'w', simulator_root='/data/showdown-april', envelope_out=existing, compare_mode='diagnose',
                )


@requires_showdown('requires the clean registered April Showdown checkout')
class RealAprilFixtureAndNegativeEvidenceTests(unittest.TestCase):
    """End-to-end April simulator verification, both bank profiles, mutation re-measurement,
    and gate-side rows of the shared 7-row negative evidence table against mechanics_guard."""

    @classmethod
    def setUpClass(cls):
        from pokezero.local_showdown import default_showdown_root
        cls.root = str(default_showdown_root())
        cls.world_24 = F.build_regression_fixture_world(F.PROFILE_TABLES, simulator_root=cls.root)
        cls.prep_24 = F.prepare_regression_fixture(cls.world_24)
        cls.world_600 = F.build_regression_fixture_world(F.PROFILE_CORPUS, simulator_root=cls.root)
        cls.prep_600 = F.prepare_regression_fixture(cls.world_600)

    @classmethod
    def tearDownClass(cls):
        cls.world_24.close()
        cls.world_600.close()

    def test_both_profiles_build_with_distinct_banks_and_zero_production_receipt_attrs(self):
        self.assertIs(type(self.world_24), F.RegressionFixtureWorld)
        self.assertIs(type(self.prep_24), F.RegressionPrepared)
        self.assertIs(type(self.world_600), F.RegressionFixtureWorld)
        self.assertIs(type(self.prep_600), F.RegressionPrepared)
        self.assertNotEqual(self.world_24, self.world_600)
        self.assertNotEqual(self.prep_24, self.prep_600)
        self.assertEqual(self.world_24, self.world_24)
        self.assertEqual(self.prep_24, self.prep_24)
        # B(2): zero production preparation receipt attributes on RegressionPrepared
        forbidden_attrs = (
            'source_binding_json', 'source_sha256', 'pool_sha256', 'metadata_json',
            'category_sha256', 'category_size', 'declaration_sha256', 'engine_tables',
            'observation_tables', 'catalog', 'source',
        )
        for attr in forbidden_attrs:
            self.assertFalse(hasattr(self.prep_24, attr), f'RegressionPrepared must not expose {attr}')
            self.assertFalse(hasattr(self.prep_600, attr), f'RegressionPrepared must not expose {attr}')

    def test_independent_bundle_b_is_disjoint_and_identical(self):
        import jax
        import numpy as np
        bundle_b = F.compile_independent_regression_bundle(self.world_24, prepared_a=self.prep_24)
        _, obs_a = F.unwrap_regression_tables(self.prep_24)
        a_leaves = jax.tree.leaves(obs_a)
        b_leaves = jax.tree.leaves(bundle_b.observation)
        self.assertEqual(len(a_leaves), len(b_leaves))
        for a, b in zip(a_leaves, b_leaves):
            self.assertIsNot(a, b)
            ua, ub = np.asarray(a), np.asarray(b)
            self.assertEqual((ua.shape, ua.dtype, ua.tobytes()), (ub.shape, ub.dtype, ub.tobytes()))

    def test_a_worktree_root_on_a_branch_reads_its_commit_from_the_common_dir(self):
        """A worktree root's .git is a gitdir pointer; a HEAD on a branch resolves through the worktree's common dir
        (loose ref, then packed refs), and an unresolvable ref or a missing common dir refuses by name."""
        commit = EXPECTED_APRIL_COMMIT
        with tempfile.TemporaryDirectory(prefix='april-worktree-') as td:
            main, root = Path(td) / 'main' / '.git', Path(td) / 'root'
            gitdir = main / 'worktrees' / 'root'
            gitdir.mkdir(parents=True)
            root.mkdir()
            (root / '.git').write_text(f'gitdir: {gitdir}\n')
            (gitdir / 'commondir').write_text('../..\n')
            (gitdir / 'HEAD').write_text('ref: refs/heads/april\n')
            (main / 'refs' / 'heads').mkdir(parents=True)
            (main / 'refs' / 'heads' / 'april').write_text(commit + '\n')
            self.assertEqual(F._read_git_head_pure(root), commit)
            (main / 'refs' / 'heads' / 'april').unlink()
            (main / 'packed-refs').write_text(f'# pack-refs with: peeled\n{commit} refs/heads/april\n')
            self.assertEqual(F._read_git_head_pure(root), commit)
            (main / 'packed-refs').unlink()
            with self.assertRaisesRegex(F.RegressionFixtureError, 'cannot resolve git ref'):
                F._read_git_head_pure(root)
            (gitdir / 'commondir').write_text('../../../missing\n')
            with self.assertRaisesRegex(F.RegressionFixtureError, 'worktree common git dir'):
                F._read_git_head_pure(root)
            (gitdir / 'commondir').unlink()
            (gitdir / 'HEAD').write_text(commit + '\n')          # detached, as tonight's verified roots are
            self.assertEqual(F._read_git_head_pure(root), commit)

    def test_simulator_root_refuses_dirty_substituted_and_wrong_commit_checkouts(self):
        src = Path(self.root).resolve()
        # Copy the simulator source/dist trees into a temporary checkout copy and verify the
        # unmodified copy PASSES before testing each tamper/substitution refusal.
        with tempfile.TemporaryDirectory(prefix='april-sim-adv-') as td:
            sim = Path(td) / 'sim'
            sim.mkdir()
            (sim / '.git').mkdir()
            (sim / '.git' / 'HEAD').write_text(EXPECTED_APRIL_COMMIT + '\n')
            for top in ('sim', 'data', 'dist', 'config'):
                if (src / top).exists():
                    shutil.copytree(src / top, sim / top)
            if (src / 'node_modules').exists():
                os.symlink(src / 'node_modules', sim / 'node_modules')
            if (src / 'package.json').is_file():
                shutil.copy2(src / 'package.json', sim / 'package.json')

            # Positive control: unmodified copy MUST pass (no vacuous test!).
            if shutil.which('git') is None:
                verified = F.verify_april_simulator_root(sim)
                self.assertEqual(verified['commit'], EXPECTED_APRIL_COMMIT)
            else:
                # When git is installed, initialise a real git checkout matching the April commit check
                # only for pure-python/file checks by copying real .git when available.
                shutil.rmtree(sim / '.git')
                if (src / '.git').is_dir():
                    shutil.copytree(src / '.git', sim / '.git')
                else:
                    # A worktree checkout (the verified roots are: .git is a gitdir pointer file). Never write through
                    # it: give the copy its own repository sharing the root's objects, at the root's commit, with its
                    # index read from that commit (the copied files are then clean).
                    import subprocess
                    with tempfile.TemporaryDirectory(prefix='april-sim-clone-') as clone:
                        subprocess.run(['git', 'clone', '--quiet', '--shared', '--no-checkout', str(src), clone + '/c'],
                                       check=True, capture_output=True)
                        shutil.move(clone + '/c/.git', sim / '.git')
                    (sim / '.git' / 'HEAD').write_text(EXPECTED_APRIL_COMMIT + '\n')
                    subprocess.run(['git', '-C', str(sim), 'read-tree', 'HEAD'], check=True, capture_output=True)
                verified = F.verify_april_simulator_root(sim)
                self.assertEqual(verified['commit'], EXPECTED_APRIL_COMMIT)

            # 1. Wrong commit HEAD (even with valid April files!)
            head_file = sim / '.git' / 'HEAD'
            orig_head = head_file.read_text()
            head_file.write_text(EXPECTED_DEC_COMMIT + '\n')
            with self.assertRaises(F.RegressionFixtureError) as caught:
                F.verify_april_simulator_root(sim)
            self.assertIn('expected registered April commit', str(caught.exception))
            head_file.write_text(orig_head)

            # 2. Modified sets.json
            sets_file = sim / 'data/random-battles/gen3/sets.json'
            orig_sets = sets_file.read_bytes()
            sets_file.write_bytes(orig_sets + b' ')
            with self.assertRaises(F.RegressionFixtureError) as caught:
                F.verify_april_simulator_root(sim)
            self.assertTrue(
                'sets.json' in str(caught.exception) or 'dirty' in str(caught.exception),
                str(caught.exception),
            )
            sets_file.write_bytes(orig_sets)

            # 3. Substituted/extra file in relevant source tree
            extra_file = sim / 'data/mods/gen3/substituted.ts'
            extra_file.write_text('// forged\n')
            with self.assertRaises(F.RegressionFixtureError) as caught:
                F.verify_april_simulator_root(sim)
            self.assertTrue(
                'relevant source tree sha256' in str(caught.exception) or 'dirty' in str(caught.exception),
                str(caught.exception),
            )
            extra_file.unlink()

            # 4. Modified built dist/sim/dex.js
            dex_js = sim / 'dist/sim/dex.js'
            orig_dex = dex_js.read_bytes()
            dex_js.write_bytes(orig_dex + b'\n// tampered\n')
            with self.assertRaises(F.RegressionFixtureError) as caught:
                F.verify_april_simulator_root(sim)
            self.assertIn('dist/sim/dex.js', str(caught.exception))
            dex_js.write_bytes(orig_dex)

            # 5. Substituted/extra file in relevant dist tree
            extra_dist = sim / 'dist/sim/substituted.js'
            extra_dist.write_text('// forged\n')
            with self.assertRaises(F.RegressionFixtureError) as caught:
                F.verify_april_simulator_root(sim)
            self.assertIn('relevant dist tree sha256', str(caught.exception))
            extra_dist.unlink()

    def test_stale_cached_source_and_dex_are_refused(self):
        from pokezero import dex as dex_mod, randbat
        resolved = Path(self.root).resolve()

        # Poison _DEX_CACHE with altered species entry under the same April root.
        with dex_mod._DEX_CACHE_LOCK:
            orig_dex = dex_mod._DEX_CACHE.get(resolved)
        self.assertIsNotNone(orig_dex)
        poisoned_dex = dex_mod.ShowdownDex(
            moves=dict(orig_dex.moves),
            species={},
            type_chart=dict(orig_dex.type_chart),
        )
        try:
            with dex_mod._DEX_CACHE_LOCK:
                dex_mod._DEX_CACHE[resolved] = poisoned_dex
            with self.assertRaises(F.RegressionFixtureError) as caught:
                F.build_regression_fixture_world(F.PROFILE_TABLES, simulator_root=self.root)
            self.assertIn('cached dex content', str(caught.exception))
        finally:
            with dex_mod._DEX_CACHE_LOCK:
                dex_mod._DEX_CACHE[resolved] = orig_dex

        # Poison _SOURCE_CACHE with altered universe under the same April source_hash!
        with randbat._SOURCE_CACHE_LOCK:
            keys = [k for k in randbat._SOURCE_CACHE if k[0] == resolved]
            self.assertTrue(keys)
            key = keys[0]
            orig_src = randbat._SOURCE_CACHE[key]
        poisoned_src = randbat.Gen3RandbatSource(
            metadata=orig_src.metadata,
            universes={},
            move_metadata=orig_src.move_metadata,
            species_metadata=orig_src.species_metadata,
        )
        try:
            with randbat._SOURCE_CACHE_LOCK:
                randbat._SOURCE_CACHE[key] = poisoned_src
            with self.assertRaises(F.RegressionFixtureError) as caught:
                F.build_regression_fixture_world(F.PROFILE_TABLES, simulator_root=self.root)
            self.assertIn('cached source content', str(caught.exception))
        finally:
            with randbat._SOURCE_CACHE_LOCK:
                randbat._SOURCE_CACHE[key] = orig_src

    def test_in_place_numerical_mutation_caught_at_admission_boundary(self):
        import jax.numpy as j
        import numpy as np
        # Build a disposable world & prepared handle, then tamper with backing table state
        # to prove unwrap_regression_tables re-measures numerical contents at admission.
        w = F.build_regression_fixture_world(F.PROFILE_TABLES, simulator_root=self.root)
        try:
            p = F.prepare_regression_fixture(w)
            pstate = F._lookup_prepared(p)
            orig_obs = pstate.observation_tables
            mutated_species = np.array(orig_obs.species, copy=True)
            mutated_species[0] = mutated_species[0] ^ 1
            pstate.observation_tables = orig_obs._replace(species=j.asarray(mutated_species))
            with self.assertRaises(F.RegressionFixtureError) as caught:
                F.unwrap_regression_tables(p)
            self.assertIn('mutated after preparation', str(caught.exception))
        finally:
            w.close()

    def test_negative_evidence_gate_side_rows(self):
        """Gate-side containment rows against the mechanics contract guard and raw-table entries."""
        from pokezero.live_protocol_actor import ActorContract
        from gpu_engine import (
            benchmark_device_selfplay,
            device_public_teacher,
            mechanics_guard as mg,
            v2_collector,
            v2_engine_evaluation_device,
            v2_search_head_to_head,
            v5_device_backend,
            v5_device_rollout,
            v5_device_teacher,
        )
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

        parts = F.regression_world_parts(self.world_24)
        reg_engine, reg_obs = F.unwrap_regression_tables(self.prep_24)

        # Row 1: Extracted April contract -> EngineMechanicsMismatch
        with self.assertRaises(mg.EngineMechanicsMismatch):
            mg.require_contract_engine_mechanics(parts['contract'], context='neg:row1')

        # Row 2: RegressionFixtureWorld and RegressionPrepared -> FixtureWorldNotAdmitted
        for obj in (self.world_24, self.prep_24, self.world_600, self.prep_600):
            with self.assertRaises(mg.FixtureWorldNotAdmitted):
                v5_device_backend.RuntimeBackend(obj, parts['pool'])
            with self.assertRaises(mg.FixtureWorldNotAdmitted):
                v5_device_backend.prepare(obj, parts['source'], parts['pool'], source_commit='0' * 40)
            with self.assertRaises(mg.FixtureWorldNotAdmitted):
                mg.require_admitted_prepared(obj, context='neg:row2')
            with self.assertRaises(mg.FixtureWorldNotAdmitted):
                mg.require_admitted_tables(obj, reg_obs, context='neg:row2')
            with self.assertRaises(mg.FixtureWorldNotAdmitted):
                v2_collector.RefillCollector(obj, reg_obs, None, None, None, lanes=1)

        # Row 3: Valid December contract + RegressionPrepared -> FixtureWorldNotAdmitted
        dec_contract = ActorContract.for_set_source(
            'sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION)
        self.assertEqual(
            mg.require_contract_engine_mechanics(dec_contract, context='neg:row3-check'),
            ENGINE_MECHANICS_REVISION,
        )
        with self.assertRaises(mg.FixtureWorldNotAdmitted):
            v5_device_backend.RuntimeBackend(self.prep_24, parts['pool'])
        with self.assertRaises(mg.FixtureWorldNotAdmitted):
            v5_device_teacher.Provider(self.prep_24, None)

        # Row 4: Ordinary-looking v5_device_backend.Prepared reconstructed from regression components
        # (even with forged December metadata_json and source_binding_json!) -> EngineMechanicsMismatch
        forged_meta = dict(parts['metadata'], source_commit_label=ENGINE_MECHANICS_REVISION,
                           mechanics_revision=ENGINE_MECHANICS_REVISION)
        forged_binding = dict(
            source_commit='0' * 40,
            mechanics_revision=ENGINE_MECHANICS_REVISION,
            public_source_sha256='c77b19b6990ed2e5',
            pool_metadata_sha256='0' * 64,
        )
        reconstructed = v5_device_backend.Prepared(
            parts['catalog'],
            parts['source'],
            reg_engine,
            reg_obs,
            'a' * 64,
            json.dumps(forged_meta, sort_keys=True),
            json.dumps(forged_binding, sort_keys=True, separators=(',', ':')),
            'b' * 64,
            parts['vocabulary'].size,
        )
        with self.assertRaises(mg.EngineMechanicsMismatch):
            mg.require_admitted_prepared(reconstructed, context='neg:row4')
        with self.assertRaises(mg.EngineMechanicsMismatch):
            v5_device_backend.RuntimeBackend(reconstructed, parts['pool'])

        # Row 5: Ordinary December-registered Prepared with regression observation_tables OR
        # engine_tables substituted under a retained binding -> EngineMechanicsMismatch
        # Register a synthetic December Prepared handle via the private record, then substitute
        # regression tables while keeping EVERY binding string and weakref registration intact!
        dec_prepared = replace(reconstructed)
        rec = mg._PreparedAdmissionRecord(
            mechanics_revision=ENGINE_MECHANICS_REVISION,
            set_source='sets-24c80eef',
            source_hash='c77b19b6990ed2e5',
            catalog_id=id(dec_prepared.catalog),
            pool_sha256=dec_prepared.pool_sha256,
            metadata_sha256=mg._canonical_sha256(forged_meta),
            source_binding_sha256=dec_prepared.source_sha256,
            category_sha256=dec_prepared.category_sha256,
            category_size=dec_prepared.category_size,
            engine_digest='1' * 64,
            observation_digest='2' * 64,
        )
        import weakref
        with mg._ADMISSION_LOCK:
            mg._ADMITTED_PREPARED[id(dec_prepared)] = (weakref.ref(dec_prepared), rec)
        try:
            with self.assertRaises(mg.EngineMechanicsMismatch):
                mg.require_admitted_prepared(dec_prepared, context='neg:row5-obs-sub')
            with self.assertRaises(mg.EngineMechanicsMismatch):
                v5_device_backend.RuntimeBackend(dec_prepared, parts['pool'])
        finally:
            with mg._ADMISSION_LOCK:
                mg._ADMITTED_PREPARED.pop(id(dec_prepared), None)

        # Row 6: Extracted (engine_tables, observation_tables) pair from RegressionPrepared supplied
        # to EVERY external raw-table collector/search/eval/teacher/benchmark entry -> EngineMechanicsMismatch
        import numpy as np
        cfg = F.build_regression_calc_config(self.world_24)
        bindings = v5_device_rollout.Bindings(
            cfg.category_vocabulary_sha256,
            cfg.label_vocabulary,
            'c' * 64,
            ('d' * 64, 'e' * 64),
            (True, True),
            'f' * 64,
        )
        roster = v2_collector.Roster(
            None,
            bindings,
            ('d' * 64,),
            ((0, 0),),
            np.zeros((1,), np.int32),
            np.zeros((1,), np.int32),
            np.zeros((1,), np.int64),
            np.zeros((1, 2), np.int32),
            np.ones((1, 2), bool),
        )
        for label, call in (
            ('require_admitted_tables', lambda: mg.require_admitted_tables(reg_engine, reg_obs, context='neg:row6')),
            ('RefillCollector', lambda: v2_collector.RefillCollector(reg_engine, reg_obs, cfg, None, roster, lanes=1)),
            ('make_collector', lambda: v5_device_rollout.make_collector(reg_engine, reg_obs, cfg, None, bindings, sampling_seed=1)),
            ('make_batch', lambda: v2_engine_evaluation_device.make_batch(reg_engine, reg_obs, None, None, max_requests=16)),
            ('make_executor', lambda: device_public_teacher.make_executor(reg_engine, reg_obs)),
            ('make_step', lambda: v2_search_head_to_head.make_step(reg_engine, reg_obs, None, sampling_seed=1, max_requests=16)),
            ('make_driver', lambda: benchmark_device_selfplay.make_driver(None, reg_engine, reg_obs, sampling_seed=1)),
            ('measure_pair', lambda: benchmark_device_selfplay.measure_pair(
                None, None, reg_engine, reg_obs, None, None, None, None, None, None, batch=1, sampling_seed=1)),
        ):
            with self.subTest(entry=label):
                with self.assertRaises(mg.EngineMechanicsMismatch):
                    call()

    def test_stored_fixture_equal_and_different_branches_on_real_corpus(self):
        """Exercise both EQUAL and DIFFERENT branches of TableGateFullTests.test_stored_fixture_is_these_states
        in place on CPU against the real committed canonical corpus fixture."""
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest import mock
        import jax
        import numpy as np
        import test_table_gate_full as full_mod
        from gpu_engine import mechanics_pin, transition
        from gpu_engine.table_gate_world import CANONICAL_CORPUS, CorpusWorld, FIXTURE

        parts = F.regression_world_parts(self.world_600)
        engine_tables, obs_tables = F.unwrap_regression_tables(self.prep_600)
        bundle_a = G.Bundle(obs_tables)
        bundle_b = F.compile_independent_regression_bundle(self.world_600, prepared_a=self.prep_600)
        out_shape = jax.eval_shape(
            lambda s: transition.initialize_with_public(s, engine_tables, belief_tables=obs_tables.belief),
            parts['initial'],
        )
        templates = (out_shape.state, out_shape.trackers)
        canonical_snap, canonical_id = G.load_snapshot(FIXTURE, *templates)
        canonical_encoded = G.encode_snapshot(canonical_snap, engine_tables, bundle_a)

        # Build a synthetic fresh-head snapshot with distinct observation bytes (simulating December
        # trajectory divergence from the April canonical fixture) while preserving exact valid shapes.
        fresh_snap = G.Snapshot(
            canonical_snap.steps.copy(),
            canonical_snap.requested.copy(),
            [jax.tree.map(lambda x: np.array(x, copy=True), s) for s in canonical_snap.states],
            [jax.tree.map(lambda x: np.array(x, copy=True), p) for p in canonical_snap.publics],
        )
        fresh_snap.states[0] = fresh_snap.states[0]._replace(
            hp=np.where(fresh_snap.states[0].hp > 1, fresh_snap.states[0].hp - 1, fresh_snap.states[0].hp)
        )
        fresh_encoded = G.encode_snapshot(fresh_snap, engine_tables, bundle_a)
        self.assertNotEqual(
            np.ascontiguousarray(fresh_encoded.observation['numeric_features']).tobytes(),
            np.ascontiguousarray(canonical_encoded.observation['numeric_features']).tobytes(),
        )

        def _make_harness(*, replay_enc, snap_for_recording, tamper_fresh_replay=False, tamper_hist_b=False):
            class _Harness(full_mod.TableGateFullTests):
                _cache = {}

            h = _Harness('test_stored_fixture_is_these_states')
            h.engine_tables = engine_tables
            h.bundle_a = bundle_a
            h.initial = parts['initial']
            h.metadata = parts['metadata']
            h.indices = parts['indices']
            h.design = parts['design']
            h.recording = SimpleNamespace(actions=np.zeros((int(canonical_snap.steps[-1]) + 1, 32, 2), np.int32))
            h.templates = lambda: templates
            h.identity = lambda: {k: v for k, v in canonical_id.items() if k not in ('provenance', 'snapshot_schema')}
            h.mismatches = lambda hdr: sorted(
                k for k in set(h.identity()) | set(k2 for k2 in hdr if k2 not in ('provenance', 'snapshot_schema'))
                if k != 'metadata_sha256' and h.identity().get(k) != hdr.get(k)
            )
            h.provenance = lambda: dict(canonical_id.get('provenance', {}))

            def _bundle_b():
                if not tamper_hist_b:
                    return bundle_b
                obs_bad = bundle_b.observation
                sp = np.array(obs_bad.species, copy=True)
                sp = np.where(sp > 0, sp ^ 1, sp)
                return G.Bundle(obs_bad._replace(species=jax.numpy.asarray(sp)))

            h.bundle_b = _bundle_b

            def _encoded(name, bundle, *, full=False):
                if not tamper_fresh_replay:
                    return replay_enc
                obs_copy = {k: np.array(v, copy=True) for k, v in replay_enc.observation.items()}
                obs_copy['categorical_ids'].reshape(-1)[0] ^= 1
                return replace(replay_enc, observation=obs_copy)

            h.encoded = _encoded

            class _GateProxy:
                Refused = G.Refused
                save_snapshot = staticmethod(G.save_snapshot)
                load_snapshot = staticmethod(G.load_snapshot)
                snapshot_digest = staticmethod(G.snapshot_digest)
                discrete_digest = staticmethod(G.discrete_digest)
                encode_snapshot = staticmethod(G.encode_snapshot)
                _byte_diff = staticmethod(_BYTE_DIFF)

                @staticmethod
                def snapshot(recording, bundle, steps):
                    return snap_for_recording

                @staticmethod
                def record(*args, **kwargs):
                    return h.recording

                @staticmethod
                def encode(recording, bundle, **kwargs):
                    return _encoded('a', bundle, full=False)

            h.gate = _GateProxy
            return h

        # 1. EQUAL branch (patched ENGINE_MECHANICS_REVISION == April pin):
        #    (a) matching historical replay passes & emits historical_reproduction;
        #    (b) POKEZERO_TABLE_GATE_FIXTURE_OUT passes check_reproduction;
        #    (c) diverging replay fails by AssertionError.
        with mock.patch.object(mechanics_pin, 'ENGINE_MECHANICS_REVISION', EXPECTED_APRIL_COMMIT):
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop('POKEZERO_TABLE_GATE_FIXTURE_OUT', None)
                os.environ.pop('POKEZERO_TABLE_GATE_RECORDING', None)
                _make_harness(replay_enc=canonical_encoded, snap_for_recording=canonical_snap).test_stored_fixture_is_these_states()
            lines = [json.loads(line[len('TABLE_GATE '):]) for line in buf.getvalue().splitlines() if line.startswith('TABLE_GATE ')]
            fix_list = [x for x in lines if x.get('case') == 'fixture']
            self.assertTrue(fix_list, 'EQUAL branch emitted no fixture TABLE_GATE line')
            fix_line = fix_list[-1]
            self.assertEqual(fix_line['branch'], 'historical_reproduction')
            self.assertEqual(fix_line['fixture_mechanics_revision'], EXPECTED_APRIL_COMMIT)
            self.assertEqual(fix_line['engine_mechanics_revision'], EXPECTED_APRIL_COMMIT)

            with tempfile.TemporaryDirectory() as td:
                out_path = str(Path(td) / 'out.npz')
                with contextlib.redirect_stderr(io.StringIO()), mock.patch.dict(os.environ, {'POKEZERO_TABLE_GATE_FIXTURE_OUT': out_path}):
                    _make_harness(replay_enc=canonical_encoded, snap_for_recording=canonical_snap).test_stored_fixture_is_these_states()
                self.assertTrue(Path(out_path).is_file())

            with self.assertRaises(AssertionError):
                with contextlib.redirect_stderr(io.StringIO()):
                    _make_harness(replay_enc=fresh_encoded, snap_for_recording=canonical_snap).test_stored_fixture_is_these_states()

        # 2. DIFFERENT branch (real December ENGINE_MECHANICS_REVISION != April pin):
        #    (a) diverging historical trajectory PASSES via fresh head round trip & states non-applicability;
        #    (b) 1-byte mismatch in fresh round trip FAILS by AssertionError (kills silent-pass mutant);
        #    (c) 1-byte mismatch in historical fixed-input comparison FAILS by AssertionError;
        #    (d) mismatched fixture digest against FIXTURE_MECHANICS_REVISION[0] REFUSES.
        self.assertNotEqual(mechanics_pin.ENGINE_MECHANICS_REVISION, EXPECTED_APRIL_COMMIT)
        buf_diff = io.StringIO()
        with contextlib.redirect_stderr(buf_diff), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('POKEZERO_TABLE_GATE_FIXTURE_OUT', None)
            os.environ.pop('POKEZERO_TABLE_GATE_RECORDING', None)
            _make_harness(replay_enc=fresh_encoded, snap_for_recording=fresh_snap).test_stored_fixture_is_these_states()
        diff_lines = [json.loads(line[len('TABLE_GATE '):]) for line in buf_diff.getvalue().splitlines() if line.startswith('TABLE_GATE ')]
        diff_fix_list = [x for x in diff_lines if x.get('case') == 'fixture']
        self.assertTrue(diff_fix_list, 'DIFFERENT branch emitted no fixture TABLE_GATE line')
        diff_fix = diff_fix_list[-1]
        self.assertEqual(diff_fix['branch'], 'fresh_round_trip_cross_mechanics_revision')
        self.assertIn('historical trajectory reproduction does not apply across a mechanics revision', diff_fix['note'])
        self.assertEqual(diff_fix['fixture_mechanics_revision'], EXPECTED_APRIL_COMMIT)
        self.assertEqual(diff_fix['engine_mechanics_revision'], EXPECTED_DEC_COMMIT)
        self.assertEqual(diff_fix['historical_states'], CANONICAL_CORPUS['decision_states'])
        self.assertEqual(diff_fix['historical_differing_bytes'], 0)
        self.assertGreater(diff_fix['states'], 0)

        with self.assertRaises(AssertionError):
            with contextlib.redirect_stderr(io.StringIO()):
                _make_harness(replay_enc=fresh_encoded, snap_for_recording=fresh_snap,
                              tamper_fresh_replay=True).test_stored_fixture_is_these_states()

        with self.assertRaises(AssertionError):
            with contextlib.redirect_stderr(io.StringIO()):
                _make_harness(replay_enc=fresh_encoded, snap_for_recording=fresh_snap,
                              tamper_hist_b=True).test_stored_fixture_is_these_states()

        with mock.patch.object(full_mod, 'admit_canonical', lambda p: {}), \
                mock.patch.object(full_mod, 'fixture_digest', lambda p: '0' * 64):
            with self.assertRaises(F.RegressionFixtureError):
                with contextlib.redirect_stderr(io.StringIO()):
                    _make_harness(replay_enc=fresh_encoded, snap_for_recording=fresh_snap).test_stored_fixture_is_these_states()



# ------------------------------------------------------------------------------------------------ stored states across a mechanics revision

# Independently spelled out (never derived from F): the committed fixture's stored steps, the sha256 of the empty
# allow-list's canonical JSON ('[]'), and the per-field expectation of this tree's encoding of the stored states. The
# integer, boolean and categorical fields are bound BY VALUE (name, shape, dtype name, little-endian values): the same
# digests on any backend and architecture (CPU x86_64, an aarch64 GPU host); the float field by name, shape and dtype.
EXPECTED_STORED_STEPS = [0, 2, 5, 9, 14, 20, 28, 38, 50, 64, 80, 98, 118, 140, 165]
EXPECTED_ALLOW_LIST_SHA256 = '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'
EXPECTED_STORED_STATE_FIELDS = (
    ('game', 'value',
         'd2b77ecb5590a7512f4ad07f252253a108494b3e9fa198b7e22ce26f24340576'),
    ('step', 'value',
         'd7bffb8300ff43a98498c8f48e12f7413de885bc185b800ed46429bec5bea8f9'),
    ('seat', 'value',
         'b2326a6a288158345bb05268568838230c8d1707e8c4f1da1ce4f7c8123f61fb'),
    ('attention_mask', 'value',
         'dff2def2506224aa61e2896acc099fde4f7fa8f869b2a8786de884f2562abd93'),
    ('categorical_ids', 'value',
         'bb8f3c93db863c7698f1b654c2dce5004d22262a7c4adad62d6e9ab738c860d9'),
    ('error', 'value',
         '91d14e46bfb21049fce463999355e0765752d63d3f99323185703d883b749315'),
    ('legal_action_mask', 'value',
         'fe099dc3d41eb27d78fada88ff1e15e1512629c644ecf5d43969c2e4e3158dae'),
    ('move_targets', 'value',
         'fcf034174b832c01314bc1c8d8c27f336987efda9106b9c7b6d97d404d71e7d8'),
    ('numeric_features', 'layout',
         'f3f1eb978f82f56edfb4262c9c636833b9a214e28625aa54d2502fc994ce6b94'),
    ('switch_targets', 'value',
         'f9bca1b65eda3036460c0cf8857cf71762a02f8e86fe013078dcd157f8bf9131'),
    ('token_type_ids', 'value',
         'a609dc2b4471c82d29a777e3bde2176bc40efc7762cfc1e7800bbd06b97bdea2'),
)
# The December recording of the corpus games ends after 158 steps: it does not reach stored step 165.
DECEMBER_RECORDED_STEPS = 158


class _FreshReadRefused(AssertionError):
    pass


def _stored_fixture_harness(world, prepared, *, recording_steps, replay_enc=None, snap_for_recording=None,
                            poison_fresh=False):
    """A TableGateFullTests instance on the real corpus tables whose fresh recording has ``recording_steps`` steps.
    With ``poison_fresh`` every read of the fresh recording, its replay rows, or a fresh record/encode/snapshot fails."""
    from types import SimpleNamespace
    import jax
    import numpy as np
    import test_table_gate_full as full_mod
    from gpu_engine import transition
    from gpu_engine.table_gate_world import FIXTURE

    parts = F.regression_world_parts(world)
    engine_tables, obs_tables = F.unwrap_regression_tables(prepared)
    bundle_b = F.compile_independent_regression_bundle(world, prepared_a=prepared)
    out_shape = jax.eval_shape(
        lambda s: transition.initialize_with_public(s, engine_tables, belief_tables=obs_tables.belief), parts['initial'])
    templates = (out_shape.state, out_shape.trackers)
    _, canonical_id = G.load_snapshot(FIXTURE, *templates)

    def refused(what):
        def fail(*args, **kwargs):
            raise _FreshReadRefused(f'the stored-state comparison read the fresh {what}')
        return fail

    class _Harness(full_mod.TableGateFullTests):
        _cache = {}

        def __getattribute__(self, name):
            if poison_fresh and name == 'recording':
                refused('recording')()
            return super().__getattribute__(name)

    h = _Harness('test_stored_fixture_is_these_states')
    h.engine_tables = engine_tables
    h.bundle_a = G.Bundle(obs_tables)
    h.initial = parts['initial']
    h.recording = SimpleNamespace(actions=np.zeros((recording_steps, 32, 2), np.int32))
    h.templates = lambda: templates
    h.identity = lambda: {k: v for k, v in canonical_id.items() if k not in ('provenance', 'snapshot_schema')}
    h.mismatches = lambda hdr: sorted(
        k for k in set(h.identity()) | set(k2 for k2 in hdr if k2 not in ('provenance', 'snapshot_schema'))
        if k != 'metadata_sha256' and h.identity().get(k) != hdr.get(k))
    h.provenance = lambda: dict(canonical_id.get('provenance', {}))
    h.bundle_b = lambda: bundle_b
    h.encoded = refused('replay rows') if poison_fresh else (lambda name, bundle, *, full=False: replay_enc)

    class _GateProxy:
        Refused = G.Refused
        save_snapshot = staticmethod(G.save_snapshot)
        load_snapshot = staticmethod(G.load_snapshot)
        snapshot_digest = staticmethod(G.snapshot_digest)
        discrete_digest = staticmethod(G.discrete_digest)
        encode_snapshot = staticmethod(G.encode_snapshot)
        _byte_diff = staticmethod(_BYTE_DIFF)
        snapshot = staticmethod(refused('snapshot') if poison_fresh else (lambda recording, bundle, steps: snap_for_recording))
        record = staticmethod(refused('record') if poison_fresh else (lambda *a, **k: h.recording))
        encode = staticmethod(refused('replay') if poison_fresh else (lambda recording, bundle, **k: replay_enc))

    h.gate = _GateProxy
    return h


@requires_showdown('requires the clean registered April Showdown checkout')
class StoredStatesAcrossMechanicsTests(unittest.TestCase):
    """Across a mechanics revision the stored-fixture comparison is trajectory-free: the stored states, encoded with this
    tree's tables, against the registered per-field expectation and its hashed allow-list. It reads no fresh recording,
    length, steps or replay rows; the fresh round trip is a separate check."""

    @classmethod
    def setUpClass(cls):
        from pokezero.local_showdown import default_showdown_root
        import jax
        from gpu_engine import transition
        from gpu_engine.table_gate_world import FIXTURE
        cls.world = F.build_regression_fixture_world(F.PROFILE_CORPUS, simulator_root=str(default_showdown_root()))
        cls.prepared = F.prepare_regression_fixture(cls.world)
        parts = F.regression_world_parts(cls.world)
        engine_tables, obs_tables = F.unwrap_regression_tables(cls.prepared)
        out_shape = jax.eval_shape(
            lambda s: transition.initialize_with_public(s, engine_tables, belief_tables=obs_tables.belief),
            parts['initial'])
        cls.snap, _ = G.load_snapshot(FIXTURE, out_shape.state, out_shape.trackers)
        cls.stored = G.encode_snapshot(cls.snap, engine_tables, G.Bundle(obs_tables))

    @classmethod
    def tearDownClass(cls):
        cls.world.close()

    def test_the_stored_state_comparison_reads_no_fresh_recording(self):
        """The DIFFERENT branch's stored comparison, called with every fresh read refused, covers all 657 stored states
        and all 15 stored steps (165 included); and the whole DIFFERENT branch passes with a fresh recording of 158 steps,
        whose round trip stops at 140 while the stored comparison still covers 165."""
        import contextlib
        import io
        import numpy as np
        from gpu_engine import mechanics_pin
        self.assertNotEqual(mechanics_pin.ENGINE_MECHANICS_REVISION, EXPECTED_APRIL_COMMIT)
        h = _stored_fixture_harness(self.world, self.prepared, recording_steps=DECEMBER_RECORDED_STEPS, poison_fresh=True)
        with contextlib.redirect_stderr(io.StringIO()):
            report, control = h.stored_states_across_mechanics()
        self.assertEqual(report['states'], 657)
        self.assertEqual(report['steps'], EXPECTED_STORED_STEPS)
        self.assertEqual(report['differing'], [])
        self.assertEqual(report['allow_list_sha256'], EXPECTED_ALLOW_LIST_SHA256)
        self.assertEqual(control.states, 657)
        self.assertEqual(control.differing_bytes, 0)

        # The whole DIFFERENT branch on a December-length recording: the fresh round trip reaches steps below 158 only.
        fresh_steps = [t for t in EXPECTED_STORED_STEPS if t < DECEMBER_RECORDED_STEPS]
        keep = [k for k, t in enumerate(self.snap.steps.tolist()) if t in fresh_steps]
        fresh_snap = G.Snapshot(self.snap.steps[keep].copy(), self.snap.requested[keep].copy(),
                                [self.snap.states[k] for k in keep], [self.snap.publics[k] for k in keep])
        fresh_snap.states[0] = fresh_snap.states[0]._replace(
            hp=np.where(fresh_snap.states[0].hp > 1, fresh_snap.states[0].hp - 1, fresh_snap.states[0].hp))
        engine_tables, obs_tables = F.unwrap_regression_tables(self.prepared)
        fresh_enc = G.encode_snapshot(fresh_snap, engine_tables, G.Bundle(obs_tables))
        h = _stored_fixture_harness(self.world, self.prepared, recording_steps=DECEMBER_RECORDED_STEPS,
                                    replay_enc=fresh_enc, snap_for_recording=fresh_snap)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('POKEZERO_TABLE_GATE_FIXTURE_OUT', None)
            os.environ.pop('POKEZERO_TABLE_GATE_RECORDING', None)
            h.test_stored_fixture_is_these_states()
        lines = [json.loads(line[len('TABLE_GATE '):]) for line in buf.getvalue().splitlines()
                 if line.startswith('TABLE_GATE ')]
        fixture = [x for x in lines if x.get('case') == 'fixture'][-1]
        self.assertEqual(fixture['branch'], 'fresh_round_trip_cross_mechanics_revision')
        self.assertEqual(fixture['stored_comparison'], 'trajectory_free')
        self.assertEqual(fixture['stored_states'], 657)
        self.assertEqual(fixture['stored_steps'], EXPECTED_STORED_STEPS)
        self.assertEqual(fixture['stored_fields_differing'], [])
        self.assertEqual(fixture['stored_allow_list_sha256'], EXPECTED_ALLOW_LIST_SHA256)
        self.assertEqual(fixture['steps'], fresh_steps)
        self.assertNotIn(165, fixture['steps'])

    def test_the_different_branch_source_reads_no_fresh_steps_before_the_round_trip(self):
        """Source check of tests/test_table_gate_full.py: the stored comparison (stored_states_across_mechanics), the
        statements before the EQUAL/DIFFERENT split, and the DIFFERENT branch up to its round trip name no fresh
        recording, recording length, fixture-step filter, fresh replay rows, or fresh record/encode/snapshot."""
        import ast
        tree = ast.parse((Path(__file__).resolve().with_name('test_table_gate_full.py')).read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TableGateFullTests')
        methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
        forbidden_attributes = {'recording', 'encoded', 'FIXTURE_STEPS', 'actions', 'record', 'encode', 'snapshot'}
        forbidden_names = {'steps', 'fresh_steps', 'replay', 'head_recording'}

        def reads(nodes):
            found = set()
            for node in nodes:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in forbidden_attributes:
                        found.add('.' + sub.attr)
                    elif isinstance(sub, ast.Name) and sub.id in forbidden_names:
                        found.add(sub.id)
            return sorted(found)
        self.assertEqual(reads(methods['stored_states_across_mechanics'].body), [], 'stored_states_across_mechanics')
        body = methods['test_stored_fixture_is_these_states'].body
        split = next(k for k, n in enumerate(body) if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                     and ast.unparse(n.test) == 'running_rev == fixture_rev')
        self.assertEqual(reads(body[:split]), [], 'before the EQUAL/DIFFERENT split')
        different = body[split + 1:]
        round_trip = next(k for k, n in enumerate(different) if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'head_recording' for t in n.targets))
        stored = different[:round_trip]
        self.assertIn('stored_states_across_mechanics', ast.unparse(ast.Module(body=stored, type_ignores=[])))
        self.assertEqual(reads(stored), [], 'the DIFFERENT branch before its round trip')

    def test_the_registered_expectation_and_the_allow_list_hash(self):
        """The expectation is the registered one, field by field; every byte field and the float field's layout is
        compared; the allow-list's hash is checked, stale entries refuse, and an encoding that is not of the stored
        states (a fresh replay, a perturbed snapshot, a subset of the stored steps) refuses."""
        import numpy as np
        self.assertEqual(F.STORED_STATE_FIELDS, EXPECTED_STORED_STATE_FIELDS)
        self.assertEqual(F.STORED_STATE_ALLOWED_DIFFERENCES, ())
        self.assertEqual(F.STORED_STATE_ALLOWED_DIFFERENCES_SHA256, EXPECTED_ALLOW_LIST_SHA256)
        self.assertEqual(hashlib.sha256(b'[]').hexdigest(), EXPECTED_ALLOW_LIST_SHA256)
        self.assertEqual(list(F.STORED_STATE_STEPS), EXPECTED_STORED_STEPS)
        report = F.compare_stored_state_encoding(self.stored)
        self.assertEqual(report['differing'], [])
        self.assertEqual(report['states'], 657)
        self.assertEqual({k: v['found'] for k, v in report['fields'].items()},
                         {name: sha for name, _, sha in EXPECTED_STORED_STATE_FIELDS})

        def changed(name, change):
            obs = {k: np.array(v, copy=True) for k, v in self.stored.observation.items()}
            coords = {k: np.array(getattr(self.stored, k), copy=True) for k in ('game', 'step', 'seat')}
            target = coords if name in coords else obs
            target[name] = change(target[name])
            return replace(self.stored, observation=obs, **coords)

        def flipped(a):
            a = np.ascontiguousarray(a).copy()
            a.view(np.uint8).reshape(-1)[a.nbytes // 2] ^= 1
            return a
        for name, kind, _ in EXPECTED_STORED_STATE_FIELDS:
            with self.assertRaises(F.RegressionFixtureError, msg=f'one changed {name} was not refused'):
                F.compare_stored_state_encoding(changed(name, flipped if kind == 'value'
                                                        else (lambda a: a.astype(np.float64))))
        # One differing field: refused unless allow-listed under a matching hash; then reported.
        cats = changed('categorical_ids', flipped)
        with mock.patch.object(F, 'STORED_STATE_ALLOWED_DIFFERENCES', ('categorical_ids',)):
            with self.assertRaises(F.RegressionFixtureError, msg='an allow-list whose hash does not match'):
                F.compare_stored_state_encoding(cats)
            with mock.patch.object(F, 'STORED_STATE_ALLOWED_DIFFERENCES_SHA256',
                                   hashlib.sha256(b'["categorical_ids"]').hexdigest()):
                self.assertEqual(F.compare_stored_state_encoding(cats)['differing'], ['categorical_ids'])
                with self.assertRaises(F.RegressionFixtureError, msg='a stale allow-list entry'):
                    F.compare_stored_state_encoding(self.stored)
        for bad in (('numeric_features', 'categorical_ids'), ('no_such_field',), ['categorical_ids']):
            with mock.patch.object(F, 'STORED_STATE_ALLOWED_DIFFERENCES', bad), \
                    mock.patch.object(F, 'STORED_STATE_ALLOWED_DIFFERENCES_SHA256',
                                      hashlib.sha256(json.dumps(list(bad), separators=(',', ':')).encode()).hexdigest()):
                with self.assertRaises(F.RegressionFixtureError, msg=f'allow-list {bad!r}'):
                    F.compare_stored_state_encoding(self.stored)
        # Not an encoding of the stored states.
        perturbed = G.Snapshot(self.snap.steps, self.snap.requested, list(self.snap.states), self.snap.publics)
        perturbed.states[0] = perturbed.states[0]._replace(hp=np.where(perturbed.states[0].hp > 1,
                                                                       perturbed.states[0].hp - 1, perturbed.states[0].hp))
        engine_tables, obs_tables = F.unwrap_regression_tables(self.prepared)
        at = np.asarray(self.stored.step) < DECEMBER_RECORDED_STEPS
        for label, encoding in (
                ('fresh replay header', replace(self.stored, header=dict(self.stored.header, kind='replay'))),
                ('other states_from', replace(self.stored, header=dict(self.stored.header, states_from='0' * 64))),
                ('perturbed snapshot', G.encode_snapshot(perturbed, engine_tables, G.Bundle(obs_tables))),
                ('steps a 158-step recording reaches', replace(
                    self.stored, game=self.stored.game[at], step=self.stored.step[at], seat=self.stored.seat[at],
                    observation={k: v[at] for k, v in self.stored.observation.items()}))):
            with self.assertRaises(F.RegressionFixtureError, msg=f'{label}: not refused'):
                F.compare_stored_state_encoding(encoding)


    def test_the_check_is_by_value_on_any_architecture_and_backend(self):
        """The integer, boolean and categorical fields are compared by value and the float field by layout, on any
        backend and architecture: an architecture or backend label (the machine, the default backend, labels in the
        encoding's header) never changes the check, never refuses and never skips; the same values in the other byte
        order give the same digests; a float moved by one ulp leaves them unchanged; and the comparison's source reads no
        architecture, backend or byte-order label."""
        import ast
        import inspect
        import platform
        import jax
        import numpy as np

        def checked(encoding, label):
            try:
                return F.compare_stored_state_encoding(encoding)
            except F.RegressionFixtureError as refusal:
                self.fail(f'{label}: refused ({refusal})')
        reference = checked(self.stored, 'reference')
        for machine in ('x86_64', 'aarch64', 'arm64', 'AMD64'):
            for backend in ('cpu', 'gpu', 'cuda', 'tpu'):
                with mock.patch.object(platform, 'machine', return_value=machine), \
                        mock.patch.object(jax, 'default_backend', return_value=backend):
                    self.assertEqual(checked(self.stored, f'{machine}/{backend}'), reference, f'{machine}/{backend}')
        labelled = replace(self.stored, header=dict(self.stored.header, machine='aarch64', backend='gpu',
                                                    discrete_digest_architecture='aarch64'))
        self.assertEqual(checked(labelled, 'header labels'), reference)
        swapped = replace(
            self.stored, observation={k: np.asarray(v).astype(np.asarray(v).dtype.newbyteorder('>'))
                                      for k, v in self.stored.observation.items()},
            **{k: np.asarray(getattr(self.stored, k)).astype(np.asarray(getattr(self.stored, k)).dtype.newbyteorder('>'))
               for k in ('game', 'step', 'seat')})
        self.assertEqual(F.stored_state_field_digests(swapped), F.stored_state_field_digests(self.stored),
                         'the same values in the other byte order')
        numeric = np.array(self.stored.observation['numeric_features'], copy=True)
        numeric.reshape(-1)[numeric.size // 2] = np.nextafter(numeric.reshape(-1)[numeric.size // 2], np.float32(np.inf))
        moved = replace(self.stored, observation=dict(self.stored.observation, numeric_features=numeric))
        self.assertEqual(checked(moved, 'one float ulp'), reference)
        forbidden = {'platform', 'machine', 'processor', 'default_backend', 'devices', 'backend', 'byteorder',
                     'skipTest', 'SkipTest', 'uname'}
        for fn in (F.compare_stored_state_encoding, F.stored_state_field_digests, F._stored_state_field_digest,
                   F._validate_stored_state_allow_list):
            tree = ast.parse(inspect.getsource(fn))
            found = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in forbidden}
                           | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in forbidden})
            self.assertEqual(found, [], fn.__name__)


    def test_the_stored_state_proof_tool_exits_by_where_rows_changed(self):
        """gpu_engine.table_gate_stored_proof.prove_rows, whose code is the tool's exit status: no change exits 0 with
        zero counts and the registered digests; a planted change on a seat the request law marks waiting (or suspended)
        exits 0 and is counted; the same change on an unmarked seat exits 1 and is listed; a BEFORE that is not the
        registered encoding, rows of other decision coordinates, or a changed row the law does not cover exit 2."""
        from types import SimpleNamespace
        import numpy as np
        from gpu_engine import table_gate_stored_proof as P
        before = P.rows_of(self.stored)
        keys = [(int(t), int(g), int(s)) for t, g, s in zip(before['step'], before['game'], before['seat'])]
        unmarked = {k: (False, False) for k in keys}

        def copied():
            return {name: np.array(value, copy=True) for name, value in before.items()}
        code, report, text = P.prove_rows(before, copied(), unmarked, F)
        self.assertEqual(code, P.PROVEN)
        self.assertEqual((report['changed_state_seat_pairs'], report['changed_elsewhere']), (0, 0))
        self.assertEqual(report['fields_changed'], [])
        self.assertEqual(report['new_digests'], {name: sha for name, _, sha in EXPECTED_STORED_STATE_FIELDS})
        self.assertEqual(json.loads(text)['fields'], [list(field) for field in EXPECTED_STORED_STATE_FIELDS])
        row = 5
        planted = copied()
        planted['categorical_ids'][row].reshape(-1)[0] += 1
        for mark in ((True, False), (False, True)):
            code, report, _ = P.prove_rows(before, planted, {**unmarked, keys[row]: mark}, F)
            self.assertEqual(code, P.PROVEN, mark)
            self.assertEqual(report['changed_on_waiting_or_suspended_pairs'], [keys[row]])
            self.assertEqual(report['fields_changed'], ['categorical_ids'])
        code, report, _ = P.prove_rows(before, planted, unmarked, F)
        self.assertEqual(code, P.CHANGED_ELSEWHERE)
        self.assertEqual(report['changed_elsewhere_pairs'], [keys[row]])
        not_registered = copied()
        not_registered['legal_action_mask'][row] = ~not_registered['legal_action_mask'][row]
        self.assertEqual(P.prove_rows(not_registered, copied(), unmarked, F)[0], P.REFUSED)
        other_rows = copied()
        other_rows['step'] = other_rows['step'] + 1
        self.assertEqual(P.prove_rows(before, other_rows, unmarked, F)[0], P.REFUSED)
        self.assertEqual(P.prove_rows(before, planted, {}, F)[0], P.REFUSED)
        # The marks come from the request law the running tree supplies, seat by seat, for every stored state.
        def law(state, *, hp, done, xp):
            waiting = xp.zeros(np.asarray(state.done).shape + (2,), bool)
            waiting[:, 1] = True
            return SimpleNamespace(waiting=waiting, suspended=None)
        marks = P.seat_law_marks(self.snap, law)
        self.assertEqual(len(marks), len(self.snap.steps) * np.asarray(self.snap.states[0].done).shape[0] * 2)
        self.assertTrue(all(marks[k] == ((k[2] == 1), False) for k in marks))


    # ---- the fixture's two revisions: April inputs, the engine's replayed battle

    def _replay_registry(self):
        import importlib
        import importlib.util
        if importlib.util.find_spec('pokezero.replay_rules') is None:
            return None
        return importlib.import_module('pokezero.replay_rules')

    def test_the_world_states_its_input_and_replay_revisions(self):
        """The world states each part's revision: its inputs (set source, dex, vocabulary, teams, contract) and stored
        states are April's; the battle its tables replay is the current engine's (on a tree without the replay-rule
        registry, the April world's, since catalogs there carry no simulator revision)."""
        registry = self._replay_registry()
        parts = F.regression_world_parts(self.world)
        self.assertEqual(parts['input_revision'], EXPECTED_APRIL_COMMIT)
        self.assertEqual(parts['contract'].showdown_revision, EXPECTED_APRIL_COMMIT)
        if registry is None:
            self.assertIsNone(F.ENGINE_REPLAY_REVISION)
            self.assertEqual(parts['replay_revision'], EXPECTED_APRIL_COMMIT)
        else:
            self.assertEqual(F.ENGINE_REPLAY_REVISION, registry.engine_rules().revision)
            self.assertEqual(parts['replay_revision'], registry.engine_rules().revision)
            self.assertEqual(parts['catalog'].moves.device.rules.revision, registry.engine_rules().revision)
            self.assertEqual(F.compile_regression_catalog(self.world).moves.device.rules.revision,
                             registry.engine_rules().revision)
        # Encoding the stored states reads no replay rule: the registered stored-state digests do not move.
        self.assertEqual(F.stored_state_field_digests(self.stored), {name: sha for name, _, sha in EXPECTED_STORED_STATE_FIELDS})

    def test_a_production_mixed_path_refuses_by_name(self):
        """Production's device belief tables (engine_device_belief.compile_tables, unchanged) refuse a catalog bound to
        the April simulator revision by name: April inputs with an April ledger cannot drive the engine's battle."""
        import inspect
        from gpu_engine import public_belief, v4_encoder
        registry = self._replay_registry()
        parts = F.regression_world_parts(self.world)
        if registry is None:
            # No revision binding exists on this tree: the encoder takes no simulator revision, so there is no mix.
            self.assertNotIn('simulator_revision', inspect.signature(v4_encoder.compile_encoder).parameters)
            return
        from gpu_engine import engine_device_belief, public_moves
        contract = parts['contract']
        april = v4_encoder.compile_encoder(public_belief.compile_source(parts['source']), parts['dex'], parts['vocabulary'],
            simulator_revision=parts['input_revision'], checkpoint_sha256=contract.checkpoint_sha256,
            feature_masks=contract.encoder_masks())
        with self.assertRaises(public_moves.SimulatorRevisionMismatch) as caught:
            engine_device_belief.compile_tables(parts['metadata'], april)
        self.assertIn(EXPECTED_APRIL_COMMIT, str(caught.exception))
        # The catalog binding excludes the replay rules: the April-bound and the engine-bound catalogs bind alike.
        self.assertEqual(F.catalog_binding_sha256(april), F.catalog_binding_sha256(parts['catalog']))

    def test_a_catalog_built_outside_the_fixture_cannot_reach_the_gates_tables(self):
        """The gate's tables come only from a registered world (prepare_regression_fixture compiles its own catalog): a
        catalog built outside it from the same inputs is refused by every fixture entry and by production's admitted
        builder (the April belief source cannot run on the engine)."""
        import inspect
        from gpu_engine import mechanics_guard, public_belief, v4_encoder
        parts = F.regression_world_parts(self.world)
        contract = parts['contract']
        options = dict(checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())
        if 'simulator_revision' in inspect.signature(v4_encoder.compile_encoder).parameters:
            options['simulator_revision'] = parts['replay_revision']
        outside = v4_encoder.compile_encoder(public_belief.compile_source(parts['source']), parts['dex'],
                                             parts['vocabulary'], **options)
        for entry in (F.prepare_regression_fixture, F.unwrap_regression_tables, F.compile_regression_catalog,
                      F.regression_world_parts, F.validate_regression_prepared):
            with self.assertRaises(F.RegressionFixtureError, msg=entry.__name__):
                entry(outside)
        with self.assertRaises(mechanics_guard.EngineMechanicsMismatch):
            mechanics_guard.compile_admitted_tables(parts['metadata'], outside, context='outside catalog')


# ------------------------------------------------------------------------------------------------ mutation rows

# Each row breaks one property of the trajectory-free comparison in a fresh copy of the source tree (its own
# PYTHONPYCACHEPREFIX, TMPDIR and HOME) and runs the named tests there; ``expect`` must fail by assertion and the rest
# pass. ``python tests/test_table_gate_fixture.py --mutations [--out REPORT.json] [--jobs N] [IDS...]``.
_S = 'test_table_gate_fixture.StoredStatesAcrossMechanicsTests.'
_R = 'test_table_gate_fixture.RealAprilFixtureAndNegativeEvidenceTests.'
S_FRESH, S_SOURCE, S_EXPECT, S_ARCH = (_S + t for t in (
    'test_the_stored_state_comparison_reads_no_fresh_recording',
    'test_the_different_branch_source_reads_no_fresh_steps_before_the_round_trip',
    'test_the_registered_expectation_and_the_allow_list_hash',
    'test_the_check_is_by_value_on_any_architecture_and_backend'))
R_BRANCHES = _R + 'test_stored_fixture_equal_and_different_branches_on_real_corpus'
_FULL, _FIX = 'tests/test_table_gate_full.py', 'gpu_engine/table_gate_fixture.py'
_ROW_TESTS = (S_FRESH, S_SOURCE, S_EXPECT, S_ARCH, R_BRANCHES)
STORED_FIXTURE_MUTATIONS = (
    dict(id='sf0-control', change='no mutation', tests=_ROW_TESTS, expect=()),
    dict(id='sf1-stored-steps-from-fresh-length', change='the stored comparison keeps only the stored steps the fresh '
         'recording reaches (t < len(recording.actions))', file=_FULL,
         old='        stored = self.gate.encode_snapshot(canonical, self.engine_tables, self.bundle_a)\n        try:',
         new='        keep = [k for k, t in enumerate(canonical.steps.tolist()) if t < len(self.recording.actions)]\n'
             '        canonical = type(canonical)(canonical.steps[keep], canonical.requested[keep],\n'
             '                                    [canonical.states[k] for k in keep], [canonical.publics[k] for k in keep])\n'
             '        stored = self.gate.encode_snapshot(canonical, self.engine_tables, self.bundle_a)\n        try:',
         tests=_ROW_TESTS, expect=(S_FRESH, S_SOURCE)),
    dict(id='sf2-stored-against-fresh-replay-rows', change='the stored encoding compared with the fresh replay\'s rows '
         'at the stored steps', file=_FULL,
         old='            report = F.compare_stored_state_encoding(stored)\n',
         new='            replay = self.encoded(\'a\', self.bundle_a, full=False)\n'
             '            at = np.isin(replay.step, canonical.steps)\n'
             '            for name, value in stored.observation.items():\n'
             '                self.assertEqual(np.ascontiguousarray(value).tobytes(),\n'
             '                                 np.ascontiguousarray(replay.observation[name][at]).tobytes(), name)\n'
             '            report = F.compare_stored_state_encoding(stored)\n',
         tests=_ROW_TESTS, expect=(S_FRESH, S_SOURCE, R_BRANCHES)),
    dict(id='sf3-fresh-steps-before-the-split', change='the fixture-step filter on the fresh recording\'s length moved '
         'back before the EQUAL/DIFFERENT split', edits=(
             (_FULL, '        is_corpus = issubclass(type(self), CorpusWorld)\n        if is_corpus:\n            admit_canonical',
              '        steps = [t for t in self.FIXTURE_STEPS if t < len(self.recording.actions)]\n'
              '        is_corpus = issubclass(type(self), CorpusWorld)\n        if is_corpus:\n            admit_canonical'),
             (_FULL, '        if running_rev == fixture_rev:\n'
                     '            steps = [t for t in self.FIXTURE_STEPS if t < len(self.recording.actions)]\n',
              '        if running_rev == fixture_rev:\n')),
         tests=_ROW_TESTS, expect=(S_SOURCE,)),
    dict(id='sf4-allow-list-hash-unchecked', change='the allow-list\'s hash is not checked', file=_FIX,
         old='    if measured != STORED_STATE_ALLOWED_DIFFERENCES_SHA256:',
         new='    if False:',
         tests=_ROW_TESTS, expect=(S_EXPECT,)),
    dict(id='sf5-allow-list-widened', change='numeric_features added to the allow-list without its hash', file=_FIX,
         old="STORED_STATE_ALLOWED_DIFFERENCES: tuple[str, ...] = ()",
         new="STORED_STATE_ALLOWED_DIFFERENCES: tuple[str, ...] = ('numeric_features',)",
         tests=_ROW_TESTS, expect=(S_FRESH, S_EXPECT, S_ARCH, R_BRANCHES)),
    dict(id='sf6-field-comparison-dropped', change='every field reported equal to the expectation', file=_FIX,
         old='        equal = found[name] == expected\n',
         new='        equal = True\n',
         tests=_ROW_TESTS, expect=(S_EXPECT,)),
    dict(id='sf7-stored-origin-unchecked', change='the check that the encoding is of the committed fixture\'s stored '
         'states (states_from) dropped', file=_FIX,
         old="    if header.get('states_from') != STORED_STATE_SNAPSHOT_SHA256:",
         new="    if False:",
         tests=_ROW_TESTS, expect=(S_EXPECT,)),
    dict(id='sf8-stale-entries-accepted', change='allow-list entries whose field is equal are accepted', file=_FIX,
         old='    if stale:\n        raise',
         new='    if False:\n        raise',
         tests=_ROW_TESTS, expect=(S_EXPECT,)),
    dict(id='sf9-refused-off-x86-64', change='the comparison refuses on any machine but x86_64', file=_FIX,
         old="    allowed = _validate_stored_state_allow_list()\n    header = getattr(encoded, 'header', None)",
         new="    import platform\n    if platform.machine() != 'x86_64':\n"
             "        raise _refuse('compare_stored_state_encoding: reference architecture only')\n"
             "    allowed = _validate_stored_state_allow_list()\n    header = getattr(encoded, 'header', None)",
         tests=_ROW_TESTS, expect=(S_ARCH,)),
    dict(id='sf10-native-byte-order', change='value fields hashed in their native byte order, not by value', file=_FIX,
         old="        h.update(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<')).tobytes())",
         new="        h.update(np.ascontiguousarray(a).tobytes())",
         tests=_ROW_TESTS, expect=(S_ARCH,)),
)


def _mutation_edits(m):
    if m.get('edits'):
        return tuple(m['edits'])
    if m.get('file'):
        return ((m['file'], m['old'], m['new']),)
    return ()


def run_stored_fixture_mutation(m, *, root, timeout):
    """One row: a fresh copy of ``root`` (src, gpu_engine, schemas, tests), the edits applied (each site unique), its own
    PYTHONPYCACHEPREFIX, TMPDIR and HOME, and the named tests run and classified in one subprocess; a timeout is a row
    (verdict 'timeout'), not an exception."""
    import subprocess
    import sys
    import time
    from gpu_engine import table_gate_mutations as mutations
    with tempfile.TemporaryDirectory(prefix=f'{m["id"]}-') as folder:
        work = Path(folder) / 'source'
        for part in ('src', 'gpu_engine', 'schemas', 'tests'):
            if (Path(root) / part).is_dir():
                shutil.copytree(Path(root) / part, work / part, ignore=shutil.ignore_patterns('__pycache__'))
        sites = []
        for path, old, new in _mutation_edits(m):
            text = (work / path).read_text()
            if text.count(old) != 1:
                return dict(id=m['id'], change=m['change'], verdict='broken', sites=sites,
                            error=f'{path}: the site occurs {text.count(old)} times')
            sites.append(f'{path}:{text[:text.index(old)].count(chr(10)) + 1}')
            (work / path).write_text(text.replace(old, new))
        for scratch in ('pycache', 'tmp', 'home'):
            (Path(folder) / scratch).mkdir()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(work / p) for p in ('src', '.', 'tests')),
                   PYTHONPYCACHEPREFIX=str(Path(folder) / 'pycache'), PYTHONDONTWRITEBYTECODE='1',
                   TMPDIR=str(Path(folder) / 'tmp'), HOME=str(Path(folder) / 'home'))
        started = time.monotonic()
        try:
            p = subprocess.run([sys.executable, '-m', 'gpu_engine.table_gate_mutations', '--driver', *m['tests']],
                               cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return dict(id=m['id'], change=m['change'], sites=sites, verdict='timeout',
                        seconds=round(time.monotonic() - started, 1), outcome={}, expect=list(m['expect']))
    try:
        driven = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        driven = dict(outcome={t: 'not_run' for t in m['tests']}, collection={'driver': (p.stdout + p.stderr)[-1500:]},
                      details=[])
    return dict(id=m['id'], change=m['change'], sites=sites, expect=list(m['expect']), outcome=driven['outcome'],
                verdict=mutations.verdict(m, driven['outcome']), seconds=round(time.monotonic() - started, 1),
                collection=driven['collection'], details=driven['details'])


def run_stored_fixture_mutations(argv):
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    parser = argparse.ArgumentParser()
    parser.add_argument('ids', nargs='*')
    parser.add_argument('--out')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=1200)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    rows = [m for m in STORED_FIXTURE_MUTATIONS if not args.ids or m['id'] in args.ids]
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda m: run_stored_fixture_mutation(m, root=root, timeout=args.timeout), rows))
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != 'details'}, sort_keys=True), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1, sort_keys=True) + '\n')
    return 0 if all(r['verdict'] in ('detected', 'clean') for r in results) else 1


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['--mutations']:
        sys.exit(run_stored_fixture_mutations(sys.argv[2:]))
    unittest.main()
