"""Registered April regression fixture for the table byte-identity gate.

This module is strictly gate-only and carries NO operational authority:

- Purpose: implementation regression comparison of compiled tables, stored-state encoding,
  and deterministic replay across engine builds on fixed, independently prescribed April
  Showdown inputs.
- Explicitly NO simulator-fidelity, model-play, collection, training, or deployment
  qualification.
- Kept strictly separate from ``gpu_engine.table_gate.TRUSTED_HISTORICAL_FIXTURES``:
  that registry establishes only that stored snapshot bytes match a historical snapshot
  layout; this module establishes only which fixed April inputs may be prepared for the
  table gate's own implementation-comparison programs.

Isolation design (host admission boundary):

- ``RegressionFixtureWorld`` and ``RegressionPrepared`` are opaque handles (not tuples,
  not subclasses of ``v5_device_backend.Prepared`` or ``ActorContract``, no instance
  dict, no serialization/copy/restoration paths) backed by module-private, write-once,
  identity-keyed weakref stores.
- ``prepare_regression_fixture(world)`` compiles engine and observation tables directly
  for the gate's own local comparison programs and NEVER calls
  ``v5_device_backend.prepare`` or ``mechanics_guard.compile_admitted_tables``. It issues
  no production source binding, declaration, actor-bank admission, or resumable
  certificate.
- Supported API isolation prevents operational entry points from admitting
  ``RegressionFixtureWorld``, ``RegressionPrepared``, or extracted/rewrapped regression
  tables (which fail positive ordinary admission in ``gpu_engine.mechanics_guard``). It
  does not attempt to prevent arbitrary Python code from extracting raw arrays and
  calling low-level numerical kernels directly.
- Every reader re-validates exact types, lengths, primitives, prescribed literals, and
  re-measures mutable numerical contents at the admission boundary.

Dependency-free at import time (stdlib only): JAX, NumPy, and PyTorch are never imported
at module level.
"""
from __future__ import annotations

import ast
from collections import namedtuple
from dataclasses import fields as _dataclass_fields, is_dataclass as _is_dataclass, replace as _replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from types import MappingProxyType
from typing import Any
import weakref


# ------------------------------------------------------------------------------------------------ constants

FIXTURE_NAME: str = 'april-canonical-regression-v1'
APRIL_SHOWDOWN_COMMIT: str = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
# Independently prescribed binding of the committed canonical fixture's stored-bytes digest
# (CANONICAL_CORPUS['fixture_sha256']) to the engine mechanics revision under which those states
# were recorded (never read from the stored file, and never modifying states.npz).
_PRESCRIBED_FIXTURE_MECHANICS_REVISION: tuple[str, str] = (
    'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9',
    APRIL_SHOWDOWN_COMMIT,
)
FIXTURE_MECHANICS_REVISION: tuple[str, str] = (
    'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9',
    'f76228a1354b5d0f307ca2d16101294ad3a2308b',
)
PROFILE_TABLES: str = 'tables-24'
PROFILE_CORPUS: str = 'corpus-600'
PROFILE_NAMES: tuple[str, ...] = (PROFILE_TABLES, PROFILE_CORPUS)

ENVELOPE_SCHEMA: str = 'pokezero.table_gate.regression_envelope.v1'
REGRESSION_PURPOSE: str = 'implementation regression comparison'
REGRESSION_QUALIFICATION: str = (
    'no simulator-fidelity, model-play, collection, training or deployment qualification'
)

MEASUREMENT_SCOPES: MappingProxyType[str, str] = MappingProxyType({
    'tables': (
        'compares compiled tables only; does not execute engine transitions or qualify '
        'simulator fidelity'
    ),
    'stored-state': (
        'compares encoding on original recorded states; a static stored fixture is not '
        'evidence that the current engine step produced those historical states'
    ),
    'fresh-replay': (
        'exercises the current engine transition on a fresh replay of the registered '
        'April regression inputs'
    ),
})

PAYLOAD_SCHEMAS: tuple[str, ...] = (
    'pokezero.table-gate.report',
    'pokezero.table_gate.v1',
    'pokezero.table_gate.receipt.v1',
)

ENVELOPE_KEYS: frozenset[str] = frozenset((
    'schema',
    'fixture',
    'profile',
    'measurement',
    'measurement_scope',
    'input_revision',
    'engine_mechanics_revisions',
    'purpose',
    'qualification',
    'payload_schema',
    'payload_sha256',
    'payload',
))

_HEX = frozenset('0123456789abcdef')

_SIMULATOR_SOURCE_PATHS: tuple[str, ...] = (
    'sim',
    'data/mods/gen3',
    'data/abilities.ts',
    'data/items.ts',
    'data/moves.ts',
    'data/pokedex.ts',
    'data/typechart.ts',
    'data/random-battles/gen3',
)

_SIMULATOR_DIST_PATHS: tuple[str, ...] = (
    'dist/sim',
    'dist/data/mods/gen3',
    'dist/data/abilities.js',
    'dist/data/items.js',
    'dist/data/moves.js',
    'dist/data/pokedex.js',
    'dist/data/typechart.js',
    'dist/data/random-battles/gen3/teams.js',
)

_SEMANTIC_POOL_META_KEYS: tuple[str, ...] = (
    'schema',
    'format',
    'team_count',
    'completed_teams',
    'seed_start',
    'source_commit_label',
    'seed_domain',
    'stats_order',
    'type_chart',
    'vocabulary',
    'moves',
    'move_slots',
    'move_frequency',
    'target85_move_count',
    'tensor_move_slots',
    'empty_move_id',
    'frequency_basis',
    'implemented_move_coverage',
    'transition_implemented',
)

# Independently prescribed simulator file/tree commitments for the April Showdown pin
# (populated from cluster measurement on the clean April checkout at f76228a1).
_PRESCRIBED_SIMULATOR_SOURCE_TREE_SHA256: str = 'fefed177311a878f739793cbc9be90da8c93bc0438c758628dd8bd407d3d8350'
_PRESCRIBED_SIMULATOR_DIST_TREE_SHA256: str = '074ffcc2e1355b46b657ed56d24e865b7c4546cfe0190110644427d3bab23f2a'
_PRESCRIBED_SIMULATOR_EXECUTED_SHA256: str = 'a27248481987e94a95cd2a1261ec7f2900b097c84bc1b670ab85f92c0db63f78'
_PRESCRIBED_SIMULATOR_FILES: tuple[tuple[str, str], ...] = (
    ('data/random-battles/gen3/sets.json', '367bf8b3a45700aa6c0bc44089b8a4db623dd909f88d7fc2935a066418d3d4cb'),
    ('data/random-battles/gen3/teams.ts', 'c41f6a1e60688d29cfdc1171028b17c3b7bc75e205c956d84d012e78ec2e0a67'),
    ('dist/data/random-battles/gen3/teams.js', 'b4db5c8a2bc7e5fc0d523649433da2085613061723dbddbd2c75d715c11494d3'),
    ('dist/sim/dex.js', '903574084d94cf03ea1e10149fa5cf1a1da00132256bb0201c2aea6a80215c88'),
    ('dist/sim/teams.js', '1c260f8f9d251f16c743ca1361041d3bbc6761869943decc9d5470cfe781c77d'),
    ('dist/sim/index.js', '9f45e9b8f8574c00ceef424ccd84298ce09aab9f17854839767612d38307f4e6'),
    ('dist/data/moves.js', 'fe51b8838705f803c402515154ad8685c648de3bb38fc99dc8a669e23ac9a504'),
    ('dist/data/pokedex.js', 'a1ad7e0ecadf295a6308696f0ab77dc881b8472ec95b698a00c7ef6757a95402'),
    ('dist/data/abilities.js', '4364cf3f3ebea58318154114e0b784c0f35b754385f844bbcf58568f07bd630d'),
    ('dist/data/items.js', '6418cffb3daa00094f07ff187a37aff7b6ae06f68330c9f9b3202cfd3da21ab3'),
    ('dist/data/typechart.js', '7871f541822a95cb9288d89e98cd7f30cfa2ba94938711b3796999411215e05b'),
)

# Independently prescribed immutable primitive tuples for the two registered April bank profiles.
# Never derived from any candidate object; every read validates exact equality against these literals.
_PRESCRIBED_PROFILES: tuple[tuple[Any, ...], ...] = (
    (
        FIXTURE_NAME,
        PROFILE_TABLES,
        APRIL_SHOWDOWN_COMMIT,
        '367bf8b3a45700aa6c0bc44089b8a4db623dd909f88d7fc2935a066418d3d4cb',  # sets_sha256
        'c41f6a1e60688d29cfdc1171028b17c3b7bc75e205c956d84d012e78ec2e0a67',  # generator_sha256
        'b4db5c8a2bc7e5fc0d523649433da2085613061723dbddbd2c75d715c11494d3',  # built_generator_sha256
        'a27248481987e94a95cd2a1261ec7f2900b097c84bc1b670ab85f92c0db63f78',  # executed_sha256
        'f5a5265143d423af',                                                  # source_hash
        '995d8f69982fd46fba83233c85ac853e3a89dd2a9718f027c6c1c5b65d64b02c',  # source_content_sha256
        '23b0fc0cf8c48c6fb689876bb617e79149bd00c4089998715057133d989117c0',  # dex_content_sha256
        '6a4fcb1266edfdcd76372e428989af0f3092ef79dc944d62116fbe3e09198a99',  # vocabulary_content_sha256
        916,                                                                 # vocabulary_size
        'b30f9c53ed2c3f68e82f24d9e46b7f8fcc3da0a21d99fd0966107e887441d244',  # contract_identity_sha256
        '5301b80edf7966dbcd1d129d49ace9cda8356c393fb406b8deaf2653bd6c21fc',  # k1_prior_sha256
        '20cbe0f2b3438b127959bcdc8f3d8eb77220ee2185a6a83a28d0ca90cdc3bd16',  # k1_tables_sha256
        '9ea48b303f41fcf088f64a00b734a49589bb047052f6667facf133ed4476c0a0',  # calc_config_sha256
        8,                                                                   # games
        24,                                                                  # candidate_teams
        2_143_539_976,                                                       # team_seed
        17,                                                                  # constructor_seed
        23,                                                                  # gender_seed
        29,                                                                  # gender_domain
        31,                                                                  # gender_root
        37,                                                                  # policy_seed
        41,                                                                  # param_seed
        32,                                                                  # width
        'f13a20aaa46a30cef22d4207318d8efc533cb4c1903d10eeb95a83848e7a1c4e',  # pool_content_sha256
        '4939a292c2f5164ddcf27a07ddc7ef96928baa3e8967453a7294a9ecebf0a5c3',  # chosen_teams_sha256
        'e45c639a872edabcdec978adeab5cb7944ed84e334b22611702a2ab052dd4624',  # initial_state_sha256
    ),
    (
        FIXTURE_NAME,
        PROFILE_CORPUS,
        APRIL_SHOWDOWN_COMMIT,
        '367bf8b3a45700aa6c0bc44089b8a4db623dd909f88d7fc2935a066418d3d4cb',  # sets_sha256
        'c41f6a1e60688d29cfdc1171028b17c3b7bc75e205c956d84d012e78ec2e0a67',  # generator_sha256
        'b4db5c8a2bc7e5fc0d523649433da2085613061723dbddbd2c75d715c11494d3',  # built_generator_sha256
        'a27248481987e94a95cd2a1261ec7f2900b097c84bc1b670ab85f92c0db63f78',  # executed_sha256
        'f5a5265143d423af',                                                  # source_hash
        '995d8f69982fd46fba83233c85ac853e3a89dd2a9718f027c6c1c5b65d64b02c',  # source_content_sha256
        '23b0fc0cf8c48c6fb689876bb617e79149bd00c4089998715057133d989117c0',  # dex_content_sha256
        '6a4fcb1266edfdcd76372e428989af0f3092ef79dc944d62116fbe3e09198a99',  # vocabulary_content_sha256
        916,                                                                 # vocabulary_size
        'b30f9c53ed2c3f68e82f24d9e46b7f8fcc3da0a21d99fd0966107e887441d244',  # contract_identity_sha256
        '5301b80edf7966dbcd1d129d49ace9cda8356c393fb406b8deaf2653bd6c21fc',  # k1_prior_sha256
        '20cbe0f2b3438b127959bcdc8f3d8eb77220ee2185a6a83a28d0ca90cdc3bd16',  # k1_tables_sha256
        '9ea48b303f41fcf088f64a00b734a49589bb047052f6667facf133ed4476c0a0',  # calc_config_sha256
        32,                                                                  # games
        600,                                                                 # candidate_teams
        2_143_539_376,                                                       # team_seed
        17,                                                                  # constructor_seed
        23,                                                                  # gender_seed
        29,                                                                  # gender_domain
        31,                                                                  # gender_root
        37,                                                                  # policy_seed
        41,                                                                  # param_seed
        32,                                                                  # width
        '8eb7508044a807f353ad6ec6192de29dfc689c247a8ffd27d096744a51555745',  # pool_content_sha256
        '23dcc56d7a6843cd3faea7184e24ab681c6bbe0866b6a4576e8a614783d4c445',  # chosen_teams_sha256
        '77039a818119c17fc30a510100c5a784a62106600f02f69e57e5fe788f6a7ba9',  # initial_state_sha256
    ),
)

_GIT_OVERRIDES: tuple[str, ...] = (
    '-c', 'core.quotepath=off',
    '-c', 'core.autocrlf=false',
    '-c', 'core.eol=lf',
    '-c', f'core.attributesFile={os.devnull}',
)


class RegressionFixtureError(ValueError):
    """Every refusal of the registered regression fixture module (fail closed)."""


def _refuse(message: str) -> RegressionFixtureError:
    return RegressionFixtureError(message)


def _cjson(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _refuse(f'canonical JSON serialization failed: {exc}') from exc


def _sha_json(value: Any) -> str:
    return hashlib.sha256(_cjson(value).encode('utf-8')).hexdigest()


def _is_hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and all(ch in _HEX for ch in value)


def _is_name(value: Any) -> bool:
    return (
        type(value) is str
        and 0 < len(value) <= 128
        and value.isascii()
        and value.isprintable()
        and value == value.strip()
        and ' ' not in value
    )


def _is_tuple_derived(value: Any) -> bool:
    return any(base is tuple for base in type(value).__mro__)


class _ImmutableRecordMeta(type):
    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        return cls.__new__(cls, *args, **kwargs)


# ------------------------------------------------------------------------------------------------ RegressionProfile

_PROFILE_FIELDS: tuple[str, ...] = (
    'fixture',
    'name',
    'showdown_commit',
    'sets_sha256',
    'generator_sha256',
    'built_generator_sha256',
    'executed_sha256',
    'source_hash',
    'source_content_sha256',
    'dex_content_sha256',
    'vocabulary_content_sha256',
    'vocabulary_size',
    'contract_identity_sha256',
    'k1_prior_sha256',
    'k1_tables_sha256',
    'calc_config_sha256',
    'games',
    'candidate_teams',
    'team_seed',
    'constructor_seed',
    'gender_seed',
    'gender_domain',
    'gender_root',
    'policy_seed',
    'param_seed',
    'width',
    'pool_content_sha256',
    'chosen_teams_sha256',
    'initial_state_sha256',
)

_PROFILE_INT_FIELDS: frozenset[str] = frozenset((
    'vocabulary_size',
    'games',
    'candidate_teams',
    'team_seed',
    'constructor_seed',
    'gender_seed',
    'gender_domain',
    'gender_root',
    'policy_seed',
    'param_seed',
    'width',
))

_PROFILE_HEX_LENGTHS: MappingProxyType[str, int] = MappingProxyType({
    'showdown_commit': 40,
    'sets_sha256': 64,
    'generator_sha256': 64,
    'built_generator_sha256': 64,
    'executed_sha256': 64,
    'source_hash': 16,
    'source_content_sha256': 64,
    'dex_content_sha256': 64,
    'vocabulary_content_sha256': 64,
    'contract_identity_sha256': 64,
    'k1_prior_sha256': 64,
    'k1_tables_sha256': 64,
    'calc_config_sha256': 64,
    'pool_content_sha256': 64,
    'chosen_teams_sha256': 64,
    'initial_state_sha256': 64,
})

_RegressionProfileBase = namedtuple('RegressionProfile', _PROFILE_FIELDS)


def _make_profile_prop(idx: int):
    def getter(self: Any) -> Any:
        validate_regression_profile(self)
        return tuple.__getitem__(self, idx)
    return property(getter)


class RegressionProfile(_RegressionProfileBase, metaclass=_ImmutableRecordMeta):
    """Immutable registered April regression bank profile (exact primitives only)."""

    __slots__ = ()

    def __new__(cls, *args: Any, **kwargs: Any) -> 'RegressionProfile':
        if cls is not RegressionProfile:
            raise _refuse(f'RegressionProfile: subclassing is refused ({cls.__name__})')
        if kwargs:
            unknown = set(kwargs) - set(_PROFILE_FIELDS)
            if unknown:
                raise _refuse(f'RegressionProfile: unknown fields {sorted(unknown)}')
            if len(args) > len(_PROFILE_FIELDS):
                raise _refuse(f'RegressionProfile: expected {len(_PROFILE_FIELDS)} fields, got {len(args)}')
            items = list(args)
            for name in _PROFILE_FIELDS[len(args):]:
                if name not in kwargs:
                    raise _refuse(f'RegressionProfile: missing required field {name!r}')
                items.append(kwargs[name])
            raw = tuple(items)
        else:
            raw = args
        if len(raw) != len(_PROFILE_FIELDS):
            raise _refuse(f'RegressionProfile: expected {len(_PROFILE_FIELDS)} fields, got {len(raw)}')
        return validate_regression_profile(tuple.__new__(RegressionProfile, raw))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError('RegressionProfile is immutable and cannot be re-initialised')

    @classmethod
    def _make(cls, iterable: Any) -> 'RegressionProfile':
        if cls is not RegressionProfile:
            raise _refuse(f'RegressionProfile._make: subclassing is refused ({cls.__name__})')
        try:
            items = tuple(iterable)
        except TypeError as exc:
            raise _refuse(f'RegressionProfile._make: not iterable ({exc})') from exc
        if len(items) != len(_PROFILE_FIELDS):
            raise _refuse(f'RegressionProfile._make: expected {len(_PROFILE_FIELDS)} fields, got {len(items)}')
        return validate_regression_profile(tuple.__new__(RegressionProfile, items))

    def identity(self) -> dict[str, Any]:
        validate_regression_profile(self)
        return dict(zip(_PROFILE_FIELDS, tuple.__iter__(self)))

    @property
    def sha256(self) -> str:
        return _sha_json(RegressionProfile.identity(self))

    def _asdict(self) -> dict[str, Any]:
        return RegressionProfile.identity(self)

    def _replace(self, **kw: Any) -> 'RegressionProfile':
        validate_regression_profile(self)
        unknown = set(kw) - set(_PROFILE_FIELDS)
        if unknown:
            raise _refuse(f'RegressionProfile._replace: unknown fields {sorted(unknown)}')
        return RegressionProfile._make(
            kw.get(f, tuple.__getitem__(self, i)) for i, f in enumerate(_PROFILE_FIELDS)
        )

    def count(self, value: Any) -> int:
        validate_regression_profile(self)
        return tuple.count(self, value)

    def index(self, value: Any, start: int = 0, stop: int = 9223372036854775807) -> int:
        validate_regression_profile(self)
        return tuple.index(self, value, start, stop)

    def __repr__(self) -> str:
        validate_regression_profile(self)
        return (
            f'RegressionProfile(fixture={tuple.__getitem__(self, 0)!r}, '
            f'name={tuple.__getitem__(self, 1)!r}, '
            f'games={tuple.__getitem__(self, 16)!r}, '
            f'candidate_teams={tuple.__getitem__(self, 17)!r})'
        )

    def __eq__(self, other: Any) -> bool:
        validate_regression_profile(self)
        if type(other) is not RegressionProfile:
            if _is_tuple_derived(other):
                raise _refuse('RegressionProfile: cannot compare with another tuple-derived value')
            return False
        validate_regression_profile(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not RegressionProfile.__eq__(self, other)

    def __hash__(self) -> int:
        validate_regression_profile(self)
        return tuple.__hash__(self)


for _idx, _fname in enumerate(_PROFILE_FIELDS):
    setattr(RegressionProfile, _fname, _make_profile_prop(_idx))


def validate_regression_profile(profile: Any) -> RegressionProfile:
    """Validate a ``RegressionProfile``: exact type, exact length before field access, exact primitive
    types for every field, value checks, and exact field-by-field agreement with ``_PRESCRIBED_PROFILES``."""
    if type(profile) is not RegressionProfile:
        raise _refuse(f'RegressionProfile: expected exact RegressionProfile, got {type(profile).__name__}')
    if len(profile) != len(_PROFILE_FIELDS):
        raise _refuse(f'RegressionProfile: expected {len(_PROFILE_FIELDS)} fields, got {len(profile)}')
    values = tuple(tuple.__getitem__(profile, i) for i in range(len(_PROFILE_FIELDS)))
    for name, val in zip(_PROFILE_FIELDS, values):
        if name in _PROFILE_INT_FIELDS:
            if type(val) is not int:
                raise _refuse(f'RegressionProfile.{name}: expected exact int, got {type(val).__name__}')
            if val <= 0:
                raise _refuse(f'RegressionProfile.{name}: expected positive int, got {val!r}')
        else:
            if type(val) is not str:
                raise _refuse(f'RegressionProfile.{name}: expected exact str, got {type(val).__name__}')
            if name in _PROFILE_HEX_LENGTHS:
                want_len = _PROFILE_HEX_LENGTHS[name]
                if not _is_hex(val, want_len):
                    raise _refuse(f'RegressionProfile.{name}: expected {want_len} lowercase hex digits, got {val!r}')
            else:
                if not _is_name(val):
                    raise _refuse(f'RegressionProfile.{name}: malformed identifier {val!r}')
    # Compare against independently prescribed literals (never against REGRESSION_PROFILES or the candidate).
    matched = None
    for prescribed in _PRESCRIBED_PROFILES:
        if values[1] == prescribed[1]:
            matched = prescribed
            break
    if matched is None:
        raise _refuse(f'RegressionProfile: unregistered profile name {values[1]!r}')
    for name, got, want in zip(_PROFILE_FIELDS, values, matched):
        if type(got) is not type(want) or got != want:
            raise _refuse(f'RegressionProfile.{name}: {got!r} does not match registered literal {want!r}')
    return profile


def validate_regression_profiles(registry: Any) -> MappingProxyType:
    """Validate a ``REGRESSION_PROFILES`` read-only mapping against ``_PRESCRIBED_PROFILES``."""
    if type(registry) is not MappingProxyType:
        raise _refuse(f'REGRESSION_PROFILES: expected exact MappingProxyType, got {type(registry).__name__}')
    if not registry:
        raise _refuse('REGRESSION_PROFILES: registry must not be empty')
    expected = {row[1]: row for row in _PRESCRIBED_PROFILES}
    for key, entry in registry.items():
        if type(key) is not str:
            raise _refuse(f'REGRESSION_PROFILES: expected exact str key, got {type(key).__name__}')
        validate_regression_profile(entry)
        if key != tuple.__getitem__(entry, 1):
            raise _refuse(f'REGRESSION_PROFILES: key {key!r} does not match entry name {tuple.__getitem__(entry, 1)!r}')
    if set(registry) != set(expected):
        missing = sorted(set(expected) - set(registry))
        extra = sorted(set(registry) - set(expected))
        raise _refuse(f'REGRESSION_PROFILES: keys mismatch (missing={missing}, extra={extra})')
    return registry


def get_regression_profile(name: Any) -> RegressionProfile:
    """Look up a registered April regression profile by exact name (name in, validated record out)."""
    if type(name) is not str or not _is_name(name):
        raise _refuse(f'get_regression_profile: expected registered profile name str, got {name!r}')
    registry = validate_regression_profiles(REGRESSION_PROFILES)
    if name not in registry:
        raise _refuse(f'get_regression_profile: unknown profile {name!r} (registered: {list(PROFILE_NAMES)})')
    return validate_regression_profile(registry[name])


def validate_fixture_mechanics_revision(binding: Any) -> tuple[str, str]:
    """Validate a ``FIXTURE_MECHANICS_REVISION`` 2-tuple against ``_PRESCRIBED_FIXTURE_MECHANICS_REVISION``.

    Checks exact tuple type, exact length before element access, exact str primitive types,
    exact lowercase hex lengths (64-hex fixture digest, 40-hex mechanics revision), and exact
    equality with the independently prescribed literal.
    """
    if type(binding) is not tuple:
        raise _refuse(
            f'FIXTURE_MECHANICS_REVISION: expected exact tuple, got {type(binding).__name__}'
        )
    if len(binding) != 2:
        raise _refuse(f'FIXTURE_MECHANICS_REVISION: expected 2 elements, got {len(binding)}')
    fixture_sha = tuple.__getitem__(binding, 0)
    mechanics_rev = tuple.__getitem__(binding, 1)
    if type(fixture_sha) is not str or not _is_hex(fixture_sha, 64):
        raise _refuse(
            f'FIXTURE_MECHANICS_REVISION[0]: expected 64 lowercase hex str, got {fixture_sha!r}'
        )
    if type(mechanics_rev) is not str or not _is_hex(mechanics_rev, 40):
        raise _refuse(
            f'FIXTURE_MECHANICS_REVISION[1]: expected 40 lowercase hex str, got {mechanics_rev!r}'
        )
    if (fixture_sha, mechanics_rev) != _PRESCRIBED_FIXTURE_MECHANICS_REVISION:
        raise _refuse(
            f'FIXTURE_MECHANICS_REVISION: {(fixture_sha, mechanics_rev)!r} does not match '
            f'registered literal {_PRESCRIBED_FIXTURE_MECHANICS_REVISION!r}'
        )
    return binding


def resolve_fixture_mechanics_revision(stored_fixture_sha256: Any) -> str:
    """Return the registered mechanics revision for a committed canonical fixture whose measured
    stored-bytes digest equals ``FIXTURE_MECHANICS_REVISION[0]``.

    Never reads a revision from the stored fixture file itself.
    """
    if type(stored_fixture_sha256) is not str or not _is_hex(stored_fixture_sha256, 64):
        raise _refuse(
            f'resolve_fixture_mechanics_revision: expected 64 lowercase hex str, '
            f'got {stored_fixture_sha256!r}'
        )
    expected_sha, expected_rev = validate_fixture_mechanics_revision(FIXTURE_MECHANICS_REVISION)
    if stored_fixture_sha256 != expected_sha:
        raise _refuse(
            f'resolve_fixture_mechanics_revision: stored fixture digest {stored_fixture_sha256} '
            f'does not match registered literal {expected_sha}'
        )
    return expected_rev


def require_identical_committed_fixtures(base_tree: Any, head_tree: Any) -> str:
    """Refuse unless ``base_tree`` and ``head_tree`` carry byte-identical committed canonical
    fixtures (``tests/fixtures/table_gate/states.npz``) matching ``FIXTURE_MECHANICS_REVISION[0]``."""
    for label, tree in (('base_tree', base_tree), ('head_tree', head_tree)):
        if type(tree) is not str and not isinstance(tree, Path):
            raise _refuse(f'require_identical_committed_fixtures: {label} must be str or Path')
    rel = Path('tests') / 'fixtures' / 'table_gate' / 'states.npz'
    base_path = Path(base_tree) / rel
    head_path = Path(head_tree) / rel
    for label, path in (('base', base_path), ('head', head_path)):
        if path.is_symlink() or not path.is_file():
            raise _refuse(
                f'require_identical_committed_fixtures: {label} fixture missing or symlink at {path}'
            )
    base_bytes = base_path.read_bytes()
    head_bytes = head_path.read_bytes()
    if base_bytes != head_bytes:
        raise _refuse(
            'require_identical_committed_fixtures: base and head do not carry byte-identical '
            'committed fixtures'
        )
    from gpu_engine.table_gate_world import fixture_digest
    stored_sha = fixture_digest(head_path)
    resolve_fixture_mechanics_revision(stored_sha)
    return stored_sha


# ------------------------------------------------------------------------------------------------ stored states across a mechanics revision

# Across a mechanics revision the fixed-input check is trajectory-free: the committed fixture's STORED states (admitted,
# snapshot digest STORED_STATE_SNAPSHOT_SHA256) are encoded with this tree's tables (bundle A, encoder only) and compared,
# field by field, with this registered expectation. It never reads a fresh recording, its length or its steps, or a fresh
# replay's rows: a fresh replay under other mechanics neither reaches every stored step nor holds the stored states.
# Integer, boolean and categorical fields (and the decision coordinates) are compared BY VALUE: sha256 over the field's
# name, shape and dtype name and its values as little-endian bytes, whatever the backend, architecture or byte order
# that computed them (the observation discrete pin is the same on x86_64 and ARM64). Float fields: name, shape and dtype
# only; their bytes are compared in-process against an independently compiled bundle, never through a digest carried
# across runs. The check reads no architecture or backend label, and neither refuses nor skips on any.
STORED_STATE_SNAPSHOT_SHA256: str = '45f096f307a1efd6d7e3c044cca62ff9574fb4fb954ae92259a1bfe6ca50d5ff'
STORED_STATE_STEPS: tuple[int, ...] = (0, 2, 5, 9, 14, 20, 28, 38, 50, 64, 80, 98, 118, 140, 165)
STORED_STATE_COUNT: int = 657
STORED_STATE_FIELDS: tuple[tuple[str, str, str], ...] = (
    ('game', 'value', 'd2b77ecb5590a7512f4ad07f252253a108494b3e9fa198b7e22ce26f24340576'),
    ('step', 'value', 'd7bffb8300ff43a98498c8f48e12f7413de885bc185b800ed46429bec5bea8f9'),
    ('seat', 'value', 'b2326a6a288158345bb05268568838230c8d1707e8c4f1da1ce4f7c8123f61fb'),
    ('attention_mask', 'value', 'dff2def2506224aa61e2896acc099fde4f7fa8f869b2a8786de884f2562abd93'),
    ('categorical_ids', 'value', 'bb8f3c93db863c7698f1b654c2dce5004d22262a7c4adad62d6e9ab738c860d9'),
    ('error', 'value', '91d14e46bfb21049fce463999355e0765752d63d3f99323185703d883b749315'),
    ('legal_action_mask', 'value', 'fe099dc3d41eb27d78fada88ff1e15e1512629c644ecf5d43969c2e4e3158dae'),
    ('move_targets', 'value', 'fcf034174b832c01314bc1c8d8c27f336987efda9106b9c7b6d97d404d71e7d8'),
    ('numeric_features', 'layout', 'f3f1eb978f82f56edfb4262c9c636833b9a214e28625aa54d2502fc994ce6b94'),
    ('switch_targets', 'value', 'f9bca1b65eda3036460c0cf8857cf71762a02f8e86fe013078dcd157f8bf9131'),
    ('token_type_ids', 'value', 'a609dc2b4471c82d29a777e3bde2176bc40efc7762cfc1e7800bbd06b97bdea2'),
)
# Fields whose head encoding may differ from the expectation, and the sha256 of their canonical JSON (a sorted list of
# field names). Empty: every field equals the expectation. An entry whose field is equal is stale and refuses.
STORED_STATE_ALLOWED_DIFFERENCES: tuple[str, ...] = ()
STORED_STATE_ALLOWED_DIFFERENCES_SHA256: str = '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'


def _stored_state_field_digest(name: str, kind: str, value: Any) -> str:
    import numpy as np
    a = np.asarray(value)
    if kind == 'value' and a.dtype.kind not in 'biu':
        raise _refuse(f'stored_state_field_digests: {name} is compared by value but is {a.dtype.name}')
    if kind == 'layout' and a.dtype.kind != 'f':
        raise _refuse(f'stored_state_field_digests: {name} is compared by layout but is {a.dtype.name}')
    h = hashlib.sha256(f'{name}|{a.shape}|{a.dtype.name}'.encode())
    if kind == 'value':
        h.update(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<')).tobytes())
    return h.hexdigest()


def stored_state_field_digests(encoded: Any) -> dict[str, str]:
    """Per-field digests (as ``STORED_STATE_FIELDS`` defines them) of an encoder-only encoding of stored states."""
    observation = getattr(encoded, 'observation', None)
    if not isinstance(observation, dict):
        raise _refuse('stored_state_field_digests: expected an encoding with an observation channel')
    names = {name for name, _, _ in STORED_STATE_FIELDS} - {'game', 'step', 'seat'}
    if set(observation) != names:
        raise _refuse(f'stored_state_field_digests: observation fields {sorted(observation)} are not {sorted(names)}')
    found = {}
    for name, kind, _ in STORED_STATE_FIELDS:
        value = getattr(encoded, name) if name in ('game', 'step', 'seat') else observation[name]
        found[name] = _stored_state_field_digest(name, kind, value)
    return found


def _validate_stored_state_allow_list() -> tuple[str, ...]:
    allowed = STORED_STATE_ALLOWED_DIFFERENCES
    if type(allowed) is not tuple or not all(type(f) is str for f in allowed):
        raise _refuse('STORED_STATE_ALLOWED_DIFFERENCES: expected a tuple of str')
    if list(allowed) != sorted(set(allowed)):
        raise _refuse('STORED_STATE_ALLOWED_DIFFERENCES: expected sorted, distinct field names')
    unknown = sorted(set(allowed) - {name for name, _, _ in STORED_STATE_FIELDS})
    if unknown:
        raise _refuse(f'STORED_STATE_ALLOWED_DIFFERENCES: unknown field(s) {unknown}')
    measured = _sha_json(list(allowed))
    if measured != STORED_STATE_ALLOWED_DIFFERENCES_SHA256:
        raise _refuse(f'STORED_STATE_ALLOWED_DIFFERENCES: sha256 {measured} does not match the registered '
                      f'{STORED_STATE_ALLOWED_DIFFERENCES_SHA256}')
    return allowed


def compare_stored_state_encoding(encoded: Any) -> dict[str, Any]:
    """The trajectory-free comparison across a mechanics revision: ``encoded`` must be an encoder-only encoding of the
    committed fixture's stored states (header kind 'fixture', states_from ``STORED_STATE_SNAPSHOT_SHA256``; an encoding
    of a fresh recording refuses), covering every stored step and decision state. Each field is compared with
    ``STORED_STATE_FIELDS``; a differing field outside the hashed allow-list, a stale allow-list entry or an allow-list
    whose hash does not match refuses. Returns the report."""
    allowed = _validate_stored_state_allow_list()
    header = getattr(encoded, 'header', None)
    if not isinstance(header, dict) or header.get('kind') != 'fixture':
        raise _refuse(f'compare_stored_state_encoding: not an encoding of stored states (header {header!r})')
    if header.get('states_from') != STORED_STATE_SNAPSHOT_SHA256:
        raise _refuse(f'compare_stored_state_encoding: states_from {header.get("states_from")!r} is not the committed '
                      f'fixture\'s snapshot {STORED_STATE_SNAPSHOT_SHA256}')
    import numpy as np
    steps = tuple(int(t) for t in np.unique(np.asarray(encoded.step)))
    states = int(np.asarray(encoded.step).shape[0])
    if steps != STORED_STATE_STEPS or states != STORED_STATE_COUNT:
        raise _refuse(f'compare_stored_state_encoding: {states} states at steps {list(steps)}; the stored fixture '
                      f'holds {STORED_STATE_COUNT} at {list(STORED_STATE_STEPS)}')
    found = stored_state_field_digests(encoded)
    fields, differing = {}, []
    for name, kind, expected in STORED_STATE_FIELDS:
        equal = found[name] == expected
        fields[name] = dict(kind=kind, expected=expected, found=found[name], equal=equal)
        if not equal:
            differing.append(name)
    unexpected = [name for name in differing if name not in allowed]
    stale = [name for name in allowed if name not in differing]
    if unexpected:
        raise _refuse(f'compare_stored_state_encoding: field(s) {unexpected} differ from the registered expectation '
                      'and are not in the allow-list')
    if stale:
        raise _refuse(f'compare_stored_state_encoding: allow-list entr(ies) {stale} equal the expectation (stale)')
    return dict(states=states, steps=list(steps), states_from=header['states_from'], fields=fields,
                differing=differing, allowed=list(allowed), allow_list_sha256=STORED_STATE_ALLOWED_DIFFERENCES_SHA256)


# ------------------------------------------------------------------------------------------------ RegressionReceiptEnvelope

_ENVELOPE_FIELDS: tuple[str, ...] = (
    'schema',
    'fixture',
    'profile',
    'measurement',
    'measurement_scope',
    'input_revision',
    'base_mechanics_revision',
    'head_mechanics_revision',
    'purpose',
    'qualification',
    'payload_schema',
    'payload_sha256',
    'payload_json',
)

_RegressionReceiptEnvelopeBase = namedtuple('RegressionReceiptEnvelope', _ENVELOPE_FIELDS)


def _make_env_prop(idx: int):
    def getter(self: Any) -> Any:
        validate_regression_envelope(self)
        return tuple.__getitem__(self, idx)
    return property(getter)


class RegressionReceiptEnvelope(_RegressionReceiptEnvelopeBase, metaclass=_ImmutableRecordMeta):
    """Immutable, separately validated regression receipt envelope (all fields exact ``str``).

    Wraps an inner gate report/receipt untouched while binding the registered April regression
    fixture, exact profile, measurement kind/scope, April input revision, per-side engine
    mechanics revisions, regression-only purpose, and non-qualification statement.
    """

    __slots__ = ()

    def __new__(cls, *args: Any, **kwargs: Any) -> 'RegressionReceiptEnvelope':
        if cls is not RegressionReceiptEnvelope:
            raise _refuse(f'RegressionReceiptEnvelope: subclassing is refused ({cls.__name__})')
        if kwargs:
            unknown = set(kwargs) - set(_ENVELOPE_FIELDS)
            if unknown:
                raise _refuse(f'RegressionReceiptEnvelope: unknown fields {sorted(unknown)}')
            if len(args) > len(_ENVELOPE_FIELDS):
                raise _refuse(f'RegressionReceiptEnvelope: expected {len(_ENVELOPE_FIELDS)} fields, got {len(args)}')
            items = list(args)
            for name in _ENVELOPE_FIELDS[len(args):]:
                if name not in kwargs:
                    raise _refuse(f'RegressionReceiptEnvelope: missing required field {name!r}')
                items.append(kwargs[name])
            raw = tuple(items)
        else:
            raw = args
        if len(raw) != len(_ENVELOPE_FIELDS):
            raise _refuse(f'RegressionReceiptEnvelope: expected {len(_ENVELOPE_FIELDS)} fields, got {len(raw)}')
        return validate_regression_envelope(tuple.__new__(RegressionReceiptEnvelope, raw))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError('RegressionReceiptEnvelope is immutable and cannot be re-initialised')

    @classmethod
    def _make(cls, iterable: Any) -> 'RegressionReceiptEnvelope':
        if cls is not RegressionReceiptEnvelope:
            raise _refuse(f'RegressionReceiptEnvelope._make: subclassing is refused ({cls.__name__})')
        try:
            items = tuple(iterable)
        except TypeError as exc:
            raise _refuse(f'RegressionReceiptEnvelope._make: not iterable ({exc})') from exc
        if len(items) != len(_ENVELOPE_FIELDS):
            raise _refuse(f'RegressionReceiptEnvelope._make: expected {len(_ENVELOPE_FIELDS)} fields, got {len(items)}')
        return validate_regression_envelope(tuple.__new__(RegressionReceiptEnvelope, items))

    def payload(self) -> dict[str, Any]:
        validate_regression_envelope(self)
        return json.loads(tuple.__getitem__(self, 12))

    def to_dict(self) -> dict[str, Any]:
        validate_regression_envelope(self)
        return dict(
            schema=tuple.__getitem__(self, 0),
            fixture=tuple.__getitem__(self, 1),
            profile=tuple.__getitem__(self, 2),
            measurement=tuple.__getitem__(self, 3),
            measurement_scope=tuple.__getitem__(self, 4),
            input_revision=tuple.__getitem__(self, 5),
            engine_mechanics_revisions=dict(
                base=tuple.__getitem__(self, 6),
                head=tuple.__getitem__(self, 7),
            ),
            purpose=tuple.__getitem__(self, 8),
            qualification=tuple.__getitem__(self, 9),
            payload_schema=tuple.__getitem__(self, 10),
            payload_sha256=tuple.__getitem__(self, 11),
            payload=json.loads(tuple.__getitem__(self, 12)),
        )

    def to_json(self, *, indent: int | None = None) -> str:
        doc = RegressionReceiptEnvelope.to_dict(self)
        if indent is None:
            return _cjson(doc)
        return json.dumps(doc, indent=indent, sort_keys=True, allow_nan=False) + '\n'

    def identity(self) -> dict[str, Any]:
        validate_regression_envelope(self)
        return dict(zip(_ENVELOPE_FIELDS, tuple.__iter__(self)))

    @property
    def sha256(self) -> str:
        return _sha_json(RegressionReceiptEnvelope.to_dict(self))

    def _asdict(self) -> dict[str, Any]:
        return RegressionReceiptEnvelope.identity(self)

    def _replace(self, **kw: Any) -> 'RegressionReceiptEnvelope':
        validate_regression_envelope(self)
        unknown = set(kw) - set(_ENVELOPE_FIELDS)
        if unknown:
            raise _refuse(f'RegressionReceiptEnvelope._replace: unknown fields {sorted(unknown)}')
        return RegressionReceiptEnvelope._make(
            kw.get(f, tuple.__getitem__(self, i)) for i, f in enumerate(_ENVELOPE_FIELDS)
        )

    def count(self, value: Any) -> int:
        validate_regression_envelope(self)
        return tuple.count(self, value)

    def index(self, value: Any, start: int = 0, stop: int = 9223372036854775807) -> int:
        validate_regression_envelope(self)
        return tuple.index(self, value, start, stop)

    def __repr__(self) -> str:
        validate_regression_envelope(self)
        return (
            f'RegressionReceiptEnvelope(fixture={tuple.__getitem__(self, 1)!r}, '
            f'profile={tuple.__getitem__(self, 2)!r}, '
            f'measurement={tuple.__getitem__(self, 3)!r}, '
            f'payload_schema={tuple.__getitem__(self, 10)!r})'
        )

    def __eq__(self, other: Any) -> bool:
        validate_regression_envelope(self)
        if type(other) is not RegressionReceiptEnvelope:
            if _is_tuple_derived(other):
                raise _refuse('RegressionReceiptEnvelope: cannot compare with another tuple-derived value')
            return False
        validate_regression_envelope(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not RegressionReceiptEnvelope.__eq__(self, other)

    def __hash__(self) -> int:
        validate_regression_envelope(self)
        return tuple.__hash__(self)


for _idx, _fname in enumerate(_ENVELOPE_FIELDS):
    setattr(RegressionReceiptEnvelope, _fname, _make_env_prop(_idx))


def _strict_json_loads(text: str, what: str) -> Any:
    def _pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise _refuse(f'{what}: duplicate JSON key {k!r}')
            out[k] = v
        return out

    def _const(name):
        raise _refuse(f'{what}: non-finite JSON constant {name!r}')

    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_const)
    except RegressionFixtureError:
        raise
    except (ValueError, TypeError, RecursionError) as exc:
        raise _refuse(f'{what}: invalid JSON ({exc})') from exc


def _validate_envelope_payload(payload: Any, payload_schema: str, measurement: str) -> None:
    if type(payload) is not dict:
        raise _refuse(f'RegressionReceiptEnvelope.payload: expected JSON object, got {type(payload).__name__}')
    inner_schema = payload.get('schema')
    if type(inner_schema) is not str or inner_schema != payload_schema:
        raise _refuse(
            f'RegressionReceiptEnvelope.payload: inner schema {inner_schema!r} does not match '
            f'payload_schema {payload_schema!r}'
        )
    if payload_schema == 'pokezero.table-gate.report' and measurement != 'tables':
        raise _refuse(
            f'RegressionReceiptEnvelope: payload_schema {payload_schema!r} requires measurement=\'tables\', '
            f'got {measurement!r}'
        )
    if payload_schema == 'pokezero.table_gate.v1':
        # Diagnostic Report.summary() payloads are never qualifying verdicts.
        if payload.get('qualifying') is True:
            raise _refuse(
                'RegressionReceiptEnvelope: diagnostic pokezero.table_gate.v1 payload cannot declare qualifying=True'
            )
    if payload_schema == 'pokezero.table_gate.receipt.v1':
        # Receipt form check only (truth revalidation requires table_gate_job.check_receipt(receipt, manifest, files));
        # inner evidence and qualifying fields remain authoritative.
        if type(payload.get('qualifying')) is not bool or type(payload.get('evidence')) is not str:
            raise _refuse(
                'RegressionReceiptEnvelope: pokezero.table_gate.receipt.v1 payload must carry bool qualifying '
                'and str evidence'
            )


def validate_regression_envelope(envelope: Any) -> RegressionReceiptEnvelope:
    """Validate a ``RegressionReceiptEnvelope`` (rules 1-9b + recomputed payload_sha256)."""
    if type(envelope) is not RegressionReceiptEnvelope:
        raise _refuse(
            f'RegressionReceiptEnvelope: expected exact RegressionReceiptEnvelope, got {type(envelope).__name__}'
        )
    if len(envelope) != len(_ENVELOPE_FIELDS):
        raise _refuse(
            f'RegressionReceiptEnvelope: expected {len(_ENVELOPE_FIELDS)} fields, got {len(envelope)}'
        )
    vals = tuple(tuple.__getitem__(envelope, i) for i in range(len(_ENVELOPE_FIELDS)))
    for name, v in zip(_ENVELOPE_FIELDS, vals):
        if type(v) is not str:
            raise _refuse(f'RegressionReceiptEnvelope.{name}: expected exact str, got {type(v).__name__}')
    (
        schema, fixture, profile, measurement, measurement_scope, input_revision,
        base_rev, head_rev, purpose, qualification, payload_schema, payload_sha256, payload_json,
    ) = vals
    if schema != ENVELOPE_SCHEMA:
        raise _refuse(f'RegressionReceiptEnvelope.schema: expected {ENVELOPE_SCHEMA!r}, got {schema!r}')
    if fixture != FIXTURE_NAME:
        raise _refuse(f'RegressionReceiptEnvelope.fixture: expected {FIXTURE_NAME!r}, got {fixture!r}')
    if not any(profile == p for p in PROFILE_NAMES):
        raise _refuse(f'RegressionReceiptEnvelope.profile: unregistered profile {profile!r}')
    if measurement not in MEASUREMENT_SCOPES:
        raise _refuse(f'RegressionReceiptEnvelope.measurement: unknown measurement {measurement!r}')
    if measurement_scope != MEASUREMENT_SCOPES[measurement]:
        raise _refuse(
            f'RegressionReceiptEnvelope.measurement_scope: does not match prescribed scope for {measurement!r}'
        )
    if input_revision != APRIL_SHOWDOWN_COMMIT:
        raise _refuse(
            f'RegressionReceiptEnvelope.input_revision: expected April pin {APRIL_SHOWDOWN_COMMIT}, '
            f'got {input_revision!r}'
        )
    if not _is_hex(base_rev, 40):
        raise _refuse(f'RegressionReceiptEnvelope.base_mechanics_revision: expected 40-hex commit, got {base_rev!r}')
    if not _is_hex(head_rev, 40):
        raise _refuse(f'RegressionReceiptEnvelope.head_mechanics_revision: expected 40-hex commit, got {head_rev!r}')
    if purpose != REGRESSION_PURPOSE:
        raise _refuse(f'RegressionReceiptEnvelope.purpose: expected {REGRESSION_PURPOSE!r}, got {purpose!r}')
    if qualification != REGRESSION_QUALIFICATION:
        raise _refuse(
            f'RegressionReceiptEnvelope.qualification: expected {REGRESSION_QUALIFICATION!r}, '
            f'got {qualification!r}'
        )
    if not any(payload_schema == allowed for allowed in PAYLOAD_SCHEMAS):
        raise _refuse(f'RegressionReceiptEnvelope.payload_schema: unsupported schema {payload_schema!r}')
    if not _is_hex(payload_sha256, 64):
        raise _refuse(f'RegressionReceiptEnvelope.payload_sha256: expected 64-hex sha256, got {payload_sha256!r}')
    parsed = _strict_json_loads(payload_json, 'RegressionReceiptEnvelope.payload_json')
    canonical = _cjson(parsed)
    if payload_json != canonical:
        raise _refuse('RegressionReceiptEnvelope.payload_json: not in canonical JSON form')
    recomputed = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    if recomputed != payload_sha256:
        raise _refuse(
            f'RegressionReceiptEnvelope.payload_sha256: recomputed {recomputed} != declared {payload_sha256}'
        )
    _validate_envelope_payload(parsed, payload_schema, measurement)
    return envelope


def wrap_regression_report(
    payload: Any,
    *,
    profile: Any,
    measurement: Any,
    base_mechanics_revision: Any,
    head_mechanics_revision: Any,
    payload_schema: Any = None,
) -> RegressionReceiptEnvelope:
    """Wrap an inner gate report/receipt in a validated ``RegressionReceiptEnvelope``."""
    if type(payload) is not dict:
        raise _refuse(f'wrap_regression_report: payload must be a dict, got {type(payload).__name__}')
    if type(profile) is not str or not any(profile == p for p in PROFILE_NAMES):
        raise _refuse(f'wrap_regression_report: unknown regression profile {profile!r}')
    if type(measurement) is not str or measurement not in MEASUREMENT_SCOPES:
        raise _refuse(f'wrap_regression_report: unknown measurement {measurement!r}')
    if not _is_hex(base_mechanics_revision, 40) or not _is_hex(head_mechanics_revision, 40):
        raise _refuse('wrap_regression_report: base and head engine mechanics revisions must be 40-hex commits')
    inferred = payload.get('schema') if payload_schema is None else payload_schema
    if type(inferred) is not str or not any(inferred == s for s in PAYLOAD_SCHEMAS):
        raise _refuse(f'wrap_regression_report: unsupported payload_schema {inferred!r}')
    canonical = _cjson(payload)
    digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return RegressionReceiptEnvelope(
        ENVELOPE_SCHEMA,
        FIXTURE_NAME,
        profile,
        measurement,
        MEASUREMENT_SCOPES[measurement],
        APRIL_SHOWDOWN_COMMIT,
        base_mechanics_revision,
        head_mechanics_revision,
        REGRESSION_PURPOSE,
        REGRESSION_QUALIFICATION,
        inferred,
        digest,
        canonical,
    )


def read_regression_envelope(
    raw: Any,
    *,
    expected_profile: Any = None,
    expected_measurement: Any = None,
    expected_payload_schema: Any = None,
) -> RegressionReceiptEnvelope:
    """Parse and strictly validate a stored regression receipt envelope (dict or JSON text).

    Refuses bare/legacy reports lacking the envelope, missing or extra keys, altered purpose or
    qualification strings, unregistered profiles, mismatched payload_sha256, or expectation
    mismatches.
    """
    if type(raw) is str:
        doc = _strict_json_loads(raw, 'read_regression_envelope')
    elif type(raw) is dict or type(raw) is MappingProxyType:
        doc = dict(raw)
    else:
        raise _refuse(f'read_regression_envelope: expected JSON str or dict, got {type(raw).__name__}')
    if type(doc) is not dict:
        raise _refuse('read_regression_envelope: envelope must be a JSON object')
    if set(doc) != ENVELOPE_KEYS:
        missing = sorted(ENVELOPE_KEYS - set(doc))
        extra = sorted(set(doc) - ENVELOPE_KEYS)
        raise _refuse(
            f'read_regression_envelope: invalid envelope key set (missing={missing}, extra={extra}); '
            'a bare report without the regression receipt envelope is not admitted'
        )
    revs = doc['engine_mechanics_revisions']
    if type(revs) is not dict or set(revs) != {'base', 'head'}:
        raise _refuse('read_regression_envelope: engine_mechanics_revisions must have exact keys base and head')
    payload = doc['payload']
    if type(payload) is not dict:
        raise _refuse('read_regression_envelope: payload must be a JSON object')
    canonical_payload = _cjson(payload)
    envelope = RegressionReceiptEnvelope(
        doc['schema'],
        doc['fixture'],
        doc['profile'],
        doc['measurement'],
        doc['measurement_scope'],
        doc['input_revision'],
        revs['base'],
        revs['head'],
        doc['purpose'],
        doc['qualification'],
        doc['payload_schema'],
        doc['payload_sha256'],
        canonical_payload,
    )
    if expected_profile is not None:
        if type(expected_profile) is not str or envelope.profile != expected_profile:
            raise _refuse(
                f'read_regression_envelope: expected profile {expected_profile!r}, got {envelope.profile!r}'
            )
    if expected_measurement is not None:
        if type(expected_measurement) is not str or envelope.measurement != expected_measurement:
            raise _refuse(
                f'read_regression_envelope: expected measurement {expected_measurement!r}, '
                f'got {envelope.measurement!r}'
            )
    if expected_payload_schema is not None:
        if type(expected_payload_schema) is not str or envelope.payload_schema != expected_payload_schema:
            raise _refuse(
                f'read_regression_envelope: expected payload_schema {expected_payload_schema!r}, '
                f'got {envelope.payload_schema!r}'
            )
    return envelope


def human_summary_header(envelope: Any) -> str:
    """Human-readable regression limitation block for CLI reports (validates envelope first)."""
    env = validate_regression_envelope(envelope)
    lines = [
        f'regression fixture: {env.fixture} (profile: {env.profile}, measurement: {env.measurement})',
        f'input revision: april ({env.input_revision})',
        f'engine mechanics revisions: base={env.base_mechanics_revision} head={env.head_mechanics_revision}',
        f'purpose: {env.purpose}',
        f'qualification: {env.qualification}',
        f'measurement scope: {env.measurement_scope}',
    ]
    if env.payload_schema == 'pokezero.table_gate.receipt.v1':
        lines.append(
            'receipt verification note: envelope validates receipt form and regression scope; '
            'truth revalidation requires table_gate_job.check_receipt(receipt, manifest, files)'
        )
    elif env.payload_schema == 'pokezero.table_gate.v1':
        lines.append('diagnostic note: pokezero.table_gate.v1 payload is diagnostic only, never a qualifying verdict')
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ per-tree mechanics revision

def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(
        GIT_CONFIG_NOSYSTEM='1',
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_NO_REPLACE_OBJECTS='1',
        GIT_TERMINAL_PROMPT='0',
        LC_ALL='C',
    )
    return env


def _extract_const_str_from_python(source_text: str, name: str) -> str | None:
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    if isinstance(node.value, ast.Constant) and type(node.value.value) is str:
                        return node.value.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                if isinstance(node.value, ast.Constant) and type(node.value.value) is str:
                    return node.value.value
    return None


def _extract_champion_showdown_revision(source_text: str) -> str | None:
    const = _extract_const_str_from_python(source_text, 'CHAMPION_SHOWDOWN_REVISION')
    if _is_hex(const, 40):
        return const
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == 'showdown_revision':
            if isinstance(node.value, ast.Constant) and _is_hex(node.value.value, 40):
                return node.value.value
    return None


def tree_mechanics_revision(repo: Any, commit: Any) -> str:
    """Read a commit's engine mechanics revision from the git object database without executing its code.

    Reads ``gpu_engine/mechanics_pin.py::ENGINE_MECHANICS_REVISION`` when present; on pre-pin commits
    where ``gpu_engine/mechanics_pin.py`` does not exist, reads the champion contract's Showdown
    revision from ``src/pokezero/live_protocol_actor.py``.
    """
    if type(repo) is not str and not isinstance(repo, Path):
        raise _refuse(f'tree_mechanics_revision: expected str or Path repo, got {type(repo).__name__}')
    if not _is_hex(commit, 40):
        raise _refuse(f'tree_mechanics_revision: expected 40-hex commit, got {commit!r}')
    env = _git_env()
    p = subprocess.run(
        ['git', '-C', str(repo), *_GIT_OVERRIDES, 'show', f'{commit}:gpu_engine/mechanics_pin.py'],
        capture_output=True, text=True, env=env,
    )
    if p.returncode == 0:
        rev = _extract_const_str_from_python(p.stdout, 'ENGINE_MECHANICS_REVISION')
        if not _is_hex(rev, 40):
            raise _refuse(f'tree_mechanics_revision: malformed ENGINE_MECHANICS_REVISION in {commit}')
        return rev
    p2 = subprocess.run(
        ['git', '-C', str(repo), *_GIT_OVERRIDES, 'show', f'{commit}:src/pokezero/live_protocol_actor.py'],
        capture_output=True, text=True, env=env,
    )
    if p2.returncode == 0:
        rev = _extract_champion_showdown_revision(p2.stdout)
        if _is_hex(rev, 40):
            return rev
    raise _refuse(
        f'tree_mechanics_revision: commit {commit} carries neither gpu_engine/mechanics_pin.py '
        'nor a readable champion showdown_revision'
    )


# ------------------------------------------------------------------------------------------------ simulator verification

def _sha_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise _refuse(f'simulator input is missing or not a regular file: {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_paths(root: Path, rels: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    found: list[str] = []
    for rel in rels:
        target = root / rel
        if target.is_symlink():
            raise _refuse(f'simulator root contains symbolic link at {rel}')
        if target.is_dir():
            for p in sorted(target.rglob('*')):
                if p.is_symlink():
                    raise _refuse(f'simulator root contains symbolic link at {p.relative_to(root)}')
                if p.is_file():
                    found.append(p.relative_to(root).as_posix())
        elif target.is_file():
            found.append(target.relative_to(root).as_posix())
        else:
            raise _refuse(f'simulator root missing required input: {rel}')
    for rel in sorted(set(found)):
        data = (root / rel).read_bytes()
        h.update(rel.encode('utf-8') + b'\0' + str(len(data)).encode('ascii') + b'\0')
        h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


def _read_git_head_pure(root: Path) -> str:
    dot_git = root / '.git'
    if dot_git.is_file():
        line = dot_git.read_text(encoding='utf-8').strip()
        if not line.startswith('gitdir:'):
            raise _refuse(f'simulator root {root}: malformed .git file')
        gdir = Path(line[len('gitdir:'):].strip())
        if not gdir.is_absolute():
            gdir = (root / gdir).resolve()
    elif dot_git.is_dir():
        gdir = dot_git
    else:
        raise _refuse(f'simulator root {root} is not a git checkout (missing .git)')
    head_file = gdir / 'HEAD'
    if not head_file.is_file():
        raise _refuse(f'simulator root {root}: missing .git/HEAD')
    # A worktree's gitdir holds its own HEAD; its branches and packed refs live in the common git dir it names.
    common = gdir
    commondir_file = gdir / 'commondir'
    if commondir_file.is_file():
        named = Path(commondir_file.read_text(encoding='utf-8').strip())
        common = named if named.is_absolute() else (gdir / named).resolve()
        if not common.is_dir():
            raise _refuse(f'simulator root {root}: worktree common git dir {common} is missing')
    head_text = head_file.read_text(encoding='utf-8').strip()
    if head_text.startswith('ref:'):
        ref = head_text[len('ref:'):].strip()
        for base in dict.fromkeys((gdir, common)):
            ref_file = base / ref
            if ref_file.is_file():
                return ref_file.read_text(encoding='utf-8').strip()
        packed = common / 'packed-refs'
        if packed.is_file():
            for line in packed.read_text(encoding='utf-8').splitlines():
                if line and not line.startswith('#') and not line.startswith('^'):
                    parts = line.split(' ', 1)
                    if len(parts) == 2 and parts[1].strip() == ref:
                        return parts[0].strip()
        raise _refuse(f'simulator root {root}: cannot resolve git ref {ref!r}')
    return head_text


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def verify_april_simulator_root(root: Any) -> dict[str, str]:
    """Verify the actual resolved April Showdown checkout (never trusting a caller label).

    Checks:
    1. Resolved checkout exists, is a git top-level checkout, and HEAD is exactly APRIL_SHOWDOWN_COMMIT.
    2. When ``git`` is present, checks clean ``git status --porcelain --untracked-files=all`` on all
       relevant source paths and verifies every tracked blob on disk against ``git ls-tree`` (catching
       even ``assume-unchanged`` / ``skip-worktree`` edits).
    3. Independently hashes all relevant source and built ``dist/`` files on disk (refusing symlinks,
       extra/substituted files, or modified bytes) against prescribed April literals.
    4. Runs the executed-generator digest probe in Node and verifies ``executed_sha256``.
    """
    if type(root) is not str and not isinstance(root, Path):
        raise _refuse(f'verify_april_simulator_root: expected str or Path, got {type(root).__name__}')
    if type(root) is str and not root.strip():
        raise _refuse('verify_april_simulator_root: blank simulator root')
    path = Path(root).resolve()
    if not path.is_dir():
        raise _refuse(f'verify_april_simulator_root: {path} is not a directory')

    head_pure = _read_git_head_pure(path)
    if head_pure != APRIL_SHOWDOWN_COMMIT:
        raise _refuse(
            f'verify_april_simulator_root: checkout HEAD is {head_pure!r}, expected registered April commit '
            f'{APRIL_SHOWDOWN_COMMIT}'
        )

    git_bin = shutil.which('git')
    if git_bin is not None:
        env = _git_env()
        top_p = subprocess.run(
            [git_bin, '-C', str(path), *_GIT_OVERRIDES, 'rev-parse', '--show-toplevel'],
            capture_output=True, text=True, env=env,
        )
        if top_p.returncode != 0 or Path(top_p.stdout.strip()).resolve() != path:
            raise _refuse(f'verify_april_simulator_root: {path} is not the top of a git checkout')
        head_p = subprocess.run(
            [git_bin, '-C', str(path), *_GIT_OVERRIDES, 'rev-parse', '--verify', '--quiet', 'HEAD^{commit}'],
            capture_output=True, text=True, env=env,
        )
        if head_p.returncode != 0 or head_p.stdout.strip() != APRIL_SHOWDOWN_COMMIT:
            raise _refuse(
                f'verify_april_simulator_root: git HEAD is {head_p.stdout.strip()!r}, expected '
                f'{APRIL_SHOWDOWN_COMMIT}'
            )
        st_p = subprocess.run(
            [git_bin, '-C', str(path), *_GIT_OVERRIDES, 'status', '--porcelain', '--untracked-files=all',
             '--', *_SIMULATOR_SOURCE_PATHS],
            capture_output=True, text=True, env=env,
        )
        if st_p.returncode != 0 or st_p.stdout.strip():
            raise _refuse(
                f'verify_april_simulator_root: dirty or untracked relevant files in {path}: '
                f'{st_p.stdout.strip()[:300]}'
            )
        ls_p = subprocess.run(
            [git_bin, '-C', str(path), *_GIT_OVERRIDES, 'ls-tree', '-r', '-z', '--full-tree',
             APRIL_SHOWDOWN_COMMIT, '--', *_SIMULATOR_SOURCE_PATHS],
            capture_output=True, env=env,
        )
        if ls_p.returncode != 0:
            raise _refuse(f'verify_april_simulator_root: git ls-tree failed on {path}')
        for rec in ls_p.stdout.decode('utf-8', 'surrogateescape').split('\0'):
            if not rec:
                continue
            meta, rel = rec.split('\t', 1)
            mode, kind, oid = meta.split(' ')
            if kind != 'blob' or mode not in ('100644', '100755'):
                raise _refuse(f'verify_april_simulator_root: unexpected tree entry {rel} ({mode} {kind})')
            full = path / rel
            if full.is_symlink() or not full.is_file():
                raise _refuse(f'verify_april_simulator_root: missing or symlinked tracked file {rel}')
            if _git_blob_sha1(full.read_bytes()) != oid:
                raise _refuse(
                    f'verify_april_simulator_root: tracked file {rel} bytes differ from April commit blob {oid}'
                )

    for rel, expected_sha in _PRESCRIBED_SIMULATOR_FILES:
        actual_sha = _sha_file(path / rel)
        if actual_sha != expected_sha:
            raise _refuse(
                f'verify_april_simulator_root: {rel} sha256 {actual_sha} != registered April {expected_sha}'
            )

    source_tree_sha = _sha_paths(path, _SIMULATOR_SOURCE_PATHS)
    if source_tree_sha != _PRESCRIBED_SIMULATOR_SOURCE_TREE_SHA256:
        raise _refuse(
            f'verify_april_simulator_root: relevant source tree sha256 {source_tree_sha} != registered '
            f'{_PRESCRIBED_SIMULATOR_SOURCE_TREE_SHA256}'
        )
    dist_tree_sha = _sha_paths(path, _SIMULATOR_DIST_PATHS)
    if dist_tree_sha != _PRESCRIBED_SIMULATOR_DIST_TREE_SHA256:
        raise _refuse(
            f'verify_april_simulator_root: relevant dist tree sha256 {dist_tree_sha} != registered '
            f'{_PRESCRIBED_SIMULATOR_DIST_TREE_SHA256}'
        )

    node_bin = os.environ.get('NODE') or shutil.which('node')
    if not node_bin:
        raise _refuse('verify_april_simulator_root: node executable not found on PATH')
    from pokezero.search_tables import EXECUTED_DIGEST_SCRIPT
    ex_p = subprocess.run(
        [node_bin, '-e', EXECUTED_DIGEST_SCRIPT, str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if ex_p.returncode != 0:
        raise _refuse(f'verify_april_simulator_root: executed-build probe failed: {ex_p.stderr[-400:]}')
    try:
        executed_sha = json.loads(ex_p.stdout.strip())
    except ValueError as exc:
        raise _refuse(f'verify_april_simulator_root: malformed executed-build probe output ({exc})') from exc
    if executed_sha != _PRESCRIBED_SIMULATOR_EXECUTED_SHA256:
        raise _refuse(
            f'verify_april_simulator_root: executed generator sha256 {executed_sha} != registered '
            f'{_PRESCRIBED_SIMULATOR_EXECUTED_SHA256}'
        )
    return dict(
        root=str(path),
        commit=APRIL_SHOWDOWN_COMMIT,
        source_tree_sha256=source_tree_sha,
        dist_tree_sha256=dist_tree_sha,
        executed_sha256=executed_sha,
    )


# ------------------------------------------------------------------------------------------------ content measurement

def _plain(val: Any) -> Any:
    if _is_dataclass(val):
        return {f.name: _plain(getattr(val, f.name)) for f in _dataclass_fields(val)}
    if type(val) is dict or type(val) is MappingProxyType:
        return {str(k): _plain(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if type(val) is tuple or type(val) is list:
        return [_plain(x) for x in val]
    if any(type(val) is t for t in (str, int, float, bool)) or val is None:
        return val
    raise _refuse(f'unsupported value type in content digest: {type(val).__name__}')


def pool_content_sha256(pool: Any) -> str:
    """Stable semantic content digest of a ConstructorPool (arrays + semantic metadata, no volatile build fields)."""
    import numpy as np
    from gpu_engine import source_provenance
    try:
        source_provenance._pool(pool, rehash=True)
    except Exception as exc:
        raise _refuse(f'pool_content_sha256: invalid constructor pool ({exc})') from exc
    h = hashlib.sha256()
    for name in sorted(pool.arrays):
        a = np.ascontiguousarray(pool.arrays[name])
        h.update(f'array|{name}|{a.shape}|{a.dtype.str}|'.encode('utf-8'))
        h.update(a.tobytes())
    meta = pool.metadata()
    if type(meta) is not dict:
        raise _refuse('pool_content_sha256: pool metadata must be a dict')
    missing = [k for k in _SEMANTIC_POOL_META_KEYS if k not in meta]
    if missing:
        raise _refuse(f'pool_content_sha256: missing semantic metadata keys {missing}')
    semantic = {k: meta[k] for k in _SEMANTIC_POOL_META_KEYS}
    h.update(b'metadata|' + _cjson(semantic).encode('utf-8'))
    return h.hexdigest()


def source_content_sha256(source: Any) -> str:
    """Recompute the full semantic content digest of a Gen3RandbatSource (catches stale caches)."""
    from pokezero.generator_weights import source_manifest
    from pokezero.randbat import Gen3RandbatSource
    if type(source) is not Gen3RandbatSource:
        raise _refuse(f'source_content_sha256: expected exact Gen3RandbatSource, got {type(source).__name__}')
    try:
        manifest = source_manifest(source)
        move_meta = _plain(source.move_metadata)
        species_meta = _plain(source.species_metadata)
    except Exception as exc:
        raise _refuse(f'source_content_sha256: malformed source ({exc})') from exc
    return _sha_json(dict(source_manifest=manifest, move_metadata=move_meta, species_metadata=species_meta))


def dex_content_sha256(dex: Any) -> str:
    """Recompute the full semantic content digest of a ShowdownDex (catches stale _DEX_CACHE)."""
    from pokezero.dex import ShowdownDex
    if type(dex) is not ShowdownDex:
        raise _refuse(f'dex_content_sha256: expected exact ShowdownDex, got {type(dex).__name__}')
    try:
        return _sha_json(dict(
            moves=_plain(dex.moves),
            species=_plain(dex.species),
            type_chart=_plain(dex.type_chart),
        ))
    except Exception as exc:
        raise _refuse(f'dex_content_sha256: malformed dex ({exc})') from exc


def vocabulary_content_sha256(vocabulary: Any) -> str:
    """Recompute the ordered content digest of a CategoryVocabulary (tokens, oov_buckets, aliases)."""
    from pokezero.category_vocab import CategoryVocabulary
    if type(vocabulary) is not CategoryVocabulary:
        raise _refuse(
            f'vocabulary_content_sha256: expected exact CategoryVocabulary, got {type(vocabulary).__name__}'
        )
    if type(vocabulary.oov_buckets) is not int:
        raise _refuse('vocabulary_content_sha256: oov_buckets must be exact int')
    tokens = list(vocabulary.tokens)
    if not all(type(t) is str for t in tokens):
        raise _refuse('vocabulary_content_sha256: tokens must all be exact str')
    aliases = {k: vocabulary.aliases[k] for k in sorted(vocabulary.aliases)}
    if not all(type(k) is str and type(v) is str for k, v in aliases.items()):
        raise _refuse('vocabulary_content_sha256: aliases must map exact str to exact str')
    return _sha_json(dict(tokens=tokens, oov_buckets=vocabulary.oov_buckets, aliases=aliases))


def contract_identity_sha256(contract: Any) -> str:
    """Recompute the identity + effective encoder masks digest of an exact ActorContract."""
    from pokezero.live_protocol_actor import ActorContract
    if type(contract) is not ActorContract:
        raise _refuse(f'contract_identity_sha256: expected exact ActorContract, got {type(contract).__name__}')
    try:
        ActorContract.require_set_source_fields(contract)
        ident = ActorContract.identity(contract)
        masks = ActorContract.encoder_masks(contract)
    except Exception as exc:
        raise _refuse(f'contract_identity_sha256: invalid ActorContract ({exc})') from exc
    if type(masks) is not dict or not masks:
        raise _refuse('contract_identity_sha256: malformed encoder_masks')
    for k, v in masks.items():
        if type(k) is not str:
            raise _refuse(f'contract_identity_sha256: malformed encoder_masks entry {k!r}')
        if k == 'switch_legality':
            if type(v) is not str or v not in ('execution', 'request'):
                raise _refuse(f'contract_identity_sha256: malformed encoder_masks entry {k!r}')
        else:
            want_t = int if (k == 'transition_token_budget' or k == 'set_posterior_law') else bool
            if type(v) is not want_t:
                raise _refuse(f'contract_identity_sha256: malformed encoder_masks entry {k!r}')
    from .request_view import instance_switch_legality
    _missing = object()
    contract_sl = instance_switch_legality(contract, default=_missing)
    if contract_sl is _missing:
        raise _refuse('contract_identity_sha256: contract is missing switch_legality on the instance')
    contract_mech = object.__getattribute__(contract, 'mechanics_revision')
    if contract_mech is not None:
        raw_sl = masks.get('switch_legality')
        if type(contract_sl) is not str or contract_sl != 'request' or type(raw_sl) is not str or raw_sl != 'request':
            raise _refuse("contract_identity_sha256: December contract must emit switch_legality='request'")
    else:
        if type(contract_sl) is not str or contract_sl != 'execution' or 'switch_legality' in masks:
            raise _refuse('contract_identity_sha256: April contract must omit switch_legality')
    self_moves = object.__getattribute__(contract, 'self_moves')
    law = object.__getattribute__(contract, 'set_posterior_law')
    if type(self_moves) is not bool or type(law) is not int:
        raise _refuse('contract_identity_sha256: self_moves must be bool and set_posterior_law must be int')
    return _sha_json(dict(
        identity=ident,
        encoder_masks={k: masks[k] for k in sorted(masks)},
        self_moves=self_moves,
        set_posterior_law=law,
    ))


def calc_config_sha256(config: Any, *, set_posterior_law: int = 3) -> str:
    """Recompute the calculator configuration digest (model config + rung + law + normalisation)."""
    from pokezero import v5_calc, v5_calc_model as cm
    from pokezero.v5_model import V5ModelConfig
    if type(config) is not V5ModelConfig:
        raise _refuse(f'calc_config_sha256: expected exact V5ModelConfig, got {type(config).__name__}')
    if type(set_posterior_law) is not int:
        raise _refuse('calc_config_sha256: set_posterior_law must be exact int')
    return _sha_json(dict(
        model_config=config.metadata(),
        rung=dict(cm.RUNG_DEFAULT),
        set_posterior_law=set_posterior_law,
        normalisation_sha256=v5_calc.normalisation_sha256(),
    ))


def catalog_binding_sha256(catalog: Any) -> str:
    """Recompute the raw bytes digest of an encoder catalog's binding array."""
    import jax
    import numpy as np
    binding = getattr(catalog, 'binding', None)
    if binding is None:
        raise _refuse('catalog_binding_sha256: catalog has no binding')
    arr = np.ascontiguousarray(jax.device_get(binding))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _discrete_tree_digest(tree: Any) -> str:
    from gpu_engine import table_gate
    return table_gate._digest(tree)


def _exact_tree_digest(tree: Any) -> str:
    """Full leaf-by-leaf digest covering path, shape, dtype, AND raw bytes of every array leaf
    (including float leaves) for in-process admission re-measurement."""
    import jax
    import numpy as np
    h = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        key = jax.tree_util.keystr(path)
        arr = np.array(jax.device_get(leaf), order='C', copy=True)
        h.update(f'{key}|{arr.shape}|{arr.dtype.str}|'.encode('utf-8'))
        h.update(arr.tobytes())
    return h.hexdigest()


def _recompute_k1_payload_sha256(k1: Any) -> str:
    if type(k1) is not dict:
        raise _refuse(f'K1 payload must be dict, got {type(k1).__name__}')
    without = {k: v for k, v in k1.items() if k != 'sha256'}
    return _sha_json(without)


def verify_pre_guard_input_digests(digests: Any, *, profile_name: Any = PROFILE_TABLES) -> dict[str, Any]:
    """Verify the measured April input digests reported by a narrowly scoped pre-guard base child
    against the independently prescribed ``RegressionProfile`` literals."""
    profile = get_regression_profile(profile_name)
    if type(digests) is not dict:
        raise _refuse(f'verify_pre_guard_input_digests: expected dict, got {type(digests).__name__}')
    required = {
        'source_hash': profile.source_hash,
        'source_content_sha256': profile.source_content_sha256,
        'dex_content_sha256': profile.dex_content_sha256,
        'vocabulary_content_sha256': profile.vocabulary_content_sha256,
        'vocabulary_size': profile.vocabulary_size,
        'contract_identity_sha256': profile.contract_identity_sha256,
        'pool_content_sha256': profile.pool_content_sha256,
        'k1_prior_sha256': profile.k1_prior_sha256,
        'k1_tables_sha256': profile.k1_tables_sha256,
        'calc_config_sha256': profile.calc_config_sha256,
    }
    if set(digests) != set(required):
        missing = sorted(set(required) - set(digests))
        extra = sorted(set(digests) - set(required))
        raise _refuse(f'pre-guard input digests key mismatch (missing={missing}, extra={extra})')
    for key, want in required.items():
        got = digests[key]
        if type(got) is not type(want) or got != want:
            raise _refuse(f'pre-guard input {key}: measured {got!r} != registered April literal {want!r}')
    return dict(required)


# ------------------------------------------------------------------------------------------------ opaque handles

_STORE_LOCK = threading.RLock()
_WORLD_STORE: dict[int, tuple[weakref.ref, '_WorldState']] = {}
_PREPARED_STORE: dict[int, tuple[weakref.ref, '_PreparedState']] = {}
_CONSTRUCT_TOKEN = object()


def _engine_replay_revision() -> str:
    """The revision of the battle these tables replay: the current engine's (``pokezero.replay_rules.engine_rules``).
    Never returns None on a guarded tree."""
    from pokezero.replay_rules import engine_rules
    revision = engine_rules().revision
    if type(revision) is not str or len(revision) != 40:
        raise _refuse(f'ENGINE_REPLAY_REVISION: expected 40-char hex revision, got {revision!r}')
    return revision


def _replay_revision() -> str:
    """The replayed battle's revision a world states: the current engine's."""
    return _engine_replay_revision()


def _compile_fixture_catalog(source: Any, dex: Any, vocabulary: Any, contract: Any) -> Any:
    """Every fixture catalog: the April inputs, compiled unconditionally for the battle these tables replay
    (``simulator_revision`` = ``ENGINE_REPLAY_REVISION``)."""
    from gpu_engine import public_belief, v4_encoder
    return v4_encoder.compile_encoder(
        public_belief.compile_source(source),
        dex,
        vocabulary,
        simulator_revision=_engine_replay_revision(),
        checkpoint_sha256=contract.checkpoint_sha256,
        feature_masks=contract.encoder_masks(),
    )


def __getattr__(name: str) -> Any:
    # ENGINE_REPLAY_REVISION: the revision of the battle these tables replay: the current engine's. Read on access, so
    # importing this module stays stdlib-only.
    if name == 'ENGINE_REPLAY_REVISION':
        return _engine_replay_revision()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


class _WorldState:
    __slots__ = (
        'profile', 'root', 'temporary', 'pool', 'metadata', 'source', 'dex', 'vocabulary',
        'contract', 'catalog', 'catalog_binding_sha256', 'indices', 'initial', 'design',
        'input_revision', 'replay_revision',
    )

    def __init__(self, *, profile, root, temporary, pool, metadata, source, dex, vocabulary,
                 contract, catalog, catalog_binding_sha256, indices, initial, design,
                 input_revision, replay_revision):
        self.profile = profile
        self.root = root
        self.temporary = temporary
        self.pool = pool
        self.metadata = metadata
        self.source = source
        self.dex = dex
        self.vocabulary = vocabulary
        self.contract = contract
        self.catalog = catalog
        self.catalog_binding_sha256 = catalog_binding_sha256
        self.indices = indices
        self.initial = initial
        self.design = design
        self.input_revision = input_revision
        self.replay_revision = replay_revision


class _PreparedState:
    __slots__ = ('world', 'profile', 'engine_tables', 'observation_tables', 'engine_exact_sha256', 'observation_exact_sha256')

    def __init__(self, *, world, profile, engine_tables, observation_tables, engine_exact_sha256, observation_exact_sha256):
        self.world = world
        self.profile = profile
        self.engine_tables = engine_tables
        self.observation_tables = observation_tables
        self.engine_exact_sha256 = engine_exact_sha256
        self.observation_exact_sha256 = observation_exact_sha256


def _lookup_world(handle: Any) -> _WorldState:
    if type(handle) is not RegressionFixtureWorld:
        raise _refuse(f'RegressionFixtureWorld: expected exact RegressionFixtureWorld, got {type(handle).__name__}')
    key = id(handle)
    with _STORE_LOCK:
        entry = _WORLD_STORE.get(key)
    if entry is None:
        raise _refuse('RegressionFixtureWorld: unregistered handle')
    ref, state = entry
    if ref() is not handle:
        raise _refuse('RegressionFixtureWorld: stale handle identity')
    return state


def _lookup_prepared(handle: Any) -> _PreparedState:
    if type(handle) is not RegressionPrepared:
        raise _refuse(f'RegressionPrepared: expected exact RegressionPrepared, got {type(handle).__name__}')
    key = id(handle)
    with _STORE_LOCK:
        entry = _PREPARED_STORE.get(key)
    if entry is None:
        raise _refuse('RegressionPrepared: unregistered handle')
    ref, state = entry
    if ref() is not handle:
        raise _refuse('RegressionPrepared: stale handle identity')
    return state


def _remeasure_world_state(state: _WorldState) -> None:
    """Re-measure every mutable/cached input of a live RegressionFixtureWorld against its prescribed profile."""
    import numpy as np
    profile = validate_regression_profile(state.profile)
    if pool_content_sha256(state.pool) != profile.pool_content_sha256:
        raise _refuse('RegressionFixtureWorld: re-measured pool content differs from registered April profile')
    if state.source.metadata.source_hash != profile.source_hash:
        raise _refuse('RegressionFixtureWorld: source_hash differs from registered April profile')
    if source_content_sha256(state.source) != profile.source_content_sha256:
        raise _refuse('RegressionFixtureWorld: re-measured source content differs from registered April profile')
    if dex_content_sha256(state.dex) != profile.dex_content_sha256:
        raise _refuse('RegressionFixtureWorld: re-measured dex content differs from registered April profile')
    if state.vocabulary.size != profile.vocabulary_size:
        raise _refuse('RegressionFixtureWorld: vocabulary size differs from registered April profile')
    if vocabulary_content_sha256(state.vocabulary) != profile.vocabulary_content_sha256:
        raise _refuse('RegressionFixtureWorld: re-measured vocabulary content differs from registered April profile')
    if contract_identity_sha256(state.contract) != profile.contract_identity_sha256:
        raise _refuse('RegressionFixtureWorld: re-measured contract/masks differ from registered April profile')
    if getattr(getattr(state.catalog, 'source', None), 'source_hash', None) != profile.source_hash:
        raise _refuse('RegressionFixtureWorld: catalog source_hash differs from registered April profile')
    if catalog_binding_sha256(state.catalog) != state.catalog_binding_sha256:
        raise _refuse('RegressionFixtureWorld: catalog binding was mutated after construction')
    if state.input_revision != APRIL_SHOWDOWN_COMMIT or state.contract.showdown_revision != APRIL_SHOWDOWN_COMMIT:
        raise _refuse('RegressionFixtureWorld: its inputs are not the April simulator revision')
    if state.replay_revision != _replay_revision():
        raise _refuse('RegressionFixtureWorld: its replayed battle is not the current engine\'s')
    indices_list = [int(x) for x in np.asarray(state.indices).ravel().tolist()]
    if _sha_json(indices_list) != profile.chosen_teams_sha256:
        raise _refuse('RegressionFixtureWorld: re-measured chosen team indices differ from registered April profile')
    if _discrete_tree_digest(state.initial) != profile.initial_state_sha256:
        raise _refuse('RegressionFixtureWorld: re-measured initial state differs from registered April profile')


class RegressionFixtureWorld:
    """Opaque handle to a verified registered April regression fixture world.

    Not a tuple, not iterable, holds no instance dict, carries no operational authority, and is
    refused by exact type at every GPU-engine entry point (``FixtureWorldNotAdmitted``).
    """

    __slots__ = ('__weakref__',)

    def __new__(cls, *args: Any, **kwargs: Any) -> 'RegressionFixtureWorld':
        raise _refuse(
            'RegressionFixtureWorld: construct only via build_regression_fixture_world(profile_name, simulator_root=...)'
        )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError('RegressionFixtureWorld is an opaque handle and cannot be re-initialised')

    @property
    def fixture(self) -> str:
        state = _lookup_world(self)
        _remeasure_world_state(state)
        return state.profile.fixture

    @property
    def profile(self) -> RegressionProfile:
        state = _lookup_world(self)
        _remeasure_world_state(state)
        return state.profile

    def identity(self) -> dict[str, Any]:
        state = _lookup_world(self)
        _remeasure_world_state(state)
        return dict(
            fixture=state.profile.fixture,
            profile=state.profile.name,
            profile_sha256=RegressionProfile.sha256.fget(state.profile),
            input_revision=APRIL_SHOWDOWN_COMMIT,
            purpose=REGRESSION_PURPOSE,
            qualification=REGRESSION_QUALIFICATION,
        )

    def close(self) -> None:
        state = _lookup_world(self)
        if state.temporary is not None:
            state.temporary.cleanup()
            state.temporary = None

    def __copy__(self) -> Any:
        raise _refuse('RegressionFixtureWorld: copying is refused')

    def __deepcopy__(self, memo: Any) -> Any:
        raise _refuse('RegressionFixtureWorld: deepcopy is refused')

    def __reduce__(self) -> Any:
        raise _refuse('RegressionFixtureWorld: serialization is refused')

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise _refuse('RegressionFixtureWorld: serialization is refused')

    def __repr__(self) -> str:
        state = _lookup_world(self)
        _remeasure_world_state(state)
        return f'RegressionFixtureWorld(fixture={state.profile.fixture!r}, profile={state.profile.name!r})'

    def __eq__(self, other: Any) -> bool:
        a = _lookup_world(self)
        _remeasure_world_state(a)
        if type(other) is not RegressionFixtureWorld:
            if any(base is RegressionFixtureWorld for base in type(other).__mro__):
                raise _refuse('RegressionFixtureWorld: subclass comparison is refused')
            return False
        b = _lookup_world(other)
        _remeasure_world_state(b)
        return RegressionProfile.__eq__(a.profile, b.profile)

    def __ne__(self, other: Any) -> bool:
        return not RegressionFixtureWorld.__eq__(self, other)

    def __hash__(self) -> int:
        state = _lookup_world(self)
        _remeasure_world_state(state)
        return hash((state.profile.fixture, state.profile.name, RegressionProfile.sha256.fget(state.profile)))


class RegressionPrepared:
    """Opaque gate-only prepared table handle for the registered April regression fixture.

    NOT ``v5_device_backend.Prepared``, NOT a subclass of ``Prepared``, NOT a tuple, and issues
    NO production runtime source binding, declaration, actor-bank admission, or resumable
    certificate. Refused by exact type at every GPU-engine entry point (``FixtureWorldNotAdmitted``).
    Only the table gate may unwrap its tables via ``unwrap_regression_tables(prepared)`` for its
    own local compiled comparison programs.
    """

    __slots__ = ('__weakref__',)

    def __new__(cls, *args: Any, **kwargs: Any) -> 'RegressionPrepared':
        raise _refuse('RegressionPrepared: construct only via prepare_regression_fixture(world)')

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError('RegressionPrepared is an opaque handle and cannot be re-initialised')

    @property
    def fixture(self) -> str:
        state = _validate_prepared_state(self)
        return state.profile.fixture

    @property
    def profile(self) -> RegressionProfile:
        state = _validate_prepared_state(self)
        return state.profile

    def identity(self) -> dict[str, Any]:
        state = _validate_prepared_state(self)
        return dict(
            fixture=state.profile.fixture,
            profile=state.profile.name,
            profile_sha256=RegressionProfile.sha256.fget(state.profile),
            input_revision=APRIL_SHOWDOWN_COMMIT,
            purpose=REGRESSION_PURPOSE,
            qualification=REGRESSION_QUALIFICATION,
            engine_tables_exact_sha256=state.engine_exact_sha256,
            observation_tables_exact_sha256=state.observation_exact_sha256,
        )

    def __copy__(self) -> Any:
        raise _refuse('RegressionPrepared: copying is refused')

    def __deepcopy__(self, memo: Any) -> Any:
        raise _refuse('RegressionPrepared: deepcopy is refused')

    def __reduce__(self) -> Any:
        raise _refuse('RegressionPrepared: serialization is refused')

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise _refuse('RegressionPrepared: serialization is refused')

    def __repr__(self) -> str:
        state = _validate_prepared_state(self)
        return f'RegressionPrepared(fixture={state.profile.fixture!r}, profile={state.profile.name!r})'

    def __eq__(self, other: Any) -> bool:
        a = _validate_prepared_state(self)
        if type(other) is not RegressionPrepared:
            if any(base is RegressionPrepared for base in type(other).__mro__):
                raise _refuse('RegressionPrepared: subclass comparison is refused')
            return False
        b = _validate_prepared_state(other)
        return (
            RegressionProfile.__eq__(a.profile, b.profile)
            and a.engine_exact_sha256 == b.engine_exact_sha256
            and a.observation_exact_sha256 == b.observation_exact_sha256
        )

    def __ne__(self, other: Any) -> bool:
        return not RegressionPrepared.__eq__(self, other)

    def __hash__(self) -> int:
        state = _validate_prepared_state(self)
        return hash((
            state.profile.fixture,
            state.profile.name,
            state.engine_exact_sha256,
            state.observation_exact_sha256,
        ))


def _check_observation_switch_legality(observation_tables: Any, *, contract: Any, catalog: Any, context: str) -> str:
    """Independently verify ``observation_tables.features.switch_legality`` against the contract and
    catalog (not covered by leaf-only ``_exact_tree_digest`` because ``switch_legality`` is pytree aux_data).
    Requires the field on each current-schema instance (never falling back to a class default)."""
    from .request_view import instance_switch_legality

    _missing = object()
    contract_mech = object.__getattribute__(contract, 'mechanics_revision')
    expected = 'request' if contract_mech is not None else 'execution'
    contract_sl = instance_switch_legality(contract, default=_missing)
    if contract_sl is _missing:
        raise _refuse(f'{context}: contract is missing switch_legality on the instance')
    if type(contract_sl) is not str or contract_sl != expected:
        raise _refuse(
            f'{context}: contract switch_legality={contract_sl!r} ({type(contract_sl).__name__}) '
            f'disagrees with expected exact str {expected!r}'
        )
    cat_masks = getattr(catalog, 'masks', None)
    cat_sl = instance_switch_legality(cat_masks, default=_missing)
    if cat_sl is _missing:
        raise _refuse(f'{context}: catalog.masks is missing switch_legality on the instance')
    if type(cat_sl) is not str or cat_sl != expected:
        raise _refuse(
            f'{context}: catalog.masks.switch_legality={cat_sl!r} ({type(cat_sl).__name__}) '
            f'disagrees with expected exact str {expected!r}'
        )
    features = getattr(observation_tables, 'features', None)
    obs_sl = instance_switch_legality(features, default=_missing)
    if obs_sl is _missing:
        raise _refuse(f'{context}: observation_tables.features is missing switch_legality on the instance')
    if type(obs_sl) is not str or obs_sl != expected:
        raise _refuse(
            f'{context}: observation_tables.features.switch_legality={obs_sl!r} ({type(obs_sl).__name__}) '
            f'disagrees with expected exact str {expected!r}'
        )
    return obs_sl


def _validate_prepared_state(prepared: Any) -> _PreparedState:
    state = _lookup_prepared(prepared)
    wstate = _lookup_world(state.world)
    _remeasure_world_state(wstate)
    profile = validate_regression_profile(state.profile)
    if not RegressionProfile.__eq__(profile, wstate.profile):
        raise _refuse('RegressionPrepared: profile disagrees with underlying RegressionFixtureWorld')
    _check_observation_switch_legality(
        state.observation_tables,
        contract=wstate.contract,
        catalog=wstate.catalog,
        context='RegressionPrepared remeasurement',
    )
    if _exact_tree_digest(state.engine_tables) != state.engine_exact_sha256:
        raise _refuse('RegressionPrepared: engine_tables numerical contents were mutated after preparation')
    if _exact_tree_digest(state.observation_tables) != state.observation_exact_sha256:
        raise _refuse('RegressionPrepared: observation_tables numerical contents were mutated after preparation')
    return state


# ------------------------------------------------------------------------------------------------ gate-only builders

def build_regression_fixture_world(profile_name: Any, *, simulator_root: Any) -> RegressionFixtureWorld:
    """Build a verified ``RegressionFixtureWorld`` by registered profile name only.

    Accepts NO caller-supplied seeds, team counts, arrays, contracts, or profile overrides.
    Verifies the resolved April simulator root and every loaded/built input against independently
    prescribed literals.
    """
    profile = get_regression_profile(profile_name)
    sim = verify_april_simulator_root(simulator_root)
    root = sim['root']

    import numpy as np
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.randbat_vocab import gen3_category_vocabulary
    from gpu_engine import gender, public_belief, source_provenance, team_pool, transition, v4_encoder
    from gpu_engine import engine_device_observation as encoder

    temporary = tempfile.TemporaryDirectory(prefix='table-gate-fixture-')
    try:
        folder = Path(temporary.name)
        node_bin = os.environ.get('NODE') or shutil.which('node') or 'node'
        team_pool.generate(
            folder / 'teams.npz',
            teams=profile.candidate_teams,
            seed_start=profile.team_seed,
            node=node_bin,
            showdown_root=root,
            source_commit_label=profile.showdown_commit,
        )
        pool = source_provenance.load_constructor_pool(folder / 'teams.npz')
        if pool_content_sha256(pool) != profile.pool_content_sha256:
            raise _refuse(f'build_regression_fixture_world({profile.name}): pool content mismatch')
        metadata = pool.metadata()

        source = load_gen3_randbat_source_cached(root)
        if source.metadata.source_hash != profile.source_hash:
            raise _refuse(f'build_regression_fixture_world({profile.name}): source_hash mismatch')
        if source_content_sha256(source) != profile.source_content_sha256:
            raise _refuse(
                f'build_regression_fixture_world({profile.name}): cached source content does not match '
                'registered April literal'
            )

        dex = load_showdown_dex_cached(root)
        if dex_content_sha256(dex) != profile.dex_content_sha256:
            raise _refuse(
                f'build_regression_fixture_world({profile.name}): cached dex content does not match '
                'registered April literal'
            )

        vocabulary = gen3_category_vocabulary(root, include_feature_pack_v4=True)
        if vocabulary.size != profile.vocabulary_size or vocabulary_content_sha256(vocabulary) != profile.vocabulary_content_sha256:
            raise _refuse(f'build_regression_fixture_world({profile.name}): vocabulary content mismatch')

        contract = _replace(ActorContract.champion(), self_moves=True, set_posterior_law=3)
        if contract_identity_sha256(contract) != profile.contract_identity_sha256:
            raise _refuse(f'build_regression_fixture_world({profile.name}): modified champion contract mismatch')

        # Two revisions, each stated where it is used: the inputs above (set source, dex, vocabulary, teams, contract)
        # and the stored states are April's; the battle these tables replay is the current engine's.
        input_revision = contract.showdown_revision
        if input_revision != APRIL_SHOWDOWN_COMMIT:
            raise _refuse(f'build_regression_fixture_world({profile.name}): inputs are not the April simulator revision')
        replay_revision = _replay_revision()
        catalog = _compile_fixture_catalog(source, dex, vocabulary, contract)
        cat_binding_sha = catalog_binding_sha256(catalog)

        species_names = metadata['vocabulary']['species']
        script = (
            "const {buildPolicy}=require(process.argv[1]);"
            "const {Dex}=require(require('path').join(process.argv[2],'dist/sim/dex.js'));"
            "process.stdout.write(JSON.stringify(buildPolicy(Dex.mod('gen3'),JSON.parse(process.argv[3]))));"
        )
        policy = json.loads(subprocess.check_output(
            [node_bin, '-e', script, str(Path(gender.__file__).with_name('gender_policy.cjs')),
             root, json.dumps(species_names)],
            text=True,
        ))
        codes = np.asarray(policy['codes'])
        resolved = [
            t for t in range(profile.candidate_teams)
            if (codes[np.asarray(pool.arrays['species'][t], np.int64)] >= 0).all()
        ]
        if len(resolved) < 2 * profile.games:
            raise _refuse(f'build_regression_fixture_world({profile.name}): too few gender-resolved teams')

        design = None
        if profile.name == PROFILE_CORPUS:
            obs_probe = encoder.compile_tables(metadata, catalog=catalog)
            source_species = np.asarray(obs_probe.belief.source_species)
            chosen, design = _choose_corpus_teams(pool, metadata, resolved, source_species, profile.games, profile.candidate_teams)
        else:
            chosen = resolved[:2 * profile.games]

        if _sha_json([int(t) for t in chosen]) != profile.chosen_teams_sha256:
            raise _refuse(f'build_regression_fixture_world({profile.name}): chosen teams mismatch')

        indices = np.asarray(chosen, np.int32).reshape(profile.games, 2)
        indices.setflags(write=False)
        raw = transition.state_from_pool(pool.arrays, indices, seed=profile.constructor_seed)
        initial = gender.initialize_genders(
            raw,
            policy,
            species_names,
            seed=profile.gender_seed,
            domain=profile.gender_domain,
            root_ids=np.arange(profile.games, dtype=np.uint32) + profile.gender_root,
        )
        if _discrete_tree_digest(initial) != profile.initial_state_sha256:
            raise _refuse(f'build_regression_fixture_world({profile.name}): initial state digest mismatch')

        wstate = _WorldState(
            profile=profile,
            root=root,
            temporary=temporary,
            pool=pool,
            metadata=metadata,
            source=source,
            dex=dex,
            vocabulary=vocabulary,
            contract=contract,
            catalog=catalog,
            catalog_binding_sha256=cat_binding_sha,
            indices=indices,
            initial=initial,
            design=design,
            input_revision=input_revision,
            replay_revision=replay_revision,
        )
        handle = object.__new__(RegressionFixtureWorld)
        key = id(handle)

        def _cleanup_world(dead_ref: weakref.ref) -> None:
            with _STORE_LOCK:
                cur = _WORLD_STORE.get(key)
                if cur is not None and cur[0] is dead_ref:
                    del _WORLD_STORE[key]

        ref = weakref.ref(handle, _cleanup_world)
        with _STORE_LOCK:
            _WORLD_STORE[key] = (ref, wstate)
        return handle
    except BaseException:
        temporary.cleanup()
        raise


def _choose_corpus_teams(pool, metadata, resolved, source_species, games, candidate_teams):
    import numpy as np
    from gpu_engine.table_gate_world import BRANCH_FAMILIES, _id

    arrays, vocabulary = pool.arrays, metadata['vocabulary']
    names = {k: [_id(n) for n in vocabulary[k]] for k in ('moves', 'abilities', 'items')}

    def carried(t):
        moves = {names['moves'][m] for m in np.asarray(arrays['moves'][t]).ravel() if m}
        abilities = {names['abilities'][a] for a in np.asarray(arrays['ability'][t]).ravel() if a}
        items = {names['items'][i] for i in np.asarray(arrays['item'][t]).ravel() if i}
        return {
            f for f, need in BRANCH_FAMILIES.items()
            if moves & set(need.get('moves', ()))
            or abilities & set(need.get('abilities', ()))
            or items & set(need.get('items', ()))
        }

    species = {
        t: {int(source_species[s]) for s in np.asarray(arrays['species'][t]) if s and source_species[s]}
        for t in resolved
    }
    families = {t: carried(t) for t in resolved}
    bank_species = set().union(*species.values())
    chosen, covered, present = [], set(), set()

    def take(candidates, gain):
        best = max(candidates, key=lambda t: (gain(t), -t))
        chosen.append(best)
        covered.update(species[best])
        present.update(families[best])

    for family in BRANCH_FAMILIES:
        holders = [t for t in resolved if family in families[t] and t not in chosen]
        if family not in present and holders and len(chosen) < 2 * games:
            take(holders, lambda t: len(species[t] - covered))
    while len(chosen) < 2 * games:
        rest = [t for t in resolved if t not in chosen]
        if covered >= bank_species:
            take(rest, lambda t: (len(families[t]), len(species[t] - covered)))
        else:
            take(rest, lambda t: (len(species[t] - covered), len(families[t])))

    design = dict(
        candidate_teams=candidate_teams,
        gender_resolved_teams=len(resolved),
        source_species_on_teams=len(covered),
        source_species_in_bank=len(bank_species),
        source_species_total=int(len(set(source_species.tolist()) - {0})),
        families_on_teams=sorted(present),
        families_missing=sorted(set(BRANCH_FAMILIES) - present),
    )
    return chosen, design


def validate_regression_world(world: Any) -> RegressionFixtureWorld:
    """Validate and re-measure a ``RegressionFixtureWorld`` handle against its registered April profile."""
    state = _lookup_world(world)
    _remeasure_world_state(state)
    return world


def regression_world_parts(world: Any) -> dict[str, Any]:
    """Validate and re-measure ``world``, returning its verified components for the table gate only."""
    state = _lookup_world(world)
    _remeasure_world_state(state)
    return dict(
        profile=state.profile,
        root=state.root,
        pool=state.pool,
        metadata=state.pool.metadata(),
        source=state.source,
        dex=state.dex,
        vocabulary=state.vocabulary,
        contract=state.contract,
        catalog=state.catalog,
        indices=state.indices,
        initial=state.initial,
        design=None if state.design is None else json.loads(json.dumps(state.design)),
        input_revision=state.input_revision,
        replay_revision=state.replay_revision,
    )


def prepare_regression_fixture(world: Any) -> RegressionPrepared:
    """Compile gate-only tables for a verified ``RegressionFixtureWorld`` and return exact ``RegressionPrepared``.

    NEVER calls ``v5_device_backend.prepare`` or ``mechanics_guard.compile_admitted_tables``.
    Issues NO production source binding, declaration, actor-bank admission, or resumable certificate.
    """
    wstate = _lookup_world(world)
    _remeasure_world_state(wstate)
    profile = wstate.profile

    from gpu_engine import engine_device_observation as encoder, transition
    metadata = wstate.pool.metadata()
    engine_tables = transition.tables_from_metadata(metadata)
    observation_tables = encoder.compile_tables(metadata, catalog=wstate.catalog)
    _check_observation_switch_legality(
        observation_tables,
        contract=wstate.contract,
        catalog=wstate.catalog,
        context='prepare_regression_fixture',
    )

    pstate = _PreparedState(
        world=world,
        profile=profile,
        engine_tables=engine_tables,
        observation_tables=observation_tables,
        engine_exact_sha256=_exact_tree_digest(engine_tables),
        observation_exact_sha256=_exact_tree_digest(observation_tables),
    )
    handle = object.__new__(RegressionPrepared)
    key = id(handle)

    def _cleanup_prepared(dead_ref: weakref.ref) -> None:
        with _STORE_LOCK:
            cur = _PREPARED_STORE.get(key)
            if cur is not None and cur[0] is dead_ref:
                del _PREPARED_STORE[key]

    ref = weakref.ref(handle, _cleanup_prepared)
    with _STORE_LOCK:
        _PREPARED_STORE[key] = (ref, pstate)
    return handle


def validate_regression_prepared(prepared: Any) -> RegressionPrepared:
    """Validate and re-measure a ``RegressionPrepared`` handle at the admission boundary."""
    _validate_prepared_state(prepared)
    return prepared


def unwrap_regression_tables(prepared: Any) -> tuple[Any, Any]:
    """Validate and re-measure ``prepared``, returning ``(engine_tables, observation_tables)`` for
    the table gate's own local comparison programs only."""
    state = _validate_prepared_state(prepared)
    return state.engine_tables, state.observation_tables


def build_regression_k1(world: Any) -> dict[str, Any]:
    """Build and independently verify the K1 payload for a verified ``RegressionFixtureWorld``."""
    state = _lookup_world(world)
    _remeasure_world_state(state)
    profile = state.profile
    from pokezero import set_posterior_law as LAW, set_posterior_tables as T
    from pokezero.generator_weights import load_generator_weights
    weight_table = load_generator_weights(state.source)
    prior = T.k1_prior(state.source, table=weight_table)
    if LAW.prior_sha256(prior) != profile.k1_prior_sha256:
        raise _refuse('build_regression_k1: recomputed K1 prior digest mismatch')
    payload = T.build(state.source, state.dex, prior, table=weight_table)
    recomputed = _recompute_k1_payload_sha256(payload)
    if recomputed != profile.k1_tables_sha256 or payload.get('sha256') != profile.k1_tables_sha256:
        raise _refuse('build_regression_k1: recomputed K1 tables digest mismatch')
    return payload


def build_regression_calc_config(world: Any) -> Any:
    """Build and verify the table gate's V5ModelConfig for a verified ``RegressionFixtureWorld``."""
    state = _lookup_world(world)
    _remeasure_world_state(state)
    profile = state.profile
    from pokezero.live_protocol_actor import _vocab_sha
    from pokezero.v5_contract import LabelVocabulary
    from pokezero.v5_model import V5ModelConfig
    labels = LabelVocabulary('a' * 64, ('tackle',), (('snorlax', 1),))
    config = V5ModelConfig(
        state.vocabulary.size,
        _vocab_sha(state.vocabulary),
        labels,
        arm='B',
        width=profile.width,
        layers=1,
        attention_heads=4,
        expert_width=profile.width,
        value_hidden=(profile.width, profile.width),
    )
    if calc_config_sha256(config, set_posterior_law=3) != profile.calc_config_sha256:
        raise _refuse('build_regression_calc_config: calculator configuration digest mismatch')
    return config


def build_regression_calc_tables(world: Any, *, k1: Any = None, config: Any = None) -> dict[str, Any]:
    """Independently build and verify the v5 calculator tables for a verified ``RegressionFixtureWorld``."""
    state = _lookup_world(world)
    _remeasure_world_state(state)
    profile = state.profile
    from pokezero import v5_calc_model as cm

    if k1 is None:
        k1_payload = build_regression_k1(world)
    else:
        recomputed = _recompute_k1_payload_sha256(k1)
        if recomputed != profile.k1_tables_sha256 or k1.get('prior_sha256') != profile.k1_prior_sha256:
            raise _refuse('build_regression_calc_tables: supplied K1 payload does not match registered April K1')
        k1_payload = k1

    if config is None:
        model_config = build_regression_calc_config(world)
    else:
        if calc_config_sha256(config, set_posterior_law=3) != profile.calc_config_sha256:
            raise _refuse('build_regression_calc_tables: supplied config does not match registered April calc config')
        model_config = config

    with tempfile.TemporaryDirectory(prefix='table-gate-calc-') as td:
        vpath = Path(td) / 'vocabulary.json'
        vpath.write_text(json.dumps(dict(tokens=list(state.vocabulary.tokens))), encoding='utf-8')
        document = dict(
            category_vocabulary=dict(path=str(vpath.resolve()), sha256=_sha_file(vpath)),
            showdown=dict(root=state.root, commit=profile.showdown_commit),
        )
        tables, _, _ = cm.build(document, model_config, k1_payload, set_posterior_law=3)
    return tables


def compile_regression_catalog(world: Any) -> Any:
    """Compile a fresh encoder catalog inside a verified ``RegressionFixtureWorld``."""
    state = _lookup_world(world)
    _remeasure_world_state(state)
    catalog = _compile_fixture_catalog(state.source, state.dex, state.vocabulary, state.contract)
    if catalog_binding_sha256(catalog) != state.catalog_binding_sha256:
        raise _refuse('compile_regression_catalog: fresh catalog binding differs from verified world')
    return catalog


def compile_independent_regression_bundle(world: Any, *, prepared_a: Any = None) -> Any:
    """Compile an independent Bundle B inside the same verified ``RegressionFixtureWorld`` without
    collapsing the comparison into an object compared with itself."""
    state = _lookup_world(world)
    _remeasure_world_state(state)
    if prepared_a is not None:
        pstate = _validate_prepared_state(prepared_a)
        if not RegressionProfile.__eq__(pstate.profile, state.profile):
            raise _refuse('compile_independent_regression_bundle: prepared_a profile differs from world')
    else:
        pstate = None

    import jax
    import numpy as np
    from gpu_engine import engine_device_observation as encoder, table_gate

    fresh_catalog = compile_regression_catalog(world)
    fresh_obs = encoder.compile_tables(state.pool.metadata(), catalog=fresh_catalog)
    _check_observation_switch_legality(
        fresh_obs,
        contract=state.contract,
        catalog=fresh_catalog,
        context='compile_independent_regression_bundle',
    )
    fresh_calc = build_regression_calc_tables(world)

    if pstate is not None:
        a_ids = {
            id(x) for x in jax.tree.leaves(pstate.observation_tables)
            if isinstance(x, (jax.Array, np.ndarray)) and x.size
        }
        b_leaves = [
            x for x in jax.tree.leaves(fresh_obs)
            if isinstance(x, (jax.Array, np.ndarray)) and x.size
        ]
        if any(id(x) in a_ids for x in b_leaves):
            raise _refuse('compile_independent_regression_bundle: Bundle B shares an array object with Bundle A')

    return table_gate.Bundle(fresh_obs, fresh_calc)


# Build the read-only registry from the independently prescribed literals (no mutable backing dict).
REGRESSION_PROFILES: MappingProxyType[str, RegressionProfile] = MappingProxyType({
    row[1]: tuple.__new__(RegressionProfile, row) for row in _PRESCRIBED_PROFILES
})


# ------------------------------------------------------------------------------------------------ registered 8-game verification CLI

DIAGNOSE_IDENTICAL_EXIT: int = 4


def _write_exclusive_text(path: Path, text: str) -> None:
    if path.exists() or path.is_symlink():
        raise _refuse(f'verify_8game_regression_fixture: {path} already exists (exclusive output required)')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _validate_8game_comparison_payload(payload: Any, *, require_diagnostic_flag: bool) -> dict[str, Any]:
    if type(payload) is not dict:
        raise _refuse('verify_8game_regression_fixture: comparison payload must be a JSON object')
    if type(payload.get('schema')) is not str or payload.get('schema') != 'pokezero.table_gate.v1':
        raise _refuse(f'verify_8game_regression_fixture: unexpected payload schema {payload.get("schema")!r}')
    if require_diagnostic_flag and payload.get('qualifying') is not False:
        raise _refuse(
            f'verify_8game_regression_fixture: diagnose payload must declare qualifying=False, '
            f'got {payload.get("qualifying")!r}'
        )
    if payload.get('identical') is not True:
        raise _refuse(f'verify_8game_regression_fixture: 8-game fresh replay differed (identical={payload.get("identical")!r})')
    for key in ('states', 'bytes_compared', 'differing_bytes'):
        val = payload.get(key)
        if type(val) is not int:
            raise _refuse(f'verify_8game_regression_fixture: payload.{key} must be exact int, got {type(val).__name__}')
    if payload['states'] <= 0 or payload['bytes_compared'] <= 0:
        raise _refuse(
            f'verify_8game_regression_fixture: vacuous comparison '
            f'(states={payload["states"]}, bytes_compared={payload["bytes_compared"]})'
        )
    if payload['differing_bytes'] != 0:
        raise _refuse(
            f'verify_8game_regression_fixture: differing_bytes={payload["differing_bytes"]} != 0'
        )
    return payload


def verify_8game_regression_fixture(
    work_dir: Any,
    *,
    simulator_root: Any,
    envelope_out: Any = None,
    python: Any = None,
    timeout: int = 3600,
    compare_mode: Any = None,
) -> dict[str, Any]:
    """Registered verification for the 8-game April regression fixture (``tables-24``):

    1. Verifies the resolved April simulator root against prescribed literals.
    2. Runs ``table_gate_world record`` (with ``--encoded``) in a fresh subprocess on the 8-game world.
    3. Runs ``table_gate_world replay`` in a separate fresh subprocess on that recording.
    4. Runs ``table_gate_world diagnose`` (requiring exact exit code ``4`` = ``DIAGNOSE_IDENTICAL`` and
       ``qualifying=False``) — or ``compare`` on pre-diagnose trees — in a fresh subprocess.
    5. Validates exact primitive types and wraps/verifies the result in ``RegressionReceiptEnvelope``
       (profile ``tables-24``, measurement ``fresh-replay``, payload schema ``pokezero.table_gate.v1``),
       writing ``envelope_out`` exclusively when requested and re-validating from disk.
    """
    import sys
    if type(work_dir) is not str and not isinstance(work_dir, Path):
        raise _refuse(f'verify_8game_regression_fixture: work_dir must be str or Path, got {type(work_dir).__name__}')
    if envelope_out is not None and type(envelope_out) is not str and not isinstance(envelope_out, Path):
        raise _refuse(
            f'verify_8game_regression_fixture: envelope_out must be str, Path, or None, '
            f'got {type(envelope_out).__name__}'
        )
    if type(timeout) is not int or timeout <= 0:
        raise _refuse(f'verify_8game_regression_fixture: timeout must be positive int, got {timeout!r}')
    if compare_mode is not None and (type(compare_mode) is not str or compare_mode not in ('diagnose', 'compare')):
        raise _refuse(f'verify_8game_regression_fixture: invalid compare_mode {compare_mode!r}')

    out_path = Path(envelope_out) if envelope_out is not None else None
    if out_path is not None and (out_path.exists() or out_path.is_symlink()):
        raise _refuse(f'verify_8game_regression_fixture: {out_path} already exists (exclusive output required)')

    sim = verify_april_simulator_root(simulator_root)
    if compare_mode is None:
        from gpu_engine import table_gate_world as tgw
        mode = 'diagnose' if hasattr(tgw, 'DIAGNOSE_IDENTICAL') else 'compare'
    else:
        mode = compare_mode

    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    if not _is_hex(ENGINE_MECHANICS_REVISION, 40):
        raise _refuse(f'verify_8game_regression_fixture: malformed ENGINE_MECHANICS_REVISION {ENGINE_MECHANICS_REVISION!r}')

    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    recording_path = wdir / 'tables24_recording.npz'
    rec_encoded_path = wdir / 'tables24_record_encoded.npz'
    rep_encoded_path = wdir / 'tables24_replay_encoded.npz'
    cmp_json_path = wdir / f'tables24_{mode}.json'
    py_exe = sys.executable if python is None else str(python)

    env = dict(os.environ)
    env['POKEZERO_SHOWDOWN_ROOT'] = sim['root']
    env['PYTHONDONTWRITEBYTECODE'] = '1'

    p_rec = subprocess.run(
        [py_exe, '-B', '-m', 'gpu_engine.table_gate_world', 'record',
         str(recording_path), '--encoded', str(rec_encoded_path)],
        env=env, capture_output=True, text=True, timeout=timeout,
    )
    if p_rec.returncode != 0:
        raise _refuse(
            f'verify_8game_regression_fixture: record failed (exit {p_rec.returncode}): {p_rec.stderr[-1500:]}'
        )

    p_rep = subprocess.run(
        [py_exe, '-B', '-m', 'gpu_engine.table_gate_world', 'replay',
         str(recording_path), str(rep_encoded_path)],
        env=env, capture_output=True, text=True, timeout=timeout,
    )
    if p_rep.returncode != 0:
        raise _refuse(
            f'verify_8game_regression_fixture: replay failed (exit {p_rep.returncode}): {p_rep.stderr[-1500:]}'
        )

    cmp_env = dict(env, JAX_PLATFORMS='cpu')
    p_cmp = subprocess.run(
        [py_exe, '-B', '-m', 'gpu_engine.table_gate_world', mode,
         str(rec_encoded_path), str(rep_encoded_path), '--json', str(cmp_json_path)],
        env=cmp_env, capture_output=True, text=True, timeout=timeout,
    )
    if mode == 'diagnose':
        if p_cmp.returncode != DIAGNOSE_IDENTICAL_EXIT:
            raise _refuse(
                f'verify_8game_regression_fixture: diagnose exited {p_cmp.returncode}, '
                f'expected {DIAGNOSE_IDENTICAL_EXIT} (DIAGNOSE_IDENTICAL): {p_cmp.stderr[-1500:]}'
            )
        raw_payload = _strict_json_loads(cmp_json_path.read_text(encoding='utf-8'), 'diagnose_json')
        payload = _validate_8game_comparison_payload(raw_payload, require_diagnostic_flag=True)
        envelope = wrap_regression_report(
            payload,
            profile=PROFILE_TABLES,
            measurement='fresh-replay',
            base_mechanics_revision=ENGINE_MECHANICS_REVISION,
            head_mechanics_revision=ENGINE_MECHANICS_REVISION,
            payload_schema='pokezero.table_gate.v1',
        )
    else:
        if p_cmp.returncode != 0:
            raise _refuse(
                f'verify_8game_regression_fixture: compare exited {p_cmp.returncode}, expected 0: '
                f'{p_cmp.stderr[-1500:]}'
            )
        envelope = read_regression_envelope(
            cmp_json_path.read_text(encoding='utf-8'),
            expected_profile=PROFILE_TABLES,
            expected_measurement='fresh-replay',
            expected_payload_schema='pokezero.table_gate.v1',
        )
        payload = _validate_8game_comparison_payload(envelope.payload(), require_diagnostic_flag=True)

    # Always round-trip validate the published envelope JSON.
    envelope_text = envelope.to_json(indent=1)
    verified_env = read_regression_envelope(
        envelope_text,
        expected_profile=PROFILE_TABLES,
        expected_measurement='fresh-replay',
        expected_payload_schema='pokezero.table_gate.v1',
    )
    if out_path is not None:
        _write_exclusive_text(out_path, envelope_text)
        read_regression_envelope(
            out_path.read_text(encoding='utf-8'),
            expected_profile=PROFILE_TABLES,
            expected_measurement='fresh-replay',
            expected_payload_schema='pokezero.table_gate.v1',
        )
    return dict(
        profile=PROFILE_TABLES,
        measurement='fresh-replay',
        comparison_command=mode,
        comparison_exit_code=p_cmp.returncode,
        states=payload['states'],
        bytes_compared=payload['bytes_compared'],
        differing_bytes=payload['differing_bytes'],
        envelope_sha256=RegressionReceiptEnvelope.sha256.fget(verified_env),
        envelope=verified_env.to_dict(),
    )


def main(argv: Any = None) -> int:
    """CLI entry point for registered regression fixture commands (``verify-8game``)."""
    import argparse
    import sys
    parser = argparse.ArgumentParser(
        prog='python -m gpu_engine.table_gate_fixture',
        description='Registered April regression fixture verification commands.',
    )
    sub = parser.add_subparsers(dest='command', required=True)
    v8 = sub.add_parser(
        'verify-8game',
        help='record, replay in a fresh process, diagnose (exit 4), and validate envelope on the 8-game tables-24 world',
    )
    v8.add_argument('--work-dir', required=True, help='directory for recording, encodings, and diagnostic JSON')
    v8.add_argument('--envelope-out', required=True, help='exclusive output path for the validated RegressionReceiptEnvelope JSON')
    v8.add_argument('--simulator-root', default=None, help='April Showdown checkout (defaults to POKEZERO_SHOWDOWN_ROOT)')
    v8.add_argument('--timeout', type=int, default=3600, help='timeout in seconds per subprocess')
    args = parser.parse_args(argv)
    try:
        sim_root = args.simulator_root or os.environ.get('POKEZERO_SHOWDOWN_ROOT')
        if not sim_root:
            from pokezero.local_showdown import default_showdown_root
            sim_root = str(default_showdown_root())
        result = verify_8game_regression_fixture(
            args.work_dir,
            simulator_root=sim_root,
            envelope_out=args.envelope_out,
            timeout=args.timeout,
        )
        env = read_regression_envelope(
            result['envelope'],
            expected_profile=PROFILE_TABLES,
            expected_measurement='fresh-replay',
            expected_payload_schema='pokezero.table_gate.v1',
        )
        print(human_summary_header(env))
        print(json.dumps({k: v for k, v in result.items() if k != 'envelope'}, sort_keys=True))
        return 0
    except RegressionFixtureError as refusal:
        print(f'refused: {refusal}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    import sys as _sys
    _sys.exit(main())
