"""Set-list versions: a registry of Gen 3 generator versions and each version's set list and prior.

A *version* is one upstream Showdown commit of the Gen 3 random-battle generator, registered once. A registry entry
records the commit, its executed generator build (``search_tables.executed_digest``) and the hashes of every table the
version's set list is built from or produces: the upstream ``sets.json``, the set list's identity, everything the source
returns (``payload_sha256``), its row census, the per-context weight table, the team-context counts and the prior. Index
0 means "no list" (a team without a set list); entries are numbered from 1.

A set-list version selects and certifies a set list and its prior only. It does NOT select or certify battle mechanics:
the simulator that plays a battle is pinned elsewhere, and nothing here reads or changes it.

Two paths, which never mix:

- The REGISTERED path takes names or indices only and works against the committed registry (``DEFAULT_REGISTRY``,
  which holds the April version only): ``registered_version``, ``registry_identity``, ``registry_sha256`` and
  ``build_set_list``, the boundary, which loads, derives and checks a set list itself. Its outputs are ``SetVersion`` and
  ``SetList`` values; their methods first establish that the value is the registered one, so a well-formed,
  self-consistent value that is not registered refuses. No registered function takes a caller-supplied entry or set list
  as authority.
- The AUTHORING path computes entries and set lists for versions not yet registered: ``candidate_version``,
  ``candidate_registry``, ``author_enumeration_version`` and ``author_set_list``. Its outputs are ``CandidateVersion`` and
  ``CandidateSetList``, distinct types with no shared base, which every registered function refuses by exact type. A
  candidate becomes registered only as a reviewed literal committed to the registry in this source; no function converts
  one. The December head is such a candidate, tested against its recorded enumeration; it is not a registry member.

How each kind of set list is built:

- ``port`` (registered, April): the repository's Python rule port (``randbat``) at a verified checkout of the pinned
  commit (the default search-table pin's files, its commit when Git metadata is present, and its executed build, as
  ``search_tables.load_source`` checks them), the default weight table and context counts, and
  ``set_posterior_tables.k1_prior``. The source is always loaded fresh
  from the checkout, never from the on-disk source cache, and everything it returns (the species universes with their
  levels and variants, and the resolved dex metadata for moves and species) must reproduce the entry's
  ``payload_sha256``.
- ``enumeration`` (authoring): an exact-enumeration file of that commit's own generator
  (``scripts/set_versions_enumerate.cjs``, which reuses ``scripts/gen3_generator_weights.cjs`` unchanged). The set list is
  every set the generator produces in any team context, in set-key order; the prior uses the same recipe as the default
  (``k1_prior``) over the file's exact per-context weights and the version's own team-context counts. No rule port is
  involved.

A listed set (``ListedSet``) is not an authority: its key identifies its content, and whether it belongs to a version is
established only by the set list that holds it, which is checked. Nothing in this module is imported by an existing
module, so no existing path reads it; lane placement across versions (a shared lane map) is not here.

What authoring proves, and what it does not: ``author_set_list`` checks a file against every hash its candidate entry
records, so a recorded candidate refuses any change to its file. ``author_enumeration_version`` computes a candidate from a
file and its team-context counts; it checks that the file is well formed and self-consistent and that the counts are
bound to the same build, but it cannot tell a complete file from one with a species removed, the species reordered, or
a set removed and the denominator repaired. Authoring a new entry therefore needs an independent census of that generator
or a re-execution of the recorder on a fresh build that reproduces the file byte for byte; authoring does not prove
completeness for a newly authored file.
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType, SimpleNamespace
from typing import Any, Mapping, NamedTuple

NO_LIST = 0
ORIGINS = ('port', 'enumeration')
ENUMERATION_SCHEMA = 'pokezero.gen3_set_enumeration.v1'
PROBABILITY_MODEL = 'independent-uniform-api-choices'
CONTEXT_KEYS = ('rain', 'sun', 'statusCure', 'rapidSpin')   # generator_weights.CONTEXT_KEYS
CONTEXTS = 16
MAX_SETS = 64
ENUMERATION_FIELDS = ('schema', 'showdown_commit', 'executed_sha256', 'sets_sha256', 'compiler_sha256', 'recorder_sha256',
                      'probability_model', 'context_keys', 'complete', 'species', 'sha256')
_ID = re.compile('[a-z0-9]+')
_HEX40 = re.compile('[0-9a-f]{40}')
_HEX64 = re.compile('[0-9a-f]{64}')
_HEX16 = re.compile('[0-9a-f]{16}')
_DECIMAL = re.compile('0|[1-9][0-9]{0,63}')


class SetVersionError(ValueError):
    """Every refusal of this module."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SetVersionError(message)


def _id(value: Any) -> str:
    return re.sub('[^a-z0-9]', '', str(value).lower())


def set_key(species: str, level: int, moves, ability: str, item: str) -> str:
    """The exact enumerator's set identity (``setKey`` in scripts/gen3_generator_weights.cjs): species, level, the sorted
    move ids, ability and item. Move order and cosmetic formes are not part of it; Hidden Power stays typed."""
    return json.dumps([_id(species), level, sorted(_id(m) for m in moves), _id(ability), _id(item)], separators=(',', ':'))


_SCALARS = (str, int, float, bool, type(None))
_PATHS = (str, type(Path()))


def _is(value: Any, kinds: tuple) -> bool:
    """Whether ``value``'s type is exactly one of ``kinds``, by identity (never ``==`` or ``isinstance``: a class whose
    metaclass overrides ``__eq__`` cannot pass as another)."""
    return any(type(value) is kind for kind in kinds)


def _tuple_derived(value: Any) -> bool:
    """Whether ``value``'s class derives from tuple (by identity along its method resolution order)."""
    return any(base is tuple for base in type(value).__mro__)


def _weights_commitment(weights: Mapping[str, Any]) -> str:
    """The commitment to a stored weight table: for every species in sorted order, its key, denominator, ordered variant
    ids and every context row (16, in context order), as canonical JSON, hashed."""
    return _sha([[key, weights[key].denominator, list(weights[key].variant_ids), [list(row) for row in weights[key].contexts]]
                 for key in sorted(weights)])


def _frozen(value: Any) -> Any:
    """A deep, read-only copy of a JSON-like value (dicts and read-only mappings become read-only proxies of new dicts,
    lists and tuples become tuples), so a caller that keeps and later changes the object it passed in cannot change a
    record built from it. Types are matched exactly; any other value is kept as it is, and a set list's checks refuse it."""
    if _is(value, (dict, MappingProxyType)):
        return MappingProxyType({key: _frozen(item) for key, item in value.items()})
    if _is(value, (list, tuple)):
        return tuple(_frozen(item) for item in value)
    return value


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def prior_bytes(prior: Mapping[str, Any]) -> bytes:
    """The canonical bytes of an exact prior (species key -> list-order Fractions): exactly what
    ``set_posterior_law.prior_sha256`` hashes."""
    rows = {key: [f'{p.numerator}/{p.denominator}' for p in row] for key, row in sorted(prior.items())}
    return json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()


def contexts_sha256(contexts: Mapping[str, Any]) -> str:
    """The hash of a team-context count payload (sha256 field removed), as ``set_posterior_tables.load_p1_contexts``
    computes it."""
    return hashlib.sha256(json.dumps(contexts, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


# --------------------------------------------------------------------------------------------------------- the registry

FIELDS = ('index', 'name', 'origin', 'showdown_commit', 'executed_sha256', 'sets_sha256', 'source_hash', 'rows_sha256',
          'weights_sha256', 'contexts_sha256', 'prior_sha256', 'payload_sha256', 'table_sha256')
# The exact type of every entry field (bool is not an int here).
FIELD_TYPES = MappingProxyType({name: (int if name == 'index' else str) for name in FIELDS})


class SetVersion(NamedTuple):
    """A REGISTERED entry, an immutable value: a named tuple of primitives (no attribute can be assigned, re-initialising
    it changes nothing, and it has no ``__dict__``). The registered path hands these out by name or index
    (``registered_version``); every method first establishes that the value IS the registry's entry of its name
    (``_require_registered``), so a well-formed entry that is not registered refuses. An authored entry is a
    ``CandidateVersion``, a distinct type that no registered function accepts.

    ``source_hash`` is the set list's identity: the randbat source hash for ``port``, the enumeration file's sha256 for
    ``enumeration`` (whose weights are in that same file, so ``weights_sha256`` equals it). ``payload_sha256`` binds
    everything the set list is read from: for ``port``, ``source_payload_sha256`` of the source (every species universe,
    with its level and variants, and the resolved dex metadata); for ``enumeration``, the enumeration file, so it equals
    ``source_hash``. ``table_sha256`` commits to the exact weight table a built set list stores (``_weights_commitment``:
    every species, its ordered variant ids, its denominator and every context row); it is a literal of the entry, and
    every read of a set list recomputes it from the stored table."""
    index: int
    name: str
    origin: str
    showdown_commit: str
    executed_sha256: str
    sets_sha256: str
    source_hash: str
    rows_sha256: str
    weights_sha256: str
    contexts_sha256: str
    prior_sha256: str
    payload_sha256: str
    table_sha256: str

    def identity(self) -> dict[str, Any]:
        """Every field by name, once the value is established as the registered entry of its name."""
        _require_registered(self)
        return {field: getattr(self, field) for field in FIELDS}

    @property
    def sha256(self) -> str:
        _require_registered(self)
        return _sha({field: getattr(self, field) for field in FIELDS})

    def __eq__(self, other: Any) -> bool:
        _require_registered(self)
        if type(other) is not SetVersion:
            _require(not _tuple_derived(other), 'a set version is compared only with a set version')
            return False
        _require_registered(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not SetVersion.__eq__(self, other)   # the validated equality, never dispatched on self

    def __hash__(self) -> int:
        _require_registered(self)
        return tuple.__hash__(self)


class CandidateVersion(NamedTuple):
    """An AUTHORED entry (the authoring path: ``candidate_version``, ``author_enumeration_version``): the same fields as
    a registered entry, but a distinct type with no shared base, which no registered function accepts. A candidate
    becomes registered only as a reviewed literal committed to the registry in this module's source; no function converts
    one. Its own digest and identity have distinct names (``candidate_sha256``, ``candidate_identity``), so a candidate's
    digest cannot be mistaken for a registered version's."""
    index: int
    name: str
    origin: str
    showdown_commit: str
    executed_sha256: str
    sets_sha256: str
    source_hash: str
    rows_sha256: str
    weights_sha256: str
    contexts_sha256: str
    prior_sha256: str
    payload_sha256: str
    table_sha256: str

    def candidate_identity(self) -> dict[str, Any]:
        _validate_entry(self, CandidateVersion)
        return {'candidate': True, **{field: getattr(self, field) for field in FIELDS}}

    @property
    def candidate_sha256(self) -> str:
        _validate_entry(self, CandidateVersion)
        return _sha({'candidate': True, **{field: getattr(self, field) for field in FIELDS}})

    def __eq__(self, other: Any) -> bool:
        _validate_entry(self, CandidateVersion)
        if type(other) is not CandidateVersion:
            _require(not _tuple_derived(other), 'a candidate version is compared only with a candidate version')
            return False
        _validate_entry(other, CandidateVersion)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not CandidateVersion.__eq__(self, other)   # the validated equality, never dispatched on self

    def __hash__(self) -> int:
        _validate_entry(self, CandidateVersion)
        return tuple.__hash__(self)


_ENTRY_NAMES = MappingProxyType({'SetVersion': 'a registry entry', 'CandidateVersion': 'an authored entry'})


def _validate_entry(v: Any, cls: type) -> None:
    """An entry of exactly ``cls`` (SetVersion or CandidateVersion), in this order before any value is read: its exact
    type (a subclass or the other type is refused), its exact length (an over-long or shortened instance is refused, never
    read), the exact primitive type of every field (bool is not an int; a str-like is not a str), then the values."""
    what = _ENTRY_NAMES[cls.__name__]
    _require(type(v) is cls, f'{what} is a {cls.__name__}')
    _require(tuple.__len__(v) == len(FIELDS), f'{what} has exactly {len(FIELDS)} fields')
    for field in FIELDS:
        _require(type(getattr(v, field)) is FIELD_TYPES[field], f'{field}: an exact {FIELD_TYPES[field].__name__} is required')
    _require(v.index > NO_LIST, 'a version index is a positive integer; 0 means no list')
    _require(_ID.fullmatch(v.name) is not None, 'a version name is a canonical id')
    _require(v.origin in ORIGINS, f'unknown set-list origin {v.origin!r}')
    _require(_HEX40.fullmatch(v.showdown_commit) is not None, 'a version names a full upstream commit')
    for field in ('executed_sha256', 'sets_sha256', 'rows_sha256', 'weights_sha256', 'contexts_sha256', 'prior_sha256',
                  'payload_sha256', 'table_sha256'):
        _require(_HEX64.fullmatch(getattr(v, field)) is not None, f'{field}: a sha256 is required')
    pattern = _HEX16 if v.origin == 'port' else _HEX64
    _require(pattern.fullmatch(v.source_hash) is not None,
             'source_hash: a randbat source hash (port) or an enumeration sha256 (enumeration) is required')
    _require(v.origin == 'port' or v.weights_sha256 == v.source_hash,
             'an enumeration version reads its weights from its enumeration file')
    _require(v.origin == 'port' or v.payload_sha256 == v.source_hash,
             'an enumeration version is read from its enumeration file only')


def _entry(cls: type, fields: Mapping[str, Any]) -> Any:
    _require(set(fields) == set(FIELDS), f'a version has exactly the fields {list(FIELDS)}')
    version = cls(**fields)
    _validate_entry(version, cls)
    return version


def candidate_version(**fields: Any) -> CandidateVersion:
    """Authoring path: a validated candidate entry from its fields (by name). It is not registered."""
    return _entry(CandidateVersion, fields)


def _validate_registry(versions: Any, cls: type) -> None:
    """A registry of ``cls`` entries: its exact type (a tuple, not a subclass or a list), then each entry
    (``_validate_entry``), then the numbering and uniqueness."""
    _require(type(versions) is tuple and tuple.__len__(versions) > 0, 'a registry is a nonempty tuple of versions')
    for v in versions:
        _validate_entry(v, cls)
    _require([v.index for v in versions] == list(range(1, len(versions) + 1)), 'versions are numbered 1..n in order')
    _require(len({v.name for v in versions}) == len(versions), 'version names are unique')
    _require(len({v.showdown_commit for v in versions}) == len(versions),
             'a version is one upstream commit: each commit is registered once')


def candidate_registry(versions: Any) -> tuple[CandidateVersion, ...]:
    """Authoring path: a validated tuple of candidate entries, numbered 1..n in order, each commit and each name once
    (the rules a registry follows). It is not the registry."""
    _validate_registry(versions, CandidateVersion)
    return tuple(versions)


def _registry() -> tuple[SetVersion, ...]:
    """The committed registry, validated again on every read."""
    _validate_registry(DEFAULT_REGISTRY, SetVersion)
    return DEFAULT_REGISTRY


def _require_registered(v: Any) -> None:
    """A registered entry: a valid SetVersion that equals, field for field, the committed registry's entry of its name
    (its table commitment included). A well-formed entry that is not registered refuses."""
    _validate_entry(v, SetVersion)
    _require(any(tuple.__eq__(v, entry) for entry in _registry()), f'set version {v.name!r} is not a registered entry')


def registered_version(name_or_index: Any) -> SetVersion | None:
    """Registered path: the committed registry's entry for a version name or index; None for index 0 (no list)."""
    registry = _registry()
    if type(name_or_index) is int:
        _require(NO_LIST <= name_or_index <= len(registry), f'unknown set-list version {name_or_index!r}')
        return None if name_or_index == NO_LIST else registry[name_or_index - 1]
    _require(type(name_or_index) is str and any(v.name == name_or_index for v in registry),
             f'unknown set-list version {name_or_index!r}')
    return next(v for v in registry if v.name == name_or_index)


def registry_identity() -> list[dict[str, Any]]:
    """Registered path: every committed entry's fields, in order."""
    return [v.identity() for v in _registry()]


def registry_sha256() -> str:
    """Registered path: the digest of ``registry_identity``."""
    return _sha(registry_identity())


def _default_entry() -> SetVersion:
    """The default version: the April pin, built by the rule port exactly as every current consumer builds it. Its hashes
    are written out here, not imported, so the entry is a record of its own; tests compare it with today's constants and
    with a fresh build. Each call constructs a new value, so the port check compares against a value of its own, not
    against the registered object."""
    return _entry(SetVersion, dict(
        index=1, name='f76228a1', origin='port',
        showdown_commit='f76228a1354b5d0f307ca2d16101294ad3a2308b',
        executed_sha256='a27248481987e94a95cd2a1261ec7f2900b097c84bc1b670ab85f92c0db63f78',
        sets_sha256='367bf8b3a45700aa6c0bc44089b8a4db623dd909f88d7fc2935a066418d3d4cb',
        source_hash='f5a5265143d423af',
        rows_sha256='01f51bc38812474a95169b3614605272f06426f1a93edc4e04bc0f3f078ec035',
        weights_sha256='22c41e107150650a76d274946acad097a14d017806f9c07d472e3565b1df2528',
        contexts_sha256='13b19140a384da3edf5f818d763559fce0f3fe54acdabc26fe15e6904e60d684',
        prior_sha256='5301b80edf7966dbcd1d129d49ace9cda8356c393fb406b8deaf2653bd6c21fc',
        payload_sha256='9b1f7e5d0b477eb0d57d8384e42c4cf10139186e0e7abc6525affaac23de0b28',
        table_sha256='fdd60c00a86c6fbd822821e894b2fec836964cf042a1e772666210b776006451'))


APRIL = _default_entry()
DEFAULT_REGISTRY = (APRIL,)   # the committed registry: April only
_validate_registry(DEFAULT_REGISTRY, SetVersion)


# --------------------------------------------------------------------------------------------------------- source payload

_CHECKOUT_FIELDS = ('showdown_root', 'sets_path', 'generator_path')


def _plain(value: Any) -> Any:
    """A JSON value of every field of a dataclass value, recursively (mappings by key, sequences in order). Types are
    matched exactly: a dataclass instance, a dict or read-only mapping with str keys, a list or tuple, or a JSON scalar;
    anything else is refused."""
    if dataclasses.is_dataclass(value) and type(value) is not type:
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if _is(value, (dict, MappingProxyType)):
        _require(all(type(key) is str for key in value), 'a port source holds a mapping with a key that is not an exact str')
        return {key: _plain(item) for key, item in value.items()}
    if _is(value, (list, tuple)):
        return [_plain(item) for item in value]
    _require(_is(value, _SCALARS), f'a port source holds a value of type {type(value).__name__}')
    return value


def source_payload(source: Any) -> dict[str, Any]:
    """Everything a port source returns except where its checkout lies: every field of its metadata but the three
    checkout paths, every species universe in source order (all its fields: species, level and each variant's fields),
    the resolved move metadata and the resolved species metadata (types, base stats, gender)."""
    plain = _plain(source)
    _require(set(plain) == {'metadata', 'universes', 'move_metadata', 'species_metadata'},
             f'a port source has other fields than this binding knows: {sorted(plain)}')
    plain['metadata'] = {key: item for key, item in plain['metadata'].items() if key not in _CHECKOUT_FIELDS}
    plain['universes'] = [[key, plain['universes'][key]] for key in source.universes]
    return plain


def source_payload_sha256(source: Any) -> str:
    """The sha256 of ``source_payload`` (canonical JSON): the ``payload_sha256`` a port entry records."""
    return _sha(source_payload(source))


# --------------------------------------------------------------------------------------------------------- set lists

class ListedSet(NamedTuple):
    """One listed set: species key, level, sorted move ids, ability id, item id. NOT AN AUTHORITY: a single row cannot be
    shown to be registered on its own. Its key identifies its content; whether it belongs to a version is established only
    by the set list that holds it, which is checked. Its methods check its stored form (``check_listed_set``)."""
    species: str
    level: int
    moves: tuple[str, ...]
    ability: str
    item: str

    @property
    def key(self) -> str:
        check_listed_set(self)
        return set_key(self.species, self.level, self.moves, self.ability, self.item)

    def __eq__(self, other: Any) -> bool:
        check_listed_set(self)
        if type(other) is not ListedSet:
            _require(not _tuple_derived(other), 'a listed set is compared only with a listed set')
            return False
        check_listed_set(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not ListedSet.__eq__(self, other)   # the validated equality, never dispatched on self

    def __hash__(self) -> int:
        check_listed_set(self)
        return tuple.__hash__(self)


LISTED_SET_FIELDS = ('species', 'level', 'moves', 'ability', 'item')
SET_LIST_FIELDS = ('version', 'sets', 'weights', 'prior', 'contexts', 'source', 'enumeration')


def check_listed_set(s: Any) -> Any:
    """A listed set, in the entry's order: exact type, exact length, the exact type of every field (str; level an int;
    moves a tuple of str), then the stored values, before any key is derived from them: a canonical species id, a level
    of 1 to 100, one to four canonical move ids, sorted and distinct, a canonical ability id, and an item that is empty or
    a canonical id (the enumeration file's own rules). Returns it."""
    _require(type(s) is ListedSet, 'a listed set is a ListedSet')
    _require(tuple.__len__(s) == len(LISTED_SET_FIELDS), f'a listed set has exactly {len(LISTED_SET_FIELDS)} fields')
    for field, kind in (('species', str), ('level', int), ('moves', tuple), ('ability', str), ('item', str)):
        _require(type(getattr(s, field)) is kind, f'listed set {field}: an exact {kind.__name__} is required')
    _require(all(type(m) is str for m in s.moves), 'listed set moves: each an exact str')
    _require(1 <= s.level <= 100, 'listed set level: 1 to 100')
    _require(_ID.fullmatch(s.species) is not None, 'listed set species: a canonical id')
    _require(1 <= len(s.moves) <= 4, 'listed set moves: one to four')
    _require(all(_ID.fullmatch(m) is not None for m in s.moves), 'listed set moves: canonical ids')
    _require(list(s.moves) == sorted(set(s.moves)), 'listed set moves: sorted and distinct')
    _require(_ID.fullmatch(s.ability) is not None, 'listed set ability: a canonical id')
    _require(s.item == '' or _ID.fullmatch(s.item) is not None, 'listed set item: empty or a canonical id')
    return s


_LIST_NAMES = MappingProxyType({'SetList': 'a set list', 'CandidateSetList': 'a candidate set list'})


def _check_built(result: Any, list_type: type) -> Any:
    """A built set list, in the checklist's order: exact type, exact length, its entry (registered: ``_require_registered``; a candidate: ``_validate_entry``), each table
    an exact read-only mapping, the source (None or exactly a randbat source); then the contents: every mapping non-empty
    and keyed by exact str; the sets' rows non-empty tuples of checked listed sets (``check_listed_set``) under their own
    species key; the weights and the prior keyed by exactly the sets' species (each table in its own order), with one column and one probability per listed set;
    for a port list, the sets exactly the source's species and row counts; and finally the computed row census, the
    team-context counts and the prior against the entry's ``rows_sha256``, ``contexts_sha256`` and ``prior_sha256``.
    The weight table is held to the entry's ``table_sha256`` literal (every species, ordered variant ids, denominator and
    context row), its variant ids to the listed sets (enumeration) or the source (port), in order, and no weight may be
    negative. A port list's entry must equal the default entry, constructed anew; an enumeration list carries its
    enumeration file, which is validated again (its own hash recomputed) and must be the entry's file and build.
    Returns it."""
    from .generator_weights import SpeciesWeights
    from .randbat import Gen3RandbatSource
    what = _LIST_NAMES[list_type.__name__]
    _require(type(result) is list_type, f'{what} is a {list_type.__name__}')
    _require(tuple.__len__(result) == len(SET_LIST_FIELDS), f'{what} has exactly {len(SET_LIST_FIELDS)} fields')
    if list_type is SetList:
        _require_registered(result.version)   # a registered list holds the registry's own entry
    else:
        _validate_entry(result.version, CandidateVersion)
        _require(result.version.origin == 'enumeration', 'a candidate set list is authored from an enumeration file')
    for field in ('sets', 'weights', 'prior', 'contexts'):
        _require(type(getattr(result, field)) is MappingProxyType, f'set list {field}: a read-only mapping is required')
    _require(result.source is None or type(result.source) is Gen3RandbatSource,
             'set list source: None or a randbat source is required')
    _require(result.enumeration is None or type(result.enumeration) is MappingProxyType,
             'set list enumeration: None or a read-only enumeration file is required')
    _require((result.version.origin == 'port' and result.source is not None and result.enumeration is None)
             or (result.version.origin == 'enumeration' and result.source is None and result.enumeration is not None),
             'set list: a port list carries its source, an enumeration list its enumeration file')
    if result.source is not None:
        # A port list's entry and source first, before any of the source's species or variants is read: the default entry
        # constructed anew, the source's shape (exact types down to each variant), its whole payload, and its rows.
        _require(tuple.__eq__(result.version, _default_entry()), 'set list version: a port list holds only the default entry')
        _check_port_source_shape(result.source)
        _require(source_payload_sha256(result.source) == result.version.payload_sha256,
                 'set list source: its contents are not the version\'s (payload_sha256)')
        _require(type(result.sets) is MappingProxyType and list(result.sets.items()) == list(_port_sets(result.source).items()),
                 'set list sets: not exactly the source\'s species and rows, in order')
    for field in ('sets', 'weights', 'prior', 'contexts'):
        table = getattr(result, field)
        _require(len(table) > 0, f'set list {field}: a non-empty mapping is required')
        _require(all(type(key) is str for key in table), f'set list {field}: keys are exact str')
    for key, rows in result.sets.items():
        _require(type(rows) is tuple and len(rows) > 0, 'set list sets: each species a non-empty tuple of listed sets')
        for row in rows:
            check_listed_set(row)
            _require(row.species == key, f'set list sets: a listed set of {row.species!r} under the key {key!r}')
    species = list(result.sets)
    for field in ('weights', 'prior'):
        _require(set(getattr(result, field)) == set(species), f'set list {field}: keyed exactly like the sets')
    for key in species:
        weights, prior, count = result.weights[key], result.prior[key], len(result.sets[key])
        _require(type(weights) is SpeciesWeights and type(weights.variant_ids) is tuple and len(weights.variant_ids) == count,
                 'set list weights: each species a SpeciesWeights with one column per listed set')
        _require(type(weights.denominator) is int and weights.denominator > 0 and all(type(i) is str for i in weights.variant_ids)
                 and type(weights.contexts) is tuple and len(weights.contexts) == CONTEXTS
                 and all(type(row) is tuple and len(row) == count and all(type(w) is int for w in row)
                         and sum(row) == weights.denominator for row in weights.contexts),
                 'set list weights: an exact int denominator, str variant ids and 16 exact-int rows summing to it')
        _require(type(prior) is tuple and len(prior) == count and all(type(p) is Fraction for p in prior),
                 'set list prior: each species one Fraction per listed set')
        _require(all(w >= 0 for row in weights.contexts for w in row), 'set list weights: a negative weight')
        expected = (tuple(v.variant_id for v in result.source.universes[key].variants) if result.source is not None
                    else tuple(row.key for row in result.sets[key]))
        _require(weights.variant_ids == expected, 'set list weights: variant ids are not the listed sets\' identities, in order')
    _require(_weights_commitment(result.weights) == result.version.table_sha256,
             'set list weights: the stored table is not the version\'s (table_sha256)')
    if result.source is None:
        payload = _thawed(result.enumeration, 'set list enumeration')
        validate_enumeration(payload)
        _require(payload['sha256'] == result.version.source_hash
                 and (payload['showdown_commit'], payload['executed_sha256'], payload['sets_sha256'])
                 == (result.version.showdown_commit, result.version.executed_sha256, result.version.sets_sha256),
                 'set list enumeration: not the version\'s file or build')
    _require(_raw_census(result)['source_rows_sha256'] == result.version.rows_sha256, 'the row census is not the version\'s')
    _require(contexts_sha256(_thawed(result.contexts)) == result.version.contexts_sha256,
             'set list contexts: not the version\'s team-context counts')
    _require(hashlib.sha256(prior_bytes(result.prior)).hexdigest() == result.version.prior_sha256,
             'set list prior: not the version\'s prior')
    return result


def _thawed(value: Any, what: str = 'set list contexts') -> Any:
    """A plain copy of a read-only value (read-only mappings to dicts, tuples to lists), for hashing as the original JSON.
    Only those two containers and JSON scalars, matched exactly, are accepted: a mutable list or dict, a subclass or any
    other type nested inside is refused."""
    if type(value) is MappingProxyType:
        _require(all(type(key) is str for key in value), f'{what}: a nested key that is not an exact str')
        return {key: _thawed(item, what) for key, item in value.items()}
    if type(value) is tuple:
        return [_thawed(item, what) for item in value]
    _require(_is(value, _SCALARS), f'{what}: a nested value of type {type(value).__name__}')
    return value


def _check_port_source_shape(source: Any) -> None:
    """A port source's shape, by exact type, before any species or variant of it is read: its metadata, a dict of species
    universes keyed by exact str, each universe a tuple of variants, each variant exactly a randbat variant."""
    from .randbat import Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
    universes = source.universes
    _require(type(source.metadata) is RandbatSourceMetadata and type(universes) is dict and len(universes) > 0
             and all(type(key) is str and type(universe) is Gen3RandbatSpeciesUniverse and type(universe.variants) is tuple
                     and len(universe.variants) > 0 and all(type(v) is Gen3RandbatVariant for v in universe.variants)
                     for key, universe in universes.items()),
             'set list source: a malformed source (metadata, species universes or variants of another shape)')


def _port_sets(source: Any) -> Any:
    """The listed sets of a port source: per species in source order, each variant as species key, level, sorted move ids,
    ability id and item id."""
    return MappingProxyType({key: tuple(ListedSet(key, v.level, tuple(sorted(_id(m) for m in v.moves)), _id(v.ability),
                                                  _id(v.item)) for v in universe.variants)
                             for key, universe in source.universes.items()})


def _raw_census(result: Any) -> dict[str, Any]:
    if result.source is not None:
        from .v5_contract import source_variant_census
        return source_variant_census(result.source)
    return _enumeration_census(result.version, result.sets)


class SetList(NamedTuple):
    """A REGISTERED version's set list (a named tuple), an output of ``build_set_list``. Its methods first check it in full
    (``_check_built``), including that its entry is the registry's own. Per species, in list order: the listed sets, the exact per-context integer weights
    (``generator_weights.SpeciesWeights``, whose variant ids are the port's variant ids or, for an enumeration, the set
    keys) and the prior; the team-context counts the prior mixes, as a deep read-only copy; ``source``, the port's randbat
    source (``port`` only)."""
    version: SetVersion
    sets: Mapping[str, tuple[ListedSet, ...]]
    weights: Mapping[str, Any]
    prior: Mapping[str, tuple[Fraction, ...]]
    contexts: Mapping[str, Any]
    source: Any = None
    enumeration: Any = None

    def census(self) -> dict[str, Any]:
        """The row census. For ``port`` it is ``v5_contract.source_variant_census`` of the source, unchanged; for an
        enumeration the same fields, bound to the enumeration's ordered set keys. The set list is checked first
        (``_check_built``, which also holds every digest and literal of the registered entry)."""
        _check_built(self, SetList)
        return _raw_census(self)

    def __eq__(self, other: Any) -> bool:
        _check_built(self, SetList)
        if type(other) is not SetList:
            _require(not _tuple_derived(other), 'a set list is compared only with a set list')
            return False
        _check_built(other, SetList)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not SetList.__eq__(self, other)   # the validated equality, never dispatched on self

    def __hash__(self) -> int:
        _check_built(self, SetList)
        return tuple.__hash__(self)   # a valid set list holds read-only mappings, so this raises TypeError (unhashable)


class CandidateSetList(NamedTuple):
    """An AUTHORED set list (``author_set_list``): the same fields as a registered set list, a distinct type with no
    shared base, which no registered function accepts. Its census has a distinct name (``candidate_census``)."""
    version: CandidateVersion
    sets: Mapping[str, tuple[ListedSet, ...]]
    weights: Mapping[str, Any]
    prior: Mapping[str, tuple[Fraction, ...]]
    contexts: Mapping[str, Any]
    source: Any = None
    enumeration: Any = None

    def candidate_census(self) -> dict[str, Any]:
        _check_built(self, CandidateSetList)
        return {'candidate': True, **_raw_census(self)}

    def __eq__(self, other: Any) -> bool:
        _check_built(self, CandidateSetList)
        if type(other) is not CandidateSetList:
            _require(not _tuple_derived(other), 'a candidate set list is compared only with a candidate set list')
            return False
        _check_built(other, CandidateSetList)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not CandidateSetList.__eq__(self, other)   # the validated equality, never dispatched on self

    def __hash__(self) -> int:
        _check_built(self, CandidateSetList)
        return tuple.__hash__(self)


def _enumeration_census(version: SetVersion, sets: Mapping[str, tuple[ListedSet, ...]]) -> dict[str, Any]:
    counts = tuple((name, len(rows)) for name, rows in sets.items())
    largest = max(count for _, count in counts)
    rows = [[name, [s.key for s in listed]] for name, listed in sets.items()]
    return dict(source_hash=version.source_hash, species=len(counts), variant_rows=sum(c for _, c in counts),
                maximum=largest, maximum_species=tuple(name for name, count in counts if count == largest),
                species_variants=counts, species_over_capacity=tuple((n, c) for n, c in counts if c > MAX_SETS),
                source_rows_sha256=_sha(dict(source_hash=version.source_hash, showdown_commit=version.showdown_commit,
                                             executed_sha256=version.executed_sha256, ordered_set_keys=rows)))


def build_set_list(name_or_index: Any, *, showdown_root: Any = None) -> SetList | None:
    """Registered path, the boundary: the set list of a committed registry entry, given by name or index (None for
    index 0), loaded, derived and checked here against every hash and literal the entry records.

    The registry holds port versions only (April). ``showdown_root`` must be a built checkout of the entry's pinned
    commit: its table and generator files (byte for byte), its git commit when Git metadata is present, and its executed
    generator build are checked against the pin, and its source is loaded fresh (no source cache is read or written).
    Without Git metadata, the content verification alone is accepted. A root with an altered file, or whose Git metadata
    names another commit, refuses. When
    ``showdown_root`` is None the build refuses: there is no default checkout."""
    version = registered_version(name_or_index)
    if version is None:
        return None
    _require(version.origin == 'port', 'the registered path builds port versions only')
    _require(showdown_root is not None, 'showdown_root is required: a registered version is built from a checkout of its '
                                        'pinned commit (None refuses)')
    return _port_set_list(version, showdown_root)


def _enumeration_payload(enumeration: Any) -> dict[str, Any]:
    """An enumeration payload given as itself (exactly a dict) or as the path of its file (exactly a str or a Path)."""
    if type(enumeration) is dict:
        return enumeration
    _require(_is(enumeration, _PATHS), 'an enumeration is a payload (a dict) or the path of its file')
    return load_enumeration(enumeration)


def _fresh_port_source(pin: Any, showdown_root: Any) -> Any:
    """The pin's randbat source, loaded fresh from a checkout whose files, commit (when Git metadata is present) and
    executed build are the pin's (the checks ``search_tables.load_source`` makes), never from the on-disk source cache: a cached object is accepted there on
    its embedded hash, which does not bind its universes or dex metadata."""
    from . import search_tables as ST
    from .randbat import Gen3RandbatSource
    try:
        root = ST._resolve(showdown_root, f'search-table pin {pin.name}')
        ST.verify_root(pin.name, root)
        executed = ST.executed_digest(root)
    except ST.SearchTableError as error:
        raise SetVersionError(f'the checkout is not the version\'s pinned commit and files ({error})') from None
    _require(executed == pin.executed_sha256, 'the checkout\'s executed generator build is not the version\'s')
    try:
        return Gen3RandbatSource.from_showdown_root(root, rules=pin.rules, use_cache=False)
    except Exception as error:
        raise SetVersionError(f'the checkout does not load ({type(error).__name__})') from None


def _port_set_list(version: SetVersion, showdown_root: Any) -> SetList:
    from . import search_tables as ST
    from .generator_weights import load_generator_weights
    from .set_posterior_tables import k1_prior, load_p1_contexts
    pin = ST.search_table_pin(ST.DEFAULT_SEARCH_TABLES)
    # The default entry exactly (index, name and every hash, against a newly constructed expected value, not the registered
    # object), and the default search-table pin's build.
    _require(tuple.__eq__(version, _default_entry()) and (version.showdown_commit, version.executed_sha256, version.sets_sha256, version.source_hash)
             == (pin.showdown_commit, pin.executed_sha256, pin.sets_sha256, pin.source_hash),
             'only the default version is built by the rule port')
    # Files, commit and executed build as the search-table loader checks them, then a fresh load (no cache), whose source
    # hash and whole payload must be the entry's.
    source = _fresh_port_source(pin, showdown_root)
    _require(source.metadata.source_hash == version.source_hash, 'the port source is not the version\'s')
    _require(source_payload_sha256(source) == version.payload_sha256,
             'the port source\'s contents (species universes or dex metadata) are not the version\'s')
    table = load_generator_weights(source)
    _require(table.provenance == version.weights_sha256, 'the weight table is not the version\'s')
    counts = load_p1_contexts()
    _require(contexts_sha256(counts) == version.contexts_sha256, 'the team-context counts are not the version\'s')
    try:
        prior = k1_prior(source, table=table, contexts=counts, expected_sha256=version.prior_sha256)
    except ValueError as error:
        raise SetVersionError(f'the prior is not the version\'s ({error})') from None
    sets = _port_sets(source)
    result = SetList(version, sets, table.species, MappingProxyType(prior), _frozen(counts), source, None)
    _check_built(result, SetList)   # every table and its contents, and every digest and literal of the entry
    return result


# --------------------------------------------------------------------------------------------------------- enumeration files

def load_enumeration(path: Any) -> dict[str, Any]:
    """An exact-enumeration file, strictly parsed (no duplicate keys, finite numbers, bounded size and depth) and
    validated (``validate_enumeration``)."""
    from . import search_tables as ST
    try:
        payload = ST._strict_json(ST._read_bytes(Path(path), 'enumeration file'), 'enumeration file')
    except ST.SearchTableError as error:
        raise SetVersionError(str(error)) from None
    validate_enumeration(payload)
    return payload


def _decimal(value: Any, *, positive: bool = False) -> bool:
    return type(value) is str and _DECIMAL.fullmatch(value) is not None and (not positive or value != '0')


def validate_enumeration(payload: Any) -> None:
    """Refuses unless the payload is a complete, self-consistent enumeration: its self-hash, provenance fields, and per
    species 1..64 distinct well-formed sets in set-key order, one positive denominator, distinct per-context weight rows
    that each sum to it, 16 context indices that use every row, and every listed set generated in some context."""
    _require(type(payload) is dict and tuple(payload) == ENUMERATION_FIELDS, 'enumeration: fields')
    body = {k: v for k, v in payload.items() if k != 'sha256'}
    digest = hashlib.sha256(json.dumps(body, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    _require(payload['sha256'] == digest, 'enumeration: hash mismatch')
    _require(payload['schema'] == ENUMERATION_SCHEMA and payload['probability_model'] == PROBABILITY_MODEL
             and payload['context_keys'] == list(CONTEXT_KEYS) and payload['complete'] is True, 'enumeration: schema')
    _require(type(payload['showdown_commit']) is str and _HEX40.fullmatch(payload['showdown_commit']) is not None,
             'enumeration: commit')
    for field in ('executed_sha256', 'sets_sha256', 'compiler_sha256', 'recorder_sha256'):
        _require(type(payload[field]) is str and _HEX64.fullmatch(payload[field]) is not None, f'enumeration: {field}')
    species = payload['species']
    _require(type(species) is dict and species, 'enumeration: species')
    for name, row in species.items():
        what = f'enumeration: {name}'
        _require(type(name) is str and _ID.fullmatch(name) is not None, f'{what}: species key')
        _require(type(row) is dict and tuple(row) == ('sets', 'denominator', 'rows', 'contexts'), f'{what}: fields')
        sets, rows, contexts = row['sets'], row['rows'], row['contexts']
        _require(type(sets) is list and 0 < len(sets) <= MAX_SETS, f'{what}: 1..{MAX_SETS} sets')
        keys = []
        for item in sets:
            _require(type(item) is list and len(item) == 4, f'{what}: set shape')
            level, moves, ability, held = item
            _require(type(level) is int and 1 <= level <= 100, f'{what}: level')
            _require(type(moves) is list and 1 <= len(moves) <= 4 and all(type(m) is str and _ID.fullmatch(m) for m in moves)
                     and moves == sorted(set(moves)), f'{what}: moves')
            _require(type(ability) is str and _ID.fullmatch(ability) is not None, f'{what}: ability')
            _require(type(held) is str and (held == '' or _ID.fullmatch(held) is not None), f'{what}: item')
            keys.append(set_key(name, level, moves, ability, held))
        _require(len(set(keys)) == len(keys), f'{what}: sets are distinct')
        _require(keys == sorted(keys), f'{what}: sets are in set-key order')
        _require(_decimal(row['denominator'], positive=True), f'{what}: denominator')
        denominator = int(row['denominator'])
        _require(type(rows) is list and rows, f'{what}: weight rows')
        for weights in rows:
            _require(type(weights) is list and len(weights) == len(sets) and all(_decimal(w) for w in weights)
                     and sum(int(w) for w in weights) == denominator, f'{what}: weight row')
        _require(len({tuple(w) for w in rows}) == len(rows), f'{what}: weight rows are distinct')
        _require(type(contexts) is list and len(contexts) == CONTEXTS
                 and all(type(c) is int and 0 <= c < len(rows) for c in contexts)
                 and set(contexts) == set(range(len(rows))), f'{what}: context rows')
        _require(all(any(w[i] != '0' for w in rows) for i in range(len(sets))), f'{what}: a listed set is never generated')


def _validate_contexts(version: SetVersion, contexts: Any) -> None:
    from . import search_tables as ST
    _require(type(contexts) is dict and 'sha256' not in contexts, 'team-context counts: a payload without its sha256')
    try:
        ST._validate_p1_contexts(contexts, 'team-context counts')
    except ST.SearchTableError as error:
        raise SetVersionError(str(error)) from None
    _require(contexts['showdown_commit'] == version.showdown_commit and contexts['executed_sha256'] == version.executed_sha256,
             'team-context counts: bound to another generator build')
    _require(contexts_sha256(contexts) == version.contexts_sha256, 'team-context counts: not the version\'s')


def _enumeration_tables(payload: Mapping[str, Any]):
    from .generator_weights import SpeciesWeights
    sets, weights = {}, {}
    for name, row in payload['species'].items():
        listed = tuple(ListedSet(name, level, tuple(moves), ability, item) for level, moves, ability, item in row['sets'])
        rows = [tuple(int(w) for w in r) for r in row['rows']]
        sets[name] = listed
        weights[name] = SpeciesWeights(int(row['denominator']), tuple(s.key for s in listed),
                                       tuple(rows[c] for c in row['contexts']))
    return MappingProxyType(sets), MappingProxyType(weights)


def _require_coverage(weights: Mapping[str, Any], contexts: Mapping[str, Any]) -> None:
    dependent = {key for key, row in weights.items() if any(c != row.contexts[0] for c in row.contexts)}
    _require(set(contexts['counts']) == dependent,
             'team-context counts: they must cover exactly the context-dependent species')


def _k1(weights: Mapping[str, Any], contexts: Mapping[str, Any], expected: str) -> dict[str, tuple[Fraction, ...]]:
    """The default prior recipe, set_posterior_tables.k1_prior itself, over a weight table keyed like the version's list;
    refused unless it hashes to `expected`."""
    from .set_posterior_tables import k1_prior
    _require_coverage(weights, contexts)
    try:
        return k1_prior(SimpleNamespace(universes=dict.fromkeys(weights)), table=SimpleNamespace(species=weights),
                        contexts=contexts, expected_sha256=expected)
    except ValueError as error:
        raise SetVersionError(f'the prior is not the version\'s ({error})') from None


def _k1_hash(weights: Mapping[str, Any], contexts: Mapping[str, Any]) -> str:
    """For authoring an entry only: the hash of the k1_prior recipe, written out (k1_prior itself refuses without a
    recorded hash). author_enumeration_version then rebuilds the prior through k1_prior with this hash, so the two must agree."""
    from . import set_posterior_law as LAW
    _require_coverage(weights, contexts)
    prior = {}
    for key, row in weights.items():
        if all(c == row.contexts[0] for c in row.contexts):
            prior[key] = tuple(Fraction(w, row.denominator) for w in row.contexts[0])
            continue
        counts = contexts['counts'][key]
        total = sum(counts)
        prior[key] = tuple(sum(Fraction(counts[c], total) * Fraction(row.contexts[c][v], row.denominator)
                               for c in range(CONTEXTS)) for v in range(len(row.variant_ids)))
    return LAW.prior_sha256(prior)


def author_set_list(candidate: Any, *, enumeration: Any, contexts: Mapping[str, Any]) -> CandidateSetList:
    """Authoring path: a candidate entry's set list, built from its enumeration file (a path, or a payload from
    ``load_enumeration``) and its team-context counts (the payload without its ``sha256`` field), and checked against
    every hash and literal the candidate records. The result is a ``CandidateSetList``, which no registered function
    accepts."""
    _validate_entry(candidate, CandidateVersion)
    _require(candidate.origin == 'enumeration', 'a candidate set list is authored from an enumeration file')
    version, payload = candidate, _enumeration_payload(enumeration)
    validate_enumeration(payload)
    _require(payload['sha256'] == version.source_hash, 'the enumeration file is not the version\'s')
    _require((payload['showdown_commit'], payload['executed_sha256'], payload['sets_sha256'])
             == (version.showdown_commit, version.executed_sha256, version.sets_sha256),
             'the enumeration file was recorded from another generator build')
    _validate_contexts(version, contexts)
    sets, weights = _enumeration_tables(payload)
    prior = _k1(weights, contexts, version.prior_sha256)
    _require(all(p > 0 for row in prior.values() for p in row), 'a generated set has no prior weight')
    result = CandidateSetList(version, sets, weights, MappingProxyType(prior), _frozen(contexts), None, _frozen(payload))
    _check_built(result, CandidateSetList)   # every table and its contents, and every digest and literal of the candidate
    return result


def author_enumeration_version(index: int, name: str, enumeration: Any, contexts: Mapping[str, Any]) -> CandidateVersion:
    """Authoring path: a candidate entry authored from a validated enumeration file and its team-context counts: every hash is computed
    from those files. Use it to write a new entry, not to verify one (``author_set_list`` checks a candidate's list).

    It refuses a file that fails ``validate_enumeration`` and counts of another build or that do not cover exactly the
    context-dependent species. It cannot see what is missing from a well-formed file: a removed species, species in
    another order, or a removed set with the denominator repaired all author an entry (the pinned entry of the original
    file refuses each of them). Completeness of a new file needs an independent census or a re-execution of the recorder.
    The candidate's ``table_sha256`` is computed here once, from the file's weight table; a registered entry carries it
    as a literal committed to the registry source, which every check of a built list holds the stored table to."""
    payload = _enumeration_payload(enumeration)
    validate_enumeration(payload)
    _require(type(contexts) is dict and 'sha256' not in contexts, 'team-context counts: a payload without its sha256')
    draft = dict(index=index, name=name, origin='enumeration', showdown_commit=payload['showdown_commit'],
                 executed_sha256=payload['executed_sha256'], sets_sha256=payload['sets_sha256'],
                 source_hash=payload['sha256'], weights_sha256=payload['sha256'], contexts_sha256=contexts_sha256(contexts),
                 payload_sha256=payload['sha256'])
    probe = candidate_version(**draft, rows_sha256='0' * 64, prior_sha256='0' * 64, table_sha256='0' * 64)
    _validate_contexts(probe, contexts)
    sets, weights = _enumeration_tables(payload)
    prior_hash = _k1_hash(weights, contexts)
    _k1(weights, contexts, prior_hash)   # the written-out recipe must be k1_prior's
    rows = _enumeration_census(probe, sets)['source_rows_sha256']
    return candidate_version(**draft, rows_sha256=rows, prior_sha256=prior_hash, table_sha256=_weights_commitment(weights))
