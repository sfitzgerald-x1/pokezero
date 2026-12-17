"""GPU-engine-side contract guard and positive ordinary-preparation admission.

Enforces two host-admission boundaries before any operational training, collection,
evaluation, or search program is constructed or cached:

1. Exact-type refusal of the table-gate regression fixture types
   (``gpu_engine.table_gate_fixture.RegressionFixtureWorld`` and ``RegressionPrepared``)
   with ``FixtureWorldNotAdmitted`` BEFORE reading any mechanics revision.
2. Positive admission of ``ENGINE_MECHANICS_REVISION`` (refusing any undeclared April
   contract/archive, any non-``ENGINE_MECHANICS_REVISION`` revision, any mixed
   April-sets/December-mechanics pairing, any rewrapped ``Prepared``, any substituted or
   mutated table under a retained binding, and any un-admitted raw table pair) with
   ``EngineMechanicsMismatch``.
3. Gen 3 batch B00: refusal of any pool (``build_admitted_prepared``) or player-built team
   (``require_ported_team``) carrying a move, ability or item outside the fail-closed ported list
   ``gpu_engine/ported/*.json`` (``gpu_engine.ported``) with ``UnportedMechanics``; ``ported_findings`` is the
   non-raising form for live play. The diagnostic harnesses (``move_proof``, ``effect_probe``) build their own
   battles and stay able to run unported moves. ``require_prepared_pool`` makes every operational consumer of a pool
   beside a ``Prepared`` (``RuntimeBackend``, ``device_rollout_truth.reconstruct``) use the verified pool the
   ``Prepared`` was admitted with, so a replacement pool cannot carry unported members past admission.
4. Gen 3 batch A3: ``compile_admitted_tables`` replaces the engine entry table's Trace copy mask with the admitted rule
   (``engine_trace_callbacks.with_admitted_trace_copy``) right after ``transition.tables_from_metadata``, before any
   digest, registration or public-event binding; ``compile_admitted_observation_tables`` refuses a catalog whose rule
   gives a different mask.

Dependency-free at import time (stdlib only): JAX and Torch are never imported here.
All mechanics-revision reads delegate exclusively to the declared accessors:
- ``ActorContract`` class methods (rule 9b) and ``ActorContract.mechanics_revision``;
- ``pokezero.mechanics_revision.read_declaration(metadata, context=...)``;
- ``gpu_engine.v5_live_protocol.archive_mechanics_revision(path)``;
- ``factory.contract.mechanics_revision``;
- ``gpu_engine.v5_model.load(..., expected_mechanics_revision=ENGINE_MECHANICS_REVISION)``.

Generic numerical kernels (``transition.step_with_public``, ``engine_device_observation.encode``)
carry no fixture flag and no contract comparison: enforcement lives at host admission.

Scope and named gaps:
- The GPU engine implements December mechanics (``ENGINE_MECHANICS_REVISION``) only; April-world
  GPU work runs from its frozen April tree. Loading and serving existing model files and the April
  champion's owning-service factory (``v5_live_protocol.load_factory``, ``v5_model.load``,
  ``live_protocol_bridge.OwningActorFactory``, ``live_protocol_actor.JaxBackend`` / ``PythonBackend``)
  remain unchanged with no December requirement.
- Named gap (construction-time admission): admission is verified at host construction
  (``RefillCollector.__init__``, ``make_batch``, ``Search.__init__``, etc.); trusted in-process
  callers own post-construction immutability of retained collector/evaluator attributes and
  matching ``champion_opponent`` tables with ``make_batch``'s ``opponent_tables``.
- Named gap (retired offline probe): ``gpu_engine/device_d_cost.py`` is a retired offline arm-D
  diagnostic probe on the December tree (its ``v5_device_teacher.Provider`` still guards table
  construction, and the module is excluded from nightly runs).
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
from pathlib import Path
import sys
import threading
from types import MappingProxyType
from typing import Any, NamedTuple
import weakref

from .mechanics_pin import ENGINE_MECHANICS_REVISION


class EngineMechanicsMismatch(ValueError):
    """Named refusal when a contract, runtime, pool, factory, archive, preparation, or
    raw table pair enters the GPU engine without positive ``ENGINE_MECHANICS_REVISION``
    ordinary admission (including any undeclared April contract/archive)."""


class UnportedMechanics(EngineMechanicsMismatch):
    """Named refusal (Gen 3 batch B00) when a pool or team carries a move, ability or item that the fail-closed
    ported list (``gpu_engine.ported``) does not admit, or that one of its conditional rules refuses. ``context`` is
    the admitting entry point; ``findings`` holds every ``ported.Finding`` (team, slot, kind, id, rule)."""

    def __init__(self, message: str, *, context: str, findings: tuple = ()):
        super().__init__(message)
        self.context = context
        self.findings = tuple(findings)


class FixtureWorldNotAdmitted(ValueError):
    """Named refusal when ``gpu_engine.table_gate_fixture.RegressionFixtureWorld`` or
    ``RegressionPrepared`` enters any GPU-engine entry point (refused by exact type
    before reading any mechanics revision)."""


_FIXTURE_TYPE_NAMES: tuple[str, ...] = ('RegressionFixtureWorld', 'RegressionPrepared')


class _TablePairRecord(NamedTuple):
    mechanics_revision: str
    set_source: str
    source_hash: str
    metadata_sha256: str
    engine_digest: str
    observation_digest: str


class _EngineTableRecord(NamedTuple):
    mechanics_revision: str
    metadata_sha256: str
    engine_digest: str


class _PreparedAdmissionRecord(NamedTuple):
    mechanics_revision: str
    set_source: str
    source_hash: str
    source_commit: str
    catalog_id: int
    pool_sha256: str
    metadata_sha256: str
    canonical_metadata_sha256: str
    source_binding_sha256: str
    category_sha256: str
    category_size: int
    engine_digest: str
    observation_digest: str
    # Gen 3 batch B00 (appended): the ported list's PORTED_DIGEST at admission ('' = none recorded: refused).
    ported_digest: str = ''


_ADMISSION_LOCK = threading.RLock()
# Private write-once multi-association content-digest registries populated ONLY by
# compile_admitted_tables / compile_admitted_observation_tables / build_admitted_prepared.
# Keyed by full verified association so a second legitimate build with the same engine or pair
# content digest under different metadata never overwrites an earlier verified association.
_ADMITTED_ENGINE_TABLES: dict[tuple[str, str, str], _EngineTableRecord] = {}
_ADMITTED_TABLE_PAIRS: dict[tuple[str, str], dict[tuple[str, str, str], _TablePairRecord]] = {}
_ADMITTED_PREPARED: dict[int, tuple[weakref.ReferenceType, _PreparedAdmissionRecord]] = {}
# Gen 3 B00 amendment: the ConstructorPool.receipt_sha256 each Prepared was admitted with, written only by
# build_admitted_prepared and read only by require_prepared_pool. A separate registry, so _PreparedAdmissionRecord keeps
# its fields. _STUB_ADMITTED_POOL marks the one diagnostic exception (see require_prepared_pool).
_ADMITTED_PREPARED_POOLS: dict[int, tuple[weakref.ReferenceType, str | None]] = {}
_STUB_ADMITTED_POOL = None


def _hex(value: Any, size: int) -> bool:
    return type(value) is str and len(value) == size and all(c in '0123456789abcdef' for c in value)


def _engine_pin() -> str:
    pin = ENGINE_MECHANICS_REVISION
    if not _hex(pin, 40):
        raise EngineMechanicsMismatch('GPU engine mechanics pin is malformed')
    return pin


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def _regression_fixture_types() -> tuple[type, ...]:
    """Exact regression-fixture classes from ``gpu_engine.table_gate_fixture`` if present."""
    module = sys.modules.get('gpu_engine.table_gate_fixture')
    if module is None:
        try:
            module = importlib.import_module('gpu_engine.table_gate_fixture')
        except ModuleNotFoundError as exc:
            if exc.name in ('gpu_engine.table_gate_fixture', 'gpu_engine'):
                return ()
            raise
    found = []
    for name in _FIXTURE_TYPE_NAMES:
        cls = getattr(module, name, None)
        if type(cls) is type:
            found.append(cls)
    return tuple(found)


def refuse_regression_fixture_world(*values: Any, context: str) -> None:
    """Refuse ``RegressionFixtureWorld`` and ``RegressionPrepared`` by exact type before
    reading any revision. Takes no allow parameter of any kind."""
    classes = _regression_fixture_types()
    if not classes:
        return
    for value in values:
        vtype = type(value)
        if any(vtype is cls for cls in classes):
            raise FixtureWorldNotAdmitted(
                f'{context}: {vtype.__name__} is a registered regression fixture '
                f'and is not admitted into the GPU engine')


def _table_content_digest(value: Any, *, context: str) -> str:
    """Deterministic SHA-256 over the full structural and numerical content of a compiled
    engine or observation table object. Recomputed on every admission check so substituted
    tables or in-place array mutations under a retained binding are always caught."""
    import numpy as np
    jax = sys.modules.get('jax')
    hasher = hashlib.sha256()
    active: set[int] = set()

    def write(tag: bytes, payload: bytes) -> None:
        hasher.update(tag)
        hasher.update(len(payload).to_bytes(8, 'big'))
        hasher.update(payload)

    def walk(node: Any, path: str) -> None:
        if node is None:
            write(b'N', path.encode())
            return
        ntype = type(node)
        if ntype is bool:
            write(b'B', (path + ':' + ('1' if node else '0')).encode())
            return
        if ntype is int:
            write(b'I', (path + ':' + str(node)).encode())
            return
        if ntype is float:
            write(b'F', (path + ':' + repr(node)).encode())
            return
        if ntype is str:
            write(b'S', (path + ':' + node).encode())
            return
        if ntype is bytes:
            write(b'Y', path.encode() + b':' + node)
            return
        if jax is not None and isinstance(node, jax.core.Tracer):
            raise EngineMechanicsMismatch(f'{context}: traced table array at {path} cannot be host-admitted')
        is_jax_array = jax is not None and isinstance(node, jax.Array)
        if is_jax_array or isinstance(node, (np.ndarray, np.generic)):
            host = jax.device_get(node) if is_jax_array else node
            # Preserve exact rank (rank-0 scalars stay shape (); np.ascontiguousarray would
            # promote rank-0 to shape (1,) and collide scalars with length-1 vectors).
            arr = np.array(host, order='C', copy=True)
            header = f'{path}:{arr.dtype.str}:{arr.dtype}:{arr.shape}'.encode()
            write(b'A', header)
            write(b'D', arr.tobytes())
            return
        nid = id(node)
        if nid in active:
            raise EngineMechanicsMismatch(f'{context}: cyclic table structure at {path}')
        active.add(nid)
        try:
            kind = f'{ntype.__module__}.{ntype.__qualname__}'
            if isinstance(node, tuple) and hasattr(node, '_fields') and type(node._fields) is tuple:
                fields = node._fields
                write(b'T', f'{path}:{kind}:{fields!r}'.encode())
                for name in fields:
                    walk(getattr(node, name), f'{path}.{name}')
            elif dataclasses.is_dataclass(node) and not isinstance(node, type):
                names = tuple(f.name for f in dataclasses.fields(node))
                write(b'C', f'{path}:{kind}:{names!r}'.encode())
                for name in names:
                    walk(object.__getattribute__(node, name), f'{path}.{name}')
            elif ntype is tuple or ntype is list:
                write(b'L', f'{path}:{kind}:{len(node)}'.encode())
                for idx, item in enumerate(node):
                    walk(item, f'{path}[{idx}]')
            elif ntype is dict or ntype is MappingProxyType:
                keys = sorted(node, key=lambda k: (type(k).__qualname__, repr(k)))
                write(b'M', f'{path}:{kind}:{len(keys)}'.encode())
                for k in keys:
                    walk(k, f'{path}.key({k!r})')
                    walk(node[k], f'{path}[{k!r}]')
            elif ntype is frozenset:
                items = sorted(node, key=lambda x: (type(x).__qualname__, repr(x)))
                write(b'Z', f'{path}:{kind}:{len(items)}'.encode())
                for idx, item in enumerate(items):
                    walk(item, f'{path}{{{idx}}}')
            else:
                raise EngineMechanicsMismatch(
                    f'{context}: unsupported compiled-table leaf {kind} at {path}')
        finally:
            active.discard(nid)

    walk(value, 'root')
    return hasher.hexdigest()


def require_engine_mechanics_revision(revision: Any, *, context: str) -> str:
    """Require ``revision`` to be exactly ``ENGINE_MECHANICS_REVISION`` (never None / undeclared)."""
    refuse_regression_fixture_world(revision, context=context)
    expected = _engine_pin()
    from pokezero.mechanics_revision import MechanicsRevisionError, check, describe
    if revision is None:
        raise EngineMechanicsMismatch(
            f'{context}: GPU engine implements December mechanics revision {expected} only, '
            f'but received an undeclared mechanics revision ({describe(None)}); '
            f'April-world work runs from its frozen tree')
    if type(revision) is not str:
        raise EngineMechanicsMismatch(
            f'{context}: GPU engine implements mechanics revision {expected}, '
            f'got non-str {type(revision).__name__}')
    if revision != expected:
        raise EngineMechanicsMismatch(
            f'{context}: GPU engine implements mechanics revision {expected}, '
            f'but received mechanics revision {revision!r}')
    try:
        checked = check(revision, context=context)
    except MechanicsRevisionError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc
    if type(checked) is not str or checked != expected:
        raise EngineMechanicsMismatch(
            f'{context}: GPU engine implements mechanics revision {expected}, '
            f'got {checked!r}')
    return checked


def require_contract_engine_mechanics(contract: Any, *, context: str) -> str:
    """Require an exact ``ActorContract`` whose declared mechanics revision is ``ENGINE_MECHANICS_REVISION``.

    Reads the contract exclusively through ``ActorContract`` class methods (rule 9b), refusing
    subclasses, foreign receivers, post-construction mutations, undeclared contracts (including
    ``ActorContract.for_set_source('sets-24c80eef')`` with no mechanics revision), and any mixed
    set-source/mechanics pairing.
    """
    refuse_regression_fixture_world(contract, context=context)
    from pokezero.live_protocol_actor import ActorContract
    if type(contract) is not ActorContract:
        raise EngineMechanicsMismatch(
            f'{context}: exact ActorContract required for GPU engine entry, got {type(contract).__name__}')
    try:
        ActorContract.require_set_source_fields(contract)
        identity = ActorContract.identity(contract)
    except ValueError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc
    declared = identity.get('mechanics_revision')
    stored = object.__getattribute__(contract, 'mechanics_revision')
    if declared != stored or (declared is not None and type(stored) is not str):
        raise EngineMechanicsMismatch(
            f'{context}: ActorContract mechanics_revision differs from its validated identity')
    checked = require_engine_mechanics_revision(declared, context=context)
    showdown_rev = identity.get('showdown_revision')
    if type(showdown_rev) is not str or showdown_rev != checked:
        raise EngineMechanicsMismatch(
            f'{context}: ActorContract showdown_revision {showdown_rev!r} differs from '
            f'GPU engine mechanics revision {checked}')
    if identity.get('set_source') is None:
        raise EngineMechanicsMismatch(
            f'{context}: GPU engine requires a declared set_source paired with mechanics revision {checked}')
    return checked


def require_metadata_engine_mechanics(metadata: Any, *, context: str) -> str:
    """Require a mapping's declared mechanics revision (via ``pokezero.mechanics_revision.read_declaration``)
    to be ``ENGINE_MECHANICS_REVISION`` (refusing absent / undeclared metadata)."""
    refuse_regression_fixture_world(metadata, context=context)
    from pokezero.mechanics_revision import MechanicsRevisionError, read_declaration
    try:
        declared = read_declaration(metadata, context=context)
    except MechanicsRevisionError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc
    return require_engine_mechanics_revision(declared, context=context)


def require_pool_engine_mechanics(metadata: Any, *, context: str, declared: Any = None) -> str:
    """Require engine/constructor pool metadata to bind ``ENGINE_MECHANICS_REVISION``.

    Checks an explicit ``declared`` revision (when supplied), ``mechanics_revision`` via
    ``read_declaration`` (when present), and ``source_commit_label`` (when present). Refuses any
    metadata carrying neither key or naming any revision other than ``ENGINE_MECHANICS_REVISION``.
    """
    refuse_regression_fixture_world(metadata, declared, context=context)
    if type(metadata) is not dict and type(metadata) is not MappingProxyType:
        raise EngineMechanicsMismatch(f'{context}: pool/engine metadata must be a mapping')
    if declared is not None:
        require_engine_mechanics_revision(declared, context=context)
    from pokezero.mechanics_revision import KEY as MECHANICS_KEY
    checked = None
    if MECHANICS_KEY in metadata:
        checked = require_metadata_engine_mechanics(metadata, context=context)
    if 'source_commit_label' in metadata:
        checked = require_engine_mechanics_revision(metadata['source_commit_label'], context=context)
    if checked is None:
        return require_engine_mechanics_revision(None, context=context)
    return checked


def _source_hash_of(source: Any, *, context: str) -> str:
    refuse_regression_fixture_world(source, context=context)
    meta = getattr(source, 'metadata', None)
    source_hash = getattr(meta, 'source_hash', None)
    if source_hash is None:
        source_hash = getattr(source, 'source_hash', None)
    if type(source_hash) is not str or not source_hash:
        raise EngineMechanicsMismatch(f'{context}: belief source with exact str source_hash required')
    return source_hash


def _verify_raw_randbat_source_content(source: Any, set_source: str, record: Any, *, context: str) -> None:
    """Authenticate a raw ``Gen3RandbatSource`` against its registered lineage by recomputing
    ``set_source.source_payload_sha256(source)`` on every call (never cached by identity)."""
    from pokezero.set_source import source_payload_sha256
    try:
        recomputed = source_payload_sha256(source)
    except Exception as exc:  # noqa: BLE001
        raise EngineMechanicsMismatch(
            f"{context}: set source '{set_source}' content cannot be read ({type(exc).__name__})") from None
    if recomputed != record.source_payload_sha256:
        raise EngineMechanicsMismatch(
            f"{context}: set source '{set_source}' carries the registered hash ({record.source_hash}) "
            f"but not its registered content (payload digest mismatch)")


_LINEAGE_SOURCE_REF_LOCK = threading.RLock()
# Pure deterministic reference arrays for an immutable registered lineage, keyed strictly by
# (set_source, record.source_hash, record.source_rows_sha256) — NEVER by caller object identity.
# Every call still recomputes rows_sha from the caller's variants and byte-compares every caller
# device array (pool, predicates, variant_valid, binding) against these reference arrays.
_LINEAGE_SOURCE_REF: dict[tuple[str, str, str, tuple[str, ...]], tuple[dict, Any, Any, Any, Any]] = {}


def _exact_array_bytes_equal(actual: Any, expected: Any, *, jax_mod: Any) -> bool:
    """Compare a host or JAX array against an immutable reference on exact dtype, shape, and C-order bytes."""
    import numpy as np
    host = np.array(jax_mod.device_get(actual) if (jax_mod is not None and isinstance(actual, jax_mod.Array)) else actual,
                    order='C', copy=True)
    return host.dtype == expected.dtype and host.shape == expected.shape and host.tobytes() == expected.tobytes()


def _verify_compiled_source_tables_content(source: Any, set_source: str, record: Any, *, context: str) -> None:
    """Authenticate an exact ``public_belief.SourceTables`` against its registered lineage record.

    Calls ``declared_device_source.require_compiled`` first (checking exact types, exact
    ``Gen3RandbatVariant`` fields, exact ``species_ids`` ``MappingProxyType``, and
    ``source_rows_sha256``), checks exact display-name consistency (``species == v.species``),
    recomputes every derived predicate/device field, verifies exact ``dtype``/``shape``/``bytes``
    on all four ``DeviceTables`` arrays, and ONLY publishes into ``_LINEAGE_SOURCE_REF`` AFTER
    every validation check passes (a rejected source never mutates the cache).
    """
    import numpy as np
    try:
        import jax
    except ImportError:
        jax = None
    from pokezero.set_source import SetSourceError
    from . import declared_device_source, public_belief

    try:
        declared_device_source.require_compiled(source, set_source, context=context)
    except SetSourceError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc

    names = source.species_names
    variants = source.variants
    for species, entries in zip(names[1:], variants[1:]):
        for v in entries:
            if v.species != species:
                raise EngineMechanicsMismatch(
                    f"{context}: set source '{set_source}' compiled species_names entry {species!r} "
                    f"differs from variant species {v.species!r}")

    dev = source.device
    if type(dev) is not public_belief.DeviceTables or tuple.__len__(dev) != 4:
        raise EngineMechanicsMismatch(
            f"{context}: set source '{set_source}' device tables must be exact public_belief.DeviceTables, "
            f"got {type(dev).__name__}")
    if (type(source.predicate_ids) is not MappingProxyType
            or any(type(k) is not tuple or len(k) != 2 or type(k[0]) is not str or type(k[1]) is not str
                   or type(pid) is not int for k, pid in source.predicate_ids.items())):
        raise EngineMechanicsMismatch(
            f"{context}: set source '{set_source}' predicate_ids must be an exact MappingProxyType")

    try:
        ref_key = (set_source, record.source_hash, record.source_rows_sha256, names)
        with _LINEAGE_SOURCE_REF_LOCK:
            cached = _LINEAGE_SOURCE_REF.get(ref_key)
        if cached is None:
            maximum = max((len(v) for v in variants), default=0)
            if not 0 < maximum <= public_belief.WORDS * 32:
                raise ValueError('variant count out of range')
            keys = {('move', 'hiddenpower')}
            for vrows in variants:
                for v in vrows:
                    keys.update(('move', public_belief._normalize_id(m)) for m in v.moves if public_belief._normalize_id(m))
                    if v.ability:
                        keys.add(('ability', public_belief._normalize_id(v.ability)))
                    if v.item:
                        keys.add(('item', public_belief._normalize_id(v.item)))
            ordered = tuple(sorted(keys))
            expected_predicate_ids = {key: idx + 1 for idx, key in enumerate(ordered)}
            pool = np.stack([public_belief._pack([True] * len(vrows)) for vrows in variants])
            predicates = np.zeros((len(ordered) + 1, len(names), public_belief.WORDS), np.uint32)
            kwargs = {'move': 'revealed_moves', 'ability': 'revealed_ability', 'item': 'revealed_item'}
            for key, pid in expected_predicate_ids.items():
                kind, val = key
                arguments = {kwargs[kind]: (val,) if kind == 'move' else val}
                for sid, vrows in enumerate(variants):
                    predicates[pid, sid] = public_belief._pack([v.matches(**arguments) for v in vrows])
            valid = np.arange(maximum)[None, :] < np.asarray([len(v) for v in variants])[:, None]
            contract = json.dumps({
                'schema': public_belief.SCHEMA,
                'source_hash': source.source_hash,
                'species': names,
                'predicates': ordered,
                'variants': [[v.to_summary() for v in vrows] for vrows in variants],
            }, sort_keys=True, separators=(',', ':')).encode()
            digest = hashlib.sha256(contract)
            for aname, arr in (('pool', pool), ('predicates', predicates), ('valid', valid)):
                canonical = arr.astype(np.uint8 if arr.dtype == np.bool_ else '<u4')
                digest.update(json.dumps([aname, canonical.shape, canonical.dtype.str]).encode())
                digest.update(canonical.tobytes(order='C'))
            expected_binding = np.frombuffer(digest.digest(), dtype='>u4').astype(np.uint32)
            for arr in (pool, predicates, valid, expected_binding):
                arr.setflags(write=False)
            ref = (expected_predicate_ids, pool, predicates, valid, expected_binding)
        else:
            ref = cached
        expected_predicate_ids, pool, predicates, valid, expected_binding = ref
        if dict(source.predicate_ids) != expected_predicate_ids:
            raise ValueError('predicate_ids mismatch')
        if (not _exact_array_bytes_equal(dev.pool, pool, jax_mod=jax)
                or not _exact_array_bytes_equal(dev.predicates, predicates, jax_mod=jax)
                or not _exact_array_bytes_equal(dev.variant_valid, valid, jax_mod=jax)
                or not _exact_array_bytes_equal(dev.binding, expected_binding, jax_mod=jax)):
            raise ValueError('compiled device belief arrays differ in dtype, shape, or bytes from authenticated variants')
        if cached is None:
            with _LINEAGE_SOURCE_REF_LOCK:
                _LINEAGE_SOURCE_REF.setdefault(ref_key, ref)
    except Exception as exc:  # noqa: BLE001
        raise EngineMechanicsMismatch(
            f"{context}: set source '{set_source}' compiled belief tables do not match registered content "
            f"({exc})") from None


def require_engine_belief_source(source: Any, *, context: str) -> tuple[str, str]:
    """Require a registered declared non-April belief set source AND authenticate its actual
    content against the registered lineage on every call (never trusting an embedded hash alone).

    Accepts only exact ``pokezero.randbat.Gen3RandbatSource`` (checked via ``source_payload_sha256``)
    or exact ``gpu_engine.public_belief.SourceTables`` (checked via ``source_rows_sha256`` and
    recomputed device predicate/pool/valid/binding arrays). Returns ``(set_source_name, source_hash)``.
    """
    refuse_regression_fixture_world(source, context=context)
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.randbat import Gen3RandbatSource
    from pokezero.set_source import SetSourceError, lineage, name_of_source_hash
    from . import public_belief

    source_hash = _source_hash_of(source, context=context)
    if source_hash == ActorContract.champion().belief_set_source_hash:
        raise EngineMechanicsMismatch(
            f'{context}: April champion belief set source ({source_hash}) cannot run on '
            f'GPU engine mechanics revision {_engine_pin()}; April-world work runs from its frozen tree')
    try:
        set_source = name_of_source_hash(source_hash)
    except SetSourceError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc
    if type(set_source) is not str or not set_source:
        raise EngineMechanicsMismatch(
            f'{context}: unregistered belief set source ({source_hash!r}) is not admitted on '
            f'GPU engine mechanics revision {_engine_pin()}')
    try:
        record = lineage(set_source)
    except SetSourceError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc

    if type(source) is Gen3RandbatSource:
        _verify_raw_randbat_source_content(source, set_source, record, context=context)
    elif type(source) is public_belief.SourceTables:
        _verify_compiled_source_tables_content(source, set_source, record, context=context)
    else:
        raise EngineMechanicsMismatch(
            f'{context}: exact Gen3RandbatSource or public_belief.SourceTables required for '
            f'belief source content authentication, got {type(source).__name__}')
    return set_source, source_hash


def _require_december_switch_legality_value(value: Any, *, origin: str, context: str) -> str:
    if value is None:
        raise EngineMechanicsMismatch(
            f"{context}: {origin} is missing switch_legality; December mechanics revision "
            f"{_engine_pin()} requires exact switch_legality='request'"
        )
    if type(value) is not str or value not in ('execution', 'request'):
        raise EngineMechanicsMismatch(
            f"{context}: {origin} has malformed switch_legality={value!r}; December mechanics revision "
            f"{_engine_pin()} requires exact switch_legality='request'"
        )
    if value != 'request':
        raise EngineMechanicsMismatch(
            f"{context}: {origin} declares switch_legality={value!r}; December mechanics revision "
            f"{_engine_pin()} refuses 'execution' and requires switch_legality='request'"
        )
    return value


def _require_december_catalog_switch_legality(catalog: Any, *, context: str) -> str:
    from .request_view import instance_switch_legality
    masks = getattr(catalog, 'masks', None)
    value = instance_switch_legality(masks, default=None)
    return _require_december_switch_legality_value(value, origin='catalog.masks', context=context)


def _require_december_tables_switch_legality(observation_tables: Any, *, context: str) -> str:
    from .request_view import instance_switch_legality
    features = getattr(observation_tables, 'features', None)
    value = instance_switch_legality(features, default=None)
    return _require_december_switch_legality_value(
        value, origin='observation_tables.features', context=context
    )


# Gen 3 batch B00: fail-closed ported list. ``gpu_engine.ported`` is stdlib-only and imported lazily, so this
# module stays dependency-free at import time and a malformed fragment refuses admission instead of breaking imports.
_PORTED_FINDINGS_SHOWN = 20


def _load_ported(*, context: str):
    """A fresh read of every ``gpu_engine/ported/*.json`` fragment (never a cached list)."""
    try:
        from . import ported
        return ported, ported.load()
    except (ValueError, OSError) as exc:
        raise EngineMechanicsMismatch(f'{context}: the ported list cannot be admitted ({exc})') from None


def _ported_vocabulary(metadata: Any, ported_list: Any, *, context: str):
    """The vocabulary ``ported.unported`` reads. Legacy vocabularies: the strict ``check_vocabulary``, unchanged.
    B00 amendment: a vocabulary naming the lineage-2 shared item at id 1 (``ported.is_shared_item_vocabulary``) is
    explicitly given the lineage-2 adapter in its admission form, which requires the frozen sorted item order
    (``ported.admit_lineage2_vocabulary``); its adapted vocabulary is returned."""
    from . import ported
    vocabulary = metadata.get('vocabulary') if isinstance(metadata, (dict, MappingProxyType)) else None
    try:
        if ported.is_shared_item_vocabulary(vocabulary):
            return ported.admit_lineage2_vocabulary(vocabulary, ported=ported_list)
        ported_list.check_vocabulary(vocabulary)
    except ValueError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from None
    return vocabulary


def ported_digest(*, context: str) -> str:
    """``PORTED_DIGEST`` of the fragments as they are now (recorded at admission and re-checked after it)."""
    return _load_ported(context=context)[1].digest


def ported_findings(member_rows: Any, metadata: Any, *, context: str) -> tuple:
    """Non-raising check for live play against outside teams: every ``ported.Finding`` for ``member_rows``
    (``ported.Member`` rows of vocabulary indices into ``metadata['vocabulary']``). A malformed list or vocabulary
    still raises ``EngineMechanicsMismatch`` (nothing can be judged against it)."""
    refuse_regression_fixture_world(metadata, context=context)
    ported, ported_list = _load_ported(context=context)
    vocabulary = _ported_vocabulary(metadata, ported_list, context=context)
    try:
        return ported.unported(member_rows, vocabulary, ported=ported_list, require_complete=True)
    except ValueError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from None


def _raise_unported(findings: tuple, *, context: str) -> None:
    if not findings:
        return
    shown = '; '.join(f'team {f.team} slot {f.slot} {f.kind} {f.id!r} ({f.rule})'
                      for f in findings[:_PORTED_FINDINGS_SHOWN])
    more = len(findings) - _PORTED_FINDINGS_SHOWN
    raise UnportedMechanics(
        f'{context}: {len(findings)} unported Gen 3 mechanics finding(s): {shown}'
        + (f'; and {more} more' if more > 0 else ''), context=context, findings=findings)


def require_ported_team(member_rows: Any, metadata: Any, *, context: str) -> str:
    """Refuse (``UnportedMechanics``) any player-built team whose members the ported list does not admit.
    Every future team constructor calls this before building battles. Returns the list's ``PORTED_DIGEST``."""
    refuse_regression_fixture_world(metadata, context=context)
    ported, ported_list = _load_ported(context=context)
    vocabulary = _ported_vocabulary(metadata, ported_list, context=context)
    try:
        findings = ported.unported(member_rows, vocabulary, ported=ported_list, require_complete=True)
    except ValueError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from None
    _raise_unported(findings, context=context)
    return ported_list.digest


def require_ported_pool(pool: Any, metadata: Any, *, context: str) -> str:
    """Refuse (``UnportedMechanics``) a team pool (``source_provenance.ConstructorPool`` or a mapping of its arrays)
    carrying an unported id, reading the arrays ``transition.state_from_pool`` loads: ``species``, ``types``,
    ``moves``, ``item`` and ``ability``. Returns the list's ``PORTED_DIGEST``."""
    refuse_regression_fixture_world(pool, metadata, context=context)
    arrays = getattr(pool, 'arrays', pool)
    if not isinstance(arrays, (dict, MappingProxyType)):
        raise EngineMechanicsMismatch(f'{context}: pool arrays mapping required for the ported-list check')
    ported, ported_list = _load_ported(context=context)
    vocabulary = _ported_vocabulary(metadata, ported_list, context=context)
    try:
        findings = ported.unported(ported.members_from_arrays(arrays), vocabulary, ported=ported_list,
                                   require_complete=True)
    except ValueError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from None
    _raise_unported(findings, context=context)
    return ported_list.digest


def _admit_trace_copy(engine_tables: Any, metadata: Any, catalog: Any, *, context: str):
    """Gen 3 batch A3: ``engine_tables`` with the entry table's Trace copy mask replaced by the admitted rule
    (``engine_trace_callbacks.with_admitted_trace_copy``: a normalized Gen 3 ability, numbers 1 to 76, with a positive
    id in this catalog's public ability namespace). A new table is returned; an already bound table is never mutated.
    A table without an entry table (or without its copy mask) is returned unchanged."""
    entry = getattr(engine_tables, 'entry', None)
    if entry is None or getattr(entry, 'trace_copy', None) is None:
        return engine_tables
    from . import engine_trace_callbacks
    vocabulary = metadata.get('vocabulary') if isinstance(metadata, (dict, MappingProxyType)) else None
    names = vocabulary.get('abilities') if isinstance(vocabulary, (dict, MappingProxyType)) else None
    public_ids = getattr(getattr(catalog, 'abilities', None), 'ids', None)
    try:
        return engine_trace_callbacks.with_admitted_trace_copy(engine_tables, names, public_ids)
    except ValueError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from None


def _require_trace_copy_pairing(engine_tables: Any, metadata: Any, catalog: Any, *, context: str) -> None:
    """Gen 3 batch A3: a later catalog paired with admitted ``engine_tables`` must give the same Trace copy mask."""
    import numpy as np
    entry = getattr(engine_tables, 'entry', None)
    if entry is None:
        return
    expected = getattr(getattr(_admit_trace_copy(engine_tables, metadata, catalog, context=context), 'entry', None),
                       'trace_copy', None)
    actual = getattr(entry, 'trace_copy', None)
    if (expected is None) != (actual is None) or (
            actual is not None and not _exact_array_bytes_equal(np.asarray(actual), np.asarray(expected), jax_mod=None)):
        raise EngineMechanicsMismatch(
            f'{context}: engine_tables Trace copy mask differs from the one this catalog admits')


def compile_admitted_tables(metadata: Any, catalog: Any, *, context: str, source: Any = None,
                            declared: Any = None):
    """Sole authorized builder of ordinary operational ``(engine_tables, observation_tables)``.

    Independently verifies December ``ENGINE_MECHANICS_REVISION`` and non-April belief source,
    compiles both tables itself, and records their content digests in the module-private
    admission registries. No public function accepts caller-built tables into the registry.
    """
    refuse_regression_fixture_world(metadata, catalog, source, declared, context=context)
    rev = require_pool_engine_mechanics(metadata, context=context, declared=declared)
    catalog_source = getattr(catalog, 'source', None)
    set_source, source_hash = require_engine_belief_source(catalog_source, context=context)
    if source is not None:
        src_set, src_hash = require_engine_belief_source(source, context=context)
        if src_hash != source_hash or src_set != set_source:
            raise EngineMechanicsMismatch(
                f'{context}: catalog belief source ({source_hash}) differs from supplied source ({src_hash})')
    _require_december_catalog_switch_legality(catalog, context=context)
    from . import engine_device_observation, transition
    engine_tables = transition.tables_from_metadata(metadata)
    # Gen 3 batch A3: the Trace copy mask is fixed here, before the table is digested, registered or bound.
    engine_tables = _admit_trace_copy(engine_tables, metadata, catalog, context=context)
    observation_tables = engine_device_observation.compile_tables(metadata, catalog=catalog)
    _require_december_tables_switch_legality(observation_tables, context=context)
    metadata_sha = _canonical_sha256(metadata)
    engine_digest = _table_content_digest(engine_tables, context=context)
    obs_digest = _table_content_digest(observation_tables, context=context)
    with _ADMISSION_LOCK:
        _ADMITTED_ENGINE_TABLES.setdefault(
            (engine_digest, metadata_sha, rev),
            _EngineTableRecord(mechanics_revision=rev, metadata_sha256=metadata_sha, engine_digest=engine_digest),
        )
        pair_bucket = _ADMITTED_TABLE_PAIRS.setdefault((engine_digest, obs_digest), {})
        pair_bucket.setdefault(
            (metadata_sha, source_hash, rev),
            _TablePairRecord(
                mechanics_revision=rev, set_source=set_source, source_hash=source_hash,
                metadata_sha256=metadata_sha, engine_digest=engine_digest, observation_digest=obs_digest,
            ),
        )
    return engine_tables, observation_tables


def compile_admitted_observation_tables(metadata: Any, catalog: Any, *, engine_tables: Any,
                                        context: str, declared: Any = None):
    """Compile ordinary operational observation tables paired with already-admitted
    ``engine_tables`` built from the same verified December ``metadata``."""
    refuse_regression_fixture_world(metadata, catalog, engine_tables, declared, context=context)
    rev = require_pool_engine_mechanics(metadata, context=context, declared=declared)
    set_source, source_hash = require_engine_belief_source(getattr(catalog, 'source', None), context=context)
    metadata_sha = _canonical_sha256(metadata)
    engine_digest = _table_content_digest(engine_tables, context=context)
    with _ADMISSION_LOCK:
        engine_rec = _ADMITTED_ENGINE_TABLES.get((engine_digest, metadata_sha, rev))
    if engine_rec is None:
        raise EngineMechanicsMismatch(
            f'{context}: engine_tables lack ordinary December admission for this metadata')
    _require_december_catalog_switch_legality(catalog, context=context)
    # Gen 3 batch A3: this catalog must admit the same Trace copy mask the engine table was admitted with.
    _require_trace_copy_pairing(engine_tables, metadata, catalog, context=context)
    from . import engine_device_observation
    observation_tables = engine_device_observation.compile_tables(metadata, catalog=catalog)
    _require_december_tables_switch_legality(observation_tables, context=context)
    obs_digest = _table_content_digest(observation_tables, context=context)
    with _ADMISSION_LOCK:
        pair_bucket = _ADMITTED_TABLE_PAIRS.setdefault((engine_digest, obs_digest), {})
        pair_bucket.setdefault(
            (metadata_sha, source_hash, rev),
            _TablePairRecord(
                mechanics_revision=rev, set_source=set_source, source_hash=source_hash,
                metadata_sha256=metadata_sha, engine_digest=engine_digest, observation_digest=obs_digest,
            ),
        )
    return observation_tables


def build_admitted_prepared(catalog: Any, source: Any, pool: Any, *, source_commit: Any,
                            mechanics_revision: Any = None, context: str = 'v5_device_backend.prepare'):
    """Inseparable assembly and ordinary December admission of ``v5_device_backend.Prepared``.

    Derives ``pool_sha256``, canonical ``metadata_json``, ``source_binding_json`` (including
    ``source_commit``), ``category_sha256``, and ``category_size`` directly from the verified
    inputs and constructs + registers the ``Prepared`` in one private step so no caller-supplied
    or rewrapped ``Prepared`` can ever be registered.
    """
    refuse_regression_fixture_world(catalog, source, pool, source_commit, mechanics_revision, context=context)
    if type(source_commit) is not str or not source_commit:
        raise EngineMechanicsMismatch(f'{context}: non-empty exact str source_commit required')
    from pokezero.v5_phasec import category_binding
    from . import source_provenance
    from .v5_device_backend import Prepared

    receipt = source_provenance._pool(pool, rehash=True)
    metadata = pool.metadata()
    if getattr(getattr(catalog, 'source', None), 'source_hash', None) != getattr(getattr(source, 'metadata', None), 'source_hash', None):
        raise ValueError('same original public source required')
    engine_tables, observation_tables = compile_admitted_tables(
        metadata, catalog, source=source, declared=mechanics_revision, context=context)
    rev = require_pool_engine_mechanics(metadata, context=context, declared=mechanics_revision)
    set_source, source_hash = require_engine_belief_source(source, context=context)
    # Gen 3 batch B00: refuse a pool carrying an unported move, ability or item. This runs after every check that
    # existed before B00 (the pool receipt, the public source, the December mechanics and belief source), so a pool
    # those checks refuse gets exactly the refusal it got before B00; it still runs before the Prepared is
    # constructed or registered.
    # source_provenance._pool (above) admits only a ConstructorPool (VERIFIED_CONSTRUCTOR_POOL_REQUIRED), so every
    # real pool takes the first branch; the second is reachable only where a test replaces _pool with a stub.
    if isinstance(pool, source_provenance.ConstructorPool):
        admitted_ported_digest = require_ported_pool(pool, metadata, context=context)
    else:
        admitted_ported_digest = ported_digest(context=context)
    # Gen 3 B00 amendment: bind the verified pool's receipt so operational consumers can require the same pool
    # (require_prepared_pool). The stub value is reachable only where _pool is replaced (comment above).
    admitted_pool_receipt = (pool.receipt_sha256 if isinstance(pool, source_provenance.ConstructorPool)
                             else _STUB_ADMITTED_POOL)

    pool_sha256 = receipt['pool_sha256']
    metadata_json = json.dumps(metadata, sort_keys=True)
    canonical_meta_sha = _canonical_sha256(metadata)
    binding = dict(
        source_commit=source_commit,
        public_source_sha256=source_hash,
        pool_metadata_sha256=canonical_meta_sha,
    )
    source_binding_json = json.dumps(binding, sort_keys=True, separators=(',', ':'))
    cat_sha = category_binding(catalog.vocabulary)
    cat_size = catalog.vocabulary.size

    prepared = Prepared(
        catalog, source, engine_tables, observation_tables,
        pool_sha256, metadata_json, source_binding_json, cat_sha, cat_size,
    )
    engine_digest = _table_content_digest(engine_tables, context=context)
    obs_digest = _table_content_digest(observation_tables, context=context)
    record = _PreparedAdmissionRecord(
        mechanics_revision=rev,
        set_source=set_source,
        source_hash=source_hash,
        source_commit=source_commit,
        catalog_id=id(catalog),
        pool_sha256=pool_sha256,
        metadata_sha256=hashlib.sha256(metadata_json.encode()).hexdigest(),
        canonical_metadata_sha256=canonical_meta_sha,
        source_binding_sha256=hashlib.sha256(source_binding_json.encode()).hexdigest(),
        category_sha256=cat_sha,
        category_size=cat_size,
        engine_digest=engine_digest,
        observation_digest=obs_digest,
        ported_digest=admitted_ported_digest,
    )
    key = id(prepared)

    def _cleanup(ref, k=key):
        with _ADMISSION_LOCK:
            existing = _ADMITTED_PREPARED.get(k)
            if existing is not None and existing[0] is ref:
                del _ADMITTED_PREPARED[k]
            bound = _ADMITTED_PREPARED_POOLS.get(k)
            if bound is not None and bound[0] is ref:
                del _ADMITTED_PREPARED_POOLS[k]

    ref = weakref.ref(prepared, _cleanup)
    with _ADMISSION_LOCK:
        _ADMITTED_PREPARED[key] = (ref, record)
        _ADMITTED_PREPARED_POOLS[key] = (ref, admitted_pool_receipt)
    return prepared


def require_prepared_pool(prepared: Any, pool: Any, *, context: str):
    """Gen 3 B00 amendment: refuse operational consumption of ``pool`` beside ``prepared`` unless it is the verified
    pool the Prepared was admitted with. Call it after ``require_admitted_prepared`` and before the pool's arrays
    reach ``transition.state_from_pool``.

    For a Prepared admitted from a ``source_provenance.ConstructorPool`` (every production Prepared: the unreplaced
    ``source_provenance._pool`` refuses any other pool with ``VERIFIED_CONSTRUCTOR_POOL_REQUIRED``), ``pool`` must be
    a ``ConstructorPool`` whose receipt verifies with its arrays re-hashed (``_pool(..., rehash=True)``), whose
    receipt ``pool_sha256`` equals ``prepared.pool_sha256``, and whose ``receipt_sha256`` equals the one recorded at
    admission. The receipt digest binds the metadata digest and every array's sha256, so a replacement pool with
    other members (an unported one included) is refused even when it copies the file digest. Returns the receipt.

    Diagnostic exception STUB_ADMITTED_POOL (named, unchanged from before this amendment): a Prepared admitted while
    ``source_provenance._pool`` was replaced (test stubs) records no receipt. Its pool is checked exactly as
    ``RuntimeBackend`` checked every pool before: a ``ConstructorPool`` must carry ``prepared.pool_sha256``, any other
    object passes. Returns ``None``.
    """
    refuse_regression_fixture_world(prepared, pool, context=context)
    from . import source_provenance
    with _ADMISSION_LOCK:
        entry = _ADMITTED_PREPARED.get(id(prepared))
        bound = _ADMITTED_PREPARED_POOLS.get(id(prepared))
    if entry is None or entry[0]() is not prepared or bound is None or bound[0]() is not prepared:
        raise EngineMechanicsMismatch(f'{context}: Prepared carries no admitted constructor pool binding')
    admitted_receipt = bound[1]
    if admitted_receipt is _STUB_ADMITTED_POOL:
        if isinstance(pool, source_provenance.ConstructorPool):
            if source_provenance._pool(pool, rehash=False)['pool_sha256'] != prepared.pool_sha256:
                raise ValueError(f'{context}: constructor pool receipt differs from prepared.pool_sha256')
        return None
    if not isinstance(pool, source_provenance.ConstructorPool):
        raise EngineMechanicsMismatch(
            f'{context}: the verified ConstructorPool this Prepared was admitted with is required, '
            f'got {type(pool).__name__}')
    try:
        receipt = source_provenance._pool(pool, rehash=True)
    except ValueError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from None
    if receipt['pool_sha256'] != prepared.pool_sha256:
        raise EngineMechanicsMismatch(f'{context}: constructor pool receipt differs from prepared.pool_sha256')
    if pool.receipt_sha256 != admitted_receipt:
        raise EngineMechanicsMismatch(
            f'{context}: constructor pool receipt differs from the one the Prepared was admitted with')
    return receipt


def require_admitted_prepared(prepared: Any, *, context: str) -> str:
    """Positively verify that ``prepared`` is a live, unmodified, ordinarily admitted December
    ``v5_device_backend.Prepared``.

    Refuses:
    - ``RegressionFixtureWorld`` / ``RegressionPrepared`` (exact type, ``FixtureWorldNotAdmitted``);
    - any non-``Prepared`` or subclass;
    - any ``Prepared`` reconstructed from regression or un-admitted components;
    - any admitted ``Prepared`` whose tables, catalog, source, pool binding, or metadata were
      substituted or mutated after preparation.
    """
    refuse_regression_fixture_world(prepared, context=context)
    from .v5_device_backend import Prepared
    if type(prepared) is not Prepared:
        raise EngineMechanicsMismatch(
            f'{context}: exact admitted v5_device_backend.Prepared required, got {type(prepared).__name__}')
    expected = _engine_pin()
    with _ADMISSION_LOCK:
        entry = _ADMITTED_PREPARED.get(id(prepared))
    if entry is None:
        raise EngineMechanicsMismatch(
            f'{context}: Prepared lacks ordinary December admission (unregistered or reconstructed instance)')
    ref, record = entry
    if ref() is not prepared:
        raise EngineMechanicsMismatch(
            f'{context}: Prepared lacks ordinary December admission (stale identity)')
    if record.mechanics_revision != expected:
        raise EngineMechanicsMismatch(
            f'{context}: Prepared admission revision {record.mechanics_revision!r} differs from {expected}')
    # Re-verify every stored field and recompute both table content digests (rule 8).
    catalog = object.__getattribute__(prepared, 'catalog')
    source = object.__getattribute__(prepared, 'source')
    engine_tables = object.__getattribute__(prepared, 'engine_tables')
    observation_tables = object.__getattribute__(prepared, 'observation_tables')
    pool_sha256 = object.__getattribute__(prepared, 'pool_sha256')
    metadata_json = object.__getattribute__(prepared, 'metadata_json')
    source_binding_json = object.__getattribute__(prepared, 'source_binding_json')
    category_sha256 = object.__getattribute__(prepared, 'category_sha256')
    category_size = object.__getattribute__(prepared, 'category_size')
    refuse_regression_fixture_world(catalog, source, engine_tables, observation_tables, context=context)
    _require_december_catalog_switch_legality(catalog, context=context)
    _require_december_tables_switch_legality(observation_tables, context=context)
    if (type(pool_sha256) is not str or type(metadata_json) is not str
            or type(source_binding_json) is not str or type(category_sha256) is not str
            or type(category_size) is not int):
        raise EngineMechanicsMismatch(f'{context}: Prepared carries malformed binding field types')
    if (id(catalog) != record.catalog_id
            or pool_sha256 != record.pool_sha256
            or hashlib.sha256(metadata_json.encode()).hexdigest() != record.metadata_sha256
            or hashlib.sha256(source_binding_json.encode()).hexdigest() != record.source_binding_sha256
            or category_sha256 != record.category_sha256
            or category_size != record.category_size):
        raise EngineMechanicsMismatch(
            f'{context}: Prepared binding fields were altered after ordinary December admission')
    set_source, source_hash = require_engine_belief_source(source, context=context)
    cat_set, cat_hash = require_engine_belief_source(getattr(catalog, 'source', None), context=context)
    if source_hash != record.source_hash or cat_hash != record.source_hash or set_source != record.set_source or cat_set != record.set_source:
        raise EngineMechanicsMismatch(
            f'{context}: Prepared belief source differs from its ordinary December admission')
    try:
        parsed_meta = json.loads(metadata_json)
        parsed_binding = json.loads(source_binding_json)
    except (ValueError, TypeError) as exc:
        raise EngineMechanicsMismatch(f'{context}: malformed Prepared metadata_json or source_binding_json') from exc
    require_pool_engine_mechanics(parsed_meta, context=context)
    if _canonical_sha256(parsed_meta) != record.canonical_metadata_sha256:
        raise EngineMechanicsMismatch(f'{context}: Prepared metadata differs from its ordinary December admission')
    if (type(parsed_binding) is not dict
            or parsed_binding.get('source_commit') != record.source_commit
            or parsed_binding.get('public_source_sha256') != record.source_hash
            or parsed_binding.get('pool_metadata_sha256') != record.canonical_metadata_sha256):
        raise EngineMechanicsMismatch(
            f'{context}: Prepared source_binding_json differs from its ordinary December admission')
    engine_digest = _table_content_digest(engine_tables, context=context)
    obs_digest = _table_content_digest(observation_tables, context=context)
    if engine_digest != record.engine_digest or obs_digest != record.observation_digest:
        raise EngineMechanicsMismatch(
            f'{context}: Prepared engine or observation tables were substituted or mutated '
            f'under a retained binding')
    with _ADMISSION_LOCK:
        pair_bucket = _ADMITTED_TABLE_PAIRS.get((engine_digest, obs_digest))
        pair = (None if pair_bucket is None else pair_bucket.get(
            (record.canonical_metadata_sha256, record.source_hash, expected)))
    if pair is None or pair.set_source != record.set_source:
        raise EngineMechanicsMismatch(
            f'{context}: Prepared table pair is not ordinarily admitted for {expected}')
    # Gen 3 batch B00: the ported list must be the one the pool was admitted under.
    if not _hex(record.ported_digest, 64) or record.ported_digest != ported_digest(context=context):
        raise EngineMechanicsMismatch(
            f'{context}: Prepared was admitted under a different ported list (gpu_engine/ported changed)')
    return expected


def require_admitted_tables(engine_tables: Any, observation_tables: Any, *, context: str) -> str:
    """Positively verify that a raw ``(engine_tables, observation_tables)`` pair was built
    through ordinary December admission before constructing or caching any numerical program."""
    refuse_regression_fixture_world(engine_tables, observation_tables, context=context)
    _require_december_tables_switch_legality(observation_tables, context=context)
    expected = _engine_pin()
    engine_digest = _table_content_digest(engine_tables, context=context)
    obs_digest = _table_content_digest(observation_tables, context=context)
    with _ADMISSION_LOCK:
        pair_bucket = _ADMITTED_TABLE_PAIRS.get((engine_digest, obs_digest))
        admitted = pair_bucket is not None and any(rec.mechanics_revision == expected for rec in pair_bucket.values())
    if not admitted:
        raise EngineMechanicsMismatch(
            f'{context}: raw (engine_tables, observation_tables) pair lacks ordinary December '
            f'admission for mechanics revision {expected}')
    return expected


def require_archive_engine_mechanics(path: Any, *, context: str) -> str:
    """Require an actor archive file's declared mechanics revision (read via
    ``gpu_engine.v5_live_protocol.archive_mechanics_revision``) to be ``ENGINE_MECHANICS_REVISION``."""
    refuse_regression_fixture_world(path, context=context)
    from pokezero.mechanics_revision import MechanicsRevisionError
    from .v5_live_protocol import archive_mechanics_revision
    try:
        declared = archive_mechanics_revision(path)
    except MechanicsRevisionError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc
    return require_engine_mechanics_revision(declared, context=context)


def require_factory_engine_mechanics(factory: Any, *, context: str) -> str:
    """Require an owning actor factory's ``factory.contract`` to declare ``ENGINE_MECHANICS_REVISION``."""
    refuse_regression_fixture_world(factory, context=context)
    if factory is None or not hasattr(factory, 'contract'):
        raise EngineMechanicsMismatch(
            f'{context}: owning actor factory with ActorContract required for GPU engine entry')
    contract = factory.contract
    refuse_regression_fixture_world(contract, context=context)
    return require_contract_engine_mechanics(contract, context=context)


def load_engine_v5_model(path: Any, *, context: str, expected_mechanics_revision: Any = _engine_pin(),
                         **kwargs: Any):
    """Load a v5 actor archive for a GPU-engine consumer through ``gpu_engine.v5_model.load``
    with ``expected_mechanics_revision=ENGINE_MECHANICS_REVISION``.

    Translates any mechanics-revision refusal (including an archive declaring ``set_source`` with
    no ``mechanics_revision`` key) into ``EngineMechanicsMismatch``, and re-checks the returned
    archive metadata via ``read_declaration``.
    """
    refuse_regression_fixture_world(path, expected_mechanics_revision, context=context)
    expected = require_engine_mechanics_revision(expected_mechanics_revision, context=context)
    from pokezero.mechanics_revision import MechanicsRevisionError
    from pokezero.set_source import SetSourceError
    from . import v5_model
    try:
        params, config, metadata = v5_model.load(
            path, expected_mechanics_revision=expected, **kwargs)
    except MechanicsRevisionError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc
    except SetSourceError:
        try:
            exists = isinstance(path, (str, Path)) and Path(path).is_file()
        except OSError:
            exists = False
        if exists:
            require_archive_engine_mechanics(path, context=context)
        raise
    require_metadata_engine_mechanics(metadata, context=context)
    return params, config, metadata
