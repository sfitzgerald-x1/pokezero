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

Dependency-free at import time (stdlib only): JAX and Torch are never imported here.
All mechanics-revision reads delegate exclusively to the declared accessors:
- ``ActorContract`` class methods (rule 9b) and ``ActorContract.mechanics_revision``;
- ``pokezero.mechanics_revision.read_declaration(metadata, context=...)``;
- ``gpu_engine.v5_live_protocol.archive_mechanics_revision(path)``;
- ``factory.contract.mechanics_revision``;
- ``gpu_engine.v5_model.load(..., expected_mechanics_revision=ENGINE_MECHANICS_REVISION)``.

Generic numerical kernels (``transition.step_with_public``, ``engine_device_observation.encode``)
carry no fixture flag and no contract comparison: enforcement lives at host admission.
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


class FixtureWorldNotAdmitted(ValueError):
    """Named refusal when ``gpu_engine.table_gate_fixture.RegressionFixtureWorld`` or
    ``RegressionPrepared`` enters any GPU-engine entry point (refused by exact type
    before reading any mechanics revision)."""


_FIXTURE_TYPE_NAMES: tuple[str, ...] = ('RegressionFixtureWorld', 'RegressionPrepared')


class _TablePairRecord(NamedTuple):
    mechanics_revision: str
    set_source: str | None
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
    set_source: str | None
    source_hash: str
    catalog_id: int
    pool_sha256: str
    metadata_sha256: str
    source_binding_sha256: str
    category_sha256: str
    category_size: int
    engine_digest: str
    observation_digest: str


_ADMISSION_LOCK = threading.RLock()
# Private write-once content-digest registries populated ONLY by compile_admitted_tables /
# compile_admitted_observation_tables / _register_admitted_prepared.
_ADMITTED_ENGINE_TABLES: dict[str, _EngineTableRecord] = {}
_ADMITTED_TABLE_PAIRS: dict[tuple[str, str], _TablePairRecord] = {}
_ADMITTED_PREPARED: dict[int, tuple[weakref.ReferenceType, _PreparedAdmissionRecord]] = {}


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
            arr = np.ascontiguousarray(np.asarray(host))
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
            f'{context}: GPU engine implements mechanics revision {expected}, '
            f'but received an undeclared mechanics revision ({describe(None)}); '
            f'undeclared contracts cannot run on the December engine')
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


def require_engine_belief_source(source: Any, *, context: str) -> tuple[str | None, str]:
    """Refuse the April champion belief set source on the December GPU engine (no mixed case).

    Returns ``(set_source_name, source_hash)`` where ``set_source_name`` is resolved through
    ``pokezero.set_source.name_of_source_hash``.
    """
    refuse_regression_fixture_world(source, context=context)
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.set_source import SetSourceError, name_of_source_hash
    source_hash = _source_hash_of(source, context=context)
    if source_hash == ActorContract.champion().belief_set_source_hash:
        raise EngineMechanicsMismatch(
            f'{context}: April champion belief set source ({source_hash}) cannot run on '
            f'GPU engine mechanics revision {_engine_pin()}')
    try:
        set_source = name_of_source_hash(source_hash)
    except SetSourceError as exc:
        raise EngineMechanicsMismatch(f'{context}: {exc}') from exc
    return set_source, source_hash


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
    from . import engine_device_observation, transition
    engine_tables = transition.tables_from_metadata(metadata)
    observation_tables = engine_device_observation.compile_tables(metadata, catalog=catalog)
    metadata_sha = _canonical_sha256(metadata)
    engine_digest = _table_content_digest(engine_tables, context=context)
    obs_digest = _table_content_digest(observation_tables, context=context)
    with _ADMISSION_LOCK:
        _ADMITTED_ENGINE_TABLES[engine_digest] = _EngineTableRecord(
            mechanics_revision=rev, metadata_sha256=metadata_sha, engine_digest=engine_digest)
        _ADMITTED_TABLE_PAIRS[(engine_digest, obs_digest)] = _TablePairRecord(
            mechanics_revision=rev, set_source=set_source, source_hash=source_hash,
            metadata_sha256=metadata_sha, engine_digest=engine_digest, observation_digest=obs_digest)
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
        engine_rec = _ADMITTED_ENGINE_TABLES.get(engine_digest)
    if (engine_rec is None or engine_rec.mechanics_revision != rev
            or engine_rec.metadata_sha256 != metadata_sha):
        raise EngineMechanicsMismatch(
            f'{context}: engine_tables lack ordinary December admission for this metadata')
    from . import engine_device_observation
    observation_tables = engine_device_observation.compile_tables(metadata, catalog=catalog)
    obs_digest = _table_content_digest(observation_tables, context=context)
    with _ADMISSION_LOCK:
        _ADMITTED_TABLE_PAIRS[(engine_digest, obs_digest)] = _TablePairRecord(
            mechanics_revision=rev, set_source=set_source, source_hash=source_hash,
            metadata_sha256=metadata_sha, engine_digest=engine_digest, observation_digest=obs_digest)
    return observation_tables


def _register_admitted_prepared(prepared: Any, *, metadata: Mapping, context: str, declared: Any = None):
    """Module-internal registration called solely by ``v5_device_backend.prepare`` after
    ``compile_admitted_tables`` succeeds."""
    refuse_regression_fixture_world(prepared, metadata, declared, context=context)
    from .v5_device_backend import Prepared
    if type(prepared) is not Prepared:
        raise EngineMechanicsMismatch(f'{context}: exact v5_device_backend.Prepared required')
    rev = require_pool_engine_mechanics(metadata, context=context, declared=declared)
    set_source, source_hash = require_engine_belief_source(prepared.source, context=context)
    cat_set, cat_hash = require_engine_belief_source(getattr(prepared.catalog, 'source', None), context=context)
    if cat_hash != source_hash or cat_set != set_source:
        raise EngineMechanicsMismatch(f'{context}: prepared catalog and source differ')
    engine_digest = _table_content_digest(prepared.engine_tables, context=context)
    obs_digest = _table_content_digest(prepared.observation_tables, context=context)
    with _ADMISSION_LOCK:
        pair = _ADMITTED_TABLE_PAIRS.get((engine_digest, obs_digest))
    if pair is None or pair.mechanics_revision != rev or pair.source_hash != source_hash:
        raise EngineMechanicsMismatch(f'{context}: prepared tables lack ordinary December admission')
    record = _PreparedAdmissionRecord(
        mechanics_revision=rev,
        set_source=set_source,
        source_hash=source_hash,
        catalog_id=id(prepared.catalog),
        pool_sha256=prepared.pool_sha256,
        metadata_sha256=hashlib.sha256(prepared.metadata_json.encode()).hexdigest(),
        source_binding_sha256=hashlib.sha256(prepared.source_binding_json.encode()).hexdigest(),
        category_sha256=prepared.category_sha256,
        category_size=prepared.category_size,
        engine_digest=engine_digest,
        observation_digest=obs_digest,
    )
    key = id(prepared)

    def _cleanup(ref, k=key):
        with _ADMISSION_LOCK:
            existing = _ADMITTED_PREPARED.get(k)
            if existing is not None and existing[0] is ref:
                del _ADMITTED_PREPARED[k]

    ref = weakref.ref(prepared, _cleanup)
    with _ADMISSION_LOCK:
        _ADMITTED_PREPARED[key] = (ref, record)
    return prepared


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
    except (ValueError, TypeError) as exc:
        raise EngineMechanicsMismatch(f'{context}: malformed Prepared metadata_json') from exc
    require_pool_engine_mechanics(parsed_meta, context=context)
    engine_digest = _table_content_digest(engine_tables, context=context)
    obs_digest = _table_content_digest(observation_tables, context=context)
    if engine_digest != record.engine_digest or obs_digest != record.observation_digest:
        raise EngineMechanicsMismatch(
            f'{context}: Prepared engine or observation tables were substituted or mutated '
            f'under a retained binding')
    with _ADMISSION_LOCK:
        pair = _ADMITTED_TABLE_PAIRS.get((engine_digest, obs_digest))
    if pair is None or pair.mechanics_revision != expected:
        raise EngineMechanicsMismatch(
            f'{context}: Prepared table pair is not ordinarily admitted for {expected}')
    return expected


def require_admitted_tables(engine_tables: Any, observation_tables: Any, *, context: str) -> str:
    """Positively verify that a raw ``(engine_tables, observation_tables)`` pair was built
    through ordinary December admission before constructing or caching any numerical program."""
    refuse_regression_fixture_world(engine_tables, observation_tables, context=context)
    expected = _engine_pin()
    engine_digest = _table_content_digest(engine_tables, context=context)
    obs_digest = _table_content_digest(observation_tables, context=context)
    with _ADMISSION_LOCK:
        pair = _ADMITTED_TABLE_PAIRS.get((engine_digest, obs_digest))
    if pair is None or pair.mechanics_revision != expected:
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
