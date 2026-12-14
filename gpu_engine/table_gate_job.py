"""The table gate's job: one supervisor, its manifest, and the only qualifying verdict (docs/table_gate.md).

Computed floating-point outputs are compared only between runs of ONE controlled job, on one device with one runtime
and set of libraries, and only when that job also shows its head tree run twice, in two separately launched processes,
bit-identical over the complete recording. Encodings declare nothing about themselves. The SUPERVISOR's manifest is the
only source of truth:

- ``supervise`` (one process per job, the only writer of the manifest) creates a fresh job folder and in it a fresh,
  empty, job-private compile cache, then launches three children one at a time, each this gate's command line in its
  own tree with a FIXED environment it builds: ``base``, then ``head-1``, then ``head-2``. Both trees must carry the
  supervisor's own gate implementation. Per child it records the role, the pid and the launch and exit times it
  observed, the tree's digest (before launch and after exit), a fresh per-launch tag (written into the encoding file's
  envelope), the physical GPU and the ``CUDA_VISIBLE_DEVICES`` it gave the child, the runtime the child measured
  (``begin_measurement``/``end_measurement``: device identity, libraries, precision and determinism settings, the
  compile cache in effect) and every compile the child requested with its cache key, module digest and cache outcome,
  and the sha256 of the encoding file, taken after the child exits. It measures the recording itself (file digest,
  logical digest, decision count, ordered coordinates). The manifest is published once, after re-hashing every file,
  and never replaces an existing one; a refusal publishes none.
- ``verdict(manifest, files)`` is the only qualifying comparison. It refuses in order (R0..R7, see ``verdict``), then
  compares base with head-1. Its ``Receipt`` carries the manifest digest, the three file digests, the evidence class
  (only ``gpu-replay`` qualifies) and the counts. ``check_receipt`` recomputes everything from the files.

Every record (``Runtime``, ``Child``, ``Cache``, ``Manifest``, ``Receipt``) is an immutable value (a NamedTuple of
exact primitives, tuples and checked records) made only by its constructor function and re-checked in full by every
public reader before any field is used: exact type, exact length, exact type of every field, then values.

Trust boundary: the tool rejects ordinary file substitution, relabelling and reused declarations; it does not defend
against an operator who fabricates the supervisor's manifest. The trusted parts are the supervisor, its launch
environment and the child measurement code (this module, run by each child from its own tree, which must be the
supervisor's own gate implementation). Digests in a manifest identify artifacts inside that one job only; nothing may
pin them across jobs. The offline verifier (``verdict``, ``check_receipt``) cannot establish freshness: an old,
consistent manifest and its files reproduce an old verdict (historical revalidation, not qualification). A recording
whose stated and recomputed logical digests agree is still only as good as the engine that recomputed it.

This module imports neither jax nor the engine at module level.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import secrets
import stat
import subprocess
import sys
import time
from typing import NamedTuple

MANIFEST_SCHEMA = 'pokezero.table_gate.manifest.v1'
RECEIPT_SCHEMA = 'pokezero.table_gate.receipt.v1'
REPORT_ENV = 'POKEZERO_TABLE_GATE_REPORT'   # where a supervised child writes its measurement (set by supervise)
TAG_ENV = 'POKEZERO_TABLE_GATE_TAG'         # the per-launch tag a supervised child writes into its encoding file
ABSENT = 'absent'                           # a field this runtime does not have (e.g. the CUDA libraries on CPU)
ROLES = ('base', 'head-1', 'head-2')
MODES = ('replay', 'fixture')               # replay: base records the corpus, the heads replay it; fixture: each child
                                            # encodes its tree's committed fixture
KINDS = dict(replay='replay', fixture='fixture')   # the encoding header's kind in each mode
EVIDENCE = ('cpu-fixture', 'cpu-replay', 'gpu-fixture', 'gpu-replay')
QUALIFYING = 'gpu-replay'                   # the only evidence class that qualifies
VERDICTS = ('identical', 'different')
OUTCOMES = ('hit', 'miss', 'uncached')         # 'unmeasured' (a failed identity measurement) is never admitted
CACHE_KEY = re.compile(r'[^\s]+-[0-9a-f]{64}')  # JAX's persistent-cache key: the module name, '-', a sha256
CACHE_REUSE = ('shown', 'not observable on cpu')
NONCE_HEX = 32                              # 128 bits
HEX = frozenset('0123456789abcdef')
DIAGNOSTIC = 'diagnostic, not a qualifying comparison'
GATE_FILES = ('gpu_engine/table_gate.py', 'gpu_engine/table_gate_job.py', 'gpu_engine/table_gate_world.py')
INHERITED = ('PATH', 'HOME', 'TMPDIR', 'LANG', 'LD_LIBRARY_PATH', 'POKEZERO_SHOWDOWN_ROOT')
# The compile-cache settings every child runs with (fixed by the supervisor, verified in each child's measurement).
CACHE_SETTINGS = dict(JAX_ENABLE_COMPILATION_CACHE='true', JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='0',
                      JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES='-1',
                      JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES='xla_gpu_per_fusion_autotune_cache_dir')
MIN_COMPILE_SECS, MIN_ENTRY_BYTES, XLA_CACHES = '0.0', -1, 'xla_gpu_per_fusion_autotune_cache_dir'


class Refused(ValueError):
    """The gate refuses an incomplete, malformed, unbound or unprovable comparison instead of reporting on it."""


# ------------------------------------------------------------------------------------------------ records

class Runtime(NamedTuple):
    """What a child measured about its runtime at exit, after all configuration (``end_measurement``)."""
    python: str
    jax: str
    jaxlib: str
    numpy: str
    platform: str
    cpu: str
    backend: str
    device_kind: str
    device_count: int
    device_uuid: str
    visible_devices: str
    jax_visible_devices: str
    default_device: str
    matmul_precision: str
    x64: bool
    default_prng: str
    xla_flags: str
    tf32_override: str
    cublas_workspace_config: str
    driver: str
    cuda_driver_api: str
    cuda_runtime: str
    cublas: str
    cudnn: str
    cuda_plugin: str
    cuda_compiler: str
    cache_enabled: bool
    compile_cache: str
    cache_min_compile_secs: str
    cache_min_entry_bytes: int
    xla_caches: str


class Child(NamedTuple):
    """One process the supervisor launched, as the supervisor observed it and as the child measured itself."""
    role: str
    pid: int
    launched_ns: int
    exited_ns: int
    exit_code: int
    tree: str
    gate: str
    tag: str
    gpu_uuid: str
    visible_devices: str
    runtime: Runtime
    compiles: tuple            # ((cache key, module sha256, outcome), ...) in request order
    recording: str             # the logical recording digest this child RECOMPUTED from what it read, or ABSENT
    cache_before: int
    cache_after: int
    encoding: str


class Cache(NamedTuple):
    """The job's compile cache: a fresh job-private folder, empty at start."""
    path: str
    empty_at_start: bool
    entries_at_end: int


class Manifest(NamedTuple):
    """The supervisor's record of one job (the only source of truth about it)."""
    schema: str
    nonce: str
    mode: str
    evidence: str
    image: str
    base_tree: str
    head_tree: str
    gate: str
    recording_file: str
    recording_digest: str
    decisions: int
    coordinates: str
    environment: tuple         # ((name, value), ...): the fixed environment common to every child, sorted by name
    cache: Cache
    children: tuple            # (base, head-1, head-2)


class Receipt(NamedTuple):
    """What a verdict found, bound to the manifest and the three files it read."""
    schema: str
    manifest: str
    evidence: str
    qualifying: bool
    cache_reuse: str
    base: str
    head_1: str
    head_2: str
    verdict: str
    states: int
    bytes_compared: int
    differing_bytes: int
    self_bytes_compared: int
    head_2_cache_hits: int
    channels: tuple            # ((channel, bytes, differing bytes), ...) sorted by channel


RECORDS = (Runtime, Child, Cache, Manifest, Receipt)
_TYPES = {
    Runtime: dict(device_count=int, x64=bool, cache_enabled=bool, cache_min_entry_bytes=int),
    Child: dict(pid=int, launched_ns=int, exited_ns=int, exit_code=int, runtime=Runtime, compiles=tuple,
                cache_before=int, cache_after=int),
    Cache: dict(empty_at_start=bool, entries_at_end=int),
    Manifest: dict(decisions=int, environment=tuple, cache=Cache, children=tuple),
    Receipt: dict(qualifying=bool, states=int, bytes_compared=int, differing_bytes=int, self_bytes_compared=int,
                  head_2_cache_hits=int, channels=tuple),
}
# Runtime fields that may be the empty string (an unset variable); every other str field is non-empty.
_MAY_BE_EMPTY = {Runtime: {'xla_flags', 'visible_devices'}, Child: {'visible_devices'}}


def _field_type(cls, name):
    return _TYPES[cls].get(name, str)


def _record_class(value):
    """The record class ``value`` is exactly an instance of, by identity (never membership or isinstance), or None."""
    return next((cls for cls in RECORDS if type(value) is cls), None)


def _is_record_class(kind):
    return any(kind is cls for cls in RECORDS)


def _hex(value, n=64):
    return len(value) == n and set(value) <= HEX


def _shape(v, cls, what):
    """Rules 1-3 of the validator checklist: exact class, exact length BEFORE any field access, exact field types."""
    if type(v) is not cls:
        raise Refused(f'{what}: not a {cls.__name__} (got {type(v).__name__})')
    if len(v) != len(cls._fields):
        raise Refused(f'{what}: a {cls.__name__} has exactly {len(cls._fields)} fields (got {len(v)})')
    for name, value in zip(cls._fields, tuple.__iter__(v)):
        want = _field_type(cls, name)
        if _is_record_class(want):
            _CHECKS[want](value, f'{what}.{name}')
        elif type(value) is not want:
            raise Refused(f'{what}.{name}: must be exactly {want.__name__} (got {type(value).__name__})')
        elif want is str and not value and name not in _MAY_BE_EMPTY.get(cls, ()):
            raise Refused(f'{what}.{name}: empty (a field the runtime does not have is {ABSENT!r})')


def _triples(value, what, kinds):
    """A tuple of exact tuples of the given exact element types."""
    if type(value) is not tuple:
        raise Refused(f'{what}: not a tuple')
    for index, entry in enumerate(value):
        if type(entry) is not tuple or len(entry) != len(kinds) or any(type(x) is not k for x, k in zip(entry, kinds)):
            raise Refused(f'{what}[{index}]: not ({", ".join(k.__name__ for k in kinds)})')
    return value


def _checked_runtime(v, what='runtime'):
    _shape(v, Runtime, what)
    if v.device_count != 1:
        raise Refused(f'{what}.device_count: exactly one visible local device is required (got {v.device_count})')
    if v.jax_visible_devices != 'all' or v.default_device != 'none':
        raise Refused(f'{what}: a JAX device selection overrides the supervisor\'s (jax_cuda_visible_devices '
                      f'{v.jax_visible_devices!r}, jax_default_device {v.default_device!r})')
    return v


def _checked_child(v, what='child'):
    _shape(v, Child, what)
    if v.role not in ROLES:
        raise Refused(f'{what}.role: {v.role!r} is not one of {", ".join(ROLES)}')
    if v.pid <= 0 or v.launched_ns <= 0 or v.exited_ns <= v.launched_ns:
        raise Refused(f'{what}: not a launch the supervisor observed (pid and times positive, a positive duration)')
    if v.cache_before < 0 or v.cache_after < v.cache_before:
        raise Refused(f'{what}: impossible compile-cache counts')
    for name in ('tree', 'gate', 'encoding'):
        if not _hex(getattr(v, name)):
            raise Refused(f'{what}.{name}: not a sha256 (64 lower-case hex digits)')
    if not _hex(v.tag, NONCE_HEX):
        raise Refused(f'{what}.tag: not 128 bits of lower-case hex')
    if v.recording != ABSENT and not _hex(v.recording):
        raise Refused(f'{what}.recording: not a sha256 (64 lower-case hex digits) or {ABSENT!r}')
    if v.gpu_uuid == ABSENT:
        if v.visible_devices != '':
            raise Refused(f'{what}: CUDA_VISIBLE_DEVICES must be "" for a CPU child')
    elif not v.gpu_uuid.startswith('GPU-') or v.visible_devices != v.gpu_uuid:
        raise Refused(f'{what}: CUDA_VISIBLE_DEVICES must be exactly the physical GPU UUID given to the child')
    if v.runtime.visible_devices != v.visible_devices or v.runtime.device_uuid != v.gpu_uuid:
        raise Refused(f'{what}: the device the child measured is not the one the supervisor gave it')
    if (v.gpu_uuid == ABSENT) != (v.runtime.backend == 'cpu'):
        raise Refused(f'{what}: the child computed on {v.runtime.backend!r}, not the device it was given')
    _triples(v.compiles, f'{what}.compiles', (str, str, str))
    for index, (key, module, outcome) in enumerate(v.compiles):
        if CACHE_KEY.fullmatch(key) is None or not _hex(module) or module == '0' * 64 or outcome not in OUTCOMES:
            raise Refused(f'{what}.compiles[{index}]: not a measured compile identity (a real persistent-cache key, a '
                          f'real module sha256 and one of {", ".join(OUTCOMES)}); a failed measurement never qualifies')
    return v


def _checked_cache(v, what='cache'):
    _shape(v, Cache, what)
    if not os.path.isabs(v.path):
        raise Refused(f'{what}.path: not an absolute path')
    if v.entries_at_end < 0:
        raise Refused(f'{what}.entries_at_end: negative')
    return v


def _checked_children(children, what='manifest.children'):
    if type(children) is not tuple or len(children) != len(ROLES):
        raise Refused(f'{what}: exactly {len(ROLES)} children, as a tuple ({", ".join(ROLES)})')
    for index, (kid, role) in enumerate(zip(children, ROLES)):
        _checked_child(kid, f'{what}[{index}]')
        if kid.role != role:
            raise Refused(f'{what}[{index}]: role {kid.role!r} where {role!r} is required (order: {", ".join(ROLES)})')
    return children


def _checked_environment(env, what='manifest.environment'):
    _triples(env, what, (str, str))
    names = [name for name, _ in env]
    if names != sorted(set(names)) or not all(names):
        raise Refused(f'{what}: names must be distinct, non-empty and sorted')
    values = dict(env)
    for name, value in CACHE_SETTINGS.items():
        if values.get(name) != value:
            raise Refused(f'{what}: {name} must be {value!r} (got {values.get(name)!r})')
    for name in ('JAX_COMPILATION_CACHE_DIR', 'XLA_FLAGS', 'NVIDIA_TF32_OVERRIDE', 'CUBLAS_WORKSPACE_CONFIG',
                 'CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'PYTHONDONTWRITEBYTECODE'):
        if name not in values:
            raise Refused(f'{what}: {name} is not fixed')
    unknown = sorted(set(names) - set(INHERITED) - set(CACHE_SETTINGS) - {
        'JAX_COMPILATION_CACHE_DIR', 'XLA_FLAGS', 'NVIDIA_TF32_OVERRIDE', 'CUBLAS_WORKSPACE_CONFIG',
        'CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS', 'PYTHONDONTWRITEBYTECODE'})
    if unknown:
        raise Refused(f'{what}: variables outside the fixed set: {", ".join(unknown)}')
    return values


def _checked_manifest(v, what='manifest'):
    _shape(v, Manifest, what)
    if v.schema != MANIFEST_SCHEMA:
        raise Refused(f'{what}.schema: {v.schema!r} is not {MANIFEST_SCHEMA!r}')
    if not _hex(v.nonce, NONCE_HEX):
        raise Refused(f'{what}.nonce: not 128 bits of lower-case hex')
    if v.mode not in MODES:
        raise Refused(f'{what}.mode: {v.mode!r} is not one of {", ".join(MODES)}')
    for name in ('base_tree', 'head_tree', 'gate', 'recording_file', 'recording_digest', 'coordinates'):
        if not _hex(getattr(v, name)):
            raise Refused(f'{what}.{name}: not a sha256 (64 lower-case hex digits)')
    if v.decisions <= 0:
        raise Refused(f'{what}.decisions: a recording of no decision states')
    env = _checked_environment(v.environment, f'{what}.environment')
    _checked_children(v.children, f'{what}.children')
    gpu = v.children[0].gpu_uuid != ABSENT
    if v.evidence not in EVIDENCE or v.evidence != f'{"gpu" if gpu else "cpu"}-{v.mode}':
        raise Refused(f'{what}.evidence: {v.evidence!r} is not the class of this job ({"gpu" if gpu else "cpu"}, {v.mode})')
    if not v.cache.empty_at_start:
        raise Refused(f'{what}.cache: not empty at the start of the job (entries from elsewhere are not admitted)')
    if env['JAX_COMPILATION_CACHE_DIR'] != v.cache.path:
        raise Refused(f"{what}: the children's compile cache is not the job's own")
    tags = [kid.tag for kid in v.children]
    if len(set(tags)) != len(tags):
        raise Refused(f'{what}: the per-launch tags are not distinct')
    for kid in v.children:
        r = kid.runtime
        if kid.exit_code != 0:
            raise Refused(f'{what}: {kid.role} exited {kid.exit_code}')
        if (r.cache_enabled, r.compile_cache, r.cache_min_compile_secs, r.cache_min_entry_bytes, r.xla_caches) != (
                True, v.cache.path, MIN_COMPILE_SECS, MIN_ENTRY_BYTES, XLA_CACHES):
            raise Refused(f"{what}: {kid.role} did not run with the job's own compile cache, enabled, keeping every "
                          'entry')
        if (r.xla_flags, r.tf32_override, r.cublas_workspace_config) != (
                env['XLA_FLAGS'], env['NVIDIA_TF32_OVERRIDE'] or ABSENT, env['CUBLAS_WORKSPACE_CONFIG'] or ABSENT):
            raise Refused(f'{what}: {kid.role} did not run with the fixed determinism settings')
        if kid.visible_devices != env['CUDA_VISIBLE_DEVICES']:
            raise Refused(f'{what}: {kid.role} was not given the job\'s device')
        if kid.cache_after > v.cache.entries_at_end:
            raise Refused(f'{what}: {kid.role} counted more cache entries than the job ended with')
    return v


def _checked_channels(channels, what='receipt.channels'):
    _triples(channels, what, (str, int, int))
    if not channels:
        raise Refused(f'{what}: no channel')
    names = [c[0] for c in channels]
    if names != sorted(set(names)) or not all(names):
        raise Refused(f'{what}: channels must be distinct, named and in order')
    for index, (_, size, differing) in enumerate(channels):
        if size <= 0 or not 0 <= differing <= size:
            raise Refused(f'{what}[{index}]: no bytes, or differing bytes out of range')
    return channels


def _checked_receipt(v, what='receipt'):
    _shape(v, Receipt, what)
    if v.schema != RECEIPT_SCHEMA:
        raise Refused(f'{what}.schema: {v.schema!r} is not {RECEIPT_SCHEMA!r}')
    for name in ('manifest', 'base', 'head_1', 'head_2'):
        if not _hex(getattr(v, name)):
            raise Refused(f'{what}.{name}: not a sha256 (64 lower-case hex digits)')
    if v.evidence not in EVIDENCE or v.qualifying != (v.evidence == QUALIFYING):
        raise Refused(f'{what}: evidence {v.evidence!r} with qualifying {v.qualifying} (only {QUALIFYING} qualifies)')
    if v.cache_reuse not in CACHE_REUSE or (v.cache_reuse != 'shown' and (v.evidence[:3] != 'cpu' or v.head_2_cache_hits)):
        raise Refused(f'{what}.cache_reuse: {v.cache_reuse!r} (reuse not shown is admitted for CPU evidence only)')
    if v.verdict not in VERDICTS:
        raise Refused(f'{what}.verdict: {v.verdict!r} is not one of {", ".join(VERDICTS)}')
    _checked_channels(v.channels, f'{what}.channels')
    if v.states <= 0 or v.bytes_compared <= 0 or v.self_bytes_compared != v.bytes_compared or v.head_2_cache_hits < 0:
        raise Refused(f'{what}: no measurement (states and bytes positive, the self-comparison over the same bytes)')
    if sum(c[1] for c in v.channels) != v.bytes_compared or sum(c[2] for c in v.channels) != v.differing_bytes:
        raise Refused(f'{what}: the channels do not add up to the totals')
    if (v.verdict == 'identical') != (v.differing_bytes == 0):
        raise Refused(f'{what}: the verdict does not match the differing bytes')
    return v


_CHECKS = {Runtime: _checked_runtime, Child: _checked_child, Cache: _checked_cache, Manifest: _checked_manifest,
           Receipt: _checked_receipt}


def _validated_comparison(cls):
    """A record's ``__eq__``, ``__ne__`` and ``__hash__`` check both operands (the full checklist) first: a forged
    record (True for 1, a str-like, an over-long instance) never compares or hashes equal to a checked one."""
    check = _CHECKS[cls]

    def __eq__(self, other):
        check(self, f'{cls.__name__} (left of ==)')
        check(other, f'{cls.__name__} (right of ==)')
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        return not __eq__(self, other)

    def __hash__(self):
        check(self, f'{cls.__name__} (hashed)')
        return tuple.__hash__(self)
    cls.__eq__, cls.__ne__, cls.__hash__ = __eq__, __ne__, __hash__


for _cls in RECORDS:
    _validated_comparison(_cls)
del _cls


def _build(cls, fields, what):
    if type(fields) is not dict or set(fields) != set(cls._fields):
        missing = sorted(set(cls._fields) - set(fields)) if type(fields) is dict else []
        extra = sorted(set(fields) - set(cls._fields)) if type(fields) is dict else []
        raise Refused(f'{what}: exactly the fields {", ".join(cls._fields)} (missing {missing}, unknown {extra})')
    return _CHECKS[cls](tuple.__new__(cls, tuple(fields[name] for name in cls._fields)), what)


def runtime(**fields) -> Runtime:
    """A checked Runtime (every field named, exact types)."""
    return _build(Runtime, fields, 'runtime')


def child(**fields) -> Child:
    """A checked Child."""
    return _build(Child, fields, 'child')


def cache(**fields) -> Cache:
    """A checked Cache."""
    return _build(Cache, fields, 'cache')


def manifest(**fields) -> Manifest:
    """A checked Manifest."""
    return _build(Manifest, fields, 'manifest')


def receipt(**fields) -> Receipt:
    """A checked Receipt."""
    return _build(Receipt, fields, 'receipt')


# ------------------------------------------------------------------------------------------------ serialisation

_NESTED = {(Manifest, 'children'): Child}
_ROWS = {(Child, 'compiles'): 3, (Manifest, 'environment'): 2, (Receipt, 'channels'): 3}


def _plain(v):
    """A record as plain JSON values (records become objects with exactly their fields)."""
    if _record_class(v) is not None:
        return {name: _plain(value) for name, value in zip(type(v)._fields, tuple.__iter__(v))}
    if type(v) is tuple:
        return [_plain(x) for x in v]
    return v


def _canonical(v):
    return json.dumps(_plain(v), sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def _from_plain(cls, data, what):
    if type(data) is not dict or set(data) != set(cls._fields):
        keys = sorted(data) if type(data) is dict else type(data).__name__
        raise Refused(f'{what}: exactly the keys {", ".join(cls._fields)} (got {keys})')
    fields = {}
    for name in cls._fields:
        want, value = _field_type(cls, name), data[name]
        if _is_record_class(want):
            value = _from_plain(want, value, f'{what}.{name}')
        elif (cls, name) in _NESTED:
            if type(value) is not list:
                raise Refused(f'{what}.{name}: not a list')
            value = tuple(_from_plain(_NESTED[cls, name], x, f'{what}.{name}[{i}]') for i, x in enumerate(value))
        elif (cls, name) in _ROWS:
            if type(value) is not list or not all(type(x) is list for x in value):
                raise Refused(f'{what}.{name}: not a list of lists')
            value = tuple(tuple(x) for x in value)
        fields[name] = value
    return _build(cls, fields, what)


def _unique_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise Refused(f'duplicate JSON keys: {sorted({k for k in keys if keys.count(k) > 1})}')
    return dict(pairs)


def _load(cls, path, what):
    try:
        with open(path, 'rb') as stream:
            raw = stream.read()
    except OSError as error:
        raise Refused(f'{what}: unreadable ({type(error).__name__})') from None   # no path in a refusal
    try:
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_keys,
                          parse_constant=lambda name: (_ for _ in ()).throw(ValueError(f'{name} is not JSON')))
    except (UnicodeDecodeError, ValueError) as error:
        raise Refused(f'{what}: not JSON ({error})') from None
    return _from_plain(cls, data, what)


def manifest_json(m: Manifest) -> str:
    """The canonical JSON of a checked manifest (what the supervisor publishes; its sha256 is ``digest``)."""
    return _canonical(_checked_manifest(m))


def load_manifest(path) -> Manifest:
    """The manifest a file holds: exact keys (no duplicates) and exact JSON types at every level (a bool is not an
    int), else refused."""
    return _load(Manifest, path, 'manifest')


def receipt_json(r: Receipt) -> str:
    """The canonical JSON of a checked receipt."""
    return _canonical(_checked_receipt(r))


def load_receipt(path) -> Receipt:
    """The receipt a file holds, checked like ``load_manifest``."""
    return _load(Receipt, path, 'receipt')


def digest(record: Runtime | Child | Cache | Manifest | Receipt) -> str:
    """sha256 of a checked record's canonical JSON (every element)."""
    cls = _record_class(record)
    if cls is None:
        raise Refused(f'digest: not a gate record (got {type(record).__name__})')
    return hashlib.sha256(_canonical(_CHECKS[cls](record)).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ the child's measurement

def _distribution(*names):
    from importlib.metadata import PackageNotFoundError, version
    found = []
    for name in names:
        try:
            found.append(f'{name} {version(name)}')
        except PackageNotFoundError:
            pass
    return ', '.join(found) or ABSENT


def _cuda_version(name):
    try:
        from jax._src import lib
        versions = getattr(lib, 'cuda_versions', None)
        value = None if versions is None else getattr(versions, name)()
    except Exception:  # noqa: BLE001 - no plugin, or a plugin without this query: the field is absent
        value = None
    return ABSENT if value in (None, '', 0) else str(value)


def _driver_version():
    try:
        with open('/proc/driver/nvidia/version') as stream:
            for word in stream.read().split():
                if word[:1].isdigit() and '.' in word:
                    return word
    except OSError:
        pass
    return ABSENT


def _cuda_device():
    """(physical UUID of CUDA device 0 as this process sees it, CUDA driver API version), from the CUDA driver API."""
    import ctypes
    try:
        lib = ctypes.CDLL('libcuda.so.1')
    except OSError:
        return ABSENT, ABSENT
    version, device = ctypes.c_int(0), ctypes.c_int(0)
    if lib.cuInit(0) != 0 or lib.cuDriverGetVersion(ctypes.byref(version)) != 0:
        return ABSENT, ABSENT
    raw = (ctypes.c_ubyte * 16)()
    query = getattr(lib, 'cuDeviceGetUuid_v2', None) or lib.cuDeviceGetUuid
    if lib.cuDeviceGet(ctypes.byref(device), 0) != 0 or query(raw, device) != 0:
        return ABSENT, str(version.value)
    h = bytes(raw).hex()
    return f'GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}', str(version.value)


def _cpu_model():
    try:
        with open('/proc/cpuinfo') as stream:
            for line in stream:
                if line.lower().startswith('model name') and ':' in line:
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or ABSENT


def _jaxlib_version():
    try:
        from importlib.metadata import version
        return version('jaxlib')
    except Exception:  # noqa: BLE001 - not installed as a distribution
        from jax._src.lib import version_str
        return version_str


def measure_runtime() -> Runtime:
    """This process's effective runtime, read now (a child reads it at exit, after all configuration): interpreter and
    libraries, CPU, backend and its local devices, the physical GPU it sees (CUDA driver API) and the visible-device
    and default-device settings, effective matmul precision, x64 and PRNG, the determinism environment (XLA_FLAGS,
    NVIDIA_TF32_OVERRIDE, CUBLAS_WORKSPACE_CONFIG), the GPU driver, CUDA driver API, runtime, cuBLAS, cuDNN, plugin
    and compiler versions of the backend that computes (ABSENT on CPU, even where a CUDA plugin is installed), and the
    compile cache in effect."""
    import jax
    import numpy
    values = jax.config.values
    devices = jax.local_devices()
    gpu = jax.default_backend() in ('gpu', 'cuda')
    cuda = _cuda_version if gpu else (lambda name: ABSENT)
    uuid, api = _cuda_device() if gpu else (ABSENT, ABSENT)
    default = values.get('jax_default_device')
    return runtime(
        python=f'{platform.python_implementation()} {platform.python_version()}',
        jax=jax.__version__, jaxlib=_jaxlib_version(), numpy=numpy.__version__,
        platform=f'{sys.platform} {platform.machine()}', cpu=_cpu_model(),
        backend=jax.default_backend(), device_kind=','.join(sorted({d.device_kind for d in devices})),
        device_count=len(devices), device_uuid=uuid, visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        jax_visible_devices=str(values.get('jax_cuda_visible_devices', 'all')),
        default_device='none' if default is None else str(default),
        matmul_precision=str(values.get('jax_default_matmul_precision') or 'default'),
        x64=bool(values.get('jax_enable_x64')), default_prng=str(values.get('jax_default_prng_impl') or 'default'),
        xla_flags=os.environ.get('XLA_FLAGS', ''),
        tf32_override=os.environ.get('NVIDIA_TF32_OVERRIDE') or ABSENT,
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG') or ABSENT,
        driver=_driver_version() if gpu else ABSENT, cuda_driver_api=api,
        cuda_runtime=cuda('cuda_runtime_get_version'), cublas=cuda('cublas_get_version'),
        cudnn=cuda('cudnn_get_version'),
        cuda_plugin=_distribution('jax-cuda12-plugin', 'jax-cuda12-pjrt', 'jax-cuda13-plugin', 'jax-cuda13-pjrt') if gpu else ABSENT,
        cuda_compiler=_distribution('nvidia-cuda-nvcc-cu12', 'nvidia-cuda-nvcc') if gpu else ABSENT,
        cache_enabled=bool(values.get('jax_enable_compilation_cache')),
        compile_cache=str(values.get('jax_compilation_cache_dir') or ABSENT),
        cache_min_compile_secs=str(float(values.get('jax_persistent_cache_min_compile_time_secs', -1))),
        cache_min_entry_bytes=int(values.get('jax_persistent_cache_min_entry_size_bytes', 0)),
        xla_caches=str(values.get('jax_persistent_cache_enable_xla_caches') or ABSENT))


_COMPILES = []
_OUTCOME = []
_RECORDING = []


def note_recording(logical: str) -> None:
    """In a supervised child: the logical digest of the recording (or stored fixture) this process RECOMPUTED from what
    it read (``table_gate.recording_digest`` / ``snapshot_digest``); reported by ``end_measurement``."""
    if type(logical) is not str or not _hex(logical):
        raise Refused('note_recording: not a sha256 (64 lower-case hex digits)')
    _RECORDING.append(logical)


def begin_measurement() -> None:
    """In a supervised child (REPORT_ENV set), at start: record every compile this process requests from JAX (its
    persistent-cache key as ``table_gate.stop_at_cache_key`` computes it, the module's canonical sha256, and whether the
    persistent cache hit, missed or was not used for it). Outside a supervisor it does nothing."""
    if not os.environ.get(REPORT_ENV) or _OUTCOME:
        return
    from jax import monitoring
    from jax._src import cache_key as keys
    from jax._src import compilation_cache, compiler, config
    _OUTCOME.append(None)

    def listen(event, **kwargs):
        if event == '/jax/compilation_cache/cache_hits':
            _OUTCOME[-1] = 'hit'
        elif event == '/jax/compilation_cache/cache_misses':
            _OUTCOME[-1] = 'miss'
    monitoring.register_event_listener(listen)
    real = compiler.compile_or_get_cached

    def recorded(backend, computation, devices, compile_options, *rest, **kw):
        measured = True
        try:
            ignore = config.remove_custom_partitioning_ptr_from_cache_key.value
            module = hashlib.sha256(keys._canonicalize_ir(computation, ignore)).hexdigest()
            key = compilation_cache.get_cache_key(computation, devices, compile_options, backend, ignore)
        except Exception as error:  # noqa: BLE001 - a failed measurement is recorded as such and refused by the supervisor
            module, key, measured = '', f'unkeyed: {type(error).__name__}', False
        _OUTCOME[-1] = 'uncached'
        out = real(backend, computation, devices, compile_options, *rest, **kw)
        _COMPILES.append((key, module, _OUTCOME[-1] if measured else 'unmeasured'))
        return out
    compiler.compile_or_get_cached = recorded


def end_measurement() -> None:
    """In a supervised child, at the end of its work: write {pid, runtime (measured now), compiles} to the supervisor's
    path, once (exclusive). Outside a supervisor it does nothing."""
    path = os.environ.get(REPORT_ENV)
    if not path:
        return
    recomputed = _RECORDING[-1] if _RECORDING and len(set(_RECORDING)) == 1 else ABSENT
    text = json.dumps(dict(pid=os.getpid(), runtime=_plain(measure_runtime()), compiles=[list(c) for c in _COMPILES],
                           recording=recomputed), sort_keys=True)
    with open(path, 'x') as stream:
        stream.write(text)


def launch_tag() -> str | None:
    """The per-launch tag the supervisor gave this process (written into its encoding file's envelope), or None."""
    return os.environ.get(TAG_ENV) or None


# ------------------------------------------------------------------------------------------------ digests

def file_digest(path) -> str:
    """sha256 of a file's bytes."""
    with open(path, 'rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def tree_digest(root) -> str:
    """sha256 over a source tree: every regular file's relative path, executable bit and content digest, in path
    order. A symbolic link or other special file refuses."""
    root = Path(root)
    if not root.is_dir():
        raise Refused('tree: not a folder')
    h = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise Refused(f'tree: {rel} is a symbolic link or special file')
        if path.is_file():
            h.update(f'{rel}\0{os.access(path, os.X_OK):d}\0{file_digest(path)}\n'.encode())
    return h.hexdigest()


def gate_digest(root) -> str:
    """sha256 over the gate implementation in a tree (GATE_FILES: each path and content digest)."""
    h = hashlib.sha256()
    for rel in GATE_FILES:
        path = Path(root) / rel
        if path.is_symlink() or not path.is_file():
            raise Refused(f'tree: no gate implementation file {rel}')
        h.update(f'{rel}\0{file_digest(path)}\n'.encode())
    return h.hexdigest()


def coordinate_digest(game, step, seat) -> str:
    """sha256 of ordered decision coordinates: (step, game, seat) rows as little-endian int64."""
    import numpy as np
    rows = np.stack([np.asarray(step), np.asarray(game), np.asarray(seat)], 1).astype('<i8')
    return hashlib.sha256(rows.tobytes()).hexdigest()


def _coordinates_of_masks(steps, requested):
    import numpy as np
    at = np.argwhere(np.asarray(requested, bool))      # (stored step, game, seat) in order
    return np.asarray(steps)[at[:, 0]], at[:, 1], at[:, 2]


def _states_of(mode, data):
    """(logical digest the file states or None, decision count, ordered coordinate digest) of a recording (replay) or a
    stored fixture (fixture), recomputed from its bytes: the decision coordinates are where its masks request a
    decision, in (step, game, seat) order."""
    import numpy as np
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as stored:
            requested = stored['requested']
            if mode == 'replay':
                logical = json.loads(stored['meta'].tobytes()).get('recording_sha256')
                steps = np.arange(len(requested))
            else:
                logical, steps = None, stored['steps']
    except (OSError, KeyError, ValueError, AttributeError) as error:
        raise Refused(f'recording: not a recording or fixture that can be measured ({error})') from None
    if requested.ndim != 3 or requested.shape[2] != 2 or requested.dtype != np.bool_ or len(steps) != len(requested):
        raise Refused('recording: malformed decision masks')
    step, game, seat = _coordinates_of_masks(steps, requested)
    return logical, int(len(step)), coordinate_digest(game, step, seat)


def _stored_digest(data):
    """sha256 over every array a stored fixture file holds, in name order: name, shape, dtype and bytes (the canonical
    corpus's ``fixture_sha256`` pin, as ``table_gate_world.fixture_digest`` computes it)."""
    import numpy as np
    h = hashlib.sha256()
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as stored:
            for name in sorted(stored.files):
                a = np.ascontiguousarray(stored[name])
                h.update(f'{name}|{a.shape}|{a.dtype.str}|'.encode())
                h.update(a.tobytes())
    except (OSError, ValueError) as error:
        raise Refused(f'fixture: not a stored fixture ({error})') from None
    return h.hexdigest()


def _measure_recording(mode, path, root):
    """(file sha256, logical digest, decisions, coordinate digest) of the states the children read, measured here."""
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    logical, decisions, coordinates = _states_of(mode, data)
    if mode == 'fixture':
        pins = _pins(root)
        if _stored_digest(data) != pins['fixture_sha256']:
            raise Refused('fixture: the states file is not the canonical corpus (its stored arrays are not the pinned ones)')
        logical = pins['snapshot_sha256']
    if type(logical) is not str or not _hex(logical):
        raise Refused('recording: no logical digest')
    return sha, logical, decisions, coordinates


def _pins(root):
    """The canonical corpus's pins as the supervisor's own gate implementation states them (CANONICAL_CORPUS)."""
    import ast
    tree = ast.parse((Path(root) / 'gpu_engine' / 'table_gate_world.py').read_text())
    for node in tree.body:
        if type(node) is ast.Assign and any(getattr(t, 'id', None) == 'CANONICAL_CORPUS' for t in node.targets):
            call = node.value
            return {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    raise Refused('the gate implementation states no canonical corpus')


# ------------------------------------------------------------------------------------------------ the supervisor

def _gpu_uuids():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True,
                             timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _entries(folder):
    return sum(1 for p in Path(folder).rglob('*') if p.is_file())


def _regular(path, what):
    try:
        info = os.lstat(path)
    except OSError:
        raise Refused(f'{what}: not written') from None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise Refused(f'{what}: not a regular file of its own (a link or an alias)')


def _command(mode, role, job_dir):
    out = str(job_dir / f'{role}.npz')
    if mode == 'fixture':
        return ['encode', out]
    if role == 'base':
        return ['record', str(job_dir / 'recording.npz'), '--encoded', out, '--corpus']
    return ['replay', str(job_dir / 'recording.npz'), out, '--corpus']


def supervise(job_dir, *, base_tree, head_tree, mode, device, xla_flags='', tf32_override='0',
              cublas_workspace_config=':4096:8', image=ABSENT, timeout=9000, gate_root=None, python=None,
              log=None) -> Manifest:
    """Run one job and publish its manifest (``<job_dir>/manifest.json``), the only writer of it.

    ``job_dir`` must not exist. ``device`` is ``'cpu'`` or a physical GPU UUID on this host (``GPU-...``), given to
    every child as its only visible device. ``gate_root`` (default: this module's own tree; the command line always
    uses that) holds the verified gate implementation both trees must carry. The children run one at a time (base,
    head-1, head-2), each ``python -B -m gpu_engine.table_gate_world`` in its tree, with an environment built here
    (INHERITED variables only, plus the fixed device, determinism, cache and per-launch settings). Any refusal or
    non-zero exit stops the job and no manifest is published. Returns the manifest."""
    if mode not in MODES:
        raise Refused(f'mode {mode!r} is not one of {", ".join(MODES)}')
    for name, value in (('xla_flags', xla_flags), ('tf32_override', tf32_override),
                        ('cublas_workspace_config', cublas_workspace_config), ('image', image)):
        if type(value) is not str:
            raise Refused(f'{name}: not a str')
    if 'cache' in xla_flags:
        raise Refused('xla_flags: names a cache; the job\'s caches are fixed by the supervisor')
    if device == 'cpu':
        gpu_uuid, visible, platforms = ABSENT, '', 'cpu'
    else:
        if type(device) is not str or not device.startswith('GPU-') or device not in _gpu_uuids():
            raise Refused('device: not "cpu" and not a physical GPU UUID on this host')
        gpu_uuid = visible = device
        platforms = 'cuda'
    gate_root = Path(gate_root or Path(__file__).resolve().parents[1])
    gate = gate_digest(gate_root)
    job_dir = Path(job_dir).absolute()
    trees = {'base': Path(base_tree).absolute(), 'head-1': Path(head_tree).absolute(), 'head-2': Path(head_tree).absolute()}
    os.mkdir(job_dir)                                  # refuses an existing folder
    folder = job_dir / 'compile-cache'
    os.mkdir(folder)
    empty = not any(folder.iterdir())
    nonce = secrets.token_hex(NONCE_HEX // 2)
    common = {name: os.environ[name] for name in INHERITED if name in os.environ}
    common.update(CACHE_SETTINGS, JAX_COMPILATION_CACHE_DIR=str(folder), XLA_FLAGS=xla_flags,
                  NVIDIA_TF32_OVERRIDE=tf32_override, CUBLAS_WORKSPACE_CONFIG=cublas_workspace_config,
                  CUDA_VISIBLE_DEVICES=visible, JAX_PLATFORMS=platforms, PYTHONDONTWRITEBYTECODE='1')
    digests = {'base': tree_digest(trees['base']), 'head': tree_digest(trees['head-1'])}
    for role in ('base', 'head-1'):
        try:
            carried = gate_digest(trees[role])
        except Refused:
            carried = None
        if carried != gate:
            raise Refused(f"{role}: its tree does not carry the supervisor's gate implementation")
    recording = job_dir / 'recording.npz' if mode == 'replay' else trees['head-1'] / 'tests/fixtures/table_gate/states.npz'
    if mode == 'fixture' and file_digest(trees['base'] / 'tests/fixtures/table_gate/states.npz') != file_digest(recording):
        raise Refused("fixture: the base tree's committed fixture is not the head tree's")
    measured_states = None
    children, outputs = [], {}
    for role in ROLES:
        tree = trees[role]
        before = tree_digest(tree)
        if before != digests['base' if role == 'base' else 'head']:
            raise Refused(f'{role}: its tree changed during the job')
        out = job_dir / f'{role}.npz'
        report = job_dir / f'{role}.measurement.json'
        fresh = [out, report] + ([recording] if mode == 'replay' and role == 'base' else [])
        if any(os.path.lexists(p) for p in fresh):
            raise Refused(f'{role}: an output exists before its launch')
        tag = secrets.token_hex(NONCE_HEX // 2)
        env = dict(common, PYTHONPATH=f'{tree / "src"}{os.pathsep}{tree}', **{REPORT_ENV: str(report), TAG_ENV: tag})
        argv = [python or sys.executable, '-B', '-m', 'gpu_engine.table_gate_world', *_command(mode, role, job_dir)]
        cache_before = _entries(folder)
        with open(log or os.devnull, 'a') as stream:
            launched = time.time_ns()
            process = subprocess.Popen(argv, cwd=tree, env=env, stdout=stream, stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise Refused(f'{role}: did not finish within {timeout} s') from None
            exited = time.time_ns()
        if code != 0:
            raise Refused(f'{role}: exited {code}; no manifest is published')
        if tree_digest(tree) != before:
            raise Refused(f'{role}: its tree changed while it ran')
        _regular(out, f'{role} encoding')
        _regular(report, f'{role} measurement')
        try:
            with open(report, 'rb') as stream:
                reported = json.loads(stream.read().decode(), object_pairs_hook=_unique_keys)
        except (OSError, ValueError, UnicodeDecodeError):
            raise Refused(f'{role}: no measurement (the child must report its runtime and compiles)') from None
        if type(reported) is not dict or set(reported) != {'pid', 'runtime', 'compiles', 'recording'} \
                or type(reported['pid']) is not int or reported['pid'] != process.pid:
            raise Refused(f'{role}: the measurement is not from the process the supervisor launched')
        measured = _from_plain(Runtime, reported['runtime'], f'{role}.runtime')
        compiles = reported['compiles']
        if type(compiles) is not list or not all(type(c) is list for c in compiles):
            raise Refused(f'{role}: malformed compile records')
        if role == 'base':
            if mode == 'replay':
                _regular(recording, 'recording')
            measured_states = _measure_recording(mode, recording, gate_root)
        elif file_digest(recording) != measured_states[0]:
            raise Refused(f'{role}: the recording changed during the job')
        outputs[role] = file_digest(out)
        children.append(child(role=role, pid=process.pid, launched_ns=launched, exited_ns=exited, exit_code=code,
                              tree=before, gate=gate_digest(tree), tag=tag, gpu_uuid=gpu_uuid, visible_devices=visible,
                              runtime=measured, compiles=tuple(tuple(c) for c in compiles),
                              recording=reported['recording'], cache_before=cache_before,
                              cache_after=_entries(folder), encoding=outputs[role]))
    for role in ROLES:                                  # every file again, at publication
        if file_digest(job_dir / f'{role}.npz') != outputs[role]:
            raise Refused(f'{role}: its encoding changed before the manifest was published')
    if file_digest(recording) != measured_states[0]:
        raise Refused('the recording changed before the manifest was published')
    m = manifest(schema=MANIFEST_SCHEMA, nonce=nonce, mode=mode, evidence=f'{"cpu" if device == "cpu" else "gpu"}-{mode}',
                 image=image, base_tree=digests['base'], head_tree=digests['head'], gate=gate,
                 recording_file=measured_states[0], recording_digest=measured_states[1], decisions=measured_states[2],
                 coordinates=measured_states[3], environment=tuple(sorted(common.items())),
                 cache=cache(path=str(folder), empty_at_start=empty, entries_at_end=_entries(folder)),
                 children=tuple(children))
    partial = job_dir / 'manifest.json.partial'
    with open(partial, 'x') as stream:
        stream.write(manifest_json(m) + '\n')
    os.link(partial, job_dir / 'manifest.json')        # never replaces an existing manifest
    os.unlink(partial)
    return m


# ------------------------------------------------------------------------------------------------ the verdict

FILES = ('recording',) + ROLES      # what a verdict reads: the recording (or fixture) and the three encodings


def _files(files, what='files'):
    if type(files) is not dict or set(files) != set(FILES) or not all(type(p) is str and p for p in files.values()):
        raise Refused(f'{what}: exactly {{{", ".join(FILES)}}} mapped to file paths (str)')
    return files


def _tag_of(data):
    import numpy as np
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as stored:
            return stored['tag'].tobytes().decode('ascii') if 'tag' in stored.files else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _differ(a, b):
    return [name for name, x, y in zip(Runtime._fields, tuple.__iter__(a), tuple.__iter__(b)) if x != y]


def verdict(m: Manifest, files: dict, *, examples: int = 5):
    """The only qualifying comparison: (Report, Receipt) of base against head-1, or Refused. In order, it refuses
    unless:

    R0. ``m`` is a checked Manifest and ``files`` maps exactly recording, base, head-1 and head-2 to paths;
    R1. each file's bytes (read once; every later step uses them) hash to the supervisor's digest: the recording to
        the one it measured, each encoding to its role's, carrying its role's per-launch tag;
    R2. base ran on the manifest's base tree, head-1 and head-2 on its head tree, each with the job's gate code;
    R3. the recording's decision count and ordered coordinates, recomputed from its bytes, and its logical digest (the
        one the recording file states; in fixture mode the canonical corpus's pins of this gate implementation, the
        file's sha256 checked against them) are the manifest's; base, head-1 and head-2 each recomputed that same
        logical digest from what they read (a recorded measurement: absent or another value refuses); and every
        encoding is of that recording: its kind, its states_from, its decision count and its ordered coordinates;
    R4. the launches are ordered (base, then head-1, then head-2, none overlapping), and head-1 and head-2 ran on the
        same physical GPU and CUDA_VISIBLE_DEVICES with equal runtimes;
    R5. head-2 ran the compiled programs head-1 ran: the same requested cache keys in order with the same module
        digests ("identical lowered program"; every key a real persistent-cache key and every digest a real module
        sha256, a failed measurement being refused when the manifest is made), every head-1 compile observed in the
        job cache (a hit or a miss) and every head-2 compile a persistent-cache hit ("cache hit"); where the
        persistent cache is not observable at all (no hit and no miss recorded anywhere) this is refused for GPU
        evidence and recorded as not shown, non-qualifying, for CPU evidence;
    R6. head-1 against head-2 is byte-identical over the complete recording (every channel, states and bytes);
    R7. base ran on head-1's GPU and CUDA_VISIBLE_DEVICES with an equal runtime (one device, one runtime).
    Only then is base compared with head-1 (the same decision states and actor parameters, else refused)."""
    from . import table_gate as G
    _checked_manifest(m)                                                                       # R0
    _files(files)
    data = {}
    for role in FILES:
        try:
            with open(files[role], 'rb') as stream:
                data[role] = stream.read()
        except OSError as error:
            raise Refused(f'{role}: unreadable ({type(error).__name__})') from None
    kids = dict(zip(ROLES, m.children))
    if hashlib.sha256(data['recording']).hexdigest() != m.recording_file:                       # R1
        raise Refused('recording: the file is not the recording the supervisor measured')
    for role in ROLES:
        if hashlib.sha256(data[role]).hexdigest() != kids[role].encoding:
            raise Refused(f'{role}: the file is not the encoding the supervisor recorded for this role')
        if _tag_of(data[role]) != kids[role].tag:
            raise Refused(f"{role}: the file does not carry this role's per-launch tag")
    for role in ROLES:                                                                         # R2
        if kids[role].tree != (m.base_tree if role == 'base' else m.head_tree):
            raise Refused(f'{role}: not launched on the tree the manifest names for it')
        if kids[role].gate != m.gate:
            raise Refused(f"{role}: not launched with the job's gate implementation")
    logical, decisions, coordinates = _states_of(m.mode, data['recording'])                    # R3
    if m.mode == 'fixture':      # a stored fixture states no logical digest: the canonical corpus's registered pins
        pins = _pins(Path(__file__).resolve().parents[1])
        logical = pins['snapshot_sha256']
        if _stored_digest(data['recording']) != pins['fixture_sha256']:
            raise Refused('recording: not the canonical corpus this gate implementation pins (fixture mode)')
    if (decisions, coordinates, logical) != (m.decisions, m.coordinates, m.recording_digest):
        raise Refused("recording: its decisions, coordinates or logical digest, recomputed from its bytes, are not the "
                      "manifest's")
    for role in ROLES:
        if kids[role].recording == ABSENT:
            raise Refused(f"{role}: did not recompute the recording's logical digest (a measurement, not an assumption)")
        if kids[role].recording != m.recording_digest:
            raise Refused(f"{role}: recomputed another logical digest than the recording states")
    encodings = {role: G.load_encoded(io.BytesIO(data[role])) for role in ROLES}
    for role, e in encodings.items():
        header = getattr(e, 'header', None) or {}
        n = len(e.game) if getattr(e, 'game', None) is not None else -1
        if header.get('kind') != KINDS[m.mode] or header.get('states_from') != m.recording_digest:
            raise Refused(f'{role}: not an encoding of the recording the supervisor measured (kind or states_from)')
        if n != m.decisions:
            raise Refused(f'{role}: {n} decision states where the recording has {m.decisions}')
        try:
            coordinates = coordinate_digest(e.game, e.step, e.seat)
        except (TypeError, ValueError):
            coordinates = None
        if coordinates != m.coordinates:
            raise Refused(f"{role}: its decision coordinates are not the recording's, in order")
    base, h1, h2 = kids['base'], kids['head-1'], kids['head-2']                                # R4
    if not (base.exited_ns <= h1.launched_ns and h1.exited_ns <= h2.launched_ns):
        raise Refused('the launches are not one after another (base, then head-1, then head-2, none overlapping)')
    if (h1.gpu_uuid, h1.visible_devices) != (h2.gpu_uuid, h2.visible_devices):
        raise Refused("the head's two runs are not on one device: different GPUs")
    if h1.runtime != h2.runtime:
        raise Refused(f"the head's two runs are not on one runtime: they differ in {', '.join(_differ(h1.runtime, h2.runtime))}")
    observed = any(c[2] == 'hit' or c[2] == 'miss' for kid in m.children for c in kid.compiles)   # R5
    if not h2.compiles:
        raise Refused('head-2 requested no compile: the same-compiled-program qualification has nothing to show')
    if [c[0] for c in h2.compiles] != [c[0] for c in h1.compiles]:
        raise Refused("head-2 did not request head-1's compile keys, in order: not the same compiled programs")
    if [c[1] for c in h2.compiles] != [c[1] for c in h1.compiles]:
        raise Refused("head-2's lowered programs are not head-1's (module digests differ under the same keys)")
    hits = sum(c[2] == 'hit' for c in h2.compiles)
    if observed or m.evidence[:3] == 'gpu':
        unobserved = sum(c[2] not in ('hit', 'miss') for c in h1.compiles)
        if unobserved:
            raise Refused(f"head-1's compiles were not observed in the job cache ({unobserved} of {len(h1.compiles)} "
                          'neither hit nor miss): the same-compiled-program qualification fails')
        if hits != len(h2.compiles):
            raise Refused(f'head-2 missed the job cache ({len(h2.compiles) - hits} of {len(h2.compiles)} compiles not '
                          'hits): the same-compiled-program qualification fails')
        reuse = 'shown'
    else:
        reuse = 'not observable on cpu'
    control = G._byte_diff(encodings['head-1'], encodings['head-2'], profile='complete', examples=examples)   # R6
    if not control.identical:
        raise Refused(f"the head's self-comparison is not bit-identical ({control.differing_bytes} of "
                      f'{control.bytes_compared} bytes differ): the job cannot tell a change from its own noise')
    if (base.gpu_uuid, base.visible_devices) != (h1.gpu_uuid, h1.visible_devices) or base.runtime != h1.runtime:   # R7
        differ = ['gpu'] if (base.gpu_uuid, base.visible_devices) != (h1.gpu_uuid, h1.visible_devices) else []
        raise Refused("base: not run on the head's device and runtime: " + ', '.join(differ + _differ(base.runtime, h1.runtime)))
    report = G._byte_diff(encodings['base'], encodings['head-1'], profile='complete', examples=examples)
    r = receipt(schema=RECEIPT_SCHEMA, manifest=digest(m), evidence=m.evidence, qualifying=m.evidence == QUALIFYING,
                cache_reuse=reuse, base=base.encoding, head_1=h1.encoding, head_2=h2.encoding,
                verdict='identical' if report.identical else 'different', states=int(report.states),
                bytes_compared=int(report.bytes_compared), differing_bytes=int(report.differing_bytes),
                self_bytes_compared=int(control.bytes_compared), head_2_cache_hits=hits,
                channels=tuple((name, int(c['bytes']), int(c['differing_bytes'])) for name, c in sorted(report.channels.items())))
    return report, r


def check_receipt(r: Receipt, m: Manifest, files: dict) -> Receipt:
    """Recheck a receipt against its manifest and files: both are checked records, the receipt names this manifest's
    digest, and ``verdict(m, files)``, recomputed from the files (every file digest re-hashed, both comparisons re-run),
    gives exactly this receipt. Returns it; refuses otherwise. It cannot establish freshness (see the module)."""
    _checked_receipt(r)
    _checked_manifest(m)
    if digest(m) != r.manifest:
        raise Refused('the receipt is not of this manifest (manifest digest differs)')
    _, again = verdict(m, files)
    if again != r:
        raise Refused('the receipt does not match what its manifest and files give: '
                      + ', '.join(n for n, x, y in zip(Receipt._fields, tuple.__iter__(again), tuple.__iter__(r)) if x != y))
    return r
