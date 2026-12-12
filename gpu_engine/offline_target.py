"""Compile single-device GPU executables on a CPU-only host.

Targets and executable artifacts are private, trusted deployment inputs, not
repository assets. Completion is not numerical qualification or serving
coverage. Checksums detect damage and substitution, not malicious writers.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

import jax
import jaxlib
import numpy as np

from gpu_engine import depthn_aot


SUPPORTED_JAX = ('0.12.0',)
SCHEMA = 3
COMPLETE_STATES = ('compiled_unqualified', 'qualified')
IDENTITY_FIELDS = frozenset({'schema', 'source', 'program', 'target_sha256', 'runtime', 'signature', 'config'})
MANIFEST_REQUIRED = frozenset({'identity', 'key', 'state', 'executable_sha256'})
MANIFEST_OPTIONAL = frozenset({'lower_seconds', 'compile_seconds'})
TARGET_FIELDS = frozenset({'schema', 'runtime', 'topology_sha256', 'target_identity_sha256'})
_HEX = frozenset('0123456789abcdef')


ERROR_CODES = frozenset({'runtime', 'policy', 'identity', 'malformed', 'unavailable', 'target', 'manifest',
                         'unqualified', 'envelope', 'load'})
# Raised by parsing or validating untrusted data; translated only inside a validation phase.
_VALIDATION_ERRORS = (ValueError, TypeError, OverflowError, KeyError, IndexError, AttributeError, RecursionError)


class OfflineTargetError(ValueError):
    """Refusal: unsupported runtime, unsafe device policy, or a malformed artifact.

    Every refusal is raised as this type with a stable ``code`` from
    ``ERROR_CODES``. Nothing in this module falls back to compilation after a
    refusal.
    """

    def __init__(self, message, *, code):
        if code not in ERROR_CODES:
            raise ValueError(f'unknown refusal code {code!r}')
        super().__init__(f'{code}: {message}')
        self.code = code


@contextmanager
def _validation_phase(code, message):
    """Translate parse/validation failures of untrusted data into one refusal.

    Use only around parsing and validating identities, manifests and envelopes:
    never around lowering, backend compilation, loading or execution. An
    existing OfflineTargetError, including a policy refusal, passes unchanged.
    """
    try:
        yield
    except OfflineTargetError:
        raise
    except _VALIDATION_ERRORS as error:
        raise OfflineTargetError(message, code=code) from error


def _runtime():
    return dict(python=sys.implementation.cache_tag, jax=jax.__version__, jaxlib=jaxlib.__version__,
                plugins=[depthn_aot._version(f'jax-cuda{v}-{part}')
                         for v in (12, 13) for part in ('plugin', 'pjrt')])


def _validate_runtime():
    if jax.__version__ not in SUPPORTED_JAX or jaxlib.__version__ != jax.__version__:
        raise OfflineTargetError('offline compilation requires a validated JAX runtime', code='runtime')


def _gpu_device_nodes():
    """List GPU device nodes; any enumeration failure is a refusal, never absence."""
    try:
        names = os.listdir('/dev')
    except OSError as error:
        raise OfflineTargetError('device enumeration failed, so GPU invisibility cannot be established', code='policy') from error
    return [name for name in names if name.startswith('nvidia')]


def _require_cpu_only():
    """Check policy before any device initialization; never hide an existing GPU."""
    if (os.environ.get('JAX_PLATFORMS') != 'cpu' or jax.config.jax_platforms != 'cpu'
            or os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1')
            or os.environ.get('NVIDIA_VISIBLE_DEVICES') not in ('void', 'none')
            or _gpu_device_nodes()):
        raise OfflineTargetError('CPU-only initialization and GPU invisibility are required', code='policy')
    try:
        from jax._src import xla_bridge
        initialized = [backend.platform for backend in xla_bridge._backends.values()]
    except Exception as error:
        raise OfflineTargetError('the backend registry could not be inspected', code='policy') from error
    if any(platform != 'cpu' for platform in initialized):
        raise OfflineTargetError('a non-CPU backend is already initialized', code='policy')
    try:
        platforms = [device.platform for device in jax.devices()]
    except Exception as error:
        raise OfflineTargetError('CPU devices could not be enumerated', code='policy') from error
    if not platforms or any(platform != 'cpu' for platform in platforms):
        raise OfflineTargetError('offline compilation requires a CPU-only JAX backend', code='policy')


def _digest(data):
    return hashlib.sha256(data).hexdigest()


# Target identity.
#
# The pinned runtime serializes the attached GPU topology with the entries of two
# protocol-buffer maps in varying order (observed between two calls in one process). Upstream
# definition (xla/stream_executor/device_description.proto): GpuDeviceInfoProto fields 20 and
# 21 are ExecutionUnitDescriptionProto { map<int32, RateInfoProto> rate_infos = 1; } with
# RateInfoProto { float clock_rate_ghz = 1; int32 units_per_core = 2; int32 ops_per_clock = 3; }.
#
# Two rules make the identity sound:
#   (A) Validate strictly. Only the exact shape the pinned runtime emits is accepted: minimal,
#       64-bit-bounded varints; legal tags; strictly increasing field numbers in every message on
#       the path to the maps (no repeats, no reordering); exactly one type URL and one non-empty
#       value; each map wrapper holding only its entries as one contiguous run; each entry exactly
#       one minimal non-negative int32 key and one well-framed RateInfoProto value; no duplicate
#       keys; bounded size, field count and entry count. Anything else is refused.
#   (B) Permute, never re-encode. The identity hashes the ORIGINAL bytes with only each map's
#       contiguous run of raw entries rearranged into key order. No header, length or scalar is
#       re-serialized; enclosing lengths are unchanged.
TOPOLOGY_TYPE = b'type.googleapis.com/xla.GpuTopologyProto'
MAX_TOPOLOGY_BYTES = 1 << 16
MAX_MESSAGE_FIELDS = 1024
MAX_MAP_ENTRIES = 256
_MAX_FIELD_NUMBER = (1 << 29) - 1
_INT32_MAX = (1 << 31) - 1
_RATE_INFO_FIELDS = ((1, 5), (2, 0), (3, 0))
_TARGET_DOMAIN = b'offline-target-identity-v1\0'


def _strict_varint(data, index, end):
    value = 0
    for count in range(10):
        if index >= end:
            raise ValueError('truncated varint')
        byte = data[index]
        index += 1
        if count == 9 and byte > 1:
            raise ValueError('varint exceeds 64 bits')
        value |= (byte & 0x7f) << (7 * count)
        if byte < 0x80:
            if count and byte == 0:
                raise ValueError('non-minimal varint')
            return value, index
    raise ValueError('varint exceeds ten bytes')


def _framed_fields(data, start, end):
    """Strictly framed fields of data[start:end] as (number, wire, field start, value start, value end, scalar)."""
    fields, index = [], start
    while index < end:
        if len(fields) >= MAX_MESSAGE_FIELDS:
            raise ValueError('too many fields')
        field_start = index
        key, index = _strict_varint(data, index, end)
        number, wire = key >> 3, key & 7
        if not 1 <= number <= _MAX_FIELD_NUMBER or wire not in (0, 1, 2, 5):
            raise ValueError('illegal tag')
        scalar = None
        if wire == 0:
            value_start = index
            scalar, index = _strict_varint(data, index, end)
        elif wire == 2:
            size, value_start = _strict_varint(data, index, end)
            index = value_start + size
        else:
            value_start = index
            index += 8 if wire == 1 else 4
        if index > end:
            raise ValueError('truncated field')
        fields.append((number, wire, field_start, value_start, index, scalar))
    return fields


def _increasing(fields):
    numbers = [field[0] for field in fields]
    if any(a >= b for a, b in zip(numbers, numbers[1:])):
        raise ValueError('fields are repeated or out of order')
    return fields


def _only(fields, number, wire=2):
    found = [field for field in fields if field[0] == number]
    if len(found) != 1 or found[0][1] != wire:
        raise ValueError(f'field {number} must occur exactly once with wire type {wire}')
    return found[0]


def _sorted_map_run(data, start, end):
    """The wrapper's entries (its only content) as raw bytes in key order; validates every entry."""
    entries = _framed_fields(data, start, end)
    if not 1 <= len(entries) <= MAX_MAP_ENTRIES or any(entry[:2] != (1, 2) for entry in entries):
        raise ValueError('map wrapper must hold only its entries')
    keyed = []
    for _, _, entry_start, value_start, value_end, _ in entries:
        parts = _framed_fields(data, value_start, value_end)
        if [part[:2] for part in parts] != [(1, 0), (2, 2)]:
            raise ValueError('map entry must be exactly one key and one value')
        key = parts[0][5]
        if key > _INT32_MAX:
            raise ValueError('map key outside the supported int32 range')
        rate = _increasing(_framed_fields(data, parts[1][3], parts[1][4]))
        if any(field[:2] not in _RATE_INFO_FIELDS or field[1] == 0 and field[5] > _INT32_MAX for field in rate):
            raise ValueError('malformed map value')
        keyed.append((key, bytes(data[entry_start:value_end])))
    keys = [key for key, _ in keyed]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate map key')
    return b''.join(raw for _, raw in sorted(keyed))


def target_identity(binary):
    """Allocation-independent identity of a serialized GPU topology (sha256 hex).

    Accepts only the pinned runtime's exact topology shape; anything else raises
    OfflineTargetError with code ``target``.
    """
    with _validation_phase('target', 'target topology is malformed'):
        if type(binary) is not bytes or not 0 < len(binary) <= MAX_TOPOLOGY_BYTES:
            raise OfflineTargetError('target topology is missing, not bytes or too large', code='target')
        data = binary
        top = _increasing(_framed_fields(data, 0, len(data)))
        envelope = _only(top, 9)
        any_fields = _framed_fields(data, envelope[3], envelope[4])
        if [field[:2] for field in any_fields] != [(1, 2), (2, 2)]:
            raise ValueError('topology envelope must be exactly one type URL and one value')
        if data[any_fields[0][3]:any_fields[0][4]] != TOPOLOGY_TYPE:
            raise OfflineTargetError('target is not a GPU topology', code='target')
        if any_fields[1][3] == any_fields[1][4]:
            raise ValueError('empty topology value')
        topology_fields = _increasing(_framed_fields(data, any_fields[1][3], any_fields[1][4]))
        config = _only(topology_fields, 8)
        config_fields = _increasing(_framed_fields(data, config[3], config[4]))
        device = _only(config_fields, 1)
        device_fields = _increasing(_framed_fields(data, device[3], device[4]))
        permuted = bytearray(data)
        for number in (20, 21):
            wrapper = _only(device_fields, number)
            permuted[wrapper[3]:wrapper[4]] = _sorted_map_run(data, wrapper[3], wrapper[4])
        return hashlib.sha256(_TARGET_DOMAIN + bytes(permuted)).hexdigest()


def _bounded_read(path, limit):
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise OfflineTargetError(f'{path.name} exceeds the supported size', code='target')
    return data


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate field')
        result[key] = value
    return result


def _reject_constant(name):
    raise ValueError(f'non-finite number {name}')


def _loads(data, what):
    """Parse strict JSON: no duplicate fields and no non-finite numbers."""
    try:
        return json.loads(data, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        raise OfflineTargetError(f'{what} is not strict JSON', code='malformed') from error


def _plain(value, depth=0):
    """True for JSON-representable values of exact types (no bool/int conflation)."""
    kind = type(value)
    if value is None or kind in (str, bool, int):
        return True
    if kind is float:
        return math.isfinite(value)
    if depth > 64:
        return False
    if kind in (list, tuple):
        return all(_plain(item, depth + 1) for item in value)
    if kind is dict:
        return all(type(key) is str and _plain(item, depth + 1) for key, item in value.items())
    return False


def _is_sha(value):
    return type(value) is str and len(value) == 64 and set(value) <= _HEX


def _is_text(value, empty=False):
    return type(value) is str and (empty or bool(value))


def _is_optional_text(value):
    return value is None or type(value) is str


def _is_runtime(value):
    return (type(value) is dict and set(value) == {'python', 'jax', 'jaxlib', 'plugins'}
            and all(_is_text(value[name]) for name in ('python', 'jax', 'jaxlib'))
            and type(value['plugins']) is list and len(value['plugins']) == 4
            and all(_is_optional_text(item) for item in value['plugins']))


def _is_tree(value, depth=0):
    if value is None:
        return True
    return (depth <= 64 and type(value) is list and len(value) == 4 and _is_text(value[0]) and _is_text(value[1])
            and _plain(value[2]) and type(value[3]) is list
            and all(_is_tree(child, depth + 1) for child in value[3]))


def _is_aval(value):
    return (type(value) is list and len(value) == 4 and type(value[0]) is list
            and all(type(size) is int and size >= 0 for size in value[0])
            and _is_text(value[1]) and type(value[2]) is bool and _is_optional_text(value[3]))


def _is_signature(value):
    return (type(value) is list and len(value) == 2 and _is_tree(value[0])
            and type(value[1]) is list and all(_is_aval(item) for item in value[1]))


def _is_config(value):
    return (type(value) is list and len(value) == 10
            and all(_is_text(value[index]) for index in (0, 1, 2, 4, 5)) and _is_text(value[6], empty=True)
            and type(value[3]) is list and len(value[3]) == 4 and all(_is_optional_text(item) for item in value[3])
            and type(value[7]) is int and value[7] >= 0
            and type(value[8]) is list and all(type(pair) is list and len(pair) == 2 and _is_text(pair[0])
                                               and _is_text(pair[1], empty=True) for pair in value[8])
            and type(value[9]) is list and len(value[9]) == 3 and all(_is_optional_text(item) for item in value[9]))


def _canonical_identity(value, what='expected identity'):
    """Validate every identity field's structure and type.

    Returns ``(identity, canonical_bytes)``. Serialisation, strict re-parsing,
    validation and canonical re-serialisation all happen under one handler,
    so no value (oversized integer, deep nesting, wrong type) can escape as a
    native exception.
    """
    with _validation_phase('identity', f'invalid {what}'):
        if not _plain(value):
            raise OfflineTargetError(f'invalid {what}', code='identity')
        identity = json.loads(_json(value), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        program = identity.get('program') if type(identity) is dict else None
        if (type(identity) is not dict or set(identity) != IDENTITY_FIELDS
                or type(identity['schema']) is not int or identity['schema'] != SCHEMA
                or not _is_text(identity['source']) or not _is_sha(identity['target_sha256'])
                or program is None or program in ('', [], {})
                or not _is_runtime(identity['runtime']) or not _is_signature(identity['signature'])
                or not _is_config(identity['config'])):
            raise OfflineTargetError(f'invalid {what}', code='identity')
        return identity, _json(identity)


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.tmp-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _producer(artifact):
    """Refuse a competitor; never unlink a lock inode another process may hold."""
    artifact.mkdir(parents=True, exist_ok=True)
    with (artifact / '.producer.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('an artifact producer is already active') from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _attached_target_digest(device):
    try:
        devices = jax.devices('cuda')
        selected = len(devices) == 1 and devices[0] == device and device.platform == 'gpu'
    except Exception as error:
        raise OfflineTargetError('the execution GPU could not be enumerated', code='policy') from error
    if not selected:
        raise OfflineTargetError('exactly one selected GPU is required', code='policy')
    try:
        from jax.experimental import topologies
        binary = topologies.get_attached_topology('cuda').serialize()
    except Exception as error:
        raise OfflineTargetError('the execution target could not be described', code='policy') from error
    return target_identity(binary)


def capture(directory):
    """Capture the attached target without compiling; keep its directory private."""
    _validate_runtime()
    try:
        devices = jax.devices('cuda')
        single = len(devices) == 1 and devices[0].platform == 'gpu'
    except Exception as error:
        raise OfflineTargetError('the capture GPU could not be enumerated', code='policy') from error
    if not single:
        raise OfflineTargetError('capture requires exactly one visible GPU', code='policy')
    try:
        from jax.experimental import topologies
        binary = topologies.get_attached_topology('cuda').serialize()
    except Exception as error:
        raise OfflineTargetError('the attached target could not be serialized', code='policy') from error
    identity = target_identity(binary)  # validates before anything else touches the bytes
    directory = Path(directory)
    manifest = dict(schema=SCHEMA, runtime=_runtime(), topology_sha256=_digest(binary),
                    target_identity_sha256=identity)
    _atomic(directory / 'topology.bin', binary)
    _atomic(directory / 'target.json', _json(manifest))
    return manifest


@dataclass(frozen=True)
class Target:
    topology: object
    sharding: object
    digest: str


def load(directory):
    """Read a captured target without initializing a GPU backend."""
    _validate_runtime()
    _require_cpu_only()
    directory = Path(directory)
    try:
        manifest_bytes = _bounded_read(directory / 'target.json', MAX_TOPOLOGY_BYTES)
        binary = _bounded_read(directory / 'topology.bin', MAX_TOPOLOGY_BYTES)
    except OSError as error:
        raise OfflineTargetError('target files are unavailable', code='unavailable') from error
    with _validation_phase('target', 'target manifest is malformed'):
        manifest = _loads(manifest_bytes, 'target manifest')
        if (type(manifest) is not dict or set(manifest) != TARGET_FIELDS
                or type(manifest['schema']) is not int or manifest['schema'] != SCHEMA or not binary):
            raise OfflineTargetError('target manifest is malformed', code='target')
        if not _is_runtime(manifest['runtime']) or _json(manifest['runtime']) != _json(_runtime()):
            raise OfflineTargetError('target runtime differs', code='runtime')
        if manifest['topology_sha256'] != _digest(binary):
            raise OfflineTargetError('target checksum differs', code='target')
        identity = target_identity(binary)
        if manifest['target_identity_sha256'] != identity:
            raise OfflineTargetError('target identity differs', code='target')
    try:
        from jax._src import xla_bridge
        from jax.experimental import topologies
        xla_bridge._discover_and_register_pjrt_plugins()
        topology = topologies.TopologyDescription.deserialize(binary)
        devices = list(topology.devices)
        platforms = [device.platform for device in devices]
    except Exception as error:
        raise OfflineTargetError('target topology is malformed', code='target') from error
    if len(devices) != 1 or platforms[0] not in ('gpu', 'cuda'):
        raise OfflineTargetError('target must describe one GPU', code='target')
    try:
        mesh = jax.sharding.Mesh(np.asarray(devices), ('target',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    except Exception as error:
        raise OfflineTargetError('target topology is malformed', code='target') from error
    return Target(topology, sharding, identity)


def _identity(target, args, source, program):
    if not source or not program:
        raise OfflineTargetError('exact source and program identity are required', code='identity')
    with _validation_phase('identity', 'invalid producer identity'):
        tree, avals = depthn_aot.input_signature(args)
        raw = dict(schema=SCHEMA, source=source, program=program, target_sha256=target.digest, runtime=_runtime(),
                   signature=[depthn_aot._tree_key(tree), avals], config=depthn_aot._stack(jax.devices()[0]))
    return _canonical_identity(raw, 'producer identity')


MAX_SECONDS = 10 ** 9


def _is_seconds(value):
    """A recorded duration: exact int or finite float in [0, MAX_SECONDS]; never converts ints to float."""
    if type(value) is int:
        return 0 <= value <= MAX_SECONDS
    return type(value) is float and math.isfinite(value) and 0.0 <= value <= MAX_SECONDS


def _is_manifest(manifest, key):
    if type(manifest) is not dict or not MANIFEST_REQUIRED <= set(manifest) <= MANIFEST_REQUIRED | MANIFEST_OPTIONAL:
        return False
    timings = [manifest[name] for name in MANIFEST_OPTIONAL & set(manifest)]
    return (type(manifest['key']) is str and manifest['key'] == key
            and type(manifest['state']) is str and manifest['state'] in COMPLETE_STATES
            and _is_sha(manifest['executable_sha256'])
            and all(_is_seconds(value) for value in timings))


def _checked(directory, expected_identity):
    """Read and validate exact bytes; callers must not reopen them after checking."""
    _, canonical = _canonical_identity(expected_identity)
    key = _digest(canonical)
    artifact = Path(directory) / key
    try:
        manifest_bytes = (artifact / 'manifest.json').read_bytes()
    except OSError as error:
        raise OfflineTargetError('executable manifest is unavailable', code='unavailable') from error
    with _validation_phase('manifest', 'incomplete or mismatched executable manifest'):
        manifest = _loads(manifest_bytes, 'executable manifest')
        if not _is_manifest(manifest, key):
            raise OfflineTargetError('incomplete or mismatched executable manifest', code='manifest')
        try:
            recorded, recorded_bytes = _canonical_identity(manifest['identity'], 'recorded identity')
        except OfflineTargetError:
            raise OfflineTargetError('incomplete or mismatched executable manifest', code='manifest') from None
        if recorded_bytes != canonical:
            raise OfflineTargetError('incomplete or mismatched executable manifest', code='manifest')
    try:
        data = (artifact / 'executable.jax').read_bytes()
    except OSError as error:
        raise OfflineTargetError('executable is unavailable', code='unavailable') from error
    if manifest['executable_sha256'] != _digest(data):
        raise OfflineTargetError('executable differs from its manifest', code='manifest')
    return dict(manifest, identity=recorded), data


def read_executable(directory, *, expected_identity, device, qualification_only=False):
    """Check identity, target, runtime, state and bytes before any unpickling.

    Expected identity must come from the caller's trusted deployment contract,
    not blindly from the artifact being checked. Producer output is rejected by
    default. ``qualification_only=True`` explicitly permits an unqualified
    artifact for testing; it does not qualify or mutate it. Only a separate,
    trusted qualification publisher may promote state to ``qualified``.
    """
    _validate_runtime()
    # One validation phase: identity, manifest, bytes, target match, state and envelope.
    # The target check is a policy step that raises its own codes; they pass unchanged.
    with _validation_phase('envelope', 'executable artifact is malformed'):
        trees, payload = _validated_executable(directory, expected_identity, device, qualification_only)
    from jax.experimental import serialize_executable
    try:
        return serialize_executable.deserialize_and_load(payload, *trees,
                                                          backend=device.client, execution_devices=[device])
    except Exception as error:
        # No compilation fallback: a native rejection is reported, never retried.
        raise OfflineTargetError('executable could not be loaded', code='load') from error


def _validated_executable(directory, expected_identity, device, qualification_only):
    manifest, data = _checked(directory, expected_identity)
    identity = manifest['identity']
    if _json(identity['runtime']) != _json(_runtime()):
        raise OfflineTargetError('executable runtime differs', code='runtime')
    if identity['target_sha256'] != _attached_target_digest(device):
        raise OfflineTargetError('execution target differs', code='target')
    if manifest['state'] != 'qualified' and qualification_only is not True:
        raise OfflineTargetError('executable has not been qualified for serving', code='unqualified')
    # Parse the bytes already checked against the manifest, never a second read.
    if len(data) < 41 or _digest(data[32:]) != data[:32].hex():
        raise OfflineTargetError('executable internal checksum differs', code='envelope')
    body = memoryview(data)[32:]
    size = int.from_bytes(body[:8], 'big')
    end = 8 + size
    if size == 0 or end >= len(body):
        raise OfflineTargetError('invalid executable envelope: empty tree or empty executable payload', code='envelope')
    try:
        trees = pickle.loads(body[8:end])
    except Exception as error:
        raise OfflineTargetError('executable tree metadata is malformed', code='envelope') from error
    if (type(trees) is not tuple or len(trees) != 2
            or not all(isinstance(tree, jax.tree_util.PyTreeDef) for tree in trees)):
        raise OfflineTargetError('executable tree metadata is malformed', code='envelope')
    return trees, body[end:]


def compile(target, function, args, directory, *, source, program):
    """Compile a plain callable with all static choices already closed over.

    Source must identify the exact revision. Program must include all static
    choices and constant/model identities. The caller owns that contract. This
    does not populate the ordinary cache or discover a server's programs.
    Producers for the same key are excluded; reuse is rechecked under the lock.
    """
    _validate_runtime()
    _require_cpu_only()
    identity, canonical = _identity(target, args, source, program)
    key = _digest(canonical)
    artifact = Path(directory) / key
    with _producer(artifact):
        try:
            previous, _ = _checked(directory, identity)
            return previous
        except OfflineTargetError:
            pass
        manifest_path = artifact / 'manifest.json'
        executable_path = artifact / 'executable.jax'
        manifest = dict(identity=identity, key=key, state='lowering')
        _atomic(manifest_path, _json(manifest))
        abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(
            x.shape, x.dtype, weak_type=bool(getattr(x, 'weak_type', False)), sharding=target.sharding), args)
        started = time.perf_counter()
        lowered = jax.jit(function, in_shardings=target.sharding,
                          out_shardings=target.sharding).lower(*abstract)
        manifest.update(lower_seconds=time.perf_counter()-started, state='compiling')
        _atomic(manifest_path, _json(manifest))
        _require_cpu_only()
        started = time.perf_counter()
        compiled = lowered.compile()
        manifest.update(compile_seconds=time.perf_counter()-started, state='writing')
        _atomic(manifest_path, _json(manifest))
        depthn_aot._write(executable_path, compiled)
        manifest.update(state='compiled_unqualified', executable_sha256=_digest(executable_path.read_bytes()))
        _atomic(manifest_path, _json(manifest))
        return manifest
