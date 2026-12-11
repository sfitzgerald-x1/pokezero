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
SCHEMA = 2
COMPLETE_STATES = ('compiled_unqualified', 'qualified')


def _runtime():
    return dict(python=sys.implementation.cache_tag, jax=jax.__version__, jaxlib=jaxlib.__version__,
                plugins=[depthn_aot._version(f'jax-cuda{v}-{part}')
                         for v in (12, 13) for part in ('plugin', 'pjrt')])


def _validate_runtime():
    if jax.__version__ not in SUPPORTED_JAX or jaxlib.__version__ != jax.__version__:
        raise RuntimeError('offline compilation requires a validated JAX runtime')


def _require_cpu_only():
    """Check policy before any device initialization; never hide an existing GPU."""
    from jax._src import xla_bridge
    if (os.environ.get('JAX_PLATFORMS') != 'cpu' or jax.config.jax_platforms != 'cpu'
            or os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1')
            or os.environ.get('NVIDIA_VISIBLE_DEVICES') not in ('void', 'none')
            or list(Path('/dev').glob('nvidia*'))):
        raise ValueError('CPU-only initialization and GPU invisibility are required')
    if any(backend.platform != 'cpu' for backend in xla_bridge._backends.values()):
        raise ValueError('a non-CPU backend is already initialized')
    if any(device.platform != 'cpu' for device in jax.devices()):
        raise ValueError('offline compilation requires a CPU-only JAX backend')


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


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
    devices = jax.devices('cuda')
    if len(devices) != 1 or devices[0] != device or device.platform != 'gpu':
        raise ValueError('exactly one selected GPU is required')
    from jax.experimental import topologies
    return _digest(topologies.get_attached_topology('cuda').serialize())


def capture(directory):
    """Capture the attached target without compiling; keep its directory private."""
    _validate_runtime()
    devices = jax.devices('cuda')
    if len(devices) != 1 or devices[0].platform != 'gpu':
        raise ValueError('capture requires exactly one visible GPU')
    from jax.experimental import topologies
    binary = topologies.get_attached_topology('cuda').serialize()
    directory = Path(directory)
    manifest = dict(schema=SCHEMA, runtime=_runtime(), topology_sha256=_digest(binary))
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
    manifest = json.loads((directory / 'target.json').read_text())
    binary = (directory / 'topology.bin').read_bytes()
    if not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA or manifest.get('runtime') != _runtime():
        raise ValueError('target runtime differs')
    if manifest.get('topology_sha256') != _digest(binary):
        raise ValueError('target checksum differs')
    from jax._src import xla_bridge
    from jax.experimental import topologies
    xla_bridge._discover_and_register_pjrt_plugins()
    topology = topologies.TopologyDescription.deserialize(binary)
    if len(topology.devices) != 1 or topology.devices[0].platform not in ('gpu', 'cuda'):
        raise ValueError('target must describe one GPU')
    mesh = jax.sharding.Mesh(np.asarray(topology.devices), ('target',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    return Target(topology, sharding, _digest(binary))


def _identity(target, args, source, program):
    if not source or not program:
        raise ValueError('exact source and program identity are required')
    tree, avals = depthn_aot.input_signature(args)
    return dict(schema=SCHEMA, source=source, program=program,
                target_sha256=target.digest, runtime=_runtime(),
                signature=[depthn_aot._tree_key(tree), avals],
                config=depthn_aot._stack(jax.devices()[0]))


def _checked(directory, expected_identity):
    """Read and validate exact bytes; callers must not reopen them after checking."""
    identity = json.loads(_json(expected_identity))
    fields = {'schema', 'source', 'program', 'target_sha256', 'runtime', 'signature', 'config'}
    if (not isinstance(identity, dict) or set(identity) != fields or identity.get('schema') != SCHEMA
            or not identity.get('source') or not identity.get('program')):
        raise ValueError('invalid expected identity')
    key = _digest(_json(identity))
    artifact = Path(directory) / key
    manifest = json.loads((artifact / 'manifest.json').read_text())
    if (not isinstance(manifest, dict) or manifest.get('identity') != identity
            or manifest.get('key') != key or manifest.get('state') not in COMPLETE_STATES):
        raise ValueError('incomplete or mismatched executable manifest')
    data = (artifact / 'executable.jax').read_bytes()
    if manifest.get('executable_sha256') != _digest(data):
        raise ValueError('executable differs from its manifest')
    return manifest, data


def read_executable(directory, *, expected_identity, device, qualification_only=False):
    """Check identity, target, runtime, state and bytes before any unpickling.

    Expected identity must come from the caller's trusted deployment contract,
    not blindly from the artifact being checked. Producer output is rejected by
    default. ``qualification_only=True`` explicitly permits an unqualified
    artifact for testing; it does not qualify or mutate it. Only a separate,
    trusted qualification publisher may promote state to ``qualified``.
    """
    _validate_runtime()
    manifest, data = _checked(directory, expected_identity)
    identity = manifest['identity']
    if identity.get('runtime') != _runtime():
        raise ValueError('executable runtime differs')
    if identity.get('target_sha256') != _attached_target_digest(device):
        raise ValueError('execution target differs')
    if manifest['state'] != 'qualified' and qualification_only is not True:
        raise ValueError('executable has not been qualified for serving')
    # Parse the bytes already checked against the manifest, never a second read.
    if len(data) < 40 or _digest(data[32:]) != data[:32].hex():
        raise ValueError('executable internal checksum differs')
    body = memoryview(data)[32:]
    end = 8 + int.from_bytes(body[:8], 'big')
    if end > len(body) or end == 8:
        raise ValueError('invalid executable tree envelope')
    in_tree, out_tree = pickle.loads(body[8:end])
    from jax.experimental import serialize_executable
    return serialize_executable.deserialize_and_load(body[end:], in_tree, out_tree,
                                                      backend=device.client, execution_devices=[device])


def compile(target, function, args, directory, *, source, program):
    """Compile a plain callable with all static choices already closed over.

    Source must identify the exact revision. Program must include all static
    choices and constant/model identities. The caller owns that contract. This
    does not populate the ordinary cache or discover a server's programs.
    Producers for the same key are excluded; reuse is rechecked under the lock.
    """
    _validate_runtime()
    _require_cpu_only()
    identity = _identity(target, args, source, program)
    key = _digest(_json(identity))
    artifact = Path(directory) / key
    with _producer(artifact):
        try:
            previous, _ = _checked(directory, identity)
            return previous
        except (OSError, ValueError, TypeError):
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
