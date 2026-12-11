"""Compile single-device GPU executables on a CPU-only host.

Target descriptions and executable artifacts are private, trusted deployment
inputs, not repository assets. A completed artifact is *not* proof of numerical
parity or complete serving coverage. Qualify it on the target before admission.
The small adapter below is deliberately pinned to the validated JAX runtime.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import jax
import jaxlib
import numpy as np

from gpu_engine import depthn_aot


SUPPORTED_JAX = ('0.12.0',)
SCHEMA = 1


def _runtime():
    return dict(python=sys.implementation.cache_tag, jax=jax.__version__, jaxlib=jaxlib.__version__)


def _validate_runtime():
    if jax.__version__ not in SUPPORTED_JAX or jaxlib.__version__ != jax.__version__:
        raise RuntimeError('offline compilation requires a validated JAX runtime')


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


def capture(directory):
    """Capture an attached single-device target, then release the allocation.

    No program is compiled here. Keep the returned directory private; the
    serialized description contains hardware information.
    """
    _validate_runtime()
    devices = jax.devices()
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
    if any(device.platform != 'cpu' for device in jax.devices()):
        raise ValueError('offline compilation requires a CPU-only JAX backend')
    directory = Path(directory)
    manifest = json.loads((directory / 'target.json').read_text())
    binary = (directory / 'topology.bin').read_bytes()
    if manifest.get('schema') != SCHEMA or manifest.get('runtime') != _runtime():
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


def compile(target, function, args, directory, *, source, program):
    """Compile a plain callable with all static choices already closed over.

    ``source`` must identify the exact source revision; ``program`` must include
    all closed-over choices and constant/model identities. Positional arguments
    are array pytrees. The caller owns that identity contract. Existing valid
    artifacts are reused; interrupted attempts can be rerun. This does not
    populate JAX's ordinary persistent cache or discover a server's programs.
    """
    _validate_runtime()
    if any(device.platform != 'cpu' for device in jax.devices()):
        raise ValueError('offline compilation requires a CPU-only JAX backend')
    if not source or not program:
        raise ValueError('exact source and program identity are required')
    directory = Path(directory)
    tree, avals = depthn_aot.input_signature(args)
    identity = dict(schema=SCHEMA, source=source, program=program,
                    target_sha256=target.digest, runtime=_runtime(),
                    signature=[depthn_aot._tree_key(tree), avals],
                    config=depthn_aot._stack(jax.devices()[0]))
    key = _digest(_json(identity))
    artifact = directory / key
    manifest_path = artifact / 'manifest.json'
    executable_path = artifact / 'executable.jax'
    try:
        previous = json.loads(manifest_path.read_text())
        if (previous.get('identity') == json.loads(_json(identity))
                and previous.get('state') == 'compiled_unqualified'
                and previous.get('executable_sha256') == _digest(executable_path.read_bytes())):
            return previous
    except (OSError, ValueError, TypeError):
        pass
    manifest = dict(identity=identity, key=key, state='lowering')
    _atomic(manifest_path, _json(manifest))
    abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(
        x.shape, x.dtype, weak_type=bool(getattr(x, 'weak_type', False)), sharding=target.sharding), args)
    started = time.perf_counter()
    lowered = jax.jit(function, in_shardings=target.sharding,
                      out_shardings=target.sharding).lower(*abstract)
    manifest.update(lower_seconds=time.perf_counter()-started, state='compiling')
    _atomic(manifest_path, _json(manifest))
    started = time.perf_counter()
    compiled = lowered.compile()
    manifest.update(compile_seconds=time.perf_counter()-started, state='writing')
    _atomic(manifest_path, _json(manifest))
    depthn_aot._write(executable_path, compiled)
    manifest.update(state='compiled_unqualified', executable_sha256=_digest(executable_path.read_bytes()))
    _atomic(manifest_path, _json(manifest))
    return manifest
