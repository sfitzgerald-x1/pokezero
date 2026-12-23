"""A receipt of the persistent compilation cache entries a fused run compiled with, checked before a restart.

JAX's own key covers the program, its options, jaxlib and the device, so a persistent entry is never wrongly reused. What
JAX cannot say is that a restart will be COLD: a changed flag, source file, library or device, or a lost or truncated entry,
only shows up as an hour of compiling with the GPUs idle. ``--restart-cache`` (off by default) closes that gap:

- ``record``: the run writes ``<out>/restart-cache.json`` after each collector compile. It names every entry that compile
  read or wrote (size and SHA-256) and the launch identity it was compiled under.
- ``require``: as record, and the launch is refused before any preparation unless the receipt exists, its identity equals
  this launch's and every recorded entry is intact. The first collector layout of the process must also be recorded.

The coordinator checks before it starts a rank. Limits: only the collector compile is covered, and only XLA compilation is
cached. Tracing and lowering run again on every restart. The identity is deliberately wider than JAX's key (any source change
refuses), so after an intended change launch once with ``record``.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import threading

SCHEMA = 'pokezero.restart_cache.v1'
RECEIPT = 'restart-cache.json'
MODES = ('record', 'require')
CACHE_ENV = 'JAX_COMPILATION_CACHE_DIR'
PACKAGES = ('jax', 'jaxlib', 'jax-cuda12-plugin', 'jax-cuda12-pjrt', 'jax-cuda13-plugin', 'jax-cuda13-pjrt')
ENVIRONMENT = ('XLA_FLAGS', 'JAX_ENABLE_X64', 'JAX_DEFAULT_MATMUL_PRECISION', 'JAX_ENABLE_COMPILATION_CACHE',
               'JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', 'JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES',
               'NVIDIA_TF32_OVERRIDE', 'POKEZERO_TRACE_MEMO', 'POKEZERO_EXPECTED_DEVICE_KIND')
# The fused arguments that change the collector's program. The declaration and runtime digests bind everything else.
ARGUMENTS = ('declaration_sha256', 'runtime_sha256', 'plan_arm', 'lanes', 'v5_calc', 'v5_calc_k1_sha256', 'damage_calc',
             'v5_calc_live_gate', 'collector_skip_dead_actors', 'loop_telemetry', 'frozen_opponent')


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def source_sha256():
    """One digest over every Python and JSON file of the two packages the collector is built from."""
    import pokezero
    digest = hashlib.sha256()
    for name, root in (('gpu_engine', Path(__file__).resolve().parent), ('pokezero', Path(pokezero.__file__).resolve().parent)):
        for path in sorted(p for p in root.rglob('*') if p.suffix in ('.py', '.json') and p.is_file()):
            digest.update(f'{name}/{path.relative_to(root).as_posix()}\0{_file_sha256(path)}\n'.encode())
    return digest.hexdigest()


def launch_identity(args, world_size):
    """Everything known before preparation that decides whether the recorded entries can serve this launch."""
    arguments = {name: getattr(args, name, None) for name in ARGUMENTS}
    if getattr(args, 'config', None):
        arguments.update(config_sha256=_file_sha256(args.config), arm=args.arm, iterations=args.iterations)
    value = dict(python=platform.python_version(), packages={name: _version(name) for name in PACKAGES},
                 environment={name: os.environ.get(name) for name in ENVIRONMENT}, source_sha256=source_sha256(),
                 arguments=arguments, world_size=world_size)
    return json.loads(json.dumps(value))   # exactly what a receipt read back compares with


def differences(recorded, current, prefix=''):
    """The dotted names of the identity fields that differ."""
    names = []
    for key in sorted(set(recorded) | set(current)):
        old, new = recorded.get(key), current.get(key)
        if type(old) is dict and type(new) is dict:
            names += differences(old, new, f'{prefix}{key}.')
        elif old != new or (key in recorded) != (key in current):
            names.append(prefix + key)
    return names


def _entry(value):
    return (type(value) is dict and set(value) == {'name', 'size', 'sha256'} and type(value['name']) is str
            and value['name'] not in ('', '.', '..') and '/' not in value['name'] and type(value['size']) is int
            and value['size'] > 0 and type(value['sha256']) is str and len(value['sha256']) == 64)


def read_receipt(path):
    """The checked receipt, or None when there is none. Anything malformed raises ValueError."""
    try:
        value = json.loads(Path(path).read_bytes())
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise ValueError(f'restart cache receipt is not JSON: {error}') from error
    if (type(value) is not dict or set(value) != {'schema', 'identity', 'device_kind', 'layouts'}
            or value['schema'] != SCHEMA or type(value['identity']) is not dict or type(value['device_kind']) is not str
            or type(value['layouts']) is not dict or not value['layouts']
            or any(type(entries) is not list or not entries or not all(map(_entry, entries))
                   for entries in value['layouts'].values())):
        raise ValueError('restart cache receipt is malformed')
    return value


def _device_kind():
    import jax
    return str(jax.devices()[0].device_kind)


class Observation:
    """Context manager: the cache files this process's compiles read (hits) and wrote while it is open."""

    def __init__(self):
        self._lock = threading.Lock()
        self._hits, self._writes, self._rejected = set(), set(), set()

    def __enter__(self):
        from jax._src import lru_cache
        self._cache = lru_cache.LRUCache
        suffix = lru_cache._CACHE_SUFFIX
        self._original = original_get, original_put = self._cache.get, self._cache.put

        def get(cache, key, *args, **kwargs):
            value = original_get(cache, key, *args, **kwargs)
            if value is not None:
                with self._lock:
                    self._hits.add(key + suffix)
            return value

        def put(cache, key, value, *args, **kwargs):
            result = original_put(cache, key, value, *args, **kwargs)
            with self._lock:
                # JAX writes an entry it has just read only when it could not load what it read. put never overwrites,
                # so that file stays unusable.
                (self._rejected if key + suffix in self._hits else self._writes).add(key + suffix)
            return result

        put.atomic, put.original = getattr(original_put, 'atomic', False), getattr(original_put, 'original', original_put)
        self._cache.get, self._cache.put = get, put
        return self

    def __exit__(self, kind, value, traceback):
        self._cache.get, self._cache.put = self._original
        return False

    @property
    def used(self):
        with self._lock:
            return dict(hits=sorted(self._hits), writes=sorted(self._writes), rejected=sorted(self._rejected))


class RestartCache:
    """One launch's receipt: ``admit`` before preparation, then ``observe`` and ``commit`` around each collector compile."""

    def __init__(self, args, *, world_size):
        self.mode = args.restart_cache
        if self.mode not in MODES:
            raise ValueError(f'--restart-cache is one of {", ".join(MODES)}')
        directory = os.environ.get(CACHE_ENV)
        if not directory or '://' in directory:
            raise ValueError(f'--restart-cache needs {CACHE_ENV} to name a local directory')
        if os.environ.get('JAX_ENABLE_COMPILATION_CACHE', 'true').lower() in ('0', 'false', 'no', 'off', 'n', 'f'):
            raise ValueError('--restart-cache needs the JAX compilation cache enabled')
        self.directory = Path(directory)
        self.path = Path(args.out) / RECEIPT
        self.identity = launch_identity(args, world_size)
        self.device_kind = None
        self.layouts = {}
        self.compiled = False

    def _damaged(self):
        """Recorded entries that are missing or whose bytes changed."""
        damaged = []
        for entry in {e['name']: e for entries in self.layouts.values() for e in entries}.values():
            path = self.directory / entry['name']
            try:
                intact = path.stat().st_size == entry['size'] and _file_sha256(path) == entry['sha256']
            except OSError:
                intact = False
            if not intact:
                damaged.append(entry['name'])
        return sorted(damaged)

    def admit(self, *, verify_entries):
        """Check the receipt against this launch. ``require`` refuses on any problem; ``record`` reports it and goes on."""
        require = self.mode == 'require'
        problem = None
        try:
            receipt = read_receipt(self.path)
        except ValueError as error:
            receipt, problem = None, str(error)
        if receipt is None:
            problem = problem or f'no {RECEIPT} in --out'
        else:
            changed = differences(receipt['identity'], self.identity)
            if changed:
                problem = 'the launch differs from the recorded one in ' + ', '.join(changed)
            else:
                self.layouts, self.device_kind = receipt['layouts'], receipt['device_kind']
                damaged = self._damaged() if verify_entries else []
                if damaged:
                    problem = (f'{len(damaged)} recorded cache entries are missing or changed (delete a changed one; JAX '
                               f'never overwrites it): {", ".join(damaged[:3])}')
        if problem is not None and require:
            raise ValueError(f'--restart-cache require: {problem}. This restart would compile cold; launch once with '
                             '--restart-cache record to accept that')
        return dict(mode=self.mode, warm=problem is None, problem=problem, layouts=len(self.layouts))

    def observe(self, layout):
        """The Observation to compile ``layout`` under. In ``require`` mode the first one must have been recorded."""
        device = _device_kind()
        if self.mode == 'require' and not self.compiled:
            if device != self.device_kind:
                raise ValueError(f'--restart-cache require: compiled on {self.device_kind}, now on {device}')
            if layout not in self.layouts:
                raise ValueError(f'--restart-cache require: collector layout {layout} was never recorded')
        if device != self.device_kind:
            self.layouts, self.device_kind = {}, device
        self.compiled = True
        return Observation()

    def commit(self, layout, everyone):
        """Record the entries every rank used for ``layout`` (one writer). Returns the counts to log; ``cold`` counts
        recorded entries that no rank could read."""
        from pokezero.v2_fused_state import _durable_write
        hits, writes, rejected = (set().union(*(used[name] for used in everyone))
                                  for name in ('hits', 'writes', 'rejected'))
        cold = {entry['name'] for entry in self.layouts.get(layout, ())} - (hits - rejected)
        entries = []
        for name in sorted((hits | writes) - rejected):
            path = self.directory / name
            if path.is_file():
                entries.append(dict(name=name, size=path.stat().st_size, sha256=_file_sha256(path)))
        # An unusable or absent entry means the next restart is not known to be warm: the layout is left unrecorded.
        complete = bool(entries) and not rejected and len(entries) == len(hits | writes)
        layouts = {key: value for key, value in self.layouts.items() if key != layout}
        if complete:
            layouts[layout] = entries
        self.layouts = layouts
        if layouts:
            receipt = dict(schema=SCHEMA, identity=self.identity, device_kind=self.device_kind, layouts=layouts)
            _durable_write(self.path, (json.dumps(receipt, indent=1, sort_keys=True) + '\n').encode())
        else:
            self.path.unlink(missing_ok=True)   # a receipt that promises nothing true is worse than none
        return dict(recorded=complete, entries=len(entries), hits=len(hits), writes=len(writes), cold=len(cold),
                    rejected=len(rejected))
