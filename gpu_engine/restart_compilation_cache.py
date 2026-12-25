"""A receipt of the persistent compilation cache entries a fused run compiled with, enforced on a restart.

JAX's own key covers the program, its options, jaxlib and the device, so a persistent entry is never wrongly reused. What
JAX cannot say is that a restart will be COLD: a changed flag, source file, library or device, or a lost or truncated entry,
only shows up as an hour of compiling with the GPUs idle. ``--restart-cache`` (off by default) closes that gap:

- ``record``: the run writes ``<out>/restart-cache.json`` after each collector compile. It names every entry that compile
  read or wrote (size and SHA-256), which of them each rank used, and the launch identity. It is the only way to accept a
  changed key family.
- ``require``: the launch is refused before any preparation unless the receipt exists, its identity equals this launch's and
  every recorded entry is intact. The first collector layout of the process must be recorded, and EVERY rank must then read
  all the entries recorded for it and look up nothing that was never recorded. The first lookup that breaks this stops that
  rank's compile before XLA runs, and ``commit`` refuses on every rank before collection. The receipt is left as it was: a
  required restart only ever adds a layout, never replaces or removes one.

COMPLETE EVIDENCE. Every persistent cache lookup made on any thread while a collector compiles counts, small helper programs
included. Each rank must have made at least one, and each must have ended in an entry read or an entry written. A program JAX
compiled but did not persist (faster than JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS, default 1, or smaller than
JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES) leaves the layout unrecorded, so a recording run should set the first to 0.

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
import re
import threading

from gpu_engine.v2_collector_options import collector_lane_overrides

SCHEMA = 'pokezero.restart_cache.v2'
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
SHA256 = re.compile('[0-9a-f]{64}')
ENTRY_NAME = re.compile(r'[^/\s\0]+-[0-9a-f]{64}-cache')   # JAX's file for a key: <module name>-<SHA-256>-cache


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
    arguments.update(collector_lane_overrides(args))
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


def _identifier(value):
    return type(value) is str and value != '' and value == value.strip() and value.isprintable()


def _entry(value):
    return (type(value) is dict and set(value) == {'name', 'size', 'sha256'} and type(value['name']) is str
            and ENTRY_NAME.fullmatch(value['name']) is not None and type(value['size']) is int and value['size'] > 0
            and type(value['sha256']) is str and SHA256.fullmatch(value['sha256']) is not None)


def _rank_names(value):
    return (type(value) is list and bool(value) and all(type(name) is str for name in value)
            and len(set(value)) == len(value))


def check_receipt(value):
    """``value`` if it is a well-formed receipt document, else ValueError. Pure: it reads no file."""
    def refuse(reason):
        raise ValueError(f'restart cache receipt is malformed: {reason}')
    if type(value) is not dict or set(value) != {'schema', 'identity', 'device_kind', 'layouts'}:
        refuse('wrong fields')
    if value['schema'] != SCHEMA:
        refuse(f'the schema is not {SCHEMA}')
    if type(value['identity']) is not dict or type(value['identity'].get('world_size')) is not int:
        refuse('the identity needs an integer world_size')
    if not _identifier(value['device_kind']):
        refuse('bad device identifier')
    if type(value['layouts']) is not dict or not value['layouts']:
        refuse('no layouts')
    evidence = {}
    for layout, record in value['layouts'].items():
        if not _identifier(layout):
            refuse('bad layout identifier')
        if type(record) is not dict or set(record) != {'entries', 'ranks'}:
            refuse(f'layout {layout}: wrong fields')
        entries, ranks = record['entries'], record['ranks']
        if type(entries) is not list or not entries or not all(map(_entry, entries)):
            refuse(f'layout {layout}: bad or no entries')
        names = {entry['name'] for entry in entries}
        if len(names) != len(entries):
            refuse(f'layout {layout}: repeated entry')
        for entry in entries:
            if evidence.setdefault(entry['name'], entry) != entry:
                refuse(f'conflicting evidence for {entry["name"]}')
        if type(ranks) is not list or len(ranks) != value['identity']['world_size'] or not all(map(_rank_names, ranks)):
            refuse(f'layout {layout}: every rank needs its own entry names')
        if set().union(*ranks) != names:
            refuse(f'layout {layout}: the ranks do not use exactly the recorded entries')
    return value


def _unique_fields(pairs):
    """json's object hook: a repeated name is conflicting evidence, not the last value."""
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('an object repeats a name')
    return value


def read_receipt(path):
    """The checked receipt, or None when there is none. Anything malformed raises ValueError."""
    try:
        value = json.loads(Path(path).read_bytes(), object_pairs_hook=_unique_fields)
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise ValueError(f'restart cache receipt is not valid JSON: {error}') from error
    return check_receipt(value)


def _device_kind():
    import jax
    return str(jax.devices()[0].device_kind)


class ColdRestart(BaseException):
    """Stops a required restart at the cache lookup that would lead to a compile. Not an Exception: JAX turns one raised
    by a cache read into a warning and compiles."""


class Observation:
    """Context manager: every persistent cache lookup of this process while it is open, and how each one ended.

    With ``allowed`` (a required restart) a lookup of another entry, a missing entry or one JAX cannot load raises
    ColdRestart before the backend compiles. This context ends that exception and keeps its reason in ``used``."""

    def __init__(self, allowed=None):
        self._allowed = allowed
        self._lock = threading.Lock()
        self._lookups, self._hits, self._writes, self._rejected = set(), set(), set(), set()
        self._refusal = None

    def _refuse(self, name, reason):
        if self._allowed is None:
            return
        with self._lock:
            self._refusal = self._refusal or f'{reason}: {name}'
        raise ColdRestart(name)

    def _reject(self, name):
        with self._lock:
            self._rejected.add(name)
        self._refuse(name, 'could not load a recorded entry')

    def __enter__(self):
        from jax._src import compilation_cache, lru_cache
        self._cache, self._module = lru_cache.LRUCache, compilation_cache
        suffix = lru_cache._CACHE_SUFFIX
        self._original = original_get, original_put, original_load = (
            self._cache.get, self._cache.put, compilation_cache.get_executable_and_time)

        def get(cache, key, *args, **kwargs):
            name = key + suffix
            with self._lock:
                self._lookups.add(name)
            if self._allowed is not None and name not in self._allowed:
                self._refuse(name, 'looked up an entry that was never recorded')
            try:
                value = original_get(cache, key, *args, **kwargs)
            except Exception:
                self._reject(name)
                raise
            if value is None:
                self._refuse(name, 'found a recorded entry missing')
            else:
                with self._lock:
                    self._hits.add(name)
            return value

        def put(cache, key, value, *args, **kwargs):
            name = key + suffix
            with self._lock:
                self._lookups.add(name)
                read = name in self._hits
            if read:
                # JAX writes an entry it has just read only when it could not load what it read. put never overwrites, so
                # that file stays unusable.
                self._reject(name)
            result = original_put(cache, key, value, *args, **kwargs)
            if not read:
                with self._lock:
                    self._writes.add(name)
            return result

        def load(cache_key, *args, **kwargs):
            # JAX's caller turns a failure here into a warning and compiles; a fast recompile would not even reach put.
            try:
                return original_load(cache_key, *args, **kwargs)
            except Exception:
                self._reject(cache_key + suffix)
                raise

        put.atomic, put.original = getattr(original_put, 'atomic', False), getattr(original_put, 'original', original_put)
        self._cache.get, self._cache.put, compilation_cache.get_executable_and_time = get, put, load
        return self

    def __exit__(self, kind, value, traceback):
        self._cache.get, self._cache.put, self._module.get_executable_and_time = self._original
        return kind is not None and issubclass(kind, ColdRestart)

    @property
    def used(self):
        with self._lock:
            return dict(lookups=sorted(self._lookups), hits=sorted(self._hits), writes=sorted(self._writes),
                        rejected=sorted(self._rejected), refusal=self._refusal)


def _some(names):
    return f'{len(names)} ({", ".join(sorted(names)[:3])})'


class RestartCache:
    """One rank's view of the launch's receipt: ``admit`` before preparation, then ``observe`` around each collector compile
    and one ``commit`` of every rank's observation."""

    def __init__(self, args, *, world_size, rank=0):
        self.mode = args.restart_cache
        if self.mode not in MODES:
            raise ValueError(f'--restart-cache is one of {", ".join(MODES)}')
        declaration = getattr(args, 'declaration', None)
        if declaration:
            from pokezero import set_source_mixture as mixtures
            try:
                document = json.loads(Path(declaration).read_bytes())
            except (OSError, ValueError):
                document = None
            if isinstance(document, dict) and (mixtures.KEY in document or mixtures.SHA_KEY in document):
                raise ValueError('training launch: --restart-cache is refused for a set-source mixture')
        directory = os.environ.get(CACHE_ENV)
        if not directory or '://' in directory:
            raise ValueError(f'--restart-cache needs {CACHE_ENV} to name a local directory')
        if os.environ.get('JAX_ENABLE_COMPILATION_CACHE', 'true').lower() in ('0', 'false', 'no', 'off', 'n', 'f'):
            raise ValueError('--restart-cache needs the JAX compilation cache enabled')
        self.directory = Path(directory)
        self.path = Path(args.out) / RECEIPT
        self.world_size, self.rank = world_size, rank
        self.identity = launch_identity(args, world_size)
        self.device_kind = None
        self.layouts = {}
        self.compiled = False
        self.enforced = False   # the layout being compiled must be warm: the first one of a required restart

    def _damaged(self):
        """Recorded entries that are missing or whose bytes changed."""
        damaged = []
        # A checked receipt has one description per name, whichever layouts share it.
        for entry in {e['name']: e for record in self.layouts.values() for e in record['entries']}.values():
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

    def _known(self, rank):
        """Every entry this rank used for any recorded layout. A small program that layouts share is looked up only by the
        first one a process compiles, so a restart at a later layout may look up more than that layout's own record."""
        return set().union(*(record['ranks'][rank] for record in self.layouts.values()))

    def observe(self, layout):
        """The Observation to compile ``layout`` under. In ``require`` mode the first one must have been recorded, and its
        lookups are enforced as they happen."""
        device = _device_kind()
        self.enforced = self.mode == 'require' and not self.compiled
        if self.enforced:
            if device != self.device_kind:
                raise ValueError(f'--restart-cache require: compiled on {self.device_kind}, now on {device}')
            if layout not in self.layouts:
                raise ValueError(f'--restart-cache require: collector layout {layout} was never recorded')
        if device != self.device_kind:
            self.layouts, self.device_kind = {}, device
        self.compiled = True
        return Observation(self._known(self.rank) if self.enforced else None)

    def _incomplete(self, everyone):
        """Why the observations do not account for each rank's whole compile, or None. Ranks are never merged here: one
        rank's reads say nothing about another's."""
        if len(everyone) != self.world_size:
            return f'{len(everyone)} of {self.world_size} ranks reported'
        for rank, used in enumerate(everyone):
            lookups, hits, writes, rejected = (set(used[name]) for name in ('lookups', 'hits', 'writes', 'rejected'))
            if used['refusal'] is not None:
                return f'rank {rank} {used["refusal"]}'
            if not lookups:
                return f'rank {rank} observed no cache lookup'
            if rejected:
                return f'rank {rank} could not load entries: {_some(rejected)}'
            if lookups - hits - writes:
                return f'rank {rank} compiled programs JAX did not persist: {_some(lookups - hits - writes)}'
        return None

    def _cold(self, layout, everyone):
        """Why complete observations are not a warm compile of the recorded ``layout`` on every rank, or None."""
        for rank, used in enumerate(everyone):
            lookups, hits, writes = (set(used[name]) for name in ('lookups', 'hits', 'writes'))
            missing = set(self.layouts[layout]['ranks'][rank]) - hits
            for names, reason in ((writes, 'compiled cold and wrote entries'),
                                  (lookups - self._known(rank), 'looked up entries that were never recorded'),
                                  (missing, 'did not read recorded entries')):
                if names:
                    return f'rank {rank} {reason}: {_some(names)}'
        return None

    def commit(self, layout, everyone):
        """Judge and record what every rank used for ``layout`` (one writer; ``everyone`` is in rank order). Returns the
        counts to log; ``cold`` counts recorded entries that some rank recorded as using did not read.

        An enforced layout that was not warm on every rank raises ValueError and leaves the receipt as it was."""
        problem = self._incomplete(everyone)
        if self.enforced:
            problem = problem or self._cold(layout, everyone)
            if problem is not None:
                raise ValueError(f'--restart-cache require: collector layout {layout} is not warm: {problem}. The accepted '
                                 'receipt is unchanged; launch once with --restart-cache record to accept a changed key '
                                 'family (delete an entry that could not be loaded first; JAX never overwrites it)')
        hits, writes, rejected = (set().union(*(used[name] for used in everyone))
                                  for name in ('hits', 'writes', 'rejected'))
        recorded = self.layouts[layout]['ranks'] if layout in self.layouts else ()
        cold = set().union(*(set(names) - (set(used['hits']) - set(used['rejected']))
                             for names, used in zip(recorded, everyone)))
        if self.mode != 'require' or layout not in self.layouts:
            problem = self._record(layout, everyone, (hits | writes) - rejected, problem)
        return dict(recorded=layout in self.layouts, problem=problem,
                    entries=len(self.layouts[layout]['entries']) if layout in self.layouts else 0, hits=len(hits),
                    writes=len(writes), cold=len(cold), rejected=len(rejected))

    def _record(self, layout, everyone, names, problem):
        """Put ``layout`` in the receipt if its evidence is complete. Returns the problem that kept it out, or None."""
        entries = []
        for name in sorted(names):
            path = self.directory / name
            if ENTRY_NAME.fullmatch(name) is not None and path.is_file():
                entries.append(dict(name=name, size=path.stat().st_size, sha256=_file_sha256(path)))
            else:
                problem = problem or f'{name} is not a persistent cache entry'
        # A file these entries describe differently was replaced since: the other layouts' evidence for it is out of date.
        fresh = {entry['name']: entry for entry in entries}
        layouts = {key: record for key, record in self.layouts.items() if key != layout
                   and all(fresh.get(entry['name'], entry) == entry for entry in record['entries'])}
        if self.mode == 'require':
            if len(layouts) != len(self.layouts):
                problem = problem or 'a recorded entry changed since admission'
            if problem is not None:
                return problem                       # the accepted receipt stays as it was
        if problem is None:
            layouts[layout] = dict(entries=entries, ranks=[sorted(used['lookups']) for used in everyone])
        if layouts:
            from pokezero.v2_fused_state import _durable_write
            receipt = check_receipt(dict(schema=SCHEMA, identity=self.identity, device_kind=self.device_kind,
                                         layouts=layouts))
            _durable_write(self.path, (json.dumps(receipt, indent=1, sort_keys=True) + '\n').encode())
        else:
            self.path.unlink(missing_ok=True)   # a receipt that promises nothing true is worse than none
        self.layouts = layouts
        return problem
