"""Byte-identity gate for the tables the encoder, the belief and the calculator read.

A change that rebuilds those tables (a new layout, a version axis, a lane map) must leave every model input of an
existing game exactly as it was. This module checks that on recorded decision states, on CPU:

- ``record`` plays a batch of games on the device engine with a seeded uniform-random legal policy for both seats and
  keeps the engine actions and the decision mask of every step. The recording is a pure function of the constructed
  games, the policy seed and the source; it stores actions, not encodings, so it carries no table.
- ``encode`` replays a recording under one table ``Bundle``: the public trackers (belief fold included) are rebuilt
  from the bundle's belief tables, and every decision is encoded for its seat. With calculator tables it computes the
  v5 calculator features of every decision row, and with model parameters it runs the v5 actor forward on them.
- ``compare`` admits two encodings under a named comparison profile (``PROFILES``; it refuses an incomplete or
  malformed comparison instead of reporting on less) AND only when both were made inside one job (below), and compares
  them byte for byte per channel: categorical ids, numeric features, the remaining encoder outputs (token types,
  attention, legal mask, targets, error bits), calculator features, policy logits, value and value logits. The report
  gives states compared, bytes compared and differing bytes per channel, and the first differences located by game,
  step, seat and position. A zero-difference report is evidence about the compared states and the branches they
  activate only. ``compare_in_process`` (and ``gate``, which encodes both bundles) compares two encodings this process
  computed itself, never one read from a file.
- Job binding (the rule for computed floats, docs/table_gate.md): a job is a random nonce and the runtime fingerprint
  of the device and libraries (``new_job``; the packet creates it once and passes it to every process in
  ``POKEZERO_TABLE_GATE_JOB``). Every encoding made in a job carries both in its header; a process whose live
  fingerprint is not the job's cannot encode or write for it. ``compare`` refuses, with no override, unless both
  encodings carry a nonce, the nonces are equal and the fingerprints are equal.
- ``self_comparison`` stores the comparison of the head tree run twice, in two processes of the job; ``verdict``, the
  base-against-head verdict, refuses unless that stored self-comparison is from the same job and bit-identical.
  ``check_receipt`` checks a verdict's receipt against its encodings and self-comparison afterwards.
- ``save_recording``/``load_recording`` carry one recording's decision coordinates and actions between a base tree and
  a changed tree, so the full gate compares base against head on a common recording (PROVISIONAL until its first clean
  run; see docs/table_gate.md).

The engine itself never reads these tables, so a replay reproduces the recorded games exactly whatever the bundle;
``encode`` checks this (decision masks and the final engine state) and refuses a replay that drifts.
The bundle's tables are arguments of the compiled programs, so bundles of equal shapes share one compilation.
Nothing here is imported by a training, collection or serving path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import platform
import secrets
import sys
from typing import NamedTuple
import weakref

import jax
import jax.numpy as j
import numpy as np

from . import benchmark_device_selfplay as sampling
from . import engine_device_observation as encoder
from . import engine_device_trackers as trackers
from . import transition

SCHEMA = 'pokezero.table_gate.v1'
OBSERVATION_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask',
                      'switch_targets', 'move_targets', 'error')   # the encoder outputs the gate keeps (OBSERVATION_SCHEMA)
CHANNELS = dict(categorical_ids=('categorical_ids',), numeric_features=('numeric_features',),
                structure=('token_type_ids', 'attention_mask', 'legal_action_mask', 'switch_targets', 'move_targets',
                           'error'))
OUTPUT_FIELDS = ('policy_logits', 'value', 'value_logits')
BELIEF_TOKENS = slice(23, 29)
MAX_STEPS = 400
ROWS = 16   # rows per calculator / actor call (the last call is padded with copies of its first row)


class Bundle(NamedTuple):
    """The tables one encoding reads: the device encoder's tables (``engine_device_observation.compile_tables``, the
    belief tables and the set-posterior law's K1 tables inside) and, when the calculator layer is declared, the v5
    calculator's merged tables (``v5_calc_model.build``: the calculator's vocabulary-row tables and the K1 class
    tables)."""
    observation: object
    calc: object = None


@dataclass(frozen=True)
class Recording:
    """Recorded games: per step t, the engine actions of both seats ``actions[t]`` [B,2] and the decision mask
    ``requested[t]`` [B,2]; the constructed games before initialisation; a digest of the final engine state; and the
    public facts the finished games revealed (``final_public``: tracker species, observed moves and the
    physical-to-public slot map, [B,2,6,...]), for choosing perturbations that must matter."""
    engine_tables: object
    initial: object
    actions: np.ndarray
    requested: np.ndarray
    final_digest: str
    final_public: dict
    capped: np.ndarray
    policy_seed: int
    compile_spec: object = None        # CompileSpec of the engine programs (None: CompileSpec())

    @property
    def states(self):
        return int(self.requested.sum())


@dataclass
class Encoded:
    """One bundle's encoding of a recording's decision states, in (step, game, seat) order. ``header``: what the states
    and the actor parameters are (``states_from``: a digest of the stored fixture or of the recording; ``params``: a
    digest of the actor parameters and configuration, empty without an actor), which ``compare`` requires equal; the
    job it was made in (``job``: nonce and runtime fingerprint; absent outside a job), which ``compare`` requires equal
    and present; and the process that made it (``process``, a random id), which a self-comparison requires to differ."""
    game: np.ndarray
    step: np.ndarray
    seat: np.ndarray
    observation: dict
    calc: dict | None = None
    outputs: dict | None = None
    census: dict = field(default_factory=dict)
    header: dict = field(default_factory=dict)

    @property
    def states(self):
        return int(len(self.game))


class Refused(ValueError):
    """A comparison the profile does not admit: it is not a measurement, so it neither passes nor fails."""


@dataclass
class Report:
    states: int
    channels: dict
    differences: list
    census: dict
    profile: str = ''

    @property
    def bytes_compared(self):
        return sum(c['bytes'] for c in self.channels.values())

    @property
    def differing_bytes(self):
        return sum(c['differing_bytes'] for c in self.channels.values())

    @property
    def identical(self):
        """0 differing bytes over a nonempty comparison (a comparison of nothing is never identical)."""
        return self.states > 0 and self.bytes_compared > 0 and self.differing_bytes == 0

    def summary(self):
        return dict(schema=SCHEMA, profile=self.profile, states=self.states, bytes_compared=self.bytes_compared,
                    differing_bytes=self.differing_bytes, channels=self.channels, differences=self.differences,
                    census=self.census)

    def text(self):
        lines = [f'{self.states} decision states compared ({self.profile} profile); {self.bytes_compared} bytes compared; '
                 f'{self.differing_bytes} bytes differ.']
        for name, c in self.channels.items():
            lines.append(f'  {name}: {c["bytes"]} bytes compared, {c["differing_bytes"]} differ '
                         f'({c["differing_states"]} states)')
        for d in self.differences:
            lines.append(f'  first difference: {d}')
        return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ job binding

# The rule for computed floats (docs/table_gate.md): they are compared only between runs of ONE controlled job, on one
# device with one runtime and set of libraries, and only when that job also shows a separate-process self-comparison
# bit-identical. A job is a random nonce (128 bits or more) and the runtime fingerprint below, created once per job
# (``new_job``, the ``job`` command) and handed to every process of the job in JOB_ENV.
JOB_ENV = 'POKEZERO_TABLE_GATE_JOB'
JOB_SCHEMA = 'pokezero.table_gate.job.v1'
NONCE_HEX = 32                     # hex digits: 128 bits
ABSENT = 'absent'                  # a fingerprint field the runtime does not have (e.g. the CUDA libraries on CPU)
FINGERPRINT_FIELDS = ('device', 'device_count', 'cpu', 'driver', 'cuda_driver', 'cuda_runtime', 'cublas', 'cudnn',
                      'python', 'jax', 'jaxlib', 'numpy', 'platform', 'xla_flags')
PROCESS = secrets.token_hex(8)     # this process (an encoding's ``process``; a self-comparison needs two)
_FINGERPRINT = {}
# The encodings this process computed (encode, encode_snapshot): the exact objects the encoder returned, held weakly and
# keyed by id; an entry dies with its object, so a later object at a reused id is not in it, and membership is identity
# (the stored object IS the one asked about). The mark is not on the encoding (no field, no attribute), so nothing a
# caller does to an Encoded acquires it: a file read by load_encoded, a copy (copy.copy, copy.deepcopy,
# dataclasses.replace), a pickle round-trip and a hand-built Encoded are new objects the encoder never returned.
_COMPUTED = weakref.WeakValueDictionary()


def _register(encoded):
    """Mark ``encoded`` as computed in this process (the encoder only)."""
    _COMPUTED[id(encoded)] = encoded
    return encoded


def computed_here(encoded):
    """Whether ``encoded`` is an object the encoder returned in this process (see _COMPUTED)."""
    return _COMPUTED.get(id(encoded)) is encoded


def _cuda_version(name):
    """A CUDA library version as jaxlib's CUDA plugin reports it, or ABSENT (no plugin, e.g. on CPU)."""
    try:
        from jax._src import lib
        versions = getattr(lib, 'cuda_versions', None)
        value = None if versions is None else getattr(versions, name)()
    except Exception:  # noqa: BLE001 - no plugin, or a plugin without this query: the field is absent
        value = None
    return ABSENT if value in (None, '', 0) else str(value)


def _driver_version():
    """The GPU kernel driver's version (NVIDIA: the kernel module's, else nvidia-smi's), or ABSENT."""
    try:
        with open('/proc/driver/nvidia/version') as stream:
            for word in stream.read().split():
                if word[:1].isdigit() and '.' in word:
                    return word
    except OSError:
        pass
    try:
        import subprocess
        out = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True,
                             text=True, timeout=30).stdout.split()
        return ','.join(sorted(set(out))) or ABSENT
    except (OSError, subprocess.SubprocessError):
        return ABSENT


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


def _measure_fingerprint():
    devices = jax.local_devices()
    kinds = sorted({f'{d.platform}:{d.device_kind}' for d in devices})
    # The GPU driver and the CUDA libraries are those of the backend that computes: on CPU they compute nothing, so they
    # are recorded as absent, explicitly, even where a CUDA plugin is installed.
    gpu = jax.default_backend() in ('gpu', 'cuda', 'rocm')
    cuda = _cuda_version if gpu else (lambda name: ABSENT)
    return dict(
        device=','.join(kinds),
        device_count=str(len(devices)),
        cpu=_cpu_model(),
        driver=_driver_version() if gpu else ABSENT,
        cuda_driver=cuda('cuda_driver_get_version'),
        cuda_runtime=cuda('cuda_runtime_get_version'),
        cublas=cuda('cublas_get_version'),
        cudnn=cuda('cudnn_get_version'),
        python=f'{platform.python_implementation()} {platform.python_version()}',
        jax=jax.__version__,
        jaxlib=_jaxlib_version(),
        numpy=np.__version__,
        platform=f'{sys.platform} {platform.machine()}',
        xla_flags=os.environ.get('XLA_FLAGS', '') or ABSENT)


def runtime_fingerprint():
    """This process's runtime: device kinds and count, the CPU model, the GPU driver, the CUDA driver, runtime, cuBLAS
    and cuDNN versions (ABSENT where the runtime has none, e.g. on CPU), Python, jax, jaxlib, numpy, the platform and
    architecture, and XLA_FLAGS. Every field of FINGERPRINT_FIELDS, each a nonempty string. Measured once per process."""
    if not _FINGERPRINT:
        _FINGERPRINT.update(_measure_fingerprint())
    return dict(_FINGERPRINT)


def new_job(nonce=None):
    """A new job identity as JSON for JOB_ENV: a fresh random nonce (128 bits) and this process's runtime fingerprint.
    Created ONCE per job (the ``job`` command) and passed to every process of the job."""
    job = dict(schema=JOB_SCHEMA, nonce=secrets.token_hex(NONCE_HEX // 2) if nonce is None else nonce,
               fingerprint=runtime_fingerprint())
    check_job(job, 'the new job')
    return json.dumps(job, sort_keys=True)


def check_job(job, what):
    """dict(nonce, fingerprint) of a job identity; refuses one without a nonce of at least 128 bits (lower-case hex) or
    without a complete fingerprint (every field of FINGERPRINT_FIELDS, nothing else, each a nonempty string)."""
    if not isinstance(job, dict):
        raise Refused(f'{what}: no job identity (made outside a job; such an encoding cannot be compared)')
    nonce = job.get('nonce')
    if not isinstance(nonce, str) or len(nonce) < NONCE_HEX or nonce.strip('0123456789abcdef'):
        raise Refused(f'{what}: no job nonce of at least 128 bits (an encoding without one cannot be compared)')
    fingerprint = job.get('fingerprint')
    if not isinstance(fingerprint, dict) or set(fingerprint) != set(FINGERPRINT_FIELDS) or not all(
            isinstance(v, str) and v for v in fingerprint.values()):
        raise Refused(f'{what}: the runtime fingerprint is incomplete or malformed (it must name exactly '
                      f'{", ".join(FINGERPRINT_FIELDS)})')
    return dict(nonce=nonce, fingerprint=dict(fingerprint))


def current_job():
    """This process's job (dict(nonce, fingerprint)) from JOB_ENV, or None outside a job. Refuses a malformed value, and
    a declared fingerprint other than this process's live one: a process on another device or runtime cannot claim the
    job (checked before anything is encoded or written for it)."""
    text = os.environ.get(JOB_ENV)
    if not text:
        return None
    try:
        declared = json.loads(text)
    except ValueError:
        raise Refused(f'{JOB_ENV} is not a job identity (not JSON)') from None
    job = check_job(declared, JOB_ENV)
    live = runtime_fingerprint()
    if job['fingerprint'] != live:
        differ = sorted(k for k in FINGERPRINT_FIELDS if job['fingerprint'].get(k) != live.get(k))
        raise Refused(f"this process's runtime is not the job's (it differs in {', '.join(differ)}): it cannot encode "
                      'or write for this job')
    return job


def _made_here():
    """The header fields of an encoding this process makes: its process id and, inside a job, the job."""
    job = current_job()
    return dict(process=PROCESS) if job is None else dict(process=PROCESS, job=job)


def same_job(a, b):
    """The job both encodings were made in; refuses, with no override, unless both carry a job nonce and a complete
    fingerprint, the nonces are equal and the fingerprints are equal."""
    ja = check_job((getattr(a, 'header', None) or {}).get('job'), 'base')
    jb = check_job((getattr(b, 'header', None) or {}).get('job'), 'head')
    if ja['nonce'] != jb['nonce']:
        raise Refused('the encodings were made in different jobs (their nonces differ): computed floats are compared '
                      'only inside one job')
    if ja['fingerprint'] != jb['fingerprint']:
        differ = sorted(k for k in FINGERPRINT_FIELDS if ja['fingerprint'][k] != jb['fingerprint'][k])
        raise Refused(f"the encodings name one job but different runtimes ({', '.join(differ)}): a nonce reused across "
                      'jobs or devices is refused')
    return ja


# ------------------------------------------------------------------------------------------------ compiled programs

def _static_key(value):
    try:
        hash(value)
        return value
    except TypeError:
        return ('id', id(value))


class _TablesProgram:
    """jax.jit(fn) whose keyword ``tables`` pytree is split into array leaves (traced arguments) and every other leaf
    (static), so tables of equal shapes, dtypes and static leaves reuse one compiled program. As arguments rather than
    closure constants the tables also stay out of the compiled program, which keeps a CPU compile of the engine step
    within reach. ``spec``: the CompileSpec every compile of this program uses (e.g. a lower optimization level on CPU).

    The lowered program is ``run(arrays, *args)``: the tables' array leaves first, then the call's positional
    arguments. ``lower`` gives that lowering without compiling it, so another program (the full gate's direct oracle)
    can show that it lowers to the same module and compile-cache key (``lowered_identity``). ``requested`` gives the
    identity (with the compile-cache key) this program requested when it compiled for a call's signature."""

    def __init__(self, fn, spec=None):
        self.fn, self.spec, self.cache, self.identities = fn, _spec(spec), {}, {}

    def _split(self, args, tables):
        leaves, tree = jax.tree.flatten(tables)
        dynamic = tuple(isinstance(x, (jax.Array, np.ndarray)) for x in leaves)
        statics = tuple(None if d else x for d, x in zip(dynamic, leaves))
        arrays = [x for d, x in zip(dynamic, leaves) if d]
        signature = tuple((np.shape(x), str(getattr(x, 'dtype', type(x)))) for x in jax.tree.leaves((arrays, args)))
        key = (tree, dynamic, tuple(_static_key(x) for x in statics), jax.tree.structure((arrays, args)), signature)
        return key, tree, dynamic, statics, arrays

    def _jitted(self, tree, dynamic, statics):
        fn = self.fn

        def run(arrays, *inner):
            it = iter(arrays)
            rebuilt = jax.tree.unflatten(tree, [next(it) if d else s for d, s in zip(dynamic, statics)])
            return fn(*inner, tables=rebuilt)
        return jax.jit(run)

    def lower(self, *args, tables):
        """The lowering of this call (not compiled). ``args`` may be jax.ShapeDtypeStruct trees."""
        _, tree, dynamic, statics, arrays = self._split(args, tables)
        return self._jitted(tree, dynamic, statics).lower(arrays, *args)

    def requested(self, *args, tables):
        """The identity this program requested when it compiled for this call's signature (refuses if it has not)."""
        key = self._split(args, tables)[0]
        if key not in self.identities:
            raise Refused('the gate has not compiled this program for this signature (no key to compare with)')
        return self.identities[key]

    def __call__(self, *args, tables):
        key, tree, dynamic, statics, arrays = self._split(args, tables)
        if key not in self.cache:
            # Always through CompileSpec.compile, so this program and the direct oracle's reach the compiler by the
            # same path with the same spec.
            self.cache[key], self.identities[key] = self.spec.compile(self._jitted(tree, dynamic, statics).lower(arrays, *args))
        return self.cache[key](arrays, *args)


def _with_tables(fn, spec=None):
    return _TablesProgram(fn, spec)


class _KeyOnly(Exception):
    def __init__(self, key, ir_sha256):
        super().__init__(key)
        self.key, self.ir_sha256 = key, ir_sha256


def stop_at_cache_key(call):
    """Run ``call`` (which ends in a compile) up to the point where JAX's compile path has its persistent-cache key,
    and stop it there: nothing is compiled. Returns (cache key, SHA-256 of the module as the cache canonicalises it,
    debug locations stripped) of the FIRST compile ``call`` requests. Raises if the path does not reach the key (fail
    closed). Used for a probe (``lowered_identity``) and, in the tests, around an actual compile call to read the key
    that call really requests."""
    from jax._src import cache_key as keys
    from jax._src import compilation_cache, compiler, config
    real = compiler.compile_or_get_cached

    def key_only(backend, computation, devices, compile_options, *rest, **kw):
        ignore = config.remove_custom_partitioning_ptr_from_cache_key.value
        canonical = keys._canonicalize_ir(computation, ignore)
        raise _KeyOnly(compilation_cache.get_cache_key(computation, devices, compile_options, backend, ignore),
                       hashlib.sha256(canonical).hexdigest())
    compiler.compile_or_get_cached = key_only
    try:
        call()
    except _KeyOnly as stopped:
        return stopped.key, stopped.ir_sha256
    finally:
        compiler.compile_or_get_cached = real
    raise RuntimeError('the compile path did not reach the cache key (nothing to compare)')


def lowered_identity(lowered, spec):
    """What decides whether two lowerings share one compiled executable: the module name, the SHA-256 of the module as
    the persistent compilation cache canonicalises it, and the persistent-cache key itself, taken from JAX's own
    compile path under ``spec`` (a CompileSpec) on this process's backend, by the same compile call
    ``CompileSpec.compile`` makes. The compile is stopped once the key is known: nothing is compiled."""
    from jax._src.lib.mlir import ir
    if type(spec) is not CompileSpec:
        raise TypeError('a CompileSpec is required (compile options are stated in one CompileSpec only)')
    key, ir_sha256 = stop_at_cache_key(lambda: spec._compile(lowered))
    module = lowered.compiler_ir('stablehlo')
    name = ir.StringAttr(module.operation.attributes['sym_name']).value
    return dict(module=name, ir_sha256=ir_sha256, cache_key=key, backend=jax.default_backend(),
                compiler_options=spec.compiler_options())


@dataclass(frozen=True)
class CompileSpec:
    """How an engine program is compiled: the ONE statement of its XLA compiler options. The gate's programs and the
    full gate's direct oracle compile through ``compile`` and every identity measurement keys through the same
    ``_compile`` call, so a probe cannot key one way while the compile requests another. ``options``: sorted
    (name, value) pairs; empty for none. Build with ``CompileSpec.of(dict or None)``."""
    options: tuple = ()

    @classmethod
    def of(cls, options=None):
        return cls(tuple(sorted(dict(options or {}).items())))

    def compiler_options(self):
        return dict(self.options) or None

    def _compile(self, lowered):
        return lowered.compile(compiler_options=self.compiler_options())

    def identity(self, lowered):
        return lowered_identity(lowered, self)

    def compile(self, lowered, *, expect=None, label='program'):
        """(compiled, identity). First computes the identity (with the compile-cache key) this compile is about to
        request; with ``expect`` (a cache key) a different key refuses BEFORE anything is compiled."""
        identity = self.identity(lowered)
        if expect is not None and identity['cache_key'] != expect:
            raise Refused(f"{label}: this compile would request cache key {identity['cache_key']}, not the expected "
                          f'{expect}; refused before compiling')
        return self._compile(lowered), identity


def _spec(spec):
    if spec is None:
        return CompileSpec()
    if type(spec) is not CompileSpec:
        raise TypeError('a CompileSpec is required (compile options are stated in one CompileSpec only)')
    return spec


class _Targets(NamedTuple):
    switch_targets: object
    move_targets: object


class _Programs:
    """The device programs of one engine table set (closed over; the engine never reads a bundle's tables)."""

    def __init__(self, engine_tables, spec=None):
        self.engine_tables, self.spec = engine_tables, _spec(spec)
        table = engine_tables

        def initialize(state, *, tables):
            out = transition.initialize_with_public(state, table, belief_tables=tables.belief)
            return out.state, out.trackers

        def observe(state, public, *, tables):
            b = state.hp.shape[0]
            masks = transition.action_mask(state, table)
            requested = sampling.request_seats(state)
            views = [encoder.encode(state, trackers.readout(public, j.full(b, s, j.int32)), tables,
                                    observer_sides=j.full(b, s, j.int32), legal_action_mask=masks[:, s]) for s in range(2)]
            out = {}
            for name in OBSERVATION_FIELDS:
                values = [getattr(v, name) for v in views]
                out[name] = None if values[0] is None else j.stack(values, axis=1)
            return requested, out

        def advance(state, public, actions, *, tables):
            out = transition.step_with_public(state, actions, table, public, belief_tables=tables.belief)
            return out.step.state, out.trackers, out.step.invalid_actions

        def engine_actions(state, switch_targets, move_targets, actions):
            b = actions.shape[0]
            return j.stack([encoder.map_actions(_Targets(switch_targets[:, s], None if move_targets is None
                                                         else move_targets[:, s]), state, j.full(b, s, j.int32),
                                                actions[:, s]) for s in range(2)], axis=1)

        # The spec applies to the engine programs only; the encoder compiles at the default level, as in production.
        self.initialize = _with_tables(initialize, self.spec)
        self.observe = _with_tables(observe)
        self.advance = _with_tables(advance, self.spec)
        self.engine_actions = jax.jit(engine_actions)


_PROGRAMS = {}


def engine_programs(engine_tables, spec=None):
    """The gate's device programs for one engine table set and CompileSpec (``initialize``, ``observe``, ``advance``;
    each has ``lower`` and ``requested``), shared by every recording and replay of that table set in this process."""
    return _programs(engine_tables, spec)


def _programs(engine_tables, spec=None):
    spec = _spec(spec)
    key = (id(engine_tables), spec)
    if key not in _PROGRAMS or _PROGRAMS[key].engine_tables is not engine_tables:
        _PROGRAMS[key] = _Programs(engine_tables, spec)
    return _PROGRAMS[key]


def _floating(dtype):
    """Whether a dtype is a float (float16, bfloat16, float32, ...) or complex one."""
    return bool(j.issubdtype(dtype, j.inexact))


def _digest(tree):
    """sha256 over a pytree's leaves in order: each leaf's shape and dtype, and the bytes of every integer, boolean and
    categorical leaf. A float leaf contributes its shape and dtype only. No digest in the gate covers float bytes: XLA's
    CPU float output differs between x86_64 and ARM64 by up to 1 ulp, so floats are compared in-process, both sides in
    one job, and only integer, boolean and categorical leaves are pinned (on the reference architecture, x86_64, where a
    pin remains). For a tree without float leaves (the engine state, the actions and decision masks) this covers every
    byte."""
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(jax.device_get(tree)):
        a = np.ascontiguousarray(np.asarray(leaf))
        h.update(str((a.shape, a.dtype.str)).encode())
        if not _floating(a.dtype):
            h.update(a.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ record and replay

def record(engine_tables, initial, bundle, *, policy_seed, max_steps=MAX_STEPS, compile_spec=None, progress=None):
    """Play the constructed games ``initial`` (a BattleState batch before initialisation) to the end, or to
    ``max_steps`` steps, with a uniform-random legal action for each seat at every step (numpy generator seeded with
    ``policy_seed``), encoding with ``bundle`` only to read each seat's legal request lanes. ``progress``: an optional
    callable given a short text after initialisation and every 25 steps. ``compile_spec``: the CompileSpec of the
    engine programs (initialisation and step; kept in the recording, so its replays compile the same way); the encoder
    always compiles at the default level."""
    if type(bundle) is not Bundle:
        raise ValueError('a table Bundle is required')
    compile_spec = _spec(compile_spec)
    p = _programs(engine_tables, compile_spec)
    rng = np.random.default_rng(policy_seed)
    tables = bundle.observation
    state, public = p.initialize(initial, tables=tables)
    note = progress or (lambda text: None)
    note('record: initialised')
    actions, requested = [], []
    for t in range(max_steps):
        if t % 25 == 0:
            note(f'record: step {t}')
        asked, view = p.observe(state, public, tables=tables)
        asked = np.asarray(asked)
        if not asked.any():
            break
        legal = np.asarray(view['legal_action_mask'])
        chosen = np.zeros(asked.shape, np.int32)
        for row in range(asked.shape[0]):
            for seat in range(2):
                lanes = np.flatnonzero(legal[row, seat])
                if len(lanes):
                    chosen[row, seat] = lanes[rng.integers(len(lanes))]
        engine = p.engine_actions(state, view['switch_targets'], view['move_targets'], j.asarray(chosen))
        live = ~np.asarray(state.done)
        state, public, invalid = p.advance(state, public, engine, tables=tables)
        if np.any(np.asarray(invalid) & live):
            raise ValueError('the recorded policy produced an invalid engine action')
        actions.append(np.asarray(engine, np.int32))
        requested.append(asked)
    capped = ~np.asarray(state.done)
    final_public = {name: np.asarray(getattr(public, name)) for name in ('species', 'observed_moves', 'physical_to_public')}
    return Recording(engine_tables, initial, np.stack(actions), np.stack(requested), _digest(state), final_public,
                     capped, int(policy_seed), compile_spec)


def _census(numeric):
    """Belief-token counts of an encoding under the set-posterior law: tokens of a known species (a prior lane set),
    tokens on the law's fallback (reason 2) and tokens with the conflict bit."""
    belief = numeric[:, BELIEF_TOKENS]
    known = (belief[..., 64:128] != 0).any(-1)
    reason = np.rint(belief[..., 130] * 3).astype(np.int32)
    return dict(belief_tokens_known=int(known.sum()), reason_2=int((known & (reason == 2)).sum()),
                conflict=int((known & (belief[..., 131] != 0)).sum()))


def _replay(recording, bundle, progress):
    """Yield (step, state, public, requested, view) of every recorded step replayed under ``bundle``, checking the
    replay against the recording (decision masks, valid actions, the final engine state)."""
    if type(recording) is not Recording or type(bundle) is not Bundle:
        raise ValueError('a Recording and a table Bundle are required')
    p = _programs(recording.engine_tables, recording.compile_spec)
    tables = bundle.observation
    state, public = p.initialize(recording.initial, tables=tables)
    note = progress or (lambda text: None)
    for t in range(len(recording.actions)):
        if t % 25 == 0:
            note(f'replay: step {t}')
        asked, view = p.observe(state, public, tables=tables)
        asked = np.asarray(asked)
        if not np.array_equal(asked, recording.requested[t]):
            raise ValueError(f'replay drifted from the recording at step {t}')
        yield t, state, public, asked, view
        live = ~np.asarray(state.done)
        state, public, invalid = p.advance(state, public, j.asarray(recording.actions[t]), tables=tables)
        if np.any(np.asarray(invalid) & live):
            raise ValueError(f'replay produced an invalid engine action at step {t}')
    if _digest(state) != recording.final_digest:
        raise ValueError('replay ended in another engine state than the recording')


class _Rows:
    def __init__(self):
        self.rows = {name: [] for name in OBSERVATION_FIELDS}
        self.game, self.step, self.seat = [], [], []

    def add(self, t, asked, view):
        at = np.argwhere(asked)
        if not len(at):
            return
        host = {k: (None if v is None else np.asarray(v)) for k, v in view.items()}
        for name in OBSERVATION_FIELDS:
            if host[name] is not None:
                self.rows[name].append(host[name][at[:, 0], at[:, 1]])
        self.game.append(at[:, 0]); self.step.append(np.full(len(at), t)); self.seat.append(at[:, 1])

    def finish(self, bundle, params, config, compute_dtype, note, header):
        observation = {name: np.concatenate(v) for name, v in self.rows.items() if v}
        out = Encoded(np.concatenate(self.game).astype(np.int32), np.concatenate(self.step).astype(np.int32),
                      np.concatenate(self.seat).astype(np.int32), observation,
                      header=dict(header, params=params_digest(params, config, compute_dtype)))
        out.census = _census(observation['numeric_features'])
        if bundle.calc is not None or params is not None:
            note('encode: calculator and actor rows')
            out.calc, out.outputs = _rows(observation, bundle.calc, params, config, compute_dtype)
        return _register(out)


def encode(recording, bundle, *, params=None, config=None, compute_dtype='bfloat16', progress=None):
    """Replay ``recording`` under ``bundle``: every decision state encoded for its seat; with ``bundle.calc`` the v5
    calculator features of every decision row; with ``params`` (v5 actor parameters with the calculator layer's
    weights when ``bundle.calc`` is set, never its tables: the bundle's tables are attached here) and ``config`` the
    actor's policy logits, value and value logits. ``progress``: as for ``record``."""
    if (params is None) != (config is None):
        raise ValueError('actor parameters and their configuration go together')
    made = _made_here()        # inside a job, this process must be on the job's runtime before anything is encoded
    rows = _Rows()
    for t, _, _, asked, view in _replay(recording, bundle, progress):
        rows.add(t, asked, view)
    return rows.finish(bundle, params, config, compute_dtype, progress or (lambda text: None),
                       dict(made, kind='replay', states_from=recording_digest(recording)))


def save_recording(path, recording, **identity):
    """Write a Recording's decision coordinates and actions (not its games or tables) as one npz, so that a base tree and
    a changed tree replay the SAME actions: record once, then ``load_recording`` in each tree. ``identity`` (JSON)
    is stored beside it."""
    import json
    meta = dict(identity, final_digest=recording.final_digest, policy_seed=int(recording.policy_seed),
                initial_sha256=_digest(recording.initial), compiler_options=_spec(recording.compile_spec).compiler_options(),
                recording_sha256=recording_digest(recording))
    with open(path, 'wb') as stream:
        np.savez_compressed(stream, actions=recording.actions, requested=recording.requested, capped=recording.capped,
                            **{'public/' + k: np.asarray(v) for k, v in recording.final_public.items()},
                            meta=np.frombuffer(json.dumps(meta, sort_keys=True, default=str).encode(), np.uint8))


def load_recording(path, engine_tables, initial):
    """(Recording, meta) of a ``save_recording`` file, bound to this tree's ``engine_tables`` and constructed games
    ``initial``: refuses unless ``initial`` is the recording's games. A replay that drifts from the recorded decision
    masks or final engine state refuses later (``encode``)."""
    import json
    with np.load(path, allow_pickle=False) as data:
        stored = {k: data[k] for k in data.files}
    meta = json.loads(stored['meta'].tobytes())
    if _digest(initial) != meta['initial_sha256']:
        raise Refused('the recording was not made from the games this tree builds')
    final_public = {k.split('/', 1)[1]: v for k, v in stored.items() if k.startswith('public/')}
    recording = Recording(engine_tables, initial, stored['actions'], stored['requested'], meta['final_digest'], final_public,
                          stored['capped'], int(meta['policy_seed']), CompileSpec.of(meta['compiler_options']))
    if recording_digest(recording) != meta['recording_sha256']:
        raise Refused('the recording file does not reproduce its own digest')
    return recording, meta


# ------------------------------------------------------------------------------------------------ stored states

@dataclass
class Snapshot:
    """Engine states and public tracker carries of chosen recorded steps (the whole batch of games at each step), as
    host arrays: a stored fixture an encoder-only gate reads without running the engine step. The belief fold's state
    is part of the tracker carry, so it is the recording bundle's; an encoder-only gate covers the tables the encoder
    reads, not the ones the fold reads."""
    steps: np.ndarray
    requested: np.ndarray
    states: list
    publics: list


def snapshot(recording, bundle, steps, *, progress=None):
    """The (state, public) batches of ``steps`` of ``recording`` replayed under ``bundle``."""
    wanted = sorted({int(t) for t in steps})
    if not wanted or wanted[0] < 0 or wanted[-1] >= len(recording.actions):
        raise ValueError('snapshot steps must be recorded steps')
    states, publics, asked_at = [], [], []
    for t, state, public, asked, _ in _replay(recording, bundle, progress):
        if t in wanted:
            states.append(jax.device_get(state)); publics.append(jax.device_get(public)); asked_at.append(asked)
    return Snapshot(np.asarray(wanted, np.int32), np.stack(asked_at), states, publics)


def save_snapshot(path, snap, **identity):
    """Write a Snapshot as one compressed npz: every leaf under its tree path, and ``identity`` (JSON) beside it."""
    import json
    arrays = dict(steps=snap.steps, requested=snap.requested,
                  identity=np.frombuffer(json.dumps(identity, sort_keys=True).encode(), np.uint8))
    for k, (state, public) in enumerate(zip(snap.states, snap.publics)):
        for prefix, tree in (('state', state), ('public', public)):
            for key, leaf in _flat(tree).items():
                arrays[f'{k}/{prefix}{key}'] = np.asarray(leaf)
    with open(path, 'wb') as stream:
        np.savez_compressed(stream, **arrays)


def load_snapshot(path, state_template, public_template):
    """(Snapshot, identity) of a saved npz. The templates (e.g. jax.eval_shape of the initialisation) give the tree
    structure; every stored path, shape and dtype must match them exactly."""
    import json
    with np.load(path, allow_pickle=False) as data:
        stored = {k: data[k] for k in data.files}
    identity = json.loads(stored.pop('identity').tobytes())
    steps, requested = stored.pop('steps'), stored.pop('requested')
    states, publics = [], []
    for k in range(len(steps)):
        trees = []
        for prefix, template in (('state', state_template), ('public', public_template)):
            paths, tree = jax.tree_util.tree_flatten_with_path(template)
            leaves = []
            for path, leaf in paths:
                value = stored.pop(f'{k}/{prefix}{jax.tree_util.keystr(path)}')
                if value.shape != tuple(leaf.shape) or value.dtype != np.dtype(leaf.dtype):
                    raise ValueError(f'stored {prefix} leaf {jax.tree_util.keystr(path)} differs from the template')
                leaves.append(value)
            trees.append(jax.tree.unflatten(tree, leaves))
        states.append(trees[0]); publics.append(trees[1])
    if stored:
        raise ValueError('stored snapshot has leaves the template lacks: ' + ', '.join(sorted(stored)[:3]))
    return Snapshot(steps, requested, states, publics), identity


def encode_snapshot(snap, engine_tables, bundle, *, params=None, config=None, compute_dtype='bfloat16'):
    """Encode a Snapshot's decision states under ``bundle`` (the encoder only; no engine step), with the calculator and
    actor rows as ``encode`` computes them."""
    if type(bundle) is not Bundle or (params is None) != (config is None):
        raise ValueError('a table Bundle, and actor parameters with their configuration together, are required')
    made = _made_here()
    p = _programs(engine_tables)
    rows = _Rows()
    for t, state, public, wanted in zip(snap.steps, snap.states, snap.publics, snap.requested):
        asked, view = p.observe(jax.tree.map(j.asarray, state), jax.tree.map(j.asarray, public), tables=bundle.observation)
        if not np.array_equal(np.asarray(asked), wanted):
            raise ValueError(f'stored decision mask differs at step {int(t)}')
        rows.add(int(t), np.asarray(asked), view)
    return rows.finish(bundle, params, config, compute_dtype, lambda text: None,
                       dict(made, kind='fixture', states_from=snapshot_digest(snap)))


def params_digest(params, config, compute_dtype='bfloat16'):
    """What an encoding's actor was: a digest of its parameters' structure, shapes and dtypes (and the bytes of any
    integer leaf; _digest covers no float bytes), its configuration and its precision ('' without an actor). Both
    encodings of a comparison come from one job; their actors' float values are compared through the actor outputs."""
    if params is None:
        return ''
    return hashlib.sha256((_digest(params) + repr(config) + compute_dtype).encode()).hexdigest()


def recording_digest(recording):
    """A digest of a recording's decision coordinates and actions: the constructed games, the actions and decision
    masks of every step, the final engine state, the policy seed and the normalised CompileSpec of its engine programs
    (so a stored recording whose compile options were changed no longer reproduces its digest)."""
    return hashlib.sha256('|'.join((_digest(recording.initial), _digest((recording.actions, recording.requested,
                                                                         recording.capped)),
                                    recording.final_digest, str(recording.policy_seed),
                                    'compile_spec=' + repr(_spec(recording.compile_spec).options))).encode()).hexdigest()


def snapshot_digest(snap):
    """A digest of a stored fixture's states (steps, decision masks, engine states and tracker carries), every byte of
    them: these are arrays READ from the fixture file, the same bytes on every machine, not output computed here (the
    tracker carries hold float beliefs, which _digest would skip)."""
    h = hashlib.sha256()
    for leaf in jax.tree.leaves((snap.steps, snap.requested, snap.states, snap.publics)):
        a = np.ascontiguousarray(np.asarray(leaf))
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_encoded(path, encoded):
    """Write an Encoded as one npz, so two source trees can be compared INSIDE ONE JOB: encode under each tree in its
    own process of the job, save, then ``compare(load_encoded(a), load_encoded(b), profile='complete')``. The header
    carries the job's nonce and runtime fingerprint (an encoding made outside a job records none, and cannot be
    compared). This process must be in the encoding's job, on the job's runtime (``current_job``): an encoding of
    another job, or one made outside the job this process is in, refuses."""
    job = current_job()
    if (encoded.header or {}).get('job') != job:
        raise Refused("the encoding's job is not this process's job (a process writes only what it made in its own "
                      'job)')
    arrays = dict(game=encoded.game, step=encoded.step, seat=encoded.seat,
                  census=np.frombuffer(json.dumps(encoded.census, sort_keys=True).encode(), np.uint8),
                  header=np.frombuffer(json.dumps(encoded.header, sort_keys=True).encode(), np.uint8))
    for prefix, group in (('observation', encoded.observation), ('calc', encoded.calc), ('outputs', encoded.outputs)):
        for name, value in (group or {}).items():
            arrays[f'{prefix}/{name}'] = np.asarray(value)
    with open(path, 'wb') as stream:
        np.savez_compressed(stream, **arrays)


def load_encoded(path):
    """The Encoded a ``save_encoded`` file holds. Absent fields stay absent (``validate`` decides what is required);
    a file without decision coordinates, or with an unknown group, refuses."""
    import json
    with np.load(path, allow_pickle=False) as data:
        stored = {k: data[k] for k in data.files}
    missing = [k for k in ('game', 'step', 'seat') if k not in stored]
    if missing:
        raise Refused(f'{path}: no decision coordinates ({", ".join(missing)} absent)')
    groups = {}
    for key in [k for k in stored if '/' in k]:
        prefix, name = key.split('/', 1)
        if prefix not in ('observation', 'calc', 'outputs'):
            raise Refused(f'{path}: unknown group {prefix}')
        groups.setdefault(prefix, {})[name] = stored[key]
    text = lambda k: json.loads(stored[k].tobytes()) if k in stored else {}
    return Encoded(stored['game'], stored['step'], stored['seat'], groups.get('observation', {}), groups.get('calc'),
                   groups.get('outputs'), text('census'), text('header'))


def discrete_digest(encoded):
    """sha256 over an encoding's states and, in a fixed order, every field's name, shape and dtype and the bytes of its
    integer, boolean and categorical fields (categorical ids, token types, attention and legal masks, targets, error
    bits, the calculator's index and mask fields). Float fields (numeric features, the calculator's float16 features, the
    actor's outputs) contribute their name, shape and dtype only: their bytes are compared in-process, both sides in one
    job, never through a digest carried across runs. The pinned value names its reference architecture (x86_64)."""
    h = hashlib.sha256()
    for name in ('game', 'step', 'seat'):
        h.update(np.ascontiguousarray(getattr(encoded, name)).tobytes())
    groups = [encoded.observation] + [g for g in (encoded.calc, encoded.outputs) if g is not None]
    for group in groups:
        for name in sorted(group):
            a = np.ascontiguousarray(group[name])
            h.update(f'{name}{a.shape}{a.dtype.str}'.encode())
            if not _floating(a.dtype):
                h.update(a.tobytes())
    return h.hexdigest()


def _flat(tree):
    return {jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}


_ROW_PROGRAMS = {}


def _row_program(config, compute_dtype, with_calc, with_model):
    key = (id(config), compute_dtype, with_calc, with_model)
    if key in _ROW_PROGRAMS and _ROW_PROGRAMS[key][0] is config:
        return _ROW_PROGRAMS[key][1]
    from pokezero import damage_calc as dc, v5_calc_model as layer
    from . import v5_model

    def run(inputs, params, calc_tables):
        features = None
        if with_calc:
            size = config.category_vocab_size if config is not None else None
            cats, numeric = inputs['categorical_ids'][:, 0], inputs['numeric_features'][:, 0]
            if size is not None:
                cats = j.clip(cats, 0, size - 1)
            numeric = j.where(j.isfinite(numeric), numeric, 0)
            features = layer.features_of(cats, numeric, calc_tables, dc.JaxOps())
        outputs = None
        if with_model:
            full = dict(params)
            if with_calc:
                full.update({layer.TABLE_PREFIX + k: v for k, v in calc_tables.items()})
            o = v5_model.forward(full, inputs, config, compute_dtype=compute_dtype, calc_features=features)
            outputs = dict(policy_logits=o.policy_logits, value=o.value, value_logits=o.value_logits)
        return features, outputs
    _ROW_PROGRAMS[key] = (config, jax.jit(run))
    return _ROW_PROGRAMS[key][1]


def _rows(observation, calc_tables, params, config, compute_dtype):
    with_calc, with_model = calc_tables is not None, params is not None
    if with_model and with_calc and not any(k.startswith('v5_calc.blocks.') for k in params):
        raise ValueError('calculator tables with an actor need the actor\'s calculator layer weights')
    if any(k.startswith('v5_calc_table.') for k in (params or {})):
        raise ValueError('actor parameters must not carry calculator tables; the bundle supplies them')
    program = _row_program(config, compute_dtype, with_calc, with_model)
    n = len(observation['categorical_ids'])
    calc_parts, output_parts = [], []
    device_tables = None if calc_tables is None else {k: j.asarray(np.ascontiguousarray(v)) for k, v in calc_tables.items()}
    device_params = None if params is None else {k: j.asarray(v) for k, v in params.items()}
    for start in range(0, n, ROWS):
        index = np.arange(start, start + ROWS)
        index = np.where(index < n, index, start)
        inputs = dict(numeric_features=j.asarray(observation['numeric_features'][index][:, None]),
                      categorical_ids=j.asarray(observation['categorical_ids'][index][:, None]),
                      token_type_ids=j.asarray(observation['token_type_ids'][index][:, None]),
                      attention_mask=j.asarray(observation['attention_mask'][index][:, None]),
                      history_mask=j.ones((ROWS, 1), bool))
        features, outputs = jax.device_get(program(inputs, device_params, device_tables))
        keep = min(ROWS, n - start)
        if features is not None:
            calc_parts.append({k: np.asarray(v)[:keep] for k, v in _flat(features).items()})
        if outputs is not None:
            output_parts.append({k: np.asarray(v)[:keep] for k, v in outputs.items() if v is not None})
    join = lambda parts: None if not parts else {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return join(calc_parts), join(output_parts)


def gate(recording, bundle_a, bundle_b, *, profile, params=None, config=None, compute_dtype='bfloat16', examples=5):
    """Encode ``recording`` under both bundles in this tree and compare them byte for byte, in this process
    (``compare_in_process``)."""
    a = encode(recording, bundle_a, params=params, config=config, compute_dtype=compute_dtype)
    b = encode(recording, bundle_b, params=params, config=config, compute_dtype=compute_dtype)
    return compare_in_process(a, b, profile=profile, examples=examples)


# ------------------------------------------------------------------------------------------------ comparison

# Comparison profiles: what an encoding must carry before two of them are compared at all. Each channel's fields, dtypes
# and per-state shapes are fixed; a missing, extra, empty or misshapen field, a row count other than the state count,
# zero states, decision coordinates that are not distinct (step, game, seat) triples in order, or headers that do not
# name the same states and actor parameters refuse the comparison (Refused) instead of reporting on less.
# - 'complete': the encoder's model inputs, the v5 calculator features and the actor's three outputs. The command line
#   (table_gate_world compare) and every base-versus-head comparison use it.
# - 'encoder-only': the encoder's model inputs only, and nothing else may be present; for the in-tree replay checks that
#   do not run the calculator and the actor.
OBSERVATION_SCHEMA = dict(
    numeric_features=('float32', (29, 132)), categorical_ids=('int32', (29, 41)), token_type_ids=('int32', (29,)),
    attention_mask=('bool', (29,)), legal_action_mask=('bool', (9,)), switch_targets=('int32', (5,)),
    move_targets=('int32', (4,)), error=('int32', ()))
CALC_SCHEMA = {
    "['cell_mine']": ('bool', (6, 4, 6)), "['cell_theirs']": ('bool', (6, 10, 6)), "['field']": ('float16', (7,)),
    "['index']['action_move']": ('int32', (4,)), "['index']['action_ok']": ('bool', (4,)),
    "['index']['has_opp_active']": ('bool', ()), "['index']['has_own_active']": ('bool', ()),
    "['index']['opp_active']": ('int32', ()), "['index']['own_active']": ('int32', ()),
    "['index']['switch_ok']": ('bool', (5,)), "['index']['switch_own']": ('int32', (5,)),
    "['mine']": ('float16', (6, 4, 6, 44)), "['mon']": ('float16', (12, 17)), "['mon_present']": ('bool', (12,)),
    "['move_desc']": ('float16', (12, 10, 7)), "['pair']": ('float16', (6, 6, 9)), "['pair_present']": ('bool', (6, 6)),
    "['theirs']": ('float16', (6, 10, 6, 48))}
OUTPUT_SCHEMA = dict(policy_logits=('float32', (9,)), value=('float32', ()), value_logits=('float32', (101,)))
HEADER_FIELDS = ('kind', 'states_from', 'params')
PROFILES = {
    'complete': dict(observation=OBSERVATION_SCHEMA, calc=CALC_SCHEMA, outputs=OUTPUT_SCHEMA, header=HEADER_FIELDS),
    'encoder-only': dict(observation=OBSERVATION_SCHEMA, calc=None, outputs=None, header=('kind', 'states_from')),
}


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize]) if a.dtype.kind != 'b' \
        else a.view(np.uint8)


def _compare_arrays(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise Refused(f'{what}: shape or dtype differs ({a.shape} {a.dtype} vs {b.shape} {b.dtype})')
    x, y = np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)
    unequal = _bits(a) != _bits(b)
    return x.size, int(np.count_nonzero(x != y)), unequal


def _check_group(group, schema, n, what, side):
    if schema is None:
        if group:
            raise Refused(f'{side}: the profile takes no {what} channel, but it is present')
        return
    if not group:
        raise Refused(f'{side}: the {what} channel is missing')
    missing = sorted(set(schema) - set(group))
    extra = sorted(set(group) - set(schema))
    if missing:
        raise Refused(f'{side}: missing {what} field(s): ' + ', '.join(missing))
    if extra:
        raise Refused(f'{side}: unexpected {what} field(s): ' + ', '.join(extra))
    for name, (dtype, trailing) in schema.items():
        value = group[name]
        if value is None:
            raise Refused(f'{side}: missing {what} field(s): {name}')
        value = np.asarray(value)
        if value.ndim == 0 or value.shape[0] != n:
            raise Refused(f'{side}: {what} field {name} has {value.shape[0] if value.ndim else 0} rows for {n} states')
        if value.shape[1:] != tuple(trailing) or value.dtype != np.dtype(dtype):
            raise Refused(f'{side}: {what} field {name} is {value.dtype}{list(value.shape[1:])}, '
                          f'the profile requires {dtype}{list(trailing)}')
        if value.size == 0:
            raise Refused(f'{side}: {what} field {name} is empty')


def validate(encoded, profile, side='encoding'):
    """Refuse an encoding the profile does not admit (see PROFILES); returns its state count."""
    if profile not in PROFILES:
        raise Refused(f'unknown comparison profile {profile!r}')
    spec = PROFILES[profile]
    coords = []
    for name in ('game', 'step', 'seat'):
        value = getattr(encoded, name, None)
        value = None if value is None else np.asarray(value)
        if value is None or value.ndim != 1 or value.dtype.kind not in 'iu':
            raise Refused(f'{side}: malformed decision coordinates ({name} must be a 1-D integer array)')
        coords.append(value.astype(np.int64))
    game, step, seat = coords
    n = len(game)
    if not (len(step) == len(seat) == n):
        raise Refused(f'{side}: malformed decision coordinates (game, step and seat lengths differ)')
    if n == 0:
        raise Refused(f'{side}: zero decision states; a comparison of nothing is not a measurement')
    if (game < 0).any() or (step < 0).any() or not np.isin(seat, (0, 1)).all():
        raise Refused(f'{side}: malformed decision coordinates (negative game or step, or a seat other than 0 and 1)')
    keys = list(zip(step.tolist(), game.tolist(), seat.tolist()))
    if any(k1 >= k2 for k1, k2 in zip(keys, keys[1:])):
        raise Refused(f'{side}: duplicate or out-of-order decision coordinates (distinct (step, game, seat) in order required)')
    header = getattr(encoded, 'header', None) or {}
    for name in spec['header']:
        if not isinstance(header.get(name), str) or not header.get(name):
            raise Refused(f'{side}: the header does not name its {name}')
    _check_group(encoded.observation, spec['observation'], n, 'observation', side)
    _check_group(encoded.calc, spec['calc'], n, 'calculator', side)
    _check_group(encoded.outputs, spec['outputs'], n, 'actor output', side)
    return n


def compare(a, b, *, profile, examples=5):
    """Byte-for-byte comparison of two encodings of the same decision states under the same actor parameters
    (``Report``), after both are admitted by ``profile`` (``validate``) and only when both were made inside ONE job:
    both carry a job nonce, the nonces are equal and the runtime fingerprints are equal (``same_job``). Refuses
    otherwise, with no override: an encoding without a nonce cannot be compared. Encodings read from files (the
    command line, base against head) are compared only here."""
    validate(a, profile, 'base'); validate(b, profile, 'head')
    same_job(a, b)
    return _measure(a, b, profile, examples)


def compare_in_process(a, b, *, profile, examples=5):
    """``compare`` for two encodings THIS process computed (encode, encode_snapshot; e.g. bundle A against bundle B, or
    the gate's rows against a direct oracle): one process is one device, one runtime and one set of libraries, so no
    job identity is needed. Only the exact objects the encoder returned are admitted (``computed_here``): an encoding
    read from a file, a copy, a pickle round-trip or a hand-built one refuses. If either carries a job, both carry the
    same one. Not a verdict: the controls use it, and nothing on the job-bound path (``compare``, ``self_comparison``,
    ``verdict``, ``check_receipt``, the command line) calls it."""
    for side, e in (('base', a), ('head', b)):
        if not computed_here(e):
            raise Refused(f'{side}: not computed in this process; an encoding read from a file is compared only by '
                          'compare, inside its job')
    validate(a, profile, 'base'); validate(b, profile, 'head')
    if a.header.get('job') != b.header.get('job'):
        raise Refused('the two in-process encodings name different jobs')
    return _measure(a, b, profile, examples)


def _measure(a, b, profile, examples):
    if not (np.array_equal(a.game, b.game) and np.array_equal(a.step, b.step) and np.array_equal(a.seat, b.seat)):
        raise Refused('the encodings are not of the same decision states')
    for name in PROFILES[profile]['header']:
        if a.header[name] != b.header[name]:
            raise Refused(f'the encodings differ in their header {name} ({a.header[name]} vs {b.header[name]}): '
                          'not the same states and actor parameters')
    spec = PROFILES[profile]
    groups = {name: {f: (a.observation[f], b.observation[f]) for f in fields} for name, fields in CHANNELS.items()}
    if spec['calc'] is not None:
        groups['calc_features'] = {k: (a.calc[k], b.calc[k]) for k in sorted(spec['calc'])}
    if spec['outputs'] is not None:
        for name in OUTPUT_FIELDS:
            groups[name] = {name: (a.outputs[name], b.outputs[name])}
    channels, differences = {}, []
    for channel, fields in groups.items():
        total = differing = 0
        states = np.zeros(a.states, bool)
        for name, (x, y) in fields.items():
            size, count, unequal = _compare_arrays(x, y, name)
            total += size; differing += count
            if count:
                states |= unequal.reshape(len(unequal), -1).any(-1)
                for position in np.argwhere(unequal)[:max(0, examples - sum(d['channel'] == channel for d in differences))]:
                    n = int(position[0])
                    differences.append(dict(channel=channel, field=name, state=n, game=int(a.game[n]),
                                            step=int(a.step[n]), seat=int(a.seat[n]),
                                            position=[int(v) for v in position[1:]],
                                            a=np.asarray(x)[tuple(position)].item(), b=np.asarray(y)[tuple(position)].item()))
        channels[channel] = dict(bytes=int(total), differing_bytes=int(differing), differing_states=int(states.sum()))
    return Report(a.states, channels, differences, dict(a=a.census, b=b.census), profile)


# ------------------------------------------------------------------------------------------------ self-comparison and verdict

SELF_COMPARISON_SCHEMA = 'pokezero.table_gate.self_comparison.v1'
VERDICT_SCHEMA = 'pokezero.table_gate.verdict.v1'


def _record_digest(record):
    """sha256 of a record's canonical JSON, its own ``sha256`` field excluded."""
    body = {k: v for k, v in record.items() if k != 'sha256'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def self_comparison(first, second, *, examples=5):
    """The stored self-comparison of one job: two encodings of the SAME tree (the head tree's replay run twice), each
    made in its own process of the job, compared under the 'complete' profile (``compare``, so both carry the job).
    Refuses two encodings from one process. Returns the record to store in the run directory: the job (nonce and
    fingerprint), identical, states, bytes compared and differing bytes, the states and actor parameters it is of, the
    two processes, the comparison report and the record's digest (``sha256``)."""
    report = compare(first, second, profile='complete', examples=examples)
    processes = [e.header.get('process') for e in (first, second)]
    if not all(isinstance(p, str) and p for p in processes) or processes[0] == processes[1]:
        raise Refused('a self-comparison is of two runs in separate processes; these encodings do not name two')
    record = _canonical(dict(schema=SELF_COMPARISON_SCHEMA, job=check_job(first.header.get('job'), 'first'),
                             identical=report.identical,
                             states=report.states, bytes_compared=report.bytes_compared,
                             differing_bytes=report.differing_bytes, kind=first.header['kind'],
                             states_from=first.header['states_from'], params=first.header['params'], processes=processes,
                             report=report.summary()))
    record['sha256'] = _record_digest(record)
    return record


def save_self_comparison(path, record):
    """Write a self-comparison record (exclusively: an existing file refuses)."""
    with open(path, 'x') as stream:
        stream.write(json.dumps(record, indent=1, sort_keys=True) + '\n')


def load_self_comparison(path):
    """A stored self-comparison; refuses a missing file, another schema, or a record that does not reproduce its own
    digest."""
    try:
        record = json.loads(open(path).read())
    except FileNotFoundError:
        raise Refused(f'no stored self-comparison at {path}: the verdict requires one from the same job') from None
    except ValueError:
        raise Refused(f'{path}: the stored self-comparison is not JSON') from None
    if not isinstance(record, dict) or record.get('schema') != SELF_COMPARISON_SCHEMA:
        raise Refused(f'{path}: not a stored self-comparison')
    if record.get('sha256') != _record_digest(record):
        raise Refused(f'{path}: the stored self-comparison does not reproduce its own digest')
    return record


def admit_self_comparison(record, head):
    """Refuse unless ``record`` is a stored self-comparison from the head encoding's job (same nonce, same fingerprint),
    of the same states and actor parameters, of two separate processes, and bit-identical over a nonempty comparison.
    Returns the job."""
    if record is None:
        raise Refused('no stored self-comparison: the base-against-head verdict requires one, from the same job, '
                      'bit-identical')
    if not isinstance(record, dict) or record.get('schema') != SELF_COMPARISON_SCHEMA or \
            record.get('sha256') != _record_digest(record):
        raise Refused('not a stored self-comparison (schema or digest)')
    job = check_job(record.get('job'), 'the self-comparison')
    head_job = check_job((head.header or {}).get('job'), 'head')
    if job['nonce'] != head_job['nonce'] or job['fingerprint'] != head_job['fingerprint']:
        raise Refused('the self-comparison is from another job than the encodings (nonce or fingerprint differs)')
    for name in ('kind', 'states_from', 'params'):
        if record.get(name) != head.header.get(name):
            raise Refused(f'the self-comparison is not of the head\'s states and actor parameters ({name} differs)')
    processes = record.get('processes')
    if not isinstance(processes, list) or len(processes) != 2 or len(set(map(str, processes))) != 2:
        raise Refused('the self-comparison is not of two separate processes')
    if not (record.get('identical') is True and record.get('differing_bytes') == 0
            and isinstance(record.get('bytes_compared'), int) and record['bytes_compared'] > 0):
        raise Refused(f"the self-comparison is not bit-identical ({record.get('differing_bytes')} of "
                      f"{record.get('bytes_compared')} bytes differ): the job cannot tell a change from its own noise")
    if record.get('states') != head.states:
        raise Refused('the self-comparison compared another number of states than the head has')
    return job


def verdict(base, head, self_comparison_record, *, examples=5):
    """The base-against-head verdict (the full gate's test and the ``verdict`` command): REQUIRES the stored
    self-comparison of the same job, bit-identical (``admit_self_comparison``), then compares base and head inside that
    job (``compare``, 'complete' profile). A missing or non-identical self-comparison refuses: never a pass.
    Returns (Report, receipt): the receipt records the verdict, the job's nonce and fingerprint, the self-comparison's
    digest and the report, so that it can be checked against its encodings afterwards (``check_receipt``)."""
    job = admit_self_comparison(self_comparison_record, head)
    report = compare(base, head, profile='complete', examples=examples)
    sc = self_comparison_record or {}
    receipt = _canonical(dict(
        schema=VERDICT_SCHEMA, verdict='identical' if report.identical else 'differs', job=job,
        self_comparison={k: sc.get(k) for k in ('sha256', 'identical', 'states', 'bytes_compared', 'differing_bytes')},
        states=report.states, bytes_compared=report.bytes_compared, differing_bytes=report.differing_bytes,
        report=report.summary()))
    return report, receipt


def check_receipt(receipt, base, head, self_comparison_record):
    """Check a verdict's receipt afterwards against the encodings and the stored self-comparison it names: the receipt's
    nonce and fingerprint must be those both encodings and the self-comparison carry, its self-comparison digest that
    record's, and the verdict, recomputed from them (inside their one job), equal to it. Refuses otherwise."""
    if not isinstance(receipt, dict) or receipt.get('schema') != VERDICT_SCHEMA:
        raise Refused('not a verdict receipt')
    job = check_job(receipt.get('job'), 'the receipt')
    for side, e in (('base', base), ('head', head)):
        if check_job((e.header or {}).get('job'), side) != job:
            raise Refused(f'the receipt names another job than the {side} encoding')
    if (receipt.get('self_comparison') or {}).get('sha256') != (self_comparison_record or {}).get('sha256'):
        raise Refused("the receipt's self-comparison digest is not the stored self-comparison's")
    _, again = verdict(base, head, self_comparison_record)
    text = lambda value: json.dumps(value, sort_keys=True, default=str)     # NaN as text, so it equals itself
    if text(receipt) != text(again):
        differ = sorted(k for k in set(receipt) | set(again) if text(receipt.get(k)) != text(again.get(k)))
        raise Refused('the receipt does not match its encodings and self-comparison: ' + ', '.join(differ))
    return job
