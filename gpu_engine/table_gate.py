"""Byte-identity gate for the tables the encoder, the belief and the calculator read.

A change that rebuilds those tables (a new layout, a version axis, a lane map) must leave every model input of an
existing game exactly as it was. This module checks that on recorded decision states, on CPU:

- ``record`` plays a batch of games on the device engine with a seeded uniform-random legal policy for both seats and
  keeps the engine actions and the decision mask of every step. The recording is a pure function of the constructed
  games, the policy seed and the source; it stores actions, not encodings, so it carries no table.
- ``encode`` replays a recording under one table ``Bundle``: the public trackers (belief fold included) are rebuilt
  from the bundle's belief tables, and every decision is encoded for its seat. With calculator tables it computes the
  v5 calculator features of every decision row, and with model parameters it runs the v5 actor forward on them.
- ``_byte_diff`` (and ``_bundle_diff``, which encodes both bundles in one process) admits two encodings under a named
  comparison profile (``PROFILES``; it refuses an incomplete or malformed comparison instead of reporting on less) and
  compares them byte for byte per channel: categorical ids, numeric features, the remaining encoder outputs (token types, attention,
  legal mask, targets, error bits), calculator features, policy logits, value and value logits. The report gives states
  compared, bytes compared and differing bytes per channel, and the first differences located by game, step, seat and
  position. A zero-difference report is evidence about the compared states and the branches they activate only.
- ``save_recording``/``load_recording`` carry one recording's decision coordinates and actions between a base tree and
  a changed tree, so the full gate compares base against head on a common recording (PROVISIONAL until its first clean
  run; see docs/table_gate.md).
- Both diffs are private and admission-free: they bind nothing, so neither is a gate verdict. Computed floats of two
  trees are compared only through ``table_gate_job.verdict``, inside one supervised job whose manifest binds the files
  (docs/table_gate.md, "Computed floats: compared only within one job").

The engine itself never reads these tables, so a replay reproduces the recorded games exactly whatever the bundle;
``encode`` checks this (decision masks and the final engine state) and refuses a replay that drifts.
The bundle's tables are arguments of the compiled programs, so bundles of equal shapes share one compilation.
Nothing here is imported by a training, collection or serving path.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass, field
import hashlib
from types import MappingProxyType
import weakref
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from . import benchmark_device_selfplay as sampling
from . import engine_device_observation as encoder
from . import engine_device_trackers as trackers
from . import transition
from .state import BattleState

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
    digest of the actor parameters and configuration, empty without an actor), which ``compare`` requires equal."""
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


from .table_gate_job import Refused  # noqa: E402,F401 - one refusal class for the gate (table_gate_job owns it)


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


def _is_snapshot_tuple(tree):
    """True iff ``tree`` is the 4-tuple ``(steps, requested, states, publics)`` passed by ``discrete_snapshot_digest``."""
    return (type(tree) is tuple and len(tree) == 4
            and isinstance(tree[0], (np.ndarray, jax.Array))
            and isinstance(tree[1], (np.ndarray, jax.Array))
            and any(type(tree[2]) is t for t in (list, tuple))
            and any(type(tree[3]) is t for t in (list, tuple))
            and len(tree[2]) == len(tree[3]) == len(tree[0]))


def _root_prefix_for(tree):
    """Exact root prefix ('state' or 'public') for known engine/tracker root types, else None."""
    if type(tree) is BattleState:
        return 'state'
    if type(tree) is trackers.Trackers:
        return 'public'
    return None


def _resolve_added_leaf_path(path, registry, root_prefix=None):
    """Match a JAX pytree leaf path against ``registry`` by FULL path from the tree root only, never by the last
    component. Returns the registered full path (e.g. ``'state.queued_switch_target'``) or ``None``."""
    if not path:
        return None
    rel = jax.tree_util.keystr(path)
    if not rel.startswith('.'):
        return None
    if root_prefix is not None:
        candidate = f'{root_prefix}{rel}'
        return candidate if candidate in registry else None
    matches = tuple(f'{prefix}{rel}' for prefix in _ADDED_LEAF_PREFIXES if f'{prefix}{rel}' in registry)
    if not matches:
        return None
    if len(matches) > 1:
        raise Refused(f'ambiguous added leaf path {rel!r} across prefixes {matches}')
    return matches[0]


def _iter_digest_leaves(tree, registry):
    """Yield ``(added_leaf_key, array, expected_batch)`` for every leaf of ``tree`` in JAX pytree order.
    ``added_leaf_key`` is ``(step_idx, full_leaf_path)`` when the leaf's FULL path matches ``registry``, else ``None``.
    When a state/public tree contains registered extension leaves, ``expected_batch`` enforces a positive, consistent
    leading batch dimension across the surrounding state/snapshot."""
    host = jax.device_get(tree)
    if _is_snapshot_tuple(host):
        steps, requested, states, publics = host
        req_arr = np.ascontiguousarray(np.asarray(requested))
        snap_batch = int(req_arr.shape[1]) if req_arr.ndim >= 2 else None
        for part in (steps, requested):
            for leaf in jax.tree.leaves(part):
                yield None, np.ascontiguousarray(np.asarray(leaf)), None
        for prefix, group in (('state', states), ('public', publics)):
            for step_idx, item in enumerate(group):
                leaves = [(path, np.ascontiguousarray(np.asarray(leaf)))
                          for path, leaf in jax.tree_util.tree_leaves_with_path(item)]
                keys = [_resolve_added_leaf_path(path, registry, root_prefix=prefix) for path, _ in leaves]
                expected_batch = _item_expected_batch(leaves, keys, snap_batch)
                for (_, a), leaf_path in zip(leaves, keys):
                    key = None if leaf_path is None else (step_idx, leaf_path)
                    yield key, a, expected_batch
        return
    root_prefix = _root_prefix_for(host)
    leaves = [(path, np.ascontiguousarray(np.asarray(leaf)))
              for path, leaf in jax.tree_util.tree_leaves_with_path(host)]
    keys = [_resolve_added_leaf_path(path, registry, root_prefix=root_prefix) for path, _ in leaves]
    expected_batch = _item_expected_batch(leaves, keys, None)
    for (_, a), leaf_path in zip(leaves, keys):
        key = None if leaf_path is None else (None, leaf_path)
        yield key, a, expected_batch


def _item_expected_batch(leaves, keys, snap_batch):
    """Determine the required positive batch dimension for extension leaves in one state/public tree, refusing empty
    or inconsistent batch dimensions across the tree and surrounding snapshot."""
    if not any(k is not None for k in keys):
        return None
    batches = set()
    if snap_batch is not None:
        if snap_batch <= 0:
            raise Refused(f'snapshot batch dimension must be positive, got {snap_batch}')
        batches.add(snap_batch)
    for (_, a), k in zip(leaves, keys):
        if k is None and a.ndim >= 1:
            if a.shape[0] <= 0:
                raise Refused(f'state/public leaf batch dimension must be positive, got shape {a.shape}')
            batches.add(int(a.shape[0]))
    if len(batches) > 1:
        raise Refused(f'inconsistent batch dimensions {sorted(batches)} in tree containing extension leaves')
    if batches:
        return next(iter(batches))
    # Tree contains only extension leaves (no legacy leaves and no snapshot header batch): require positive, mutual agreement.
    for (_, a), k in zip(leaves, keys):
        if k is not None:
            if a.ndim < 1 or a.shape[0] <= 0:
                raise Refused(f'extension leaf {k}: batch dimension must be positive, got shape {a.shape}')
            return int(a.shape[0])
    return None


def _hash_added_leaf(h, key, a, *, include_float_bytes):
    """Append a non-neutral registered extension leaf to ``h``, bound to its domain-separated full path (and step
    index inside a snapshot), shape, dtype and byte count so values can never move between extension leaves or collide
    with the legacy stream."""
    step_idx, leaf_path = key
    step_part = '' if step_idx is None else str(step_idx)
    header = f'added_leaf\x00{step_part}\x00{leaf_path}\x00{a.shape!r}\x00{a.dtype.str}\x00{a.nbytes}\x00'.encode('utf-8')
    h.update(f'ext:{len(header)}:'.encode('ascii'))
    h.update(header)
    if include_float_bytes or not _floating(a.dtype):
        h.update(a.tobytes())


def _digest(tree):
    """sha256 over a pytree's leaves in order: each leaf's shape and dtype, and the bytes of every integer, boolean and
    categorical leaf. A float leaf contributes its shape and dtype only. No digest in the gate covers float bytes: XLA's
    CPU float output differs between x86_64 and ARM64 by up to 1 ulp, so floats are compared in-process, both sides in
    one job, and only integer, boolean and categorical leaves are pinned (on the reference architecture, x86_64, where a
    pin remains). For a tree without float leaves (the engine state, the actions and decision masks) this covers every
    byte.

    Neutral-filled leaves registered in ``ADDED_LEAVES`` (matched by exact FULL path, positive consistent batch size,
    exact shape suffix, exact dtype and fill value at every element) are omitted so the legacy stream and stored
    digests remain unchanged for genuinely inactive extension fields; any non-neutral value on a valid registered
    extension leaf is hashed with a domain-separated full-path header so values can never move between extension
    leaves. An extension leaf with a wrong dtype, wrong shape suffix, or empty/inconsistent batch dimension refuses."""
    registry = validate_added_leaves(ADDED_LEAVES)
    h = hashlib.sha256()
    for key, a, expected_batch in _iter_digest_leaves(tree, registry):
        if key is not None:
            if _is_neutral_added_leaf(key[1], a, registry, expected_batch=expected_batch):
                continue
            _hash_added_leaf(h, key, a, include_float_bytes=False)
            continue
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
        return out


def encode(recording, bundle, *, params=None, config=None, compute_dtype='bfloat16', progress=None):
    """Replay ``recording`` under ``bundle``: every decision state encoded for its seat; with ``bundle.calc`` the v5
    calculator features of every decision row; with ``params`` (v5 actor parameters with the calculator layer's
    weights when ``bundle.calc`` is set, never its tables: the bundle's tables are attached here) and ``config`` the
    actor's policy logits, value and value logits. ``progress``: as for ``record``."""
    if (params is None) != (config is None):
        raise ValueError('actor parameters and their configuration go together')
    rows = _Rows()
    for t, _, _, asked, view in _replay(recording, bundle, progress):
        rows.add(t, asked, view)
    return rows.finish(bundle, params, config, compute_dtype, progress or (lambda text: None),
                       dict(kind='replay', states_from=recording_digest(recording)))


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
    reads, not the ones the fold reads.

    ``historical_fills`` (Gen 3 batch W24) names the registered leaves a historical load filled (sorted; empty for a
    current-layout load or a recorded snapshot). save_snapshot refuses a snapshot whose fills include state.last_item
    (refuse_last_item_fill), so a fill is never restamped as the current layout. The filled last_item arrays are also
    registered by object identity (_FILLED_LAST_ITEM), so a Snapshot rebuilt from a filled load's parts (or by
    dataclasses.replace) carries the mark again here. A COPY of the leaf array is a new object and is not marked."""
    steps: np.ndarray
    requested: np.ndarray
    states: list
    publics: list
    historical_fills: tuple = ()

    def __post_init__(self):
        if 'state.last_item' not in tuple(self.historical_fills) and _carries_filled_last_item(self.states):
            self.historical_fills = tuple(sorted(set(self.historical_fills) | {'state.last_item'}))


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
    """Write a Snapshot as one compressed npz: every leaf under its tree path, and ``identity`` (JSON) beside it.
    Validates that every step carries the complete current registered extension-leaf set matching its declared shapes,
    dtypes and positive consistent batch dimensions before stamping ``snapshot_schema`` with
    ``CURRENT_SNAPSHOT_SCHEMA`` (refuses a caller-supplied non-current or malformed ``snapshot_schema``)."""
    import json
    refuse_last_item_fill(snap, what='save_snapshot')
    registry = validate_added_leaves(ADDED_LEAVES)
    schemas = validate_snapshot_schemas(SNAPSHOT_SCHEMAS, registry)
    current_schema = validate_snapshot_schema(schemas[CURRENT_SNAPSHOT_SCHEMA])
    if current_schema.omitted_leaves:
        raise Refused(
            f'save_snapshot: CURRENT_SNAPSHOT_SCHEMA {CURRENT_SNAPSHOT_SCHEMA!r} must not omit leaves')
    if 'snapshot_schema' in identity:
        chosen = identity['snapshot_schema']
        if type(chosen) is not str or chosen != CURRENT_SNAPSHOT_SCHEMA or chosen not in schemas:
            raise Refused(f'save_snapshot: snapshot_schema must be {CURRENT_SNAPSHOT_SCHEMA!r}, got {chosen!r}')
    else:
        identity = dict(identity, snapshot_schema=CURRENT_SNAPSHOT_SCHEMA)
    steps_arr = np.asarray(snap.steps)
    req_arr = np.asarray(snap.requested)
    if steps_arr.ndim != 1 or len(steps_arr) <= 0:
        raise Refused(f'save_snapshot: steps must be a non-empty 1-D array, got shape {steps_arr.shape}')
    if len(snap.states) != len(steps_arr) or len(snap.publics) != len(steps_arr):
        raise Refused(
            f'save_snapshot: states ({len(snap.states)}) and publics ({len(snap.publics)}) must match '
            f'{len(steps_arr)} step(s)')
    if req_arr.ndim < 2 or req_arr.shape[0] != len(steps_arr):
        raise Refused(
            f'save_snapshot: requested shape {req_arr.shape} disagrees with {len(steps_arr)} step(s)')
    snap_batch = int(req_arr.shape[1])
    if snap_batch <= 0:
        raise Refused(f'save_snapshot: snapshot batch dimension must be positive, got {snap_batch}')
    all_registered = frozenset(registry)
    expected_present_ext = all_registered - frozenset(current_schema.omitted_leaves)
    arrays = dict(steps=snap.steps, requested=snap.requested,
                  identity=np.frombuffer(json.dumps(identity, sort_keys=True).encode(), np.uint8))
    for k, (state, public) in enumerate(zip(snap.states, snap.publics)):
        seen_ext = set()
        for prefix, tree in (('state', state), ('public', public)):
            entries = []
            for path_obj, leaf in jax.tree_util.tree_leaves_with_path(tree):
                rel = jax.tree_util.keystr(path_obj)
                leaf_path = f'{prefix}{rel}'
                arr = np.asarray(leaf)
                ext_path = leaf_path if leaf_path in registry else None
                entries.append((leaf_path, ext_path, arr))
            step_batch = _expected_tree_batch(
                [(ext_path, arr.shape) for _, ext_path, arr in entries],
                snap_batch, what=f'save_snapshot step {k} {prefix}')
            for leaf_path, ext_path, arr in entries:
                if ext_path is not None:
                    spec = validate_added_leaf(registry[ext_path])
                    _validate_extension_array(ext_path, arr, spec, expected_batch=step_batch)
                    seen_ext.add(ext_path)
                arrays[f'{k}/{leaf_path}'] = arr
        if seen_ext != expected_present_ext:
            missing_ext = sorted(expected_present_ext - seen_ext)
            raise Refused(
                f'save_snapshot: step {k} is missing required extension leaf(s) {missing_ext} '
                f'for schema {CURRENT_SNAPSHOT_SCHEMA!r}')
    with open(path, 'wb') as stream:
        np.savez_compressed(stream, **arrays)


_ADDED_LEAF_PREFIXES = ('state', 'public')
_ADDED_LEAF_DTYPES = ('bool', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64')
_SNAPSHOT_SCHEMA_PREFIX = 'pokezero.table_gate.snapshot.'
_HEX64 = frozenset('0123456789abcdef')
LEGACY_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v1'
# The PR 2/PR 3 generation (queued_switch_target, queued_run_switch, attract_source present), preserved as a historical
# layout that omits exactly the Gen 3 wave-1 state leaves added after it.
V2_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v2'
# The Gen 3 wave-1 generation (the six wave-1 state leaves present), preserved as a historical layout that omits exactly
# the Gen 3 wave-2..wave-11 state leaves added after it.
V3_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v3'
# The Gen 3 wave-2 generation (W05's multihit leaf present), preserved as a historical layout that omits the Gen 3
# wave-3..wave-11 state leaves added after it.
V4_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v4'
# The Gen 3 wave-3 generation (W08's five leaves and W12's action count present), preserved as a historical layout
# that omits the Gen 3 wave-4..wave-11 state leaves added after it.
V5_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v5'
# The Gen 3 wave-4 generation (W16's Stockpile layers present), preserved as a historical layout that omits Gen 3
# wave-5..wave-11 state leaves added after it.
V6_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v6'
# The Gen 3 wave-5 generation (W06's ten M03 lock leaves present), preserved as a historical layout that omits the Gen 3
# wave-6..wave-11 state leaves added after it.
V7_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v7'
# The Gen 3 wave-6 generation (W19's nature and item_pick_draws present), preserved as a historical layout that omits
# Gen 3 wave-7..wave-11 state leaves added after it.
V8_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v8'
# The complete W10 generation (restriction leaves present), preserved as a historical layout that omits W11..W26 leaves.
V9_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v9'
# The complete wave-7 generation (W11's Lock-On leaves present), preserved as a historical layout that omits
# Gen 3 batch W17..W26 leaves.
V10_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v10'
# The complete W17 generation (fury_cutter_mult, fury_cutter_turns, party_order present), preserved as a historical
# layout that omits Gen 3 batch W21..W26 leaves.
V11_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v11'
# The complete W21 generation (quick_claw_draw, held_extra_draws present), preserved as a historical
# layout that omits Gen 3 batch W18, W24 and W26 leaves.
V12_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v12'
# The complete Wave 9 / W18 generation (crit_third_draws present), preserved as a historical layout that omits
# Gen 3 batch W24's last_item and Gen 3 batch W26's five copy/conversion leaves.
V13_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v13'
# The complete Wave 10 / W24 generation (last_item present), preserved as a historical layout that omits
# Gen 3 batch W26's five copy/conversion leaves and Gen 3 batch W27's bounce_accuracy_draws.
V14_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v14'
# The complete Wave 11 / W26 generation (the five copy/conversion leaves present), preserved as a historical layout that
# omits W27's state.bounce_accuracy_draws and W25's six caller leaves.
V15_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v15'
# The complete Wave 12 / W27 generation (bounce_accuracy_draws present), preserved as a historical layout that omits
# exactly Gen 3 batch W25's six caller leaves; v17 is current.
V16_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v16'
CURRENT_SNAPSHOT_SCHEMA = 'pokezero.table_gate.snapshot.v17'
# A historical snapshot carries no last_item (W24's persistent lastItem). Its 0 is admitted only where provenance
# establishes zero eat / use history (reviewer ruling C1, addendum item 4; the test of
# finite_gameplay_comparison.zero_last_item_history): every row of every stored step is a fresh initialisation (turn 0,
# before its initial entry or a never-started template), or the caller's engine item table names no eaten or used item
# (items.ItemTable.consumed all False). Otherwise load_snapshot refuses by this name. The items held now are no evidence
# (an eaten berry leaves 0, the same as an empty hand). Even a proven fill is marked on the loaded Snapshot
# (historical_fills) and never saved as, or used as a replay root of, the current layout (refuse_last_item_fill).
HISTORICAL_LAST_ITEM_REFUSAL = 'TABLE_GATE_HISTORICAL_SNAPSHOT_LAST_ITEM_UNAVAILABLE'
# A historical snapshot from before v8 carries no nature. Its neutral fill (0, '_none') is NOT a nature: a historical
# state in which any Pokemon holds an I2 berry (gpu_engine.berries.I2_IDS) would need its real nature, so it is refused
# by this name rather than given an invented neutral nature (lead's addendum, conservative reading).
HISTORICAL_I2_NATURE_REFUSAL = 'TABLE_GATE_HISTORICAL_SNAPSHOT_I2_NATURE_UNAVAILABLE'
# W11's Lock-On leaves, and the volatile bit a historical (zero-filled) snapshot must not carry (markers.LOCK_ON).
LOCK_ON_LEAVES = ('state.lock_on_counter', 'state.lock_on_target')
LOCK_ON_VOLATILE_BIT = 1 << 13

# Independently prescribed immutable primitive declarations that every registry validation checks exact key sets and
# field-by-field values/types against (no mutable backing dictionary or alias exists anywhere in this module).
_PRESCRIBED_ADDED_LEAVES = (
    ('state.queued_switch_target', (2,), 'int32', -1),
    ('state.queued_run_switch', (2,), 'bool', False),
    ('state.attract_source', (2, 6), 'int32', -1),
    # Gen 3 wave 1 (W04 side conditions, W03b random_power, W13 residual_ties): see ADDED_LEAVES below.
    ('state.reflect_counter', (2,), 'int32', 0),
    ('state.light_screen_counter', (2,), 'int32', 0),
    ('state.safeguard_counter', (2,), 'int32', 0),
    ('state.mist_counter', (2,), 'int32', 0),
    ('state.random_power_draws', (2,), 'int32', 0),
    ('state.residual_tie_draws', (8,), 'int32', 0),
    # Gen 3 wave 2 (W05 multihit): see ADDED_LEAVES below.
    ('state.multihit_draws', (2, 20), 'int32', 0),
    # Gen 3 wave 3 (W08 delayed attacks, W12 action count): see ADDED_LEAVES below.
    ('state.future_counter', (2,), 'int32', 0),
    ('state.future_move', (2,), 'int32', 0),
    ('state.future_damage', (2,), 'int32', 0),
    ('state.future_source', (2,), 'int32', -1),
    ('state.delayed_accuracy_draws', (2,), 'int32', 0),
    ('state.active_move_actions', (2,), 'int32', 0),
    # Gen 3 wave 4 (W16 Stockpile): see ADDED_LEAVES below.
    ('state.stockpile_layers', (2, 6), 'int32', 0),
    # Gen 3 wave 5 (W06 M03 locks): see ADDED_LEAVES below.
    ('state.locked_move', (2, 6, 5), 'int32', 0),
    ('state.locked_counter', (2, 6, 5), 'int32', 0),
    ('state.locked_aux', (2, 6, 5), 'int32', 0),
    ('state.bide_damage', (2, 6), 'int32', 0),
    ('state.bide_source', (2, 6), 'int32', -1),
    ('state.locked_stamp', (2, 6, 5), 'int32', 0),
    ('state.lock_clock', (2, 6), 'int32', 0),
    ('state.charge_stamp', (2, 6), 'int32', 0),
    ('state.recharge_stamp', (2, 6), 'int32', 0),
    ('state.lock_fatigue_draws', (2,), 'int32', 0),
    # Gen 3 wave 6 (W19 nature and item_pick): see ADDED_LEAVES below.
    ('state.nature', (2, 6), 'int32', 0),
    ('state.item_pick_draws', (2,), 'int32', 0),
    # Gen 3 batch W10 (M08 restrictions): taunt_counter, disable_counter, disable_move.
    ('state.taunt_counter', (2, 6), 'int32', 0),
    ('state.disable_counter', (2, 6), 'int32', 0),
    ('state.disable_move', (2, 6), 'int32', 0),
    # Gen 3 batch W11 (M09a): Lock-On / Mind Reader's leaves; see ADDED_LEAVES below.
    ('state.lock_on_counter', (2, 6), 'int32', 0),
    ('state.lock_on_target', (2, 6), 'int32', -1),
    # Gen 3 batch W17 (Fury Cutter, the party order): see ADDED_LEAVES below.
    ('state.fury_cutter_mult', (2, 6), 'int32', 0),
    ('state.fury_cutter_turns', (2, 6), 'int32', 0),
    ('state.party_order', (2, 6), 'int32', -1),
    # Gen 3 batch W21 (I4 held items): see ADDED_LEAVES below.
    ('state.quick_claw_draw', (), 'int32', -1),
    ('state.held_extra_draws', (2, 15), 'int32', 0),
    # Gen 3 batch W18 (G8): the saved crit_third copy, appended.
    ('state.crit_third_draws', (2, 6), 'int32', 0),
    # Gen 3 batch W24 (M10): persistent per-position last_item, appended.
    ('state.last_item', (2,), 'int32', 0),
    # Gen 3 batch W26 (M13): see ADDED_LEAVES below.
    ('state.mimic_restore', (2, 6, 4), 'int8', -1),
    ('state.pp_ups', (2, 6, 4), 'int8', 0),
    ('state.last_used_move', (2, 6), 'int32', 0),
    ('state.last_used_type', (2, 6), 'int8', 0),
    ('state.conversion_type_draws', (2,), 'int32', 0),
    # Gen 3 batch W27 (M15 bounce_accuracy): see ADDED_LEAVES below.
    ('state.bounce_accuracy_draws', (2,), 'int32', 0),
    # Gen 3 batch W25 (Mirror Move's record, the two caller streams): see ADDED_LEAVES below.
    ('state.last_attacked_move', (2, 6), 'int32', 0),
    ('state.last_attacker', (2, 6), 'int32', -1),
    ('state.prev_attacked_move', (2, 6), 'int32', 0),
    ('state.prev_attacker', (2, 6), 'int32', -1),
    ('state.caller_pick_draws', (2,), 'int32', 0),
    ('state.metronome_draws', (2,), 'int32', 0),
)
# Gen 3 batch W06's ten leaf paths, sorted (each older generation's omission set is extended by exactly these).
_W06_LOCK_LEAVES = (
    'state.bide_damage', 'state.bide_source', 'state.charge_stamp', 'state.lock_clock', 'state.lock_fatigue_draws',
    'state.locked_aux', 'state.locked_counter', 'state.locked_move', 'state.locked_stamp', 'state.recharge_stamp')
_PRESCRIBED_SNAPSHOT_SCHEMAS = (
    (LEGACY_SNAPSHOT_SCHEMA, (
        'state.active_move_actions', 'state.attract_source', 'state.bide_damage', 'state.bide_source',
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.charge_stamp', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.delayed_accuracy_draws', 'state.disable_counter', 'state.disable_move',
        'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.future_counter', 'state.future_damage',
        'state.future_move', 'state.future_source', 'state.held_extra_draws', 'state.item_pick_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
        'state.last_used_type', 'state.light_screen_counter', 'state.lock_clock', 'state.lock_fatigue_draws',
        'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux', 'state.locked_counter',
        'state.locked_move', 'state.locked_stamp', 'state.metronome_draws', 'state.mimic_restore',
        'state.mist_counter', 'state.multihit_draws', 'state.nature', 'state.party_order', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker', 'state.queued_run_switch', 'state.queued_switch_target',
        'state.quick_claw_draw', 'state.random_power_draws', 'state.recharge_stamp', 'state.reflect_counter',
        'state.residual_tie_draws', 'state.safeguard_counter', 'state.stockpile_layers', 'state.taunt_counter')),
    (V2_SNAPSHOT_SCHEMA, (
        'state.active_move_actions', 'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws',
        'state.caller_pick_draws', 'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws',
        'state.delayed_accuracy_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.future_counter', 'state.future_damage', 'state.future_move',
        'state.future_source', 'state.held_extra_draws', 'state.item_pick_draws', 'state.last_attacked_move',
        'state.last_attacker', 'state.last_item', 'state.last_used_move', 'state.last_used_type',
        'state.light_screen_counter', 'state.lock_clock', 'state.lock_fatigue_draws', 'state.lock_on_counter',
        'state.lock_on_target', 'state.locked_aux', 'state.locked_counter', 'state.locked_move', 'state.locked_stamp',
        'state.metronome_draws', 'state.mimic_restore', 'state.mist_counter', 'state.multihit_draws', 'state.nature',
        'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw', 'state.random_power_draws', 'state.recharge_stamp', 'state.reflect_counter',
        'state.residual_tie_draws', 'state.safeguard_counter', 'state.stockpile_layers', 'state.taunt_counter')),
    (V3_SNAPSHOT_SCHEMA, (
        'state.active_move_actions', 'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws',
        'state.caller_pick_draws', 'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws',
        'state.delayed_accuracy_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.future_counter', 'state.future_damage', 'state.future_move',
        'state.future_source', 'state.held_extra_draws', 'state.item_pick_draws', 'state.last_attacked_move',
        'state.last_attacker', 'state.last_item', 'state.last_used_move', 'state.last_used_type', 'state.lock_clock',
        'state.lock_fatigue_draws', 'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux',
        'state.locked_counter', 'state.locked_move', 'state.locked_stamp', 'state.metronome_draws',
        'state.mimic_restore', 'state.multihit_draws', 'state.nature', 'state.party_order', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker', 'state.quick_claw_draw', 'state.recharge_stamp',
        'state.stockpile_layers', 'state.taunt_counter')),
    (V4_SNAPSHOT_SCHEMA, (
        'state.active_move_actions', 'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws',
        'state.caller_pick_draws', 'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws',
        'state.delayed_accuracy_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.future_counter', 'state.future_damage', 'state.future_move',
        'state.future_source', 'state.held_extra_draws', 'state.item_pick_draws', 'state.last_attacked_move',
        'state.last_attacker', 'state.last_item', 'state.last_used_move', 'state.last_used_type', 'state.lock_clock',
        'state.lock_fatigue_draws', 'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux',
        'state.locked_counter', 'state.locked_move', 'state.locked_stamp', 'state.metronome_draws',
        'state.mimic_restore', 'state.nature', 'state.party_order', 'state.pp_ups', 'state.prev_attacked_move',
        'state.prev_attacker', 'state.quick_claw_draw', 'state.recharge_stamp', 'state.stockpile_layers',
        'state.taunt_counter')),
    (V5_SNAPSHOT_SCHEMA, (
        'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws', 'state.caller_pick_draws',
        'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws', 'state.disable_counter',
        'state.disable_move', 'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.held_extra_draws',
        'state.item_pick_draws', 'state.last_attacked_move', 'state.last_attacker', 'state.last_item',
        'state.last_used_move', 'state.last_used_type', 'state.lock_clock', 'state.lock_fatigue_draws',
        'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux', 'state.locked_counter',
        'state.locked_move', 'state.locked_stamp', 'state.metronome_draws', 'state.mimic_restore', 'state.nature',
        'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw', 'state.recharge_stamp', 'state.stockpile_layers', 'state.taunt_counter')),
    (V6_SNAPSHOT_SCHEMA, (
        'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws', 'state.caller_pick_draws',
        'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws', 'state.disable_counter',
        'state.disable_move', 'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.held_extra_draws',
        'state.item_pick_draws', 'state.last_attacked_move', 'state.last_attacker', 'state.last_item',
        'state.last_used_move', 'state.last_used_type', 'state.lock_clock', 'state.lock_fatigue_draws',
        'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux', 'state.locked_counter',
        'state.locked_move', 'state.locked_stamp', 'state.metronome_draws', 'state.mimic_restore', 'state.nature',
        'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw', 'state.recharge_stamp', 'state.taunt_counter')),
    (V7_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.held_extra_draws', 'state.item_pick_draws', 'state.last_attacked_move',
        'state.last_attacker', 'state.last_item', 'state.last_used_move', 'state.last_used_type',
        'state.lock_on_counter', 'state.lock_on_target', 'state.metronome_draws', 'state.mimic_restore',
        'state.nature', 'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw', 'state.taunt_counter')),
    (V8_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.held_extra_draws', 'state.last_attacked_move', 'state.last_attacker',
        'state.last_item', 'state.last_used_move', 'state.last_used_type', 'state.lock_on_counter',
        'state.lock_on_target', 'state.metronome_draws', 'state.mimic_restore', 'state.party_order', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker', 'state.quick_claw_draw', 'state.taunt_counter')),
    (V9_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.held_extra_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
        'state.last_used_type', 'state.lock_on_counter', 'state.lock_on_target', 'state.metronome_draws',
        'state.mimic_restore', 'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw')),
    (V10_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.held_extra_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
        'state.last_used_type', 'state.metronome_draws', 'state.mimic_restore', 'state.party_order', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker', 'state.quick_claw_draw')),
    (V11_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.held_extra_draws', 'state.last_attacked_move', 'state.last_attacker',
        'state.last_item', 'state.last_used_move', 'state.last_used_type', 'state.metronome_draws',
        'state.mimic_restore', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw')),
    (V12_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.last_attacked_move', 'state.last_attacker', 'state.last_item',
        'state.last_used_move', 'state.last_used_type', 'state.metronome_draws', 'state.mimic_restore',
        'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker')),
    (V13_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
        'state.last_used_type', 'state.metronome_draws', 'state.mimic_restore', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker')),
    (V14_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_used_move', 'state.last_used_type',
        'state.metronome_draws', 'state.mimic_restore', 'state.pp_ups', 'state.prev_attacked_move',
        'state.prev_attacker')),
    (V15_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.last_attacked_move', 'state.last_attacker',
        'state.metronome_draws', 'state.prev_attacked_move', 'state.prev_attacker')),
    (V16_SNAPSHOT_SCHEMA, (
        'state.caller_pick_draws', 'state.last_attacked_move', 'state.last_attacker', 'state.metronome_draws',
        'state.prev_attacked_move', 'state.prev_attacker')),
    (CURRENT_SNAPSHOT_SCHEMA, ()),
)
_PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES = (
    ('c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9', LEGACY_SNAPSHOT_SCHEMA),
)


def _validate_leaf_path(path, what):
    """Validate an exact ``str`` leaf path of the form ``state.<ident>[.<ident>...]`` or ``public.<ident>[.<ident>...]``."""
    if type(path) is not str:
        raise Refused(f'{what}: expected exact str, got {type(path).__name__}')
    prefix, sep, rest = path.partition('.')
    parts = rest.split('.') if rest else []
    if (sep != '.' or not any(prefix == allowed for allowed in _ADDED_LEAF_PREFIXES)
            or not parts or any(not part.isidentifier() or not part.isascii() for part in parts)
            or path != path.strip()):
        raise Refused(f'{what}: expected state.<ident>[.<ident>...] or public.<ident>[.<ident>...], got {path!r}')
    return path


def _validate_snapshot_schema_name(name, what):
    """Validate an exact ``str`` canonical snapshot schema name ``pokezero.table_gate.snapshot.<id>``."""
    if type(name) is not str:
        raise Refused(f'{what}: expected exact str, got {type(name).__name__}')
    if (not name.startswith(_SNAPSHOT_SCHEMA_PREFIX) or name != name.strip() or not name.isascii()
            or any(ch.isspace() for ch in name)):
        raise Refused(f'{what}: expected {_SNAPSHOT_SCHEMA_PREFIX}<id>, got {name!r}')
    suffix = name[len(_SNAPSHOT_SCHEMA_PREFIX):]
    suffix_parts = suffix.split('.') if suffix else []
    if not suffix_parts or any(not p or not all(c.isalnum() or c == '_' for c in p) for p in suffix_parts):
        raise Refused(f'{what}: malformed schema suffix in {name!r}')
    return name


def _validate_sha256_hex(value, what):
    """Validate an exact ``str`` 64-character lowercase hexadecimal SHA-256 digest."""
    if type(value) is not str:
        raise Refused(f'{what}: expected exact str, got {type(value).__name__}')
    if len(value) != 64 or not all(ch in _HEX64 for ch in value):
        raise Refused(f'{what}: expected 64 lowercase hex digits, got {value!r}')
    return value


class _ImmutableRecordMeta(type):
    def __call__(cls, *args, **kwargs):
        return cls.__new__(cls, *args, **kwargs)


_AddedLeafBase = namedtuple('AddedLeaf', ('path', 'shape_suffix', 'dtype', 'fill'))


class AddedLeaf(_AddedLeafBase, metaclass=_ImmutableRecordMeta):
    """Immutable specification of a leaf appended to BattleState or Trackers after stored snapshots were recorded.

    ``path`` is the full stored leaf path without its step index (e.g. ``'state.queued_switch_target'``),
    ``shape_suffix`` is the trailing per-battle shape after the leading batch axis (``()`` for a scalar), ``dtype`` is the exact numpy
    boolean/integer dtype name, and ``fill`` is the neutral scalar fill value.
    """
    __slots__ = ()

    def __new__(cls, path, shape_suffix, dtype, fill):
        return validate_added_leaf(tuple.__new__(cls, (path, shape_suffix, dtype, fill)))

    def __init__(self, *args, **kwargs):
        raise TypeError('AddedLeaf is immutable and cannot be re-initialised')

    @classmethod
    def _make(cls, iterable):
        items = tuple(iterable)
        if len(items) != len(AddedLeaf._fields):
            raise Refused(f'AddedLeaf._make: expected {len(AddedLeaf._fields)} fields, got {len(items)}')
        return validate_added_leaf(tuple.__new__(cls, items))

    @property
    def path(self):
        validate_added_leaf(self)
        return tuple.__getitem__(self, 0)

    @property
    def shape_suffix(self):
        validate_added_leaf(self)
        return tuple.__getitem__(self, 1)

    @property
    def dtype(self):
        validate_added_leaf(self)
        return tuple.__getitem__(self, 2)

    @property
    def fill(self):
        validate_added_leaf(self)
        return tuple.__getitem__(self, 3)

    def _asdict(self):
        validate_added_leaf(self)
        return dict(zip(AddedLeaf._fields, tuple.__iter__(self)))

    def count(self, value):
        validate_added_leaf(self)
        return tuple.count(self, value)

    def index(self, value, start=0, stop=9223372036854775807):
        validate_added_leaf(self)
        return tuple.index(self, value, start, stop)

    def _replace(self, **kw):
        validate_added_leaf(self)
        unknown = set(kw) - set(AddedLeaf._fields)
        if unknown:
            raise Refused(f'AddedLeaf._replace: unknown fields {sorted(unknown)}')
        return AddedLeaf._make(kw.get(f, tuple.__getitem__(self, i)) for i, f in enumerate(AddedLeaf._fields))

    def __repr__(self):
        validate_added_leaf(self)
        return (f'AddedLeaf(path={tuple.__getitem__(self, 0)!r}, shape_suffix={tuple.__getitem__(self, 1)!r}, '
                f'dtype={tuple.__getitem__(self, 2)!r}, fill={tuple.__getitem__(self, 3)!r})')

    def __getnewargs__(self):
        validate_added_leaf(self)
        return tuple(tuple.__iter__(self))

    def __eq__(self, other):
        validate_added_leaf(self)
        if type(other) is not AddedLeaf:
            return NotImplemented
        validate_added_leaf(other)
        return tuple.__eq__(self, other) and type(tuple.__getitem__(self, 3)) is type(tuple.__getitem__(other, 3))

    def __ne__(self, other):
        validate_added_leaf(self)
        eq = AddedLeaf.__eq__(self, other)
        return NotImplemented if eq is NotImplemented else not eq

    def __hash__(self):
        validate_added_leaf(self)
        return hash((tuple.__getitem__(self, 0), tuple.__getitem__(self, 1), tuple.__getitem__(self, 2),
                     type(tuple.__getitem__(self, 3)), tuple.__getitem__(self, 3)))


def validate_added_leaf(spec):
    """Validate an ``AddedLeaf`` record: exact type, exact length before field access, exact primitive types, then values."""
    if type(spec) is not AddedLeaf:
        raise Refused(f'AddedLeaf: expected exact AddedLeaf, got {type(spec).__name__}')
    if len(spec) != len(AddedLeaf._fields):
        raise Refused(f'AddedLeaf: expected {len(AddedLeaf._fields)} fields, got {len(spec)}')
    path = tuple.__getitem__(spec, 0)
    shape_suffix = tuple.__getitem__(spec, 1)
    dtype = tuple.__getitem__(spec, 2)
    fill = tuple.__getitem__(spec, 3)
    _validate_leaf_path(path, 'AddedLeaf.path')
    if type(shape_suffix) is not tuple:
        raise Refused(f'AddedLeaf.shape_suffix: expected exact tuple, got {type(shape_suffix).__name__}')
    for dim in shape_suffix:
        if type(dim) is not int:
            raise Refused(f'AddedLeaf.shape_suffix: expected exact int dimensions, got {type(dim).__name__}')
    if type(dtype) is not str:
        raise Refused(f'AddedLeaf.dtype: expected exact str, got {type(dtype).__name__}')
    if not any(dtype == allowed for allowed in _ADDED_LEAF_DTYPES):
        raise Refused(f'AddedLeaf.dtype: unsupported dtype {dtype!r}')
    if dtype == 'bool':
        if type(fill) is not bool:
            raise Refused(f'AddedLeaf.fill: bool leaf requires exact bool fill, got {type(fill).__name__}')
    else:
        if type(fill) is not int:
            raise Refused(f'AddedLeaf.fill: {dtype} leaf requires exact int fill, got {type(fill).__name__}')
        info = np.iinfo(np.dtype(dtype))
        if not info.min <= fill <= info.max:
            raise Refused(f'AddedLeaf.fill: {fill} outside {dtype} range [{info.min}, {info.max}]')
    # Gen 3 batch W21: an empty suffix is one scalar per battle ([B], e.g. state.quick_claw_draw).
    if any(dim <= 0 for dim in shape_suffix):
        raise Refused(f'AddedLeaf.shape_suffix: expected positive dimensions, got {shape_suffix!r}')
    return spec


def make_added_leaf(path, shape_suffix, dtype, fill):
    """Construct and validate one immutable ``AddedLeaf`` entry."""
    return AddedLeaf(path, shape_suffix, dtype, fill)


def validate_added_leaves(registry):
    """Validate an ``ADDED_LEAVES`` read-only mapping: exact container type, exact keys, exact record types and
    complete field-by-field equality against ``_PRESCRIBED_ADDED_LEAVES``."""
    if type(registry) is not MappingProxyType:
        raise Refused(f'ADDED_LEAVES: expected exact MappingProxyType, got {type(registry).__name__}')
    if not registry:
        raise Refused('ADDED_LEAVES: registry must not be empty')
    expected = {}
    for exp_path, exp_suffix, exp_dtype, exp_fill in _PRESCRIBED_ADDED_LEAVES:
        expected[exp_path] = (exp_path, exp_suffix, exp_dtype, exp_fill)
    for key, spec in registry.items():
        if type(key) is not str:
            raise Refused(f'ADDED_LEAVES: expected exact str key, got {type(key).__name__}')
        validate_added_leaf(spec)
        if key != spec.path:
            raise Refused(f'ADDED_LEAVES: key {key!r} does not match record path {spec.path!r}')
    if set(registry) != set(expected):
        missing = sorted(set(expected) - set(registry))
        extra = sorted(set(registry) - set(expected))
        raise Refused(f'ADDED_LEAVES: keys do not match prescribed registry (missing={missing}, extra={extra})')
    for key, (exp_path, exp_suffix, exp_dtype, exp_fill) in expected.items():
        spec = registry[key]
        if (spec.path != exp_path or spec.shape_suffix != exp_suffix or spec.dtype != exp_dtype
                or type(spec.fill) is not type(exp_fill) or spec.fill != exp_fill):
            raise Refused(
                f'ADDED_LEAVES[{key!r}]: declaration {(spec.path, spec.shape_suffix, spec.dtype, spec.fill)!r} '
                f'does not match prescribed {(exp_path, exp_suffix, exp_dtype, exp_fill)!r}')
    return registry


def get_added_leaf(path):
    """Look up a registered ``AddedLeaf`` by exact full path name (name in, validated record out)."""
    _validate_leaf_path(path, 'get_added_leaf')
    registry = validate_added_leaves(ADDED_LEAVES)
    if path not in registry:
        raise Refused(f'ADDED_LEAVES: unrecognised added leaf {path!r}')
    return validate_added_leaf(registry[path])


_SnapshotSchemaBase = namedtuple('SnapshotSchema', ('name', 'omitted_leaves'))


class SnapshotSchema(_SnapshotSchemaBase, metaclass=_ImmutableRecordMeta):
    """Immutable specification of a stored snapshot field-generation schema.

    ``name`` is the canonical schema identifier (``'pokezero.table_gate.snapshot.<gen>'``), and ``omitted_leaves`` is
    the exact sorted tuple of registered ``ADDED_LEAVES`` full paths that snapshots of this generation omit (empty for
    the current schema). Missing leaves are admitted on load ONLY when they match ``omitted_leaves`` exactly.
    """
    __slots__ = ()

    def __new__(cls, name, omitted_leaves):
        return validate_snapshot_schema(tuple.__new__(cls, (name, omitted_leaves)))

    def __init__(self, *args, **kwargs):
        raise TypeError('SnapshotSchema is immutable and cannot be re-initialised')

    @classmethod
    def _make(cls, iterable):
        items = tuple(iterable)
        if len(items) != len(SnapshotSchema._fields):
            raise Refused(f'SnapshotSchema._make: expected {len(SnapshotSchema._fields)} fields, got {len(items)}')
        return validate_snapshot_schema(tuple.__new__(cls, items))

    @property
    def name(self):
        validate_snapshot_schema(self)
        return tuple.__getitem__(self, 0)

    @property
    def omitted_leaves(self):
        validate_snapshot_schema(self)
        return tuple.__getitem__(self, 1)

    def _asdict(self):
        validate_snapshot_schema(self)
        return dict(zip(SnapshotSchema._fields, tuple.__iter__(self)))

    def count(self, value):
        validate_snapshot_schema(self)
        return tuple.count(self, value)

    def index(self, value, start=0, stop=9223372036854775807):
        validate_snapshot_schema(self)
        return tuple.index(self, value, start, stop)

    def _replace(self, **kw):
        validate_snapshot_schema(self)
        unknown = set(kw) - set(SnapshotSchema._fields)
        if unknown:
            raise Refused(f'SnapshotSchema._replace: unknown fields {sorted(unknown)}')
        return SnapshotSchema._make(
            kw.get(f, tuple.__getitem__(self, i)) for i, f in enumerate(SnapshotSchema._fields))

    def __repr__(self):
        validate_snapshot_schema(self)
        return (f'SnapshotSchema(name={tuple.__getitem__(self, 0)!r}, '
                f'omitted_leaves={tuple.__getitem__(self, 1)!r})')

    def __getnewargs__(self):
        validate_snapshot_schema(self)
        return tuple(tuple.__iter__(self))

    def __eq__(self, other):
        validate_snapshot_schema(self)
        if type(other) is not SnapshotSchema:
            return NotImplemented
        validate_snapshot_schema(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        validate_snapshot_schema(self)
        eq = SnapshotSchema.__eq__(self, other)
        return NotImplemented if eq is NotImplemented else not eq

    def __hash__(self):
        validate_snapshot_schema(self)
        return hash((tuple.__getitem__(self, 0), tuple.__getitem__(self, 1)))


def validate_snapshot_schema(spec):
    """Validate a ``SnapshotSchema`` record: exact type, exact length before field access, exact primitive types, then
    values (canonical prefix, valid ASCII leaf paths, deduplicated canonical sorted order)."""
    if type(spec) is not SnapshotSchema:
        raise Refused(f'SnapshotSchema: expected exact SnapshotSchema, got {type(spec).__name__}')
    if len(spec) != len(SnapshotSchema._fields):
        raise Refused(f'SnapshotSchema: expected {len(SnapshotSchema._fields)} fields, got {len(spec)}')
    name = tuple.__getitem__(spec, 0)
    omitted_leaves = tuple.__getitem__(spec, 1)
    _validate_snapshot_schema_name(name, 'SnapshotSchema.name')
    if type(omitted_leaves) is not tuple:
        raise Refused(f'SnapshotSchema.omitted_leaves: expected exact tuple, got {type(omitted_leaves).__name__}')
    for leaf_path in omitted_leaves:
        _validate_leaf_path(leaf_path, 'SnapshotSchema.omitted_leaves')
    if tuple(sorted(set(omitted_leaves))) != omitted_leaves:
        raise Refused(f'SnapshotSchema.omitted_leaves: must be distinct and sorted, got {omitted_leaves!r}')
    return spec


def make_snapshot_schema(name, omitted_leaves):
    """Construct and validate one immutable ``SnapshotSchema`` entry."""
    return SnapshotSchema(name, omitted_leaves)


def validate_snapshot_schemas(schemas, leaves=None):
    """Validate a ``SNAPSHOT_SCHEMAS`` read-only mapping against ``ADDED_LEAVES`` and ``_PRESCRIBED_SNAPSHOT_SCHEMAS``:
    exact container type, exact keys, exact omission sets per registered version, and every omitted leaf registered."""
    if type(schemas) is not MappingProxyType:
        raise Refused(f'SNAPSHOT_SCHEMAS: expected exact MappingProxyType, got {type(schemas).__name__}')
    if not schemas:
        raise Refused('SNAPSHOT_SCHEMAS: registry must not be empty')
    registry = validate_added_leaves(ADDED_LEAVES if leaves is None else leaves)
    expected = {name: omitted for name, omitted in _PRESCRIBED_SNAPSHOT_SCHEMAS}
    has_current = False
    for key, spec in schemas.items():
        if type(key) is not str:
            raise Refused(f'SNAPSHOT_SCHEMAS: expected exact str key, got {type(key).__name__}')
        validate_snapshot_schema(spec)
        if key != spec.name:
            raise Refused(f'SNAPSHOT_SCHEMAS: key {key!r} does not match record name {spec.name!r}')
        for leaf_path in spec.omitted_leaves:
            if leaf_path not in registry:
                raise Refused(f'SNAPSHOT_SCHEMAS: {key!r} omits unregistered leaf {leaf_path!r}')
            validate_added_leaf(registry[leaf_path])
        if not spec.omitted_leaves:
            has_current = True
    if not has_current:
        raise Refused('SNAPSHOT_SCHEMAS: registry must declare at least one complete schema (empty omitted_leaves)')
    if set(schemas) != set(expected):
        missing = sorted(set(expected) - set(schemas))
        extra = sorted(set(schemas) - set(expected))
        raise Refused(f'SNAPSHOT_SCHEMAS: keys do not match prescribed registry (missing={missing}, extra={extra})')
    for key, exp_omitted in expected.items():
        spec = schemas[key]
        if spec.omitted_leaves != exp_omitted:
            raise Refused(
                f'SNAPSHOT_SCHEMAS[{key!r}]: omitted_leaves {spec.omitted_leaves!r} does not match prescribed '
                f'{exp_omitted!r}')
    return schemas


def get_snapshot_schema(name):
    """Look up a registered ``SnapshotSchema`` by exact name (name in, validated record out)."""
    if type(name) is not str:
        raise Refused(f'get_snapshot_schema: expected exact str, got {type(name).__name__}')
    schemas = validate_snapshot_schemas(SNAPSHOT_SCHEMAS, ADDED_LEAVES)
    if name not in schemas:
        raise Refused(f'SNAPSHOT_SCHEMAS: unrecognised snapshot schema {name!r}')
    return validate_snapshot_schema(schemas[name])


_TrustedHistoricalFixtureBase = namedtuple('TrustedHistoricalFixture', ('fixture_sha256', 'schema_name'))


class TrustedHistoricalFixture(_TrustedHistoricalFixtureBase, metaclass=_ImmutableRecordMeta):
    """Immutable binding of a committed historical stored fixture's byte-complete SHA-256 digest to its historical
    ``SnapshotSchema`` name. Only a file whose actual stored-bytes digest matches a registered entry (or a caller that
    explicitly passes ``expected_schema``) is admitted under a historical schema."""
    __slots__ = ()

    def __new__(cls, fixture_sha256, schema_name):
        return validate_trusted_historical_fixture(tuple.__new__(cls, (fixture_sha256, schema_name)))

    def __init__(self, *args, **kwargs):
        raise TypeError('TrustedHistoricalFixture is immutable and cannot be re-initialised')

    @classmethod
    def _make(cls, iterable):
        items = tuple(iterable)
        if len(items) != len(TrustedHistoricalFixture._fields):
            raise Refused(
                f'TrustedHistoricalFixture._make: expected {len(TrustedHistoricalFixture._fields)} fields, '
                f'got {len(items)}')
        return validate_trusted_historical_fixture(tuple.__new__(cls, items))

    @property
    def fixture_sha256(self):
        validate_trusted_historical_fixture(self)
        return tuple.__getitem__(self, 0)

    @property
    def schema_name(self):
        validate_trusted_historical_fixture(self)
        return tuple.__getitem__(self, 1)

    def _asdict(self):
        validate_trusted_historical_fixture(self)
        return dict(zip(TrustedHistoricalFixture._fields, tuple.__iter__(self)))

    def count(self, value):
        validate_trusted_historical_fixture(self)
        return tuple.count(self, value)

    def index(self, value, start=0, stop=9223372036854775807):
        validate_trusted_historical_fixture(self)
        return tuple.index(self, value, start, stop)

    def _replace(self, **kw):
        validate_trusted_historical_fixture(self)
        unknown = set(kw) - set(TrustedHistoricalFixture._fields)
        if unknown:
            raise Refused(f'TrustedHistoricalFixture._replace: unknown fields {sorted(unknown)}')
        return TrustedHistoricalFixture._make(
            kw.get(f, tuple.__getitem__(self, i)) for i, f in enumerate(TrustedHistoricalFixture._fields))

    def __repr__(self):
        validate_trusted_historical_fixture(self)
        return (f'TrustedHistoricalFixture(fixture_sha256={tuple.__getitem__(self, 0)!r}, '
                f'schema_name={tuple.__getitem__(self, 1)!r})')

    def __getnewargs__(self):
        validate_trusted_historical_fixture(self)
        return tuple(tuple.__iter__(self))

    def __eq__(self, other):
        validate_trusted_historical_fixture(self)
        if type(other) is not TrustedHistoricalFixture:
            return NotImplemented
        validate_trusted_historical_fixture(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        validate_trusted_historical_fixture(self)
        eq = TrustedHistoricalFixture.__eq__(self, other)
        return NotImplemented if eq is NotImplemented else not eq

    def __hash__(self):
        validate_trusted_historical_fixture(self)
        return hash((tuple.__getitem__(self, 0), tuple.__getitem__(self, 1)))


def validate_trusted_historical_fixture(spec):
    """Validate a ``TrustedHistoricalFixture`` record: exact type, exact length before field access, exact primitive
    types, 64-char lowercase hex digest and canonical snapshot schema name."""
    if type(spec) is not TrustedHistoricalFixture:
        raise Refused(f'TrustedHistoricalFixture: expected exact TrustedHistoricalFixture, got {type(spec).__name__}')
    if len(spec) != len(TrustedHistoricalFixture._fields):
        raise Refused(
            f'TrustedHistoricalFixture: expected {len(TrustedHistoricalFixture._fields)} fields, got {len(spec)}')
    fixture_sha256 = tuple.__getitem__(spec, 0)
    schema_name = tuple.__getitem__(spec, 1)
    _validate_sha256_hex(fixture_sha256, 'TrustedHistoricalFixture.fixture_sha256')
    _validate_snapshot_schema_name(schema_name, 'TrustedHistoricalFixture.schema_name')
    return spec


def make_trusted_historical_fixture(fixture_sha256, schema_name):
    """Construct and validate one immutable ``TrustedHistoricalFixture`` entry."""
    return TrustedHistoricalFixture(fixture_sha256, schema_name)


def validate_trusted_historical_fixtures(fixtures, schemas=None, leaves=None):
    """Validate a ``TRUSTED_HISTORICAL_FIXTURES`` read-only mapping against ``SNAPSHOT_SCHEMAS``, ``ADDED_LEAVES``,
    and ``_PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES``."""
    if type(fixtures) is not MappingProxyType:
        raise Refused(
            f'TRUSTED_HISTORICAL_FIXTURES: expected exact MappingProxyType, got {type(fixtures).__name__}')
    if not fixtures:
        raise Refused('TRUSTED_HISTORICAL_FIXTURES: registry must not be empty')
    registry = validate_added_leaves(ADDED_LEAVES if leaves is None else leaves)
    checked_schemas = validate_snapshot_schemas(SNAPSHOT_SCHEMAS if schemas is None else schemas, registry)
    expected = {sha: sname for sha, sname in _PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES}
    for key, spec in fixtures.items():
        if type(key) is not str:
            raise Refused(f'TRUSTED_HISTORICAL_FIXTURES: expected exact str key, got {type(key).__name__}')
        validate_trusted_historical_fixture(spec)
        if key != spec.fixture_sha256:
            raise Refused(
                f'TRUSTED_HISTORICAL_FIXTURES: key {key!r} does not match record fixture_sha256 '
                f'{spec.fixture_sha256!r}')
        if spec.schema_name not in checked_schemas:
            raise Refused(
                f'TRUSTED_HISTORICAL_FIXTURES: {key!r} names unregistered schema {spec.schema_name!r}')
        if not validate_snapshot_schema(checked_schemas[spec.schema_name]).omitted_leaves:
            raise Refused(
                f'TRUSTED_HISTORICAL_FIXTURES: {key!r} must bind a historical schema (non-empty omitted_leaves), '
                f'got {spec.schema_name!r}')
    if set(fixtures) != set(expected):
        missing = sorted(set(expected) - set(fixtures))
        extra = sorted(set(fixtures) - set(expected))
        raise Refused(
            f'TRUSTED_HISTORICAL_FIXTURES: keys do not match prescribed registry (missing={missing}, extra={extra})')
    for key, exp_schema in expected.items():
        spec = fixtures[key]
        if spec.schema_name != exp_schema:
            raise Refused(
                f'TRUSTED_HISTORICAL_FIXTURES[{key!r}]: schema_name {spec.schema_name!r} does not match '
                f'prescribed {exp_schema!r}')
    return fixtures


def get_trusted_historical_fixture(fixture_sha256):
    """Look up a registered ``TrustedHistoricalFixture`` by exact 64-char hex digest (name in, validated record out)."""
    _validate_sha256_hex(fixture_sha256, 'get_trusted_historical_fixture')
    fixtures = validate_trusted_historical_fixtures(TRUSTED_HISTORICAL_FIXTURES, SNAPSHOT_SCHEMAS, ADDED_LEAVES)
    if fixture_sha256 not in fixtures:
        raise Refused(f'TRUSTED_HISTORICAL_FIXTURES: unrecognised historical fixture digest {fixture_sha256!r}')
    return validate_trusted_historical_fixture(fixtures[fixture_sha256])


def _stored_fixture_digest(stored):
    """Byte-complete SHA-256 over a loaded snapshot npz's arrays in name order (same framing as
    ``table_gate_world.fixture_digest``), computed BEFORE trusting the file's replaceable ``identity`` JSON."""
    h = hashlib.sha256()
    for name in sorted(stored):
        a = np.ascontiguousarray(stored[name])
        h.update(f'{name}|{a.shape}|{a.dtype.str}|'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _resolve_snapshot_schema(identity, schemas, registry, *, expected_schema=None):
    checked_schemas = validate_snapshot_schemas(schemas, registry)
    if type(identity) is not dict:
        raise Refused(f'snapshot identity: expected exact dict, got {type(identity).__name__}')
    if expected_schema is None:
        target_name = CURRENT_SNAPSHOT_SCHEMA
    else:
        if type(expected_schema) is not str:
            raise Refused(f'expected_schema: expected exact str, got {type(expected_schema).__name__}')
        if expected_schema not in checked_schemas:
            raise Refused(f'expected_schema: unrecognised snapshot schema {expected_schema!r}')
        target_name = expected_schema
    target = validate_snapshot_schema(checked_schemas[target_name])
    if 'snapshot_schema' in identity:
        declared = identity['snapshot_schema']
        if declared is None:
            raise Refused('snapshot_schema: explicit null is refused (expected exact str)')
        if type(declared) is not str:
            raise Refused(f'snapshot_schema: expected exact str, got {type(declared).__name__}')
        if declared not in checked_schemas:
            raise Refused(f'unrecognised snapshot_schema {declared!r}')
        actual = validate_snapshot_schema(checked_schemas[declared])
        if actual.name != target.name:
            raise Refused(
                f'stored snapshot declares schema {actual.name!r}, but {target.name!r} is required '
                '(historical downgrade refused)')
        return actual
    if target.name != LEGACY_SNAPSHOT_SCHEMA:
        raise Refused(
            f'stored snapshot is missing snapshot_schema stamp; {target.name!r} is required '
            '(unstamped historical fallback is only admitted for a trusted historical fixture or explicit '
            'expected_schema)')
    header_schema = identity.get('schema')
    if type(header_schema) is str and header_schema == SCHEMA:
        return target
    raise Refused(
        f'stored snapshot identity declares neither snapshot_schema nor the historical {SCHEMA!r} header')


def resolve_snapshot_schema(identity, *, expected_schema=None):
    """Resolve a stored snapshot's ``identity`` JSON dict against an independently established ``expected_schema``
    (defaulting to ``CURRENT_SNAPSHOT_SCHEMA``). Refuses missing stamps, explicit ``null``, unrecognised schemas, and
    any downgrade to a historical schema unless ``expected_schema`` explicitly names that historical schema."""
    registry = validate_added_leaves(ADDED_LEAVES)
    schemas = validate_snapshot_schemas(SNAPSHOT_SCHEMAS, registry)
    return _resolve_snapshot_schema(identity, schemas, registry, expected_schema=expected_schema)


# Leaves added to BattleState (or Trackers) after stored snapshots were first recorded, keyed by full leaf path.
# Constructed directly inside MappingProxyType with no retained mutable backing dictionary.
ADDED_LEAVES = validate_added_leaves(MappingProxyType({
    'state.queued_switch_target': make_added_leaf('state.queued_switch_target', (2,), 'int32', -1),
    'state.queued_run_switch': make_added_leaf('state.queued_run_switch', (2,), 'bool', False),
    # PR 3: infatuation's recorded source (-1 none). The pinned historical corpus has five ATTRACT cells (game row 27,
    # steps 80, 98, 118, 140 and 165), all terminal with no seat requested; none of its 657 decisions is affected.
    'state.attract_source': make_added_leaf('state.attract_source', (2, 6), 'int32', -1),
    # Gen 3 wave 1. W04 side conditions (gpu_engine/state.py: sideConditions[id].duration per side, 0 when absent):
    'state.reflect_counter': make_added_leaf('state.reflect_counter', (2,), 'int32', 0),
    'state.light_screen_counter': make_added_leaf('state.light_screen_counter', (2,), 'int32', 0),
    'state.safeguard_counter': make_added_leaf('state.safeguard_counter', (2,), 'int32', 0),
    'state.mist_counter': make_added_leaf('state.mist_counter', (2,), 'int32', 0),
    # W03b: saved suspended-turn copy of the random_power stream; 0 whenever no turn is suspended.
    'state.random_power_draws': make_added_leaf('state.random_power_draws', (2,), 'int32', 0),
    # W13: saved suspended-turn copy of the residual_ties stream (battle-level [B,8]); 0 whenever no turn is suspended.
    'state.residual_tie_draws': make_added_leaf('state.residual_tie_draws', (8,), 'int32', 0),
    # Gen 3 wave 2. W05: saved suspended-turn copy of the multihit stream (per lane [2,20]); 0 whenever no turn is
    # suspended.
    'state.multihit_draws': make_added_leaf('state.multihit_draws', (2, 20), 'int32', 0),
    # Gen 3 wave 3. W08: each side's futuremove slot (turns left, move, stored damage, the user's party index; -1 without
    # a slot) and the saved suspended-turn copy of the delayed_accuracy stream; 0 whenever no turn is suspended.
    'state.future_counter': make_added_leaf('state.future_counter', (2,), 'int32', 0),
    'state.future_move': make_added_leaf('state.future_move', (2,), 'int32', 0),
    'state.future_damage': make_added_leaf('state.future_damage', (2,), 'int32', 0),
    'state.future_source': make_added_leaf('state.future_source', (2,), 'int32', -1),
    'state.delayed_accuracy_draws': make_added_leaf('state.delayed_accuracy_draws', (2,), 'int32', 0),
    # W12: the active's runMove count since its switch-in. A historical snapshot predates it: 0 is a fill, not the count.
    'state.active_move_actions': make_added_leaf('state.active_move_actions', (2,), 'int32', 0),
    # Gen 3 wave 4. W16 (M09d): per-mon Stockpile layers [2,6]; 0 for every mon of a game that never used Stockpile, so
    # every snapshot recorded before W16 fills it exactly.
    'state.stockpile_layers': make_added_leaf('state.stockpile_layers', (2, 6), 'int32', 0),
    # Gen 3 wave 5. W06 (M03): the ten lock leaves, neutral = no lock (bide_source -1, every other leaf 0). Exact for
    # every older generation: no engine before W06 admitted an M03 move, so no slot was live; a lone charge or recharge
    # answerer with stamp 0 stays the oldest. A historical state whose zero stamps cannot order its answerers (live
    # charge_move AND recharge_counter on one mon) is refused by load_snapshot.
    'state.locked_move': make_added_leaf('state.locked_move', (2, 6, 5), 'int32', 0),
    'state.locked_counter': make_added_leaf('state.locked_counter', (2, 6, 5), 'int32', 0),
    'state.locked_aux': make_added_leaf('state.locked_aux', (2, 6, 5), 'int32', 0),
    'state.bide_damage': make_added_leaf('state.bide_damage', (2, 6), 'int32', 0),
    'state.bide_source': make_added_leaf('state.bide_source', (2, 6), 'int32', -1),
    'state.locked_stamp': make_added_leaf('state.locked_stamp', (2, 6, 5), 'int32', 0),
    'state.lock_clock': make_added_leaf('state.lock_clock', (2, 6), 'int32', 0),
    'state.charge_stamp': make_added_leaf('state.charge_stamp', (2, 6), 'int32', 0),
    'state.recharge_stamp': make_added_leaf('state.recharge_stamp', (2, 6), 'int32', 0),
    # The saved suspended-turn copy of ChanceInputs.lock_fatigue; 0 whenever no turn is suspended.
    'state.lock_fatigue_draws': make_added_leaf('state.lock_fatigue_draws', (2,), 'int32', 0),
    # Gen 3 wave 6. W19: nature, immutable constructor metadata (0 = '_none'; loaded only for battles holding an I2
    # berry). The fill 0 is admitted only where no I2 berry is held (HISTORICAL_I2_NATURE_REFUSAL).
    'state.nature': make_added_leaf('state.nature', (2, 6), 'int32', 0),
    # W19: saved suspended-turn copy of the item_pick stream; 0 whenever no turn is suspended.
    'state.item_pick_draws': make_added_leaf('state.item_pick_draws', (2,), 'int32', 0),
    # Gen 3 batch W10 (M08): Taunt's and Disable's remaining turns and Disable's recorded canonical id (0 = none).
    # Zero-filled for older generations only where demonstrably inactive (_refuse_unrepresentable_restrictions).
    'state.taunt_counter': make_added_leaf('state.taunt_counter', (2, 6), 'int32', 0),
    'state.disable_counter': make_added_leaf('state.disable_counter', (2, 6), 'int32', 0),
    'state.disable_move': make_added_leaf('state.disable_move', (2, 6), 'int32', 0),
    # W11 (M09a): Lock-On / Mind Reader's remaining duration (0 none) and locked target party index (-1 none), per mon.
    # A historical layout fills the empty pair, and load_snapshot refuses one whose volatile carries the LOCK_ON bit.
    'state.lock_on_counter': make_added_leaf('state.lock_on_counter', (2, 6), 'int32', 0),
    'state.lock_on_target': make_added_leaf('state.lock_on_target', (2, 6), 'int32', -1),
    # Gen 3 batch W17. Fury Cutter's multiplier and turn count: 0 without the volatile, and no earlier engine admitted the
    # move. The party order (gate G1): a snapshot from before it does not record its installations, so the fill is the
    # explicit UNAVAILABLE row, all -1 (party_order.POISON), never the identity order: party_order.valid refuses it, and
    # so does every mechanics reader. The encoder, a snapshot's only consumer, does not read the leaf. A recorded order,
    # including the identity, is therefore never neutral: snapshot_digest hashes it.
    'state.fury_cutter_mult': make_added_leaf('state.fury_cutter_mult', (2, 6), 'int32', 0),
    'state.fury_cutter_turns': make_added_leaf('state.fury_cutter_turns', (2, 6), 'int32', 0),
    'state.party_order': make_added_leaf('state.party_order', (2, 6), 'int32', -1),
    # Gen 3 batch W21 (I4). The battle-wide Quick Claw draw (per lane a scalar; -1 no roll) and the saved suspended-turn
    # copy of the held_extra stream (per lane [2,15]; 0 whenever no turn is suspended). No earlier engine read either.
    'state.quick_claw_draw': make_added_leaf('state.quick_claw_draw', (), 'int32', -1),
    'state.held_extra_draws': make_added_leaf('state.held_extra_draws', (2, 15), 'int32', 0),
    # Gen 3 batch W18 (G8): saved suspended-turn copy of the crit_third stream (per lane [2,6]); 0 whenever no turn is
    # suspended. A historical root fills it neutral only through the storage readers' own refusal rules
    # (finite_gameplay_comparison.no_crit_third: a FOCUS_ENERGY bit without the copy refuses).
    'state.crit_third_draws': make_added_leaf('state.crit_third_draws', (2, 6), 'int32', 0),
    # Gen 3 batch W24 (M10): persistent per-position lastItem (per lane [2]; 0 = none). Filled for older layouts ONLY
    # where zero eat / use history is established (refuse_historical_last_item), and marked on the loaded Snapshot so it
    # is never restamped as current or used as a replay root (refuse_last_item_fill).
    'state.last_item': make_added_leaf('state.last_item', (2,), 'int32', 0),
    # Gen 3 batch W26 (M13). mimic_restore -1 (no Mimic overwrite), last_used_move / last_used_type 0 (no lastMoveUsed) and
    # conversion_type_draws 0 are exact for a historical snapshot: no earlier engine dispatched Mimic, Conversion or
    # Conversion 2. pp_ups 0 is an INACTIVE fill: the leaf has no engine reader in this tree; its first reader (Leppa's
    # cap) must refuse a historical snapshot or rebuild the leaf from constructor provenance.
    'state.mimic_restore': make_added_leaf('state.mimic_restore', (2, 6, 4), 'int8', -1),
    'state.pp_ups': make_added_leaf('state.pp_ups', (2, 6, 4), 'int8', 0),
    'state.last_used_move': make_added_leaf('state.last_used_move', (2, 6), 'int32', 0),
    'state.last_used_type': make_added_leaf('state.last_used_type', (2, 6), 'int8', 0),
    'state.conversion_type_draws': make_added_leaf('state.conversion_type_draws', (2,), 'int32', 0),
    # Gen 3 batch W27: saved suspended-turn copy of the bounce_accuracy stream ([B,2], indexed by the Magic Coat holder); 0
    # whenever no turn is suspended, and on every earlier generation (no Magic Coat before W27).
    'state.bounce_accuracy_draws': make_added_leaf('state.bounce_accuracy_draws', (2,), 'int32', 0),
    # Gen 3 batch W25: Mirror Move's attackedBy record (moves 0, sources -1 when empty). A default on an older snapshot
    # is neutral, not that battle's history; only Mirror Move reads it. Then the two caller streams' saved copies, 0 unless suspended.
    'state.last_attacked_move': make_added_leaf('state.last_attacked_move', (2, 6), 'int32', 0),
    'state.last_attacker': make_added_leaf('state.last_attacker', (2, 6), 'int32', -1),
    'state.prev_attacked_move': make_added_leaf('state.prev_attacked_move', (2, 6), 'int32', 0),
    'state.prev_attacker': make_added_leaf('state.prev_attacker', (2, 6), 'int32', -1),
    'state.caller_pick_draws': make_added_leaf('state.caller_pick_draws', (2,), 'int32', 0),
    'state.metronome_draws': make_added_leaf('state.metronome_draws', (2,), 'int32', 0),
}))

SNAPSHOT_SCHEMAS = validate_snapshot_schemas(MappingProxyType({
    LEGACY_SNAPSHOT_SCHEMA: make_snapshot_schema(LEGACY_SNAPSHOT_SCHEMA, (
        'state.active_move_actions', 'state.attract_source', 'state.bide_damage', 'state.bide_source',
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.charge_stamp', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.delayed_accuracy_draws', 'state.disable_counter', 'state.disable_move',
        'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.future_counter', 'state.future_damage',
        'state.future_move', 'state.future_source', 'state.held_extra_draws', 'state.item_pick_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
        'state.last_used_type', 'state.light_screen_counter', 'state.lock_clock', 'state.lock_fatigue_draws',
        'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux', 'state.locked_counter',
        'state.locked_move', 'state.locked_stamp', 'state.metronome_draws', 'state.mimic_restore',
        'state.mist_counter', 'state.multihit_draws', 'state.nature', 'state.party_order', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker', 'state.queued_run_switch', 'state.queued_switch_target',
        'state.quick_claw_draw', 'state.random_power_draws', 'state.recharge_stamp', 'state.reflect_counter',
        'state.residual_tie_draws', 'state.safeguard_counter', 'state.stockpile_layers', 'state.taunt_counter')),
    V2_SNAPSHOT_SCHEMA: make_snapshot_schema(V2_SNAPSHOT_SCHEMA, (
        'state.active_move_actions', 'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws',
        'state.caller_pick_draws', 'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws',
        'state.delayed_accuracy_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.future_counter', 'state.future_damage', 'state.future_move',
        'state.future_source', 'state.held_extra_draws', 'state.item_pick_draws', 'state.last_attacked_move',
        'state.last_attacker', 'state.last_item', 'state.last_used_move', 'state.last_used_type',
        'state.light_screen_counter', 'state.lock_clock', 'state.lock_fatigue_draws', 'state.lock_on_counter',
        'state.lock_on_target', 'state.locked_aux', 'state.locked_counter', 'state.locked_move', 'state.locked_stamp',
        'state.metronome_draws', 'state.mimic_restore', 'state.mist_counter', 'state.multihit_draws', 'state.nature',
        'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw', 'state.random_power_draws', 'state.recharge_stamp', 'state.reflect_counter',
        'state.residual_tie_draws', 'state.safeguard_counter', 'state.stockpile_layers', 'state.taunt_counter')),
    V3_SNAPSHOT_SCHEMA: make_snapshot_schema(V3_SNAPSHOT_SCHEMA, (
        'state.active_move_actions', 'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws',
        'state.caller_pick_draws', 'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws',
        'state.delayed_accuracy_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.future_counter', 'state.future_damage', 'state.future_move',
        'state.future_source', 'state.held_extra_draws', 'state.item_pick_draws', 'state.last_attacked_move',
        'state.last_attacker', 'state.last_item', 'state.last_used_move', 'state.last_used_type', 'state.lock_clock',
        'state.lock_fatigue_draws', 'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux',
        'state.locked_counter', 'state.locked_move', 'state.locked_stamp', 'state.metronome_draws',
        'state.mimic_restore', 'state.multihit_draws', 'state.nature', 'state.party_order', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker', 'state.quick_claw_draw', 'state.recharge_stamp',
        'state.stockpile_layers', 'state.taunt_counter')),
    V4_SNAPSHOT_SCHEMA: make_snapshot_schema(V4_SNAPSHOT_SCHEMA, (
        'state.active_move_actions', 'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws',
        'state.caller_pick_draws', 'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws',
        'state.delayed_accuracy_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.future_counter', 'state.future_damage', 'state.future_move',
        'state.future_source', 'state.held_extra_draws', 'state.item_pick_draws', 'state.last_attacked_move',
        'state.last_attacker', 'state.last_item', 'state.last_used_move', 'state.last_used_type', 'state.lock_clock',
        'state.lock_fatigue_draws', 'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux',
        'state.locked_counter', 'state.locked_move', 'state.locked_stamp', 'state.metronome_draws',
        'state.mimic_restore', 'state.nature', 'state.party_order', 'state.pp_ups', 'state.prev_attacked_move',
        'state.prev_attacker', 'state.quick_claw_draw', 'state.recharge_stamp', 'state.stockpile_layers',
        'state.taunt_counter')),
    V5_SNAPSHOT_SCHEMA: make_snapshot_schema(V5_SNAPSHOT_SCHEMA, (
        'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws', 'state.caller_pick_draws',
        'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws', 'state.disable_counter',
        'state.disable_move', 'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.held_extra_draws',
        'state.item_pick_draws', 'state.last_attacked_move', 'state.last_attacker', 'state.last_item',
        'state.last_used_move', 'state.last_used_type', 'state.lock_clock', 'state.lock_fatigue_draws',
        'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux', 'state.locked_counter',
        'state.locked_move', 'state.locked_stamp', 'state.metronome_draws', 'state.mimic_restore', 'state.nature',
        'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw', 'state.recharge_stamp', 'state.stockpile_layers', 'state.taunt_counter')),
    V6_SNAPSHOT_SCHEMA: make_snapshot_schema(V6_SNAPSHOT_SCHEMA, (
        'state.bide_damage', 'state.bide_source', 'state.bounce_accuracy_draws', 'state.caller_pick_draws',
        'state.charge_stamp', 'state.conversion_type_draws', 'state.crit_third_draws', 'state.disable_counter',
        'state.disable_move', 'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.held_extra_draws',
        'state.item_pick_draws', 'state.last_attacked_move', 'state.last_attacker', 'state.last_item',
        'state.last_used_move', 'state.last_used_type', 'state.lock_clock', 'state.lock_fatigue_draws',
        'state.lock_on_counter', 'state.lock_on_target', 'state.locked_aux', 'state.locked_counter',
        'state.locked_move', 'state.locked_stamp', 'state.metronome_draws', 'state.mimic_restore', 'state.nature',
        'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw', 'state.recharge_stamp', 'state.taunt_counter')),
    V7_SNAPSHOT_SCHEMA: make_snapshot_schema(V7_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.held_extra_draws', 'state.item_pick_draws', 'state.last_attacked_move',
        'state.last_attacker', 'state.last_item', 'state.last_used_move', 'state.last_used_type',
        'state.lock_on_counter', 'state.lock_on_target', 'state.metronome_draws', 'state.mimic_restore',
        'state.nature', 'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw', 'state.taunt_counter')),
    V8_SNAPSHOT_SCHEMA: make_snapshot_schema(V8_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.disable_counter', 'state.disable_move', 'state.fury_cutter_mult',
        'state.fury_cutter_turns', 'state.held_extra_draws', 'state.last_attacked_move', 'state.last_attacker',
        'state.last_item', 'state.last_used_move', 'state.last_used_type', 'state.lock_on_counter',
        'state.lock_on_target', 'state.metronome_draws', 'state.mimic_restore', 'state.party_order', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker', 'state.quick_claw_draw', 'state.taunt_counter')),
    V9_SNAPSHOT_SCHEMA: make_snapshot_schema(V9_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.held_extra_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
        'state.last_used_type', 'state.lock_on_counter', 'state.lock_on_target', 'state.metronome_draws',
        'state.mimic_restore', 'state.party_order', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw')),
    V10_SNAPSHOT_SCHEMA: make_snapshot_schema(V10_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.fury_cutter_mult', 'state.fury_cutter_turns', 'state.held_extra_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
        'state.last_used_type', 'state.metronome_draws', 'state.mimic_restore', 'state.party_order', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker', 'state.quick_claw_draw')),
    V11_SNAPSHOT_SCHEMA: make_snapshot_schema(V11_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.held_extra_draws', 'state.last_attacked_move', 'state.last_attacker',
        'state.last_item', 'state.last_used_move', 'state.last_used_type', 'state.metronome_draws',
        'state.mimic_restore', 'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker',
        'state.quick_claw_draw')),
    V12_SNAPSHOT_SCHEMA: make_snapshot_schema(V12_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.crit_third_draws', 'state.last_attacked_move', 'state.last_attacker', 'state.last_item',
        'state.last_used_move', 'state.last_used_type', 'state.metronome_draws', 'state.mimic_restore',
        'state.pp_ups', 'state.prev_attacked_move', 'state.prev_attacker')),
    V13_SNAPSHOT_SCHEMA: make_snapshot_schema(V13_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
        'state.last_used_type', 'state.metronome_draws', 'state.mimic_restore', 'state.pp_ups',
        'state.prev_attacked_move', 'state.prev_attacker')),
    V14_SNAPSHOT_SCHEMA: make_snapshot_schema(V14_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
        'state.last_attacked_move', 'state.last_attacker', 'state.last_used_move', 'state.last_used_type',
        'state.metronome_draws', 'state.mimic_restore', 'state.pp_ups', 'state.prev_attacked_move',
        'state.prev_attacker')),
    V15_SNAPSHOT_SCHEMA: make_snapshot_schema(V15_SNAPSHOT_SCHEMA, (
        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.last_attacked_move', 'state.last_attacker',
        'state.metronome_draws', 'state.prev_attacked_move', 'state.prev_attacker')),
    V16_SNAPSHOT_SCHEMA: make_snapshot_schema(V16_SNAPSHOT_SCHEMA, (
        'state.caller_pick_draws', 'state.last_attacked_move', 'state.last_attacker', 'state.metronome_draws',
        'state.prev_attacked_move', 'state.prev_attacker')),
    CURRENT_SNAPSHOT_SCHEMA: make_snapshot_schema(CURRENT_SNAPSHOT_SCHEMA, ()),
}), ADDED_LEAVES)

TRUSTED_HISTORICAL_FIXTURES = validate_trusted_historical_fixtures(MappingProxyType({
    'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9': make_trusted_historical_fixture(
        'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9', LEGACY_SNAPSHOT_SCHEMA),
}), SNAPSHOT_SCHEMAS, ADDED_LEAVES)


def _leaf_shape_dtype(leaf, what):
    """Return ``(tuple(shape), np.dtype(dtype))`` for an array or ShapeDtypeStruct template leaf, refusing others."""
    shape = getattr(leaf, 'shape', None)
    dtype = getattr(leaf, 'dtype', None)
    if shape is None or dtype is None:
        raise Refused(f'{what}: expected array or ShapeDtypeStruct with shape and dtype, got {type(leaf).__name__}')
    return tuple(shape), np.dtype(dtype)


def _expected_tree_batch(entries, snap_batch, *, what='snapshot'):
    """Determine the required positive batch dimension for registered extension leaves in one state/public tree,
    refusing empty or inconsistent batch dimensions across the tree and surrounding snapshot."""
    if not any(ext_path is not None for ext_path, _ in entries):
        return None
    batches = set()
    if snap_batch is not None:
        if snap_batch <= 0:
            raise Refused(f'{what}: snapshot batch dimension must be positive, got {snap_batch}')
        batches.add(snap_batch)
    for ext_path, shape in entries:
        if ext_path is None and len(shape) >= 1:
            if shape[0] <= 0:
                raise Refused(f'{what}: state/public leaf batch dimension must be positive, got shape {shape}')
            batches.add(int(shape[0]))
    if len(batches) > 1:
        raise Refused(f'{what}: inconsistent batch dimensions {sorted(batches)} in tree containing extension leaves')
    if batches:
        return next(iter(batches))
    for ext_path, shape in entries:
        if ext_path is not None:
            if len(shape) < 1 or shape[0] <= 0:
                raise Refused(f'{what}: extension leaf {ext_path}: batch dimension must be positive, got shape {shape}')
            return int(shape[0])
    return None


def _validate_extension_shape_dtype(leaf_path, shape, dtype, spec, *, expected_batch=None, what='extension leaf'):
    """Verify a registered extension leaf (runtime array or template leaf) has its exact registered dtype, exact shape
    suffix, positive leading batch dimension, and (when known) matches the surrounding state/snapshot batch size."""
    shape = tuple(shape)
    actual_dtype = np.dtype(dtype)
    if actual_dtype != np.dtype(spec.dtype):
        raise Refused(
            f'{what} {leaf_path}: expected registered dtype {spec.dtype}, got {actual_dtype}')
    if len(shape) != 1 + len(spec.shape_suffix) or shape[1:] != spec.shape_suffix:
        raise Refused(
            f'{what} {leaf_path}: expected shape (B, *{spec.shape_suffix}), got {shape}')
    if shape[0] <= 0:
        raise Refused(
            f'{what} {leaf_path}: batch dimension must be positive, got shape {shape}')
    if expected_batch is not None:
        if expected_batch <= 0 or shape[0] != expected_batch:
            raise Refused(
                f'{what} {leaf_path}: batch dimension {shape[0]} disagrees with surrounding batch '
                f'{expected_batch}')


def _validate_extension_array(leaf_path, array, spec, *, expected_batch=None):
    """Verify a registered extension leaf's runtime array has its exact registered dtype, exact shape suffix, positive
    leading batch dimension, and (when known) matches the surrounding state/snapshot batch size."""
    _validate_extension_shape_dtype(
        leaf_path, array.shape, array.dtype, spec, expected_batch=expected_batch, what='extension leaf')


def _is_neutral_added_leaf(leaf_path, array, registry=None, *, expected_batch=None):
    """True iff ``leaf_path`` is registered in ``ADDED_LEAVES`` and every element equals its registered neutral fill
    value. Refuses (``Refused``) a registered extension leaf whose dtype, shape suffix, or batch dimension disagrees
    with its declaration or surrounding state/snapshot."""
    reg = validate_added_leaves(ADDED_LEAVES if registry is None else registry)
    spec = reg.get(leaf_path)
    if spec is None:
        return False
    validate_added_leaf(spec)
    _validate_extension_array(leaf_path, array, spec, expected_batch=expected_batch)
    return bool(np.all(array == spec.fill))


def refuse_missing_i2_nature(states, item_table, *, what='snapshot'):
    """Gen 3 batch W19. Refuse, by HISTORICAL_I2_NATURE_REFUSAL, any state in which a battle holds an I2 berry
    (``item_table``'s i2_heal / i2_flavour columns) while any member of that battle, on either side (Trick can hand the
    berry to any of them), has no known nature: 0 (no record), a negative id, or an id past the table's nature vocabulary
    (``nature_minus``; the 25 Gen 3 natures where the table has no such column). A historical layout from before v8 (v1 to
    v7) neutral-fills ``state.nature`` with 0, which is not a nature: the constructor loads a verified nature for every
    member of an I2 battle (berries.verify_nature_provenance), so 0 there means the real nature is unavailable. No neutral
    nature is invented. ``item_table`` None (no I2 columns) checks nothing."""
    if item_table is None or getattr(item_table, 'i2_heal', None) is None:
        return
    i2 = (np.asarray(item_table.i2_heal) > 0) | (np.asarray(item_table.i2_flavour) > 0)
    if not i2.any():
        return
    minus = getattr(item_table, 'nature_minus', None)
    if minus is None:
        from .berries import NATURE_MINUS
        size = 1 + len(NATURE_MINUS)   # id 0 is '_none'
    else:
        size = int(np.asarray(minus).shape[0])
    for index, state in enumerate(states):
        items = np.asarray(getattr(state, 'item'))
        nature = np.asarray(getattr(state, 'nature'))
        inside = (items >= 0) & (items < i2.shape[0])
        holders = np.where(inside, i2[np.clip(items, 0, i2.shape[0] - 1)], False)
        battles = holders.reshape(items.shape[0], -1).any(axis=-1)
        # Gen 3 batch W24 (reviewer ruling, nature gate): an I2 berry present only in a position's last_item can become
        # live again through Recycle, so it needs the same verified nature as a held one. The leaf is read directly: a
        # state without it cannot rule out a recyclable I2 berry and is refused by name (every loaded snapshot carries
        # it; load_snapshot fills a historical one only with zero-history provenance).
        if 'last_item' not in getattr(state, '_fields', ()):
            raise Refused(f'{HISTORICAL_I2_NATURE_REFUSAL}: {what} state {index} carries no last_item leaf, so a '
                          'recyclable I2 berry cannot be ruled out')
        last = np.asarray(state.last_item)
        recyclable = np.where((last >= 0) & (last < i2.shape[0]), i2[np.clip(last, 0, i2.shape[0] - 1)], False)
        battles = battles | recyclable.reshape(items.shape[0], -1).any(axis=-1)
        if battles.any() and np.any((nature[battles] <= 0) | (nature[battles] >= size)):
            raise Refused(f'{HISTORICAL_I2_NATURE_REFUSAL}: {what} state {index} holds an I2 berry but a member carries '
                          'no known nature (historical layout, unrecorded or out-of-vocabulary nature); no neutral '
                          'nature is invented')


def metadata_digest(metadata):
    """sha256 of the canonical JSON of a world's metadata: what a recorded snapshot's identity stores as
    ``metadata_sha256`` (table_gate_world.World.identity)."""
    import json
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def refuse_historical_last_item(states, identity=None, world_metadata=None, *, what='historical snapshot'):
    """Gen 3 batch W24 (reviewer ruling C1, addendum item 4). Refuse, by HISTORICAL_LAST_ITEM_REFUSAL, a historical
    layout's missing state.last_item unless provenance establishes zero eat / use history (the test of
    finite_gameplay_comparison.zero_last_item_history):
    - ``world_metadata`` is the world the snapshot itself records (its canonical digest equals the snapshot identity's
      ``metadata_sha256``) and its item vocabulary names no item some handler eats or uses
      (item_transfer.CONSUMED_ITEMS, items.ItemTable.consumed's rule), so no lastItem can ever have been written; or
    - every row of every state is a fresh initialisation: turn 0 and either before its initial entry (all
      entry_pending) or a never-started template (done at turn 0).
    A vocabulary the snapshot does not record (no digest, or another digest) is refused by name: a caller's table or
    vocabulary is evidence only when bound to the snapshot's own identity. A bound vocabulary with an eaten or used item
    proves nothing, and the fresh-row test decides. The items held now are never evidence. A state without turn /
    entry_pending / done establishes nothing."""
    if world_metadata is not None:
        recorded = identity.get('metadata_sha256') if isinstance(identity, dict) else None
        try:
            bound = type(recorded) is str and metadata_digest(world_metadata) == recorded
            names = list(world_metadata['vocabulary']['items']) if bound else None
        except (KeyError, TypeError, ValueError) as error:
            raise Refused(f'{HISTORICAL_LAST_ITEM_REFUSAL}: {what}: the given world metadata has no canonical digest '
                          f'or item vocabulary ({error})') from error
        if not bound:
            raise Refused(f'{HISTORICAL_LAST_ITEM_REFUSAL}: {what}: the given world metadata is not the world this '
                          f'snapshot records (identity metadata_sha256 {recorded!r}); a vocabulary not bound to the '
                          'snapshot proves nothing')
        from . import item_transfer
        # Compare normalised ids: a recorded vocabulary may hold display names ("Lum Berry"), which the world
        # normalises the same way (table_gate_world._id), and a raw comparison would miss them.
        ids = {''.join(c for c in str(name).lower() if c.isalnum()) for name in names}
        if not any(name in item_transfer.CONSUMED_ITEMS for name in ids):
            return
    for index, state in enumerate(states):
        fields = getattr(state, '_fields', ())
        if not all(name in fields for name in ('turn', 'entry_pending', 'done')):
            raise Refused(f'{HISTORICAL_LAST_ITEM_REFUSAL}: {what} state {index} carries no turn / entry_pending / '
                          'done, so zero eat / use history cannot be established')
        turn = np.asarray(state.turn).reshape(-1)
        entry = np.asarray(state.entry_pending).reshape(turn.shape[0], -1)
        done = np.asarray(state.done).reshape(-1)
        if not np.all((turn == 0) & (np.all(entry, axis=-1) | done)):
            raise Refused(f'{HISTORICAL_LAST_ITEM_REFUSAL}: {what} state {index} stored no last_item and its '
                          'provenance does not establish zero eat / use history (a started battle, and no world '
                          'metadata bound to the snapshot proving no item is ever eaten or used); no lastItem is '
                          'invented')


# Gen 3 batch W24 (review round 2): every state.last_item array a historical load filled, by object identity (id ->
# weak reference; the entry leaves with the array). Snapshot.__post_init__ and refuse_last_item_fill read it, so the fill
# mark survives a Snapshot rebuilt from a filled load's parts. A copy of the array is not marked.
_FILLED_LAST_ITEM = {}


def _mark_filled_last_item(states):
    for state in states:
        array = state.last_item
        key = id(array)
        _FILLED_LAST_ITEM[key] = weakref.ref(array, lambda _ref, key=key: _FILLED_LAST_ITEM.pop(key, None))


def _carries_filled_last_item(states):
    try:
        states = tuple(states)
    except TypeError:
        return False
    for state in states:
        if 'last_item' not in getattr(state, '_fields', ()):
            continue   # a state without the leaf carries no filled one
        array = state.last_item
        ref = _FILLED_LAST_ITEM.get(id(array))
        if ref is not None and ref() is array:
            return True
    return False


def refuse_last_item_fill(snap, *, what='snapshot'):
    """Gen 3 batch W24 (reviewer ruling C1). Refuse, by HISTORICAL_LAST_ITEM_REFUSAL, a snapshot whose state.last_item
    a historical load filled (Snapshot.historical_fills, or a state whose last_item is a registered filled array, so a
    mark dropped from a rebuilt or edited Snapshot still refuses): it is never restamped as the current layout
    (save_snapshot) and never a replay root. Any consumer that steps a loaded snapshot's states must call this first; no
    path in this module steps a loaded snapshot (snapshot() replays a recording)."""
    if 'state.last_item' in tuple(snap.historical_fills) or _carries_filled_last_item(snap.states):
        raise Refused(f'{HISTORICAL_LAST_ITEM_REFUSAL}: {what}: this snapshot was loaded from a historical layout '
                      'whose last_item was filled; it is neither saved as the current layout nor used as a replay root')


_RESTRICTION_LEAVES = ('state.taunt_counter', 'state.disable_counter', 'state.disable_move')
_RESTRICTION_BITS = (1 << 20) | (1 << 21) | (1 << 22)   # TORMENT, IMPRISON, GRUDGE (gpu_engine/restrictions.py)


def _refuse_unrepresentable_restrictions(state, omitted, step):
    """Gen 3 batch W10: a historical snapshot (one omitting the three restriction leaves) zero-fills them, which is
    exact only when no restriction was live, so no engine before W10 could have written one. A step that carries a
    disabled slot (whose recorded canonical id cannot be rebuilt from the slots, P11) or any of bits 20-22 needs a real
    value and is REFUSED instead of being given an invented one."""
    if not omitted.intersection(_RESTRICTION_LEAVES):
        return
    disabled = getattr(state, 'disabled', None)
    volatile = getattr(state, 'volatile', None)
    if disabled is not None and np.any(np.asarray(disabled)):
        raise Refused(f'stored snapshot step {step}: historical disabled slot without a recorded disable_move (W10)')
    if volatile is not None and np.any(np.asarray(volatile).astype(np.int64) & _RESTRICTION_BITS):
        raise Refused(f'stored snapshot step {step}: historical torment/imprison/grudge bit (20-22) predates W10')


def load_snapshot(path, state_template, public_template, *, expected_schema=None, item_table=None, world_metadata=None):
    """(Snapshot, identity) of a saved npz (_load_snapshot) with ``historical_fills`` naming the registered leaves the
    load filled. Gen 3 batch W24: a historical layout's missing state.last_item is admitted only with zero-history
    provenance (refuse_historical_last_item: fresh rows, or ``world_metadata`` whose digest is the snapshot identity's
    ``metadata_sha256`` and whose item vocabulary names no eaten or used item), else refused by
    HISTORICAL_LAST_ITEM_REFUSAL. ``item_table`` feeds only W19's nature gate (refuse_missing_i2_nature)."""
    fills = []
    snap, identity = _load_snapshot(path, state_template, public_template, expected_schema=expected_schema,
                                    item_table=item_table, world_metadata=world_metadata, fills=fills)
    if fills:
        snap = Snapshot(snap.steps, snap.requested, snap.states, snap.publics, tuple(sorted(fills)))
    return snap, identity


def _load_snapshot(path, state_template, public_template, *, expected_schema, item_table, world_metadata, fills):
    """(Snapshot, identity) of a saved npz; ``fills`` (a list) receives the registered leaves this load filled. The templates (e.g. jax.eval_shape of the initialisation) give the tree
    structure and must carry ALL registered ``ADDED_LEAVES`` paths (including historical omitted leaves to be filled)
    with shapes, dtypes and positive consistent batch dimensions matching their declarations. By default
    (``expected_schema=None``) ``CURRENT_SNAPSHOT_SCHEMA`` is required unless the file's byte-complete stored digest
    matches a registered ``TRUSTED_HISTORICAL_FIXTURES`` pin; an explicit ``expected_schema`` binds the required layout
    externally instead of trusting the file's replaceable header. At every step the stored extension-path set must equal
    ``ADDED_LEAVES - schema.omitted_leaves`` and every present extension array is validated directly against its
    ``ADDED_LEAVES`` declaration as well as the template. With ``item_table`` (the engine's items table), a snapshot of
    any generation in which an I2 berry would need a nature that is neutral-filled, unrecorded or out of vocabulary is
    refused (``refuse_missing_i2_nature``)."""
    import json
    registry = validate_added_leaves(ADDED_LEAVES)
    schemas = validate_snapshot_schemas(SNAPSHOT_SCHEMAS, registry)
    fixtures = validate_trusted_historical_fixtures(TRUSTED_HISTORICAL_FIXTURES, schemas, registry)
    with np.load(path, allow_pickle=False) as data:
        stored = {k: data[k] for k in data.files}
    file_sha = _stored_fixture_digest(stored)
    if 'identity' not in stored or 'steps' not in stored or 'requested' not in stored:
        raise Refused('stored snapshot is missing required top-level metadata (identity, steps, or requested)')
    try:
        identity = json.loads(stored.pop('identity').tobytes())
    except (ValueError, UnicodeDecodeError) as error:
        raise Refused(f'stored snapshot identity JSON is malformed: {error}') from None
    if expected_schema is not None:
        effective_expected = get_snapshot_schema(expected_schema).name
    elif file_sha in fixtures:
        effective_expected = validate_trusted_historical_fixture(fixtures[file_sha]).schema_name
    else:
        effective_expected = CURRENT_SNAPSHOT_SCHEMA
    schema_rec = _resolve_snapshot_schema(identity, schemas, registry, expected_schema=effective_expected)
    all_registered = frozenset(registry)
    omitted = frozenset(schema_rec.omitted_leaves)
    expected_present_ext = all_registered - omitted
    steps, requested = stored.pop('steps'), stored.pop('requested')
    steps_arr = np.asarray(steps)
    req_arr = np.asarray(requested)
    if steps_arr.ndim != 1 or len(steps_arr) <= 0:
        raise Refused(f'stored snapshot steps must be a non-empty 1-D array, got shape {steps_arr.shape}')
    if req_arr.ndim < 2 or req_arr.shape[0] != len(steps_arr):
        raise Refused(
            f'stored snapshot requested shape {req_arr.shape} disagrees with {len(steps_arr)} step(s)')
    snap_batch = int(req_arr.shape[1])
    if snap_batch <= 0:
        raise Refused(f'stored snapshot batch dimension must be positive, got {snap_batch}')

    template_parts = []
    template_ext_paths = set()
    for prefix, template in (('state', state_template), ('public', public_template)):
        paths, tree_def = jax.tree_util.tree_flatten_with_path(template)
        entries = []
        for path_obj, leaf in paths:
            rel = jax.tree_util.keystr(path_obj)
            leaf_path = f'{prefix}{rel}'
            leaf_shape, leaf_dtype = _leaf_shape_dtype(leaf, f'template {prefix} leaf {rel}')
            ext_path = leaf_path if leaf_path in registry else None
            if ext_path is not None:
                template_ext_paths.add(ext_path)
            entries.append((rel, leaf_path, ext_path, leaf_shape, leaf_dtype))
        tpl_batch = _expected_tree_batch(
            [(ext_path, leaf_shape) for _, _, ext_path, leaf_shape, _ in entries],
            snap_batch, what=f'template {prefix}')
        for rel, leaf_path, ext_path, leaf_shape, leaf_dtype in entries:
            if ext_path is not None:
                spec = validate_added_leaf(registry[ext_path])
                _validate_extension_shape_dtype(
                    ext_path, leaf_shape, leaf_dtype, spec,
                    expected_batch=tpl_batch, what=f'template {prefix} leaf (ADDED_LEAVES)')
        template_parts.append((prefix, entries, tree_def))
    if template_ext_paths != all_registered:
        missing_tpl = sorted(all_registered - template_ext_paths)
        raise Refused(
            f'template lacks registered extension leaf(s) {missing_tpl} required by schema {schema_rec.name!r}')

    states, publics = [], []
    for k in range(len(steps_arr)):
        stored_step_ext = frozenset(lp for lp in all_registered if f'{k}/{lp}' in stored)
        forbidden_present = sorted(stored_step_ext & omitted)
        if forbidden_present:
            raise Refused(
                f'stored snapshot claims schema {schema_rec.name!r} (which omits {forbidden_present}), '
                f'but {k}/{forbidden_present[0]} is present (partial or mismatched layout)')
        missing_ext = sorted(expected_present_ext - stored_step_ext)
        if missing_ext:
            raise Refused(
                f'stored snapshot under schema {schema_rec.name!r} is missing required leaf {k}/{missing_ext[0]} '
                f'(expected extension set {sorted(expected_present_ext)})')

        trees = []
        by_path = {}   # Gen 3 batch W06: this step's state leaves by full path, for the lock-order check below
        for prefix, entries, tree_def in template_parts:
            step_values = []
            for rel, leaf_path, ext_path, leaf_shape, leaf_dtype in entries:
                key = f'{k}/{leaf_path}'
                if ext_path is not None and ext_path in omitted:
                    spec = validate_added_leaf(registry[ext_path])
                    step_values.append((rel, ext_path, leaf_shape, leaf_dtype,
                                        np.full(leaf_shape, spec.fill, dtype=np.dtype(spec.dtype))))
                else:
                    if key not in stored:
                        raise Refused(
                            f'stored snapshot under schema {schema_rec.name!r} is missing required leaf {key}')
                    step_values.append((rel, ext_path, leaf_shape, leaf_dtype, stored.pop(key)))
            if prefix == 'state' and omitted & frozenset(LOCK_ON_LEAVES):
                # Gen 3 batch W11: a historical layout zero-fills the Lock-On pair; a stored LOCK_ON volatile bit would
                # need a real counter and target, so it refuses by name instead of decoding a lock with no pair.
                for (_, _, _, _, value), (_, step_leaf_path, _, _, _) in zip(step_values, entries):
                    if (step_leaf_path == 'state.volatile'
                            and (np.asarray(value).astype(np.int64) & LOCK_ON_VOLATILE_BIT).any()):
                        raise Refused(
                            f'stored snapshot under historical schema {schema_rec.name!r} carries a LOCK_ON volatile bit '
                            f'at step {k}; its Lock-On counter and target cannot be filled (refused)')
            step_batch = _expected_tree_batch(
                [(ext_path, value.shape) for _, ext_path, _, _, value in step_values],
                snap_batch, what=f'stored step {k} {prefix}')
            leaves = []
            for rel, ext_path, leaf_shape, leaf_dtype, value in step_values:
                if ext_path is not None:
                    spec = validate_added_leaf(registry[ext_path])
                    _validate_extension_array(ext_path, value, spec, expected_batch=step_batch)
                if value.shape != leaf_shape or value.dtype != leaf_dtype:
                    raise Refused(f'stored {prefix} leaf {rel} differs from the template')
                leaves.append(value)
            by_path.update({f'{prefix}{rel}': value for rel, _, _, _, value in step_values})
            trees.append(jax.tree.unflatten(tree_def, leaves))
        if 'state.charge_stamp' in omitted and 'state.charge_move' in by_path and 'state.recharge_counter' in by_path:
            # Gen 3 batch W06: zero-filled stamps are exact only where each mon has at most one answerer; a live
            # charge_move AND recharge_counter on one mon has no recorded insertion order, so it refuses. (A tree
            # without either leaf has no such pair of answerers to order.)
            if np.any((np.asarray(by_path['state.charge_move']) > 0) & (np.asarray(by_path['state.recharge_counter']) > 0)):
                raise Refused(f'stored snapshot under schema {schema_rec.name!r}: ambiguous historical lock order at '
                              f'step {k} (live charge and recharge on one mon; no insertion stamps)')
        _refuse_unrepresentable_restrictions(trees[0], omitted, k)
        states.append(trees[0]); publics.append(trees[1])
    if stored:
        raise Refused('stored snapshot has leaves the template lacks: ' + ', '.join(sorted(stored)[:3]))
    # W19: a historical layout's neutral-filled nature (v1 to v7), or a stored nature (v8, v9 and the current v10) that is
    # not a known id, is refused where an I2 berry would need it.
    generation = 'current' if schema_rec.name == CURRENT_SNAPSHOT_SCHEMA else 'historical'
    refuse_missing_i2_nature(states, item_table, what=f'{generation} {schema_rec.name!r} snapshot')
    if 'state.last_item' in omitted:
        # W24: a historical layout's last_item is filled only with zero eat / use history established (ruling C1),
        # EXCEPT the digest-bound canonical encode-only corpus pinned in TRUSTED_HISTORICAL_FIXTURES: its consumers
        # only call encode_snapshot (observe never reads state.last_item), and _mark_filled_last_item + historical_fills
        # STILL refuse save_snapshot and any replay root (refuse_last_item_fill). Any unpinned or 1-byte-modified
        # historical file still goes through refuse_historical_last_item and fails closed.
        trusted_canonical_encode_only = (
            file_sha in fixtures
            and validate_trusted_historical_fixture(fixtures[file_sha]).schema_name == schema_rec.name
        )
        if not trusted_canonical_encode_only:
            refuse_historical_last_item(states, identity, world_metadata, what=f'historical {schema_rec.name!r} snapshot')
        _mark_filled_last_item(states)
    fills.extend(omitted)
    return Snapshot(steps, requested, states, publics), identity


def encode_snapshot(snap, engine_tables, bundle, *, params=None, config=None, compute_dtype='bfloat16'):
    """Encode a Snapshot's decision states under ``bundle`` (the encoder only; no engine step), with the calculator and
    actor rows as ``encode`` computes them."""
    if type(bundle) is not Bundle or (params is None) != (config is None):
        raise ValueError('a table Bundle, and actor parameters with their configuration together, are required')
    # W19: a state whose I2-berry battle carries no nature (a historical neutral fill) is refused by name before encoding.
    refuse_missing_i2_nature(snap.states, getattr(engine_tables, 'items', None))
    p = _programs(engine_tables)
    rows = _Rows()
    for t, state, public, wanted in zip(snap.steps, snap.states, snap.publics, snap.requested):
        asked, view = p.observe(jax.tree.map(j.asarray, state), jax.tree.map(j.asarray, public), tables=bundle.observation)
        if not np.array_equal(np.asarray(asked), wanted):
            raise ValueError(f'stored decision mask differs at step {int(t)}')
        rows.add(int(t), np.asarray(asked), view)
    return rows.finish(bundle, params, config, compute_dtype, lambda text: None,
                       dict(kind='fixture', states_from=snapshot_digest(snap)))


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
    tracker carries hold float beliefs, which _digest would skip).

    The digest of a stored historical snapshot equals the digest of its neutral-filled load: a leaf registered in
    ``ADDED_LEAVES`` is omitted only when its exact full path, positive consistent batch size, shape suffix and dtype
    match and every element equals its registered fill value; any non-neutral value on a valid registered extension
    leaf is hashed with a domain-separated full-path header so values can never move between extension leaves. A
    registered extension leaf with a wrong dtype, wrong shape suffix, or empty/inconsistent batch size refuses."""
    registry = validate_added_leaves(ADDED_LEAVES)
    h = hashlib.sha256()
    req_arr = np.ascontiguousarray(np.asarray(snap.requested))
    snap_batch = int(req_arr.shape[1]) if req_arr.ndim >= 2 else None
    for part in (snap.steps, snap.requested):
        for leaf in jax.tree.leaves(part):
            a = np.ascontiguousarray(np.asarray(leaf))
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
    for prefix, group in (('state', snap.states), ('public', snap.publics)):
        for step_idx, item in enumerate(group):
            leaves = [(path, np.ascontiguousarray(np.asarray(leaf)))
                      for path, leaf in jax.tree_util.tree_leaves_with_path(item)]
            keys = [_resolve_added_leaf_path(path, registry, root_prefix=prefix) for path, _ in leaves]
            expected_batch = _item_expected_batch(leaves, keys, snap_batch)
            for (_, a), leaf_path in zip(leaves, keys):
                if leaf_path is not None:
                    if _is_neutral_added_leaf(leaf_path, a, registry, expected_batch=expected_batch):
                        continue
                    _hash_added_leaf(h, (step_idx, leaf_path), a, include_float_bytes=True)
                    continue
                h.update(str((a.shape, a.dtype.str)).encode())
                h.update(a.tobytes())
    return h.hexdigest()


def save_encoded(path, encoded, *, tag=None):
    """Write an Encoded as one npz. Two source trees are compared only inside one supervised job: each child of
    ``table_gate_job.supervise`` encodes under its tree and saves, the supervisor hashes the file, and
    ``table_gate_job.verdict`` compares the files its manifest binds. The file declares nothing about its job; a
    supervised child's file carries the per-launch ``tag`` the supervisor gave it in its envelope (the top-level
    ``tag`` array, which ``load_encoded`` ignores: it is in the file's digest, never in a comparison). The file is
    created exclusively: an existing path refuses."""
    import json
    arrays = dict(game=encoded.game, step=encoded.step, seat=encoded.seat,
                  census=np.frombuffer(json.dumps(encoded.census, sort_keys=True).encode(), np.uint8),
                  header=np.frombuffer(json.dumps(encoded.header, sort_keys=True).encode(), np.uint8))
    for prefix, group in (('observation', encoded.observation), ('calc', encoded.calc), ('outputs', encoded.outputs)):
        for name, value in (group or {}).items():
            arrays[f'{prefix}/{name}'] = np.asarray(value)
    if tag is not None:
        arrays['tag'] = np.frombuffer(str(tag).encode('ascii'), np.uint8)
    with open(path, 'xb') as stream:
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


def _bundle_diff(recording, bundle_a, bundle_b, *, profile, params=None, config=None, compute_dtype='bfloat16',
                 examples=5):
    """Encode ``recording`` under both bundles in this process and diff them byte for byte (``_byte_diff``). An
    in-process test aid, admission-free: not a gate verdict (table_gate_job.verdict is the only one)."""
    a = encode(recording, bundle_a, params=params, config=config, compute_dtype=compute_dtype)
    b = encode(recording, bundle_b, params=params, config=config, compute_dtype=compute_dtype)
    return _byte_diff(a, b, profile=profile, examples=examples)


# ------------------------------------------------------------------------------------------------ comparison

# Comparison profiles: what an encoding must carry before two of them are compared at all. Each channel's fields, dtypes
# and per-state shapes are fixed; a missing, extra, empty or misshapen field, a row count other than the state count,
# zero states, decision coordinates that are not distinct (step, game, seat) triples in order, or headers that do not
# name the same states and actor parameters refuse the comparison (Refused) instead of reporting on less.
# - 'complete': the encoder's model inputs, the v5 calculator features and the actor's three outputs. The command line
#   (table_gate_world verdict and diagnose) and every base-versus-head comparison use it.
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


def _byte_diff(a, b, *, profile, examples=5):
    """Byte-for-byte diff of two encodings of the same decision states under the same actor parameters (``Report``),
    after both are admitted by ``profile`` (``validate``); refuses otherwise. Private and admission-free: it binds
    nothing, so it is not a gate verdict. table_gate_job.verdict (the only qualifying comparison) calls it on files the
    supervisor's manifest binds; tests call it on two things their own process computed; the command line's
    ``diagnose`` prints it as a diagnostic."""
    validate(a, profile, 'base'); validate(b, profile, 'head')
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
