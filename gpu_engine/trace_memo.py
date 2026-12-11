"""Trace-time memoization of pure engine helpers. The lowered program does not change.

The v5 collector's tick traces about 6M jaxpr equations per lane level. Most of them come from a few small helpers
(lane_index.take/put/update, encoder_numeric.ratio). Each is called tens of thousands of times on a few hundred
distinct signatures, and re-running their Python on every call is most of RefillCollector.compile's lowering time.

While a Session is active, a @memoize helper called on tracers of the current jaxpr trace looks up its call
signature:
- the argument tree;
- the avals of the traced arguments;
- the values of the static arguments (Python scalars, dtypes, and functions whose closures hold only scalars);
- the identities of the concrete arrays (tables).

RefillCollector.compile enters a Session around each kernel lowering.

On a miss, the wrapper runs the helper normally, so the program is emitted exactly as before. It also traces the
helper twice more on the same avals to build the cache entry.

On a hit, it binds one jit(inline=JAX_LATE) call of the cached jaxpr instead. JAX lowers that jaxpr once per signature
and clones the lowered body into every call site, the same way it lowers and clones each primitive. The lowered
StableHLO is therefore byte-identical, while the helper's Python runs only once per signature.

Constants: the trace merges constants by object identity.
- A constant that is the same object in both build traces (a table, a static array) is passed as that object.
- A constant the helper creates afresh on every call (for example jnp.asarray(table)) gets a fresh copy per replay.
  The program then keeps one constant per call site, as before.

Fallback: the helper runs normally when any of these hold:
- no session is active;
- the call is not inside a jaxpr trace;
- an argument is a tracer of another trace, or a tracer with a constant value;
- an argument leaf is of any other type. This includes writable numpy arrays, which could change under an identity
  key, and functions that close over anything but scalars;
- the two build traces disagree;
- an output that is not a tracer is not the same object in both builds.

Nesting: a memoized helper that runs inside another one (during its first call, a build or a fallback) also runs
normally. Nested replays changed the lowered program in a prototype.

Purity: a memoized helper must be a pure function of its arguments and of module constants. Functions passed to it,
such as update's fn, are keyed by their code and scalar closure, and must be pure too.

JAX: byte identity was verified on jax/jaxlib 0.12.0 by comparing the sha256 of the lowered text with the memo off
and on. It covered arms 1-5 at every lane level, with both CPU and CUDA lowering. Entering an enabled Session on any
other version raises: re-run that check, then update VERIFIED_JAX. Setting POKEZERO_TRACE_MEMO=0 disables the memo,
which gives the plain trace and skips the version check.
"""
import collections
import contextvars
import functools
import os
import time
import types

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import api_util
from jax._src import core as jcore
from jax._src import linear_util as lu
from jax._src.interpreters import partial_eval as pe

VERIFIED_JAX = '0.12.0'
ENVIRONMENT = 'POKEZERO_TRACE_MEMO'
_SESSION = contextvars.ContextVar('pokezero_trace_memo_session', default=None)


def enabled():
    """The kill switch: False when POKEZERO_TRACE_MEMO is 0, off, false or no. The memo is on by default."""
    return os.environ.get(ENVIRONMENT, '1').strip().lower() not in ('0', 'off', 'false', 'no')


def installed_versions():
    import jaxlib.version
    return jax.__version__, jaxlib.version.__version__


def check_versions():
    """Refuse an unverified JAX: the memo's byte identity rests on JAX internals that may change."""
    versions = installed_versions()
    if versions != (VERIFIED_JAX, VERIFIED_JAX):
        raise RuntimeError(
            f'trace_memo: lowering identity was verified on jax/jaxlib {VERIFIED_JAX}, not {versions[0]}/{versions[1]}. '
            f'Re-run the identity check (lowered StableHLO, memo off vs on) and update VERIFIED_JAX, or set '
            f'{ENVIRONMENT}=0.')


def memoize(fn):
    """Memoize a pure helper's traced calls inside an active Session; elsewhere this is a direct call."""
    name = f'{fn.__module__}.{fn.__qualname__}'

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        session = _SESSION.get()
        if session is None:
            return fn(*args, **kwargs)
        return session._call(fn, name, args, kwargs)
    return wrapper


class Session:
    """One memo cache, active on the current thread inside `with session:`.

    A session may be entered once per lowering. Its cache carries over from one entry to the next, until close()."""

    def __init__(self, active=None):
        self.active = enabled() if active is None else bool(active)
        self._cache = {}
        self._stats = collections.defaultdict(collections.Counter)
        self._depth = 0
        self._tokens = []

    def __enter__(self):
        if self.active:
            check_versions()
            self._tokens.append(_SESSION.set(self))
        return self

    def __exit__(self, *exc):
        if self._tokens:
            _SESSION.reset(self._tokens.pop())
        return False

    def close(self):
        """Drop the cached jaxprs and the arrays they keep alive."""
        self._cache.clear()

    def stats(self):
        """{helper: {counter: value}}. Counters: first, hits, signatures, build_seconds, nested, untraced,
        fallback_<reason> and uncacheable_<reason>."""
        return {name: dict(counts) for name, counts in sorted(self._stats.items())}

    def _plain(self, fn, args, kwargs):
        self._depth += 1
        try:
            return fn(*args, **kwargs)
        finally:
            self._depth -= 1

    def _call(self, fn, name, args, kwargs):
        stats = self._stats[name]
        if self._depth:
            stats['nested'] += 1
            return self._plain(fn, args, kwargs)
        trace = jcore.trace_ctx.trace
        if not isinstance(trace, pe.DynamicJaxprTrace):
            stats['untraced'] += 1
            return self._plain(fn, args, kwargs)
        leaves, tree = jax.tree.flatten((args, kwargs))
        signature, why = _signature(leaves, trace)
        if signature is None:
            stats['fallback_' + why] += 1
            return self._plain(fn, args, kwargs)
        key, traced, positions, alive = signature
        key = (fn, tree, key)
        cached = self._cache.get(key)
        if cached is None:
            begin = time.perf_counter()
            self._depth += 1
            try:
                entry, why = _build(fn, tree, leaves, positions, [x.aval for x in traced])
            finally:
                self._depth -= 1
            stats['build_seconds'] += time.perf_counter() - begin
            self._cache[key] = (entry, why, alive)
            stats['signatures'] += 1
            if entry is None:
                stats['uncacheable_' + why] += 1
            stats['first'] += 1
            return self._plain(fn, args, kwargs)
        entry, why, _ = cached
        if entry is None:
            stats['fallback_' + why] += 1
            return self._plain(fn, args, kwargs)
        stats['hits'] += 1
        return entry.replay(traced)


def _static(x):
    """A hashable key for a static leaf, or None."""
    kind = type(x)
    if kind in (bool, int, str):
        return ('s', kind, x)
    if kind is float:
        return ('s', float, x.hex())   # 0.0 and -0.0 differ
    if isinstance(x, np.dtype):
        return ('dtype', x)
    if isinstance(x, np.generic):
        return ('g', x.dtype, x.tobytes())
    return None


def _function_key(f):
    """A plain function without defaults whose closure holds only static values: keyed by code, globals and closure."""
    if type(f) is not types.FunctionType or f.__defaults__ or f.__kwdefaults__:
        return None
    cells = []
    for cell in f.__closure__ or ():
        try:
            value = cell.cell_contents
        except ValueError:
            return None
        key = _static(value)
        if key is None:
            return None
        cells.append(key)
    return ('f', f.__code__, id(f.__globals__), tuple(cells))


def _signature(leaves, trace):
    key, traced, positions, alive = [], [], [], []
    for i, x in enumerate(leaves):
        if isinstance(x, jcore.Tracer):
            if not (isinstance(x, pe.DynamicJaxprTracer) and x._trace is trace):
                return None, 'foreign_tracer'
            if trace.get_const(x) is not None:
                return None, 'constant_tracer'
            key.append(('t', x.aval))
            traced.append(x)
            positions.append(i)
        elif isinstance(x, jax.Array) or (isinstance(x, np.ndarray) and not x.flags.writeable):
            key.append(('a', id(x)))   # immutable: the identity is the value; kept alive with the entry
            alive.append(x)
        elif isinstance(x, np.ndarray):
            return None, 'writable_ndarray'
        elif (static := _static(x)) is not None:
            key.append(static)
        elif (function := _function_key(x)) is not None:
            key.append(function)
            alive.append(x)
        else:
            return None, 'leaf_' + type(x).__name__
    return (tuple(key), traced, positions, alive), None


def _trace(fn, tree, leaves, positions, avals):
    box = {}

    def flat(*values):
        current = list(leaves)
        for p, v in zip(positions, values):
            current[p] = v
        args, kwargs = jax.tree.unflatten(tree, current)
        outs, box['tree'] = jax.tree.flatten(fn(*args, **kwargs))
        box['traced'] = [i for i, o in enumerate(outs) if isinstance(o, jcore.Tracer)]
        box['static'] = [(i, o) for i, o in enumerate(outs) if not isinstance(o, jcore.Tracer)]
        box['count'] = len(outs)
        return [outs[i] for i in box['traced']]

    debug = api_util.debug_info('trace_memo', flat, tuple(avals), {})
    jaxpr, _, consts = pe.trace_to_jaxpr_dynamic(lu.wrap_init(flat, debug_info=debug), list(avals))
    return jaxpr, consts, box


def _differ(first, second):
    (j1, c1, b1), (j2, c2, b2) = first, second
    return (len(c1) != len(c2) or len(j1.eqns) != len(j2.eqns) or b1['tree'] != b2['tree']
            or b1['traced'] != b2['traced'] or len(b1['static']) != len(b2['static'])
            or [e.primitive for e in j1.eqns] != [e.primitive for e in j2.eqns])


def _same_static(a, b):
    if a is b:
        return True
    key = _static(a)
    return key is not None and key == _static(b)


def _fresh_copy(c):
    with jcore.eval_context():
        return jnp.array(c, copy=True)


class _Entry:
    __slots__ = ('consts', 'fresh', 'tree', 'traced', 'static', 'count', 'late')

    def __init__(self, jaxpr, consts, fresh, box):
        self.consts, self.fresh = consts, fresh
        self.tree, self.traced, self.static, self.count = box['tree'], box['traced'], box['static'], box['count']
        converted = pe.convert_constvars_jaxpr(jaxpr)

        def replay(*values):
            return jcore.eval_jaxpr(converted, [], *values)
        self.late = jax.jit(replay, inline=jax.Inline.JAX_LATE)

    def replay(self, traced):
        consts = [_fresh_copy(c) if fresh else c for c, fresh in zip(self.consts, self.fresh)]
        outs = self.late(*consts, *traced)
        leaves = [None] * self.count
        for p, o in zip(self.traced, outs):
            leaves[p] = o
        for p, o in self.static:
            leaves[p] = o
        return jax.tree.unflatten(self.tree, leaves)


def _build(fn, tree, leaves, positions, avals):
    """(entry, None), or (None, reason) when the helper cannot be replayed exactly."""
    first = _trace(fn, tree, leaves, positions, avals)
    second = _trace(fn, tree, leaves, positions, avals)
    if _differ(first, second):
        return None, 'unstable_trace'
    (jaxpr, consts, box), (_, other, box2) = first, second
    for (i1, o1), (i2, o2) in zip(box['static'], box2['static']):
        if i1 != i2 or not _same_static(o1, o2):
            return None, 'static_output'
    fresh = []
    for x, y in zip(consts, other):
        if isinstance(x, jcore.Tracer) or isinstance(y, jcore.Tracer):
            return None, 'const_tracer'   # a closed-over tracer is never replayed, even one both builds share
        if x is y:
            fresh.append(False)
            continue
        if not isinstance(x, jax.Array):
            return None, 'const_type'
        if jcore.typeof(x) != jcore.typeof(y) or np.asarray(x).tobytes() != np.asarray(y).tobytes():
            return None, 'const_value'   # bitwise: a per-call constant must not depend on anything but the signature
        if jcore.typeof(_fresh_copy(x)) != jcore.typeof(x):
            return None, 'const_copy_type'
        fresh.append(True)
    return _Entry(jaxpr, consts, fresh, box), None
