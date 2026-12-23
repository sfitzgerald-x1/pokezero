"""Device assembly of the v6 STATE blocks for one run (W2a of the v6 wiring plan). Only the v6 collector
(``gpu_engine.v6_collection``) reads it; every block stays DECLARED_ONLY.

``V6Assembler(declaration)`` binds ONE declaration for the run: the declaration is revalidated by the contract when the
assembler is built and at every call, and a call that names any other declaration (itself revalidated first) is
refused with both digests.

**One public operation, a POSITIONAL assembler of already-aligned arrays.** ``assemble(producers, observers,
addresses, active=None, *, batch)`` takes the producers' outputs (``{source name: int32 array}``, see
``gpu_engine.v6_fact_sources``), the observer side of every row and the decision address of every row, and returns an
``Assembled``. It attaches what it is given IN THE ORDER GIVEN: row i of the result carries row i of every producer,
observer i and address i. It checks the counts, the address domain and uniqueness, and that each observer equals its
address owner. It does NOT, and cannot, establish that producer row i belongs to address i: the producers are
unlabelled arrays, so two decisions of the same owner whose addresses are exchanged are not detected here. That
binding is made where rows are selected from the rollout, and is a mandatory admission gate of the collection
switch-on (W5): producer rows, observers and addresses taken by ONE selection, tested on a batch of several decisions of
the same owner (``docs/v6_assembly.md``). The fact-level paths of the assembler (``_assemble_unbound``,
``_prepare_unbound_facts``) are private and named as unbound, for synthetic projector tests.

0. **Admission, on the host only.** Every input must be a concrete host or device array; a traced producer, observer,
   address or mask is refused before any device operation. ``addresses`` is checked by ``checked_addresses``, the one
   address validator: an exact int64 array ``[batch, 3]`` (stream, frame, owner) obeying the ``DecisionAddress``
   contract (stream and frame non-negative, owner exactly 0 or 1) with no repeated address, and ``batch`` an exact int.
   Observers and producers must already be exactly int32 (never converted), with ``batch`` rows each, and the observer
   side of every row must equal its address's owner, as the device rollout pairs them. Every array is copied.
   *Provenance limit:* an array already converted on the device (for example an int64 tracker cast to int32 inside a
   jit) cannot reveal a wider original; producers must emit int32 tracker fields, which the producer-wiring change (W5,
   collection switch-on) tests at the tracker.
1. **On the host, before any jit boundary,** the sourced facts, and any fact given to the private unbound path, become the declaration's projectable blocks read
   exact int32 arrays. Integer and boolean inputs are converted only if every value fits in int32; a value
   outside it (for example 4294967297, which ``jax.jit`` with x64 off would silently wrap to 1) is refused, as is any
   float, complex, object or string input, and any traced value (a fact that is already inside a jit cannot be checked
   here). Keys that are not facts of the declaration's projectable blocks are dropped, as the projector would ignore
   them; a fact of an open block, or of a declared block another component writes, is refused. A given active mask is admitted by exact type before any conversion: an
   exact ``numpy.ndarray`` or a concrete device array of dtype bool and shape ``[batch, 12]`` with canonical 0/1 bytes,
   checked whether or not a Pokemon fact reads it. Every prepared array is a fresh copy: nothing the caller holds is used after
   the call.
2. **On the device,** the prepared facts go to ``gpu_engine.v6_state_projector.project_declaration`` under ``jax.jit``.
   The compiled function is built once per (batch size, fact keys, active given) and reused; the projector's own checks
   run at that trace.

The output is an ``Assembled``, frozen and built only here (a public construction refuses): ``blocks`` is a read-only mapping of the projector's immutable JAX arrays
``{block key: float32 (B, 29, width)}`` for each projectable STATE block, ``bad`` the immutable bool ``[B]``, and
``addresses`` a fresh read-only int64 ``[B, 3]`` header over immutable bytes on every access (so changing one returned
header's flags, shape or strides changes nothing held). Blocks and bad are bitwise equal to the reference projector on
the same prepared facts.
"""
from __future__ import annotations

from types import MappingProxyType

import jax
import numpy as np

from pokezero import v6_contract as v6
from pokezero import v6_state_projector as ref
from . import v6_fact_sources as sources
from . import v6_state_projector as device

INT32 = (-2 ** 31, 2 ** 31 - 1)
HOST_REFUSAL = 'facts are converted to int32 on the host before the first jit boundary'
RANGE_REFUSAL = 'a state fact outside int32 is refused, never wrapped'
TYPE_REFUSAL = 'a state fact is an integer or boolean count'
OTHER_DECLARATION = 'one fixed declaration per run'
ADDRESS_REFUSAL = 'decision addresses are an exact int64 array [batch, 3] of (stream >= 0, frame >= 0, owner 0 or 1)'
OBSERVER_REFUSAL = 'the observer side of each row is its decision address owner'
INPUT_REFUSAL = 'producers and observers are exact int32 arrays of the batch'
MASK_REFUSAL = 'the active mask is a bool array [batch, 12]'


def check_batch(batch):
    """``batch``, refused unless it is an exact positive int (never a bool, float or NumPy integer)."""
    if type(batch) is not int or batch <= 0:
        raise ValueError('a positive batch size is required')
    return batch


def checked_addresses(addresses, batch):
    """The ONE address validator: the canonical bytes of ``addresses``, refused unless it is an exact int64 array
    ``[batch, 3]`` of (stream, frame, owner) with stream and frame non-negative, owner exactly 0 or 1, and no repeat."""
    check_batch(batch)
    _concrete(addresses, 'addresses')
    if type(addresses) is not np.ndarray or addresses.dtype != np.int64 or addresses.shape != (batch, 3):
        raise ValueError(f'{ADDRESS_REFUSAL}: got {type(addresses).__name__} {getattr(addresses, "dtype", None)} '
                         f'{getattr(addresses, "shape", None)}')
    copy = np.array(addresses, dtype=np.int64, copy=True)
    if (copy[:, 0] < 0).any() or (copy[:, 1] < 0).any() or not np.isin(copy[:, 2], (0, 1)).all():
        raise ValueError(f'{ADDRESS_REFUSAL}: a stream or frame is negative, or an owner is not 0 or 1')
    if len(np.unique(copy, axis=0)) != batch:
        raise ValueError(f'{ADDRESS_REFUSAL}: a decision address repeats')
    return copy.tobytes()


def _exact_int32(value, what, shape):
    """A host copy of an exact int32 array of ``shape``; never converted. A traced value is refused."""
    _concrete(value, what)
    if type(value) is not np.ndarray and not isinstance(value, jax.Array):
        raise TypeError(f'{INPUT_REFUSAL}: {what} is a {type(value).__name__}')
    if np.dtype(value.dtype) != np.dtype(np.int32) or np.dtype(value.dtype).byteorder not in ('=', '|'):
        raise TypeError(f'{INPUT_REFUSAL}: {what} has dtype {value.dtype}')
    if tuple(value.shape[:len(shape)]) != shape:
        raise ValueError(f'{INPUT_REFUSAL}: {what} has shape {tuple(value.shape)}, not {shape}...')
    return np.array(value, dtype=np.int32, copy=True)


_BUILT_BY_ASSEMBLER = object()
RESULT_REFUSAL = 'an Assembled result is built only by V6Assembler.assemble'


class Assembled:
    """The frozen result of one assembly: read-only blocks, the bad mask and the decision addresses of every row, in the
    order given. Built only by ``V6Assembler.assemble``; a public construction refuses."""
    __slots__ = ('_blocks', '_bad', '_addresses', '_batch')

    def __init__(self, *args, **kwargs):
        raise TypeError(RESULT_REFUSAL)

    @classmethod
    def _built(cls, token, blocks, bad, addresses, batch):
        if token is not _BUILT_BY_ASSEMBLER or type(addresses) is not bytes or type(batch) is not int:
            raise TypeError(RESULT_REFUSAL)
        result = object.__new__(cls)
        for name, value in (('_blocks', MappingProxyType(dict(blocks))), ('_bad', bad), ('_addresses', addresses),
                            ('_batch', batch)):
            object.__setattr__(result, name, value)
        return result

    def __setattr__(self, name, value):
        raise AttributeError('an assembled result is immutable')

    def __delattr__(self, name):
        raise AttributeError('an assembled result is immutable')

    @property
    def blocks(self):
        return self._blocks

    @property
    def bad(self):
        return self._bad

    @property
    def batch(self):
        return self._batch

    @property
    def addresses(self):
        """A fresh read-only int64 [batch, 3] header over the immutable address bytes."""
        return np.frombuffer(self._addresses, dtype=np.int64).reshape(self._batch, 3)


def _concrete(value, what):
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f'{HOST_REFUSAL}: {what} is a traced value')
    return value


def _admitted_mask(active, batch):
    """A host copy of the active mask, admitted by exact type BEFORE any conversion: an exact numpy.ndarray or a
    concrete device array, dtype bool, shape (batch, 12), every byte 0 or 1. Nested lists, masked arrays, objects with
    __array__ and traced values are refused."""
    _concrete(active, 'active')
    if type(active) is not np.ndarray and not isinstance(active, jax.Array):
        raise TypeError(f'{MASK_REFUSAL}, not a {type(active).__name__}')
    if np.dtype(active.dtype) != np.dtype(np.bool_) or tuple(active.shape) != (batch, 12):
        raise TypeError(f'{MASK_REFUSAL}, not {active.dtype} {tuple(active.shape)}')
    copy = np.array(active, dtype=np.bool_, copy=True)
    if copy.size and int(copy.view(np.uint8).max()) > 1:
        raise TypeError(f'{MASK_REFUSAL}: a mask byte is neither 0 nor 1')
    return copy


def _int32(value, fact):
    """An exact int32 copy of an integer or boolean array; refused if any value does not fit or the kind is not one."""
    array = np.asarray(_concrete(value, fact))
    if array.dtype.kind == 'b':
        return array.astype(np.int32)
    if array.dtype.kind not in 'iu':
        raise TypeError(f'{TYPE_REFUSAL}: {fact} has dtype {array.dtype}')
    if array.size:
        low, high = int(array.min()), int(array.max())
        if low < INT32[0] or high > INT32[1]:
            raise ValueError(f'{RANGE_REFUSAL}: {fact} holds {high if high > INT32[1] else low}')
    return array.astype(np.int32)


class V6Assembler:
    """Assembles the STATE blocks of one fixed declaration. Build one per run."""

    def __init__(self, declaration):
        plan = ref._plan(declaration)   # refuses anything but a valid V6Declaration
        self._declaration = declaration
        self._digest = declaration.v6_digest
        self._facts = frozenset(c.fact for b in plan if not b.open for c in b.columns)
        self._open = frozenset(c.fact for b in plan if b.open for c in b.columns)
        self._compiled = {}
        self.traces = 0   # how many times a compiled function was traced (one per distinct call signature)

    @property
    def digest(self):
        return self._digest

    @property
    def projectable(self):
        return ref.projectable(self._declaration)

    def _check(self, declaration):
        ref._plan(self._declaration)   # revalidates the bound declaration
        if self._declaration.v6_digest != self._digest:
            raise ValueError(f'{OTHER_DECLARATION}: the bound declaration changed')
        if declaration is not None:
            if type(declaration) is not v6.V6Declaration:
                raise ValueError('a V6Declaration is required')
            v6.v6_contract_descriptor(declaration)   # revalidated before its digest is compared
            if declaration.v6_digest != self._digest:
                raise ValueError(f'{OTHER_DECLARATION}: assembler {self._digest}, given {declaration.v6_digest}')

    def _prepare_unbound_facts(self, facts, active=None, *, batch):
        """Host-side: (exact int32 facts for the projectable blocks, concrete bool active mask [batch, 12] or None)."""
        facts = {} if facts is None else facts
        given_open = sorted(self._open & set(facts))
        if given_open:
            raise ValueError(ref.OPEN_REFUSAL + ': ' + ', '.join(given_open))
        ref.refuse_pending(self._declaration, facts)   # a fact of a block written elsewhere, or by nothing: never dropped
        prepared = {name: _int32(value, name) for name, value in facts.items() if name in self._facts}
        if active is not None:
            active = _admitted_mask(active, batch)
        return prepared, active

    def _function(self, batch, keys, with_active):
        signature = (batch, keys, with_active)
        function = self._compiled.get(signature)
        if function is None:
            declaration = self._declaration

            def run(facts, active):
                self.traces += 1
                return device.project_declaration(declaration, facts, active, batch=batch)
            function = jax.jit(run)
            self._compiled[signature] = function
        return function

    def _assemble_unbound(self, facts, active=None, *, batch, declaration=None):
        """UNBOUND (no decision addresses; for synthetic projector tests only): ``(read-only blocks, bad)`` for given
        facts. The public operation is ``assemble``."""
        self._check(declaration)
        check_batch(batch)
        prepared, active = self._prepare_unbound_facts(facts, active, batch=batch)
        function = self._function(batch, tuple(sorted(prepared)), active is not None)
        blocks, bad = function(prepared, active)
        return MappingProxyType(dict(blocks)), bad

    def assemble(self, producers, observers, addresses, active=None, *, batch, declaration=None):
        """The one public operation: ``Assembled`` for already-aligned producers, observers and addresses, attached in
        the order given (row i of each). Checked: counts, address domain and uniqueness, observer == address owner.
        NOT checked (cannot be, from unlabelled arrays): that producer row i belongs to address i; see W5's gate."""
        self._check(declaration)
        address_bytes = checked_addresses(addresses, batch)
        owners = np.frombuffer(address_bytes, dtype=np.int64).reshape(batch, 3)[:, 2]
        sides = _exact_int32(observers, 'observers', (batch,))
        if sides.shape != (batch,) or not np.array_equal(sides.astype(np.int64), owners):
            raise ValueError(f'{OBSERVER_REFUSAL}: observers {sides.tolist()}, owners {owners.tolist()}')
        if type(producers) is not dict or any(type(name) is not str for name in producers):
            raise TypeError(f'{INPUT_REFUSAL}: producers is a dict of source name to array')
        held = {name: _exact_int32(value, name, (batch,)) for name, value in producers.items()}
        facts = sources._unbound_source_facts(held, sides)
        blocks, bad = self._assemble_unbound(facts, active, batch=batch)
        return Assembled._built(_BUILT_BY_ASSEMBLER, blocks, bad, address_bytes, batch)
