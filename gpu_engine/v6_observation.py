"""Device assembly of the v6 STATE blocks for one run (W2a of the v6 wiring plan). Nothing reads it; every block stays
DECLARED_ONLY.

``V6Assembler(declaration)`` binds ONE declaration for the run: the declaration is revalidated by the contract when the
assembler is built and at every call, and a call that names any other declaration is refused with both digests. Its
``assemble(facts, active, batch=..., rows=...)`` does three things, in order:

0. **Binds the rows by identity.** ``rows`` is the decision address of every row, an int64 array ``[B, 3]`` (stream,
   frame, owner), given exactly (no conversion), with no repeated address. It is copied, and returned with the blocks,
   so a later join to v5 rows goes by address, never by position.

1. **On the host, before any jit boundary,** ``prepare_facts`` turns each fact the declaration's projectable blocks read
   into an exact int32 array. Integer and boolean inputs are converted only if every value fits in int32; a value
   outside it (for example 4294967297, which ``jax.jit`` with x64 off would silently wrap to 1) is refused, as is any
   float, complex, object or string input, and any traced value (a fact that is already inside a jit cannot be checked
   here). Keys that are not facts of the declaration's projectable blocks are dropped, as the projector would ignore
   them; a fact of an open block is refused. The active mask must be a concrete bool array ``[B, 12]``. Every prepared
   array is a fresh copy: nothing the caller holds is used after the call.
2. **On the device,** the prepared facts go to ``gpu_engine.v6_state_projector.project_declaration`` under ``jax.jit``.
   The compiled function is built once per (batch size, fact keys, active given) and reused; the projector's own checks
   run at that trace.

The output is an ``Assembled(blocks, bad, rows)``: the projector's ``{block key: float32 (B, 29, width)}`` for each
projectable STATE block and ``bad [B] bool`` (both immutable JAX arrays, bitwise equal to the reference projector on the
same prepared facts) and a read-only copy of the row addresses. Blocks that are not STATE blocks (the slot weights,
the volatile overflow bag) are not assembled here.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import numpy as np

from pokezero import v6_contract as v6
from pokezero import v6_state_projector as ref
from . import v6_state_projector as device

INT32 = (-2 ** 31, 2 ** 31 - 1)
HOST_REFUSAL = 'facts are converted to int32 on the host before the first jit boundary'
RANGE_REFUSAL = 'a state fact outside int32 is refused, never wrapped'
TYPE_REFUSAL = 'a state fact is an integer or boolean count'
OTHER_DECLARATION = 'one fixed declaration per run'
ROWS_REFUSAL = 'rows are the int64 decision addresses [B, 3] of the batch, each once'


class Assembled(NamedTuple):
    blocks: dict     # block key -> float32 (B, 29, width)
    bad: object      # bool [B]
    rows: object     # read-only int64 [B, 3]: (stream, frame, owner) of each row


def checked_rows(rows, batch):
    """A read-only copy of ``rows``, refused unless it is exactly an int64 array [batch, 3] with no repeated row."""
    _concrete(rows, 'rows')
    if type(rows) is not np.ndarray or rows.dtype != np.int64 or rows.shape != (batch, 3):
        raise ValueError(f'{ROWS_REFUSAL}: got {type(rows).__name__} {getattr(rows, "dtype", None)} '
                         f'{getattr(rows, "shape", None)}')
    copy = np.array(rows, dtype=np.int64, copy=True)
    if len(np.unique(copy, axis=0)) != batch:
        raise ValueError(f'{ROWS_REFUSAL}: a decision address repeats')
    copy.setflags(write=False)
    return copy


def _concrete(value, what):
    if isinstance(value, jax.core.Tracer):
        raise TypeError(f'{HOST_REFUSAL}: {what} is a traced value')
    return value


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
            if declaration.v6_digest != self._digest:
                raise ValueError(f'{OTHER_DECLARATION}: assembler {self._digest}, given {declaration.v6_digest}')

    def prepare_facts(self, facts, active=None):
        """Host-side: (exact int32 facts for the projectable blocks, concrete bool active mask or None)."""
        facts = {} if facts is None else facts
        given_open = sorted(self._open & set(facts))
        if given_open:
            raise ValueError(ref.OPEN_REFUSAL + ': ' + ', '.join(given_open))
        prepared = {name: _int32(value, name) for name, value in facts.items() if name in self._facts}
        if active is not None:
            mask = np.asarray(_concrete(active, 'active'))
            if mask.dtype != np.bool_:
                raise TypeError('the active mask is a bool array [B, 12]')
            active = np.array(mask, dtype=np.bool_, copy=True)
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

    def assemble(self, facts, active=None, *, batch, rows, declaration=None):
        """``Assembled(blocks, bad, rows)`` for the bound declaration's projectable blocks."""
        self._check(declaration)
        ref.check_batch(batch)
        rows = checked_rows(rows, batch)
        prepared, active = self.prepare_facts(facts, active)
        function = self._function(batch, tuple(sorted(prepared)), active is not None)
        blocks, bad = function(prepared, active)
        return Assembled(blocks, bad, rows)
