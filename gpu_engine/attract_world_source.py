"""Bind an infatuation's source on a constructed world, or refuse the world.

Every builder that makes a physical engine world from public information or a
donor root calls this on the world it built, as its last state change. The
builder never copies a donor's ``attract_source``: the value is recomputed here
from the world's own coordinates.

Showdown 24c80eef (data/moves.ts, attract condition): the volatile records its
source and ``onUpdate`` removes it once that source is not ``isActive``.
Gen 3 runs Update at the end of every action that is not a switch, and the
switch-in's own runSwitch action ends with one (sim/battle.ts runAction). A
drag runs runSwitch inside the move action, which ends with Update. So at a
decision request where the holder's opposing active is alive, a surviving
infatuation has passed an Update with its source active: the source is that
opposing active, in this world's physical party order.

Where the opposing active has fainted (a replacement request), the bit has not
passed that Update yet. Its source can be the fainted active itself, or a
teammate that left before an entrant fainted to an entry hazard and may still
come back. The root's public state cannot tell these apart, so the world is
refused. A bit with no source must never reach the engine: at step start it
would be bound to the then-opposing active, which is the fainted entrant.
"""
import numpy as np

from .state import ATTRACT

AMBIGUOUS = 'ATTRACT_SOURCE_AMBIGUOUS_OPPOSING_ACTIVE_FAINTED'
NOT_ACTIVE = 'ATTRACT_HOLDER_NOT_ACTIVE'
HOLDER_FAINTED = 'ATTRACT_HOLDER_FAINTED'
REFUSALS = (AMBIGUOUS, NOT_ACTIVE, HOLDER_FAINTED)
FIELD = 'attract_source'


def sources(volatile, active, hp):
    """The [B,2,6] int32 source relation for these coordinates.

    -1 everywhere except the holder's active slot, which holds the opposing
    active's party index. Raises ValueError naming the refusal.
    """
    volatile = np.asarray(volatile)
    active = np.asarray(active)
    hp = np.asarray(hp)
    if volatile.ndim != 3 or volatile.shape[1:] != (2, 6) or active.shape != volatile.shape[:2] or hp.shape != volatile.shape:
        raise ValueError('attract source coordinates have the wrong shape')
    held = (volatile.astype(np.uint32) & np.uint32(ATTRACT)) != 0
    out = np.full(volatile.shape, -1, np.int32)
    for row, side, slot in zip(*np.nonzero(held)):
        if int(slot) != int(active[row, side]):
            raise ValueError(NOT_ACTIVE)
        if int(hp[row, side, slot]) <= 0:
            raise ValueError(HOLDER_FAINTED)
        foe = int(active[row, 1-side])
        if not 0 <= foe < 6 or int(hp[row, 1-side, foe]) <= 0:
            raise ValueError(AMBIGUOUS)
        out[row, side, slot] = foe
    return out


def _check_leaf(value, shape):
    if value is None or tuple(np.shape(value)) != tuple(shape) or np.asarray(value).dtype != np.int32:
        raise ValueError('attract source leaf missing or malformed')


def bind_arrays(arrays):
    """Host arrays dict (one world's storage, written in place)."""
    value = sources(arrays['volatile'], arrays['active'], arrays['hp'])
    _check_leaf(arrays.get(FIELD), value.shape)
    arrays[FIELD] = value
    return arrays


def bind_state(state):
    """BattleState on the host (NumPy leaves) or on a device (JAX leaves)."""
    value = sources(state.volatile, state.active, state.hp)
    current = getattr(state, FIELD, None)
    _check_leaf(current, value.shape)
    if not isinstance(current, np.ndarray):
        import jax.numpy as jnp
        value = jnp.asarray(value)
    return state._replace(**{FIELD: value})
