"""The writers of the two BAG blocks: ``bag.overflow.v1`` and ``bag.disabled_move.v1``.

**Overflow.** v5 writes the first six public volatile statuses of a Pokemon, in the fixed sorted name order of the public
tracker. ``overflow_rows`` writes the seventh to twelfth of the SAME order, so the two never repeat or skip a status.

**The opponent's disabled move.** ``DisabledMoves`` holds, per side, the move id a successful public Disable start named,
and nothing else. ``fold`` applies one public protocol line:

- ``-start`` with the effect Disable and a move name records that move;
- ``-end`` of Disable, ``switch`` and ``drag`` of that side (an ordinary, forced or Baton Pass exit alike) and ``faint``
  clear it, whether or not an end line was printed;
- every other line changes nothing: a failed repeat (``-fail``), a ``cant``, a move line, another effect's start or end;
- a Disable start that names no move records nothing. A name is never inferred.

So the state is a function of the public lines alone, and a Pokemon that comes back has no disabled move. A private
``request`` line is refused. ``disabled_step`` is the same rule on arrays, for a device carry: it is given event flags,
not lines, and is safe under ``jax.jit``.
"""
from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from . import v6_contract as v6
from .v6_rows import encode

FIRST, LAST = 6, 12                     # bag.overflow.v1 holds volatiles 7..12; v5 holds 1..6
POKEMON = 12                            # own Pokemon tokens 1-6, then opponent Pokemon tokens 7-12
PRIVATE_REFUSAL = 'the disabled-move fold reads public protocol lines only'
_SIDE = re.compile(r'p([12])[a-z]?: ')


def _identifier(value):
    return ''.join(character for character in value.lower() if character.isalnum())


def overflow_rows(flags, name_rows, *, vocabulary_rows=None):
    """int64 ``[rows, 29, 6]``. ``flags`` is bool ``[rows, 12, names]`` in token order, one flag per entry of the public
    tracker's name tuple; ``name_rows`` is the ``volatile:`` row of each entry (0 for the empty first entry), each below
    ``vocabulary_rows`` when that is given (the collector gives it)."""
    flags, name_rows = np.asarray(flags), np.asarray(name_rows)
    if name_rows.ndim != 1:
        raise ValueError('the volatile row table is one row per name')
    if vocabulary_rows is not None and (name_rows >= vocabulary_rows).any():
        raise ValueError('a volatile row is a row of the vocabulary')
    count = len(name_rows)
    if flags.dtype != np.bool_ or flags.ndim != 3 or flags.shape[1:] != (POKEMON, count) or count < LAST:
        raise ValueError('public volatile flags are bool [rows, 12, names], one per named volatile')
    if name_rows.dtype != np.int64 or name_rows[0] != 0 or (name_rows[1:] <= 0).any():
        raise ValueError('every named volatile has a row, and the empty name has none')
    if flags[..., 0].any():
        raise ValueError('the empty volatile name is never set')
    order = np.sort(np.where(flags, np.arange(count), count), axis=-1)[..., FIRST:LAST]
    out = np.zeros((flags.shape[0], v6.V6_TOKENS, LAST - FIRST), np.int64)
    out[:, 1:1 + POKEMON] = np.append(name_rows, 0)[order]
    return out


class DisabledMoves(NamedTuple):
    """The publicly named disabled move of each side's active Pokemon; '' for none."""
    p1: str = ''
    p2: str = ''


def fold(state, line):
    """The state after one public protocol line."""
    if type(state) is not DisabledMoves or type(line) is not str:
        raise ValueError('a DisabledMoves state and one protocol line are required')
    parts = line.split('|')
    if len(parts) < 2 or parts[0]:
        return state                    # not a protocol message
    kind = parts[1]
    if kind == 'request':
        raise ValueError(PRIVATE_REFUSAL)
    if len(parts) < 3 or kind not in ('-start', '-end', 'switch', 'drag', 'faint'):
        return state
    side = _SIDE.match(parts[2])
    if side is None:
        raise ValueError('a public Pokemon identity is required: ' + repr(line))
    field = 'p' + side.group(1)
    if kind in ('-start', '-end'):
        effect = parts[3].strip() if len(parts) > 3 else ''
        if _identifier(effect[5:] if effect.lower().startswith('move:') else effect) != 'disable':
            return state
        if kind == '-start':
            named = parts[4] if len(parts) > 4 and not parts[4].startswith('[') else ''
            return state._replace(**{field: _identifier(named)})
    return state._replace(**{field: ''})


def fold_lines(lines, state=DisabledMoves()):
    for line in lines:
        state = fold(state, line)
    return state


def disabled_step(rows, started, started_rows, cleared, xp=np):
    """One event slot on arrays: a clear wins over what was held, and a start of the same slot over the clear. Order two
    events of one turn by calling this twice."""
    return xp.where(started, started_rows, xp.where(cleared, 0, rows))


def disabled_rows(states, observers, opponent_active, index):
    """int64 ``[rows, 29, 1]``: the row ``move:<id>`` of the move disabled on the OPPOSING active Pokemon, on its own
    token. ``opponent_active`` is the position 0..5 of that Pokemon among tokens 7-12, or -1 when there is none, in
    which case nothing is written. The observer's own disabled move is not in this block."""
    out = np.zeros((len(states), v6.V6_TOKENS, 1), np.int64)
    if not len(states) == len(observers) == len(opponent_active):
        raise ValueError('one state, observer and opposing active position per row')
    for row, (state, observer, active) in enumerate(zip(states, observers, opponent_active)):
        if type(state) is not DisabledMoves or observer not in (0, 1) or not -1 <= active < 6:
            raise ValueError('a DisabledMoves state, an observer side 0 or 1 and a position -1..5 are required')
        move = state[1 - int(observer)]
        if move and active >= 0:
            out[row, v6.OPPONENT_POKEMON_TOKENS[int(active)], 0] = encode(index, 'move:' + move)
    return out
