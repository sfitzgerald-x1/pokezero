"""Public evidence for ``state.substitute_evidence.v1``: bounds on the HP left in a Substitute, in exact integers.

A Substitute starts with ``floor(max_hp / 4)`` of its creator, which an opponent knows only up to the feasible maximum-HP
classes. Each public damage event it survives adds a proven minimum and, when one is known, a proven maximum. The sum of
minima is a lower bound on the damage whatever set each hit is assumed to come from, so it bounds the HP left from above.

This is the approved first pass: the fixed-damage moves, Psywave, and safe fallbacks. The certified minimum of an
ordinary hit is not evaluated; such a hit counts at least 1 HP. Nothing here takes a private roll or the HP left.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

PARTS = 64                              # written in 64ths of the starting HP
POKEMON = 12
FIXED = {'sonicboom': 20, 'dragonrage': 40}
LEVEL = ('seismictoss', 'nightshade')
CONTRADICTION = 'the damage a surviving Substitute took cannot reach its starting HP in every class'


class Evidence(NamedTuple):
    starts: tuple            # the feasible starting HP values, ascending
    minimum: int = 0         # the sum of proven minimum damage
    maximum: int | None = 0  # the sum of proven maximum damage; None once any event has none


def create(creator_max_hps):
    """Evidence for a new Substitute whose creator's maximum HP is one of these values."""
    values = tuple(creator_max_hps)
    if not values or any(type(value) is not int or value < 4 for value in values):
        raise ValueError('the feasible maximum HP values are exact ints of at least 4')
    return Evidence(tuple(sorted({value // 4 for value in values})))


def event_bounds(move, level, *, damage_proven):
    """(minimum, maximum or None) HP one public damage event removed. ``move`` is the public canonical move id or None;
    ``damage_proven`` says the public record proves the hit did damage."""
    if type(level) is not int or not 1 <= level <= 100 or type(damage_proven) is not bool:
        raise ValueError('a public level 1..100 and an explicit damage flag are required')
    if move in FIXED:
        return FIXED[move], FIXED[move]
    if move in LEVEL:
        return level, level
    if move == 'psywave':
        return level // 2, max(1, 3 * level // 2)
    return (1 if damage_proven else 0), None


def survive(evidence, bounds):
    """The evidence after one damage event the Substitute survived. Starting HP values the summed minimum already
    reaches are no longer feasible; if none is left the public record is contradictory and is refused."""
    low, high = bounds
    minimum = evidence.minimum + low
    starts = tuple(start for start in evidence.starts if start > minimum)
    if not starts:
        raise ValueError(CONTRADICTION)
    return Evidence(starts, minimum, None if high is None or evidence.maximum is None else evidence.maximum + high)


def parts(evidence):
    """(upper, lower) in 64ths of the starting HP: the largest feasible fraction rounded up, the smallest rounded down.
    (0, 0) for no Substitute."""
    if evidence is None:
        return 0, 0
    upper = max(-(-PARTS * (start - evidence.minimum) // start) for start in evidence.starts)
    left = lambda start: 1 if evidence.maximum is None else max(1, start - evidence.maximum)
    return upper, min(PARTS * left(start) // start for start in evidence.starts)


class Substitutes(NamedTuple):
    """The evidence of each side's active Pokemon (None: no Substitute)."""
    p1: Evidence | None = None
    p2: Evidence | None = None


def step(state, side, event, *, creator_max_hps=None, bounds=None):
    """The state after one public event on ``side`` (0 or 1): ``start`` (with the creator's feasible maximum HP values),
    ``damage`` (survived, with ``event_bounds``), ``break``, ``leave`` (a switch or drag), ``faint``, or ``baton_pass``,
    which keeps the evidence and its creator."""
    if type(state) is not Substitutes or side not in (0, 1):
        raise ValueError('a Substitutes state and a side 0 or 1 are required')
    held, field = state[side], state._fields[side]
    if event == 'start':
        return state._replace(**{field: create(creator_max_hps)})
    if event == 'damage':
        if held is None:
            raise ValueError('Substitute damage without a Substitute')
        return state._replace(**{field: survive(held, bounds)})
    if event in ('break', 'leave', 'faint'):
        return state._replace(**{field: None})
    if event == 'baton_pass':
        return state
    raise ValueError('not a public Substitute event: ' + repr(event))


def substitute_facts(states, observers, active):
    """The two int32 facts ``[rows, 12]`` of the block, on the active own and opposing Pokemon. ``active`` is bool
    ``[rows, 12]`` in token order, at most one Pokemon per side."""
    active = np.asarray(active)
    if active.dtype != np.bool_ or active.shape != (len(states), POKEMON) or len(observers) != len(states):
        raise ValueError('one state, observer and active mask [12] per row')
    if (active[:, :6].sum(axis=1) > 1).any() or (active[:, 6:].sum(axis=1) > 1).any():
        raise ValueError('a side has at most one active Pokemon')
    upper, lower = (np.zeros((len(states), POKEMON), np.int32) for _ in range(2))
    for row, (state, observer) in enumerate(zip(states, observers)):
        if type(state) is not Substitutes or observer not in (0, 1):
            raise ValueError('a Substitutes state and an observer side 0 or 1 are required')
        for half, side in ((slice(0, 6), int(observer)), (slice(6, 12), 1 - int(observer))):
            high, low = parts(state[side])
            upper[row, half] = np.where(active[row, half], high, 0)
            lower[row, half] = np.where(active[row, half], low, 0)
    return {'substitute_hp_upper': upper, 'substitute_hp_lower': lower}
