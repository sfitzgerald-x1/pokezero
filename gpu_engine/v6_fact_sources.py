"""Where each v6 state fact comes from (W2b of the v6 wiring plan). Nothing reads it; every block stays DECLARED_ONLY.

An engine group keeps its public state in its own tracker arrays, usually per ABSOLUTE side. The v6 projector reads
observer-relative fact names (``self_reflect_turns``, ``opp_reflect_turns``, ...). ``SOURCES`` lists, per engine group,
the producer array it reads, its layout, the fact names it emits and the function that converts one into the other.

Today there is one entry, the screens group (PR #2094): ``Trackers.side_screens`` on the device carry and
``ScreenFieldState.screen_turns`` in the play-time fold, both int32 ``[B, 2, 2]`` = (absolute side, (Reflect, Light
Screen)), turns remaining. It emits the four screen facts; Safeguard and Mist come from a later group. An equality test
against #2094's own block (``observation_ext_screens.ScreenBlock``) is added when #2094 merges.

Rules for every source:

- the producer array must already be int32 (a source never converts); producers must emit int32 tracker fields,
  because an array already converted on the device cannot reveal a wider original;
- a row whose observer side is not 0 or 1 gets the count -1 in every fact, so the projector marks the row bad rather
  than reading it as zero;
- the facts of all sources are distinct, and each is a fact name of the reference projector's ``FACTS`` table.

Sources are read through ``gpu_engine.v6_observation.V6Assembler.assemble``, the one public operation, which checks the
counts, the observers and the decision addresses on the host before reading any source and attaches rows in the order
given. Nothing here knows decision addresses: the reader ``_unbound_source_facts`` and the conversions
``_observer_relative`` and ``_screen_facts`` are private and UNBOUND. ``SOURCES`` itself is a public, read-only table
that names each group's producer array, layout and facts; its ``read`` field references that private arithmetic.
Everything here runs in NumPy on the host.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Callable, NamedTuple

import numpy as np

SOURCE_REFUSAL = 'a fact source reads an int32 producer array'


class FactSource(NamedTuple):
    name: str           # the engine group
    producer: str       # where the producer keeps the array
    layout: str         # the array's layout
    facts: tuple        # fact names emitted, in a fixed order
    read: Callable      # (array, observer_sides) -> {fact: int32 [B]}


def _observer_relative(turns, observer_sides, names):
    """``turns`` int32 [B, 2, len(names)] per absolute side -> ``{self_<name>: [B], opp_<name>: [B]}``, host arrays. A
    row with an observer side other than 0 or 1 gets -1 in every fact (the public operation refuses such a row first)."""
    if type(turns) is not np.ndarray or turns.dtype != np.int32:
        raise TypeError(f'{SOURCE_REFUSAL}: got {type(turns).__name__} {getattr(turns, "dtype", None)}')
    if turns.ndim != 3 or turns.shape[1] != 2 or turns.shape[2] != len(names):
        raise ValueError(f'a per-side producer array is [B, 2, {len(names)}], got {tuple(turns.shape)}')
    if type(observer_sides) is not np.ndarray or observer_sides.dtype != np.int32:
        raise ValueError(f'one int32 observer side per row is required, got dtype {getattr(observer_sides, "dtype", None)}')
    if observer_sides.shape != turns.shape[:1]:
        raise ValueError('one int32 observer side per row is required')
    valid = (observer_sides == 0) | (observer_sides == 1)
    rows = np.arange(turns.shape[0])
    own_side = np.clip(observer_sides, 0, 1)
    own = np.where(valid[:, None], turns[rows, own_side], np.int32(-1)).astype(np.int32)
    opponent = np.where(valid[:, None], turns[rows, 1 - own_side], np.int32(-1)).astype(np.int32)
    facts = {}
    for index, name in enumerate(names):
        facts['self_' + name] = np.ascontiguousarray(own[:, index])
        facts['opp_' + name] = np.ascontiguousarray(opponent[:, index])
    return facts


def _screen_facts(turns, observer_sides):
    return _observer_relative(turns, observer_sides, ('reflect_turns', 'light_screen_turns'))


SOURCES = MappingProxyType({
    'screens': FactSource(
        'screens',
        'gpu_engine.engine_device_trackers.Trackers.side_screens; gpu_engine.public_field.ScreenFieldState.screen_turns',
        'int32 [B, 2, 2]: absolute side, (Reflect, Light Screen); turns remaining',
        ('self_reflect_turns', 'opp_reflect_turns', 'self_light_screen_turns', 'opp_light_screen_turns'),
        _screen_facts),
})


def sourced_facts():
    """Every fact some source emits."""
    return frozenset(fact for source in SOURCES.values() for fact in source.facts)


def _unbound_source_facts(producers, observer_sides):
    """UNBOUND (no decision addresses): the merged facts of ``{source name: int32 host producer array}``. Private; the
    public operation is ``V6Assembler.assemble``, which checks counts, addresses and observer sides first."""
    unknown = sorted(set(producers) - set(SOURCES))
    if unknown:
        raise ValueError(f'no fact source named {unknown}')
    merged = {}
    for name in sorted(producers):
        source = SOURCES[name]
        produced = source.read(producers[name], observer_sides)
        if tuple(sorted(produced)) != tuple(sorted(source.facts)):
            raise ValueError(f'fact source {name} emitted {sorted(produced)}, declared {sorted(source.facts)}')
        overlap = sorted(set(produced) & set(merged))
        if overlap:
            raise ValueError(f'facts emitted by two sources: {overlap}')
        merged.update(produced)
    return merged
