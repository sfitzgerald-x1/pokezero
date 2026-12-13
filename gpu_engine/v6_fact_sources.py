"""Where each v6 state fact comes from (W2b of the v6 wiring plan). Nothing reads it; every block stays DECLARED_ONLY.

An engine group keeps its public state in its own tracker arrays, usually per ABSOLUTE side. The v6 projector reads
observer-relative fact names (``self_reflect_turns``, ``opp_reflect_turns``, ...). ``SOURCES`` lists, per engine group,
the producer array it reads, its layout, the fact names it emits and the function that converts one into the other.

Today there is one entry, the screens group (PR #2094): ``Trackers.side_screens`` on the device carry and
``ScreenFieldState.screen_turns`` in the play-time fold, both int32 ``[B, 2, 2]`` = (absolute side, (Reflect, Light
Screen)), turns remaining. It emits the four screen facts; Safeguard and Mist come from a later group. An equality test
against #2094's own block (``observation_ext_screens.ScreenBlock``) is added when #2094 merges.

Rules for every source:

- the producer array must already be int32 (a source never converts; the host-side int32 rule of
  ``gpu_engine.v6_observation`` applies to anything not produced on the device);
- a row whose observer side is not 0 or 1 gets the count -1 in every fact, so the projector marks the row bad rather
  than reading it as zero;
- the facts of all sources are distinct, and each is a fact name of the reference projector's ``FACTS`` table.

``facts_from(arrays, observer_sides, rows)`` takes ``{source name: (producer array, its rows)}`` and returns the merged
facts. Rows are bound by identity: ``rows`` is the int64 decision address ``[B, 3]`` of each row, and every producer
array must come with exactly the same rows (same bytes, same order), so facts from two carries can never be merged row
by row unless they describe the same decisions. Observer sides must already be int32 (never converted).
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Callable, NamedTuple

import jax.numpy as jnp
import numpy as np

SOURCE_REFUSAL = 'a fact source reads an int32 producer array'


class FactSource(NamedTuple):
    name: str           # the engine group
    producer: str       # where the producer keeps the array
    layout: str         # the array's layout
    facts: tuple        # fact names emitted, in a fixed order
    read: Callable      # (array, observer_sides) -> {fact: int32 [B]}


def observer_relative(turns, observer_sides, names):
    """``turns`` int32 [B, 2, len(names)] per absolute side -> ``{self_<name>: [B], opp_<name>: [B]}``. A row with an
    observer side other than 0 or 1 gets -1 in every fact."""
    if getattr(turns, 'dtype', None) is None or np.dtype(turns.dtype) != np.int32:
        raise TypeError(f'{SOURCE_REFUSAL}: got dtype {getattr(turns, "dtype", None)}')
    turns = jnp.asarray(turns)
    if turns.ndim != 3 or turns.shape[1] != 2 or turns.shape[2] != len(names):
        raise ValueError(f'a per-side producer array is [B, 2, {len(names)}], got {tuple(turns.shape)}')
    if getattr(observer_sides, 'dtype', None) is None or np.dtype(observer_sides.dtype) != np.int32:
        raise ValueError(f'one int32 observer side per row is required, got dtype {getattr(observer_sides, "dtype", None)}')
    observer = jnp.asarray(observer_sides)
    if observer.shape != turns.shape[:1]:
        raise ValueError('one int32 observer side per row is required')
    valid = (observer == 0) | (observer == 1)
    rows = jnp.arange(turns.shape[0])
    own_side = jnp.clip(observer, 0, 1).astype(jnp.int32)
    own = jnp.where(valid[:, None], turns[rows, own_side], jnp.int32(-1))
    opponent = jnp.where(valid[:, None], turns[rows, 1 - own_side], jnp.int32(-1))
    facts = {}
    for index, name in enumerate(names):
        facts['self_' + name] = own[:, index]
        facts['opp_' + name] = opponent[:, index]
    return facts


def screen_facts(turns, observer_sides):
    return observer_relative(turns, observer_sides, ('reflect_turns', 'light_screen_turns'))


SOURCES = MappingProxyType({
    'screens': FactSource(
        'screens',
        'gpu_engine.engine_device_trackers.Trackers.side_screens; gpu_engine.public_field.ScreenFieldState.screen_turns',
        'int32 [B, 2, 2]: absolute side, (Reflect, Light Screen); turns remaining',
        ('self_reflect_turns', 'opp_reflect_turns', 'self_light_screen_turns', 'opp_light_screen_turns'),
        screen_facts),
})


def sourced_facts():
    """Every fact some source emits."""
    return frozenset(fact for source in SOURCES.values() for fact in source.facts)


ROWS_REFUSAL = 'every producer array comes with the int64 decision addresses [B, 3] of the same rows'


def _row_bytes(rows):
    if type(rows) is not np.ndarray or rows.dtype != np.int64 or rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError(f'{ROWS_REFUSAL}: got {type(rows).__name__} {getattr(rows, "dtype", None)} '
                         f'{getattr(rows, "shape", None)}')
    return rows.shape, rows.tobytes()


def facts_from(arrays, observer_sides, rows):
    """The merged facts of ``{source name: (producer array, rows)}``, all for exactly ``rows``."""
    unknown = sorted(set(arrays) - set(SOURCES))
    if unknown:
        raise ValueError(f'no fact source named {unknown}')
    expected = _row_bytes(rows)
    merged = {}
    for name in sorted(arrays):
        source = SOURCES[name]
        if type(arrays[name]) is not tuple or len(arrays[name]) != 2:
            raise ValueError(f'{ROWS_REFUSAL}: give {name} as (array, rows)')
        array, its_rows = arrays[name]
        if _row_bytes(its_rows) != expected:
            raise ValueError(f'{ROWS_REFUSAL}: the rows of {name} differ')
        produced = source.read(array, observer_sides)
        if tuple(sorted(produced)) != tuple(sorted(source.facts)):
            raise ValueError(f'fact source {name} emitted {sorted(produced)}, declared {sorted(source.facts)}')
        overlap = sorted(set(produced) & set(merged))
        if overlap:
            raise ValueError(f'facts emitted by two sources: {overlap}')
        merged.update(produced)
    return merged
