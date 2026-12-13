"""Switched-off observation extension: the public Reflect / Light Screen timers as a separate block (not a v5 column).

The v5 observation (29 tokens x 132 numeric x 41 categorical, src/pokezero/v5_contract.py) is unchanged and nothing
that builds, checks, caches or trains on it reads this module. A block is its own type with its own schema; no v5
consumer accepts it (they require the v5 widths and types), and it exists only when its source was built with the
screen extension switched on:

- from B2, the play-time public fold compiled with v4_encoder.compile_encoder(..., field_screens=True)
  (public_field.ScreenFieldState.screen_turns), or
- from the device public carry (engine_device_trackers.Trackers.side_screens), present only when the engine state
  carries the side-condition leaves.

A source without the timers is refused, never zero-filled. Values are observer-relative turns remaining / 5, in the
order of COLUMNS. A v6 input contract that adopts these timers would replace this block; see the screens pilot
report for the files and constants such a column would touch.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

SCHEMA = 'pokezero.observation_extension.side_screens.v0'
COLUMNS = ('SELF_REFLECT_TURNS', 'SELF_LIGHT_SCREEN_TURNS', 'OPP_REFLECT_TURNS', 'OPP_LIGHT_SCREEN_TURNS')
DIVISOR = 5.0
ENABLED_BY_DEFAULT = False


class ScreenBlock(NamedTuple):
    schema: str          # SCHEMA, a static string: a block is never mistaken for a v5 field patch
    values: jax.Array    # [B,4] float32, COLUMNS order


def _block(turns, observer_sides):
    """turns [B,2,2] (side, (Reflect, Light Screen)) -> the observer-relative block."""
    if getattr(turns, 'ndim', None) != 3 or turns.shape[1:] != (2, 2):
        raise ValueError('side-screen timers [B,2,2] required')
    observer = jnp.asarray(observer_sides, jnp.int32)
    if observer.shape != turns.shape[:1]:raise ValueError('one observer side per row required')
    rows = jnp.arange(turns.shape[0])
    own, opp = turns[rows, jnp.clip(observer, 0, 1)], turns[rows, 1 - jnp.clip(observer, 0, 1)]
    values = jnp.concatenate((own, opp), axis=-1).astype(jnp.float32) / DIVISOR
    return ScreenBlock(SCHEMA, jnp.where(((observer == 0) | (observer == 1))[:, None], values, 0.0))


def from_b2(field_state, observer_sides):
    turns = getattr(field_state, 'screen_turns', None)
    if turns is None:raise ValueError('B2 was compiled without the screen extension (field_screens=False)')
    return _block(turns, observer_sides)


def from_device(trackers, observer_sides):
    turns = getattr(trackers, 'side_screens', None)
    if turns is None:raise ValueError('the device carry has no side-screen timers (engine state without the leaves)')
    return _block(turns, observer_sides)
