"""Switched-off observation extension: the public Reflect / Light Screen timers as the v6 catalogue's side-timer block.

The v5 observation (29 tokens x 132 numeric x 41 categorical, src/pokezero/v5_contract.py) is unchanged and nothing
that builds, checks, caches or trains on it reads this module. The block follows the v6 contract's catalogue entry
``state.side_timers`` (the v6 input contract's V0 catalogue, docs/v6 contract): the same 8 columns in the same order, divisor 5 each,
a (29, 8) tensor that is non-zero only on the field token. This module writes the two screen columns of each side; the
Safeguard and Mist columns are not produced by this pilot and are always 0 here (``FILLED`` says which are).

A block is its own type with its own schema; no v5 consumer accepts it, and it exists only when its source was built
with the screen extension switched on:
- from B2, the play-time public fold compiled with v4_encoder.compile_encoder(..., field_screens=True)
  (public_field.ScreenFieldState.screen_turns), or
- from the device public carry (engine_device_trackers.Trackers.side_screens), present only when the engine state
  carries the side-condition leaves.
A source without the timers is refused, never zero-filled. Values are observer-relative turns remaining / 5.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

SCHEMA = 'pokezero.observation_extension.side_screens.v1'
CATALOGUE_BLOCK = 'state.side_timers'
_SIDES = ('own', 'opponent')
COLUMNS = tuple(f'{side}_{name}_turns' for side in _SIDES for name in ('reflect', 'light_screen', 'safeguard', 'mist'))
DIVISORS = (5.0,) * len(COLUMNS)
FIELD_TOKEN, TOKENS = 0, 29
FILLED = tuple(not name.endswith(('safeguard_turns', 'mist_turns')) for name in COLUMNS)
ENABLED_BY_DEFAULT = False


class ScreenBlock(NamedTuple):
    """The block: one field, its values. The schema is the class's, not a field a caller could set (SCHEMA below); a
    reader admits a block only through ``checked``."""
    values: jax.Array    # [B,29,8] float32 in COLUMNS order, non-zero only on the field token


ScreenBlock.SCHEMA = SCHEMA


def checked(block):
    """The block, admitted: exactly a ScreenBlock (no subclass, no plain tuple, no extra element) holding a float32
    [B, 29, 8] array. Anything else refuses."""
    if type(block) is not ScreenBlock or len(block) != len(ScreenBlock._fields):
        raise ValueError('a side-screen observation block is required')
    values = block.values
    if getattr(values, 'ndim', None) != 3 or tuple(values.shape[1:]) != (TOKENS, len(COLUMNS)) or values.dtype != jnp.float32:
        raise ValueError('a side-screen block holds float32 [B, 29, 8] values')
    return block


def _block(turns, observer_sides):
    """turns [B,2,2] (side, (Reflect, Light Screen)) -> the observer-relative block."""
    if getattr(turns, 'ndim', None) != 3 or turns.shape[1:] != (2, 2):
        raise ValueError('side-screen timers [B,2,2] required')
    observer = jnp.asarray(observer_sides, jnp.int32)
    if observer.shape != turns.shape[:1]:raise ValueError('one observer side per row required')
    rows = jnp.arange(turns.shape[0]);zero = jnp.zeros((turns.shape[0], 2), turns.dtype)
    own, opp = turns[rows, jnp.clip(observer, 0, 1)], turns[rows, 1 - jnp.clip(observer, 0, 1)]
    field = jnp.concatenate((own, zero, opp, zero), axis=-1).astype(jnp.float32) / jnp.asarray(DIVISORS, jnp.float32)
    field = jnp.where(((observer == 0) | (observer == 1))[:, None], field, 0.0)
    values = jnp.zeros((turns.shape[0], TOKENS, len(COLUMNS)), jnp.float32).at[:, FIELD_TOKEN].set(field)
    return ScreenBlock(values)


def from_b2(field_state, observer_sides):
    turns = getattr(field_state, 'screen_turns', None)
    if turns is None:raise ValueError('B2 was compiled without the screen extension (field_screens=False)')
    return _block(turns, observer_sides)


def from_device(trackers, observer_sides):
    turns = getattr(trackers, 'side_screens', None)
    if turns is None:raise ValueError('the device carry has no side-screen timers (engine state without the leaves)')
    return _block(turns, observer_sides)
