"""Gen 3 Reflect and Light Screen side conditions, and Brick Break's removal of them.

Pinned simulator rules (data/mods/gen4/moves.ts reflect/lightscreen, inherited by Gen 3; data/mods/gen3/moves.ts
brickbreak; data/mods/gen3/scripts.ts tryMoveHit; sim/battle.ts fieldEvent):

- Reflect and Light Screen add a side condition to the user's side with duration 5. A second use while the condition
  is active fails (Side.addSideCondition returns false; the move prints ``-fail``) and changes nothing; PP is paid.
- While active, ModifyDamagePhase1 halves (chainModify 0.5, singles) the damage of a hit on that side's Pokemon from
  the other side whose runtime category (battle.getCategory of the active move, so Hidden Power's resolved type) is
  Physical for Reflect or Special for Light Screen. A critical hit ignores both. Fixed-damage moves, Counter and
  Mirror Coat never run the damage modifier chain, and confusion's self-hit has target == source.
- Each condition is a duration-only residual handler: Reflect at side residual order 1, Light Screen at 2, so they
  count down before Wish (order 7) and weather (order 8). At 0 the condition ends (``-sideend``). Both sides' same
  condition tie in the residual sort; each handler touches only its own side, so the order is inert.
- Brick Break's own onTryHit removes the foe side's Reflect, then Light Screen. It runs inside moveHit, after
  accuracy, after the target's TryHit event (Protect, Wonder Guard) and after the natural immunity check, but before
  Substitute (TryPrimaryHit) and before damage. So the removal happens exactly when the move hits, is not protected
  and the target is not immune; through a Substitute it still happens; and Brick Break's own damage is never halved
  by the screens it removes.

State: ``BattleState.reflect_turns`` and ``light_screen_turns`` ([B,2] int32, the remaining duration; 0 inactive).
A state built without those leaves (a legacy recording) keeps them None and the step runs without side conditions.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

DURATION = 5
REFLECT, LIGHT_SCREEN = 0, 1
NAMES = ('Reflect', 'Light Screen')
# The protocol's condition names on -sidestart/-sideend lines (onSideStart/onSideEnd).
PROTOCOL = ('Reflect', 'move: Light Screen')


class ScreenTable(NamedTuple):
    sets: jax.Array         # [moves] int32: 1 Reflect, 2 Light Screen, 0 neither
    brick_break: jax.Array  # [moves] bool


def from_metadata(metadata):
    names = metadata["vocabulary"]["moves"]
    return ScreenTable(jnp.asarray([{'reflect': 1, 'lightscreen': 2}.get(name, 0) for name in names], jnp.int32),
                       jnp.asarray([name == 'brickbreak' for name in names]))


def present(state):
    """Whether the state carries the side-condition leaves (a legacy recording does not)."""
    return getattr(state, 'reflect_turns', None) is not None and getattr(state, 'light_screen_turns', None) is not None


def halves(state, defender_side, physical, rows):
    """[B] the defender's side has the screen matching the hit's runtime category (the caller removes crits)."""
    reflect = state.reflect_turns[rows, defender_side] > 0
    light = state.light_screen_turns[rows, defender_side] > 0
    return jnp.where(physical, reflect, light)


class SetResult(NamedTuple):
    state: object
    started: jax.Array  # [B] the condition was added (-sidestart)
    failed: jax.Array   # [B] already active: the move fails (-fail)
    kind: jax.Array     # [B] 0 Reflect, 1 Light Screen (meaningful where started | failed)


def use(state, table, side, move, acts, rows):
    """The user's Reflect or Light Screen executes (acts): add the side condition or fail."""
    kind = table.sets[move]
    reflect, light = state.reflect_turns[rows, side], state.light_screen_turns[rows, side]
    wants_reflect, wants_light = acts & (kind == 1), acts & (kind == 2)
    failed = (wants_reflect & (reflect > 0)) | (wants_light & (light > 0))
    start_reflect, start_light = wants_reflect & (reflect == 0), wants_light & (light == 0)
    state = state._replace(
        reflect_turns=state.reflect_turns.at[rows, side].set(jnp.where(start_reflect, DURATION, reflect)),
        light_screen_turns=state.light_screen_turns.at[rows, side].set(jnp.where(start_light, DURATION, light)))
    return SetResult(state, start_reflect | start_light, failed, jnp.where(kind == 2, LIGHT_SCREEN, REFLECT))


class RemoveResult(NamedTuple):
    state: object
    reflect: jax.Array  # [B] Reflect ended (-sideend ... Reflect)
    light: jax.Array    # [B] Light Screen ended


def brick_break(state, table, foe, move, landed, rows):
    """Brick Break's TryHit on the foe side (landed: hit, not protected, not immune)."""
    shatter = landed & table.brick_break[move]
    reflect, light = state.reflect_turns[rows, foe], state.light_screen_turns[rows, foe]
    ended_reflect, ended_light = shatter & (reflect > 0), shatter & (light > 0)
    state = state._replace(
        reflect_turns=state.reflect_turns.at[rows, foe].set(jnp.where(shatter, 0, reflect)),
        light_screen_turns=state.light_screen_turns.at[rows, foe].set(jnp.where(shatter, 0, light)))
    return RemoveResult(state, ended_reflect, ended_light)


class ResidualResult(NamedTuple):
    state: object
    ended: jax.Array  # [B,2,2] side, (Reflect, Light Screen) reached 0 this residual (-sideend)


def residual(state, eligible):
    """Side residual orders 1 and 2: every active condition counts down; one reaching 0 ends."""
    gate = jnp.asarray(eligible, bool)[:, None]
    out = []
    for counter in (state.reflect_turns, state.light_screen_turns):
        tick = gate & (counter > 0)
        out.append((jnp.where(tick, counter - 1, counter), tick & (counter == 1)))
    state = state._replace(reflect_turns=out[0][0], light_screen_turns=out[1][0])
    return ResidualResult(state, jnp.stack((out[0][1], out[1][1]), axis=-1))


# ---------------------------------------------------------------------------------------------- device public carry
# Every change to a screen is public: -sidestart on a set, -sideend on Brick Break's removal and on expiry, and the
# countdown is the fixed one residual tick per |upkeep. The device carry (Trackers.side_screens, [B,2,2] int32: side,
# (Reflect, Light Screen), remaining turns) follows those public events, not the engine leaves. It exists only when
# the engine state carries the leaves (engine_device_public_hooks.initialize); otherwise these hooks do nothing.

def _carry(c):
    return None if c is None else getattr(c.trackers, 'side_screens', None)


# `side` is per lane ([B]: the step orders its actors per lane), so every carry access is indexed by (rows, side).

def device_start(c, side, started, kind, rows):
    carry = _carry(c)
    if carry is None:return
    old = carry[rows, side]
    new = jnp.where(started[:, None] & (jnp.arange(2)[None, :] == kind[:, None]), DURATION, old)
    c._replace(trackers=c.trackers._replace(side_screens=carry.at[rows, side].set(new)))


def device_end(c, side, reflect, light, rows):
    carry = _carry(c)
    if carry is None:return
    ended = jnp.stack((reflect, light), axis=-1)
    c._replace(trackers=c.trackers._replace(side_screens=carry.at[rows, side].set(jnp.where(ended, 0, carry[rows, side]))))


def device_residual(c, eligible):
    carry = _carry(c)
    if carry is None:return
    tick = jnp.asarray(eligible, bool)[:, None, None] & (carry > 0)
    c._replace(trackers=c.trackers._replace(side_screens=jnp.where(tick, carry - 1, carry)))
