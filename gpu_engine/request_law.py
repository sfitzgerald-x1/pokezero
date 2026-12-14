"""The engine's request law: which seats a battle state requests, which wait, and which must switch.

One definition, read by the step, by the request masks and by every caller that admits or records a
decision, so no caller derives its own. A seat's raw forced switch is an engine-boundary surrogate for
the simulator's switch flag: a pending forced switch, or a fainted active.

A replacement boundary requests only its forced seats and leaves the other side waiting; any other live
boundary requests both seats. A seat whose replacement is suspended (queued behind another entrant) is
neither requested nor a reason to wait; this engine has no suspended replacement yet, so
``suspended_replacement`` returns None and the law traces exactly the ops it always has.

``xp`` is the array namespace (jax.numpy inside programs, numpy on host).
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class SeatRequests(NamedTuple):
    raw_forced: object      # [B,2] forced switch flag or fainted active, before suspension
    suspended: object       # [B,2] replacement queued behind another entrant; None: the engine has none
    forced: object          # [B,2] raw_forced, live and not suspended: a requested replacement
    replacement: object     # [B]   the boundary is a replacement request
    requested: object       # [B,2] the seat must choose an action
    refused: object         # [B]   live boundary whose only forced seats are suspended; None with no suspension


def active_hp(state, *, xp=jnp):
    return xp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]


def suspended_replacement(state, *, xp=jnp):
    """Seats whose replacement is queued behind another entrant's; None while the engine has no such state."""
    return None


def raw_forced(state, *, hp=None, xp=jnp):
    """[B,2] a forced switch is pending or the active has fainted (the legality surrogate)."""
    if hp is None:
        hp = active_hp(state, xp=xp)
    return state.forced_switch | (hp <= 0)


def seat_requests(state, *, hp=None, live=None, xp=jnp) -> SeatRequests:
    """The request law at a boundary.

    live: [B] games still deciding; None leaves liveness to the caller (the step derives it from the
    request itself). requested and forced never include a game that is not live.
    """
    raw = raw_forced(state, hp=hp, xp=xp)
    forced = raw if live is None else live[:, None] & raw
    suspended = suspended_replacement(state, xp=xp)
    refused = None
    if suspended is not None:
        genuine = forced & ~suspended
        refused = xp.any(forced, axis=1) & ~xp.any(genuine, axis=1)
        forced = genuine
    replacement = xp.any(forced, axis=1)
    requested = ~replacement[:, None] | forced
    if refused is not None:
        requested = requested & ~refused[:, None]
    if live is not None:
        requested = live[:, None] & requested
    return SeatRequests(raw, suspended, forced, replacement, requested, refused)


def waiting(requests: SeatRequests, *, live=None):
    """[B,2] the seat is not asked now because the other side is replacing."""
    seats = requests.replacement[:, None] & ~requests.forced
    return seats if live is None else live[:, None] & seats
