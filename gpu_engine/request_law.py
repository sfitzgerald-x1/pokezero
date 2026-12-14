"""The engine's request law: which seats a battle state requests, which wait, and which must switch.

One definition for every caller that admits or records a decision, so no caller derives its own. The
host and benchmark request helpers read it now. The step, both request masks and the other engine copies
still carry their own expressions and move onto it with the suspended-replacement change. The
enrolment table lists them, and an agreement test feeds each one its production input. A seat's raw forced
switch is an engine-boundary surrogate for the simulator's switch flag: a pending forced switch, or a
fainted active.

A replacement boundary requests only its forced seats and leaves the other side waiting; any other live
boundary requests both seats. A seat whose replacement is suspended (queued behind another entrant) is
neither requested nor a reason to wait. A state carries its suspended replacements in
``queued_switch_target`` (the party slot of an instaswitch queued behind a replacement that fainted on
entry; -1 none). A state without that field has no suspension: ``suspended_replacement`` returns None
and the law traces only the unsuspended expression.

``xp`` is the array namespace (jax.numpy inside programs, numpy on host).
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class SeatRequests(NamedTuple):
    raw_forced: object      # [B,2] forced switch flag or fainted active, before suspension
    suspended: object       # [B,2] replacement queued behind another entrant; None: the engine has none
    forced: object          # [B,2] live, raw_forced and not suspended: a requested replacement
    replacement: object     # [B]   live and some seat is forced: the boundary is a replacement request
    requested: object       # [B,2] live, and forced or no replacement: the seat must choose an action
    waiting: object         # [B,2] live replacement boundary, seat not forced: it waits
    refused: object         # [B]   live boundary whose only forced seats are suspended; None with no suspension


def active_hp(state, *, xp=jnp):
    return xp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]


def suspended_replacement(state, *, xp=jnp):
    """[B,2] seats whose replacement is queued behind another entrant's; None for a state without the field."""
    queued = getattr(state, 'queued_switch_target', None)
    return None if queued is None else queued >= 0


def raw_forced(state, *, hp=None, xp=jnp):
    """[B,2] a forced switch is pending or the active has fainted (the legality surrogate)."""
    if hp is None:
        hp = active_hp(state, xp=xp)
    return state.forced_switch | (hp <= 0)


def seat_requests(state, *, hp=None, done=None, xp=jnp) -> SeatRequests:
    """The request law at a boundary.

    done: [B] finished games, which request nothing; None leaves liveness to the caller (the step
    derives it from the request itself, and treats every game as live here).

    Inside a program only the fields a caller reads are lowered, and those in a fixed order, so a
    caller that reads ``requested`` lowers exactly the expression it had before the law existed.
    """
    raw = raw_forced(state, hp=hp, xp=xp)
    live = None if done is None else ~done[:, None]
    switching = raw
    suspended = suspended_replacement(state, xp=xp)
    refused = None
    if suspended is not None:
        switching = raw & ~suspended
        refused = xp.any(raw, axis=1) & ~xp.any(switching, axis=1)
    any_switching = xp.any(switching, axis=1)
    requested = ~any_switching[:, None] | switching
    if refused is not None:
        requested = requested & ~refused[:, None]
    if live is not None:
        requested = live & requested
        forced = live & switching
        replacement = live[:, 0] & any_switching
        refused = None if refused is None else live[:, 0] & refused
    else:
        forced, replacement = switching, any_switching
    waiting = replacement[:, None] & ~forced
    return SeatRequests(raw, suspended, forced, replacement, requested, waiting, refused)


class RequestBoundaryError(ValueError):
    """A boundary the request law refuses: only suspended seats, or a forced seat with no legal switch."""


def check_boundary(requests: SeatRequests, mask, *, live, xp):
    """Host check of one boundary before any decision is taken from it.

    A nonempty raw action mask is not proof that a seat has been requested: the request comes from the
    law, and the mask only has to offer a requested forced seat at least one switch.
    """
    live = xp.asarray(live, bool)
    if requests.refused is not None and bool(xp.any(xp.asarray(requests.refused) & live)):
        raise RequestBoundaryError('a live boundary whose only forced seats are suspended has no requester')
    forced = xp.asarray(requests.forced) & live[:, None]
    switches = xp.any(xp.asarray(mask)[..., 4:], axis=-1)
    if bool(xp.any(forced & ~switches)):
        raise RequestBoundaryError('a requested forced seat has no legal replacement')
    if bool(xp.any(live & ~xp.any(xp.asarray(requests.requested) & live[:, None], axis=1))):
        raise RequestBoundaryError('a live boundary requests no seat')
    return requests
