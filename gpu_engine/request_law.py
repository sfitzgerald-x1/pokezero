"""The engine's request law: which seats a battle state requests, which wait, and which must switch.

One definition, read by the step, by the request masks and by every caller that admits or records a
decision, so no caller derives its own. A seat's raw forced switch is an engine-boundary surrogate for
the simulator's switch flag: a pending forced switch, or a fainted active.

A replacement boundary requests only its forced seats and leaves the other side waiting; any other live
boundary requests both seats. A seat whose replacement is suspended (queued behind another entrant) is
neither requested nor a reason to wait. A state carries its suspended replacements in
``queued_switch_target`` (the party slot of an instaswitch queued behind a replacement that fainted on
entry; -1 none). A state without that field has no suspension: ``suspended_replacement`` returns None
and the law traces only the unsuspended expression.

``xp`` is the array namespace (jax.numpy inside programs, numpy on host).

Gen 3 batch W10 adds the move-offer half of the law (``move_offers``): Imprison's PRIVATE legal mask versus the
OBSERVED request, with the no-legal-slot Struggle exception and the rejected-choice update (WIRE-RULINGS M08.R1).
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


class MoveOffers(NamedTuple):
    """Gen 3 batch W10 (WIRE-RULINGS M08.R1): the active's four move slots split into what the validator ACCEPTS
    (PRIVATE) and what the request SHOWS (public). Feeding ``legal_private`` to an observation or a public request leaks
    the opposing imprisoner's moves; observations use ``observed`` and ``maybe_disabled`` only."""
    legal_private: object    # [B,2,4] the validator's set (sim/side.ts:629,741-756): dispatch legality. PRIVATE.
    observed: object         # [B,2,4] the request's enabled slots (sim/pokemon.ts:1046-1048,1116)
    maybe_disabled: object   # [B,2]   request.maybeDisabled (sim/pokemon.ts:1142-1147)
    rejected: object         # [B,2,4] shown enabled, refused by the validator with a choice error (sim/side.ts:741-756)
    forced_struggle: object  # [B,2]   no legal slot: any move choice becomes Struggle (sim/side.ts:709-720)


def move_offers(state, restrictions, *, usable=None, xp=jnp):
    """The one composition of the request-time restriction terms (Taunt, Torment, Imprison; restrictions.mask_terms) with
    the existing canonical usable-move surface (PP, the derived Disable slots, Choice, Encore). ``usable`` is
    state.usable_moves(state) (passed in: state imports this module). A hard lock (a Solar Beam release or a recharge,
    which usable already reduced to its single slot) wins over every term, as getLockedMove does (sim/pokemon.ts:
    1105-1106), and clears maybeDisabled (:1133-1135). The singles active is always the side's last active
    (sim/pokemon.ts:1213-1220). Read by transition.action_mask (private) and transition.observed_action_mask (public)."""
    from . import restrictions as restriction_rules
    rows = xp.arange(state.hp.shape[0])[:, None]
    sides = xp.arange(2)[None, :]
    foes = 1 - sides
    active = state.active
    moves = state.moves[rows, sides, active]
    foe_moves = state.moves[rows, foes, active[:, ::-1]]
    foe_hp = state.hp[rows, foes, active[:, ::-1]]
    if hasattr(state, 'locked_move'):
        from .state import get_locked_move
        hard = get_locked_move(state).held
    else:
        charge = state.charge_move[rows, sides, active] > 0
        recharge = getattr(state, 'recharge_counter', None)
        hard = charge if recharge is None else charge | (recharge[rows, sides, active] > 0)
    terms = restriction_rules.mask_terms(restrictions, moves, taunt_counter=state.taunt_counter[rows, sides, active],
        volatile=state.volatile[rows, sides, active], last_move=state.last_move[rows, sides, active],
        foe_volatile=state.volatile[rows, foes, active[:, ::-1]], foe_moves=foe_moves, foe_alive=foe_hp > 0,
        base_usable=usable, last_active=True, hard_locked=hard)
    legal = xp.where(hard[..., None], usable, terms.legal_private)
    observed = xp.where(hard[..., None], usable, terms.observed_request)
    forced = ~xp.any(legal, axis=-1)
    rejected = observed & ~legal & ~forced[..., None]
    return MoveOffers(legal, observed, terms.maybe_disabled, rejected, forced)


def dispatches_struggle(state, restrictions, *, usable, xp=jnp):
    """[B,2] seats whose move choice the step dispatches as Struggle: transition.step_with_chance's own rule, for callers
    that label the executed move. ``restrictions`` None (a table without the M08 rows) leaves PP, Disable, Choice and
    Encore only. PRIVATE like ``legal_private`` until the move is executed: never an observation input."""
    if restrictions is None:
        return ~xp.any(usable, axis=-1)
    return move_offers(state, restrictions, usable=usable, xp=xp).forced_struggle


def rejected_update(offers, slot, *, xp=jnp):
    """The rejected-choice update (sim/side.ts:756-771): after a choice error on a hidden-disabled slot, that player's
    request is re-sent with the slot disabled (and its source). ``slot`` [B,2] is the refused move slot (-1 none).
    Returns the updated observed [B,2,4] mask; a slot that was not rejected leaves the request unchanged."""
    hit = (xp.arange(4) == slot[..., None]) & offers.rejected
    return offers.observed & ~hit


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
