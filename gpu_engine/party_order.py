"""The current party order (gate G1, option (a)): the one permutation rule and the one mechanics accessor.

`BattleState.party_order` [B,2,6] int32: party_order[b,s,k] is the physical roster index of the member at Showdown's
`side.pokemon[k]`. Every switch-in swaps the incoming member's position with position 0
(sim/battle-actions.ts:145, :151-153), whatever caused it: a voluntary switch, a faint replacement, Baton Pass or a drag.
A departure or a faint alone, the initial lead entry and the end of a turn change nothing. Baton Pass copies nothing here.

The row is a COMPLETE permutation of 0..5 for every team size: members a short party does not have keep their own
physical positions (docs/gen3/g07_volatile_bits.md 1.3). The only other stored form is the poisoned row, all -1: an
installation that breaks the contract writes it, and no later installation repairs it.

Readers (Beat Up in W17; Assist in W25) use `members`; writers use `install`. `gpu_engine.engine_request_order` keeps its
own ledger for its own purpose; neither module reads or repairs the other. Order changes never come from HP, status, the
active index alone or the final state of a turn.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

PARTY_SIZE = 6
POISON = -1

# Host refusals at a construction, decoding or correspondence boundary.
UNAVAILABLE = "PARTY_ORDER_UNAVAILABLE"                  # the source has no current order at all
INVALID = "INVALID_PARTY_ORDER"                          # a stored order that is not a valid current order
HISTORY_UNAVAILABLE = "PARTY_ORDER_HISTORY_UNAVAILABLE"  # an older layout without proof of its installations
NATIVE_SUCCESSOR_UNAVAILABLE = "NATIVE_PARTY_ORDER_SUCCESSOR_UNAVAILABLE"  # no independent native installation proof
UNKNOWN_SWITCH = "unknown"


class PartyOrderError(ValueError):
    """A host boundary refused a party order; `code` is one of the names above."""

    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


class Members(NamedTuple):
    index: jax.Array    # [...,6] int32 in 0..5: a safe physical index at every position (identity on an invalid row)
    present: jax.Array  # [...,6] bool: the row is valid and that position holds a member the team has
    valid: jax.Array    # [...] bool


def identity(shape=()):
    """The order of a side on which nothing has been installed since the lead: [*shape,6]."""
    return jnp.broadcast_to(jnp.arange(PARTY_SIZE, dtype=jnp.int32), (*shape, PARTY_SIZE))


def is_permutation(order):
    """[...] bool: each of 0..5 exactly once."""
    order = jnp.asarray(order, jnp.int32)
    return jnp.all(jnp.sort(order, axis=-1) == jnp.arange(PARTY_SIZE), axis=-1)


def prefix_party(species):
    """[...] bool: the present members (species > 0) are a non-empty prefix of the physical roster."""
    present = jnp.asarray(species) > 0
    count = jnp.sum(present, axis=-1, keepdims=True)
    return (count[..., 0] > 0) & jnp.all(present == (jnp.arange(PARTY_SIZE) < count), axis=-1)


def valid(order, active, species):
    """[...] bool: `order` [...,6] is a valid current order for `active` [...] and the roster `species` [...,6].

    A complete permutation, position 0 the active, the active present, the present members a prefix of the roster, and
    each absent member in its own (never installed, so never moved) position."""
    order, active = jnp.asarray(order, jnp.int32), jnp.asarray(active, jnp.int32)
    present = jnp.asarray(species) > 0
    safe = jnp.clip(active, 0, PARTY_SIZE - 1)
    active_present = ((active >= 0) & (active < PARTY_SIZE)
                      & jnp.take_along_axis(present, safe[..., None], axis=-1)[..., 0])
    absent_fixed = jnp.all(present | (order == jnp.arange(PARTY_SIZE)), axis=-1)
    return is_permutation(order) & (order[..., 0] == active) & active_present & prefix_party(species) & absent_fixed


def install(order, outgoing, incoming, present, *, eligible):
    """[B,6] int32: the order after one actual installation on the `eligible` [B] rows; other rows are unchanged.

    `outgoing` [B] is the active before the installation, `incoming` [B] the member installed, `present` [B,6] the
    members the team has. The two swap positions. A row is poisoned (all -1) when the stored order is not a permutation
    led by `outgoing`, or when `incoming` is out of range, absent or already active. A poisoned row stays poisoned."""
    order = jnp.asarray(order, jnp.int32)
    outgoing, incoming = jnp.asarray(outgoing, jnp.int32), jnp.asarray(incoming, jnp.int32)
    in_range = (incoming >= 0) & (incoming < PARTY_SIZE)
    has_member = jnp.take_along_axis(jnp.asarray(present, bool), jnp.clip(incoming, 0, PARTY_SIZE - 1)[..., None],
                                     axis=-1)[..., 0]
    good = is_permutation(order) & (order[..., 0] == outgoing) & in_range & has_member & (incoming != outgoing)
    swapped = jnp.where(order == outgoing[..., None], incoming[..., None],
                        jnp.where(order == incoming[..., None], outgoing[..., None], order))
    installed = jnp.where(good[..., None], swapped, POISON)
    return jnp.where(jnp.asarray(eligible, bool)[..., None], installed, order)


def install_side(state, side, incoming, *, eligible):
    """`state` with `party_order` updated for one installation on `side` [B]. Call it BEFORE `active` is written.

    A state without the leaf (a request fixture that is not a BattleState) is returned unchanged."""
    if not hasattr(state, "party_order"):
        return state
    rows = jnp.arange(state.active.shape[0])
    order = install(state.party_order[rows, side], state.active[rows, side], incoming,
                    state.species[rows, side] > 0, eligible=eligible)
    return state._replace(party_order=state.party_order.at[rows, side].set(order))


def state_valid(state):
    """[B,2] bool: each side's stored order is valid for its active and roster."""
    return valid(state.party_order, state.active, state.species)


def members(state, side):
    """The accessor: `side` [B]'s members in current party order.

    Gathers through `index` are always in range. A clipped index is not evidence of validity: use `present` (false on
    every position of an invalid row) before counting or sampling a member."""
    rows = jnp.arange(state.active.shape[0])
    order, species = state.party_order[rows, side], state.species[rows, side]
    ok = valid(order, state.active[rows, side], species)
    index = jnp.where(ok[:, None], jnp.clip(order, 0, PARTY_SIZE - 1), jnp.arange(PARTY_SIZE))
    present = ok[:, None] & (jnp.take_along_axis(species, index, axis=-1) > 0)
    return Members(index, present, ok)


# ---------------------------------------------------------------- host boundaries (plain Python)

def host_valid(order, active, species):
    """`valid` for one side as Python values, without JAX: order (6), active, species (6)."""
    order, species = [int(v) for v in order], [int(v) for v in species]
    count = sum(v > 0 for v in species)
    return (len(order) == PARTY_SIZE and len(species) == PARTY_SIZE and sorted(order) == list(range(PARTY_SIZE))
            and count > 0 and all((v > 0) == (i < count) for i, v in enumerate(species))
            and 0 <= int(active) < count and order[0] == int(active)
            and all(order[i] == i for i in range(count, PARTY_SIZE)))


def host_install(order, incoming, species):
    """The same swap for one side as Python values; raises INVALID_PARTY_ORDER where `install` would poison."""
    order = [int(v) for v in order]
    if not host_valid(order, order[0] if order else -1, species):
        raise PartyOrderError(INVALID, f"order {order}")
    incoming = int(incoming)
    if not 0 <= incoming < PARTY_SIZE or int(species[incoming]) <= 0 or incoming == order[0]:
        raise PartyOrderError(INVALID, f"installation of member {incoming} into {order}")
    at = order.index(incoming)
    order[0], order[at] = order[at], order[0]
    return tuple(order)


def host_replay(installations, species, *, lead=0):
    """The order after a COMPLETE installation history: every member installed after the lead, in order.

    The caller must hold a complete history. An empty one is a proof of no installation only if the caller proved it
    complete; a missing history is HISTORY_UNAVAILABLE, not an empty list. The lead is physical member 0."""
    if installations is None:
        raise PartyOrderError(HISTORY_UNAVAILABLE, "no complete installation history")
    if int(lead) != 0:
        raise PartyOrderError(INVALID, "the lead is physical member 0")
    order = tuple(range(PARTY_SIZE))
    if not host_valid(order, 0, species):
        raise PartyOrderError(INVALID, "non-prefix or empty party")
    for incoming in installations:
        order = host_install(order, incoming, species)
    return order


def host_public_history(lines):
    """Per side, the names in a COMPLETE public protocol history's switch-ins, in order; the first is the lead.

    Every `|switch|` and `|drag|` line is one actual installation (Baton Pass and a faint replacement print `|switch|`).
    A history whose leads are missing, or come after a turn or a move has begun, is not complete: it is refused with
    HISTORY_UNAVAILABLE, never treated as an empty one. Gen 3 prints no `|replace|` line, so one refuses too."""
    from pokezero.dex import normalize_id
    if not lines:
        raise PartyOrderError(HISTORY_UNAVAILABLE, "no public protocol history")
    history = ([], [])
    for line in lines:
        parts = line.split("|")
        kind = parts[1] if len(parts) > 1 else ""
        if kind in ("turn", "move") and not all(history):
            raise PartyOrderError(HISTORY_UNAVAILABLE, "the history does not begin with both leads")
        if kind == "replace":
            raise PartyOrderError(HISTORY_UNAVAILABLE, "a replace line is not a Gen 3 installation")
        if kind not in ("switch", "drag"):
            continue
        if len(parts) < 4 or parts[2][:2] not in ("p1", "p2"):
            raise PartyOrderError(HISTORY_UNAVAILABLE, "malformed switch line")
        side, name = int(parts[2][1]) - 1, normalize_id(parts[3].split(",")[0])
        if not name or (kind == "drag" and not history[side]):
            raise PartyOrderError(HISTORY_UNAVAILABLE, "malformed switch line")
        history[side].append(name)
    if not all(history):
        raise PartyOrderError(HISTORY_UNAVAILABLE, "the history does not show both leads")
    return tuple(tuple(names) for names in history)


def host_history_order(names, party):
    """One side's current order: `names` (host_public_history) replayed over `party`, its physical members' names.

    A name must be exactly one member. The lead must be physical member 0, as the engine numbers every party."""
    from pokezero.dex import normalize_id
    keys = [normalize_id(name) for name in party]
    if not 1 <= len(keys) <= PARTY_SIZE or any(keys.count(name) != 1 for name in names):
        raise PartyOrderError(HISTORY_UNAVAILABLE, "an installation does not name exactly one party member")
    incoming = [keys.index(name) for name in names]
    if not incoming:
        raise PartyOrderError(HISTORY_UNAVAILABLE, "no lead")
    return host_replay(incoming[1:], [1] * len(keys) + [0] * (PARTY_SIZE - len(keys)), lead=incoming[0])


def host_encounter_order(names):
    """The same replay in public encounter numbering (0 is the lead, then first-appearance order)."""
    seen = tuple(dict.fromkeys(names))
    if not 1 <= len(seen) <= PARTY_SIZE:
        raise PartyOrderError(HISTORY_UNAVAILABLE, "more members shown than a party holds")
    return host_replay([seen.index(name) for name in names[1:]], [1] * PARTY_SIZE)


@dataclass(frozen=True)
class InstallEvidence:
    """What is proved about one side's installations in ONE native step, before any successor is read.

    switch: None (no switch or replacement was requested), UNKNOWN_SWITCH (the caller did not bind the request), or the
    physical member the request names. drag: whether an opposing Roar or Whirlwind can run in the step (at most one
    opposing move runs, so at most one drag). interruptible: whether an opposing Pursuit can stop the switch; a foe whose
    move was Pursuit did not drag. Baton Pass is not listed: its installation is the NEXT request's replacement."""
    switch: int | str | None = None
    drag: bool = False
    interruptible: bool = False


def host_native_sequence(active, final, evidence):
    """The one installation sequence that `evidence` and the native `final` active allow, or a refusal.

    A final active index alone is not a sequence (A to B to A ends where it began), so every ambiguous case raises
    NATIVE_PARTY_ORDER_SUCCESSOR_UNAVAILABLE."""
    active, final = int(active), int(final)

    def refuse(why):
        raise PartyOrderError(NATIVE_SUCCESSOR_UNAVAILABLE, f"{why} (active {active} to {final}, {evidence})")
    switch, drag = evidence.switch, evidence.drag
    if switch == UNKNOWN_SWITCH:
        if drag:
            refuse("an unbound request and a possible drag")
        return () if final == active else (final,)
    if switch is None:
        if final == active:
            return ()                     # a drag never installs the member already active
        return (final,) if drag else refuse("the active changed without a possible installation")
    if switch == active:
        refuse("the request names the active member")
    if final == switch:
        return (switch,)
    if final == active:
        if evidence.interruptible:
            return refuse("a stopped switch and a drag back are not distinguished") if drag else ()
        return (switch, final) if drag else refuse("the requested installation did not happen")
    return (switch, final) if drag else refuse("the active is not the requested member")


def host_native_successor(orders, active, species, final, evidence):
    """Both sides' native successor orders: the ROOT carry with the proved sequence applied. No JAX successor is read."""
    out = []
    for side in range(2):
        order = tuple(int(v) for v in orders[side])
        for incoming in host_native_sequence(active[side], final[side], evidence[side]):
            order = host_install(order, incoming, species[side])
        out.append(order)
    return tuple(out)


def require_host(orders, active, species):
    """Both sides' (6,)-rows as tuples, or INVALID_PARTY_ORDER; None is PARTY_ORDER_UNAVAILABLE."""
    if orders is None:
        raise PartyOrderError(UNAVAILABLE, "the source carries no current party order")
    out = tuple(tuple(int(v) for v in row) for row in orders)
    if len(out) != 2:
        raise PartyOrderError(INVALID, "two sides required")
    for side in range(2):
        if not host_valid(out[side], active[side], species[side]):
            raise PartyOrderError(INVALID, f"side {side}: order {out[side]}, active {int(active[side])}")
    return out
