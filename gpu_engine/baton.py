"""Direct Baton Pass subset; not a general volatile/event-copy engine."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .state import LEECH_SEED, TRUANT
from .residual_volatiles import BATON_COPY as RESIDUAL_BATON_COPY
from .power_markers import BATON_COPY as POWER_MARKER_BATON_COPY

# The volatile bits copyVolatileFrom carries (sim/pokemon.ts:1267-1274 skips only noCopy conditions). Gen 3 batch W13
# (WIRE-RULINGS X8, M09b.R1): ingrain (ROOTED, bit 3) and curse (CURSED, bit 19) pass; nightmare (bit 18) is noCopy
# (data/moves.ts:12718) and does not. Departure (entry.depart) then zeroes the passer's whole mask.
# Gen 3 batch W14 (X8, M09c.R4): charge, mudsport, watersport and rage (bits 14-17) pass; none is noCopy in Gen 3 (the
# Sports: data/mods/gen4/moves.ts noCopy false). Charge and Rage are normally gone first (Baton Pass's own BeforeMove
# removes Rage, its AfterMove Charge, before the queued switch), so only the Sports are observed to pass.
BATON_VOLATILE_COPY = LEECH_SEED | TRUANT | RESIDUAL_BATON_COPY | POWER_MARKER_BATON_COPY


class BatonTable(NamedTuple):
    move: jax.Array


def from_metadata(metadata):
    return BatonTable(jnp.asarray([
        name == "batonpass" for name in metadata["vocabulary"]["moves"]]))


def copy_to_recipient(state, side, target, *, eligible):
    """Copy supported passable state BEFORE outgoing cleanup and entry events.

    HP, status, species, stats, moves, PP, item and ability belong to the
    recipient. Direct move-trap links transfer at either end. Flash Fire and
    Choice lock do not pass. A successful direct
    Baton cannot retain flinch/Protect/Endure; wider volatile copy is unclaimed.
    """
    rows = jnp.arange(state.hp.shape[0])
    old = state.active[rows, side]
    # Gen 3 copies both `trapped` and `trapper` linked volatiles. Stable party
    # indices identify the owner; a passing owner redirects every linked target.
    own=state.trap_source[rows,side,old]
    state=state._replace(trap_source=state.trap_source.at[rows,side,target].set(
        jnp.where(eligible,own,state.trap_source[rows,side,target])))
    foe=1-side;links=state.trap_source[rows,foe]
    state=state._replace(trap_source=state.trap_source.at[rows,foe].set(
        jnp.where(eligible[:,None] & (links==old[:,None]),target[:,None],links)))
    for name in ("boosts", "substitute_hp", "confusion_counter", "volatile",
                 "protect_counter", "choice_move", "last_move", "encore_move", "encore_counter", "charge_move", "charge_counter"):
        value = getattr(state, name)
        source = value[rows, side, old]
        if name == "volatile":
            source &= jnp.uint32(BATON_VOLATILE_COPY)
        elif name in ("protect_counter", "choice_move", "last_move", "encore_move", "encore_counter"):
            source = jnp.zeros_like(source)
        gate = eligible[:, None] if source.ndim == 2 else eligible
        value = value.at[rows, side, target].set(jnp.where(
            gate, source, value[rows, side, target]))
        state = state._replace(**{name: value})
    # Fidelity M2 (design 2.4): copyVolatileFrom carries perishsong and partiallytrapped (no noCopy) with their
    # durations and the original trapper as source (no remap: the trap holds only while that trapper is active);
    # yawn is noCopy, so the recipient has none. States without the leaves (fixtures) skip it.
    if hasattr(state, "perish_counter"):
        for name in ("perish_counter", "partial_trap_counter", "partial_trap_source", "yawn_counter"):
            value = getattr(state, name)
            source = value[rows, side, old] if name != "yawn_counter" else jnp.zeros_like(value[rows, side, old])
            state = state._replace(**{name: value.at[rows, side, target].set(jnp.where(
                eligible, source, value[rows, side, target]))})
    return state
