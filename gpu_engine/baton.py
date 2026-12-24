"""Direct Baton Pass subset; not a general volatile/event-copy engine."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import markers
from .state import LEECH_SEED, TRUANT, FOCUS_ENERGY, LOCK_SLOT_LEAVES, LOCK_MON_LEAVES
from .markers import BATON_BITS as MARKER_BATON_COPY
from .residual_volatiles import BATON_COPY as RESIDUAL_BATON_COPY
from .power_markers import BATON_COPY as POWER_MARKER_BATON_COPY
from .restrictions import BATON_COPY_BITS as RESTRICTION_BATON_COPY
from . import locked_moves as locks

# Gen 3 batch W06 (WIRE-RULINGS M03.R8, R10): the M03 volatile-mask bits Baton Pass carries. The only M03 mask bit is
# defensecurl (locked_moves.DEFENSE_CURL, bit 11), which is noCopy (data/moves.ts:3442), so this is empty: the five lock
# volatiles live in their own leaves (copied below), not in the mask.
M03_BATON_COPY = 0

# Gen 3 batch W18 (WIRE-RULINGS X8 F-CRIT row; condition 5): focusenergy has no noCopy (data/moves.ts:5977-6006), so
# copyVolatileFrom carries it to the recipient silently (no -start line on a Baton transfer).
FOCUS_ENERGY_BATON_COPY = FOCUS_ENERGY

# The volatile bits copyVolatileFrom carries (sim/pokemon.ts:1267-1274 skips only noCopy conditions). Gen 3 batch W13
# (WIRE-RULINGS X8, M09b.R1): ingrain (ROOTED, bit 3) and curse (CURSED, bit 19) pass; nightmare (bit 18) is noCopy
# (data/moves.ts:12718) and does not. Departure (entry.depart) then zeroes the passer's whole mask.
# Gen 3 batch W14 (X8, M09c.R4): charge, mudsport, watersport and rage (bits 14-17) pass; none is noCopy in Gen 3 (the
# Sports: data/mods/gen4/moves.ts noCopy false). Charge and Rage are normally gone first (Baton Pass's own BeforeMove
# removes Rage, its AfterMove Charge, before the queued switch), so only the Sports are observed to pass.
# Gen 3 batch W10 (WIRE-RULINGS X8, M08 row): grudge (GRUDGE, bit 22; no noCopy in data/moves.ts:7889-7928) passes, ORed in
# as the named restrictions constant; torment (20, :19719) and imprison (21, :9505) are noCopy and do not.
# Gen 3 batch W11 (WIRE-RULINGS X8, M09a.R3): lockon (LOCK_ON, bit 13; Gen 4 sets noCopy false, data/mods/gen4/moves.ts:
# 763-768) passes; minimize (bit 10) and foresight (bit 12) are noCopy and do not. Each group's named constant is ORed in;
# no literal mask, and no earlier group's bit is removed.
BATON_VOLATILE_COPY = (LEECH_SEED | TRUANT | RESIDUAL_BATON_COPY | POWER_MARKER_BATON_COPY | M03_BATON_COPY
                       | RESTRICTION_BATON_COPY | MARKER_BATON_COPY | FOCUS_ENERGY_BATON_COPY)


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
    # Gen 3 batch W06 (M03.R8, R10): lockedmove, rollout, iceball, uproar and bide have no noCopy, so copyVolatileFrom
    # carries each LIVE one with its duration / trueDuration / hitCount payload, its insertion stamp and the mon's clock
    # (so getLockedMove() keeps the same oldest answerer), Bide's totalDamage and source; twoturnmove and mustrecharge pass
    # with their payloads and stamps. Then the departing holder's copies are cleared (entry.depart clears them again).
    # The defensecurl bit is noCopy (M03_BATON_COPY above). States without the leaves (fixtures) skip it.
    if hasattr(state, "locked_move"):
        # LOCK_MON_LEAVES holds lock_clock, bide_damage, bide_source, charge_stamp and recharge_stamp; charge_move and
        # charge_counter are copied by the loop above.
        for name in LOCK_SLOT_LEAVES + LOCK_MON_LEAVES + ("recharge_counter",):
            value = getattr(state, name)
            source = value[rows, side, old]
            gate = eligible[:, None] if source.ndim == 2 else eligible
            state = state._replace(**{name: value.at[rows, side, target].set(jnp.where(
                gate, source, value[rows, side, target]))})
        # The passer's W06 leaves only; its charge / recharge payloads are left to entry.depart, as before W06.
        for name in LOCK_SLOT_LEAVES + LOCK_MON_LEAVES:
            value = getattr(state, name)
            empty = locks.BIDE_SOURCE_NONE if name == "bide_source" else 0
            gate = eligible[:, None] if value[rows, side, old].ndim == 2 else eligible
            state = state._replace(**{name: value.at[rows, side, old].set(jnp.where(
                gate, empty, value[rows, side, old]))})
    # Gen 3 batch W10 (WIRE-RULINGS X8, M08 row; restrictions.BATON_COPY_LEAVES): taunt has no noCopy, so its duration
    # passes; disable is noCopy (data/moves.ts:3671), so the recipient gets no disable_counter, no disable_move and no
    # derived disabled slots. last_move is zeroed above, never transferred (verdict section 3). States without the leaves
    # (fixtures that predate W10) skip it.
    if hasattr(state, "taunt_counter"):
        for name in ("taunt_counter", "disable_counter", "disable_move"):
            value = getattr(state, name)
            source = value[rows, side, old] if name == "taunt_counter" else jnp.zeros_like(value[rows, side, old])
            state = state._replace(**{name: value.at[rows, side, target].set(jnp.where(
                eligible, source, value[rows, side, target]))})
    # Gen 3 batch W11 (M09a.R3, X8): lockon's two leaves travel with its bit (copyVolatileFrom's shallow clone keeps the
    # duration and the source, sim/pokemon.ts:1274). The locked target is a FOE party identity, so it is kept as is (no
    # remap, unlike the own-side trap links above). Every BattleState carries both leaves (state.py): no fallback.
    counter, locked = markers.baton_copy(state.lock_on_counter, state.lock_on_target, side, old, target,
                                         eligible=eligible)
    state = state._replace(lock_on_counter=counter, lock_on_target=locked)
    # Gen 3 batch W17 (M11d.R3): furycutter has no noCopy, so its multiplier and duration pass (data/moves.ts:6328-6339;
    # sim/pokemon.ts:1267-1274). party_order is not a volatile: the installation that follows swaps positions.
    if hasattr(state, "fury_cutter_mult"):
        for name in ("fury_cutter_mult", "fury_cutter_turns"):
            value = getattr(state, name)
            state = state._replace(**{name: value.at[rows, side, target].set(jnp.where(
                eligible, value[rows, side, old], value[rows, side, target]))})
    return state
