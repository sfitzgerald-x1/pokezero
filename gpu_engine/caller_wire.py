"""Gen 3 batch W25 (WIRE-RULINGS M12): connects the frozen module callers.py (Metronome, Assist, Mirror Move, Nature
Power) to the step. callers.py keeps the pure picks; this file owns what needs the battle state: the table for a real
vocabulary, the party-order adapter, Nature Power's self-roll, the Pressure payment and the attackedBy record.

Metronome's candidate order (M12.R1). callers.from_metadata needs the simulator's order. A vocabulary supplies it as
metadata['metronome_order'] (the simulator's num-ordered ids) or as a `num` on every candidate row; the count must then
be METRONOME_COUNT. generate_teams.cjs emits neither today, and every pool's vocabulary names Metronome, so a table
without the order leaves Metronome UNWIRED (kind 0: the same no-effect placeholder as before W25) instead of guessing an
order. gpu_engine/ported refuses Metronome in both cases until its reachable callees are ported.

Party order (M12.R9). `party_order` is the ONE place W17's authoritative permutation plugs in; see its docstring.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import callers
from . import held_extra as held_rules
from . import pressure as pp_cost
from . import weather as climate
from .markers import FORESIGHT


METRONOME_COUNT = len(callers.GEN3_METRONOME_ORDER)     # the Gen 3 candidate count (WIRE-RULINGS M12.R1)
# ChanceInputs.metronome's static bound. sample_chance_inputs has no table, so the bound is the pinned count, which a
# wired table is required to have: draw % count is then the identity.
METRONOME_BOUND = METRONOME_COUNT
RECORD_FIELDS = ("last_attacked_move", "last_attacker", "prev_attacked_move", "prev_attacker")   # AttackRecord order
# Moves whose target is the foe's SIDE: tryMoveHit returns before gotAttacked (data/mods/gen3/scripts.ts:306-320),
# although they draw Pressure (pressure.NON_FOE_MOVES), so the record cannot reuse that column alone.
SIDE_TARGET_MOVES = frozenset(("spikes",))
# Field moves (target `all`) return there too.
FIELD_TARGET_MOVES = frozenset(("haze", "perishsong", "mudsport", "watersport", "raindance", "sunnyday", "sandstorm",
                                "hail"))
# Their onTry sets a slot condition and ends the use, so the setting turn never reaches gotAttacked; the impact does (W08).
DELAYED_MOVES = frozenset(("futuresight", "doomdesire"))


class CallerWire(NamedTuple):
    table: callers.CallerTable
    records: jax.Array      # [M] bool: aimed at the opposing Pokemon, so a landed use reaches gotAttacked
    damaging: jax.Array     # [M] bool: not Status, so the natural type immunity stops it before gotAttacked


class Dispatch(NamedTuple):
    move: jax.Array        # [B] the move that executes (the failing caller when the chain failed)
    acts: jax.Array        # [B] the executed move goes on; False on a failed caller
    chain: jax.Array       # [B,4] every reached move, 0 after the last
    depth: jax.Array       # [B] caller levels that handed off
    immediate: jax.Array   # [B] the move that called `move`, 0 when none did
    metronome_used: jax.Array
    caller_pick_used: jax.Array
    nature_power_rolled: jax.Array


def from_metadata(metadata, *, metronome_count=METRONOME_COUNT):
    """CallerWire, or None when the vocabulary has none of the four callers. `metronome_count` is for tests on a small
    vocabulary; the step's own build always requires METRONOME_COUNT."""
    names = list(metadata["vocabulary"]["moves"])
    if not any(name in callers.CALLER_KINDS for name in names):
        return None
    rows = metadata["moves"]
    order = metadata.get("metronome_order")
    flagged = [row for name, row in zip(names, rows) if row is not None and not name.startswith(callers.HIDDEN_POWER)
               and (row.get("flags") or {}).get("metronome")]
    wired = callers.METRONOME in names and (order is not None or (bool(flagged)
        and all(row.get("num") is not None for row in flagged)))
    if wired:
        table = callers.from_metadata(metadata, metronome_count=metronome_count, metronome_order=order)
    else:
        # No pinned order: build without the Metronome candidates and leave Metronome itself unwired.
        stripped = [None if row is None else {**row, "flags": {k: v for k, v in (row.get("flags") or {}).items()
                                                               if k != "metronome"}} for row in rows]
        table = callers.from_metadata({**metadata, "moves": stripped})
        table = table._replace(kind=jnp.where(table.kind == callers.KIND_METRONOME, callers.KIND_NONE, table.kind))
    excluded = pp_cost.NON_FOE_MOVES | SIDE_TARGET_MOVES | FIELD_TARGET_MOVES | DELAYED_MOVES
    return CallerWire(table,
        jnp.asarray([name != "_none" and name not in excluded for name in names]),
        jnp.asarray([row is not None and row.get("category") != "Status" for row in rows]))


def metronome_chance(keys):
    """ChanceInputs.metronome [B,2] from the step's split keys, at the pinned static bound."""
    return callers.metronome_chance(keys, METRONOME_BOUND)


def complete_permutation(order):
    """[B,6] permutation from a party order whose absent positions hold -1 (G07's absent-slot contract): each -1 takes
    the smallest physical index the row does not name. Those members have no moves (state.moves is zero-padded), so
    Assist drops them; without this a -1 would wrap to physical slot 5 in take_along_axis (M12.R9)."""
    order = jnp.asarray(order, jnp.int32)
    present = jnp.any(order[:, :, None] == jnp.arange(6)[None, None, :], axis=1)
    missing = jnp.argsort(present, axis=1, stable=True)
    rank = jnp.cumsum(order < 0, axis=1) - 1
    return jnp.where(order < 0, jnp.take_along_axis(missing, jnp.clip(rank, 0, 5), axis=1), order).astype(jnp.int32)


def party_order(state, side):
    """([B,6] physical index at each Showdown party position, [B] the active's position).

    W17 HOOK. W17 (M11d) owns the authoritative leaf `party_order` [B,2,6], -1 at absent positions. Once BattleState has
    it, this function reads it and nothing else in W25 changes. Until then the order is PROVISIONAL: the roster order
    with the active exchanged into position 0. That is exact only before a side's second distinct switch. Assist samples
    uniformly over the candidate slots, so its outcome LAW is the same for every complete permutation; only which draw
    picks which slot depends on the order. A draw-coupled simulator comparison therefore needs W17, and gpu_engine/ported
    refuses Assist until then."""
    rows = jnp.arange(state.active.shape[0])
    active = state.active[rows, side]
    leaf = getattr(state, "party_order", None)
    if leaf is not None:
        order = complete_permutation(leaf[rows, side])
        return order, jnp.argmax(order == active[:, None], axis=1).astype(jnp.int32)
    base = jnp.arange(6, dtype=jnp.int32)[None, :]
    order = jnp.where(base == active[:, None], 0, base)
    return order.at[:, 0].set(active.astype(jnp.int32)), jnp.zeros_like(active, dtype=jnp.int32)


def _nature_power_hit(state, side, roll, weather, tables):
    """[B] Nature Power's 95 roll by the user against itself (M12.R7): its own stages, Foresight's clamp of its own
    positive evasion, its own Hustle, Compound Eyes and Sand Veil, and its own Bright Powder or Lax Incense."""
    rows = jnp.arange(state.active.shape[0])
    active = state.active[rows, side]
    ability = state.ability[rows, side, active]
    boosts = state.boosts[rows, side, active]
    foresight = (state.volatile[rows, side, active] & jnp.uint32(FORESIGHT)) != 0
    evasion = jnp.where(foresight & (boosts[:, 6] > 0), 0, boosts[:, 6])
    false = jnp.zeros(active.shape, bool)
    # Nature Power is Normal, a Gen 3 physical type, so Hustle always applies to its roll.
    options = dict(hustle=false if tables.combat is None else tables.combat.hustle[ability],
        compound_eyes=false if tables.combat is None else tables.combat.compound_eyes[ability],
        sand_veil=false if tables.weather is None else tables.weather.sand_veil[ability] & (weather == climate.SAND))
    if tables.held_extra is None:
        return callers.nature_power_hit(boosts[:, 5], evasion, roll, **options)
    return held_rules.accuracy_hit(tables.held_extra, state.item[rows, side, active],
        jnp.full(roll.shape, callers.NATURE_POWER_ACCURACY, jnp.int32), boosts[:, 5], evasion, roll, **options)


def dispatch(tables, state, side, move, *, acts, metronome_draw, caller_pick_draw, accuracy_roll):
    """Resolve the callers of `move` (after Sleep Talk's choice) for the acting `side` [B]. `tables` is the MoveTable.

    Rows that do not act, or whose move is no caller, return `move` and `acts` unchanged."""
    wire = tables.callers
    rows = jnp.arange(move.shape[0])
    foe = 1 - side
    active = state.active[rows, side]
    weather = state.weather
    if tables.weather is not None:
        seats = jnp.arange(2)[None, :]
        weather = climate.effective(tables.weather, state.weather, state.ability[rows[:, None], seats, state.active],
                                    state.hp[rows[:, None], seats, state.active])
    order, position = party_order(state, side)
    result = callers.resolve(wire.table, move, metronome_draw=metronome_draw, caller_pick_draw=caller_pick_draw,
        ordered_party_moves=callers.party_order_moves(state.moves[rows, side], order), user_position=position,
        last_attacked_move=state.last_attacked_move[rows, side, active],
        last_attacker=state.last_attacker[rows, side, active], foe_last_move=state.last_move[rows, foe],
        foe_moves=state.moves[rows, foe], hp_type=state.hidden_power_type[rows, side, active],
        nature_power_hit=_nature_power_hit(state, side, accuracy_roll, weather, tables))
    calling = acts & (wire.table.kind[move] != callers.KIND_NONE)
    chain = jnp.where(calling[:, None], result.chain, jnp.zeros_like(result.chain).at[:, 0].set(move))
    depth = jnp.where(calling, result.depth, 0)
    return Dispatch(jnp.where(calling, result.move, move), acts & (result.ok | ~calling), chain, depth,
        jnp.where(calling, callers.immediate_caller(result), 0), calling & result.metronome_used,
        calling & result.caller_pick_used, calling & result.nature_power_rolled)


def charge_pressure(table, state, side, called, *, eligible):
    """[B,2,6,4] pp after M12.R4: when `called.move` targets a living Pressure foe, one extra PP from the user's first
    slot holding the IMMEDIATE caller; none when the user does not know it. Before TryMove and accuracy, so a called move
    that then fails or misses still pays. A move Sleep Talk itself called pays in the step's Sleep Talk branch: it has
    depth 0 here, so the two never charge the same call."""
    rows = jnp.arange(called.move.shape[0])
    foe = 1 - side
    active, foe_active = state.active[rows, side], state.active[rows, foe]
    extra = pp_cost.cost(table, called.move, state.types[rows, side, active], state.ability[rows, foe, foe_active],
                         state.hp[rows, foe, foe_active]) - 1
    slot = callers.pressure_slot(state.moves[rows, side, active], called.immediate)
    at = jnp.maximum(slot, 0)
    old = state.pp[rows, side, active, at]
    pays = eligible & (called.depth > 0) & (slot >= 0)
    return state.pp.at[rows, side, active, at].set(jnp.where(pays, jnp.maximum(0, old - extra), old))


# ---- attackedBy (P14, M12.R5, R8)

def read_record(state):
    return callers.AttackRecord(*(getattr(state, name) for name in RECORD_FIELDS))


def write_record(state, record):
    return state._replace(**dict(zip(RECORD_FIELDS, record)))


def record_hit(wire, state, side, move, *, landed, natural_immune, status_immune, own_types, pressure,
               bide_release):
    """gotAttacked for the executed `move` [B] of `side` [B] on the opposing active.

    `landed` [B]: it acted, hit, and passed Protect and every TryHit against a target that was alive. A Substitute hit, a
    failed status and a zero-damage hit are all landed. `natural_immune` stops a damaging move, `status_immune` the two
    status moves that keep the type check (effects.immune_type). Curse is aimed at the foe only for a Ghost user.

    W08 HOOK: a Future Sight or Doom Desire impact is the second write site. At the residual it must call
    callers.record_attack with source = the SETTER's party index, active or not; prev_* then keeps the turn's ordinary
    hit, which turn_start_trim promotes when the setter is no longer active."""
    rows = jnp.arange(move.shape[0])
    foe = 1 - side
    # Only the opposing release overrides Bide's self target. Charging turns keep the static exclusion.
    recorded = landed & (wire.records[move] | bide_release)
    recorded &= ~jnp.where(wire.damaging[move], natural_immune, status_immune)
    if pressure is not None:
        recorded &= ~pressure.curse[move] | jnp.any(own_types == pressure.ghost_type, axis=-1)
    return write_record(state, callers.record_attack(read_record(state), foe, state.active[rows, foe], move,
                                                     state.active[rows, side], recorded))


def depart(state, side, active, eligible):
    """Switch-out, drag and Baton Pass: the leaving mon's attackedBy empties; nothing is copied."""
    return write_record(state, callers.clear_record(read_record(state), side, active, eligible))


def faint_clear(state):
    """The faint's clearVolatile empties the fainted mon's own attackedBy."""
    alive = state.hp > 0
    record = read_record(state)
    return write_record(state, callers.AttackRecord(jnp.where(alive, record.move, 0), jnp.where(alive, record.source, -1),
        jnp.where(alive, record.prev_move, 0), jnp.where(alive, record.prev_source, -1)))


def turn_start(state, starts):
    """callers.turn_start_trim on the lanes where `starts` [B]: an actual turn start, never a replacement or a resume."""
    old = read_record(state)
    new = callers.turn_start_trim(old, state.active)
    return write_record(state, callers.AttackRecord(*(jnp.where(starts[:, None, None], n, o) for n, o in zip(new, old))))
