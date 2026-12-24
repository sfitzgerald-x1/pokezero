"""Selected Gen 3 ability tables and entry effects; not full coverage.

The inherited Gen 4 runSwitch applies hazards before Ability Start. Ordinary
switches and their runSwitch callbacks resolve one at a time, not together.
Pursuit is dispatched by transition before entry. Direct Baton and phazing
reuse these selected entry/departure events; broader ability events are pending.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import weather
from . import mechanics as m
from . import transform as shift
from . import side_conditions as side_rules
from . import special_damage
from . import caller_wire
from .state import TRUANT, LOCK_SLOT_LEAVES, LOCK_MON_LEAVES
from .locked_moves import BIDE_SOURCE_NONE

# Gen 3 batch W04b: the four side-condition leaves, read BY NAME (side_conditions.STATE_FIELDS).
SIDE_LEAVES = tuple(side_rules.STATE_FIELDS[field] for field in side_rules.SideCounters._fields)


class EntryTable(NamedTuple):
    weather_ability: jax.Array
    intimidate: jax.Array
    natural_cure: jax.Array
    levitate: jax.Array
    attack_drop_immune: jax.Array
    swift_swim: jax.Array
    chlorophyll: jax.Array
    flying_type: jax.Array
    ground_type: jax.Array
    spikes_move: jax.Array
    speed_boost: jax.Array
    truant: jax.Array | None = None
    trace: jax.Array | None = None
    status_cure: jax.Array | None = None
    own_tempo: jax.Array | None = None
    pressure: jax.Array | None = None
    trace_copy: jax.Array | None = None
    spikes_type_count: jax.Array | None = None
    spikes_item_count: jax.Array | None = None
    spikes_boots_item: jax.Array | None = None
    shed_skin: jax.Array | None = None
    # Gen 3 batch W23 (A2; WIRE-RULINGS "W23: A2"): Rain Dish's 10/3 residual flag, APPENDED after Shed Skin's (every
    # earlier position unchanged). None (a legacy hand-built table) keeps every old trajectory.
    rain_dish: jax.Array | None = None


def from_metadata(metadata):
    vocab = metadata["vocabulary"]
    flag = lambda names: jnp.asarray([name in names for name in vocab["abilities"]])
    climates = {"drizzle":weather.RAIN,"drought":weather.SUN,"sandstream":weather.SAND}
    cures={"waterveil":{m.BRN},"magmaarmor":{m.FRZ},"limber":{m.PAR},
        "immunity":{m.PSN,m.TOX},"insomnia":{m.SLP},"vitalspirit":{m.SLP}}
    return EntryTable(jnp.asarray([climates.get(name,weather.NONE) for name in vocab["abilities"]]),
        flag({"intimidate"}),flag({"naturalcure"}),flag({"levitate"}),
        flag({"clearbody","whitesmoke","hypercutter"}),flag({"swiftswim"}),flag({"chlorophyll"}),
        jnp.asarray(vocab["types"].index("flying")),jnp.asarray(vocab["types"].index("ground")),
        jnp.asarray([name == "spikes" for name in vocab["moves"]]),flag({"speedboost"}),flag({"truant"}),
        flag({"trace"}),jnp.asarray([[status in cures.get(name,set()) for status in range(7)]
            for name in vocab["abilities"]]),flag({"owntempo"}),flag({"pressure"}),flag({"sturdy","naturalcure","oblivious"}),
        jnp.asarray(len(vocab['types']),jnp.int32),jnp.asarray(len(vocab.get('items',[])),jnp.int32),
        jnp.asarray(next((i for i,name in enumerate(vocab.get('items',[])) if name=='heavydutyboots'),0),jnp.int32),flag({'shedskin'}),
        rain_dish=flag({'raindish'}))


def speed_modifier(table,ability,effective_weather,speed):
    doubled = ((table.swift_swim[ability] & (effective_weather == weather.RAIN))
        | (table.chlorophyll[ability] & (effective_weather == weather.SUN)))
    return speed * jnp.where(doubled,2,1)


def depart(state,side,table,*,eligible,copy_table=None):
    """Selected outgoing cleanup shared by voluntary, Baton and drag switches.

    Baton copies its supported fields before calling this. This does not run
    BeforeSwitchOut/Pursuit, which does not apply to a drag or direct Baton.
    Gen 3 batch W26 (M13.R5): copy_table (MoveTable.copy) reverts the temporary Mimic copies AFTER the Transform revert
    below, and lastMoveUsed is cleared on every departure of a state with the leaves (transform.mimic_departure). A caller
    that passes no copy_table (phazing.drag) gets its Mimic revert from transition right after the call.
    """
    # The departing mon's own infatuation ends with its volatiles (and its recorded source, below). An infatuation whose
    # SOURCE departs is not ended here: the attract condition's onUpdate ends it at the next Update that runs
    # (infatuation.update), which a Spikes KO of the entrant inside switchIn defers past the replacement request.
    rows=jnp.arange(state.hp.shape[0]);active=state.active[rows,side]
    hp=state.hp[rows,side,active];status=state.status[rows,side,active]
    cure=hp<=0
    if table is not None:
        cure |= table.natural_cure[state.ability[rows,side,active]]
    # Transform: switchOut's SwitchOut event (a copied Natural Cure, read above) precedes clearVolatile, whose revert
    # restores the base stats, moves, PP and Hidden Power (ability and types are restored below, as for every departure).
    # Showdown's truantTurn is a Pokemon field (sim/pokemon.ts:257,478 at f76228a1; :278,498 at 24c80eef) that
    # clearVolatile (sim/pokemon.ts:1509-1561 at f76228a1; :1530-1583 at 24c80eef) and switchIn outgoing cleanup
    # (sim/battle-actions.ts:103-134 at f76228a1; :120-154 at 24c80eef) never reset for any Pokemon: only a Truant
    # holder's onSwitchIn and residual write it (data/mods/gen3/abilities.ts:197-213 at f76228a1; :244-265 at
    # 24c80eef). Leave truant_loaf untouched on departure; volatile (including TRUANT / volatiles['truant']) is
    # zeroed below as clearVolatile's this.volatiles = {}.
    if hasattr(state,'transformed'):
        state,_=shift.revert(state,side,eligible)
    # Gen 3 batch W26 (M13.R5): Transform is reverted FIRST (above), then the Mimic copies and lastMoveUsed. States without
    # the W26 leaves (request fixtures) skip it, like the other fixture-guarded leaves in this function.
    if hasattr(state,'mimic_restore'):
        state=shift.mimic_departure(state,side,active,eligible,copy_table)
    # Departure consumers see the current ability first (including a copied
    # Natural Cure). Restore the immutable constructor ability afterwards.
    state=state._replace(ability=state.ability.at[rows,side,active].set(jnp.where(
        eligible,state.base_ability[rows,side,active],state.ability[rows,side,active])))
    # clearVolatile -> setSpecies(baseSpecies) restores the original types on
    # every actual departure, including direct Baton and forced displacement.
    state=state._replace(types=state.types.at[rows,side,active].set(jnp.where(
        eligible[:,None],state.base_types[rows,side,active],state.types[rows,side,active])))
    counter=state.status_counter[rows,side,active]
    skipped=state.sleep_skipped[rows,side,active]
    refunded=counter+skipped
    refunded=jnp.where(state.rest_origin[rows,side,active],jnp.minimum(3,refunded),refunded)
    # Showdown 24c80eef data/mods/gen3/conditions.ts:20-23 (commit 437926906): slp moved
    # skippedTime refund from onSwitchIn to onSwitchOut (living non-cured departure).
    next_counter=jnp.where(cure,0,jnp.where(status==m.SLP,refunded,counter))
    state=state._replace(status=state.status.at[rows,side,active].set(
        jnp.where(eligible & cure,m.NONE,status)),
        status_counter=state.status_counter.at[rows,side,active].set(
            jnp.where(eligible,next_counter,counter)),
        sleep_skipped=state.sleep_skipped.at[rows,side,active].set(jnp.where(
            eligible,0,skipped)),
        rest_origin=state.rest_origin.at[rows,side,active].set(jnp.where(
            eligible & (cure | (status!=m.SLP)),False,state.rest_origin[rows,side,active])))
    for name in ("boosts","volatile","confusion_counter","protect_counter","substitute_hp","choice_move",
                 "last_move","encore_move","encore_counter","charge_move","charge_counter"):
        value=getattr(state,name);old=value[rows,side,active]
        gate=eligible[:,None] if old.ndim==2 else eligible
        state=state._replace(**{name:value.at[rows,side,active].set(jnp.where(gate,0,old))})
    if hasattr(state,'attract_source'):
        state=state._replace(attract_source=state.attract_source.at[rows,side,active].set(
            jnp.where(eligible,-1,state.attract_source[rows,side,active])))
    # Gen 3 batch W10 (WIRE-RULINGS M08.R4, X8): switchOut's clearVolatile ends taunt and disable (their leaves zero; the
    # torment / imprison / grudge bits went with `volatile` above). A departing holder of a live Disable loses its derived
    # disabled slots too (state.py P11); slots that no Disable produced are left as they are. States without the leaves
    # (fixtures that predate W10) skip it.
    if hasattr(state,'disable_move'):
        live_disable=eligible & (state.disable_move[rows,side,active]>0)
        state=state._replace(disabled=state.disabled.at[rows,side,active].set(jnp.where(live_disable[:,None],False,
            state.disabled[rows,side,active])))
        for name in ('taunt_counter','disable_counter','disable_move'):
            value=getattr(state,name)
            state=state._replace(**{name:value.at[rows,side,active].set(jnp.where(eligible,0,value[rows,side,active]))})
    # Fidelity M1: switchOut's clearVolatile also ends mustrecharge (a drag included; a recharging
    # mon cannot switch or Baton Pass itself). States without the leaf (fixtures) skip it.
    if hasattr(state,'recharge_counter'):
        state=state._replace(recharge_counter=state.recharge_counter.at[rows,side,active].set(
            jnp.where(eligible,0,state.recharge_counter[rows,side,active])))
    # Gen 3 batch W12 (M11b.R2): switchIn sets the entrant's activeMoveActions to 0 (sim/battle-actions.ts:158) in the same
    # call as this outgoing cleanup, for EVERY entrant (voluntary, Baton, faint replacement, drag): the count is kept by
    # active position, so zeroing it with the departure is the switch-in reset. A Baton Pass never copies it (baton.py
    # copies before this call and does not name it). States without the leaf (fixtures) skip it.
    if hasattr(state,'active_move_actions'):
        state=state._replace(active_move_actions=state.active_move_actions.at[rows,side].set(
            jnp.where(eligible,0,state.active_move_actions[rows,side])))
    # Fidelity M2: and perishsong, yawn and the departing mon's own partiallytrapped (a Baton target got its copies
    # first). A departing trapper leaves its target's trap to that target's next residual tick, which releases it
    # silently (data/mods/gen5/conditions.ts:14-20). States without the leaves (fixtures) skip it.
    if hasattr(state,'perish_counter'):
        state=state._replace(**{name:getattr(state,name).at[rows,side,active].set(jnp.where(eligible,
            -1 if name=='partial_trap_source' else 0,getattr(state,name)[rows,side,active]))
            for name in ('perish_counter','yawn_counter','partial_trap_counter','partial_trap_source')})
    # Gen 3 batch W16 (M09d.R3): and stockpile (onEnd layers 0, data/mods/gen3/moves.ts:605-608). Baton Pass never copies
    # it (noCopy, :595; baton.copy_to_recipient copies named leaves only), so a Baton recipient arrives with its own 0.
    # No draw. States without the leaf (fixtures, pre-W16 layouts) skip it.
    if hasattr(state,'stockpile_layers'):
        state=state._replace(stockpile_layers=state.stockpile_layers.at[rows,side,active].set(
            jnp.where(eligible,0,state.stockpile_layers[rows,side,active])))
    # Gen 3 batch W06 (WIRE-RULINGS M03.R10): and every lock volatile (lockedmove, rollout, iceball, uproar, bide) with its
    # payload and stamp, the mon's lock clock, Bide's totalDamage and source (-1), and the external charge / recharge
    # stamps (their payloads are zeroed above). defensecurl goes with the volatile mask above. A Baton target got its
    # copies first (baton.copy_to_recipient). States without the leaves (fixtures) skip it.
    if hasattr(state,'locked_move'):
        for name in LOCK_SLOT_LEAVES+LOCK_MON_LEAVES:
            value=getattr(state,name);old=value[rows,side,active]
            gate=eligible[:,None] if old.ndim==2 else eligible
            state=state._replace(**{name:value.at[rows,side,active].set(jnp.where(gate,
                BIDE_SOURCE_NONE if name=='bide_source' else 0,old))})
    # Gen 3 batch W11 (WIRE-RULINGS M09a.R3, X8): clearVolatile ends the departing holder's lockon with the rest of its
    # mask (zeroed above), so its two leaves reset too (markers.depart_clear: counter 0, target -1). A Baton recipient
    # received its copy BEFORE this call (baton.copy_to_recipient), so the copy survives. A lock whose TARGET departs is
    # not ended: the holder keeps it, and it covers only that same party identity if it returns (data/moves.ts:10421-10426
    # compare Pokemon objects). Every BattleState carries both leaves (state.py): no fallback.
    from . import markers
    counter,target=markers.depart_clear(state.lock_on_counter,state.lock_on_target,side,active,eligible=eligible)
    state=state._replace(lock_on_counter=counter,lock_on_target=target)
    # Gen 3 batch W17 (M11d): clearVolatile also ends furycutter (a Baton target got its copy first). party_order does not
    # change here: only an installation moves a member.
    if hasattr(state,'fury_cutter_mult'):
        cleared=special_damage.fury_cutter_clear(state.fury_cutter_mult[rows,side,active],
            state.fury_cutter_turns[rows,side,active],eligible=eligible)
        state=state._replace(fury_cutter_mult=state.fury_cutter_mult.at[rows,side,active].set(cleared.multiplier),
            fury_cutter_turns=state.fury_cutter_turns.at[rows,side,active].set(cleared.turns))
    # Gen 3 batch W25 (P14, M12.R8): clearVolatile empties attackedBy at every departure; Baton Pass copies none of it.
    if hasattr(state,'prev_attacker'):
        state=caller_wire.depart(state,side,active,eligible)
    # Remove both ends of linked move traps. A direct Baton remaps/copies its
    # links to the recipient BEFORE departure, so those transferred links stay.
    own=state.trap_source[rows,side,active]
    state=state._replace(trap_source=state.trap_source.at[rows,side,active].set(
        jnp.where(eligible,-1,own)))
    foe=1-side;linked=state.trap_source[rows,foe]
    return state._replace(trap_source=state.trap_source.at[rows,foe].set(
        jnp.where(eligible[:,None] & (linked==active[:,None]),-1,linked)))


def entry_hazards(state,side,table,*,eligible,hazards=True,_weather_trace=None):
    """Gen 3 per-entrant EntryHazard (sim/battle-actions.ts:197, data/mods/gen4/moves.ts:1270-1274)."""
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows,side]
    hp = state.hp[rows,side,active]
    ability = state.ability[rows,side,active]
    grounded = (~jnp.any(state.types[rows,side,active] == table.flying_type,axis=-1)
        & ~table.levitate[ability])
    layers = jnp.clip(state.spikes[rows,side],0,3)
    if _weather_trace is not None:
        from . import engine_entry_spikes_callbacks as entry_spikes_callbacks
        # Dispatch precedes grounded/Levitate blocking. An absent numerical HP
        # change cannot silently prove no original source output/hook ran.
        _weather_trace,_entry_spikes_pending=entry_spikes_callbacks.begin(_weather_trace,state,side,layers,table,
            requested=eligible & (hp>0) & (layers>0) & jnp.asarray(hazards))
    numerator = jnp.array([0,3,4,6],jnp.int32)[layers]
    amount = jnp.maximum(1,state.max_hp[rows,side,active]*numerator//24)
    hit = eligible & (hp > 0) & grounded & (layers > 0) & hazards
    next_hp = jnp.where(hit,jnp.maximum(0,hp-amount),hp)
    knocked_out = hit & (next_hp == 0)
    state = state._replace(hp=state.hp.at[rows,side,active].set(next_hp))
    if _weather_trace is not None:
        _weather_trace=entry_spikes_callbacks.finish(_weather_trace,_entry_spikes_pending,state.hp[rows,side,active])
        return state,knocked_out,_weather_trace
    return state,knocked_out


def after_entry_hazard(state,side,table,*,eligible,_weather_trace=None):
    """Gen 3 per-entrant AfterEntryHazard weather abilities (sim/battle-actions.ts:202-205,
    data/mods/gen3/abilities.ts:28-43,208-215); also invoked at Turn 0 SwitchIn priority 3."""
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows,side]
    hp = state.hp[rows,side,active]
    ability = state.ability[rows,side,active]
    starts = eligible & (hp > 0)
    requested = table.weather_ability[ability]
    change = (starts & (requested != weather.NONE)
        & ((state.weather != requested) | (state.weather_counter > 0)))
    if _weather_trace is not None:
        from . import engine_weather_callbacks as callbacks
        old_weather,old_counter=state.weather,state.weather_counter
        _weather_trace=callbacks.unattributed_ability(_weather_trace,
            eligible=starts & (requested != weather.NONE) & (ability!=state.base_ability[rows,side,active]))
    state = state._replace(weather=jnp.where(change,requested,state.weather),
        weather_counter=jnp.where(change,0,state.weather_counter))
    if _weather_trace is not None:
        _weather_trace=callbacks.entry_weather(_weather_trace,side,active,old_weather,state.weather,
            old_counter,state.weather_counter,eligible=change)
        return state,_weather_trace
    return state


def run_switch_pressure(state,side,table,*,eligible,_weather_trace=None):
    """Gen 3 SwitchIn priority 3: Pressure (data/mods/gen4/abilities.ts:376) and pre-Trace ability witness."""
    if _weather_trace is None:
        return state
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows,side]
    ability = state.ability[rows,side,active]
    starts = eligible & (state.hp[rows,side,active] > 0)
    from . import engine_weather_callbacks as callbacks
    _weather_trace=callbacks.unattributed_ability(_weather_trace,
        eligible=starts & (ability!=state.base_ability[rows,side,active]))
    if table.pressure is not None:
        from . import engine_pressure_callbacks as pressure_callbacks
        # Effective Gen3 onStart is owner-only addSplit. Use the actual
        # pre-Trace Start ability, after hazards, never a copy.
        _weather_trace=pressure_callbacks.entry_pressure(_weather_trace,side,active,ability,
            eligible=starts & table.pressure[ability])
    return state,_weather_trace


def mist_blocks_intimidate(state,target_side,stages,requested):
    """[B] bool: Mist on `target_side` deletes Intimidate's Attack -1 (W04b).

    Intimidate's boost({atk: -1}, target, holder, null, true) takes the ability as its effect (sim/battle.ts:2058-2062,
    :917), so the source is the Intimidate holder, never the target. boost() caps first (sim/battle.ts:2066-2068) and
    the target's Clear Body / White Smoke / Hyper Cutter run before the side's Mist at ordinary speed
    (docs/gen3/WIRE-RULINGS.md M05.R1, M09b.R2): `requested` [B] is the drop the ability guard and Substitute left,
    `stages` [B,7] the target's current stages. Mist (data/moves.ts:12093-12107; Gen 3 inherits the gen4 entry, which
    changes only its residual order, data/mods/gen4/moves.ts:934-941) prints -activate|TARGET|move: Mist (an ability
    has no secondaries). False where Attack is already -6 (capped to 0). A state carrying none of the four side leaves
    (the declared legacy layout) has no Mist; one carrying some but not all is refused."""
    requested=jnp.asarray(requested,bool)
    present=[hasattr(state,leaf) for leaf in SIDE_LEAVES]
    if not any(present):
        return jnp.zeros_like(requested)
    if not all(present):
        missing=[leaf for leaf,have in zip(SIDE_LEAVES,present) if not have]
        raise ValueError(f'partial Gen 3 side-condition layout: {missing} absent (all four leaves or none)')
    delta=jnp.zeros_like(stages).at[:,0].set(jnp.where(requested,-1,0))
    return side_rules.mist_gate(side_rules.from_state(state),target_side,delta,target_stages=stages,
        other_mon=jnp.ones_like(requested),effect_kind=side_rules.EFFECT_ABILITY).activated


def run_switch_intimidate(state,side,table,*,eligible,_weather_trace=None):
    """Gen 3 SwitchIn priority 2: Intimidate (data/mods/gen3/abilities.ts:98-124), before Trace and White Herb."""
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows,side]
    foe = 1-side
    foe_active = state.active[rows,foe]
    ability = state.ability[rows,side,active]
    starts = eligible & (state.hp[rows,side,active] > 0)
    foe_hp = state.hp[rows,foe,foe_active]
    if _weather_trace is not None:
        from . import engine_execution_completeness as execution_accounting
        from . import engine_intimidate_callbacks as intimidate_callbacks
        _intimidate_requested=starts & table.intimidate[ability]
        _intimidate_target_ability=state.ability[rows,foe,foe_active]
        _intimidate_substitute=state.substitute_hp[rows,foe,foe_active]
        _intimidate_initial=(intimidate_callbacks._constructor(_weather_trace)&(foe_hp>0)
            &(_intimidate_substitute==0)&~table.attack_drop_immune[_intimidate_target_ability]
            &(state.boosts[rows,foe,foe_active,0]==0))
        _weather_trace,_intimidate_ordinary_ticket=execution_accounting.open_attempt(_weather_trace,
            execution_accounting.Site.INTIMIDATE_ATTEMPT,side,
            active=_intimidate_requested&~_intimidate_initial)
        _weather_trace,_intimidate_ticket=execution_accounting.open_attempt(_weather_trace,
            execution_accounting.Site.INTIMIDATE_INITIAL,side,
            active=_intimidate_requested&_intimidate_initial)
    blocked = ((state.substitute_hp[rows,foe,foe_active] > 0)
        | table.attack_drop_immune[state.ability[rows,foe,foe_active]])
    drops = starts & table.intimidate[ability] & (foe_hp > 0) & ~blocked
    # W04b: Mist on the target's side, after the ability guard and Substitute (their precedence is kept: `drops`
    # already excludes them). Intimidate's own activation (-ability ... boost, `starts & table.intimidate[ability]`)
    # is unchanged.
    _mist = mist_blocks_intimidate(state,foe,state.boosts[rows,foe,foe_active],drops)
    drops = drops & ~_mist
    old = state.boosts[rows,foe,foe_active,0]
    boosts = state.boosts.at[rows,foe,foe_active,0].set(jnp.where(drops,jnp.maximum(-6,old-1),old))
    state = state._replace(boosts=boosts)
    if _weather_trace is not None:
        from . import engine_status_callbacks as status_callbacks
        # W04b: -activate|TARGET|move: Mist has no owned event: fail closed on the lanes Mist protected.
        _weather_trace=status_callbacks.unknown(_weather_trace,_mist)
        _weather_trace=intimidate_callbacks.record_device(_weather_trace,_intimidate_ticket,side,active,foe_active,
            intimidate_callbacks.Write(ability,_intimidate_target_ability,foe_hp,_intimidate_substitute,
                old,boosts[rows,foe,foe_active,0]),table,requested=_intimidate_requested&_intimidate_initial)
        _weather_trace=intimidate_callbacks.record_ordinary_device(_weather_trace,_intimidate_ordinary_ticket,side,active,foe_active,
            intimidate_callbacks.Write(ability,_intimidate_target_ability,foe_hp,_intimidate_substitute,
                old,boosts[rows,foe,foe_active,0]),table,requested=_intimidate_requested&~_intimidate_initial)
        return state,_weather_trace
    return state


def run_switch_trace(state,side,table,*,eligible,_weather_trace=None):
    """Gen 3 SwitchIn priority 1: Trace (data/mods/gen3/abilities.ts:232-243), after Intimidate, before items."""
    if table.trace is None:
        return (state,_weather_trace) if _weather_trace is not None else state
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows,side]
    foe = 1-side
    foe_active = state.active[rows,foe]
    ability = state.ability[rows,side,active]
    starts = eligible & (state.hp[rows,side,active] > 0)
    foe_hp = state.hp[rows,foe,foe_active]
    copied = starts & table.trace[ability] & (foe_hp > 0)
    if _weather_trace is not None:
        from . import engine_execution_completeness as execution_accounting
        from . import engine_trace_callbacks as trace_callbacks
        _trace_foe_ability=state.ability[rows,foe,foe_active]
        _weather_trace,_trace_ticket=execution_accounting.open_attempt(_weather_trace,
            execution_accounting.Site.TRACE_COPY,side,active=copied)
    state = state._replace(ability=state.ability.at[rows,side,active].set(jnp.where(
        copied,state.ability[rows,foe,foe_active],ability)))
    if _weather_trace is not None:
        _weather_trace=trace_callbacks.entry_trace(_weather_trace,side,active,foe_active,
            ability,state.ability[rows,side,active],_trace_foe_ability,table,eligible=copied)
        _weather_trace=execution_accounting.capture_trace_copy(_weather_trace,_trace_ticket,requested=copied)
        return state,_weather_trace
    return state


def run_switch_truant(state,side,table,*,eligible,startup=False):
    """Gen 3 SwitchIn Truant clock (data/mods/gen3/abilities.ts:247-255 at 24c80eef), reading pre-Trace ability
    (fieldEvent('SwitchIn') collects handlers before Trace runs, so copying Truant never triggers onSwitchIn).
    Writes both pokemon.truantTurn (truant_loaf) and volatiles['truant'] (state.volatile bit TRUANT)."""
    if table.truant is None:
        return state
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows,side]
    ability = state.ability[rows,side,active]
    starts = eligible & (state.hp[rows,side,active] > 0)
    old_clock = state.truant_loaf[rows,side,active]
    old_vol = state.volatile[rows,side,active]
    # Gen3 onSwitchIn: turn0 starts ACT; every later entry starts LOAF.
    # Only a Truant holder's onSwitchIn writes the clock and truant volatile; a non-holder keeps its own.
    writes = eligible & table.truant[ability]
    clock = starts & ~jnp.asarray(startup)
    next_vol = jnp.where(clock, old_vol | jnp.uint32(TRUANT), old_vol & jnp.uint32(~TRUANT & 0xffffffff))
    return state._replace(
        truant_loaf=state.truant_loaf.at[rows,side,active].set(jnp.where(writes, clock, old_clock)),
        volatile=state.volatile.at[rows,side,active].set(jnp.where(writes, next_vol, old_vol)))


def run_switch_post(state,side,table,*,eligible,startup=False):
    """Gen 3 SwitchIn priority 0 status SwitchIn (tox stage reset)."""
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows,side]
    starts = eligible & (state.hp[rows,side,active] > 0)
    return switch_in_status(state,side,eligible=starts)


def run_switch_cures(state,side,table,*,eligible,_weather_trace=None):
    """Post-SwitchIn Update cures (status-curing abilities and Own Tempo, reading post-Trace current ability)."""
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows,side]
    starts = eligible & (state.hp[rows,side,active] > 0)
    current = state.ability[rows,side,active]
    status = state.status[rows,side,active]
    if table.status_cure is not None:
        cure = starts & table.status_cure[current,status]
        state = state._replace(status=state.status.at[rows,side,active].set(jnp.where(cure,m.NONE,status)),
            status_counter=state.status_counter.at[rows,side,active].set(jnp.where(
                cure,0,state.status_counter[rows,side,active])),
            sleep_skipped=state.sleep_skipped.at[rows,side,active].set(jnp.where(
                cure,0,state.sleep_skipped[rows,side,active])),
            rest_origin=state.rest_origin.at[rows,side,active].set(jnp.where(
                cure,False,state.rest_origin[rows,side,active])))
    if table.own_tempo is not None:
        if _weather_trace is not None:
            from . import engine_kernel_frame_risk as kernel_risks
            _weather_trace=kernel_risks.branch_on_tape(_weather_trace,kernel_risks.Branch.ENTRY_CONFUSION_CURE,
                starts & table.own_tempo[current] & (state.confusion_counter[rows,side,active]!=0),active=eligible)
        state = state._replace(confusion_counter=state.confusion_counter.at[rows,side,active].set(jnp.where(
            starts & table.own_tempo[current],0,state.confusion_counter[rows,side,active])))
    if _weather_trace is not None:
        return state,_weather_trace
    return state


def enter(state,side,table,*,eligible,hazards=True,startup=False,_weather_trace=None):
    """Single-entrant entry (dragIn and direct unit callers): EntryHazard -> AfterEntryHazard -> runSwitch."""
    if _weather_trace is not None:
        state,knocked_out,_weather_trace = entry_hazards(state,side,table,eligible=eligible,hazards=hazards,_weather_trace=_weather_trace)
        starts = eligible & ~knocked_out
        state,_weather_trace = after_entry_hazard(state,side,table,eligible=starts,_weather_trace=_weather_trace)
        state,_weather_trace = run_switch_pressure(state,side,table,eligible=starts,_weather_trace=_weather_trace)
        state = run_switch_truant(state,side,table,eligible=eligible,startup=startup)
        state,_weather_trace = run_switch_intimidate(state,side,table,eligible=starts,_weather_trace=_weather_trace)
        state,_weather_trace = run_switch_trace(state,side,table,eligible=starts,_weather_trace=_weather_trace)
        state = run_switch_post(state,side,table,eligible=starts,startup=startup)
        state,_weather_trace = run_switch_cures(state,side,table,eligible=starts,_weather_trace=_weather_trace)
        return state,knocked_out,_weather_trace
    state,knocked_out = entry_hazards(state,side,table,eligible=eligible,hazards=hazards)
    starts = eligible & ~knocked_out
    state = after_entry_hazard(state,side,table,eligible=starts)
    state = run_switch_truant(state,side,table,eligible=eligible,startup=startup)
    state = run_switch_intimidate(state,side,table,eligible=starts)
    state = run_switch_trace(state,side,table,eligible=starts)
    state = run_switch_post(state,side,table,eligible=starts,startup=startup)
    state = run_switch_cures(state,side,table,eligible=starts)
    return state,knocked_out


def switch_in_status(state,side,*,eligible):
    """Gen3 status SwitchIn after hazards, before Ability Start."""
    rows=jnp.arange(state.hp.shape[0]);active=state.active[rows,side]
    skipped=state.sleep_skipped[rows,side,active]
    status=state.status[rows,side,active]
    counter=state.status_counter[rows,side,active]
    refunded=counter+skipped
    refunded=jnp.where(state.rest_origin[rows,side,active],jnp.minimum(3,refunded),refunded)
    # A forced entrant can be installed without running this callback when
    # the other entrant faints to Spikes. Its retained Toxic stage then ticks.
    updated=jnp.where(status==m.TOX,0,jnp.where(status==m.SLP,refunded,counter))
    return state._replace(status_counter=state.status_counter.at[rows,side,active].set(
        jnp.where(eligible,updated,counter)),
        sleep_skipped=state.sleep_skipped.at[rows,side,active].set(jnp.where(eligible,0,skipped)))
