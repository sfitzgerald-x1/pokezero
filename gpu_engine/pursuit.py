"""Gen 3 singles Pursuit interception; not a generic early-move dispatcher.

Dark is always Special in Gen 3. Shared damage arithmetic and item/PP helpers
retain the selected interactions without running BeforeMove at all.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import items as held
from . import mechanics as m
from . import action_history as history
from . import pressure as pp_cost
from . import critical as crits
from . import secondary as secondaries
from . import combat as traits
from . import side_conditions as side_rules
from . import held_extra as held_rules


class PursuitTable(NamedTuple):
    pursuit: jax.Array


def from_metadata(metadata):
    return PursuitTable(jnp.asarray([name == "pursuit" for name in metadata["vocabulary"]["moves"]]))


def _effectiveness(state, side, move, table):
    rows = jnp.arange(state.hp.shape[0]); foe = 1-side
    target_types = state.types[rows,foe,state.active[:,foe]]
    typ = table.type[move]
    return (typ, table.type_num[typ,target_types[:,0]]*table.type_num[typ,target_types[:,1]],
            table.type_den[typ,target_types[:,0]]*table.type_den[typ,target_types[:,1]])


def wonder_guard_blocked(state, side, move, table):
    """[B] Fidelity tier D: the outgoing target's Wonder Guard blocks this Pursuit (combat.wonder_guard_blocks).
    Dark is super-effective on Shedinja, so only a Traced Wonder Guard on a non-Ghost, non-Psychic holder blocks."""
    if table.combat is None:
        return jnp.zeros(state.hp.shape[0], bool)
    rows = jnp.arange(state.hp.shape[0]); foe = 1-side
    typ, num, den = _effectiveness(state, side, move, table)
    return traits.wonder_guard_blocks(table.combat, state.ability[rows,foe,state.active[:,foe]], move, typ, num, den)


def intercept_critical(state, side, move, chance, table, *, crit_third):
    """[B] bool, Gen 3 batch W18 (WIRE-RULINGS W18 "Order"; condition 2): the interception's crit, computed ONCE from the
    pre-interception state with the full ratio (the pursuer's current item, current (transformed) species and Focus
    Energy; critical.attacker) and the outgoing target's armor. Hit 1 coordinates: draws[s][4] at ratios 1, 2, 3, 5;
    crit_third[s][0] at ratio 4 (`crit_third` is that [B] column). The transition passes this one value to intercept()
    and to both device consumers (set_posterior_strike, law_strike), so all three sites read the identical result."""
    if table.critical is None:
        return chance[:,4]==0
    rows = jnp.arange(state.hp.shape[0]); foe = 1-side
    target_ability = state.ability[rows,foe,state.active[rows,foe]]
    return crits.is_critical(table.critical,move,target_ability,chance[:,4],third=crit_third,
        **crits.attacker(state,side))


def intercept(state, side, slot, move, chance, table, *, eligible, contact_roll, sleep_roll=None, _reveal_masks=False,
              held_row=None, critical=None, crit_third=None):
    """Hit the outgoing target before switch clearing/entry, consuming one move.

    Caller snapshots beforeTurn registration (sleep/freeze/Truant exclude it), excludes
    forced replacements and retains the chosen switch after KO in Gen 3.
    Interception bypasses paralysis/confusion/flinch and their counters. Wider
    item events remain placeholders. Fidelity tier D: Wonder Guard's TryHit applies (useMove runs tryMoveHit) and
    the contact abilities fire as for any contact hit; sleep_roll is the attacker's effect[s][2] (Effect Spore; the
    transition always passes it, a direct caller without one reads 0). _reveal_masks: also return the contact
    abilities' public reveal masks (secondary.apply_contact) as a fourth value, (target's, pursuer's).
    Gen 3 batch W21 (WIRE-RULINGS I4.R4): held_row is the PURSUER's held_extra row [B,15]. The interception is hit 1 of
    its move, so the switching target's Focus Band reads column 6, and the pursuer's Shell Bell heals from the HP the
    target lost, after the contact event. Pursuit is not on King's Rock's list. No row, or a table without held_extra:
    neither item acts. The fourth value then gains (Focus Band activated, Shell Bell healed) as its last two masks.
    Gen 3 batch W18: `critical` is the resolved crit from intercept_critical on this same pre-interception state (the
    transition passes it). A direct caller may instead pass `crit_third` (the pursuer's crit_third[s][0] column) and the
    crit is computed here by the same function; with a critical table and neither, it is a TypeError (no shortcut).
    """
    rows = jnp.arange(state.hp.shape[0])
    foe = 1-side
    own, target = state.active[:,side],state.active[:,foe]
    get = lambda values,seat,active:values[rows,seat,active]
    hp = get(state.hp,foe,target)
    used = jnp.asarray(eligible) & table.pursuit.pursuit[move] & (get(state.hp,side,own)>0) & (hp>0)
    attack,defense = get(state.stats,side,own),get(state.stats,foe,target)
    attack_boosts,defense_boosts = get(state.boosts,side,own),get(state.boosts,foe,target)
    typ = table.type[move]
    own_types,target_types = get(state.types,side,own),get(state.types,foe,target)
    num = table.type_num[typ,target_types[:,0]]*table.type_num[typ,target_types[:,1]]
    den = table.type_den[typ,target_types[:,0]]*table.type_den[typ,target_types[:,1]]
    attack_num,attack_den = (1,1)
    if table.items is not None:
        # Gen 3 batch R4 amend: useMove's getDamage runs ModifySpA with Pursuit as the move, so the CURRENT holder's type
        # item applies (Black Glasses, data/mods/gen3/items.ts:48-57, move?.type === 'Dark'; the intercept is useMove,
        # data/mods/gen3/moves.ts:513-516). Only a Dark type item matches typ; every other item's fraction is unchanged.
        attack_num,attack_den = held.attack_modifier(table.items,get(state.item,side,own),
            get(state.species,side,own),False,move_type=typ)
    defense_num,defense_den = (1,1)
    if table.items is not None:
        # Gen 3 batch W22 (I6): the outgoing target's own pokemon.transformed. Dark is Special in Gen 3, so Metal
        # Powder (physical Defense only) never applies here; the flag is still the target's actual one.
        defense_num,defense_den = held.defense_modifier(table.items,get(state.item,foe,target),
            get(state.species,foe,target),False,transformed=state.transformed[rows,foe])
    if critical is None:
        if table.critical is not None and crit_third is None:
            raise TypeError("pursuit.intercept: pass critical= (intercept_critical) or crit_third= (W18 condition 2)")
        critical=intercept_critical(state,side,move,chance,table,crit_third=crit_third)
    # Gen 3 batch W04b: Light Screen on the outgoing target's side (data/mods/gen4/moves.ts:750-757, the Special test;
    # Dark is Special in Gen 3, data/mods/gen3/scripts.ts:5-13) halves the interception in ModifyDamagePhase1
    # (data/mods/gen3/scripts.ts:63-64); gen3_damage ignores it on a crit. Reflect never applies (physical=False).
    # The counters are the pre-switch ones: the interception runs before the switch, and switching keeps them anyway.
    counters = secondaries.side_counters(state)
    screen = False if counters is None else side_rules.screen_flag(counters,foe,physical=False)
    damage = m.gen3_damage(level=get(state.level,side,own),power=80,
        attack=attack[:,3],defense=defense[:,4],attack_stage=attack_boosts[:,2],
        defense_stage=defense_boosts[:,3],physical=False,critical=critical,screen=screen,
        attack_num=attack_num,attack_den=attack_den,
        defense_num=defense_num,defense_den=defense_den,
        stab=jnp.any(own_types==typ[:,None],axis=1),effectiveness_num=num,
        effectiveness_den=den,immune=(num==0)|wonder_guard_blocked(state,side,move,table),roll=85+chance[:,5])
    # beingCalledBack makes accuracy unconditional, but Substitute still caps
    # actual damage and prevents spill into the outgoing Pokemon's HP.
    sub = get(state.substitute_hp,foe,target)
    holds = held_row is not None and table.held_extra is not None
    band = jnp.zeros_like(used)
    if holds:
        # An immune or Wonder Guard-blocked interception reaches no Damage event, so it consumes no roll.
        band = held_rules.focus_band_event(table.held_extra,get(state.item,foe,target),hp,damage,
            held_rules.focus_band_roll(1,held_row),substitute_hit=sub>0,
            eligible=used & (num!=0) & ~wonder_guard_blocked(state,side,move,table)).activated
    dealt = jnp.where(used,jnp.minimum(held_rules.capacity(hp,substitute_hp=sub,substitute_hit=sub>0,focus_band=band),
        damage),0)
    after_hp = hp-jnp.where(sub>0,0,dealt)
    state = state._replace(hp=state.hp.at[rows,foe,target].set(after_hp),
        substitute_hp=state.substitute_hp.at[rows,foe,target].set(sub-jnp.where(sub>0,dealt,0)))
    reveals = (jnp.zeros_like(used), jnp.zeros_like(used))
    if table.secondary is not None:
        state,*reveals = secondaries.apply_contact(state,side,move,contact_roll,table.secondary,
            eligible=used & (dealt>0) & (sub==0),
            sleep_roll=jnp.zeros_like(contact_roll) if sleep_roll is None else sleep_roll,_reveal_masks=True,
            infatuation_table=table.infatuation)
    healed = jnp.zeros_like(used)
    if holds:
        # AfterMoveSecondarySelf inside useMove: after the contact event, with the pursuer's HP and item at that moment.
        bell = held_rules.shell_bell(table.held_extra,get(state.item,side,own),jnp.where(sub>0,0,dealt),
            get(state.hp,side,own),get(state.max_hp,side,own),eligible=used)
        state,healed = state._replace(hp=state.hp.at[rows,side,own].set(bell.hp)),bell.healed
    cost = 1
    if table.pressure is not None:
        cost = pp_cost.cost(table.pressure,move,own_types,get(state.ability,foe,target),hp)
    pp = state.pp[rows,side,own,slot]
    state = state._replace(pp=state.pp.at[rows,side,own,slot].set(jnp.where(used,jnp.maximum(0,pp-cost),pp)))
    # The interception's own explicit moveUsed (data/mods/gen3/moves.ts:515; X21): lastMove becomes Pursuit with no
    # ordinary runMove or AfterMove (the state.py last_move contract, Gen 3 batch W10). Written before the caller's faint
    # processing, so a Grudge on the fainting target reads Pursuit as the source's then-current lastMove (M08.R2).
    last=state.last_move[rows,side,own]
    state=state._replace(last_move=state.last_move.at[rows,side,own].set(jnp.where(used,move,last)))
    state=history.record_move(state,side,slot,eligible=used)
    # The inherited interception handler locks only after successful useMove.
    # Keep this explicit even though Dark has no type immunity in Gen 3.
    # W21: a Focus Band that activates at 1 HP leaves a hit of 0 damage, which is still a successful move.
    successful = used & ((dealt>0) | band)
    if table.items is not None:
        old_lock = get(state.choice_move,side,own)
        lock = successful & table.items.choice_band[get(state.item,side,own)] & (old_lock==0)
        state = state._replace(choice_move=state.choice_move.at[rows,side,own].set(
            jnp.where(lock,move,old_lock)))
    if _reveal_masks:
        return state,used,used & (after_hp==0),tuple(reveals) + ((band,healed) if holds else ())
    return state,used,used & (after_hp==0)
