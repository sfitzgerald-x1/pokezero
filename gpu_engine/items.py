"""Explicit Gen 3 held-item subset for the isolated transition.

No broader item/ability fidelity claim. IDs come from the real pool vocabulary.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import mechanics as m
from . import berries
from . import item_transfer


class ItemTable(NamedTuple):
    leftovers: jax.Array
    lum: jax.Array
    choice_band: jax.Array
    thick_club: jax.Array
    light_ball: jax.Array
    club_species: jax.Array
    ball_species: jax.Array
    soul_dew: jax.Array
    dew_species: jax.Array
    pinch_stat: jax.Array
    # Fidelity patch A2 (appended): Knock Off removes the target's item; Sticky Hold blocks it.
    knock_off: jax.Array       # [M], gen4 moves.ts knockoff onAfterHit (inherited by Gen 3)
    sticky_hold: jax.Array     # [A], gen4 abilities.ts stickyhold onTakeItem
    # Fidelity patch M1 (appended): Trick swaps the actives' items (data/moves.ts trick, Gen 3 = base).
    trick: jax.Array           # [M]
    # Fidelity WH (appended): White Herb (data/items.ts whiteherb; no gen3/gen4/gen5-8 override, so Gen 3 is the base item).
    white_herb: jax.Array      # [I]
    # Damage modifiers (appended): Gen 3's 1.1x type items in the pool, Silk Scarf and Twisted Spoon (see attack_modifier).
    type_boost: jax.Array      # [I], the type index the item boosts (0: none)
    # Gen 3 batch R4 (appended): the type item's own chainModify factor in Q12, and the Clamperl items.
    boost_q12: jax.Array       # [I] int32, trunc(factor*4096) of the type item (TYPE_BOOST_Q12; 0: no type item)
    deep_sea_tooth: jax.Array  # [I], data/mods/gen4/items.ts:110-117 (Gen 3 inherits it): Clamperl SpA x2
    deep_sea_scale: jax.Array  # [I], data/mods/gen4/items.ts:102-109 (Gen 3 inherits it): Clamperl SpD x2
    sea_species: jax.Array     # [S], Clamperl (both items test pokemon.species.name === 'Clamperl')
    # Gen 3 batch W19 (appended; berries.i2_columns, WIRE-RULINGS "W19: I2"): the residual 10/4 I2 berries and the nature
    # minus table checked against the `natures` vocabulary at build. berries.consume_i2_berry reads them by name.
    i2_heal: jax.Array         # [I] int32, Oran 10 / Sitrus 30, else 0
    i2_flavour: jax.Array      # [I] int32, flavour berry minus-stat code 1..5 (berries.MINUS_STAT_CODE), else 0
    nature_minus: jax.Array    # [N] int32, each nature id's minus-stat code; 0 neutral and for id 0 (no record)
    # Gen 3 batch W22 (I6, appended): Metal Powder, data/items.ts:3996-4012 (no Gen 3-8 override changes its handler).
    metal_powder: jax.Array    # [I], onModifyDefPriority 2, onModifyDef chainModify(2)
    ditto_species: jax.Array   # [S], Ditto (the handler tests pokemon.species.name === 'Ditto' && !pokemon.transformed)
    # Gen 3 batch W24 (appended; WIRE-RULINGS M10; docs/gen3/g09_item_state.md sections 4-5): the M10 rows and the Mail
    # column, taken from item_transfer.from_metadata, so items.ItemTable carries every field item_transfer's take /
    # trick_swap / recycle read (with the existing `trick` and `sticky_hold` above): one table, no second allocation.
    thief: jax.Array           # [M] bool, Thief (data/moves.ts:19309-19337; data/mods/gen5/moves.ts:926-930)
    covet: jax.Array           # [M] bool, Covet (data/moves.ts:3102-3131; Gen 3 flags data/mods/gen3/moves.ts:184-187)
    recycle: jax.Array         # [M] bool, Recycle (data/moves.ts:14826-14846; data/mods/gen4/moves.ts:1122-1125)
    mail_allows: jax.Array     # [M] bool, the moves Mail's onTakeItem lets through: Knock Off, Thief, Covet
    mail: jax.Array            # [I] bool, Mail (data/items.ts:3763-3773; legal by data/mods/gen5/items.ts:263-266)
    consumed: jax.Array        # [I] bool, item_transfer.CONSUMED_ITEMS: an item some handler eats or uses (provenance only)


# data/mods/gen3/items.ts (f76228a1) moves the type items from BasePower to the attack stat; the Gen 3 category follows
# the move's type, so the one hook (onModifyAtk for Normal, onModifySpA for the special types) is the move's category.
# getItem (data/random-battles/gen3/teams.ts) assigns only these two: Linoone's Silk Scarf, Unown's Twisted Spoon.
TYPE_BOOST_ITEMS = {"silkscarf": "normal", "twistedspoon": "psychic",
    # Gen 3 batch R4: type boosters (data/mods/gen3/items.ts at the pinned 24c80eef; each entry clears the base
    # onBasePower and returns chainModify(1.1) from onModifyAtk (physical types) or onModifySpA (special types) when
    # move?.type is the named type).
    "blackbelt": "fighting",      # data/mods/gen3/items.ts:38-47, onModifyAtk, 'Fighting'
    "blackglasses": "dark",       # data/mods/gen3/items.ts:48-57, onModifySpA, 'Dark'
    "charcoal": "fire",           # data/mods/gen3/items.ts:58-67, onModifySpA, 'Fire'
    "dragonfang": "dragon",       # data/mods/gen3/items.ts:68-77, onModifySpA, 'Dragon'
    "hardstone": "rock",          # data/mods/gen3/items.ts:113-122, onModifyAtk, 'Rock'
    "magnet": "electric",         # data/mods/gen3/items.ts:204-213, onModifySpA, 'Electric'
    "metalcoat": "steel",         # data/mods/gen3/items.ts:225-234, onModifyAtk, 'Steel'
    "miracleseed": "grass",       # data/mods/gen3/items.ts:235-244, onModifySpA, 'Grass'
    "mysticwater": "water",       # data/mods/gen3/items.ts:249-258, onModifySpA, 'Water'
    "nevermeltice": "ice",        # data/mods/gen3/items.ts:259-268, onModifySpA, 'Ice'
    "poisonbarb": "poison",       # data/mods/gen3/items.ts:291-300, onModifyAtk, 'Poison'
    "sharpbeak": "flying",        # data/mods/gen3/items.ts:328-337, onModifyAtk, 'Flying'
    "silverpowder": "bug",        # data/mods/gen3/items.ts:348-357, onModifyAtk, 'Bug'
    "softsand": "ground",         # data/mods/gen3/items.ts:372-381, onModifyAtk, 'Ground'
    "spelltag": "ghost",          # data/mods/gen3/items.ts:382-391, onModifyAtk, 'Ghost'
    # Gen 3 batch R4: Sea Incense, data/mods/gen3/items.ts:318-327, onModifySpA, 'Water', chainModify(1.05).
    "seaincense": "water",
}
# Gen 3 batch R4: chainModify(f) truncates f*4096 (sim/battle.ts:2354-2363, nextMod = trunc(numerator*4096/denominator)).
# 1.1*4096 = 4505.6 -> 4505 (every type item above but Sea Incense); 1.05*4096 = 4300.8 -> 4300 (Sea Incense).
TYPE_BOOST_Q12 = {"seaincense": 4300}
TYPE_BOOST_DEFAULT_Q12 = 4505
# Gen 3 batch R4: pinch berries, the stage each one's onEat raises by 1 (stage order atk def spa spd spe acc eva).
# Liechi/Petaya/Salac as before; Apicot data/mods/gen3/items.ts:13-23 (residual 10/4, hp <= maxhp/4) with the base
# onEat this.boost({spd: 1}) at data/items.ts:276-278; Ganlon data/mods/gen3/items.ts:102-112 with the base onEat
# this.boost({def: 1}) at data/items.ts:2412-2414.
PINCH_STAGES = {"liechiberry": 0, "petayaberry": 2, "salacberry": 4,
    "apicotberry": 3,
    "ganlonberry": 1,
}


def from_metadata(metadata):
    vocab = metadata["vocabulary"]
    flag = lambda key,names: jnp.asarray([name in names for name in vocab[key]])
    return ItemTable(flag("items",{"leftovers"}),flag("items",{"lumberry"}),
        flag("items",{"choiceband"}),flag("items",{"thickclub"}),flag("items",{"lightball"}),
        flag("species",{"cubone","marowak"}),flag("species",{"pikachu"}),
        flag("items",{"souldew"}),flag("species",{"latias","latios"}),
        jnp.asarray([PINCH_STAGES.get(name,-1) for name in vocab["items"]]),
        jnp.asarray([name=="knockoff" for name in vocab.get("moves",["_none"])]),
        jnp.asarray([name=="stickyhold" for name in vocab.get("abilities",["_none"])]),
        jnp.asarray([name=="trick" for name in vocab.get("moves",["_none"])]),
        flag("items",{"whiteherb"}),_type_boost(vocab),
        _boost_q12(vocab),flag("items",{"deepseatooth"}),flag("items",{"deepseascale"}),
        flag("species",{"clamperl"}),*berries.i2_columns(vocab),
        flag("items",{"metalpowder"}),flag("species",{"ditto"}),*_m10_columns(metadata))


def _m10_columns(metadata):
    """Gen 3 batch W24: (thief, covet, recycle, mail_allows, mail, consumed), the M10 module's own builder's rows."""
    rows = item_transfer.from_metadata(metadata)
    return (rows.thief, rows.covet, rows.recycle, rows.mail_allows, rows.mail,
            jnp.asarray([name in item_transfer.CONSUMED_ITEMS for name in metadata["vocabulary"]["items"]]))


def _type_boost(vocab):
    types = vocab.get("types")
    if types is None and any(name in TYPE_BOOST_ITEMS for name in vocab["items"]):
        raise ValueError("a type item needs the type vocabulary")
    return jnp.asarray([types.index(TYPE_BOOST_ITEMS[name]) if name in TYPE_BOOST_ITEMS else 0
        for name in vocab["items"]],jnp.int32)


def _boost_q12(vocab):
    """Gen 3 batch R4: the type item's Q12 factor (TYPE_BOOST_Q12, else 4505); 0 where the item is no type item."""
    return jnp.asarray([TYPE_BOOST_Q12.get(name,TYPE_BOOST_DEFAULT_Q12) if name in TYPE_BOOST_ITEMS else 0
        for name in vocab["items"]],jnp.int32)


def attack_modifier(table,item,species,physical,*,move_type=None):
    """The held item's Atk/SpA handler as (num, den): one item, so one factor of the ModifyAtk/ModifySpA chain.

    Damage modifiers: Silk Scarf (data/mods/gen3/items.ts:337-345, onModifyAtkPriority 1) is chainModify(1.1) on Atk for
    a Normal move, Twisted Spoon (data/mods/gen3/items.ts:406-415, onModifySpAPriority 1) on SpA for a Psychic move (Gen 3
    clears both items' base onBasePower): 1.1*4096 truncates to 4505, returned as 4505/4096 (combat.attack_modifier chains
    it with the ability in Q12). move_type is the move's resolved type: Hidden Power's own (a Hidden Power Psychic takes
    Twisted Spoon; Hidden Power is never Normal), Struggle and the confusion self-hit the typeless 0. None (the confusion
    self-hit, Pursuit's Dark intercept) is no type item.

    Gen 3 batch R4: every type item's factor is its own boost_q12 (4505 for the 1.1 items, Sea Incense's 1.05 is 4300,
    TYPE_BOOST_Q12). Deep Sea Tooth (data/mods/gen4/items.ts:110-117, onModifySpA, priority 1 from data/items.ts:1379)
    is chainModify(2) on a Clamperl's SpA, the same shape as Light Ball; it reads no move type."""
    physical = jnp.asarray(physical,jnp.bool_)
    band = physical & table.choice_band[item]
    doubled = ((physical & table.thick_club[item] & table.club_species[species])
        | (~physical & table.light_ball[item] & table.ball_species[species])
        | (~physical & table.deep_sea_tooth[item] & table.sea_species[species]))
    dew = ~physical & table.soul_dew[item] & table.dew_species[species]
    num,den = jnp.where(band | dew,3,jnp.where(doubled,2,1)),jnp.where(band | dew,2,1)
    if move_type is None:
        return num,den
    boosted = (table.type_boost[item] > 0) & (jnp.asarray(move_type) == table.type_boost[item])
    return jnp.where(boosted,table.boost_q12[item],num),jnp.where(boosted,4096,den)


def defense_modifier(table,item,species,physical,*,transformed):
    """Gen3 Soul Dew modifies SpD, not physical Defense or final damage.

    Gen 3 batch R4: Deep Sea Scale (data/mods/gen4/items.ts:102-109, onModifySpD, priority 2 from data/items.ts:1362) is
    chainModify(2) on a Clamperl's SpD; the one held item never stacks with Soul Dew.

    Gen 3 batch W22 (I6): Metal Powder (data/items.ts:3996-4012, onModifyDefPriority 2) returns chainModify(2) from
    onModifyDef when `pokemon.species.name === 'Ditto' && !pokemon.transformed`: physical Defense only, never SpD.
    `transformed` is REQUIRED (no default): the holder's pokemon.transformed (BattleState.transformed [B,2], state.py:104,
    of the defender's side), so a transformed Ditto loses the factor; `species` is the holder's original species, which
    BattleState keeps in `species` while transformed (transform.py:107 writes the donor to transform_species), so a
    non-Ditto transformed into Ditto never matches and is also excluded by the flag (sim/pokemon.ts:1312). The item is
    the CURRENT held item at the call (X18). The factor composes with the holder's ability in one ModifyDef chain
    (combat.defense_modifier, item_num / item_den); gen3_damage applies it after the crit drops positive Defense stages
    (sim/battle-actions.ts:1744-1769), so it survives a critical hit, and Explosion's halving follows it."""
    physical = jnp.asarray(physical,jnp.bool_)
    special = ~physical
    dew = special & table.soul_dew[item] & table.dew_species[species]
    scale = special & table.deep_sea_scale[item] & table.sea_species[species]
    powder = physical & table.metal_powder[item] & table.ditto_species[species] & ~jnp.asarray(transformed,jnp.bool_)
    return jnp.where(dew,3,jnp.where(scale | powder,2,1)),jnp.where(dew,2,1)


class LumResult(NamedTuple):
    item: jax.Array
    status: jax.Array
    counter: jax.Array
    confusion: jax.Array


def consume_lum(table,item,status,counter,confusion,hp,*,eligible=True):
    consume = (jnp.asarray(eligible) & (hp > 0) & table.lum[item]
        & ((status != m.NONE) | (confusion > 0)))
    return LumResult(jnp.where(consume,0,item),jnp.where(consume,m.NONE,status),
        jnp.where(consume,0,counter),jnp.where(consume,0,confusion))


def leftovers_heal(table,item,hp,max_hp,*,eligible=True):
    active = jnp.asarray(eligible) & (hp > 0) & table.leftovers[item]
    amount = jnp.maximum(1,max_hp // 16)
    return jnp.where(active,jnp.minimum(max_hp,hp+amount),hp)


def white_herb(table,item,boosts,hp,*,eligible=True):
    """White Herb (data/items.ts:7653-7707, the base item; Gen 3 has no override).

    Its handler (onStart, which onAnySwitchIn, onAnyAfterMove and onResidual all
    call) finds a negative stage, so the holder runs useItem() (sim/pokemon.ts:1811-1849):
    refused at 0 HP or off the field, else -enditem|X|White Herb, onUse resets every
    negative stage to 0 (-clearnegativeboost|X|[silent]) and the item is gone
    (lastItem keeps it; it is no mutation). Positive stages stay. The caller owns
    the trigger points. Returns (item, boosts, used).
    """
    used=jnp.asarray(eligible) & (hp>0) & table.white_herb[item] & jnp.any(boosts<0,axis=-1)
    return jnp.where(used,0,item),jnp.where(used[...,None],jnp.maximum(boosts,0),boosts),used


def consume_pinch(table,item,boosts,hp,max_hp,*,eligible=True):
    """Selected Gen3 pinch berries: residual order10/suborder4, not onUpdate.

    Consume even at the boost cap, but never on a fainted/ineligible holder.
    Integer cross-multiplication retains the exact odd-max-HP threshold.
    """
    stat=table.pinch_stat[item]
    consume=jnp.asarray(eligible) & (hp>0) & (hp*4<=max_hp) & (stat>=0)
    raised=jnp.minimum(6,boosts+(jnp.arange(7)==stat[...,None]))
    return jnp.where(consume,0,item),jnp.where(consume[...,None],raised,boosts)
