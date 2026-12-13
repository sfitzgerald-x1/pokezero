"""Gen 3 formula-variant move tables (batches 1 & 2).

Batch 1: OHKO (Fissure, Horn Drill, Sheer Cold, Guillotine) + Sturdy, Revenge,
Smelling Salts, Low Kick (plus Absorb, Leech Life, Mega Drain in damage_moves.py).
Batch 2: Dream Eater (sleep/sub immunity + drain in damage_moves.py), Endeavor,
Eruption, Water Spout, Super Fang.

Tables are derived from the pinned simulator's Gen 3 data (data/moves.ts,
data/mods/gen3/scripts.ts, data/mods/gen4/abilities.ts, data/mods/gen4/moves.ts,
data/mods/gen5/moves.ts, data/mods/gen6/moves.ts, data/pokedex.ts) and appended
to MoveTable so existing leaves and rows stay unchanged.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .mechanics import PAR, SLP


OHKO_MOVES = frozenset({"fissure", "horndrill", "sheercold", "guillotine"})
HP_RATIO_MOVES = frozenset({"eruption", "waterspout"})

# Gen 3 Low Kick weight tiers (data/moves.ts lowkick basePowerCallback, data/pokedex.ts weightkg;
# weighthg = weightkg * 10; <100 -> 20, >=100 -> 40, >=250 -> 60, >=500 -> 80, >=1000 -> 100, >=2000 -> 120).
LOW_KICK_TIER_40 = frozenset({
    "abra", "aipom", "altaria", "anorith", "baltoy", "banette", "bayleef", "carvanha",
    "cascoon", "charmeleon", "chinchou", "combusken", "corphish", "delibird", "dragonair", "dunsparce",
    "duskull", "electrike", "elekid", "farfetchd", "flaaffy", "geodude", "goldeen", "gorebyss",
    "grovyle", "growlithe", "gulpin", "hoothoot", "houndour", "illumise", "ivysaur", "jolteon",
    "kabuto", "kakuna", "kecleon", "kirlia", "lanturn", "ledyba", "lileep", "machop",
    "magby", "magikarp", "mawile", "meditite", "nidorina", "nidorino", "ninetales", "ninjask",
    "numel", "poliwag", "poliwhirl", "poochyena", "psyduck", "quilava", "raticate", "relicanth",
    "remoraid", "sableye", "sandshrew", "shuckle", "silcoon", "skitty", "slakoth", "snorunt",
    "swellow", "trapinch", "tyrogue", "venomoth", "vibrava", "victreebel", "vileplume", "volbeat",
    "voltorb", "wartortle", "whiscash", "whismur", "wigglytuff", "wynaut", "xatu", "zigzagoon",
})
LOW_KICK_TIER_60 = frozenset({
    "absol", "alakazam", "ariados", "azumarill", "bagon", "beautifly", "beedrill", "blissey",
    "breloom", "butterfree", "chansey", "clefable", "crawdaunt", "croconaw", "delcatty", "doduo",
    "drowzee", "dugtrio", "dusclops", "dustox", "electabuzz", "espeon", "fearow", "flareon",
    "furret", "gardevoir", "gengar", "girafarig", "granbull", "grimer", "hitmonlee", "hitmontop",
    "houndoom", "huntail", "jynx", "kabutops", "latias", "ledian", "linoone", "lombre",
    "loudred", "magmar", "manectric", "mankey", "marowak", "marshtomp", "medicham", "mightyena",
    "muk", "noctowl", "nuzleaf", "octillery", "omastar", "parasect", "pelipper", "persian",
    "phanpy", "pidgeot", "pidgeotto", "politoed", "ponyta", "porygon", "porygon2", "primeape",
    "raichu", "sandslash", "seadra", "seaking", "slowpoke", "slugma", "sneasel", "spheal",
    "spoink", "staryu", "sudowoodo", "tangela", "tentacool", "umbreon", "vaporeon", "venonat",
    "vigoroth", "wobbuffet", "yanma", "zangoose",
})
LOW_KICK_TIER_80 = frozenset({
    "aerodactyl", "ampharos", "arbok", "armaldo", "aron", "articuno", "beldum", "blastoise",
    "blaziken", "cacnea", "cacturne", "charizard", "clamperl", "cradily", "crobat", "deoxys",
    "deoxysattack", "deoxysdefense", "deoxysspeed", "dodrio", "electrode", "exploud", "feraligatr", "flygon",
    "gligar", "golbat", "golduck", "grumpig", "heracross", "hitmonchan", "hypno", "kadabra",
    "kangaskhan", "kingler", "larvitar", "latios", "lickitung", "ludicolo", "machoke", "magcargo",
    "magneton", "makuhita", "miltank", "moltres", "mrmime", "nidoking", "nidoqueen", "nosepass",
    "piloswine", "pinsir", "poliwrath", "quagsire", "rapidash", "sceptile", "scyther", "sealeo",
    "seel", "seviper", "sharpedo", "shiftry", "skarmory", "slowbro", "slowking", "smeargle",
    "stantler", "starmie", "swalot", "swampert", "tauros", "tentacruel", "torkoal", "typhlosion",
    "zapdos",
})
LOW_KICK_TIER_100 = frozenset({
    "arcanine", "claydol", "cloyster", "dewgong", "donphan", "entei", "exeggutor", "forretress",
    "graveler", "hooh", "kingdra", "lairon", "lunatone", "machamp", "meganium", "mewtwo",
    "milotic", "pupitar", "raikou", "regice", "rhydon", "rhyhorn", "salamence", "scizor",
    "shelgon", "slaking", "solrock", "suicune", "tropius", "ursaring", "venusaur", "wailmer",
    "walrein",
})
LOW_KICK_TIER_120 = frozenset({
    "aggron", "camerupt", "dragonite", "glalie", "golem", "groudon", "gyarados", "hariyama",
    "kyogre", "lapras", "lugia", "mantine", "metagross", "metang", "missingno", "onix",
    "rayquaza", "regirock", "registeel", "snorlax", "steelix", "tyranitar", "wailord",
})


def low_kick_bp_for_species(name: str) -> int:
    if name == "_none":
        return 0
    if name in LOW_KICK_TIER_120:
        return 120
    if name in LOW_KICK_TIER_100:
        return 100
    if name in LOW_KICK_TIER_80:
        return 80
    if name in LOW_KICK_TIER_60:
        return 60
    if name in LOW_KICK_TIER_40:
        return 40
    return 20


class FormulaMoveTable(NamedTuple):
    ohko: jax.Array            # [M] bool: fissure, horndrill, sheercold, guillotine
    sturdy: jax.Array          # [A] bool: sturdy (Gen 3 blocks OHKO only, data/mods/gen4/abilities.ts)
    revenge: jax.Array         # [M] bool: doubles BP if damaged by target earlier this turn
    smelling_salts: jax.Array  # [M] bool: doubles BP on paralyzed target and cures par onHit
    low_kick: jax.Array        # [M] bool: target-weight base power (20..120)
    low_kick_power: jax.Array  # [S] int32: Low Kick base power per species ID
    # Batch 2 (appended)
    dream_eater: jax.Array     # [M] bool: onTryImmunity requires target.status=='slp' && !substitute
    endeavor: jax.Array        # [M] bool: onTry fails if pokemon.hp >= target.hp; deals target.hp - pokemon.hp
    hp_ratio_power: jax.Array  # [M] bool: eruption, waterspout (max(1, floor(bp * hp / maxhp)))
    super_fang: jax.Array      # [M] bool: deals max(1, floor(target.hp / 2))


def from_metadata(metadata: dict) -> FormulaMoveTable:
    vocab = metadata["vocabulary"]
    moves = vocab["moves"]
    abilities = vocab["abilities"]
    species = vocab.get("species", ["_none"])
    return FormulaMoveTable(
        ohko=jnp.asarray([name in OHKO_MOVES for name in moves]),
        sturdy=jnp.asarray([name == "sturdy" for name in abilities]),
        revenge=jnp.asarray([name == "revenge" for name in moves]),
        smelling_salts=jnp.asarray([name == "smellingsalts" for name in moves]),
        low_kick=jnp.asarray([name == "lowkick" for name in moves]),
        low_kick_power=jnp.asarray([low_kick_bp_for_species(name) for name in species], jnp.int32),
        dream_eater=jnp.asarray([name == "dreameater" for name in moves]),
        endeavor=jnp.asarray([name == "endeavor" for name in moves]),
        hp_ratio_power=jnp.asarray([name in HP_RATIO_MOVES for name in moves]),
        super_fang=jnp.asarray([name == "superfang" for name in moves]),
    )


def base_power(table: FormulaMoveTable, move, power, *, revenge_doubled, foe_status, foe_species,
               actor_hp, actor_max_hp):
    """Resolve basePowerCallback before ModifyBasePower (Thick Fat, pinch abilities)."""
    power = jnp.where(table.revenge[move] & revenge_doubled, power * 2, power)
    power = jnp.where(table.smelling_salts[move] & (foe_status == PAR), power * 2, power)
    power = jnp.where(table.low_kick[move], jnp.maximum(20, table.low_kick_power[foe_species]), power)
    # Eruption / Water Spout (data/moves.ts basePowerCallback + sim/battle-actions.ts clampIntRange(bp, 1)).
    ratio_bp = jnp.maximum(1, power * actor_hp // jnp.maximum(1, actor_max_hp))
    power = jnp.where(table.hp_ratio_power[move], ratio_bp, power)
    return power


def dream_eater_immune(table: FormulaMoveTable, move, foe_status, foe_sub_hp):
    """Gen 3 Dream Eater onTryImmunity (data/mods/gen4/moves.ts): target.status === 'slp' && !substitute."""
    return table.dream_eater[move] & ((foe_status != SLP) | (foe_sub_hp > 0))


def endeavor_fails(table: FormulaMoveTable, move, actor_hp, foe_hp):
    """Gen 3 Endeavor onTry (data/mods/gen4/moves.ts): fails before accuracy/TryHit if pokemon.hp >= target.hp."""
    return table.endeavor[move] & (actor_hp >= foe_hp)


def ohko_level_immune(table: FormulaMoveTable, move, actor_level, foe_level):
    """Gen 3 tryMoveHit: pokemon.level < target.level fails with -immune [ohko] before accuracy/TryHit."""
    return table.ohko[move] & (actor_level < foe_level)


def ohko_accuracy(table: FormulaMoveTable, move, base_accuracy, actor_level, foe_level):
    """Gen 3 OHKO accuracy: base (30) + (pokemon.level - target.level), bypassing ModifyAccuracy/stages."""
    return base_accuracy + (actor_level - foe_level)


def sturdy_blocks(table: FormulaMoveTable, move, foe_ability):
    """Gen 3 Sturdy onTryHit (data/abilities.ts, gen4 removes onDamage): blocks OHKO moves."""
    return table.ohko[move] & table.sturdy[foe_ability]


def resolve_ohko(table: FormulaMoveTable, move, foe_hp, ordinary_damage, *, immune):
    """Gen 3 getDamage: if (move.ohko) return target.hp (no crit or randomizer; Endure/Sub cap dealt)."""
    return jnp.where(table.ohko[move], jnp.where(jnp.asarray(immune), 0, foe_hp), ordinary_damage)


def resolve_fixed_formula(table: FormulaMoveTable, move, actor_hp, foe_hp, ordinary_damage, *, immune):
    """Resolve OHKO, Endeavor and Super Fang fixed damageCallbacks (sim/battle-actions.ts getDamage)."""
    imm = jnp.asarray(immune)
    damage = jnp.where(table.ohko[move], jnp.where(imm, 0, foe_hp), ordinary_damage)
    damage = jnp.where(table.endeavor[move], jnp.where(imm, 0, jnp.maximum(0, foe_hp - actor_hp)), damage)
    damage = jnp.where(table.super_fang[move], jnp.where(imm, 0, jnp.maximum(1, foe_hp // 2)), damage)
    return damage


def smelling_salts_cures(table: FormulaMoveTable, move, foe_status, foe_hp, *, eligible):
    """Smelling Salts onHit (data/moves.ts): cures target's paralysis if target survived (cureStatus checks hp>0)."""
    return jnp.asarray(eligible) & table.smelling_salts[move] & (foe_status == PAR) & (foe_hp > 0)
