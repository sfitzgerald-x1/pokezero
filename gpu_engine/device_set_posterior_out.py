"""The shared set-posterior law's outgoing strike likelihood on the device (workstream P, D8).

Our active hit their active, which the protocol showed at 100/100: for every variant of the DEFENDER's source list (at
most 64, source order: the belief mask's bits), the engine's 16 damage rolls of our attack against the variant, and the
rolls whose public display fits the shown percent after the hit. The host rule is set_posterior._counts on a 'public-hp'
strike: the fit is _public_hp_bounds (Showdown's ceil percent, below-full 100 displayed as 99) applied to the variant's
max HP minus the roll, so a KO (0%) fits a roll >= max HP.

The attacker is the observer's own mon: its stats, level, ability, item, status, boosts, species types, Flash Fire and
its own Hidden Power type and power are exact inputs (the engine state; tier2 reads the owner's request). The defender's
max HP, Def / SpD, ability (Thick Fat, Marvel Scale, Plus / Minus partner, Cloud Nine / Air Lock suppression) and item
(Soul Dew) are the variant's, from device_set_posterior.PosteriorTables. Everything else follows device_set_posterior.
strike, call for call (the engine's mechanics.gen3_damage with the same modifier helpers), so the same verdict
(device_set_posterior.reduce's order) applies to the result.

tier2 reads our HP fraction as float(hp) / float(max HP) from our exact protocol HP: the pinch abilities' 1/3 boundary
and its ambiguity band, Flail / Reversal's power and their +-0.01 straddle are evaluated once on the host for every
(max HP, HP) pair (compile_out_tables), as device_set_posterior does for shown percents.

No PRNG and no chance coordinate: the kernel reads the crit the engine drew and the shown percent it printed.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import jax.numpy as j

from pokezero.dex import resolve_move_base_power
from . import absorption as absorb
from . import combat as traits
from . import device_set_posterior as dsp
from . import items as held
from . import mechanics as m
from . import solar_beam as charging
from . import variable_moves as variable
from . import weather as climate

SCHEMA = 'pokezero.device_set_posterior_out.v1'
PINCH_ON, PINCH_AMBIGUOUS, FLAIL_AMBIGUOUS = 1, 2, 4


class OutTables(NamedTuple):
    """tier2's float rules on our exact HP fraction, per (max HP, HP): [M+1, M+1] uint8 (M = the largest max HP the
    tables cover; a larger attacker max HP is unsupported)."""
    rules: object        # bit PINCH_ON (<= 1/3 or inside the band), PINCH_AMBIGUOUS, FLAIL_AMBIGUOUS
    flail_power: object  # Flail / Reversal base power


class StrikeOutInputs(NamedTuple):
    """One outgoing public-hp strike per row; every field [B] unless noted. Engine id namespaces."""
    species: object             # source species id of the DEFENDER (their active; 0: unknown, nothing narrows)
    move: object                # engine move id of our move
    crit: object                # bool
    weather: object             # raw engine weather code (suppression is per variant: either side's ability)
    pursuit: object             # bool, our Pursuit hitting their switching mon (base power 80)
    attacker_level: object
    attacker_stats: object      # [B,6] our active: HP (max), Atk, Def, SpA, SpD, Spe
    attacker_hp: object         # our current HP (exact)
    attacker_boosts: object     # [B,7] Atk, Def, SpA, SpD, Spe, Acc, Eva
    attacker_ability: object    # engine ability id
    attacker_item: object       # engine item id
    attacker_species: object    # engine species id (Thick Club / Light Ball / Soul Dew species rules)
    attacker_types: object      # [B,2] engine type ids of our species (STAB, as tier2's dex species types)
    attacker_status: object     # engine status code
    attacker_flash_fire: object # bool
    attacker_hp_type: object    # engine type id of our Hidden Power (0: none)
    attacker_hp_power: object   # its base power
    defender_boosts: object     # [B,7] their public stages
    defender_status: object     # engine status code (Marvel Scale)
    after_percent: object       # the shown percent after the hit, 0..99 (100 is the caller's no-hp-drop refusal)
    effectiveness: object       # the printed line: -1 resisted, 0 none, 1 supereffective
    precondition: object        # int32 bitmask of caller refusals (device_set_posterior.bit(name))


def compile_out_tables(dex, maximum):
    """OutTables for max HP 0..maximum, from tier2's rules verbatim on float(hp) / float(max HP)."""
    from pokezero.tier2 import Tier2Config
    band = Tier2Config().pinch_ambiguity_band
    flail = dex.move_info('flail')
    rules = np.zeros((maximum + 1, maximum + 1), np.uint8)
    power = np.zeros((maximum + 1, maximum + 1), np.uint8)
    for top in range(1, maximum + 1):
        for hp in range(top + 1):
            fraction = max(0.0, min(1.0, float(hp) / float(top)))   # showdown._condition_features on 'hp/top'
            amb = abs(3.0 * fraction - 1.0) <= band                  # tier2._strike_damage, verbatim
            bits = (PINCH_ON if amb or fraction <= 1.0 / 3.0 else 0) | (PINCH_AMBIGUOUS if amb else 0)
            if flail is not None:
                value = resolve_move_base_power(flail, fraction)
                low = resolve_move_base_power(flail, max(0.0, fraction - 0.01))
                high = resolve_move_base_power(flail, min(1.0, fraction + 0.01))
                power[top, hp] = value
                bits |= FLAIL_AMBIGUOUS if low != high else 0
            rules[top, hp] = bits
    return OutTables(j.asarray(rules), j.asarray(power))


def out_tables_for(tables, dex):
    """OutTables covering every max HP of the posterior tables' variants (our own team comes from the same generator)."""
    return compile_out_tables(dex, int(np.asarray(tables.stats)[..., 0].max()))


def public_hp_fit(rolls, maximum, shown):
    """set_posterior._public_hp_bounds as a fit: lo <= max(0, maximum - roll) <= hi ([...,16] rolls, [...] maximum and
    shown percent 0..100; a non-positive maximum fits nothing)."""
    shown = shown[..., None]; top = maximum[..., None]
    lo = j.where(shown == 0, 0, j.where(shown == 100, top, ((shown - 1) * top) // 100 + 1))
    hi = j.where(shown == 0, 0, j.where(shown == 100, top, j.where(shown == 99, top - 1, (shown * top) // 100)))
    left = j.maximum(0, top - rolls)
    return (lo <= left) & (left <= hi) & (top > 0)


def strike_out(tables, out, y):
    """Per-variant rolls, counts and flags for one outgoing strike per row (all 64 lanes of the defender's source list;
    the support is applied by the verdict). Returns device_set_posterior.StrikeResult."""
    s = j.clip(y.species, 0, tables.count.shape[0] - 1)
    mv = j.clip(y.move, 0, tables.power.shape[0] - 1)
    col = lambda v:j.asarray(v)[:, None]
    valid, ok = tables.valid[s], tables.participant[s] & tables.valid[s]
    stats = tables.stats[s]
    max_hp = stats[..., 0]
    defender_ability, defender_item = tables.ability[s], tables.item[s]
    attacker_ability = col(y.attacker_ability)
    top = j.asarray(y.attacker_stats)[:, 0]
    covered = (top > 0) & (top < out.rules.shape[0]) & (y.attacker_hp >= 0) & (y.attacker_hp <= top)
    rule = out.rules[j.clip(top, 0, out.rules.shape[0] - 1), j.clip(y.attacker_hp, 0, out.rules.shape[0] - 1)]
    # Base power and type: the engine's resolve with OUR Hidden Power; Return at happiness 255; Flail / Reversal from
    # tier2's rule on our exact fraction; a Pursuit on a switching target at 80.
    power, typ, physical = variable.resolve(tables.variable, col(mv), col(tables.power[mv]), col(tables.type[mv]),
        col(tables.physical[mv]), col(y.attacker_hp_type), col(y.attacker_hp_power), dsp.HAPPINESS, 1, 1)
    flail = tables.variable.hp_dependent[mv]
    flail_power = out.flail_power[j.clip(top, 0, out.rules.shape[0] - 1), j.clip(y.attacker_hp, 0, out.rules.shape[0] - 1)]
    power = j.where(col(flail), col(flail_power.astype(j.int32)), power)
    power = j.where(col(tables.pursuit.pursuit[mv] & y.pursuit), 80, power)
    effective = climate.effective(tables.weather, col(y.weather),
        j.stack((j.broadcast_to(attacker_ability, defender_ability.shape), defender_ability), axis=-1),
        j.ones(defender_ability.shape + (2,), j.int32))
    power = charging.base_power(tables.solar, col(mv), power, effective)
    power = variable.facade_power(tables.variable, col(mv), power, col(y.attacker_status))
    # BasePower chain (tier D): our pinch ability on our exact fraction, with the variant's Thick Fat.
    pinch_max = col(j.where((rule & PINCH_ON) != 0, 3, 1))
    power = traits.base_power(tables.combat, defender_ability, typ, power, attacker_ability=attacker_ability, hp=1,
                              max_hp=pinch_max)
    pinch_type = tables.combat.pinch_type[attacker_ability]
    ambiguous = (((pinch_type > 0) & (typ == pinch_type) & col((rule & PINCH_AMBIGUOUS) != 0))
                 | col(flail & ((rule & FLAIL_AMBIGUOUS) != 0)))
    ambiguous = j.broadcast_to(ambiguous, defender_ability.shape)
    unsupported = ~ok | col(~tables.damaging[mv]) | (power <= 0) | col(~covered)
    # Stats and stat events: ours exact, the variant's Def / SpD.
    attack = j.where(physical, col(y.attacker_stats[:, 1]), col(y.attacker_stats[:, 3]))
    attack_stage = j.where(physical, col(y.attacker_boosts[:, 0]), col(y.attacker_boosts[:, 2]))
    defense = j.where(physical, stats[..., 2], stats[..., 4])
    defense_stage = j.where(physical, col(y.defender_boosts[:, 1]), col(y.defender_boosts[:, 3]))
    item = col(y.attacker_item)
    item_num, item_den = held.attack_modifier(tables.items, item, col(y.attacker_species), physical, move_type=typ)
    typeboost = (tables.boost_type[item] > 0) & (tables.boost_type[item] == typ) & (tables.items.type_boost[item] != typ)
    item_num = j.where(typeboost, item_num * tables.boost_num[item], item_num)
    item_den = j.where(typeboost, item_den * tables.boost_den[item], item_den)
    attack_num, attack_den = traits.attack_modifier(tables.combat, attacker_ability, col(y.attacker_status), physical,
        item_num=item_num, item_den=item_den, foe_ability=defender_ability, foe_hp=max_hp)
    # Gen 3 batch W22 (I6): transformed=False only on the proven untransformed domain: engine_device_law.strike's D8
    # precondition carries the 'transform' refusal whenever either active is transformed (its `common`), and
    # law_reduce refuses every row with a nonzero precondition. The refusal itself is unchanged.
    defense_num, defense_den = held.defense_modifier(tables.items, defender_item, col(tables.engine_species[s]), physical,
        transformed=False)
    defense_num, defense_den = traits.defense_modifier(tables.combat, defender_ability, col(y.defender_status), physical,
        item_num=defense_num, item_den=defense_den)
    weather_num, weather_den = climate.damage_modifier(tables.weather, effective, typ)
    flash = col(j.where(y.attacker_flash_fire, j.uint32(absorb.FLASH_FIRE), j.uint32(0)))
    phase1_num, phase1_den = absorb.damage_phase1(tables.absorption, typ, flash)
    types = tables.species_types[s]
    num = tables.type_num[typ, col(types[:, 0])] * tables.type_num[typ, col(types[:, 1])]
    den = tables.type_den[typ, col(types[:, 0])] * tables.type_den[typ, col(types[:, 1])]
    immune = num == 0
    stab = j.any(j.asarray(y.attacker_types)[:, None, :] == typ[..., None], axis=-1) & (typ != 0)
    roll = 85 + j.arange(dsp.ROLLS, dtype=j.int32)
    e = lambda v:j.asarray(v)[..., None]
    level = j.broadcast_to(col(y.attacker_level), defender_ability.shape)
    rolls = m.gen3_damage(level=e(level), power=e(power), attack=e(attack), defense=e(defense), attack_stage=e(attack_stage),
        defense_stage=e(defense_stage), physical=e(physical), critical=e(col(y.crit)),
        stab=e(stab), typeless=e(typ == 0), burned=e(col(y.attacker_status == m.BRN)), guts=e(tables.combat.guts[attacker_ability]),
        hustle=e(tables.combat.hustle[attacker_ability]), attack_num=e(attack_num), attack_den=e(attack_den),
        defense_num=e(defense_num), defense_den=e(defense_den),
        halve_defense=e(col(tables.explosion.move[mv]) & physical), weather_num=e(weather_num), weather_den=e(weather_den),
        phase1_num=e(phase1_num), phase1_den=e(phase1_den), effectiveness_num=e(num), effectiveness_den=e(den),
        immune=e(immune), roll=roll)
    rolls = j.where(e(valid), rolls, 0)
    fit = public_hp_fit(rolls, max_hp, j.broadcast_to(col(y.after_percent), max_hp.shape))
    counts = j.sum(fit & e(valid), axis=-1, dtype=j.int32)
    line = j.where(num > den, 1, j.where(num < den, -1, 0))
    effdis = (counts > 0) & (line != col(y.effectiveness))
    full = tables.full_hp[mv] & (y.attacker_hp < top)
    move_bits = tables.move_class[mv] | j.where(full, 1 << dsp.CODE['conditional-power'], 0)
    return dsp.StrikeResult(rolls, counts, unsupported, ambiguous, immune & ~unsupported, effdis, typeboost & ~unsupported,
        move_bits.astype(j.int32))
