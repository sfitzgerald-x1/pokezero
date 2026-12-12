"""The scalar reference of the extended path (damage_calc_extension): damage_calc_reference.rolls and crit_chance, each
with the lines marked '# extension' added and nothing else changed (tests/test_damage_calc_extension.py checks this
against the source). damage_calc_reference itself is unchanged."""
from __future__ import annotations

from . import damage_calc as dc
from .damage_calc import normalize_id
from .damage_calc_extension import EXTENSION_NOT_COMPUTED
from .damage_calc_reference import _DEX, _SUPPRESS, _f32


def rolls(att, move_id, dfn, weather, dex, *, crit, drop_steps=0, ability=None, item=None, dfn_ability=None,
          dfn_item=None, bp_scale=1):
    """None if not computed; () if no damage (immune); else the 16 per-hit rolls from gen3_damage_rolls."""
    from .gen3_damage import Gen3DamageContext, gen3_damage_rolls
    if not dc.computable(move_id, dex):
        return None
    if move_id in EXTENSION_NOT_COMPUTED:  # extension
        return None  # extension
    info = dex.move_info(move_id)
    category = info.gen3_category
    phys = category == 'Physical'
    mtype = normalize_id(info.type)
    special = dc.SPECIAL_MOVES.get(move_id, 0)
    a_ab = att['ability'] if ability is None else ability
    a_item = att['item'] if item is None else item
    d_ab = dfn['ability'] if dfn_ability is None else dfn_ability
    d_item = dfn['item'] if dfn_item is None else dfn_item
    hp, max_hp = att['hp'], max(att['max_hp'], 1)
    if special == 1:
        bp = dc.RETURN_BASE_POWER
    elif special == 2:
        ratio = max(48 * hp // max_hp, 1)
        bp = 200 if ratio < 2 else 150 if ratio < 5 else 100 if ratio < 10 else 80 if ratio < 17 else 40 if ratio < 33 else 20
    else:
        bp = int(info.base_power)
    bp *= bp_scale   # v5: Pursuit onto a switching target (default 1: v1 unchanged)
    suppressed = a_ab in _SUPPRESS or d_ab in _SUPPRESS
    bp_mods = []
    if special == 3 and weather in ('raindance', 'sandstorm') and not suppressed:
        bp_mods.append((0.5, 1))
    if special == 4 and att['status'] in ('par', 'brn', 'psn', 'tox'):
        bp_mods.append((2, 1))
    if dc.PINCH_TYPES.get(a_ab) == mtype and 3 * hp <= max_hp:
        bp_mods.append((1.5, 1))
    if d_ab == 'thickfat' and mtype in ('fire', 'ice'):
        bp_mods.append((0.5, 1))
    attack_mods, direct = [], []
    if a_ab == 'guts' and att['status'] != 'none' and phys:
        attack_mods.append((1.5, 1))
    if a_ab == 'hustle' and phys:
        direct.append((1.5, 1))
    if a_ab in ('hugepower', 'purepower') and phys:
        attack_mods.append((2, 1))
    if {a_ab, d_ab} == {'plus', 'minus'} and not phys:
        attack_mods.append((1.5, 1))
    species = att['species']
    if a_item == 'thickclub' and phys and species in ('marowak', 'cubone'):
        attack_mods.append((2, 1))
    elif a_item == 'lightball' and not phys and species == 'pikachu':
        attack_mods.append((2, 1))
    elif a_item == 'souldew' and not phys and species in ('latias', 'latios'):
        attack_mods.append((1.5, 1))
    elif dc.TYPE_BOOST_ITEMS.get(a_item) == mtype:
        attack_mods.append((1.1, 1))
    elif a_item == 'choiceband' and phys:
        attack_mods.append((1.5, 1))
    elif a_item == 'seaincense' and not phys and mtype == 'water':  # extension
        attack_mods.append((1.05, 1))  # extension
    elif a_item == 'deepseatooth' and not phys and species == 'clamperl':  # extension
        attack_mods.append((2, 1))  # extension
    defense_mods = []
    if d_ab == 'marvelscale' and dfn['status'] != 'none' and phys:
        defense_mods.append((1.5, 1))
    if d_item == 'souldew' and not phys and dfn['species'] in ('latias', 'latios'):
        defense_mods.append((1.5, 1))
    if d_item == 'deepseascale' and not phys and dfn['species'] == 'clamperl':  # extension
        defense_mods.append((2, 1))  # extension
    weather_mod = None
    if not suppressed:
        if weather == 'sunnyday':
            weather_mod = (1.5, 1) if mtype == 'fire' else (0.5, 1) if mtype == 'water' else None
        elif weather == 'raindance':
            weather_mod = (1.5, 1) if mtype == 'water' else (0.5, 1) if mtype == 'fire' else None
    types = tuple(t.capitalize() for t in dfn['types'] if t)
    eff = dex.effectiveness(info.type, types)
    stat = 'atk' if phys else 'spa'
    boost = att['boosts'][stat]
    drop_stat, drop = dc.SELF_DROP.get(move_id, (0, 0))
    if drop_steps and drop_stat == (1 if phys else 2):
        boost = max(boost - drop_steps * drop, -6)
    context = Gen3DamageContext(
        level=att['level'], base_power=bp, category=category, attack=att['stats'][stat],
        defense=dfn['stats']['def' if phys else 'spd'], attack_boost=boost,
        defense_boost=dfn['boosts']['def' if phys else 'spd'], attack_mods=tuple(attack_mods),
        attack_direct_mods=tuple(direct), defense_mods=tuple(defense_mods), base_power_mods=tuple(bp_mods),
        phase1_mods=((1.5, 1),) if att['flashfire'] and mtype == 'fire' else (),
        stab=mtype in att['types'], effectiveness=eff, burned=phys and att['status'] == 'brn' and a_ab != 'guts',
        screen=False, weather_mod=weather_mod, crit=crit,
        explosion_def_halving=special == 5 and phys)
    immune = (dc.IMMUNE_ABILITY_TYPE.get(d_ab) == mtype) or (d_ab == 'wonderguard' and eff < 2)
    immune = immune or (special == 5 and 'damp' in (a_ab, d_ab))  # extension
    if immune:
        return ()
    return gen3_damage_rolls(context)


def crit_chance(att, move_id, dfn):
    record = dc.move_record(move_id, _DEX[0])
    if dfn['ability'] in ('battlearmor', 'shellarmor'):
        return 0.0
    stage = 1 + int(record['high_crit']) + (2 if att['species'] == 'farfetchd' and att['item'] == 'stick' else 0)
    stage += 2 if att['species'] == 'chansey' and att['item'] == 'luckypunch' else 0  # extension
    stage += int(att['item'] == 'scopelens')  # extension
    return float(_f32(dc.CRIT_PROBABILITY[min(stage, 5)]))
