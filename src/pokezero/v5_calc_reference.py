"""Scalar reference for ``pokezero.v5_calc`` (independent loops over Python numbers; gates P and K).

Builds on the v1 reference (``damage_calc_reference``: ``rolls`` from ``gen3_damage_rolls``, ``hit_chance``,
``crit_chance``, the residual rules) and adds v5's repeated-use semantics: the weather each use sees (ability weather
permanent, move weather active while its remaining turns exceed the phases elapsed), per-use accuracy and phases, and
White Herb (the first self-drop restored while held).
"""
from __future__ import annotations

import itertools

import numpy as np

from . import damage_calc as dc, damage_calc_reference as ref


def use_weather(record, weather, remaining, permanent, suppressed, steps=3):
    weathers, phases, elapsed = [], [], 0
    for _ in range(steps):
        active = bool(weather) and (permanent or remaining > elapsed)
        w = weather if active else ''
        sun = w == 'sunnyday' and not suppressed
        ph = 2 if record['special'] == 6 or (record['special'] == 3 and not sun) else 1
        weathers.append(w)
        phases.append(ph)
        elapsed += ph
    return weathers, phases


def ko_reference_uses(hp, steps, accs, pc, params, *, phases, knock, sticky):
    """Brute-force P(KO within 1, 2, 3 uses); steps: [(nc_rolls, c_rolls)] per use; accs per use; phases per gap."""
    def outcomes(step, acc):
        nc, c = step
        return [(r, acc * (1 - pc) / 16) for r in nc] + [(r, acc * pc / 16) for r in c] + [(0, 1 - acc)]

    o1, o2, o3 = (outcomes(s, a) for s, a in zip(steps, accs))
    removes = knock and not sticky
    ko1 = sum(w for d, w in o1 if d >= hp)
    ko2 = ko3 = 0.0
    for d1, w1 in o1:
        h = hp - d1
        lef = params['lefties'] and not (removes and d1 > 0)
        dead = h <= 0
        t = 0
        for _ in range(phases[0]):
            if not dead:
                t += 1
                h, dead = ref._residual(h, t, params, lef)
        if dead:
            ko2 += w1
            ko3 += w1
            continue
        ko2 += w1 * sum(w for d, w in o2 if d >= h)
        for d2, w2 in o2:
            h2 = h - d2
            lef2 = lef and not (removes and d2 > 0)
            dead2 = h2 <= 0
            t2 = t
            for _ in range(phases[1]):
                if not dead2:
                    t2 += 1
                    h2, dead2 = ref._residual(h2, t2, params, lef2)
            if dead2:
                ko3 += w1 * w2
            else:
                ko3 += w1 * w2 * sum(w for d, w in o3 if d >= h2)
    return ko1, ko2, ko3


def ko_case(att, move_id, dfn, weather, remaining, permanent, dex, *, switch_in=False, white_herb=False):
    """(ko1, ko2, ko3) of one move under v5's repeated-use semantics; ko2/ko3 None where KO-in-n is undefined."""
    record = dc.move_record(move_id, dex)
    suppressed = att['ability'] in ref._SUPPRESS or dfn['ability'] in ref._SUPPRESS
    weathers, phases = use_weather(record, weather, remaining, permanent, suppressed)
    drops = (0, 0, 1) if white_herb else (0, 1, 2)
    accs = [ref.hit_chance(att, move_id, dfn, w) for w in weathers]
    pc = ref.crit_chance(att, move_id, dfn)
    steps = [(ref.rolls(att, move_id, dfn, w, dex, crit=False, drop_steps=s),
              ref.rolls(att, move_id, dfn, w, dex, crit=True, drop_steps=s)) for w, s in zip(weathers, drops)]
    if record['hits'] == 2:
        nc, c = steps[0]
        hp = max(dfn['hp'], 1)
        if not nc:
            return (0.0, None, None)
        per = [(r, (1 - pc) / 16) for r in nc] + [(r, pc / 16) for r in c]
        ko1 = accs[0] * sum(w1 * w2 for (d1, w1), (d2, w2) in itertools.product(per, per) if d1 >= hp or d1 + d2 >= hp)
        return (ko1, None, None)
    params = ref._residual_params(dfn, weather, suppressed, switch_in=switch_in)
    steps = [(nc or (0,) * 16, c or (0,) * 16) for nc, c in steps]
    ko = ko_reference_uses(dfn['hp'], steps, accs, pc, params, phases=phases, knock=record['special'] == 7,
                           sticky=dfn['ability'] == 'stickyhold')
    return (ko[0], ko[1], ko[2]) if record['ko_n'] else (ko[0], None, None)


# ----------------------------------------------------------------------------------------------------------------------
# Cells (point semantics): every column of v5_calc.CELL_COLUMNS for one (attacker, move, defender)

SPIKES_24THS = (0, 3, 4, 6)


def after_entry(d, layers):
    """The scalar twin of v5_calc.after_entry (a bench mon after entering; an active unchanged)."""
    if not d['present'] or d['active']:
        return dict(d, entry_damage=0)
    grounded = 'flying' not in d['types'] and d['ability'] != 'levitate'
    per24 = SPIKES_24THS[max(0, min(layers, 3))]
    dmg = max(max(d['max_hp'], 1) * per24 // 24, 1) if (grounded and per24) else 0
    dmg = min(dmg, d['hp'])
    out = dict(d, hp=d['hp'] - dmg, entry_damage=dmg, tox_stage=0, flashfire=False)
    out.update(leechseed=False, yawn=False, substitute=False, confusion=False, mustrecharge=False, truant_loaf=False,
               stall_count=0, confusion_turns=0)
    out['boosts'] = {k: 0 for k in d['boosts']}
    return out


FIXED_LEVEL = {'seismictoss': 'fighting', 'nightshade': 'ghost'}
RECOIL = {'doubleedge': (33, 100), 'volttackle': (33, 100)}


def computable(move_id, dex):
    return dc.computable(move_id, dex) or move_id in FIXED_LEVEL


def _record(move_id, dex):
    if move_id in FIXED_LEVEL:
        return dict(bp=0, type=dc.TY[FIXED_LEVEL[move_id]], phys=True, special=0, hits=1, acc=100, high_crit=False,
                    ko_n=True, drop_stat=0, drop=0)
    return dc.move_record(move_id, dex)


def hit_chance(att, record, dfn, weather):
    """ref.hit_chance for a given move record (so fixed-damage moves, absent from v1's records, take the same rules)."""
    from .gen3_damage import chain_modifier, modify
    acc = record['acc']
    suppressed = att['ability'] in ref._SUPPRESS or dfn['ability'] in ref._SUPPRESS
    if record['special'] == 8 and weather == 'raindance' and not suppressed:
        return 1.0
    if acc > 100:
        return 1.0
    if record['special'] == 8 and weather == 'sunnyday' and not suppressed:
        acc = 50
    mods = []
    if att['ability'] == 'compoundeyes':
        mods.append((dc.Q_COMPOUND_EYES, 4096))
    if dfn['ability'] == 'sandveil' and weather == 'sandstorm' and not suppressed:
        mods.append((dc.Q_SAND_VEIL, 4096))
    if att['ability'] == 'hustle' and record['phys']:
        mods.append((dc.Q_HUSTLE_ACC, 4096))
    final = modify(acc, chain_modifier(mods)) if mods else acc
    return float(ref._f32(min(final, 100)) / ref._f32(100.0))


def decode_row(cats, nums, text, dex, field):
    """ref.decode_row plus what v5 reads: each mon's raw ability name (ability5), Substitute and its HP."""
    row = ref.decode_row(cats, nums, text, dex)
    L = dc.LAYOUT
    tok = lambda r: text[int(r)] if 0 <= int(r) < len(text) else ''
    after = lambda t, prefix: dc.normalize_id(t[len(prefix):]) if t.startswith(prefix) else ''
    for side, lo in (('own', 1), ('opp', 7)):
        for k, d in enumerate(row[side]):
            tc, tn = cats[lo + k], nums[lo + k].astype(np.float32)
            vols = {after(tok(tc[c]), 'volatile:') for c in L['VOLATILE']}
            if side == 'own':
                d['ability5'] = after(tok(tc[L['CAT_ABILITY']]), 'belief:possible_ability:')
            else:
                rows = [int(tc[L['CAT_ABILITY'] + i]) for i in range(2)]
                first = rows[0] if rows[0] > 0 else rows[1]
                d['ability5'] = after(tok(first), 'belief:possible_ability:') if d['ab_known'] else ''
            d['sub_frac'] = np.float32(tn[field['SUB_HP_FRACTION']])
            d['substitute'] = d['active'] and 'substitute' in vols
            d['leechseed'] = d['active'] and 'leechseed' in vols
            d['yawn'] = d['active'] and 'yawn' in vols
            d['confusion'] = d['active'] and 'confusion' in vols
            d['mustrecharge'] = d['active'] and 'mustrecharge' in vols
            n = lambda name, scale: int(np.floor(ref._f32(tn[field[name]]) * ref._f32(scale) + ref._f32(0.5)))
            d['sleep_turns'] = n('SLEEP_TURNS', 5)
            d['rest_sleep'] = bool(tn[field['REST_SLEEP']] > 0.5)
            d['stall_count'] = n('STALL_COUNTER', 8) if d['active'] else 0
            d['confusion_turns'] = n('CONFUSION_TURNS', 5) if d['active'] else 0
            d['truant_loaf'] = d['active'] and bool(tn[field['TRUANT_LOAF']] > 0.5)
            if side == 'own':
                d['buckets'] = [(k, after(tok(tc[L['CAT_MOVE'] + k]), 'belief:possible_move:')) for k in range(16)
                                if int(tc[L['CAT_MOVE'] + k]) > 0 and after(tok(tc[L['CAT_MOVE'] + k]),
                                                                            'belief:possible_move:')]
            d['pp'] = [(np.float32(tn[field['OPP_MOVE_PP_OFFSET'] + k]), bool(tn[L['PP_VALID'] + k] > 0.5))
                       for k in range(16)]
            if side == 'own':
                d['possible5'] = [d['ability5']]
            else:
                rows = [int(tc[L['CAT_ABILITY'] + i]) for i in range(2)]
                d['possible5'] = [] if d['ab_known'] else [after(tok(r), 'belief:possible_ability:') for r in rows if r > 0]
            mh = max(d['max_hp'], 1)
            d['sub_hp'] = int(np.floor(ref._f32(tn[field['SUB_HP_FRACTION']]) * ref._f32(mh) + ref._f32(0.5))) \
                if d['substitute'] else mh // 4
    return row


def cell(att, move_id, dfn, weather, remaining, permanent, dex):
    """dict of v5_calc.CELL_COLUMNS for a computable, valid cell (both mons already after entry)."""
    import math
    record = _record(move_id, dex)
    fixed = move_id in FIXED_LEVEL
    suppressed = att['ability'] in ref._SUPPRESS or dfn['ability'] in ref._SUPPRESS
    weathers, _ = use_weather(record, weather, remaining, permanent, suppressed)
    w1 = weathers[0]
    mtype = FIXED_LEVEL[move_id] if fixed else dc.normalize_id(dex.move_info(move_id).type)
    types = tuple(t.capitalize() for t in dfn['types'] if t)
    eff = dex.effectiveness(mtype.capitalize(), types)
    acc = hit_chance(att, record, dfn, w1)
    if fixed:
        # blocked like any other hit (ref.rolls' rule): the type chart, a type-absorbing ability, Wonder Guard on a hit
        # that is not super effective (data/mods/gen4/abilities.ts wonderguard, inherited by Gen 3)
        immune = (eff == 0 or dc.IMMUNE_ABILITY_TYPE.get(dfn['ability']) == mtype
                  or (dfn['ability'] == 'wonderguard' and eff < 2))
        nc = c = (0 if immune else att['level'],) * 16
        pc = 0.0
    else:
        nc = ref.rolls(att, move_id, dfn, w1, dex, crit=False)
        c = ref.rolls(att, move_id, dfn, w1, dex, crit=True)
        immune = (not nc) or eff == 0
        nc, c = (nc or (0,) * 16), (c or (0,) * 16)
        pc = ref.crit_chance(att, move_id, dfn)
    hits = record['hits']
    hp = dfn['hp']
    cur = max(hp, 1)
    lo, hi, chi = nc[0] * hits, nc[-1] * hits, c[-1] * hits
    per = [(r, (1 - pc) / 16) for r in nc] + [(r, pc / 16) for r in c]

    def expect(f):
        if hits == 2:
            return sum(w1_ * w2_ * f(d1 + d2) for d1, w1_ in per for d2, w2_ in per)
        return sum(w * f(d) for d, w in per)

    expected = expect(lambda d: d)
    capped = expect(lambda d: min(d, cur))
    ceil_div = lambda a, b: min((a + b - 1) // b, 8) if b > 0 else 8
    if fixed:
        ko = ko_fixed(att, record, dfn, weather, remaining, permanent, nc[0])
    else:
        ko = ko_case(att, move_id, dfn, weather, remaining, permanent, dex, switch_in=not dfn['active'],
                     white_herb=att.get('item') == 'whiteherb')
    kon = ko[1] is not None
    sub_hp = max(dfn['sub_hp'], 1)
    if hits == 2:
        breaks = acc * sum(w1_ * w2_ for (d1, w1_) in per for (d2, w2_) in per if d1 >= sub_hp or d1 + d2 >= sub_hp)
    else:
        breaks = acc * sum(w for d, w in per if d >= sub_hp)
    num, den = RECOIL.get(move_id, (0, 1))
    recoil = 0.0
    if num and att.get('ability5') != 'rockhead':
        recoil = expect(lambda d: max(min(d, cur) * num // den, 1) if d > 0 else 0)
    pursuit = 0.0
    if move_id == 'pursuit':
        p_nc = ref.rolls(att, move_id, dfn, w1, dex, crit=False, bp_scale=2) or (0,) * 16
        p_c = ref.rolls(att, move_id, dfn, w1, dex, crit=True, bp_scale=2) or (0,) * 16
        pursuit = min(max(((1 - pc) * sum(p_nc) / 16 + pc * sum(p_c) / 16) * hits / cur, 0.0), 4.0)
    frac = lambda x: min(max(x / cur, 0.0), 4.0)
    return dict(computed=1.0, log2_eff=-3.0 if immune else float(round(math.log2(eff))), immune=float(immune),
                stab=float(mtype in att['types']), hit_chance=acc, crit_chance=pc, min_frac=frac(lo),
                expected_frac=frac(expected), max_frac=frac(hi),
                expected_frac_of_max=min(max(expected / max(dfn['max_hp'], 1), 0.0), 4.0),
                capped_expected_frac=capped / cur, crit_max_frac=frac(chi), ko1=ko[0],
                ko2=ko[1] if kon else 0.0, ko3=ko[2] if kon else 0.0, ko_n_computed=float(kon),
                hits_to_ko_min=float(ceil_div(cur, hi)), hits_to_ko_max=float(ceil_div(cur, lo)),
                breaks_sub=breaks, recoil_frac=min(max(recoil / max(att['hp'], 1), 0.0), 4.0),
                self_ko=float(record['special'] == 5), pursuit_switch_frac=pursuit, status_can_land=0.0,
                status_block_prob=0.0)


STATUS_MOVES = {'hypnosis': (1, 60), 'lovelykiss': (1, 75), 'sleeppowder': (1, 75), 'spore': (1, 100),
                'stunspore': (2, 75), 'thunderwave': (2, 100), 'willowisp': (3, 75), 'toxic': (4, 85),
                'leechseed': (5, 90), 'yawn': (6, 101)}
STATUS_BLOCKERS = {1: ('insomnia', 'vitalspirit'), 2: ('limber',), 3: ('waterveil',), 4: ('immunity',),
                   6: ('insomnia', 'vitalspirit')}


def status_cell(att, move_id, dfn, weather, sleep_blocked):
    """(status_can_land, status_block_prob, hit_chance) of a status move (point semantics)."""
    kind, acc = STATUS_MOVES[move_id]
    types = dfn['types']
    blocked = dfn.get('substitute', False)
    if kind in (1, 2, 3, 4, 6) and dfn['status'] != 'none':
        blocked = True
    if kind == 4 and ('poison' in types or 'steel' in types):
        blocked = True
    if kind == 3 and 'fire' in types:
        blocked = True
    if kind == 5 and ('grass' in types or dfn.get('leechseed', False)):
        blocked = True
    if kind == 6 and dfn.get('yawn', False):
        blocked = True
    if move_id == 'thunderwave' and 'ground' in types:
        blocked = True
    if kind in (1, 6) and sleep_blocked:
        blocked = True
    names = STATUS_BLOCKERS.get(kind, ())
    if dfn.get('ability5') in names:
        blocked = True
    maybe = (not blocked) and any(a in names for a in dfn.get('possible5', []))
    record = dict(acc=acc, special=0, phys=False)
    return float(not blocked), float(maybe), hit_chance(att, record, dfn, weather)


def ko_fixed(att, record, dfn, weather, remaining, permanent, dmg):
    """KO-in-1/2/3 of a fixed-damage move (every hit deals ``dmg``; each use's accuracy in that use's weather, as
    ko_case: Sand Veil only while a sandstorm lasts)."""
    suppressed = att['ability'] in ref._SUPPRESS or dfn['ability'] in ref._SUPPRESS
    weathers, phases = use_weather(record, weather, remaining, permanent, suppressed)
    params = ref._residual_params(dfn, weather, suppressed, switch_in=not dfn['active'])
    steps = [((dmg,) * 16, (dmg,) * 16)] * 3
    accs = [hit_chance(att, record, dfn, w) for w in weathers]
    return ko_reference_uses(dfn['hp'], steps, accs, 0.0, params, phases=phases, knock=False,
                             sticky=dfn['ability'] == 'stickyhold')


# Per-move descriptors (v5_calc.descriptors), written independently from the pinned Gen 3 rules:
# heals truncate and are at least 1 (battle.heal); Recover / Soft-Boiled / Milk Drink / Slack Off heal floor(max/2)
# and fail at full HP; Rest heals to full; Morning Sun / Synthesis / Moonlight (gen4 mod, inherited by gen3) heal
# 2/3 in sun, 1/4 in rain or sand, 1/2 otherwise, weather suppressed by Cloud Nine / Air Lock on the field; Wish
# heals floor(max/2) at the end of the next turn. Sleep Talk (gen3 mod) calls a move without the nosleeptalk or
# charge flag: in the pool, everything except Sleep Talk, Focus Punch and Solar Beam.
HEAL_HALF = ('recover', 'softboiled', 'milkdrink', 'slackoff')
HEAL_WEATHER = ('synthesis', 'morningsun', 'moonlight')
SLEEP_TALK_EXCLUDED = ('sleeptalk', 'focuspunch', 'solarbeam', 'skyattack', 'razorwind', 'skullbash', 'dig', 'fly',
                       'dive', 'bounce', 'bide', 'uproar', 'metronome', 'assist', 'mirrormove')


def descriptors(d, weather, foe_active, dex):
    """dict of v5_calc.DESC_COLUMNS per move of mon ``d`` (after entry; its first four bucket moves)."""
    out = []
    moves = [m for _, m in d.get('buckets', [])[:4]]
    talk = 'sleeptalk' in moves
    suppressed = d['ability'] in ref._SUPPRESS or (foe_active is not None and foe_active['ability'] in ref._SUPPRESS)
    w = '' if suppressed else weather
    mh = max(d['max_hp'], 1)
    missing = max(mh - d['hp'], 0)
    for k, move in d.get('buckets', [])[:4]:
        info = dex.move_info(move)
        record = _record(move, dex) if computable(move, dex) else None
        frac, valid = d['pp'][k]
        max_pp = info.max_pp if info is not None else 0
        pp = float(np.floor(np.float32(frac) * np.float32(max_pp) + np.float32(0.5))) if valid else 0.0
        chance = 0.0
        if info is not None and info.gen3_category != 'Status':
            chance = min(info.effect_chance / 100.0 * (2.0 if d.get('ability5') == 'serenegrace' else 1.0), 1.0)
        if move in HEAL_HALF:
            amount = min(max(mh // 2, 1), missing)
        elif move == 'rest':
            amount = missing
        elif move in HEAL_WEATHER:
            full = (mh * 2) // 3 if w == 'sunnyday' else mh // 2 if not w else mh // 4
            amount = min(max(full, 1), missing)
        elif move == 'wish':
            amount = max(mh // 2, 1)
        else:
            amount = 0
        out.append(dict(base_power=float(record['bp']) if record else 0.0,
                        physical=float(bool(record['phys'])) if record else 0.0,
                        priority=float(info.priority) if info is not None else 0.0, pp_left=pp,
                        secondary_chance=chance, heal_frac=amount / mh,
                        callable_by_sleep_talk=float(talk and move not in SLEEP_TALK_EXCLUDED)))
    return out


# Setup blocks (v5_calc.setup_block; dated lead decision 2026-12-03). Boosting moves of the gen3 pool and their stages
# per use, from the pinned source: data/moves.ts boosts, data/mods/gen4 (inherited by gen3) Tail Glow +2 and Curse
# (onModifyMove: a non-Ghost user gets self boosts atk +1, def +1, spe -1; a Ghost user's Curse is not a boost);
# Belly Drum onHit: fails if hp <= maxhp / 2 or atk >= 6, else directDamage(maxhp / 2) and boost({atk: 12}).
SETUP_BOOSTS = {'swordsdance': {'atk': 2}, 'calmmind': {'spa': 1, 'spd': 1}, 'bulkup': {'atk': 1, 'def': 1},
                'dragondance': {'atk': 1, 'spe': 1}, 'curse': {'atk': 1, 'def': 1, 'spe': -1}, 'tailglow': {'spa': 2},
                'bellydrum': {'atk': 12}, 'agility': {'spe': 2}}


def boost_choice(mon, offensive):
    """The first boosting move among the mon's four moves (slot order) raising Atk/SpA (offensive) or Def/SpD."""
    for move in mon.get('moves', [])[:4]:
        b = SETUP_BOOSTS.get(move)
        if not b or (move == 'curse' and 'ghost' in mon['types']):
            continue
        keys = ('atk', 'spa') if offensive else ('def', 'spd')
        if any(b.get(k, 0) > 0 for k in keys):
            return move
    return None


def boosted(mon, move, uses, stats):
    """The mon after ``uses`` uses of ``move`` (one use at a time, stages clamped to [-6, 6]); only ``stats`` move."""
    out = dict(mon, boosts=dict(mon['boosts']))
    for _ in range(uses):
        if move == 'bellydrum':
            mh = max(out['max_hp'], 1)
            if out['hp'] <= mh / 2 or out['boosts']['atk'] >= 6:
                continue
            out['hp'] -= max(mh // 2, 1)
            if 'atk' in stats:
                out['boosts']['atk'] = min(out['boosts']['atk'] + 12, 6)
            continue
        for stat in stats:
            out['boosts'][stat] = max(-6, min(6, out['boosts'][stat] + SETUP_BOOSTS[move].get(stat, 0)))
    return out


def setup_cells(att, move_id, dfn, weather, remaining, permanent, dex, *, opponent_driven):
    """The two setup blocks of one valid damage cell: {'atk_boost_*': ..., 'def_boost_*': ...} with the p_move column
    on the block driven by the opponent of the side whose cell it is (``opponent_driven``: 'def' for mine, 'atk' for
    theirs). Point semantics: p_move = 1 for a known move."""
    out = {}
    for prefix, mover, stats in (('atk_boost_', 'att', ('atk', 'spa')), ('def_boost_', 'dfn', ('def', 'spd'))):
        mon = att if mover == 'att' else dfn
        move = boost_choice(mon, prefix == 'atk_boost_')
        out[prefix + 'computed'] = float(move is not None)
        for uses in (1, 2):
            if move is None:
                vals = dict(expected_frac=0.0, ko1=0.0, ko2=0.0)
            else:
                b = boosted(mon, move, uses, stats)
                vals = cell(b, move_id, dfn, weather, remaining, permanent, dex) if mover == 'att' else \
                    cell(att, move_id, b, weather, remaining, permanent, dex)
            for name in ('expected_frac', 'ko1', 'ko2'):
                out[f'{prefix}{name}_{uses}'] = vals[name]
        if prefix.startswith(opponent_driven):
            out[prefix + 'p_move'] = float(move is not None)
    return out


# pair, mon and field scalars (v5_calc.pair_block / mon_block / field_block), point semantics, written from the pinned
# Gen 3 rules: sim/pokemon.ts getStat (stage table with Math.floor) and runEvent('ModifySpe') (battle.chainModify, then
# battle.modify once); data/mods/gen4 par (chainModify(0.25)), Swift Swim / Chlorophyll (chainModify(2) in their
# effective weather); data/mods/gen3 abilities (Shadow Tag traps every foe, Arena Trap a grounded one, Magnet Pull a
# Steel type); data/mods/gen3 slp (time = random(2, 6), -1 per attempt, Early Bird -2; Rest sets time 3); confusion
# (random(2, 6), -1 per attempt, then 1/2 to hit itself); gen4 frz (1/5 thaw); par (1/4 full paralysis); gen5 stall
# (counter 2, x2 per success, counterMax 8 in gen4); residual order sand (1), then Leftovers, Leech Seed, status (10:
# 4, 5, 6); Wish (gen4 mod) heals floor(the receiver's max HP / 2).
def _chain(mods):
    mod = 4096
    for num, den in mods:
        mod = (mod * (num * 4096 // den) + 2048) >> 12
    return mod


def speed_of(mon, weather, suppressed, stage_add=0, paralysed=None):
    stage = max(-6, min(6, mon['boosts']['spe'] + stage_add))
    table = (1, 1.5, 2, 2.5, 3, 3.5, 4)
    stat = mon['stats']['spe']
    stat = int(stat * table[stage]) if stage >= 0 else int(stat / table[-stage])
    par = mon['status'] == 'par' if paralysed is None else paralysed
    mods = [(1, 4)] if par else []
    if not suppressed and ((mon['ability'] == 'swiftswim' and weather == 'raindance')
                           or (mon['ability'] == 'chlorophyll' and weather == 'sunnyday')):
        mods.append((2, 1))
    mod = _chain(mods)
    return stat if mod == 4096 else (stat * mod + 2047) // 4096


def _speed_boost(mon):
    for move in mon.get('moves', [])[:4]:
        if SETUP_BOOSTS.get(move, {}).get('spe', 0) > 0:
            return SETUP_BOOSTS[move]['spe']
    return 0


def _traps(trapper, target):
    ab = trapper.get('ability5', '')
    grounded = 'flying' not in target['types'] and target['ability'] != 'levitate'
    return ab == 'shadowtag' or (ab == 'arenatrap' and grounded) or (ab == 'magnetpull' and 'steel' in target['types'])


def pair_cell(me, them, weather):
    """dict of v5_calc.PAIR_COLUMNS for my mon ``me`` and their mon ``them`` (both after entry, both alive)."""
    suppressed = me['ability'] in ref._SUPPRESS or them['ability'] in ref._SUPPRESS
    first = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0
    s_i, s_j = speed_of(me, weather, suppressed), speed_of(them, weather, suppressed)
    could = (not them['ab_known'] and not suppressed
             and any((a == 'swiftswim' and weather == 'raindance') or (a == 'chlorophyll' and weather == 'sunnyday')
                     for a in them.get('possible5', [])))
    return dict(p_first=first(s_i, s_j), speed_log_ratio=float(np.log(np.float32(max(s_i, 1)) / np.float32(max(s_j, 1)))),
                tie=float(s_i == s_j), speed_ability_possible=float(could),
                first_after_my_boost=first(speed_of(me, weather, suppressed, _speed_boost(me)), s_j),
                first_after_their_boost=first(s_i, speed_of(them, weather, suppressed, _speed_boost(them))),
                first_if_they_paralysed=first(s_i, speed_of(them, weather, suppressed, paralysed=True)),
                i_trap_them=float(_traps(me, them)), they_trap_me=float(_traps(them, me)))


def _end_chance(elapsed, step, values=(2, 3, 4, 5)):
    left = [t for t in values if t > elapsed * step]
    return 1.0 if not left else sum(1 for t in left if t <= (elapsed + 1) * step) / len(left)


def mon_scalars(d, raw, foes, weather, remaining, permanent, wish_pending, ko_sums):
    """dict of v5_calc.MON_COLUMNS for mon ``d`` (after entry; ``raw`` as decoded); ``foes``: the other side after
    entry; ``ko_sums``: (sum over targets of the best ko1, of the best ko2) of its outgoing cells."""
    mh = max(d['max_hp'], 1)
    hp = d['hp']
    alive = d['present'] and hp > 0
    foe = next((f for f in foes if f['active'] and f['present'] and f['hp'] > 0), None)
    suppressed = d['ability'] in ref._SUPPRESS or (foe is not None and foe['ability'] in ref._SUPPRESS)
    w = '' if suppressed else weather
    immune = any(t in d['types'] for t in ('rock', 'ground', 'steel')) or d['ability'] == 'sandveil'
    sand = lambda t: w == 'sandstorm' and not immune and (permanent or remaining > t)
    six, eight = max(mh // 16, 1), max(mh // 8, 1)
    lefties = d.get('item') == 'leftovers'
    status = d['status']

    def status_damage(t):
        if status == 'tox':
            return six * min(d['tox_stage'] + t, 15)
        return eight if status in ('psn', 'brn') else 0

    leech_in = 0
    if foe is not None and foe.get('leechseed'):
        drained = min(max(max(foe['max_hp'], 1) // 8, 1), foe['hp'])
        leech_in = -drained if foe.get('ability5') == 'liquidooze' else drained
    drain1 = min(eight, hp) if d.get('leechseed') else 0
    net = (six if lefties else 0) - (six if sand(1) else 0) - drain1 - status_damage(1) + leech_in
    faint = 0
    if alive:
        h, faint = hp, FAINT_CAP
        for t in range(1, FAINT_CAP + 1):
            if sand(t):
                h -= six
            if h > 0 and lefties:
                h = min(h + six, mh)
            if h > 0 and d.get('leechseed'):
                h -= min(eight, h)
            if h > 0:
                h -= status_damage(t)
            if h <= 0:
                faint = t
                break
    step = 2 if d.get('ability5') == 'earlybird' else 1
    e = d['sleep_turns']
    if status == 'slp':
        wake = (1.0 if 3 <= (e + 1) * step else 0.0) if d['rest_sleep'] else _end_chance(e, step)
    else:
        wake = 1.0
    conf = 1.0
    if d.get('confusion'):
        p_end = _end_chance(d['confusion_turns'], 1)
        conf = p_end + (1 - p_end) * 0.5
    acts = (wake * (0.2 if status == 'frz' else 1.0) * (0.75 if status == 'par' else 1.0) * conf
            * (0.0 if d.get('truant_loaf') or d.get('mustrecharge') else 1.0))
    protect = 1.0 / min(2 ** d['stall_count'], 8)
    wish = min(hp + max(mh // 2, 1), mh) / mh if (wish_pending and alive) else 0.0
    out = dict(residual_frac_per_turn=net / mh, residual_faint_turns=float(faint),
               leech_drain_frac=(leech_in - drain1) / mh, wish_hp_after=wish, entry_hp_frac=hp / mh,
               entry_ko=float(d['present'] and not d['active'] and raw['hp'] > 0 and hp <= 0), wake_chance=wake,
               acts_chance=acts, protect_success=protect, p_choice_band=float(d.get('item') == 'choiceband'),
               p_leftovers=float(lefties), p_lum=float(d.get('item') == 'lumberry'), def_class_entropy=0.0,
               atk_class_entropy=0.0, tail_move_mass=0.0, sum_ko1_dealt=ko_sums[0], sum_ko2_dealt=ko_sums[1])
    keep = d['present'] and raw['hp'] > 0 and d['sp_ok'] and d['max_hp'] > 0
    return out if keep else dict.fromkeys(out, 0.0)


FAINT_CAP = 16


def field_scalars(row, conflicts=None):
    """dict of v5_calc.FIELD_COLUMNS; ``conflicts``: the conflict bit per opponent slot (law lanes), or None."""
    own_alive = [m for m in row['own'] if m['present'] and m['hp'] > 0]
    opp_alive = [m for m in row['opp'] if m['present'] and m['frac'] > 0]
    unrevealed = 6 - sum(m['present'] for m in row['opp'])
    conflicts = conflicts or [False] * 6
    return dict(alive_mine=float(len(own_alive)), alive_theirs=float(len(opp_alive) + unrevealed),
                unrevealed_theirs=float(unrevealed),
                hp_total_mine=sum(m['hp'] / max(m['max_hp'], 1) for m in own_alive),
                hp_total_theirs=sum(float(m['frac']) for m in opp_alive) + unrevealed,
                conflict_active=float(sum(c and m['present'] and m['active'] for c, m in zip(conflicts, row['opp']))),
                conflict_bench=float(sum(c and m['present'] and not m['active'] for c, m in zip(conflicts, row['opp']))))


# M3 mixtures (v5_calc.defender_classes / mix): the scalar twin, from P's K1 species record itself
MIX_FIRST = ('computed', 'log2_eff', 'stab', 'min_frac', 'max_frac', 'crit_max_frac', 'hits_to_ko_min', 'hits_to_ko_max',
             'ko_n_computed', 'self_ko')


def held_item(mon, class_item, held):
    """The item a class of their mon holds now (workstream P's item-held semantics): none once no longer held (Knock
    Off, consumed, a Trick that returned nothing); the revealed item if one is revealed (a Trick swap lands here);
    else the class's own (its variants' item)."""
    if not held:
        return ''
    return mon['item'] if mon.get('rev_it') else class_item


def item_probabilities(mon, sp, lanes, held):
    """(p_choice_band, p_leftovers, p_lum) of their mon: 0 once no longer held; the revealed item with certainty;
    else the posterior lanes over the variants' items."""
    names = ('choiceband', 'leftovers', 'lumberry')
    if not held:
        return (0.0, 0.0, 0.0)
    if mon.get('rev_it'):
        return tuple(float(mon['item'] == n) for n in names)
    ex = [v for v, e in enumerate(sp['var_exists']) if e]
    return tuple(sum(float(lanes[v]) for v in ex if sp['var_item'][v] == n) for n in names)


def defender_classes(dfn, sp, lanes, *, held=True):
    """[(class id, weight, class view of ``dfn``)] for their mon from its K1 species record and posterior lanes: the
    class's Def, SpD and max HP (HP re-estimated from the public fraction), its first member's ability and item."""
    weight, rep = {}, {}
    for v, exists in enumerate(sp['var_exists']):
        if not exists:
            continue
        d = sp['var_def_class'][v]
        rep.setdefault(d, v)
        weight[d] = weight.get(d, 0.0) + float(lanes[v])
    out = []
    for d in sorted(weight):
        if weight[d] <= 0:
            continue
        rec, v = sp['def_class'][d], rep[d]
        mh = rec['max_hp']
        view = dict(dfn, stats=dict(dfn.get('stats') or {}, **{'def': rec['def'], 'spd': rec['spd'], 'hp': mh}),
                    max_hp=mh, possible5=[])
        est = int(np.floor(np.float32(dfn['frac']) * np.float32(max(mh, 1)) + np.float32(0.5)))
        view['hp'] = min(max(est, 1), max(mh, 1)) if dfn['frac'] > 0 else 0
        ability, item = sp['var_ability'][v], sp['var_item'][v]
        view['ability'] = ability if ability in dc.AB else ''
        view['ability5'] = ability
        view['item'] = held_item(dfn, item, held)
        view['ok'] = bool(dfn['ok'] and mh > 0)
        view['sub_hp'] = (int(np.floor(np.float32(dfn['sub_frac']) * np.float32(max(mh, 1)) + np.float32(0.5)))
                          if dfn.get('substitute') else max(mh, 1) // 4)
        out.append((d, weight[d], view))
    return out


def mix(cells, p_mod=None):
    """The mixture of per-class columns ``cells`` = [(weight, dict)] (valid classes only, in class order)."""
    import math
    total = sum(w for w, _ in cells)
    q = [w / total for w, _ in cells]
    first = max(range(len(cells)), key=lambda i: (q[i], -i))
    out = {}
    for name in cells[0][1]:
        if name in MIX_FIRST or name.endswith(('_computed', '_p_move')):
            out[name] = cells[first][1][name]
        else:
            out[name] = sum(qi * c[name] for qi, (_, c) in zip(q, cells))
    e = [c['expected_frac'] for _, c in cells]
    mean = sum(qi * x for qi, x in zip(q, e))
    out['env_min_frac'] = min(c['min_frac'] for _, c in cells)
    out['env_max_frac'] = max(c['max_frac'] for _, c in cells)
    out['sd_expected_frac'] = math.sqrt(max(sum(qi * (x - mean) ** 2 for qi, x in zip(q, e)), 0.0))
    out['p_mod'] = sum(qi * pm for qi, pm in zip(q, p_mod)) if p_mod is not None else 0.0
    out['truncated_mass'] = 0.0
    return out


def their_candidates(them, sp, M, R):
    """v5_calc.their_candidates for one slot: [(axis slot, pool index or None, move id, reserved, in_pool, bucket or
    None)] — the top M - R pool moves at slots 0..M-R-1, then up to R revealed moves outside them in bucket order at
    slots M-R.."""
    canon = lambda m: 'hiddenpower' if m.startswith('hiddenpower') else m
    pool = [canon(m) for m in sp['pool']]
    K = M - R
    revealed = [(k, canon(m)) for k, m in them.get('buckets', [])]
    out = []
    for p in range(min(K, len(pool))):
        bucket = next((k for k, m in revealed if m == pool[p]), None)
        out.append((p, p, pool[p], False, True, bucket))
    outside = [(k, m) for k, m in revealed if m not in pool[:K]]
    for r, (k, m) in enumerate(outside[:R]):
        p = pool.index(m) if m in pool else None
        out.append((K + r, p, m, True, p is not None, k))
    return out


def attacker_classes(them, sp, p, lanes, *, held=True):
    """[(class id, weight given the move, class view of ``them``)] for pool move p: the class's attacking stat, max HP
    where recorded (else the public estimate), its first member's ability and item."""
    weight, rep, total = {}, {}, 0.0
    for v, exists in enumerate(sp['var_exists']):
        if not exists or not sp['var_has_move'][v][p]:
            continue
        a = sp['var_atk_class'][v][p]
        rep.setdefault(a, v)
        weight[a] = weight.get(a, 0.0) + float(lanes[v])
        total += float(lanes[v])
    out = []
    for a in sorted(weight):
        if weight[a] <= 0:
            continue
        rec, v = sp['atk_class'][p][a], rep[a]
        mh = rec['max_hp'] if rec.get('max_hp') is not None else them['max_hp']
        view = dict(them, stats=dict(them.get('stats') or {}, atk=rec.get('stat', 0), spa=rec.get('stat', 0)),
                    max_hp=mh, hidden_power=rec.get('hidden_power'))
        est = int(np.floor(np.float32(them['frac']) * np.float32(max(mh, 1)) + np.float32(0.5)))
        view['hp'] = min(max(est, 1), max(mh, 1)) if them['frac'] > 0 else 0
        ability, item = sp['var_ability'][v], sp['var_item'][v]
        view['ability'] = ability if ability in dc.AB else ''
        view['ability5'] = ability
        view['item'] = held_item(them, item, held)
        out.append((a, weight[a] / total, view))
    return out


def pool_move_probability(sp, p, lanes):
    return sum(float(lanes[v]) for v, e in enumerate(sp['var_exists']) if e and sp['var_has_move'][v][p])


K_ACTIVE, K_BENCH = 3, 2     # the class budget (lead decision 2026-12-03)


def kept_classes(weights, active):
    """Positions of the classes the budget keeps: the K likeliest (ties: lowest position), K = 3 for their active."""
    k = K_ACTIVE if active else K_BENCH
    return sorted(sorted(range(len(weights)), key=lambda i: (-weights[i], i))[:k])


def mix_budget(cells, p_mod, active):
    """mix() over the kept classes; the envelope over every class; truncated_mass = the share of weight not kept."""
    kept = kept_classes([w for w, _ in cells], active)
    out = mix([cells[i] for i in kept], [p_mod[i] for i in kept])
    out['env_min_frac'] = min(c['min_frac'] for _, c in cells)
    out['env_max_frac'] = max(c['max_frac'] for _, c in cells)
    total = sum(w for w, _ in cells)
    out['truncated_mass'] = max(1.0 - sum(cells[i][0] for i in kept) / total, 0.0)
    return out
