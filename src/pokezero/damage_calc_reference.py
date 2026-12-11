"""Scalar reference for the damage-calculator layer (parity gates P and K).

Independent of the vectorized path except for the shared policy constants (which moves are computed, the
modifier rules): it decodes one observation row through the vocabulary STRINGS and the dex, builds
``gen3_damage.Gen3DamageContext`` per (attacker, move, defender, crit) and calls ``gen3_damage_rolls`` for the
16 rolls, and enumerates outcome sequences one by one (Python floats) for the KO probabilities.
"""
from __future__ import annotations

import itertools

import numpy as np

from . import damage_calc as dc
from .damage_calc import AB, LAYOUT as L, normalize_id


def _f32(x):
    return np.float32(x)


def _round32(x, scale):
    return int(np.floor(_f32(x) * _f32(scale) + _f32(0.5)))


def decode_row(cats, nums, text, dex):
    """One row (numpy [29,41] ints, [29,132] float32) -> python dicts, decoded through vocabulary strings."""
    from . import gen3_damage, tier2
    tok = lambda r: text[int(r)] if 0 <= int(r) < len(text) else ''

    def after(t, prefix):
        return normalize_id(t[len(prefix):]) if t.startswith(prefix) else ''

    def ability_name(row):
        name = after(tok(row), 'belief:possible_ability:')
        return name if name in AB else ''

    def mon(i, opponent):
        tc, tn = cats[i], nums[i].astype(np.float32)
        species = after(tok(tc[0]), 'species:')
        info = dex.species_info(species)
        status = after(tok(tc[L['CAT_STATUS']]), 'status:')
        status = status if status in dc.ST else 'none'
        types = [after(tok(tc[c]), 'type:') for c in L['CAT_TYPE']]
        vols = {after(tok(tc[c]), 'volatile:') for c in L['VOLATILE']}
        active = bool(tn[L['ACTIVE']] > 0.5)
        d = dict(species=species, sp_ok=bool(info is not None and info.base_stats), level=_round32(tn[L['LEVEL']], 100),
                 status=status, types=[t if t in dc.TY else '' for t in types], present=bool(tn[L['PRESENT']] > 0.5),
                 active=active, frac=_f32(tn[L['HP_FRACTION']]), flashfire=active and 'flashfire' in vols,
                 transformed=active and 'transform' in vols,
                 boosts={k: _round32(tn[c], 6) for k, c in zip(('atk', 'def', 'spa', 'spd', 'spe'), L['BOOST'])},
                 tox_stage=_round32(tn[L['TOXIC_STAGE']], 15))
        if not opponent:
            stats = {k: _round32(tn[c], 714) for k, c in zip(dc.HP_IVS_ORDER, L['ACTUAL'])}
            d['max_hp'] = stats['hp']
            d['hp'] = int(np.floor(d['frac'] * _f32(stats['hp']) + _f32(0.5)))
            d['stats'] = stats
            d['ability'] = ability_name(tc[L['CAT_ABILITY']])
            item = after(tok(tc[L['CAT_ITEM']]), 'belief:possible_item:')
            d['item'] = item
            d['ok'] = d['present'] and d['sp_ok'] and stats['hp'] > 0 and d['hp'] > 0 and not d['transformed']
            moves = []
            for k in range(16):
                m = after(tok(tc[L['CAT_MOVE'] + k]), 'belief:possible_move:')
                if m and int(tc[L['CAT_MOVE'] + k]) > 0:
                    moves.append(m)
            d['moves'] = moves[:4]
            d['ab_known'] = True
            return d
        ab_rows = [int(tc[L['CAT_ABILITY'] + k]) for k in range(2)]
        it_rows = [int(tc[L['CAT_ITEM'] + k]) for k in range(6)]
        rev_ab = bool(tn[L['REVEALED_ABILITY']] > 0.5)
        rev_it = bool(tn[L['REVEALED_ITEM']] > 0.5)
        known = rev_ab or sum(r > 0 for r in ab_rows) == 1
        first_ab = ab_rows[0] if ab_rows[0] > 0 else ab_rows[1]
        d['ab_known'] = known
        d['ability'] = ability_name(first_ab) if known else ''
        d['possible_abilities'] = [ability_name(r) if r > 0 else None for r in ab_rows]
        item0 = after(tok(it_rows[0]), 'belief:possible_item:')
        d['rev_it'] = rev_it
        d['item'] = item0 if rev_it else ''
        d['possible_items'] = [after(tok(r), 'belief:possible_item:') if r > 0 else None for r in it_rows]
        set_item = item0 if (rev_it or sum(r > 0 for r in it_rows) == 1) else ''
        buckets = []
        for k in range(16):
            row = int(tc[L['CAT_MOVE'] + k])
            if tn[L['PP_VALID'] + k] > 0.5:
                m = after(tok(row), 'belief:possible_move:')
                if m:
                    buckets.append((k, m))
        d['buckets'] = buckets
        d['moves'] = [m for _, m in buckets][:4]
        stats = None
        if d['sp_ok']:
            moves = tuple(m for _, m in buckets)
            stats = dict(gen3_damage.randbats_spread_details(
                info.base_stats, level=d['level'], moves=moves, item=set_item or None,
                has_physical_attack=tier2.variant_has_physical_attack(moves, dex)).stats)
        d['stats'] = stats
        d['max_hp'] = stats['hp'] if stats else 0
        est = int(np.floor(d['frac'] * _f32(d['max_hp']) + _f32(0.5)))
        d['hp'] = min(max(est, 1), max(d['max_hp'], 1)) if d['frac'] > 0 else 0
        d['ok'] = d['present'] and d['sp_ok'] and d['frac'] > 0 and d['max_hp'] > 0 and not d['transformed']
        return d

    own = [mon(1 + i, False) for i in range(6)]
    opp = [mon(7 + j, True) for j in range(6)]
    my_moves = []
    for k in range(4):
        tc, tn = cats[13 + k], nums[13 + k]
        mid = after(tok(tc[0]), 'move:')
        if mid == 'hiddenpower':
            t = after(tok(tc[L['CAT_TYPE'][0]]), 'type:')
            mid = 'hiddenpower' + t if t in dc.TY else ''
        my_moves.append((bool(tn[L['PRESENT']] > 0.5), mid))
    weather = after(tok(cats[0][L['FIELD_WEATHER']]), 'weather:')
    return dict(own=own, opp=opp, my_moves=my_moves, weather=weather if weather in dc.WX else '')


_SUPPRESS = ('cloudnine', 'airlock')


def rolls(att, move_id, dfn, weather, dex, *, crit, drop_steps=0, ability=None, item=None, dfn_ability=None,
          dfn_item=None, bp_scale=1):
    """None if not computed; () if no damage (immune); else the 16 per-hit rolls from gen3_damage_rolls."""
    from .gen3_damage import Gen3DamageContext, gen3_damage_rolls
    if not dc.computable(move_id, dex):
        return None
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
    defense_mods = []
    if d_ab == 'marvelscale' and dfn['status'] != 'none' and phys:
        defense_mods.append((1.5, 1))
    if d_item == 'souldew' and not phys and dfn['species'] in ('latias', 'latios'):
        defense_mods.append((1.5, 1))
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
    if immune:
        return ()
    return gen3_damage_rolls(context)


def hit_chance(att, move_id, dfn, weather):
    from .gen3_damage import chain_modifier, modify
    record = dc.move_record(move_id, _DEX[0])
    acc = record['acc']
    suppressed = att['ability'] in _SUPPRESS or dfn['ability'] in _SUPPRESS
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
    return float(_f32(min(final, 100)) / _f32(100.0))


_DEX = [None]


def crit_chance(att, move_id, dfn):
    record = dc.move_record(move_id, _DEX[0])
    if dfn['ability'] in ('battlearmor', 'shellarmor'):
        return 0.0
    stage = 1 + int(record['high_crit']) + (2 if att['species'] == 'farfetchd' and att['item'] == 'stick' else 0)
    return float(_f32(dc.CRIT_PROBABILITY[min(stage, 5)]))


def _residual_params(dfn, weather, suppressed, *, switch_in=False):
    mh = max(dfn['max_hp'], 1)
    six = max(mh // 16, 1)
    sand_immune = any(t in ('rock', 'ground', 'steel') for t in dfn['types']) or dfn['ability'] == 'sandveil'
    return dict(max_hp=mh, sand=six if weather == 'sandstorm' and not suppressed and not sand_immune else 0,
                heal=six, lefties=dfn['item'] == 'leftovers',
                psn=max(mh // 8, 1) if dfn['status'] in ('psn', 'brn') else 0,
                tox=six if dfn['status'] == 'tox' else 0, stage=0 if switch_in else dfn['tox_stage'])


def _residual(h, t, p, lefties):
    h -= p['sand']
    if h <= 0:
        return h, True
    if lefties:
        h = min(h + p['heal'], p['max_hp'])
    h -= p['tox'] * min(p['stage'] + t, 15) if p['tox'] else p['psn']
    return h, h <= 0


def ko_reference(hp, steps, acc, pc, params, *, phases, knock, sticky):
    """Brute-force P(KO within 1, 2, 3 uses); steps: [(nc_rolls, c_rolls)] per use."""
    def outcomes(step):
        nc, c = step
        out = [(r, acc * (1 - pc) / 16) for r in nc] + [(r, acc * pc / 16) for r in c]
        return out + [(0, 1 - acc)]

    o1, o2, o3 = (outcomes(s) for s in steps)
    removes = knock and not sticky
    ko1 = sum(w for d, w in o1 if d >= hp)
    ko2 = ko3 = 0.0
    for d1, w1 in o1:
        h = hp - d1
        lef = params['lefties'] and not (removes and d1 > 0)
        dead = h <= 0
        t = 0
        for _ in range(phases):
            if not dead:
                t += 1
                h, dead = _residual(h, t, params, lef)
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
            for _ in range(phases):
                if not dead2:
                    t2 += 1
                    h2, dead2 = _residual(h2, t2, params, lef2)
            if dead2:
                ko3 += w1 * w2
            else:
                ko3 += w1 * w2 * sum(w for d, w in o3 if d >= h2)
    return ko1, ko2, ko3


def check_row(cats, nums, text, dex, raw, b, *, ko_tolerance=2e-6):
    """Compare every damage computation of row b (raw = compute(..., want_raw=True) as numpy) with the scalar path.

    Returns (counts, mismatches, coverage).
    """
    _DEX[0] = dex
    ref = decode_row(cats[b], nums[b], text, dex)
    own, opp, weather = ref['own'], ref['opp'], ref['weather']
    my_idx, opp_idx = int(raw['my_idx'][b]), int(raw['opp_idx'][b])
    has_my, has_opp = bool(raw['has_my'][b]), bool(raw['has_opp'][b])
    me = own[my_idx] if has_my else None
    them = opp[opp_idx] if has_opp else None
    counts = dict(pairs=0, rolls=0, ko=0, hit=0)
    cover = dict(my_present=0, my_computed=0, opp_revealed=0, opp_computed=0, own_moves=0, own_computed=0)
    bad = []

    def vec_rolls(base):
        base = int(base)
        return tuple(max(base * k // 100, 1) for k in range(85, 101)) if base > 0 else ()

    def compare(kind, idx, att, move_id, dfn, valid, nc, c, acc=None, pc=None):
        counts['pairs'] += 1
        expect = None
        if att is not None and dfn is not None and att['ok'] and dfn['ok']:
            r_nc = rolls(att, move_id, dfn, weather, dex, crit=False)
            if r_nc is not None:
                expect = (r_nc, rolls(att, move_id, dfn, weather, dex, crit=True))
        got = (vec_rolls(nc), vec_rolls(c)) if valid else None
        if got != expect:
            bad.append(dict(kind=kind, idx=idx, move=move_id, got=got, expect=expect, attacker=_brief(att),
                            defender=_brief(dfn), weather=weather))
            return False
        if got is not None:
            counts['rolls'] += 32
            if acc is not None:
                ea, ec = hit_chance(att, move_id, dfn, weather), crit_chance(att, move_id, dfn)
                counts['hit'] += 1
                if abs(float(acc) - ea) > 1e-7 or abs(float(pc) - ec) > 1e-7:
                    bad.append(dict(kind=kind + '_acc_crit', idx=idx, move=move_id, got=(float(acc), float(pc)),
                                    expect=(ea, ec)))
        return got is not None

    # (1) my moves vs every opponent token
    for k, (present, mid) in enumerate(ref['my_moves']):
        if not present:
            continue
        cover['my_present'] += 1
        cover['my_computed'] += int(dc.computable(mid, dex))
        for j in range(6):
            compare('mine', (k, j), me, mid, opp[j], bool(raw['mine_valid'][b, k, j]), raw['mine']['base'][b, k, j],
                    raw['mine_c']['base'][b, k, j], raw['acc1'][b, k, j], raw['pc1'][b, k, j])
    # (2) every opponent token's first four revealed moves vs every own token
    for j in range(6):
        att = opp[j]
        if not att['present']:
            continue
        for slot, mid in enumerate(att['moves']):
            cover['opp_revealed'] += 1
            cover['opp_computed'] += int(dc.computable(mid, dex))
            if int(raw['opp_moves4'][b, j, slot]) == 0:
                bad.append(dict(kind='compact', idx=(j, slot), move=mid))
                continue
            for i in range(6):
                compare('theirs', (j, slot, i), att, mid, own[i], bool(raw['theirs_valid'][b, j, slot, i]),
                        raw['theirs']['base'][b, j, slot, i], raw['theirs_c']['base'][b, j, slot, i],
                        raw['acc2'][b, j, slot, i], raw['pc2'][b, j, slot, i])
    # (3) own moves (self_moves) vs the opponent active
    for i in range(6):
        for slot, mid in enumerate(own[i]['moves']):
            cover['own_moves'] += 1
            cover['own_computed'] += int(dc.computable(mid, dex))
            compare('own', (i, slot), own[i], mid, them, bool(raw['s_valid'][b, i, slot]),
                    raw['s_dmg']['base'][b, i, slot], raw['s_dmg_c']['base'][b, i, slot],
                    raw['acc_s'][b, i, slot], raw['pc_s'][b, i, slot])
    # (K) KO probabilities: my moves vs the opponent active; its moves vs every own token
    ko1_a, ko2_a, ko3_a, kon_a, a_valid = (raw['ko_a'][n][b] for n in range(5))
    for k, (present, mid) in enumerate(ref['my_moves']):
        if not (present and bool(a_valid[k])):
            continue
        exp = _ko_case(me, mid, them, weather, dex)
        got = (float(ko1_a[k]), float(ko2_a[k]) if kon_a[k] else None, float(ko3_a[k]) if kon_a[k] else None)
        counts['ko'] += 1
        if not _ko_close(got, exp, ko_tolerance):
            bad.append(dict(kind='ko_mine', idx=k, move=mid, got=got, expect=exp, attacker=_brief(me),
                            defender=_brief(them), weather=weather))
    ko1_t, ko2_t, ko3_t, kon_t, t_valid = (raw['ko_t'][n][b] for n in range(5))
    if them is not None:
        for slot, mid in enumerate(them['moves']):
            for i in range(6):
                if not bool(t_valid[slot, i]):
                    continue
                exp = _ko_case(them, mid, own[i], weather, dex, switch_in=not own[i]['active'])
                got = (float(ko1_t[slot, i]), float(ko2_t[slot, i]) if kon_t[slot, i] else None,
                       float(ko3_t[slot, i]) if kon_t[slot, i] else None)
                counts['ko'] += 1
                if not _ko_close(got, exp, ko_tolerance):
                    bad.append(dict(kind='ko_theirs', idx=(slot, i), move=mid, got=got, expect=exp,
                                    attacker=_brief(them), defender=_brief(own[i]), weather=weather))
    return counts, bad, cover


def _ko_case(att, move_id, dfn, weather, dex, *, switch_in=False):
    record = dc.move_record(move_id, dex)
    acc, pc = hit_chance(att, move_id, dfn, weather), crit_chance(att, move_id, dfn)
    steps = [(rolls(att, move_id, dfn, weather, dex, crit=False, drop_steps=s),
              rolls(att, move_id, dfn, weather, dex, crit=True, drop_steps=s)) for s in range(3)]
    if record['hits'] == 2:
        nc, c = steps[0]
        hp = max(dfn['hp'], 1)
        if not nc:
            return (0.0, None, None)
        per = [(r, (1 - pc) / 16) for r in nc] + [(r, pc / 16) for r in c]
        ko1 = acc * sum(w1 * w2 for (d1, w1), (d2, w2) in itertools.product(per, per) if d1 >= hp or d1 + d2 >= hp)
        return (ko1, None, None)
    suppressed = att['ability'] in _SUPPRESS or dfn['ability'] in _SUPPRESS
    sun = weather == 'sunnyday' and not suppressed
    phases = 2 if record['special'] == 6 or (record['special'] == 3 and not sun) else 1
    params = _residual_params(dfn, weather, suppressed, switch_in=switch_in)
    steps = [(nc or (0,) * 16, c or (0,) * 16) for nc, c in steps]   # immune: every hit deals 0
    ko = ko_reference(dfn['hp'], steps, acc, pc, params, phases=phases, knock=record['special'] == 7,
                      sticky=dfn['ability'] == 'stickyhold')
    return (ko[0], ko[1], ko[2]) if record['ko_n'] else (ko[0], None, None)


def _ko_close(got, exp, tol):
    for g, e in zip(got, exp):
        if (g is None) != (e is None):
            return False
        if g is not None and abs(g - e) > tol:
            return False
    return True


def _brief(d):
    if d is None:
        return None
    keep = ('species', 'level', 'status', 'types', 'ability', 'item', 'boosts', 'hp', 'max_hp', 'stats', 'ok',
            'moves', 'tox_stage', 'flashfire')
    return {k: d.get(k) for k in keep if k in d}
