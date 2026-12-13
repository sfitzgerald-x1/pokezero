"""Two functions of the extended v5 namespace (damage_calc_extension.extended_calculators): v5_calc.cell_block and
v5_calc.mix, each with the lines marked '# extension' added and nothing else changed
(tests/test_damage_calc_extension.py checks this against the source). Only their code is used: it runs bound to the extended namespace's globals (``dc``
there is the extended damage_calc namespace), never to this module's, so the names they read are not defined here.

- cell_block: with Damp on either side Explosion and Self-Destruct fail, so self_ko is 0 (the extended damage already
  makes the hit immune). Damp's code is the first ability code after damage_calc.ABILITIES
  (damage_calc_extension.AB['damp']).
- mix: self_ko is taken from the likeliest class (a point column) only while every evaluated class agrees on it; when
  classes differ (Damp in some of them) it is the weighted mean, the probability that the user faints. While they
  agree the plain value is kept unchanged.
"""
# ruff: noqa: F821
from __future__ import annotations


def cell_block(o, T, att, mv, dfn, weather, valid, a3=None):
    """Columns (CELL_COLUMNS, each shaped like ``valid``) of the cells att x mv x dfn (dicts broadcasting to it).
    ``a3`` (A3's budgets) evaluates KO-in-3 and the two-hit expectations only where they are read and undecided."""
    shape = tuple(valid.shape)
    bc = lambda d: {k: o.broadcast_to(v, shape) for k, v in d.items()}
    att, mv, dfn = bc(att), bc(mv), bc(dfn)
    W, rem, perm = (o.broadcast_to(weather[k], shape) for k in ('code', 'remaining', 'permanent'))
    sup = dc._is(att['ability'], dc.SUPPRESSORS) | dc._is(dfn['ability'], dc.SUPPRESSORS)
    weathers, phases = use_weather(o, mv, W, rem, perm, sup)
    flags, bases = use_bases(o, T, att, mv, dfn, weathers, att['white_herb'])
    accs = use_accuracy(o, mv, att, dfn, weathers, sup)
    fixed = mv['fixed_level']
    immune = _immune(flags, fixed)
    fixed_dmg = o.where(immune, 0, att['level'])
    pc = o.where(fixed, 0.0, dc.crit_chance(o, mv, att, dfn))
    steps = [(nc_, c_, fixed, fixed_dmg) for nc_, c_ in bases]
    tgt = dc._target(o, {k: dfn[k] for k in TARGET_KEYS}, W, sup)
    knockoff, sticky = mv['special'] == 7, dfn['ability'] == dc.AB['stickyhold']
    kon = mv['ko_n'] & valid
    if a3 is None:
        _, ko2, ko3 = ko_uses(o, steps, accs, pc, tgt, knockoff=knockoff, sticky=sticky, phases=phases)
    else:
        _, ko2, _ = ko_uses(o, steps[:2], accs[:2], pc, tgt, knockoff=knockoff, sticky=sticky, phases=phases)
        ko3 = a3_ko3(o, steps, accs, pc, tgt, knockoff, sticky, phases, kon, a3)
    nc, c = bases[0]
    hits = mv['hits']
    hp = dfn['hp']
    cur = o.maximum(hp, 1)
    curf = o.f32(cur)
    ko1 = o.where(fixed, accs[0] * o.f32(fixed_dmg >= hp), dc.single_ko1(o, nc, c, accs[0], pc, hp, hits))
    lo = o.where(fixed, fixed_dmg, dc.roll(o, nc, 85) * hits)
    hi = o.where(fixed, fixed_dmg, dc.roll(o, nc, 100) * hits)
    chi = o.where(fixed, fixed_dmg, dc.roll(o, c, 100) * hits)
    per = _per_hit(o, nc, c, fixed, fixed_dmg)
    expected = _expect(o, lambda d, n: d, per, pc, hits, need=valid, a3=a3)
    capped = _expect(o, lambda d, n, cur: o.minimum(d, _trail(o, cur, n)), per, pc, hits, (cur,), need=valid, a3=a3)
    # Substitute: P(the hit breaks the defender's Substitute, or a fresh one of floor(max HP / 4))
    sub_hp = o.maximum(dfn['sub_hp'], 1)
    breaks = o.where(fixed, accs[0] * o.f32(fixed_dmg >= sub_hp), dc.single_ko1(o, nc, c, accs[0], pc, sub_hp, hits))
    # Recoil (data/moves.ts recoil: [num, den] of the damage dealt, at least 1; Rock Head: none) as a fraction of the
    # attacker's current HP, expected given a hit
    num, den = mv['recoil_num'], o.maximum(mv['recoil_den'], 1)
    # recoil only when damage was dealt (data/mods/gen3 scripts: `if (move.totalDamage)`)
    recoil_of = lambda d, n, cur, num, den: o.where(d > 0, o.maximum(dc._fdiv(
        o.minimum(d, _trail(o, cur, n)) * _trail(o, num, n), _trail(o, den, n)), 1), 0)
    recoiled = (num > 0) & (att['ability5'] != AB5['rockhead'])
    recoil = o.where(recoiled, _expect(o, recoil_of, per, pc, hits, (cur, num, den), need=valid & recoiled, a3=a3),
                     0.0)
    # Pursuit onto a switching target: base power doubled (data/mods/gen3 pursuit basePowerCallback)
    pursuit = mv['pursuit']
    _, (p_nc, p_c) = _pursuit_bases(o, T, att, mv, dfn, weathers[0], pursuit)
    p_exp = ((1.0 - pc) * dc.mean_roll(o, p_nc) + pc * dc.mean_roll(o, p_c)) * o.f32(hits)
    frac = lambda x: o.clip(o.f32(x) / curf, 0.0, 4.0)
    ceil_div = lambda a, b: o.where(b > 0, o.minimum(dc._fdiv(a + b - 1, o.maximum(b, 1)), HITS_CAP), HITS_CAP)
    cols = dict(
        computed=o.f32(valid), log2_eff=o.where(immune, -3.0, o.f32(flags['eff_e'])), immune=o.f32(immune),
        stab=o.f32(flags['stab']), hit_chance=accs[0], crit_chance=pc, min_frac=frac(lo),
        expected_frac=o.clip(expected / curf, 0.0, 4.0), max_frac=frac(hi),
        expected_frac_of_max=o.clip(expected / o.f32(o.maximum(dfn['max_hp'], 1)), 0.0, 4.0),
        capped_expected_frac=capped / curf, crit_max_frac=frac(chi),
        ko1=ko1, ko2=o.where(kon, ko2, 0.0), ko3=o.where(kon, ko3, 0.0), ko_n_computed=o.f32(kon),
        hits_to_ko_min=o.f32(ceil_div(cur, hi)), hits_to_ko_max=o.f32(ceil_div(cur, lo)),
        breaks_sub=breaks, recoil_frac=o.clip(recoil / o.f32(o.maximum(att['hp'], 1)), 0.0, 4.0),
        self_ko=o.f32(mv['special'] == 5), pursuit_switch_frac=o.where(pursuit, o.clip(p_exp / curf, 0.0, 4.0), 0.0),
        status_can_land=0.0 * curf, status_block_prob=0.0 * curf)
    # Damp on either side: Explosion and Self-Destruct fail, so the user does not faint  # extension
    damp = (att['ability'] == len(dc.ABILITIES)) | (dfn['ability'] == len(dc.ABILITIES))  # extension
    cols['self_ko'] = o.where(damp, 0.0, cols['self_ko'])  # extension
    return {k: o.where(valid, o.f32(v), 0.0) for k, v in cols.items()}


def mix(o, cols, q, valid, p_mod=None):
    """Reduce per-class columns [..., C] to the mixture [...]: weights q renormalised over the valid classes; the
    likeliest class (ties: lowest index) gives the point columns (MIX_FIRST); probabilities and expectations are weighted
    means; env_min/max_frac span the classes with weight > 0; sd_expected_frac is the between-class standard deviation
    of expected_frac; setup columns mix like their cell's (computed and p_move from the likeliest class)."""
    qv = o.where(valid, q, 0.0)
    total = _seq_sum(o, qv)
    ok = total > 0
    qn = qv / o.maximum(total, 1e-30)[..., None]
    C = qn.shape[-1]
    top = o.amax(qn, -1)
    found, sel = top < 0, []
    for c in range(C):                      # the likeliest class, lowest index on ties
        hit = (qn[..., c] == top) & ~found
        sel.append(hit)
        found = found | hit
    is_first = o.stack(sel, -1)
    pick = lambda x: _seq_sum(o, o.where(is_first, o.f32(x), 0.0))
    mean = lambda x: _seq_sum(o, qn * o.f32(x))
    big = 1e30
    live = qn > 0
    out = {}
    for name, x in cols.items():
        if name in MIX_FIRST or name.endswith(('_computed', '_p_move')):
            out[name] = pick(x)
        else:
            out[name] = mean(x)
    # self_ko: the likeliest class's while every class agrees, else P(the user faints)  # extension
    if 'self_ko' in cols:  # extension
        ko = o.f32(cols['self_ko'])  # extension
        varies = o.amax(o.where(live, ko, -big), -1) != -o.amax(o.where(live, -ko, -big), -1)  # extension
        out['self_ko'] = o.where(varies, mean(ko), out['self_ko'])  # extension
    e = o.f32(cols['expected_frac'])
    ebar = mean(e)
    out['env_min_frac'] = o.where(ok, -o.amax(o.where(live, -o.f32(cols['min_frac']), -big), -1), 0.0)
    out['env_max_frac'] = o.where(ok, o.amax(o.where(live, o.f32(cols['max_frac']), -big), -1), 0.0)
    var = _seq_sum(o, qn * (e - ebar[..., None]) * (e - ebar[..., None]))
    out['sd_expected_frac'] = o.maximum(var, 0.0) ** 0.5
    out['p_mod'] = mean(p_mod) if p_mod is not None else 0.0 * ebar
    out['truncated_mass'] = 0.0 * ebar
    return {k: o.where(ok, o.f32(v), 0.0) for k, v in out.items()}, ok
