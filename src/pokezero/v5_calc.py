"""v5 inputs calculator (``pokezero.v5_calc.2``): the move x mon pair tensors and the rule-arithmetic inventory.

Contract: PREREG-M-I v2 (K2) in the calc-v2-matrix-20261203 reports folder. This module reuses the verified kernels
of the v1 layer (``pokezero.damage_calc``: the Gen 3 damage chain, rolls, accuracy, crit, residual phases) and adds
only what v5 changes, each change with a counterpart in ``pokezero.v5_calc_reference``:

- per-use weather in the repeated-use (KO-in-2/3) enumeration: Gen 3 ability weather is permanent, move weather
  lasts while its remaining turns exceed the end-of-turn phases elapsed since the decision;
- White Herb: while held, the first self-drop of a repeated self-dropping move is restored (use 2 undropped);
- per-use accuracy and per-gap residual phases (Thunder's accuracy and Solar Beam's charge follow each use's weather).

One implementation over ``damage_calc``'s NumpyOps / TorchOps / JaxOps.
"""
from __future__ import annotations

import numpy as np

from . import damage_calc as dc

# .2 (2026-12-03): fixed-damage moves (Seismic Toss, Night Shade) take the hit's type immunity and Wonder Guard, and a
# landed hit deals at least 1; checkpoints and archives declared under .1 are refused on load (check_declaration)
VERSION = 'pokezero.v5_calc.2'
STEPS = 3   # uses enumerated by KO-in-n


def use_weather(o, mv, weather, remaining, permanent, suppressed, steps=STEPS):
    """The weather each use u = 1..steps sees and the end-of-turn phases that follow it.

    ``remaining``: move-weather turns left at the decision (the bridge's ``weatherState.duration``, observation numeric
    46 x 5); ``permanent``: ability weather (numeric 47). Weather is active at a use iff it is permanent or
    ``remaining`` exceeds the phases elapsed since the decision. Returns ([weather per use], [phases after each use]).
    """
    weathers, phases = [], []
    elapsed = 0 * remaining
    for _ in range(steps):
        active = permanent | (remaining > elapsed)
        w = o.where(active, weather, 0)
        ph = dc._phases(o, mv, w, suppressed)
        weathers.append(w)
        phases.append(ph)
        elapsed = elapsed + ph
    return weathers, phases


def use_bases(o, T, att, mv, dfn, weathers, white_herb, steps=STEPS):
    """One damage() call for (non-crit, crit) x uses on a trailing axis, each use with its own weather and self-drops.

    Self-drops before use u: u, or max(u - 1, 0) while a White Herb is held (it restores the first drop).
    Returns (flags of the first use, [(base_nc, base_c) per use]).
    """
    n = 2 * steps
    crit = o.constant(('crit', n), lambda: np.arange(n) % 2 == 1)
    plain = o.constant(('drop', n), lambda: (np.arange(n) // 2).astype(np.int32))
    herb = o.constant(('herbdrop', n), lambda: np.maximum(np.arange(n) // 2 - 1, 0).astype(np.int32))
    drops = o.where(white_herb[..., None], herb, plain)
    w = o.stack([weathers[u] for u in range(steps) for _ in range(2)], -1)
    last = lambda d: {k: v[..., None] for k, v in d.items()}
    out = dc.damage(o, T, last(att), last(mv), last(dfn), w, crit=crit, drop_steps=drops)
    base = out['base']
    pairs = [(base[..., 2 * s], base[..., 2 * s + 1]) for s in range(steps)]
    flags = {k: v[..., 0] for k, v in out.items() if k != 'base'}
    return flags, pairs


def use_accuracy(o, mv, att, dfn, weathers, suppressed):
    return [dc.hit_chance(o, mv, att, dfn, w, suppressed) for w in weathers]


def _outcomes(o, step):
    """33 outcomes of one use (16 rolls, 16 crit rolls, miss); a fixed-damage move deals its fixed damage on a hit."""
    nc, c = step[:2]
    out = dc._outcomes(o, (nc, c))
    if len(step) == 2:
        return out
    fixed, dmg = step[2:]
    hit = o.broadcast_to(dmg[..., None], tuple(dmg.shape) + (32,))
    return o.where(fixed[..., None], o.concat([hit, 0 * dmg[..., None]], -1), out)


def _hit_prob(o, step, acc, pc, x):
    nc, c = step[:2]
    p = dc._hit_prob(o, (nc, c), acc, pc, x)
    if len(step) == 2:
        return p
    fixed, dmg = step[2:]
    extra = len(x.shape) - len(nc.shape)
    r = lambda v: o.reshape(v, tuple(v.shape) + (1,) * extra)
    return o.where(r(fixed), r(acc) * o.f32(r(dmg) >= x), p)


def ko_uses(o, steps, accs, pc, tgt, *, knockoff, sticky, phases):
    """Exact P(KO within 1, 2, 3 uses) of a single-hit move: v1's 32-outcome enumeration with a per-use accuracy
    and per-gap phases (``phases[0]`` between uses 1 and 2, ``phases[1]`` between uses 2 and 3). A step is
    (base_nc, base_c) or (base_nc, base_c, fixed_mask, fixed_damage). With two steps, KO-in-3 is None."""
    def weights(acc):
        w_nc = acc * (1.0 - pc) / 16.0
        w_c = acc * pc / 16.0
        return o.stack([w_nc] * 16 + [w_c] * 16 + [1.0 - acc], -1)

    w1, w2 = weights(accs[0]), weights(accs[1])
    landed = o.arange(33) < 32
    h0 = tgt['hp']
    ko1 = _hit_prob(o, steps[0], accs[0], pc, h0)
    v1 = _outcomes(o, steps[0])
    h1 = h0[..., None] - v1
    dead1 = h1 <= 0
    knock = knockoff & ~sticky
    lef1 = tgt['lefties'][..., None] & ~(knock[..., None] & landed)
    tg1 = {k: v[..., None] for k, v in tgt.items()}
    h1, dead1 = dc._phase_block(o, h1, dead1, tg1, lef1, (phases[0] >= 2)[..., None])
    ko2 = o.sum(w1 * o.where(dead1, 1.0, _hit_prob(o, steps[1], accs[1], pc, o.maximum(h1, 1))), -1)
    if len(steps) < 3:
        return ko1, ko2, None
    v2 = _outcomes(o, steps[1])
    h2 = h1[..., :, None] - v2[..., None, :]
    dead2 = dead1[..., :, None] | (h2 <= 0)
    lef2 = lef1[..., :, None] & ~(knock[..., None, None] & landed)
    tg2 = {k: v[..., None, None] for k, v in tgt.items()}
    tg2['tox_stage'] = tg2['tox_stage'] + phases[0][..., None, None]
    h2, dead2 = dc._phase_block(o, h2, dead2, tg2, lef2, (phases[1] >= 2)[..., None, None])
    p3 = _hit_prob(o, steps[2], accs[2], pc, o.maximum(h2, 1))
    ko3 = o.sum(o.sum(w1[..., :, None] * w2[..., None, :] * o.where(dead2, 1.0, p3), -1), -1)
    return ko1, ko2, ko3


def repeated_use_ko(o, T, att, mv, dfn, tgt, weather, remaining, permanent, suppressed, white_herb):
    """KO-in-1/2/3 of one move with per-use weather, accuracy, phases and White Herb (the v5 KO-in-n semantics)."""
    weathers, phases = use_weather(o, mv, weather, remaining, permanent, suppressed)
    _, steps = use_bases(o, T, att, mv, dfn, weathers, white_herb)
    accs = use_accuracy(o, mv, att, dfn, weathers, suppressed)
    pc = dc.crit_chance(o, mv, att, dfn)
    return ko_uses(o, steps, accs, pc, tgt, knockoff=mv['special'] == 7, sticky=dfn['ability'] == dc.AB['stickyhold'],
                   phases=phases)


# ----------------------------------------------------------------------------------------------------------------------
# Tables and layout (v1's tables plus v5's extras; the Showdown source is the build input of v1's build_tables)

V5_TABLE_DTYPES = dict(ab5=np.int32, it_whiteherb=np.bool_, mv_fixed_level=np.bool_, mv_pursuit=np.bool_, mv_recoil_num=np.int32,
                       mv_recoil_den=np.int32, vol_substitute=np.bool_, mv_status_kind=np.int32, mv_status_acc=np.int32,
                       mv_status_ground=np.bool_, vol_leechseed=np.bool_, vol_yawn=np.bool_, mv_priority=np.int32,
                       mv_maxpp=np.int32, mv_effect_chance=np.int32, mv_heal_kind=np.int32, mv_no_sleeptalk=np.bool_,
                       mv_sleeptalk=np.bool_, mv_boost_atk=np.int32, mv_boost_def=np.int32, mv_boost_spa=np.int32,
                       mv_boost_spd=np.int32, mv_boost_spe=np.int32, mv_curse=np.bool_, it_lum=np.bool_,
                       vol_confusion=np.bool_, vol_mustrecharge=np.bool_, mv_key=np.int32)
# Recovery kinds for heal_frac: 1 half max HP (Recover, Soft-Boiled, Milk Drink, Slack Off), 2 Rest (to full),
# 3 weather-scaled (Synthesis, Morning Sun, Moonlight: sun 2/3, none 1/2, other weather 1/4), 4 Wish (half max HP, next turn)
HEAL_KINDS = {'recover': 1, 'softboiled': 1, 'milkdrink': 1, 'slackoff': 1, 'rest': 2, 'synthesis': 3, 'morningsun': 3,
              'moonlight': 3, 'wish': 4}
# Boosting moves of the gen3 pool: stages per use (pinned data/moves.ts; data/mods/gen4, inherited by gen3: Tail Glow
# +2, Curse). Curse boosts only a non-Ghost user (atk +1, def +1, spe -1; onTryHit). Belly Drum (onHit, `boost({atk:
# 12})`): fails at HP <= max/2 or Atk >= +6, else costs floor(max/2) HP and sets Atk to +6. Amnesia, Barrier, Acid Armor,
# Cosmic Power, Iron Defense and Growth are not in the gen3 pool.
SETUP_BOOSTS = {'swordsdance': dict(atk=2), 'calmmind': dict(spa=1, spd=1), 'bulkup': dict(atk=1, def_=1),
                'dragondance': dict(atk=1, spe=1), 'curse': dict(atk=1, def_=1, spe=-1), 'tailglow': dict(spa=2),
                'bellydrum': dict(atk=12), 'agility': dict(spe=2)}
# Gen 3 Sleep Talk cannot call these (two-turn moves and the nosleeptalk set)
NO_SLEEPTALK = frozenset({'sleeptalk', 'focuspunch', 'solarbeam', 'skyattack', 'razorwind', 'skullbash', 'dig', 'fly',
                          'dive', 'bounce', 'bide', 'uproar', 'metronome', 'assist', 'mirrormove'})
# Gen 3 pool facts v1 does not table (pinned data/moves.ts, checked by tests/test_v5_calc against the Showdown source):
FIXED_LEVEL = {'seismictoss': 'fighting', 'nightshade': 'ghost'}   # damage = the user's level; type immunity applies
RECOIL = {'doubleedge': (33, 100), 'volttackle': (33, 100)}       # recoil: [33, 100] of the damage dealt
# Status moves of the pool whose applicability v5 reports: (kind, Gen 3 accuracy; 101 = never misses), pinned
# data/moves.ts with the gen3-gen8 mod overrides (Hypnosis 60 gen3, Toxic 85 gen4, Will-O-Wisp 75 gen5, Thunder Wave
# 100 gen6). Kinds: 1 sleep, 2 paralysis, 3 burn, 4 toxic, 5 Leech Seed, 6 Yawn.
STATUS_MOVES = {'hypnosis': (1, 60), 'lovelykiss': (1, 75), 'sleeppowder': (1, 75), 'spore': (1, 100),
                'stunspore': (2, 75), 'thunderwave': (2, 100), 'willowisp': (3, 75), 'toxic': (4, 85),
                'leechseed': (5, 90), 'yawn': (6, 101)}
STATUS_KINDS = ('', 'sleep', 'paralysis', 'burn', 'toxic', 'leechseed', 'yawn')
# Abilities v5 reads beyond v1's 26 (codes continue after dc.ABILITIES; table ``ab5`` maps every row, v1's included)
V5_ABILITIES = dc.ABILITIES + ('rockhead', 'serenegrace', 'shielddust', 'earlybird', 'liquidooze', 'immunity',
                               'insomnia', 'vitalspirit', 'limber', 'waterveil', 'magmaarmor', 'owntempo', 'arenatrap',
                               'magnetpull', 'shadowtag')
AB5 = {name: i for i, name in enumerate(V5_ABILITIES)}
FIELD_NUMERIC = ('SELF_HAZARDS', 'OPP_HAZARDS', 'WEATHER_TURNS', 'WEATHER_PERMANENT', 'SUB_HP_FRACTION',
                 'SLEEP_CLAUSE_BLOCKS_SELF', 'SLEEP_CLAUSE_BLOCKS_OPP', 'OPP_MOVE_PP_OFFSET', 'SLEEP_TURNS', 'REST_SLEEP',
                 'STALL_COUNTER', 'CONFUSION_TURNS', 'TRUANT_LOAF', 'SELF_WISH_PENDING', 'OPP_WISH_PENDING')
CONFLICT_LANE = 131   # tokens 23-28 (K1): the posterior's sticky conflict bit per opponent slot
# Workstream P's item-held bit (P at 9a74e25a4): on the opponent tokens 7-12 the v4 numeric column of
# showdown.NUMERIC_ITEM_HELD holds 1 while the mon publicly holds an item and 0 once it publicly holds nothing (Knock Off,
# a Trick that returned nothing, a consumed item; 0 on absent tokens); a Trick swap that received an item keeps 1, the
# item in REVEALED_ITEM and the bucket. Written only under set_posterior_law (2 or 3); the same column is the field
# token's OPP_ITEMS_REMOVED_CREDIT, never read here. Read only when the run's tables carry LAW_HELD_KEY (a declared law):
# HELD 0 -> no item; HELD 1 and REVEALED_ITEM 1 -> the bucket item; HELD 1 and REVEALED_ITEM 0 -> P(item) from lanes.


def _held_item_column():
    from pokezero import showdown as s
    return s.v4_numeric_index(s.NUMERIC_ITEM_HELD)


HELD_ITEM_COLUMN = _held_item_column()
LAW_HELD_KEY = 'law.held'
_FIELD_CACHE = {}


def build_tables(tokens, dex, *, rows=None):
    """(tables, meta): v1's per-category-row tables plus v5's (``extend_tables``)."""
    tables, meta = dc.build_tables(tokens, dex, rows=rows)
    return extend_tables(tables, meta['text'], dex), meta


def extend_tables(tables, text, dex):
    """v1's tables plus v5's extra rows-keyed tables, from the vocabulary text (row -> token string) and the dex."""
    tables = {k: np.array(v, copy=True) for k, v in tables.items()}
    V = len(tables['it'])
    name = lambda r: dc.normalize_id(text[r].rsplit(':', 1)[-1])
    is_kind = lambda r, *kinds: text[r].startswith(kinds)
    tables['it_whiteherb'] = np.array([is_kind(r, 'item:', 'belief:possible_item:') and name(r) == 'whiteherb'
                                       for r in range(V)], np.bool_)
    tables['ab5'] = np.array([AB5.get(name(r), 0) if is_kind(r, 'belief:possible_ability:') else 0 for r in range(V)],
                             np.int32)
    tables['vol_leechseed'] = np.array([is_kind(r, 'volatile:') and name(r) == 'leechseed' for r in range(V)], np.bool_)
    tables['vol_yawn'] = np.array([is_kind(r, 'volatile:') and name(r) == 'yawn' for r in range(V)], np.bool_)
    tables['vol_substitute'] = np.array([is_kind(r, 'volatile:') and name(r) == 'substitute' for r in range(V)], np.bool_)
    tables['it_lum'] = np.array([is_kind(r, 'item:', 'belief:possible_item:') and name(r) == 'lumberry' for r in range(V)],
                                np.bool_)
    for vol in ('confusion', 'mustrecharge'):
        tables['vol_' + vol] = np.array([is_kind(r, 'volatile:') and name(r) == vol for r in range(V)], np.bool_)
    # one key per move across the action ('move:') and belief ('belief:possible_move:') rows, typed Hidden Power
    # folded into the generic one, so an action token finds its move among the active's compacted moves
    keys = {}
    tables['mv_key'] = np.zeros(V, np.int32)
    for r in range(V):
        if is_kind(r, 'move:', 'belief:possible_move:'):
            move = name(r)
            move = 'hiddenpower' if move.startswith('hiddenpower') else move
            tables['mv_key'][r] = keys.setdefault(move, len(keys) + 1)
    for key in ('mv_fixed_level', 'mv_pursuit', 'mv_recoil_num', 'mv_recoil_den', 'mv_status_kind', 'mv_status_acc',
                'mv_status_ground', 'mv_priority', 'mv_maxpp', 'mv_effect_chance', 'mv_heal_kind', 'mv_no_sleeptalk',
                'mv_sleeptalk', 'mv_boost_atk', 'mv_boost_def', 'mv_boost_spa', 'mv_boost_spd', 'mv_boost_spe',
                'mv_curse'):
        tables[key] = np.zeros(V, V5_TABLE_DTYPES[key])
    for r in range(V):
        if not is_kind(r, 'move:', 'belief:possible_move:'):
            continue
        move = name(r)
        tables['mv_pursuit'][r] = move == 'pursuit'
        info = dex.move_info(move)
        if info is not None:
            tables['mv_priority'][r] = int(info.priority)
            tables['mv_maxpp'][r] = int(info.max_pp)
            # secondary-effect chance of a damaging move (a status move's effect is its primary)
            tables['mv_effect_chance'][r] = int(info.effect_chance) if info.gen3_category != 'Status' else 0
        for stat, value in SETUP_BOOSTS.get(move, {}).items():
            tables['mv_boost_' + stat.rstrip('_')][r] = value
        tables['mv_curse'][r] = move == 'curse'
        tables['mv_heal_kind'][r] = HEAL_KINDS.get(move, 0)
        tables['mv_no_sleeptalk'][r] = move in NO_SLEEPTALK
        tables['mv_sleeptalk'][r] = move == 'sleeptalk'
        if move in STATUS_MOVES:
            tables['mv_status_kind'][r], tables['mv_status_acc'][r] = STATUS_MOVES[move]
            tables['mv_status_ground'][r] = move == 'thunderwave'   # Electric: a Ground target is immune by type
        if move in RECOIL:
            tables['mv_recoil_num'][r], tables['mv_recoil_den'][r] = RECOIL[move]
        if move in FIXED_LEVEL:   # v1 does not compute fixed damage; v5 does (Seismic Toss: 11 species in the pool)
            tables['mv_fixed_level'][r] = True
            tables['mv_computed'][r] = True
            tables['mv_type'][r] = dc.TY[FIXED_LEVEL[move]]
            tables['mv_phys'][r] = True
            tables['mv_bp'][r] = 0
            tables['mv_acc'][r] = 100
            tables['mv_hits'][r] = 1
            tables['mv_ko_n'][r] = True
            tables['mv_special'][r] = 0
            tables['mv_high_crit'][r] = False
    return tables


def field_columns():
    """Physical v4 numeric positions (on token 0) of the field columns v5 reads, from the encoder's own constants:
    Spikes layers / 3 per side, move-weather turns remaining / 5, the ability-weather (permanent) bit."""
    if not _FIELD_CACHE:
        from pokezero import showdown as s
        _FIELD_CACHE.update({name: s.v4_numeric_index(getattr(s, 'NUMERIC_' + name)) for name in FIELD_NUMERIC})
    return dict(_FIELD_CACHE)


# ----------------------------------------------------------------------------------------------------------------------
# Decode: v1's mon views plus the field state v5 reads, and every mon as it would be after entering (bench)

SPIKES_DAMAGE_24THS = (0, 3, 4, 6)   # data/conditions.ts spikes: [0, 3, 4, 6][layers] / 24 of max HP


def decode(o, cats, nums, T):
    own, opp, my, W, sw_ok, sw_own = dc._decode(o, cats, nums, T)
    F = field_columns()
    field = nums[:, 0]
    weather = dict(code=W, remaining=o.i32(o.floor(field[:, F['WEATHER_TURNS']] * 5.0 + 0.5)),
                   permanent=field[:, F['WEATHER_PERMANENT']] > 0.5)
    spikes = dict(own=o.i32(o.floor(field[:, F['SELF_HAZARDS']] * 3.0 + 0.5)),
                  opp=o.i32(o.floor(field[:, F['OPP_HAZARDS']] * 3.0 + 0.5)),
                  # sleep clause (field token): BLOCKS_SELF = our sleep moves fail now; BLOCKS_OPP = theirs do
                  sleep_blocks_own=field[:, F['SLEEP_CLAUSE_BLOCKS_SELF']] > 0.5,
                  sleep_blocks_opp=field[:, F['SLEEP_CLAUSE_BLOCKS_OPP']] > 0.5)
    L = dc.LAYOUT
    for d, lo in ((own, 1), (opp, 7)):
        tc, tn = cats[:, lo:lo + 6], nums[:, lo:lo + 6]
        sub = None
        for col in L['VOLATILE']:
            v = o.take(T['vol_substitute'], tc[..., col])
            sub = v if sub is None else sub | v
        d['substitute'] = sub & d['active']
        for vol in ('leechseed', 'yawn', 'confusion', 'mustrecharge'):
            flag = None
            for col in L['VOLATILE']:
                v = o.take(T['vol_' + vol], tc[..., col])
                flag = v if flag is None else flag | v
            d[vol] = flag & d['active']
        mh = o.maximum(d['max_hp'], 1)
        # Substitute HP: the encoder's fraction of max HP while up; a fresh one is floor(max HP / 4)
        d['sub_frac'] = tn[..., F['SUB_HP_FRACTION']]
        d['sub_hp'] = o.where(d['substitute'], o.i32(o.floor(d['sub_frac'] * o.f32(mh) + 0.5)), dc._fdiv(mh, 4))
    own['ability5'] = o.take(T['ab5'], cats[:, 1:7, L['CAT_ABILITY']])
    ab_b = cats[:, 7:13, L['CAT_ABILITY']:L['CAT_ABILITY'] + 2]
    opp['ability5'] = o.where(opp['ab_known'], o.take(T['ab5'], o.where(ab_b[..., 0] > 0, ab_b[..., 0], ab_b[..., 1])), 0)
    own['possible5'] = o.stack([own['ability5'], 0 * own['ability5']], -1)
    opp['possible5'] = o.where((ab_b > 0) & ~opp['ab_known'][..., None], o.take(T['ab5'], ab_b), 0)
    for d, lo in ((own, 1), (opp, 7)):
        tn = nums[:, lo:lo + 6]
        d['sleep_turns'] = o.i32(o.floor(tn[..., F['SLEEP_TURNS']] * 5.0 + 0.5))
        d['rest_sleep'] = tn[..., F['REST_SLEEP']] > 0.5
        d['stall_count'] = o.i32(o.floor(tn[..., F['STALL_COUNTER']] * 8.0 + 0.5))
        d['confusion_turns'] = o.i32(o.floor(tn[..., F['CONFUSION_TURNS']] * 5.0 + 0.5))
        d['truant_loaf'] = (tn[..., F['TRUANT_LOAF']] > 0.5) & d['active']
    own['lum'] = o.take(T['it_lum'], cats[:, 1:7, L['CAT_ITEM']])
    opp['lum'] = (nums[:, 7:13, L['REVEALED_ITEM']] > 0.5) & o.take(T['it_lum'], cats[:, 7:13, L['CAT_ITEM']])
    own['white_herb'] = o.take(T['it_whiteherb'], cats[:, 1:7, L['CAT_ITEM']])
    it_b = cats[:, 7:13, L['CAT_ITEM']]
    opp['white_herb'] = (nums[:, 7:13, L['REVEALED_ITEM']] > 0.5) & o.take(T['it_whiteherb'], it_b)
    return own, opp, my, weather, spikes, sw_ok, sw_own


V5_MOVE_KEYS = ('fixed_level', 'pursuit', 'recoil_num', 'recoil_den', 'status_kind', 'status_acc', 'status_ground',
                'priority', 'maxpp', 'effect_chance', 'heal_kind', 'no_sleeptalk', 'sleeptalk', 'boost_atk', 'boost_def',
                'boost_spa', 'boost_spd', 'boost_spe', 'curse')


def move_view(o, T, move_cats):
    view = dc._move_view(o, T, move_cats)
    view.update({name: o.take(T['mv_' + name], move_cats) for name in V5_MOVE_KEYS})
    view['bellydrum'] = o.take(T['mv_bellydrum'], move_cats)
    return view


def after_entry(o, d, layers):
    """A mon dict [B, 6] as it is in a cell: an active as it stands; a bench mon after entering (Spikes damage when
    grounded, Toxic counter restarted, no stages, no volatiles). ``layers`` [B]: Spikes layers on that mon's side."""
    bench = d['present'] & ~d['active']
    flying = (d['d1'] == dc.TY['flying']) | (d['d2'] == dc.TY['flying'])
    grounded = ~flying & (d['ability'] != dc.AB['levitate'])
    mh = o.maximum(d['max_hp'], 1)
    per24 = o.take(o.constant('spikes24', lambda: np.asarray(SPIKES_DAMAGE_24THS, np.int32)), o.clip(layers, 0, 3))
    per24 = per24[:, None]
    dmg = o.where(grounded & (per24 > 0), o.maximum(dc._fdiv(mh * per24, 24), 1), 0)
    dmg = o.where(bench, o.minimum(dmg, d['hp']), 0)
    out = dict(d)
    out['hp'] = d['hp'] - dmg
    out['entry_damage'] = dmg
    for name in ('b_atk', 'b_def', 'b_spa', 'b_spd', 'b_spe', 'tox_stage'):
        out[name] = o.where(bench, 0, d[name])
    out['flashfire'] = d['flashfire'] & ~bench
    out['substitute'] = d['substitute'] & ~bench
    out['leechseed'] = d['leechseed'] & ~bench
    out['yawn'] = d['yawn'] & ~bench
    out['confusion'] = d['confusion'] & ~bench
    out['mustrecharge'] = d['mustrecharge'] & ~bench
    out['confusion_turns'] = o.where(bench, 0, d['confusion_turns'])
    out['stall_count'] = o.where(bench, 0, d['stall_count'])
    out['truant_loaf'] = d['truant_loaf'] & ~bench
    out['sub_hp'] = o.where(bench, dc._fdiv(mh, 4), d['sub_hp'])
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Cells: every attacker move x defender, both directions (point semantics: one class per slot, v1's rule for hidden
# facts; the posterior mixtures replace it in M3)

CELL_COLUMNS = ('computed', 'log2_eff', 'immune', 'stab', 'hit_chance', 'crit_chance', 'min_frac', 'expected_frac',
                'max_frac', 'expected_frac_of_max', 'capped_expected_frac', 'crit_max_frac', 'ko1', 'ko2', 'ko3',
                'ko_n_computed', 'hits_to_ko_min', 'hits_to_ko_max', 'breaks_sub', 'recoil_frac', 'self_ko',
                'pursuit_switch_frac', 'status_can_land', 'status_block_prob')
# Abilities that block a status kind (Gen 3): sleep and Yawn, paralysis, burn, toxic
STATUS_BLOCKERS = {1: ('insomnia', 'vitalspirit'), 2: ('limber',), 3: ('waterveil',), 4: ('immunity',),
                   6: ('insomnia', 'vitalspirit')}
HITS_CAP = 8
TARGET_KEYS = ('hp', 'max_hp', 'd1', 'd2', 'ability', 'status', 'tox_stage', 'leftovers')


def _per_hit(o, nc, c, fixed, dmg):
    """The 32 per-hit outcomes [..., 32] (16 rolls, 16 crit rolls) and their weights given pc (fixed damage: 32 x dmg)."""
    r = o.concat([dc.rolls16(o, nc), dc.rolls16(o, c)], -1)
    return o.where(fixed[..., None], o.broadcast_to(dmg[..., None], tuple(r.shape)), r)


def _trail(o, x, n):
    """x with n trailing singleton axes (to broadcast a per-cell value against outcome axes)."""
    return o.reshape(x, tuple(x.shape) + (1,) * n)


def _expect(o, f, per, pc, hits, extra=(), need=None, a3=None):
    """E[f(damage of one use, trailing outcome axes, *extra)] given a hit: 16 rolls x crit; a two-hit move sums two
    independent hits. ``f(d, n, *extra)`` receives the damage, the number of trailing outcome axes it carries and the
    per-cell ``extra`` arrays. With ``a3``, the two-hit sum is evaluated only on two-hit cells where ``need`` holds
    (compacted; bitwise the full evaluation); elsewhere its value is never read."""
    def weights(per, pc):
        return o.concat([o.broadcast_to(((1.0 - pc) / 16.0)[..., None], tuple(per.shape[:-1]) + (16,)),
                         o.broadcast_to((pc / 16.0)[..., None], tuple(per.shape[:-1]) + (16,))], -1)

    def two_of(per, pc, *extra):
        w = weights(per, pc)
        return o.sum(o.sum(w[..., :, None] * w[..., None, :] * o.f32(f(per[..., :, None] + per[..., None, :], 2,
                                                                        *extra)), -1), -1)

    one = o.sum(weights(per, pc) * o.f32(f(per, 1, *extra)), -1)
    if a3 is None:
        two = two_of(per, pc, *extra)
    else:
        mask = hits == 2 if need is None else (hits == 2) & need
        two = a3_eval(o, mask, [(per, 1), (pc, 0)] + [(e, 0) for e in extra], two_of, a3['two'],
                      lambda: two_of(per, pc, *extra), site='two')
    return o.where(hits == 2, two, one)


# ----------------------------------------------------------------------------------------------------------------------
# A3 (PREREG 2.3, 3.5): decided-cell skipping. An enumeration runs only on the cells whose value is read and not decided
# analytically, gathered into a fixed budget per decision (pooled over the call's rows) and scattered back; past the
# budget, the call falls back to the full enumeration. Every value equals the full enumeration's bitwise (gated):
# - KO-in-3 is decided 0 where even three maximum hits and every residual cannot reach the HP (every outcome sum is an
#   exact +0); and decided "certain" where both uses always hit and every landed pair KOs within two uses: the full
#   enumeration then sums the same 33 x 33 weight products for every such cell with the same crit chance, so one
#   sentinel cell per crit chance, evaluated in the same compacted call, gives that sum.
# - the two-hit expectations (a [32, 32] sum per cell) run only on two-hit cells.

# budget per decision: share of a call's cells per row (ko3, two) or of the 6 x M (their slot, candidate) units
# per row (jm, candidate compaction). Past its cap a call evaluates every cell (a3_eval), so a budget changes the
# cost of a call, never its values (PREREG-M-I).
A3 = dict(ko3=0.25, two=0.04, jm=0.45)
PC_TABLE = (0.0,) + dc.CRIT_PROBABILITY_F32[1:]   # every crit chance a cell can carry (crit_chance, fixed damage 0)


def _a3_cap(shape, share):
    rows = int(shape[0]) if len(shape) else 1
    per_row = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    return max(1, int(np.ceil(share * per_row))) * max(rows, 1)


def _take0(o, x, idx):
    if o.name == 'torch':
        return x[idx.long()]
    if o.name == 'jax':
        return o.xp.take(x, idx, axis=0)
    return x[np.asarray(idx)]


def _first_true(o, m, cap):
    """Positions [cap] of the first ``cap`` True entries of a flat mask (the last position past its count)."""
    n = int(m.shape[0])
    if o.name == 'numpy':
        nz = np.flatnonzero(m)[:cap]
        idx = np.full(cap, n - 1, np.int64)
        idx[:len(nz)] = nz
        return idx
    if o.name == 'torch':
        t = o.torch
        csum = t.cumsum(m.to(t.int32), 0, dtype=t.int32)
        want = t.arange(1, cap + 1, dtype=t.int32, device=m.device)
        return t.clamp(t.searchsorted(csum, want), max=n - 1)
    return o.xp.nonzero(m, size=cap, fill_value=n - 1)[0]


_NP_DTYPES = {'bool': np.bool_, 'int32': np.int32, 'int64': np.int64, 'float32': np.float32}


def _cast_like(o, values, like, key):
    """``values`` as a cached constant of ``like``'s dtype (a device constant: no host copy inside a graph capture)."""
    dtype = _NP_DTYPES[str(like.dtype).replace('torch.', '')]
    return o.constant(('a3', key, str(like.dtype)), lambda: np.asarray(values).astype(dtype))


def a3_eval(o, mask, inputs, fn, share, full, fill=None, sentinels=None, site=''):
    """``fn`` (one value per cell) evaluated only where ``mask`` [cells], bitwise ``full()`` there.

    ``inputs``: [(array broadcasting to the cells' shape + its ``tail`` trailing axes, tail)], passed to ``fn``
    gathered to [cap + sentinels] (+ tail); ``sentinels``: extra numpy rows (one list per input) evaluated in the same
    call; ``fill(sentinel values)`` (default 0) gives every cell outside the mask. cap = ``share`` of the cells per row
    times the rows. Past the cap (_chunks): numpy and JAX evaluate the masked cells in successive compacted chunks of
    ``cap`` (under JAX tracing one while loop, so ``fn`` is in the program once); Torch returns ``full()`` (eagerly a
    host sync; while ``ops.a3_flags`` is a list (CUDA-graph capture) no sync is made, the overflow flag is appended
    there and the caller re-runs the chunk with A3 off when one is set)."""
    shape = tuple(mask.shape)
    n = int(np.prod(shape))
    cap = _a3_cap(shape, share)
    flat = []
    for x, tail in inputs:
        tshape = tuple(x.shape[len(x.shape) - tail:]) if tail else ()
        flat.append(o.reshape(o.broadcast_to(x, shape + tshape), (n,) + tshape))
    m = o.reshape(mask, (n,))
    census = getattr(o, 'a3_census', None)
    if census is not None:   # diagnostics: per-row counts, keyed by site and the call's cells per row
        census.setdefault(f'{site}/{n // max(int(shape[0]), 1)}', []).append(
            np.asarray(_numpy(o, o.reshape(mask, (shape[0], -1)))).sum(1))
    pos = o.cumsum(m, 0) - 1
    k = len(sentinels[0]) if sentinels is not None else 0

    def chunk(start, carry):
        """fn on the masked cells ranked start .. start + cap - 1, scattered into ``carry`` (cells, sentinel values)."""
        select = getattr(o, 'a3_chunk_indices', _chunk_indices)
        idx = select(o, m, pos, start, cap)
        args = [_take0(o, x, idx) for x in flat]
        if sentinels is not None:
            args = [o.concat([a, _cast_like(o, s, a, (site, i))], 0) for i, (a, s) in enumerate(zip(args, sentinels))]
        values = fn(*args)
        main, sent = values[:cap], values[cap:]
        at = pos if _is_zero(start) else pos - start
        back = _take0(o, main, o.clip(at, 0, cap - 1))
        sel = m & (at < cap) if _is_zero(start) else m & (at >= 0) & (at < cap)
        prev = 0.0 if carry is None else carry[0]
        return o.where(sel, back, prev), sent

    def finish(carry):
        cells, sent = carry
        if fill is None:
            return o.reshape(o.where(m, cells, 0.0), shape)
        base = o.reshape(o.broadcast_to(fill(sent), shape), (n,))
        return o.reshape(o.where(m, cells, base), shape)

    init = lambda: (o.zeros((n,), 'f'), o.zeros((k,), 'f'))
    count = o.xp.sum(m.astype(o.xp.int32)) if o.name == 'jax' else m.sum()
    return _chunks(o, count, cap, full, chunk, finish, init, site)


def _chunk_indices(o, mask, pos, start, cap):
    return _first_true(o, mask if _is_zero(start) else mask & (pos >= start), cap)


def _is_zero(start):
    return type(start) is int and start == 0


def _chunks(o, count, cap, full, chunk, finish, init, site=''):
    """A capped call over its ``count`` masked entries: ``finish(carry)`` after ``carry = chunk(start, carry)`` for
    start = 0, cap, 2 cap, ... below count (at least once; the first call's carry is None). Every value equals
    ``full()``'s (A3's contract), so the chunks change the cost past the cap, never the values.

    numpy and JAX eagerly: a Python loop over the chunks (one chunk within the cap). JAX under tracing: one
    ``lax.while_loop`` from ``init()`` (zeros shaped like the carry), so ``chunk`` is in the program once (a
    ``lax.cond`` with ``full()`` would trace both). Torch: ``full()`` past the cap with a host sync, or under
    CUDA-graph capture (``ops.a3_flags``) the first chunk with the flag recorded.

    Overflow counter (JAX, traced): while ``ops.a3_overflow`` is an int32 scalar, every capped call adds 1 when it needs
    more than one chunk (past its cap); calls nested inside a chunk are counted through the loop's carry, once per
    chunk that runs them. Diagnostics: while ``ops.a3_trace`` is a list, each concrete call appends (site, count, cap)."""
    if o.name == 'jax':
        import jax
        if isinstance(count, jax.core.Tracer):
            xp = o.xp
            total = getattr(o, 'a3_overflow', None)

            def cond(state):
                return (state[0] == 0) | (state[0] * cap < count)

            def body(state):
                k, carry, nested = state
                if total is not None:
                    o.a3_overflow = xp.zeros((), xp.int32)      # this chunk's own nested count
                carry = chunk(k * cap, carry)
                if total is not None:
                    nested = nested + o.a3_overflow
                return k + 1, carry, nested

            zero = xp.zeros((), xp.int32)
            _, carry, nested = jax.lax.while_loop(cond, body, (zero, init(), zero))
            if total is not None:
                o.a3_overflow = total + nested + (count > cap).astype(xp.int32)
            return finish(carry)
    if o.name == 'torch':
        flags = getattr(o, 'a3_flags', None)
        if flags is not None:          # no host sync under capture: the flag stays on the device
            flags.append(count > cap)
            return finish(chunk(0, None))
    count = int(count)
    trace = getattr(o, 'a3_trace', None)
    if trace is not None:
        trace.append((site, count, cap))
    if o.name == 'torch':
        return full() if count > cap else finish(chunk(0, None))
    carry = chunk(0, None)
    for start in range(cap, count, cap):
        carry = chunk(start, carry)
    return finish(carry)


def _numpy(o, x):
    if o.name == 'torch':
        return x.detach().cpu().numpy()
    return np.asarray(x)


KO3_TGT = ('hp', 'max_hp', 'sand', 'heal', 'lefties', 'status_dmg', 'tox_unit', 'tox_stage')


def a3_ko3(o, steps, accs, pc, tgt, knockoff, sticky, phases, need, a3):
    """ko_uses()'s KO-in-3 for the cells where ``need`` holds (elsewhere 0), bitwise the full enumeration."""
    # bounds of the 32 landed outcomes of each use (rolls16 is monotone in the roll; fixed damage: the level)
    lo = [o.where(f, d, o.minimum(dc.roll(o, nc, 85), dc.roll(o, c, 85))) for nc, c, f, d in steps]
    hi = [o.where(f, d, o.maximum(dc.roll(o, nc, 100), dc.roll(o, c, 100))) for nc, c, f, d in steps]
    # decided 0: the HP after two maximum uses and up to four residual phases (no heal counted) stays above the third
    # use's maximum, so no outcome path dies and every third-use hit probability is an exact 0
    resid = tgt['sand'] + o.maximum(tgt['status_dmg'], tgt['tox_unit'] * 15)
    floor = o.minimum(tgt['hp'], tgt['max_hp']) - hi[0] - hi[1] - 4 * resid
    zero = floor > o.maximum(hi[2], 0)
    # decided certain: both uses hit for sure and two minimum uses KO even after two Leftovers heals in between
    heal2 = 2 * o.where(tgt['lefties'], tgt['heal'], 0)
    slot = 0 * hi[0]
    known = pc < 0.0
    for s, value in enumerate(PC_TABLE):
        hit = pc == value
        slot = o.where(hit, s, slot)
        known = known | hit
    certain = (accs[0] == 1.0) & (accs[1] == 1.0) & known & (tgt['hp'] - lo[0] - lo[1] + heal2 <= 0)
    undecided = need & ~zero & ~certain
    census = getattr(o, 'a3_census', None)
    if census is not None:   # diagnostics (numpy / Torch): per-row counts of the cells read, decided 0, decided certain
        per_row = int(np.prod(tuple(need.shape)[1:]))
        for name, x in (('ko3_need', need), ('ko3_zero', need & zero), ('ko3_certain', need & certain)):
            census.setdefault(f'{name}/{per_row}', []).append(_numpy(o, o.reshape(x, (x.shape[0], -1))).sum(1))

    def fn(nc1, c1, nc2, c2, nc3, c3, fixed, fdmg, a1, a2, a3_, p, hp, max_hp, sand, heal, lefties, status_dmg,
           tox_unit, tox_stage, knock, stick, ph0, ph1):
        s3 = [(nc1, c1, fixed, fdmg), (nc2, c2, fixed, fdmg), (nc3, c3, fixed, fdmg)]
        t = dict(hp=hp, max_hp=max_hp, sand=sand, heal=heal, lefties=lefties, status_dmg=status_dmg, tox_unit=tox_unit,
                 tox_stage=tox_stage)
        return ko_uses(o, s3, [a1, a2, a3_], p, t, knockoff=knock, sticky=stick, phases=[ph0, ph1, ph1])[2]

    inputs = [x for nc, c, _, _ in steps for x in (nc, c)] + [steps[0][2], steps[0][3]] + list(accs) + [pc]
    inputs += [tgt[k] for k in KO3_TGT] + [knockoff, sticky, phases[0], phases[1]]
    # sentinels: one cell per crit chance that always hits and always KOs (HP 1, base 1000), no residuals
    k = len(PC_TABLE)
    big, one = [1000] * k, [1.0] * k
    sentinels = [big] * 6 + [[False] * k, [0] * k] + [one] * 3 + [list(PC_TABLE)]
    sentinels += [[1] * k, [1] * k, [0] * k, [0] * k, [False] * k, [0] * k, [0] * k, [0] * k]
    sentinels += [[False] * k, [False] * k, [1] * k, [1] * k]
    fill = lambda sums: o.where(certain, o.take(sums, slot), 0.0)
    full = lambda: ko_uses(o, steps, accs, pc, tgt, knockoff=knockoff, sticky=sticky, phases=phases)[2]
    return a3_eval(o, undecided, [(x, 0) for x in inputs], fn, a3['ko3'], full, fill=fill, sentinels=sentinels,
                   site='ko3')


def _immune(flags, fixed):
    """A cell's immunity from damage()'s flags. damage() never flags a fixed-damage move (base power 0, so not computed
    there); one is blocked like any other hit (sim runImmunity, then Wonder Guard's onTryHit on a hit that is not super
    effective, data/mods/gen4/abilities.ts, inherited by Gen 3): Seismic Toss into a Ghost, Night Shade into a Normal
    type. v5_calc_reference.cell applies the same rule."""
    return flags['immune'] | (fixed & (flags['zero'] | flags['ability_immune']))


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
    return {k: o.where(valid, o.f32(v), 0.0) for k, v in cols.items()}


def status_block(o, att, mv, dfn, weather, sleep_blocked, valid):
    """(status_can_land, status_block_prob, hit_chance) of status cells: whether the move's status can land under the
    rules with what is known (existing status, type immunity, Substitute, a known blocking ability, Sleep Clause,
    already seeded or drowsy), the possibility that an unrevealed ability blocks it (point semantics: 1 if any possible
    ability does; a probability under the posterior), and its accuracy."""
    shape = tuple(valid.shape)
    possible = o.broadcast_to(dfn['possible5'], shape + (2,))
    bc = lambda d: {k: o.broadcast_to(v, shape) for k, v in d.items() if k != 'possible5'}
    att, mv, dfn = bc(att), bc(mv), bc(dfn)
    kind = mv['status_kind']
    has = lambda t: (dfn['d1'] == dc.TY[t]) | (dfn['d2'] == dc.TY[t])
    statused = dfn['status'] > 0
    major = (kind >= 1) & (kind <= 4)
    blocked = dfn['substitute'] | ((major | (kind == 6)) & statused)
    blocked = blocked | ((kind == 4) & (has('poison') | has('steel'))) | ((kind == 3) & has('fire'))
    blocked = blocked | ((kind == 5) & (has('grass') | dfn['leechseed'])) | ((kind == 6) & dfn['yawn'])
    # Thunder Wave is Electric: a Ground target is immune by type (Stun Spore is not)
    blocked = blocked | ((kind == 2) & mv['status_ground'] & has('ground'))
    blocked = blocked | (((kind == 1) | (kind == 6)) & o.broadcast_to(sleep_blocked, shape))
    ab_block = 0 * kind > 0
    maybe = 0 * kind > 0
    for k, names in STATUS_BLOCKERS.items():
        codes = tuple(AB5[n] for n in names)
        ab_block = ab_block | ((kind == k) & dc._is(dfn['ability5'], codes))
        maybe = maybe | ((kind == k) & o.any(dc._is(possible, codes), -1))
    can = ~(blocked | ab_block)
    W = o.broadcast_to(weather['code'], shape)
    sup = dc._is(att['ability'], dc.SUPPRESSORS) | dc._is(dfn['ability'], dc.SUPPRESSORS)
    acc_mv = dict(mv, acc=mv['status_acc'], special=0 * kind, phys=0 * kind > 0)
    acc = dc.hit_chance(o, acc_mv, att, dfn, W, sup)
    return (o.where(valid, o.f32(can), 0.0), o.where(valid, o.f32(maybe & can), 0.0), o.where(valid, acc, 0.0))


def _pursuit_bases(o, T, att, mv, dfn, weather, pursuit):
    """(flags, (base_nc, base_c)) of one use with Pursuit's base power doubled (other moves unchanged)."""
    mv2 = dict(mv, bp=o.where(pursuit, mv['bp'] * 2, mv['bp']))
    crit = o.constant(('crit', 2), lambda: np.arange(2) % 2 == 1)
    last = lambda d: {k: v[..., None] for k, v in d.items()}
    out = dc.damage(o, T, last(att), last(mv2), last(dfn), weather[..., None], crit=crit, drop_steps=0)
    return {k: v[..., 0] for k, v in out.items() if k != 'base'}, (out['base'][..., 0], out['base'][..., 1])


STATUS_DEF_KEYS = ('substitute', 'leechseed', 'yawn', 'possible5')
DESC_COLUMNS = ('base_power', 'physical', 'priority', 'pp_left', 'secondary_chance', 'heal_frac',
                'callable_by_sleep_talk')


def descriptors(o, T, mons, moves, idx, has, nums_m, weather, foe, pp_ok=None):
    """Per-move descriptors [B, 6, 4] of one side's mons (target-independent; raw units, normalised in features()).

    ``mons``: the side's mons after entry; ``moves``: move_view of their compacted moves; ``idx``/``has``: the bucket of
    each of the four and whether it is there; ``nums_m``: the side's numeric token rows; ``foe``: the other side's mons.
    - pp_left: remaining PP = round(the encoder's PP fraction x catalog max PP) where its validity bit is set, else 0
      (the encoder states no PP).
    - secondary_chance: the move's effect chance (dex), doubled by Serene Grace, at most 1; 0 for status moves.
    - heal_frac: HP the move restores on use, as a fraction of max HP, capped at the HP missing (Gen 3 heals
      truncate, at least 1): Recover family floor(max/2); Rest to full; Morning Sun / Synthesis / Moonlight
      floor(2 max/3) in sun, floor(max/2) without weather, floor(max/4) in other weather, the weather being suppressed
      by a Cloud Nine / Air Lock user or opposing active; Wish floor(max/2), not capped (it lands on the slot next turn).
    - callable_by_sleep_talk: the mon has Sleep Talk among these moves and this move is callable by it."""
    F = field_columns()
    L = dc.LAYOUT
    frac = o.take_last(o.stack([nums_m[..., F['OPP_MOVE_PP_OFFSET'] + k] for k in range(16)], -1), idx)
    ok = o.take_last(o.stack([nums_m[..., L['PP_VALID'] + k] > 0.5 for k in range(16)], -1), idx)
    view = moves
    ok = ok if pp_ok is None else ok & pp_ok      # a candidate move not revealed has no PP in the encoder
    pp = o.where(ok & has, o.floor(frac * o.f32(view['maxpp']) + 0.5), 0.0)
    serene = (mons['ability5'] == AB5['serenegrace'])[..., None]
    chance = o.minimum(o.f32(view['effect_chance']) / 100.0 * o.where(serene, 2.0, 1.0), 1.0)
    foe_sup = o.any(foe['active'] & foe['present'] & dc._is(foe['ability'], dc.SUPPRESSORS), -1)
    sup = dc._is(mons['ability'], dc.SUPPRESSORS) | foe_sup[:, None]
    W = o.where(sup, 0, weather['code'][:, None])[..., None]
    mh = o.maximum(mons['max_hp'], 1)[..., None]
    missing = o.maximum(mh - mons['hp'][..., None], 0)
    half = o.maximum(dc._fdiv(mh, 2), 1)
    weather_heal = o.where(W == dc.WX['sunnyday'], o.maximum(dc._fdiv(mh * 2, 3), 1),
                           o.where(W == 0, half, o.maximum(dc._fdiv(mh, 4), 1)))
    kind = view['heal_kind']
    amount = o.where(kind == 1, o.minimum(half, missing), 0)
    amount = o.where(kind == 2, missing, amount)
    amount = o.where(kind == 3, o.minimum(weather_heal, missing), amount)
    amount = o.where(kind == 4, half, amount)
    heal = o.f32(amount) / o.f32(mh)
    talk = o.any(has & view['sleeptalk'], -1)[..., None]
    cols = dict(base_power=o.f32(view['bp']), physical=o.f32(view['phys']), priority=o.f32(view['priority']), pp_left=pp,
                secondary_chance=chance, heal_frac=heal,
                callable_by_sleep_talk=o.f32(talk & has & ~view['no_sleeptalk'] & ~view['sleeptalk']))
    return {k: o.where(has, o.f32(v), 0.0) for k, v in cols.items()}


SETUP_COLUMNS = ('computed', 'expected_frac_1', 'ko1_1', 'ko2_1', 'expected_frac_2', 'ko1_2', 'ko2_2')
# mine: atk_boost = (a) my mon's first offensive boosting move; def_boost = (d) their likeliest defensive one (+ p_move).
# theirs: atk_boost = (c) their likeliest offensive boosting move (+ p_move); def_boost = (b) my mon's first defensive one.
MINE_SETUP = tuple('atk_boost_' + c for c in SETUP_COLUMNS) + tuple('def_boost_' + c for c in SETUP_COLUMNS) + (
    'def_boost_p_move',)
THEIRS_SETUP = tuple('atk_boost_' + c for c in SETUP_COLUMNS) + ('atk_boost_p_move',) + tuple(
    'def_boost_' + c for c in SETUP_COLUMNS)


def boost_choice(o, view, has, mons, offensive):
    """Per mon [B, 6]: the first boosting move among its four moves in slot order (point semantics; M3 replaces their
    side's choice with the likeliest candidate). Offensive: raises Atk or SpA; defensive: raises Def or SpD. A Ghost
    user's Curse is not a boost. Returns (exists, {stat: stages per use}, is Belly Drum)."""
    ghost = (mons['d1'] == dc.TY['ghost']) | (mons['d2'] == dc.TY['ghost'])
    live = has & ~(view['curse'] & ghost[..., None])
    if offensive:
        flag = live & ((view['boost_atk'] > 0) | (view['boost_spa'] > 0))
    else:
        flag = live & ((view['boost_def'] > 0) | (view['boost_spd'] > 0))
    first = flag & (o.cumsum(o.i32(flag), -1) == 1)
    pick = lambda x: o.sum(o.where(first, x, 0), -1)
    return (o.any(flag, -1), {s: pick(view['boost_' + s]) for s in ('atk', 'def', 'spa', 'spd')},
            o.any(first & view['bellydrum'], -1))


def boosted(o, mon, boosts, belly, uses, stats):
    """A mon dict [B, 6] after ``uses`` uses of its chosen boosting move: the stages of ``stats`` raised and clamped to
    +6; Belly Drum succeeds once (HP > max/2 and Atk < +6): Atk to +6 and floor(max/2) HP lost, else nothing. No turn
    passes otherwise (weather, residuals and the other mon's HP are as at the decision)."""
    out = dict(mon)
    mh = o.maximum(mon['max_hp'], 1)
    drum = belly & (2 * mon['hp'] > mh) & (mon['b_atk'] < 6)
    for stat in stats:
        key = 'b_' + stat
        raised = o.clip(mon[key] + boosts[stat] * uses, -6, 6)
        out[key] = o.where(belly, o.where(drum, 6, mon[key]) if stat == 'atk' else mon[key], raised)
    out['hp'] = o.where(drum, mon['hp'] - o.maximum(dc._fdiv(mh, 2), 1), mon['hp'])
    return out


def setup_eval(o, T, att, mv, dfn, weather, valid, a3=None):
    """expected_frac, ko1, ko2 of the cells att x mv x dfn (cell_block's definitions, two uses enumerated)."""
    shape = tuple(valid.shape)
    bc = lambda d: {k: o.broadcast_to(v, shape) for k, v in d.items() if k != 'possible5'}
    att, mv, dfn = bc(att), bc(mv), bc(dfn)
    W, rem, perm = (o.broadcast_to(weather[k], shape) for k in ('code', 'remaining', 'permanent'))
    sup = dc._is(att['ability'], dc.SUPPRESSORS) | dc._is(dfn['ability'], dc.SUPPRESSORS)
    weathers, phases = use_weather(o, mv, W, rem, perm, sup, steps=2)
    flags, bases = use_bases(o, T, att, mv, dfn, weathers, att['white_herb'], steps=2)
    accs = use_accuracy(o, mv, att, dfn, weathers, sup)
    fixed = mv['fixed_level']
    fixed_dmg = o.where(_immune(flags, fixed), 0, att['level'])
    pc = o.where(fixed, 0.0, dc.crit_chance(o, mv, att, dfn))
    steps = [(nc_, c_, fixed, fixed_dmg) for nc_, c_ in bases]
    tgt = dc._target(o, {k: dfn[k] for k in TARGET_KEYS}, W, sup)
    _, ko2, _ = ko_uses(o, steps, accs, pc, tgt, knockoff=mv['special'] == 7,
                        sticky=dfn['ability'] == dc.AB['stickyhold'], phases=phases)
    nc, c = bases[0]
    hits = mv['hits']
    hp = dfn['hp']
    curf = o.f32(o.maximum(hp, 1))
    ko1 = o.where(fixed, accs[0] * o.f32(fixed_dmg >= hp), dc.single_ko1(o, nc, c, accs[0], pc, hp, hits))
    expected = _expect(o, lambda d, n: d, _per_hit(o, nc, c, fixed, fixed_dmg), pc, hits, need=valid, a3=a3)
    kon = mv['ko_n'] & valid
    return dict(expected_frac=o.clip(expected / curf, 0.0, 4.0), ko1=ko1, ko2=o.where(kon, ko2, 0.0))


def setup_block(o, T, att, mv, dfn, weather, valid, exists, boost_att, prefix, p_move=None, a3=None):
    """One setup block: ``boost_att(uses)`` / the defender likewise gives the (att, dfn) after the boost; ``exists``
    broadcasts to ``valid``."""
    computed = valid & exists
    cols = {prefix + 'computed': o.f32(computed)}
    for uses in (1, 2):
        a, d = boost_att(uses)
        out = setup_eval(o, T, a, mv, d, weather, computed, a3=a3)
        for name in ('expected_frac', 'ko1', 'ko2'):
            cols[f'{prefix}{name}_{uses}'] = o.where(computed, o.f32(out[name]), 0.0)
    if p_move is not None:
        cols[prefix + 'p_move'] = o.where(computed, o.f32(p_move), 0.0)
    return cols


PAIR_COLUMNS = ('p_first', 'speed_log_ratio', 'tie', 'speed_ability_possible', 'first_after_my_boost',
                'first_after_their_boost', 'first_if_they_paralysed', 'i_trap_them', 'they_trap_me')
MON_COLUMNS = ('residual_frac_per_turn', 'residual_faint_turns', 'leech_drain_frac', 'wish_hp_after', 'entry_hp_frac',
               'entry_ko', 'wake_chance', 'acts_chance', 'protect_success', 'p_choice_band', 'p_leftovers', 'p_lum',
               'def_class_entropy', 'atk_class_entropy', 'tail_move_mass', 'sum_ko1_dealt', 'sum_ko2_dealt')
FIELD_COLUMNS = ('alive_mine', 'alive_theirs', 'unrevealed_theirs', 'hp_total_mine', 'hp_total_theirs',
                 'conflict_active', 'conflict_bench')
FAINT_TURNS_CAP = 16


def speed(o, mon, W, suppressed, stage_add=0, paralysed=None):
    """Gen 3 action speed (sim/pokemon.ts getStat + runEvent ModifySpe): the stage table, then one chained modifier,
    paralysis 1024 (data/mods/gen4 par: chainModify(0.25)) and Swift Swim / Chlorophyll 8192 in their weather
    ((prev * next + 2048) >> 12: 2048 for both), applied as (stat * mod + 2047) >> 12 (battle.modify)."""
    stat = dc._boosted(o, mon['spe'], o.clip(mon['b_spe'] + stage_add, -6, 6))
    par = (mon['status'] == dc.ST['par']) if paralysed is None else paralysed
    ab = mon['ability']
    dbl = ~suppressed & (((ab == dc.AB['swiftswim']) & (W == dc.WX['raindance']))
                         | ((ab == dc.AB['chlorophyll']) & (W == dc.WX['sunnyday'])))
    mod = o.where(par, o.where(dbl, 2048, 1024), o.where(dbl, 8192, 4096))
    return dc._fdiv(stat * mod + 2047, 4096)


def _first_speed_boost(o, view, has):
    """Per mon: the stages of its first speed-raising move in slot order (Dragon Dance, Agility; 0 if none)."""
    flag = has & (view['boost_spe'] > 0)
    first = flag & (o.cumsum(o.i32(flag), -1) == 1)
    return o.sum(o.where(first, view['boost_spe'], 0), -1)


def _traps(o, trapper, target):
    """Gen 3 (data/mods/gen3/abilities.ts; Ghosts are not immune before gen 6): Shadow Tag traps every foe, Arena Trap
    a grounded one (not Flying, not Levitate), Magnet Pull a Steel type. Known abilities only (point semantics)."""
    ab = trapper['ability5']
    flying = (target['d1'] == dc.TY['flying']) | (target['d2'] == dc.TY['flying'])
    steel = (target['d1'] == dc.TY['steel']) | (target['d2'] == dc.TY['steel'])
    grounded = ~flying & (target['ability'] != dc.AB['levitate'])
    return ((ab == AB5['shadowtag']) | ((ab == AB5['arenatrap']) & grounded) | ((ab == AB5['magnetpull']) & steel))


def pair_block(o, T, own_e, opp_e, view_own, view_opp, has_own, has_opp, weather):
    """pair [B, 6 mine, 6 theirs]: speed order and its counterfactuals (both mons after entry), trapping."""
    I = lambda d: {k: v[:, :, None] for k, v in d.items() if k != 'possible5'}
    J = lambda d: {k: v[:, None, :] for k, v in d.items() if k != 'possible5'}
    mi, tj = I(own_e), J(opp_e)
    W = weather['code'][:, None, None]
    sup = dc._is(mi['ability'], dc.SUPPRESSORS) | dc._is(tj['ability'], dc.SUPPRESSORS)
    first = lambda a, b: o.where(a > b, 1.0, o.where(a == b, 0.5, 0.0))
    s_i, s_j = speed(o, mi, W, sup), speed(o, tj, W, sup)
    my_boost = _first_speed_boost(o, view_own, has_own)[:, :, None]
    their_boost = _first_speed_boost(o, view_opp, has_opp)[:, None, :]
    possible = o.take(T['ab'], opp_e['ab_buckets'])[:, None, :, :]
    W4 = W[..., None]
    could = o.any(((possible == dc.AB['swiftswim']) & (W4 == dc.WX['raindance']))
                  | ((possible == dc.AB['chlorophyll']) & (W4 == dc.WX['sunnyday'])), -1)
    valid = (own_e['ok'] & (own_e['hp'] > 0))[:, :, None] & (opp_e['ok'] & (opp_e['hp'] > 0))[:, None, :]
    cols = dict(
        p_first=first(s_i, s_j),
        speed_log_ratio=o.log(o.f32(o.maximum(s_i, 1)) / o.f32(o.maximum(s_j, 1))),
        tie=o.f32(s_i == s_j),
        speed_ability_possible=o.f32(~opp_e['ab_known'][:, None, :] & ~sup & could),
        first_after_my_boost=first(speed(o, mi, W, sup, stage_add=my_boost), s_j),
        first_after_their_boost=first(s_i, speed(o, tj, W, sup, stage_add=their_boost)),
        first_if_they_paralysed=first(s_i, speed(o, tj, W, sup, paralysed=tj['status'] >= 0)),
        i_trap_them=o.f32(_traps(o, mi, tj)), they_trap_me=o.f32(_traps(o, tj, mi)))
    return {k: o.where(valid, o.f32(v), 0.0) for k, v in cols.items()}


def _uniform_end(o, elapsed, step, lo=2, hi=5):
    """P(a counter drawn uniformly from lo..hi and decremented by ``step`` per attempt reaches <= 0 at the next attempt,
    given ``elapsed`` attempts without reaching it) (1 if no value is left)."""
    num = 0 * elapsed
    den = 0 * elapsed
    for t in range(lo, hi + 1):
        alive = t > elapsed * step
        num = num + o.i32(alive & (t <= (elapsed + 1) * step))
        den = den + o.i32(alive)
    return o.where(den > 0, o.f32(num) / o.f32(o.maximum(den, 1)), 1.0)


def mon_block(o, T, mons, foe, weather, wish_pending, cells, valid, mons_raw):
    """mon [B, 6] scalars of one side's mons (after entry; a bench mon as if it entered now). ``foe``: the other side's
    mons after entry (their active seeds / suppresses); ``cells``/``valid``: this side's outgoing cells [B, 6, 4, 6]."""
    mh = o.maximum(mons['max_hp'], 1)
    hp = mons['hp']
    alive = mons['present'] & (hp > 0)
    foe_act = foe['active'] & foe['present'] & (foe['hp'] > 0)
    foe_sup = o.any(foe_act & dc._is(foe['ability'], dc.SUPPRESSORS), -1)[:, None]
    sup = dc._is(mons['ability'], dc.SUPPRESSORS) | foe_sup
    W, rem, perm = (weather[k][:, None] for k in ('code', 'remaining', 'permanent'))
    sand_immune = (dc._is(mons['d1'], (dc.TY['rock'], dc.TY['ground'], dc.TY['steel']))
                   | dc._is(mons['d2'], (dc.TY['rock'], dc.TY['ground'], dc.TY['steel']))
                   | (mons['ability'] == dc.AB['sandveil']))
    sixteenth = o.maximum(dc._fdiv(mh, 16), 1)
    eighth = o.maximum(dc._fdiv(mh, 8), 1)
    sand_on = lambda t: (W == dc.WX['sandstorm']) & ~sup & ~sand_immune & (perm | (rem > t))
    status = mons['status']
    psn_brn = dc._is(status, (dc.ST['psn'], dc.ST['brn']))
    tox = status == dc.ST['tox']
    seeded = mons['leechseed']
    # the Leech Seed heal this slot receives from the opposing active (sourceSlot = this side's active slot); a Liquid
    # Ooze holder's drain damages the receiver instead (data/mods/gen3 liquidooze onSourceTryHeal)
    foe_mh = o.maximum(foe['max_hp'], 1)
    foe_drain = o.where(foe_act & foe['leechseed'], o.minimum(o.maximum(dc._fdiv(foe_mh, 8), 1), foe['hp']), 0)
    foe_ooze = foe['ability5'] == AB5['liquidooze']
    leech_in = o.sum(o.where(foe_ooze, -foe_drain, foe_drain), -1)[:, None]
    drain1 = o.where(seeded, o.minimum(eighth, hp), 0)
    status1 = o.where(tox, sixteenth * o.minimum(mons['tox_stage'] + 1, 15), o.where(psn_brn, eighth, 0))
    lefties = mons['leftovers']
    net = (o.where(lefties, sixteenth, 0) - o.where(sand_on(1), sixteenth, 0) - drain1 - status1 + leech_in)
    # residuals alone (this mon's own handlers in Gen 3 order: sand at order 1; Leftovers, Leech Seed, status at order
    # 10 subOrders 4, 5, 6), the incoming Leech Seed heal excluded (its place among them depends on Speed)
    h = hp
    dead = ~alive
    faint = 0 * hp + FAINT_TURNS_CAP
    for t in range(1, FAINT_TURNS_CAP + 1):
        h = o.where(dead | ~sand_on(t), h, h - sixteenth)
        dead2 = dead | (h <= 0)
        h = o.where(dead2 | ~lefties, h, o.minimum(h + sixteenth, mh))
        h = o.where(dead2 | ~seeded, h, h - o.minimum(eighth, h))
        dead2 = dead2 | (h <= 0)
        dmg = o.where(tox, sixteenth * o.minimum(mons['tox_stage'] + t, 15), o.where(psn_brn, eighth, 0))
        h = o.where(dead2, h, h - dmg)
        dead2 = dead2 | (h <= 0)
        faint = o.where(dead2 & ~dead & (faint == FAINT_TURNS_CAP), t, faint)
        dead = dead2
    faint = o.where(alive, faint, 0)
    # sleep (data/mods/gen3 slp: time = random(2, 6), -1 per attempt, -2 with Early Bird; Rest: time 3)
    step = o.where(mons['ability5'] == AB5['earlybird'], 2, 1)
    e = mons['sleep_turns']
    natural = _uniform_end(o, e, step)
    rest = o.where(3 <= (e + 1) * step, 1.0, 0.0)
    asleep = status == dc.ST['slp']
    wake = o.where(asleep, o.where(mons['rest_sleep'], rest, natural), 1.0)
    # confusion (data/conditions.ts confusion: time = random(2, 6), -1 per attempt; ends at 0, else hits itself 1/2)
    p_end = _uniform_end(o, mons['confusion_turns'], 1)
    conf = o.where(mons['confusion'], p_end + (1.0 - p_end) * 0.5, 1.0)
    acts = (wake * o.where(status == dc.ST['frz'], 0.2, 1.0) * o.where(status == dc.ST['par'], 0.75, 1.0) * conf
            * o.where(mons['truant_loaf'] | mons['mustrecharge'], 0.0, 1.0))
    # Protect / Detect / Endure (data/mods/gen5 stall, counterMax 8 in gen4, inherited): 1, 1/2, 1/4, then 1/8
    n = mons['stall_count']
    protect = 1.0 / o.f32(o.where(n <= 0, 1, o.where(n == 1, 2, o.where(n == 2, 4, 8))))
    wish = o.where(wish_pending[:, None] & alive,
                   o.f32(o.minimum(hp + o.maximum(dc._fdiv(mh, 2), 1), mh)) / o.f32(mh), 0.0)
    best = lambda name: o.amax(o.where(valid, cells[name], 0.0), 2)        # [B, 6 attacker, 6 target]
    entry_ko = mons['present'] & ~mons['active'] & (mons_raw['hp'] > 0) & (hp <= 0)
    cols = dict(
        residual_frac_per_turn=o.f32(net) / o.f32(mh), residual_faint_turns=o.f32(faint),
        leech_drain_frac=o.f32(leech_in - drain1) / o.f32(mh), wish_hp_after=wish,
        entry_hp_frac=o.f32(hp) / o.f32(mh), entry_ko=o.f32(entry_ko), wake_chance=wake, acts_chance=acts,
        protect_success=protect, p_choice_band=o.f32(mons['item'] == dc.IT['choiceband']),
        p_leftovers=o.f32(lefties), p_lum=o.f32(mons['lum']), def_class_entropy=0.0 * o.f32(hp),
        atk_class_entropy=0.0 * o.f32(hp), tail_move_mass=0.0 * o.f32(hp),
        sum_ko1_dealt=o.sum(best('ko1'), -1), sum_ko2_dealt=o.sum(best('ko2'), -1))
    keep = mons['present'] & (mons_raw['hp'] > 0) & mons['sp_valid'] & (mons['max_hp'] > 0)
    return {k: o.where(keep, o.f32(v), 0.0) for k, v in cols.items()}


def field_block(o, own, opp, nums, law_lanes):
    """field [B]: alive counts, their unrevealed count, total HP fractions, the posterior's conflict counts (lane 131 of
    tokens 23-28, read only with the law's lanes on; slot j of tokens 23-28 is slot j of tokens 7-12)."""
    own_alive = own['present'] & (own['hp'] > 0)
    opp_alive = opp['present'] & (opp['frac'] > 0)
    unrevealed = 6 - o.sum(o.i32(opp['present']), -1)
    if law_lanes:
        conflict = nums[:, 23:29, CONFLICT_LANE] > 0.5
    else:
        conflict = opp['present'] & ~opp['present']
    conflict = conflict & opp['present']
    hp_frac = o.where(own_alive, o.f32(own['hp']) / o.f32(o.maximum(own['max_hp'], 1)), 0.0)
    return dict(alive_mine=o.f32(o.sum(o.i32(own_alive), -1)),
                alive_theirs=o.f32(o.sum(o.i32(opp_alive), -1) + unrevealed), unrevealed_theirs=o.f32(unrevealed),
                hp_total_mine=o.sum(hp_frac, -1),
                hp_total_theirs=o.sum(o.where(opp_alive, opp['frac'], 0.0), -1) + o.f32(unrevealed),
                conflict_active=o.f32(o.sum(o.i32(conflict & opp['active']), -1)),
                conflict_bench=o.f32(o.sum(o.i32(conflict & ~opp['active']), -1)))


# ----------------------------------------------------------------------------------------------------------------------
# Canonical features (PREREG 1.5): fixed normalisation by column type, masked, rounded to float16 on every backend

COMMON_CELL = ('computed', 'log2_eff', 'immune', 'stab', 'hit_chance', 'crit_chance', 'min_frac', 'expected_frac',
               'max_frac', 'expected_frac_of_max', 'capped_expected_frac', 'crit_max_frac', 'ko1', 'ko2', 'ko3',
               'ko_n_computed', 'hits_to_ko_min', 'hits_to_ko_max', 'env_min_frac', 'env_max_frac', 'sd_expected_frac',
               'p_mod', 'truncated_mass', 'breaks_sub', 'recoil_frac', 'self_ko', 'status_can_land', 'status_block_prob',
               'pursuit_switch_frac')
THEIRS_ONLY = ('p_move', 'locked_out', 'reserved', 'in_pool')
MINE_FEATURES = COMMON_CELL + MINE_SETUP                        # F_mine = 44
THEIRS_FEATURES = COMMON_CELL + THEIRS_ONLY + THEIRS_SETUP      # F_theirs = 48
GROUPS = dict(mine=MINE_FEATURES, theirs=THEIRS_FEATURES, move_desc=DESC_COLUMNS, pair=PAIR_COLUMNS, mon=MON_COLUMNS,
              field=FIELD_COLUMNS)
FRAC_CURRENT = ('min_frac', 'expected_frac', 'max_frac', 'capped_expected_frac', 'crit_max_frac', 'env_min_frac',
                'env_max_frac', 'recoil_frac', 'pursuit_switch_frac')
FRAC_MAX = ('expected_frac_of_max', 'heal_frac', 'residual_frac_per_turn', 'leech_drain_frac', 'wish_hp_after',
            'entry_hp_frac')
CAPS = dict(hits_to_ko_min=8, hits_to_ko_max=8, residual_faint_turns=16, pp_left=64, base_power=150, priority=5,
            sum_ko1_dealt=6, sum_ko2_dealt=6, alive_mine=6, alive_theirs=6, unrevealed_theirs=6, hp_total_mine=6,
            hp_total_theirs=6, conflict_active=6, conflict_bench=6)


def normalisation():
    """{group: {column: (kind, parameters)}}: the fixed constants of PREREG 1.5 (hashed into the declaration)."""
    def kind(name):
        if name in FRAC_CURRENT or name.endswith(('_expected_frac_1', '_expected_frac_2')):
            return ('affine', -0.5 / 0.5, 1 / 0.5, 0.0, 4.0)          # clip [0, 4], (x - 0.5) / 0.5
        if name in FRAC_MAX:
            return ('affine', -0.25 / 0.25, 1 / 0.25, -1.0, 4.0)     # clip [-1, 4], (x - 0.25) / 0.25
        if name in CAPS:
            return ('affine', 0.0, 1.0 / CAPS[name], None, None)
        if name == 'log2_eff':
            return ('affine', 0.0, 0.5, None, None)
        if name == 'speed_log_ratio':
            return ('affine', 0.0, 0.5, -2.0, 2.0)
        if name.endswith('_entropy'):
            return ('affine', 0.0, 1.0 / float(np.log(4.0)), None, None)
        if name == 'sd_expected_frac':
            return ('affine', 0.0, 1 / 0.5, None, None)
        return ('identity',)
    return {group: {name: kind(name) for name in names} for group, names in GROUPS.items()}


def normalisation_sha256():
    import hashlib
    import json
    return hashlib.sha256(json.dumps(normalisation(), sort_keys=True).encode()).hexdigest()


def _f16(o, x):
    if o.name == 'torch':
        return x.to(o.torch.float16)
    if o.name == 'jax':
        return x.astype(o.xp.float16)
    return np.asarray(x).astype(np.float16)


def _column_mask(group, name, masks):
    if group in ('mine', 'theirs'):
        status = masks['status_' + group]
        if name in ('status_can_land', 'status_block_prob'):
            return status
        if name in ('hit_chance',) + THEIRS_ONLY:
            return masks[group] | status
        return masks[group]
    return masks.get(group)


def features(out, ops):
    """Canonical float16 features {group: [..., F]} of compute()'s output, columns in GROUPS order. Each column is
    normalised by its fixed constants, then zeroed where its cell / move / pair / mon is absent (a setup column where its
    block is not computed), then rounded to float16 (IEEE round-to-nearest-even) on every backend."""
    o = ops
    norm = normalisation()
    result = {}
    for group, names in GROUPS.items():
        raw, cols = out[group], []
        for name in names:
            x = o.f32(raw[name])
            spec = norm[group][name]
            if spec[0] == 'affine':
                _, shift, scale, lo, hi = spec
                if lo is not None:
                    x = o.clip(x, lo, hi)
                x = x * scale + shift
            mask = _column_mask(group, name, out['masks'])
            for prefix in ('atk_boost_', 'def_boost_'):
                if group in ('mine', 'theirs') and name.startswith(prefix):
                    mask = raw[prefix + 'computed'] > 0.5
            if mask is not None:
                x = o.where(mask, x, 0.0)
            cols.append(x)
        result[group] = _f16(o, o.stack(cols, -1))
    m = out['masks']
    # the model layer's presence masks and token -> cell indices (stored with the features)
    result.update(cell_mine=m['mine'] | m['status_mine'], cell_theirs=m['theirs'] | m['status_theirs'],
                  pair_present=m['pair'], mon_present=m['mon'])
    result['index'] = {k: (v if k.startswith(('has_', 'switch_ok', 'action_ok')) else o.i32(v))
                       for k, v in out['index'].items()}
    return result


# ----------------------------------------------------------------------------------------------------------------------
# M3 mixtures over the K1 classes (COMBINED 2.3; PREREG 1.6 item 2): every class with weight > 0 is evaluated (the exact
# mixture; the extra-class budget of PREREG 1.7 replaces this in a later step, with truncated_mass)

MIX_FIRST = ('computed', 'log2_eff', 'stab', 'min_frac', 'max_frac', 'crit_max_frac', 'hits_to_ko_min', 'hits_to_ko_max',
             'ko_n_computed', 'self_ko')


def _seq_sum(o, x, axis=-1):
    """Sum along ``axis`` by sequential adds (one operation order in every backend)."""
    x = o.moveaxis(x, axis, -1) if axis != -1 else x
    total = x[..., 0]
    for c in range(1, x.shape[-1]):
        total = total + x[..., c]
    return total


def defender_classes(o, CT, opp, species, held):
    """Their mons [B, 6] with a trailing defender-class axis [B, 6, Cd]: the class's Def, SpD and max HP (current HP
    re-estimated from the public HP fraction as v1 estimates it; a Substitute's HP from its public fraction), the
    representative member's ability and item, Leftovers and White Herb only while an item is held (``held`` [B, 6]);
    a revealed item replaces the classes' items (P's semantics: held and revealed = that item with certainty)."""
    take = lambda key: o.take(CT[key], species)
    view = {k: v[..., None] for k, v in opp.items() if k != 'possible5' and len(v.shape) == 2}
    mh = take('def_max_hp')
    mhf = o.f32(o.maximum(mh, 1))
    est = o.i32(o.floor(opp['frac'][..., None] * mhf + 0.5))
    h = held[..., None]
    rev = opp['rev_it'][..., None]   # a revealed item is the one held now (a Trick swap lands here): every class holds it
    view.update({'def': take('def_def'), 'spd': take('def_spd'), 'max_hp': mh,
                 'hp': o.where(opp['frac'][..., None] > 0, o.minimum(o.maximum(est, 1), o.maximum(mh, 1)), 0),
                 'leftovers': o.where(rev, view['leftovers'], take('def_leftovers') > 0) & h,
                 'ability': take('def_rep_ability'), 'ability5': take('def_rep_ability5'),
                 'item': o.where(h, o.where(rev, view['item'], take('def_rep_item')), 0),
                 'it_type': o.where(h, o.where(rev, view['it_type'], take('def_rep_it_type')), -1),
                 'white_herb': o.where(rev, view['white_herb'], take('def_rep_white_herb') > 0) & h,
                 'sub_hp': o.where(view['substitute'], o.i32(o.floor(opp['sub_frac'][..., None] * mhf + 0.5)),
                                   dc._fdiv(o.maximum(mh, 1), 4)),
                 'ok': view['ok'] & (mh > 0)})
    return view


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
    e = o.f32(cols['expected_frac'])
    ebar = mean(e)
    out['env_min_frac'] = o.where(ok, -o.amax(o.where(live, -o.f32(cols['min_frac']), -big), -1), 0.0)
    out['env_max_frac'] = o.where(ok, o.amax(o.where(live, o.f32(cols['max_frac']), -big), -1), 0.0)
    var = _seq_sum(o, qn * (e - ebar[..., None]) * (e - ebar[..., None]))
    out['sd_expected_frac'] = o.maximum(var, 0.0) ** 0.5
    out['p_mod'] = mean(p_mod) if p_mod is not None else 0.0 * ebar
    out['truncated_mass'] = 0.0 * ebar
    return {k: o.where(ok, o.f32(v), 0.0) for k, v in out.items()}, ok


K_ACTIVE, K_BENCH = 3, 2      # class budget per slot: cells involving their active / bench


def top_classes(o, q, valid, active, k_active=K_ACTIVE, k_bench=K_BENCH):
    """Per slot, the indices [..., K_ACTIVE] of its likeliest valid classes (weight, ties lowest index) and whether each
    is kept: all K_ACTIVE where ``active`` (broadcast to q's leading shape), K_BENCH otherwise."""
    C = q.shape[-1]
    qv = o.where(valid, q, -1.0)
    taken = valid & ~valid
    idx, has = [], []
    for r in range(k_active):
        cand = o.where(taken, -2.0, qv)
        top = o.amax(cand, -1)
        found, sel = top < -3, []
        for c in range(C):
            hit = (cand[..., c] == top) & ~found
            sel.append(hit)
            found = found | hit
        onehot = o.stack(sel, -1) & (top >= 0)[..., None]
        idx.append(o.argmax(onehot, -1))
        keep = o.any(onehot, -1)
        if r >= k_bench:
            keep = keep & active
        has.append(keep)
        taken = taken | onehot
    return o.stack(idx, -1), o.stack(has, -1)


def gather_classes(o, view, idx, C):
    """``view`` with its class axis (last, length C) reduced to the kept classes ``idx`` (broadcast); other fields as is."""
    out = {}
    for key, v in view.items():
        if len(v.shape) == len(idx.shape) and v.shape[-1] == C:
            out[key] = o.take_last(v, idx)
        else:
            out[key] = v
    return out


def class_envelope(o, T, att, mv, dfn, weather, valid):
    """Damage-only pass over every class: (min_frac, max_frac) of the first use [..., C] (the envelope of the classes
    the budget does not evaluate in full)."""
    shape = tuple(valid.shape)
    bc = lambda d: {k: o.broadcast_to(v, shape) for k, v in d.items() if k != 'possible5'}
    att, mv, dfn = bc(att), bc(mv), bc(dfn)
    W, rem, perm = (o.broadcast_to(weather[k], shape) for k in ('code', 'remaining', 'permanent'))
    sup = dc._is(att['ability'], dc.SUPPRESSORS) | dc._is(dfn['ability'], dc.SUPPRESSORS)
    weathers, _ = use_weather(o, mv, W, rem, perm, sup, steps=1)
    flags, bases = use_bases(o, T, att, mv, dfn, weathers, att['white_herb'], steps=1)
    nc, _ = bases[0]
    fixed = mv['fixed_level']
    fixed_dmg = o.where(_immune(flags, fixed), 0, att['level'])
    curf = o.f32(o.maximum(dfn['hp'], 1))
    lo = o.where(fixed, fixed_dmg, dc.roll(o, nc, 85) * mv['hits'])
    hi = o.where(fixed, fixed_dmg, dc.roll(o, nc, 100) * mv['hits'])
    frac = lambda x: o.clip(o.f32(x) / curf, 0.0, 4.0)
    return o.where(valid, frac(lo), 0.0), o.where(valid, frac(hi), 0.0)


def budget_columns(o, mixed, ok, q_all, valid_all, env):
    """The budget's columns over every class: envelope (damage-only pass) and the truncated weight share."""
    lo, hi = env
    live = valid_all & (q_all > 0)
    big = 1e30
    total = _seq_sum(o, o.where(valid_all, q_all, 0.0))
    env_min = -o.amax(o.where(live, -lo, -big), -1)
    env_max = o.amax(o.where(live, hi, -big), -1)
    mixed['env_min_frac'] = o.where(ok, env_min, 0.0)
    mixed['env_max_frac'] = o.where(ok, env_max, 0.0)
    return total


DEF_MOD_CODES = tuple(dc.AB[a] for a in sorted(dc.DEF_MOD_ABILITIES) if a in dc.AB)


def pool_boost_choice(o, T, CT, CW, species, opp, offensive):
    """Their likeliest boosting move over the species' pool (PREREG 1.6 item 6: highest p_move, ties table order):
    offensive raises Atk or SpA, defensive Def or SpD; a Ghost user's Curse is no boost. Returns (exists [B, 6], stages
    per use {stat: [B, 6]}, Belly Drum [B, 6], p_move [B, 6])."""
    pool_rows = o.take(CT['pool_row'], species)
    pv = o.take(CT['pool_valid'], species)
    boost = lambda st: o.take(T['mv_boost_' + st], pool_rows)
    ghost = (opp['d1'] == dc.TY['ghost']) | (opp['d2'] == dc.TY['ghost'])
    curse = o.take(T['mv_curse'], pool_rows) & ghost[..., None]
    keys = ('atk', 'spa') if offensive else ('def', 'spd')
    flag = pv & ~curse & ((boost(keys[0]) > 0) | (boost(keys[1]) > 0))
    pm = o.where(flag, CW['p_move'], -1.0)
    top = o.amax(pm, -1)
    found, sel = top < -2, []
    for p_ in range(pm.shape[-1]):
        hit = (pm[..., p_] == top) & ~found & flag[..., p_]
        sel.append(hit)
        found = found | hit
    first = o.stack(sel, -1)
    exists = o.any(first, -1) & (top > 0)
    stages = {st: o.sum(o.where(first, boost(st), 0), -1) for st in ('atk', 'def', 'spa', 'spd')}
    belly = o.any(first & o.take(T['mv_bellydrum'], pool_rows), -1) & offensive
    return exists, stages, belly, o.where(exists, top, 0.0)


def _mine_mixture(o, T, CT, CW, species, known, opp, own_e, spikes, held, att_m, mv_m, wx, valid_m, status_m, def_keys,
                  view_own, has_own, view_opp, has_opp, opp_e, a3=None):
    """``mine`` cells as mixtures over their defender classes (their slot j's posterior lanes): every column per class,
    then mix(). Status cells mix can-land and the ability block over the classes; setup blocks (a) and (d) per class."""
    held = (opp['present'] | ~opp['present']) if held is None else held
    opp_c = defender_classes(o, CT, opp, species, held)
    opp_ce = after_entry(o, opp_c, spikes['opp'][:, None])
    # a class is evaluated where it has weight and its mon is alive after entry (Spikes damage depends on its max HP)
    cval = o.take(CT['def_valid'], species) & (CW['p_def'] > 0) & known[..., None] & (opp_ce['hp'] > 0)   # [B, 6, Cd]
    X = lambda d: {k: v[..., None] for k, v in d.items()}
    att_c, mv_c, wx_c = X(att_m), X(mv_m), X(wx)
    dfn_c = {k: opp_ce[k][:, None, None, :, :] for k in def_keys + STATUS_DEF_KEYS[:-1]}
    Cd = cval.shape[-1]
    valid_all = valid_m[..., None] & cval[:, None, None, :, :]
    env = class_envelope(o, T, att_c, mv_c, dfn_c, wx_c, valid_all)
    q_all = CW['p_def'][:, None, None, :, :]
    idx, kept = top_classes(o, CW['p_def'], cval, opp['active'] & opp['present'])                               # [B, 6, K]
    dfn_c = gather_classes(o, dfn_c, idx[:, None, None, :, :], Cd)
    opp_ce = gather_classes(o, opp_ce, idx, Cd)
    p_kept = o.take_last(CW['p_def'], idx)
    cval = kept
    valid_c = valid_m[..., None] & cval[:, None, None, :, :]
    cols = cell_block(o, T, att_c, mv_c, dfn_c, wx_c, valid_c, a3=a3)
    apply_setup = getattr(o, 'a3_setup_block', setup_block)
    off, dfs = ('atk', 'spa'), ('def', 'spd')
    A5 = lambda d: {k: v[:, :, None, None, None] for k, v in d.items()}
    D5 = lambda d: {k: v[:, None, None, :, :] for k, v in d.items()}
    ex_a, b_a, bd_a = boost_choice(o, view_own, has_own, own_e, True)
    cols.update(apply_setup(o, T, att_c, mv_c, dfn_c, wx_c, valid_c, ex_a[:, :, None, None, None],
                            lambda u: ({k: v for k, v in A5(boosted(o, own_e, b_a, bd_a, u, off)).items() if k in att_c},
                                       dfn_c), 'atk_boost_', a3=a3))
    ex_d, b_d, _, p_d = pool_boost_choice(o, T, CT, CW, species, opp, False)   # their likeliest defensive boost
    b_dc = {k: v[..., None] for k, v in b_d.items()}
    no = (ex_d & ~ex_d)[..., None]
    cols.update(apply_setup(o, T, att_c, mv_c, dfn_c, wx_c, valid_c, ex_d[:, None, None, :, None],
                            lambda u: (att_c, {k: v for k, v in D5(boosted(o, opp_ce, b_dc, no, u, dfs)).items()
                                               if k in dfn_c}), 'def_boost_', p_move=p_d[:, None, None, :, None], a3=a3))
    q = p_kept[:, None, None, :, :]
    p_mod = o.f32(dc._is(dfn_c['ability'], DEF_MOD_CODES) & ~opp['ab_known'][:, None, None, :, None])
    mine, ok = mix(o, cols, q, valid_c, p_mod=p_mod)
    total = budget_columns(o, mine, ok, q_all, valid_all, env)
    kept_mass = _seq_sum(o, o.where(valid_c, q, 0.0))
    mine['truncated_mass'] = o.where(ok, o.maximum(1.0 - kept_mass / o.maximum(total, 1e-30), 0.0), 0.0)
    # status cells: P(the status can land) and P(an ability blocks it) over the classes (each class's ability known)
    status_c = status_m[..., None] & cval[:, None, None, :, :]
    zero5 = 0 * dfn_c['ability5']
    dfn_s = dict(dfn_c, possible5=o.stack([zero5, zero5], -1))
    sleep = spikes['sleep_blocks_own'][:, None, None, None, None]
    can, _, acc = status_block(o, att_c, mv_c, dfn_s, wx_c, sleep, status_c)
    can0, _, _ = status_block(o, att_c, mv_c, dict(dfn_s, ability5=zero5), wx_c, sleep, status_c)
    qs = o.where(status_c, q, 0.0)
    total = _seq_sum(o, qs)
    ok_s = total > 0
    qn = qs / o.maximum(total, 1e-30)[..., None]
    smean = lambda x: o.where(ok_s, _seq_sum(o, qn * o.f32(x)), 0.0)
    mine['status_can_land'] = smean(can)
    mine['status_block_prob'] = smean(o.f32(can0 > can))
    mine['hit_chance'] = mine['hit_chance'] + smean(acc)
    return mine, valid_m & ok, status_m & ok_s, CW


PHYS_TYPE_CODES = tuple(dc.TY[t] for t in dc._PHYS_TYPES)
OFF_MOD_ITEM_CODES = tuple(dc.IT[i] for i in ('choiceband', 'thickclub', 'lightball', 'souldew'))
OFF_MOD_ABILITY_CODES = tuple(dc.AB[a] for a in sorted(dc.OFF_MOD_ABILITIES) if a in dc.AB)


def _gather_pool(o, table, species, cp):
    """table[species, cp] for a per-species pool table [S1, P, ...], species [B, 6] and pool indices cp [B, 6, M]."""
    S1, P = table.shape[0], table.shape[1]
    flat = o.reshape(table, (S1 * P,) + tuple(table.shape[2:]))
    return o.take(flat, species[..., None] * P + o.maximum(cp, 0))


def their_candidates(o, T, CT, species, opp, M, R):
    """Their move axis (PREREG 1.6 item 3) per slot [B, 6, M]: the top M - R pool moves in table order, then R reserved
    slots for revealed moves outside them (bucket order; the encoder sorts its buckets, so reveal order is not public).
    A revealed move outside the species' pool gets a reserved slot with in_pool = 0 (its cells are not computed).
    Returns cp (pool index, -1 if none), row (vocabulary row of the move's tables), reserved, in_pool, valid, and bucket
    (the revealed bucket holding the move, -1 if unrevealed: its PP)."""
    K = M - R
    pk = o.take(CT['pool_key'], species)
    pv = o.take(CT['pool_valid'], species) & (species > 0)[..., None]
    prow = o.take(CT['pool_row'], species)
    rk = o.where(opp['revealed'], o.take(T['mv_key'], opp['moves']), 0)                       # [B, 6, 16]
    match = (rk[..., :, None] == pk[..., None, :]) & (rk[..., :, None] > 0) & pv[..., None, :]  # [B, 6, 16, P]
    in_pool_b = o.any(match, -1)
    pidx_b = o.where(in_pool_b, o.argmax(match, -1), -1)
    outside = opp['revealed'] & (rk > 0) & ((pidx_b < 0) | (pidx_b >= K))
    positions = 0 * pk[..., :K] + o.arange(K)                                                 # [B, 6, K]
    top_valid = pv[..., :K]
    hit = (pidx_b[..., :, None] == positions[..., None, :]) & in_pool_b[..., :, None]          # [B, 6, 16, K]
    hit_t = o.moveaxis(hit, -2, -1)                                                            # [B, 6, K, 16]
    top_bucket = o.where(o.any(hit_t, -1), o.argmax(hit_t, -1), -1)
    cp = [o.where(top_valid, positions, -1)]
    row = [prow[..., :K]]
    reserved, in_pool, valid, bucket = [0 * positions > 0], [top_valid], [top_valid], [top_bucket]
    rank = o.cumsum(outside, -1) - 1
    for r in range(R):
        sel = outside & (rank == r)
        has = o.any(sel, -1)
        b = o.argmax(sel, -1)
        p_ = o.take_last(pidx_b, b[..., None])[..., 0]
        tok = o.take_last(opp['moves'], b[..., None])[..., 0]
        prow_r = o.take_last(prow, o.maximum(p_, 0)[..., None])[..., 0]
        cp.append(o.where(has, p_, -1)[..., None])
        row.append(o.where(has & (p_ >= 0), prow_r, o.where(has, tok, 0))[..., None])
        reserved.append(has[..., None])
        in_pool.append((has & (p_ >= 0))[..., None])
        valid.append(has[..., None])
        bucket.append(o.where(has, b, -1)[..., None])
    cat = lambda xs: o.concat(xs, -1)
    return dict(cp=cat(cp), row=cat(row), reserved=cat(reserved), in_pool=cat(in_pool), valid=cat(valid),
                bucket=cat(bucket))


def attacker_classes(o, CT, opp, species, cand, held):
    """Their mons per candidate move and attacker class [B, 6, M, Ca]: the class's attacking stat (Atk or SpA as the
    move uses it), max HP where the class reads it (else the public estimate; current HP re-estimated from the
    fraction), its first member's ability and item (held-gated); every other field broadcast [B, 6, 1, 1]."""
    take = lambda key: _gather_pool(o, CT[key], species, cand['cp'])
    E = lambda v: v[..., None, None]
    view = {k: E(v) for k, v in opp.items() if k != 'possible5' and len(v.shape) == 2}
    stat = take('atk_stat')
    mh = o.where(take('atk_max_hp') >= 0, take('atk_max_hp'), E(opp['max_hp']))
    est = o.i32(o.floor(E(opp['frac']) * o.f32(o.maximum(mh, 1)) + 0.5))
    h = E(held)
    rev = E(opp['rev_it'])          # a revealed item is the one held now (a Trick swap): every class holds it
    view.update(atk=stat, spa=stat, max_hp=mh,
                hp=o.where(E(opp['frac']) > 0, o.minimum(o.maximum(est, 1), o.maximum(mh, 1)), 0),
                ability=take('atk_rep_ability'), ability5=take('atk_rep_ability5'),
                item=o.where(h, o.where(rev, view['item'], take('atk_rep_item')), 0),
                it_type=o.where(h, o.where(rev, view['it_type'], take('atk_rep_it_type')), -1),
                white_herb=o.where(rev, view['white_herb'], take('atk_rep_white_herb') > 0) & h)
    return view


def candidate_moves(o, T, CT, species, cand):
    """move_view of each candidate [B, 6, M, Ca]: Hidden Power takes its type and power from the attacker class."""
    take = lambda key: _gather_pool(o, CT[key], species, cand['cp'])
    view = {k: v[..., None] for k, v in move_view(o, T, cand['row']).items()}
    hp = (_gather_pool(o, CT['pool_hp'], species, cand['cp']) & cand['in_pool'])[..., None]
    hp_type, hp_power = take('atk_hp_type'), take('atk_hp_power')
    view['type'] = o.where(hp, hp_type, view['type'])
    view['bp'] = o.where(hp, hp_power, view['bp'])
    view['phys'] = o.where(hp, dc._is(hp_type, PHYS_TYPE_CODES), view['phys'])
    view['computed'] = o.where(hp, hp_type >= 0, view['computed'])
    return view


def _theirs_mixture(o, T, CT, CW, cats, nums, opp, opp_e, own, own_e, spikes, held, weather, def_keys, view_own,
                    has_own, species, known, M, R, a3=None):
    """``theirs`` cells [B, 6 j, M, 6 i] over their candidate axis, each a mixture over the move's attacker classes;
    status cells; setup blocks (c) (their likeliest offensive boosting candidate, with its p_move) and (b) (my mon's
    first defensive boosting move); the candidates' descriptors. Returns (theirs, valid, status, cand, desc, has).
    With ``a3``, the cells are evaluated only on the live (their slot, candidate) units (candidate compaction: the
    padding past a species' pool, empty reserved slots, unknown slots skipped), bitwise the full evaluation."""
    cand = their_candidates(o, T, CT, species, opp, M, R)
    held = (opp['present'] | ~opp['present']) if held is None else held
    att = attacker_classes(o, CT, opp, species, cand, held)
    att = after_entry(o, att, spikes['opp'][:, None, None])
    mvc = candidate_moves(o, T, CT, species, cand)
    Ca = CT['atk_valid'].shape[-1]
    p_atk = o.stack([o.take_last(CW['p_atk'][..., a], o.maximum(cand['cp'], 0)) for a in range(Ca)], -1)
    p_move = o.where(cand['in_pool'], o.take_last(CW['p_move'], o.maximum(cand['cp'], 0)), 0.0)
    p_move = o.where(cand['reserved'] & ~cand['in_pool'], 1.0, p_move)
    cval = (_gather_pool(o, CT['atk_valid'], species, cand['cp']) & (p_atk > 0) & cand['in_pool'][..., None]
            & known[..., None, None] & (att['hp'] > 0))                                        # [B, 6, M, Ca]
    boost_c = pool_boost_choice(o, T, CT, CW, species, opp, True)    # (c): their likeliest offensive boosting move
    boost_b = boost_choice(o, view_own, has_own, own_e, False)[:2]   # (b): my mon's first defensive boosting move
    unrevealed_item = ~(nums[:, 7:13, dc.LAYOUT['REVEALED_ITEM']] > 0.5)
    cand_ok = cand['valid'] & cand['in_pool']
    opp_k = {k: opp[k] for k in ('ok', 'active', 'present', 'ab_known')}
    args = (att, mvc, p_atk, cval, cand_ok, opp_k, own['ok'], own_e, weather, spikes['sleep_blocks_opp'],
            unrevealed_item, boost_c, boost_b)
    full = lambda: _theirs_core(o, T, *args, def_keys=def_keys, a3=a3)
    if a3 is None or 'jm' not in a3:
        theirs, ok, ok_s = full()
    else:
        live = cand_ok & (opp['ok'] & known)[:, :, None]                                      # [B, 6, M]
        theirs, ok, ok_s = _theirs_packed(o, T, live, args, def_keys, a3, full)
    alive_i = (own['ok'] & (own_e['hp'] > 0))[:, None, None, :]
    exists = ((ok | ok_s) | ((cand['reserved'] & ~cand['in_pool'])[..., None] & alive_i & opp['ok'][:, :, None, None]))
    theirs.update(p_move=o.where(exists, o.f32(p_move)[..., None], 0.0), locked_out=0.0 * theirs['min_frac'],
                  reserved=o.where(exists, o.f32(cand['reserved'])[..., None], 0.0),
                  in_pool=o.where(exists, o.f32(cand['in_pool'])[..., None], 0.0))
    # the candidates' descriptors (Hidden Power at its likeliest class's type and power)
    likeliest = o.argmax(o.stack([p_atk[..., a] == o.amax(p_atk, -1) for a in range(Ca)], -1), -1)
    one = {k: o.take_last(v, likeliest[..., None])[..., 0] if len(v.shape) == 4 and v.shape[-1] == Ca else v[..., 0]
           for k, v in mvc.items()}
    has = cand['valid']
    desc = descriptors(o, T, opp_e, one, o.maximum(cand['bucket'], 0), has, nums[:, 7:13], weather,
                       own_e, pp_ok=cand['bucket'] >= 0)
    return theirs, ok, ok_s, cand, desc, has


def _theirs_core(o, T, att, mvc, p_atk, cval, cand_ok, opp, own_ok, own_e, weather, sleep_opp, unrevealed_item,
                 boost_c, boost_b, *, def_keys, a3):
    """The ``theirs`` cells of _theirs_mixture over leading axes [B, J, M] (the full layout, or the packed live units
    as [cap, 1, 1]): class envelope, class budget, cells, setup blocks (c) and (b), mixture, status. Returns (columns
    [B, J, M, 6 i], valid, status)."""
    Ca = cval.shape[-1]
    I = lambda v: v[:, :, :, None, :]                                                         # insert my-mon axis
    att_keys = dc.ATT_KEYS + ('white_herb', 'ability5')
    att_c = {k: I(o.broadcast_to(att[k], tuple(att['atk'].shape)) if k in att else att[k]) for k in att_keys}
    mv_c = {k: I(v) for k, v in mvc.items()}
    dfn_c = {k: own_e[k][:, None, None, :, None] for k in def_keys + STATUS_DEF_KEYS[:-1]}
    wx_c = {k: v[:, None, None, None, None] for k, v in weather.items()}
    alive_i = (own_ok & (own_e['hp'] > 0))[:, None, None, :, None]
    base = cand_ok[..., None, None] & opp['ok'][:, :, None, None, None] & alive_i
    valid_all = base & mv_c['computed'] & I(cval)
    env = class_envelope(o, T, att_c, mv_c, dfn_c, wx_c, valid_all)
    q_all = I(p_atk)
    # the class budget: K_ACTIVE classes per move where their active attacks, K_BENCH for their bench
    idx, kept = top_classes(o, p_atk, cval, (opp['active'] & opp['present'])[:, :, None])
    att = gather_classes(o, att, idx, Ca)
    mvc = gather_classes(o, mvc, idx, Ca)
    p_atk = o.take_last(p_atk, idx)
    cval = kept
    att_c = {k: I(o.broadcast_to(att[k], tuple(att['atk'].shape)) if k in att else att[k]) for k in att_keys}
    mv_c = {k: I(v) for k, v in mvc.items()}
    valid_c = base & mv_c['computed'] & I(cval)
    cols = cell_block(o, T, att_c, mv_c, dfn_c, wx_c, valid_c, a3=a3)
    apply_setup = getattr(o, 'a3_setup_block', setup_block)
    off, dfs = ('atk', 'spa'), ('def', 'spd')
    exists_c, b_c, bd_c, p_c = boost_c
    E4 = lambda v: v[:, :, None, None, None]
    E = lambda v: v[..., None, None]
    cols.update(apply_setup(o, T, att_c, mv_c, dfn_c, wx_c, valid_c, E4(exists_c),
                            lambda u: ({k: I(v) for k, v in boosted(o, att, {s_: E(v) for s_, v in b_c.items()},
                                                                       E(bd_c), u, off).items() if k in att_c}, dfn_c),
                            'atk_boost_', p_move=E4(p_c), a3=a3))
    ex_b, b_b = boost_b
    D5 = lambda d: {k: v[:, None, None, :, None] for k, v in d.items()}
    cols.update(apply_setup(o, T, att_c, mv_c, dfn_c, wx_c, valid_c, ex_b[:, None, None, :, None],
                            lambda u: (att_c, {k: v for k, v in D5(boosted(o, own_e, b_b, ex_b & ~ex_b, u, dfs)).items()
                                               if k in dfn_c}), 'def_boost_', a3=a3))
    q = I(p_atk)
    mod_item = (dc._is(att_c['item'], OFF_MOD_ITEM_CODES)
                | ((att_c['item'] == dc.IT['typeboost']) & (att_c['it_type'] == mv_c['type'])))
    mod_ab = dc._is(att_c['ability'], OFF_MOD_ABILITY_CODES)
    p_mod = o.f32((mod_item & unrevealed_item[:, :, None, None, None]) | (mod_ab & ~opp['ab_known'][:, :, None, None, None]))
    theirs, ok = mix(o, cols, q, valid_c, p_mod=p_mod)
    total = budget_columns(o, theirs, ok, q_all, valid_all, env)
    kept_mass = _seq_sum(o, o.where(valid_c, q, 0.0))
    theirs['truncated_mass'] = o.where(ok, o.maximum(1.0 - kept_mass / o.maximum(total, 1e-30), 0.0), 0.0)
    # status cells: can-land is my mon's (known); accuracy mixes over their classes
    status_c = (base & (mv_c['status_kind'] > 0) & I(cval))
    dfn_s = dict(dfn_c, possible5=own_e['possible5'][:, None, None, :, None, :])
    sleep = sleep_opp[:, None, None, None, None]
    can, maybe, acc = status_block(o, att_c, mv_c, dfn_s, wx_c, sleep, status_c)
    qs = o.where(status_c, q, 0.0)
    total = _seq_sum(o, qs)
    ok_s = total > 0
    qn = qs / o.maximum(total, 1e-30)[..., None]
    smean = lambda x: o.where(ok_s, _seq_sum(o, qn * o.f32(x)), 0.0)
    theirs['status_can_land'] = smean(can)
    theirs['status_block_prob'] = smean(maybe)
    theirs['hit_chance'] = theirs['hit_chance'] + smean(acc)
    return theirs, ok, ok_s


def _theirs_packed(o, T, live, args, def_keys, a3, full):
    """_theirs_core on the live (their slot, candidate) units only: every input gathered to [cap, 1, 1, ...] (the
    units pooled over the call's rows; cap = A3's ``jm`` share of the 6 x M units per row), the outputs scattered back
    over zeros (a unit with no live unit's cells is all-zero, not valid, no status). Past the cap: successive chunks of
    cap units (_chunks; Torch: ``full()``)."""
    att, mvc, p_atk, cval, cand_ok, opp_k, own_ok, own_e, weather, sleep_opp, unrevealed_item, boost_c, boost_b = args
    B, J, M = (int(d) for d in live.shape)
    n = B * J * M
    cap = _a3_cap((B, J * M), a3['jm'])
    flat = o.reshape(live, (n,))
    census = getattr(o, 'a3_census', None)
    if census is not None:
        census.setdefault('jm', []).append(_numpy(o, o.reshape(live, (B, -1))).sum(1))
    pos = o.cumsum(flat, 0) - 1

    def chunk(start, carry):
        """_theirs_core on the live units ranked start .. start + cap - 1, scattered into ``carry`` ([n, 6] each)."""
        first = _is_zero(start)
        select = getattr(o, 'a3_chunk_indices', _chunk_indices)
        idx = select(o, flat, pos, start, cap)
        b_idx, bj_idx = dc._fdiv(idx, J * M), dc._fdiv(idx, M)

        def bjm(x):                                       # [B, J|1, M|1, *rest] -> [cap, 1, 1, *rest]
            rest = tuple(x.shape[3:])
            if x.shape[1] == 1 and x.shape[2] == 1:
                g = _take0(o, o.reshape(x, (B,) + rest), b_idx)
            elif x.shape[2] == 1:
                g = _take0(o, o.reshape(o.broadcast_to(x, (B, J, 1) + rest), (B * J,) + rest), bj_idx)
            else:
                g = _take0(o, o.reshape(o.broadcast_to(x, (B, J, M) + rest), (n,) + rest), idx)
            return o.reshape(g, (cap, 1, 1) + rest)

        def bj(x):                                        # [B, J, *rest] -> [cap, 1, *rest]
            rest = tuple(x.shape[2:])
            return o.reshape(_take0(o, o.reshape(x, (B * J,) + rest), bj_idx), (cap, 1) + rest)

        bm = lambda x: _take0(o, x, b_idx)               # [B, *rest] -> [cap, *rest]
        exists_c, b_c, bd_c, p_c = boost_c
        ex_b, b_b = boost_b
        cols, ok, ok_s = _theirs_core(
            o, T, {k: bjm(v) for k, v in att.items()}, {k: bjm(v) for k, v in mvc.items()}, bjm(p_atk), bjm(cval),
            bjm(cand_ok[..., None])[..., 0], {k: bj(v) for k, v in opp_k.items()}, bm(own_ok),
            {k: bm(v) for k, v in own_e.items()}, {k: bm(v) for k, v in weather.items()}, bm(sleep_opp),
            bj(unrevealed_item), (bj(exists_c), {k: bj(v) for k, v in b_c.items()}, bj(bd_c), bj(p_c)),
            (bm(ex_b), {k: bm(v) for k, v in b_b.items()}), def_keys=def_keys, a3=a3)
        at = pos if first else pos - start
        sel = (flat & (at < cap) if first else flat & (at >= 0) & (at < cap))[:, None]
        at = o.clip(at, 0, cap - 1)
        back = lambda v, prev: o.where(sel, _take0(o, o.reshape(v, (cap, -1)), at), prev)
        if carry is None:
            no = sel & ~sel
            return {k: back(v, 0.0) for k, v in cols.items()}, back(ok, no), back(ok_s, no)
        return {k: back(v, carry[0][k]) for k, v in cols.items()}, back(ok, carry[1]), back(ok_s, carry[2])

    def finish(carry):
        shape = lambda v: o.reshape(v, (B, J, M, -1))
        return {k: shape(v) for k, v in carry[0].items()}, shape(carry[1]), shape(carry[2])

    def init():                       # zeros shaped like the scattered outputs (traced once more, shapes only)
        import jax
        saved = getattr(o, 'a3_overflow', None)
        o.a3_overflow = None
        try:
            shapes = jax.eval_shape(lambda: chunk(0, None))
        finally:
            o.a3_overflow = saved
        return jax.tree.map(lambda v: o.xp.zeros(v.shape, v.dtype), shapes)

    count = o.xp.sum(flat.astype(o.xp.int32)) if o.name == 'jax' else flat.sum()
    return _chunks(o, count, cap, full, chunk, finish, init, 'jm')


def speed_classes(o, CT, opp_e, species):
    """Their mons [B, 6, Cs] per speed class: the class's Spe and its first member's ability (Swift Swim / Chlorophyll);
    stages and status as public (after entry)."""
    take = lambda key: o.take(CT[key], species)
    view = {k: v[..., None] for k, v in opp_e.items() if k != 'possible5' and len(v.shape) == 2}
    view.update(spe=take('spe_spe'), ability=take('spe_rep_ability'))
    return view


def _pair_mixture(o, T, CT, CW, species, known, own_e, opp_e, view_own, has_own, weather, pair):
    """pair columns over their speed classes (p_first, tie, the counterfactuals as probabilities; speed_log_ratio at
    the likeliest class; speed_ability_possible = P(a speed ability doubling them in the current weather)) and trapping
    as probabilities over their abilities."""
    Cs = CT['spe_valid'].shape[-1]
    sv = speed_classes(o, CT, opp_e, species)
    I = lambda d: {k: v[:, :, None, None] for k, v in d.items() if k != 'possible5' and len(v.shape) == 2}
    J = lambda d: {k: v[:, None, :, :] for k, v in d.items()}
    mi, tj = I(own_e), J(sv)
    W = weather['code'][:, None, None, None]
    sup = dc._is(mi['ability'], dc.SUPPRESSORS) | dc._is(tj['ability'], dc.SUPPRESSORS)
    first = lambda a, b: o.where(a > b, 1.0, o.where(a == b, 0.5, 0.0))
    s_i, s_j = speed(o, mi, W, sup), speed(o, tj, W, sup)
    my_boost = _first_speed_boost(o, view_own, has_own)[:, :, None, None]
    # their speed-raising move: the pool's likeliest (ties: table order)
    pool_rows = o.take(CT['pool_row'], species)
    spe_boost = o.where(o.take(CT['pool_valid'], species), o.take(T['mv_boost_spe'], pool_rows), 0)
    pm = o.where(spe_boost > 0, CW['p_move'], -1.0)
    top = o.amax(pm, -1)
    found, sel = top < -2, []
    for p_ in range(pm.shape[-1]):
        hit = (pm[..., p_] == top) & ~found & (spe_boost[..., p_] > 0)
        sel.append(hit)
        found = found | hit
    their_boost = o.where(top > 0, o.sum(o.where(o.stack(sel, -1), spe_boost, 0), -1), 0)[:, None, :, None]
    doubled = (((tj['ability'] == dc.AB['swiftswim']) & (W == dc.WX['raindance']))
               | ((tj['ability'] == dc.AB['chlorophyll']) & (W == dc.WX['sunnyday']))) & ~sup
    cols = dict(p_first=first(s_i, s_j), speed_log_ratio=o.log(o.f32(o.maximum(s_i, 1)) / o.f32(o.maximum(s_j, 1))),
                tie=o.f32(s_i == s_j), speed_ability_possible=o.f32(doubled),
                first_after_my_boost=first(speed(o, mi, W, sup, stage_add=my_boost), s_j),
                first_after_their_boost=first(s_i, speed(o, tj, W, sup, stage_add=their_boost)),
                first_if_they_paralysed=first(s_i, speed(o, tj, W, sup, paralysed=tj['status'] >= 0)))
    valid = (own_e['ok'] & (own_e['hp'] > 0))[:, :, None] & (opp_e['ok'] & (opp_e['hp'] > 0) & known)[:, None, :]
    cval = (o.take(CT['spe_valid'], species) & (CW['p_spe'] > 0))[:, None, :, :] & valid[..., None]
    q = CW['p_spe'][:, None, :, :]
    qv = o.where(cval, q, 0.0)
    total = _seq_sum(o, qv)
    ok = total > 0
    qn = qv / o.maximum(total, 1e-30)[..., None]
    out = dict(pair)
    for name, x in cols.items():
        if name == 'speed_log_ratio':
            topq = o.amax(qn, -1)
            found2, sel2 = topq < 0, []
            for c in range(Cs):
                hit = (qn[..., c] == topq) & ~found2
                sel2.append(hit)
                found2 = found2 | hit
            value = _seq_sum(o, o.where(o.stack(sel2, -1), o.f32(x), 0.0))
        else:
            value = _seq_sum(o, qn * o.f32(x))
        out[name] = o.where(ok, value, pair[name] * 0.0)
    # trapping over their abilities: mine by my known ability against their Levitate probability; theirs by theirs
    flying_j = ((opp_e['d1'] == dc.TY['flying']) | (opp_e['d2'] == dc.TY['flying']))[:, None, :]
    steel_j = ((opp_e['d1'] == dc.TY['steel']) | (opp_e['d2'] == dc.TY['steel']))[:, None, :]
    my_ab = own_e['ability5'][:, :, None]
    grounded_j = o.where(flying_j, 0.0, 1.0 - CW['p_levitate'][:, None, :])
    i_trap = o.where(my_ab == AB5['shadowtag'], 1.0, o.where(my_ab == AB5['arenatrap'], grounded_j,
                                                            o.where((my_ab == AB5['magnetpull']) & steel_j, 1.0, 0.0)))
    flying_i = ((own_e['d1'] == dc.TY['flying']) | (own_e['d2'] == dc.TY['flying']))[:, :, None]
    steel_i = ((own_e['d1'] == dc.TY['steel']) | (own_e['d2'] == dc.TY['steel']))[:, :, None]
    grounded_i = ~flying_i & (own_e['ability'] != dc.AB['levitate'])[:, :, None]
    they_trap = (CW['p_shadowtag'][:, None, :] + CW['p_arenatrap'][:, None, :] * o.f32(grounded_i)
                 + CW['p_magnetpull'][:, None, :] * o.f32(steel_i))
    out['i_trap_them'] = o.where(valid, i_trap, out['i_trap_them'] * 0.0)
    out['they_trap_me'] = o.where(valid, they_trap, out['they_trap_me'] * 0.0)
    return out


def _their_mon_mixture(o, T, CT, CW, species, known, opp, opp_e, own_e, spikes, held, weather, wish_pending, theirs,
                       valid_t, cand, mon_point):
    """Their mons' scalars as mixtures over their defender classes (max HP and Leftovers move the residual flow, the
    faint clock, Wish and entry; the ability moves wake chances): per class through mon_block, the faint clock from the
    likeliest class, the rest as weighted means; item probabilities, class entropies and the candidate tail from the
    posterior."""
    Cd = CT['def_valid'].shape[-1]
    held = (opp['present'] | ~opp['present']) if held is None else held
    view = after_entry(o, defender_classes(o, CT, opp, species, held), spikes['opp'][:, None])
    per = []
    for c in range(Cd):
        mons = {k: (v[..., c] if len(v.shape) == 3 and v.shape[-1] == Cd else v[..., 0]) for k, v in view.items()
                if len(v.shape) == 3}
        mons.update({k: v for k, v in opp_e.items() if k not in mons})
        per.append(mon_block(o, T, mons, own_e, weather, wish_pending, theirs, valid_t, opp))
    cval = o.take(CT['def_valid'], species) & (CW['p_def'] > 0) & known[..., None]
    qv = o.where(cval, CW['p_def'], 0.0)
    total = _seq_sum(o, qv)
    ok = total > 0
    qn = qv / o.maximum(total, 1e-30)[..., None]
    top = o.amax(qn, -1)
    found, sel = top < 0, []
    for c in range(Cd):
        hit = (qn[..., c] == top) & ~found
        sel.append(hit)
        found = found | hit
    out = {}
    for name in MON_COLUMNS:
        x = o.stack([p[name] for p in per], -1)
        value = (_seq_sum(o, o.where(o.stack(sel, -1), x, 0.0)) if name == 'residual_faint_turns'
                 else _seq_sum(o, qn * x))
        out[name] = o.where(ok, value, mon_point[name])
    keep = known & opp['present'] & (opp['hp'] > 0)
    h = o.f32(held)
    rev = opp['rev_it']   # revealed: the held item with certainty; unrevealed: the lanes' variant items
    out['p_choice_band'] = o.where(keep, o.where(rev, o.f32(opp['item'] == dc.IT['choiceband']), CW['p_choice_band']) * h, 0.0)
    out['p_leftovers'] = o.where(keep, o.where(rev, o.f32(opp['leftovers']), CW['p_leftovers']) * h, 0.0)
    out['p_lum'] = o.where(keep, o.where(rev, o.f32(opp['lum']), CW['p_lum']) * h, 0.0)
    pd = CW['p_def']
    out['def_class_entropy'] = o.where(keep, -_seq_sum(o, o.where(pd > 0, pd * o.log(o.maximum(pd, 1e-30)), 0.0)), 0.0)
    Ca = CT['atk_valid'].shape[-1]
    pa = CW['p_atk']                                                                      # [B, 6, P, Ca]
    h_move = -_seq_sum(o, o.where(pa > 0, pa * o.log(o.maximum(pa, 1e-30)), 0.0))           # [B, 6, P]
    pmv = CW['p_move'] * o.f32(~o.take(CT['pool_status'], species))
    weight = _seq_sum(o, pmv)
    out['atk_class_entropy'] = o.where(keep & (weight > 0), _seq_sum(o, pmv * h_move) / o.maximum(weight, 1e-30), 0.0)
    in_axis = cand['in_pool'] & cand['valid']
    covered = _seq_sum(o, o.where(in_axis, o.take_last(CW['p_move'], o.maximum(cand['cp'], 0)), 0.0))
    out['tail_move_mass'] = o.where(keep, o.maximum(_seq_sum(o, CW['p_move']) - covered, 0.0) / 4.0, 0.0)
    return out


def _merge_status(o, cols, status):
    can, maybe, acc = status
    cols['status_can_land'] = can
    cols['status_block_prob'] = maybe
    cols['hit_chance'] = cols['hit_chance'] + acc   # damage and status cells are disjoint


def compute(cats, nums, T, ops, *, law_lanes=False, classes=None, held=None, held_column=None, M=10, R=2, a3=A3):
    """``mine`` [B,6,4,6] and ``theirs`` [B,6,4,6] cell columns (dicts) and their validity (M2: point semantics; their
    move axis = the first four revealed moves, replaced by the candidate axis in M3). ``a3``: A3's budgets (None:
    every enumeration over every cell; the values are bitwise the same)."""
    o = ops
    if len(cats.shape) == 4:
        cats, nums = cats[:, 0], nums[:, 0]
    if o.name == 'torch' and o.device != cats.device:
        o.device = cats.device
    cats, nums = o.i32(cats), o.f32(nums)
    own, opp, _, weather, spikes, sw_ok, sw_own = decode(o, cats, nums, T)
    if held is None and held_column is not None:   # P's item-held bit (a declared law; see HELD_ITEM_COLUMN)
        held = nums[:, 7:13, held_column] > 0.5
    if held is not None:   # no longer held (Knock Off, consumed, a Trick that returned nothing): no item effect
        opp = dict(opp, item=o.where(held, opp['item'], 0), it_type=o.where(held, opp['it_type'], -1),
                   leftovers=opp['leftovers'] & held, white_herb=opp['white_herb'] & held, lum=opp['lum'] & held)
    own_e, opp_e = after_entry(o, own, spikes['own']), after_entry(o, opp, spikes['opp'])
    wx = {k: v[:, None, None, None] for k, v in weather.items()}
    att_keys = dc.ATT_KEYS + ('white_herb', 'ability5')
    def_keys = tuple(dict.fromkeys(dc.DEF_KEYS + TARGET_KEYS + ('sub_hp', 'ability5')))
    # mine: my mon i (its first four moves, bucket order) onto their slot j
    s_idx, s_has = dc._compact4(o, own['move_ok'])
    mv_m = {k: v[:, :, :, None] for k, v in move_view(o, T, o.take_last(own['moves'], s_idx)).items()}
    base_m = (s_has[:, :, :, None] & own['ok'][:, :, None, None] & opp['ok'][:, None, None, :] & mv_m['computed']
              & (own_e['hp'] > 0)[:, :, None, None])
    valid_m = base_m & (opp_e['hp'] > 0)[:, None, None, :]
    att_m = {k: own_e[k][:, :, None, None] for k in att_keys}
    dfn_m = {k: opp_e[k][:, None, None, :] for k in def_keys + STATUS_DEF_KEYS[:-1]}
    dfn_m = dict(dfn_m, possible5=opp_e['possible5'][:, None, None, :, :])
    sbase_m = (s_has[:, :, :, None] & own['ok'][:, :, None, None] & opp['ok'][:, None, None, :]
               & (mv_m['status_kind'] > 0) & (own_e['hp'] > 0)[:, :, None, None])
    status_m = sbase_m & (opp_e['hp'] > 0)[:, None, None, :]
    # theirs: their slot j (first four revealed moves) onto my mon i
    m_idx, m_has = dc._compact4(o, opp['revealed'])
    mv_t = {k: v[:, :, :, None] for k, v in move_view(o, T, o.take_last(opp['moves'], m_idx)).items()}
    valid_t = (m_has[:, :, :, None] & opp['ok'][:, :, None, None] & own['ok'][:, None, None, :] & mv_t['computed']
               & (opp_e['hp'] > 0)[:, :, None, None] & (own_e['hp'] > 0)[:, None, None, :])
    att_t = {k: opp_e[k][:, :, None, None] for k in att_keys}
    dfn_t = {k: own_e[k][:, None, None, :] for k in def_keys + STATUS_DEF_KEYS[:-1]}
    status_t = (m_has[:, :, :, None] & opp['ok'][:, :, None, None] & own['ok'][:, None, None, :]
                & (mv_t['status_kind'] > 0) & (opp_e['hp'] > 0)[:, :, None, None] & (own_e['hp'] > 0)[:, None, None, :])
    view_own = move_view(o, T, o.take_last(own['moves'], s_idx))
    view_opp = move_view(o, T, o.take_last(opp['moves'], m_idx))
    has_own, has_opp = s_has & own['present'][..., None], m_has & opp['present'][..., None]
    d_own = descriptors(o, T, own_e, view_own, s_idx, has_own, nums[:, 1:7], weather, opp_e)
    if classes is None:   # M2 point semantics (with classes, M3's mixtures below replace every one of these cells)
        mine = cell_block(o, T, att_m, mv_m, {k: v for k, v in dfn_m.items() if k != 'possible5'}, wx, valid_m, a3=a3)
        _merge_status(o, mine, status_block(o, att_m, mv_m, dfn_m, wx,
                                            spikes['sleep_blocks_own'][:, None, None, None], status_m))
        theirs = cell_block(o, T, att_t, mv_t, dfn_t, wx, valid_t, a3=a3)
        dfn_t = dict(dfn_t, possible5=own_e['possible5'][:, None, None, :, :])
        _merge_status(o, theirs, status_block(o, att_t, mv_t, dfn_t, wx,
                                              spikes['sleep_blocks_opp'][:, None, None, None], status_t))
        # setup blocks: stages after 1 and 2 uses of the chosen boosting move
        A = lambda d: {k: v[:, :, None, None] for k, v in d.items()}      # attacker axis 1
        D = lambda d: {k: v[:, None, None, :] for k, v in d.items()}      # defender axis 3
        off = ('atk', 'spa')
        dfs = ('def', 'spd')
        ex_a, b_a, bd_a = boost_choice(o, view_own, has_own, own_e, True)
        mine.update(setup_block(o, T, att_m, mv_m, dfn_m, wx, valid_m, ex_a[:, :, None, None],
                                lambda u: ({k: v for k, v in A(boosted(o, own_e, b_a, bd_a, u, off)).items()
                                            if k in att_m}, dfn_m), 'atk_boost_', a3=a3))
        ex_d, b_d, _ = boost_choice(o, view_opp, has_opp, opp_e, False)
        mine.update(setup_block(o, T, att_m, mv_m, dfn_m, wx, valid_m, ex_d[:, None, None, :],
                                lambda u: (att_m, {k: v for k, v in D(boosted(o, opp_e, b_d, ex_d & ~ex_d, u,
                                                                              dfs)).items() if k in dfn_m}),
                                'def_boost_', p_move=o.f32(ex_d)[:, None, None, :], a3=a3))
        ex_c, b_c, bd_c = boost_choice(o, view_opp, has_opp, opp_e, True)
        theirs.update(setup_block(o, T, att_t, mv_t, dfn_t, wx, valid_t, ex_c[:, :, None, None],
                                  lambda u: ({k: v for k, v in A(boosted(o, opp_e, b_c, bd_c, u, off)).items()
                                              if k in att_t}, dfn_t), 'atk_boost_',
                                  p_move=o.f32(ex_c)[:, :, None, None], a3=a3))
        ex_b, b_b, _ = boost_choice(o, view_own, has_own, own_e, False)
        theirs.update(setup_block(o, T, att_t, mv_t, dfn_t, wx, valid_t, ex_b[:, None, None, :],
                                  lambda u: (att_t, {k: v for k, v in D(boosted(o, own_e, b_b, ex_b & ~ex_b, u,
                                                                                dfs)).items() if k in dfn_t}),
                                  'def_boost_', a3=a3))
        d_opp = descriptors(o, T, opp_e, view_opp, m_idx, has_opp, nums[:, 7:13], weather, own_e)
        has_desc = o.concat([has_own, has_opp], 1)
    else:   # M3: their mons as the posterior's classes; their move axis the M candidates
        from . import v5_calc_classes as vcl
        species_t = o.take(classes['cl_species'], cats[:, 7:13, 0])
        CW = vcl.class_weights(o, classes, species_t, nums[:, 23:29, :vcl.LANES])
        known_t = (species_t > 0) & (CW['mass'] > 0) & opp['present']
        mine, valid_m, status_m = _mine_mixture(o, T, classes, CW, species_t, known_t, opp, own_e, spikes, held, att_m,
                                                mv_m, wx, base_m, sbase_m, def_keys, view_own, has_own, view_opp,
                                                has_opp, opp_e, a3=a3)[:3]
        theirs, valid_t, status_t, cand, d_opp, has_cand = _theirs_mixture(
            o, T, classes, CW, cats, nums, opp, opp_e, own, own_e, spikes, held, weather, def_keys, view_own, has_own,
            species_t, known_t, M, R, a3=a3)
        d_own = {k: o.concat([v, 0.0 * v[:, :, :1] * o.f32(o.arange(M - 4) >= 0)], 2) for k, v in d_own.items()}
        has_desc = o.concat([o.concat([has_own, has_own[:, :, :1] & (o.arange(M - 4) < 0)], 2), has_cand], 1)
    move_desc = {k: o.concat([d_own[k], d_opp[k]], 1) for k in DESC_COLUMNS}
    pair = pair_block(o, T, own_e, opp_e, view_own, view_opp, has_own, has_opp, weather)
    F = field_columns()
    m_own = mon_block(o, T, own_e, opp_e, weather, nums[:, 0, F['SELF_WISH_PENDING']] > 0.5, mine, valid_m, own)
    m_opp = mon_block(o, T, opp_e, own_e, weather, nums[:, 0, F['OPP_WISH_PENDING']] > 0.5, theirs, valid_t, opp)
    if classes is not None:   # M3: their speed, abilities, max HP and items as the posterior's
        pair = _pair_mixture(o, T, classes, CW, species_t, known_t, own_e, opp_e, view_own, has_own, weather, pair)
        m_opp = _their_mon_mixture(o, T, classes, CW, species_t, known_t, opp, opp_e, own_e, spikes, held, weather,
                                   nums[:, 0, F['OPP_WISH_PENDING']] > 0.5, theirs, valid_t, cand, m_opp)
    mon = {k: o.concat([m_own[k], m_opp[k]], 1) for k in MON_COLUMNS}
    field = field_block(o, own, opp, nums, law_lanes)
    # point semantics (M2) for the mixture columns M3 fills: one class, so the envelope is the cell's own range
    for cols, valid in ((mine, valid_m), (theirs, valid_t)):
        if 'env_min_frac' in cols:
            continue
        zero = 0.0 * cols['min_frac']
        cols.update(env_min_frac=cols['min_frac'], env_max_frac=cols['max_frac'], sd_expected_frac=zero, p_mod=zero,
                    truncated_mass=zero)
    if 'p_move' not in theirs:
        exists_t = valid_t | status_t
        theirs.update(p_move=o.f32(exists_t), locked_out=0.0 * theirs['min_frac'], reserved=0.0 * theirs['min_frac'],
                      in_pool=o.f32(exists_t))
    alive = lambda raw, e: raw['present'] & (raw['hp'] > 0) & raw['sp_valid'] & (e['max_hp'] > 0)
    masks = dict(mine=valid_m, theirs=valid_t, status_mine=status_m, status_theirs=status_t,
                 move_desc=has_desc,
                 pair=(own_e['ok'] & (own_e['hp'] > 0))[:, :, None] & (opp_e['ok'] & (opp_e['hp'] > 0))[:, None, :],
                 mon=o.concat([alive(own, own_e), alive(opp, opp_e)], 1))
    # the token -> cell indices the model's gather blocks read (I2): each side's active, the own mon of each switch
    # token, and the position of each action move token among my active's compacted moves
    own_act = own['active'] & own['present']
    opp_act = opp['active'] & opp['present']
    ia, ja = o.argmax(own_act, -1), o.argmax(opp_act, -1)
    act_keys = o.take(T['mv_key'], cats[:, 13:17, 0])
    mine_keys = dc._gather1(o, o.where(s_has, o.take(T['mv_key'], o.take_last(own['moves'], s_idx)), -1), ia)  # [B, 4]
    match = (act_keys[:, :, None] == mine_keys[:, None, :]) & (act_keys[:, :, None] > 0)
    index = dict(own_active=ia, opp_active=ja, has_own_active=o.any(own_act, -1), has_opp_active=o.any(opp_act, -1),
                 switch_own=o.maximum(sw_own, 0), switch_ok=sw_ok, action_move=o.argmax(match, -1),
                 action_ok=o.any(match, -1) & (nums[:, 13:17, dc.LAYOUT['PRESENT']] > 0.5))
    return dict(mine=mine, theirs=theirs, move_desc=move_desc, pair=pair, mon=mon, field=field, masks=masks,
                index=index, valid_mine=valid_m, valid_theirs=valid_t,
                raw=dict(s_idx=s_idx, m_idx=m_idx, own_hp=own_e['hp'], opp_hp=opp_e['hp']))
