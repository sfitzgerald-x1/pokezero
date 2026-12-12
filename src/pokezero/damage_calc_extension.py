"""The damage calculator over an extended category vocabulary: a separate path, selected only by tables that carry it.

An extended vocabulary (``category_vocab.ExtendedCategoryVocabulary``, the Gen 3 universe latch) places its extension
rows after the spare block. This module builds the calculator's tables for such a vocabulary and holds the extra rules
those rows need. Nothing in the plain calculator changes: ``damage_calc``, ``v5_calc``, ``v5_calc_classes``,
``v5_calc_model`` and ``damage_calc_reference`` are untouched, no plain caller imports this module, and a calculator
program traced from plain tables is the one it was before.

Tables (``build_tables``, ``build_v5_tables``, ``build_class_tables``):
  - Without an extension, ``build_tables`` returns ``damage_calc.build_tables`` itself.
  - With one, the base rows and the spare rows are built by the unchanged ``damage_calc.build_tables`` (the spare rows
    as empty tokens), so every row below the extension is the plain build's. Then, on extension rows only, the rules
    below add: the new codes (EXTENSION_ITEMS, EXTENSION_ABILITIES, EXTENSION_SPECIES_SPECIAL), the Gen 3 damaging moves
    outside the random-battle pool whose rule the calculator does not model (EXTENSION_NOT_COMPUTED), Feint Attack's dex
    id as never-miss, three moves' recharge code, and the possible-modifier flags of the new items and Damp.
  - Class tables: an extension row never replaces the species or move entry of an earlier row.

Calculator (``calculator_for``, ``v5_calculator_for``): the plain modules unless the tables carry an extension code (an
item, ability or species code that no plain table can hold: ``has_extension_codes``). Then the extended namespaces:
the plain modules' own functions (the same code objects) bound to a copy of their globals in which ``damage`` and
``crit_chance`` are this module's (each the plain function plus the lines marked ``# extension``), and v5's ``dc`` and
``DEF_MOD_CODES`` follow. On tables without extension codes both give the same values: every added term needs one.

What a code here means: the calculator has a rule for it. It does not mean the device battle engine implements the
effect; that is decided and tested separately. Rules modelled here: Sea Incense (x1.05 Special Attack for Water moves),
Deep Sea Tooth and Deep Sea Scale (x2 Clamperl's Special Attack, Special Defense), Lucky Punch (Chansey +2 critical-hit
stages), Scope Lens (+1 stage), Damp (Explosion and Self-Destruct fail while either side has it).
Not modelled in this path (the codes read as no item): the best-item search of an unrevealed opponent item and v5's
offensive-item flag of a candidate attacker consider only the pool's items.
"""
from __future__ import annotations

import types

import numpy as np

from . import damage_calc as dc
from .damage_calc import (CRIT_PROBABILITY_F32, IMMUNE_ABILITY_TYPE, PINCH_TYPES, Q_1_1, Q_1_5, Q_2, Q_HALF, ST,
                          SUPPRESSORS, TY, WX, _boosted, _chain, _fdiv, _is, _modify, normalize_id)

# ----------------------------------------------------------------------------------------------------------------------
# Codes after the v1 lists. damage_calc.ABILITIES and ITEMS are the contract spec_document records, and v5_calc
# continues its own ability codes (table ab5) after ABILITIES, so neither list changes; these codes exist only in this
# path's tables ('ab' and 'it'), on extension rows.

EXTENSION_ABILITIES = ('damp',)
EXTENSION_ITEMS = ('seaincense', 'deepseatooth', 'deepseascale', 'luckypunch', 'scopelens')
AB = dict(dc.AB, **{name: len(dc.ABILITIES) + i for i, name in enumerate(EXTENSION_ABILITIES)})
IT = dict(dc.IT, **{name: len(dc.ITEMS) + i for i, name in enumerate(EXTENSION_ITEMS)})
FIRST_ABILITY_CODE = len(dc.ABILITIES)
FIRST_ITEM_CODE = len(dc.ITEMS)
# Species codes after damage_calc.SPECIES_SPECIAL's (1-4): 5 Clamperl (Deep Sea Tooth / Scale), 6 Chansey (Lucky Punch).
EXTENSION_SPECIES_SPECIAL = {'clamperl': 5, 'chansey': 6}
FIRST_SPECIES_CODE = 5
Q_1_05 = 4300              # mods/gen3/items.ts seaincense: onModifySpA chainModify(1.05)

# Gen 3 damaging moves outside the pool whose rule the calculator does not model: power doubled against a paralysed
# target (the dex id; damage_calc's 'smellingsalt' never matches a move); False Swipe cannot knock out; damaging sound
# moves, which Soundproof (a pool ability) blocks; two-turn moves, whose charge turn passes end-of-turn effects first.
EXTENSION_NOT_COMPUTED = frozenset({'smellingsalts', 'falseswipe', 'hypervoice', 'uproar', 'snore', 'razorwind',
                                    'skullbash', 'skyattack', 'fly', 'dig', 'dive', 'bounce'})
# 'feintattack' is the dex id of Faint Attack (damage_calc's 'faintattack' never matches a move).
EXTENSION_ALWAYS_HIT = frozenset({'feintattack'})
# Hyper Beam's recharge code (6: two end-of-turn phases between uses).
EXTENSION_RECHARGE = frozenset({'blastburn', 'frenzyplant', 'hydrocannon'})
# The possible-modifier flags of extension rows ('it_off_mod', 'ab_def_mod'): every type booster, Sea Incense and Deep
# Sea Tooth may raise the holder's attacking stat; Damp may stop the attacker's move.
OFF_MOD_ITEMS = dc.OFF_MOD_ITEMS | frozenset(dc.TYPE_BOOST_ITEMS) | {'seaincense', 'deepseatooth'}
DEF_MOD_ABILITIES = dc.DEF_MOD_ABILITIES | {'damp'}

# How this path treats each Gen 3 battle item (gen3_universe's 61) and each Gen 3 ability outside the pool. Items with
# a code (table 'it'): the pool's, every 1.1x type booster and EXTENSION_ITEMS; v5_calc reads Lum Berry and White Herb
# from its own tables. Every other battle item is listed here as not modelled, with the reason.
ITEMS_NOT_MODELLED = {
    'speed or turn order': ('machobrace', 'quickclaw'),   # Quick Claw: the Gen 3 action-speed roll, not a priority
    'accuracy': ('brightpowder', 'laxincense'),
    'Ditto-only Defense, which ends on Transform': ('metalpowder',),
    'survival chance': ('focusband',),
    'HP restored during or after a turn': ('shellbell', 'sitrusberry', 'oranberry', 'aguavberry', 'figyberry',
                                           'iapapaberry', 'magoberry', 'wikiberry'),
    'stat or critical-hit berry at low HP': ('ganlonberry', 'apicotberry', 'lansatberry', 'starfberry'),
    'status or PP cure': ('cheriberry', 'chestoberry', 'pechaberry', 'rawstberry', 'aspearberry', 'persimberry',
                          'leppaberry', 'mentalherb'),
    'no effect on damage': ('kingsrock', 'mail'),
}
ABILITIES_OUTSIDE_POOL = {'damp': 'code: Explosion and Self-Destruct fail while either side has it',
                          'raindish': 'not modelled: HP restored in rain',
                          'lightningrod': 'no single-battle effect in Gen 3',
                          'illuminate': 'no battle effect', 'stench': 'no battle effect in Gen 3'}

_RECORD_DEFAULTS = dict(bp=0, type=-1, phys=False, special=0, hits=1, acc=0, high_crit=False, ko_n=False, drop_stat=0,
                        drop=0)


def computable(move_id, dex):
    """damage_calc.computable, less EXTENSION_NOT_COMPUTED (the rule of an extension move row)."""
    return move_id not in EXTENSION_NOT_COMPUTED and dc.computable(move_id, dex)


def move_record(move_id, dex):
    """An extension move row's table entry: damage_calc.move_record under this path's rules (None if not computed)."""
    if move_id in EXTENSION_NOT_COMPUTED:
        return None
    record = dc.move_record(move_id, dex)
    if record is None:
        return None
    if move_id in EXTENSION_ALWAYS_HIT:
        record['acc'] = 101
    if move_id in EXTENSION_RECHARGE:
        record['special'] = 6
    return record


# ----------------------------------------------------------------------------------------------------------------------
# Tables

def first_extension_row(tokens, oov_buckets):
    """Row of the first extension token: after padding, the base tokens and the spare block."""
    return 1 + len(tokens) + int(oov_buckets)


def build_tables(tokens, dex, *, rows=None, extension=(), oov_buckets=16):
    """(tables, meta) of the v1 calculator for a vocabulary's base ``tokens`` and its ``extension`` tokens.

    No extension: ``damage_calc.build_tables(tokens, dex, rows=rows)``, returned as it is. With one: the extension
    tokens sit at their real rows, ``first_extension_row(tokens, oov_buckets)`` on; the base rows and the empty spare
    rows are damage_calc's build of the same rows, and this path's rules apply to the extension rows only."""
    extension = tuple(extension)
    if not extension:
        return dc.build_tables(tokens, dex, rows=rows)
    if int(oov_buckets) < 1:
        raise ValueError('an extended vocabulary keeps at least one spare row')
    start = first_extension_row(tokens, oov_buckets)
    tables, meta = dc.build_tables(tuple(tokens) + ('',) * int(oov_buckets) + extension, dex, rows=rows)
    for row, token in enumerate(extension, start=start):
        _extend_row(tables, row, token, dex)
    meta = dict(meta, tokens=len(tokens), spare=int(oov_buckets), extension=len(extension), first_extension_row=start,
                species=int(tables['sp_valid'].sum()), move_rows=int(tables['mv_valid'].sum()),
                computed_move_rows=int(tables['mv_computed'].sum()))
    return tables, meta


def build_vocabulary_tables(vocabulary, dex, *, rows=None):
    """build_tables for a CategoryVocabulary, plain or extended; ``rows`` defaults to its size."""
    return build_tables(vocabulary.tokens, dex, rows=vocabulary.size if rows is None else rows,
                        extension=tuple(vocabulary.extension), oov_buckets=vocabulary.oov_buckets)


def _extend_row(T, row, token, dex):
    t = str(token).strip().lower()
    kind, _, name = t.partition(':')
    if kind == 'species':
        key = normalize_id(name)
        if T['sp_valid'][row] and key in EXTENSION_SPECIES_SPECIAL:
            T['sp_special'][row] = EXTENSION_SPECIES_SPECIAL[key]
    elif (kind == 'move' and normalize_id(name) != 'hiddenpower') or t.startswith('belief:possible_move:'):
        key = normalize_id(name if kind == 'move' else t[len('belief:possible_move:'):])
        record = move_record(key, dex)
        T['mv_computed'][row] = record is not None
        for field, value in (record or _RECORD_DEFAULTS).items():
            T['mv_' + field][row] = value
    elif t.startswith('belief:possible_ability:'):
        key = normalize_id(t[len('belief:possible_ability:'):])
        if key in EXTENSION_ABILITIES:
            T['ab'][row] = AB[key]
        T['ab_def_mod'][row] = key in DEF_MOD_ABILITIES
    elif t.startswith('belief:possible_item:'):
        key = normalize_id(t[len('belief:possible_item:'):])
        if key in EXTENSION_ITEMS:
            T['it'][row] = IT[key]
        T['it_off_mod'][row] = key in OFF_MOD_ITEMS


def build_v5_tables(tokens, dex, *, rows=None, extension=(), oov_buckets=16):
    """(tables, meta): build_tables plus v5's tables (``v5_calc.extend_tables``, unchanged, over the same rows)."""
    from . import v5_calc as v5
    tables, meta = build_tables(tokens, dex, rows=rows, extension=extension, oov_buckets=oov_buckets)
    return v5.extend_tables(tables, meta['text'], dex), meta


def build_class_tables(k1, text, dex, *, mv_key=None, first_extension=None):
    """``v5_calc_classes.build`` for a vocabulary text whose rows from ``first_extension`` on are extension rows: such a
    row never replaces the species or move entry of an earlier row (it is left out of the class build; its move key,
    which ``v5_calc.extend_tables`` shares across a move's rows, is the earlier row's). No extension: the plain
    build."""
    from . import v5_calc_classes as cl
    if first_extension is None or first_extension >= len(text):
        return cl.build(k1, text, dex, mv_key=mv_key)
    name = lambda r: normalize_id(text[r].rsplit(':', 1)[-1])
    seen, masked = set(), list(text)
    for r, token in enumerate(text):
        if token.startswith('species:'):
            key = ('species', name(r))
        elif token.startswith(('belief:possible_move:', 'move:')):
            move = name(r)
            key = ('move', 'hiddenpower' if move.startswith('hiddenpower') else move)
        else:
            continue
        if r >= first_extension and key in seen:
            masked[r] = ''
        seen.add(key)
    return cl.build(k1, masked, dex, mv_key=mv_key)


# ----------------------------------------------------------------------------------------------------------------------
# Selection

def _table(tables, name):
    return np.asarray(tables[name] if name in tables else tables['c.' + name])


def has_extension_codes(tables):
    """True when the tables (v1, v5, or v5_calc_model's merged 'c.'-prefixed form) hold a code only this path has."""
    return bool((_table(tables, 'it') >= FIRST_ITEM_CODE).any() or (_table(tables, 'ab') >= FIRST_ABILITY_CODE).any()
                or (_table(tables, 'sp_special') >= FIRST_SPECIES_CODE).any())


def calculator_for(tables):
    """The v1 calculator module for these tables: ``damage_calc`` itself unless they carry an extension code."""
    return extended_calculators()[0] if has_extension_codes(tables) else dc


def v5_calculator_for(tables):
    """The v5 calculator module for these tables: ``v5_calc`` itself unless they carry an extension code."""
    if has_extension_codes(tables):
        return extended_calculators()[1]
    from . import v5_calc as v5
    return v5


_EXTENDED = []


def extended_calculators():
    """(v1 namespace, v5 namespace) of the extended path, built once."""
    if not _EXTENDED:
        from . import v5_calc as v5
        dc_ext = rebound(dc, 'pokezero.damage_calc_extension.v1', dict(damage=damage, crit_chance=crit_chance))
        codes = tuple(AB[a] for a in sorted(DEF_MOD_ABILITIES) if a in AB)
        v5_ext = rebound(v5, 'pokezero.damage_calc_extension.v5', dict(dc=dc_ext, DEF_MOD_CODES=codes))
        _EXTENDED.extend((dc_ext, v5_ext))
    return tuple(_EXTENDED)


def _functions_in(value, own, depth=0):
    """Functions of ``own`` (by identity) reachable inside a module-level value's containers."""
    if depth > 8:
        return set()
    if isinstance(value, types.FunctionType):
        return {value} & own
    if isinstance(value, dict):
        value = list(value.keys()) + list(value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return set().union(*(_functions_in(v, own, depth + 1) for v in value)) if value else set()
    return set()


def _names(code):
    out = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            out |= _names(const)
    return out


def rebound(module, name, overrides):
    """A namespace whose functions are ``module``'s own (the same code objects) bound to a copy of its globals with
    ``overrides`` applied. ``module`` itself is not touched. Refuses a module whose functions it cannot rebind fully: a
    closure, a function held in a module-level container or default, or a class method that reaches an override."""
    space = types.ModuleType(name, module.__doc__)
    g = space.__dict__
    source = vars(module)
    unknown = set(overrides) - set(source)
    if unknown:
        raise ValueError(f'overrides name no global of {module.__name__}: {sorted(unknown)}')
    g.update({k: v for k, v in source.items() if k not in ('__name__', '__spec__', '__loader__')})
    g['__name__'] = name
    own = {k: v for k, v in source.items() if isinstance(v, types.FunctionType) and v.__globals__ is source}
    own_set = set(own.values())
    for k, f in own.items():
        if f.__closure__:
            raise ValueError(f'{module.__name__}.{k} is a closure')
        held = _functions_in(f.__defaults__ or (), own_set) | _functions_in(f.__kwdefaults__ or {}, own_set)
        if held:
            raise ValueError(f'{module.__name__}.{k} holds a module function in a default')
    # the names whose meaning the overrides change: the overrides and every function that reaches one
    tainted, grown = set(overrides), True
    while grown:
        grown = False
        for k, f in own.items():
            if k not in tainted and _names(f.__code__) & tainted:
                tainted.add(k)
                grown = True
    for k, v in source.items():
        if k not in own and not isinstance(v, (types.ModuleType, type)) and _functions_in(v, own_set):
            raise ValueError(f'{module.__name__}.{k} holds a module function outside the module globals')
        if isinstance(v, type) and v.__module__ == module.__name__:
            methods = [getattr(m, '__func__', m) for m in vars(v).values()]
            reads = set().union(*(_names(m.__code__) for m in methods if isinstance(m, types.FunctionType)))
            if reads & tainted:
                raise ValueError(f'{module.__name__}.{k} has a method that reads a name the overrides change')
    for k, f in own.items():
        copy = types.FunctionType(f.__code__, g, f.__name__, f.__defaults__, None)
        copy.__kwdefaults__ = dict(f.__kwdefaults__) if f.__kwdefaults__ else None
        copy.__qualname__, copy.__doc__, copy.__module__ = f.__qualname__, f.__doc__, name
        copy.__annotations__ = dict(f.__annotations__)
        copy.__dict__.update(f.__dict__)
        g[k] = copy
    g.update(overrides)
    return space


# ----------------------------------------------------------------------------------------------------------------------
# The vectorized functions of this path: damage_calc.damage and damage_calc.crit_chance, each with the lines marked
# '# extension' added (and nothing else changed; tests/test_damage_calc_extension.py checks this against the source).

def damage(o, T, att, mv, dfn, weather, *, crit, drop_steps=0):
    """Broadcasting gen3 per-hit damage before the 85-100 roll (``gen3_damage_rolls`` semantics).

    Returns dict(base (int32, 0 when immune), immune, eff_e (summed log2 effectiveness), stab, computed).
    ``drop_steps`` applies the move's own self-drop that many times (the boost a repeated use sees). ``crit`` and
    ``drop_steps`` are Python values or arrays broadcasting with the pair shape (variants on a trailing axis).
    """
    static_crit = isinstance(crit, bool)
    phys = mv['phys']; mtype = mv['type']; special = mv['special']
    hp = att['hp']; max_hp = o.maximum(att['max_hp'], 1)
    ratio = o.maximum(_fdiv(48 * hp, max_hp), 1)
    flail_bp = o.where(ratio < 2, 200, o.where(ratio < 5, 150, o.where(ratio < 10, 100, o.where(
        ratio < 17, 80, o.where(ratio < 33, 40, 20 + 0 * ratio)))))
    bp = o.where(special == 2, flail_bp, mv['bp'])
    computed = mv['computed'] & (bp > 0)
    a_ab = att['ability']; d_ab = dfn['ability']
    suppressed = _is(a_ab, SUPPRESSORS) | _is(d_ab, SUPPRESSORS)
    a_status = att['status']
    # BasePower event (gen4 handlers inherited by gen3): Solar Beam weather, Facade, pinch abilities, Thick Fat
    m = 0 * bp + 4096
    m = _chain(o, m, (special == 3) & _is(weather, (WX['raindance'], WX['sandstorm'])) & ~suppressed, Q_HALF)
    m = _chain(o, m, (special == 4) & _is(a_status, (ST['par'], ST['brn'], ST['psn'], ST['tox'])), Q_2)
    pinch_type = 0 * a_ab - 1
    for name, tname in PINCH_TYPES.items():
        pinch_type = o.where(a_ab == AB[name], TY[tname], pinch_type)
    m = _chain(o, m, (pinch_type >= 0) & (mtype == pinch_type) & (3 * hp <= max_hp), Q_1_5)
    m = _chain(o, m, (d_ab == AB['thickfat']) & _is(mtype, (TY['fire'], TY['ice'])), Q_HALF)
    bp = o.maximum(_modify(bp, m), 1)
    # attack and defense stats
    a_stat = o.where(phys, att['atk'], att['spa'])
    d_stat = o.where(phys, dfn['def'], dfn['spd'])
    a_boost = o.where(phys, att['b_atk'], att['b_spa'])
    if not (isinstance(drop_steps, int) and drop_steps == 0):
        own_stat = o.where(phys, mv['drop_stat'] == 1, mv['drop_stat'] == 2)
        a_boost = o.where(own_stat, o.maximum(a_boost - drop_steps * mv['drop'], -6), a_boost)
    d_boost = o.where(phys, dfn['b_def'], dfn['b_spd'])
    if static_crit and crit:
        a_boost = o.maximum(a_boost, 0)
        d_boost = o.minimum(d_boost, 0)
    elif not static_crit:
        a_boost = o.where(crit, o.maximum(a_boost, 0), a_boost)
        d_boost = o.where(crit, o.minimum(d_boost, 0), d_boost)
    attack = _boosted(o, a_stat, a_boost)
    attack = o.where((a_ab == AB['hustle']) & phys, _modify(attack, Q_1_5), attack)
    m = 0 * attack + 4096
    m = _chain(o, m, (a_ab == AB['guts']) & (a_status >= 1) & phys, Q_1_5)
    m = _chain(o, m, _is(a_ab, (AB['hugepower'], AB['purepower'])) & phys, Q_2)
    plusminus = ((a_ab == AB['plus']) & (d_ab == AB['minus'])) | ((a_ab == AB['minus']) & (d_ab == AB['plus']))
    m = _chain(o, m, plusminus & ~phys, Q_1_5)
    item = att['item']
    m = _chain(o, m, (item == IT['thickclub']) & phys & (att['sp_special'] == 1), Q_2)
    m = _chain(o, m, (item == IT['lightball']) & ~phys & (att['sp_special'] == 2), Q_2)
    m = _chain(o, m, (item == IT['souldew']) & ~phys & (att['sp_special'] == 3), Q_1_5)
    m = _chain(o, m, (item == IT['typeboost']) & (att['it_type'] == mtype), Q_1_1)
    m = _chain(o, m, (item == IT['choiceband']) & phys, Q_1_5)
    m = _chain(o, m, (item == IT['seaincense']) & ~phys & (mtype == TY['water']), Q_1_05)  # extension
    m = _chain(o, m, (item == IT['deepseatooth']) & ~phys & (att['sp_special'] == 5), Q_2)  # extension
    attack = _modify(attack, m)
    defense = _boosted(o, d_stat, d_boost)
    m = 0 * defense + 4096
    m = _chain(o, m, (d_ab == AB['marvelscale']) & (dfn['status'] >= 1) & phys, Q_1_5)
    m = _chain(o, m, (dfn['item'] == IT['souldew']) & ~phys & (dfn['sp_special'] == 3), Q_1_5)
    m = _chain(o, m, (dfn['item'] == IT['deepseascale']) & ~phys & (dfn['sp_special'] == 5), Q_2)  # extension
    defense = _modify(defense, m)
    defense = o.where((special == 5) & phys, o.maximum(_fdiv(defense, 2), 1), defense)
    defense = o.maximum(defense, 1)
    base = _fdiv(_fdiv((_fdiv(2 * att['level'], 5) + 2) * bp * attack, defense), 50)
    # data/mods/gen3/scripts.ts modifyDamage, in order
    base = o.where(phys & (a_status == ST['brn']) & (a_ab != AB['guts']), _modify(base, Q_HALF), base)
    base = o.where(att['flashfire'] & (mtype == TY['fire']), _modify(base, Q_1_5), base)
    sun = (weather == WX['sunnyday']) & ~suppressed
    rain = (weather == WX['raindance']) & ~suppressed
    up = (sun & (mtype == TY['fire'])) | (rain & (mtype == TY['water']))
    down = (sun & (mtype == TY['water'])) | (rain & (mtype == TY['fire']))
    base = o.where(up, _modify(base, Q_1_5), o.where(down, _modify(base, Q_HALF), base))
    base = o.where(phys & (base == 0), 1, base)
    base = base + 2
    if static_crit and crit:
        base = _modify(base, Q_2)
    elif not static_crit:
        base = o.where(crit, _modify(base, Q_2), base)
    stab = (mtype == att['t1']) | (mtype == att['t2'])
    base = o.where(stab, _modify(base, Q_1_5), base)
    safe_t = o.clip(mtype, 0, 16)
    d1, d2 = dfn['d1'], dfn['d2']
    i1 = safe_t * 17 + o.clip(d1, 0, 16)
    i2 = safe_t * 17 + o.clip(d2, 0, 16)
    e = o.where(d1 >= 0, o.take(T['eff_e'], i1), 0) + o.where(d2 >= 0, o.take(T['eff_e'], i2), 0)
    zero = ((d1 >= 0) & o.take(T['eff_zero'], i1)) | ((d2 >= 0) & o.take(T['eff_zero'], i2))
    imm_type = 0 * d_ab - 1
    for name, tname in IMMUNE_ABILITY_TYPE.items():
        imm_type = o.where(d_ab == AB[name], TY[tname], imm_type)
    ability_immune = (imm_type == mtype) | ((d_ab == AB['wonderguard']) & (e < 1))
    # Damp (either side) stops Explosion and Self-Destruct  # extension
    ability_immune = ability_immune | ((special == 5) & ((d_ab == AB['damp']) | (a_ab == AB['damp'])))  # extension
    immune = zero | ability_immune
    base = o.where(e >= 2, base * 4, o.where(e == 1, base * 2, base))
    base = o.where(e <= -2, _fdiv(_fdiv(base, 2), 2), o.where(e == -1, _fdiv(base, 2), base))
    # a hit that lands deals at least 1 (data/mods/gen3/scripts.ts modifyDamage, after the roll: `if
    # (!Math.floor(baseDamage)) return 1`), so a base resisted down to 0 rolls as 1; 0 marks only an immune or
    # uncomputed hit
    base = o.where(immune | ~computed, 0, o.maximum(base, 1))
    return dict(base=base, immune=immune & computed, eff_e=e, zero=zero, ability_immune=ability_immune, stab=stab,
                computed=computed)


def crit_chance(o, mv, att, dfn):
    """1 / critMult[stage]; stage 1 + high-crit move + 2 for Farfetch'd's Stick; 0 against Battle/Shell Armor."""
    stage = 1 + o.where(mv['high_crit'], 1, 0) + 2 * o.where((att['sp_special'] == 4) & (att['item'] == IT['stick']),
                                                           1, 0)
    stage = stage + 2 * o.where((att['sp_special'] == 6) & (att['item'] == IT['luckypunch']), 1, 0)  # extension
    stage = stage + o.where(att['item'] == IT['scopelens'], 1, 0)  # extension
    stage = o.minimum(stage, 5)
    p = 0.0 * o.f32(stage)
    for r in range(1, 6):
        p = o.where(stage == r, CRIT_PROBABILITY_F32[r], p)
    return o.where(_is(dfn['ability'], (AB['battlearmor'], AB['shellarmor'])), 0.0, p)
