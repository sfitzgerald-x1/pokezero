"""K1 class tables for the v5 calculator's mixtures (workstream M, M3; COMBINED 2.2-2.3, PREREG-M-I 1.6a-1.7).

``build(k1, text, dex, *, M, R)`` turns workstream P's frozen ``pokezero.set_posterior_tables.v1`` payload (per species
in source order: variants, their class ids per role, the class records, the candidate move pool) into dense arrays the
three backends index by the species' category row:

  cl_species [V]            species index s (0 = no source species) of each vocabulary row
  var_exists [S1, 64]       lane v is a variant of the species' source list
  var_def / var_spe [S1, 64]            defender / speed class id (-1 outside the list)
  var_has / var_atk [S1, 64, P]         the variant has pool move p / its attacker class for it (-1 when it lacks it)
  var_item_* / var_ability5 [S1, 64]    Choice Band, Leftovers, Lum, White Herb; the variant's ability (v5 code)
  pool_key / pool_status [S1, P]        the pool move's v5 ``mv_key`` (one per move; Hidden Power generic) and whether
                                        the calculator treats it as a status move
  def_* [S1, Cd]   def, spd, max_hp, leftovers, ability (v1 code), ability5 (v5 code)
  atk_* [S1, P, Ca] stat, hp_type (-1 unless Hidden Power), hp_power, max_hp (-1 unless read), choice_band, type_boost,
                   guts, pinch, compound_eyes, rock_head
  spe_* [S1, Cs]   spe, ability (v1 code)
  level [S1]       (one level per species in the pool)
  def_rep_* / atk_rep_* / spe_rep_*     a representative member's ability (v1 code, v5 code) and item (v1 code, its
                   boosted type): T1's lossless battery proves every member of a class computes identically, so any
                   member's facts are the class's (constant attributes such as Soul Dew or Huge Power included)

Row 0 of every per-species table is the empty species. The source is one build argument: a refresh (option C) rebuilds
these from P's compiler output for the new source, with a new tables hash.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import damage_calc as dc

LANES = 64
SCHEMA = 'pokezero.set_posterior_tables.v1'


def _ability_codes(name):
    from .v5_calc import AB5
    return dc.AB.get(name, 0), AB5.get(name, 0)


def build(k1, text, dex, *, mv_key=None):
    """Dense class tables from a K1 payload (dict) and the vocabulary text (row -> token); ``mv_key`` [V]: v5's move
    keys of the vocabulary rows (from v5_calc.extend_tables) to key the candidate pool."""
    if k1.get('schema') != SCHEMA:
        raise ValueError('K1 class tables of schema ' + SCHEMA + ' required')
    declared = k1['declared']
    Cd, Ca, Cs, P = declared['Cd'], declared['Ca'], declared['Cs'], declared['pool']
    V = len(text)
    name = lambda r: dc.normalize_id(text[r].rsplit(':', 1)[-1])
    species_rows = {name(r): r for r in range(V) if text[r].startswith('species:')}
    order = sorted(k1['species'])
    S1 = len(order) + 1
    T = dict(cl_species=np.zeros(V, np.int32), level=np.zeros(S1, np.int32), n_variants=np.zeros(S1, np.int32),
             var_exists=np.zeros((S1, LANES), np.bool_), var_def=np.full((S1, LANES), -1, np.int32),
             var_spe=np.full((S1, LANES), -1, np.int32), var_has=np.zeros((S1, LANES, P), np.bool_),
             var_atk=np.full((S1, LANES, P), -1, np.int32), var_item_choiceband=np.zeros((S1, LANES), np.bool_),
             var_item_leftovers=np.zeros((S1, LANES), np.bool_), var_item_lum=np.zeros((S1, LANES), np.bool_),
             var_item_whiteherb=np.zeros((S1, LANES), np.bool_), var_ability5=np.zeros((S1, LANES), np.int32),
             pool_key=np.zeros((S1, P), np.int32), pool_status=np.zeros((S1, P), np.bool_),
             pool_valid=np.zeros((S1, P), np.bool_), pool_row=np.zeros((S1, P), np.int32),
             pool_hp=np.zeros((S1, P), np.bool_))
    for key, shape in (('def_def', (S1, Cd)), ('def_spd', (S1, Cd)), ('def_max_hp', (S1, Cd)), ('def_ability', (S1, Cd)),
                       ('def_ability5', (S1, Cd)), ('atk_stat', (S1, P, Ca)), ('atk_hp_type', (S1, P, Ca)),
                       ('atk_hp_power', (S1, P, Ca)), ('atk_max_hp', (S1, P, Ca)), ('spe_spe', (S1, Cs)),
                       ('spe_ability', (S1, Cs))):
        T[key] = np.zeros(shape, np.int32)
    T['atk_hp_type'][:] = -1
    T['atk_max_hp'][:] = -1
    for key in ('def_leftovers', 'def_valid'):
        T[key] = np.zeros((S1, Cd), np.bool_)
    for key in ('atk_choice_band', 'atk_type_boost', 'atk_guts', 'atk_pinch', 'atk_compound_eyes', 'atk_rock_head',
                'atk_valid'):
        T[key] = np.zeros((S1, P, Ca), np.bool_)
    T['spe_valid'] = np.zeros((S1, Cs), np.bool_)
    for role, shape in (('def', (S1, Cd)), ('atk', (S1, P, Ca)), ('spe', (S1, Cs))):
        for key in ('ability', 'ability5', 'item', 'it_type', 'white_herb', 'lum'):
            T[f'{role}_rep_{key}'] = np.zeros(shape, np.int32)
        T[f'{role}_rep_it_type'][:] = -1
    keys, move_rows = {}, {}
    for r in range(V):        # the vocabulary row whose move tables describe each pool move (belief rows first)
        if text[r].startswith(('belief:possible_move:', 'move:')):
            move = name(r)
            move = 'hiddenpower' if move.startswith('hiddenpower') else move
            if move not in move_rows or text[r].startswith('belief:possible_move:'):
                if not (move == 'hiddenpower' and text[r] == 'move:hiddenpower' and move in move_rows):
                    move_rows[move] = r
    if mv_key is not None:
        for r in range(V):
            if text[r].startswith(('move:', 'belief:possible_move:')) and mv_key[r]:
                move = name(r)
                keys['hiddenpower' if move.startswith('hiddenpower') else move] = int(mv_key[r])
    def item_codes(item):
        item = dc.normalize_id(item or '')
        if item in ('choiceband', 'thickclub', 'lightball', 'souldew', 'leftovers', 'stick'):
            return dc.IT[item], -1
        if item in dc.TYPE_BOOST_ITEMS:
            return dc.IT['typeboost'], dc.TY[dc.TYPE_BOOST_ITEMS[item]]
        if item in dc.PINCH_BERRIES:
            return dc.IT['pinchberry'], -1
        return 0, -1

    def represent(role, index, v, sp):
        ability, item = sp['var_ability'][v], sp['var_item'][v]
        codes = _ability_codes(ability)
        T[f'{role}_rep_ability'][index], T[f'{role}_rep_ability5'][index] = codes
        T[f'{role}_rep_item'][index], T[f'{role}_rep_it_type'][index] = item_codes(item)
        T[f'{role}_rep_white_herb'][index] = item == 'whiteherb'
        T[f'{role}_rep_lum'][index] = item == 'lumberry'

    for s, species in enumerate(order, start=1):
        sp = k1['species'][species]
        if species in species_rows:
            T['cl_species'][species_rows[species]] = s
        n = len(sp['variant_ids'])
        if n > LANES:
            raise ValueError(f'{species}: {n} variants exceed the {LANES} lanes')
        levels = {sp['level'][v] for v in range(n)}
        if len(levels) != 1:
            raise ValueError(f'{species}: one level per species required')
        T['level'][s] = levels.pop()
        T['n_variants'][s] = n
        for v in range(n):
            T['var_exists'][s, v] = bool(sp['var_exists'][v])
            T['var_def'][s, v] = sp['var_def_class'][v]
            T['var_spe'][s, v] = sp['var_spe_class'][v]
            item, ability = sp['var_item'][v], sp['var_ability'][v]
            T['var_item_choiceband'][s, v] = item == 'choiceband'
            T['var_item_leftovers'][s, v] = item == 'leftovers'
            T['var_item_lum'][s, v] = item == 'lumberry'
            T['var_item_whiteherb'][s, v] = item == 'whiteherb'
            T['var_ability5'][s, v] = _ability_codes(ability)[1]
            for p, has in enumerate(sp['var_has_move'][v]):
                T['var_has'][s, v, p] = bool(has)
                T['var_atk'][s, v, p] = sp['var_atk_class'][v][p]
        for p, move in enumerate(sp['pool']):
            T['pool_key'][s, p] = keys.get(move, 0)
            T['pool_valid'][s, p] = True
            T['pool_row'][s, p] = move_rows.get('hiddenpower' if move.startswith('hiddenpower') else move, 0)
            T['pool_hp'][s, p] = move.startswith('hiddenpower')
            info = dex.move_info(move) if not move.startswith('hiddenpower') else dex.move_info('hiddenpower')
            T['pool_status'][s, p] = info is not None and info.gen3_category == 'Status'
        for d, rec in enumerate(sp['def_class']):
            T['def_valid'][s, d] = True
            T['def_def'][s, d], T['def_spd'][s, d], T['def_max_hp'][s, d] = rec['def'], rec['spd'], rec['max_hp']
            T['def_leftovers'][s, d] = bool(rec['leftovers'])
            T['def_ability'][s, d], T['def_ability5'][s, d] = _ability_codes(rec['ability'] or '')
        for p, classes in enumerate(sp['atk_class']):
            for a, rec in enumerate(classes):
                T['atk_valid'][s, p, a] = True
                if rec.get('status'):
                    continue
                T['atk_stat'][s, p, a] = rec['stat']
                if rec.get('hidden_power'):
                    hp_type, hp_power = rec['hidden_power']
                    T['atk_hp_type'][s, p, a] = dc.TY[dc.normalize_id(hp_type)]
                    T['atk_hp_power'][s, p, a] = hp_power
                if rec.get('max_hp') is not None:
                    T['atk_max_hp'][s, p, a] = rec['max_hp']
                for key in ('choice_band', 'type_boost', 'guts', 'pinch', 'compound_eyes', 'rock_head'):
                    T['atk_' + key][s, p, a] = bool(rec.get(key))
        seen = set()
        for v in range(n):                      # the first member of each class in source order represents it
            if not sp['var_exists'][v]:
                continue
            roles = [('def', (s, sp['var_def_class'][v])), ('spe', (s, sp['var_spe_class'][v]))]
            roles += [('atk', (s, p_, a)) for p_, a in enumerate(sp['var_atk_class'][v]) if a >= 0]
            for role, index in roles:
                if index[-1] >= 0 and (role, index) not in seen:
                    seen.add((role, index))
                    represent(role, index, v, sp)
        for c, rec in enumerate(sp['spe_class']):
            T['spe_valid'][s, c] = True
            T['spe_spe'][s, c] = rec['spe']
            T['spe_ability'][s, c] = _ability_codes(rec['ability'] or '')[0]
    return T


def tables_sha256(T):
    h = hashlib.sha256()
    for key in sorted(T):
        a = np.ascontiguousarray(T[key])
        h.update(key.encode() + str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def class_weights(o, T, species, lanes):
    """Per opponent slot (species [B, 6] class-table index, lanes [B, 6, 64] posterior weights):
    p_def [B, 6, Cd], p_spe [B, 6, Cs], p_move [B, 6, P], p_atk [B, 6, P, Ca] (conditional on the move; 0 where
    p_move = 0), and the item / ability probabilities. Sums are over the 64 lanes, once per state."""
    w = o.f32(lanes) * o.f32(o.take(T['var_exists'], species))
    seq = lambda x, axis: _seq_sum(o, x, axis)
    Cd, Cs = T['def_valid'].shape[-1], T['spe_valid'].shape[-1]
    Ca = T['atk_valid'].shape[-1]
    var_def = o.take(T['var_def'], species)            # [B, 6, 64]
    var_spe = o.take(T['var_spe'], species)
    var_has = o.take(T['var_has'], species)            # [B, 6, 64, P]
    var_atk = o.take(T['var_atk'], species)
    onehot = lambda ids, n: o.stack([o.f32(ids == c) for c in range(n)], -1)
    p_def = seq(w[..., None] * onehot(var_def, Cd), -2)
    p_spe = seq(w[..., None] * onehot(var_spe, Cs), -2)
    wm = w[..., None] * o.f32(var_has)                 # [B, 6, 64, P]
    p_move = seq(wm, -2)
    joint = seq(wm[..., None] * onehot(var_atk, Ca), -3)   # [B, 6, P, Ca]
    p_atk = o.where(p_move[..., None] > 0, joint / o.maximum(p_move, 1e-30)[..., None], 0.0)
    prob = lambda key: seq(w * o.f32(o.take(T[key], species)), -1)
    from .v5_calc import AB5
    ability = o.take(T['var_ability5'], species)
    p_ability = lambda name: seq(w * o.f32(ability == AB5[name]), -1)
    return dict(p_def=p_def, p_spe=p_spe, p_move=p_move, p_atk=p_atk, p_choice_band=prob('var_item_choiceband'),
                p_levitate=p_ability('levitate'), p_shadowtag=p_ability('shadowtag'), p_arenatrap=p_ability('arenatrap'),
                p_magnetpull=p_ability('magnetpull'),
                p_leftovers=prob('var_item_leftovers'), p_lum=prob('var_item_lum'),
                p_white_herb=prob('var_item_whiteherb'), mass=seq(w, -1))


def _seq_sum(o, x, axis):
    """Sum along ``axis`` by sequential adds over the lanes (one operation order in every backend)."""
    x = o.moveaxis(x, axis, -1)
    total = x[..., 0]
    for c in range(1, x.shape[-1]):
        total = total + x[..., c]
    return total
