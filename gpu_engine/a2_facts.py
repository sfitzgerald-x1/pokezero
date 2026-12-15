"""Per-reader public facts (a2_records.PublicFacts) for the simulator anchors, from what each reader actually holds.

- facts_D: the device public carry (the collector's own trackers + engine State.item_knocked) and the D observation
  actually built;
- facts_W: the owner's v4 fold state (the state the owner encoder encoded from) and the W view actually built.

Carry-level facts are read through the effect-probe device mode's own readers of the two carries
(effect_probe_device.device_view and effect_probe_device.b2_side), so this module adds no second reading of either
carry. Model-visible columns are read from the view tensors at the UNIQUE token whose species category names that
Pokemon (ambiguity — 1-to-many or many-to-1 — is a FAIL fact, never a first match). All 16 move buckets are persisted
with exact binary validity checked before any bool conversion. Legal action identities are decoded per reader from its
own emitted action tokens, legal_action_mask and switch_targets. `S-STATUS.token` is decoded from each reader's own
emitted CATEGORY_SECONDARY id; `S-STATUS.carry` stays the reader's retained carry status and is never overwritten by a
request. `physical` is the STABLE authored team index (the engine's physical slot), mapped from the simulator's species
identity; a species that occurs twice on one side cannot be mapped by identity and is reported with physical -1.
"""
import math

import numpy as np

from . import a2_records as R
from . import a2_wire as wire

OWN_TOKENS = range(1, 7)
OPP_TOKENS = range(7, 13)
MOVE_LANE_TOKENS = range(13, 17)
SWITCH_LANE_TOKENS = range(17, 22)
P_TOKEN_COUNT = 23
TAIL_OFFSET = 16          # the tail token of opponent token 7+i is 23+i (D and W only; P has 23 tokens and no tail)


def _columns():
    from pokezero import showdown as S
    n = lambda name: S.v4_numeric_index(getattr(S, 'NUMERIC_' + name))
    return dict(pp=n('OPP_MOVE_PP_OFFSET'), pp_valid=n('OPP_MOVE_PP_VALID_OFFSET'), sleep=n('SLEEP_TURNS'),
                rest=n('REST_SLEEP'), wake=n('WAKE_KNOWN'), item_held=n('ITEM_HELD'), move_pp=n('MOVE_PP_FRACTION'),
                active=n('ACTIVE'), legal=n('LEGAL'), encore=n('ENCORE_TURNS'), type1=S.CATEGORY_TYPE_1,
                type2=S.CATEGORY_TYPE_2, buckets=S.BELIEF_MOVE_BUCKET_COUNT, move_offset=S.CATEGORY_BELIEF_MOVE_OFFSET,
                primary=S.CATEGORY_PRIMARY, secondary=S.CATEGORY_SECONDARY)


def category_label(catalog, value):
    """The vocabulary label of a category id ('' for 0, '?<id>' outside the literal tokens: an OOV bucket)."""
    tokens = catalog.vocabulary.tokens
    value = int(value)
    if value <= 0:
        return ''
    return tokens[value - 1] if value <= len(tokens) else f'?{value}'


def _suffix(label):
    return wire.toid(label.rsplit(':', 1)[-1]) if label else ''


def _binary_valid(raw_valid):
    """Exact binary validity before any bool conversion: True for 1.0, False for 0.0, None otherwise."""
    if isinstance(raw_valid, bool) or not isinstance(raw_valid, (int, float)) or not math.isfinite(raw_valid):
        return None
    if raw_valid == 1.0:
        return True
    if raw_valid == 0.0:
        return False
    return None


def tokens_matching(view, catalog, tokens, species):
    """All tokens in `tokens` whose PRIMARY category names `species` (toid)."""
    if view is None or not species:
        return ()
    c = _columns()
    cat = view['categorical_ids']
    out = []
    for t in tokens:
        label = category_label(catalog, cat[t, c['primary']])
        if label.startswith('species:') and _suffix(label) == species:
            out.append(int(t))
    return tuple(out)


def resolve_token(view, catalog, tokens, species, carry=None):
    """(token, ambiguous) for one Pokemon: unique match only; >1 matching tokens or conflicting own/transform matches
    returns (None, True) rather than silently taking the first match."""
    if view is None:
        return None, False
    own_matches = tokens_matching(view, catalog, tokens, species)
    if carry is not None and carry.get('transformed') and carry.get('transform_species'):
        tf_species = wire.toid(carry['transform_species'])
        if tf_species and tf_species != species:
            tf_matches = tokens_matching(view, catalog, tokens, tf_species)
            if len(tf_matches) > 1 or len(own_matches) > 1 or (tf_matches and own_matches):
                return None, True
            if len(tf_matches) == 1:
                return tf_matches[0], False
            if len(own_matches) == 1:
                return own_matches[0], False
            return None, False
    if len(own_matches) > 1:
        return None, True
    return (own_matches[0], False) if len(own_matches) == 1 else (None, False)


def token_of(view, catalog, tokens, species):
    """The UNIQUE token in `tokens` whose PRIMARY category names `species` (toid), or None if absent or ambiguous."""
    token, _ = resolve_token(view, catalog, tokens, species)
    return token


def token_of_mon(view, catalog, tokens, species, carry=None):
    """Unique token by the Pokemon's species or (when Transformed) its transform target; None if absent or ambiguous."""
    token, _ = resolve_token(view, catalog, tokens, species, carry)
    return token


def _check_unique_tokens(mons):
    """Side-level uniqueness check: if two distinct physical mons resolved to the SAME token index, mark every claimant
    token_ambiguous=True and clear its view-derived fields so two expected mons can never share a token."""
    claimants = {}
    for idx, m in enumerate(mons):
        if m is not None and m.token is not None:
            claimants.setdefault(m.token, []).append(idx)
    shared = {idx for idxs in claimants.values() if len(idxs) > 1 for idx in idxs}
    if not shared:
        return list(mons)
    out = list(mons)
    for idx in shared:
        m = out[idx]
        n = len(m.moves)
        out[idx] = m._replace(
            pp_cols=(None,) * n, pp_valid_cols=(None,) * n, item_held_col=None, sleep_cols=(None, None, None),
            move_buckets=None, status_token=None, token=None, token_ambiguous=True,
            law_posterior=None, belief_effective=None,
        )
    return out


def physical_index(physical_species, side, species):
    names = list(physical_species[side])
    return names.index(species) if names.count(species) == 1 else -1


def _raw_move_buckets(view, catalog, token, c):
    """All 16 raw move buckets on `token`: (category id, label, raw validity float, raw fraction float)."""
    if view is None or token is None:
        return None
    num, cat = view['numeric_features'], view['categorical_ids']
    buckets = []
    for k in range(c['buckets']):
        cid = int(cat[token, c['move_offset'] + k])
        label = category_label(catalog, cid)
        raw_valid = float(num[token, c['pp_valid'] + k])
        fraction = float(num[token, c['pp'] + k])
        buckets.append(dict(category=cid, label=label, raw_valid=raw_valid, fraction=fraction))
    return tuple(buckets)


def _view_columns_for(view, catalog, token, moves, *, opponent, item_held_written):
    """View-derived columns on `token`: (pp, valid, held, sleep, move_buckets, status_token).

    Persists all 16 raw move buckets and requires exact binary validity (0.0 or 1.0) before any bool conversion.
    A disclosed valid move must be unique across all 16 buckets; an invalid candidate (raw_valid == 0.0) is never
    treated as a revealed move. `status_token` is decoded directly from CATEGORY_SECONDARY.
    """
    c = _columns()
    if view is None or token is None:
        return tuple(None for _ in moves), tuple(None for _ in moves), None, (None, None, None), None, None
    num, cat = view['numeric_features'], view['categorical_ids']
    buckets = _raw_move_buckets(view, catalog, token, c)
    by_move = {}
    for b in buckets:
        if b['label'].startswith(('belief:possible_move:', 'move:')):
            mv = wire.canonical_move(_suffix(b['label']))
            if mv:
                by_move.setdefault(mv, []).append(b)
    pp, valid = [], []
    for m, _ in moves:
        hits = by_move.get(m, ())
        bad = [b for b in hits if _binary_valid(b['raw_valid']) is None]
        valids = [b for b in hits if _binary_valid(b['raw_valid']) is True]
        if bad:
            pp.append(float(bad[0]['fraction']))
            valid.append(None)
        elif len(valids) == 1:
            pp.append(float(valids[0]['fraction']))
            valid.append(True)
        elif len(valids) > 1:
            pp.append(None)
            valid.append(None)
        elif hits:
            # Invalid candidate bucket(s) only: never treated as a revealed move.
            pp.append(float(hits[0]['fraction']))
            valid.append(False)
        else:
            pp.append(None)
            valid.append(None)
    held = float(num[token, c['item_held']]) if (opponent and item_held_written) else None
    sleep = (float(num[token, c['sleep']]), float(num[token, c['rest']]), float(num[token, c['wake']]))
    sec_id = int(cat[token, c['secondary']])
    status_token = dict(id=sec_id, label=category_label(catalog, sec_id))
    return tuple(pp), tuple(valid), held, sleep, buckets, status_token


def _columns_for(view, catalog, token, moves, *, opponent, item_held_written):
    """Backwards-compatible 4-tuple view column reader: (pp, valid, held, sleep)."""
    pp, valid, held, sleep, _, _ = _view_columns_for(view, catalog, token, moves, opponent=opponent,
                                                     item_held_written=item_held_written)
    return pp, valid, held, sleep


def own_token_species(view, catalog):
    """Switch-target decoder for W and P: maps target party index t in 0..5 to the species on own token 1+t."""
    c = _columns()
    cat = view['categorical_ids']

    def lookup(target):
        if not 0 <= target < 6:
            return None
        label = category_label(catalog, cat[1 + target, c['primary']])
        return _suffix(label) if label.startswith('species:') and not label.startswith('species:slot:') else None
    return lookup


def decode_legal_actions(view, catalog, *, switch_target_species):
    """Decode legal action identities purely from THIS reader's own emitted action tokens (13..21),
    legal_action_mask (9,) and switch_targets (5,). Never reads the simulator's request move list."""
    if view is None:
        return ()
    c = _columns()
    cat = view['categorical_ids']
    num = view['numeric_features']
    legal = np.asarray(view['legal_action_mask'])
    targets = np.asarray(view['switch_targets'])
    out = []
    for lane in range(4):
        if not bool(legal[lane]):
            continue
        tok = 13 + lane
        label = category_label(catalog, cat[tok, c['primary']])
        legal_num = float(num[tok, c['legal']])
        if label.startswith('move:') and not label.startswith('move:slot:') and legal_num == 1.0:
            out.append('move:' + wire.canonical_move(_suffix(label)))
        else:
            out.append(f'move:?bad:{label or "empty"}@{legal_num}')
    for lane in range(5):
        if not bool(legal[4 + lane]):
            continue
        tok = 17 + lane
        label = category_label(catalog, cat[tok, c['primary']])
        legal_num = float(num[tok, c['legal']])
        tok_sp = _suffix(label) if (label.startswith('species:') and not label.startswith('species:slot:')) else None
        target = int(targets[lane])
        map_sp = switch_target_species(target)
        if tok_sp and map_sp and tok_sp == map_sp and legal_num == 1.0:
            out.append('switch:' + tok_sp)
        else:
            out.append(f'switch:?bad:{tok_sp or label}!={map_sp}@{target}/{legal_num}')
    return tuple(sorted(out))


def lanes(words):
    """Sorted lane indices set in a list of uint32 words (word i bit j is lane 32*i + j)."""
    if words is None:
        return None
    return tuple(32 * i + b for i, w in enumerate(words) for b in range(32) if (int(w) >> b) & 1)


def _belief_facts(carry):
    """The 1.3 belief fields from a reader's carry dictionary (effect_probe_device.device_view / b2_side)."""
    if 'belief_hard' not in carry:
        return {}
    pin = carry.get('belief_pin'); vpin = carry.get('visible_pin')
    conflicts = carry.get('belief_conflicts')
    return dict(belief_hard=lanes(carry.get('belief_hard')), visible_hard=lanes(carry.get('visible_hard')),
                belief_pin=None if pin is None else {'active': bool(pin[1]), 'lanes': lanes(pin[0])},
                visible_pin=None if vpin is None else {'active': bool(vpin[1]), 'lanes': lanes(vpin[0])},
                belief_conflicts=None if conflicts is None else int(sum(int(w) for w in conflicts)))   # a stored count


def law_posterior(view, token):
    """The set-posterior tail token of an opponent token (D and W only; P has 23 tokens and emits no posterior tail).
    v5_observation._append_device: numeric [0,64) posterior weights, [64,128) prior, then prior valid count/64,
    support count/64, reason/3, conflict."""
    if view is None or token is None:
        return None
    n_tokens = view['numeric_features'].shape[0]
    if n_tokens <= P_TOKEN_COUNT or token + TAIL_OFFSET >= n_tokens:
        return None
    row = np.asarray(view['numeric_features'][token + TAIL_OFFSET], np.float64)
    weights, prior = row[:64], row[64:128]
    return {'token': int(token + TAIL_OFFSET), 'support': tuple(int(i) for i in np.flatnonzero(weights > 0)),
            'weights': tuple(float(np.float32(x)) for x in weights), 'prior': tuple(float(np.float32(x)) for x in prior),
            'prior_valid_count': int(round(row[128] * 64)), 'support_count': int(round(row[129] * 64)),
            'conflict': bool(row[131] > 0), 'reason': int(round(row[130] * 3))}


def _opponent_beliefs(carry, view, token):
    out = _belief_facts(carry)
    posterior = law_posterior(view, token)
    out['law_posterior'] = posterior
    # The materialised effective lanes, as the model sees them: the tail's support (the effective mask it was
    # admitted against, v5_observation: posterior_mask == effective).
    out['belief_effective'] = None if posterior is None else posterior['support']
    return out


def _mon(carry, side, physical_species, view, catalog, tokens, *, opponent, item_held_written, knocked, physical=None):
    species = carry['species']
    if physical is None:
        physical = physical_index(physical_species, side, species)
    token, ambiguous = resolve_token(view, catalog, tokens, species, carry)
    moves = tuple((wire.canonical_move(m), int(n)) for m, n in carry['moves'])
    pp, valid, held, sleep, buckets, status_token = _view_columns_for(
        view, catalog, token, moves, opponent=opponent, item_held_written=item_held_written)
    extra = _opponent_beliefs(carry, view, token) if opponent else {}
    return R.MonFacts(physical, species, moves, pp, valid,
        tuple(carry.get('copied_slots', ())), held, carry['shown_item'], bool(carry['item_removed']), knocked,
        (int(carry['sleep_turns']), int(carry['sleep_skipped_turns']), bool(carry['rest_sleep']),
         int(carry['sleep_cant_pending'])), sleep, carry['status'],
        move_buckets=buckets, status_token=status_token, token=token, token_ambiguous=ambiguous,
        carry_present=True, **extra)


def _side_facts(mons, side, physical_species, view, catalog, observer, *, item_held_written, knocked_of,
                request=None, base_moves=None):
    out = [None] * 6
    carries = {}
    opponent = side != observer
    tokens = OPP_TOKENS if opponent else OWN_TOKENS
    for k, carry in enumerate(mons):
        if carry is None:
            continue
        physical = physical_index(physical_species, side, carry['species'])
        mon = _mon(carry, side, physical_species, view, catalog, tokens, opponent=opponent,
                   item_held_written=item_held_written, knocked=knocked_of(k, physical), physical=physical)
        if 0 <= mon.physical < 6 and out[mon.physical] is None:
            out[mon.physical] = mon
            carries[mon.physical] = carry
    if not opponent and view is not None and request is not None:
        out = _own_from_request(out, request, side, physical_species, view, catalog, item_held_written, base_moves,
                                carries)
    else:
        out = _check_unique_tokens(out)
    return tuple(out)


def _own_from_request(out, request, side, physical_species, view, catalog, item_held_written, base_moves=None,
                      carries=None):
    """Attach view-only facts for all six own Pokemon at a PR boundary (where `view` is present).

    - Retained carry fields (status, sleep_raw, shown_item, item_removed, knocked_mark, move charge ledger) are NEVER
      overwritten from the request: a held member keeps its retained carry (`carry_present=True`), including its
      pre-faint carry status.
    - An unseen own bench member (not in the reader's public carry) gets a view-only MonFacts (`carry_present=False`)
      so model-column anchors (`S-PP.effective` own, `S-SLEEP.normalized` own, `S-STATUS.token` own) can inspect its
      emitted token without ever fabricating a carry entry for carry anchors.
    - `base_moves` ({physical: move ids}) is the REAL moveset from the first request listing the Pokemon.
    """
    if view is None:
        return _check_unique_tokens(out)
    out = list(out)
    for i, entry in enumerate(request['side']['pokemon']):
        species = wire.request_species(request, i)
        physical = physical_index(physical_species, side, species)
        if not 0 <= physical < 6:
            continue
        held = out[physical]
        ledger = dict(held.moves) if held is not None else {}
        real = (base_moves or {}).get(physical, entry.get('moves', ()))
        moves = tuple((wire.canonical_move(m), int(ledger.get(wire.canonical_move(m), 0))) for m in real)
        token, ambiguous = resolve_token(view, catalog, OWN_TOKENS, species, (carries or {}).get(physical))
        pp, valid, item_col, sleep_cols, buckets, status_token = _view_columns_for(
            view, catalog, token, moves, opponent=False, item_held_written=item_held_written)
        if held is not None:
            # Keep held.status (the reader's retained carry status) untouched; S-STATUS.token reads status_token.
            out[physical] = held._replace(
                moves=moves, pp_cols=pp, pp_valid_cols=valid, sleep_cols=sleep_cols,
                move_buckets=buckets, status_token=status_token, token=token, token_ambiguous=ambiguous,
                carry_present=True,
            )
        else:
            out[physical] = R.MonFacts(
                physical, species, moves, pp, valid, (), item_col, '', False, None,
                (0, 0, False, 0), sleep_cols, '',
                move_buckets=buckets, status_token=status_token, token=token, token_ambiguous=ambiguous,
                carry_present=False,
            )
    return _check_unique_tokens(out)


def active_facts(side_view, view, catalog, tokens, legal):
    """ActiveFacts of one side's active Pokemon: the model-visible species, types and Encore column on the UNIQUE token
    whose ACTIVE column is set (multiple active tokens set token_ambiguous=True), the reader's carry volatiles, Encore
    count and live types, and (own side only) the legal identities decoded from the reader's own emitted view."""
    c = _columns()
    active = side_view.get('active') if side_view else None
    slot = side_view.get('active_slot', (side_view.get('side') or {}).get('active_slot')) if side_view else None
    mon = None
    mons = side_view.get('mons') if side_view else None
    if mons is not None and slot is not None and 0 <= slot < len(mons):
        mon = mons[slot]
    if active is None and mon is None:
        return None
    token, ambiguous = None, False
    if view is not None:
        hits = [int(t) for t in tokens if float(view['numeric_features'][t, c['active']]) > 0]
        if len(hits) > 1:
            ambiguous = True
        elif len(hits) == 1:
            token = hits[0]
    species, types, encore_col = '', ('', ''), None
    if token is not None:
        label = category_label(catalog, view['categorical_ids'][token, c['primary']])
        species = _suffix(label) if label.startswith('species:') else ''
        names = []
        for col in (c['type1'], c['type2']):
            lab = category_label(catalog, view['categorical_ids'][token, col])
            names.append(_suffix(lab) if lab.startswith('type:') else '')
        types = tuple(names)
        encore_col = float(view['numeric_features'][token, c['encore']])
    carry_types = None
    if mon is not None and mon.get('types') is not None:
        kinds = [wire.toid(x) for x in mon['types']] + ['', '']
        carry_types = (kinds[0], kinds[1])
    return R.ActiveFacts(species, types, tuple(sorted((active or {}).get('volatiles', ()))),
                         None if active is None else active.get('encore_turns'), tuple(legal), encore_col, carry_types,
                         token_ambiguous=ambiguous)


def sleep_clause(side_views, physical_species):
    """PublicFacts.sleep_clause: a pair indexed by the VICTIM side s of (holder, victims), as the reader stores them
    (public_sleep_clause.State, and the device port's mirror of it):
    - holder: the reader's holder for the INDUCING side 1-s (its victim's slot on side s: the last non-Rest sleep a
      side-(1-s) move induced, ability-induced sleep excluded), mapped to side s's stable physical index, or -1;
    - victims: six bools indexed by side s's stable physical index, True where the reader's victim flag is set (the
      parser victim set: every non-Rest sleep a foe induced, ability-induced included, cleared by a sleep cure or a
      faint).
    side_views are the readers' side dictionaries (effect_probe_device.device_view / b2_side), whose 'side' entry of
    side x holds sleep_clause_holder (the holder for inducing side x, an opponent slot, or -1) and
    sleep_clause_victims (side x's per-slot victim flags); slots are mapped by species."""
    def physical(side, slot):
        mons = side_views[side]['mons']
        if slot is None or not 0 <= slot < len(mons) or mons[slot] is None:
            return -1
        return physical_index(physical_species, side, mons[slot]['species'])
    out = []
    for s in (0, 1):
        holder = int(side_views[1 - s]['side']['sleep_clause_holder'])
        victims = [False] * 6
        for slot, flag in enumerate(side_views[s]['side']['sleep_clause_victims']):
            p = physical(s, slot) if flag else -1
            if p >= 0:
                victims[p] = True
        out.append((physical(s, holder) if holder >= 0 else -1, tuple(victims)))
    return tuple(out)


def first_request_moves(known, request, side, physical_species):
    """Update `known` ({physical: move ids}) with each own Pokemon's moves from the first request that lists it:
    the base move slots before any Transform."""
    if request is None:
        return known
    for i, entry in enumerate(request['side']['pokemon']):
        physical = physical_index(physical_species, side, wire.request_species(request, i))
        if 0 <= physical < 6 and physical not in known:
            known[physical] = tuple(entry.get('moves', ()))
    return known


def own_move_pp_fraction(view):
    if view is None:
        return (None, None, None, None)
    c = _columns()
    lanes = []
    for t in MOVE_LANE_TOKENS:
        lanes.append(float(view['numeric_features'][t, c['move_pp']]) if bool(view['attention_mask'][t]) else None)
    return tuple(lanes)


def facts_D(trackers, view, observer, physical_species, vocab, catalog, *, item_held_written, refusal=None, legal=None,
            request=None, base_moves=None, state=None):
    """D's PublicFacts for one observer seat: carry facts from the device trackers (host numpy, batch 1) and engine
    State.item_knocked (indexed by PHYSICAL slot), model columns and legal action identities from the D observation
    actually built. Refuses (ValueError) if `state` or `state.item_knocked` is missing (never falls back to None)."""
    kind = 'view' if view is not None else 'carry'
    if refusal is not None or trackers is None:
        return R.PublicFacts('D', observer, (None,) * 6, (None,) * 6, own_move_pp_fraction(view), refusal, kind=kind)
    raw_knocked = None if state is None else getattr(state, 'item_knocked', None)
    if raw_knocked is None:
        raise ValueError('facts_D requires engine state with item_knocked (never falls back to None)')
    knocked_arr = np.asarray(raw_knocked)
    if knocked_arr.ndim != 3 or knocked_arr.shape[0] < 1 or knocked_arr.shape[1:] != (2, 6):
        raise ValueError(f'facts_D requires state.item_knocked with shape (B, 2, 6), got {knocked_arr.shape!r}')
    from . import effect_probe_device as dev
    carry = dev.device_view(trackers, 0, vocab)
    sides = []
    for side in (0, 1):
        k_of = lambda _k, p, s=side: (bool(knocked_arr[0, s, p]) if 0 <= p < 6 else None)
        sides.append(_side_facts(carry[side]['mons'], side, physical_species, view, catalog, observer,
                                 item_held_written=item_held_written, knocked_of=k_of, request=request,
                                 base_moves=base_moves))
    d_switch = lambda t: (physical_species[observer][t] if 0 <= t < 6 else None)
    own_legal = decode_legal_actions(view, catalog, switch_target_species=d_switch) if view is not None else ()
    actives = tuple(active_facts(dict(carry[side], active_slot=carry[side]['side']['active_slot']), view, catalog,
                                 OWN_TOKENS if side == observer else OPP_TOKENS, own_legal if side == observer else ())
                    for side in (0, 1))
    return R.PublicFacts('D', observer, sides[1 - observer], sides[observer], own_move_pp_fraction(view), refusal,
                         actives, sleep_clause((carry[0], carry[1]), physical_species), kind=kind)


def facts_W(state, view, observer, physical_species, catalog, *, item_held_written, refusal=None, legal=None,
            request=None, base_moves=None):
    """W's PublicFacts for one observer seat from that seat's own fold state (host numpy, batch 1): both sides as the
    owner sees them, read by effect_probe_device.b2_side. Legal action identities are decoded from W's own view."""
    from . import effect_probe_device as dev
    kind = 'view' if view is not None else 'carry'
    if state is None:
        return R.PublicFacts('W', observer, (None,) * 6, (None,) * 6, own_move_pp_fraction(view), refusal, kind=kind)
    items = state.context.items
    knocked = getattr(items, 'knocked', None)
    sides, views = [], []
    for side in (0, 1):
        side_view = dev.b2_side(state, 0, 0, side, catalog)
        views.append(side_view)
        mons = side_view['mons']
        k_of = (lambda _k, _p, s=side: None) if knocked is None else (
            lambda k, _p, s=side: bool(np.asarray(knocked)[0, s, k]))
        sides.append(_side_facts(mons, side, physical_species, view, catalog, observer,
                                 item_held_written=item_held_written, knocked_of=k_of, request=request,
                                 base_moves=base_moves))
    own_legal = (decode_legal_actions(view, catalog, switch_target_species=own_token_species(view, catalog))
                 if view is not None else ())
    actives = tuple(active_facts(dict(views[side], active_slot=views[side]['side']['active_slot']), view, catalog,
                                 OWN_TOKENS if side == observer else OPP_TOKENS, own_legal if side == observer else ())
                    for side in (0, 1))
    return R.PublicFacts('W', observer, sides[1 - observer], sides[observer], own_move_pp_fraction(view), refusal,
                         actives, sleep_clause(views, physical_species), kind=kind)
