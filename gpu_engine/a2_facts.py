"""Per-reader public facts (a2_records.PublicFacts) for the simulator anchors, from what each reader actually holds.

- facts_D: the device public carry (the collector's own trackers) and the D observation actually built;
- facts_W: the owner's v4 fold state (the state the owner encoder encoded from) and the W view actually built.

Carry-level facts are read through the effect-probe device mode's own readers of the two carries
(effect_probe_device.device_view and effect_probe_device.b2_side), so this module adds no second reading of either
carry. Model-visible columns are read from the view tensors at the token whose species category names that Pokemon.
`physical` is the STABLE authored team index (the engine's physical slot), mapped from the simulator's species
identity; a species that occurs twice on one side cannot be mapped by identity and is reported with physical -1.
"""
import numpy as np

from . import a2_records as R
from . import a2_wire as wire

OWN_TOKENS = range(1, 7)
OPP_TOKENS = range(7, 13)
MOVE_LANE_TOKENS = range(13, 17)


def _columns():
    from pokezero import showdown as S
    n = lambda name: S.v4_numeric_index(getattr(S, 'NUMERIC_' + name))
    return dict(pp=n('OPP_MOVE_PP_OFFSET'), pp_valid=n('OPP_MOVE_PP_VALID_OFFSET'), sleep=n('SLEEP_TURNS'),
                rest=n('REST_SLEEP'), wake=n('WAKE_KNOWN'), item_held=n('ITEM_HELD'), move_pp=n('MOVE_PP_FRACTION'),
                active=n('ACTIVE'), encore=n('ENCORE_TURNS'), type1=S.CATEGORY_TYPE_1, type2=S.CATEGORY_TYPE_2,
                buckets=S.BELIEF_MOVE_BUCKET_COUNT, move_offset=S.CATEGORY_BELIEF_MOVE_OFFSET, primary=S.CATEGORY_PRIMARY)


def category_label(catalog, value):
    """The vocabulary label of a category id ('' for 0, '?<id>' outside the literal tokens: an OOV bucket)."""
    tokens = catalog.vocabulary.tokens
    value = int(value)
    if value <= 0:
        return ''
    return tokens[value - 1] if value <= len(tokens) else f'?{value}'


def _suffix(label):
    return wire.toid(label.rsplit(':', 1)[-1]) if label else ''


def token_of(view, catalog, tokens, species):
    """The token in `tokens` whose PRIMARY category names `species` (toid), or None (also with no view)."""
    if view is None:
        return None
    c = _columns()
    for t in tokens:
        label = category_label(catalog, view['categorical_ids'][t, c['primary']])
        if label.startswith('species:') and _suffix(label) == species:
            return t
    return None


def token_of_mon(view, catalog, tokens, species, carry=None):
    """token_of by the Pokemon's own species, else (a Transformed Pokemon, whose token shows its target) by the
    reader's recorded transform target."""
    token = token_of(view, catalog, tokens, species)
    if token is None and carry is not None and carry.get('transformed') and carry.get('transform_species'):
        token = token_of(view, catalog, tokens, wire.toid(carry['transform_species']))
    return token


def physical_index(physical_species, side, species):
    names = list(physical_species[side])
    return names.index(species) if names.count(species) == 1 else -1


def _columns_for(view, catalog, token, moves, *, opponent, item_held_written):
    c = _columns()
    if view is None or token is None:
        return tuple(None for _ in moves), tuple(None for _ in moves), None, (None, None, None)
    num, cat = view['numeric_features'], view['categorical_ids']
    bucket = {}
    for k in range(c['buckets']):
        move = wire.canonical_move(_suffix(category_label(catalog, cat[token, c['move_offset'] + k])))   # typed Hidden Power -> 'hiddenpower'
        if move and move not in bucket:
            bucket[move] = k
    # The move buckets carry the opponent's revealed moves, and (self_moves) the owner's own request moves with their
    # exact PP on the own tokens (private_self_moves writes the same bucket, PP and PP-valid columns).
    pp = tuple(float(num[token, c['pp'] + bucket[m]]) if m in bucket else None for m, _ in moves)
    valid = tuple(bool(num[token, c['pp_valid'] + bucket[m]] > 0) if m in bucket else None for m, _ in moves)
    held = float(num[token, c['item_held']]) if (opponent and item_held_written) else None
    sleep = (float(num[token, c['sleep']]), float(num[token, c['rest']]), float(num[token, c['wake']]))
    return pp, valid, held, sleep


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


TAIL_OFFSET = 16          # the tail token of opponent token 7+i is 23+i


def law_posterior(view, token):
    """The set-posterior tail token of an opponent token (v5_observation._append_device: numeric [0,64) the
    posterior weights, [64,128) the prior, then prior valid count/64, support count/64, reason/3, conflict)."""
    if view is None or token is None or token + TAIL_OFFSET >= view['numeric_features'].shape[0]:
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


def _mon(carry, side, physical_species, view, catalog, tokens, *, opponent, item_held_written, knocked):
    species = carry['species']
    token = token_of_mon(view, catalog, tokens, species, carry)
    moves = tuple((wire.canonical_move(m), int(n)) for m, n in carry['moves'])
    pp, valid, held, sleep = _columns_for(view, catalog, token, moves, opponent=opponent,
                                          item_held_written=item_held_written)
    return R.MonFacts(physical_index(physical_species, side, species), species, moves, pp, valid,
        tuple(carry.get('copied_slots', ())), held, carry['shown_item'], bool(carry['item_removed']), knocked,
        (int(carry['sleep_turns']), int(carry['sleep_skipped_turns']), bool(carry['rest_sleep']),
         int(carry['sleep_cant_pending'])), sleep, carry['status'], **(_opponent_beliefs(carry, view, token)
                                                                         if opponent else {}))


def _side_facts(mons, side, physical_species, view, catalog, observer, *, item_held_written, knocked_of,
                request=None, base_moves=None):
    out = [None] * 6
    carries = {}
    opponent = side != observer
    tokens = OPP_TOKENS if opponent else OWN_TOKENS
    for k, carry in enumerate(mons):
        if carry is None:
            continue
        mon = _mon(carry, side, physical_species, view, catalog, tokens, opponent=opponent,
                   item_held_written=item_held_written, knocked=knocked_of(k))
        if 0 <= mon.physical < 6 and out[mon.physical] is None:
            out[mon.physical] = mon
            carries[mon.physical] = carry
    if not opponent and request is not None:
        out = _own_from_request(out, request, side, physical_species, view, catalog, item_held_written, base_moves,
                                carries)
    return tuple(out)


STATUS_OF_CONDITION = ('slp', 'psn', 'tox', 'brn', 'par', 'frz')


def _own_from_request(out, request, side, physical_species, view, catalog, item_held_written, base_moves=None,
                      carries=None):
    """The observer's OWN facts as its observation is built: all six own Pokemon from the request (stable physical
    index by species), EVERY request move with this reader's PP / PP-valid columns (the self_moves block), and the
    reader's own sleep, status and item. Carry fields (charge ledger, sleep counters, shown item) are kept where the
    reader holds the Pokemon; a request move the ledger has not charged has 0 charged uses. `base_moves`
    ({physical: move ids}) is the REAL moveset, the base move slots as the first request listing the Pokemon showed
    them (a later request of a Transformed Pokemon lists the copies; self_moves keeps the real set)."""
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
        token = token_of_mon(view, catalog, OWN_TOKENS, species, (carries or {}).get(physical))
        pp, valid, item_col, sleep_cols = _columns_for(view, catalog, token, moves, opponent=False,
                                                       item_held_written=item_held_written)
        condition = str(entry.get('condition', '')).split()
        status = next((x for x in condition[1:] if x in STATUS_OF_CONDITION), '') if len(condition) > 1 else ''
        if held is not None:
            # Own status is the request's (the own side's truth): a fainted member ('0 fnt') has none, never the
            # public ledger's pre-faint status.
            out[physical] = held._replace(moves=moves, pp_cols=pp, pp_valid_cols=valid, sleep_cols=sleep_cols,
                                          status=status)
        else:
            out[physical] = R.MonFacts(physical, species, moves, pp, valid, (), item_col, '', False, None,
                                       (0, 0, False, 0), sleep_cols, status)
    return out


def active_facts(side_view, view, catalog, tokens, legal):
    """ActiveFacts of one side's active Pokemon: the model-visible species and types on the token whose ACTIVE
    column is set, the reader's carry volatiles, Encore count and live types, and (own side only) the legal
    identities of the emitted legal mask."""
    c = _columns()
    active = side_view.get('active') if side_view else None
    slot = side_view.get('active_slot', (side_view.get('side') or {}).get('active_slot')) if side_view else None
    mon = None
    mons = side_view.get('mons') if side_view else None
    if mons is not None and slot is not None and 0 <= slot < len(mons):
        mon = mons[slot]
    if active is None and mon is None:
        return None
    token = None
    if view is not None:
        for t in tokens:
            if float(view['numeric_features'][t, c['active']]) > 0:
                token = t
                break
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
                         None if active is None else active.get('encore_turns'), tuple(legal), encore_col, carry_types)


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


def facts_D(trackers, view, observer, physical_species, vocab, catalog, *, item_held_written, refusal=None, legal=(),
            request=None, base_moves=None):
    """D's PublicFacts for one observer seat: carry facts from the device trackers (host numpy, batch 1), columns from
    the D observation of that seat (host dict, as view_arrays)."""
    from . import effect_probe_device as dev
    carry = dev.device_view(trackers, 0, vocab)
    knocked = getattr(trackers, 'item_knocked', None)
    sides = []
    for side in (0, 1):
        k_of = (lambda k, s=side: None) if knocked is None else (lambda k, s=side: bool(np.asarray(knocked)[0, s, k]))
        sides.append(_side_facts(carry[side]['mons'], side, physical_species, view, catalog, observer,
                                 item_held_written=item_held_written, knocked_of=k_of, request=request,
                                 base_moves=base_moves))
    actives = tuple(active_facts(dict(carry[side], active_slot=carry[side]['side']['active_slot']), view, catalog,
                                 OWN_TOKENS if side == observer else OPP_TOKENS, legal if side == observer else ())
                    for side in (0, 1))
    return R.PublicFacts('D', observer, sides[1 - observer], sides[observer], own_move_pp_fraction(view), refusal,
                         actives, sleep_clause((carry[0], carry[1]), physical_species))


def facts_W(state, view, observer, physical_species, catalog, *, item_held_written, refusal=None, legal=(),
            request=None, base_moves=None):
    """W's PublicFacts for one observer seat from that seat's own fold state (host numpy, batch 1): both sides as the
    owner sees them, read by effect_probe_device.b2_side."""
    from . import effect_probe_device as dev
    if state is None:
        return R.PublicFacts('W', observer, (None,) * 6, (None,) * 6, own_move_pp_fraction(view), refusal)
    items = state.context.items
    knocked = getattr(items, 'knocked', None)
    sides, views = [], []
    for side in (0, 1):
        side_view = dev.b2_side(state, 0, 0, side, catalog)
        views.append(side_view)
        mons = side_view['mons']
        k_of = (lambda k, s=side: None) if knocked is None else (lambda k, s=side: bool(np.asarray(knocked)[0, s, k]))
        sides.append(_side_facts(mons, side, physical_species, view, catalog, observer,
                                 item_held_written=item_held_written, knocked_of=k_of, request=request,
                                 base_moves=base_moves))
    actives = tuple(active_facts(dict(views[side], active_slot=views[side]['side']['active_slot']), view, catalog,
                                 OWN_TOKENS if side == observer else OPP_TOKENS, legal if side == observer else ())
                    for side in (0, 1))
    return R.PublicFacts('W', observer, sides[1 - observer], sides[observer], own_move_pp_fraction(view), refusal,
                         actives, sleep_clause(views, physical_species))
