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
    """The token in `tokens` whose PRIMARY category names `species` (toid), or None."""
    c = _columns()
    for t in tokens:
        label = category_label(catalog, view['categorical_ids'][t, c['primary']])
        if label.startswith('species:') and _suffix(label) == species:
            return t
    return None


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
        move = _suffix(category_label(catalog, cat[token, c['move_offset'] + k]))
        if move and move not in bucket:
            bucket[move] = k
    pp = tuple(float(num[token, c['pp'] + bucket[m]]) if opponent and m in bucket else None for m, _ in moves)
    valid = tuple(bool(num[token, c['pp_valid'] + bucket[m]] > 0) if opponent and m in bucket else None for m, _ in moves)
    held = float(num[token, c['item_held']]) if (opponent and item_held_written) else None
    sleep = (float(num[token, c['sleep']]), float(num[token, c['rest']]), float(num[token, c['wake']]))
    return pp, valid, held, sleep


def _mon(carry, side, physical_species, view, catalog, tokens, *, opponent, item_held_written, knocked):
    species = carry['species']
    token = token_of(view, catalog, tokens, species)
    moves = tuple((wire.canonical_move(m), int(n)) for m, n in carry['moves'])
    pp, valid, held, sleep = _columns_for(view, catalog, token, moves, opponent=opponent,
                                          item_held_written=item_held_written)
    return R.MonFacts(physical_index(physical_species, side, species), species, moves, pp, valid,
        tuple(carry.get('copied_slots', ())), held, carry['shown_item'], bool(carry['item_removed']), knocked,
        (int(carry['sleep_turns']), int(carry['sleep_skipped_turns']), bool(carry['rest_sleep']),
         int(carry['sleep_cant_pending'])), sleep, carry['status'])


def _side_facts(mons, side, physical_species, view, catalog, observer, *, item_held_written, knocked_of):
    out = [None] * 6
    opponent = side != observer
    tokens = OPP_TOKENS if opponent else OWN_TOKENS
    for k, carry in enumerate(mons):
        if carry is None:
            continue
        mon = _mon(carry, side, physical_species, view, catalog, tokens, opponent=opponent,
                   item_held_written=item_held_written, knocked=knocked_of(k))
        if 0 <= mon.physical < 6 and out[mon.physical] is None:
            out[mon.physical] = mon
    return tuple(out)


def own_move_pp_fraction(view):
    if view is None:
        return (None, None, None, None)
    c = _columns()
    lanes = []
    for t in MOVE_LANE_TOKENS:
        lanes.append(float(view['numeric_features'][t, c['move_pp']]) if bool(view['attention_mask'][t]) else None)
    return tuple(lanes)


def facts_D(trackers, view, observer, physical_species, vocab, catalog, *, item_held_written, refusal=None):
    """D's PublicFacts for one observer seat: carry facts from the device trackers (host numpy, batch 1), columns from
    the D observation of that seat (host dict, as view_arrays)."""
    from . import effect_probe_device as dev
    carry = dev.device_view(trackers, 0, vocab)
    knocked = getattr(trackers, 'item_knocked', None)
    sides = []
    for side in (0, 1):
        k_of = (lambda k, s=side: None) if knocked is None else (lambda k, s=side: bool(np.asarray(knocked)[0, s, k]))
        sides.append(_side_facts(carry[side]['mons'], side, physical_species, view, catalog, observer,
                                 item_held_written=item_held_written, knocked_of=k_of))
    return R.PublicFacts('D', observer, sides[1 - observer], sides[observer], own_move_pp_fraction(view), refusal)


def facts_W(state, view, observer, physical_species, catalog, *, item_held_written, refusal=None):
    """W's PublicFacts for one observer seat from that seat's own fold state (host numpy, batch 1): both sides as the
    owner sees them, read by effect_probe_device.b2_side."""
    from . import effect_probe_device as dev
    if state is None:
        return R.PublicFacts('W', observer, (None,) * 6, (None,) * 6, own_move_pp_fraction(view), refusal)
    items = state.context.items
    knocked = getattr(items, 'knocked', None)
    sides = []
    for side in (0, 1):
        mons = dev.b2_side(state, 0, 0, side, catalog)['mons']
        k_of = (lambda k, s=side: None) if knocked is None else (lambda k, s=side: bool(np.asarray(knocked)[0, s, k]))
        sides.append(_side_facts(mons, side, physical_species, view, catalog, observer,
                                 item_held_written=item_held_written, knocked_of=k_of))
    return R.PublicFacts('W', observer, sides[1 - observer], sides[observer], own_move_pp_fraction(view), refusal)
