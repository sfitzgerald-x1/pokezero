"""Conservative unsplit-replay availability using the shared prefix interpreters.

The retrospective original team is a recipe input, not observed opponent state.
OwnMoveHistory is seeded with that team's full-PP battle-start inventory. Two
copies of its existing cost ledger bound unannounced possible Pressure; no
realized decision or fabricated current PP snapshot is given to either ledger.
Active restrictions consume public_active.project_line's operations. Unknown
availability is a categorized refusal, never an ordinary request fallback.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
from pokezero import own_moves, showdown
from pokezero.belief import _trace_copy_source
from . import g3rb_views as human


class PrefixError(ValueError):
    def __init__(self, cause):
        self.cause = cause
        super().__init__(cause)


def normalize_lines(lines):
    """Only unsplit source logs; expand both owners before any reconstruction."""
    if (type(lines) not in (list, tuple) or len(lines) > 100000
            or any(type(line) is not str or len(line) > 65536 for line in lines)):
        raise PrefixError('malformed_protocol')
    result = []
    for line in lines:
        p = line.split('|')
        kind = p[1] if len(p) > 1 else ''
        if kind == 'split':
            raise PrefixError('split_source_unsupported')
        if kind == '-sethp' and len(p) >= 6 and human.ident(p[4]):
            result.extend(('|-sethp|'+p[2]+'|'+p[3], '|-sethp|'+p[4]+'|'+p[5]))
        else:
            result.append(line)
        conditions = ([p[4]] if kind in ('switch', 'drag', 'replace') and len(p) > 4 else
                      [p[3]] if kind in ('-damage', '-heal', '-sethp') and len(p) > 3 else [])
        if kind == '-sethp' and len(p) >= 6 and human.ident(p[4]):
            conditions.append(p[5])
        for condition in conditions:
            head = condition.split()[0] if condition.split() else ''
            if '/' in head:
                values = head.split('/')
                if (len(values) != 2 or not all(x.isascii() and x.isdecimal() for x in values)
                        or not 0 <= int(values[0]) <= int(values[1]) or int(values[1]) <= 0):
                    raise PrefixError('malformed_hp')
    return result


def original_team_lines(lines):
    """Original-team evidence only, preserving every retained fact's order.

    Transform copies moves and ability, not the held item. Trace's subsequent
    borrowed-ability announcements also say nothing about its original set.
    Attribution uses belief._trace_copy_source and its running/Transformed guard;
    the original Trace event is retained, without adding new donor constraints.
    Decisions and requests always keep the real unfiltered prefix.
    """
    transformed = set(); borrowed = set(); active = {}; result = []
    for line in lines:
        p = line.split('|'); kind = p[1] if len(p) > 1 else ''
        who = human.ident(p[2]) if len(p) > 2 else None
        if who and kind in ('switch', 'drag', 'replace'):
            transformed.discard(active.get(who[0]))
            borrowed.discard(active.get(who[0]))
            active[who[0]] = who
        if who and kind == '-transform':
            transformed.add(who)
        if who in transformed and (kind in ('move', '-ability', '-endability')
                or ('[from] ability:' in line and '[of]' not in line)):
            continue
        is_trace, _donor = _trace_copy_source(line) if kind == '-ability' else (False, None)
        if is_trace and who:
            borrowed.add(who)
        elif who in borrowed and (kind in ('-ability', '-endability')
                or ('[from] ability:' in line and '[of]' not in line)):
            continue
        result.append(line)
        if who and kind == 'faint':
            transformed.discard(who); borrowed.discard(who)
    return result


def original_team_refusals(lines):
    """Refuse seats whose retrospective constraints can describe changed sets.

    This intentionally does not sanitize facts then redraw: ordering and the
    incumbent variant draw stay untouched for every retained seat.
    """
    reasons = {'p1': set(), 'p2': set()}
    changed_moves, changed_items, changed_abilities = set(), set(), set()
    for line in original_team_lines(lines):
        p = line.split('|'); kind = p[1] if len(p) > 1 else ''
        who = human.ident(p[2]) if len(p) > 2 else None
        if not who:
            continue
        if kind in ('switch', 'drag', 'replace'):
            # Temporary move/ability changes end at switch-out; item transfer does not.
            changed_moves = {x for x in changed_moves if x[0] != who[0]}
            changed_abilities = {x for x in changed_abilities if x[0] != who[0]}
        if kind == '-start' and len(p) > 3 and human.toid(p[3]) in ('mimic', 'movemimic'):
            changed_moves.add(who)
        if kind == 'move' and len(p) > 3 and human.toid(p[3]) == 'mimic':
            changed_moves.add(who)
        if kind == 'move' and '[from]' not in line and who in changed_moves and human.toid(p[3]) not in ('transform', 'mimic', 'struggle'):
            reasons[who[0]].add('retrospective_move_origin')
        if kind in ('-item', '-enditem') and any(x in line.lower() for x in ('trick', 'thief', 'knock off', 'knockoff', 'covet', 'switcheroo')):
            changed_items.add(who)
        if who in changed_items and (('[from] item:' in line and '[of]' not in line)
                or (kind == '-enditem' and '[from] move:' not in line)):
            reasons[who[0]].add('retrospective_item_origin')
        if kind in ('-ability', '-endability') and ('[from]' in line or kind == '-endability'):
            if '[from] ability: Trace' not in line:
                changed_abilities.add(who)
        if who in changed_abilities and (kind == '-ability' or ('[from] ability:' in line and '[of]' not in line)):
            reasons[who[0]].add('retrospective_ability_origin')
    return {seat: tuple(sorted(values)) for seat, values in reasons.items()}


def _ability_state(lines):
    """Original public reveals and per-stay running overrides, never suffixes."""
    import re
    running = {}; original = {}; active = {}
    for line in lines:
        p = line.split('|'); kind = p[1] if len(p) > 1 else ''
        who = human.ident(p[2]) if len(p) > 2 else None
        if not who: continue
        if kind in ('switch', 'drag', 'replace', 'faint'):
            running.pop(active.get(who[0]), None)
            active[who[0]] = who if kind != 'faint' else None
            running.pop(who, None)
        elif kind == '-ability' and len(p) > 3:
            trace, donor = _trace_copy_source(line)
            donor = human.ident(donor or '')
            if trace:
                running[who] = human.toid(p[3]) if donor else None
                original[who] = 'trace'
                if donor and donor not in running: original[donor] = human.toid(p[3])
            elif who in running: running[who] = human.toid(p[3]) or None
            else: original[who] = human.toid(p[3]) or None
        elif kind in ('-endability', '-transform'):
            running[who] = None
        elif who not in running and '[of]' not in line:
            match = re.search(r'\[from\] ability: ([^|]+)', line)
            if match: original[who] = human.toid(match[1])
    return running, original, active


def _current_abilities(lines, request, *, forced=False):
    """Project publicly established running copies, never a future set constraint.

    Keep baseAbility and inactive originals. As in the belief Trace reducer a
    missing donor cannot establish a copy; it is not guessed from the subject.
    """
    running, _original, _active = _ability_state(lines)
    for mon in request['side']['pokemon']:
        who = human.ident(mon['ident'])
        if mon['active'] and who in running:
            if running[who] is None and not forced:
                raise PrefixError('current_ability_unknown')
            mon['ability'] = running[who] or ''
    return request


def _restrictions(lines, seat, team, *, forced=False):
    # Reuse the public active parser's interpretation; no JAX state or encoder
    # is needed for this conservative availability-only projection.
    from . import public_active as active
    catalog = SimpleNamespace(ids={n: i for i, n in enumerate(active.NAMES)},
        device=SimpleNamespace(native_truant=None, binding=np.zeros(8, np.uint32)))
    bags = {'p1': set(), 'p2': set()}; recharge = {'p1': False, 'p2': False}
    nick = None; item = ''; choice = None; uncertain_choice = False
    items = {m['nick']: m['item'] for m in team}
    last = None; encore = None; disabled = None; baton = False; changed_moves = False
    forced_move = False; transformed = False; persistent_pp = set(); last_seen = False
    for line in lines:
        p = line.split('|'); kind = p[1] if len(p) > 1 else ''
        who = human.ident(p[2]) if len(p) > 2 else None
        if who and kind in ('switch', 'drag', 'replace', 'faint'):
            s = who[0]
            bags[s] = bags[s] & showdown._BATON_PASS_TRANSFERRED_VOLATILES if s == seat and baton and kind == 'switch' else set()
            recharge[s] = False
            if s == seat:
                nick = who[1]; member = next((m for m in team if m['nick'] == nick), None)
                item = items.get(nick, '')
                choice = last = encore = disabled = None; uncertain_choice = False; baton = False
                changed_moves = forced_move = last_seen = False
                if kind != 'faint': transformed = False
        for op, side, value in active.project_line(line, catalog=catalog).facts:
            if side < 0:
                continue
            s = 'p'+str(side+1)
            if op == active.EXPIRE_ACTION:
                bags[s] -= showdown._SINGLEMOVE_VOLATILES | showdown._CHARGE_MOVE_VOLATILES
            elif op == active.ANIMATION:
                bags[s] -= showdown._CHARGE_MOVE_VOLATILES
            elif op == active.ADD:
                bags[s].add(active.NAMES[value])
            elif op == active.REMOVE:
                bags[s].discard(active.NAMES[value])
            elif op == active.RECHARGE:
                recharge[s] = True
            elif op == active.CLEAR_RECHARGE:
                recharge[s] = False
        if who and who[0] == seat and kind in ('-restorepp', '-setpp'):
            persistent_pp.add(who[1])
        if not who or who != (seat, nick):
            continue
        if kind == 'move' and len(p) > 3:
            move = own_moves.move_key(p[3]); caller = own_moves._called_move_source(line)
            last_seen = True
            last = move if caller is None else None
            if item == 'choiceband':
                if move == 'struggle': uncertain_choice = True
                elif caller is None and choice is None: choice = move
            baton = move == 'batonpass' and caller is None
            changed_moves |= move == 'mimic'
            forced_move |= move in ('outrage', 'thrash', 'petaldance', 'rollout', 'iceball')
        elif kind in ('-item', '-enditem'):
            new = human.toid(p[3]) if kind == '-item' and len(p) > 3 else ''
            if item == 'choiceband' or new == 'choiceband': uncertain_choice = True
            item = new; items[nick] = new
        elif kind == '-transform':
            transformed = True
        elif kind == '-start' and len(p) > 3:
            name = human.toid(p[3]).removeprefix('move')
            if name == 'disable': disabled = own_moves.move_key(p[4]) if len(p) > 4 else ''
            elif name == 'encore': encore = last or ''
        elif kind == '-end' and len(p) > 3:
            name = human.toid(p[3]).removeprefix('move')
            if name == 'disable': disabled = None
            elif name == 'encore': encore = None
    if transformed: raise PrefixError('active_transformed')
    if forced: return bags[seat], None, None, None, None
    if nick in persistent_pp: raise PrefixError('persistent_pp_change_unknown')
    if 'torment' in bags[seat] and last_seen and last is None: raise PrefixError('torment_last_move_unknown')
    if changed_moves: raise PrefixError('active_moves_changed')
    # No completion support is claimed for these zero-cohort rare sequences:
    # retain the refusal for the rest of this stay rather than guessing duration.
    if forced_move: raise PrefixError('forced_sequence_unresolved')
    if recharge[seat]: raise PrefixError('active_recharge')
    if bags[seat] & showdown._CHARGE_MOVE_VOLATILES: raise PrefixError('active_charging')
    if bags[seat] & {'bide', 'uproar', 'rage'}: raise PrefixError('active_forced_continuation')
    if uncertain_choice: raise PrefixError('choice_lock_uncertain')
    if 'encore' in bags[seat] and not encore: raise PrefixError('encore_target_unknown')
    if 'disable' in bags[seat] and not disabled: raise PrefixError('disable_target_unknown')
    if 'imprison' in bags['p2' if seat == 'p1' else 'p1']: raise PrefixError('imprison_moves_unknown')
    return bags[seat], choice, encore, disabled, last


def _switch_flags(tables, prefix, seat, request):
    """Public trap lifecycles + exact own types, using the shared source policy.

    Species alternatives come from the static Gen3 Dex (including its format
    bans and callback distinctions), not the hidden foe set or later reveals.
    If all candidate abilities yield the same conservative mask it is certain;
    otherwise the row is refused. Unknown live types are never assumed static.
    """
    from . import public_active as active
    from .engine_request_source import switch_trap_flags
    catalog = SimpleNamespace(ids={n:i for i,n in enumerate(active.NAMES)},
        device=SimpleNamespace(native_truant=None, binding=np.zeros(8, np.uint32)))
    bags = {'p1':set(), 'p2':set()}; trapped = {'p1':False, 'p2':False}
    passing = {'p1':False, 'p2':False}; species = {}; changed_type = {'p1':False, 'p2':False}
    foe = 'p2' if seat == 'p1' else 'p1'
    for line in prefix:
        p = line.split('|'); kind = p[1] if len(p)>1 else ''
        who = human.ident(p[2]) if len(p)>2 else None
        if who and kind in ('switch','drag','replace','faint'):
            s = who[0]; other = 'p2' if s == 'p1' else 'p1'
            passed = kind == 'switch' and passing[s]
            bags[s] = bags[s] & showdown._BATON_PASS_TRANSFERRED_VOLATILES if passed else set()
            # Mean Look's linked volatile passes through either participant's
            # Baton Pass; ordinary departures end it. Wrap ends when its source
            # leaves, including by Baton Pass. The target's BP carries Wrap.
            if not passed: trapped = {'p1':False, 'p2':False}
            bags[other].discard('partiallytrapped')
            passing[s] = False; changed_type[s] = False
            species[s] = human.species_id(p[3]) if kind != 'faint' and len(p)>3 else None
        for op, side, value in active.project_line(line, catalog=catalog).facts:
            if side < 0: continue
            s = 'p'+str(side+1)
            if op == active.ADD: bags[s].add(active.NAMES[value])
            elif op == active.REMOVE: bags[s].discard(active.NAMES[value])
            elif op == active.TRAPPED: trapped[s] = True
        if who and kind == 'move' and len(p)>3:
            passing[who[0]] = human.toid(p[3]) == 'batonpass' and own_moves._called_move_source(line) is None
        if who and kind == '-start' and len(p)>3 and human.toid(p[3]) in ('typechange','typeadd'):
            changed_type[who[0]] = True
    own = [m for m in request['side']['pokemon'] if m['active']]
    if len(own) != 1: raise PrefixError('active_identity_unknown')
    info = tables.dex.species_info(human.species_id(own[0]['details']))
    types = tuple(human.toid(t) for t in getattr(info,'types',()))
    if changed_type[seat] or not types: raise PrefixError('switch_live_type_unknown')
    immune = any(getattr(tables.dex,'type_chart',{}).get(t,{}).get('trapped') == 3 for t in types)
    running, original, identities = _ability_state(prefix)
    owner = identities.get(foe); opponent = tables.dex.species_info(species.get(foe)) if species.get(foe) else None
    if owner in running:
        if running[owner] is None: raise PrefixError('switch_running_ability_unknown')
        candidates = (running[owner],)
    elif original.get(owner): candidates = (original[owner],)
    elif owner:
        candidates = tuple(getattr(opponent,'abilities',()))
        if not candidates: raise PrefixError('switch_species_abilities_unknown')
    else: candidates = ('',)
    alternatives = set(getattr(opponent,'maybe_trap_abilities',())) if owner else set()
    # Source iterates species alternatives OTHER than the current ability, but
    # including the actual callback again changes neither visible nor OR mask.
    rooted = 'ingrain' in bags[seat]; ability = human.toid(own[0]['ability'])
    values = []
    for candidate in candidates:
        args = dict(rooted=rooted, linked=trapped[seat] or 'partiallytrapped' in bags[seat], immune=immune,
            foe_live=bool(owner), grounded=rooted or ('flying' not in types and ability!='levitate'), steel='steel' in types,
            foe_shadow=candidate=='shadowtag', foe_arena=candidate=='arenatrap', foe_magnet=candidate=='magnetpull',
            own_shadow=ability=='shadowtag', possible_arena='arenatrap' in alternatives,
            possible_magnet='magnetpull' in alternatives, possible_shadow='shadowtag' in alternatives)
        visible, maybe = switch_trap_flags(**{k:np.bool_(v) for k,v in args.items()})
        values.append((bool(visible), bool(maybe)))
    if len({v or m for v,m in values}) != 1: raise PrefixError('switch_trapping_ambiguous')
    visible = all(v for v,m in values)
    return {k:v for k,v in dict(trapped=visible, maybeTrapped=not visible and any(v or m for v,m in values)).items() if v}


def _pp_bounds(tables, team, prefix, seat, request):
    # Six synthetic *battle-start* inventory snapshots establish the known full
    # PP initial condition. The last wait packet carries identities only and
    # cannot overwrite the ledger with the inherited approximate current PP.
    seed = []
    members = request['side']['pokemon']
    by_nick = {m['nick']: m for m in team}
    for row in members:
        packet = copy.deepcopy(request); packet.pop('forceSwitch', None); packet.pop('wait', None)
        for other in packet['side']['pokemon']: other['active'] = other['ident'] == row['ident']
        member = by_nick[human.ident(row['ident'])[1]]
        packet['active'] = [{'moves': [tables.rw.fresh_move_entry(tables.dex, m, False) for m in member['moves']]}]
        seed.append('|request|'+json.dumps(packet))
    current = copy.deepcopy(request); current['wait'] = True; current.pop('active', None)
    suffix = '|request|'+json.dumps(current)
    histories = [list(seed), list(seed)]
    foe = 'p2' if seat == 'p1' else 'p1'
    for line in prefix:
        for history in histories: history.append(line)
        p = line.split('|'); kind = p[1] if len(p) > 1 else ''
        who = human.ident(p[2]) if len(p) > 2 else None
        if who and who[0] == foe and kind in ('switch', 'drag', 'replace') and len(p) > 3:
            universe = getattr(tables, 'universes', {}).get(human.species_id(p[3]))
            possible = {human.toid(v.ability) for v in universe.variants} if universe else {'pressure', ''}
            if 'pressure' in possible and possible != {'pressure'}:
                histories[1].append('|-ability|'+p[2]+'|Pressure')
        elif who and who[0] == foe and kind in ('-endability', '-transform'):
            # The foe's original species no longer establishes its ability.
            # Bound copied/replaced ability until an actual announcement resolves
            # it; do not keep a stale non-Pressure (or guaranteed-Pressure) cost.
            histories[0].append('|-endability|'+p[2]+'|unknown')
            histories[1].append('|-ability|'+p[2]+'|Pressure')
    result = []
    for history in histories:
        states = own_moves.own_move_states(history+[suffix], current,
            maximum_pp=lambda move: tables.rw.fresh_move_entry(tables.dex, move, False)['maxpp'])
        selected = [state for state, mon in zip(states, members) if mon['active']]
        if len(selected) != 1: raise PrefixError('active_identity_unknown')
        result.append(selected[0])
    return result


def request(tables, team, prefix, seat, kind):
    prefix = normalize_lines(prefix)
    if seat not in ('p1', 'p2') or kind not in ('move', 'switch'):
        raise PrefixError('malformed_request_identity')
    req = human.request(tables, team, prefix, seat, kind, struggle=False)
    bags, choice, encore, disabled, last = _restrictions(prefix, seat, team, forced=kind == 'switch')
    _current_abilities(prefix, req, forced=kind == 'switch')
    if kind == 'switch': return req
    # Do not use inherited PP-derived disabled flags. Structural restrictions
    # and each lane's bounded cost are independently interpreted below.
    now = [m for m in req['side']['pokemon'] if m['active']]
    if len(now) != 1: raise PrefixError('active_identity_unknown')
    member = next(m for m in team if m['nick'] == human.ident(now[0]['ident'])[1])
    ordinary = []
    for move in member['moves']:
        key = own_moves.move_key(move)
        off = ((choice is not None and key != choice) or (encore is not None and key != encore)
               or key == disabled or ('torment' in bags and key == last)
               or ('taunt' in bags and tables.dex.move_info(move).gen3_category == 'Status'))
        ordinary.append(tables.rw.fresh_move_entry(tables.dex, move, bool(off)))
    bounds = _pp_bounds(tables, team, prefix, seat, req)
    if any(state.pp is None for state in bounds):
        raise PrefixError(next(state.reason.lower() for state in bounds if state.pp is None))
    for i, move in enumerate(ordinary):
        high, low = bounds[0].pp[i], bounds[1].pp[i]
        if not move['disabled'] and (high > 0) != (low > 0):
            raise PrefixError('pressure_lane_ambiguous')
        move['pp'] = high  # positive-PP approximation retained, availability certain
        move['disabled'] = bool(move['disabled'] or high == 0)
    req['active'] = [{'moves': ordinary if any(not m['disabled'] for m in ordinary) else [dict(human.STRUGGLE)],
        **_switch_flags(tables, prefix, seat, req)}]
    return req


def locked(legal_mask, *, forced=False):
    legal = np.asarray(legal_mask)
    if legal.shape != (9,) or legal.dtype != np.bool_ or type(forced) is not bool:
        raise PrefixError('malformed_legal_mask')
    return not forced and int(legal[:4].sum()) == 1
