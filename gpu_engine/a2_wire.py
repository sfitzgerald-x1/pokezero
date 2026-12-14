"""Simulator-side facts for the observation-parity check (stdlib only).

- owner_channels: each seat's own channel from the simulator's battle log, by the simulator's own channel rule
  (sim/battle.ts extractChannelMessages): a `|split|pN` line is followed by the secret line, which only seat N reads,
  and the shared line, which every other seat reads; an empty chosen line is dropped; every other nonempty line goes
  to both seats.
- sim_seat_facts: Stage 1's simulator side of one seat, from the request JSON the simulator sent at the boundary
  alone: requested, wait, forceSwitch, kind and the legal identity set.

Nothing here reads an engine state, a fold or an encoder.
"""
import re

from .a2_records import sim_seat

_SPLIT = re.compile(r'\|split\|p([1234])')
LOCK_MOVES = ('struggle', 'recharge')


def toid(name):
    return ''.join(ch for ch in str(name).lower() if ch.isalnum())


# Request move labels that carry a resolved power or type after the move's own id (Showdown's request names Hidden Power
# by type and power, and Return / Frustration by their current power: "Return 102" -> 'return102').
VARIABLE_LABEL_MOVES = ('hiddenpower', 'return', 'frustration')


def canonical_move(move_id):
    """The move's own id for a request label: a resolved-power or typed label maps to its base move ('hiddenpowerfire70',
    'hiddenpower60' -> 'hiddenpower'; 'return102' -> 'return'; 'frustration45' -> 'frustration'), the key the PP columns
    and the anchors use. Any other id is unchanged (a move whose id merely starts with one of these is not touched unless
    the rest is a type or digits)."""
    move_id = toid(move_id)
    if move_id.startswith('hiddenpower'):
        return 'hiddenpower'
    for base in ('return', 'frustration'):
        if move_id.startswith(base) and move_id[len(base):].isdigit():
            return base
    return move_id


def owner_channels(lines):
    """(p1_lines, p2_lines) for a list of raw battle-log lines, by the simulator's channel rule.

    The rule is the regex /^\\|split\\|p([1234])\\n(.*)\\n(.*)|.+/gm over the joined log: a split marker takes the
    next two lines (secret, shared) only when both exist; otherwise the marker is an ordinary line."""
    if not isinstance(lines, (list, tuple)) or any(type(line) is not str for line in lines):
        raise ValueError('literal battle-log lines required')
    if any('\n' in line for line in lines):
        raise ValueError('one battle-log line per entry required')
    out = ([], [])
    i = 0
    while i < len(lines):
        line = lines[i]
        match = _SPLIT.fullmatch(line)
        if match is not None and i + 2 < len(lines):
            player = int(match.group(1))
            secret, shared = lines[i + 1], lines[i + 2]
            for seat in (0, 1):
                chosen = secret if seat + 1 == player else shared
                if chosen:
                    out[seat].append(chosen)
            i += 3
            continue
        if line:
            out[0].append(line)
            out[1].append(line)
        i += 1
    return out


def request_species(request, index):
    """toid species of the request's side.pokemon[index] from its `details` ('Snorlax, L80, M')."""
    mon = request['side']['pokemon'][index]
    return toid(str(mon['details']).split(',')[0])


def sim_legal(request):
    """Sorted legal identities of one seat's request: 'move:<id>' for each enabled move of the active Pokemon (a
    request whose only move is a lock pseudo-move keeps its id, e.g. 'move:recharge'), and 'switch:<species>' for each
    benched, unfainted Pokemon when the seat may switch (forceSwitch, or an active request that is not trapped)."""
    requested, wait, forced, kind = sim_seat(request)
    if not requested:
        return []
    legal = set()
    active = request.get('active') or []
    trapped = False
    if not forced and active:
        entry = active[0]
        trapped = bool(entry.get('trapped'))
        for move in entry.get('moves', ()):
            if not move.get('disabled'):
                legal.add('move:' + canonical_move(move.get('id') or move.get('move')))
    if forced or (active and not trapped):
        for index, mon in enumerate(request['side']['pokemon']):
            condition = str(mon.get('condition', ''))
            if mon.get('active') or condition.endswith(' fnt') or condition == '0 fnt':
                continue
            legal.add('switch:' + request_species(request, index))
    return sorted(legal)


def sim_seat_facts(request):
    """Stage 1's simulator side for one seat: dict(requested, wait, force_switch, kind, legal)."""
    requested, wait, forced, kind = sim_seat(request)
    return dict(requested=requested, wait=wait, force_switch=forced, kind=kind, legal=sim_legal(request))


def hp_display_violations(lines, seat):
    """HP display checks on one seat's channel (the disclosed display policy): every HP the seat sees for the
    OPPONENT's Pokemon is a percentage ('n/100' or '0 fnt'), never exact HP or pixels. Returns the offending lines."""
    me = 'p%d' % (seat + 1)
    bad = []
    for line in lines:
        parts = line.split('|')
        pairs = []
        if len(parts) > 4 and parts[1] in ('switch', 'drag', 'replace'):
            pairs.append((parts[2], parts[4]))
        elif len(parts) > 3 and parts[1] in ('-damage', '-heal', '-sethp'):
            pairs.append((parts[2], parts[3]))
        for ident, condition in pairs:
            if ident.startswith(me) or '/' not in condition:
                continue
            if condition.split()[0].split('/', 1)[1] != '100':
                bad.append(line)
    return bad
