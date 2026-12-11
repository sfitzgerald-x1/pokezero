"""Causal fixed summaries and a zero-initialized reply-only input adapter."""
import numpy as np

FEATURES = ('switch_rate', 'switch_evidence', 'threat_stay_rate',
            'threat_evidence', 'repeat_rate', 'repeat_evidence')


def adverse_matchup(own_types, opposing_types, effectiveness):
    """Public-type threat proxy; zero is padding/unknown, not a real type.

    `effectiveness[attack, defend]` is supplied from the generation's type chart.
    Padding defenders are neutral. An unknown primary type is not evidence.
    """
    own = np.asarray(own_types, np.int64)
    other = np.asarray(opposing_types, np.int64)
    chart = np.asarray(effectiveness)
    if own.shape != other.shape or own.ndim != 2 or own.shape[1] != 2:
        raise ValueError('two public types per active required')
    if min(own.min(initial=0), other.min(initial=0)) < 0:
        raise ValueError('negative type id')
    multiplier = chart[other[:, :, None], own[:, None, :]].prod(axis=2)
    return (own[:, 0] > 0) & (other[:, 0] > 0) & ((multiplier > 1) & (other > 0)).any(axis=1)


def counters(source, replay, seat, turn, kind, label, opportunity, move, species, threatened):
    """Six scalars using only previous turns in a source/replay/seat group.

    This low-level helper accepts prefix-derived opportunity booleans, NEVER
    imputation-derived legal masks. Production features use public_features below.
    A turn's updates are applied only after every feature row on it is written.
    Exact duplicate observations within a turn update evidence only once.
    """
    arrays = [np.asarray(a) for a in (source, replay, seat, turn, kind, label, move, species, threatened)]
    source, replay, seat, turn, kind, label, move, species, threatened = arrays
    opportunity = np.asarray(opportunity, bool)
    n = len(label)
    if any(len(a) != n for a in arrays) or opportunity.shape != (n,):
        raise ValueError('unaligned summary inputs')
    if not np.isin(seat, [0, 1]).all() or (turn < 0).any():
        raise ValueError('invalid player or turn')
    output = np.zeros((n, len(FEATURES)), np.float32)
    order = np.lexsort((np.arange(n), turn, seat, replay, source))
    duplicates = 0
    at = 0
    while at < n:
        end = at + 1
        first = order[at]
        key = (source[first], replay[first], seat[first])
        while end < n:
            j = order[end]
            if (source[j], replay[j], seat[j]) != key:
                break
            end += 1
        counts = np.zeros(3, np.int64)
        successes = np.zeros(3, np.int64)
        last_move = last_species = None
        cursor = at
        while cursor < end:
            stop = cursor + 1
            while stop < end and turn[order[stop]] == turn[order[cursor]]:
                stop += 1
            indices = order[cursor:stop]
            values = np.stack((successes / np.maximum(counts, 1), np.minimum(counts, 64) / 64), axis=1).ravel()
            output[indices] = values
            seen = set()
            previous_move, previous_species = last_move, last_species
            for i in indices:
                observation = (int(kind[i]), int(label[i]), int(move[i]), int(species[i]))
                if observation in seen:
                    duplicates += 1
                    continue
                seen.add(observation)
                full = label[i] >= 0
                switched = label[i] >= 4
                if full and opportunity[i]:
                    counts[0] += 1
                    successes[0] += switched
                    if threatened[i]:
                        counts[1] += 1
                        successes[1] += not switched
                if full and not switched and move[i] > 0:
                    if previous_move is not None and previous_species == species[i]:
                        counts[2] += 1
                        successes[2] += move[i] == previous_move
                    last_move, last_species = int(move[i]), int(species[i])
                else:
                    last_move = last_species = None
            cursor = stop
        at = end
    return output, {'duplicate_observations': duplicates, 'rows': n}


def public_features(lines, dex):
    """Prefix-only public protocol summaries, keyed by (turn, zero-based seat).

    No view tensors, masks, inferred teams, labels or future facts are accepted.
    All decisions on a turn receive the same snapshot. Updates consume the first
    public action of each side only when the NEXT turn begins. The opportunity
    is deliberately conservative: alive active, publicly known alive bench, and
    no publicly shown trap/lock/recharge at that earlier turn's start.
    Turn markers must strictly increase; anything else is rejected, because a
    repeated marker would overwrite an earlier snapshot with later evidence.
    """
    import re
    ident = lambda x: re.sub(r'[^a-z0-9]', '', str(x).lower())
    trappers = ('shadowtag', 'arenatrap', 'magnetpull')
    teams = [{}, {}]; active = [None, None]
    counts = np.zeros((2, 3), np.int64); successes = counts.copy()
    last = [None, None]; pending = [None, None]; output = {}
    turn = 0

    def values(seat):
        return np.stack((successes[seat] / np.maximum(counts[seat], 1),
                         np.minimum(counts[seat], 64) / 64), axis=1).ravel().astype(np.float32)

    def finish(seat):
        event = pending[seat]
        if event is None:
            return
        action, move = event['action'], event['move']
        observed = action == 'switch' or action == 'move' and move != 'struggle'
        if observed and event['opportunity'] and not event['locked_action']:
            counts[seat, 0] += 1; successes[seat, 0] += action == 'switch'
            if event['threat']:
                counts[seat, 1] += 1; successes[seat, 1] += action == 'move'
        if action == 'move' and not event['locked_action'] and not event['locked_start'] and move != 'struggle':
            previous = last[seat]
            if previous is not None and previous[0] == event['active']:
                counts[seat, 2] += 1; successes[seat, 2] += previous[1] == move
            last[seat] = (event['active'], move)
        else:
            last[seat] = None

    def owner(text):
        """(seat, nick) of a 'p1a: Nick' reference, or None."""
        m = re.match(r'(p[12])[a-z]?: (.+)', text.strip())
        return (int(m.group(1)[1]) - 1, m.group(2).strip()) if m else None

    def types_of(details):
        info = dex.species_info(ident(details.split(',')[0]))
        return tuple(info.types) if info else ()

    output[(0, 0)] = values(0); output[(0, 1)] = values(1)
    for line in lines:
        line = str(line); p = line.split('|')
        if len(p) < 2:
            continue
        kind = p[1]
        if kind == 'turn':
            new_turn = int(p[2])
            if new_turn <= turn:
                raise ValueError(f'non-increasing turn marker {new_turn} after {turn}')
            for s in (0, 1):
                finish(s)
            turn = new_turn
            for s in (0, 1):
                output[(turn, s)] = values(s)
                mon = teams[s].get(active[s]); foe = teams[1-s].get(active[1-s])
                alive_bench = any(n != active[s] and m['alive'] for n, m in teams[s].items())
                trapped = bool(mon and mon['trap']) or bool(foe and (foe['ability'] in trappers or foe['temp_ability'] in trappers))
                locked = bool(mon and (mon['lock'] or mon['recharge'] or (mon['item'] == 'choiceband' and mon['moved'])))
                opportunity = bool(mon and mon['alive'] and alive_bench and not trapped and not locked)
                threat = bool(mon and foe and mon['types'] and foe['types'] and any(dex.effectiveness(t, mon['types']) > 1 for t in foe['types']))
                pending[s] = dict(active=active[s], opportunity=opportunity, threat=threat, action=None, move=None, locked_action=False, locked_start=locked)
            continue
        if len(p) < 3:
            continue
        who = owner(p[2])
        if who is None:
            continue
        s, nick = who; event = pending[s]
        mon = teams[s].get(nick)
        if kind in ('switch', 'drag', 'replace') and len(p) > 3:
            if event and event['action'] is None:
                # A drag before the seat acted consumes its choice: what follows is forced.
                event['action'] = 'switch' if kind == 'switch' else 'dragged'
            old = mon or {}
            mon = dict(alive=len(p) <= 4 or 'fnt' not in p[4], types=types_of(p[3]),
                       item=old.get('item', ''), ability=old.get('ability', ''), temp_ability='',
                       trap=False, lock=False, recharge=False, moved=False)
            teams[s][nick] = mon; active[s] = nick
            continue
        if mon is None:
            continue
        # Abilities revealed through another effect belong to the [of] Pokemon when given.
        if kind != '-ability' and '[from] ability:' in line:
            revealed = re.search(r'\[from\] ability: ([^|]+)', line).group(1)
            of = re.search(r'\[of\] ([^|]+)', line)
            target = owner(of.group(1)) if of else (s, nick)
            holder = teams[target[0]].get(target[1]) if target else None
            if holder is not None and not holder['ability']:
                holder['ability'] = ident(revealed)
        if kind == 'move' and len(p) > 3:
            genuine = '[from]' not in line or '[from]lockedmove' in line or re.search(r'\[from\]\s*pursuit', line, re.I)
            if event and event['action'] is None and genuine:
                event.update(action='move', move=ident(p[3]), locked_action='[from]lockedmove' in line)
            mon['moved'] = True; mon['recharge'] = False
        elif kind == 'cant':
            if event and event['action'] is None:
                event['action'] = 'cant'
            mon['recharge'] = False
        elif kind == 'faint':
            mon['alive'] = False
            if event and event['action'] is None:
                event['action'] = 'faint'
        elif kind in ('-damage', '-heal', '-sethp') and len(p) > 3:
            mon['alive'] = 'fnt' not in p[3] and p[3].split()[0] not in ('0', '0/100')
        elif kind == '-ability' and len(p) > 3 and '[silent]' not in line:
            value = ident(p[3])
            if '[from] ability: Trace' in line:
                mon['temp_ability'] = value
                of = re.search(r'\[of\] ([^|]+)', line)
                target = owner(of.group(1)) if of else None
                holder = teams[target[0]].get(target[1]) if target else None
                if holder is not None:
                    holder['ability'] = value
            elif '[from] move:' in line:
                mon['temp_ability'] = value
            else:
                mon['ability'] = value
        elif kind == '-item' and len(p) > 3:
            mon['item'] = ident(p[3]); mon['moved'] = False  # a newly acquired item has not locked anything yet
        elif kind == '-enditem':
            mon['item'] = ''
        elif kind == '-mustrecharge':
            mon['recharge'] = True
        elif kind in ('-formechange', 'detailschange') and len(p) > 3:
            mon['types'] = types_of(p[3]) or mon['types']
        elif kind in ('-start', '-end', '-activate') and len(p) > 3:
            what = ident(p[3]).removeprefix('move')
            on = kind != '-end'
            if what in ('trapped', 'partiallytrapped', 'meanlook', 'spiderweb', 'block', 'wrap', 'bind', 'firespin', 'whirlpool', 'sandtomb', 'clamp'):
                mon['trap'] = on
            elif what in ('lockedmove', 'encore', 'rollout', 'iceball', 'bide'):
                mon['lock'] = on
            elif what == 'typechange' and len(p) > 4 and on:
                mon['types'] = tuple(p[4].split('/'))
        elif kind == '-transform' and len(p) > 3:
            target = owner(p[3])
            other = teams[target[0]].get(target[1]) if target else None
            mon['types'] = other['types'] if other else ()
    return output


def project_public(features, turns, seats):
    """Map only decision identities; cached action labels/masks cannot enter."""
    return np.stack([features[(int(t), int(s))] for t, s in zip(turns, seats)])


def validation_due(step, history, every, total):
    """Phase recovery: a saved training step may still owe its validation."""
    return (step == 0 or step % every == 0 or step == total) and (not history or history[-1]['step'] != step)


def build(torch):
    """Use the existing reply wrapper's hook; do not modify its trainer or views."""
    from gpu_engine.human_reply_train import build as build_reply
    HumanReply, embed_tokens = build_reply(torch)

    class Summary(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.to_all = torch.nn.Linear(len(FEATURES), width)
            self.to_action = torch.nn.Linear(len(FEATURES), width)
            for layer in (self.to_all, self.to_action):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)

        def forward(self, values):
            return self.to_all(values), self.to_action(values)

    def make(base, enabled):
        model = HumanReply(base, bands=True, history=False, ignore_gender=True)
        if enabled:
            model.history = Summary(base.config.embedding_dim)
        return model

    return make, embed_tokens
